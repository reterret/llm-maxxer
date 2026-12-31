//! Shared pure-CPU utilities: universal `<think>`/`[THINK]` stream splitter,
//! smart GGUF model auto-discovery (skips test/imatrix/empty files), and zero-VRAM inspector.

use lmx_core::KvQuant;
use lmx_io::GgufFile;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const MIN_DISCOVER_BYTES: u64 = 256 * 1024 * 1024; // skip tiny unit-test / dummy .gguf files

#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub display_name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub source: &'static str,
}

#[derive(Debug, Clone)]
pub struct InspectReport {
    pub path: PathBuf,
    pub model_name: String,
    pub arch: String,
    pub version: u32,
    pub shards: usize,
    pub tensor_count: usize,
    pub total_tensor_bytes: u64,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub embd_nvme_bytes: u64,
    pub ple_nvme_bytes: u64,
    pub expert_count: usize,
    pub expert_used: usize,
    pub num_loops: usize,
    pub quant_hist: Vec<(String, usize, u64)>,
    pub trunk_bytes: u64,
    pub expert_total_bytes: u64,
    pub total_experts: usize,
    pub expert_slot_bytes: u64,
}

impl InspectReport {
    pub fn load(path: &Path) -> Result<Self, String> {
        let g = GgufFile::open(path)?;
        let arch = g.arch().to_string();
        let (trunk_bytes, mut expert_total_bytes, total_experts, expert_slot_bytes) = if is_resident_hybrid(&arch) {
            // These hybrids keep their experts resident with the trunk; only the embedding table is read from disk.
            (g.total_tensor_bytes, 0, 0, 0)
        } else {
            g.split_trunk_and_experts()
        };
        let n_embd = g.get_arch_usize("embedding_length").unwrap_or(0);
        let n_head = g.get_arch_usize("attention.head_count").unwrap_or(0);
        let n_kv = g.get_arch_usize("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = g.get_arch_usize("attention.key_length").unwrap_or_else(|| {
            if n_head > 0 { n_embd / n_head } else { 0 }
        });
        let ple_nvme_bytes = if is_qwen4_or_agnes(&arch) {
            g.tensors
                .iter()
                .find(|t| t.name == "per_layer_token_embd.weight")
                .map(|t| t.byte_len)
                .unwrap_or(0)
        } else {
            0
        };
        if ple_nvme_bytes > 0 {
            expert_total_bytes = expert_total_bytes.saturating_sub(ple_nvme_bytes);
        }
        let embd_nvme_bytes = if arch == "muse-glimmer" || is_resident_hybrid(&arch) || is_qwen4_or_agnes(&arch) {
            g.tensors
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .map(|t| t.byte_len)
                .unwrap_or(0)
        } else {
            0
        };
        let raw_layers = g.get_arch_usize("block_count").unwrap_or(0);
        let n_layers = if is_qwen4_or_agnes(&arch) {
            raw_layers.saturating_sub(g.get_arch_usize("nextn_predict_layers").unwrap_or(0))
        } else {
            raw_layers
        };
        Ok(Self {
            path: path.to_path_buf(),
            model_name: g.model_name().to_string(),
            arch,
            version: g.version,
            shards: g.shard_paths.len(),
            tensor_count: g.tensors.len(),
            total_tensor_bytes: g.total_tensor_bytes,
            n_layers,
            n_embd,
            n_kv,
            head_dim,
            embd_nvme_bytes,
            ple_nvme_bytes,
            expert_count: g.get_arch_usize("expert_count").unwrap_or(0),
            expert_used: g.get_arch_usize("expert_used_count").unwrap_or(0),
            num_loops: g.get_arch_usize("num_loops").unwrap_or(1),
            quant_hist: g.quant_histogram(),
            trunk_bytes,
            expert_total_bytes,
            total_experts,
            expert_slot_bytes,
        })
    }

    /// Trunk bytes that actually reside in GPU VRAM (subtracts a `token_embd` read from NVMe).
    pub fn gpu_trunk_bytes(&self) -> u64 {
        self.trunk_bytes.saturating_sub(self.embd_nvme_bytes)
    }

    /// Exact K+V cache bytes allocated for a given `max_ctx` and `KvQuant` mode.
    pub fn kv_bytes_for_ctx(&self, ctx: usize, kv_quant: KvQuant) -> u64 {
        if self.arch == "inkling2_loop" {
            // Always F16, and most layers only cache their attention window.
            return lmx_models::neutrino::kv_cache_bytes(ctx);
        }
        if self.arch == "nemotron_h_moe" {
            return lmx_models::nemotron_h::kv_cache_bytes(ctx);
        }
        kv_quant.total_kv_bytes(self.n_layers, ctx, self.n_kv, self.head_dim)
    }

    /// Estimated total GPU VRAM for dense/full-VRAM models including ~220 MiB CUDA scratch.
    pub fn est_gpu_bytes(&self, ctx: usize, kv_quant: KvQuant) -> u64 {
        const SCRATCH_BYTES: u64 = 220 * 1024 * 1024;
        self.gpu_trunk_bytes()
            .saturating_add(self.expert_total_bytes)
            .saturating_add(self.kv_bytes_for_ctx(ctx, kv_quant))
            .saturating_add(SCRATCH_BYTES)
    }

    /// Safe default context length tuned to avoid WDDM VRAM paging on 12 GiB desktop GPUs.
    pub fn recommended_ctx_for(&self, kv_quant: KvQuant) -> usize {
        const GIB: u64 = 1024 * 1024 * 1024;
        let gpu_trunk = self.gpu_trunk_bytes();
        if self.expert_count == 0 {
            if gpu_trunk >= 8 * GIB + GIB / 2 {
                // Two KV heads keep Muse Glimmer's cache small (208 MiB at 4K f16), so 4K fits on a 12 GiB card.
                if self.arch == "muse-glimmer" {
                    return 4096;
                }
                match kv_quant.effective_for(self.head_dim) {
                    KvQuant::F16 => 1024,
                    KvQuant::Q8_0 => 2048,
                    KvQuant::Q4_0 => 4096,
                }
            } else if gpu_trunk >= 7 * GIB {
                match kv_quant.effective_for(self.head_dim) {
                    KvQuant::F16 => 2048,
                    KvQuant::Q8_0 => 4096,
                    KvQuant::Q4_0 => 8192,
                }
            } else if gpu_trunk >= 5 * GIB {
                4096
            } else {
                8192
            }
        } else if gpu_trunk >= 6 * GIB {
            4096
        } else {
            8192
        }
    }
}

/// Architectures whose runner keeps every weight in VRAM and always caches K/V as F16.
pub fn is_resident_hybrid(arch: &str) -> bool {
    matches!(arch, "inkling2_loop" | "nemotron_h_moe")
}

/// Qwen4Exp / Agnes 3.1 hybrid MoE + Engram PLE family.
pub fn is_qwen4_or_agnes(arch: &str) -> bool {
    matches!(arch, "qwen4exp" | "qwen4_exp" | "qwen35moe" | "agnes_moe" | "agnes_pro" | "agnes")
}

pub fn format_ctx(ctx: usize) -> String {
    if ctx >= 1024 && ctx % 1024 == 0 {
        format!("{}K", ctx / 1024)
    } else {
        ctx.to_string()
    }
}

/// Skip secondary multi-shard GGUFs like `-00002-of-00004.gguf` so only shard 1 appears.
pub fn is_secondary_shard(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if let Some(idx) = lower.rfind("-of-") {
        if idx >= 5 && idx + 9 <= lower.len() {
            let part = &lower[idx - 5..idx];
            if part.chars().all(|c| c.is_ascii_digit()) && part != "00001" {
                return true;
            }
        }
    }
    false
}

/// Human-friendly display title from a raw GGUF filename.
pub fn pretty_model_name(fname: &str) -> String {
    let stem = fname
        .strip_suffix(".gguf")
        .or_else(|| fname.strip_suffix(".GGUF"))
        .unwrap_or(fname);
    let cleaned = stem
        .strip_prefix("hf.co-")
        .unwrap_or(stem)
        .replace("barozp-", "")
        .replace("-GGUF-Q4_K_M", "")
        .replace("-GGUF-", " ")
        .replace("-Unbound-", " ")
        .replace("-fullVRAM", "")
        .replace("-hybrid", "")
        .replace("pruned148", "· pruned148")
        .replace("pruned256", "· pruned256")
        .replace("Nanbeige4.3", "Nanbeige 4.3")
        .replace("Uncensored-RCO-10650M-IQ3_S_RCO", "Uncensored")
        .replace('-', " ");
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_noise_file(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.contains("imatrix")
        || l.contains("dflash")
        || l == "bad.gguf"
        || l == "pool.gguf"
        || l.starts_with("a-")
        || l.starts_with("d1-")
}

/// Auto-discover real local GGUF model checkpoints without scanning test/imatrix junk.
pub fn discover_local_models() -> Vec<DiscoveredModel> {
    let mut found = Vec::new();
    let mut seen = HashSet::<PathBuf>::new();

    let mut roots: Vec<(PathBuf, usize, &'static str)> = Vec::new();
    if let Ok(custom) = std::env::var("LLM_MAXXER_MODELS") {
        for p in custom.split(if cfg!(windows) { ';' } else { ':' }) {
            if !p.trim().is_empty() {
                roots.push((PathBuf::from(p.trim()), 2, "custom"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push((cwd, 1, "local"));
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from);
    if let Some(h) = home {
        roots.push((h.join(".ollama").join("models").join(".studio_links"), 2, "Ollama"));
        roots.push((h.join("Downloads"), 2, "Downloads"));
        roots.push((h.join("Models"), 2, "Models"));
    }

    for (root, max_depth, source) in roots {
        if root.is_dir() {
            scan_dir(&root, 0, max_depth, source, &mut seen, &mut found);
        }
    }

    // Prioritize curated ready-to-run models nicely: Mistral 5 Nano / Nanbeige / others by size desc.
    found.sort_by(|a, b| {
        let rank = |m: &DiscoveredModel| -> u8 {
            let l = m.display_name.to_ascii_lowercase();
            if l.contains("mistral 5 nano") && l.contains("148") {
                0
            } else if l.contains("nanbeige") {
                1
            } else if l.contains("mistral 5 nano") {
                2
            } else {
                3
            }
        };
        rank(a).cmp(&rank(b)).then_with(|| a.display_name.to_lowercase().cmp(&b.display_name.to_lowercase()))
    });
    found
}

fn scan_dir(
    dir: &Path,
    depth: usize,
    max_depth: usize,
    source: &'static str,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<DiscoveredModel>,
) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            if depth < max_depth {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if matches!(
                    name.as_str(),
                    "target" | ".git" | "node_modules" | "ta-work" | "src" | "tmp" | "temp" | "cache"
                ) {
                    continue;
                }
                scan_dir(&path, depth + 1, max_depth, source, seen, out);
            }
            continue;
        }
        if meta.len() < MIN_DISCOVER_BYTES {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else { continue };
        if !fname.to_ascii_lowercase().ends_with(".gguf") || is_secondary_shard(fname) || is_noise_file(fname) {
            continue;
        }
        // Quick GGUF magic check ("GGUF" = 0x46554747 LE)
        if !has_gguf_magic(&path) {
            continue;
        }
        let canon = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if !seen.insert(canon) {
            continue;
        }
        out.push(DiscoveredModel {
            display_name: pretty_model_name(fname),
            path,
            size_bytes: meta.len(),
            source,
        });
    }
}

fn has_gguf_magic(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else { return false };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

/// Splits streaming reasoning blocks for BOTH `<think>...</think>` (Qwen/Nanbeige/DeepSeek)
/// and `[THINK]...[/THINK]` (Mistral 5 Nano). Safe across arbitrary token chunk boundaries.
#[derive(Default, Clone)]
pub struct UniversalThinkSplitter {
    buf: String,
    active_close: Option<&'static str>,
}

const TAG_PAIRS: &[(&str, &str)] = &[
    ("<think>", "</think>"),
    ("[THINK]", "[/THINK]"),
    ("<|agnes_think_start|>", "<|agnes_think_end|>"),
    ("<|thought|>", "</|thought|>"),
    ("<|content_thinking|>", "<|end_message|>"),
    ("<|start|>assistant to=self<|message|>", "<|eom|>"),
    (" to=self<|message|>", "<|eom|>"),
];

const STRIP_TOKENS: &[&str] = &[
    "<|start|>assistant to=user<|message|>",
    " to=user<|message|>",
    "<|message_model|>",
    "<|content_text|>",
    "<|end_message|>",
];

impl UniversalThinkSplitter {
    pub fn push(&mut self, piece: &str) -> (String, String) {
        self.buf.push_str(piece);
        let mut reasoning = String::new();
        let mut answer = String::new();

        loop {
            if let Some(close_tag) = self.active_close {
                if let Some(pos) = self.buf.find(close_tag) {
                    reasoning.push_str(&self.buf[..pos]);
                    self.buf.drain(..pos + close_tag.len());
                    self.active_close = None;
                } else {
                    let safe = keep_partial_any(&self.buf, &[close_tag]);
                    if safe > 0 {
                        reasoning.push_str(&self.buf[..safe]);
                        self.buf.drain(..safe);
                    }
                    break;
                }
            } else {
                // The earliest marker wins, so markup in front of a reasoning tag is dropped too.
                let mut earliest: Option<(usize, &str, Option<&'static str>)> = None;
                let pairs = TAG_PAIRS.iter().map(|&(open, close)| (open, Some(close)));
                for (open, close) in pairs.chain(STRIP_TOKENS.iter().map(|&tok| (tok, None))) {
                    if let Some(pos) = self.buf.find(open) {
                        if earliest.map_or(true, |(bp, _, _)| pos < bp) {
                            earliest = Some((pos, open, close));
                        }
                    }
                }
                if let Some((pos, open, close)) = earliest {
                    answer.push_str(&self.buf[..pos]);
                    self.buf.drain(..pos + open.len());
                    self.active_close = close;
                } else {
                    let mut opens: Vec<&str> = TAG_PAIRS.iter().map(|&(o, _)| o).collect();
                    opens.extend_from_slice(STRIP_TOKENS);
                    let safe = keep_partial_any(&self.buf, &opens);
                    if safe > 0 {
                        answer.push_str(&self.buf[..safe]);
                        self.buf.drain(..safe);
                    }
                    break;
                }
            }
        }
        (reasoning, answer)
    }

    pub fn finish(&mut self) -> (String, String) {
        let rest = std::mem::take(&mut self.buf);
        if self.active_close.take().is_some() {
            (rest, String::new())
        } else {
            (String::new(), rest)
        }
    }
}

fn keep_partial_any(s: &str, tags: &[&str]) -> usize {
    let mut safe = s.len();
    for tag in tags {
        let max_k = (tag.len().saturating_sub(1)).min(s.len());
        for k in (1..=max_k).rev() {
            if s.ends_with(&tag[..k]) {
                safe = safe.min(s.len() - k);
                break;
            }
        }
    }
    safe
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_xml_think_across_boundaries() {
        let mut sp = UniversalThinkSplitter::default();
        let mut r = String::new();
        let mut a = String::new();
        for ch in ["Hi <th", "ink>step ", "1</th", "ink> Paris!"] {
            let (dr, da) = sp.push(ch);
            r.push_str(&dr);
            a.push_str(&da);
        }
        let (dr, da) = sp.finish();
        r.push_str(&dr);
        a.push_str(&da);
        assert_eq!(r, "step 1");
        assert_eq!(a, "Hi  Paris!");
    }

    #[test]
    fn splits_mistral_bracket_think_across_boundaries() {
        let mut sp = UniversalThinkSplitter::default();
        let mut r = String::new();
        let mut a = String::new();
        for ch in ["[TH", "INK]check facts[/TH", "INK]The capital is Paris."] {
            let (dr, da) = sp.push(ch);
            r.push_str(&dr);
            a.push_str(&da);
        }
        let (dr, da) = sp.finish();
        r.push_str(&dr);
        a.push_str(&da);
        assert_eq!(r, "check facts");
        assert_eq!(a, "The capital is Paris.");
    }

    #[test]
    fn splits_muse_glimmer_self_and_user_channels() {
        let mut sp = UniversalThinkSplitter::default();
        let mut r = String::new();
        let mut a = String::new();
        for ch in [" to=self<|mess", "age|>Paris.<|eo", "m|><|start|>assistant to=user<|message|>The capital is Paris."] {
            let (dr, da) = sp.push(ch);
            r.push_str(&dr);
            a.push_str(&da);
        }
        let (dr, da) = sp.finish();
        r.push_str(&dr);
        a.push_str(&da);
        assert_eq!(r, "Paris.");
        assert_eq!(a, "The capital is Paris.");
    }

    #[test]
    fn filters_secondary_shards() {
        assert!(!is_secondary_shard("model-00001-of-00004.gguf"));
        assert!(is_secondary_shard("model-00002-of-00004.gguf"));
        assert!(!is_secondary_shard("single.gguf"));
    }

    #[test]
    fn estimates_kv_and_recommended_ctx() {
        let muse = InspectReport {
            path: PathBuf::from("muse.gguf"),
            model_name: "Muse Glimmer".into(),
            arch: "muse-glimmer".into(),
            version: 3,
            shards: 1,
            tensor_count: 100,
            total_tensor_bytes: 10_649_952_448,
            n_layers: 52,
            n_embd: 6656,
            n_kv: 2,
            head_dim: 256,
            embd_nvme_bytes: 422 * 1024 * 1024,
            ple_nvme_bytes: 0,
            expert_count: 0,
            expert_used: 0,
            num_loops: 1,
            quant_hist: Vec::new(),
            trunk_bytes: 10_145 * 1024 * 1024,
            expert_total_bytes: 0,
            total_experts: 0,
            expert_slot_bytes: 0,
        };
        assert_eq!(muse.gpu_trunk_bytes(), (10_145 - 422) * 1024 * 1024);
        assert_eq!(muse.kv_bytes_for_ctx(8192, KvQuant::F16), 52 * 2 * 2 * 256 * 8192 * 2);
        assert!(muse.kv_bytes_for_ctx(8192, KvQuant::Q4_0) < muse.kv_bytes_for_ctx(8192, KvQuant::Q8_0));
        assert!(muse.kv_bytes_for_ctx(8192, KvQuant::Q8_0) < muse.kv_bytes_for_ctx(8192, KvQuant::F16));
        assert_eq!(muse.recommended_ctx_for(KvQuant::F16), 4096);
        assert_eq!(muse.recommended_ctx_for(KvQuant::Q8_0), 4096);
        assert_eq!(muse.recommended_ctx_for(KvQuant::Q4_0), 4096);
        assert_eq!(format_ctx(512), "512");
        assert_eq!(format_ctx(1024), "1K");
        assert_eq!(format_ctx(8192), "8K");
        assert_eq!(format_ctx(131_072), "128K");

        let mut small = muse.clone();
        small.trunk_bytes = 2 * 1024 * 1024 * 1024;
        small.embd_nvme_bytes = 0;
        assert_eq!(small.recommended_ctx_for(KvQuant::F16), 8192);
    }

    #[test]
    fn splits_neutrino_reasoning_from_the_answer() {
        let mut sp = UniversalThinkSplitter::default();
        let raw = "<|message_model|><|content_thinking|>add them<|end_message|><|message_model|><|content_text|>4<|end_message|>";
        let (reasoning, answer) = sp.push(raw);
        let (r2, a2) = sp.finish();
        assert_eq!(reasoning + &r2, "add them");
        assert_eq!(answer + &a2, "4");
    }

    #[test]
    fn splits_agnes_think_tags_and_separates_ple_nvme_bytes() {
        let mut sp = UniversalThinkSplitter::default();
        let (r, a) = sp.push("<|agnes_think_start|>check<|agnes_think_end|>ok");
        let (r2, a2) = sp.finish();
        assert_eq!(r + &r2, "check");
        assert_eq!(a + &a2, "ok");

        let agnes = InspectReport {
            path: PathBuf::from("Agnes-3.1-Flash-IQ4_XS.gguf"),
            model_name: "Agnes-3.1-Flash".into(),
            arch: "qwen4exp".into(),
            version: 3,
            shards: 1,
            tensor_count: 1086,
            total_tensor_bytes: 33 * 1024 * 1024 * 1024,
            n_layers: 48,
            n_embd: 2048,
            n_kv: 2,
            head_dim: 256,
            embd_nvme_bytes: 400 * 1024 * 1024,
            ple_nvme_bytes: 11 * 1024 * 1024 * 1024,
            expert_count: 256,
            expert_used: 8,
            num_loops: 1,
            quant_hist: Vec::new(),
            trunk_bytes: 2_800 * 1024 * 1024,
            expert_total_bytes: 19 * 1024 * 1024 * 1024,
            total_experts: 48 * 256,
            expert_slot_bytes: 1_670_000,
        };
        assert_eq!(agnes.gpu_trunk_bytes(), 2_400 * 1024 * 1024);
        assert!(is_qwen4_or_agnes(&agnes.arch));
        assert!(is_qwen4_or_agnes("agnes_moe"));
        assert!(is_qwen4_or_agnes("agnes_pro"));
        assert_eq!(pretty_model_name("Agnes-3.1-Flash-Uncensored-IQ4_XS.gguf"), "Agnes 3.1 Flash Uncensored IQ4_XS");
    }
}
