//! Shared pure-CPU utilities: universal `<think>`/`[THINK]` stream splitter,
//! smart GGUF model auto-discovery (skips test/imatrix/empty files), and zero-VRAM inspector.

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
        let (trunk_bytes, expert_total_bytes, total_experts, expert_slot_bytes) = g.split_trunk_and_experts();
        Ok(Self {
            path: path.to_path_buf(),
            model_name: g.model_name().to_string(),
            arch: g.arch().to_string(),
            version: g.version,
            shards: g.shard_paths.len(),
            tensor_count: g.tensors.len(),
            total_tensor_bytes: g.total_tensor_bytes,
            n_layers: g.get_arch_usize("block_count").unwrap_or(0),
            n_embd: g.get_arch_usize("embedding_length").unwrap_or(0),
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
    ("<|thought|>", "</|thought|>"),
    ("<|start|>assistant to=self<|message|>", "<|eom|>"),
    (" to=self<|message|>", "<|eom|>"),
];

const STRIP_TOKENS: &[&str] = &[
    "<|start|>assistant to=user<|message|>",
    " to=user<|message|>",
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
                let mut earliest: Option<(usize, &str, &'static str)> = None;
                for &(open, close) in TAG_PAIRS {
                    if let Some(pos) = self.buf.find(open) {
                        if earliest.map_or(true, |(bp, _, _)| pos < bp) {
                            earliest = Some((pos, open, close));
                        }
                    }
                }
                if let Some((pos, open, close)) = earliest {
                    answer.push_str(&self.buf[..pos]);
                    self.buf.drain(..pos + open.len());
                    self.active_close = Some(close);
                } else {
                    let mut opens: Vec<&str> = TAG_PAIRS.iter().map(|&(o, _)| o).collect();
                    opens.extend_from_slice(STRIP_TOKENS);
                    let mut stripped = false;
                    for tok in STRIP_TOKENS {
                        if let Some(pos) = self.buf.find(tok) {
                            answer.push_str(&self.buf[..pos]);
                            self.buf.drain(..pos + tok.len());
                            stripped = true;
                            break;
                        }
                    }
                    if stripped {
                        continue;
                    }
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
}
