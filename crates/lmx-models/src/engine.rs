//! Unified `Engine` dispatcher with streaming generation and live hardware/RAM/NVMe telemetry.

use crate::bailingmoe3::BailingMoe3Runner;
use crate::dense::{BatchLogits, DenseRunner};
use crate::moe_generic::GenericMoeRunner;
use crate::muse_glimmer::MuseGlimmerRunner;
use crate::nemotron_h::NemotronHRunner;
use crate::neutrino::NeutrinoRunner;
use crate::nemochonk::NemoRunner;
use crate::qwen4exp::Qwen4Runner;
use crate::sampler::{repeat_penalty_pairs, Sampler, SamplerConfig, REPEAT_PENALTY_WINDOW};
use crate::weight_stream::ram_headroom_bytes;
use lmx_core::planner::{try_current_rss_bytes, try_peak_rss_bytes};
use lmx_core::KvQuant;
use lmx_cuda::{CudaContext, GpuBuf, GpuKernels};
use lmx_io::{DirectFileReader, GgufFile, Tokenizer};
use serde::Serialize;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub max_ctx: usize,
    /// Ceiling on total GPU memory in use, counting other applications. 0 = automatic.
    pub vram_budget_mb: u64,
    pub ram_cap_mb: u64,
    pub direct_io: bool,
    pub kv_quant: KvQuant,
    pub speculative: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            max_ctx: 8192,
            vram_budget_mb: 0,
            ram_cap_mb: 512,
            direct_io: true,
            kv_quant: KvQuant::F16,
            speculative: true,
        }
    }
}

/// Left free below the card's capacity by the automatic budget, for the desktop compositor.
const AUTO_VRAM_MARGIN_MB: u64 = 384;
/// The margin for `nemotron_h_moe`, which cannot stream: the abliterated Cascade 3 file fits a
/// 12 GiB card only with almost nothing to spare.
const NEMOTRON_VRAM_MARGIN_MB: u64 = 64;

/// Resolves a VRAM budget of 0 (automatic) against the card's capacity. A fixed default made
/// models that nearly fill the card stream weights from disk on every token.
pub fn resolve_vram_budget_mb(requested_mb: u64, total_vram_bytes: u64) -> u64 {
    if requested_mb > 0 {
        requested_mb
    } else {
        (total_vram_bytes / (1024 * 1024)).saturating_sub(AUTO_VRAM_MARGIN_MB)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GenStats {
    pub arch: String,
    pub model_name: String,
    pub gpu_name: String,
    pub sm: String,
    pub prompt_tokens: usize,
    /// Leading prompt tokens served from the KV cache of the previous call (not re-computed).
    pub reused_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub vram_used_mb: f64,
    pub vram_total_mb: f64,
    pub rss_mb: f64,
    pub peak_rss_mb: f64,
    pub ram_cap_mb: f64,
    pub expert_vram_hits: u64,
    pub expert_vram_misses: u64,
    pub expert_ram_hits: u64,
    pub weight_hits: u64,
    pub weight_misses: u64,
    pub weight_ram_loads: u64,
    pub weight_ssd_loads: u64,
    pub weight_ssd_read_mb: f64,
    pub weight_vram_mb: f64,
    pub weight_pinned_ram_mb: f64,
    pub weight_ssd_tier_mb: f64,
    pub weight_working_vram_mb: f64,
    pub nvme_streamed_mb: f64,
    pub unbuffered_io: bool,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
}

enum Runner<'a> {
    Dense(DenseRunner<'a>),
    MuseGlimmer(MuseGlimmerRunner<'a>),
    Nemo(NemoRunner<'a>),
    Qwen4(Qwen4Runner<'a>),
    GenericMoe(GenericMoeRunner<'a>),
    BailingMoe3(BailingMoe3Runner<'a>),
    Neutrino(Box<NeutrinoRunner<'a>>),
    NemotronH(Box<NemotronHRunner<'a>>),
}

pub struct Engine<'a> {
    pub gguf: GgufFile,
    pub tokenizer: Tokenizer,
    ctx: &'a CudaContext,
    kernels: &'a GpuKernels<'a>,
    runner: Runner<'a>,
    opts: RunOptions,
    unbuffered: bool,
    readers: Vec<Arc<DirectFileReader>>,
    repeat_pairs: GpuBuf<'a>,
    /// Tokens whose K/V rows are currently valid on the GPU (row `i` belongs to `kv_tokens[i]`).
    kv_tokens: Vec<u32>,
}

impl<'a> Drop for Engine<'a> {
    fn drop(&mut self) {
        // Engine owns repeat_pairs in addition to the runner. Synchronize before any field drops,
        // independently of field declaration order and of each runner's own destruction guard.
        self.ctx.sync_before_drop();
    }
}

impl<'a> Engine<'a> {
    pub fn load(
        ctx: &'a CudaContext,
        kernels: &'a GpuKernels<'a>,
        path: impl AsRef<Path>,
        opts: RunOptions,
    ) -> Result<Self, String> {
        let gguf = GgufFile::open(&path)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let mut readers = Vec::with_capacity(gguf.shard_paths.len());
        let mut unbuffered = true;
        for sp in &gguf.shard_paths {
            let r = Arc::new(DirectFileReader::open(sp, opts.direct_io)?);
            unbuffered &= r.is_unbuffered();
            readers.push(r);
        }

        let mut opts = opts;
        let total_vram = ctx.try_mem_info()?.1;
        opts.vram_budget_mb = if opts.vram_budget_mb == 0 && gguf.arch() == "nemotron_h_moe" {
            (total_vram >> 20).saturating_sub(NEMOTRON_VRAM_MARGIN_MB)
        } else {
            resolve_vram_budget_mb(opts.vram_budget_mb, total_vram)
        };
        let vram_budget = opts.vram_budget_mb.saturating_mul(1024 * 1024);
        let ram_cap = opts.ram_cap_mb.saturating_mul(1024 * 1024);
        let arch = gguf.arch().to_string();

        let runner = match arch.as_str() {
            "muse-glimmer" => Runner::MuseGlimmer(MuseGlimmerRunner::load(ctx, kernels, &gguf, readers.clone(), opts.max_ctx, opts.kv_quant, vram_budget, ram_cap)?),
            "inkling2_loop" => Runner::Neutrino(Box::new(NeutrinoRunner::load(ctx, kernels, &gguf, readers.clone(), opts.max_ctx, vram_budget)?)),
            "nemotron_h_moe" => Runner::NemotronH(Box::new(NemotronHRunner::load(ctx, kernels, &gguf, readers.clone(), opts.max_ctx, vram_budget)?)),
            "nemochonk" => Runner::Nemo(NemoRunner::load(ctx, kernels, &gguf, readers.clone(), opts.max_ctx, opts.kv_quant, vram_budget, ram_cap)?),
            "qwen4exp" | "qwen4_exp" | "qwen35moe" | "agnes_moe" | "agnes_pro" | "agnes" => Runner::Qwen4(Qwen4Runner::load(ctx, kernels, &gguf, readers.clone(), opts.max_ctx, opts.kv_quant, vram_budget, ram_cap)?),
            "bailingmoe3" => Runner::BailingMoe3(BailingMoe3Runner::load(
                ctx,
                kernels,
                &gguf,
                readers.clone(),
                opts.max_ctx,
                opts.kv_quant,
                vram_budget,
                ram_cap,
            )?),
            "deepseek2" | "qwen3moe" | "qwen2moe" | "mixtral" | "lfm2moe" => Runner::GenericMoe(GenericMoeRunner::load(ctx, kernels, &gguf, readers.clone(), opts.max_ctx, opts.kv_quant, vram_budget, ram_cap)?),
            "llama" | "qwen2" | "qwen3" | "mistral" | "nanbeige" | "gemma" | "gemma2" => Runner::Dense(DenseRunner::load(ctx, kernels, &gguf, readers.clone(), opts.max_ctx, opts.kv_quant, vram_budget, ram_cap)?),
            other => {
                // Fallback: try Dense if it lacks expert tensors, else GenericMoe.
                if gguf.get_arch_usize("expert_count").unwrap_or(0) > 0 {
                    Runner::GenericMoe(GenericMoeRunner::load(
                        ctx,
                        kernels,
                        &gguf,
                        readers.clone(),
                        opts.max_ctx,
                        opts.kv_quant,
                        vram_budget,
                        ram_cap,
                    )?)
                } else {
                    return Err(format!("architecture '{other}' is not yet supported by LLM Maxxer"));
                }
            }
        };

        let repeat_pairs = ctx.alloc(REPEAT_PENALTY_WINDOW * 8)?;
        let (free_vram, total_vram) = ctx.try_mem_info()?;
        let used_vram = total_vram.saturating_sub(free_vram);
        let rss = try_current_rss_bytes()?;
        let ram_headroom = ram_headroom_bytes(ram_cap);
        if used_vram > vram_budget || rss.saturating_add(ram_headroom) > ram_cap {
            return Err(format!("model resident state exceeds the requested budgets (VRAM {used_vram}/{vram_budget} bytes, RSS {rss} + reserved {ram_headroom}/{ram_cap} bytes); refusing to load without runtime headroom"));
        }

        Ok(Self { gguf, tokenizer, ctx, kernels, runner, opts, unbuffered, readers, repeat_pairs, kv_tokens: Vec::new() })
    }

    pub fn summary(&self) -> String {
        // This display-only API cannot return Result. Never render a failed probe as zero;
        // enforcement paths use try_mem_info/try_current_rss_bytes and propagate failures.
        let vram_label = match self.ctx.try_mem_info() {
            Ok((free_v, tot_v)) => format!(
                "VRAM {:.0}/{:.0} MiB",
                tot_v.saturating_sub(free_v) as f64 / (1024.0 * 1024.0),
                tot_v as f64 / (1024.0 * 1024.0)
            ),
            Err(e) => format!("VRAM unavailable ({e})"),
        };
        let rss_label = match try_current_rss_bytes() {
            Ok(rss) => format!("Host RSS {:.1} MiB (cap {} MiB)", rss as f64 / (1024.0 * 1024.0), self.opts.ram_cap_mb),
            Err(e) => format!("Host RSS unavailable ({e}; cap {} MiB)", self.opts.ram_cap_mb),
        };
        let mode = match &self.runner {
            Runner::Dense(d) => format!("Dense ({} phys x {} loops = {} logical layers; {})", d.cfg.n_phys, d.cfg.n_loops, d.cfg.n_logical(), d.weight_placement().summary()),
            Runner::MuseGlimmer(m) => format!("Muse Glimmer ({}L, SWA={}, Direct-NVMe={}; {})", m.cfg.n_layer, m.cfg.swa_window, self.unbuffered, m.weight_placement().summary()),
            Runner::Nemo(n) => format!("Mistral 5 Nano Hybrid ({}L, {}/{} experts in VRAM, Direct-NVMe={}; {})", n.cfg.n_layer, n.vram_preload_experts, n.total_moe_experts, self.unbuffered, n.weight_placement().summary()),
            Runner::Qwen4(q) => {
                let family = if self.gguf.arch().starts_with("agnes") || self.gguf.model_name().to_ascii_lowercase().contains("agnes") {
                    "Agnes 3.1 / Qwen4Exp"
                } else {
                    "Qwen4 Exp"
                };
                format!("{family} Hybrid ({}L, {}/{} experts in VRAM, Direct-NVMe PLE={}; {})", q.cfg.n_layer, q.vram_preload_experts, q.total_moe_experts, self.unbuffered, q.weight_placement().summary())
            }
            Runner::GenericMoe(m) => format!("{} MoE ({}L, {}/{} routed experts in VRAM, Direct-NVMe={}; {})", m.cfg.arch, m.cfg.n_layer, m.vram_preload_experts, m.total_moe_experts, self.unbuffered, m.weight_placement().summary()),
            Runner::Neutrino(n) => format!("Neutrino 2 looped hybrid ({}L, 48 visits, ctx<={}, KV F16, Direct-NVMe={}; {})", n.layers(), n.max_ctx, self.unbuffered, n.weight_placement().summary()),
            Runner::NemotronH(n) => format!("Nemotron-H hybrid ({}L Mamba-2/attention/MoE, ctx<={}, KV F16, Direct-NVMe={}; {})", n.layers(), n.max_ctx, self.unbuffered, n.weight_placement().summary()),
            Runner::BailingMoe3(b) => format!(
                "Ling 3.3 BailingMoE3 TEXT-ONLY ({}L, {}/{} experts in VRAM, ctx<={}, CSA>={}, MLA/indexer caches F32, Direct-NVMe={}; {})",
                b.cfg.n_layer,
                b.vram_preload_experts,
                b.total_moe_experts,
                b.cfg.max_ctx,
                b.cfg.csa_threshold,
                self.unbuffered,
                b.weight_placement().summary()
            ),
        };
        let kv_label = match &self.runner {
            Runner::BailingMoe3(_) => "MLA/indexer=F32 (KV option not applied)".to_string(),
            Runner::Neutrino(_) | Runner::NemotronH(_) => "F16 (KV option not applied)".to_string(),
            _ => self.opts.kv_quant.label().to_string(),
        };
        format!("{} | {} | KV={} | {} | {}", self.gguf.model_name(), mode, kv_label, vram_label, rss_label)
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.kv_tokens.clear();
        match &mut self.runner {
            Runner::Dense(d) => d.reset_kv(),
            Runner::MuseGlimmer(m) => m.reset_kv(),
            Runner::Nemo(n) => n.reset_state(),
            Runner::Qwen4(q) => q.reset_state(),
            Runner::GenericMoe(_) => Ok(()),
            Runner::BailingMoe3(b) => b.reset_state(),
            Runner::Neutrino(n) => n.reset(),
            Runner::NemotronH(n) => n.reset(),
        }
    }

    /// True when K/V rows are addressed purely by position, so any prefix can be kept as is.
    /// Recurrent runners may only continue from the exact end of their saved state.
    fn kv_is_positional(&self) -> bool {
        matches!(self.runner, Runner::Dense(_) | Runner::MuseGlimmer(_) | Runner::GenericMoe(_))
    }

    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        n_predict: usize,
        sampler_cfg: SamplerConfig,
        mut on_token: impl FnMut(&str, u32) -> bool,
    ) -> Result<(String, GenStats), String> {
        if prompt_tokens.is_empty() {
            return Err("prompt produced 0 tokens".into());
        }
        // Keep the K/V rows shared with the previous call (e.g. earlier turns of the same chat) and
        // only compute what is new. `kv` is stored back on success, so any error drops the cache.
        let mut kv = std::mem::take(&mut self.kv_tokens);
        let reused = if self.kv_is_positional() {
            reusable_prefix(&kv, prompt_tokens)
        } else {
            recurrent_prefix(&kv, prompt_tokens)
        };
        kv.truncate(reused);
        if reused == 0 {
            self.reset()?;
        }
        for r in &self.readers {
            r.reset_stats();
        }
        match &mut self.runner {
            Runner::Dense(d) => d.reset_weight_stats(),
            Runner::MuseGlimmer(m) => m.reset_weight_stats(),
            Runner::GenericMoe(m) => m.reset_weight_stats(),
            Runner::Nemo(n) => n.reset_weight_stats(),
            Runner::Qwen4(q) => q.reset_weight_stats(),
            Runner::BailingMoe3(b) => b.reset_weight_stats(),
            Runner::Neutrino(_) | Runner::NemotronH(_) => {}
        }
        let mut sampler = Sampler::new(sampler_cfg.clone());
        let mut logits = Vec::new();
        let greedy = sampler_cfg.temperature <= 1e-6;
        let mut history = prompt_tokens.to_vec();

        // Prefill (batched multi-token dp4a GEMM on Dense & MuseGlimmer — 10x-25x faster!)
        let t_prefill = Instant::now();
        let p_len = prompt_tokens.len();
        match &mut self.runner {
            Runner::Dense(d) => {
                let mb = d.max_batch.max(1);
                let mut pos = reused;
                while pos < p_len {
                    let end = (pos + mb).min(p_len);
                    let mode = if end == p_len { BatchLogits::Last } else { BatchLogits::None };
                    d.forward_batch(&prompt_tokens[pos..end], pos, mode)?;
                    pos = end;
                }
            }
            Runner::MuseGlimmer(m) => {
                let mb = m.max_batch.max(1);
                let mut pos = reused;
                while pos < p_len {
                    let end = (pos + mb).min(p_len);
                    let mode = if end == p_len { BatchLogits::Last } else { BatchLogits::None };
                    m.forward_batch(&prompt_tokens[pos..end], pos, mode)?;
                    pos = end;
                }
            }
            Runner::Nemo(n) => {
                for (i, &tok) in prompt_tokens.iter().enumerate().skip(reused) {
                    n.step(tok, i, i + 1 == p_len)?;
                }
            }
            Runner::Qwen4(q) => {
                for (i, &tok) in prompt_tokens.iter().enumerate().skip(reused) {
                    q.step(tok, i, i + 1 == p_len)?;
                }
            }
            Runner::GenericMoe(m) => {
                for (i, &tok) in prompt_tokens.iter().enumerate().skip(reused) {
                    m.step(tok, i, i + 1 == p_len)?;
                }
            }
            Runner::BailingMoe3(b) => {
                for (i, &tok) in prompt_tokens.iter().enumerate().skip(reused) {
                    b.step(tok, i, i + 1 == p_len)?;
                }
            }
            Runner::Neutrino(n) => {
                for (i, &tok) in prompt_tokens.iter().enumerate().skip(reused) {
                    n.step(tok, i, i + 1 == p_len)?;
                }
            }
            Runner::NemotronH(n) => n.prefill(&prompt_tokens[reused..], reused)?,
        }
        self.ctx.sync_compute()?;
        kv.extend_from_slice(&prompt_tokens[reused..]);
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut next_tok = self.pick_next(greedy, sampler_cfg.repeat_penalty, &mut sampler, &history, &mut logits)?;
        let mut generated = 0usize;
        let mut text_out = String::new();
        let mut spec_drafted = 0u64;
        let mut spec_accepted = 0u64;
        let mut pos = p_len;
        let max_verify = match &self.runner {
            Runner::Dense(d) => d.max_verify,
            Runner::MuseGlimmer(m) => m.max_verify,
            _ => 1,
        };
        // Batched PLD verification currently assumes penalty-free greedy logits. Repeat-penalized
        // greedy decode still uses the fast GPU path, but verifies one token at a time.
        let mut pld_enabled = greedy
            && sampler_cfg.repeat_penalty <= 1.0
            && self.opts.speculative
            && max_verify > 1
            && n_predict > 4;
        // Probe with a short draft, then widen on clean matches.
        let max_draft = max_verify.saturating_sub(1);
        let mut pld_draft_cap = max_draft.min(7);
        let mut pld_zero_streak = 0usize;

        // A template that opens the reasoning block in the prompt leaves the reply without its
        // opening tag, which the chat views and API clients need to separate reasoning from answer.
        if let Some(&last) = prompt_tokens.last() {
            if self.tokenizer.decode_token(last) == "<think>" {
                text_out.push_str("<think>");
                on_token("<think>", last);
            }
        }

        let t_decode = Instant::now();
        let mut stop_gen = false;
        while generated < n_predict && !stop_gen {
            if self.tokenizer.is_stop(next_tok) {
                break;
            }
            generated += 1;
            history.push(next_tok);
            let piece = self.tokenizer.decode_token(next_tok);
            text_out.push_str(&piece);
            if !on_token(&piece, next_tok) {
                break;
            }
            if generated >= n_predict || pos >= self.opts.max_ctx {
                break;
            }

            // Prompt Lookup Decoding verifies greedy drafts in one batched pass. Batch and single-token
            // reductions can differ in floating point, so accepted output is not guaranteed bit-exact.
            if pld_enabled {
                let max_k = pld_draft_cap
                    .min(n_predict - generated)
                    .min(self.opts.max_ctx.saturating_sub(pos + 1));
                if max_k >= 1 {
                    if let Some(draft) = prompt_lookup_draft(&history, max_k) {
                        let k_len = draft.len();
                        let mut verify_in = Vec::with_capacity(k_len + 1);
                        verify_in.push(next_tok);
                        verify_in.extend_from_slice(&draft);
                        spec_drafted += k_len as u64;
                        let preds = match &mut self.runner {
                            Runner::Dense(d) => {
                                d.forward_batch(&verify_in, pos, BatchLogits::All)?;
                                d.argmax_batch_gpu(verify_in.len())?
                            }
                            Runner::MuseGlimmer(m) => {
                                m.forward_batch(&verify_in, pos, BatchLogits::All)?;
                                m.argmax_batch_gpu(verify_in.len())?
                            }
                            _ => unreachable!(),
                        };
                        let mut accepted = 0usize;
                        while accepted < k_len && preds[accepted] == draft[accepted] {
                            let tok_ok = draft[accepted];
                            if self.tokenizer.is_stop(tok_ok) {
                                stop_gen = true;
                                break;
                            }
                            generated += 1;
                            history.push(tok_ok);
                            let pc = self.tokenizer.decode_token(tok_ok);
                            text_out.push_str(&pc);
                            if !on_token(&pc, tok_ok) {
                                stop_gen = true;
                                break;
                            }
                            accepted += 1;
                            spec_accepted += 1;
                            if generated >= n_predict {
                                stop_gen = true;
                                break;
                            }
                        }
                        if accepted == 0 {
                            pld_zero_streak += 1;
                        } else {
                            pld_zero_streak = 0;
                        }
                        if accepted == k_len {
                            pld_draft_cap = (pld_draft_cap * 2 + 1).min(max_draft);
                        } else {
                            pld_draft_cap = accepted.max(3).min(max_draft);
                        }
                        if pld_zero_streak >= 2 {
                            pld_enabled = false;
                        }
                        kv.push(next_tok);
                        kv.extend_from_slice(&draft[..accepted]);
                        if stop_gen {
                            break;
                        }
                        // Commit `next_tok` + `accepted` matched drafts in KV; `preds[accepted]` is the un-fed bonus/correction token!
                        pos += accepted + 1;
                        next_tok = preds[accepted];
                        continue;
                    }
                }
            }

            match &mut self.runner {
                Runner::Dense(d) => d.step(next_tok, pos, true)?,
                Runner::MuseGlimmer(m) => m.step(next_tok, pos, true)?,
                Runner::Nemo(n) => n.step(next_tok, pos, true)?,
                Runner::Qwen4(q) => q.step(next_tok, pos, true)?,
                Runner::GenericMoe(m) => m.step(next_tok, pos, true)?,
                Runner::BailingMoe3(b) => b.step(next_tok, pos, true)?,
                Runner::Neutrino(n) => n.step(next_tok, pos, true)?,
                Runner::NemotronH(n) => n.step(next_tok, pos)?,
            }
            kv.push(next_tok);
            pos += 1;
            next_tok = self.pick_next(greedy, sampler_cfg.repeat_penalty, &mut sampler, &history, &mut logits)?;
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        self.kv_tokens = kv;

        let (free_v, tot_v) = self.ctx.try_mem_info()?;
        let rss_bytes = try_current_rss_bytes()?;
        let peak_rss_bytes = try_peak_rss_bytes()?;
        let (v_hits, v_misses, r_hits) = match &self.runner {
            Runner::Dense(_) | Runner::MuseGlimmer(_) => (0, 0, 0),
            Runner::Nemo(n) => {
                let vs = n.vram_pool_stats();
                let rs = n.ram_pool_stats();
                (vs.hits, vs.misses, rs.hits)
            }
            Runner::Qwen4(q) => {
                let vs = q.vram_pool_stats();
                let rs = q.ram_pool_stats();
                (vs.hits, vs.misses, rs.hits)
            }
            Runner::GenericMoe(m) => {
                let vs = m.vram_pool_stats();
                let rs = m.ram_pool_stats();
                (vs.hits, vs.misses, rs.hits)
            }
            Runner::BailingMoe3(b) => {
                let vs = b.vram_pool_stats();
                let rs = b.ram_pool_stats();
                (vs.hits, vs.misses, rs.hits)
            }
            Runner::Neutrino(_) | Runner::NemotronH(_) => (0, 0, 0),
        };
        let nvme_bytes: u64 = self.readers.iter().map(|r| r.stats().bytes_read).sum();
        let (weight, weight_vram, weight_ram, weight_ssd, weight_working) = match &self.runner {
            Runner::Dense(d) => {
                let p = d.weight_placement();
                (d.weight_stats(), p.vram_bytes, p.pinned_ram_bytes, p.ssd_bytes, p.working_bytes)
            }
            Runner::MuseGlimmer(m) => {
                let p = m.weight_placement();
                (m.weight_stats(), p.vram_bytes, p.pinned_ram_bytes, p.ssd_bytes, p.working_bytes)
            }
            Runner::GenericMoe(m) => {
                let p = m.weight_placement();
                (m.weight_stats(), p.vram_bytes, p.pinned_ram_bytes, p.ssd_bytes, p.working_bytes)
            }
            Runner::Nemo(n) => {
                let p = n.weight_placement();
                (n.weight_stats(), p.vram_bytes, p.pinned_ram_bytes, p.ssd_bytes, p.working_bytes)
            }
            Runner::Qwen4(q) => {
                let p = q.weight_placement();
                (q.weight_stats(), p.vram_bytes, p.pinned_ram_bytes, p.ssd_bytes, p.working_bytes)
            }
            Runner::BailingMoe3(b) => {
                let p = b.weight_placement();
                (b.weight_stats(), p.vram_bytes, p.pinned_ram_bytes, p.ssd_bytes, p.working_bytes)
            }
            Runner::Neutrino(n) => {
                let p = n.weight_placement();
                (Default::default(), p.vram_bytes, p.pinned_ram_bytes, p.ssd_bytes, p.working_bytes)
            }
            Runner::NemotronH(n) => {
                let p = n.weight_placement();
                (Default::default(), p.vram_bytes, p.pinned_ram_bytes, p.ssd_bytes, p.working_bytes)
            }
        };

        let stats = GenStats {
            arch: self.gguf.arch().to_string(),
            model_name: self.gguf.model_name().to_string(),
            gpu_name: self.ctx.info.name.clone(),
            sm: format!("sm_{}{}", self.ctx.info.sm_major, self.ctx.info.sm_minor),
            prompt_tokens: prompt_tokens.len(),
            reused_tokens: reused,
            generated_tokens: generated,
            prefill_ms,
            decode_ms,
            prefill_tok_s: if prefill_ms > 0.0 {
                ((prompt_tokens.len() - reused) as f64) / (prefill_ms / 1000.0)
            } else {
                0.0
            },
            decode_tok_s: if decode_ms > 0.0 && generated > 1 {
                ((generated - 1) as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            },
            vram_used_mb: (tot_v.saturating_sub(free_v)) as f64 / (1024.0 * 1024.0),
            vram_total_mb: (tot_v as f64) / (1024.0 * 1024.0),
            rss_mb: (rss_bytes as f64) / (1024.0 * 1024.0),
            peak_rss_mb: (peak_rss_bytes as f64) / (1024.0 * 1024.0),
            ram_cap_mb: self.opts.ram_cap_mb as f64,
            expert_vram_hits: v_hits,
            expert_vram_misses: v_misses,
            expert_ram_hits: r_hits,
            weight_hits: weight.hits,
            weight_misses: weight.misses,
            weight_ram_loads: weight.ram_loads,
            weight_ssd_loads: weight.ssd_loads,
            weight_ssd_read_mb: weight.ssd_read_bytes as f64 / (1024.0 * 1024.0),
            weight_vram_mb: weight_vram as f64 / (1024.0 * 1024.0),
            weight_pinned_ram_mb: weight_ram as f64 / (1024.0 * 1024.0),
            weight_ssd_tier_mb: weight_ssd as f64 / (1024.0 * 1024.0),
            weight_working_vram_mb: weight_working as f64 / (1024.0 * 1024.0),
            nvme_streamed_mb: (nvme_bytes as f64) / (1024.0 * 1024.0),
            unbuffered_io: self.unbuffered,
            spec_drafted,
            spec_accepted,
        };
        Ok((text_out, stats))
    }

    fn pick_next(
        &self,
        greedy: bool,
        repeat_penalty: f32,
        sampler: &mut Sampler,
        history: &[u32],
        scratch: &mut Vec<f32>,
    ) -> Result<u32, String> {
        if greedy {
            if repeat_penalty > 1.0 && !history.is_empty() {
                self.apply_repeat_penalty_gpu(history, repeat_penalty)?;
            }
            return match &self.runner {
                Runner::Dense(d) => d.argmax_gpu(),
                Runner::MuseGlimmer(m) => m.argmax_gpu(),
                Runner::Nemo(n) => n.argmax_gpu(),
                Runner::Qwen4(q) => q.argmax_gpu(),
                Runner::GenericMoe(m) => m.argmax_gpu(),
                Runner::BailingMoe3(b) => b.argmax_gpu(),
                Runner::Neutrino(n) => n.argmax_gpu(),
                Runner::NemotronH(n) => n.argmax_gpu(),
            };
        }
        let (logits, vocab) = self.logits_info();
        scratch.resize(vocab, 0.0);
        // f32 accepts every bit pattern. The exclusive byte view ends before sampling.
        let byte_len = std::mem::size_of_val(scratch.as_slice());
        let dst = unsafe {
            std::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<u8>(), byte_len)
        };
        self.ctx.download_sync(dst, logits)?;
        Ok(sampler.sample(scratch, history))
    }

    fn logits_info(&self) -> (lmx_cuda::driver::CuDevicePtr, usize) {
        match &self.runner {
            Runner::Dense(d) => d.logits_info(),
            Runner::MuseGlimmer(m) => m.logits_info(),
            Runner::Nemo(n) => n.logits_info(),
            Runner::Qwen4(q) => q.logits_info(),
            Runner::GenericMoe(m) => m.logits_info(),
            Runner::BailingMoe3(b) => b.logits_info(),
            Runner::Neutrino(n) => n.logits_info(),
            Runner::NemotronH(n) => n.logits_info(),
        }
    }

    fn apply_repeat_penalty_gpu(&self, history: &[u32], penalty: f32) -> Result<(), String> {
        let (logits, vocab) = self.logits_info();
        let (pairs, count) = repeat_penalty_pairs(history, vocab);
        if count == 0 {
            return Ok(());
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(pairs.as_ptr() as *const u8, count * 8)
        };
        // upload_sync orders the legacy-stream H2D copy before the compute-stream penalty kernel.
        self.ctx.upload_sync(self.repeat_pairs.ptr, bytes)?;
        self.kernels
            .repeat_penalty_f32(logits, self.repeat_pairs.ptr, count, vocab, penalty)
    }
}

// No rewinding recurrent state. A strict extension leaves at least one
// uncached position whose forward pass will produce fresh logits.
fn recurrent_prefix(cached: &[u32], prompt: &[u32]) -> usize {
    if prompt.len() > cached.len() && prompt.starts_with(cached) { cached.len() } else { 0 }
}

/// How many leading K/V rows in `cached` can serve `prompt`. Always leaves at least one prompt token
/// to run, because its logits pick the first generated token.
fn reusable_prefix(cached: &[u32], prompt: &[u32]) -> usize {
    cached
        .iter()
        .zip(&prompt[..prompt.len().saturating_sub(1)])
        .take_while(|(a, b)| a == b)
        .count()
}

/// Look back up to 4096 tokens. Resolve ambiguous short matches using up
/// to 32 preceding tokens, preferring the newest occurrence on ties.
fn prompt_lookup_draft(history: &[u32], max_k: usize) -> Option<Vec<u32>> {
    let window = &history[history.len().saturating_sub(4096)..];
    let len = window.len();
    if max_k == 0 || len < 6 {
        return None;
    }
    let mut best = 2;
    let mut start = 0;
    for end in (3..=len - 3).rev() {
        if end <= best { break; }
        if window[end - 3..end] != window[len - 3..] { continue; }
        let mut n = 3;
        while n < end.min(32) && window[end - n - 1] == window[len - n - 1] {
            n += 1;
        }
        if n > best {
            best = n;
            start = end;
            if best == 32 { break; }
        }
    }
    if start == 0 { return None; }
    // Only cycle when the matched suffix spans at least a full period.
    // Every proposed token still requires model verification.
    let suffix = &window[start..];
    let take = if best >= suffix.len() { max_k } else { max_k.min(suffix.len()) };
    Some(suffix.iter().copied().cycle().take(take).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_use_longer_context_and_respect_token_limits() {
        let h = [0, 1, 2, 3, 4, 8, 9, 1, 2, 3, 4, 7, 0, 1, 2, 3, 4];
        assert_eq!(prompt_lookup_draft(&h, 2), Some(vec![8, 9]));
        assert_eq!(prompt_lookup_draft(&h, 0), None);
        assert_eq!(prompt_lookup_draft(&[1, 2, 3, 1, 2, 3], 5), Some(vec![1, 2, 3, 1, 2]));
        assert_eq!(prompt_lookup_draft(&[1, 2, 3, 4, 1, 2], 4), None);
    }

    #[test]
    fn recurrent_state_requires_an_exact_extension() {
        let saved = [1, 2, 3];
        assert_eq!(recurrent_prefix(&saved, &[1, 2, 3, 9]), 3);
        for prompt in [&[1, 2, 4, 9][..], &[1, 2], &saved, &[]] {
            assert_eq!(recurrent_prefix(&saved, prompt), 0);
        }
    }

    #[test]
    fn reuses_only_the_shared_prefix() {
        assert_eq!(reusable_prefix(&[], &[1, 2, 3]), 0);
        assert_eq!(reusable_prefix(&[9, 2, 3], &[1, 2, 3]), 0);
        assert_eq!(reusable_prefix(&[1, 2, 9, 4], &[1, 2, 3, 4]), 2);
        // Follow-up turn: everything already cached is kept.
        assert_eq!(reusable_prefix(&[1, 2, 3], &[1, 2, 3, 4, 5]), 3);
        // Identical or shorter prompt: the last token is always re-run for its logits.
        assert_eq!(reusable_prefix(&[1, 2, 3, 4], &[1, 2, 3]), 2);
        assert_eq!(reusable_prefix(&[1], &[1]), 0);
    }
}
