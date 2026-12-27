//! Unified `Engine` dispatcher with streaming generation and live hardware/RAM/NVMe telemetry.

use crate::dense::DenseRunner;
use crate::moe_generic::GenericMoeRunner;
use crate::muse_glimmer::MuseGlimmerRunner;
use crate::nemochonk::NemoRunner;
use crate::qwen4exp::Qwen4Runner;
use crate::sampler::{Sampler, SamplerConfig};
use lmx_core::planner::{current_rss_bytes, peak_rss_bytes};
use lmx_core::KvQuant;
use lmx_cuda::{CudaContext, GpuKernels};
use lmx_io::{DirectFileReader, GgufFile, Tokenizer};
use serde::Serialize;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub max_ctx: usize,
    pub vram_budget_mb: u64,
    pub ram_cap_mb: u64,
    pub direct_io: bool,
    pub kv_quant: KvQuant,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            max_ctx: 8192,
            vram_budget_mb: 10_600,
            ram_cap_mb: 512,
            direct_io: true,
            kv_quant: KvQuant::F16,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GenStats {
    pub arch: String,
    pub model_name: String,
    pub gpu_name: String,
    pub sm: String,
    pub prompt_tokens: usize,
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
    pub nvme_streamed_mb: f64,
    pub unbuffered_io: bool,
}

enum Runner<'a> {
    Dense(DenseRunner<'a>),
    MuseGlimmer(MuseGlimmerRunner<'a>),
    Nemo(NemoRunner<'a>),
    Qwen4(Qwen4Runner<'a>),
    GenericMoe(GenericMoeRunner<'a>),
}

pub struct Engine<'a> {
    pub gguf: GgufFile,
    pub tokenizer: Tokenizer,
    ctx: &'a CudaContext,
    runner: Runner<'a>,
    opts: RunOptions,
    unbuffered: bool,
    readers: Vec<Arc<DirectFileReader>>,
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

        let vram_budget = opts.vram_budget_mb.saturating_mul(1024 * 1024);
        let ram_cap = opts.ram_cap_mb.saturating_mul(1024 * 1024);
        let arch = gguf.arch().to_string();

        let runner = match arch.as_str() {
            "muse-glimmer" => Runner::MuseGlimmer(MuseGlimmerRunner::load(
                ctx,
                kernels,
                &gguf,
                readers.clone(),
                opts.max_ctx,
                opts.kv_quant,
            )?),
            "nemochonk" => Runner::Nemo(NemoRunner::load(
                ctx,
                kernels,
                &gguf,
                readers.clone(),
                opts.max_ctx,
                opts.kv_quant,
                vram_budget,
                ram_cap,
            )?),
            "qwen4exp" | "qwen35moe" => Runner::Qwen4(Qwen4Runner::load(
                ctx,
                kernels,
                &gguf,
                readers.clone(),
                opts.max_ctx,
                opts.kv_quant,
                vram_budget,
                ram_cap,
            )?),
            "deepseek2" | "qwen3moe" | "qwen2moe" | "mixtral" | "lfm2moe" => {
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
            }
            "llama" | "qwen2" | "qwen3" | "mistral" | "nanbeige" | "gemma" | "gemma2" => {
                Runner::Dense(DenseRunner::load(ctx, kernels, &gguf, readers.clone(), opts.max_ctx, opts.kv_quant)?)
            }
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

        Ok(Self {
            gguf,
            tokenizer,
            ctx,
            runner,
            opts,
            unbuffered,
            readers,
        })
    }

    pub fn summary(&self) -> String {
        let (free_v, tot_v) = self.ctx.mem_info();
        let used_mb = (tot_v.saturating_sub(free_v)) as f64 / (1024.0 * 1024.0);
        let rss_mb = current_rss_bytes() as f64 / (1024.0 * 1024.0);
        let mode = match &self.runner {
            Runner::Dense(d) => format!(
                "Dense ({} phys x {} loops = {} logical layers, full VRAM)",
                d.cfg.n_phys,
                d.cfg.n_loops,
                d.cfg.n_logical()
            ),
            Runner::MuseGlimmer(m) => format!(
                "Muse Glimmer ({}L, full VRAM, NVMe embd, SWA={}, Direct-NVMe={})",
                m.cfg.n_layer, m.cfg.swa_window, self.unbuffered
            ),
            Runner::Nemo(n) => format!(
                "Mistral 5 Nano Hybrid (40L, {}/{} experts in VRAM, Direct-NVMe={})",
                n.vram_preload_experts, n.total_moe_experts, self.unbuffered
            ),
            Runner::Qwen4(q) => format!(
                "Qwen4 Exp Hybrid ({}L, {}/{} experts in VRAM, Direct-NVMe PLE={})",
                q.cfg.n_layer,
                q.vram_preload_experts,
                q.total_moe_experts,
                self.unbuffered
            ),
            Runner::GenericMoe(m) => format!(
                "{} MoE ({}L, {}/{} experts in VRAM, Direct-NVMe={})",
                m.cfg.arch, m.cfg.n_layer, m.vram_preload_experts, m.total_moe_experts, self.unbuffered
            ),
        };
        format!(
            "{} | {} | KV={} | VRAM {:.0}/{:.0} MiB | Host RSS {:.1} MiB (cap {} MiB)",
            self.gguf.model_name(),
            mode,
            self.opts.kv_quant.label(),
            used_mb,
            tot_v as f64 / (1024.0 * 1024.0),
            rss_mb,
            self.opts.ram_cap_mb
        )
    }

    pub fn reset(&mut self) -> Result<(), String> {
        match &mut self.runner {
            Runner::Dense(d) => d.reset_kv(),
            Runner::MuseGlimmer(m) => m.reset_kv(),
            Runner::Nemo(n) => n.reset_state(),
            Runner::Qwen4(q) => q.reset_state(),
            Runner::GenericMoe(_) => Ok(()),
        }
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
        self.reset()?;
        for r in &self.readers {
            r.reset_stats();
        }
        let mut sampler = Sampler::new(sampler_cfg.clone());
        let greedy = sampler_cfg.temperature <= 1e-6 && sampler_cfg.repeat_penalty <= 1.0;
        let mut history = prompt_tokens.to_vec();

        // Prefill
        let t_prefill = Instant::now();
        for (i, &tok) in prompt_tokens.iter().enumerate() {
            let need_logits = i + 1 == prompt_tokens.len();
            match &mut self.runner {
                Runner::Dense(d) => d.step(tok, i, need_logits)?,
                Runner::MuseGlimmer(m) => m.step(tok, i, need_logits)?,
                Runner::Nemo(n) => n.step(tok, i, need_logits)?,
                Runner::Qwen4(q) => q.step(tok, i, need_logits)?,
                Runner::GenericMoe(m) => m.step(tok, i, need_logits)?,
            }
        }
        self.ctx.sync_compute()?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut next_tok = self.pick_next(greedy, &mut sampler, &history)?;
        let mut generated = Vec::with_capacity(n_predict);
        let mut text_out = String::new();

        let t_decode = Instant::now();
        for step in 0..n_predict {
            if self.tokenizer.is_stop(next_tok) {
                break;
            }
            generated.push(next_tok);
            history.push(next_tok);
            let piece = self.tokenizer.decode_token(next_tok);
            text_out.push_str(&piece);
            if !on_token(&piece, next_tok) {
                break;
            }
            if step + 1 >= n_predict {
                break;
            }
            let pos = prompt_tokens.len() + step;
            if pos >= self.opts.max_ctx {
                break;
            }
            match &mut self.runner {
                Runner::Dense(d) => d.step(next_tok, pos, true)?,
                Runner::MuseGlimmer(m) => m.step(next_tok, pos, true)?,
                Runner::Nemo(n) => n.step(next_tok, pos, true)?,
                Runner::Qwen4(q) => q.step(next_tok, pos, true)?,
                Runner::GenericMoe(m) => m.step(next_tok, pos, true)?,
            }
            next_tok = self.pick_next(greedy, &mut sampler, &history)?;
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        let (free_v, tot_v) = self.ctx.mem_info();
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
        };
        let nvme_bytes: u64 = self.readers.iter().map(|r| r.stats().bytes_read).sum();

        let stats = GenStats {
            arch: self.gguf.arch().to_string(),
            model_name: self.gguf.model_name().to_string(),
            gpu_name: self.ctx.info.name.clone(),
            sm: format!("sm_{}{}", self.ctx.info.sm_major, self.ctx.info.sm_minor),
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: generated.len(),
            prefill_ms,
            decode_ms,
            prefill_tok_s: if prefill_ms > 0.0 {
                (prompt_tokens.len() as f64) / (prefill_ms / 1000.0)
            } else {
                0.0
            },
            decode_tok_s: if decode_ms > 0.0 && generated.len() > 1 {
                ((generated.len() - 1) as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            },
            vram_used_mb: (tot_v.saturating_sub(free_v)) as f64 / (1024.0 * 1024.0),
            vram_total_mb: (tot_v as f64) / (1024.0 * 1024.0),
            rss_mb: (current_rss_bytes() as f64) / (1024.0 * 1024.0),
            peak_rss_mb: (peak_rss_bytes() as f64) / (1024.0 * 1024.0),
            ram_cap_mb: self.opts.ram_cap_mb as f64,
            expert_vram_hits: v_hits,
            expert_vram_misses: v_misses,
            expert_ram_hits: r_hits,
            nvme_streamed_mb: (nvme_bytes as f64) / (1024.0 * 1024.0),
            unbuffered_io: self.unbuffered,
        };
        Ok((text_out, stats))
    }

    fn pick_next(&self, greedy: bool, sampler: &mut Sampler, history: &[u32]) -> Result<u32, String> {
        if greedy {
            return match &self.runner {
                Runner::Dense(d) => d.argmax_gpu(),
                Runner::MuseGlimmer(m) => m.argmax_gpu(),
                Runner::Nemo(n) => n.argmax_gpu(),
                Runner::Qwen4(q) => q.argmax_gpu(),
                Runner::GenericMoe(m) => m.argmax_gpu(),
            };
        }
        let mut logits = match &self.runner {
            Runner::Dense(d) => d.download_logits()?,
            Runner::MuseGlimmer(m) => m.download_logits()?,
            Runner::Nemo(n) => n.download_logits()?,
            Runner::Qwen4(q) => q.download_logits()?,
            Runner::GenericMoe(m) => m.download_logits()?,
        };
        Ok(sampler.sample(&mut logits, history))
    }
}
