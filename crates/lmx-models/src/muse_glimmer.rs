//! Native `muse-glimmer` (Meta Muse Glimmer 1.5 30B / 28B Dense) runner on RTX 5070:
//! - Direct-NVMe `token_embd.weight` streaming (saves 422 MiB VRAM; reads ~2.1 KiB/token)
//! - Unweighted RMSNorm after embedding lookup (`rms_eps = 1e-5`)
//! - Pre/post sandwich RMSNorm (`post_norm_eps = 1e-8` per `muse-glimmer.cpp`)
//! - Per-head QK-norm (`attn_q_norm`, `attn_k_norm`)
//! - Interleaved (NORM) RoPE on SWA layers (`swa_pattern[il] == true`), NoPE on full layers
//! - Sigmoid attention output gate (`sigmoid(wqkv_gate @ attn_inp) * attn_out`) before `wo`
//! - Final `logit_scale` + tanh `final_logit_softcapping`

use crate::dense::{load_tensor_f32_to_gpu, load_tensor_to_gpu, GpuWeight};
use lmx_core::quant::dequantize_row;
use lmx_core::QuantType;
use lmx_cuda::{CudaContext, GpuBuf, GpuKernels};
use lmx_io::{DirectFileReader, GgufFile, GgufValue};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub swa_window: usize,
    pub swa_pattern: Vec<bool>,
    pub logit_scale: f32,
    pub final_softcap: f32,
    pub max_ctx: usize,
}

impl MuseGlimmerConfig {
    pub fn from_gguf(g: &GgufFile, max_ctx: usize) -> Result<Self, String> {
        let n_layer = g.get_arch_usize("block_count").ok_or("missing block_count")?;
        let n_embd = g.get_arch_usize("embedding_length").ok_or("missing embedding_length")?;
        let n_ff = g.get_arch_usize("feed_forward_length").ok_or("missing feed_forward_length")?;
        let n_head = g.get_arch_usize("attention.head_count").ok_or("missing head_count")?;
        let n_kv = g.get_arch_usize("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = g.get_arch_usize("attention.key_length").unwrap_or(n_embd / n_head);
        let rope_base = g.get_arch_f32("rope.freq_base").unwrap_or(500_000.0);
        let rms_eps = g.get_arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let swa_window = g.get_arch_usize("attention.sliding_window").unwrap_or(2048);
        let logit_scale = g.get_arch_f32("logit_scale").unwrap_or(1.0);
        let final_softcap = g.get_arch_f32("final_logit_softcapping").unwrap_or(0.0);
        let vocab = g.require_tensor("output.weight")?.dims[1];

        let swa_key = format!("{}.attention.sliding_window_pattern", g.arch());
        let swa_pattern: Vec<bool> = match g.kv.get(&swa_key) {
            Some(GgufValue::ArrayBool(v)) if v.len() == n_layer => v.clone(),
            _ => (0..n_layer).map(|i| (i + 1) % 4 != 0).collect(),
        };

        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_kv,
            head_dim,
            vocab,
            rope_base,
            rms_eps,
            post_norm_eps: 1e-8,
            swa_window,
            swa_pattern,
            logit_scale,
            final_softcap,
            max_ctx,
        })
    }
}

struct MuseLayer<'a> {
    attn_norm: GpuBuf<'a>,
    attn_post_norm: GpuBuf<'a>,
    wq: GpuWeight<'a>,
    wk: GpuWeight<'a>,
    wv: GpuWeight<'a>,
    w_attn_gate: GpuWeight<'a>,
    wo: GpuWeight<'a>,
    q_norm: GpuBuf<'a>,
    k_norm: GpuBuf<'a>,
    ffn_norm: GpuBuf<'a>,
    ffn_post_norm: GpuBuf<'a>,
    w_gate: GpuWeight<'a>,
    w_up: GpuWeight<'a>,
    w_down: GpuWeight<'a>,
    k_cache: GpuBuf<'a>,
    v_cache: GpuBuf<'a>,
}

pub struct MuseGlimmerRunner<'a> {
    ctx: &'a CudaContext,
    kernels: &'a GpuKernels<'a>,
    pub cfg: MuseGlimmerConfig,
    embd_reader: Arc<DirectFileReader>,
    embd_offset: u64,
    embd_qt: QuantType,
    embd_row_bytes: usize,
    embd_raw_buf: Vec<u8>,
    embd_f32_buf: Vec<f32>,
    ones_embd: GpuBuf<'a>,
    output_norm: GpuBuf<'a>,
    output: GpuWeight<'a>,
    layers: Vec<MuseLayer<'a>>,
    // Scratch buffers
    x: GpuBuf<'a>,
    xb: GpuBuf<'a>,
    q: GpuBuf<'a>,
    k: GpuBuf<'a>,
    v: GpuBuf<'a>,
    attn_gate: GpuBuf<'a>,
    attn_out: GpuBuf<'a>,
    proj: GpuBuf<'a>,
    ff_gate: GpuBuf<'a>,
    ff_up: GpuBuf<'a>,
    ff_hid: GpuBuf<'a>,
    logits: GpuBuf<'a>,
    argmax_out: GpuBuf<'a>,
}

impl<'a> MuseGlimmerRunner<'a> {
    pub fn load(
        ctx: &'a CudaContext,
        kernels: &'a GpuKernels<'a>,
        gguf: &GgufFile,
        readers: Vec<Arc<DirectFileReader>>,
        max_ctx: usize,
    ) -> Result<Self, String> {
        let cfg = MuseGlimmerConfig::from_gguf(gguf, max_ctx)?;

        let embd_t = gguf.require_tensor("token_embd.weight")?;
        let embd_qt = embd_t.require_quant()?;
        let embd_row_bytes = embd_qt.row_bytes(cfg.n_embd);
        let embd_reader = readers[embd_t.shard_idx].clone();
        let embd_offset = embd_t.file_offset;

        let ones = vec![1.0f32; cfg.n_embd];
        let ones_embd = ctx.upload_vec_f32(&ones)?;
        let output_norm = load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor("output_norm.weight")?)?;
        let output = load_tensor_to_gpu(ctx, &readers, gguf.require_tensor("output.weight")?)?;

        let kv_bytes = cfg.max_ctx * cfg.n_kv * cfg.head_dim * 2;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(MuseLayer {
                attn_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_norm.weight"))?)?,
                attn_post_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("post_attention_norm.weight"))?)?,
                wq: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_q.weight"))?)?,
                wk: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_k.weight"))?)?,
                wv: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_v.weight"))?)?,
                w_attn_gate: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_gate.weight"))?)?,
                wo: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_output.weight"))?)?,
                q_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_q_norm.weight"))?)?,
                k_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_k_norm.weight"))?)?,
                ffn_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_norm.weight"))?)?,
                ffn_post_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("post_ffw_norm.weight"))?)?,
                w_gate: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_gate.weight"))?)?,
                w_up: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_up.weight"))?)?,
                w_down: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_down.weight"))?)?,
                k_cache: ctx.alloc(kv_bytes)?,
                v_cache: ctx.alloc(kv_bytes)?,
            });
        }

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv * cfg.head_dim;
        Ok(Self {
            ctx,
            kernels,
            embd_reader,
            embd_offset,
            embd_qt,
            embd_row_bytes,
            embd_raw_buf: vec![0u8; embd_row_bytes],
            embd_f32_buf: vec![0.0f32; cfg.n_embd],
            ones_embd,
            output_norm,
            output,
            layers,
            x: ctx.alloc(cfg.n_embd * 4)?,
            xb: ctx.alloc(cfg.n_embd * 4)?,
            q: ctx.alloc(q_dim * 4)?,
            k: ctx.alloc(kv_dim * 4)?,
            v: ctx.alloc(kv_dim * 4)?,
            attn_gate: ctx.alloc(q_dim * 4)?,
            attn_out: ctx.alloc(q_dim * 4)?,
            proj: ctx.alloc(cfg.n_embd * 4)?,
            ff_gate: ctx.alloc(cfg.n_ff * 4)?,
            ff_up: ctx.alloc(cfg.n_ff * 4)?,
            ff_hid: ctx.alloc(cfg.n_ff * 4)?,
            logits: ctx.alloc(cfg.vocab * 4)?,
            argmax_out: ctx.alloc(4)?,
            cfg,
        })
    }

    pub fn reset_kv(&mut self) -> Result<(), String> {
        Ok(())
    }

    pub fn step(&mut self, token: u32, pos: usize, need_logits: bool) -> Result<(), String> {
        if pos >= self.cfg.max_ctx {
            return Err(format!("context limit {} reached", self.cfg.max_ctx));
        }
        let tid = (token as usize).min(self.cfg.vocab - 1);
        let row_off = self.embd_offset + (tid as u64) * (self.embd_row_bytes as u64);
        self.embd_reader.read_exact_at(row_off, &mut self.embd_raw_buf)?;
        dequantize_row(self.embd_qt, &self.embd_raw_buf, &mut self.embd_f32_buf);
        let raw_f32 = unsafe {
            std::slice::from_raw_parts(self.embd_f32_buf.as_ptr() as *const u8, self.cfg.n_embd * 4)
        };
        self.ctx.upload_sync(self.xb.ptr, raw_f32)?;

        // Unweighted RMSNorm right after token embedding lookup (muse-glimmer.cpp:69)
        self.kernels.rmsnorm_f32(self.x.ptr, self.xb.ptr, self.ones_embd.ptr, 1, self.cfg.n_embd, self.cfg.rms_eps)?;

        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let attn_scale = 1.0 / (self.cfg.head_dim as f32).sqrt();

        for (il, l) in self.layers.iter().enumerate() {
            let use_swa = self.cfg.swa_pattern.get(il).copied().unwrap_or(false);

            // Pre-attention norm
            self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.attn_norm.ptr, 1, self.cfg.n_embd, self.cfg.rms_eps)?;

            // Q / K / V / Attention-Gate projections
            self.kernels.gemv(l.wq.qt, l.wq.buf.ptr, self.xb.ptr, self.q.ptr, l.wq.rows, l.wq.cols)?;
            self.kernels.gemv(l.wk.qt, l.wk.buf.ptr, self.xb.ptr, self.k.ptr, l.wk.rows, l.wk.cols)?;
            self.kernels.gemv(l.wv.qt, l.wv.buf.ptr, self.xb.ptr, self.v.ptr, l.wv.rows, l.wv.cols)?;
            self.kernels.gemv(l.w_attn_gate.qt, l.w_attn_gate.buf.ptr, self.xb.ptr, self.attn_gate.ptr, l.w_attn_gate.rows, l.w_attn_gate.cols)?;

            // Per-head QK-norm
            self.kernels.rmsnorm_f32(self.q.ptr, self.q.ptr, l.q_norm.ptr, self.cfg.n_head, self.cfg.head_dim, self.cfg.rms_eps)?;
            self.kernels.rmsnorm_f32(self.k.ptr, self.k.ptr, l.k_norm.ptr, self.cfg.n_kv, self.cfg.head_dim, self.cfg.rms_eps)?;

            // RoPE (NORM / interleaved pairs) on SWA layers; NoPE on full-attention layers
            if use_swa {
                self.kernels.rope_f32(self.q.ptr, self.cfg.head_dim, self.cfg.n_head, pos, self.cfg.head_dim, self.cfg.rope_base, false)?;
                self.kernels.rope_f32(self.k.ptr, self.cfg.head_dim, self.cfg.n_kv, pos, self.cfg.head_dim, self.cfg.rope_base, false)?;
            }

            // Store KV and attend
            self.kernels.kv_store_f16(
                l.k_cache.ptr,
                l.v_cache.ptr,
                self.k.ptr,
                self.v.ptr,
                self.cfg.n_kv,
                self.cfg.head_dim,
                self.cfg.max_ctx,
                pos,
            )?;
            let win = if use_swa { self.cfg.swa_window } else { 0 };
            self.kernels.attn_decode_f16(
                self.attn_out.ptr,
                self.q.ptr,
                l.k_cache.ptr,
                l.v_cache.ptr,
                self.cfg.n_head,
                self.cfg.n_kv,
                self.cfg.head_dim,
                pos + 1,
                attn_scale,
                win,
            )?;

            // Output gate: attn_out *= sigmoid(attn_gate)
            self.kernels.sigmoid_mul_f32(self.attn_out.ptr, self.attn_out.ptr, self.attn_gate.ptr, q_dim)?;

            // Output projection + post-attention sandwich norm (eps=1e-8) + residual add
            self.kernels.gemv(l.wo.qt, l.wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, l.wo.rows, l.wo.cols)?;
            self.kernels.rmsnorm_f32(self.proj.ptr, self.proj.ptr, l.attn_post_norm.ptr, 1, self.cfg.n_embd, self.cfg.post_norm_eps)?;
            self.kernels.add_f32(self.x.ptr, self.x.ptr, self.proj.ptr, self.cfg.n_embd)?;

            // Pre-FFN norm + SwiGLU dense FFN + post-FFN sandwich norm (eps=1e-8) + residual add
            self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.ffn_norm.ptr, 1, self.cfg.n_embd, self.cfg.rms_eps)?;
            self.kernels.gemv(l.w_gate.qt, l.w_gate.buf.ptr, self.xb.ptr, self.ff_gate.ptr, l.w_gate.rows, l.w_gate.cols)?;
            self.kernels.gemv(l.w_up.qt, l.w_up.buf.ptr, self.xb.ptr, self.ff_up.ptr, l.w_up.rows, l.w_up.cols)?;
            self.kernels.silu_mul_f32(self.ff_hid.ptr, self.ff_gate.ptr, self.ff_up.ptr, self.cfg.n_ff)?;
            self.kernels.gemv(l.w_down.qt, l.w_down.buf.ptr, self.ff_hid.ptr, self.proj.ptr, l.w_down.rows, l.w_down.cols)?;
            self.kernels.rmsnorm_f32(self.proj.ptr, self.proj.ptr, l.ffn_post_norm.ptr, 1, self.cfg.n_embd, self.cfg.post_norm_eps)?;
            self.kernels.add_f32(self.x.ptr, self.x.ptr, self.proj.ptr, self.cfg.n_embd)?;
        }

        if need_logits {
            self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, self.output_norm.ptr, 1, self.cfg.n_embd, self.cfg.rms_eps)?;
            self.kernels.gemv(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.output.rows, self.output.cols)?;
            self.kernels.scale_softcap_f32(self.logits.ptr, self.cfg.logit_scale, self.cfg.final_softcap, self.cfg.vocab)?;
        }
        Ok(())
    }

    pub fn argmax_gpu(&self) -> Result<u32, String> {
        self.kernels.argmax_f32(self.argmax_out.ptr, self.logits.ptr, self.cfg.vocab)?;
        self.ctx.sync_compute()?;
        let mut b = [0u8; 4];
        self.ctx.download_sync(&mut b, self.argmax_out.ptr)?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn download_logits(&self) -> Result<Vec<f32>, String> {
        self.ctx.download_vec_f32(&self.logits, self.cfg.vocab)
    }
}
