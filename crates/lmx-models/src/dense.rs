//! Native Dense Transformer runner on RTX 5070 (PTX JIT):
//! Supports `llama`, `qwen2`, `qwen3`, `mistral`, `nanbeige` (including `num_loops` weight sharing!).

use lmx_core::quant::dequantize_row;
use lmx_core::QuantType;
use lmx_cuda::{CudaContext, GpuBuf, GpuKernels};
use lmx_io::{DirectFileReader, GgufFile, TensorInfo};
use std::sync::Arc;

pub struct GpuWeight<'a> {
    pub buf: GpuBuf<'a>,
    pub qt: QuantType,
    pub rows: usize,
    pub cols: usize,
}

/// Chunked upload from DirectFileReader -> GPU VRAM (keeps host RAM spike <= 4 MiB!).
pub fn load_tensor_to_gpu<'a>(
    ctx: &'a CudaContext,
    readers: &[Arc<DirectFileReader>],
    info: &TensorInfo,
) -> Result<GpuWeight<'a>, String> {
    let qt = info.require_quant()?;
    let cols = info.dims[0];
    let rows: usize = info.dims[1..].iter().copied().fold(1usize, |a, b| a * b);
    let total = info.byte_len as usize;
    let buf = ctx.alloc(total)?;
    let r = &readers[info.shard_idx];
    let chunk = (4 * 1024 * 1024usize).min(total.max(1));
    let mut tmp = vec![0u8; chunk];
    let mut off = 0usize;
    while off < total {
        let take = (total - off).min(chunk);
        r.read_exact_at(info.file_offset + off as u64, &mut tmp[..take])?;
        ctx.upload_sync(buf.ptr + off as u64, &tmp[..take])?;
        off += take;
    }
    Ok(GpuWeight { buf, qt, rows, cols })
}

pub fn load_tensor_as_f32_vec(
    readers: &[Arc<DirectFileReader>],
    info: &TensorInfo,
) -> Result<Vec<f32>, String> {
    let qt = info.require_quant()?;
    let n = info.n_elems() as usize;
    let raw = readers[info.shard_idx].read_vec_at(info.file_offset, info.byte_len as usize)?;
    let mut out = vec![0.0f32; n];
    let cols = info.dims[0];
    let rb = qt.row_bytes(cols);
    for (r_idx, chunk) in out.chunks_exact_mut(cols).enumerate() {
        dequantize_row(qt, &raw[r_idx * rb..(r_idx + 1) * rb], chunk);
    }
    Ok(out)
}

pub fn load_tensor_f32_to_gpu<'a>(
    ctx: &'a CudaContext,
    readers: &[Arc<DirectFileReader>],
    info: &TensorInfo,
) -> Result<GpuBuf<'a>, String> {
    let v = load_tensor_as_f32_vec(readers, info)?;
    ctx.upload_vec_f32(&v)
}

pub struct DenseConfig {
    pub arch: String,
    pub n_phys: usize,
    pub n_loops: usize,
    pub skip_loop_final_norm: bool,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub neox_rope: bool,
    pub max_ctx: usize,
}

impl DenseConfig {
    pub fn from_gguf(g: &GgufFile, max_ctx: usize) -> Result<Self, String> {
        let arch = g.arch().to_string();
        let n_phys = g.get_arch_usize("block_count").ok_or("missing block_count")?;
        let n_loops = g.get_arch_usize("num_loops").unwrap_or(1).max(1);
        let skip_loop_final_norm = g.get_arch_bool("skip_loop_final_norm").unwrap_or(false);
        let n_embd = g.get_arch_usize("embedding_length").ok_or("missing embedding_length")?;
        let n_ff = g.get_arch_usize("feed_forward_length").ok_or("missing feed_forward_length")?;
        let n_head = g.get_arch_usize("attention.head_count").ok_or("missing head_count")?;
        let n_kv = g.get_arch_usize("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = g.get_arch_usize("attention.key_length").unwrap_or(n_embd / n_head);
        let n_rot = g.get_arch_usize("rope.dimension_count").unwrap_or(head_dim);
        let emb_info = g.require_tensor("token_embd.weight")?;
        let vocab = emb_info.dims[1];
        let eps = g.get_arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_base = g.get_arch_f32("rope.freq_base").unwrap_or(10000.0);
        let neox_rope = arch.starts_with("qwen") || arch == "phi3" || arch == "gemma" || arch == "gemma2";
        Ok(Self {
            arch,
            n_phys,
            n_loops,
            skip_loop_final_norm,
            n_embd,
            n_ff,
            n_head,
            n_kv,
            head_dim,
            n_rot,
            vocab,
            eps,
            rope_base,
            neox_rope,
            max_ctx,
        })
    }

    pub fn n_logical(&self) -> usize {
        self.n_phys * self.n_loops
    }
}

struct DenseLayer<'a> {
    attn_norm: GpuBuf<'a>,
    wq: GpuWeight<'a>,
    wk: GpuWeight<'a>,
    wv: GpuWeight<'a>,
    wo: GpuWeight<'a>,
    q_norm: Option<GpuBuf<'a>>,
    k_norm: Option<GpuBuf<'a>>,
    ffn_norm: GpuBuf<'a>,
    w_gate: GpuWeight<'a>,
    w_up: GpuWeight<'a>,
    w_down: GpuWeight<'a>,
}

pub struct DenseRunner<'a> {
    pub cfg: DenseConfig,
    ctx: &'a CudaContext,
    kernels: &'a GpuKernels<'a>,
    readers: Vec<Arc<DirectFileReader>>,
    emb_info: TensorInfo,
    output_norm: GpuBuf<'a>,
    output: GpuWeight<'a>,
    layers: Vec<DenseLayer<'a>>,
    // Per logical layer FP16 KV caches
    k_caches: Vec<GpuBuf<'a>>,
    v_caches: Vec<GpuBuf<'a>>,
    // Scratch buffers (tiny, constant size!)
    x: GpuBuf<'a>,
    xb: GpuBuf<'a>,
    q: GpuBuf<'a>,
    k: GpuBuf<'a>,
    v: GpuBuf<'a>,
    attn_out: GpuBuf<'a>,
    proj: GpuBuf<'a>,
    gate: GpuBuf<'a>,
    up: GpuBuf<'a>,
    logits: GpuBuf<'a>,
    argmax_out: GpuBuf<'a>,
    row_tmp: Vec<f32>,
    raw_row: Vec<u8>,
}

impl<'a> DenseRunner<'a> {
    pub fn load(
        ctx: &'a CudaContext,
        kernels: &'a GpuKernels<'a>,
        gguf: &GgufFile,
        readers: Vec<Arc<DirectFileReader>>,
        max_ctx: usize,
    ) -> Result<Self, String> {
        let cfg = DenseConfig::from_gguf(gguf, max_ctx)?;
        let emb_info = gguf.require_tensor("token_embd.weight")?.clone();
        let emb_qt = emb_info.require_quant()?;
        let emb_rb = emb_qt.row_bytes(cfg.n_embd);

        let output_norm = load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor("output_norm.weight")?)?;
        let out_info = gguf.tensor("output.weight").unwrap_or(&emb_info);
        let output = load_tensor_to_gpu(ctx, &readers, out_info)?;

        let mut layers = Vec::with_capacity(cfg.n_phys);
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("blk.{i}.{s}");
            let qn = gguf.tensor(&p("attn_q_norm.weight"));
            let kn = gguf.tensor(&p("attn_k_norm.weight"));
            layers.push(DenseLayer {
                attn_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_norm.weight"))?)?,
                wq: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_q.weight"))?)?,
                wk: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_k.weight"))?)?,
                wv: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_v.weight"))?)?,
                wo: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_output.weight"))?)?,
                q_norm: match qn {
                    Some(t) => Some(load_tensor_f32_to_gpu(ctx, &readers, t)?),
                    None => None,
                },
                k_norm: match kn {
                    Some(t) => Some(load_tensor_f32_to_gpu(ctx, &readers, t)?),
                    None => None,
                },
                ffn_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_norm.weight"))?)?,
                w_gate: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_gate.weight"))?)?,
                w_up: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_up.weight"))?)?,
                w_down: load_tensor_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_down.weight"))?)?,
            });
        }

        let n_log = cfg.n_logical();
        let kv_bytes = cfg.max_ctx * cfg.n_kv * cfg.head_dim * 2;
        let mut k_caches = Vec::with_capacity(n_log);
        let mut v_caches = Vec::with_capacity(n_log);
        for _ in 0..n_log {
            k_caches.push(ctx.alloc(kv_bytes)?);
            v_caches.push(ctx.alloc(kv_bytes)?);
        }

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv * cfg.head_dim;
        Ok(Self {
            x: ctx.alloc(cfg.n_embd * 4)?,
            xb: ctx.alloc(cfg.n_embd * 4)?,
            q: ctx.alloc(q_dim * 4)?,
            k: ctx.alloc(kv_dim * 4)?,
            v: ctx.alloc(kv_dim * 4)?,
            attn_out: ctx.alloc(q_dim * 4)?,
            proj: ctx.alloc(cfg.n_embd * 4)?,
            gate: ctx.alloc(cfg.n_ff * 4)?,
            up: ctx.alloc(cfg.n_ff * 4)?,
            logits: ctx.alloc(cfg.vocab * 4)?,
            argmax_out: ctx.alloc(4)?,
            row_tmp: vec![0.0f32; cfg.n_embd],
            raw_row: vec![0u8; emb_rb],
            cfg,
            ctx,
            kernels,
            readers,
            emb_info,
            output_norm,
            output,
            layers,
            k_caches,
            v_caches,
        })
    }

    pub fn reset_kv(&self) -> Result<(), String> {
        // Logical length is tracked by caller's `pos`; no zero needed beyond position tracking.
        Ok(())
    }

    /// Run one token forward pass. If `compute_logits` is true, returns GPU logits populated.
    pub fn step(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<(), String> {
        if pos >= self.cfg.max_ctx {
            return Err(format!("context limit {} reached", self.cfg.max_ctx));
        }
        // Stream single embedding row straight from SSD (zero RAM/VRAM table duplication!).
        let emb_qt = self.emb_info.require_quant()?;
        let rb = emb_qt.row_bytes(self.cfg.n_embd);
        let row_off = self.emb_info.file_offset + ((token_id as u64) * (rb as u64));
        self.readers[self.emb_info.shard_idx].read_exact_at(row_off, &mut self.raw_row)?;
        dequantize_row(emb_qt, &self.raw_row, &mut self.row_tmp);
        let bytes = unsafe {
            std::slice::from_raw_parts(self.row_tmp.as_ptr() as *const u8, self.cfg.n_embd * 4)
        };
        self.ctx.upload_sync(self.x.ptr, bytes)?;

        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv * self.cfg.head_dim;
        let kq_scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
        let n_log = self.cfg.n_logical();

        for il in 0..n_log {
            let l = &self.layers[il % self.cfg.n_phys];
            self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.attn_norm.ptr, 1, self.cfg.n_embd, self.cfg.eps)?;
            self.kernels.gemv(l.wq.qt, l.wq.buf.ptr, self.xb.ptr, self.q.ptr, q_dim, self.cfg.n_embd)?;
            self.kernels.gemv(l.wk.qt, l.wk.buf.ptr, self.xb.ptr, self.k.ptr, kv_dim, self.cfg.n_embd)?;
            self.kernels.gemv(l.wv.qt, l.wv.buf.ptr, self.xb.ptr, self.v.ptr, kv_dim, self.cfg.n_embd)?;

            if let Some(ref qn) = l.q_norm {
                self.kernels.rmsnorm_f32(self.q.ptr, self.q.ptr, qn.ptr, self.cfg.n_head, self.cfg.head_dim, self.cfg.eps)?;
            }
            if let Some(ref kn) = l.k_norm {
                self.kernels.rmsnorm_f32(self.k.ptr, self.k.ptr, kn.ptr, self.cfg.n_kv, self.cfg.head_dim, self.cfg.eps)?;
            }

            self.kernels.rope_f32(self.q.ptr, self.cfg.head_dim, self.cfg.n_head, pos, self.cfg.n_rot, self.cfg.rope_base, self.cfg.neox_rope)?;
            self.kernels.rope_f32(self.k.ptr, self.cfg.head_dim, self.cfg.n_kv, pos, self.cfg.n_rot, self.cfg.rope_base, self.cfg.neox_rope)?;

            self.kernels.kv_store_f16(
                self.k_caches[il].ptr,
                self.v_caches[il].ptr,
                self.k.ptr,
                self.v.ptr,
                self.cfg.n_kv,
                self.cfg.head_dim,
                self.cfg.max_ctx,
                pos,
            )?;
            self.kernels.attn_decode_f16(
                self.attn_out.ptr,
                self.q.ptr,
                self.k_caches[il].ptr,
                self.v_caches[il].ptr,
                self.cfg.n_head,
                self.cfg.n_kv,
                self.cfg.head_dim,
                pos + 1,
                kq_scale,
                0,
            )?;
            self.kernels.gemv(l.wo.qt, l.wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, self.cfg.n_embd, q_dim)?;
            self.kernels.add_f32(self.x.ptr, self.x.ptr, self.proj.ptr, self.cfg.n_embd)?;

            self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.ffn_norm.ptr, 1, self.cfg.n_embd, self.cfg.eps)?;
            self.kernels.gemv(l.w_gate.qt, l.w_gate.buf.ptr, self.xb.ptr, self.gate.ptr, self.cfg.n_ff, self.cfg.n_embd)?;
            self.kernels.gemv(l.w_up.qt, l.w_up.buf.ptr, self.xb.ptr, self.up.ptr, self.cfg.n_ff, self.cfg.n_embd)?;
            self.kernels.silu_mul_f32(self.gate.ptr, self.gate.ptr, self.up.ptr, self.cfg.n_ff)?;
            self.kernels.gemv(l.w_down.qt, l.w_down.buf.ptr, self.gate.ptr, self.proj.ptr, self.cfg.n_embd, self.cfg.n_ff)?;
            self.kernels.add_f32(self.x.ptr, self.x.ptr, self.proj.ptr, self.cfg.n_embd)?;

            if self.cfg.n_loops > 1
                && (il + 1) % self.cfg.n_phys == 0
                && (il + 1) < n_log
                && !self.cfg.skip_loop_final_norm
            {
                self.kernels.rmsnorm_f32(self.x.ptr, self.x.ptr, self.output_norm.ptr, 1, self.cfg.n_embd, self.cfg.eps)?;
            }
        }

        if compute_logits {
            self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, self.output_norm.ptr, 1, self.cfg.n_embd, self.cfg.eps)?;
            self.kernels.gemv(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.cfg.vocab, self.cfg.n_embd)?;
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
        self.ctx.sync_compute()?;
        self.ctx.download_vec_f32(&self.logits, self.cfg.vocab)
    }
}
