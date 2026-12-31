//! Native Dense Transformer runner on RTX 5070 (PTX JIT):
//! Supports `llama`, `qwen2`, `qwen3`, `mistral`, `nanbeige` (including `num_loops` weight sharing!).

use crate::weight_stream::{try_available_vram, PackKey, PlacementReport, WeightBuf, WeightStore, WeightStreamStats};
use lmx_core::quant::dequantize_row;
use lmx_core::{KvQuant, QuantType};
use lmx_cuda::{CudaContext, CudaGraph, GpuBuf, GpuKernels, PinnedBuf, MAX_BATCH_Q8};
use lmx_io::{DirectFileReader, GgufFile, TensorInfo};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchLogits {
    None,
    Last,
    All,
}

pub(crate) fn choose_max_batch(free_vram: u64, per_tok_bytes: usize, hi_thresh_mb: u64) -> usize {
    if let Ok(v) = std::env::var("LMX_BATCH") {
        if let Ok(n) = v.trim().parse::<usize>() {
            return n.clamp(1, MAX_BATCH_Q8);
        }
    }
    let mb = 1024 * 1024u64;
    if free_vram > hi_thresh_mb * mb + (64 * per_tok_bytes) as u64 {
        MAX_BATCH_Q8
    } else if free_vram > 128 * mb + (32 * per_tok_bytes) as u64 {
        32
    } else if free_vram > 64 * mb + (16 * per_tok_bytes) as u64 {
        16
    } else {
        8
    }
}

pub(crate) const MAX_VERIFY_TOKENS: usize = 32;

/// Grow the verification batch only when the trunk already fits. Leave room
/// for graph capture and avoid trading a resident layer for speculative logits.
pub(crate) fn verify_capacity(spare: u64, vocab: usize, batch: usize, resident: bool) -> usize {
    let room = spare.saturating_sub(128 * 1024 * 1024);
    let limit = if resident { MAX_VERIFY_TOKENS } else { 8 };
    [32, 16, 8, 4, 2].into_iter().find(|&n| {
        n <= limit && n <= batch && (vocab as u64).saturating_mul(4 * n as u64) <= room
    }).unwrap_or(1)
}

pub struct GpuWeight<'a> {
    pub buf: WeightBuf<'a>,
    pub qt: QuantType,
    pub rows: usize,
    pub cols: usize,
}

impl<'a> GpuWeight<'a> {
    fn from_info(buf: WeightBuf<'a>, info: &TensorInfo) -> Result<Self, String> {
        let qt = info.require_quant()?;
        let cols = *info.dims.first().ok_or_else(|| format!("tensor '{}' has no dimensions", info.name))?;
        let rows: usize = info.dims[1..].iter().copied().fold(1usize, |a, b| a * b);
        Ok(Self { buf, qt, rows, cols })
    }
}

/// Register a raw-quant matrix without allocating it. Placement is finalized centrally after
/// the runner's fixed KV/state/scratch allocations exist.
pub fn register_tensor_to_gpu<'a>(store: &mut WeightStore<'a>, pack: PackKey, info: &TensorInfo) -> Result<GpuWeight<'a>, String> {
    let buf = store.register_raw(pack, info)?;
    GpuWeight::from_info(buf, info)
}

/// Chunked upload from DirectFileReader -> GPU VRAM (keeps host RAM spike <= 4 MiB!).
pub fn load_tensor_to_gpu<'a>(ctx: &'a CudaContext, readers: &[Arc<DirectFileReader>], info: &TensorInfo) -> Result<GpuWeight<'a>, String> {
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
    GpuWeight::from_info(WeightBuf::owned(buf), info)
}

pub fn load_tensor_as_f32_vec(readers: &[Arc<DirectFileReader>], info: &TensorInfo) -> Result<Vec<f32>, String> {
    let qt = info.require_quant()?;
    let n = info.n_elems() as usize;
    let mut out = vec![0.0f32; n];
    let cols = *info.dims.first().ok_or_else(|| format!("tensor '{}' has no dimensions", info.name))?;
    if cols == 0 || n % cols != 0 {
        return Err(format!("tensor '{}' has an invalid row layout", info.name));
    }
    let rb = qt.row_bytes(cols);
    let mut raw = vec![0u8; rb];
    let reader = &readers[info.shard_idx];
    for (r_idx, chunk) in out.chunks_exact_mut(cols).enumerate() {
        reader.read_exact_at(info.file_offset + (r_idx * rb) as u64, &mut raw)?;
        dequantize_row(qt, &raw, chunk);
    }
    Ok(out)
}

pub const MAX_FIXED_F32_BYTES: u64 = 16 * 1024 * 1024;

pub(crate) fn checked_fixed_f32_bytes(info: &TensorInfo) -> Result<u64, String> {
    let bytes = info.n_elems().checked_mul(4).ok_or_else(|| format!("tensor '{}' f32 size overflow", info.name))?;
    if bytes > MAX_FIXED_F32_BYTES {
        return Err(format!("fixed-resident f32 tensor '{}' requires {bytes} bytes, above the {} byte small-norm limit; migrate it to a weight pack instead of allocating a whole host Vec", info.name, MAX_FIXED_F32_BYTES));
    }
    Ok(bytes)
}

pub fn load_tensor_f32_to_gpu<'a>(ctx: &'a CudaContext, readers: &[Arc<DirectFileReader>], info: &TensorInfo) -> Result<GpuBuf<'a>, String> {
    checked_fixed_f32_bytes(info)?;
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
    // Per logical layer quantized KV caches (f16 / q8_0 / q4_0)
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
    logits_batch: Option<GpuBuf<'a>>,
    argmax_out: GpuBuf<'a>,
    argmax_batch_out: GpuBuf<'a>,
    d_pos: GpuBuf<'a>,
    embd_pinned: PinnedBuf<'a>,
    pub max_batch: usize,
    pub max_verify: usize,
    kv_quant: KvQuant,
    use_graphs: bool,
    vram_budget_bytes: u64,
    graph_prefill: Option<CudaGraph<'a>>,
    graph_decode: Option<CudaGraph<'a>>,
    row_tmp: Vec<f32>,
    raw_row: Vec<u8>,
    weights: WeightStore<'a>,
}

impl<'a> Drop for DenseRunner<'a> {
    fn drop(&mut self) {
        // Fields drop after this guard. Finish queued work before any fixed buffer, graph, pack,
        // or expert allocation can be released; WeightStore::drop alone would run too late.
        self.ctx.sync_before_drop();
    }
}

impl<'a> DenseRunner<'a> {
    pub fn load(ctx: &'a CudaContext, kernels: &'a GpuKernels<'a>, gguf: &GgufFile, readers: Vec<Arc<DirectFileReader>>, max_ctx: usize, kv_quant: KvQuant, vram_budget_bytes: u64, ram_cap_bytes: u64) -> Result<Self, String> {
        let cfg = DenseConfig::from_gguf(gguf, max_ctx)?;
        let kv_quant = kv_quant.effective_for(cfg.head_dim);
        let emb_info = gguf.require_tensor("token_embd.weight")?.clone();
        let emb_qt = emb_info.require_quant()?;
        let emb_rb = emb_qt.row_bytes(cfg.n_embd);

        let mut weights = WeightStore::new(ctx, readers.clone())?;
        // Small norms/control tensors remain fixed resident and are included in actual free-VRAM
        // and RSS measurements at finalization. Every large matrix is pack-managed.
        let output_norm = load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor("output_norm.weight")?)?;
        let out_info = gguf.tensor("output.weight").unwrap_or(&emb_info);
        let output_pack = weights.create_pack("output")?;
        let mut output = register_tensor_to_gpu(&mut weights, output_pack, out_info)?;

        let mut layers = Vec::with_capacity(cfg.n_phys);
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("blk.{i}.{s}");
            let qn = gguf.tensor(&p("attn_q_norm.weight"));
            let kn = gguf.tensor(&p("attn_k_norm.weight"));
            let pack = weights.create_pack(format!("dense layer {i}"))?;
            layers.push(DenseLayer {
                attn_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_norm.weight"))?)?,
                wq: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_q.weight"))?)?,
                wk: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_k.weight"))?)?,
                wv: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_v.weight"))?)?,
                wo: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_output.weight"))?)?,
                q_norm: match qn {
                    Some(t) => Some(load_tensor_f32_to_gpu(ctx, &readers, t)?),
                    None => None,
                },
                k_norm: match kn {
                    Some(t) => Some(load_tensor_f32_to_gpu(ctx, &readers, t)?),
                    None => None,
                },
                ffn_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_norm.weight"))?)?,
                w_gate: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_gate.weight"))?)?,
                w_up: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_up.weight"))?)?,
                w_down: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_down.weight"))?)?,
            });
        }

        let n_log = cfg.n_logical();
        let kv_bytes = kv_quant.cache_bytes(cfg.max_ctx, cfg.n_kv, cfg.head_dim);
        let mut k_caches = Vec::with_capacity(n_log);
        let mut v_caches = Vec::with_capacity(n_log);
        for _ in 0..n_log {
            k_caches.push(ctx.alloc(kv_bytes)?);
            v_caches.push(ctx.alloc(kv_bytes)?);
        }

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv * cfg.head_dim;
        let per_tok = (cfg.n_embd * 3 + q_dim * 2 + kv_dim * 2 + cfg.n_ff * 2) * 4;
        let available = try_available_vram(ctx, vram_budget_bytes)?;
        let pack_reserve = if weights.total_bytes() <= available { weights.total_bytes() } else { weights.max_pack_bytes() as u64 };
        if pack_reserve > available {
            return Err(format!("dense active weight pack needs {pack_reserve} bytes but only {available} bytes of VRAM remain"));
        }
        let scratch_budget = available.saturating_sub(pack_reserve);
        let fixed_scratch = (cfg.vocab * 4 + MAX_VERIFY_TOKENS * 4 + 8) as u64;
        let mut max_batch = choose_max_batch(scratch_budget, per_tok, 192);
        while max_batch > 1 && (per_tok * max_batch) as u64 + fixed_scratch > scratch_budget {
            max_batch /= 2;
        }
        if (per_tok * max_batch) as u64 + fixed_scratch > scratch_budget {
            return Err(format!("dense KV/scratch/workingset exceeds the {vram_budget_bytes}-byte VRAM budget"));
        }
        let spare = scratch_budget - (per_tok * max_batch) as u64 - fixed_scratch;
        let max_verify = crate::dense::verify_capacity(spare, cfg.vocab, max_batch, weights.total_bytes() <= available);
        let logits_batch = if max_verify > 1 { Some(ctx.alloc(max_verify * cfg.vocab * 4)?) } else { None };

        // Allocate every fixed scratch/host buffer before placement so actual free VRAM and RSS
        // include them. Full-VRAM mode keeps the existing graph and batched paths.
        let x = ctx.alloc(max_batch * cfg.n_embd * 4)?;
        let xb = ctx.alloc(max_batch * cfg.n_embd * 4)?;
        let q = ctx.alloc(max_batch * q_dim * 4)?;
        let k = ctx.alloc(max_batch * kv_dim * 4)?;
        let v = ctx.alloc(max_batch * kv_dim * 4)?;
        let attn_out = ctx.alloc(max_batch * q_dim * 4)?;
        let proj = ctx.alloc(max_batch * cfg.n_embd * 4)?;
        let gate = ctx.alloc(max_batch * cfg.n_ff * 4)?;
        let up = ctx.alloc(max_batch * cfg.n_ff * 4)?;
        let logits = ctx.alloc(cfg.vocab * 4)?;
        let argmax_out = ctx.alloc(4)?;
        let argmax_batch_out = ctx.alloc(MAX_VERIFY_TOKENS * 4)?;
        let d_pos = ctx.alloc(4)?;
        let mut embd_pinned = ctx.alloc_pinned(max_batch * cfg.n_embd * 4 + 16)?;
        embd_pinned.as_mut_slice().fill(0);
        let row_tmp = vec![0.0f32; max_batch * cfg.n_embd];
        let raw_row = vec![0u8; emb_rb];

        weights.finalize(vram_budget_bytes, ram_cap_bytes)?;
        weights.bind_resident(&mut output.buf);
        for l in &mut layers {
            for w in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.w_gate, &mut l.w_up, &mut l.w_down] {
                weights.bind_resident(&mut w.buf);
            }
        }
        let use_graphs = ctx.supports_graphs() && std::env::var("LMX_NO_GRAPH").is_err() && !weights.is_streaming();
        Ok(Self {
            x,
            xb,
            q,
            k,
            v,
            attn_out,
            proj,
            gate,
            up,
            logits,
            logits_batch,
            argmax_out,
            argmax_batch_out,
            d_pos,
            embd_pinned,
            max_batch,
            max_verify,
            kv_quant,
            use_graphs,
            vram_budget_bytes,
            graph_prefill: None,
            graph_decode: None,
            row_tmp,
            raw_row,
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
            weights,
        })
    }

    pub fn reset_kv(&self) -> Result<(), String> {
        // Logical length is tracked by caller's `pos`; no zero needed beyond position tracking.
        Ok(())
    }

    fn resolve_layer(&mut self, index: usize) -> Result<(), String> {
        let key = self.layers[index].wq.buf.pack_key().ok_or_else(|| "dense layer weight is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        let l = &mut self.layers[index];
        for w in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.w_gate, &mut l.w_up, &mut l.w_down] {
            w.buf.bind(base);
        }
        Ok(())
    }

    fn resolve_output(&mut self) -> Result<(), String> {
        let key = self.output.buf.pack_key().ok_or_else(|| "dense output weight is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        self.output.buf.bind(base);
        Ok(())
    }

    pub fn weight_placement(&self) -> PlacementReport {
        self.weights.placement()
    }

    pub fn weight_stats(&self) -> WeightStreamStats {
        self.weights.stats()
    }

    pub fn reset_weight_stats(&mut self) {
        self.weights.reset_stats();
    }

    fn vram_used(&self) -> Result<u64, String> {
        let (free, total) = self.ctx.try_mem_info()?;
        Ok(total.saturating_sub(free))
    }

    fn check_vram_after_graph(&self, graph: &str, used_before: u64) -> Result<(), String> {
        let used = self.vram_used()?;
        // Memory other applications took before the capture is not the graph's doing.
        if used > self.vram_budget_bytes && used.saturating_sub(used_before) > 128 * 1024 * 1024 {
            return Err(format!("{graph} capture raises actual VRAM to {used} bytes, above the {}-byte budget", self.vram_budget_bytes));
        }
        Ok(())
    }

    fn emit_forward(&mut self, compute_logits: bool) -> Result<(), String> {
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kq_scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
        let n_log = self.cfg.n_logical();
        let ne = self.cfg.n_embd;
        let mut pre_quant_ready = false;

        for il in 0..n_log {
            self.resolve_layer(il % self.cfg.n_phys)?;
            let l = &self.layers[il % self.cfg.n_phys];
            let qkv_dp4a = GpuKernels::is_dp4a_supported(l.wq.qt, l.wq.cols) && GpuKernels::is_dp4a_supported(l.wk.qt, l.wk.cols) && GpuKernels::is_dp4a_supported(l.wv.qt, l.wv.cols);
            if qkv_dp4a {
                if !pre_quant_ready {
                    self.kernels.rmsnorm_quant_q8_32_f32(self.x.ptr, l.attn_norm.ptr, ne, self.cfg.eps)?;
                }
                self.kernels.gemv_prequant(l.wq.qt, l.wq.buf.ptr, self.xb.ptr, self.q.ptr, l.wq.rows, l.wq.cols)?;
                self.kernels.gemv_prequant(l.wk.qt, l.wk.buf.ptr, self.xb.ptr, self.k.ptr, l.wk.rows, l.wk.cols)?;
                self.kernels.gemv_prequant(l.wv.qt, l.wv.buf.ptr, self.xb.ptr, self.v.ptr, l.wv.rows, l.wv.cols)?;
            } else {
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.attn_norm.ptr, 1, ne, self.cfg.eps)?;
                let any_dp4a = GpuKernels::is_dp4a_supported(l.wq.qt, l.wq.cols)
                    || GpuKernels::is_dp4a_supported(l.wk.qt, l.wk.cols)
                    || GpuKernels::is_dp4a_supported(l.wv.qt, l.wv.cols);
                if any_dp4a {
                    self.kernels.quantize_q8_32(self.xb.ptr, ne)?;
                }
                for (w, dst) in [(&l.wq, self.q.ptr), (&l.wk, self.k.ptr), (&l.wv, self.v.ptr)] {
                    if GpuKernels::is_dp4a_supported(w.qt, w.cols) {
                        self.kernels.gemv_prequant(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols)?;
                    } else {
                        self.kernels.gemv(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols)?;
                    }
                }
            }

            if let Some(ref qn) = l.q_norm {
                self.kernels.rmsnorm_f32(self.q.ptr, self.q.ptr, qn.ptr, self.cfg.n_head, self.cfg.head_dim, self.cfg.eps)?;
            }
            if let Some(ref kn) = l.k_norm {
                self.kernels.rmsnorm_f32(self.k.ptr, self.k.ptr, kn.ptr, self.cfg.n_kv, self.cfg.head_dim, self.cfg.eps)?;
            }

            self.kernels.rope_dpos_f32(self.q.ptr, self.cfg.head_dim, self.cfg.n_head, self.d_pos.ptr, self.cfg.n_rot, self.cfg.rope_base, self.cfg.neox_rope)?;
            self.kernels.rope_dpos_f32(self.k.ptr, self.cfg.head_dim, self.cfg.n_kv, self.d_pos.ptr, self.cfg.n_rot, self.cfg.rope_base, self.cfg.neox_rope)?;

            self.kernels.kv_store_dpos_q(
                self.kv_quant,
                self.k_caches[il].ptr,
                self.v_caches[il].ptr,
                self.k.ptr,
                self.v.ptr,
                self.cfg.n_kv,
                self.cfg.head_dim,
                self.cfg.max_ctx,
                self.d_pos.ptr,
            )?;
            self.kernels.attn_decode_dpos_q(
                self.kv_quant,
                self.attn_out.ptr,
                self.q.ptr,
                self.k_caches[il].ptr,
                self.v_caches[il].ptr,
                self.cfg.n_head,
                self.cfg.n_kv,
                self.cfg.head_dim,
                self.d_pos.ptr,
                kq_scale,
                0,
            )?;
            self.kernels.gemv(l.wo.qt, l.wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, ne, q_dim)?;
            self.kernels.add_f32(self.x.ptr, self.x.ptr, self.proj.ptr, ne)?;

            let gu_dp4a = GpuKernels::is_dp4a_supported(l.w_gate.qt, l.w_gate.cols)
                && GpuKernels::is_dp4a_supported(l.w_up.qt, l.w_up.cols);
            if gu_dp4a {
                self.kernels.rmsnorm_quant_q8_32_f32(self.x.ptr, l.ffn_norm.ptr, ne, self.cfg.eps)?;
                self.kernels.gemv_prequant(l.w_gate.qt, l.w_gate.buf.ptr, self.xb.ptr, self.gate.ptr, l.w_gate.rows, l.w_gate.cols)?;
                self.kernels.gemv_prequant(l.w_up.qt, l.w_up.buf.ptr, self.xb.ptr, self.up.ptr, l.w_up.rows, l.w_up.cols)?;
            } else {
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.ffn_norm.ptr, 1, ne, self.cfg.eps)?;
                let any_gu = GpuKernels::is_dp4a_supported(l.w_gate.qt, l.w_gate.cols)
                    || GpuKernels::is_dp4a_supported(l.w_up.qt, l.w_up.cols);
                if any_gu {
                    self.kernels.quantize_q8_32(self.xb.ptr, ne)?;
                }
                for (w, dst) in [(&l.w_gate, self.gate.ptr), (&l.w_up, self.up.ptr)] {
                    if GpuKernels::is_dp4a_supported(w.qt, w.cols) {
                        self.kernels.gemv_prequant(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols)?;
                    } else {
                        self.kernels.gemv(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols)?;
                    }
                }
            }

            if GpuKernels::is_dp4a_supported(l.w_down.qt, l.w_down.cols) {
                self.kernels.silu_mul_quant_q8_32_f32(self.gate.ptr, self.up.ptr, self.cfg.n_ff)?;
                self.kernels.gemv_prequant(l.w_down.qt, l.w_down.buf.ptr, self.gate.ptr, self.proj.ptr, l.w_down.rows, l.w_down.cols)?;
            } else {
                self.kernels.silu_mul_f32(self.gate.ptr, self.gate.ptr, self.up.ptr, self.cfg.n_ff)?;
                self.kernels.gemv(l.w_down.qt, l.w_down.buf.ptr, self.gate.ptr, self.proj.ptr, l.w_down.rows, l.w_down.cols)?;
            }
            self.kernels.add_f32(self.x.ptr, self.x.ptr, self.proj.ptr, ne)?;

            let loop_norm = self.cfg.n_loops > 1
                && (il + 1) % self.cfg.n_phys == 0
                && (il + 1) < n_log
                && !self.cfg.skip_loop_final_norm;
            pre_quant_ready = false;
            if loop_norm {
                self.kernels.rmsnorm_f32(self.x.ptr, self.x.ptr, self.output_norm.ptr, 1, ne, self.cfg.eps)?;
            }
        }

        if compute_logits {
            self.resolve_output()?;
            if GpuKernels::is_dp4a_supported(self.output.qt, self.output.cols) {
                if !pre_quant_ready {
                    self.kernels.rmsnorm_quant_q8_32_f32(self.x.ptr, self.output_norm.ptr, ne, self.cfg.eps)?;
                }
                self.kernels.gemv_prequant(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.output.rows, self.output.cols)?;
            } else {
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, self.output_norm.ptr, 1, ne, self.cfg.eps)?;
                self.kernels.gemv(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.output.rows, self.output.cols)?;
            }
        }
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
        dequantize_row(emb_qt, &self.raw_row, &mut self.row_tmp[..self.cfg.n_embd]);

        let embd_bytes = self.cfg.n_embd * 4;
        let bytes = unsafe {
            std::slice::from_raw_parts(self.row_tmp.as_ptr() as *const u8, embd_bytes)
        };
        let pos_bytes = (pos as u32).to_le_bytes();
        // Ensure prior async H2D from embd_pinned completed before overwriting.
        self.ctx.sync_compute()?;
        let pin = self.embd_pinned.as_mut_slice();
        pin[..embd_bytes].copy_from_slice(bytes);
        pin[embd_bytes..embd_bytes + 4].copy_from_slice(&pos_bytes);
        let pin_ptr = self.embd_pinned.ptr;
        self.ctx.upload_async(self.x.ptr, pin_ptr, embd_bytes, self.ctx.compute_stream)?;
        self.ctx.upload_async(self.d_pos.ptr, unsafe { pin_ptr.add(embd_bytes) }, 4, self.ctx.compute_stream)?;

        if self.use_graphs {
            if compute_logits {
                if self.graph_decode.is_none() {
                    let ctx = self.ctx;
                    let used_before = self.vram_used()?;
                    let g = ctx.capture_graph(|| self.emit_forward(true))?;
                    self.check_vram_after_graph("Dense decode graph", used_before)?;
                    self.graph_decode = Some(g);
                }
                self.ctx.launch_graph(self.graph_decode.as_ref().unwrap())?;
            } else {
                if self.graph_prefill.is_none() {
                    let ctx = self.ctx;
                    let used_before = self.vram_used()?;
                    let g = ctx.capture_graph(|| self.emit_forward(false))?;
                    self.check_vram_after_graph("Dense prefill graph", used_before)?;
                    self.graph_prefill = Some(g);
                }
                self.ctx.launch_graph(self.graph_prefill.as_ref().unwrap())?;
            }
            return Ok(());
        }
        self.emit_forward(compute_logits)
    }

    /// Batched multi-token forward pass (prefill chunks & speculative PLD verification).
    /// Reads each weight matrix ONCE per `B_TILE = 8` tokens (L2-shared across `batch <= max_batch`).
    pub fn forward_batch(&mut self, tokens: &[u32], start_pos: usize, logits_mode: BatchLogits) -> Result<(), String> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(());
        }
        if batch == 1 && logits_mode != BatchLogits::All {
            return self.step(tokens[0], start_pos, logits_mode == BatchLogits::Last);
        }
        if batch > self.max_batch {
            return Err(format!("batch {batch} exceeds max_batch {}", self.max_batch));
        }
        if logits_mode == BatchLogits::All && batch > self.max_verify {
            return Err(format!("verify batch {batch} exceeds max_verify {}", self.max_verify));
        }
        if start_pos + batch > self.cfg.max_ctx {
            return Err(format!("context limit {} reached", self.cfg.max_ctx));
        }

        let emb_qt = self.emb_info.require_quant()?;
        let ne = self.cfg.n_embd;
        let rb = emb_qt.row_bytes(ne);
        let reader = &self.readers[self.emb_info.shard_idx];
        for (b, &tok) in tokens.iter().enumerate() {
            if let Some(prev) = tokens[..b].iter().position(|&t| t == tok) {
                self.row_tmp.copy_within(prev * ne..(prev + 1) * ne, b * ne);
                continue;
            }
            let row_off = self.emb_info.file_offset + (tok as u64) * (rb as u64);
            reader.read_exact_at(row_off, &mut self.raw_row)?;
            dequantize_row(emb_qt, &self.raw_row, &mut self.row_tmp[b * ne..(b + 1) * ne]);
        }

        let embd_bytes = batch * ne * 4;
        let raw_bytes = unsafe {
            std::slice::from_raw_parts(self.row_tmp.as_ptr() as *const u8, embd_bytes)
        };
        self.ctx.sync_compute()?;
        self.embd_pinned.as_mut_slice()[..embd_bytes].copy_from_slice(raw_bytes);
        self.ctx.upload_async(self.x.ptr, self.embd_pinned.ptr, embd_bytes, self.ctx.compute_stream)?;

        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kq_scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
        let n_log = self.cfg.n_logical();

        for il in 0..n_log {
            self.resolve_layer(il % self.cfg.n_phys)?;
            let l = &self.layers[il % self.cfg.n_phys];
            let qkv_dp4a = GpuKernels::is_dp4a_supported(l.wq.qt, l.wq.cols) && GpuKernels::is_dp4a_supported(l.wk.qt, l.wk.cols) && GpuKernels::is_dp4a_supported(l.wv.qt, l.wv.cols);
            if qkv_dp4a && ne <= 8192 {
                self.kernels.rmsnorm_quant_q8_32_batch_f32(self.x.ptr, l.attn_norm.ptr, ne, self.cfg.eps, batch)?;
                self.kernels.gemm_prequant(l.wq.qt, l.wq.buf.ptr, self.xb.ptr, self.q.ptr, l.wq.rows, l.wq.cols, batch)?;
                self.kernels.gemm_prequant(l.wk.qt, l.wk.buf.ptr, self.xb.ptr, self.k.ptr, l.wk.rows, l.wk.cols, batch)?;
                self.kernels.gemm_prequant(l.wv.qt, l.wv.buf.ptr, self.xb.ptr, self.v.ptr, l.wv.rows, l.wv.cols, batch)?;
            } else {
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.attn_norm.ptr, batch, ne, self.cfg.eps)?;
                self.kernels.quantize_q8_32_batch(self.xb.ptr, ne, batch)?;
                for (w, dst) in [(&l.wq, self.q.ptr), (&l.wk, self.k.ptr), (&l.wv, self.v.ptr)] {
                    if GpuKernels::is_dp4a_supported(w.qt, w.cols) {
                        self.kernels.gemm_prequant(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols, batch)?;
                    } else {
                        self.kernels.gemm(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols, batch)?;
                    }
                }
            }

            if let Some(ref qn) = l.q_norm {
                self.kernels.rmsnorm_f32(self.q.ptr, self.q.ptr, qn.ptr, batch * self.cfg.n_head, self.cfg.head_dim, self.cfg.eps)?;
            }
            if let Some(ref kn) = l.k_norm {
                self.kernels.rmsnorm_f32(self.k.ptr, self.k.ptr, kn.ptr, batch * self.cfg.n_kv, self.cfg.head_dim, self.cfg.eps)?;
            }

            self.kernels.rope_batch_f32(self.q.ptr, self.cfg.head_dim, self.cfg.n_head, start_pos, self.cfg.n_rot, self.cfg.rope_base, self.cfg.neox_rope, batch)?;
            self.kernels.rope_batch_f32(self.k.ptr, self.cfg.head_dim, self.cfg.n_kv, start_pos, self.cfg.n_rot, self.cfg.rope_base, self.cfg.neox_rope, batch)?;

            self.kernels.kv_store_batch_q(
                self.kv_quant,
                self.k_caches[il].ptr,
                self.v_caches[il].ptr,
                self.k.ptr,
                self.v.ptr,
                self.cfg.n_kv,
                self.cfg.head_dim,
                self.cfg.max_ctx,
                start_pos,
                batch,
            )?;
            self.kernels.attn_prefill_batch_q(
                self.kv_quant,
                self.attn_out.ptr,
                self.q.ptr,
                self.k_caches[il].ptr,
                self.v_caches[il].ptr,
                self.cfg.n_head,
                self.cfg.n_kv,
                self.cfg.head_dim,
                start_pos,
                batch,
                kq_scale,
                0,
            )?;
            self.kernels.gemm(l.wo.qt, l.wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, ne, q_dim, batch)?;
            self.kernels.add_f32(self.x.ptr, self.x.ptr, self.proj.ptr, batch * ne)?;

            let gu_dp4a = GpuKernels::is_dp4a_supported(l.w_gate.qt, l.w_gate.cols)
                && GpuKernels::is_dp4a_supported(l.w_up.qt, l.w_up.cols);
            if gu_dp4a && ne <= 8192 {
                self.kernels.rmsnorm_quant_q8_32_batch_f32(self.x.ptr, l.ffn_norm.ptr, ne, self.cfg.eps, batch)?;
                self.kernels.gemm_prequant(l.w_gate.qt, l.w_gate.buf.ptr, self.xb.ptr, self.gate.ptr, l.w_gate.rows, l.w_gate.cols, batch)?;
                self.kernels.gemm_prequant(l.w_up.qt, l.w_up.buf.ptr, self.xb.ptr, self.up.ptr, l.w_up.rows, l.w_up.cols, batch)?;
            } else {
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.ffn_norm.ptr, batch, ne, self.cfg.eps)?;
                self.kernels.quantize_q8_32_batch(self.xb.ptr, ne, batch)?;
                for (w, dst) in [(&l.w_gate, self.gate.ptr), (&l.w_up, self.up.ptr)] {
                    if GpuKernels::is_dp4a_supported(w.qt, w.cols) {
                        self.kernels.gemm_prequant(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols, batch)?;
                    } else {
                        self.kernels.gemm(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols, batch)?;
                    }
                }
            }

            if GpuKernels::is_dp4a_supported(l.w_down.qt, l.w_down.cols) {
                self.kernels.silu_mul_quant_q8_32_batch_f32(self.gate.ptr, self.up.ptr, self.cfg.n_ff, batch)?;
                self.kernels.gemm_prequant(l.w_down.qt, l.w_down.buf.ptr, self.gate.ptr, self.proj.ptr, l.w_down.rows, l.w_down.cols, batch)?;
            } else {
                self.kernels.silu_mul_f32(self.gate.ptr, self.gate.ptr, self.up.ptr, batch * self.cfg.n_ff)?;
                self.kernels.gemm(l.w_down.qt, l.w_down.buf.ptr, self.gate.ptr, self.proj.ptr, l.w_down.rows, l.w_down.cols, batch)?;
            }
            self.kernels.add_f32(self.x.ptr, self.x.ptr, self.proj.ptr, batch * ne)?;

            let loop_norm = self.cfg.n_loops > 1
                && (il + 1) % self.cfg.n_phys == 0
                && (il + 1) < n_log
                && !self.cfg.skip_loop_final_norm;
            if loop_norm {
                self.kernels.rmsnorm_f32(self.x.ptr, self.x.ptr, self.output_norm.ptr, batch, ne, self.cfg.eps)?;
            }
        }

        if logits_mode != BatchLogits::None {
            self.resolve_output()?;
        }
        match logits_mode {
            BatchLogits::None => {}
            BatchLogits::Last => {
                let last_x = self.x.ptr + ((batch - 1) * ne * 4) as u64;
                if GpuKernels::is_dp4a_supported(self.output.qt, self.output.cols) && ne <= 8192 {
                    self.kernels.rmsnorm_quant_q8_32_f32(last_x, self.output_norm.ptr, ne, self.cfg.eps)?;
                    self.kernels.gemv_prequant(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.output.rows, self.output.cols)?;
                } else {
                    self.kernels.rmsnorm_f32(self.xb.ptr, last_x, self.output_norm.ptr, 1, ne, self.cfg.eps)?;
                    self.kernels.gemv(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.output.rows, self.output.cols)?;
                }
            }
            BatchLogits::All => {
                let lb = self.logits_batch.as_ref().ok_or("logits_batch not allocated")?;
                if GpuKernels::is_dp4a_supported(self.output.qt, self.output.cols) && ne <= 8192 {
                    self.kernels.rmsnorm_quant_q8_32_batch_f32(self.x.ptr, self.output_norm.ptr, ne, self.cfg.eps, batch)?;
                    self.kernels.gemm_prequant(self.output.qt, self.output.buf.ptr, self.xb.ptr, lb.ptr, self.output.rows, self.output.cols, batch)?;
                } else {
                    self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, self.output_norm.ptr, batch, ne, self.cfg.eps)?;
                    self.kernels.gemm(self.output.qt, self.output.buf.ptr, self.xb.ptr, lb.ptr, self.output.rows, self.output.cols, batch)?;
                }
            }
        }
        Ok(())
    }

    pub fn argmax_batch_gpu(&self, count: usize) -> Result<Vec<u32>, String> {
        if count > self.max_verify {
            return Err(format!("argmax batch {count} exceeds capacity {}", self.max_verify));
        }
        let lb = self.logits_batch.as_ref().ok_or("logits_batch not allocated")?;
        self.kernels.argmax_batch_f32(self.argmax_batch_out.ptr, lb.ptr, self.cfg.vocab, count)?;
        let mut raw = vec![0u8; count * 4];
        self.ctx.download_sync(&mut raw, self.argmax_batch_out.ptr)?;
        Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub(crate) fn logits_info(&self) -> (u64, usize) {
        (self.logits.ptr, self.cfg.vocab)
    }

    pub fn argmax_gpu(&self) -> Result<u32, String> {
        self.kernels.argmax_f32(self.argmax_out.ptr, self.logits.ptr, self.cfg.vocab)?;
        let mut b = [0u8; 4];
        self.ctx.download_sync(&mut b, self.argmax_out.ptr)?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn download_logits(&self) -> Result<Vec<f32>, String> {
        self.ctx.download_vec_f32(&self.logits, self.cfg.vocab)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_respects_batch_capacity_and_spill_headroom() {
        let mib = 1024 * 1024;
        assert_eq!(verify_capacity(128 * mib, 131072, 64, true), 1);
        assert_eq!(verify_capacity(132 * mib, 131072, 64, true), 8);
        assert_eq!(verify_capacity(160 * mib, 131072, 64, true), 32);
        assert_eq!(verify_capacity(160 * mib, 131072, 16, true), 16);
        assert_eq!(verify_capacity(160 * mib, 131072, 64, false), 8);
    }

    fn f32_tensor(elems: usize) -> TensorInfo {
        TensorInfo { name: "norm".into(), dims: vec![elems], raw_type: QuantType::F32 as u32, quant: Some(QuantType::F32), shard_idx: 0, file_offset: 0, byte_len: (elems * 4) as u64 }
    }

    #[test]
    fn fixed_f32_limit_is_exact_and_fail_closed() {
        let exact = MAX_FIXED_F32_BYTES as usize / 4;
        assert_eq!(checked_fixed_f32_bytes(&f32_tensor(exact)).unwrap(), MAX_FIXED_F32_BYTES);
        let err = checked_fixed_f32_bytes(&f32_tensor(exact + 1)).unwrap_err();
        assert!(err.contains("small-norm limit"));
    }
}
