//! Native `muse-glimmer` (Meta Muse Glimmer 1.5 30B / 28B Dense) runner on RTX 5070:
//! - Direct-NVMe `token_embd.weight` streaming (saves 422 MiB VRAM; reads ~2.1 KiB/token)
//! - Unweighted RMSNorm after embedding lookup (`rms_eps = 1e-5`)
//! - Pre/post sandwich RMSNorm (`post_norm_eps = 1e-8` per `muse-glimmer.cpp`)
//! - Per-head QK-norm (`attn_q_norm`, `attn_k_norm`)
//! - Interleaved (NORM) RoPE on SWA layers (`swa_pattern[il] == true`), NoPE on full layers
//! - Sigmoid attention output gate (`sigmoid(wqkv_gate @ attn_inp) * attn_out`) before `wo`
//! - Final `logit_scale` + tanh `final_logit_softcapping`

use crate::dense::{choose_max_batch, load_tensor_f32_to_gpu, register_tensor_to_gpu, BatchLogits, GpuWeight, MAX_VERIFY_TOKENS};
use crate::weight_stream::{try_available_vram, PlacementReport, WeightStore, WeightStreamStats};
use lmx_core::quant::dequantize_row;
use lmx_core::{KvQuant, QuantType};
use lmx_cuda::{CudaContext, CudaGraph, GpuBuf, GpuKernels, PinnedBuf};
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

fn muse_weights<'a, 'b>(l: &'b mut MuseLayer<'a>) -> [&'b mut GpuWeight<'a>; 8] {
    [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.w_attn_gate, &mut l.wo, &mut l.w_gate, &mut l.w_up, &mut l.w_down]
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
    logits_batch: Option<GpuBuf<'a>>,
    argmax_out: GpuBuf<'a>,
    argmax_batch_out: GpuBuf<'a>,
    d_pos: GpuBuf<'a>,
    embd_pinned: PinnedBuf<'a>,
    pub max_batch: usize,
    pub max_verify: usize,
    use_graphs: bool,
    vram_budget_bytes: u64,
    kv_quant: KvQuant,
    graph_prefill: Option<CudaGraph<'a>>,
    graph_decode: Option<CudaGraph<'a>>,
    weights: WeightStore<'a>,
}

impl<'a> Drop for MuseGlimmerRunner<'a> {
    fn drop(&mut self) {
        // Fields drop after this guard. Finish queued work before any fixed buffer, graph, pack,
        // or expert allocation can be released; WeightStore::drop alone would run too late.
        self.ctx.sync_before_drop();
    }
}

#[inline]
fn is_dp4a_qt(qt: QuantType, cols: usize) -> bool {
    GpuKernels::is_dp4a_supported(qt, cols)
}

impl<'a> MuseGlimmerRunner<'a> {
    pub fn load(ctx: &'a CudaContext, kernels: &'a GpuKernels<'a>, gguf: &GgufFile, readers: Vec<Arc<DirectFileReader>>, max_ctx: usize, kv_quant: KvQuant, vram_budget_bytes: u64, ram_cap_bytes: u64) -> Result<Self, String> {
        let cfg = MuseGlimmerConfig::from_gguf(gguf, max_ctx)?;
        let kv_quant = kv_quant.effective_for(cfg.head_dim);

        let embd_t = gguf.require_tensor("token_embd.weight")?;
        let embd_qt = embd_t.require_quant()?;
        let embd_row_bytes = embd_qt.row_bytes(cfg.n_embd);
        let embd_reader = readers[embd_t.shard_idx].clone();
        let embd_offset = embd_t.file_offset;

        let mut weights = WeightStore::new(ctx, readers.clone())?;
        let ones = vec![1.0f32; cfg.n_embd];
        let ones_embd = ctx.upload_vec_f32(&ones)?;
        let output_norm = load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor("output_norm.weight")?)?;
        let pack = weights.create_pack("output")?;
        let mut output = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor("output.weight")?)?;

        let kv_bytes = kv_quant.cache_bytes(cfg.max_ctx, cfg.n_kv, cfg.head_dim);
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let pack = weights.create_pack(format!("muse layer {i}"))?;
            layers.push(MuseLayer {
                attn_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_norm.weight"))?)?,
                attn_post_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("post_attention_norm.weight"))?)?,
                wq: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_q.weight"))?)?,
                wk: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_k.weight"))?)?,
                wv: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_v.weight"))?)?,
                w_attn_gate: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_gate.weight"))?)?,
                wo: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_output.weight"))?)?,
                q_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_q_norm.weight"))?)?,
                k_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_k_norm.weight"))?)?,
                ffn_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_norm.weight"))?)?,
                ffn_post_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("post_ffw_norm.weight"))?)?,
                w_gate: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_gate.weight"))?)?,
                w_up: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_up.weight"))?)?,
                w_down: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_down.weight"))?)?,
                k_cache: ctx.alloc(kv_bytes)?,
                v_cache: ctx.alloc(kv_bytes)?,
            });
        }

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv * cfg.head_dim;
        let any_wdown_slow = layers.iter().any(|l| !is_dp4a_qt(l.w_down.qt, l.w_down.cols));
        let ff_hid_mult = if any_wdown_slow { 1 } else { 0 };
        let per_tok = (cfg.n_embd * 3 + q_dim * 3 + kv_dim * 2 + cfg.n_ff * (2 + ff_hid_mult)) * 4;
        let available = try_available_vram(ctx, vram_budget_bytes)?;
        let pack_reserve = if weights.total_bytes() <= available { weights.total_bytes() } else { weights.max_pack_bytes() as u64 };
        if pack_reserve > available {
            return Err(format!("Muse active weight pack needs {pack_reserve} bytes but only {available} bytes of VRAM remain"));
        }
        let scratch_budget = available.saturating_sub(pack_reserve);
        let fixed_scratch = (cfg.vocab * 4 + MAX_VERIFY_TOKENS * 4 + 8 + if any_wdown_slow { 0 } else { cfg.n_ff * 4 }) as u64;
        let mut max_batch = choose_max_batch(scratch_budget, per_tok, 256);
        while max_batch > 1 && (per_tok * max_batch) as u64 + fixed_scratch > scratch_budget {
            max_batch /= 2;
        }
        if (per_tok * max_batch) as u64 + fixed_scratch > scratch_budget {
            return Err(format!("Muse KV/scratch/working set exceeds the {vram_budget_bytes}-byte VRAM budget"));
        }
        let spare = scratch_budget - (per_tok * max_batch) as u64 - fixed_scratch;
        let max_verify = crate::dense::verify_capacity(spare, cfg.vocab, max_batch, weights.total_bytes() <= available);
        let logits_batch = if max_verify > 1 { Some(ctx.alloc(max_verify * cfg.vocab * 4)?) } else { None };
        let ff_hid_elems = if any_wdown_slow { max_batch * cfg.n_ff } else { cfg.n_ff };

        let x = ctx.alloc(max_batch * cfg.n_embd * 4)?;
        let xb = ctx.alloc(max_batch * cfg.n_embd * 4)?;
        let q = ctx.alloc(max_batch * q_dim * 4)?;
        let k = ctx.alloc(max_batch * kv_dim * 4)?;
        let v = ctx.alloc(max_batch * kv_dim * 4)?;
        let attn_gate = ctx.alloc(max_batch * q_dim * 4)?;
        let attn_out = ctx.alloc(max_batch * q_dim * 4)?;
        let proj = ctx.alloc(max_batch * cfg.n_embd * 4)?;
        let ff_gate = ctx.alloc(max_batch * cfg.n_ff * 4)?;
        let ff_up = ctx.alloc(max_batch * cfg.n_ff * 4)?;
        let ff_hid = ctx.alloc(ff_hid_elems * 4)?;
        let logits = ctx.alloc(cfg.vocab * 4)?;
        let argmax_out = ctx.alloc(4)?;
        let argmax_batch_out = ctx.alloc(MAX_VERIFY_TOKENS * 4)?;
        let d_pos = ctx.alloc(4)?;
        let mut embd_pinned = ctx.alloc_pinned(max_batch * cfg.n_embd * 4 + 16)?;
        embd_pinned.as_mut_slice().fill(0);
        let embd_raw_buf = vec![0u8; embd_row_bytes];
        let embd_f32_buf = vec![0.0f32; max_batch * cfg.n_embd];

        weights.finalize(vram_budget_bytes, ram_cap_bytes)?;
        weights.bind_resident(&mut output.buf);
        for l in &mut layers {
            for w in muse_weights(l) {
                weights.bind_resident(&mut w.buf);
            }
        }
        let use_graphs = ctx.supports_graphs() && std::env::var("LMX_NO_GRAPH").is_err() && !weights.is_streaming();
        Ok(Self {
            ctx,
            kernels,
            embd_reader,
            embd_offset,
            embd_qt,
            embd_row_bytes,
            embd_raw_buf,
            embd_f32_buf,
            ones_embd,
            output_norm,
            output,
            layers,
            x,
            xb,
            q,
            k,
            v,
            attn_gate,
            attn_out,
            proj,
            ff_gate,
            ff_up,
            ff_hid,
            logits,
            logits_batch,
            argmax_out,
            argmax_batch_out,
            d_pos,
            embd_pinned,
            max_batch,
            max_verify,
            use_graphs,
            vram_budget_bytes,
            kv_quant,
            graph_prefill: None,
            graph_decode: None,
            cfg,
            weights,
        })
    }

    pub fn reset_kv(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn resolve_layer(&mut self, index: usize) -> Result<(), String> {
        let key = self.layers[index].wq.buf.pack_key().ok_or_else(|| "Muse layer weight is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        for w in muse_weights(&mut self.layers[index]) {
            w.buf.bind(base);
        }
        Ok(())
    }

    fn resolve_output(&mut self) -> Result<(), String> {
        let key = self.output.buf.pack_key().ok_or_else(|| "Muse output weight is not pack-managed".to_string())?;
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

    fn emit_forward(&mut self, need_logits: bool) -> Result<(), String> {
        // Unweighted RMSNorm right after token embedding lookup (muse-glimmer.cpp:69)
        self.kernels.rmsnorm_f32(self.x.ptr, self.xb.ptr, self.ones_embd.ptr, 1, self.cfg.n_embd, self.cfg.rms_eps)?;

        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let attn_scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
        let mut pre_quant_ready = false;

        for il in 0..self.layers.len() {
            self.resolve_layer(il)?;
            let l = &self.layers[il];
            let use_swa = self.cfg.swa_pattern.get(il).copied().unwrap_or(false);

            // Fused pre-attention RMSNorm + Q8_32 quantization (skipped if already fused by prev layer!)
            let qkvg_dp4a = is_dp4a_qt(l.wq.qt, l.wq.cols)
                && is_dp4a_qt(l.wk.qt, l.wk.cols)
                && is_dp4a_qt(l.wv.qt, l.wv.cols)
                && is_dp4a_qt(l.w_attn_gate.qt, l.w_attn_gate.cols);
            if qkvg_dp4a {
                if !pre_quant_ready {
                    self.kernels.rmsnorm_quant_q8_32_f32(self.x.ptr, l.attn_norm.ptr, self.cfg.n_embd, self.cfg.rms_eps)?;
                }
                self.kernels.gemv_prequant(l.wq.qt, l.wq.buf.ptr, self.xb.ptr, self.q.ptr, l.wq.rows, l.wq.cols)?;
                self.kernels.gemv_prequant(l.wk.qt, l.wk.buf.ptr, self.xb.ptr, self.k.ptr, l.wk.rows, l.wk.cols)?;
                self.kernels.gemv_prequant(l.wv.qt, l.wv.buf.ptr, self.xb.ptr, self.v.ptr, l.wv.rows, l.wv.cols)?;
                self.kernels.gemv_prequant(l.w_attn_gate.qt, l.w_attn_gate.buf.ptr, self.xb.ptr, self.attn_gate.ptr, l.w_attn_gate.rows, l.w_attn_gate.cols)?;
            } else {
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.attn_norm.ptr, 1, self.cfg.n_embd, self.cfg.rms_eps)?;
                self.kernels.quantize_q8_32(self.xb.ptr, self.cfg.n_embd)?;
                for (w, dst) in [
                    (&l.wq, self.q.ptr),
                    (&l.wk, self.k.ptr),
                    (&l.wv, self.v.ptr),
                    (&l.w_attn_gate, self.attn_gate.ptr),
                ] {
                    if is_dp4a_qt(w.qt, w.cols) {
                        self.kernels.gemv_prequant(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols)?;
                    } else {
                        self.kernels.gemv(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols)?;
                    }
                }
            }

            let win = if use_swa { self.cfg.swa_window } else { 0 };
            if self.kv_quant == KvQuant::F16 {
                // Fused per-head QK-norm + optional NORM RoPE + f16 KV store (replaces 5 launches/layer!)
                self.kernels.qkv_norm_rope_kv_dpos_f32(
                    self.q.ptr,
                    self.k.ptr,
                    self.v.ptr,
                    l.q_norm.ptr,
                    l.k_norm.ptr,
                    l.k_cache.ptr,
                    l.v_cache.ptr,
                    self.cfg.n_head,
                    self.cfg.n_kv,
                    self.cfg.head_dim,
                    self.d_pos.ptr,
                    self.cfg.rope_base,
                    self.cfg.rms_eps,
                    use_swa,
                )?;
                self.kernels.attn_decode_dpos_f16(
                    self.attn_out.ptr,
                    self.q.ptr,
                    l.k_cache.ptr,
                    l.v_cache.ptr,
                    self.cfg.n_head,
                    self.cfg.n_kv,
                    self.cfg.head_dim,
                    self.d_pos.ptr,
                    attn_scale,
                    win,
                )?;
            } else {
                // Quantized KV path (q8_0 / q4_0) — still CUDA-Graph captured via d_pos!
                self.kernels.rmsnorm_f32(self.q.ptr, self.q.ptr, l.q_norm.ptr, self.cfg.n_head, self.cfg.head_dim, self.cfg.rms_eps)?;
                self.kernels.rmsnorm_f32(self.k.ptr, self.k.ptr, l.k_norm.ptr, self.cfg.n_kv, self.cfg.head_dim, self.cfg.rms_eps)?;
                if use_swa {
                    self.kernels.rope_dpos_f32(self.q.ptr, self.cfg.head_dim, self.cfg.n_head, self.d_pos.ptr, self.cfg.head_dim, self.cfg.rope_base, false)?;
                    self.kernels.rope_dpos_f32(self.k.ptr, self.cfg.head_dim, self.cfg.n_kv, self.d_pos.ptr, self.cfg.head_dim, self.cfg.rope_base, false)?;
                }
                self.kernels.kv_store_dpos_q(
                    self.kv_quant,
                    l.k_cache.ptr,
                    l.v_cache.ptr,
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
                    l.k_cache.ptr,
                    l.v_cache.ptr,
                    self.cfg.n_head,
                    self.cfg.n_kv,
                    self.cfg.head_dim,
                    self.d_pos.ptr,
                    attn_scale,
                    win,
                )?;
            }

            // Fused output gate + Q8_32 quant -> wo
            if is_dp4a_qt(l.wo.qt, l.wo.cols) {
                self.kernels.sigmoid_mul_quant_q8_32_f32(self.attn_out.ptr, self.attn_gate.ptr, q_dim)?;
                self.kernels.gemv_prequant(l.wo.qt, l.wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, l.wo.rows, l.wo.cols)?;
            } else {
                self.kernels.sigmoid_mul_f32(self.attn_out.ptr, self.attn_out.ptr, self.attn_gate.ptr, q_dim)?;
                self.kernels.gemv(l.wo.qt, l.wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, l.wo.rows, l.wo.cols)?;
            }

            // Fused (post-attn norm + residual add) + (pre-FFN norm + Q8_32 quant)!
            let gu_dp4a = is_dp4a_qt(l.w_gate.qt, l.w_gate.cols) && is_dp4a_qt(l.w_up.qt, l.w_up.cols);
            if gu_dp4a && self.cfg.n_embd <= 8192 {
                self.kernels.rmsnorm_add_norm_q8_32_f32(
                    self.x.ptr,
                    self.proj.ptr,
                    l.attn_post_norm.ptr,
                    l.ffn_norm.ptr,
                    self.cfg.n_embd,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_eps,
                )?;
                self.kernels.gemv_prequant(l.w_gate.qt, l.w_gate.buf.ptr, self.xb.ptr, self.ff_gate.ptr, l.w_gate.rows, l.w_gate.cols)?;
                self.kernels.gemv_prequant(l.w_up.qt, l.w_up.buf.ptr, self.xb.ptr, self.ff_up.ptr, l.w_up.rows, l.w_up.cols)?;
            } else {
                self.kernels.rmsnorm_add_f32(self.x.ptr, self.proj.ptr, l.attn_post_norm.ptr, self.cfg.n_embd, self.cfg.post_norm_eps)?;
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.ffn_norm.ptr, 1, self.cfg.n_embd, self.cfg.rms_eps)?;
                self.kernels.quantize_q8_32(self.xb.ptr, self.cfg.n_embd)?;
                for (w, dst) in [(&l.w_gate, self.ff_gate.ptr), (&l.w_up, self.ff_up.ptr)] {
                    if is_dp4a_qt(w.qt, w.cols) {
                        self.kernels.gemv_prequant(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols)?;
                    } else {
                        self.kernels.gemv(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols)?;
                    }
                }
            }

            // Fused silu_mul + Q8_32 quant -> w_down
            if is_dp4a_qt(l.w_down.qt, l.w_down.cols) {
                self.kernels.silu_mul_quant_q8_32_f32(self.ff_gate.ptr, self.ff_up.ptr, self.cfg.n_ff)?;
                self.kernels.gemv_prequant(l.w_down.qt, l.w_down.buf.ptr, self.ff_hid.ptr, self.proj.ptr, l.w_down.rows, l.w_down.cols)?;
            } else {
                self.kernels.silu_mul_f32(self.ff_hid.ptr, self.ff_gate.ptr, self.ff_up.ptr, self.cfg.n_ff)?;
                self.kernels.gemv(l.w_down.qt, l.w_down.buf.ptr, self.ff_hid.ptr, self.proj.ptr, l.w_down.rows, l.w_down.cols)?;
            }

            // Fused (post-FFN norm + residual add) + (next layer pre-attn norm OR output norm + Q8_32 quant)!
            pre_quant_ready = false;
            let is_last = il + 1 == self.layers.len();
            if self.cfg.n_embd <= 8192 {
                if let Some(nl) = self.layers.get(il + 1) {
                    let n_dp4a = is_dp4a_qt(nl.wq.qt, nl.wq.cols)
                        && is_dp4a_qt(nl.wk.qt, nl.wk.cols)
                        && is_dp4a_qt(nl.wv.qt, nl.wv.cols)
                        && is_dp4a_qt(nl.w_attn_gate.qt, nl.w_attn_gate.cols);
                    if n_dp4a {
                        self.kernels.rmsnorm_add_norm_q8_32_f32(
                            self.x.ptr,
                            self.proj.ptr,
                            l.ffn_post_norm.ptr,
                            nl.attn_norm.ptr,
                            self.cfg.n_embd,
                            self.cfg.post_norm_eps,
                            self.cfg.rms_eps,
                        )?;
                        pre_quant_ready = true;
                    }
                } else if need_logits && is_dp4a_qt(self.output.qt, self.output.cols) {
                    self.kernels.rmsnorm_add_norm_q8_32_f32(
                        self.x.ptr,
                        self.proj.ptr,
                        l.ffn_post_norm.ptr,
                        self.output_norm.ptr,
                        self.cfg.n_embd,
                        self.cfg.post_norm_eps,
                        self.cfg.rms_eps,
                    )?;
                    pre_quant_ready = true;
                }
            }
            if !pre_quant_ready && !(is_last && !need_logits) {
                self.kernels.rmsnorm_add_f32(self.x.ptr, self.proj.ptr, l.ffn_post_norm.ptr, self.cfg.n_embd, self.cfg.post_norm_eps)?;
            }
        }

        if need_logits {
            self.resolve_output()?;
            if is_dp4a_qt(self.output.qt, self.output.cols) {
                if !pre_quant_ready {
                    self.kernels.rmsnorm_quant_q8_32_f32(self.x.ptr, self.output_norm.ptr, self.cfg.n_embd, self.cfg.rms_eps)?;
                }
                self.kernels.gemv_prequant(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.output.rows, self.output.cols)?;
            } else {
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, self.output_norm.ptr, 1, self.cfg.n_embd, self.cfg.rms_eps)?;
                self.kernels.gemv(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.output.rows, self.output.cols)?;
            }
            self.kernels.scale_softcap_f32(self.logits.ptr, self.cfg.logit_scale, self.cfg.final_softcap, self.cfg.vocab)?;
        }
        Ok(())
    }

    pub fn step(&mut self, token: u32, pos: usize, need_logits: bool) -> Result<(), String> {
        if pos >= self.cfg.max_ctx {
            return Err(format!("context limit {} reached", self.cfg.max_ctx));
        }
        if pos == 0 && std::env::var("LMX_PROF").is_ok() {
            eprintln!("REGS: {} | graphs={}", self.kernels.dp4a_reg_stats(), self.use_graphs);
        }
        let tid = (token as usize).min(self.cfg.vocab - 1);
        let row_off = self.embd_offset + (tid as u64) * (self.embd_row_bytes as u64);
        self.embd_reader.read_exact_at(row_off, &mut self.embd_raw_buf)?;
        dequantize_row(self.embd_qt, &self.embd_raw_buf, &mut self.embd_f32_buf[..self.cfg.n_embd]);

        let embd_bytes = self.cfg.n_embd * 4;
        let raw_f32 = unsafe {
            std::slice::from_raw_parts(self.embd_f32_buf.as_ptr() as *const u8, embd_bytes)
        };
        let pos_bytes = (pos as u32).to_le_bytes();
        // Ensure prior async H2D from embd_pinned finished (free after argmax sync on decode).
        self.ctx.sync_compute()?;
        let pin = self.embd_pinned.as_mut_slice();
        pin[..embd_bytes].copy_from_slice(raw_f32);
        pin[embd_bytes..embd_bytes + 4].copy_from_slice(&pos_bytes);
        let pin_ptr = self.embd_pinned.ptr;
        self.ctx.upload_async(self.xb.ptr, pin_ptr, embd_bytes, self.ctx.compute_stream)?;
        self.ctx.upload_async(self.d_pos.ptr, unsafe { pin_ptr.add(embd_bytes) }, 4, self.ctx.compute_stream)?;

        if self.use_graphs {
            if need_logits {
                if self.graph_decode.is_none() {
                    let ctx = self.ctx;
                    let used_before = self.vram_used()?;
                    let g = ctx.capture_graph(|| self.emit_forward(true))?;
                    self.check_vram_after_graph("Muse decode graph", used_before)?;
                    self.graph_decode = Some(g);
                }
                self.ctx.launch_graph(self.graph_decode.as_ref().unwrap())?;
            } else {
                if self.graph_prefill.is_none() {
                    let ctx = self.ctx;
                    let used_before = self.vram_used()?;
                    let g = ctx.capture_graph(|| self.emit_forward(false))?;
                    self.check_vram_after_graph("Muse prefill graph", used_before)?;
                    self.graph_prefill = Some(g);
                }
                self.ctx.launch_graph(self.graph_prefill.as_ref().unwrap())?;
            }
            return Ok(());
        }
        self.emit_forward(need_logits)
    }

    /// Batched multi-token forward pass for `muse-glimmer` (prefill chunks & speculative PLD verify).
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

        let ne = self.cfg.n_embd;
        for (b, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.cfg.vocab - 1);
            if let Some(prev) = tokens[..b].iter().position(|&t| (t as usize).min(self.cfg.vocab - 1) == tid) {
                self.embd_f32_buf.copy_within(prev * ne..(prev + 1) * ne, b * ne);
                continue;
            }
            let row_off = self.embd_offset + (tid as u64) * (self.embd_row_bytes as u64);
            self.embd_reader.read_exact_at(row_off, &mut self.embd_raw_buf)?;
            dequantize_row(self.embd_qt, &self.embd_raw_buf, &mut self.embd_f32_buf[b * ne..(b + 1) * ne]);
        }

        let embd_bytes = batch * ne * 4;
        let raw_f32 = unsafe {
            std::slice::from_raw_parts(self.embd_f32_buf.as_ptr() as *const u8, embd_bytes)
        };
        self.ctx.sync_compute()?;
        self.embd_pinned.as_mut_slice()[..embd_bytes].copy_from_slice(raw_f32);
        self.ctx.upload_async(self.xb.ptr, self.embd_pinned.ptr, embd_bytes, self.ctx.compute_stream)?;

        // Unweighted RMSNorm right after token embedding lookup across all B tokens
        self.kernels.rmsnorm_f32(self.x.ptr, self.xb.ptr, self.ones_embd.ptr, batch, ne, self.cfg.rms_eps)?;

        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let attn_scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
        let mut pre_quant_ready = false;

        for il in 0..self.layers.len() {
            self.resolve_layer(il)?;
            let l = &self.layers[il];
            let use_swa = self.cfg.swa_pattern.get(il).copied().unwrap_or(false);
            let qkvg_dp4a = is_dp4a_qt(l.wq.qt, l.wq.cols) && is_dp4a_qt(l.wk.qt, l.wk.cols) && is_dp4a_qt(l.wv.qt, l.wv.cols) && is_dp4a_qt(l.w_attn_gate.qt, l.w_attn_gate.cols);
            if qkvg_dp4a && ne <= 8192 {
                if !pre_quant_ready {
                    self.kernels.rmsnorm_quant_q8_32_batch_f32(self.x.ptr, l.attn_norm.ptr, ne, self.cfg.rms_eps, batch)?;
                }
                self.kernels.gemm_prequant(l.wq.qt, l.wq.buf.ptr, self.xb.ptr, self.q.ptr, l.wq.rows, l.wq.cols, batch)?;
                self.kernels.gemm_prequant(l.wk.qt, l.wk.buf.ptr, self.xb.ptr, self.k.ptr, l.wk.rows, l.wk.cols, batch)?;
                self.kernels.gemm_prequant(l.wv.qt, l.wv.buf.ptr, self.xb.ptr, self.v.ptr, l.wv.rows, l.wv.cols, batch)?;
                self.kernels.gemm_prequant(l.w_attn_gate.qt, l.w_attn_gate.buf.ptr, self.xb.ptr, self.attn_gate.ptr, l.w_attn_gate.rows, l.w_attn_gate.cols, batch)?;
            } else {
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.attn_norm.ptr, batch, ne, self.cfg.rms_eps)?;
                self.kernels.quantize_q8_32_batch(self.xb.ptr, ne, batch)?;
                for (w, dst) in [
                    (&l.wq, self.q.ptr),
                    (&l.wk, self.k.ptr),
                    (&l.wv, self.v.ptr),
                    (&l.w_attn_gate, self.attn_gate.ptr),
                ] {
                    if is_dp4a_qt(w.qt, w.cols) {
                        self.kernels.gemm_prequant(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols, batch)?;
                    } else {
                        self.kernels.gemm(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols, batch)?;
                    }
                }
            }

            let win = if use_swa { self.cfg.swa_window } else { 0 };
            self.kernels.rmsnorm_f32(self.q.ptr, self.q.ptr, l.q_norm.ptr, batch * self.cfg.n_head, self.cfg.head_dim, self.cfg.rms_eps)?;
            self.kernels.rmsnorm_f32(self.k.ptr, self.k.ptr, l.k_norm.ptr, batch * self.cfg.n_kv, self.cfg.head_dim, self.cfg.rms_eps)?;
            if use_swa {
                self.kernels.rope_batch_f32(self.q.ptr, self.cfg.head_dim, self.cfg.n_head, start_pos, self.cfg.head_dim, self.cfg.rope_base, false, batch)?;
                self.kernels.rope_batch_f32(self.k.ptr, self.cfg.head_dim, self.cfg.n_kv, start_pos, self.cfg.head_dim, self.cfg.rope_base, false, batch)?;
            }
            self.kernels.kv_store_batch_q(
                self.kv_quant,
                l.k_cache.ptr,
                l.v_cache.ptr,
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
                l.k_cache.ptr,
                l.v_cache.ptr,
                self.cfg.n_head,
                self.cfg.n_kv,
                self.cfg.head_dim,
                start_pos,
                batch,
                attn_scale,
                win,
            )?;

            if is_dp4a_qt(l.wo.qt, l.wo.cols) {
                self.kernels.sigmoid_mul_quant_q8_32_batch_f32(self.attn_out.ptr, self.attn_gate.ptr, q_dim, batch)?;
                self.kernels.gemm_prequant(l.wo.qt, l.wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, l.wo.rows, l.wo.cols, batch)?;
            } else {
                self.kernels.sigmoid_mul_f32(self.attn_out.ptr, self.attn_out.ptr, self.attn_gate.ptr, batch * q_dim)?;
                self.kernels.gemm(l.wo.qt, l.wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, l.wo.rows, l.wo.cols, batch)?;
            }

            let gu_dp4a = is_dp4a_qt(l.w_gate.qt, l.w_gate.cols) && is_dp4a_qt(l.w_up.qt, l.w_up.cols);
            if gu_dp4a && ne <= 8192 {
                self.kernels.rmsnorm_add_norm_q8_32_batch_f32(
                    self.x.ptr,
                    self.proj.ptr,
                    l.attn_post_norm.ptr,
                    l.ffn_norm.ptr,
                    ne,
                    self.cfg.post_norm_eps,
                    self.cfg.rms_eps,
                    batch,
                )?;
                self.kernels.gemm_prequant(l.w_gate.qt, l.w_gate.buf.ptr, self.xb.ptr, self.ff_gate.ptr, l.w_gate.rows, l.w_gate.cols, batch)?;
                self.kernels.gemm_prequant(l.w_up.qt, l.w_up.buf.ptr, self.xb.ptr, self.ff_up.ptr, l.w_up.rows, l.w_up.cols, batch)?;
            } else {
                self.kernels.rmsnorm_add_batch_f32(self.x.ptr, self.proj.ptr, l.attn_post_norm.ptr, ne, self.cfg.post_norm_eps, batch)?;
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.ffn_norm.ptr, batch, ne, self.cfg.rms_eps)?;
                self.kernels.quantize_q8_32_batch(self.xb.ptr, ne, batch)?;
                for (w, dst) in [(&l.w_gate, self.ff_gate.ptr), (&l.w_up, self.ff_up.ptr)] {
                    if is_dp4a_qt(w.qt, w.cols) {
                        self.kernels.gemm_prequant(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols, batch)?;
                    } else {
                        self.kernels.gemm(w.qt, w.buf.ptr, self.xb.ptr, dst, w.rows, w.cols, batch)?;
                    }
                }
            }

            if is_dp4a_qt(l.w_down.qt, l.w_down.cols) {
                self.kernels.silu_mul_quant_q8_32_batch_f32(self.ff_gate.ptr, self.ff_up.ptr, self.cfg.n_ff, batch)?;
                self.kernels.gemm_prequant(l.w_down.qt, l.w_down.buf.ptr, self.ff_gate.ptr, self.proj.ptr, l.w_down.rows, l.w_down.cols, batch)?;
            } else {
                self.kernels.silu_mul_f32(self.ff_hid.ptr, self.ff_gate.ptr, self.ff_up.ptr, batch * self.cfg.n_ff)?;
                self.kernels.gemm(l.w_down.qt, l.w_down.buf.ptr, self.ff_hid.ptr, self.proj.ptr, l.w_down.rows, l.w_down.cols, batch)?;
            }

            pre_quant_ready = false;
            let is_last = il + 1 == self.layers.len();
            if is_last {
                match logits_mode {
                    BatchLogits::None => {
                        // Final post-FFN norm/residual is unused when no logits are requested.
                    }
                    BatchLogits::Last => {
                        let last_off = ((batch - 1) * ne * 4) as u64;
                        if ne <= 8192 && is_dp4a_qt(self.output.qt, self.output.cols) {
                            // Fuse final post-FFN norm + output norm + Q8 quant for the last token only.
                            self.kernels.rmsnorm_add_norm_q8_32_batch_f32(
                                self.x.ptr + last_off,
                                self.proj.ptr + last_off,
                                l.ffn_post_norm.ptr,
                                self.output_norm.ptr,
                                ne,
                                self.cfg.post_norm_eps,
                                self.cfg.rms_eps,
                                1,
                            )?;
                            pre_quant_ready = true;
                        } else {
                            self.kernels.rmsnorm_add_batch_f32(
                                self.x.ptr + last_off,
                                self.proj.ptr + last_off,
                                l.ffn_post_norm.ptr,
                                ne,
                                self.cfg.post_norm_eps,
                                1,
                            )?;
                        }
                    }
                    BatchLogits::All => {
                        if ne <= 8192 && is_dp4a_qt(self.output.qt, self.output.cols) {
                            self.kernels.rmsnorm_add_norm_q8_32_batch_f32(
                                self.x.ptr,
                                self.proj.ptr,
                                l.ffn_post_norm.ptr,
                                self.output_norm.ptr,
                                ne,
                                self.cfg.post_norm_eps,
                                self.cfg.rms_eps,
                                batch,
                            )?;
                            pre_quant_ready = true;
                        } else {
                            self.kernels.rmsnorm_add_batch_f32(self.x.ptr, self.proj.ptr, l.ffn_post_norm.ptr, ne, self.cfg.post_norm_eps, batch)?;
                        }
                    }
                }
            } else {
                if ne <= 8192 {
                    if let Some(nl) = self.layers.get(il + 1) {
                        let n_dp4a = is_dp4a_qt(nl.wq.qt, nl.wq.cols)
                            && is_dp4a_qt(nl.wk.qt, nl.wk.cols)
                            && is_dp4a_qt(nl.wv.qt, nl.wv.cols)
                            && is_dp4a_qt(nl.w_attn_gate.qt, nl.w_attn_gate.cols);
                        if n_dp4a {
                            self.kernels.rmsnorm_add_norm_q8_32_batch_f32(
                                self.x.ptr,
                                self.proj.ptr,
                                l.ffn_post_norm.ptr,
                                nl.attn_norm.ptr,
                                ne,
                                self.cfg.post_norm_eps,
                                self.cfg.rms_eps,
                                batch,
                            )?;
                            pre_quant_ready = true;
                        }
                    }
                }
                if !pre_quant_ready {
                    self.kernels.rmsnorm_add_batch_f32(self.x.ptr, self.proj.ptr, l.ffn_post_norm.ptr, ne, self.cfg.post_norm_eps, batch)?;
                }
            }
        }

        if logits_mode != BatchLogits::None {
            self.resolve_output()?;
        }
        match logits_mode {
            BatchLogits::None => {}
            BatchLogits::Last => {
                let last_x = self.x.ptr + ((batch - 1) * ne * 4) as u64;
                if is_dp4a_qt(self.output.qt, self.output.cols) && ne <= 8192 {
                    if !pre_quant_ready {
                        self.kernels.rmsnorm_quant_q8_32_f32(last_x, self.output_norm.ptr, ne, self.cfg.rms_eps)?;
                    }
                    self.kernels.gemv_prequant(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.output.rows, self.output.cols)?;
                } else {
                    self.kernels.rmsnorm_f32(self.xb.ptr, last_x, self.output_norm.ptr, 1, ne, self.cfg.rms_eps)?;
                    self.kernels.gemv(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.output.rows, self.output.cols)?;
                }
                self.kernels.scale_softcap_f32(self.logits.ptr, self.cfg.logit_scale, self.cfg.final_softcap, self.cfg.vocab)?;
            }
            BatchLogits::All => {
                let lb = self.logits_batch.as_ref().ok_or("logits_batch not allocated")?;
                if is_dp4a_qt(self.output.qt, self.output.cols) && ne <= 8192 {
                    if !pre_quant_ready {
                        self.kernels.rmsnorm_quant_q8_32_batch_f32(self.x.ptr, self.output_norm.ptr, ne, self.cfg.rms_eps, batch)?;
                    }
                    self.kernels.gemm_prequant(self.output.qt, self.output.buf.ptr, self.xb.ptr, lb.ptr, self.output.rows, self.output.cols, batch)?;
                } else {
                    self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, self.output_norm.ptr, batch, ne, self.cfg.rms_eps)?;
                    self.kernels.gemm(self.output.qt, self.output.buf.ptr, self.xb.ptr, lb.ptr, self.output.rows, self.output.cols, batch)?;
                }
                // Greedy argmax is invariant under positive scale * tanh(x / cap), skip when monotonic.
                if self.cfg.logit_scale <= 0.0 {
                    self.kernels.scale_softcap_f32(lb.ptr, self.cfg.logit_scale, self.cfg.final_softcap, batch * self.cfg.vocab)?;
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
