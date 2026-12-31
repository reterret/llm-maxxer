//! Native Qwen4 / Agnes 3.1 (`qwen4exp`, `qwen4_exp`, `qwen35moe`, `agnes_moe`, `agnes_pro`, `agnes`) runner
//! in pure Rust + Blackwell PTX JIT.
//!
//! Supports both unfused and llama.cpp-fused tensor layouts:
//! - Low-rank Hyper-Connections (`hc_mult`, `hc_low_rank`, fused `hc_*_down_inject` or split `down`/`inject`,
//!   `output_hc_*` or `hc_head_*`, `2 * sigmoid(inject / hc)` post combine) executed on GPU
//! - Hybrid Gated DeltaNet linear layers (fused `attn_qkv_gate` / `ssm_beta_alpha` or split tensors,
//!   grouped `k_heads <= v_heads` with tiled V mapping matching llama.cpp `_LinearAttentionVReorderBase`,
//!   causal conv1d + SiLU, L2 norm Q/K, SIGMOID gated RMSNorm)
//! - Full QSA attention layers (interleaved `[Q, gate]` per head, Q/K RMSNorm, NeoX partial RoPE,
//!   sigmoid output gate, and compressed-key QSA indexer when sequence exceeds `indexer_top_k`)
//! - Direct-NVMe Engram Per-Layer Embeddings (PLE) via exact XOR n-gram rolling hash (supports `Q4_0`,
//!   `IQ4_NL`, `Q8_0`, etc., plus optional `per_layer_token_embd.scale`; GPU projections + dilated conv)
//! - Sparse SwiGLU MoE (softmax + normalized top-k + sigmoid-gated shared expert) with 3-tier SSD streaming
//! - MTP / `nextn_predict_layers` blocks excluded cleanly from trunk forward pass.

use crate::dense::{load_tensor_as_f32_vec, register_tensor_to_gpu, GpuWeight};
use crate::weight_stream::{ram_headroom_bytes, PackKey, PlacementReport, WeightBuf, WeightStore, WeightStreamStats};
use lmx_core::math::{apply_rope_head, rmsnorm, sigmoid, silu, softmax_inplace, softplus};
use lmx_core::quant::dequantize_row;
use lmx_core::{KvQuant, QuantType};
use lmx_cuda::{CudaContext, GpuBuf, GpuKernels, VramExpertPool, VramPoolStats};
use lmx_io::{BoundedRamPool, CacheKey, CacheStats, DirectFileReader, GgufFile, TensorInfo};
use std::sync::Arc;

pub struct Qwen4Config {
    pub n_layer: usize,
    pub total_blocks: usize,
    pub nextn_layers: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub expert_ff: Vec<usize>,
    pub shared_ff: usize,
    pub expert_scale: f32,
    pub ssm_conv_k: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub is_recr: Vec<bool>,
    // QSA compressed-key indexer metadata
    pub idx_n_heads: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    pub compress_ratios: Vec<usize>,
    // Engram PLE metadata
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,
    pub ple_heads: usize,
    pub ple_dim: usize,
    pub ple_conv_k: usize,
    pub ple_eos: u32,
    pub ple_mult: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_vocabs: Vec<u64>,
    pub max_ctx: usize,
}

impl Qwen4Config {
    pub fn from_gguf(g: &GgufFile, max_ctx: usize) -> Result<Self, String> {
        let total_blocks = g.get_arch_usize("block_count").ok_or("missing block_count")?;
        let nextn_layers = g.get_arch_usize("nextn_predict_layers").unwrap_or(0);
        let n_layer = total_blocks
            .checked_sub(nextn_layers)
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("invalid block_count={total_blocks} / nextn_predict_layers={nextn_layers}"))?;
        let n_embd = g.get_arch_usize("embedding_length").ok_or("missing embedding_length")?;
        let n_head = g.get_arch_usize("attention.head_count").ok_or("missing head_count")?;
        let n_kv = g.get_arch_usize("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = g.get_arch_usize("attention.key_length").unwrap_or(n_embd / n_head);
        let n_rot = g.get_arch_usize("rope.dimension_count").unwrap_or(head_dim);
        let vocab = g
            .get_arch_usize("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").and_then(|t| t.dims.get(1).copied()))
            .ok_or("missing vocab_size")?;
        let eps = g.get_arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let rope_base = g.get_arch_f32("rope.freq_base").unwrap_or(1_000_000.0);
        let hc_mult = g.get_arch_usize("hyper_connection.count").unwrap_or(4).max(1);
        let hc_low_rank = g.get_arch_usize("hyper_connection.low_rank").unwrap_or(64);
        let n_expert = g.get_arch_usize("expert_count").ok_or("missing expert_count")?;
        let n_used = g.get_arch_usize("expert_used_count").ok_or("missing expert_used_count")?;
        let shared_ff = g.get_arch_usize("expert_shared_feed_forward_length").unwrap_or(0);
        let expert_scale = g.get_arch_f32("expert_weights_scale").unwrap_or(1.0);
        let expert_ff = match g.get_arch_i32_vec("expert_feed_forward_length") {
            Some(v) if v.len() >= n_layer => v[..n_layer].iter().map(|&x| x.max(0) as usize).collect(),
            Some(v) if !v.is_empty() => vec![v[0].max(0) as usize; n_layer],
            _ => vec![0; n_layer],
        };
        let ssm_conv_k = g.get_arch_usize("ssm.conv_kernel").unwrap_or(4);
        let ssm_d_inner = g.get_arch_usize("ssm.inner_size").unwrap_or(n_embd);
        let ssm_d_state = g.get_arch_usize("ssm.state_size").unwrap_or(128);
        let ssm_k_heads = g.get_arch_usize("ssm.group_count").unwrap_or(16).max(1);
        let ssm_v_heads = g.get_arch_usize("ssm.time_step_rank").unwrap_or(ssm_k_heads).max(1);

        let full_interval = g.get_arch_usize("full_attention_interval").unwrap_or(4).max(1);
        let is_recr: Vec<bool> = match g.kv.get(&format!("{}.attention.recurrent_layers", g.arch())) {
            Some(lmx_io::GgufValue::ArrayBool(b)) if b.len() >= n_layer => b[..n_layer].to_vec(),
            _ => (0..n_layer).map(|i| (i + 1) % full_interval != 0).collect(),
        };

        let idx_n_heads = g.get_arch_usize("attention.indexer.head_count").unwrap_or(0);
        let idx_head_dim = g.get_arch_usize("attention.indexer.key_length").unwrap_or(0);
        let idx_top_k = g.get_arch_usize("attention.indexer.top_k").unwrap_or(0);
        let compress_ratios = match g.get_arch_i32_vec("attention.compress_ratios") {
            Some(v) if v.len() >= n_layer => v[..n_layer].iter().map(|&x| x.max(0) as usize).collect(),
            Some(v) if !v.is_empty() => vec![v[0].max(0) as usize; n_layer],
            _ => vec![0; n_layer],
        };

        let ple_layers = g.get_arch_u64_vec("ple.layers").unwrap_or_default();
        let ple_layer = ple_layers.first().map(|&v| v as usize).filter(|&l| l < n_layer);
        let ple_ngram = g.get_arch_usize("ple.ngram_size").unwrap_or(3);
        let ple_heads_per = g.get_arch_usize("ple.heads_per_ngram").unwrap_or(4);
        let ple_heads = ple_ngram.saturating_sub(1) * ple_heads_per;
        // llama.cpp qwen4exp writes `embedding_length_per_layer_input`; older drafts used `embedding_length_per_layer`.
        let ple_dim = g
            .get_arch_usize("embedding_length_per_layer_input")
            .or_else(|| g.get_arch_usize("embedding_length_per_layer"))
            .unwrap_or(0);
        let ple_conv_k = g.get_arch_usize("ple.conv_kernel").unwrap_or(4);
        let ple_eos = g.get_arch_usize("ple.eos_token_id").unwrap_or(2) as u32;
        let ple_mult = g.get_arch_u64_vec("ple.layer_multipliers").unwrap_or_default();
        let ple_offsets = g.get_arch_u64_vec("ple.head_offsets").unwrap_or_default();
        let ple_vocabs = g.get_arch_u64_vec("ple.head_vocab_sizes").unwrap_or_default();

        Ok(Self {
            n_layer,
            total_blocks,
            nextn_layers,
            n_embd,
            n_head,
            n_kv,
            head_dim,
            n_rot,
            vocab,
            eps,
            rope_base,
            hc_mult,
            hc_low_rank,
            n_expert,
            n_used,
            expert_ff,
            shared_ff,
            expert_scale,
            ssm_conv_k,
            ssm_d_inner,
            ssm_d_state,
            ssm_k_heads,
            ssm_v_heads,
            is_recr,
            idx_n_heads,
            idx_head_dim,
            idx_top_k,
            compress_ratios,
            ple_layer,
            ple_ngram,
            ple_heads,
            ple_dim,
            ple_conv_k,
            ple_eos,
            ple_mult,
            ple_offsets,
            ple_vocabs,
            max_ctx,
        })
    }
}

/// Fixed-capacity PLE token window. All storage is allocated and touched before weight
/// finalization; pushing never grows the allocation and only the latest `ple_ngram` tokens remain.
struct TokenHistory {
    tokens: Vec<u32>,
    len: usize,
}

impl TokenHistory {
    fn new(capacity: usize, eos: u32) -> Self {
        Self { tokens: vec![eos; capacity], len: 0 }
    }

    fn push(&mut self, token: u32) -> Result<(), String> {
        if self.tokens.is_empty() {
            return Err("PLE token history has zero capacity".into());
        }
        if self.len < self.tokens.len() {
            self.tokens[self.len] = token;
            self.len += 1;
        } else {
            self.tokens.copy_within(1.., 0);
            let last = self.tokens.len() - 1;
            self.tokens[last] = token;
        }
        Ok(())
    }

    fn back(&self, back: usize) -> Option<u32> {
        if back < self.len { Some(self.tokens[self.len - 1 - back]) } else { None }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn clear(&mut self) {
        self.len = 0;
    }
}

/// All simultaneous PLE host temporaries, allocated and zero-touched before RSS finalization.
struct PleWorkspace {
    raw_row: Vec<u8>,
    emb: Vec<f32>,
    ctx_toks: Vec<u64>,
    kn: Vec<f32>,
    qn: Vec<f32>,
    val: Vec<f32>,
    gated: Vec<f32>,
    normed: Vec<f32>,
    conv_out: Vec<f32>,
}

impl PleWorkspace {
    fn new(cfg: &Qwen4Config, raw_row_bytes: usize, hc_dim: usize, n_embd: usize) -> Result<Self, String> {
        let emb_elems = cfg
            .ple_heads
            .checked_mul(cfg.ple_dim)
            .ok_or_else(|| "PLE embedding workspace size overflow".to_string())?;
        Ok(Self {
            raw_row: vec![0u8; raw_row_bytes],
            emb: vec![0.0; emb_elems],
            ctx_toks: vec![cfg.ple_eos as u64; cfg.ple_ngram],
            kn: vec![0.0; hc_dim],
            qn: vec![0.0; hc_dim],
            val: vec![0.0; n_embd],
            gated: vec![0.0; hc_dim],
            normed: vec![0.0; hc_dim],
            conv_out: vec![0.0; hc_dim],
        })
    }
}

/// Allocation-free equivalent of Qwen4 / Agnes `route_topk(..., None, true, k, false, true, scale)`
/// call (softmax gating). Capacities are checked so a valid step cannot silently grow host RAM.
struct RouteWorkspace {
    probs: Vec<f32>,
    cands: Vec<(usize, f32, f32)>,
    selected: Vec<(usize, f32)>,
}

impl RouteWorkspace {
    fn new(n: usize, k: usize) -> Self {
        let mut cands = vec![(0usize, 0.0f32, 0.0f32); n];
        cands.clear();
        let mut selected = vec![(0usize, 0.0f32); k.min(n)];
        selected.clear();
        Self { probs: vec![0.0; n], cands, selected }
    }
}

fn route_softmax_topk_into(logits: &[f32], k: usize, scale: f32, ws: &mut RouteWorkspace) -> Result<(), String> {
    let n = logits.len();
    let k = k.min(n);
    if ws.probs.len() != n || ws.cands.capacity() < n || ws.selected.capacity() < k {
        return Err("Qwen4/Agnes router workspace was not preallocated for the model dimensions".into());
    }
    ws.probs.copy_from_slice(logits);
    softmax_inplace(&mut ws.probs);
    ws.cands.clear();
    for i in 0..n {
        ws.cands.push((i, ws.probs[i], ws.probs[i]));
    }
    ws.cands.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    ws.cands.truncate(k);
    let sum = ws.cands.iter().map(|c| c.2).sum::<f32>().max(1e-20);
    ws.selected.clear();
    for &(idx, _, w) in ws.cands.iter() {
        ws.selected.push((idx, (w / sum) * scale));
    }
    Ok(())
}

fn download_f32_into(ctx: &CudaContext, ptr: u64, count: usize, out: &mut [f32]) -> Result<(), String> {
    if count == 0 {
        return Ok(());
    }
    if out.len() < count {
        return Err(format!("download workspace has {} elements but {count} are required", out.len()));
    }
    let bytes_len = count.checked_mul(4).ok_or_else(|| "download byte size overflow".to_string())?;
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, bytes_len) };
    ctx.download_sync(bytes, ptr)
}

fn upload_f32_slice(ctx: &CudaContext, dst: u64, src: &[f32]) -> Result<(), String> {
    if src.is_empty() {
        return Ok(());
    }
    let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src)) };
    ctx.upload_sync(dst, bytes)
}

fn load_small_f32(readers: &[Arc<DirectFileReader>], info: &TensorInfo) -> Result<Vec<f32>, String> {
    crate::dense::checked_fixed_f32_bytes(info)?;
    load_tensor_as_f32_vec(readers, info)
}

fn optional_device_f32<'a>(store: &mut WeightStore<'a>, pack: PackKey, info: Option<&TensorInfo>) -> Result<Option<WeightBuf<'a>>, String> {
    match info {
        Some(t) => store.register_f32(pack, t).map(Some),
        None => Ok(None),
    }
}

fn optional_device_raw<'a>(store: &mut WeightStore<'a>, pack: PackKey, info: Option<&TensorInfo>) -> Result<Option<GpuWeight<'a>>, String> {
    match info {
        Some(t) => register_tensor_to_gpu(store, pack, t).map(Some),
        None => Ok(None),
    }
}

/// GPU-resident Hyper-Connection mixer. Supports both llama.cpp fused (`down_inject`) and split
/// (`down` + `inject`) layouts without expanding quantized weights to F32 on host.
enum HcDownProj<'a> {
    Fused(GpuWeight<'a>),
    Split { down: GpuWeight<'a>, inject: Option<GpuWeight<'a>> },
}

struct HcBlock<'a> {
    norm: WeightBuf<'a>, // [hc * n_embd] f32
    proj: HcDownProj<'a>,
    up: GpuWeight<'a>,   // [hc_dim, hc_lr]
    lr: usize,
}

impl<'a> HcBlock<'a> {
    fn load(
        store: &mut WeightStore<'a>,
        pack: PackKey,
        g: &GgufFile,
        prefix: &str,
        with_inject: bool,
        hc: usize,
        hc_dim: usize,
    ) -> Result<Self, String> {
        let norm_info = g.require_tensor(&format!("{prefix}_norm.weight"))?;
        if norm_info.n_elems() as usize != hc_dim {
            return Err(format!("HC norm '{prefix}_norm.weight' has {} elems, expected {hc_dim}", norm_info.n_elems()));
        }
        let norm = store.register_f32(pack, norm_info)?;
        let up = register_tensor_to_gpu(store, pack, g.require_tensor(&format!("{prefix}_up.weight"))?)?;
        let (proj, lr) = if with_inject {
            if let Some(di) = g.tensor(&format!("{prefix}_down_inject.weight")) {
                let w = register_tensor_to_gpu(store, pack, di)?;
                if w.cols != hc_dim || w.rows <= hc {
                    return Err(format!("fused HC tensor '{}' has shape [{}, {}], expected [{hc_dim}, >{hc}]", di.name, w.cols, w.rows));
                }
                let lr = w.rows - hc;
                (HcDownProj::Fused(w), lr)
            } else {
                let down = register_tensor_to_gpu(store, pack, g.require_tensor(&format!("{prefix}_down.weight"))?)?;
                let inject = register_tensor_to_gpu(store, pack, g.require_tensor(&format!("{prefix}_inject.weight"))?)?;
                if down.cols != hc_dim || inject.cols != hc_dim || inject.rows != hc {
                    return Err(format!("split HC block '{prefix}' dimensions mismatch hc={hc}, hc_dim={hc_dim}"));
                }
                let lr = down.rows;
                (HcDownProj::Split { down, inject: Some(inject) }, lr)
            }
        } else {
            let down = register_tensor_to_gpu(store, pack, g.require_tensor(&format!("{prefix}_down.weight"))?)?;
            if down.cols != hc_dim {
                return Err(format!("HC head '{prefix}_down.weight' cols {} != {hc_dim}", down.cols));
            }
            let lr = down.rows;
            (HcDownProj::Split { down, inject: None }, lr)
        };
        if up.cols != lr || up.rows != hc_dim {
            return Err(format!("HC up '{prefix}_up.weight' has shape [{}, {}], expected [{lr}, {hc_dim}]", up.cols, up.rows));
        }
        Ok(Self { norm, proj, up, lr })
    }

    fn bind(&mut self, store: Option<&WeightStore<'a>>, base: u64) {
        macro_rules! bind_buf {
            ($b:expr) => {
                match store {
                    Some(s) => s.bind_resident($b),
                    None => $b.bind(base),
                }
            };
        }
        bind_buf!(&mut self.norm);
        bind_buf!(&mut self.up.buf);
        match &mut self.proj {
            HcDownProj::Fused(w) => bind_buf!(&mut w.buf),
            HcDownProj::Split { down, inject } => {
                bind_buf!(&mut down.buf);
                if let Some(inj) = inject {
                    bind_buf!(&mut inj.buf);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mix_gpu(
        &self,
        ctx: &CudaContext,
        kernels: &GpuKernels<'a>,
        streams_ptr: u64,
        out_mixed_ptr: u64,
        hc_xn_ptr: u64,
        hc_lo_inj_ptr: u64,
        hc_inj_tmp_ptr: u64,
        hc_gate_ptr: u64,
        ones_lr_ptr: u64,
        inject_cpu: &mut [f32],
        hc: usize,
        ne: usize,
        eps: f32,
    ) -> Result<(), String> {
        let hc_dim = hc * ne;
        let inv_hc = 1.0 / (hc as f32);
        // Grouped per-stream RMSNorm with distinct [hc, n_embd] weights.
        for c in 0..hc {
            let off = (c * ne * 4) as u64;
            kernels.rmsnorm_f32(hc_xn_ptr + off, streams_ptr + off, self.norm.ptr + off, 1, ne, eps)?;
        }
        match &self.proj {
            HcDownProj::Fused(di) => {
                kernels.gemv(di.qt, di.buf.ptr, hc_xn_ptr, hc_lo_inj_ptr, di.rows, hc_dim)?;
                // Scale both `lo` and `inject` rows by 1/hc, matching llama.cpp qwen4exp.cpp.
                kernels.scale_f32(hc_lo_inj_ptr, hc_lo_inj_ptr, inv_hc, self.lr + hc)?;
                download_f32_into(ctx, hc_lo_inj_ptr + (self.lr * 4) as u64, hc, inject_cpu)?;
            }
            HcDownProj::Split { down, inject } => {
                kernels.gemv(down.qt, down.buf.ptr, hc_xn_ptr, hc_lo_inj_ptr, self.lr, hc_dim)?;
                kernels.scale_f32(hc_lo_inj_ptr, hc_lo_inj_ptr, inv_hc, self.lr)?;
                if let Some(inj) = inject {
                    kernels.gemv(inj.qt, inj.buf.ptr, hc_xn_ptr, hc_inj_tmp_ptr, hc, hc_dim)?;
                    kernels.scale_f32(hc_inj_tmp_ptr, hc_inj_tmp_ptr, inv_hc, hc)?;
                    download_f32_into(ctx, hc_inj_tmp_ptr, hc, inject_cpu)?;
                }
            }
        }
        kernels.silu_mul_f32(hc_lo_inj_ptr, hc_lo_inj_ptr, ones_lr_ptr, self.lr)?;
        kernels.gemv(self.up.qt, self.up.buf.ptr, hc_lo_inj_ptr, hc_gate_ptr, hc_dim, self.lr)?;
        kernels.sigmoid_mul_f32(hc_xn_ptr, hc_xn_ptr, hc_gate_ptr, hc_dim)?;
        kernels.copy_f32(out_mixed_ptr, hc_xn_ptr, ne)?;
        for c in 1..hc {
            let off = (c * ne * 4) as u64;
            kernels.axpy_f32(out_mixed_ptr, out_mixed_ptr, hc_xn_ptr + off, 1.0, ne)?;
        }
        kernels.scale_f32(out_mixed_ptr, out_mixed_ptr, inv_hc, ne)
    }

    fn combine_gpu(kernels: &GpuKernels<'a>, streams_ptr: u64, block_out_ptr: u64, inject_cpu: &[f32], hc: usize, ne: usize) -> Result<(), String> {
        // `inject_cpu` was already scaled by 1/hc in `mix_gpu`.
        for (c, &raw) in inject_cpu.iter().take(hc).enumerate() {
            let w = 2.0 * sigmoid(raw);
            let off = (c * ne * 4) as u64;
            kernels.axpy_f32(streams_ptr + off, streams_ptr + off, block_out_ptr, w, ne)?;
        }
        Ok(())
    }
}

/// Optional fused/split DeltaNet projection pairs.
enum QkvProj<'a> {
    Fused(GpuWeight<'a>),
    Split { wqkv: GpuWeight<'a>, wgate: GpuWeight<'a> },
}

enum BaProj<'a> {
    Fused(GpuWeight<'a>),
    Split { wbeta: GpuWeight<'a>, walpha: GpuWeight<'a> },
}

/// Compressed-key QSA indexer state (active once complete blocks exceed `top_k / compress_ratio`).
struct QsaIndexer<'a> {
    q_proj: GpuWeight<'a>,
    k_proj: GpuWeight<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    n_heads: usize,
    head_dim: usize,
    compress_ratio: usize,
    top_k: usize,
    tail_raw: Vec<f32>,
    tail_len: usize,
    pooled: Vec<f32>,
}

impl<'a> QsaIndexer<'a> {
    fn reset(&mut self) {
        self.tail_len = 0;
        self.pooled.clear();
    }

    fn push_raw_key(&mut self, k_raw: &[f32], pos: usize, n_rot: usize, rope_base: f32, eps: f32) {
        let d = self.head_dim;
        let r = self.compress_ratio;
        let start = self.tail_len * d;
        self.tail_raw[start..start + d].copy_from_slice(&k_raw[..d]);
        self.tail_len += 1;
        if self.tail_len == r {
            let mut mean = vec![0.0f32; d];
            let inv_r = 1.0 / (r as f32);
            for t in 0..r {
                let row = &self.tail_raw[t * d..(t + 1) * d];
                for j in 0..d {
                    mean[j] += row[j] * inv_r;
                }
            }
            let mut normed = vec![0.0f32; d];
            rmsnorm(&mean, &self.k_norm, eps, &mut normed);
            let block_start = pos + 1 - r;
            apply_rope_head(&mut normed, block_start, n_rot, rope_base, true);
            self.pooled.extend_from_slice(&normed);
            self.tail_len = 0;
        }
    }

    fn needs_sparse(&self) -> bool {
        let budget_blocks = self.top_k / self.compress_ratio;
        let complete_blocks = self.pooled.len() / self.head_dim;
        complete_blocks > budget_blocks
    }
}

/// Select KV token positions using compressed-block rectified head scores plus the incomplete tail.
fn select_qsa_positions(
    q_heads: &[f32],
    pooled_keys: &[f32],
    n_heads: usize,
    head_dim: usize,
    compress_ratio: usize,
    top_k: usize,
    seq_len: usize,
) -> Vec<usize> {
    let complete_blocks = pooled_keys.len() / head_dim;
    let budget_blocks = (top_k / compress_ratio).min(complete_blocks);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores: Vec<(usize, f32)> = Vec::with_capacity(complete_blocks);
    for b in 0..complete_blocks {
        let k_vec = &pooled_keys[b * head_dim..(b + 1) * head_dim];
        let mut s = 0.0f32;
        for h in 0..n_heads {
            let q_vec = &q_heads[h * head_dim..(h + 1) * head_dim];
            let dot: f32 = q_vec.iter().zip(k_vec).map(|(a, c)| a * c).sum();
            if dot > 0.0 {
                s += dot;
            }
        }
        scores.push((b, s * scale));
    }
    // Stable descending order keeps lower block indices on exact ties.
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
    let mut positions = Vec::with_capacity(budget_blocks * compress_ratio + compress_ratio);
    for &(b, _) in scores.iter().take(budget_blocks) {
        let base = b * compress_ratio;
        for o in 0..compress_ratio {
            if base + o < seq_len {
                positions.push(base + o);
            }
        }
    }
    for p in (complete_blocks * compress_ratio)..seq_len {
        positions.push(p);
    }
    positions.sort_unstable();
    positions.dedup();
    positions
}

/// Exact CPU attention fallback for sparse QSA selections past `indexer_top_k` tokens.
#[allow(clippy::too_many_arguments)]
fn sparse_qsa_attention_cpu(
    ctx: &CudaContext,
    kv_quant: KvQuant,
    q_only: &[f32],
    k_cache_ptr: u64,
    v_cache_ptr: u64,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    positions: &[usize],
    kq_scale: f32,
    out: &mut [f32],
) -> Result<(), String> {
    let eff = kv_quant.effective_for(hd);
    let row_bytes = kv_quant.bytes_per_token(n_kv, hd);
    let kv_qt = match eff {
        KvQuant::F16 => QuantType::F16,
        KvQuant::Q8_0 => QuantType::Q8_0,
        KvQuant::Q4_0 => QuantType::Q4_0,
    };
    let n_sel = positions.len();
    let kv_dim = n_kv * hd;
    let mut raw = vec![0u8; row_bytes];
    let mut k_sel = vec![0.0f32; n_sel * kv_dim];
    let mut v_sel = vec![0.0f32; n_sel * kv_dim];
    for (si, &p) in positions.iter().enumerate() {
        let off = (p * row_bytes) as u64;
        ctx.download_sync(&mut raw, k_cache_ptr + off)?;
        dequantize_row(kv_qt, &raw, &mut k_sel[si * kv_dim..(si + 1) * kv_dim]);
        ctx.download_sync(&mut raw, v_cache_ptr + off)?;
        dequantize_row(kv_qt, &raw, &mut v_sel[si * kv_dim..(si + 1) * kv_dim]);
    }
    let gqa = n_head / n_kv.max(1);
    let mut scores = vec![0.0f32; n_sel];
    for h in 0..n_head {
        let kvh = h / gqa.max(1);
        let qh = &q_only[h * hd..(h + 1) * hd];
        for si in 0..n_sel {
            let kh = &k_sel[si * kv_dim + kvh * hd..si * kv_dim + (kvh + 1) * hd];
            scores[si] = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * kq_scale;
        }
        softmax_inplace(&mut scores);
        let oh = &mut out[h * hd..(h + 1) * hd];
        oh.fill(0.0);
        for si in 0..n_sel {
            let w = scores[si];
            let vh = &v_sel[si * kv_dim + kvh * hd..si * kv_dim + (kvh + 1) * hd];
            for d in 0..hd {
                oh[d] += w * vh[d];
            }
        }
    }
    Ok(())
}

enum Qwen4Mixer<'a> {
    DeltaNet {
        qkv: QkvProj<'a>,
        ba: BaProj<'a>,
        ssm_out: GpuWeight<'a>,
        conv_w: WeightBuf<'a>,
        ssm_a: Vec<f32>,
        dt_bias: Vec<f32>,
        ssm_norm: WeightBuf<'a>,
        conv_state: GpuBuf<'a>,
        ssm_state: GpuBuf<'a>,
        channels: usize,
    },
    Qsa {
        wq_gate: GpuWeight<'a>,
        wk: GpuWeight<'a>,
        wv: GpuWeight<'a>,
        wo: GpuWeight<'a>,
        q_norm: WeightBuf<'a>,
        k_norm: WeightBuf<'a>,
        k_cache: GpuBuf<'a>,
        v_cache: GpuBuf<'a>,
        indexer: Option<QsaIndexer<'a>>,
    },
}

struct Qwen4ExpertDisk {
    shard_gate: usize,
    off_gate: u64,
    qt_gate: QuantType,
    bytes_gate: usize,
    shard_up: usize,
    off_up: u64,
    qt_up: QuantType,
    bytes_up: usize,
    shard_down: usize,
    off_down: u64,
    qt_down: QuantType,
    bytes_down: usize,
    slot_up_off: usize,
    slot_down_off: usize,
    ff: usize,
}

struct PleGpuWeights<'a> {
    key: GpuWeight<'a>,
    val: GpuWeight<'a>,
    norm_k: WeightBuf<'a>,
    norm_q: WeightBuf<'a>,
    norm_c: WeightBuf<'a>,
    conv1d: Vec<f32>,
}

struct Qwen4Layer<'a> {
    hc_attn: HcBlock<'a>,
    hc_ffn: HcBlock<'a>,
    ple: Option<PleGpuWeights<'a>>,
    mixer: Qwen4Mixer<'a>,
    router_gpu: GpuWeight<'a>,
    shexp_gate: Option<GpuWeight<'a>>,
    shexp_up: Option<GpuWeight<'a>>,
    shexp_down: Option<GpuWeight<'a>>,
    shexp_router: Option<GpuWeight<'a>>,
    disk: Qwen4ExpertDisk,
}

pub struct Qwen4Runner<'a> {
    pub cfg: Qwen4Config,
    ctx: &'a CudaContext,
    kernels: &'a GpuKernels<'a>,
    readers: Vec<Arc<DirectFileReader>>,
    emb_info: TensorInfo,
    ple_info: Option<TensorInfo>,
    ple_scale: f32,
    ple_hist: Vec<f32>,
    token_history: TokenHistory,
    ple_workspace: PleWorkspace,
    hc_head: HcBlock<'a>,
    output_norm: Option<WeightBuf<'a>>,
    output: GpuWeight<'a>,
    layers: Vec<Qwen4Layer<'a>>,
    expert_vram: VramExpertPool<'a>,
    expert_ram: BoundedRamPool,
    // GPU Scratch
    streams_gpu: GpuBuf<'a>,
    hc_xn: GpuBuf<'a>,
    hc_lo_inj: GpuBuf<'a>,
    hc_inj_tmp: GpuBuf<'a>,
    hc_gate: GpuBuf<'a>,
    ones_lr: GpuBuf<'a>,
    cur: GpuBuf<'a>,
    router_x: GpuBuf<'a>,
    qkvz_raw: GpuBuf<'a>,
    qkv_conv: GpuBuf<'a>,
    z_split: GpuBuf<'a>,
    ba_buf: GpuBuf<'a>,
    gdn_out: GpuBuf<'a>,
    gdn_g: GpuBuf<'a>,
    gdn_beta: GpuBuf<'a>,
    q_full: GpuBuf<'a>,
    q_only: GpuBuf<'a>,
    q_gate: GpuBuf<'a>,
    k_buf: GpuBuf<'a>,
    v_buf: GpuBuf<'a>,
    attn_out: GpuBuf<'a>,
    idx_q_buf: GpuBuf<'a>,
    idx_k_buf: GpuBuf<'a>,
    proj: GpuBuf<'a>,
    exp_g: GpuBuf<'a>,
    exp_u: GpuBuf<'a>,
    exp_o: GpuBuf<'a>,
    moe_acc: GpuBuf<'a>,
    shexp_gate_out: GpuBuf<'a>,
    ple_emb_gpu: GpuBuf<'a>,
    ple_key_gpu: GpuBuf<'a>,
    ple_val_gpu: GpuBuf<'a>,
    ple_norm_gpu: GpuBuf<'a>,
    logits: GpuBuf<'a>,
    router_logits_gpu: GpuBuf<'a>,
    argmax_out: GpuBuf<'a>,
    // Preallocated host scratch
    hc_inject_cpu: Vec<f32>,
    tmp_embd: Vec<f32>,
    emb_raw: Vec<u8>,
    tmp_r_logits: Vec<f32>,
    tmp_ba: Vec<f32>,
    tmp_g_vec: Vec<f32>,
    tmp_b_vec: Vec<f32>,
    tmp_q_split: Vec<f32>,
    tmp_g_split: Vec<f32>,
    tmp_idx_q: Vec<f32>,
    tmp_idx_k: Vec<f32>,
    download_scratch: Vec<f32>,
    route_workspace: RouteWorkspace,
    kv_quant: KvQuant,
    pub total_moe_experts: usize,
    pub vram_preload_experts: usize,
    weights: WeightStore<'a>,
}

impl<'a> Drop for Qwen4Runner<'a> {
    fn drop(&mut self) {
        self.ctx.sync_before_drop();
    }
}

fn read_qwen4_expert(readers: &[Arc<DirectFileReader>], d: &Qwen4ExpertDisk, e: usize, dst: &mut [u8]) -> Result<(), String> {
    let g_off = d.off_gate + (e as u64) * (d.bytes_gate as u64);
    readers[d.shard_gate].read_exact_at(g_off, &mut dst[..d.bytes_gate])?;
    let u_off = d.off_up + (e as u64) * (d.bytes_up as u64);
    readers[d.shard_up].read_exact_at(u_off, &mut dst[d.slot_up_off..d.slot_up_off + d.bytes_up])?;
    let dn_off = d.off_down + (e as u64) * (d.bytes_down as u64);
    readers[d.shard_down].read_exact_at(dn_off, &mut dst[d.slot_down_off..d.slot_down_off + d.bytes_down])?;
    Ok(())
}

fn bind_buf<'a>(b: &mut WeightBuf<'a>, store: Option<&WeightStore<'a>>, base: u64) {
    match store {
        Some(s) => s.bind_resident(b),
        None => b.bind(base),
    }
}

fn bind_qwen_layer<'a>(l: &mut Qwen4Layer<'a>, store: Option<&WeightStore<'a>>, base: u64) {
    l.hc_attn.bind(store, base);
    l.hc_ffn.bind(store, base);
    if let Some(ref mut ple) = l.ple {
        bind_buf(&mut ple.key.buf, store, base);
        bind_buf(&mut ple.val.buf, store, base);
        bind_buf(&mut ple.norm_k, store, base);
        bind_buf(&mut ple.norm_q, store, base);
        bind_buf(&mut ple.norm_c, store, base);
    }
    match &mut l.mixer {
        Qwen4Mixer::DeltaNet { qkv, ba, ssm_out, conv_w, ssm_norm, .. } => {
            match qkv {
                QkvProj::Fused(w) => bind_buf(&mut w.buf, store, base),
                QkvProj::Split { wqkv, wgate } => {
                    bind_buf(&mut wqkv.buf, store, base);
                    bind_buf(&mut wgate.buf, store, base);
                }
            }
            match ba {
                BaProj::Fused(w) => bind_buf(&mut w.buf, store, base),
                BaProj::Split { wbeta, walpha } => {
                    bind_buf(&mut wbeta.buf, store, base);
                    bind_buf(&mut walpha.buf, store, base);
                }
            }
            bind_buf(&mut ssm_out.buf, store, base);
            bind_buf(conv_w, store, base);
            bind_buf(ssm_norm, store, base);
        }
        Qwen4Mixer::Qsa { wq_gate, wk, wv, wo, q_norm, k_norm, indexer, .. } => {
            bind_buf(&mut wq_gate.buf, store, base);
            bind_buf(&mut wk.buf, store, base);
            bind_buf(&mut wv.buf, store, base);
            bind_buf(&mut wo.buf, store, base);
            bind_buf(q_norm, store, base);
            bind_buf(k_norm, store, base);
            if let Some(idx) = indexer {
                bind_buf(&mut idx.q_proj.buf, store, base);
                bind_buf(&mut idx.k_proj.buf, store, base);
            }
        }
    }
    bind_buf(&mut l.router_gpu.buf, store, base);
    if let Some(w) = &mut l.shexp_gate {
        bind_buf(&mut w.buf, store, base);
    }
    if let Some(w) = &mut l.shexp_up {
        bind_buf(&mut w.buf, store, base);
    }
    if let Some(w) = &mut l.shexp_down {
        bind_buf(&mut w.buf, store, base);
    }
    if let Some(w) = &mut l.shexp_router {
        bind_buf(&mut w.buf, store, base);
    }
}

impl<'a> Qwen4Runner<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &'a CudaContext,
        kernels: &'a GpuKernels<'a>,
        gguf: &GgufFile,
        readers: Vec<Arc<DirectFileReader>>,
        max_ctx: usize,
        kv_quant: KvQuant,
        vram_budget_bytes: u64,
        ram_cap_bytes: u64,
    ) -> Result<Self, String> {
        let cfg = Qwen4Config::from_gguf(gguf, max_ctx)?;
        let kv_quant = kv_quant.effective_for(cfg.head_dim);
        let emb_info = gguf.require_tensor("token_embd.weight")?.clone();
        let emb_rb = emb_info.require_quant()?.row_bytes(cfg.n_embd);
        let hc_dim = cfg.hc_mult.checked_mul(cfg.n_embd).ok_or_else(|| "HC dimension overflow".to_string())?;
        let q_dim = cfg.n_head.checked_mul(cfg.head_dim).ok_or_else(|| "Qwen4/Agnes Q dimension overflow".to_string())?;

        let mut weights = WeightStore::new(ctx, readers.clone())?;
        let output_pack = weights.create_pack("qwen4 output")?;
        let output_norm = optional_device_f32(&mut weights, output_pack, gguf.tensor("output_norm.weight"))?;
        let out_info = gguf.tensor("output.weight").unwrap_or(&emb_info);
        let output = register_tensor_to_gpu(&mut weights, output_pack, out_info)?;
        let hc_head_prefix = if gguf.tensor("output_hc_norm.weight").is_some() { "output_hc" } else { "hc_head" };
        let hc_head = HcBlock::load(&mut weights, output_pack, gguf, hc_head_prefix, false, cfg.hc_mult, hc_dim)?;

        let ple_info = gguf.tensor("per_layer_token_embd.weight").cloned();
        let ple_scale = match gguf.tensor("per_layer_token_embd.scale") {
            Some(s) => load_small_f32(&readers, s)?.first().copied().unwrap_or(1.0),
            None => 1.0,
        };

        let channels = cfg.ssm_k_heads * cfg.ssm_d_state * 2 + cfg.ssm_v_heads * cfg.ssm_d_state;
        let z_dim = cfg.ssm_v_heads * cfg.ssm_d_state;
        let max_exp_ff = cfg.expert_ff.iter().copied().max().unwrap_or(1).max(cfg.shared_ff).max(1);
        let ple_in = cfg.ple_heads.saturating_mul(cfg.ple_dim);

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut slot_bytes = 0usize;
        let mut total_moe_experts = 0usize;
        let mut max_low_rank = hc_head.lr;
        let mut max_idx_q = 0usize;
        let mut max_idx_k = 0usize;

        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let pack = weights.create_pack(format!("qwen4 layer {i}"))?;
            let hc_attn = HcBlock::load(&mut weights, pack, gguf, &p("hc_attn"), true, cfg.hc_mult, hc_dim)?;
            let hc_ffn = HcBlock::load(&mut weights, pack, gguf, &p("hc_ffn"), true, cfg.hc_mult, hc_dim)?;
            max_low_rank = max_low_rank.max(hc_attn.lr).max(hc_ffn.lr);

            let ple = if cfg.ple_layer == Some(i) && ple_info.is_some() {
                let key = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ple_key.weight"))?)?;
                let val = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ple_value.weight"))?)?;
                let norm_k = weights.register_f32(pack, gguf.require_tensor(&p("ple_norm_key.weight"))?)?;
                let norm_q = weights.register_f32(pack, gguf.require_tensor(&p("ple_norm_query.weight"))?)?;
                let norm_c = weights.register_f32(pack, gguf.require_tensor(&p("ple_norm_conv.weight"))?)?;
                let conv1d = load_small_f32(&readers, gguf.require_tensor(&p("ple_conv1d.weight"))?)?;
                if key.cols != ple_in || key.rows != hc_dim || val.cols != ple_in || val.rows != cfg.n_embd {
                    return Err(format!("PLE projection shape mismatch on layer {i}"));
                }
                if conv1d.len() != hc_dim * cfg.ple_conv_k {
                    return Err(format!("PLE conv1d on layer {i} has {} elems, expected {}", conv1d.len(), hc_dim * cfg.ple_conv_k));
                }
                Some(PleGpuWeights { key, val, norm_k, norm_q, norm_c, conv1d })
            } else {
                None
            };

            let mixer = if cfg.is_recr[i] {
                let qkv = if let Some(t) = gguf.tensor(&p("attn_qkv_gate.weight")) {
                    let w = register_tensor_to_gpu(&mut weights, pack, t)?;
                    if w.cols != cfg.n_embd || w.rows != channels + z_dim {
                        return Err(format!("fused '{}' shape [{}, {}], expected [{}, {}]", t.name, w.cols, w.rows, cfg.n_embd, channels + z_dim));
                    }
                    QkvProj::Fused(w)
                } else {
                    let wqkv = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_qkv.weight"))?)?;
                    let wgate = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_gate.weight"))?)?;
                    QkvProj::Split { wqkv, wgate }
                };
                let ba = if let Some(t) = gguf.tensor(&p("ssm_beta_alpha.weight")) {
                    let w = register_tensor_to_gpu(&mut weights, pack, t)?;
                    if w.cols != cfg.n_embd || w.rows != cfg.ssm_v_heads * 2 {
                        return Err(format!("fused '{}' shape [{}, {}], expected [{}, {}]", t.name, w.cols, w.rows, cfg.n_embd, cfg.ssm_v_heads * 2));
                    }
                    BaProj::Fused(w)
                } else {
                    let wbeta = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ssm_beta.weight"))?)?;
                    let walpha = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ssm_alpha.weight"))?)?;
                    BaProj::Split { wbeta, walpha }
                };
                let conv_state = ctx.alloc(channels * (cfg.ssm_conv_k - 1) * 4)?;
                conv_state.zero()?;
                let ssm_state = ctx.alloc(cfg.ssm_v_heads * cfg.ssm_d_state * cfg.ssm_d_state * 4)?;
                ssm_state.zero()?;
                let ssm_a = load_small_f32(&readers, gguf.require_tensor(&p("ssm_a"))?)?;
                let dt_bias = load_small_f32(&readers, gguf.require_tensor(&p("ssm_dt.bias"))?)?;
                if ssm_a.len() != cfg.ssm_v_heads || dt_bias.len() != cfg.ssm_v_heads {
                    return Err(format!("DeltaNet ssm_a/dt_bias length mismatch on layer {i}"));
                }
                Qwen4Mixer::DeltaNet {
                    qkv,
                    ba,
                    ssm_out: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ssm_out.weight"))?)?,
                    conv_w: weights.register_f32(pack, gguf.require_tensor(&p("ssm_conv1d.weight"))?)?,
                    ssm_a,
                    dt_bias,
                    ssm_norm: weights.register_f32(pack, gguf.require_tensor(&p("ssm_norm.weight"))?)?,
                    conv_state,
                    ssm_state,
                    channels,
                }
            } else {
                let kv_bytes = kv_quant.cache_bytes(cfg.max_ctx, cfg.n_kv, cfg.head_dim);
                let ratio = cfg.compress_ratios.get(i).copied().unwrap_or(0);
                let indexer = if ratio > 1
                    && cfg.idx_n_heads > 0
                    && cfg.idx_head_dim > 0
                    && cfg.idx_top_k >= ratio
                    && gguf.tensor(&p("indexer.q_proj.weight")).is_some()
                    && gguf.tensor(&p("indexer.k_proj.weight")).is_some()
                    && gguf.tensor(&p("indexer.q_norm.weight")).is_some()
                    && gguf.tensor(&p("indexer.k_norm.weight")).is_some()
                {
                    let q_proj = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("indexer.q_proj.weight"))?)?;
                    let k_proj = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("indexer.k_proj.weight"))?)?;
                    let q_norm = load_small_f32(&readers, gguf.require_tensor(&p("indexer.q_norm.weight"))?)?;
                    let k_norm = load_small_f32(&readers, gguf.require_tensor(&p("indexer.k_norm.weight"))?)?;
                    max_idx_q = max_idx_q.max(cfg.idx_n_heads * cfg.idx_head_dim);
                    max_idx_k = max_idx_k.max(cfg.idx_head_dim);
                    Some(QsaIndexer {
                        q_proj,
                        k_proj,
                        q_norm,
                        k_norm,
                        n_heads: cfg.idx_n_heads,
                        head_dim: cfg.idx_head_dim,
                        compress_ratio: ratio,
                        top_k: cfg.idx_top_k,
                        tail_raw: vec![0.0f32; ratio * cfg.idx_head_dim],
                        tail_len: 0,
                        pooled: Vec::new(),
                    })
                } else {
                    None
                };
                Qwen4Mixer::Qsa {
                    wq_gate: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_q.weight"))?)?,
                    wk: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_k.weight"))?)?,
                    wv: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_v.weight"))?)?,
                    wo: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_output.weight"))?)?,
                    q_norm: weights.register_f32(pack, gguf.require_tensor(&p("attn_q_norm.weight"))?)?,
                    k_norm: weights.register_f32(pack, gguf.require_tensor(&p("attn_k_norm.weight"))?)?,
                    k_cache: ctx.alloc(kv_bytes)?,
                    v_cache: ctx.alloc(kv_bytes)?,
                    indexer,
                }
            };

            let ef = cfg.expert_ff[i];
            let gi = gguf.require_tensor(&p("ffn_gate_exps.weight"))?;
            let ui = gguf.require_tensor(&p("ffn_up_exps.weight"))?;
            let di = gguf.require_tensor(&p("ffn_down_exps.weight"))?;
            let qt_g = gi.require_quant()?;
            let qt_u = ui.require_quant()?;
            let qt_d = di.require_quant()?;
            let bg = qt_g.row_bytes(cfg.n_embd) * ef;
            let bu = qt_u.row_bytes(cfg.n_embd) * ef;
            let bd = qt_d.row_bytes(ef) * cfg.n_embd;
            let slot_up_off = bg.div_ceil(256) * 256;
            let slot_down_off = (slot_up_off + bu).div_ceil(256) * 256;
            let tot = (slot_down_off + bd).div_ceil(256) * 256;
            slot_bytes = slot_bytes.max(tot);
            total_moe_experts += cfg.n_expert;

            let shexp_gate = optional_device_raw(&mut weights, pack, gguf.tensor(&p("ffn_gate_shexp.weight")))?;
            let shexp_up = optional_device_raw(&mut weights, pack, gguf.tensor(&p("ffn_up_shexp.weight")))?;
            let shexp_down = optional_device_raw(&mut weights, pack, gguf.tensor(&p("ffn_down_shexp.weight")))?;
            let shexp_router = optional_device_raw(&mut weights, pack, gguf.tensor(&p("ffn_gate_inp_shexp.weight")))?;

            layers.push(Qwen4Layer {
                hc_attn,
                hc_ffn,
                ple,
                mixer,
                router_gpu: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_gate_inp.weight"))?)?,
                shexp_gate,
                shexp_up,
                shexp_down,
                shexp_router,
                disk: Qwen4ExpertDisk {
                    shard_gate: gi.shard_idx,
                    off_gate: gi.file_offset,
                    qt_gate: qt_g,
                    bytes_gate: bg,
                    shard_up: ui.shard_idx,
                    off_up: ui.file_offset,
                    qt_up: qt_u,
                    bytes_up: bu,
                    shard_down: di.shard_idx,
                    off_down: di.file_offset,
                    qt_down: qt_d,
                    bytes_down: bd,
                    slot_up_off,
                    slot_down_off,
                    ff: ef,
                },
            });
        }

        let reserve: u64 = 96 * 1024 * 1024 + (cfg.vocab as u64) * 4;
        let avail = if total_moe_experts == 0 {
            0
        } else {
            weights.expert_budget(vram_budget_bytes, reserve, slot_bytes, cfg.n_used)?
        };
        let vram_slots = if total_moe_experts == 0 { 0 } else { ((avail / (slot_bytes.max(256) as u64)) as usize).min(total_moe_experts) };
        if total_moe_experts > 0 && vram_slots == 0 {
            return Err(format!("no VRAM remains for one routed-expert slot ({} bytes) after reserving the trunk working set; increase the VRAM budget", slot_bytes.max(256)));
        }
        let mut expert_vram = VramExpertPool::new(ctx, vram_slots, slot_bytes.max(256))?;
        let expert_ram = BoundedRamPool::new(0);

        let mut preloaded = 0usize;
        'outer: for (li, l) in layers.iter().enumerate() {
            for e in 0..cfg.n_expert {
                if preloaded >= vram_slots {
                    break 'outer;
                }
                let tot = l.disk.slot_down_off + l.disk.bytes_down;
                expert_vram.insert_with((li as u32, e as u32), tot, false, |dst| read_qwen4_expert(&readers, &l.disk, e, dst))?;
                preloaded += 1;
            }
        }
        ctx.sync_dma()?;

        let hist_len = if cfg.ple_layer.is_some() {
            cfg.ple_conv_k.saturating_sub(1).checked_mul(cfg.ple_ngram).ok_or_else(|| "PLE history size overflow".to_string())?
        } else {
            0
        };
        let ple_hist_elems = hist_len.checked_mul(hc_dim).ok_or_else(|| "PLE history byte size overflow".to_string())?;
        let ple_raw_row_bytes = match ple_info.as_ref() {
            Some(info) => info.require_quant()?.row_bytes(cfg.ple_dim),
            None => 0,
        };
        let ple_workspace = PleWorkspace::new(&cfg, ple_raw_row_bytes, hc_dim, cfg.n_embd)?;
        let token_history = TokenHistory::new(cfg.ple_ngram.max(1), cfg.ple_eos);
        let download_len = q_dim.checked_mul(2).ok_or_else(|| "Qwen4 download workspace overflow".to_string())?.max(cfg.n_embd).max(hc_dim);
        let download_scratch = vec![0.0f32; download_len];
        let route_workspace = RouteWorkspace::new(cfg.n_expert, cfg.n_used);
        let ones_lr = ctx.upload_vec_f32(&vec![1.0f32; max_low_rank.max(1)])?;

        let mut runner = Self {
            streams_gpu: ctx.alloc(hc_dim * 4)?,
            hc_xn: ctx.alloc(hc_dim * 4)?,
            hc_lo_inj: ctx.alloc((max_low_rank + cfg.hc_mult).max(1) * 4)?,
            hc_inj_tmp: ctx.alloc(cfg.hc_mult.max(1) * 4)?,
            hc_gate: ctx.alloc(hc_dim * 4)?,
            ones_lr,
            cur: ctx.alloc(cfg.n_embd * 4)?,
            router_x: ctx.alloc(cfg.n_embd * 4)?,
            qkvz_raw: ctx.alloc((channels + z_dim).max(1) * 4)?,
            qkv_conv: ctx.alloc(channels.max(1) * 4)?,
            z_split: ctx.alloc(z_dim.max(1) * 4)?,
            ba_buf: ctx.alloc((cfg.ssm_v_heads * 2).max(1) * 4)?,
            gdn_out: ctx.alloc(z_dim.max(1) * 4)?,
            gdn_g: ctx.alloc(cfg.ssm_v_heads.max(1) * 4)?,
            gdn_beta: ctx.alloc(cfg.ssm_v_heads.max(1) * 4)?,
            q_full: ctx.alloc(q_dim * 2 * 4)?,
            q_only: ctx.alloc(q_dim * 4)?,
            q_gate: ctx.alloc(q_dim * 4)?,
            k_buf: ctx.alloc(cfg.n_kv * cfg.head_dim * 4)?,
            v_buf: ctx.alloc(cfg.n_kv * cfg.head_dim * 4)?,
            attn_out: ctx.alloc(q_dim * 4)?,
            idx_q_buf: ctx.alloc(max_idx_q.max(1) * 4)?,
            idx_k_buf: ctx.alloc(max_idx_k.max(1) * 4)?,
            proj: ctx.alloc(cfg.n_embd * 4)?,
            exp_g: ctx.alloc(max_exp_ff * 4)?,
            exp_u: ctx.alloc(max_exp_ff * 4)?,
            exp_o: ctx.alloc(cfg.n_embd * 4)?,
            moe_acc: ctx.alloc(cfg.n_embd * 4)?,
            shexp_gate_out: ctx.alloc(4)?,
            ple_emb_gpu: ctx.alloc(ple_in.max(1) * 4)?,
            ple_key_gpu: ctx.alloc(hc_dim * 4)?,
            ple_val_gpu: ctx.alloc(cfg.n_embd * 4)?,
            ple_norm_gpu: ctx.alloc(hc_dim * 4)?,
            logits: ctx.alloc(cfg.vocab * 4)?,
            router_logits_gpu: ctx.alloc(cfg.n_expert * 4)?,
            argmax_out: ctx.alloc(4)?,
            hc_inject_cpu: vec![0.0f32; cfg.hc_mult],
            tmp_embd: vec![0.0f32; cfg.n_embd],
            emb_raw: vec![0u8; emb_rb],
            tmp_r_logits: vec![0.0f32; cfg.n_expert],
            tmp_ba: vec![0.0f32; cfg.ssm_v_heads * 2],
            tmp_g_vec: vec![0.0f32; cfg.ssm_v_heads],
            tmp_b_vec: vec![0.0f32; cfg.ssm_v_heads],
            tmp_q_split: vec![0.0f32; q_dim],
            tmp_g_split: vec![0.0f32; q_dim],
            tmp_idx_q: vec![0.0f32; max_idx_q],
            tmp_idx_k: vec![0.0f32; max_idx_k],
            download_scratch,
            route_workspace,
            kv_quant,
            ple_hist: vec![0.0f32; ple_hist_elems],
            token_history,
            ple_workspace,
            cfg,
            ctx,
            kernels,
            readers,
            emb_info,
            ple_info,
            ple_scale,
            hc_head,
            output_norm,
            output,
            layers,
            expert_vram,
            expert_ram,
            total_moe_experts,
            vram_preload_experts: preloaded,
            weights,
        };
        runner.weights.finalize(vram_budget_bytes, ram_cap_bytes)?;
        if let Some(ref mut norm) = runner.output_norm {
            runner.weights.bind_resident(norm);
        }
        runner.weights.bind_resident(&mut runner.output.buf);
        runner.hc_head.bind(Some(&runner.weights), 0);
        for l in &mut runner.layers {
            bind_qwen_layer(l, Some(&runner.weights), 0);
        }
        let ram_cap = if vram_slots >= total_moe_experts {
            0
        } else {
            ram_cap_bytes
                .saturating_sub(lmx_core::try_current_rss_bytes()?)
                .saturating_sub(ram_headroom_bytes(ram_cap_bytes))
        };
        runner.expert_ram = BoundedRamPool::new(ram_cap);
        Ok(runner)
    }

    pub fn reset_state(&mut self) -> Result<(), String> {
        self.ple_hist.fill(0.0);
        self.token_history.clear();
        for l in &mut self.layers {
            match &mut l.mixer {
                Qwen4Mixer::DeltaNet { conv_state, ssm_state, .. } => {
                    conv_state.zero_async()?;
                    ssm_state.zero_async()?;
                }
                Qwen4Mixer::Qsa { indexer: Some(idx), .. } => idx.reset(),
                Qwen4Mixer::Qsa { indexer: None, .. } => {}
            }
        }
        self.ctx.sync_compute()
    }

    fn resolve_layer(&mut self, index: usize) -> Result<(), String> {
        let key = self.layers[index].router_gpu.buf.pack_key().ok_or_else(|| "Qwen4/Agnes trunk layer is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        bind_qwen_layer(&mut self.layers[index], None, base);
        Ok(())
    }

    fn resolve_output(&mut self) -> Result<(), String> {
        let key = self.output.buf.pack_key().ok_or_else(|| "Qwen4/Agnes output weight is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        if let Some(ref mut norm) = self.output_norm {
            norm.bind(base);
        }
        self.output.buf.bind(base);
        self.hc_head.bind(None, base);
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
        self.expert_vram.reset_stats();
        self.expert_ram.reset_stats();
    }

    /// Gather Direct-NVMe Engram PLE n-gram hash rows and apply GPU projections + dilated conv.
    fn apply_ple(&mut self, layer_idx: usize, token_id: u32) -> Result<(), String> {
        let Some(pinfo) = self.ple_info.as_ref() else {
            return Ok(());
        };
        if self.layers[layer_idx].ple.is_none() {
            return Ok(());
        }
        let qt = pinfo.require_quant()?;
        let ple_file_offset = pinfo.file_offset;
        let ple_shard = pinfo.shard_idx;
        self.token_history.push(token_id)?;

        let rb = qt.row_bytes(self.cfg.ple_dim);
        let ple_in = self.cfg.ple_heads.checked_mul(self.cfg.ple_dim).ok_or_else(|| "PLE embedding size overflow".to_string())?;
        let hc = self.cfg.hc_mult;
        let ne = self.cfg.n_embd;
        let hc_dim = hc.checked_mul(ne).ok_or_else(|| "HC dimension overflow".to_string())?;

        // Prior EOS resets earlier context without cutting the current token itself.
        self.ple_workspace.ctx_toks[..self.cfg.ple_ngram].fill(self.cfg.ple_eos as u64);
        let len = self.token_history.len();
        if len > 0 {
            self.ple_workspace.ctx_toks[0] = self.token_history.back(0).ok_or_else(|| "PLE current token is missing".to_string())? as u64;
            let mut cut = false;
            for s in 1..self.cfg.ple_ngram {
                if s >= len {
                    cut = true;
                } else {
                    let prev = self.token_history.back(s).ok_or_else(|| "PLE history window is inconsistent".to_string())?;
                    if prev == self.cfg.ple_eos {
                        cut = true;
                    }
                    self.ple_workspace.ctx_toks[s] = if cut { self.cfg.ple_eos as u64 } else { prev as u64 };
                }
            }
        }
        let mut h_idx = 0usize;
        let heads_per = if self.cfg.ple_ngram > 1 { self.cfg.ple_heads / (self.cfg.ple_ngram - 1) } else { 0 };
        for n in 2..=self.cfg.ple_ngram {
            let mut mixed = 0u64;
            for j in 0..n {
                let m = self.cfg.ple_mult.get(j).copied().unwrap_or(1);
                mixed ^= self.ple_workspace.ctx_toks[j].wrapping_mul(m);
            }
            for _ in 0..heads_per {
                if h_idx >= self.cfg.ple_heads {
                    break;
                }
                let vocab_h = self.cfg.ple_vocabs.get(h_idx).copied().unwrap_or(1).max(1);
                let off_h = self.cfg.ple_offsets.get(h_idx).copied().unwrap_or(0);
                let row = (mixed % vocab_h) + off_h;
                let file_off = ple_file_offset + row * (rb as u64);
                self.readers[ple_shard].read_exact_at(file_off, &mut self.ple_workspace.raw_row[..rb])?;
                let dst = &mut self.ple_workspace.emb[h_idx * self.cfg.ple_dim..(h_idx + 1) * self.cfg.ple_dim];
                dequantize_row(qt, &self.ple_workspace.raw_row[..rb], dst);
                if self.ple_scale != 1.0 {
                    for v in dst.iter_mut() {
                        *v *= self.ple_scale;
                    }
                }
                h_idx += 1;
            }
        }

        upload_f32_slice(self.ctx, self.ple_emb_gpu.ptr, &self.ple_workspace.emb[..ple_in])?;
        let ple = self.layers[layer_idx].ple.as_ref().unwrap();
        self.kernels.gemv(ple.key.qt, ple.key.buf.ptr, self.ple_emb_gpu.ptr, self.ple_key_gpu.ptr, hc_dim, ple_in)?;
        self.kernels.gemv(ple.val.qt, ple.val.buf.ptr, self.ple_emb_gpu.ptr, self.ple_val_gpu.ptr, ne, ple_in)?;
        for c in 0..hc {
            let off = (c * ne * 4) as u64;
            self.kernels.rmsnorm_f32(self.ple_key_gpu.ptr + off, self.ple_key_gpu.ptr + off, ple.norm_k.ptr + off, 1, ne, self.cfg.eps)?;
            self.kernels.rmsnorm_f32(self.ple_norm_gpu.ptr + off, self.streams_gpu.ptr + off, ple.norm_q.ptr + off, 1, ne, self.cfg.eps)?;
        }
        download_f32_into(self.ctx, self.ple_key_gpu.ptr, hc_dim, &mut self.ple_workspace.kn)?;
        download_f32_into(self.ctx, self.ple_norm_gpu.ptr, hc_dim, &mut self.ple_workspace.qn)?;
        download_f32_into(self.ctx, self.ple_val_gpu.ptr, ne, &mut self.ple_workspace.val)?;

        let inv_sq = 1.0 / (ne as f32).sqrt();
        for c in 0..hc {
            let s = c * ne;
            let dot: f32 = self.ple_workspace.kn[s..s + ne].iter().zip(&self.ple_workspace.qn[s..s + ne]).map(|(a, b)| a * b).sum();
            let sd = dot * inv_sq;
            let g = sigmoid(sd.signum() * sd.abs().max(1e-6).sqrt());
            for d in 0..ne {
                self.ple_workspace.gated[s + d] = self.ple_workspace.val[d] * g;
            }
        }
        upload_f32_slice(self.ctx, self.ple_norm_gpu.ptr, &self.ple_workspace.gated[..hc_dim])?;
        for c in 0..hc {
            let off = (c * ne * 4) as u64;
            self.kernels.rmsnorm_f32(self.ple_norm_gpu.ptr + off, self.ple_norm_gpu.ptr + off, ple.norm_c.ptr + off, 1, ne, self.cfg.eps)?;
        }
        download_f32_into(self.ctx, self.ple_norm_gpu.ptr, hc_dim, &mut self.ple_workspace.normed)?;

        let kern = self.cfg.ple_conv_k;
        let dil = self.cfg.ple_ngram;
        let hist = kern.saturating_sub(1) * dil;
        for ch in 0..hc_dim {
            let mut sum = 0.0f32;
            let cw = &ple.conv1d[ch * kern..(ch + 1) * kern];
            for kk in 0..kern {
                let back = (kern - 1 - kk) * dil;
                let xv = if back == 0 {
                    self.ple_workspace.normed[ch]
                } else {
                    self.ple_hist[(hist - back) * hc_dim + ch]
                };
                sum += xv * cw[kk];
            }
            self.ple_workspace.conv_out[ch] = silu(sum);
        }
        if hist > 0 {
            self.ple_hist.copy_within(hc_dim.., 0);
            self.ple_hist[(hist - 1) * hc_dim..].copy_from_slice(&self.ple_workspace.normed[..hc_dim]);
        }
        for i in 0..hc_dim {
            self.ple_workspace.gated[i] += self.ple_workspace.conv_out[i];
        }
        upload_f32_slice(self.ctx, self.ple_norm_gpu.ptr, &self.ple_workspace.gated[..hc_dim])?;
        self.kernels.axpy_f32(self.streams_gpu.ptr, self.streams_gpu.ptr, self.ple_norm_gpu.ptr, 1.0, hc_dim)
    }

    pub fn step(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<(), String> {
        if pos >= self.cfg.max_ctx {
            return Err(format!("context limit {} reached", self.cfg.max_ctx));
        }

        let ne = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let hc_dim = hc * ne;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv * self.cfg.head_dim;
        let kq_scale = 1.0 / (self.cfg.head_dim as f32).sqrt();

        // Stream token embedding straight from SSD & broadcast across `hc_mult` GPU residual streams.
        let emb_qt = self.emb_info.require_quant()?;
        let rb = emb_qt.row_bytes(ne);
        self.readers[self.emb_info.shard_idx]
            .read_exact_at(self.emb_info.file_offset + (token_id as u64) * (rb as u64), &mut self.emb_raw)?;
        dequantize_row(emb_qt, &self.emb_raw, &mut self.tmp_embd);
        upload_f32_slice(self.ctx, self.cur.ptr, &self.tmp_embd)?;
        for c in 0..hc {
            self.kernels.copy_f32(self.streams_gpu.ptr + (c * ne * 4) as u64, self.cur.ptr, ne)?;
        }

        for li in 0..self.cfg.n_layer {
            self.resolve_layer(li)?;
            if self.cfg.ple_layer == Some(li) {
                self.apply_ple(li, token_id)?;
            }

            {
                let l = &self.layers[li];
                l.hc_attn.mix_gpu(
                    self.ctx,
                    self.kernels,
                    self.streams_gpu.ptr,
                    self.cur.ptr,
                    self.hc_xn.ptr,
                    self.hc_lo_inj.ptr,
                    self.hc_inj_tmp.ptr,
                    self.hc_gate.ptr,
                    self.ones_lr.ptr,
                    &mut self.hc_inject_cpu,
                    hc,
                    ne,
                    self.cfg.eps,
                )?;
            }

            let l = &mut self.layers[li];
            match &mut l.mixer {
                Qwen4Mixer::DeltaNet { qkv, ba, ssm_out, conv_w, ssm_a, dt_bias, ssm_norm, conv_state, ssm_state, channels } => {
                    let ch = *channels;
                    let z_dim = self.cfg.ssm_v_heads * self.cfg.ssm_d_state;
                    let (qkv_in_ptr, z_ptr) = match qkv {
                        QkvProj::Fused(w) => {
                            self.kernels.gemv(w.qt, w.buf.ptr, self.cur.ptr, self.qkvz_raw.ptr, ch + z_dim, ne)?;
                            (self.qkvz_raw.ptr, self.qkvz_raw.ptr + (ch * 4) as u64)
                        }
                        QkvProj::Split { wqkv, wgate } => {
                            let any_dp4a = GpuKernels::is_dp4a_supported(wqkv.qt, ne) || GpuKernels::is_dp4a_supported(wgate.qt, ne);
                            if any_dp4a {
                                self.kernels.quantize_q8_32(self.cur.ptr, ne)?;
                            }
                            if GpuKernels::is_dp4a_supported(wqkv.qt, ne) {
                                self.kernels.gemv_prequant(wqkv.qt, wqkv.buf.ptr, self.cur.ptr, self.qkvz_raw.ptr, ch, ne)?;
                            } else {
                                self.kernels.gemv(wqkv.qt, wqkv.buf.ptr, self.cur.ptr, self.qkvz_raw.ptr, ch, ne)?;
                            }
                            if GpuKernels::is_dp4a_supported(wgate.qt, ne) {
                                self.kernels.gemv_prequant(wgate.qt, wgate.buf.ptr, self.cur.ptr, self.z_split.ptr, z_dim, ne)?;
                            } else {
                                self.kernels.gemv(wgate.qt, wgate.buf.ptr, self.cur.ptr, self.z_split.ptr, z_dim, ne)?;
                            }
                            (self.qkvz_raw.ptr, self.z_split.ptr)
                        }
                    };
                    self.kernels.conv1d_silu_step_f32(self.qkv_conv.ptr, conv_state.ptr, qkv_in_ptr, conv_w.ptr, ch, self.cfg.ssm_conv_k)?;
                    let kd = self.cfg.ssm_k_heads * self.cfg.ssm_d_state;
                    let q_ptr = self.qkv_conv.ptr;
                    let k_ptr = q_ptr + (kd * 4) as u64;
                    let v_ptr = k_ptr + (kd * 4) as u64;
                    self.kernels.l2norm_heads_f32(q_ptr, self.cfg.ssm_d_state, self.cfg.ssm_k_heads, self.cfg.eps)?;
                    self.kernels.l2norm_heads_f32(k_ptr, self.cfg.ssm_d_state, self.cfg.ssm_k_heads, self.cfg.eps)?;

                    let vh = self.cfg.ssm_v_heads;
                    match ba {
                        BaProj::Fused(w) => {
                            self.kernels.gemv(w.qt, w.buf.ptr, self.cur.ptr, self.ba_buf.ptr, vh * 2, ne)?;
                            download_f32_into(self.ctx, self.ba_buf.ptr, vh * 2, &mut self.tmp_ba)?;
                            for hi in 0..vh {
                                self.tmp_b_vec[hi] = sigmoid(self.tmp_ba[hi]);
                                self.tmp_g_vec[hi] = softplus(self.tmp_ba[vh + hi] + dt_bias[hi]) * ssm_a[hi];
                            }
                        }
                        BaProj::Split { wbeta, walpha } => {
                            self.kernels.gemv(wbeta.qt, wbeta.buf.ptr, self.cur.ptr, self.ba_buf.ptr, vh, ne)?;
                            self.kernels.gemv(walpha.qt, walpha.buf.ptr, self.cur.ptr, self.ba_buf.ptr + (vh * 4) as u64, vh, ne)?;
                            download_f32_into(self.ctx, self.ba_buf.ptr, vh * 2, &mut self.tmp_ba)?;
                            for hi in 0..vh {
                                self.tmp_b_vec[hi] = sigmoid(self.tmp_ba[hi]);
                                self.tmp_g_vec[hi] = softplus(self.tmp_ba[vh + hi] + dt_bias[hi]) * ssm_a[hi];
                            }
                        }
                    }
                    upload_f32_slice(self.ctx, self.gdn_g.ptr, &self.tmp_g_vec[..vh])?;
                    upload_f32_slice(self.ctx, self.gdn_beta.ptr, &self.tmp_b_vec[..vh])?;

                    self.kernels.gdn_step_f32(
                        self.gdn_out.ptr,
                        ssm_state.ptr,
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        self.gdn_g.ptr,
                        self.gdn_beta.ptr,
                        self.cfg.ssm_d_state,
                        self.cfg.ssm_d_state,
                        self.cfg.ssm_k_heads,
                        vh,
                    )?;
                    self.kernels.scale_f32(self.gdn_out.ptr, self.gdn_out.ptr, 1.0 / (self.cfg.ssm_d_state as f32).sqrt(), z_dim)?;
                    self.kernels.gdn_gated_rms_sigmoid_f32(self.gdn_out.ptr, self.gdn_out.ptr, z_ptr, ssm_norm.ptr, self.cfg.ssm_d_state, vh, self.cfg.eps)?;
                    self.kernels.gemv(ssm_out.qt, ssm_out.buf.ptr, self.gdn_out.ptr, self.proj.ptr, ne, z_dim)?;
                }
                Qwen4Mixer::Qsa { wq_gate, wk, wv, wo, q_norm, k_norm, k_cache, v_cache, indexer } => {
                    let any_qsa_dp4a = GpuKernels::is_dp4a_supported(wq_gate.qt, ne)
                        || GpuKernels::is_dp4a_supported(wk.qt, ne)
                        || GpuKernels::is_dp4a_supported(wv.qt, ne);
                    if any_qsa_dp4a {
                        self.kernels.quantize_q8_32(self.cur.ptr, ne)?;
                    }
                    for (w, dst, rows) in [(wq_gate, self.q_full.ptr, q_dim * 2), (wk, self.k_buf.ptr, kv_dim), (wv, self.v_buf.ptr, kv_dim)] {
                        if GpuKernels::is_dp4a_supported(w.qt, ne) {
                            self.kernels.gemv_prequant(w.qt, w.buf.ptr, self.cur.ptr, dst, rows, ne)?;
                        } else {
                            self.kernels.gemv(w.qt, w.buf.ptr, self.cur.ptr, dst, rows, ne)?;
                        }
                    }
                    download_f32_into(self.ctx, self.q_full.ptr, q_dim * 2, &mut self.download_scratch)?;
                    let hd = self.cfg.head_dim;
                    for hi in 0..self.cfg.n_head {
                        self.tmp_q_split[hi * hd..(hi + 1) * hd].copy_from_slice(&self.download_scratch[hi * hd * 2..hi * hd * 2 + hd]);
                        self.tmp_g_split[hi * hd..(hi + 1) * hd].copy_from_slice(&self.download_scratch[hi * hd * 2 + hd..(hi + 1) * hd * 2]);
                    }
                    upload_f32_slice(self.ctx, self.q_only.ptr, &self.tmp_q_split)?;
                    upload_f32_slice(self.ctx, self.q_gate.ptr, &self.tmp_g_split)?;
                    self.kernels.rmsnorm_f32(self.q_only.ptr, self.q_only.ptr, q_norm.ptr, self.cfg.n_head, hd, self.cfg.eps)?;
                    self.kernels.rmsnorm_f32(self.k_buf.ptr, self.k_buf.ptr, k_norm.ptr, self.cfg.n_kv, hd, self.cfg.eps)?;
                    self.kernels.rope_f32(self.q_only.ptr, hd, self.cfg.n_head, pos, self.cfg.n_rot, self.cfg.rope_base, true)?;
                    self.kernels.rope_f32(self.k_buf.ptr, hd, self.cfg.n_kv, pos, self.cfg.n_rot, self.cfg.rope_base, true)?;
                    self.kernels.kv_store_q(self.kv_quant, k_cache.ptr, v_cache.ptr, self.k_buf.ptr, self.v_buf.ptr, self.cfg.n_kv, hd, self.cfg.max_ctx, pos)?;

                    let mut used_sparse = false;
                    if let Some(idx) = indexer.as_mut() {
                        let id = idx.head_dim;
                        let inh = idx.n_heads;
                        self.kernels.gemv(idx.k_proj.qt, idx.k_proj.buf.ptr, self.cur.ptr, self.idx_k_buf.ptr, id, ne)?;
                        download_f32_into(self.ctx, self.idx_k_buf.ptr, id, &mut self.tmp_idx_k)?;
                        idx.push_raw_key(&self.tmp_idx_k[..id], pos, self.cfg.n_rot, self.cfg.rope_base, self.cfg.eps);
                        if idx.needs_sparse() {
                            self.kernels.gemv(idx.q_proj.qt, idx.q_proj.buf.ptr, self.cur.ptr, self.idx_q_buf.ptr, inh * id, ne)?;
                            download_f32_into(self.ctx, self.idx_q_buf.ptr, inh * id, &mut self.tmp_idx_q)?;
                            for h in 0..inh {
                                let src = &self.tmp_idx_q[h * id..(h + 1) * id].to_vec();
                                let dst = &mut self.tmp_idx_q[h * id..(h + 1) * id];
                                rmsnorm(src, &idx.q_norm, self.cfg.eps, dst);
                                apply_rope_head(dst, pos, self.cfg.n_rot, self.cfg.rope_base, true);
                            }
                            let selected = select_qsa_positions(&self.tmp_idx_q[..inh * id], &idx.pooled, inh, id, idx.compress_ratio, idx.top_k, pos + 1);
                            download_f32_into(self.ctx, self.q_only.ptr, q_dim, &mut self.tmp_q_split)?;
                            sparse_qsa_attention_cpu(
                                self.ctx,
                                self.kv_quant,
                                &self.tmp_q_split,
                                k_cache.ptr,
                                v_cache.ptr,
                                self.cfg.n_head,
                                self.cfg.n_kv,
                                hd,
                                &selected,
                                kq_scale,
                                &mut self.download_scratch[..q_dim],
                            )?;
                            upload_f32_slice(self.ctx, self.attn_out.ptr, &self.download_scratch[..q_dim])?;
                            used_sparse = true;
                        }
                    }
                    if !used_sparse {
                        self.kernels.attn_decode_q(self.kv_quant, self.attn_out.ptr, self.q_only.ptr, k_cache.ptr, v_cache.ptr, self.cfg.n_head, self.cfg.n_kv, hd, pos + 1, kq_scale, 0)?;
                    }
                    self.kernels.sigmoid_mul_f32(self.attn_out.ptr, self.attn_out.ptr, self.q_gate.ptr, q_dim)?;
                    self.kernels.gemv(wo.qt, wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, ne, q_dim)?;
                }
            }

            HcBlock::combine_gpu(self.kernels, self.streams_gpu.ptr, self.proj.ptr, &self.hc_inject_cpu, hc, ne)?;

            // MoE FFN with HC mix/combine.
            let l = &self.layers[li];
            l.hc_ffn.mix_gpu(
                self.ctx,
                self.kernels,
                self.streams_gpu.ptr,
                self.cur.ptr,
                self.hc_xn.ptr,
                self.hc_lo_inj.ptr,
                self.hc_inj_tmp.ptr,
                self.hc_gate.ptr,
                self.ones_lr.ptr,
                &mut self.hc_inject_cpu,
                hc,
                ne,
                self.cfg.eps,
            )?;

            self.kernels.copy_f32(self.router_x.ptr, self.cur.ptr, ne)?;
            self.kernels.gemv(l.router_gpu.qt, l.router_gpu.buf.ptr, self.router_x.ptr, self.router_logits_gpu.ptr, self.cfg.n_expert, ne)?;
            download_f32_into(self.ctx, self.router_logits_gpu.ptr, self.cfg.n_expert, &mut self.tmp_r_logits)?;
            route_softmax_topk_into(&self.tmp_r_logits, self.cfg.n_used, self.cfg.expert_scale, &mut self.route_workspace)?;

            let exp_gu_dp4a = GpuKernels::is_dp4a_supported(l.disk.qt_gate, ne) || GpuKernels::is_dp4a_supported(l.disk.qt_up, ne);
            let exp_d_dp4a = GpuKernels::is_dp4a_supported(l.disk.qt_down, l.disk.ff);
            let shexp_gu_dp4a = l.shexp_gate.as_ref().is_some_and(|sg| GpuKernels::is_dp4a_supported(sg.qt, ne))
                || l.shexp_up.as_ref().is_some_and(|su| GpuKernels::is_dp4a_supported(su.qt, ne));
            let mut q8_cur_valid = false;
            if exp_gu_dp4a || shexp_gu_dp4a {
                self.kernels.quantize_q8_32(self.cur.ptr, ne)?;
                q8_cur_valid = true;
            }

            self.moe_acc.zero_async()?;
            let total_slot = l.disk.slot_down_off + l.disk.bytes_down;
            for selected_idx in 0..self.route_workspace.selected.len() {
                let (exp_id, w) = self.route_workspace.selected[selected_idx];
                let key = (li as u32, exp_id as u32);
                let slot_ptr = if let Some(ptr) = self.expert_vram.lookup(key) {
                    ptr
                } else {
                    let ck = CacheKey { layer: li as u32, id: exp_id as u32 };
                    if let Some(cached) = self.expert_ram.get(ck) {
                        self.expert_vram.insert_bytes(key, cached, false, true)?
                    } else if self.expert_ram.can_insert(ck, total_slot) {
                        let mut host = vec![0u8; total_slot];
                        read_qwen4_expert(&self.readers, &l.disk, exp_id, &mut host)?;
                        let ptr = self.expert_vram.insert_bytes(key, &host, false, true)?;
                        self.expert_ram.insert(ck, host);
                        ptr
                    } else {
                        self.expert_vram.insert_with(key, total_slot, false, |dst| read_qwen4_expert(&self.readers, &l.disk, exp_id, dst))?
                    }
                };
                if exp_gu_dp4a && !q8_cur_valid {
                    self.kernels.quantize_q8_32(self.cur.ptr, ne)?;
                    q8_cur_valid = true;
                }
                if GpuKernels::is_dp4a_supported(l.disk.qt_gate, ne) {
                    self.kernels.gemv_prequant(l.disk.qt_gate, slot_ptr, self.cur.ptr, self.exp_g.ptr, l.disk.ff, ne)?;
                } else {
                    self.kernels.gemv(l.disk.qt_gate, slot_ptr, self.cur.ptr, self.exp_g.ptr, l.disk.ff, ne)?;
                }
                if GpuKernels::is_dp4a_supported(l.disk.qt_up, ne) {
                    self.kernels.gemv_prequant(l.disk.qt_up, slot_ptr + l.disk.slot_up_off as u64, self.cur.ptr, self.exp_u.ptr, l.disk.ff, ne)?;
                } else {
                    self.kernels.gemv(l.disk.qt_up, slot_ptr + l.disk.slot_up_off as u64, self.cur.ptr, self.exp_u.ptr, l.disk.ff, ne)?;
                }
                if exp_d_dp4a {
                    self.kernels.silu_mul_quant_q8_32_f32(self.exp_g.ptr, self.exp_u.ptr, l.disk.ff)?;
                    q8_cur_valid = false;
                    self.kernels.gemv_prequant(l.disk.qt_down, slot_ptr + l.disk.slot_down_off as u64, self.exp_g.ptr, self.exp_o.ptr, ne, l.disk.ff)?;
                } else {
                    self.kernels.silu_mul_f32(self.exp_g.ptr, self.exp_g.ptr, self.exp_u.ptr, l.disk.ff)?;
                    self.kernels.gemv(l.disk.qt_down, slot_ptr + l.disk.slot_down_off as u64, self.exp_g.ptr, self.exp_o.ptr, ne, l.disk.ff)?;
                }
                self.kernels.axpy_f32(self.moe_acc.ptr, self.moe_acc.ptr, self.exp_o.ptr, w, ne)?;
            }

            if let (Some(ref sg), Some(ref su), Some(ref sd)) = (&l.shexp_gate, &l.shexp_up, &l.shexp_down) {
                let sff = sg.rows;
                if shexp_gu_dp4a && !q8_cur_valid {
                    self.kernels.quantize_q8_32(self.cur.ptr, ne)?;
                }
                if GpuKernels::is_dp4a_supported(sg.qt, ne) {
                    self.kernels.gemv_prequant(sg.qt, sg.buf.ptr, self.cur.ptr, self.exp_g.ptr, sff, ne)?;
                } else {
                    self.kernels.gemv(sg.qt, sg.buf.ptr, self.cur.ptr, self.exp_g.ptr, sff, ne)?;
                }
                if GpuKernels::is_dp4a_supported(su.qt, ne) {
                    self.kernels.gemv_prequant(su.qt, su.buf.ptr, self.cur.ptr, self.exp_u.ptr, sff, ne)?;
                } else {
                    self.kernels.gemv(su.qt, su.buf.ptr, self.cur.ptr, self.exp_u.ptr, sff, ne)?;
                }
                if GpuKernels::is_dp4a_supported(sd.qt, sff) {
                    self.kernels.silu_mul_quant_q8_32_f32(self.exp_g.ptr, self.exp_u.ptr, sff)?;
                    self.kernels.gemv_prequant(sd.qt, sd.buf.ptr, self.exp_g.ptr, self.exp_o.ptr, ne, sff)?;
                } else {
                    self.kernels.silu_mul_f32(self.exp_g.ptr, self.exp_g.ptr, self.exp_u.ptr, sff)?;
                    self.kernels.gemv(sd.qt, sd.buf.ptr, self.exp_g.ptr, self.exp_o.ptr, ne, sff)?;
                }
                let sw = if let Some(ref sr) = l.shexp_router {
                    self.kernels.gemv(sr.qt, sr.buf.ptr, self.cur.ptr, self.shexp_gate_out.ptr, 1, sr.cols.min(ne))?;
                    let mut gval = [0.0f32; 1];
                    download_f32_into(self.ctx, self.shexp_gate_out.ptr, 1, &mut gval)?;
                    sigmoid(gval[0])
                } else {
                    1.0
                };
                self.kernels.axpy_f32(self.moe_acc.ptr, self.moe_acc.ptr, self.exp_o.ptr, sw, ne)?;
            }

            HcBlock::combine_gpu(self.kernels, self.streams_gpu.ptr, self.moe_acc.ptr, &self.hc_inject_cpu, hc, ne)?;
        }

        if compute_logits {
            self.resolve_output()?;
            self.hc_head.mix_gpu(
                self.ctx,
                self.kernels,
                self.streams_gpu.ptr,
                self.cur.ptr,
                self.hc_xn.ptr,
                self.hc_lo_inj.ptr,
                self.hc_inj_tmp.ptr,
                self.hc_gate.ptr,
                self.ones_lr.ptr,
                &mut self.hc_inject_cpu,
                hc,
                ne,
                self.cfg.eps,
            )?;
            if let Some(ref onorm) = self.output_norm {
                self.kernels.rmsnorm_f32(self.cur.ptr, self.cur.ptr, onorm.ptr, 1, ne, self.cfg.eps)?;
            }
            self.kernels.gemv(self.output.qt, self.output.buf.ptr, self.cur.ptr, self.logits.ptr, self.cfg.vocab, ne)?;
        }
        let _ = hc_dim;
        Ok(())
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

    pub fn vram_pool_stats(&self) -> VramPoolStats {
        self.expert_vram.stats()
    }

    pub fn ram_pool_stats(&self) -> CacheStats {
        self.expert_ram.stats()
    }

    pub fn nvme_bytes_read(&self) -> u64 {
        self.readers.iter().map(|r| r.stats().bytes_read).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmx_core::math::route_topk;
    use lmx_io::GgufValue;
    use std::collections::HashMap;

    #[test]
    fn token_history_is_fixed_capacity_and_retains_only_the_ngram_window() {
        let mut history = TokenHistory::new(3, 2);
        let ptr = history.tokens.as_ptr();
        assert_eq!(history.len(), 0);
        assert_eq!(history.back(0), None);
        for token in [10, 11, 12, 13, 14, 15] {
            history.push(token).unwrap();
            assert_eq!(history.tokens.as_ptr(), ptr);
            assert_eq!(history.tokens.capacity(), 3);
        }
        assert_eq!(history.len(), 3);
        assert_eq!(history.back(0), Some(15));
        assert_eq!(history.back(1), Some(14));
        assert_eq!(history.back(2), Some(13));
        assert_eq!(history.back(3), None);

        history.clear();
        assert_eq!(history.len(), 0);
        history.push(99).unwrap();
        assert_eq!(history.back(0), Some(99));
        assert_eq!(history.back(1), None);
        assert_eq!(history.tokens.as_ptr(), ptr);
        assert!(TokenHistory::new(0, 2).push(1).is_err());
    }

    #[test]
    fn reusable_router_matches_the_existing_topk_math() {
        let logits = [0.25, -1.0, 0.25, 3.5, 0.0, -2.0, 1.0];
        let mut ws = RouteWorkspace::new(logits.len(), logits.len());
        for k in 0..=logits.len() + 2 {
            route_softmax_topk_into(&logits, k, 1.75, &mut ws).unwrap();
            let expected = route_topk(&logits, None, true, k, false, true, 1.75);
            assert_eq!(ws.selected, expected, "k={k}");
        }
        let mut too_small = RouteWorkspace::new(2, 1);
        assert!(route_softmax_topk_into(&logits, 1, 1.0, &mut too_small).is_err());
    }

    #[test]
    fn parses_agnes_3_1_flash_gguf_metadata() {
        let mut kv = HashMap::new();
        kv.insert("general.architecture".into(), GgufValue::Str("qwen4exp".into()));
        kv.insert("qwen4exp.block_count".into(), GgufValue::U32(49));
        kv.insert("qwen4exp.nextn_predict_layers".into(), GgufValue::U32(1));
        kv.insert("qwen4exp.embedding_length".into(), GgufValue::U32(2048));
        kv.insert("qwen4exp.attention.head_count".into(), GgufValue::U32(16));
        kv.insert("qwen4exp.attention.head_count_kv".into(), GgufValue::U32(2));
        kv.insert("qwen4exp.attention.key_length".into(), GgufValue::U32(256));
        kv.insert("qwen4exp.rope.dimension_count".into(), GgufValue::U32(64));
        kv.insert("qwen4exp.rope.freq_base".into(), GgufValue::F32(10_000_000.0));
        kv.insert("qwen4exp.hyper_connection.count".into(), GgufValue::U32(4));
        kv.insert("qwen4exp.hyper_connection.low_rank".into(), GgufValue::U32(256));
        kv.insert("qwen4exp.expert_count".into(), GgufValue::U32(256));
        kv.insert("qwen4exp.expert_used_count".into(), GgufValue::U32(8));
        kv.insert("qwen4exp.expert_feed_forward_length".into(), GgufValue::U32(512));
        kv.insert("qwen4exp.expert_shared_feed_forward_length".into(), GgufValue::U32(512));
        kv.insert("qwen4exp.ssm.conv_kernel".into(), GgufValue::U32(4));
        kv.insert("qwen4exp.ssm.state_size".into(), GgufValue::U32(128));
        kv.insert("qwen4exp.ssm.group_count".into(), GgufValue::U32(16));
        kv.insert("qwen4exp.ssm.time_step_rank".into(), GgufValue::U32(32));
        kv.insert("qwen4exp.ssm.inner_size".into(), GgufValue::U32(4096));
        kv.insert("qwen4exp.attention.indexer.head_count".into(), GgufValue::U32(4));
        kv.insert("qwen4exp.attention.indexer.key_length".into(), GgufValue::U32(128));
        kv.insert("qwen4exp.attention.indexer.top_k".into(), GgufValue::U32(2048));
        let mut cr = vec![0i32; 49];
        for i in 0..48 {
            if (i + 1) % 4 == 0 {
                cr[i] = 4;
            }
        }
        cr[48] = 4;
        kv.insert("qwen4exp.attention.compress_ratios".into(), GgufValue::ArrayI32(cr));
        kv.insert("qwen4exp.ple.layers".into(), GgufValue::ArrayU32(vec![1]));
        kv.insert("qwen4exp.ple.ngram_size".into(), GgufValue::U32(3));
        kv.insert("qwen4exp.ple.heads_per_ngram".into(), GgufValue::U32(8));
        kv.insert("qwen4exp.embedding_length_per_layer_input".into(), GgufValue::U32(128));
        kv.insert("qwen4exp.ple.eos_token_id".into(), GgufValue::U32(248044));
        kv.insert("qwen4exp.vocab_size".into(), GgufValue::U32(248320));
        let g = GgufFile {
            version: 3,
            shard_paths: Vec::new(),
            kv,
            tensors: Vec::new(),
            tensor_map: HashMap::new(),
            total_tensor_bytes: 0,
        };
        let cfg = Qwen4Config::from_gguf(&g, 8192).unwrap();
        assert_eq!(cfg.total_blocks, 49);
        assert_eq!(cfg.nextn_layers, 1);
        assert_eq!(cfg.n_layer, 48);
        assert_eq!(cfg.ssm_k_heads, 16);
        assert_eq!(cfg.ssm_v_heads, 32);
        assert_eq!(cfg.ple_layer, Some(1));
        assert_eq!(cfg.ple_dim, 128);
        assert_eq!(cfg.ple_heads, 16);
        assert_eq!(cfg.ple_eos, 248044);
        assert_eq!(cfg.n_rot, 64);
        assert_eq!(cfg.rope_base, 10_000_000.0);
        assert_eq!(cfg.idx_n_heads, 4);
        assert_eq!(cfg.idx_head_dim, 128);
        assert_eq!(cfg.idx_top_k, 2048);
        assert_eq!(cfg.compress_ratios.len(), 48);
        assert_eq!(cfg.compress_ratios[3], 4);
        assert_eq!(cfg.compress_ratios[0], 0);
    }

    #[test]
    fn qsa_selector_picks_top_rectified_blocks_plus_tail() {
        // 3 complete blocks (tokens 0..6) + 1 tail token (6). Budget = 2 blocks (4 tokens).
        let q = [1.0f32, 0.0];
        let pooled = [
            -2.0f32, 0.0, // block 0: rectified score 0.0
            3.0, 0.0,     // block 1: score 3/sqrt(2)
            1.0, 0.0,     // block 2: score 1/sqrt(2)
        ];
        let pos = select_qsa_positions(&q, &pooled, 1, 2, 2, 4, 7);
        assert_eq!(pos, vec![2, 3, 4, 5, 6]);
    }

    #[test]
    fn agnes_3_1_synthetic_gguf_matches_cpu_reference() {
        use lmx_core::iq_tables::KVALUES_IQ4NL;
        use lmx_core::quant::f32_to_f16;
        use lmx_io::GgufFile;
        use std::io::Write;

        let Ok(ctx) = CudaContext::new(0) else { return };
        let kernels = GpuKernels::compile(&ctx).unwrap();

        let (ne, hc, lr, vocab) = (256usize, 2usize, 32usize, 16usize);
        let hc_dim = hc * ne;
        let (n_head, n_kv, hd, n_rot) = (4usize, 2usize, 64usize, 16usize);
        let rope_base = 10_000_000.0f32;
        let eps = 1e-6f32;
        let (n_exp, n_used, eff, sff) = (4usize, 2usize, 256usize, 256usize);
        let (conv_k, d_st, k_h, v_h) = (4usize, 32usize, 2usize, 4usize);
        let z_dim = v_h * d_st;
        let channels = k_h * d_st * 2 + z_dim;
        let (idx_nh, idx_hd, idx_r, idx_topk) = (2usize, 32usize, 2usize, 4usize);
        let (ple_ng, ple_hpn, ple_dim, ple_ck, ple_eos) = (3usize, 2usize, 32usize, 4usize, 2u32);
        let ple_h = (ple_ng - 1) * ple_hpn;
        let ple_in = ple_h * ple_dim;
        let ple_mult = [13u64, 17, 19];
        let ple_off = [0u64, 7, 14, 21];
        let ple_voc = [7u64, 7, 7, 7];
        let ple_rows = 28usize;

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            u * scale
        };
        let mut mk_f32 = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| next_f(s)).collect() };
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let to_bf16 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect() };

        // Minimal GGUF v3 writer supporting F32, BF16, and IQ4_NL.
        enum KvSpec<'a> {
            Str(&'a str),
            U32(u32),
            F32(f32),
            ArrBool(&'a [bool]),
            ArrU32(&'a [u32]),
            ArrU64(&'a [u64]),
        }
        let compress_ratios = [0u32, idx_r as u32, idx_r as u32];
        let mut kvs: Vec<(&str, KvSpec<'_>)> = vec![
            ("general.architecture", KvSpec::Str("qwen4exp")),
            ("general.name", KvSpec::Str("Agnes-3.1-Flash-Synthetic")),
            ("qwen4exp.block_count", KvSpec::U32(3)),
            ("qwen4exp.nextn_predict_layers", KvSpec::U32(1)),
            ("qwen4exp.embedding_length", KvSpec::U32(ne as u32)),
            ("qwen4exp.attention.head_count", KvSpec::U32(n_head as u32)),
            ("qwen4exp.attention.head_count_kv", KvSpec::U32(n_kv as u32)),
            ("qwen4exp.attention.key_length", KvSpec::U32(hd as u32)),
            ("qwen4exp.rope.dimension_count", KvSpec::U32(n_rot as u32)),
            ("qwen4exp.rope.freq_base", KvSpec::F32(rope_base)),
            ("qwen4exp.attention.layer_norm_rms_epsilon", KvSpec::F32(eps)),
            ("qwen4exp.hyper_connection.count", KvSpec::U32(hc as u32)),
            ("qwen4exp.hyper_connection.low_rank", KvSpec::U32(lr as u32)),
            ("qwen4exp.expert_count", KvSpec::U32(n_exp as u32)),
            ("qwen4exp.expert_used_count", KvSpec::U32(n_used as u32)),
            ("qwen4exp.expert_feed_forward_length", KvSpec::U32(eff as u32)),
            ("qwen4exp.expert_shared_feed_forward_length", KvSpec::U32(sff as u32)),
            ("qwen4exp.ssm.conv_kernel", KvSpec::U32(conv_k as u32)),
            ("qwen4exp.ssm.state_size", KvSpec::U32(d_st as u32)),
            ("qwen4exp.ssm.group_count", KvSpec::U32(k_h as u32)),
            ("qwen4exp.ssm.time_step_rank", KvSpec::U32(v_h as u32)),
            ("qwen4exp.ssm.inner_size", KvSpec::U32(z_dim as u32)),
            ("qwen4exp.attention.recurrent_layers", KvSpec::ArrBool(&[true, false, false])),
            ("qwen4exp.attention.indexer.head_count", KvSpec::U32(idx_nh as u32)),
            ("qwen4exp.attention.indexer.key_length", KvSpec::U32(idx_hd as u32)),
            ("qwen4exp.attention.indexer.top_k", KvSpec::U32(idx_topk as u32)),
            ("qwen4exp.attention.compress_ratios", KvSpec::ArrU32(&compress_ratios)),
            ("qwen4exp.ple.layers", KvSpec::ArrU32(&[0])),
            ("qwen4exp.ple.ngram_size", KvSpec::U32(ple_ng as u32)),
            ("qwen4exp.ple.heads_per_ngram", KvSpec::U32(ple_hpn as u32)),
            ("qwen4exp.ple.conv_kernel", KvSpec::U32(ple_ck as u32)),
            ("qwen4exp.ple.eos_token_id", KvSpec::U32(ple_eos)),
            ("qwen4exp.embedding_length_per_layer_input", KvSpec::U32(ple_dim as u32)),
            ("qwen4exp.ple.layer_multipliers", KvSpec::ArrU64(&ple_mult)),
            ("qwen4exp.ple.head_offsets", KvSpec::ArrU64(&ple_off)),
            ("qwen4exp.ple.head_vocab_sizes", KvSpec::ArrU64(&ple_voc)),
            ("qwen4exp.vocab_size", KvSpec::U32(vocab as u32)),
        ];

        struct TSpec { name: String, dims: Vec<u64>, ty: u32, data: Vec<u8> }
        let mut tensors = Vec::<TSpec>::new();
        let add_f32 = |tensors: &mut Vec<TSpec>, name: &str, dims: Vec<usize>, v: Vec<f32>| {
            tensors.push(TSpec { name: name.into(), dims: dims.into_iter().map(|d| d as u64).collect(), ty: 0, data: to_bytes(&v) });
            v
        };
        let add_bf16 = |tensors: &mut Vec<TSpec>, name: &str, dims: Vec<usize>, v: Vec<f32>| {
            let b = to_bf16(&v);
            // Round-trip through bf16 so CPU reference sees the exact stored weights.
            let q: Vec<f32> = v.iter().map(|x| f32::from_bits(x.to_bits() & 0xFFFF_0000)).collect();
            tensors.push(TSpec { name: name.into(), dims: dims.into_iter().map(|d| d as u64).collect(), ty: 30, data: b });
            q
        };

        let tok_embd = add_f32(&mut tensors, "token_embd.weight", vec![ne, vocab], mk_f32(ne * vocab, 0.2));
        let out_w = add_f32(&mut tensors, "output.weight", vec![ne, vocab], mk_f32(ne * vocab, 0.08));
        let ohc_n = add_f32(&mut tensors, "output_hc_norm.weight", vec![hc_dim], mk_f32(hc_dim, 0.3).into_iter().map(|v| 1.0 + v).collect());
        let ohc_d = add_f32(&mut tensors, "output_hc_down.weight", vec![hc_dim, lr], mk_f32(hc_dim * lr, 0.05));
        let ohc_u = add_bf16(&mut tensors, "output_hc_up.weight", vec![lr, hc_dim], mk_f32(lr * hc_dim, 0.05));

        // IQ4_NL PLE embedding table + scale = 0.5
        let mut ple_raw = Vec::with_capacity(ple_rows * 18);
        let mut ple_f32 = vec![0.0f32; ple_rows * ple_dim];
        let ple_scale = 0.5f32;
        for r in 0..ple_rows {
            let d_f16 = f32_to_f16(0.0625);
            let d = lmx_core::quant::f16_to_f32(d_f16);
            ple_raw.extend_from_slice(&d_f16.to_le_bytes());
            for j in 0..16 {
                let lo = (r * 3 + j) & 15;
                let hi = (r * 5 + j + 1) & 15;
                ple_raw.push((lo | (hi << 4)) as u8);
                ple_f32[r * ple_dim + j] = d * (KVALUES_IQ4NL[lo] as f32) * ple_scale;
                ple_f32[r * ple_dim + j + 16] = d * (KVALUES_IQ4NL[hi] as f32) * ple_scale;
            }
        }
        tensors.push(TSpec { name: "per_layer_token_embd.weight".into(), dims: vec![ple_dim as u64, ple_rows as u64], ty: 20, data: ple_raw });
        add_f32(&mut tensors, "per_layer_token_embd.scale", vec![1], vec![ple_scale]);

        // Layer 0 (DeltaNet + PLE + fused HC + fused qkvz + fused beta/alpha)
        let l0_hca_n = add_f32(&mut tensors, "blk.0.hc_attn_norm.weight", vec![hc_dim], mk_f32(hc_dim, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let l0_hca_di = add_f32(&mut tensors, "blk.0.hc_attn_down_inject.weight", vec![hc_dim, lr + hc], mk_f32(hc_dim * (lr + hc), 0.04));
        let l0_hca_u = add_f32(&mut tensors, "blk.0.hc_attn_up.weight", vec![lr, hc_dim], mk_f32(lr * hc_dim, 0.04));
        let l0_hcf_n = add_f32(&mut tensors, "blk.0.hc_ffn_norm.weight", vec![hc_dim], mk_f32(hc_dim, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let l0_hcf_di = add_f32(&mut tensors, "blk.0.hc_ffn_down_inject.weight", vec![hc_dim, lr + hc], mk_f32(hc_dim * (lr + hc), 0.04));
        let l0_hcf_u = add_f32(&mut tensors, "blk.0.hc_ffn_up.weight", vec![lr, hc_dim], mk_f32(lr * hc_dim, 0.04));
        let ple_k = add_f32(&mut tensors, "blk.0.ple_key.weight", vec![ple_in, hc_dim], mk_f32(ple_in * hc_dim, 0.05));
        let ple_v = add_f32(&mut tensors, "blk.0.ple_value.weight", vec![ple_in, ne], mk_f32(ple_in * ne, 0.05));
        let ple_nk = add_f32(&mut tensors, "blk.0.ple_norm_key.weight", vec![hc_dim], mk_f32(hc_dim, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let ple_nq = add_f32(&mut tensors, "blk.0.ple_norm_query.weight", vec![hc_dim], mk_f32(hc_dim, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let ple_nc = add_f32(&mut tensors, "blk.0.ple_norm_conv.weight", vec![hc_dim], mk_f32(hc_dim, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let ple_cw = add_f32(&mut tensors, "blk.0.ple_conv1d.weight", vec![ple_ck, hc_dim], mk_f32(ple_ck * hc_dim, 0.1));
        let l0_qkvz = add_f32(&mut tensors, "blk.0.attn_qkv_gate.weight", vec![ne, channels + z_dim], mk_f32(ne * (channels + z_dim), 0.05));
        let l0_ba = add_bf16(&mut tensors, "blk.0.ssm_beta_alpha.weight", vec![ne, v_h * 2], mk_f32(ne * v_h * 2, 0.08));
        let l0_cw = add_f32(&mut tensors, "blk.0.ssm_conv1d.weight", vec![conv_k, channels], mk_f32(conv_k * channels, 0.15));
        let l0_a = add_f32(&mut tensors, "blk.0.ssm_a", vec![v_h], mk_f32(v_h, 0.1).into_iter().map(|v| -(v.abs() + 0.05)).collect());
        let l0_dt = add_f32(&mut tensors, "blk.0.ssm_dt.bias", vec![v_h], mk_f32(v_h, 0.2));
        let l0_sn = add_f32(&mut tensors, "blk.0.ssm_norm.weight", vec![d_st], mk_f32(d_st, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let l0_so = add_f32(&mut tensors, "blk.0.ssm_out.weight", vec![z_dim, ne], mk_f32(z_dim * ne, 0.05));
        let l0_r = add_f32(&mut tensors, "blk.0.ffn_gate_inp.weight", vec![ne, n_exp], mk_f32(ne * n_exp, 0.1));
        let l0_eg = add_f32(&mut tensors, "blk.0.ffn_gate_exps.weight", vec![ne, eff, n_exp], mk_f32(ne * eff * n_exp, 0.03));
        let l0_eu = add_f32(&mut tensors, "blk.0.ffn_up_exps.weight", vec![ne, eff, n_exp], mk_f32(ne * eff * n_exp, 0.03));
        let l0_ed = add_f32(&mut tensors, "blk.0.ffn_down_exps.weight", vec![eff, ne, n_exp], mk_f32(eff * ne * n_exp, 0.03));
        let l0_sg = add_f32(&mut tensors, "blk.0.ffn_gate_shexp.weight", vec![ne, sff], mk_f32(ne * sff, 0.03));
        let l0_su = add_f32(&mut tensors, "blk.0.ffn_up_shexp.weight", vec![ne, sff], mk_f32(ne * sff, 0.03));
        let l0_sd = add_f32(&mut tensors, "blk.0.ffn_down_shexp.weight", vec![sff, ne], mk_f32(sff * ne, 0.03));
        let l0_sr = add_f32(&mut tensors, "blk.0.ffn_gate_inp_shexp.weight", vec![ne, 1], mk_f32(ne, 0.1));

        // Layer 1 (QSA + compressed-key indexer + fused HC)
        let l1_hca_n = add_f32(&mut tensors, "blk.1.hc_attn_norm.weight", vec![hc_dim], mk_f32(hc_dim, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let l1_hca_di = add_f32(&mut tensors, "blk.1.hc_attn_down_inject.weight", vec![hc_dim, lr + hc], mk_f32(hc_dim * (lr + hc), 0.04));
        let l1_hca_u = add_f32(&mut tensors, "blk.1.hc_attn_up.weight", vec![lr, hc_dim], mk_f32(lr * hc_dim, 0.04));
        let l1_hcf_n = add_f32(&mut tensors, "blk.1.hc_ffn_norm.weight", vec![hc_dim], mk_f32(hc_dim, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let l1_hcf_di = add_f32(&mut tensors, "blk.1.hc_ffn_down_inject.weight", vec![hc_dim, lr + hc], mk_f32(hc_dim * (lr + hc), 0.04));
        let l1_hcf_u = add_f32(&mut tensors, "blk.1.hc_ffn_up.weight", vec![lr, hc_dim], mk_f32(lr * hc_dim, 0.04));
        let q_dim = n_head * hd;
        let kv_dim = n_kv * hd;
        let l1_wq = add_f32(&mut tensors, "blk.1.attn_q.weight", vec![ne, q_dim * 2], mk_f32(ne * q_dim * 2, 0.05));
        let l1_wk = add_f32(&mut tensors, "blk.1.attn_k.weight", vec![ne, kv_dim], mk_f32(ne * kv_dim, 0.05));
        let l1_wv = add_f32(&mut tensors, "blk.1.attn_v.weight", vec![ne, kv_dim], mk_f32(ne * kv_dim, 0.05));
        let l1_wo = add_f32(&mut tensors, "blk.1.attn_output.weight", vec![q_dim, ne], mk_f32(q_dim * ne, 0.05));
        let l1_qn = add_f32(&mut tensors, "blk.1.attn_q_norm.weight", vec![hd], mk_f32(hd, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let l1_kn = add_f32(&mut tensors, "blk.1.attn_k_norm.weight", vec![hd], mk_f32(hd, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let l1_iq = add_bf16(&mut tensors, "blk.1.indexer.q_proj.weight", vec![ne, idx_nh * idx_hd], mk_f32(ne * idx_nh * idx_hd, 0.08));
        let l1_ik = add_bf16(&mut tensors, "blk.1.indexer.k_proj.weight", vec![ne, idx_hd], mk_f32(ne * idx_hd, 0.08));
        let l1_iqn = add_f32(&mut tensors, "blk.1.indexer.q_norm.weight", vec![idx_hd], mk_f32(idx_hd, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let l1_ikn = add_f32(&mut tensors, "blk.1.indexer.k_norm.weight", vec![idx_hd], mk_f32(idx_hd, 0.2).into_iter().map(|v| 1.0 + v).collect());
        let l1_r = add_f32(&mut tensors, "blk.1.ffn_gate_inp.weight", vec![ne, n_exp], mk_f32(ne * n_exp, 0.1));
        let l1_eg = add_f32(&mut tensors, "blk.1.ffn_gate_exps.weight", vec![ne, eff, n_exp], mk_f32(ne * eff * n_exp, 0.03));
        let l1_eu = add_f32(&mut tensors, "blk.1.ffn_up_exps.weight", vec![ne, eff, n_exp], mk_f32(ne * eff * n_exp, 0.03));
        let l1_ed = add_f32(&mut tensors, "blk.1.ffn_down_exps.weight", vec![eff, ne, n_exp], mk_f32(eff * ne * n_exp, 0.03));
        let l1_sg = add_f32(&mut tensors, "blk.1.ffn_gate_shexp.weight", vec![ne, sff], mk_f32(ne * sff, 0.03));
        let l1_su = add_f32(&mut tensors, "blk.1.ffn_up_shexp.weight", vec![ne, sff], mk_f32(ne * sff, 0.03));
        let l1_sd = add_f32(&mut tensors, "blk.1.ffn_down_shexp.weight", vec![sff, ne], mk_f32(sff * ne, 0.03));
        let l1_sr = add_f32(&mut tensors, "blk.1.ffn_gate_inp_shexp.weight", vec![ne, 1], mk_f32(ne, 0.1));

        // Poisoned MTP layer 2 (must be ignored completely by Qwen4Runner)
        add_f32(&mut tensors, "blk.2.nextn.enorm.weight", vec![ne], vec![f32::NAN; ne]);
        add_f32(&mut tensors, "blk.2.hc_attn_norm.weight", vec![hc_dim], vec![f32::NAN; hc_dim]);

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let mut hdr = Vec::<u8>::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs.drain(..) {
            write_str(&mut hdr, k);
            match v {
                KvSpec::Str(s) => { hdr.extend_from_slice(&8u32.to_le_bytes()); write_str(&mut hdr, s); }
                KvSpec::U32(u) => { hdr.extend_from_slice(&4u32.to_le_bytes()); hdr.extend_from_slice(&u.to_le_bytes()); }
                KvSpec::F32(f) => { hdr.extend_from_slice(&6u32.to_le_bytes()); hdr.extend_from_slice(&f.to_le_bytes()); }
                KvSpec::ArrBool(a) => {
                    hdr.extend_from_slice(&9u32.to_le_bytes()); hdr.extend_from_slice(&7u32.to_le_bytes());
                    hdr.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for &x in a { hdr.push(x as u8); }
                }
                KvSpec::ArrU32(a) => {
                    hdr.extend_from_slice(&9u32.to_le_bytes()); hdr.extend_from_slice(&4u32.to_le_bytes());
                    hdr.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for &x in a { hdr.extend_from_slice(&x.to_le_bytes()); }
                }
                KvSpec::ArrU64(a) => {
                    hdr.extend_from_slice(&9u32.to_le_bytes()); hdr.extend_from_slice(&10u32.to_le_bytes());
                    hdr.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for &x in a { hdr.extend_from_slice(&x.to_le_bytes()); }
                }
            }
        }
        let mut rel = 0u64;
        for t in &tensors {
            rel = rel.div_ceil(32) * 32;
            write_str(&mut hdr, &t.name);
            hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims { hdr.extend_from_slice(&d.to_le_bytes()); }
            hdr.extend_from_slice(&t.ty.to_le_bytes());
            hdr.extend_from_slice(&rel.to_le_bytes());
            rel += t.data.len() as u64;
        }
        while hdr.len() % 32 != 0 { hdr.push(0); }

        let path = std::env::temp_dir().join(format!("lmx-agnes-oracle-{}.gguf", std::process::id()));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&hdr).unwrap();
            let mut written = 0usize;
            for t in &tensors {
                while written % 32 != 0 { f.write_all(&[0]).unwrap(); written += 1; }
                f.write_all(&t.data).unwrap();
                written += t.data.len();
            }
        }

        let gguf = GgufFile::open(&path).unwrap();
        let reader = Arc::new(DirectFileReader::open(&path, false).unwrap());
        let mut runner = Qwen4Runner::load(&ctx, &kernels, &gguf, vec![reader], 32, KvQuant::F16, 4 << 30, 512 << 20).unwrap();

        let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows).map(|r| w[r * cols..(r + 1) * cols].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
        };
        let hc_mix_cpu = |streams: &[f32], norm: &[f32], di: &[f32], up: &[f32], with_inj: bool| -> (Vec<f32>, Vec<f32>) {
            let mut xn = vec![0.0f32; hc_dim];
            for c in 0..hc {
                rmsnorm(&streams[c * ne..(c + 1) * ne], &norm[c * ne..(c + 1) * ne], eps, &mut xn[c * ne..(c + 1) * ne]);
            }
            let d_rows = if with_inj { lr + hc } else { lr };
            let mut lo_inj = matvec(di, &xn, d_rows, hc_dim);
            for v in &mut lo_inj { *v /= hc as f32; }
            let inj = if with_inj { lo_inj[lr..].to_vec() } else { Vec::new() };
            let lo: Vec<f32> = lo_inj[..lr].iter().map(|&v| silu(v)).collect();
            let gate = matvec(up, &lo, hc_dim, lr);
            let mut mixed = vec![0.0f32; ne];
            for c in 0..hc {
                for d in 0..ne {
                    mixed[d] += xn[c * ne + d] * sigmoid(gate[c * ne + d]) / (hc as f32);
                }
            }
            (mixed, inj)
        };
        let hc_comb_cpu = |streams: &mut [f32], out: &[f32], inj: &[f32]| {
            for c in 0..hc {
                let w = 2.0 * sigmoid(inj[c]);
                for d in 0..ne { streams[c * ne + d] += out[d] * w; }
            }
        };
        let moe_cpu = |x: &[f32], r_w: &[f32], eg: &[f32], eu: &[f32], ed: &[f32], sg: &[f32], su: &[f32], sd: &[f32], sr: &[f32]| -> Vec<f32> {
            let rl = matvec(r_w, x, n_exp, ne);
            let mut rws = RouteWorkspace::new(n_exp, n_used);
            route_softmax_topk_into(&rl, n_used, 1.0, &mut rws).unwrap();
            let mut acc = vec![0.0f32; ne];
            for &(eid, w) in &rws.selected {
                let g = matvec(&eg[eid * eff * ne..], x, eff, ne);
                let u = matvec(&eu[eid * eff * ne..], x, eff, ne);
                let h: Vec<f32> = g.iter().zip(&u).map(|(a, b)| silu(*a) * *b).collect();
                let o = matvec(&ed[eid * ne * eff..], &h, ne, eff);
                for d in 0..ne { acc[d] += o[d] * w; }
            }
            let g = matvec(sg, x, sff, ne);
            let u = matvec(su, x, sff, ne);
            let h: Vec<f32> = g.iter().zip(&u).map(|(a, b)| silu(*a) * *b).collect();
            let o = matvec(sd, &h, ne, sff);
            let sw = sigmoid(sr.iter().zip(x).map(|(a, b)| a * b).sum());
            for d in 0..ne { acc[d] += o[d] * sw; }
            acc
        };

        // CPU recurrent & cache states
        let mut ple_toks = Vec::<u32>::new();
        let ple_hist_len = (ple_ck - 1) * ple_ng;
        let mut ple_hist = vec![0.0f32; ple_hist_len * hc_dim];
        let mut dn_conv = vec![0.0f32; channels * (conv_k - 1)];
        let mut dn_state = vec![0.0f32; v_h * d_st * d_st];
        let mut k_cache = Vec::<Vec<f32>>::new();
        let mut v_cache = Vec::<Vec<f32>>::new();
        let mut idx_tail = Vec::<Vec<f32>>::new();
        let mut idx_pooled = Vec::<f32>::new();

        // Sequence includes EOS=2 (PLE reset) and reaches pos=6 (3 complete blocks > budget 2 -> sparse QSA!).
        let tokens = [5u32, 2, 9, 11, 7, 3, 13];
        for (pos, &tok) in tokens.iter().enumerate() {
            let mut streams = vec![0.0f32; hc_dim];
            for c in 0..hc {
                streams[c * ne..(c + 1) * ne].copy_from_slice(&tok_embd[tok as usize * ne..(tok as usize + 1) * ne]);
            }
            // PLE
            ple_toks.push(tok);
            if ple_toks.len() > ple_ng { ple_toks.remove(0); }
            let mut ctx_t = [ple_eos as u64; 3];
            ctx_t[0] = tok as u64;
            let mut cut = false;
            for s in 1..ple_ng {
                if s >= ple_toks.len() { cut = true; } else {
                    let prev = ple_toks[ple_toks.len() - 1 - s];
                    if prev == ple_eos { cut = true; }
                    ctx_t[s] = if cut { ple_eos as u64 } else { prev as u64 };
                }
            }
            let mut emb = vec![0.0f32; ple_in];
            let mut h_i = 0;
            for n in 2..=ple_ng {
                let mut mixed = 0u64;
                for j in 0..n { mixed ^= ctx_t[j].wrapping_mul(ple_mult[j]); }
                for _ in 0..ple_hpn {
                    let row = (mixed % ple_voc[h_i] + ple_off[h_i]) as usize;
                    emb[h_i * ple_dim..(h_i + 1) * ple_dim].copy_from_slice(&ple_f32[row * ple_dim..(row + 1) * ple_dim]);
                    h_i += 1;
                }
            }
            let pk_raw = matvec(&ple_k, &emb, hc_dim, ple_in);
            let pv_raw = matvec(&ple_v, &emb, ne, ple_in);
            let mut gated = vec![0.0f32; hc_dim];
            let mut normed = vec![0.0f32; hc_dim];
            for c in 0..hc {
                let (mut kn, mut qn) = (vec![0.0f32; ne], vec![0.0f32; ne]);
                rmsnorm(&pk_raw[c * ne..(c + 1) * ne], &ple_nk[c * ne..(c + 1) * ne], eps, &mut kn);
                rmsnorm(&streams[c * ne..(c + 1) * ne], &ple_nq[c * ne..(c + 1) * ne], eps, &mut qn);
                let sd = kn.iter().zip(&qn).map(|(a, b)| a * b).sum::<f32>() / (ne as f32).sqrt();
                let g = sigmoid(sd.signum() * sd.abs().max(1e-6).sqrt());
                for d in 0..ne { gated[c * ne + d] = pv_raw[d] * g; }
                rmsnorm(&gated[c * ne..(c + 1) * ne], &ple_nc[c * ne..(c + 1) * ne], eps, &mut normed[c * ne..(c + 1) * ne]);
            }
            for ch in 0..hc_dim {
                let mut sum = 0.0f32;
                for kk in 0..ple_ck {
                    let back = (ple_ck - 1 - kk) * ple_ng;
                    let xv = if back == 0 { normed[ch] } else { ple_hist[(ple_hist_len - back) * hc_dim + ch] };
                    sum += xv * ple_cw[ch * ple_ck + kk];
                }
                streams[ch] += gated[ch] + silu(sum);
            }
            ple_hist.copy_within(hc_dim.., 0);
            ple_hist[(ple_hist_len - 1) * hc_dim..].copy_from_slice(&normed);

            // Layer 0 DeltaNet (tiled k_head = v_head % k_h)
            let (m0, i0) = hc_mix_cpu(&streams, &l0_hca_n, &l0_hca_di, &l0_hca_u, true);
            let qkvz = matvec(&l0_qkvz, &m0, channels + z_dim, ne);
            let (qkv_in, z_in) = (&qkvz[..channels], &qkvz[channels..]);
            let mut qkv_c = vec![0.0f32; channels];
            for ch in 0..channels {
                let mut s = 0.0f32;
                for kk in 0..conv_k - 1 { s += dn_conv[ch * (conv_k - 1) + kk] * l0_cw[ch * conv_k + kk]; }
                s += qkv_in[ch] * l0_cw[ch * conv_k + conv_k - 1];
                qkv_c[ch] = silu(s);
                for kk in 0..conv_k - 2 { dn_conv[ch * (conv_k - 1) + kk] = dn_conv[ch * (conv_k - 1) + kk + 1]; }
                dn_conv[ch * (conv_k - 1) + conv_k - 2] = qkv_in[ch];
            }
            let kd = k_h * d_st;
            let mut q_c = qkv_c[..kd].to_vec();
            let mut k_c = qkv_c[kd..2 * kd].to_vec();
            let v_c = &qkv_c[2 * kd..];
            for h in 0..k_h {
                lmx_core::math::l2_norm_inplace(&mut q_c[h * d_st..(h + 1) * d_st], eps);
                lmx_core::math::l2_norm_inplace(&mut k_c[h * d_st..(h + 1) * d_st], eps);
            }
            let ba = matvec(&l0_ba, &m0, v_h * 2, ne);
            let mut gdn_out = vec![0.0f32; z_dim];
            for vh in 0..v_h {
                let kh = vh % k_h;
                let beta = sigmoid(ba[vh]);
                let dec = (softplus(ba[v_h + vh] + l0_dt[vh]) * l0_a[vh]).exp();
                for r in 0..d_st {
                    let base = (vh * d_st + r) * d_st;
                    let mut kv_mem = 0.0f32;
                    for j in 0..d_st {
                        dn_state[base + j] *= dec;
                        kv_mem += dn_state[base + j] * k_c[kh * d_st + j];
                    }
                    let delta = beta * (v_c[vh * d_st + r] - kv_mem);
                    let mut o = 0.0f32;
                    for j in 0..d_st {
                        dn_state[base + j] += delta * k_c[kh * d_st + j];
                        o += dn_state[base + j] * q_c[kh * d_st + j];
                    }
                    gdn_out[vh * d_st + r] = o / (d_st as f32).sqrt();
                }
                let mut tmp = vec![0.0f32; d_st];
                rmsnorm(&gdn_out[vh * d_st..(vh + 1) * d_st], &l0_sn, eps, &mut tmp);
                for r in 0..d_st { gdn_out[vh * d_st + r] = tmp[r] * sigmoid(z_in[vh * d_st + r]); }
            }
            let dn_proj = matvec(&l0_so, &gdn_out, ne, z_dim);
            hc_comb_cpu(&mut streams, &dn_proj, &i0);
            let (m0f, i0f) = hc_mix_cpu(&streams, &l0_hcf_n, &l0_hcf_di, &l0_hcf_u, true);
            let f0 = moe_cpu(&m0f, &l0_r, &l0_eg, &l0_eu, &l0_ed, &l0_sg, &l0_su, &l0_sd, &l0_sr);
            hc_comb_cpu(&mut streams, &f0, &i0f);

            // Layer 1 QSA + Indexer
            let (m1, i1) = hc_mix_cpu(&streams, &l1_hca_n, &l1_hca_di, &l1_hca_u, true);
            let qf = matvec(&l1_wq, &m1, q_dim * 2, ne);
            let mut q = vec![0.0f32; q_dim];
            let mut gq = vec![0.0f32; q_dim];
            for h in 0..n_head {
                let mut qh = vec![0.0f32; hd];
                rmsnorm(&qf[h * hd * 2..h * hd * 2 + hd], &l1_qn, eps, &mut qh);
                apply_rope_head(&mut qh, pos, n_rot, rope_base, true);
                q[h * hd..(h + 1) * hd].copy_from_slice(&qh);
                gq[h * hd..(h + 1) * hd].copy_from_slice(&qf[h * hd * 2 + hd..(h + 1) * hd * 2]);
            }
            let k_raw = matvec(&l1_wk, &m1, kv_dim, ne);
            let mut k = vec![0.0f32; kv_dim];
            for h in 0..n_kv {
                let mut kh = vec![0.0f32; hd];
                rmsnorm(&k_raw[h * hd..(h + 1) * hd], &l1_kn, eps, &mut kh);
                apply_rope_head(&mut kh, pos, n_rot, rope_base, true);
                k[h * hd..(h + 1) * hd].copy_from_slice(&kh);
            }
            let v = matvec(&l1_wv, &m1, kv_dim, ne);
            k_cache.push(k);
            v_cache.push(v);
            idx_tail.push(matvec(&l1_ik, &m1, idx_hd, ne));
            if idx_tail.len() == idx_r {
                let mut mean = vec![0.0f32; idx_hd];
                for t in &idx_tail { for j in 0..idx_hd { mean[j] += t[j] / idx_r as f32; } }
                let mut nm = vec![0.0f32; idx_hd];
                rmsnorm(&mean, &l1_ikn, eps, &mut nm);
                apply_rope_head(&mut nm, pos + 1 - idx_r, n_rot, rope_base, true);
                idx_pooled.extend_from_slice(&nm);
                idx_tail.clear();
            }
            let sel: Vec<usize> = if idx_pooled.len() / idx_hd > idx_topk / idx_r {
                let iq_raw = matvec(&l1_iq, &m1, idx_nh * idx_hd, ne);
                let mut iq = vec![0.0f32; idx_nh * idx_hd];
                for h in 0..idx_nh {
                    rmsnorm(&iq_raw[h * idx_hd..(h + 1) * idx_hd], &l1_iqn, eps, &mut iq[h * idx_hd..(h + 1) * idx_hd]);
                    apply_rope_head(&mut iq[h * idx_hd..(h + 1) * idx_hd], pos, n_rot, rope_base, true);
                }
                select_qsa_positions(&iq, &idx_pooled, idx_nh, idx_hd, idx_r, idx_topk, pos + 1)
            } else {
                (0..=pos).collect()
            };
            let mut ao = vec![0.0f32; q_dim];
            for h in 0..n_head {
                let kvh = h / (n_head / n_kv);
                let mut sc: Vec<f32> = sel.iter().map(|&p| {
                    q[h * hd..(h + 1) * hd].iter().zip(&k_cache[p][kvh * hd..(kvh + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()
                }).collect();
                softmax_inplace(&mut sc);
                for (&p, &w) in sel.iter().zip(&sc) {
                    for d in 0..hd { ao[h * hd + d] += w * v_cache[p][kvh * hd + d]; }
                }
                for d in 0..hd { ao[h * hd + d] *= sigmoid(gq[h * hd + d]); }
            }
            let a_proj = matvec(&l1_wo, &ao, ne, q_dim);
            hc_comb_cpu(&mut streams, &a_proj, &i1);
            let (m1f, i1f) = hc_mix_cpu(&streams, &l1_hcf_n, &l1_hcf_di, &l1_hcf_u, true);
            let f1 = moe_cpu(&m1f, &l1_r, &l1_eg, &l1_eu, &l1_ed, &l1_sg, &l1_su, &l1_sd, &l1_sr);
            hc_comb_cpu(&mut streams, &f1, &i1f);

            let (head, _) = hc_mix_cpu(&streams, &ohc_n, &ohc_d, &ohc_u, false);
            let want = matvec(&out_w, &head, vocab, ne);

            runner.step(tok, pos, true).unwrap();
            let got = runner.download_logits().unwrap();
            let mut max_err = 0.0f32;
            for (a, b) in got.iter().zip(&want) {
                assert!(a.is_finite(), "non-finite logit at pos={pos}");
                max_err = max_err.max((a - b).abs());
            }
            assert!(max_err < 1e-3, "pos={pos} max_err={max_err} got={got:?} want={want:?}");
        }

        drop(runner);
        let _ = std::fs::remove_file(&path);
    }
}
