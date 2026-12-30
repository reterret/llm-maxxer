//! Native Qwen4 35B A3B (Official & Uncensored) runner (`qwen4exp`) in pure Rust + Blackwell PTX JIT.
//! Supports:
//! - Low-rank Hyper-Connections (`hc_mult`, `hc_low_rank`, `2 * sigmoid(inject / hc)` post combine)
//! - Hybrid Gated DeltaNet linear layers (causal conv1d + SiLU, L2 norm Q/K, SIGMOID gated RMSNorm)
//! - Full QSA attention layers (fused Q+gate, Q/K RMSNorm, IMRoPE sections, sigmoid output gate)
//! - Direct-NVMe Engram Per-Layer Embeddings (PLE) via exact XOR n-gram rolling hash (0-RAM cache pollution!)
//! - Sparse SwiGLU MoE (softmax + normalized top-k + sigmoid-gated shared expert) with 3-tier SSD streaming!

use crate::dense::{register_tensor_to_gpu, GpuWeight};
use crate::weight_stream::{available_vram, ram_headroom_bytes, HostWeight, PackKey, PlacementReport, WeightBuf, WeightStore, WeightStreamStats};
use lmx_core::math::{route_topk, sigmoid, silu, softplus};
use lmx_core::quant::dequantize_row;
use lmx_core::{KvQuant, QuantType};
use lmx_cuda::{CudaContext, GpuBuf, GpuKernels, VramExpertPool, VramPoolStats};
use lmx_io::{BoundedRamPool, CacheKey, CacheStats, DirectFileReader, GgufFile, TensorInfo};
use std::sync::Arc;

pub struct Qwen4Config {
    pub n_layer: usize,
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
        let n_layer = g.get_arch_usize("block_count").ok_or("missing block_count")?;
        let n_embd = g.get_arch_usize("embedding_length").ok_or("missing embedding_length")?;
        let n_head = g.get_arch_usize("attention.head_count").ok_or("missing head_count")?;
        let n_kv = g.get_arch_usize("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = g.get_arch_usize("attention.key_length").unwrap_or(n_embd / n_head);
        let n_rot = g.get_arch_usize("rope.dimension_count").unwrap_or(head_dim);
        let vocab = g
            .get_arch_usize("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").map(|t| t.dims[1]))
            .ok_or("missing vocab_size")?;
        let eps = g.get_arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let rope_base = g.get_arch_f32("rope.freq_base").unwrap_or(1_000_000.0);
        let hc_mult = g.get_arch_usize("hyper_connection.count").unwrap_or(4);
        let hc_low_rank = g.get_arch_usize("hyper_connection.low_rank").unwrap_or(64);
        let n_expert = g.get_arch_usize("expert_count").ok_or("missing expert_count")?;
        let n_used = g.get_arch_usize("expert_used_count").ok_or("missing expert_used_count")?;
        let shared_ff = g.get_arch_usize("expert_shared_feed_forward_length").unwrap_or(0);
        let expert_scale = g.get_arch_f32("expert_weights_scale").unwrap_or(1.0);
        let expert_ff = match g.get_arch_i32_vec("expert_feed_forward_length") {
            Some(v) if v.len() == n_layer => v.into_iter().map(|x| x.max(0) as usize).collect(),
            Some(v) if !v.is_empty() => vec![v[0].max(0) as usize; n_layer],
            _ => vec![0; n_layer],
        };
        let ssm_conv_k = g.get_arch_usize("ssm.conv_kernel").unwrap_or(4);
        let ssm_d_inner = g.get_arch_usize("ssm.inner_size").unwrap_or(n_embd);
        let ssm_d_state = g.get_arch_usize("ssm.state_size").unwrap_or(128);
        let ssm_k_heads = g.get_arch_usize("ssm.group_count").unwrap_or(16);
        let ssm_v_heads = g.get_arch_usize("ssm.time_step_rank").unwrap_or(ssm_k_heads);

        let full_interval = g.get_arch_usize("full_attention_interval").unwrap_or(4).max(1);
        let is_recr: Vec<bool> = match g.kv.get(&format!("{}.attention.recurrent_layers", g.arch())) {
            Some(lmx_io::GgufValue::ArrayBool(b)) if b.len() == n_layer => b.clone(),
            _ => (0..n_layer).map(|i| (i + 1) % full_interval != 0).collect(),
        };

        let ple_layers = g.get_arch_u64_vec("ple.layers").unwrap_or_default();
        let ple_layer = ple_layers.first().map(|&v| v as usize);
        let ple_ngram = g.get_arch_usize("ple.ngram_size").unwrap_or(3);
        let ple_heads_per = g.get_arch_usize("ple.heads_per_ngram").unwrap_or(4);
        let ple_heads = ple_ngram.saturating_sub(1) * ple_heads_per;
        let ple_dim = g.get_arch_usize("embedding_length_per_layer").unwrap_or(0);
        let ple_conv_k = g.get_arch_usize("ple.conv_kernel").unwrap_or(4);
        let ple_eos = g.get_arch_usize("ple.eos_token_id").unwrap_or(2) as u32;
        let ple_mult = g.get_arch_u64_vec("ple.layer_multipliers").unwrap_or_default();
        let ple_offsets = g.get_arch_u64_vec("ple.head_offsets").unwrap_or_default();
        let ple_vocabs = g.get_arch_u64_vec("ple.head_vocab_sizes").unwrap_or_default();

        Ok(Self {
            n_layer,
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

const HOST_SCRATCH_ELEMS: usize = 16 * 1024;

fn host_dot(store: &mut WeightStore<'_>, weight: &HostWeight, offset: usize, input: &[f32], scratch: &mut [f32]) -> Result<f32, String> {
    if scratch.is_empty() {
        return Err("host weight scratch is empty".into());
    }
    let mut dot = 0.0f32;
    let mut pos = 0usize;
    while pos < input.len() {
        let take = (input.len() - pos).min(scratch.len());
        let at = offset.checked_add(pos).ok_or_else(|| "host weight offset overflow".to_string())?;
        store.read_host(weight, at, &mut scratch[..take])?;
        for j in 0..take {
            dot += scratch[j] * input[pos + j];
        }
        pos += take;
    }
    Ok(dot)
}

fn host_value(store: &mut WeightStore<'_>, weight: &HostWeight, index: usize, scratch: &mut [f32]) -> Result<f32, String> {
    if scratch.is_empty() {
        return Err("host weight scratch is empty".into());
    }
    store.read_host(weight, index, &mut scratch[..1])?;
    Ok(scratch[0])
}

fn host_rmsnorm(store: &mut WeightStore<'_>, weight: &HostWeight, offset: usize, x: &[f32], eps: f32, out: &mut [f32], scratch: &mut [f32]) -> Result<(), String> {
    if x.is_empty() || x.len() != out.len() || scratch.is_empty() {
        return Err("invalid host RMSNorm scratch or output length".into());
    }
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let scale = 1.0 / (sum_sq / (x.len() as f32) + eps).sqrt();
    let mut pos = 0usize;
    while pos < x.len() {
        let take = (x.len() - pos).min(scratch.len());
        let at = offset.checked_add(pos).ok_or_else(|| "host weight offset overflow".to_string())?;
        store.read_host(weight, at, &mut scratch[..take])?;
        for j in 0..take {
            out[pos + j] = x[pos + j] * scale * scratch[j];
        }
        pos += take;
    }
    Ok(())
}

fn optional_host(store: &mut WeightStore<'_>, pack: PackKey, info: Option<&TensorInfo>) -> Result<Option<HostWeight>, String> {
    match info {
        Some(t) => store.register_host_f32(pack, t).map(Some),
        None => Ok(None),
    }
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

struct HcBlock {
    norm: HostWeight,           // [hc * n_embd]
    down: HostWeight,           // [hc_lr, hc * n_embd]
    up: HostWeight,             // [hc * n_embd, hc_lr]
    inject: Option<HostWeight>, // [hc, hc * n_embd]
}

impl HcBlock {
    fn load(store: &mut WeightStore<'_>, pack: PackKey, g: &GgufFile, prefix: &str, with_inject: bool) -> Result<Self, String> {
        let norm = store.register_host_f32(pack, g.require_tensor(&format!("{prefix}_norm.weight"))?)?;
        let down = store.register_host_f32(pack, g.require_tensor(&format!("{prefix}_down.weight"))?)?;
        let up = store.register_host_f32(pack, g.require_tensor(&format!("{prefix}_up.weight"))?)?;
        let inject = if with_inject { Some(store.register_host_f32(pack, g.require_tensor(&format!("{prefix}_inject.weight"))?)?) } else { None };
        Ok(Self { norm, down, up, inject })
    }

    fn mix(&self, store: &mut WeightStore<'_>, scratch: &mut [f32], x: &[f32], hc: usize, n_embd: usize, eps: f32) -> Result<(Vec<f32>, Vec<f32>), String> {
        let hc_dim = hc.checked_mul(n_embd).ok_or_else(|| "HC dimension overflow".to_string())?;
        if x.len() < hc_dim || self.norm.elems() < hc_dim || hc_dim == 0 {
            return Err("invalid HC input or norm size".into());
        }
        let mut xn = vec![0.0f32; hc_dim];
        for c in 0..hc {
            let s = c * n_embd;
            host_rmsnorm(store, &self.norm, s, &x[s..s + n_embd], eps, &mut xn[s..s + n_embd], scratch)?;
        }
        if self.down.elems() % hc_dim != 0 {
            return Err("HC down projection has an invalid row layout".into());
        }
        let lr = self.down.elems() / hc_dim;
        if self.up.elems() != hc_dim.saturating_mul(lr) {
            return Err("HC up projection has an invalid row layout".into());
        }
        let mut lo = vec![0.0f32; lr];
        let inv_hc = 1.0 / (hc as f32);
        for i in 0..lr {
            let dot = host_dot(store, &self.down, i * hc_dim, &xn, scratch)?;
            lo[i] = silu(dot * inv_hc);
        }
        let mut mixed = vec![0.0f32; n_embd];
        for j in 0..hc_dim {
            let dot = host_dot(store, &self.up, j * lr, &lo, scratch)?;
            mixed[j % n_embd] += xn[j] * sigmoid(dot) * inv_hc;
        }
        let inject_out = if let Some(ref inject) = self.inject {
            if inject.elems() != hc.saturating_mul(hc_dim) {
                return Err("HC inject projection has an invalid row layout".into());
            }
            let mut inj = vec![0.0f32; hc];
            for c in 0..hc {
                inj[c] = host_dot(store, inject, c * hc_dim, &xn, scratch)?;
            }
            inj
        } else {
            Vec::new()
        };
        Ok((mixed, inject_out))
    }

    fn combine(residual: &mut [f32], block_out: &[f32], inject: &[f32], hc: usize, n_embd: usize) {
        let inv_hc = 1.0 / (hc as f32);
        for c in 0..hc {
            let w = 2.0 * sigmoid(inject[c] * inv_hc);
            let s = c * n_embd;
            for d in 0..n_embd {
                residual[s + d] += block_out[d] * w;
            }
        }
    }
}

enum Qwen4Mixer<'a> {
    DeltaNet { wqkv: GpuWeight<'a>, wgate: GpuWeight<'a>, ssm_out: GpuWeight<'a>, conv_w: WeightBuf<'a>, alpha_cpu: HostWeight, beta_cpu: HostWeight, ssm_a_cpu: HostWeight, dt_bias_cpu: HostWeight, ssm_norm: WeightBuf<'a>, conv_state: GpuBuf<'a>, ssm_state: GpuBuf<'a>, channels: usize },
    Qsa { wq_gate: GpuWeight<'a>, wk: GpuWeight<'a>, wv: GpuWeight<'a>, wo: GpuWeight<'a>, q_norm: WeightBuf<'a>, k_norm: WeightBuf<'a>, k_cache: GpuBuf<'a>, v_cache: GpuBuf<'a> },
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

struct Qwen4Layer<'a> {
    hc_attn: HcBlock,
    hc_ffn: HcBlock,
    mixer: Qwen4Mixer<'a>,
    router_gpu: GpuWeight<'a>,
    shexp_gate: Option<GpuWeight<'a>>,
    shexp_up: Option<GpuWeight<'a>>,
    shexp_down: Option<GpuWeight<'a>>,
    shexp_router_cpu: Option<HostWeight>,
    disk: Qwen4ExpertDisk,
}

pub struct Qwen4Runner<'a> {
    pub cfg: Qwen4Config,
    ctx: &'a CudaContext,
    kernels: &'a GpuKernels<'a>,
    readers: Vec<Arc<DirectFileReader>>,
    emb_info: TensorInfo,
    ple_info: Option<TensorInfo>,
    ple_key: Option<HostWeight>,
    ple_val: Option<HostWeight>,
    ple_norm_k: Option<HostWeight>,
    ple_norm_q: Option<HostWeight>,
    ple_norm_c: Option<HostWeight>,
    ple_conv1d: Option<HostWeight>,
    ple_hist: Vec<f32>,
    token_history: Vec<u32>,
    hc_head: HcBlock,
    output_norm: Option<WeightBuf<'a>>,
    output: GpuWeight<'a>,
    layers: Vec<Qwen4Layer<'a>>,
    expert_vram: VramExpertPool<'a>,
    expert_ram: BoundedRamPool,
    // Scratch
    cur: GpuBuf<'a>,
    router_x: GpuBuf<'a>,
    qkv_raw: GpuBuf<'a>,
    qkv_conv: GpuBuf<'a>,
    z_buf: GpuBuf<'a>,
    gdn_out: GpuBuf<'a>,
    gdn_g: GpuBuf<'a>,
    gdn_beta: GpuBuf<'a>,
    q_full: GpuBuf<'a>,
    q_only: GpuBuf<'a>,
    q_gate: GpuBuf<'a>,
    k_buf: GpuBuf<'a>,
    v_buf: GpuBuf<'a>,
    attn_out: GpuBuf<'a>,
    proj: GpuBuf<'a>,
    exp_g: GpuBuf<'a>,
    exp_u: GpuBuf<'a>,
    exp_o: GpuBuf<'a>,
    moe_acc: GpuBuf<'a>,
    logits: GpuBuf<'a>,
    router_logits_gpu: GpuBuf<'a>,
    argmax_out: GpuBuf<'a>,
    streams_cpu: Vec<f32>,
    tmp_embd: Vec<f32>,
    emb_raw: Vec<u8>,
    tmp_r_logits: Vec<f32>,
    tmp_g_vec: Vec<f32>,
    tmp_b_vec: Vec<f32>,
    tmp_q_split: Vec<f32>,
    tmp_g_split: Vec<f32>,
    host_scratch: Vec<f32>,
    kv_quant: KvQuant,
    pub total_moe_experts: usize,
    pub vram_preload_experts: usize,
    weights: WeightStore<'a>,
}

fn read_qwen4_expert(readers: &[Arc<DirectFileReader>], d: &Qwen4ExpertDisk, e: usize, dst: &mut [u8]) -> Result<(), String> {
    let g_off = d.off_gate + (e as u64) * (d.bytes_gate as u64);
    readers[d.shard_gate].read_exact_at(g_off, &mut dst[..d.bytes_gate])?;
    let u_off = d.off_up + (e as u64) * (d.bytes_up as u64);
    readers[d.shard_up].read_exact_at(u_off, &mut dst[d.slot_up_off..d.slot_up_off + d.bytes_up])?;
    let dn_off = d.off_down + (e as u64) * (d.bytes_down as u64);
    readers[d.shard_down].read_exact_at(
        dn_off,
        &mut dst[d.slot_down_off..d.slot_down_off + d.bytes_down],
    )?;
    Ok(())
}

trait QwenPackWeight<'a> {
    fn bind_pack(&mut self, base: u64);
    fn bind_stable(&mut self, store: &WeightStore<'a>);
}

impl<'a> QwenPackWeight<'a> for WeightBuf<'a> {
    fn bind_pack(&mut self, base: u64) {
        self.bind(base);
    }

    fn bind_stable(&mut self, store: &WeightStore<'a>) {
        store.bind_resident(self);
    }
}

impl<'a> QwenPackWeight<'a> for GpuWeight<'a> {
    fn bind_pack(&mut self, base: u64) {
        self.buf.bind(base);
    }

    fn bind_stable(&mut self, store: &WeightStore<'a>) {
        store.bind_resident(&mut self.buf);
    }
}

fn bind_qwen_layer<'a>(l: &mut Qwen4Layer<'a>, store: Option<&WeightStore<'a>>, base: u64) {
    macro_rules! bind {
        ($w:expr) => {
            match store {
                Some(s) => $w.bind_stable(s),
                None => $w.bind_pack(base),
            }
        };
    }
    match &mut l.mixer {
        Qwen4Mixer::DeltaNet { wqkv, wgate, ssm_out, conv_w, ssm_norm, .. } => {
            bind!(wqkv);
            bind!(wgate);
            bind!(ssm_out);
            bind!(conv_w);
            bind!(ssm_norm);
        }
        Qwen4Mixer::Qsa { wq_gate, wk, wv, wo, q_norm, k_norm, .. } => {
            bind!(wq_gate);
            bind!(wk);
            bind!(wv);
            bind!(wo);
            bind!(q_norm);
            bind!(k_norm);
        }
    }
    bind!(l.router_gpu);
    if let Some(w) = &mut l.shexp_gate {
        bind!(w);
    }
    if let Some(w) = &mut l.shexp_up {
        bind!(w);
    }
    if let Some(w) = &mut l.shexp_down {
        bind!(w);
    }
}

impl<'a> Qwen4Runner<'a> {
    pub fn load(ctx: &'a CudaContext, kernels: &'a GpuKernels<'a>, gguf: &GgufFile, readers: Vec<Arc<DirectFileReader>>, max_ctx: usize, kv_quant: KvQuant, vram_budget_bytes: u64, ram_cap_bytes: u64) -> Result<Self, String> {
        let cfg = Qwen4Config::from_gguf(gguf, max_ctx)?;
        let kv_quant = kv_quant.effective_for(cfg.head_dim);
        let emb_info = gguf.require_tensor("token_embd.weight")?.clone();
        let emb_rb = emb_info.require_quant()?.row_bytes(cfg.n_embd);

        let mut weights = WeightStore::new(ctx, readers.clone())?;
        let output_pack = weights.create_pack("qwen4 output")?;
        let output_norm = optional_device_f32(&mut weights, output_pack, gguf.tensor("output_norm.weight"))?;
        let out_info = gguf.tensor("output.weight").unwrap_or(&emb_info);
        let output = register_tensor_to_gpu(&mut weights, output_pack, out_info)?;
        let host_output_pack = weights.create_host_pack("qwen4 host output and PLE")?;
        let hc_head = HcBlock::load(&mut weights, host_output_pack, gguf, "hc_head", false)?;

        let ple_info = gguf.tensor("per_layer_token_embd.weight").cloned();
        let (ple_key, ple_val, ple_norm_k, ple_norm_q, ple_norm_c, ple_conv1d) = if let Some(pl) = cfg.ple_layer {
            let p = |s: &str| format!("blk.{pl}.{s}");
            (optional_host(&mut weights, host_output_pack, gguf.tensor(&p("ple_key.weight")))?, optional_host(&mut weights, host_output_pack, gguf.tensor(&p("ple_value.weight")))?, optional_host(&mut weights, host_output_pack, gguf.tensor(&p("ple_norm_key.weight")))?, optional_host(&mut weights, host_output_pack, gguf.tensor(&p("ple_norm_query.weight")))?, optional_host(&mut weights, host_output_pack, gguf.tensor(&p("ple_norm_conv.weight")))?, optional_host(&mut weights, host_output_pack, gguf.tensor(&p("ple_conv1d.weight")))?)
        } else {
            (None, None, None, None, None, None)
        };

        let channels = cfg.ssm_k_heads * cfg.ssm_d_state * 2 + cfg.ssm_v_heads * cfg.ssm_d_state;
        let max_exp_ff = cfg.expert_ff.iter().copied().max().unwrap_or(1).max(cfg.shared_ff).max(1);

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut slot_bytes = 0usize;
        let mut total_moe_experts = 0usize;

        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let pack = weights.create_pack(format!("qwen4 layer {i}"))?;
            let host_pack = weights.create_host_pack(format!("qwen4 host layer {i}"))?;
            let hc_attn = HcBlock::load(&mut weights, host_pack, gguf, &p("hc_attn"), true)?;
            let hc_ffn = HcBlock::load(&mut weights, host_pack, gguf, &p("hc_ffn"), true)?;

            let mixer = if cfg.is_recr[i] {
                let conv_state = ctx.alloc(channels * (cfg.ssm_conv_k - 1) * 4)?;
                conv_state.zero()?;
                let ssm_state = ctx.alloc(cfg.ssm_v_heads * cfg.ssm_d_state * cfg.ssm_d_state * 4)?;
                ssm_state.zero()?;
                Qwen4Mixer::DeltaNet {
                    wqkv: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_qkv.weight"))?)?,
                    wgate: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_gate.weight"))?)?,
                    ssm_out: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ssm_out.weight"))?)?,
                    conv_w: weights.register_f32(pack, gguf.require_tensor(&p("ssm_conv1d.weight"))?)?,
                    alpha_cpu: weights.register_host_f32(host_pack, gguf.require_tensor(&p("ssm_alpha.weight"))?)?,
                    beta_cpu: weights.register_host_f32(host_pack, gguf.require_tensor(&p("ssm_beta.weight"))?)?,
                    ssm_a_cpu: weights.register_host_f32(host_pack, gguf.require_tensor(&p("ssm_a"))?)?,
                    dt_bias_cpu: weights.register_host_f32(host_pack, gguf.require_tensor(&p("ssm_dt.bias"))?)?,
                    ssm_norm: weights.register_f32(pack, gguf.require_tensor(&p("ssm_norm.weight"))?)?,
                    conv_state,
                    ssm_state,
                    channels,
                }
            } else {
                let kv_bytes = kv_quant.cache_bytes(cfg.max_ctx, cfg.n_kv, cfg.head_dim);
                Qwen4Mixer::Qsa {
                    wq_gate: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_q.weight"))?)?,
                    wk: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_k.weight"))?)?,
                    wv: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_v.weight"))?)?,
                    wo: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_output.weight"))?)?,
                    q_norm: weights.register_f32(pack, gguf.require_tensor(&p("attn_q_norm.weight"))?)?,
                    k_norm: weights.register_f32(pack, gguf.require_tensor(&p("attn_k_norm.weight"))?)?,
                    k_cache: ctx.alloc(kv_bytes)?,
                    v_cache: ctx.alloc(kv_bytes)?,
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
            let shexp_router_cpu = optional_host(&mut weights, host_pack, gguf.tensor(&p("ffn_gate_inp_shexp.weight")))?;

            layers.push(Qwen4Layer {
                hc_attn,
                hc_ffn,
                mixer,
                router_gpu: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_gate_inp.weight"))?)?,
                shexp_gate,
                shexp_up,
                shexp_down,
                shexp_router_cpu,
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
        let expert_demand = (total_moe_experts as u64).saturating_mul(slot_bytes.max(256) as u64);
        let trunk_streaming = weights.reserve_working_with_demand(vram_budget_bytes, expert_demand.saturating_add(reserve))?;
        let mut avail = available_vram(ctx, vram_budget_bytes).saturating_sub(reserve);
        if !trunk_streaming {
            avail = avail.saturating_sub(weights.device_bytes());
        }
        let vram_slots = if total_moe_experts == 0 { 0 } else { ((avail / (slot_bytes.max(256) as u64)) as usize).min(total_moe_experts) };
        if total_moe_experts > 0 && vram_slots == 0 {
            return Err(format!("no VRAM remains for one routed-expert slot ({} bytes) after reserving the trunk working set; increase the VRAM budget", slot_bytes.max(256)));
        }
        let mut expert_vram = VramExpertPool::new(ctx, vram_slots.max(1), slot_bytes.max(256))?;

        // Assigned after weight finalization so trunk pinned packs and expert RAM share the cap.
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

        let hist_len = cfg.ple_conv_k.saturating_sub(1) * cfg.ple_ngram;
        let hc_dim = cfg.hc_mult * cfg.n_embd;
        let q_dim = cfg.n_head * cfg.head_dim;

        let mut runner = Self {
            cur: ctx.alloc(cfg.n_embd * 4)?,
            router_x: ctx.alloc(cfg.n_embd * 4)?,
            qkv_raw: ctx.alloc(channels * 4)?,
            qkv_conv: ctx.alloc(channels * 4)?,
            z_buf: ctx.alloc(cfg.ssm_d_inner * 4)?,
            gdn_out: ctx.alloc(cfg.ssm_d_inner * 4)?,
            gdn_g: ctx.alloc(cfg.ssm_v_heads * 4)?,
            gdn_beta: ctx.alloc(cfg.ssm_v_heads * 4)?,
            q_full: ctx.alloc(q_dim * 2 * 4)?,
            q_only: ctx.alloc(q_dim * 4)?,
            q_gate: ctx.alloc(q_dim * 4)?,
            k_buf: ctx.alloc(cfg.n_kv * cfg.head_dim * 4)?,
            v_buf: ctx.alloc(cfg.n_kv * cfg.head_dim * 4)?,
            attn_out: ctx.alloc(q_dim * 4)?,
            proj: ctx.alloc(cfg.n_embd * 4)?,
            exp_g: ctx.alloc(max_exp_ff * 4)?,
            exp_u: ctx.alloc(max_exp_ff * 4)?,
            exp_o: ctx.alloc(cfg.n_embd * 4)?,
            moe_acc: ctx.alloc(cfg.n_embd * 4)?,
            logits: ctx.alloc(cfg.vocab * 4)?,
            router_logits_gpu: ctx.alloc(cfg.n_expert * 4)?,
            argmax_out: ctx.alloc(4)?,
            streams_cpu: vec![0.0f32; hc_dim],
            tmp_embd: vec![0.0f32; cfg.n_embd],
            emb_raw: vec![0u8; emb_rb],
            tmp_r_logits: vec![0.0f32; cfg.n_expert],
            tmp_g_vec: vec![0.0f32; cfg.ssm_v_heads],
            tmp_b_vec: vec![0.0f32; cfg.ssm_v_heads],
            tmp_q_split: vec![0.0f32; q_dim],
            tmp_g_split: vec![0.0f32; q_dim],
            host_scratch: vec![0.0f32; HOST_SCRATCH_ELEMS],
            kv_quant,
            ple_hist: vec![0.0f32; hist_len * hc_dim],
            token_history: Vec::new(),
            cfg,
            ctx,
            kernels,
            readers,
            emb_info,
            ple_info,
            ple_key,
            ple_val,
            ple_norm_k,
            ple_norm_q,
            ple_norm_c,
            ple_conv1d,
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
        for l in &mut runner.layers {
            bind_qwen_layer(l, Some(&runner.weights), 0);
        }
        let ram_cap = if vram_slots >= total_moe_experts { 0 } else { ram_cap_bytes.saturating_sub(lmx_core::try_current_rss_bytes()?).saturating_sub(ram_headroom_bytes(ram_cap_bytes)) };
        runner.expert_ram = BoundedRamPool::new(ram_cap);
        Ok(runner)
    }

    pub fn reset_state(&mut self) -> Result<(), String> {
        self.ple_hist.fill(0.0);
        self.token_history.clear();
        for l in &self.layers {
            if let Qwen4Mixer::DeltaNet {
                ref conv_state,
                ref ssm_state,
                ..
            } = l.mixer
            {
                conv_state.zero()?;
                ssm_state.zero()?;
            }
        }
        Ok(())
    }

    fn resolve_layer(&mut self, index: usize) -> Result<(), String> {
        let key = self.layers[index].router_gpu.buf.pack_key().ok_or_else(|| "Qwen4 trunk layer is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        bind_qwen_layer(&mut self.layers[index], None, base);
        Ok(())
    }

    fn resolve_output(&mut self) -> Result<(), String> {
        let key = self.output.buf.pack_key().ok_or_else(|| "Qwen4 output weight is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        if let Some(ref mut norm) = self.output_norm {
            norm.bind(base);
        }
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
        self.expert_vram.reset_stats();
        self.expert_ram.reset_stats();
    }

    /// Gather Direct-NVMe Engram PLE n-gram hash rows for the current token (0 bytes RAM cache pollution!).
    fn apply_ple(&mut self, token_id: u32) -> Result<(), String> {
        let (Some(pinfo), Some(pk), Some(pv), Some(nk), Some(nq), Some(nc), Some(cw)) = (self.ple_info.clone(), self.ple_key.clone(), self.ple_val.clone(), self.ple_norm_k.clone(), self.ple_norm_q.clone(), self.ple_norm_c.clone(), self.ple_conv1d.clone()) else {
            return Ok(());
        };
        self.token_history.push(token_id);

        let qt = pinfo.require_quant()?;
        let rb = qt.row_bytes(self.cfg.ple_dim);
        let mut raw_row = vec![0u8; rb];
        let mut ple_emb = vec![0.0f32; self.cfg.ple_heads * self.cfg.ple_dim];

        // Compute XOR rolling hash per n-gram order n = 2..=ple_ngram.
        // Prior EOS resets earlier context without cutting the current token itself.
        let mut ctx_toks = vec![self.cfg.ple_eos as u64; self.cfg.ple_ngram];
        let len = self.token_history.len();
        if len > 0 {
            ctx_toks[0] = self.token_history[len - 1] as u64;
            let mut cut = false;
            for s in 1..self.cfg.ple_ngram {
                if s >= len {
                    cut = true;
                } else {
                    let prev = self.token_history[len - 1 - s];
                    if prev == self.cfg.ple_eos {
                        cut = true;
                    }
                    ctx_toks[s] = if cut { self.cfg.ple_eos as u64 } else { prev as u64 };
                }
            }
        }
        let mut h_idx = 0usize;
        let heads_per = if self.cfg.ple_ngram > 1 {
            self.cfg.ple_heads / (self.cfg.ple_ngram - 1)
        } else {
            0
        };
        for n in 2..=self.cfg.ple_ngram {
            let mut mixed = 0u64;
            for j in 0..n {
                let m = self.cfg.ple_mult.get(j).copied().unwrap_or(1);
                mixed ^= ctx_toks[j].wrapping_mul(m);
            }
            for _ in 0..heads_per {
                if h_idx >= self.cfg.ple_heads {
                    break;
                }
                let vocab_h = self.cfg.ple_vocabs.get(h_idx).copied().unwrap_or(1).max(1);
                let off_h = self.cfg.ple_offsets.get(h_idx).copied().unwrap_or(0);
                let row = (mixed % vocab_h) + off_h;
                let file_off = pinfo.file_offset + row * (rb as u64);
                self.readers[pinfo.shard_idx].read_exact_at(file_off, &mut raw_row)?;
                let dst = &mut ple_emb[h_idx * self.cfg.ple_dim..(h_idx + 1) * self.cfg.ple_dim];
                dequantize_row(qt, &raw_row, dst);
                h_idx += 1;
            }
        }

        let hc = self.cfg.hc_mult;
        let ne = self.cfg.n_embd;
        let hc_dim = hc * ne;
        let ple_in = ple_emb.len();
        let key_elems = hc_dim.checked_mul(ple_in).ok_or_else(|| "PLE key size overflow".to_string())?;
        let val_elems = ne.checked_mul(ple_in).ok_or_else(|| "PLE value size overflow".to_string())?;
        let conv_elems = hc_dim.checked_mul(self.cfg.ple_conv_k).ok_or_else(|| "PLE convolution size overflow".to_string())?;
        if pk.elems() < key_elems || pv.elems() < val_elems || nk.elems() < hc_dim || nq.elems() < hc_dim || nc.elems() < hc_dim || cw.elems() < conv_elems {
            return Err("PLE host weight dimensions do not match the model configuration".into());
        }

        let mut key = vec![0.0f32; hc_dim];
        for i in 0..hc_dim {
            key[i] = host_dot(&mut self.weights, &pk, i * ple_in, &ple_emb, &mut self.host_scratch)?;
        }
        let mut val = vec![0.0f32; ne];
        for i in 0..ne {
            val[i] = host_dot(&mut self.weights, &pv, i * ple_in, &ple_emb, &mut self.host_scratch)?;
        }

        let mut kn = vec![0.0f32; hc_dim];
        let mut qn = vec![0.0f32; hc_dim];
        for c in 0..hc {
            let s = c * ne;
            host_rmsnorm(&mut self.weights, &nk, s, &key[s..s + ne], self.cfg.eps, &mut kn[s..s + ne], &mut self.host_scratch)?;
            host_rmsnorm(&mut self.weights, &nq, s, &self.streams_cpu[s..s + ne], self.cfg.eps, &mut qn[s..s + ne], &mut self.host_scratch)?;
        }

        let mut gated = vec![0.0f32; hc_dim];
        let inv_sq = 1.0 / (ne as f32).sqrt();
        for c in 0..hc {
            let s = c * ne;
            let dot: f32 = kn[s..s + ne].iter().zip(qn[s..s + ne].iter()).map(|(a, b)| a * b).sum();
            let sd = dot * inv_sq;
            let g = sigmoid(sd.signum() * sd.abs().max(1e-6).sqrt());
            for d in 0..ne {
                gated[s + d] = val[d] * g;
            }
        }

        let mut normed = vec![0.0f32; hc_dim];
        for c in 0..hc {
            let s = c * ne;
            host_rmsnorm(&mut self.weights, &nc, s, &gated[s..s + ne], self.cfg.eps, &mut normed[s..s + ne], &mut self.host_scratch)?;
        }

        // Depthwise dilated causal conv over `ple_hist`, reading one bounded coefficient row.
        let kern = self.cfg.ple_conv_k;
        let dil = self.cfg.ple_ngram;
        let hist = kern.saturating_sub(1) * dil;
        let mut conv_out = vec![0.0f32; hc_dim];
        for ch in 0..hc_dim {
            let mut sum = 0.0f32;
            let mut k = 0usize;
            while k < kern {
                let take = (kern - k).min(self.host_scratch.len());
                self.weights.read_host(&cw, ch * kern + k, &mut self.host_scratch[..take])?;
                for j in 0..take {
                    let kk = k + j;
                    let back = (kern - 1 - kk) * dil;
                    let xv = if back == 0 { normed[ch] } else { self.ple_hist[(hist - back) * hc_dim + ch] };
                    sum += xv * self.host_scratch[j];
                }
                k += take;
            }
            conv_out[ch] = silu(sum);
        }
        if hist > 0 {
            self.ple_hist.copy_within(hc_dim.., 0);
            self.ple_hist[(hist - 1) * hc_dim..].copy_from_slice(&normed);
        }
        for i in 0..hc_dim {
            self.streams_cpu[i] += gated[i] + conv_out[i];
        }
        Ok(())
    }

    pub fn step(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<(), String> {
        if pos >= self.cfg.max_ctx {
            return Err(format!("context limit {} reached", self.cfg.max_ctx));
        }

        // Stream token embedding straight from SSD & broadcast across `hc_mult` streams.
        let emb_qt = self.emb_info.require_quant()?;
        let rb = emb_qt.row_bytes(self.cfg.n_embd);
        self.readers[self.emb_info.shard_idx]
            .read_exact_at(self.emb_info.file_offset + (token_id as u64) * (rb as u64), &mut self.emb_raw)?;
        dequantize_row(emb_qt, &self.emb_raw, &mut self.tmp_embd);
        for c in 0..self.cfg.hc_mult {
            let s = c * self.cfg.n_embd;
            self.streams_cpu[s..s + self.cfg.n_embd].copy_from_slice(&self.tmp_embd);
        }

        let ne = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv * self.cfg.head_dim;
        let kq_scale = 1.0 / (self.cfg.head_dim as f32).sqrt();

        for li in 0..self.cfg.n_layer {
            if self.cfg.ple_layer == Some(li) {
                self.apply_ple(token_id)?;
            }

            self.resolve_layer(li)?;
            let l = &self.layers[li];
            let (mixed, inject_a) = l.hc_attn.mix(&mut self.weights, &mut self.host_scratch, &self.streams_cpu, hc, ne, self.cfg.eps)?;
            let m_bytes = unsafe { std::slice::from_raw_parts(mixed.as_ptr() as *const u8, ne * 4) };
            self.ctx.upload_sync(self.cur.ptr, m_bytes)?;

            match l.mixer {
                Qwen4Mixer::DeltaNet {
                    ref wqkv,
                    ref wgate,
                    ref ssm_out,
                    ref conv_w,
                    ref alpha_cpu,
                    ref beta_cpu,
                    ref ssm_a_cpu,
                    ref dt_bias_cpu,
                    ref ssm_norm,
                    ref conv_state,
                    ref ssm_state,
                    channels,
                } => {
                    let any_dn_dp4a = GpuKernels::is_dp4a_supported(wqkv.qt, ne)
                        || GpuKernels::is_dp4a_supported(wgate.qt, ne);
                    if any_dn_dp4a {
                        self.kernels.quantize_q8_32(self.cur.ptr, ne)?;
                    }
                    if GpuKernels::is_dp4a_supported(wqkv.qt, ne) {
                        self.kernels.gemv_prequant(wqkv.qt, wqkv.buf.ptr, self.cur.ptr, self.qkv_raw.ptr, channels, ne)?;
                    } else {
                        self.kernels.gemv(wqkv.qt, wqkv.buf.ptr, self.cur.ptr, self.qkv_raw.ptr, channels, ne)?;
                    }
                    if GpuKernels::is_dp4a_supported(wgate.qt, ne) {
                        self.kernels.gemv_prequant(wgate.qt, wgate.buf.ptr, self.cur.ptr, self.z_buf.ptr, self.cfg.ssm_d_inner, ne)?;
                    } else {
                        self.kernels.gemv(wgate.qt, wgate.buf.ptr, self.cur.ptr, self.z_buf.ptr, self.cfg.ssm_d_inner, ne)?;
                    }
                    self.kernels.conv1d_silu_step_f32(
                        self.qkv_conv.ptr,
                        conv_state.ptr,
                        self.qkv_raw.ptr,
                        conv_w.ptr,
                        channels,
                        self.cfg.ssm_conv_k,
                    )?;
                    let kd = self.cfg.ssm_k_heads * self.cfg.ssm_d_state;
                    let q_ptr = self.qkv_conv.ptr;
                    let k_ptr = q_ptr + (kd * 4) as u64;
                    let v_ptr = k_ptr + (kd * 4) as u64;
                    self.kernels.l2norm_heads_f32(q_ptr, self.cfg.ssm_d_state, self.cfg.ssm_k_heads, self.cfg.eps)?;
                    self.kernels.l2norm_heads_f32(k_ptr, self.cfg.ssm_d_state, self.cfg.ssm_k_heads, self.cfg.eps)?;

                    for hi in 0..self.cfg.ssm_v_heads {
                        let ad = host_dot(&mut self.weights, alpha_cpu, hi * ne, &mixed, &mut self.host_scratch)?;
                        let bd = host_dot(&mut self.weights, beta_cpu, hi * ne, &mixed, &mut self.host_scratch)?;
                        let dt = host_value(&mut self.weights, dt_bias_cpu, hi, &mut self.host_scratch)?;
                        let a = host_value(&mut self.weights, ssm_a_cpu, hi, &mut self.host_scratch)?;
                        self.tmp_g_vec[hi] = softplus(ad + dt) * a;
                        self.tmp_b_vec[hi] = sigmoid(bd);
                    }
                    let gb = unsafe { std::slice::from_raw_parts(self.tmp_g_vec.as_ptr() as *const u8, self.tmp_g_vec.len() * 4) };
                    let bb = unsafe { std::slice::from_raw_parts(self.tmp_b_vec.as_ptr() as *const u8, self.tmp_b_vec.len() * 4) };
                    self.ctx.upload_sync(self.gdn_g.ptr, gb)?;
                    self.ctx.upload_sync(self.gdn_beta.ptr, bb)?;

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
                        self.cfg.ssm_v_heads,
                    )?;
                    // gated_delta_net scales attn_out by 1/sqrt(d) before gated RMSNorm.
                    self.kernels.scale_f32(
                        self.gdn_out.ptr,
                        self.gdn_out.ptr,
                        1.0 / (self.cfg.ssm_d_state as f32).sqrt(),
                        self.cfg.ssm_d_inner,
                    )?;
                    // Qwen4 uses SIGMOID output gate after RMSNorm!
                    self.kernels.gdn_gated_rms_sigmoid_f32(
                        self.gdn_out.ptr,
                        self.gdn_out.ptr,
                        self.z_buf.ptr,
                        ssm_norm.ptr,
                        self.cfg.ssm_d_state,
                        self.cfg.ssm_v_heads,
                        self.cfg.eps,
                    )?;
                    self.kernels.gemv(ssm_out.qt, ssm_out.buf.ptr, self.gdn_out.ptr, self.proj.ptr, ne, self.cfg.ssm_d_inner)?;
                }
                Qwen4Mixer::Qsa {
                    ref wq_gate,
                    ref wk,
                    ref wv,
                    ref wo,
                    ref q_norm,
                    ref k_norm,
                    ref k_cache,
                    ref v_cache,
                } => {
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
                    // Split interleaved [q_head, gate_head] pairs per head (reusing preallocated buffers).
                    let qf = self.ctx.download_vec_f32(&self.q_full, q_dim * 2)?;
                    let hd = self.cfg.head_dim;
                    for hi in 0..self.cfg.n_head {
                        self.tmp_q_split[hi * hd..(hi + 1) * hd].copy_from_slice(&qf[hi * hd * 2..hi * hd * 2 + hd]);
                        self.tmp_g_split[hi * hd..(hi + 1) * hd].copy_from_slice(&qf[hi * hd * 2 + hd..(hi + 1) * hd * 2]);
                    }
                    let qb = unsafe { std::slice::from_raw_parts(self.tmp_q_split.as_ptr() as *const u8, q_dim * 4) };
                    let gb = unsafe { std::slice::from_raw_parts(self.tmp_g_split.as_ptr() as *const u8, q_dim * 4) };
                    self.ctx.upload_sync(self.q_only.ptr, qb)?;
                    self.ctx.upload_sync(self.q_gate.ptr, gb)?;
                    self.kernels.rmsnorm_f32(self.q_only.ptr, self.q_only.ptr, q_norm.ptr, self.cfg.n_head, hd, self.cfg.eps)?;
                    self.kernels.rmsnorm_f32(self.k_buf.ptr, self.k_buf.ptr, k_norm.ptr, self.cfg.n_kv, hd, self.cfg.eps)?;
                    self.kernels.rope_f32(self.q_only.ptr, hd, self.cfg.n_head, pos, self.cfg.n_rot, self.cfg.rope_base, true)?;
                    self.kernels.rope_f32(self.k_buf.ptr, hd, self.cfg.n_kv, pos, self.cfg.n_rot, self.cfg.rope_base, true)?;
                    self.kernels.kv_store_q(self.kv_quant, k_cache.ptr, v_cache.ptr, self.k_buf.ptr, self.v_buf.ptr, self.cfg.n_kv, hd, self.cfg.max_ctx, pos)?;
                    self.kernels.attn_decode_q(self.kv_quant, self.attn_out.ptr, self.q_only.ptr, k_cache.ptr, v_cache.ptr, self.cfg.n_head, self.cfg.n_kv, hd, pos + 1, kq_scale, 0)?;
                    self.kernels.sigmoid_mul_f32(self.attn_out.ptr, self.attn_out.ptr, self.q_gate.ptr, q_dim)?;
                    self.kernels.gemv(wo.qt, wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, ne, q_dim)?;
                }
            }

            let attn_cpu = self.ctx.download_vec_f32(&self.proj, ne)?;
            HcBlock::combine(&mut self.streams_cpu, &attn_cpu, &inject_a, hc, ne);

            // MoE FFN with HC mix/combine
            let (ffn_in, inject_f) = l.hc_ffn.mix(&mut self.weights, &mut self.host_scratch, &self.streams_cpu, hc, ne, self.cfg.eps)?;
            let fb = unsafe { std::slice::from_raw_parts(ffn_in.as_ptr() as *const u8, ne * 4) };
            self.ctx.upload_sync(self.cur.ptr, fb)?;

            // Project routes on the GPU; use a separate input because dp4a GEMV may quantize in place.
            self.kernels.copy_f32(self.router_x.ptr, self.cur.ptr, ne)?;
            self.kernels.gemv(
                l.router_gpu.qt,
                l.router_gpu.buf.ptr,
                self.router_x.ptr,
                self.router_logits_gpu.ptr,
                self.cfg.n_expert,
                ne,
            )?;
            let rl_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    self.tmp_r_logits.as_mut_ptr() as *mut u8,
                    self.cfg.n_expert * 4,
                )
            };
            self.ctx.download_sync(rl_bytes, self.router_logits_gpu.ptr)?;
            let selected = route_topk(&self.tmp_r_logits, None, true, self.cfg.n_used, false, true, self.cfg.expert_scale);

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
            for (exp_id, w) in selected {
                let key = (li as u32, exp_id as u32);
                let slot_ptr = if let Some(ptr) = self.expert_vram.lookup(key) {
                    ptr
                } else {
                    let ck = CacheKey { layer: li as u32, id: exp_id as u32 };
                    if let Some(cached) = self.expert_ram.get(ck) {
                        self.expert_vram.insert_bytes(key, cached, false, true)?
                    } else if self.expert_ram.stats().cap_bytes >= total_slot as u64 {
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
                let sw = if let Some(ref sr) = l.shexp_router_cpu {
                    let n = sr.elems().min(ffn_in.len());
                    let dot = host_dot(&mut self.weights, sr, 0, &ffn_in[..n], &mut self.host_scratch)?;
                    sigmoid(dot)
                } else {
                    1.0
                };
                self.kernels.axpy_f32(self.moe_acc.ptr, self.moe_acc.ptr, self.exp_o.ptr, sw, ne)?;
            }

            let ffn_cpu = self.ctx.download_vec_f32(&self.moe_acc, ne)?;
            HcBlock::combine(&mut self.streams_cpu, &ffn_cpu, &inject_f, hc, ne);
        }

        if compute_logits {
            let (head_x, _) = self.hc_head.mix(&mut self.weights, &mut self.host_scratch, &self.streams_cpu, hc, ne, self.cfg.eps)?;
            self.resolve_output()?;
            let hb = unsafe { std::slice::from_raw_parts(head_x.as_ptr() as *const u8, ne * 4) };
            self.ctx.upload_sync(self.cur.ptr, hb)?;
            if let Some(ref onorm) = self.output_norm {
                self.kernels.rmsnorm_f32(self.cur.ptr, self.cur.ptr, onorm.ptr, 1, ne, self.cfg.eps)?;
            }
            self.kernels.gemv(self.output.qt, self.output.buf.ptr, self.cur.ptr, self.logits.ptr, self.cfg.vocab, ne)?;
        }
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
