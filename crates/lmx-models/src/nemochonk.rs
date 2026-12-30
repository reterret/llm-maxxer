//! Native Mistral 5 Nano (`nemochonk`) runner in pure Rust + Blackwell PTX JIT.
//! Features:
//! - 3-stream Hyper-Connections (`hc_attn_*`, `hc_ffn_*`, `hc_moe_read`, `hc_head_read`)
//! - 33/40 layers Gated Delta Product (`r=3` Householder updates, causal conv1d k=4, SiLU gated norm)
//! - 7/40 layers MQA (no RoPE, `head_dim=256`, quantized KV cache f16/q8_0/q4_0)
//! - Latent-space MoE (`d=768`, 148 or 256 experts, top-10, RELU_SQR, sigmoid+score-bias, shared expert)
//! - 3-tier VRAM (`VramExpertPool`) + Bounded Host RAM (`BoundedRamPool`) + Unbuffered Direct-NVMe SSD streaming!

use crate::dense::{register_tensor_to_gpu, GpuWeight};
use crate::weight_stream::{try_available_vram, ram_headroom_bytes, HostWeight, PlacementReport, WeightBuf, WeightStore, WeightStreamStats, HOST_READ_ELEMS};
use lmx_core::math::route_topk;
use lmx_core::quant::dequantize_row;
use lmx_core::{KvQuant, QuantType};
use lmx_cuda::{CudaContext, GpuBuf, GpuKernels, VramExpertPool, VramPoolStats};
use lmx_io::{BoundedRamPool, CacheKey, CacheStats, DirectFileReader, GgufFile, TensorInfo};
use std::sync::Arc;

const HOUSEHOLDER_R: usize = 3;

pub struct NemoConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub n_stream: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub moe_latent: usize,
    pub expert_scale: f32,
    pub expert_norm: bool,
    pub bias_on_logit: bool,
    pub ssm_conv_k: usize,
    pub ssm_groups: usize,
    pub ssm_d_state: usize,
    pub ssm_d_inner: usize,
    pub ssm_v_head: usize,
    pub ssm_decay_min: f32,
    pub max_ctx: usize,
    pub kv_heads: Vec<usize>,
    pub dense_ff: Vec<usize>,
    pub expert_ff: Vec<usize>,
}

impl NemoConfig {
    pub fn from_gguf(g: &GgufFile, max_ctx: usize) -> Result<Self, String> {
        let n_layer = g.get_arch_usize("block_count").ok_or("missing block_count")?;
        let n_embd = g.get_arch_usize("embedding_length").ok_or("missing embedding_length")?;
        let n_head = g.get_arch_usize("attention.head_count").ok_or("missing head_count")?;
        let head_dim = g.get_arch_usize("attention.key_length").unwrap_or(256);
        let vocab = g
            .get_arch_usize("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").map(|t| t.dims[1]))
            .ok_or("missing vocab_size")?;
        let rms_eps = g
            .get_arch_f32("attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-5);
        let n_stream = g.get_arch_usize("hyper_connection.count").unwrap_or(3);
        let n_expert = g.get_arch_usize("expert_count").ok_or("missing expert_count")?;
        let n_used = g.get_arch_usize("expert_used_count").ok_or("missing expert_used_count")?;
        let moe_latent = g.get_arch_usize("moe_latent_size").unwrap_or(768);
        let expert_scale = g.get_arch_f32("expert_weights_scale").unwrap_or(1.0);
        let expert_norm = g.get_arch_bool("expert_weights_norm").unwrap_or(true);
        let bias_space = g.get_str("nemochonk.router_bias_space").unwrap_or("score");
        let bias_on_logit = bias_space == "logit";
        let ssm_conv_k = g.get_arch_usize("ssm.conv_kernel").unwrap_or(4);
        let ssm_groups = g.get_arch_usize("ssm.group_count").unwrap_or(24);
        let ssm_d_state = g.get_arch_usize("ssm.state_size").unwrap_or(128);
        let ssm_d_inner = g.get_arch_usize("ssm.inner_size").unwrap_or(64 * ssm_groups);
        let ssm_v_head = ssm_d_inner / ssm_groups;
        let ssm_decay_min = g.get_arch_f32("ssm.decay_min").unwrap_or(0.0);

        let kv_heads: Vec<usize> = g
            .get_arch_i32_vec("attention.head_count_kv")
            .ok_or("missing head_count_kv")?
            .into_iter()
            .map(|v| v.max(0) as usize)
            .collect();
        let dense_ff: Vec<usize> = g
            .get_arch_i32_vec("feed_forward_length")
            .unwrap_or_else(|| vec![0; n_layer])
            .into_iter()
            .map(|v| v.max(0) as usize)
            .collect();
        let expert_ff: Vec<usize> = g
            .get_arch_i32_vec("expert_feed_forward_length")
            .unwrap_or_else(|| vec![0; n_layer])
            .into_iter()
            .map(|v| v.max(0) as usize)
            .collect();

        Ok(Self {
            n_layer,
            n_embd,
            n_head,
            head_dim,
            vocab,
            rms_eps,
            n_stream,
            n_expert,
            n_used,
            moe_latent,
            expert_scale,
            expert_norm,
            bias_on_logit,
            ssm_conv_k,
            ssm_groups,
            ssm_d_state,
            ssm_d_inner,
            ssm_v_head,
            ssm_decay_min,
            max_ctx,
            kv_heads,
            dense_ff,
            expert_ff,
        })
    }
}

enum Mixer<'a> {
    Gdp { wq: GpuWeight<'a>, wk: GpuWeight<'a>, wv: GpuWeight<'a>, wo: GpuWeight<'a>, wg: GpuWeight<'a>, ssm_conv1d: WeightBuf<'a>, ssm_alpha: GpuWeight<'a>, ssm_beta: GpuWeight<'a>, ssm_a: WeightBuf<'a>, ssm_dt_b: WeightBuf<'a>, ssm_norm: WeightBuf<'a>, conv_state: GpuBuf<'a>, ssm_state: GpuBuf<'a>, channels: usize },
    Mqa { wq: GpuWeight<'a>, wk: GpuWeight<'a>, wv: GpuWeight<'a>, wo: GpuWeight<'a>, k_cache: GpuBuf<'a>, v_cache: GpuBuf<'a>, n_kv: usize },
}

struct MoeDiskInfo {
    up_shard: usize,
    up_base_off: u64,
    up_qt: QuantType,
    up_exp_bytes: usize,
    down_shard: usize,
    down_base_off: u64,
    down_qt: QuantType,
    down_exp_bytes: usize,
    down_slot_off: usize,
    exp_ff: usize,
}

enum Ffn<'a> {
    None,
    Dense {
        w_up: GpuWeight<'a>,
        w_down: GpuWeight<'a>,
        ff: usize,
    },
    Moe {
        hc_moe_read: WeightBuf<'a>,
        pre_exp_norm: WeightBuf<'a>,
        router_gpu: GpuWeight<'a>, // [n_expert, n_embd]
        exp_bias: HostWeight,
        latent_down: GpuWeight<'a>,
        latent_up: GpuWeight<'a>,
        routed_norm: WeightBuf<'a>,
        shexp_up: GpuWeight<'a>,
        shexp_down: GpuWeight<'a>,
        disk: MoeDiskInfo,
        resident: Option<(GpuBuf<'a>, GpuBuf<'a>)>,
    },
}

struct NemoLayer<'a> {
    attn_norm: WeightBuf<'a>,
    hc_attn_read: WeightBuf<'a>,
    hc_attn_write: WeightBuf<'a>,
    hc_attn_mix: WeightBuf<'a>,
    mixer: Mixer<'a>,
    ffn_norm: Option<WeightBuf<'a>>,
    hc_ffn_read: Option<WeightBuf<'a>>,
    hc_ffn_write: Option<WeightBuf<'a>>,
    hc_ffn_mix: Option<WeightBuf<'a>>,
    ffn: Ffn<'a>,
}

pub struct NemoRunner<'a> {
    pub cfg: NemoConfig,
    ctx: &'a CudaContext,
    kernels: &'a GpuKernels<'a>,
    readers: Vec<Arc<DirectFileReader>>,
    emb_info: TensorInfo,
    output_norm: WeightBuf<'a>,
    hc_head_read: WeightBuf<'a>,
    output: GpuWeight<'a>,
    layers: Vec<NemoLayer<'a>>,
    expert_vram: VramExpertPool<'a>,
    expert_ram: BoundedRamPool,
    // Scratch buffers
    streams: GpuBuf<'a>,
    cur: GpuBuf<'a>,
    shortcut: GpuBuf<'a>,
    normed: GpuBuf<'a>,
    qkv_raw: GpuBuf<'a>,
    qkv_conv: GpuBuf<'a>,
    gate_z: GpuBuf<'a>,
    gdn_out: GpuBuf<'a>,
    gdn_alpha_raw: GpuBuf<'a>,
    gdn_beta_raw: GpuBuf<'a>,
    gdn_g: GpuBuf<'a>,
    gdn_beta: GpuBuf<'a>,
    mqa_q: GpuBuf<'a>,
    mqa_k: GpuBuf<'a>,
    mqa_v: GpuBuf<'a>,
    mqa_out: GpuBuf<'a>,
    proj: GpuBuf<'a>,
    dense_hid: GpuBuf<'a>,
    shared_hid: GpuBuf<'a>,
    shared_out: GpuBuf<'a>,
    latent: GpuBuf<'a>,
    latent_acc: GpuBuf<'a>,
    exp_hid: GpuBuf<'a>,
    exp_out: GpuBuf<'a>,
    logits: GpuBuf<'a>,
    argmax_out: GpuBuf<'a>,
    // Host scratch
    router_logits_gpu: GpuBuf<'a>,
    router_logits: Vec<f32>,
    router_bias: Vec<f32>,
    emb_raw: Vec<u8>,
    emb_f32: Vec<f32>,
    zero_f32_heads: GpuBuf<'a>,
    kv_quant: KvQuant,
    pub total_moe_experts: usize,
    pub vram_preload_experts: usize,
    pub slot_bytes: usize,
    weights: WeightStore<'a>,
}

impl<'a> Drop for NemoRunner<'a> {
    fn drop(&mut self) {
        // Fields drop after this guard. Finish queued work before any fixed buffer, graph, pack,
        // or expert allocation can be released; WeightStore::drop alone would run too late.
        self.ctx.sync_before_drop();
    }
}

fn read_expert_blob(readers: &[Arc<DirectFileReader>], disk: &MoeDiskInfo, expert_id: usize, dst: &mut [u8]) -> Result<(), String> {
    let up_off = disk.up_base_off + ((expert_id as u64) * (disk.up_exp_bytes as u64));
    readers[disk.up_shard].read_exact_at(up_off, &mut dst[..disk.up_exp_bytes])?;
    let dn_off = disk.down_base_off + ((expert_id as u64) * (disk.down_exp_bytes as u64));
    readers[disk.down_shard].read_exact_at(
        dn_off,
        &mut dst[disk.down_slot_off..disk.down_slot_off + disk.down_exp_bytes],
    )?;
    Ok(())
}

trait PackWeight<'a> {
    fn bind_pack(&mut self, base: u64);
    fn bind_stable(&mut self, store: &WeightStore<'a>);
}

impl<'a> PackWeight<'a> for WeightBuf<'a> {
    fn bind_pack(&mut self, base: u64) {
        self.bind(base);
    }

    fn bind_stable(&mut self, store: &WeightStore<'a>) {
        store.bind_resident(self);
    }
}

impl<'a> PackWeight<'a> for GpuWeight<'a> {
    fn bind_pack(&mut self, base: u64) {
        self.buf.bind(base);
    }

    fn bind_stable(&mut self, store: &WeightStore<'a>) {
        store.bind_resident(&mut self.buf);
    }
}

fn bind_nemo_layer<'a>(l: &mut NemoLayer<'a>, store: Option<&WeightStore<'a>>, base: u64) {
    macro_rules! bind {
        ($w:expr) => {
            match store {
                Some(s) => $w.bind_stable(s),
                None => $w.bind_pack(base),
            }
        };
    }
    bind!(l.attn_norm);
    bind!(l.hc_attn_read);
    bind!(l.hc_attn_write);
    bind!(l.hc_attn_mix);
    match &mut l.mixer {
        Mixer::Gdp { wq, wk, wv, wo, wg, ssm_conv1d, ssm_alpha, ssm_beta, ssm_a, ssm_dt_b, ssm_norm, .. } => {
            bind!(wq);
            bind!(wk);
            bind!(wv);
            bind!(wo);
            bind!(wg);
            bind!(ssm_conv1d);
            bind!(ssm_alpha);
            bind!(ssm_beta);
            bind!(ssm_a);
            bind!(ssm_dt_b);
            bind!(ssm_norm);
        }
        Mixer::Mqa { wq, wk, wv, wo, .. } => {
            bind!(wq);
            bind!(wk);
            bind!(wv);
            bind!(wo);
        }
    }
    if let Some(w) = &mut l.ffn_norm {
        bind!(w);
    }
    if let Some(w) = &mut l.hc_ffn_read {
        bind!(w);
    }
    if let Some(w) = &mut l.hc_ffn_write {
        bind!(w);
    }
    if let Some(w) = &mut l.hc_ffn_mix {
        bind!(w);
    }
    match &mut l.ffn {
        Ffn::None => {}
        Ffn::Dense { w_up, w_down, .. } => {
            bind!(w_up);
            bind!(w_down);
        }
        Ffn::Moe { hc_moe_read, pre_exp_norm, router_gpu, latent_down, latent_up, routed_norm, shexp_up, shexp_down, .. } => {
            bind!(hc_moe_read);
            bind!(pre_exp_norm);
            bind!(router_gpu);
            bind!(latent_down);
            bind!(latent_up);
            bind!(routed_norm);
            bind!(shexp_up);
            bind!(shexp_down);
        }
    }
}

impl<'a> NemoRunner<'a> {
    pub fn load(ctx: &'a CudaContext, kernels: &'a GpuKernels<'a>, gguf: &GgufFile, readers: Vec<Arc<DirectFileReader>>, max_ctx: usize, kv_quant: KvQuant, vram_budget_bytes: u64, ram_cap_bytes: u64) -> Result<Self, String> {
        let cfg = NemoConfig::from_gguf(gguf, max_ctx)?;
        let kv_quant = kv_quant.effective_for(cfg.head_dim);
        let emb_info = gguf.require_tensor("token_embd.weight")?.clone();
        let emb_qt = emb_info.require_quant()?;
        let emb_rb = emb_qt.row_bytes(cfg.n_embd);

        let mut weights = WeightStore::new(ctx, readers.clone())?;
        let output_pack = weights.create_pack("nemo output")?;
        let output_norm = weights.register_f32(output_pack, gguf.require_tensor("output_norm.weight")?)?;
        let hc_head_read = weights.register_f32(output_pack, gguf.require_tensor("hc_head_read.weight")?)?;
        let output = register_tensor_to_gpu(&mut weights, output_pack, gguf.require_tensor("output.weight")?)?;

        let h = cfg.ssm_groups;
        let d = cfg.ssm_d_state;
        let v = cfg.ssm_v_head;
        let gdp_channels = h * (d + HOUSEHOLDER_R * (d + v));
        let max_dense_ff = cfg.dense_ff.iter().copied().max().unwrap_or(0).max(1);
        let max_exp_ff = cfg.expert_ff.iter().copied().max().unwrap_or(0).max(1);

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut slot_bytes = 0usize;
        let mut total_moe_experts = 0usize;

        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let pack = weights.create_pack(format!("nemo layer {i}"))?;
            let attn_norm = weights.register_f32(pack, gguf.require_tensor(&p("attn_norm.weight"))?)?;
            let hc_attn_read = weights.register_f32(pack, gguf.require_tensor(&p("hc_attn_read.weight"))?)?;
            let hc_attn_write = weights.register_f32(pack, gguf.require_tensor(&p("hc_attn_write.weight"))?)?;
            let hc_attn_mix = weights.register_f32(pack, gguf.require_tensor(&p("hc_attn_mix.weight"))?)?;

            let kv_h = cfg.kv_heads.get(i).copied().unwrap_or(0);
            let mixer = if kv_h == 0 {
                let conv_state = ctx.alloc(gdp_channels * (cfg.ssm_conv_k - 1) * 4)?;
                conv_state.zero()?;
                let ssm_state = ctx.alloc(h * v * d * 4)?;
                ssm_state.zero()?;
                Mixer::Gdp {
                    wq: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_q.weight"))?)?,
                    wk: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_k.weight"))?)?,
                    wv: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_v.weight"))?)?,
                    wo: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_output.weight"))?)?,
                    wg: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_gate.weight"))?)?,
                    ssm_conv1d: weights.register_f32(pack, gguf.require_tensor(&p("ssm_conv1d.weight"))?)?,
                    ssm_alpha: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ssm_alpha.weight"))?)?,
                    ssm_beta: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ssm_beta.weight"))?)?,
                    ssm_a: weights.register_f32(pack, gguf.require_tensor(&p("ssm_a.weight"))?)?,
                    ssm_dt_b: weights.register_f32(pack, gguf.require_tensor(&p("ssm_dt.bias"))?)?,
                    ssm_norm: weights.register_f32(pack, gguf.require_tensor(&p("ssm_norm.weight"))?)?,
                    conv_state,
                    ssm_state,
                    channels: gdp_channels,
                }
            } else {
                let kv_bytes = kv_quant.cache_bytes(cfg.max_ctx, kv_h, cfg.head_dim);
                Mixer::Mqa {
                    wq: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_q.weight"))?)?,
                    wk: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_k.weight"))?)?,
                    wv: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_v.weight"))?)?,
                    wo: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_output.weight"))?)?,
                    k_cache: ctx.alloc(kv_bytes)?,
                    v_cache: ctx.alloc(kv_bytes)?,
                    n_kv: kv_h,
                }
            };

            let df = cfg.dense_ff.get(i).copied().unwrap_or(0);
            let ef = cfg.expert_ff.get(i).copied().unwrap_or(0);

            let (ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix, ffn) = if df == 0 && ef == 0 {
                (None, None, None, None, Ffn::None)
            } else if ef == 0 {
                (
                    Some(weights.register_f32(pack, gguf.require_tensor(&p("ffn_norm.weight"))?)?),
                    Some(weights.register_f32(pack, gguf.require_tensor(&p("hc_ffn_read.weight"))?)?),
                    Some(weights.register_f32(pack, gguf.require_tensor(&p("hc_ffn_write.weight"))?)?),
                    Some(weights.register_f32(pack, gguf.require_tensor(&p("hc_ffn_mix.weight"))?)?),
                    Ffn::Dense {
                        w_up: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_up.weight"))?)?,
                        w_down: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_down.weight"))?)?,
                        ff: df,
                    },
                )
            } else {
                let up_info = gguf.require_tensor(&p("ffn_up_exps.weight"))?;
                let dn_info = gguf.require_tensor(&p("ffn_down_exps.weight"))?;
                let up_qt = up_info.require_quant()?;
                let dn_qt = dn_info.require_quant()?;
                let up_exp_bytes = up_qt.row_bytes(cfg.moe_latent) * ef;
                let down_exp_bytes = dn_qt.row_bytes(ef) * cfg.moe_latent;
                let down_slot_off = up_exp_bytes.div_ceil(256) * 256;
                let total_slot = (down_slot_off + down_exp_bytes).div_ceil(256) * 256;
                if total_slot > slot_bytes {
                    slot_bytes = total_slot;
                }
                total_moe_experts += cfg.n_expert;
                let host_pack = weights.create_host_pack(format!("nemo host layer {i}"))?;

                (
                    Some(weights.register_f32(pack, gguf.require_tensor(&p("ffn_norm.weight"))?)?),
                    Some(weights.register_f32(pack, gguf.require_tensor(&p("hc_ffn_read.weight"))?)?),
                    Some(weights.register_f32(pack, gguf.require_tensor(&p("hc_ffn_write.weight"))?)?),
                    Some(weights.register_f32(pack, gguf.require_tensor(&p("hc_ffn_mix.weight"))?)?),
                    Ffn::Moe {
                        hc_moe_read: weights.register_f32(pack, gguf.require_tensor(&p("hc_moe_read.weight"))?)?,
                        pre_exp_norm: weights.register_f32(pack, gguf.require_tensor(&p("ffn_pre_exp_norm.weight"))?)?,
                        router_gpu: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_gate_inp.weight"))?)?,
                        exp_bias: weights.register_host_f32(host_pack, gguf.require_tensor(&p("exp_probs_b.bias"))?)?,
                        latent_down: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_latent_down.weight"))?)?,
                        latent_up: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_latent_up.weight"))?)?,
                        routed_norm: weights.register_f32(pack, gguf.require_tensor(&p("ffn_routed_norm.weight"))?)?,
                        shexp_up: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_up_shexp.weight"))?)?,
                        shexp_down: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_down_shexp.weight"))?)?,
                        disk: MoeDiskInfo {
                            up_shard: up_info.shard_idx,
                            up_base_off: up_info.file_offset,
                            up_qt,
                            up_exp_bytes,
                            down_shard: dn_info.shard_idx,
                            down_base_off: dn_info.file_offset,
                            down_qt: dn_qt,
                            down_exp_bytes,
                            down_slot_off,
                            exp_ff: ef,
                        },
                        resident: None,
                    },
                )
            };

            layers.push(NemoLayer {
                attn_norm,
                hc_attn_read,
                hc_attn_write,
                hc_attn_mix,
                mixer,
                ffn_norm,
                hc_ffn_read,
                hc_ffn_write,
                hc_ffn_mix,
                ffn,
            });
        }

        // Full-VRAM tight packing when every MoE layer fits; otherwise tight-pack only oversized
        // heterogeneous layers (e.g. Q2_K layers 4/5/7/8) and share the rest in one Zipf VRAM pool!
        let scratch_reserve: u64 = 64 * 1024 * 1024 + (cfg.vocab as u64) * 4;
        let mut total_moe_bytes = 0u64;
        let mut min_layer_slot = usize::MAX;
        for layer in layers.iter() {
            if let Ffn::Moe { ref disk, .. } = layer.ffn {
                total_moe_bytes += ((disk.up_exp_bytes + disk.down_exp_bytes) * cfg.n_expert) as u64;
                let s = (disk.down_slot_off + disk.down_exp_bytes).div_ceil(256) * 256;
                min_layer_slot = min_layer_slot.min(s);
            }
        }
        let expert_demand = (total_moe_experts as u64).saturating_mul(slot_bytes.max(256) as u64);
        let trunk_streaming = weights.reserve_working_with_demand(vram_budget_bytes, expert_demand.saturating_add(scratch_reserve))?;
        let mut budget_left = try_available_vram(ctx, vram_budget_bytes)?.saturating_sub(scratch_reserve);
        if !trunk_streaming {
            budget_left = budget_left.saturating_sub(weights.device_bytes());
        }
        let pack_all = total_moe_bytes <= budget_left;

        let mut preloaded = 0usize;
        let mut chunk_buf = vec![0u8; 4 * 1024 * 1024];
        for layer in layers.iter_mut() {
            if let Ffn::Moe { ref disk, ref mut resident, .. } = layer.ffn {
                let s = (disk.down_slot_off + disk.down_exp_bytes).div_ceil(256) * 256;
                if !pack_all && s <= min_layer_slot {
                    continue;
                }
                let up_total = disk.up_exp_bytes * cfg.n_expert;
                let dn_total = disk.down_exp_bytes * cfg.n_expert;
                let layer_bytes = (up_total as u64) + (dn_total as u64);
                if layer_bytes <= budget_left {
                    let up_buf = ctx.alloc(up_total)?;
                    let dn_buf = ctx.alloc(dn_total)?;
                    for (dst, shard, base_off, total) in [
                        (up_buf.ptr, disk.up_shard, disk.up_base_off, up_total),
                        (dn_buf.ptr, disk.down_shard, disk.down_base_off, dn_total),
                    ] {
                        let r = &readers[shard];
                        let mut off = 0usize;
                        while off < total {
                            let take = (total - off).min(chunk_buf.len());
                            r.read_exact_at(base_off + off as u64, &mut chunk_buf[..take])?;
                            ctx.upload_sync(dst + off as u64, &chunk_buf[..take])?;
                            off += take;
                        }
                    }
                    *resident = Some((up_buf, dn_buf));
                    budget_left = budget_left.saturating_sub(layer_bytes);
                    preloaded += cfg.n_expert;
                }
            }
        }
        drop(chunk_buf);

        // Shrink dynamic pool slot size to the max of remaining non-resident layers!
        let mut dyn_slot_bytes = 0usize;
        for layer in layers.iter() {
            if let Ffn::Moe { ref disk, ref resident, .. } = layer.ffn {
                if resident.is_none() {
                    let s = (disk.down_slot_off + disk.down_exp_bytes).div_ceil(256) * 256;
                    dyn_slot_bytes = dyn_slot_bytes.max(s);
                }
            }
        }
        if dyn_slot_bytes > 0 {
            slot_bytes = dyn_slot_bytes;
        }

        let remaining_experts = total_moe_experts.saturating_sub(preloaded);
        let vram_slots = if remaining_experts > 0 && slot_bytes > 0 {
            let slots = ((budget_left / (slot_bytes as u64)) as usize).min(remaining_experts);
            if slots == 0 {
                return Err(format!("no VRAM remains for one routed-expert slot ({slot_bytes} bytes); refusing to exceed the VRAM budget"));
            }
            slots
        } else {
            0
        };
        let mut expert_vram = VramExpertPool::new(ctx, vram_slots, slot_bytes.max(256))?;

        // The actual expert RAM allowance is assigned after trunk finalization, when pinned
        // packs and all fixed host allocations are included in RSS.
        let expert_ram = BoundedRamPool::new(0);

        // Warm-fill remaining dynamic pool slots from non-resident layers.
        if remaining_experts > 0 && slot_bytes > 0 {
            let mut warmed = 0usize;
            'outer: for (li, layer) in layers.iter().enumerate() {
                if let Ffn::Moe { ref disk, ref resident, .. } = layer.ffn {
                    if resident.is_some() {
                        continue;
                    }
                    for e in 0..cfg.n_expert {
                        if warmed >= vram_slots {
                            break 'outer;
                        }
                        let total_len = disk.down_slot_off + disk.down_exp_bytes;
                        expert_vram.insert_with((li as u32, e as u32), total_len, false, |dst| read_expert_blob(&readers, disk, e, dst))?;
                        warmed += 1;
                        preloaded += 1;
                    }
                }
            }
            ctx.sync_dma()?;
        }

        let zero_f32_heads = ctx.upload_vec_f32(&vec![0.0f32; h])?;

        let mut runner = Self {
            streams: ctx.alloc(cfg.n_stream * cfg.n_embd * 4)?,
            cur: ctx.alloc(cfg.n_embd * 4)?,
            shortcut: ctx.alloc(cfg.n_embd * 4)?,
            normed: ctx.alloc(cfg.n_embd * 4)?,
            qkv_raw: ctx.alloc(gdp_channels * 4)?,
            qkv_conv: ctx.alloc(gdp_channels * 4)?,
            gate_z: ctx.alloc(cfg.ssm_d_inner * 4)?,
            gdn_out: ctx.alloc(cfg.ssm_d_inner * 4)?,
            gdn_alpha_raw: ctx.alloc(h * 4)?,
            gdn_beta_raw: ctx.alloc(h * HOUSEHOLDER_R * 4)?,
            gdn_g: ctx.alloc(h * 4)?,
            gdn_beta: ctx.alloc(h * HOUSEHOLDER_R * 4)?,
            mqa_q: ctx.alloc(cfg.n_head * cfg.head_dim * 4)?,
            mqa_k: ctx.alloc(cfg.head_dim * 4)?,
            mqa_v: ctx.alloc(cfg.head_dim * 4)?,
            mqa_out: ctx.alloc(cfg.n_head * cfg.head_dim * 4)?,
            proj: ctx.alloc(cfg.n_embd * 4)?,
            dense_hid: ctx.alloc(max_dense_ff * 4)?,
            shared_hid: ctx.alloc(max_exp_ff * 4)?,
            shared_out: ctx.alloc(cfg.n_embd * 4)?,
            latent: ctx.alloc(cfg.moe_latent * 4)?,
            latent_acc: ctx.alloc(cfg.moe_latent * 4)?,
            exp_hid: ctx.alloc(max_exp_ff * 4)?,
            exp_out: ctx.alloc(cfg.moe_latent * 4)?,
            logits: ctx.alloc(cfg.vocab * 4)?,
            argmax_out: ctx.alloc(4)?,
            router_logits_gpu: ctx.alloc(cfg.n_expert * 4)?,
            router_logits: vec![0.0f32; cfg.n_expert],
            router_bias: vec![0.0f32; cfg.n_expert],
            emb_raw: vec![0u8; emb_rb],
            emb_f32: vec![0.0f32; cfg.n_embd],
            zero_f32_heads,
            kv_quant,
            cfg,
            ctx,
            kernels,
            readers,
            emb_info,
            output_norm,
            hc_head_read,
            output,
            layers,
            expert_vram,
            expert_ram,
            total_moe_experts,
            vram_preload_experts: preloaded,
            slot_bytes,
            weights,
        };
        runner.weights.finalize(vram_budget_bytes, ram_cap_bytes)?;
        runner.weights.bind_resident(&mut runner.output_norm);
        runner.weights.bind_resident(&mut runner.hc_head_read);
        runner.weights.bind_resident(&mut runner.output.buf);
        for l in &mut runner.layers {
            bind_nemo_layer(l, Some(&runner.weights), 0);
        }
        let ram_pool_cap = if preloaded >= total_moe_experts || remaining_experts <= vram_slots { 0 } else { ram_cap_bytes.saturating_sub(lmx_core::try_current_rss_bytes()?).saturating_sub(ram_headroom_bytes(ram_cap_bytes)) };
        runner.expert_ram = BoundedRamPool::new(ram_pool_cap);
        Ok(runner)
    }

    pub fn reset_state(&self) -> Result<(), String> {
        for l in &self.layers {
            if let Mixer::Gdp {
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
        let key = self.layers[index].hc_attn_read.pack_key().ok_or_else(|| "Nemo trunk layer is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        bind_nemo_layer(&mut self.layers[index], None, base);
        Ok(())
    }

    fn resolve_output(&mut self) -> Result<(), String> {
        let key = self.output.buf.pack_key().ok_or_else(|| "Nemo output weight is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        self.output_norm.bind(base);
        self.hc_head_read.bind(base);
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

    pub fn vram_pool_stats(&self) -> VramPoolStats {
        self.expert_vram.stats()
    }

    pub fn ram_pool_stats(&self) -> CacheStats {
        self.expert_ram.stats()
    }

    pub fn nvme_bytes_read(&self) -> u64 {
        self.readers.iter().map(|r| r.stats().bytes_read).sum()
    }

    pub fn nvme_unbuffered(&self) -> bool {
        self.readers.iter().all(|r| r.is_unbuffered())
    }

    pub fn reset_io_stats(&self) {
        for r in &self.readers {
            r.reset_stats();
        }
    }

    pub fn step(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<(), String> {
        if pos >= self.cfg.max_ctx {
            return Err(format!("context limit {} reached", self.cfg.max_ctx));
        }

        // 1. Stream embedding row straight off SSD -> broadcast into all 3 HC streams.
        let emb_qt = self.emb_info.require_quant()?;
        let rb = emb_qt.row_bytes(self.cfg.n_embd);
        let row_off = self.emb_info.file_offset + ((token_id as u64) * (rb as u64));
        self.readers[self.emb_info.shard_idx].read_exact_at(row_off, &mut self.emb_raw)?;
        dequantize_row(emb_qt, &self.emb_raw, &mut self.emb_f32);
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(self.emb_f32.as_ptr() as *const u8, self.cfg.n_embd * 4)
        };
        self.ctx.upload_sync(self.streams.ptr, emb_bytes)?;
        for s in 1..self.cfg.n_stream {
            self.kernels.copy_f32(
                self.streams.ptr + ((s * self.cfg.n_embd * 4) as u64),
                self.streams.ptr,
                self.cfg.n_embd,
            )?;
        }

        let n_embd = self.cfg.n_embd;
        let n_stream = self.cfg.n_stream;
        let h = self.cfg.ssm_groups;
        let d = self.cfg.ssm_d_state;
        let v = self.cfg.ssm_v_head;
        let kq_scale = 1.0 / (self.cfg.head_dim as f32).sqrt();

        for li in 0..self.cfg.n_layer {
            self.resolve_layer(li)?;
            let l = &self.layers[li];
            // Read attention HC stream & RMSNorm
            self.kernels.hc_read_f32(self.cur.ptr, self.streams.ptr, l.hc_attn_read.ptr, n_stream, n_embd)?;
            self.kernels.rmsnorm_f32(self.normed.ptr, self.cur.ptr, l.attn_norm.ptr, 1, n_embd, self.cfg.rms_eps)?;

            // Mixer: Gated Delta Product (r=3) OR MQA
            match l.mixer {
                Mixer::Gdp {
                    ref wq,
                    ref wk,
                    ref wv,
                    ref wo,
                    ref wg,
                    ref ssm_conv1d,
                    ref ssm_alpha,
                    ref ssm_beta,
                    ref ssm_a,
                    ref ssm_dt_b,
                    ref ssm_norm,
                    ref conv_state,
                    ref ssm_state,
                    channels,
                } => {
                    let hd_bytes = (h * d) * 4;
                    let hdr_bytes = (h * d * HOUSEHOLDER_R) * 4;
                    // Reuse a single Q8_32 activation quant across all dp4a-eligible GDP projections!
                    let any_gdp_dp4a = GpuKernels::is_dp4a_supported(wq.qt, n_embd)
                        || GpuKernels::is_dp4a_supported(wk.qt, n_embd)
                        || GpuKernels::is_dp4a_supported(wv.qt, n_embd)
                        || GpuKernels::is_dp4a_supported(wg.qt, n_embd)
                        || GpuKernels::is_dp4a_supported(ssm_alpha.qt, n_embd)
                        || GpuKernels::is_dp4a_supported(ssm_beta.qt, n_embd);
                    if any_gdp_dp4a {
                        self.kernels.quantize_q8_32(self.normed.ptr, n_embd)?;
                    }
                    let proj_gdp = |w: &GpuWeight, dst: u64, rows: usize| -> Result<(), String> {
                        if GpuKernels::is_dp4a_supported(w.qt, n_embd) {
                            self.kernels.gemv_prequant(w.qt, w.buf.ptr, self.normed.ptr, dst, rows, n_embd)
                        } else {
                            self.kernels.gemv(w.qt, w.buf.ptr, self.normed.ptr, dst, rows, n_embd)
                        }
                    };
                    proj_gdp(wq, self.qkv_raw.ptr, h * d)?;
                    proj_gdp(wk, self.qkv_raw.ptr + hd_bytes as u64, h * d * HOUSEHOLDER_R)?;
                    proj_gdp(wv, self.qkv_raw.ptr + (hd_bytes + hdr_bytes) as u64, h * v * HOUSEHOLDER_R)?;
                    proj_gdp(wg, self.gate_z.ptr, h * v)?;
                    // Fully GPU-resident alpha/beta gates (eliminates 5 sync stalls per GDP layer!)
                    proj_gdp(ssm_alpha, self.gdn_alpha_raw.ptr, h)?;
                    proj_gdp(ssm_beta, self.gdn_beta_raw.ptr, h * HOUSEHOLDER_R)?;
                    self.kernels.gdp_gates_f32(
                        self.gdn_g.ptr,
                        self.gdn_beta.ptr,
                        self.gdn_alpha_raw.ptr,
                        ssm_dt_b.ptr,
                        ssm_a.ptr,
                        self.gdn_beta_raw.ptr,
                        h,
                        HOUSEHOLDER_R,
                        self.cfg.ssm_decay_min,
                    )?;

                    self.kernels.conv1d_silu_step_f32(
                        self.qkv_conv.ptr,
                        conv_state.ptr,
                        self.qkv_raw.ptr,
                        ssm_conv1d.ptr,
                        channels,
                        self.cfg.ssm_conv_k,
                    )?;

                    let q_ptr = self.qkv_conv.ptr;
                    let k_base = q_ptr + (h * d * 4) as u64;
                    let v_base = k_base + (h * d * HOUSEHOLDER_R * 4) as u64;
                    self.kernels.l2norm_heads_f32(q_ptr, d, h, 1e-6)?;
                    self.kernels.l2norm_heads_f32(k_base, d, h * HOUSEHOLDER_R, 1e-6)?;

                    // Execute r=3 Householder updates; decay on step 0 only, q read on step r-1!
                    for s in 0..HOUSEHOLDER_R {
                        let g_ptr = if s == 0 {
                            self.gdn_g.ptr
                        } else {
                            self.zero_f32_heads.ptr
                        };
                        let b_step = self.gdn_beta.ptr + ((s * h * 4) as u64);
                        let k_step = k_base + ((s * h * d * 4) as u64);
                        let v_step = v_base + ((s * h * v * 4) as u64);
                        self.kernels.gdn_step_f32(
                            self.gdn_out.ptr,
                            ssm_state.ptr,
                            q_ptr,
                            k_step,
                            v_step,
                            g_ptr,
                            b_step,
                            d,
                            v,
                            h,
                        )?;
                    }
                    // gated_delta_net scales attn_out by 1/sqrt(d) before gated RMSNorm (matters relative to eps!).
                    self.kernels.scale_f32(
                        self.gdn_out.ptr,
                        self.gdn_out.ptr,
                        1.0 / (d as f32).sqrt(),
                        h * v,
                    )?;
                    self.kernels.gdn_gated_rms_silu_f32(
                        self.gdn_out.ptr,
                        self.gdn_out.ptr,
                        self.gate_z.ptr,
                        ssm_norm.ptr,
                        v,
                        h,
                        self.cfg.rms_eps,
                    )?;
                    self.kernels.gemv(wo.qt, wo.buf.ptr, self.gdn_out.ptr, self.proj.ptr, n_embd, h * v)?;
                }
                Mixer::Mqa {
                    ref wq,
                    ref wk,
                    ref wv,
                    ref wo,
                    ref k_cache,
                    ref v_cache,
                    n_kv,
                } => {
                    let q_dim = self.cfg.n_head * self.cfg.head_dim;
                    let kv_dim = n_kv * self.cfg.head_dim;
                    let any_mqa_dp4a = GpuKernels::is_dp4a_supported(wq.qt, n_embd)
                        || GpuKernels::is_dp4a_supported(wk.qt, n_embd)
                        || GpuKernels::is_dp4a_supported(wv.qt, n_embd);
                    if any_mqa_dp4a {
                        self.kernels.quantize_q8_32(self.normed.ptr, n_embd)?;
                    }
                    for (w, dst, rows) in [(wq, self.mqa_q.ptr, q_dim), (wk, self.mqa_k.ptr, kv_dim), (wv, self.mqa_v.ptr, kv_dim)] {
                        if GpuKernels::is_dp4a_supported(w.qt, n_embd) {
                            self.kernels.gemv_prequant(w.qt, w.buf.ptr, self.normed.ptr, dst, rows, n_embd)?;
                        } else {
                            self.kernels.gemv(w.qt, w.buf.ptr, self.normed.ptr, dst, rows, n_embd)?;
                        }
                    }
                    // NemoChonk MQA uses no RoPE!
                    self.kernels.kv_store_q(
                        self.kv_quant,
                        k_cache.ptr,
                        v_cache.ptr,
                        self.mqa_k.ptr,
                        self.mqa_v.ptr,
                        n_kv,
                        self.cfg.head_dim,
                        self.cfg.max_ctx,
                        pos,
                    )?;
                    self.kernels.attn_decode_q(
                        self.kv_quant,
                        self.mqa_out.ptr,
                        self.mqa_q.ptr,
                        k_cache.ptr,
                        v_cache.ptr,
                        self.cfg.n_head,
                        n_kv,
                        self.cfg.head_dim,
                        pos + 1,
                        kq_scale,
                        0,
                    )?;
                    self.kernels.gemv(wo.qt, wo.buf.ptr, self.mqa_out.ptr, self.proj.ptr, n_embd, q_dim)?;
                }
            }

            // Write attention update into HC streams
            self.kernels.hc_write_f32(
                self.streams.ptr,
                l.hc_attn_mix.ptr,
                l.hc_attn_write.ptr,
                self.proj.ptr,
                n_stream,
                n_embd,
            )?;

            // FFN stage
            if let (Some(ref fn_w), Some(ref hr), Some(ref hw), Some(ref hm)) = (
                &l.ffn_norm,
                &l.hc_ffn_read,
                &l.hc_ffn_write,
                &l.hc_ffn_mix,
            ) {
                match l.ffn {
                    Ffn::None => {}
                    Ffn::Dense {
                        ref w_up,
                        ref w_down,
                        ff,
                    } => {
                        self.kernels.hc_read_f32(self.cur.ptr, self.streams.ptr, hr.ptr, n_stream, n_embd)?;
                        self.kernels.rmsnorm_f32(self.normed.ptr, self.cur.ptr, fn_w.ptr, 1, n_embd, self.cfg.rms_eps)?;
                        self.kernels.gemv(w_up.qt, w_up.buf.ptr, self.normed.ptr, self.dense_hid.ptr, ff, n_embd)?;
                        self.kernels.relu_sqr_clamp_f32(self.dense_hid.ptr, self.dense_hid.ptr, ff)?;
                        self.kernels.gemv(w_down.qt, w_down.buf.ptr, self.dense_hid.ptr, self.proj.ptr, n_embd, ff)?;
                        self.kernels.hc_write_f32(self.streams.ptr, hm.ptr, hw.ptr, self.proj.ptr, n_stream, n_embd)?;
                    }
                    Ffn::Moe { ref hc_moe_read, ref pre_exp_norm, ref router_gpu, ref exp_bias, ref latent_down, ref latent_up, ref routed_norm, ref shexp_up, ref shexp_down, ref disk, ref resident } => {
                        // Shortcut read for router + latent projection
                        self.kernels.hc_read_f32(self.shortcut.ptr, self.streams.ptr, hc_moe_read.ptr, n_stream, n_embd)?;
                        self.kernels.rmsnorm_f32(self.shortcut.ptr, self.shortcut.ptr, pre_exp_norm.ptr, 1, n_embd, self.cfg.rms_eps)?;
                        self.kernels.gemv(
                            latent_down.qt,
                            latent_down.buf.ptr,
                            self.shortcut.ptr,
                            self.latent.ptr,
                            self.cfg.moe_latent,
                            n_embd,
                        )?;
                        // Main FFN input & shared expert
                        self.kernels.hc_read_f32(self.cur.ptr, self.streams.ptr, hr.ptr, n_stream, n_embd)?;
                        self.kernels.rmsnorm_f32(self.normed.ptr, self.cur.ptr, fn_w.ptr, 1, n_embd, self.cfg.rms_eps)?;
                        self.kernels.gemv(shexp_up.qt, shexp_up.buf.ptr, self.normed.ptr, self.shared_hid.ptr, disk.exp_ff, n_embd)?;
                        self.kernels.relu_sqr_clamp_f32(self.shared_hid.ptr, self.shared_hid.ptr, disk.exp_ff)?;
                        self.kernels.gemv(shexp_down.qt, shexp_down.buf.ptr, self.shared_hid.ptr, self.shared_out.ptr, n_embd, disk.exp_ff)?;
                        // Compute router logits on GPU and download only `n_expert` floats (<1 KiB)!
                        self.kernels.gemv(router_gpu.qt, router_gpu.buf.ptr, self.shortcut.ptr, self.router_logits_gpu.ptr, self.cfg.n_expert, n_embd)?;
                        let rl_bytes = unsafe { std::slice::from_raw_parts_mut(self.router_logits.as_mut_ptr() as *mut u8, self.cfg.n_expert * 4) };
                        self.ctx.download_sync(rl_bytes, self.router_logits_gpu.ptr)?;
                        if exp_bias.elems() != self.cfg.n_expert {
                            return Err(format!("Nemo router bias has {} elements, expected {}", exp_bias.elems(), self.cfg.n_expert));
                        }
                        let bias = exp_bias.clone();
                        let mut bias_offset = 0usize;
                        for dst in self.router_bias.chunks_mut(HOST_READ_ELEMS) {
                            self.weights.read_host(&bias, bias_offset, dst)?;
                            bias_offset += dst.len();
                        }
                        let selected = route_topk(
                            &self.router_logits,
                            Some(&self.router_bias),
                            self.cfg.bias_on_logit,
                            self.cfg.n_used,
                            true, // sigmoid gating
                            self.cfg.expert_norm,
                            self.cfg.expert_scale,
                        );

                        self.kernels.zero_f32(self.latent_acc.ptr, self.cfg.moe_latent)?;
                        let total_slot = disk.down_slot_off + disk.down_exp_bytes;
                        for (exp_id, weight) in selected {
                            let (up_ptr, dn_ptr) = if let Some((ref up_buf, ref dn_buf)) = resident {
                                (
                                    up_buf.ptr + ((exp_id * disk.up_exp_bytes) as u64),
                                    dn_buf.ptr + ((exp_id * disk.down_exp_bytes) as u64),
                                )
                            } else {
                                let key = (li as u32, exp_id as u32);
                                let slot_ptr = if let Some(ptr) = self.expert_vram.lookup(key) {
                                    ptr
                                } else {
                                    let ck = CacheKey { layer: li as u32, id: exp_id as u32 };
                                    if let Some(cached) = self.expert_ram.get(ck) {
                                        self.expert_vram.insert_bytes(key, cached, false, true)?
                                    } else if self.expert_ram.can_insert(ck, total_slot) {
                                        let mut host_copy = vec![0u8; total_slot];
                                        read_expert_blob(&self.readers, disk, exp_id, &mut host_copy)?;
                                        let ptr = self.expert_vram.insert_bytes(key, &host_copy, false, true)?;
                                        self.expert_ram.insert(ck, host_copy);
                                        ptr
                                    } else {
                                        self.expert_vram.insert_with(key, total_len_ok(total_slot), false, |dst| read_expert_blob(&self.readers, disk, exp_id, dst))?
                                    }
                                };
                                (slot_ptr, slot_ptr + disk.down_slot_off as u64)
                            };
                            self.kernels.gemv(disk.up_qt, up_ptr, self.latent.ptr, self.exp_hid.ptr, disk.exp_ff, self.cfg.moe_latent)?;
                            self.kernels.relu_sqr_clamp_f32(self.exp_hid.ptr, self.exp_hid.ptr, disk.exp_ff)?;
                            self.kernels.gemv(disk.down_qt, dn_ptr, self.exp_hid.ptr, self.exp_out.ptr, self.cfg.moe_latent, disk.exp_ff)?;
                            self.kernels.axpy_f32(self.latent_acc.ptr, self.latent_acc.ptr, self.exp_out.ptr, weight, self.cfg.moe_latent)?;
                        }
                        self.kernels.rmsnorm_f32(
                            self.latent_acc.ptr,
                            self.latent_acc.ptr,
                            routed_norm.ptr,
                            1,
                            self.cfg.moe_latent,
                            self.cfg.rms_eps,
                        )?;
                        self.kernels.gemv(
                            latent_up.qt,
                            latent_up.buf.ptr,
                            self.latent_acc.ptr,
                            self.proj.ptr,
                            n_embd,
                            self.cfg.moe_latent,
                        )?;
                        self.kernels.add_f32(self.proj.ptr, self.proj.ptr, self.shared_out.ptr, n_embd)?;
                        self.kernels.hc_write_f32(self.streams.ptr, hm.ptr, hw.ptr, self.proj.ptr, n_stream, n_embd)?;
                    }
                }
            }
        }

        if compute_logits {
            self.resolve_output()?;
            self.kernels.hc_read_f32(self.cur.ptr, self.streams.ptr, self.hc_head_read.ptr, n_stream, n_embd)?;
            if GpuKernels::is_dp4a_supported(self.output.qt, n_embd) {
                self.kernels.rmsnorm_quant_q8_32_f32(self.cur.ptr, self.output_norm.ptr, n_embd, self.cfg.rms_eps)?;
                self.kernels.gemv_prequant(self.output.qt, self.output.buf.ptr, self.normed.ptr, self.logits.ptr, self.cfg.vocab, n_embd)?;
            } else {
                self.kernels.rmsnorm_f32(self.normed.ptr, self.cur.ptr, self.output_norm.ptr, 1, n_embd, self.cfg.rms_eps)?;
                self.kernels.gemv(self.output.qt, self.output.buf.ptr, self.normed.ptr, self.logits.ptr, self.cfg.vocab, n_embd)?;
            }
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
}

#[inline]
fn total_len_ok(n: usize) -> usize {
    n
}
