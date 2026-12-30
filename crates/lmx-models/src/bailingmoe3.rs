//! BailingMoE V3 (Ling 3.3 Flash) text-only runner in pure Rust + Blackwell PTX JIT.
//!
//! ## Status: EXPERIMENTAL — KDA + MoE + dense FFN + absorbed MLA + sparse CSA implemented.
//! Below the CSA threshold (~2052 tokens), dense MLA attention implements the full causal
//! mask. At/above it, source-derived top-k block selection builds a keep/drop mask.
//! Real-artifact and long-context runner verification remain outstanding.
//!
//! Implemented from public sources only (inclusionAI/Ling-3.3-flash modeling code and the
//! XylolabsInc/llama.cpp `ling-3.3` fork's bailingmoe3.cpp / glm5-next.cpp). **No Ling model,
//! GGUF, checkpoint, or weights were downloaded or tested during development.** All math is
//! verified against synthetic unit tests in `lmx-core::math`, not against real model outputs.
//!
//! ## Architecture (Ling 3.3 Flash text config)
//! - 72 layers: 63 KDA (Kimi Delta Attention, recurrent) + 9 CSA/MLA (full attention)
//! - hidden 4096, 64 heads, KDA head_dim 128, short conv kernel 4
//! - MLA: q_lora_rank 1536, kv_lora_rank 512, qk_nope 128, qk_rope 64, v_head_dim 128
//! - MoE: 512 routed experts, top-8, 1 shared expert, expert FF 1280, sigmoid group-limited
//!   routing with expert bias, routed_scaling_factor 2.5
//! - First 4 layers are dense FFN (intermediate 10240)
//!
//! ## MLA implementation notes
//! - Uses the **absorbed (latent-space) attention** path: the KV cache stores only
//!   `[rmsnorm(latent), rope(k_rope)]` = 576 floats/token shared across all 64 heads,
//!   instead of materializing per-head K/V (which would need ~35x more cache memory).
//! - Q NoPE channels are absorbed via `wk_b` into latent space (`mla_q_absorb_f32`);
//!   attention runs against the compressed cache (`mla_attn_decode_f32`); results are
//!   up-projected per-head via `wv_b` (`mla_v_up_f32`). This is mathematically equivalent
//!   to materializing per-head K/V (associativity of matrix multiplication).
//! - **RoPE layout**: the GGUF converter (`_permute_mla_rope_if_needed`) permutes the
//!   trailing RoPE channels of `q_b_proj` and `kv_a_proj_with_mqa` from HF interleaved
//!   layout to **NeoX split-half** ordering. The runtime therefore applies **NeoX RoPE**
//!   (`neox=true`) to the trailing `qk_rope_head_dim` channels, matching llama.cpp's
//!   M-RoPE path. Verified by `rope_trailing_neox_matches_converter_layout` test.
//!
//! ## KDA implementation notes
//! - `ssm_a` GGUF tensor contains `exp(A_log)` (converter applies `torch.exp`), NOT raw
//!   `A_log`. Runtime formula: `gate = sigmoid((f_proj(x) + dt_bias) * ssm_a) * lower_bound`.
//! - `no_kda_lora=true` in the primary config: `ssm_f_a`/`ssm_g_a` are full projections,
//!   not LoRA pairs. The converter rejects KDA LoRA checkpoints.
//!
//! ## SwiGLU clamps
//! - Per-layer clamps from GGUF `swiglu_clamp_exp` (routed) and `swiglu_clamp_shexp`
//!   (shared). Primary config: limit=10.0 on layers 64..71, 0.0 (no clamp) elsewhere.
//! - Math (BailingMoeV3MLP.forward): `gate=silu(g)` then `gate=min(gate,limit)`;
//!   `up=clamp(up,-limit,+limit)`; `out=down(gate*up)`. Limit 0.0 = no clamp.
//! - Implemented in `vec_silu_mul_clamp_f32` kernel.
//!
//! ## Converter schema requirement (VL artifact layout)
//! This runner requires GGUF artifacts produced by the **BailingMoeV3VL converter**
//! (`ling-conversion-bailingmoe3.py`), validated by the presence and invariants of
//! `rope.dimension_sections` (primary: `[8,12,12,0]`). The VL converter permutes Q/K
//! RoPE weight channels to NeoX split-half ordering (`_permute_mla_rope_if_needed`);
//! this runner applies NeoX RoPE accordingly. Non-VL-converted bailingmoe3 artifacts
//! may use a different weight layout and are **explicitly rejected** at load time.
//! Per `bailingmoe3-mrope.h`: "Text has t = h = w and comes out the same either way" —
//! scalar text RoPE is equivalent under M-RoPE sections, so text-only inference is
//! correct with the VL-converted layout.
//!
//! ## CSA sparse attention (seq_len >= csa_threshold ≈ 2052)
//! Implemented as a correctness baseline: per-token indexer K/gate caches and complete
//! pooled blocks are built on GPU. At the threshold, query/weights/pooled-keys are downloaded
//! to CPU for top-k block selection and keep/drop mask construction, then the mask is uploaded.
//! The absorbed MLA kernel bypasses dropped positions in softmax and the accumulator and
//! returns zero for an all-dropped row. Below the threshold, dense attention is exact and
//! indexer query/weight projections are skipped. Long-context performance is unverified;
//! f32 cache allocations may fail for very large contexts.
//!
//! ## Explicitly unsupported
//! - **Vision encoder / image / video inputs**: this runner is text-only. GGUF files that
//!   contain vision tensors are rejected at load time.
//! - **MTP / NextN layers**: not loaded.
//! - **Non-VL-converted bailingmoe3 artifacts**: rejected via `rope.dimension_sections`
//!   validation. Only the VL converter schema/layout is supported.
//! - **Uncensored/abliterated conversions**: supported only when produced by the same
//!   VL converter (same architecture/tensor schema/layout); no such conversion was tested.

use crate::dense::{register_tensor_to_gpu, GpuWeight};
use crate::weight_stream::{
    ram_headroom_bytes, try_available_vram, HostWeight, PackKey, PlacementReport, WeightBuf,
    WeightStore, WeightStreamStats, HOST_READ_ELEMS,
};
use lmx_core::math::route_topk_group_limited;
use lmx_core::quant::dequantize_row;
use lmx_core::{KvQuant, QuantType};
use lmx_cuda::{CudaContext, GpuBuf, GpuKernels, VramExpertPool, VramPoolStats};
use lmx_io::{BoundedRamPool, CacheKey, CacheStats, DirectFileReader, GgufFile, TensorInfo};
use std::sync::Arc;

/// Layer mixer type determined from `attention.head_count_kv` per-layer metadata:
/// `0` => KDA (recurrent linear attention), `>0` => MLA/CSA (full attention).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Kda,
    Mla,
}

pub struct BailingMoe3Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub norm_eps: f32,
    pub rope_base: f32,
    // KDA
    pub kda_head_dim: usize,
    pub kda_conv_kernel: usize,
    pub kda_safe_gate: bool,
    pub kda_gate_lower_bound: f32,
    // MLA
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    // CSA indexer
    pub indexer_kpool: usize,
    pub indexer_n_head: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    // MoE
    pub n_expert: usize,
    pub n_used: usize,
    pub n_expert_shared: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub n_ff_dense: usize,
    pub leading_dense: usize,
    pub expert_scale: f32,
    pub expert_norm: bool,
    pub n_group: usize,
    pub topk_group: usize,
    /// Per-layer SwiGLU clamp for routed experts (0.0 = no clamp).
    /// From GGUF `swiglu_clamp_exp` (converter: `expert_swiglu_limit_list`).
    pub swiglu_clamp_exp: Vec<f32>,
    /// Per-layer SwiGLU clamp for the shared expert (0.0 = no clamp).
    /// From GGUF `swiglu_clamp_shexp` (converter: `share_expert_swiglu_limit_list`).
    pub swiglu_clamp_shexp: Vec<f32>,
    // Per-layer
    pub layer_kind: Vec<LayerKind>,
    pub max_ctx: usize,
    /// CSA sparse selection activates when seq_len >= csa_threshold.
    /// Below this, the indexer returns the full causal mask (dense attention is exact).
    /// threshold = (indexer_top_k / indexer_kpool + 1) * indexer_kpool.
    pub csa_threshold: usize,
    /// M-RoPE dimension sections `[t, h, w, 0]` from GGUF `rope.dimension_sections`.
    /// Presence validates that the artifact was produced by the BailingMoeV3VL converter
    /// (which also permutes RoPE weight channels to NeoX split-half ordering).
    /// Primary config: text_config.mrope_section=[8,12,12] → GGUF sections [8,12,12,0].
    pub rope_sections: [u32; 4],
}

impl BailingMoe3Config {
    pub fn from_gguf(g: &GgufFile, max_ctx: usize) -> Result<Self, String> {
        if g.arch() != "bailingmoe3" {
            return Err(format!(
                "BailingMoe3Config requires arch 'bailingmoe3', got '{}'",
                g.arch()
            ));
        }
        // Text-only guard: reject GGUF files that carry vision encoder tensors.
        for t in &g.tensors {
            let n = t.name.as_str();
            if n.starts_with("v.")
                || n.starts_with("vision.")
                || n.starts_with("mm.")
                || n.contains("vision")
                || n.contains("visual")
                || n.contains("patch_merger")
            {
                return Err(format!(
                    "bailingmoe3 runner is TEXT-ONLY: vision tensor '{}' found in GGUF. \
                     Image/video inputs and the vision encoder are unsupported.",
                    n
                ));
            }
        }

        let n_layer = g
            .get_arch_usize("block_count")
            .ok_or("missing block_count")?;
        let n_embd = g
            .get_arch_usize("embedding_length")
            .ok_or("missing embedding_length")?;
        let n_head = g
            .get_arch_usize("attention.head_count")
            .ok_or("missing head_count")?;
        let vocab = g
            .get_arch_usize("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").map(|t| t.dims[1]))
            .ok_or("missing vocab_size")?;
        let rms_eps = g
            .get_arch_f32("attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let norm_eps = g
            .get_arch_f32("attention.layer_norm_epsilon")
            .unwrap_or(rms_eps);
        // Critical values are REQUIRED — no silent defaults that could hide schema
        // mismatches and produce wrong math. Primary Ling 3.3 Flash config values:
        // rope_theta=20_000_000, kda_lower_bound=-5.0.
        let rope_base = g
            .get_arch_f32("rope.freq_base")
            .ok_or("missing rope.freq_base (required; primary config uses 20000000.0)")?;

        // VL converter marker: rope.dimension_sections MUST be present and valid.
        // The BailingMoeV3VL converter (_permute_mla_rope_if_needed) permutes Q/K RoPE
        // weight channels to NeoX split-half ordering AND writes rope.dimension_sections.
        // A non-VL converter may produce a different (e.g. interleaved) weight layout
        // without writing this key. Reject clearly instead of silently mis-decoding.
        // Reference: bailingmoe3-mrope.h — "Text has t = h = w and comes out the same
        // either way", so scalar text RoPE is equivalent under M-RoPE sections.
        let rope_sections_vec = g.get_arch_u64_vec("rope.dimension_sections").ok_or(
            "missing rope.dimension_sections: this runner requires the BailingMoeV3VL \
                 converter layout (NeoX-permuted RoPE weights + M-RoPE sections). \
                 Non-VL-converted bailingmoe3 artifacts may use a different weight layout \
                 and are explicitly unsupported. Primary VL config writes [8,12,12,0].",
        )?;
        if rope_sections_vec.len() != 4 {
            return Err(format!(
                "rope.dimension_sections must have 4 entries [t,h,w,0], got {} entries: {:?}",
                rope_sections_vec.len(),
                rope_sections_vec
            ));
        }
        let rope_sections: [u32; 4] = [
            rope_sections_vec[0] as u32,
            rope_sections_vec[1] as u32,
            rope_sections_vec[2] as u32,
            rope_sections_vec[3] as u32,
        ];
        // Validate M-RoPE section invariants (from bailingmoe3.cpp load_arch_hparams):
        //   sec[1] == sec[2] (h == w), sec[3] == 0, 2*(sec[0]+sec[1]+sec[2]) == n_rot
        let qk_rope_dim = g.get_arch_usize("rope.dimension_count").unwrap_or(64);
        if rope_sections[1] != rope_sections[2] || rope_sections[3] != 0 {
            return Err(format!(
                "invalid rope.dimension_sections {:?}: require h==w and pad==0",
                rope_sections
            ));
        }
        let section_sum: u32 = rope_sections[0] + rope_sections[1] + rope_sections[2];
        if 2 * section_sum as usize != qk_rope_dim {
            return Err(format!(
                "rope.dimension_sections {:?} sum*2={} != qk_rope_head_dim={}",
                rope_sections,
                2 * section_sum,
                qk_rope_dim
            ));
        }

        // KDA
        let kda_head_dim = g.get_arch_usize("kda.head_dim").unwrap_or(128);
        let kda_conv_kernel = g.get_arch_usize("ssm.conv_kernel").unwrap_or(4);
        let kda_safe_gate = g.get_arch_bool("kda.safe_gate").unwrap_or(true);
        let kda_gate_lower_bound = g
            .get_arch_f32("kda.gate_lower_bound")
            .ok_or("missing kda.gate_lower_bound (required; primary config uses -5.0)")?;
        if !kda_safe_gate {
            return Err("bailingmoe3 requires kda.safe_gate=true".into());
        }
        if kda_gate_lower_bound >= 0.0 {
            return Err(format!(
                "bailingmoe3 requires kda.gate_lower_bound < 0, got {kda_gate_lower_bound}"
            ));
        }

        // MLA
        let q_lora_rank = g.get_arch_usize("attention.q_lora_rank").unwrap_or(0);
        let kv_lora_rank = g
            .get_arch_usize("attention.kv_lora_rank")
            .ok_or("missing attention.kv_lora_rank")?;
        let qk_nope_head_dim = g.get_arch_usize("attention.key_length_mla").unwrap_or(192)
            - g.get_arch_usize("rope.dimension_count").unwrap_or(64);
        let qk_rope_head_dim = g.get_arch_usize("rope.dimension_count").unwrap_or(64);
        let v_head_dim = g
            .get_arch_usize("attention.value_length_mla")
            .unwrap_or(128);

        // CSA indexer
        let indexer_kpool = g.get_arch_usize("attention.indexer.kpool").unwrap_or(0);
        let indexer_n_head = g
            .get_arch_usize("attention.indexer.head_count")
            .unwrap_or(0);
        let indexer_head_dim = g
            .get_arch_usize("attention.indexer.key_length")
            .unwrap_or(0);
        let indexer_top_k = g.get_arch_usize("attention.indexer.top_k").unwrap_or(0);

        // MoE
        let n_expert = g
            .get_arch_usize("expert_count")
            .ok_or("missing expert_count")?;
        let n_used = g
            .get_arch_usize("expert_used_count")
            .ok_or("missing expert_used_count")?;
        let n_expert_shared = g.get_arch_usize("expert_shared_count").unwrap_or(0);
        let n_ff_exp = g
            .get_arch_usize("expert_feed_forward_length")
            .ok_or("missing expert_feed_forward_length")?;
        let n_ff_shexp = g
            .get_arch_usize("expert_shared_feed_forward_length")
            .unwrap_or(n_ff_exp * n_expert_shared.max(1));
        let n_ff_dense = g.get_arch_usize("feed_forward_length").unwrap_or(0);
        let leading_dense = g.get_arch_usize("leading_dense_block_count").unwrap_or(0);
        let expert_scale = g.get_arch_f32("expert_weights_scale").unwrap_or(1.0);
        let expert_norm = g.get_arch_bool("expert_weights_norm").unwrap_or(true);
        // GGUF keys per ling-llama-arch.cpp: expert_group_count / expert_group_used_count.
        // These are REQUIRED — silent defaults would hide schema mismatches.
        let n_group = g
            .get_arch_usize("expert_group_count")
            .ok_or("missing expert_group_count (required; primary config uses 8)")?;
        let topk_group = g
            .get_arch_usize("expert_group_used_count")
            .ok_or("missing expert_group_used_count (required; primary config uses 4)")?;

        // Per-layer kind from attention.head_count_kv array (0 = KDA recurrent, >0 = MLA).
        let kv_heads: Vec<i32> = g
            .get_arch_i32_vec("attention.head_count_kv")
            .ok_or("missing attention.head_count_kv")?;
        if kv_heads.len() < n_layer {
            return Err(format!(
                "attention.head_count_kv has {} entries, expected >= {n_layer}",
                kv_heads.len()
            ));
        }
        let layer_kind: Vec<LayerKind> = (0..n_layer)
            .map(|i| {
                if kv_heads[i] == 0 {
                    LayerKind::Kda
                } else {
                    LayerKind::Mla
                }
            })
            .collect();

        // CSA threshold: below this many total tokens the indexer returns the full
        // causal mask, so dense attention is exactly correct. At/above it, sparse
        // top-k block selection activates.
        let csa_threshold = if indexer_kpool > 1 && indexer_top_k > 0 {
            (indexer_top_k / indexer_kpool + 1) * indexer_kpool
        } else {
            usize::MAX // no indexer → always dense
        };

        // Per-layer SwiGLU clamps. The converter writes expert_swiglu_limit_list as
        // swiglu_clamp_exp and share_expert_swiglu_limit_list as swiglu_clamp_shexp.
        // Primary config: limit=10.0 on layers 64..71, 0.0 (no clamp) elsewhere.
        // Reference math (BailingMoeV3MLP.forward): gate=silu(gate_proj(x)) then
        // gate=clamp(gate, max=limit); up=clamp(up_proj(x), -limit, +limit); out=down(gate*up).
        // A limit of 0.0 means "no clamp" (converter: `limit_list[i] or None`).
        let read_clamp_arr = |key: &str| -> Vec<f32> {
            let mut v = g
                .get_arch_f32_vec(key)
                .unwrap_or_else(|| vec![0.0; n_layer]);
            v.resize(n_layer, 0.0);
            v
        };
        let swiglu_clamp_exp = read_clamp_arr("swiglu_clamp_exp");
        let swiglu_clamp_shexp = read_clamp_arr("swiglu_clamp_shexp");

        let cfg = Self {
            n_layer,
            n_embd,
            n_head,
            vocab,
            rms_eps,
            norm_eps,
            rope_base,
            kda_head_dim,
            kda_conv_kernel,
            kda_safe_gate,
            kda_gate_lower_bound,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            indexer_kpool,
            indexer_n_head,
            indexer_head_dim,
            indexer_top_k,
            n_expert,
            n_used,
            n_expert_shared,
            n_ff_exp,
            n_ff_shexp,
            n_ff_dense,
            leading_dense,
            expert_scale,
            expert_norm,
            n_group,
            topk_group,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            layer_kind,
            max_ctx,
            csa_threshold,
            rope_sections,
        };
        validate_primary_schema(g, &cfg)?;
        Ok(cfg)
    }

    #[inline]
    pub fn kda_d_inner(&self) -> usize {
        self.kda_head_dim * self.n_head
    }

    #[inline]
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }
}

fn expect_dims(g: &GgufFile, name: &str, expected: &[usize]) -> Result<(), String> {
    let tensor = g.require_tensor(name)?;
    if tensor.dims.as_slice() != expected {
        return Err(format!(
            "unsupported Ling 3.3 Flash tensor '{name}': dims {:?}, expected {:?}",
            tensor.dims, expected
        ));
    }
    Ok(())
}

/// Accept only the primary Ling 3.3 Flash VL converter schema. Uncensored and
/// abliterated conversions are supported when they preserve this exact schema;
/// other BailingMoE generations and malformed artifacts fail closed before allocation.
fn validate_primary_schema(g: &GgufFile, c: &BailingMoe3Config) -> Result<(), String> {
    const REQUIRED: &[&str] = &[
        "attention.layer_norm_rms_epsilon",
        "attention.layer_norm_epsilon",
        "rope.dimension_count",
        "kda.head_dim",
        "ssm.conv_kernel",
        "kda.safe_gate",
        "attention.q_lora_rank",
        "attention.key_length",
        "attention.key_length_mla",
        "attention.value_length_mla",
        "attention.indexer.kpool",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
        "attention.indexer.kpool_select_tail",
        "expert_shared_count",
        "expert_shared_feed_forward_length",
        "feed_forward_length",
        "leading_dense_block_count",
        "expert_weights_scale",
        "expert_weights_norm",
        "expert_gating_func",
        "swiglu_clamp_exp",
        "swiglu_clamp_shexp",
    ];
    for key in REQUIRED {
        let full = format!("bailingmoe3.{key}");
        if !g.kv.contains_key(&full) {
            return Err(format!(
                "missing required Ling 3.3 Flash VL metadata '{full}'; this runner does not guess unsupported math branches"
            ));
        }
    }

    let usize_expected = [
        ("block_count", c.n_layer, 72),
        ("embedding_length", c.n_embd, 4096),
        ("attention.head_count", c.n_head, 64),
        ("kda.head_dim", c.kda_head_dim, 128),
        ("ssm.conv_kernel", c.kda_conv_kernel, 4),
        ("attention.q_lora_rank", c.q_lora_rank, 1536),
        ("attention.kv_lora_rank", c.kv_lora_rank, 512),
        ("attention.key_length_mla", c.qk_head_dim(), 192),
        ("rope.dimension_count", c.qk_rope_head_dim, 64),
        ("attention.value_length_mla", c.v_head_dim, 128),
        (
            "attention.key_length",
            g.get_arch_usize("attention.key_length").unwrap_or(0),
            576,
        ),
        ("attention.indexer.kpool", c.indexer_kpool, 4),
        ("attention.indexer.head_count", c.indexer_n_head, 32),
        ("attention.indexer.key_length", c.indexer_head_dim, 128),
        ("attention.indexer.top_k", c.indexer_top_k, 2048),
        ("expert_count", c.n_expert, 512),
        ("expert_used_count", c.n_used, 8),
        ("expert_shared_count", c.n_expert_shared, 1),
        ("expert_feed_forward_length", c.n_ff_exp, 1280),
        ("expert_shared_feed_forward_length", c.n_ff_shexp, 1280),
        ("feed_forward_length", c.n_ff_dense, 10240),
        ("leading_dense_block_count", c.leading_dense, 4),
        ("expert_group_count", c.n_group, 8),
        ("expert_group_used_count", c.topk_group, 4),
    ];
    for (key, actual, expected) in usize_expected {
        if actual != expected {
            return Err(format!(
                "unsupported Ling 3.3 Flash schema: bailingmoe3.{key}={actual}, expected {expected}"
            ));
        }
    }
    let float_expected = [
        ("attention.layer_norm_rms_epsilon", c.rms_eps, 1e-6),
        ("attention.layer_norm_epsilon", c.norm_eps, 1e-6),
        ("rope.freq_base", c.rope_base, 20_000_000.0),
        ("kda.gate_lower_bound", c.kda_gate_lower_bound, -5.0),
        ("expert_weights_scale", c.expert_scale, 2.5),
    ];
    for (key, actual, expected) in float_expected {
        if (actual - expected).abs() > 1e-12 {
            return Err(format!(
                "unsupported Ling 3.3 Flash schema: bailingmoe3.{key}={actual}, expected {expected}"
            ));
        }
    }
    if !c.kda_safe_gate || !c.expert_norm {
        return Err("unsupported Ling 3.3 Flash schema: safe KDA gate and normalized top-k weights are required".into());
    }
    if c.rope_sections != [8, 12, 12, 0] {
        return Err(format!(
            "unsupported Ling 3.3 Flash M-RoPE sections {:?}; expected [8,12,12,0]",
            c.rope_sections
        ));
    }
    if g.get_arch_usize("expert_gating_func") != Some(2) {
        return Err("unsupported Ling router: expert_gating_func must be sigmoid (2)".into());
    }
    if g.get_arch_bool("attention.indexer.kpool_select_tail") != Some(true) {
        return Err("unsupported Ling CSA schema: indexer.kpool_select_tail must be true".into());
    }
    if g.get_arch_usize("rope.scaling_type").unwrap_or(0) != 0
        || g.get_arch_f32("rope.scaling_factor").unwrap_or(1.0) != 1.0
        || g.get_arch_f32("rope.attention_factor").unwrap_or(1.0) != 1.0
    {
        return Err("unsupported Ling RoPE scaling: this source-derived runner accepts only unscaled primary VL RoPE".into());
    }
    if c.csa_threshold != 2052 || c.indexer_top_k % c.indexer_kpool != 0 {
        return Err(format!(
            "invalid Ling CSA threshold/metadata: threshold={}, top_k={}, kpool={}",
            c.csa_threshold, c.indexer_top_k, c.indexer_kpool
        ));
    }
    for (i, kind) in c.layer_kind.iter().enumerate() {
        let expected = if i % 8 == 7 {
            LayerKind::Mla
        } else {
            LayerKind::Kda
        };
        if *kind != expected {
            return Err(format!(
                "unsupported Ling layer topology at layer {i}: {:?}, expected {:?}",
                kind, expected
            ));
        }
    }
    for (i, (&routed, &shared)) in c
        .swiglu_clamp_exp
        .iter()
        .zip(&c.swiglu_clamp_shexp)
        .enumerate()
    {
        let expected = if i >= 64 { 10.0 } else { 0.0 };
        if routed != expected || shared != expected {
            return Err(format!("unsupported Ling SwiGLU clamp at layer {i}: routed={routed}, shared={shared}, expected {expected}"));
        }
    }

    expect_dims(g, "token_embd.weight", &[4096, c.vocab])?;
    expect_dims(g, "output_norm.weight", &[4096])?;
    if g.tensor("output.weight").is_some() {
        expect_dims(g, "output.weight", &[4096, c.vocab])?;
    }
    for (i, kind) in c.layer_kind.iter().enumerate() {
        let p = |suffix: &str| format!("blk.{i}.{suffix}");
        expect_dims(g, &p("attn_norm.weight"), &[4096])?;
        expect_dims(g, &p("ffn_norm.weight"), &[4096])?;
        match kind {
            LayerKind::Kda => {
                for name in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "ssm_f_a.weight",
                    "ssm_g_a.weight",
                ] {
                    expect_dims(g, &p(name), &[4096, 8192])?;
                }
                expect_dims(g, &p("attn_output.weight"), &[8192, 4096])?;
                expect_dims(g, &p("ssm_beta.weight"), &[4096, 64])?;
                // Public schema: blk.N.ssm_a (NO .weight suffix), [1, heads].
                expect_dims(g, &p("ssm_a"), &[1, 64])?;
                expect_dims(g, &p("ssm_dt.bias"), &[8192])?;
                expect_dims(g, &p("ssm_norm.weight"), &[128])?;
                for name in [
                    "ssm_conv1d_q.weight",
                    "ssm_conv1d_k.weight",
                    "ssm_conv1d_v.weight",
                ] {
                    expect_dims(g, &p(name), &[4, 1, 8192, 1])?;
                }
            }
            LayerKind::Mla => {
                expect_dims(g, &p("attn_q_a.weight"), &[4096, 1536])?;
                expect_dims(g, &p("attn_q_a_norm.weight"), &[1536])?;
                expect_dims(g, &p("attn_q_b.weight"), &[1536, 12288])?;
                expect_dims(g, &p("attn_kv_a_mqa.weight"), &[4096, 576])?;
                expect_dims(g, &p("attn_kv_a_norm.weight"), &[512])?;
                expect_dims(g, &p("attn_k_b.weight"), &[128, 512, 64])?;
                expect_dims(g, &p("attn_v_b.weight"), &[512, 128, 64])?;
                expect_dims(g, &p("attn_gate.weight"), &[4096, 64])?;
                expect_dims(g, &p("attn_output.weight"), &[8192, 4096])?;
                let indexer = [
                    ("indexer.attn_q_b.weight", vec![1536, 4096]),
                    ("indexer.attn_k.weight", vec![4096, 128]),
                    ("indexer.k_norm.weight", vec![128]),
                    ("indexer.k_norm.bias", vec![128]),
                    ("indexer.proj.weight", vec![4096, 32]),
                    ("indexer_compressor_gate.weight", vec![4096, 128]),
                    ("indexer_compressor_ape.weight", vec![128, 4]),
                ];
                for (name, dims) in indexer {
                    let full = p(name);
                    expect_dims(g, &full, &dims)?;
                    if g.require_tensor(&full)?.require_quant()? != QuantType::F32 {
                        return Err(format!("unsupported Ling indexer tensor '{full}': converter schema requires F32"));
                    }
                }
            }
        }
        if i < c.leading_dense {
            expect_dims(g, &p("ffn_gate.weight"), &[4096, 10240])?;
            expect_dims(g, &p("ffn_up.weight"), &[4096, 10240])?;
            expect_dims(g, &p("ffn_down.weight"), &[10240, 4096])?;
        } else {
            expect_dims(g, &p("ffn_gate_inp.weight"), &[4096, 512])?;
            expect_dims(g, &p("exp_probs_b.bias"), &[512])?;
            expect_dims(g, &p("ffn_gate_exps.weight"), &[4096, 1280, 512])?;
            expect_dims(g, &p("ffn_up_exps.weight"), &[4096, 1280, 512])?;
            expect_dims(g, &p("ffn_down_exps.weight"), &[1280, 4096, 512])?;
            expect_dims(g, &p("ffn_gate_shexp.weight"), &[4096, 1280])?;
            expect_dims(g, &p("ffn_up_shexp.weight"), &[4096, 1280])?;
            expect_dims(g, &p("ffn_down_shexp.weight"), &[1280, 4096])?;
        }
    }
    Ok(())
}

/// KDA (recurrent) layer weights + state.
struct KdaLayer<'a> {
    attn_norm: WeightBuf<'a>,
    wq: GpuWeight<'a>,
    wk: GpuWeight<'a>,
    wv: GpuWeight<'a>,
    wo: GpuWeight<'a>,
    conv_w_q: WeightBuf<'a>,
    conv_w_k: WeightBuf<'a>,
    conv_w_v: WeightBuf<'a>,
    ssm_f_a: GpuWeight<'a>,
    ssm_beta: GpuWeight<'a>,
    /// [n_head] — contains `exp(A_log)`, NOT raw `A_log`.
    /// The GGUF converter applies `torch.exp()` to the HF `A_log` parameter before writing.
    /// Runtime formula (bailingmoe3.cpp): `gate = sigmoid(raw * ssm_a) * lower_bound`.
    ssm_a: WeightBuf<'a>,
    ssm_dt_b: WeightBuf<'a>, // [d_inner] dt_bias
    ssm_g_a: GpuWeight<'a>,
    ssm_o_norm: WeightBuf<'a>, // [head_dim]
    conv_state_q: GpuBuf<'a>,
    conv_state_k: GpuBuf<'a>,
    conv_state_v: GpuBuf<'a>,
    ssm_state: GpuBuf<'a>, // [n_head, head_dim, head_dim]
}

/// MLA/CSA (full attention) layer weights + compressed KV cache.
/// Uses the absorbed (latent-space) attention path: the cache stores only
/// [rmsnorm(latent), rope(k_rope)] per position, shared across all heads.
struct MlaLayer<'a> {
    attn_norm: WeightBuf<'a>,
    wq_a: GpuWeight<'a>,
    attn_q_a_norm: WeightBuf<'a>,
    wq_b: GpuWeight<'a>,
    wkv_a_mqa: GpuWeight<'a>,
    attn_kv_a_norm: WeightBuf<'a>,
    // Custom absorbed-projection PTX kernels read canonical f32 elements directly.
    // These detached pack buffers are dequantized by WeightStore, never raw quant pointers.
    wk_b: WeightBuf<'a>,
    wv_b: WeightBuf<'a>,
    wqkv_gate: GpuWeight<'a>,
    wo: GpuWeight<'a>,
    /// Compressed KV cache: [max_ctx, kv_lora_rank + qk_rope_head_dim], f32.
    kv_cache: GpuBuf<'a>,
    /// Whether this layer carries CSA indexer tensors.
    has_indexer: bool,
    // === CSA indexer tensors (F32 per converter tensor_force_quant) ===
    /// indexer.attn_k.weight [n_embd, indexer_head_dim] — raw indexer K projection
    idx_wk: GpuWeight<'a>,
    /// indexer_compressor_gate.weight [n_embd, indexer_head_dim] — pooling gate projection
    idx_wk_gate: GpuWeight<'a>,
    /// indexer_compressor_ape.weight [kpool, indexer_head_dim] — pooling APE bias (f32)
    idx_ape: WeightBuf<'a>,
    /// indexer.k_norm.weight [indexer_head_dim] — LayerNorm weight (f32)
    idx_k_norm_w: WeightBuf<'a>,
    /// indexer.k_norm.bias [indexer_head_dim] — LayerNorm bias (f32)
    idx_k_norm_b: WeightBuf<'a>,
    /// indexer.attn_q_b.weight [q_lora_rank, indexer_n_head * indexer_head_dim] — query proj
    idx_wq_b: GpuWeight<'a>,
    /// indexer.proj.weight [n_embd, indexer_n_head] — per-head score weights
    idx_w_proj: GpuWeight<'a>,
    // === CSA indexer caches (f32) ===
    /// Raw indexer K cache: [max_ctx, indexer_head_dim]
    idx_raw_k: GpuBuf<'a>,
    /// Raw indexer gate cache: [max_ctx, indexer_head_dim]
    idx_raw_gate: GpuBuf<'a>,
    /// Pooled indexer key cache: [max_ctx / kpool, indexer_head_dim]
    idx_pooled: GpuBuf<'a>,
}

enum Mixer<'a> {
    Kda(KdaLayer<'a>),
    Mla(MlaLayer<'a>),
}

struct MoeDiskInfo {
    gate_shard: usize,
    gate_base_off: u64,
    gate_qt: QuantType,
    gate_exp_bytes: usize,
    up_shard: usize,
    up_base_off: u64,
    up_qt: QuantType,
    up_exp_bytes: usize,
    down_shard: usize,
    down_base_off: u64,
    down_qt: QuantType,
    down_exp_bytes: usize,
    up_slot_off: usize,
    down_slot_off: usize,
    exp_ff: usize,
}

enum Ffn<'a> {
    Dense {
        w_gate: GpuWeight<'a>,
        w_up: GpuWeight<'a>,
        w_down: GpuWeight<'a>,
        ff: usize,
    },
    Moe {
        router_gpu: GpuWeight<'a>,
        exp_bias_cpu: HostWeight,
        shexp_gate: GpuWeight<'a>,
        shexp_up: GpuWeight<'a>,
        shexp_down: GpuWeight<'a>,
        disk: MoeDiskInfo,
    },
}

struct BailingLayer<'a> {
    pack: PackKey,
    mixer: Mixer<'a>,
    ffn_norm: WeightBuf<'a>,
    ffn: Ffn<'a>,
}

pub struct BailingMoe3Runner<'a> {
    pub cfg: BailingMoe3Config,
    ctx: &'a CudaContext,
    kernels: &'a GpuKernels<'a>,
    readers: Vec<Arc<DirectFileReader>>,
    emb_info: TensorInfo,
    output_norm: WeightBuf<'a>,
    output: GpuWeight<'a>,
    layers: Vec<BailingLayer<'a>>,
    weights: WeightStore<'a>,
    expert_vram: VramExpertPool<'a>,
    expert_ram: BoundedRamPool,
    // Scratch buffers
    x: GpuBuf<'a>,
    normed: GpuBuf<'a>,
    q_raw: GpuBuf<'a>,
    k_raw: GpuBuf<'a>,
    v_raw: GpuBuf<'a>,
    q_conv: GpuBuf<'a>,
    k_conv: GpuBuf<'a>,
    v_conv: GpuBuf<'a>,
    gate_raw: GpuBuf<'a>,
    gate: GpuBuf<'a>,
    beta: GpuBuf<'a>,
    kda_out: GpuBuf<'a>,
    out_gate: GpuBuf<'a>,
    proj: GpuBuf<'a>,
    ffn_inp: GpuBuf<'a>,
    g_buf: GpuBuf<'a>,
    u_buf: GpuBuf<'a>,
    o_buf: GpuBuf<'a>,
    acc: GpuBuf<'a>,
    shared_out: GpuBuf<'a>,
    logits: GpuBuf<'a>,
    argmax_out: GpuBuf<'a>,
    // MLA scratch buffers
    mla_q_lora: GpuBuf<'a>,   // [q_lora_rank]
    mla_q_full: GpuBuf<'a>,   // [n_head * qk_head_dim]
    mla_q_nope: GpuBuf<'a>,   // [n_head * qk_nope_head_dim]
    mla_q_abs: GpuBuf<'a>,    // [n_head * kv_lora_rank]
    mla_q_eff: GpuBuf<'a>,    // [n_head * (kv_lora_rank + qk_rope_head_dim)]
    mla_kv_all: GpuBuf<'a>,   // [kv_lora_rank + qk_rope_head_dim]
    mla_attn_out: GpuBuf<'a>, // [n_head * kv_lora_rank]
    mla_v_up: GpuBuf<'a>,     // [n_head * v_head_dim]
    mla_gate: GpuBuf<'a>,     // [n_head]
    // CSA indexer scratch buffers
    idx_k: GpuBuf<'a>,        // [indexer_head_dim] current token raw K
    idx_gate: GpuBuf<'a>,     // [indexer_head_dim] current token pooling gate
    idx_query: GpuBuf<'a>,    // [indexer_n_head * indexer_head_dim]
    idx_weights: GpuBuf<'a>,  // [indexer_n_head]
    idx_mask: GpuBuf<'a>,     // [max_ctx] f32 keep/drop mask (0=keep, 1=drop)
    // Host scratch
    router_logits_gpu: GpuBuf<'a>,
    router_logits: Vec<f32>,
    /// Reusable bounded scratch for the host-pack router bias (512 elements in the primary schema).
    router_bias: Vec<f32>,
    emb_raw: Vec<u8>,
    emb_f32: Vec<f32>,
    // CSA host scratch (for CPU top-k selection)
    idx_query_host: Vec<f32>,
    idx_weights_host: Vec<f32>,
    idx_pooled_host: Vec<f32>,
    /// Load-accounted CSA score and sort-order scratch; no per-token O(max_ctx) Vecs.
    idx_scores_host: Vec<f32>,
    idx_order_host: Vec<usize>,
    idx_mask_host: Vec<f32>,
    /// All-ones [n_head] buffer used to compute plain sigmoid via kda_gate_f32
    /// (sigmoid(x * 1) * 1.0 = sigmoid(x)).
    ones_head: GpuBuf<'a>,
    /// Reserved for future MLA KV-cache quantization (cache is currently f32).
    #[allow(dead_code)]
    kv_quant: KvQuant,
    pub total_moe_experts: usize,
    pub vram_preload_experts: usize,
    pub slot_bytes: usize,
    /// MLA layer indices; used to determine whether sparse CSA can activate.
    pub mla_layers_present: Vec<usize>,
}

fn read_expert_blob(
    readers: &[Arc<DirectFileReader>],
    disk: &MoeDiskInfo,
    expert_id: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    let g_off = disk.gate_base_off + (expert_id as u64) * (disk.gate_exp_bytes as u64);
    readers[disk.gate_shard].read_exact_at(g_off, &mut dst[..disk.gate_exp_bytes])?;
    let u_off = disk.up_base_off + (expert_id as u64) * (disk.up_exp_bytes as u64);
    readers[disk.up_shard].read_exact_at(
        u_off,
        &mut dst[disk.up_slot_off..disk.up_slot_off + disk.up_exp_bytes],
    )?;
    let d_off = disk.down_base_off + (expert_id as u64) * (disk.down_exp_bytes as u64);
    readers[disk.down_shard].read_exact_at(
        d_off,
        &mut dst[disk.down_slot_off..disk.down_slot_off + disk.down_exp_bytes],
    )?;
    Ok(())
}

fn checked_product(dims: &[usize], what: &str) -> Result<usize, String> {
    dims.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| format!("{what} element count overflow"))
    })
}

fn f32_bytes(elems: usize, what: &str) -> Result<usize, String> {
    elems
        .checked_mul(4)
        .ok_or_else(|| format!("{what} byte size overflow"))
}

fn alloc_f32<'a>(ctx: &'a CudaContext, elems: usize, what: &str) -> Result<GpuBuf<'a>, String> {
    ctx.alloc(f32_bytes(elems, what)?)
}

fn alloc_f32_product<'a>(
    ctx: &'a CudaContext,
    dims: &[usize],
    what: &str,
) -> Result<GpuBuf<'a>, String> {
    alloc_f32(ctx, checked_product(dims, what)?, what)
}

fn alloc_zeroed_f32_product<'a>(
    ctx: &'a CudaContext,
    dims: &[usize],
    what: &str,
) -> Result<GpuBuf<'a>, String> {
    let buf = alloc_f32_product(ctx, dims, what)?;
    buf.zero()?;
    Ok(buf)
}

fn host_f32_vec(elems: usize, what: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(elems)
        .map_err(|e| format!("{what} host allocation failed: {e}"))?;
    out.resize(elems, 0.0);
    Ok(out)
}

fn host_f32_product(dims: &[usize], what: &str) -> Result<Vec<f32>, String> {
    host_f32_vec(checked_product(dims, what)?, what)
}

fn host_u8_vec(elems: usize, what: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(elems)
        .map_err(|e| format!("{what} host allocation failed: {e}"))?;
    out.resize(elems, 0);
    Ok(out)
}

fn host_usize_vec(elems: usize, what: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(elems)
        .map_err(|e| format!("{what} host allocation failed: {e}"))?;
    out.resize(elems, 0);
    Ok(out)
}

/// Download exactly `elems` f32 values into caller-owned scratch, without a temporary Vec.
fn download_f32_into(
    ctx: &CudaContext,
    src: &GpuBuf<'_>,
    dst: &mut [f32],
    elems: usize,
    what: &str,
) -> Result<(), String> {
    if dst.len() < elems {
        return Err(format!(
            "{what} host scratch has {} elements, need {elems}",
            dst.len()
        ));
    }
    let bytes = f32_bytes(elems, what)?;
    let dst_bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, bytes) };
    ctx.download_sync(dst_bytes, src.ptr)
}

fn align_256(value: usize, what: &str) -> Result<usize, String> {
    value
        .checked_add(255)
        .map(|v| v / 256 * 256)
        .ok_or_else(|| format!("{what} alignment overflow"))
}

fn checked_div_ceil(value: usize, divisor: usize, what: &str) -> Result<usize, String> {
    if divisor == 0 {
        return Err(format!("{what} has a zero divisor"));
    }
    value
        .checked_add(divisor - 1)
        .map(|v| v / divisor)
        .ok_or_else(|| format!("{what} division overflow"))
}

trait LingPackWeight<'a> {
    fn bind_pack(&mut self, base: u64);
    fn bind_stable(&mut self, store: &WeightStore<'a>);
}

impl<'a> LingPackWeight<'a> for WeightBuf<'a> {
    fn bind_pack(&mut self, base: u64) {
        self.bind(base);
    }

    fn bind_stable(&mut self, store: &WeightStore<'a>) {
        store.bind_resident(self);
    }
}

impl<'a> LingPackWeight<'a> for GpuWeight<'a> {
    fn bind_pack(&mut self, base: u64) {
        self.buf.bind(base);
    }

    fn bind_stable(&mut self, store: &WeightStore<'a>) {
        store.bind_resident(&mut self.buf);
    }
}

/// Bind every device pointer owned by a layer pack. Mutable recurrent/KV/indexer state is
/// deliberately excluded: it remains stable VRAM and is never part of the active pack buffer.
fn bind_ling_layer<'a>(
    l: &mut BailingLayer<'a>,
    store: Option<&WeightStore<'a>>,
    base: u64,
) {
    macro_rules! bind {
        ($w:expr) => {
            match store {
                Some(s) => $w.bind_stable(s),
                None => $w.bind_pack(base),
            }
        };
    }

    bind!(l.ffn_norm);
    match &mut l.mixer {
        Mixer::Kda(k) => {
            bind!(k.attn_norm);
            bind!(k.wq);
            bind!(k.wk);
            bind!(k.wv);
            bind!(k.wo);
            bind!(k.conv_w_q);
            bind!(k.conv_w_k);
            bind!(k.conv_w_v);
            bind!(k.ssm_f_a);
            bind!(k.ssm_beta);
            bind!(k.ssm_a);
            bind!(k.ssm_dt_b);
            bind!(k.ssm_g_a);
            bind!(k.ssm_o_norm);
        }
        Mixer::Mla(m) => {
            bind!(m.attn_norm);
            bind!(m.wq_a);
            bind!(m.attn_q_a_norm);
            bind!(m.wq_b);
            bind!(m.wkv_a_mqa);
            bind!(m.attn_kv_a_norm);
            bind!(m.wk_b);
            bind!(m.wv_b);
            bind!(m.wqkv_gate);
            bind!(m.wo);
            bind!(m.idx_wk);
            bind!(m.idx_wk_gate);
            bind!(m.idx_ape);
            bind!(m.idx_k_norm_w);
            bind!(m.idx_k_norm_b);
            bind!(m.idx_wq_b);
            bind!(m.idx_w_proj);
        }
    }
    match &mut l.ffn {
        Ffn::Dense { w_gate, w_up, w_down, .. } => {
            bind!(w_gate);
            bind!(w_up);
            bind!(w_down);
        }
        Ffn::Moe { router_gpu, shexp_gate, shexp_up, shexp_down, .. } => {
            bind!(router_gpu);
            bind!(shexp_gate);
            bind!(shexp_up);
            bind!(shexp_down);
        }
    }
}

impl<'a> Drop for BailingMoe3Runner<'a> {
    fn drop(&mut self) {
        // Runner fields are dropped after this guard. Finish queued compute and DMA before
        // any fixed buffer, graph, pack, or expert-pool allocation can be released.
        self.ctx.sync_before_drop();
    }
}

impl<'a> BailingMoe3Runner<'a> {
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
        let cfg = BailingMoe3Config::from_gguf(gguf, max_ctx)?;
        if cfg.max_ctx == 0 {
            return Err("Ling 3.3 Flash requires a context of at least 1 token".into());
        }
        let kv_quant = kv_quant.effective_for(cfg.kda_head_dim);
        let emb_info = gguf.require_tensor("token_embd.weight")?.clone();
        let emb_rb = emb_info.require_quant()?.row_bytes(cfg.n_embd);

        // Registration is lazy: no trunk/output tensor is uploaded or copied through a
        // whole-tensor host Vec here. The output norm shares the output pack and is rebound
        // before the complete norm/logits block.
        let mut weights = WeightStore::new(ctx, readers.clone())?;
        let output_pack = weights.create_pack("ling output")?;
        let mut output_norm =
            weights.register_f32(output_pack, gguf.require_tensor("output_norm.weight")?)?;
        let out_info = gguf.tensor("output.weight").unwrap_or(&emb_info);
        let mut output = register_tensor_to_gpu(&mut weights, output_pack, out_info)?;

        let d_inner = checked_product(
            &[cfg.kda_head_dim, cfg.n_head],
            "Ling KDA inner width",
        )?;
        let head_dim = cfg.kda_head_dim;
        let n_head = cfg.n_head;
        let d_conv = cfg.kda_conv_kernel;
        let conv_history = d_conv
            .checked_sub(1)
            .ok_or_else(|| "Ling KDA convolution width underflow".to_string())?;
        let qk_total = cfg
            .kv_lora_rank
            .checked_add(cfg.qk_rope_head_dim)
            .ok_or_else(|| "Ling MLA cache width overflow".to_string())?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut mla_layers_present = Vec::new();
        let mut slot_bytes = 0usize;
        let mut total_moe_experts = 0usize;
        let mut max_ff = cfg.n_ff_exp.max(cfg.n_ff_dense).max(cfg.n_ff_shexp).max(1);

        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let pack = weights.create_pack(format!("ling layer {i}"))?;
            let attn_norm =
                weights.register_f32(pack, gguf.require_tensor(&p("attn_norm.weight"))?)?;

            let mixer = match cfg.layer_kind[i] {
                LayerKind::Kda => {
                    // Persistent recurrent state is stable VRAM, allocated before placement.
                    let conv_state_q = alloc_zeroed_f32_product(
                        ctx,
                        &[d_inner, conv_history],
                        "Ling KDA Q convolution state",
                    )?;
                    let conv_state_k = alloc_zeroed_f32_product(
                        ctx,
                        &[d_inner, conv_history],
                        "Ling KDA K convolution state",
                    )?;
                    let conv_state_v = alloc_zeroed_f32_product(
                        ctx,
                        &[d_inner, conv_history],
                        "Ling KDA V convolution state",
                    )?;
                    let ssm_state = alloc_zeroed_f32_product(
                        ctx,
                        &[n_head, head_dim, head_dim],
                        "Ling KDA recurrent state",
                    )?;
                    Mixer::Kda(KdaLayer {
                        attn_norm,
                        wq: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("attn_q.weight"))?,
                        )?,
                        wk: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("attn_k.weight"))?,
                        )?,
                        wv: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("attn_v.weight"))?,
                        )?,
                        wo: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("attn_output.weight"))?,
                        )?,
                        conv_w_q: weights.register_f32(
                            pack,
                            gguf.require_tensor(&p("ssm_conv1d_q.weight"))?,
                        )?,
                        conv_w_k: weights.register_f32(
                            pack,
                            gguf.require_tensor(&p("ssm_conv1d_k.weight"))?,
                        )?,
                        conv_w_v: weights.register_f32(
                            pack,
                            gguf.require_tensor(&p("ssm_conv1d_v.weight"))?,
                        )?,
                        ssm_f_a: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("ssm_f_a.weight"))?,
                        )?,
                        ssm_beta: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("ssm_beta.weight"))?,
                        )?,
                        ssm_a: weights.register_f32(
                            pack,
                            gguf.require_tensor(&p("ssm_a"))?,
                        )?,
                        ssm_dt_b: weights.register_f32(
                            pack,
                            gguf.require_tensor(&p("ssm_dt.bias"))?,
                        )?,
                        ssm_g_a: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("ssm_g_a.weight"))?,
                        )?,
                        ssm_o_norm: weights.register_f32(
                            pack,
                            gguf.require_tensor(&p("ssm_norm.weight"))?,
                        )?,
                        conv_state_q,
                        conv_state_k,
                        conv_state_v,
                        ssm_state,
                    })
                }
                LayerKind::Mla => {
                    mla_layers_present.push(i);
                    let has_indexer = gguf.tensor(&p("indexer.attn_k.weight")).is_some();
                    let kv_cache = alloc_zeroed_f32_product(
                        ctx,
                        &[cfg.max_ctx, qk_total],
                        "Ling MLA compressed KV cache",
                    )?;

                    // Indexer GEMM matrices retain their original raw F32 GGUF representation.
                    // APE/LayerNorm controls are canonical-f32 pack entries. All caches remain
                    // stable mutable GpuBufs outside the WeightStore working pack.
                    let idx_dim = cfg.indexer_head_dim;
                    let kpool = cfg.indexer_kpool.max(1);
                    let pooled_blocks = checked_div_ceil(
                        cfg.max_ctx,
                        kpool,
                        "Ling indexer pooled cache length",
                    )?;
                    let (idx_wk, idx_wk_gate, idx_ape, idx_k_norm_w, idx_k_norm_b, idx_wq_b, idx_w_proj, idx_raw_k, idx_raw_gate, idx_pooled) =
                        if has_indexer {
                            let wk = register_tensor_to_gpu(
                                &mut weights,
                                pack,
                                gguf.require_tensor(&p("indexer.attn_k.weight"))?,
                            )?;
                            let wk_gate = register_tensor_to_gpu(
                                &mut weights,
                                pack,
                                gguf.require_tensor(&p("indexer_compressor_gate.weight"))?,
                            )?;
                            let ape = weights.register_f32(
                                pack,
                                gguf.require_tensor(&p("indexer_compressor_ape.weight"))?,
                            )?;
                            let knw = weights.register_f32(
                                pack,
                                gguf.require_tensor(&p("indexer.k_norm.weight"))?,
                            )?;
                            let knb = weights.register_f32(
                                pack,
                                gguf.require_tensor(&p("indexer.k_norm.bias"))?,
                            )?;
                            let wqb = register_tensor_to_gpu(
                                &mut weights,
                                pack,
                                gguf.require_tensor(&p("indexer.attn_q_b.weight"))?,
                            )?;
                            let wproj = register_tensor_to_gpu(
                                &mut weights,
                                pack,
                                gguf.require_tensor(&p("indexer.proj.weight"))?,
                            )?;
                            let raw_k = alloc_zeroed_f32_product(
                                ctx,
                                &[cfg.max_ctx, idx_dim],
                                "Ling raw indexer K cache",
                            )?;
                            let raw_gate = alloc_zeroed_f32_product(
                                ctx,
                                &[cfg.max_ctx, idx_dim],
                                "Ling raw indexer gate cache",
                            )?;
                            let pooled = alloc_zeroed_f32_product(
                                ctx,
                                &[pooled_blocks, idx_dim],
                                "Ling pooled indexer cache",
                            )?;
                            (wk, wk_gate, ape, knw, knb, wqb, wproj, raw_k, raw_gate, pooled)
                        } else {
                            // Non-indexer MLA layers never consume these values. Owned empty
                            // buffers keep every handle valid without detached dummy pointers.
                            let empty_w = || -> Result<GpuWeight<'a>, String> {
                                Ok(GpuWeight {
                                    buf: WeightBuf::owned(alloc_f32(
                                        ctx,
                                        1,
                                        "Ling dummy indexer weight",
                                    )?),
                                    qt: QuantType::F32,
                                    rows: 1,
                                    cols: 1,
                                })
                            };
                            let empty_packed = || -> Result<WeightBuf<'a>, String> {
                                Ok(WeightBuf::owned(alloc_f32(
                                    ctx,
                                    1,
                                    "Ling dummy indexer control",
                                )?))
                            };
                            let empty_state = || -> Result<GpuBuf<'a>, String> {
                                alloc_f32(ctx, 1, "Ling dummy indexer cache")
                            };
                            (empty_w()?, empty_w()?, empty_packed()?, empty_packed()?, empty_packed()?, empty_w()?, empty_w()?, empty_state()?, empty_state()?, empty_state()?)
                        };

                    Mixer::Mla(MlaLayer {
                        attn_norm,
                        wq_a: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("attn_q_a.weight"))?,
                        )?,
                        attn_q_a_norm: weights.register_f32(
                            pack,
                            gguf.require_tensor(&p("attn_q_a_norm.weight"))?,
                        )?,
                        wq_b: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("attn_q_b.weight"))?,
                        )?,
                        wkv_a_mqa: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("attn_kv_a_mqa.weight"))?,
                        )?,
                        attn_kv_a_norm: weights.register_f32(
                            pack,
                            gguf.require_tensor(&p("attn_kv_a_norm.weight"))?,
                        )?,
                        // Custom PTX consumes canonical f32, never a source-quant pointer/qt pair.
                        wk_b: weights.register_f32(
                            pack,
                            gguf.require_tensor(&p("attn_k_b.weight"))?,
                        )?,
                        wv_b: weights.register_f32(
                            pack,
                            gguf.require_tensor(&p("attn_v_b.weight"))?,
                        )?,
                        wqkv_gate: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("attn_gate.weight"))?,
                        )?,
                        wo: register_tensor_to_gpu(
                            &mut weights,
                            pack,
                            gguf.require_tensor(&p("attn_output.weight"))?,
                        )?,
                        kv_cache,
                        has_indexer,
                        idx_wk,
                        idx_wk_gate,
                        idx_ape,
                        idx_k_norm_w,
                        idx_k_norm_b,
                        idx_wq_b,
                        idx_w_proj,
                        idx_raw_k,
                        idx_raw_gate,
                        idx_pooled,
                    })
                }
            };

            let ffn_norm =
                weights.register_f32(pack, gguf.require_tensor(&p("ffn_norm.weight"))?)?;
            let ffn = if i < cfg.leading_dense {
                let g = register_tensor_to_gpu(
                    &mut weights,
                    pack,
                    gguf.require_tensor(&p("ffn_gate.weight"))?,
                )?;
                let u = register_tensor_to_gpu(
                    &mut weights,
                    pack,
                    gguf.require_tensor(&p("ffn_up.weight"))?,
                )?;
                let d = register_tensor_to_gpu(
                    &mut weights,
                    pack,
                    gguf.require_tensor(&p("ffn_down.weight"))?,
                )?;
                max_ff = max_ff.max(g.rows);
                Ffn::Dense {
                    w_gate: g,
                    w_up: u,
                    w_down: d,
                    ff: cfg.n_ff_dense,
                }
            } else {
                // Routed expert tensors stay exclusively in the established direct-I/O pool.
                let gi = gguf.require_tensor(&p("ffn_gate_exps.weight"))?;
                let ui = gguf.require_tensor(&p("ffn_up_exps.weight"))?;
                let di = gguf.require_tensor(&p("ffn_down_exps.weight"))?;
                let qg = gi.require_quant()?;
                let qu = ui.require_quant()?;
                let qd = di.require_quant()?;
                let bg = checked_product(
                    &[qg.row_bytes(cfg.n_embd), cfg.n_ff_exp],
                    "Ling routed gate expert bytes",
                )?;
                let bu = checked_product(
                    &[qu.row_bytes(cfg.n_embd), cfg.n_ff_exp],
                    "Ling routed up expert bytes",
                )?;
                let bd = checked_product(
                    &[qd.row_bytes(cfg.n_ff_exp), cfg.n_embd],
                    "Ling routed down expert bytes",
                )?;
                let up_off = align_256(bg, "Ling routed up slot offset")?;
                let dn_off = align_256(
                    up_off
                        .checked_add(bu)
                        .ok_or_else(|| "Ling routed down slot offset overflow".to_string())?,
                    "Ling routed down slot offset",
                )?;
                let total_slot = align_256(
                    dn_off
                        .checked_add(bd)
                        .ok_or_else(|| "Ling routed expert slot size overflow".to_string())?,
                    "Ling routed expert slot size",
                )?;
                slot_bytes = slot_bytes.max(total_slot);
                total_moe_experts = total_moe_experts
                    .checked_add(cfg.n_expert)
                    .ok_or_else(|| "Ling routed expert count overflow".to_string())?;

                let host_pack = weights.create_host_pack(format!("ling router bias layer {i}"))?;
                let exp_bias_cpu = weights.register_host_f32(
                    host_pack,
                    gguf.require_tensor(&p("exp_probs_b.bias"))?,
                )?;

                Ffn::Moe {
                    router_gpu: register_tensor_to_gpu(
                        &mut weights,
                        pack,
                        gguf.require_tensor(&p("ffn_gate_inp.weight"))?,
                    )?,
                    exp_bias_cpu,
                    shexp_gate: register_tensor_to_gpu(
                        &mut weights,
                        pack,
                        gguf.require_tensor(&p("ffn_gate_shexp.weight"))?,
                    )?,
                    shexp_up: register_tensor_to_gpu(
                        &mut weights,
                        pack,
                        gguf.require_tensor(&p("ffn_up_shexp.weight"))?,
                    )?,
                    shexp_down: register_tensor_to_gpu(
                        &mut weights,
                        pack,
                        gguf.require_tensor(&p("ffn_down_shexp.weight"))?,
                    )?,
                    disk: MoeDiskInfo {
                        gate_shard: gi.shard_idx,
                        gate_base_off: gi.file_offset,
                        gate_qt: qg,
                        gate_exp_bytes: bg,
                        up_shard: ui.shard_idx,
                        up_base_off: ui.file_offset,
                        up_qt: qu,
                        up_exp_bytes: bu,
                        down_shard: di.shard_idx,
                        down_base_off: di.file_offset,
                        down_qt: qd,
                        down_exp_bytes: bd,
                        up_slot_off: up_off,
                        down_slot_off: dn_off,
                        exp_ff: cfg.n_ff_exp,
                    },
                }
            };

            layers.push(BailingLayer {
                pack,
                mixer,
                ffn_norm,
                ffn,
            });
        }

        // Allocate every fixed GPU/host scratch buffer before reserving the active trunk pack,
        // so mem_info and RSS placement checks include the real persistent footprint.
        let mut ones_host = host_f32_vec(n_head, "Ling ones-head control")?;
        ones_host.fill(1.0);
        let ones_head = ctx.upload_vec_f32(&ones_host)?;
        drop(ones_host);

        let x = alloc_f32_product(ctx, &[cfg.n_embd], "Ling x scratch")?;
        let normed = alloc_f32_product(ctx, &[cfg.n_embd], "Ling normed scratch")?;
        let q_raw = alloc_f32_product(ctx, &[d_inner], "Ling Q scratch")?;
        let k_raw = alloc_f32_product(ctx, &[d_inner], "Ling K scratch")?;
        let v_raw = alloc_f32_product(ctx, &[d_inner], "Ling V scratch")?;
        let q_conv = alloc_f32_product(ctx, &[d_inner], "Ling Q convolution scratch")?;
        let k_conv = alloc_f32_product(ctx, &[d_inner], "Ling K convolution scratch")?;
        let v_conv = alloc_f32_product(ctx, &[d_inner], "Ling V convolution scratch")?;
        let gate_raw = alloc_f32_product(ctx, &[d_inner], "Ling gate scratch")?;
        let gate = alloc_f32_product(ctx, &[d_inner], "Ling KDA gate scratch")?;
        let beta = alloc_f32_product(ctx, &[n_head], "Ling beta scratch")?;
        let kda_out = alloc_f32_product(ctx, &[d_inner], "Ling KDA output scratch")?;
        let out_gate = alloc_f32_product(ctx, &[d_inner], "Ling output gate scratch")?;
        let proj = alloc_f32_product(ctx, &[cfg.n_embd], "Ling projection scratch")?;
        let ffn_inp = alloc_f32_product(ctx, &[cfg.n_embd], "Ling FFN input scratch")?;
        let g_buf = alloc_f32_product(ctx, &[max_ff], "Ling gate FFN scratch")?;
        let u_buf = alloc_f32_product(ctx, &[max_ff], "Ling up FFN scratch")?;
        let o_buf = alloc_f32_product(ctx, &[cfg.n_embd], "Ling expert output scratch")?;
        let acc = alloc_f32_product(ctx, &[cfg.n_embd], "Ling expert accumulator")?;
        let shared_out = alloc_f32_product(ctx, &[cfg.n_embd], "Ling shared output scratch")?;
        let logits = alloc_f32_product(ctx, &[cfg.vocab], "Ling logits scratch")?;
        let argmax_out = alloc_f32(ctx, 1, "Ling argmax scratch")?;
        let router_logits_gpu =
            alloc_f32_product(ctx, &[cfg.n_expert], "Ling router logits GPU scratch")?;

        let mla_q_lora =
            alloc_f32_product(ctx, &[cfg.q_lora_rank.max(1)], "Ling MLA Q LoRA scratch")?;
        let mla_q_full = alloc_f32_product(
            ctx,
            &[cfg.n_head, cfg.qk_head_dim()],
            "Ling MLA full Q scratch",
        )?;
        let mla_q_nope = alloc_f32_product(
            ctx,
            &[cfg.n_head, cfg.qk_nope_head_dim],
            "Ling MLA NoPE Q scratch",
        )?;
        let mla_q_abs = alloc_f32_product(
            ctx,
            &[cfg.n_head, cfg.kv_lora_rank],
            "Ling MLA absorbed Q scratch",
        )?;
        let mla_q_eff = alloc_f32_product(
            ctx,
            &[cfg.n_head, qk_total],
            "Ling MLA effective Q scratch",
        )?;
        let mla_kv_all =
            alloc_f32_product(ctx, &[qk_total], "Ling MLA compressed KV scratch")?;
        let mla_attn_out = alloc_f32_product(
            ctx,
            &[cfg.n_head, cfg.kv_lora_rank],
            "Ling MLA attention output scratch",
        )?;
        let mla_v_up = alloc_f32_product(
            ctx,
            &[cfg.n_head, cfg.v_head_dim],
            "Ling MLA V up-projection scratch",
        )?;
        let mla_gate = alloc_f32_product(ctx, &[cfg.n_head], "Ling MLA head gate scratch")?;

        let idx_k = alloc_f32_product(
            ctx,
            &[cfg.indexer_head_dim.max(1)],
            "Ling indexer K scratch",
        )?;
        let idx_gate = alloc_f32_product(
            ctx,
            &[cfg.indexer_head_dim.max(1)],
            "Ling indexer gate scratch",
        )?;
        let idx_query_elems = checked_product(
            &[cfg.indexer_n_head, cfg.indexer_head_dim],
            "Ling indexer query scratch",
        )?
        .max(1);
        let idx_query = alloc_f32(ctx, idx_query_elems, "Ling indexer query scratch")?;
        let idx_weights = alloc_f32_product(
            ctx,
            &[cfg.indexer_n_head.max(1)],
            "Ling indexer weight scratch",
        )?;
        let idx_mask =
            alloc_f32_product(ctx, &[cfg.max_ctx], "Ling CSA keep/drop mask")?;

        let router_logits = host_f32_vec(cfg.n_expert, "Ling router logits host scratch")?;
        let router_bias = host_f32_vec(cfg.n_expert, "Ling router bias host scratch")?;
        let emb_raw = host_u8_vec(emb_rb, "Ling embedding row scratch")?;
        let emb_f32 = host_f32_vec(cfg.n_embd, "Ling embedding f32 scratch")?;
        let idx_query_host =
            host_f32_vec(idx_query_elems, "Ling indexer query host scratch")?;
        let idx_weights_host = host_f32_vec(
            cfg.indexer_n_head.max(1),
            "Ling indexer weights host scratch",
        )?;
        let pooled_blocks = checked_div_ceil(
            cfg.max_ctx,
            cfg.indexer_kpool.max(1),
            "Ling indexer host pool length",
        )?;
        let idx_pooled_host = host_f32_product(
            &[pooled_blocks, cfg.indexer_head_dim.max(1)],
            "Ling pooled indexer host scratch",
        )?;
        // These context-sized score/order buffers are touched before reservation so the
        // hard RSS cap includes them; active CSA selection reuses them without allocating.
        let idx_scores_host =
            host_f32_vec(pooled_blocks, "Ling CSA block-score host scratch")?;
        let idx_order_host =
            host_usize_vec(pooled_blocks, "Ling CSA sort-order host scratch")?;
        let idx_mask_host = host_f32_vec(cfg.max_ctx, "Ling CSA mask host scratch")?;

        // Reserve the trunk working buffer before the expert arena can consume VRAM. Fixed
        // state/scratch is already allocated and therefore already reflected in available_vram.
        let expert_demand = (total_moe_experts as u64)
            .checked_mul(slot_bytes.max(256) as u64)
            .ok_or_else(|| "Ling routed-expert VRAM demand overflow".to_string())?;
        let trunk_streaming =
            weights.reserve_working_with_demand(vram_budget_bytes, expert_demand)?;
        let mut avail = try_available_vram(ctx, vram_budget_bytes)?;
        if !trunk_streaming {
            avail = avail.saturating_sub(weights.total_bytes());
        }
        let vram_slots = if total_moe_experts == 0 {
            0
        } else {
            ((avail / (slot_bytes.max(256) as u64)) as usize).min(total_moe_experts)
        };
        if total_moe_experts > 0 && vram_slots == 0 {
            return Err(format!(
                "no VRAM remains for one routed-expert slot ({} bytes) after reserving the trunk working set; increase the VRAM budget",
                slot_bytes.max(256)
            ));
        }
        let mut expert_vram = VramExpertPool::new(ctx, vram_slots, slot_bytes.max(256))?;

        let mut preloaded = 0usize;
        'outer: for (li, l) in layers.iter().enumerate() {
            if let Ffn::Moe { ref disk, .. } = l.ffn {
                for e in 0..cfg.n_expert {
                    if preloaded >= vram_slots {
                        break 'outer;
                    }
                    let tot = disk
                        .down_slot_off
                        .checked_add(disk.down_exp_bytes)
                        .ok_or_else(|| "Ling routed expert payload size overflow".to_string())?;
                    expert_vram.insert_with((li as u32, e as u32), tot, false, |dst| {
                        read_expert_blob(&readers, disk, e, dst)
                    })?;
                    preloaded += 1;
                }
            }
        }
        ctx.sync_dma()?;

        weights.finalize(vram_budget_bytes, ram_cap_bytes)?;
        weights.bind_resident(&mut output_norm);
        weights.bind_resident(&mut output.buf);
        for l in &mut layers {
            bind_ling_layer(l, Some(&weights), 0);
        }

        // Trunk pinned packs and expert-pool staging are included in RSS now. Only the
        // remainder, after the shared headroom reserve, is available to routed-expert RAM.
        let ram_cap = if vram_slots >= total_moe_experts {
            0
        } else {
            ram_cap_bytes
                .saturating_sub(lmx_core::try_current_rss_bytes()?)
                .saturating_sub(ram_headroom_bytes(ram_cap_bytes))
        };
        let expert_ram = BoundedRamPool::new(ram_cap);

        Ok(Self {
            x,
            normed,
            q_raw,
            k_raw,
            v_raw,
            q_conv,
            k_conv,
            v_conv,
            gate_raw,
            gate,
            beta,
            kda_out,
            out_gate,
            proj,
            ffn_inp,
            g_buf,
            u_buf,
            o_buf,
            acc,
            shared_out,
            logits,
            argmax_out,
            router_logits_gpu,
            router_logits,
            router_bias,
            emb_raw,
            emb_f32,
            ones_head,
            mla_q_lora,
            mla_q_full,
            mla_q_nope,
            mla_q_abs,
            mla_q_eff,
            mla_kv_all,
            mla_attn_out,
            mla_v_up,
            mla_gate,
            idx_k,
            idx_gate,
            idx_query,
            idx_weights,
            idx_mask,
            idx_query_host,
            idx_weights_host,
            idx_pooled_host,
            idx_scores_host,
            idx_order_host,
            idx_mask_host,
            kv_quant,
            cfg,
            ctx,
            kernels,
            readers,
            emb_info,
            output_norm,
            output,
            layers,
            weights,
            expert_vram,
            expert_ram,
            total_moe_experts,
            vram_preload_experts: preloaded,
            slot_bytes,
            mla_layers_present,
        })
    }

    pub fn reset_state(&self) -> Result<(), String> {
        for l in &self.layers {
            match l.mixer {
                Mixer::Kda(ref k) => {
                    k.conv_state_q.zero()?;
                    k.conv_state_k.zero()?;
                    k.conv_state_v.zero()?;
                    k.ssm_state.zero()?;
                }
                Mixer::Mla(ref m) => {
                    m.kv_cache.zero()?;
                    if m.has_indexer {
                        m.idx_raw_k.zero()?;
                        m.idx_raw_gate.zero()?;
                        m.idx_pooled.zero()?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn vram_pool_stats(&self) -> VramPoolStats {
        self.expert_vram.stats()
    }

    pub fn ram_pool_stats(&self) -> CacheStats {
        self.expert_ram.stats()
    }

    fn resolve_layer(&mut self, index: usize) -> Result<(), String> {
        let key = self.layers[index].pack;
        let base = self.weights.resolve_pack(key)?;
        bind_ling_layer(&mut self.layers[index], None, base);
        Ok(())
    }

    fn resolve_output(&mut self) -> Result<(), String> {
        let key = self
            .output
            .buf
            .pack_key()
            .ok_or_else(|| "Ling output weight is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        self.output_norm.bind(base);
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

    pub fn step(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<(), String> {
        if pos >= self.cfg.max_ctx {
            return Err(format!("context limit {} reached", self.cfg.max_ctx));
        }
        // CSA sparse selection activates at seq_len >= csa_threshold. Below that the
        // indexer returns the full causal mask, so dense attention is exact.
        // Indexer caches are built every token regardless of threshold so the
        // transition at csa_threshold is correct.
        let csa_active = lmx_core::math::csa_is_active(pos + 1, self.cfg.csa_threshold)
            && !self.mla_layers_present.is_empty();

        // Embedding lookup (Direct-NVMe stream).
        let emb_qt = self.emb_info.require_quant()?;
        let rb = emb_qt.row_bytes(self.cfg.n_embd);
        self.readers[self.emb_info.shard_idx].read_exact_at(
            self.emb_info.file_offset + (token_id as u64) * (rb as u64),
            &mut self.emb_raw,
        )?;
        dequantize_row(emb_qt, &self.emb_raw, &mut self.emb_f32);
        let eb = unsafe {
            std::slice::from_raw_parts(self.emb_f32.as_ptr() as *const u8, self.cfg.n_embd * 4)
        };
        self.ctx.upload_sync(self.x.ptr, eb)?;

        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let head_dim = self.cfg.kda_head_dim;
        let d_inner = self.cfg.kda_d_inner();
        let d_conv = self.cfg.kda_conv_kernel;
        let eps = self.cfg.rms_eps;

        for li in 0..self.cfg.n_layer {
            // Resolve and rebind the complete layer before reading any packed norm or weight.
            self.resolve_layer(li)?;
            let l = &self.layers[li];

            // === Mixer ===
            match l.mixer {
                Mixer::Kda(ref k) => {
                    self.kernels.rmsnorm_f32(
                        self.normed.ptr,
                        self.x.ptr,
                        k.attn_norm.ptr,
                        1,
                        n_embd,
                        eps,
                    )?;

                    // Q/K/V projections
                    self.kernels.gemv(
                        k.wq.qt,
                        k.wq.buf.ptr,
                        self.normed.ptr,
                        self.q_raw.ptr,
                        d_inner,
                        n_embd,
                    )?;
                    self.kernels.gemv(
                        k.wk.qt,
                        k.wk.buf.ptr,
                        self.normed.ptr,
                        self.k_raw.ptr,
                        d_inner,
                        n_embd,
                    )?;
                    self.kernels.gemv(
                        k.wv.qt,
                        k.wv.buf.ptr,
                        self.normed.ptr,
                        self.v_raw.ptr,
                        d_inner,
                        n_embd,
                    )?;

                    // Short convolutions (separate per Q/K/V) + SiLU
                    self.kernels.conv1d_silu_step_f32(
                        self.q_conv.ptr,
                        k.conv_state_q.ptr,
                        self.q_raw.ptr,
                        k.conv_w_q.ptr,
                        d_inner,
                        d_conv,
                    )?;
                    self.kernels.conv1d_silu_step_f32(
                        self.k_conv.ptr,
                        k.conv_state_k.ptr,
                        self.k_raw.ptr,
                        k.conv_w_k.ptr,
                        d_inner,
                        d_conv,
                    )?;
                    self.kernels.conv1d_silu_step_f32(
                        self.v_conv.ptr,
                        k.conv_state_v.ptr,
                        self.v_raw.ptr,
                        k.conv_w_v.ptr,
                        d_inner,
                        d_conv,
                    )?;

                    // Per-head L2 norm on Q and K
                    self.kernels
                        .l2norm_heads_f32(self.q_conv.ptr, head_dim, n_head, eps)?;
                    self.kernels
                        .l2norm_heads_f32(self.k_conv.ptr, head_dim, n_head, eps)?;

                    // Forget gate: gate_raw = f_a @ normed + dt_bias
                    self.kernels.gemv(
                        k.ssm_f_a.qt,
                        k.ssm_f_a.buf.ptr,
                        self.normed.ptr,
                        self.gate_raw.ptr,
                        d_inner,
                        n_embd,
                    )?;
                    self.kernels.add_f32(
                        self.gate_raw.ptr,
                        self.gate_raw.ptr,
                        k.ssm_dt_b.ptr,
                        d_inner,
                    )?;
                    // gate = sigmoid(gate_raw * ssm_a) * lower_bound  (per-element)
                    // ssm_a contains exp(A_log) per the GGUF converter (torch.exp applied).
                    self.kernels.kda_gate_f32(
                        self.gate.ptr,
                        self.gate_raw.ptr,
                        k.ssm_a.ptr,
                        self.cfg.kda_gate_lower_bound,
                        head_dim,
                        d_inner,
                    )?;

                    // Beta = sigmoid(beta_proj @ normed)  [n_head]
                    self.kernels.gemv(
                        k.ssm_beta.qt,
                        k.ssm_beta.buf.ptr,
                        self.normed.ptr,
                        self.beta.ptr,
                        n_head,
                        n_embd,
                    )?;
                    // sigmoid(beta) via kda_gate_f32 with a_log=1, lower_bound=1:
                    // sigmoid(beta * 1) * 1.0 = sigmoid(beta).
                    self.kernels.kda_gate_f32(
                        self.beta.ptr,
                        self.beta.ptr,
                        self.ones_head.ptr,
                        1.0,
                        1,
                        n_head,
                    )?;

                    // Recurrent delta update (per-key-dim gate)
                    self.kernels.kda_step_f32(
                        self.kda_out.ptr,
                        k.ssm_state.ptr,
                        self.q_conv.ptr,
                        self.k_conv.ptr,
                        self.v_conv.ptr,
                        self.gate.ptr,
                        self.beta.ptr,
                        head_dim,
                        head_dim,
                        n_head,
                    )?;

                    // Output gate: out_gate = g_a @ normed  [d_inner]
                    self.kernels.gemv(
                        k.ssm_g_a.qt,
                        k.ssm_g_a.buf.ptr,
                        self.normed.ptr,
                        self.out_gate.ptr,
                        d_inner,
                        n_embd,
                    )?;
                    // out = rmsnorm(kda_out per head, ssm_o_norm) * sigmoid(out_gate)
                    self.kernels.gdn_gated_rms_sigmoid_f32(
                        self.kda_out.ptr,
                        self.kda_out.ptr,
                        self.out_gate.ptr,
                        k.ssm_o_norm.ptr,
                        head_dim,
                        n_head,
                        eps,
                    )?;
                    // proj = wo @ kda_out
                    self.kernels.gemv(
                        k.wo.qt,
                        k.wo.buf.ptr,
                        self.kda_out.ptr,
                        self.proj.ptr,
                        n_embd,
                        d_inner,
                    )?;
                }
                Mixer::Mla(ref m) => {
                    let n_head = self.cfg.n_head;
                    let qk_nope = self.cfg.qk_nope_head_dim;
                    let qk_rope = self.cfg.qk_rope_head_dim;
                    let qk_head = self.cfg.qk_head_dim();
                    let kv_lora = self.cfg.kv_lora_rank;
                    let v_dim = self.cfg.v_head_dim;
                    let qk_total = kv_lora + qk_rope;
                    let eps = self.cfg.rms_eps;
                    let rope_base = self.cfg.rope_base;
                    // Attention scale: 1/sqrt(qk_head_dim) per the reference implementation.
                    let kq_scale = 1.0 / (qk_head as f32).sqrt();

                    // 1. Input RMSNorm
                    self.kernels.rmsnorm_f32(
                        self.normed.ptr,
                        self.x.ptr,
                        m.attn_norm.ptr,
                        1,
                        n_embd,
                        eps,
                    )?;

                    // 2. Q LoRA: q_lora = rmsnorm(wq_a @ normed, attn_q_a_norm)
                    self.kernels.gemv(
                        m.wq_a.qt,
                        m.wq_a.buf.ptr,
                        self.normed.ptr,
                        self.mla_q_lora.ptr,
                        self.cfg.q_lora_rank,
                        n_embd,
                    )?;
                    self.kernels.rmsnorm_f32(
                        self.mla_q_lora.ptr,
                        self.mla_q_lora.ptr,
                        m.attn_q_a_norm.ptr,
                        1,
                        self.cfg.q_lora_rank,
                        eps,
                    )?;

                    // 3. q_full = wq_b @ q_lora  [n_head * qk_head_dim]
                    self.kernels.gemv(
                        m.wq_b.qt,
                        m.wq_b.buf.ptr,
                        self.mla_q_lora.ptr,
                        self.mla_q_full.ptr,
                        n_head * qk_head,
                        self.cfg.q_lora_rank,
                    )?;

                    // 4. RoPE on trailing qk_rope dims of each head.
                    // The GGUF converter (_permute_mla_rope_if_needed) permutes the trailing
                    // RoPE channels of q_b_proj and kv_a_proj_with_mqa from HF interleaved
                    // layout to NeoX split-half ordering. The runtime must therefore apply
                    // NeoX RoPE (neox=true), matching llama.cpp's M-RoPE path.
                    self.kernels.mla_rope_trailing_f32(
                        self.mla_q_full.ptr,
                        qk_head,
                        n_head,
                        pos,
                        qk_rope,
                        rope_base,
                        true, // neox=true: converter permuted GGUF weights to NeoX split-half
                    )?;

                    // 5. Extract NoPE channels → q_nope [n_head * qk_nope]
                    self.kernels.mla_extract_nope_f32(
                        self.mla_q_nope.ptr,
                        self.mla_q_full.ptr,
                        n_head,
                        qk_nope,
                        qk_head,
                    )?;

                    // 6. Absorb Q nope into latent space → q_abs [n_head * kv_lora]
                    self.kernels.mla_q_absorb_f32(
                        self.mla_q_abs.ptr,
                        self.mla_q_nope.ptr,
                        m.wk_b.ptr,
                        n_head,
                        qk_nope,
                        kv_lora,
                    )?;

                    // 7. Build Q_eff = [q_abs, q_rope] → [n_head * qk_total]
                    self.kernels.mla_build_q_eff_f32(
                        self.mla_q_eff.ptr,
                        self.mla_q_abs.ptr,
                        self.mla_q_full.ptr,
                        n_head,
                        kv_lora,
                        qk_nope,
                        qk_head,
                    )?;

                    // 8. KV compression: kv_all = wkv_a_mqa @ normed  [kv_lora + qk_rope]
                    self.kernels.gemv(
                        m.wkv_a_mqa.qt,
                        m.wkv_a_mqa.buf.ptr,
                        self.normed.ptr,
                        self.mla_kv_all.ptr,
                        qk_total,
                        n_embd,
                    )?;

                    // 9. Fused: RMSNorm(latent) + RoPE(k_rope) + store to cache row `pos`
                    self.kernels.mla_store_cache_f32(
                        m.kv_cache.ptr,
                        self.mla_kv_all.ptr,
                        m.attn_kv_a_norm.ptr,
                        pos,
                        kv_lora,
                        qk_rope,
                        self.cfg.max_ctx,
                        eps,
                        pos,
                        rope_base,
                    )?;

                    // === CSA indexer: build caches every token, select at threshold ===
                    if m.has_indexer {
                        let idx_dim = self.cfg.indexer_head_dim;
                        let idx_heads = self.cfg.indexer_n_head;
                        let kpool = self.cfg.indexer_kpool.max(1);
                        let rotary_dim = qk_rope; // indexer uses leading qk_rope_head_dim channels

                        // a. Indexer K = idx_wk @ normed → [idx_dim]
                        self.kernels.gemv(
                            m.idx_wk.qt, m.idx_wk.buf.ptr, self.normed.ptr,
                            self.idx_k.ptr, idx_dim, n_embd,
                        )?;
                        // b. Indexer gate = idx_wk_gate @ normed → [idx_dim]
                        self.kernels.gemv(
                            m.idx_wk_gate.qt, m.idx_wk_gate.buf.ptr, self.normed.ptr,
                            self.idx_gate.ptr, idx_dim, n_embd,
                        )?;
                        // c. Store raw K and gate to caches at position pos
                        self.kernels.indexer_store_f32(
                            m.idx_raw_k.ptr, m.idx_raw_gate.ptr,
                            self.idx_k.ptr, self.idx_gate.ptr,
                            pos, idx_dim, self.cfg.max_ctx,
                        )?;
                        // d. On complete block: compute pooled key
                        if (pos + 1) % kpool == 0 {
                            let block_idx = pos / kpool;
                            let rope_pos = block_idx * kpool; // first token of block
                            self.kernels.indexer_pool_f32(
                                m.idx_pooled.ptr, m.idx_raw_k.ptr, m.idx_raw_gate.ptr,
                                m.idx_ape.ptr, m.idx_k_norm_w.ptr, m.idx_k_norm_b.ptr,
                                block_idx, kpool, idx_dim, rotary_dim,
                                self.cfg.max_ctx, self.cfg.norm_eps, rope_pos, rope_base,
                            )?;
                        }
                        // Below the threshold the reference returns the full causal mask
                        // before computing indexer queries/weights. Raw K/gate and pooled
                        // blocks are still built above so the transition is exact.
                        if csa_active {
                            // e. Indexer query = idx_wq_b @ q_lora → [idx_heads * idx_dim]
                            self.kernels.gemv(
                                m.idx_wq_b.qt, m.idx_wq_b.buf.ptr, self.mla_q_lora.ptr,
                                self.idx_query.ptr, idx_heads * idx_dim, self.cfg.q_lora_rank,
                            )?;
                            // f. RoPE on LEADING rotary_dim channels, interleaved
                            self.kernels.rope_f32(
                                self.idx_query.ptr, idx_dim, idx_heads, pos, rotary_dim,
                                rope_base, false, // indexer_rope_interleave=true
                            )?;
                            // g. Indexer weights = idx_w_proj @ normed → [idx_heads]
                            self.kernels.gemv(
                                m.idx_w_proj.qt, m.idx_w_proj.buf.ptr, self.normed.ptr,
                                self.idx_weights.ptr, idx_heads, n_embd,
                            )?;

                            // h. CPU top-k selection + keep/drop mask build
                            let seq_len = pos + 1;
                            let n_complete = seq_len / kpool;
                            let top_k_blocks = self.cfg.indexer_top_k / kpool;

                            // Download directly into load-accounted host scratch. No
                            // query/pooled/mask temporary Vec is created at long context.
                            let query_len = checked_product(
                                &[idx_heads, idx_dim],
                                "Ling indexer query download",
                            )?;
                            let pooled_len = checked_product(
                                &[n_complete, idx_dim],
                                "Ling pooled indexer download",
                            )?;
                            download_f32_into(
                                self.ctx,
                                &self.idx_query,
                                &mut self.idx_query_host,
                                query_len,
                                "Ling indexer query download",
                            )?;
                            download_f32_into(
                                self.ctx,
                                &self.idx_weights,
                                &mut self.idx_weights_host,
                                idx_heads,
                                "Ling indexer weight download",
                            )?;
                            download_f32_into(
                                self.ctx,
                                &m.idx_pooled,
                                &mut self.idx_pooled_host,
                                pooled_len,
                                "Ling pooled indexer download",
                            )?;
                            if n_complete > self.idx_scores_host.len()
                                || n_complete > self.idx_order_host.len()
                                || seq_len > self.idx_mask_host.len()
                            {
                                return Err("Ling CSA host scratch is smaller than the active sequence".into());
                            }

                            // Compute scores, sort the reusable order prefix, and build the
                            // explicit keep/drop mask entirely in caller-owned scratch.
                            lmx_core::math::csa_block_scores_into(
                                &self.idx_query_host[..query_len],
                                &self.idx_pooled_host[..pooled_len],
                                &self.idx_weights_host[..idx_heads],
                                idx_heads,
                                idx_dim,
                                n_complete,
                                &mut self.idx_scores_host,
                            );
                            lmx_core::math::csa_build_mask_into(
                                &self.idx_scores_host[..n_complete],
                                seq_len,
                                kpool,
                                top_k_blocks,
                                &mut self.idx_mask_host,
                                &mut self.idx_order_host,
                            );
                            // Upload mask to GPU directly from the reusable host slice.
                            let mask_byte_len = f32_bytes(seq_len, "Ling CSA mask upload")?;
                            let mask_bytes = unsafe {
                                std::slice::from_raw_parts(
                                    self.idx_mask_host.as_ptr() as *const u8,
                                    mask_byte_len,
                                )
                            };
                            self.ctx.upload_sync(self.idx_mask.ptr, mask_bytes)?;
                        }
                    }

                    // 10. Absorbed attention decode over compressed cache → [n_head * kv_lora]
                    // When CSA is active and this layer has an indexer, pass the mask.
                    let attn_mask = if csa_active && m.has_indexer {
                        Some(self.idx_mask.ptr)
                    } else {
                        None
                    };
                    self.kernels.mla_attn_decode_f32(
                        self.mla_attn_out.ptr,
                        self.mla_q_eff.ptr,
                        m.kv_cache.ptr,
                        attn_mask,
                        n_head,
                        qk_total,
                        kv_lora,
                        pos + 1,
                        self.cfg.max_ctx,
                        kq_scale,
                    )?;

                    // 11. V up-projection: wv_b @ attn_out → [n_head * v_dim]
                    self.kernels.mla_v_up_f32(
                        self.mla_v_up.ptr,
                        self.mla_attn_out.ptr,
                        m.wv_b.ptr,
                        n_head,
                        v_dim,
                        kv_lora,
                    )?;

                    // 12. Head-wise output gate: gate = wqkv_gate @ normed → [n_head]
                    self.kernels.gemv(
                        m.wqkv_gate.qt,
                        m.wqkv_gate.buf.ptr,
                        self.normed.ptr,
                        self.mla_gate.ptr,
                        n_head,
                        n_embd,
                    )?;
                    self.kernels.mla_head_gate_f32(
                        self.mla_v_up.ptr,
                        self.mla_v_up.ptr,
                        self.mla_gate.ptr,
                        v_dim,
                        n_head * v_dim,
                    )?;

                    // 13. Output projection: proj = wo @ v_up
                    self.kernels.gemv(
                        m.wo.qt,
                        m.wo.buf.ptr,
                        self.mla_v_up.ptr,
                        self.proj.ptr,
                        n_embd,
                        n_head * v_dim,
                    )?;
                }
            }

            // Residual: ffn_inp = x + proj
            self.kernels
                .add_f32(self.ffn_inp.ptr, self.x.ptr, self.proj.ptr, n_embd)?;

            // === FFN ===
            match l.ffn {
                Ffn::Dense {
                    ref w_gate,
                    ref w_up,
                    ref w_down,
                    ff,
                } => {
                    self.kernels.rmsnorm_f32(
                        self.normed.ptr,
                        self.ffn_inp.ptr,
                        l.ffn_norm.ptr,
                        1,
                        n_embd,
                        eps,
                    )?;
                    self.kernels.gemv(
                        w_gate.qt,
                        w_gate.buf.ptr,
                        self.normed.ptr,
                        self.g_buf.ptr,
                        ff,
                        n_embd,
                    )?;
                    self.kernels.gemv(
                        w_up.qt,
                        w_up.buf.ptr,
                        self.normed.ptr,
                        self.u_buf.ptr,
                        ff,
                        n_embd,
                    )?;
                    self.kernels.silu_mul_f32(
                        self.g_buf.ptr,
                        self.g_buf.ptr,
                        self.u_buf.ptr,
                        ff,
                    )?;
                    self.kernels.gemv(
                        w_down.qt,
                        w_down.buf.ptr,
                        self.g_buf.ptr,
                        self.proj.ptr,
                        n_embd,
                        ff,
                    )?;
                    self.kernels
                        .add_f32(self.x.ptr, self.ffn_inp.ptr, self.proj.ptr, n_embd)?;
                }
                Ffn::Moe {
                    ref router_gpu,
                    ref exp_bias_cpu,
                    ref shexp_gate,
                    ref shexp_up,
                    ref shexp_down,
                    ref disk,
                } => {
                    self.kernels.rmsnorm_f32(
                        self.normed.ptr,
                        self.ffn_inp.ptr,
                        l.ffn_norm.ptr,
                        1,
                        n_embd,
                        eps,
                    )?;
                    // Router logits on GPU, download n_expert floats.
                    self.kernels.gemv(
                        router_gpu.qt,
                        router_gpu.buf.ptr,
                        self.normed.ptr,
                        self.router_logits_gpu.ptr,
                        self.cfg.n_expert,
                        n_embd,
                    )?;
                    let rl_bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.router_logits.as_mut_ptr() as *mut u8,
                            self.cfg.n_expert * 4,
                        )
                    };
                    self.ctx
                        .download_sync(rl_bytes, self.router_logits_gpu.ptr)?;
                    // The bias is host-pack metadata, not a resident whole-tensor Vec. Fill the
                    // reusable bounded scratch immediately before selection-only routing.
                    let bias = exp_bias_cpu.clone();
                    if bias.elems() != self.cfg.n_expert {
                        return Err(format!(
                            "Ling router bias has {} elements, expected {}",
                            bias.elems(),
                            self.cfg.n_expert
                        ));
                    }
                    let mut bias_offset = 0usize;
                    for dst in self.router_bias.chunks_mut(HOST_READ_ELEMS) {
                        self.weights.read_host(&bias, bias_offset, dst)?;
                        bias_offset += dst.len();
                    }
                    let sel = route_topk_group_limited(
                        &self.router_logits,
                        Some(self.router_bias.as_slice()),
                        self.cfg.n_used,
                        self.cfg.n_group,
                        self.cfg.topk_group,
                        self.cfg.expert_scale,
                    );

                    // Shared expert
                    let sff = shexp_gate.rows;
                    self.kernels.gemv(
                        shexp_gate.qt,
                        shexp_gate.buf.ptr,
                        self.normed.ptr,
                        self.g_buf.ptr,
                        sff,
                        n_embd,
                    )?;
                    self.kernels.gemv(
                        shexp_up.qt,
                        shexp_up.buf.ptr,
                        self.normed.ptr,
                        self.u_buf.ptr,
                        sff,
                        n_embd,
                    )?;
                    // Shared expert SwiGLU with per-layer clamp (swiglu_clamp_shexp[li]).
                    // Reference: gate=silu(g); gate=min(gate,limit); up=clamp(up,-limit,+limit).
                    let shexp_clamp = self.cfg.swiglu_clamp_shexp.get(li).copied().unwrap_or(0.0);
                    self.kernels.silu_mul_clamp_f32(
                        self.g_buf.ptr,
                        self.g_buf.ptr,
                        self.u_buf.ptr,
                        shexp_clamp,
                        sff,
                    )?;
                    self.kernels.gemv(
                        shexp_down.qt,
                        shexp_down.buf.ptr,
                        self.g_buf.ptr,
                        self.shared_out.ptr,
                        n_embd,
                        sff,
                    )?;

                    // Routed experts
                    self.acc.zero_async()?;
                    let tot = disk.down_slot_off + disk.down_exp_bytes;
                    for (eid, w) in sel {
                        let key = (li as u32, eid as u32);
                        let ptr = if let Some(p) = self.expert_vram.lookup(key) {
                            p
                        } else {
                            let ck = CacheKey {
                                layer: li as u32,
                                id: eid as u32,
                            };
                            if let Some(cached) = self.expert_ram.get(ck) {
                                self.expert_vram.insert_bytes(key, cached, false, true)?
                            } else if self.expert_ram.can_insert(ck, tot) {
                                let mut host = vec![0u8; tot];
                                read_expert_blob(&self.readers, disk, eid, &mut host)?;
                                let p = self.expert_vram.insert_bytes(key, &host, false, true)?;
                                self.expert_ram.insert(ck, host);
                                p
                            } else {
                                self.expert_vram.insert_with(key, tot, false, |dst| {
                                    read_expert_blob(&self.readers, disk, eid, dst)
                                })?
                            }
                        };
                        let g_ptr = ptr;
                        let u_ptr = ptr + disk.up_slot_off as u64;
                        let d_ptr = ptr + disk.down_slot_off as u64;
                        self.kernels.gemv(
                            disk.gate_qt,
                            g_ptr,
                            self.normed.ptr,
                            self.g_buf.ptr,
                            disk.exp_ff,
                            n_embd,
                        )?;
                        self.kernels.gemv(
                            disk.up_qt,
                            u_ptr,
                            self.normed.ptr,
                            self.u_buf.ptr,
                            disk.exp_ff,
                            n_embd,
                        )?;
                        // Routed expert SwiGLU with per-layer clamp (swiglu_clamp_exp[li]).
                        let exp_clamp = self.cfg.swiglu_clamp_exp.get(li).copied().unwrap_or(0.0);
                        self.kernels.silu_mul_clamp_f32(
                            self.g_buf.ptr,
                            self.g_buf.ptr,
                            self.u_buf.ptr,
                            exp_clamp,
                            disk.exp_ff,
                        )?;
                        self.kernels.gemv(
                            disk.down_qt,
                            d_ptr,
                            self.g_buf.ptr,
                            self.o_buf.ptr,
                            n_embd,
                            disk.exp_ff,
                        )?;
                        self.kernels.axpy_f32(
                            self.acc.ptr,
                            self.acc.ptr,
                            self.o_buf.ptr,
                            w,
                            n_embd,
                        )?;
                    }
                    // x = ffn_inp + acc + shared_out
                    self.kernels.add_f32(
                        self.acc.ptr,
                        self.acc.ptr,
                        self.shared_out.ptr,
                        n_embd,
                    )?;
                    self.kernels
                        .add_f32(self.x.ptr, self.ffn_inp.ptr, self.acc.ptr, n_embd)?;
                }
            }
        }

        if compute_logits {
            // The output norm and matrix share one pack; resolve before the entire output block.
            self.resolve_output()?;
            self.kernels.rmsnorm_f32(
                self.normed.ptr,
                self.x.ptr,
                self.output_norm.ptr,
                1,
                n_embd,
                eps,
            )?;
            self.kernels.gemv(
                self.output.qt,
                self.output.buf.ptr,
                self.normed.ptr,
                self.logits.ptr,
                self.cfg.vocab,
                n_embd,
            )?;
        }
        Ok(())
    }

    pub(crate) fn logits_info(&self) -> (u64, usize) {
        (self.logits.ptr, self.cfg.vocab)
    }

    pub fn argmax_gpu(&self) -> Result<u32, String> {
        self.kernels
            .argmax_f32(self.argmax_out.ptr, self.logits.ptr, self.cfg.vocab)?;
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
    fn ling_checked_context_allocations_reject_overflow() {
        assert_eq!(
            checked_product(&[8192, 576], "test KV cache").unwrap(),
            4_718_592
        );
        assert!(checked_product(&[usize::MAX, 2], "test overflow").is_err());
        assert!(f32_bytes(usize::MAX, "test bytes").is_err());
        assert_eq!(checked_div_ceil(2051, 4, "test pool").unwrap(), 513);
        assert_eq!(checked_div_ceil(2052, 4, "test pool").unwrap(), 513);
        assert_eq!(checked_div_ceil(2053, 4, "test pool").unwrap(), 514);
        assert!(checked_div_ceil(usize::MAX, 4, "test overflow").is_err());
        assert!(checked_div_ceil(1, 0, "test zero divisor").is_err());
    }

    #[test]
    fn ling_direct_io_slot_alignment_is_exact_and_checked() {
        assert_eq!(align_256(0, "test slot").unwrap(), 0);
        assert_eq!(align_256(1, "test slot").unwrap(), 256);
        assert_eq!(align_256(256, "test slot").unwrap(), 256);
        assert_eq!(align_256(257, "test slot").unwrap(), 512);
        assert!(align_256(usize::MAX, "test overflow").is_err());
    }

    #[test]
    fn ling_host_scratch_has_a_fixed_reusable_size() {
        let mut scratch = host_f32_vec(512, "test router bias").unwrap();
        assert_eq!(scratch.len(), 512);
        scratch.fill(3.0);
        assert!(scratch.iter().all(|v| *v == 3.0));
        scratch.fill(0.0);
        assert!(scratch.iter().all(|v| *v == 0.0));
        assert!(host_f32_vec(usize::MAX, "test overflow").is_err());
    }
}
