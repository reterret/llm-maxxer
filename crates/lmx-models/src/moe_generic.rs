//! Native generic sparse MoE runner for DeepSeek-style MoE (sigmoid+bias routing & shared experts,
//! standard GQA attention; MLA KV compression planned), Qwen MoE (`qwen2moe` / `qwen3moe`), and Mixtral-style MoE
//! with 3-tier Direct-NVMe SSD streaming.

use crate::dense::{load_tensor_f32_to_gpu, register_tensor_to_gpu, GpuWeight};
use crate::weight_stream::{try_available_vram, ram_headroom_bytes, HostWeight, PlacementReport, WeightStore, WeightStreamStats, HOST_READ_ELEMS};
use lmx_core::math::route_topk;
use lmx_core::quant::dequantize_row;
use lmx_core::{KvQuant, QuantType};
use lmx_cuda::{CudaContext, GpuBuf, GpuKernels, VramExpertPool, VramPoolStats};
use lmx_io::{BoundedRamPool, CacheKey, CacheStats, DirectFileReader, GgufFile, TensorInfo};
use std::sync::Arc;

pub struct GenericMoeConfig {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff_dense: usize,
    pub n_ff_exp: usize,
    pub leading_dense: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub expert_scale: f32,
    pub sigmoid_gate: bool,
    pub norm_topk: bool,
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

impl GenericMoeConfig {
    pub fn from_gguf(g: &GgufFile, max_ctx: usize) -> Result<Self, String> {
        let arch = g.arch().to_string();
        let n_layer = g.get_arch_usize("block_count").ok_or("missing block_count")?;
        let n_embd = g.get_arch_usize("embedding_length").ok_or("missing embedding_length")?;
        let n_ff_dense = g.get_arch_usize("feed_forward_length").unwrap_or(0);
        let n_ff_exp = g.get_arch_usize("expert_feed_forward_length").ok_or("missing expert_feed_forward_length")?;
        let leading_dense = g.get_arch_usize("leading_dense_block_count").unwrap_or(0);
        let n_expert = g.get_arch_usize("expert_count").ok_or("missing expert_count")?;
        let n_used = g.get_arch_usize("expert_used_count").ok_or("missing expert_used_count")?;
        let expert_scale = g.get_arch_f32("expert_weights_scale").unwrap_or(1.0);
        let gating_func = g.get_arch_usize("expert_gating_func").unwrap_or(0);
        let sigmoid_gate = arch == "deepseek2" && gating_func == 2;
        let norm_topk = g.get_arch_bool("expert_weights_norm").unwrap_or(true);
        let n_head = g.get_arch_usize("attention.head_count").ok_or("missing head_count")?;
        let n_kv = g.get_arch_usize("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = g.get_arch_usize("attention.key_length").unwrap_or(n_embd / n_head);
        let n_rot = g.get_arch_usize("rope.dimension_count").unwrap_or(head_dim);
        let vocab = g
            .get_arch_usize("vocab_size")
            .or_else(|| g.tensor("token_embd.weight").map(|t| t.dims[1]))
            .ok_or("missing vocab_size")?;
        let eps = g.get_arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let rope_base = g.get_arch_f32("rope.freq_base").unwrap_or(10000.0);
        let neox_rope = arch.starts_with("qwen") || arch == "deepseek2";

        Ok(Self {
            arch,
            n_layer,
            n_embd,
            n_ff_dense,
            n_ff_exp,
            leading_dense,
            n_expert,
            n_used,
            expert_scale,
            sigmoid_gate,
            norm_topk,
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
}

struct MoeDisk {
    sg: usize, og: u64, qg: QuantType, bg: usize,
    su: usize, ou: u64, qu: QuantType, bu: usize,
    sd: usize, od: u64, qd: QuantType, bd: usize,
    up_off: usize,
    dn_off: usize,
    ff: usize,
}

enum LayerFfn<'a> {
    Dense { g: GpuWeight<'a>, u: GpuWeight<'a>, d: GpuWeight<'a>, ff: usize },
    Moe { router_gpu: GpuWeight<'a>, bias_cpu: Option<HostWeight>, shexp: Option<(GpuWeight<'a>, GpuWeight<'a>, GpuWeight<'a>)>, disk: MoeDisk },
}

struct MoeLayer<'a> {
    attn_norm: GpuBuf<'a>,
    wq: GpuWeight<'a>,
    wk: GpuWeight<'a>,
    wv: GpuWeight<'a>,
    wo: GpuWeight<'a>,
    q_norm: Option<GpuBuf<'a>>,
    k_norm: Option<GpuBuf<'a>>,
    ffn_norm: GpuBuf<'a>,
    ffn: LayerFfn<'a>,
    k_cache: GpuBuf<'a>,
    v_cache: GpuBuf<'a>,
}

fn bind_layer_base(l: &mut MoeLayer<'_>, base: u64) {
    for w in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo] {
        w.buf.bind(base);
    }
    match &mut l.ffn {
        LayerFfn::Dense { g, u, d, .. } => {
            for w in [g, u, d] {
                w.buf.bind(base);
            }
        }
        LayerFfn::Moe { router_gpu, shexp, .. } => {
            router_gpu.buf.bind(base);
            if let Some((g, u, d)) = shexp {
                for w in [g, u, d] {
                    w.buf.bind(base);
                }
            }
        }
    }
}

fn bind_layer_resident<'a>(store: &WeightStore<'a>, l: &mut MoeLayer<'a>) {
    for w in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo] {
        store.bind_resident(&mut w.buf);
    }
    match &mut l.ffn {
        LayerFfn::Dense { g, u, d, .. } => {
            for w in [g, u, d] {
                store.bind_resident(&mut w.buf);
            }
        }
        LayerFfn::Moe { router_gpu, shexp, .. } => {
            store.bind_resident(&mut router_gpu.buf);
            if let Some((g, u, d)) = shexp {
                for w in [g, u, d] {
                    store.bind_resident(&mut w.buf);
                }
            }
        }
    }
}

fn read_exp(readers: &[Arc<DirectFileReader>], d: &MoeDisk, e: usize, dst: &mut [u8]) -> Result<(), String> {
    readers[d.sg].read_exact_at(d.og + (e as u64) * (d.bg as u64), &mut dst[..d.bg])?;
    readers[d.su].read_exact_at(d.ou + (e as u64) * (d.bu as u64), &mut dst[d.up_off..d.up_off + d.bu])?;
    readers[d.sd].read_exact_at(d.od + (e as u64) * (d.bd as u64), &mut dst[d.dn_off..d.dn_off + d.bd])?;
    Ok(())
}

pub struct GenericMoeRunner<'a> {
    pub cfg: GenericMoeConfig,
    ctx: &'a CudaContext,
    kernels: &'a GpuKernels<'a>,
    readers: Vec<Arc<DirectFileReader>>,
    emb_info: TensorInfo,
    output_norm: GpuBuf<'a>,
    output: GpuWeight<'a>,
    layers: Vec<MoeLayer<'a>>,
    expert_vram: VramExpertPool<'a>,
    expert_ram: BoundedRamPool,
    x: GpuBuf<'a>,
    xb: GpuBuf<'a>,
    router_x: GpuBuf<'a>,
    q: GpuBuf<'a>,
    k: GpuBuf<'a>,
    v: GpuBuf<'a>,
    attn_out: GpuBuf<'a>,
    proj: GpuBuf<'a>,
    g_buf: GpuBuf<'a>,
    u_buf: GpuBuf<'a>,
    o_buf: GpuBuf<'a>,
    acc: GpuBuf<'a>,
    logits: GpuBuf<'a>,
    argmax_out: GpuBuf<'a>,
    emb_raw: Vec<u8>,
    emb_f32: Vec<f32>,
    router_logits_gpu: GpuBuf<'a>,
    router_logits: Vec<f32>,
    router_bias: Vec<f32>,
    kv_quant: KvQuant,
    pub total_moe_experts: usize,
    pub vram_preload_experts: usize,
    weights: WeightStore<'a>,
}

impl<'a> Drop for GenericMoeRunner<'a> {
    fn drop(&mut self) {
        // Fields drop after this guard. Finish queued work before any fixed buffer, graph, pack,
        // or expert allocation can be released; WeightStore::drop alone would run too late.
        self.ctx.sync_before_drop();
    }
}

impl<'a> GenericMoeRunner<'a> {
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
        let cfg = GenericMoeConfig::from_gguf(gguf, max_ctx)?;
        let kv_quant = kv_quant.effective_for(cfg.head_dim);
        let emb_info = gguf.require_tensor("token_embd.weight")?.clone();
        let emb_rb = emb_info.require_quant()?.row_bytes(cfg.n_embd);
        let mut weights = WeightStore::new(ctx, readers.clone())?;
        let output_norm = load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor("output_norm.weight")?)?;
        let out_info = gguf.tensor("output.weight").unwrap_or(&emb_info);
        let pack = weights.create_pack("output")?;
        let mut output = register_tensor_to_gpu(&mut weights, pack, out_info)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut slot_bytes = 0usize;
        let mut total_moe_experts = 0usize;
        let mut max_ff = cfg.n_ff_exp.max(cfg.n_ff_dense).max(1);

        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let pack = weights.create_pack(format!("moe layer {i}"))?;
            let ffn = if i < cfg.leading_dense && gguf.tensor(&p("ffn_gate.weight")).is_some() {
                let g = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_gate.weight"))?)?;
                let u = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_up.weight"))?)?;
                let d = register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_down.weight"))?)?;
                let ff = g.rows;
                max_ff = max_ff.max(ff);
                LayerFfn::Dense { g, u, d, ff }
            } else {
                let gi = gguf.require_tensor(&p("ffn_gate_exps.weight"))?;
                let ui = gguf.require_tensor(&p("ffn_up_exps.weight"))?;
                let di = gguf.require_tensor(&p("ffn_down_exps.weight"))?;
                let qg = gi.require_quant()?;
                let qu = ui.require_quant()?;
                let qd = di.require_quant()?;
                let bg = qg.row_bytes(cfg.n_embd) * cfg.n_ff_exp;
                let bu = qu.row_bytes(cfg.n_embd) * cfg.n_ff_exp;
                let bd = qd.row_bytes(cfg.n_ff_exp) * cfg.n_embd;
                let up_off = bg.div_ceil(256) * 256;
                let dn_off = (up_off + bu).div_ceil(256) * 256;
                slot_bytes = slot_bytes.max((dn_off + bd).div_ceil(256) * 256);
                total_moe_experts += cfg.n_expert;

                let shexp = if let (Some(sg), Some(su), Some(sd)) = (gguf.tensor(&p("ffn_gate_shexp.weight")), gguf.tensor(&p("ffn_up_shexp.weight")), gguf.tensor(&p("ffn_down_shexp.weight"))) {
                    let g = register_tensor_to_gpu(&mut weights, pack, sg)?;
                    let u = register_tensor_to_gpu(&mut weights, pack, su)?;
                    let d = register_tensor_to_gpu(&mut weights, pack, sd)?;
                    max_ff = max_ff.max(g.rows);
                    Some((g, u, d))
                } else {
                    None
                };

                let bias_cpu = if let Some(t) = gguf.tensor(&p("exp_probs_b.bias")) {
                    let host_pack = weights.create_host_pack(format!("moe host layer {i}"))?;
                    Some(weights.register_host_f32(host_pack, t)?)
                } else {
                    None
                };

                LayerFfn::Moe {
                    router_gpu: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("ffn_gate_inp.weight"))?)?,
                    bias_cpu,
                    shexp,
                    disk: MoeDisk { sg: gi.shard_idx, og: gi.file_offset, qg, bg, su: ui.shard_idx, ou: ui.file_offset, qu, bu, sd: di.shard_idx, od: di.file_offset, qd, bd, up_off, dn_off, ff: cfg.n_ff_exp },
                }
            };

            let kv_bytes = kv_quant.cache_bytes(cfg.max_ctx, cfg.n_kv, cfg.head_dim);
            layers.push(MoeLayer {
                attn_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("attn_norm.weight"))?)?,
                wq: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_q.weight"))?)?,
                wk: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_k.weight"))?)?,
                wv: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_v.weight"))?)?,
                wo: register_tensor_to_gpu(&mut weights, pack, gguf.require_tensor(&p("attn_output.weight"))?)?,
                q_norm: gguf.tensor(&p("attn_q_norm.weight")).map(|t| load_tensor_f32_to_gpu(ctx, &readers, t)).transpose()?,
                k_norm: gguf.tensor(&p("attn_k_norm.weight")).map(|t| load_tensor_f32_to_gpu(ctx, &readers, t)).transpose()?,
                ffn_norm: load_tensor_f32_to_gpu(ctx, &readers, gguf.require_tensor(&p("ffn_norm.weight"))?)?,
                ffn,
                k_cache: ctx.alloc(kv_bytes)?,
                v_cache: ctx.alloc(kv_bytes)?,
            });
        }

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv * cfg.head_dim;
        // Fixed scratch and host routing/embedding buffers exist before either trunk or expert
        // placement is sized, so both consumers share the same actual budgets.
        let x = ctx.alloc(cfg.n_embd * 4)?;
        let xb = ctx.alloc(cfg.n_embd * 4)?;
        let router_x = ctx.alloc(cfg.n_embd * 4)?;
        let q = ctx.alloc(q_dim * 4)?;
        let k = ctx.alloc(kv_dim * 4)?;
        let v = ctx.alloc(kv_dim * 4)?;
        let attn_out = ctx.alloc(q_dim * 4)?;
        let proj = ctx.alloc(cfg.n_embd * 4)?;
        let g_buf = ctx.alloc(max_ff * 4)?;
        let u_buf = ctx.alloc(max_ff * 4)?;
        let o_buf = ctx.alloc(cfg.n_embd * 4)?;
        let acc = ctx.alloc(cfg.n_embd * 4)?;
        let logits = ctx.alloc(cfg.vocab * 4)?;
        let argmax_out = ctx.alloc(4)?;
        let emb_raw = vec![0u8; emb_rb];
        let emb_f32 = vec![0.0f32; cfg.n_embd];
        let router_logits_gpu = ctx.alloc(cfg.n_expert * 4)?;
        let router_logits = vec![0.0f32; cfg.n_expert];
        let router_bias = vec![0.0f32; cfg.n_expert];

        let expert_demand = (total_moe_experts as u64).saturating_mul(slot_bytes.max(256) as u64);
        let trunk_streaming = weights.reserve_working_with_demand(vram_budget_bytes, expert_demand)?;
        let mut avail = try_available_vram(ctx, vram_budget_bytes)?;
        if !trunk_streaming {
            // No active buffer was needed: keep enough VRAM reserved for every trunk pack while
            // sizing the routed-expert pool.
            avail = avail.saturating_sub(weights.total_bytes());
        }
        let vram_slots = if total_moe_experts == 0 { 0 } else { ((avail / (slot_bytes.max(256) as u64)) as usize).min(total_moe_experts) };
        if total_moe_experts > 0 && vram_slots == 0 {
            return Err(format!("no VRAM remains for one routed-expert slot ({} bytes) after reserving the trunk working set; increase the VRAM budget", slot_bytes.max(256)));
        }
        let mut expert_vram = VramExpertPool::new(ctx, vram_slots, slot_bytes.max(256))?;

        let mut preloaded = 0usize;
        'outer: for (li, l) in layers.iter().enumerate() {
            if let LayerFfn::Moe { ref disk, .. } = l.ffn {
                for e in 0..cfg.n_expert {
                    if preloaded >= vram_slots {
                        break 'outer;
                    }
                    let tot = disk.dn_off + disk.bd;
                    expert_vram.insert_with((li as u32, e as u32), tot, false, |dst| read_exp(&readers, disk, e, dst))?;
                    preloaded += 1;
                }
            }
        }
        ctx.sync_dma()?;

        weights.finalize(vram_budget_bytes, ram_cap_bytes)?;
        weights.bind_resident(&mut output.buf);
        for l in &mut layers {
            bind_layer_resident(&weights, l);
        }
        // Trunk pinned packs are included in RSS now; routed experts only receive the remainder.
        let ram_cap = if vram_slots >= total_moe_experts { 0 } else { ram_cap_bytes.saturating_sub(lmx_core::try_current_rss_bytes()?).saturating_sub(ram_headroom_bytes(ram_cap_bytes)) };
        let expert_ram = BoundedRamPool::new(ram_cap);

        Ok(Self {
            x,
            xb,
            router_x,
            q,
            k,
            v,
            attn_out,
            proj,
            g_buf,
            u_buf,
            o_buf,
            acc,
            logits,
            argmax_out,
            emb_raw,
            emb_f32,
            router_logits_gpu,
            router_logits,
            router_bias,
            kv_quant,
            cfg,
            ctx,
            kernels,
            readers,
            emb_info,
            output_norm,
            output,
            layers,
            expert_vram,
            expert_ram,
            total_moe_experts,
            vram_preload_experts: preloaded,
            weights,
        })
    }

    fn resolve_layer(&mut self, index: usize) -> Result<(), String> {
        let key = self.layers[index].wq.buf.pack_key().ok_or_else(|| "MoE trunk layer is not pack-managed".to_string())?;
        let base = self.weights.resolve_pack(key)?;
        bind_layer_base(&mut self.layers[index], base);
        Ok(())
    }

    fn resolve_output(&mut self) -> Result<(), String> {
        let key = self.output.buf.pack_key().ok_or_else(|| "MoE output weight is not pack-managed".to_string())?;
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
        self.expert_vram.reset_stats();
        self.expert_ram.reset_stats();
    }

    pub fn step(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<(), String> {
        if pos >= self.cfg.max_ctx {
            return Err(format!("context limit {} reached", self.cfg.max_ctx));
        }
        let emb_qt = self.emb_info.require_quant()?;
        let rb = emb_qt.row_bytes(self.cfg.n_embd);
        self.readers[self.emb_info.shard_idx]
            .read_exact_at(self.emb_info.file_offset + (token_id as u64) * (rb as u64), &mut self.emb_raw)?;
        dequantize_row(emb_qt, &self.emb_raw, &mut self.emb_f32);
        let eb = unsafe { std::slice::from_raw_parts(self.emb_f32.as_ptr() as *const u8, self.cfg.n_embd * 4) };
        self.ctx.upload_sync(self.x.ptr, eb)?;

        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv * self.cfg.head_dim;
        let kq_scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
        let ne = self.cfg.n_embd;

        for li in 0..self.cfg.n_layer {
            self.resolve_layer(li)?;
            let l = &self.layers[li];
            let qkv_dp4a = GpuKernels::is_dp4a_supported(l.wq.qt, ne) && GpuKernels::is_dp4a_supported(l.wk.qt, ne) && GpuKernels::is_dp4a_supported(l.wv.qt, ne);
            if qkv_dp4a {
                self.kernels.rmsnorm_quant_q8_32_f32(self.x.ptr, l.attn_norm.ptr, ne, self.cfg.eps)?;
                self.kernels.gemv_prequant(l.wq.qt, l.wq.buf.ptr, self.xb.ptr, self.q.ptr, q_dim, ne)?;
                self.kernels.gemv_prequant(l.wk.qt, l.wk.buf.ptr, self.xb.ptr, self.k.ptr, kv_dim, ne)?;
                self.kernels.gemv_prequant(l.wv.qt, l.wv.buf.ptr, self.xb.ptr, self.v.ptr, kv_dim, ne)?;
            } else {
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.attn_norm.ptr, 1, ne, self.cfg.eps)?;
                if GpuKernels::is_dp4a_supported(l.wq.qt, ne)
                    || GpuKernels::is_dp4a_supported(l.wk.qt, ne)
                    || GpuKernels::is_dp4a_supported(l.wv.qt, ne)
                {
                    self.kernels.quantize_q8_32(self.xb.ptr, ne)?;
                }
                for (w, dst, rows) in [(&l.wq, self.q.ptr, q_dim), (&l.wk, self.k.ptr, kv_dim), (&l.wv, self.v.ptr, kv_dim)] {
                    if GpuKernels::is_dp4a_supported(w.qt, ne) {
                        self.kernels.gemv_prequant(w.qt, w.buf.ptr, self.xb.ptr, dst, rows, ne)?;
                    } else {
                        self.kernels.gemv(w.qt, w.buf.ptr, self.xb.ptr, dst, rows, ne)?;
                    }
                }
            }
            if let Some(ref qn) = l.q_norm {
                self.kernels.rmsnorm_f32(self.q.ptr, self.q.ptr, qn.ptr, self.cfg.n_head, self.cfg.head_dim, self.cfg.eps)?;
            }
            if let Some(ref kn) = l.k_norm {
                self.kernels.rmsnorm_f32(self.k.ptr, self.k.ptr, kn.ptr, self.cfg.n_kv, self.cfg.head_dim, self.cfg.eps)?;
            }
            self.kernels.rope_f32(self.q.ptr, self.cfg.head_dim, self.cfg.n_head, pos, self.cfg.n_rot, self.cfg.rope_base, self.cfg.neox_rope)?;
            self.kernels.rope_f32(self.k.ptr, self.cfg.head_dim, self.cfg.n_kv, pos, self.cfg.n_rot, self.cfg.rope_base, self.cfg.neox_rope)?;
            self.kernels.kv_store_q(self.kv_quant, l.k_cache.ptr, l.v_cache.ptr, self.k.ptr, self.v.ptr, self.cfg.n_kv, self.cfg.head_dim, self.cfg.max_ctx, pos)?;
            self.kernels.attn_decode_q(self.kv_quant, self.attn_out.ptr, self.q.ptr, l.k_cache.ptr, l.v_cache.ptr, self.cfg.n_head, self.cfg.n_kv, self.cfg.head_dim, pos + 1, kq_scale, 0)?;
            self.kernels.gemv(l.wo.qt, l.wo.buf.ptr, self.attn_out.ptr, self.proj.ptr, ne, q_dim)?;
            self.kernels.add_f32(self.x.ptr, self.x.ptr, self.proj.ptr, ne)?;

            match l.ffn {
                LayerFfn::Dense { ref g, ref u, ref d, ff } => {
                    if GpuKernels::is_dp4a_supported(g.qt, ne) && GpuKernels::is_dp4a_supported(u.qt, ne) {
                        self.kernels.rmsnorm_quant_q8_32_f32(self.x.ptr, l.ffn_norm.ptr, ne, self.cfg.eps)?;
                        self.kernels.gemv_prequant(g.qt, g.buf.ptr, self.xb.ptr, self.g_buf.ptr, ff, ne)?;
                        self.kernels.gemv_prequant(u.qt, u.buf.ptr, self.xb.ptr, self.u_buf.ptr, ff, ne)?;
                    } else {
                        self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.ffn_norm.ptr, 1, ne, self.cfg.eps)?;
                        self.kernels.gemv(g.qt, g.buf.ptr, self.xb.ptr, self.g_buf.ptr, ff, ne)?;
                        self.kernels.gemv(u.qt, u.buf.ptr, self.xb.ptr, self.u_buf.ptr, ff, ne)?;
                    }
                    if GpuKernels::is_dp4a_supported(d.qt, ff) {
                        self.kernels.silu_mul_quant_q8_32_f32(self.g_buf.ptr, self.u_buf.ptr, ff)?;
                        self.kernels.gemv_prequant(d.qt, d.buf.ptr, self.g_buf.ptr, self.proj.ptr, ne, ff)?;
                    } else {
                        self.kernels.silu_mul_f32(self.g_buf.ptr, self.g_buf.ptr, self.u_buf.ptr, ff)?;
                        self.kernels.gemv(d.qt, d.buf.ptr, self.g_buf.ptr, self.proj.ptr, ne, ff)?;
                    }
                    self.kernels.add_f32(self.x.ptr, self.x.ptr, self.proj.ptr, ne)?;
                }
                LayerFfn::Moe { ref router_gpu, ref bias_cpu, ref shexp, ref disk } => {
                    self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, l.ffn_norm.ptr, 1, ne, self.cfg.eps)?;
                    // Keep router activation quantization separate from the expert input in `xb`.
                    self.kernels.copy_f32(self.router_x.ptr, self.xb.ptr, ne)?;
                    self.kernels.gemv(router_gpu.qt, router_gpu.buf.ptr, self.router_x.ptr, self.router_logits_gpu.ptr, self.cfg.n_expert, ne)?;
                    let rl_bytes = unsafe { std::slice::from_raw_parts_mut(self.router_logits.as_mut_ptr() as *mut u8, self.cfg.n_expert * 4) };
                    self.ctx.download_sync(rl_bytes, self.router_logits_gpu.ptr)?;
                    let bias = if let Some(ref b) = bias_cpu {
                        if b.elems() != self.cfg.n_expert {
                            return Err(format!("MoE router bias has {} elements, expected {}", b.elems(), self.cfg.n_expert));
                        }
                        let b = b.clone();
                        let mut offset = 0usize;
                        for dst in self.router_bias.chunks_mut(HOST_READ_ELEMS) {
                            self.weights.read_host(&b, offset, dst)?;
                            offset += dst.len();
                        }
                        Some(self.router_bias.as_slice())
                    } else {
                        None
                    };
                    let sel = route_topk(&self.router_logits, bias, false, self.cfg.n_used, self.cfg.sigmoid_gate, self.cfg.norm_topk, self.cfg.expert_scale);

                    // Pre-quantize `xb` ONCE for all routed + shared experts when dp4a is used!
                    let shexp_gu_dp4a = shexp.as_ref().is_some_and(|(sg, su, _)| GpuKernels::is_dp4a_supported(sg.qt, ne) || GpuKernels::is_dp4a_supported(su.qt, ne));
                    let exp_gu_dp4a = GpuKernels::is_dp4a_supported(disk.qg, ne) || GpuKernels::is_dp4a_supported(disk.qu, ne);
                    let exp_d_dp4a = GpuKernels::is_dp4a_supported(disk.qd, disk.ff);
                    if exp_gu_dp4a || shexp_gu_dp4a {
                        self.kernels.quantize_q8_32(self.xb.ptr, ne)?;
                    }
                    let mut q8_xb_valid = exp_gu_dp4a || shexp_gu_dp4a;

                    self.acc.zero_async()?;
                    let tot = disk.dn_off + disk.bd;
                    for (eid, w) in sel {
                        let key = (li as u32, eid as u32);
                        let ptr = if let Some(p) = self.expert_vram.lookup(key) {
                            p
                        } else {
                            let ck = CacheKey { layer: li as u32, id: eid as u32 };
                            if let Some(cached) = self.expert_ram.get(ck) {
                                self.expert_vram.insert_bytes(key, cached, false, true)?
                            } else if self.expert_ram.can_insert(ck, tot) {
                                let mut host = vec![0u8; tot];
                                read_exp(&self.readers, disk, eid, &mut host)?;
                                let p = self.expert_vram.insert_bytes(key, &host, false, true)?;
                                self.expert_ram.insert(ck, host);
                                p
                            } else {
                                // Below the RAM-cache threshold, read Direct-NVMe straight into
                                // pinned DMA staging instead of allocating and copying a host blob.
                                self.expert_vram.insert_with(key, tot, false, |dst| read_exp(&self.readers, disk, eid, dst))?
                            }
                        };
                        if exp_gu_dp4a && !q8_xb_valid {
                            self.kernels.quantize_q8_32(self.xb.ptr, ne)?;
                            q8_xb_valid = true;
                        }
                        if GpuKernels::is_dp4a_supported(disk.qg, ne) {
                            self.kernels.gemv_prequant(disk.qg, ptr, self.xb.ptr, self.g_buf.ptr, disk.ff, ne)?;
                        } else {
                            self.kernels.gemv(disk.qg, ptr, self.xb.ptr, self.g_buf.ptr, disk.ff, ne)?;
                        }
                        if GpuKernels::is_dp4a_supported(disk.qu, ne) {
                            self.kernels.gemv_prequant(disk.qu, ptr + disk.up_off as u64, self.xb.ptr, self.u_buf.ptr, disk.ff, ne)?;
                        } else {
                            self.kernels.gemv(disk.qu, ptr + disk.up_off as u64, self.xb.ptr, self.u_buf.ptr, disk.ff, ne)?;
                        }
                        if exp_d_dp4a {
                            self.kernels.silu_mul_quant_q8_32_f32(self.g_buf.ptr, self.u_buf.ptr, disk.ff)?;
                            q8_xb_valid = false; // shared _q8 buffer overwritten by ff_hid
                            self.kernels.gemv_prequant(disk.qd, ptr + disk.dn_off as u64, self.g_buf.ptr, self.o_buf.ptr, ne, disk.ff)?;
                        } else {
                            self.kernels.silu_mul_f32(self.g_buf.ptr, self.g_buf.ptr, self.u_buf.ptr, disk.ff)?;
                            self.kernels.gemv(disk.qd, ptr + disk.dn_off as u64, self.g_buf.ptr, self.o_buf.ptr, ne, disk.ff)?;
                        }
                        self.kernels.axpy_f32(self.acc.ptr, self.acc.ptr, self.o_buf.ptr, w, ne)?;
                    }
                    if let Some((ref sg, ref su, ref sd)) = shexp {
                        let sff = sg.rows;
                        if shexp_gu_dp4a && !q8_xb_valid {
                            self.kernels.quantize_q8_32(self.xb.ptr, ne)?;
                        }
                        if GpuKernels::is_dp4a_supported(sg.qt, ne) {
                            self.kernels.gemv_prequant(sg.qt, sg.buf.ptr, self.xb.ptr, self.g_buf.ptr, sff, ne)?;
                        } else {
                            self.kernels.gemv(sg.qt, sg.buf.ptr, self.xb.ptr, self.g_buf.ptr, sff, ne)?;
                        }
                        if GpuKernels::is_dp4a_supported(su.qt, ne) {
                            self.kernels.gemv_prequant(su.qt, su.buf.ptr, self.xb.ptr, self.u_buf.ptr, sff, ne)?;
                        } else {
                            self.kernels.gemv(su.qt, su.buf.ptr, self.xb.ptr, self.u_buf.ptr, sff, ne)?;
                        }
                        if GpuKernels::is_dp4a_supported(sd.qt, sff) {
                            self.kernels.silu_mul_quant_q8_32_f32(self.g_buf.ptr, self.u_buf.ptr, sff)?;
                            self.kernels.gemv_prequant(sd.qt, sd.buf.ptr, self.g_buf.ptr, self.o_buf.ptr, ne, sff)?;
                        } else {
                            self.kernels.silu_mul_f32(self.g_buf.ptr, self.g_buf.ptr, self.u_buf.ptr, sff)?;
                            self.kernels.gemv(sd.qt, sd.buf.ptr, self.g_buf.ptr, self.o_buf.ptr, ne, sff)?;
                        }
                        self.kernels.add_f32(self.acc.ptr, self.acc.ptr, self.o_buf.ptr, ne)?;
                    }
                    self.kernels.add_f32(self.x.ptr, self.x.ptr, self.acc.ptr, ne)?;
                }
            }
        }

        if compute_logits {
            self.resolve_output()?;
            if GpuKernels::is_dp4a_supported(self.output.qt, ne) {
                self.kernels.rmsnorm_quant_q8_32_f32(self.x.ptr, self.output_norm.ptr, ne, self.cfg.eps)?;
                self.kernels.gemv_prequant(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.cfg.vocab, ne)?;
            } else {
                self.kernels.rmsnorm_f32(self.xb.ptr, self.x.ptr, self.output_norm.ptr, 1, ne, self.cfg.eps)?;
                self.kernels.gemv(self.output.qt, self.output.buf.ptr, self.xb.ptr, self.logits.ptr, self.cfg.vocab, ne)?;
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
