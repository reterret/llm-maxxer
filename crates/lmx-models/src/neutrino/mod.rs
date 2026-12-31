//! Native Neutrino 2 (`inkling2_loop`) runner.
//!
//! A looped transformer: layers 0..6 run once, layers 6..18 run three times with cross-pass
//! message controls, then layers 18..24 finish. Every layer visit owns its attention cache and
//! convolution history. Weights stay packed in VRAM: NF codes for attention, trellis codes for
//! the experts and part of the output head.

mod weights;

use crate::weight_stream::{try_available_vram, PlacementReport};
use lmx_core::quant::dequantize_row;
use lmx_core::QuantType;
use lmx_cuda::driver::CuDevicePtr;
use lmx_cuda::{CudaContext, CudaGraph, GpuBuf, GpuKernels, NeutrinoKernels, PinnedBuf};
use lmx_io::{DirectFileReader, GgufFile};
use std::sync::Arc;
use weights::*;

const EPS: f32 = 1e-6;
const QK_CLIP: f32 = 22.627_417; // sqrt(512)
const R_CLIP: f32 = 8.0;
const SWA_WINDOW: usize = 1024;
const LOOP_START: usize = 6;
const LOOP_END: usize = 18;
const LOOPS: usize = 3;
const DEPTH_BLOCK: usize = 6;
const MAX_RANK: usize = 64;
const FB: u64 = 4;

/// Scalar scratch buffers reused by every layer visit.
struct Scratch<'a> {
    embd: GpuBuf<'a>,
    cur: GpuBuf<'a>,
    prelude: GpuBuf<'a>,
    /// Depth states: up to four saved blocks plus the current one.
    blocks: GpuBuf<'a>,
    msg_stack: GpuBuf<'a>,
    messages: GpuBuf<'a>,
    inputs: GpuBuf<'a>,
    resid: GpuBuf<'a>,
    rot: GpuBuf<'a>,
    tmp: GpuBuf<'a>,
    q: GpuBuf<'a>,
    k: GpuBuf<'a>,
    v: GpuBuf<'a>,
    gate: GpuBuf<'a>,
    rel: GpuBuf<'a>,
    sinks: GpuBuf<'a>,
    attn_out: GpuBuf<'a>,
    gated: GpuBuf<'a>,
    proj: GpuBuf<'a>,
    dyn_k: GpuBuf<'a>,
    dyn_v: GpuBuf<'a>,
    low: GpuBuf<'a>,
    attn_scores: GpuBuf<'a>,
    ctrl_in: GpuBuf<'a>,
    ctrl_g: GpuBuf<'a>,
    ctrl_gain: GpuBuf<'a>,
    ctrl_forget: GpuBuf<'a>,
    moe_logits: GpuBuf<'a>,
    ids: GpuBuf<'a>,
    expert_w: GpuBuf<'a>,
    gate_up: GpuBuf<'a>,
    act: GpuBuf<'a>,
    down: GpuBuf<'a>,
}

struct Visit<'a> {
    il: usize,
    pass: usize,
    kc: GpuBuf<'a>,
    vc: GpuBuf<'a>,
    hist_k: GpuBuf<'a>,
    hist_v: GpuBuf<'a>,
    hist_attn: GpuBuf<'a>,
    hist_ffn: GpuBuf<'a>,
}

struct Head<'a> {
    res_query: GpuBuf<'a>,
    norm: GpuBuf<'a>,
    rot: Rotation<'a>,
    q4: Nf<'a>,
    q3: Nf<'a>,
    tail: GpuBuf<'a>,
    tail_index: GpuBuf<'a>,
    tail_scale: GpuBuf<'a>,
    tail_codebook: GpuBuf<'a>,
    rest: GpuBuf<'a>,
    pos: GpuBuf<'a>,
    rows: [usize; 4],
}

pub struct NeutrinoRunner<'a> {
    ctx: &'a CudaContext,
    kernels: &'a GpuKernels<'a>,
    n2: NeutrinoKernels<'a>,
    pub max_ctx: usize,
    pub vocab: usize,
    embd_reader: Arc<DirectFileReader>,
    embd_offset: u64,
    embd_qt: QuantType,
    embd_raw: Vec<u8>,
    embd_f32: Vec<f32>,
    embd_norm: GpuBuf<'a>,
    nf_table: GpuBuf<'a>,
    nf_factors: [f32; 3],
    trellis_codebook: GpuBuf<'a>,
    ones: GpuBuf<'a>,
    zero_id: GpuBuf<'a>,
    layers: Vec<Layer<'a>>,
    visits: Vec<Visit<'a>>,
    head: Head<'a>,
    s: Scratch<'a>,
    result: GpuBuf<'a>,
    logits: GpuBuf<'a>,
    argmax_out: GpuBuf<'a>,
    /// `[position: u32, temperature: f32]`, read by the captured graphs.
    state: GpuBuf<'a>,
    pinned: PinnedBuf<'a>,
    use_graphs: bool,
    graph_prefill: Option<CudaGraph<'a>>,
    graph_decode: Option<CudaGraph<'a>>,
    resident_bytes: u64,
    working_bytes: u64,
}

impl<'a> Drop for NeutrinoRunner<'a> {
    fn drop(&mut self) {
        // Finish queued work before any buffer or graph is released.
        self.ctx.sync_before_drop();
    }
}

fn at(buf: &GpuBuf<'_>, elem: usize) -> CuDevicePtr {
    buf.ptr + (elem as u64) * FB
}

fn visit_order() -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = (0..LOOP_START).map(|il| (il, 0)).collect();
    for pass in 0..LOOPS {
        v.extend((LOOP_START..LOOP_END).map(|il| (il, pass)));
    }
    v.extend((LOOP_END..LAYERS).map(|il| (il, 0)));
    v
}

/// Cache slots of one layer: global layers keep the whole context, the others
/// only their attention window.
fn kv_slots(il: usize, max_ctx: usize) -> usize {
    if il % DEPTH_BLOCK == DEPTH_BLOCK - 1 {
        max_ctx
    } else {
        max_ctx.min(SWA_WINDOW)
    }
}

/// Bytes of the F16 key and value caches at `max_ctx` positions, over all visits.
pub fn kv_cache_bytes(max_ctx: usize) -> u64 {
    visit_order().iter().map(|&(il, _)| 2 * kv_slots(il, max_ctx) as u64 * KV as u64 * 2).sum()
}

impl<'a> NeutrinoRunner<'a> {
    pub fn load(ctx: &'a CudaContext, kernels: &'a GpuKernels<'a>, gguf: &GgufFile, readers: Vec<Arc<DirectFileReader>>, max_ctx: usize, vram_budget_bytes: u64) -> Result<Self, String> {
        for (key, want) in [
            ("block_count", LAYERS),
            ("embedding_length", EMBD),
            ("feed_forward_length", FF),
            ("expert_count", EXPERTS),
            ("expert_used_count", ACTIVE),
            ("attention.sliding_window", SWA_WINDOW),
            ("attn_res.block_size", DEPTH_BLOCK),
            ("loop.start", LOOP_START),
            ("loop.end", LOOP_END),
            ("loop.count", LOOPS),
            ("loop.gate_rank", CTRL),
        ] {
            if gguf.get_arch_usize(key) != Some(want) {
                return Err(format!("unsupported inkling2_loop file: {key} must be {want}"));
            }
        }
        let max_ctx = max_ctx.min(gguf.get_arch_usize("context_length").unwrap_or(131072)).max(1);
        let vocab = gguf.require_tensor("output.nf_pos")?.n_elems() as usize;

        let slots = |il: usize| kv_slots(il, max_ctx);
        let order = visit_order();
        let kv_bytes = kv_cache_bytes(max_ctx) as usize;
        let hist_elems = 3 * (2 * KV + 2 * EMBD);
        let working = kv_bytes + order.len() * hist_elems * 4 + HEADS * max_ctx * 4 + vocab * 12 + 2 * 1024 * 1024;
        let weight_bytes: u64 = gguf
            .tensors
            .iter()
            .filter(|t| t.name != "token_embd.weight")
            .map(|t| if matches!(t.quant, Some(QuantType::Q8_0 | QuantType::F16)) { t.n_elems() * 4 } else { t.byte_len })
            .sum();
        let available = try_available_vram(ctx, vram_budget_bytes)?;
        let need = weight_bytes + working as u64;
        if need > available {
            return Err(format!(
                "Neutrino 2 keeps all weights in VRAM and needs {:.1} GB, but only {:.1} GB are available; lower the context size or free GPU memory",
                need as f64 / 1e9,
                available as f64 / 1e9
            ));
        }

        let n2 = NeutrinoKernels::compile(ctx)?;
        let l = Loader { ctx, gguf, readers: readers.clone() };
        let mut layers = Vec::with_capacity(LAYERS);
        for il in 0..LAYERS {
            layers.push(l.layer(il, (LOOP_START..LOOP_END).contains(&il))?);
        }

        let table = gguf.require_tensor("nf_table")?;
        if table.n_elems() != 1347 {
            return Err("unsupported nf_table size".into());
        }
        let mut raw = vec![0u8; 12];
        readers[table.shard_idx].read_exact_at(table.file_offset + 1344 * 4, &mut raw)?;
        let factor = |i: usize| f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
        let nf_factors = [factor(0), factor(1), factor(2)];

        let rows = [32768usize, 65536, 101_696, 58];
        if rows.iter().sum::<usize>() > vocab {
            return Err("output head is larger than the vocabulary".into());
        }
        let head = Head {
            res_query: l.f32("output_res_query.weight", EMBD)?,
            norm: l.f32("output_norm.weight", EMBD)?,
            rot: l.output_rotation()?,
            q4: l.nf("output.nf_q4", rows[0], EMBD)?,
            q3: l.nf("output.nf_q3", rows[1], EMBD)?,
            tail: l.raw("output.nf_tail")?,
            tail_index: l.raw("output.nf_tail_index")?,
            tail_scale: l.f32("output.nf_tail_scale", rows[2])?,
            tail_codebook: l.raw("output.nf_tail_codebook")?,
            rest: l.f32("output.rest", rows[3] * EMBD)?,
            pos: l.raw("output.nf_pos")?,
            rows,
        };

        let embd_t = gguf.require_tensor("token_embd.weight")?;
        let embd_qt = embd_t.require_quant()?;

        let alloc = |n: usize| ctx.alloc(n * 4);
        let s = Scratch {
            embd: alloc(EMBD)?,
            cur: alloc(EMBD)?,
            prelude: alloc(EMBD)?,
            blocks: alloc(5 * EMBD)?,
            msg_stack: alloc(2 * EMBD)?,
            messages: alloc(4 * EMBD)?,
            inputs: alloc(3 * EMBD)?,
            resid: alloc(2 * EMBD)?,
            rot: alloc(ACTIVE * FF)?,
            tmp: alloc(ACTIVE * FF)?,
            q: alloc(QK)?,
            k: alloc(KV)?,
            v: alloc(KV)?,
            gate: alloc(QK)?,
            rel: alloc(HEADS * REL)?,
            sinks: alloc(HEADS)?,
            attn_out: alloc(QK)?,
            gated: alloc(QK)?,
            proj: alloc(EMBD)?,
            dyn_k: alloc(32)?,
            dyn_v: alloc(32)?,
            low: alloc(MAX_RANK)?,
            attn_scores: alloc(HEADS * max_ctx)?,
            ctrl_in: alloc(2 * EMBD)?,
            ctrl_g: alloc(CTRL)?,
            ctrl_gain: alloc(EMBD)?,
            ctrl_forget: alloc(EMBD)?,
            moe_logits: alloc(EXPERTS)?,
            ids: alloc(ACTIVE)?,
            expert_w: alloc(ACTIVE)?,
            gate_up: alloc(ACTIVE * 2 * FF)?,
            act: alloc(ACTIVE * FF)?,
            down: alloc(ACTIVE * EMBD)?,
        };

        let mut visits = Vec::with_capacity(order.len());
        for (il, pass) in order {
            let cache = slots(il) * KV * 2;
            visits.push(Visit {
                il,
                pass,
                kc: ctx.alloc(cache)?,
                vc: ctx.alloc(cache)?,
                hist_k: alloc(3 * KV)?,
                hist_v: alloc(3 * KV)?,
                hist_attn: alloc(3 * EMBD)?,
                hist_ffn: alloc(3 * EMBD)?,
            });
        }

        let mut runner = Self {
            ctx,
            kernels,
            n2,
            max_ctx,
            vocab,
            embd_reader: readers[embd_t.shard_idx].clone(),
            embd_offset: embd_t.file_offset,
            embd_qt,
            embd_raw: vec![0u8; embd_qt.row_bytes(EMBD)],
            embd_f32: vec![0.0f32; EMBD],
            embd_norm: l.f32("token_embd_norm.weight", EMBD)?,
            nf_table: l.raw("nf_table")?,
            nf_factors,
            trellis_codebook: l.raw("trellis_codebook")?,
            ones: ctx.upload_vec_f32(&vec![1.0f32; EMBD])?,
            zero_id: ctx.upload_bytes(&[0u8; 4])?,
            layers,
            visits,
            head,
            s,
            result: alloc(vocab)?,
            logits: alloc(vocab)?,
            argmax_out: ctx.alloc(4)?,
            state: ctx.alloc(8)?,
            pinned: ctx.alloc_pinned(EMBD * 4 + 16)?,
            use_graphs: ctx.supports_graphs() && std::env::var("LMX_NO_GRAPH").is_err(),
            graph_prefill: None,
            graph_decode: None,
            resident_bytes: weight_bytes,
            working_bytes: working as u64,
        };
        runner.reset()?;
        Ok(runner)
    }

    /// Forget the conversation. Convolution histories must be zero before position 0.
    pub fn reset(&mut self) -> Result<(), String> {
        for v in &self.visits {
            for b in [&v.hist_k, &v.hist_v, &v.hist_attn, &v.hist_ffn] {
                b.zero_async()?;
            }
        }
        self.ctx.sync_compute()
    }

    pub fn layers(&self) -> usize {
        LAYERS
    }

    pub fn weight_placement(&self) -> PlacementReport {
        PlacementReport { packs: Vec::new(), vram_bytes: self.resident_bytes, pinned_ram_bytes: 0, ssd_bytes: 0, working_bytes: self.working_bytes, streaming: false }
    }

    fn copy(&self, dst: CuDevicePtr, src: CuDevicePtr) -> Result<(), String> {
        self.n2.sum_slots(dst, src, EMBD, 1)
    }

    fn rms(&self, out: CuDevicePtr, x: CuDevicePtr, w: CuDevicePtr, rows: usize) -> Result<(), String> {
        self.kernels.rmsnorm_f32(out, x, w, rows, EMBD, EPS)
    }

    fn rotate(&self, out: CuDevicePtr, x: CuDevicePtr, r: &Rotation<'a>, batch: usize) -> Result<(), String> {
        self.n2.rotate(out, self.s.tmp.ptr, x, r.sign.ptr, r.q.ptr, r.qn, r.h, batch)
    }

    fn nf(&self, out: CuDevicePtr, w: &Nf<'a>, x: CuDevicePtr) -> Result<(), String> {
        self.n2.nf(out, w.m, x, self.nf_table.ptr, &self.nf_factors)
    }

    fn corr(&self, out: CuDevicePtr, c: &Option<Corr<'a>>, x: CuDevicePtr, rows: usize, cols: usize) -> Result<(), String> {
        let Some(c) = c else { return Ok(()) };
        self.n2.gemv_wide(self.s.low.ptr, c.b.ptr, x, c.rank, cols, false)?;
        self.n2.gemv_tall(out, c.a.ptr, self.s.low.ptr, rows, c.rank, true)
    }

    /// Depth mix of the saved blocks plus `cur` against `queries` query rows.
    fn mix_blocks(&self, out: CuDevicePtr, query: CuDevicePtr, queries: usize, nblocks: usize) -> Result<(), String> {
        let s = &self.s;
        self.copy(at(&s.blocks, nblocks * EMBD), s.cur.ptr)?;
        self.n2.mix(out, s.blocks.ptr, query, queries, nblocks + 1, EMBD)
    }

    /// Loop control: blend stream `x` with the message from the previous pass.
    fn control(&self, x: CuDevicePtr, c: &Control<'a>, msg: CuDevicePtr) -> Result<(), String> {
        let s = &self.s;
        self.rms(s.ctrl_in.ptr, x, self.ones.ptr, 1)?;
        self.rms(at(&s.ctrl_in, EMBD), msg, self.ones.ptr, 1)?;
        self.n2.gemv_wide(s.ctrl_g.ptr, c.down.ptr, s.ctrl_in.ptr, CTRL, 2 * EMBD, false)?;
        self.n2.gemv_tall(s.ctrl_gain.ptr, c.gain.ptr, s.ctrl_g.ptr, EMBD, CTRL, false)?;
        self.n2.gemv_tall(s.ctrl_forget.ptr, c.forget.ptr, s.ctrl_g.ptr, EMBD, CTRL, false)?;
        self.n2.control(x, s.ctrl_forget.ptr, s.ctrl_gain.ptr, msg, EMBD)
    }

    /// Residual add of `resid[0]` and `proj` into `cur`.
    fn add_residual(&self) -> Result<(), String> {
        let s = &self.s;
        self.copy(at(&s.resid, EMBD), s.proj.ptr)?;
        self.n2.sum_slots(s.cur.ptr, s.resid.ptr, EMBD, 2)
    }

    fn emit_visit(&self, v: &Visit<'a>, nblocks: &mut usize) -> Result<(), String> {
        let (s, il) = (&self.s, v.il);
        let l = &self.layers[il];
        let looped = v.pass > 0 && l.controls.is_some();
        let pos = self.state.ptr;
        let tau = if l.global { self.state.ptr + FB } else { 0 };
        let input = |j: usize| at(&s.inputs, j * EMBD);

        // Attention inputs.
        self.copy(s.resid.ptr, s.cur.ptr)?;
        match &l.attn_query {
            Some(query) if l.global => self.mix_blocks(s.inputs.ptr, query.ptr, 3, *nblocks)?,
            Some(query) => {
                self.mix_blocks(input(0), query.ptr, 1, *nblocks)?;
                self.copy(input(1), input(0))?;
                self.copy(input(2), input(0))?;
            }
            None => {
                for j in 0..3 {
                    self.copy(input(j), s.cur.ptr)?;
                }
            }
        }
        if looped {
            let query = l.msg_query.as_ref().ok_or("loop layer without message query")?;
            self.n2.mix(s.messages.ptr, s.msg_stack.ptr, query.ptr, 4, 2, EMBD)?;
            for (j, c) in l.controls.iter().flatten().take(3).enumerate() {
                self.control(input(j), c, at(&s.messages, j * EMBD))?;
            }
        }
        if let Some(norms) = &l.inp_norm {
            for (j, norm) in norms.iter().enumerate() {
                self.rms(input(j), input(j), norm.ptr, 1)?;
            }
        } else if let Some(norm) = &l.attn_norm {
            self.rms(s.inputs.ptr, s.inputs.ptr, norm.ptr, 3)?;
        }

        // Q, K, V, output gate and relative features.
        self.rotate(s.rot.ptr, s.inputs.ptr, &l.q_rot, 3)?;
        self.nf(s.q.ptr, &l.wq, at(&s.rot, 0))?;
        self.corr(s.q.ptr, &l.q_corr, input(0), QK, EMBD)?;
        self.nf(s.k.ptr, &l.wk, at(&s.rot, EMBD))?;
        self.nf(s.v.ptr, &l.wv, at(&s.rot, 2 * EMBD))?;
        self.nf(s.gate.ptr, &l.gate, at(&s.rot, 0))?;
        self.nf(s.rel.ptr, &l.rel, at(&s.rot, 0))?;
        self.n2.gemv_wide(s.sinks.ptr, l.sink.ptr, input(0), HEADS, EMBD, false)?;

        let (mut dyn_k, mut dyn_v) = (0, 0);
        if let Some([pk, pv]) = &l.conv_proj {
            self.n2.gemv_wide(s.dyn_k.ptr, pk.ptr, input(1), 32, EMBD, false)?;
            self.n2.gemv_wide(s.dyn_v.ptr, pv.ptr, input(2), 32, EMBD, false)?;
            (dyn_k, dyn_v) = (s.dyn_k.ptr, s.dyn_v.ptr);
        }
        self.n2.conv(s.k.ptr, s.k.ptr, l.k_conv.ptr, dyn_k, v.hist_k.ptr, pos, KV)?;
        self.n2.conv(s.v.ptr, s.v.ptr, l.v_conv.ptr, dyn_v, v.hist_v.ptr, pos, KV)?;

        let kv_heads = KV / HEAD_DIM;
        self.n2.group_clip(s.q.ptr, l.q_clip.ptr, HEADS, HEAD_DIM, QK_CLIP, tau)?;
        self.n2.group_clip(s.k.ptr, 0, kv_heads, HEAD_DIM, QK_CLIP, 0)?;
        self.n2.group_rms(s.v.ptr, kv_heads, HEAD_DIM, EPS)?;
        self.n2.group_clip(s.rel.ptr, l.rel_clip.ptr, HEADS, REL, R_CLIP, tau)?;

        let (mask, window) = if l.global { (u32::MAX, 0) } else { (SWA_WINDOW as u32 - 1, SWA_WINDOW as u32) };
        self.n2.kv_store(v.kc.ptr, v.vc.ptr, s.k.ptr, s.v.ptr, pos, mask)?;
        self.n2.attn(s.attn_out.ptr, s.q.ptr, v.kc.ptr, v.vc.ptr, s.rel.ptr, l.rel_bias.ptr, s.sinks.ptr, s.attn_scores.ptr, pos, mask, window, self.max_ctx)?;

        self.n2.gate(s.gated.ptr, s.attn_out.ptr, s.gate.ptr, QK)?;
        self.rotate(s.rot.ptr, s.gated.ptr, &l.wo_rot, 1)?;
        self.nf(s.proj.ptr, &l.wo, s.rot.ptr)?;
        self.corr(s.proj.ptr, &l.wo_corr, s.gated.ptr, EMBD, QK)?;
        self.n2.conv(s.proj.ptr, s.proj.ptr, l.attn_post_conv.ptr, 0, v.hist_attn.ptr, pos, EMBD)?;

        if il % DEPTH_BLOCK == 0 {
            self.copy(at(&s.blocks, *nblocks * EMBD), s.resid.ptr)?;
            *nblocks += 1;
            self.copy(s.cur.ptr, s.proj.ptr)?;
        } else {
            self.add_residual()?;
        }

        // Feed-forward: depth mix, mixture of experts, short convolution.
        self.copy(s.resid.ptr, s.cur.ptr)?;
        self.mix_blocks(s.cur.ptr, l.ffn_query.ptr, 1, *nblocks)?;
        if looped {
            let c = l.controls.as_ref().and_then(|c| c.get(3)).ok_or("loop layer without controls")?;
            self.control(s.cur.ptr, c, at(&s.messages, 3 * EMBD))?;
        }
        self.rms(s.cur.ptr, s.cur.ptr, l.ffn_norm.ptr, 1)?;
        self.n2.gemv_wide(s.moe_logits.ptr, l.gate_inp.ptr, s.cur.ptr, EXPERTS, EMBD, false)?;
        self.n2.top8(s.moe_logits.ptr, l.exp_bias.ptr, s.ids.ptr, s.expert_w.ptr, ACTIVE as f32)?;

        let codebook = self.trellis_codebook.ptr;
        let gu = &l.gate_up;
        self.rotate(s.rot.ptr, s.cur.ptr, &gu.rot, 1)?;
        self.n2.trellis(s.gate_up.ptr, gu.data.ptr, gu.index.ptr, gu.scale.ptr, codebook, s.rot.ptr, s.ids.ptr, self.ones.ptr, 4, 2 * FF, 0, ACTIVE)?;
        self.n2.situ(s.act.ptr, s.gate_up.ptr, FF, ACTIVE, 4.0, 25.0)?;
        let dn = &l.down;
        self.rotate(s.rot.ptr, s.act.ptr, &dn.rot, ACTIVE)?;
        self.n2.trellis(s.down.ptr, dn.data.ptr, dn.index.ptr, dn.scale.ptr, codebook, s.rot.ptr, s.ids.ptr, s.expert_w.ptr, 2, EMBD, FF, ACTIVE)?;
        self.n2.sum_slots(s.proj.ptr, s.down.ptr, EMBD, ACTIVE)?;
        self.n2.conv(s.proj.ptr, s.proj.ptr, l.ffn_post_conv.ptr, 0, v.hist_ffn.ptr, pos, EMBD)?;
        self.add_residual()
    }

    fn emit_forward(&self, need_logits: bool) -> Result<(), String> {
        let s = &self.s;
        self.rms(s.cur.ptr, s.embd.ptr, self.embd_norm.ptr, 1)?;
        let mut nblocks = 0usize;
        for v in &self.visits {
            if v.pass > 0 && v.il == LOOP_START {
                // The next pass restarts from the prelude; the finished pass becomes its message.
                self.copy(s.msg_stack.ptr, at(&s.blocks, 2 * EMBD))?;
                self.copy(at(&s.msg_stack, EMBD), s.cur.ptr)?;
                self.copy(s.cur.ptr, s.prelude.ptr)?;
                nblocks = 1;
            }
            self.emit_visit(v, &mut nblocks)?;
            if v.il == LOOP_START - 1 {
                self.copy(s.prelude.ptr, s.cur.ptr)?;
            }
        }
        if !need_logits {
            return Ok(());
        }

        let h = &self.head;
        self.mix_blocks(s.cur.ptr, h.res_query.ptr, 1, nblocks)?;
        self.rms(s.cur.ptr, s.cur.ptr, h.norm.ptr, 1)?;
        self.rotate(s.rot.ptr, s.cur.ptr, &h.rot, 1)?;
        let [a, b, c, d] = h.rows;
        self.nf(at(&self.result, 0), &h.q4, s.rot.ptr)?;
        self.nf(at(&self.result, a), &h.q3, s.rot.ptr)?;
        self.n2.trellis(at(&self.result, a + b), h.tail.ptr, h.tail_index.ptr, h.tail_scale.ptr, h.tail_codebook.ptr, s.rot.ptr, self.zero_id.ptr, self.ones.ptr, 4, c, 0, 1)?;
        self.n2.gemv_wide(at(&self.result, a + b + c), h.rest.ptr, s.cur.ptr, d, EMBD, false)?;
        self.n2.gather(self.logits.ptr, self.result.ptr, h.pos.ptr, self.vocab, 30.0)
    }

    pub fn step(&mut self, token: u32, pos: usize, need_logits: bool) -> Result<(), String> {
        if pos >= self.max_ctx {
            return Err(format!("context limit {} reached", self.max_ctx));
        }
        let tid = (token as usize).min(self.vocab - 1);
        let row_off = self.embd_offset + (tid * self.embd_raw.len()) as u64;
        self.embd_reader.read_exact_at(row_off, &mut self.embd_raw)?;
        dequantize_row(self.embd_qt, &self.embd_raw, &mut self.embd_f32);
        let tau = 1.0f32 + 0.1 * ((pos + 1) as f32 / 8192.0).max(1.0).ln();

        // The previous async upload must be done before the pinned buffer is rewritten.
        self.ctx.sync_compute()?;
        let embd_bytes = EMBD * 4;
        let pin = self.pinned.as_mut_slice();
        for (dst, v) in pin.chunks_exact_mut(4).zip(&self.embd_f32) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        pin[embd_bytes..embd_bytes + 4].copy_from_slice(&(pos as u32).to_le_bytes());
        pin[embd_bytes + 4..embd_bytes + 8].copy_from_slice(&tau.to_le_bytes());
        let ptr = self.pinned.ptr;
        self.ctx.upload_async(self.s.embd.ptr, ptr, embd_bytes, self.ctx.compute_stream)?;
        self.ctx.upload_async(self.state.ptr, unsafe { ptr.add(embd_bytes) }, 8, self.ctx.compute_stream)?;

        if !self.use_graphs {
            return self.emit_forward(need_logits);
        }
        let slot = if need_logits { &self.graph_decode } else { &self.graph_prefill };
        if slot.is_none() {
            let ctx = self.ctx;
            let graph = ctx.capture_graph(|| self.emit_forward(need_logits))?;
            if need_logits {
                self.graph_decode = Some(graph);
            } else {
                self.graph_prefill = Some(graph);
            }
        }
        let graph = if need_logits { &self.graph_decode } else { &self.graph_prefill };
        self.ctx.launch_graph(graph.as_ref().ok_or("missing Neutrino graph")?)
    }

    pub fn argmax_gpu(&self) -> Result<u32, String> {
        self.kernels.argmax_f32(self.argmax_out.ptr, self.logits.ptr, self.vocab)?;
        let mut b = [0u8; 4];
        self.ctx.download_sync(&mut b, self.argmax_out.ptr)?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn logits_info(&self) -> (CuDevicePtr, usize) {
        (self.logits.ptr, self.vocab)
    }

    /// The logits of the last position that asked for them.
    pub fn download_logits(&self) -> Result<Vec<f32>, String> {
        self.ctx.download_vec_f32(&self.logits, self.vocab)
    }
}
