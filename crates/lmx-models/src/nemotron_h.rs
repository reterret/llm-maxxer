//! Native Nemotron-H hybrid (`nemotron_h_moe`, Cascade 3) runner.
//!
//! Each layer is one of three blocks behind an RMSNorm: a Mamba-2 state update, attention
//! without positional encoding, or a mixture of 128 experts of which 6 are routed. All weights
//! stay in VRAM and the router picks experts on the GPU, so a token never waits on the host.

use crate::weight_stream::{try_available_vram, PlacementReport};
use lmx_core::quant::dequantize_row;
use lmx_core::QuantType;
use lmx_cuda::driver::CuDevicePtr;
use lmx_cuda::nemotron::{repack_row, repacked_row_bytes, ExpertIo, Experts, NemotronKernels};
use lmx_cuda::{CudaContext, CudaGraph, GpuBuf, GpuKernels, PinnedBuf};
use lmx_io::{DirectFileReader, GgufFile, TensorInfo};
use std::sync::Arc;

const EMBD: usize = 2688;
const INNER: usize = 4096;
const STATE: usize = 128;
const CONV_CHANNELS: usize = 6144;
const SSM_IN: usize = 10304;
const HEADS: usize = 32;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const EXPERTS: usize = 128;
const ACTIVE: usize = 6;
/// Room for one expert's hidden vector, including zero padding.
const UP_ROOM: usize = 2048;
/// Room for a vector of embedding size, including zero padding.
const EMBD_ROOM: usize = 2816;
/// Prompt tokens run through the network together.
const BATCH: usize = 32;
/// Room for a shared MoE hidden vector, including zero padding.
const SHARED_ROOM: usize = 4096;
/// Bytes kept past packed weights so kernels never read unmapped memory.
const PAD: usize = 256;

/// K and V bytes of Cascade 3's six attention layers; its other layers keep no per-token cache.
pub fn kv_cache_bytes(ctx: usize) -> u64 {
    (6 * 2 * ctx * KV_HEADS * HEAD_DIM * 2) as u64
}

/// What a tensor occupies once uploaded: some formats are rearranged for their kernel.
fn vram_bytes(t: &TensorInfo) -> u64 {
    let repacked = match (t.quant, t.dims.first()) {
        (Some(qt @ (QuantType::Q2_0 | QuantType::IQ4_NL)), Some(&cols)) => (t.n_elems() / cols as u64) * repacked_row_bytes(qt, cols) as u64,
        _ => t.byte_len,
    };
    repacked + PAD as u64
}

struct Matrix<'a> {
    qt: QuantType,
    buf: GpuBuf<'a>,
    rows: usize,
    cols: usize,
}

/// The same matrix for each of the 128 experts.
struct Bank<'a> {
    qt: QuantType,
    buf: GpuBuf<'a>,
    stride: u64,
    rows: usize,
    cols: usize,
}

impl Bank<'_> {
    fn experts(&self) -> Experts {
        Experts { qt: self.qt, base: self.buf.ptr, stride: self.stride, rows: self.rows, cols: self.cols }
    }
}

enum Block<'a> {
    Mamba {
        ssm_in: Matrix<'a>,
        conv_w: GpuBuf<'a>,
        conv_b: GpuBuf<'a>,
        dt_bias: GpuBuf<'a>,
        a: GpuBuf<'a>,
        d: GpuBuf<'a>,
        norm: GpuBuf<'a>,
        ssm_out: Matrix<'a>,
        history: GpuBuf<'a>,
        state: GpuBuf<'a>,
    },
    Attention {
        q: Matrix<'a>,
        k: Matrix<'a>,
        v: Matrix<'a>,
        o: Matrix<'a>,
        kc: GpuBuf<'a>,
        vc: GpuBuf<'a>,
    },
    Moe {
        gate: GpuBuf<'a>,
        bias: GpuBuf<'a>,
        up: Bank<'a>,
        down: Bank<'a>,
        shared_up: Matrix<'a>,
        shared_down: Matrix<'a>,
    },
}

struct Layer<'a> {
    norm: GpuBuf<'a>,
    block: Block<'a>,
}

/// Work buffers, each with `BATCH` rows.
struct Scratch<'a> {
    /// Residual stream; holds the token embeddings when a forward pass starts.
    cur: GpuBuf<'a>,
    h: GpuBuf<'a>,
    proj: GpuBuf<'a>,
    ssm_in: GpuBuf<'a>,
    conv: GpuBuf<'a>,
    y: GpuBuf<'a>,
    q: GpuBuf<'a>,
    k: GpuBuf<'a>,
    v: GpuBuf<'a>,
    attn: GpuBuf<'a>,
    router: GpuBuf<'a>,
    ids: GpuBuf<'a>,
    weights: GpuBuf<'a>,
    up: GpuBuf<'a>,
    act: GpuBuf<'a>,
    down: GpuBuf<'a>,
    shared_up: GpuBuf<'a>,
    shared_act: GpuBuf<'a>,
    /// Int8 form of the vectors the repacked GEMVs are reading.
    info: GpuBuf<'a>,
    vals: GpuBuf<'a>,
    /// Always zero: the "routed expert" of a matrix that every token shares.
    zero_ids: GpuBuf<'a>,
}

struct Loader<'a, 'g> {
    ctx: &'a CudaContext,
    gguf: &'g GgufFile,
    readers: &'g [Arc<DirectFileReader>],
    vram_bytes: u64,
}

impl<'a, 'g> Loader<'a, 'g> {
    fn read(&self, t: &TensorInfo) -> Result<Vec<u8>, String> {
        let mut raw = vec![0u8; t.byte_len as usize];
        self.readers[t.shard_idx].read_exact_at(t.file_offset, &mut raw)?;
        Ok(raw)
    }

    fn upload(&mut self, bytes: &[u8]) -> Result<GpuBuf<'a>, String> {
        let buf = self.ctx.alloc(bytes.len() + PAD)?;
        for (i, chunk) in bytes.chunks(8 << 20).enumerate() {
            self.ctx.upload_sync(buf.ptr + (i * (8 << 20)) as u64, chunk)?;
        }
        self.ctx.upload_sync(buf.ptr + bytes.len() as u64, &[0u8; PAD])?;
        self.vram_bytes += (bytes.len() + PAD) as u64;
        Ok(buf)
    }

    /// Any tensor as f32 on the GPU.
    fn f32(&mut self, name: &str, elems: usize) -> Result<GpuBuf<'a>, String> {
        let t = self.gguf.require_tensor(name)?;
        if t.n_elems() != elems as u64 {
            return Err(format!("tensor '{name}' has {} elements, expected {elems}", t.n_elems()));
        }
        let qt = t.require_quant()?;
        let cols = t.dims[0];
        let mut values = vec![0.0f32; elems];
        for (src, dst) in self.read(t)?.chunks_exact(qt.row_bytes(cols)).zip(values.chunks_exact_mut(cols)) {
            dequantize_row(qt, src, dst);
        }
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload(&bytes)
    }

    /// `rows` rows in the layout the GPU kernels read, and the bytes of one row there.
    fn rows_for_gpu(qt: QuantType, raw: Vec<u8>, rows: usize, cols: usize) -> (Vec<u8>, usize) {
        let src_row = qt.row_bytes(cols);
        if !matches!(qt, QuantType::Q2_0 | QuantType::IQ4_NL) {
            return (raw, src_row);
        }
        let dst_row = repacked_row_bytes(qt, cols);
        let mut out = vec![0u8; dst_row * rows];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let per = rows.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (dst, src) in out.chunks_mut(per * dst_row).zip(raw.chunks(per * src_row)) {
                s.spawn(move || {
                    for (d, r) in dst.chunks_exact_mut(dst_row).zip(src.chunks_exact(src_row)) {
                        repack_row(qt, r, d, cols);
                    }
                });
            }
        });
        (out, dst_row)
    }

    /// Check a matrix's width and height. Files may zero-pad either up to `room`.
    fn shape(name: &str, got: usize, want: usize, room: usize) -> Result<(), String> {
        if got < want || got > room {
            return Err(format!("tensor '{name}' has a side of {got}, expected {want} to {room}"));
        }
        Ok(())
    }

    /// Width, height and depth; files may or may not write the trailing ones.
    fn extents(name: &str, t: &TensorInfo) -> Result<[usize; 3], String> {
        if t.dims.iter().skip(3).any(|&d| d != 1) {
            return Err(format!("tensor '{name}' has too many dimensions"));
        }
        Ok(std::array::from_fn(|i| t.dims.get(i).copied().unwrap_or(1)))
    }

    fn matrix(&mut self, name: &str, rows: (usize, usize), cols: (usize, usize)) -> Result<Matrix<'a>, String> {
        let t = self.gguf.require_tensor(name)?;
        let qt = t.require_quant()?;
        let [nc, nr, ne] = Self::extents(name, t)?;
        Self::shape(name, ne, 1, 1)?;
        Self::shape(name, nr, rows.0, rows.1)?;
        Self::shape(name, nc, cols.0, cols.1)?;
        let (bytes, _) = Self::rows_for_gpu(qt, self.read(t)?, nr, nc);
        Ok(Matrix { qt, buf: self.upload(&bytes)?, rows: nr, cols: nc })
    }

    fn bank(&mut self, name: &str, rows: (usize, usize), cols: (usize, usize)) -> Result<Bank<'a>, String> {
        let t = self.gguf.require_tensor(name)?;
        let qt = t.require_quant()?;
        let [nc, nr, ne] = Self::extents(name, t)?;
        Self::shape(name, nr, rows.0, rows.1)?;
        Self::shape(name, nc, cols.0, cols.1)?;
        Self::shape(name, ne, EXPERTS, EXPERTS)?;
        let (bytes, row) = Self::rows_for_gpu(qt, self.read(t)?, nr * ne, nc);
        Ok(Bank { qt, buf: self.upload(&bytes)?, stride: (row * nr) as u64, rows: nr, cols: nc })
    }
}

pub struct NemotronHRunner<'a> {
    ctx: &'a CudaContext,
    kernels: &'a GpuKernels<'a>,
    nm: NemotronKernels<'a>,
    pub max_ctx: usize,
    pub vocab: usize,
    eps: f32,
    embd_reader: Arc<DirectFileReader>,
    embd_offset: u64,
    embd_qt: QuantType,
    embd_raw: Vec<u8>,
    embd_f32: Vec<f32>,
    /// Width of the normalised vector every block reads; files may zero-pad their matrices.
    in_w: usize,
    layers: Vec<Layer<'a>>,
    output_norm: GpuBuf<'a>,
    output: Matrix<'a>,
    s: Scratch<'a>,
    logits: GpuBuf<'a>,
    argmax_out: GpuBuf<'a>,
    /// The position of each token in the pass, read on the GPU.
    position: GpuBuf<'a>,
    pinned: PinnedBuf<'a>,
    use_graphs: bool,
    graph_decode: Option<CudaGraph<'a>>,
    resident_bytes: u64,
    working_bytes: u64,
}

impl Drop for NemotronHRunner<'_> {
    fn drop(&mut self) {
        // Finish queued work before any buffer or graph is released.
        self.ctx.sync_before_drop();
    }
}

impl<'a> NemotronHRunner<'a> {
    pub fn load(ctx: &'a CudaContext, kernels: &'a GpuKernels<'a>, gguf: &GgufFile, readers: Vec<Arc<DirectFileReader>>, max_ctx: usize, vram_budget_bytes: u64) -> Result<Self, String> {
        for (key, want) in [
            ("embedding_length", EMBD),
            ("attention.head_count", HEADS),
            ("attention.key_length", HEAD_DIM),
            ("expert_count", EXPERTS),
            ("expert_used_count", ACTIVE),
            ("ssm.inner_size", INNER),
            ("ssm.state_size", STATE),
            ("ssm.conv_kernel", 4),
            ("ssm.group_count", 8),
            ("ssm.time_step_rank", 64),
        ] {
            if gguf.get_arch_usize(key) != Some(want) {
                return Err(format!("unsupported nemotron_h_moe file: {key} must be {want}"));
            }
        }
        if gguf.get_arch_f32("expert_weights_scale") != Some(2.5) {
            return Err("unsupported nemotron_h_moe file: expert_weights_scale must be 2.5".into());
        }
        let n_layer = gguf.get_arch_usize("block_count").ok_or("missing block_count")?;
        let ff = gguf.get_arch_i32_vec("feed_forward_length").ok_or("missing per-layer feed_forward_length")?;
        let kv = gguf.get_arch_i32_vec("attention.head_count_kv").ok_or("missing per-layer head_count_kv")?;
        if ff.len() != n_layer || kv.len() != n_layer {
            return Err("per-layer arrays do not match block_count".into());
        }
        let max_ctx = max_ctx.min(gguf.get_arch_usize("context_length").unwrap_or(1 << 20)).max(1);
        let eps = gguf.get_arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);

        let attn_layers = ff.iter().zip(&kv).filter(|(&f, &k)| f == 0 && k != 0).count();
        let mamba_layers = ff.iter().zip(&kv).filter(|(&f, &k)| f == 0 && k == 0).count();
        let kv_bytes = max_ctx * KV_HEADS * HEAD_DIM * 2;
        let embd_t = gguf.require_tensor("token_embd.weight")?;
        let vocab = embd_t.dims.get(1).copied().ok_or("token_embd.weight is not a matrix")?;
        let working = 2 * attn_layers * kv_bytes + mamba_layers * (INNER * STATE + 3 * CONV_CHANNELS) * 4 + vocab * 4 + HEADS * max_ctx * 4 + (24 << 20);
        let weight_bytes: u64 = gguf.tensors.iter().filter(|t| t.name != "token_embd.weight").map(vram_bytes).sum();
        let available = try_available_vram(ctx, vram_budget_bytes)?;
        let need = weight_bytes + working as u64;
        if need > available {
            return Err(format!(
                "this model keeps all weights in VRAM and needs {:.1} GB, but only {:.1} GB are available; lower the context size or free GPU memory",
                need as f64 / 1e9,
                available as f64 / 1e9
            ));
        }

        let nm = NemotronKernels::compile(ctx)?;
        let mut l = Loader { ctx, gguf, readers: &readers, vram_bytes: 0 };
        let zeros = |elems: usize| -> Result<GpuBuf<'a>, String> {
            let b = ctx.alloc(elems * 4)?;
            b.zero_async()?;
            Ok(b)
        };
        let exact = |n: usize| (n, n);
        let in_w = gguf.tensors.iter().find(|t| t.name.ends_with("ssm_in.weight")).and_then(|t| t.dims.first().copied()).ok_or("missing ssm_in.weight")?;
        Loader::shape("ssm_in.weight", in_w, EMBD, EMBD_ROOM)?;
        let embd = (EMBD, EMBD_ROOM);
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let w = |s: &str| format!("blk.{il}.{s}");
            let norm = l.f32(&w("attn_norm.weight"), EMBD)?;
            let block = if ff[il] > 0 {
                Block::Moe {
                    gate: l.f32(&w("ffn_gate_inp.weight"), EXPERTS * EMBD)?,
                    bias: l.f32(&w("exp_probs_b.bias"), EXPERTS)?,
                    up: l.bank(&w("ffn_up_exps.weight"), (ff[il] as usize, UP_ROOM), exact(in_w))?,
                    down: l.bank(&w("ffn_down_exps.weight"), exact(EMBD), (ff[il] as usize, UP_ROOM))?,
                    shared_up: l.matrix(&w("ffn_up_shexp.weight"), (3712, SHARED_ROOM), exact(in_w))?,
                    shared_down: l.matrix(&w("ffn_down_shexp.weight"), exact(EMBD), (3712, SHARED_ROOM))?,
                }
            } else if kv[il] != 0 {
                if kv[il] as usize != KV_HEADS {
                    return Err(format!("layer {il} has {} key/value heads, expected {KV_HEADS}", kv[il]));
                }
                Block::Attention {
                    q: l.matrix(&w("attn_q.weight"), exact(HEADS * HEAD_DIM), exact(in_w))?,
                    k: l.matrix(&w("attn_k.weight"), exact(KV_HEADS * HEAD_DIM), exact(in_w))?,
                    v: l.matrix(&w("attn_v.weight"), exact(KV_HEADS * HEAD_DIM), exact(in_w))?,
                    o: l.matrix(&w("attn_output.weight"), exact(EMBD), exact(HEADS * HEAD_DIM))?,
                    kc: ctx.alloc(kv_bytes)?,
                    vc: ctx.alloc(kv_bytes)?,
                }
            } else {
                Block::Mamba {
                    ssm_in: l.matrix(&w("ssm_in.weight"), (SSM_IN, 12288), exact(in_w))?,
                    conv_w: l.f32(&w("ssm_conv1d.weight"), CONV_CHANNELS * 4)?,
                    conv_b: l.f32(&w("ssm_conv1d.bias"), CONV_CHANNELS)?,
                    dt_bias: l.f32(&w("ssm_dt.bias"), 64)?,
                    a: l.f32(&w("ssm_a"), 64)?,
                    d: l.f32(&w("ssm_d"), 64)?,
                    norm: l.f32(&w("ssm_norm.weight"), INNER)?,
                    ssm_out: l.matrix(&w("ssm_out.weight"), exact(EMBD), exact(INNER))?,
                    history: zeros(3 * CONV_CHANNELS)?,
                    state: zeros(INNER * STATE)?,
                }
            };
            layers.push(Layer { norm, block });
        }
        let output_norm = l.f32("output_norm.weight", EMBD)?;
        let output = l.matrix("output.weight", exact(vocab), embd)?;

        let rows = |elems: usize| zeros(BATCH * elems);
        let s = Scratch {
            cur: rows(EMBD)?,
            h: rows(EMBD_ROOM)?,
            proj: rows(EMBD)?,
            ssm_in: rows(12288)?,
            conv: rows(CONV_CHANNELS)?,
            y: rows(INNER)?,
            q: rows(HEADS * HEAD_DIM)?,
            k: rows(KV_HEADS * HEAD_DIM)?,
            v: rows(KV_HEADS * HEAD_DIM)?,
            attn: rows(HEADS * HEAD_DIM)?,
            router: rows(EXPERTS)?,
            ids: rows(ACTIVE)?,
            weights: rows(ACTIVE)?,
            up: rows(ACTIVE * UP_ROOM)?,
            act: rows(ACTIVE * UP_ROOM)?,
            down: rows(ACTIVE * EMBD)?,
            shared_up: rows(SHARED_ROOM)?,
            shared_act: rows(SHARED_ROOM)?,
            info: rows(3072)?,
            vals: rows(3072)?,
            zero_ids: rows(1)?,
        };

        let embd_qt = embd_t.require_quant()?;
        let row_len = embd_t.dims[0];
        let resident_bytes = l.vram_bytes;
        let mut runner = Self {
            ctx,
            kernels,
            nm,
            max_ctx,
            vocab,
            eps,
            embd_reader: readers[embd_t.shard_idx].clone(),
            embd_offset: embd_t.file_offset,
            embd_qt,
            embd_raw: vec![0u8; embd_qt.row_bytes(row_len)],
            embd_f32: vec![0.0f32; row_len],
            in_w,
            layers,
            output_norm,
            output,
            s,
            logits: ctx.alloc(vocab * 4)?,
            argmax_out: ctx.alloc(4)?,
            position: ctx.alloc(BATCH * 4)?,
            pinned: ctx.alloc_pinned(BATCH * (EMBD * 4 + 4))?,
            use_graphs: ctx.supports_graphs() && std::env::var("LMX_NO_GRAPH").is_err(),
            graph_decode: None,
            resident_bytes,
            working_bytes: working as u64,
        };
        runner.reset()?;
        Ok(runner)
    }

    /// Forget the conversation: Mamba states and convolution histories go back to zero.
    pub fn reset(&mut self) -> Result<(), String> {
        for layer in &self.layers {
            if let Block::Mamba { history, state, .. } = &layer.block {
                history.zero_async()?;
                state.zero_async()?;
            }
        }
        self.ctx.sync_compute()
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    pub fn weight_placement(&self) -> PlacementReport {
        PlacementReport { packs: Vec::new(), vram_bytes: self.resident_bytes, pinned_ram_bytes: 0, ssd_bytes: 0, working_bytes: self.working_bytes, streaming: false }
    }

    /// `y = m x` for every `(m, y)` and each of `b` rows of `x`, quantizing `x` once for the
    /// repacked formats. Rows of `x` are `m.cols` long and rows of `y` `m.rows` long.
    fn apply<const N: usize>(&self, ops: [(&Matrix<'a>, CuDevicePtr); N], x: CuDevicePtr, b: usize) -> Result<(), String> {
        let s = &self.s;
        let mut quantized = 0;
        for (m, y) in ops {
            if !matches!(m.qt, QuantType::Q2_0 | QuantType::IQ4_NL) {
                self.kernels.gemm(m.qt, m.buf.ptr, x, y, m.rows, m.cols, b)?;
                continue;
            }
            if quantized != m.cols {
                self.nm.quantize(x, s.info.ptr, s.vals.ptr, b * m.cols)?;
                quantized = m.cols;
            }
            if b == 1 {
                self.nm.gemv(m.qt, m.buf.ptr, s.info.ptr, s.vals.ptr, y, m.rows, m.cols)?;
            } else {
                // One launch for the batch: a bank of one matrix, one slot per token.
                let shared = Experts { qt: m.qt, base: m.buf.ptr, stride: 0, rows: m.rows, cols: m.cols };
                let io = ExpertIo { info: s.info.ptr, vals: s.vals.ptr, in_room: m.cols, group: 1, y, out_room: m.rows };
                self.nm.expert_gemv(shared, s.zero_ids.ptr, b as u32, io)?;
            }
        }
        Ok(())
    }

    /// Run `b` consecutive tokens, whose embeddings are in `cur`, through one layer.
    fn emit_layer(&self, layer: &Layer<'a>, b: usize) -> Result<(), String> {
        let s = &self.s;
        let (nm, kernels) = (&self.nm, self.kernels);
        nm.norm(s.h.ptr, s.cur.ptr, layer.norm.ptr, EMBD, EMBD, self.in_w, b, self.eps)?;
        match &layer.block {
            Block::Mamba { ssm_in, conv_w, conv_b, dt_bias, a, d, norm, ssm_out, history, state } => {
                self.apply([(ssm_in, s.ssm_in.ptr)], s.h.ptr, b)?;
                // Each row of ssm_in is [gate 4096 | x 4096 | B 1024 | C 1024 | dt 64].
                let (at, row) = (|elem: usize| s.ssm_in.ptr + (elem * 4) as u64, ssm_in.rows);
                nm.mamba_conv(at(INNER), history.ptr, conv_w.ptr, conv_b.ptr, s.conv.ptr, CONV_CHANNELS, b, row)?;
                nm.mamba_ssm(s.conv.ptr, at(INNER + CONV_CHANNELS), dt_bias.ptr, a.ptr, d.ptr, at(0), state.ptr, s.y.ptr, b, CONV_CHANNELS, row, INNER)?;
                nm.group_norm(s.y.ptr, s.y.ptr, norm.ptr, self.eps, b)?;
                self.apply([(ssm_out, s.proj.ptr)], s.y.ptr, b)?;
            }
            Block::Attention { q, k, v, o, kc, vc } => {
                self.apply([(q, s.q.ptr), (k, s.k.ptr), (v, s.v.ptr)], s.h.ptr, b)?;
                let scale = 1.0 / (HEAD_DIM as f32).sqrt();
                // Each token must be cached before it attends, so this part goes one by one.
                for t in 0..b {
                    let row = |buf: &GpuBuf, len: usize| buf.ptr + (t * len * 4) as u64;
                    let pos = row(&self.position, 1);
                    kernels.kv_store_dpos_f16(kc.ptr, vc.ptr, row(&s.k, KV_HEADS * HEAD_DIM), row(&s.v, KV_HEADS * HEAD_DIM), KV_HEADS, HEAD_DIM, self.max_ctx, pos)?;
                    kernels.attn_decode_dpos_f16(row(&s.attn, HEADS * HEAD_DIM), row(&s.q, HEADS * HEAD_DIM), kc.ptr, vc.ptr, HEADS, KV_HEADS, HEAD_DIM, pos, scale, 0)?;
                }
                self.apply([(o, s.proj.ptr)], s.attn.ptr, b)?;
            }
            Block::Moe { gate, bias, up, down, shared_up, shared_down } => {
                nm.gate(gate.ptr, s.h.ptr, s.router.ptr, EMBD, self.in_w, b)?;
                nm.route(s.router.ptr, bias.ptr, s.ids.ptr, s.weights.ptr, b)?;

                // All routed experts of all tokens run in one launch per stage.
                let slots = (b * ACTIVE) as u32;
                nm.quantize_for(up.qt, s.h.ptr, s.info.ptr, s.vals.ptr, b * up.cols)?;
                let io = ExpertIo { info: s.info.ptr, vals: s.vals.ptr, in_room: up.cols, group: ACTIVE as u32, y: s.up.ptr, out_room: UP_ROOM };
                nm.expert_gemv(up.experts(), s.ids.ptr, slots, io)?;
                // Expert activation is relu(x)^2.
                kernels.relu_sqr_f32(s.act.ptr, s.up.ptr, b * ACTIVE * UP_ROOM)?;
                nm.quantize_for(down.qt, s.act.ptr, s.info.ptr, s.vals.ptr, b * ACTIVE * UP_ROOM)?;
                let io = ExpertIo { in_room: UP_ROOM, group: 1, y: s.down.ptr, out_room: EMBD, ..io };
                nm.expert_gemv(down.experts(), s.ids.ptr, slots, io)?;

                self.apply([(shared_up, s.shared_up.ptr)], s.h.ptr, b)?;
                // The down matrix may be wider than the hidden size; those columns stay zero.
                nm.relu_sqr(s.shared_act.ptr, s.shared_up.ptr, shared_up.rows, shared_up.rows, shared_down.cols, b)?;
                self.apply([(shared_down, s.proj.ptr)], s.shared_act.ptr, b)?;
                return nm.combine(s.cur.ptr, s.proj.ptr, s.down.ptr, s.weights.ptr, EMBD, b);
            }
        }
        kernels.add_f32(s.cur.ptr, s.cur.ptr, s.proj.ptr, b * EMBD)
    }

    fn emit_forward(&self, b: usize, need_logits: bool) -> Result<(), String> {
        for layer in &self.layers {
            self.emit_layer(layer, b)?;
        }
        if !need_logits {
            return Ok(());
        }
        let s = &self.s;
        let last = s.cur.ptr + ((b - 1) * EMBD * 4) as u64;
        self.nm.norm(s.h.ptr, last, self.output_norm.ptr, EMBD, EMBD, EMBD, 1, self.eps)?;
        self.apply([(&self.output, self.logits.ptr)], s.h.ptr, 1)
    }

    /// Queue the upload of up to `BATCH` token embeddings and their positions.
    fn upload_tokens(&mut self, tokens: &[u32], pos: usize) -> Result<(), String> {
        if pos + tokens.len() > self.max_ctx {
            return Err(format!("context limit {} reached", self.max_ctx));
        }
        // The previous async upload must be done before the pinned buffer is rewritten.
        self.ctx.sync_compute()?;
        let embd_bytes = EMBD * 4;
        let positions = tokens.len() * embd_bytes;
        for (t, &token) in tokens.iter().enumerate() {
            let tid = (token as usize).min(self.vocab - 1);
            let row_off = self.embd_offset + (tid * self.embd_raw.len()) as u64;
            self.embd_reader.read_exact_at(row_off, &mut self.embd_raw)?;
            dequantize_row(self.embd_qt, &self.embd_raw, &mut self.embd_f32);
            let pin = self.pinned.as_mut_slice();
            for (dst, v) in pin[t * embd_bytes..(t + 1) * embd_bytes].chunks_exact_mut(4).zip(&self.embd_f32) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            pin[positions + t * 4..positions + t * 4 + 4].copy_from_slice(&((pos + t) as u32).to_le_bytes());
        }
        let ptr = self.pinned.ptr;
        self.ctx.upload_async(self.s.cur.ptr, ptr, positions, self.ctx.compute_stream)?;
        self.ctx.upload_async(self.position.ptr, unsafe { ptr.add(positions) }, tokens.len() * 4, self.ctx.compute_stream)
    }

    /// Read a stretch of prompt starting at `pos`, leaving the logits of its last token.
    pub fn prefill(&mut self, tokens: &[u32], pos: usize) -> Result<(), String> {
        let batches = tokens.len().div_ceil(BATCH);
        for (i, batch) in tokens.chunks(BATCH).enumerate() {
            self.upload_tokens(batch, pos + i * BATCH)?;
            self.emit_forward(batch.len(), i + 1 == batches)?;
        }
        Ok(())
    }

    /// Run one token at `pos`, replaying a captured graph.
    pub fn step(&mut self, token: u32, pos: usize) -> Result<(), String> {
        self.upload_tokens(&[token], pos)?;
        if !self.use_graphs {
            return self.emit_forward(1, true);
        }
        if self.graph_decode.is_none() {
            let ctx = self.ctx;
            self.graph_decode = Some(ctx.capture_graph(|| self.emit_forward(1, true))?);
        }
        self.ctx.launch_graph(self.graph_decode.as_ref().ok_or("missing Nemotron graph")?)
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
}
