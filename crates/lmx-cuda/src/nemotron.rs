//! Kernels and weight layouts for the Nemotron-H hybrid, in their own module so other
//! architectures never pay to compile them.

use crate::driver::{CuDevicePtr, CudaContext, GpuBuf, KernelFn, PtxModule};
use lmx_core::{QuantType, IQ2S_GRID, IQ2XXS_GRID, KSIGNS_IQ2XS};
use std::ffi::c_void;

macro_rules! launch {
    ($self:ident, $f:ident, $grid:expr, $block:expr, $($a:expr),+) => {{
        let mut args: Vec<*mut c_void> = vec![$(&$a as *const _ as *mut c_void),+];
        $self.ctx.launch($self.$f, ($grid, 1, 1), ($block, 1, 1), 0, $self.ctx.compute_stream, &mut args)
    }};
}

/// Bytes of one repacked row of a Q2_0 or IQ4_NL matrix with `cols` columns.
pub fn repacked_row_bytes(qt: QuantType, cols: usize) -> usize {
    let scales = (cols / qt.block_elems() * 2).next_multiple_of(16);
    let codes = if qt == QuantType::Q2_0 { cols / 4 } else { cols / 2 };
    scales + codes
}

/// Rearrange one GGUF row into the layout `nm_gemv_q2_0` / `nm_gemv_iq4_nl` read.
pub fn repack_row(qt: QuantType, src: &[u8], dst: &mut [u8], cols: usize) {
    let nblk = cols / qt.block_elems();
    let (scales, codes) = dst.split_at_mut((nblk * 2).next_multiple_of(16));
    for (b, blk) in src.chunks_exact(18).enumerate().take(nblk) {
        scales[b * 2..b * 2 + 2].copy_from_slice(&blk[..2]);
        let qs = &blk[2..18];
        let out = &mut codes[b * 16..b * 16 + 16];
        match qt {
            // Transpose the 4x4 block of 2-bit fields in each word.
            QuantType::Q2_0 => {
                for (o, q) in out.chunks_exact_mut(4).zip(qs.chunks_exact(4)) {
                    for (k, byte) in o.iter_mut().enumerate() {
                        *byte = (0..4).fold(0, |acc, f| acc | (((q[f] >> (2 * k)) & 3) << (2 * f)));
                    }
                }
            }
            // Element `j` and `j + 16` share a source byte; make neighbours share one.
            QuantType::IQ4_NL => {
                for (m, byte) in out.iter_mut().enumerate() {
                    let nib = |j: usize| if j < 16 { qs[j] & 0x0F } else { qs[j - 16] >> 4 };
                    *byte = nib(2 * m) | (nib(2 * m + 1) << 4);
                }
            }
            _ => unreachable!("only Q2_0 and IQ4_NL are repacked"),
        }
    }
}

pub struct NemotronKernels<'a> {
    ctx: &'a CudaContext,
    _module: PtxModule<'a>,
    quant: KernelFn,
    gemv_q2: KernelFn,
    gemv_iq4: KernelFn,
    quant_q8: KernelFn,
    exp_q2: KernelFn,
    exp_iq4: KernelFn,
    exp_iq2_xxs: KernelFn,
    exp_iq2_s: KernelFn,
    norm: KernelFn,
    gate: KernelFn,
    relu_sqr: KernelFn,
    route: KernelFn,
    combine: KernelFn,
    mamba_conv: KernelFn,
    mamba_ssm: KernelFn,
    group_norm: KernelFn,
    iq2_grid: GpuBuf<'a>,
    iq2s_grid: GpuBuf<'a>,
    ksigns: GpuBuf<'a>,
}

impl<'a> NemotronKernels<'a> {
    pub fn compile(ctx: &'a CudaContext) -> Result<Self, String> {
        use crate::ptx_nemotron::{entry, gemv_sources, mamba_ssm, many, OPS};
        let base = crate::ptx::build_ptx_source(ctx.info.sm_major, ctx.info.sm_minor);
        let gemvs = gemv_sources();
        let ptx = [
            crate::ptx::ptx_header(ctx.info.sm_major, ctx.info.sm_minor),
            &gemvs,
            OPS,
            &mamba_ssm(),
            entry(&base, "quant_q8_32_f32")?,
            &many(&gemvs, "nm_gemv_q2_0")?,
            &many(&gemvs, "nm_gemv_iq4_nl")?,
            &many(&base, "gemv_iq2_xxs_dp4a")?,
            &many(&base, "gemv_iq2_s_dp4a")?,
        ]
        .concat();
        let grid = |t: &[u64]| ctx.upload_bytes(&t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let module = ctx.load_ptx(&ptx)?;
        let f = |n: &str| module.func(n);
        Ok(Self {
            ctx,
            quant: f("nm_quant")?,
            gemv_q2: f("nm_gemv_q2_0")?,
            gemv_iq4: f("nm_gemv_iq4_nl")?,
            quant_q8: f("quant_q8_32_f32")?,
            exp_q2: f("nm_gemv_q2_0_many")?,
            exp_iq4: f("nm_gemv_iq4_nl_many")?,
            exp_iq2_xxs: f("gemv_iq2_xxs_dp4a_many")?,
            exp_iq2_s: f("gemv_iq2_s_dp4a_many")?,
            norm: f("nm_norm")?,
            gate: f("nm_gate")?,
            relu_sqr: f("nm_relu_sqr")?,
            route: f("nm_route")?,
            combine: f("nm_combine")?,
            mamba_conv: f("nm_mamba_conv")?,
            mamba_ssm: f("nm_mamba_ssm")?,
            group_norm: f("nm_group_norm")?,
            iq2_grid: grid(&IQ2XXS_GRID)?,
            iq2s_grid: grid(&IQ2S_GRID)?,
            ksigns: ctx.upload_bytes(&KSIGNS_IQ2XS)?,
            _module: module,
        })
    }

    /// Quantize `x` (`cols`, a multiple of 32) to int8 blocks. `info` needs `cols / 4` bytes.
    pub fn quantize(&self, x: CuDevicePtr, info: CuDevicePtr, vals: CuDevicePtr, cols: usize) -> Result<(), String> {
        let cu = cols as u32;
        launch!(self, quant, (cu / 32).div_ceil(8), 256, x, info, vals, cu)
    }

    /// `y = W x` for a repacked `W` and a quantized `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv(&self, qt: QuantType, w: CuDevicePtr, info: CuDevicePtr, vals: CuDevicePtr, y: CuDevicePtr, rows: usize, cols: usize) -> Result<(), String> {
        let (ru, cu) = (rows as u32, cols as u32);
        match qt {
            QuantType::Q2_0 => launch!(self, gemv_q2, ru.div_ceil(8), 256, w, info, vals, y, ru, cu),
            QuantType::IQ4_NL => launch!(self, gemv_iq4, ru.div_ceil(8), 256, w, info, vals, y, ru, cu),
            other => Err(format!("no repacked GEMV for {}", other.name())),
        }
    }
}

/// Expert matrices and their routed selection, for `NemotronKernels::expert_gemv`.
#[derive(Clone, Copy)]
pub struct Experts {
    pub qt: QuantType,
    /// Expert 0, followed by the others every `stride` bytes.
    pub base: CuDevicePtr,
    pub stride: u64,
    pub rows: usize,
    pub cols: usize,
}

/// Buffers of `expert_gemv`. Slot `e` reads the input starting `(e / group) * in_room` elements
/// into what `quantize_for` wrote and writes `y` from element `e * out_room`.
#[derive(Clone, Copy)]
pub struct ExpertIo {
    pub info: CuDevicePtr,
    pub vals: CuDevicePtr,
    pub in_room: usize,
    pub group: u32,
    pub y: CuDevicePtr,
    pub out_room: usize,
}

impl NemotronKernels<'_> {
    /// Quantize the input of `expert_gemv`; the layout of `info` depends on the format.
    pub fn quantize_for(&self, qt: QuantType, x: CuDevicePtr, info: CuDevicePtr, vals: CuDevicePtr, cols: usize) -> Result<(), String> {
        if matches!(qt, QuantType::Q2_0 | QuantType::IQ4_NL) {
            return self.quantize(x, info, vals, cols);
        }
        let cu = cols as u32;
        launch!(self, quant_q8, (cu / 32).div_ceil(8), 256, x, info, vals, cu)
    }

    /// `y = E[ids[e]] x` for the first `count` slots at once, with `ids` read on the GPU. A shared
    /// matrix is a bank with stride 0, so a batch of tokens multiplies it in one launch.
    pub fn expert_gemv(&self, e: Experts, ids: CuDevicePtr, count: u32, io: ExpertIo) -> Result<(), String> {
        let (ru, cu) = (e.rows as u32, e.cols as u32);
        let (w, s) = (e.base, e.stride);
        let ExpertIo { info, vals, y, .. } = io;
        let blocks = ru.div_ceil(8);
        let grid = blocks * count;
        // One f32 scale per 32 elements, plus the input sum for the repacked formats.
        let per_block = if matches!(e.qt, QuantType::Q2_0 | QuantType::IQ4_NL) { 8 } else { 4 };
        let group = io.group;
        let (sstep, vstep, ystep) = ((io.in_room / 32 * per_block) as u32, io.in_room as u32, (io.out_room * 4) as u32);
        match e.qt {
            QuantType::Q2_0 => launch!(self, exp_q2, grid, 256, w, info, vals, y, ru, cu, ids, s, blocks, group, sstep, vstep, ystep),
            QuantType::IQ4_NL => launch!(self, exp_iq4, grid, 256, w, info, vals, y, ru, cu, ids, s, blocks, group, sstep, vstep, ystep),
            QuantType::IQ2_XXS => {
                let (g, k) = (self.iq2_grid.ptr, self.ksigns.ptr);
                launch!(self, exp_iq2_xxs, grid, 256, w, info, vals, y, g, k, ru, cu, ids, s, blocks, group, sstep, vstep, ystep)
            }
            QuantType::IQ2_S => {
                let g = self.iq2s_grid.ptr;
                launch!(self, exp_iq2_s, grid, 256, w, info, vals, y, g, ru, cu, ids, s, blocks, group, sstep, vstep, ystep)
            }
            other => Err(format!("no expert kernel for {}", other.name())),
        }
    }

    /// RMSNorm of `rows` vectors of `n`, each buffer with its own row stride in elements.
    #[allow(clippy::too_many_arguments)]
    pub fn norm(&self, out: CuDevicePtr, x: CuDevicePtr, w: CuDevicePtr, n: usize, x_stride: usize, out_stride: usize, rows: usize, eps: f32) -> Result<(), String> {
        let (nu, xs, os) = (n as u32, x_stride as u32, out_stride as u32);
        launch!(self, norm, rows as u32, 256, out, x, w, nu, xs, os, eps)
    }

    /// Router logits: `y[t] = W x[t]` for the 128 x `cols` F32 `W`; `y` rows are 128 long.
    pub fn gate(&self, w: CuDevicePtr, x: CuDevicePtr, y: CuDevicePtr, cols: usize, x_stride: usize, batch: usize) -> Result<(), String> {
        let (cu, xs) = (cols as u32, x_stride as u32);
        launch!(self, gate, 16 * batch as u32, 256, w, x, y, cu, xs)
    }

    /// `relu(x)^2` of the first `n` elements of each row.
    pub fn relu_sqr(&self, out: CuDevicePtr, x: CuDevicePtr, n: usize, x_stride: usize, out_stride: usize, rows: usize) -> Result<(), String> {
        let (nu, xs, os) = (n as u32, x_stride as u32, out_stride as u32);
        launch!(self, relu_sqr, (nu.div_ceil(256) * rows as u32), 256, out, x, nu, xs, os)
    }

    /// Top 6 of 128 experts per token: `ids` gets 6 u32, `weights` 6 f32 for each.
    pub fn route(&self, logits: CuDevicePtr, bias: CuDevicePtr, ids: CuDevicePtr, weights: CuDevicePtr, batch: usize) -> Result<(), String> {
        launch!(self, route, batch as u32, 128, logits, bias, ids, weights)
    }

    /// `x += shared + sum(weights[e] * down[e])` over each token's 6 routed experts.
    pub fn combine(&self, x: CuDevicePtr, shared: CuDevicePtr, down: CuDevicePtr, weights: CuDevicePtr, n: usize, batch: usize) -> Result<(), String> {
        let nu = n as u32;
        launch!(self, combine, (nu.div_ceil(256) * batch as u32), 256, x, shared, down, weights, nu)
    }

    /// Causal depthwise 4-tap convolution + SiLU over `batch` tokens; `hist` holds `3 n` f32.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_conv(&self, x: CuDevicePtr, hist: CuDevicePtr, w: CuDevicePtr, bias: CuDevicePtr, out: CuDevicePtr, n: usize, batch: usize, x_stride: usize) -> Result<(), String> {
        let (nu, bu, xs) = (n as u32, batch as u32, x_stride as u32);
        launch!(self, mamba_conv, nu.div_ceil(256), 256, x, hist, w, bias, out, nu, bu, xs)
    }

    /// State update and output of 64 heads of 64 channels, 128 states each, gated by `silu(z)`,
    /// for `batch` tokens in order. Strides are in elements.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_ssm(&self, conv: CuDevicePtr, dt: CuDevicePtr, dt_bias: CuDevicePtr, a: CuDevicePtr, d: CuDevicePtr, z: CuDevicePtr, state: CuDevicePtr, y: CuDevicePtr, batch: usize, conv_stride: usize, in_stride: usize, y_stride: usize) -> Result<(), String> {
        let (bu, cs, is, ys) = (batch as u32, conv_stride as u32, in_stride as u32, y_stride as u32);
        launch!(self, mamba_ssm, 64, 256, conv, dt, dt_bias, a, d, z, state, y, bu, cs, is, ys)
    }

    /// RMSNorm of each token's 8 groups of 512, each group with its own weight row.
    pub fn group_norm(&self, out: CuDevicePtr, x: CuDevicePtr, w: CuDevicePtr, eps: f32, batch: usize) -> Result<(), String> {
        launch!(self, group_norm, 8 * batch as u32, 256, out, x, w, eps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lmx_core::quant::dequantize_row;

    pub(crate) fn random(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    fn upload<'c>(ctx: &'c CudaContext, v: &[f32]) -> crate::driver::GpuBuf<'c> {
        ctx.upload_vec_f32(v).unwrap()
    }

    #[test]
    fn repacked_gemvs_match_the_cpu_decoder() {
        let Ok(ctx) = CudaContext::new(0) else { return };
        let k = NemotronKernels::compile(&ctx).unwrap();
        let mut rng = random(7);
        for (qt, cols, rows) in [(QuantType::Q2_0, 2688, 37), (QuantType::Q2_0, 1856, 16), (QuantType::IQ4_NL, 2688, 37), (QuantType::IQ4_NL, 10304, 9), (QuantType::IQ4_NL, 4096, 8)] {
            let (rb, prb) = (qt.row_bytes(cols), repacked_row_bytes(qt, cols));
            let mut raw = vec![0u8; rb * rows];
            raw.iter_mut().for_each(|b| *b = rng() as u8);
            for blk in raw.chunks_exact_mut(18) {
                let d = lmx_core::f32_to_f16(0.01 + (rng() % 100) as f32 * 0.001);
                blk[..2].copy_from_slice(&d.to_le_bytes());
            }
            let x: Vec<f32> = (0..cols).map(|_| (rng() % 2001) as f32 / 1000.0 - 1.0).collect();
            // The reference sees the input the way the kernel does: int8 per 32 elements.
            let xq: Vec<f32> = x
                .chunks(32)
                .flat_map(|c| {
                    let amax = c.iter().fold(0f32, |m, v| m.max(v.abs()));
                    c.iter().map(move |v| (v * (127.0 / amax)).round_ties_even().clamp(-127.0, 127.0) * (amax / 127.0))
                })
                .collect();
            let mut packed = vec![0u8; prb * rows];
            let mut row = vec![0f32; cols];
            let mut want = vec![0f32; rows];
            for r in 0..rows {
                let src = &raw[r * rb..(r + 1) * rb];
                repack_row(qt, src, &mut packed[r * prb..(r + 1) * prb], cols);
                dequantize_row(qt, src, &mut row);
                want[r] = row.iter().zip(&xq).map(|(a, b)| a * b).sum();
            }
            let w = ctx.upload_bytes(&packed).unwrap();
            let xb = upload(&ctx, &x);
            let info = ctx.alloc(cols / 4).unwrap();
            let vals = ctx.alloc(cols).unwrap();
            let y = ctx.alloc(rows * 4).unwrap();
            k.quantize(xb.ptr, info.ptr, vals.ptr, cols).unwrap();
            k.gemv(qt, w.ptr, info.ptr, vals.ptr, y.ptr, rows, cols).unwrap();
            let got = ctx.download_vec_f32(&y, rows).unwrap();
            for (r, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 1e-3 + w.abs() * 2e-4, "{} cols={cols} row={r}: {g} vs {w}", qt.name());
            }
        }
    }

    fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= tol + w.abs() * tol, "{what} [{i}]: {g} vs {w}");
        }
    }

    #[test]
    fn batched_experts_match_their_direct_kernels() {
        let Ok(ctx) = CudaContext::new(0) else { return };
        let k = NemotronKernels::compile(&ctx).unwrap();
        let direct = crate::GpuKernels::compile(&ctx).unwrap();
        let mut rng = random(11);
        let (rows, cols, pick) = (24usize, 2816usize, 5u32);
        for qt in [QuantType::Q2_0, QuantType::IQ2_XXS, QuantType::IQ2_S] {
            let rb = qt.row_bytes(cols);
            let mut gguf = vec![0u8; rb * rows * 8];
            gguf.iter_mut().for_each(|b| *b = rng() as u8);
            for blk in gguf.chunks_exact_mut(qt.block_bytes()) {
                let d = lmx_core::f32_to_f16(0.01 + (rng() % 100) as f32 * 0.001);
                blk[..2].copy_from_slice(&d.to_le_bytes());
            }
            let (one, raw) = if qt == QuantType::Q2_0 {
                let prb = repacked_row_bytes(qt, cols);
                let mut packed = vec![0u8; prb * rows * 8];
                for (src, dst) in gguf.chunks_exact(rb).zip(packed.chunks_exact_mut(prb)) {
                    repack_row(qt, src, dst, cols);
                }
                (prb * rows, packed)
            } else {
                (rb * rows, gguf)
            };
            let picks = [7u32, pick, 1];
            let x: Vec<f32> = (0..cols * picks.len()).map(|_| (rng() % 2001) as f32 / 1000.0 - 1.0).collect();
            let all = ctx.upload_bytes(&raw).unwrap();
            let ids = ctx.upload_bytes(&picks.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let xb = upload(&ctx, &x);
            let info = ctx.alloc(x.len() / 4).unwrap();
            let vals = ctx.alloc(x.len()).unwrap();
            let y = ctx.alloc(picks.len() * 32 * 4).unwrap();
            k.quantize_for(qt, xb.ptr, info.ptr, vals.ptr, x.len()).unwrap();
            let e = Experts { qt, base: all.ptr, stride: one as u64, rows, cols };
            for in_room in [0, cols] {
                let io = ExpertIo { info: info.ptr, vals: vals.ptr, in_room, group: 1, y: y.ptr, out_room: 32 };
                k.expert_gemv(e, ids.ptr, picks.len() as u32, io).unwrap();
                let got = ctx.download_vec_f32(&y, picks.len() * 32).unwrap();
                for (slot, &id) in picks.iter().enumerate() {
                    let want_w = ctx.upload_bytes(&raw[one * id as usize..one * (id as usize + 1)]).unwrap();
                    let input = xb.ptr + (slot * in_room * 4) as u64;
                    let want_y = ctx.alloc(rows * 4).unwrap();
                    if qt == QuantType::Q2_0 {
                        let (info1, vals1) = (ctx.alloc(cols / 4).unwrap(), ctx.alloc(cols).unwrap());
                        k.quantize(input, info1.ptr, vals1.ptr, cols).unwrap();
                        k.gemv(qt, want_w.ptr, info1.ptr, vals1.ptr, want_y.ptr, rows, cols).unwrap();
                    } else {
                        direct.gemv(qt, want_w.ptr, input, want_y.ptr, rows, cols).unwrap();
                    }
                    let want = ctx.download_vec_f32(&want_y, rows).unwrap();
                    assert!(want.iter().any(|&v| v != 0.0));
                    close(qt.name(), &got[slot * 32..slot * 32 + rows], &want, 1e-4);
                }
            }
        }
    }

    #[test]
    fn mamba_and_moe_ops_match_the_cpu() {
        let Ok(ctx) = CudaContext::new(0) else { return };
        let k = NemotronKernels::compile(&ctx).unwrap();
        let mut rng = random(13);
        let mut vec = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| ((rng() % 2001) as f32 / 1000.0 - 1.0) * scale).collect() };
        let silu = |v: f32| v / (1.0 + (-v).exp());
        const B: usize = 3;

        // Convolution over two batches, so the history carries over.
        let (n, inner, xs) = (6144usize, 4096usize, 10304usize);
        let (w, bias) = (vec(n * 4, 0.7), vec(n, 0.3));
        let (wb, bb) = (upload(&ctx, &w), upload(&ctx, &bias));
        let hist = upload(&ctx, &vec![0.0; 3 * n]);
        let out = ctx.alloc(B * n * 4).unwrap();
        let mut past = vec![vec![0.0f32; n]; 3];
        for _ in 0..2 {
            let x = vec(B * xs, 1.0);
            let xb = upload(&ctx, &x);
            k.mamba_conv(xb.ptr, hist.ptr, wb.ptr, bb.ptr, out.ptr, n, B, xs).unwrap();
            let mut want = Vec::new();
            for row in x.chunks(xs) {
                want.extend((0..n).map(|c| silu(bias[c] + (0..3).map(|t| w[c * 4 + t] * past[t][c]).sum::<f32>() + w[c * 4 + 3] * row[c])));
                past.remove(0);
                past.push(row[..n].to_vec());
            }
            close("conv", &ctx.download_vec_f32(&out, B * n).unwrap(), &want, 2e-5);
        }

        // SSM over two batches.
        let (mut dtb, a, d) = (vec(64, 4.0), vec(64, 2.0), vec(64, 1.0));
        dtb[0] = 30.0; // softplus above its linear threshold
        let a: Vec<f32> = a.iter().map(|v| -v.abs()).collect();
        let (dtbg, ag, dg) = (upload(&ctx, &dtb), upload(&ctx, &a), upload(&ctx, &d));
        let state = upload(&ctx, &vec![0.0; inner * 128]);
        let y = ctx.alloc(B * inner * 4).unwrap();
        let mut st = vec![0.0f32; inner * 128];
        for _ in 0..2 {
            let (conv, dt, z) = (vec(B * n, 0.5), vec(B * xs, 4.0), vec(B * xs, 3.0));
            let (cb, dtg, zg) = (upload(&ctx, &conv), upload(&ctx, &dt), upload(&ctx, &z));
            k.mamba_ssm(cb.ptr, dtg.ptr, dtbg.ptr, ag.ptr, dg.ptr, zg.ptr, state.ptr, y.ptr, B, n, xs, inner).unwrap();
            let mut want = vec![0.0f32; B * inner];
            for t in 0..B {
                let conv = &conv[t * n..];
                for c in 0..inner {
                    let (h, g) = (c / 64, c / 512);
                    let dtsp = (dt[t * xs + h] + dtb[h]) as f64;
                    let dtsp = if dtsp > 20.0 { dtsp } else { dtsp.exp().ln_1p() } as f32;
                    let da = (dtsp * a[h]).exp();
                    let mut sum = 0.0;
                    for s in 0..128 {
                        let v = &mut st[c * 128 + s];
                        *v = *v * da + conv[inner + g * 128 + s] * conv[c] * dtsp;
                        sum += conv[inner + 1024 + g * 128 + s] * *v;
                    }
                    want[t * inner + c] = silu(z[t * xs + c]) * (sum + conv[c] * d[h]);
                }
            }
            let got = ctx.download_vec_f32(&y, B * inner).unwrap();
            let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= top * 2e-4, "ssm [{i}]: {g} vs {w}");
            }
        }

        // Grouped RMSNorm.
        let (x, gw) = (vec(B * inner, 5.0), vec(inner, 2.0));
        let (xb, gwb) = (upload(&ctx, &x), upload(&ctx, &gw));
        let out = ctx.alloc(B * inner * 4).unwrap();
        k.group_norm(out.ptr, xb.ptr, gwb.ptr, 1e-5, B).unwrap();
        let rms = |x: &[f32]| 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-5).sqrt();
        let want: Vec<f32> = x
            .chunks(512)
            .enumerate()
            .flat_map(|(g, x)| {
                let scale = rms(x);
                x.iter().zip(&gw[g % 8 * 512..]).map(move |(v, w)| v * scale * w)
            })
            .collect();
        close("group_norm", &ctx.download_vec_f32(&out, B * inner).unwrap(), &want, 2e-5);

        // RMSNorm, router and squared ReLU with their row strides.
        let (cols, stride) = (2688usize, 2816usize);
        let (x, w, gate) = (vec(B * stride, 3.0), vec(cols, 2.0), vec(128 * cols, 0.1));
        let (xb, wb, gb) = (upload(&ctx, &x), upload(&ctx, &w), upload(&ctx, &gate));
        let out = ctx.alloc(B * cols * 4).unwrap();
        k.norm(out.ptr, xb.ptr, wb.ptr, cols, stride, cols, B, 1e-5).unwrap();
        let want: Vec<f32> = x
            .chunks(stride)
            .flat_map(|row| {
                let scale = rms(&row[..cols]);
                row[..cols].iter().zip(&w).map(move |(v, w)| v * scale * w)
            })
            .collect();
        close("norm", &ctx.download_vec_f32(&out, B * cols).unwrap(), &want, 2e-5);
        let y = ctx.alloc(B * 128 * 4).unwrap();
        k.gate(gb.ptr, xb.ptr, y.ptr, cols, stride, B).unwrap();
        let want: Vec<f32> = x
            .chunks(stride)
            .flat_map(|row| gate.chunks(cols).map(move |g| g.iter().zip(row).map(|(g, v)| g * v).sum::<f32>()))
            .collect();
        close("gate", &ctx.download_vec_f32(&y, B * 128).unwrap(), &want, 2e-4);
        k.relu_sqr(out.ptr, xb.ptr, cols, stride, cols, B).unwrap();
        let want: Vec<f32> = x.chunks(stride).flat_map(|row| row[..cols].iter().map(|v| v.max(0.0) * v.max(0.0))).collect();
        close("relu_sqr", &ctx.download_vec_f32(&out, B * cols).unwrap(), &want, 1e-6);

        // Routing and mixing.
        let (logits, bias) = (vec(B * 128, 6.0), vec(128, 0.4));
        let (lb, bb) = (upload(&ctx, &logits), upload(&ctx, &bias));
        let ids = ctx.alloc(B * 24).unwrap();
        let weights = ctx.alloc(B * 24).unwrap();
        k.route(lb.ptr, bb.ptr, ids.ptr, weights.ptr, B).unwrap();
        let (mut want_ids, mut want_w) = (Vec::new(), Vec::new());
        for row in logits.chunks(128) {
            let prob: Vec<f32> = row.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
            let mut order: Vec<usize> = (0..128).collect();
            order.sort_by(|&a, &b| (prob[b] + bias[b]).total_cmp(&(prob[a] + bias[a])));
            let top = &order[..6];
            let total: f32 = top.iter().map(|&i| prob[i]).sum();
            want_w.extend(top.iter().map(|&i| prob[i] / total * 2.5));
            want_ids.extend_from_slice(top);
        }
        let got_ids: Vec<usize> = ctx.download_vec_f32(&ids, B * 6).unwrap().iter().map(|v| v.to_bits() as usize).collect();
        assert_eq!(got_ids, want_ids);
        close("route weights", &ctx.download_vec_f32(&weights, B * 6).unwrap(), &want_w, 2e-5);

        let (x, shared, down) = (vec(B * cols, 1.0), vec(B * cols, 1.0), vec(B * 6 * cols, 1.0));
        let (xb, sb, db) = (upload(&ctx, &x), upload(&ctx, &shared), upload(&ctx, &down));
        k.combine(xb.ptr, sb.ptr, db.ptr, weights.ptr, cols, B).unwrap();
        let want: Vec<f32> = (0..B * cols)
            .map(|i| {
                let (t, r) = (i / cols, i % cols);
                x[i] + shared[i] + (0..6).map(|e| want_w[t * 6 + e] * down[(t * 6 + e) * cols + r]).sum::<f32>()
            })
            .collect();
        close("combine", &ctx.download_vec_f32(&xb, B * cols).unwrap(), &want, 2e-5);
    }
}
