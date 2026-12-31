//! Launch wrappers for the Neutrino 2 (`inkling2_loop`) kernels, kept in their
//! own module so other architectures never pay to compile them.

use crate::driver::{CuDevicePtr, CudaContext, KernelFn, PtxModule};
use std::ffi::c_void;

macro_rules! launch {
    ($self:ident, $f:ident, $grid:expr, $block:expr, $($a:expr),+) => {{
        let mut args: Vec<*mut c_void> = vec![$(&$a as *const _ as *mut c_void),+];
        $self.ctx.launch($self.$f, $grid, ($block, 1, 1), 0, $self.ctx.compute_stream, &mut args)
    }};
}

/// Every kernel of the three PTX sources.
pub fn neutrino_ptx(sm_major: i32, sm_minor: i32) -> String {
    [
        crate::ptx::ptx_header(sm_major, sm_minor),
        crate::ptx_neutrino_vec::PTX_NEUTRINO_VEC,
        crate::ptx_neutrino_seq::PTX_NEUTRINO_SEQ,
        crate::ptx_neutrino_weights::PTX_NEUTRINO_WEIGHTS,
    ]
    .concat()
}

/// An NF-coded matrix in GPU memory.
#[derive(Clone, Copy, Debug)]
pub struct NfMatrix {
    pub data: CuDevicePtr,
    pub rows: usize,
    pub group: u32,
    pub ngroups: u32,
    pub bits: u32,
}

pub struct NeutrinoKernels<'a> {
    ctx: &'a CudaContext,
    _module: PtxModule<'a>,
    fwht: KernelFn,
    qmix: KernelFn,
    gemv_wide: KernelFn,
    gemv_tall: KernelFn,
    group_norm: KernelFn,
    gate: KernelFn,
    ctrl: KernelFn,
    situ: KernelFn,
    sum_slots: KernelFn,
    gather: KernelFn,
    top8: KernelFn,
    conv: KernelFn,
    mix: KernelFn,
    nf: KernelFn,
    trellis: KernelFn,
    kv_store: KernelFn,
    attn: KernelFn,
}

impl<'a> NeutrinoKernels<'a> {
    pub fn compile(ctx: &'a CudaContext) -> Result<Self, String> {
        let module = ctx.load_ptx(&neutrino_ptx(ctx.info.sm_major, ctx.info.sm_minor))?;
        let f = |n: &str| module.func(n);
        Ok(Self {
            ctx,
            fwht: f("n2_fwht")?,
            qmix: f("n2_qmix")?,
            gemv_wide: f("n2_gemv_wide")?,
            gemv_tall: f("n2_gemv_tall")?,
            group_norm: f("n2_group_norm")?,
            gate: f("n2_gate")?,
            ctrl: f("n2_ctrl")?,
            situ: f("n2_situ")?,
            sum_slots: f("n2_sum_slots")?,
            gather: f("n2_gather")?,
            top8: f("n2_top8")?,
            conv: f("n2_conv")?,
            mix: f("n2_mix")?,
            nf: f("n2_nf")?,
            trellis: f("n2_trellis")?,
            kv_store: f("n2_kv_store")?,
            attn: f("n2_attn")?,
            _module: module,
        })
    }

    /// `out = R^T x` for `batch` consecutive vectors of `qn * h`, using `tmp` as scratch.
    /// `R^T x = (Q (x) H)(sign .* x)` with `H` the normalized Hadamard of size `h`.
    #[allow(clippy::too_many_arguments)]
    pub fn rotate(&self, out: CuDevicePtr, tmp: CuDevicePtr, x: CuDevicePtr, sign: CuDevicePtr, q: CuDevicePtr, qn: usize, h: usize, batch: usize) -> Result<(), String> {
        let (hu, qu, bu) = (h as u32, qn as u32, batch as u32);
        let scale = 1.0f32 / (h as f32).sqrt();
        launch!(self, fwht, (qu, bu, 1), hu, tmp, x, sign, hu, scale)?;
        launch!(self, qmix, (((qn * h) as u32).div_ceil(128), bu, 1), 128, out, tmp, q, hu, qu)
    }

    /// `out = W x` (or `+=`) for few rows.
    pub fn gemv_wide(&self, out: CuDevicePtr, w: CuDevicePtr, x: CuDevicePtr, rows: usize, cols: usize, acc: bool) -> Result<(), String> {
        let (cu, au) = (cols as u32, acc as u32);
        launch!(self, gemv_wide, (rows as u32, 1, 1), 128, out, w, x, cu, au)
    }

    /// `out = W x` (or `+=`) for few columns.
    pub fn gemv_tall(&self, out: CuDevicePtr, w: CuDevicePtr, x: CuDevicePtr, rows: usize, cols: usize, acc: bool) -> Result<(), String> {
        let (ru, cu, au) = (rows as u32, cols as u32, acc as u32);
        launch!(self, gemv_tall, (ru.div_ceil(256), 1, 1), 256, out, w, x, ru, cu, au)
    }

    /// In place per group: `x .* mul`, clipped to norm `clip`, then times `*scale` when non-null.
    pub fn group_clip(&self, x: CuDevicePtr, mul: CuDevicePtr, groups: usize, width: usize, clip: f32, scale: CuDevicePtr) -> Result<(), String> {
        let (wu, mode) = (width as u32, 0u32);
        launch!(self, group_norm, (groups as u32, 1, 1), 128, x, mul, wu, clip, scale, mode)
    }

    /// In place RMS normalization per group.
    pub fn group_rms(&self, x: CuDevicePtr, groups: usize, width: usize, eps: f32) -> Result<(), String> {
        let (wu, mode, null) = (width as u32, 1u32, 0u64);
        launch!(self, group_norm, (groups as u32, 1, 1), 128, x, null, wu, eps, null, mode)
    }

    pub fn gate(&self, out: CuDevicePtr, a: CuDevicePtr, g: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        launch!(self, gate, (nu.div_ceil(256), 1, 1), 256, out, a, g, nu)
    }

    pub fn control(&self, cur: CuDevicePtr, forget: CuDevicePtr, gain: CuDevicePtr, msg: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        launch!(self, ctrl, (nu.div_ceil(256), 1, 1), 256, cur, forget, gain, msg, nu)
    }

    pub fn situ(&self, act: CuDevicePtr, gate_up: CuDevicePtr, ff: usize, slots: usize, beta: f32, linear_beta: f32) -> Result<(), String> {
        let (fu, su) = (ff as u32, slots as u32);
        launch!(self, situ, ((fu * su).div_ceil(256), 1, 1), 256, act, gate_up, fu, su, beta, linear_beta)
    }

    pub fn sum_slots(&self, out: CuDevicePtr, part: CuDevicePtr, n: usize, slots: usize) -> Result<(), String> {
        let (nu, su) = (n as u32, slots as u32);
        launch!(self, sum_slots, (nu.div_ceil(256), 1, 1), 256, out, part, nu, su)
    }

    /// `logits[t] = cap * tanh(result[pos[t]] / cap)`.
    pub fn gather(&self, logits: CuDevicePtr, result: CuDevicePtr, pos: CuDevicePtr, n: usize, cap: f32) -> Result<(), String> {
        let nu = n as u32;
        launch!(self, gather, (nu.div_ceil(256), 1, 1), 256, logits, result, pos, nu, cap)
    }

    /// Select 8 of 128 experts and their normalized weights.
    pub fn top8(&self, logits: CuDevicePtr, bias: CuDevicePtr, ids: CuDevicePtr, weights: CuDevicePtr, scale: f32) -> Result<(), String> {
        launch!(self, top8, (1, 1, 1), 128, logits, bias, ids, weights, scale)
    }

    /// 4-tap causal convolution; `dynamic` is null or 4 extra taps per 128 channels.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(&self, out: CuDevicePtr, x: CuDevicePtr, w: CuDevicePtr, dynamic: CuDevicePtr, hist: CuDevicePtr, pos: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let inv = 1.0f32 / if dynamic != 0 { 3.0 } else { 5.0f32.sqrt() };
        launch!(self, conv, (nu.div_ceil(256), 1, 1), 256, out, x, w, dynamic, hist, pos, nu, inv)
    }

    /// Depth mix of `states` (each `n` long) against `queries` query rows.
    pub fn mix(&self, out: CuDevicePtr, states: CuDevicePtr, q: CuDevicePtr, queries: usize, nstates: usize, n: usize) -> Result<(), String> {
        let (su, nu) = (nstates as u32, n as u32);
        launch!(self, mix, (queries as u32, 1, 1), 256, out, states, q, su, nu)
    }

    /// `out = W x` for an NF-coded `W`; `x` is already rotated.
    pub fn nf(&self, out: CuDevicePtr, w: NfMatrix, x: CuDevicePtr, table: CuDevicePtr, factors: &[f32; 3]) -> Result<(), String> {
        let factor = factors[(w.bits - 3) as usize];
        let acc = 0u32;
        launch!(self, nf, ((w.rows / 32) as u32, 1, 1), 192, out, w.data, x, table, w.bits, w.group, w.ngroups, factor, acc)
    }

    /// Trellis-coded GEMV over `slots` experts chosen by the GPU buffer `ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn trellis(
        &self,
        out: CuDevicePtr,
        data: CuDevicePtr,
        index: CuDevicePtr,
        scale: CuDevicePtr,
        codebook: CuDevicePtr,
        x: CuDevicePtr,
        ids: CuDevicePtr,
        weights: CuDevicePtr,
        tiles_per_row: usize,
        rows: usize,
        x_stride: usize,
        slots: usize,
    ) -> Result<(), String> {
        let (tpr, ru, xs) = (tiles_per_row as u32, rows as u32, x_stride as u32);
        launch!(self, trellis, (ru / 32, slots as u32, 1), 32 * tpr, out, data, index, scale, codebook, x, ids, weights, tpr, ru, xs)
    }

    /// Store this position's K and V (1024 values each) at `pos & mask`.
    pub fn kv_store(&self, kc: CuDevicePtr, vc: CuDevicePtr, k: CuDevicePtr, v: CuDevicePtr, pos: CuDevicePtr, mask: u32) -> Result<(), String> {
        launch!(self, kv_store, (4, 1, 1), 256, kc, vc, k, v, pos, mask)
    }

    /// 24-head attention over the cache; `window == 0` means all positions.
    #[allow(clippy::too_many_arguments)]
    pub fn attn(
        &self,
        out: CuDevicePtr,
        q: CuDevicePtr,
        kc: CuDevicePtr,
        vc: CuDevicePtr,
        r: CuDevicePtr,
        bias: CuDevicePtr,
        sinks: CuDevicePtr,
        scratch: CuDevicePtr,
        pos: CuDevicePtr,
        mask: u32,
        window: u32,
        stride: usize,
    ) -> Result<(), String> {
        let su = stride as u32;
        let scale = 1.0f32 / 128.0f32.sqrt();
        launch!(self, attn, (24, 1, 1), 128, out, q, kc, vc, r, bias, sinks, scratch, pos, mask, window, su, scale)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "writes the module for ptxas"]
    fn dump_ptx() {
        let path = std::env::var("LMX_PTX_OUT").expect("LMX_PTX_OUT");
        std::fs::write(path, super::neutrino_ptx(12, 0)).unwrap();
    }
}
