//! Loading of the Neutrino 2 tensors: everything stays resident in VRAM.

use lmx_core::quant::dequantize_row;
use lmx_cuda::{CudaContext, GpuBuf, NfMatrix};
use lmx_io::{DirectFileReader, GgufFile, TensorInfo};
use std::sync::Arc;

pub const EMBD: usize = 2304;
pub const FF: usize = 1152;
pub const QK: usize = 3072;
pub const KV: usize = 1024;
pub const HEADS: usize = 24;
pub const HEAD_DIM: usize = 128;
pub const REL: usize = 16;
pub const EXPERTS: usize = 128;
pub const ACTIVE: usize = 8;
pub const CTRL: usize = 64;
pub const LAYERS: usize = 24;
/// Bytes kept past packed data so bit readers never touch unmapped memory.
const PAD: usize = 256;

/// Rotation `R` of an NF or trellis matrix: `R^T x = (Q (x) H)(sign .* x)`.
pub struct Rotation<'a> {
    pub sign: GpuBuf<'a>,
    pub q: GpuBuf<'a>,
    pub qn: usize,
    pub h: usize,
}

pub struct Nf<'a> {
    _data: GpuBuf<'a>,
    pub m: NfMatrix,
}

/// Low-rank residual `y += A (B x)` of an NF matrix, applied to the unrotated input.
pub struct Corr<'a> {
    pub a: GpuBuf<'a>,
    pub b: GpuBuf<'a>,
    pub rank: usize,
}

pub struct Expert<'a> {
    pub data: GpuBuf<'a>,
    pub index: GpuBuf<'a>,
    pub scale: GpuBuf<'a>,
    pub rot: Rotation<'a>,
}

pub struct Control<'a> {
    pub down: GpuBuf<'a>,
    pub gain: GpuBuf<'a>,
    pub forget: GpuBuf<'a>,
}

pub struct Layer<'a> {
    /// Global layers: three depth queries, per-input norms and dynamic K/V convolutions.
    pub global: bool,
    pub attn_norm: Option<GpuBuf<'a>>,
    pub inp_norm: Option<[GpuBuf<'a>; 3]>,
    pub conv_proj: Option<[GpuBuf<'a>; 2]>,
    pub attn_query: Option<GpuBuf<'a>>,
    pub ffn_query: GpuBuf<'a>,
    pub ffn_norm: GpuBuf<'a>,
    pub gate_inp: GpuBuf<'a>,
    pub attn_post_conv: GpuBuf<'a>,
    pub ffn_post_conv: GpuBuf<'a>,
    pub k_conv: GpuBuf<'a>,
    pub v_conv: GpuBuf<'a>,
    pub q_clip: GpuBuf<'a>,
    pub rel_clip: GpuBuf<'a>,
    pub rel_bias: GpuBuf<'a>,
    pub sink: GpuBuf<'a>,
    pub exp_bias: GpuBuf<'a>,
    pub wq: Nf<'a>,
    pub wk: Nf<'a>,
    pub wv: Nf<'a>,
    pub gate: Nf<'a>,
    pub rel: Nf<'a>,
    pub wo: Nf<'a>,
    pub q_rot: Rotation<'a>,
    pub wo_rot: Rotation<'a>,
    pub q_corr: Option<Corr<'a>>,
    pub wo_corr: Option<Corr<'a>>,
    pub gate_up: Expert<'a>,
    pub down: Expert<'a>,
    pub msg_query: Option<GpuBuf<'a>>,
    /// Q, K, V and FFN stream controls of loop layers.
    pub controls: Option<Vec<Control<'a>>>,
}

pub struct Loader<'a, 'g> {
    pub ctx: &'a CudaContext,
    pub gguf: &'g GgufFile,
    pub readers: Vec<Arc<DirectFileReader>>,
}

impl<'a, 'g> Loader<'a, 'g> {
    fn info(&self, name: &str, elems: usize) -> Result<&'g TensorInfo, String> {
        let t = self.gguf.require_tensor(name)?;
        if elems != 0 && t.n_elems() != elems as u64 {
            return Err(format!("tensor '{name}' has {} elements, expected {elems}", t.n_elems()));
        }
        Ok(t)
    }

    /// Upload a tensor's bytes unchanged.
    pub fn raw(&self, name: &str) -> Result<GpuBuf<'a>, String> {
        let t = self.info(name, 0)?;
        let total = t.byte_len as usize;
        let buf = self.ctx.alloc(total + PAD)?;
        let chunk = (8 * 1024 * 1024usize).min(total.max(1));
        let mut tmp = vec![0u8; chunk];
        let mut off = 0usize;
        while off < total {
            let take = (total - off).min(chunk);
            self.readers[t.shard_idx].read_exact_at(t.file_offset + off as u64, &mut tmp[..take])?;
            self.ctx.upload_sync(buf.ptr + off as u64, &tmp[..take])?;
            off += take;
        }
        self.ctx.upload_sync(buf.ptr + total as u64, &[0u8; PAD])?;
        Ok(buf)
    }

    /// Upload any float tensor as f32.
    pub fn f32(&self, name: &str, elems: usize) -> Result<GpuBuf<'a>, String> {
        let t = self.info(name, elems)?;
        let qt = t.require_quant()?;
        let cols = t.dims.first().copied().unwrap_or(0);
        if cols == 0 || t.n_elems() % cols as u64 != 0 {
            return Err(format!("tensor '{name}' has an invalid row layout"));
        }
        // One read per tensor: unbuffered reads of single rows made loading take most of a minute.
        let mut raw = vec![0u8; t.byte_len as usize];
        self.readers[t.shard_idx].read_exact_at(t.file_offset, &mut raw)?;
        let mut out = vec![0.0f32; t.n_elems() as usize];
        for (src, dst) in raw.chunks_exact(qt.row_bytes(cols)).zip(out.chunks_exact_mut(cols)) {
            dequantize_row(qt, src, dst);
        }
        self.ctx.upload_vec_f32(&out)
    }

    fn rotation(&self, prefix: &str, n: usize) -> Result<Rotation<'a>, String> {
        let q_name = format!("{prefix}rot_q");
        let t = self.info(&q_name, 0)?;
        let qn = t.dims[0];
        if qn == 0 || n % qn != 0 || !(n / qn).is_power_of_two() || n / qn > 1024 {
            return Err(format!("unsupported rotation '{q_name}' of size {qn} for {n}"));
        }
        Ok(Rotation { sign: self.f32(&format!("{prefix}rot_sign"), n)?, q: self.f32(&q_name, qn * qn)?, qn, h: n / qn })
    }

    pub fn nf(&self, name: &str, rows: usize, cols: usize) -> Result<Nf<'a>, String> {
        let t = self.info(name, 0)?;
        let bad = || format!("tensor '{name}' has an unsupported NF layout {:?}", t.dims);
        let &[ne0, ne1, ne2] = t.dims.as_slice() else { return Err(bad()) };
        if ne1 == 0 || cols % ne1 != 0 || ne2 * 32 != rows || ne0 <= 16 {
            return Err(bad());
        }
        let group = cols / ne1;
        let bits = (ne0 - 16) / group;
        if group % 32 != 0 || (ne0 - 16) % group != 0 || !(3..=5).contains(&bits) || cols > 3072 {
            return Err(bad());
        }
        let data = self.raw(name)?;
        let m = NfMatrix { data: data.ptr, rows, group: group as u32, ngroups: ne1 as u32, bits: bits as u32 };
        Ok(Nf { _data: data, m })
    }

    fn corr(&self, prefix: &str, rows: usize, cols: usize) -> Result<Option<Corr<'a>>, String> {
        let a_name = format!("{prefix}corr_a");
        let Some(a) = self.gguf.tensor(&a_name) else { return Ok(None) };
        let rank = a.dims[0];
        Ok(Some(Corr { a: self.f32(&a_name, rank * rows)?, b: self.f32(&format!("{prefix}corr_b"), rank * cols)?, rank }))
    }

    fn expert(&self, prefix: &str, rows: usize, cols: usize) -> Result<Expert<'a>, String> {
        Ok(Expert {
            data: self.raw(&format!("{prefix}tb_data"))?,
            index: self.raw(&format!("{prefix}tb_index"))?,
            scale: self.f32(&format!("{prefix}tb_scale"), rows * EXPERTS)?,
            rot: self.rotation(&format!("{prefix}tb_"), cols)?,
        })
    }

    pub fn output_rotation(&self) -> Result<Rotation<'a>, String> {
        self.rotation("output.nf_", EMBD)
    }

    pub fn layer(&self, il: usize, looped: bool) -> Result<Layer<'a>, String> {
        let p = |s: &str| format!("blk.{il}.{s}");
        let w = |s: &str, n: usize| self.f32(&format!("blk.{il}.{s}.weight"), n);
        let has = |s: &str| self.gguf.tensor(&format!("blk.{il}.{s}.weight")).is_some();
        let global = has("attn_q_inp_norm");
        let controls = if looped {
            let mut v = Vec::with_capacity(4);
            for c in ["q", "k", "v", "ffn"] {
                v.push(Control {
                    down: w(&format!("loop_{c}_ctrl_down"), 2 * EMBD * CTRL)?,
                    gain: w(&format!("loop_{c}_ctrl_gain"), CTRL * EMBD)?,
                    forget: w(&format!("loop_{c}_ctrl_forget"), CTRL * EMBD)?,
                });
            }
            Some(v)
        } else {
            None
        };
        Ok(Layer {
            global,
            attn_norm: if global { None } else { Some(w("attn_norm", EMBD)?) },
            inp_norm: if global { Some([w("attn_q_inp_norm", EMBD)?, w("attn_k_inp_norm", EMBD)?, w("attn_v_inp_norm", EMBD)?]) } else { None },
            conv_proj: if global { Some([w("attn_k_conv_proj", 32 * EMBD)?, w("attn_v_conv_proj", 32 * EMBD)?]) } else { None },
            attn_query: if il > 0 { Some(w("attn_res_query", if global { 3 * EMBD } else { EMBD })?) } else { None },
            ffn_query: w("ffn_res_query", EMBD)?,
            ffn_norm: w("ffn_norm", EMBD)?,
            gate_inp: w("ffn_gate_inp", EXPERTS * EMBD)?,
            attn_post_conv: w("attn_post_conv", 4 * EMBD)?,
            ffn_post_conv: w("ffn_post_conv", 4 * EMBD)?,
            k_conv: w("attn_k_conv", 4 * KV)?,
            v_conv: w("attn_v_conv", 4 * KV)?,
            q_clip: w("attn_q_clip", HEADS * HEAD_DIM)?,
            rel_clip: w("attn_rel_clip", HEADS * REL)?,
            rel_bias: w("attn_rel_bias", REL * 1024)?,
            sink: w("attn_sink_proj", HEADS * EMBD)?,
            exp_bias: self.f32(&p("exp_probs_b.bias"), EXPERTS)?,
            wq: self.nf(&p("attn_q.nf_data"), QK, EMBD)?,
            wk: self.nf(&p("attn_k.nf_data"), KV, EMBD)?,
            wv: self.nf(&p("attn_v.nf_data"), KV, EMBD)?,
            gate: self.nf(&p("attn_gate.nf_data"), QK, EMBD)?,
            rel: self.nf(&p("attn_rel.nf_data"), HEADS * REL, EMBD)?,
            wo: self.nf(&p("attn_output.nf_data"), EMBD, QK)?,
            q_rot: self.rotation(&p("attn_q.nf_"), EMBD)?,
            wo_rot: self.rotation(&p("attn_output.nf_"), QK)?,
            q_corr: self.corr(&p("attn_q."), QK, EMBD)?,
            wo_corr: self.corr(&p("attn_output."), EMBD, QK)?,
            gate_up: self.expert(&p("ffn_gate_up_exps."), 2 * FF, EMBD)?,
            down: self.expert(&p("ffn_down_exps."), EMBD, FF)?,
            msg_query: if looped { Some(w("loop_msg_query", 4 * EMBD)?) } else { None },
            controls,
        })
    }
}
