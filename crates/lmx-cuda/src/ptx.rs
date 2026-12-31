//! Clean-room PTX kernel library JIT-compiled by the NVIDIA driver at runtime (zero `nvcc`).
//! Targets Blackwell `sm_120` natively (with fallback target `sm_80` for Ampere/Ada GPUs).

use crate::driver::{CuDevicePtr, CudaContext, GpuBuf, KernelFn, PtxModule};
use lmx_core::{KvQuant, QuantType, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use std::ffi::c_void;

/// Module header for the running GPU architecture.
pub(crate) fn ptx_header(sm_major: i32, sm_minor: i32) -> &'static str {
    if sm_major >= 12 {
        ".version 8.7\n.target sm_120\n.address_size 64\n\n"
    } else if sm_major == 9 {
        ".version 8.4\n.target sm_90\n.address_size 64\n\n"
    } else if sm_major == 8 && sm_minor >= 9 {
        ".version 8.4\n.target sm_89\n.address_size 64\n\n"
    } else {
        ".version 8.4\n.target sm_80\n.address_size 64\n\n"
    }
}

pub fn build_ptx_source(sm_major: i32, sm_minor: i32) -> String {
    let header = ptx_header(sm_major, sm_minor);
    let mut s = String::with_capacity(140 * 1024);
    s.push_str(header);
    s.push_str(PTX_ELEMENTWISE);
    s.push_str(PTX_NORMS_AND_ROPE);
    s.push_str(PTX_ATTENTION_AND_GDN);
    s.push_str(&build_ptx_kv_quant());
    s.push_str(PTX_GEMV_FLOAT);
    s.push_str(PTX_GEMV_QUANTS);
    s.push_str(PTX_GEMV_IQ_EXT);
    s.push_str(PTX_GEMV_DP4A);
    s.push_str(&build_ptx_gemv_dp4a_ext());
    s.push_str(&crate::ptx_batch::build_ptx_batch_all());
    s.push_str(&crate::ptx_mma::build_ptx_mma_all());
    s
}

const PTX_ELEMENTWISE: &str = r#"
.visible .entry vec_zero_f32(
    .param .u64 p_dst,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd1, %r1, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], 0f00000000;
DONE:
    ret;
}

.visible .entry gdp_gates_f32(
    .param .u64 p_g_out,
    .param .u64 p_b_out,
    .param .u64 p_alpha,
    .param .u64 p_dt_b,
    .param .u64 p_ssm_a,
    .param .u64 p_beta,
    .param .u32 p_h,
    .param .u32 p_r,
    .param .f32 p_decay_min
) {
    .reg .pred %p<5>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_g_out];
    ld.param.u64 %rd1, [p_b_out];
    ld.param.u64 %rd2, [p_alpha];
    ld.param.u64 %rd3, [p_dt_b];
    ld.param.u64 %rd4, [p_ssm_a];
    ld.param.u64 %rd5, [p_beta];
    ld.param.u32 %r0, [p_h];
    ld.param.u32 %r1, [p_r];
    ld.param.f32 %f0, [p_decay_min];
    mul.lo.u32 %r2, %r0, %r1; // total beta = h * r
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %r3;
G_LOOP:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra B_INIT;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd2, %rd6; ld.global.f32 %f1, [%rd7];
    add.u64 %rd7, %rd3, %rd6; ld.global.f32 %f2, [%rd7];
    add.u64 %rd7, %rd4, %rd6; ld.global.f32 %f3, [%rd7];
    add.f32 %f1, %f1, %f2; // x = alpha + dt_b
    setp.gt.f32 %p1, %f1, 0f41A00000;
    @%p1 bra SP_BIG;
    mul.f32 %f4, %f1, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    lg2.approx.ftz.f32 %f4, %f4;
    mul.f32 %f4, %f4, 0f3F317218;
    bra SP_DONE;
SP_BIG:
    mov.f32 %f4, %f1;
SP_DONE:
    mul.f32 %f5, %f4, %f3; // g = softplus * ssm_a
    setp.lt.f32 %p2, %f0, 0f00000000;
    @!%p2 bra G_STORE;
    max.f32 %f5, %f5, %f0;
    min.f32 %f5, %f5, 0f00000000;
G_STORE:
    add.u64 %rd7, %rd0, %rd6;
    st.global.f32 [%rd7], %f5;
    add.u32 %r5, %r5, %r4;
    bra G_LOOP;
B_INIT:
    mov.u32 %r5, %r3;
B_LOOP:
    setp.ge.u32 %p3, %r5, %r2;
    @%p3 bra DONE;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd5, %rd6; ld.global.f32 %f6, [%rd7];
    mul.f32 %f7, %f6, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f7, %f7;
    add.f32 %f7, %f7, 0f3F800000;
    rcp.approx.ftz.f32 %f8, %f7;
    add.u64 %rd7, %rd1, %rd6;
    st.global.f32 [%rd7], %f8;
    add.u32 %r5, %r5, %r4;
    bra B_LOOP;
DONE:
    ret;
}

.visible .entry vec_copy_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<5>;
    .reg .f32 %f0;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd1, %rd2;
    add.u64 %rd4, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    st.global.f32 [%rd4], %f0;
DONE:
    ret;
}

.visible .entry vec_copy_v4_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n4
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r0, [p_n4];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd2, %r1, 16;
    add.u64 %rd3, %rd1, %rd2;
    add.u64 %rd4, %rd0, %rd2;
    ld.global.v4.f32 {%f0,%f1,%f2,%f3}, [%rd3];
    st.global.v4.f32 [%rd4], {%f0,%f1,%f2,%f3};
DONE:
    ret;
}

.visible .entry vec_add_f32(
    .param .u64 p_dst,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}

.visible .entry vec_axpy_f32(
    .param .u64 p_dst,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .f32 p_s,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.f32 %f3, [p_s];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    fma.rn.f32 %f2, %f1, %f3, %f0;
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}

.visible .entry vec_mul_f32(
    .param .u64 p_dst,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    mul.f32 %f2, %f0, %f1;
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}

.visible .entry vec_scale_f32(
    .param .u64 p_dst,
    .param .u64 p_a,
    .param .f32 p_s,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_a];
    ld.param.f32 %f1, [p_s];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd1, %rd2;
    add.u64 %rd4, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.f32 %f2, %f0, %f1;
    st.global.f32 [%rd4], %f2;
DONE:
    ret;
}

.visible .entry vec_silu_mul_f32(
    .param .u64 p_dst,
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<6>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_up];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    mul.f32 %f2, %f0, 0fBF800000;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f3, %f2;
    add.f32 %f3, %f3, 0f3F800000;
    rcp.approx.ftz.f32 %f4, %f3;
    mul.f32 %f5, %f0, %f4;
    mul.f32 %f5, %f5, %f1;
    st.global.f32 [%rd6], %f5;
DONE:
    ret;
}

.visible .entry vec_silu_mul_clamp_f32(
    .param .u64 p_dst,
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .f32 p_limit,
    .param .u32 p_n
) {
    // BailingMoE V3 SwiGLU with per-layer clamp (from BailingMoeV3MLP.forward):
    //   gate = silu(gate_proj(x));  gate = min(gate, limit)   (max-only clamp AFTER SiLU)
    //   up   = clamp(up_proj(x), -limit, +limit)               (both-sided clamp)
    //   out  = gate * up
    // limit <= 0 means no clamp (converter: `limit_list[i] or None`).
    .reg .pred %p0, %p1;
    .reg .u32 %r<4>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_up];
    ld.param.f32 %f6, [p_limit];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4]; // gate raw
    ld.global.f32 %f1, [%rd5]; // up raw
    // silu(gate) = gate / (1 + exp(-gate))
    mul.f32 %f2, %f0, 0fBF800000;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f3, %f2;
    add.f32 %f3, %f3, 0f3F800000;
    rcp.approx.ftz.f32 %f4, %f3;
    mul.f32 %f5, %f0, %f4; // f5 = silu(gate)
    // If limit > 0: gate = min(silu(gate), limit); up = clamp(up, -limit, +limit)
    setp.gt.f32 %p1, %f6, 0f00000000;
    @!%p1 bra NO_CLAMP;
    min.f32 %f5, %f5, %f6;       // gate = min(silu(gate), limit)
    mul.f32 %f7, %f6, 0fBF800000; // -limit
    max.f32 %f1, %f1, %f7;        // up = max(up, -limit)
    min.f32 %f1, %f1, %f6;        // up = min(up, +limit)
NO_CLAMP:
    mul.f32 %f5, %f5, %f1;
    st.global.f32 [%rd6], %f5;
DONE:
    ret;
}

.visible .entry vec_sigmoid_mul_f32(
    .param .u64 p_dst,
    .param .u64 p_x,
    .param .u64 p_gate,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_gate];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    mul.f32 %f2, %f1, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f3, %f2;
    add.f32 %f3, %f3, 0f3F800000;
    rcp.approx.ftz.f32 %f4, %f3;
    mul.f32 %f4, %f0, %f4;
    st.global.f32 [%rd6], %f4;
DONE:
    ret;
}

.visible .entry vec_relu_sqr_f32(
    .param .u64 p_dst,
    .param .u64 p_x,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_x];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd1, %rd2;
    add.u64 %rd4, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    max.f32 %f1, %f0, 0f00000000;
    mul.f32 %f2, %f1, %f1;
    st.global.f32 [%rd4], %f2;
DONE:
    ret;
}

.visible .entry vec_relu_sqr_clamp_f32(
    .param .u64 p_dst,
    .param .u64 p_x,
    .param .u32 p_n
) {
    // Mistral-5-Nano (nemochonk): (16.0 * tanh(max(x, 0.0) / 16.0))^2
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_x];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd1, %rd2;
    add.u64 %rd4, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    max.f32 %f1, %f0, 0f00000000;
    mul.f32 %f1, %f1, 0f3D800000;
    tanh.approx.f32 %f1, %f1;
    mul.f32 %f1, %f1, 0f41800000;
    mul.f32 %f2, %f1, %f1;
    st.global.f32 [%rd4], %f2;
DONE:
    ret;
}

.visible .entry hc_read_f32(
    .param .u64 p_out,
    .param .u64 p_streams,
    .param .u64 p_rw,
    .param .u32 p_nstream,
    .param .u32 p_nembd
) {
    .reg .pred %p0, %p1;
    .reg .u32 %r<6>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_streams];
    ld.param.u64 %rd2, [p_rw];
    ld.param.u32 %r0, [p_nstream];
    ld.param.u32 %r1, [p_nembd];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra DONE;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r5, 0;
LOOP:
    setp.ge.u32 %p1, %r5, %r0;
    @%p1 bra STORE;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    mad.lo.u32 %r3, %r5, %r1, %r2;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r5, %r5, 1;
    bra LOOP;
STORE:
    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd7, %rd0, %rd7;
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}

.visible .entry hc_write_f32(
    .param .u64 p_streams,
    .param .u64 p_mix,
    .param .u64 p_ww,
    .param .u64 p_upd,
    .param .u32 p_nstream,
    .param .u32 p_nembd
) {
    // mix is stored in GGUF [col=j, row=s] so mix[s * nstream + j] multiplies stream j -> stream s
    // Updates streams in place via registers per embedding dim d.
    .reg .pred %p0, %p1, %p2;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<16>;
    ld.param.u64 %rd0, [p_streams];
    ld.param.u64 %rd1, [p_mix];
    ld.param.u64 %rd2, [p_ww];
    ld.param.u64 %rd3, [p_upd];
    ld.param.u32 %r0, [p_nstream];
    ld.param.u32 %r1, [p_nembd];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra DONE;
    // Load upd[d]
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd3, %rd4;
    ld.global.f32 %f0, [%rd5];
    // Support up to 4 streams in registers directly (nemochonk=3).
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    add.u64 %rd6, %rd0, %rd4;
    ld.global.f32 %f1, [%rd6];
    mul.wide.u32 %rd7, %r1, 4;
    add.u64 %rd6, %rd6, %rd7;
    setp.gt.u32 %p1, %r0, 1;
    @%p1 ld.global.f32 %f2, [%rd6];
    add.u64 %rd6, %rd6, %rd7;
    setp.gt.u32 %p1, %r0, 2;
    @%p1 ld.global.f32 %f3, [%rd6];
    add.u64 %rd6, %rd6, %rd7;
    setp.gt.u32 %p1, %r0, 3;
    @%p1 ld.global.f32 %f4, [%rd6];
    mov.u32 %r5, 0;
SLOOP:
    setp.ge.u32 %p1, %r5, %r0;
    @%p1 bra DONE;
    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.f32 %f5, [%rd8];
    mul.f32 %f6, %f5, %f0;
    // sum_j mix[s * nstream + j] * old_stream[j]
    mad.lo.u32 %r6, %r5, %r0, 0;
    mul.wide.u32 %rd9, %r6, 4;
    add.u64 %rd9, %rd1, %rd9;
    ld.global.f32 %f7, [%rd9];
    fma.rn.f32 %f6, %f7, %f1, %f6;
    setp.gt.u32 %p2, %r0, 1;
    @!%p2 bra STORE_S;
    ld.global.f32 %f7, [%rd9+4];
    fma.rn.f32 %f6, %f7, %f2, %f6;
    setp.gt.u32 %p2, %r0, 2;
    @!%p2 bra STORE_S;
    ld.global.f32 %f7, [%rd9+8];
    fma.rn.f32 %f6, %f7, %f3, %f6;
    setp.gt.u32 %p2, %r0, 3;
    @!%p2 bra STORE_S;
    ld.global.f32 %f7, [%rd9+12];
    fma.rn.f32 %f6, %f7, %f4, %f6;
STORE_S:
    mad.lo.u32 %r7, %r5, %r1, %r2;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd8, %rd0, %rd8;
    st.global.f32 [%rd8], %f6;
    add.u32 %r5, %r5, 1;
    bra SLOOP;
DONE:
    ret;
}

.visible .entry argmax_f32(
    .param .u64 p_out_idx,
    .param .u64 p_logits,
    .param .u32 p_n
) {
    // One CTA (1024 threads, 32 warps) per row: grid = (1, batch, 1), ctaid.y = row.
    // 4 independent scalar loads per thread per iteration for memory-level parallelism.
    // Ties are resolved toward the lowest index.
    .shared .align 4 .f32 s_val[32];
    .shared .align 4 .u32 s_idx[32];
    .reg .pred %p<8>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_out_idx];
    ld.param.u64 %rd1, [p_logits];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.y;
    mul.wide.u32 %rd2, %r2, %r0;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd1, %rd1, %rd2;
    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd0, %rd0, %rd3;
    and.b32 %r3, %r1, 31;
    shr.u32 %r4, %r1, 5;
    mov.f32 %f0, 0fFF800000;
    mov.u32 %r5, 0;
    mov.u32 %r6, %r1;
SCAN4:
    add.u32 %r7, %r6, 3072;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra TAIL;
    mul.wide.u32 %rd2, %r6, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    ld.global.f32 %f2, [%rd3+4096];
    ld.global.f32 %f3, [%rd3+8192];
    ld.global.f32 %f4, [%rd3+12288];
    setp.gt.f32 %p1, %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r5, %r6, %r5, %p1;
    add.u32 %r8, %r6, 1024;
    setp.gt.f32 %p1, %f2, %f0;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r5, %r8, %r5, %p1;
    add.u32 %r8, %r6, 2048;
    setp.gt.f32 %p1, %f3, %f0;
    selp.f32 %f0, %f3, %f0, %p1;
    selp.u32 %r5, %r8, %r5, %p1;
    add.u32 %r8, %r6, 3072;
    setp.gt.f32 %p1, %f4, %f0;
    selp.f32 %f0, %f4, %f0, %p1;
    selp.u32 %r5, %r8, %r5, %p1;
    add.u32 %r6, %r6, 4096;
    bra SCAN4;
TAIL:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra REDUCE;
    mul.wide.u32 %rd2, %r6, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    setp.gt.f32 %p1, %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r5, %r6, %r5, %p1;
    add.u32 %r6, %r6, 1024;
    bra TAIL;
REDUCE:
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, 16, 31, 0xffffffff;
    setp.gt.f32 %p1, %f5, %f0;
    setp.eq.f32 %p2, %f5, %f0;
    setp.lt.u32 %p3, %r9, %r5;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f5, %f0, %p1;
    selp.u32 %r5, %r9, %r5, %p1;
    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, 8, 31, 0xffffffff;
    setp.gt.f32 %p1, %f5, %f0;
    setp.eq.f32 %p2, %f5, %f0;
    setp.lt.u32 %p3, %r9, %r5;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f5, %f0, %p1;
    selp.u32 %r5, %r9, %r5, %p1;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, 4, 31, 0xffffffff;
    setp.gt.f32 %p1, %f5, %f0;
    setp.eq.f32 %p2, %f5, %f0;
    setp.lt.u32 %p3, %r9, %r5;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f5, %f0, %p1;
    selp.u32 %r5, %r9, %r5, %p1;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, 2, 31, 0xffffffff;
    setp.gt.f32 %p1, %f5, %f0;
    setp.eq.f32 %p2, %f5, %f0;
    setp.lt.u32 %p3, %r9, %r5;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f5, %f0, %p1;
    selp.u32 %r5, %r9, %r5, %p1;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, 1, 31, 0xffffffff;
    setp.gt.f32 %p1, %f5, %f0;
    setp.eq.f32 %p2, %f5, %f0;
    setp.lt.u32 %p3, %r9, %r5;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f5, %f0, %p1;
    selp.u32 %r5, %r9, %r5, %p1;
    setp.eq.u32 %p4, %r3, 0;
    @!%p4 bra SYNC1;
    mov.u32 %r10, s_val;
    shl.b32 %r11, %r4, 2;
    add.u32 %r10, %r10, %r11;
    st.shared.f32 [%r10], %f0;
    mov.u32 %r10, s_idx;
    add.u32 %r10, %r10, %r11;
    st.shared.u32 [%r10], %r5;
SYNC1:
    bar.sync 0;
    setp.lt.u32 %p5, %r1, 32;
    @!%p5 bra DONE;
    mov.u32 %r10, s_val;
    shl.b32 %r11, %r1, 2;
    add.u32 %r12, %r10, %r11;
    ld.shared.f32 %f0, [%r12];
    mov.u32 %r10, s_idx;
    add.u32 %r12, %r10, %r11;
    ld.shared.u32 %r5, [%r12];
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, 16, 31, 0xffffffff;
    setp.gt.f32 %p1, %f5, %f0;
    setp.eq.f32 %p2, %f5, %f0;
    setp.lt.u32 %p3, %r9, %r5;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f5, %f0, %p1;
    selp.u32 %r5, %r9, %r5, %p1;
    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, 8, 31, 0xffffffff;
    setp.gt.f32 %p1, %f5, %f0;
    setp.eq.f32 %p2, %f5, %f0;
    setp.lt.u32 %p3, %r9, %r5;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f5, %f0, %p1;
    selp.u32 %r5, %r9, %r5, %p1;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, 4, 31, 0xffffffff;
    setp.gt.f32 %p1, %f5, %f0;
    setp.eq.f32 %p2, %f5, %f0;
    setp.lt.u32 %p3, %r9, %r5;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f5, %f0, %p1;
    selp.u32 %r5, %r9, %r5, %p1;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, 2, 31, 0xffffffff;
    setp.gt.f32 %p1, %f5, %f0;
    setp.eq.f32 %p2, %f5, %f0;
    setp.lt.u32 %p3, %r9, %r5;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f5, %f0, %p1;
    selp.u32 %r5, %r9, %r5, %p1;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r9, %r5, 1, 31, 0xffffffff;
    setp.gt.f32 %p1, %f5, %f0;
    setp.eq.f32 %p2, %f5, %f0;
    setp.lt.u32 %p3, %r9, %r5;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f5, %f0, %p1;
    selp.u32 %r5, %r9, %r5, %p1;
    setp.eq.u32 %p6, %r1, 0;
    @!%p6 bra DONE;
    st.global.u32 [%rd0], %r5;
DONE:
    ret;
}

.visible .entry repeat_penalty_f32(
    .param .u64 p_logits,
    .param .u64 p_pairs,
    .param .u32 p_n_pairs,
    .param .u32 p_n_logits,
    .param .f32 p_penalty
) {
    // One thread per unique token. Each thread repeats that token's penalty in occurrence order,
    // matching the CPU sampler even when the 64-token history contains duplicates.
    .reg .pred %p<4>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_pairs];
    ld.param.u32 %r0, [p_n_pairs];
    ld.param.u32 %r1, [p_n_logits];
    ld.param.f32 %f3, [p_penalty];
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd2, %r2, 8;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.u32 %r3, [%rd3];       // token ID
    ld.global.u32 %r4, [%rd3+4];     // occurrence count
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4;
PENALTY_LOOP:
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    ld.global.f32 %f0, [%rd5];
    setp.gt.f32 %p3, %f0, 0f00000000;
    div.rn.f32 %f1, %f0, %f3;
    mul.rn.f32 %f2, %f0, %f3;
    selp.f32 %f0, %f1, %f2, %p3;
    st.global.f32 [%rd5], %f0;
    sub.u32 %r4, %r4, 1;
    bra PENALTY_LOOP;
DONE:
    ret;
}
"#;

const PTX_NORMS_AND_ROPE: &str = r#"
.visible .entry rmsnorm_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_cols,
    .param .f32 p_eps
) {
    // One CTA of 256 threads per row (grid.x = rows).
    .shared .align 4 .f32 s_sum[8];
    .reg .pred %p<5>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u32 %r0, [p_cols];
    ld.param.f32 %f0, [p_eps];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mul.lo.u32 %r5, %r1, %r0;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd0, %rd3;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r6, %r2;
SUM_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra SUM_RED;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r6, %r6, 256;
    bra SUM_LOOP;
SUM_RED:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra B1;
    mov.u32 %r7, s_sum;
    shl.b32 %r8, %r4, 2;
    add.u32 %r7, %r7, %r8;
    st.shared.f32 [%r7], %f1;
B1:
    bar.sync 0;
    mov.u32 %r7, s_sum;
    ld.shared.f32 %f1, [%r7];
    ld.shared.f32 %f3, [%r7+4]; add.f32 %f1, %f1, %f3;
    ld.shared.f32 %f3, [%r7+8]; add.f32 %f1, %f1, %f3;
    ld.shared.f32 %f3, [%r7+12]; add.f32 %f1, %f1, %f3;
    ld.shared.f32 %f3, [%r7+16]; add.f32 %f1, %f1, %f3;
    ld.shared.f32 %f3, [%r7+20]; add.f32 %f1, %f1, %f3;
    ld.shared.f32 %f3, [%r7+24]; add.f32 %f1, %f1, %f3;
    ld.shared.f32 %f3, [%r7+28]; add.f32 %f1, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r0;
    div.rn.f32 %f5, %f1, %f4;
    add.f32 %f5, %f5, %f0;
    rsqrt.approx.f32 %f6, %f5;
    mov.u32 %r6, %r2;
NORM_LOOP:
    setp.ge.u32 %p2, %r6, %r0;
    @%p2 bra DONE;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd4, %rd6;
    add.u64 %rd8, %rd2, %rd6;
    add.u64 %rd9, %rd5, %rd6;
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f7, [%rd8];
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f2, %f2, %f7;
    st.global.f32 [%rd9], %f2;
    add.u32 %r6, %r6, 256;
    bra NORM_LOOP;
DONE:
    ret;
}

.visible .entry rmsnorm_add_f32(
    .param .u64 p_dst,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_cols,
    .param .f32 p_eps
) {
    // dst[i] += rmsnorm(x, w, eps)[i]; 1 CTA of 1024 threads (32 warps), caches x in shared (<=8192).
    .shared .align 4 .f32 s_sum[32];
    .shared .align 4 .f32 s_x[8192];
    .reg .pred %p<5>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<9>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u32 %r0, [p_cols];
    ld.param.f32 %f0, [p_eps];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r6, %r2;
    mov.u32 %r9, s_x;
SUM_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra SUM_RED;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.nc.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    setp.lt.u32 %p3, %r6, 8192;
    @!%p3 bra SKIP_SX;
    shl.b32 %r7, %r6, 2; add.u32 %r7, %r9, %r7; st.shared.f32 [%r7], %f2;
SKIP_SX:
    add.u32 %r6, %r6, 1024;
    bra SUM_LOOP;
SUM_RED:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra B1;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8;
    st.shared.f32 [%r7], %f1;
B1:
    bar.sync 0;
    // Warp 0 reduces 32 warp sums and broadcasts via s_sum[0]
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra B2;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r3, 2; add.u32 %r7, %r7, %r8;
    ld.shared.f32 %f1, [%r7];
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra B2;
    cvt.rn.f32.u32 %f4, %r0;
    div.rn.f32 %f5, %f1, %f4;
    add.f32 %f5, %f5, %f0;
    rsqrt.approx.f32 %f6, %f5;
    mov.u32 %r7, s_sum; st.shared.f32 [%r7], %f6;
B2:
    bar.sync 0;
    mov.u32 %r7, s_sum; ld.shared.f32 %f6, [%r7];
    mov.u32 %r6, %r2;
NORM_LOOP:
    setp.ge.u32 %p2, %r6, %r0;
    @%p2 bra DONE;
    mul.wide.u32 %rd6, %r6, 4;
    setp.lt.u32 %p3, %r6, 8192;
    @%p3 shl.b32 %r7, %r6, 2;
    @%p3 add.u32 %r7, %r9, %r7;
    @%p3 ld.shared.f32 %f2, [%r7];
    @!%p3 add.u64 %rd7, %rd1, %rd6;
    @!%p3 ld.global.nc.f32 %f2, [%rd7];
    add.u64 %rd8, %rd2, %rd6;
    add.u64 %rd9, %rd0, %rd6;
    ld.global.nc.f32 %f7, [%rd8];
    ld.global.f32 %f8, [%rd9];
    mul.f32 %f2, %f2, %f6;
    fma.rn.f32 %f8, %f2, %f7, %f8;
    st.global.f32 [%rd9], %f8;
    add.u32 %r6, %r6, 1024;
    bra NORM_LOOP;
DONE:
    ret;
}

.visible .entry rmsnorm_add_norm_q8_32_f32(
    .param .u64 p_x,
    .param .u64 p_proj,
    .param .u64 p_post_w,
    .param .u64 p_pre_w,
    .param .u64 p_scales,
    .param .u64 p_vals,
    .param .u32 p_cols,
    .param .f32 p_eps_post,
    .param .f32 p_eps_pre
) {
    // Fuses x += rmsnorm(proj, post_w, eps_post) AND q8_32(rmsnorm(x, pre_w, eps_pre)).
    // 1 CTA of 1024 threads; requires cols <= 8192 and cols % 32 == 0.
    .shared .align 4 .f32 s_sum[32];
    .shared .align 4 .f32 s_x[8192];
    .reg .pred %p<5>;
    .reg .u32 %r<12>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_proj];
    ld.param.u64 %rd2, [p_post_w];
    ld.param.u64 %rd3, [p_pre_w];
    ld.param.u64 %rd4, [p_scales];
    ld.param.u64 %rd5, [p_vals];
    ld.param.u32 %r0, [p_cols];
    ld.param.f32 %f0, [p_eps_post];
    ld.param.f32 %f1, [p_eps_pre];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r11, s_x;
    // Pass 1: load proj -> s_x, accumulate sum(proj^2)
    mov.f32 %f2, 0f00000000;
    mov.u32 %r6, %r2;
P1_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra P1_RED;
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd1, %rd6; ld.global.nc.f32 %f3, [%rd7];
    shl.b32 %r7, %r6, 2; add.u32 %r7, %r11, %r7; st.shared.f32 [%r7], %f3;
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r6, %r6, 1024;
    bra P1_LOOP;
P1_RED:
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra P1_B1;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8; st.shared.f32 [%r7], %f2;
P1_B1:
    bar.sync 0;
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra P1_B2;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r3, 2; add.u32 %r7, %r7, %r8; ld.shared.f32 %f2, [%r7];
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra P1_B2;
    cvt.rn.f32.u32 %f5, %r0; div.rn.f32 %f5, %f2, %f5; add.f32 %f5, %f5, %f0; rsqrt.approx.f32 %f6, %f5;
    mov.u32 %r7, s_sum; st.shared.f32 [%r7], %f6;
P1_B2:
    bar.sync 0;
    mov.u32 %r7, s_sum; ld.shared.f32 %f6, [%r7]; // inv_post
    bar.sync 0;
    // Pass 2: x_new = x + s_x * inv_post * post_w; store x_new to x and s_x, accumulate sum(x_new^2)
    mov.f32 %f2, 0f00000000;
    mov.u32 %r6, %r2;
P2_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra P2_RED;
    mul.wide.u32 %rd6, %r6, 4;
    shl.b32 %r7, %r6, 2; add.u32 %r7, %r11, %r7; ld.shared.f32 %f3, [%r7];
    add.u64 %rd7, %rd2, %rd6; ld.global.nc.f32 %f7, [%rd7];
    add.u64 %rd8, %rd0, %rd6; ld.global.f32 %f8, [%rd8];
    mul.f32 %f3, %f3, %f6; fma.rn.f32 %f8, %f3, %f7, %f8;
    st.global.f32 [%rd8], %f8;
    st.shared.f32 [%r7], %f8;
    fma.rn.f32 %f2, %f8, %f8, %f2;
    add.u32 %r6, %r6, 1024;
    bra P2_LOOP;
P2_RED:
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra P2_B1;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8; st.shared.f32 [%r7], %f2;
P2_B1:
    bar.sync 0;
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra P2_B2;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r3, 2; add.u32 %r7, %r7, %r8; ld.shared.f32 %f2, [%r7];
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra P2_B2;
    cvt.rn.f32.u32 %f5, %r0; div.rn.f32 %f5, %f2, %f5; add.f32 %f5, %f5, %f1; rsqrt.approx.f32 %f9, %f5;
    mov.u32 %r7, s_sum; st.shared.f32 [%r7], %f9;
P2_B2:
    bar.sync 0;
    mov.u32 %r7, s_sum; ld.shared.f32 %f9, [%r7]; // inv_pre
    // Pass 3: normalize s_x * inv_pre * pre_w and quantize directly to Q8_32
    shr.u32 %r9, %r0, 5;
    mov.u32 %r5, %r4;
BLK_LOOP:
    setp.ge.u32 %p2, %r5, %r9;
    @%p2 bra DONE;
    shl.b32 %r6, %r5, 5; add.u32 %r6, %r6, %r3;
    shl.b32 %r7, %r6, 2; add.u32 %r7, %r11, %r7; ld.shared.f32 %f3, [%r7];
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd3, %rd6; ld.global.nc.f32 %f10, [%rd9];
    mul.f32 %f3, %f3, %f9; mul.f32 %f3, %f3, %f10;
    abs.f32 %f11, %f3;
    shfl.sync.bfly.b32 %f12, %f11, 16, 31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11, 8, 31, 0xffffffff;  max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11, 4, 31, 0xffffffff;  max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11, 2, 31, 0xffffffff;  max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11, 1, 31, 0xffffffff;  max.f32 %f11, %f11, %f12;
    mul.f32 %f13, %f11, 0f3C010204;
    setp.gt.f32 %p3, %f11, 0f00000000;
    rcp.approx.ftz.f32 %f12, %f11; mul.f32 %f12, %f12, 0f42FE0000;
    selp.f32 %f12, %f12, 0f00000000, %p3;
    setp.eq.u32 %p4, %r3, 0;
    @!%p4 bra STORE_Q;
    mul.wide.u32 %rd10, %r5, 4; add.u64 %rd10, %rd4, %rd10;
    st.global.f32 [%rd10], %f13;
STORE_Q:
    mul.f32 %f3, %f3, %f12;
    cvt.rni.s32.f32 %rs0, %f3;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd11, %r6; add.u64 %rd11, %rd5, %rd11;
    st.global.s8 [%rd11], %rs0;
    add.u32 %r5, %r5, 32;
    bra BLK_LOOP;
DONE:
    ret;
}

.visible .entry rmsnorm_quant_q8_32_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_scales,
    .param .u64 p_vals,
    .param .u32 p_cols,
    .param .f32 p_eps
) {
    // 1 CTA of 1024 threads (32 warps); cols must be a multiple of 32. Caches x in shared (<=8192).
    .shared .align 4 .f32 s_sum[32];
    .shared .align 4 .f32 s_x[8192];
    .reg .pred %p<6>;
    .reg .u32 %r<12>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<12>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_scales];
    ld.param.u64 %rd3, [p_vals];
    ld.param.u32 %r0, [p_cols];
    ld.param.f32 %f0, [p_eps];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r6, %r2;
    mov.u32 %r11, s_x;
SUM_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra SUM_RED;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd0, %rd6;
    ld.global.nc.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    setp.lt.u32 %p5, %r6, 8192;
    @!%p5 bra SKIP_SX;
    shl.b32 %r7, %r6, 2; add.u32 %r7, %r11, %r7; st.shared.f32 [%r7], %f2;
SKIP_SX:
    add.u32 %r6, %r6, 1024;
    bra SUM_LOOP;
SUM_RED:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra B1;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8;
    st.shared.f32 [%r7], %f1;
B1:
    bar.sync 0;
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra B2;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r3, 2; add.u32 %r7, %r7, %r8;
    ld.shared.f32 %f1, [%r7];
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra B2;
    cvt.rn.f32.u32 %f4, %r0;
    div.rn.f32 %f5, %f1, %f4;
    add.f32 %f5, %f5, %f0;
    rsqrt.approx.f32 %f6, %f5;
    mov.u32 %r7, s_sum; st.shared.f32 [%r7], %f6;
B2:
    bar.sync 0;
    mov.u32 %r7, s_sum; ld.shared.f32 %f6, [%r7];
    shr.u32 %r9, %r0, 5;          // n_blocks
    mov.u32 %r5, %r4;             // blk = warp
BLK_LOOP:
    setp.ge.u32 %p2, %r5, %r9;
    @%p2 bra DONE;
    shl.b32 %r6, %r5, 5; add.u32 %r6, %r6, %r3;
    mul.wide.u32 %rd6, %r6, 4;
    setp.lt.u32 %p5, %r6, 8192;
    @%p5 shl.b32 %r7, %r6, 2;
    @%p5 add.u32 %r7, %r11, %r7;
    @%p5 ld.shared.f32 %f2, [%r7];
    @!%p5 add.u64 %rd7, %rd0, %rd6;
    @!%p5 ld.global.nc.f32 %f2, [%rd7];
    add.u64 %rd8, %rd1, %rd6; ld.global.nc.f32 %f7, [%rd8];
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f2, %f2, %f7;
    abs.f32 %f8, %f2;
    shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff;  max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff;  max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff;  max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff;  max.f32 %f8, %f8, %f9;
    mul.f32 %f10, %f8, 0f3C010204; // amax * (1/127)
    setp.gt.f32 %p3, %f8, 0f00000000;
    rcp.approx.ftz.f32 %f11, %f8; mul.f32 %f11, %f11, 0f42FE0000;
    selp.f32 %f11, %f11, 0f00000000, %p3;
    setp.eq.u32 %p4, %r3, 0;
    @!%p4 bra STORE_Q;
    mul.wide.u32 %rd9, %r5, 4; add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f10;
STORE_Q:
    mul.f32 %f2, %f2, %f11;
    cvt.rni.s32.f32 %rs0, %f2;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd10, %r6; add.u64 %rd10, %rd3, %rd10;
    st.global.s8 [%rd10], %rs0;
    add.u32 %r5, %r5, 32;
    bra BLK_LOOP;
DONE:
    ret;
}

.visible .entry silu_mul_quant_q8_32_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_scales,
    .param .u64 p_vals,
    .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .u32 %r<8>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_scales];
    ld.param.u64 %rd3, [p_vals];
    ld.param.u32 %r0, [p_cols];
    shr.u32 %r1, %r0, 5;
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    shl.b32 %r6, %r5, 5; add.u32 %r6, %r6, %r3;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd0, %rd4; ld.global.f32 %f0, [%rd5];
    add.u64 %rd6, %rd1, %rd4; ld.global.f32 %f1, [%rd6];
    mul.f32 %f2, %f0, 0fBF800000;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    rcp.approx.ftz.f32 %f2, %f2;
    mul.f32 %f0, %f0, %f2;
    mul.f32 %f0, %f0, %f1;
    abs.f32 %f3, %f0;
    shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 8, 31, 0xffffffff;  max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 4, 31, 0xffffffff;  max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 2, 31, 0xffffffff;  max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, 0xffffffff;  max.f32 %f3, %f3, %f4;
    mul.f32 %f5, %f3, 0f3C010204;
    setp.gt.f32 %p1, %f3, 0f00000000;
    rcp.approx.ftz.f32 %f6, %f3; mul.f32 %f6, %f6, 0f42FE0000;
    selp.f32 %f6, %f6, 0f00000000, %p1;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra STORE_Q;
    mul.wide.u32 %rd7, %r5, 4; add.u64 %rd7, %rd2, %rd7;
    st.global.f32 [%rd7], %f5;
STORE_Q:
    mul.f32 %f0, %f0, %f6;
    cvt.rni.s32.f32 %rs0, %f0;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd8, %r6; add.u64 %rd8, %rd3, %rd8;
    st.global.s8 [%rd8], %rs0;
DONE:
    ret;
}

.visible .entry sigmoid_mul_quant_q8_32_f32(
    .param .u64 p_x,
    .param .u64 p_gate,
    .param .u64 p_scales,
    .param .u64 p_vals,
    .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .u32 %r<8>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_scales];
    ld.param.u64 %rd3, [p_vals];
    ld.param.u32 %r0, [p_cols];
    shr.u32 %r1, %r0, 5;
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    shl.b32 %r6, %r5, 5; add.u32 %r6, %r6, %r3;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd0, %rd4; ld.global.f32 %f0, [%rd5];
    add.u64 %rd6, %rd1, %rd4; ld.global.f32 %f1, [%rd6];
    mul.f32 %f2, %f1, 0fBF800000;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    rcp.approx.ftz.f32 %f2, %f2;
    mul.f32 %f0, %f0, %f2;
    abs.f32 %f3, %f0;
    shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 8, 31, 0xffffffff;  max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 4, 31, 0xffffffff;  max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 2, 31, 0xffffffff;  max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, 0xffffffff;  max.f32 %f3, %f3, %f4;
    mul.f32 %f5, %f3, 0f3C010204;
    setp.gt.f32 %p1, %f3, 0f00000000;
    rcp.approx.ftz.f32 %f6, %f3; mul.f32 %f6, %f6, 0f42FE0000;
    selp.f32 %f6, %f6, 0f00000000, %p1;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra STORE_Q;
    mul.wide.u32 %rd7, %r5, 4; add.u64 %rd7, %rd2, %rd7;
    st.global.f32 [%rd7], %f5;
STORE_Q:
    mul.f32 %f0, %f0, %f6;
    cvt.rni.s32.f32 %rs0, %f0;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd8, %r6; add.u64 %rd8, %rd3, %rd8;
    st.global.s8 [%rd8], %rs0;
DONE:
    ret;
}

.visible .entry qkv_norm_rope_kv_dpos_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_qn,
    .param .u64 p_kn,
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u32 p_nhead,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u64 p_pos_ptr,
    .param .f32 p_freq_base,
    .param .f32 p_eps,
    .param .u32 p_use_rope
) {
    // Fuses Q/K per-head RMSNorm + optional NORM RoPE + f16 KV cache store!
    // grid = n_head + n_kv, block = 128; supports hdim <= 256 (even).
    .shared .align 4 .f32 s_x[256];
    .shared .align 4 .f32 s_sum[4];
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k];
    ld.param.u64 %rd2, [p_v];
    ld.param.u64 %rd3, [p_qn];
    ld.param.u64 %rd4, [p_kn];
    ld.param.u64 %rd5, [p_kcache];
    ld.param.u64 %rd6, [p_vcache];
    ld.param.u32 %r0, [p_nhead];
    ld.param.u32 %r1, [p_nkv];
    ld.param.u32 %r2, [p_hdim];
    ld.param.u64 %rd7, [p_pos_ptr];
    ld.global.nc.u32 %r3, [%rd7]; // pos
    ld.param.f32 %f0, [p_freq_base];
    ld.param.f32 %f1, [p_eps];
    ld.param.u32 %r4, [p_use_rope];
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;
    shr.u32 %r8, %r6, 5;
    setp.ge.u32 %p0, %r5, %r0;   // is_k
    sub.u32 %r9, %r5, %r0;       // kh (when is_k)
    selp.u32 %r10, %r9, %r5, %p0;
    mul.lo.u32 %r11, %r10, %r2;  // head elem offset
    mul.wide.u32 %rd8, %r11, 4;
    selp.u64 %rd9, %rd1, %rd0, %p0; add.u64 %rd9, %rd9, %rd8;  // src/dst q or k head ptr
    selp.u64 %rd10, %rd4, %rd3, %p0;                           // norm weight ptr
    mov.u32 %r12, s_x;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r13, %r6;
LD_LOOP:
    setp.ge.u32 %p1, %r13, %r2;
    @%p1 bra RED;
    mul.wide.u32 %rd11, %r13, 4;
    add.u64 %rd12, %rd9, %rd11; ld.global.f32 %f3, [%rd12];
    shl.b32 %r14, %r13, 2; add.u32 %r14, %r12, %r14; st.shared.f32 [%r14], %f3;
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r13, %r13, 128;
    bra LD_LOOP;
RED:
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p1, %r7, 0;
    @!%p1 bra S1;
    mov.u32 %r14, s_sum; shl.b32 %r15, %r8, 2; add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], %f2;
S1:
    bar.sync 0;
    mov.u32 %r14, s_sum;
    ld.shared.f32 %f2, [%r14];
    ld.shared.f32 %f4, [%r14+4];  add.f32 %f2, %f2, %f4;
    ld.shared.f32 %f4, [%r14+8];  add.f32 %f2, %f2, %f4;
    ld.shared.f32 %f4, [%r14+12]; add.f32 %f2, %f2, %f4;
    cvt.rn.f32.u32 %f5, %r2;
    div.rn.f32 %f5, %f2, %f5;
    add.f32 %f5, %f5, %f1;
    rsqrt.approx.f32 %f6, %f5;
    mov.u32 %r13, %r6;
NM_LOOP:
    setp.ge.u32 %p1, %r13, %r2;
    @%p1 bra S2;
    mul.wide.u32 %rd11, %r13, 4;
    add.u64 %rd12, %rd10, %rd11; ld.global.nc.f32 %f7, [%rd12];
    shl.b32 %r14, %r13, 2; add.u32 %r14, %r12, %r14; ld.shared.f32 %f3, [%r14];
    mul.f32 %f3, %f3, %f6; mul.f32 %f3, %f3, %f7;
    st.shared.f32 [%r14], %f3;
    add.u32 %r13, %r13, 128;
    bra NM_LOOP;
S2:
    bar.sync 0;
    // Compute kv_cache base for K heads (used when is_k)
    mul.lo.u32 %r15, %r1, %r2;
    mad.lo.u32 %r15, %r3, %r15, %r11; // pos*kv_dim + kh*hdim
    mul.wide.u32 %rd13, %r15, 2;
    add.u64 %rd14, %rd5, %rd13;        // k_cache head ptr
    add.u64 %rd15, %rd6, %rd13;        // v_cache head ptr
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DO_ROPE;
    mov.u32 %r13, %r6;
NOPE_LOOP:
    setp.ge.u32 %p1, %r13, %r2;
    @%p1 bra DONE;
    shl.b32 %r14, %r13, 2; add.u32 %r14, %r12, %r14; ld.shared.f32 %f3, [%r14];
    @%p0 bra NOPE_K;
    mul.wide.u32 %rd11, %r13, 4; add.u64 %rd12, %rd9, %rd11; st.global.f32 [%rd12], %f3;
    bra NOPE_NEXT;
NOPE_K:
    cvt.rn.f16.f32 %h0, %f3;
    mul.wide.u32 %rd11, %r13, 2; add.u64 %rd12, %rd14, %rd11; st.global.b16 [%rd12], %h0;
    mul.wide.u32 %rd11, %r13, 4; add.u64 %rd12, %rd2, %rd8; add.u64 %rd12, %rd12, %rd11;
    ld.global.f32 %f8, [%rd12]; cvt.rn.f16.f32 %h1, %f8;
    mul.wide.u32 %rd11, %r13, 2; add.u64 %rd12, %rd15, %rd11; st.global.b16 [%rd12], %h1;
NOPE_NEXT:
    add.u32 %r13, %r13, 128;
    bra NOPE_LOOP;
DO_ROPE:
    shr.u32 %r15, %r2, 1; // hdim / 2
    mov.u32 %r13, %r6;
ROPE_LOOP:
    setp.ge.u32 %p1, %r13, %r15;
    @%p1 bra DONE;
    cvt.rn.f32.u32 %f8, %r13;
    mul.f32 %f8, %f8, 0fC0000000;
    cvt.rn.f32.u32 %f9, %r2;
    div.rn.f32 %f8, %f8, %f9;
    lg2.approx.ftz.f32 %f10, %f0;
    mul.f32 %f8, %f8, %f10;
    ex2.approx.ftz.f32 %f10, %f8;
    cvt.rn.f32.u32 %f11, %r3;
    mul.f32 %f11, %f11, %f10;
    sin.approx.ftz.f32 %f12, %f11;
    cos.approx.ftz.f32 %f13, %f11;
    shl.b32 %r14, %r13, 3; add.u32 %r14, %r12, %r14; // s_x[2*i]
    ld.shared.f32 %f8, [%r14];
    ld.shared.f32 %f9, [%r14+4];
    mul.f32 %f14, %f9, %f12; mul.f32 %f15, %f8, %f13; sub.f32 %f14, %f15, %f14; // r0
    mul.f32 %f15, %f8, %f12; fma.rn.f32 %f15, %f9, %f13, %f15;                 // r1
    @%p0 bra ROPE_K;
    shl.b32 %r14, %r13, 3; cvt.u64.u32 %rd11, %r14; add.u64 %rd12, %rd9, %rd11;
    st.global.f32 [%rd12], %f14;
    st.global.f32 [%rd12+4], %f15;
    bra ROPE_NEXT;
ROPE_K:
    cvt.rn.f16.f32 %h0, %f14;
    cvt.rn.f16.f32 %h1, %f15;
    shl.b32 %r14, %r13, 2; cvt.u64.u32 %rd11, %r14; add.u64 %rd12, %rd14, %rd11;
    st.global.b16 [%rd12], %h0;
    st.global.b16 [%rd12+2], %h1;
    shl.b32 %r14, %r13, 3; cvt.u64.u32 %rd11, %r14; add.u64 %rd12, %rd2, %rd8; add.u64 %rd12, %rd12, %rd11;
    ld.global.f32 %f8, [%rd12]; cvt.rn.f16.f32 %h0, %f8;
    ld.global.f32 %f9, [%rd12+4]; cvt.rn.f16.f32 %h1, %f9;
    shl.b32 %r14, %r13, 2; cvt.u64.u32 %rd11, %r14; add.u64 %rd12, %rd15, %rd11;
    st.global.b16 [%rd12], %h0;
    st.global.b16 [%rd12+2], %h1;
ROPE_NEXT:
    add.u32 %r13, %r13, 128;
    bra ROPE_LOOP;
DONE:
    ret;
}


.visible .entry l2norm_heads_f32(
    .param .u64 p_x,
    .param .u32 p_hdim,
    .param .f32 p_eps
) {
    // One warp (32 threads) per head (grid.x = n_heads).
    .reg .pred %p<3>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<6>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r0, [p_hdim];
    ld.param.f32 %f0, [p_eps];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mul.lo.u32 %r3, %r1, %r0;
    mul.wide.u32 %rd1, %r3, 4;
    add.u64 %rd2, %rd0, %rd1;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r4, %r2;
L1:
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra R1;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r4, %r4, 32;
    bra L1;
R1:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    add.f32 %f1, %f1, %f0;
    rsqrt.approx.f32 %f4, %f1;
    mov.u32 %r4, %r2;
L2:
    setp.ge.u32 %p1, %r4, %r0;
    @%p1 bra DONE;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    mul.f32 %f2, %f2, %f4;
    st.global.f32 [%rd4], %f2;
    add.u32 %r4, %r4, 32;
    bra L2;
DONE:
    ret;
}

.visible .entry rope_f32(
    .param .u64 p_x,
    .param .u32 p_hdim,
    .param .u32 p_nheads,
    .param .u32 p_pos,
    .param .u32 p_nrot,
    .param .f32 p_freq_base,
    .param .u32 p_neox
) {
    // grid.x = n_heads, block.x = 64 (or n_rot/2 up to 128).
    .reg .pred %p<5>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r0, [p_hdim];
    ld.param.u32 %r1, [p_nheads];
    ld.param.u32 %r2, [p_pos];
    ld.param.u32 %r3, [p_nrot];
    ld.param.f32 %f0, [p_freq_base];
    ld.param.u32 %r4, [p_neox];
    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    shr.u32 %r6, %r3, 1;
    mov.u32 %r7, %tid.x;
LOOP:
    setp.ge.u32 %p1, %r7, %r6;
    @%p1 bra DONE;
    // freq = freq_base ^ (-2*i / nrot) = 2^(-2*i/nrot * log2(freq_base))
    cvt.rn.f32.u32 %f1, %r7;
    mul.f32 %f1, %f1, 0fC0000000;
    cvt.rn.f32.u32 %f2, %r3;
    div.rn.f32 %f1, %f1, %f2;
    lg2.approx.ftz.f32 %f3, %f0;
    mul.f32 %f1, %f1, %f3;
    ex2.approx.ftz.f32 %f4, %f1;
    cvt.rn.f32.u32 %f5, %r2;
    mul.f32 %f6, %f5, %f4;
    sin.approx.ftz.f32 %f7, %f6;
    cos.approx.ftz.f32 %f8, %f6;
    setp.ne.u32 %p2, %r4, 0;
    shl.b32 %r8, %r7, 1;
    add.u32 %r9, %r7, %r6;
    selp.u32 %r8, %r7, %r8, %p2;
    add.u32 %r7, %r7, 1;
    // Wait compute second index cleanly before incrementing %r7
    sub.u32 %r7, %r7, 1;
    shl.b32 %r9, %r7, 1;
    add.u32 %r9, %r9, 1;
    add.u32 %r10, %r7, %r6;
    selp.u32 %r9, %r10, %r9, %p2;
    mul.lo.u32 %r10, %r5, %r0;
    add.u32 %r11, %r10, %r8;
    mul.wide.u32 %rd1, %r11, 4;
    add.u64 %rd2, %rd0, %rd1;
    add.u32 %r11, %r10, %r9;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f9, [%rd2];
    ld.global.f32 %f10, [%rd4];
    mul.f32 %f11, %f10, %f7;
    mul.f32 %f12, %f9, %f8;
    sub.f32 %f12, %f12, %f11;
    st.global.f32 [%rd2], %f12;
    mul.f32 %f13, %f9, %f7;
    fma.rn.f32 %f13, %f10, %f8, %f13;
    st.global.f32 [%rd4], %f13;
    mov.u32 %r11, %ntid.x;
    add.u32 %r7, %r7, %r11;
    bra LOOP;
DONE:
    ret;
}

.visible .entry rope_dpos_f32(
    .param .u64 p_x,
    .param .u32 p_hdim,
    .param .u32 p_nheads,
    .param .u64 p_pos_ptr,
    .param .u32 p_nrot,
    .param .f32 p_freq_base,
    .param .u32 p_neox
) {
    .reg .pred %p<5>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r0, [p_hdim];
    ld.param.u32 %r1, [p_nheads];
    ld.param.u64 %rd5, [p_pos_ptr];
    ld.global.nc.u32 %r2, [%rd5];
    ld.param.u32 %r3, [p_nrot];
    ld.param.f32 %f0, [p_freq_base];
    ld.param.u32 %r4, [p_neox];
    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    shr.u32 %r6, %r3, 1;
    mov.u32 %r7, %tid.x;
LOOP:
    setp.ge.u32 %p1, %r7, %r6;
    @%p1 bra DONE;
    cvt.rn.f32.u32 %f1, %r7;
    mul.f32 %f1, %f1, 0fC0000000;
    cvt.rn.f32.u32 %f2, %r3;
    div.rn.f32 %f1, %f1, %f2;
    lg2.approx.ftz.f32 %f3, %f0;
    mul.f32 %f1, %f1, %f3;
    ex2.approx.ftz.f32 %f4, %f1;
    cvt.rn.f32.u32 %f5, %r2;
    mul.f32 %f6, %f5, %f4;
    sin.approx.ftz.f32 %f7, %f6;
    cos.approx.ftz.f32 %f8, %f6;
    setp.ne.u32 %p2, %r4, 0;
    shl.b32 %r8, %r7, 1;
    selp.u32 %r8, %r7, %r8, %p2;
    shl.b32 %r9, %r7, 1;
    add.u32 %r9, %r9, 1;
    add.u32 %r10, %r7, %r6;
    selp.u32 %r9, %r10, %r9, %p2;
    mul.lo.u32 %r10, %r5, %r0;
    add.u32 %r11, %r10, %r8;
    mul.wide.u32 %rd1, %r11, 4;
    add.u64 %rd2, %rd0, %rd1;
    add.u32 %r11, %r10, %r9;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f9, [%rd2];
    ld.global.f32 %f10, [%rd4];
    mul.f32 %f11, %f10, %f7;
    mul.f32 %f12, %f9, %f8;
    sub.f32 %f12, %f12, %f11;
    st.global.f32 [%rd2], %f12;
    mul.f32 %f13, %f9, %f7;
    fma.rn.f32 %f13, %f10, %f8, %f13;
    st.global.f32 [%rd4], %f13;
    mov.u32 %r11, %ntid.x;
    add.u32 %r7, %r7, %r11;
    bra LOOP;
DONE:
    ret;
}
"#;

const PTX_ATTENTION_AND_GDN: &str = r#"
.visible .entry kv_store_f16(
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u32 p_max_ctx,
    .param .u32 p_pos
) {
    .reg .pred %p0;
    .reg .u32 %r<8>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<2>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_kcache];
    ld.param.u64 %rd1, [p_vcache];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u32 %r0, [p_nkv];
    ld.param.u32 %r1, [p_hdim];
    ld.param.u32 %r2, [p_max_ctx];
    ld.param.u32 %r3, [p_pos];
    mul.lo.u32 %r4, %r0, %r1;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r5, %r5, %r6, %r7;
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra DONE;
    // src index = r5, cache layout = [pos, nkv*hdim] contiguous per position
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f0, [%rd5];
    add.u64 %rd5, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    cvt.rn.f16.f32 %h0, %f0;
    cvt.rn.f16.f32 %h1, %f1;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    mul.wide.u32 %rd6, %r6, 2;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    st.global.b16 [%rd7], %h0;
    st.global.b16 [%rd8], %h1;
DONE:
    ret;
}

.visible .entry kv_store_dpos_f16(
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u32 p_max_ctx,
    .param .u64 p_pos_ptr
) {
    .reg .pred %p0;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<2>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_kcache];
    ld.param.u64 %rd1, [p_vcache];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u32 %r0, [p_nkv];
    ld.param.u32 %r1, [p_hdim];
    ld.param.u32 %r2, [p_max_ctx];
    ld.param.u64 %rd9, [p_pos_ptr];
    ld.global.nc.u32 %r3, [%rd9];
    mul.lo.u32 %r4, %r0, %r1;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r5, %r5, %r6, %r7;
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra DONE;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f0, [%rd5];
    add.u64 %rd5, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    cvt.rn.f16.f32 %h0, %f0;
    cvt.rn.f16.f32 %h1, %f1;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    mul.wide.u32 %rd6, %r6, 2;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    st.global.b16 [%rd7], %h0;
    st.global.b16 [%rd8], %h1;
DONE:
    ret;
}

.visible .entry attn_decode_f16(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u32 p_nhead,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u32 p_seq_len,
    .param .f32 p_scale,
    .param .u32 p_window
) {
    // 1 CTA of 128 threads per query head. Supports head_dim <= 256.
    // Online softmax (numerically stable single pass over KV cache).
    .shared .align 4 .f32 s_q[256];
    .shared .align 4 .f32 s_acc[256];
    .shared .align 4 .f32 s_red[4];
    .shared .align 4 .f32 s_m;
    .shared .align 4 .f32 s_l;
    .shared .align 4 .f32 s_alpha;
    .shared .align 4 .f32 s_w;
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<12>;
    .reg .b16 %h<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_kcache];
    ld.param.u64 %rd3, [p_vcache];
    ld.param.u32 %r0, [p_nhead];
    ld.param.u32 %r1, [p_nkv];
    ld.param.u32 %r2, [p_hdim];
    ld.param.u32 %r3, [p_seq_len];
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r4, [p_window];

    mov.u32 %r5, %ctaid.x;   // q head index
    mov.u32 %r6, %tid.x;     // 0..128
    and.b32 %r7, %r6, 31;    // lane
    shr.u32 %r8, %r6, 5;     // warp 0..4

    // kv_head = q_head / (nhead / nkv)
    div.u32 %r9, %r0, %r1;
    div.u32 %r9, %r5, %r9;
    mul.lo.u32 %r10, %r1, %r2; // kv_stride per token

    // Load Q head into shared s_q and zero s_acc
    mul.lo.u32 %r11, %r5, %r2;
    mov.u32 %r12, %r6;
INIT_LOOP:
    setp.ge.u32 %p0, %r12, %r2;
    @%p0 bra INIT_DONE;
    add.u32 %r13, %r11, %r12;
    mul.wide.u32 %rd4, %r13, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    mov.u32 %r14, s_q;
    shl.b32 %r15, %r12, 2;
    add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], %f1;
    mov.u32 %r14, s_acc;
    add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], 0f00000000;
    add.u32 %r12, %r12, 128;
    bra INIT_LOOP;
INIT_DONE:
    setp.eq.u32 %p0, %r6, 0;
    @!%p0 bra SYNC_INIT;
    mov.u32 %r14, s_m; st.shared.f32 [%r14], 0fFF800000;
    mov.u32 %r14, s_l; st.shared.f32 [%r14], 0f00000000;
SYNC_INIT:
    bar.sync 0;

    // start position (for sliding window)
    mov.u32 %r13, 0;
    setp.gt.u32 %p0, %r4, 0;
    @!%p0 bra POS_READY;
    setp.gt.u32 %p1, %r3, %r4;
    @!%p1 bra POS_READY;
    sub.u32 %r13, %r3, %r4;
POS_READY:
    mul.lo.u32 %r9, %r9, %r2; // kv_head_offset

POS_LOOP:
    setp.ge.u32 %p0, %r13, %r3;
    @%p0 bra FINISH;
    mad.lo.u32 %r14, %r13, %r10, %r9;
    mul.wide.u32 %rd6, %r14, 2;
    add.u64 %rd7, %rd2, %rd6; // k ptr for this pos & kv head
    add.u64 %rd8, %rd3, %rd6; // v ptr for this pos & kv head
    mov.f32 %f2, 0f00000000;
    mov.u32 %r12, %r6;
DOT_LOOP:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra DOT_RED;
    mul.wide.u32 %rd4, %r12, 2;
    add.u64 %rd5, %rd7, %rd4;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.f16 %f3, %h0;
    mov.u32 %r14, s_q;
    shl.b32 %r15, %r12, 2;
    add.u32 %r14, %r14, %r15;
    ld.shared.f32 %f4, [%r14];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r12, %r12, 128;
    bra DOT_LOOP;
DOT_RED:
    shfl.sync.bfly.b32 %f5, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 8, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 4, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 2, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 1, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    setp.eq.u32 %p1, %r7, 0;
    @!%p1 bra SYNC_DOT;
    mov.u32 %r14, s_red;
    shl.b32 %r15, %r8, 2;
    add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], %f2;
SYNC_DOT:
    bar.sync 0;
    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra SYNC_SOFT;
    mov.u32 %r14, s_red;
    ld.shared.f32 %f2, [%r14];
    ld.shared.f32 %f5, [%r14+4]; add.f32 %f2, %f2, %f5;
    ld.shared.f32 %f5, [%r14+8]; add.f32 %f2, %f2, %f5;
    ld.shared.f32 %f5, [%r14+12]; add.f32 %f2, %f2, %f5;
    mul.f32 %f2, %f2, %f0; // score = dot * scale
    mov.u32 %r14, s_m; ld.shared.f32 %f6, [%r14];
    mov.u32 %r15, s_l; ld.shared.f32 %f7, [%r15];
    max.f32 %f8, %f6, %f2; // new_m
    // alpha = exp(old_m - new_m), w = exp(score - new_m)
    sub.f32 %f9, %f6, %f8;
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f9, %f9;
    sub.f32 %f10, %f2, %f8;
    mul.f32 %f10, %f10, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f10, %f10;
    fma.rn.f32 %f7, %f7, %f9, %f10;
    st.shared.f32 [%r14], %f8;
    st.shared.f32 [%r15], %f7;
    mov.u32 %r14, s_alpha; st.shared.f32 [%r14], %f9;
    mov.u32 %r14, s_w;     st.shared.f32 [%r14], %f10;
SYNC_SOFT:
    bar.sync 0;
    mov.u32 %r14, s_alpha; ld.shared.f32 %f9, [%r14];
    mov.u32 %r14, s_w;     ld.shared.f32 %f10, [%r14];
    mov.u32 %r12, %r6;
ACC_LOOP:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ACC_DONE;
    mul.wide.u32 %rd4, %r12, 2;
    add.u64 %rd5, %rd8, %rd4;
    ld.global.b16 %h1, [%rd5];
    cvt.f32.f16 %f3, %h1;
    mov.u32 %r14, s_acc;
    shl.b32 %r15, %r12, 2;
    add.u32 %r14, %r14, %r15;
    ld.shared.f32 %f4, [%r14];
    mul.f32 %f4, %f4, %f9;
    fma.rn.f32 %f4, %f10, %f3, %f4;
    st.shared.f32 [%r14], %f4;
    add.u32 %r12, %r12, 128;
    bra ACC_LOOP;
ACC_DONE:
    bar.sync 0;
    add.u32 %r13, %r13, 1;
    bra POS_LOOP;

FINISH:
    mov.u32 %r15, s_l; ld.shared.f32 %f7, [%r15];
    rcp.approx.ftz.f32 %f11, %f7;
    mov.u32 %r12, %r6;
OUT_LOOP:
    setp.ge.u32 %p0, %r12, %r2;
    @%p0 bra DONE;
    mov.u32 %r14, s_acc;
    shl.b32 %r15, %r12, 2;
    add.u32 %r14, %r14, %r15;
    ld.shared.f32 %f4, [%r14];
    mul.f32 %f4, %f4, %f11;
    add.u32 %r13, %r11, %r12;
    mul.wide.u32 %rd4, %r13, 4;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f4;
    add.u32 %r12, %r12, 128;
    bra OUT_LOOP;
DONE:
    ret;
}

.visible .entry attn_decode_dpos_f16(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u32 p_nhead,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u64 p_pos_ptr,
    .param .f32 p_scale,
    .param .u32 p_window
) {
    .shared .align 4 .f32 s_q[256];
    .shared .align 4 .f32 s_acc[256];
    .shared .align 4 .f32 s_red[4];
    .shared .align 4 .f32 s_m;
    .shared .align 4 .f32 s_l;
    .shared .align 4 .f32 s_alpha;
    .shared .align 4 .f32 s_w;
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<13>;
    .reg .f32 %f<12>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_kcache];
    ld.param.u64 %rd3, [p_vcache];
    ld.param.u32 %r0, [p_nhead];
    ld.param.u32 %r1, [p_nkv];
    ld.param.u32 %r2, [p_hdim];
    ld.param.u64 %rd12, [p_pos_ptr];
    ld.global.nc.u32 %r3, [%rd12];
    add.u32 %r3, %r3, 1; // seq_len = pos + 1
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r4, [p_window];
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;
    shr.u32 %r8, %r6, 5;
    div.u32 %r9, %r0, %r1;
    div.u32 %r9, %r5, %r9;
    mul.lo.u32 %r10, %r1, %r2;
    mul.lo.u32 %r11, %r5, %r2;
    mov.u32 %r12, %r6;
INIT_LOOP:
    setp.ge.u32 %p0, %r12, %r2;
    @%p0 bra INIT_DONE;
    add.u32 %r13, %r11, %r12;
    mul.wide.u32 %rd4, %r13, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    mov.u32 %r14, s_q; shl.b32 %r15, %r12, 2; add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], %f1;
    mov.u32 %r14, s_acc; add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], 0f00000000;
    add.u32 %r12, %r12, 128;
    bra INIT_LOOP;
INIT_DONE:
    setp.eq.u32 %p0, %r6, 0;
    @!%p0 bra SYNC_INIT;
    mov.u32 %r14, s_m; st.shared.f32 [%r14], 0fFF800000;
    mov.u32 %r14, s_l; st.shared.f32 [%r14], 0f00000000;
SYNC_INIT:
    bar.sync 0;
    mov.u32 %r13, 0;
    setp.gt.u32 %p0, %r4, 0;
    @!%p0 bra POS_READY;
    setp.gt.u32 %p1, %r3, %r4;
    @!%p1 bra POS_READY;
    sub.u32 %r13, %r3, %r4;
POS_READY:
    mul.lo.u32 %r9, %r9, %r2;
POS_LOOP:
    setp.ge.u32 %p0, %r13, %r3;
    @%p0 bra FINISH;
    mad.lo.u32 %r14, %r13, %r10, %r9;
    mul.wide.u32 %rd6, %r14, 2;
    add.u64 %rd7, %rd2, %rd6;
    add.u64 %rd8, %rd3, %rd6;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r12, %r6;
DOT_LOOP:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra DOT_RED;
    mul.wide.u32 %rd4, %r12, 2;
    add.u64 %rd5, %rd7, %rd4;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.f16 %f3, %h0;
    mov.u32 %r14, s_q; shl.b32 %r15, %r12, 2; add.u32 %r14, %r14, %r15;
    ld.shared.f32 %f4, [%r14];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r12, %r12, 128;
    bra DOT_LOOP;
DOT_RED:
    shfl.sync.bfly.b32 %f5, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 8, 31, 0xffffffff;  add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 4, 31, 0xffffffff;  add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 2, 31, 0xffffffff;  add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 1, 31, 0xffffffff;  add.f32 %f2, %f2, %f5;
    setp.eq.u32 %p1, %r7, 0;
    @!%p1 bra SYNC_DOT;
    mov.u32 %r14, s_red; shl.b32 %r15, %r8, 2; add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], %f2;
SYNC_DOT:
    bar.sync 0;
    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra SYNC_SOFT;
    mov.u32 %r14, s_red;
    ld.shared.f32 %f2, [%r14];
    ld.shared.f32 %f5, [%r14+4];  add.f32 %f2, %f2, %f5;
    ld.shared.f32 %f5, [%r14+8];  add.f32 %f2, %f2, %f5;
    ld.shared.f32 %f5, [%r14+12]; add.f32 %f2, %f2, %f5;
    mul.f32 %f2, %f2, %f0;
    mov.u32 %r14, s_m; ld.shared.f32 %f6, [%r14];
    mov.u32 %r15, s_l; ld.shared.f32 %f7, [%r15];
    max.f32 %f8, %f6, %f2;
    sub.f32 %f9, %f6, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.ftz.f32 %f9, %f9;
    sub.f32 %f10, %f2, %f8; mul.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.ftz.f32 %f10, %f10;
    fma.rn.f32 %f7, %f7, %f9, %f10;
    st.shared.f32 [%r14], %f8;
    st.shared.f32 [%r15], %f7;
    mov.u32 %r14, s_alpha; st.shared.f32 [%r14], %f9;
    mov.u32 %r14, s_w;     st.shared.f32 [%r14], %f10;
SYNC_SOFT:
    bar.sync 0;
    mov.u32 %r14, s_alpha; ld.shared.f32 %f9, [%r14];
    mov.u32 %r14, s_w;     ld.shared.f32 %f10, [%r14];
    mov.u32 %r12, %r6;
ACC_LOOP:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ACC_DONE;
    mul.wide.u32 %rd4, %r12, 2;
    add.u64 %rd5, %rd8, %rd4;
    ld.global.b16 %h1, [%rd5];
    cvt.f32.f16 %f3, %h1;
    mov.u32 %r14, s_acc; shl.b32 %r15, %r12, 2; add.u32 %r14, %r14, %r15;
    ld.shared.f32 %f4, [%r14];
    mul.f32 %f4, %f4, %f9;
    fma.rn.f32 %f4, %f10, %f3, %f4;
    st.shared.f32 [%r14], %f4;
    add.u32 %r12, %r12, 128;
    bra ACC_LOOP;
ACC_DONE:
    bar.sync 0;
    add.u32 %r13, %r13, 1;
    bra POS_LOOP;
FINISH:
    mov.u32 %r15, s_l; ld.shared.f32 %f7, [%r15];
    rcp.approx.ftz.f32 %f11, %f7;
    mov.u32 %r12, %r6;
OUT_LOOP:
    setp.ge.u32 %p0, %r12, %r2;
    @%p0 bra DONE;
    mov.u32 %r14, s_acc; shl.b32 %r15, %r12, 2; add.u32 %r14, %r14, %r15;
    ld.shared.f32 %f4, [%r14];
    mul.f32 %f4, %f4, %f11;
    add.u32 %r13, %r11, %r12;
    mul.wide.u32 %rd4, %r13, 4;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f4;
    add.u32 %r12, %r12, 128;
    bra OUT_LOOP;
DONE:
    ret;
}

.visible .entry conv1d_silu_step_f32(
    .param .u64 p_out,
    .param .u64 p_state,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_channels,
    .param .u32 p_k
) {
    // state layout: [channels, k-1] oldest..newest. w layout: [channels, k] (GGUF [k, channels]).
    .reg .pred %p0, %p1;
    .reg .u32 %r<10>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_state];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_w];
    ld.param.u32 %r0, [p_channels];
    ld.param.u32 %r1, [p_k];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra DONE;
    sub.u32 %r5, %r1, 1; // hist = k - 1
    mul.lo.u32 %r6, %r2, %r5;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd1, %rd4; // state[ch]
    mul.lo.u32 %r7, %r2, %r1;
    mul.wide.u32 %rd6, %r7, 4;
    add.u64 %rd6, %rd3, %rd6; // w[ch]
    mov.f32 %f0, 0f00000000;
    mov.u32 %r8, 0;
CONV_LOOP:
    setp.ge.u32 %p1, %r8, %r5;
    @%p1 bra CONV_LAST;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f1, [%rd8];
    add.u64 %rd8, %rd6, %rd7;
    ld.global.f32 %f2, [%rd8];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 1;
    bra CONV_LOOP;
CONV_LAST:
    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f3, [%rd8];
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.f32 %f2, [%rd8];
    fma.rn.f32 %f0, %f3, %f2, %f0;
    // silu
    mul.f32 %f4, %f0, 0fBF800000;
    mul.f32 %f4, %f4, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f5, %f4;
    add.f32 %f5, %f5, 0f3F800000;
    rcp.approx.ftz.f32 %f6, %f5;
    mul.f32 %f7, %f0, %f6;
    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd8, %rd0, %rd7;
    st.global.f32 [%rd8], %f7;
    // Shift ring state left by 1, append x[ch].
    mov.u32 %r8, 0;
SH_LOOP:
    add.u32 %r9, %r8, 1;
    setp.ge.u32 %p1, %r9, %r5;
    @%p1 bra SH_END;
    mul.wide.u32 %rd7, %r9, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f1, [%rd8];
    sub.u64 %rd8, %rd8, 4;
    st.global.f32 [%rd8], %f1;
    add.u32 %r8, %r8, 1;
    bra SH_LOOP;
SH_END:
    setp.gt.u32 %p1, %r5, 0;
    @!%p1 bra DONE;
    sub.u32 %r8, %r5, 1;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.global.f32 [%rd8], %f3;
DONE:
    ret;
}

.visible .entry gdn_step_f32(
    .param .u64 p_out,
    .param .u64 p_state,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_g,
    .param .u64 p_beta,
    .param .u32 p_d,
    .param .u32 p_vdim,
    .param .u32 p_kheads,
    .param .u32 p_heads
) {
    // 1 CTA per v_head (grid.x = heads), block.x = d (assumes d <= 128).
    // Supports tiled GQA mapping `k_head = v_head % k_heads` (matches llama.cpp
    // _LinearAttentionVReorderBase). When k_heads == heads, k_head == v_head.
    // State layout per head: S[row_v=0..vdim, col_k=0..d] (row-major: row_v * d + col_k).
    // Single step:
    //   S *= exp(g)
    //   kv_mem[row] = sum_j S[row, j] * k[j]
    //   delta[row]  = beta * (v[row] - kv_mem[row])
    //   S[row, j]  += delta[row] * k[j]
    //   out[row]    = sum_j S[row, j] * q[j]
    // Wait: supports vdim <= d and each thread owns one row `row = tid.x`!
    .shared .align 4 .f32 s_k[128];
    .shared .align 4 .f32 s_q[128];
    .reg .pred %p<3>;
    .reg .u32 %r<11>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_state];
    ld.param.u64 %rd2, [p_q];
    ld.param.u64 %rd3, [p_k];
    ld.param.u64 %rd4, [p_v];
    ld.param.u64 %rd5, [p_g];
    ld.param.u64 %rd6, [p_beta];
    ld.param.u32 %r0, [p_d];
    ld.param.u32 %r1, [p_vdim];
    ld.param.u32 %r10, [p_kheads];
    ld.param.u32 %r2, [p_heads];
    mov.u32 %r3, %ctaid.x; // v_head
    mov.u32 %r4, %tid.x;   // row / col index 0..d
    setp.ge.u32 %p0, %r3, %r2;
    @%p0 bra DONE;
    // Load k[k_head, tid] and q[k_head, tid] into shared memory
    setp.lt.u32 %p1, %r4, %r0;
    @!%p1 bra SYNC0;
    rem.u32 %r5, %r3, %r10;
    mad.lo.u32 %r5, %r5, %r0, %r4;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f0, [%rd8];
    mov.u32 %r6, s_k;
    shl.b32 %r7, %r4, 2;
    add.u32 %r6, %r6, %r7;
    st.shared.f32 [%r6], %f0;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f1, [%rd8];
    mov.u32 %r6, s_q;
    add.u32 %r6, %r6, %r7;
    st.shared.f32 [%r6], %f1;
SYNC0:
    bar.sync 0;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra DONE;
    // Load g[head], beta[head]
    mul.wide.u32 %rd7, %r3, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f2, [%rd8];
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f2, %f2; // decay = exp(g)
    add.u64 %rd8, %rd6, %rd7;
    ld.global.f32 %f3, [%rd8]; // beta
    // Row pointer in state: head * vdim * d + row * d
    mul.lo.u32 %r5, %r3, %r1;
    add.u32 %r5, %r5, %r4;
    mul.lo.u32 %r5, %r5, %r0;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd10, %rd1, %rd9;
    // Pass 1: decay S and compute kv_mem = sum(S[row, j] * k[j])
    mov.f32 %f4, 0f00000000;
    mov.u32 %r8, 0;
P1:
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra P1_END;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd11, %rd10, %rd7;
    ld.global.f32 %f5, [%rd11];
    mul.f32 %f5, %f5, %f2;
    st.global.f32 [%rd11], %f5;
    mov.u32 %r6, s_k;
    shl.b32 %r7, %r8, 2;
    add.u32 %r6, %r6, %r7;
    ld.shared.f32 %f6, [%r6];
    fma.rn.f32 %f4, %f5, %f6, %f4;
    add.u32 %r8, %r8, 1;
    bra P1;
P1_END:
    // Load v[head, row]
    mad.lo.u32 %r9, %r3, %r1, %r4;
    mul.wide.u32 %rd7, %r9, 4;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.f32 %f7, [%rd8];
    sub.f32 %f8, %f7, %f4;
    mul.f32 %f8, %f8, %f3; // delta = beta * (v - kv_mem)
    // Pass 2: S[row, j] += delta * k[j], out += S[row, j] * q[j]
    mov.f32 %f9, 0f00000000;
    mov.u32 %r8, 0;
P2:
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra P2_END;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd11, %rd10, %rd7;
    ld.global.f32 %f5, [%rd11];
    mov.u32 %r6, s_k;
    shl.b32 %r7, %r8, 2;
    add.u32 %r6, %r6, %r7;
    ld.shared.f32 %f6, [%r6];
    fma.rn.f32 %f5, %f8, %f6, %f5;
    st.global.f32 [%rd11], %f5;
    mov.u32 %r6, s_q;
    add.u32 %r6, %r6, %r7;
    ld.shared.f32 %f6, [%r6];
    fma.rn.f32 %f9, %f5, %f6, %f9;
    add.u32 %r8, %r8, 1;
    bra P2;
P2_END:
    mul.wide.u32 %rd7, %r9, 4;
    add.u64 %rd8, %rd0, %rd7;
    st.global.f32 [%rd8], %f9;
DONE:
    ret;
}

.visible .entry gdn_gated_rms_silu_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_z,
    .param .u64 p_w,
    .param .u32 p_vdim,
    .param .f32 p_eps
) {
    // nemochonk: y = rms_norm(x * silu(z)) * w (grouped per head of size vdim, w has vdim * n_heads elements)
    .reg .pred %p<3>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_z];
    ld.param.u64 %rd3, [p_w];
    ld.param.u32 %r0, [p_vdim];
    ld.param.f32 %f0, [p_eps];
    mov.u32 %r1, %ctaid.x; // head
    mov.u32 %r2, %tid.x;   // 0..32
    mul.lo.u32 %r3, %r1, %r0;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r4, %r2;
L1:
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra R1;
    add.u32 %r5, %r3, %r4;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4; ld.global.f32 %f2, [%rd5];
    add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f3, [%rd5];
    mul.f32 %f4, %f3, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    rcp.approx.ftz.f32 %f4, %f4;
    mul.f32 %f3, %f3, %f4;
    mul.f32 %f2, %f2, %f3;
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r4, %r4, 32;
    bra L1;
R1:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f1, %f1, %f6;
    add.f32 %f1, %f1, %f0;
    rsqrt.approx.f32 %f7, %f1;
    mov.u32 %r4, %r2;
L2:
    setp.ge.u32 %p1, %r4, %r0;
    @%p1 bra DONE;
    add.u32 %r5, %r3, %r4;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4; ld.global.f32 %f2, [%rd5];
    add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f3, [%rd5];
    add.u64 %rd6, %rd3, %rd4; ld.global.f32 %f6, [%rd6];
    mul.f32 %f4, %f3, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    rcp.approx.ftz.f32 %f4, %f4;
    mul.f32 %f3, %f3, %f4;
    mul.f32 %f2, %f2, %f3;
    mul.f32 %f2, %f2, %f7;
    mul.f32 %f2, %f2, %f6;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f2;
    add.u32 %r4, %r4, 32;
    bra L2;
DONE:
    ret;
}

.visible .entry gdn_gated_rms_sigmoid_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_z,
    .param .u64 p_w,
    .param .u32 p_vdim,
    .param .f32 p_eps
) {
    // qwen4exp: y = rms_norm(x) * w[col] * sigmoid(z) (w broadcast over heads, length vdim)
    .reg .pred %p<3>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_z];
    ld.param.u64 %rd3, [p_w];
    ld.param.u32 %r0, [p_vdim];
    ld.param.f32 %f0, [p_eps];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mul.lo.u32 %r3, %r1, %r0;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r4, %r2;
L1:
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra R1;
    add.u32 %r5, %r3, %r4;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4; ld.global.f32 %f2, [%rd5];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r4, %r4, 32;
    bra L1;
R1:
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 8, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 4, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 2, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 1, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f1, %f1, %f6;
    add.f32 %f1, %f1, %f0;
    rsqrt.approx.f32 %f7, %f1;
    mov.u32 %r4, %r2;
L2:
    setp.ge.u32 %p1, %r4, %r0;
    @%p1 bra DONE;
    add.u32 %r5, %r3, %r4;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4; ld.global.f32 %f2, [%rd5];
    add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f3, [%rd5];
    mul.wide.u32 %rd6, %r4, 4;
    add.u64 %rd6, %rd3, %rd6; ld.global.f32 %f6, [%rd6];
    mul.f32 %f4, %f3, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    rcp.approx.ftz.f32 %f4, %f4;
    mul.f32 %f2, %f2, %f7;
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f2, %f2, %f4;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f2;
    add.u32 %r4, %r4, 32;
    bra L2;
DONE:
    ret;
}
// ---- BailingMoE V3 (Ling 3.3) KDA kernels ----

.visible .entry kda_gate_f32(
    .param .u64 p_out,
    .param .u64 p_raw,
    .param .u64 p_a_log,
    .param .f32 p_lower_bound,
    .param .u32 p_head_dim,
    .param .u32 p_n
) {
    // out[i] = sigmoid(raw[i] * a_log[i / head_dim]) * lower_bound
    // Grid-stride loop over n = head_dim * n_head elements.
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_raw];
    ld.param.u64 %rd2, [p_a_log];
    ld.param.f32 %f0, [p_lower_bound];
    ld.param.u32 %r0, [p_head_dim];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r6, %r2, %r3, %r4; // i = blockIdx.x * blockDim.x + threadIdx.x
    mov.u32 %r8, %nctaid.x;
    mul.lo.u32 %r9, %r8, %r3;       // stride = gridDim.x * blockDim.x
LOOP:
    setp.ge.u32 %p0, %r6, %r1;
    @%p0 bra DONE;
    // h = i / head_dim
    div.u32 %r7, %r6, %r0;
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4]; // a_log[h]
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4]; // raw[i]
    mul.f32 %f3, %f2, %f1;     // raw * a_log
    // sigmoid(x) = 1 / (1 + exp(-x))
    mul.f32 %f4, %f3, 0fBF800000;      // -x
    mul.f32 %f4, %f4, 0f3FB8AA3B;      // -x * log2(e)
    ex2.approx.ftz.f32 %f5, %f4;       // exp(-x)
    add.f32 %f5, %f5, 0f3F800000;      // 1 + exp(-x)
    rcp.approx.ftz.f32 %f6, %f5;       // sigmoid(x)
    mul.f32 %f7, %f6, %f0;             // * lower_bound
    add.u64 %rd5, %rd0, %rd3;
    st.global.f32 [%rd5], %f7;
    add.u32 %r6, %r6, %r9; // i += stride
    bra LOOP;
DONE:
    ret;
}

.visible .entry kda_step_f32(
    .param .u64 p_out,
    .param .u64 p_state,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_g,
    .param .u64 p_beta,
    .param .u32 p_kdim,
    .param .u32 p_vdim,
    .param .u32 p_heads
) {
    // 1 CTA per head (grid.x = heads), block.x = vdim (assumes vdim <= 128, kdim <= 128).
    // State layout per head: S[row_v=0..vdim, col_k=0..kdim] (row-major: row_v * kdim + col_k).
    // g is per-key-dim log-decay [kdim] (NOT scalar per head like gdn_step_f32).
    // Single step:
    //   S[row, j] *= exp(g[j])           (per-column decay)
    //   kv_mem[row] = sum_j S[row, j] * k[j]
    //   delta[row]  = beta * (v[row] - kv_mem[row])
    //   S[row, j]  += delta[row] * k[j]
    //   out[row]    = sum_j S[row, j] * q[j]
    .shared .align 4 .f32 s_k[128];
    .shared .align 4 .f32 s_q[128];
    .shared .align 4 .f32 s_decay[128];
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<12>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_state];
    ld.param.u64 %rd2, [p_q];
    ld.param.u64 %rd3, [p_k];
    ld.param.u64 %rd4, [p_v];
    ld.param.u64 %rd5, [p_g];
    ld.param.u64 %rd6, [p_beta];
    ld.param.u32 %r0, [p_kdim];
    ld.param.u32 %r1, [p_vdim];
    ld.param.u32 %r2, [p_heads];
    mov.u32 %r3, %ctaid.x; // head
    mov.u32 %r4, %tid.x;   // row / col index
    setp.ge.u32 %p0, %r3, %r2;
    @%p0 bra DONE;
    // Load k[head, tid], q[head, tid], g[head, tid] into shared; compute decay = exp(g)
    setp.lt.u32 %p1, %r4, %r0;
    @!%p1 bra SYNC0;
    mad.lo.u32 %r5, %r3, %r0, %r4; // head * kdim + tid
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f0, [%rd8]; // k[head, tid]
    mov.u32 %r6, s_k;
    shl.b32 %r7, %r4, 2;
    add.u32 %r6, %r6, %r7;
    st.shared.f32 [%r6], %f0;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f1, [%rd8]; // q[head, tid]
    mov.u32 %r6, s_q;
    add.u32 %r6, %r6, %r7;
    st.shared.f32 [%r6], %f1;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f2, [%rd8]; // g[head, tid]
    mul.f32 %f2, %f2, 0f3FB8AA3B; // * log2(e)
    ex2.approx.ftz.f32 %f2, %f2;  // decay = exp(g)
    mov.u32 %r6, s_decay;
    add.u32 %r6, %r6, %r7;
    st.shared.f32 [%r6], %f2;
SYNC0:
    bar.sync 0;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra DONE;
    // Load beta[head]
    mul.wide.u32 %rd7, %r3, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.f32 %f3, [%rd8]; // beta
    // Row pointer in state: head * vdim * kdim + row * kdim
    mul.lo.u32 %r5, %r3, %r1;
    add.u32 %r5, %r5, %r4;
    mul.lo.u32 %r5, %r5, %r0;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd10, %rd1, %rd9;
    // Pass 1: decay S[row, j] *= decay[j], compute kv_mem = sum(S[row, j] * k[j])
    mov.f32 %f4, 0f00000000;
    mov.u32 %r8, 0;
P1:
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra P1_END;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd11, %rd10, %rd7;
    ld.global.f32 %f5, [%rd11];
    mov.u32 %r6, s_decay;
    shl.b32 %r7, %r8, 2;
    add.u32 %r6, %r6, %r7;
    ld.shared.f32 %f6, [%r6]; // decay[j]
    mul.f32 %f5, %f5, %f6;
    st.global.f32 [%rd11], %f5;
    mov.u32 %r6, s_k;
    add.u32 %r6, %r6, %r7;
    ld.shared.f32 %f7, [%r6]; // k[j]
    fma.rn.f32 %f4, %f5, %f7, %f4;
    add.u32 %r8, %r8, 1;
    bra P1;
P1_END:
    // Load v[head, row]
    mad.lo.u32 %r9, %r3, %r1, %r4;
    mul.wide.u32 %rd7, %r9, 4;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.f32 %f8, [%rd8];
    sub.f32 %f9, %f8, %f4;
    mul.f32 %f9, %f9, %f3; // delta = beta * (v - kv_mem)
    // Pass 2: S[row, j] += delta * k[j], out += S[row, j] * q[j]
    mov.f32 %f10, 0f00000000;
    mov.u32 %r8, 0;
P2:
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra P2_END;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd11, %rd10, %rd7;
    ld.global.f32 %f5, [%rd11];
    mov.u32 %r6, s_k;
    shl.b32 %r7, %r8, 2;
    add.u32 %r6, %r6, %r7;
    ld.shared.f32 %f6, [%r6]; // k[j]
    fma.rn.f32 %f5, %f9, %f6, %f5; // S[row,j] += delta * k[j]
    st.global.f32 [%rd11], %f5;
    mov.u32 %r6, s_q;
    add.u32 %r6, %r6, %r7;
    ld.shared.f32 %f6, [%r6]; // q[j]
    fma.rn.f32 %f10, %f5, %f6, %f10;
    add.u32 %r8, %r8, 1;
    bra P2;
P2_END:
    mul.wide.u32 %rd7, %r9, 4;
    add.u64 %rd8, %rd0, %rd7;
    st.global.f32 [%rd8], %f10;
DONE:
    ret;
}

// ---- BailingMoE V3 (Ling 3.3) MLA absorbed-attention kernels ----

.visible .entry indexer_store_f32(
    .param .u64 p_raw_k_cache,
    .param .u64 p_raw_gate_cache,
    .param .u64 p_k,
    .param .u64 p_gate,
    .param .u32 p_pos,
    .param .u32 p_dim,
    .param .u32 p_max_ctx
) {
    // Store current token's indexer K and gate into raw caches at row `pos`.
    // raw_k_cache: [max_ctx, dim], raw_gate_cache: [max_ctx, dim], both f32 row-major.
    // k: [dim], gate: [dim]. Grid-stride over dim elements.
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [p_raw_k_cache];
    ld.param.u64 %rd1, [p_raw_gate_cache];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_gate];
    ld.param.u32 %r0, [p_pos];
    ld.param.u32 %r1, [p_dim];
    ld.param.u32 %r2, [p_max_ctx];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5; // i
    mov.u32 %r7, %nctaid.x;
    mul.lo.u32 %r8, %r7, %r4; // stride
STORE_LOOP:
    setp.ge.u32 %p0, %r6, %r1;
    @%p0 bra DONE;
    setp.ge.u32 %p1, %r0, %r2;
    @%p1 bra DONE;
    // cache_row = pos * dim; dst_idx = cache_row + i
    mul.lo.u32 %r9, %r0, %r1;
    add.u32 %r9, %r9, %r6;
    mul.wide.u32 %rd4, %r9, 4;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f0, [%rd6]; // k[i]
    add.u64 %rd7, %rd0, %rd4;
    st.global.f32 [%rd7], %f0;
    add.u64 %rd8, %rd3, %rd5;
    ld.global.f32 %f1, [%rd8]; // gate[i]
    add.u64 %rd9, %rd1, %rd4;
    st.global.f32 [%rd9], %f1;
    add.u32 %r6, %r6, %r8;
    bra STORE_LOOP;
DONE:
    ret;
}

.visible .entry indexer_pool_f32(
    .param .u64 p_pooled_cache,
    .param .u64 p_raw_k_cache,
    .param .u64 p_raw_gate_cache,
    .param .u64 p_ape,
    .param .u64 p_norm_w,
    .param .u64 p_norm_b,
    .param .u32 p_block_idx,
    .param .u32 p_kpool,
    .param .u32 p_dim,
    .param .u32 p_rotary_dim,
    .param .u32 p_max_ctx,
    .param .f32 p_eps,
    .param .u32 p_rope_pos,
    .param .f32 p_freq_base
) {
    // Weighted pooling + LayerNorm + leading-dim interleaved RoPE for one complete block.
    // For block b (kpool consecutive tokens starting at b*kpool):
    //   logits[j,d] = raw_gate[b*kpool+j, d] + ape[j, d]     (ape layout: [kpool, dim])
    //   probs[j,d]  = softmax_over_j(logits[:,d])              (per-channel softmax over block)
    //   pooled[d]   = sum_j probs[j,d] * raw_k[b*kpool+j, d]
    //   normed[d]   = LayerNorm(pooled, norm_w, norm_b, eps)   (across dim)
    //   out[d]      = RoPE_interleaved_leading(normed, rotary_dim, pos=b*kpool)
    //   pooled_cache[b, d] = out[d]
    // Single CTA, 128 threads. dim <= 128, kpool <= 8.
    .shared .align 4 .f32 s_pooled[128];
    .shared .align 4 .f32 s_mean;
    .shared .align 4 .f32 s_var;
    .shared .align 4 .f32 s_red[4];
    .reg .pred %p<5>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<20>;
    ld.param.u64 %rd0, [p_pooled_cache];
    ld.param.u64 %rd1, [p_raw_k_cache];
    ld.param.u64 %rd2, [p_raw_gate_cache];
    ld.param.u64 %rd3, [p_ape];
    ld.param.u64 %rd4, [p_norm_w];
    ld.param.u64 %rd5, [p_norm_b];
    ld.param.u32 %r0, [p_block_idx];
    ld.param.u32 %r1, [p_kpool];
    ld.param.u32 %r2, [p_dim];
    ld.param.u32 %r3, [p_rotary_dim];
    ld.param.u32 %r4, [p_max_ctx];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r5, [p_rope_pos];
    ld.param.f32 %f1, [p_freq_base];
    mov.u32 %r6, %tid.x; // 0..128

    // base_token = block_idx * kpool
    mul.lo.u32 %r7, %r0, %r1;

    // Pass 1: compute pooled[d] = sum_j softmax_j(gate[j,d]+ape[j,d]) * raw_k[j,d]
    // For each channel d (thread-strided), compute softmax over kpool then weighted sum.
    mov.u32 %r8, %r6; // d = tid
POOL_D_LOOP:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra POOL_D_DONE;
    // Find max logit over j for numerical stability
    mov.f32 %f2, 0fFF800000; // -inf
    mov.u32 %r9, 0; // j
POOL_MAX_LOOP:
    setp.ge.u32 %p1, %r9, %r1;
    @%p1 bra POOL_MAX_DONE;
    // gate_idx = (base_token + j) * dim + d
    add.u32 %r10, %r7, %r9;
    mul.lo.u32 %r10, %r10, %r2;
    add.u32 %r10, %r10, %r8;
    mul.wide.u32 %rd6, %r10, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f3, [%rd7]; // gate[j,d]
    // ape_idx = j * dim + d
    mul.lo.u32 %r11, %r9, %r2;
    add.u32 %r11, %r11, %r8;
    mul.wide.u32 %rd8, %r11, 4;
    add.u64 %rd9, %rd3, %rd8;
    ld.global.f32 %f4, [%rd9]; // ape[j,d]
    add.f32 %f5, %f3, %f4; // logit
    max.f32 %f2, %f2, %f5;
    add.u32 %r9, %r9, 1;
    bra POOL_MAX_LOOP;
POOL_MAX_DONE:
    // Compute sum of exp(logit - max) and weighted sum of raw_k
    mov.f32 %f6, 0f00000000; // sum_exp
    mov.f32 %f7, 0f00000000; // weighted_sum
    mov.u32 %r9, 0; // j
POOL_SUM_LOOP:
    setp.ge.u32 %p1, %r9, %r1;
    @%p1 bra POOL_SUM_DONE;
    add.u32 %r10, %r7, %r9;
    mul.lo.u32 %r10, %r10, %r2;
    add.u32 %r10, %r10, %r8;
    mul.wide.u32 %rd6, %r10, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f3, [%rd7]; // gate[j,d]
    mul.lo.u32 %r11, %r9, %r2;
    add.u32 %r11, %r11, %r8;
    mul.wide.u32 %rd8, %r11, 4;
    add.u64 %rd9, %rd3, %rd8;
    ld.global.f32 %f4, [%rd9]; // ape[j,d]
    add.f32 %f5, %f3, %f4; // logit
    sub.f32 %f8, %f5, %f2; // logit - max
    mul.f32 %f8, %f8, 0f3FB8AA3B; // * log2(e)
    ex2.approx.ftz.f32 %f9, %f8; // exp(logit - max)
    add.f32 %f6, %f6, %f9; // sum_exp += exp
    // raw_k[j,d]
    add.u64 %rd10, %rd1, %rd6;
    ld.global.f32 %f10, [%rd10]; // raw_k[j,d]
    fma.rn.f32 %f7, %f9, %f10, %f7; // weighted_sum += exp * raw_k
    add.u32 %r9, %r9, 1;
    bra POOL_SUM_LOOP;
POOL_SUM_DONE:
    // pooled[d] = weighted_sum / sum_exp
    rcp.approx.ftz.f32 %f11, %f6;
    mul.f32 %f12, %f7, %f11;
    // Store to shared for LayerNorm
    mov.u32 %r12, s_pooled;
    shl.b32 %r13, %r8, 2;
    add.u32 %r12, %r12, %r13;
    st.shared.f32 [%r12], %f12;
    add.u32 %r8, %r8, 128;
    bra POOL_D_LOOP;
POOL_D_DONE:
    bar.sync 0;

    // Pass 2: LayerNorm across dim - compute mean
    mov.f32 %f13, 0f00000000;
    mov.u32 %r8, %r6;
LN_MEAN_LOOP:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra LN_MEAN_DONE;
    mov.u32 %r12, s_pooled;
    shl.b32 %r13, %r8, 2;
    add.u32 %r12, %r12, %r13;
    ld.shared.f32 %f14, [%r12];
    add.f32 %f13, %f13, %f14;
    add.u32 %r8, %r8, 128;
    bra LN_MEAN_LOOP;
LN_MEAN_DONE:
    // Warp reduce sum
    shfl.sync.bfly.b32 %f15, %f13, 16, 31, 0xffffffff; add.f32 %f13, %f13, %f15;
    shfl.sync.bfly.b32 %f15, %f13, 8, 31, 0xffffffff; add.f32 %f13, %f13, %f15;
    shfl.sync.bfly.b32 %f15, %f13, 4, 31, 0xffffffff; add.f32 %f13, %f13, %f15;
    shfl.sync.bfly.b32 %f15, %f13, 2, 31, 0xffffffff; add.f32 %f13, %f13, %f15;
    shfl.sync.bfly.b32 %f15, %f13, 1, 31, 0xffffffff; add.f32 %f13, %f13, %f15;
    and.b32 %r14, %r6, 31;
    shr.u32 %r15, %r6, 5;
    setp.eq.u32 %p2, %r14, 0;
    @!%p2 bra LN_MEAN_SYNC;
    mov.u32 %r12, s_red;
    shl.b32 %r13, %r15, 2;
    add.u32 %r12, %r12, %r13;
    st.shared.f32 [%r12], %f13;
LN_MEAN_SYNC:
    bar.sync 0;
    setp.eq.u32 %p2, %r6, 0;
    @!%p2 bra LN_MEAN_BCAST;
    mov.u32 %r12, s_red;
    ld.shared.f32 %f13, [%r12];
    ld.shared.f32 %f15, [%r12+4]; add.f32 %f13, %f13, %f15;
    ld.shared.f32 %f15, [%r12+8]; add.f32 %f13, %f13, %f15;
    ld.shared.f32 %f15, [%r12+12]; add.f32 %f13, %f13, %f15;
    cvt.rn.f32.u32 %f16, %r2;
    div.rn.f32 %f13, %f13, %f16; // mean = sum / dim
    mov.u32 %r12, s_mean;
    st.shared.f32 [%r12], %f13;
LN_MEAN_BCAST:
    bar.sync 0;
    mov.u32 %r12, s_mean;
    ld.shared.f32 %f13, [%r12]; // mean

    // Pass 3: compute variance
    mov.f32 %f14, 0f00000000;
    mov.u32 %r8, %r6;
LN_VAR_LOOP:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra LN_VAR_DONE;
    mov.u32 %r12, s_pooled;
    shl.b32 %r13, %r8, 2;
    add.u32 %r12, %r12, %r13;
    ld.shared.f32 %f15, [%r12];
    sub.f32 %f16, %f15, %f13; // x - mean
    fma.rn.f32 %f14, %f16, %f16, %f14;
    add.u32 %r8, %r8, 128;
    bra LN_VAR_LOOP;
LN_VAR_DONE:
    shfl.sync.bfly.b32 %f15, %f14, 16, 31, 0xffffffff; add.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14, 8, 31, 0xffffffff; add.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14, 4, 31, 0xffffffff; add.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14, 2, 31, 0xffffffff; add.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14, 1, 31, 0xffffffff; add.f32 %f14, %f14, %f15;
    setp.eq.u32 %p3, %r14, 0;
    @!%p3 bra LN_VAR_SYNC;
    mov.u32 %r12, s_red;
    shl.b32 %r13, %r15, 2;
    add.u32 %r12, %r12, %r13;
    st.shared.f32 [%r12], %f14;
LN_VAR_SYNC:
    bar.sync 0;
    setp.eq.u32 %p3, %r6, 0;
    @!%p3 bra LN_VAR_BCAST;
    mov.u32 %r12, s_red;
    ld.shared.f32 %f14, [%r12];
    ld.shared.f32 %f15, [%r12+4]; add.f32 %f14, %f14, %f15;
    ld.shared.f32 %f15, [%r12+8]; add.f32 %f14, %f14, %f15;
    ld.shared.f32 %f15, [%r12+12]; add.f32 %f14, %f14, %f15;
    cvt.rn.f32.u32 %f16, %r2;
    div.rn.f32 %f14, %f14, %f16; // var = sum_sq / dim
    add.f32 %f14, %f14, %f0; // var + eps
    rsqrt.approx.f32 %f17, %f14; // inv_std
    mov.u32 %r12, s_var;
    st.shared.f32 [%r12], %f17;
LN_VAR_BCAST:
    bar.sync 0;
    mov.u32 %r12, s_var;
    ld.shared.f32 %f17, [%r12]; // inv_std

    // Pass 4: LayerNorm affine + leading-dim interleaved RoPE + store
    // First apply LayerNorm: normed[d] = (pooled[d] - mean) * inv_std * w[d] + b[d]
    mov.u32 %r8, %r6;
LN_AFFINE_LOOP:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra LN_AFFINE_DONE;
    mov.u32 %r12, s_pooled;
    shl.b32 %r13, %r8, 2;
    add.u32 %r12, %r12, %r13;
    ld.shared.f32 %f15, [%r12];
    sub.f32 %f16, %f15, %f13; // x - mean
    mul.f32 %f16, %f16, %f17; // * inv_std
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f18, [%rd7]; // norm_w[d]
    add.u64 %rd8, %rd5, %rd6;
    ld.global.f32 %f19, [%rd8]; // norm_b[d]
    fma.rn.f32 %f16, %f16, %f18, %f19; // * w + b
    st.shared.f32 [%r12], %f16; // store back to shared
    add.u32 %r8, %r8, 128;
    bra LN_AFFINE_LOOP;
LN_AFFINE_DONE:
    bar.sync 0;

    // Pass 5: interleaved RoPE on leading rotary_dim channels
    // pair i = (2i, 2i+1) for i in 0..rotary_dim/2
    shr.u32 %r16, %r3, 1; // half = rotary_dim / 2
    mov.u32 %r8, %r6;
ROPE_LOOP:
    setp.ge.u32 %p0, %r8, %r16;
    @%p0 bra ROPE_DONE;
    // freq = freq_base ^ (-2*i / rotary_dim)
    cvt.rn.f32.u32 %f2, %r8;
    mul.f32 %f2, %f2, 0fC0000000;
    cvt.rn.f32.u32 %f3, %r3;
    div.rn.f32 %f2, %f2, %f3;
    lg2.approx.ftz.f32 %f4, %f1;
    mul.f32 %f2, %f2, %f4;
    ex2.approx.ftz.f32 %f5, %f2;
    cvt.rn.f32.u32 %f6, %r5;
    mul.f32 %f7, %f6, %f5; // angle = pos * freq
    sin.approx.ftz.f32 %f8, %f7; // sin
    cos.approx.ftz.f32 %f9, %f7; // cos
    // indices: i0 = 2*i, i1 = 2*i + 1
    shl.b32 %r17, %r8, 1;
    add.u32 %r18, %r17, 1;
    // load x0, x1 from shared
    mov.u32 %r12, s_pooled;
    shl.b32 %r13, %r17, 2;
    add.u32 %r12, %r12, %r13;
    ld.shared.f32 %f10, [%r12]; // x0
    mov.u32 %r12, s_pooled;
    shl.b32 %r13, %r18, 2;
    add.u32 %r12, %r12, %r13;
    ld.shared.f32 %f11, [%r12]; // x1
    // y0 = x0*cos - x1*sin; y1 = x0*sin + x1*cos
    mul.f32 %f12, %f11, %f8;
    mul.f32 %f13, %f10, %f9;
    sub.f32 %f14, %f13, %f12; // y0
    mul.f32 %f15, %f10, %f8;
    fma.rn.f32 %f16, %f11, %f9, %f15; // y1
    // store back
    mov.u32 %r12, s_pooled;
    shl.b32 %r13, %r17, 2;
    add.u32 %r12, %r12, %r13;
    st.shared.f32 [%r12], %f14;
    mov.u32 %r12, s_pooled;
    shl.b32 %r13, %r18, 2;
    add.u32 %r12, %r12, %r13;
    st.shared.f32 [%r12], %f16;
    add.u32 %r8, %r8, 128;
    bra ROPE_LOOP;
ROPE_DONE:
    bar.sync 0;

    // Pass 6: write pooled_cache[block_idx, d] = s_pooled[d]
    mov.u32 %r8, %r6;
WRITE_LOOP:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra DONE;
    mov.u32 %r12, s_pooled;
    shl.b32 %r13, %r8, 2;
    add.u32 %r12, %r12, %r13;
    ld.shared.f32 %f2, [%r12];
    // dst_idx = block_idx * dim + d
    mul.lo.u32 %r9, %r0, %r2;
    add.u32 %r9, %r9, %r8;
    mul.wide.u32 %rd6, %r9, 4;
    add.u64 %rd7, %rd0, %rd6;
    st.global.f32 [%rd7], %f2;
    add.u32 %r8, %r8, 128;
    bra WRITE_LOOP;
DONE:
    ret;
}

.visible .entry mla_rope_trailing_f32(
    .param .u64 p_x,
    .param .u32 p_hdim,
    .param .u32 p_nheads,
    .param .u32 p_pos,
    .param .u32 p_nrot,
    .param .f32 p_freq_base,
    .param .u32 p_neox
) {
    // Like rope_f32 but applies RoPE to the TRAILING p_nrot dims of each head
    // (MLA: qk_nope dims first, then qk_rope dims). grid.x = n_heads, block.x = 64.
    .reg .pred %p<5>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r0, [p_hdim];
    ld.param.u32 %r1, [p_nheads];
    ld.param.u32 %r2, [p_pos];
    ld.param.u32 %r3, [p_nrot];
    ld.param.f32 %f0, [p_freq_base];
    ld.param.u32 %r4, [p_neox];
    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    shr.u32 %r6, %r3, 1;       // half = nrot / 2
    sub.u32 %r12, %r0, %r3;    // rope_offset = hdim - nrot
    mov.u32 %r7, %tid.x;
LOOP:
    setp.ge.u32 %p1, %r7, %r6;
    @%p1 bra DONE;
    // freq = freq_base ^ (-2*i / nrot)
    cvt.rn.f32.u32 %f1, %r7;
    mul.f32 %f1, %f1, 0fC0000000;
    cvt.rn.f32.u32 %f2, %r3;
    div.rn.f32 %f1, %f1, %f2;
    lg2.approx.ftz.f32 %f3, %f0;
    mul.f32 %f1, %f1, %f3;
    ex2.approx.ftz.f32 %f4, %f1;
    cvt.rn.f32.u32 %f5, %r2;
    mul.f32 %f6, %f5, %f4;
    sin.approx.ftz.f32 %f7, %f6;
    cos.approx.ftz.f32 %f8, %f6;
    setp.ne.u32 %p2, %r4, 0;
    // pair indices within the rope sub-range, then add rope_offset
    shl.b32 %r8, %r7, 1;       // 2*i (interleaved first)
    add.u32 %r9, %r7, %r6;     // i + half (neox first)
    selp.u32 %r8, %r7, %r8, %p2;   // neox ? i : 2*i
    shl.b32 %r9, %r7, 1;
    add.u32 %r9, %r9, 1;       // 2*i + 1 (interleaved second)
    add.u32 %r10, %r7, %r6;    // i + half (neox second)
    selp.u32 %r9, %r10, %r9, %p2;  // neox ? i+half : 2*i+1
    add.u32 %r8, %r8, %r12;    // + rope_offset
    add.u32 %r9, %r9, %r12;    // + rope_offset
    mul.lo.u32 %r10, %r5, %r0; // head * hdim
    add.u32 %r11, %r10, %r8;
    mul.wide.u32 %rd1, %r11, 4;
    add.u64 %rd2, %rd0, %rd1;
    add.u32 %r11, %r10, %r9;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f9, [%rd2];
    ld.global.f32 %f10, [%rd4];
    mul.f32 %f11, %f10, %f7;
    mul.f32 %f12, %f9, %f8;
    sub.f32 %f12, %f12, %f11;
    st.global.f32 [%rd2], %f12;
    mul.f32 %f13, %f9, %f7;
    fma.rn.f32 %f13, %f10, %f8, %f13;
    st.global.f32 [%rd4], %f13;
    mov.u32 %r11, %ntid.x;
    add.u32 %r7, %r7, %r11;
    bra LOOP;
DONE:
    ret;
}

.visible .entry mla_extract_nope_f32(
    .param .u64 p_out,
    .param .u64 p_q_full,
    .param .u32 p_n_head,
    .param .u32 p_qk_nope,
    .param .u32 p_qk_total
) {
    // Extract NoPE channels from interleaved Q layout.
    // q_full: [n_head, qk_total] where each head = [nope(qk_nope), rope(qk_total - qk_nope)].
    // out: [n_head, qk_nope] contiguous. Grid-stride over n_head * qk_nope.
    .reg .pred %p<2>;
    .reg .u32 %r<13>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q_full];
    ld.param.u32 %r0, [p_n_head];
    ld.param.u32 %r1, [p_qk_nope];
    ld.param.u32 %r2, [p_qk_total];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5; // flat idx in [0, n_head * qk_nope)
    mov.u32 %r7, %nctaid.x;
    mul.lo.u32 %r8, %r7, %r4; // stride
    mul.lo.u32 %r9, %r0, %r1; // total = n_head * qk_nope
EX_LOOP:
    setp.ge.u32 %p0, %r6, %r9;
    @%p0 bra DONE;
    // h = idx / qk_nope, d = idx % qk_nope
    div.u32 %r10, %r6, %r1;   // h (reuse r10; need more regs)
    // PTX doesn't have rem directly; compute d = idx - h * qk_nope
    mul.lo.u32 %r11, %r10, %r1;
    sub.u32 %r11, %r6, %r11;  // d
    // src = q_full + (h * qk_total + d) * 4
    mad.lo.u32 %r12, %r10, %r2, %r11;
    mul.wide.u32 %rd2, %r12, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f0;
    add.u32 %r6, %r6, %r8;
    bra EX_LOOP;
DONE:
    ret;
}

.visible .entry mla_build_q_eff_f32(
    .param .u64 p_q_eff,
    .param .u64 p_q_abs,
    .param .u64 p_q_full,
    .param .u32 p_n_head,
    .param .u32 p_kv_lora,
    .param .u32 p_qk_nope,
    .param .u32 p_qk_total
) {
    // Build Q_eff: [n_head, qk_total_out] where qk_total_out = kv_lora + (qk_total - qk_nope).
    // q_eff[h, 0..kv_lora] = q_abs[h, 0..kv_lora]
    // q_eff[h, kv_lora..] = q_full[h, qk_nope..qk_total]  (the rope channels)
    // Grid-stride over n_head * (kv_lora + qk_rope).
    .reg .pred %p<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [p_q_eff];
    ld.param.u64 %rd1, [p_q_abs];
    ld.param.u64 %rd2, [p_q_full];
    ld.param.u32 %r0, [p_n_head];
    ld.param.u32 %r1, [p_kv_lora];
    ld.param.u32 %r2, [p_qk_nope];
    ld.param.u32 %r3, [p_qk_total];
    sub.u32 %r4, %r3, %r2;       // qk_rope = qk_total - qk_nope
    add.u32 %r5, %r1, %r4;       // qk_total_out = kv_lora + qk_rope
    mul.lo.u32 %r6, %r0, %r5;    // total elements
    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9; // flat idx
    mov.u32 %r11, %nctaid.x;
    mul.lo.u32 %r12, %r11, %r8;  // stride
BUILD_LOOP:
    setp.ge.u32 %p0, %r10, %r6;
    @%p0 bra DONE;
    div.u32 %r13, %r10, %r5;     // h = idx / qk_total_out
    mul.lo.u32 %r14, %r13, %r5;
    sub.u32 %r14, %r10, %r14;    // d = idx % qk_total_out
    setp.lt.u32 %p1, %r14, %r1;  // d < kv_lora?
    @%p1 bra FROM_ABS;
    // From q_full rope channels: src = q_full + (h * qk_total + qk_nope + (d - kv_lora)) * 4
    sub.u32 %r14, %r14, %r1;     // d' = d - kv_lora (rope channel idx)
    add.u32 %r14, %r14, %r2;     // + qk_nope
    mad.lo.u32 %r15, %r13, %r3, %r14;
    mul.wide.u32 %rd3, %r15, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    bra WRITE_OUT;
FROM_ABS:
    // From q_abs: src = q_abs + (h * kv_lora + d) * 4
    mad.lo.u32 %r15, %r13, %r1, %r14;
    mul.wide.u32 %rd3, %r15, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];
WRITE_OUT:
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd0, %rd5;
    st.global.f32 [%rd6], %f0;
    add.u32 %r10, %r10, %r12;
    bra BUILD_LOOP;
DONE:
    ret;
}

.visible .entry mla_store_cache_f32(
    .param .u64 p_cache,
    .param .u64 p_kv_all,
    .param .u64 p_kv_norm,
    .param .u32 p_pos,
    .param .u32 p_kv_lora,
    .param .u32 p_qk_rope,
    .param .u32 p_max_ctx,
    .param .f32 p_eps,
    .param .u32 p_rope_pos,
    .param .f32 p_freq_base
) {
    // Fused: RMSNorm(latent) + NeoX split-half RoPE(k_rope) + store into cache row.
    // kv_all: [kv_lora + qk_rope] = [latent_raw(kv_lora), k_rope_raw(qk_rope)].
    // cache: [max_ctx, kv_lora + qk_rope]; row pos = [rmsnorm(latent), rope(k_rope)].
    // Single CTA, 128 threads. kv_lora <= 512, qk_rope <= 128.
    .shared .align 4 .f32 s_latent[512];
    .shared .align 4 .f32 s_red[4];
    .shared .align 4 .f32 s_scale;
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd0, [p_cache];
    ld.param.u64 %rd1, [p_kv_all];
    ld.param.u64 %rd2, [p_kv_norm];
    ld.param.u32 %r0, [p_pos];
    ld.param.u32 %r1, [p_kv_lora];
    ld.param.u32 %r2, [p_qk_rope];
    ld.param.u32 %r3, [p_max_ctx];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r4, [p_rope_pos];
    ld.param.f32 %f1, [p_freq_base];
    mov.u32 %r5, %tid.x; // 0..128
    add.u32 %r6, %r1, %r2; // qk_total
    // cache row base = cache + pos * qk_total * 4
    mul.lo.u32 %r7, %r0, %r6;
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd0, %rd3; // cache row ptr

    // Pass 1: load latent_raw into shared, compute sum of squares
    mov.f32 %f2, 0f00000000;
    mov.u32 %r8, %r5;
L1:
    setp.ge.u32 %p0, %r8, %r1;
    @%p0 bra L1_DONE;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6]; // latent_raw[i]
    mov.u32 %r9, s_latent;
    shl.b32 %r10, %r8, 2;
    add.u32 %r9, %r9, %r10;
    st.shared.f32 [%r9], %f3;
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r8, %r8, 128;
    bra L1;
L1_DONE:
    // Warp reduce sum_sq
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 8, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    and.b32 %r11, %r5, 31;
    shr.u32 %r12, %r5, 5;
    setp.eq.u32 %p1, %r11, 0;
    @!%p1 bra SYNC_RED;
    mov.u32 %r9, s_red;
    shl.b32 %r10, %r12, 2;
    add.u32 %r9, %r9, %r10;
    st.shared.f32 [%r9], %f2;
SYNC_RED:
    bar.sync 0;
    setp.eq.u32 %p1, %r5, 0;
    @!%p1 bra SYNC_SCALE;
    mov.u32 %r9, s_red;
    ld.shared.f32 %f2, [%r9];
    ld.shared.f32 %f4, [%r9+4]; add.f32 %f2, %f2, %f4;
    ld.shared.f32 %f4, [%r9+8]; add.f32 %f2, %f2, %f4;
    ld.shared.f32 %f4, [%r9+12]; add.f32 %f2, %f2, %f4;
    cvt.rn.f32.u32 %f5, %r1;
    div.rn.f32 %f2, %f2, %f5;
    add.f32 %f2, %f2, %f0;
    rsqrt.approx.f32 %f6, %f2;
    mov.u32 %r9, s_scale;
    st.shared.f32 [%r9], %f6;
SYNC_SCALE:
    bar.sync 0;
    mov.u32 %r9, s_scale;
    ld.shared.f32 %f6, [%r9]; // rms scale

    // Pass 2: write rmsnorm(latent) * kv_norm to cache row [0..kv_lora]
    mov.u32 %r8, %r5;
L2:
    setp.ge.u32 %p0, %r8, %r1;
    @%p0 bra L2_DONE;
    mov.u32 %r9, s_latent;
    shl.b32 %r10, %r8, 2;
    add.u32 %r9, %r9, %r10;
    ld.shared.f32 %f3, [%r9];
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f7, [%rd6]; // kv_norm[i]
    mul.f32 %f3, %f3, %f6;
    mul.f32 %f3, %f3, %f7;
    add.u64 %rd7, %rd4, %rd5;
    st.global.f32 [%rd7], %f3;
    add.u32 %r8, %r8, 128;
    bra L2;
L2_DONE:
    bar.sync 0;

    // Pass 3: RoPE on k_rope (NeoX split-half pairs) and write to cache row [kv_lora..qk_total]
    // k_rope_raw is at kv_all[kv_lora..kv_lora+qk_rope]
    // NeoX: pair i = (i, i+half), i in 0..qk_rope/2.
    // The GGUF converter permuted kv_a_proj_with_mqa trailing rope channels to NeoX ordering.
    shr.u32 %r13, %r2, 1; // half = qk_rope / 2
    mov.u32 %r8, %r5;
L3:
    setp.ge.u32 %p0, %r8, %r13;
    @%p0 bra DONE;
    // freq = freq_base ^ (-2*i / qk_rope)
    cvt.rn.f32.u32 %f8, %r8;
    mul.f32 %f8, %f8, 0fC0000000;
    cvt.rn.f32.u32 %f9, %r2;
    div.rn.f32 %f8, %f8, %f9;
    lg2.approx.ftz.f32 %f10, %f1;
    mul.f32 %f8, %f8, %f10;
    ex2.approx.ftz.f32 %f11, %f8;
    cvt.rn.f32.u32 %f12, %r4;
    mul.f32 %f13, %f12, %f11;
    sin.approx.ftz.f32 %f7, %f13; // sin
    cos.approx.ftz.f32 %f8, %f13; // cos (reuse f8)
    // NeoX indices: i0 = kv_lora + i, i1 = kv_lora + i + half
    add.u32 %r14, %r8, %r1;   // i0 = kv_lora + i
    add.u32 %r15, %r14, %r13; // i1 = i0 + half
    mul.wide.u32 %rd5, %r14, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f9, [%rd6]; // x0
    mul.wide.u32 %rd5, %r15, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f10, [%rd6]; // x1
    // y0 = x0 * cos - x1 * sin
    mul.f32 %f11, %f10, %f7;
    mul.f32 %f12, %f9, %f8;
    sub.f32 %f12, %f12, %f11;
    // y1 = x0 * sin + x1 * cos
    mul.f32 %f13, %f9, %f7;
    fma.rn.f32 %f13, %f10, %f8, %f13;
    // write to cache row
    mul.wide.u32 %rd5, %r14, 4;
    add.u64 %rd7, %rd4, %rd5;
    st.global.f32 [%rd7], %f12;
    mul.wide.u32 %rd5, %r15, 4;
    add.u64 %rd7, %rd4, %rd5;
    st.global.f32 [%rd7], %f13;
    add.u32 %r8, %r8, 128;
    bra L3;
DONE:
    ret;
}

.visible .entry mla_head_gate_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_gate,
    .param .u32 p_v_dim,
    .param .u32 p_n
) {
    // out[h * v_dim + d] = x[h * v_dim + d] * sigmoid(gate[h])
    // n = n_head * v_dim total elements. Grid-stride loop.
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_gate];
    ld.param.u32 %r0, [p_v_dim];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4; // i
    mov.u32 %r6, %nctaid.x;
    mul.lo.u32 %r7, %r6, %r3; // stride
GATE_LOOP:
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    div.u32 %r8, %r5, %r0; // h = i / v_dim
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4]; // gate[h]
    // sigmoid(gate[h])
    mul.f32 %f1, %f0, 0fBF800000;
    mul.f32 %f1, %f1, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f2, %f1;
    add.f32 %f2, %f2, 0f3F800000;
    rcp.approx.ftz.f32 %f3, %f2; // sigmoid
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f4, [%rd6]; // x[i]
    mul.f32 %f5, %f4, %f3;
    add.u64 %rd7, %rd0, %rd5;
    st.global.f32 [%rd7], %f5;
    add.u32 %r5, %r5, %r7;
    bra GATE_LOOP;
DONE:
    ret;
}

.visible .entry mla_q_absorb_f32(
    .param .u64 p_out,
    .param .u64 p_q_nope,
    .param .u64 p_wk_b,
    .param .u32 p_n_head,
    .param .u32 p_qk_nope,
    .param .u32 p_kv_lora
) {
    // Absorb Q nope into latent space: out[h, r] = sum_d wk_b[h, r, d] * q_nope[h, d]
    // wk_b memory layout: [n_head, kv_lora, qk_nope] (GGUF dims [qk_nope, kv_lora, n_head]).
    // q_nope layout: [n_head, qk_nope]. out layout: [n_head, kv_lora].
    // 1 CTA per head, 128 threads. Each warp handles output rows strided by 4.
    .shared .align 4 .f32 s_q[128];
    .reg .pred %p<3>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q_nope];
    ld.param.u64 %rd2, [p_wk_b];
    ld.param.u32 %r0, [p_n_head];
    ld.param.u32 %r1, [p_qk_nope];
    ld.param.u32 %r2, [p_kv_lora];
    mov.u32 %r3, %ctaid.x; // head
    mov.u32 %r4, %tid.x;   // 0..128
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra DONE;
    // Load q_nope[head, :] into shared (qk_nope <= 128)
    mov.u32 %r5, %r4;
QLOAD:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra QLOAD_DONE;
    mad.lo.u32 %r6, %r3, %r1, %r5;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];
    mov.u32 %r7, s_q;
    shl.b32 %r8, %r5, 2;
    add.u32 %r7, %r7, %r8;
    st.shared.f32 [%r7], %f0;
    add.u32 %r5, %r5, 128;
    bra QLOAD;
QLOAD_DONE:
    bar.sync 0;
    // Each thread computes one or more output rows r = tid, tid+128, ...
    // out[h, r] = sum_d wk_b[h, r, d] * q_nope[h, d]
    // wk_b[h] base = wk_b + h * kv_lora * qk_nope * 4
    mul.lo.u32 %r9, %r2, %r1; // kv_lora * qk_nope
    mad.lo.u32 %r10, %r3, %r9, 0; // h * kv_lora * qk_nope
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd2, %rd5; // wk_b[h] base
    mov.u32 %r11, %r4; // r = tid
OUT_LOOP:
    setp.ge.u32 %p1, %r11, %r2;
    @%p1 bra OUT_DONE;
    // wk_b[h, r, :] base = wk_b[h] + r * qk_nope * 4
    mul.lo.u32 %r12, %r11, %r1;
    mul.wide.u32 %rd7, %r12, 4;
    add.u64 %rd8, %rd6, %rd7;
    mov.f32 %f1, 0f00000000; // accumulator
    mov.u32 %r13, 0; // d
DOT_LOOP:
    setp.ge.u32 %p2, %r13, %r1;
    @%p2 bra DOT_DONE;
    mul.wide.u32 %rd3, %r13, 4;
    add.u64 %rd4, %rd8, %rd3;
    ld.global.f32 %f2, [%rd4]; // wk_b[h, r, d]
    mov.u32 %r7, s_q;
    shl.b32 %r8, %r13, 2;
    add.u32 %r7, %r7, %r8;
    ld.shared.f32 %f3, [%r7]; // q_nope[h, d]
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r13, %r13, 1;
    bra DOT_LOOP;
DOT_DONE:
    // out[h, r] = out + h * kv_lora + r
    mad.lo.u32 %r6, %r3, %r2, %r11;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd0, %rd3;
    st.global.f32 [%rd4], %f1;
    add.u32 %r11, %r11, 128;
    bra OUT_LOOP;
OUT_DONE:
DONE:
    ret;
}

.visible .entry mla_v_up_f32(
    .param .u64 p_out,
    .param .u64 p_ctx,
    .param .u64 p_wv_b,
    .param .u32 p_n_head,
    .param .u32 p_v_dim,
    .param .u32 p_kv_lora
) {
    // V up-projection: out[h, d] = sum_r wv_b[h, d, r] * ctx[h, r]
    // wv_b memory layout: [n_head, v_dim, kv_lora] (GGUF dims [kv_lora, v_dim, n_head]).
    // ctx layout: [n_head, kv_lora]. out layout: [n_head, v_dim].
    // 1 CTA per head, 128 threads.
    .shared .align 4 .f32 s_ctx[512];
    .reg .pred %p<3>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_ctx];
    ld.param.u64 %rd2, [p_wv_b];
    ld.param.u32 %r0, [p_n_head];
    ld.param.u32 %r1, [p_v_dim];
    ld.param.u32 %r2, [p_kv_lora];
    mov.u32 %r3, %ctaid.x; // head
    mov.u32 %r4, %tid.x;   // 0..128
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra DONE;
    // Load ctx[head, :] into shared (kv_lora <= 512)
    mov.u32 %r5, %r4;
CLOAD:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra CLOAD_DONE;
    mad.lo.u32 %r6, %r3, %r2, %r5;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];
    mov.u32 %r7, s_ctx;
    shl.b32 %r8, %r5, 2;
    add.u32 %r7, %r7, %r8;
    st.shared.f32 [%r7], %f0;
    add.u32 %r5, %r5, 128;
    bra CLOAD;
CLOAD_DONE:
    bar.sync 0;
    // wv_b[h] base = wv_b + h * v_dim * kv_lora * 4
    mul.lo.u32 %r9, %r1, %r2; // v_dim * kv_lora
    mul.lo.u32 %r10, %r3, %r9;
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd2, %rd5; // wv_b[h] base
    mov.u32 %r11, %r4; // d = tid
VOUT_LOOP:
    setp.ge.u32 %p1, %r11, %r1;
    @%p1 bra VOUT_DONE;
    // wv_b[h, d, :] base = wv_b[h] + d * kv_lora * 4
    mul.lo.u32 %r12, %r11, %r2;
    mul.wide.u32 %rd7, %r12, 4;
    add.u64 %rd8, %rd6, %rd7;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r13, 0; // r
VDOT_LOOP:
    setp.ge.u32 %p2, %r13, %r2;
    @%p2 bra VDOT_DONE;
    mul.wide.u32 %rd3, %r13, 4;
    add.u64 %rd4, %rd8, %rd3;
    ld.global.f32 %f2, [%rd4]; // wv_b[h, d, r]
    mov.u32 %r7, s_ctx;
    shl.b32 %r8, %r13, 2;
    add.u32 %r7, %r7, %r8;
    ld.shared.f32 %f3, [%r7]; // ctx[h, r]
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r13, %r13, 1;
    bra VDOT_LOOP;
VDOT_DONE:
    mad.lo.u32 %r6, %r3, %r1, %r11;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd0, %rd3;
    st.global.f32 [%rd4], %f1;
    add.u32 %r11, %r11, 128;
    bra VOUT_LOOP;
VOUT_DONE:
DONE:
    ret;
}

.visible .entry mla_attn_decode_f32(
    .param .u64 p_out,
    .param .u64 p_q_eff,
    .param .u64 p_cache,
    .param .u64 p_mask,
    .param .u32 p_n_head,
    .param .u32 p_qk_total,
    .param .u32 p_kv_lora,
    .param .u32 p_seq_len,
    .param .u32 p_max_ctx,
    .param .f32 p_scale
) {
    // MLA absorbed attention decode over the compressed KV cache.
    // Cache layout: [max_ctx, qk_total] where qk_total = kv_lora + qk_rope.
    //   Row t: [latent(0..kv_lora), k_rope(kv_lora..qk_total)] -- shared across all heads.
    // Q_eff layout: [n_head, qk_total] = [q_absorbed(0..kv_lora), q_rope(kv_lora..qk_total)].
    // Output layout: [n_head, kv_lora] -- attention weighted sum of latent rows.
    // 1 CTA of 128 threads per head. Online softmax, single pass.
    // p_mask: optional [seq_len] f32 keep/drop mask (0.0=keep, nonzero=drop).
    //   Pass 0 (null) for dense attention with no mask. Dropped positions bypass
    //   both the online-softmax update and accumulator, so extreme masked logits
    //   cannot participate and an all-dropped row returns zero.
    .shared .align 4 .f32 s_q[576];
    .shared .align 4 .f32 s_acc[512];
    .shared .align 4 .f32 s_red[4];
    .shared .align 4 .f32 s_m;
    .shared .align 4 .f32 s_l;
    .shared .align 4 .f32 s_alpha;
    .shared .align 4 .f32 s_w;
    .shared .align 4 .f32 s_drop;
    .reg .pred %p<6>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q_eff];
    ld.param.u64 %rd2, [p_cache];
    ld.param.u64 %rd12, [p_mask];
    ld.param.u32 %r0, [p_n_head];
    ld.param.u32 %r1, [p_qk_total];
    ld.param.u32 %r2, [p_kv_lora];
    ld.param.u32 %r3, [p_seq_len];
    ld.param.u32 %r4, [p_max_ctx];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r5, %ctaid.x;   // head
    mov.u32 %r6, %tid.x;     // 0..128
    and.b32 %r7, %r6, 31;    // lane
    shr.u32 %r8, %r6, 5;     // warp 0..3
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;

    // Load Q_eff[head, :] into shared s_q (qk_total <= 576), zero s_acc (kv_lora <= 512)
    mad.lo.u32 %r9, %r5, %r1, 0; // head * qk_total
    mov.u32 %r10, %r6;
INIT_Q:
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra INIT_Q_DONE;
    add.u32 %r11, %r9, %r10;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mov.u32 %r12, s_q;
    shl.b32 %r13, %r10, 2;
    add.u32 %r12, %r12, %r13;
    st.shared.f32 [%r12], %f1;
    add.u32 %r10, %r10, 128;
    bra INIT_Q;
INIT_Q_DONE:
    mov.u32 %r10, %r6;
INIT_ACC:
    setp.ge.u32 %p1, %r10, %r2;
    @%p1 bra INIT_ACC_DONE;
    mov.u32 %r12, s_acc;
    shl.b32 %r13, %r10, 2;
    add.u32 %r12, %r12, %r13;
    st.shared.f32 [%r12], 0f00000000;
    add.u32 %r10, %r10, 128;
    bra INIT_ACC;
INIT_ACC_DONE:
    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra SYNC_INIT;
    mov.u32 %r12, s_m; st.shared.f32 [%r12], 0fFF800000;
    mov.u32 %r12, s_l; st.shared.f32 [%r12], 0f00000000;
SYNC_INIT:
    bar.sync 0;

    mov.u32 %r14, 0; // pos
POS_LOOP:
    setp.ge.u32 %p1, %r14, %r3;
    @%p1 bra FINISH;
    // cache row ptr = cache + pos * qk_total * 4
    mul.lo.u32 %r15, %r14, %r1;
    mul.wide.u32 %rd5, %r15, 4;
    add.u64 %rd6, %rd2, %rd5;
    // dot = sum_d s_q[d] * cache[pos, d] over qk_total
    mov.f32 %f2, 0f00000000;
    mov.u32 %r10, %r6;
DOT_LOOP:
    setp.ge.u32 %p2, %r10, %r1;
    @%p2 bra DOT_RED;
    mul.wide.u32 %rd3, %r10, 4;
    add.u64 %rd4, %rd6, %rd3;
    ld.global.f32 %f3, [%rd4];
    mov.u32 %r12, s_q;
    shl.b32 %r13, %r10, 2;
    add.u32 %r12, %r12, %r13;
    ld.shared.f32 %f4, [%r12];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r10, %r10, 128;
    bra DOT_LOOP;
DOT_RED:
    shfl.sync.bfly.b32 %f5, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 8, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 4, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 2, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 1, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    setp.eq.u32 %p2, %r7, 0;
    @!%p2 bra SYNC_DOT;
    mov.u32 %r12, s_red;
    shl.b32 %r13, %r8, 2;
    add.u32 %r12, %r12, %r13;
    st.shared.f32 [%r12], %f2;
SYNC_DOT:
    bar.sync 0;
    setp.eq.u32 %p2, %r6, 0;
    @!%p2 bra SYNC_SOFT;
    mov.u32 %r12, s_red;
    ld.shared.f32 %f2, [%r12];
    ld.shared.f32 %f5, [%r12+4]; add.f32 %f2, %f2, %f5;
    ld.shared.f32 %f5, [%r12+8]; add.f32 %f2, %f2, %f5;
    ld.shared.f32 %f5, [%r12+12]; add.f32 %f2, %f2, %f5;
    mul.f32 %f2, %f2, %f0; // score = dot * scale
    // Thread 0 applies the keep/drop mask. A dropped position leaves m/l/acc
    // unchanged; a visible position performs the usual online-softmax update.
    mov.u32 %r12, s_m; ld.shared.f32 %f6, [%r12];
    mov.u32 %r13, s_l; ld.shared.f32 %f7, [%r13];
    mov.u32 %r12, s_drop; st.shared.f32 [%r12], 0f00000000;
    setp.eq.u64 %p5, %rd12, 0;
    @%p5 bra CSA_VISIBLE;
    mul.wide.u32 %rd13, %r14, 4;
    add.u64 %rd13, %rd12, %rd13;
    ld.global.f32 %f14, [%rd13];
    setp.ne.f32 %p3, %f14, 0f00000000;
    @%p3 bra CSA_DROP;
CSA_VISIBLE:
    max.f32 %f8, %f6, %f2; // new_m
    sub.f32 %f9, %f6, %f8;
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f9, %f9; // alpha = exp(old_m - new_m)
    sub.f32 %f10, %f2, %f8;
    mul.f32 %f10, %f10, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f10, %f10; // w = exp(score - new_m)
    fma.rn.f32 %f7, %f7, %f9, %f10; // new_l = old_l * alpha + w
    bra CSA_SOFT_STORE;
CSA_DROP:
    mov.u32 %r12, s_drop; st.shared.f32 [%r12], 0f3F800000;
    mov.f32 %f8, %f6; // preserve old_m
    mov.f32 %f9, 0f3F800000; // alpha = 1
    mov.f32 %f10, 0f00000000; // w = 0
CSA_SOFT_STORE:
    mov.u32 %r12, s_m; st.shared.f32 [%r12], %f8;
    mov.u32 %r13, s_l; st.shared.f32 [%r13], %f7;
    mov.u32 %r12, s_alpha; st.shared.f32 [%r12], %f9;
    mov.u32 %r12, s_w; st.shared.f32 [%r12], %f10;
SYNC_SOFT:
    bar.sync 0;
    mov.u32 %r12, s_drop; ld.shared.f32 %f14, [%r12];
    setp.ne.f32 %p3, %f14, 0f00000000;
    @%p3 bra ACC_DONE; // dropped positions bypass the accumulator entirely
    mov.u32 %r12, s_alpha; ld.shared.f32 %f9, [%r12];
    mov.u32 %r12, s_w; ld.shared.f32 %f10, [%r12];
    // acc[d] = acc[d] * alpha + w * cache[pos, d] for d in 0..kv_lora
    mov.u32 %r10, %r6;
ACC_LOOP:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra ACC_DONE;
    mul.wide.u32 %rd3, %r10, 4;
    add.u64 %rd4, %rd6, %rd3;
    ld.global.f32 %f3, [%rd4]; // cache[pos, d] (latent part)
    mov.u32 %r12, s_acc;
    shl.b32 %r13, %r10, 2;
    add.u32 %r12, %r12, %r13;
    ld.shared.f32 %f4, [%r12];
    mul.f32 %f4, %f4, %f9;
    fma.rn.f32 %f4, %f10, %f3, %f4;
    st.shared.f32 [%r12], %f4;
    add.u32 %r10, %r10, 128;
    bra ACC_LOOP;
ACC_DONE:
    bar.sync 0;
    add.u32 %r14, %r14, 1;
    bra POS_LOOP;

FINISH:
    mov.u32 %r12, s_l; ld.shared.f32 %f7, [%r12];
    rcp.approx.ftz.f32 %f11, %f7;
    setp.gt.f32 %p3, %f7, 0f00000000;
    selp.f32 %f11, %f11, 0f00000000, %p3; // no visible positions -> zero output
    mov.u32 %r10, %r6;
OUT_LOOP:
    setp.ge.u32 %p1, %r10, %r2;
    @%p1 bra DONE;
    mov.u32 %r12, s_acc;
    shl.b32 %r13, %r10, 2;
    add.u32 %r12, %r12, %r13;
    ld.shared.f32 %f4, [%r12];
    mul.f32 %f4, %f4, %f11;
    mad.lo.u32 %r11, %r5, %r2, %r10; // head * kv_lora + d
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd0, %rd3;
    st.global.f32 [%rd4], %f4;
    add.u32 %r10, %r10, 128;
    bra OUT_LOOP;
DONE:
    ret;
}
"#;

const PTX_GEMV_FLOAT: &str = r#"
// 1 warp (32 threads) per output row, 4 warps (128 threads) per CTA.
.visible .entry gemv_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r5, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, %r3;
LOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra RED;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd4, %rd5;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r6, %r6, 32;
    bra LOOP;
RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra DONE;
    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
DONE:
    ret;
}

.visible .entry gemv_f16(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<5>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r5, %r1;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd4, %rd0, %rd3;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, %r3;
LOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra RED;
    mul.wide.u32 %rd5, %r6, 2;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r6, %r6, 32;
    bra LOOP;
RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra DONE;
    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
DONE:
    ret;
}

.visible .entry gemv_bf16(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %r<9>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r5, %r1;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd4, %rd0, %rd3;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, %r3;
LOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra RED;
    mul.wide.u32 %rd5, %r6, 2;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.u16 %r7, [%rd6];
    shl.b32 %r7, %r7, 16;
    mov.b32 %f1, %r7;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r6, %r6, 32;
    bra LOOP;
RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra DONE;
    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
DONE:
    ret;
}
"#;

const PTX_GEMV_QUANTS: &str = r#"
// All quantized GEMVs: 1 warp per output row, 4 warps (128 threads) per CTA.
// Alignment-safe byte/half loads guarantee zero misaligned-address faults on packed GGML blocks.

.visible .entry gemv_iq4_nl(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_lut,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<11>;
    .reg .f32 %f<8>;
    .reg .b16 %h0;
    .reg .s32 %s0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd10, [p_lut];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;  // lane
    shr.u32 %r4, %r2, 5;   // warp
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 5;   // nb = cols / 32
    mul.lo.u32 %r7, %r6, 18; // row_bytes
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd4, %rd0, %rd3; // row ptr
    and.b32 %r8, %r3, 15;     // byte idx 0..16
    shr.u32 %r9, %r3, 4;      // 0 = low nibble (0..16), 1 = high nibble (16..32)
    shl.b32 %r10, %r9, 2;     // shift 0 or 4
    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd5, %r11, 18;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.u8 %r12, [%rd6];
    ld.global.u8 %r13, [%rd6+1];
    shl.b32 %r13, %r13, 8;
    or.b32 %r12, %r12, %r13;
    cvt.u16.u32 %h0, %r12;
    cvt.f32.f16 %f1, %h0;
    add.u32 %r14, %r8, 2;
    mul.wide.u32 %rd7, %r14, 1;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r15, [%rd7];
    shr.u32 %r15, %r15, %r10;
    and.b32 %r15, %r15, 15;
    mul.wide.u32 %rd7, %r15, 1;
    add.u64 %rd7, %rd10, %rd7;
    ld.global.s8 %s0, [%rd7];
    cvt.rn.f32.s32 %f2, %s0;
    shl.b32 %r14, %r11, 5;
    add.u32 %r14, %r14, %r3;
    mul.wide.u32 %rd8, %r14, 4;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f2, %f2, %f1;
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r11, %r11, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra DONE;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}

.visible .entry gemv_q4_0(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;  // lane
    shr.u32 %r4, %r2, 5;   // warp
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 5;   // nb = cols / 32
    mul.lo.u32 %r7, %r6, 18; // row_bytes
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd4, %rd0, %rd3; // row ptr
    and.b32 %r8, %r3, 15;     // byte idx 0..16
    shr.u32 %r9, %r3, 4;      // 0 = low nibble (0..16), 1 = high nibble (16..32)
    shl.b32 %r10, %r9, 2;     // shift 0 or 4
    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd5, %r11, 18;
    add.u64 %rd6, %rd4, %rd5;
    // Load f16 scale alignment-safe
    ld.global.u8 %r12, [%rd6];
    ld.global.u8 %r13, [%rd6+1];
    shl.b32 %r13, %r13, 8;
    or.b32 %r12, %r12, %r13;
    cvt.u16.u32 %h0, %r12;
    cvt.f32.f16 %f1, %h0;
    add.u32 %r14, %r8, 2;
    mul.wide.u32 %rd7, %r14, 1;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r15, [%rd7];
    shr.u32 %r15, %r15, %r10;
    and.b32 %r15, %r15, 15;
    sub.s32 %r15, %r15, 8;
    cvt.rn.f32.s32 %f2, %r15;
    shl.b32 %r14, %r11, 5;
    add.u32 %r14, %r14, %r3;
    mul.wide.u32 %rd8, %r14, 4;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f2, %f2, %f1;
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r11, %r11, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra DONE;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}

.visible .entry gemv_q8_0(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<5>;
    .reg .u32 %r<14>;
    .reg .s32 %rs0;
    .reg .u64 %rd<10>;
    .reg .f32 %f<6>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 5;
    mul.lo.u32 %r7, %r6, 34;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd4, %rd0, %rd3;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r8, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r8, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd5, %r8, 34;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.u8 %r9, [%rd6];
    ld.global.u8 %r10, [%rd6+1];
    shl.b32 %r10, %r10, 8;
    or.b32 %r9, %r9, %r10;
    cvt.u16.u32 %h0, %r9;
    cvt.f32.f16 %f1, %h0;
    add.u32 %r11, %r3, 2;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.s8 %rs0, [%rd7];
    cvt.rn.f32.s32 %f2, %rs0;
    shl.b32 %r12, %r8, 5;
    add.u32 %r12, %r12, %r3;
    mul.wide.u32 %rd8, %r12, 4;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f2, %f2, %f1;
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r8, %r8, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra DONE;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}

.visible .entry gemv_q4_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 256 elems / 144 bytes per block.
    // lane 0..32 -> chunk = lane>>3 (0..4), sub = lane&7 (0..8) -> 4 bytes qs = 8 elems (4 lo + 4 hi).
    .reg .pred %p<5>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<20>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;  // lane
    shr.u32 %r4, %r2, 5;   // warp
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;     // nb = cols / 256
    mul.lo.u32 %r7, %r6, 144;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd4, %rd0, %rd3;
    shr.u32 %r8, %r3, 3;     // chunk 0..4
    and.b32 %r9, %r3, 7;     // sub 0..8
    shl.b32 %r10, %r8, 1;    // is0 = chunk * 2
    shl.b32 %r11, %r8, 5;    // chunk * 32
    shl.b32 %r12, %r9, 2;    // sub * 4
    add.u32 %r13, %r11, %r12; // qs offset inside blk[16..144]
    shl.b32 %r14, %r8, 6;    // chunk * 64
    add.u32 %r14, %r14, %r12; // x offset lo inside block
    mov.f32 %f0, 0f00000000;
    mov.u32 %r15, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r15, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd5, %r15, 144;
    add.u64 %rd6, %rd4, %rd5;
    // d, dmin (f16 at offsets 0, 2)
    ld.global.b16 %h0, [%rd6];
    ld.global.b16 %h1, [%rd6+2];
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;
    // decode (sc0, m0) and (sc1, m1) from scales at blk+4
    setp.lt.u32 %p2, %r10, 4;
    @%p2 bra SC_LO;
    // is >= 4: sc[j] = (scales[j+4]&15) | ((scales[j-4]>>6)<<4); m[j] = (scales[j+4]>>4) | ((scales[j]>>6)<<4)
    add.u32 %r16, %r10, 8;   // 4 + j + 4
    cvt.u64.u32 %rd7, %r16; add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r17, [%rd7];     // s[j+4]
    ld.global.u8 %r18, [%rd7+1];   // s[j+5]
    cvt.u64.u32 %rd7, %r10; add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r19, [%rd7];     // s[j-4]
    ld.global.u8 %r20, [%rd7+1];   // s[j-3]
    ld.global.u8 %r21, [%rd7+4];   // s[j]
    ld.global.u8 %r22, [%rd7+5];   // s[j+1]
    and.b32 %r23, %r17, 15; shr.u32 %r24, %r19, 6; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; // sc0
    shr.u32 %r25, %r17, 4;  shr.u32 %r24, %r21, 6; shl.b32 %r24, %r24, 4; or.b32 %r25, %r25, %r24; // m0
    and.b32 %r26, %r18, 15; shr.u32 %r24, %r20, 6; shl.b32 %r24, %r24, 4; or.b32 %r26, %r26, %r24; // sc1
    shr.u32 %r27, %r18, 4;  shr.u32 %r24, %r22, 6; shl.b32 %r24, %r24, 4; or.b32 %r27, %r27, %r24; // m1
    bra SC_DONE;
SC_LO:
    add.u32 %r16, %r10, 4;
    cvt.u64.u32 %rd7, %r16; add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r23, [%rd7];     and.b32 %r23, %r23, 63;
    ld.global.u8 %r26, [%rd7+1];   and.b32 %r26, %r26, 63;
    ld.global.u8 %r25, [%rd7+4];   and.b32 %r25, %r25, 63;
    ld.global.u8 %r27, [%rd7+5];   and.b32 %r27, %r27, 63;
SC_DONE:
    cvt.rn.f32.u32 %f3, %r23; mul.f32 %f3, %f3, %f1; // d1
    cvt.rn.f32.u32 %f4, %r25; mul.f32 %f4, %f4, %f2; // dm1
    cvt.rn.f32.u32 %f5, %r26; mul.f32 %f5, %f5, %f1; // d2
    cvt.rn.f32.u32 %f6, %r27; mul.f32 %f6, %f6, %f2; // dm2
    // Load 4 qs bytes (4-byte aligned because blk is 16-byte? Note row_bytes=144*nb -> 16-byte aligned! offset 16+r13 is 4-byte aligned!)
    add.u32 %r16, %r13, 16;
    cvt.u64.u32 %rd7, %r16; add.u64 %rd7, %rd6, %rd7;
    ld.global.u32 %r28, [%rd7];
    // Load x_lo[0..4] and x_hi[0..4]
    shl.b32 %r17, %r15, 8;
    add.u32 %r17, %r17, %r14;
    mul.wide.u32 %rd8, %r17, 4;
    add.u64 %rd9, %rd1, %rd8;
    ld.global.v4.f32 {%f7,%f8,%f9,%f10}, [%rd9];
    ld.global.v4.f32 {%f11,%f12,%f13,%f14}, [%rd9+128];
    // Unpack 4 low nibbles & 4 high nibbles
    and.b32 %r18, %r28, 15; cvt.rn.f32.u32 %f15, %r18; mul.f32 %f16, %f15, %f7;
    shr.u32 %r18, %r28, 8; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f8, %f16;
    shr.u32 %r18, %r28, 16; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f9, %f16;
    shr.u32 %r18, %r28, 24; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f10, %f16;
    add.f32 %f17, %f7, %f8; add.f32 %f17, %f17, %f9; add.f32 %f17, %f17, %f10;
    fma.rn.f32 %f0, %f3, %f16, %f0;
    neg.f32 %f17, %f17;
    fma.rn.f32 %f0, %f4, %f17, %f0;

    shr.u32 %r18, %r28, 4; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f15, %r18; mul.f32 %f16, %f15, %f11;
    shr.u32 %r18, %r28, 12; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f12, %f16;
    shr.u32 %r18, %r28, 20; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f13, %f16;
    shr.u32 %r18, %r28, 28; and.b32 %r18, %r18, 15; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f14, %f16;
    add.f32 %f17, %f11, %f12; add.f32 %f17, %f17, %f13; add.f32 %f17, %f17, %f14;
    fma.rn.f32 %f0, %f5, %f16, %f0;
    neg.f32 %f17, %f17;
    fma.rn.f32 %f0, %f6, %f17, %f0;

    add.u32 %r15, %r15, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f18, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd10, %r5, 4;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f0;
DONE:
    ret;
}

.visible .entry gemv_q5_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 256 elems / 176 bytes per block: d(2), dmin(2), scales(12), qh(32), qs(128).
    .reg .pred %p<5>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<20>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 176;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd4, %rd0, %rd3;
    shr.u32 %r8, %r3, 3;     // chunk 0..4
    and.b32 %r9, %r3, 7;     // sub 0..8
    shl.b32 %r10, %r8, 1;    // is0 = chunk * 2
    shl.b32 %r11, %r8, 5;
    shl.b32 %r12, %r9, 2;
    add.u32 %r13, %r11, %r12; // qs offset inside blk[48..176]
    shl.b32 %r14, %r8, 6;
    add.u32 %r14, %r14, %r12; // x offset lo
    mov.u32 %r30, 1;
    shl.b32 %r30, %r30, %r10; // u1 = 1 << (2*chunk)
    shl.b32 %r31, %r30, 1;    // u2 = u1 << 1
    mov.f32 %f0, 0f00000000;
    mov.u32 %r15, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r15, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd5, %r15, 176;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.b16 %h0, [%rd6];
    ld.global.b16 %h1, [%rd6+2];
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;
    setp.lt.u32 %p2, %r10, 4;
    @%p2 bra SC_LO;
    add.u32 %r16, %r10, 8;
    cvt.u64.u32 %rd7, %r16; add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r17, [%rd7];
    ld.global.u8 %r18, [%rd7+1];
    cvt.u64.u32 %rd7, %r10; add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r19, [%rd7];
    ld.global.u8 %r20, [%rd7+1];
    ld.global.u8 %r21, [%rd7+4];
    ld.global.u8 %r22, [%rd7+5];
    and.b32 %r23, %r17, 15; shr.u32 %r24, %r19, 6; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24;
    shr.u32 %r25, %r17, 4;  shr.u32 %r24, %r21, 6; shl.b32 %r24, %r24, 4; or.b32 %r25, %r25, %r24;
    and.b32 %r26, %r18, 15; shr.u32 %r24, %r20, 6; shl.b32 %r24, %r24, 4; or.b32 %r26, %r26, %r24;
    shr.u32 %r27, %r18, 4;  shr.u32 %r24, %r22, 6; shl.b32 %r24, %r24, 4; or.b32 %r27, %r27, %r24;
    bra SC_DONE;
SC_LO:
    add.u32 %r16, %r10, 4;
    cvt.u64.u32 %rd7, %r16; add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r23, [%rd7];     and.b32 %r23, %r23, 63;
    ld.global.u8 %r26, [%rd7+1];   and.b32 %r26, %r26, 63;
    ld.global.u8 %r25, [%rd7+4];   and.b32 %r25, %r25, 63;
    ld.global.u8 %r27, [%rd7+5];   and.b32 %r27, %r27, 63;
SC_DONE:
    cvt.rn.f32.u32 %f3, %r23; mul.f32 %f3, %f3, %f1;
    cvt.rn.f32.u32 %f4, %r25; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r26; mul.f32 %f5, %f5, %f1;
    cvt.rn.f32.u32 %f6, %r27; mul.f32 %f6, %f6, %f2;
    add.u32 %r16, %r13, 48;
    cvt.u64.u32 %rd7, %r16; add.u64 %rd7, %rd6, %rd7;
    ld.global.u32 %r28, [%rd7]; // 4 qs bytes
    add.u32 %r16, %r12, 16;
    cvt.u64.u32 %rd7, %r16; add.u64 %rd7, %rd6, %rd7;
    ld.global.u32 %r29, [%rd7]; // 4 qh bytes
    shl.b32 %r17, %r15, 8;
    add.u32 %r17, %r17, %r14;
    mul.wide.u32 %rd8, %r17, 4;
    add.u64 %rd9, %rd1, %rd8;
    ld.global.v4.f32 {%f7,%f8,%f9,%f10}, [%rd9];
    ld.global.v4.f32 {%f11,%f12,%f13,%f14}, [%rd9+128];
    // 4 lo elements
    and.b32 %r18, %r28, 15; and.b32 %r32, %r29, %r30; setp.ne.u32 %p4, %r32, 0; selp.u32 %r33, 16, 0, %p4; add.u32 %r18, %r18, %r33; cvt.rn.f32.u32 %f15, %r18; mul.f32 %f16, %f15, %f7;
    shr.u32 %r18, %r28, 8; and.b32 %r18, %r18, 15; shr.u32 %r32, %r29, 8; and.b32 %r32, %r32, %r30; setp.ne.u32 %p4, %r32, 0; selp.u32 %r33, 16, 0, %p4; add.u32 %r18, %r18, %r33; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f8, %f16;
    shr.u32 %r18, %r28, 16; and.b32 %r18, %r18, 15; shr.u32 %r32, %r29, 16; and.b32 %r32, %r32, %r30; setp.ne.u32 %p4, %r32, 0; selp.u32 %r33, 16, 0, %p4; add.u32 %r18, %r18, %r33; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f9, %f16;
    shr.u32 %r18, %r28, 24; and.b32 %r18, %r18, 15; shr.u32 %r32, %r29, 24; and.b32 %r32, %r32, %r30; setp.ne.u32 %p4, %r32, 0; selp.u32 %r33, 16, 0, %p4; add.u32 %r18, %r18, %r33; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f10, %f16;
    add.f32 %f17, %f7, %f8; add.f32 %f17, %f17, %f9; add.f32 %f17, %f17, %f10;
    fma.rn.f32 %f0, %f3, %f16, %f0;
    neg.f32 %f17, %f17;
    fma.rn.f32 %f0, %f4, %f17, %f0;
    // 4 hi elements
    shr.u32 %r18, %r28, 4; and.b32 %r18, %r18, 15; and.b32 %r32, %r29, %r31; setp.ne.u32 %p4, %r32, 0; selp.u32 %r33, 16, 0, %p4; add.u32 %r18, %r18, %r33; cvt.rn.f32.u32 %f15, %r18; mul.f32 %f16, %f15, %f11;
    shr.u32 %r18, %r28, 12; and.b32 %r18, %r18, 15; shr.u32 %r32, %r29, 8; and.b32 %r32, %r32, %r31; setp.ne.u32 %p4, %r32, 0; selp.u32 %r33, 16, 0, %p4; add.u32 %r18, %r18, %r33; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f12, %f16;
    shr.u32 %r18, %r28, 20; and.b32 %r18, %r18, 15; shr.u32 %r32, %r29, 16; and.b32 %r32, %r32, %r31; setp.ne.u32 %p4, %r32, 0; selp.u32 %r33, 16, 0, %p4; add.u32 %r18, %r18, %r33; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f13, %f16;
    shr.u32 %r18, %r28, 28; and.b32 %r18, %r18, 15; shr.u32 %r32, %r29, 24; and.b32 %r32, %r32, %r31; setp.ne.u32 %p4, %r32, 0; selp.u32 %r33, 16, 0, %p4; add.u32 %r18, %r18, %r33; cvt.rn.f32.u32 %f15, %r18; fma.rn.f32 %f16, %f15, %f14, %f16;
    add.f32 %f17, %f11, %f12; add.f32 %f17, %f17, %f13; add.f32 %f17, %f17, %f14;
    fma.rn.f32 %f0, %f5, %f16, %f0;
    neg.f32 %f17, %f17;
    fma.rn.f32 %f0, %f6, %f17, %f0;
    add.u32 %r15, %r15, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f18, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f18;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd10, %r5, 4;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f0;
DONE:
    ret;
}

.visible .entry gemv_q6_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 256 elems / 210 bytes: ql(128), qh(64), scales(16 i8), d(2 f16).
    .reg .pred %p<5>;
    .reg .u32 %r<22>;
    .reg .s32 %rs<8>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<16>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;  // l = lane 0..32
    shr.u32 %r4, %r2, 5;   // warp
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 210;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd4, %rd0, %rd3;
    shr.u32 %r8, %r3, 4;   // is = l / 16
    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r9, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd5, %r9, 210;
    add.u64 %rd6, %rd4, %rd5;
    // d at +208 (alignment-safe byte load)
    ld.global.u8 %r10, [%rd6+208];
    ld.global.u8 %r11, [%rd6+209];
    shl.b32 %r11, %r11, 8;
    or.b32 %r10, %r10, %r11;
    cvt.u16.u32 %h0, %r10;
    cvt.f32.f16 %f1, %h0;
    mov.u32 %r12, 0; // half 0..2
HALF_LOOP:
    setp.ge.u32 %p2, %r12, 2;
    @%p2 bra BLK_NEXT;
    shl.b32 %r13, %r12, 6; add.u32 %r13, %r13, %r3;
    cvt.u64.u32 %rd7, %r13; add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r14, [%rd7];     // ql[l]
    ld.global.u8 %r15, [%rd7+32];  // ql[l+32]
    shl.b32 %r13, %r12, 5; add.u32 %r13, %r13, %r3; add.u32 %r13, %r13, 128;
    cvt.u64.u32 %rd7, %r13; add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r16, [%rd7];     // qh[l]
    shl.b32 %r13, %r12, 3; add.u32 %r13, %r13, %r8; add.u32 %r13, %r13, 192;
    cvt.u64.u32 %rd7, %r13; add.u64 %rd7, %rd6, %rd7;
    ld.global.s8 %rs0, [%rd7];
    ld.global.s8 %rs1, [%rd7+2];
    ld.global.s8 %rs2, [%rd7+4];
    ld.global.s8 %rs3, [%rd7+6];
    // q1..q4
    and.b32 %r17, %r14, 15; and.b32 %r18, %r16, 3; shl.b32 %r18, %r18, 4; or.b32 %r17, %r17, %r18; sub.s32 %rs4, %r17, 32;
    and.b32 %r17, %r15, 15; shr.u32 %r18, %r16, 2; and.b32 %r18, %r18, 3; shl.b32 %r18, %r18, 4; or.b32 %r17, %r17, %r18; sub.s32 %rs5, %r17, 32;
    shr.u32 %r17, %r14, 4;  shr.u32 %r18, %r16, 4; and.b32 %r18, %r18, 3; shl.b32 %r18, %r18, 4; or.b32 %r17, %r17, %r18; sub.s32 %rs6, %r17, 32;
    shr.u32 %r17, %r15, 4;  shr.u32 %r18, %r16, 6; and.b32 %r18, %r18, 3; shl.b32 %r18, %r18, 4; or.b32 %r17, %r17, %r18; sub.s32 %rs7, %r17, 32;
    // x ptr at blk*256 + half*128 + l
    shl.b32 %r19, %r9, 8;
    shl.b32 %r20, %r12, 7;
    add.u32 %r19, %r19, %r20;
    add.u32 %r19, %r19, %r3;
    mul.wide.u32 %rd8, %r19, 4;
    add.u64 %rd9, %rd1, %rd8;
    ld.global.f32 %f2, [%rd9];
    ld.global.f32 %f3, [%rd9+128];
    ld.global.f32 %f4, [%rd9+256];
    ld.global.f32 %f5, [%rd9+384];
    cvt.rn.f32.s32 %f6, %rs0; cvt.rn.f32.s32 %f7, %rs4; mul.f32 %f6, %f6, %f7; mul.f32 %f8, %f6, %f2;
    cvt.rn.f32.s32 %f6, %rs1; cvt.rn.f32.s32 %f7, %rs5; mul.f32 %f6, %f6, %f7; fma.rn.f32 %f8, %f6, %f3, %f8;
    cvt.rn.f32.s32 %f6, %rs2; cvt.rn.f32.s32 %f7, %rs6; mul.f32 %f6, %f6, %f7; fma.rn.f32 %f8, %f6, %f4, %f8;
    cvt.rn.f32.s32 %f6, %rs3; cvt.rn.f32.s32 %f7, %rs7; mul.f32 %f6, %f6, %f7; fma.rn.f32 %f8, %f6, %f5, %f8;
    fma.rn.f32 %f0, %f1, %f8, %f0;
    add.u32 %r12, %r12, 1;
    bra HALF_LOOP;
BLK_NEXT:
    add.u32 %r9, %r9, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f9, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd10, %r5, 4;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f0;
DONE:
    ret;
}

.visible .entry gemv_q2_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 256 elems / 84 bytes: scales(16), qs(64), d(2 f16), dmin(2 f16).
    // half = lane >> 4 (0..2), pos = lane & 15 (0..16), loop 4 shifts (0,2,4,6) -> 8 elems/lane.
    .reg .pred %p<5>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<16>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 84;
    mul.wide.u32 %rd3, %r5, %r7;
    add.u64 %rd4, %rd0, %rd3;
    shr.u32 %r8, %r3, 4;   // half 0..2
    and.b32 %r9, %r3, 15;  // pos 0..16
    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r10, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd5, %r10, 84;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.b16 %h0, [%rd6+80];
    ld.global.b16 %h1, [%rd6+82];
    cvt.f32.f16 %f1, %h0; // d
    cvt.f32.f16 %f2, %h1; // dmin
    shl.b32 %r11, %r8, 5; add.u32 %r11, %r11, %r9; add.u32 %r11, %r11, 16;
    cvt.u64.u32 %rd7, %r11; add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r12, [%rd7];    // q0
    ld.global.u8 %r13, [%rd7+16]; // q1
    mov.u32 %r14, 0; // j = 0..4
J_LOOP:
    setp.ge.u32 %p2, %r14, 4;
    @%p2 bra BLK_NEXT;
    shl.b32 %r15, %r14, 1; // shift = j * 2
    shl.b32 %r16, %r8, 3; add.u32 %r16, %r16, %r15;
    cvt.u64.u32 %rd7, %r16; add.u64 %rd7, %rd6, %rd7;
    ld.global.u8 %r17, [%rd7];   // sc0
    ld.global.u8 %r18, [%rd7+1]; // sc1
    and.b32 %r19, %r17, 15; cvt.rn.f32.u32 %f3, %r19; mul.f32 %f3, %f3, %f1;
    shr.u32 %r19, %r17, 4;  cvt.rn.f32.u32 %f4, %r19; mul.f32 %f4, %f4, %f2;
    and.b32 %r20, %r18, 15; cvt.rn.f32.u32 %f5, %r20; mul.f32 %f5, %f5, %f1;
    shr.u32 %r20, %r18, 4;  cvt.rn.f32.u32 %f6, %r20; mul.f32 %f6, %f6, %f2;
    shr.u32 %r21, %r12, %r15; and.b32 %r21, %r21, 3; cvt.rn.f32.u32 %f7, %r21;
    fma.rn.f32 %f7, %f7, %f3, 0f00000000; sub.f32 %f7, %f7, %f4;
    shr.u32 %r22, %r13, %r15; and.b32 %r22, %r22, 3; cvt.rn.f32.u32 %f8, %r22;
    fma.rn.f32 %f8, %f8, %f5, 0f00000000; sub.f32 %f8, %f8, %f6;
    shl.b32 %r23, %r10, 8;
    shl.b32 %r19, %r8, 7; add.u32 %r23, %r23, %r19;
    shl.b32 %r19, %r14, 5; add.u32 %r23, %r23, %r19;
    add.u32 %r23, %r23, %r9;
    mul.wide.u32 %rd8, %r23, 4;
    add.u64 %rd9, %rd1, %rd8;
    ld.global.f32 %f9, [%rd9];
    ld.global.f32 %f10, [%rd9+64];
    fma.rn.f32 %f0, %f7, %f9, %f0;
    fma.rn.f32 %f0, %f8, %f10, %f0;
    add.u32 %r14, %r14, 1;
    bra J_LOOP;
BLK_NEXT:
    add.u32 %r10, %r10, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f11, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f11;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd10, %r5, 4;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f0;
DONE:
    ret;
}

.visible .entry gemv_iq2_xxs(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u64 p_ksigns,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 256 elems / 66 bytes: d(2 f16), qs(64 = 8 sub-blocks of 8 bytes: 4 grid indices + u32 aux1).
    // lane 0..32 -> ib = lane>>2 (0..8), k = lane&3 (0..4) -> 1 E8 8-element lattice sub-vector per lane!
    .reg .pred %p<5>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd3, [p_grid];
    ld.param.u64 %rd4, [p_ksigns];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 66;
    mul.wide.u32 %rd5, %r5, %r7;
    add.u64 %rd6, %rd0, %rd5;
    shr.u32 %r8, %r3, 2;   // ib 0..8
    and.b32 %r9, %r3, 3;   // k 0..4
    mul.lo.u32 %r10, %r9, 7; // 7*k
    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd7, %r11, 66;
    add.u64 %rd8, %rd6, %rd7;
    // alignment-safe f16 d
    ld.global.u8 %r12, [%rd8];
    ld.global.u8 %r13, [%rd8+1];
    shl.b32 %r13, %r13, 8;
    or.b32 %r12, %r12, %r13;
    cvt.u16.u32 %h0, %r12;
    cvt.f32.f16 %f1, %h0;
    // o = blk + 2 + ib*8
    shl.b32 %r14, %r8, 3;
    add.u32 %r14, %r14, 2;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    // grid index byte at o + k
    cvt.u64.u32 %rd10, %r9;
    add.u64 %rd10, %rd9, %rd10;
    ld.global.u8 %r15, [%rd10];
    // alignment-safe aux1 u32 LE at o + 4
    ld.global.u8 %r16, [%rd9+4];
    ld.global.u8 %r17, [%rd9+5]; shl.b32 %r17, %r17, 8;  or.b32 %r16, %r16, %r17;
    ld.global.u8 %r17, [%rd9+6]; shl.b32 %r17, %r17, 16; or.b32 %r16, %r16, %r17;
    ld.global.u8 %r17, [%rd9+7]; shl.b32 %r17, %r17, 24; or.b32 %r16, %r16, %r17;
    // db = d * (0.5 + (aux1 >> 28)) * 0.25
    shr.u32 %r18, %r16, 28;
    cvt.rn.f32.u32 %f2, %r18;
    add.f32 %f2, %f2, 0f3F000000;
    mul.f32 %f2, %f2, 0f3E800000;
    mul.f32 %f2, %f2, %f1;
    // signs = ksigns[(aux1 >> (7*k)) & 127]
    shr.u32 %r19, %r16, %r10;
    and.b32 %r19, %r19, 127;
    cvt.u64.u32 %rd11, %r19;
    add.u64 %rd11, %rd4, %rd11;
    ld.global.u8 %r20, [%rd11];
    // grid_word = grid[g_idx] (u64)
    mul.wide.u32 %rd12, %r15, 8;
    add.u64 %rd12, %rd3, %rd12;
    ld.global.u64 %rd13, [%rd12];
    // x ptr: blk*256 + ib*32 + k*8
    shl.b32 %r21, %r11, 8;
    shl.b32 %r22, %r8, 5; add.u32 %r21, %r21, %r22;
    shl.b32 %r22, %r9, 3; add.u32 %r21, %r21, %r22;
    mul.wide.u32 %rd14, %r21, 4;
    add.u64 %rd15, %rd1, %rd14;
    ld.global.v4.f32 {%f3,%f4,%f5,%f6}, [%rd15];
    ld.global.v4.f32 {%f7,%f8,%f9,%f10}, [%rd15+16];
    .reg .u32 %rg_lo, %rg_hi;
    mov.b64 {%rg_lo, %rg_hi}, %rd13;
    mov.f32 %f11, 0f00000000;
    // j=0..3
    and.b32 %r24, %rg_lo, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 1; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f3, %f11;
    shr.u32 %r24, %rg_lo, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 2; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f4, %f11;
    shr.u32 %r24, %rg_lo, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 4; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f5, %f11;
    shr.u32 %r24, %rg_lo, 24; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 8; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f6, %f11;
    // j=4..7
    and.b32 %r24, %rg_hi, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 16; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f7, %f11;
    shr.u32 %r24, %rg_hi, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 32; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f8, %f11;
    shr.u32 %r24, %rg_hi, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 64; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f9, %f11;
    shr.u32 %r24, %rg_hi, 24; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 128; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f10, %f11;
    fma.rn.f32 %f0, %f2, %f11, %f0;
    add.u32 %r11, %r11, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f14, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd14, %r5, 4;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
DONE:
    ret;
}
"#;

const PTX_GEMV_IQ_EXT: &str = r#"
.visible .entry vec_scale_softcap_f32(
    .param .u64 p_dst,
    .param .f32 p_scale,
    .param .f32 p_cap,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<3>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.f32 %f0, [p_scale];
    ld.param.f32 %f1, [p_cap];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd1, %r1, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f2, [%rd2];
    mul.f32 %f2, %f2, %f0;
    setp.gt.f32 %p1, %f1, 0f00000000;
    @!%p1 bra STORE;
    div.approx.f32 %f3, %f2, %f1;
    tanh.approx.f32 %f4, %f3;
    mul.f32 %f2, %f4, %f1;
STORE:
    st.global.f32 [%rd2], %f2;
DONE:
    ret;
}

.visible .entry gemv_iq2_xs(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u64 p_ksigns,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 256 elems / 74 bytes: d(2 f16), qs(64 = 32 x u16), scales(8 x u8).
    .reg .pred %p<5>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd3, [p_grid];
    ld.param.u64 %rd4, [p_ksigns];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 74;
    mul.wide.u32 %rd5, %r5, %r7;
    add.u64 %rd6, %rd0, %rd5;
    shr.u32 %r8, %r3, 2;   // ib 0..8
    and.b32 %r9, %r3, 3;   // l 0..4
    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd7, %r11, 74;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.u8 %r12, [%rd8];
    ld.global.u8 %r13, [%rd8+1];
    shl.b32 %r13, %r13, 8;
    or.b32 %r12, %r12, %r13;
    cvt.u16.u32 %h0, %r12;
    cvt.f32.f16 %f1, %h0;
    // scale byte at 66 + ib
    add.u32 %r14, %r8, 66;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r15, [%rd9];
    and.b32 %r16, %r15, 15;
    shr.u32 %r17, %r15, 4;
    setp.ge.u32 %p2, %r9, 2;
    selp.u32 %r18, %r17, %r16, %p2;
    cvt.rn.f32.u32 %f2, %r18;
    add.f32 %f2, %f2, 0f3F000000;
    mul.f32 %f2, %f2, 0f3E800000;
    mul.f32 %f2, %f2, %f1;
    // q u16 at 2 + r3*2
    shl.b32 %r14, %r3, 1;
    add.u32 %r14, %r14, 2;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r15, [%rd9];
    ld.global.u8 %r16, [%rd9+1];
    shl.b32 %r16, %r16, 8;
    or.b32 %r15, %r15, %r16;
    and.b32 %r17, %r15, 511; // grid idx
    shr.u32 %r18, %r15, 9;   // ksigns idx
    cvt.u64.u32 %rd11, %r18;
    add.u64 %rd11, %rd4, %rd11;
    ld.global.u8 %r20, [%rd11];
    mul.wide.u32 %rd12, %r17, 8;
    add.u64 %rd12, %rd3, %rd12;
    ld.global.u64 %rd13, [%rd12];
    // x ptr: blk*256 + r3*8
    shl.b32 %r21, %r11, 8;
    shl.b32 %r22, %r3, 3;
    add.u32 %r21, %r21, %r22;
    mul.wide.u32 %rd14, %r21, 4;
    add.u64 %rd15, %rd1, %rd14;
    ld.global.v4.f32 {%f3,%f4,%f5,%f6}, [%rd15];
    ld.global.v4.f32 {%f7,%f8,%f9,%f10}, [%rd15+16];
    .reg .u32 %rg_lo, %rg_hi;
    mov.b64 {%rg_lo, %rg_hi}, %rd13;
    mov.f32 %f11, 0f00000000;
    and.b32 %r24, %rg_lo, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 1; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f3, %f11;
    shr.u32 %r24, %rg_lo, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 2; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f4, %f11;
    shr.u32 %r24, %rg_lo, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 4; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f5, %f11;
    shr.u32 %r24, %rg_lo, 24; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 8; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f6, %f11;
    and.b32 %r24, %rg_hi, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 16; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f7, %f11;
    shr.u32 %r24, %rg_hi, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 32; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f8, %f11;
    shr.u32 %r24, %rg_hi, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 64; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f9, %f11;
    shr.u32 %r24, %rg_hi, 24; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 128; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f10, %f11;
    fma.rn.f32 %f0, %f2, %f11, %f0;
    add.u32 %r11, %r11, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f14, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd14, %r5, 4;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
DONE:
    ret;
}

.visible .entry gemv_iq2_s(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 256 elems / 82 bytes: d(2 f16), qs(32), signs(32), qh(8), scales(8).
    .reg .pred %p<5>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd3, [p_grid];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 82;
    mul.wide.u32 %rd5, %r5, %r7;
    add.u64 %rd6, %rd0, %rd5;
    shr.u32 %r8, %r3, 2;   // ib 0..8
    and.b32 %r9, %r3, 3;   // l 0..4
    shl.b32 %r10, %r9, 1;
    sub.u32 %r10, 8, %r10; // 8 - 2*l
    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd7, %r11, 82;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.u8 %r12, [%rd8];
    ld.global.u8 %r13, [%rd8+1];
    shl.b32 %r13, %r13, 8;
    or.b32 %r12, %r12, %r13;
    cvt.u16.u32 %h0, %r12;
    cvt.f32.f16 %f1, %h0;
    // scale at 74 + ib
    add.u32 %r14, %r8, 74;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r15, [%rd9];
    and.b32 %r16, %r15, 15;
    shr.u32 %r17, %r15, 4;
    setp.ge.u32 %p2, %r9, 2;
    selp.u32 %r18, %r17, %r16, %p2;
    cvt.rn.f32.u32 %f2, %r18;
    add.f32 %f2, %f2, 0f3F000000;
    mul.f32 %f2, %f2, 0f3E800000;
    mul.f32 %f2, %f2, %f1;
    // q_lo at 2 + r3, signs at 34 + r3, qh at 66 + ib
    add.u32 %r14, %r3, 2;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r15, [%rd9];
    ld.global.u8 %r20, [%rd9+32];
    add.u32 %r14, %r8, 66;
    cvt.u64.u32 %rd10, %r14;
    add.u64 %rd10, %rd8, %rd10;
    ld.global.u8 %r16, [%rd10];
    shl.b32 %r16, %r16, %r10;
    and.b32 %r16, %r16, 768;
    or.b32 %r17, %r15, %r16;
    mul.wide.u32 %rd12, %r17, 8;
    add.u64 %rd12, %rd3, %rd12;
    ld.global.u64 %rd13, [%rd12];
    shl.b32 %r21, %r11, 8;
    shl.b32 %r22, %r3, 3;
    add.u32 %r21, %r21, %r22;
    mul.wide.u32 %rd14, %r21, 4;
    add.u64 %rd15, %rd1, %rd14;
    ld.global.v4.f32 {%f3,%f4,%f5,%f6}, [%rd15];
    ld.global.v4.f32 {%f7,%f8,%f9,%f10}, [%rd15+16];
    .reg .u32 %rg_lo, %rg_hi;
    mov.b64 {%rg_lo, %rg_hi}, %rd13;
    mov.f32 %f11, 0f00000000;
    and.b32 %r24, %rg_lo, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 1; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f3, %f11;
    shr.u32 %r24, %rg_lo, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 2; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f4, %f11;
    shr.u32 %r24, %rg_lo, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 4; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f5, %f11;
    shr.u32 %r24, %rg_lo, 24; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 8; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f6, %f11;
    and.b32 %r24, %rg_hi, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 16; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f7, %f11;
    shr.u32 %r24, %rg_hi, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 32; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f8, %f11;
    shr.u32 %r24, %rg_hi, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 64; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f9, %f11;
    shr.u32 %r24, %rg_hi, 24; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 128; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f10, %f11;
    fma.rn.f32 %f0, %f2, %f11, %f0;
    add.u32 %r11, %r11, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f14, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd14, %r5, 4;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
DONE:
    ret;
}

.visible .entry gemv_iq3_xxs(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u64 p_ksigns,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 256 elems / 98 bytes: d(2 f16), qs(64), scales_and_signs(32 = 8 x u32).
    .reg .pred %p<5>;
    .reg .u32 %r<30>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd3, [p_grid];
    ld.param.u64 %rd4, [p_ksigns];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 98;
    mul.wide.u32 %rd5, %r5, %r7;
    add.u64 %rd6, %rd0, %rd5;
    shr.u32 %r8, %r3, 2;   // ib 0..8
    and.b32 %r9, %r3, 3;   // l 0..4
    mul.lo.u32 %r10, %r9, 7;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd7, %r11, 98;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.u8 %r12, [%rd8];
    ld.global.u8 %r13, [%rd8+1];
    shl.b32 %r13, %r13, 8;
    or.b32 %r12, %r12, %r13;
    cvt.u16.u32 %h0, %r12;
    cvt.f32.f16 %f1, %h0;
    // aux32 at 66 + ib*4
    shl.b32 %r14, %r8, 2;
    add.u32 %r14, %r14, 66;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r16, [%rd9];
    ld.global.u8 %r17, [%rd9+1]; shl.b32 %r17, %r17, 8;  or.b32 %r16, %r16, %r17;
    ld.global.u8 %r17, [%rd9+2]; shl.b32 %r17, %r17, 16; or.b32 %r16, %r16, %r17;
    ld.global.u8 %r17, [%rd9+3]; shl.b32 %r17, %r17, 24; or.b32 %r16, %r16, %r17;
    // db = d * (0.5 + (aux32 >> 28)) * 0.5
    shr.u32 %r18, %r16, 28;
    cvt.rn.f32.u32 %f2, %r18;
    add.f32 %f2, %f2, 0f3F000000;
    mul.f32 %f2, %f2, 0f3F000000;
    mul.f32 %f2, %f2, %f1;
    // signs = ksigns[(aux32 >> (7*l)) & 127]
    shr.u32 %r19, %r16, %r10;
    and.b32 %r19, %r19, 127;
    cvt.u64.u32 %rd11, %r19;
    add.u64 %rd11, %rd4, %rd11;
    ld.global.u8 %r20, [%rd11];
    // g1, g2 at 2 + r3*2
    shl.b32 %r14, %r3, 1;
    add.u32 %r14, %r14, 2;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r26, [%rd9];
    ld.global.u8 %r27, [%rd9+1];
    mul.wide.u32 %rd12, %r26, 4; add.u64 %rd12, %rd3, %rd12; ld.global.u32 %r28, [%rd12];
    mul.wide.u32 %rd12, %r27, 4; add.u64 %rd12, %rd3, %rd12; ld.global.u32 %r29, [%rd12];
    shl.b32 %r21, %r11, 8;
    shl.b32 %r22, %r3, 3;
    add.u32 %r21, %r21, %r22;
    mul.wide.u32 %rd14, %r21, 4;
    add.u64 %rd15, %rd1, %rd14;
    ld.global.v4.f32 {%f3,%f4,%f5,%f6}, [%rd15];
    ld.global.v4.f32 {%f7,%f8,%f9,%f10}, [%rd15+16];
    mov.f32 %f11, 0f00000000;
    and.b32 %r24, %r28, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 1; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f3, %f11;
    shr.u32 %r24, %r28, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 2; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f4, %f11;
    shr.u32 %r24, %r28, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 4; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f5, %f11;
    shr.u32 %r24, %r28, 24; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 8; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f6, %f11;
    and.b32 %r24, %r29, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 16; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f7, %f11;
    shr.u32 %r24, %r29, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 32; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f8, %f11;
    shr.u32 %r24, %r29, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 64; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f9, %f11;
    shr.u32 %r24, %r29, 24; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 128; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f10, %f11;
    fma.rn.f32 %f0, %f2, %f11, %f0;
    add.u32 %r11, %r11, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f14, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd14, %r5, 4;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
DONE:
    ret;
}

.visible .entry gemv_iq3_s(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 256 elems / 110 bytes: d(2 f16), qs(64), qh(8), signs(32), scales(4).
    .reg .pred %p<5>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd3, [p_grid];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 110;
    mul.wide.u32 %rd5, %r5, %r7;
    add.u64 %rd6, %rd0, %rd5;
    shr.u32 %r8, %r3, 2;   // ib 0..8
    and.b32 %r9, %r3, 3;   // l 0..4
    shl.b32 %r10, %r9, 1;
    sub.u32 %r30, 8, %r10; // 8 - 2*l
    sub.u32 %r31, 7, %r10; // 7 - 2*l
    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd7, %r11, 110;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.u8 %r12, [%rd8];
    ld.global.u8 %r13, [%rd8+1];
    shl.b32 %r13, %r13, 8;
    or.b32 %r12, %r12, %r13;
    cvt.u16.u32 %h0, %r12;
    cvt.f32.f16 %f1, %h0;
    // scale byte at 106 + (ib >> 1)
    shr.u32 %r14, %r8, 1;
    add.u32 %r14, %r14, 106;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r15, [%rd9];
    and.b32 %r16, %r15, 15;
    shr.u32 %r17, %r15, 4;
    and.b32 %r18, %r8, 1;
    setp.ne.u32 %p2, %r18, 0;
    selp.u32 %r18, %r17, %r16, %p2;
    shl.b32 %r18, %r18, 1;
    add.u32 %r18, %r18, 1; // 1 + 2*sc_nib
    cvt.rn.f32.u32 %f2, %r18;
    mul.f32 %f2, %f2, %f1;
    // qh at 66 + ib
    add.u32 %r14, %r8, 66;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r19, [%rd9];
    // signs at 74 + r3
    add.u32 %r14, %r3, 74;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r20, [%rd9];
    // qs at 2 + r3*2
    shl.b32 %r14, %r3, 1;
    add.u32 %r14, %r14, 2;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r26, [%rd9];
    ld.global.u8 %r27, [%rd9+1];
    shl.b32 %r16, %r19, %r30; and.b32 %r16, %r16, 256; or.b32 %r26, %r26, %r16;
    shl.b32 %r17, %r19, %r31; and.b32 %r17, %r17, 256; or.b32 %r27, %r27, %r17;
    mul.wide.u32 %rd12, %r26, 4; add.u64 %rd12, %rd3, %rd12; ld.global.u32 %r28, [%rd12];
    mul.wide.u32 %rd12, %r27, 4; add.u64 %rd12, %rd3, %rd12; ld.global.u32 %r29, [%rd12];
    shl.b32 %r21, %r11, 8;
    shl.b32 %r22, %r3, 3;
    add.u32 %r21, %r21, %r22;
    mul.wide.u32 %rd14, %r21, 4;
    add.u64 %rd15, %rd1, %rd14;
    ld.global.v4.f32 {%f3,%f4,%f5,%f6}, [%rd15];
    ld.global.v4.f32 {%f7,%f8,%f9,%f10}, [%rd15+16];
    mov.f32 %f11, 0f00000000;
    and.b32 %r24, %r28, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 1; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f3, %f11;
    shr.u32 %r24, %r28, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 2; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f4, %f11;
    shr.u32 %r24, %r28, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 4; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f5, %f11;
    shr.u32 %r24, %r28, 24; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 8; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f6, %f11;
    and.b32 %r24, %r29, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 16; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f7, %f11;
    shr.u32 %r24, %r29, 8; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 32; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f8, %f11;
    shr.u32 %r24, %r29, 16; and.b32 %r24, %r24, 255; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 64; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f9, %f11;
    shr.u32 %r24, %r29, 24; cvt.rn.f32.u32 %f12, %r24; and.b32 %r25, %r20, 128; setp.ne.u32 %p2, %r25, 0; neg.f32 %f13, %f12; selp.f32 %f12, %f13, %f12, %p2; fma.rn.f32 %f11, %f12, %f10, %f11;
    fma.rn.f32 %f0, %f2, %f11, %f0;
    add.u32 %r11, %r11, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f14, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd14, %r5, 4;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
DONE:
    ret;
}

.visible .entry gemv_iq4_xs(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_kvals,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 256 elems / 136 bytes: d(2 f16), scales_h(2 u16), scales_l(4 u8), qs(128 u8).
    // ib = lane >> 2 (0..8), k = lane & 3 (0..4) -> 4 bytes qs[ib*16 + k*4..+4], low(+0) and high(+16).
    .reg .pred %p<5>;
    .reg .u32 %r<28>;
    .reg .s32 %rs<3>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u64 %rd3, [p_kvals];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 136;
    mul.wide.u32 %rd5, %r5, %r7;
    add.u64 %rd6, %rd0, %rd5;
    shr.u32 %r8, %r3, 2;   // ib 0..8
    and.b32 %r9, %r3, 3;   // k 0..4
    shl.b32 %r10, %r8, 1;  // 2*ib
    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r11, %r6;
    @%p1 bra RED;
    mul.wide.u32 %rd7, %r11, 136;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.u8 %r12, [%rd8];
    ld.global.u8 %r13, [%rd8+1];
    shl.b32 %r13, %r13, 8;
    or.b32 %r12, %r12, %r13;
    cvt.u16.u32 %h0, %r12;
    cvt.f32.f16 %f1, %h0;
    // scales_h u16 LE at 2..4
    ld.global.u8 %r14, [%rd8+2];
    ld.global.u8 %r15, [%rd8+3];
    shl.b32 %r15, %r15, 8;
    or.b32 %r14, %r14, %r15;
    // scales_l[ib >> 1] at 4 + (ib >> 1)
    shr.u32 %r16, %r8, 1;
    add.u32 %r16, %r16, 4;
    cvt.u64.u32 %rd9, %r16;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u8 %r17, [%rd9];
    and.b32 %r18, %r17, 15;
    shr.u32 %r19, %r17, 4;
    and.b32 %r20, %r8, 1;
    setp.ne.u32 %p2, %r20, 0;
    selp.u32 %r18, %r19, %r18, %p2;
    shr.u32 %r14, %r14, %r10;
    and.b32 %r14, %r14, 3;
    shl.b32 %r14, %r14, 4;
    or.b32 %r18, %r18, %r14;
    sub.s32 %rs0, %r18, 32;
    cvt.rn.f32.s32 %f2, %rs0;
    mul.f32 %f2, %f2, %f1;
    // qs ptr: blk + 8 + ib*16 + k*4
    shl.b32 %r21, %r8, 4;
    shl.b32 %r22, %r9, 2;
    add.u32 %r21, %r21, %r22;
    add.u32 %r21, %r21, 8;
    cvt.u64.u32 %rd10, %r21;
    add.u64 %rd10, %rd8, %rd10;
    ld.global.u8 %r23, [%rd10];
    ld.global.u8 %r24, [%rd10+1];
    ld.global.u8 %r25, [%rd10+2];
    ld.global.u8 %r26, [%rd10+3];
    // x_lo ptr: (blk*256 + ib*32 + k*4)*4, x_hi = x_lo + 64
    shl.b32 %r21, %r11, 8;
    shl.b32 %r22, %r8, 5; add.u32 %r21, %r21, %r22;
    shl.b32 %r22, %r9, 2; add.u32 %r21, %r21, %r22;
    mul.wide.u32 %rd14, %r21, 4;
    add.u64 %rd15, %rd1, %rd14;
    ld.global.v4.f32 {%f3,%f4,%f5,%f6}, [%rd15];
    ld.global.v4.f32 {%f7,%f8,%f9,%f10}, [%rd15+64];
    mov.f32 %f11, 0f00000000;
    // j=0
    and.b32 %r27, %r23, 15; cvt.u64.u32 %rd11, %r27; add.u64 %rd11, %rd3, %rd11; ld.global.s8 %rs1, [%rd11]; cvt.rn.f32.s32 %f12, %rs1; fma.rn.f32 %f11, %f12, %f3, %f11;
    shr.u32 %r27, %r23, 4;  cvt.u64.u32 %rd11, %r27; add.u64 %rd11, %rd3, %rd11; ld.global.s8 %rs1, [%rd11]; cvt.rn.f32.s32 %f12, %rs1; fma.rn.f32 %f11, %f12, %f7, %f11;
    // j=1
    and.b32 %r27, %r24, 15; cvt.u64.u32 %rd11, %r27; add.u64 %rd11, %rd3, %rd11; ld.global.s8 %rs1, [%rd11]; cvt.rn.f32.s32 %f12, %rs1; fma.rn.f32 %f11, %f12, %f4, %f11;
    shr.u32 %r27, %r24, 4;  cvt.u64.u32 %rd11, %r27; add.u64 %rd11, %rd3, %rd11; ld.global.s8 %rs1, [%rd11]; cvt.rn.f32.s32 %f12, %rs1; fma.rn.f32 %f11, %f12, %f8, %f11;
    // j=2
    and.b32 %r27, %r25, 15; cvt.u64.u32 %rd11, %r27; add.u64 %rd11, %rd3, %rd11; ld.global.s8 %rs1, [%rd11]; cvt.rn.f32.s32 %f12, %rs1; fma.rn.f32 %f11, %f12, %f5, %f11;
    shr.u32 %r27, %r25, 4;  cvt.u64.u32 %rd11, %r27; add.u64 %rd11, %rd3, %rd11; ld.global.s8 %rs1, [%rd11]; cvt.rn.f32.s32 %f12, %rs1; fma.rn.f32 %f11, %f12, %f9, %f11;
    // j=3
    and.b32 %r27, %r26, 15; cvt.u64.u32 %rd11, %r27; add.u64 %rd11, %rd3, %rd11; ld.global.s8 %rs1, [%rd11]; cvt.rn.f32.s32 %f12, %rs1; fma.rn.f32 %f11, %f12, %f6, %f11;
    shr.u32 %r27, %r26, 4;  cvt.u64.u32 %rd11, %r27; add.u64 %rd11, %rd3, %rd11; ld.global.s8 %rs1, [%rd11]; cvt.rn.f32.s32 %f12, %rs1; fma.rn.f32 %f11, %f12, %f10, %f11;
    fma.rn.f32 %f0, %f2, %f11, %f0;
    add.u32 %r11, %r11, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f14, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd14, %r5, 4;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
DONE:
    ret;
}
"#;

const PTX_GEMV_DP4A: &str = r#"
.visible .entry quant_q8_32_f32(
    .param .u64 p_x,
    .param .u64 p_scales,
    .param .u64 p_vals,
    .param .u32 p_cols
) {
    // 1 warp per 32-element block, 8 warps/CTA (256 threads).
    .reg .pred %p<5>;
    .reg .u32 %r<8>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_scales];
    ld.param.u64 %rd2, [p_vals];
    ld.param.u32 %r0, [p_cols];
    shr.u32 %r1, %r0, 5;          // n_blocks = cols / 32
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;         // lane 0..32
    shr.u32 %r4, %r2, 5;          // warp 0..8
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;  // block idx
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    shl.b32 %r6, %r5, 5;
    add.u32 %r6, %r6, %r3;        // elem idx
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.f32 %f0, [%rd4];
    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    div.rn.f32 %f3, %f1, 0f42FE0000; // d = amax / 127.0
    setp.gt.f32 %p1, %f1, 0f00000000;
    div.rn.f32 %f4, 0f42FE0000, %f1;
    selp.f32 %f4, %f4, 0f00000000, %p1; // inv_d
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra STORE_Q;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd5, %rd1, %rd5;
    st.global.f32 [%rd5], %f3;
STORE_Q:
    mul.f32 %f5, %f0, %f4;
    cvt.rni.s32.f32 %rs0, %f5;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd6, %rd2, %rd6;
    st.global.s8 [%rd6], %rs0;
DONE:
    ret;
}

.visible .entry gemv_iq2_xxs_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u64 p_ksigns,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 32 weights/thread (1 full ib sub-block), 4 blocks/warp (1024 weights/iter), 1 row/warp (8 rows/CTA).
    .shared .align 8 .u64 s_grid[256];
    .shared .align 4 .u8 s_ksigns[128];
    .shared .align 4 .u32 s_t[16];
    .shared .align 4 .u32 s_m[16];
    .reg .pred %p<5>;
    .reg .u32 %r<44>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<6>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u64 %rd4, [p_grid];
    ld.param.u64 %rd5, [p_ksigns];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd6, %r2, 8; add.u64 %rd6, %rd4, %rd6; ld.global.nc.u64 %rd7, [%rd6];
    mov.u32 %r10, s_grid; shl.b32 %r11, %r2, 3; add.u32 %r10, %r10, %r11; st.shared.u64 [%r10], %rd7;
    setp.lt.u32 %p1, %r2, 128;
    @!%p1 bra SKIP_KS;
    cvt.u64.u32 %rd6, %r2; add.u64 %rd6, %rd5, %rd6; ld.global.nc.u8 %r12, [%rd6];
    mov.u32 %r10, s_ksigns; add.u32 %r10, %r10, %r2; st.shared.u8 [%r10], %r12;
SKIP_KS:
    setp.lt.u32 %p1, %r2, 16;
    @!%p1 bra SYNC;
    and.b32 %r11, %r2, 1;
    and.b32 %r12, %r2, 2; shl.b32 %r12, %r12, 7;  or.b32 %r11, %r11, %r12;
    and.b32 %r12, %r2, 4; shl.b32 %r12, %r12, 14; or.b32 %r11, %r11, %r12;
    and.b32 %r12, %r2, 8; shl.b32 %r12, %r12, 21; or.b32 %r11, %r11, %r12;
    mul.lo.u32 %r12, %r11, 255;
    shl.b32 %r13, %r2, 2;
    mov.u32 %r10, s_t; add.u32 %r10, %r10, %r13; st.shared.u32 [%r10], %r11;
    mov.u32 %r10, s_m; add.u32 %r10, %r10, %r13; st.shared.u32 [%r10], %r12;
SYNC:
    bar.sync 0;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 66;
    mul.wide.u32 %rd6, %r5, %r7;
    add.u64 %rd8, %rd0, %rd6;
    and.b32 %r8, %r3, 7;          // ib 0..7
    shr.u32 %r9, %r3, 3;          // bi 0..3
    mul.lo.u32 %r14, %r9, 66;
    cvt.u64.u32 %rd6, %r14; add.u64 %rd8, %rd8, %rd6;
    shl.b32 %r15, %r8, 3; add.u32 %r15, %r15, 2;
    cvt.u64.u32 %rd11, %r15;
    shl.b32 %r14, %r9, 5; shl.b32 %r13, %r8, 2; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r9, 8; shl.b32 %r13, %r8, 5; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    mov.u32 %r16, s_grid;
    mov.u32 %r17, s_ksigns;
    mov.u32 %r42, s_t;
    mov.u32 %r43, s_m;
    mov.f32 %f0, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r9, %r6;
    @%p2 bra RED;
    ld.global.cs.b16 %h0, [%rd8];
    add.u64 %rd12, %rd8, %rd11;
    ld.global.cs.u16 %r18, [%rd12];
    ld.global.cs.u16 %r19, [%rd12+2];
    ld.global.cs.u16 %r20, [%rd12+4];
    ld.global.cs.u16 %r21, [%rd12+6];
    ld.global.nc.v4.u32 {%r30,%r31,%r32,%r33}, [%rd10];
    ld.global.nc.v4.u32 {%r34,%r35,%r36,%r37}, [%rd10+16];
    ld.global.nc.f32 %f3, [%rd9];
    shl.b32 %r21, %r21, 16; or.b32 %r20, %r20, %r21;
    mov.s32 %rs0, 0;
    // k = 0
    and.b32 %r22, %r18, 255; shl.b32 %r22, %r22, 3; add.u32 %r22, %r16, %r22;
    ld.shared.v2.u32 {%r25, %r26}, [%r22];
    and.b32 %r23, %r20, 127; add.u32 %r23, %r17, %r23; ld.shared.u8 %r24, [%r23];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r31, %rs0;
    // k = 1
    shr.u32 %r22, %r18, 8; shl.b32 %r22, %r22, 3; add.u32 %r22, %r16, %r22;
    ld.shared.v2.u32 {%r25, %r26}, [%r22];
    shr.u32 %r23, %r20, 7; and.b32 %r23, %r23, 127; add.u32 %r23, %r17, %r23; ld.shared.u8 %r24, [%r23];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r32, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r33, %rs0;
    // k = 2
    and.b32 %r22, %r19, 255; shl.b32 %r22, %r22, 3; add.u32 %r22, %r16, %r22;
    ld.shared.v2.u32 {%r25, %r26}, [%r22];
    shr.u32 %r23, %r20, 14; and.b32 %r23, %r23, 127; add.u32 %r23, %r17, %r23; ld.shared.u8 %r24, [%r23];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r34, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r35, %rs0;
    // k = 3
    shr.u32 %r22, %r19, 8; shl.b32 %r22, %r22, 3; add.u32 %r22, %r16, %r22;
    ld.shared.v2.u32 {%r25, %r26}, [%r22];
    shr.u32 %r23, %r20, 21; and.b32 %r23, %r23, 127; add.u32 %r23, %r17, %r23; ld.shared.u8 %r24, [%r23];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r36, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r37, %rs0;
    shr.u32 %r22, %r20, 27; or.b32 %r22, %r22, 1;
    mul.lo.s32 %rs0, %rs0, %r22;
    cvt.f32.f16 %f1, %h0;
    mul.f32 %f1, %f1, %f3;
    cvt.rn.f32.s32 %f4, %rs0;
    fma.rn.f32 %f0, %f1, %f4, %f0;
    add.u64 %rd8, %rd8, 264;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r9, %r9, 4;
    bra BLK_LOOP;
RED:
    mul.f32 %f0, %f0, 0f3E000000;
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd13, %r5, 4; add.u64 %rd13, %rd3, %rd13;
    st.global.f32 [%rd13], %f0;
DONE:
    ret;
}

.visible .entry gemv_iq2_xs_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u64 p_ksigns,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 32 weights/thread (1 full ib sub-block), 4 blocks/warp (1024 weights/iter), 1 row/warp (8 rows/CTA).
    .shared .align 8 .u64 s_grid[512];
    .shared .align 4 .u8 s_ksigns[128];
    .shared .align 4 .u32 s_t[16];
    .shared .align 4 .u32 s_m[16];
    .reg .pred %p<5>;
    .reg .u32 %r<44>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<15>;
    .reg .f32 %f<6>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u64 %rd4, [p_grid];
    ld.param.u64 %rd5, [p_ksigns];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd6, %r2, 8; add.u64 %rd6, %rd4, %rd6; ld.global.nc.u64 %rd7, [%rd6];
    mov.u32 %r10, s_grid; shl.b32 %r11, %r2, 3; add.u32 %r10, %r10, %r11; st.shared.u64 [%r10], %rd7;
    ld.global.nc.u64 %rd7, [%rd6+2048]; st.shared.u64 [%r10+2048], %rd7;
    setp.lt.u32 %p1, %r2, 128;
    @!%p1 bra SKIP_KS;
    cvt.u64.u32 %rd6, %r2; add.u64 %rd6, %rd5, %rd6; ld.global.nc.u8 %r12, [%rd6];
    mov.u32 %r10, s_ksigns; add.u32 %r10, %r10, %r2; st.shared.u8 [%r10], %r12;
SKIP_KS:
    setp.lt.u32 %p1, %r2, 16;
    @!%p1 bra SYNC;
    and.b32 %r11, %r2, 1;
    and.b32 %r12, %r2, 2; shl.b32 %r12, %r12, 7;  or.b32 %r11, %r11, %r12;
    and.b32 %r12, %r2, 4; shl.b32 %r12, %r12, 14; or.b32 %r11, %r11, %r12;
    and.b32 %r12, %r2, 8; shl.b32 %r12, %r12, 21; or.b32 %r11, %r11, %r12;
    mul.lo.u32 %r12, %r11, 255;
    shl.b32 %r13, %r2, 2;
    mov.u32 %r10, s_t; add.u32 %r10, %r10, %r13; st.shared.u32 [%r10], %r11;
    mov.u32 %r10, s_m; add.u32 %r10, %r10, %r13; st.shared.u32 [%r10], %r12;
SYNC:
    bar.sync 0;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 74;
    mul.wide.u32 %rd6, %r5, %r7;
    add.u64 %rd8, %rd0, %rd6;
    and.b32 %r8, %r3, 7;
    shr.u32 %r9, %r3, 3;
    mul.lo.u32 %r14, %r9, 74;
    cvt.u64.u32 %rd6, %r14; add.u64 %rd8, %rd8, %rd6;
    shl.b32 %r15, %r8, 3; add.u32 %r15, %r15, 2; cvt.u64.u32 %rd11, %r15;
    add.u32 %r14, %r8, 66; cvt.u64.u32 %rd12, %r14;
    shl.b32 %r14, %r9, 5; shl.b32 %r13, %r8, 2; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r9, 8; shl.b32 %r13, %r8, 5; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    mov.u32 %r16, s_grid;
    mov.u32 %r17, s_ksigns;
    mov.u32 %r42, s_t;
    mov.u32 %r43, s_m;
    mov.f32 %f0, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r9, %r6;
    @%p2 bra RED;
    ld.global.cs.b16 %h0, [%rd8];
    add.u64 %rd14, %rd8, %rd12; ld.global.cs.u8 %r22, [%rd14];
    add.u64 %rd14, %rd8, %rd11;
    ld.global.cs.u16 %r18, [%rd14];
    ld.global.cs.u16 %r19, [%rd14+2];
    ld.global.cs.u16 %r20, [%rd14+4];
    ld.global.cs.u16 %r21, [%rd14+6];
    ld.global.nc.v4.u32 {%r30,%r31,%r32,%r33}, [%rd10];
    ld.global.nc.v4.u32 {%r34,%r35,%r36,%r37}, [%rd10+16];
    ld.global.nc.f32 %f3, [%rd9];
    mov.s32 %rs0, 0;
    mov.s32 %rs1, 0;
    // l = 0
    and.b32 %r23, %r18, 511; shl.b32 %r23, %r23, 3; add.u32 %r23, %r16, %r23; ld.shared.v2.u32 {%r25, %r26}, [%r23];
    shr.u32 %r24, %r18, 9; add.u32 %r24, %r17, %r24; ld.shared.u8 %r24, [%r24];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r31, %rs0;
    // l = 1
    and.b32 %r23, %r19, 511; shl.b32 %r23, %r23, 3; add.u32 %r23, %r16, %r23; ld.shared.v2.u32 {%r25, %r26}, [%r23];
    shr.u32 %r24, %r19, 9; add.u32 %r24, %r17, %r24; ld.shared.u8 %r24, [%r24];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r32, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r33, %rs0;
    // l = 2
    and.b32 %r23, %r20, 511; shl.b32 %r23, %r23, 3; add.u32 %r23, %r16, %r23; ld.shared.v2.u32 {%r25, %r26}, [%r23];
    shr.u32 %r24, %r20, 9; add.u32 %r24, %r17, %r24; ld.shared.u8 %r24, [%r24];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs1, %r25, %r34, %rs1;
    dp4a.s32.s32 %rs1, %r26, %r35, %rs1;
    // l = 3
    and.b32 %r23, %r21, 511; shl.b32 %r23, %r23, 3; add.u32 %r23, %r16, %r23; ld.shared.v2.u32 {%r25, %r26}, [%r23];
    shr.u32 %r24, %r21, 9; add.u32 %r24, %r17, %r24; ld.shared.u8 %r24, [%r24];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs1, %r25, %r36, %rs1;
    dp4a.s32.s32 %rs1, %r26, %r37, %rs1;
    and.b32 %r38, %r22, 15; shl.b32 %r38, %r38, 1; or.b32 %r38, %r38, 1;
    shr.u32 %r39, %r22, 4;  shl.b32 %r39, %r39, 1; or.b32 %r39, %r39, 1;
    mul.lo.s32 %rs0, %rs0, %r38;
    mad.lo.s32 %rs0, %rs1, %r39, %rs0;
    cvt.f32.f16 %f1, %h0;
    mul.f32 %f1, %f1, %f3;
    cvt.rn.f32.s32 %f4, %rs0;
    fma.rn.f32 %f0, %f1, %f4, %f0;
    add.u64 %rd8, %rd8, 296;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r9, %r9, 4;
    bra BLK_LOOP;
RED:
    mul.f32 %f0, %f0, 0f3E000000;
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd13, %r5, 4; add.u64 %rd13, %rd3, %rd13;
    st.global.f32 [%rd13], %f0;
DONE:
    ret;
}

.visible .entry gemv_iq2_s_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 32 weights/thread (1 full ib sub-block), 4 blocks/warp (1024 weights/iter), 1 row/warp (8 rows/CTA).
    .shared .align 8 .u64 s_grid[1024];
    .shared .align 4 .u32 s_t[16];
    .shared .align 4 .u32 s_m[16];
    .reg .pred %p<5>;
    .reg .u32 %r<44>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<6>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u64 %rd4, [p_grid];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd6, %r2, 8; add.u64 %rd6, %rd4, %rd6;
    mov.u32 %r10, s_grid; shl.b32 %r11, %r2, 3; add.u32 %r10, %r10, %r11;
    ld.global.nc.u64 %rd7, [%rd6];      st.shared.u64 [%r10], %rd7;
    ld.global.nc.u64 %rd7, [%rd6+2048]; st.shared.u64 [%r10+2048], %rd7;
    ld.global.nc.u64 %rd7, [%rd6+4096]; st.shared.u64 [%r10+4096], %rd7;
    ld.global.nc.u64 %rd7, [%rd6+6144]; st.shared.u64 [%r10+6144], %rd7;
    setp.lt.u32 %p1, %r2, 16;
    @!%p1 bra SYNC;
    and.b32 %r11, %r2, 1;
    and.b32 %r12, %r2, 2; shl.b32 %r12, %r12, 7;  or.b32 %r11, %r11, %r12;
    and.b32 %r12, %r2, 4; shl.b32 %r12, %r12, 14; or.b32 %r11, %r11, %r12;
    and.b32 %r12, %r2, 8; shl.b32 %r12, %r12, 21; or.b32 %r11, %r11, %r12;
    mul.lo.u32 %r12, %r11, 255;
    shl.b32 %r13, %r2, 2;
    mov.u32 %r10, s_t; add.u32 %r10, %r10, %r13; st.shared.u32 [%r10], %r11;
    mov.u32 %r10, s_m; add.u32 %r10, %r10, %r13; st.shared.u32 [%r10], %r12;
SYNC:
    bar.sync 0;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 82;
    mul.wide.u32 %rd6, %r5, %r7;
    add.u64 %rd8, %rd0, %rd6;
    and.b32 %r8, %r3, 7;
    shr.u32 %r9, %r3, 3;
    mul.lo.u32 %r14, %r9, 82;
    cvt.u64.u32 %rd6, %r14; add.u64 %rd8, %rd8, %rd6;
    shl.b32 %r15, %r8, 2; add.u32 %r15, %r15, 2; cvt.u64.u32 %rd11, %r15;
    add.u32 %r14, %r8, 66; cvt.u64.u32 %rd12, %r14;
    add.u32 %r14, %r8, 74; cvt.u64.u32 %rd14, %r14;
    shl.b32 %r14, %r9, 5; shl.b32 %r13, %r8, 2; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r9, 8; shl.b32 %r13, %r8, 5; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    mov.u32 %r16, s_grid;
    mov.u32 %r42, s_t;
    mov.u32 %r43, s_m;
    mov.f32 %f0, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r9, %r6;
    @%p2 bra RED;
    ld.global.cs.b16 %h0, [%rd8];
    add.u64 %rd15, %rd8, %rd12; ld.global.cs.u8 %r17, [%rd15];
    add.u64 %rd15, %rd8, %rd14; ld.global.cs.u8 %r22, [%rd15];
    add.u64 %rd15, %rd8, %rd11;
    ld.global.cs.u16 %r18, [%rd15];
    ld.global.cs.u16 %r19, [%rd15+2];
    ld.global.cs.u16 %r20, [%rd15+32];
    ld.global.cs.u16 %r21, [%rd15+34];
    ld.global.nc.v4.u32 {%r30,%r31,%r32,%r33}, [%rd10];
    ld.global.nc.v4.u32 {%r34,%r35,%r36,%r37}, [%rd10+16];
    ld.global.nc.f32 %f3, [%rd9];
    mov.s32 %rs0, 0;
    mov.s32 %rs1, 0;
    // l = 0
    and.b32 %r23, %r18, 255; shl.b32 %r24, %r17, 8; and.b32 %r24, %r24, 768; or.b32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 3; add.u32 %r23, %r16, %r23; ld.shared.v2.u32 {%r25, %r26}, [%r23];
    and.b32 %r24, %r20, 255;
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r31, %rs0;
    // l = 1
    shr.u32 %r23, %r18, 8; shl.b32 %r24, %r17, 6; and.b32 %r24, %r24, 768; or.b32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 3; add.u32 %r23, %r16, %r23; ld.shared.v2.u32 {%r25, %r26}, [%r23];
    shr.u32 %r24, %r20, 8;
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r32, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r33, %rs0;
    // l = 2
    and.b32 %r23, %r19, 255; shl.b32 %r24, %r17, 4; and.b32 %r24, %r24, 768; or.b32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 3; add.u32 %r23, %r16, %r23; ld.shared.v2.u32 {%r25, %r26}, [%r23];
    and.b32 %r24, %r21, 255;
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs1, %r25, %r34, %rs1;
    dp4a.s32.s32 %rs1, %r26, %r35, %rs1;
    // l = 3
    shr.u32 %r23, %r19, 8; shl.b32 %r24, %r17, 2; and.b32 %r24, %r24, 768; or.b32 %r23, %r23, %r24;
    shl.b32 %r23, %r23, 3; add.u32 %r23, %r16, %r23; ld.shared.v2.u32 {%r25, %r26}, [%r23];
    shr.u32 %r24, %r21, 8;
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs1, %r25, %r36, %rs1;
    dp4a.s32.s32 %rs1, %r26, %r37, %rs1;
    and.b32 %r38, %r22, 15; shl.b32 %r38, %r38, 1; or.b32 %r38, %r38, 1;
    shr.u32 %r39, %r22, 4;  shl.b32 %r39, %r39, 1; or.b32 %r39, %r39, 1;
    mul.lo.s32 %rs0, %rs0, %r38;
    mad.lo.s32 %rs0, %rs1, %r39, %rs0;
    cvt.f32.f16 %f1, %h0;
    mul.f32 %f1, %f1, %f3;
    cvt.rn.f32.s32 %f4, %rs0;
    fma.rn.f32 %f0, %f1, %f4, %f0;
    add.u64 %rd8, %rd8, 328;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r9, %r9, 4;
    bra BLK_LOOP;
RED:
    mul.f32 %f0, %f0, 0f3E000000;
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd13, %r5, 4; add.u64 %rd13, %rd3, %rd13;
    st.global.f32 [%rd13], %f0;
DONE:
    ret;
}

.visible .entry gemv_iq3_xxs_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u64 p_ksigns,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 32 weights/thread (1 full ib sub-block), 4 blocks/warp (1024 weights/iter), 1 row/warp (8 rows/CTA).
    .shared .align 4 .u32 s_grid[256];
    .shared .align 4 .u8 s_ksigns[128];
    .shared .align 4 .u32 s_t[16];
    .shared .align 4 .u32 s_m[16];
    .reg .pred %p<5>;
    .reg .u32 %r<44>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<15>;
    .reg .f32 %f<6>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u64 %rd4, [p_grid];
    ld.param.u64 %rd5, [p_ksigns];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd6, %r2, 4; add.u64 %rd6, %rd4, %rd6; ld.global.nc.u32 %r11, [%rd6];
    mov.u32 %r10, s_grid; shl.b32 %r12, %r2, 2; add.u32 %r10, %r10, %r12; st.shared.u32 [%r10], %r11;
    setp.lt.u32 %p1, %r2, 128;
    @!%p1 bra SKIP_KS;
    cvt.u64.u32 %rd6, %r2; add.u64 %rd6, %rd5, %rd6; ld.global.nc.u8 %r12, [%rd6];
    mov.u32 %r10, s_ksigns; add.u32 %r10, %r10, %r2; st.shared.u8 [%r10], %r12;
SKIP_KS:
    setp.lt.u32 %p1, %r2, 16;
    @!%p1 bra SYNC;
    and.b32 %r11, %r2, 1;
    and.b32 %r12, %r2, 2; shl.b32 %r12, %r12, 7;  or.b32 %r11, %r11, %r12;
    and.b32 %r12, %r2, 4; shl.b32 %r12, %r12, 14; or.b32 %r11, %r11, %r12;
    and.b32 %r12, %r2, 8; shl.b32 %r12, %r12, 21; or.b32 %r11, %r11, %r12;
    mul.lo.u32 %r12, %r11, 255;
    shl.b32 %r13, %r2, 2;
    mov.u32 %r10, s_t; add.u32 %r10, %r10, %r13; st.shared.u32 [%r10], %r11;
    mov.u32 %r10, s_m; add.u32 %r10, %r10, %r13; st.shared.u32 [%r10], %r12;
SYNC:
    bar.sync 0;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 98;
    mul.wide.u32 %rd6, %r5, %r7;
    add.u64 %rd8, %rd0, %rd6;
    and.b32 %r8, %r3, 7;
    shr.u32 %r9, %r3, 3;
    mul.lo.u32 %r14, %r9, 98;
    cvt.u64.u32 %rd6, %r14; add.u64 %rd8, %rd8, %rd6;
    shl.b32 %r15, %r8, 3; add.u32 %r15, %r15, 2; cvt.u64.u32 %rd11, %r15;
    shl.b32 %r14, %r8, 2; add.u32 %r14, %r14, 66; cvt.u64.u32 %rd12, %r14;
    shl.b32 %r14, %r9, 5; shl.b32 %r13, %r8, 2; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r9, 8; shl.b32 %r13, %r8, 5; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    mov.u32 %r16, s_grid;
    mov.u32 %r17, s_ksigns;
    mov.u32 %r42, s_t;
    mov.u32 %r43, s_m;
    mov.f32 %f0, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r9, %r6;
    @%p2 bra RED;
    ld.global.cs.b16 %h0, [%rd8];
    add.u64 %rd14, %rd8, %rd12; ld.global.cs.u16 %r22, [%rd14]; ld.global.cs.u16 %r23, [%rd14+2];
    add.u64 %rd14, %rd8, %rd11;
    ld.global.cs.u16 %r18, [%rd14];
    ld.global.cs.u16 %r19, [%rd14+2];
    ld.global.cs.u16 %r20, [%rd14+4];
    ld.global.cs.u16 %r21, [%rd14+6];
    ld.global.nc.v4.u32 {%r30,%r31,%r32,%r33}, [%rd10];
    ld.global.nc.v4.u32 {%r34,%r35,%r36,%r37}, [%rd10+16];
    ld.global.nc.f32 %f3, [%rd9];
    shl.b32 %r23, %r23, 16; or.b32 %r22, %r22, %r23;
    mov.s32 %rs0, 0;
    // l = 0
    and.b32 %r25, %r18, 255; shl.b32 %r25, %r25, 2; add.u32 %r25, %r16, %r25; ld.shared.u32 %r25, [%r25];
    shr.u32 %r26, %r18, 8;   shl.b32 %r26, %r26, 2; add.u32 %r26, %r16, %r26; ld.shared.u32 %r26, [%r26];
    and.b32 %r24, %r22, 127; add.u32 %r24, %r17, %r24; ld.shared.u8 %r24, [%r24];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r31, %rs0;
    // l = 1
    and.b32 %r25, %r19, 255; shl.b32 %r25, %r25, 2; add.u32 %r25, %r16, %r25; ld.shared.u32 %r25, [%r25];
    shr.u32 %r26, %r19, 8;   shl.b32 %r26, %r26, 2; add.u32 %r26, %r16, %r26; ld.shared.u32 %r26, [%r26];
    shr.u32 %r24, %r22, 7; and.b32 %r24, %r24, 127; add.u32 %r24, %r17, %r24; ld.shared.u8 %r24, [%r24];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r32, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r33, %rs0;
    // l = 2
    and.b32 %r25, %r20, 255; shl.b32 %r25, %r25, 2; add.u32 %r25, %r16, %r25; ld.shared.u32 %r25, [%r25];
    shr.u32 %r26, %r20, 8;   shl.b32 %r26, %r26, 2; add.u32 %r26, %r16, %r26; ld.shared.u32 %r26, [%r26];
    shr.u32 %r24, %r22, 14; and.b32 %r24, %r24, 127; add.u32 %r24, %r17, %r24; ld.shared.u8 %r24, [%r24];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r34, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r35, %rs0;
    // l = 3
    and.b32 %r25, %r21, 255; shl.b32 %r25, %r25, 2; add.u32 %r25, %r16, %r25; ld.shared.u32 %r25, [%r25];
    shr.u32 %r26, %r21, 8;   shl.b32 %r26, %r26, 2; add.u32 %r26, %r16, %r26; ld.shared.u32 %r26, [%r26];
    shr.u32 %r24, %r22, 21; and.b32 %r24, %r24, 127; add.u32 %r24, %r17, %r24; ld.shared.u8 %r24, [%r24];
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r36, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r37, %rs0;
    shr.u32 %r22, %r22, 27; or.b32 %r22, %r22, 1;
    mul.lo.s32 %rs0, %rs0, %r22;
    cvt.f32.f16 %f1, %h0;
    mul.f32 %f1, %f1, %f3;
    cvt.rn.f32.s32 %f4, %rs0;
    fma.rn.f32 %f0, %f1, %f4, %f0;
    add.u64 %rd8, %rd8, 392;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r9, %r9, 4;
    bra BLK_LOOP;
RED:
    mul.f32 %f0, %f0, 0f3E800000;
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd13, %r5, 4; add.u64 %rd13, %rd3, %rd13;
    st.global.f32 [%rd13], %f0;
DONE:
    ret;
}

.visible .entry gemv_iq3_s_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 32 weights/thread (1 full ib sub-block), 4 blocks/warp (1024 weights/iter), 1 row/warp (8 rows/CTA).
    .shared .align 4 .u32 s_grid[512];
    .shared .align 4 .u32 s_t[16];
    .shared .align 4 .u32 s_m[16];
    .reg .pred %p<5>;
    .reg .u32 %r<44>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<6>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u64 %rd4, [p_grid];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd6, %r2, 4; add.u64 %rd6, %rd4, %rd6;
    mov.u32 %r10, s_grid; shl.b32 %r11, %r2, 2; add.u32 %r10, %r10, %r11;
    ld.global.nc.u32 %r12, [%rd6];      st.shared.u32 [%r10], %r12;
    ld.global.nc.u32 %r12, [%rd6+1024]; st.shared.u32 [%r10+1024], %r12;
    setp.lt.u32 %p1, %r2, 16;
    @!%p1 bra SYNC;
    and.b32 %r11, %r2, 1;
    and.b32 %r12, %r2, 2; shl.b32 %r12, %r12, 7;  or.b32 %r11, %r11, %r12;
    and.b32 %r12, %r2, 4; shl.b32 %r12, %r12, 14; or.b32 %r11, %r11, %r12;
    and.b32 %r12, %r2, 8; shl.b32 %r12, %r12, 21; or.b32 %r11, %r11, %r12;
    mul.lo.u32 %r12, %r11, 255;
    shl.b32 %r13, %r2, 2;
    mov.u32 %r10, s_t; add.u32 %r10, %r10, %r13; st.shared.u32 [%r10], %r11;
    mov.u32 %r10, s_m; add.u32 %r10, %r10, %r13; st.shared.u32 [%r10], %r12;
SYNC:
    bar.sync 0;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 110;
    mul.wide.u32 %rd6, %r5, %r7;
    add.u64 %rd8, %rd0, %rd6;
    and.b32 %r8, %r3, 7;
    shr.u32 %r9, %r3, 3;
    and.b32 %r14, %r8, 1; setp.ne.u32 %p4, %r14, 0;
    mul.lo.u32 %r14, %r9, 110;
    cvt.u64.u32 %rd6, %r14; add.u64 %rd8, %rd8, %rd6;
    shl.b32 %r15, %r8, 3; add.u32 %r15, %r15, 2; cvt.u64.u32 %rd11, %r15;
    add.u32 %r14, %r8, 66; cvt.u64.u32 %rd12, %r14;
    shl.b32 %r14, %r8, 2; add.u32 %r14, %r14, 74; cvt.u64.u32 %rd14, %r14;
    shr.u32 %r14, %r8, 1; add.u32 %r14, %r14, 106; cvt.u64.u32 %rd15, %r14;
    shl.b32 %r14, %r9, 5; shl.b32 %r13, %r8, 2; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r9, 8; shl.b32 %r13, %r8, 5; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    mov.u32 %r16, s_grid;
    mov.u32 %r42, s_t;
    mov.u32 %r43, s_m;
    mov.f32 %f0, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r9, %r6;
    @%p2 bra RED;
    ld.global.cs.b16 %h0, [%rd8];
    add.u64 %rd6, %rd8, %rd12; ld.global.cs.u8 %r17, [%rd6];
    add.u64 %rd6, %rd8, %rd15; ld.global.cs.u8 %r38, [%rd6];
    add.u64 %rd6, %rd8, %rd14;
    ld.global.cs.u16 %r22, [%rd6];
    ld.global.cs.u16 %r23, [%rd6+2];
    add.u64 %rd6, %rd8, %rd11;
    ld.global.cs.u16 %r18, [%rd6];
    ld.global.cs.u16 %r19, [%rd6+2];
    ld.global.cs.u16 %r20, [%rd6+4];
    ld.global.cs.u16 %r21, [%rd6+6];
    ld.global.nc.v4.u32 {%r30,%r31,%r32,%r33}, [%rd10];
    ld.global.nc.v4.u32 {%r34,%r35,%r36,%r37}, [%rd10+16];
    ld.global.nc.f32 %f3, [%rd9];
    mov.s32 %rs0, 0;
    // l = 0 (shifts 8, 7)
    and.b32 %r25, %r18, 255; shl.b32 %r29, %r17, 8; and.b32 %r29, %r29, 256; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r18, 8;   shl.b32 %r29, %r17, 7; and.b32 %r29, %r29, 256; or.b32 %r26, %r26, %r29;
    shl.b32 %r25, %r25, 2; add.u32 %r25, %r16, %r25; ld.shared.u32 %r25, [%r25];
    shl.b32 %r26, %r26, 2; add.u32 %r26, %r16, %r26; ld.shared.u32 %r26, [%r26];
    and.b32 %r24, %r22, 255;
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r31, %rs0;
    // l = 1 (shifts 6, 5)
    and.b32 %r25, %r19, 255; shl.b32 %r29, %r17, 6; and.b32 %r29, %r29, 256; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r19, 8;   shl.b32 %r29, %r17, 5; and.b32 %r29, %r29, 256; or.b32 %r26, %r26, %r29;
    shl.b32 %r25, %r25, 2; add.u32 %r25, %r16, %r25; ld.shared.u32 %r25, [%r25];
    shl.b32 %r26, %r26, 2; add.u32 %r26, %r16, %r26; ld.shared.u32 %r26, [%r26];
    shr.u32 %r24, %r22, 8;
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r32, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r33, %rs0;
    // l = 2 (shifts 4, 3)
    and.b32 %r25, %r20, 255; shl.b32 %r29, %r17, 4; and.b32 %r29, %r29, 256; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r20, 8;   shl.b32 %r29, %r17, 3; and.b32 %r29, %r29, 256; or.b32 %r26, %r26, %r29;
    shl.b32 %r25, %r25, 2; add.u32 %r25, %r16, %r25; ld.shared.u32 %r25, [%r25];
    shl.b32 %r26, %r26, 2; add.u32 %r26, %r16, %r26; ld.shared.u32 %r26, [%r26];
    and.b32 %r24, %r23, 255;
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r34, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r35, %rs0;
    // l = 3 (shifts 2, 1)
    and.b32 %r25, %r21, 255; shl.b32 %r29, %r17, 2; and.b32 %r29, %r29, 256; or.b32 %r25, %r25, %r29;
    shr.u32 %r26, %r21, 8;   shl.b32 %r29, %r17, 1; and.b32 %r29, %r29, 256; or.b32 %r26, %r26, %r29;
    shl.b32 %r25, %r25, 2; add.u32 %r25, %r16, %r25; ld.shared.u32 %r25, [%r25];
    shl.b32 %r26, %r26, 2; add.u32 %r26, %r16, %r26; ld.shared.u32 %r26, [%r26];
    shr.u32 %r24, %r23, 8;
    and.b32 %r27, %r24, 15; mul.lo.u32 %r27, %r27, 0x00204081; and.b32 %r27, %r27, 0x01010101; mul.lo.u32 %r28, %r27, 255; xor.b32 %r25, %r25, %r28; add.u32 %r25, %r25, %r27;
    shr.u32 %r24, %r24, 4;  mul.lo.u32 %r24, %r24, 0x00204081; and.b32 %r24, %r24, 0x01010101; mul.lo.u32 %r28, %r24, 255; xor.b32 %r26, %r26, %r28; add.u32 %r26, %r26, %r24;
    dp4a.s32.s32 %rs0, %r25, %r36, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r37, %rs0;
    and.b32 %r39, %r38, 15; shr.u32 %r40, %r38, 4; selp.u32 %r39, %r40, %r39, %p4;
    shl.b32 %r39, %r39, 1; or.b32 %r39, %r39, 1;
    mul.lo.s32 %rs0, %rs0, %r39;
    cvt.f32.f16 %f1, %h0;
    mul.f32 %f1, %f1, %f3;
    cvt.rn.f32.s32 %f4, %rs0;
    fma.rn.f32 %f0, %f1, %f4, %f0;
    add.u64 %rd8, %rd8, 440;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r9, %r9, 4;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd13, %r5, 4; add.u64 %rd13, %rd3, %rd13;
    st.global.f32 [%rd13], %f0;
DONE:
    ret;
}


.visible .entry gemv_iq4_xs_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_kvals,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 2 rows/warp (16 rows/CTA), shared kvals, single u32 qs load (136B block is 8B aligned), ld.global.cs on W.
    .shared .align 4 .u8 s_kv[16];
    .reg .pred %p<5>;
    .reg .u32 %r<44>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<10>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u64 %rd4, [p_kvals];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    setp.lt.u32 %p1, %r2, 16;
    @!%p1 bra SYNC;
    cvt.u64.u32 %rd6, %r2; add.u64 %rd6, %rd4, %rd6; ld.global.nc.u8 %r11, [%rd6];
    mov.u32 %r10, s_kv; add.u32 %r10, %r10, %r2; st.shared.u8 [%r10], %r11;
SYNC:
    bar.sync 0;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    shl.b32 %r5, %r5, 1;          // row_a
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    add.u32 %r4, %r5, 1;          // row_b
    setp.lt.u32 %p1, %r4, %r0;    // has_b
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 136;
    mul.wide.u32 %rd6, %r5, %r7;
    add.u64 %rd8, %rd0, %rd6;     // blk_a
    cvt.u64.u32 %rd6, %r7;
    add.u64 %rd14, %rd8, %rd6;    // blk_b
    shr.u32 %r8, %r3, 2;          // ib 0..7
    and.b32 %r9, %r3, 3;          // k 0..3
    shl.b32 %r12, %r8, 1;         // 2*ib
    and.b32 %r23, %r8, 1; setp.ne.u32 %p3, %r23, 0;
    mul.wide.u32 %rd9, %r8, 4; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r8, 5; shl.b32 %r15, %r9, 2; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    shr.u32 %r13, %r8, 1; add.u32 %r13, %r13, 4; // scales_l off
    shl.b32 %r14, %r8, 4; add.u32 %r14, %r14, %r15; add.u32 %r14, %r14, 8; // qs off (4B aligned!)
    mov.u32 %r16, s_kv;
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r18, 0;
BLK_LOOP:
    setp.ge.u32 %p2, %r18, %r6;
    @%p2 bra RED;
    cvt.u64.u32 %rd11, %r13;
    cvt.u64.u32 %rd15, %r14;
    ld.global.cs.b16 %h0, [%rd8];
    ld.global.cs.u16 %r19, [%rd8+2];
    add.u64 %rd12, %rd8, %rd11; ld.global.cs.u8 %r20, [%rd12];
    add.u64 %rd16, %rd8, %rd15; ld.global.cs.u32 %r24, [%rd16];
    @%p1 ld.global.cs.b16 %h1, [%rd14];
    @%p1 ld.global.cs.u16 %r32, [%rd14+2];
    @%p1 add.u64 %rd12, %rd14, %rd11;
    @%p1 ld.global.cs.u8 %r33, [%rd12];
    @%p1 add.u64 %rd16, %rd14, %rd15;
    @%p1 ld.global.cs.u32 %r34, [%rd16];
    ld.global.nc.u32 %r30, [%rd10];
    ld.global.nc.u32 %r31, [%rd10+16];
    ld.global.nc.f32 %f3, [%rd9];
    // Row A
    cvt.f32.f16 %f2, %h0;
    and.b32 %r21, %r20, 15; shr.u32 %r22, %r20, 4;
    selp.u32 %r21, %r22, %r21, %p3;
    shr.u32 %r19, %r19, %r12; and.b32 %r19, %r19, 3; shl.b32 %r19, %r19, 4;
    or.b32 %r21, %r21, %r19;
    sub.s32 %rs0, %r21, 32;
    cvt.rn.f32.s32 %f4, %rs0; mul.f32 %f4, %f4, %f2;
    and.b32 %r26, %r24, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r28, [%r26];
    shr.u32 %r26, %r24, 8;  and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 8;  or.b32 %r28, %r28, %r27;
    shr.u32 %r26, %r24, 16; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 16; or.b32 %r28, %r28, %r27;
    shr.u32 %r26, %r24, 24; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 24; or.b32 %r28, %r28, %r27;
    shr.u32 %r26, %r24, 4;  and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r29, [%r26];
    shr.u32 %r26, %r24, 12; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 8;  or.b32 %r29, %r29, %r27;
    shr.u32 %r26, %r24, 20; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 16; or.b32 %r29, %r29, %r27;
    shr.u32 %r26, %r24, 28; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 24; or.b32 %r29, %r29, %r27;
    dp4a.s32.s32 %rs1, %r28, %r30, 0;
    dp4a.s32.s32 %rs1, %r29, %r31, %rs1;
    cvt.rn.f32.s32 %f5, %rs1;
    mul.f32 %f4, %f4, %f3;
    fma.rn.f32 %f0, %f4, %f5, %f0;
    // Row B
    @!%p1 bra NEXT_BLK;
    cvt.f32.f16 %f2, %h1;
    and.b32 %r35, %r33, 15; shr.u32 %r36, %r33, 4;
    selp.u32 %r35, %r36, %r35, %p3;
    shr.u32 %r32, %r32, %r12; and.b32 %r32, %r32, 3; shl.b32 %r32, %r32, 4;
    or.b32 %r35, %r35, %r32;
    sub.s32 %rs2, %r35, 32;
    cvt.rn.f32.s32 %f4, %rs2; mul.f32 %f4, %f4, %f2;
    and.b32 %r37, %r34, 15; add.u32 %r37, %r16, %r37; ld.shared.u8 %r38, [%r37];
    shr.u32 %r37, %r34, 8;  and.b32 %r37, %r37, 15; add.u32 %r37, %r16, %r37; ld.shared.u8 %r40, [%r37]; shl.b32 %r40, %r40, 8;  or.b32 %r38, %r38, %r40;
    shr.u32 %r37, %r34, 16; and.b32 %r37, %r37, 15; add.u32 %r37, %r16, %r37; ld.shared.u8 %r40, [%r37]; shl.b32 %r40, %r40, 16; or.b32 %r38, %r38, %r40;
    shr.u32 %r37, %r34, 24; and.b32 %r37, %r37, 15; add.u32 %r37, %r16, %r37; ld.shared.u8 %r40, [%r37]; shl.b32 %r40, %r40, 24; or.b32 %r38, %r38, %r40;
    shr.u32 %r37, %r34, 4;  and.b32 %r37, %r37, 15; add.u32 %r37, %r16, %r37; ld.shared.u8 %r39, [%r37];
    shr.u32 %r37, %r34, 12; and.b32 %r37, %r37, 15; add.u32 %r37, %r16, %r37; ld.shared.u8 %r40, [%r37]; shl.b32 %r40, %r40, 8;  or.b32 %r39, %r39, %r40;
    shr.u32 %r37, %r34, 20; and.b32 %r37, %r37, 15; add.u32 %r37, %r16, %r37; ld.shared.u8 %r40, [%r37]; shl.b32 %r40, %r40, 16; or.b32 %r39, %r39, %r40;
    shr.u32 %r37, %r34, 28; add.u32 %r37, %r16, %r37; ld.shared.u8 %r40, [%r37]; shl.b32 %r40, %r40, 24; or.b32 %r39, %r39, %r40;
    dp4a.s32.s32 %rs3, %r38, %r30, 0;
    dp4a.s32.s32 %rs3, %r39, %r31, %rs3;
    cvt.rn.f32.s32 %f5, %rs3;
    mul.f32 %f4, %f4, %f3;
    fma.rn.f32 %f1, %f4, %f5, %f1;
NEXT_BLK:
    add.u64 %rd8, %rd8, 136;
    add.u64 %rd14, %rd14, 136;
    add.u64 %rd9, %rd9, 32;
    add.u64 %rd10, %rd10, 256;
    add.u32 %r18, %r18, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f6, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f7, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f7;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd13, %r5, 4; add.u64 %rd13, %rd3, %rd13;
    st.global.f32 [%rd13], %f0;
    @%p1 st.global.f32 [%rd13+4], %f1;
DONE:
    ret;
}

.visible .entry gemv_q5_k_1r_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // Small-row variant: 1 row/warp, 4 warps/CTA (128 threads -> 64 CTAs for rows=256 on 48 SMs!).
    .reg .pred %p<5>;
    .reg .u32 %r<34>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<12>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 176;
    mul.wide.u32 %rd4, %r5, %r7;
    add.u64 %rd5, %rd0, %rd4;
    shr.u32 %r8, %r3, 3;
    and.b32 %r9, %r3, 7;
    shl.b32 %r10, %r8, 1;
    shl.b32 %r11, %r8, 5;
    shl.b32 %r12, %r9, 2;
    add.u32 %r13, %r11, %r12;
    shl.b32 %r14, %r8, 6;
    add.u32 %r14, %r14, %r12;
    mul.wide.u32 %rd6, %r10, 4; add.u64 %rd6, %rd1, %rd6;
    cvt.u64.u32 %rd7, %r14; add.u64 %rd7, %rd2, %rd7;
    add.u32 %r32, %r10, 1;
    setp.lt.u32 %p2, %r10, 4;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r15, 0;
BLK_LOOP:
    setp.ge.u32 %p1, %r15, %r6;
    @%p1 bra RED;
    ld.global.cs.b16 %h0, [%rd5];
    ld.global.cs.b16 %h1, [%rd5+2];
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;
    @%p2 bra SC_LO;
    add.u32 %r16, %r10, 8; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u8 %r17, [%rd8];
    ld.global.cs.u8 %r18, [%rd8+1];
    cvt.u64.u32 %rd8, %r10; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u8 %r19, [%rd8];
    ld.global.cs.u8 %r20, [%rd8+1];
    ld.global.cs.u8 %r21, [%rd8+4];
    ld.global.cs.u8 %r22, [%rd8+5];
    and.b32 %r23, %r17, 15; shr.u32 %r24, %r19, 6; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24;
    shr.u32 %r25, %r17, 4;  shr.u32 %r24, %r21, 6; shl.b32 %r24, %r24, 4; or.b32 %r25, %r25, %r24;
    and.b32 %r26, %r18, 15; shr.u32 %r24, %r20, 6; shl.b32 %r24, %r24, 4; or.b32 %r26, %r26, %r24;
    shr.u32 %r27, %r18, 4;  shr.u32 %r24, %r22, 6; shl.b32 %r24, %r24, 4; or.b32 %r27, %r27, %r24;
    bra SC_DONE;
SC_LO:
    add.u32 %r16, %r10, 4; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u8 %r23, [%rd8];   and.b32 %r23, %r23, 63;
    ld.global.cs.u8 %r26, [%rd8+1]; and.b32 %r26, %r26, 63;
    ld.global.cs.u8 %r25, [%rd8+4]; and.b32 %r25, %r25, 63;
    ld.global.cs.u8 %r27, [%rd8+5]; and.b32 %r27, %r27, 63;
SC_DONE:
    cvt.rn.f32.u32 %f3, %r23; mul.f32 %f3, %f3, %f1;
    cvt.rn.f32.u32 %f4, %r25; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r26; mul.f32 %f5, %f5, %f1;
    cvt.rn.f32.u32 %f6, %r27; mul.f32 %f6, %f6, %f2;
    add.u32 %r16, %r13, 48; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u32 %r28, [%rd8];
    add.u32 %r16, %r12, 16; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u32 %r29, [%rd8];
    and.b32 %r30, %r28, 0x0F0F0F0F;
    shr.u32 %r31, %r29, %r10; and.b32 %r31, %r31, 0x01010101; shl.b32 %r31, %r31, 4;
    or.b32 %r30, %r30, %r31;
    shr.u32 %r31, %r28, 4; and.b32 %r31, %r31, 0x0F0F0F0F;
    shr.u32 %r33, %r29, %r32; and.b32 %r33, %r33, 0x01010101; shl.b32 %r33, %r33, 4;
    or.b32 %r31, %r31, %r33;
    ld.global.nc.u32 %r17, [%rd7];
    ld.global.nc.u32 %r18, [%rd7+32];
    ld.global.nc.f32 %f7, [%rd6];
    ld.global.nc.f32 %f8, [%rd6+4];
    dp4a.s32.s32 %rs0, %r30, %r17, 0;
    dp4a.s32.s32 %rs1, 0x01010101, %r17, 0;
    cvt.rn.f32.s32 %f9, %rs0;
    cvt.rn.f32.s32 %f10, %rs1;
    mul.f32 %f9, %f9, %f3;
    neg.f32 %f10, %f10;
    fma.rn.f32 %f9, %f10, %f4, %f9;
    fma.rn.f32 %f0, %f9, %f7, %f0;
    dp4a.s32.s32 %rs2, %r31, %r18, 0;
    dp4a.s32.s32 %rs3, 0x01010101, %r18, 0;
    cvt.rn.f32.s32 %f9, %rs2;
    cvt.rn.f32.s32 %f10, %rs3;
    mul.f32 %f9, %f9, %f5;
    neg.f32 %f10, %f10;
    fma.rn.f32 %f9, %f10, %f6, %f9;
    fma.rn.f32 %f0, %f9, %f8, %f0;
    add.u64 %rd5, %rd5, 176;
    add.u64 %rd6, %rd6, 32;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r15, %r15, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f11, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f11;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd10, %r5, 4; add.u64 %rd10, %rd3, %rd10;
    st.global.f32 [%rd10], %f0;
DONE:
    ret;
}

.visible .entry gemv_iq4_xs_1r_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_kvals,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // Small-row variant: 1 row/warp, 4 warps/CTA (128 threads -> 64 CTAs for rows=256 on 48 SMs!).
    .shared .align 4 .u8 s_kv[16];
    .reg .pred %p<5>;
    .reg .u32 %r<34>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<6>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u64 %rd4, [p_kvals];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    setp.lt.u32 %p1, %r2, 16;
    @!%p1 bra SYNC;
    cvt.u64.u32 %rd6, %r2; add.u64 %rd6, %rd4, %rd6; ld.global.nc.u8 %r11, [%rd6];
    mov.u32 %r10, s_kv; add.u32 %r10, %r10, %r2; st.shared.u8 [%r10], %r11;
SYNC:
    bar.sync 0;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 136;
    mul.wide.u32 %rd6, %r5, %r7;
    add.u64 %rd8, %rd0, %rd6;
    shr.u32 %r8, %r3, 2;
    and.b32 %r9, %r3, 3;
    shl.b32 %r12, %r8, 1;
    and.b32 %r23, %r8, 1; setp.ne.u32 %p3, %r23, 0;
    mul.wide.u32 %rd9, %r8, 4; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r8, 5; shl.b32 %r15, %r9, 2; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    shr.u32 %r13, %r8, 1; add.u32 %r13, %r13, 4;
    shl.b32 %r14, %r8, 4; add.u32 %r14, %r14, %r15; add.u32 %r14, %r14, 8;
    mov.u32 %r16, s_kv;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r18, 0;
BLK_LOOP:
    setp.ge.u32 %p2, %r18, %r6;
    @%p2 bra RED;
    ld.global.cs.b16 %h0, [%rd8];
    cvt.f32.f16 %f1, %h0;
    ld.global.cs.u16 %r19, [%rd8+2];
    cvt.u64.u32 %rd11, %r13; add.u64 %rd11, %rd8, %rd11; ld.global.cs.u8 %r20, [%rd11];
    and.b32 %r21, %r20, 15; shr.u32 %r22, %r20, 4;
    selp.u32 %r21, %r22, %r21, %p3;
    shr.u32 %r19, %r19, %r12; and.b32 %r19, %r19, 3; shl.b32 %r19, %r19, 4;
    or.b32 %r21, %r21, %r19;
    sub.s32 %rs0, %r21, 32;
    cvt.rn.f32.s32 %f2, %rs0; mul.f32 %f2, %f2, %f1;
    cvt.u64.u32 %rd11, %r14; add.u64 %rd11, %rd8, %rd11;
    ld.global.cs.u32 %r24, [%rd11];
    and.b32 %r26, %r24, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r28, [%r26];
    shr.u32 %r26, %r24, 8;  and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 8;  or.b32 %r28, %r28, %r27;
    shr.u32 %r26, %r24, 16; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 16; or.b32 %r28, %r28, %r27;
    shr.u32 %r26, %r24, 24; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 24; or.b32 %r28, %r28, %r27;
    shr.u32 %r26, %r24, 4;  and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r29, [%r26];
    shr.u32 %r26, %r24, 12; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 8;  or.b32 %r29, %r29, %r27;
    shr.u32 %r26, %r24, 20; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 16; or.b32 %r29, %r29, %r27;
    shr.u32 %r26, %r24, 28; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 24; or.b32 %r29, %r29, %r27;
    ld.global.nc.u32 %r30, [%rd10];
    ld.global.nc.u32 %r31, [%rd10+16];
    ld.global.nc.f32 %f3, [%rd9];
    dp4a.s32.s32 %rs1, %r28, %r30, 0;
    dp4a.s32.s32 %rs1, %r29, %r31, %rs1;
    cvt.rn.f32.s32 %f4, %rs1;
    mul.f32 %f2, %f2, %f3;
    fma.rn.f32 %f0, %f2, %f4, %f0;
    add.u64 %rd8, %rd8, 136;
    add.u64 %rd9, %rd9, 32;
    add.u64 %rd10, %rd10, 256;
    add.u32 %r18, %r18, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra DONE;
    mul.wide.u32 %rd13, %r5, 4; add.u64 %rd13, %rd3, %rd13;
    st.global.f32 [%rd13], %f0;
DONE:
    ret;
}


.visible .entry gemv_q5_k_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // 2 rows/warp (16 rows/CTA), reuses x_q8 and sum(x) across both rows, ld.global.cs on W.
    // 256 elems / 176 bytes (16B aligned): d(2), dmin(2), scales(12), qh(32), qs(128).
    .reg .pred %p<5>;
    .reg .u32 %r<42>;
    .reg .s32 %rs<6>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h<4>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    shl.b32 %r5, %r5, 1;          // row_a
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    add.u32 %r4, %r5, 1;          // row_b
    setp.lt.u32 %p1, %r4, %r0;    // has_b
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 176;
    mul.wide.u32 %rd4, %r5, %r7;
    add.u64 %rd5, %rd0, %rd4;     // blk_a
    cvt.u64.u32 %rd4, %r7;
    add.u64 %rd11, %rd5, %rd4;    // blk_b
    shr.u32 %r8, %r3, 3;          // chunk 0..3
    and.b32 %r9, %r3, 7;          // sub 0..7
    shl.b32 %r10, %r8, 1;         // is0 = chunk * 2 (0,2,4,6)
    shl.b32 %r11, %r8, 5;
    shl.b32 %r12, %r9, 2;
    add.u32 %r13, %r11, %r12;     // qs off in [48..176]
    add.u32 %r33, %r13, 48;       // qs byte off
    add.u32 %r34, %r12, 16;       // qh byte off
    shl.b32 %r14, %r8, 6;
    add.u32 %r14, %r14, %r12;     // x off lo
    mul.wide.u32 %rd6, %r10, 4; add.u64 %rd6, %rd1, %rd6; // xs_lo ptr
    cvt.u64.u32 %rd7, %r14; add.u64 %rd7, %rd2, %rd7;     // xv_lo ptr
    add.u32 %r32, %r10, 1;        // sh_hi = is0 + 1
    setp.lt.u32 %p2, %r10, 4;
    mov.f32 %f0, 0f00000000;      // acc_a
    mov.f32 %f1, 0f00000000;      // acc_b
    mov.u32 %r15, 0;
BLK_LOOP:
    setp.ge.u32 %p3, %r15, %r6;
    @%p3 bra RED;
    // Load x_q8 and compute sum(x_lo), sum(x_hi) ONCE for both rows!
    ld.global.nc.u32 %r17, [%rd7];
    ld.global.nc.u32 %r18, [%rd7+32];
    ld.global.nc.f32 %f8, [%rd6];
    ld.global.nc.f32 %f9, [%rd6+4];
    dp4a.s32.s32 %rs4, 0x01010101, %r17, 0;
    dp4a.s32.s32 %rs5, 0x01010101, %r18, 0;
    cvt.rn.f32.s32 %f10, %rs4;
    cvt.rn.f32.s32 %f11, %rs5;
    neg.f32 %f10, %f10;
    neg.f32 %f11, %f11;
    // Issue Row A + Row B qs/qh/d/dmin loads together
    cvt.u64.u32 %rd12, %r33;
    cvt.u64.u32 %rd13, %r34;
    ld.global.cs.b16 %h0, [%rd5];
    ld.global.cs.b16 %h1, [%rd5+2];
    add.u64 %rd8, %rd5, %rd12; ld.global.cs.u32 %r28, [%rd8];
    add.u64 %rd8, %rd5, %rd13; ld.global.cs.u32 %r29, [%rd8];
    @%p1 ld.global.cs.b16 %h2, [%rd11];
    @%p1 ld.global.cs.b16 %h3, [%rd11+2];
    @%p1 add.u64 %rd8, %rd11, %rd12;
    @%p1 ld.global.cs.u32 %r35, [%rd8];
    @%p1 add.u64 %rd8, %rd11, %rd13;
    @%p1 ld.global.cs.u32 %r36, [%rd8];
    // Row A scales
    cvt.f32.f16 %f2, %h0;
    cvt.f32.f16 %f3, %h1;
    @%p2 bra SC_LO_A;
    add.u32 %r16, %r10, 8; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u8 %r19, [%rd8];
    ld.global.cs.u8 %r20, [%rd8+1];
    cvt.u64.u32 %rd8, %r10; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u8 %r21, [%rd8];
    ld.global.cs.u8 %r22, [%rd8+1];
    ld.global.cs.u8 %r23, [%rd8+4];
    ld.global.cs.u8 %r24, [%rd8+5];
    and.b32 %r25, %r19, 15; shr.u32 %r26, %r21, 6; shl.b32 %r26, %r26, 4; or.b32 %r25, %r25, %r26;
    shr.u32 %r27, %r19, 4;  shr.u32 %r26, %r23, 6; shl.b32 %r26, %r26, 4; or.b32 %r27, %r27, %r26;
    and.b32 %r30, %r20, 15; shr.u32 %r26, %r22, 6; shl.b32 %r26, %r26, 4; or.b32 %r30, %r30, %r26;
    shr.u32 %r31, %r20, 4;  shr.u32 %r26, %r24, 6; shl.b32 %r26, %r26, 4; or.b32 %r31, %r31, %r26;
    bra SC_DONE_A;
SC_LO_A:
    add.u32 %r16, %r10, 4; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u8 %r25, [%rd8];   and.b32 %r25, %r25, 63;
    ld.global.cs.u8 %r30, [%rd8+1]; and.b32 %r30, %r30, 63;
    ld.global.cs.u8 %r27, [%rd8+4]; and.b32 %r27, %r27, 63;
    ld.global.cs.u8 %r31, [%rd8+5]; and.b32 %r31, %r31, 63;
SC_DONE_A:
    cvt.rn.f32.u32 %f4, %r25; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r27; mul.f32 %f5, %f5, %f3;
    cvt.rn.f32.u32 %f6, %r30; mul.f32 %f6, %f6, %f2;
    cvt.rn.f32.u32 %f7, %r31; mul.f32 %f7, %f7, %f3;
    and.b32 %r37, %r28, 0x0F0F0F0F;
    shr.u32 %r38, %r29, %r10; and.b32 %r38, %r38, 0x01010101; shl.b32 %r38, %r38, 4;
    or.b32 %r37, %r37, %r38;
    shr.u32 %r39, %r28, 4; and.b32 %r39, %r39, 0x0F0F0F0F;
    shr.u32 %r40, %r29, %r32; and.b32 %r40, %r40, 0x01010101; shl.b32 %r40, %r40, 4;
    or.b32 %r39, %r39, %r40;
    dp4a.s32.s32 %rs0, %r37, %r17, 0;
    dp4a.s32.s32 %rs1, %r39, %r18, 0;
    cvt.rn.f32.s32 %f12, %rs0; mul.f32 %f12, %f12, %f4;
    fma.rn.f32 %f12, %f10, %f5, %f12;
    fma.rn.f32 %f0, %f12, %f8, %f0;
    cvt.rn.f32.s32 %f13, %rs1; mul.f32 %f13, %f13, %f6;
    fma.rn.f32 %f13, %f11, %f7, %f13;
    fma.rn.f32 %f0, %f13, %f9, %f0;
    // Row B
    @!%p1 bra NEXT_BLK;
    cvt.f32.f16 %f2, %h2;
    cvt.f32.f16 %f3, %h3;
    @%p2 bra SC_LO_B;
    add.u32 %r16, %r10, 8; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd11, %rd8;
    ld.global.cs.u8 %r19, [%rd8];
    ld.global.cs.u8 %r20, [%rd8+1];
    cvt.u64.u32 %rd8, %r10; add.u64 %rd8, %rd11, %rd8;
    ld.global.cs.u8 %r21, [%rd8];
    ld.global.cs.u8 %r22, [%rd8+1];
    ld.global.cs.u8 %r23, [%rd8+4];
    ld.global.cs.u8 %r24, [%rd8+5];
    and.b32 %r25, %r19, 15; shr.u32 %r26, %r21, 6; shl.b32 %r26, %r26, 4; or.b32 %r25, %r25, %r26;
    shr.u32 %r27, %r19, 4;  shr.u32 %r26, %r23, 6; shl.b32 %r26, %r26, 4; or.b32 %r27, %r27, %r26;
    and.b32 %r30, %r20, 15; shr.u32 %r26, %r22, 6; shl.b32 %r26, %r26, 4; or.b32 %r30, %r30, %r26;
    shr.u32 %r31, %r20, 4;  shr.u32 %r26, %r24, 6; shl.b32 %r26, %r26, 4; or.b32 %r31, %r31, %r26;
    bra SC_DONE_B;
SC_LO_B:
    add.u32 %r16, %r10, 4; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd11, %rd8;
    ld.global.cs.u8 %r25, [%rd8];   and.b32 %r25, %r25, 63;
    ld.global.cs.u8 %r30, [%rd8+1]; and.b32 %r30, %r30, 63;
    ld.global.cs.u8 %r27, [%rd8+4]; and.b32 %r27, %r27, 63;
    ld.global.cs.u8 %r31, [%rd8+5]; and.b32 %r31, %r31, 63;
SC_DONE_B:
    cvt.rn.f32.u32 %f4, %r25; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r27; mul.f32 %f5, %f5, %f3;
    cvt.rn.f32.u32 %f6, %r30; mul.f32 %f6, %f6, %f2;
    cvt.rn.f32.u32 %f7, %r31; mul.f32 %f7, %f7, %f3;
    and.b32 %r37, %r35, 0x0F0F0F0F;
    shr.u32 %r38, %r36, %r10; and.b32 %r38, %r38, 0x01010101; shl.b32 %r38, %r38, 4;
    or.b32 %r37, %r37, %r38;
    shr.u32 %r39, %r35, 4; and.b32 %r39, %r39, 0x0F0F0F0F;
    shr.u32 %r40, %r36, %r32; and.b32 %r40, %r40, 0x01010101; shl.b32 %r40, %r40, 4;
    or.b32 %r39, %r39, %r40;
    dp4a.s32.s32 %rs2, %r37, %r17, 0;
    dp4a.s32.s32 %rs3, %r39, %r18, 0;
    cvt.rn.f32.s32 %f12, %rs2; mul.f32 %f12, %f12, %f4;
    fma.rn.f32 %f12, %f10, %f5, %f12;
    fma.rn.f32 %f1, %f12, %f8, %f1;
    cvt.rn.f32.s32 %f13, %rs3; mul.f32 %f13, %f13, %f6;
    fma.rn.f32 %f13, %f11, %f7, %f13;
    fma.rn.f32 %f1, %f13, %f9, %f1;
NEXT_BLK:
    add.u64 %rd5, %rd5, 176;
    add.u64 %rd11, %rd11, 176;
    add.u64 %rd6, %rd6, 32;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r15, %r15, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f14, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f15, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f15;
    setp.eq.u32 %p4, %r3, 0;
    @!%p4 bra DONE;
    mul.wide.u32 %rd10, %r5, 4; add.u64 %rd10, %rd3, %rd10;
    st.global.f32 [%rd10], %f0;
    @%p1 st.global.f32 [%rd10+4], %f1;
DONE:
    ret;
}
"#;

pub struct GpuKernels<'a> {
    ctx: &'a CudaContext,
    _module: PtxModule<'a>,
    _iq2_grid: GpuBuf<'a>,
    _iq2xs_grid: GpuBuf<'a>,
    _iq2s_grid: GpuBuf<'a>,
    _iq3xxs_grid: GpuBuf<'a>,
    _iq3s_grid: GpuBuf<'a>,
    _iq4nl_vals: GpuBuf<'a>,
    _ksigns: GpuBuf<'a>,
    _q8_scales: GpuBuf<'a>,
    _q8_vals: GpuBuf<'a>,
    k_quant_q8_32_f32: KernelFn,
    k_zero_f32: KernelFn,
    k_scale_softcap_f32: KernelFn,
    k_gdp_gates_f32: KernelFn,
    k_copy_f32: KernelFn,
    k_copy_v4_f32: KernelFn,
    k_add_f32: KernelFn,
    k_axpy_f32: KernelFn,
    k_mul_f32: KernelFn,
    k_scale_f32: KernelFn,
    k_silu_mul_f32: KernelFn,
    k_silu_mul_clamp_f32: KernelFn,
    k_sigmoid_mul_f32: KernelFn,
    k_relu_sqr_f32: KernelFn,
    k_relu_sqr_clamp_f32: KernelFn,
    k_hc_read_f32: KernelFn,
    k_hc_write_f32: KernelFn,
    k_argmax_f32: KernelFn,
    k_repeat_penalty_f32: KernelFn,
    k_rmsnorm_f32: KernelFn,
    k_rmsnorm_add_f32: KernelFn,
    k_rmsnorm_add_norm_q8_32_f32: KernelFn,
    k_rmsnorm_quant_q8_32_f32: KernelFn,
    k_silu_mul_quant_q8_32_f32: KernelFn,
    k_sigmoid_mul_quant_q8_32_f32: KernelFn,
    k_qkv_norm_rope_kv_dpos_f32: KernelFn,
    k_l2norm_heads_f32: KernelFn,
    k_rope_f32: KernelFn,
    k_rope_dpos_f32: KernelFn,
    k_kv_store_f16: KernelFn,
    k_kv_store_dpos_f16: KernelFn,
    k_kv_store_q8_0: KernelFn,
    k_kv_store_dpos_q8_0: KernelFn,
    k_kv_store_q4_0: KernelFn,
    k_kv_store_dpos_q4_0: KernelFn,
    k_attn_decode_f16: KernelFn,
    k_attn_decode_dpos_f16: KernelFn,
    k_attn_decode_q8_0: KernelFn,
    k_attn_decode_dpos_q8_0: KernelFn,
    k_attn_decode_q4_0: KernelFn,
    k_attn_decode_dpos_q4_0: KernelFn,
    k_conv1d_silu_step_f32: KernelFn,
    k_gdn_step_f32: KernelFn,
    k_gdn_gated_rms_silu_f32: KernelFn,
    k_gdn_gated_rms_sigmoid_f32: KernelFn,
    k_kda_gate_f32: KernelFn,
    k_kda_step_f32: KernelFn,
    k_indexer_store_f32: KernelFn,
    k_indexer_pool_f32: KernelFn,
    k_mla_rope_trailing_f32: KernelFn,
    k_mla_extract_nope_f32: KernelFn,
    k_mla_build_q_eff_f32: KernelFn,
    k_mla_store_cache_f32: KernelFn,
    k_mla_head_gate_f32: KernelFn,
    k_mla_q_absorb_f32: KernelFn,
    k_mla_v_up_f32: KernelFn,
    k_mla_attn_decode_f32: KernelFn,
    k_gemv_f32: KernelFn,
    k_gemv_f16: KernelFn,
    k_gemv_bf16: KernelFn,
    k_gemv_q4_0: KernelFn,
    k_gemv_iq4_nl: KernelFn,
    k_gemv_q8_0: KernelFn,
    k_gemv_q2_k: KernelFn,
    k_gemv_q4_k: KernelFn,
    k_gemv_q5_k: KernelFn,
    k_gemv_q6_k: KernelFn,
    k_gemv_iq2_xxs: KernelFn,
    k_gemv_iq2_xs: KernelFn,
    k_gemv_iq2_s: KernelFn,
    k_gemv_iq3_xxs: KernelFn,
    k_gemv_iq3_s: KernelFn,
    k_gemv_iq4_xs: KernelFn,
    k_gemv_iq2_xxs_dp4a: KernelFn,
    k_gemv_iq2_xs_dp4a: KernelFn,
    k_gemv_iq2_s_dp4a: KernelFn,
    k_gemv_iq3_xxs_dp4a: KernelFn,
    k_gemv_iq3_s_dp4a: KernelFn,
    k_gemv_iq4_xs_dp4a: KernelFn,
    k_gemv_iq4_xs_1r_dp4a: KernelFn,
    k_gemv_q5_k_dp4a: KernelFn,
    k_gemv_q5_k_1r_dp4a: KernelFn,
    k_gemv_q4_k_dp4a: KernelFn,
    k_gemv_q4_k_1r_dp4a: KernelFn,
    k_gemv_q6_k_dp4a: KernelFn,
    k_gemv_q6_k_1r_dp4a: KernelFn,
    k_gemv_q2_k_dp4a: KernelFn,
    k_gemv_q8_0_dp4a: KernelFn,
    k_gemv_q4_0_dp4a: KernelFn,
    // Phase 2 batched multi-token prefill / verify kernels (25)
    k_quant_q8_32_batch_f32: KernelFn,
    k_rmsnorm_quant_q8_32_batch_f32: KernelFn,
    k_rmsnorm_add_batch_f32: KernelFn,
    k_rmsnorm_add_norm_q8_32_batch_f32: KernelFn,
    k_silu_mul_quant_q8_32_batch_f32: KernelFn,
    k_sigmoid_mul_quant_q8_32_batch_f32: KernelFn,
    k_rope_batch_f32: KernelFn,
    k_kv_store_batch_f16: KernelFn,
    k_kv_store_batch_q8_0: KernelFn,
    k_kv_store_batch_q4_0: KernelFn,
    k_attn_prefill_batch_f16: KernelFn,
    k_attn_prefill_batch_q8_0: KernelFn,
    k_attn_prefill_batch_q4_0: KernelFn,
    k_gemm_q4_k_dp4a: KernelFn,
    k_gemm_q5_k_dp4a: KernelFn,
    k_gemm_q6_k_dp4a: KernelFn,
    k_gemm_q2_k_dp4a: KernelFn,
    k_gemm_q8_0_dp4a: KernelFn,
    k_gemm_q4_0_dp4a: KernelFn,
    k_gemm_iq4_xs_dp4a: KernelFn,
    k_gemm_iq2_xxs_dp4a: KernelFn,
    k_gemm_iq2_xs_dp4a: KernelFn,
    k_gemm_iq2_s_dp4a: KernelFn,
    k_gemm_iq3_xxs_dp4a: KernelFn,
    k_gemm_iq3_s_dp4a: KernelFn,
    // Barrier-free register-only Flash-Decoding hd=128 kernels (9)
    k_flash_attn_decode_f16_hd128: KernelFn,
    k_flash_attn_decode_dpos_f16_hd128: KernelFn,
    k_flash_attn_prefill_batch_f16_hd128: KernelFn,
    k_flash_attn_decode_q8_0_hd128: KernelFn,
    k_flash_attn_decode_dpos_q8_0_hd128: KernelFn,
    k_flash_attn_prefill_batch_q8_0_hd128: KernelFn,
    k_flash_attn_decode_q4_0_hd128: KernelFn,
    k_flash_attn_decode_dpos_q4_0_hd128: KernelFn,
    k_flash_attn_prefill_batch_q4_0_hd128: KernelFn,
    // Blackwell sm_120 Tensor Core INT8 MMQ kernels (mma.sync.m16n8k32, 12)
    use_tc: bool,
    k_mmq_q8_0_tc: KernelFn,
    k_mmq_q4_0_tc: KernelFn,
    k_mmq_q4_k_tc: KernelFn,
    k_mmq_q5_k_tc: KernelFn,
    k_mmq_q6_k_tc: KernelFn,
    k_mmq_q2_k_tc: KernelFn,
    k_mmq_iq4_xs_tc: KernelFn,
    k_mmq_iq2_xxs_tc: KernelFn,
    k_mmq_iq2_xs_tc: KernelFn,
    k_mmq_iq2_s_tc: KernelFn,
    k_mmq_iq3_xxs_tc: KernelFn,
    k_mmq_iq3_s_tc: KernelFn,
}

impl<'a> GpuKernels<'a> {
    pub fn compile(ctx: &'a CudaContext) -> Result<Self, String> {
        let ptx = build_ptx_source(ctx.info.sm_major, ctx.info.sm_minor);
        let module = ctx.load_ptx(&ptx)?;
        let upload_u64 = |tbl: &[u64]| -> Result<GpuBuf<'a>, String> {
            let b = unsafe { std::slice::from_raw_parts(tbl.as_ptr() as *const u8, tbl.len() * 8) };
            ctx.upload_bytes(b)
        };
        let upload_u32 = |tbl: &[u32]| -> Result<GpuBuf<'a>, String> {
            let b = unsafe { std::slice::from_raw_parts(tbl.as_ptr() as *const u8, tbl.len() * 4) };
            ctx.upload_bytes(b)
        };
        let iq2_grid = upload_u64(&IQ2XXS_GRID)?;
        let iq2xs_grid = upload_u64(&IQ2XS_GRID)?;
        let iq2s_grid = upload_u64(&IQ2S_GRID)?;
        let iq3xxs_grid = upload_u32(&IQ3XXS_GRID)?;
        let iq3s_grid = upload_u32(&IQ3S_GRID)?;
        let iq4nl_bytes: Vec<u8> = KVALUES_IQ4NL.iter().map(|&v| v as u8).collect();
        let iq4nl_vals = ctx.upload_bytes(&iq4nl_bytes)?;
        let ksigns = ctx.upload_bytes(&KSIGNS_IQ2XS)?;
        let q8_scales = ctx.alloc(crate::ptx_batch::MAX_BATCH_Q8 * 2048 * 4)?; // up to 64x 65,536 cols (512 KiB)
        let q8_vals = ctx.alloc(crate::ptx_batch::MAX_BATCH_Q8 * 65_536)?;       // up to 64x 65,536 cols (4 MiB)

        Ok(Self {
            ctx,
            k_quant_q8_32_f32: module.func("quant_q8_32_f32")?,
            k_zero_f32: module.func("vec_zero_f32")?,
            k_scale_softcap_f32: module.func("vec_scale_softcap_f32")?,
            k_gdp_gates_f32: module.func("gdp_gates_f32")?,
            k_copy_f32: module.func("vec_copy_f32")?,
            k_copy_v4_f32: module.func("vec_copy_v4_f32")?,
            k_add_f32: module.func("vec_add_f32")?,
            k_axpy_f32: module.func("vec_axpy_f32")?,
            k_mul_f32: module.func("vec_mul_f32")?,
            k_scale_f32: module.func("vec_scale_f32")?,
            k_silu_mul_f32: module.func("vec_silu_mul_f32")?,
            k_silu_mul_clamp_f32: module.func("vec_silu_mul_clamp_f32")?,
            k_sigmoid_mul_f32: module.func("vec_sigmoid_mul_f32")?,
            k_relu_sqr_f32: module.func("vec_relu_sqr_f32")?,
            k_relu_sqr_clamp_f32: module.func("vec_relu_sqr_clamp_f32")?,
            k_hc_read_f32: module.func("hc_read_f32")?,
            k_hc_write_f32: module.func("hc_write_f32")?,
            k_argmax_f32: module.func("argmax_f32")?,
            k_repeat_penalty_f32: module.func("repeat_penalty_f32")?,
            k_rmsnorm_f32: module.func("rmsnorm_f32")?,
            k_rmsnorm_add_f32: module.func("rmsnorm_add_f32")?,
            k_rmsnorm_add_norm_q8_32_f32: module.func("rmsnorm_add_norm_q8_32_f32")?,
            k_rmsnorm_quant_q8_32_f32: module.func("rmsnorm_quant_q8_32_f32")?,
            k_silu_mul_quant_q8_32_f32: module.func("silu_mul_quant_q8_32_f32")?,
            k_sigmoid_mul_quant_q8_32_f32: module.func("sigmoid_mul_quant_q8_32_f32")?,
            k_qkv_norm_rope_kv_dpos_f32: module.func("qkv_norm_rope_kv_dpos_f32")?,
            k_l2norm_heads_f32: module.func("l2norm_heads_f32")?,
            k_rope_f32: module.func("rope_f32")?,
            k_rope_dpos_f32: module.func("rope_dpos_f32")?,
            k_kv_store_f16: module.func("kv_store_f16")?,
            k_kv_store_dpos_f16: module.func("kv_store_dpos_f16")?,
            k_kv_store_q8_0: module.func("kv_store_q8_0")?,
            k_kv_store_dpos_q8_0: module.func("kv_store_dpos_q8_0")?,
            k_kv_store_q4_0: module.func("kv_store_q4_0")?,
            k_kv_store_dpos_q4_0: module.func("kv_store_dpos_q4_0")?,
            k_attn_decode_f16: module.func("attn_decode_f16")?,
            k_attn_decode_dpos_f16: module.func("attn_decode_dpos_f16")?,
            k_attn_decode_q8_0: module.func("attn_decode_q8_0")?,
            k_attn_decode_dpos_q8_0: module.func("attn_decode_dpos_q8_0")?,
            k_attn_decode_q4_0: module.func("attn_decode_q4_0")?,
            k_attn_decode_dpos_q4_0: module.func("attn_decode_dpos_q4_0")?,
            k_conv1d_silu_step_f32: module.func("conv1d_silu_step_f32")?,
            k_gdn_step_f32: module.func("gdn_step_f32")?,
            k_gdn_gated_rms_silu_f32: module.func("gdn_gated_rms_silu_f32")?,
            k_gdn_gated_rms_sigmoid_f32: module.func("gdn_gated_rms_sigmoid_f32")?,
            k_kda_gate_f32: module.func("kda_gate_f32")?,
            k_kda_step_f32: module.func("kda_step_f32")?,
            k_indexer_store_f32: module.func("indexer_store_f32")?,
            k_indexer_pool_f32: module.func("indexer_pool_f32")?,
            k_mla_rope_trailing_f32: module.func("mla_rope_trailing_f32")?,
            k_mla_extract_nope_f32: module.func("mla_extract_nope_f32")?,
            k_mla_build_q_eff_f32: module.func("mla_build_q_eff_f32")?,
            k_mla_store_cache_f32: module.func("mla_store_cache_f32")?,
            k_mla_head_gate_f32: module.func("mla_head_gate_f32")?,
            k_mla_q_absorb_f32: module.func("mla_q_absorb_f32")?,
            k_mla_v_up_f32: module.func("mla_v_up_f32")?,
            k_mla_attn_decode_f32: module.func("mla_attn_decode_f32")?,
            k_gemv_f32: module.func("gemv_f32")?,
            k_gemv_f16: module.func("gemv_f16")?,
            k_gemv_bf16: module.func("gemv_bf16")?,
            k_gemv_q4_0: module.func("gemv_q4_0")?,
            k_gemv_iq4_nl: module.func("gemv_iq4_nl")?,
            k_gemv_q8_0: module.func("gemv_q8_0")?,
            k_gemv_q2_k: module.func("gemv_q2_k")?,
            k_gemv_q4_k: module.func("gemv_q4_k")?,
            k_gemv_q5_k: module.func("gemv_q5_k")?,
            k_gemv_q6_k: module.func("gemv_q6_k")?,
            k_gemv_iq2_xxs: module.func("gemv_iq2_xxs")?,
            k_gemv_iq2_xs: module.func("gemv_iq2_xs")?,
            k_gemv_iq2_s: module.func("gemv_iq2_s")?,
            k_gemv_iq3_xxs: module.func("gemv_iq3_xxs")?,
            k_gemv_iq3_s: module.func("gemv_iq3_s")?,
            k_gemv_iq4_xs: module.func("gemv_iq4_xs")?,
            k_gemv_iq2_xxs_dp4a: module.func("gemv_iq2_xxs_dp4a")?,
            k_gemv_iq2_xs_dp4a: module.func("gemv_iq2_xs_dp4a")?,
            k_gemv_iq2_s_dp4a: module.func("gemv_iq2_s_dp4a")?,
            k_gemv_iq3_xxs_dp4a: module.func("gemv_iq3_xxs_dp4a")?,
            k_gemv_iq3_s_dp4a: module.func("gemv_iq3_s_dp4a")?,
            k_gemv_iq4_xs_dp4a: module.func("gemv_iq4_xs_dp4a")?,
            k_gemv_iq4_xs_1r_dp4a: module.func("gemv_iq4_xs_1r_dp4a")?,
            k_gemv_q5_k_dp4a: module.func("gemv_q5_k_dp4a")?,
            k_gemv_q5_k_1r_dp4a: module.func("gemv_q5_k_1r_dp4a")?,
            k_gemv_q4_k_dp4a: module.func("gemv_q4_k_dp4a")?,
            k_gemv_q4_k_1r_dp4a: module.func("gemv_q4_k_1r_dp4a")?,
            k_gemv_q6_k_dp4a: module.func("gemv_q6_k_dp4a")?,
            k_gemv_q6_k_1r_dp4a: module.func("gemv_q6_k_1r_dp4a")?,
            k_gemv_q2_k_dp4a: module.func("gemv_q2_k_dp4a")?,
            k_gemv_q8_0_dp4a: module.func("gemv_q8_0_dp4a")?,
            k_gemv_q4_0_dp4a: module.func("gemv_q4_0_dp4a")?,
            k_quant_q8_32_batch_f32: module.func("quant_q8_32_batch_f32")?,
            k_rmsnorm_quant_q8_32_batch_f32: module.func("rmsnorm_quant_q8_32_batch_f32")?,
            k_rmsnorm_add_batch_f32: module.func("rmsnorm_add_batch_f32")?,
            k_rmsnorm_add_norm_q8_32_batch_f32: module.func("rmsnorm_add_norm_q8_32_batch_f32")?,
            k_silu_mul_quant_q8_32_batch_f32: module.func("silu_mul_quant_q8_32_batch_f32")?,
            k_sigmoid_mul_quant_q8_32_batch_f32: module.func("sigmoid_mul_quant_q8_32_batch_f32")?,
            k_rope_batch_f32: module.func("rope_batch_f32")?,
            k_kv_store_batch_f16: module.func("kv_store_batch_f16")?,
            k_kv_store_batch_q8_0: module.func("kv_store_batch_q8_0")?,
            k_kv_store_batch_q4_0: module.func("kv_store_batch_q4_0")?,
            k_attn_prefill_batch_f16: module.func("attn_prefill_batch_f16")?,
            k_attn_prefill_batch_q8_0: module.func("attn_prefill_batch_q8_0")?,
            k_attn_prefill_batch_q4_0: module.func("attn_prefill_batch_q4_0")?,
            k_gemm_q4_k_dp4a: module.func("gemm_q4_k_dp4a")?,
            k_gemm_q5_k_dp4a: module.func("gemm_q5_k_dp4a")?,
            k_gemm_q6_k_dp4a: module.func("gemm_q6_k_dp4a")?,
            k_gemm_q2_k_dp4a: module.func("gemm_q2_k_dp4a")?,
            k_gemm_q8_0_dp4a: module.func("gemm_q8_0_dp4a")?,
            k_gemm_q4_0_dp4a: module.func("gemm_q4_0_dp4a")?,
            k_gemm_iq4_xs_dp4a: module.func("gemm_iq4_xs_dp4a")?,
            k_gemm_iq2_xxs_dp4a: module.func("gemm_iq2_xxs_dp4a")?,
            k_gemm_iq2_xs_dp4a: module.func("gemm_iq2_xs_dp4a")?,
            k_gemm_iq2_s_dp4a: module.func("gemm_iq2_s_dp4a")?,
            k_gemm_iq3_xxs_dp4a: module.func("gemm_iq3_xxs_dp4a")?,
            k_gemm_iq3_s_dp4a: module.func("gemm_iq3_s_dp4a")?,
            k_flash_attn_decode_f16_hd128: module.func("flash_attn_decode_f16_hd128")?,
            k_flash_attn_decode_dpos_f16_hd128: module.func("flash_attn_decode_dpos_f16_hd128")?,
            k_flash_attn_prefill_batch_f16_hd128: module.func("flash_attn_prefill_batch_f16_hd128")?,
            k_flash_attn_decode_q8_0_hd128: module.func("flash_attn_decode_q8_0_hd128")?,
            k_flash_attn_decode_dpos_q8_0_hd128: module.func("flash_attn_decode_dpos_q8_0_hd128")?,
            k_flash_attn_prefill_batch_q8_0_hd128: module.func("flash_attn_prefill_batch_q8_0_hd128")?,
            k_flash_attn_decode_q4_0_hd128: module.func("flash_attn_decode_q4_0_hd128")?,
            k_flash_attn_decode_dpos_q4_0_hd128: module.func("flash_attn_decode_dpos_q4_0_hd128")?,
            k_flash_attn_prefill_batch_q4_0_hd128: module.func("flash_attn_prefill_batch_q4_0_hd128")?,
            use_tc: ctx.info.sm_major >= 8 && std::env::var("LMX_NO_TC").is_err(),
            k_mmq_q8_0_tc: module.func("mmq_q8_0_tc")?,
            k_mmq_q4_0_tc: module.func("mmq_q4_0_tc")?,
            k_mmq_q4_k_tc: module.func("mmq_q4_k_tc")?,
            k_mmq_q5_k_tc: module.func("mmq_q5_k_tc")?,
            k_mmq_q6_k_tc: module.func("mmq_q6_k_tc")?,
            k_mmq_q2_k_tc: module.func("mmq_q2_k_tc")?,
            k_mmq_iq4_xs_tc: module.func("mmq_iq4_xs_tc")?,
            k_mmq_iq2_xxs_tc: module.func("mmq_iq2_xxs_tc")?,
            k_mmq_iq2_xs_tc: module.func("mmq_iq2_xs_tc")?,
            k_mmq_iq2_s_tc: module.func("mmq_iq2_s_tc")?,
            k_mmq_iq3_xxs_tc: module.func("mmq_iq3_xxs_tc")?,
            k_mmq_iq3_s_tc: module.func("mmq_iq3_s_tc")?,
            _iq2_grid: iq2_grid,
            _iq2xs_grid: iq2xs_grid,
            _iq2s_grid: iq2s_grid,
            _iq3xxs_grid: iq3xxs_grid,
            _iq3s_grid: iq3s_grid,
            _iq4nl_vals: iq4nl_vals,
            _ksigns: ksigns,
            _q8_scales: q8_scales,
            _q8_vals: q8_vals,
            _module: module,
        })
    }

    pub fn scale_softcap_f32(&self, dst: CuDevicePtr, scale: f32, softcap: f32, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 4] = [
            &dst as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &softcap as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_scale_softcap_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn zero_f32(&self, dst: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 2] = [
            &dst as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_zero_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn gdp_gates_f32(
        &self,
        g_out: CuDevicePtr,
        b_out: CuDevicePtr,
        alpha_raw: CuDevicePtr,
        dt_b: CuDevicePtr,
        ssm_a: CuDevicePtr,
        beta_raw: CuDevicePtr,
        h: usize,
        r: usize,
        decay_min: f32,
    ) -> Result<(), String> {
        let hu = h as u32;
        let ru = r as u32;
        let mut args: [*mut c_void; 9] = [
            &g_out as *const _ as *mut c_void,
            &b_out as *const _ as *mut c_void,
            &alpha_raw as *const _ as *mut c_void,
            &dt_b as *const _ as *mut c_void,
            &ssm_a as *const _ as *mut c_void,
            &beta_raw as *const _ as *mut c_void,
            &hu as *const _ as *mut c_void,
            &ru as *const _ as *mut c_void,
            &decay_min as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_gdp_gates_f32, (1, 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn copy_f32(&self, dst: CuDevicePtr, src: CuDevicePtr, n: usize) -> Result<(), String> {
        if n % 4 == 0 && (dst & 15) == 0 && (src & 15) == 0 {
            let n4 = (n / 4) as u32;
            let mut args: [*mut c_void; 3] = [
                &dst as *const _ as *mut c_void,
                &src as *const _ as *mut c_void,
                &n4 as *const _ as *mut c_void,
            ];
            return self.ctx.launch(self.k_copy_v4_f32, (n4.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args);
        }
        let nu = n as u32;
        let mut args: [*mut c_void; 3] = [
            &dst as *const _ as *mut c_void,
            &src as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_copy_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn add_f32(&self, dst: CuDevicePtr, a: CuDevicePtr, b: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 4] = [
            &dst as *const _ as *mut c_void,
            &a as *const _ as *mut c_void,
            &b as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_add_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn axpy_f32(&self, dst: CuDevicePtr, a: CuDevicePtr, b: CuDevicePtr, scale: f32, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 5] = [
            &dst as *const _ as *mut c_void,
            &a as *const _ as *mut c_void,
            &b as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_axpy_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn mul_f32(&self, dst: CuDevicePtr, a: CuDevicePtr, b: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 4] = [
            &dst as *const _ as *mut c_void,
            &a as *const _ as *mut c_void,
            &b as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_mul_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn scale_f32(&self, dst: CuDevicePtr, a: CuDevicePtr, scale: f32, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 4] = [
            &dst as *const _ as *mut c_void,
            &a as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_scale_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn silu_mul_f32(&self, dst: CuDevicePtr, gate: CuDevicePtr, up: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 4] = [
            &dst as *const _ as *mut c_void,
            &gate as *const _ as *mut c_void,
            &up as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_silu_mul_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    /// BailingMoE V3 SwiGLU with per-layer clamp:
    /// `out = min(silu(gate), limit) * clamp(up, -limit, +limit)`. limit <= 0 means no clamp.
    pub fn silu_mul_clamp_f32(
        &self,
        dst: CuDevicePtr,
        gate: CuDevicePtr,
        up: CuDevicePtr,
        limit: f32,
        n: usize,
    ) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 5] = [
            &dst as *const _ as *mut c_void,
            &gate as *const _ as *mut c_void,
            &up as *const _ as *mut c_void,
            &limit as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(
            self.k_silu_mul_clamp_f32,
            (nu.div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    pub fn sigmoid_mul_f32(&self, dst: CuDevicePtr, x: CuDevicePtr, gate: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 4] = [
            &dst as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &gate as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_sigmoid_mul_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn relu_sqr_f32(&self, dst: CuDevicePtr, x: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 3] = [
            &dst as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_relu_sqr_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn relu_sqr_clamp_f32(&self, dst: CuDevicePtr, x: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 3] = [
            &dst as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_relu_sqr_clamp_f32, (nu.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn hc_read_f32(&self, out: CuDevicePtr, streams: CuDevicePtr, rw: CuDevicePtr, n_stream: usize, n_embd: usize) -> Result<(), String> {
        let ns = n_stream as u32;
        let ne = n_embd as u32;
        let mut args: [*mut c_void; 5] = [
            &out as *const _ as *mut c_void,
            &streams as *const _ as *mut c_void,
            &rw as *const _ as *mut c_void,
            &ns as *const _ as *mut c_void,
            &ne as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_hc_read_f32, (ne.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn hc_write_f32(&self, streams: CuDevicePtr, mix: CuDevicePtr, ww: CuDevicePtr, upd: CuDevicePtr, n_stream: usize, n_embd: usize) -> Result<(), String> {
        let ns = n_stream as u32;
        let ne = n_embd as u32;
        let mut args: [*mut c_void; 6] = [
            &streams as *const _ as *mut c_void,
            &mix as *const _ as *mut c_void,
            &ww as *const _ as *mut c_void,
            &upd as *const _ as *mut c_void,
            &ns as *const _ as *mut c_void,
            &ne as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_hc_write_f32, (ne.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn rmsnorm_f32(&self, out: CuDevicePtr, x: CuDevicePtr, w: CuDevicePtr, rows: usize, cols: usize, eps: f32) -> Result<(), String> {
        let cu = cols as u32;
        let mut args: [*mut c_void; 5] = [
            &out as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_rmsnorm_f32, (rows as u32, 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn rmsnorm_add_f32(&self, dst: CuDevicePtr, x: CuDevicePtr, w: CuDevicePtr, cols: usize, eps: f32) -> Result<(), String> {
        let cu = cols as u32;
        let mut args: [*mut c_void; 5] = [
            &dst as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_rmsnorm_add_f32, (1, 1, 1), (1024, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_add_norm_q8_32_f32(
        &self,
        x: CuDevicePtr,
        proj: CuDevicePtr,
        post_w: CuDevicePtr,
        pre_w: CuDevicePtr,
        cols: usize,
        eps_post: f32,
        eps_pre: f32,
    ) -> Result<(), String> {
        let cu = cols as u32;
        let sp = self._q8_scales.ptr;
        let vp = self._q8_vals.ptr;
        let mut args: [*mut c_void; 9] = [
            &x as *const _ as *mut c_void,
            &proj as *const _ as *mut c_void,
            &post_w as *const _ as *mut c_void,
            &pre_w as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &eps_post as *const _ as *mut c_void,
            &eps_pre as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_rmsnorm_add_norm_q8_32_f32, (1, 1, 1), (1024, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn rmsnorm_quant_q8_32_f32(&self, x: CuDevicePtr, w: CuDevicePtr, cols: usize, eps: f32) -> Result<(), String> {
        let cu = cols as u32;
        let sp = self._q8_scales.ptr;
        let vp = self._q8_vals.ptr;
        let mut args: [*mut c_void; 6] = [
            &x as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_rmsnorm_quant_q8_32_f32, (1, 1, 1), (1024, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkv_norm_rope_kv_dpos_f32(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        qn: CuDevicePtr,
        kn: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        n_head: usize,
        n_kv: usize,
        hdim: usize,
        pos_ptr: CuDevicePtr,
        freq_base: f32,
        eps: f32,
        use_rope: bool,
    ) -> Result<(), String> {
        let nh = n_head as u32;
        let nk = n_kv as u32;
        let hd = hdim as u32;
        let ur = if use_rope { 1u32 } else { 0u32 };
        let mut args: [*mut c_void; 14] = [
            &q as *const _ as *mut c_void,
            &k as *const _ as *mut c_void,
            &v as *const _ as *mut c_void,
            &qn as *const _ as *mut c_void,
            &kn as *const _ as *mut c_void,
            &k_cache as *const _ as *mut c_void,
            &v_cache as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &nk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &pos_ptr as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &ur as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_qkv_norm_rope_kv_dpos_f32, (nh + nk, 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn silu_mul_quant_q8_32_f32(&self, gate: CuDevicePtr, up: CuDevicePtr, cols: usize) -> Result<(), String> {
        let cu = cols as u32;
        let nb = cu / 32;
        let sp = self._q8_scales.ptr;
        let vp = self._q8_vals.ptr;
        let mut args: [*mut c_void; 5] = [
            &gate as *const _ as *mut c_void,
            &up as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_silu_mul_quant_q8_32_f32, (nb.div_ceil(8), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn sigmoid_mul_quant_q8_32_f32(&self, x: CuDevicePtr, gate: CuDevicePtr, cols: usize) -> Result<(), String> {
        let cu = cols as u32;
        let nb = cu / 32;
        let sp = self._q8_scales.ptr;
        let vp = self._q8_vals.ptr;
        let mut args: [*mut c_void; 5] = [
            &x as *const _ as *mut c_void,
            &gate as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_sigmoid_mul_quant_q8_32_f32, (nb.div_ceil(8), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn rope_dpos_f32(
        &self,
        x: CuDevicePtr,
        hdim: usize,
        n_heads: usize,
        pos_ptr: CuDevicePtr,
        n_rot: usize,
        freq_base: f32,
        neox: bool,
    ) -> Result<(), String> {
        let hd = hdim as u32;
        let nh = n_heads as u32;
        let nr = n_rot as u32;
        let nx = if neox { 1u32 } else { 0u32 };
        let mut args: [*mut c_void; 7] = [
            &x as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &pos_ptr as *const _ as *mut c_void,
            &nr as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &nx as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_rope_dpos_f32, (nh, 1, 1), (64, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn kv_store_dpos_f16(
        &self,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        n_kv: usize,
        hdim: usize,
        max_ctx: usize,
        pos_ptr: CuDevicePtr,
    ) -> Result<(), String> {
        let nk = n_kv as u32;
        let hd = hdim as u32;
        let mc = max_ctx as u32;
        let tot = nk * hd;
        let mut args: [*mut c_void; 8] = [
            &k_cache as *const _ as *mut c_void,
            &v_cache as *const _ as *mut c_void,
            &k as *const _ as *mut c_void,
            &v as *const _ as *mut c_void,
            &nk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &mc as *const _ as *mut c_void,
            &pos_ptr as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_kv_store_dpos_f16, (tot.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn attn_decode_dpos_f16(
        &self,
        out: CuDevicePtr,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        n_head: usize,
        n_kv: usize,
        hdim: usize,
        pos_ptr: CuDevicePtr,
        scale: f32,
        window: usize,
    ) -> Result<(), String> {
        let nh = n_head as u32;
        let nk = n_kv as u32;
        let hd = hdim as u32;
        let wu = window as u32;
        let mut args: [*mut c_void; 10] = [
            &out as *const _ as *mut c_void,
            &q as *const _ as *mut c_void,
            &k_cache as *const _ as *mut c_void,
            &v_cache as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &nk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &pos_ptr as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &wu as *const _ as *mut c_void,
        ];
        let f = if hdim == 128 && (q & 15) == 0 && (out & 15) == 0 {
            self.k_flash_attn_decode_dpos_f16_hd128
        } else {
            self.k_attn_decode_dpos_f16
        };
        self.ctx.launch(f, (nh, 1, 1), flash_decode_block(hdim == 128 && (q & 15) == 0 && (out & 15) == 0), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn gemm_reg_stats(&self) -> String {
        let fmt = |n: &str, f: KernelFn| format!("{n}:{}r", self.ctx.func_num_regs(f).unwrap_or(-1));
        [
            fmt("q4k_tc", self.k_mmq_q4_k_tc),
            fmt("q5k_tc", self.k_mmq_q5_k_tc),
            fmt("q6k_tc", self.k_mmq_q6_k_tc),
            fmt("q2k_tc", self.k_mmq_q2_k_tc),
            fmt("q8_0_tc", self.k_mmq_q8_0_tc),
            fmt("q4_0_tc", self.k_mmq_q4_0_tc),
            fmt("iq4xs_tc", self.k_mmq_iq4_xs_tc),
            fmt("iq2xxs_tc", self.k_mmq_iq2_xxs_tc),
            fmt("iq2xs_tc", self.k_mmq_iq2_xs_tc),
            fmt("iq2s_tc", self.k_mmq_iq2_s_tc),
            fmt("iq3xxs_tc", self.k_mmq_iq3_xxs_tc),
            fmt("iq3s_tc", self.k_mmq_iq3_s_tc),
        ]
        .join(" ")
    }

    pub fn dp4a_reg_stats(&self) -> String {
        let fmt = |n: &str, f: KernelFn| format!("{n}:{}r", self.ctx.func_num_regs(f).unwrap_or(-1));
        [
            fmt("iq2xxs", self.k_gemv_iq2_xxs_dp4a),
            fmt("iq2xs", self.k_gemv_iq2_xs_dp4a),
            fmt("iq2s", self.k_gemv_iq2_s_dp4a),
            fmt("iq3xxs", self.k_gemv_iq3_xxs_dp4a),
            fmt("iq3s", self.k_gemv_iq3_s_dp4a),
            fmt("iq4xs", self.k_gemv_iq4_xs_dp4a),
            fmt("q5k", self.k_gemv_q5_k_dp4a),
        ]
        .join(" ")
    }

    pub fn l2norm_heads_f32(&self, x: CuDevicePtr, hdim: usize, n_heads: usize, eps: f32) -> Result<(), String> {
        let hd = hdim as u32;
        let mut args: [*mut c_void; 3] = [
            &x as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_l2norm_heads_f32, (n_heads as u32, 1, 1), (32, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn rope_f32(
        &self,
        x: CuDevicePtr,
        hdim: usize,
        n_heads: usize,
        pos: usize,
        n_rot: usize,
        freq_base: f32,
        neox: bool,
    ) -> Result<(), String> {
        let hd = hdim as u32;
        let nh = n_heads as u32;
        let pu = pos as u32;
        let nr = n_rot as u32;
        let nx = if neox { 1u32 } else { 0u32 };
        let mut args: [*mut c_void; 7] = [
            &x as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &pu as *const _ as *mut c_void,
            &nr as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &nx as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_rope_f32, (nh, 1, 1), (64, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn kv_store_f16(
        &self,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        n_kv: usize,
        hdim: usize,
        max_ctx: usize,
        pos: usize,
    ) -> Result<(), String> {
        let nk = n_kv as u32;
        let hd = hdim as u32;
        let mc = max_ctx as u32;
        let pu = pos as u32;
        let tot = nk * hd;
        let mut args: [*mut c_void; 8] = [
            &k_cache as *const _ as *mut c_void,
            &v_cache as *const _ as *mut c_void,
            &k as *const _ as *mut c_void,
            &v as *const _ as *mut c_void,
            &nk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &mc as *const _ as *mut c_void,
            &pu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_kv_store_f16, (tot.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn attn_decode_f16(
        &self,
        out: CuDevicePtr,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        n_head: usize,
        n_kv: usize,
        hdim: usize,
        seq_len: usize,
        scale: f32,
        window: usize,
    ) -> Result<(), String> {
        let nh = n_head as u32;
        let nk = n_kv as u32;
        let hd = hdim as u32;
        let sl = seq_len as u32;
        let wu = window as u32;
        let mut args: [*mut c_void; 10] = [
            &out as *const _ as *mut c_void,
            &q as *const _ as *mut c_void,
            &k_cache as *const _ as *mut c_void,
            &v_cache as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &nk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &sl as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &wu as *const _ as *mut c_void,
        ];
        let f = if hdim == 128 && (q & 15) == 0 && (out & 15) == 0 {
            self.k_flash_attn_decode_f16_hd128
        } else {
            self.k_attn_decode_f16
        };
        self.ctx.launch(f, (nh, 1, 1), flash_decode_block(hdim == 128 && (q & 15) == 0 && (out & 15) == 0), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn kv_store_q(
        &self,
        kvq: KvQuant,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        n_kv: usize,
        hdim: usize,
        max_ctx: usize,
        pos: usize,
    ) -> Result<(), String> {
        let eff = kvq.effective_for(hdim);
        if eff == KvQuant::F16 {
            return self.kv_store_f16(k_cache, v_cache, k, v, n_kv, hdim, max_ctx, pos);
        }
        let func = match eff {
            KvQuant::Q8_0 => self.k_kv_store_q8_0,
            KvQuant::Q4_0 => self.k_kv_store_q4_0,
            KvQuant::F16 => unreachable!(),
        };
        let nk = n_kv as u32;
        let hd = hdim as u32;
        let mc = max_ctx as u32;
        let pu = pos as u32;
        let nblk = (nk * (hd / 32)).max(1);
        let mut args: [*mut c_void; 8] = [
            &k_cache as *const _ as *mut c_void,
            &v_cache as *const _ as *mut c_void,
            &k as *const _ as *mut c_void,
            &v as *const _ as *mut c_void,
            &nk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &mc as *const _ as *mut c_void,
            &pu as *const _ as *mut c_void,
        ];
        self.ctx.launch(func, (nblk, 1, 1), (32, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn kv_store_dpos_q(
        &self,
        kvq: KvQuant,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        n_kv: usize,
        hdim: usize,
        max_ctx: usize,
        pos_ptr: CuDevicePtr,
    ) -> Result<(), String> {
        let eff = kvq.effective_for(hdim);
        if eff == KvQuant::F16 {
            return self.kv_store_dpos_f16(k_cache, v_cache, k, v, n_kv, hdim, max_ctx, pos_ptr);
        }
        let func = match eff {
            KvQuant::Q8_0 => self.k_kv_store_dpos_q8_0,
            KvQuant::Q4_0 => self.k_kv_store_dpos_q4_0,
            KvQuant::F16 => unreachable!(),
        };
        let nk = n_kv as u32;
        let hd = hdim as u32;
        let mc = max_ctx as u32;
        let nblk = (nk * (hd / 32)).max(1);
        let mut args: [*mut c_void; 8] = [
            &k_cache as *const _ as *mut c_void,
            &v_cache as *const _ as *mut c_void,
            &k as *const _ as *mut c_void,
            &v as *const _ as *mut c_void,
            &nk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &mc as *const _ as *mut c_void,
            &pos_ptr as *const _ as *mut c_void,
        ];
        self.ctx.launch(func, (nblk, 1, 1), (32, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn attn_decode_q(
        &self,
        kvq: KvQuant,
        out: CuDevicePtr,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        n_head: usize,
        n_kv: usize,
        hdim: usize,
        seq_len: usize,
        scale: f32,
        window: usize,
    ) -> Result<(), String> {
        let eff = kvq.effective_for(hdim);
        if eff == KvQuant::F16 {
            return self.attn_decode_f16(out, q, k_cache, v_cache, n_head, n_kv, hdim, seq_len, scale, window);
        }
        let func = match (eff, hdim == 128 && (q & 15) == 0 && (out & 15) == 0) {
            (KvQuant::Q8_0, true) => self.k_flash_attn_decode_q8_0_hd128,
            (KvQuant::Q4_0, true) => self.k_flash_attn_decode_q4_0_hd128,
            (KvQuant::Q8_0, false) => self.k_attn_decode_q8_0,
            (KvQuant::Q4_0, false) => self.k_attn_decode_q4_0,
            (KvQuant::F16, _) => unreachable!(),
        };
        let nh = n_head as u32;
        let nk = n_kv as u32;
        let hd = hdim as u32;
        let sl = seq_len as u32;
        let wu = window as u32;
        let mut args: [*mut c_void; 10] = [
            &out as *const _ as *mut c_void,
            &q as *const _ as *mut c_void,
            &k_cache as *const _ as *mut c_void,
            &v_cache as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &nk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &sl as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &wu as *const _ as *mut c_void,
        ];
        self.ctx.launch(func, (nh, 1, 1), flash_decode_block(hdim == 128 && (q & 15) == 0 && (out & 15) == 0), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn attn_decode_dpos_q(
        &self,
        kvq: KvQuant,
        out: CuDevicePtr,
        q: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        n_head: usize,
        n_kv: usize,
        hdim: usize,
        pos_ptr: CuDevicePtr,
        scale: f32,
        window: usize,
    ) -> Result<(), String> {
        let eff = kvq.effective_for(hdim);
        if eff == KvQuant::F16 {
            return self.attn_decode_dpos_f16(out, q, k_cache, v_cache, n_head, n_kv, hdim, pos_ptr, scale, window);
        }
        let func = match (eff, hdim == 128 && (q & 15) == 0 && (out & 15) == 0) {
            (KvQuant::Q8_0, true) => self.k_flash_attn_decode_dpos_q8_0_hd128,
            (KvQuant::Q4_0, true) => self.k_flash_attn_decode_dpos_q4_0_hd128,
            (KvQuant::Q8_0, false) => self.k_attn_decode_dpos_q8_0,
            (KvQuant::Q4_0, false) => self.k_attn_decode_dpos_q4_0,
            (KvQuant::F16, _) => unreachable!(),
        };
        let nh = n_head as u32;
        let nk = n_kv as u32;
        let hd = hdim as u32;
        let wu = window as u32;
        let mut args: [*mut c_void; 10] = [
            &out as *const _ as *mut c_void,
            &q as *const _ as *mut c_void,
            &k_cache as *const _ as *mut c_void,
            &v_cache as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &nk as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &pos_ptr as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &wu as *const _ as *mut c_void,
        ];
        self.ctx.launch(func, (nh, 1, 1), flash_decode_block(hdim == 128 && (q & 15) == 0 && (out & 15) == 0), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn is_dp4a_supported(qt: QuantType, cols: usize) -> bool {
        cols > 0
            && cols <= 65_536
            && match qt {
                QuantType::Q8_0 | QuantType::Q4_0 => cols % 32 == 0,
                QuantType::IQ2_XXS
                | QuantType::IQ2_XS
                | QuantType::IQ2_S
                | QuantType::IQ3_XXS
                | QuantType::IQ3_S
                | QuantType::IQ4_XS
                | QuantType::Q2_K
                | QuantType::Q4_K
                | QuantType::Q5_K
                | QuantType::Q6_K => cols % 256 == 0,
                _ => false,
            }
    }

    pub fn conv1d_silu_step_f32(
        &self,
        out: CuDevicePtr,
        state: CuDevicePtr,
        x: CuDevicePtr,
        w: CuDevicePtr,
        channels: usize,
        k: usize,
    ) -> Result<(), String> {
        let ch = channels as u32;
        let ku = k as u32;
        let mut args: [*mut c_void; 6] = [
            &out as *const _ as *mut c_void,
            &state as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &ch as *const _ as *mut c_void,
            &ku as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_conv1d_silu_step_f32, (ch.div_ceil(256), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn gdn_step_f32(
        &self,
        out: CuDevicePtr,
        state: CuDevicePtr,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        g: CuDevicePtr,
        beta: CuDevicePtr,
        d: usize,
        vdim: usize,
        k_heads: usize,
        v_heads: usize,
    ) -> Result<(), String> {
        let du = d as u32;
        let vu = vdim as u32;
        let ku = k_heads.max(1) as u32;
        let hu = v_heads as u32;
        let mut args: [*mut c_void; 11] = [
            &out as *const _ as *mut c_void,
            &state as *const _ as *mut c_void,
            &q as *const _ as *mut c_void,
            &k as *const _ as *mut c_void,
            &v as *const _ as *mut c_void,
            &g as *const _ as *mut c_void,
            &beta as *const _ as *mut c_void,
            &du as *const _ as *mut c_void,
            &vu as *const _ as *mut c_void,
            &ku as *const _ as *mut c_void,
            &hu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_gdn_step_f32, (hu, 1, 1), (du.max(32), 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn gdn_gated_rms_silu_f32(&self, out: CuDevicePtr, x: CuDevicePtr, z: CuDevicePtr, w: CuDevicePtr, vdim: usize, n_heads: usize, eps: f32) -> Result<(), String> {
        let vu = vdim as u32;
        let mut args: [*mut c_void; 6] = [
            &out as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &z as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &vu as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_gdn_gated_rms_silu_f32, (n_heads as u32, 1, 1), (32, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn gdn_gated_rms_sigmoid_f32(&self, out: CuDevicePtr, x: CuDevicePtr, z: CuDevicePtr, w: CuDevicePtr, vdim: usize, n_heads: usize, eps: f32) -> Result<(), String> {
        let vu = vdim as u32;
        let mut args: [*mut c_void; 6] = [
            &out as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &z as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &vu as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_gdn_gated_rms_sigmoid_f32, (n_heads as u32, 1, 1), (32, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    /// BailingMoE V3 KDA safe-gate: out[i] = sigmoid(raw[i] * a_log[i/head_dim]) * lower_bound.
    pub fn kda_gate_f32(
        &self,
        out: CuDevicePtr,
        raw: CuDevicePtr,
        a_log: CuDevicePtr,
        lower_bound: f32,
        head_dim: usize,
        n: usize,
    ) -> Result<(), String> {
        let hdu = head_dim as u32;
        let nu = n as u32;
        let mut args: [*mut c_void; 6] = [
            &out as *const _ as *mut c_void,
            &raw as *const _ as *mut c_void,
            &a_log as *const _ as *mut c_void,
            &lower_bound as *const _ as *mut c_void,
            &hdu as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        let blocks = n.div_ceil(256).min(65535) as u32;
        self.ctx.launch(
            self.k_kda_gate_f32,
            (blocks.max(1), 1, 1),
            (256, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    /// BailingMoE V3 KDA recurrent delta-rule step with per-key-dim vector gate.
    /// `g` has `heads * kdim` elements (per-key-dim log-decay), unlike `gdn_step_f32`'s scalar-per-head gate.
    #[allow(clippy::too_many_arguments)]
    pub fn kda_step_f32(
        &self,
        out: CuDevicePtr,
        state: CuDevicePtr,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        g: CuDevicePtr,
        beta: CuDevicePtr,
        kdim: usize,
        vdim: usize,
        heads: usize,
    ) -> Result<(), String> {
        if kdim == 0 || vdim == 0 || kdim > 128 || vdim > 128 || heads == 0 {
            return Err(format!(
                "kda_step_f32 supports 1..=128 key/value dimensions and nonzero heads; got kdim={kdim}, vdim={vdim}, heads={heads}"
            ));
        }
        let ku = kdim as u32;
        let vu = vdim as u32;
        let hu = heads as u32;
        let mut args: [*mut c_void; 10] = [
            &out as *const _ as *mut c_void,
            &state as *const _ as *mut c_void,
            &q as *const _ as *mut c_void,
            &k as *const _ as *mut c_void,
            &v as *const _ as *mut c_void,
            &g as *const _ as *mut c_void,
            &beta as *const _ as *mut c_void,
            &ku as *const _ as *mut c_void,
            &vu as *const _ as *mut c_void,
            &hu as *const _ as *mut c_void,
        ];
        self.ctx.launch(
            self.k_kda_step_f32,
            (hu, 1, 1),
            (kdim.max(vdim).max(32) as u32, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    /// MLA trailing-dim RoPE: applies RoPE to the last `n_rot` dims of each head.
    /// CSA indexer: store current token's raw K and gate into per-layer caches at row `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_store_f32(
        &self,
        raw_k_cache: CuDevicePtr,
        raw_gate_cache: CuDevicePtr,
        k: CuDevicePtr,
        gate: CuDevicePtr,
        pos: usize,
        dim: usize,
        max_ctx: usize,
    ) -> Result<(), String> {
        let pu = pos as u32;
        let du = dim as u32;
        let mc = max_ctx as u32;
        let mut args: [*mut c_void; 7] = [
            &raw_k_cache as *const _ as *mut c_void,
            &raw_gate_cache as *const _ as *mut c_void,
            &k as *const _ as *mut c_void,
            &gate as *const _ as *mut c_void,
            &pu as *const _ as *mut c_void,
            &du as *const _ as *mut c_void,
            &mc as *const _ as *mut c_void,
        ];
        let blocks = dim.div_ceil(256).min(65535) as u32;
        self.ctx.launch(self.k_indexer_store_f32, (blocks.max(1), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    /// CSA indexer: weighted pooling + LayerNorm + leading-dim interleaved RoPE for one
    /// complete kpool-token block. Writes pooled_cache[block_idx].
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_pool_f32(
        &self,
        pooled_cache: CuDevicePtr,
        raw_k_cache: CuDevicePtr,
        raw_gate_cache: CuDevicePtr,
        ape: CuDevicePtr,
        norm_w: CuDevicePtr,
        norm_b: CuDevicePtr,
        block_idx: usize,
        kpool: usize,
        dim: usize,
        rotary_dim: usize,
        max_ctx: usize,
        eps: f32,
        rope_pos: usize,
        freq_base: f32,
    ) -> Result<(), String> {
        let bi = block_idx as u32;
        let kp = kpool as u32;
        let du = dim as u32;
        let rd = rotary_dim as u32;
        let mc = max_ctx as u32;
        let rp = rope_pos as u32;
        let mut args: [*mut c_void; 14] = [
            &pooled_cache as *const _ as *mut c_void,
            &raw_k_cache as *const _ as *mut c_void,
            &raw_gate_cache as *const _ as *mut c_void,
            &ape as *const _ as *mut c_void,
            &norm_w as *const _ as *mut c_void,
            &norm_b as *const _ as *mut c_void,
            &bi as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &du as *const _ as *mut c_void,
            &rd as *const _ as *mut c_void,
            &mc as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &rp as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_indexer_pool_f32, (1, 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    /// Used for MLA Q rope (trailing qk_rope_head_dim channels after qk_nope channels).
    pub fn mla_rope_trailing_f32(
        &self,
        x: CuDevicePtr,
        hdim: usize,
        n_heads: usize,
        pos: usize,
        n_rot: usize,
        freq_base: f32,
        neox: bool,
    ) -> Result<(), String> {
        let hd = hdim as u32;
        let nh = n_heads as u32;
        let pu = pos as u32;
        let nr = n_rot as u32;
        let nx = if neox { 1u32 } else { 0u32 };
        let mut args: [*mut c_void; 7] = [
            &x as *const _ as *mut c_void,
            &hd as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &pu as *const _ as *mut c_void,
            &nr as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &nx as *const _ as *mut c_void,
        ];
        self.ctx.launch(
            self.k_mla_rope_trailing_f32,
            (nh, 1, 1),
            (64, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    /// Extract NoPE channels from interleaved Q layout [n_head, qk_total] into [n_head, qk_nope].
    pub fn mla_extract_nope_f32(
        &self,
        out: CuDevicePtr,
        q_full: CuDevicePtr,
        n_head: usize,
        qk_nope: usize,
        qk_total: usize,
    ) -> Result<(), String> {
        let nh = n_head as u32;
        let qn = qk_nope as u32;
        let qt = qk_total as u32;
        let mut args: [*mut c_void; 5] = [
            &out as *const _ as *mut c_void,
            &q_full as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &qn as *const _ as *mut c_void,
            &qt as *const _ as *mut c_void,
        ];
        let n = n_head * qk_nope;
        let blocks = n.div_ceil(256).min(65535) as u32;
        self.ctx.launch(
            self.k_mla_extract_nope_f32,
            (blocks.max(1), 1, 1),
            (256, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    /// Build Q_eff [n_head, kv_lora + qk_rope] from q_abs [n_head, kv_lora] and
    /// q_full rope channels [n_head, qk_total] (trailing qk_rope dims after qk_nope).
    pub fn mla_build_q_eff_f32(
        &self,
        q_eff: CuDevicePtr,
        q_abs: CuDevicePtr,
        q_full: CuDevicePtr,
        n_head: usize,
        kv_lora: usize,
        qk_nope: usize,
        qk_total: usize,
    ) -> Result<(), String> {
        let nh = n_head as u32;
        let kl = kv_lora as u32;
        let qn = qk_nope as u32;
        let qt = qk_total as u32;
        let mut args: [*mut c_void; 7] = [
            &q_eff as *const _ as *mut c_void,
            &q_abs as *const _ as *mut c_void,
            &q_full as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &kl as *const _ as *mut c_void,
            &qn as *const _ as *mut c_void,
            &qt as *const _ as *mut c_void,
        ];
        let qk_rope = qk_total - qk_nope;
        let n = n_head * (kv_lora + qk_rope);
        let blocks = n.div_ceil(256).min(65535) as u32;
        self.ctx.launch(
            self.k_mla_build_q_eff_f32,
            (blocks.max(1), 1, 1),
            (256, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    /// Fused MLA cache store: RMSNorm(latent) * kv_norm + NeoX split-half RoPE(k_rope) -> cache row.
    /// kv_all: [kv_lora + qk_rope]; cache: [max_ctx, kv_lora + qk_rope].
    #[allow(clippy::too_many_arguments)]
    pub fn mla_store_cache_f32(
        &self,
        cache: CuDevicePtr,
        kv_all: CuDevicePtr,
        kv_norm: CuDevicePtr,
        pos: usize,
        kv_lora: usize,
        qk_rope: usize,
        max_ctx: usize,
        eps: f32,
        rope_pos: usize,
        freq_base: f32,
    ) -> Result<(), String> {
        let pu = pos as u32;
        let kl = kv_lora as u32;
        let qr = qk_rope as u32;
        let mc = max_ctx as u32;
        let rp = rope_pos as u32;
        let mut args: [*mut c_void; 10] = [
            &cache as *const _ as *mut c_void,
            &kv_all as *const _ as *mut c_void,
            &kv_norm as *const _ as *mut c_void,
            &pu as *const _ as *mut c_void,
            &kl as *const _ as *mut c_void,
            &qr as *const _ as *mut c_void,
            &mc as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &rp as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
        ];
        self.ctx.launch(
            self.k_mla_store_cache_f32,
            (1, 1, 1),
            (128, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    /// MLA head-wise output gate: out[i] = x[i] * sigmoid(gate[i / v_dim]).
    pub fn mla_head_gate_f32(
        &self,
        out: CuDevicePtr,
        x: CuDevicePtr,
        gate: CuDevicePtr,
        v_dim: usize,
        n: usize,
    ) -> Result<(), String> {
        let vd = v_dim as u32;
        let nu = n as u32;
        let mut args: [*mut c_void; 5] = [
            &out as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &gate as *const _ as *mut c_void,
            &vd as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        let blocks = n.div_ceil(256).min(65535) as u32;
        self.ctx.launch(
            self.k_mla_head_gate_f32,
            (blocks.max(1), 1, 1),
            (256, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    /// MLA Q-nope absorption: out[h, r] = sum_d wk_b[h, r, d] * q_nope[h, d].
    /// wk_b layout: [n_head, kv_lora, qk_nope]; q_nope: [n_head, qk_nope]; out: [n_head, kv_lora].
    pub fn mla_q_absorb_f32(
        &self,
        out: CuDevicePtr,
        q_nope: CuDevicePtr,
        wk_b: CuDevicePtr,
        n_head: usize,
        qk_nope: usize,
        kv_lora: usize,
    ) -> Result<(), String> {
        let nh = n_head as u32;
        let qn = qk_nope as u32;
        let kl = kv_lora as u32;
        let mut args: [*mut c_void; 6] = [
            &out as *const _ as *mut c_void,
            &q_nope as *const _ as *mut c_void,
            &wk_b as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &qn as *const _ as *mut c_void,
            &kl as *const _ as *mut c_void,
        ];
        self.ctx.launch(
            self.k_mla_q_absorb_f32,
            (nh, 1, 1),
            (128, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    /// MLA V up-projection: out[h, d] = sum_r wv_b[h, d, r] * ctx[h, r].
    /// wv_b layout: [n_head, v_dim, kv_lora]; ctx: [n_head, kv_lora]; out: [n_head, v_dim].
    pub fn mla_v_up_f32(
        &self,
        out: CuDevicePtr,
        ctx: CuDevicePtr,
        wv_b: CuDevicePtr,
        n_head: usize,
        v_dim: usize,
        kv_lora: usize,
    ) -> Result<(), String> {
        let nh = n_head as u32;
        let vd = v_dim as u32;
        let kl = kv_lora as u32;
        let mut args: [*mut c_void; 6] = [
            &out as *const _ as *mut c_void,
            &ctx as *const _ as *mut c_void,
            &wv_b as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &vd as *const _ as *mut c_void,
            &kl as *const _ as *mut c_void,
        ];
        self.ctx.launch(
            self.k_mla_v_up_f32,
            (nh, 1, 1),
            (128, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    /// MLA absorbed attention decode over the compressed KV cache.
    /// Cache: [max_ctx, qk_total] (shared across heads), row = [latent(kv_lora), k_rope].
    /// Q_eff: [n_head, qk_total] = [q_absorbed(kv_lora), q_rope]. Out: [n_head, kv_lora].
    #[allow(clippy::too_many_arguments)]
    pub fn mla_attn_decode_f32(
        &self,
        out: CuDevicePtr,
        q_eff: CuDevicePtr,
        cache: CuDevicePtr,
        mask: Option<CuDevicePtr>,
        n_head: usize,
        qk_total: usize,
        kv_lora: usize,
        seq_len: usize,
        max_ctx: usize,
        scale: f32,
    ) -> Result<(), String> {
        let nh = n_head as u32;
        let qt = qk_total as u32;
        let kl = kv_lora as u32;
        let sl = seq_len as u32;
        let mc = max_ctx as u32;
        let mask_ptr: CuDevicePtr = mask.unwrap_or(0);
        let mut args: [*mut c_void; 10] = [
            &out as *const _ as *mut c_void,
            &q_eff as *const _ as *mut c_void,
            &cache as *const _ as *mut c_void,
            &mask_ptr as *const _ as *mut c_void,
            &nh as *const _ as *mut c_void,
            &qt as *const _ as *mut c_void,
            &kl as *const _ as *mut c_void,
            &sl as *const _ as *mut c_void,
            &mc as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
        ];
        self.ctx.launch(
            self.k_mla_attn_decode_f32,
            (nh, 1, 1),
            (128, 1, 1),
            0,
            self.ctx.compute_stream,
            &mut args,
        )
    }

    pub fn argmax_f32(&self, out_idx: CuDevicePtr, logits: CuDevicePtr, n: usize) -> Result<(), String> {
        self.argmax_batch_f32(out_idx, logits, n, 1)
    }

    pub fn argmax_batch_f32(
        &self,
        out_idx: CuDevicePtr,
        logits: CuDevicePtr,
        n: usize,
        batch: usize,
    ) -> Result<(), String> {
        if batch == 0 {
            return Ok(());
        }
        let nu = n as u32;
        let bu = batch as u32;
        let mut args: [*mut c_void; 3] = [
            &out_idx as *const _ as *mut c_void,
            &logits as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_argmax_f32, (1, bu, 1), (1024, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn repeat_penalty_f32(
        &self,
        logits: CuDevicePtr,
        pairs: CuDevicePtr,
        n_pairs: usize,
        n_logits: usize,
        penalty: f32,
    ) -> Result<(), String> {
        debug_assert!(n_pairs <= 64);
        let np = n_pairs as u32;
        let nl = n_logits as u32;
        let mut args: [*mut c_void; 5] = [
            &logits as *const _ as *mut c_void,
            &pairs as *const _ as *mut c_void,
            &np as *const _ as *mut c_void,
            &nl as *const _ as *mut c_void,
            &penalty as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_repeat_penalty_f32, (1, 1, 1), (64, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn quantize_q8_32(&self, x: CuDevicePtr, cols: usize) -> Result<(), String> {
        let cu = cols as u32;
        let nb = cu / 32;
        let sp = self._q8_scales.ptr;
        let vp = self._q8_vals.ptr;
        let mut args: [*mut c_void; 4] = [
            &x as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_quant_q8_32_f32, (nb.div_ceil(8), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn gemv_prequant(
        &self,
        qt: QuantType,
        w: CuDevicePtr,
        x: CuDevicePtr,
        y: CuDevicePtr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.gemv_dispatch(qt, w, x, y, rows, cols, true)
    }

    pub fn gemv(
        &self,
        qt: QuantType,
        w: CuDevicePtr,
        x: CuDevicePtr,
        y: CuDevicePtr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.gemv_dispatch(qt, w, x, y, rows, cols, false)
    }

    fn gemv_dispatch(
        &self,
        qt: QuantType,
        w: CuDevicePtr,
        x: CuDevicePtr,
        y: CuDevicePtr,
        rows: usize,
        cols: usize,
        prequant: bool,
    ) -> Result<(), String> {
        let ru = rows as u32;
        let cu = cols as u32;
        let grid = (ru.div_ceil(4), 1, 1);

        // Fast Blackwell dp4a + shared-memory LUT path for IQ* (32w/t, 8 rows/CTA) and IQ4_XS/Q5_K (2 rows/warp, 16 rows/CTA)!
        if cols % 256 == 0 && cols <= 65_536 {
            let grid8 = (ru.div_ceil(8), 1, 1);
            let grid16 = (ru.div_ceil(16), 1, 1);
            let sp = self._q8_scales.ptr;
            let vp = self._q8_vals.ptr;
            match qt {
                QuantType::IQ2_XXS | QuantType::IQ2_XS | QuantType::IQ3_XXS => {
                    if !prequant {
                        self.quantize_q8_32(x, cols)?;
                    }
                    let (func, gptr) = match qt {
                        QuantType::IQ2_XXS => (self.k_gemv_iq2_xxs_dp4a, self._iq2_grid.ptr),
                        QuantType::IQ2_XS => (self.k_gemv_iq2_xs_dp4a, self._iq2xs_grid.ptr),
                        QuantType::IQ3_XXS => (self.k_gemv_iq3_xxs_dp4a, self._iq3xxs_grid.ptr),
                        _ => unreachable!(),
                    };
                    let kptr = self._ksigns.ptr;
                    let mut args: [*mut c_void; 8] = [
                        &w as *const _ as *mut c_void,
                        &sp as *const _ as *mut c_void,
                        &vp as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &gptr as *const _ as *mut c_void,
                        &kptr as *const _ as *mut c_void,
                        &ru as *const _ as *mut c_void,
                        &cu as *const _ as *mut c_void,
                    ];
                    return self.ctx.launch(func, grid8, (256, 1, 1), 0, self.ctx.compute_stream, &mut args);
                }
                QuantType::IQ2_S | QuantType::IQ3_S | QuantType::IQ4_XS => {
                    if !prequant {
                        self.quantize_q8_32(x, cols)?;
                    }
                    let (func, gptr, grd, blk) = match qt {
                        QuantType::IQ2_S => (self.k_gemv_iq2_s_dp4a, self._iq2s_grid.ptr, grid8, 256u32),
                        QuantType::IQ3_S => (self.k_gemv_iq3_s_dp4a, self._iq3s_grid.ptr, grid8, 256u32),
                        QuantType::IQ4_XS if rows <= 512 => (self.k_gemv_iq4_xs_1r_dp4a, self._iq4nl_vals.ptr, (ru.div_ceil(4), 1, 1), 128u32),
                        QuantType::IQ4_XS => (self.k_gemv_iq4_xs_dp4a, self._iq4nl_vals.ptr, grid16, 256u32),
                        _ => unreachable!(),
                    };
                    let mut args: [*mut c_void; 7] = [
                        &w as *const _ as *mut c_void,
                        &sp as *const _ as *mut c_void,
                        &vp as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &gptr as *const _ as *mut c_void,
                        &ru as *const _ as *mut c_void,
                        &cu as *const _ as *mut c_void,
                    ];
                    return self.ctx.launch(func, grd, (blk, 1, 1), 0, self.ctx.compute_stream, &mut args);
                }
                QuantType::Q5_K | QuantType::Q4_K | QuantType::Q6_K => {
                    if !prequant {
                        self.quantize_q8_32(x, cols)?;
                    }
                    let mut args: [*mut c_void; 6] = [
                        &w as *const _ as *mut c_void,
                        &sp as *const _ as *mut c_void,
                        &vp as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &ru as *const _ as *mut c_void,
                        &cu as *const _ as *mut c_void,
                    ];
                    let (f_2r, f_1r) = match qt {
                        QuantType::Q5_K => (self.k_gemv_q5_k_dp4a, self.k_gemv_q5_k_1r_dp4a),
                        QuantType::Q4_K => (self.k_gemv_q4_k_dp4a, self.k_gemv_q4_k_1r_dp4a),
                        QuantType::Q6_K => (self.k_gemv_q6_k_dp4a, self.k_gemv_q6_k_1r_dp4a),
                        _ => unreachable!(),
                    };
                    if rows <= 512 {
                        return self.ctx.launch(f_1r, (ru.div_ceil(4), 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args);
                    }
                    return self.ctx.launch(f_2r, grid16, (256, 1, 1), 0, self.ctx.compute_stream, &mut args);
                }
                QuantType::Q2_K => {
                    if !prequant {
                        self.quantize_q8_32(x, cols)?;
                    }
                    let mut args: [*mut c_void; 6] = [
                        &w as *const _ as *mut c_void,
                        &sp as *const _ as *mut c_void,
                        &vp as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &ru as *const _ as *mut c_void,
                        &cu as *const _ as *mut c_void,
                    ];
                    return self.ctx.launch(self.k_gemv_q2_k_dp4a, grid16, (256, 1, 1), 0, self.ctx.compute_stream, &mut args);
                }
                _ => {}
            }
        }
        if cols % 32 == 0 && cols <= 65_536 && matches!(qt, QuantType::Q8_0 | QuantType::Q4_0) {
            if !prequant {
                self.quantize_q8_32(x, cols)?;
            }
            let sp = self._q8_scales.ptr;
            let vp = self._q8_vals.ptr;
            let func = match qt {
                QuantType::Q8_0 => self.k_gemv_q8_0_dp4a,
                QuantType::Q4_0 => self.k_gemv_q4_0_dp4a,
                _ => unreachable!(),
            };
            let mut args: [*mut c_void; 6] = [
                &w as *const _ as *mut c_void,
                &sp as *const _ as *mut c_void,
                &vp as *const _ as *mut c_void,
                &y as *const _ as *mut c_void,
                &ru as *const _ as *mut c_void,
                &cu as *const _ as *mut c_void,
            ];
            return self.ctx.launch(func, (ru.div_ceil(16), 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args);
        }
        match qt {
            QuantType::IQ2_XXS | QuantType::IQ2_XS | QuantType::IQ3_XXS => {
                let (func, gptr) = match qt {
                    QuantType::IQ2_XXS => (self.k_gemv_iq2_xxs, self._iq2_grid.ptr),
                    QuantType::IQ2_XS => (self.k_gemv_iq2_xs, self._iq2xs_grid.ptr),
                    QuantType::IQ3_XXS => (self.k_gemv_iq3_xxs, self._iq3xxs_grid.ptr),
                    _ => unreachable!(),
                };
                let kptr = self._ksigns.ptr;
                let mut args: [*mut c_void; 7] = [
                    &w as *const _ as *mut c_void,
                    &x as *const _ as *mut c_void,
                    &y as *const _ as *mut c_void,
                    &gptr as *const _ as *mut c_void,
                    &kptr as *const _ as *mut c_void,
                    &ru as *const _ as *mut c_void,
                    &cu as *const _ as *mut c_void,
                ];
                return self.ctx.launch(func, grid, (128, 1, 1), 0, self.ctx.compute_stream, &mut args);
            }
            QuantType::IQ4_NL => {
                let gptr = self._iq4nl_vals.ptr;
                let mut args: [*mut c_void; 6] = [
                    &w as *const _ as *mut c_void,
                    &x as *const _ as *mut c_void,
                    &y as *const _ as *mut c_void,
                    &gptr as *const _ as *mut c_void,
                    &ru as *const _ as *mut c_void,
                    &cu as *const _ as *mut c_void,
                ];
                return self.ctx.launch(self.k_gemv_iq4_nl, grid, (128, 1, 1), 0, self.ctx.compute_stream, &mut args);
            }
            QuantType::IQ2_S | QuantType::IQ3_S | QuantType::IQ4_XS => {
                let (func, gptr) = match qt {
                    QuantType::IQ2_S => (self.k_gemv_iq2_s, self._iq2s_grid.ptr),
                    QuantType::IQ3_S => (self.k_gemv_iq3_s, self._iq3s_grid.ptr),
                    QuantType::IQ4_XS => (self.k_gemv_iq4_xs, self._iq4nl_vals.ptr),
                    _ => unreachable!(),
                };
                let mut args: [*mut c_void; 6] = [
                    &w as *const _ as *mut c_void,
                    &x as *const _ as *mut c_void,
                    &y as *const _ as *mut c_void,
                    &gptr as *const _ as *mut c_void,
                    &ru as *const _ as *mut c_void,
                    &cu as *const _ as *mut c_void,
                ];
                return self.ctx.launch(func, grid, (128, 1, 1), 0, self.ctx.compute_stream, &mut args);
            }
            _ => {}
        }
        let f = match qt {
            QuantType::F32 => self.k_gemv_f32,
            QuantType::F16 => self.k_gemv_f16,
            QuantType::BF16 => self.k_gemv_bf16,
            QuantType::Q4_0 => self.k_gemv_q4_0,
            QuantType::Q8_0 => self.k_gemv_q8_0,
            QuantType::Q2_K => self.k_gemv_q2_k,
            QuantType::Q4_K => self.k_gemv_q4_k,
            QuantType::Q5_K => self.k_gemv_q5_k,
            QuantType::Q6_K => self.k_gemv_q6_k,
            _ => unreachable!(),
        };
        let mut args: [*mut c_void; 5] = [
            &w as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &y as *const _ as *mut c_void,
            &ru as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
        ];
        self.ctx.launch(f, grid, (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    // ---- Phase 2 Batched Multi-Token Prefill & Speculative Verify Dispatch ----

    pub fn quantize_q8_32_batch(&self, x: CuDevicePtr, cols: usize, batch: usize) -> Result<(), String> {
        let nb = (cols / 32) as u32;
        let cu = cols as u32;
        let bu = batch as u32;
        let sp = self._q8_scales.ptr;
        let vp = self._q8_vals.ptr;
        let mut args: [*mut c_void; 5] = [
            &x as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &bu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_quant_q8_32_batch_f32, (nb.div_ceil(8), bu, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn rmsnorm_quant_q8_32_batch_f32(&self, x: CuDevicePtr, w: CuDevicePtr, cols: usize, eps: f32, batch: usize) -> Result<(), String> {
        let cu = cols as u32;
        let bu = batch as u32;
        let sp = self._q8_scales.ptr;
        let vp = self._q8_vals.ptr;
        let mut args: [*mut c_void; 7] = [
            &x as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &bu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_rmsnorm_quant_q8_32_batch_f32, (bu, 1, 1), (1024, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn rmsnorm_add_batch_f32(&self, dst: CuDevicePtr, x: CuDevicePtr, w: CuDevicePtr, cols: usize, eps: f32, batch: usize) -> Result<(), String> {
        let cu = cols as u32;
        let bu = batch as u32;
        let mut args: [*mut c_void; 6] = [
            &dst as *const _ as *mut c_void,
            &x as *const _ as *mut c_void,
            &w as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &bu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_rmsnorm_add_batch_f32, (bu, 1, 1), (1024, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn rmsnorm_add_norm_q8_32_batch_f32(
        &self,
        x: CuDevicePtr,
        proj: CuDevicePtr,
        post_w: CuDevicePtr,
        pre_w: CuDevicePtr,
        cols: usize,
        eps_post: f32,
        eps_pre: f32,
        batch: usize,
    ) -> Result<(), String> {
        let cu = cols as u32;
        let bu = batch as u32;
        let sp = self._q8_scales.ptr;
        let vp = self._q8_vals.ptr;
        let mut args: [*mut c_void; 10] = [
            &x as *const _ as *mut c_void,
            &proj as *const _ as *mut c_void,
            &post_w as *const _ as *mut c_void,
            &pre_w as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &eps_post as *const _ as *mut c_void,
            &eps_pre as *const _ as *mut c_void,
            &bu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_rmsnorm_add_norm_q8_32_batch_f32, (bu, 1, 1), (1024, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn silu_mul_quant_q8_32_batch_f32(&self, gate: CuDevicePtr, up: CuDevicePtr, cols: usize, batch: usize) -> Result<(), String> {
        let nb = (cols / 32) as u32;
        let cu = cols as u32;
        let bu = batch as u32;
        let sp = self._q8_scales.ptr;
        let vp = self._q8_vals.ptr;
        let mut args: [*mut c_void; 6] = [
            &gate as *const _ as *mut c_void,
            &up as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &bu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_silu_mul_quant_q8_32_batch_f32, (nb.div_ceil(8), bu, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn sigmoid_mul_quant_q8_32_batch_f32(&self, x: CuDevicePtr, gate: CuDevicePtr, cols: usize, batch: usize) -> Result<(), String> {
        let nb = (cols / 32) as u32;
        let cu = cols as u32;
        let bu = batch as u32;
        let sp = self._q8_scales.ptr;
        let vp = self._q8_vals.ptr;
        let mut args: [*mut c_void; 6] = [
            &x as *const _ as *mut c_void,
            &gate as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &bu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_sigmoid_mul_quant_q8_32_batch_f32, (nb.div_ceil(8), bu, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn rope_batch_f32(
        &self,
        x: CuDevicePtr,
        hdim: usize,
        nheads: usize,
        start_pos: usize,
        nrot: usize,
        freq_base: f32,
        neox: bool,
        batch: usize,
    ) -> Result<(), String> {
        let hdu = hdim as u32;
        let nhu = nheads as u32;
        let spu = start_pos as u32;
        let nru = nrot as u32;
        let nu = if neox { 1u32 } else { 0u32 };
        let bu = batch as u32;
        let mut args: [*mut c_void; 8] = [
            &x as *const _ as *mut c_void,
            &hdu as *const _ as *mut c_void,
            &nhu as *const _ as *mut c_void,
            &spu as *const _ as *mut c_void,
            &nru as *const _ as *mut c_void,
            &freq_base as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
            &bu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_rope_batch_f32, (nhu, bu, 1), (64, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn kv_store_batch_q(
        &self,
        kvq: KvQuant,
        kcache: CuDevicePtr,
        vcache: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        nkv: usize,
        hdim: usize,
        max_ctx: usize,
        start_pos: usize,
        batch: usize,
    ) -> Result<(), String> {
        let kvq = kvq.effective_for(hdim);
        let nku = nkv as u32;
        let hdu = hdim as u32;
        let mcu = max_ctx as u32;
        let spu = start_pos as u32;
        let bu = batch as u32;
        let (func, gx, bx) = match kvq {
            KvQuant::F16 => (self.k_kv_store_batch_f16, (nku * hdu).div_ceil(128), 128u32),
            KvQuant::Q8_0 => (self.k_kv_store_batch_q8_0, nku * (hdu / 32), 32u32),
            KvQuant::Q4_0 => (self.k_kv_store_batch_q4_0, nku * (hdu / 32), 32u32),
        };
        let mut args: [*mut c_void; 9] = [
            &kcache as *const _ as *mut c_void,
            &vcache as *const _ as *mut c_void,
            &k as *const _ as *mut c_void,
            &v as *const _ as *mut c_void,
            &nku as *const _ as *mut c_void,
            &hdu as *const _ as *mut c_void,
            &mcu as *const _ as *mut c_void,
            &spu as *const _ as *mut c_void,
            &bu as *const _ as *mut c_void,
        ];
        self.ctx.launch(func, (gx, bu, 1), (bx, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn attn_prefill_batch_q(
        &self,
        kvq: KvQuant,
        out: CuDevicePtr,
        q: CuDevicePtr,
        kcache: CuDevicePtr,
        vcache: CuDevicePtr,
        nhead: usize,
        nkv: usize,
        hdim: usize,
        start_pos: usize,
        batch: usize,
        scale: f32,
        window: usize,
    ) -> Result<(), String> {
        let kvq = kvq.effective_for(hdim);
        let nhu = nhead as u32;
        let nku = nkv as u32;
        let hdu = hdim as u32;
        let spu = start_pos as u32;
        let bu = batch as u32;
        let wu = window as u32;
        let func = match (kvq, hdim == 128 && (q & 15) == 0 && (out & 15) == 0) {
            (KvQuant::F16, true) => self.k_flash_attn_prefill_batch_f16_hd128,
            (KvQuant::Q8_0, true) => self.k_flash_attn_prefill_batch_q8_0_hd128,
            (KvQuant::Q4_0, true) => self.k_flash_attn_prefill_batch_q4_0_hd128,
            (KvQuant::F16, false) => self.k_attn_prefill_batch_f16,
            (KvQuant::Q8_0, false) => self.k_attn_prefill_batch_q8_0,
            (KvQuant::Q4_0, false) => self.k_attn_prefill_batch_q4_0,
        };
        let mut args: [*mut c_void; 11] = [
            &out as *const _ as *mut c_void,
            &q as *const _ as *mut c_void,
            &kcache as *const _ as *mut c_void,
            &vcache as *const _ as *mut c_void,
            &nhu as *const _ as *mut c_void,
            &nku as *const _ as *mut c_void,
            &hdu as *const _ as *mut c_void,
            &spu as *const _ as *mut c_void,
            &bu as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &wu as *const _ as *mut c_void,
        ];
        self.ctx.launch(func, (nhu, bu, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
    }

    pub fn gemm_prequant(
        &self,
        qt: QuantType,
        w: CuDevicePtr,
        x: CuDevicePtr,
        y: CuDevicePtr,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), String> {
        if batch == 1 {
            return self.gemv_prequant(qt, w, x, y, rows, cols);
        }
        debug_assert!(batch <= crate::ptx_batch::MAX_BATCH_Q8);
        if Self::is_dp4a_supported(qt, cols) && rows <= 520_000 {
            let ru = rows as u32;
            let cu = cols as u32;
            let bu = batch as u32;
            let sp = self._q8_scales.ptr;
            let vp = self._q8_vals.ptr;
            // Blackwell/Ampere/Ada/Hopper INT8 Tensor Core MMQ (`mma.sync.m16n8k32`, per-quant tuned `N_CTA`)!
            if self.use_tc {
                let grid_tc = (bu.div_ceil(crate::ptx_mma::n_cta_for(qt)), ru.div_ceil(64), 1);
                match qt {
                    QuantType::IQ2_XXS | QuantType::IQ2_XS | QuantType::IQ3_XXS => {
                        let (func, gptr) = match qt {
                            QuantType::IQ2_XXS => (self.k_mmq_iq2_xxs_tc, self._iq2_grid.ptr),
                            QuantType::IQ2_XS => (self.k_mmq_iq2_xs_tc, self._iq2xs_grid.ptr),
                            QuantType::IQ3_XXS => (self.k_mmq_iq3_xxs_tc, self._iq3xxs_grid.ptr),
                            _ => unreachable!(),
                        };
                        let kptr = self._ksigns.ptr;
                        let mut args: [*mut c_void; 9] = [
                            &w as *const _ as *mut c_void,
                            &sp as *const _ as *mut c_void,
                            &vp as *const _ as *mut c_void,
                            &y as *const _ as *mut c_void,
                            &gptr as *const _ as *mut c_void,
                            &kptr as *const _ as *mut c_void,
                            &ru as *const _ as *mut c_void,
                            &cu as *const _ as *mut c_void,
                            &bu as *const _ as *mut c_void,
                        ];
                        return self.ctx.launch(func, grid_tc, (128, 1, 1), 0, self.ctx.compute_stream, &mut args);
                    }
                    QuantType::IQ2_S | QuantType::IQ3_S | QuantType::IQ4_XS => {
                        let (func, gptr) = match qt {
                            QuantType::IQ2_S => (self.k_mmq_iq2_s_tc, self._iq2s_grid.ptr),
                            QuantType::IQ3_S => (self.k_mmq_iq3_s_tc, self._iq3s_grid.ptr),
                            QuantType::IQ4_XS => (self.k_mmq_iq4_xs_tc, self._iq4nl_vals.ptr),
                            _ => unreachable!(),
                        };
                        let mut args: [*mut c_void; 8] = [
                            &w as *const _ as *mut c_void,
                            &sp as *const _ as *mut c_void,
                            &vp as *const _ as *mut c_void,
                            &y as *const _ as *mut c_void,
                            &gptr as *const _ as *mut c_void,
                            &ru as *const _ as *mut c_void,
                            &cu as *const _ as *mut c_void,
                            &bu as *const _ as *mut c_void,
                        ];
                        return self.ctx.launch(func, grid_tc, (128, 1, 1), 0, self.ctx.compute_stream, &mut args);
                    }
                    QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K | QuantType::Q2_K | QuantType::Q8_0 | QuantType::Q4_0 => {
                        let func = match qt {
                            QuantType::Q4_K => self.k_mmq_q4_k_tc,
                            QuantType::Q5_K => self.k_mmq_q5_k_tc,
                            QuantType::Q6_K => self.k_mmq_q6_k_tc,
                            QuantType::Q2_K => self.k_mmq_q2_k_tc,
                            QuantType::Q8_0 => self.k_mmq_q8_0_tc,
                            QuantType::Q4_0 => self.k_mmq_q4_0_tc,
                            _ => unreachable!(),
                        };
                        let mut args: [*mut c_void; 7] = [
                            &w as *const _ as *mut c_void,
                            &sp as *const _ as *mut c_void,
                            &vp as *const _ as *mut c_void,
                            &y as *const _ as *mut c_void,
                            &ru as *const _ as *mut c_void,
                            &cu as *const _ as *mut c_void,
                            &bu as *const _ as *mut c_void,
                        ];
                        return self.ctx.launch(func, grid_tc, (128, 1, 1), 0, self.ctx.compute_stream, &mut args);
                    }
                    _ => {}
                }
            }
            let grid = (bu.div_ceil(8), ru.div_ceil(8), 1);
            match qt {
                QuantType::IQ2_XXS | QuantType::IQ2_XS | QuantType::IQ3_XXS => {
                    let (func, gptr) = match qt {
                        QuantType::IQ2_XXS => (self.k_gemm_iq2_xxs_dp4a, self._iq2_grid.ptr),
                        QuantType::IQ2_XS => (self.k_gemm_iq2_xs_dp4a, self._iq2xs_grid.ptr),
                        QuantType::IQ3_XXS => (self.k_gemm_iq3_xxs_dp4a, self._iq3xxs_grid.ptr),
                        _ => unreachable!(),
                    };
                    let kptr = self._ksigns.ptr;
                    let mut args: [*mut c_void; 9] = [
                        &w as *const _ as *mut c_void,
                        &sp as *const _ as *mut c_void,
                        &vp as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &gptr as *const _ as *mut c_void,
                        &kptr as *const _ as *mut c_void,
                        &ru as *const _ as *mut c_void,
                        &cu as *const _ as *mut c_void,
                        &bu as *const _ as *mut c_void,
                    ];
                    return self.ctx.launch(func, grid, (256, 1, 1), 0, self.ctx.compute_stream, &mut args);
                }
                QuantType::IQ2_S | QuantType::IQ3_S | QuantType::IQ4_XS => {
                    let (func, gptr) = match qt {
                        QuantType::IQ2_S => (self.k_gemm_iq2_s_dp4a, self._iq2s_grid.ptr),
                        QuantType::IQ3_S => (self.k_gemm_iq3_s_dp4a, self._iq3s_grid.ptr),
                        QuantType::IQ4_XS => (self.k_gemm_iq4_xs_dp4a, self._iq4nl_vals.ptr),
                        _ => unreachable!(),
                    };
                    let mut args: [*mut c_void; 8] = [
                        &w as *const _ as *mut c_void,
                        &sp as *const _ as *mut c_void,
                        &vp as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &gptr as *const _ as *mut c_void,
                        &ru as *const _ as *mut c_void,
                        &cu as *const _ as *mut c_void,
                        &bu as *const _ as *mut c_void,
                    ];
                    return self.ctx.launch(func, grid, (256, 1, 1), 0, self.ctx.compute_stream, &mut args);
                }
                QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K | QuantType::Q2_K | QuantType::Q8_0 | QuantType::Q4_0 => {
                    let func = match qt {
                        QuantType::Q4_K => self.k_gemm_q4_k_dp4a,
                        QuantType::Q5_K => self.k_gemm_q5_k_dp4a,
                        QuantType::Q6_K => self.k_gemm_q6_k_dp4a,
                        QuantType::Q2_K => self.k_gemm_q2_k_dp4a,
                        QuantType::Q8_0 => self.k_gemm_q8_0_dp4a,
                        QuantType::Q4_0 => self.k_gemm_q4_0_dp4a,
                        _ => unreachable!(),
                    };
                    let mut args: [*mut c_void; 7] = [
                        &w as *const _ as *mut c_void,
                        &sp as *const _ as *mut c_void,
                        &vp as *const _ as *mut c_void,
                        &y as *const _ as *mut c_void,
                        &ru as *const _ as *mut c_void,
                        &cu as *const _ as *mut c_void,
                        &bu as *const _ as *mut c_void,
                    ];
                    return self.ctx.launch(func, grid, (256, 1, 1), 0, self.ctx.compute_stream, &mut args);
                }
                _ => {}
            }
        }
        // Fallback for float/non-dp4a tensors: run gemv per token
        for b in 0..batch {
            let xb = x + (b * cols * 4) as u64;
            let yb = y + (b * rows * 4) as u64;
            self.gemv(qt, w, xb, yb, rows, cols)?;
        }
        Ok(())
    }

    pub fn gemm(
        &self,
        qt: QuantType,
        w: CuDevicePtr,
        x: CuDevicePtr,
        y: CuDevicePtr,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), String> {
        if batch == 1 {
            return self.gemv(qt, w, x, y, rows, cols);
        }
        if Self::is_dp4a_supported(qt, cols) && rows <= 520_000 {
            self.quantize_q8_32_batch(x, cols, batch)?;
            return self.gemm_prequant(qt, w, x, y, rows, cols, batch);
        }
        for b in 0..batch {
            let xb = x + (b * cols * 4) as u64;
            let yb = y + (b * rows * 4) as u64;
            self.gemv(qt, w, xb, yb, rows, cols)?;
        }
        Ok(())
    }
}

fn build_ptx_gemv_dp4a_ext() -> String {
    let mut s = String::with_capacity(32 * 1024);
    s.push_str(&ptx_gemv_q4_k_dp4a("gemv_q4_k_dp4a", true));
    s.push_str(&ptx_gemv_q4_k_dp4a("gemv_q4_k_1r_dp4a", false));
    s.push_str(&ptx_gemv_q6_k_dp4a("gemv_q6_k_dp4a", true));
    s.push_str(&ptx_gemv_q6_k_dp4a("gemv_q6_k_1r_dp4a", false));
    s.push_str(PTX_GEMV_Q2K_Q80_Q40_DP4A);
    s
}

fn ptx_gemv_q4_k_dp4a(name: &str, two_rows: bool) -> String {
    let row_setup = if two_rows {
        r#"    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    shl.b32 %r5, %r5, 1;          // row_a
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    add.u32 %r4, %r5, 1;          // row_b
    setp.lt.u32 %p1, %r4, %r0;    // has_b"#
    } else {
        r#"    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;  // row_a
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    setp.eq.u32 %p1, %r0, 0;"#
    };
    let row_b_block = if two_rows {
        r#"    @!%p1 bra NEXT_BLK;
    cvt.f32.f16 %f2, %h2;
    cvt.f32.f16 %f3, %h3;
    @%p2 bra SC_LO_B;
    add.u32 %r16, %r10, 8; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd11, %rd8;
    ld.global.cs.u8 %r19, [%rd8];
    ld.global.cs.u8 %r20, [%rd8+1];
    cvt.u64.u32 %rd8, %r10; add.u64 %rd8, %rd11, %rd8;
    ld.global.cs.u8 %r21, [%rd8];
    ld.global.cs.u8 %r22, [%rd8+1];
    ld.global.cs.u8 %r23, [%rd8+4];
    ld.global.cs.u8 %r24, [%rd8+5];
    and.b32 %r25, %r19, 15; shr.u32 %r26, %r21, 6; shl.b32 %r26, %r26, 4; or.b32 %r25, %r25, %r26;
    shr.u32 %r27, %r19, 4;  shr.u32 %r26, %r23, 6; shl.b32 %r26, %r26, 4; or.b32 %r27, %r27, %r26;
    and.b32 %r30, %r20, 15; shr.u32 %r26, %r22, 6; shl.b32 %r26, %r26, 4; or.b32 %r30, %r30, %r26;
    shr.u32 %r31, %r20, 4;  shr.u32 %r26, %r24, 6; shl.b32 %r26, %r26, 4; or.b32 %r31, %r31, %r26;
    bra SC_DONE_B;
SC_LO_B:
    add.u32 %r16, %r10, 4; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd11, %rd8;
    ld.global.cs.u8 %r25, [%rd8];   and.b32 %r25, %r25, 63;
    ld.global.cs.u8 %r30, [%rd8+1]; and.b32 %r30, %r30, 63;
    ld.global.cs.u8 %r27, [%rd8+4]; and.b32 %r27, %r27, 63;
    ld.global.cs.u8 %r31, [%rd8+5]; and.b32 %r31, %r31, 63;
SC_DONE_B:
    cvt.rn.f32.u32 %f4, %r25; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r27; mul.f32 %f5, %f5, %f3;
    cvt.rn.f32.u32 %f6, %r30; mul.f32 %f6, %f6, %f2;
    cvt.rn.f32.u32 %f7, %r31; mul.f32 %f7, %f7, %f3;
    and.b32 %r37, %r35, 0x0F0F0F0F;
    shr.u32 %r39, %r35, 4; and.b32 %r39, %r39, 0x0F0F0F0F;
    dp4a.s32.s32 %rs0, %r37, %r17, 0;
    dp4a.s32.s32 %rs1, %r39, %r18, 0;
    cvt.rn.f32.s32 %f12, %rs0; mul.f32 %f12, %f12, %f4;
    fma.rn.f32 %f12, %f10, %f5, %f12;
    fma.rn.f32 %f1, %f12, %f8, %f1;
    cvt.rn.f32.s32 %f13, %rs1; mul.f32 %f13, %f13, %f6;
    fma.rn.f32 %f13, %f11, %f7, %f13;
    fma.rn.f32 %f1, %f13, %f9, %f1;"#
    } else {
        ""
    };
    let red_b = if two_rows {
        r#"    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f14;
    and.pred %p4, %p0, %p1;
    @%p4 st.global.f32 [%rd8+4], %f1;"#
    } else {
        ""
    };
    format!(
        r#"
.visible .entry {name}(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {{
    // Q4_K (256 elems / 144B, 16B aligned): d(2), dmin(2), scales(12), qs(128).
    .reg .pred %p<5>;
    .reg .u32 %r<42>;
    .reg .s32 %rs<6>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h<4>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
{row_setup}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 144;
    mul.wide.u32 %rd4, %r5, %r7;
    add.u64 %rd5, %rd0, %rd4;
    cvt.u64.u32 %rd4, %r7;
    add.u64 %rd11, %rd5, %rd4;
    shr.u32 %r8, %r3, 3;          // chunk 0..3
    and.b32 %r9, %r3, 7;          // sub 0..7
    shl.b32 %r10, %r8, 1;         // is0 = chunk * 2
    shl.b32 %r11, %r8, 5;
    shl.b32 %r12, %r9, 2;
    add.u32 %r33, %r11, %r12;
    add.u32 %r33, %r33, 16;       // qs byte off in [16..144]
    shl.b32 %r14, %r8, 6;
    add.u32 %r14, %r14, %r12;     // x off lo
    mul.wide.u32 %rd6, %r10, 4; add.u64 %rd6, %rd1, %rd6;
    cvt.u64.u32 %rd7, %r14; add.u64 %rd7, %rd2, %rd7;
    setp.lt.u32 %p2, %r10, 4;
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r15, 0;
BLK_LOOP:
    setp.ge.u32 %p3, %r15, %r6;
    @%p3 bra RED;
    ld.global.nc.u32 %r17, [%rd7];
    ld.global.nc.u32 %r18, [%rd7+32];
    ld.global.nc.f32 %f8, [%rd6];
    ld.global.nc.f32 %f9, [%rd6+4];
    dp4a.s32.s32 %rs4, 0x01010101, %r17, 0;
    dp4a.s32.s32 %rs5, 0x01010101, %r18, 0;
    cvt.rn.f32.s32 %f10, %rs4;
    cvt.rn.f32.s32 %f11, %rs5;
    neg.f32 %f10, %f10;
    neg.f32 %f11, %f11;
    cvt.u64.u32 %rd12, %r33;
    ld.global.cs.b16 %h0, [%rd5];
    ld.global.cs.b16 %h1, [%rd5+2];
    add.u64 %rd8, %rd5, %rd12; ld.global.cs.u32 %r28, [%rd8];
    @%p1 ld.global.cs.b16 %h2, [%rd11];
    @%p1 ld.global.cs.b16 %h3, [%rd11+2];
    @%p1 add.u64 %rd8, %rd11, %rd12;
    @%p1 ld.global.cs.u32 %r35, [%rd8];
    cvt.f32.f16 %f2, %h0;
    cvt.f32.f16 %f3, %h1;
    @%p2 bra SC_LO_A;
    add.u32 %r16, %r10, 8; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u8 %r19, [%rd8];
    ld.global.cs.u8 %r20, [%rd8+1];
    cvt.u64.u32 %rd8, %r10; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u8 %r21, [%rd8];
    ld.global.cs.u8 %r22, [%rd8+1];
    ld.global.cs.u8 %r23, [%rd8+4];
    ld.global.cs.u8 %r24, [%rd8+5];
    and.b32 %r25, %r19, 15; shr.u32 %r26, %r21, 6; shl.b32 %r26, %r26, 4; or.b32 %r25, %r25, %r26;
    shr.u32 %r27, %r19, 4;  shr.u32 %r26, %r23, 6; shl.b32 %r26, %r26, 4; or.b32 %r27, %r27, %r26;
    and.b32 %r30, %r20, 15; shr.u32 %r26, %r22, 6; shl.b32 %r26, %r26, 4; or.b32 %r30, %r30, %r26;
    shr.u32 %r31, %r20, 4;  shr.u32 %r26, %r24, 6; shl.b32 %r26, %r26, 4; or.b32 %r31, %r31, %r26;
    bra SC_DONE_A;
SC_LO_A:
    add.u32 %r16, %r10, 4; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd5, %rd8;
    ld.global.cs.u8 %r25, [%rd8];   and.b32 %r25, %r25, 63;
    ld.global.cs.u8 %r30, [%rd8+1]; and.b32 %r30, %r30, 63;
    ld.global.cs.u8 %r27, [%rd8+4]; and.b32 %r27, %r27, 63;
    ld.global.cs.u8 %r31, [%rd8+5]; and.b32 %r31, %r31, 63;
SC_DONE_A:
    cvt.rn.f32.u32 %f4, %r25; mul.f32 %f4, %f4, %f2;
    cvt.rn.f32.u32 %f5, %r27; mul.f32 %f5, %f5, %f3;
    cvt.rn.f32.u32 %f6, %r30; mul.f32 %f6, %f6, %f2;
    cvt.rn.f32.u32 %f7, %r31; mul.f32 %f7, %f7, %f3;
    and.b32 %r37, %r28, 0x0F0F0F0F;
    shr.u32 %r39, %r28, 4; and.b32 %r39, %r39, 0x0F0F0F0F;
    dp4a.s32.s32 %rs0, %r37, %r17, 0;
    dp4a.s32.s32 %rs1, %r39, %r18, 0;
    cvt.rn.f32.s32 %f12, %rs0; mul.f32 %f12, %f12, %f4;
    fma.rn.f32 %f12, %f10, %f5, %f12;
    fma.rn.f32 %f0, %f12, %f8, %f0;
    cvt.rn.f32.s32 %f13, %rs1; mul.f32 %f13, %f13, %f6;
    fma.rn.f32 %f13, %f11, %f7, %f13;
    fma.rn.f32 %f0, %f13, %f9, %f0;
{row_b_block}
NEXT_BLK:
    add.u64 %rd5, %rd5, 144;
    add.u64 %rd11, %rd11, 144;
    add.u64 %rd6, %rd6, 32;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r15, %r15, 1;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f14, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f14;
    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p0, %r3, 0;
    @%p0 st.global.f32 [%rd8], %f0;
{red_b}
DONE:
    ret;
}}
"#
    )
}

fn ptx_gemv_q6_k_dp4a(name: &str, two_rows: bool) -> String {
    let row_setup = if two_rows {
        r#"    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    shl.b32 %r5, %r5, 1;          // row_a
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    add.u32 %r4, %r5, 1;
    setp.lt.u32 %p1, %r4, %r0;    // has_b"#
    } else {
        r#"    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 4, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    setp.eq.u32 %p1, %r0, 0;"#
    };
    let row_b_block = if two_rows {
        r#"    @!%p1 bra NEXT_BLK;
    ld.global.cs.b16 %h0, [%rd11+208];
    cvt.f32.f16 %f2, %h0;
    add.u64 %rd8, %rd11, %rd12;
    ld.global.cs.u16 %r20, [%rd8]; ld.global.cs.u16 %r21, [%rd8+2]; shl.b32 %r21, %r21, 16; or.b32 %r20, %r20, %r21;
    ld.global.cs.u16 %r22, [%rd8+32]; ld.global.cs.u16 %r23, [%rd8+34]; shl.b32 %r23, %r23, 16; or.b32 %r22, %r22, %r23;
    add.u64 %rd8, %rd11, %rd13;
    ld.global.cs.u16 %r24, [%rd8]; ld.global.cs.u16 %r25, [%rd8+2]; shl.b32 %r25, %r25, 16; or.b32 %r24, %r24, %r25;
    add.u64 %rd8, %rd11, %rd14;
    ld.global.cs.s8 %s0, [%rd8];
    ld.global.cs.s8 %s1, [%rd8+2];
    ld.global.cs.s8 %s2, [%rd8+4];
    ld.global.cs.s8 %s3, [%rd8+6];
    and.b32 %r26, %r20, 0x0F0F0F0F; and.b32 %r27, %r24, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r26, %r26, %r27;
    and.b32 %r28, %r22, 0x0F0F0F0F; shr.u32 %r27, %r24, 2; and.b32 %r27, %r27, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r28, %r28, %r27;
    shr.u32 %r29, %r20, 4; and.b32 %r29, %r29, 0x0F0F0F0F; shr.u32 %r27, %r24, 4; and.b32 %r27, %r27, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r29, %r29, %r27;
    shr.u32 %r30, %r22, 4; and.b32 %r30, %r30, 0x0F0F0F0F; shr.u32 %r27, %r24, 6; and.b32 %r27, %r27, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r30, %r30, %r27;
    dp4a.s32.s32 %rs0, %r26, %r16, 0; sub.s32 %rs0, %rs0, %rs4; mul.lo.s32 %rs0, %rs0, %s0;
    dp4a.s32.s32 %rs1, %r28, %r17, 0; sub.s32 %rs1, %rs1, %rs5; mul.lo.s32 %rs1, %rs1, %s1;
    dp4a.s32.s32 %rs2, %r29, %r18, 0; sub.s32 %rs2, %rs2, %rs6; mul.lo.s32 %rs2, %rs2, %s2;
    dp4a.s32.s32 %rs3, %r30, %r19, 0; sub.s32 %rs3, %rs3, %rs7; mul.lo.s32 %rs3, %rs3, %s3;
    cvt.rn.f32.s32 %f8, %rs0; mul.f32 %f8, %f8, %f4;
    cvt.rn.f32.s32 %f9, %rs1; fma.rn.f32 %f8, %f9, %f5, %f8;
    cvt.rn.f32.s32 %f9, %rs2; fma.rn.f32 %f8, %f9, %f6, %f8;
    cvt.rn.f32.s32 %f9, %rs3; fma.rn.f32 %f8, %f9, %f7, %f8;
    fma.rn.f32 %f1, %f8, %f2, %f1;"#
    } else {
        ""
    };
    let red_b = if two_rows {
        r#"    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f10;
    and.pred %p4, %p0, %p1;
    @%p4 st.global.f32 [%rd8+4], %f1;"#
    } else {
        ""
    };
    format!(
        r#"
.visible .entry {name}(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {{
    // Q6_K (256 elems / 210B, 2B aligned): ql(128), qh(64), scales(16 i8), d(2 f16).
    // 2 blocks/warp (512 weights/iter). Uses 16-bit loads for guaranteed alignment on 210B stride.
    .reg .pred %p<5>;
    .reg .u32 %r<34>;
    .reg .s32 %s<4>, %rs<8>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<12>;
    .reg .b16 %h0;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
{row_setup}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 210;
    mul.wide.u32 %rd4, %r5, %r7;
    add.u64 %rd5, %rd0, %rd4;     // row_a base
    cvt.u64.u32 %rd4, %r7;
    add.u64 %rd11, %rd5, %rd4;    // row_b base
    shr.u32 %r8, %r3, 4;          // bi 0..1
    and.b32 %r9, %r3, 15;         // sub 0..15
    shr.u32 %r10, %r9, 3;         // half 0..1
    and.b32 %r11, %r9, 7;         // k 0..7
    shl.b32 %r12, %r11, 2;        // l = k * 4 (0,4..28)
    shr.u32 %r13, %r11, 2;        // is = l / 16 (0 or 1)
    mul.lo.u32 %r14, %r8, 210;
    cvt.u64.u32 %rd4, %r14;
    add.u64 %rd5, %rd5, %rd4;
    add.u64 %rd11, %rd11, %rd4;
    // offsets inside 210B block
    shl.b32 %r14, %r10, 6; add.u32 %r14, %r14, %r12; cvt.u64.u32 %rd12, %r14; // ql0 off
    shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, %r12; add.u32 %r14, %r14, 128; cvt.u64.u32 %rd13, %r14; // qh off
    shl.b32 %r14, %r10, 3; add.u32 %r14, %r14, %r13; add.u32 %r14, %r14, 192; cvt.u64.u32 %rd14, %r14; // sc off
    // x ptrs (16B/4B aligned)
    shl.b32 %r14, %r8, 3; shl.b32 %r15, %r10, 2; add.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd6, %r14, 4; add.u64 %rd6, %rd1, %rd6; // xs ptr
    shl.b32 %r14, %r8, 8; shl.b32 %r15, %r10, 7; add.u32 %r14, %r14, %r15; add.u32 %r14, %r14, %r12;
    cvt.u64.u32 %rd7, %r14; add.u64 %rd7, %rd2, %rd7;     // xv ptr
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r33, %r8;            // bi counter
BLK_LOOP:
    setp.ge.u32 %p2, %r33, %r6;
    @%p2 bra RED;
    ld.global.nc.u32 %r16, [%rd7];
    ld.global.nc.u32 %r17, [%rd7+32];
    ld.global.nc.u32 %r18, [%rd7+64];
    ld.global.nc.u32 %r19, [%rd7+96];
    ld.global.nc.f32 %f4, [%rd6];
    ld.global.nc.f32 %f5, [%rd6+4];
    ld.global.nc.f32 %f6, [%rd6+8];
    ld.global.nc.f32 %f7, [%rd6+12];
    dp4a.s32.s32 %rs4, 0x01010101, %r16, 0; shl.b32 %rs4, %rs4, 5;
    dp4a.s32.s32 %rs5, 0x01010101, %r17, 0; shl.b32 %rs5, %rs5, 5;
    dp4a.s32.s32 %rs6, 0x01010101, %r18, 0; shl.b32 %rs6, %rs6, 5;
    dp4a.s32.s32 %rs7, 0x01010101, %r19, 0; shl.b32 %rs7, %rs7, 5;
    // Row A
    ld.global.cs.b16 %h0, [%rd5+208];
    cvt.f32.f16 %f2, %h0;
    add.u64 %rd8, %rd5, %rd12;
    ld.global.cs.u16 %r20, [%rd8]; ld.global.cs.u16 %r21, [%rd8+2]; shl.b32 %r21, %r21, 16; or.b32 %r20, %r20, %r21;
    ld.global.cs.u16 %r22, [%rd8+32]; ld.global.cs.u16 %r23, [%rd8+34]; shl.b32 %r23, %r23, 16; or.b32 %r22, %r22, %r23;
    add.u64 %rd8, %rd5, %rd13;
    ld.global.cs.u16 %r24, [%rd8]; ld.global.cs.u16 %r25, [%rd8+2]; shl.b32 %r25, %r25, 16; or.b32 %r24, %r24, %r25;
    add.u64 %rd8, %rd5, %rd14;
    ld.global.cs.s8 %s0, [%rd8];
    ld.global.cs.s8 %s1, [%rd8+2];
    ld.global.cs.s8 %s2, [%rd8+4];
    ld.global.cs.s8 %s3, [%rd8+6];
    and.b32 %r26, %r20, 0x0F0F0F0F; and.b32 %r27, %r24, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r26, %r26, %r27;
    and.b32 %r28, %r22, 0x0F0F0F0F; shr.u32 %r27, %r24, 2; and.b32 %r27, %r27, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r28, %r28, %r27;
    shr.u32 %r29, %r20, 4; and.b32 %r29, %r29, 0x0F0F0F0F; shr.u32 %r27, %r24, 4; and.b32 %r27, %r27, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r29, %r29, %r27;
    shr.u32 %r30, %r22, 4; and.b32 %r30, %r30, 0x0F0F0F0F; shr.u32 %r27, %r24, 6; and.b32 %r27, %r27, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r30, %r30, %r27;
    dp4a.s32.s32 %rs0, %r26, %r16, 0; sub.s32 %rs0, %rs0, %rs4; mul.lo.s32 %rs0, %rs0, %s0;
    dp4a.s32.s32 %rs1, %r28, %r17, 0; sub.s32 %rs1, %rs1, %rs5; mul.lo.s32 %rs1, %rs1, %s1;
    dp4a.s32.s32 %rs2, %r29, %r18, 0; sub.s32 %rs2, %rs2, %rs6; mul.lo.s32 %rs2, %rs2, %s2;
    dp4a.s32.s32 %rs3, %r30, %r19, 0; sub.s32 %rs3, %rs3, %rs7; mul.lo.s32 %rs3, %rs3, %s3;
    cvt.rn.f32.s32 %f8, %rs0; mul.f32 %f8, %f8, %f4;
    cvt.rn.f32.s32 %f9, %rs1; fma.rn.f32 %f8, %f9, %f5, %f8;
    cvt.rn.f32.s32 %f9, %rs2; fma.rn.f32 %f8, %f9, %f6, %f8;
    cvt.rn.f32.s32 %f9, %rs3; fma.rn.f32 %f8, %f9, %f7, %f8;
    fma.rn.f32 %f0, %f8, %f2, %f0;
{row_b_block}
NEXT_BLK:
    add.u64 %rd5, %rd5, 420;
    add.u64 %rd11, %rd11, 420;
    add.u64 %rd6, %rd6, 64;
    add.u64 %rd7, %rd7, 512;
    add.u32 %r33, %r33, 2;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f10, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f10;
    shfl.sync.bfly.b32 %f10, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f10;
    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p0, %r3, 0;
    @%p0 st.global.f32 [%rd8], %f0;
{red_b}
DONE:
    ret;
}}
"#
    )
}

const PTX_GEMV_Q2K_Q80_Q40_DP4A: &str = r#"
.visible .entry gemv_q2_k_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // Q2_K (256 elems / 84B, 4B aligned): scales(16 u8), qs(64 u8), d(2 f16), dmin(2 f16).
    // 2 rows/warp (16 rows/CTA), 2 blocks/warp (512 weights/iter).
    .reg .pred %p<5>;
    .reg .u32 %r<32>;
    .reg .s32 %rs<6>;
    .reg .u64 %rd<15>;
    .reg .f32 %f<12>;
    .reg .b16 %h<4>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    shl.b32 %r5, %r5, 1;          // row_a
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    add.u32 %r4, %r5, 1;
    setp.lt.u32 %p1, %r4, %r0;
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 84;
    mul.wide.u32 %rd4, %r5, %r7;
    add.u64 %rd5, %rd0, %rd4;
    cvt.u64.u32 %rd4, %r7;
    add.u64 %rd11, %rd5, %rd4;
    shr.u32 %r8, %r3, 4;          // bi 0..1
    and.b32 %r9, %r3, 15;         // sub 0..15 (16 weights/thread)
    shr.u32 %r10, %r9, 3;         // half 0..1
    and.b32 %r11, %r9, 7;         // rem 0..7
    shr.u32 %r12, %r11, 1; shl.b32 %r12, %r12, 1; // shift 0,2,4,6
    and.b32 %r13, %r11, 1; shl.b32 %r13, %r13, 4; // l_base 0 or 16
    mul.lo.u32 %r14, %r8, 84;
    cvt.u64.u32 %rd4, %r14;
    add.u64 %rd5, %rd5, %rd4;
    add.u64 %rd11, %rd11, %rd4;
    shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, %r13; add.u32 %r14, %r14, 16; cvt.u64.u32 %rd12, %r14; // qs off
    cvt.u64.u32 %rd13, %r9;       // scales off
    shl.b32 %r14, %r8, 3; shr.u32 %r15, %r9, 1; add.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd6, %r14, 4; add.u64 %rd6, %rd1, %rd6; // xs ptr
    shl.b32 %r14, %r8, 8; shl.b32 %r15, %r9, 4; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd7, %r14; add.u64 %rd7, %rd2, %rd7;     // xv ptr (16B aligned)
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r31, %r8;
BLK_LOOP:
    setp.ge.u32 %p2, %r31, %r6;
    @%p2 bra RED;
    ld.global.nc.v4.u32 {%r16, %r17, %r18, %r19}, [%rd7];
    ld.global.nc.f32 %f4, [%rd6];
    dp4a.s32.s32 %rs4, 0x01010101, %r16, 0;
    dp4a.s32.s32 %rs4, 0x01010101, %r17, %rs4;
    dp4a.s32.s32 %rs4, 0x01010101, %r18, %rs4;
    dp4a.s32.s32 %rs4, 0x01010101, %r19, %rs4;
    cvt.rn.f32.s32 %f5, %rs4;
    // Row A
    ld.global.cs.b16 %h0, [%rd5+80];
    ld.global.cs.b16 %h1, [%rd5+82];
    add.u64 %rd8, %rd5, %rd13; ld.global.cs.u8 %r20, [%rd8];
    add.u64 %rd8, %rd5, %rd12;
    ld.global.cs.u32 %r21, [%rd8];
    ld.global.cs.u32 %r22, [%rd8+4];
    ld.global.cs.u32 %r23, [%rd8+8];
    ld.global.cs.u32 %r24, [%rd8+12];
    shr.u32 %r21, %r21, %r12; and.b32 %r21, %r21, 0x03030303;
    shr.u32 %r22, %r22, %r12; and.b32 %r22, %r22, 0x03030303;
    shr.u32 %r23, %r23, %r12; and.b32 %r23, %r23, 0x03030303;
    shr.u32 %r24, %r24, %r12; and.b32 %r24, %r24, 0x03030303;
    dp4a.s32.s32 %rs0, %r21, %r16, 0;
    dp4a.s32.s32 %rs0, %r22, %r17, %rs0;
    dp4a.s32.s32 %rs0, %r23, %r18, %rs0;
    dp4a.s32.s32 %rs0, %r24, %r19, %rs0;
    and.b32 %r25, %r20, 15; shr.u32 %r26, %r20, 4;
    cvt.f32.f16 %f2, %h0; cvt.rn.f32.u32 %f6, %r25; mul.f32 %f2, %f2, %f6;
    cvt.f32.f16 %f3, %h1; cvt.rn.f32.u32 %f7, %r26; mul.f32 %f3, %f3, %f7;
    cvt.rn.f32.s32 %f8, %rs0;
    mul.f32 %f8, %f8, %f2;
    neg.f32 %f3, %f3;
    fma.rn.f32 %f8, %f5, %f3, %f8;
    fma.rn.f32 %f0, %f8, %f4, %f0;
    // Row B
    @!%p1 bra NEXT_BLK;
    ld.global.cs.b16 %h2, [%rd11+80];
    ld.global.cs.b16 %h3, [%rd11+82];
    add.u64 %rd8, %rd11, %rd13; ld.global.cs.u8 %r20, [%rd8];
    add.u64 %rd8, %rd11, %rd12;
    ld.global.cs.u32 %r21, [%rd8];
    ld.global.cs.u32 %r22, [%rd8+4];
    ld.global.cs.u32 %r23, [%rd8+8];
    ld.global.cs.u32 %r24, [%rd8+12];
    shr.u32 %r21, %r21, %r12; and.b32 %r21, %r21, 0x03030303;
    shr.u32 %r22, %r22, %r12; and.b32 %r22, %r22, 0x03030303;
    shr.u32 %r23, %r23, %r12; and.b32 %r23, %r23, 0x03030303;
    shr.u32 %r24, %r24, %r12; and.b32 %r24, %r24, 0x03030303;
    dp4a.s32.s32 %rs0, %r21, %r16, 0;
    dp4a.s32.s32 %rs0, %r22, %r17, %rs0;
    dp4a.s32.s32 %rs0, %r23, %r18, %rs0;
    dp4a.s32.s32 %rs0, %r24, %r19, %rs0;
    and.b32 %r25, %r20, 15; shr.u32 %r26, %r20, 4;
    cvt.f32.f16 %f2, %h2; cvt.rn.f32.u32 %f6, %r25; mul.f32 %f2, %f2, %f6;
    cvt.f32.f16 %f3, %h3; cvt.rn.f32.u32 %f7, %r26; mul.f32 %f3, %f3, %f7;
    cvt.rn.f32.s32 %f8, %rs0;
    mul.f32 %f8, %f8, %f2;
    neg.f32 %f3, %f3;
    fma.rn.f32 %f8, %f5, %f3, %f8;
    fma.rn.f32 %f1, %f8, %f4, %f1;
NEXT_BLK:
    add.u64 %rd5, %rd5, 168;
    add.u64 %rd11, %rd11, 168;
    add.u64 %rd6, %rd6, 64;
    add.u64 %rd7, %rd7, 512;
    add.u32 %r31, %r31, 2;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f9, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f9;
    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p0, %r3, 0;
    @%p0 st.global.f32 [%rd8], %f0;
    and.pred %p4, %p0, %p1;
    @%p4 st.global.f32 [%rd8+4], %f1;
DONE:
    ret;
}

.visible .entry gemv_q8_0_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // Q8_0 (32 elems / 34B, 2B aligned): d(2 f16), qs(32 i8). 8 blocks/warp (256 elems/iter), 2 rows/warp.
    .reg .pred %p<5>;
    .reg .u32 %r<24>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<6>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    shl.b32 %r5, %r5, 1;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    add.u32 %r4, %r5, 1;
    setp.lt.u32 %p1, %r4, %r0;
    shr.u32 %r6, %r1, 5;          // nblk = cols / 32
    mul.lo.u32 %r7, %r6, 34;
    mul.wide.u32 %rd4, %r5, %r7;
    add.u64 %rd5, %rd0, %rd4;
    cvt.u64.u32 %rd4, %r7;
    add.u64 %rd11, %rd5, %rd4;
    shr.u32 %r8, %r3, 2;          // bi 0..7
    and.b32 %r9, %r3, 3;          // sub 0..3 (8 elems/thread)
    mul.lo.u32 %r10, %r8, 34; cvt.u64.u32 %rd4, %r10;
    add.u64 %rd5, %rd5, %rd4;
    add.u64 %rd11, %rd11, %rd4;
    shl.b32 %r11, %r9, 3; add.u32 %r11, %r11, 2; cvt.u64.u32 %rd12, %r11;
    mul.wide.u32 %rd6, %r8, 4; add.u64 %rd6, %rd1, %rd6;
    shl.b32 %r12, %r8, 5; shl.b32 %r13, %r9, 3; add.u32 %r12, %r12, %r13;
    cvt.u64.u32 %rd7, %r12; add.u64 %rd7, %rd2, %rd7;
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, %r8;
BLK_LOOP:
    setp.ge.u32 %p2, %r14, %r6;
    @%p2 bra RED;
    ld.global.nc.u32 %r16, [%rd7];
    ld.global.nc.u32 %r17, [%rd7+4];
    ld.global.nc.f32 %f2, [%rd6];
    // Row A
    ld.global.cs.b16 %h0, [%rd5];
    add.u64 %rd8, %rd5, %rd12;
    ld.global.cs.u16 %r18, [%rd8]; ld.global.cs.u16 %r19, [%rd8+2]; shl.b32 %r19, %r19, 16; or.b32 %r18, %r18, %r19;
    ld.global.cs.u16 %r20, [%rd8+4]; ld.global.cs.u16 %r21, [%rd8+6]; shl.b32 %r21, %r21, 16; or.b32 %r20, %r20, %r21;
    dp4a.s32.s32 %rs0, %r18, %r16, 0;
    dp4a.s32.s32 %rs0, %r20, %r17, %rs0;
    cvt.f32.f16 %f3, %h0; mul.f32 %f3, %f3, %f2;
    cvt.rn.f32.s32 %f4, %rs0;
    fma.rn.f32 %f0, %f4, %f3, %f0;
    // Row B
    @!%p1 bra NEXT_BLK;
    ld.global.cs.b16 %h1, [%rd11];
    add.u64 %rd8, %rd11, %rd12;
    ld.global.cs.u16 %r18, [%rd8]; ld.global.cs.u16 %r19, [%rd8+2]; shl.b32 %r19, %r19, 16; or.b32 %r18, %r18, %r19;
    ld.global.cs.u16 %r20, [%rd8+4]; ld.global.cs.u16 %r21, [%rd8+6]; shl.b32 %r21, %r21, 16; or.b32 %r20, %r20, %r21;
    dp4a.s32.s32 %rs1, %r18, %r16, 0;
    dp4a.s32.s32 %rs1, %r20, %r17, %rs1;
    cvt.f32.f16 %f3, %h1; mul.f32 %f3, %f3, %f2;
    cvt.rn.f32.s32 %f4, %rs1;
    fma.rn.f32 %f1, %f4, %f3, %f1;
NEXT_BLK:
    add.u64 %rd5, %rd5, 272;      // 8 * 34
    add.u64 %rd11, %rd11, 272;
    add.u64 %rd6, %rd6, 32;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r14, %r14, 8;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f5;
    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p0, %r3, 0;
    @%p0 st.global.f32 [%rd8], %f0;
    and.pred %p4, %p0, %p1;
    @%p4 st.global.f32 [%rd8+4], %f1;
DONE:
    ret;
}

.visible .entry gemv_q4_0_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    // Q4_0 (32 elems / 18B, 2B aligned): d(2 f16), qs(16 u8, lo=0..15, hi=16..31, -8 bias).
    .reg .pred %p<5>;
    .reg .u32 %r<24>;
    .reg .s32 %rs<6>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<6>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    shl.b32 %r5, %r5, 1;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    add.u32 %r4, %r5, 1;
    setp.lt.u32 %p1, %r4, %r0;
    shr.u32 %r6, %r1, 5;
    mul.lo.u32 %r7, %r6, 18;
    mul.wide.u32 %rd4, %r5, %r7;
    add.u64 %rd5, %rd0, %rd4;
    cvt.u64.u32 %rd4, %r7;
    add.u64 %rd11, %rd5, %rd4;
    shr.u32 %r8, %r3, 2;          // bi 0..7
    and.b32 %r9, %r3, 3;          // sub 0..3
    mul.lo.u32 %r10, %r8, 18; cvt.u64.u32 %rd4, %r10;
    add.u64 %rd5, %rd5, %rd4;
    add.u64 %rd11, %rd11, %rd4;
    shl.b32 %r11, %r9, 2; add.u32 %r11, %r11, 2; cvt.u64.u32 %rd12, %r11;
    mul.wide.u32 %rd6, %r8, 4; add.u64 %rd6, %rd1, %rd6;
    shl.b32 %r12, %r8, 5; shl.b32 %r13, %r9, 2; add.u32 %r12, %r12, %r13;
    cvt.u64.u32 %rd7, %r12; add.u64 %rd7, %rd2, %rd7;
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r14, %r8;
BLK_LOOP:
    setp.ge.u32 %p2, %r14, %r6;
    @%p2 bra RED;
    ld.global.nc.u32 %r16, [%rd7];
    ld.global.nc.u32 %r17, [%rd7+16];
    ld.global.nc.f32 %f2, [%rd6];
    dp4a.s32.s32 %rs4, 0x01010101, %r16, 0;
    dp4a.s32.s32 %rs4, 0x01010101, %r17, %rs4;
    shl.b32 %rs4, %rs4, 3;        // 8 * sum(x)
    // Row A
    ld.global.cs.b16 %h0, [%rd5];
    add.u64 %rd8, %rd5, %rd12;
    ld.global.cs.u16 %r18, [%rd8]; ld.global.cs.u16 %r19, [%rd8+2]; shl.b32 %r19, %r19, 16; or.b32 %r18, %r18, %r19;
    and.b32 %r20, %r18, 0x0F0F0F0F;
    shr.u32 %r21, %r18, 4; and.b32 %r21, %r21, 0x0F0F0F0F;
    dp4a.s32.s32 %rs0, %r20, %r16, 0;
    dp4a.s32.s32 %rs0, %r21, %r17, %rs0;
    sub.s32 %rs0, %rs0, %rs4;
    cvt.f32.f16 %f3, %h0; mul.f32 %f3, %f3, %f2;
    cvt.rn.f32.s32 %f4, %rs0;
    fma.rn.f32 %f0, %f4, %f3, %f0;
    // Row B
    @!%p1 bra NEXT_BLK;
    ld.global.cs.b16 %h1, [%rd11];
    add.u64 %rd8, %rd11, %rd12;
    ld.global.cs.u16 %r18, [%rd8]; ld.global.cs.u16 %r19, [%rd8+2]; shl.b32 %r19, %r19, 16; or.b32 %r18, %r18, %r19;
    and.b32 %r20, %r18, 0x0F0F0F0F;
    shr.u32 %r21, %r18, 4; and.b32 %r21, %r21, 0x0F0F0F0F;
    dp4a.s32.s32 %rs1, %r20, %r16, 0;
    dp4a.s32.s32 %rs1, %r21, %r17, %rs1;
    sub.s32 %rs1, %rs1, %rs4;
    cvt.f32.f16 %f3, %h1; mul.f32 %f3, %f3, %f2;
    cvt.rn.f32.s32 %f4, %rs1;
    fma.rn.f32 %f1, %f4, %f3, %f1;
NEXT_BLK:
    add.u64 %rd5, %rd5, 144;      // 8 * 18
    add.u64 %rd11, %rd11, 144;
    add.u64 %rd6, %rd6, 32;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r14, %r14, 8;
    bra BLK_LOOP;
RED:
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f5;
    shfl.sync.bfly.b32 %f5, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f5;
    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p0, %r3, 0;
    @%p0 st.global.f32 [%rd8], %f0;
    and.pred %p4, %p0, %p1;
    @%p4 st.global.f32 [%rd8+4], %f1;
DONE:
    ret;
}
"#;

fn build_ptx_kv_quant() -> String {
    let mut s = String::with_capacity(24 * 1024);
    s.push_str(&ptx_kv_store_q8_0("kv_store_q8_0", false));
    s.push_str(&ptx_kv_store_q8_0("kv_store_dpos_q8_0", true));
    s.push_str(&ptx_kv_store_q4_0("kv_store_q4_0", false));
    s.push_str(&ptx_kv_store_q4_0("kv_store_dpos_q4_0", true));
    s.push_str(&ptx_attn_decode_q("attn_decode_q8_0", false, false));
    s.push_str(&ptx_attn_decode_q("attn_decode_dpos_q8_0", true, false));
    s.push_str(&ptx_attn_decode_q("attn_decode_q4_0", false, true));
    s.push_str(&ptx_attn_decode_q("attn_decode_dpos_q4_0", true, true));
    s
}

fn ptx_kv_store_q8_0(name: &str, dpos: bool) -> String {
    let pos_param = if dpos { ".param .u64 p_pos_ptr" } else { ".param .u32 p_pos" };
    let pos_load = if dpos {
        "ld.param.u64 %rd9, [p_pos_ptr];\n    ld.global.nc.u32 %r3, [%rd9];"
    } else {
        "ld.param.u32 %r3, [p_pos];"
    };
    format!(
        r#"
.visible .entry {name}(
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u32 p_max_ctx,
    {pos_param}
) {{
    // 1 warp (32 threads) per 32-element Q8_0 block (2B f16 scale + 32B i8 = 34B)
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .s32 %s<4>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_kcache];
    ld.param.u64 %rd1, [p_vcache];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u32 %r0, [p_nkv];
    ld.param.u32 %r1, [p_hdim];
    ld.param.u32 %r2, [p_max_ctx];
    {pos_load}
    shr.u32 %r4, %r1, 5;           // nblk_per_head
    mul.lo.u32 %r4, %r0, %r4;      // nblk_per_tok
    mov.u32 %r5, %ctaid.x;         // blk_id
    mov.u32 %r6, %tid.x;           // lane 0..31
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra DONE;
    shl.b32 %r7, %r5, 5;
    add.u32 %r7, %r7, %r6;         // src elem index
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f0, [%rd5];     // fk
    add.u64 %rd5, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];     // fv
    abs.f32 %f2, %f0;
    abs.f32 %f3, %f1;
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; max.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 8,  31, 0xffffffff; max.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4,  31, 0xffffffff; max.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2,  31, 0xffffffff; max.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1,  31, 0xffffffff; max.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f5, %f3, 16, 31, 0xffffffff; max.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 8,  31, 0xffffffff; max.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 4,  31, 0xffffffff; max.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 2,  31, 0xffffffff; max.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 1,  31, 0xffffffff; max.f32 %f3, %f3, %f5;
    div.rn.f32 %f6, %f2, 0f42FE0000; // amk / 127.0
    cvt.rn.f16.f32 %h0, %f6;
    cvt.f32.f16 %f6, %h0;
    setp.gt.f32 %p1, %f6, 0f00000000;
    selp.f32 %f8, 0f3F800000, 0f00000000, %p1;
    @%p1 div.rn.f32 %f8, 0f3F800000, %f6;
    div.rn.f32 %f7, %f3, 0f42FE0000; // amv / 127.0
    cvt.rn.f16.f32 %h1, %f7;
    cvt.f32.f16 %f7, %h1;
    setp.gt.f32 %p2, %f7, 0f00000000;
    selp.f32 %f9, 0f3F800000, 0f00000000, %p2;
    @%p2 div.rn.f32 %f9, 0f3F800000, %f7;
    mul.f32 %f0, %f0, %f8;
    cvt.rni.s32.f32 %s0, %f0;
    max.s32 %s0, %s0, -127;
    min.s32 %s0, %s0, 127;
    mul.f32 %f1, %f1, %f9;
    cvt.rni.s32.f32 %s1, %f1;
    max.s32 %s1, %s1, -127;
    min.s32 %s1, %s1, 127;
    mad.lo.u32 %r8, %r3, %r4, %r5;
    mul.wide.u32 %rd6, %r8, 34;
    add.u64 %rd7, %rd0, %rd6;      // K block base
    add.u64 %rd8, %rd1, %rd6;      // V block base
    setp.eq.u32 %p0, %r6, 0;
    @%p0 st.global.b16 [%rd7], %h0;
    @%p0 st.global.b16 [%rd8], %h1;
    add.u32 %r9, %r6, 2;
    cvt.u64.u32 %rd4, %r9;
    add.u64 %rd7, %rd7, %rd4;
    add.u64 %rd8, %rd8, %rd4;
    st.global.s8 [%rd7], %s0;
    st.global.s8 [%rd8], %s1;
DONE:
    ret;
}}
"#
    )
}

fn ptx_kv_store_q4_0(name: &str, dpos: bool) -> String {
    let pos_param = if dpos { ".param .u64 p_pos_ptr" } else { ".param .u32 p_pos" };
    let pos_load = if dpos {
        "ld.param.u64 %rd9, [p_pos_ptr];\n    ld.global.nc.u32 %r3, [%rd9];"
    } else {
        "ld.param.u32 %r3, [p_pos];"
    };
    format!(
        r#"
.visible .entry {name}(
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u32 p_max_ctx,
    {pos_param}
) {{
    // 1 warp (32 threads) per 32-element Q4_0 block (2B f16 scale + 16B packed nibbles = 18B)
    // Byte j in [0..16] holds low=q[j], high=q[j+16], biased +8 (dequant = (nib-8)*d)
    .reg .pred %p<3>;
    .reg .u32 %r<14>;
    .reg .s32 %s<4>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;
    .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_kcache];
    ld.param.u64 %rd1, [p_vcache];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u32 %r0, [p_nkv];
    ld.param.u32 %r1, [p_hdim];
    ld.param.u32 %r2, [p_max_ctx];
    {pos_load}
    shr.u32 %r4, %r1, 5;           // nblk_per_head
    mul.lo.u32 %r4, %r0, %r4;      // nblk_per_tok
    mov.u32 %r5, %ctaid.x;         // blk_id
    mov.u32 %r6, %tid.x;           // lane 0..31
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra DONE;
    shl.b32 %r7, %r5, 5;
    add.u32 %r7, %r7, %r6;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f0, [%rd5];
    add.u64 %rd5, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    abs.f32 %f2, %f0;
    abs.f32 %f3, %f1;
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; max.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 8,  31, 0xffffffff; max.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4,  31, 0xffffffff; max.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2,  31, 0xffffffff; max.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1,  31, 0xffffffff; max.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f5, %f3, 16, 31, 0xffffffff; max.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 8,  31, 0xffffffff; max.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 4,  31, 0xffffffff; max.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 2,  31, 0xffffffff; max.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3, 1,  31, 0xffffffff; max.f32 %f3, %f3, %f5;
    div.rn.f32 %f6, %f2, 0f40E00000; // amk / 7.0
    cvt.rn.f16.f32 %h0, %f6;
    cvt.f32.f16 %f6, %h0;
    setp.gt.f32 %p1, %f6, 0f00000000;
    selp.f32 %f8, 0f3F800000, 0f00000000, %p1;
    @%p1 div.rn.f32 %f8, 0f3F800000, %f6;
    div.rn.f32 %f7, %f3, 0f40E00000; // amv / 7.0
    cvt.rn.f16.f32 %h1, %f7;
    cvt.f32.f16 %f7, %h1;
    setp.gt.f32 %p2, %f7, 0f00000000;
    selp.f32 %f9, 0f3F800000, 0f00000000, %p2;
    @%p2 div.rn.f32 %f9, 0f3F800000, %f7;
    fma.rn.f32 %f0, %f0, %f8, 0f41000000; // + 8.0
    cvt.rni.s32.f32 %s0, %f0;
    max.s32 %s0, %s0, 0;
    min.s32 %s0, %s0, 15;
    fma.rn.f32 %f1, %f1, %f9, 0f41000000; // + 8.0
    cvt.rni.s32.f32 %s1, %f1;
    max.s32 %s1, %s1, 0;
    min.s32 %s1, %s1, 15;
    mov.b32 %r10, %s0;
    mov.b32 %r11, %s1;
    shfl.sync.down.b32 %r12, %r10, 16, 31, 0xffffffff;
    shfl.sync.down.b32 %r13, %r11, 16, 31, 0xffffffff;
    mad.lo.u32 %r8, %r3, %r4, %r5;
    mul.wide.u32 %rd6, %r8, 18;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    setp.eq.u32 %p0, %r6, 0;
    @%p0 st.global.b16 [%rd7], %h0;
    @%p0 st.global.b16 [%rd8], %h1;
    setp.lt.u32 %p1, %r6, 16;
    @!%p1 bra DONE;
    shl.b32 %r12, %r12, 4;
    or.b32 %r10, %r10, %r12;
    shl.b32 %r13, %r13, 4;
    or.b32 %r11, %r11, %r13;
    add.u32 %r9, %r6, 2;
    cvt.u64.u32 %rd4, %r9;
    add.u64 %rd7, %rd7, %rd4;
    add.u64 %rd8, %rd8, %rd4;
    st.global.u8 [%rd7], %r10;
    st.global.u8 [%rd8], %r11;
DONE:
    ret;
}}
"#
    )
}

fn ptx_attn_decode_q(name: &str, dpos: bool, is_q4: bool) -> String {
    let seq_param = if dpos { ".param .u64 p_pos_ptr" } else { ".param .u32 p_seq_len" };
    let seq_load = if dpos {
        "ld.param.u64 %rd11, [p_pos_ptr];\n    ld.global.nc.u32 %r3, [%rd11];\n    add.u32 %r3, %r3, 1;"
    } else {
        "ld.param.u32 %r3, [p_seq_len];"
    };
    let blk_bytes = if is_q4 { 18u32 } else { 34u32 };
    let load_k = if is_q4 {
        r#"shr.u32 %r16, %r12, 5;          // blk
    mul.lo.u32 %r16, %r16, 18;
    cvt.u64.u32 %rd4, %r16;
    add.u64 %rd5, %rd7, %rd4;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.f16 %f3, %h0;
    and.b32 %r17, %r12, 31;         // off 0..31
    and.b32 %r18, %r17, 15;         // byte idx 0..15
    add.u32 %r18, %r18, 2;
    cvt.u64.u32 %rd4, %r18;
    add.u64 %rd5, %rd5, %rd4;
    ld.global.u8 %r19, [%rd5];
    shr.u32 %r17, %r17, 4;          // 0 or 1
    shl.b32 %r17, %r17, 2;          // 0 or 4
    shr.u32 %r19, %r19, %r17;
    and.b32 %r19, %r19, 15;
    cvt.rn.f32.u32 %f11, %r19;
    sub.f32 %f11, %f11, 0f41000000;
    mul.f32 %f3, %f11, %f3;"#
    } else {
        r#"shr.u32 %r16, %r12, 5;          // blk
    mul.lo.u32 %r16, %r16, 34;
    cvt.u64.u32 %rd4, %r16;
    add.u64 %rd5, %rd7, %rd4;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.f16 %f3, %h0;
    and.b32 %r17, %r12, 31;
    add.u32 %r17, %r17, 2;
    cvt.u64.u32 %rd4, %r17;
    add.u64 %rd5, %rd5, %rd4;
    ld.global.s8 %s0, [%rd5];
    cvt.rn.f32.s32 %f11, %s0;
    mul.f32 %f3, %f11, %f3;"#
    };
    let load_v = if is_q4 {
        r#"shr.u32 %r16, %r12, 5;
    mul.lo.u32 %r16, %r16, 18;
    cvt.u64.u32 %rd4, %r16;
    add.u64 %rd5, %rd8, %rd4;
    ld.global.b16 %h1, [%rd5];
    cvt.f32.f16 %f3, %h1;
    and.b32 %r17, %r12, 31;
    and.b32 %r18, %r17, 15;
    add.u32 %r18, %r18, 2;
    cvt.u64.u32 %rd4, %r18;
    add.u64 %rd5, %rd5, %rd4;
    ld.global.u8 %r19, [%rd5];
    shr.u32 %r17, %r17, 4;
    shl.b32 %r17, %r17, 2;
    shr.u32 %r19, %r19, %r17;
    and.b32 %r19, %r19, 15;
    cvt.rn.f32.u32 %f11, %r19;
    sub.f32 %f11, %f11, 0f41000000;
    mul.f32 %f3, %f11, %f3;"#
    } else {
        r#"shr.u32 %r16, %r12, 5;
    mul.lo.u32 %r16, %r16, 34;
    cvt.u64.u32 %rd4, %r16;
    add.u64 %rd5, %rd8, %rd4;
    ld.global.b16 %h1, [%rd5];
    cvt.f32.f16 %f3, %h1;
    and.b32 %r17, %r12, 31;
    add.u32 %r17, %r17, 2;
    cvt.u64.u32 %rd4, %r17;
    add.u64 %rd5, %rd5, %rd4;
    ld.global.s8 %s0, [%rd5];
    cvt.rn.f32.s32 %f11, %s0;
    mul.f32 %f3, %f11, %f3;"#
    };

    format!(
        r#"
.visible .entry {name}(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u32 p_nhead,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    {seq_param},
    .param .f32 p_scale,
    .param .u32 p_window
) {{
    .shared .align 4 .f32 s_q[256];
    .shared .align 4 .f32 s_acc[256];
    .shared .align 4 .f32 s_red[4];
    .shared .align 4 .f32 s_m;
    .shared .align 4 .f32 s_l;
    .shared .align 4 .f32 s_alpha;
    .shared .align 4 .f32 s_w;
    .reg .pred %p<5>;
    .reg .u32 %r<22>;
    .reg .s32 %s<2>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<13>;
    .reg .b16 %h<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_kcache];
    ld.param.u64 %rd3, [p_vcache];
    ld.param.u32 %r0, [p_nhead];
    ld.param.u32 %r1, [p_nkv];
    ld.param.u32 %r2, [p_hdim];
    {seq_load}
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r4, [p_window];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;
    shr.u32 %r8, %r6, 5;

    div.u32 %r9, %r0, %r1;
    div.u32 %r9, %r5, %r9;         // kv_head
    shr.u32 %r20, %r2, 5;          // nblk_per_head
    mul.lo.u32 %r10, %r1, %r20;    // nblk_per_tok
    mul.lo.u32 %r10, %r10, {blk_bytes}; // tok_stride_bytes
    mul.lo.u32 %r9, %r9, %r20;
    mul.lo.u32 %r9, %r9, {blk_bytes};   // kv_head_off_bytes

    mul.lo.u32 %r11, %r5, %r2;
    mov.u32 %r12, %r6;
INIT_LOOP:
    setp.ge.u32 %p0, %r12, %r2;
    @%p0 bra INIT_DONE;
    add.u32 %r13, %r11, %r12;
    mul.wide.u32 %rd4, %r13, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    mov.u32 %r14, s_q;
    shl.b32 %r15, %r12, 2;
    add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], %f1;
    mov.u32 %r14, s_acc;
    add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], 0f00000000;
    add.u32 %r12, %r12, 128;
    bra INIT_LOOP;
INIT_DONE:
    setp.eq.u32 %p0, %r6, 0;
    @!%p0 bra SYNC_INIT;
    mov.u32 %r14, s_m; st.shared.f32 [%r14], 0fFF800000;
    mov.u32 %r14, s_l; st.shared.f32 [%r14], 0f00000000;
SYNC_INIT:
    bar.sync 0;

    mov.u32 %r13, 0;
    setp.gt.u32 %p0, %r4, 0;
    @!%p0 bra POS_READY;
    setp.gt.u32 %p1, %r3, %r4;
    @!%p1 bra POS_READY;
    sub.u32 %r13, %r3, %r4;
POS_READY:

POS_LOOP:
    setp.ge.u32 %p0, %r13, %r3;
    @%p0 bra FINISH;
    mad.lo.u32 %r14, %r13, %r10, %r9;
    cvt.u64.u32 %rd6, %r14;
    add.u64 %rd7, %rd2, %rd6;
    add.u64 %rd8, %rd3, %rd6;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r12, %r6;
DOT_LOOP:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra DOT_RED;
    {load_k}
    mov.u32 %r14, s_q;
    shl.b32 %r15, %r12, 2;
    add.u32 %r14, %r14, %r15;
    ld.shared.f32 %f4, [%r14];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r12, %r12, 128;
    bra DOT_LOOP;
DOT_RED:
    shfl.sync.bfly.b32 %f5, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f5;
    setp.eq.u32 %p1, %r7, 0;
    @!%p1 bra SYNC_DOT;
    mov.u32 %r14, s_red;
    shl.b32 %r15, %r8, 2;
    add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], %f2;
SYNC_DOT:
    bar.sync 0;
    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra SYNC_SOFT;
    mov.u32 %r14, s_red;
    ld.shared.f32 %f2, [%r14];
    ld.shared.f32 %f5, [%r14+4]; add.f32 %f2, %f2, %f5;
    ld.shared.f32 %f5, [%r14+8]; add.f32 %f2, %f2, %f5;
    ld.shared.f32 %f5, [%r14+12]; add.f32 %f2, %f2, %f5;
    mul.f32 %f2, %f2, %f0;
    mov.u32 %r14, s_m; ld.shared.f32 %f6, [%r14];
    mov.u32 %r15, s_l; ld.shared.f32 %f7, [%r15];
    max.f32 %f8, %f6, %f2;
    sub.f32 %f9, %f6, %f8;
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f9, %f9;
    sub.f32 %f10, %f2, %f8;
    mul.f32 %f10, %f10, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f10, %f10;
    fma.rn.f32 %f7, %f7, %f9, %f10;
    st.shared.f32 [%r14], %f8;
    st.shared.f32 [%r15], %f7;
    mov.u32 %r14, s_alpha; st.shared.f32 [%r14], %f9;
    mov.u32 %r14, s_w;     st.shared.f32 [%r14], %f10;
SYNC_SOFT:
    bar.sync 0;
    mov.u32 %r14, s_alpha; ld.shared.f32 %f9, [%r14];
    mov.u32 %r14, s_w;     ld.shared.f32 %f10, [%r14];
    mov.u32 %r12, %r6;
ACC_LOOP:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ACC_DONE;
    {load_v}
    mov.u32 %r14, s_acc;
    shl.b32 %r15, %r12, 2;
    add.u32 %r14, %r14, %r15;
    ld.shared.f32 %f4, [%r14];
    mul.f32 %f4, %f4, %f9;
    fma.rn.f32 %f4, %f10, %f3, %f4;
    st.shared.f32 [%r14], %f4;
    add.u32 %r12, %r12, 128;
    bra ACC_LOOP;
ACC_DONE:
    bar.sync 0;
    add.u32 %r13, %r13, 1;
    bra POS_LOOP;

FINISH:
    mov.u32 %r15, s_l; ld.shared.f32 %f7, [%r15];
    rcp.approx.ftz.f32 %f12, %f7;
    mov.u32 %r12, %r6;
OUT_LOOP:
    setp.ge.u32 %p0, %r12, %r2;
    @%p0 bra DONE;
    mov.u32 %r14, s_acc;
    shl.b32 %r15, %r12, 2;
    add.u32 %r14, %r14, %r15;
    ld.shared.f32 %f4, [%r14];
    mul.f32 %f4, %f4, %f12;
    add.u32 %r13, %r11, %r12;
    mul.wide.u32 %rd4, %r13, 4;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f4;
    add.u32 %r12, %r12, 128;
    bra OUT_LOOP;
DONE:
    ret;
}}
"#
    )
}

/// Block shape for single-token attention: the flash kernels run many warps per head, the
/// generic fallbacks expect one 128-thread block.
fn flash_decode_block(flash: bool) -> (u32, u32, u32) {
    (if flash { crate::ptx_batch::FLASH_DECODE_WARPS * 32 } else { 128 }, 1, 1)
}
