//! Clean-room PTX kernel library JIT-compiled by the NVIDIA driver at runtime (zero `nvcc`).
//! Targets Blackwell `sm_120` natively (with fallback target `sm_80` for Ampere/Ada GPUs).

use crate::driver::{CuDevicePtr, CudaContext, GpuBuf, KernelFn, PtxModule};
use lmx_core::{QuantType, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use std::ffi::c_void;

pub fn build_ptx_source(sm_major: i32, sm_minor: i32) -> String {
    let header = if sm_major >= 12 {
        ".version 8.7\n.target sm_120\n.address_size 64\n\n"
    } else if sm_major == 9 {
        ".version 8.4\n.target sm_90\n.address_size 64\n\n"
    } else if sm_major == 8 && sm_minor >= 9 {
        ".version 8.4\n.target sm_89\n.address_size 64\n\n"
    } else {
        ".version 8.4\n.target sm_80\n.address_size 64\n\n"
    };
    let mut s = String::with_capacity(80 * 1024);
    s.push_str(header);
    s.push_str(PTX_ELEMENTWISE);
    s.push_str(PTX_NORMS_AND_ROPE);
    s.push_str(PTX_ATTENTION_AND_GDN);
    s.push_str(PTX_GEMV_FLOAT);
    s.push_str(PTX_GEMV_QUANTS);
    s.push_str(PTX_GEMV_IQ_EXT);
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
    .shared .align 4 .f32 s_val[8];
    .shared .align 4 .u32 s_idx[8];
    .reg .pred %p<5>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<4>;
    .reg .f32 %f<6>;
    ld.param.u64 %rd0, [p_out_idx];
    ld.param.u64 %rd1, [p_logits];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    shr.u32 %r3, %r1, 5;
    mov.f32 %f0, 0fFF800000;
    mov.u32 %r4, 0;
    mov.u32 %r5, %r1;
SCAN:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra REDUCE;
    mul.wide.u32 %rd2, %r5, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    setp.gt.f32 %p1, %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r4, %r5, %r4, %p1;
    add.u32 %r5, %r5, 256;
    bra SCAN;
REDUCE:
    shfl.sync.bfly.b32 %f2, %f0, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r6, %r4, 16, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r4, %r6, %r4, %p1;
    shfl.sync.bfly.b32 %f2, %f0, 8, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r6, %r4, 8, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r4, %r6, %r4, %p1;
    shfl.sync.bfly.b32 %f2, %f0, 4, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r6, %r4, 4, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r4, %r6, %r4, %p1;
    shfl.sync.bfly.b32 %f2, %f0, 2, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r6, %r4, 2, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r4, %r6, %r4, %p1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r6, %r4, 1, 31, 0xffffffff;
    setp.gt.f32 %p1, %f2, %f0;
    selp.f32 %f0, %f2, %f0, %p1;
    selp.u32 %r4, %r6, %r4, %p1;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra SYNC1;
    mov.u32 %r7, s_val;
    mov.u32 %r8, s_idx;
    shl.b32 %r9, %r3, 2;
    add.u32 %r7, %r7, %r9;
    add.u32 %r8, %r8, %r9;
    st.shared.f32 [%r7], %f0;
    st.shared.u32 [%r8], %r4;
SYNC1:
    bar.sync 0;
    setp.eq.u32 %p3, %r1, 0;
    @!%p3 bra DONE;
    mov.u32 %r7, s_val;
    mov.u32 %r8, s_idx;
    ld.shared.f32 %f0, [%r7];
    ld.shared.u32 %r4, [%r8];
    mov.u32 %r10, 1;
FINAL:
    setp.ge.u32 %p4, %r10, 8;
    @%p4 bra WRITE;
    shl.b32 %r9, %r10, 2;
    add.u32 %r11, %r7, %r9;
    ld.shared.f32 %f3, [%r11];
    add.u32 %r11, %r8, %r9;
    ld.shared.u32 %r6, [%r11];
    setp.gt.f32 %p1, %f3, %f0;
    selp.f32 %f0, %f3, %f0, %p1;
    selp.u32 %r4, %r6, %r4, %p1;
    add.u32 %r10, %r10, 1;
    bra FINAL;
WRITE:
    st.global.u32 [%rd0], %r4;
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
    .reg .pred %p<4>;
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
    .reg .pred %p<4>;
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
    .param .u32 p_heads
) {
    // 1 CTA per head (grid.x = heads), block.x = d (assumes d <= 128).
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
    .reg .u32 %r<10>;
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
    ld.param.u32 %r2, [p_heads];
    mov.u32 %r3, %ctaid.x; // head
    mov.u32 %r4, %tid.x;   // row / col index 0..d
    setp.ge.u32 %p0, %r3, %r2;
    @%p0 bra DONE;
    // Load k[head, tid] and q[head, tid] into shared memory
    setp.lt.u32 %p1, %r4, %r0;
    @!%p1 bra SYNC0;
    mad.lo.u32 %r5, %r3, %r0, %r4;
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

.visible .entry gemv_q4_0(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<4>;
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
    .reg .pred %p<4>;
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
    .reg .pred %p<4>;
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
    .reg .pred %p<4>;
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
    .reg .pred %p<4>;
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
    k_sigmoid_mul_f32: KernelFn,
    k_relu_sqr_f32: KernelFn,
    k_relu_sqr_clamp_f32: KernelFn,
    k_hc_read_f32: KernelFn,
    k_hc_write_f32: KernelFn,
    k_argmax_f32: KernelFn,
    k_rmsnorm_f32: KernelFn,
    k_l2norm_heads_f32: KernelFn,
    k_rope_f32: KernelFn,
    k_kv_store_f16: KernelFn,
    k_attn_decode_f16: KernelFn,
    k_conv1d_silu_step_f32: KernelFn,
    k_gdn_step_f32: KernelFn,
    k_gdn_gated_rms_silu_f32: KernelFn,
    k_gdn_gated_rms_sigmoid_f32: KernelFn,
    k_gemv_f32: KernelFn,
    k_gemv_f16: KernelFn,
    k_gemv_bf16: KernelFn,
    k_gemv_q4_0: KernelFn,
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

        Ok(Self {
            ctx,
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
            k_sigmoid_mul_f32: module.func("vec_sigmoid_mul_f32")?,
            k_relu_sqr_f32: module.func("vec_relu_sqr_f32")?,
            k_relu_sqr_clamp_f32: module.func("vec_relu_sqr_clamp_f32")?,
            k_hc_read_f32: module.func("hc_read_f32")?,
            k_hc_write_f32: module.func("hc_write_f32")?,
            k_argmax_f32: module.func("argmax_f32")?,
            k_rmsnorm_f32: module.func("rmsnorm_f32")?,
            k_l2norm_heads_f32: module.func("l2norm_heads_f32")?,
            k_rope_f32: module.func("rope_f32")?,
            k_kv_store_f16: module.func("kv_store_f16")?,
            k_attn_decode_f16: module.func("attn_decode_f16")?,
            k_conv1d_silu_step_f32: module.func("conv1d_silu_step_f32")?,
            k_gdn_step_f32: module.func("gdn_step_f32")?,
            k_gdn_gated_rms_silu_f32: module.func("gdn_gated_rms_silu_f32")?,
            k_gdn_gated_rms_sigmoid_f32: module.func("gdn_gated_rms_sigmoid_f32")?,
            k_gemv_f32: module.func("gemv_f32")?,
            k_gemv_f16: module.func("gemv_f16")?,
            k_gemv_bf16: module.func("gemv_bf16")?,
            k_gemv_q4_0: module.func("gemv_q4_0")?,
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
            _iq2_grid: iq2_grid,
            _iq2xs_grid: iq2xs_grid,
            _iq2s_grid: iq2s_grid,
            _iq3xxs_grid: iq3xxs_grid,
            _iq3s_grid: iq3s_grid,
            _iq4nl_vals: iq4nl_vals,
            _ksigns: ksigns,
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
        self.ctx.launch(self.k_attn_decode_f16, (nh, 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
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
        heads: usize,
    ) -> Result<(), String> {
        let du = d as u32;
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
            &du as *const _ as *mut c_void,
            &vu as *const _ as *mut c_void,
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

    pub fn argmax_f32(&self, out_idx: CuDevicePtr, logits: CuDevicePtr, n: usize) -> Result<(), String> {
        let nu = n as u32;
        let mut args: [*mut c_void; 3] = [
            &out_idx as *const _ as *mut c_void,
            &logits as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
        ];
        self.ctx.launch(self.k_argmax_f32, (1, 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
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
        let ru = rows as u32;
        let cu = cols as u32;
        let grid = (ru.div_ceil(4), 1, 1);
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
}
