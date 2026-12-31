//! Neutrino 2 (`inkling2_loop`) vector kernels: rotations, small dense GEMVs,
//! normalizations, gates, short convolutions and depth mixing.

pub const PTX_NEUTRINO_VEC: &str = r#"
// Block-wise normalized Sylvester-Hadamard of (sign .* x). CTA = one H block; grid.y = batch.
.visible .entry n2_fwht(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_sign, .param .u32 p_h, .param .f32 p_scale
) {
    .shared .align 4 .f32 s_a[1024];
    .shared .align 4 .f32 s_b[1024];
    .reg .pred %p<4>; .reg .u32 %r<20>; .reg .u64 %rd<10>; .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_sign];
    ld.param.u32 %r0, [p_h];
    ld.param.f32 %f7, [p_scale];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %nctaid.x;
    mov.u32 %r4, %tid.x;
    mul.lo.u32 %r5, %r3, %r0;
    mul.lo.u32 %r6, %r2, %r5;
    mad.lo.u32 %r7, %r1, %r0, %r4;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    mul.f32 %f0, %f0, %f1;
    shl.b32 %r14, %r4, 2;
    mov.u32 %r9, s_a;
    mov.u32 %r10, s_b;
    add.u32 %r15, %r9, %r14;
    st.shared.f32 [%r15], %f0;
    mov.u32 %r11, 1;
    bar.sync 0;
FW_LOOP:
    setp.ge.u32 %p0, %r11, %r0;
    @%p0 bra FW_END;
    xor.b32 %r12, %r4, %r11;
    add.u32 %r15, %r9, %r14;
    ld.shared.f32 %f0, [%r15];
    shl.b32 %r16, %r12, 2;
    add.u32 %r16, %r9, %r16;
    ld.shared.f32 %f1, [%r16];
    add.f32 %f2, %f0, %f1;
    sub.f32 %f3, %f1, %f0;
    and.b32 %r13, %r4, %r11;
    setp.eq.u32 %p1, %r13, 0;
    selp.f32 %f4, %f2, %f3, %p1;
    add.u32 %r17, %r10, %r14;
    st.shared.f32 [%r17], %f4;
    bar.sync 0;
    mov.u32 %r18, %r9;
    mov.u32 %r9, %r10;
    mov.u32 %r10, %r18;
    shl.b32 %r11, %r11, 1;
    bra FW_LOOP;
FW_END:
    add.u32 %r15, %r9, %r14;
    ld.shared.f32 %f0, [%r15];
    mul.f32 %f0, %f0, %f7;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd7, %rd0, %rd5;
    st.global.f32 [%rd7], %f0;
    ret;
}

// out[i*H+b] = sum_j q[i*qn+j] * t[j*H+b]; grid.y = batch.
.visible .entry n2_qmix(
    .param .u64 p_out, .param .u64 p_t, .param .u64 p_q, .param .u32 p_h, .param .u32 p_qn
) {
    .reg .pred %p<4>; .reg .u32 %r<16>; .reg .u64 %rd<10>; .reg .f32 %f<4>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_t];
    ld.param.u64 %rd2, [p_q];
    ld.param.u32 %r0, [p_h];
    ld.param.u32 %r1, [p_qn];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 128, %r3;
    mul.lo.u32 %r5, %r0, %r1;
    setp.ge.u32 %p0, %r4, %r5;
    @%p0 bra DONE;
    mov.u32 %r6, %ctaid.y;
    mul.lo.u32 %r6, %r6, %r5;
    div.u32 %r7, %r4, %r0;
    rem.u32 %r8, %r4, %r0;
    mul.lo.u32 %r7, %r7, %r1;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;
    add.u32 %r10, %r6, %r8;
QM_LOOP:
    add.u32 %r11, %r7, %r9;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r10, %r10, %r0;
    add.u32 %r9, %r9, 1;
    setp.lt.u32 %p1, %r9, %r1;
    @%p1 bra QM_LOOP;
    add.u32 %r12, %r6, %r4;
    mul.wide.u32 %rd7, %r12, 4;
    add.u64 %rd8, %rd0, %rd7;
    st.global.f32 [%rd8], %f0;
DONE:
    ret;
}

// Few rows, long columns: one CTA of 128 threads per row.
.visible .entry n2_gemv_wide(
    .param .u64 p_out, .param .u64 p_w, .param .u64 p_x, .param .u32 p_cols, .param .u32 p_acc
) {
    .shared .align 4 .f32 s_red[4];
    .reg .pred %p<4>; .reg .u32 %r<12>; .reg .u64 %rd<12>; .reg .f32 %f<6>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_cols];
    ld.param.u32 %r1, [p_acc];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mul.lo.u32 %r4, %r2, %r0;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd1, %rd1, %rd3;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r5, %r3;
GW_LOOP:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra GW_RED;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r5, %r5, 128;
    bra GW_LOOP;
GW_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f3;
    and.b32 %r6, %r3, 31;
    setp.eq.u32 %p1, %r6, 0;
    shr.u32 %r7, %r3, 5;
    shl.b32 %r7, %r7, 2;
    mov.u32 %r8, s_red;
    add.u32 %r7, %r8, %r7;
    @%p1 st.shared.f32 [%r7], %f0;
    bar.sync 0;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra DONE;
    ld.shared.f32 %f0, [%r8];
    ld.shared.f32 %f3, [%r8+4]; add.f32 %f0, %f0, %f3;
    ld.shared.f32 %f3, [%r8+8]; add.f32 %f0, %f0, %f3;
    ld.shared.f32 %f3, [%r8+12]; add.f32 %f0, %f0, %f3;
    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd8, %rd0, %rd7;
    setp.ne.u32 %p3, %r1, 0;
    @!%p3 bra GW_ST;
    ld.global.f32 %f4, [%rd8];
    add.f32 %f0, %f0, %f4;
GW_ST:
    st.global.f32 [%rd8], %f0;
DONE:
    ret;
}

// Many rows, few columns: one thread per row.
.visible .entry n2_gemv_tall(
    .param .u64 p_out, .param .u64 p_w, .param .u64 p_x, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_acc
) {
    .reg .pred %p<4>; .reg .u32 %r<12>; .reg .u64 %rd<12>; .reg .f32 %f<6>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_acc];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    mul.lo.u32 %r6, %r5, %r1;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd1, %rd1, %rd3;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, 0;
GT_LOOP:
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p1, %r7, %r1;
    @%p1 bra GT_LOOP;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd0, %rd7;
    setp.ne.u32 %p2, %r2, 0;
    @!%p2 bra GT_ST;
    ld.global.f32 %f3, [%rd8];
    add.f32 %f0, %f0, %f3;
GT_ST:
    st.global.f32 [%rd8], %f0;
DONE:
    ret;
}

// Per group (CTA): v = x .* mul, then norm clip (mode 0) or RMS norm (mode 1), times *scale_ptr.
.visible .entry n2_group_norm(
    .param .u64 p_x, .param .u64 p_mul, .param .u32 p_width, .param .f32 p_thresh,
    .param .u64 p_scale, .param .u32 p_mode
) {
    .shared .align 4 .f32 s_red[4];
    .reg .pred %p<6>; .reg .u32 %r<12>; .reg .u64 %rd<10>; .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_mul];
    ld.param.u32 %r0, [p_width];
    ld.param.f32 %f0, [p_thresh];
    ld.param.u64 %rd2, [p_scale];
    ld.param.u32 %r1, [p_mode];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mul.lo.u32 %r4, %r2, %r0;
    add.u32 %r4, %r4, %r3;
    setp.lt.u32 %p0, %r3, %r0;
    mov.f32 %f1, 0f00000000;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd0, %rd3;
    @!%p0 bra GN_RED;
    ld.global.f32 %f1, [%rd4];
    setp.ne.u64 %p1, %rd1, 0;
    @!%p1 bra GN_RED;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f2, [%rd5];
    mul.f32 %f1, %f1, %f2;
GN_RED:
    mul.f32 %f3, %f1, %f1;
    shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 8, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 4, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 2, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    and.b32 %r5, %r3, 31;
    setp.eq.u32 %p2, %r5, 0;
    shr.u32 %r6, %r3, 5;
    shl.b32 %r6, %r6, 2;
    mov.u32 %r7, s_red;
    add.u32 %r6, %r7, %r6;
    @%p2 st.shared.f32 [%r6], %f3;
    bar.sync 0;
    @!%p0 bra DONE;
    ld.shared.f32 %f3, [%r7];
    ld.shared.f32 %f4, [%r7+4]; add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r7+8]; add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r7+12]; add.f32 %f3, %f3, %f4;
    setp.eq.u32 %p3, %r1, 0;
    @!%p3 bra GN_RMS;
    sqrt.rn.f32 %f5, %f3;
    max.f32 %f5, %f5, %f0;
    div.rn.f32 %f6, %f0, %f5;
    bra GN_APPLY;
GN_RMS:
    cvt.rn.f32.u32 %f5, %r0;
    div.rn.f32 %f7, %f3, %f5;
    add.f32 %f7, %f7, %f0;
    rsqrt.approx.f32 %f6, %f7;
GN_APPLY:
    mul.f32 %f1, %f1, %f6;
    setp.ne.u64 %p4, %rd2, 0;
    @!%p4 bra GN_ST;
    ld.global.f32 %f8, [%rd2];
    mul.f32 %f1, %f1, %f8;
GN_ST:
    st.global.f32 [%rd4], %f1;
DONE:
    ret;
}
"#;
