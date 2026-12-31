//! Neutrino 2 gates, activations, mixture-of-experts selection, short
//! convolutions, depth mixing and KV storage.

pub const PTX_NEUTRINO_SEQ: &str = r#"
// out = a * sigmoid(g)
.visible .entry n2_gate(.param .u64 p_out, .param .u64 p_a, .param .u64 p_g, .param .u32 p_n) {
    .reg .pred %p<2>; .reg .u32 %r<6>; .reg .u64 %rd<8>; .reg .f32 %f<6>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_g];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    mul.f32 %f1, %f1, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f1, %f1;
    add.f32 %f1, %f1, 0f3F800000;
    div.rn.f32 %f0, %f0, %f1;
    st.global.f32 [%rd6], %f0;
DONE:
    ret;
}

// cur = cur - tanh(forget)*cur + tanh(gain)*msg
.visible .entry n2_ctrl(.param .u64 p_cur, .param .u64 p_forget, .param .u64 p_gain, .param .u64 p_msg, .param .u32 p_n) {
    .reg .pred %p<2>; .reg .u32 %r<6>; .reg .u64 %rd<10>; .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_cur];
    ld.param.u64 %rd1, [p_forget];
    ld.param.u64 %rd2, [p_gain];
    ld.param.u64 %rd3, [p_msg];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    add.u64 %rd7, %rd2, %rd4;
    add.u64 %rd8, %rd3, %rd4;
    ld.global.f32 %f0, [%rd5];
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f1, %f1, 0f4038AA3B;
    ex2.approx.ftz.f32 %f1, %f1;
    add.f32 %f1, %f1, 0f3F800000;
    div.rn.f32 %f1, 0f40000000, %f1;
    sub.f32 %f1, 0f3F800000, %f1;
    mul.f32 %f2, %f2, 0f4038AA3B;
    ex2.approx.ftz.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    div.rn.f32 %f2, 0f40000000, %f2;
    sub.f32 %f2, 0f3F800000, %f2;
    mul.f32 %f4, %f1, %f0;
    sub.f32 %f0, %f0, %f4;
    fma.rn.f32 %f0, %f2, %f3, %f0;
    st.global.f32 [%rd5], %f0;
DONE:
    ret;
}

// SiTU: act = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb), gu = [slots][2*ff] (gate first)
.visible .entry n2_situ(.param .u64 p_act, .param .u64 p_gu, .param .u32 p_ff, .param .u32 p_slots, .param .f32 p_beta, .param .f32 p_lb) {
    .reg .pred %p<2>; .reg .u32 %r<12>; .reg .u64 %rd<10>; .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_gu];
    ld.param.u32 %r0, [p_ff];
    ld.param.u32 %r1, [p_slots];
    ld.param.f32 %f0, [p_beta];
    ld.param.f32 %f1, [p_lb];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    mul.lo.u32 %r5, %r0, %r1;
    setp.ge.u32 %p0, %r4, %r5;
    @%p0 bra DONE;
    div.u32 %r6, %r4, %r0;
    mul.lo.u32 %r7, %r6, %r0;
    add.u32 %r8, %r4, %r7;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    mul.wide.u32 %rd5, %r0, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f3, [%rd6];
    div.rn.f32 %f4, %f2, %f0;
    mul.f32 %f4, %f4, 0f4038AA3B;
    ex2.approx.ftz.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    div.rn.f32 %f4, 0f40000000, %f4;
    sub.f32 %f4, 0f3F800000, %f4;
    mul.f32 %f4, %f4, %f0;
    mul.f32 %f5, %f2, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f5, %f5;
    add.f32 %f5, %f5, 0f3F800000;
    div.rn.f32 %f4, %f4, %f5;
    div.rn.f32 %f6, %f3, %f1;
    mul.f32 %f6, %f6, 0f4038AA3B;
    ex2.approx.ftz.f32 %f6, %f6;
    add.f32 %f6, %f6, 0f3F800000;
    div.rn.f32 %f6, 0f40000000, %f6;
    sub.f32 %f6, 0f3F800000, %f6;
    mul.f32 %f6, %f6, %f1;
    mul.f32 %f4, %f4, %f6;
    mul.wide.u32 %rd7, %r4, 4;
    add.u64 %rd8, %rd0, %rd7;
    st.global.f32 [%rd8], %f4;
DONE:
    ret;
}

// out[j] = sum over slots of part[s*n + j]
.visible .entry n2_sum_slots(.param .u64 p_out, .param .u64 p_part, .param .u32 p_n, .param .u32 p_slots) {
    .reg .pred %p<2>; .reg .u32 %r<10>; .reg .u64 %rd<8>; .reg .f32 %f<4>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_part];
    ld.param.u32 %r0, [p_n];
    ld.param.u32 %r1, [p_slots];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r5, 0;
    mov.u32 %r6, %r4;
SS_LOOP:
    mul.wide.u32 %rd2, %r6, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    add.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, %r0;
    add.u32 %r5, %r5, 1;
    setp.lt.u32 %p1, %r5, %r1;
    @%p1 bra SS_LOOP;
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f0;
DONE:
    ret;
}

// logits[t] = cap * tanh(result[pos[t]] / cap)
.visible .entry n2_gather(.param .u64 p_logits, .param .u64 p_result, .param .u64 p_pos, .param .u32 p_n, .param .f32 p_cap) {
    .reg .pred %p<2>; .reg .u32 %r<8>; .reg .u64 %rd<10>; .reg .f32 %f<6>;
    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_result];
    ld.param.u64 %rd2, [p_pos];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f0, [p_cap];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.u32 %r4, [%rd4];
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    div.rn.f32 %f1, %f1, %f0;
    mul.f32 %f1, %f1, 0f4038AA3B;
    ex2.approx.ftz.f32 %f1, %f1;
    add.f32 %f1, %f1, 0f3F800000;
    div.rn.f32 %f1, 0f40000000, %f1;
    sub.f32 %f1, 0f3F800000, %f1;
    mul.f32 %f1, %f1, %f0;
    add.u64 %rd7, %rd0, %rd3;
    st.global.f32 [%rd7], %f1;
DONE:
    ret;
}

// 128 experts: pick the 8 largest sigmoid(logit)+bias; weights = scale * p / sum(p).
.visible .entry n2_top8(.param .u64 p_logits, .param .u64 p_bias, .param .u64 p_ids, .param .u64 p_w, .param .f32 p_scale) {
    .shared .align 4 .f32 s_key[128];
    .shared .align 4 .f32 s_sel[8];
    .reg .pred %p<6>; .reg .u32 %r<12>; .reg .u64 %rd<12>; .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u64 %rd3, [p_w];
    ld.param.f32 %f0, [p_scale];
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd4, %r0, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    mul.f32 %f1, %f1, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f1, %f1;
    add.f32 %f1, %f1, 0f3F800000;
    rcp.rn.f32 %f1, %f1;          // p
    add.f32 %f3, %f1, %f2;        // key
    shl.b32 %r1, %r0, 2;
    mov.u32 %r2, s_key;
    add.u32 %r3, %r2, %r1;
    st.shared.f32 [%r3], %f3;
    bar.sync 0;
    mov.u32 %r4, 0;               // rank
    mov.u32 %r5, 0;               // other index
TK_LOOP:
    shl.b32 %r6, %r5, 2;
    add.u32 %r6, %r2, %r6;
    ld.shared.f32 %f4, [%r6];
    setp.gt.f32 %p0, %f4, %f3;
    setp.eq.f32 %p1, %f4, %f3;
    setp.lt.u32 %p2, %r5, %r0;
    and.pred %p1, %p1, %p2;
    or.pred %p0, %p0, %p1;
    @%p0 add.u32 %r4, %r4, 1;
    add.u32 %r5, %r5, 1;
    setp.lt.u32 %p3, %r5, 128;
    @%p3 bra TK_LOOP;
    setp.lt.u32 %p4, %r4, 8;
    @!%p4 bra TK_SYNC;
    mul.wide.u32 %rd7, %r4, 4;
    add.u64 %rd8, %rd2, %rd7;
    st.global.u32 [%rd8], %r0;
    shl.b32 %r7, %r4, 2;
    mov.u32 %r8, s_sel;
    add.u32 %r7, %r8, %r7;
    st.shared.f32 [%r7], %f1;
TK_SYNC:
    bar.sync 0;
    setp.ge.u32 %p5, %r0, 8;
    @%p5 bra DONE;
    mov.u32 %r8, s_sel;
    ld.shared.f32 %f5, [%r8];
    ld.shared.f32 %f6, [%r8+4];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%r8+8];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%r8+12]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%r8+16]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%r8+20]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%r8+24]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%r8+28]; add.f32 %f5, %f5, %f6;
    add.f32 %f5, %f5, 0f1E3CE508; // 1e-20
    add.u32 %r9, %r8, %r1;
    ld.shared.f32 %f7, [%r9];
    div.rn.f32 %f7, %f7, %f5;
    mul.f32 %f7, %f7, %f0;
    add.u64 %rd9, %rd3, %rd4;
    st.global.f32 [%rd9], %f7;
DONE:
    ret;
}

// Causal 4-tap depthwise conv; hist holds the last 3 raw inputs, ring-indexed by position.
.visible .entry n2_conv(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_w, .param .u64 p_dyn,
    .param .u64 p_hist, .param .u64 p_pos, .param .u32 p_n, .param .f32 p_inv
) {
    .reg .pred %p<4>; .reg .u32 %r<20>; .reg .u64 %rd<20>; .reg .f32 %f<20>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_dyn];
    ld.param.u64 %rd4, [p_hist];
    ld.param.u64 %rd5, [p_pos];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f0, [p_inv];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra DONE;
    ld.global.u32 %r4, [%rd5];
    rem.u32 %r5, %r4, 3;
    add.u32 %r6, %r4, 1; rem.u32 %r6, %r6, 3;
    add.u32 %r7, %r4, 2; rem.u32 %r7, %r7, 3;
    mad.lo.u32 %r8, %r5, %r0, %r3;
    mad.lo.u32 %r9, %r6, %r0, %r3;
    mad.lo.u32 %r10, %r7, %r0, %r3;
    mul.wide.u32 %rd6, %r8, 4;  add.u64 %rd7, %rd4, %rd6;
    mul.wide.u32 %rd8, %r9, 4;  add.u64 %rd9, %rd4, %rd8;
    mul.wide.u32 %rd10, %r10, 4; add.u64 %rd11, %rd4, %rd10;
    ld.global.f32 %f3, [%rd7];    // t-3
    ld.global.f32 %f2, [%rd9];    // t-2
    ld.global.f32 %f1, [%rd11];   // t-1
    mul.wide.u32 %rd12, %r3, 4;
    add.u64 %rd13, %rd1, %rd12;
    ld.global.f32 %f4, [%rd13];   // t
    mul.wide.u32 %rd14, %r3, 16;
    add.u64 %rd15, %rd2, %rd14;
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd15];
    mul.f32 %f9, %f5, %f3;
    fma.rn.f32 %f9, %f6, %f2, %f9;
    fma.rn.f32 %f9, %f7, %f1, %f9;
    fma.rn.f32 %f9, %f8, %f4, %f9;
    setp.ne.u64 %p1, %rd3, 0;
    @!%p1 bra CV_OUT;
    shr.u32 %r11, %r3, 7;
    mul.wide.u32 %rd16, %r11, 16;
    add.u64 %rd17, %rd3, %rd16;
    ld.global.v4.f32 {%f10, %f11, %f12, %f13}, [%rd17];
    fma.rn.f32 %f9, %f10, %f4, %f9;
    fma.rn.f32 %f9, %f11, %f1, %f9;
    fma.rn.f32 %f9, %f12, %f2, %f9;
    fma.rn.f32 %f9, %f13, %f3, %f9;
CV_OUT:
    add.f32 %f9, %f9, %f4;
    mul.f32 %f9, %f9, %f0;
    add.u64 %rd18, %rd0, %rd12;
    st.global.f32 [%rd18], %f9;
    st.global.f32 [%rd7], %f4;
DONE:
    ret;
}

// Attention-residual mix: states[ns][n] are RMS-normalized, scored against each query,
// softmaxed, and recombined. grid.x = query.
.visible .entry n2_mix(
    .param .u64 p_out, .param .u64 p_states, .param .u64 p_q, .param .u32 p_ns, .param .u32 p_n
) {
    .shared .align 4 .f32 s_red[8];
    .shared .align 4 .f32 s_red2[8];
    .shared .align 4 .f32 s_ss[8];
    .shared .align 4 .f32 s_dot[8];
    .shared .align 4 .f32 s_coef[8];
    .reg .pred %p<6>; .reg .u32 %r<20>; .reg .u64 %rd<14>; .reg .f32 %f<16>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_states];
    ld.param.u64 %rd2, [p_q];
    ld.param.u32 %r0, [p_ns];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mul.lo.u32 %r6, %r2, %r1;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd2, %rd2, %rd3;
    add.u64 %rd0, %rd0, %rd3;
    mov.u32 %r7, 0;               // state
MX_STATE:
    mul.lo.u32 %r8, %r7, %r1;
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, %r3;
MX_ELEM:
    setp.ge.u32 %p0, %r9, %r1;
    @%p0 bra MX_RED;
    add.u32 %r10, %r8, %r9;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    mul.wide.u32 %rd6, %r9, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f3, [%rd7];
    fma.rn.f32 %f0, %f2, %f2, %f0;
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r9, %r9, 256;
    bra MX_ELEM;
MX_RED:
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1, 8, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1, 4, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1, 2, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1, 1, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shl.b32 %r11, %r5, 2;
    setp.eq.u32 %p1, %r4, 0;
    mov.u32 %r12, s_red;
    add.u32 %r12, %r12, %r11;
    @%p1 st.shared.f32 [%r12], %f0;
    mov.u32 %r13, s_red2;
    add.u32 %r13, %r13, %r11;
    @%p1 st.shared.f32 [%r13], %f1;
    bar.sync 0;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra MX_NEXT;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.u32 %r14, 0;
MX_SUM:
    shl.b32 %r15, %r14, 2;
    mov.u32 %r16, s_red;
    add.u32 %r16, %r16, %r15;
    ld.shared.f32 %f7, [%r16];
    add.f32 %f5, %f5, %f7;
    mov.u32 %r17, s_red2;
    add.u32 %r17, %r17, %r15;
    ld.shared.f32 %f8, [%r17];
    add.f32 %f6, %f6, %f8;
    add.u32 %r14, %r14, 1;
    setp.lt.u32 %p3, %r14, 8;
    @%p3 bra MX_SUM;
    shl.b32 %r15, %r7, 2;
    mov.u32 %r16, s_ss;
    add.u32 %r16, %r16, %r15;
    st.shared.f32 [%r16], %f5;
    mov.u32 %r17, s_dot;
    add.u32 %r17, %r17, %r15;
    st.shared.f32 [%r17], %f6;
MX_NEXT:
    bar.sync 0;
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p4, %r7, %r0;
    @%p4 bra MX_STATE;

    // Thread 0: scores -> softmax -> coefficient per state (includes the RMS factor).
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra MX_COEF_DONE;
    cvt.rn.f32.u32 %f9, %r1;
    rsqrt.approx.f32 %f10, %f9;
    mov.f32 %f11, 0fFF800000;     // max
    mov.u32 %r14, 0;
MX_SC:
    shl.b32 %r15, %r14, 2;
    mov.u32 %r16, s_ss;
    add.u32 %r16, %r16, %r15;
    ld.shared.f32 %f5, [%r16];
    mov.u32 %r17, s_dot;
    add.u32 %r17, %r17, %r15;
    ld.shared.f32 %f6, [%r17];
    div.rn.f32 %f5, %f5, %f9;
    add.f32 %f5, %f5, 0f358637BD; // 1e-6
    rsqrt.approx.f32 %f5, %f5;    // rms factor
    mul.f32 %f6, %f6, %f5;
    mul.f32 %f6, %f6, %f10;       // score
    st.shared.f32 [%r16], %f5;
    st.shared.f32 [%r17], %f6;
    max.f32 %f11, %f11, %f6;
    add.u32 %r14, %r14, 1;
    setp.lt.u32 %p3, %r14, %r0;
    @%p3 bra MX_SC;
    mov.f32 %f12, 0f00000000;
    mov.u32 %r14, 0;
MX_EXP:
    shl.b32 %r15, %r14, 2;
    mov.u32 %r17, s_dot;
    add.u32 %r17, %r17, %r15;
    ld.shared.f32 %f6, [%r17];
    sub.f32 %f6, %f6, %f11;
    mul.f32 %f6, %f6, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f6, %f6;
    st.shared.f32 [%r17], %f6;
    add.f32 %f12, %f12, %f6;
    add.u32 %r14, %r14, 1;
    setp.lt.u32 %p3, %r14, %r0;
    @%p3 bra MX_EXP;
    mov.u32 %r14, 0;
MX_CO:
    shl.b32 %r15, %r14, 2;
    mov.u32 %r16, s_ss;
    add.u32 %r16, %r16, %r15;
    ld.shared.f32 %f5, [%r16];
    mov.u32 %r17, s_dot;
    add.u32 %r17, %r17, %r15;
    ld.shared.f32 %f6, [%r17];
    div.rn.f32 %f6, %f6, %f12;
    mul.f32 %f6, %f6, %f5;
    mov.u32 %r18, s_coef;
    add.u32 %r18, %r18, %r15;
    st.shared.f32 [%r18], %f6;
    add.u32 %r14, %r14, 1;
    setp.lt.u32 %p3, %r14, %r0;
    @%p3 bra MX_CO;
MX_COEF_DONE:
    bar.sync 0;
    mov.u32 %r9, %r3;
MX_OUT:
    setp.ge.u32 %p0, %r9, %r1;
    @%p0 bra DONE;
    mov.f32 %f13, 0f00000000;
    mov.u32 %r7, 0;
    mov.u32 %r10, %r9;
MX_ACC:
    shl.b32 %r15, %r7, 2;
    mov.u32 %r18, s_coef;
    add.u32 %r18, %r18, %r15;
    ld.shared.f32 %f6, [%r18];
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    fma.rn.f32 %f13, %f6, %f2, %f13;
    add.u32 %r10, %r10, %r1;
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p4, %r7, %r0;
    @%p4 bra MX_ACC;
    mul.wide.u32 %rd8, %r9, 4;
    add.u64 %rd9, %rd0, %rd8;
    st.global.f32 [%rd9], %f13;
    add.u32 %r9, %r9, 256;
    bra MX_OUT;
DONE:
    ret;
}
"#;
