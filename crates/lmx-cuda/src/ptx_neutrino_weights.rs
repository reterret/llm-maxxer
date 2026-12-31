//! Neutrino 2 packed-weight kernels (NF codes, trellis codes) and its
//! relative-position attention with a zero-logit sink.

pub const PTX_NEUTRINO_WEIGHTS: &str = r#"
// y = W x for NF-coded W. CTA = 32 rows x 6 warps; lane = row (matches the word interleave).
// Per (row block, column group): 16 words of f16 row scales, then group*bits code words.
.visible .entry n2_nf(
    .param .u64 p_out, .param .u64 p_data, .param .u64 p_x, .param .u64 p_table,
    .param .u32 p_bits, .param .u32 p_group, .param .u32 p_ngroups, .param .f32 p_factor, .param .u32 p_acc
) {
    .shared .align 16 .f32 s_x[3072];
    .shared .align 4 .f32 s_p[192];
    .reg .pred %p<6>; .reg .u32 %r<32>; .reg .u64 %rd<16>; .reg .f32 %f<10>; .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_data];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_table];
    ld.param.u32 %r0, [p_bits];
    ld.param.u32 %r1, [p_group];
    ld.param.u32 %r2, [p_ngroups];
    ld.param.f32 %f0, [p_factor];
    ld.param.u32 %r3, [p_acc];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    and.b32 %r6, %r5, 31;          // lane
    shr.u32 %r7, %r5, 5;           // warp
    mul.lo.u32 %r8, %r2, %r1;      // cols
    mov.u32 %r9, %r5;
NF_LOADX:
    setp.ge.u32 %p0, %r9, %r8;
    @%p0 bra NF_LOADED;
    mul.wide.u32 %rd4, %r9, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f1, [%rd5];
    shl.b32 %r10, %r9, 2;
    mov.u32 %r11, s_x;
    add.u32 %r10, %r11, %r10;
    st.shared.f32 [%r10], %f1;
    add.u32 %r9, %r9, 192;
    bra NF_LOADX;
NF_LOADED:
    bar.sync 0;
    // table offset of this code width: 3 bits -> 0, 4 -> 64, 5 -> 320
    mov.u32 %r12, 0;
    setp.eq.u32 %p1, %r0, 4;
    @%p1 mov.u32 %r12, 64;
    setp.eq.u32 %p1, %r0, 5;
    @%p1 mov.u32 %r12, 320;
    mul.wide.u32 %rd4, %r12, 4;
    add.u64 %rd3, %rd3, %rd4;
    mul.lo.u32 %r13, %r1, %r0;
    add.u32 %r13, %r13, 16;        // words per group
    mul.lo.u32 %r14, %r2, %r13;
    mul.lo.u32 %r14, %r14, %r4;    // row-block base word
    shl.b32 %r15, %r0, 1;          // pair width
    mov.u32 %r16, 1;
    shl.b32 %r16, %r16, %r15;
    sub.u32 %r16, %r16, 1;         // pair mask
    shr.u32 %r17, %r1, 5;          // chunks per group
    mov.f32 %f2, 0f00000000;       // y
    mov.u32 %r18, %r7;             // group
NF_GROUP:
    setp.ge.u32 %p0, %r18, %r2;
    @%p0 bra NF_GROUPS_DONE;
    mad.lo.u32 %r19, %r18, %r13, %r14;
    mul.wide.u32 %rd4, %r19, 4;
    add.u64 %rd5, %rd1, %rd4;      // group base
    mul.wide.u32 %rd6, %r6, 2;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f3, %h0;          // row scale
    add.u32 %r20, %r6, 16;
    mul.wide.u32 %rd8, %r20, 4;
    add.u64 %rd9, %rd5, %rd8;      // next code word of this row
    mul.lo.u32 %r21, %r18, %r1;    // column
    shl.b32 %r21, %r21, 2;
    mov.u32 %r22, s_x;
    add.u32 %r21, %r22, %r21;      // shared address of x[column]
    mov.f32 %f4, 0f00000000;
    mov.u64 %rd10, 0;              // bit buffer
    mov.u32 %r23, 0;               // bits available
    mul.lo.u32 %r24, %r17, 16;     // pairs left
NF_PAIR:
    setp.lt.u32 %p2, %r23, %r15;
    @!%p2 bra NF_HAVE;
    ld.global.u32 %r25, [%rd9];
    add.u64 %rd9, %rd9, 128;
    cvt.u64.u32 %rd11, %r25;
    shl.b64 %rd11, %rd11, %r23;
    or.b64 %rd10, %rd10, %rd11;
    add.u32 %r23, %r23, 32;
NF_HAVE:
    cvt.u32.u64 %r26, %rd10;
    and.b32 %r26, %r26, %r16;
    shr.u64 %rd10, %rd10, %r15;
    sub.u32 %r23, %r23, %r15;
    mul.wide.u32 %rd12, %r26, 4;
    add.u64 %rd13, %rd3, %rd12;
    ld.global.nc.u32 %r27, [%rd13];
    shl.b32 %r28, %r27, 24;
    shr.s32 %r28, %r28, 24;
    shl.b32 %r29, %r27, 16;
    shr.s32 %r29, %r29, 24;
    cvt.rn.f32.s32 %f5, %r28;
    cvt.rn.f32.s32 %f6, %r29;
    ld.shared.v2.f32 {%f7, %f8}, [%r21];
    fma.rn.f32 %f4, %f5, %f7, %f4;
    fma.rn.f32 %f4, %f6, %f8, %f4;
    add.u32 %r21, %r21, 8;
    sub.u32 %r24, %r24, 1;
    setp.gt.u32 %p3, %r24, 0;
    @%p3 bra NF_PAIR;
    mul.f32 %f3, %f3, %f0;
    fma.rn.f32 %f2, %f4, %f3, %f2;
    add.u32 %r18, %r18, 6;
    bra NF_GROUP;
NF_GROUPS_DONE:
    shl.b32 %r10, %r5, 2;
    mov.u32 %r11, s_p;
    add.u32 %r10, %r11, %r10;
    st.shared.f32 [%r10], %f2;
    bar.sync 0;
    setp.eq.u32 %p4, %r7, 0;
    @!%p4 bra DONE;
    ld.shared.f32 %f2, [%r10];
    ld.shared.f32 %f9, [%r10+128]; add.f32 %f2, %f2, %f9;
    ld.shared.f32 %f9, [%r10+256]; add.f32 %f2, %f2, %f9;
    ld.shared.f32 %f9, [%r10+384]; add.f32 %f2, %f2, %f9;
    ld.shared.f32 %f9, [%r10+512]; add.f32 %f2, %f2, %f9;
    ld.shared.f32 %f9, [%r10+640]; add.f32 %f2, %f2, %f9;
    shl.b32 %r30, %r4, 5;
    add.u32 %r30, %r30, %r6;
    mul.wide.u32 %rd14, %r30, 4;
    add.u64 %rd15, %rd0, %rd14;
    setp.ne.u32 %p5, %r3, 0;
    @!%p5 bra NF_ST;
    ld.global.f32 %f9, [%rd15];
    add.f32 %f2, %f2, %f9;
NF_ST:
    st.global.f32 [%rd15], %f2;
DONE:
    ret;
}

// Trellis-coded GEMV. grid = (rows/32, slots); CTA = tiles_per_row warps, lane = row.
// Each step decodes 4 weights from a 16-bit window of a big-endian bit string.
.visible .entry n2_trellis(
    .param .u64 p_out, .param .u64 p_data, .param .u64 p_index, .param .u64 p_scale,
    .param .u64 p_codebook, .param .u64 p_x, .param .u64 p_ids, .param .u64 p_w,
    .param .u32 p_tpr, .param .u32 p_rows, .param .u32 p_xstride
) {
    .shared .align 16 .f32 s_x[2304];
    .shared .align 4 .f32 s_p[128];
    .reg .pred %p<6>; .reg .u32 %r<40>; .reg .u64 %rd<20>; .reg .f32 %f<16>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_data];
    ld.param.u64 %rd2, [p_index];
    ld.param.u64 %rd3, [p_scale];
    ld.param.u64 %rd4, [p_codebook];
    ld.param.u64 %rd5, [p_x];
    ld.param.u64 %rd6, [p_ids];
    ld.param.u64 %rd7, [p_w];
    ld.param.u32 %r0, [p_tpr];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_xstride];
    mov.u32 %r3, %ctaid.x;         // row block
    mov.u32 %r4, %ctaid.y;         // slot
    mov.u32 %r5, %tid.x;
    and.b32 %r6, %r5, 31;          // lane = row in block
    shr.u32 %r7, %r5, 5;           // tile
    mul.lo.u32 %r8, %r0, 576;      // cols
    mul.lo.u32 %r9, %r4, %r2;
    mul.wide.u32 %rd8, %r9, 4;
    add.u64 %rd5, %rd5, %rd8;
    shl.b32 %r10, %r0, 5;          // threads
    mov.u32 %r11, %r5;
TR_LOADX:
    setp.ge.u32 %p0, %r11, %r8;
    @%p0 bra TR_LOADED;
    mul.wide.u32 %rd9, %r11, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.global.f32 %f1, [%rd10];
    shl.b32 %r12, %r11, 2;
    mov.u32 %r13, s_x;
    add.u32 %r12, %r13, %r12;
    st.shared.f32 [%r12], %f1;
    add.u32 %r11, %r11, %r10;
    bra TR_LOADX;
TR_LOADED:
    bar.sync 0;
    mul.wide.u32 %rd9, %r4, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.global.u32 %r14, [%rd10];   // expert id
    add.u64 %rd11, %rd7, %rd9;
    ld.global.f32 %f2, [%rd11];    // expert weight
    shl.b32 %r15, %r14, 1;
    mul.wide.u32 %rd12, %r15, 4;
    add.u64 %rd13, %rd2, %rd12;
    ld.global.u32 %r16, [%rd13];   // first word
    ld.global.u32 %r17, [%rd13+4]; // rate
    mad.lo.u32 %r18, %r17, 144, 31;
    shr.u32 %r18, %r18, 5;         // words per tile
    mul.lo.u32 %r19, %r3, %r0;
    add.u32 %r19, %r19, %r7;
    mul.lo.u32 %r19, %r19, %r18;
    shl.b32 %r19, %r19, 5;
    add.u32 %r19, %r19, %r16;
    add.u32 %r19, %r19, %r6;       // word index of this row's tile word 0
    mul.wide.u32 %rd14, %r19, 4;
    add.u64 %rd15, %rd1, %rd14;    // address of word 0
    ld.global.u32 %r20, [%rd15];   // cur = word[0]
    sub.u32 %r21, %r18, 1;
    shl.b32 %r21, %r21, 7;         // (tw-1)*32 words*4 bytes
    cvt.u64.u32 %rd16, %r21;
    add.u64 %rd16, %rd15, %rd16;
    ld.global.u32 %r22, [%rd16];   // prev = word[tw-1]
    mov.u32 %r23, 0;               // cur word number
    and.b32 %r24, %r17, 1;
    shl.b32 %r24, %r24, 4;
    add.u32 %r25, %r24, %r17;      // end bit of step 0
    mov.f32 %f3, 0f00000000;
    mul.lo.u32 %r26, %r7, 2304;    // tile * 576 cols * 4 bytes
    mov.u32 %r27, s_x;
    add.u32 %r26, %r27, %r26;
    mov.u32 %r28, 144;
TR_STEP:
    sub.u32 %r29, %r25, 1;
    shr.u32 %r29, %r29, 5;         // k
    setp.gt.u32 %p1, %r29, %r23;
    @!%p1 bra TR_HAVE;
    mov.u32 %r22, %r20;
    mov.u32 %r23, %r29;
    shl.b32 %r30, %r29, 7;
    cvt.u64.u32 %rd17, %r30;
    add.u64 %rd17, %rd15, %rd17;
    ld.global.u32 %r20, [%rd17];
TR_HAVE:
    add.u32 %r31, %r29, 1;
    shl.b32 %r31, %r31, 5;
    sub.u32 %r31, %r31, %r25;      // shift
    shf.r.wrap.b32 %r32, %r20, %r22, %r31;
    and.b32 %r32, %r32, 0xFFFF;
    shr.u32 %r33, %r32, 8;  xor.b32 %r32, %r32, %r33;
    mul.lo.u32 %r32, %r32, 0x88B5; and.b32 %r32, %r32, 0xFFFF;
    shr.u32 %r33, %r32, 7;  xor.b32 %r32, %r32, %r33;
    mul.lo.u32 %r32, %r32, 0xDB2D; and.b32 %r32, %r32, 0xFFFF;
    shr.u32 %r33, %r32, 9;  xor.b32 %r32, %r32, %r33;
    and.b32 %r34, %r32, 1023;
    mul.wide.u32 %rd18, %r34, 4;
    add.u64 %rd19, %rd4, %rd18;
    ld.global.nc.u32 %r35, [%rd19];
    shr.u32 %r36, %r32, 14;
    shl.b32 %r36, %r36, 3;
    shf.r.wrap.b32 %r35, %r35, %r35, %r36;
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%r26];
    bfe.s32 %r37, %r35, 0, 8;
    cvt.rn.f32.s32 %f8, %r37;
    shl.b32 %r38, %r32, 21; and.b32 %r38, %r38, 0x80000000;
    mov.b32 %r39, %f8; xor.b32 %r39, %r39, %r38; mov.b32 %f8, %r39;
    fma.rn.f32 %f3, %f8, %f4, %f3;
    bfe.s32 %r37, %r35, 8, 8;
    cvt.rn.f32.s32 %f9, %r37;
    shl.b32 %r38, %r32, 20; and.b32 %r38, %r38, 0x80000000;
    mov.b32 %r39, %f9; xor.b32 %r39, %r39, %r38; mov.b32 %f9, %r39;
    fma.rn.f32 %f3, %f9, %f5, %f3;
    bfe.s32 %r37, %r35, 16, 8;
    cvt.rn.f32.s32 %f10, %r37;
    shl.b32 %r38, %r32, 19; and.b32 %r38, %r38, 0x80000000;
    mov.b32 %r39, %f10; xor.b32 %r39, %r39, %r38; mov.b32 %f10, %r39;
    fma.rn.f32 %f3, %f10, %f6, %f3;
    bfe.s32 %r37, %r35, 24, 8;
    cvt.rn.f32.s32 %f11, %r37;
    shl.b32 %r38, %r32, 18; and.b32 %r38, %r38, 0x80000000;
    mov.b32 %r39, %f11; xor.b32 %r39, %r39, %r38; mov.b32 %f11, %r39;
    fma.rn.f32 %f3, %f11, %f7, %f3;
    add.u32 %r26, %r26, 16;
    add.u32 %r25, %r25, %r17;
    sub.u32 %r28, %r28, 1;
    setp.gt.u32 %p2, %r28, 0;
    @%p2 bra TR_STEP;
    shl.b32 %r12, %r5, 2;
    mov.u32 %r13, s_p;
    add.u32 %r12, %r13, %r12;
    st.shared.f32 [%r12], %f3;
    bar.sync 0;
    setp.eq.u32 %p3, %r7, 0;
    @!%p3 bra DONE;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r11, 0;
TR_SUM:
    ld.shared.f32 %f12, [%r12];
    add.f32 %f3, %f3, %f12;
    add.u32 %r12, %r12, 128;
    add.u32 %r11, %r11, 1;
    setp.lt.u32 %p4, %r11, %r0;
    @%p4 bra TR_SUM;
    shl.b32 %r30, %r3, 5;
    add.u32 %r30, %r30, %r6;       // row
    mad.lo.u32 %r31, %r14, %r1, %r30;
    mul.wide.u32 %rd17, %r31, 4;
    add.u64 %rd17, %rd3, %rd17;
    ld.global.f32 %f13, [%rd17];   // row scale
    mul.f32 %f3, %f3, %f13;
    mul.f32 %f3, %f3, %f2;
    mad.lo.u32 %r32, %r4, %r1, %r30;
    mul.wide.u32 %rd18, %r32, 4;
    add.u64 %rd18, %rd0, %rd18;
    st.global.f32 [%rd18], %f3;
DONE:
    ret;
}

// Append this step's K and V (8 heads x 128) at slot = pos & mask.
.visible .entry n2_kv_store(.param .u64 p_kc, .param .u64 p_vc, .param .u64 p_k, .param .u64 p_v, .param .u64 p_pos, .param .u32 p_mask) {
    .reg .pred %p<2>; .reg .u32 %r<10>; .reg .u64 %rd<14>; .reg .f32 %f<4>; .reg .b16 %h<2>;
    ld.param.u64 %rd0, [p_kc];
    ld.param.u64 %rd1, [p_vc];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u64 %rd4, [p_pos];
    ld.param.u32 %r0, [p_mask];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;
    setp.ge.u32 %p0, %r3, 1024;
    @%p0 bra DONE;
    ld.global.u32 %r4, [%rd4];
    and.b32 %r4, %r4, %r0;
    mad.lo.u32 %r5, %r4, 1024, %r3;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd2, %rd5;
    add.u64 %rd7, %rd3, %rd5;
    ld.global.f32 %f0, [%rd6];
    ld.global.f32 %f1, [%rd7];
    cvt.rn.f16.f32 %h0, %f0;
    cvt.rn.f16.f32 %h1, %f1;
    mul.wide.u32 %rd8, %r5, 2;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    st.global.b16 [%rd9], %h0;
    st.global.b16 [%rd10], %h1;
DONE:
    ret;
}

// 24 query heads over 8 KV heads; logit s = q.k/sqrt(128) + bias[d] - sink, plus a zero sink.
.visible .entry n2_attn(
    .param .u64 p_out, .param .u64 p_q, .param .u64 p_kc, .param .u64 p_vc, .param .u64 p_r,
    .param .u64 p_bias, .param .u64 p_sinks, .param .u64 p_scratch, .param .u64 p_pos,
    .param .u32 p_mask, .param .u32 p_window, .param .u32 p_stride, .param .f32 p_scale
) {
    .shared .align 16 .f32 s_q[128];
    .shared .align 16 .f32 s_r[16];
    .shared .align 4 .f32 s_red[4];
    .shared .align 4 .f32 s_m;
    .shared .align 4 .f32 s_inv;
    .reg .pred %p<8>; .reg .u32 %r<32>; .reg .u64 %rd<24>; .reg .f32 %f<24>; .reg .b16 %h<6>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_kc];
    ld.param.u64 %rd3, [p_vc];
    ld.param.u64 %rd4, [p_r];
    ld.param.u64 %rd5, [p_bias];
    ld.param.u64 %rd6, [p_sinks];
    ld.param.u64 %rd7, [p_scratch];
    ld.param.u64 %rd8, [p_pos];
    ld.param.u32 %r0, [p_mask];
    ld.param.u32 %r1, [p_window];
    ld.param.u32 %r2, [p_stride];
    ld.param.f32 %f0, [p_scale];
    mov.u32 %r3, %ctaid.x;         // head
    mov.u32 %r4, %tid.x;
    div.u32 %r5, %r3, 3;           // kv head
    ld.global.u32 %r6, [%rd8];     // pos
    add.u32 %r7, %r6, 1;           // end
    mov.u32 %r8, 0;                // start
    setp.eq.u32 %p0, %r1, 0;
    @%p0 bra AT_START_DONE;
    setp.gt.u32 %p1, %r7, %r1;
    @%p1 sub.u32 %r8, %r7, %r1;
AT_START_DONE:
    // load this head's query (and the 16 relative features)
    shl.b32 %r9, %r3, 7;
    add.u32 %r9, %r9, %r4;
    mul.wide.u32 %rd9, %r9, 4;
    add.u64 %rd10, %rd1, %rd9;
    ld.global.f32 %f1, [%rd10];
    shl.b32 %r10, %r4, 2;
    mov.u32 %r11, s_q;
    add.u32 %r11, %r11, %r10;
    st.shared.f32 [%r11], %f1;
    setp.lt.u32 %p2, %r4, 16;
    @!%p2 bra AT_R_DONE;
    shl.b32 %r12, %r3, 4;
    add.u32 %r12, %r12, %r4;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd4, %rd11;
    ld.global.f32 %f2, [%rd12];
    mov.u32 %r13, s_r;
    add.u32 %r13, %r13, %r10;
    st.shared.f32 [%r13], %f2;
AT_R_DONE:
    mul.wide.u32 %rd13, %r3, 4;
    add.u64 %rd14, %rd6, %rd13;
    ld.global.f32 %f3, [%rd14];    // sink of this head
    mul.lo.u32 %r14, %r3, %r2;
    mul.wide.u32 %rd15, %r14, 4;
    add.u64 %rd7, %rd7, %rd15;     // this head's score scratch
    bar.sync 0;

    // phase 1: scores, thread t owns positions start+t, start+t+128, ...
    mov.f32 %f4, 0fFF800000;       // local max
    add.u32 %r15, %r8, %r4;        // j
AT_SC_J:
    setp.ge.u32 %p0, %r15, %r7;
    @%p0 bra AT_SC_DONE;
    and.b32 %r16, %r15, %r0;
    shl.b32 %r16, %r16, 3;
    add.u32 %r16, %r16, %r5;
    cvt.u64.u32 %rd16, %r16;
    shl.b64 %rd16, %rd16, 8;       // * 128 f16
    add.u64 %rd17, %rd2, %rd16;
    mov.f32 %f5, 0f00000000;
    mov.u32 %r17, s_q;
    mov.u32 %r18, 32;
AT_DOT:
    ld.global.v4.b16 {%h0, %h1, %h2, %h3}, [%rd17];
    ld.shared.v4.f32 {%f6, %f7, %f8, %f9}, [%r17];
    cvt.f32.f16 %f10, %h0; fma.rn.f32 %f5, %f10, %f6, %f5;
    cvt.f32.f16 %f11, %h1; fma.rn.f32 %f5, %f11, %f7, %f5;
    cvt.f32.f16 %f12, %h2; fma.rn.f32 %f5, %f12, %f8, %f5;
    cvt.f32.f16 %f13, %h3; fma.rn.f32 %f5, %f13, %f9, %f5;
    add.u64 %rd17, %rd17, 8;
    add.u32 %r17, %r17, 16;
    sub.u32 %r18, %r18, 1;
    setp.gt.u32 %p1, %r18, 0;
    @%p1 bra AT_DOT;
    mul.f32 %f5, %f5, %f0;
    sub.u32 %r19, %r6, %r15;       // distance
    setp.lt.u32 %p2, %r19, 1024;
    @!%p2 bra AT_BIAS_DONE;
    shl.b32 %r20, %r19, 4;
    mul.wide.u32 %rd18, %r20, 4;
    add.u64 %rd19, %rd5, %rd18;
    mov.u32 %r21, s_r;
    mov.u32 %r22, 4;
AT_BIAS:
    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd19];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r21];
    fma.rn.f32 %f5, %f6, %f10, %f5;
    fma.rn.f32 %f5, %f7, %f11, %f5;
    fma.rn.f32 %f5, %f8, %f12, %f5;
    fma.rn.f32 %f5, %f9, %f13, %f5;
    add.u64 %rd19, %rd19, 16;
    add.u32 %r21, %r21, 16;
    sub.u32 %r22, %r22, 1;
    setp.gt.u32 %p3, %r22, 0;
    @%p3 bra AT_BIAS;
AT_BIAS_DONE:
    sub.f32 %f5, %f5, %f3;
    sub.u32 %r23, %r15, %r8;
    mul.wide.u32 %rd20, %r23, 4;
    add.u64 %rd21, %rd7, %rd20;
    st.global.f32 [%rd21], %f5;
    max.f32 %f4, %f4, %f5;
    add.u32 %r15, %r15, 128;
    bra AT_SC_J;
AT_SC_DONE:
    shfl.sync.bfly.b32 %f6, %f4, 16, 31, 0xffffffff; max.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 8, 31, 0xffffffff; max.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 4, 31, 0xffffffff; max.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 2, 31, 0xffffffff; max.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4, 1, 31, 0xffffffff; max.f32 %f4, %f4, %f6;
    and.b32 %r24, %r4, 31;
    setp.eq.u32 %p4, %r24, 0;
    shr.u32 %r25, %r4, 5;
    shl.b32 %r25, %r25, 2;
    mov.u32 %r26, s_red;
    add.u32 %r25, %r26, %r25;
    @%p4 st.shared.f32 [%r25], %f4;
    bar.sync 0;
    setp.eq.u32 %p5, %r4, 0;
    @!%p5 bra AT_MAX_SYNC;
    ld.shared.f32 %f4, [%r26];
    ld.shared.f32 %f6, [%r26+4]; max.f32 %f4, %f4, %f6;
    ld.shared.f32 %f6, [%r26+8]; max.f32 %f4, %f4, %f6;
    ld.shared.f32 %f6, [%r26+12]; max.f32 %f4, %f4, %f6;
    max.f32 %f4, %f4, 0f00000000;  // the sink logit is zero
    st.shared.f32 [s_m], %f4;
AT_MAX_SYNC:
    bar.sync 0;
    ld.shared.f32 %f14, [s_m];

    // phase 2: partition function
    mov.f32 %f15, 0f00000000;
    add.u32 %r15, %r8, %r4;
AT_Z_J:
    setp.ge.u32 %p0, %r15, %r7;
    @%p0 bra AT_Z_DONE;
    sub.u32 %r23, %r15, %r8;
    mul.wide.u32 %rd20, %r23, 4;
    add.u64 %rd21, %rd7, %rd20;
    ld.global.f32 %f5, [%rd21];
    sub.f32 %f5, %f5, %f14;
    mul.f32 %f5, %f5, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f5, %f5;
    add.f32 %f15, %f15, %f5;
    add.u32 %r15, %r15, 128;
    bra AT_Z_J;
AT_Z_DONE:
    shfl.sync.bfly.b32 %f6, %f15, 16, 31, 0xffffffff; add.f32 %f15, %f15, %f6;
    shfl.sync.bfly.b32 %f6, %f15, 8, 31, 0xffffffff; add.f32 %f15, %f15, %f6;
    shfl.sync.bfly.b32 %f6, %f15, 4, 31, 0xffffffff; add.f32 %f15, %f15, %f6;
    shfl.sync.bfly.b32 %f6, %f15, 2, 31, 0xffffffff; add.f32 %f15, %f15, %f6;
    shfl.sync.bfly.b32 %f6, %f15, 1, 31, 0xffffffff; add.f32 %f15, %f15, %f6;
    @%p4 st.shared.f32 [%r25], %f15;
    bar.sync 0;
    @!%p5 bra AT_Z_SYNC;
    ld.shared.f32 %f15, [%r26];
    ld.shared.f32 %f6, [%r26+4]; add.f32 %f15, %f15, %f6;
    ld.shared.f32 %f6, [%r26+8]; add.f32 %f15, %f15, %f6;
    ld.shared.f32 %f6, [%r26+12]; add.f32 %f15, %f15, %f6;
    mul.f32 %f16, %f14, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f16, %f16;
    add.f32 %f15, %f15, %f16;
    rcp.rn.f32 %f15, %f15;
    st.shared.f32 [s_inv], %f15;
AT_Z_SYNC:
    bar.sync 0;

    // phase 3: thread i sums component i of the values
    mov.f32 %f17, 0f00000000;
    mov.u32 %r15, %r8;
AT_V_J:
    setp.ge.u32 %p0, %r15, %r7;
    @%p0 bra AT_V_DONE;
    sub.u32 %r23, %r15, %r8;
    mul.wide.u32 %rd20, %r23, 4;
    add.u64 %rd21, %rd7, %rd20;
    ld.global.f32 %f5, [%rd21];
    sub.f32 %f5, %f5, %f14;
    mul.f32 %f5, %f5, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f5, %f5;
    and.b32 %r16, %r15, %r0;
    shl.b32 %r16, %r16, 3;
    add.u32 %r16, %r16, %r5;
    shl.b32 %r16, %r16, 7;
    add.u32 %r16, %r16, %r4;
    mul.wide.u32 %rd22, %r16, 2;
    add.u64 %rd23, %rd3, %rd22;
    ld.global.b16 %h4, [%rd23];
    cvt.f32.f16 %f6, %h4;
    fma.rn.f32 %f17, %f5, %f6, %f17;
    add.u32 %r15, %r15, 1;
    bra AT_V_J;
AT_V_DONE:
    ld.shared.f32 %f15, [s_inv];
    mul.f32 %f17, %f17, %f15;
    add.u64 %rd10, %rd0, %rd9;
    st.global.f32 [%rd10], %f17;
    ret;
}
"#;
