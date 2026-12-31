//! Clean-room batched multi-token PTX kernels (`sm_80`..`sm_120`, zero `nvcc`):
//! - 12 batched `dp4a` GEMM kernels (`B_TILE = 8`, 1 row/warp, 8 rows/CTA, `grid.x = cdiv(batch, 8)`,
//!   `grid.y = cdiv(rows, 8)` so all token tiles of a row share L2 weight fetches simultaneously!).
//! - 13 batched prefill ops (quant, rmsnorm+quant, rmsnorm+add, fused sandwich post+pre+quant,
//!   silu_mul+quant, sigmoid_mul+quant, RoPE, KV store f16/q8_0/q4_0, causal attention f16/q8_0/q4_0).

pub const MAX_BATCH_Q8: usize = 64;

/// Warps per single-token decode CTA. A head scans the whole cache, so its latency (and the
/// slowdown as a reply grows) is set by how many positions are in flight at once.
pub const FLASH_DECODE_WARPS: u32 = 32;
/// Warps per prefill CTA, which already runs one CTA per head *and* token.
pub const FLASH_PREFILL_WARPS: u32 = 4;
/// Positions each warp loads before it consumes the first one (f16 cache only).
const FLASH_UNROLL: u32 = 4;

pub fn build_ptx_batch_all() -> String {
    let mut s = String::with_capacity(128 * 1024);
    s.push_str(&build_ptx_batch_ops());
    s.push_str(&build_ptx_gemm_batch());
    s.push_str(&build_ptx_flash_attn_hd128());
    s
}

/// Barrier-free register-only Flash-Decoding for `head_dim = 128`: warps split the KV positions,
/// with no barrier inside the position loops and a single one before the per-warp results merge.
fn build_ptx_flash_attn_hd128() -> String {
    let mut s = String::with_capacity(28 * 1024);
    for (name, kv_mode, kind) in [
        ("flash_attn_decode_f16_hd128", 0u32, 0u32),
        ("flash_attn_decode_dpos_f16_hd128", 0, 1),
        ("flash_attn_prefill_batch_f16_hd128", 0, 2),
        ("flash_attn_decode_q8_0_hd128", 1, 0),
        ("flash_attn_decode_dpos_q8_0_hd128", 1, 1),
        ("flash_attn_prefill_batch_q8_0_hd128", 1, 2),
        ("flash_attn_decode_q4_0_hd128", 2, 0),
        ("flash_attn_decode_dpos_q4_0_hd128", 2, 1),
        ("flash_attn_prefill_batch_q4_0_hd128", 2, 2),
    ] {
        s.push_str(&ptx_flash_attn_hd128(name, kv_mode, kind));
    }
    s
}

/// kv_mode: 0 = f16, 1 = q8_0, 2 = q4_0
/// kind:    0 = decode(seq_len), 1 = decode_dpos(pos_ptr), 2 = prefill_batch(start_pos, batch)
fn ptx_flash_attn_hd128(name: &str, kv_mode: u32, kind: u32) -> String {
    let params = if kind == 2 {
        r#"    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u32 p_nhead,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u32 p_start_pos,
    .param .u32 p_batch,
    .param .f32 p_scale,
    .param .u32 p_window"#
    } else if kind == 1 {
        r#"    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u32 p_nhead,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u64 p_pos_ptr,
    .param .f32 p_scale,
    .param .u32 p_window"#
    } else {
        r#"    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u32 p_nhead,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u32 p_seq_len,
    .param .f32 p_scale,
    .param .u32 p_window"#
    };
    let seq_and_row = match kind {
        2 => r#"    ld.param.u32 %r3, [p_start_pos];
    ld.param.u32 %r14, [p_batch];
    mov.u32 %r15, %ctaid.y;
    setp.ge.u32 %p0, %r15, %r14;
    @%p0 bra DONE;
    add.u32 %r3, %r3, %r15;
    add.u32 %r3, %r3, 1;
    mad.lo.u32 %r11, %r15, %r0, %r5;"#,
        1 => r#"    ld.param.u64 %rd11, [p_pos_ptr];
    ld.global.nc.u32 %r3, [%rd11];
    add.u32 %r3, %r3, 1;
    mov.u32 %r11, %r5;"#,
        _ => r#"    ld.param.u32 %r3, [p_seq_len];
    mov.u32 %r11, %r5;"#,
    };
    let (tok_stride_calc, kv_lane_off, load_k4, load_v4) = match kv_mode {
        0 => (
            "    shl.b32 %r10, %r1, 8;\n    shl.b32 %r9, %r9, 8;", // nkv * 256 bytes, kv_head * 256 bytes
            "    shl.b32 %r16, %r7, 3;\n    cvt.u64.u32 %rd4, %r16;",
            r#"        ld.global.nc.v2.u32 {%r16, %r17}, [%rd7];
        mov.b32 {%h0, %h1}, %r16;
        mov.b32 {%h2, %h3}, %r17;
        cvt.f32.f16 %fk0, %h0;
        cvt.f32.f16 %fk1, %h1;
        cvt.f32.f16 %fk2, %h2;
        cvt.f32.f16 %fk3, %h3;"#,
            r#"        ld.global.nc.v2.u32 {%r16, %r17}, [%rd8];
        mov.b32 {%h0, %h1}, %r16;
        mov.b32 {%h2, %h3}, %r17;
        cvt.f32.f16 %fv0, %h0;
        cvt.f32.f16 %fv1, %h1;
        cvt.f32.f16 %fv2, %h2;
        cvt.f32.f16 %fv3, %h3;"#,
        ),
        1 => (
            "    mul.lo.u32 %r10, %r1, 136;\n    mul.lo.u32 %r9, %r9, 136;", // 4 * 34B = 136B/head
            "    shr.u32 %r16, %r7, 3; mul.lo.u32 %r16, %r16, 34; cvt.u64.u32 %rd4, %r16;\n    and.b32 %r17, %r7, 7; shl.b32 %r17, %r17, 2; add.u32 %r17, %r17, 2; cvt.u64.u32 %rd5, %r17;",
            r#"        ld.global.nc.b16 %h0, [%rd7]; cvt.f32.f16 %fd, %h0;
        add.u64 %rd10, %rd7, %rd5;
        ld.global.nc.s8 %s0, [%rd10];   cvt.rn.f32.s32 %fk0, %s0; mul.f32 %fk0, %fk0, %fd;
        ld.global.nc.s8 %s1, [%rd10+1]; cvt.rn.f32.s32 %fk1, %s1; mul.f32 %fk1, %fk1, %fd;
        ld.global.nc.s8 %s2, [%rd10+2]; cvt.rn.f32.s32 %fk2, %s2; mul.f32 %fk2, %fk2, %fd;
        ld.global.nc.s8 %s3, [%rd10+3]; cvt.rn.f32.s32 %fk3, %s3; mul.f32 %fk3, %fk3, %fd;"#,
            r#"        ld.global.nc.b16 %h0, [%rd8]; cvt.f32.f16 %fd, %h0;
        add.u64 %rd10, %rd8, %rd5;
        ld.global.nc.s8 %s0, [%rd10];   cvt.rn.f32.s32 %fv0, %s0; mul.f32 %fv0, %fv0, %fd;
        ld.global.nc.s8 %s1, [%rd10+1]; cvt.rn.f32.s32 %fv1, %s1; mul.f32 %fv1, %fv1, %fd;
        ld.global.nc.s8 %s2, [%rd10+2]; cvt.rn.f32.s32 %fv2, %s2; mul.f32 %fv2, %fv2, %fd;
        ld.global.nc.s8 %s3, [%rd10+3]; cvt.rn.f32.s32 %fv3, %s3; mul.f32 %fv3, %fv3, %fd;"#,
        ),
        _ => (
            "    mul.lo.u32 %r10, %r1, 72;\n    mul.lo.u32 %r9, %r9, 72;", // 4 * 18B = 72B/head
            "    shr.u32 %r16, %r7, 3; mul.lo.u32 %r16, %r16, 18; cvt.u64.u32 %rd4, %r16;\n    and.b32 %r17, %r7, 3; shl.b32 %r17, %r17, 2; add.u32 %r17, %r17, 2; cvt.u64.u32 %rd5, %r17;\n    and.b32 %r18, %r7, 4;",
            r#"        ld.global.nc.b16 %h0, [%rd7]; cvt.f32.f16 %fd, %h0;
        add.u64 %rd10, %rd7, %rd5;
        ld.global.nc.u8 %r16, [%rd10];   shr.u32 %r16, %r16, %r18; and.b32 %r16, %r16, 15; cvt.rn.f32.u32 %fk0, %r16; sub.f32 %fk0, %fk0, 0f41000000; mul.f32 %fk0, %fk0, %fd;
        ld.global.nc.u8 %r16, [%rd10+1]; shr.u32 %r16, %r16, %r18; and.b32 %r16, %r16, 15; cvt.rn.f32.u32 %fk1, %r16; sub.f32 %fk1, %fk1, 0f41000000; mul.f32 %fk1, %fk1, %fd;
        ld.global.nc.u8 %r16, [%rd10+2]; shr.u32 %r16, %r16, %r18; and.b32 %r16, %r16, 15; cvt.rn.f32.u32 %fk2, %r16; sub.f32 %fk2, %fk2, 0f41000000; mul.f32 %fk2, %fk2, %fd;
        ld.global.nc.u8 %r16, [%rd10+3]; shr.u32 %r16, %r16, %r18; and.b32 %r16, %r16, 15; cvt.rn.f32.u32 %fk3, %r16; sub.f32 %fk3, %fk3, 0f41000000; mul.f32 %fk3, %fk3, %fd;"#,
            r#"        ld.global.nc.b16 %h0, [%rd8]; cvt.f32.f16 %fd, %h0;
        add.u64 %rd10, %rd8, %rd5;
        ld.global.nc.u8 %r16, [%rd10];   shr.u32 %r16, %r16, %r18; and.b32 %r16, %r16, 15; cvt.rn.f32.u32 %fv0, %r16; sub.f32 %fv0, %fv0, 0f41000000; mul.f32 %fv0, %fv0, %fd;
        ld.global.nc.u8 %r16, [%rd10+1]; shr.u32 %r16, %r16, %r18; and.b32 %r16, %r16, 15; cvt.rn.f32.u32 %fv1, %r16; sub.f32 %fv1, %fv1, 0f41000000; mul.f32 %fv1, %fv1, %fd;
        ld.global.nc.u8 %r16, [%rd10+2]; shr.u32 %r16, %r16, %r18; and.b32 %r16, %r16, 15; cvt.rn.f32.u32 %fv2, %r16; sub.f32 %fv2, %fv2, 0f41000000; mul.f32 %fv2, %fv2, %fd;
        ld.global.nc.u8 %r16, [%rd10+3]; shr.u32 %r16, %r16, %r18; and.b32 %r16, %r16, 15; cvt.rn.f32.u32 %fv3, %r16; sub.f32 %fv3, %fv3, 0f41000000; mul.f32 %fv3, %fv3, %fd;"#,
        ),
    };
    let warps = if kind == 2 { FLASH_PREFILL_WARPS } else { FLASH_DECODE_WARPS };
    let unrolled = if kv_mode == 0 { flash_unrolled_f16(warps) } else { String::new() };
    let merge = flash_merge(warps);
    let acc_len = warps * 128;
    format!(
        r#"
.visible .entry {name}(
{params}
) {{
    // 1 CTA = {warps} warps per (q_head, b). 4 elems/lane in registers, 0 barriers in loop, 1 barrier total.
    .shared .align 16 .f32 s_acc[{acc_len}];
    .shared .align 4 .f32 s_m[{warps}];
    .shared .align 4 .f32 s_l[{warps}];
    .reg .pred %p<5>;
    .reg .u32 %r<20>;
    .reg .s32 %s<4>;
    .reg .u64 %rd<13>;
    .reg .f32 %f<8>, %fq<4>, %fa<4>, %fk<4>, %fv<4>, %fm, %fl, %fd, %fsc, %fs, %fr, %fmn, %falpha, %fw;
    .reg .b16 %h<4>;
    .reg .u32 %uk<8>, %uv<8>;
    .reg .u64 %uka<4>, %uva<4>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_kcache];
    ld.param.u64 %rd3, [p_vcache];
    ld.param.u32 %r0, [p_nhead];
    ld.param.u32 %r1, [p_nkv];
    ld.param.f32 %fsc, [p_scale];
    ld.param.u32 %r4, [p_window];
    mul.f32 %fsc, %fsc, 0f3FB8AA3B; // scale * log2(e)

    mov.u32 %r5, %ctaid.x;        // q_head
    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;         // lane 0..31
    shr.u32 %r8, %r6, 5;          // warp
{seq_and_row}

    div.u32 %r9, %r0, %r1;
    div.u32 %r9, %r5, %r9;        // kv_head
{tok_stride_calc}

    // Load 4 contiguous Q elements into registers (128-bit load!)
    shl.b32 %r12, %r11, 9;        // global_q_row * 128 * 4 bytes
    shl.b32 %r13, %r7, 4;         // lane * 16 bytes
    add.u32 %r12, %r12, %r13;
    cvt.u64.u32 %rd6, %r12;
    add.u64 %rd9, %rd1, %rd6;
    ld.global.nc.v4.f32 {{%fq0, %fq1, %fq2, %fq3}}, [%rd9];

    mov.f32 %fm, 0fFF800000;
    mov.f32 %fl, 0f00000000;
    mov.f32 %fa0, 0f00000000;
    mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000;
    mov.f32 %fa3, 0f00000000;

    mov.u32 %r12, 0;
    setp.gt.u32 %p0, %r4, 0;
    @!%p0 bra POS_READY;
    setp.gt.u32 %p1, %r3, %r4;
    @!%p1 bra POS_READY;
    sub.u32 %r12, %r3, %r4;
POS_READY:
    add.u32 %r12, %r12, %r8;      // t = t_start + warp_id
{kv_lane_off}
    mad.lo.u32 %r13, %r12, %r10, %r9;
    cvt.u64.u32 %rd6, %r13;
    add.u64 %rd7, %rd2, %rd6; add.u64 %rd7, %rd7, %rd4;
    add.u64 %rd8, %rd3, %rd6; add.u64 %rd8, %rd8, %rd4;
    mul.lo.u32 %r19, %r10, {warps};   // warps * tok_stride_bytes
    cvt.u64.u32 %rd12, %r19;
{unrolled}
POS_LOOP:
    setp.ge.u32 %p0, %r12, %r3;
    @%p0 bra FINISH;
{load_k4}
    mul.f32 %fs, %fq0, %fk0;
    fma.rn.f32 %fs, %fq1, %fk1, %fs;
    fma.rn.f32 %fs, %fq2, %fk2, %fs;
    fma.rn.f32 %fs, %fq3, %fk3, %fs;
    shfl.sync.bfly.b32 %fr, %fs, 16, 31, 0xffffffff; add.f32 %fs, %fs, %fr;
    shfl.sync.bfly.b32 %fr, %fs, 8,  31, 0xffffffff; add.f32 %fs, %fs, %fr;
    shfl.sync.bfly.b32 %fr, %fs, 4,  31, 0xffffffff; add.f32 %fs, %fs, %fr;
    shfl.sync.bfly.b32 %fr, %fs, 2,  31, 0xffffffff; add.f32 %fs, %fs, %fr;
    shfl.sync.bfly.b32 %fr, %fs, 1,  31, 0xffffffff; add.f32 %fs, %fs, %fr;
    mul.f32 %fs, %fs, %fsc;
    max.f32 %fmn, %fm, %fs;
    sub.f32 %falpha, %fm, %fmn; ex2.approx.ftz.f32 %falpha, %falpha;
    sub.f32 %fw, %fs, %fmn;     ex2.approx.ftz.f32 %fw, %fw;
    fma.rn.f32 %fl, %fl, %falpha, %fw;
    mov.f32 %fm, %fmn;
{load_v4}
    mul.f32 %fa0, %fa0, %falpha; fma.rn.f32 %fa0, %fw, %fv0, %fa0;
    mul.f32 %fa1, %fa1, %falpha; fma.rn.f32 %fa1, %fw, %fv1, %fa1;
    mul.f32 %fa2, %fa2, %falpha; fma.rn.f32 %fa2, %fw, %fv2, %fa2;
    mul.f32 %fa3, %fa3, %falpha; fma.rn.f32 %fa3, %fw, %fv3, %fa3;
    add.u64 %rd7, %rd7, %rd12;
    add.u64 %rd8, %rd8, %rd12;
    add.u32 %r12, %r12, {warps};
    bra POS_LOOP;

FINISH:
    mov.u32 %r13, s_acc;
    shl.b32 %r14, %r6, 4;         // tid * 16 bytes
    add.u32 %r13, %r13, %r14;
    st.shared.v4.f32 [%r13], {{%fa0, %fa1, %fa2, %fa3}};
    setp.eq.u32 %p0, %r7, 0;
    @!%p0 bra MERGE_SYNC;
    mov.u32 %r14, s_m; shl.b32 %r15, %r8, 2; add.u32 %r14, %r14, %r15; st.shared.f32 [%r14], %fm;
    mov.u32 %r14, s_l; add.u32 %r14, %r14, %r15; st.shared.f32 [%r14], %fl;
MERGE_SYNC:
    bar.sync 0;
    setp.eq.u32 %p0, %r8, 0;
    @!%p0 bra DONE;
{merge}
    mul.f32 %fa0, %fa0, %fl; mul.f32 %fa1, %fa1, %fl; mul.f32 %fa2, %fa2, %fl; mul.f32 %fa3, %fa3, %fl;
    shl.b32 %r12, %r11, 9; add.u32 %r12, %r12, %r14;
    cvt.u64.u32 %rd6, %r12; add.u64 %rd9, %rd0, %rd6;
    st.global.v4.f32 [%rd9], {{%fa0, %fa1, %fa2, %fa3}};
DONE:
    ret;
}}
"#
    )
}

/// `FLASH_UNROLL` positions per iteration with every load issued up front, so their latencies
/// overlap. Positions left over fall through to the single-step loop.
fn flash_unrolled_f16(warps: u32) -> String {
    let mut s = String::from("POS_UNROLLED:\n");
    s += &format!(
        "    add.u32 %r19, %r12, {};\n    setp.ge.u32 %p0, %r19, %r3;\n    @%p0 bra POS_LOOP;\n",
        (FLASH_UNROLL - 1) * warps
    );
    s += "    mov.u64 %uka0, %rd7;\n    mov.u64 %uva0, %rd8;\n";
    for u in 1..FLASH_UNROLL {
        let p = u - 1;
        s += &format!("    add.u64 %uka{u}, %uka{p}, %rd12;\n    add.u64 %uva{u}, %uva{p}, %rd12;\n");
    }
    for u in 0..FLASH_UNROLL {
        let (a, b) = (2 * u, 2 * u + 1);
        s += &format!("    ld.global.nc.v2.u32 {{%uk{a}, %uk{b}}}, [%uka{u}];\n");
        s += &format!("    ld.global.nc.v2.u32 {{%uv{a}, %uv{b}}}, [%uva{u}];\n");
    }
    for u in 0..FLASH_UNROLL {
        let (a, b) = (2 * u, 2 * u + 1);
        s += &format!("    mov.b32 {{%h0, %h1}}, %uk{a};\n    mov.b32 {{%h2, %h3}}, %uk{b};\n");
        for i in 0..4 {
            s += &format!("    cvt.f32.f16 %fk{i}, %h{i};\n");
        }
        s += "    mul.f32 %fs, %fq0, %fk0;\n";
        for i in 1..4 {
            s += &format!("    fma.rn.f32 %fs, %fq{i}, %fk{i}, %fs;\n");
        }
        for d in [16, 8, 4, 2, 1] {
            s += &format!("    shfl.sync.bfly.b32 %fr, %fs, {d}, 31, 0xffffffff;\n    add.f32 %fs, %fs, %fr;\n");
        }
        s += "    mul.f32 %fs, %fs, %fsc;\n    max.f32 %fmn, %fm, %fs;\n";
        s += "    sub.f32 %falpha, %fm, %fmn;\n    ex2.approx.ftz.f32 %falpha, %falpha;\n";
        s += "    sub.f32 %fw, %fs, %fmn;\n    ex2.approx.ftz.f32 %fw, %fw;\n";
        s += "    fma.rn.f32 %fl, %fl, %falpha, %fw;\n    mov.f32 %fm, %fmn;\n";
        s += &format!("    mov.b32 {{%h0, %h1}}, %uv{a};\n    mov.b32 {{%h2, %h3}}, %uv{b};\n");
        for i in 0..4 {
            s += &format!("    cvt.f32.f16 %fv{i}, %h{i};\n");
            s += &format!("    mul.f32 %fa{i}, %fa{i}, %falpha;\n    fma.rn.f32 %fa{i}, %fw, %fv{i}, %fa{i};\n");
        }
    }
    s += &format!("    add.u64 %rd7, %uka{}, %rd12;\n", FLASH_UNROLL - 1);
    s += &format!("    add.u64 %rd8, %uva{}, %rd12;\n", FLASH_UNROLL - 1);
    s += &format!("    add.u32 %r12, %r12, {};\n    bra POS_UNROLLED;\n", FLASH_UNROLL * warps);
    s
}

/// Warp 0 combines the per-warp partial softmaxes. Warps that saw no position are skipped.
fn flash_merge(warps: u32) -> String {
    let mut s = String::from("    mov.f32 %fmn, 0fFF800000;\n");
    for w in 0..warps {
        s += &format!("    ld.shared.f32 %fs, [s_m+{}];\n    max.f32 %fmn, %fmn, %fs;\n", 4 * w);
    }
    s += "    mov.f32 %fl, 0f00000000;\n    mov.u32 %r13, s_acc;\n    shl.b32 %r14, %r7, 4;\n    add.u32 %r13, %r13, %r14;\n";
    for i in 0..4 {
        s += &format!("    mov.f32 %fa{i}, 0f00000000;\n");
    }
    for w in 0..warps {
        s += &format!("    ld.shared.f32 %fr, [s_l+{}];\n    setp.gt.f32 %p1, %fr, 0f00000000;\n    @!%p1 bra MERGE_{w};\n", 4 * w);
        s += &format!("    ld.shared.f32 %fs, [s_m+{}];\n    sub.f32 %fw, %fs, %fmn;\n    ex2.approx.ftz.f32 %fw, %fw;\n", 4 * w);
        s += "    fma.rn.f32 %fl, %fr, %fw, %fl;\n";
        s += &format!("    ld.shared.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%r13+{}];\n", 512 * w);
        for i in 0..4 {
            s += &format!("    fma.rn.f32 %fa{i}, %fv{i}, %fw, %fa{i};\n");
        }
        s += &format!("MERGE_{w}:\n");
    }
    s += "    rcp.approx.ftz.f32 %fl, %fl;";
    s
}

fn swar_sign(v: &str, nib: &str, tmp: &str, mask: &str) -> String {
    format!(
        "mul.lo.u32 {tmp}, {nib}, 0x00204081; and.b32 {tmp}, {tmp}, 0x01010101; mul.lo.u32 {mask}, {tmp}, 255; xor.b32 {v}, {v}, {mask}; add.u32 {v}, {v}, {tmp};"
    )
}

fn build_ptx_batch_ops() -> String {
    let mut s = String::with_capacity(28 * 1024);
    s.push_str(PTX_BATCH_OPS);
    s.push_str(&ptx_kv_store_batch_q("kv_store_batch_q8_0", false));
    s.push_str(&ptx_kv_store_batch_q("kv_store_batch_q4_0", true));
    s.push_str(&ptx_attn_prefill_batch("attn_prefill_batch_f16", 0));
    s.push_str(&ptx_attn_prefill_batch("attn_prefill_batch_q8_0", 1));
    s.push_str(&ptx_attn_prefill_batch("attn_prefill_batch_q4_0", 2));
    s
}

const PTX_BATCH_OPS: &str = r#"
.visible .entry quant_q8_32_batch_f32(
    .param .u64 p_x,
    .param .u64 p_scales,
    .param .u64 p_vals,
    .param .u32 p_cols,
    .param .u32 p_batch
) {
    // grid = (cdiv(nb, 8), batch, 1), block = (256, 1, 1)
    .reg .pred %p<5>;
    .reg .u32 %r<10>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_scales];
    ld.param.u64 %rd2, [p_vals];
    ld.param.u32 %r0, [p_cols];
    ld.param.u32 %r7, [p_batch];
    mov.u32 %r8, %ctaid.y;
    setp.ge.u32 %p3, %r8, %r7;
    @%p3 bra DONE;
    shr.u32 %r1, %r0, 5;          // nb = cols / 32
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    mul.lo.u32 %r9, %r8, %r0;
    mul.wide.u32 %rd7, %r9, 4; add.u64 %rd0, %rd0, %rd7;
    mul.lo.u32 %r9, %r8, %r1;
    mul.wide.u32 %rd7, %r9, 4; add.u64 %rd1, %rd1, %rd7;
    mul.lo.u32 %r9, %r8, %r0;
    cvt.u64.u32 %rd7, %r9;     add.u64 %rd2, %rd2, %rd7;
    shl.b32 %r6, %r5, 5; add.u32 %r6, %r6, %r3;
    mul.wide.u32 %rd3, %r6, 4; add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.f32 %f0, [%rd4];
    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8,  31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4,  31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2,  31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1,  31, 0xffffffff; max.f32 %f1, %f1, %f2;
    div.rn.f32 %f3, %f1, 0f42FE0000;
    setp.gt.f32 %p1, %f1, 0f00000000;
    div.rn.f32 %f4, 0f42FE0000, %f1;
    selp.f32 %f4, %f4, 0f00000000, %p1;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra STORE_Q;
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd5, %rd1, %rd5;
    st.global.f32 [%rd5], %f3;
STORE_Q:
    mul.f32 %f5, %f0, %f4;
    cvt.rni.s32.f32 %rs0, %f5;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;
    cvt.u64.u32 %rd6, %r6; add.u64 %rd6, %rd2, %rd6;
    st.global.s8 [%rd6], %rs0;
DONE:
    ret;
}

.visible .entry rmsnorm_quant_q8_32_batch_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_scales,
    .param .u64 p_vals,
    .param .u32 p_cols,
    .param .f32 p_eps,
    .param .u32 p_batch
) {
    // grid = (batch, 1, 1), block = (1024, 1, 1); cols % 32 == 0, caches <= 8192 in shared.
    .shared .align 4 .f32 s_sum[32];
    .shared .align 4 .f32 s_x[8192];
    .reg .pred %p<6>;
    .reg .u32 %r<15>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<13>;
    .reg .f32 %f<12>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_scales];
    ld.param.u64 %rd3, [p_vals];
    ld.param.u32 %r0, [p_cols];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r12, [p_batch];
    mov.u32 %r13, %ctaid.x;
    setp.ge.u32 %p5, %r13, %r12;
    @%p5 bra DONE;
    mul.lo.u32 %r14, %r13, %r0;
    mul.wide.u32 %rd11, %r14, 4; add.u64 %rd0, %rd0, %rd11;
    cvt.u64.u32 %rd11, %r14;     add.u64 %rd3, %rd3, %rd11;
    shr.u32 %r9, %r0, 5;
    mul.lo.u32 %r14, %r13, %r9;
    mul.wide.u32 %rd11, %r14, 4; add.u64 %rd2, %rd2, %rd11;
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r6, %r2;
    mov.u32 %r11, s_x;
SUM_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra SUM_RED;
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd0, %rd6;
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
    shfl.sync.bfly.b32 %f3, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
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
    shfl.sync.bfly.b32 %f3, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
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
    mov.u32 %r5, %r4;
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
    shfl.sync.bfly.b32 %f9, %f8, 8,  31, 0xffffffff; max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 4,  31, 0xffffffff; max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 2,  31, 0xffffffff; max.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8, 1,  31, 0xffffffff; max.f32 %f8, %f8, %f9;
    mul.f32 %f10, %f8, 0f3C010204;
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

.visible .entry rmsnorm_add_batch_f32(
    .param .u64 p_dst,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_cols,
    .param .f32 p_eps,
    .param .u32 p_batch
) {
    // grid = (batch, 1, 1), block = (1024, 1, 1)
    .shared .align 4 .f32 s_sum[32];
    .shared .align 4 .f32 s_x[8192];
    .reg .pred %p<5>;
    .reg .u32 %r<13>;
    .reg .u64 %rd<11>;
    .reg .f32 %f<9>;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u32 %r0, [p_cols];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r10, [p_batch];
    mov.u32 %r11, %ctaid.x;
    setp.ge.u32 %p4, %r11, %r10;
    @%p4 bra DONE;
    mul.lo.u32 %r12, %r11, %r0;
    mul.wide.u32 %rd10, %r12, 4;
    add.u64 %rd0, %rd0, %rd10;
    add.u64 %rd1, %rd1, %rd10;
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r6, %r2;
    mov.u32 %r9, s_x;
SUM_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra SUM_RED;
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd1, %rd6; ld.global.nc.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    setp.lt.u32 %p3, %r6, 8192;
    @!%p3 bra SKIP_SX;
    shl.b32 %r7, %r6, 2; add.u32 %r7, %r9, %r7; st.shared.f32 [%r7], %f2;
SKIP_SX:
    add.u32 %r6, %r6, 1024;
    bra SUM_LOOP;
SUM_RED:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra B1;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8; st.shared.f32 [%r7], %f1;
B1:
    bar.sync 0;
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra B2;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r3, 2; add.u32 %r7, %r7, %r8; ld.shared.f32 %f1, [%r7];
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra B2;
    cvt.rn.f32.u32 %f4, %r0; div.rn.f32 %f5, %f1, %f4; add.f32 %f5, %f5, %f0; rsqrt.approx.f32 %f6, %f5;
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
    add.u64 %rd8, %rd2, %rd6; ld.global.nc.f32 %f7, [%rd8];
    add.u64 %rd9, %rd0, %rd6; ld.global.f32 %f8, [%rd9];
    mul.f32 %f2, %f2, %f6; fma.rn.f32 %f8, %f2, %f7, %f8;
    st.global.f32 [%rd9], %f8;
    add.u32 %r6, %r6, 1024;
    bra NORM_LOOP;
DONE:
    ret;
}

.visible .entry rmsnorm_add_norm_q8_32_batch_f32(
    .param .u64 p_x,
    .param .u64 p_proj,
    .param .u64 p_post_w,
    .param .u64 p_pre_w,
    .param .u64 p_scales,
    .param .u64 p_vals,
    .param .u32 p_cols,
    .param .f32 p_eps_post,
    .param .f32 p_eps_pre,
    .param .u32 p_batch
) {
    // grid = (batch, 1, 1), block = (1024, 1, 1); requires cols <= 8192 and cols % 32 == 0.
    .shared .align 4 .f32 s_sum[32];
    .shared .align 4 .f32 s_x[8192];
    .reg .pred %p<5>;
    .reg .u32 %r<15>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<15>;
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
    ld.param.u32 %r12, [p_batch];
    mov.u32 %r13, %ctaid.x;
    setp.ge.u32 %p4, %r13, %r12;
    @%p4 bra DONE;
    mul.lo.u32 %r14, %r13, %r0;
    mul.wide.u32 %rd12, %r14, 4;
    add.u64 %rd0, %rd0, %rd12;
    add.u64 %rd1, %rd1, %rd12;
    cvt.u64.u32 %rd12, %r14; add.u64 %rd5, %rd5, %rd12;
    shr.u32 %r9, %r0, 5;
    mul.lo.u32 %r14, %r13, %r9;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd4, %rd4, %rd12;
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r11, s_x;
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
    shfl.sync.bfly.b32 %f4, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra P1_B1;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8; st.shared.f32 [%r7], %f2;
P1_B1:
    bar.sync 0;
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra P1_B2;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r3, 2; add.u32 %r7, %r7, %r8; ld.shared.f32 %f2, [%r7];
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra P1_B2;
    cvt.rn.f32.u32 %f5, %r0; div.rn.f32 %f5, %f2, %f5; add.f32 %f5, %f5, %f0; rsqrt.approx.f32 %f6, %f5;
    mov.u32 %r7, s_sum; st.shared.f32 [%r7], %f6;
P1_B2:
    bar.sync 0;
    mov.u32 %r7, s_sum; ld.shared.f32 %f6, [%r7];
    bar.sync 0;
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
    shfl.sync.bfly.b32 %f4, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra P2_B1;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8; st.shared.f32 [%r7], %f2;
P2_B1:
    bar.sync 0;
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra P2_B2;
    mov.u32 %r7, s_sum; shl.b32 %r8, %r3, 2; add.u32 %r7, %r7, %r8; ld.shared.f32 %f2, [%r7];
    shfl.sync.bfly.b32 %f4, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f4;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra P2_B2;
    cvt.rn.f32.u32 %f5, %r0; div.rn.f32 %f5, %f2, %f5; add.f32 %f5, %f5, %f1; rsqrt.approx.f32 %f9, %f5;
    mov.u32 %r7, s_sum; st.shared.f32 [%r7], %f9;
P2_B2:
    bar.sync 0;
    mov.u32 %r7, s_sum; ld.shared.f32 %f9, [%r7];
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
    shfl.sync.bfly.b32 %f12, %f11, 8,  31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11, 4,  31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11, 2,  31, 0xffffffff; max.f32 %f11, %f11, %f12;
    shfl.sync.bfly.b32 %f12, %f11, 1,  31, 0xffffffff; max.f32 %f11, %f11, %f12;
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

.visible .entry silu_mul_quant_q8_32_batch_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_scales,
    .param .u64 p_vals,
    .param .u32 p_cols,
    .param .u32 p_batch
) {
    // grid = (cdiv(nb, 8), batch, 1), block = (256, 1, 1)
    .reg .pred %p<5>;
    .reg .u32 %r<10>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_scales];
    ld.param.u64 %rd3, [p_vals];
    ld.param.u32 %r0, [p_cols];
    ld.param.u32 %r7, [p_batch];
    mov.u32 %r8, %ctaid.y;
    setp.ge.u32 %p3, %r8, %r7;
    @%p3 bra DONE;
    shr.u32 %r1, %r0, 5;
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    mul.lo.u32 %r9, %r8, %r0;
    mul.wide.u32 %rd9, %r9, 4; add.u64 %rd0, %rd0, %rd9; add.u64 %rd1, %rd1, %rd9;
    cvt.u64.u32 %rd9, %r9;     add.u64 %rd3, %rd3, %rd9;
    mul.lo.u32 %r9, %r8, %r1;
    mul.wide.u32 %rd9, %r9, 4; add.u64 %rd2, %rd2, %rd9;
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
    shfl.sync.bfly.b32 %f4, %f3, 8,  31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 4,  31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 2,  31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 1,  31, 0xffffffff; max.f32 %f3, %f3, %f4;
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

.visible .entry sigmoid_mul_quant_q8_32_batch_f32(
    .param .u64 p_x,
    .param .u64 p_gate,
    .param .u64 p_scales,
    .param .u64 p_vals,
    .param .u32 p_cols,
    .param .u32 p_batch
) {
    // grid = (cdiv(nb, 8), batch, 1), block = (256, 1, 1)
    .reg .pred %p<5>;
    .reg .u32 %r<10>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_scales];
    ld.param.u64 %rd3, [p_vals];
    ld.param.u32 %r0, [p_cols];
    ld.param.u32 %r7, [p_batch];
    mov.u32 %r8, %ctaid.y;
    setp.ge.u32 %p3, %r8, %r7;
    @%p3 bra DONE;
    shr.u32 %r1, %r0, 5;
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    mul.lo.u32 %r9, %r8, %r0;
    mul.wide.u32 %rd9, %r9, 4; add.u64 %rd0, %rd0, %rd9; add.u64 %rd1, %rd1, %rd9;
    cvt.u64.u32 %rd9, %r9;     add.u64 %rd3, %rd3, %rd9;
    mul.lo.u32 %r9, %r8, %r1;
    mul.wide.u32 %rd9, %r9, 4; add.u64 %rd2, %rd2, %rd9;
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
    shfl.sync.bfly.b32 %f4, %f3, 8,  31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 4,  31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 2,  31, 0xffffffff; max.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 1,  31, 0xffffffff; max.f32 %f3, %f3, %f4;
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

.visible .entry rope_batch_f32(
    .param .u64 p_x,
    .param .u32 p_hdim,
    .param .u32 p_nheads,
    .param .u32 p_start_pos,
    .param .u32 p_nrot,
    .param .f32 p_freq_base,
    .param .u32 p_neox,
    .param .u32 p_batch
) {
    // grid = (nheads, batch, 1), block = (64, 1, 1)
    .reg .pred %p<5>;
    .reg .u32 %r<15>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r0, [p_hdim];
    ld.param.u32 %r1, [p_nheads];
    ld.param.u32 %r2, [p_start_pos];
    ld.param.u32 %r3, [p_nrot];
    ld.param.f32 %f0, [p_freq_base];
    ld.param.u32 %r4, [p_neox];
    ld.param.u32 %r12, [p_batch];
    mov.u32 %r13, %ctaid.y;
    setp.ge.u32 %p3, %r13, %r12;
    @%p3 bra DONE;
    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    add.u32 %r2, %r2, %r13;       // pos = start_pos + b
    mad.lo.u32 %r14, %r13, %r1, %r5; // global head idx = b * nheads + h
    mul.lo.u32 %r10, %r14, %r0;   // head base elem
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
    shl.b32 %r9, %r7, 1; add.u32 %r9, %r9, 1;
    add.u32 %r11, %r7, %r6;
    selp.u32 %r9, %r11, %r9, %p2;
    add.u32 %r11, %r10, %r8;
    mul.wide.u32 %rd1, %r11, 4; add.u64 %rd2, %rd0, %rd1;
    add.u32 %r11, %r10, %r9;
    mul.wide.u32 %rd3, %r11, 4; add.u64 %rd4, %rd0, %rd3;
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

.visible .entry kv_store_batch_f16(
    .param .u64 p_kcache,
    .param .u64 p_vcache,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_nkv,
    .param .u32 p_hdim,
    .param .u32 p_max_ctx,
    .param .u32 p_start_pos,
    .param .u32 p_batch
) {
    // grid = (cdiv(nkv*hdim, 128), batch, 1), block = (128, 1, 1)
    .reg .pred %p<2>;
    .reg .u32 %r<11>;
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
    ld.param.u32 %r3, [p_start_pos];
    ld.param.u32 %r8, [p_batch];
    mov.u32 %r9, %ctaid.y;
    setp.ge.u32 %p1, %r9, %r8;
    @%p1 bra DONE;
    mul.lo.u32 %r4, %r0, %r1;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r5, %r5, %r6, %r7;
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra DONE;
    mad.lo.u32 %r10, %r9, %r4, %r5;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f0, [%rd5];
    add.u64 %rd5, %rd3, %rd4; ld.global.f32 %f1, [%rd5];
    cvt.rn.f16.f32 %h0, %f0;
    cvt.rn.f16.f32 %h1, %f1;
    add.u32 %r3, %r3, %r9;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    mul.wide.u32 %rd6, %r6, 2;
    add.u64 %rd7, %rd0, %rd6; st.global.b16 [%rd7], %h0;
    add.u64 %rd8, %rd1, %rd6; st.global.b16 [%rd8], %h1;
DONE:
    ret;
}
"#;

fn ptx_kv_store_batch_q(name: &str, is_q4: bool) -> String {
    if is_q4 {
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
    .param .u32 p_start_pos,
    .param .u32 p_batch
) {{
    // grid = (nkv*(hdim/32), batch, 1), block = (32, 1, 1)
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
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
    ld.param.u32 %r3, [p_start_pos];
    ld.param.u32 %r14, [p_batch];
    mov.u32 %r15, %ctaid.y;
    setp.ge.u32 %p3, %r15, %r14;
    @%p3 bra DONE;
    shr.u32 %r4, %r1, 5;
    mul.lo.u32 %r4, %r0, %r4;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra DONE;
    mad.lo.u32 %r7, %r15, %r4, %r5;
    shl.b32 %r7, %r7, 5;
    add.u32 %r7, %r7, %r6;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f0, [%rd5];
    add.u64 %rd5, %rd3, %rd4; ld.global.f32 %f1, [%rd5];
    abs.f32 %f2, %f0; abs.f32 %f3, %f1;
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
    div.rn.f32 %f6, %f2, 0f40E00000; cvt.rn.f16.f32 %h0, %f6; cvt.f32.f16 %f6, %h0;
    setp.gt.f32 %p1, %f6, 0f00000000;
    selp.f32 %f8, 0f3F800000, 0f00000000, %p1;
    @%p1 div.rn.f32 %f8, 0f3F800000, %f6;
    div.rn.f32 %f7, %f3, 0f40E00000; cvt.rn.f16.f32 %h1, %f7; cvt.f32.f16 %f7, %h1;
    setp.gt.f32 %p2, %f7, 0f00000000;
    selp.f32 %f9, 0f3F800000, 0f00000000, %p2;
    @%p2 div.rn.f32 %f9, 0f3F800000, %f7;
    fma.rn.f32 %f0, %f0, %f8, 0f41000000; cvt.rni.s32.f32 %s0, %f0; max.s32 %s0, %s0, 0; min.s32 %s0, %s0, 15;
    fma.rn.f32 %f1, %f1, %f9, 0f41000000; cvt.rni.s32.f32 %s1, %f1; max.s32 %s1, %s1, 0; min.s32 %s1, %s1, 15;
    mov.b32 %r10, %s0; mov.b32 %r11, %s1;
    shfl.sync.down.b32 %r12, %r10, 16, 31, 0xffffffff;
    shfl.sync.down.b32 %r13, %r11, 16, 31, 0xffffffff;
    add.u32 %r3, %r3, %r15;
    mad.lo.u32 %r8, %r3, %r4, %r5;
    mul.wide.u32 %rd6, %r8, 18;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    setp.eq.u32 %p0, %r6, 0;
    @%p0 st.global.b16 [%rd7], %h0;
    @%p0 st.global.b16 [%rd8], %h1;
    setp.lt.u32 %p1, %r6, 16;
    @!%p1 bra DONE;
    shl.b32 %r12, %r12, 4; or.b32 %r10, %r10, %r12;
    shl.b32 %r13, %r13, 4; or.b32 %r11, %r11, %r13;
    add.u32 %r9, %r6, 2; cvt.u64.u32 %rd4, %r9;
    add.u64 %rd7, %rd7, %rd4; st.global.u8 [%rd7], %r10;
    add.u64 %rd8, %rd8, %rd4; st.global.u8 [%rd8], %r11;
DONE:
    ret;
}}
"#
        )
    } else {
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
    .param .u32 p_start_pos,
    .param .u32 p_batch
) {{
    // grid = (nkv*(hdim/32), batch, 1), block = (32, 1, 1)
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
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
    ld.param.u32 %r3, [p_start_pos];
    ld.param.u32 %r10, [p_batch];
    mov.u32 %r11, %ctaid.y;
    setp.ge.u32 %p3, %r11, %r10;
    @%p3 bra DONE;
    shr.u32 %r4, %r1, 5;
    mul.lo.u32 %r4, %r0, %r4;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra DONE;
    mad.lo.u32 %r7, %r11, %r4, %r5;
    shl.b32 %r7, %r7, 5;
    add.u32 %r7, %r7, %r6;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd2, %rd4; ld.global.f32 %f0, [%rd5];
    add.u64 %rd5, %rd3, %rd4; ld.global.f32 %f1, [%rd5];
    abs.f32 %f2, %f0; abs.f32 %f3, %f1;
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
    div.rn.f32 %f6, %f2, 0f42FE0000; cvt.rn.f16.f32 %h0, %f6; cvt.f32.f16 %f6, %h0;
    setp.gt.f32 %p1, %f6, 0f00000000;
    selp.f32 %f8, 0f3F800000, 0f00000000, %p1;
    @%p1 div.rn.f32 %f8, 0f3F800000, %f6;
    div.rn.f32 %f7, %f3, 0f42FE0000; cvt.rn.f16.f32 %h1, %f7; cvt.f32.f16 %f7, %h1;
    setp.gt.f32 %p2, %f7, 0f00000000;
    selp.f32 %f9, 0f3F800000, 0f00000000, %p2;
    @%p2 div.rn.f32 %f9, 0f3F800000, %f7;
    mul.f32 %f0, %f0, %f8; cvt.rni.s32.f32 %s0, %f0; max.s32 %s0, %s0, -127; min.s32 %s0, %s0, 127;
    mul.f32 %f1, %f1, %f9; cvt.rni.s32.f32 %s1, %f1; max.s32 %s1, %s1, -127; min.s32 %s1, %s1, 127;
    add.u32 %r3, %r3, %r11;
    mad.lo.u32 %r8, %r3, %r4, %r5;
    mul.wide.u32 %rd6, %r8, 34;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    setp.eq.u32 %p0, %r6, 0;
    @%p0 st.global.b16 [%rd7], %h0;
    @%p0 st.global.b16 [%rd8], %h1;
    add.u32 %r9, %r6, 2; cvt.u64.u32 %rd4, %r9;
    add.u64 %rd7, %rd7, %rd4; st.global.s8 [%rd7], %s0;
    add.u64 %rd8, %rd8, %rd4; st.global.s8 [%rd8], %s1;
DONE:
    ret;
}}
"#
        )
    }
}

/// mode: 0 = f16, 1 = q8_0, 2 = q4_0
fn ptx_attn_prefill_batch(name: &str, mode: u32) -> String {
    let (stride_setup, load_k, load_v) = match mode {
        0 => (
            r#"mul.lo.u32 %r10, %r1, %r2;
    shl.b32 %r10, %r10, 1;
    mul.lo.u32 %r9, %r9, %r2;
    shl.b32 %r9, %r9, 1;"#,
            r#"shl.b32 %r16, %r12, 1; cvt.u64.u32 %rd4, %r16; add.u64 %rd5, %rd7, %rd4; ld.global.b16 %h0, [%rd5]; cvt.f32.f16 %f3, %h0;"#,
            r#"shl.b32 %r16, %r12, 1; cvt.u64.u32 %rd4, %r16; add.u64 %rd5, %rd8, %rd4; ld.global.b16 %h1, [%rd5]; cvt.f32.f16 %f3, %h1;"#,
        ),
        1 => (
            r#"shr.u32 %r20, %r2, 5;
    mul.lo.u32 %r10, %r1, %r20; mul.lo.u32 %r10, %r10, 34;
    mul.lo.u32 %r9, %r9, %r20; mul.lo.u32 %r9, %r9, 34;"#,
            r#"shr.u32 %r16, %r12, 5; mul.lo.u32 %r16, %r16, 34; cvt.u64.u32 %rd4, %r16; add.u64 %rd5, %rd7, %rd4;
    ld.global.b16 %h0, [%rd5]; cvt.f32.f16 %f3, %h0;
    and.b32 %r17, %r12, 31; add.u32 %r17, %r17, 2; cvt.u64.u32 %rd4, %r17; add.u64 %rd5, %rd5, %rd4;
    ld.global.s8 %s0, [%rd5]; cvt.rn.f32.s32 %f11, %s0; mul.f32 %f3, %f11, %f3;"#,
            r#"shr.u32 %r16, %r12, 5; mul.lo.u32 %r16, %r16, 34; cvt.u64.u32 %rd4, %r16; add.u64 %rd5, %rd8, %rd4;
    ld.global.b16 %h1, [%rd5]; cvt.f32.f16 %f3, %h1;
    and.b32 %r17, %r12, 31; add.u32 %r17, %r17, 2; cvt.u64.u32 %rd4, %r17; add.u64 %rd5, %rd5, %rd4;
    ld.global.s8 %s0, [%rd5]; cvt.rn.f32.s32 %f11, %s0; mul.f32 %f3, %f11, %f3;"#,
        ),
        _ => (
            r#"shr.u32 %r20, %r2, 5;
    mul.lo.u32 %r10, %r1, %r20; mul.lo.u32 %r10, %r10, 18;
    mul.lo.u32 %r9, %r9, %r20; mul.lo.u32 %r9, %r9, 18;"#,
            r#"shr.u32 %r16, %r12, 5; mul.lo.u32 %r16, %r16, 18; cvt.u64.u32 %rd4, %r16; add.u64 %rd5, %rd7, %rd4;
    ld.global.b16 %h0, [%rd5]; cvt.f32.f16 %f3, %h0;
    and.b32 %r17, %r12, 31; and.b32 %r18, %r17, 15; add.u32 %r18, %r18, 2; cvt.u64.u32 %rd4, %r18; add.u64 %rd5, %rd5, %rd4;
    ld.global.u8 %r19, [%rd5]; shr.u32 %r17, %r17, 4; shl.b32 %r17, %r17, 2; shr.u32 %r19, %r19, %r17; and.b32 %r19, %r19, 15;
    cvt.rn.f32.u32 %f11, %r19; sub.f32 %f11, %f11, 0f41000000; mul.f32 %f3, %f11, %f3;"#,
            r#"shr.u32 %r16, %r12, 5; mul.lo.u32 %r16, %r16, 18; cvt.u64.u32 %rd4, %r16; add.u64 %rd5, %rd8, %rd4;
    ld.global.b16 %h1, [%rd5]; cvt.f32.f16 %f3, %h1;
    and.b32 %r17, %r12, 31; and.b32 %r18, %r17, 15; add.u32 %r18, %r18, 2; cvt.u64.u32 %rd4, %r18; add.u64 %rd5, %rd5, %rd4;
    ld.global.u8 %r19, [%rd5]; shr.u32 %r17, %r17, 4; shl.b32 %r17, %r17, 2; shr.u32 %r19, %r19, %r17; and.b32 %r19, %r19, 15;
    cvt.rn.f32.u32 %f11, %r19; sub.f32 %f11, %f11, 0f41000000; mul.f32 %f3, %f11, %f3;"#,
        ),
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
    .param .u32 p_start_pos,
    .param .u32 p_batch,
    .param .f32 p_scale,
    .param .u32 p_window
) {{
    // grid = (nhead, batch, 1), block = (128, 1, 1); causal seq_len = start_pos + b + 1.
    .shared .align 4 .f32 s_q[256];
    .shared .align 4 .f32 s_acc[256];
    .shared .align 4 .f32 s_red[4];
    .shared .align 4 .f32 s_m;
    .shared .align 4 .f32 s_l;
    .shared .align 4 .f32 s_alpha;
    .shared .align 4 .f32 s_w;
    .reg .pred %p<5>;
    .reg .u32 %r<24>;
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
    ld.param.u32 %r3, [p_start_pos];
    ld.param.u32 %r21, [p_batch];
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r4, [p_window];

    mov.u32 %r22, %ctaid.y;
    setp.ge.u32 %p0, %r22, %r21;
    @%p0 bra DONE;
    add.u32 %r3, %r3, %r22;
    add.u32 %r3, %r3, 1;          // causal seq_len = start_pos + b + 1

    mov.u32 %r5, %ctaid.x;        // q head
    mov.u32 %r6, %tid.x;
    and.b32 %r7, %r6, 31;
    shr.u32 %r8, %r6, 5;

    div.u32 %r9, %r0, %r1;
    div.u32 %r9, %r5, %r9;        // kv head
    {stride_setup}

    mad.lo.u32 %r23, %r22, %r0, %r5; // global q row = b * nhead + h
    mul.lo.u32 %r11, %r23, %r2;
    mov.u32 %r12, %r6;
INIT_LOOP:
    setp.ge.u32 %p0, %r12, %r2;
    @%p0 bra INIT_DONE;
    add.u32 %r13, %r11, %r12;
    mul.wide.u32 %rd4, %r13, 4; add.u64 %rd5, %rd1, %rd4;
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
    mov.u32 %r14, s_q; shl.b32 %r15, %r12, 2; add.u32 %r14, %r14, %r15;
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
    mov.u32 %r14, s_red; shl.b32 %r15, %r8, 2; add.u32 %r14, %r14, %r15;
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
    {load_v}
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
    rcp.approx.ftz.f32 %f12, %f7;
    mov.u32 %r12, %r6;
OUT_LOOP:
    setp.ge.u32 %p0, %r12, %r2;
    @%p0 bra DONE;
    mov.u32 %r14, s_acc; shl.b32 %r15, %r12, 2; add.u32 %r14, %r14, %r15;
    ld.shared.f32 %f4, [%r14];
    mul.f32 %f4, %f4, %f12;
    add.u32 %r13, %r11, %r12;
    mul.wide.u32 %rd4, %r13, 4; add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f4;
    add.u32 %r12, %r12, 128;
    bra OUT_LOOP;
DONE:
    ret;
}}
"#
    )
}

fn build_ptx_gemm_batch() -> String {
    let mut s = String::with_capacity(68 * 1024);
    s.push_str(&ptx_gemm_q4k_q5k("gemm_q4_k_dp4a", false));
    s.push_str(&ptx_gemm_q4k_q5k("gemm_q5_k_dp4a", true));
    s.push_str(&ptx_gemm_q6_k());
    s.push_str(&ptx_gemm_q2_k());
    s.push_str(&ptx_gemm_q8_0());
    s.push_str(&ptx_gemm_q4_0());
    s.push_str(&ptx_gemm_iq4_xs());
    s.push_str(&ptx_gemm_iq2_xxs());
    s.push_str(&ptx_gemm_iq2_xs());
    s.push_str(&ptx_gemm_iq2_s());
    s.push_str(&ptx_gemm_iq3_xxs());
    s.push_str(&ptx_gemm_iq3_s());
    s
}

/// Shared epilogue: warp-reduce `%f0..%f7` and store valid `b < tile_b` entries to `y[(b0+b)*rows + row]`.
fn gemm_reduce_store_b8(lane_reg: &str, row_reg: &str, rows_reg: &str, b0_reg: &str, tb_reg: &str, y_ptr: &str) -> String {
    let mut s = String::new();
    for b in 0..8 {
        for off in [16, 8, 4, 2, 1] {
            s.push_str(&format!(
                "    shfl.sync.bfly.b32 %f_r, %f{b}, {off}, 31, 0xffffffff; add.f32 %f{b}, %f{b}, %f_r;\n"
            ));
        }
    }
    s.push_str(&format!(
        "    setp.eq.u32 %p0, {lane_reg}, 0;\n    @!%p0 bra DONE;\n"
    ));
    s.push_str(&format!(
        "    mad.lo.u32 %r_o, {b0_reg}, {rows_reg}, {row_reg};\n    mul.wide.u32 %rd_o, %r_o, 4; add.u64 %rd_o, {y_ptr}, %rd_o;\n    mul.wide.u32 %rd_os, {rows_reg}, 4;\n"
    ));
    for b in 0..8 {
        if b > 0 {
            s.push_str(&format!("    setp.lt.u32 %p1, {b}, {tb_reg}; @!%p1 bra DONE;\n"));
            s.push_str("    add.u64 %rd_o, %rd_o, %rd_os;\n");
        }
        s.push_str(&format!("    st.global.f32 [%rd_o], %f{b};\n"));
    }
    s
}

fn gemm_header_regs_ok() -> &'static str {
    r#"    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_xv];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r_batch, [p_batch];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r_b0, %ctaid.x;
    shl.b32 %r_b0, %r_b0, 3;
    mov.u32 %r5, %ctaid.y;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    setp.ge.u32 %p0, %r_b0, %r_batch;
    @%p0 bra DONE;
    sub.u32 %r_tb, %r_batch, %r_b0;
    min.u32 %r_tb, %r_tb, 8;
    shr.u32 %r_nb, %r1, 5;
    mul.wide.u32 %rd_xss, %r_nb, 4;
    cvt.u64.u32 %rd_xvs, %r1;
    cvt.u64.u32 %rd_t, %r_b0;
    mad.lo.u64 %rd1, %rd_t, %rd_xss, %rd1;
    mad.lo.u64 %rd2, %rd_t, %rd_xvs, %rd2;"#
}

fn ptx_gemm_q4k_q5k(name: &str, is_q5: bool) -> String {
    let blk_b = if is_q5 { 176 } else { 144 };
    let qs_base = if is_q5 { 48 } else { 16 };
    let qh_decl = if is_q5 {
        "    add.u32 %r34, %r12, 16;\n    add.u32 %r32, %r10, 1;\n"
    } else {
        ""
    };
    let qh_load = if is_q5 {
        r#"    cvt.u64.u32 %rd13, %r34; add.u64 %rd8, %rd5, %rd13; ld.global.nc.u32 %r29, [%rd8];
    shr.u32 %r38, %r29, %r10; and.b32 %r38, %r38, 0x01010101; shl.b32 %r38, %r38, 4; or.b32 %r37, %r37, %r38;
    shr.u32 %r40, %r29, %r32; and.b32 %r40, %r40, 0x01010101; shl.b32 %r40, %r40, 4; or.b32 %r39, %r39, %r40;"#
    } else {
        ""
    };
    let mut b_unroll = String::new();
    for b in 0..8 {
        if b > 0 {
            b_unroll.push_str(&format!(
                "    setp.lt.u32 %p1, {b}, %r_tb; @!%p1 bra AFTER_B;\n    add.u64 %rd_xt, %rd_xt, %rd_xvs;\n    add.u64 %rd_st, %rd_st, %rd_xss;\n"
            ));
        }
        b_unroll.push_str(&format!(
            r#"    ld.global.nc.u32 %r17, [%rd_xt];
    ld.global.nc.u32 %r18, [%rd_xt+32];
    ld.global.nc.f32 %f_s0, [%rd_st];
    ld.global.nc.f32 %f_s1, [%rd_st+4];
    dp4a.s32.s32 %rs0, 0x01010101, %r17, 0;
    dp4a.s32.s32 %rs1, 0x01010101, %r18, 0;
    dp4a.s32.s32 %rs2, %r37, %r17, 0;
    dp4a.s32.s32 %rs3, %r39, %r18, 0;
    cvt.rn.f32.s32 %f_t0, %rs2; mul.f32 %f_t0, %f_t0, %f_d0;
    cvt.rn.f32.s32 %f_t1, %rs0; fma.rn.f32 %f_t0, %f_t1, %f_m0, %f_t0;
    fma.rn.f32 %f{b}, %f_t0, %f_s0, %f{b};
    cvt.rn.f32.s32 %f_t0, %rs3; mul.f32 %f_t0, %f_t0, %f_d1;
    cvt.rn.f32.s32 %f_t1, %rs1; fma.rn.f32 %f_t0, %f_t1, %f_m1, %f_t0;
    fma.rn.f32 %f{b}, %f_t0, %f_s1, %f{b};
"#
        ));
    }
    let header = gemm_header_regs_ok();
    let red = gemm_reduce_store_b8("%r3", "%r5", "%r0", "%r_b0", "%r_tb", "%rd3");
    format!(
        r#"
.visible .entry {name}(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    .reg .pred %p<5>;
    .reg .u32 %r<44>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<16>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_d0, %f_m0, %f_d1, %f_m1, %f_s0, %f_s1, %f_t0, %f_t1, %f_dw, %f_dm;
    .reg .b16 %h<2>;
{header}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, {blk_b};
    mul.wide.u32 %rd4, %r5, %r7;
    add.u64 %rd5, %rd0, %rd4;
    shr.u32 %r8, %r3, 3;
    and.b32 %r9, %r3, 7;
    shl.b32 %r10, %r8, 1;
    shl.b32 %r11, %r8, 5;
    shl.b32 %r12, %r9, 2;
    add.u32 %r33, %r11, %r12; add.u32 %r33, %r33, {qs_base};
{qh_decl}    shl.b32 %r14, %r8, 6; add.u32 %r14, %r14, %r12;
    mul.wide.u32 %rd6, %r10, 4; add.u64 %rd6, %rd1, %rd6;
    cvt.u64.u32 %rd7, %r14;     add.u64 %rd7, %rd2, %rd7;
    setp.lt.u32 %p2, %r10, 4;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.u32 %r15, 0;
BLK_LOOP:
    setp.ge.u32 %p3, %r15, %r6;
    @%p3 bra RED;
    ld.global.nc.b16 %h0, [%rd5];
    ld.global.nc.b16 %h1, [%rd5+2];
    cvt.u64.u32 %rd12, %r33; add.u64 %rd8, %rd5, %rd12; ld.global.nc.u32 %r28, [%rd8];
    cvt.f32.f16 %f_dw, %h0;
    cvt.f32.f16 %f_dm, %h1;
    @%p2 bra SC_LO;
    add.u32 %r16, %r10, 8; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd5, %rd8;
    ld.global.nc.u8 %r19, [%rd8]; ld.global.nc.u8 %r20, [%rd8+1];
    cvt.u64.u32 %rd8, %r10; add.u64 %rd8, %rd5, %rd8;
    ld.global.nc.u8 %r21, [%rd8]; ld.global.nc.u8 %r22, [%rd8+1];
    ld.global.nc.u8 %r23, [%rd8+4]; ld.global.nc.u8 %r24, [%rd8+5];
    and.b32 %r25, %r19, 15; shr.u32 %r26, %r21, 6; shl.b32 %r26, %r26, 4; or.b32 %r25, %r25, %r26;
    shr.u32 %r27, %r19, 4;  shr.u32 %r26, %r23, 6; shl.b32 %r26, %r26, 4; or.b32 %r27, %r27, %r26;
    and.b32 %r30, %r20, 15; shr.u32 %r26, %r22, 6; shl.b32 %r26, %r26, 4; or.b32 %r30, %r30, %r26;
    shr.u32 %r31, %r20, 4;  shr.u32 %r26, %r24, 6; shl.b32 %r26, %r26, 4; or.b32 %r31, %r31, %r26;
    bra SC_DONE;
SC_LO:
    add.u32 %r16, %r10, 4; cvt.u64.u32 %rd8, %r16; add.u64 %rd8, %rd5, %rd8;
    ld.global.nc.u8 %r25, [%rd8];   and.b32 %r25, %r25, 63;
    ld.global.nc.u8 %r30, [%rd8+1]; and.b32 %r30, %r30, 63;
    ld.global.nc.u8 %r27, [%rd8+4]; and.b32 %r27, %r27, 63;
    ld.global.nc.u8 %r31, [%rd8+5]; and.b32 %r31, %r31, 63;
SC_DONE:
    cvt.rn.f32.u32 %f_d0, %r25; mul.f32 %f_d0, %f_d0, %f_dw;
    cvt.rn.f32.u32 %f_m0, %r27; mul.f32 %f_m0, %f_m0, %f_dm; neg.f32 %f_m0, %f_m0;
    cvt.rn.f32.u32 %f_d1, %r30; mul.f32 %f_d1, %f_d1, %f_dw;
    cvt.rn.f32.u32 %f_m1, %r31; mul.f32 %f_m1, %f_m1, %f_dm; neg.f32 %f_m1, %f_m1;
    and.b32 %r37, %r28, 0x0F0F0F0F;
    shr.u32 %r39, %r28, 4; and.b32 %r39, %r39, 0x0F0F0F0F;
{qh_load}
    mov.u64 %rd_xt, %rd7;
    mov.u64 %rd_st, %rd6;
{b_unroll}
AFTER_B:
    add.u64 %rd5, %rd5, {blk_b};
    add.u64 %rd6, %rd6, 32;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r15, %r15, 1;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}

fn ptx_gemm_q6_k() -> String {
    let header = gemm_header_regs_ok();
    let red = gemm_reduce_store_b8("%r3", "%r5", "%r0", "%r_b0", "%r_tb", "%rd3");
    let mut b_unroll = String::new();
    for b in 0..8 {
        if b > 0 {
            b_unroll.push_str(&format!(
                "    setp.lt.u32 %p1, {b}, %r_tb; @!%p1 bra AFTER_B;\n    add.u64 %rd_xt, %rd_xt, %rd_xvs;\n    add.u64 %rd_st, %rd_st, %rd_xss;\n"
            ));
        }
        b_unroll.push_str(&format!(
            r#"    ld.global.nc.u32 %r16, [%rd_xt];
    ld.global.nc.u32 %r17, [%rd_xt+32];
    ld.global.nc.u32 %r18, [%rd_xt+64];
    ld.global.nc.u32 %r19, [%rd_xt+96];
    ld.global.nc.f32 %f_s0, [%rd_st];
    ld.global.nc.f32 %f_s1, [%rd_st+4];
    ld.global.nc.f32 %f_s2, [%rd_st+8];
    ld.global.nc.f32 %f_s3, [%rd_st+12];
    dp4a.s32.s32 %rs4, 0x01010101, %r16, 0; shl.b32 %rs4, %rs4, 5;
    dp4a.s32.s32 %rs5, 0x01010101, %r17, 0; shl.b32 %rs5, %rs5, 5;
    dp4a.s32.s32 %rs6, 0x01010101, %r18, 0; shl.b32 %rs6, %rs6, 5;
    dp4a.s32.s32 %rs7, 0x01010101, %r19, 0; shl.b32 %rs7, %rs7, 5;
    dp4a.s32.s32 %rs0, %r26, %r16, 0; sub.s32 %rs0, %rs0, %rs4; mul.lo.s32 %rs0, %rs0, %s0;
    dp4a.s32.s32 %rs1, %r28, %r17, 0; sub.s32 %rs1, %rs1, %rs5; mul.lo.s32 %rs1, %rs1, %s1;
    dp4a.s32.s32 %rs2, %r29, %r18, 0; sub.s32 %rs2, %rs2, %rs6; mul.lo.s32 %rs2, %rs2, %s2;
    dp4a.s32.s32 %rs3, %r30, %r19, 0; sub.s32 %rs3, %rs3, %rs7; mul.lo.s32 %rs3, %rs3, %s3;
    cvt.rn.f32.s32 %f_t0, %rs0; mul.f32 %f_t0, %f_t0, %f_s0;
    cvt.rn.f32.s32 %f_t1, %rs1; fma.rn.f32 %f_t0, %f_t1, %f_s1, %f_t0;
    cvt.rn.f32.s32 %f_t1, %rs2; fma.rn.f32 %f_t0, %f_t1, %f_s2, %f_t0;
    cvt.rn.f32.s32 %f_t1, %rs3; fma.rn.f32 %f_t0, %f_t1, %f_s3, %f_t0;
    fma.rn.f32 %f{b}, %f_t0, %f_dw, %f{b};
"#
        ));
    }
    format!(
        r#"
.visible .entry gemm_q6_k_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    // 2 blocks/warp (512 weights/iter), safe 16-bit loads on 210B stride.
    .reg .pred %p<5>;
    .reg .u32 %r<36>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %s<4>, %rs<8>;
    .reg .u64 %rd<16>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_dw, %f_s0, %f_s1, %f_s2, %f_s3, %f_t0, %f_t1;
    .reg .b16 %h0;
{header}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 210;
    mul.wide.u32 %rd4, %r5, %r7; add.u64 %rd5, %rd0, %rd4;
    shr.u32 %r8, %r3, 4;          // bi 0..1
    and.b32 %r9, %r3, 15;
    shr.u32 %r10, %r9, 3;         // half 0..1
    and.b32 %r11, %r9, 7;         // k 0..7
    shl.b32 %r12, %r11, 2;        // l = k * 4
    shr.u32 %r13, %r11, 2;        // is = l / 16
    mul.lo.u32 %r14, %r8, 210; cvt.u64.u32 %rd4, %r14; add.u64 %rd5, %rd5, %rd4;
    shl.b32 %r14, %r10, 6; add.u32 %r14, %r14, %r12; cvt.u64.u32 %rd12, %r14;
    shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, %r12; add.u32 %r14, %r14, 128; cvt.u64.u32 %rd13, %r14;
    shl.b32 %r14, %r10, 3; add.u32 %r14, %r14, %r13; add.u32 %r14, %r14, 192; cvt.u64.u32 %rd14, %r14;
    shl.b32 %r14, %r8, 3; shl.b32 %r15, %r10, 2; add.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd6, %r14, 4; add.u64 %rd6, %rd1, %rd6;
    shl.b32 %r14, %r8, 8; shl.b32 %r15, %r10, 7; add.u32 %r14, %r14, %r15; add.u32 %r14, %r14, %r12;
    cvt.u64.u32 %rd7, %r14; add.u64 %rd7, %rd2, %rd7;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.u32 %r33, %r8;
BLK_LOOP:
    setp.ge.u32 %p2, %r33, %r6;
    @%p2 bra RED;
    ld.global.nc.b16 %h0, [%rd5+208];
    cvt.f32.f16 %f_dw, %h0;
    add.u64 %rd8, %rd5, %rd12;
    ld.global.nc.u16 %r20, [%rd8]; ld.global.nc.u16 %r21, [%rd8+2]; shl.b32 %r21, %r21, 16; or.b32 %r20, %r20, %r21;
    ld.global.nc.u16 %r22, [%rd8+32]; ld.global.nc.u16 %r23, [%rd8+34]; shl.b32 %r23, %r23, 16; or.b32 %r22, %r22, %r23;
    add.u64 %rd8, %rd5, %rd13;
    ld.global.nc.u16 %r24, [%rd8]; ld.global.nc.u16 %r25, [%rd8+2]; shl.b32 %r25, %r25, 16; or.b32 %r24, %r24, %r25;
    add.u64 %rd8, %rd5, %rd14;
    ld.global.nc.s8 %s0, [%rd8];
    ld.global.nc.s8 %s1, [%rd8+2];
    ld.global.nc.s8 %s2, [%rd8+4];
    ld.global.nc.s8 %s3, [%rd8+6];
    and.b32 %r26, %r20, 0x0F0F0F0F; and.b32 %r27, %r24, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r26, %r26, %r27;
    and.b32 %r28, %r22, 0x0F0F0F0F; shr.u32 %r27, %r24, 2; and.b32 %r27, %r27, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r28, %r28, %r27;
    shr.u32 %r29, %r20, 4; and.b32 %r29, %r29, 0x0F0F0F0F; shr.u32 %r27, %r24, 4; and.b32 %r27, %r27, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r29, %r29, %r27;
    shr.u32 %r30, %r22, 4; and.b32 %r30, %r30, 0x0F0F0F0F; shr.u32 %r27, %r24, 6; and.b32 %r27, %r27, 0x03030303; shl.b32 %r27, %r27, 4; or.b32 %r30, %r30, %r27;
    mov.u64 %rd_xt, %rd7;
    mov.u64 %rd_st, %rd6;
{b_unroll}
AFTER_B:
    add.u64 %rd5, %rd5, 420;
    add.u64 %rd6, %rd6, 64;
    add.u64 %rd7, %rd7, 512;
    add.u32 %r33, %r33, 2;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}

fn ptx_gemm_q2_k() -> String {
    let header = gemm_header_regs_ok();
    let red = gemm_reduce_store_b8("%r3", "%r5", "%r0", "%r_b0", "%r_tb", "%rd3");
    let mut b_unroll = String::new();
    for b in 0..8 {
        if b > 0 {
            b_unroll.push_str(&format!(
                "    setp.lt.u32 %p1, {b}, %r_tb; @!%p1 bra AFTER_B;\n    add.u64 %rd_xt, %rd_xt, %rd_xvs;\n    add.u64 %rd_st, %rd_st, %rd_xss;\n"
            ));
        }
        b_unroll.push_str(&format!(
            r#"    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd_xt];
    ld.global.nc.f32 %f_s0, [%rd_st];
    dp4a.s32.s32 %rs1, 0x01010101, %r16, 0;
    dp4a.s32.s32 %rs1, 0x01010101, %r17, %rs1;
    dp4a.s32.s32 %rs1, 0x01010101, %r18, %rs1;
    dp4a.s32.s32 %rs1, 0x01010101, %r19, %rs1;
    dp4a.s32.s32 %rs0, %r21, %r16, 0;
    dp4a.s32.s32 %rs0, %r22, %r17, %rs0;
    dp4a.s32.s32 %rs0, %r23, %r18, %rs0;
    dp4a.s32.s32 %rs0, %r24, %r19, %rs0;
    cvt.rn.f32.s32 %f_t0, %rs0; mul.f32 %f_t0, %f_t0, %f_d0;
    cvt.rn.f32.s32 %f_t1, %rs1; fma.rn.f32 %f_t0, %f_t1, %f_m0, %f_t0;
    fma.rn.f32 %f{b}, %f_t0, %f_s0, %f{b};
"#
        ));
    }
    format!(
        r#"
.visible .entry gemm_q2_k_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    .reg .pred %p<5>;
    .reg .u32 %r<32>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<15>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_d0, %f_m0, %f_s0, %f_t0, %f_t1, %f_dw, %f_dm;
    .reg .b16 %h<2>;
{header}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 84;
    mul.wide.u32 %rd4, %r5, %r7; add.u64 %rd5, %rd0, %rd4;
    shr.u32 %r8, %r3, 4;
    and.b32 %r9, %r3, 15;
    shr.u32 %r10, %r9, 3;
    and.b32 %r11, %r9, 7;
    shr.u32 %r12, %r11, 1; shl.b32 %r12, %r12, 1;
    and.b32 %r13, %r11, 1; shl.b32 %r13, %r13, 4;
    mul.lo.u32 %r14, %r8, 84; cvt.u64.u32 %rd4, %r14; add.u64 %rd5, %rd5, %rd4;
    shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, %r13; add.u32 %r14, %r14, 16; cvt.u64.u32 %rd12, %r14;
    cvt.u64.u32 %rd13, %r9;
    shl.b32 %r14, %r8, 3; shr.u32 %r15, %r9, 1; add.u32 %r14, %r14, %r15;
    mul.wide.u32 %rd6, %r14, 4; add.u64 %rd6, %rd1, %rd6;
    shl.b32 %r14, %r8, 8; shl.b32 %r15, %r9, 4; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd7, %r14; add.u64 %rd7, %rd2, %rd7;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.u32 %r31, %r8;
BLK_LOOP:
    setp.ge.u32 %p2, %r31, %r6;
    @%p2 bra RED;
    ld.global.nc.b16 %h0, [%rd5+80];
    ld.global.nc.b16 %h1, [%rd5+82];
    add.u64 %rd8, %rd5, %rd13; ld.global.nc.u8 %r20, [%rd8];
    add.u64 %rd8, %rd5, %rd12;
    ld.global.nc.u32 %r21, [%rd8];
    ld.global.nc.u32 %r22, [%rd8+4];
    ld.global.nc.u32 %r23, [%rd8+8];
    ld.global.nc.u32 %r24, [%rd8+12];
    shr.u32 %r21, %r21, %r12; and.b32 %r21, %r21, 0x03030303;
    shr.u32 %r22, %r22, %r12; and.b32 %r22, %r22, 0x03030303;
    shr.u32 %r23, %r23, %r12; and.b32 %r23, %r23, 0x03030303;
    shr.u32 %r24, %r24, %r12; and.b32 %r24, %r24, 0x03030303;
    and.b32 %r25, %r20, 15; shr.u32 %r26, %r20, 4;
    cvt.f32.f16 %f_dw, %h0; cvt.rn.f32.u32 %f_t0, %r25; mul.f32 %f_d0, %f_dw, %f_t0;
    cvt.f32.f16 %f_dm, %h1; cvt.rn.f32.u32 %f_t1, %r26; mul.f32 %f_m0, %f_dm, %f_t1; neg.f32 %f_m0, %f_m0;
    mov.u64 %rd_xt, %rd7;
    mov.u64 %rd_st, %rd6;
{b_unroll}
AFTER_B:
    add.u64 %rd5, %rd5, 168;
    add.u64 %rd6, %rd6, 64;
    add.u64 %rd7, %rd7, 512;
    add.u32 %r31, %r31, 2;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}

fn ptx_gemm_q8_0() -> String {
    let header = gemm_header_regs_ok();
    let red = gemm_reduce_store_b8("%r3", "%r5", "%r0", "%r_b0", "%r_tb", "%rd3");
    let mut b_unroll = String::new();
    for b in 0..8 {
        if b > 0 {
            b_unroll.push_str(&format!(
                "    setp.lt.u32 %p1, {b}, %r_tb; @!%p1 bra AFTER_B;\n    add.u64 %rd_xt, %rd_xt, %rd_xvs;\n    add.u64 %rd_st, %rd_st, %rd_xss;\n"
            ));
        }
        b_unroll.push_str(&format!(
            r#"    ld.global.nc.u32 %r16, [%rd_xt];
    ld.global.nc.u32 %r17, [%rd_xt+4];
    ld.global.nc.f32 %f_s0, [%rd_st];
    dp4a.s32.s32 %rs0, %r18, %r16, 0;
    dp4a.s32.s32 %rs0, %r20, %r17, %rs0;
    mul.f32 %f_t0, %f_dw, %f_s0;
    cvt.rn.f32.s32 %f_t1, %rs0;
    fma.rn.f32 %f{b}, %f_t1, %f_t0, %f{b};
"#
        ));
    }
    format!(
        r#"
.visible .entry gemm_q8_0_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    .reg .pred %p<5>;
    .reg .u32 %r<24>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<14>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_dw, %f_s0, %f_t0, %f_t1;
    .reg .b16 %h0;
{header}
    shr.u32 %r6, %r1, 5;
    mul.lo.u32 %r7, %r6, 34;
    mul.wide.u32 %rd4, %r5, %r7; add.u64 %rd5, %rd0, %rd4;
    shr.u32 %r8, %r3, 2;
    and.b32 %r9, %r3, 3;
    mul.lo.u32 %r10, %r8, 34; cvt.u64.u32 %rd4, %r10; add.u64 %rd5, %rd5, %rd4;
    shl.b32 %r11, %r9, 3; add.u32 %r11, %r11, 2; cvt.u64.u32 %rd12, %r11;
    mul.wide.u32 %rd6, %r8, 4; add.u64 %rd6, %rd1, %rd6;
    shl.b32 %r12, %r8, 5; shl.b32 %r13, %r9, 3; add.u32 %r12, %r12, %r13;
    cvt.u64.u32 %rd7, %r12; add.u64 %rd7, %rd2, %rd7;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.u32 %r14, %r8;
BLK_LOOP:
    setp.ge.u32 %p2, %r14, %r6;
    @%p2 bra RED;
    ld.global.nc.b16 %h0, [%rd5]; cvt.f32.f16 %f_dw, %h0;
    add.u64 %rd8, %rd5, %rd12;
    ld.global.nc.u16 %r18, [%rd8]; ld.global.nc.u16 %r19, [%rd8+2]; shl.b32 %r19, %r19, 16; or.b32 %r18, %r18, %r19;
    ld.global.nc.u16 %r20, [%rd8+4]; ld.global.nc.u16 %r21, [%rd8+6]; shl.b32 %r21, %r21, 16; or.b32 %r20, %r20, %r21;
    mov.u64 %rd_xt, %rd7;
    mov.u64 %rd_st, %rd6;
{b_unroll}
AFTER_B:
    add.u64 %rd5, %rd5, 272;
    add.u64 %rd6, %rd6, 32;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r14, %r14, 8;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}

fn ptx_gemm_q4_0() -> String {
    let header = gemm_header_regs_ok();
    let red = gemm_reduce_store_b8("%r3", "%r5", "%r0", "%r_b0", "%r_tb", "%rd3");
    let mut b_unroll = String::new();
    for b in 0..8 {
        if b > 0 {
            b_unroll.push_str(&format!(
                "    setp.lt.u32 %p1, {b}, %r_tb; @!%p1 bra AFTER_B;\n    add.u64 %rd_xt, %rd_xt, %rd_xvs;\n    add.u64 %rd_st, %rd_st, %rd_xss;\n"
            ));
        }
        b_unroll.push_str(&format!(
            r#"    ld.global.nc.u32 %r16, [%rd_xt];
    ld.global.nc.u32 %r17, [%rd_xt+16];
    ld.global.nc.f32 %f_s0, [%rd_st];
    dp4a.s32.s32 %rs1, 0x01010101, %r16, 0;
    dp4a.s32.s32 %rs1, 0x01010101, %r17, %rs1;
    shl.b32 %rs1, %rs1, 3;
    dp4a.s32.s32 %rs0, %r20, %r16, 0;
    dp4a.s32.s32 %rs0, %r21, %r17, %rs0;
    sub.s32 %rs0, %rs0, %rs1;
    mul.f32 %f_t0, %f_dw, %f_s0;
    cvt.rn.f32.s32 %f_t1, %rs0;
    fma.rn.f32 %f{b}, %f_t1, %f_t0, %f{b};
"#
        ));
    }
    format!(
        r#"
.visible .entry gemm_q4_0_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    .reg .pred %p<5>;
    .reg .u32 %r<24>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<14>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_dw, %f_s0, %f_t0, %f_t1;
    .reg .b16 %h0;
{header}
    shr.u32 %r6, %r1, 5;
    mul.lo.u32 %r7, %r6, 18;
    mul.wide.u32 %rd4, %r5, %r7; add.u64 %rd5, %rd0, %rd4;
    shr.u32 %r8, %r3, 2;
    and.b32 %r9, %r3, 3;
    mul.lo.u32 %r10, %r8, 18; cvt.u64.u32 %rd4, %r10; add.u64 %rd5, %rd5, %rd4;
    shl.b32 %r11, %r9, 2; add.u32 %r11, %r11, 2; cvt.u64.u32 %rd12, %r11;
    mul.wide.u32 %rd6, %r8, 4; add.u64 %rd6, %rd1, %rd6;
    shl.b32 %r12, %r8, 5; shl.b32 %r13, %r9, 2; add.u32 %r12, %r12, %r13;
    cvt.u64.u32 %rd7, %r12; add.u64 %rd7, %rd2, %rd7;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.u32 %r14, %r8;
BLK_LOOP:
    setp.ge.u32 %p2, %r14, %r6;
    @%p2 bra RED;
    ld.global.nc.b16 %h0, [%rd5]; cvt.f32.f16 %f_dw, %h0;
    add.u64 %rd8, %rd5, %rd12;
    ld.global.nc.u16 %r18, [%rd8]; ld.global.nc.u16 %r19, [%rd8+2]; shl.b32 %r19, %r19, 16; or.b32 %r18, %r18, %r19;
    and.b32 %r20, %r18, 0x0F0F0F0F;
    shr.u32 %r21, %r18, 4; and.b32 %r21, %r21, 0x0F0F0F0F;
    mov.u64 %rd_xt, %rd7;
    mov.u64 %rd_st, %rd6;
{b_unroll}
AFTER_B:
    add.u64 %rd5, %rd5, 144;
    add.u64 %rd6, %rd6, 32;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r14, %r14, 8;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}

fn ptx_gemm_iq4_xs() -> String {
    let header = gemm_header_regs_ok();
    let red = gemm_reduce_store_b8("%r3", "%r5", "%r0", "%r_b0", "%r_tb", "%rd3");
    let mut b_unroll = String::new();
    for b in 0..8 {
        if b > 0 {
            b_unroll.push_str(&format!(
                "    setp.lt.u32 %p1, {b}, %r_tb; @!%p1 bra AFTER_B;\n    add.u64 %rd_xt, %rd_xt, %rd_xvs;\n    add.u64 %rd_st, %rd_st, %rd_xss;\n"
            ));
        }
        b_unroll.push_str(&format!(
            r#"    ld.global.nc.u32 %r30, [%rd_xt];
    ld.global.nc.u32 %r31, [%rd_xt+16];
    ld.global.nc.f32 %f_s0, [%rd_st];
    dp4a.s32.s32 %rs1, %r28, %r30, 0;
    dp4a.s32.s32 %rs1, %r29, %r31, %rs1;
    mul.f32 %f_t0, %f_dw, %f_s0;
    cvt.rn.f32.s32 %f_t1, %rs1;
    fma.rn.f32 %f{b}, %f_t0, %f_t1, %f{b};
"#
        ));
    }
    format!(
        r#"
.visible .entry gemm_iq4_xs_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_kvals,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    .shared .align 4 .u8 s_kv[16];
    .reg .pred %p<5>;
    .reg .u32 %r<34>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<16>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_dw, %f_s0, %f_t0, %f_t1;
    .reg .b16 %h0;
    ld.param.u64 %rd4, [p_kvals];
    mov.u32 %r2, %tid.x;
    setp.lt.u32 %p1, %r2, 16;
    @!%p1 bra SYNC;
    cvt.u64.u32 %rd6, %r2; add.u64 %rd6, %rd4, %rd6; ld.global.nc.u8 %r11, [%rd6];
    mov.u32 %r10, s_kv; add.u32 %r10, %r10, %r2; st.shared.u8 [%r10], %r11;
SYNC:
    bar.sync 0;
{header}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 136;
    mul.wide.u32 %rd6, %r5, %r7; add.u64 %rd8, %rd0, %rd6;
    shr.u32 %r8, %r3, 2;          // ib 0..7
    and.b32 %r9, %r3, 3;          // k 0..3
    shl.b32 %r12, %r8, 1;
    and.b32 %r23, %r8, 1; setp.ne.u32 %p3, %r23, 0;
    mul.wide.u32 %rd9, %r8, 4; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r8, 5; shl.b32 %r15, %r9, 2; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    shr.u32 %r13, %r8, 1; add.u32 %r13, %r13, 4;
    shl.b32 %r14, %r8, 4; add.u32 %r14, %r14, %r15; add.u32 %r14, %r14, 8;
    mov.u32 %r16, s_kv;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.u32 %r18, 0;
BLK_LOOP:
    setp.ge.u32 %p2, %r18, %r6;
    @%p2 bra RED;
    cvt.u64.u32 %rd11, %r13;
    cvt.u64.u32 %rd15, %r14;
    ld.global.nc.b16 %h0, [%rd8];
    ld.global.nc.u16 %r19, [%rd8+2];
    add.u64 %rd12, %rd8, %rd11; ld.global.nc.u8 %r20, [%rd12];
    add.u64 %rd12, %rd8, %rd15; ld.global.nc.u32 %r24, [%rd12];
    cvt.f32.f16 %f_dw, %h0;
    and.b32 %r21, %r20, 15; shr.u32 %r22, %r20, 4;
    selp.u32 %r21, %r22, %r21, %p3;
    shr.u32 %r19, %r19, %r12; and.b32 %r19, %r19, 3; shl.b32 %r19, %r19, 4;
    or.b32 %r21, %r21, %r19;
    sub.s32 %rs0, %r21, 32;
    cvt.rn.f32.s32 %f_t0, %rs0; mul.f32 %f_dw, %f_dw, %f_t0;
    and.b32 %r26, %r24, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r28, [%r26];
    shr.u32 %r26, %r24, 8;  and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 8;  or.b32 %r28, %r28, %r27;
    shr.u32 %r26, %r24, 16; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 16; or.b32 %r28, %r28, %r27;
    shr.u32 %r26, %r24, 24; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 24; or.b32 %r28, %r28, %r27;
    shr.u32 %r26, %r24, 4;  and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r29, [%r26];
    shr.u32 %r26, %r24, 12; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 8;  or.b32 %r29, %r29, %r27;
    shr.u32 %r26, %r24, 20; and.b32 %r26, %r26, 15; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 16; or.b32 %r29, %r29, %r27;
    shr.u32 %r26, %r24, 28; add.u32 %r26, %r16, %r26; ld.shared.u8 %r27, [%r26]; shl.b32 %r27, %r27, 24; or.b32 %r29, %r29, %r27;
    mov.u64 %rd_xt, %rd10;
    mov.u64 %rd_st, %rd9;
{b_unroll}
AFTER_B:
    add.u64 %rd8, %rd8, 136;
    add.u64 %rd9, %rd9, 32;
    add.u64 %rd10, %rd10, 256;
    add.u32 %r18, %r18, 1;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}

/// Emit `b = 0..8` dp4a against unpacked `(w0=%r25, w1=%r26)` at byte offset `x_off` (`0,8,16,24`) into `%rs0..%rs7`.
fn iq_b8_dot_pair(x_off: u32) -> String {
    let mut s = String::new();
    let tag = format!("AB_{x_off}");
    for b in 0..8 {
        if b > 0 {
            s.push_str(&format!(
                "    setp.lt.u32 %p1, {b}, %r_tb; @!%p1 bra {tag};\n    add.u64 %rd_xt, %rd_xt, %rd_xvs;\n"
            ));
        }
        s.push_str(&format!(
            "    ld.global.nc.v2.u32 {{%r30, %r31}}, [%rd_xt+{x_off}]; dp4a.s32.s32 %rs{b}, %r25, %r30, %rs{b}; dp4a.s32.s32 %rs{b}, %r26, %r31, %rs{b};\n"
        ));
    }
    s.push_str(&format!("{tag}:\n"));
    s
}

/// Flush `%rs0..%rs7` scaled by `sc_reg * d_w * xs[b]` into `%f0..%f7`.
fn iq_b8_flush(sc_reg: &str, tag: &str) -> String {
    let mut s = String::new();
    s.push_str("    mov.u64 %rd_st, %rd9;\n");
    for b in 0..8 {
        if b > 0 {
            s.push_str(&format!(
                "    setp.lt.u32 %p1, {b}, %r_tb; @!%p1 bra FLUSH_{tag}_DONE;\n    add.u64 %rd_st, %rd_st, %rd_xss;\n"
            ));
        }
        s.push_str(&format!(
            "    ld.global.nc.f32 %f_s0, [%rd_st]; mul.lo.s32 %rs{b}, %rs{b}, {sc_reg}; mul.f32 %f_t0, %f_dw, %f_s0; cvt.rn.f32.s32 %f_t1, %rs{b}; fma.rn.f32 %f{b}, %f_t0, %f_t1, %f{b};\n"
        ));
    }
    s.push_str(&format!("FLUSH_{tag}_DONE:\n"));
    s
}

fn iq_b8_zero_rs() -> &'static str {
    "    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;\n    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;\n"
}

fn iq_red_scale(scale_mul: Option<&str>) -> String {
    let mut s = String::new();
    if let Some(m) = scale_mul {
        for b in 0..8 {
            s.push_str(&format!("    mul.f32 %f{b}, %f{b}, {m};\n"));
        }
    }
    s.push_str(&gemm_reduce_store_b8("%r3", "%r5", "%r0", "%r_b0", "%r_tb", "%rd3"));
    s
}

fn ptx_gemm_iq2_xxs() -> String {
    let header = gemm_header_regs_ok();
    let sw0 = swar_sign("%r25", "%r27", "%r27", "%r28");
    let sw1 = swar_sign("%r26", "%r24", "%r24", "%r28");
    let mut inner = String::new();
    for k in 0..4 {
        let q_ext = match k {
            0 => "and.b32 %r22, %r18, 255;",
            1 => "shr.u32 %r22, %r18, 8;",
            2 => "and.b32 %r22, %r19, 255;",
            _ => "shr.u32 %r22, %r19, 8;",
        };
        let s_ext = match k {
            0 => "and.b32 %r23, %r20, 127;",
            1 => "shr.u32 %r23, %r20, 7; and.b32 %r23, %r23, 127;",
            2 => "shr.u32 %r23, %r20, 14; and.b32 %r23, %r23, 127;",
            _ => "shr.u32 %r23, %r20, 21; and.b32 %r23, %r23, 127;",
        };
        inner.push_str(&format!(
            "    {q_ext} shl.b32 %r22, %r22, 3; add.u32 %r22, %r16, %r22; ld.shared.v2.u32 {{%r25, %r26}}, [%r22];\n"
        ));
        inner.push_str(&format!(
            "    {s_ext} add.u32 %r23, %r17, %r23; ld.shared.u8 %r24, [%r23];\n"
        ));
        inner.push_str(&format!("    and.b32 %r27, %r24, 15; {sw0}\n"));
        inner.push_str(&format!("    shr.u32 %r24, %r24, 4; {sw1}\n"));
        inner.push_str("    mov.u64 %rd_xt, %rd10;\n");
        inner.push_str(&iq_b8_dot_pair(k * 8));
    }
    let zero = iq_b8_zero_rs();
    let flush = iq_b8_flush("%r22", "XXS");
    let red = iq_red_scale(Some("0f3E000000"));
    format!(
        r#"
.visible .entry gemm_iq2_xxs_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u64 p_ksigns,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    .shared .align 8 .u64 s_grid[256];
    .shared .align 4 .u8 s_ksigns[128];
    .reg .pred %p<5>;
    .reg .u32 %r<34>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %rs<8>;
    .reg .u64 %rd<16>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_dw, %f_s0, %f_t0, %f_t1;
    .reg .b16 %h0;
    ld.param.u64 %rd4, [p_grid];
    ld.param.u64 %rd5, [p_ksigns];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd6, %r2, 8; add.u64 %rd6, %rd4, %rd6; ld.global.nc.u64 %rd7, [%rd6];
    mov.u32 %r10, s_grid; shl.b32 %r11, %r2, 3; add.u32 %r10, %r10, %r11; st.shared.u64 [%r10], %rd7;
    setp.lt.u32 %p1, %r2, 128;
    @!%p1 bra SYNC;
    cvt.u64.u32 %rd6, %r2; add.u64 %rd6, %rd5, %rd6; ld.global.nc.u8 %r12, [%rd6];
    mov.u32 %r10, s_ksigns; add.u32 %r10, %r10, %r2; st.shared.u8 [%r10], %r12;
SYNC:
    bar.sync 0;
{header}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 66;
    mul.wide.u32 %rd6, %r5, %r7; add.u64 %rd8, %rd0, %rd6;
    and.b32 %r8, %r3, 7;
    shr.u32 %r9, %r3, 3;
    mul.lo.u32 %r14, %r9, 66; cvt.u64.u32 %rd6, %r14; add.u64 %rd8, %rd8, %rd6;
    shl.b32 %r15, %r8, 3; add.u32 %r15, %r15, 2; cvt.u64.u32 %rd11, %r15;
    shl.b32 %r14, %r9, 5; shl.b32 %r13, %r8, 2; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r9, 8; shl.b32 %r13, %r8, 5; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    mov.u32 %r16, s_grid;
    mov.u32 %r17, s_ksigns;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r9, %r6;
    @%p2 bra RED;
    ld.global.nc.b16 %h0, [%rd8]; cvt.f32.f16 %f_dw, %h0;
    add.u64 %rd12, %rd8, %rd11;
    ld.global.nc.u16 %r18, [%rd12];
    ld.global.nc.u16 %r19, [%rd12+2];
    ld.global.nc.u16 %r20, [%rd12+4];
    ld.global.nc.u16 %r21, [%rd12+6];
    shl.b32 %r21, %r21, 16; or.b32 %r20, %r20, %r21;
{zero}
{inner}
    shr.u32 %r22, %r20, 27; or.b32 %r22, %r22, 1;
{flush}
    add.u64 %rd8, %rd8, 264;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r9, %r9, 4;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}

fn ptx_gemm_iq2_xs() -> String {
    let header = gemm_header_regs_ok();
    let sw0 = swar_sign("%r25", "%r27", "%r27", "%r28");
    let sw1 = swar_sign("%r26", "%r24", "%r24", "%r28");
    let mut inner = String::new();
    for l in 0..4 {
        if l == 0 || l == 2 {
            inner.push_str(iq_b8_zero_rs());
        }
        let reg = format!("%r{}", 18 + l);
        inner.push_str(&format!(
            "    and.b32 %r23, {reg}, 511; shl.b32 %r23, %r23, 3; add.u32 %r23, %r16, %r23; ld.shared.v2.u32 {{%r25, %r26}}, [%r23];\n"
        ));
        inner.push_str(&format!(
            "    shr.u32 %r24, {reg}, 9; add.u32 %r24, %r17, %r24; ld.shared.u8 %r24, [%r24];\n"
        ));
        inner.push_str(&format!("    and.b32 %r27, %r24, 15; {sw0}\n"));
        inner.push_str(&format!("    shr.u32 %r24, %r24, 4; {sw1}\n"));
        inner.push_str("    mov.u64 %rd_xt, %rd10;\n");
        inner.push_str(&iq_b8_dot_pair(l * 8));
        if l == 1 {
            inner.push_str("    and.b32 %r29, %r22, 15; shl.b32 %r29, %r29, 1; or.b32 %r29, %r29, 1;\n");
            inner.push_str(&iq_b8_flush("%r29", "LO"));
        } else if l == 3 {
            inner.push_str("    shr.u32 %r29, %r22, 4; shl.b32 %r29, %r29, 1; or.b32 %r29, %r29, 1;\n");
            inner.push_str(&iq_b8_flush("%r29", "HI"));
        }
    }
    let red = iq_red_scale(Some("0f3E000000"));
    format!(
        r#"
.visible .entry gemm_iq2_xs_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u64 p_ksigns,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    .shared .align 8 .u64 s_grid[512];
    .shared .align 4 .u8 s_ksigns[128];
    .reg .pred %p<5>;
    .reg .u32 %r<34>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %rs<8>;
    .reg .u64 %rd<16>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_dw, %f_s0, %f_t0, %f_t1;
    .reg .b16 %h0;
    ld.param.u64 %rd4, [p_grid];
    ld.param.u64 %rd5, [p_ksigns];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd6, %r2, 8; add.u64 %rd6, %rd4, %rd6;
    mov.u32 %r10, s_grid; shl.b32 %r11, %r2, 3; add.u32 %r10, %r10, %r11;
    ld.global.nc.u64 %rd7, [%rd6];      st.shared.u64 [%r10], %rd7;
    ld.global.nc.u64 %rd7, [%rd6+2048]; st.shared.u64 [%r10+2048], %rd7;
    setp.lt.u32 %p1, %r2, 128;
    @!%p1 bra SYNC;
    cvt.u64.u32 %rd6, %r2; add.u64 %rd6, %rd5, %rd6; ld.global.nc.u8 %r12, [%rd6];
    mov.u32 %r10, s_ksigns; add.u32 %r10, %r10, %r2; st.shared.u8 [%r10], %r12;
SYNC:
    bar.sync 0;
{header}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 74;
    mul.wide.u32 %rd6, %r5, %r7; add.u64 %rd8, %rd0, %rd6;
    and.b32 %r8, %r3, 7;
    shr.u32 %r9, %r3, 3;
    mul.lo.u32 %r14, %r9, 74; cvt.u64.u32 %rd6, %r14; add.u64 %rd8, %rd8, %rd6;
    shl.b32 %r15, %r8, 3; add.u32 %r15, %r15, 2; cvt.u64.u32 %rd11, %r15;
    add.u32 %r14, %r8, 66; cvt.u64.u32 %rd12, %r14;
    shl.b32 %r14, %r9, 5; shl.b32 %r13, %r8, 2; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r9, 8; shl.b32 %r13, %r8, 5; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    mov.u32 %r16, s_grid;
    mov.u32 %r17, s_ksigns;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r9, %r6;
    @%p2 bra RED;
    ld.global.nc.b16 %h0, [%rd8]; cvt.f32.f16 %f_dw, %h0;
    add.u64 %rd14, %rd8, %rd12; ld.global.nc.u8 %r22, [%rd14];
    add.u64 %rd14, %rd8, %rd11;
    ld.global.nc.u16 %r18, [%rd14];
    ld.global.nc.u16 %r19, [%rd14+2];
    ld.global.nc.u16 %r20, [%rd14+4];
    ld.global.nc.u16 %r21, [%rd14+6];
{inner}
    add.u64 %rd8, %rd8, 296;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r9, %r9, 4;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}

fn ptx_gemm_iq2_s() -> String {
    let header = gemm_header_regs_ok();
    let sw0 = swar_sign("%r25", "%r27", "%r27", "%r28");
    let sw1 = swar_sign("%r26", "%r24", "%r24", "%r28");
    let mut inner = String::new();
    let specs = [
        ("%r18", "and.b32 %r23, %r18, 255;", "8", "%r20", "and.b32 %r24, %r20, 255;"),
        ("%r18", "shr.u32 %r23, %r18, 8;", "6", "%r20", "shr.u32 %r24, %r20, 8;"),
        ("%r19", "and.b32 %r23, %r19, 255;", "4", "%r21", "and.b32 %r24, %r21, 255;"),
        ("%r19", "shr.u32 %r23, %r19, 8;", "2", "%r21", "shr.u32 %r24, %r21, 8;"),
    ];
    for (l, (_, lo, sh, _, s_ext)) in specs.iter().enumerate() {
        if l == 0 || l == 2 {
            inner.push_str(iq_b8_zero_rs());
        }
        inner.push_str(&format!(
            "    {lo} shl.b32 %r24, %r17, {sh}; and.b32 %r24, %r24, 768; or.b32 %r23, %r23, %r24; shl.b32 %r23, %r23, 3; add.u32 %r23, %r16, %r23; ld.shared.v2.u32 {{%r25, %r26}}, [%r23];\n"
        ));
        inner.push_str(&format!("    {s_ext}\n"));
        inner.push_str(&format!("    and.b32 %r27, %r24, 15; {sw0}\n"));
        inner.push_str(&format!("    shr.u32 %r24, %r24, 4; {sw1}\n"));
        inner.push_str("    mov.u64 %rd_xt, %rd10;\n");
        inner.push_str(&iq_b8_dot_pair((l as u32) * 8));
        if l == 1 {
            inner.push_str("    and.b32 %r29, %r22, 15; shl.b32 %r29, %r29, 1; or.b32 %r29, %r29, 1;\n");
            inner.push_str(&iq_b8_flush("%r29", "LO"));
        } else if l == 3 {
            inner.push_str("    shr.u32 %r29, %r22, 4; shl.b32 %r29, %r29, 1; or.b32 %r29, %r29, 1;\n");
            inner.push_str(&iq_b8_flush("%r29", "HI"));
        }
    }
    let red = iq_red_scale(Some("0f3E000000"));
    format!(
        r#"
.visible .entry gemm_iq2_s_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    .shared .align 8 .u64 s_grid[1024];
    .reg .pred %p<5>;
    .reg .u32 %r<34>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %rs<8>;
    .reg .u64 %rd<16>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_dw, %f_s0, %f_t0, %f_t1;
    .reg .b16 %h0;
    ld.param.u64 %rd4, [p_grid];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd6, %r2, 8; add.u64 %rd6, %rd4, %rd6;
    mov.u32 %r10, s_grid; shl.b32 %r11, %r2, 3; add.u32 %r10, %r10, %r11;
    ld.global.nc.u64 %rd7, [%rd6];      st.shared.u64 [%r10], %rd7;
    ld.global.nc.u64 %rd7, [%rd6+2048]; st.shared.u64 [%r10+2048], %rd7;
    ld.global.nc.u64 %rd7, [%rd6+4096]; st.shared.u64 [%r10+4096], %rd7;
    ld.global.nc.u64 %rd7, [%rd6+6144]; st.shared.u64 [%r10+6144], %rd7;
    bar.sync 0;
{header}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 82;
    mul.wide.u32 %rd6, %r5, %r7; add.u64 %rd8, %rd0, %rd6;
    and.b32 %r8, %r3, 7;
    shr.u32 %r9, %r3, 3;
    mul.lo.u32 %r14, %r9, 82; cvt.u64.u32 %rd6, %r14; add.u64 %rd8, %rd8, %rd6;
    shl.b32 %r15, %r8, 2; add.u32 %r15, %r15, 2; cvt.u64.u32 %rd11, %r15;
    add.u32 %r14, %r8, 66; cvt.u64.u32 %rd12, %r14;
    add.u32 %r14, %r8, 74; cvt.u64.u32 %rd14, %r14;
    shl.b32 %r14, %r9, 5; shl.b32 %r13, %r8, 2; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r9, 8; shl.b32 %r13, %r8, 5; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    mov.u32 %r16, s_grid;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r9, %r6;
    @%p2 bra RED;
    ld.global.nc.b16 %h0, [%rd8]; cvt.f32.f16 %f_dw, %h0;
    add.u64 %rd15, %rd8, %rd12; ld.global.nc.u8 %r17, [%rd15];
    add.u64 %rd15, %rd8, %rd14; ld.global.nc.u8 %r22, [%rd15];
    add.u64 %rd15, %rd8, %rd11;
    ld.global.nc.u16 %r18, [%rd15];
    ld.global.nc.u16 %r19, [%rd15+2];
    ld.global.nc.u16 %r20, [%rd15+32];
    ld.global.nc.u16 %r21, [%rd15+34];
{inner}
    add.u64 %rd8, %rd8, 328;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r9, %r9, 4;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}

fn ptx_gemm_iq3_xxs() -> String {
    let header = gemm_header_regs_ok();
    let sw0 = swar_sign("%r25", "%r27", "%r27", "%r28");
    let sw1 = swar_sign("%r26", "%r24", "%r24", "%r28");
    let mut inner = String::new();
    for l in 0..4 {
        let reg = format!("%r{}", 18 + l);
        let s_ext = match l {
            0 => "and.b32 %r24, %r22, 127;",
            1 => "shr.u32 %r24, %r22, 7; and.b32 %r24, %r24, 127;",
            2 => "shr.u32 %r24, %r22, 14; and.b32 %r24, %r24, 127;",
            _ => "shr.u32 %r24, %r22, 21; and.b32 %r24, %r24, 127;",
        };
        inner.push_str(&format!(
            "    and.b32 %r25, {reg}, 255; shl.b32 %r25, %r25, 2; add.u32 %r25, %r16, %r25; ld.shared.u32 %r25, [%r25];\n"
        ));
        inner.push_str(&format!(
            "    shr.u32 %r26, {reg}, 8; shl.b32 %r26, %r26, 2; add.u32 %r26, %r16, %r26; ld.shared.u32 %r26, [%r26];\n"
        ));
        inner.push_str(&format!("    {s_ext} add.u32 %r24, %r17, %r24; ld.shared.u8 %r24, [%r24];\n"));
        inner.push_str(&format!("    and.b32 %r27, %r24, 15; {sw0}\n"));
        inner.push_str(&format!("    shr.u32 %r24, %r24, 4; {sw1}\n"));
        inner.push_str("    mov.u64 %rd_xt, %rd10;\n");
        inner.push_str(&iq_b8_dot_pair((l as u32) * 8));
    }
    let zero = iq_b8_zero_rs();
    let flush = iq_b8_flush("%r22", "I3XXS");
    let red = iq_red_scale(Some("0f3E800000"));
    format!(
        r#"
.visible .entry gemm_iq3_xxs_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u64 p_ksigns,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    .shared .align 4 .u32 s_grid[256];
    .shared .align 4 .u8 s_ksigns[128];
    .reg .pred %p<5>;
    .reg .u32 %r<34>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %rs<8>;
    .reg .u64 %rd<16>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_dw, %f_s0, %f_t0, %f_t1;
    .reg .b16 %h0;
    ld.param.u64 %rd4, [p_grid];
    ld.param.u64 %rd5, [p_ksigns];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd6, %r2, 4; add.u64 %rd6, %rd4, %rd6; ld.global.nc.u32 %r11, [%rd6];
    mov.u32 %r10, s_grid; shl.b32 %r12, %r2, 2; add.u32 %r10, %r10, %r12; st.shared.u32 [%r10], %r11;
    setp.lt.u32 %p1, %r2, 128;
    @!%p1 bra SYNC;
    cvt.u64.u32 %rd6, %r2; add.u64 %rd6, %rd5, %rd6; ld.global.nc.u8 %r12, [%rd6];
    mov.u32 %r10, s_ksigns; add.u32 %r10, %r10, %r2; st.shared.u8 [%r10], %r12;
SYNC:
    bar.sync 0;
{header}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 98;
    mul.wide.u32 %rd6, %r5, %r7; add.u64 %rd8, %rd0, %rd6;
    and.b32 %r8, %r3, 7;
    shr.u32 %r9, %r3, 3;
    mul.lo.u32 %r14, %r9, 98; cvt.u64.u32 %rd6, %r14; add.u64 %rd8, %rd8, %rd6;
    shl.b32 %r15, %r8, 3; add.u32 %r15, %r15, 2; cvt.u64.u32 %rd11, %r15;
    shl.b32 %r14, %r8, 2; add.u32 %r14, %r14, 66; cvt.u64.u32 %rd12, %r14;
    shl.b32 %r14, %r9, 5; shl.b32 %r13, %r8, 2; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r9, 8; shl.b32 %r13, %r8, 5; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    mov.u32 %r16, s_grid;
    mov.u32 %r17, s_ksigns;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r9, %r6;
    @%p2 bra RED;
    ld.global.nc.b16 %h0, [%rd8]; cvt.f32.f16 %f_dw, %h0;
    add.u64 %rd14, %rd8, %rd12; ld.global.nc.u16 %r22, [%rd14]; ld.global.nc.u16 %r23, [%rd14+2];
    shl.b32 %r23, %r23, 16; or.b32 %r22, %r22, %r23;
    add.u64 %rd14, %rd8, %rd11;
    ld.global.nc.u16 %r18, [%rd14];
    ld.global.nc.u16 %r19, [%rd14+2];
    ld.global.nc.u16 %r20, [%rd14+4];
    ld.global.nc.u16 %r21, [%rd14+6];
{zero}
{inner}
    shr.u32 %r22, %r22, 27; or.b32 %r22, %r22, 1;
{flush}
    add.u64 %rd8, %rd8, 392;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r9, %r9, 4;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}

fn ptx_gemm_iq3_s() -> String {
    let header = gemm_header_regs_ok();
    let sw0 = swar_sign("%r25", "%r27", "%r27", "%r28");
    let sw1 = swar_sign("%r26", "%r24", "%r24", "%r28");
    let mut inner = String::new();
    let specs = [
        ("%r18", 8, 7, "and.b32 %r24, %r22, 255;"),
        ("%r19", 6, 5, "shr.u32 %r24, %r22, 8;"),
        ("%r20", 4, 3, "and.b32 %r24, %r23, 255;"),
        ("%r21", 2, 1, "shr.u32 %r24, %r23, 8;"),
    ];
    for (l, (reg, sh0, sh1, s_ext)) in specs.iter().enumerate() {
        inner.push_str(&format!(
            "    and.b32 %r25, {reg}, 255; shl.b32 %r29, %r17, {sh0}; and.b32 %r29, %r29, 256; or.b32 %r25, %r25, %r29;\n"
        ));
        inner.push_str(&format!(
            "    shr.u32 %r26, {reg}, 8; shl.b32 %r29, %r17, {sh1}; and.b32 %r29, %r29, 256; or.b32 %r26, %r26, %r29;\n"
        ));
        inner.push_str("    shl.b32 %r25, %r25, 2; add.u32 %r25, %r16, %r25; ld.shared.u32 %r25, [%r25];\n");
        inner.push_str("    shl.b32 %r26, %r26, 2; add.u32 %r26, %r16, %r26; ld.shared.u32 %r26, [%r26];\n");
        inner.push_str(&format!("    {s_ext}\n"));
        inner.push_str(&format!("    and.b32 %r27, %r24, 15; {sw0}\n"));
        inner.push_str(&format!("    shr.u32 %r24, %r24, 4; {sw1}\n"));
        inner.push_str("    mov.u64 %rd_xt, %rd10;\n");
        inner.push_str(&iq_b8_dot_pair((l as u32) * 8));
    }
    let zero = iq_b8_zero_rs();
    let flush = iq_b8_flush("%r39", "I3S");
    let red = iq_red_scale(None);
    format!(
        r#"
.visible .entry gemm_iq3_s_dp4a(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u64 p_grid,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch
) {{
    .shared .align 4 .u32 s_grid[512];
    .reg .pred %p<5>;
    .reg .u32 %r<42>, %r_batch, %r_b0, %r_tb, %r_nb, %r_o;
    .reg .s32 %rs<8>;
    .reg .u64 %rd<16>, %rd_xss, %rd_xvs, %rd_t, %rd_xt, %rd_st, %rd_o, %rd_os;
    .reg .f32 %f<8>, %f_r, %f_dw, %f_s0, %f_t0, %f_t1;
    .reg .b16 %h0;
    ld.param.u64 %rd4, [p_grid];
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd6, %r2, 4; add.u64 %rd6, %rd4, %rd6;
    mov.u32 %r10, s_grid; shl.b32 %r11, %r2, 2; add.u32 %r10, %r10, %r11;
    ld.global.nc.u32 %r12, [%rd6];      st.shared.u32 [%r10], %r12;
    ld.global.nc.u32 %r12, [%rd6+1024]; st.shared.u32 [%r10+1024], %r12;
    bar.sync 0;
{header}
    shr.u32 %r6, %r1, 8;
    mul.lo.u32 %r7, %r6, 110;
    mul.wide.u32 %rd6, %r5, %r7; add.u64 %rd8, %rd0, %rd6;
    and.b32 %r8, %r3, 7;
    shr.u32 %r9, %r3, 3;
    and.b32 %r14, %r8, 1; setp.ne.u32 %p4, %r14, 0;
    mul.lo.u32 %r14, %r9, 110; cvt.u64.u32 %rd6, %r14; add.u64 %rd8, %rd8, %rd6;
    shl.b32 %r15, %r8, 3; add.u32 %r15, %r15, 2; cvt.u64.u32 %rd11, %r15;
    add.u32 %r14, %r8, 66; cvt.u64.u32 %rd12, %r14;
    shl.b32 %r14, %r8, 2; add.u32 %r14, %r14, 74; cvt.u64.u32 %rd14, %r14;
    shr.u32 %r14, %r8, 1; add.u32 %r14, %r14, 106; cvt.u64.u32 %rd15, %r14;
    shl.b32 %r14, %r9, 5; shl.b32 %r13, %r8, 2; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd9, %rd1, %rd9;
    shl.b32 %r14, %r9, 8; shl.b32 %r13, %r8, 5; add.u32 %r14, %r14, %r13;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd2, %rd10;
    mov.u32 %r16, s_grid;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r9, %r6;
    @%p2 bra RED;
    ld.global.nc.b16 %h0, [%rd8]; cvt.f32.f16 %f_dw, %h0;
    add.u64 %rd6, %rd8, %rd12; ld.global.nc.u8 %r17, [%rd6];
    add.u64 %rd6, %rd8, %rd15; ld.global.nc.u8 %r38, [%rd6];
    add.u64 %rd6, %rd8, %rd14; ld.global.nc.u16 %r22, [%rd6]; ld.global.nc.u16 %r23, [%rd6+2];
    add.u64 %rd6, %rd8, %rd11;
    ld.global.nc.u16 %r18, [%rd6];
    ld.global.nc.u16 %r19, [%rd6+2];
    ld.global.nc.u16 %r20, [%rd6+4];
    ld.global.nc.u16 %r21, [%rd6+6];
{zero}
{inner}
    and.b32 %r39, %r38, 15; shr.u32 %r40, %r38, 4; selp.u32 %r39, %r40, %r39, %p4;
    shl.b32 %r39, %r39, 1; or.b32 %r39, %r39, 1;
{flush}
    add.u64 %rd8, %rd8, 440;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 1024;
    add.u32 %r9, %r9, 4;
    bra BLK_LOOP;
RED:
{red}
DONE:
    ret;
}}
"#
    )
}
