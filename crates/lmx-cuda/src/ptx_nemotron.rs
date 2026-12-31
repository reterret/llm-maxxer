//! PTX for the Nemotron-H hybrid (Mamba-2 + attention + MoE) architecture.
//!
//! The quantized GEMVs read weights repacked at load time (see `nemotron::repack_q2_0` and
//! `repack_iq4_nl`): per row, one f16 scale per block (padded to 16 bytes), then the codes.

use lmx_core::KVALUES_IQ4NL;

/// Int8 input quantization per 32 elements. `info` holds `(f32 scale, f32 sum of the int8s)`.
const QUANT: &str = r#"
.visible .entry nm_quant(
    .param .u64 p_x,
    .param .u64 p_info,
    .param .u64 p_vals,
    .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .u32 %r<8>;
    .reg .s32 %s<3>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_info];
    ld.param.u64 %rd2, [p_vals];
    ld.param.u32 %r0, [p_cols];
    shr.u32 %r1, %r0, 5;
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r5, %r5, 8, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;
    shl.b32 %r6, %r5, 5;
    add.u32 %r6, %r6, %r3;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.f32 %f0, [%rd4];
    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff;  max.f32 %f1, %f1, %f2;
    div.rn.f32 %f3, %f1, 0f42FE0000;
    setp.gt.f32 %p1, %f1, 0f00000000;
    div.rn.f32 %f4, 0f42FE0000, %f1;
    selp.f32 %f4, %f4, 0f00000000, %p1;
    mul.f32 %f5, %f0, %f4;
    cvt.rni.s32.f32 %s0, %f5;
    max.s32 %s0, %s0, -127;
    min.s32 %s0, %s0, 127;
    cvt.u64.u32 %rd5, %r6;
    add.u64 %rd5, %rd2, %rd5;
    st.global.s8 [%rd5], %s0;
    shfl.sync.bfly.b32 %s1, %s0, 16, 31, 0xffffffff; add.s32 %s0, %s0, %s1;
    shfl.sync.bfly.b32 %s1, %s0, 8, 31, 0xffffffff;  add.s32 %s0, %s0, %s1;
    shfl.sync.bfly.b32 %s1, %s0, 4, 31, 0xffffffff;  add.s32 %s0, %s0, %s1;
    shfl.sync.bfly.b32 %s1, %s0, 2, 31, 0xffffffff;  add.s32 %s0, %s0, %s1;
    shfl.sync.bfly.b32 %s1, %s0, 1, 31, 0xffffffff;  add.s32 %s0, %s0, %s1;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra DONE;
    cvt.rn.f32.s32 %f6, %s0;
    mul.wide.u32 %rd6, %r5, 8;
    add.u64 %rd6, %rd1, %rd6;
    st.global.f32 [%rd6], %f3;
    st.global.f32 [%rd6+4], %f6;
DONE:
    ret;
}
"#;

/// Shared prologue of the repacked GEMVs: one warp per row, lane `l` takes the 32-element
/// units `l`, `l + 32`, ... Leaves `%rd4` = row start, `%rd5` = codes start, `%r6` = units.
/// `{log_block}` is log2 of the elements covered by one scale.
const GEMV_HEAD: &str = r#"
.visible .entry {name}(
    .param .u64 p_w,
    .param .u64 p_xs,
    .param .u64 p_xv,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .u32 %r<24>;
    .reg .s32 %s<4>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<8>;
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
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    shr.u32 %r6, %r1, 5;            // units per row
    shr.u32 %r7, %r1, {log_block};  // scales per row
    shl.b32 %r7, %r7, 1;
    add.u32 %r7, %r7, 15;
    and.b32 %r7, %r7, 0xfffffff0;   // scale bytes
    shr.u32 %r8, %r1, {log_code};   // code bytes
    add.u32 %r9, %r7, %r8;          // row bytes
    mul.wide.u32 %rd4, %r5, %r9;
    add.u64 %rd4, %rd0, %rd4;
    cvt.u64.u32 %rd5, %r7;
    add.u64 %rd5, %rd4, %rd5;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, %r3;              // unit
UNIT_LOOP:
    setp.ge.u32 %p1, %r10, %r6;
    @%p1 bra RED;
    // scale of the block holding this unit
    shr.u32 %r11, %r10, {unit_shift};
    mul.wide.u32 %rd6, %r11, 2;
    add.u64 %rd6, %rd4, %rd6;
    ld.global.nc.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    mul.wide.u32 %rd7, %r10, 8;
    add.u64 %rd7, %rd1, %rd7;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd7];   // input scale, input sum
    mul.wide.u32 %rd8, %r10, 32;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.v4.u32 {%r12, %r13, %r14, %r15}, [%rd8];
    ld.global.nc.v4.u32 {%r16, %r17, %r18, %r19}, [%rd8+16];
    mov.s32 %s0, 0;
"#;

const GEMV_TAIL: &str = r#"
    mul.f32 %f1, %f1, %f2;
    fma.rn.f32 %f0, %f1, %f4, %f0;
    add.u32 %r10, %r10, 32;
    bra UNIT_LOOP;
RED:
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f5;
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra DONE;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd3, %rd9;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}
"#;

/// Q2_0: 2-bit codes, value = code - 1. Unit `u` is 8 code bytes (two words of 16 elements).
/// Within a word, bit pair `f` of byte `k` holds element `4f + k`.
fn gemv_q2_0() -> String {
    let mut s = GEMV_HEAD.replace("{name}", "nm_gemv_q2_0").replace("{log_block}", "6").replace("{log_code}", "2").replace("{unit_shift}", "1");
    s.push_str("    mul.wide.u32 %rd10, %r10, 8;\n    add.u64 %rd10, %rd5, %rd10;\n");
    s.push_str("    ld.global.nc.v2.u32 {%r20, %r21}, [%rd10];\n");
    let x = ["%r12", "%r13", "%r14", "%r15", "%r16", "%r17", "%r18", "%r19"];
    for (w, code) in ["%r20", "%r21"].iter().enumerate() {
        for f in 0..4 {
            s.push_str(&format!(
                "    shr.u32 %r22, {code}, {};\n    and.b32 %r22, %r22, 0x03030303;\n    dp4a.u32.s32 %s0, %r22, {}, %s0;\n",
                2 * f,
                x[w * 4 + f]
            ));
        }
    }
    // sum((q - 1) x) = sum(q x) - sum(x)
    s.push_str("    cvt.rn.f32.s32 %f4, %s0;\n    sub.f32 %f4, %f4, %f3;\n");
    s.push_str(GEMV_TAIL);
    s
}

/// IQ4_NL: 4-bit codes into a 16-entry int8 table. Unit `u` is 16 code bytes, element `2m` in
/// the low nibble of byte `m` and `2m + 1` in the high one.
fn gemv_iq4_nl() -> String {
    let mut s = GEMV_HEAD.replace("{name}", "nm_gemv_iq4_nl").replace("{log_block}", "5").replace("{log_code}", "1").replace("{unit_shift}", "0");
    let table = |i: usize| u32::from_le_bytes([0, 1, 2, 3].map(|k| KVALUES_IQ4NL[i * 4 + k] as u8));
    s.push_str("    .reg .u32 %c<4>, %t<6>;\n");
    s.push_str("    mul.wide.u32 %rd10, %r10, 16;\n    add.u64 %rd10, %rd5, %rd10;\n");
    s.push_str("    ld.global.nc.v4.u32 {%c0, %c1, %c2, %c3}, [%rd10];\n");
    let x = ["%r12", "%r13", "%r14", "%r15", "%r16", "%r17", "%r18", "%r19"];
    for w in 0..4 {
        for half in 0..2 {
            let shift = half * 16;
            s.push_str(&format!("    shr.u32 %t0, %c{w}, {shift};\n"));
            // Selector nibbles pick among 8 bytes; bit 3 of each code chooses the table half.
            s.push_str("    and.b32 %t1, %t0, 0x7777;\n");
            s.push_str(&format!("    prmt.b32 %t2, 0x{:08x}, 0x{:08x}, %t1;\n", table(0), table(1)));
            s.push_str(&format!("    prmt.b32 %t3, 0x{:08x}, 0x{:08x}, %t1;\n", table(2), table(3)));
            s.push_str("    shr.u32 %t4, %t0, 1;\n    and.b32 %t4, %t4, 0x4444;\n");
            s.push_str("    prmt.b32 %t5, 0x00000000, 0xffffffff, %t4;\n");
            s.push_str("    lop3.b32 %t2, %t2, %t3, %t5, 0xD8;\n");
            s.push_str(&format!("    dp4a.s32.s32 %s0, %t2, {}, %s0;\n", x[w * 2 + half]));
        }
    }
    s.push_str("    cvt.rn.f32.s32 %f4, %s0;\n");
    s.push_str(GEMV_TAIL);
    s
}

pub(crate) fn gemv_sources() -> String {
    [QUANT.to_string(), gemv_q2_0(), gemv_iq4_nl()].concat()
}

/// The text of one `.entry` of a PTX source.
pub(crate) fn entry<'a>(source: &'a str, name: &str) -> Result<&'a str, String> {
    let start = source.find(&format!(".visible .entry {name}(")).ok_or_else(|| format!("kernel {name} not found"))?;
    let end = start + source[start..].find("\n}\n").ok_or("unterminated kernel")? + 3;
    Ok(&source[start..end])
}

/// Turn a GEMV entry into `<name>_many`, which runs several routed experts in one launch: every
/// `p_blocks` CTAs are one slot, whose weights are `ids[slot] * p_stride` bytes into the bank and
/// whose input and output buffers are `slot` steps along. No routed expert needs a host round trip.
pub(crate) fn many(source: &str, name: &str) -> Result<String, String> {
    let head = format!(".visible .entry {name}(");
    let body = entry(source, name)?;
    let params_end = body.find("\n) {").ok_or("kernel without parameter list")?;
    let (last_load, block) = ("ld.param.u64 %rd3, [p_y];", "mov.u32 %r5, %ctaid.x;");
    if !body.contains(last_load) || body.matches("%ctaid.x").count() != 1 || !body.contains(block) {
        return Err(format!("kernel {name} has an unexpected prologue"));
    }
    let mut offset = format!(
        "{last_load}
    .reg .u32 %ind<8>;
    .reg .u64 %indd<3>;
    ld.param.u32 %ind1, [p_blocks];
    ld.param.u32 %ind6, [p_group];
    mov.u32 %ind2, %ctaid.x;
    div.u32 %ind3, %ind2, %ind1;
    rem.u32 %ind0, %ind2, %ind1;
    ld.param.u64 %indd0, [p_ids];
    mul.wide.u32 %indd1, %ind3, 4;
    add.u64 %indd0, %indd0, %indd1;
    ld.global.u32 %ind4, [%indd0];
    ld.param.u64 %indd2, [p_stride];
    cvt.u64.u32 %indd1, %ind4;
    mul.lo.u64 %indd1, %indd1, %indd2;
    add.u64 %rd0, %rd0, %indd1;"
    );
    // `p_group` consecutive slots read the same input.
    offset.push_str("\n    div.u32 %ind7, %ind3, %ind6;");
    for (reg, param, index) in [("%rd1", "p_sstep", "%ind7"), ("%rd2", "p_vstep", "%ind7"), ("%rd3", "p_ystep", "%ind3")] {
        offset.push_str(&format!(
            "\n    ld.param.u32 %ind5, [{param}];\n    mul.wide.u32 %indd1, {index}, %ind5;\n    add.u64 {reg}, {reg}, %indd1;"
        ));
    }
    let code = body[params_end..].replace(last_load, &offset).replace(block, "mov.u32 %r5, %ind0;");
    Ok(format!(
        ".visible .entry {name}_many({},\n    .param .u64 p_ids,\n    .param .u64 p_stride,\n    .param .u32 p_blocks,\n    .param .u32 p_group,\n    .param .u32 p_sstep,\n    .param .u32 p_vstep,\n    .param .u32 p_ystep{code}",
        &body[head.len()..params_end],
    ))
}

/// Mamba-2 state update for `p_batch` tokens in order: one CTA per head (64), 4 threads per inner
/// channel of the head (64), each holding 32 of its 128 states in registers for the whole batch.
/// A `conv` row is x (4096) | B (8 groups x 128) | C (8 groups x 128); `dt` and `z` rows share
/// the stride of the projection that wrote them.
pub(crate) fn mamba_ssm() -> String {
    let mut s = String::from(
        r#"
.visible .entry nm_mamba_ssm(
    .param .u64 p_conv,
    .param .u64 p_dt,
    .param .u64 p_dtbias,
    .param .u64 p_a,
    .param .u64 p_d,
    .param .u64 p_z,
    .param .u64 p_state,
    .param .u64 p_y,
    .param .u32 p_batch,
    .param .u32 p_conv_stride,
    .param .u32 p_in_stride,
    .param .u32 p_y_stride
) {
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<24>, %st<32>, %b<4>, %c<4>;
    ld.param.u64 %rd0, [p_conv];
    ld.param.u64 %rd1, [p_dt];
    ld.param.u64 %rd2, [p_dtbias];
    ld.param.u64 %rd3, [p_a];
    ld.param.u64 %rd4, [p_d];
    ld.param.u64 %rd5, [p_z];
    ld.param.u64 %rd6, [p_state];
    ld.param.u64 %rd7, [p_y];
    ld.param.u32 %r7, [p_batch];
    ld.param.u32 %r8, [p_conv_stride];
    ld.param.u32 %r9, [p_in_stride];
    ld.param.u32 %r10, [p_y_stride];
    mov.u32 %r0, %ctaid.x;              // head
    mov.u32 %r1, %tid.x;
    and.b32 %r5, %r1, 3;                // which quarter of the states
    shr.u32 %r1, %r1, 2;                // channel within the head
    shl.b32 %r2, %r0, 6;
    add.u32 %r2, %r2, %r1;              // channel
    mul.wide.u32 %rd8, %r0, 4;
    add.u64 %rd1, %rd1, %rd8;           // dt of this head
    add.u64 %rd9, %rd2, %rd8;
    ld.global.nc.f32 %f1, [%rd9];       // dt bias
    add.u64 %rd9, %rd3, %rd8;
    ld.global.nc.f32 %f2, [%rd9];       // A
    add.u64 %rd9, %rd4, %rd8;
    ld.global.nc.f32 %f3, [%rd9];       // D
    mul.wide.u32 %rd10, %r2, 4;
    add.u64 %rd11, %rd0, %rd10;         // x
    add.u64 %rd5, %rd5, %rd10;          // z
    add.u64 %rd7, %rd7, %rd10;          // y
    shr.u32 %r3, %r0, 3;                // group
    shl.b32 %r3, %r3, 7;
    shl.b32 %r4, %r5, 5;
    add.u32 %r3, %r3, %r4;              // group * 128 + quarter * 32
    mul.wide.u32 %rd12, %r3, 4;
    add.u64 %rd13, %rd0, %rd12;
    add.u64 %rd13, %rd13, 16384;        // B
    add.u64 %rd14, %rd13, 4096;         // C
    shl.b32 %r4, %r2, 7;
    shl.b32 %r6, %r5, 5;
    add.u32 %r4, %r4, %r6;
    mul.wide.u32 %rd15, %r4, 4;
    add.u64 %rd15, %rd6, %rd15;         // state
    mul.wide.u32 %rd16, %r8, 4;
    mul.wide.u32 %rd17, %r9, 4;
    mul.wide.u32 %rd18, %r10, 4;
"#,
    );
    let states = |k: usize| format!("{{%st{}, %st{}, %st{}, %st{}}}", 4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3);
    for k in 0..8 {
        s.push_str(&format!("    ld.global.v4.f32 {}, [%rd15+{}];\n", states(k), 16 * k));
    }
    s.push_str(
        r#"    mov.u32 %r11, 0;
TOKEN:
    setp.ge.u32 %p0, %r11, %r7;
    @%p0 bra SAVE;
    ld.global.f32 %f0, [%rd1];
    add.f32 %f0, %f0, %f1;              // dt before softplus
    mul.f32 %f4, %f0, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f4;            // e = exp(dt)
    // ln(1 + e): a series for small e, where 1 + e would lose precision.
    mul.f32 %f5, %f4, 0fBE800000;
    add.f32 %f5, %f5, 0f3EAAAAAB;
    mul.f32 %f5, %f5, %f4;
    add.f32 %f5, %f5, 0fBF000000;
    mul.f32 %f5, %f5, %f4;
    add.f32 %f5, %f5, 0f3F800000;
    mul.f32 %f5, %f5, %f4;
    add.f32 %f6, %f4, 0f3F800000;
    lg2.approx.f32 %f6, %f6;
    mul.f32 %f6, %f6, 0f3F317218;
    setp.lt.f32 %p1, %f4, 0f3DCCCCCD;
    selp.f32 %f5, %f5, %f6, %p1;
    setp.gt.f32 %p2, %f0, 0f41A00000;
    selp.f32 %f5, %f0, %f5, %p2;        // dt
    mul.f32 %f7, %f2, %f5;
    mul.f32 %f7, %f7, 0f3FB8AA3B;
    ex2.approx.f32 %f7, %f7;            // dA
    ld.global.f32 %f8, [%rd11];         // x
    mul.f32 %f9, %f8, %f5;              // x * dt
    mov.f32 %f10, 0f00000000;           // y
"#,
    );
    for k in 0..8 {
        s.push_str(&format!("    ld.global.v4.f32 {{%b0, %b1, %b2, %b3}}, [%rd13+{}];\n", 16 * k));
        s.push_str(&format!("    ld.global.v4.f32 {{%c0, %c1, %c2, %c3}}, [%rd14+{}];\n", 16 * k));
        for j in 0..4 {
            let st = 4 * k + j;
            s.push_str(&format!("    mul.f32 %b{j}, %b{j}, %f9;\n    fma.rn.f32 %st{st}, %st{st}, %f7, %b{j};\n    fma.rn.f32 %f10, %st{st}, %c{j}, %f10;\n"));
        }
    }
    s.push_str(
        r#"    shfl.sync.bfly.b32 %f11, %f10, 1, 31, 0xffffffff; add.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 2, 31, 0xffffffff; add.f32 %f10, %f10, %f11;
    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra NEXT;
    fma.rn.f32 %f10, %f8, %f3, %f10;
    ld.global.f32 %f12, [%rd5];         // gate z
    mul.f32 %f13, %f12, 0fBFB8AA3B;
    ex2.approx.f32 %f13, %f13;
    add.f32 %f13, %f13, 0f3F800000;
    div.rn.f32 %f13, %f12, %f13;
    mul.f32 %f10, %f10, %f13;
    st.global.f32 [%rd7], %f10;
NEXT:
    add.u64 %rd1, %rd1, %rd17;
    add.u64 %rd5, %rd5, %rd17;
    add.u64 %rd11, %rd11, %rd16;
    add.u64 %rd13, %rd13, %rd16;
    add.u64 %rd14, %rd14, %rd16;
    add.u64 %rd7, %rd7, %rd18;
    add.u32 %r11, %r11, 1;
    bra TOKEN;
SAVE:
"#,
    );
    for k in 0..8 {
        s.push_str(&format!("    st.global.v4.f32 [%rd15+{}], {};\n", 16 * k, states(k)));
    }
    s.push_str("    ret;\n}\n");
    s
}

/// Normalization, routing, expert mixing and Mamba-2.
pub(crate) const OPS: &str = r#"
.visible .entry nm_norm(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .u32 p_x_stride,
    .param .u32 p_out_stride,
    .param .f32 p_eps
) {
    // RMSNorm, one CTA per row; rows of `x` and `out` have their own strides.
    .shared .align 4 .f32 s_sum[8];
    .shared .align 4 .f32 s_scale;
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u32 %r0, [p_n];
    ld.param.u32 %r1, [p_x_stride];
    ld.param.u32 %r2, [p_out_stride];
    ld.param.f32 %f0, [p_eps];
    mov.u32 %r3, %ctaid.x;
    mul.lo.u32 %r4, %r3, %r1;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd1, %rd1, %rd3;
    mul.lo.u32 %r4, %r3, %r2;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd0, %rd0, %rd3;
    mov.u32 %r5, %tid.x;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r6, %r5;
SQUARES:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra REDUCE;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.f32 %f2, [%rd4];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r6, %r6, 256;
    bra SQUARES;
REDUCE:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff;  add.f32 %f1, %f1, %f3;
    and.b32 %r7, %r5, 31;
    setp.eq.u32 %p1, %r7, 0;
    @!%p1 bra B1;
    shr.u32 %r8, %r5, 5;
    shl.b32 %r8, %r8, 2;
    mov.u32 %r9, s_sum;
    add.u32 %r9, %r9, %r8;
    st.shared.f32 [%r9], %f1;
B1:
    bar.sync 0;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra B2;
    ld.shared.f32 %f4, [s_sum];
    ld.shared.f32 %f5, [s_sum+4];  add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [s_sum+8];  add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [s_sum+12]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [s_sum+16]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [s_sum+20]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [s_sum+24]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [s_sum+28]; add.f32 %f4, %f4, %f5;
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f4, %f4, %f6;
    add.f32 %f4, %f4, %f0;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f4, 0f3F800000, %f4;
    st.shared.f32 [s_scale], %f4;
B2:
    bar.sync 0;
    ld.shared.f32 %f4, [s_scale];
    mov.u32 %r6, %r5;
SCALE:
    setp.ge.u32 %p3, %r6, %r0;
    @%p3 bra DONE;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd0, %rd4;
    ld.global.f32 %f2, [%rd5];
    ld.global.nc.f32 %f7, [%rd6];
    mul.f32 %f2, %f2, %f4;
    mul.f32 %f2, %f2, %f7;
    st.global.f32 [%rd7], %f2;
    add.u32 %r6, %r6, 256;
    bra SCALE;
DONE:
    ret;
}

.visible .entry nm_gate(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_cols,
    .param .u32 p_x_stride
) {
    // y[t] = W x[t] for the 128 x cols F32 router: one warp per expert, one CTA per 8 experts
    // of a token, 4 weights per lane.
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<12>;
    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_cols];
    ld.param.u32 %r1, [p_x_stride];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    shr.u32 %r4, %r2, 5;
    mov.u32 %r5, %ctaid.x;
    shr.u32 %r6, %r5, 4;                // token
    and.b32 %r5, %r5, 15;
    mad.lo.u32 %r5, %r5, 8, %r4;        // expert
    mul.lo.u32 %r7, %r6, %r1;
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd1, %rd1, %rd3;
    mul.lo.u32 %r8, %r5, %r0;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd0, %rd0, %rd3;
    mov.f32 %f0, 0f00000000;
    shl.b32 %r9, %r3, 2;
LOOP:
    setp.ge.u32 %p0, %r9, %r0;
    @%p0 bra RED;
    mul.wide.u32 %rd4, %r9, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd5];
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd6];
    fma.rn.f32 %f0, %f1, %f5, %f0;
    fma.rn.f32 %f0, %f2, %f6, %f0;
    fma.rn.f32 %f0, %f3, %f7, %f0;
    fma.rn.f32 %f0, %f4, %f8, %f0;
    add.u32 %r9, %r9, 128;
    bra LOOP;
RED:
    shfl.sync.bfly.b32 %f9, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 8, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 4, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 2, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 1, 31, 0xffffffff;  add.f32 %f0, %f0, %f9;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra DONE;
    mad.lo.u32 %r10, %r6, 128, %r5;
    mul.wide.u32 %rd7, %r10, 4;
    add.u64 %rd7, %rd2, %rd7;
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}

.visible .entry nm_relu_sqr(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u32 p_n,
    .param .u32 p_x_stride,
    .param .u32 p_out_stride
) {
    // relu(x)^2 of the first `p_n` elements of each row; rows of `x` and `out` may differ in stride.
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u32 %r0, [p_n];
    ld.param.u32 %r1, [p_x_stride];
    ld.param.u32 %r2, [p_out_stride];
    add.u32 %r3, %r0, 255;
    shr.u32 %r3, %r3, 8;                // blocks per row
    mov.u32 %r4, %ctaid.x;
    div.u32 %r5, %r4, %r3;              // row
    rem.u32 %r4, %r4, %r3;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r6, %r4, 256, %r6;
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra DONE;
    mad.lo.u32 %r7, %r5, %r1, %r6;
    mul.wide.u32 %rd2, %r7, 4;
    add.u64 %rd2, %rd1, %rd2;
    ld.global.f32 %f0, [%rd2];
    max.f32 %f0, %f0, 0f00000000;
    mul.f32 %f0, %f0, %f0;
    mad.lo.u32 %r8, %r5, %r2, %r6;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd3, %rd0, %rd3;
    st.global.f32 [%rd3], %f0;
DONE:
    ret;
}

.visible .entry nm_route(
    .param .u64 p_logits,
    .param .u64 p_bias,
    .param .u64 p_ids,
    .param .u64 p_weights
) {
    // 128 threads, one per expert: top 6 of sigmoid(logit) + bias, weighted by sigmoid(logit).
    .shared .align 4 .f32 s_score[128];
    .shared .align 4 .f32 s_top[6];
    .reg .pred %p<6>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u64 %rd3, [p_weights];
    mov.u32 %r7, %ctaid.x;              // token
    mul.wide.u32 %rd4, %r7, 512;
    add.u64 %rd0, %rd0, %rd4;
    mul.wide.u32 %rd4, %r7, 24;
    add.u64 %rd2, %rd2, %rd4;
    add.u64 %rd3, %rd3, %rd4;
    mov.u32 %r0, %tid.x;
    mul.wide.u32 %rd4, %r0, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f0, [%rd5];
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    mul.f32 %f2, %f0, 0fBFB8AA3B;      // -x * log2(e)
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    div.rn.f32 %f2, 0f3F800000, %f2;   // probability
    add.f32 %f3, %f2, %f1;             // selection score
    shl.b32 %r1, %r0, 2;
    mov.u32 %r2, s_score;
    add.u32 %r2, %r2, %r1;
    st.shared.f32 [%r2], %f3;
    bar.sync 0;
    mov.u32 %r3, 0;                    // rank
    mov.u32 %r4, 0;
SCAN:
    setp.ge.u32 %p0, %r4, 128;
    @%p0 bra RANKED;
    shl.b32 %r5, %r4, 2;
    mov.u32 %r6, s_score;
    add.u32 %r6, %r6, %r5;
    ld.shared.f32 %f4, [%r6];
    setp.gt.f32 %p1, %f4, %f3;
    setp.eq.f32 %p2, %f4, %f3;
    setp.lt.u32 %p3, %r4, %r0;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    @%p1 add.u32 %r3, %r3, 1;
    add.u32 %r4, %r4, 1;
    bra SCAN;
RANKED:
    setp.lt.u32 %p4, %r3, 6;
    @!%p4 bra WAIT;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd2, %rd4;
    st.global.u32 [%rd5], %r0;
    shl.b32 %r5, %r3, 2;
    mov.u32 %r6, s_top;
    add.u32 %r6, %r6, %r5;
    st.shared.f32 [%r6], %f2;
WAIT:
    bar.sync 0;
    @!%p4 bra DONE;
    ld.shared.f32 %f4, [s_top];
    ld.shared.f32 %f5, [s_top+4];  add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [s_top+8];  add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [s_top+12]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [s_top+16]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [s_top+20]; add.f32 %f4, %f4, %f5;
    max.f32 %f4, %f4, 0f387FDA40;      // 6.1e-5
    div.rn.f32 %f6, %f2, %f4;
    mul.f32 %f6, %f6, 0f40200000;      // route scale 2.5
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd3, %rd4;
    st.global.f32 [%rd5], %f6;
DONE:
    ret;
}

.visible .entry nm_combine(
    .param .u64 p_x,
    .param .u64 p_shared,
    .param .u64 p_down,
    .param .u64 p_weights,
    .param .u32 p_n
) {
    // For each token t: x[t][i] += shared[t][i] + sum_e weight[t][e] * down[t][e][i]
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<6>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_shared];
    ld.param.u64 %rd2, [p_down];
    ld.param.u64 %rd3, [p_weights];
    ld.param.u32 %r0, [p_n];
    add.u32 %r5, %r0, 255;
    shr.u32 %r5, %r5, 8;                // blocks per token
    mov.u32 %r3, %ctaid.x;
    div.u32 %r6, %r3, %r5;              // token
    rem.u32 %r3, %r3, %r5;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r2, %r3, 256, %r2;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra DONE;
    mad.lo.u32 %r7, %r6, %r0, %r2;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    mul.lo.u32 %r8, %r6, %r0;
    mul.lo.u32 %r8, %r8, 6;
    add.u32 %r8, %r8, %r2;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd7, %rd2, %rd7;
    mul.wide.u32 %rd10, %r6, 24;
    add.u64 %rd3, %rd3, %rd10;
    ld.global.f32 %f0, [%rd5];
    ld.global.f32 %f1, [%rd6];
    add.f32 %f0, %f0, %f1;
    mul.wide.u32 %rd8, %r0, 4;
    mov.u32 %r4, 0;
MIX:
    setp.ge.u32 %p1, %r4, 6;
    @%p1 bra STORE;
    ld.global.f32 %f1, [%rd7];
    mul.wide.u32 %rd9, %r4, 4;
    add.u64 %rd9, %rd3, %rd9;
    ld.global.f32 %f2, [%rd9];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u64 %rd7, %rd7, %rd8;
    add.u32 %r4, %r4, 1;
    bra MIX;
STORE:
    st.global.f32 [%rd5], %f0;
DONE:
    ret;
}

.visible .entry nm_mamba_conv(
    .param .u64 p_x,
    .param .u64 p_hist,
    .param .u64 p_w,
    .param .u64 p_bias,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .u32 p_batch,
    .param .u32 p_x_stride
) {
    // Depthwise causal 4-tap convolution then SiLU over `p_batch` tokens in order.
    // `hist` holds the 3 previous inputs; `out` rows are `p_n` long.
    .reg .pred %p<3>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<14>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_hist];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_bias];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0, [p_n];
    ld.param.u32 %r3, [p_batch];
    ld.param.u32 %r4, [p_x_stride];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mad.lo.u32 %r1, %r2, 256, %r1;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd5, %r1, 4;
    mul.wide.u32 %rd6, %r0, 4;
    add.u64 %rd7, %rd1, %rd5;       // h0
    add.u64 %rd8, %rd7, %rd6;       // h1
    add.u64 %rd9, %rd8, %rd6;       // h2
    add.u64 %rd10, %rd0, %rd5;
    mul.wide.u32 %rd12, %r4, 4;
    ld.global.f32 %f0, [%rd7];
    ld.global.f32 %f1, [%rd8];
    ld.global.f32 %f2, [%rd9];
    mul.wide.u32 %rd11, %r1, 16;
    add.u64 %rd11, %rd2, %rd11;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd11];
    add.u64 %rd11, %rd3, %rd5;
    ld.global.nc.f32 %f10, [%rd11];
    add.u64 %rd13, %rd4, %rd5;
    mov.u32 %r5, 0;
TOKEN:
    setp.ge.u32 %p1, %r5, %r3;
    @%p1 bra SAVE;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f8, %f0, %f4, %f10;
    fma.rn.f32 %f8, %f1, %f5, %f8;
    fma.rn.f32 %f8, %f2, %f6, %f8;
    fma.rn.f32 %f8, %f3, %f7, %f8;
    mul.f32 %f9, %f8, 0fBFB8AA3B;
    ex2.approx.f32 %f9, %f9;
    add.f32 %f9, %f9, 0f3F800000;
    div.rn.f32 %f9, %f8, %f9;
    st.global.f32 [%rd13], %f9;
    mov.f32 %f0, %f1;
    mov.f32 %f1, %f2;
    mov.f32 %f2, %f3;
    add.u64 %rd10, %rd10, %rd12;
    add.u64 %rd13, %rd13, %rd6;
    add.u32 %r5, %r5, 1;
    bra TOKEN;
SAVE:
    st.global.f32 [%rd7], %f0;
    st.global.f32 [%rd8], %f1;
    st.global.f32 [%rd9], %f2;
DONE:
    ret;
}

.visible .entry nm_group_norm(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .f32 p_eps
) {
    // One CTA of 256 threads per group of 512, each group normalized on its own.
    .shared .align 4 .f32 s_sum[8];
    .shared .align 4 .f32 s_scale;
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.f32 %f0, [p_eps];
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;              // 8 groups per token
    shl.b32 %r2, %r1, 9;
    add.u32 %r2, %r2, %r0;
    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd4+1024];
    mul.f32 %f3, %f1, %f1;
    fma.rn.f32 %f3, %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 8, 31, 0xffffffff;  add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 4, 31, 0xffffffff;  add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 2, 31, 0xffffffff;  add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, 0xffffffff;  add.f32 %f3, %f3, %f4;
    and.b32 %r3, %r0, 31;
    setp.eq.u32 %p0, %r3, 0;
    @!%p0 bra B1;
    shr.u32 %r4, %r0, 5;
    shl.b32 %r4, %r4, 2;
    mov.u32 %r5, s_sum;
    add.u32 %r5, %r5, %r4;
    st.shared.f32 [%r5], %f3;
B1:
    bar.sync 0;
    setp.eq.u32 %p1, %r0, 0;
    @!%p1 bra B2;
    ld.shared.f32 %f5, [s_sum];
    ld.shared.f32 %f6, [s_sum+4];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [s_sum+8];  add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [s_sum+12]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [s_sum+16]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [s_sum+20]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [s_sum+24]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [s_sum+28]; add.f32 %f5, %f5, %f6;
    mul.f32 %f5, %f5, 0f3B000000;   // / 512
    add.f32 %f5, %f5, %f0;
    sqrt.rn.f32 %f5, %f5;
    div.rn.f32 %f5, 0f3F800000, %f5;
    st.shared.f32 [s_scale], %f5;
B2:
    bar.sync 0;
    ld.shared.f32 %f5, [s_scale];
    and.b32 %r6, %r1, 7;
    shl.b32 %r6, %r6, 9;
    add.u32 %r6, %r6, %r0;
    mul.wide.u32 %rd5, %r6, 4;          // the weights repeat every token
    add.u64 %rd5, %rd2, %rd5;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.nc.f32 %f7, [%rd5];
    ld.global.nc.f32 %f8, [%rd5+1024];
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f1, %f1, %f7;
    mul.f32 %f2, %f2, %f5;
    mul.f32 %f2, %f2, %f8;
    st.global.f32 [%rd6], %f1;
    st.global.f32 [%rd6+1024], %f2;
    ret;
}
"#;
