//! Clean-room Blackwell `sm_120` (and `sm_80`/`sm_89`/`sm_90`) INT8 Tensor Core MMQ kernels!
//! Uses `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (zero `nvcc`, 4x higher peak than `dp4a`!).
//!
//! Tile geometry:
//! - CTA = 128 threads (4 warps), `M_CTA = 64` rows (16 rows/warp), per-quant tuned `N_CTA`:
//!   - `N_CTA = 16` (`2` tiles) for fast-unpack `Q4_K`/`Q5_K`/`Q8_0` (lowest regs, max `sm_120` occupancy)
//!   - `N_CTA = 32` (`4` tiles) for balanced `Q6_K`/`Q2_K`/`Q4_0`/`IQ4_XS`/`IQ2_XXS`/`IQ3_XXS`/`IQ3_S`
//!   - `N_CTA = 64` (`8` tiles) for LUT-heavy `IQ2_XS`/`IQ2_S` (cuts weight unpack & grid lookups in half)
//! - Exact `K = 32` matches GGUF `Q8_32` / `Q8_0` / `Q4_0` / `Q4_K` / `Q5_K` / `Q6_K` / `Q2_K` / `IQ*` sub-blocks!
//! - Register-only `dp4a` `x_sum` keeps regs compact (`44–92r`) with zero extra global bandwidth.

pub fn n_cta_for(qt: lmx_core::QuantType) -> u32 {
    use lmx_core::QuantType;
    match qt {
        QuantType::Q4_K | QuantType::Q5_K | QuantType::Q8_0 => 16,
        QuantType::IQ2_XS | QuantType::IQ2_S => 64,
        _ => 32,
    }
}

pub fn build_ptx_mma_all() -> String {
    let mut s = String::with_capacity(96 * 1024);
    s.push_str(&ptx_mmq_q8_0(2));
    s.push_str(&ptx_mmq_q4_0(4));
    s.push_str(&ptx_mmq_q4k_q5k("mmq_q4_k_tc", false, 2));
    s.push_str(&ptx_mmq_q4k_q5k("mmq_q5_k_tc", true, 2));
    s.push_str(&ptx_mmq_q6_k(4));
    s.push_str(&ptx_mmq_q2_k(4));
    s.push_str(&ptx_mmq_iq4_xs(4));
    s.push_str(&ptx_mmq_iq2_xxs(4));
    s.push_str(&ptx_mmq_iq2_xs(8));
    s.push_str(&ptx_mmq_iq2_s(8));
    s.push_str(&ptx_mmq_iq3_xxs(4));
    s.push_str(&ptx_mmq_iq3_s(4));
    s
}

fn swar_sign(v: &str, nib: &str, tmp: &str, mask: &str) -> String {
    format!(
        "mul.lo.u32 {tmp}, {nib}, 0x00204081; and.b32 {tmp}, {tmp}, 0x01010101; mul.lo.u32 {mask}, {tmp}, 255; xor.b32 {v}, {v}, {mask}; add.u32 {v}, {v}, {tmp};"
    )
}

/// Common CTA/warp/row/tile setup for `M_CTA=64` (4 warps x 16 rows), `N_CTA=32`.
/// Sets:
/// - `%r_gid = lane >> 2` (0..7), `%r_tid = lane & 3` (0..3), `%r_warp = tid >> 5` (0..3)
/// - `%r_row0 = ctaid.y * 64 + warp * 16`, `%r_ra = min(row0 + gid, rows - 1)`, `%r_rb = min(row0 + gid + 8, rows - 1)`
/// - `%r_b0 = ctaid.x * 32`, `%r_tb = min(32, batch - b0)` (1..32)
/// - `%rd_xss = (cols >> 5) * 4`, `%rd_xvs = cols`
/// - `%rd_xs0 = p_xs + b0 * xss`, `%rd_xv0 = p_xv + b0 * xvs`
/// - `%r_even_src = tid * 8`, `%r_odd_src = tid * 8 + 4` (for broadcasting `xs` & `x_sum` from lane `tok*4`)
fn mma_header(row_bytes_expr: &str, n_tiles: usize) -> String {
    let n_cta = n_tiles * 8;
    let shl_b0 = match n_tiles {
        2 => 4,
        4 => 5,
        8 => 6,
        _ => unreachable!(),
    };
    let mut fa_init = String::new();
    for i in 0..n_tiles * 4 {
        fa_init.push_str(&format!("    mov.f32 %fa{i}, 0f00000000;"));
        if i % 4 == 3 {
            fa_init.push('\n');
        }
    }
    format!(
        r#"    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_xs, [p_xs];
    ld.param.u64 %rd_xv, [p_xv];
    ld.param.u64 %rd_y, [p_y];
    ld.param.u32 %r_rows, [p_rows];
    ld.param.u32 %r_cols, [p_cols];
    ld.param.u32 %r_batch, [p_batch];
    mov.u32 %r_ltid, %tid.x;
    and.b32 %r_lane, %r_ltid, 31;
    shr.u32 %r_warp, %r_ltid, 5;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tid, %r_lane, 3;
    mov.u32 %r_row0, %ctaid.y;
    shl.b32 %r_row0, %r_row0, 6;
    shl.b32 %r_t0, %r_warp, 4;
    add.u32 %r_row0, %r_row0, %r_t0;
    mov.u32 %r_b0, %ctaid.x;
    shl.b32 %r_b0, %r_b0, {shl_b0};
    setp.ge.u32 %p0, %r_row0, %r_rows;
    @%p0 bra DONE;
    setp.ge.u32 %p0, %r_b0, %r_batch;
    @%p0 bra DONE;
    sub.u32 %r_tb, %r_batch, %r_b0;
    min.u32 %r_tb, %r_tb, {n_cta};
    sub.u32 %r_rmax, %r_rows, 1;
    add.u32 %r_ra, %r_row0, %r_gid;
    add.u32 %r_rb, %r_ra, 8;
    min.u32 %r_ra_s, %r_ra, %r_rmax;
    min.u32 %r_rb_s, %r_rb, %r_rmax;
    shr.u32 %r_nb32, %r_cols, 5;
    mul.wide.u32 %rd_xss, %r_nb32, 4;
    cvt.u64.u32 %rd_xvs, %r_cols;
    cvt.u64.u32 %rd_t0, %r_b0;
    mad.lo.u64 %rd_xs, %rd_t0, %rd_xss, %rd_xs;
    mad.lo.u64 %rd_xv, %rd_t0, %rd_xvs, %rd_xv;
    cvt.u64.u32 %rd_t0, %r_gid;
    mad.lo.u64 %rd_xs, %rd_t0, %rd_xss, %rd_xs;
    mad.lo.u64 %rd_xv, %rd_t0, %rd_xvs, %rd_xv;
    mov.u32 %r_ev_src, 0;
    shl.b32 %r_ev_src, %r_tid, 3;
    add.u32 %r_od_src, %r_ev_src, 4;
    mov.u32 %r_zero, 0;
    mov.s32 %s_zero, 0;
{row_bytes_expr}
    mul.wide.u32 %rd_t0, %r_ra_s, %r_rb_bytes; add.u64 %rd_wa, %rd_w, %rd_t0;
    mul.wide.u32 %rd_t0, %r_rb_s, %r_rb_bytes; add.u64 %rd_wb, %rd_w, %rd_t0;
{fa_init}"#
    )
}

fn mma_common_decls(n_tiles: usize, use_xsum: bool) -> String {
    let fa_n = n_tiles * 4;
    let sx_decl = if use_xsum {
        "\n    .reg .s32 %sx0, %sx1, %sx_e, %sx_o;"
    } else {
        ""
    };
    format!(
        r#"    .reg .pred %p<6>;
    .reg .u32 %r_rows, %r_cols, %r_batch, %r_ltid, %r_lane, %r_warp, %r_gid, %r_tid;
    .reg .u32 %r_row0, %r_b0, %r_tb, %r_rmax, %r_ra, %r_rb, %r_ra_s, %r_rb_s;
    .reg .u32 %r_nb32, %r_rb_bytes, %r_ev_src, %r_od_src, %r_k, %r_nblk, %r_tok, %r_zero;
    .reg .u32 %r_t0, %r_t1, %r_t2, %r_t3, %r_t4, %r_t5, %r_t6, %r_t7;
    .reg .u32 %a0, %a1, %a2, %a3, %b0, %b1;
    .reg .s32 %d0, %d1, %d2, %d3, %rs_t, %s_zero;
    .reg .u64 %rd_w, %rd_xs, %rd_xv, %rd_y, %rd_xss, %rd_xvs, %rd_wa, %rd_wb, %rd_xt, %rd_st, %rd_t0, %rd_t1, %rd_o;
    .reg .f32 %fa<{fa_n}>, %fda, %fdb, %fma, %fmb, %fxs, %fxs_e, %fxs_o, %ft0, %ft1, %ft2, %ft3;
    .reg .b16 %h0, %h1, %h2, %h3;{sx_decl}"#
    )
}

fn emit_mma_n(xs_off: u32, xv_off: u32, mode: u32, n_tiles: usize, tag: &str) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "    add.u64 %rd_st, %rd_xs, {xs_off};\n    add.u64 %rd_xt, %rd_xv, {xv_off};\n"
    ));
    for n in 0..n_tiles {
        let nb = n * 8;
        let f0 = n * 4;
        let f1 = n * 4 + 1;
        let f2 = n * 4 + 2;
        let f3 = n * 4 + 3;
        if n > 0 {
            s.push_str(&format!(
                "    setp.lt.u32 %p1, {nb}, %r_tb; @!%p1 bra END_{tag};\n"
            ));
        }
        s.push_str(&format!(
            "    add.u32 %r_tok, %r_gid, {nb};\n    setp.lt.u32 %p2, %r_tok, %r_tb;\n    mov.u32 %b0, 0; mov.u32 %b1, 0; mov.f32 %fxs, 0f00000000;\n"
        ));
        s.push_str("    @%p2 ld.global.nc.u32 %b0, [%rd_xt];\n");
        s.push_str("    @%p2 ld.global.nc.u32 %b1, [%rd_xt+16];\n");
        s.push_str("    @%p2 ld.global.nc.f32 %fxs, [%rd_st];\n");
        s.push_str("    shfl.sync.idx.b32 %fxs_e, %fxs, %r_ev_src, 31, 0xffffffff;\n");
        s.push_str("    shfl.sync.idx.b32 %fxs_o, %fxs, %r_od_src, 31, 0xffffffff;\n");
        s.push_str("    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d0,%d1,%d2,%d3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s_zero,%s_zero,%s_zero,%s_zero};\n");
        match mode {
            0 => {
                s.push_str(&format!(
                    r#"    mul.f32 %ft0, %fda, %fxs_e; mul.f32 %ft1, %fda, %fxs_o;
    mul.f32 %ft2, %fdb, %fxs_e; mul.f32 %ft3, %fdb, %fxs_o;
    cvt.rn.f32.s32 %fxs, %d0; fma.rn.f32 %fa{f0}, %fxs, %ft0, %fa{f0};
    cvt.rn.f32.s32 %fxs, %d1; fma.rn.f32 %fa{f1}, %fxs, %ft1, %fa{f1};
    cvt.rn.f32.s32 %fxs, %d2; fma.rn.f32 %fa{f2}, %fxs, %ft2, %fa{f2};
    cvt.rn.f32.s32 %fxs, %d3; fma.rn.f32 %fa{f3}, %fxs, %ft3, %fa{f3};
"#
                ));
            }
            1 => {
                s.push_str(&format!(
                    r#"    dp4a.s32.s32 %sx0, 0x01010101, %b0, 0;
    dp4a.s32.s32 %sx0, 0x01010101, %b1, %sx0;
    shfl.sync.bfly.b32 %rs_t, %sx0, 1, 31, 0xffffffff; add.s32 %sx0, %sx0, %rs_t;
    shfl.sync.bfly.b32 %rs_t, %sx0, 2, 31, 0xffffffff; add.s32 %sx0, %sx0, %rs_t;
    shfl.sync.idx.b32 %sx_e, %sx0, %r_ev_src, 31, 0xffffffff;
    shfl.sync.idx.b32 %sx_o, %sx0, %r_od_src, 31, 0xffffffff;
    cvt.rn.f32.s32 %ft0, %d0; mul.f32 %ft0, %ft0, %fda; cvt.rn.f32.s32 %fxs, %sx_e; fma.rn.f32 %ft0, %fxs, %fma, %ft0; fma.rn.f32 %fa{f0}, %ft0, %fxs_e, %fa{f0};
    cvt.rn.f32.s32 %ft1, %d1; mul.f32 %ft1, %ft1, %fda; cvt.rn.f32.s32 %fxs, %sx_o; fma.rn.f32 %ft1, %fxs, %fma, %ft1; fma.rn.f32 %fa{f1}, %ft1, %fxs_o, %fa{f1};
    cvt.rn.f32.s32 %ft2, %d2; mul.f32 %ft2, %ft2, %fdb; cvt.rn.f32.s32 %fxs, %sx_e; fma.rn.f32 %ft2, %fxs, %fmb, %ft2; fma.rn.f32 %fa{f2}, %ft2, %fxs_e, %fa{f2};
    cvt.rn.f32.s32 %ft3, %d3; mul.f32 %ft3, %ft3, %fdb; cvt.rn.f32.s32 %fxs, %sx_o; fma.rn.f32 %ft3, %fxs, %fmb, %ft3; fma.rn.f32 %fa{f3}, %ft3, %fxs_o, %fa{f3};
"#
                ));
            }
            _ => {
                s.push_str(&format!(
                    r#"    dp4a.s32.s32 %sx0, 0x01010101, %b0, 0;
    dp4a.s32.s32 %sx0, 0x01010101, %b1, %sx0;
    shfl.sync.bfly.b32 %rs_t, %sx0, 1, 31, 0xffffffff; add.s32 %sx0, %sx0, %rs_t;
    shfl.sync.bfly.b32 %rs_t, %sx0, 2, 31, 0xffffffff; add.s32 %sx0, %sx0, %rs_t;
    shl.b32 %sx0, %sx0, 3;
    shfl.sync.idx.b32 %sx_e, %sx0, %r_ev_src, 31, 0xffffffff;
    shfl.sync.idx.b32 %sx_o, %sx0, %r_od_src, 31, 0xffffffff;
    sub.s32 %d0, %d0, %sx_e; sub.s32 %d1, %d1, %sx_o;
    sub.s32 %d2, %d2, %sx_e; sub.s32 %d3, %d3, %sx_o;
    mul.f32 %ft0, %fda, %fxs_e; mul.f32 %ft1, %fda, %fxs_o;
    mul.f32 %ft2, %fdb, %fxs_e; mul.f32 %ft3, %fdb, %fxs_o;
    cvt.rn.f32.s32 %fxs, %d0; fma.rn.f32 %fa{f0}, %fxs, %ft0, %fa{f0};
    cvt.rn.f32.s32 %fxs, %d1; fma.rn.f32 %fa{f1}, %fxs, %ft1, %fa{f1};
    cvt.rn.f32.s32 %fxs, %d2; fma.rn.f32 %fa{f2}, %fxs, %ft2, %fa{f2};
    cvt.rn.f32.s32 %fxs, %d3; fma.rn.f32 %fa{f3}, %fxs, %ft3, %fa{f3};
"#
                ));
            }
        }
        if n + 1 < n_tiles {
            s.push_str("    mad.lo.u64 %rd_st, %rd_xss, 8, %rd_st;\n    mad.lo.u64 %rd_xt, %rd_xvs, 8, %rd_xt;\n");
        }
    }
    s.push_str(&format!("END_{tag}:\n"));
    s
}

fn emit_mma_split_iq(xs_off: u32, xv_off: u32, sc_reg_a: &str, sc_reg_b: &str, n_tiles: usize, tag: &str) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        r#"    and.b32 %r_t4, {sc_reg_a}, 15; shl.b32 %r_t4, %r_t4, 1; or.b32 %r_t4, %r_t4, 1; cvt.rn.f32.u32 %ft0, %r_t4; mul.f32 %fma, %fda, %ft0;
    shr.u32 %r_t4, {sc_reg_a}, 4;  shl.b32 %r_t4, %r_t4, 1; or.b32 %r_t4, %r_t4, 1; cvt.rn.f32.u32 %ft0, %r_t4; mul.f32 %fda, %fda, %ft0;
    and.b32 %r_t4, {sc_reg_b}, 15; shl.b32 %r_t4, %r_t4, 1; or.b32 %r_t4, %r_t4, 1; cvt.rn.f32.u32 %ft0, %r_t4; mul.f32 %fmb, %fdb, %ft0;
    shr.u32 %r_t4, {sc_reg_b}, 4;  shl.b32 %r_t4, %r_t4, 1; or.b32 %r_t4, %r_t4, 1; cvt.rn.f32.u32 %ft0, %r_t4; mul.f32 %fdb, %fdb, %ft0;
    add.u64 %rd_st, %rd_xs, {xs_off}; add.u64 %rd_xt, %rd_xv, {xv_off};
"#
    ));
    for n in 0..n_tiles {
        let nb = n * 8;
        let (f0, f1, f2, f3) = (n * 4, n * 4 + 1, n * 4 + 2, n * 4 + 3);
        if n > 0 {
            s.push_str(&format!("    setp.lt.u32 %p1, {nb}, %r_tb; @!%p1 bra END_{tag};\n"));
        }
        s.push_str(&format!(
            r#"    add.u32 %r_tok, %r_gid, {nb}; setp.lt.u32 %p2, %r_tok, %r_tb;
    mov.u32 %b0, 0; mov.u32 %b1, 0; mov.f32 %fxs, 0f00000000;
    @%p2 ld.global.nc.u32 %b0, [%rd_xt];
    @%p2 ld.global.nc.u32 %b1, [%rd_xt+16];
    @%p2 ld.global.nc.f32 %fxs, [%rd_st];
    shfl.sync.idx.b32 %fxs_e, %fxs, %r_ev_src, 31, 0xffffffff;
    shfl.sync.idx.b32 %fxs_o, %fxs, %r_od_src, 31, 0xffffffff;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%d0,%d1,%d2,%d3}}, {{%a0,%a1,%r_zero,%r_zero}}, {{%b0,%b1}}, {{%s_zero,%s_zero,%s_zero,%s_zero}};
    cvt.rn.f32.s32 %ft0, %d0; mul.f32 %ft0, %ft0, %fma;
    cvt.rn.f32.s32 %ft1, %d1; mul.f32 %ft1, %ft1, %fma;
    cvt.rn.f32.s32 %ft2, %d2; mul.f32 %ft2, %ft2, %fmb;
    cvt.rn.f32.s32 %ft3, %d3; mul.f32 %ft3, %ft3, %fmb;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%d0,%d1,%d2,%d3}}, {{%r_zero,%r_zero,%a2,%a3}}, {{%b0,%b1}}, {{%s_zero,%s_zero,%s_zero,%s_zero}};
    cvt.rn.f32.s32 %fxs, %d0; fma.rn.f32 %ft0, %fxs, %fda, %ft0; fma.rn.f32 %fa{f0}, %ft0, %fxs_e, %fa{f0};
    cvt.rn.f32.s32 %fxs, %d1; fma.rn.f32 %ft1, %fxs, %fda, %ft1; fma.rn.f32 %fa{f1}, %ft1, %fxs_o, %fa{f1};
    cvt.rn.f32.s32 %fxs, %d2; fma.rn.f32 %ft2, %fxs, %fdb, %ft2; fma.rn.f32 %fa{f2}, %ft2, %fxs_e, %fa{f2};
    cvt.rn.f32.s32 %fxs, %d3; fma.rn.f32 %ft3, %fxs, %fdb, %ft3; fma.rn.f32 %fa{f3}, %ft3, %fxs_o, %fa{f3};
"#
        ));
        if n + 1 < n_tiles {
            s.push_str("    mad.lo.u64 %rd_st, %rd_xss, 8, %rd_st;\n    mad.lo.u64 %rd_xt, %rd_xvs, 8, %rd_xt;\n");
        }
    }
    s.push_str(&format!("END_{tag}:\n"));
    s
}

fn emit_mma_split_q6k_q2k(xs_off: u32, xv_off: u32, is_q6: bool, n_tiles: usize, tag: &str) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "    add.u64 %rd_st, %rd_xs, {xs_off}; add.u64 %rd_xt, %rd_xv, {xv_off};\n"
    ));
    for n in 0..n_tiles {
        let nb = n * 8;
        let (f0, f1, f2, f3) = (n * 4, n * 4 + 1, n * 4 + 2, n * 4 + 3);
        if n > 0 {
            s.push_str(&format!("    setp.lt.u32 %p1, {nb}, %r_tb; @!%p1 bra END_{tag};\n"));
        }
        s.push_str(&format!(
            r#"    add.u32 %r_tok, %r_gid, {nb}; setp.lt.u32 %p2, %r_tok, %r_tb;
    mov.u32 %b0, 0; mov.u32 %b1, 0; mov.f32 %fxs, 0f00000000;
    @%p2 ld.global.nc.u32 %b0, [%rd_xt];
    @%p2 ld.global.nc.u32 %b1, [%rd_xt+16];
    @%p2 ld.global.nc.f32 %fxs, [%rd_st];
    shfl.sync.idx.b32 %fxs_e, %fxs, %r_ev_src, 31, 0xffffffff;
    shfl.sync.idx.b32 %fxs_o, %fxs, %r_od_src, 31, 0xffffffff;
    dp4a.s32.s32 %sx0, 0x01010101, %b0, 0;
    dp4a.s32.s32 %sx1, 0x01010101, %b1, 0;
    shfl.sync.bfly.b32 %rs_t, %sx0, 1, 31, 0xffffffff; add.s32 %sx0, %sx0, %rs_t;
    shfl.sync.bfly.b32 %rs_t, %sx0, 2, 31, 0xffffffff; add.s32 %sx0, %sx0, %rs_t;
    shfl.sync.bfly.b32 %rs_t, %sx1, 1, 31, 0xffffffff; add.s32 %sx1, %sx1, %rs_t;
    shfl.sync.bfly.b32 %rs_t, %sx1, 2, 31, 0xffffffff; add.s32 %sx1, %sx1, %rs_t;
"#
        ));
        if is_q6 {
            s.push_str(&format!(
                r#"    shl.b32 %sx0, %sx0, 5; shl.b32 %sx1, %sx1, 5;
    shfl.sync.idx.b32 %sx_e, %sx0, %r_ev_src, 31, 0xffffffff;
    shfl.sync.idx.b32 %sx_o, %sx0, %r_od_src, 31, 0xffffffff;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%d0,%d1,%d2,%d3}}, {{%a0,%a1,%r_zero,%r_zero}}, {{%b0,%b1}}, {{%s_zero,%s_zero,%s_zero,%s_zero}};
    sub.s32 %d0, %d0, %sx_e; sub.s32 %d1, %d1, %sx_o; sub.s32 %d2, %d2, %sx_e; sub.s32 %d3, %d3, %sx_o;
    cvt.rn.f32.s32 %ft0, %d0; mul.f32 %ft0, %ft0, %fda;
    cvt.rn.f32.s32 %ft1, %d1; mul.f32 %ft1, %ft1, %fda;
    cvt.rn.f32.s32 %ft2, %d2; mul.f32 %ft2, %ft2, %fma;
    cvt.rn.f32.s32 %ft3, %d3; mul.f32 %ft3, %ft3, %fma;
    shfl.sync.idx.b32 %sx_e, %sx1, %r_ev_src, 31, 0xffffffff;
    shfl.sync.idx.b32 %sx_o, %sx1, %r_od_src, 31, 0xffffffff;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%d0,%d1,%d2,%d3}}, {{%r_zero,%r_zero,%a2,%a3}}, {{%b0,%b1}}, {{%s_zero,%s_zero,%s_zero,%s_zero}};
    sub.s32 %d0, %d0, %sx_e; sub.s32 %d1, %d1, %sx_o; sub.s32 %d2, %d2, %sx_e; sub.s32 %d3, %d3, %sx_o;
    cvt.rn.f32.s32 %fxs, %d0; fma.rn.f32 %ft0, %fxs, %fdb, %ft0; fma.rn.f32 %fa{f0}, %ft0, %fxs_e, %fa{f0};
    cvt.rn.f32.s32 %fxs, %d1; fma.rn.f32 %ft1, %fxs, %fdb, %ft1; fma.rn.f32 %fa{f1}, %ft1, %fxs_o, %fa{f1};
    cvt.rn.f32.s32 %fxs, %d2; fma.rn.f32 %ft2, %fxs, %fmb, %ft2; fma.rn.f32 %fa{f2}, %ft2, %fxs_e, %fa{f2};
    cvt.rn.f32.s32 %fxs, %d3; fma.rn.f32 %ft3, %fxs, %fmb, %ft3; fma.rn.f32 %fa{f3}, %ft3, %fxs_o, %fa{f3};
"#
            ));
        } else {
            s.push_str(&format!(
                r#"    shfl.sync.idx.b32 %sx_e, %sx0, %r_ev_src, 31, 0xffffffff;
    shfl.sync.idx.b32 %sx_o, %sx0, %r_od_src, 31, 0xffffffff;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%d0,%d1,%d2,%d3}}, {{%a0,%a1,%r_zero,%r_zero}}, {{%b0,%b1}}, {{%s_zero,%s_zero,%s_zero,%s_zero}};
    cvt.rn.f32.s32 %ft0, %d0; mul.f32 %ft0, %ft0, %fda; cvt.rn.f32.s32 %fxs, %sx_e; fma.rn.f32 %ft0, %fxs, %fma, %ft0;
    cvt.rn.f32.s32 %ft1, %d1; mul.f32 %ft1, %ft1, %fda; cvt.rn.f32.s32 %fxs, %sx_o; fma.rn.f32 %ft1, %fxs, %fma, %ft1;
    cvt.rn.f32.s32 %ft2, %d2; mul.f32 %ft2, %ft2, %fdb; cvt.rn.f32.s32 %fxs, %sx_e; fma.rn.f32 %ft2, %fxs, %fmb, %ft2;
    cvt.rn.f32.s32 %ft3, %d3; mul.f32 %ft3, %ft3, %fdb; cvt.rn.f32.s32 %fxs, %sx_o; fma.rn.f32 %ft3, %fxs, %fmb, %ft3;
    shfl.sync.idx.b32 %sx_e, %sx1, %r_ev_src, 31, 0xffffffff;
    shfl.sync.idx.b32 %sx_o, %sx1, %r_od_src, 31, 0xffffffff;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%d0,%d1,%d2,%d3}}, {{%r_zero,%r_zero,%a2,%a3}}, {{%b0,%b1}}, {{%s_zero,%s_zero,%s_zero,%s_zero}};
    cvt.rn.f32.s32 %fxs, %d0; fma.rn.f32 %ft0, %fxs, %f_dha, %ft0; cvt.rn.f32.s32 %fxs, %sx_e; fma.rn.f32 %ft0, %fxs, %f_mha, %ft0; fma.rn.f32 %fa{f0}, %ft0, %fxs_e, %fa{f0};
    cvt.rn.f32.s32 %fxs, %d1; fma.rn.f32 %ft1, %fxs, %f_dha, %ft1; cvt.rn.f32.s32 %fxs, %sx_o; fma.rn.f32 %ft1, %fxs, %f_mha, %ft1; fma.rn.f32 %fa{f1}, %ft1, %fxs_o, %fa{f1};
    cvt.rn.f32.s32 %fxs, %d2; fma.rn.f32 %ft2, %fxs, %f_dhb, %ft2; cvt.rn.f32.s32 %fxs, %sx_e; fma.rn.f32 %ft2, %fxs, %f_mhb, %ft2; fma.rn.f32 %fa{f2}, %ft2, %fxs_e, %fa{f2};
    cvt.rn.f32.s32 %fxs, %d3; fma.rn.f32 %ft3, %fxs, %f_dhb, %ft3; cvt.rn.f32.s32 %fxs, %sx_o; fma.rn.f32 %ft3, %fxs, %f_mhb, %ft3; fma.rn.f32 %fa{f3}, %ft3, %fxs_o, %fa{f3};
"#
            ));
        }
        if n + 1 < n_tiles {
            s.push_str("    mad.lo.u64 %rd_st, %rd_xss, 8, %rd_st;\n    mad.lo.u64 %rd_xt, %rd_xvs, 8, %rd_xt;\n");
        }
    }
    s.push_str(&format!("END_{tag}:\n"));
    s
}

fn mma_store_epilogue(scale_mul: Option<&str>, n_tiles: usize) -> String {
    let mut s = String::new();
    if let Some(m) = scale_mul {
        for i in 0..n_tiles * 4 {
            s.push_str(&format!("    mul.f32 %fa{i}, %fa{i}, {m};\n"));
        }
    }
    s.push_str(
        r#"    setp.lt.u32 %p4, %r_ra, %r_rows;
    setp.lt.u32 %p5, %r_rb, %r_rows;
"#,
    );
    for n in 0..n_tiles {
        let nb = n * 8;
        let (f0, f1, f2, f3) = (n * 4, n * 4 + 1, n * 4 + 2, n * 4 + 3);
        if n > 0 {
            s.push_str(&format!("    setp.lt.u32 %p0, {nb}, %r_tb; @!%p0 bra END_STORE;\n"));
        }
        let ev = format!("shl.b32 %r_t0, %r_tid, 1; add.u32 %r_t0, %r_t0, {nb};");
        s.push_str(&format!(
            r#"    {ev}
    setp.lt.u32 %p0, %r_t0, %r_tb;
    add.u32 %r_t1, %r_b0, %r_t0;
    mad.lo.u32 %r_t2, %r_t1, %r_rows, %r_ra;
    mul.wide.u32 %rd_o, %r_t2, 4; add.u64 %rd_o, %rd_y, %rd_o;
    and.pred %p1, %p0, %p4; @%p1 st.global.f32 [%rd_o], %fa{f0};
    mad.lo.u32 %r_t2, %r_t1, %r_rows, %r_rb;
    mul.wide.u32 %rd_o, %r_t2, 4; add.u64 %rd_o, %rd_y, %rd_o;
    and.pred %p1, %p0, %p5; @%p1 st.global.f32 [%rd_o], %fa{f2};
    add.u32 %r_t0, %r_t0, 1;
    setp.lt.u32 %p0, %r_t0, %r_tb;
    add.u32 %r_t1, %r_b0, %r_t0;
    mad.lo.u32 %r_t2, %r_t1, %r_rows, %r_ra;
    mul.wide.u32 %rd_o, %r_t2, 4; add.u64 %rd_o, %rd_y, %rd_o;
    and.pred %p1, %p0, %p4; @%p1 st.global.f32 [%rd_o], %fa{f1};
    mad.lo.u32 %r_t2, %r_t1, %r_rows, %r_rb;
    mul.wide.u32 %rd_o, %r_t2, 4; add.u64 %rd_o, %rd_y, %rd_o;
    and.pred %p1, %p0, %p5; @%p1 st.global.f32 [%rd_o], %fa{f3};
"#
        ));
    }
    s.push_str("END_STORE:\n");
    s
}

fn ptx_mmq_q8_0(n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, false);
    let header = mma_header("    mul.lo.u32 %r_rb_bytes, %r_nb32, 34;", n_tiles);
    let mma = emit_mma_n(0, 0, 0, n_tiles, "Q80");
    let store = mma_store_epilogue(None, n_tiles);
    format!(
        r#"
.visible .entry mmq_q8_0_tc(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
{decls}
{header}
    shl.b32 %r_t0, %r_tid, 2; add.u32 %r_t0, %r_t0, 2; cvt.u64.u32 %rd_t1, %r_t0;
    cvt.u64.u32 %rd_t0, %r_t0; add.u64 %rd_xv, %rd_xv, %rd_t0; sub.u64 %rd_xv, %rd_xv, 2;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nb32; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa]; cvt.f32.f16 %fda, %h0;
    add.u64 %rd_t0, %rd_wa, %rd_t1;
    ld.global.nc.u16 %r_t1, [%rd_t0]; ld.global.nc.u16 %r_t2, [%rd_t0+2]; shl.b32 %r_t2, %r_t2, 16; or.b32 %a0, %r_t1, %r_t2;
    ld.global.nc.u16 %r_t1, [%rd_t0+16]; ld.global.nc.u16 %r_t2, [%rd_t0+18]; shl.b32 %r_t2, %r_t2, 16; or.b32 %a2, %r_t1, %r_t2;
    ld.global.nc.b16 %h1, [%rd_wb]; cvt.f32.f16 %fdb, %h1;
    add.u64 %rd_t0, %rd_wb, %rd_t1;
    ld.global.nc.u16 %r_t1, [%rd_t0]; ld.global.nc.u16 %r_t2, [%rd_t0+2]; shl.b32 %r_t2, %r_t2, 16; or.b32 %a1, %r_t1, %r_t2;
    ld.global.nc.u16 %r_t1, [%rd_t0+16]; ld.global.nc.u16 %r_t2, [%rd_t0+18]; shl.b32 %r_t2, %r_t2, 16; or.b32 %a3, %r_t1, %r_t2;
{mma}
    add.u64 %rd_wa, %rd_wa, 34; add.u64 %rd_wb, %rd_wb, 34;
    add.u64 %rd_xs, %rd_xs, 4;  add.u64 %rd_xv, %rd_xv, 32;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}

fn ptx_mmq_q4_0(n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, true);
    let header = mma_header("    mul.lo.u32 %r_rb_bytes, %r_nb32, 18;", n_tiles);
    let mma = emit_mma_n(0, 0, 2, n_tiles, "Q40");
    let store = mma_store_epilogue(None, n_tiles);
    format!(
        r#"
.visible .entry mmq_q4_0_tc(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
{decls}
{header}
    shl.b32 %r_t0, %r_tid, 2; cvt.u64.u32 %rd_t0, %r_t0; add.u64 %rd_xv, %rd_xv, %rd_t0;
    add.u32 %r_t0, %r_t0, 2; cvt.u64.u32 %rd_t1, %r_t0;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nb32; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa]; cvt.f32.f16 %fda, %h0;
    add.u64 %rd_t0, %rd_wa, %rd_t1;
    ld.global.nc.u16 %r_t1, [%rd_t0]; ld.global.nc.u16 %r_t2, [%rd_t0+2]; shl.b32 %r_t2, %r_t2, 16; or.b32 %r_t1, %r_t1, %r_t2;
    and.b32 %a0, %r_t1, 0x0F0F0F0F; shr.u32 %a2, %r_t1, 4; and.b32 %a2, %a2, 0x0F0F0F0F;
    ld.global.nc.b16 %h1, [%rd_wb]; cvt.f32.f16 %fdb, %h1;
    add.u64 %rd_t0, %rd_wb, %rd_t1;
    ld.global.nc.u16 %r_t1, [%rd_t0]; ld.global.nc.u16 %r_t2, [%rd_t0+2]; shl.b32 %r_t2, %r_t2, 16; or.b32 %r_t1, %r_t1, %r_t2;
    and.b32 %a1, %r_t1, 0x0F0F0F0F; shr.u32 %a3, %r_t1, 4; and.b32 %a3, %a3, 0x0F0F0F0F;
{mma}
    add.u64 %rd_wa, %rd_wa, 18; add.u64 %rd_wb, %rd_wb, 18;
    add.u64 %rd_xs, %rd_xs, 4;  add.u64 %rd_xv, %rd_xv, 32;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}

fn ptx_mmq_q4k_q5k(name: &str, is_q5: bool, n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, true);
    let blk_b = if is_q5 { 176 } else { 144 };
    let qs_base = if is_q5 { 48 } else { 16 };
    let header = mma_header(
        &format!("    shr.u32 %r_nblk, %r_cols, 8;\n    mul.lo.u32 %r_rb_bytes, %r_nblk, {blk_b};"),
        n_tiles,
    );
    let mut ib_body = String::new();
    for ib in 0..8u32 {
        let chunk = ib >> 1;
        let is_hi = ib & 1;
        let q_shift = is_hi * 4;
        let qs_off = qs_base + chunk * 32;
        let sc_code = |wp: &str, fd: &str, fm: &str, d_base: &str, m_base: &str| {
            if ib < 4 {
                let s_off = 4 + ib;
                format!(
                    "    ld.global.nc.u8 %r_t0, [{wp}+{s_off}]; and.b32 %r_t0, %r_t0, 63; cvt.rn.f32.u32 %ft0, %r_t0; mul.f32 {fd}, {d_base}, %ft0;\n    ld.global.nc.u8 %r_t0, [{wp}+{}]; and.b32 %r_t0, %r_t0, 63; cvt.rn.f32.u32 %ft0, %r_t0; mul.f32 {fm}, {m_base}, %ft0; neg.f32 {fm}, {fm};\n",
                    s_off + 4
                )
            } else {
                let b_is_p4 = 4 + ib + 4;
                let b_is_m4 = 4 + ib - 4;
                let b_is = 4 + ib;
                format!(
                    "    ld.global.nc.u8 %r_t0, [{wp}+{b_is_p4}]; ld.global.nc.u8 %r_t1, [{wp}+{b_is_m4}]; ld.global.nc.u8 %r_t2, [{wp}+{b_is}];\n    and.b32 %r_t3, %r_t0, 15; shr.u32 %r_t1, %r_t1, 6; shl.b32 %r_t1, %r_t1, 4; or.b32 %r_t3, %r_t3, %r_t1; cvt.rn.f32.u32 %ft0, %r_t3; mul.f32 {fd}, {d_base}, %ft0;\n    shr.u32 %r_t3, %r_t0, 4;  shr.u32 %r_t2, %r_t2, 6; shl.b32 %r_t2, %r_t2, 4; or.b32 %r_t3, %r_t3, %r_t2; cvt.rn.f32.u32 %ft0, %r_t3; mul.f32 {fm}, {m_base}, %ft0; neg.f32 {fm}, {fm};\n"
                )
            }
        };
        let qh_code = if is_q5 {
            format!(
                r#"    add.u64 %rd_t0, %rd_wa, %rd_t1;
    ld.global.nc.u32 %r_t0, [%rd_t0+16]; shr.u32 %r_t0, %r_t0, {ib}; and.b32 %r_t0, %r_t0, 0x01010101; shl.b32 %r_t0, %r_t0, 4; or.b32 %a0, %a0, %r_t0;
    ld.global.nc.u32 %r_t0, [%rd_t0+32]; shr.u32 %r_t0, %r_t0, {ib}; and.b32 %r_t0, %r_t0, 0x01010101; shl.b32 %r_t0, %r_t0, 4; or.b32 %a2, %a2, %r_t0;
    add.u64 %rd_t0, %rd_wb, %rd_t1;
    ld.global.nc.u32 %r_t0, [%rd_t0+16]; shr.u32 %r_t0, %r_t0, {ib}; and.b32 %r_t0, %r_t0, 0x01010101; shl.b32 %r_t0, %r_t0, 4; or.b32 %a1, %a1, %r_t0;
    ld.global.nc.u32 %r_t0, [%rd_t0+32]; shr.u32 %r_t0, %r_t0, {ib}; and.b32 %r_t0, %r_t0, 0x01010101; shl.b32 %r_t0, %r_t0, 4; or.b32 %a3, %a3, %r_t0;
"#
            )
        } else {
            String::new()
        };
        let shift_a = if q_shift == 0 {
            "and.b32 %a0, %r_t0, 0x0F0F0F0F; and.b32 %a2, %r_t2, 0x0F0F0F0F;"
        } else {
            "shr.u32 %a0, %r_t0, 4; and.b32 %a0, %a0, 0x0F0F0F0F; shr.u32 %a2, %r_t2, 4; and.b32 %a2, %a2, 0x0F0F0F0F;"
        };
        let shift_b = if q_shift == 0 {
            "and.b32 %a1, %r_t0, 0x0F0F0F0F; and.b32 %a3, %r_t2, 0x0F0F0F0F;"
        } else {
            "shr.u32 %a1, %r_t0, 4; and.b32 %a1, %a1, 0x0F0F0F0F; shr.u32 %a3, %r_t2, 4; and.b32 %a3, %a3, 0x0F0F0F0F;"
        };
        ib_body.push_str(&format!(
            "    // ib = {ib}\n{}{}\n",
            sc_code("%rd_wa", "%fda", "%fma", "%f_da", "%f_ma"),
            sc_code("%rd_wb", "%fdb", "%fmb", "%f_db", "%f_mb")
        ));
        ib_body.push_str(&format!(
            r#"    add.u64 %rd_t0, %rd_wa, %rd_t1;
    ld.global.nc.u32 %r_t0, [%rd_t0+{qs_off}]; ld.global.nc.u32 %r_t2, [%rd_t0+{}];
    {shift_a}
    add.u64 %rd_t0, %rd_wb, %rd_t1;
    ld.global.nc.u32 %r_t0, [%rd_t0+{qs_off}]; ld.global.nc.u32 %r_t2, [%rd_t0+{}];
    {shift_b}
{qh_code}"#,
            qs_off + 16,
            qs_off + 16
        ));
        ib_body.push_str(&emit_mma_n(
            ib * 4,
            ib * 32,
            1,
            n_tiles,
            &format!("QK{ib}"),
        ));
    }
    let store = mma_store_epilogue(None, n_tiles);
    format!(
        r#"
.visible .entry {name}(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
{decls}
    .reg .f32 %f_da, %f_ma, %f_db, %f_mb;
{header}
    shl.b32 %r_t0, %r_tid, 2; cvt.u64.u32 %rd_t1, %r_t0;
    add.u64 %rd_xv, %rd_xv, %rd_t1;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nblk; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa];   cvt.f32.f16 %f_da, %h0;
    ld.global.nc.b16 %h1, [%rd_wa+2]; cvt.f32.f16 %f_ma, %h1;
    ld.global.nc.b16 %h2, [%rd_wb];   cvt.f32.f16 %f_db, %h2;
    ld.global.nc.b16 %h3, [%rd_wb+2]; cvt.f32.f16 %f_mb, %h3;
{ib_body}
    add.u64 %rd_wa, %rd_wa, {blk_b}; add.u64 %rd_wb, %rd_wb, {blk_b};
    add.u64 %rd_xs, %rd_xs, 32; add.u64 %rd_xv, %rd_xv, 256;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}

fn ptx_mmq_q6_k(n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, true);
    let header = mma_header(
        "    shr.u32 %r_nblk, %r_cols, 8;\n    mul.lo.u32 %r_rb_bytes, %r_nblk, 210;",
        n_tiles,
    );
    let mut ib_body = String::new();
    for ib in 0..8u32 {
        let half = ib >> 2;
        let q = ib & 3;
        let ql_off = half * 64 + (q & 1) * 32;
        let qh_off = 128 + half * 32;
        let ql_sh = (q >> 1) * 4;
        let qh_sh = q * 2;
        let sc_lo = 192 + half * 8 + q * 2;
        let sc_hi = sc_lo + 1;
        let q_ext = |dst: &str, ql_r: &str, qh_r: &str| {
            format!(
                "shr.u32 {dst}, {ql_r}, {ql_sh}; and.b32 {dst}, {dst}, 0x0F0F0F0F; shr.u32 %r_t5, {qh_r}, {qh_sh}; and.b32 %r_t5, %r_t5, 0x03030303; shl.b32 %r_t5, %r_t5, 4; or.b32 {dst}, {dst}, %r_t5;"
            )
        };
        ib_body.push_str(&format!(
            r#"    // ib = {ib}
    ld.global.nc.s8 %rs_t, [%rd_wa+{sc_lo}]; cvt.rn.f32.s32 %ft0, %rs_t; mul.f32 %fda, %f_da, %ft0;
    ld.global.nc.s8 %rs_t, [%rd_wa+{sc_hi}]; cvt.rn.f32.s32 %ft0, %rs_t; mul.f32 %fdb, %f_da, %ft0;
    ld.global.nc.s8 %rs_t, [%rd_wb+{sc_lo}]; cvt.rn.f32.s32 %ft0, %rs_t; mul.f32 %fma, %f_db, %ft0;
    ld.global.nc.s8 %rs_t, [%rd_wb+{sc_hi}]; cvt.rn.f32.s32 %ft0, %rs_t; mul.f32 %fmb, %f_db, %ft0;
    add.u64 %rd_t0, %rd_wa, %rd_t1;
    ld.global.nc.u16 %r_t0, [%rd_t0+{ql_off}]; ld.global.nc.u16 %r_t2, [%rd_t0+{}]; shl.b32 %r_t2, %r_t2, 16; or.b32 %r_t0, %r_t0, %r_t2;
    ld.global.nc.u16 %r_t3, [%rd_t0+{qh_off}]; ld.global.nc.u16 %r_t2, [%rd_t0+{}]; shl.b32 %r_t2, %r_t2, 16; or.b32 %r_t3, %r_t3, %r_t2;
    {}
    ld.global.nc.u16 %r_t0, [%rd_t0+{}]; ld.global.nc.u16 %r_t2, [%rd_t0+{}]; shl.b32 %r_t2, %r_t2, 16; or.b32 %r_t0, %r_t0, %r_t2;
    ld.global.nc.u16 %r_t3, [%rd_t0+{}]; ld.global.nc.u16 %r_t2, [%rd_t0+{}]; shl.b32 %r_t2, %r_t2, 16; or.b32 %r_t3, %r_t3, %r_t2;
    {}
    add.u64 %rd_t0, %rd_wb, %rd_t1;
    ld.global.nc.u16 %r_t0, [%rd_t0+{ql_off}]; ld.global.nc.u16 %r_t2, [%rd_t0+{}]; shl.b32 %r_t2, %r_t2, 16; or.b32 %r_t0, %r_t0, %r_t2;
    ld.global.nc.u16 %r_t3, [%rd_t0+{qh_off}]; ld.global.nc.u16 %r_t2, [%rd_t0+{}]; shl.b32 %r_t2, %r_t2, 16; or.b32 %r_t3, %r_t3, %r_t2;
    {}
    ld.global.nc.u16 %r_t0, [%rd_t0+{}]; ld.global.nc.u16 %r_t2, [%rd_t0+{}]; shl.b32 %r_t2, %r_t2, 16; or.b32 %r_t0, %r_t0, %r_t2;
    ld.global.nc.u16 %r_t3, [%rd_t0+{}]; ld.global.nc.u16 %r_t2, [%rd_t0+{}]; shl.b32 %r_t2, %r_t2, 16; or.b32 %r_t3, %r_t3, %r_t2;
    {}
"#,
            ql_off + 2,
            qh_off + 2,
            q_ext("%a0", "%r_t0", "%r_t3"),
            ql_off + 16,
            ql_off + 18,
            qh_off + 16,
            qh_off + 18,
            q_ext("%a2", "%r_t0", "%r_t3"),
            ql_off + 2,
            qh_off + 2,
            q_ext("%a1", "%r_t0", "%r_t3"),
            ql_off + 16,
            ql_off + 18,
            qh_off + 16,
            qh_off + 18,
            q_ext("%a3", "%r_t0", "%r_t3"),
        ));
        ib_body.push_str(&emit_mma_split_q6k_q2k(
            ib * 4,
            ib * 32,
            true,
            n_tiles,
            &format!("Q6_{ib}"),
        ));
    }
    let store = mma_store_epilogue(None, n_tiles);
    format!(
        r#"
.visible .entry mmq_q6_k_tc(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
{decls}
    .reg .f32 %f_da, %f_db;
{header}
    shl.b32 %r_t0, %r_tid, 2; cvt.u64.u32 %rd_t1, %r_t0;
    add.u64 %rd_xv, %rd_xv, %rd_t1;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nblk; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa+208]; cvt.f32.f16 %f_da, %h0;
    ld.global.nc.b16 %h1, [%rd_wb+208]; cvt.f32.f16 %f_db, %h1;
{ib_body}
    add.u64 %rd_wa, %rd_wa, 210; add.u64 %rd_wb, %rd_wb, 210;
    add.u64 %rd_xs, %rd_xs, 32;  add.u64 %rd_xv, %rd_xv, 256;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}

fn ptx_mmq_q2_k(n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, true);
    let header = mma_header(
        "    shr.u32 %r_nblk, %r_cols, 8;\n    mul.lo.u32 %r_rb_bytes, %r_nblk, 84;",
        n_tiles,
    );
    let mut ib_body = String::new();
    for ib in 0..8u32 {
        let half = ib >> 2;
        let q = ib & 3;
        let qs_off = 16 + half * 32;
        let sh = q * 2;
        let sc_lo = half * 8 + q * 2;
        let sc_hi = sc_lo + 1;
        ib_body.push_str(&format!(
            r#"    // ib = {ib}
    ld.global.nc.u8 %r_t0, [%rd_wa+{sc_lo}]; and.b32 %r_t1, %r_t0, 15; shr.u32 %r_t2, %r_t0, 4;
    cvt.rn.f32.u32 %ft0, %r_t1; mul.f32 %fda, %f_da, %ft0; cvt.rn.f32.u32 %ft0, %r_t2; mul.f32 %fma, %f_ma, %ft0; neg.f32 %fma, %fma;
    ld.global.nc.u8 %r_t0, [%rd_wa+{sc_hi}]; and.b32 %r_t1, %r_t0, 15; shr.u32 %r_t2, %r_t0, 4;
    cvt.rn.f32.u32 %ft0, %r_t1; mul.f32 %f_dha, %f_da, %ft0; cvt.rn.f32.u32 %ft0, %r_t2; mul.f32 %f_mha, %f_ma, %ft0; neg.f32 %f_mha, %f_mha;
    ld.global.nc.u8 %r_t0, [%rd_wb+{sc_lo}]; and.b32 %r_t1, %r_t0, 15; shr.u32 %r_t2, %r_t0, 4;
    cvt.rn.f32.u32 %ft0, %r_t1; mul.f32 %fdb, %f_db, %ft0; cvt.rn.f32.u32 %ft0, %r_t2; mul.f32 %fmb, %f_mb, %ft0; neg.f32 %fmb, %fmb;
    ld.global.nc.u8 %r_t0, [%rd_wb+{sc_hi}]; and.b32 %r_t1, %r_t0, 15; shr.u32 %r_t2, %r_t0, 4;
    cvt.rn.f32.u32 %ft0, %r_t1; mul.f32 %f_dhb, %f_db, %ft0; cvt.rn.f32.u32 %ft0, %r_t2; mul.f32 %f_mhb, %f_mb, %ft0; neg.f32 %f_mhb, %f_mhb;
    add.u64 %rd_t0, %rd_wa, %rd_t1;
    ld.global.nc.u32 %r_t0, [%rd_t0+{qs_off}]; shr.u32 %a0, %r_t0, {sh}; and.b32 %a0, %a0, 0x03030303;
    ld.global.nc.u32 %r_t0, [%rd_t0+{}];     shr.u32 %a2, %r_t0, {sh}; and.b32 %a2, %a2, 0x03030303;
    add.u64 %rd_t0, %rd_wb, %rd_t1;
    ld.global.nc.u32 %r_t0, [%rd_t0+{qs_off}]; shr.u32 %a1, %r_t0, {sh}; and.b32 %a1, %a1, 0x03030303;
    ld.global.nc.u32 %r_t0, [%rd_t0+{}];     shr.u32 %a3, %r_t0, {sh}; and.b32 %a3, %a3, 0x03030303;
"#,
            qs_off + 16,
            qs_off + 16
        ));
        ib_body.push_str(&emit_mma_split_q6k_q2k(
            ib * 4,
            ib * 32,
            false,
            n_tiles,
            &format!("Q2_{ib}"),
        ));
    }
    let store = mma_store_epilogue(None, n_tiles);
    format!(
        r#"
.visible .entry mmq_q2_k_tc(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
{decls}
    .reg .f32 %f_da, %f_ma, %f_db, %f_mb, %f_dha, %f_mha, %f_dhb, %f_mhb;
{header}
    shl.b32 %r_t0, %r_tid, 2; cvt.u64.u32 %rd_t1, %r_t0;
    add.u64 %rd_xv, %rd_xv, %rd_t1;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nblk; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa+80]; cvt.f32.f16 %f_da, %h0;
    ld.global.nc.b16 %h1, [%rd_wa+82]; cvt.f32.f16 %f_ma, %h1;
    ld.global.nc.b16 %h2, [%rd_wb+80]; cvt.f32.f16 %f_db, %h2;
    ld.global.nc.b16 %h3, [%rd_wb+82]; cvt.f32.f16 %f_mb, %h3;
{ib_body}
    add.u64 %rd_wa, %rd_wa, 84; add.u64 %rd_wb, %rd_wb, 84;
    add.u64 %rd_xs, %rd_xs, 32; add.u64 %rd_xv, %rd_xv, 256;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}

fn ptx_mmq_iq4_xs(n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, false);
    let header = mma_header(
        "    shr.u32 %r_nblk, %r_cols, 8;\n    mul.lo.u32 %r_rb_bytes, %r_nblk, 136;",
        n_tiles,
    );
    let kv_unpack = |raw: &str, lo: &str, hi: &str| {
        format!(
            r#"    and.b32 %r_t4, {raw}, 15; add.u32 %r_t4, %r_skv, %r_t4; ld.shared.u8 {lo}, [%r_t4];
    shr.u32 %r_t4, {raw}, 8;  and.b32 %r_t4, %r_t4, 15; add.u32 %r_t4, %r_skv, %r_t4; ld.shared.u8 %r_t5, [%r_t4]; shl.b32 %r_t5, %r_t5, 8;  or.b32 {lo}, {lo}, %r_t5;
    shr.u32 %r_t4, {raw}, 16; and.b32 %r_t4, %r_t4, 15; add.u32 %r_t4, %r_skv, %r_t4; ld.shared.u8 %r_t5, [%r_t4]; shl.b32 %r_t5, %r_t5, 16; or.b32 {lo}, {lo}, %r_t5;
    shr.u32 %r_t4, {raw}, 24; and.b32 %r_t4, %r_t4, 15; add.u32 %r_t4, %r_skv, %r_t4; ld.shared.u8 %r_t5, [%r_t4]; shl.b32 %r_t5, %r_t5, 24; or.b32 {lo}, {lo}, %r_t5;
    shr.u32 %r_t4, {raw}, 4;  and.b32 %r_t4, %r_t4, 15; add.u32 %r_t4, %r_skv, %r_t4; ld.shared.u8 {hi}, [%r_t4];
    shr.u32 %r_t4, {raw}, 12; and.b32 %r_t4, %r_t4, 15; add.u32 %r_t4, %r_skv, %r_t4; ld.shared.u8 %r_t5, [%r_t4]; shl.b32 %r_t5, %r_t5, 8;  or.b32 {hi}, {hi}, %r_t5;
    shr.u32 %r_t4, {raw}, 20; and.b32 %r_t4, %r_t4, 15; add.u32 %r_t4, %r_skv, %r_t4; ld.shared.u8 %r_t5, [%r_t4]; shl.b32 %r_t5, %r_t5, 16; or.b32 {hi}, {hi}, %r_t5;
    shr.u32 %r_t4, {raw}, 28; add.u32 %r_t4, %r_skv, %r_t4; ld.shared.u8 %r_t5, [%r_t4]; shl.b32 %r_t5, %r_t5, 24; or.b32 {hi}, {hi}, %r_t5;"#
        )
    };
    let mut ib_body = String::new();
    for ib in 0..8u32 {
        let sl_off = 4 + (ib >> 1);
        let sl_sh = if ib & 1 != 0 { 4 } else { 0 };
        let sh_sh = ib * 2;
        let qs_off = 8 + ib * 16;
        ib_body.push_str(&format!(
            r#"    // ib = {ib}
    ld.global.nc.u8 %r_t0, [%rd_wa+{sl_off}]; shr.u32 %r_t0, %r_t0, {sl_sh}; and.b32 %r_t0, %r_t0, 15;
    shr.u32 %r_t1, %r_sha, {sh_sh}; and.b32 %r_t1, %r_t1, 3; shl.b32 %r_t1, %r_t1, 4; or.b32 %r_t0, %r_t0, %r_t1;
    sub.s32 %rs_t, %r_t0, 32; cvt.rn.f32.s32 %ft0, %rs_t; mul.f32 %fda, %f_da, %ft0;
    ld.global.nc.u8 %r_t0, [%rd_wb+{sl_off}]; shr.u32 %r_t0, %r_t0, {sl_sh}; and.b32 %r_t0, %r_t0, 15;
    shr.u32 %r_t1, %r_shb, {sh_sh}; and.b32 %r_t1, %r_t1, 3; shl.b32 %r_t1, %r_t1, 4; or.b32 %r_t0, %r_t0, %r_t1;
    sub.s32 %rs_t, %r_t0, 32; cvt.rn.f32.s32 %ft0, %rs_t; mul.f32 %fdb, %f_db, %ft0;
    add.u64 %rd_t0, %rd_wa, %rd_t1; ld.global.nc.u32 %r_t0, [%rd_t0+{qs_off}];
{}
    add.u64 %rd_t0, %rd_wb, %rd_t1; ld.global.nc.u32 %r_t0, [%rd_t0+{qs_off}];
{}
"#,
            kv_unpack("%r_t0", "%a0", "%a2"),
            kv_unpack("%r_t0", "%a1", "%a3"),
        ));
        ib_body.push_str(&emit_mma_n(
            ib * 4,
            ib * 32,
            0,
            n_tiles,
            &format!("I4_{ib}"),
        ));
    }
    let store = mma_store_epilogue(None, n_tiles);
    format!(
        r#"
.visible .entry mmq_iq4_xs_tc(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u64 p_kvals, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
    .shared .align 4 .u8 s_kv[16];
{decls}
    .reg .u32 %r_skv, %r_sha, %r_shb;
    .reg .f32 %f_da, %f_db;
    ld.param.u64 %rd_t0, [p_kvals];
    mov.u32 %r_ltid, %tid.x;
    setp.lt.u32 %p1, %r_ltid, 16;
    @!%p1 bra SYNC;
    cvt.u64.u32 %rd_t1, %r_ltid; add.u64 %rd_t0, %rd_t0, %rd_t1; ld.global.nc.u8 %r_t0, [%rd_t0];
    mov.u32 %r_t1, s_kv; add.u32 %r_t1, %r_t1, %r_ltid; st.shared.u8 [%r_t1], %r_t0;
SYNC:
    bar.sync 0;
{header}
    mov.u32 %r_skv, s_kv;
    shl.b32 %r_t0, %r_tid, 2; cvt.u64.u32 %rd_t1, %r_t0;
    add.u64 %rd_xv, %rd_xv, %rd_t1;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nblk; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa]; cvt.f32.f16 %f_da, %h0;
    ld.global.nc.u16 %r_sha, [%rd_wa+2];
    ld.global.nc.b16 %h1, [%rd_wb]; cvt.f32.f16 %f_db, %h1;
    ld.global.nc.u16 %r_shb, [%rd_wb+2];
{ib_body}
    add.u64 %rd_wa, %rd_wa, 136; add.u64 %rd_wb, %rd_wb, 136;
    add.u64 %rd_xs, %rd_xs, 32;  add.u64 %rd_xv, %rd_xv, 256;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}

/// Helper for IQ2/IQ3 MMA row loading:
/// - `r_tid` (`0..3`): `l_lo = r_tid >> 1` (`0` or `1`), `l_hi = l_lo + 2` (`2` or `3`), `hi_b = (r_tid & 1) * 4` (`0` or `4` bytes into grid u64, or `0`/`4` nibbles of sign byte!).
fn ptx_mmq_iq2_xxs(n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, false);
    let header = mma_header(
        "    shr.u32 %r_nblk, %r_cols, 8;\n    mul.lo.u32 %r_rb_bytes, %r_nblk, 66;",
        n_tiles,
    );
    let sw_l = swar_sign("%r_t4", "%r_t5", "%r_t5", "%r_t6");
    let unpack_row = |wp: &str, out_lo: &str, out_hi: &str, fd: &str, df: &str, ib: u32| {
        let base = 2 + ib * 8;
        format!(
            r#"    ld.global.nc.u16 %r_t0, [{wp}+{base}];
    ld.global.nc.u16 %r_t1, [{wp}+{}];
    ld.global.nc.u16 %r_t2, [{wp}+{}];
    ld.global.nc.u16 %r_t3, [{wp}+{}];
    shl.b32 %r_t3, %r_t3, 16; or.b32 %r_t2, %r_t2, %r_t3;
    shr.u32 %r_t3, %r_t2, 27; or.b32 %r_t3, %r_t3, 1; cvt.rn.f32.u32 %ft0, %r_t3; mul.f32 {fd}, {df}, %ft0;
    // l_lo = 0 or 1
    and.b32 %r_t3, %r_t0, 255; shr.u32 %r_t4, %r_t0, 8; selp.u32 %r_t3, %r_t4, %r_t3, %p3;
    shl.b32 %r_t3, %r_t3, 3; add.u32 %r_t3, %r_t3, %r_hib; add.u32 %r_t3, %r_sg, %r_t3; ld.shared.u32 %r_t4, [%r_t3];
    and.b32 %r_t3, %r_t2, 127; shr.u32 %r_t5, %r_t2, 7; and.b32 %r_t5, %r_t5, 127; selp.u32 %r_t3, %r_t5, %r_t3, %p3;
    add.u32 %r_t3, %r_sks, %r_t3; ld.shared.u8 %r_t5, [%r_t3];
    shr.u32 %r_t5, %r_t5, %r_hib; and.b32 %r_t5, %r_t5, 15;
    {sw_l} mov.u32 {out_lo}, %r_t4;
    // l_hi = 2 or 3
    and.b32 %r_t3, %r_t1, 255; shr.u32 %r_t4, %r_t1, 8; selp.u32 %r_t3, %r_t4, %r_t3, %p3;
    shl.b32 %r_t3, %r_t3, 3; add.u32 %r_t3, %r_t3, %r_hib; add.u32 %r_t3, %r_sg, %r_t3; ld.shared.u32 %r_t4, [%r_t3];
    shr.u32 %r_t3, %r_t2, 14; and.b32 %r_t3, %r_t3, 127; shr.u32 %r_t5, %r_t2, 21; and.b32 %r_t5, %r_t5, 127; selp.u32 %r_t3, %r_t5, %r_t3, %p3;
    add.u32 %r_t3, %r_sks, %r_t3; ld.shared.u8 %r_t5, [%r_t3];
    shr.u32 %r_t5, %r_t5, %r_hib; and.b32 %r_t5, %r_t5, 15;
    {sw_l} mov.u32 {out_hi}, %r_t4;
"#,
            base + 2,
            base + 4,
            base + 6
        )
    };
    let mut ib_body = String::new();
    for ib in 0..8u32 {
        ib_body.push_str(&format!(
            "    // ib = {ib}\n{}{}",
            unpack_row("%rd_wa", "%a0", "%a2", "%fda", "%f_da", ib),
            unpack_row("%rd_wb", "%a1", "%a3", "%fdb", "%f_db", ib)
        ));
        ib_body.push_str(&emit_mma_n(
            ib * 4,
            ib * 32,
            0,
            n_tiles,
            &format!("I2X_{ib}"),
        ));
    }
    let store = mma_store_epilogue(Some("0f3E000000"), n_tiles);
    format!(
        r#"
.visible .entry mmq_iq2_xxs_tc(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u64 p_grid, .param .u64 p_ksigns, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
    .shared .align 8 .u64 s_grid[256];
    .shared .align 4 .u8 s_ksigns[128];
{decls}
    .reg .u32 %r_sg, %r_sks, %r_hib;
    .reg .f32 %f_da, %f_db;
    ld.param.u64 %rd_t0, [p_grid]; ld.param.u64 %rd_t1, [p_ksigns];
    mov.u32 %r_ltid, %tid.x;
    mul.wide.u32 %rd_w, %r_ltid, 8; add.u64 %rd_w, %rd_t0, %rd_w;
    mov.u32 %r_t0, s_grid; shl.b32 %r_t1, %r_ltid, 3; add.u32 %r_t0, %r_t0, %r_t1;
    ld.global.nc.u64 %rd_xs, [%rd_w];      st.shared.u64 [%r_t0], %rd_xs;
    ld.global.nc.u64 %rd_xs, [%rd_w+1024]; st.shared.u64 [%r_t0+1024], %rd_xs;
    cvt.u64.u32 %rd_w, %r_ltid; add.u64 %rd_w, %rd_t1, %rd_w; ld.global.nc.u8 %r_t2, [%rd_w];
    mov.u32 %r_t0, s_ksigns; add.u32 %r_t0, %r_t0, %r_ltid; st.shared.u8 [%r_t0], %r_t2;
    bar.sync 0;
{header}
    mov.u32 %r_sg, s_grid; mov.u32 %r_sks, s_ksigns;
    shr.u32 %r_t0, %r_tid, 1; setp.ne.u32 %p3, %r_t0, 0;
    and.b32 %r_hib, %r_tid, 1; shl.b32 %r_hib, %r_hib, 2;
    shl.b32 %r_t0, %r_tid, 2; cvt.u64.u32 %rd_t1, %r_t0;
    add.u64 %rd_xv, %rd_xv, %rd_t1;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nblk; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa]; cvt.f32.f16 %f_da, %h0;
    ld.global.nc.b16 %h1, [%rd_wb]; cvt.f32.f16 %f_db, %h1;
{ib_body}
    add.u64 %rd_wa, %rd_wa, 66; add.u64 %rd_wb, %rd_wb, 66;
    add.u64 %rd_xs, %rd_xs, 32; add.u64 %rd_xv, %rd_xv, 256;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}

fn ptx_mmq_iq2_xs(n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, false);
    let header = mma_header(
        "    shr.u32 %r_nblk, %r_cols, 8;\n    mul.lo.u32 %r_rb_bytes, %r_nblk, 74;",
        n_tiles,
    );
    let sw_l = swar_sign("%r_t4", "%r_t5", "%r_t5", "%r_t6");
    let unpack_row = |wp: &str, out_lo: &str, out_hi: &str, sc_reg: &str, ib: u32| {
        let base = 2 + ib * 8;
        let sb_off = 66 + ib;
        format!(
            r#"    ld.global.nc.u8 {sc_reg}, [{wp}+{sb_off}];
    ld.global.nc.u16 %r_t0, [{wp}+{base}];     ld.global.nc.u16 %r_t1, [{wp}+{}];
    selp.u32 %r_t0, %r_t1, %r_t0, %p3;
    and.b32 %r_t3, %r_t0, 511; shl.b32 %r_t3, %r_t3, 3; add.u32 %r_t3, %r_t3, %r_hib; add.u32 %r_t3, %r_sg, %r_t3; ld.shared.u32 %r_t4, [%r_t3];
    shr.u32 %r_t3, %r_t0, 9; add.u32 %r_t3, %r_sks, %r_t3; ld.shared.u8 %r_t5, [%r_t3];
    shr.u32 %r_t5, %r_t5, %r_hib; and.b32 %r_t5, %r_t5, 15;
    {sw_l} mov.u32 {out_lo}, %r_t4;
    ld.global.nc.u16 %r_t0, [{wp}+{}];         ld.global.nc.u16 %r_t1, [{wp}+{}];
    selp.u32 %r_t0, %r_t1, %r_t0, %p3;
    and.b32 %r_t3, %r_t0, 511; shl.b32 %r_t3, %r_t3, 3; add.u32 %r_t3, %r_t3, %r_hib; add.u32 %r_t3, %r_sg, %r_t3; ld.shared.u32 %r_t4, [%r_t3];
    shr.u32 %r_t3, %r_t0, 9; add.u32 %r_t3, %r_sks, %r_t3; ld.shared.u8 %r_t5, [%r_t3];
    shr.u32 %r_t5, %r_t5, %r_hib; and.b32 %r_t5, %r_t5, 15;
    {sw_l} mov.u32 {out_hi}, %r_t4;
"#,
            base + 2,
            base + 4,
            base + 6
        )
    };
    let mut ib_body = String::new();
    for ib in 0..8u32 {
        ib_body.push_str(&format!(
            "    // ib = {ib}\n    mov.f32 %fda, %f_da; mov.f32 %fdb, %f_db;\n{}{}",
            unpack_row("%rd_wa", "%a0", "%a2", "%r_sca", ib),
            unpack_row("%rd_wb", "%a1", "%a3", "%r_scb", ib)
        ));
        ib_body.push_str(&emit_mma_split_iq(
            ib * 4,
            ib * 32,
            "%r_sca",
            "%r_scb",
            n_tiles,
            &format!("I2XS_{ib}"),
        ));
    }
    let store = mma_store_epilogue(Some("0f3E000000"), n_tiles);
    format!(
        r#"
.visible .entry mmq_iq2_xs_tc(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u64 p_grid, .param .u64 p_ksigns, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
    .shared .align 8 .u64 s_grid[512];
    .shared .align 4 .u8 s_ksigns[128];
{decls}
    .reg .u32 %r_sg, %r_sks, %r_hib, %r_sca, %r_scb;
    .reg .f32 %f_da, %f_db;
    ld.param.u64 %rd_t0, [p_grid]; ld.param.u64 %rd_t1, [p_ksigns];
    mov.u32 %r_ltid, %tid.x;
    mul.wide.u32 %rd_w, %r_ltid, 8; add.u64 %rd_w, %rd_t0, %rd_w;
    mov.u32 %r_t0, s_grid; shl.b32 %r_t1, %r_ltid, 3; add.u32 %r_t0, %r_t0, %r_t1;
    ld.global.nc.u64 %rd_xs, [%rd_w];      st.shared.u64 [%r_t0], %rd_xs;
    ld.global.nc.u64 %rd_xs, [%rd_w+1024]; st.shared.u64 [%r_t0+1024], %rd_xs;
    ld.global.nc.u64 %rd_xs, [%rd_w+2048]; st.shared.u64 [%r_t0+2048], %rd_xs;
    ld.global.nc.u64 %rd_xs, [%rd_w+3072]; st.shared.u64 [%r_t0+3072], %rd_xs;
    cvt.u64.u32 %rd_w, %r_ltid; add.u64 %rd_w, %rd_t1, %rd_w; ld.global.nc.u8 %r_t2, [%rd_w];
    mov.u32 %r_t0, s_ksigns; add.u32 %r_t0, %r_t0, %r_ltid; st.shared.u8 [%r_t0], %r_t2;
    bar.sync 0;
{header}
    mov.u32 %r_sg, s_grid; mov.u32 %r_sks, s_ksigns;
    shr.u32 %r_t0, %r_tid, 1; setp.ne.u32 %p3, %r_t0, 0;
    and.b32 %r_hib, %r_tid, 1; shl.b32 %r_hib, %r_hib, 2;
    shl.b32 %r_t0, %r_tid, 2; cvt.u64.u32 %rd_t1, %r_t0;
    add.u64 %rd_xv, %rd_xv, %rd_t1;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nblk; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa]; cvt.f32.f16 %f_da, %h0;
    ld.global.nc.b16 %h1, [%rd_wb]; cvt.f32.f16 %f_db, %h1;
{ib_body}
    add.u64 %rd_wa, %rd_wa, 74; add.u64 %rd_wb, %rd_wb, 74;
    add.u64 %rd_xs, %rd_xs, 32; add.u64 %rd_xv, %rd_xv, 256;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}

fn ptx_mmq_iq2_s(n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, false);
    let header = mma_header(
        "    shr.u32 %r_nblk, %r_cols, 8;\n    mul.lo.u32 %r_rb_bytes, %r_nblk, 82;",
        n_tiles,
    );
    let sw_l = swar_sign("%r_t4", "%r_t5", "%r_t5", "%r_t6");
    let unpack_row = |wp: &str, out_lo: &str, out_hi: &str, sc_reg: &str, ib: u32| {
        let qs_b = 2 + ib * 4;
        let qh_b = 66 + ib;
        let sb_b = 74 + ib;
        let sn_b = 34 + ib * 4;
        format!(
            r#"    ld.global.nc.u8 %r_t7, [{wp}+{qh_b}];
    ld.global.nc.u8 {sc_reg}, [{wp}+{sb_b}];
    // l_lo = 0 or 1
    ld.global.nc.u8 %r_t0, [{wp}+{qs_b}]; ld.global.nc.u8 %r_t1, [{wp}+{}]; selp.u32 %r_t0, %r_t1, %r_t0, %p3;
    shl.b32 %r_t2, %r_t7, 8; shl.b32 %r_t3, %r_t7, 6; selp.u32 %r_t2, %r_t3, %r_t2, %p3; and.b32 %r_t2, %r_t2, 768; or.b32 %r_t0, %r_t0, %r_t2;
    shl.b32 %r_t0, %r_t0, 3; add.u32 %r_t0, %r_t0, %r_hib; add.u32 %r_t0, %r_sg, %r_t0; ld.shared.u32 %r_t4, [%r_t0];
    ld.global.nc.u8 %r_t5, [{wp}+{sn_b}]; ld.global.nc.u8 %r_t1, [{wp}+{}]; selp.u32 %r_t5, %r_t1, %r_t5, %p3;
    shr.u32 %r_t5, %r_t5, %r_hib; and.b32 %r_t5, %r_t5, 15;
    {sw_l} mov.u32 {out_lo}, %r_t4;
    // l_hi = 2 or 3
    ld.global.nc.u8 %r_t0, [{wp}+{}]; ld.global.nc.u8 %r_t1, [{wp}+{}]; selp.u32 %r_t0, %r_t1, %r_t0, %p3;
    shl.b32 %r_t2, %r_t7, 4; shl.b32 %r_t3, %r_t7, 2; selp.u32 %r_t2, %r_t3, %r_t2, %p3; and.b32 %r_t2, %r_t2, 768; or.b32 %r_t0, %r_t0, %r_t2;
    shl.b32 %r_t0, %r_t0, 3; add.u32 %r_t0, %r_t0, %r_hib; add.u32 %r_t0, %r_sg, %r_t0; ld.shared.u32 %r_t4, [%r_t0];
    ld.global.nc.u8 %r_t5, [{wp}+{}]; ld.global.nc.u8 %r_t1, [{wp}+{}]; selp.u32 %r_t5, %r_t1, %r_t5, %p3;
    shr.u32 %r_t5, %r_t5, %r_hib; and.b32 %r_t5, %r_t5, 15;
    {sw_l} mov.u32 {out_hi}, %r_t4;
"#,
            qs_b + 1,
            sn_b + 1,
            qs_b + 2,
            qs_b + 3,
            sn_b + 2,
            sn_b + 3
        )
    };
    let mut ib_body = String::new();
    for ib in 0..8u32 {
        ib_body.push_str(&format!(
            "    // ib = {ib}\n    mov.f32 %fda, %f_da; mov.f32 %fdb, %f_db;\n{}{}",
            unpack_row("%rd_wa", "%a0", "%a2", "%r_sca", ib),
            unpack_row("%rd_wb", "%a1", "%a3", "%r_scb", ib)
        ));
        ib_body.push_str(&emit_mma_split_iq(
            ib * 4,
            ib * 32,
            "%r_sca",
            "%r_scb",
            n_tiles,
            &format!("I2S_{ib}"),
        ));
    }
    let store = mma_store_epilogue(Some("0f3E000000"), n_tiles);
    let mut grid_load = String::new();
    for k in 0..8 {
        grid_load.push_str(&format!(
            "    ld.global.nc.u64 %rd_xs, [%rd_w+{}]; st.shared.u64 [%r_t0+{}], %rd_xs;\n",
            k * 1024,
            k * 1024
        ));
    }
    format!(
        r#"
.visible .entry mmq_iq2_s_tc(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u64 p_grid, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
    .shared .align 8 .u64 s_grid[1024];
{decls}
    .reg .u32 %r_sg, %r_hib, %r_sca, %r_scb;
    .reg .f32 %f_da, %f_db;
    ld.param.u64 %rd_t0, [p_grid];
    mov.u32 %r_ltid, %tid.x;
    mul.wide.u32 %rd_w, %r_ltid, 8; add.u64 %rd_w, %rd_t0, %rd_w;
    mov.u32 %r_t0, s_grid; shl.b32 %r_t1, %r_ltid, 3; add.u32 %r_t0, %r_t0, %r_t1;
{grid_load}
    bar.sync 0;
{header}
    mov.u32 %r_sg, s_grid;
    shr.u32 %r_t0, %r_tid, 1; setp.ne.u32 %p3, %r_t0, 0;
    and.b32 %r_hib, %r_tid, 1; shl.b32 %r_hib, %r_hib, 2;
    shl.b32 %r_t0, %r_tid, 2; cvt.u64.u32 %rd_t1, %r_t0;
    add.u64 %rd_xv, %rd_xv, %rd_t1;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nblk; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa]; cvt.f32.f16 %f_da, %h0;
    ld.global.nc.b16 %h1, [%rd_wb]; cvt.f32.f16 %f_db, %h1;
{ib_body}
    add.u64 %rd_wa, %rd_wa, 82; add.u64 %rd_wb, %rd_wb, 82;
    add.u64 %rd_xs, %rd_xs, 32; add.u64 %rd_xv, %rd_xv, 256;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}

fn ptx_mmq_iq3_xxs(n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, false);
    let header = mma_header(
        "    shr.u32 %r_nblk, %r_cols, 8;\n    mul.lo.u32 %r_rb_bytes, %r_nblk, 98;",
        n_tiles,
    );
    let sw_l = swar_sign("%r_t4", "%r_t5", "%r_t5", "%r_t6");
    let unpack_row = |wp: &str, out_lo: &str, out_hi: &str, fd: &str, df: &str, ib: u32| {
        let base = 2 + ib * 8;
        let sc_b = 66 + ib * 4;
        format!(
            r#"    ld.global.nc.u16 %r_t2, [{wp}+{sc_b}]; ld.global.nc.u16 %r_t3, [{wp}+{}]; shl.b32 %r_t3, %r_t3, 16; or.b32 %r_t2, %r_t2, %r_t3;
    shr.u32 %r_t3, %r_t2, 27; or.b32 %r_t3, %r_t3, 1; cvt.rn.f32.u32 %ft0, %r_t3; mul.f32 {fd}, {df}, %ft0;
    // l_lo = 0 or 1, byte = 0 or 1 (from r_tid & 1)
    ld.global.nc.u16 %r_t0, [{wp}+{base}]; ld.global.nc.u16 %r_t1, [{wp}+{}]; selp.u32 %r_t0, %r_t1, %r_t0, %p3;
    shr.u32 %r_t3, %r_t0, %r_hib8; and.b32 %r_t3, %r_t3, 255; shl.b32 %r_t3, %r_t3, 2; add.u32 %r_t3, %r_sg, %r_t3; ld.shared.u32 %r_t4, [%r_t3];
    and.b32 %r_t3, %r_t2, 127; shr.u32 %r_t5, %r_t2, 7; and.b32 %r_t5, %r_t5, 127; selp.u32 %r_t3, %r_t5, %r_t3, %p3;
    add.u32 %r_t3, %r_sks, %r_t3; ld.shared.u8 %r_t5, [%r_t3];
    shr.u32 %r_t5, %r_t5, %r_hib4; and.b32 %r_t5, %r_t5, 15;
    {sw_l} mov.u32 {out_lo}, %r_t4;
    // l_hi = 2 or 3
    ld.global.nc.u16 %r_t0, [{wp}+{}]; ld.global.nc.u16 %r_t1, [{wp}+{}]; selp.u32 %r_t0, %r_t1, %r_t0, %p3;
    shr.u32 %r_t3, %r_t0, %r_hib8; and.b32 %r_t3, %r_t3, 255; shl.b32 %r_t3, %r_t3, 2; add.u32 %r_t3, %r_sg, %r_t3; ld.shared.u32 %r_t4, [%r_t3];
    shr.u32 %r_t3, %r_t2, 14; and.b32 %r_t3, %r_t3, 127; shr.u32 %r_t5, %r_t2, 21; and.b32 %r_t5, %r_t5, 127; selp.u32 %r_t3, %r_t5, %r_t3, %p3;
    add.u32 %r_t3, %r_sks, %r_t3; ld.shared.u8 %r_t5, [%r_t3];
    shr.u32 %r_t5, %r_t5, %r_hib4; and.b32 %r_t5, %r_t5, 15;
    {sw_l} mov.u32 {out_hi}, %r_t4;
"#,
            sc_b + 2,
            base + 2,
            base + 4,
            base + 6
        )
    };
    let mut ib_body = String::new();
    for ib in 0..8u32 {
        ib_body.push_str(&format!(
            "    // ib = {ib}\n{}{}",
            unpack_row("%rd_wa", "%a0", "%a2", "%fda", "%f_da", ib),
            unpack_row("%rd_wb", "%a1", "%a3", "%fdb", "%f_db", ib)
        ));
        ib_body.push_str(&emit_mma_n(
            ib * 4,
            ib * 32,
            0,
            n_tiles,
            &format!("I3X_{ib}"),
        ));
    }
    let store = mma_store_epilogue(Some("0f3E800000"), n_tiles);
    format!(
        r#"
.visible .entry mmq_iq3_xxs_tc(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u64 p_grid, .param .u64 p_ksigns, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
    .shared .align 4 .u32 s_grid[256];
    .shared .align 4 .u8 s_ksigns[128];
{decls}
    .reg .u32 %r_sg, %r_sks, %r_hib4, %r_hib8;
    .reg .f32 %f_da, %f_db;
    ld.param.u64 %rd_t0, [p_grid]; ld.param.u64 %rd_t1, [p_ksigns];
    mov.u32 %r_ltid, %tid.x;
    mul.wide.u32 %rd_w, %r_ltid, 4; add.u64 %rd_w, %rd_t0, %rd_w;
    mov.u32 %r_t0, s_grid; shl.b32 %r_t1, %r_ltid, 2; add.u32 %r_t0, %r_t0, %r_t1;
    ld.global.nc.u32 %r_t2, [%rd_w];     st.shared.u32 [%r_t0], %r_t2;
    ld.global.nc.u32 %r_t2, [%rd_w+512]; st.shared.u32 [%r_t0+512], %r_t2;
    cvt.u64.u32 %rd_w, %r_ltid; add.u64 %rd_w, %rd_t1, %rd_w; ld.global.nc.u8 %r_t2, [%rd_w];
    mov.u32 %r_t0, s_ksigns; add.u32 %r_t0, %r_t0, %r_ltid; st.shared.u8 [%r_t0], %r_t2;
    bar.sync 0;
{header}
    mov.u32 %r_sg, s_grid; mov.u32 %r_sks, s_ksigns;
    shr.u32 %r_t0, %r_tid, 1; setp.ne.u32 %p3, %r_t0, 0;
    and.b32 %r_hib4, %r_tid, 1; shl.b32 %r_hib4, %r_hib4, 2; shl.b32 %r_hib8, %r_hib4, 1;
    shl.b32 %r_t0, %r_tid, 2; cvt.u64.u32 %rd_t1, %r_t0;
    add.u64 %rd_xv, %rd_xv, %rd_t1;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nblk; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa]; cvt.f32.f16 %f_da, %h0;
    ld.global.nc.b16 %h1, [%rd_wb]; cvt.f32.f16 %f_db, %h1;
{ib_body}
    add.u64 %rd_wa, %rd_wa, 98; add.u64 %rd_wb, %rd_wb, 98;
    add.u64 %rd_xs, %rd_xs, 32; add.u64 %rd_xv, %rd_xv, 256;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}

fn ptx_mmq_iq3_s(n_tiles: usize) -> String {
    let decls = mma_common_decls(n_tiles, false);
    let header = mma_header(
        "    shr.u32 %r_nblk, %r_cols, 8;\n    mul.lo.u32 %r_rb_bytes, %r_nblk, 110;",
        n_tiles,
    );
    let sw_l = swar_sign("%r_t4", "%r_t5", "%r_t5", "%r_t6");
    let unpack_row = |wp: &str, out_lo: &str, out_hi: &str, fd: &str, df: &str, ib: u32| {
        let base = 2 + ib * 8;
        let qh_b = 66 + ib;
        let sn_b = 74 + ib * 4;
        let sb_b = 106 + (ib >> 1);
        let sb_sh = if ib & 1 != 0 { 4 } else { 0 };
        format!(
            r#"    ld.global.nc.u8 %r_t7, [{wp}+{qh_b}];
    ld.global.nc.u8 %r_t3, [{wp}+{sb_b}]; shr.u32 %r_t3, %r_t3, {sb_sh}; and.b32 %r_t3, %r_t3, 15; shl.b32 %r_t3, %r_t3, 1; or.b32 %r_t3, %r_t3, 1;
    cvt.rn.f32.u32 %ft0, %r_t3; mul.f32 {fd}, {df}, %ft0;
    // l_lo = 0 or 1
    ld.global.nc.u16 %r_t0, [{wp}+{base}]; ld.global.nc.u16 %r_t1, [{wp}+{}]; selp.u32 %r_t0, %r_t1, %r_t0, %p3;
    shr.u32 %r_t0, %r_t0, %r_hib8; and.b32 %r_t0, %r_t0, 255;
    shr.u32 %r_t2, %r_t7, %r_tid; shl.b32 %r_t2, %r_t2, 8; and.b32 %r_t2, %r_t2, 256; or.b32 %r_t0, %r_t0, %r_t2;
    shl.b32 %r_t0, %r_t0, 2; add.u32 %r_t0, %r_sg, %r_t0; ld.shared.u32 %r_t4, [%r_t0];
    ld.global.nc.u8 %r_t5, [{wp}+{sn_b}]; ld.global.nc.u8 %r_t1, [{wp}+{}]; selp.u32 %r_t5, %r_t1, %r_t5, %p3;
    shr.u32 %r_t5, %r_t5, %r_hib4; and.b32 %r_t5, %r_t5, 15;
    {sw_l} mov.u32 {out_lo}, %r_t4;
    // l_hi = 2 or 3 (qh bit is tid + 4!)
    ld.global.nc.u16 %r_t0, [{wp}+{}]; ld.global.nc.u16 %r_t1, [{wp}+{}]; selp.u32 %r_t0, %r_t1, %r_t0, %p3;
    shr.u32 %r_t0, %r_t0, %r_hib8; and.b32 %r_t0, %r_t0, 255;
    add.u32 %r_t3, %r_tid, 4; shr.u32 %r_t2, %r_t7, %r_t3; shl.b32 %r_t2, %r_t2, 8; and.b32 %r_t2, %r_t2, 256; or.b32 %r_t0, %r_t0, %r_t2;
    shl.b32 %r_t0, %r_t0, 2; add.u32 %r_t0, %r_sg, %r_t0; ld.shared.u32 %r_t4, [%r_t0];
    ld.global.nc.u8 %r_t5, [{wp}+{}]; ld.global.nc.u8 %r_t1, [{wp}+{}]; selp.u32 %r_t5, %r_t1, %r_t5, %p3;
    shr.u32 %r_t5, %r_t5, %r_hib4; and.b32 %r_t5, %r_t5, 15;
    {sw_l} mov.u32 {out_hi}, %r_t4;
"#,
            base + 2,
            sn_b + 1,
            base + 4,
            base + 6,
            sn_b + 2,
            sn_b + 3
        )
    };
    let mut ib_body = String::new();
    for ib in 0..8u32 {
        ib_body.push_str(&format!(
            "    // ib = {ib}\n{}{}",
            unpack_row("%rd_wa", "%a0", "%a2", "%fda", "%f_da", ib),
            unpack_row("%rd_wb", "%a1", "%a3", "%fdb", "%f_db", ib)
        ));
        ib_body.push_str(&emit_mma_n(
            ib * 4,
            ib * 32,
            0,
            n_tiles,
            &format!("I3S_{ib}"),
        ));
    }
    let store = mma_store_epilogue(None, n_tiles);
    format!(
        r#"
.visible .entry mmq_iq3_s_tc(
    .param .u64 p_w, .param .u64 p_xs, .param .u64 p_xv, .param .u64 p_y,
    .param .u64 p_grid, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_batch
) {{
    .shared .align 4 .u32 s_grid[512];
{decls}
    .reg .u32 %r_sg, %r_hib4, %r_hib8;
    .reg .f32 %f_da, %f_db;
    ld.param.u64 %rd_t0, [p_grid];
    mov.u32 %r_ltid, %tid.x;
    mul.wide.u32 %rd_w, %r_ltid, 4; add.u64 %rd_w, %rd_t0, %rd_w;
    mov.u32 %r_t0, s_grid; shl.b32 %r_t1, %r_ltid, 2; add.u32 %r_t0, %r_t0, %r_t1;
    ld.global.nc.u32 %r_t2, [%rd_w];      st.shared.u32 [%r_t0], %r_t2;
    ld.global.nc.u32 %r_t2, [%rd_w+512];  st.shared.u32 [%r_t0+512], %r_t2;
    ld.global.nc.u32 %r_t2, [%rd_w+1024]; st.shared.u32 [%r_t0+1024], %r_t2;
    ld.global.nc.u32 %r_t2, [%rd_w+1536]; st.shared.u32 [%r_t0+1536], %r_t2;
    bar.sync 0;
{header}
    mov.u32 %r_sg, s_grid;
    shr.u32 %r_t0, %r_tid, 1; setp.ne.u32 %p3, %r_t0, 0;
    and.b32 %r_hib4, %r_tid, 1; shl.b32 %r_hib4, %r_hib4, 2; shl.b32 %r_hib8, %r_hib4, 1;
    shl.b32 %r_t0, %r_tid, 2; cvt.u64.u32 %rd_t1, %r_t0;
    add.u64 %rd_xv, %rd_xv, %rd_t1;
    mov.u32 %r_k, 0;
K_LOOP:
    setp.ge.u32 %p0, %r_k, %r_nblk; @%p0 bra STORE;
    ld.global.nc.b16 %h0, [%rd_wa]; cvt.f32.f16 %f_da, %h0;
    ld.global.nc.b16 %h1, [%rd_wb]; cvt.f32.f16 %f_db, %h1;
{ib_body}
    add.u64 %rd_wa, %rd_wa, 110; add.u64 %rd_wb, %rd_wb, 110;
    add.u64 %rd_xs, %rd_xs, 32;  add.u64 %rd_xv, %rd_xv, 256;
    add.u32 %r_k, %r_k, 1; bra K_LOOP;
STORE:
{store}
DONE:
    ret;
}}
"#
    )
}
