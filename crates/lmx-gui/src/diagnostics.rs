//! Hardware Doctor, clean-room PTX oracle suite, and GPU/NVMe microbenchmarks
//! executed safely on the dedicated inference worker thread.

use lmx_core::math::{apply_rope_head, l2_norm_inplace, relu_sqr, rmsnorm, sigmoid, silu, softmax_inplace, softplus};
use lmx_core::planner::{system_ram_bytes, try_current_rss_bytes};
use lmx_core::quant::{dot_quant_f32, f16_to_f32, f32_to_f16};
use lmx_core::QuantType;
use lmx_cuda::{run_gpu_benchmarks, BenchReport, CudaContext, GpuKernels};
use lmx_io::DirectFileReader;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct DoctorReport {
    pub gpu_name: String,
    pub device_index: i32,
    pub sm: String,
    pub sm_count: i32,
    pub l2_cache_bytes: u64,
    pub free_vram: u64,
    pub total_vram: u64,
    pub driver_version: i32,
    pub peak_bw_gbs: f64,
    pub jit_ms: f64,
    pub total_ram: u64,
    pub avail_ram: u64,
    pub rss_now: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct OracleResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct GuiBenchReport {
    pub gpu: BenchReport,
    pub nvme_gbs: Option<f64>,
    pub nvme_unbuffered: bool,
    pub nvme_file: Option<String>,
}

pub fn run_doctor(ctx: &CudaContext, jit_ms: f64) -> DoctorReport {
    let (total_ram, avail_ram) = system_ram_bytes();
    DoctorReport {
        gpu_name: ctx.info.name.clone(),
        device_index: ctx.info.index,
        sm: format!("sm_{}{}", ctx.info.sm_major, ctx.info.sm_minor),
        sm_count: ctx.info.sm_count,
        l2_cache_bytes: ctx.info.l2_cache_bytes,
        free_vram: ctx.info.free_vram,
        total_vram: ctx.info.total_vram,
        driver_version: ctx.info.driver_version,
        peak_bw_gbs: ctx.info.peak_bandwidth_gbs,
        jit_ms,
        total_ram,
        avail_ram,
        rss_now: try_current_rss_bytes().ok(),
    }
}

pub fn run_bench(ctx: &CudaContext, kernels: &GpuKernels, nvme_file: Option<&Path>) -> Result<GuiBenchReport, String> {
    let gpu = run_gpu_benchmarks(ctx, kernels)?;
    let mut nvme_gbs = None;
    let mut nvme_unbuffered = false;
    let mut nvme_name = None;

    if let Some(fp) = nvme_file {
        if fp.is_file() {
            let reader = DirectFileReader::open(fp, true)?;
            nvme_unbuffered = reader.is_unbuffered();
            let chunk = 2 * 1024 * 1024usize;
            let max_off = reader.file_len().saturating_sub(chunk as u64);
            let mut buf = vec![0u8; chunk];
            let ops = 64usize;
            reader.reset_stats();
            let t0 = Instant::now();
            for i in 0..ops {
                let off = if max_off > 0 { ((i as u64 * 13_107_200) % max_off) & !4095 } else { 0 };
                reader.read_exact_at(off, &mut buf)?;
            }
            let s = t0.elapsed().as_secs_f64().max(1e-6);
            nvme_gbs = Some(((ops * chunk) as f64) / s / 1e9);
            nvme_name = fp.file_name().and_then(|s| s.to_str()).map(|s| s.to_string());
        }
    }

    Ok(GuiBenchReport {
        gpu,
        nvme_gbs,
        nvme_unbuffered,
        nvme_file: nvme_name,
    })
}

pub fn run_kernel_oracles(
    ctx: &CudaContext,
    k: &GpuKernels,
    mut on_result: impl FnMut(OracleResult),
) -> Result<Vec<OracleResult>, String> {
    let mut results = Vec::new();
    let mut check = |name: &str, got: &[f32], want: &[f32], tol: f32| {
        let mut max_err = 0.0f32;
        let mut bad = false;
        for (a, b) in got.iter().zip(want.iter()) {
            if !a.is_finite() {
                bad = true;
                break;
            }
            let e = (a - b).abs();
            if e > max_err {
                max_err = e;
            }
        }
        let passed = !bad && max_err <= tol;
        let detail = if bad {
            "NaN/Inf detected".to_string()
        } else {
            format!("max_err={max_err:.2e} (tol {tol:.0e})")
        };
        let r = OracleResult {
            name: name.to_string(),
            passed,
            detail,
        };
        on_result(r.clone());
        results.push(r);
    };

    // Elementwise
    let a: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.031).sin() * 2.0).collect();
    let b: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.073).cos() * 1.5).collect();
    let da = ctx.upload_vec_f32(&a)?;
    let db = ctx.upload_vec_f32(&b)?;
    let do_ = ctx.alloc(512 * 4)?;

    k.add_f32(do_.ptr, da.ptr, db.ptr, 512)?;
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    check("vec_add_f32", &ctx.download_vec_f32(&do_, 512)?, &want, 1e-5);

    k.silu_mul_f32(do_.ptr, da.ptr, db.ptr, 512)?;
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| silu(*x) * y).collect();
    check("vec_silu_mul_f32", &ctx.download_vec_f32(&do_, 512)?, &want, 1e-4);

    k.relu_sqr_f32(do_.ptr, da.ptr, 512)?;
    let want: Vec<f32> = a.iter().map(|x| relu_sqr(*x)).collect();
    check("vec_relu_sqr_f32", &ctx.download_vec_f32(&do_, 512)?, &want, 1e-5);

    let a_big: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.13).sin() * 40.0).collect();
    let da_big = ctx.upload_vec_f32(&a_big)?;
    k.relu_sqr_clamp_f32(do_.ptr, da_big.ptr, 512)?;
    let want: Vec<f32> = a_big
        .iter()
        .map(|&x| {
            let y = 16.0 * (x.max(0.0) / 16.0).tanh();
            y * y
        })
        .collect();
    check("vec_relu_sqr_clamp_f32", &ctx.download_vec_f32(&do_, 512)?, &want, 5e-3);

    k.sigmoid_mul_f32(do_.ptr, da.ptr, db.ptr, 512)?;
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * sigmoid(*y)).collect();
    check("vec_sigmoid_mul_f32", &ctx.download_vec_f32(&do_, 512)?, &want, 1e-4);

    k.zero_f32(do_.ptr, 512)?;
    check("vec_zero_f32", &ctx.download_vec_f32(&do_, 512)?, &vec![0.0f32; 512], 0.0);

    let sc_in: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.17).sin() * 180.0).collect();
    let d_sc = ctx.upload_vec_f32(&sc_in)?;
    let (lscale, lcap) = (0.19611613f32, 20.0f32);
    k.scale_softcap_f32(d_sc.ptr, lscale, lcap, 512)?;
    let want_sc: Vec<f32> = sc_in.iter().map(|&x| lcap * ((x * lscale) / lcap).tanh()).collect();
    check("vec_scale_softcap_f32", &ctx.download_vec_f32(&d_sc, 512)?, &want_sc, 5e-4);

    // gdp_gates_f32
    let gh_t = 24usize;
    let gr_t = 3usize;
    let alpha_raw: Vec<f32> = (0..gh_t).map(|i| (i as f32) * 1.4 - 12.0).collect();
    let dt_b: Vec<f32> = (0..gh_t).map(|i| (i as f32 * 0.3).sin() * 2.0).collect();
    let ssm_a: Vec<f32> = (0..gh_t).map(|i| -0.05 * ((i as f32) + 1.0)).collect();
    let beta_raw: Vec<f32> = (0..gh_t * gr_t).map(|i| (i as f32 * 0.23).cos() * 3.0).collect();
    let d_ar = ctx.upload_vec_f32(&alpha_raw)?;
    let d_dt = ctx.upload_vec_f32(&dt_b)?;
    let d_sa = ctx.upload_vec_f32(&ssm_a)?;
    let d_br = ctx.upload_vec_f32(&beta_raw)?;
    let d_go = ctx.alloc(gh_t * 4)?;
    let d_bo = ctx.alloc(gh_t * gr_t * 4)?;
    k.gdp_gates_f32(d_go.ptr, d_bo.ptr, d_ar.ptr, d_dt.ptr, d_sa.ptr, d_br.ptr, gh_t, gr_t, 0.0)?;
    let want_g: Vec<f32> = (0..gh_t).map(|i| softplus(alpha_raw[i] + dt_b[i]) * ssm_a[i]).collect();
    let want_b: Vec<f32> = beta_raw.iter().map(|&x| sigmoid(x)).collect();
    check("gdp_gates_f32(g)", &ctx.download_vec_f32(&d_go, gh_t)?, &want_g, 1e-3);
    check("gdp_gates_f32(beta)", &ctx.download_vec_f32(&d_bo, gh_t * gr_t)?, &want_b, 1e-4);

    // Norms & RoPE
    let mut want_rms = vec![0.0f32; 512];
    rmsnorm(&a, &b, 1e-5, &mut want_rms);
    k.rmsnorm_f32(do_.ptr, da.ptr, db.ptr, 1, 512, 1e-5)?;
    check("rmsnorm_f32", &ctx.download_vec_f32(&do_, 512)?, &want_rms, 1e-4);

    let mut want_l2 = a[..128].to_vec();
    l2_norm_inplace(&mut want_l2, 1e-6);
    let dl = ctx.upload_vec_f32(&a[..128])?;
    k.l2norm_heads_f32(dl.ptr, 128, 1, 1e-6)?;
    check("l2norm_heads_f32", &ctx.download_vec_f32(&dl, 128)?, &want_l2, 1e-5);

    let mut want_rope = a[..128].to_vec();
    apply_rope_head(&mut want_rope, 7, 128, 10000.0, true);
    let dr = ctx.upload_vec_f32(&a[..128])?;
    k.rope_f32(dr.ptr, 128, 1, 7, 128, 10000.0, true)?;
    check("rope_f32(neox)", &ctx.download_vec_f32(&dr, 128)?, &want_rope, 1e-4);

    // KV store + online softmax attention
    let (n_head, n_kv, hdim, seq) = (4usize, 2usize, 64usize, 5usize);
    let kc = ctx.alloc(16 * n_kv * hdim * 2)?;
    let vc = ctx.alloc(16 * n_kv * hdim * 2)?;
    let mut k_hist = Vec::new();
    let mut v_hist = Vec::new();
    for p in 0..seq {
        let kv_vec: Vec<f32> = (0..n_kv * hdim).map(|i| ((i + p * 17) as f32 * 0.13).sin()).collect();
        let vv_vec: Vec<f32> = (0..n_kv * hdim).map(|i| ((i + p * 23) as f32 * 0.19).cos()).collect();
        let dk = ctx.upload_vec_f32(&kv_vec)?;
        let dv = ctx.upload_vec_f32(&vv_vec)?;
        k.kv_store_f16(kc.ptr, vc.ptr, dk.ptr, dv.ptr, n_kv, hdim, 16, p)?;
        k_hist.push(kv_vec.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect::<Vec<f32>>());
        v_hist.push(vv_vec.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect::<Vec<f32>>());
    }
    let q_vec: Vec<f32> = (0..n_head * hdim).map(|i| (i as f32 * 0.09).sin()).collect();
    let dq = ctx.upload_vec_f32(&q_vec)?;
    let dao = ctx.alloc(n_head * hdim * 4)?;
    let sc = 1.0 / (hdim as f32).sqrt();
    k.attn_decode_f16(dao.ptr, dq.ptr, kc.ptr, vc.ptr, n_head, n_kv, hdim, seq, sc, 0)?;
    let mut want_ao = vec![0.0f32; n_head * hdim];
    for hi in 0..n_head {
        let kvh = hi / (n_head / n_kv);
        let mut scores = vec![0.0f32; seq];
        for p in 0..seq {
            let dot: f32 = (0..hdim).map(|d| q_vec[hi * hdim + d] * k_hist[p][kvh * hdim + d]).sum();
            scores[p] = dot * sc;
        }
        softmax_inplace(&mut scores);
        for d in 0..hdim {
            want_ao[hi * hdim + d] = (0..seq).map(|p| scores[p] * v_hist[p][kvh * hdim + d]).sum();
        }
    }
    check("attn_decode_f16", &ctx.download_vec_f32(&dao, n_head * hdim)?, &want_ao, 5e-3);

    // Argmax
    let mut lg = vec![-1.0f32; 4096];
    lg[2731] = 9.5;
    let dlg = ctx.upload_vec_f32(&lg)?;
    let dam = ctx.alloc(4)?;
    k.argmax_f32(dam.ptr, dlg.ptr, 4096)?;
    ctx.sync_compute()?;
    let mut am_b = [0u8; 4];
    ctx.download_sync(&mut am_b, dam.ptr)?;
    let am_idx = u32::from_le_bytes(am_b);
    check("argmax_f32", &[am_idx as f32], &[2731.0], 0.0);

    // 10 quantized GEMVs
    let (cols, rows) = (512usize, 8usize);
    let x_vec: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
    let dx = ctx.upload_vec_f32(&x_vec)?;
    let dy = ctx.alloc(rows * 4)?;
    for qt in [
        QuantType::F32,
        QuantType::F16,
        QuantType::BF16,
        QuantType::Q4_0,
        QuantType::Q8_0,
        QuantType::Q2_K,
        QuantType::Q4_K,
        QuantType::Q5_K,
        QuantType::Q6_K,
        QuantType::IQ2_XXS,
        QuantType::IQ2_XS,
        QuantType::IQ2_S,
        QuantType::IQ3_XXS,
        QuantType::IQ3_S,
        QuantType::IQ4_XS,
    ] {
        let rb = qt.row_bytes(cols);
        let mut raw = vec![0u8; rb * rows];
        let mut seed = 0x1234_5678_9ABC_DEF0u64 ^ (qt as u64 * 0x9E37);
        for (idx, byte) in raw.iter_mut().enumerate() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let v = (seed & 0xFF) as u8;
            let b_off = idx % rb;
            let is_scale_hi = match qt {
                QuantType::F16 | QuantType::BF16 => (b_off & 1) == 1,
                QuantType::F32 => (b_off & 3) == 3,
                QuantType::Q4_0 | QuantType::IQ4_NL | QuantType::Q2_0 => (b_off % 18) == 1,
                QuantType::Q8_0 => (b_off % 34) == 1,
                QuantType::Q2_K => (b_off % 84) == 81 || (b_off % 84) == 83,
                QuantType::Q4_K => (b_off % 144) == 1 || (b_off % 144) == 3,
                QuantType::Q5_K => (b_off % 176) == 1 || (b_off % 176) == 3,
                QuantType::Q6_K => (b_off % 210) == 209,
                QuantType::IQ2_XXS => (b_off % 66) == 1,
                QuantType::IQ2_XS => (b_off % 74) == 1,
                QuantType::IQ2_S => (b_off % 82) == 1,
                QuantType::IQ3_XXS => (b_off % 98) == 1,
                QuantType::IQ3_S => (b_off % 110) == 1,
                QuantType::IQ4_XS => (b_off % 136) == 1,
            };
            *byte = if is_scale_hi {
                match qt {
                    QuantType::F32 => 0x3D,
                    QuantType::BF16 => 0x3E,
                    _ => 0x34,
                }
            } else {
                v
            };
        }
        let mut x_q8_ref = vec![0.0f32; cols];
        for (xi, xo) in x_vec.chunks(32).zip(x_q8_ref.chunks_mut(32)) {
            let amax = xi.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            for (a, b) in xi.iter().zip(xo.iter_mut()) {
                *b = ((a * inv).round_ties_even().clamp(-127.0, 127.0)) * d;
            }
        }
        let use_q8 = matches!(
            qt,
            QuantType::Q5_K
                | QuantType::IQ2_XXS
                | QuantType::IQ2_XS
                | QuantType::IQ2_S
                | QuantType::IQ3_XXS
                | QuantType::IQ3_S
                | QuantType::IQ4_XS
        );
        let ref_x = if use_q8 { &x_q8_ref } else { &x_vec };
        let want: Vec<f32> = (0..rows).map(|r| dot_quant_f32(qt, &raw[r * rb..(r + 1) * rb], ref_x)).collect();
        let dw = ctx.upload_bytes(&raw)?;
        k.gemv(qt, dw.ptr, dx.ptr, dy.ptr, rows, cols)?;
        check(&format!("gemv_{}", qt.name()), &ctx.download_vec_f32(&dy, rows)?, &want, if use_q8 { 5e-2 } else { 1e-2 });
    }

    // AXPY + MQA 256 + realistic Mistral shapes
    let aa: Vec<f32> = (0..768).map(|i| (i as f32 * 0.03).sin()).collect();
    let bb: Vec<f32> = (0..768).map(|i| (i as f32 * 0.05).cos()).collect();
    let da = ctx.upload_vec_f32(&aa)?;
    let db = ctx.upload_vec_f32(&bb)?;
    let dc = ctx.alloc(768 * 4)?;
    k.axpy_f32(dc.ptr, da.ptr, db.ptr, 3.16, 768)?;
    let want: Vec<f32> = aa.iter().zip(&bb).map(|(x, y)| x + 3.16 * y).collect();
    check("vec_axpy_f32(768)", &ctx.download_vec_f32(&dc, 768)?, &want, 1e-4);

    let (nh, nk, hd, sq) = (16usize, 1usize, 256usize, 5usize);
    let kc = ctx.alloc(16 * nk * hd * 2)?;
    let vc = ctx.alloc(16 * nk * hd * 2)?;
    let mut kh = Vec::new();
    let mut vh = Vec::new();
    for p in 0..sq {
        let kv: Vec<f32> = (0..hd).map(|i| ((i + p * 31) as f32 * 0.07).sin()).collect();
        let vv: Vec<f32> = (0..hd).map(|i| ((i + p * 19) as f32 * 0.11).cos()).collect();
        let dk = ctx.upload_vec_f32(&kv)?;
        let dv = ctx.upload_vec_f32(&vv)?;
        k.kv_store_f16(kc.ptr, vc.ptr, dk.ptr, dv.ptr, nk, hd, 16, p)?;
        kh.push(kv.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect::<Vec<f32>>());
        vh.push(vv.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect::<Vec<f32>>());
    }
    let qv: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.05).sin()).collect();
    let dq = ctx.upload_vec_f32(&qv)?;
    let dao = ctx.alloc(nh * hd * 4)?;
    let sc = 1.0 / (hd as f32).sqrt();
    k.attn_decode_f16(dao.ptr, dq.ptr, kc.ptr, vc.ptr, nh, nk, hd, sq, sc, 0)?;
    let mut want_ao = vec![0.0f32; nh * hd];
    for hi in 0..nh {
        let mut scores = vec![0.0f32; sq];
        for p in 0..sq {
            scores[p] = (0..hd).map(|d| qv[hi * hd + d] * kh[p][d]).sum::<f32>() * sc;
        }
        softmax_inplace(&mut scores);
        for d in 0..hd {
            want_ao[hi * hd + d] = (0..sq).map(|p| scores[p] * vh[p][d]).sum();
        }
    }
    check("attn_mqa_256", &ctx.download_vec_f32(&dao, nh * hd)?, &want_ao, 5e-3);

    for (qt, r, c) in [
        (QuantType::IQ2_XXS, 16usize, 4096usize),
        (QuantType::IQ2_XXS, 16, 768),
        (QuantType::Q2_K, 16, 4096),
        (QuantType::Q5_K, 16, 3072),
    ] {
        let rb = qt.row_bytes(c);
        let mut raw = vec![0u8; rb * r];
        let mut seed = 0xDEAD_BEEF_u64 ^ (c as u64);
        for (idx, byte) in raw.iter_mut().enumerate() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b_off = idx % rb;
            let hi = match qt {
                QuantType::IQ2_XXS => (b_off % 66) == 1,
                QuantType::Q2_K => (b_off % 84) == 81 || (b_off % 84) == 83,
                QuantType::Q5_K => (b_off % 176) == 1 || (b_off % 176) == 3,
                _ => false,
            };
            *byte = if hi { 0x30 } else { (seed >> 24) as u8 };
        }
        let xv: Vec<f32> = (0..c).map(|i| (i as f32 * 0.03).sin() * 0.3).collect();
        let dxv = ctx.upload_vec_f32(&xv)?;
        let dw = ctx.upload_bytes(&raw)?;
        let dy = ctx.alloc(r * 4)?;
        k.gemv(qt, dw.ptr, dxv.ptr, dy.ptr, r, c)?;
        let use_q8 = matches!(qt, QuantType::Q5_K | QuantType::IQ2_XXS);
        let mut xr = vec![0.0f32; c];
        if use_q8 {
            for (xi, xo) in xv.chunks(32).zip(xr.chunks_mut(32)) {
                let amax = xi.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d = amax / 127.0;
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                for (a, b) in xi.iter().zip(xo.iter_mut()) {
                    *b = ((a * inv).round_ties_even().clamp(-127.0, 127.0)) * d;
                }
            }
        } else {
            xr.copy_from_slice(&xv);
        }
        let want: Vec<f32> = (0..r).map(|ri| dot_quant_f32(qt, &raw[ri * rb..(ri + 1) * rb], &xr)).collect();
        check(&format!("gemv_{}_{}x{}", qt.name(), r, c), &ctx.download_vec_f32(&dy, r)?, &want, if use_q8 { 5e-2 } else { 1e-2 });
    }

    // Conv1D + GDN gated RMS + HC read/write + GDN step
    let (ch, ck) = (8usize, 4usize);
    let cw: Vec<f32> = (0..ch * ck).map(|i| (i as f32 * 0.21).sin() * 0.4).collect();
    let mut st = vec![0.0f32; ch * (ck - 1)];
    let x1: Vec<f32> = (0..ch).map(|i| (i as f32 * 0.37).cos()).collect();
    let dcw = ctx.upload_vec_f32(&cw)?;
    let dst = ctx.upload_vec_f32(&st)?;
    let dout = ctx.alloc(ch * 4)?;
    let dxv = ctx.upload_vec_f32(&x1)?;
    k.conv1d_silu_step_f32(dout.ptr, dst.ptr, dxv.ptr, dcw.ptr, ch, ck)?;
    let mut want_c = vec![0.0f32; ch];
    for c in 0..ch {
        let mut s = 0.0f32;
        for j in 0..ck - 1 {
            s += st[c * (ck - 1) + j] * cw[c * ck + j];
        }
        s += x1[c] * cw[c * ck + (ck - 1)];
        want_c[c] = silu(s);
        st[c * (ck - 1) + ck - 2] = x1[c];
    }
    check("conv1d_silu_step_f32", &ctx.download_vec_f32(&dout, ch)?, &want_c, 1e-4);

    let (vd, nh) = (64usize, 4usize);
    let gx: Vec<f32> = (0..vd * nh).map(|i| (i as f32 * 0.13).sin()).collect();
    let gz: Vec<f32> = (0..vd * nh).map(|i| (i as f32 * 0.17).cos()).collect();
    let gw: Vec<f32> = (0..vd * nh).map(|i| 0.5 + (i as f32 * 0.07).sin() * 0.3).collect();
    let dgx = ctx.upload_vec_f32(&gx)?;
    let dgz = ctx.upload_vec_f32(&gz)?;
    let dgw = ctx.upload_vec_f32(&gw)?;
    let dgo = ctx.alloc(vd * nh * 4)?;
    k.gdn_gated_rms_silu_f32(dgo.ptr, dgx.ptr, dgz.ptr, dgw.ptr, vd, nh, 1e-5)?;
    let mut want_gr = vec![0.0f32; vd * nh];
    for hi in 0..nh {
        let s = hi * vd;
        let prod: Vec<f32> = (0..vd).map(|j| gx[s + j] * silu(gz[s + j])).collect();
        rmsnorm(&prod, &gw[s..s + vd], 1e-5, &mut want_gr[s..s + vd]);
    }
    check("gdn_gated_rms_silu_f32", &ctx.download_vec_f32(&dgo, vd * nh)?, &want_gr, 1e-4);

    let (ns, ne) = (3usize, 64usize);
    let streams: Vec<f32> = (0..ns * ne).map(|i| (i as f32 * 0.11).sin()).collect();
    let rw = vec![0.2f32, 0.5, 0.3];
    let ww = vec![0.1f32, -0.4, 0.7];
    let mix = vec![0.9f32, 0.05, 0.0, 0.0, 0.88, 0.03, 0.02, 0.0, 0.94];
    let upd: Vec<f32> = (0..ne).map(|i| (i as f32 * 0.19).cos()).collect();
    let dstr = ctx.upload_vec_f32(&streams)?;
    let drw = ctx.upload_vec_f32(&rw)?;
    let dww = ctx.upload_vec_f32(&ww)?;
    let dmix = ctx.upload_vec_f32(&mix)?;
    let dupd = ctx.upload_vec_f32(&upd)?;
    let dhro = ctx.alloc(ne * 4)?;
    k.hc_read_f32(dhro.ptr, dstr.ptr, drw.ptr, ns, ne)?;
    let want_hr: Vec<f32> = (0..ne).map(|d| (0..ns).map(|s| rw[s] * streams[s * ne + d]).sum()).collect();
    check("hc_read_f32", &ctx.download_vec_f32(&dhro, ne)?, &want_hr, 1e-5);
    k.hc_write_f32(dstr.ptr, dmix.ptr, dww.ptr, dupd.ptr, ns, ne)?;
    let mut want_hw = vec![0.0f32; ns * ne];
    for d in 0..ne {
        for s in 0..ns {
            let mut v = ww[s] * upd[d];
            for j in 0..ns {
                v += mix[s * ns + j] * streams[j * ne + d];
            }
            want_hw[s * ne + d] = v;
        }
    }
    check("hc_write_f32", &ctx.download_vec_f32(&dstr, ns * ne)?, &want_hw, 1e-5);

    let (gd, gv, gh) = (32usize, 16usize, 2usize);
    let mut s_cpu = vec![0.0f32; gh * gv * gd];
    let q_g: Vec<f32> = (0..gh * gd).map(|i| (i as f32 * 0.1).sin() * 0.2).collect();
    let k_g: Vec<f32> = (0..gh * gd).map(|i| (i as f32 * 0.15).cos() * 0.2).collect();
    let v_g: Vec<f32> = (0..gh * gv).map(|i| (i as f32 * 0.2).sin()).collect();
    let g_g = vec![-0.1f32, -0.3f32];
    let b_g = vec![0.5f32, 0.8f32];
    let ds = ctx.upload_vec_f32(&s_cpu)?;
    let dqg = ctx.upload_vec_f32(&q_g)?;
    let dkg = ctx.upload_vec_f32(&k_g)?;
    let dvg = ctx.upload_vec_f32(&v_g)?;
    let dgg = ctx.upload_vec_f32(&g_g)?;
    let dbg = ctx.upload_vec_f32(&b_g)?;
    let dog = ctx.alloc(gh * gv * 4)?;
    k.gdn_step_f32(dog.ptr, ds.ptr, dqg.ptr, dkg.ptr, dvg.ptr, dgg.ptr, dbg.ptr, gd, gv, gh, gh)?;
    let mut want_gdn = vec![0.0f32; gh * gv];
    for hi in 0..gh {
        let dec = g_g[hi].exp();
        for row in 0..gv {
            let base = (hi * gv + row) * gd;
            let mut kv_mem = 0.0f32;
            for j in 0..gd {
                s_cpu[base + j] *= dec;
                kv_mem += s_cpu[base + j] * k_g[hi * gd + j];
            }
            let delta = b_g[hi] * (v_g[hi * gv + row] - kv_mem);
            let mut out = 0.0f32;
            for j in 0..gd {
                s_cpu[base + j] += delta * k_g[hi * gd + j];
                out += s_cpu[base + j] * q_g[hi * gd + j];
            }
            want_gdn[hi * gv + row] = out;
        }
    }
    check("gdn_step_f32", &ctx.download_vec_f32(&dog, gh * gv)?, &want_gdn, 1e-4);

    Ok(results)
}
