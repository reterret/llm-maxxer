//! LLM Maxxer CLI: Big models. Tiny RAM. Pure Rust.

use lmx_core::math::{apply_rope_head, l2_norm_inplace, relu_sqr, rmsnorm, sigmoid, silu, softmax_inplace, softplus};
use lmx_core::planner::{format_bytes, system_ram_bytes, try_current_rss_bytes, try_peak_rss_bytes, MemoryTierPlan, TierConfig};
use lmx_core::quant::{dot_quant_f32, f16_to_f32, f32_to_f16};
use lmx_core::{KvQuant, QuantType};
use lmx_cuda::{run_gpu_benchmarks, CudaContext, GpuKernels};
use lmx_io::{ChatMessage, DirectFileReader, GgufFile};
use lmx_models::{repeat_penalty_pairs, Engine, GenStats, RunOptions, Sampler, SamplerConfig};
use serde_json::{json, Value};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;

const TAGLINE: &str = "Big models. Tiny RAM. Pure Rust.";

fn display_byte_probe(probe: Result<u64, String>) -> String {
    probe.map(format_bytes).unwrap_or_else(|_| "unavailable".to_string())
}

fn probe_mb(probe: Result<u64, String>) -> Option<f64> {
    probe.ok().map(|bytes| bytes as f64 / (1024.0 * 1024.0))
}

fn print_help() {
    println!(
        "LLM Maxxer v{} — {TAGLINE}
Pure-Rust local dense & MoE inference engine for RTX 5070 (Blackwell sm_120) with Direct-NVMe streaming.
Public domain under The Unlicense.

USAGE:
  llm-maxxer doctor
  llm-maxxer bench [--file <path.gguf>]
  llm-maxxer test-kernels
  llm-maxxer inspect <model.gguf> [--vram-mb N] [--ram-cap-mb N]
  llm-maxxer run -m <model.gguf> -p <prompt> [OPTIONS]
  llm-maxxer chat -m <model.gguf> [OPTIONS]
  llm-maxxer serve -m <model.gguf> [--host 127.0.0.1] [--port 8080] [OPTIONS]

OPTIONS:
  -m, --model <path>       Path to GGUF model (first shard auto-discovers multi-part files)
  -p, --prompt <text>      Prompt text for `run`
  --n-predict <N>          Max generated tokens (default: 128)
  --temp <F>               Sampling temperature (default: 0.0 = greedy GPU argmax)
  --top-k <N>              Top-K filter (default: 40)
  --top-p <F>              Top-P nucleus filter (default: 0.95)
  --repeat-penalty <F>     Repeat penalty (default: 1.0 = disabled for fast greedy)
  --ctx <N>                Max context length (default: 8192)
  --kv <TYPE>              KV cache quant: f16 | q8_0 | q4_0 (default: f16)
  --no-spec                Disable adaptive Prompt Lookup speculative decoding
  --vram-mb <N>            VRAM budget in MiB (default: auto, the card minus 384)
  --ram-cap-mb <N>         Hard host RAM pool ceiling in MiB (default: 512)
  --chat                   Apply model chat template in `run`
  --no-direct-io           Disable FILE_FLAG_NO_BUFFERING / O_DIRECT
  --json                   Emit JSON telemetry summary on stderr (or stdout for bench)
  --device <N>             CUDA device index (default: 0)",
        env!("CARGO_PKG_VERSION")
    );
}

fn flag_val(args: &[String], names: &[&str]) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        for n in names {
            if args[i] == *n && i + 1 < args.len() {
                return Some(args[i + 1].clone());
            }
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], names: &[&str]) -> bool {
    args.iter().any(|a| names.iter().any(|n| a == n))
}

fn cmd_doctor(device: i32) -> Result<(), String> {
    println!("LLM Maxxer Doctor — {TAGLINE}");
    let (tot_ram, avail_ram) = system_ram_bytes();
    println!(
        "Host RAM : {} total | {} available | RSS now: {}",
        format_bytes(tot_ram),
        format_bytes(avail_ram),
        display_byte_probe(try_current_rss_bytes())
    );
    let ctx = CudaContext::new(device)?;
    let info = &ctx.info;
    println!("GPU      : {} (index {})", info.name, info.index);
    println!(
        "Arch     : sm_{}{} ({} SMs, L2 {})",
        info.sm_major,
        info.sm_minor,
        info.sm_count,
        format_bytes(info.l2_cache_bytes)
    );
    println!(
        "VRAM     : {} free / {} total (driver {})",
        format_bytes(info.free_vram),
        format_bytes(info.total_vram),
        info.driver_version
    );
    if info.peak_bandwidth_gbs > 0.0 {
        println!("Peak BW  : {:.1} GB/s (theoretical)", info.peak_bandwidth_gbs);
    }
    let t0 = Instant::now();
    let _k = GpuKernels::compile(&ctx)?;
    let kernel_count = lmx_cuda::ptx::build_ptx_source(info.sm_major, info.sm_minor)
        .matches(".visible .entry")
        .count();
    println!("PTX JIT  : {kernel_count} clean-room kernels compiled in {:.1} ms (zero nvcc!)", t0.elapsed().as_secs_f64() * 1000.0);
    Ok(())
}

fn cmd_bench(device: i32, nvme_file: Option<String>, as_json: bool) -> Result<(), String> {
    let ctx = CudaContext::new(device)?;
    let kernels = GpuKernels::compile(&ctx)?;
    let rep = run_gpu_benchmarks(&ctx, &kernels)?;

    let mut nvme_gbs = 0.0f64;
    let mut nvme_unbuffered = false;
    if let Some(ref fp) = nvme_file {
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
        let s = t0.elapsed().as_secs_f64();
        nvme_gbs = ((ops * chunk) as f64) / s / 1e9;
    }

    if as_json {
        let gemv_json: Vec<Value> = rep
            .gemvs
            .iter()
            .map(|g| {
                json!({
                    "quant": g.quant,
                    "rows": g.rows,
                    "cols": g.cols,
                    "us": (g.us * 100.0).round() / 100.0,
                    "eff_gbs": (g.eff_gbs * 10.0).round() / 10.0
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "gpu_name": rep.gpu_name,
                "sm": rep.sm,
                "vram_bw_gbs": (rep.vram_bw_gbs * 10.0).round() / 10.0,
                "pcie_h2d_gbs": (rep.pcie_h2d_gbs * 100.0).round() / 100.0,
                "gemvs": gemv_json,
                "nvme_direct_gbs": (nvme_gbs * 100.0).round() / 100.0,
                "nvme_unbuffered": nvme_unbuffered
            }))
            .unwrap()
        );
        return Ok(());
    }

    println!("LLM Maxxer Bench — {} ({})", rep.gpu_name, rep.sm);
    println!("  GDDR7 copy bandwidth (64 MiB v4) : {:>7.1} GB/s", rep.vram_bw_gbs);
    println!("  Pinned PCIe H2D DMA (32 MiB)     : {:>7.2} GB/s", rep.pcie_h2d_gbs);
    for g in &rep.gemvs {
        println!(
            "  GEMV {:7} ({}x{})        : {:>7.1} us  ({:>6.1} GB/s eff.)",
            g.quant, g.rows, g.cols, g.us, g.eff_gbs
        );
    }
    if nvme_file.is_some() {
        println!(
            "  Direct-NVMe read (unbuf={:<5})   : {:>7.2} GB/s",
            nvme_unbuffered, nvme_gbs
        );
    }
    Ok(())
}

fn cmd_inspect(path: &str, vram_mb: u64, ram_cap_mb: u64) -> Result<(), String> {
    // Inspection also works without a GPU, planning for a 12 GB card then.
    let total_vram = CudaContext::new(0).and_then(|c| c.try_mem_info()).map(|m| m.1).unwrap_or(12 << 30);
    let vram_mb = lmx_models::resolve_vram_budget_mb(vram_mb, total_vram);
    let g = GgufFile::open(path)?;
    let (trunk, exp_tot, n_exp, slot_b) = g.split_trunk_and_experts();
    let plan = MemoryTierPlan::compute(
        trunk,
        exp_tot,
        slot_b,
        n_exp,
        TierConfig {
            vram_budget_bytes: vram_mb * 1024 * 1024,
            ram_cap_bytes: ram_cap_mb * 1024 * 1024,
            kv_reserve_bytes: 256 * 1024 * 1024,
            workspace_reserve_bytes: 256 * 1024 * 1024,
        },
    );

    println!("=== LLM Maxxer Model Inspector ===");
    println!("Name         : {}", g.model_name());
    println!("Architecture : {}", g.arch());
    println!("Shards       : {} ({} tensors, GGUF v{})", g.shard_paths.len(), g.tensors.len(), g.version);
    println!("Total size   : {}", format_bytes(g.total_tensor_bytes));
    println!("Layers       : {}", g.get_arch_usize("block_count").unwrap_or(0));
    println!("Embedding    : {}", g.get_arch_usize("embedding_length").unwrap_or(0));
    if let Some(ec) = g.get_arch_usize("expert_count") {
        let eu = g.get_arch_usize("expert_used_count").unwrap_or(0);
        println!("MoE Experts  : {ec} total, {eu} active/token");
    }
    if let Some(loops) = g.get_arch_usize("num_loops") {
        if loops > 1 {
            println!("Weight Loops : {loops}x");
        }
    }
    println!("\nQuant breakdown:");
    for (nm, cnt, b) in g.quant_histogram() {
        println!("  {:10} {:>4} tensors   {}", nm, cnt, format_bytes(b));
    }
    println!("\n3-Tier Placement Plan (idealized byte-tier estimate; VRAM {} MiB | Hard RAM Cap {} MiB):", vram_mb, ram_cap_mb);
    println!("  Runtime headroom, RSS availability, and indivisible-pack constraints are checked at load.");
    println!("  Trunk total   : {} (estimated tiers; runtime packs are measured at load)", format_bytes(plan.trunk_bytes));
    println!("  -> Trunk VRAM : {}", format_bytes(plan.trunk_vram_bytes));
    println!("  -> Trunk RAM  : {}", format_bytes(plan.trunk_ram_bytes));
    println!("  -> Trunk NVMe : {}", format_bytes(plan.trunk_ssd_bytes));
    println!("  Experts total : {} ({} experts @ {})", format_bytes(plan.expert_total_bytes), plan.total_experts, format_bytes(plan.expert_slot_bytes));
    println!("  -> Expert VRAM: {} experts ({})", plan.vram_expert_slots, format_bytes(plan.vram_expert_bytes));
    println!("  -> Expert RAM : {} experts ({})", plan.ram_expert_slots, format_bytes(plan.ram_expert_bytes));
    println!("  -> Expert NVMe: {} experts ({})", plan.nvme_only_experts, format_bytes(plan.nvme_only_bytes));
    println!("  Mode          : {}", if plan.full_vram() { "FULL VRAM (idealized estimate)" } else { "TIERED VRAM + PINNED RAM + DIRECT-NVME STREAM (idealized estimate)" });
    println!("Inspector RSS : {}", display_byte_probe(try_current_rss_bytes()));
    Ok(())
}

/// The head_dim=128 flash kernels split positions across warps, so they need sequences long
/// enough to fill every warp, run the unrolled loop and leave a remainder. f16 is checked
/// against the CPU; quantized decode is checked against the 4-warp prefill kernel.
fn flash_long_context_oracles(
    ctx: &CudaContext,
    k: &GpuKernels,
    check_close: &dyn Fn(&str, &[f32], &[f32], f32) -> Result<(), String>,
) -> Result<(), String> {
    let (nh, nk, hd, max_c) = (8usize, 2usize, 128usize, 1024usize);
    let sc = 1.0 / (hd as f32).sqrt();
    let kv = |p: usize, i: usize, step: f32| ((i * 3 + p * 17) as f32 * step).sin();
    let q: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.09).sin() * 1.7).collect();
    let dq = ctx.upload_vec_f32(&q)?;
    let out = ctx.alloc(nh * hd * 4)?;
    for kvq in [KvQuant::F16, KvQuant::Q8_0, KvQuant::Q4_0] {
        let bytes = if kvq == KvQuant::F16 { max_c * nk * hd * 2 } else { kvq.cache_bytes(max_c, nk, hd) };
        let (kc, vc) = (ctx.alloc(bytes)?, ctx.alloc(bytes)?);
        let (mut kh, mut vh) = (Vec::new(), Vec::new());
        for p in 0..1000 {
            let kk: Vec<f32> = (0..nk * hd).map(|i| kv(p, i, 0.013)).collect();
            let vv: Vec<f32> = (0..nk * hd).map(|i| kv(p, i, 0.019)).collect();
            let (dk, dv) = (ctx.upload_vec_f32(&kk)?, ctx.upload_vec_f32(&vv)?);
            k.kv_store_q(kvq, kc.ptr, vc.ptr, dk.ptr, dv.ptr, nk, hd, max_c, p)?;
            ctx.sync_compute()?;
            kh.push(kk.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect::<Vec<f32>>());
            vh.push(vv.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect::<Vec<f32>>());
        }
        for (seq, window) in [(1usize, 0usize), (17, 0), (63, 0), (64, 0), (65, 0), (333, 0), (1000, 0), (1000, 300)] {
            let want = if kvq == KvQuant::F16 {
                let first = if window > 0 && seq > window { seq - window } else { 0 };
                let mut want = vec![0.0f32; nh * hd];
                for h in 0..nh {
                    let kvh = h / (nh / nk) * hd;
                    let mut score: Vec<f32> = (first..seq)
                        .map(|p| (0..hd).map(|d| q[h * hd + d] * kh[p][kvh + d]).sum::<f32>() * sc)
                        .collect();
                    softmax_inplace(&mut score);
                    for d in 0..hd {
                        want[h * hd + d] = (first..seq).map(|p| score[p - first] * vh[p][kvh + d]).sum();
                    }
                }
                want
            } else {
                k.attn_prefill_batch_q(kvq, out.ptr, dq.ptr, kc.ptr, vc.ptr, nh, nk, hd, seq - 1, 1, sc, window)?;
                ctx.download_vec_f32(&out, nh * hd)?
            };
            k.attn_decode_q(kvq, out.ptr, dq.ptr, kc.ptr, vc.ptr, nh, nk, hd, seq, sc, window)?;
            let by_len = ctx.download_vec_f32(&out, nh * hd)?;
            check_close(&format!("flash_decode_{kvq:?}_s{seq}_w{window}"), &by_len, &want, 5e-3)?;
            let pos = ctx.upload_bytes(&((seq - 1) as u32).to_le_bytes())?;
            k.attn_decode_dpos_q(kvq, out.ptr, dq.ptr, kc.ptr, vc.ptr, nh, nk, hd, pos.ptr, sc, window)?;
            let by_pos = ctx.download_vec_f32(&out, nh * hd)?;
            check_close(&format!("flash_dpos_{kvq:?}_s{seq}_w{window}"), &by_pos, &want, 5e-3)?;
        }
    }
    Ok(())
}

fn cmd_test_kernels(device: i32) -> Result<(), String> {
    let ctx = CudaContext::new(device)?;
    let k = GpuKernels::compile(&ctx)?;
    println!("Testing clean-room PTX kernels on {} (sm_{}{})...", ctx.info.name, ctx.info.sm_major, ctx.info.sm_minor);

    let check_close = |name: &str, got: &[f32], want: &[f32], tol: f32| -> Result<(), String> {
        let mut max_err = 0.0f32;
        for (a, b) in got.iter().zip(want.iter()) {
            let e = (a - b).abs();
            if e > max_err {
                max_err = e;
            }
            if !a.is_finite() {
                return Err(format!("{name}: NaN/Inf detected"));
            }
        }
        if max_err > tol {
            return Err(format!("{name} FAILED: max_err={max_err:.6} > tol={tol}"));
        }
        println!("  [PASS] {:24} max_err={:.2e}", name, max_err);
        Ok(())
    };

    // 1. Elementwise ops
    let a: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.031).sin() * 2.0).collect();
    let b: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.073).cos() * 1.5).collect();
    let da = ctx.upload_vec_f32(&a)?;
    let db = ctx.upload_vec_f32(&b)?;
    let do_ = ctx.alloc(512 * 4)?;

    k.add_f32(do_.ptr, da.ptr, db.ptr, 512)?;
    let want_add: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    check_close("vec_add_f32", &ctx.download_vec_f32(&do_, 512)?, &want_add, 1e-5)?;

    k.silu_mul_f32(do_.ptr, da.ptr, db.ptr, 512)?;
    let want_sm: Vec<f32> = a.iter().zip(&b).map(|(x, y)| silu(*x) * y).collect();
    check_close("vec_silu_mul_f32", &ctx.download_vec_f32(&do_, 512)?, &want_sm, 1e-4)?;

    k.relu_sqr_f32(do_.ptr, da.ptr, 512)?;
    let want_rs: Vec<f32> = a.iter().map(|x| relu_sqr(*x)).collect();
    check_close("vec_relu_sqr_f32", &ctx.download_vec_f32(&do_, 512)?, &want_rs, 1e-5)?;

    let a_big: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.13).sin() * 40.0).collect();
    let da_big = ctx.upload_vec_f32(&a_big)?;
    k.relu_sqr_clamp_f32(do_.ptr, da_big.ptr, 512)?;
    let want_rsc: Vec<f32> = a_big
        .iter()
        .map(|&x| {
            let y = 16.0 * (x.max(0.0) / 16.0).tanh();
            y * y
        })
        .collect();
    // tanh.approx.f32 has ~1e-5 relative error; at peak output 256.0 that is ~3e-3 abs.
    check_close("vec_relu_sqr_clamp_f32", &ctx.download_vec_f32(&do_, 512)?, &want_rsc, 5e-3)?;

    k.sigmoid_mul_f32(do_.ptr, da.ptr, db.ptr, 512)?;
    let want_sg: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * sigmoid(*y)).collect();
    check_close("vec_sigmoid_mul_f32", &ctx.download_vec_f32(&do_, 512)?, &want_sg, 1e-4)?;

    k.zero_f32(do_.ptr, 512)?;
    check_close("vec_zero_f32", &ctx.download_vec_f32(&do_, 512)?, &vec![0.0f32; 512], 0.0)?;

    let sc_in: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.17).sin() * 180.0).collect();
    let d_sc = ctx.upload_vec_f32(&sc_in)?;
    let (lscale, lcap) = (0.19611613f32, 20.0f32);
    k.scale_softcap_f32(d_sc.ptr, lscale, lcap, 512)?;
    let want_sc: Vec<f32> = sc_in.iter().map(|&x| lcap * ((x * lscale) / lcap).tanh()).collect();
    check_close("vec_scale_softcap_f32", &ctx.download_vec_f32(&d_sc, 512)?, &want_sc, 5e-4)?;

    // gdp_gates_f32 (h=24, r=3)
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
    check_close("gdp_gates_f32(g)", &ctx.download_vec_f32(&d_go, gh_t)?, &want_g, 1e-3)?;
    check_close("gdp_gates_f32(beta)", &ctx.download_vec_f32(&d_bo, gh_t * gr_t)?, &want_b, 1e-4)?;

    // 2. RMSNorm + L2 norm + RoPE
    let mut want_rms = vec![0.0f32; 512];
    rmsnorm(&a, &b, 1e-5, &mut want_rms);
    k.rmsnorm_f32(do_.ptr, da.ptr, db.ptr, 1, 512, 1e-5)?;
    check_close("rmsnorm_f32", &ctx.download_vec_f32(&do_, 512)?, &want_rms, 1e-4)?;

    let mut want_l2 = a[..128].to_vec();
    l2_norm_inplace(&mut want_l2, 1e-6);
    let dl = ctx.upload_vec_f32(&a[..128])?;
    k.l2norm_heads_f32(dl.ptr, 128, 1, 1e-6)?;
    check_close("l2norm_heads_f32", &ctx.download_vec_f32(&dl, 128)?, &want_l2, 1e-5)?;

    let mut want_rope = a[..128].to_vec();
    apply_rope_head(&mut want_rope, 7, 128, 10000.0, true);
    let dr = ctx.upload_vec_f32(&a[..128])?;
    k.rope_f32(dr.ptr, 128, 1, 7, 128, 10000.0, true)?;
    check_close("rope_f32(neox)", &ctx.download_vec_f32(&dr, 128)?, &want_rope, 1e-4)?;

    // 3. KV store + online softmax attention decode
    let n_head = 4usize;
    let n_kv = 2usize;
    let hdim = 64usize;
    let seq = 5usize;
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
    check_close("attn_decode_f16", &ctx.download_vec_f32(&dao, n_head * hdim)?, &want_ao, 5e-3)?;

    // 4. Argmax
    let mut lg = vec![-1.0f32; 4096];
    lg[2731] = 9.5;
    let dlg = ctx.upload_vec_f32(&lg)?;
    let dam = ctx.alloc(4)?;
    k.argmax_f32(dam.ptr, dlg.ptr, 4096)?;
    ctx.sync_compute()?;
    let mut am_b = [0u8; 4];
    ctx.download_sync(&mut am_b, dam.ptr)?;
    let am_idx = u32::from_le_bytes(am_b);
    if am_idx != 2731 {
        return Err(format!("argmax_f32 FAILED: got {am_idx}, want 2731"));
    }
    println!("  [PASS] {:24} idx={}", "argmax_f32", am_idx);

    // Repeat penalty must match the CPU sampler, including duplicate and invalid history IDs.
    let rp_history = [2731u32, 7, 2731, 4095, 7, 2731, 8000];
    let (rp_pairs, rp_count) = repeat_penalty_pairs(&rp_history, 4096);
    let drp_pairs = ctx.alloc(64 * 8)?;
    let rp_pair_bytes = unsafe {
        std::slice::from_raw_parts(rp_pairs.as_ptr() as *const u8, rp_count * 8)
    };
    ctx.upload_sync(drp_pairs.ptr, rp_pair_bytes)?;
    let mut rp_logits = vec![-1.0f32; 4096];
    rp_logits[2731] = 9.5;
    rp_logits[100] = 9.0; // Wins after 2731 is penalized three times.
    let drp_logits = ctx.upload_vec_f32(&rp_logits)?;
    let mut want_rp = rp_logits.clone();
    let mut cpu_sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        repeat_penalty: 1.25,
        ..Default::default()
    });
    let want_rp_idx = cpu_sampler.sample(&mut want_rp, &rp_history);
    k.repeat_penalty_f32(drp_logits.ptr, drp_pairs.ptr, rp_count, 4096, 1.25)?;
    check_close(
        "repeat_penalty_f32",
        &ctx.download_vec_f32(&drp_logits, 4096)?,
        &want_rp,
        0.0,
    )?;
    k.argmax_f32(dam.ptr, drp_logits.ptr, 4096)?;
    let mut rp_am_b = [0u8; 4];
    ctx.download_sync(&mut rp_am_b, dam.ptr)?;
    let got_rp_idx = u32::from_le_bytes(rp_am_b);
    if got_rp_idx != want_rp_idx {
        return Err(format!("repeat penalty argmax FAILED: got {got_rp_idx}, want {want_rp_idx}"));
    }
    println!("  [PASS] {:24} idx={}", "repeat_penalty_argmax", got_rp_idx);

    // 5. All quantized GEMVs vs CPU reference dot_quant_f32!
    let cols = 512usize;
    let rows = 8usize;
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
            // Force finite small f16 scales so random bytes never produce Inf/NaN scales!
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
                    _ => 0x34, // f16 exponent ~0.25, strictly finite & positive!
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
            QuantType::Q2_K
                | QuantType::Q4_0
                | QuantType::Q4_K
                | QuantType::Q5_K
                | QuantType::Q6_K
                | QuantType::Q8_0
                | QuantType::IQ2_XXS
                | QuantType::IQ2_XS
                | QuantType::IQ2_S
                | QuantType::IQ3_XXS
                | QuantType::IQ3_S
                | QuantType::IQ4_XS
        );
        let ref_x = if use_q8 { &x_q8_ref } else { &x_vec };
        let mut want = vec![0.0f32; rows];
        for r in 0..rows {
            want[r] = dot_quant_f32(qt, &raw[r * rb..(r + 1) * rb], ref_x);
        }
        let dw = ctx.upload_bytes(&raw)?;
        k.gemv(qt, dw.ptr, dx.ptr, dy.ptr, rows, cols)?;
        let got = ctx.download_vec_f32(&dy, rows)?;
        let tol = if use_q8 { 5e-2 } else { 1e-2 };
        check_close(&format!("gemv_{}", qt.name()), &got, &want, tol)?;
    }

    // 6. Test realistic Mistral-5-Nano shapes: attn_decode_f16(16,1,256), gemv_IQ2_XXS(64x4096), gemv_Q2_K(64x4096), gemv_Q5_K(64x3072), vec_axpy_f32
    {
        let aa: Vec<f32> = (0..768).map(|i| (i as f32 * 0.03).sin()).collect();
        let bb: Vec<f32> = (0..768).map(|i| (i as f32 * 0.05).cos()).collect();
        let da = ctx.upload_vec_f32(&aa)?;
        let db = ctx.upload_vec_f32(&bb)?;
        let dc = ctx.alloc(768 * 4)?;
        k.axpy_f32(dc.ptr, da.ptr, db.ptr, 3.16, 768)?;
        let want: Vec<f32> = aa.iter().zip(&bb).map(|(x, y)| x + 3.16 * y).collect();
        check_close("vec_axpy_f32(768)", &ctx.download_vec_f32(&dc, 768)?, &want, 1e-4)?;

        let nh = 16usize;
        let nk = 1usize;
        let hd = 256usize;
        let sq = 5usize;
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
        check_close("attn_mqa_256", &ctx.download_vec_f32(&dao, nh * hd)?, &want_ao, 5e-3)?;

        flash_long_context_oracles(&ctx, &k, &check_close)?;

        // Quantized KV cache oracles (Q8_0 & Q4_0, both seq_len and dpos, with GQA + SWA window!)
        for kvq in [KvQuant::Q8_0, KvQuant::Q4_0] {
            let max_c = 16usize;
            let kb = kvq.cache_bytes(max_c, nk, hd);
            let kc_q = ctx.alloc(kb)?;
            let vc_q = ctx.alloc(kb)?;
            let d_pos = ctx.alloc(4)?;
            for p in 0..sq {
                let dk = ctx.upload_vec_f32(&(0..hd).map(|i| ((i + p * 31) as f32 * 0.07).sin()).collect::<Vec<_>>())?;
                let dv = ctx.upload_vec_f32(&(0..hd).map(|i| ((i + p * 19) as f32 * 0.11).cos()).collect::<Vec<_>>())?;
                k.kv_store_q(kvq, kc_q.ptr, vc_q.ptr, dk.ptr, dv.ptr, nk, hd, max_c, p)?;
            }
            let tol = if kvq == KvQuant::Q8_0 { 2.5e-2 } else { 2.5e-1 };
            let out_q = ctx.alloc(nh * hd * 4)?;
            k.attn_decode_q(kvq, out_q.ptr, dq.ptr, kc_q.ptr, vc_q.ptr, nh, nk, hd, sq, sc, 0)?;
            check_close(&format!("attn_decode_{}", kvq.label()), &ctx.download_vec_f32(&out_q, nh * hd)?, &want_ao, tol)?;

            // dpos path check (must match seq_len path bit-close!)
            let kc_d = ctx.alloc(kb)?;
            let vc_d = ctx.alloc(kb)?;
            for p in 0..sq {
                let dk = ctx.upload_vec_f32(&(0..hd).map(|i| ((i + p * 31) as f32 * 0.07).sin()).collect::<Vec<_>>())?;
                let dv = ctx.upload_vec_f32(&(0..hd).map(|i| ((i + p * 19) as f32 * 0.11).cos()).collect::<Vec<_>>())?;
                ctx.upload_sync(d_pos.ptr, &(p as u32).to_le_bytes())?;
                k.kv_store_dpos_q(kvq, kc_d.ptr, vc_d.ptr, dk.ptr, dv.ptr, nk, hd, max_c, d_pos.ptr)?;
            }
            let out_d = ctx.alloc(nh * hd * 4)?;
            k.attn_decode_dpos_q(kvq, out_d.ptr, dq.ptr, kc_d.ptr, vc_d.ptr, nh, nk, hd, d_pos.ptr, sc, 0)?;
            check_close(
                &format!("attn_decode_dpos_{}", kvq.label()),
                &ctx.download_vec_f32(&out_d, nh * hd)?,
                &ctx.download_vec_f32(&out_q, nh * hd)?,
                1e-5,
            )?;
        }

        // Big GEMV shapes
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
                    QuantType::Q4_K => (b_off % 144) == 1 || (b_off % 144) == 3,
                    QuantType::Q5_K => (b_off % 176) == 1 || (b_off % 176) == 3,
                    QuantType::Q6_K => (b_off % 210) == 209,
                    QuantType::Q8_0 => (b_off % 34) == 1,
                    QuantType::Q4_0 | QuantType::IQ4_NL | QuantType::Q2_0 => (b_off % 18) == 1,
                    _ => false,
                };
                *byte = if hi { 0x30 } else { (seed >> 24) as u8 };
            }
            let xv: Vec<f32> = (0..c).map(|i| (i as f32 * 0.03).sin() * 0.3).collect();
            let dxv = ctx.upload_vec_f32(&xv)?;
            let dw = ctx.upload_bytes(&raw)?;
            let dy = ctx.alloc(r * 4)?;
            k.gemv(qt, dw.ptr, dxv.ptr, dy.ptr, r, c)?;
            let mut xr = vec![0.0f32; c];
            let use_q8 = matches!(qt, QuantType::Q2_K | QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K | QuantType::Q8_0 | QuantType::Q4_0 | QuantType::IQ2_XXS);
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
            check_close(&format!("gemv_{}_{}x{}", qt.name(), r, c), &ctx.download_vec_f32(&dy, r)?, &want, if use_q8 { 5e-2 } else { 1e-2 })?;
        }

        // Odd-row (rows=13) dp4a + gemv_prequant boundary tests (verifies 2-row/warp has_b=false safety!)
        let odd_r = 13usize;
        let odd_c = 768usize;
        let xv: Vec<f32> = (0..odd_c).map(|i| (i as f32 * 0.041).sin() * 0.35).collect();
        let mut xr = vec![0.0f32; odd_c];
        for (xi, xo) in xv.chunks(32).zip(xr.chunks_mut(32)) {
            let amax = xi.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            for (a, b) in xi.iter().zip(xo.iter_mut()) {
                *b = ((a * inv).round_ties_even().clamp(-127.0, 127.0)) * d;
            }
        }
        let dxv = ctx.upload_vec_f32(&xv)?;
        k.quantize_q8_32(dxv.ptr, odd_c)?;
        for qt in [
            QuantType::IQ2_XXS,
            QuantType::IQ2_XS,
            QuantType::IQ2_S,
            QuantType::IQ3_XXS,
            QuantType::IQ3_S,
            QuantType::IQ4_XS,
            QuantType::Q2_K,
            QuantType::Q4_K,
            QuantType::Q5_K,
            QuantType::Q6_K,
            QuantType::Q8_0,
            QuantType::Q4_0,
        ] {
            let rb = qt.row_bytes(odd_c);
            let mut raw = vec![0u8; rb * odd_r];
            let mut seed = 0xCAFE_BABE_u64 ^ (qt as u64 * 0x1337);
            for (idx, byte) in raw.iter_mut().enumerate() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let b_off = idx % rb;
                let hi = match qt {
                    QuantType::IQ2_XXS => (b_off % 66) == 1,
                    QuantType::IQ2_XS => (b_off % 74) == 1,
                    QuantType::IQ2_S => (b_off % 82) == 1,
                    QuantType::IQ3_XXS => (b_off % 98) == 1,
                    QuantType::IQ3_S => (b_off % 110) == 1,
                    QuantType::IQ4_XS => (b_off % 136) == 1,
                    QuantType::Q2_K => (b_off % 84) == 81 || (b_off % 84) == 83,
                    QuantType::Q4_K => (b_off % 144) == 1 || (b_off % 144) == 3,
                    QuantType::Q5_K => (b_off % 176) == 1 || (b_off % 176) == 3,
                    QuantType::Q6_K => (b_off % 210) == 209,
                    QuantType::Q8_0 => (b_off % 34) == 1,
                    QuantType::Q4_0 | QuantType::IQ4_NL | QuantType::Q2_0 => (b_off % 18) == 1,
                    _ => false,
                };
                *byte = if hi { 0x30 } else { (seed >> 24) as u8 };
            }
            let dw = ctx.upload_bytes(&raw)?;
            let dy = ctx.alloc(odd_r * 4)?;
            k.gemv_prequant(qt, dw.ptr, dxv.ptr, dy.ptr, odd_r, odd_c)?;
            let want: Vec<f32> = (0..odd_r).map(|ri| dot_quant_f32(qt, &raw[ri * rb..(ri + 1) * rb], &xr)).collect();
            check_close(&format!("gemv_{}_odd13x{}", qt.name(), odd_c), &ctx.download_vec_f32(&dy, odd_r)?, &want, 5e-2)?;
        }

        // Fused Muse Glimmer kernel oracles: rmsnorm_add_f32, rmsnorm_add_norm_q8_32_f32, qkv_norm_rope_kv_dpos_f32
        let fcols = 512usize;
        let fx: Vec<f32> = (0..fcols).map(|i| (i as f32 * 0.05).sin() * 1.2).collect();
        let fp: Vec<f32> = (0..fcols).map(|i| (i as f32 * 0.07).cos() * 0.9).collect();
        let fpost: Vec<f32> = (0..fcols).map(|i| 0.5 + (i as f32 * 0.03).sin() * 0.4).collect();
        let fpre: Vec<f32> = (0..fcols).map(|i| 0.8 + (i as f32 * 0.02).cos() * 0.3).collect();
        let mut p_norm = vec![0.0f32; fcols];
        rmsnorm(&fp, &fpost, 1e-8, &mut p_norm);
        let want_x: Vec<f32> = fx.iter().zip(&p_norm).map(|(a, b)| a + b).collect();
        let mut x_pre = vec![0.0f32; fcols];
        rmsnorm(&want_x, &fpre, 1e-5, &mut x_pre);
        let mut x_pre_q8 = vec![0.0f32; fcols];
        for (xi, xo) in x_pre.chunks(32).zip(x_pre_q8.chunks_mut(32)) {
            let amax = xi.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            for (a, b) in xi.iter().zip(xo.iter_mut()) {
                *b = ((a * inv).round_ties_even().clamp(-127.0, 127.0)) * d;
            }
        }
        let d_fx = ctx.upload_vec_f32(&fx)?;
        let d_fp = ctx.upload_vec_f32(&fp)?;
        let d_fpost = ctx.upload_vec_f32(&fpost)?;
        k.rmsnorm_add_f32(d_fx.ptr, d_fp.ptr, d_fpost.ptr, fcols, 1e-8)?;
        check_close("rmsnorm_add_f32", &ctx.download_vec_f32(&d_fx, fcols)?, &want_x, 1e-4)?;

        let d_fx2 = ctx.upload_vec_f32(&fx)?;
        let d_fpre = ctx.upload_vec_f32(&fpre)?;
        k.rmsnorm_add_norm_q8_32_f32(d_fx2.ptr, d_fp.ptr, d_fpost.ptr, d_fpre.ptr, fcols, 1e-8, 1e-5)?;
        check_close("rmsnorm_add_norm_q8(x)", &ctx.download_vec_f32(&d_fx2, fcols)?, &want_x, 1e-4)?;
        let rb5 = QuantType::Q5_K.row_bytes(fcols);
        let mut raw5 = vec![0u8; rb5 * 8];
        let mut sd = 0x55AA_1234_u64;
        for (idx, byte) in raw5.iter_mut().enumerate() {
            sd = sd.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bo = idx % rb5;
            *byte = if bo == 1 || bo == 3 || bo == 177 || bo == 179 { 0x30 } else { (sd >> 24) as u8 };
        }
        let dw5 = ctx.upload_bytes(&raw5)?;
        let dy5 = ctx.alloc(8 * 4)?;
        k.gemv_prequant(QuantType::Q5_K, dw5.ptr, d_fx2.ptr, dy5.ptr, 8, fcols)?;
        let want5: Vec<f32> = (0..8).map(|ri| dot_quant_f32(QuantType::Q5_K, &raw5[ri * rb5..(ri + 1) * rb5], &x_pre_q8)).collect();
        check_close("rmsnorm_add_norm_q8(dot)", &ctx.download_vec_f32(&dy5, 8)?, &want5, 5e-2)?;

        for use_rope in [false, true] {
            let (nh, nk, hd, pos) = (4usize, 2usize, 128usize, 9usize);
            let qv: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.04).sin()).collect();
            let kv: Vec<f32> = (0..nk * hd).map(|i| (i as f32 * 0.06).cos()).collect();
            let vv: Vec<f32> = (0..nk * hd).map(|i| (i as f32 * 0.08).sin()).collect();
            let qn: Vec<f32> = (0..hd).map(|i| 0.7 + (i as f32 * 0.05).sin() * 0.2).collect();
            let kn: Vec<f32> = (0..hd).map(|i| 0.6 + (i as f32 * 0.09).cos() * 0.2).collect();
            let d_q = ctx.upload_vec_f32(&qv)?;
            let d_k = ctx.upload_vec_f32(&kv)?;
            let d_v = ctx.upload_vec_f32(&vv)?;
            let d_qn = ctx.upload_vec_f32(&qn)?;
            let d_kn = ctx.upload_vec_f32(&kn)?;
            let d_kc = ctx.alloc(16 * nk * hd * 2)?;
            let d_vc = ctx.alloc(16 * nk * hd * 2)?;
            let d_pos = ctx.upload_bytes(&(pos as u32).to_le_bytes())?;
            k.qkv_norm_rope_kv_dpos_f32(d_q.ptr, d_k.ptr, d_v.ptr, d_qn.ptr, d_kn.ptr, d_kc.ptr, d_vc.ptr, nh, nk, hd, d_pos.ptr, 500_000.0, 1e-5, use_rope)?;
            let mut want_q = vec![0.0f32; nh * hd];
            for hi in 0..nh {
                rmsnorm(&qv[hi * hd..(hi + 1) * hd], &qn, 1e-5, &mut want_q[hi * hd..(hi + 1) * hd]);
                if use_rope {
                    apply_rope_head(&mut want_q[hi * hd..(hi + 1) * hd], pos, hd, 500_000.0, false);
                }
            }
            let tag = if use_rope { "rope" } else { "nope" };
            check_close(&format!("qkv_norm_kv({tag}:q)"), &ctx.download_vec_f32(&d_q, nh * hd)?, &want_q, 1e-4)?;
            let mut kb = vec![0u8; nk * hd * 2];
            ctx.download_sync(&mut kb, d_kc.ptr + (pos * nk * hd * 2) as u64)?;
            let got_k: Vec<f32> = kb.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            let mut want_k = vec![0.0f32; nk * hd];
            for hi in 0..nk {
                rmsnorm(&kv[hi * hd..(hi + 1) * hd], &kn, 1e-5, &mut want_k[hi * hd..(hi + 1) * hd]);
                if use_rope {
                    apply_rope_head(&mut want_k[hi * hd..(hi + 1) * hd], pos, hd, 500_000.0, false);
                }
            }
            check_close(&format!("qkv_norm_kv({tag}:k)"), &got_k, &want_k, 2e-3)?;
        }
    }
    // 7. GDN step numerical check (tiny d=32, v=16, h=2) + conv1d + gdn_gated_rms_silu + hc_read/write
    {
        let ch = 8usize;
        let ck = 4usize;
        let cw: Vec<f32> = (0..ch * ck).map(|i| (i as f32 * 0.21).sin() * 0.4).collect();
        let mut st = vec![0.0f32; ch * (ck - 1)];
        let x1: Vec<f32> = (0..ch).map(|i| (i as f32 * 0.37).cos()).collect();
        let x2: Vec<f32> = (0..ch).map(|i| (i as f32 * 0.51).sin()).collect();
        let dcw = ctx.upload_vec_f32(&cw)?;
        let dst = ctx.upload_vec_f32(&st)?;
        let dout = ctx.alloc(ch * 4)?;
        for xv in [&x1, &x2] {
            let dxv = ctx.upload_vec_f32(xv)?;
            k.conv1d_silu_step_f32(dout.ptr, dst.ptr, dxv.ptr, dcw.ptr, ch, ck)?;
            let mut want = vec![0.0f32; ch];
            for c in 0..ch {
                let mut s = 0.0f32;
                for j in 0..ck - 1 {
                    s += st[c * (ck - 1) + j] * cw[c * ck + j];
                }
                s += xv[c] * cw[c * ck + (ck - 1)];
                want[c] = silu(s);
                for j in 0..ck - 2 {
                    st[c * (ck - 1) + j] = st[c * (ck - 1) + j + 1];
                }
                st[c * (ck - 1) + ck - 2] = xv[c];
            }
            check_close("conv1d_silu_step_f32", &ctx.download_vec_f32(&dout, ch)?, &want, 1e-4)?;
        }

        // gdn_gated_rms_silu_f32
        let vd = 64usize;
        let nh = 4usize;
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
        check_close("gdn_gated_rms_silu_f32", &ctx.download_vec_f32(&dgo, vd * nh)?, &want_gr, 1e-4)?;

        // hc_read_f32 & hc_write_f32
        let ns = 3usize;
        let ne = 64usize;
        let mut streams: Vec<f32> = (0..ns * ne).map(|i| (i as f32 * 0.11).sin()).collect();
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
        check_close("hc_read_f32", &ctx.download_vec_f32(&dhro, ne)?, &want_hr, 1e-5)?;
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
        streams = ctx.download_vec_f32(&dstr, ns * ne)?;
        check_close("hc_write_f32", &streams, &want_hw, 1e-5)?;
    }
    // 7. GDN step numerical check (tiny d=32, v=16, h=2)
    let gd = 32usize;
    let gv = 16usize;
    let gh = 2usize;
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
    check_close("gdn_step_f32", &ctx.download_vec_f32(&dog, gh * gv)?, &want_gdn, 1e-4)?;

    // 7b. GDN GQA tiled-head check (Agnes 3.1 Flash style: k_heads=2 < v_heads=4)
    {
        let (gd, gv, gkh, gvh) = (32usize, 16usize, 2usize, 4usize);
        let mut s_cpu = vec![0.0f32; gvh * gv * gd];
        let q_g: Vec<f32> = (0..gkh * gd).map(|i| (i as f32 * 0.13).sin() * 0.25).collect();
        let k_g: Vec<f32> = (0..gkh * gd).map(|i| (i as f32 * 0.17).cos() * 0.25).collect();
        let v_g: Vec<f32> = (0..gvh * gv).map(|i| (i as f32 * 0.19).sin()).collect();
        let g_g = vec![-0.1f32, -0.2, -0.3, -0.05];
        let b_g = vec![0.4f32, 0.7, 0.6, 0.9];
        let ds = ctx.upload_vec_f32(&s_cpu)?;
        let dqg = ctx.upload_vec_f32(&q_g)?;
        let dkg = ctx.upload_vec_f32(&k_g)?;
        let dvg = ctx.upload_vec_f32(&v_g)?;
        let dgg = ctx.upload_vec_f32(&g_g)?;
        let dbg = ctx.upload_vec_f32(&b_g)?;
        let dog = ctx.alloc(gvh * gv * 4)?;
        k.gdn_step_f32(dog.ptr, ds.ptr, dqg.ptr, dkg.ptr, dvg.ptr, dgg.ptr, dbg.ptr, gd, gv, gkh, gvh)?;
        let mut want = vec![0.0f32; gvh * gv];
        for hi in 0..gvh {
            let kh = hi % gkh;
            let dec = g_g[hi].exp();
            for row in 0..gv {
                let base = (hi * gv + row) * gd;
                let mut kv_mem = 0.0f32;
                for j in 0..gd {
                    s_cpu[base + j] *= dec;
                    kv_mem += s_cpu[base + j] * k_g[kh * gd + j];
                }
                let delta = b_g[hi] * (v_g[hi * gv + row] - kv_mem);
                let mut out = 0.0f32;
                for j in 0..gd {
                    s_cpu[base + j] += delta * k_g[kh * gd + j];
                    out += s_cpu[base + j] * q_g[kh * gd + j];
                }
                want[hi * gv + row] = out;
            }
        }
        check_close("gdn_step_f32_gqa_tiled", &ctx.download_vec_f32(&dog, gvh * gv)?, &want, 1e-4)?;
    }

    // 7c. IQ4_NL scalar GEMV oracle
    {
        let (rows, cols) = (9usize, 128usize);
        let rb = QuantType::IQ4_NL.row_bytes(cols);
        let mut w_raw = vec![0u8; rows * rb];
        for (i, b) in w_raw.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
            if (i % 18) == 0 {
                let d = f32_to_f16(0.0625).to_le_bytes();
                *b = d[0];
            } else if (i % 18) == 1 {
                let d = f32_to_f16(0.0625).to_le_bytes();
                *b = d[1];
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).sin()).collect();
        let dw = ctx.upload_bytes(&w_raw)?;
        let dx = ctx.upload_vec_f32(&x)?;
        let dy = ctx.alloc(rows * 4)?;
        k.gemv(QuantType::IQ4_NL, dw.ptr, dx.ptr, dy.ptr, rows, cols)?;
        let want: Vec<f32> = (0..rows).map(|r| dot_quant_f32(QuantType::IQ4_NL, &w_raw[r * rb..(r + 1) * rb], &x)).collect();
        check_close("gemv_iq4_nl", &ctx.download_vec_f32(&dy, rows)?, &want, 1e-3)?;
    }

    // 8. Phase 2 Batched Prefill / Speculative Verify Oracles (all 12 dp4a GEMMs + batch norms/rope/kv/attn)
    {
        let b_r = 19usize;
        let b_c = 768usize;
        for batch in [8usize, 13usize, 37usize] {
            let xv: Vec<f32> = (0..batch * b_c)
                .map(|i| (i as f32 * 0.037).sin() * 0.35 + (i as f32 * 0.011).cos() * 0.15)
                .collect();
            let mut xr = vec![0.0f32; batch * b_c];
            for b in 0..batch {
                for (xi, xo) in xv[b * b_c..(b + 1) * b_c].chunks(32).zip(xr[b * b_c..(b + 1) * b_c].chunks_mut(32)) {
                    let amax = xi.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let d = amax / 127.0;
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    for (a, bv) in xi.iter().zip(xo.iter_mut()) {
                        *bv = ((a * inv).round_ties_even().clamp(-127.0, 127.0)) * d;
                    }
                }
            }
            let dxv = ctx.upload_vec_f32(&xv)?;
            k.quantize_q8_32_batch(dxv.ptr, b_c, batch)?;
            for qt in [
                QuantType::IQ2_XXS,
                QuantType::IQ2_XS,
                QuantType::IQ2_S,
                QuantType::IQ3_XXS,
                QuantType::IQ3_S,
                QuantType::IQ4_XS,
                QuantType::Q2_K,
                QuantType::Q4_K,
                QuantType::Q5_K,
                QuantType::Q6_K,
                QuantType::Q8_0,
                QuantType::Q4_0,
            ] {
                let rb = qt.row_bytes(b_c);
                let mut raw = vec![0u8; rb * b_r];
                let mut seed = 0x1234_5678_9ABC_DEF0_u64 ^ (qt as u64 * 0x2227) ^ (batch as u64);
                for (idx, byte) in raw.iter_mut().enumerate() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let b_off = idx % rb;
                    let hi = match qt {
                        QuantType::IQ2_XXS => (b_off % 66) == 1,
                        QuantType::IQ2_XS => (b_off % 74) == 1,
                        QuantType::IQ2_S => (b_off % 82) == 1,
                        QuantType::IQ3_XXS => (b_off % 98) == 1,
                        QuantType::IQ3_S => (b_off % 110) == 1,
                        QuantType::IQ4_XS => (b_off % 136) == 1,
                        QuantType::Q2_K => (b_off % 84) == 81 || (b_off % 84) == 83,
                        QuantType::Q4_K => (b_off % 144) == 1 || (b_off % 144) == 3,
                        QuantType::Q5_K => (b_off % 176) == 1 || (b_off % 176) == 3,
                        QuantType::Q6_K => (b_off % 210) == 209,
                        QuantType::Q8_0 => (b_off % 34) == 1,
                        QuantType::Q4_0 | QuantType::IQ4_NL | QuantType::Q2_0 => (b_off % 18) == 1,
                        _ => false,
                    };
                    *byte = if hi { 0x30 } else { (seed >> 24) as u8 };
                }
                let dw = ctx.upload_bytes(&raw)?;
                let dy = ctx.alloc(batch * b_r * 4)?;
                k.gemm_prequant(qt, dw.ptr, dxv.ptr, dy.ptr, b_r, b_c, batch)?;
                let mut want = vec![0.0f32; batch * b_r];
                for b in 0..batch {
                    for ri in 0..b_r {
                        want[b * b_r + ri] = dot_quant_f32(qt, &raw[ri * rb..(ri + 1) * rb], &xr[b * b_c..(b + 1) * b_c]);
                    }
                }
                let got = ctx.download_vec_f32(&dy, batch * b_r)?;
                check_close(&format!("gemm_{}_b{}x{}x{}", qt.name(), batch, b_r, b_c), &got, &want, 5e-2)?;
            }
        }

        // Batched sandwich rmsnorm_add_norm_q8_32_batch_f32 + rope_batch_f32
        let (bb, fc) = (5usize, 512usize);
        let fx: Vec<f32> = (0..bb * fc).map(|i| (i as f32 * 0.043).sin() * 1.1).collect();
        let fp: Vec<f32> = (0..bb * fc).map(|i| (i as f32 * 0.067).cos() * 0.8).collect();
        let fpost: Vec<f32> = (0..fc).map(|i| 0.5 + (i as f32 * 0.03).sin() * 0.4).collect();
        let fpre: Vec<f32> = (0..fc).map(|i| 0.8 + (i as f32 * 0.02).cos() * 0.3).collect();
        let mut want_x = vec![0.0f32; bb * fc];
        let mut want_xq = vec![0.0f32; bb * fc];
        for b in 0..bb {
            let mut pn = vec![0.0f32; fc];
            rmsnorm(&fp[b * fc..(b + 1) * fc], &fpost, 1e-8, &mut pn);
            for i in 0..fc {
                want_x[b * fc + i] = fx[b * fc + i] + pn[i];
            }
            let mut xp = vec![0.0f32; fc];
            rmsnorm(&want_x[b * fc..(b + 1) * fc], &fpre, 1e-5, &mut xp);
            for (xi, xo) in xp.chunks(32).zip(want_xq[b * fc..(b + 1) * fc].chunks_mut(32)) {
                let amax = xi.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d = amax / 127.0;
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                for (a, bv) in xi.iter().zip(xo.iter_mut()) {
                    *bv = ((a * inv).round_ties_even().clamp(-127.0, 127.0)) * d;
                }
            }
        }
        let d_fx = ctx.upload_vec_f32(&fx)?;
        let d_fp = ctx.upload_vec_f32(&fp)?;
        let d_fpost = ctx.upload_vec_f32(&fpost)?;
        let d_fpre = ctx.upload_vec_f32(&fpre)?;
        k.rmsnorm_add_norm_q8_32_batch_f32(d_fx.ptr, d_fp.ptr, d_fpost.ptr, d_fpre.ptr, fc, 1e-8, 1e-5, bb)?;
        check_close("rmsnorm_add_norm_q8_batch(x)", &ctx.download_vec_f32(&d_fx, bb * fc)?, &want_x, 1e-4)?;
        let rb4 = QuantType::Q4_K.row_bytes(fc);
        let mut raw4 = vec![0u8; rb4 * 8];
        let mut sd = 0xDEAD_1234_5678_u64;
        for (idx, byte) in raw4.iter_mut().enumerate() {
            sd = sd.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bo = idx % rb4;
            *byte = if (bo % 144) == 1 || (bo % 144) == 3 { 0x30 } else { (sd >> 24) as u8 };
        }
        let dw4 = ctx.upload_bytes(&raw4)?;
        let dy4 = ctx.alloc(bb * 8 * 4)?;
        k.gemm_prequant(QuantType::Q4_K, dw4.ptr, d_fx.ptr, dy4.ptr, 8, fc, bb)?;
        let mut want4 = vec![0.0f32; bb * 8];
        for b in 0..bb {
            for ri in 0..8 {
                want4[b * 8 + ri] = dot_quant_f32(QuantType::Q4_K, &raw4[ri * rb4..(ri + 1) * rb4], &want_xq[b * fc..(b + 1) * fc]);
            }
        }
        check_close("rmsnorm_add_norm_q8_batch(dot)", &ctx.download_vec_f32(&dy4, bb * 8)?, &want4, 5e-2)?;

        // rope_batch_f32
        for neox in [false, true] {
            let (nh, hd, sp) = (4usize, 128usize, 7usize);
            let rv: Vec<f32> = (0..bb * nh * hd).map(|i| (i as f32 * 0.05).sin()).collect();
            let dr = ctx.upload_vec_f32(&rv)?;
            k.rope_batch_f32(dr.ptr, hd, nh, sp, hd, 500_000.0, neox, bb)?;
            let mut want_r = rv.clone();
            for b in 0..bb {
                for hi in 0..nh {
                    let off = (b * nh + hi) * hd;
                    apply_rope_head(&mut want_r[off..off + hd], sp + b, hd, 500_000.0, neox);
                }
            }
            check_close(&format!("rope_batch(neox={neox})"), &ctx.download_vec_f32(&dr, bb * nh * hd)?, &want_r, 1e-4)?;
        }

        // kv_store_batch_q + attn_prefill_batch_q vs sequential decode (f16, q8_0, q4_0 + SWA window!)
        let (nh, nk, hd, max_c, sp, b_at) = (4usize, 2usize, 128usize, 32usize, 6usize, 5usize);
        let sc = 1.0 / (hd as f32).sqrt();
        for kvq in [KvQuant::F16, KvQuant::Q8_0, KvQuant::Q4_0] {
            for win in [0usize, 4usize] {
                let kb = kvq.cache_bytes(max_c, nk, hd);
                let kc_s = ctx.alloc(kb)?;
                let vc_s = ctx.alloc(kb)?;
                let kc_b = ctx.alloc(kb)?;
                let vc_b = ctx.alloc(kb)?;
                let k_all: Vec<f32> = (0..(sp + b_at) * nk * hd).map(|i| (i as f32 * 0.071).sin() * 0.8).collect();
                let v_all: Vec<f32> = (0..(sp + b_at) * nk * hd).map(|i| (i as f32 * 0.093).cos() * 0.7).collect();
                let q_bat: Vec<f32> = (0..b_at * nh * hd).map(|i| (i as f32 * 0.053).sin() * 0.9).collect();
                let dk_all = ctx.upload_vec_f32(&k_all)?;
                let dv_all = ctx.upload_vec_f32(&v_all)?;
                let dq_bat = ctx.upload_vec_f32(&q_bat)?;
                // Sequential reference
                let mut want_a = vec![0.0f32; b_at * nh * hd];
                let d_out_s = ctx.alloc(nh * hd * 4)?;
                for t in 0..(sp + b_at) {
                    k.kv_store_q(kvq, kc_s.ptr, vc_s.ptr, dk_all.ptr + (t * nk * hd * 4) as u64, dv_all.ptr + (t * nk * hd * 4) as u64, nk, hd, max_c, t)?;
                    if t >= sp {
                        let b = t - sp;
                        k.attn_decode_q(kvq, d_out_s.ptr, dq_bat.ptr + (b * nh * hd * 4) as u64, kc_s.ptr, vc_s.ptr, nh, nk, hd, t + 1, sc, win)?;
                        want_a[b * nh * hd..(b + 1) * nh * hd].copy_from_slice(&ctx.download_vec_f32(&d_out_s, nh * hd)?);
                    }
                }
                // Batched: prefix + batch store + causal prefill attention
                k.kv_store_batch_q(kvq, kc_b.ptr, vc_b.ptr, dk_all.ptr, dv_all.ptr, nk, hd, max_c, 0, sp)?;
                k.kv_store_batch_q(kvq, kc_b.ptr, vc_b.ptr, dk_all.ptr + (sp * nk * hd * 4) as u64, dv_all.ptr + (sp * nk * hd * 4) as u64, nk, hd, max_c, sp, b_at)?;
                let d_out_b = ctx.alloc(b_at * nh * hd * 4)?;
                k.attn_prefill_batch_q(kvq, d_out_b.ptr, dq_bat.ptr, kc_b.ptr, vc_b.ptr, nh, nk, hd, sp, b_at, sc, win)?;
                check_close(
                    &format!("attn_prefill_batch_{}_w{}", kvq.label(), win),
                    &ctx.download_vec_f32(&d_out_b, b_at * nh * hd)?,
                    &want_a,
                    1e-4,
                )?;
            }
        }
    }

    // Quantized KV requests must use the same F16 fallback as decode when hdim % 32 != 0.
    let (nh, nk, hd, max_c, batch) = (2usize, 1usize, 16usize, 8usize, 2usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let k_vec: Vec<f32> = (0..batch * nk * hd).map(|i| (i as f32 * 0.07).sin()).collect();
    let v_vec: Vec<f32> = (0..batch * nk * hd).map(|i| (i as f32 * 0.09).cos()).collect();
    let q_vec: Vec<f32> = (0..batch * nh * hd).map(|i| (i as f32 * 0.05).sin()).collect();
    let dk = ctx.upload_vec_f32(&k_vec)?;
    let dv = ctx.upload_vec_f32(&v_vec)?;
    let dq = ctx.upload_vec_f32(&q_vec)?;
    for requested in [KvQuant::Q8_0, KvQuant::Q4_0] {
        let effective = requested.effective_for(hd);
        if effective != KvQuant::F16 {
            return Err(format!("hd{hd} should fall back to F16, got {}", effective.label()));
        }
        let cache_bytes = effective.cache_bytes(max_c, nk, hd);
        let kc_ref = ctx.alloc(cache_bytes)?;
        let vc_ref = ctx.alloc(cache_bytes)?;
        let kc_got = ctx.alloc(cache_bytes)?;
        let vc_got = ctx.alloc(cache_bytes)?;
        k.kv_store_batch_q(KvQuant::F16, kc_ref.ptr, vc_ref.ptr, dk.ptr, dv.ptr, nk, hd, max_c, 0, batch)?;
        k.kv_store_batch_q(requested, kc_got.ptr, vc_got.ptr, dk.ptr, dv.ptr, nk, hd, max_c, 0, batch)?;
        let used_bytes = batch * nk * hd * 2;
        let mut ref_bytes = vec![0u8; used_bytes];
        let mut got_bytes = vec![0u8; used_bytes];
        ctx.download_sync(&mut ref_bytes, kc_ref.ptr)?;
        ctx.download_sync(&mut got_bytes, kc_got.ptr)?;
        if ref_bytes != got_bytes {
            return Err(format!("kv_store_batch_{} hd{hd} fallback cache mismatch", requested.label()));
        }
        let out_ref = ctx.alloc(batch * nh * hd * 4)?;
        let out_got = ctx.alloc(batch * nh * hd * 4)?;
        k.attn_prefill_batch_q(KvQuant::F16, out_ref.ptr, dq.ptr, kc_ref.ptr, vc_ref.ptr, nh, nk, hd, 0, batch, scale, 0)?;
        k.attn_prefill_batch_q(requested, out_got.ptr, dq.ptr, kc_got.ptr, vc_got.ptr, nh, nk, hd, 0, batch, scale, 0)?;
        check_close(
            &format!("attn_prefill_{}_hd{hd}_fallback", requested.label()),
            &ctx.download_vec_f32(&out_got, batch * nh * hd)?,
            &ctx.download_vec_f32(&out_ref, batch * nh * hd)?,
            0.0,
        )?;
        println!("  [PASS] kv_store_batch_{} hd{hd} fallback", requested.label());
    }

    println!("ALL PTX KERNEL ORACLES PASSED on {}!", ctx.info.name);
    Ok(())
}

fn print_stats(st: &GenStats) {
    eprintln!("\n--- LLM Maxxer Telemetry ({} / {}) ---", st.gpu_name, st.sm);
    eprintln!("  Prefill : {} tok ({} from cache) in {:.1} ms ({:.1} tok/s)", st.prompt_tokens, st.reused_tokens, st.prefill_ms, st.prefill_tok_s);
    eprintln!("  Decode  : {} tok in {:.1} ms ({:.2} tok/s)", st.generated_tokens, st.decode_ms, st.decode_tok_s);
    eprintln!("  VRAM    : {:.0} / {:.0} MiB", st.vram_used_mb, st.vram_total_mb);
    eprintln!("  Host RAM: {:.1} MiB RSS | {:.1} MiB Peak (cap {:.0} MiB)", st.rss_mb, st.peak_rss_mb, st.ram_cap_mb);
    if st.expert_vram_hits + st.expert_vram_misses > 0 {
        let tot = (st.expert_vram_hits + st.expert_vram_misses) as f64;
        eprintln!("  Experts : {:.1}% VRAM hit ({} hit / {} miss, {} RAM hit)", (st.expert_vram_hits as f64) * 100.0 / tot, st.expert_vram_hits, st.expert_vram_misses, st.expert_ram_hits);
    }
    if st.weight_hits + st.weight_misses > 0 {
        eprintln!("  Weights : {} hit / {} miss | RAM loads {} | SSD loads {} ({:.2} MiB)", st.weight_hits, st.weight_misses, st.weight_ram_loads, st.weight_ssd_loads, st.weight_ssd_read_mb);
        eprintln!("  Trunk   : VRAM {:.1} MiB | pinned RAM {:.1} MiB | SSD {:.1} MiB", st.weight_vram_mb, st.weight_pinned_ram_mb, st.weight_ssd_tier_mb);
    }
    if st.weight_working_vram_mb > 0.0 {
        eprintln!("  Weight active working VRAM: {:.1} MiB", st.weight_working_vram_mb);
    }
    eprintln!("  NVMe IO : {:.2} MiB read (unbuffered={})", st.nvme_streamed_mb, st.unbuffered_io);
    if st.spec_drafted > 0 {
        eprintln!("  SpecPLD : {}/{} drafts accepted ({:.0}%)", st.spec_accepted, st.spec_drafted, (st.spec_accepted as f64) * 100.0 / (st.spec_drafted as f64));
    }
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, String), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    reader.read_line(&mut req_line).map_err(|e| e.to_string())?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len.min(16 * 1024 * 1024)];
    if !body.is_empty() {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    Ok((method, path, String::from_utf8_lossy(&body).into_owned()))
}

fn send_json(stream: &mut TcpStream, status: &str, v: &Value) {
    let body = serde_json::to_string(v).unwrap_or_else(|_| "{}".into());
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn cmd_serve(engine: &mut Engine, host: &str, port: u16) -> Result<(), String> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr} failed: {e}"))?;
    println!("LLM Maxxer Server listening on http://{addr}");
    println!("  GET  /health");
    println!("  GET  /v1/models");
    println!("  POST /v1/chat/completions  (OpenAI-compatible, SSE & JSON)");
    println!("  Loaded: {}", engine.summary());

    let mut last_stats: Option<GenStats> = None;

    for conn in listener.incoming() {
        let Ok(mut stream) = conn else { continue };
        let Ok((method, path, body)) = read_http_request(&mut stream) else { continue };
        if method == "OPTIONS" {
            let _ = stream.write_all(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
            continue;
        }
        if method == "GET" && path == "/health" {
            send_json(&mut stream, "200 OK", &json!({ "status": "ok", "engine": "llm-maxxer", "tagline": TAGLINE }));
            continue;
        }
        if method == "GET" && path == "/stats" {
            send_json(
                &mut stream,
                "200 OK",
                &json!({
                    "rss_mb": probe_mb(try_current_rss_bytes()),
                    "peak_rss_mb": probe_mb(try_peak_rss_bytes()),
                    "last_gen": last_stats
                }),
            );
            continue;
        }
        if method == "GET" && path == "/v1/models" {
            send_json(
                &mut stream,
                "200 OK",
                &json!({
                    "object": "list",
                    "data": [{ "id": engine.gguf.model_name(), "object": "model", "owned_by": "local" }]
                }),
            );
            continue;
        }
        if method == "POST" && path == "/v1/chat/completions" {
            let parsed: Value = match serde_json::from_str(&body) {
                Ok(v) => v,
                Err(e) => {
                    send_json(&mut stream, "400 Bad Request", &json!({ "error": e.to_string() }));
                    continue;
                }
            };
            let max_tokens = parsed.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
            let temp = parsed.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let is_stream = parsed.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut msgs = Vec::new();
            if let Some(arr) = parsed.get("messages").and_then(|v| v.as_array()) {
                for m in arr {
                    let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                    let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    msgs.push(ChatMessage { role, content });
                }
            }
            let prompt = engine.tokenizer.format_chat(&msgs);
            let toks = engine.tokenizer.encode(&prompt, true);
            let scfg = SamplerConfig { temperature: temp, repeat_penalty: 1.0, ..Default::default() };

            if is_stream {
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
                let model_id = engine.gguf.model_name().to_string();
                let res = engine.generate(&toks, max_tokens, scfg, |piece, _| {
                    let chunk = json!({
                        "id": "chatcmpl-lmx",
                        "object": "chat.completion.chunk",
                        "model": model_id,
                        "choices": [{ "index": 0, "delta": { "content": piece }, "finish_reason": null }]
                    });
                    let line = format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap_or_default());
                    stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
                });
                let _ = stream.write_all(b"data: [DONE]\n\n");
                let _ = stream.flush();
                if let Ok((_, st)) = res {
                    print_stats(&st);
                    last_stats = Some(st);
                }
            } else {
                match engine.generate(&toks, max_tokens, scfg, |_, _| true) {
                    Ok((text, st)) => {
                        print_stats(&st);
                        let resp = json!({
                            "id": "chatcmpl-lmx",
                            "object": "chat.completion",
                            "model": engine.gguf.model_name(),
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": text },
                                "finish_reason": "stop"
                            }],
                            "usage": {
                                "prompt_tokens": st.prompt_tokens,
                                "completion_tokens": st.generated_tokens,
                                "total_tokens": st.prompt_tokens + st.generated_tokens
                            },
                            "lmx_stats": st
                        });
                        last_stats = Some(st);
                        send_json(&mut stream, "200 OK", &resp);
                    }
                    Err(e) => {
                        send_json(&mut stream, "500 Internal Server Error", &json!({ "error": e }));
                    }
                }
            }
            continue;
        }
        send_json(&mut stream, "404 Not Found", &json!({ "error": "not found" }));
    }
    Ok(())
}

fn run_main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || has_flag(&args, &["-h", "--help", "help"]) {
        print_help();
        return Ok(());
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let device: i32 = flag_val(rest, &["--device"]).and_then(|v| v.parse().ok()).unwrap_or(0);
    let vram_mb: u64 = flag_val(rest, &["--vram-mb"]).and_then(|v| v.parse().ok()).unwrap_or(0);
    let ram_cap_mb: u64 = flag_val(rest, &["--ram-cap-mb"]).and_then(|v| v.parse().ok()).unwrap_or(512);
    let max_ctx: usize = flag_val(rest, &["--ctx"]).and_then(|v| v.parse().ok()).unwrap_or(8192);
    let kv_quant: KvQuant = match flag_val(rest, &["--kv", "--kv-quant"]) {
        Some(v) => KvQuant::parse(&v)?,
        None => KvQuant::F16,
    };
    let direct_io = !has_flag(rest, &["--no-direct-io"]);
    let speculative = !has_flag(rest, &["--no-spec"]);
    let as_json = has_flag(rest, &["--json"]);

    match cmd {
        "doctor" => cmd_doctor(device),
        "bench" => cmd_bench(device, flag_val(rest, &["--file"]), as_json),
        "test-kernels" => cmd_test_kernels(device),
        "inspect" => {
            let path = rest.first().ok_or("missing model path")?;
            cmd_inspect(path, vram_mb, ram_cap_mb)
        }
        "run" => {
            let model = flag_val(rest, &["-m", "--model"]).ok_or("missing -m <model.gguf>")?;
            let prompt_raw = flag_val(rest, &["-p", "--prompt"]).unwrap_or_else(|| "Hello".into());
            let n_predict: usize = flag_val(rest, &["--n-predict"]).and_then(|v| v.parse().ok()).unwrap_or(128);
            let temp: f32 = flag_val(rest, &["--temp"]).and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let top_k: usize = flag_val(rest, &["--top-k"]).and_then(|v| v.parse().ok()).unwrap_or(40);
            let top_p: f32 = flag_val(rest, &["--top-p"]).and_then(|v| v.parse().ok()).unwrap_or(0.95);
            let repeat_penalty: f32 = flag_val(rest, &["--repeat-penalty"]).and_then(|v| v.parse().ok()).unwrap_or(1.0);
            let use_chat = has_flag(rest, &["--chat"]);

            let ctx = CudaContext::new(device)?;
            let kernels = GpuKernels::compile(&ctx)?;
            let opts = RunOptions { max_ctx, vram_budget_mb: vram_mb, ram_cap_mb, direct_io, kv_quant, speculative };
            let t_load = Instant::now();
            let mut engine = Engine::load(&ctx, &kernels, &model, opts)?;
            eprintln!("Loaded in {:.2}s: {}", t_load.elapsed().as_secs_f64(), engine.summary());

            let prompt = if use_chat {
                engine.tokenizer.format_chat(&[ChatMessage { role: "user".into(), content: prompt_raw }])
            } else {
                prompt_raw
            };
            let toks = engine.tokenizer.encode(&prompt, true);
            let scfg = SamplerConfig {
                temperature: temp,
                top_k,
                top_p,
                repeat_penalty,
                ..Default::default()
            };
            let (_, st) = engine.generate(&toks, n_predict, scfg, |piece, _| {
                print!("{piece}");
                let _ = io::stdout().flush();
                true
            })?;
            println!();
            if as_json {
                eprintln!("{}", serde_json::to_string(&st).unwrap_or_default());
            } else {
                print_stats(&st);
            }
            Ok(())
        }
        "chat" => {
            let model = flag_val(rest, &["-m", "--model"]).ok_or("missing -m <model.gguf>")?;
            let n_predict: usize = flag_val(rest, &["--n-predict"]).and_then(|v| v.parse().ok()).unwrap_or(256);
            let temp: f32 = flag_val(rest, &["--temp"]).and_then(|v| v.parse().ok()).unwrap_or(0.6);
            let ctx = CudaContext::new(device)?;
            let kernels = GpuKernels::compile(&ctx)?;
            let opts = RunOptions { max_ctx, vram_budget_mb: vram_mb, ram_cap_mb, direct_io, kv_quant, speculative };
            let mut engine = Engine::load(&ctx, &kernels, &model, opts)?;
            println!("LLM Maxxer Chat — {}", engine.summary());
            println!("Type 'exit' to quit.\n");
            let mut history: Vec<ChatMessage> = Vec::new();
            let stdin = io::stdin();
            loop {
                print!("you> ");
                let _ = io::stdout().flush();
                let mut line = String::new();
                if stdin.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let q = line.trim();
                if q.eq_ignore_ascii_case("exit") || q.eq_ignore_ascii_case("quit") {
                    break;
                }
                if q.is_empty() {
                    continue;
                }
                history.push(ChatMessage { role: "user".into(), content: q.to_string() });
                let prompt = engine.tokenizer.format_chat(&history);
                let toks = engine.tokenizer.encode(&prompt, true);
                print!("llm> ");
                let _ = io::stdout().flush();
                let scfg = SamplerConfig { temperature: temp, repeat_penalty: 1.05, ..Default::default() };
                let (ans, st) = engine.generate(&toks, n_predict, scfg, |piece, _| {
                    print!("{piece}");
                    let _ = io::stdout().flush();
                    true
                })?;
                println!("\n   [{:.1} tok/s | RSS {:.1} MiB | NVMe {:.1} MiB]", st.decode_tok_s, st.rss_mb, st.nvme_streamed_mb);
                history.push(ChatMessage { role: "assistant".into(), content: ans });
            }
            Ok(())
        }
        "serve" => {
            let model = flag_val(rest, &["-m", "--model"]).ok_or("missing -m <model.gguf>")?;
            let host = flag_val(rest, &["--host"]).unwrap_or_else(|| "127.0.0.1".into());
            let port: u16 = flag_val(rest, &["--port"]).and_then(|v| v.parse().ok()).unwrap_or(8080);
            let ctx = CudaContext::new(device)?;
            let kernels = GpuKernels::compile(&ctx)?;
            let opts = RunOptions { max_ctx, vram_budget_mb: vram_mb, ram_cap_mb, direct_io, kv_quant, speculative };
            let mut engine = Engine::load(&ctx, &kernels, &model, opts)?;
            cmd_serve(&mut engine, &host, port)
        }
        other => Err(format!("unknown command '{other}'. Run `llm-maxxer --help`.")),
    }
}

fn main() {
    if let Err(e) = run_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
