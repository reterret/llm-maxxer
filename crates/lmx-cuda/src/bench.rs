//! Live GPU bandwidth, pinned PCIe H2D DMA, and quantized GEMV micro-benchmarks.

use crate::driver::CudaContext;
use crate::ptx::GpuKernels;
use lmx_core::QuantType;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct GemvBench {
    pub quant: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub us: f64,
    pub eff_gbs: f64,
}

#[derive(Debug, Clone)]
pub struct BenchReport {
    pub gpu_name: String,
    pub sm: String,
    pub vram_bw_gbs: f64,
    pub pcie_h2d_gbs: f64,
    pub gemvs: Vec<GemvBench>,
}

pub fn run_gpu_benchmarks(ctx: &CudaContext, kernels: &GpuKernels) -> Result<BenchReport, String> {
    // 1. GDDR7 copy bandwidth (64 MiB float32 vector)
    let n_copy = 16 * 1024 * 1024usize;
    let src = ctx.alloc(n_copy * 4)?;
    let dst = ctx.alloc(n_copy * 4)?;
    src.zero()?;
    dst.zero()?;
    // Warmup
    kernels.copy_f32(dst.ptr, src.ptr, n_copy)?;
    ctx.sync_compute()?;

    let ev0 = ctx.create_event(false)?;
    let ev1 = ctx.create_event(false)?;
    let iters = 20;
    ctx.record_event(ev0, ctx.compute_stream)?;
    for _ in 0..iters {
        kernels.copy_f32(dst.ptr, src.ptr, n_copy)?;
    }
    ctx.record_event(ev1, ctx.compute_stream)?;
    ctx.sync_event(ev1)?;
    let copy_ms = ctx.event_elapsed_ms(ev0, ev1)? as f64;
    let copy_bytes = (n_copy as f64) * 4.0 * 2.0 * (iters as f64); // read + write
    let vram_bw_gbs = copy_bytes / (copy_ms * 1e6);

    // 2. Pinned PCIe H2D DMA bandwidth (32 MiB)
    let dma_bytes = 32 * 1024 * 1024usize;
    let pinned = ctx.alloc_pinned(dma_bytes)?;
    let dev_dma = ctx.alloc(dma_bytes)?;
    ctx.upload_async(dev_dma.ptr, pinned.ptr, dma_bytes, ctx.dma_stream)?;
    ctx.sync_dma()?;
    let t0 = Instant::now();
    for _ in 0..10 {
        ctx.upload_async(dev_dma.ptr, pinned.ptr, dma_bytes, ctx.dma_stream)?;
    }
    ctx.sync_dma()?;
    let dma_s = t0.elapsed().as_secs_f64();
    let pcie_h2d_gbs = ((dma_bytes * 10) as f64) / dma_s / 1e9;

    // 3. Quantized GEMV micro-benchmarks (4096 x 3072 -> typical Mistral/Qwen4 layer projection)
    let large = std::env::var("LMX_BENCH_LARGE").is_ok();
    let (rows, cols) = if let Ok(s) = std::env::var("LMX_BENCH_SHAPE") {
        let mut it = s.split('x');
        (it.next().unwrap().parse().unwrap(), it.next().unwrap().parse().unwrap())
    } else if large {
        (19968usize, 6656usize)
    } else {
        (4096usize, 3072usize)
    };
    let bench_gemm = std::env::var("LMX_BENCH_GEMM").ok().and_then(|v| v.parse::<usize>().ok());
    let x = ctx.upload_vec_f32(&vec![0.1f32; cols * bench_gemm.unwrap_or(1)])?;
    let y = ctx.alloc(rows * 4 * bench_gemm.unwrap_or(1))?;
    let mut gemvs = Vec::new();
    let qts: &[QuantType] = if large {
        &[
            QuantType::Q4_K,
            QuantType::Q5_K,
            QuantType::Q6_K,
            QuantType::Q2_K,
            QuantType::Q8_0,
            QuantType::Q4_0,
            QuantType::IQ2_XXS,
            QuantType::IQ2_XS,
            QuantType::IQ2_S,
            QuantType::IQ3_XXS,
            QuantType::IQ3_S,
            QuantType::IQ4_XS,
        ]
    } else {
        &[
            QuantType::Q4_K,
            QuantType::Q5_K,
            QuantType::Q6_K,
            QuantType::Q2_K,
            QuantType::Q8_0,
            QuantType::Q4_0,
            QuantType::IQ2_XXS,
            QuantType::IQ2_XS,
            QuantType::IQ2_S,
            QuantType::IQ3_XXS,
            QuantType::IQ3_S,
            QuantType::IQ4_XS,
        ]
    };
    for &qt in qts {
        let rb = qt.row_bytes(cols);
        let bytes = rb * rows;
        let w = if large {
            let mut host = vec![0u8; bytes];
            let mut s = 0x1234_5678_9ABC_DEF0u64 ^ (qt as u64 * 0x9E37);
            for b in host.chunks_exact_mut(8) {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                b.copy_from_slice(&s.to_le_bytes());
            }
            ctx.upload_bytes(&host)?
        } else {
            let b = ctx.alloc(bytes)?;
            b.zero()?;
            b
        };
        let w2 = if large {
            let mut host = vec![0u8; bytes];
            let mut s = 0xFEDC_BA98_7654_3210u64 ^ (qt as u64 * 0x517C);
            for b in host.chunks_exact_mut(8) {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                b.copy_from_slice(&s.to_le_bytes());
            }
            Some(ctx.upload_bytes(&host)?)
        } else {
            None
        };
        let preq = matches!(
            qt,
            QuantType::Q4_K
                | QuantType::Q5_K
                | QuantType::Q6_K
                | QuantType::Q2_K
                | QuantType::Q8_0
                | QuantType::Q4_0
                | QuantType::IQ2_XXS
                | QuantType::IQ2_XS
                | QuantType::IQ2_S
                | QuantType::IQ3_XXS
                | QuantType::IQ3_S
                | QuantType::IQ4_XS
        );
        // Warmup
        if let Some(bg) = bench_gemm {
            kernels.quantize_q8_32_batch(x.ptr, cols, bg)?;
            kernels.gemm_prequant(qt, w.ptr, x.ptr, y.ptr, rows, cols, bg)?;
        } else if preq {
            kernels.quantize_q8_32(x.ptr, cols)?;
            kernels.gemv_prequant(qt, w.ptr, x.ptr, y.ptr, rows, cols)?;
        } else {
            kernels.gemv(qt, w.ptr, x.ptr, y.ptr, rows, cols)?;
        }
        ctx.sync_compute()?;
        let g_iters = if large { 20 } else { 50 };
        ctx.record_event(ev0, ctx.compute_stream)?;
        for i in 0..g_iters {
            let wp = match (&w2, i & 1) {
                (Some(b), 1) => b.ptr,
                _ => w.ptr,
            };
            if let Some(bg) = bench_gemm {
                kernels.gemm_prequant(qt, wp, x.ptr, y.ptr, rows, cols, bg)?;
            } else if preq {
                kernels.gemv_prequant(qt, wp, x.ptr, y.ptr, rows, cols)?;
            } else {
                kernels.gemv(qt, wp, x.ptr, y.ptr, rows, cols)?;
            }
        }
        ctx.record_event(ev1, ctx.compute_stream)?;
        ctx.sync_event(ev1)?;
        let ms = ctx.event_elapsed_ms(ev0, ev1)? as f64;
        let us = (ms * 1000.0) / (g_iters as f64);
        let total_b = ((rb * rows) as f64) + ((cols * 4 * bench_gemm.unwrap_or(1)) as f64);
        let eff_gbs = total_b / (us * 1000.0);
        gemvs.push(GemvBench {
            quant: qt.name(),
            rows,
            cols,
            us,
            eff_gbs,
        });
    }

    if bench_gemm.is_some() {
        eprintln!("REGS(gemm): {}", kernels.gemm_reg_stats());
    }
    ctx.destroy_event(ev0);
    ctx.destroy_event(ev1);

    Ok(BenchReport {
        gpu_name: ctx.info.name.clone(),
        sm: format!("sm_{}{}", ctx.info.sm_major, ctx.info.sm_minor),
        vram_bw_gbs,
        pcie_h2d_gbs,
        gemvs,
    })
}
