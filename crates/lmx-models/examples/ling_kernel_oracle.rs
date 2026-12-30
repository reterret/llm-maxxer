//! Synthetic RTX oracle tests for the source-derived BailingMoE V3 kernels.
//! No Ling model, GGUF artifact, checkpoint, or weights are used.

use lmx_core::math::{kda_gate, kda_step_reference, CSA_MASK_DROP};
use lmx_cuda::{CudaContext, GpuBuf, GpuKernels};

fn vals(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 19) % 31) as f32 - 15.0) / 8.0)
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn up<'a>(ctx: &'a CudaContext, v: &[f32]) -> Result<GpuBuf<'a>, String> {
    ctx.upload_vec_f32(v)
}

fn down(ctx: &CudaContext, b: &GpuBuf<'_>, n: usize) -> Result<Vec<f32>, String> {
    ctx.download_vec_f32(b, n)
}

fn check(name: &str, got: &[f32], want: &[f32], tol: f32) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{name}: length {} != {}", got.len(), want.len()));
    }
    let mut max_err = 0.0f32;
    for (&a, &b) in got.iter().zip(want) {
        if !a.is_finite() {
            return Err(format!("{name}: non-finite output {a}"));
        }
        max_err = max_err.max((a - b).abs());
    }
    if max_err > tol {
        return Err(format!("{name}: max_err={max_err:.3e} > {tol:.3e}"));
    }
    println!("[PASS] {name:34} max_err={max_err:.3e}");
    Ok(())
}

fn rope_pair(x0: f32, x1: f32, pos: usize, i: usize, n_rot: usize, base: f32) -> (f32, f32) {
    let freq = base.powf(-2.0 * i as f32 / n_rot as f32);
    let angle = pos as f32 * freq;
    let (sin, cos) = angle.sin_cos();
    (x0 * cos - x1 * sin, x0 * sin + x1 * cos)
}

fn run() -> Result<(), String> {
    let ctx = CudaContext::new(0)?;
    let k = GpuKernels::compile(&ctx)?;
    let ptx = lmx_cuda::ptx::build_ptx_source(ctx.info.sm_major, ctx.info.sm_minor);
    println!("Driver module contains {} PTX entries", ptx.matches(".visible .entry").count());
    println!(
        "Synthetic BailingMoE V3 oracles on {} (no Ling weights)",
        ctx.info.name
    );

    // SwiGLU clamp: SiLU first, then independent gate/up clamps.
    {
        let gate = vals(19, 1);
        let up_v = vals(19, 2);
        let limit = 0.75;
        let want: Vec<f32> = gate
            .iter()
            .zip(&up_v)
            .map(|(&g, &u)| silu(g).min(limit) * u.clamp(-limit, limit))
            .collect();
        let (g, u, out) = (up(&ctx, &gate)?, up(&ctx, &up_v)?, ctx.alloc(19 * 4)?);
        k.silu_mul_clamp_f32(out.ptr, g.ptr, u.ptr, limit, 19)?;
        check(
            "vec_silu_mul_clamp_f32",
            &down(&ctx, &out, 19)?,
            &want,
            2e-5,
        )?;
    }

    // KDA converted safe gate.
    {
        let raw = vals(12, 3);
        let a = vec![1.2, 2.1, 0.7];
        let lower = -5.0;
        let mut want = vec![0.0; raw.len()];
        kda_gate(&raw, &a, 4, lower, &mut want);
        let (r, av, out) = (up(&ctx, &raw)?, up(&ctx, &a)?, ctx.alloc(raw.len() * 4)?);
        k.kda_gate_f32(out.ptr, r.ptr, av.ptr, lower, 4, raw.len())?;
        check("kda_gate_f32", &down(&ctx, &out, raw.len())?, &want, 2e-5)?;
    }

    // KDA recurrent state and output, independently for each head.
    {
        let (heads, kd, vd) = (2, 4, 4);
        let q = vals(heads * kd, 4);
        let key = vals(heads * kd, 5);
        let v = vals(heads * vd, 6);
        let g: Vec<f32> = vals(heads * kd, 7)
            .iter()
            .map(|x| -0.15 - x.abs() * 0.2)
            .collect();
        let beta: Vec<f32> = vals(heads, 8).iter().map(|x| sigmoid(*x)).collect();
        let state0 = vals(heads * vd * kd, 9);
        let (qb, kb, vb, gb, bb, sb, out) = (
            up(&ctx, &q)?,
            up(&ctx, &key)?,
            up(&ctx, &v)?,
            up(&ctx, &g)?,
            up(&ctx, &beta)?,
            up(&ctx, &state0)?,
            ctx.alloc(heads * vd * 4)?,
        );
        k.kda_step_f32(
            out.ptr, sb.ptr, qb.ptr, kb.ptr, vb.ptr, gb.ptr, bb.ptr, kd, vd, heads,
        )?;
        let got_out = down(&ctx, &out, heads * vd)?;
        let got_state = down(&ctx, &sb, heads * vd * kd)?;
        let mut want_out = vec![0.0; heads * vd];
        let mut want_state = state0.clone();
        for h in 0..heads {
            kda_step_reference(
                &mut want_out[h * vd..(h + 1) * vd],
                &mut want_state[h * vd * kd..(h + 1) * vd * kd],
                &q[h * kd..(h + 1) * kd],
                &key[h * kd..(h + 1) * kd],
                &v[h * vd..(h + 1) * vd],
                &g[h * kd..(h + 1) * kd],
                beta[h],
                kd,
                vd,
            );
        }
        check("kda_step_f32(output)", &got_out, &want_out, 1e-4)?;
        check("kda_step_f32(state)", &got_state, &want_state, 1e-4)?;
    }

    // Trailing NeoX RoPE on Q.
    {
        let (heads, hdim, n_rot, pos, base) = (2, 6, 4, 3, 10_000.0);
        let x = vals(heads * hdim, 10);
        let mut want = x.clone();
        for h in 0..heads {
            for i in 0..n_rot / 2 {
                let off = h * hdim + hdim - n_rot;
                let (a, b) = rope_pair(x[off + i], x[off + i + n_rot / 2], pos, i, n_rot, base);
                want[off + i] = a;
                want[off + i + n_rot / 2] = b;
            }
        }
        let xb = up(&ctx, &x)?;
        k.mla_rope_trailing_f32(xb.ptr, hdim, heads, pos, n_rot, base, true)?;
        check(
            "mla_rope_trailing_f32(neox)",
            &down(&ctx, &xb, x.len())?,
            &want,
            2e-4,
        )?;
    }

    // NoPE extraction and Q_eff assembly.
    {
        let (heads, nope, total, rank) = (2, 4, 6, 3);
        let q = vals(heads * total, 11);
        let mut extracted = vec![0.0; heads * nope];
        for h in 0..heads {
            extracted[h * nope..(h + 1) * nope].copy_from_slice(&q[h * total..h * total + nope]);
        }
        let (qb, out) = (up(&ctx, &q)?, ctx.alloc(heads * nope * 4)?);
        k.mla_extract_nope_f32(out.ptr, qb.ptr, heads, nope, total)?;
        check(
            "mla_extract_nope_f32",
            &down(&ctx, &out, extracted.len())?,
            &extracted,
            0.0,
        )?;

        let abs = vals(heads * rank, 12);
        let rope = total - nope;
        let mut want = vec![0.0; heads * (rank + rope)];
        for h in 0..heads {
            want[h * (rank + rope)..h * (rank + rope) + rank]
                .copy_from_slice(&abs[h * rank..(h + 1) * rank]);
            want[h * (rank + rope) + rank..(h + 1) * (rank + rope)]
                .copy_from_slice(&q[h * total + nope..(h + 1) * total]);
        }
        let (ab, eff) = (up(&ctx, &abs)?, ctx.alloc(want.len() * 4)?);
        k.mla_build_q_eff_f32(eff.ptr, ab.ptr, qb.ptr, heads, rank, nope, total)?;
        check(
            "mla_build_q_eff_f32",
            &down(&ctx, &eff, want.len())?,
            &want,
            0.0,
        )?;
    }

    // Q NoPE absorption and V up-projection use distinct GGUF layouts.
    {
        let (heads, nope, rank, vdim) = (2, 3, 2, 3);
        let q = vals(heads * nope, 13);
        let wk = vals(heads * rank * nope, 14);
        let mut want_q = vec![0.0; heads * rank];
        for h in 0..heads {
            for r in 0..rank {
                for d in 0..nope {
                    want_q[h * rank + r] += wk[(h * rank + r) * nope + d] * q[h * nope + d];
                }
            }
        }
        let (qb, wb, out) = (up(&ctx, &q)?, up(&ctx, &wk)?, ctx.alloc(want_q.len() * 4)?);
        k.mla_q_absorb_f32(out.ptr, qb.ptr, wb.ptr, heads, nope, rank)?;
        check(
            "mla_q_absorb_f32",
            &down(&ctx, &out, want_q.len())?,
            &want_q,
            1e-5,
        )?;

        let ctx_v = vals(heads * rank, 15);
        let wv = vals(heads * vdim * rank, 16);
        let mut want_v = vec![0.0; heads * vdim];
        for h in 0..heads {
            for d in 0..vdim {
                for r in 0..rank {
                    want_v[h * vdim + d] += wv[(h * vdim + d) * rank + r] * ctx_v[h * rank + r];
                }
            }
        }
        let (cb, vb, outv) = (
            up(&ctx, &ctx_v)?,
            up(&ctx, &wv)?,
            ctx.alloc(want_v.len() * 4)?,
        );
        k.mla_v_up_f32(outv.ptr, cb.ptr, vb.ptr, heads, vdim, rank)?;
        check(
            "mla_v_up_f32",
            &down(&ctx, &outv, want_v.len())?,
            &want_v,
            1e-5,
        )?;
    }

    // Compressed cache store: latent RMSNorm plus trailing NeoX K RoPE.
    {
        let (rank, n_rot, max_ctx, pos, base, eps) = (4, 4, 5, 2, 10_000.0, 1e-6);
        let total = rank + n_rot;
        let kv = vals(total, 17);
        let norm = vals(rank, 18)
            .iter()
            .map(|x| 0.5 + x.abs())
            .collect::<Vec<_>>();
        let scale =
            1.0 / (kv[..rank].iter().map(|x| x * x).sum::<f32>() / rank as f32 + eps).sqrt();
        let mut row = vec![0.0; total];
        for i in 0..rank {
            row[i] = kv[i] * scale * norm[i];
        }
        for i in 0..n_rot / 2 {
            let (a, b) = rope_pair(kv[rank + i], kv[rank + i + n_rot / 2], pos, i, n_rot, base);
            row[rank + i] = a;
            row[rank + i + n_rot / 2] = b;
        }
        let (kb, nb, cache) = (
            up(&ctx, &kv)?,
            up(&ctx, &norm)?,
            ctx.alloc(max_ctx * total * 4)?,
        );
        k.mla_store_cache_f32(
            cache.ptr, kb.ptr, nb.ptr, pos, rank, n_rot, max_ctx, eps, pos, base,
        )?;
        let got = down(&ctx, &cache, max_ctx * total)?;
        check(
            "mla_store_cache_f32",
            &got[pos * total..(pos + 1) * total],
            &row,
            2e-4,
        )?;
    }

    // CSA indexer query uses leading partial interleaved RoPE, unlike main MLA.
    {
        let (heads, hdim, n_rot, pos, base) = (2, 8, 4, 3, 10_000.0);
        let x = vals(heads * hdim, 35);
        let mut want = x.clone();
        for h in 0..heads {
            for i in 0..n_rot / 2 {
                let off = h * hdim;
                let (a, b) = rope_pair(x[off + 2 * i], x[off + 2 * i + 1], pos, i, n_rot, base);
                want[off + 2 * i] = a;
                want[off + 2 * i + 1] = b;
            }
        }
        let xb = up(&ctx, &x)?;
        k.rope_f32(xb.ptr, hdim, heads, pos, n_rot, base, false)?;
        check(
            "rope_f32(indexer leading)",
            &down(&ctx, &xb, x.len())?,
            &want,
            2e-4,
        )?;
    }

    // CSA raw indexer K/gate cache store, including a grid-stride dim > 256.
    {
        let (dim, max_ctx, pos) = (300, 4, 2);
        let raw_k0 = vals(max_ctx * dim, 23);
        let raw_gate0 = vals(max_ctx * dim, 24);
        let key = vals(dim, 25);
        let gate = vals(dim, 26);
        let mut want_k = raw_k0.clone();
        let mut want_gate = raw_gate0.clone();
        want_k[pos * dim..(pos + 1) * dim].copy_from_slice(&key);
        want_gate[pos * dim..(pos + 1) * dim].copy_from_slice(&gate);
        let (kb, gb, rk, rg) = (
            up(&ctx, &key)?,
            up(&ctx, &gate)?,
            up(&ctx, &raw_k0)?,
            up(&ctx, &raw_gate0)?,
        );
        k.indexer_store_f32(rk.ptr, rg.ptr, kb.ptr, gb.ptr, pos, dim, max_ctx)?;
        check(
            "indexer_store_f32(raw_k)",
            &down(&ctx, &rk, raw_k0.len())?,
            &want_k,
            0.0,
        )?;
        check(
            "indexer_store_f32(raw_gate)",
            &down(&ctx, &rg, raw_gate0.len())?,
            &want_gate,
            0.0,
        )?;
    }

    // CSA weighted pooling + LayerNorm + leading interleaved RoPE.
    {
        let (dim, kpool, rotary, max_ctx, block, rope_pos) = (8, 4, 4, 8, 1, 4);
        let (eps, base) = (1e-5, 10_000.0);
        let raw_k = vals(max_ctx * dim, 27);
        let raw_gate = vals(max_ctx * dim, 28);
        let ape = vals(kpool * dim, 29);
        let norm_w = vals(dim, 30).iter().map(|x| 0.5 + x.abs()).collect::<Vec<_>>();
        let norm_b = vals(dim, 31);
        let start = block * kpool;
        let mut pooled = vec![0.0; dim];
        for d in 0..dim {
            let logits: Vec<f32> = (0..kpool)
                .map(|j| raw_gate[(start + j) * dim + d] + ape[j * dim + d])
                .collect();
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|x| (x - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            pooled[d] = (0..kpool)
                .map(|j| exps[j] * raw_k[(start + j) * dim + d])
                .sum::<f32>()
                / sum;
        }
        let mean = pooled.iter().sum::<f32>() / dim as f32;
        let var = pooled.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / dim as f32;
        let inv_std = 1.0 / (var + eps).sqrt();
        let mut want_row: Vec<f32> = (0..dim)
            .map(|d| (pooled[d] - mean) * inv_std * norm_w[d] + norm_b[d])
            .collect();
        for i in 0..rotary / 2 {
            let (a, b) = rope_pair(want_row[2 * i], want_row[2 * i + 1], rope_pos, i, rotary, base);
            want_row[2 * i] = a;
            want_row[2 * i + 1] = b;
        }
        let pooled0 = vals(max_ctx / kpool * dim, 32);
        let mut want = pooled0.clone();
        want[block * dim..(block + 1) * dim].copy_from_slice(&want_row);
        let (out, rk, rg, ab, nw, nb) = (
            up(&ctx, &pooled0)?,
            up(&ctx, &raw_k)?,
            up(&ctx, &raw_gate)?,
            up(&ctx, &ape)?,
            up(&ctx, &norm_w)?,
            up(&ctx, &norm_b)?,
        );
        k.indexer_pool_f32(
            out.ptr, rk.ptr, rg.ptr, ab.ptr, nw.ptr, nb.ptr, block, kpool, dim,
            rotary, max_ctx, eps, rope_pos, base,
        )?;
        check(
            "indexer_pool_f32",
            &down(&ctx, &out, want.len())?,
            &want,
            8e-4,
        )?;
    }

    // Absorbed attention over the compressed cache.
    {
        let (heads, rank, n_rot, seq, max_ctx) = (2, 3, 2, 4, 5);
        let total = rank + n_rot;
        let q = vals(heads * total, 19);
        let cache = vals(max_ctx * total, 20);
        let scale = 0.37;
        let mut want = vec![0.0; heads * rank];
        for h in 0..heads {
            let mut scores = Vec::with_capacity(seq);
            for t in 0..seq {
                let score = (0..total)
                    .map(|d| q[h * total + d] * cache[t * total + d])
                    .sum::<f32>()
                    * scale;
                scores.push(score);
            }
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for t in 0..seq {
                for d in 0..rank {
                    want[h * rank + d] += exps[t] / sum * cache[t * total + d];
                }
            }
        }
        let (qb, cb, out) = (up(&ctx, &q)?, up(&ctx, &cache)?, ctx.alloc(want.len() * 4)?);
        k.mla_attn_decode_f32(
            out.ptr, qb.ptr, cb.ptr, None, heads, total, rank, seq, max_ctx, scale,
        )?;
        check(
            "mla_attn_decode_f32",
            &down(&ctx, &out, want.len())?,
            &want,
            3e-4,
        )?;
    }

    // Masked absorbed attention: masked prefix must not create online-softmax NaNs.
    {
        let (heads, rank, n_rot, seq, max_ctx) = (2, 3, 2, 5, 5);
        let total = rank + n_rot;
        let q = vals(heads * total, 33);
        let cache = vals(max_ctx * total, 34);
        let mask = [CSA_MASK_DROP, CSA_MASK_DROP, 0.0, CSA_MASK_DROP, 0.0];
        let scale = 0.37;
        let mut want = vec![0.0; heads * rank];
        for h in 0..heads {
            let visible: Vec<usize> = (0..seq).filter(|t| mask[*t] == 0.0).collect();
            let scores: Vec<f32> = visible
                .iter()
                .map(|t| {
                    (0..total)
                        .map(|d| q[h * total + d] * cache[t * total + d])
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (i, t) in visible.iter().enumerate() {
                for d in 0..rank {
                    want[h * rank + d] += exps[i] / sum * cache[t * total + d];
                }
            }
        }
        let (qb, cb, mb, out) = (
            up(&ctx, &q)?,
            up(&ctx, &cache)?,
            up(&ctx, &mask)?,
            ctx.alloc(want.len() * 4)?,
        );
        k.mla_attn_decode_f32(
            out.ptr, qb.ptr, cb.ptr, Some(mb.ptr), heads, total, rank, seq, max_ctx, scale,
        )?;
        check(
            "mla_attn_decode_f32(masked prefix)",
            &down(&ctx, &out, want.len())?,
            &want,
            3e-4,
        )?;
    }

    // Extreme dropped logits cannot cancel a finite additive mask; all-dropped rows return zero.
    {
        let (heads, rank, total, seq, max_ctx) = (1, 1, 1, 2, 2);
        let q = [1.0f32];
        let cache = [1.0e30f32, 2.0];
        let (qb, cb, out) = (up(&ctx, &q)?, up(&ctx, &cache)?, ctx.alloc(4)?);
        let mask = [CSA_MASK_DROP, 0.0];
        let mb = up(&ctx, &mask)?;
        k.mla_attn_decode_f32(
            out.ptr, qb.ptr, cb.ptr, Some(mb.ptr), heads, total, rank, seq, max_ctx, 1.0,
        )?;
        check(
            "mla_attn_decode_f32(extreme drop)",
            &down(&ctx, &out, 1)?,
            &[2.0],
            0.0,
        )?;

        let all_dropped = [CSA_MASK_DROP, CSA_MASK_DROP];
        let mb_all = up(&ctx, &all_dropped)?;
        k.mla_attn_decode_f32(
            out.ptr, qb.ptr, cb.ptr, Some(mb_all.ptr), heads, total, rank, seq, max_ctx, 1.0,
        )?;
        check(
            "mla_attn_decode_f32(all dropped)",
            &down(&ctx, &out, 1)?,
            &[0.0],
            0.0,
        )?;
    }

    // Head-wise sigmoid output gate.
    {
        let (vdim, heads) = (3, 2);
        let x = vals(vdim * heads, 21);
        let gate = vals(heads, 22);
        let want: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, v)| v * sigmoid(gate[i / vdim]))
            .collect();
        let (xb, gb, out) = (up(&ctx, &x)?, up(&ctx, &gate)?, ctx.alloc(x.len() * 4)?);
        k.mla_head_gate_f32(out.ptr, xb.ptr, gb.ptr, vdim, x.len())?;
        check(
            "mla_head_gate_f32",
            &down(&ctx, &out, x.len())?,
            &want,
            2e-5,
        )?;
    }

    println!("ALL SYNTHETIC BAILINGMOE V3 KERNEL ORACLES PASSED");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Ling synthetic kernel oracle FAILED: {e}");
        std::process::exit(1);
    }
}
