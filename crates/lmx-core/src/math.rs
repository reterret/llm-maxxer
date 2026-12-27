//! Reference FP32 math primitives used for CPU verification and fallback execution.

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
pub fn relu_sqr(x: f32) -> f32 {
    if x > 0.0 {
        x * x
    } else {
        0.0
    }
}

pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let scale = 1.0 / (sum_sq / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * scale * weight[i];
    }
}

pub fn layernorm_affine(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mean = x.iter().copied().sum::<f32>() / (n as f32);
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
}

pub fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    let mut sum_sq = 0.0f32;
    for &v in x.iter() {
        sum_sq += v * v;
    }
    let scale = 1.0 / (sum_sq + eps).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Apply RoPE to a single head vector `v` of length `head_dim`.
/// `neox`: true = split-half `(i, i + n_rot/2)`, false = interleaved `(2i, 2i+1)`.
pub fn apply_rope_head(v: &mut [f32], pos: usize, n_rot: usize, freq_base: f32, neox: bool) {
    let half = n_rot / 2;
    let p = pos as f32;
    for i in 0..half {
        let freq = freq_base.powf(-((2 * i) as f32) / (n_rot as f32));
        let angle = p * freq;
        let (s, c) = angle.sin_cos();
        let (i0, i1) = if neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
        let x0 = v[i0];
        let x1 = v[i1];
        v[i0] = x0 * c - x1 * s;
        v[i1] = x0 * s + x1 * c;
    }
}

/// Select top-k `(index, weight)` pairs from `scores`.
/// If `use_sigmoid`, computes `sigmoid(logit)` before selection.
/// `bias` (if present) is added to selection score; when `bias_on_logit` is true it shifts logits before gating.
pub fn route_topk(
    logits: &[f32],
    bias: Option<&[f32]>,
    bias_on_logit: bool,
    k: usize,
    use_sigmoid: bool,
    norm_topk: bool,
    scale: f32,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    let k = k.min(n);
    let mut cands: Vec<(usize, f32, f32)> = Vec::with_capacity(n); // (idx, sel_score, raw_weight)

    let probs: Vec<f32> = if use_sigmoid {
        logits
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                let adj = if bias_on_logit {
                    l + bias.map_or(0.0, |b| b[i])
                } else {
                    l
                };
                sigmoid(adj)
            })
            .collect()
    } else {
        let mut p = logits.to_vec();
        if bias_on_logit {
            if let Some(b) = bias {
                for i in 0..n {
                    p[i] += b[i];
                }
            }
        }
        softmax_inplace(&mut p);
        p
    };

    for i in 0..n {
        let sel = if !bias_on_logit {
            probs[i] + bias.map_or(0.0, |b| b[i])
        } else {
            probs[i]
        };
        cands.push((i, sel, probs[i]));
    }

    cands.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    cands.truncate(k);

    let sum: f32 = if norm_topk {
        cands.iter().map(|c| c.2).sum::<f32>().max(1e-20)
    } else {
        1.0
    };

    cands
        .into_iter()
        .map(|(idx, _, w)| (idx, (w / sum) * scale))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_topk_sigmoid_score_bias_deepseek_nemochonk() {
        let logits = [0.0f32, 0.5, -0.5, 1.0];
        let bias = [0.9f32, 0.0, 0.0, 0.0]; // bumps idx 0 score above idx 3
        let out = route_topk(&logits, Some(&bias), false, 2, true, true, 3.16);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, 0); // sigmoid(0)+0.9 = 1.4 > sigmoid(1) = 0.731
        assert_eq!(out[1].0, 3);
        let wsum: f32 = out.iter().map(|p| p.1).sum();
        assert!((wsum - 3.16).abs() < 1e-4, "wsum={wsum}");
        // Unbiased weights must be used after selection (idx 3 > idx 0).
        assert!(out[1].1 > out[0].1);
    }

    #[test]
    fn route_topk_softmax_qwen4exp() {
        let logits = [1.0f32, 3.0, 2.0, -1.0];
        let out = route_topk(&logits, None, false, 2, false, true, 1.0);
        assert_eq!(out[0].0, 1);
        assert_eq!(out[1].0, 2);
        let wsum: f32 = out.iter().map(|p| p.1).sum();
        assert!((wsum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn norms_and_activations_sane() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!((softplus(25.0) - 25.0).abs() < 1e-5);
        assert!((silu(0.0)).abs() < 1e-6);
        let mut x = [3.0f32, 4.0];
        l2_norm_inplace(&mut x, 0.0);
        assert!((x[0] - 0.6).abs() < 1e-5 && (x[1] - 0.8).abs() < 1e-5);
        let mut out = [0.0f32; 4];
        rmsnorm(&[1.0, -1.0, 1.0, -1.0], &[2.0, 2.0, 2.0, 2.0], 0.0, &mut out);
        assert!((out[0] - 2.0).abs() < 1e-5 && (out[1] + 2.0).abs() < 1e-5);
    }

    #[test]
    fn rope_neox_preserves_norm() {
        let mut v = [0.3f32, -0.7, 1.2, 0.5];
        let n0: f32 = v.iter().map(|x| x * x).sum();
        apply_rope_head(&mut v, 17, 4, 10000.0, true);
        let n1: f32 = v.iter().map(|x| x * x).sum();
        assert!((n0 - n1).abs() < 1e-5);
    }
}
