//! Token sampler: greedy argmax, temperature, top-k, top-p, min-p, and repeat penalty.

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.05,
            seed: 0x5EED_CAFE_1234_5678,
        }
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self { cfg, rng: seed }
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        if self.cfg.repeat_penalty > 1.0 && !history.is_empty() {
            let win = history.len().saturating_sub(64);
            let rp = self.cfg.repeat_penalty;
            for &id in &history[win..] {
                if let Some(v) = logits.get_mut(id as usize) {
                    if *v > 0.0 {
                        *v /= rp;
                    } else {
                        *v *= rp;
                    }
                }
            }
        }

        if self.cfg.temperature <= 1e-6 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }

        let inv_t = 1.0 / self.cfg.temperature;
        let mut cands: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v * inv_t))
            .collect();

        let top_k = if self.cfg.top_k > 0 {
            self.cfg.top_k.min(cands.len())
        } else {
            cands.len()
        };
        if top_k < cands.len() {
            cands.select_nth_unstable_by(top_k, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            cands.truncate(top_k);
        }
        cands.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let max_l = cands[0].1;
        let mut probs: Vec<f32> = cands.iter().map(|&(_, l)| (l - max_l).exp()).collect();
        let sum: f32 = probs.iter().sum();
        if sum > 0.0 {
            for p in &mut probs {
                *p /= sum;
            }
        }

        if self.cfg.min_p > 0.0 && !probs.is_empty() {
            let thr = probs[0] * self.cfg.min_p;
            let keep = probs.iter().take_while(|&&p| p >= thr).count().max(1);
            probs.truncate(keep);
            cands.truncate(keep);
        }

        if self.cfg.top_p < 1.0 && probs.len() > 1 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &p in &probs {
                cum += p;
                keep += 1;
                if cum >= self.cfg.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
            cands.truncate(keep.max(1));
        }

        let norm: f32 = probs.iter().sum();
        let mut r = self.next_f32() * norm;
        for (i, &p) in probs.iter().enumerate() {
            r -= p;
            if r <= 0.0 {
                return cands[i].0;
            }
        }
        cands.last().map(|c| c.0).unwrap_or(0)
    }
}
