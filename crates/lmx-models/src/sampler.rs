//! Token sampler: greedy argmax, temperature, top-k, top-p, min-p, and repeat penalty.

pub const REPEAT_PENALTY_WINDOW: usize = 64;

/// Build unique `(token_id, occurrence_count)` pairs for the last 64 history tokens.
///
/// The CPU and GPU paths both use this so duplicate tokens are penalized once per occurrence,
/// out-of-vocabulary IDs are ignored, and each token's floating-point operations stay in order.
pub fn repeat_penalty_pairs(history: &[u32], vocab: usize) -> ([(u32, u32); REPEAT_PENALTY_WINDOW], usize) {
    let mut pairs = [(0u32, 0u32); REPEAT_PENALTY_WINDOW];
    let mut count = 0usize;
    let start = history.len().saturating_sub(REPEAT_PENALTY_WINDOW);
    for &id in &history[start..] {
        if id as usize >= vocab {
            continue;
        }
        if let Some(existing) = pairs[..count].iter_mut().find(|(token, _)| *token == id) {
            existing.1 += 1;
        } else {
            pairs[count] = (id, 1);
            count += 1;
        }
    }
    (pairs, count)
}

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
    candidates: Vec<(u32, f32)>,
    probabilities: Vec<f32>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self { cfg, rng: seed, candidates: Vec::new(), probabilities: Vec::new() }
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
            let rp = self.cfg.repeat_penalty;
            let (pairs, count) = repeat_penalty_pairs(history, logits.len());
            for &(id, occurrences) in &pairs[..count] {
                for _ in 0..occurrences {
                    let v = &mut logits[id as usize];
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
        let k = match self.cfg.top_k {
            0 => logits.len(),
            k => k.min(logits.len()),
        };
        if k == 0 {
            return 0;
        }
        let random = self.next_f32();
        let cands = &mut self.candidates;
        cands.clear();
        if k <= 256 && logits.len() > 4 * k {
            // Keep a sorted shortlist. After warmup most vocabulary entries
            // cost one comparison and never reach the candidate buffer.
            for (id, &logit) in logits.iter().enumerate() {
                let value = logit * inv_t;
                if cands.len() == k && value <= cands[k - 1].1 {
                    continue;
                }
                let slot = cands.partition_point(|&(_, v)| v >= value);
                if slot < k {
                    if cands.len() == k {
                        cands.pop();
                    }
                    cands.insert(slot, (id as u32, value));
                }
            }
        } else {
            cands.extend(logits.iter().enumerate().map(|(i, &v)| (i as u32, v * inv_t)));
            let descending = |a: &(u32, f32), b: &(u32, f32)| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0))
            };
            if k < cands.len() {
                cands.select_nth_unstable_by(k, descending);
                cands.truncate(k);
            }
            cands.sort_unstable_by(descending);
        }

        let max_l = cands[0].1;
        let probs = &mut self.probabilities;
        probs.clear();
        probs.extend(cands.iter().map(|&(_, l)| (l - max_l).exp()));
        let sum: f32 = probs.iter().sum();
        if sum > 0.0 {
            for p in probs.iter_mut() {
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
            for &p in probs.iter() {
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
        let mut r = random * norm;
        for (i, &p) in probs.iter().enumerate() {
            r -= p;
            if r <= 0.0 {
                return cands[i].0;
            }
        }
        cands.last().map(|c| c.0).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortlist_matches_full_ranking_with_ties_and_reuse() {
        for k in [1, 40, 256, 257, 0] {
            let mut sampler = Sampler::new(SamplerConfig {
                temperature: 0.6, top_k: k, min_p: 0.0, top_p: 1.0, ..Default::default()
            });
            for shift in [0, 17, 81] {
                let mut logits: Vec<_> = (0..8192).map(|i| ((i * 437 + shift) % 781) as f32 - 400.0).collect();
                sampler.sample(&mut logits, &[]);
                let mut ids: Vec<_> = (0..logits.len()).collect();
                ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                if k > 0 { ids.truncate(k); }
                assert_eq!(sampler.candidates.iter().map(|x| x.0 as usize).collect::<Vec<_>>(), ids);
            }
        }
    }

    #[test]
    fn repeat_pairs_preserve_duplicates_window_and_vocab_bounds() {
        let mut history: Vec<u32> = (0..70).collect();
        history.extend_from_slice(&[3, 3, 999]);
        let (pairs, count) = repeat_penalty_pairs(&history, 100);
        assert_eq!(count, 62); // IDs 9..69 plus ID 3; ID 999 is outside the vocabulary.
        assert!(pairs[..count].iter().any(|&(id, n)| id == 3 && n == 2));
        assert!(!pairs[..count].iter().any(|&(id, _)| id == 999 || id < 9 && id != 3));
        assert_eq!(pairs[..count].iter().map(|p| p.1).sum::<u32>(), 63);
    }

    #[test]
    fn repeated_penalty_matches_direct_reference() {
        let history = [1, 2, 1, 3, 2, 1];
        let original = [0.5, 8.0, -2.0, 4.0, 1.0];
        let mut actual = original;
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.25,
            ..Default::default()
        });
        sampler.sample(&mut actual, &history);

        let mut expected = original;
        for &id in &history {
            let v = &mut expected[id as usize];
            if *v > 0.0 {
                *v /= 1.25;
            } else {
                *v *= 1.25;
            }
        }
        assert_eq!(actual, expected);
    }
}
