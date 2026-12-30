//! Strictly bounded host RAM cache (`BoundedRamPool`) for streamed MoE experts and PLE rows.
//! Never grows past `cap_bytes`; evicts coldest entries on insert using O(1)-ish clock/LRU stamps.

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub layer: u32,
    pub id: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CacheStats {
    pub cap_bytes: u64,
    pub used_bytes: u64,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl CacheStats {
    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            0.0
        } else {
            (self.hits as f64) / (tot as f64)
        }
    }
}

struct Entry {
    data: Vec<u8>,
    stamp: u64,
    freq: u8,
}

/// Frequency-aware bounded RAM cache (S3-FIFO / LFU-LRU hybrid):
/// resists one-shot cold expert thrashing while strictly obeying `cap_bytes`.
pub struct BoundedRamPool {
    cap_bytes: u64,
    used_bytes: u64,
    clock: u64,
    map: HashMap<CacheKey, Entry>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl BoundedRamPool {
    pub fn new(cap_bytes: u64) -> Self {
        Self {
            cap_bytes,
            used_bytes: 0,
            clock: 0,
            map: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn get(&mut self, key: CacheKey) -> Option<&[u8]> {
        self.clock = self.clock.wrapping_add(1);
        let clk = self.clock;
        if let Some(e) = self.map.get_mut(&key) {
            e.stamp = clk;
            e.freq = e.freq.saturating_add(1).min(8);
            self.hits += 1;
            return Some(&e.data);
        }
        self.misses += 1;
        None
    }

    pub fn insert(&mut self, key: CacheKey, data: Vec<u8>) {
        let sz = data.len() as u64;
        if self.cap_bytes == 0 || sz > self.cap_bytes {
            return;
        }
        if let Some(old) = self.map.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.data.len() as u64);
        }
        while self.used_bytes.saturating_add(sz) > self.cap_bytes {
            if !self.evict_one() {
                break;
            }
        }
        self.clock = self.clock.wrapping_add(1);
        self.used_bytes += sz;
        self.map.insert(
            key,
            Entry {
                data,
                stamp: self.clock,
                freq: 1,
            },
        );
    }

    fn evict_one(&mut self) -> bool {
        let victim = self
            .map
            .iter()
            .min_by_key(|(_, e)| {
                // Favor evicting freq==1 single-hit entries first, then oldest timestamp.
                let bucket = if e.freq <= 1 { 0u8 } else { 1u8 };
                (bucket, e.stamp)
            })
            .map(|(&k, _)| k);
        if let Some(k) = victim {
            if let Some(e) = self.map.remove(&k) {
                self.used_bytes = self.used_bytes.saturating_sub(e.data.len() as u64);
                self.evictions += 1;
                return true;
            }
        }
        false
    }

    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats { cap_bytes: self.cap_bytes, used_bytes: self.used_bytes, entries: self.map.len(), hits: self.hits, misses: self.misses, evictions: self.evictions }
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.used_bytes = 0;
    }
}
