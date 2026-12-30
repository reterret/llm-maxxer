//! Never grows past `cap_bytes`; evicts coldest entries on insert using O(1)-ish clock/LRU stamps.

use std::collections::HashMap;
use std::mem::size_of;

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

// Charge every occupied entry for its Entry, key, and an estimated HashMap bucket/control word.
// This is deliberately consistent on insert, replacement, and eviction rather than tracking only
// payload length. Vec capacity is charged separately because it is the allocation RSS actually
// retains, including spare capacity.
const ENTRY_OVERHEAD_BYTES: u64 = (size_of::<Entry>() + size_of::<CacheKey>() + size_of::<usize>()) as u64;

/// Frequency-aware bounded RAM cache (S3-FIFO / LFU-LRU hybrid):
/// resists one-shot cold expert thrashing while strictly obeying `cap_bytes` under its accounting.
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

    /// Conservative bytes charged for an entry whose vector capacity is `payload_capacity`.
    /// Callers use this for pre-allocation admission; insert rechecks the vector's actual capacity.
    pub fn accounted_entry_bytes(payload_capacity: usize) -> u64 {
        u64::try_from(payload_capacity).unwrap_or(u64::MAX).saturating_add(ENTRY_OVERHEAD_BYTES)
    }

    fn entry_bytes(entry: &Entry) -> u64 {
        Self::accounted_entry_bytes(entry.data.capacity())
    }

    pub fn remaining_bytes(&self) -> u64 {
        self.cap_bytes.saturating_sub(self.used_bytes)
    }

    /// Return whether an entry can be admitted without exceeding the cap. Replacement credits the
    /// old entry immediately; a new key must fit in remaining capacity before its blob is allocated.
    pub fn can_insert(&self, key: CacheKey, payload_bytes: usize) -> bool {
        if payload_bytes == 0 {
            return false;
        }
        let new_bytes = Self::accounted_entry_bytes(payload_bytes);
        if new_bytes > self.cap_bytes {
            return false;
        }
        let replaced_bytes = self.map.get(&key).map_or(0, Self::entry_bytes);
        let used_after_replace = self.used_bytes.saturating_sub(replaced_bytes);
        used_after_replace.saturating_add(new_bytes) <= self.cap_bytes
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
        // Empty entries are rejected even if their vector reserved capacity: otherwise a HashMap
        // and its buckets could grow while used_bytes remained zero.
        if data.is_empty() || self.cap_bytes == 0 {
            return;
        }
        let sz = Self::accounted_entry_bytes(data.capacity());
        if sz > self.cap_bytes {
            return;
        }
        if let Some(old) = self.map.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(Self::entry_bytes(&old));
        }
        while self.used_bytes.saturating_add(sz) > self.cap_bytes {
            if !self.evict_one() {
                break;
            }
        }
        if self.used_bytes.saturating_add(sz) > self.cap_bytes {
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        self.used_bytes = self.used_bytes.saturating_add(sz);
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
                self.used_bytes = self.used_bytes.saturating_sub(Self::entry_bytes(&e));
                self.evictions += 1;
                // Do not retain an unaccounted empty bucket array after the last entry leaves.
                if self.map.is_empty() {
                    self.map = HashMap::new();
                }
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
        // HashMap::clear would retain its bucket allocation; replace it so accounting and RSS agree.
        self.map = HashMap::new();
        self.used_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u32) -> CacheKey {
        CacheKey { layer: 0, id }
    }

    fn sized(len: usize, capacity: usize) -> Vec<u8> {
        let mut data = Vec::with_capacity(capacity);
        data.resize(len, 0x5a);
        data
    }

    #[test]
    fn accounts_vector_capacity_and_entry_overhead() {
        let mut pool = BoundedRamPool::new(4096);
        let data = sized(3, 128);
        let capacity = data.capacity();
        pool.insert(key(1), data);
        let expected = BoundedRamPool::accounted_entry_bytes(capacity);
        assert!(expected > 128);
        assert_eq!(pool.stats().used_bytes, expected);
        assert_eq!(pool.remaining_bytes(), 4096 - expected);
    }

    #[test]
    fn rejects_empty_entries_even_with_reserved_capacity() {
        let mut pool = BoundedRamPool::new(4096);
        pool.insert(key(1), Vec::new());
        pool.insert(key(2), Vec::with_capacity(128));
        assert_eq!(pool.stats().entries, 0);
        assert_eq!(pool.stats().used_bytes, 0);
        assert!(!pool.can_insert(key(3), 0));
    }

    #[test]
    fn replacement_and_eviction_use_the_same_accounting() {
        let first = sized(16, 64);
        let first_cap = first.capacity();
        let second = sized(16, 32);
        let second_cap = second.capacity();
        let replacement = sized(8, 24);
        let replacement_cap = replacement.capacity();
        let cap = BoundedRamPool::accounted_entry_bytes(first_cap)
            .saturating_add(BoundedRamPool::accounted_entry_bytes(second_cap));
        let mut pool = BoundedRamPool::new(cap);
        pool.insert(key(1), first);
        pool.insert(key(2), second);
        assert_eq!(pool.stats().used_bytes, cap);
        assert!(!pool.can_insert(key(3), 1), "a new blob must not fit before eviction");

        assert!(pool.can_insert(key(1), replacement_cap));
        pool.insert(key(1), replacement);
        let expected = BoundedRamPool::accounted_entry_bytes(replacement_cap)
            .saturating_add(BoundedRamPool::accounted_entry_bytes(second_cap));
        assert_eq!(pool.stats().used_bytes, expected);
        assert_eq!(pool.stats().entries, 2);

        pool.insert(key(3), sized(16, 64));
        assert!(pool.stats().used_bytes <= pool.stats().cap_bytes);
        assert_eq!(pool.stats().entries, 2);
        assert_eq!(pool.stats().evictions, 1);
        pool.clear();
        assert_eq!(pool.stats().used_bytes, 0);
        assert_eq!(pool.stats().entries, 0);
    }

    #[test]
    fn admission_handles_exact_fit_and_one_byte_over() {
        let data = sized(8, 64);
        let cost = BoundedRamPool::accounted_entry_bytes(data.capacity());
        let mut exact = BoundedRamPool::new(cost);
        assert!(exact.can_insert(key(1), data.capacity()));
        exact.insert(key(1), data);
        assert_eq!(exact.stats().used_bytes, cost);

        let over = BoundedRamPool::new(cost - 1);
        assert!(!over.can_insert(key(1), 64));
    }
}
