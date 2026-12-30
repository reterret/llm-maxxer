//! GPU VRAM expert slot cache (`VramExpertPool`) with frequency-aware S3-FIFO/LRU eviction
//! and pinned-staging async DMA uploads on `dma_stream`.

use crate::driver::{CuDevicePtr, CuEvent, CudaContext, GpuBuf, PinnedBuf};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, Default)]
pub struct VramPoolStats {
    pub num_slots: usize,
    pub slot_bytes: usize,
    pub total_bytes: u64,
    pub occupied_slots: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub dma_bytes: u64,
}

impl VramPoolStats {
    pub fn hit_rate(&self) -> f64 {
        let t = self.hits + self.misses;
        if t == 0 {
            0.0
        } else {
            (self.hits as f64) / (t as f64)
        }
    }
}

struct SlotMeta {
    key: Option<(u32, u32)>,
    stamp: u64,
    freq: u8,
    pinned_layer: bool,
}

pub struct VramExpertPool<'a> {
    ctx: &'a CudaContext,
    arena: Option<GpuBuf<'a>>,
    staging: Option<PinnedBuf<'a>>,
    /// One event is sufficient because the single pinned staging buffer serializes all DMA.
    ready_event: Option<CuEvent>,
    num_slots: usize,
    slot_bytes: usize,
    slots: Vec<SlotMeta>,
    key_to_slot: HashMap<(u32, u32), usize>,
    clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    dma_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PoolGeometry {
    num_slots: usize,
    slot_bytes: usize,
    total_bytes: usize,
}

/// None is a true empty pool: the constructor returns before any CUDA allocation or event creation.
fn pool_geometry(num_slots: usize, slot_bytes: usize) -> Result<Option<PoolGeometry>, String> {
    if num_slots == 0 {
        return Ok(None);
    }
    let align_slot = slot_bytes
        .max(256)
        .div_ceil(256)
        .checked_mul(256)
        .ok_or_else(|| "VRAM pool slot size overflow".to_string())?;
    let total_bytes = num_slots.checked_mul(align_slot).ok_or_else(|| "VRAM pool size overflow".to_string())?;
    Ok(Some(PoolGeometry { num_slots, slot_bytes: align_slot, total_bytes }))
}

fn ensure_nonempty(num_slots: usize) -> Result<(), String> {
    if num_slots == 0 {
        Err("cannot insert into a zero-slot VRAM expert pool".into())
    } else {
        Ok(())
    }
}

impl<'a> VramExpertPool<'a> {
    pub fn new(ctx: &'a CudaContext, num_slots: usize, slot_bytes: usize) -> Result<Self, String> {
        let Some(geometry) = pool_geometry(num_slots, slot_bytes)? else {
            return Ok(Self {
                ctx,
                arena: None,
                staging: None,
                ready_event: None,
                num_slots: 0,
                slot_bytes: 0,
                slots: Vec::new(),
                key_to_slot: HashMap::new(),
                clock: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
                dma_bytes: 0,
            });
        };
        let arena = ctx.alloc(geometry.total_bytes)?;
        let mut staging = ctx.alloc_pinned(geometry.slot_bytes)?;
        // Include the bounded DMA staging allocation in RSS before any RAM-cap finalization.
        staging.as_mut_slice().fill(0);
        let mut slots = Vec::with_capacity(geometry.num_slots);
        for _ in 0..geometry.num_slots {
            slots.push(SlotMeta { key: None, stamp: 0, freq: 0, pinned_layer: false });
        }
        let ready_event = ctx.create_event(true)?;
        Ok(Self {
            ctx,
            arena: Some(arena),
            staging: Some(staging),
            ready_event: Some(ready_event),
            num_slots: geometry.num_slots,
            slot_bytes: geometry.slot_bytes,
            slots,
            key_to_slot: HashMap::with_capacity(geometry.num_slots),
            clock: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            dma_bytes: 0,
        })
    }

    fn slot_ptr(&self, slot: usize) -> Result<CuDevicePtr, String> {
        let arena = self.arena.as_ref().ok_or_else(|| "VRAM expert pool has no arena (zero slots)".to_string())?;
        if slot >= self.num_slots {
            return Err(format!("VRAM expert slot {slot} exceeds pool length {}", self.num_slots));
        }
        let offset = slot.checked_mul(self.slot_bytes).ok_or_else(|| "VRAM expert slot offset overflow".to_string())?;
        arena.ptr.checked_add(offset as u64).ok_or_else(|| "VRAM expert slot pointer overflow".to_string())
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    pub fn lookup(&mut self, key: (u32, u32)) -> Option<CuDevicePtr> {
        if let Some(&slot) = self.key_to_slot.get(&key) {
            let ptr = self.slot_ptr(slot).ok()?;
            self.clock = self.clock.wrapping_add(1);
            self.slots[slot].stamp = self.clock;
            self.slots[slot].freq = self.slots[slot].freq.saturating_add(1).min(8);
            self.hits += 1;
            return Some(ptr);
        }
        self.misses += 1;
        None
    }

    fn pick_victim(&self, protect_layer: Option<u32>) -> usize {
        if let Some(idx) = self.slots.iter().position(|s| s.key.is_none()) {
            return idx;
        }
        let mut best_idx = 0usize;
        let mut best_rank = (u8::MAX, u8::MAX, u64::MAX);
        for (i, s) in self.slots.iter().enumerate() {
            let same_layer = if s.key.map(|k| k.0) == protect_layer { 1u8 } else { 0u8 };
            let pin_flag = if s.pinned_layer { 2u8 } else { 0u8 };
            let freq_bucket = if s.freq <= 1 { 0u8 } else { 1u8 };
            let rank = (same_layer.max(pin_flag), freq_bucket, s.stamp);
            if rank < best_rank {
                best_rank = rank;
                best_idx = i;
            }
        }
        best_idx
    }

    /// Insert or replace an expert blob in VRAM using pinned host staging.
    /// When `async_dma` is true, queues on `dma_stream` and asks `compute_stream` to wait on the event.
    pub fn insert_bytes(
        &mut self,
        key: (u32, u32),
        data: &[u8],
        pinned_layer: bool,
        async_dma: bool,
    ) -> Result<CuDevicePtr, String> {
        ensure_nonempty(self.num_slots)?;
        if data.len() > self.slot_bytes {
            return Err(format!(
                "expert payload {} exceeds VRAM slot size {}",
                data.len(),
                self.slot_bytes
            ));
        }
        if let Some(&slot) = self.key_to_slot.get(&key) {
            self.clock = self.clock.wrapping_add(1);
            self.slots[slot].stamp = self.clock;
            return self.slot_ptr(slot);
        }
        let victim = self.pick_victim(Some(key.0));
        if let Some(old_key) = self.slots[victim].key.take() {
            self.key_to_slot.remove(&old_key);
            self.evictions += 1;
            // Ensure compute_stream finished reading the victim slot before DMA overwrites it.
            self.ctx.sync_compute()?;
        }
        let dst = self.slot_ptr(victim)?;

        if async_dma {
            // Wait if previous DMA using staging is still in flight, then copy & issue async H2D.
            self.ctx.sync_dma()?;
            {
                let staging = self.staging.as_mut().ok_or_else(|| "VRAM expert pool has no DMA staging".to_string())?;
                staging.as_mut_slice()[..data.len()].copy_from_slice(data);
                self.ctx.upload_async(dst, staging.ptr, data.len(), self.ctx.dma_stream)?;
            }
            let event = self.ready_event.ok_or_else(|| "VRAM expert pool has no DMA event".to_string())?;
            self.ctx.record_event(event, self.ctx.dma_stream)?;
            self.ctx.wait_event(self.ctx.compute_stream, event)?;
        } else {
            self.ctx.upload_sync(dst, data)?;
        }

        self.clock = self.clock.wrapping_add(1);
        self.slots[victim].key = Some(key);
        self.slots[victim].stamp = self.clock;
        self.slots[victim].freq = 1;
        self.slots[victim].pinned_layer = pinned_layer;
        self.key_to_slot.insert(key, victim);
        self.dma_bytes = self.dma_bytes.saturating_add(data.len() as u64);
        Ok(dst)
    }

    /// Direct upload into a victim slot from a caller-provided callback (avoids extra copy!).
    pub fn insert_with<F>(
        &mut self,
        key: (u32, u32),
        data_len: usize,
        pinned_layer: bool,
        fill_staging: F,
    ) -> Result<CuDevicePtr, String>
    where
        F: FnOnce(&mut [u8]) -> Result<(), String>,
    {
        ensure_nonempty(self.num_slots)?;
        if data_len > self.slot_bytes {
            return Err(format!("expert size {data_len} exceeds slot {}", self.slot_bytes));
        }
        if let Some(&slot) = self.key_to_slot.get(&key) {
            self.clock = self.clock.wrapping_add(1);
            self.slots[slot].stamp = self.clock;
            return self.slot_ptr(slot);
        }
        let victim = self.pick_victim(Some(key.0));
        if let Some(old_key) = self.slots[victim].key.take() {
            self.key_to_slot.remove(&old_key);
            self.evictions += 1;
            self.ctx.sync_compute()?;
        }
        let dst = self.slot_ptr(victim)?;
        self.ctx.sync_dma()?;
        {
            let staging = self.staging.as_mut().ok_or_else(|| "VRAM expert pool has no DMA staging".to_string())?;
            fill_staging(&mut staging.as_mut_slice()[..data_len])?;
            self.ctx.upload_async(dst, staging.ptr, data_len, self.ctx.dma_stream)?;
        }
        let event = self.ready_event.ok_or_else(|| "VRAM expert pool has no DMA event".to_string())?;
        self.ctx.record_event(event, self.ctx.dma_stream)?;
        self.ctx.wait_event(self.ctx.compute_stream, event)?;

        self.clock = self.clock.wrapping_add(1);
        self.slots[victim].key = Some(key);
        self.slots[victim].stamp = self.clock;
        self.slots[victim].freq = 1;
        self.slots[victim].pinned_layer = pinned_layer;
        self.key_to_slot.insert(key, victim);
        self.dma_bytes = self.dma_bytes.saturating_add(data_len as u64);
        Ok(dst)
    }

    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
        self.dma_bytes = 0;
    }

    pub fn stats(&self) -> VramPoolStats {
        VramPoolStats {
            num_slots: self.num_slots,
            slot_bytes: self.slot_bytes,
            total_bytes: (self.num_slots as u64) * (self.slot_bytes as u64),
            occupied_slots: self.key_to_slot.len(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            dma_bytes: self.dma_bytes,
        }
    }
}

impl<'a> Drop for VramExpertPool<'a> {
    fn drop(&mut self) {
        // The arena and pinned staging may still be referenced by asynchronous work. Drop cannot
        // return an error, so use the fail-closed guard before releasing them or the event.
        self.ctx.sync_before_drop();
        if let Some(event) = self.ready_event {
            self.ctx.destroy_event(event);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_slots_have_no_allocation_geometry_and_reject_insertion() {
        assert_eq!(pool_geometry(0, 4096).unwrap(), None);
        assert!(ensure_nonempty(0).unwrap_err().contains("zero-slot"));

        let geometry = pool_geometry(2, 257).unwrap().unwrap();
        assert_eq!(geometry.slot_bytes, 512);
        assert_eq!(geometry.total_bytes, 1024);
        assert!(ensure_nonempty(geometry.num_slots).is_ok());
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn zero_slot_pool_cuda_has_empty_stats_and_safe_operations() {
        let ctx = CudaContext::new(0).unwrap();
        let mut pool = VramExpertPool::new(&ctx, 0, 4096).unwrap();
        assert_eq!(pool.num_slots(), 0);
        assert_eq!(pool.slot_bytes(), 0);
        let stats = pool.stats();
        assert_eq!(stats.num_slots, 0);
        assert_eq!(stats.slot_bytes, 0);
        assert_eq!(stats.total_bytes, 0);
        assert_eq!(stats.occupied_slots, 0);
        assert!(pool.lookup((0, 0)).is_none());
        assert!(pool.insert_bytes((0, 0), &[1, 2, 3], false, false).unwrap_err().contains("zero-slot"));
        assert!(pool
            .insert_with((0, 0), 1, false, |_| -> Result<(), String> { panic!("zero-slot staging closure must not run") })
            .unwrap_err()
            .contains("zero-slot"));
        assert_eq!(pool.stats().total_bytes, 0);
        assert_eq!(pool.stats().occupied_slots, 0);
    }
}
