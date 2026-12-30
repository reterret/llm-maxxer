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
    arena: GpuBuf<'a>,
    staging: PinnedBuf<'a>,
    /// One event is sufficient because the single pinned staging buffer serializes all DMA.
    ready_event: CuEvent,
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

impl<'a> VramExpertPool<'a> {
    pub fn new(ctx: &'a CudaContext, num_slots: usize, slot_bytes: usize) -> Result<Self, String> {
        let num_slots = num_slots.max(1);
        let align_slot = slot_bytes.max(256).div_ceil(256) * 256;
        let total = num_slots.checked_mul(align_slot).ok_or_else(|| "VRAM pool size overflow".to_string())?;
        let arena = ctx.alloc(total)?;
        let mut staging = ctx.alloc_pinned(align_slot)?;
        // Include the bounded DMA staging allocation in RSS before any RAM-cap finalization.
        staging.as_mut_slice().fill(0);
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(SlotMeta { key: None, stamp: 0, freq: 0, pinned_layer: false });
        }
        let ready_event = ctx.create_event(true)?;
        Ok(Self { ctx, arena, staging, ready_event, num_slots, slot_bytes: align_slot, slots, key_to_slot: HashMap::with_capacity(num_slots), clock: 0, hits: 0, misses: 0, evictions: 0, dma_bytes: 0 })
    }

    pub fn slot_ptr(&self, slot: usize) -> CuDevicePtr {
        self.arena.ptr + ((slot * self.slot_bytes) as u64)
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    pub fn lookup(&mut self, key: (u32, u32)) -> Option<CuDevicePtr> {
        if let Some(&slot) = self.key_to_slot.get(&key) {
            self.clock = self.clock.wrapping_add(1);
            self.slots[slot].stamp = self.clock;
            self.slots[slot].freq = self.slots[slot].freq.saturating_add(1).min(8);
            self.hits += 1;
            return Some(self.slot_ptr(slot));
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
            return Ok(self.slot_ptr(slot));
        }
        let victim = self.pick_victim(Some(key.0));
        if let Some(old_key) = self.slots[victim].key.take() {
            self.key_to_slot.remove(&old_key);
            self.evictions += 1;
            // Ensure compute_stream finished reading the victim slot before DMA overwrites it.
            self.ctx.sync_compute()?;
        }
        let dst = self.slot_ptr(victim);

        if async_dma {
            // Wait if previous DMA using staging is still in flight, then copy & issue async H2D.
            self.ctx.sync_dma()?;
            self.staging.as_mut_slice()[..data.len()].copy_from_slice(data);
            self.ctx.upload_async(dst, self.staging.ptr, data.len(), self.ctx.dma_stream)?;
            self.ctx.record_event(self.ready_event, self.ctx.dma_stream)?;
            self.ctx.wait_event(self.ctx.compute_stream, self.ready_event)?;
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
        if data_len > self.slot_bytes {
            return Err(format!("expert size {data_len} exceeds slot {}", self.slot_bytes));
        }
        if let Some(&slot) = self.key_to_slot.get(&key) {
            self.clock = self.clock.wrapping_add(1);
            self.slots[slot].stamp = self.clock;
            return Ok(self.slot_ptr(slot));
        }
        let victim = self.pick_victim(Some(key.0));
        if let Some(old_key) = self.slots[victim].key.take() {
            self.key_to_slot.remove(&old_key);
            self.evictions += 1;
            self.ctx.sync_compute()?;
        }
        let dst = self.slot_ptr(victim);
        self.ctx.sync_dma()?;
        fill_staging(&mut self.staging.as_mut_slice()[..data_len])?;
        self.ctx.upload_async(dst, self.staging.ptr, data_len, self.ctx.dma_stream)?;
        self.ctx.record_event(self.ready_event, self.ctx.dma_stream)?;
        self.ctx.wait_event(self.ctx.compute_stream, self.ready_event)?;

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
        // return an error, so make a best-effort full synchronization before releasing them.
        let _ = self.ctx.sync_dma();
        let _ = self.ctx.sync_compute();
        self.ctx.destroy_event(self.ready_event);
    }
}
