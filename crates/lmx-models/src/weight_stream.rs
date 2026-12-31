//! Runtime VRAM / pinned-RAM / direct-SSD weight packs.
//!
//! Large matrices are registered while a runner is loaded, but placement is deferred until its
//! KV/state/scratch allocations exist.  A detached [`WeightBuf`] keeps the existing `.buf.ptr`
//! call sites valid; the central store owns every pack allocation and rebinds detached pointers
//! immediately before use.

use lmx_core::quant::dequantize_row;
use lmx_core::QuantType;
use lmx_cuda::driver::CuDevicePtr;
use lmx_cuda::{CudaContext, GpuBuf, PinnedBuf};
use lmx_io::{DirectFileReader, TensorInfo};
use std::sync::Arc;

pub const PACK_ALIGN: usize = 256;
pub const STAGING_BYTES: usize = 4 * 1024 * 1024;
/// Canonical dequantization uses fixed-size scratch, independent of tensor row width.
pub const DECOMP_RAW_BYTES: usize = 1024 * 1024;
pub const DECOMP_F32_ELEMS: usize = DECOMP_RAW_BYTES / 4;
pub const HOST_READ_ELEMS: usize = DECOMP_F32_ELEMS;
const MAX_QUANT_BLOCK_ELEMS: usize = 256;
const MAX_QUANT_BLOCK_BYTES: usize = 210;
const VRAM_HEADROOM: u64 = 128 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackKey(pub usize);

/// Return true for a valid active-pack hit. Every miss invalidates the old marker before any
/// synchronization or overwrite; callers mark the new pack active only after a complete load.
fn begin_pack_load(current: &mut Option<PackKey>, key: PackKey) -> bool {
    if *current == Some(key) {
        true
    } else {
        *current = None;
        false
    }
}

fn complete_pack_load(current: &mut Option<PackKey>, key: PackKey) {
    *current = Some(key);
}

fn ensure_sealed(sealed: bool, operation: &str) -> Result<(), String> {
    if sealed {
        Ok(())
    } else {
        Err(format!("weight placement is not finalized; {operation} is forbidden until finalize succeeds"))
    }
}

fn mark_finalize_result(sealed: &mut bool, current: &mut Option<PackKey>, succeeded: bool) {
    *sealed = succeeded;
    if !succeeded {
        // No pointer into a partially placed or partially uploaded pack may remain usable.
        *current = None;
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct DeviceDemand {
    /// Packs not yet assigned a tier; only these may be allocated again on retry.
    unplaced_bytes: u64,
    /// Largest pack that is unplaced or retained outside stable VRAM and therefore needs the
    /// active working buffer. Retained pinned/SSD packs must never shrink that buffer on retry.
    max_active_pack: usize,
    retained_nonresident: bool,
}

/// Retained stable placements are already reflected in actual free VRAM/RSS and are not charged
/// again. Retained nonresident placements are also not reallocated, but still require working VRAM.
fn device_demand(packs: impl IntoIterator<Item = (PackKind, usize, Option<PackTier>)>) -> DeviceDemand {
    let mut demand = DeviceDemand::default();
    for (kind, pack_bytes, tier) in packs {
        if kind != PackKind::Device {
            continue;
        }
        match tier {
            Some(PackTier::Vram) => {}
            Some(PackTier::PinnedRam | PackTier::Ssd) => {
                demand.retained_nonresident = true;
                demand.max_active_pack = demand.max_active_pack.max(pack_bytes);
            }
            None => {
                demand.unplaced_bytes = demand.unplaced_bytes.saturating_add(pack_bytes as u64);
                demand.max_active_pack = demand.max_active_pack.max(pack_bytes);
            }
        }
    }
    demand
}

// An oversized output projection can otherwise also dictate the size of the streaming
// buffer, costing its entire size a second time on every decode step.
fn resident_outlier(sizes: impl Iterator<Item = (usize, usize)>, available: u64) -> Option<usize> {
    let (mut largest, mut second) = ((0, 0), 0);
    for (id, size) in sizes {
        if size > largest.1 {
            second = largest.1;
            largest = (id, size);
        } else {
            second = second.max(size);
        }
    }
    (largest.1 > second && (largest.1 as u64).saturating_add(second as u64) <= available)
        .then_some(largest.0)
}

fn expert_allowance(available: u64, trunk: u64, slot: u64, active: usize) -> u64 {
    // Keep room for at least one active group where possible. When the trunk
    // itself spills, prefer a small rotating pool over rereading the entire trunk.
    let floor = slot.saturating_mul(active.max(1) as u64).min(available);
    available.saturating_sub(trunk).max(floor)
}

fn finish_ssd_io<T>(stats: &mut WeightStreamStats, before: u64, after: u64, result: Result<T, String>) -> Result<T, String> {
    // Physical I/O may have completed before an error; always retain its byte delta.
    stats.ssd_read_bytes = stats.ssd_read_bytes.saturating_add(after.saturating_sub(before));
    result
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackTier {
    Vram,
    PinnedRam,
    Ssd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackData {
    Raw,
    F32 { qt: QuantType, cols: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackKind {
    /// Packs resolved into a device pointer for GEMM/kernel use.
    Device,
    /// Canonical f32 packs read into bounded host scratch for CPU-side math.
    Host,
}

#[derive(Debug, Clone)]
struct Segment {
    offset: usize,
    len: usize,
    info: TensorInfo,
    data: PackData,
}

#[derive(Debug, Clone)]
struct PackLayout {
    name: String,
    bytes: usize,
    segments: Vec<Segment>,
    kind: PackKind,
}

impl PackLayout {
    fn new(name: String, kind: PackKind) -> Self {
        Self { name, bytes: 0, segments: Vec::new(), kind }
    }

    fn add(&mut self, info: &TensorInfo, data: PackData) -> Result<DetachedWeight, String> {
        let offset = align_usize(self.bytes)?;
        let len = match data {
            PackData::Raw => usize::try_from(info.byte_len).map_err(|_| format!("tensor '{}' is too large for this platform", info.name))?,
            PackData::F32 { .. } => {
                let elems = usize::try_from(info.n_elems()).map_err(|_| format!("tensor '{}' has too many elements", info.name))?;
                elems.checked_mul(4).ok_or_else(|| format!("tensor '{}' byte size overflow", info.name))?
            }
        };
        if len == 0 {
            return Err(format!("tensor '{}' has an empty pack representation", info.name));
        }
        let end = offset.checked_add(len).ok_or_else(|| format!("pack '{}' size overflow", self.name))?;
        self.bytes = align_usize(end)?;
        self.segments.push(Segment { offset, len, info: info.clone(), data });
        Ok(DetachedWeight { pack: PackKey(usize::MAX), offset, len })
    }
}

#[derive(Debug, Clone, Copy)]
struct DetachedWeight {
    pack: PackKey,
    offset: usize,
    len: usize,
}

/// Metadata for a canonical f32 tensor owned by a host pack. It contains no weight data;
/// `WeightStore::read_host` fills caller-provided bounded scratch on demand.
#[derive(Debug, Clone)]
pub struct HostWeight {
    pack: PackKey,
    offset: usize,
    len: usize,
    elems: usize,
}

impl HostWeight {
    pub fn pack_key(&self) -> PackKey {
        self.pack
    }

    pub fn elems(&self) -> usize {
        self.elems
    }

    pub fn bytes(&self) -> usize {
        self.len
    }
}

/// A weight pointer with either private standalone ownership or a detached pack location.
/// Pack ownership always belongs to [`WeightStore`], never to the individual layer.
pub struct WeightBuf<'a> {
    pub ptr: CuDevicePtr,
    _owner: Option<GpuBuf<'a>>,
    detached: Option<DetachedWeight>,
}

impl<'a> WeightBuf<'a> {
    pub fn owned(buf: GpuBuf<'a>) -> Self {
        let ptr = buf.ptr;
        Self { ptr, _owner: Some(buf), detached: None }
    }

    fn detached(pack: PackKey, offset: usize, len: usize) -> Self {
        Self { ptr: 0, _owner: None, detached: Some(DetachedWeight { pack, offset, len }) }
    }

    pub fn pack_key(&self) -> Option<PackKey> {
        self.detached.map(|d| d.pack)
    }

    /// Bind this detached weight to a resolved pack base. Standalone buffers ignore the call.
    pub fn bind(&mut self, pack_base: CuDevicePtr) {
        if let Some(d) = self.detached {
            assert!(d.len > 0);
            self.ptr = pack_base.checked_add(d.offset as u64).expect("weight pointer overflow");
        }
    }
}

enum PackLocation<'a> {
    Unplaced,
    Vram(GpuBuf<'a>),
    PinnedRam(PinnedBuf<'a>),
    Ssd,
}

impl<'a> PackLocation<'a> {
    fn tier(&self) -> Option<PackTier> {
        match self {
            Self::Unplaced => None,
            Self::Vram(_) => Some(PackTier::Vram),
            Self::PinnedRam(_) => Some(PackTier::PinnedRam),
            Self::Ssd => Some(PackTier::Ssd),
        }
    }

    fn vram_ptr(&self) -> Option<CuDevicePtr> {
        match self {
            Self::Vram(buf) => Some(buf.ptr),
            _ => None,
        }
    }
}

struct Pack<'a> {
    layout: PackLayout,
    location: PackLocation<'a>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WeightStreamStats {
    pub hits: u64,
    pub misses: u64,
    pub ram_loads: u64,
    pub ssd_loads: u64,
    pub host_to_vram_bytes: u64,
    pub ssd_read_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackPlacement {
    pub name: String,
    pub bytes: u64,
    pub tier: PackTier,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementReport {
    pub packs: Vec<PackPlacement>,
    pub vram_bytes: u64,
    pub pinned_ram_bytes: u64,
    pub ssd_bytes: u64,
    pub working_bytes: u64,
    /// True when a registered trunk/host pack is outside stable VRAM. Routed-expert pool
    /// occupancy is reported separately and is not included in this flag.
    pub streaming: bool,
}

impl PlacementReport {
    pub fn summary(&self) -> String {
        format!("trunk packs VRAM {:.1} MiB + pinned RAM {:.1} MiB + SSD {:.1} MiB, active {:.1} MiB{}", self.vram_bytes as f64 / (1024.0 * 1024.0), self.pinned_ram_bytes as f64 / (1024.0 * 1024.0), self.ssd_bytes as f64 / (1024.0 * 1024.0), self.working_bytes as f64 / (1024.0 * 1024.0), if self.streaming { ", eager/trunk streaming" } else { ", trunk packs resident" })
    }
}

#[derive(Debug, Clone)]
struct FillScratch {
    raw_row: Vec<u8>,
    f32_row: Vec<f32>,
}

impl Default for FillScratch {
    fn default() -> Self {
        // Touch fixed allocations up front so RSS accounting includes them before placement.
        Self { raw_row: vec![0u8; DECOMP_RAW_BYTES + MAX_QUANT_BLOCK_BYTES], f32_row: vec![0.0f32; DECOMP_F32_ELEMS + MAX_QUANT_BLOCK_ELEMS] }
    }
}

/// Central owner of all registered weight packs and the active-pack working buffer.
pub struct WeightStore<'a> {
    ctx: &'a CudaContext,
    readers: Vec<Arc<DirectFileReader>>,
    packs: Vec<Pack<'a>>,
    working: Option<GpuBuf<'a>>,
    staging: PinnedBuf<'a>,
    scratch: FillScratch,
    current: Option<PackKey>,
    stats: WeightStreamStats,
    sealed: bool,
}

impl<'a> Drop for WeightStore<'a> {
    fn drop(&mut self) {
        self.ctx.sync_before_drop();
    }
}

impl<'a> WeightStore<'a> {
    pub fn new(ctx: &'a CudaContext, readers: Vec<Arc<DirectFileReader>>) -> Result<Self, String> {
        let mut staging = ctx.alloc_pinned(STAGING_BYTES)?;
        // Touch the allocation so process-RSS accounting includes the bounded staging buffer.
        staging.as_mut_slice().fill(0);
        Ok(Self { ctx, readers, packs: Vec::new(), working: None, staging, scratch: FillScratch::default(), current: None, stats: WeightStreamStats::default(), sealed: false })
    }

    pub fn create_pack(&mut self, name: impl Into<String>) -> Result<PackKey, String> {
        self.create_pack_kind(name, PackKind::Device)
    }

    /// Create a pack whose tensors are consumed through bounded host reads rather than a
    /// device pointer. Host packs never require the single device working buffer.
    pub fn create_host_pack(&mut self, name: impl Into<String>) -> Result<PackKey, String> {
        self.create_pack_kind(name, PackKind::Host)
    }

    fn create_pack_kind(&mut self, name: impl Into<String>, kind: PackKind) -> Result<PackKey, String> {
        if self.sealed {
            return Err("cannot register a weight pack after placement was finalized".into());
        }
        let key = PackKey(self.packs.len());
        self.packs.push(Pack { layout: PackLayout::new(name.into(), kind), location: PackLocation::Unplaced });
        Ok(key)
    }

    pub fn register_raw(&mut self, pack: PackKey, info: &TensorInfo) -> Result<WeightBuf<'a>, String> {
        self.expect_kind(pack, PackKind::Device)?;
        let detached = self.register(pack, info, PackData::Raw)?;
        Ok(WeightBuf::detached(pack, detached.offset, detached.len))
    }

    pub fn register_f32(&mut self, pack: PackKey, info: &TensorInfo) -> Result<WeightBuf<'a>, String> {
        self.expect_kind(pack, PackKind::Device)?;
        let data = f32_pack_data(info)?;
        let detached = self.register(pack, info, data)?;
        Ok(WeightBuf::detached(pack, detached.offset, detached.len))
    }

    /// Register a CPU-consumed tensor without allocating a host weight vector. The returned
    /// handle is only metadata; canonical f32 bytes are read in bounded chunks at use time.
    pub fn register_host_f32(&mut self, pack: PackKey, info: &TensorInfo) -> Result<HostWeight, String> {
        self.expect_kind(pack, PackKind::Host)?;
        let data = f32_pack_data(info)?;
        let detached = self.register(pack, info, data)?;
        let elems = usize::try_from(info.n_elems()).map_err(|_| format!("tensor '{}' has too many elements", info.name))?;
        Ok(HostWeight { pack, offset: detached.offset, len: detached.len, elems })
    }

    fn expect_kind(&self, pack: PackKey, kind: PackKind) -> Result<(), String> {
        let actual = self.packs.get(pack.0).ok_or_else(|| format!("invalid weight pack key {}", pack.0))?.layout.kind;
        if actual != kind {
            return Err(format!("weight pack {} has the wrong consumption kind", pack.0));
        }
        Ok(())
    }

    fn register(&mut self, pack: PackKey, info: &TensorInfo, data: PackData) -> Result<DetachedWeight, String> {
        if self.sealed {
            return Err("cannot register a weight after placement was finalized".into());
        }
        if info.shard_idx >= self.readers.len() {
            return Err(format!("tensor '{}' references missing shard {}", info.name, info.shard_idx));
        }
        let entry = self.packs.get_mut(pack.0).ok_or_else(|| format!("invalid weight pack key {}", pack.0))?;
        let mut detached = entry.layout.add(info, data)?;
        detached.pack = pack;
        Ok(detached)
    }

    pub fn total_bytes(&self) -> u64 {
        self.packs.iter().fold(0u64, |sum, p| sum.saturating_add(p.layout.bytes as u64))
    }

    pub fn max_pack_bytes(&self) -> usize {
        self.packs.iter().map(|p| p.layout.bytes).max().unwrap_or(0)
    }

    /// Bytes that need device addresses and therefore participate in working-set reservation.
    pub fn device_bytes(&self) -> u64 {
        self.packs.iter().filter(|p| p.layout.kind == PackKind::Device).fold(0u64, |sum, p| sum.saturating_add(p.layout.bytes as u64))
    }

    pub fn max_device_pack_bytes(&self) -> usize {
        self.packs.iter().filter(|p| p.layout.kind == PackKind::Device).map(|p| p.layout.bytes).max().unwrap_or(0)
    }

    /// The trunk runs for every token, while only a subset of experts is routed.
    pub(crate) fn expert_budget(&mut self, budget: u64, scratch: u64, slot: usize, active: usize) -> Result<u64, String> {
        let slot = slot.max(256) as u64;
        let available = try_available_vram(self.ctx, budget)?.saturating_sub(scratch);
        let trunk = self.device_bytes();
        if available.saturating_sub(trunk) >= slot {
            return Ok(available - trunk);
        }
        self.reserve_working_with_demand(budget, scratch.saturating_add(slot))?;
        let remaining = try_available_vram(self.ctx, budget)?.saturating_sub(scratch);
        Ok(expert_allowance(remaining, trunk, slot, active))
    }

    /// Reserve the active pack before expert pools or resident tiers consume the remaining VRAM.
    /// When all packs currently fit, no working buffer is needed and the caller must reserve
    /// `total_bytes()` while sizing other VRAM consumers.
    pub fn reserve_working(&mut self, vram_budget_bytes: u64) -> Result<bool, String> {
        self.reserve_working_with_demand(vram_budget_bytes, 0)
    }

    /// Reserve an active pack when this store plus other fixed VRAM consumers do not all fit.
    /// MoE runners include scratch and the minimum expert arena in this demand.
    pub fn reserve_working_with_demand(&mut self, vram_budget_bytes: u64, other_vram_demand: u64) -> Result<bool, String> {
        if self.sealed {
            return Err("weight placement was already finalized".into());
        }
        if self.working.is_some() {
            return Ok(true);
        }
        let available = try_available_vram(self.ctx, vram_budget_bytes)?;
        let demand = device_demand(self.packs.iter().map(|p| (p.layout.kind, p.layout.bytes, p.location.tier())));
        if !demand.retained_nonresident && demand.unplaced_bytes.saturating_add(other_vram_demand) <= available {
            return Ok(false);
        }
        let bytes = demand.max_active_pack;
        if bytes == 0 {
            return Ok(false);
        }
        if bytes as u64 > available {
            return Err(format!("indivisible weight pack requires {} bytes but only {} bytes of VRAM are available for the active working set", bytes, available));
        }
        self.working = Some(self.ctx.alloc(bytes)?);
        Ok(true)
    }

    /// Finalize actual placement using current free VRAM and process RSS. RAM packs are fully
    /// preloaded into pinned allocations; SSD packs perform no I/O until `resolve_pack`.
    pub fn finalize(&mut self, vram_budget_bytes: u64, ram_cap_bytes: u64) -> Result<PlacementReport, String> {
        if self.sealed {
            return Err("weight placement was already finalized".into());
        }
        // Keep the store unsealed until every placement and budget check succeeds. Existing
        // placements are retained on error and skipped on retry; partial placement is never
        // executable through resolve_pack/read_host. Include reservation in the same failure
        // boundary so every error invalidates any active-pack marker.
        let result = (|| {
            if self.working.is_none() {
                let available = try_available_vram(self.ctx, vram_budget_bytes)?;
                // Finalization has exclusive use of the remaining budget. Place a
                // unique large pack first, then size the active buffer from the rest.
                if self.device_bytes() > available && self.packs.iter().all(|p| p.location.tier().is_none()) {
                    let sizes = self.packs.iter().enumerate()
                        .filter(|(_, p)| p.layout.kind == PackKind::Device)
                        .map(|(idx, p)| (idx, p.layout.bytes));
                    if let Some(idx) = resident_outlier(sizes, available) {
                        self.make_resident(idx)?;
                    }
                }
                let demand = device_demand(self.packs.iter().map(|p| (p.layout.kind, p.layout.bytes, p.location.tier())));
                if demand.retained_nonresident || demand.unplaced_bytes > try_available_vram(self.ctx, vram_budget_bytes)? {
                    self.reserve_working(vram_budget_bytes)?;
                }
            }
            self.finalize_inner(vram_budget_bytes, ram_cap_bytes)
        })();
        mark_finalize_result(&mut self.sealed, &mut self.current, result.is_ok());
        result
    }

    fn make_resident(&mut self, idx: usize) -> Result<(), String> {
        let pack = &mut self.packs[idx];
        let buf = self.ctx.alloc(pack.layout.bytes)?;
        upload_layout(self.ctx, &pack.layout, &self.readers, &mut self.staging, &mut self.scratch, buf.ptr)?;
        pack.location = PackLocation::Vram(buf);
        Ok(())
    }

    fn finalize_inner(&mut self, vram_budget_bytes: u64, ram_cap_bytes: u64) -> Result<PlacementReport, String> {
        let mut available = try_available_vram(self.ctx, vram_budget_bytes)?;

        // Stable VRAM-owned resident packs. Device packs are placed first so host-only packs
        // cannot consume the working set or stable addresses needed by kernel packs. Placements
        // retained from a failed attempt are already reflected in actual free VRAM and must not
        // be allocated or subtracted a second time on retry.
        for kind in [PackKind::Device, PackKind::Host] {
            for idx in 0..self.packs.len() {
                if self.packs[idx].layout.kind != kind || self.packs[idx].location.tier().is_some() {
                    continue;
                }
                let bytes = self.packs[idx].layout.bytes;
                if bytes as u64 > available {
                    continue;
                }
                // WDDM can charge more than the payload (allocation granularity
                // and driver state). Account for the observed cost as we go.
                if self.working.is_some() || kind == PackKind::Host {
                    available = available.min(try_available_vram(self.ctx, vram_budget_bytes)?);
                }
                if bytes as u64 > available {
                    continue;
                }
                self.make_resident(idx)?;
                available = available.saturating_sub(bytes as u64);
            }
        }

        // Preload every possible remaining pack into pinned RAM. This is deliberately not an
        // evictable BoundedRamPool: a RAM-tier pack never needs canonical SSD reads at resolve.
        let mut ram_available = ram_remaining_after_rss(ram_cap_bytes, lmx_core::try_current_rss_bytes(), ram_headroom_bytes(ram_cap_bytes))?;
        for kind in [PackKind::Device, PackKind::Host] {
            for idx in 0..self.packs.len() {
                if self.packs[idx].layout.kind != kind || self.packs[idx].location.tier().is_some() {
                    continue;
                }
                let bytes = self.packs[idx].layout.bytes;
                if bytes as u64 > ram_available {
                    self.packs[idx].location = PackLocation::Ssd;
                    continue;
                }
                let mut buf = self.ctx.alloc_pinned(bytes)?;
                fill_pinned_layout(&self.packs[idx].layout, &self.readers, &mut self.scratch, buf.as_mut_slice())?;
                self.packs[idx].location = PackLocation::PinnedRam(buf);
                ram_available = ram_available.saturating_sub(bytes as u64);
            }
        }

        if self.packs.iter().any(|p| p.layout.kind == PackKind::Device && p.location.tier() != Some(PackTier::Vram)) {
            let working = self.working.as_ref().ok_or_else(|| "nonresident weight packs exist without an active VRAM working buffer".to_string())?;
            for pack in &self.packs {
                if pack.layout.kind == PackKind::Device && pack.location.tier() != Some(PackTier::Vram) && pack.layout.bytes > working.len {
                    return Err(format!("indivisible pack '{}' needs {} bytes but the post-allocation working buffer is {} bytes", pack.layout.name, pack.layout.bytes, working.len));
                }
            }
        } else {
            // Reservation was conservative (e.g. combined MoE demand); stable resident packs make
            // the active buffer unnecessary, so return its VRAM and restore true full-VRAM mode.
            self.working = None;
            self.current = None;
        }
        let (free, total) = self.ctx.try_mem_info()?;
        let used = total.saturating_sub(free);
        if used > vram_budget_bytes {
            return Err(format!("weight placement exceeds the VRAM budget: actual {used} > {vram_budget_bytes} bytes; fixed/expert allocations leave insufficient working room"));
        }
        let rss = lmx_core::try_current_rss_bytes().map_err(|e| format!("cannot enforce the RAM cap because RSS is unavailable: {e}"))?;
        let reserved_rss = rss.saturating_add(ram_headroom_bytes(ram_cap_bytes));
        if reserved_rss > ram_cap_bytes {
            return Err(format!("weight placement leaves insufficient RAM headroom: RSS {rss} + reserved {} > cap {ram_cap_bytes} bytes; pinned packs, staging, fixed host state, and expert allocations must share the cap", ram_headroom_bytes(ram_cap_bytes)));
        }
        Ok(self.placement())
    }

    pub fn is_streaming(&self) -> bool {
        self.packs.iter().any(|p| p.location.tier() != Some(PackTier::Vram))
    }

    pub fn placement(&self) -> PlacementReport {
        let mut report = PlacementReport {
            packs: Vec::with_capacity(self.packs.len()),
            vram_bytes: 0,
            pinned_ram_bytes: 0,
            ssd_bytes: 0,
            working_bytes: self.working.as_ref().map_or(0, |b| b.len as u64),
            streaming: self.is_streaming(),
        };
        for pack in &self.packs {
            let bytes = pack.layout.bytes as u64;
            let tier = pack.location.tier().unwrap_or(PackTier::Ssd);
            match tier {
                PackTier::Vram => report.vram_bytes = report.vram_bytes.saturating_add(bytes),
                PackTier::PinnedRam => report.pinned_ram_bytes = report.pinned_ram_bytes.saturating_add(bytes),
                PackTier::Ssd => report.ssd_bytes = report.ssd_bytes.saturating_add(bytes),
            }
            report.packs.push(PackPlacement { name: pack.layout.name.clone(), bytes, tier });
        }
        report
    }

    pub fn stats(&self) -> WeightStreamStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = WeightStreamStats::default();
    }

    /// Set stable resident pointers immediately after finalization. Nonresident pointers stay
    /// zero until their pack is resolved; detached metadata remains available for rebinding.
    pub fn bind_resident(&self, weight: &mut WeightBuf<'a>) {
        assert!(self.sealed, "weight placement is not finalized; bind_resident is forbidden until finalize succeeds");
        let Some(detached) = weight.detached else {
            return;
        };
        let base = self.packs[detached.pack.0].location.vram_ptr();
        weight.ptr = base.map_or(0, |base| base + detached.offset as u64);
    }

    /// Resolve a pack immediately before use and return its stable resident or active base.
    /// Uploads share the compute stream with consumers of the single working buffer.
    pub fn resolve_pack(&mut self, key: PackKey) -> Result<CuDevicePtr, String> {
        ensure_sealed(self.sealed, "resolve_pack")?;
        let pack = self.packs.get(key.0).ok_or_else(|| format!("invalid weight pack key {}", key.0))?;
        if pack.layout.kind != PackKind::Device {
            return Err(format!("host pack '{}' has no device pointer; use read_host", pack.layout.name));
        }
        if let Some(ptr) = pack.location.vram_ptr() {
            self.stats.hits = self.stats.hits.saturating_add(1);
            return Ok(ptr);
        }
        let working = self.working.as_ref().ok_or_else(|| format!("pack '{}' is nonresident but no active VRAM buffer exists", pack.layout.name))?;
        if working.len < pack.layout.bytes {
            return Err(format!("indivisible pack '{}' needs {} bytes, active working buffer is {} bytes", pack.layout.name, pack.layout.bytes, working.len));
        }
        let dst = working.ptr;
        if begin_pack_load(&mut self.current, key) {
            self.stats.hits = self.stats.hits.saturating_add(1);
            return Ok(dst);
        }
        self.stats.misses = self.stats.misses.saturating_add(1);
        match self.packs[key.0].location.tier() {
            Some(PackTier::PinnedRam) => {
                let PackLocation::PinnedRam(src) = &self.packs[key.0].location else { unreachable!() };
                // Immutable, store-owned pinned memory lives until the drop guard drains
                // compute. Queue the overwrite between the old and new consumers.
                let bytes = src.as_slice();
                self.ctx.upload_async(dst, bytes.as_ptr(), bytes.len(), self.ctx.compute_stream)?;
                self.stats.ram_loads = self.stats.ram_loads.saturating_add(1);
            }
            Some(PackTier::Ssd) => {
                let before = self.readers.iter().map(|r| r.stats().bytes_read).sum::<u64>();
                let result = upload_layout(self.ctx, &self.packs[key.0].layout, &self.readers, &mut self.staging, &mut self.scratch, dst);
                // Physical I/O may have completed before a short read, dequantization, or upload
                // failed. Always collect the delta before propagating that error.
                let after = self.readers.iter().map(|r| r.stats().bytes_read).sum::<u64>();
                finish_ssd_io(&mut self.stats, before, after, result)?;
                self.stats.ssd_loads = self.stats.ssd_loads.saturating_add(1);
            }
            other => return Err(format!("pack '{}' has invalid unresolved location {:?}", self.packs[key.0].layout.name, other)),
        }
        self.stats.host_to_vram_bytes = self.stats.host_to_vram_bytes.saturating_add(self.packs[key.0].layout.bytes as u64);
        complete_pack_load(&mut self.current, key);
        Ok(dst)
    }

    /// Read a bounded range of canonical f32 elements from a host pack into reusable caller
    /// scratch. VRAM packs are downloaded synchronously, pinned packs are copied directly, and
    /// SSD packs are dequantized from bounded direct-I/O chunks. No whole tensor is allocated.
    pub fn read_host(&mut self, weight: &HostWeight, element_offset: usize, out: &mut [f32]) -> Result<(), String> {
        ensure_sealed(self.sealed, "read_host")?;
        if out.len() > HOST_READ_ELEMS {
            return Err(format!("host weight read of {} elements exceeds the bounded {} element scratch limit", out.len(), HOST_READ_ELEMS));
        }
        let end = element_offset.checked_add(out.len()).ok_or_else(|| "host weight read range overflow".to_string())?;
        if end > weight.elems {
            return Err(format!("host weight read range {}..{} exceeds tensor elements {}", element_offset, end, weight.elems));
        }
        let pack = self.packs.get(weight.pack.0).ok_or_else(|| format!("invalid weight pack key {}", weight.pack.0))?;
        if pack.layout.kind != PackKind::Host {
            return Err("read_host requires a host pack".into());
        }
        let tier = pack.location.tier().ok_or_else(|| format!("host pack '{}' was not finalized", pack.layout.name))?;
        // Host packs are read in many small operations. Count every operation, not just
        // transitions between packs, so chunked HC/PLE/DeltaNet reads are visible in telemetry.
        match tier {
            PackTier::Vram => self.stats.hits = self.stats.hits.saturating_add(1),
            PackTier::PinnedRam => {
                self.stats.misses = self.stats.misses.saturating_add(1);
                self.stats.ram_loads = self.stats.ram_loads.saturating_add(1);
            }
            PackTier::Ssd => {
                self.stats.misses = self.stats.misses.saturating_add(1);
                self.stats.ssd_loads = self.stats.ssd_loads.saturating_add(1);
            }
        }
        let byte_offset = weight.offset.checked_add(element_offset.checked_mul(4).ok_or_else(|| "host weight byte offset overflow".to_string())?).ok_or_else(|| "host weight byte offset overflow".to_string())?;
        let byte_len = out.len().checked_mul(4).ok_or_else(|| "host weight byte length overflow".to_string())?;
        let read_end = byte_offset.checked_add(byte_len).ok_or_else(|| "host weight read range overflow".to_string())?;
        let segment_end = weight.offset.checked_add(weight.len).ok_or_else(|| "host weight segment range overflow".to_string())?;
        if read_end > segment_end {
            return Err("host weight read exceeds its pack segment".into());
        }
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, byte_len) };
        match tier {
            PackTier::Vram => {
                let base = self.packs[weight.pack.0].location.vram_ptr().ok_or_else(|| "host VRAM pack has no pointer".to_string())?;
                self.ctx.download_sync(bytes, base + byte_offset as u64)?;
            }
            PackTier::PinnedRam => {
                let location = &self.packs[weight.pack.0].location;
                let PackLocation::PinnedRam(src) = location else { unreachable!() };
                bytes.copy_from_slice(&src.as_slice()[byte_offset..byte_offset + byte_len]);
            }
            PackTier::Ssd => {
                let before = self.readers.iter().map(|r| r.stats().bytes_read).sum::<u64>();
                let result = read_pack_range(&self.packs[weight.pack.0].layout, &self.readers, byte_offset, bytes, &mut self.scratch);
                let after = self.readers.iter().map(|r| r.stats().bytes_read).sum::<u64>();
                finish_ssd_io(&mut self.stats, before, after, result)?;
            }
        }
        Ok(())
    }
}

fn ram_remaining_after_rss(ram_cap_bytes: u64, rss: Result<u64, String>, headroom_bytes: u64) -> Result<u64, String> {
    let rss = rss.map_err(|e| format!("cannot enforce the RAM cap because RSS is unavailable: {e}"))?;
    Ok(ram_cap_bytes.saturating_sub(rss).saturating_sub(headroom_bytes))
}

pub fn ram_headroom_bytes(ram_cap_bytes: u64) -> u64 {
    (ram_cap_bytes / 8).clamp(8 * 1024 * 1024, 128 * 1024 * 1024)
}

pub fn try_available_vram(ctx: &CudaContext, vram_budget_bytes: u64) -> Result<u64, String> {
    let (free, total) = ctx.try_mem_info()?;
    let used = total.saturating_sub(free);
    Ok(vram_budget_bytes.saturating_sub(used).saturating_sub(VRAM_HEADROOM).min(free.saturating_sub(VRAM_HEADROOM)))
}

/// Compatibility for parent-owned runners that have not migrated to the fallible API yet.
/// Fail loudly on probe errors; never convert an unavailable probe into enforceable zeroes.
pub fn available_vram(ctx: &CudaContext, vram_budget_bytes: u64) -> u64 {
    try_available_vram(ctx, vram_budget_bytes)
        .unwrap_or_else(|e| panic!("VRAM budget probe unavailable; migrate this caller to try_available_vram: {e}"))
}

fn f32_pack_data(info: &TensorInfo) -> Result<PackData, String> {
    let qt = info.require_quant()?;
    let cols = *info.dims.first().ok_or_else(|| format!("tensor '{}' has no dimensions", info.name))?;
    if cols == 0 || cols % qt.block_elems() != 0 {
        return Err(format!("tensor '{}' has an invalid f32 row width {cols} for {}", info.name, qt.name()));
    }
    Ok(PackData::F32 { qt, cols })
}

fn align_usize(value: usize) -> Result<usize, String> {
    value.checked_add(PACK_ALIGN - 1).map(|v| v / PACK_ALIGN * PACK_ALIGN).ok_or_else(|| "weight pack alignment overflow".to_string())
}

fn upload_layout(ctx: &CudaContext, layout: &PackLayout, readers: &[Arc<DirectFileReader>], staging: &mut PinnedBuf<'_>, scratch: &mut FillScratch, dst: CuDevicePtr) -> Result<(), String> {
    // Split the existing pinned allocation into two lanes. While one lane is
    // transferring, read the next chunk into the other. Drain even on a read
    // error so a retry or drop can never race the outstanding upload.
    let lane = STAGING_BYTES / 2;
    let (left, right) = staging.as_mut_slice().split_at_mut(lane);
    let result = (|| {
        for (i, off) in (0..layout.bytes).step_by(lane).enumerate() {
            let take = (layout.bytes - off).min(lane);
            let buf = if i % 2 == 0 { &mut left[..take] } else { &mut right[..take] };
            read_pack_range(layout, readers, off, buf, scratch)?;
            if i > 0 {
                ctx.sync_compute()?;
            }
            ctx.upload_async(dst + off as u64, buf.as_ptr(), take, ctx.compute_stream)?;
        }
        Ok::<_, String>(())
    })();
    ctx.sync_compute()?;
    result?;
    Ok(())
}

fn fill_pinned_layout(layout: &PackLayout, readers: &[Arc<DirectFileReader>], scratch: &mut FillScratch, dst: &mut [u8]) -> Result<(), String> {
    if dst.len() != layout.bytes {
        return Err(format!("pinned pack '{}' destination {} != {}", layout.name, dst.len(), layout.bytes));
    }
    for off in (0..layout.bytes).step_by(STAGING_BYTES) {
        let take = (layout.bytes - off).min(STAGING_BYTES);
        read_pack_range(layout, readers, off, &mut dst[off..off + take], scratch)?;
    }
    Ok(())
}

/// Read an arbitrary bounded range of canonical pack bytes. Raw tensors retain their exact GGUF
/// bytes; f32 tensors are dequantized a row at a time and emitted as little-endian f32.
fn read_pack_range(layout: &PackLayout, readers: &[Arc<DirectFileReader>], offset: usize, out: &mut [u8], scratch: &mut FillScratch) -> Result<(), String> {
    let end = offset.checked_add(out.len()).ok_or_else(|| "pack read range overflow".to_string())?;
    if end > layout.bytes {
        return Err(format!("pack '{}' read range is out of bounds", layout.name));
    }
    let mut filled = 0;
    for segment in &layout.segments {
        let seg_end = segment.offset + segment.len;
        let start = offset.max(segment.offset);
        let stop = end.min(seg_end);
        if start >= stop {
            continue;
        }
        out[filled..start - offset].fill(0);
        filled = stop - offset;
        let reader = &readers[segment.info.shard_idx];
        match segment.data {
            PackData::Raw => {
                let source = segment.info.file_offset + (start - segment.offset) as u64;
                let dst = &mut out[start - offset..stop - offset];
                reader.read_exact_at(source, dst)?;
            }
            PackData::F32 { qt: QuantType::F32, .. } => {
                reader.read_exact_at(segment.info.file_offset + (start - segment.offset) as u64, &mut out[start - offset..stop - offset])?;
            }
            PackData::F32 { qt, cols } => {
                read_f32_segment_range(segment, qt, cols, start, stop, offset, out, scratch, reader)?;
            }
        }
    }
    out[filled..].fill(0);
    Ok(())
}

/// Dequantize only the quant blocks intersecting a canonical byte range. GGUF rows are
/// contiguous and their widths are block-aligned, so linear block addresses remain valid across
/// row boundaries. Both scratch buffers have fixed maximum sizes.
fn read_f32_segment_range(segment: &Segment, qt: QuantType, cols: usize, start: usize, stop: usize, output_offset: usize, out: &mut [u8], scratch: &mut FillScratch, reader: &Arc<DirectFileReader>) -> Result<(), String> {
    let f32_row_bytes = cols.checked_mul(4).ok_or_else(|| "f32 row size overflow".to_string())?;
    if cols == 0 || f32_row_bytes == 0 || segment.len % f32_row_bytes != 0 {
        return Err(format!("tensor '{}' has a partial f32 row", segment.info.name));
    }
    if segment.len % 4 != 0 {
        return Err(format!("tensor '{}' has a partial canonical f32 element", segment.info.name));
    }
    let tensor_elems = segment.len / 4;
    let block_elems = qt.block_elems();
    let block_bytes = qt.block_bytes();
    if block_elems == 0 || block_bytes == 0 || tensor_elems % block_elems != 0 {
        return Err(format!("tensor '{}' has an invalid quant block layout", segment.info.name));
    }
    let max_blocks = (DECOMP_RAW_BYTES / block_bytes).min(DECOMP_F32_ELEMS / block_elems).max(1);
    let max_elems = max_blocks.checked_mul(block_elems).ok_or_else(|| "dequantization chunk size overflow".to_string())?;
    let first_elem = (start - segment.offset) / 4;
    let last_elem = (stop - 1 - segment.offset) / 4;
    let requested_end = last_elem.checked_add(1).ok_or_else(|| "canonical request range overflow".to_string())?;
    let requested_block_end = requested_end.checked_add(block_elems - 1).map(|v| v / block_elems * block_elems).ok_or_else(|| "canonical request block range overflow".to_string())?.min(tensor_elems);
    let mut block_start = first_elem / block_elems * block_elems;
    let FillScratch { raw_row, f32_row } = scratch;
    while block_start <= last_elem {
        // Read only blocks intersecting the request, not a full maximum-size chunk. A
        // quant block is the smallest independently dequantizable unit.
        let take_elems = max_elems.min(tensor_elems - block_start).min(requested_block_end - block_start);
        let raw_bytes = (take_elems / block_elems).checked_mul(block_bytes).ok_or_else(|| "dequantization read size overflow".to_string())?;
        if raw_bytes > raw_row.len() || take_elems > f32_row.len() {
            return Err(format!("canonical scratch is too small for tensor '{}': need {raw_bytes} raw bytes and {take_elems} f32 elements", segment.info.name));
        }
        let raw = &mut raw_row[..raw_bytes];
        let values = &mut f32_row[..take_elems];
        let block_index = block_start / block_elems;
        let source_offset = block_index.checked_mul(block_bytes).ok_or_else(|| "canonical source offset overflow".to_string())?;
        let source = segment.info.file_offset.checked_add(source_offset as u64).ok_or_else(|| "canonical source offset overflow".to_string())?;
        reader.read_exact_at(source, raw)?;
        dequantize_row(qt, raw, values);

        let chunk_start = segment.offset + block_start * 4;
        let chunk_end = chunk_start + take_elems * 4;
        let copy_start = start.max(chunk_start);
        let copy_stop = stop.min(chunk_end);
        let mut pos = copy_start;
        while pos < copy_stop {
            let relative = pos - chunk_start;
            let value = values[relative / 4].to_le_bytes();
            let byte = relative % 4;
            let take = (4 - byte).min(copy_stop - pos);
            out[pos - output_offset..pos - output_offset + take].copy_from_slice(&value[byte..byte + take]);
            pos += take;
        }
        block_start += take_elems;
    }
    Ok(())
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct PurePlacement {
    tiers: Vec<PackTier>,
    working_bytes: usize,
}

#[cfg(test)]
fn plan_tiers(sizes: &[usize], mut vram_available: usize, mut ram_available: usize) -> Result<PurePlacement, String> {
    let total = sizes.iter().try_fold(0usize, |sum, &v| sum.checked_add(v)).ok_or_else(|| "pack total overflow".to_string())?;
    if total <= vram_available {
        return Ok(PurePlacement { tiers: vec![PackTier::Vram; sizes.len()], working_bytes: 0 });
    }
    let working = sizes.iter().copied().max().unwrap_or(0);
    if working > vram_available {
        return Err(format!("indivisible pack of {working} bytes exceeds {vram_available}-byte minimum working set"));
    }
    vram_available -= working;
    let mut tiers = Vec::with_capacity(sizes.len());
    for &size in sizes {
        if size <= vram_available {
            tiers.push(PackTier::Vram);
            vram_available -= size;
        } else {
            tiers.push(PackTier::Ssd);
        }
    }
    for (tier, &size) in tiers.iter_mut().zip(sizes) {
        if *tier == PackTier::Ssd && size <= ram_available {
            *tier = PackTier::PinnedRam;
            ram_available -= size;
        }
    }
    Ok(PurePlacement { tiers, working_bytes: working })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outlier_must_leave_space_for_the_largest_spill() {
        let choose = |sizes: &[usize], budget| resident_outlier(sizes.iter().copied().enumerate(), budget);
        assert_eq!(choose(&[190, 881, 200, 200], 1081), Some(1));
        assert_eq!(choose(&[190, 881, 200, 200], 1080), None);
        assert_eq!(choose(&[200, 200, 190], 401), None);
        assert_eq!(choose(&[], 0), None);
    }

    #[test]
    fn expert_pool_leaves_room_for_per_token_weights() {
        assert_eq!(expert_allowance(900, 400, 10, 8), 500);
        assert_eq!(expert_allowance(300, 400, 10, 8), 80);
        assert_eq!(expert_allowance(45, 400, 10, 8), 45);
        assert_eq!(expert_allowance(5, 400, 10, 8), 5);
    }

    fn tensor(name: &str, dims: &[usize], byte_len: u64) -> TensorInfo {
        TensorInfo { name: name.into(), dims: dims.to_vec(), raw_type: 0, quant: Some(QuantType::F32), shard_idx: 0, file_offset: 4096, byte_len }
    }

    #[test]
    fn pack_layout_aligns_and_preserves_raw_vs_f32_sizes() {
        let mut pack = PackLayout::new("layer".into(), PackKind::Device);
        let raw = tensor("raw", &[3, 2], 6);
        let raw_detached = pack.add(&raw, PackData::Raw).unwrap();
        assert_eq!(raw_detached.offset, 0);
        assert_eq!(raw_detached.len, 6);
        assert_eq!(pack.bytes, 256);

        let f32 = tensor("f32", &[3, 2], 24);
        let f32_detached = pack.add(&f32, PackData::F32 { qt: QuantType::F32, cols: 3 }).unwrap();
        assert_eq!(f32_detached.offset, 256);
        assert_eq!(f32_detached.len, 24);
        assert_eq!(pack.bytes, 512);
    }

    #[test]
    fn placement_exact_fit_and_one_byte_over() {
        let exact = plan_tiers(&[256, 512], 768, 0).unwrap();
        assert_eq!(exact.tiers, vec![PackTier::Vram, PackTier::Vram]);
        assert_eq!(exact.working_bytes, 0);

        let over = plan_tiers(&[256, 512], 767, 256).unwrap();
        assert_eq!(over.working_bytes, 512);
        assert_eq!(over.tiers, vec![PackTier::PinnedRam, PackTier::Ssd]);

        let pinned = plan_tiers(&[256, 512], 767, 768).unwrap();
        assert_eq!(pinned.tiers, vec![PackTier::PinnedRam, PackTier::PinnedRam]);
    }

    #[test]
    fn indivisible_pack_is_an_explicit_error() {
        let err = plan_tiers(&[1024], 1023, 4096).unwrap_err();
        assert!(err.contains("indivisible pack"));
    }

    #[test]
    fn canonical_pack_bytes_are_raw_or_dequantized_f32() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("lmx-pack-test-{}-{id}.gguf", std::process::id()));
        // Two rows of two F16 values: 1.0, -2.0, 0.5, 3.0.
        let raw: [u8; 8] = [0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38, 0x00, 0x42];
        let mut file = vec![0u8; 512];
        file[..8].copy_from_slice(&raw);
        std::fs::write(&path, &file).unwrap();
        let reader = Arc::new(DirectFileReader::open(&path, false).unwrap());
        let info = TensorInfo { name: "f16".into(), dims: vec![2, 2], raw_type: QuantType::F16 as u32, quant: Some(QuantType::F16), shard_idx: 0, file_offset: 0, byte_len: 8 };
        let mut layout = PackLayout::new("canonical".into(), PackKind::Device);
        layout.add(&info, PackData::Raw).unwrap();
        layout.add(&info, PackData::F32 { qt: QuantType::F16, cols: 2 }).unwrap();
        let readers = vec![reader];
        let mut scratch = FillScratch::default();
        let mut bytes = vec![0u8; layout.bytes];
        read_pack_range(&layout, &readers, 0, &mut bytes, &mut scratch).unwrap();
        assert_eq!(&bytes[..8], &raw);
        let expected: Vec<u8> = [1.0f32, -2.0, 0.5, 3.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(&bytes[256..256 + 16], &expected);
        assert!(bytes[8..256].iter().all(|b| *b == 0));

        // A bounded crossing read is identical to the corresponding full-pack range.
        let mut crossing = vec![0u8; 40];
        read_pack_range(&layout, &readers, 250, &mut crossing, &mut scratch).unwrap();
        assert_eq!(&crossing, &bytes[250..290]);
        drop(readers);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rss_probe_failure_never_becomes_zero_budget_usage() {
        let err = ram_remaining_after_rss(1024, Err("probe failed".into()), 128).unwrap_err();
        assert!(err.contains("RSS is unavailable"));
        assert_eq!(ram_remaining_after_rss(1024, Ok(256), 128).unwrap(), 640);
        assert_eq!(ram_remaining_after_rss(1024, Ok(2048), 128).unwrap(), 0);
    }

    #[test]
    fn failed_finalize_blocks_use_and_retry_preserves_active_pack_demand() {
        let mut sealed = false;
        let mut current = Some(PackKey(0));
        mark_finalize_result(&mut sealed, &mut current, false);
        assert!(!sealed);
        assert_eq!(current, None);
        assert!(ensure_sealed(sealed, "resolve_pack").unwrap_err().contains("not finalized"));
        assert!(ensure_sealed(sealed, "read_host").unwrap_err().contains("not finalized"));

        // A failed attempt may retain stable and nonresident placements. Retry allocates only the
        // unplaced 512-byte pack, but the working set must still fit the retained 1024-byte SSD pack.
        let demand = device_demand([
            (PackKind::Device, 256, Some(PackTier::Vram)),
            (PackKind::Device, 512, None),
            (PackKind::Device, 1024, Some(PackTier::Ssd)),
            (PackKind::Device, 128, Some(PackTier::PinnedRam)),
            (PackKind::Host, 4096, None),
        ]);
        assert_eq!(demand.unplaced_bytes, 512);
        assert_eq!(demand.max_active_pack, 1024);
        assert!(demand.retained_nonresident);

        mark_finalize_result(&mut sealed, &mut current, true);
        assert!(sealed);
        assert!(ensure_sealed(sealed, "resolve_pack").is_ok());
        assert!(ensure_sealed(sealed, "read_host").is_ok());
    }

    #[test]
    fn ssd_byte_delta_survives_an_operation_error() {
        let mut stats = WeightStreamStats::default();
        let result: Result<(), String> = finish_ssd_io(&mut stats, 100, 160, Err("short read after physical I/O".into()));
        assert!(result.is_err());
        assert_eq!(stats.ssd_read_bytes, 60);
        finish_ssd_io(&mut stats, 160, 160, Ok(())).unwrap();
        assert_eq!(stats.ssd_read_bytes, 60);
    }

    #[test]
    fn failed_b_load_forces_a_retry_to_reload_byte_for_byte() {
        fn resolve(current: &mut Option<PackKey>, working: &mut [u8; 8], key: PackKey, bytes: &[u8; 8], fail_after_partial: bool) -> Result<bool, String> {
            if begin_pack_load(current, key) {
                return Ok(true);
            }
            if fail_after_partial {
                working[..3].copy_from_slice(&bytes[..3]);
                return Err("simulated partial upload failure".to_string());
            }
            working.copy_from_slice(bytes);
            complete_pack_load(current, key);
            Ok(false)
        }

        let a = PackKey(0);
        let b = PackKey(1);
        let a_bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let b_bytes = [9u8, 10, 11, 12, 13, 14, 15, 16];
        let mut current = None;
        let mut working = [0u8; 8];
        assert!(!resolve(&mut current, &mut working, a, &a_bytes, false).unwrap());
        assert!(resolve(&mut current, &mut working, a, &a_bytes, false).unwrap());
        assert!(resolve(&mut current, &mut working, b, &b_bytes, true).is_err());
        assert_eq!(current, None);
        assert_ne!(working, a_bytes);
        // A must not hit the stale marker: the complete A image is restored before the next hit.
        assert!(!resolve(&mut current, &mut working, a, &a_bytes, false).unwrap());
        assert_eq!(working, a_bytes);
        assert!(resolve(&mut current, &mut working, a, &a_bytes, false).unwrap());
        assert_eq!(working, a_bytes);
    }

    #[test]
    fn quantized_f32_pack_reads_preserve_row_boundaries() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("lmx-q8-rows-{}-{id}.bin", std::process::id()));
        let cols = 32usize;
        let rows = 2usize;
        let block_bytes = QuantType::Q8_0.block_bytes();
        let mut raw = vec![0u8; block_bytes * rows];
        for row in 0..rows {
            let block = &mut raw[row * block_bytes..(row + 1) * block_bytes];
            block[..2].copy_from_slice(&[0x00, 0x3c]); // F16 1.0 scale
            for i in 0..cols {
                block[2 + i] = (row * cols + i) as i8 as u8;
            }
        }
        std::fs::write(&path, &raw).unwrap();
        let reader = Arc::new(DirectFileReader::open(&path, false).unwrap());
        let info = TensorInfo { name: "q8-rows".into(), dims: vec![cols, rows], raw_type: QuantType::Q8_0 as u32, quant: Some(QuantType::Q8_0), shard_idx: 0, file_offset: 0, byte_len: raw.len() as u64 };
        let mut layout = PackLayout::new("q8-rows".into(), PackKind::Host);
        layout.add(&info, PackData::F32 { qt: QuantType::Q8_0, cols }).unwrap();
        let readers = vec![reader];
        let mut scratch = FillScratch::default();
        let mut bytes = vec![0u8; layout.bytes];
        read_pack_range(&layout, &readers, 0, &mut bytes, &mut scratch).unwrap();
        for row in 0..rows {
            let mut expected = vec![0.0f32; cols];
            dequantize_row(QuantType::Q8_0, &raw[row * block_bytes..(row + 1) * block_bytes], &mut expected);
            let expected_bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(&bytes[row * cols * 4..(row + 1) * cols * 4], &expected_bytes);
        }
        readers[0].reset_stats();
        let mut tiny = [0u8; 4];
        read_pack_range(&layout, &readers, cols * 4, &mut tiny, &mut scratch).unwrap();
        assert_eq!(readers[0].stats().bytes_read, block_bytes as u64);
        drop(readers);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn tiny_canonical_ranges_do_not_read_the_whole_large_tensor() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let check = |qt: QuantType, cols: usize, element_offset: usize, expected_bytes: u64| {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("lmx-range-test-{}-{id}.bin", std::process::id()));
            let raw_bytes = qt.row_bytes(cols);
            std::fs::write(&path, vec![0u8; raw_bytes]).unwrap();
            let reader = Arc::new(DirectFileReader::open(&path, false).unwrap());
            reader.reset_stats();
            let info = TensorInfo { name: format!("{}", qt.name()), dims: vec![cols], raw_type: qt as u32, quant: Some(qt), shard_idx: 0, file_offset: 0, byte_len: raw_bytes as u64 };
            let mut layout = PackLayout::new("range".into(), PackKind::Host);
            layout.add(&info, PackData::F32 { qt, cols }).unwrap();
            let readers = vec![reader];
            let mut scratch = FillScratch::default();
            let mut out = [0u8; 4];
            read_pack_range(&layout, &readers, element_offset * 4, &mut out, &mut scratch).unwrap();
            let stats = readers[0].stats();
            assert_eq!(stats.bytes_read, expected_bytes, "{}", qt.name());
            assert_eq!(stats.read_ops, 1, "{}", qt.name());
            drop(readers);
            let _ = std::fs::remove_file(path);
        };
        check(QuantType::F32, 1024 * 1024, 512 * 1024, 4);
        check(QuantType::Q8_0, 256 * 4096, 512, 34);
    }
}
