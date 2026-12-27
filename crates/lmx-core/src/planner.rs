//! Low-RAM 3-tier memory budget planner (VRAM / Bounded Host RAM / Direct-NVMe SSD)
//! and zero-dependency process RSS / system RAM probes.

#[derive(Debug, Clone, Copy)]
pub struct TierConfig {
    pub vram_budget_bytes: u64,
    pub ram_cap_bytes: u64,
    pub kv_reserve_bytes: u64,
    pub workspace_reserve_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct MemoryTierPlan {
    pub trunk_bytes: u64,
    pub expert_total_bytes: u64,
    pub expert_slot_bytes: u64,
    pub total_experts: usize,
    pub vram_budget_bytes: u64,
    pub vram_expert_slots: usize,
    pub vram_expert_bytes: u64,
    pub ram_cap_bytes: u64,
    pub ram_expert_slots: usize,
    pub ram_expert_bytes: u64,
    pub nvme_only_experts: usize,
    pub nvme_only_bytes: u64,
    pub kv_reserve_bytes: u64,
    pub workspace_reserve_bytes: u64,
}

impl MemoryTierPlan {
    pub fn compute(
        trunk_bytes: u64,
        expert_total_bytes: u64,
        expert_slot_bytes: u64,
        total_experts: usize,
        cfg: TierConfig,
    ) -> Self {
        let fixed_vram = trunk_bytes
            .saturating_add(cfg.kv_reserve_bytes)
            .saturating_add(cfg.workspace_reserve_bytes);
        let avail_vram_for_experts = cfg.vram_budget_bytes.saturating_sub(fixed_vram);

        let vram_expert_slots = if expert_slot_bytes > 0 {
            ((avail_vram_for_experts / expert_slot_bytes) as usize).min(total_experts)
        } else {
            0
        };
        let vram_expert_bytes = (vram_expert_slots as u64).saturating_mul(expert_slot_bytes);
        let remaining_after_vram = total_experts.saturating_sub(vram_expert_slots);

        // Keep at least 128 MiB of the RAM cap free for staging ring, tokenizer, metadata & OS jitter.
        let staging_headroom = (cfg.ram_cap_bytes / 8).clamp(8 * 1024 * 1024, 128 * 1024 * 1024);
        let avail_ram_for_experts = cfg.ram_cap_bytes.saturating_sub(staging_headroom);
        let ram_expert_slots = if expert_slot_bytes > 0 {
            ((avail_ram_for_experts / expert_slot_bytes) as usize).min(remaining_after_vram)
        } else {
            0
        };
        let ram_expert_bytes = (ram_expert_slots as u64).saturating_mul(expert_slot_bytes);
        let nvme_only_experts = remaining_after_vram.saturating_sub(ram_expert_slots);
        let nvme_only_bytes = expert_total_bytes
            .saturating_sub(vram_expert_bytes)
            .saturating_sub(ram_expert_bytes);

        Self {
            trunk_bytes,
            expert_total_bytes,
            expert_slot_bytes,
            total_experts,
            vram_budget_bytes: cfg.vram_budget_bytes,
            vram_expert_slots,
            vram_expert_bytes,
            ram_cap_bytes: cfg.ram_cap_bytes,
            ram_expert_slots,
            ram_expert_bytes,
            nvme_only_experts,
            nvme_only_bytes,
            kv_reserve_bytes: cfg.kv_reserve_bytes,
            workspace_reserve_bytes: cfg.workspace_reserve_bytes,
        }
    }

    pub fn full_vram(&self) -> bool {
        self.vram_expert_slots >= self.total_experts
    }

    pub fn streaming_active(&self) -> bool {
        self.vram_expert_slots < self.total_experts
    }
}

#[cfg(windows)]
pub fn current_rss_bytes() -> u64 {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    unsafe {
        let mut c = core::mem::zeroed::<ProcessMemoryCounters>();
        c.cb = core::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) != 0 {
            c.working_set_size as u64
        } else {
            0
        }
    }
}

#[cfg(windows)]
pub fn peak_rss_bytes() -> u64 {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    unsafe {
        let mut c = core::mem::zeroed::<ProcessMemoryCounters>();
        c.cb = core::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) != 0 {
            c.peak_working_set_size as u64
        } else {
            0
        }
    }
}

#[cfg(not(windows))]
pub fn current_rss_bytes() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/statm") else {
        return 0;
    };
    let pages = s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    pages.saturating_mul(4096)
}

#[cfg(not(windows))]
pub fn peak_rss_bytes() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return current_rss_bytes();
    };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                return kb.saturating_mul(1024);
            }
        }
    }
    current_rss_bytes()
}

#[cfg(windows)]
pub fn system_ram_bytes() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
    }
    unsafe {
        let mut st = core::mem::zeroed::<MemoryStatusEx>();
        st.dw_length = core::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut st) != 0 {
            (st.ull_total_phys, st.ull_avail_phys)
        } else {
            (0, 0)
        }
    }
}

#[cfg(not(windows))]
pub fn system_ram_bytes() -> (u64, u64) {
    let Ok(s) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total = 0u64;
    let mut avail = 0u64;
    for line in s.lines() {
        if let Some(r) = line.strip_prefix("MemTotal:") {
            total = r.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) * 1024;
        } else if let Some(r) = line.strip_prefix("MemAvailable:") {
            avail = r.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) * 1024;
        }
    }
    (total, avail)
}

pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}
