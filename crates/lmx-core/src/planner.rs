//! Low-RAM 3-tier memory budget planner (VRAM / Bounded Host RAM / Direct-NVMe SSD)
//! and zero-dependency process RSS / system RAM probes.

#[derive(Debug, Clone, Copy)]
pub struct TierConfig {
    pub vram_budget_bytes: u64,
    pub ram_cap_bytes: u64,
    pub kv_reserve_bytes: u64,
    pub workspace_reserve_bytes: u64,
}

/// Idealized byte-tier estimate for inspection only. Runtime placement additionally enforces
/// actual RSS/VRAM, headroom, fixed allocations, and indivisible-pack working-set constraints.
#[derive(Debug, Clone)]
pub struct MemoryTierPlan {
    pub trunk_bytes: u64,
    pub trunk_vram_bytes: u64,
    pub trunk_ram_bytes: u64,
    pub trunk_ssd_bytes: u64,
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
    pub fn compute(trunk_bytes: u64, expert_total_bytes: u64, expert_slot_bytes: u64, total_experts: usize, cfg: TierConfig) -> Self {
        let fixed_non_trunk = cfg.kv_reserve_bytes.saturating_add(cfg.workspace_reserve_bytes);
        let trunk_vram_bytes = trunk_bytes.min(cfg.vram_budget_bytes.saturating_sub(fixed_non_trunk));
        let trunk_after_vram = trunk_bytes.saturating_sub(trunk_vram_bytes);

        // Keep at least 128 MiB of the RAM cap free for staging ring, tokenizer, metadata & OS jitter.
        let staging_headroom = (cfg.ram_cap_bytes / 8).clamp(8 * 1024 * 1024, 128 * 1024 * 1024);
        let avail_ram = cfg.ram_cap_bytes.saturating_sub(staging_headroom);
        let trunk_ram_bytes = trunk_after_vram.min(avail_ram);
        let trunk_ssd_bytes = trunk_after_vram.saturating_sub(trunk_ram_bytes);
        let avail_ram_for_experts = avail_ram.saturating_sub(trunk_ram_bytes);
        let avail_vram_for_experts = cfg.vram_budget_bytes.saturating_sub(trunk_vram_bytes.saturating_add(fixed_non_trunk));

        let vram_expert_slots = if expert_slot_bytes > 0 { ((avail_vram_for_experts / expert_slot_bytes) as usize).min(total_experts) } else { 0 };
        let vram_expert_bytes = (vram_expert_slots as u64).saturating_mul(expert_slot_bytes);
        let remaining_after_vram = total_experts.saturating_sub(vram_expert_slots);

        let ram_expert_slots = if expert_slot_bytes > 0 { ((avail_ram_for_experts / expert_slot_bytes) as usize).min(remaining_after_vram) } else { 0 };
        let ram_expert_bytes = (ram_expert_slots as u64).saturating_mul(expert_slot_bytes);
        let nvme_only_experts = remaining_after_vram.saturating_sub(ram_expert_slots);
        let nvme_only_bytes = expert_total_bytes.saturating_sub(vram_expert_bytes).saturating_sub(ram_expert_bytes);

        Self {
            trunk_bytes,
            trunk_vram_bytes,
            trunk_ram_bytes,
            trunk_ssd_bytes,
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
        self.trunk_ram_bytes == 0 && self.trunk_ssd_bytes == 0 && self.trunk_vram_bytes.saturating_add(self.kv_reserve_bytes).saturating_add(self.workspace_reserve_bytes) <= self.vram_budget_bytes && self.vram_expert_slots >= self.total_experts
    }

    pub fn streaming_active(&self) -> bool {
        !self.full_vram()
    }
}

#[cfg(windows)]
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

#[cfg(windows)]
fn windows_memory_counters() -> Result<ProcessMemoryCounters, String> {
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
            Ok(c)
        } else {
            Err(format!("K32GetProcessMemoryInfo failed: {}", std::io::Error::last_os_error()))
        }
    }
}

#[cfg(windows)]
pub fn try_current_rss_bytes() -> Result<u64, String> {
    Ok(windows_memory_counters()?.working_set_size as u64)
}

#[cfg(windows)]
pub fn try_peak_rss_bytes() -> Result<u64, String> {
    Ok(windows_memory_counters()?.peak_working_set_size as u64)
}

/// Compatibility for display callers that have not migrated. Enforcement must use the fallible
/// API; this wrapper fails loudly rather than turning an unavailable probe into zero usage.
#[cfg(windows)]
pub fn current_rss_bytes() -> u64 {
    try_current_rss_bytes().unwrap_or_else(|e| panic!("RSS probe unavailable; migrate this caller to try_current_rss_bytes: {e}"))
}

#[cfg(windows)]
pub fn peak_rss_bytes() -> u64 {
    try_peak_rss_bytes().unwrap_or_else(|e| panic!("peak RSS probe unavailable; migrate this caller to try_peak_rss_bytes: {e}"))
}

#[allow(dead_code)] // Used by Unix probing and cross-platform parser tests.
fn parse_proc_kb_value(s: &str, key: &str) -> Result<u64, String> {
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let mut fields = rest.split_whitespace();
            let value = fields.next().ok_or_else(|| format!("missing value for {key}"))?.parse::<u64>().map_err(|e| format!("invalid value for {key}: {e}"))?;
            let unit = fields.next().unwrap_or("");
            if !unit.eq_ignore_ascii_case("kb") {
                return Err(format!("unsupported unit '{unit}' for {key}"));
            }
            return value.checked_mul(1024).ok_or_else(|| format!("value overflow for {key}"));
        }
    }
    Err(format!("missing {key} in process status"))
}

#[cfg(not(windows))]
pub fn try_current_rss_bytes() -> Result<u64, String> {
    let s = std::fs::read_to_string("/proc/self/status").map_err(|e| format!("read /proc/self/status failed: {e}"))?;
    parse_proc_kb_value(&s, "VmRSS:")
}

#[cfg(not(windows))]
pub fn try_peak_rss_bytes() -> Result<u64, String> {
    let s = std::fs::read_to_string("/proc/self/status").map_err(|e| format!("read /proc/self/status failed: {e}"))?;
    parse_proc_kb_value(&s, "VmHWM:")
}

/// Compatibility for display callers that have not migrated. Enforcement must use the fallible
/// API; this wrapper fails loudly rather than turning an unavailable probe into zero usage.
#[cfg(not(windows))]
pub fn current_rss_bytes() -> u64 {
    try_current_rss_bytes().unwrap_or_else(|e| panic!("RSS probe unavailable; migrate this caller to try_current_rss_bytes: {e}"))
}

#[cfg(not(windows))]
pub fn peak_rss_bytes() -> u64 {
    try_peak_rss_bytes().unwrap_or_else(|e| panic!("peak RSS probe unavailable; migrate this caller to try_peak_rss_bytes: {e}"))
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

#[cfg(test)]
mod tests {
    use super::*;

    fn config(vram: u64, ram: u64) -> TierConfig {
        TierConfig { vram_budget_bytes: vram, ram_cap_bytes: ram, kv_reserve_bytes: 0, workspace_reserve_bytes: 0 }
    }

    #[test]
    fn proc_rss_parser_uses_reported_kb_and_rejects_missing_or_bad_units() {
        let status = "Name:\ttest\nVmRSS:\t  123 kB\nVmHWM:\t  456 kB\n";
        assert_eq!(parse_proc_kb_value(status, "VmRSS:").unwrap(), 123 * 1024);
        assert_eq!(parse_proc_kb_value(status, "VmHWM:").unwrap(), 456 * 1024);
        assert!(parse_proc_kb_value("VmRSS: 12 pages\n", "VmRSS:").is_err());
        assert!(parse_proc_kb_value("Name:\ttest\n", "VmRSS:").is_err());
        assert!(parse_proc_kb_value("VmRSS: nope kB\n", "VmRSS:").is_err());
    }

    #[test]
    fn dense_trunk_exact_fit_and_one_byte_over_are_not_full_vram() {
        let exact = MemoryTierPlan::compute(768, 0, 0, 0, config(768, 0));
        assert!(exact.full_vram());
        assert_eq!(exact.trunk_vram_bytes, 768);

        let pinned = MemoryTierPlan::compute(769, 0, 0, 0, config(768, 16 * 1024 * 1024));
        assert!(!pinned.full_vram());
        assert_eq!(pinned.trunk_vram_bytes, 768);
        assert_eq!(pinned.trunk_ram_bytes, 1);
        assert_eq!(pinned.trunk_ssd_bytes, 0);

        let ssd = MemoryTierPlan::compute(769, 0, 0, 0, config(768, 0));
        assert!(!ssd.full_vram());
        assert_eq!(ssd.trunk_ram_bytes, 0);
        assert_eq!(ssd.trunk_ssd_bytes, 1);
    }
}
