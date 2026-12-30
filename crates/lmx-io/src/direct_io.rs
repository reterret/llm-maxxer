//! Unbuffered Direct-NVMe file reader (`FILE_FLAG_NO_BUFFERING` on Windows, `O_DIRECT` on Linux)
//! so streaming 20–95B MoE experts off SSD never pollutes the OS page cache or eats system RAM.

use std::alloc::{alloc, dealloc, Layout};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const ALIGN: usize = 4096;
/// Largest 4-KiB-aligned request representable by ReadFile's u32 length parameter.
#[cfg(windows)]
const MAX_DIRECT_REQUEST: usize = 0xffff_f000;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PhysicalIo {
    bytes: u64,
    ops: u64,
}

fn tracked_result(result: Result<usize, String>, physical: &mut PhysicalIo) -> Result<usize, String> {
    physical.ops = physical.ops.saturating_add(1);
    match result {
        Ok(n) => {
            physical.bytes = physical.bytes.saturating_add(n as u64);
            Ok(n)
        }
        Err(e) => Err(e),
    }
}

/// Retry a Direct-I/O read without ever issuing an unaligned follow-up request. Short reads are
/// rounded down to a sector boundary and the overlap is read again; this is required because
/// Windows/Linux direct I/O can return fewer bytes than requested even before EOF. `physical`
/// records every actual driver call and its reported byte count, including overlap rereads.
fn read_aligned_retry_with<F>(offset: u64, dst: &mut [u8], needed: usize, mut pread: F, physical: &mut PhysicalIo) -> Result<usize, String>
where
    F: FnMut(u64, &mut [u8]) -> Result<usize, String>,
{
    if needed > dst.len() {
        return Err("aligned read needed length exceeds destination".into());
    }
    let mut done = 0usize;
    let mut stalled = 0usize;
    while done < needed {
        let before = done;
        let n = tracked_result(pread(offset + done as u64, &mut dst[done..]), physical)?;
        if n == 0 {
            return Ok(done);
        }
        if n > dst.len() - done {
            return Err(format!("Direct-IO driver returned invalid read length {n}"));
        }
        let reached = done + n;
        if reached >= needed {
            return Ok(reached);
        }
        // The next offset, buffer pointer, and length must all remain sector aligned.
        done = reached / ALIGN * ALIGN;
        if done == before {
            stalled += 1;
            if stalled >= 128 {
                return Err(format!("Direct-IO short read made no aligned progress at offset {}", offset + before as u64));
            }
        } else {
            stalled = 0;
        }
    }
    Ok(done)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct IoStats {
    /// Physical bytes reported by driver calls, including aligned overlap and fallback rereads.
    pub bytes_read: u64,
    /// Physical driver operations, not logical read_exact_at calls.
    pub read_ops: u64,
    pub read_ns: u64,
    pub unbuffered: bool,
}

impl IoStats {
    pub fn throughput_gbs(&self) -> f64 {
        if self.read_ns == 0 {
            0.0
        } else {
            (self.bytes_read as f64) / (self.read_ns as f64)
        }
    }
}

struct AlignedBuf {
    ptr: *mut u8,
    layout: Layout,
}

unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    fn new(cap: usize) -> Self {
        let sz = cap.max(ALIGN).div_ceil(ALIGN) * ALIGN;
        let layout = Layout::from_size_align(sz, ALIGN).expect("aligned layout");
        let ptr = unsafe { alloc(layout) };
        assert!(!ptr.is_null(), "failed to allocate {sz}-byte Direct-IO buffer");
        // Deterministically fault in the bounded bounce allocation before RSS budget checks.
        unsafe { std::ptr::write_bytes(ptr, 0, sz) };
        Self { ptr, layout }
    }

    fn capacity(&self) -> usize {
        self.layout.size()
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len.min(self.layout.size())) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

#[cfg(windows)]
mod plat {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const INVALID_HANDLE_VALUE: isize = -1;

    #[repr(C)]
    #[derive(Default)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset_low: u32,
        offset_high: u32,
        h_event: *mut c_void,
    }

    extern "system" {
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            sec: *mut c_void,
            disp: u32,
            flags: u32,
            tmpl: *mut c_void,
        ) -> isize;
        fn ReadFile(
            file: isize,
            buf: *mut u8,
            len: u32,
            read: *mut u32,
            ov: *mut Overlapped,
        ) -> i32;
        fn CloseHandle(h: isize) -> i32;
    }

    pub struct RawHandle {
        h: isize,
        pub unbuffered: bool,
    }

    unsafe impl Send for RawHandle {}
    unsafe impl Sync for RawHandle {}

    impl RawHandle {
        pub fn open(path: &Path, direct: bool) -> Result<Self, String> {
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            wide.push(0);
            if direct {
                let h = unsafe {
                    CreateFileW(
                        wide.as_ptr(),
                        GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                        core::ptr::null_mut(),
                        OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS,
                        core::ptr::null_mut(),
                    )
                };
                if h != INVALID_HANDLE_VALUE {
                    return Ok(Self { h, unbuffered: true });
                }
            }
            let h = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    core::ptr::null_mut(),
                    OPEN_EXISTING,
                    FILE_FLAG_RANDOM_ACCESS,
                    core::ptr::null_mut(),
                )
            };
            if h == INVALID_HANDLE_VALUE {
                return Err(format!("CreateFileW failed for {}", path.display()));
            }
            Ok(Self { h, unbuffered: false })
        }

        pub fn pread(&self, offset: u64, dst: &mut [u8]) -> Result<usize, String> {
            let mut ov = Overlapped { offset_low: offset as u32, offset_high: (offset >> 32) as u32, ..Default::default() };
            let mut nread = 0u32;
            let to_read = dst.len().min(MAX_DIRECT_REQUEST) as u32;
            let ok = unsafe { ReadFile(self.h, dst.as_mut_ptr(), to_read, &mut nread, &mut ov) };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(38) {
                    return Ok(nread as usize); // ERROR_HANDLE_EOF
                }
                return Err(format!("ReadFile failed at offset {offset} len {to_read}: {err}"));
            }
            Ok(nread as usize)
        }
    }

    impl Drop for RawHandle {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.h);
            }
        }
    }
}

#[cfg(not(windows))]
mod plat {
    use super::*;
    use std::fs::{File, OpenOptions};
    use std::os::unix::fs::FileExt;
    #[cfg(target_os = "linux")]
    use std::os::unix::fs::OpenOptionsExt;

    pub struct RawHandle {
        file: File,
        pub unbuffered: bool,
    }

    impl RawHandle {
        pub fn open(path: &Path, direct: bool) -> Result<Self, String> {
            #[cfg(target_os = "linux")]
            if direct {
                if let Ok(file) = OpenOptions::new().read(true).custom_flags(0x4000 /* O_DIRECT */).open(path) {
                    return Ok(Self { file, unbuffered: true });
                }
            }
            let _ = direct;
            let file = OpenOptions::new()
                .read(true)
                .open(path)
                .map_err(|e| format!("open {} failed: {e}", path.display()))?;
            Ok(Self { file, unbuffered: false })
        }

        pub fn pread(&self, offset: u64, dst: &mut [u8]) -> Result<usize, String> {
            self.file
                .read_at(dst, offset)
                .map_err(|e| format!("read_at failed at {offset}: {e}"))
        }
    }
}

pub struct DirectFileReader {
    path: PathBuf,
    handle: plat::RawHandle,
    file_len: u64,
    bounce: Mutex<AlignedBuf>,
    bytes_read: AtomicU64,
    read_ops: AtomicU64,
    read_ns: AtomicU64,
}

impl DirectFileReader {
    pub fn open(path: impl AsRef<Path>, direct: bool) -> Result<Self, String> {
        let path_buf = path.as_ref().to_path_buf();
        let file_len = std::fs::metadata(&path_buf)
            .map_err(|e| format!("stat {} failed: {e}", path_buf.display()))?
            .len();
        let handle = plat::RawHandle::open(&path_buf, direct)?;
        Ok(Self {
            path: path_buf,
            handle,
            file_len,
            bounce: Mutex::new(AlignedBuf::new(4 * 1024 * 1024)),
            bytes_read: AtomicU64::new(0),
            read_ops: AtomicU64::new(0),
            read_ns: AtomicU64::new(0),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn is_unbuffered(&self) -> bool {
        self.handle.unbuffered
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    fn account_physical(&self, physical: PhysicalIo) {
        self.bytes_read.fetch_add(physical.bytes, Ordering::Relaxed);
        self.read_ops.fetch_add(physical.ops, Ordering::Relaxed);
    }

    fn read_aligned_tracked<F>(&self, offset: u64, dst: &mut [u8], needed: usize, pread: F) -> Result<usize, String>
    where
        F: FnMut(u64, &mut [u8]) -> Result<usize, String>,
    {
        let mut physical = PhysicalIo::default();
        let result = read_aligned_retry_with(offset, dst, needed, pread, &mut physical);
        self.account_physical(physical);
        result
    }

    /// Read exact bytes `[offset .. offset + dst.len()]`.
    /// When unbuffered, transparently handles 4 KiB sector alignment via a reusable aligned bounce buffer.
    pub fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset.checked_add(dst.len() as u64).ok_or_else(|| "Direct-IO read range overflow".to_string())?;
        if end > self.file_len {
            return Err(format!("read out of bounds on {}: offset={offset} len={} file_len={}", self.path.display(), dst.len(), self.file_len));
        }
        let t0 = Instant::now();
        if !self.handle.unbuffered {
            let mut physical = PhysicalIo::default();
            let result = (|| -> Result<(), String> {
                let mut done = 0usize;
                while done < dst.len() {
                    let n = tracked_result(self.handle.pread(offset + done as u64, &mut dst[done..]), &mut physical)?;
                    if n == 0 {
                        return Err("unexpected EOF".into());
                    }
                    if n > dst.len() - done {
                        return Err(format!("Direct-IO driver returned invalid read length {n}"));
                    }
                    done += n;
                }
                Ok(())
            })();
            self.account_physical(physical);
            self.read_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return result;
        }

        // Unbuffered 4 KiB sector-aligned read.
        let a = ALIGN as u64;
        let aligned_off = (offset / a) * a;
        let prefix = (offset - aligned_off) as usize;
        let total_needed = prefix.checked_add(dst.len()).ok_or_else(|| "Direct-IO aligned length overflow".to_string())?;
        let aligned_len = total_needed.checked_add(ALIGN - 1).map(|v| v / ALIGN * ALIGN).ok_or_else(|| "Direct-IO aligned length overflow".to_string())?;

        // Fast path: destination pointer + offset + len already 4 KiB aligned. If the driver
        // returns short, fall through to the aligned bounce path and retry there. Physical
        // usage from the fast attempt has already been accumulated by read_aligned_tracked.
        if prefix == 0 && (dst.len() % ALIGN == 0) && ((dst.as_ptr() as usize) % ALIGN == 0) {
            let n = self.read_aligned_tracked(aligned_off, dst, dst.len(), |off, buf| self.handle.pread(off, buf))?;
            if n >= dst.len() {
                self.read_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                return Ok(());
            }
        }

        let mut bounce = self.bounce.lock().unwrap();
        if bounce.capacity() < aligned_len {
            // Read in chunks of bounce capacity so we never bloat RAM for giant reads!
            let cap = bounce.capacity();
            let mut done = 0usize;
            while done < dst.len() {
                let cur_off = offset + done as u64;
                let a_off = (cur_off / a) * a;
                let pre = (cur_off - a_off) as usize;
                let take = (dst.len() - done).min(cap - pre);
                let a_len = (pre + take).div_ceil(ALIGN) * ALIGN;
                let buf = bounce.as_mut_slice(a_len);
                let n = self.read_aligned_tracked(a_off, buf, pre + take, |off, read_buf| self.handle.pread(off, read_buf))?;
                if n < pre + take {
                    return Err(format!("unexpected EOF in Direct-IO chunk at {a_off}: got {n} of {}", pre + take));
                }
                dst[done..done + take].copy_from_slice(&buf[pre..pre + take]);
                done += take;
            }
            self.read_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return Ok(());
        }

        let buf = bounce.as_mut_slice(aligned_len);
        let n = self.read_aligned_tracked(aligned_off, buf, prefix + dst.len(), |off, read_buf| self.handle.pread(off, read_buf))?;
        if n < prefix + dst.len() {
            return Err(format!("unexpected EOF in Direct-IO read at {aligned_off}: got {n} of {}", prefix + dst.len()));
        }
        dst.copy_from_slice(&buf[prefix..prefix + dst.len()]);
        self.read_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }

    pub fn read_vec_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, String> {
        let mut v = vec![0u8; len];
        self.read_exact_at(offset, &mut v)?;
        Ok(v)
    }

    pub fn stats(&self) -> IoStats {
        IoStats {
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            read_ops: self.read_ops.load(Ordering::Relaxed),
            read_ns: self.read_ns.load(Ordering::Relaxed),
            unbuffered: self.handle.unbuffered,
        }
    }

    pub fn reset_stats(&self) {
        self.bytes_read.store(0, Ordering::Relaxed);
        self.read_ops.store(0, Ordering::Relaxed);
        self.read_ns.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    #[test]
    fn aligned_retry_recovers_overlap_and_records_physical_io() {
        let mut storage = AlignedBuf::new(4 * ALIGN);
        let dst = storage.as_mut_slice(4 * ALIGN);
        let needed = 3 * ALIGN + 100;
        let mut calls = 0usize;
        let mut physical = PhysicalIo::default();
        let n = read_aligned_retry_with(
            4096,
            dst,
            needed,
            |off, buf| {
                calls += 1;
                assert_eq!(off as usize % ALIGN, 0, "offset alignment");
                assert_eq!(buf.as_ptr() as usize % ALIGN, 0, "pointer alignment");
                assert_eq!(buf.len() % ALIGN, 0, "length alignment");
                let reported = match calls {
                    1 => ALIGN + 17, // nonzero sector-rounded overlap on the next call
                    2 => 1,          // another short read at the same aligned boundary
                    _ => buf.len(),
                };
                // A real driver only initializes the bytes it reports, not the whole request.
                for (i, b) in buf[..reported].iter_mut().enumerate() {
                    *b = ((off + i as u64) & 0xff) as u8;
                }
                Ok(reported)
            },
            &mut physical,
        )
        .unwrap();
        assert!(n >= needed);
        assert_eq!(calls, 3);
        assert_eq!(physical.ops, 3);
        assert_eq!(physical.bytes, (4 * ALIGN + 18) as u64);
        for (i, b) in dst[..needed].iter().enumerate() {
            assert_eq!(*b, ((4096 + i) & 0xff) as u8);
        }
    }

    #[test]
    fn aligned_retry_reports_eof() {
        let mut dst = vec![0u8; ALIGN];
        let mut physical = PhysicalIo::default();
        let n = read_aligned_retry_with(0, &mut dst, ALIGN, |_, _| Ok(0), &mut physical).unwrap();
        assert_eq!(n, 0);
        assert_eq!(physical.ops, 1);
        assert_eq!(physical.bytes, 0);
    }

    #[cfg(windows)]
    #[test]
    fn windows_direct_request_cap_is_aligned_and_representable() {
        assert_eq!(MAX_DIRECT_REQUEST % ALIGN, 0);
        assert!(MAX_DIRECT_REQUEST <= u32::MAX as usize);
        assert_eq!(MAX_DIRECT_REQUEST, 0xffff_f000);
    }

    #[test]
    fn bounded_unaligned_file_reads_match_buffered_reads() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, AtomicOrdering::Relaxed);
        let path = std::env::temp_dir().join(format!("lmx-direct-io-test-{}-{id}.bin", std::process::id()));
        let data: Vec<u8> = (0..(4 * ALIGN + 137)).map(|i| (i * 37 & 0xff) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let offset = 123usize;
        let len = 5000usize;
        let mut buffered = vec![0u8; len];
        let mut direct = vec![0u8; len];
        let a = DirectFileReader::open(&path, false).unwrap();
        let b = DirectFileReader::open(&path, true).unwrap();
        a.read_exact_at(offset as u64, &mut buffered).unwrap();
        b.read_exact_at(offset as u64, &mut direct).unwrap();
        assert_eq!(buffered, direct);
        assert_eq!(&direct[..], &data[offset..offset + len]);
        let buffered_stats = a.stats();
        let direct_stats = b.stats();
        assert_eq!(buffered_stats.bytes_read, len as u64);
        assert!(buffered_stats.read_ops >= 1);
        assert!(direct_stats.bytes_read >= len as u64);
        assert!(direct_stats.read_ops >= 1);
        drop(a);
        drop(b);
        let _ = std::fs::remove_file(path);
    }
}
