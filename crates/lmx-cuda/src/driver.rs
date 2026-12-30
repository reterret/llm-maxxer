//! Dynamic CUDA Driver API wrapper (`nvcuda.dll` / `libcuda.so.1`).
//! Zero compile-time CUDA Toolkit or `nvcc` dependency: PTX is JIT-compiled directly by the GPU driver.

use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::io::Write;
use std::ptr;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type CuDevicePtr = u64;

const CUDA_SUCCESS: CuResult = 0;
const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_EVENT_DISABLE_TIMING: c_uint = 2;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub index: i32,
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_count: i32,
    pub total_vram: u64,
    pub free_vram: u64,
    pub l2_cache_bytes: u64,
    pub peak_bandwidth_gbs: f64,
    pub driver_version: i32,
}

#[allow(non_snake_case)]
struct CudaApi {
    _lib: Library,
    cuInit: unsafe extern "C" fn(c_uint) -> CuResult,
    cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cuDeviceGet: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    cuDeviceTotalMem_v2: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    cuCtxCreate_v2: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    cuCtxDestroy_v2: unsafe extern "C" fn(CuContext) -> CuResult,
    cuCtxSetCurrent: unsafe extern "C" fn(CuContext) -> CuResult,
    cuMemGetInfo_v2: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    cuMemAlloc_v2: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cuMemFree_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cuMemAllocHost_v2: unsafe extern "C" fn(*mut *mut c_void, usize) -> CuResult,
    cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cuMemcpyHtoD_v2: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cuMemcpyDtoD_v2: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    cuMemcpyHtoDAsync_v2:
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    cuMemcpyDtoHAsync_v2:
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    cuMemsetD8Async: unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult,
    cuStreamCreate: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    cuStreamDestroy_v2: unsafe extern "C" fn(CuStream) -> CuResult,
    cuStreamSynchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cuStreamWaitEvent: unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult,
    cuEventCreate: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    cuEventDestroy_v2: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuEventRecord: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    cuEventSynchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
    cuModuleLoadDataEx: unsafe extern "C" fn(
        *mut CuModule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CuResult,
    cuModuleUnload: unsafe extern "C" fn(CuModule) -> CuResult,
    cuModuleGetFunction: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cuLaunchKernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    cuGetErrorString: Option<unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult>,
    cuFuncGetAttribute: Option<unsafe extern "C" fn(*mut c_int, c_int, CuFunction) -> CuResult>,
    cuStreamBeginCapture_v2: Option<unsafe extern "C" fn(CuStream, c_int) -> CuResult>,
    cuStreamEndCapture: Option<unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult>,
    cuGraphInstantiateWithFlags:
        Option<unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult>,
    cuGraphLaunch: Option<unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult>,
    cuGraphDestroy: Option<unsafe extern "C" fn(CuGraph) -> CuResult>,
    cuGraphExecDestroy: Option<unsafe extern "C" fn(CuGraphExec) -> CuResult>,
}

impl CudaApi {
    fn load() -> Result<Self, String> {
        #[cfg(windows)]
        let candidates = ["nvcuda.dll"];
        #[cfg(not(windows))]
        let candidates = ["libcuda.so.1", "libcuda.so"];

        let mut last_err = String::new();
        let lib = candidates
            .iter()
            .find_map(|name| match unsafe { Library::new(name) } {
                Ok(l) => Some(l),
                Err(e) => {
                    last_err = e.to_string();
                    None
                }
            })
            .ok_or_else(|| format!("CUDA driver library not found: {last_err}"))?;

        macro_rules! sym {
            ($name:literal) => {
                unsafe { *lib.get($name).map_err(|e| format!("missing {}: {e}", stringify!($name)))? }
            };
        }

        let cu_get_err = unsafe { lib.get(b"cuGetErrorString\0").ok().map(|s| *s) };
        let cu_func_attr = unsafe { lib.get(b"cuFuncGetAttribute\0").ok().map(|s| *s) };
        let cu_begin_cap = unsafe { lib.get(b"cuStreamBeginCapture_v2\0").ok().map(|s| *s) };
        let cu_end_cap = unsafe { lib.get(b"cuStreamEndCapture\0").ok().map(|s| *s) };
        let cu_graph_inst = unsafe { lib.get(b"cuGraphInstantiateWithFlags\0").ok().map(|s| *s) };
        let cu_graph_launch = unsafe { lib.get(b"cuGraphLaunch\0").ok().map(|s| *s) };
        let cu_graph_destroy = unsafe { lib.get(b"cuGraphDestroy\0").ok().map(|s| *s) };
        let cu_graph_exec_destroy = unsafe { lib.get(b"cuGraphExecDestroy\0").ok().map(|s| *s) };

        Ok(Self {
            cuInit: sym!(b"cuInit\0"),
            cuDriverGetVersion: sym!(b"cuDriverGetVersion\0"),
            cuDeviceGetCount: sym!(b"cuDeviceGetCount\0"),
            cuDeviceGet: sym!(b"cuDeviceGet\0"),
            cuDeviceGetName: sym!(b"cuDeviceGetName\0"),
            cuDeviceGetAttribute: sym!(b"cuDeviceGetAttribute\0"),
            cuDeviceTotalMem_v2: sym!(b"cuDeviceTotalMem_v2\0"),
            cuCtxCreate_v2: sym!(b"cuCtxCreate_v2\0"),
            cuCtxDestroy_v2: sym!(b"cuCtxDestroy_v2\0"),
            cuCtxSetCurrent: sym!(b"cuCtxSetCurrent\0"),
            cuMemGetInfo_v2: sym!(b"cuMemGetInfo_v2\0"),
            cuMemAlloc_v2: sym!(b"cuMemAlloc_v2\0"),
            cuMemFree_v2: sym!(b"cuMemFree_v2\0"),
            cuMemAllocHost_v2: sym!(b"cuMemAllocHost_v2\0"),
            cuMemFreeHost: sym!(b"cuMemFreeHost\0"),
            cuMemcpyHtoD_v2: sym!(b"cuMemcpyHtoD_v2\0"),
            cuMemcpyDtoH_v2: sym!(b"cuMemcpyDtoH_v2\0"),
            cuMemcpyDtoD_v2: sym!(b"cuMemcpyDtoD_v2\0"),
            cuMemcpyHtoDAsync_v2: sym!(b"cuMemcpyHtoDAsync_v2\0"),
            cuMemcpyDtoHAsync_v2: sym!(b"cuMemcpyDtoHAsync_v2\0"),
            cuMemsetD8Async: sym!(b"cuMemsetD8Async\0"),
            cuStreamCreate: sym!(b"cuStreamCreate\0"),
            cuStreamDestroy_v2: sym!(b"cuStreamDestroy_v2\0"),
            cuStreamSynchronize: sym!(b"cuStreamSynchronize\0"),
            cuStreamWaitEvent: sym!(b"cuStreamWaitEvent\0"),
            cuEventCreate: sym!(b"cuEventCreate\0"),
            cuEventDestroy_v2: sym!(b"cuEventDestroy_v2\0"),
            cuEventRecord: sym!(b"cuEventRecord\0"),
            cuEventSynchronize: sym!(b"cuEventSynchronize\0"),
            cuEventElapsedTime: sym!(b"cuEventElapsedTime\0"),
            cuModuleLoadDataEx: sym!(b"cuModuleLoadDataEx\0"),
            cuModuleUnload: sym!(b"cuModuleUnload\0"),
            cuModuleGetFunction: sym!(b"cuModuleGetFunction\0"),
            cuLaunchKernel: sym!(b"cuLaunchKernel\0"),
            cuGetErrorString: cu_get_err,
            cuFuncGetAttribute: cu_func_attr,
            cuStreamBeginCapture_v2: cu_begin_cap,
            cuStreamEndCapture: cu_end_cap,
            cuGraphInstantiateWithFlags: cu_graph_inst,
            cuGraphLaunch: cu_graph_launch,
            cuGraphDestroy: cu_graph_destroy,
            cuGraphExecDestroy: cu_graph_exec_destroy,
            _lib: lib,
        })
    }

    fn err_str(&self, code: CuResult) -> String {
        if let Some(f) = self.cuGetErrorString {
            let mut p: *const c_char = ptr::null();
            if unsafe { f(code, &mut p) } == CUDA_SUCCESS && !p.is_null() {
                return unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() };
            }
        }
        format!("CUDA error code {code}")
    }

    fn check(&self, code: CuResult, op: &str) -> Result<(), String> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(format!("{op} failed: {} ({code})", self.err_str(code)))
        }
    }
}

pub struct CudaContext {
    api: CudaApi,
    ctx: CuContext,
    pub info: DeviceInfo,
    pub compute_stream: CuStream,
    pub dma_stream: CuStream,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

fn validate_mem_info(free: usize, total: usize) -> Result<(u64, u64), String> {
    if total == 0 || free > total {
        return Err(format!("cuMemGetInfo returned invalid memory information (free={free}, total={total})"));
    }
    Ok((free as u64, total as u64))
}

impl CudaContext {
    pub fn new(device_index: i32) -> Result<Self, String> {
        let api = CudaApi::load()?;
        api.check(unsafe { (api.cuInit)(0) }, "cuInit")?;

        let mut count = 0;
        api.check(unsafe { (api.cuDeviceGetCount)(&mut count) }, "cuDeviceGetCount")?;
        if device_index < 0 || device_index >= count {
            return Err(format!("CUDA device {device_index} unavailable (found {count})"));
        }

        let mut dev: CuDevice = 0;
        api.check(unsafe { (api.cuDeviceGet)(&mut dev, device_index) }, "cuDeviceGet")?;

        let mut driver_ver = 0;
        let _ = unsafe { (api.cuDriverGetVersion)(&mut driver_ver) };

        let mut name_buf = [0 as c_char; 256];
        api.check(
            unsafe { (api.cuDeviceGetName)(name_buf.as_mut_ptr(), 256, dev) },
            "cuDeviceGetName",
        )?;
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned() };

        let attr = |a: c_int| -> i32 {
            let mut v = 0;
            unsafe { (api.cuDeviceGetAttribute)(&mut v, a, dev) };
            v
        };
        let sm_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        let sm_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
        let l2_cache_bytes = attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE).max(0) as u64;
        let mem_clk_khz = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE).max(0) as f64;
        let bus_width = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH).max(0) as f64;
        let peak_bandwidth_gbs = 2.0 * mem_clk_khz * 1e3 * (bus_width / 8.0) / 1e9;

        let mut total_vram = 0usize;
        api.check(
            unsafe { (api.cuDeviceTotalMem_v2)(&mut total_vram, dev) },
            "cuDeviceTotalMem",
        )?;

        let mut ctx: CuContext = ptr::null_mut();
        api.check(unsafe { (api.cuCtxCreate_v2)(&mut ctx, 0, dev) }, "cuCtxCreate")?;

        let mut free_vram = 0usize;
        let mut tot_check = 0usize;
        let _ = unsafe { (api.cuMemGetInfo_v2)(&mut free_vram, &mut tot_check) };

        let mut compute_stream: CuStream = ptr::null_mut();
        let mut dma_stream: CuStream = ptr::null_mut();
        api.check(
            unsafe { (api.cuStreamCreate)(&mut compute_stream, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate(compute)",
        )?;
        api.check(
            unsafe { (api.cuStreamCreate)(&mut dma_stream, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate(dma)",
        )?;

        Ok(Self {
            api,
            ctx,
            info: DeviceInfo {
                index: device_index,
                name,
                sm_major,
                sm_minor,
                sm_count,
                total_vram: total_vram as u64,
                free_vram: free_vram as u64,
                l2_cache_bytes,
                peak_bandwidth_gbs,
                driver_version: driver_ver,
            },
            compute_stream,
            dma_stream,
        })
    }

    pub fn make_current(&self) -> Result<(), String> {
        self.api.check(unsafe { (self.api.cuCtxSetCurrent)(self.ctx) }, "cuCtxSetCurrent")
    }

    /// Return actual device memory information, propagating context and driver failures.
    /// Budget and placement code must use this fallible API rather than treating a failed
    /// probe as zero usage or zero free memory.
    pub fn try_mem_info(&self) -> Result<(u64, u64), String> {
        self.make_current()?;
        let (mut free, mut total) = (0usize, 0usize);
        self.api
            .check(unsafe { (self.api.cuMemGetInfo_v2)(&mut free, &mut total) }, "cuMemGetInfo")?;
        validate_mem_info(free, total)
    }

    /// Compatibility wrapper for parent-owned display call sites that have not migrated yet.
    /// It fails loudly instead of silently turning a probe failure into `(0, 0)`. New
    /// enforcement code must call `try_mem_info` and propagate the error.
    pub fn mem_info(&self) -> (u64, u64) {
        self.try_mem_info()
            .unwrap_or_else(|e| panic!("CUDA VRAM probe unavailable: {e}"))
    }

    pub fn alloc(&self, bytes: usize) -> Result<GpuBuf<'_>, String> {
        let sz = bytes.max(16);
        let mut ptr: CuDevicePtr = 0;
        self.api.check(unsafe { (self.api.cuMemAlloc_v2)(&mut ptr, sz) }, "cuMemAlloc")?;
        Ok(GpuBuf { ctx: self, ptr, len: bytes, alloc_len: sz })
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedBuf<'_>, String> {
        let sz = bytes.max(16);
        let mut ptr: *mut c_void = ptr::null_mut();
        self.api.check(unsafe { (self.api.cuMemAllocHost_v2)(&mut ptr, sz) }, "cuMemAllocHost")?;
        Ok(PinnedBuf { ctx: self, ptr: ptr as *mut u8, len: bytes })
    }

    pub fn upload_sync(&self, dst: CuDevicePtr, src: &[u8]) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        self.sync_compute()?;
        self.api.check(
            unsafe { (self.api.cuMemcpyHtoD_v2)(dst, src.as_ptr() as *const c_void, src.len()) },
            "cuMemcpyHtoD",
        )?;
        // Non-blocking `compute_stream`/`dma_stream` do NOT order against legacy stream 0;
        // sync stream 0 so uploads >64 KiB are strictly visible before subsequent launches.
        self.api.check(unsafe { (self.api.cuStreamSynchronize)(ptr::null_mut()) }, "sync_h2d")
    }

    pub fn download_sync(&self, dst: &mut [u8], src: CuDevicePtr) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        self.sync_compute()?;
        self.api.check(
            unsafe { (self.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, src, dst.len()) },
            "cuMemcpyDtoH",
        )
    }

    pub fn copy_d2d_sync(&self, dst: CuDevicePtr, src: CuDevicePtr, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        self.sync_compute()?;
        self.api.check(
            unsafe { (self.api.cuMemcpyDtoD_v2)(dst, src, bytes) },
            "cuMemcpyDtoD",
        )?;
        self.api.check(unsafe { (self.api.cuStreamSynchronize)(ptr::null_mut()) }, "sync_d2d")
    }

    pub fn upload_async(&self, dst: CuDevicePtr, src: *const u8, bytes: usize, stream: CuStream) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.cuMemcpyHtoDAsync_v2)(dst, src as *const c_void, bytes, stream) },
            "cuMemcpyHtoDAsync",
        )
    }

    pub fn download_async(&self, dst: *mut u8, src: CuDevicePtr, bytes: usize, stream: CuStream) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.cuMemcpyDtoHAsync_v2)(dst as *mut c_void, src, bytes, stream) },
            "cuMemcpyDtoHAsync",
        )
    }

    pub fn memset_zero_async(&self, dst: CuDevicePtr, bytes: usize, stream: CuStream) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(unsafe { (self.api.cuMemsetD8Async)(dst, 0, bytes, stream) }, "cuMemsetD8Async")
    }

    pub fn sync_compute(&self) -> Result<(), String> {
        self.api.check(unsafe { (self.api.cuStreamSynchronize)(self.compute_stream) }, "sync_compute")
    }

    pub fn sync_dma(&self) -> Result<(), String> {
        self.api.check(unsafe { (self.api.cuStreamSynchronize)(self.dma_stream) }, "sync_dma")
    }

    /// Fail-closed synchronization for owners whose fields release CUDA allocations after `Drop`.
    /// A `Drop` implementation cannot propagate an error, and panicking would still unwind into
    /// those field destructors. Abort instead if either sync fails, so no buffer is freed while
    /// queued work may still reference it.
    pub fn sync_before_drop(&self) {
        let current = self.make_current();
        let compute = self.sync_compute();
        let dma = self.sync_dma();
        let failed = current.is_err() || compute.is_err() || dma.is_err();
        let mut stderr = std::io::stderr().lock();
        if let Err(e) = current {
            let _ = writeln!(stderr, "fatal: CUDA context activation failed during destruction: {e}");
        }
        if let Err(e) = compute {
            let _ = writeln!(stderr, "fatal: compute-stream synchronization failed during destruction: {e}");
        }
        if let Err(e) = dma {
            let _ = writeln!(stderr, "fatal: DMA-stream synchronization failed during destruction: {e}");
        }
        if failed {
            std::process::abort();
        }
    }

    pub fn create_event(&self, disable_timing: bool) -> Result<CuEvent, String> {
        let mut ev: CuEvent = ptr::null_mut();
        let flags = if disable_timing { CU_EVENT_DISABLE_TIMING } else { 0 };
        self.api.check(unsafe { (self.api.cuEventCreate)(&mut ev, flags) }, "cuEventCreate")?;
        Ok(ev)
    }

    pub fn destroy_event(&self, ev: CuEvent) {
        if !ev.is_null() {
            unsafe { (self.api.cuEventDestroy_v2)(ev) };
        }
    }

    pub fn record_event(&self, ev: CuEvent, stream: CuStream) -> Result<(), String> {
        self.api.check(unsafe { (self.api.cuEventRecord)(ev, stream) }, "cuEventRecord")
    }

    pub fn sync_event(&self, ev: CuEvent) -> Result<(), String> {
        self.api.check(unsafe { (self.api.cuEventSynchronize)(ev) }, "cuEventSynchronize")
    }

    pub fn wait_event(&self, stream: CuStream, ev: CuEvent) -> Result<(), String> {
        self.api.check(unsafe { (self.api.cuStreamWaitEvent)(stream, ev, 0) }, "cuStreamWaitEvent")
    }

    pub fn event_elapsed_ms(&self, start: CuEvent, end: CuEvent) -> Result<f32, String> {
        let mut ms = 0.0f32;
        self.api.check(unsafe { (self.api.cuEventElapsedTime)(&mut ms, start, end) }, "cuEventElapsedTime")?;
        Ok(ms)
    }

    pub fn supports_graphs(&self) -> bool {
        self.api.cuStreamBeginCapture_v2.is_some()
            && self.api.cuStreamEndCapture.is_some()
            && self.api.cuGraphInstantiateWithFlags.is_some()
            && self.api.cuGraphLaunch.is_some()
            && self.api.cuGraphDestroy.is_some()
            && self.api.cuGraphExecDestroy.is_some()
    }

    pub fn func_num_regs(&self, func: KernelFn) -> Option<i32> {
        let f = self.api.cuFuncGetAttribute?;
        let mut v = 0;
        if unsafe { f(&mut v, CU_FUNC_ATTRIBUTE_NUM_REGS, func.0) } == CUDA_SUCCESS {
            Some(v)
        } else {
            None
        }
    }

    pub fn capture_graph<F>(&self, f: F) -> Result<CudaGraph<'_>, String>
    where
        F: FnOnce() -> Result<(), String>,
    {
        let begin = self.api.cuStreamBeginCapture_v2.ok_or("CUDA graphs unsupported")?;
        let end = self.api.cuStreamEndCapture.ok_or("CUDA graphs unsupported")?;
        let inst = self.api.cuGraphInstantiateWithFlags.ok_or("CUDA graphs unsupported")?;
        let gdestroy = self.api.cuGraphDestroy.ok_or("CUDA graphs unsupported")?;

        self.api.check(
            unsafe { begin(self.compute_stream, CU_STREAM_CAPTURE_MODE_GLOBAL) },
            "cuStreamBeginCapture",
        )?;
        let res = f();
        let mut graph: CuGraph = ptr::null_mut();
        let end_rc = unsafe { end(self.compute_stream, &mut graph) };
        if let Err(e) = res {
            if !graph.is_null() {
                unsafe { gdestroy(graph) };
            }
            return Err(e);
        }
        if end_rc != CUDA_SUCCESS {
            return Err(format!("cuStreamEndCapture failed: {} ({end_rc})", self.api.err_str(end_rc)));
        }
        let mut exec: CuGraphExec = ptr::null_mut();
        let inst_rc = unsafe { inst(&mut exec, graph, 0) };
        unsafe { gdestroy(graph) };
        if inst_rc != CUDA_SUCCESS {
            return Err(format!("cuGraphInstantiateWithFlags failed: {} ({inst_rc})", self.api.err_str(inst_rc)));
        }
        Ok(CudaGraph { ctx: self, exec })
    }

    pub fn launch_graph(&self, g: &CudaGraph<'_>) -> Result<(), String> {
        let launch = self.api.cuGraphLaunch.ok_or("CUDA graphs unsupported")?;
        self.api.check(unsafe { launch(g.exec, self.compute_stream) }, "cuGraphLaunch")
    }

    pub fn load_ptx(&self, ptx_src: &str) -> Result<PtxModule<'_>, String> {
        let c_ptx = CString::new(ptx_src).map_err(|_| "PTX contains NUL byte".to_string())?;
        let mut err_buf = vec![0u8; 8192];
        let mut opts = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut opt_vals: [*mut c_void; 2] = [
            err_buf.as_mut_ptr() as *mut c_void,
            err_buf.len() as *mut c_void,
        ];
        let mut module: CuModule = ptr::null_mut();
        let rc = unsafe {
            (self.api.cuModuleLoadDataEx)(
                &mut module,
                c_ptx.as_ptr() as *const c_void,
                2,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            let log_end = err_buf.iter().position(|&b| b == 0).unwrap_or(err_buf.len());
            let log = String::from_utf8_lossy(&err_buf[..log_end]);
            return Err(format!(
                "PTX JIT failed: {} ({rc})\n--- JIT LOG ---\n{log}",
                self.api.err_str(rc)
            ));
        }
        Ok(PtxModule { ctx: self, module })
    }

    pub fn launch(
        &self,
        func: KernelFn,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        stream: CuStream,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.api.check(
            unsafe {
                (self.api.cuLaunchKernel)(
                    func.0,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_bytes,
                    stream,
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    pub fn upload_vec_f32(&self, data: &[f32]) -> Result<GpuBuf<'_>, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        let buf = self.alloc(bytes.len())?;
        self.upload_sync(buf.ptr, bytes)?;
        Ok(buf)
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<GpuBuf<'_>, String> {
        let buf = self.alloc(data.len())?;
        self.upload_sync(buf.ptr, data)?;
        Ok(buf)
    }

    pub fn download_vec_f32(&self, buf: &GpuBuf<'_>, count: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; count];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, count * 4)
        };
        self.download_sync(bytes, buf.ptr)?;
        Ok(out)
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        // Context destruction must not race work that still references its streams or buffers.
        // Abort before destroying anything if activation or either stream sync fails.
        self.sync_before_drop();
        unsafe {
            if !self.compute_stream.is_null() {
                (self.api.cuStreamDestroy_v2)(self.compute_stream);
            }
            if !self.dma_stream.is_null() {
                (self.api.cuStreamDestroy_v2)(self.dma_stream);
            }
            if !self.ctx.is_null() {
                (self.api.cuCtxDestroy_v2)(self.ctx);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct KernelFn(pub CuFunction);
unsafe impl Send for KernelFn {}
unsafe impl Sync for KernelFn {}

pub struct PtxModule<'a> {
    ctx: &'a CudaContext,
    module: CuModule,
}

unsafe impl<'a> Send for PtxModule<'a> {}
unsafe impl<'a> Sync for PtxModule<'a> {}

impl<'a> PtxModule<'a> {
    pub fn func(&self, name: &str) -> Result<KernelFn, String> {
        let cname = CString::new(name).map_err(|_| "bad kernel name".to_string())?;
        let mut f: CuFunction = ptr::null_mut();
        self.ctx.api.check(
            unsafe { (self.ctx.api.cuModuleGetFunction)(&mut f, self.module, cname.as_ptr()) },
            &format!("cuModuleGetFunction({name})"),
        )?;
        Ok(KernelFn(f))
    }
}

impl<'a> Drop for PtxModule<'a> {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe { (self.ctx.api.cuModuleUnload)(self.module) };
        }
    }
}

pub struct GpuBuf<'a> {
    ctx: &'a CudaContext,
    pub ptr: CuDevicePtr,
    pub len: usize,
    pub alloc_len: usize,
}

unsafe impl<'a> Send for GpuBuf<'a> {}
unsafe impl<'a> Sync for GpuBuf<'a> {}

impl<'a> GpuBuf<'a> {
    /// Queue a clear on the compute stream without draining prior work.
    /// Same-stream consumers are ordered after the memset automatically.
    pub fn zero_async(&self) -> Result<(), String> {
        self.ctx.memset_zero_async(self.ptr, self.alloc_len, self.ctx.compute_stream)
    }

    pub fn zero(&self) -> Result<(), String> {
        self.zero_async()?;
        self.ctx.sync_compute()
    }
}

impl<'a> Drop for GpuBuf<'a> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe { (self.ctx.api.cuMemFree_v2)(self.ptr) };
            self.ptr = 0;
        }
    }
}

pub struct PinnedBuf<'a> {
    ctx: &'a CudaContext,
    pub ptr: *mut u8,
    pub len: usize,
}

unsafe impl<'a> Send for PinnedBuf<'a> {}
unsafe impl<'a> Sync for PinnedBuf<'a> {}

impl<'a> PinnedBuf<'a> {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<'a> Drop for PinnedBuf<'a> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.ctx.api.cuMemFreeHost)(self.ptr as *mut c_void) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct CudaGraph<'a> {
    ctx: &'a CudaContext,
    exec: CuGraphExec,
}

unsafe impl<'a> Send for CudaGraph<'a> {}
unsafe impl<'a> Sync for CudaGraph<'a> {}

impl<'a> Drop for CudaGraph<'a> {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            if let Some(d) = self.ctx.api.cuGraphExecDestroy {
                unsafe { d(self.exec) };
            }
            self.exec = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::validate_mem_info;

    #[test]
    fn invalid_vram_probe_results_are_errors_not_zero_usage() {
        assert_eq!(validate_mem_info(4096, 8192).unwrap(), (4096, 8192));
        assert!(validate_mem_info(0, 0).is_err());
        assert!(validate_mem_info(8193, 8192).is_err());
    }
}
