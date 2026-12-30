//! Dedicated single inference worker thread owning `CudaContext`, `GpuKernels`,
//! `Option<Engine<'_>>`, and the optional OpenAI-compatible TCP server listener.
//! Zero `unsafe` self-referential hacks; zero GPU contention; instant UI responsiveness.

use crate::diagnostics::{run_bench, run_doctor, run_kernel_oracles, DoctorReport, GuiBenchReport, OracleResult};
use eframe::egui;
use lmx_core::planner::{try_current_rss_bytes, try_peak_rss_bytes};
use lmx_core::KvQuant;
use lmx_cuda::{CudaContext, GpuKernels};
use lmx_io::ChatMessage;
use lmx_models::{Engine, GenStats, RunOptions, SamplerConfig};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

fn probe_mb(probe: Result<u64, String>) -> Option<f64> {
    probe.ok().map(|bytes| bytes as f64 / (1024.0 * 1024.0))
}

#[derive(Debug, Clone)]
pub struct LoadedModelInfo {
    pub path: PathBuf,
    pub model_name: String,
    pub arch: String,
    pub summary: String,
    pub gpu_name: String,
    pub sm: String,
    pub vram_used_mb: Option<f64>,
    pub vram_free_mb: Option<f64>,
    pub vram_total_mb: Option<f64>,
    pub rss_mb: Option<f64>,
    pub ram_cap_mb: u64,
    pub max_ctx: usize,
    pub kv_quant: KvQuant,
    pub unbuffered: bool,
    pub is_hybrid: bool,
}

#[derive(Debug, Clone)]
pub enum WorkerCmd {
    LoadModel {
        device: i32,
        path: PathBuf,
        opts: RunOptions,
    },
    UnloadModel,
    Generate {
        messages: Vec<ChatMessage>,
        raw_prompt: Option<String>,
        use_chat_template: bool,
        n_predict: usize,
        sampler: SamplerConfig,
    },
    StartServer {
        host: String,
        port: u16,
    },
    StopServer,
    RunDoctor {
        device: i32,
    },
    RunOracles {
        device: i32,
    },
    RunBench {
        device: i32,
        nvme_file: Option<PathBuf>,
    },
    Shutdown,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Status(String),
    ModelLoaded {
        info: LoadedModelInfo,
        elapsed_s: f64,
    },
    ModelUnloaded,
    ModelError(String),
    GenStarted,
    GenToken {
        piece: String,
        elapsed_ms: f64,
        tok_count: usize,
    },
    GenDone {
        stats: GenStats,
        cancelled: bool,
    },
    GenError(String),
    ServerState {
        running: bool,
        addr: String,
        requests: u64,
        last_log: Option<String>,
        error: Option<String>,
    },
    DoctorDone(Result<DoctorReport, String>),
    OracleProgress(OracleResult),
    OraclesDone(Result<Vec<OracleResult>, String>),
    BenchDone(Result<GuiBenchReport, String>),
}

pub struct WorkerHandle {
    tx: Sender<WorkerCmd>,
    rx: Receiver<WorkerEvent>,
    cancel: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn spawn(egui_ctx: egui::Context) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (ev_tx, ev_rx) = mpsc::channel::<WorkerEvent>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_clone = cancel.clone();

        let join = thread::Builder::new()
            .name("lmx-worker".into())
            .spawn(move || {
                worker_main(cmd_rx, ev_tx, cancel_clone, egui_ctx);
            })
            .expect("failed to spawn lmx-worker thread");

        Self {
            tx: cmd_tx,
            rx: ev_rx,
            cancel,
            join: Some(join),
        }
    }

    pub fn send(&self, cmd: WorkerCmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn reset_cancel(&self) {
        self.cancel.store(false, Ordering::Relaxed);
    }

    pub fn try_recv(&self) -> Option<WorkerEvent> {
        self.rx.try_recv().ok()
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        let _ = self.tx.send(WorkerCmd::Shutdown);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn emit(tx: &Sender<WorkerEvent>, ctx: &egui::Context, ev: WorkerEvent) {
    let _ = tx.send(ev);
    ctx.request_repaint();
}

fn cmd_device(cmd: &WorkerCmd) -> Option<i32> {
    match cmd {
        WorkerCmd::LoadModel { device, .. }
        | WorkerCmd::RunDoctor { device }
        | WorkerCmd::RunOracles { device }
        | WorkerCmd::RunBench { device, .. } => Some(*device),
        _ => None,
    }
}

fn worker_main(
    cmd_rx: Receiver<WorkerCmd>,
    ev_tx: Sender<WorkerEvent>,
    cancel: Arc<AtomicBool>,
    egui_ctx: egui::Context,
) {
    let mut pending: Option<WorkerCmd> = None;

    loop {
        let cmd = match pending.take() {
            Some(c) => c,
            None => match cmd_rx.recv() {
                Ok(c) => c,
                Err(_) => return,
            },
        };
        match cmd {
            WorkerCmd::Shutdown => return,
            WorkerCmd::UnloadModel => {
                emit(&ev_tx, &egui_ctx, WorkerEvent::ModelUnloaded);
            }
            WorkerCmd::StopServer => {
                emit(
                    &ev_tx,
                    &egui_ctx,
                    WorkerEvent::ServerState {
                        running: false,
                        addr: String::new(),
                        requests: 0,
                        last_log: None,
                        error: None,
                    },
                );
            }
            WorkerCmd::StartServer { .. } => {
                emit(
                    &ev_tx,
                    &egui_ctx,
                    WorkerEvent::ServerState {
                        running: false,
                        addr: String::new(),
                        requests: 0,
                        last_log: None,
                        error: Some("Load a model before starting the OpenAI API server.".into()),
                    },
                );
            }
            WorkerCmd::Generate { .. } => {
                emit(&ev_tx, &egui_ctx, WorkerEvent::GenError("Load a GGUF model first.".into()));
            }
            other => {
                let dev = cmd_device(&other).unwrap_or(0);
                match run_cuda_session(dev, other, &cmd_rx, &ev_tx, &cancel, &egui_ctx) {
                    SessionExit::Shutdown => return,
                    SessionExit::SwitchDevice(next_cmd) => {
                        pending = Some(next_cmd);
                    }
                }
            }
        }
    }
}

enum SessionExit {
    Shutdown,
    SwitchDevice(WorkerCmd),
}

fn run_cuda_session(
    device: i32,
    initial_cmd: WorkerCmd,
    cmd_rx: &Receiver<WorkerCmd>,
    ev_tx: &Sender<WorkerEvent>,
    cancel: &Arc<AtomicBool>,
    egui_ctx: &egui::Context,
) -> SessionExit {
    emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("Initializing CUDA device {device} & JIT-compiling clean-room PTX kernels...")));
    let cuda_ctx = match CudaContext::new(device) {
        Ok(c) => c,
        Err(e) => {
            dispatch_cuda_init_err(initial_cmd, &e, ev_tx, egui_ctx);
            return SessionExit::SwitchDevice(match cmd_rx.recv() {
                Ok(c) => c,
                Err(_) => return SessionExit::Shutdown,
            });
        }
    };
    let t_jit = Instant::now();
    let kernels = match GpuKernels::compile(&cuda_ctx) {
        Ok(k) => k,
        Err(e) => {
            dispatch_cuda_init_err(initial_cmd, &e, ev_tx, egui_ctx);
            return SessionExit::SwitchDevice(match cmd_rx.recv() {
                Ok(c) => c,
                Err(_) => return SessionExit::Shutdown,
            });
        }
    };
    let jit_ms = t_jit.elapsed().as_secs_f64() * 1000.0;
    let kernel_count = lmx_cuda::ptx::build_ptx_source(
        cuda_ctx.info.sm_major,
        cuda_ctx.info.sm_minor,
    )
    .matches(".visible .entry")
    .count();
    emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("Ready — {} ({kernel_count} PTX kernels in {jit_ms:.1} ms)", cuda_ctx.info.name)));

    let mut engine: Option<Engine<'_>> = None;
    let mut server: Option<(TcpListener, String, u64)> = None;
    let mut last_stats: Option<GenStats> = None;
    let mut next_cmd: Option<WorkerCmd> = Some(initial_cmd);

    loop {
        // Non-blocking HTTP server poll while active.
        if let Some((ref listener, ref addr, ref mut req_count)) = server {
            if let Ok((mut stream, _peer)) = listener.accept() {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
                if let Some(ref mut eng) = engine {
                    let log = handle_http_conn(&mut stream, eng, &mut last_stats, req_count);
                    if let Some(msg) = log {
                        emit(
                            ev_tx,
                            egui_ctx,
                            WorkerEvent::ServerState {
                                running: true,
                                addr: addr.clone(),
                                requests: *req_count,
                                last_log: Some(msg),
                                error: None,
                            },
                        );
                    }
                } else {
                    send_json(&mut stream, "503 Service Unavailable", &json!({ "error": "no model loaded" }));
                }
            }
        }

        let cmd = match next_cmd.take() {
            Some(c) => c,
            None => {
                if server.is_some() {
                    match cmd_rx.recv_timeout(Duration::from_millis(16)) {
                        Ok(c) => c,
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => return SessionExit::Shutdown,
                    }
                } else {
                    match cmd_rx.recv() {
                        Ok(c) => c,
                        Err(_) => return SessionExit::Shutdown,
                    }
                }
            }
        };

        if let Some(req_dev) = cmd_device(&cmd) {
            if req_dev != device {
                // Tear down current server & engine before switching CUDA device.
                if server.take().is_some() {
                    emit(
                        ev_tx,
                        egui_ctx,
                        WorkerEvent::ServerState {
                            running: false,
                            addr: String::new(),
                            requests: 0,
                            last_log: None,
                            error: None,
                        },
                    );
                }
                drop(engine);
                return SessionExit::SwitchDevice(cmd);
            }
        }

        match cmd {
            WorkerCmd::Shutdown => return SessionExit::Shutdown,
            WorkerCmd::UnloadModel => {
                if server.take().is_some() {
                    emit(
                        ev_tx,
                        egui_ctx,
                        WorkerEvent::ServerState {
                            running: false,
                            addr: String::new(),
                            requests: 0,
                            last_log: Some("Server stopped (model unloaded).".into()),
                            error: None,
                        },
                    );
                }
                engine = None;
                let _ = cuda_ctx.sync_compute();
                emit(ev_tx, egui_ctx, WorkerEvent::ModelUnloaded);
                emit(ev_tx, egui_ctx, WorkerEvent::Status("Model unloaded. VRAM released.".into()));
            }
            WorkerCmd::LoadModel { path, opts, .. } => {
                // Drop existing engine first so 12 GiB VRAM is freed before loading the next model!
                if server.take().is_some() {
                    emit(
                        ev_tx,
                        egui_ctx,
                        WorkerEvent::ServerState {
                            running: false,
                            addr: String::new(),
                            requests: 0,
                            last_log: Some("Server stopped for model reload.".into()),
                            error: None,
                        },
                    );
                }
                engine = None;
                let _ = cuda_ctx.sync_compute();

                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("model.gguf").to_string();
                emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("Loading {fname}...")));
                let t0 = Instant::now();
                match Engine::load(&cuda_ctx, &kernels, &path, opts.clone()) {
                    Ok(eng) => {
                        let elapsed_s = t0.elapsed().as_secs_f64();
                        let summary = eng.summary();
                        let vram = cuda_ctx.try_mem_info().ok().map(|(free_v, tot_v)| {
                            (
                                (tot_v.saturating_sub(free_v)) as f64 / (1024.0 * 1024.0),
                                free_v as f64 / (1024.0 * 1024.0),
                                tot_v as f64 / (1024.0 * 1024.0),
                            )
                        });
                        let (vram_used_mb, vram_free_mb, vram_total_mb) = match vram {
                            Some((used, free, total)) => (Some(used), Some(free), Some(total)),
                            None => (None, None, None),
                        };
                        let is_hybrid = is_streaming_summary(&summary);
                        let info = LoadedModelInfo {
                            path,
                            model_name: eng.gguf.model_name().to_string(),
                            arch: eng.gguf.arch().to_string(),
                            summary,
                            gpu_name: cuda_ctx.info.name.clone(),
                            sm: format!("sm_{}{}", cuda_ctx.info.sm_major, cuda_ctx.info.sm_minor),
                            vram_used_mb,
                            vram_free_mb,
                            vram_total_mb,
                            rss_mb: probe_mb(try_current_rss_bytes()),
                            ram_cap_mb: opts.ram_cap_mb,
                            max_ctx: opts.max_ctx,
                            kv_quant: opts.kv_quant,
                            unbuffered: opts.direct_io,
                            is_hybrid,
                        };
                        emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("Loaded {} in {elapsed_s:.2}s", info.model_name)));
                        engine = Some(eng);
                        emit(ev_tx, egui_ctx, WorkerEvent::ModelLoaded { info, elapsed_s });
                    }
                    Err(e) => {
                        emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("Load failed: {e}")));
                        emit(ev_tx, egui_ctx, WorkerEvent::ModelError(e));
                    }
                }
            }
            WorkerCmd::Generate {
                messages,
                raw_prompt,
                use_chat_template,
                n_predict,
                sampler,
            } => {
                let Some(ref mut eng) = engine else {
                    emit(ev_tx, egui_ctx, WorkerEvent::GenError("No model is currently loaded.".into()));
                    continue;
                };
                cancel.store(false, Ordering::Relaxed);
                emit(ev_tx, egui_ctx, WorkerEvent::GenStarted);
                emit(ev_tx, egui_ctx, WorkerEvent::Status("Generating...".into()));

                let prompt = if use_chat_template {
                    eng.tokenizer.format_chat(&messages)
                } else {
                    raw_prompt.unwrap_or_else(|| messages.last().map(|m| m.content.clone()).unwrap_or_default())
                };
                let toks = eng.tokenizer.encode(&prompt, true);
                let t0 = Instant::now();
                let mut last_repaint = Instant::now();
                let mut count = 0usize;
                let mut was_cancelled = false;

                let res = eng.generate(&toks, n_predict, sampler, |piece, _| {
                    count += 1;
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    // Push every token immediately, but throttle OpenGL repaints to ~16 Hz so
                    // GUI redraws don't fight CUDA GEMVs for RTX 5070 GDDR7 bandwidth.
                    let _ = ev_tx.send(WorkerEvent::GenToken {
                        piece: piece.to_string(),
                        elapsed_ms,
                        tok_count: count,
                    });
                    if count == 1 || last_repaint.elapsed() >= Duration::from_millis(60) {
                        egui_ctx.request_repaint();
                        last_repaint = Instant::now();
                    }
                    if cancel.load(Ordering::Relaxed) {
                        was_cancelled = true;
                        false
                    } else {
                        true
                    }
                });

                match res {
                    Ok((_, stats)) => {
                        emit(
                            ev_tx,
                            egui_ctx,
                            WorkerEvent::Status(format!(
                                "Done — {:.2} tok/s decode | RSS {:.1} MiB",
                                stats.decode_tok_s, stats.rss_mb
                            )),
                        );
                        last_stats = Some(stats.clone());
                        emit(
                            ev_tx,
                            egui_ctx,
                            WorkerEvent::GenDone {
                                stats,
                                cancelled: was_cancelled,
                            },
                        );
                    }
                    Err(e) => {
                        emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("Generation error: {e}")));
                        emit(ev_tx, egui_ctx, WorkerEvent::GenError(e));
                    }
                }
            }
            WorkerCmd::StartServer { host, port } => {
                if engine.is_none() {
                    emit(
                        ev_tx,
                        egui_ctx,
                        WorkerEvent::ServerState {
                            running: false,
                            addr: String::new(),
                            requests: 0,
                            last_log: None,
                            error: Some("Load a model before starting the server.".into()),
                        },
                    );
                    continue;
                }
                let addr = format!("{host}:{port}");
                match TcpListener::bind(&addr) {
                    Ok(listener) => {
                        let _ = listener.set_nonblocking(true);
                        emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("API server live at http://{addr}")));
                        emit(
                            ev_tx,
                            egui_ctx,
                            WorkerEvent::ServerState {
                                running: true,
                                addr: addr.clone(),
                                requests: 0,
                                last_log: Some(format!("Listening on http://{addr}")),
                                error: None,
                            },
                        );
                        server = Some((listener, addr, 0));
                    }
                    Err(e) => {
                        emit(
                            ev_tx,
                            egui_ctx,
                            WorkerEvent::ServerState {
                                running: false,
                                addr: String::new(),
                                requests: 0,
                                last_log: None,
                                error: Some(format!("Bind {addr} failed: {e}")),
                            },
                        );
                    }
                }
            }
            WorkerCmd::StopServer => {
                server = None;
                emit(ev_tx, egui_ctx, WorkerEvent::Status("API server stopped.".into()));
                emit(
                    ev_tx,
                    egui_ctx,
                    WorkerEvent::ServerState {
                        running: false,
                        addr: String::new(),
                        requests: 0,
                        last_log: Some("Server stopped.".into()),
                        error: None,
                    },
                );
            }
            WorkerCmd::RunDoctor { .. } => {
                emit(ev_tx, egui_ctx, WorkerEvent::Status("Running hardware doctor...".into()));
                let rep = run_doctor(&cuda_ctx, jit_ms);
                emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("Doctor OK — {} ({})", rep.gpu_name, rep.sm)));
                emit(ev_tx, egui_ctx, WorkerEvent::DoctorDone(Ok(rep)));
            }
            WorkerCmd::RunOracles { .. } => {
                emit(ev_tx, egui_ctx, WorkerEvent::Status("Verifying clean-room PTX kernel oracles...".into()));
                let res = run_kernel_oracles(&cuda_ctx, &kernels, |r| {
                    emit(ev_tx, egui_ctx, WorkerEvent::OracleProgress(r));
                });
                match &res {
                    Ok(v) => {
                        let passed = v.iter().filter(|r| r.passed).count();
                        emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("Oracles complete: {passed}/{} passed", v.len())));
                    }
                    Err(e) => emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("Oracle error: {e}"))),
                }
                emit(ev_tx, egui_ctx, WorkerEvent::OraclesDone(res));
            }
            WorkerCmd::RunBench { nvme_file, .. } => {
                emit(ev_tx, egui_ctx, WorkerEvent::Status("Running GDDR7, PCIe H2D, GEMV & NVMe benchmarks...".into()));
                let res = run_bench(&cuda_ctx, &kernels, nvme_file.as_deref());
                match &res {
                    Ok(b) => emit(
                        ev_tx,
                        egui_ctx,
                        WorkerEvent::Status(format!("Bench done — GDDR7 {:.1} GB/s | PCIe {:.2} GB/s", b.gpu.vram_bw_gbs, b.gpu.pcie_h2d_gbs)),
                    ),
                    Err(e) => emit(ev_tx, egui_ctx, WorkerEvent::Status(format!("Bench error: {e}"))),
                }
                emit(ev_tx, egui_ctx, WorkerEvent::BenchDone(res));
            }
        }
    }
}

fn is_streaming_summary(summary: &str) -> bool {
    if !summary.contains("experts in VRAM") {
        return false;
    }
    if let Some(idx) = summary.find(" experts in VRAM") {
        let head = &summary[..idx];
        if let Some(tok) = head.split_whitespace().last() {
            if let Some((a, b)) = tok.split_once('/') {
                if let (Ok(loaded), Ok(total)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    return loaded < total;
                }
            }
        }
    }
    false
}

fn dispatch_cuda_init_err(cmd: WorkerCmd, err: &str, tx: &Sender<WorkerEvent>, ctx: &egui::Context) {
    emit(tx, ctx, WorkerEvent::Status(format!("CUDA error: {err}")));
    match cmd {
        WorkerCmd::LoadModel { .. } => emit(tx, ctx, WorkerEvent::ModelError(err.to_string())),
        WorkerCmd::RunDoctor { .. } => emit(tx, ctx, WorkerEvent::DoctorDone(Err(err.to_string()))),
        WorkerCmd::RunOracles { .. } => emit(tx, ctx, WorkerEvent::OraclesDone(Err(err.to_string()))),
        WorkerCmd::RunBench { .. } => emit(tx, ctx, WorkerEvent::BenchDone(Err(err.to_string()))),
        _ => {}
    }
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, String), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    reader.read_line(&mut req_line).map_err(|e| e.to_string())?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len.min(16 * 1024 * 1024)];
    if !body.is_empty() {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    Ok((method, path, String::from_utf8_lossy(&body).into_owned()))
}

fn send_json(stream: &mut TcpStream, status: &str, v: &Value) {
    let body = serde_json::to_string(v).unwrap_or_else(|_| "{}".into());
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn handle_http_conn(
    stream: &mut TcpStream,
    engine: &mut Engine,
    last_stats: &mut Option<GenStats>,
    req_count: &mut u64,
) -> Option<String> {
    let Ok((method, path, body)) = read_http_request(stream) else {
        return None;
    };
    *req_count += 1;

    if method == "OPTIONS" {
        let _ = stream.write_all(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
        return Some("OPTIONS (CORS preflight)".into());
    }
    if method == "GET" && path == "/health" {
        send_json(stream, "200 OK", &json!({ "status": "ok", "engine": "llm-maxxer", "tagline": "Big models. Tiny RAM. Pure Rust." }));
        return Some("GET /health -> 200".into());
    }
    if method == "GET" && path == "/stats" {
        send_json(
            stream,
            "200 OK",
            &json!({
                "rss_mb": probe_mb(try_current_rss_bytes()),
                "peak_rss_mb": probe_mb(try_peak_rss_bytes()),
                "last_gen": last_stats
            }),
        );
        return Some("GET /stats -> 200".into());
    }
    if method == "GET" && path == "/v1/models" {
        send_json(
            stream,
            "200 OK",
            &json!({
                "object": "list",
                "data": [{ "id": engine.gguf.model_name(), "object": "model", "owned_by": "local" }]
            }),
        );
        return Some("GET /v1/models -> 200".into());
    }
    if method == "POST" && path == "/v1/chat/completions" {
        let parsed: Value = match serde_json::from_str(&body) {
            Ok(v) => v,
            Err(e) => {
                send_json(stream, "400 Bad Request", &json!({ "error": e.to_string() }));
                return Some("POST /v1/chat/completions -> 400".into());
            }
        };
        let max_tokens = parsed.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
        let temp = parsed.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let is_stream = parsed.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        let mut msgs = Vec::new();
        if let Some(arr) = parsed.get("messages").and_then(|v| v.as_array()) {
            for m in arr {
                let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
                msgs.push(ChatMessage { role, content });
            }
        }
        let prompt = engine.tokenizer.format_chat(&msgs);
        let toks = engine.tokenizer.encode(&prompt, true);
        let scfg = SamplerConfig {
            temperature: temp,
            repeat_penalty: 1.0,
            ..Default::default()
        };

        if is_stream {
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
            let model_id = engine.gguf.model_name().to_string();
            let res = engine.generate(&toks, max_tokens, scfg, |piece, _| {
                let chunk = json!({
                    "id": "chatcmpl-lmx",
                    "object": "chat.completion.chunk",
                    "model": model_id,
                    "choices": [{ "index": 0, "delta": { "content": piece }, "finish_reason": null }]
                });
                let line = format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap_or_default());
                stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
            });
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
            if let Ok((_, st)) = res {
                let msg = format!("POST /v1/chat/completions (SSE) -> {} tok @ {:.1} tok/s", st.generated_tokens, st.decode_tok_s);
                *last_stats = Some(st);
                return Some(msg);
            }
            return Some("POST /v1/chat/completions (SSE) -> error".into());
        } else {
            match engine.generate(&toks, max_tokens, scfg, |_, _| true) {
                Ok((text, st)) => {
                    let msg = format!("POST /v1/chat/completions -> {} tok @ {:.1} tok/s", st.generated_tokens, st.decode_tok_s);
                    let resp = json!({
                        "id": "chatcmpl-lmx",
                        "object": "chat.completion",
                        "model": engine.gguf.model_name(),
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": text },
                            "finish_reason": "stop"
                        }],
                        "usage": {
                            "prompt_tokens": st.prompt_tokens,
                            "completion_tokens": st.generated_tokens,
                            "total_tokens": st.prompt_tokens + st.generated_tokens
                        },
                        "lmx_stats": st
                    });
                    *last_stats = Some(st);
                    send_json(stream, "200 OK", &resp);
                    return Some(msg);
                }
                Err(e) => {
                    send_json(stream, "500 Internal Server Error", &json!({ "error": e }));
                    return Some(format!("POST /v1/chat/completions -> 500 ({e})"));
                }
            }
        }
    }
    send_json(stream, "404 Not Found", &json!({ "error": "not found" }));
    Some(format!("{method} {path} -> 404"))
}
