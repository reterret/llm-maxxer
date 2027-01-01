//! LLM Maxxer Desktop — Flagship pure-Rust native GUI (`eframe`/`egui` + native OS fonts).
//! Big models. Tiny RAM. Pure Rust.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(test)]
mod bench_ui;
use lmx_gui::{code, markdown, theme};
mod diagnostics;
mod storage;
mod util;
mod views;
mod worker;

use crate::code::{lang_display_name, lang_extension, CodeBlock};
use crate::diagnostics::{DoctorReport, GuiBenchReport, OracleResult};
use crate::markdown::MsgView;
use crate::storage::{
    chat_to_markdown, derive_chat_title, load_saved_chats, new_chat_id, now_unix_secs, ChatSaver,
    SavedChat, SavedMessage, SavedMsgStats,
};
use crate::theme::{apply_theme, enable_dark_titlebar, make_window_icon, CANVAS_BG};
use crate::util::{discover_local_models, DiscoveredModel, InspectReport, UniversalThinkSplitter};
use crate::worker::{LoadedModelInfo, WorkerCmd, WorkerEvent, WorkerHandle};
use eframe::egui::{self, text::LayoutJob, Margin};
use lmx_core::planner::{MemoryTierPlan, TierConfig};
use lmx_core::KvQuant;
use lmx_io::ChatMessage;
use lmx_models::{GenStats, RunOptions, SamplerConfig};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Chat,
    Models,
    Server,
    Diagnostics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MsgRole {
    User,
    Assistant,
}

impl MsgRole {
    fn as_str(self) -> &'static str {
        match self {
            MsgRole::User => "user",
            MsgRole::Assistant => "assistant",
        }
    }
}

struct UiMessage {
    role: MsgRole,
    content: String,
    reasoning: String,
    show_reasoning: bool,
    stats: Option<SavedMsgStats>,
    cancelled: bool,
    /// Parsed and laid-out form of `content`.
    view: MsgView,
}

impl UiMessage {
    fn new(role: MsgRole, content: String) -> Self {
        Self {
            role,
            content,
            reasoning: String::new(),
            show_reasoning: role == MsgRole::Assistant,
            stats: None,
            cancelled: false,
            view: MsgView::default(),
        }
    }

    fn to_saved(&self) -> SavedMessage {
        SavedMessage {
            role: self.role.as_str().into(),
            content: self.content.clone(),
            reasoning: self.reasoning.clone(),
            show_reasoning: self.show_reasoning,
            cancelled: self.cancelled,
            stats: self.stats.clone(),
        }
    }
}

/// Highlighted Canvas text, kept until the code or language changes.
struct CanvasJob {
    code: String,
    lang: String,
    numbers: String,
    job: LayoutJob,
}

/// Result of the background search for models.
struct ScanResult {
    models: Vec<DiscoveredModel>,
    reports: HashMap<PathBuf, InspectReport>,
    /// Total memory of the selected GPU, when CUDA could be queried.
    vram_total: Option<u64>,
}

/// The open command palette.
#[derive(Default)]
struct Palette {
    query: String,
    selected: usize,
}

struct LmxApp {
    worker: WorkerHandle,
    tab: Tab,
    show_chats: bool,
    chat_filter: String,
    palette: Option<Palette>,
    gpu_total: Option<u64>,
    show_inspector: bool,
    inspector_tab: usize,
    show_canvas: bool,
    dark_caption_applied: bool,

    // Settings / RunOptions
    device: i32,
    vram_budget_mb: u64,
    ram_cap_mb: u64,
    max_ctx: usize,
    ctx_user_override: bool,
    kv_quant: KvQuant,
    direct_io: bool,
    use_chat_template: bool,
    n_predict: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repeat_penalty: f32,

    // Model state
    discovered: Vec<DiscoveredModel>,
    reports: HashMap<PathBuf, InspectReport>,
    scan_rx: Option<Receiver<ScanResult>>,
    scanning: bool,
    selected_path: Option<PathBuf>,
    inspect: Option<InspectReport>,
    inspect_error: Option<String>,
    loaded: Option<LoadedModelInfo>,
    loading: bool,
    status_line: String,
    last_error: Option<String>,
    dismissed_vram_warn_ctx: Option<usize>,

    // Chat state
    messages: Vec<UiMessage>,
    composer: String,
    /// Send the composer text as soon as the model finishes loading.
    send_when_loaded: bool,
    generating: bool,
    splitter: UniversalThinkSplitter,
    tok_spark: Vec<f32>,
    live_tok_s: f32,
    live_tok_count: usize,
    live_stats: Option<GenStats>,

    // Saved chats state
    saved_chats: Vec<SavedChat>,
    saver: ChatSaver,
    active_chat_id: Option<String>,
    chat_seq: u64,
    renaming_chat_id: Option<String>,
    rename_buf: String,

    // Canvas state
    canvas_title: String,
    canvas_lang: String,
    canvas_code: String,
    canvas_edit_mode: bool,
    canvas_auto_detect: bool,
    canvas_source: Option<(usize, usize)>, // (msg_idx, block_idx)
    canvas_job: Option<CanvasJob>,
    copied_tag: Option<(String, Instant)>,
    toast: Option<(String, Instant)>,

    // Server state
    srv_host: String,
    srv_port: u16,
    srv_running: bool,
    srv_addr: String,
    srv_requests: u64,
    srv_logs: Vec<String>,
    srv_error: Option<String>,

    // Diagnostics state
    diag_busy: bool,
    doctor: Option<DoctorReport>,
    doctor_err: Option<String>,
    oracles: Vec<OracleResult>,
    oracles_err: Option<String>,
    bench: Option<GuiBenchReport>,
    bench_err: Option<String>,

    rss_mb: Option<f64>,
    rss_sampled: Instant,
}

impl LmxApp {
    fn with_ctx(ctx: &egui::Context) -> Self {
        apply_theme(ctx);
        let saved_chats = load_saved_chats();
        let mut app = Self {
            worker: WorkerHandle::spawn(ctx.clone()),
            tab: Tab::Chat,
            show_chats: true,
            chat_filter: String::new(),
            palette: None,
            gpu_total: None,
            show_inspector: true,
            inspector_tab: 0,
            show_canvas: false,
            dark_caption_applied: false,
            device: 0,
            vram_budget_mb: 0,
            ram_cap_mb: 512,
            max_ctx: 2048,
            ctx_user_override: false,
            kv_quant: KvQuant::F16,
            direct_io: true,
            use_chat_template: true,
            n_predict: 256,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            discovered: Vec::new(),
            reports: HashMap::new(),
            scan_rx: None,
            scanning: false,
            selected_path: None,
            inspect: None,
            inspect_error: None,
            loaded: None,
            loading: false,
            status_line: "Ready".into(),
            last_error: None,
            dismissed_vram_warn_ctx: None,
            messages: Vec::new(),
            composer: String::new(),
            send_when_loaded: false,
            generating: false,
            splitter: UniversalThinkSplitter::default(),
            tok_spark: Vec::new(),
            live_tok_s: 0.0,
            live_tok_count: 0,
            live_stats: None,
            saved_chats,
            saver: ChatSaver::spawn(ctx.clone()),
            active_chat_id: None,
            chat_seq: 1,
            renaming_chat_id: None,
            rename_buf: String::new(),
            canvas_title: "Scratchpad".into(),
            canvas_lang: "rust".into(),
            canvas_code: String::new(),
            canvas_edit_mode: false,
            canvas_auto_detect: true,
            canvas_source: None,
            canvas_job: None,
            copied_tag: None,
            toast: None,
            srv_host: "127.0.0.1".into(),
            srv_port: 8080,
            srv_running: false,
            srv_addr: String::new(),
            srv_requests: 0,
            srv_logs: Vec::new(),
            srv_error: None,
            diag_busy: false,
            doctor: None,
            doctor_err: None,
            oracles: Vec::new(),
            oracles_err: None,
            bench: None,
            bench_err: None,
            rss_mb: lmx_core::planner::try_current_rss_bytes().ok().map(|bytes| bytes as f64 / (1024.0 * 1024.0)),
            rss_sampled: Instant::now(),
        };
        app.start_scan(ctx);
        app
    }

    /// Looks for models and reads their headers without holding up the window.
    fn start_scan(&mut self, ctx: &egui::Context) {
        if self.scanning {
            return;
        }
        let (tx, rx) = channel();
        self.scan_rx = Some(rx);
        self.scanning = true;
        let ctx = ctx.clone();
        let device = self.device;
        std::thread::spawn(move || {
            let models = discover_local_models();
            let reports = std::thread::scope(|s| {
                let jobs: Vec<_> = models.iter().map(|m| s.spawn(|| InspectReport::load(&m.path).ok())).collect();
                jobs.into_iter().filter_map(|j| j.join().ok().flatten()).map(|r| (r.path.clone(), r)).collect()
            });
            let vram_total = lmx_cuda::CudaContext::new(device).ok().and_then(|c| c.try_mem_info().ok()).map(|m| m.1);
            let _ = tx.send(ScanResult { models, reports, vram_total });
            ctx.request_repaint();
        });
    }

    fn drain_scan(&mut self) {
        let Some(rx) = &self.scan_rx else { return };
        match rx.try_recv() {
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => {}
            Ok(scan) => {
                self.discovered = scan.models;
                self.reports = scan.reports;
                self.gpu_total = scan.vram_total.or(self.gpu_total);
                if self.selected_path.is_none() {
                    if let Some(m) = self.discovered.first() {
                        self.inspect_path(m.path.clone());
                    }
                }
            }
        }
        self.scan_rx = None;
        self.scanning = false;
    }

    fn drain_events(&mut self) {
        while let Some(ev) = self.worker.try_recv() {
            match ev {
                WorkerEvent::Status(s) => self.status_line = s,
                WorkerEvent::ModelLoaded { info, elapsed_s } => {
                    self.loading = false;
                    self.last_error = None;
                    self.dismissed_vram_warn_ctx = None;
                    self.selected_path = Some(info.path.clone());
                    self.loaded = Some(info);
                    self.status_line = format!("Loaded in {elapsed_s:.2}s");
                    if std::mem::take(&mut self.send_when_loaded) {
                        self.send_prompt(self.composer.clone());
                    }
                }
                WorkerEvent::ModelUnloaded => {
                    self.loading = false;
                    self.generating = false;
                    self.loaded = None;
                    self.live_stats = None;
                    self.live_tok_s = 0.0;
                    self.live_tok_count = 0;
                    self.dismissed_vram_warn_ctx = None;
                }
                WorkerEvent::ModelError(e) => {
                    self.loading = false;
                    self.send_when_loaded = false;
                    self.last_error = Some(e);
                }
                WorkerEvent::GenStarted => {
                    self.generating = true;
                    self.splitter = UniversalThinkSplitter::default();
                    self.tok_spark.clear();
                    self.live_tok_s = 0.0;
                    self.live_tok_count = 0;
                    self.messages.push(UiMessage::new(MsgRole::Assistant, String::new()));
                }
                WorkerEvent::GenToken { piece, elapsed_ms, tok_count } => {
                    let (r, a) = self.splitter.push(&piece);
                    if let Some(last) = self.messages.last_mut() {
                        last.reasoning.push_str(&r);
                        last.content.push_str(&a);
                    }
                    self.live_tok_count = tok_count;
                    if tok_count > 1 && elapsed_ms > 1.0 {
                        let tps = ((tok_count - 1) as f64 / (elapsed_ms / 1000.0)) as f32;
                        self.live_tok_s = tps;
                        if self.tok_spark.len() >= 80 {
                            self.tok_spark.remove(0);
                        }
                        self.tok_spark.push(tps);
                    }
                }
                WorkerEvent::GenDone { stats, cancelled } => {
                    self.generating = false;
                    let (r, a) = self.splitter.finish();
                    if let Some(last) = self.messages.last_mut() {
                        last.reasoning.push_str(&r);
                        last.content.push_str(&a);
                        last.stats = Some(SavedMsgStats {
                            decode_tok_s: stats.decode_tok_s,
                            generated_tokens: stats.generated_tokens,
                            rss_mb: stats.rss_mb,
                        });
                        last.cancelled = cancelled;
                        if !last.reasoning.is_empty() && !last.content.is_empty() {
                            last.show_reasoning = false;
                        }
                    }
                    if let Some(ref mut info) = self.loaded {
                        info.vram_used_mb = Some(stats.vram_used_mb);
                        info.vram_total_mb = Some(stats.vram_total_mb);
                        info.vram_free_mb = Some((stats.vram_total_mb - stats.vram_used_mb).max(0.0));
                        info.rss_mb = Some(stats.rss_mb);
                    }
                    self.live_tok_s = stats.decode_tok_s as f32;
                    self.live_tok_count = stats.generated_tokens;
                    self.live_stats = Some(stats);
                    self.sync_active_chat_to_disk();
                }
                WorkerEvent::GenError(e) => {
                    self.generating = false;
                    self.last_error = Some(e);
                    self.sync_active_chat_to_disk();
                }
                WorkerEvent::ServerState { running, addr, requests, last_log, error } => {
                    self.srv_running = running;
                    self.srv_addr = addr;
                    self.srv_requests = requests;
                    self.srv_error = error;
                    if let Some(line) = last_log {
                        self.srv_logs.push(line);
                        if self.srv_logs.len() > 200 {
                            self.srv_logs.remove(0);
                        }
                    }
                }
                WorkerEvent::DoctorDone(res) => {
                    self.diag_busy = false;
                    match res {
                        Ok(d) => {
                            self.doctor = Some(d);
                            self.doctor_err = None;
                        }
                        Err(e) => self.doctor_err = Some(e),
                    }
                }
                WorkerEvent::OracleProgress(r) => self.oracles.push(r),
                WorkerEvent::OraclesDone(res) => {
                    self.diag_busy = false;
                    self.oracles_err = res.err();
                }
                WorkerEvent::BenchDone(res) => {
                    self.diag_busy = false;
                    match res {
                        Ok(b) => {
                            self.bench = Some(b);
                            self.bench_err = None;
                        }
                        Err(e) => self.bench_err = Some(e),
                    }
                }
            }
        }
    }

    /// The VRAM budget the engine will use, resolving "0 = automatic".
    fn vram_budget_bytes(&self) -> u64 {
        const UNKNOWN_GPU: u64 = 12 << 30;
        lmx_models::resolve_vram_budget_mb(self.vram_budget_mb, self.gpu_total.unwrap_or(UNKNOWN_GPU)) << 20
    }

    /// Byte-tier placement of a checkpoint under the current settings.
    fn tier_plan(&self, rep: &InspectReport, ctx_len: usize) -> MemoryTierPlan {
        MemoryTierPlan::compute(
            rep.gpu_trunk_bytes(),
            rep.expert_total_bytes,
            rep.expert_slot_bytes,
            rep.total_experts,
            TierConfig {
                vram_budget_bytes: self.vram_budget_bytes(),
                ram_cap_bytes: self.ram_cap_mb << 20,
                kv_reserve_bytes: rep.kv_bytes_for_ctx(ctx_len, self.kv_quant),
                workspace_reserve_bytes: 220 << 20,
            },
        )
    }

    fn inspect_path(&mut self, path: PathBuf) {
        self.selected_path = Some(path.clone());
        let report = match self.reports.get(&path) {
            Some(r) => Ok(r.clone()),
            None => InspectReport::load(&path),
        };
        match report {
            Ok(r) => {
                if !self.ctx_user_override {
                    self.max_ctx = r.recommended_ctx_for(self.kv_quant);
                }
                self.inspect = Some(r);
                self.inspect_error = None;
            }
            Err(e) => {
                self.inspect = None;
                self.inspect_error = Some(e);
            }
        }
    }

    fn browse_gguf(&mut self) -> Option<PathBuf> {
        let picked = rfd::FileDialog::new()
            .set_title("Open a GGUF model")
            .add_filter("GGUF Models", &["gguf"])
            .pick_file();
        if let Some(ref p) = picked {
            self.inspect_path(p.clone());
        }
        picked
    }

    fn load_model(&mut self, path: PathBuf) {
        if self.loading || self.generating {
            return;
        }
        self.loading = true;
        self.last_error = None;
        self.inspect_path(path.clone());
        self.worker.send(WorkerCmd::LoadModel {
            device: self.device,
            path,
            opts: RunOptions {
                max_ctx: self.max_ctx,
                vram_budget_mb: self.vram_budget_mb,
                ram_cap_mb: self.ram_cap_mb,
                direct_io: self.direct_io,
                kv_quant: self.kv_quant,
                speculative: true,
            },
        });
    }

    /// Sends the text, loading the selected model first when none is ready.
    fn submit_prompt(&mut self, text: String) {
        if text.trim().is_empty() || self.generating {
            return;
        }
        if self.loading {
            self.send_when_loaded = true;
        } else if self.loaded.is_some() {
            self.send_prompt(text);
        } else if let Some(path) = self.selected_path.clone() {
            self.send_when_loaded = true;
            self.load_model(path);
        } else {
            self.last_error = Some("Choose a model first.".into());
        }
    }

    fn send_prompt(&mut self, text: String) {
        let trimmed = text.trim();
        if trimmed.is_empty() || self.generating || self.loading {
            return;
        }
        // Set here, not on `GenStarted`, so a second send cannot slip in before the worker answers.
        self.generating = true;
        self.last_error = None;
        self.messages.push(UiMessage::new(MsgRole::User, trimmed.to_string()));
        if self.active_chat_id.is_none() {
            self.chat_seq = self.chat_seq.wrapping_add(1);
            let now = now_unix_secs();
            let id = new_chat_id(self.chat_seq);
            let title = derive_chat_title(trimmed);
            let model_name = self.loaded.as_ref().map(|i| i.model_name.clone()).unwrap_or_default();
            self.saved_chats.insert(
                0,
                SavedChat {
                    id: id.clone(),
                    title,
                    model_name,
                    created_at: now,
                    updated_at: now,
                    messages: Vec::new(),
                },
            );
            self.active_chat_id = Some(id);
        }
        self.sync_active_chat_to_disk();
        let chat_msgs: Vec<ChatMessage> = self
            .messages
            .iter()
            .map(|m| ChatMessage { role: m.role.as_str().into(), content: m.content.clone() })
            .collect();
        self.worker.reset_cancel();
        self.worker.send(WorkerCmd::Generate {
            messages: chat_msgs,
            raw_prompt: Some(trimmed.to_string()),
            use_chat_template: self.use_chat_template,
            n_predict: self.n_predict,
            sampler: SamplerConfig {
                temperature: self.temperature,
                top_k: self.top_k,
                top_p: self.top_p,
                repeat_penalty: self.repeat_penalty,
                ..Default::default()
            },
        });
        self.composer.clear();
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    fn copy_with_feedback(&mut self, ctx: &egui::Context, tag: String, text: String) {
        ctx.copy_text(text);
        self.copied_tag = Some((tag, Instant::now()));
    }

    fn is_copied(&self, tag: &str) -> bool {
        self.copied_tag
            .as_ref()
            .is_some_and(|(t, at)| t == tag && at.elapsed().as_secs_f32() < 1.6)
    }

    fn sync_active_chat_to_disk(&mut self) {
        let Some(id) = self.active_chat_id.clone() else {
            return;
        };
        if self.messages.is_empty() {
            return;
        }
        let now = now_unix_secs();
        let saved_msgs = self.messages.iter().map(UiMessage::to_saved).collect();
        let model_name = self.loaded.as_ref().map(|i| i.model_name.clone()).unwrap_or_default();
        if let Some(pos) = self.saved_chats.iter().position(|c| c.id == id) {
            let chat = &mut self.saved_chats[pos];
            chat.messages = saved_msgs;
            chat.updated_at = now;
            if chat.model_name.is_empty() && !model_name.is_empty() {
                chat.model_name = model_name;
            }
            if pos > 0 {
                let item = self.saved_chats.remove(pos);
                self.saved_chats.insert(0, item);
            }
        }
        self.saver.save(&self.saved_chats);
    }

    fn start_new_chat(&mut self) {
        if self.generating {
            return;
        }
        self.messages.clear();
        self.send_when_loaded = false;
        self.active_chat_id = None;
        self.composer.clear();
        self.tok_spark.clear();
        self.live_tok_s = 0.0;
        self.live_tok_count = 0;
        self.live_stats = None;
        self.canvas_source = None;
        self.renaming_chat_id = None;
        self.last_error = None;
        self.tab = Tab::Chat;
    }

    fn open_saved_chat(&mut self, id: &str) {
        if self.generating {
            return;
        }
        let Some(chat) = self.saved_chats.iter().find(|c| c.id == id).cloned() else {
            return;
        };
        self.messages = chat
            .messages
            .into_iter()
            .map(|m| UiMessage {
                role: if m.role == "user" { MsgRole::User } else { MsgRole::Assistant },
                content: m.content,
                reasoning: m.reasoning,
                show_reasoning: m.show_reasoning,
                stats: m.stats,
                cancelled: m.cancelled,
                view: MsgView::default(),
            })
            .collect();
        self.active_chat_id = Some(chat.id);
        self.tok_spark.clear();
        self.live_tok_s = 0.0;
        self.live_tok_count = 0;
        self.live_stats = None;
        self.canvas_source = None;
        self.last_error = None;
        self.tab = Tab::Chat;
    }

    fn delete_saved_chat(&mut self, id: &str) {
        if self.generating && self.active_chat_id.as_deref() == Some(id) {
            return;
        }
        self.saved_chats.retain(|c| c.id != id);
        if self.active_chat_id.as_deref() == Some(id) {
            self.messages.clear();
            self.active_chat_id = None;
            self.canvas_source = None;
            self.tok_spark.clear();
        }
        if self.renaming_chat_id.as_deref() == Some(id) {
            self.renaming_chat_id = None;
        }
        self.saver.save(&self.saved_chats);
        self.set_toast("Chat deleted");
    }

    fn export_active_chat_md(&mut self) {
        if self.messages.is_empty() {
            return;
        }
        let fallback_title = self
            .messages
            .iter()
            .find(|m| m.role == MsgRole::User)
            .map(|m| derive_chat_title(&m.content))
            .unwrap_or_else(|| "llm-maxxer-chat".into());
        let chat = self
            .active_chat_id
            .as_deref()
            .and_then(|id| self.saved_chats.iter().find(|c| c.id == id))
            .cloned()
            .unwrap_or_else(|| SavedChat {
                id: "export".into(),
                title: fallback_title.clone(),
                model_name: self.loaded.as_ref().map(|i| i.model_name.clone()).unwrap_or_default(),
                created_at: now_unix_secs(),
                updated_at: now_unix_secs(),
                messages: self.messages.iter().map(UiMessage::to_saved).collect(),
            });
        let safe_name = sanitize_filename(&chat.title);
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Export Chat as Markdown")
            .set_file_name(format!("{safe_name}.md"))
            .add_filter("Markdown", &["md"])
            .save_file()
        {
            match std::fs::write(&path, chat_to_markdown(&chat)) {
                Ok(_) => self.set_toast(format!(
                    "Exported {}",
                    path.file_name().and_then(|s| s.to_str()).unwrap_or("chat.md")
                )),
                Err(e) => self.last_error = Some(format!("Export failed: {e}")),
            }
        }
    }

    fn commit_rename(&mut self) {
        let Some(id) = self.renaming_chat_id.take() else { return };
        let title = self.rename_buf.trim();
        if title.is_empty() {
            return;
        }
        if let Some(chat) = self.saved_chats.iter_mut().find(|c| c.id == id) {
            chat.title = title.to_string();
            self.saver.save(&self.saved_chats);
        }
    }

    /// Code blocks in the model's replies as `(message, block, code)`.
    fn chat_code_blocks(&self) -> impl Iterator<Item = (usize, usize, &CodeBlock)> {
        self.messages
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role == MsgRole::Assistant)
            .flat_map(|(mi, m)| m.view.codes().enumerate().map(move |(bi, b)| (mi, bi, b)))
    }

    fn open_in_canvas(&mut self, msg_idx: usize, block_idx: usize, blk: CodeBlock) {
        self.canvas_title = format!("{} snippet {}", lang_display_name(&blk.lang), block_idx + 1);
        self.canvas_lang = blk.lang;
        self.canvas_code = blk.code;
        self.canvas_source = Some((msg_idx, block_idx));
        self.canvas_auto_detect = false;
        self.canvas_edit_mode = false;
        self.show_canvas = true;
    }

    fn toggle_canvas(&mut self) {
        self.show_canvas = !self.show_canvas;
        if !self.show_canvas {
            return;
        }
        if self.canvas_code.is_empty() {
            let latest = self.chat_code_blocks().last().map(|(mi, bi, b)| (mi, bi, b.clone()));
            if let Some((mi, bi, blk)) = latest {
                self.open_in_canvas(mi, bi, blk);
            }
        }
    }

    fn save_canvas_to_file(&mut self) {
        let ext = lang_extension(&self.canvas_lang);
        let base = sanitize_filename(&self.canvas_title);
        let fname = format!("{base}.{ext}");
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Save Canvas File")
            .set_file_name(&fname)
            .add_filter(lang_display_name(&self.canvas_lang), &[ext])
            .add_filter("All Files", &["*"])
            .save_file()
        {
            match std::fs::write(&path, &self.canvas_code) {
                Ok(_) => self.set_toast(format!(
                    "Saved {}",
                    path.file_name().and_then(|s| s.to_str()).unwrap_or(&fname)
                )),
                Err(e) => self.last_error = Some(format!("Save failed: {e}")),
            }
        }
    }
}

fn sanitize_filename(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        "snippet".into()
    } else {
        trimmed.chars().take(40).collect()
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let head: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

impl LmxApp {
    fn frame(&mut self, ctx: &egui::Context) {
        self.drain_events();
        self.drain_scan();
        if let Some(e) = self.saver.take_error() {
            self.last_error = Some(format!("Could not save chat history: {e}"));
        }

        self.shortcuts(ctx);
        // Side and bottom panels first; the central panel takes what is left.
        self.ui_statusbar(ctx);
        self.ui_sidebar(ctx);
        self.ui_topbar(ctx);
        self.ui_canvas(ctx);
        self.ui_inspector(ctx);
        self.ui_composer(ctx);
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(CANVAS_BG).inner_margin(Margin { left: 24, right: 24, top: 6, bottom: 0 }))
            .show(ctx, |ui| match self.tab {
                Tab::Chat => self.ui_chat(ui),
                Tab::Models => self.ui_models(ui),
                Tab::Server => self.ui_server(ui),
                Tab::Diagnostics => self.ui_diagnostics(ui),
            });
        self.ui_palette(ctx);
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        use egui::{Key, Modifiers};
        let hit = |key| ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, key));
        if hit(Key::K) {
            self.palette = self.palette.is_none().then(Palette::default);
        }
        if hit(Key::N) && !self.generating {
            self.new_chat_focused(ctx);
        }
        if hit(Key::B) {
            self.show_chats = !self.show_chats;
        }
        if hit(Key::I) {
            self.toggle_inspector(ctx);
        }
        if hit(Key::J) {
            self.tab = Tab::Chat;
            self.toggle_canvas();
        }
        for (key, tab) in [(Key::Num1, Tab::Chat), (Key::Num2, Tab::Models), (Key::Num3, Tab::Server), (Key::Num4, Tab::Diagnostics)] {
            if hit(key) {
                self.tab = tab;
            }
        }
    }

    fn new_chat_focused(&mut self, ctx: &egui::Context) {
        self.start_new_chat();
        ctx.memory_mut(|m| m.request_focus(egui::Id::new("main_composer")));
    }
}

impl eframe::App for LmxApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.dark_caption_applied {
            enable_dark_titlebar();
            self.dark_caption_applied = true;
        }
        self.frame(ctx);
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LLM Maxxer")
            .with_inner_size([1320.0, 840.0])
            .with_min_inner_size([900.0, 600.0])
            .with_icon(make_window_icon()),
        ..Default::default()
    };
    eframe::run_native("LLM Maxxer", options, Box::new(|cc| Ok(Box::new(LmxApp::with_ctx(&cc.egui_ctx)))))
}
