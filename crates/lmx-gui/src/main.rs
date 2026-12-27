//! LLM Maxxer Desktop — Flagship pure-Rust native GUI (`eframe`/`egui` + native OS fonts).
//! Big models. Tiny RAM. Pure Rust.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod code;
mod diagnostics;
mod storage;
mod theme;
mod util;
mod worker;

use crate::code::{
    detect_language, extract_code_blocks, format_code_stats, highlight_code_layout, lang_accent,
    lang_display_name, lang_extension, line_numbers_text, parse_message_segments,
    render_inline_prose, CodeBlock, Segment, SUPPORTED_LANGS,
};
use crate::diagnostics::{DoctorReport, GuiBenchReport, OracleResult};
use crate::storage::{
    chat_to_markdown, derive_chat_title, format_relative_time, load_saved_chats, new_chat_id,
    now_unix_secs, save_saved_chats, SavedChat, SavedMessage, SavedMsgStats,
};
use crate::theme::{
    accent_card, apply_theme, body_font, danger_button, draw_logo, draw_progress_bar,
    draw_sparkline, draw_tier_bar, enable_dark_titlebar, ghost_button, ghost_icon_button,
    icon_action_button, make_window_icon, mono_font, nav_row, paint_icon, primary_button,
    secondary_button, semibold, status_dot, subtle_pill, surface_card, ui_slider_f32,
    ui_slider_u64, ui_slider_usize, ui_toggle, Icon, BORDER, BORDER_HI, CANVAS_BG, CYAN,
    CYAN_BORDER, CYAN_SOFT, LIME, LIME_BORDER, LIME_INK, LIME_SOFT, RED, RED_SOFT, RUST,
    RUST_BORDER, RUST_SOFT, SIDEBAR_BG, SURFACE, SURFACE_HI, SURFACE_IN, TEXT, TEXT_DIM, TEXT_SEC,
    VIOLET,
};
use crate::util::{discover_local_models, format_ctx, DiscoveredModel, InspectReport, UniversalThinkSplitter};
use crate::worker::{LoadedModelInfo, WorkerCmd, WorkerEvent, WorkerHandle};
use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Sense, Stroke, StrokeKind, Vec2};
use lmx_core::planner::{current_rss_bytes, format_bytes, peak_rss_bytes, system_ram_bytes, MemoryTierPlan, TierConfig};
use lmx_core::KvQuant;
use lmx_io::ChatMessage;
use lmx_models::{GenStats, RunOptions, SamplerConfig};
use std::path::PathBuf;

const TAGLINE: &str = "Big models. Tiny RAM. Pure Rust.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Chat,
    Models,
    Server,
    Diagnostics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SidebarSection {
    Chats,
    Models,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MsgRole {
    User,
    Assistant,
}

struct UiMessage {
    role: MsgRole,
    content: String,
    reasoning: String,
    show_reasoning: bool,
    stats: Option<SavedMsgStats>,
    cancelled: bool,
}

struct LmxApp {
    worker: WorkerHandle,
    tab: Tab,
    sidebar_section: SidebarSection,
    show_settings: bool,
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
    model_rec_ctx: std::collections::HashMap<PathBuf, usize>,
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
    generating: bool,
    splitter: UniversalThinkSplitter,
    tok_spark: Vec<f32>,
    live_tok_s: f32,
    live_tok_count: usize,
    live_stats: Option<GenStats>,

    // Saved chats state
    saved_chats: Vec<SavedChat>,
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
    copied_tag: Option<(String, std::time::Instant)>,
    toast: Option<(String, std::time::Instant)>,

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

    sys_total_ram: u64,
    sidebar_footer_h: f32,
    frame_tick: u64,
}

impl LmxApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_theme(&cc.egui_ctx);
        let discovered = discover_local_models();
        let model_rec_ctx = compute_rec_ctx_map(&discovered);
        let selected_path = discovered.first().map(|m| m.path.clone());
        let (inspect, inspect_error) = match &selected_path {
            Some(p) => match InspectReport::load(p) {
                Ok(r) => (Some(r), None),
                Err(e) => (None, Some(e)),
            },
            None => (None, None),
        };
        let initial_ctx = inspect.as_ref().map(|r| r.recommended_ctx()).unwrap_or(2048);
        let (sys_total_ram, _) = system_ram_bytes();
        let saved_chats = load_saved_chats();
        let sidebar_section = if saved_chats.is_empty() {
            SidebarSection::Models
        } else {
            SidebarSection::Chats
        };
        let worker = WorkerHandle::spawn(cc.egui_ctx.clone());

        Self {
            worker,
            tab: Tab::Chat,
            sidebar_section,
            show_settings: true, // Keep telemetry, VRAM headroom & ctx controls immediately visible!
            show_canvas: false,
            dark_caption_applied: false,
            device: 0,
            vram_budget_mb: 10_600,
            ram_cap_mb: 512,
            max_ctx: initial_ctx,
            ctx_user_override: false,
            kv_quant: KvQuant::F16,
            direct_io: true,
            use_chat_template: true,
            n_predict: 256,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            discovered,
            model_rec_ctx,
            selected_path,
            inspect,
            inspect_error,
            loaded: None,
            loading: false,
            status_line: "Ready".into(),
            last_error: None,
            dismissed_vram_warn_ctx: None,
            messages: Vec::new(),
            composer: String::new(),
            generating: false,
            splitter: UniversalThinkSplitter::default(),
            tok_spark: Vec::new(),
            live_tok_s: 0.0,
            live_tok_count: 0,
            live_stats: None,
            saved_chats,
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
            sys_total_ram,
            sidebar_footer_h: 120.0,
            frame_tick: 0,
        }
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
                    self.last_error = Some(e);
                }
                WorkerEvent::GenStarted => {
                    self.generating = true;
                    self.splitter = UniversalThinkSplitter::default();
                    self.tok_spark.clear();
                    self.live_tok_s = 0.0;
                    self.live_tok_count = 0;
                    self.messages.push(UiMessage {
                        role: MsgRole::Assistant,
                        content: String::new(),
                        reasoning: String::new(),
                        show_reasoning: true,
                        stats: None,
                        cancelled: false,
                    });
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
                        info.vram_used_mb = stats.vram_used_mb;
                        info.vram_total_mb = stats.vram_total_mb;
                        info.vram_free_mb = (stats.vram_total_mb - stats.vram_used_mb).max(0.0);
                        info.rss_mb = stats.rss_mb;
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

    fn inspect_path(&mut self, path: PathBuf) {
        self.selected_path = Some(path.clone());
        match InspectReport::load(&path) {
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
            .set_title("Select GGUF Model Checkpoint")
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

    fn send_prompt(&mut self, text: String) {
        let trimmed = text.trim();
        if trimmed.is_empty() || self.generating || self.loading {
            return;
        }
        if self.loaded.is_none() {
            self.last_error = Some("Load a model first to start chatting.".into());
            return;
        }
        self.last_error = None;
        self.messages.push(UiMessage {
            role: MsgRole::User,
            content: trimmed.to_string(),
            reasoning: String::new(),
            show_reasoning: false,
            stats: None,
            cancelled: false,
        });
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
            .map(|m| ChatMessage {
                role: match m.role {
                    MsgRole::User => "user".into(),
                    MsgRole::Assistant => "assistant".into(),
                },
                content: m.content.clone(),
            })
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
        self.toast = Some((msg.into(), std::time::Instant::now()));
    }

    fn copy_with_feedback(&mut self, ctx: &egui::Context, tag: String, text: String) {
        ctx.copy_text(text);
        self.copied_tag = Some((tag, std::time::Instant::now()));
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
        let saved_msgs: Vec<SavedMessage> = self
            .messages
            .iter()
            .map(|m| SavedMessage {
                role: match m.role {
                    MsgRole::User => "user".into(),
                    MsgRole::Assistant => "assistant".into(),
                },
                content: m.content.clone(),
                reasoning: m.reasoning.clone(),
                show_reasoning: m.show_reasoning,
                cancelled: m.cancelled,
                stats: m.stats.clone(),
            })
            .collect();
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
        if let Err(e) = save_saved_chats(&self.saved_chats) {
            self.last_error = Some(format!("Could not save chat history: {e}"));
        }
    }

    fn start_new_chat(&mut self) {
        if self.generating {
            return;
        }
        self.sync_active_chat_to_disk();
        self.messages.clear();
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
        self.set_toast("Started new chat");
    }

    fn open_saved_chat(&mut self, id: &str) {
        if self.generating {
            return;
        }
        self.sync_active_chat_to_disk();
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
        let _ = save_saved_chats(&self.saved_chats);
        self.set_toast("Deleted saved chat");
    }

    fn export_active_chat_md(&mut self) {
        if self.messages.is_empty() {
            return;
        }
        self.sync_active_chat_to_disk();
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
                messages: self
                    .messages
                    .iter()
                    .map(|m| SavedMessage {
                        role: match m.role {
                            MsgRole::User => "user".into(),
                            MsgRole::Assistant => "assistant".into(),
                        },
                        content: m.content.clone(),
                        reasoning: m.reasoning.clone(),
                        show_reasoning: m.show_reasoning,
                        cancelled: m.cancelled,
                        stats: m.stats.clone(),
                    })
                    .collect(),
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

    fn all_chat_code_blocks(&self) -> Vec<(usize, usize, CodeBlock)> {
        let mut out = Vec::new();
        for (mi, m) in self.messages.iter().enumerate() {
            if m.role == MsgRole::Assistant {
                for (bi, b) in extract_code_blocks(&m.content).into_iter().enumerate() {
                    out.push((mi, bi, b));
                }
            }
        }
        out
    }

    fn open_in_canvas(&mut self, ctx: &egui::Context, msg_idx: usize, block_idx: usize, blk: CodeBlock) {
        self.canvas_title = format!("{} snippet #{}", lang_display_name(&blk.lang), block_idx + 1);
        self.canvas_lang = blk.lang;
        self.canvas_code = blk.code;
        self.canvas_source = Some((msg_idx, block_idx));
        self.canvas_auto_detect = false;
        self.canvas_edit_mode = false;
        self.show_canvas = true;
        if ctx.screen_rect().width() < 1520.0 {
            self.show_settings = false;
        }
    }

    fn toggle_canvas(&mut self, ctx: &egui::Context) {
        self.show_canvas = !self.show_canvas;
        if self.show_canvas {
            if ctx.screen_rect().width() < 1520.0 {
                self.show_settings = false;
            }
            // If Canvas is empty, auto-populate the latest detected code block from this chat!
            if self.canvas_code.is_empty() {
                if let Some((mi, bi, blk)) = self.all_chat_code_blocks().into_iter().last() {
                    self.canvas_title = format!("{} snippet #{}", lang_display_name(&blk.lang), bi + 1);
                    self.canvas_lang = blk.lang;
                    self.canvas_code = blk.code;
                    self.canvas_source = Some((mi, bi));
                    self.canvas_auto_detect = false;
                }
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

    /// Full-height sleek left sidebar (no topbar stretching over it!)
    fn ui_sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("lmx_sidebar")
            .resizable(false)
            .exact_width(244.0)
            .frame(
                egui::Frame::new()
                    .fill(SIDEBAR_BG)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .inner_margin(Margin::symmetric(14, 16)),
            )
            .show(ctx, |ui| {
                // Brand lockup
                ui.horizontal(|ui| {
                    draw_logo(ui, 34.0);
                    ui.add_space(2.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = -1.0;
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            ui.label(RichText::new("LLM ").font(semibold(16.0)).color(TEXT));
                            ui.label(RichText::new("Maxxer").font(semibold(16.0)).color(LIME));
                        });
                        ui.label(RichText::new("v0.1.0 · Pure Rust").font(body_font(11.0)).color(TEXT_DIM));
                    });
                });

                ui.add_space(20.0);

                // Primary navigation
                ui.spacing_mut().item_spacing.y = 3.0;
                if nav_row(ui, Icon::Chat, "Chat", self.tab == Tab::Chat).clicked() {
                    self.tab = Tab::Chat;
                }
                if nav_row(ui, Icon::Models, "Models", self.tab == Tab::Models).clicked() {
                    self.tab = Tab::Models;
                }
                if nav_row(ui, Icon::Server, "API Server", self.tab == Tab::Server).clicked() {
                    self.tab = Tab::Server;
                }
                if nav_row(ui, Icon::Diag, "Diagnostics", self.tab == Tab::Diagnostics).clicked() {
                    self.tab = Tab::Diagnostics;
                }

                ui.add_space(12.0);
                // Prominent New Chat button with vector Icon::Plus
                let new_w = ui.available_width();
                let (nr, n_resp) = ui.allocate_exact_size(Vec2::new(new_w, 32.0), if self.generating { Sense::hover() } else { Sense::click() });
                let n_bg = if self.generating {
                    SURFACE_IN
                } else if n_resp.hovered() {
                    Color32::from_rgb(33, 52, 18)
                } else {
                    LIME_SOFT
                };
                let n_fg = if self.generating { TEXT_DIM } else { LIME };
                let p = ui.painter();
                p.rect_filled(nr, CornerRadius::same(8), n_bg);
                p.rect_stroke(nr, CornerRadius::same(8), Stroke::new(1.0_f32, if self.generating { BORDER } else { LIME_BORDER }), StrokeKind::Inside);
                paint_icon(p, egui::Rect::from_min_size(egui::Pos2::new(nr.center().x - 42.0, nr.center().y - 6.5), Vec2::splat(13.0)), Icon::Plus, n_fg);
                p.text(egui::Pos2::new(nr.center().x - 23.0, nr.center().y), egui::Align2::LEFT_CENTER, "New Chat", semibold(12.4), n_fg);
                if !self.generating && n_resp.on_hover_text("Start a fresh conversation (current chat stays saved)").clicked() {
                    self.start_new_chat();
                }

                ui.add_space(14.0);
                // Clean segmented Chats | Models switcher so both lists get generous height!
                ui.horizontal(|ui| {
                    let gap = 4.0_f32;
                    let sw = ((ui.available_width() - gap) * 0.5).max(60.0);
                    ui.spacing_mut().item_spacing.x = gap;
                    for (sec, label) in [
                        (SidebarSection::Chats, format!("Chats ({})", self.saved_chats.len())),
                        (SidebarSection::Models, format!("Models ({})", self.discovered.len())),
                    ] {
                        let active = self.sidebar_section == sec;
                        if ui.add(
                            egui::Button::new(RichText::new(label).font(semibold(10.8)).color(if active { TEXT } else { TEXT_DIM }))
                                .fill(if active { SURFACE_HI } else { SURFACE_IN })
                                .stroke(Stroke::new(1.0_f32, if active { BORDER_HI } else { BORDER }))
                                .corner_radius(CornerRadius::same(7))
                                .min_size(Vec2::new(sw, 26.0)),
                        ).clicked() {
                            self.sidebar_section = sec;
                        }
                    }
                });
                ui.add_space(6.0);

                if self.sidebar_section == SidebarSection::Models {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("LOCAL CHECKPOINTS").font(semibold(9.8)).color(TEXT_DIM));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (ir, resp) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::click());
                            paint_icon(ui.painter(), ir.shrink(2.0), Icon::Refresh, if resp.hovered() { TEXT } else { TEXT_DIM });
                            if resp.on_hover_text("Rescan local GGUF folders").clicked() {
                                self.discovered = discover_local_models();
                                self.model_rec_ctx = compute_rec_ctx_map(&self.discovered);
                            }
                        });
                    });
                    ui.add_space(4.0);
                }

                // Measure footer height dynamically so sidebar lists fit cleanly above it with zero magic numbers.
                let list_h = (ui.available_height() - self.sidebar_footer_h - 10.0).max(80.0);
                match self.sidebar_section {
                    SidebarSection::Chats => {
                        let now = now_unix_secs();
                        let mut open_id: Option<String> = None;
                        let mut del_id: Option<String> = None;
                        let mut start_rename: Option<(String, String)> = None;
                        let mut commit_rename = false;
                        let mut cancel_rename = false;

                        egui::ScrollArea::vertical().id_salt("sb_chats").max_height(list_h).show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 4.0;
                            if self.saved_chats.is_empty() {
                                ui.add_space(6.0);
                                ui.label(RichText::new("No saved chats yet.\nSend a message to auto-save conversations locally.").font(body_font(11.2)).color(TEXT_DIM));
                            }
                            for c in &self.saved_chats {
                                let is_active = self.active_chat_id.as_deref() == Some(c.id.as_str());
                                let is_renaming = self.renaming_chat_id.as_deref() == Some(c.id.as_str());

                                if is_renaming {
                                    egui::Frame::new()
                                        .fill(SURFACE_HI)
                                        .stroke(Stroke::new(1.0_f32, LIME_BORDER))
                                        .corner_radius(CornerRadius::same(8))
                                        .inner_margin(Margin::symmetric(8, 6))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            let te = ui.add(
                                                egui::TextEdit::singleline(&mut self.rename_buf)
                                                    .font(body_font(12.0))
                                                    .desired_width(ui.available_width()),
                                            );
                                            te.request_focus();
                                            if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                                commit_rename = true;
                                            } else if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                                                cancel_rename = true;
                                            }
                                            ui.horizontal(|ui| {
                                                if ui.small_button("Save").clicked() {
                                                    commit_rename = true;
                                                }
                                                if ui.small_button("Cancel").clicked() {
                                                    cancel_rename = true;
                                                }
                                            });
                                        });
                                    continue;
                                }

                                let bg = if is_active { LIME_SOFT } else { Color32::TRANSPARENT };
                                let border = if is_active { LIME_BORDER } else { Color32::TRANSPARENT };
                                let resp = egui::Frame::new()
                                    .fill(bg)
                                    .stroke(Stroke::new(1.0_f32, border))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(Margin::symmetric(10, 7))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            if is_active {
                                                status_dot(ui, LIME, 6.0);
                                            }
                                            let title_lbl = truncate_chars(&c.title, if is_active { 17 } else { 20 });
                                            let t_resp = ui.add(
                                                egui::Label::new(
                                                    RichText::new(title_lbl)
                                                        .font(semibold(11.9))
                                                        .color(if is_active { LIME } else { TEXT }),
                                                )
                                                .sense(Sense::click()),
                                            );
                                            if t_resp.on_hover_text(&c.title).clicked() {
                                                open_id = Some(c.id.clone());
                                            }
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                ui.spacing_mut().item_spacing.x = 2.0;
                                                let (dr, d_resp) = ui.allocate_exact_size(Vec2::splat(17.0), Sense::click());
                                                paint_icon(ui.painter(), dr.shrink(2.0), Icon::Trash, if d_resp.hovered() { RED } else { TEXT_DIM });
                                                if d_resp.on_hover_text("Delete chat").clicked() {
                                                    del_id = Some(c.id.clone());
                                                }
                                                let (er, e_resp) = ui.allocate_exact_size(Vec2::splat(17.0), Sense::click());
                                                paint_icon(ui.painter(), er.shrink(2.0), Icon::Edit, if e_resp.hovered() { TEXT } else { TEXT_DIM });
                                                if e_resp.on_hover_text("Rename chat").clicked() {
                                                    start_rename = Some((c.id.clone(), c.title.clone()));
                                                }
                                            });
                                        });
                                        let meta = format!(
                                            "{} msg · {}",
                                            c.messages.len(),
                                            format_relative_time(c.updated_at, now)
                                        );
                                        let m_resp = ui.add(
                                            egui::Label::new(RichText::new(meta).font(body_font(10.2)).color(TEXT_DIM))
                                                .sense(Sense::click()),
                                        );
                                        if m_resp.clicked() {
                                            open_id = Some(c.id.clone());
                                        }
                                    })
                                    .response;
                                if resp.hovered() && !is_active {
                                    ui.painter().rect_stroke(resp.rect, CornerRadius::same(8), Stroke::new(1.0_f32, BORDER), StrokeKind::Inside);
                                }
                            }
                        });

                        if commit_rename {
                            if let Some(id) = self.renaming_chat_id.take() {
                                let new_t = self.rename_buf.trim().to_string();
                                if !new_t.is_empty() {
                                    if let Some(c) = self.saved_chats.iter_mut().find(|x| x.id == id) {
                                        c.title = new_t;
                                        let _ = save_saved_chats(&self.saved_chats);
                                    }
                                }
                            }
                        } else if cancel_rename {
                            self.renaming_chat_id = None;
                        }
                        if let Some((id, cur)) = start_rename {
                            self.renaming_chat_id = Some(id);
                            self.rename_buf = cur;
                        }
                        if let Some(id) = del_id {
                            self.delete_saved_chat(&id);
                        } else if let Some(id) = open_id {
                            self.open_saved_chat(&id);
                        }
                    }
                    SidebarSection::Models => {
                        egui::ScrollArea::vertical().id_salt("sb_models").max_height(list_h).show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 4.0;
                            let mut pick: Option<PathBuf> = None;
                            for m in &self.discovered {
                                let is_loaded = self.loaded.as_ref().map(|l| l.path == m.path).unwrap_or(false);
                                let is_sel = self.selected_path.as_ref().map(|p| p == &m.path).unwrap_or(false);
                                let w = ui.available_width();
                                let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 42.0), Sense::click());
                                let bg = if is_loaded {
                                    LIME_SOFT
                                } else if is_sel {
                                    SURFACE
                                } else if resp.hovered() {
                                    Color32::from_rgb(17, 21, 29)
                                } else {
                                    Color32::TRANSPARENT
                                };
                                let stroke = if is_loaded {
                                    Stroke::new(1.0_f32, LIME_BORDER)
                                } else {
                                    Stroke::NONE
                                };
                                let p = ui.painter();
                                p.rect_filled(rect, CornerRadius::same(8), bg);
                                if stroke != Stroke::NONE {
                                    p.rect_stroke(rect, CornerRadius::same(8), stroke, StrokeKind::Inside);
                                }
                                if is_loaded {
                                    p.circle_filled(egui::Pos2::new(rect.min.x + 11.0, rect.min.y + 15.0), 3.0, LIME);
                                }
                                let tx = if is_loaded { rect.min.x + 20.0 } else { rect.min.x + 10.0 };
                                let short = truncate_chars(&m.display_name, if is_loaded { 23 } else { 27 });
                                p.text(
                                    egui::Pos2::new(tx, rect.min.y + 15.0),
                                    egui::Align2::LEFT_CENTER,
                                    short,
                                    semibold(12.0),
                                    if is_loaded { LIME } else { TEXT },
                                );
                                p.text(
                                    egui::Pos2::new(tx, rect.min.y + 30.0),
                                    egui::Align2::LEFT_CENTER,
                                    format!("{} · {}", format_bytes(m.size_bytes), m.source),
                                    body_font(10.5),
                                    TEXT_DIM,
                                );
                                if resp.clicked() {
                                    pick = Some(m.path.clone());
                                }
                            }
                            if let Some(path) = pick {
                                self.inspect_path(path);
                                self.tab = Tab::Models;
                            }
                            if self.discovered.is_empty() {
                                ui.label(RichText::new("No models found yet.\nClick Open GGUF to add one.").font(body_font(11.5)).color(TEXT_DIM));
                            }
                        });
                    }
                }

                // Pin compact RSS/VRAM footer strictly to the bottom of the sidebar using measured height.
                let rem = (ui.available_height() - self.sidebar_footer_h).max(0.0);
                ui.add_space(rem);
                let footer_top = ui.cursor().min.y;
                let rss_mb = current_rss_bytes() as f64 / (1024.0 * 1024.0);
                let peak_mb = peak_rss_bytes() as f64 / (1024.0 * 1024.0);
                surface_card().inner_margin(Margin::same(12)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.spacing_mut().item_spacing.y = 5.0;
                    let cap_f = self.ram_cap_mb.max(1) as f32;
                    draw_progress_bar(
                        ui,
                        "Host RSS",
                        &format!("{rss_mb:.0}/{:.0} MiB", cap_f),
                        rss_mb as f32 / cap_f,
                        if rss_mb > self.ram_cap_mb as f64 * 1.05 { RUST } else { CYAN },
                    );
                    if let Some(ref info) = self.loaded {
                        ui.add_space(2.0);
                        let vram_col = if !info.is_hybrid && info.vram_free_mb < 250.0 {
                            RUST
                        } else if !info.is_hybrid && info.vram_free_mb < 500.0 {
                            CYAN
                        } else {
                            LIME
                        };
                        draw_progress_bar(
                            ui,
                            "VRAM",
                            &format!("{:.0}/{:.0} MiB", info.vram_used_mb, info.vram_total_mb),
                            (info.vram_used_mb / info.vram_total_mb.max(1.0)) as f32,
                            vram_col,
                        );
                        ui.label(
                            RichText::new(format!("{:.0} MiB free · {} ctx", info.vram_free_mb, format_ctx(info.max_ctx)))
                                .font(mono_font(10.0))
                                .color(if !info.is_hybrid && info.vram_free_mb < 250.0 { RUST } else { TEXT_DIM }),
                        );
                        ui.add_space(2.0);
                        if ui.add_enabled(!self.generating && !self.loading, egui::Button::new(RichText::new("Unload Model").font(body_font(11.5)).color(TEXT_SEC)).fill(SURFACE_HI).stroke(Stroke::new(1.0_f32, BORDER)).min_size(Vec2::new(ui.available_width(), 26.0))).clicked() {
                            self.worker.send(WorkerCmd::UnloadModel);
                        }
                    } else {
                        ui.label(
                            RichText::new(format!("Peak {peak_mb:.0} MiB · RAM {}", format_bytes(self.sys_total_ram)))
                                .font(mono_font(10.0))
                                .color(TEXT_DIM),
                        );
                    }
                });
                ui.add_space(8.0);
                ui.label(RichText::new("Public Domain · The Unlicense").font(body_font(10.0)).color(TEXT_DIM));
                let measured = (ui.cursor().min.y - footer_top).max(60.0);
                if (measured - self.sidebar_footer_h).abs() > 1.0 {
                    self.sidebar_footer_h = measured;
                }
            });
    }

    /// Clean content-area top bar (sits ONLY beside sidebar!)
    fn ui_topbar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("lmx_topbar")
            .exact_height(52.0)
            .frame(
                egui::Frame::new()
                    .fill(CANVAS_BG)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .inner_margin(Margin::symmetric(20, 0)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    if let Some(ref info) = self.loaded {
                        status_dot(ui, if info.is_hybrid { CYAN } else { LIME }, 7.0);
                        ui.label(RichText::new(&info.model_name).font(semibold(13.5)).color(TEXT)).on_hover_text(format!(
                            "{}\nGPU: {} ({})\nCtx: {} | Load RSS: {:.1} MiB / cap {} MiB",
                            info.summary, info.gpu_name, info.sm, info.max_ctx, info.rss_mb, info.ram_cap_mb
                        ));
                        subtle_pill(
                            ui,
                            if info.is_hybrid { "SSD STREAM" } else { "FULL VRAM" },
                            if info.is_hybrid { CYAN } else { LIME },
                            if info.is_hybrid { CYAN_SOFT } else { LIME_SOFT },
                            if info.is_hybrid { CYAN_BORDER } else { LIME_BORDER },
                        );
                        if info.unbuffered {
                            subtle_pill(ui, "DIRECT-NVME", RUST, RUST_SOFT, RUST_BORDER);
                        }
                    } else if self.loading {
                        ui.spinner();
                        ui.label(RichText::new(&self.status_line).font(body_font(13.0)).color(CYAN));
                    } else {
                        status_dot(ui, TEXT_DIM, 7.0);
                        ui.label(RichText::new(match self.tab {
                            Tab::Chat => "Chat Studio",
                            Tab::Models => "Models & 3-Tier Inspector",
                            Tab::Server => "OpenAI API Server",
                            Tab::Diagnostics => "Diagnostics & Benchmarks",
                        }).font(semibold(13.8)).color(TEXT));
                        ui.label(RichText::new("· No model loaded").font(body_font(12.5)).color(TEXT_DIM));
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.tab == Tab::Chat {
                            if topbar_toggle_pill(ui, Icon::Panel, "Inspector", self.show_settings, LIME, LIME_SOFT, LIME_BORDER)
                                .on_hover_text("Toggle live telemetry, context length & sampling drawer")
                                .clicked()
                            {
                                self.show_settings = !self.show_settings;
                                if self.show_settings && ctx.screen_rect().width() < 1520.0 {
                                    self.show_canvas = false;
                                }
                            }

                            let code_count = self.all_chat_code_blocks().len();
                            let canvas_lbl = if code_count > 0 {
                                format!("Canvas ({code_count})")
                            } else {
                                "Canvas".into()
                            };
                            if topbar_toggle_pill(ui, Icon::Code, &canvas_lbl, self.show_canvas, CYAN, CYAN_SOFT, CYAN_BORDER)
                                .on_hover_text("Open pure-Rust Code Canvas (preview, edit & save detected code)")
                                .clicked()
                            {
                                self.toggle_canvas(ctx);
                            }
                        }

                        if ghost_icon_button(ui, Icon::Folder, "Open GGUF").clicked() {
                            if self.browse_gguf().is_some() {
                                self.tab = Tab::Models;
                            }
                        }

                        if self.generating || self.live_tok_s > 0.0 {
                            let is_slow_dense = self.loaded.as_ref().is_some_and(|i| !i.is_hybrid) && self.live_tok_s > 0.0 && self.live_tok_s < 18.0;
                            let (fg, bg, bd) = if is_slow_dense {
                                (RUST, RUST_SOFT, RUST_BORDER)
                            } else if self.live_tok_s >= 25.0 {
                                (LIME, LIME_SOFT, LIME_BORDER)
                            } else {
                                (CYAN, CYAN_SOFT, CYAN_BORDER)
                            };
                            let txt = if self.generating && self.live_tok_s <= 0.0 {
                                "PREFILL...".to_string()
                            } else {
                                format!("{:.1} tok/s", self.live_tok_s)
                            };
                            subtle_pill(ui, &txt, fg, bg, bd);
                        }

                        if let Some((ref msg, at)) = self.toast {
                            if at.elapsed().as_secs_f32() < 2.6 {
                                subtle_pill(ui, msg, LIME, LIME_SOFT, LIME_BORDER);
                            }
                        }

                        if self.srv_running {
                            subtle_pill(ui, &format!("API {}", self.srv_addr), LIME, LIME_SOFT, LIME_BORDER);
                        }
                    });
                });
            });
    }

    /// Right-hand resizable pure-Rust Code Canvas (preview, edit, auto-detect, copy & save).
    fn ui_canvas_panel(&mut self, ctx: &egui::Context) {
        if self.tab != Tab::Chat || !self.show_canvas {
            return;
        }
        // Keep linked streaming code blocks synced live in Canvas!
        let mut is_live_source = false;
        if let Some((mi, bi)) = self.canvas_source {
            if let Some(m) = self.messages.get(mi) {
                if let Some(blk) = extract_code_blocks(&m.content).into_iter().nth(bi) {
                    if self.generating && mi + 1 == self.messages.len() {
                        is_live_source = !blk.closed;
                        self.canvas_code = blk.code;
                        self.canvas_lang = blk.lang;
                    }
                }
            }
        }
        let artifacts = self.all_chat_code_blocks();

        egui::SidePanel::right("lmx_canvas_panel")
            .resizable(true)
            .default_width(470.0)
            .width_range(340.0..=820.0)
            .frame(
                egui::Frame::new()
                    .fill(SIDEBAR_BG)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .inner_margin(Margin::symmetric(14, 14)),
            )
            .show(ctx, |ui| {
                // Header
                ui.horizontal(|ui| {
                    let (ir, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                    paint_icon(ui.painter(), ir, Icon::Code, CYAN);
                    ui.add(
                        egui::TextEdit::singleline(&mut self.canvas_title)
                            .font(semibold(13.5))
                            .frame(false)
                            .desired_width((ui.available_width() - 120.0).max(80.0)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (cr, c_resp) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::click());
                        if c_resp.hovered() {
                            ui.painter().rect_filled(cr, CornerRadius::same(6), SURFACE_HI);
                        }
                        paint_icon(ui.painter(), cr.shrink(5.0), Icon::Close, if c_resp.hovered() { TEXT } else { TEXT_SEC });
                        if c_resp.on_hover_text("Close Canvas").clicked() {
                            self.show_canvas = false;
                        }
                        if is_live_source {
                            subtle_pill(ui, "LIVE", LIME, LIME_SOFT, LIME_BORDER);
                        }
                    });
                });

                ui.add_space(8.0);
                // Artifact switcher strip (jump between detected code blocks or start a blank scratchpad)
                if !artifacts.is_empty() {
                    egui::ScrollArea::horizontal().id_salt("canvas_artifacts").show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            for (ai, (mi, bi, blk)) in artifacts.iter().enumerate() {
                                let selected = self.canvas_source == Some((*mi, *bi));
                                let lbl = format!("#{} {}", ai + 1, lang_display_name(&blk.lang));
                                if ui.add(
                                    egui::Button::new(RichText::new(lbl).font(mono_font(10.2)).color(if selected { CYAN } else { TEXT_SEC }))
                                        .fill(if selected { CYAN_SOFT } else { SURFACE_IN })
                                        .stroke(Stroke::new(1.0_f32, if selected { CYAN_BORDER } else { BORDER }))
                                        .corner_radius(CornerRadius::same(6))
                                        .min_size(Vec2::new(0.0, 22.0)),
                                ).clicked() {
                                    self.canvas_title = format!("{} snippet #{}", lang_display_name(&blk.lang), ai + 1);
                                    self.canvas_lang = blk.lang.clone();
                                    self.canvas_code = blk.code.clone();
                                    self.canvas_source = Some((*mi, *bi));
                                    self.canvas_auto_detect = false;
                                }
                            }
                            if ui.add(
                                egui::Button::new(RichText::new("+ Blank").font(mono_font(10.2)).color(TEXT_SEC))
                                    .fill(SURFACE_IN)
                                    .stroke(Stroke::new(1.0_f32, BORDER))
                                    .corner_radius(CornerRadius::same(6))
                                    .min_size(Vec2::new(0.0, 22.0)),
                            ).clicked() {
                                self.canvas_title = "Scratchpad".into();
                                self.canvas_code.clear();
                                self.canvas_lang = "text".into();
                                self.canvas_source = None;
                                self.canvas_auto_detect = true;
                                self.canvas_edit_mode = true;
                            }
                        });
                    });
                    ui.add_space(8.0);
                }

                // Toolbar: Preview/Edit | Language | Copy | Save
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    for (edit_flag, lbl) in [(false, "Preview"), (true, "Edit")] {
                        let active = self.canvas_edit_mode == edit_flag;
                        if ui.add(
                            egui::Button::new(RichText::new(lbl).font(semibold(11.2)).color(if active { LIME_INK } else { TEXT_SEC }))
                                .fill(if active { LIME } else { SURFACE })
                                .stroke(Stroke::new(1.0_f32, if active { LIME } else { BORDER }))
                                .corner_radius(CornerRadius::same(6))
                                .min_size(Vec2::new(56.0, 25.0)),
                        ).clicked() {
                            self.canvas_edit_mode = edit_flag;
                        }
                    }

                    egui::ComboBox::from_id_salt("canvas_lang_cb")
                        .width(96.0)
                        .selected_text(RichText::new(if self.canvas_auto_detect {
                            format!("Auto ({})", lang_display_name(&self.canvas_lang))
                        } else {
                            lang_display_name(&self.canvas_lang).to_string()
                        }).font(mono_font(10.5)).color(TEXT))
                        .show_ui(ui, |ui| {
                            if ui.selectable_label(self.canvas_auto_detect, "Auto-detect").clicked() {
                                self.canvas_auto_detect = true;
                                self.canvas_lang = detect_language(&self.canvas_code, None);
                            }
                            for &lang in SUPPORTED_LANGS {
                                if ui.selectable_label(!self.canvas_auto_detect && self.canvas_lang == lang, lang_display_name(lang)).clicked() {
                                    self.canvas_auto_detect = false;
                                    self.canvas_lang = lang.to_string();
                                }
                            }
                        });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        if compact_icon_btn(ui, Icon::Save, "Save", TEXT, SURFACE_HI, BORDER_HI)
                            .on_hover_text("Save Canvas content to a file")
                            .clicked()
                        {
                            self.save_canvas_to_file();
                        }
                        let copied = self.is_copied("canvas");
                        let copy_btn = if copied {
                            compact_icon_btn(ui, Icon::Copy, "Copied", LIME_INK, LIME, LIME)
                        } else {
                            compact_icon_btn(ui, Icon::Copy, "Copy", TEXT_SEC, SURFACE, BORDER)
                        };
                        if copy_btn.clicked() {
                            let txt = self.canvas_code.clone();
                            self.copy_with_feedback(ctx, "canvas".into(), txt);
                        }
                    });
                });

                ui.add_space(8.0);
                // Main code viewport (reserve space for frame vertical margin + footer bar)
                let frame_h = (ui.available_height() - 32.0).max(160.0);
                let inner_h = (frame_h - 24.0).max(120.0);
                egui::Frame::new()
                    .fill(SURFACE_IN)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(10, 10))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.set_min_height(inner_h);
                        ui.set_max_height(inner_h);
                        egui::ScrollArea::both()
                            .id_salt("canvas_body_scroll")
                            .max_height(inner_h)
                            .show(ui, |ui| {
                                if self.canvas_edit_mode {
                                    let prev_len = self.canvas_code.len();
                                    ui.add(
                                        egui::TextEdit::multiline(&mut self.canvas_code)
                                            .font(mono_font(12.2))
                                            .frame(false)
                                            .desired_width(ui.available_width().max(420.0))
                                            .code_editor()
                                            .hint_text(RichText::new("Paste or write code here — language auto-detects live...").color(TEXT_DIM)),
                                    );
                                    if self.canvas_auto_detect && self.canvas_code.len() != prev_len {
                                        self.canvas_lang = detect_language(&self.canvas_code, None);
                                    }
                                    if self.canvas_source.is_some() && self.canvas_code.len() != prev_len {
                                        self.canvas_source = None; // detached as user-edited scratchpad
                                    }
                                } else if self.canvas_code.is_empty() {
                                    ui.add_space(24.0);
                                    ui.vertical_centered(|ui| {
                                        ui.label(RichText::new("No code loaded in Canvas yet.").font(body_font(13.0)).color(TEXT_SEC));
                                        ui.add_space(4.0);
                                        ui.label(RichText::new("Ask the model for code, click Canvas on any code block,\nor switch to Edit to paste your own.").font(body_font(11.5)).color(TEXT_DIM));
                                        ui.add_space(10.0);
                                        if secondary_button(ui, "Start Editing", 104.0).clicked() {
                                            self.canvas_edit_mode = true;
                                        }
                                    });
                                } else {
                                    ui.horizontal_top(|ui| {
                                        ui.spacing_mut().item_spacing.x = 12.0;
                                        let lines = line_numbers_text(self.canvas_code.lines().count());
                                        ui.label(RichText::new(lines).font(mono_font(12.0)).color(TEXT_DIM));
                                        let job = highlight_code_layout(&self.canvas_code, &self.canvas_lang, mono_font(12.0));
                                        ui.add(egui::Label::new(job).selectable(true).wrap_mode(egui::TextWrapMode::Extend));
                                    });
                                    ui.add_space(10.0);
                                }
                            });
                    });

                ui.add_space(6.0);
                // Footer stats
                ui.horizontal(|ui| {
                    status_dot(ui, lang_accent(&self.canvas_lang), 6.0);
                    ui.label(RichText::new(format_code_stats(&self.canvas_code, &self.canvas_lang)).font(mono_font(10.2)).color(TEXT_DIM));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let mode = if self.canvas_edit_mode { "EDITING" } else { "READ-ONLY" };
                        ui.label(RichText::new(mode).font(mono_font(9.6)).color(TEXT_DIM));
                    });
                });
            });
    }

    /// Optional right-hand Telemetry & Sampling drawer (toggled from topbar!)
    fn ui_settings_drawer(&mut self, ctx: &egui::Context) {
        if self.tab != Tab::Chat || !self.show_settings {
            return;
        }
        egui::SidePanel::right("lmx_inspector_drawer")
            .resizable(false)
            .exact_width(284.0)
            .frame(
                egui::Frame::new()
                    .fill(SIDEBAR_BG)
                    .stroke(Stroke::new(1.0_f32, BORDER))
                    .inner_margin(Margin::symmetric(16, 16)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.label(RichText::new("LIVE TELEMETRY").font(semibold(10.5)).color(TEXT_DIM));
                    ui.add_space(6.0);
                    surface_card().inner_margin(Margin::same(13)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("{:.1}", self.live_tok_s)).font(mono_font(26.0)).color(LIME));
                            ui.add_space(2.0);
                            ui.label(RichText::new("tok/s").font(body_font(12.5)).color(TEXT_DIM));
                        });
                        ui.add_space(4.0);
                        draw_sparkline(ui, &self.tok_spark, LIME, 40.0);
                        ui.add_space(6.0);
                        if let Some(ref st) = self.live_stats {
                            let hit_tot = st.expert_vram_hits + st.expert_vram_misses;
                            let hit_s = if hit_tot > 0 {
                                format!("{:.1}%", st.expert_vram_hits as f64 * 100.0 / hit_tot as f64)
                            } else {
                                "Full VRAM".into()
                            };
                            let free_mb = (st.vram_total_mb - st.vram_used_mb).max(0.0);
                            let free_col = if free_mb < 250.0 && hit_tot == 0 {
                                RUST
                            } else if free_mb < 500.0 && hit_tot == 0 {
                                CYAN
                            } else {
                                LIME
                            };
                            kv_row(ui, "Prefill", &format!("{:.1} tok/s", st.prefill_tok_s), TEXT);
                            kv_row(ui, "VRAM", &format!("{:.0}/{:.0} MiB", st.vram_used_mb, st.vram_total_mb), TEXT);
                            kv_row(ui, "VRAM Free", &format!("{free_mb:.0} MiB"), free_col);
                            kv_row(ui, "Peak RSS", &format!("{:.1} MiB", st.peak_rss_mb), CYAN);
                            kv_row(ui, "Expert Hit", &hit_s, LIME);
                            kv_row(ui, "NVMe Read", &format!("{:.2} MiB", st.nvme_streamed_mb), RUST);
                        } else if let Some(ref info) = self.loaded {
                            let free_col = if !info.is_hybrid && info.vram_free_mb < 250.0 {
                                RUST
                            } else if !info.is_hybrid && info.vram_free_mb < 500.0 {
                                CYAN
                            } else {
                                LIME
                            };
                            kv_row(ui, "VRAM", &format!("{:.0}/{:.0} MiB", info.vram_used_mb, info.vram_total_mb), TEXT);
                            kv_row(ui, "VRAM Free", &format!("{:.0} MiB", info.vram_free_mb), free_col);
                            kv_row(ui, "Loaded Ctx", &format_ctx(info.max_ctx), VIOLET);
                            kv_row(ui, "Load RSS", &format!("{:.1} MiB", info.rss_mb), CYAN);
                            ui.add_space(2.0);
                            ui.label(RichText::new("Send a message to stream tok/s.").font(body_font(11.0)).color(TEXT_DIM));
                        } else {
                            ui.label(RichText::new("Load a model & send a message to stream telemetry.").font(body_font(11.5)).color(TEXT_DIM));
                        }
                    });

                    ui.add_space(16.0);
                    ui.label(RichText::new("MEMORY TIERS").font(semibold(10.5)).color(TEXT_DIM));
                    ui.add_space(6.0);
                    surface_card().inner_margin(Margin::same(13)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.spacing_mut().item_spacing.y = 5.0;
                        let prev_ctx = self.max_ctx;
                        ui_slider_usize(ui, "s_ctx", "Context Length", &mut self.max_ctx, 512..=131_072, 512, "", VIOLET);
                        if self.max_ctx != prev_ctx {
                            self.ctx_user_override = true;
                        }
                        ctx_preset_row(ui, &mut self.max_ctx, &mut self.ctx_user_override, self.inspect.as_ref(), self.kv_quant, true);
                        ui.add_space(2.0);
                        kv_quant_selector(ui, &mut self.kv_quant, &mut self.max_ctx, self.ctx_user_override, self.inspect.as_ref());
                        if let Some(ref rep) = self.inspect {
                            let kv_b = rep.kv_bytes_for_ctx(self.max_ctx, self.kv_quant);
                            let note = if rep.expert_count == 0 {
                                format!("KV {} ({}) · Est. GPU {}", format_bytes(kv_b), self.kv_quant.label(), format_bytes(rep.est_gpu_bytes(self.max_ctx, self.kv_quant)))
                            } else {
                                format!("KV {} ({}) · MoE hybrid pool", format_bytes(kv_b), self.kv_quant.label())
                            };
                            ui.label(RichText::new(note).font(mono_font(9.9)).color(TEXT_DIM));
                        }
                        ui.add_space(2.0);
                        ui_slider_u64(ui, "s_vram", "VRAM Budget", &mut self.vram_budget_mb, 2048..=24_576, 256, " MiB", LIME);
                        ui_slider_u64(ui, "s_ram", "Hard RAM Cap", &mut self.ram_cap_mb, 256..=4096, 64, " MiB", CYAN);
                        ui.add_space(3.0);
                        ui_toggle(ui, &mut self.direct_io, "Direct-NVMe I/O");
                        ui_toggle(ui, &mut self.use_chat_template, "Chat Template");
                        if let Some(ref p) = self.selected_path.clone() {
                            let is_loaded = self.loaded.is_some();
                            let needs_reload = self.loaded.as_ref().is_some_and(|l| l.max_ctx != self.max_ctx || l.kv_quant != self.kv_quant);
                            ui.add_space(4.0);
                            let label = if !is_loaded {
                                format!("Load ({} · {})", format_ctx(self.max_ctx), self.kv_quant.label())
                            } else if needs_reload {
                                format!("Apply ({} · {})", format_ctx(self.max_ctx), self.kv_quant.label())
                            } else {
                                "Reload Model".into()
                            };
                            let accent = needs_reload;
                            let btn = egui::Button::new(RichText::new(label).font(semibold(12.0)).color(if accent { LIME_INK } else { TEXT }))
                                .fill(if accent { LIME } else { SURFACE_HI })
                                .stroke(Stroke::new(1.0_f32, if accent { LIME } else { BORDER_HI }))
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(ui.available_width(), 29.0));
                            if ui.add_enabled(!self.loading && !self.generating, btn).clicked() {
                                self.load_model(p.clone());
                            }
                        }
                    });

                    ui.add_space(16.0);
                    ui.label(RichText::new("SAMPLING").font(semibold(10.5)).color(TEXT_DIM));
                    ui.add_space(6.0);
                    surface_card().inner_margin(Margin::same(13)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.spacing_mut().item_spacing.y = 6.0;
                        ui_slider_usize(ui, "s_np", "Max Tokens", &mut self.n_predict, 16..=16_384, 64, "", LIME);
                        ui_slider_f32(ui, "s_temp", "Temperature", &mut self.temperature, 0.0..=1.5, 0.05, |v| format!("{v:.2}"), RUST);
                        ui_slider_usize(ui, "s_topk", "Top-K", &mut self.top_k, 1..=120, 1, "", CYAN);
                        ui_slider_f32(ui, "s_topp", "Top-P", &mut self.top_p, 0.1..=1.0, 0.05, |v| format!("{v:.2}"), CYAN);
                        ui_slider_f32(ui, "s_rep", "Repeat Penalty", &mut self.repeat_penalty, 1.0..=1.4, 0.02, |v| format!("{v:.2}"), VIOLET);
                    });
                });
            });
    }

    fn ui_composer_panel(&mut self, ctx: &egui::Context) {
        if self.tab != Tab::Chat {
            return;
        }
        egui::TopBottomPanel::bottom("lmx_composer_panel")
            .frame(egui::Frame::new().fill(CANVAS_BG).inner_margin(Margin { left: 24, right: 24, top: 8, bottom: 18 }))
            .show(ctx, |ui| {
                let max_col = ui.available_width().min(820.0);
                let side_pad = ((ui.available_width() - max_col) * 0.5).max(0.0);
                ui.horizontal(|ui| {
                    ui.add_space(side_pad);
                    ui.allocate_ui_with_layout(
                        Vec2::new(max_col, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            let composer_id = ui.make_persistent_id("main_composer");
                        let focused = ui.memory(|m| m.has_focus(composer_id));
                        egui::Frame::new()
                            .fill(SURFACE)
                            .stroke(Stroke::new(1.0_f32, if focused { LIME_BORDER } else { BORDER_HI }))
                            .corner_radius(CornerRadius::same(16))
                            .inner_margin(Margin::symmetric(16, 11))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                let mut submit = false;
                                let resp = ui.add(
                                    egui::TextEdit::multiline(&mut self.composer)
                                        .id(composer_id)
                                        .frame(false)
                                        .font(body_font(14.0))
                                        .hint_text(RichText::new("Message your local model...").color(TEXT_DIM))
                                        .desired_rows(2)
                                        .desired_width(ui.available_width())
                                        .lock_focus(false),
                                );
                                if resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift) {
                                    if self.composer.ends_with('\n') {
                                        self.composer.pop();
                                    }
                                    submit = true;
                                }
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    let compact_meta = !self.messages.is_empty() && !self.generating;
                                    let meta_lbl = if let Some(ref info) = self.loaded {
                                        let mode = if self.temperature <= 1e-6 && self.repeat_penalty <= 1.0 { "greedy" } else { "sampled" };
                                        if compact_meta {
                                            format!("{} · {} · {} · {mode}", info.arch, format_ctx(info.max_ctx), info.kv_quant.label())
                                        } else {
                                            format!("{} · {} ctx · {} · {mode}", info.arch, format_ctx(info.max_ctx), info.kv_quant.label())
                                        }
                                    } else if compact_meta {
                                        format!("Enter to send · {} ctx · {}", format_ctx(self.max_ctx), self.kv_quant.label())
                                    } else {
                                        format!("Enter to send · Shift+Enter newline · {} ctx · {}", format_ctx(self.max_ctx), self.kv_quant.label())
                                    };
                                    if ui.add(
                                        egui::Button::new(RichText::new(meta_lbl).font(mono_font(10.6)).color(TEXT_DIM))
                                            .fill(Color32::TRANSPARENT)
                                            .stroke(Stroke::NONE)
                                            .frame(false),
                                    ).on_hover_text("Click to toggle Inspector (context length & sampling)").clicked() {
                                        self.show_settings = !self.show_settings;
                                    }
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if self.generating {
                                            if icon_action_button(ui, Icon::Stop, "Stop", RED, Color32::WHITE, 82.0).clicked() {
                                                self.worker.request_cancel();
                                            }
                                        } else if icon_action_button(ui, Icon::Send, "Send", LIME, LIME_INK, 82.0).clicked() {
                                            submit = true;
                                        }
                                        if !self.messages.is_empty() && !self.generating {
                                            if ghost_button(ui, "New").on_hover_text("Start a new chat (keeps current chat saved)").clicked() {
                                                self.start_new_chat();
                                            }
                                            if ghost_button(ui, "Export .md").on_hover_text("Save conversation as Markdown").clicked() {
                                                self.export_active_chat_md();
                                            }
                                        }
                                    });
                                });
                                if submit {
                                    let msg = self.composer.clone();
                                    self.send_prompt(msg);
                                }
                            });
                    });
                });
            });
    }

    fn ui_chat(&mut self, ui: &mut egui::Ui) {
        let max_col = ui.available_width().min(820.0);
        let side_pad = ((ui.available_width() - max_col) * 0.5).max(0.0);

        if let Some(ref err) = self.last_error.clone() {
            ui.horizontal(|ui| {
                ui.add_space(side_pad);
                ui.allocate_ui_with_layout(
                    Vec2::new(max_col, 0.0),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        accent_card(RED).fill(RED_SOFT).inner_margin(Margin::symmetric(14, 10)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(err).font(body_font(12.5)).color(Color32::from_rgb(255, 195, 206)));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ghost_button(ui, "Dismiss").clicked() {
                                    self.last_error = None;
                                }
                            });
                        });
                    });
                });
            });
            ui.add_space(8.0);
        }

        // Proactive WDDM VRAM-paging / slow-decode banner with 1-click KV quant or ctx reload.
        if let Some(info) = self.loaded.clone() {
            let slow_dense = self.live_stats.as_ref().is_some_and(|s| s.decode_tok_s > 0.0 && s.decode_tok_s < 18.0 && (info.max_ctx > 512 || info.kv_quant == KvQuant::F16));
            let tight_vram = !info.is_hybrid && info.vram_free_mb < 250.0 && (info.max_ctx > 512 || info.kv_quant == KvQuant::F16);
            let dismissed = self.dismissed_vram_warn_ctx == Some(info.max_ctx);
            if !dismissed && !info.is_hybrid && (tight_vram || slow_dense) {
                let mut reload_action: Option<(usize, KvQuant)> = None;
                ui.horizontal(|ui| {
                    ui.add_space(side_pad);
                    ui.allocate_ui_with_layout(
                        Vec2::new(max_col, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            accent_card(RUST_BORDER).fill(RUST_SOFT).inner_margin(Margin::symmetric(14, 10)).show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal_wrapped(|ui| {
                                    let reason = if tight_vram {
                                        format!("Tight VRAM ({:.0} MiB free @ {} ctx / {}) — try Q4_0 KV or lower ctx to avoid WDDM paging.", info.vram_free_mb, format_ctx(info.max_ctx), info.kv_quant.label())
                                    } else {
                                        format!("Slow decode ({:.1} tok/s @ {} ctx / {}) — Q4_0 KV or lower ctx frees VRAM.", self.live_tok_s, format_ctx(info.max_ctx), info.kv_quant.label())
                                    };
                                    ui.label(RichText::new(reason).font(body_font(12.2)).color(Color32::from_rgb(255, 214, 190)));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if ghost_button(ui, "Dismiss").clicked() {
                                            self.dismissed_vram_warn_ctx = Some(info.max_ctx);
                                        }
                                        if !self.generating && !self.loading {
                                            if info.kv_quant != KvQuant::Q4_0 && ui.add(
                                                egui::Button::new(RichText::new("Use Q4_0 KV").font(semibold(11.5)).color(LIME_INK))
                                                    .fill(LIME)
                                                    .stroke(Stroke::NONE)
                                                    .corner_radius(CornerRadius::same(6))
                                                    .min_size(Vec2::new(0.0, 26.0)),
                                            ).clicked() {
                                                reload_action = Some((info.max_ctx, KvQuant::Q4_0));
                                            }
                                            if info.max_ctx > 512 && secondary_button(ui, "512 ctx", 62.0).clicked() {
                                                reload_action = Some((512, info.kv_quant));
                                            }
                                        }
                                    });
                                });
                            });
                        },
                    );
                });
                ui.add_space(8.0);
                if let Some((new_ctx, new_kv)) = reload_action {
                    self.max_ctx = new_ctx;
                    self.kv_quant = new_kv;
                    self.ctx_user_override = true;
                    self.load_model(info.path);
                }
            }
        }

        // Full remaining height scrollable centered feed
        egui::ScrollArea::vertical()
            .id_salt("chat_feed")
            .stick_to_bottom(self.generating)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.add_space(side_pad);
                    ui.allocate_ui_with_layout(
                        Vec2::new(max_col, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.set_width(max_col);
                            if self.messages.is_empty() {
                                self.ui_chat_welcome(ui, max_col);
                            } else {
                                ui.add_space(10.0);
                                let msg_len = self.messages.len();
                                let mut pending_canvas: Option<(usize, usize, CodeBlock)> = None;
                                let mut pending_copy: Option<(String, String)> = None;
                                for idx in 0..msg_len {
                                    let is_last = idx + 1 == msg_len;
                                    let is_user = self.messages[idx].role == MsgRole::User;
                                    if is_user {
                                        let content_snapshot = self.messages[idx].content.clone();
                                        let segs = parse_message_segments(&content_snapshot);
                                        let has_code = segs.iter().any(|s| matches!(s, Segment::Code(_)));
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                                            egui::Frame::new()
                                                .fill(Color32::from_rgb(25, 34, 49))
                                                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(42, 56, 78)))
                                                .corner_radius(CornerRadius::same(14))
                                                .inner_margin(Margin::symmetric(16, 11))
                                                .show(ui, |ui| {
                                                    ui.set_max_width((max_col * 0.78).max(220.0));
                                                    if !has_code {
                                                        ui.add(egui::Label::new(RichText::new(&content_snapshot).font(body_font(14.0)).color(TEXT)).wrap());
                                                    } else {
                                                        for (si, seg) in segs.into_iter().enumerate() {
                                                            match seg {
                                                                Segment::Prose(p) => {
                                                                    render_inline_prose(ui, &p, 13.8);
                                                                    ui.add_space(4.0);
                                                                }
                                                                Segment::Code(blk) => {
                                                                    let tag = format!("u-{idx}-{si}");
                                                                    let copied = self.is_copied(&tag);
                                                                    let (do_copy, do_canvas) = draw_code_card(ui, &blk, false, copied, &tag);
                                                                    if do_copy {
                                                                        pending_copy = Some((tag, blk.code.clone()));
                                                                    }
                                                                    if do_canvas {
                                                                        pending_canvas = Some((idx, si, blk));
                                                                    }
                                                                    ui.add_space(4.0);
                                                                }
                                                            }
                                                        }
                                                    }
                                                });
                                        });
                                    } else {
                                        let segs = parse_message_segments(&self.messages[idx].content);
                                        let code_total = segs.iter().filter(|s| matches!(s, Segment::Code(_))).count();
                                        let cancelled = self.messages[idx].cancelled;
                                        let stats = self.messages[idx].stats.clone();
                                        let reasoning_len = self.messages[idx].reasoning.len();
                                        let content_empty = self.messages[idx].content.is_empty();

                                        // Clean unboxed editorial prose directly on canvas!
                                        ui.horizontal(|ui| {
                                            status_dot(ui, LIME, 8.0);
                                            ui.label(RichText::new("LLM Maxxer").font(semibold(12.5)).color(TEXT));
                                            if cancelled {
                                                subtle_pill(ui, "STOPPED", RUST, RUST_SOFT, RUST_BORDER);
                                            }
                                            if code_total > 0 {
                                                let lbl = if code_total == 1 {
                                                    "1 code block".to_string()
                                                } else {
                                                    format!("{code_total} code blocks")
                                                };
                                                if ui.add(
                                                    egui::Button::new(RichText::new(lbl).font(mono_font(10.0)).color(CYAN))
                                                        .fill(CYAN_SOFT)
                                                        .stroke(Stroke::new(1.0_f32, CYAN_BORDER))
                                                        .corner_radius(CornerRadius::same(12))
                                                        .min_size(Vec2::new(0.0, 20.0)),
                                                ).on_hover_text("Open latest code block in Canvas").clicked() {
                                                    if let Some((bi, blk)) = segs.iter().filter_map(|s| match s {
                                                        Segment::Code(b) => Some(b.clone()),
                                                        _ => None,
                                                    }).enumerate().last() {
                                                        pending_canvas = Some((idx, bi, blk));
                                                    }
                                                }
                                            }
                                            if let Some(ref st) = stats {
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{:.1} tok/s · {} tok · {:.0} MiB RSS",
                                                        st.decode_tok_s, st.generated_tokens, st.rss_mb
                                                    ))
                                                    .font(mono_font(10.8))
                                                    .color(TEXT_DIM),
                                                );
                                            } else if self.generating && is_last && self.live_tok_s > 0.0 {
                                                ui.label(
                                                    RichText::new(format!(
                                                        "streaming · {:.1} tok/s · {} tok",
                                                        self.live_tok_s, self.live_tok_count
                                                    ))
                                                    .font(mono_font(10.8))
                                                    .color(LIME),
                                                );
                                            }
                                        });

                                        if reasoning_len > 0 {
                                            ui.add_space(6.0);
                                            let show_r = self.messages[idx].show_reasoning;
                                            let label = if show_r { "Hide thinking" } else { "Show thinking" };
                                            if ui.add(egui::Button::new(RichText::new(format!("{label} ({reasoning_len} chars)")).font(semibold(11.5)).color(VIOLET)).fill(Color32::TRANSPARENT).stroke(Stroke::NONE)).clicked() {
                                                self.messages[idx].show_reasoning = !show_r;
                                            }
                                            if self.messages[idx].show_reasoning {
                                                egui::Frame::new()
                                                    .fill(SURFACE_IN)
                                                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 44, 82)))
                                                    .corner_radius(CornerRadius::same(8))
                                                    .inner_margin(Margin::symmetric(14, 10))
                                                    .show(ui, |ui| {
                                                        ui.set_width(ui.available_width());
                                                        ui.add(egui::Label::new(RichText::new(&self.messages[idx].reasoning).font(body_font(12.5)).color(TEXT_SEC)).wrap());
                                                    });
                                            }
                                        }

                                        ui.add_space(6.0);
                                        if content_empty && reasoning_len == 0 && self.generating && is_last {
                                            ui.horizontal(|ui| {
                                                ui.spinner();
                                                ui.label(RichText::new("Prefilling & streaming tokens...").font(body_font(13.0)).color(TEXT_SEC));
                                            });
                                        } else {
                                            let mut block_idx = 0usize;
                                            for seg in segs {
                                                match seg {
                                                    Segment::Prose(p) => {
                                                        if !p.trim().is_empty() {
                                                            render_inline_prose(ui, p.trim_matches('\n'), 14.3);
                                                            ui.add_space(8.0);
                                                        }
                                                    }
                                                    Segment::Code(blk) => {
                                                        let live = !blk.closed && self.generating && is_last;
                                                        let tag = format!("a-{idx}-{block_idx}");
                                                        let copied = self.is_copied(&tag);
                                                        let (do_copy, do_canvas) = draw_code_card(ui, &blk, live, copied, &tag);
                                                        if do_copy {
                                                            pending_copy = Some((tag, blk.code.clone()));
                                                        }
                                                        if do_canvas {
                                                            pending_canvas = Some((idx, block_idx, blk));
                                                        }
                                                        block_idx += 1;
                                                        ui.add_space(10.0);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    ui.add_space(22.0);
                                }
                                if let Some((tag, text)) = pending_copy {
                                    self.copy_with_feedback(ui.ctx(), tag, text);
                                }
                                if let Some((mi, bi, blk)) = pending_canvas {
                                    self.open_in_canvas(ui.ctx(), mi, bi, blk);
                                }
                            }
                        },
                    );
                });
            });
    }

    fn ui_chat_welcome(&mut self, ui: &mut egui::Ui, max_col: f32) {
        ui.add_space(28.0);
        ui.vertical_centered(|ui| {
            draw_logo(ui, 52.0);
            ui.add_space(14.0);
            ui.label(RichText::new("Run big models on tiny RAM.").font(semibold(26.0)).color(TEXT));
            ui.add_space(4.0);
            ui.label(
                RichText::new("Native Blackwell PTX engine · Unbuffered Direct-NVMe streaming · Zero Electron")
                    .font(body_font(13.0))
                    .color(TEXT_SEC),
            );
        });
        ui.add_space(28.0);

        if self.loaded.is_none() {
            ui.horizontal(|ui| {
                ui.label(RichText::new("QUICK LOAD").font(semibold(10.5)).color(TEXT_DIM));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let hint = if self.ctx_user_override {
                        format!("Manual ctx: {}", format_ctx(self.max_ctx))
                    } else {
                        "Auto-sized per model for VRAM".into()
                    };
                    ui.label(RichText::new(hint).font(mono_font(10.5)).color(TEXT_DIM));
                });
            });
            ui.add_space(8.0);
            let mut to_load: Option<PathBuf> = None;
            let items: Vec<DiscoveredModel> = self.discovered.iter().take(5).cloned().collect();
            let _ = max_col;
            for m in &items {
                let target_ctx = if self.ctx_user_override {
                    self.max_ctx
                } else {
                    self.model_rec_ctx.get(&m.path).copied().unwrap_or(self.max_ctx)
                };
                let is_tight = m.size_bytes >= 8 * 1024 * 1024 * 1024;
                surface_card().inner_margin(Margin::symmetric(16, 13)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_centered(|ui| {
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            ui.label(RichText::new(&m.display_name).font(semibold(13.8)).color(TEXT));
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                ui.label(RichText::new(format_bytes(m.size_bytes)).font(mono_font(11.0)).color(CYAN));
                                ui.label(RichText::new(format!("· {}", m.source)).font(body_font(11.0)).color(TEXT_DIM));
                            });
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add_enabled(
                                !self.loading,
                                egui::Button::new(RichText::new("Load").font(semibold(12.2)).color(LIME_INK))
                                    .fill(LIME)
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(7))
                                    .min_size(Vec2::new(68.0, 30.0)),
                            ).clicked() {
                                to_load = Some(m.path.clone());
                            }
                            ui.add_space(4.0);
                            let (fg, bg, bd) = if is_tight {
                                (VIOLET, Color32::from_rgb(30, 24, 46), Color32::from_rgb(76, 56, 118))
                            } else {
                                (TEXT_SEC, SURFACE_IN, BORDER)
                            };
                            subtle_pill(ui, &format!("{} ctx", format_ctx(target_ctx)), fg, bg, bd);
                        });
                    });
                });
                ui.add_space(8.0);
            }
            if let Some(p) = to_load {
                self.load_model(p);
            }
            if items.is_empty() {
                surface_card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("No local GGUF checkpoints found automatically.").color(TEXT_SEC));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if primary_button(ui, "Open GGUF", 104.0).clicked() {
                                if let Some(p) = self.browse_gguf() {
                                    self.load_model(p);
                                }
                            }
                        });
                    });
                });
            }
        } else {
            ui.label(RichText::new("SUGGESTED PROMPTS").font(semibold(10.5)).color(TEXT_DIM));
            ui.add_space(8.0);
            let prompts = [
                "What is the capital of France?",
                "Explain Mixture-of-Experts routing in 3 concise bullets.",
                "Write a short Rust function checking if a number is prime.",
            ];
            let mut pick: Option<&str> = None;
            ui.horizontal_wrapped(|ui| {
                for p in prompts {
                    if secondary_button(ui, p, 0.0).clicked() {
                        pick = Some(p);
                    }
                }
            });
            if let Some(p) = pick {
                self.send_prompt(p.to_string());
            }
        }
    }

    fn ui_models(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            let w = ui.available_width().min(1040.0);
            ui.set_max_width(w);
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new("Models & 3-Tier Inspector").font(semibold(22.0)).color(TEXT));
                    ui.label(RichText::new("Inspect GGUF headers and simulate VRAM / RAM / Direct-NVMe placement without allocating VRAM.").font(body_font(13.0)).color(TEXT_SEC));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if primary_button(ui, "Browse GGUF", 112.0).clicked() {
                        let _ = self.browse_gguf();
                    }
                    if secondary_button(ui, "Rescan", 76.0).clicked() {
                        self.discovered = discover_local_models();
                        self.model_rec_ctx = compute_rec_ctx_map(&self.discovered);
                    }
                });
            });
            ui.add_space(16.0);

            surface_card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.columns(2, |cols| {
                    ui_slider_u64(&mut cols[0], "m_vram", "VRAM Budget (MoE pools)", &mut self.vram_budget_mb, 2048..=24_576, 256, " MiB", LIME);
                    ui_slider_u64(&mut cols[1], "m_ram", "Hard Host RAM Cap", &mut self.ram_cap_mb, 256..=4096, 64, " MiB", CYAN);
                });
                ui.add_space(8.0);
                let prev_ctx = self.max_ctx;
                ui_slider_usize(ui, "m_ctx", "Context Length", &mut self.max_ctx, 512..=131_072, 512, "", VIOLET);
                if self.max_ctx != prev_ctx {
                    self.ctx_user_override = true;
                }
                ctx_preset_row(ui, &mut self.max_ctx, &mut self.ctx_user_override, self.inspect.as_ref(), self.kv_quant, false);
                ui.add_space(8.0);
                kv_quant_selector(ui, &mut self.kv_quant, &mut self.max_ctx, self.ctx_user_override, self.inspect.as_ref());
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.allocate_ui(Vec2::new(220.0, 20.0), |ui| {
                        ui_toggle(ui, &mut self.direct_io, "Direct-NVMe Unbuffered I/O");
                    });
                    ui.add_space(24.0);
                    ui.label(RichText::new("CUDA Device:").font(body_font(12.5)).color(TEXT_SEC));
                    ui.add(egui::DragValue::new(&mut self.device).range(0..=7));
                });
            });
            ui.add_space(14.0);

            if let Some(ref err) = self.inspect_error {
                accent_card(RED).fill(RED_SOFT).show(ui, |ui| {
                    ui.label(RichText::new(format!("Could not inspect file: {err}")).color(Color32::from_rgb(255, 195, 206)));
                });
                ui.add_space(12.0);
            }

            if let Some(rep) = self.inspect.clone() {
                let kv_bytes = rep.kv_bytes_for_ctx(self.max_ctx, self.kv_quant);
                let gpu_trunk = rep.gpu_trunk_bytes();
                let est_gpu = rep.est_gpu_bytes(self.max_ctx, self.kv_quant);
                let plan = MemoryTierPlan::compute(
                    gpu_trunk,
                    rep.expert_total_bytes,
                    rep.expert_slot_bytes,
                    rep.total_experts,
                    TierConfig {
                        vram_budget_bytes: self.vram_budget_mb * 1024 * 1024,
                        ram_cap_bytes: self.ram_cap_mb * 1024 * 1024,
                        kv_reserve_bytes: kv_bytes,
                        workspace_reserve_bytes: 220 * 1024 * 1024,
                    },
                );
                let tight_est = rep.expert_count == 0 && est_gpu > (self.vram_budget_mb * 1024 * 1024);
                accent_card(if tight_est { RUST_BORDER } else if plan.full_vram() { LIME_BORDER } else { CYAN_BORDER }).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&rep.model_name).font(semibold(18.0)).color(TEXT));
                            ui.label(RichText::new(rep.path.display().to_string()).font(mono_font(11.0)).color(TEXT_DIM));
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if !self.loading && !self.generating {
                                if primary_button(ui, "Load Into VRAM", 128.0).clicked() {
                                    self.load_model(rep.path.clone());
                                    self.tab = Tab::Chat;
                                }
                            }
                            subtle_pill(
                                ui,
                                if plan.full_vram() { "FULL VRAM" } else { "HYBRID SSD STREAM" },
                                if plan.full_vram() { LIME } else { CYAN },
                                if plan.full_vram() { LIME_SOFT } else { CYAN_SOFT },
                                if plan.full_vram() { LIME_BORDER } else { CYAN_BORDER },
                            );
                        });
                    });
                    ui.add_space(14.0);
                    ui.columns(4, |c| {
                        stat_cell(&mut c[0], "Architecture", &rep.arch);
                        stat_cell(&mut c[1], "Disk Size", &format_bytes(rep.total_tensor_bytes));
                        stat_cell(&mut c[2], "Layers", &format!("{}{}", rep.n_layers, if rep.num_loops > 1 { format!(" ×{}", rep.num_loops) } else { String::new() }));
                        stat_cell(&mut c[3], "Embed Dim", &rep.n_embd.to_string());
                    });
                    ui.add_space(8.0);
                    ui.columns(4, |c| {
                        stat_cell(&mut c[0], &format!("KV Cache ({} · {})", format_ctx(self.max_ctx), self.kv_quant.label()), &format_bytes(kv_bytes));
                        stat_cell(&mut c[1], "Est. GPU Total", &format_bytes(est_gpu));
                        stat_cell(&mut c[2], "Experts", &if rep.expert_count > 0 { format!("{} ({} active)", rep.expert_count, rep.expert_used) } else { "Dense".into() });
                        stat_cell(&mut c[3], "Shards / Tensors", &format!("{} (v{}) · {}", rep.shards, rep.version, rep.tensor_count));
                    });
                    if tight_est {
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(format!("Warning: Est. GPU {} exceeds {} MiB VRAM budget — try Q4_0 KV or {} ctx to avoid WDDM paging.", format_bytes(est_gpu), self.vram_budget_mb, format_ctx(rep.recommended_ctx_for(self.kv_quant))))
                                .font(body_font(12.0))
                                .color(RUST),
                        );
                    }
                    ui.add_space(14.0);
                    draw_tier_bar(ui, 30.0, plan.trunk_bytes, plan.vram_expert_bytes, plan.ram_expert_bytes, plan.nvme_only_bytes + rep.embd_nvme_bytes);
                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        legend_chip(ui, VIOLET, &format!("VRAM Trunk {}", format_bytes(plan.trunk_bytes)));
                        legend_chip(ui, CYAN, &format!("KV {}", format_bytes(kv_bytes)));
                        if rep.embd_nvme_bytes > 0 {
                            legend_chip(ui, RUST, &format!("NVMe Embd {}", format_bytes(rep.embd_nvme_bytes)));
                        }
                        if rep.expert_count > 0 {
                            legend_chip(ui, LIME, &format!("VRAM {} exp ({})", plan.vram_expert_slots, format_bytes(plan.vram_expert_bytes)));
                            legend_chip(ui, CYAN, &format!("RAM {} exp ({})", plan.ram_expert_slots, format_bytes(plan.ram_expert_bytes)));
                            legend_chip(ui, RUST, &format!("NVMe {} exp ({})", plan.nvme_only_experts, format_bytes(plan.nvme_only_bytes)));
                        }
                    });
                    ui.add_space(14.0);
                    ui.label(RichText::new("QUANTIZATION HISTOGRAM").font(semibold(10.0)).color(TEXT_DIM));
                    ui.add_space(4.0);
                    let max_b = rep.quant_hist.iter().map(|q| q.2).max().unwrap_or(1) as f32;
                    for (name, cnt, bytes) in rep.quant_hist.iter().take(6) {
                        draw_progress_bar(ui, &format!("{name} · {cnt} tensors"), &format_bytes(*bytes), *bytes as f32 / max_b, LIME);
                    }
                });
                ui.add_space(16.0);
            }

            ui.label(RichText::new("DISCOVERED LOCAL CHECKPOINTS").font(semibold(10.5)).color(TEXT_DIM));
            ui.add_space(6.0);
            let mut action: Option<(bool, PathBuf)> = None;
            for m in &self.discovered {
                surface_card().inner_margin(Margin::symmetric(14, 12)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&m.display_name).font(semibold(13.5)).color(TEXT));
                            ui.label(RichText::new(format!("{} · {} · {}", format_bytes(m.size_bytes), m.source, m.path.display())).font(mono_font(10.5)).color(TEXT_DIM));
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if !self.loading && !self.generating && primary_button(ui, "Load", 68.0).clicked() {
                                action = Some((true, m.path.clone()));
                            }
                            if secondary_button(ui, "Inspect", 76.0).clicked() {
                                action = Some((false, m.path.clone()));
                            }
                        });
                    });
                });
                ui.add_space(6.0);
            }
            if let Some((do_load, p)) = action {
                if do_load {
                    self.load_model(p);
                    self.tab = Tab::Chat;
                } else {
                    self.inspect_path(p);
                }
            }
        });
    }

    fn ui_server(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            let w = ui.available_width().min(900.0);
            ui.set_max_width(w);
            ui.label(RichText::new("OpenAI-Compatible API Server").font(semibold(22.0)).color(TEXT));
            ui.label(RichText::new("Serve /health, /stats, /v1/models, and /v1/chat/completions (JSON + SSE) straight from the Rust engine.").font(body_font(13.0)).color(TEXT_SEC));
            ui.add_space(16.0);

            accent_card(if self.srv_running { LIME_BORDER } else { BORDER }).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    subtle_pill(
                        ui,
                        if self.srv_running { "LISTENING" } else { "STOPPED" },
                        if self.srv_running { LIME } else { TEXT_SEC },
                        if self.srv_running { LIME_SOFT } else { SURFACE_HI },
                        if self.srv_running { LIME_BORDER } else { BORDER },
                    );
                    if self.srv_running {
                        ui.label(RichText::new(format!("http://{}", self.srv_addr)).font(mono_font(13.0)).color(CYAN));
                        ui.label(RichText::new(format!("· {} requests", self.srv_requests)).font(body_font(12.5)).color(TEXT_SEC));
                    } else if self.loaded.is_none() {
                        ui.label(RichText::new("Load a model first to enable the server.").font(body_font(12.5)).color(RUST));
                    }
                });
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Host").font(body_font(12.5)).color(TEXT_SEC));
                    ui.add_enabled(!self.srv_running, egui::TextEdit::singleline(&mut self.srv_host).desired_width(140.0));
                    ui.add_space(10.0);
                    ui.label(RichText::new("Port").font(body_font(12.5)).color(TEXT_SEC));
                    ui.add_enabled(!self.srv_running, egui::DragValue::new(&mut self.srv_port).range(1024..=65535));
                    ui.add_space(14.0);
                    if self.srv_running {
                        if danger_button(ui, "Stop Server", 112.0).clicked() {
                            self.worker.send(WorkerCmd::StopServer);
                        }
                    } else if self.loaded.is_some() && !self.generating {
                        if primary_button(ui, "Start Server", 112.0).clicked() {
                            self.worker.send(WorkerCmd::StartServer {
                                host: self.srv_host.clone(),
                                port: self.srv_port,
                            });
                        }
                    } else {
                        ui.add_enabled(false, egui::Button::new("Start Server").min_size(Vec2::new(112.0, 32.0)));
                    }
                });
                if let Some(ref e) = self.srv_error {
                    ui.add_space(6.0);
                    ui.label(RichText::new(e).color(RED));
                }
            });

            ui.add_space(14.0);
            let curl_s = format!(
                "curl http://{}:{}/v1/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -d '{{\"messages\":[{{\"role\":\"user\",\"content\":\"What is the capital of France?\"}}],\"max_tokens\":128}}'",
                self.srv_host, self.srv_port
            );
            let py_s = format!(
                "from openai import OpenAI\nclient = OpenAI(base_url=\"http://{}:{}/v1\", api_key=\"local\")\nr = client.chat.completions.create(model=\"local\", messages=[{{\"role\":\"user\",\"content\":\"Hello!\"}}])\nprint(r.choices[0].message.content)",
                self.srv_host, self.srv_port
            );
            for (title, code) in [("cURL", curl_s), ("Python OpenAI SDK", py_s)] {
                surface_card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(title).font(semibold(13.0)).color(TEXT));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ghost_button(ui, "Copy").clicked() {
                                ui.ctx().copy_text(code.clone());
                            }
                        });
                    });
                    ui.add_space(6.0);
                    egui::Frame::new().fill(SURFACE_IN).stroke(Stroke::new(1.0_f32, BORDER)).corner_radius(CornerRadius::same(8)).inner_margin(Margin::same(12)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(code).font(mono_font(11.5)).color(CYAN));
                    });
                });
                ui.add_space(10.0);
            }

            surface_card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("REQUEST LOG").font(semibold(10.0)).color(TEXT_DIM));
                ui.add_space(6.0);
                egui::ScrollArea::vertical().max_height(180.0).stick_to_bottom(true).show(ui, |ui| {
                    if self.srv_logs.is_empty() {
                        ui.label(RichText::new("No HTTP requests yet.").font(body_font(12.0)).color(TEXT_DIM));
                    } else {
                        for line in &self.srv_logs {
                            ui.label(RichText::new(line).font(mono_font(11.5)).color(TEXT_SEC));
                        }
                    }
                });
            });
        });
    }

    fn ui_diagnostics(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            let w = ui.available_width().min(1040.0);
            ui.set_max_width(w);
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new("Diagnostics & Benchmarks").font(semibold(22.0)).color(TEXT));
                    ui.label(RichText::new("Probe CUDA, compile 120 clean-room PTX kernels, verify oracles, and measure GDDR7 / PCIe / NVMe.").font(body_font(13.0)).color(TEXT_SEC));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let idle = !self.diag_busy && !self.generating && !self.loading;
                    if idle {
                        if primary_button(ui, "Run Doctor", 104.0).clicked() {
                            self.diag_busy = true;
                            self.doctor_err = None;
                            self.worker.send(WorkerCmd::RunDoctor { device: self.device });
                        }
                        if secondary_button(ui, "PTX Oracles", 104.0).clicked() {
                            self.diag_busy = true;
                            self.oracles.clear();
                            self.oracles_err = None;
                            self.worker.send(WorkerCmd::RunOracles { device: self.device });
                        }
                        if secondary_button(ui, "Benchmarks", 104.0).clicked() {
                            self.diag_busy = true;
                            self.bench_err = None;
                            self.worker.send(WorkerCmd::RunBench {
                                device: self.device,
                                nvme_file: self.selected_path.clone(),
                            });
                        }
                    } else {
                        ui.spinner();
                        ui.label(RichText::new(&self.status_line).color(CYAN));
                    }
                });
            });
            ui.add_space(16.0);

            if let Some(ref e) = self.doctor_err {
                accent_card(RED).fill(RED_SOFT).show(ui, |ui| { ui.label(RichText::new(e).color(Color32::from_rgb(255, 195, 206))); });
                ui.add_space(10.0);
            }
            if let Some(ref d) = self.doctor {
                accent_card(LIME_BORDER).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("HARDWARE & PTX JIT").font(semibold(10.5)).color(LIME));
                    ui.add_space(8.0);
                    ui.columns(3, |c| {
                        stat_cell(&mut c[0], "GPU", &format!("{} ({} #{})", d.gpu_name, d.sm, d.device_index));
                        stat_cell(&mut c[1], "VRAM", &format!("{} / {}", format_bytes(d.free_vram), format_bytes(d.total_vram)));
                        stat_cell(&mut c[2], "PTX JIT (120 kernels)", &format!("{:.1} ms", d.jit_ms));
                    });
                    ui.add_space(8.0);
                    ui.columns(3, |c| {
                        stat_cell(&mut c[0], "SMs / L2 Cache", &format!("{} SMs · {}", d.sm_count, format_bytes(d.l2_cache_bytes)));
                        stat_cell(&mut c[1], "Theoretical BW", &format!("{:.1} GB/s", d.peak_bw_gbs));
                        stat_cell(&mut c[2], "Driver / RSS", &format!("{} · {}", d.driver_version, format_bytes(d.rss_now)));
                    });
                    ui.add_space(6.0);
                    ui.label(RichText::new(format!("Host RAM: {} available / {} total", format_bytes(d.avail_ram), format_bytes(d.total_ram))).font(mono_font(11.0)).color(TEXT_DIM));
                });
                ui.add_space(12.0);
            }

            if let Some(ref e) = self.bench_err {
                accent_card(RED).fill(RED_SOFT).show(ui, |ui| { ui.label(RichText::new(e).color(Color32::from_rgb(255, 195, 206))); });
                ui.add_space(10.0);
            }
            if let Some(ref b) = self.bench {
                accent_card(CYAN_BORDER).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(format!("BANDWIDTH — {} ({})", b.gpu.gpu_name, b.gpu.sm)).font(semibold(10.5)).color(CYAN));
                    ui.add_space(8.0);
                    let peak = 672.0f32;
                    draw_progress_bar(ui, "GDDR7 Copy (64 MiB v4)", &format!("{:.1} GB/s", b.gpu.vram_bw_gbs), b.gpu.vram_bw_gbs as f32 / peak, LIME);
                    for g in &b.gpu.gemvs {
                        draw_progress_bar(ui, &format!("GEMV {} · {}×{} ({:.1} µs)", g.quant, g.rows, g.cols, g.us), &format!("{:.1} GB/s", g.eff_gbs), g.eff_gbs as f32 / peak, CYAN);
                    }
                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        subtle_pill(ui, &format!("PCIe H2D {:.2} GB/s", b.gpu.pcie_h2d_gbs), CYAN, CYAN_SOFT, CYAN_BORDER);
                        if let Some(nvme) = b.nvme_gbs {
                            let label = match &b.nvme_file {
                                Some(nm) => format!("Direct-NVMe {:.2} GB/s · {nm}", nvme),
                                None => format!("Direct-NVMe {:.2} GB/s (unbuf={})", nvme, b.nvme_unbuffered),
                            };
                            subtle_pill(ui, &label, RUST, RUST_SOFT, RUST_BORDER);
                        }
                    });
                });
                ui.add_space(12.0);
            }

            if !self.oracles.is_empty() {
                let passed = self.oracles.iter().filter(|r| r.passed).count();
                surface_card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(format!("PTX KERNEL ORACLES · {passed}/{} PASSED", self.oracles.len())).font(semibold(10.5)).color(if passed == self.oracles.len() { LIME } else { RED }));
                    ui.add_space(8.0);
                    for r in &self.oracles {
                        ui.horizontal(|ui| {
                            subtle_pill(ui, if r.passed { "PASS" } else { "FAIL" }, if r.passed { LIME } else { RED }, if r.passed { LIME_SOFT } else { RED_SOFT }, if r.passed { LIME_BORDER } else { RED });
                            ui.label(RichText::new(&r.name).font(mono_font(12.0)).color(TEXT));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(RichText::new(&r.detail).font(mono_font(11.0)).color(TEXT_DIM));
                            });
                        });
                    }
                });
            }
            if let Some(ref e) = self.oracles_err {
                accent_card(RED).fill(RED_SOFT).show(ui, |ui| { ui.label(RichText::new(e).color(Color32::from_rgb(255, 195, 206))); });
            }

            if self.doctor.is_none() && self.bench.is_none() && self.oracles.is_empty() && !self.diag_busy {
                surface_card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.vertical_centered(|ui| {
                        ui.add_space(18.0);
                        ui.label(RichText::new("Run Doctor, PTX Oracles, or Benchmarks above to probe your GPU.").font(body_font(13.5)).color(TEXT_SEC));
                        ui.add_space(4.0);
                        ui.label(RichText::new(TAGLINE).font(body_font(12.0)).color(TEXT_DIM));
                        ui.add_space(18.0);
                    });
                });
            }
        });
    }
}

fn compute_rec_ctx_map(models: &[DiscoveredModel]) -> std::collections::HashMap<PathBuf, usize> {
    let mut map = std::collections::HashMap::with_capacity(models.len());
    for m in models {
        if let Ok(rep) = InspectReport::load(&m.path) {
            map.insert(m.path.clone(), rep.recommended_ctx());
        }
    }
    map
}

fn kv_quant_selector(
    ui: &mut egui::Ui,
    kv_quant: &mut KvQuant,
    max_ctx: &mut usize,
    ctx_user_override: bool,
    inspect: Option<&InspectReport>,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("KV Cache").font(body_font(11.6)).color(TEXT_SEC));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for (q, lbl, tip) in [
                (KvQuant::Q4_0, "Q4_0", "4-bit KV cache (~3.6x smaller than f16, unlocks 4K-8K+ ctx on 12 GiB)"),
                (KvQuant::Q8_0, "Q8_0", "8-bit KV cache (~1.9x smaller than f16, near-lossless)"),
                (KvQuant::F16, "F16", "Full FP16 KV cache (fastest fused path on Muse Glimmer)"),
            ] {
                let active = *kv_quant == q;
                if ui.add(
                    egui::Button::new(RichText::new(lbl).font(mono_font(10.0)).color(if active { LIME_INK } else { TEXT_SEC }))
                        .fill(if active { LIME } else { SURFACE_IN })
                        .stroke(Stroke::new(1.0_f32, if active { LIME } else { BORDER }))
                        .corner_radius(CornerRadius::same(5))
                        .min_size(Vec2::new(40.0, 20.0)),
                ).on_hover_text(tip).clicked() {
                    *kv_quant = q;
                    if !ctx_user_override {
                        if let Some(rep) = inspect {
                            *max_ctx = rep.recommended_ctx_for(q);
                        }
                    }
                }
            }
        });
    });
}

fn ctx_preset_row(
    ui: &mut egui::Ui,
    max_ctx: &mut usize,
    user_override: &mut bool,
    inspect: Option<&InspectReport>,
    kv_quant: KvQuant,
    compact: bool,
) {
    let row_btn = |ui: &mut egui::Ui, lbl: &str, active: bool, w: f32| {
        ui.add(
            egui::Button::new(RichText::new(lbl).font(mono_font(10.0)).color(if active { LIME_INK } else { TEXT_SEC }))
                .fill(if active { LIME } else { SURFACE_IN })
                .stroke(Stroke::new(1.0_f32, if active { LIME } else { BORDER }))
                .corner_radius(CornerRadius::same(5))
                .min_size(Vec2::new(w, 21.0)),
        )
    };
    let auto_btn = |ui: &mut egui::Ui, max_ctx: &mut usize, user_override: &mut bool, rep: &InspectReport, w: f32| {
        let rec = rep.recommended_ctx_for(kv_quant);
        let is_auto = !*user_override;
        let lbl = if compact {
            "Auto".to_string()
        } else {
            format!("Auto ({})", format_ctx(rec))
        };
        if ui.add(
            egui::Button::new(RichText::new(lbl).font(mono_font(10.0)).color(if is_auto { CYAN } else { TEXT_DIM }))
                .fill(if is_auto { CYAN_SOFT } else { SURFACE_IN })
                .stroke(Stroke::new(1.0_f32, if is_auto { CYAN_BORDER } else { BORDER }))
                .corner_radius(CornerRadius::same(5))
                .min_size(Vec2::new(w, 21.0)),
        ).on_hover_text(format!("Reset to safe context ({}) tuned for 12 GiB desktop GPUs", format_ctx(rec))).clicked() {
            *max_ctx = rec;
            *user_override = false;
        }
    };

    if compact {
        // Balanced 2x5 grid inside 284px Inspector drawer (zero orphan chip, zero double-lime!)
        let gap = 4.0_f32;
        let cw = ((ui.available_width() - gap * 4.0) / 5.0).max(34.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (lbl, val) in [("512", 512usize), ("1K", 1024), ("2K", 2048), ("4K", 4096), ("8K", 8192)] {
                if row_btn(ui, lbl, *max_ctx == val, cw).clicked() {
                    *max_ctx = val;
                    *user_override = true;
                }
            }
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (lbl, val) in [("16K", 16_384usize), ("32K", 32_768), ("64K", 65_536), ("128K", 131_072)] {
                if row_btn(ui, lbl, *max_ctx == val, cw).clicked() {
                    *max_ctx = val;
                    *user_override = true;
                }
            }
            if let Some(rep) = inspect {
                auto_btn(ui, max_ctx, user_override, rep, cw);
            }
        });
    } else {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            if let Some(rep) = inspect {
                auto_btn(ui, max_ctx, user_override, rep, 76.0);
            }
            for (lbl, val) in [
                ("512", 512usize),
                ("1K", 1024),
                ("2K", 2048),
                ("4K", 4096),
                ("8K", 8192),
                ("16K", 16_384),
                ("32K", 32_768),
                ("64K", 65_536),
                ("128K", 131_072),
            ] {
                if row_btn(ui, lbl, *max_ctx == val, 42.0).clicked() {
                    *max_ctx = val;
                    *user_override = true;
                }
            }
        });
    }
}

fn compact_icon_btn(
    ui: &mut egui::Ui,
    icon: Icon,
    label: &str,
    fg: Color32,
    fill: Color32,
    border: Color32,
) -> egui::Response {
    let w = (label.chars().count() as f32 * 6.5 + 32.0).max(58.0);
    let (r, resp) = ui.allocate_exact_size(Vec2::new(w, 25.0), Sense::click());
    let bg = if resp.hovered() && fill != LIME { SURFACE_HI } else { fill };
    let p = ui.painter();
    p.rect_filled(r, CornerRadius::same(6), bg);
    p.rect_stroke(r, CornerRadius::same(6), Stroke::new(1.0_f32, border), StrokeKind::Inside);
    paint_icon(
        p,
        egui::Rect::from_min_size(egui::Pos2::new(r.min.x + 8.0, r.center().y - 5.5), Vec2::splat(11.0)),
        icon,
        fg,
    );
    p.text(
        egui::Pos2::new(r.min.x + 23.0, r.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        semibold(11.0),
        fg,
    );
    resp
}

fn topbar_toggle_pill(
    ui: &mut egui::Ui,
    icon: Icon,
    label: &str,
    active: bool,
    fg_active: Color32,
    bg_active: Color32,
    border_active: Color32,
) -> egui::Response {
    let text_w = label.chars().count() as f32 * 6.8;
    let w = (text_w + 38.0).max(78.0);
    let (r, resp) = ui.allocate_exact_size(Vec2::new(w, 29.0), Sense::click());
    let bg = if active {
        bg_active
    } else if resp.hovered() {
        SURFACE_HI
    } else {
        Color32::TRANSPARENT
    };
    let border = if active {
        border_active
    } else if resp.hovered() {
        BORDER_HI
    } else {
        BORDER
    };
    let fg = if active { fg_active } else { TEXT_SEC };
    let p = ui.painter();
    p.rect_filled(r, CornerRadius::same(8), bg);
    p.rect_stroke(r, CornerRadius::same(8), Stroke::new(1.0_f32, border), StrokeKind::Inside);
    paint_icon(
        p,
        egui::Rect::from_min_size(egui::Pos2::new(r.min.x + 10.0, r.center().y - 6.5), Vec2::splat(13.0)),
        icon,
        fg,
    );
    p.text(
        egui::Pos2::new(r.min.x + 28.0, r.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        semibold(11.8),
        fg,
    );
    resp
}

/// Obsidian syntax-highlighted code card with language badge, Copy, and Open in Canvas actions.
/// Returns `(copy_clicked, open_canvas_clicked)`.
fn draw_code_card(
    ui: &mut egui::Ui,
    blk: &CodeBlock,
    streaming: bool,
    copied: bool,
    salt: &str,
) -> (bool, bool) {
    let mut copy_clicked = false;
    let mut canvas_clicked = false;
    let accent = lang_accent(&blk.lang);
    let lines_n = blk.code.lines().count().max(1);

    egui::Frame::new()
        .fill(SURFACE_IN)
        .stroke(Stroke::new(1.0_f32, if streaming { CYAN_BORDER } else { BORDER_HI }))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            // Header strip
            egui::Frame::new()
                .fill(Color32::from_rgb(18, 23, 32))
                .corner_radius(CornerRadius { nw: 10, ne: 10, sw: 0, se: 0 })
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        status_dot(ui, accent, 7.0);
                        ui.label(RichText::new(lang_display_name(&blk.lang)).font(semibold(11.5)).color(TEXT));
                        ui.label(RichText::new(format!("· {lines_n} {}", if lines_n == 1 { "line" } else { "lines" })).font(mono_font(10.0)).color(TEXT_DIM));
                        if streaming {
                            subtle_pill(ui, "STREAMING", CYAN, CYAN_SOFT, CYAN_BORDER);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            if ui.add(
                                egui::Button::new(RichText::new("Canvas").font(semibold(10.6)).color(CYAN))
                                    .fill(CYAN_SOFT)
                                    .stroke(Stroke::new(1.0_f32, CYAN_BORDER))
                                    .corner_radius(CornerRadius::same(5))
                                    .min_size(Vec2::new(52.0, 21.0)),
                            ).on_hover_text("Open in Code Canvas to preview, edit, or save").clicked() {
                                canvas_clicked = true;
                            }
                            if ui.add(
                                egui::Button::new(RichText::new(if copied { "Copied!" } else { "Copy" }).font(semibold(10.6)).color(if copied { LIME_INK } else { TEXT_SEC }))
                                    .fill(if copied { LIME } else { SURFACE })
                                    .stroke(Stroke::new(1.0_f32, if copied { LIME } else { BORDER }))
                                    .corner_radius(CornerRadius::same(5))
                                    .min_size(Vec2::new(48.0, 21.0)),
                            ).clicked() {
                                copy_clicked = true;
                            }
                        });
                    });
                });

            // Code body with subtle line numbers + horizontal scroll
            egui::Frame::new()
                .fill(SURFACE_IN)
                .corner_radius(CornerRadius { nw: 0, ne: 0, sw: 10, se: 10 })
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    egui::ScrollArea::horizontal().id_salt(salt).show(ui, |ui| {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = 12.0;
                            ui.label(RichText::new(line_numbers_text(lines_n)).font(mono_font(12.0)).color(Color32::from_rgb(70, 82, 102)));
                            let job = highlight_code_layout(&blk.code, &blk.lang, mono_font(12.0));
                            ui.add(egui::Label::new(job).selectable(true).wrap_mode(egui::TextWrapMode::Extend));
                        });
                    });
                });
        });

    (copy_clicked, canvas_clicked)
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

fn kv_row(ui: &mut egui::Ui, k: &str, v: &str, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(k).font(body_font(11.8)).color(TEXT_DIM));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(v).font(mono_font(11.5)).color(color));
        });
    });
}

fn stat_cell(ui: &mut egui::Ui, k: &str, v: &str) {
    ui.vertical(|ui| {
        ui.label(RichText::new(k).font(body_font(10.5)).color(TEXT_DIM));
        ui.label(RichText::new(v).font(mono_font(13.0)).color(TEXT));
    });
}

fn legend_chip(ui: &mut egui::Ui, color: Color32, text: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        status_dot(ui, color, 8.0);
        ui.label(RichText::new(text).font(mono_font(11.2)).color(TEXT_SEC));
    });
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let head: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

impl eframe::App for LmxApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.dark_caption_applied {
            enable_dark_titlebar();
            self.dark_caption_applied = true;
        }
        self.drain_events();
        self.frame_tick = self.frame_tick.wrapping_add(1);
        if self.frame_tick % 120 == 0 {
            let (t, _) = system_ram_bytes();
            self.sys_total_ram = t;
        }
        if self.loading || self.diag_busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(60));
        } else if self.generating {
            // Worker throttles GenToken repaints to ~16 Hz; keep a gentle fallback for prefill spinner.
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }

        // Sidebar FIRST (full height), then TopBar + Canvas / Settings Drawer + Chat Composer, then CentralPanel!
        self.ui_sidebar(ctx);
        self.ui_topbar(ctx);
        self.ui_canvas_panel(ctx);
        self.ui_settings_drawer(ctx);
        self.ui_composer_panel(ctx);

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(CANVAS_BG).inner_margin(Margin::symmetric(24, 18)))
            .show(ctx, |ui| match self.tab {
                Tab::Chat => self.ui_chat(ui),
                Tab::Models => self.ui_models(ui),
                Tab::Server => self.ui_server(ui),
                Tab::Diagnostics => self.ui_diagnostics(ui),
            });
    }
}

fn main() -> eframe::Result<()> {
    let icon = make_window_icon();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LLM Maxxer — Big models. Tiny RAM. Pure Rust.")
            .with_inner_size([1320.0, 840.0])
            .with_min_inner_size([960.0, 620.0])
            .with_icon(icon),
        ..Default::default()
    };
    eframe::run_native("LLM Maxxer", options, Box::new(|cc| Ok(Box::new(LmxApp::new(cc)))))
}
