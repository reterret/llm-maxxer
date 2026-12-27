//! LLM Maxxer Desktop — Flagship pure-Rust native GUI (`eframe`/`egui` + native OS fonts).
//! Big models. Tiny RAM. Pure Rust.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod diagnostics;
mod theme;
mod util;
mod worker;

use crate::diagnostics::{DoctorReport, GuiBenchReport, OracleResult};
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
use crate::util::{discover_local_models, DiscoveredModel, InspectReport, UniversalThinkSplitter};
use crate::worker::{LoadedModelInfo, WorkerCmd, WorkerEvent, WorkerHandle};
use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Sense, Stroke, StrokeKind, Vec2};
use lmx_core::planner::{current_rss_bytes, format_bytes, peak_rss_bytes, system_ram_bytes, MemoryTierPlan, TierConfig};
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
enum MsgRole {
    User,
    Assistant,
}

struct UiMessage {
    role: MsgRole,
    content: String,
    reasoning: String,
    show_reasoning: bool,
    stats: Option<GenStats>,
    cancelled: bool,
}

struct LmxApp {
    worker: WorkerHandle,
    tab: Tab,
    show_settings: bool,
    dark_caption_applied: bool,

    // Settings / RunOptions
    device: i32,
    vram_budget_mb: u64,
    ram_cap_mb: u64,
    max_ctx: usize,
    direct_io: bool,
    use_chat_template: bool,
    n_predict: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repeat_penalty: f32,

    // Model state
    discovered: Vec<DiscoveredModel>,
    selected_path: Option<PathBuf>,
    inspect: Option<InspectReport>,
    inspect_error: Option<String>,
    loaded: Option<LoadedModelInfo>,
    loading: bool,
    status_line: String,
    last_error: Option<String>,

    // Chat state
    messages: Vec<UiMessage>,
    composer: String,
    generating: bool,
    splitter: UniversalThinkSplitter,
    tok_spark: Vec<f32>,
    live_tok_s: f32,
    live_stats: Option<GenStats>,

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
    frame_tick: u64,
}

impl LmxApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_theme(&cc.egui_ctx);
        let discovered = discover_local_models();
        let selected_path = discovered.first().map(|m| m.path.clone());
        let (inspect, inspect_error) = match &selected_path {
            Some(p) => match InspectReport::load(p) {
                Ok(r) => (Some(r), None),
                Err(e) => (None, Some(e)),
            },
            None => (None, None),
        };
        let (sys_total_ram, _) = system_ram_bytes();
        let worker = WorkerHandle::spawn(cc.egui_ctx.clone());

        Self {
            worker,
            tab: Tab::Chat,
            show_settings: false, // Clean spacious chat by default; toggleable Inspector drawer!
            dark_caption_applied: false,
            device: 0,
            vram_budget_mb: 10_600,
            ram_cap_mb: 512,
            max_ctx: 8192,
            direct_io: true,
            use_chat_template: true,
            n_predict: 256,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            discovered,
            selected_path,
            inspect,
            inspect_error,
            loaded: None,
            loading: false,
            status_line: "Ready".into(),
            last_error: None,
            messages: Vec::new(),
            composer: String::new(),
            generating: false,
            splitter: UniversalThinkSplitter::default(),
            tok_spark: Vec::new(),
            live_tok_s: 0.0,
            live_stats: None,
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
                    self.selected_path = Some(info.path.clone());
                    self.loaded = Some(info);
                    self.status_line = format!("Loaded in {elapsed_s:.2}s");
                }
                WorkerEvent::ModelUnloaded => {
                    self.loading = false;
                    self.generating = false;
                    self.loaded = None;
                    self.live_stats = None;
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
                        last.stats = Some(stats.clone());
                        last.cancelled = cancelled;
                        if !last.reasoning.is_empty() && !last.content.is_empty() {
                            last.show_reasoning = false;
                        }
                    }
                    self.live_tok_s = stats.decode_tok_s as f32;
                    self.live_stats = Some(stats);
                }
                WorkerEvent::GenError(e) => {
                    self.generating = false;
                    self.last_error = Some(e);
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

                ui.add_space(18.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("MODELS").font(semibold(10.0)).color(TEXT_DIM));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (ir, resp) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::click());
                        paint_icon(ui.painter(), ir.shrink(2.0), Icon::Refresh, if resp.hovered() { TEXT } else { TEXT_DIM });
                        if resp.on_hover_text("Rescan local GGUF folders").clicked() {
                            self.discovered = discover_local_models();
                        }
                    });
                });
                ui.add_space(6.0);

                // Compact clean model list sized strictly to leave room for the compact RSS card
                let footer_reserve = if self.loaded.is_some() { 154.0 } else { 112.0 };
                let list_h = (ui.available_height() - footer_reserve).max(90.0);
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

                // Push compact RSS card to bottom with exact fixed height (no stretching!)
                let rem = (ui.available_height() - footer_reserve + 10.0).max(0.0);
                ui.add_space(rem);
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
                        draw_progress_bar(
                            ui,
                            "VRAM",
                            &format!("{:.0}/{:.0} MiB", info.vram_used_mb, info.vram_total_mb),
                            (info.vram_used_mb / info.vram_total_mb.max(1.0)) as f32,
                            LIME,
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
                            let (r, resp) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::click());
                            let active = self.show_settings;
                            ui.painter().rect_filled(r, CornerRadius::same(7), if active { SURFACE_HI } else if resp.hovered() { SURFACE } else { Color32::TRANSPARENT });
                            if active {
                                ui.painter().rect_stroke(r, CornerRadius::same(7), Stroke::new(1.0_f32, BORDER_HI), StrokeKind::Inside);
                            }
                            paint_icon(ui.painter(), r.shrink(6.0), Icon::Panel, if active { LIME } else { TEXT_SEC });
                            if resp.on_hover_text("Toggle Telemetry & Settings Drawer").clicked() {
                                self.show_settings = !self.show_settings;
                            }
                        }

                        if ghost_icon_button(ui, Icon::Folder, "Open GGUF").clicked() {
                            if self.browse_gguf().is_some() {
                                self.tab = Tab::Models;
                            }
                        }

                        if self.srv_running {
                            subtle_pill(ui, &format!("API {}", self.srv_addr), LIME, LIME_SOFT, LIME_BORDER);
                        }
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
                        draw_sparkline(ui, &self.tok_spark, LIME, 52.0);
                        ui.add_space(8.0);
                        if let Some(ref st) = self.live_stats {
                            let hit_tot = st.expert_vram_hits + st.expert_vram_misses;
                            let hit_s = if hit_tot > 0 {
                                format!("{:.1}%", st.expert_vram_hits as f64 * 100.0 / hit_tot as f64)
                            } else {
                                "Full VRAM".into()
                            };
                            kv_row(ui, "Prefill", &format!("{:.1} tok/s", st.prefill_tok_s), TEXT);
                            kv_row(ui, "VRAM", &format!("{:.0}/{:.0} MiB", st.vram_used_mb, st.vram_total_mb), TEXT);
                            kv_row(ui, "Peak RSS", &format!("{:.1} MiB", st.peak_rss_mb), CYAN);
                            kv_row(ui, "Expert Hit", &hit_s, LIME);
                            kv_row(ui, "NVMe Read", &format!("{:.2} MiB", st.nvme_streamed_mb), RUST);
                        } else {
                            ui.label(RichText::new("Send a message to stream live telemetry.").font(body_font(11.5)).color(TEXT_DIM));
                        }
                    });

                    ui.add_space(16.0);
                    ui.label(RichText::new("MEMORY TIERS").font(semibold(10.5)).color(TEXT_DIM));
                    ui.add_space(6.0);
                    surface_card().inner_margin(Margin::same(13)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.spacing_mut().item_spacing.y = 6.0;
                        ui_slider_u64(ui, "s_vram", "VRAM Budget", &mut self.vram_budget_mb, 2048..=24_576, 256, " MiB", LIME);
                        ui_slider_u64(ui, "s_ram", "Hard RAM Cap", &mut self.ram_cap_mb, 256..=4096, 64, " MiB", CYAN);
                        ui_slider_usize(ui, "s_ctx", "Context Length", &mut self.max_ctx, 512..=131_072, 512, "", VIOLET);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                            for (lbl, val) in [("4K", 4096usize), ("8K", 8192), ("16K", 16_384), ("32K", 32_768), ("64K", 65_536), ("128K", 131_072)] {
                                let active = self.max_ctx == val;
                                if ui.add(
                                    egui::Button::new(RichText::new(lbl).font(mono_font(10.0)).color(if active { LIME_INK } else { TEXT_SEC }))
                                        .fill(if active { LIME } else { SURFACE_IN })
                                        .stroke(Stroke::new(1.0_f32, if active { LIME } else { BORDER }))
                                        .corner_radius(CornerRadius::same(5))
                                        .min_size(Vec2::new(34.0, 20.0)),
                                ).clicked() {
                                    self.max_ctx = val;
                                }
                            }
                        });
                        ui.add_space(4.0);
                        ui_toggle(ui, &mut self.direct_io, "Direct-NVMe I/O");
                        ui_toggle(ui, &mut self.use_chat_template, "Chat Template");
                        if let Some(ref p) = self.selected_path.clone() {
                            ui.add_space(6.0);
                            if ui.add_enabled(!self.loading && !self.generating, egui::Button::new(RichText::new("Reload Model").font(semibold(12.2)).color(TEXT)).fill(SURFACE_HI).stroke(Stroke::new(1.0_f32, BORDER_HI)).min_size(Vec2::new(ui.available_width(), 29.0))).clicked() {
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
                                    if let Some(ref info) = self.loaded {
                                        ui.label(
                                            RichText::new(format!("{} · max {} tok · temp {:.2}", info.arch, self.n_predict, self.temperature))
                                                .font(mono_font(10.8))
                                                .color(TEXT_DIM),
                                        );
                                    } else {
                                        ui.label(RichText::new("Enter to send · Shift+Enter newline").font(body_font(11.5)).color(TEXT_DIM));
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
                                            if ghost_button(ui, "Clear").clicked() {
                                                self.messages.clear();
                                                self.tok_spark.clear();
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
                                for idx in 0..msg_len {
                                    let is_last = idx + 1 == msg_len;
                                    let m = &mut self.messages[idx];
                                    match m.role {
                                        MsgRole::User => {
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                                                egui::Frame::new()
                                                    .fill(Color32::from_rgb(25, 34, 49))
                                                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(42, 56, 78)))
                                                    .corner_radius(CornerRadius::same(14))
                                                    .inner_margin(Margin::symmetric(16, 11))
                                                    .show(ui, |ui| {
                                                        ui.set_max_width((max_col * 0.72).max(200.0));
                                                        ui.add(egui::Label::new(RichText::new(&m.content).font(body_font(14.0)).color(TEXT)).wrap());
                                                    });
                                            });
                                        }
                                        MsgRole::Assistant => {
                                            // Clean unboxed editorial prose directly on canvas!
                                            ui.horizontal(|ui| {
                                                status_dot(ui, LIME, 8.0);
                                                ui.label(RichText::new("LLM Maxxer").font(semibold(12.5)).color(TEXT));
                                                if m.cancelled {
                                                    subtle_pill(ui, "STOPPED", RUST, RUST_SOFT, RUST_BORDER);
                                                }
                                                if let Some(ref st) = m.stats {
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{:.1} tok/s · {} tok · {:.0} MiB RSS",
                                                            st.decode_tok_s, st.generated_tokens, st.rss_mb
                                                        ))
                                                        .font(mono_font(10.8))
                                                        .color(TEXT_DIM),
                                                    );
                                                }
                                            });

                                            if !m.reasoning.is_empty() {
                                                ui.add_space(6.0);
                                                let label = if m.show_reasoning { "Hide thinking" } else { "Show thinking" };
                                                if ui.add(egui::Button::new(RichText::new(format!("{label} ({} chars)", m.reasoning.len())).font(semibold(11.5)).color(VIOLET)).fill(Color32::TRANSPARENT).stroke(Stroke::NONE)).clicked() {
                                                    m.show_reasoning = !m.show_reasoning;
                                                }
                                                if m.show_reasoning {
                                                    egui::Frame::new()
                                                        .fill(SURFACE_IN)
                                                        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 44, 82)))
                                                        .corner_radius(CornerRadius::same(8))
                                                        .inner_margin(Margin::symmetric(14, 10))
                                                        .show(ui, |ui| {
                                                            ui.set_width(ui.available_width());
                                                            ui.add(egui::Label::new(RichText::new(&m.reasoning).font(body_font(12.5)).color(TEXT_SEC)).wrap());
                                                        });
                                                }
                                            }

                                            ui.add_space(6.0);
                                            if m.content.is_empty() && m.reasoning.is_empty() && self.generating && is_last {
                                                ui.horizontal(|ui| {
                                                    ui.spinner();
                                                    ui.label(RichText::new("Prefilling & streaming tokens...").font(body_font(13.0)).color(TEXT_SEC));
                                                });
                                            } else {
                                                ui.add(egui::Label::new(RichText::new(&m.content).font(body_font(14.5)).color(TEXT)).selectable(true).wrap());
                                            }
                                        }
                                    }
                                    ui.add_space(22.0);
                                }
                            }
                        },
                    );
                });
            });
    }

    fn ui_chat_welcome(&mut self, ui: &mut egui::Ui, max_col: f32) {
        ui.add_space(48.0);
        ui.vertical_centered(|ui| {
            draw_logo(ui, 56.0);
            ui.add_space(16.0);
            ui.label(RichText::new("Run big models on tiny RAM.").font(semibold(28.0)).color(TEXT));
            ui.add_space(4.0);
            ui.label(
                RichText::new("Native Blackwell PTX engine · Unbuffered Direct-NVMe streaming · Zero Electron")
                    .font(body_font(13.5))
                    .color(TEXT_SEC),
            );
        });
        ui.add_space(34.0);

        if self.loaded.is_none() {
            ui.label(RichText::new("QUICK LOAD").font(semibold(10.5)).color(TEXT_DIM));
            ui.add_space(8.0);
            let mut to_load: Option<PathBuf> = None;
            let items: Vec<DiscoveredModel> = self.discovered.iter().take(4).cloned().collect();
            let _ = max_col;
            for chunk in items.chunks(2) {
                ui.columns(2, |cols| {
                    for (ci, m) in chunk.iter().enumerate() {
                        surface_card().inner_margin(Margin::symmetric(14, 13)).show(&mut cols[ci], |ui| {
                            ui.set_width(ui.available_width());
                            ui.set_min_height(46.0);
                            ui.horizontal_centered(|ui| {
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 3.0;
                                    ui.label(RichText::new(truncate_chars(&m.display_name, 30)).font(semibold(13.0)).color(TEXT));
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 5.0;
                                        ui.label(RichText::new(format_bytes(m.size_bytes)).font(mono_font(11.0)).color(CYAN));
                                        ui.label(RichText::new(format!("· {}", m.source)).font(body_font(11.0)).color(TEXT_DIM));
                                    });
                                });
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.add_enabled(
                                        !self.loading,
                                        egui::Button::new(RichText::new("Load").font(semibold(12.0)).color(LIME_INK))
                                            .fill(LIME)
                                            .stroke(Stroke::NONE)
                                            .corner_radius(CornerRadius::same(7))
                                            .min_size(Vec2::new(56.0, 28.0)),
                                    ).clicked() {
                                        to_load = Some(m.path.clone());
                                    }
                                });
                            });
                        });
                    }
                });
                ui.add_space(10.0);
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
                    }
                });
            });
            ui.add_space(16.0);

            surface_card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.columns(2, |cols| {
                    ui_slider_u64(&mut cols[0], "m_vram", "VRAM Budget", &mut self.vram_budget_mb, 2048..=24_576, 256, " MiB", LIME);
                    ui_slider_u64(&mut cols[1], "m_ram", "Hard Host RAM Cap", &mut self.ram_cap_mb, 256..=4096, 64, " MiB", CYAN);
                });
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
                let plan = MemoryTierPlan::compute(
                    rep.trunk_bytes,
                    rep.expert_total_bytes,
                    rep.expert_slot_bytes,
                    rep.total_experts,
                    TierConfig {
                        vram_budget_bytes: self.vram_budget_mb * 1024 * 1024,
                        ram_cap_bytes: self.ram_cap_mb * 1024 * 1024,
                        kv_reserve_bytes: 256 * 1024 * 1024,
                        workspace_reserve_bytes: 256 * 1024 * 1024,
                    },
                );
                accent_card(if plan.full_vram() { LIME_BORDER } else { CYAN_BORDER }).show(ui, |ui| {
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
                        stat_cell(&mut c[0], "Shards", &format!("{} (GGUF v{})", rep.shards, rep.version));
                        stat_cell(&mut c[1], "Tensors", &rep.tensor_count.to_string());
                        stat_cell(&mut c[2], "Experts", &if rep.expert_count > 0 { format!("{} ({} active)", rep.expert_count, rep.expert_used) } else { "Dense".into() });
                        stat_cell(&mut c[3], "Mode", if plan.full_vram() { "Full VRAM" } else { "Hybrid SSD" });
                    });
                    ui.add_space(16.0);
                    draw_tier_bar(ui, 30.0, plan.trunk_bytes, plan.vram_expert_bytes, plan.ram_expert_bytes, plan.nvme_only_bytes);
                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        legend_chip(ui, VIOLET, &format!("Trunk {}", format_bytes(plan.trunk_bytes)));
                        legend_chip(ui, LIME, &format!("VRAM {} exp ({})", plan.vram_expert_slots, format_bytes(plan.vram_expert_bytes)));
                        legend_chip(ui, CYAN, &format!("RAM {} exp ({})", plan.ram_expert_slots, format_bytes(plan.ram_expert_bytes)));
                        legend_chip(ui, RUST, &format!("NVMe {} exp ({})", plan.nvme_only_experts, format_bytes(plan.nvme_only_bytes)));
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
                    ui.label(RichText::new("Probe CUDA, compile 34 clean-room PTX kernels, verify oracles, and measure GDDR7 / PCIe / NVMe.").font(body_font(13.0)).color(TEXT_SEC));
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
                        stat_cell(&mut c[2], "PTX JIT (34 kernels)", &format!("{:.1} ms", d.jit_ms));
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
        if self.generating || self.loading || self.diag_busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(45));
        }

        // Sidebar FIRST (full height), then TopBar + Settings Drawer + Chat Composer, then CentralPanel!
        self.ui_sidebar(ctx);
        self.ui_topbar(ctx);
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
