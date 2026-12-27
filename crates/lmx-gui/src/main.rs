//! LLM Maxxer Desktop — Pure-Rust native GUI (`eframe`/`egui`, zero Electron, zero WebView2).
//! Big models. Tiny RAM. Pure Rust.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod diagnostics;
mod theme;
mod util;
mod worker;

use crate::diagnostics::{DoctorReport, GuiBenchReport, OracleResult};
use crate::theme::{
    accent_card_frame, apply_theme, card_frame, danger_button, draw_logo, draw_progress_bar,
    draw_sparkline, draw_tier_bar, make_window_icon, pill, primary_button, BG_BASE, BG_CARD,
    BG_INPUT, BG_PANEL, CYAN, CYAN_BG, DIM, LIME, LIME_BG, LINE, MUTED, RED, RUST, RUST_BG, TEXT,
    VIOLET,
};
use crate::util::{discover_local_models, DiscoveredModel, InspectReport, UniversalThinkSplitter};
use crate::worker::{LoadedModelInfo, WorkerCmd, WorkerEvent, WorkerHandle};
use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke, Vec2};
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

    // Cached host RAM
    sys_total_ram: u64,
    sys_avail_ram: u64,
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
        let (sys_total_ram, sys_avail_ram) = system_ram_bytes();
        let worker = WorkerHandle::spawn(cc.egui_ctx.clone());

        Self {
            worker,
            tab: Tab::Chat,
            show_settings: true,
            device: 0,
            vram_budget_mb: 10_600,
            ram_cap_mb: 512,
            max_ctx: 2048,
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
            status_line: "Ready — select or load a GGUF model to begin.".into(),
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
            sys_avail_ram,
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
                    self.status_line = format!("Model loaded in {elapsed_s:.2}s.");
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
                WorkerEvent::OracleProgress(r) => {
                    self.oracles.push(r);
                }
                WorkerEvent::OraclesDone(res) => {
                    self.diag_busy = false;
                    if let Err(e) = res {
                        self.oracles_err = Some(e);
                    } else {
                        self.oracles_err = None;
                    }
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
            self.last_error = Some("Load a GGUF model first (click one on the welcome screen or Models tab).".into());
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

    fn ui_sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("lmx_sidebar")
            .resizable(false)
            .exact_width(228.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .inner_margin(Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    draw_logo(ui, 36.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            ui.label(RichText::new("LLM ").size(16.5).strong().color(TEXT));
                            ui.label(RichText::new("Maxxer").size(16.5).strong().color(LIME));
                        });
                        ui.label(RichText::new("Desktop v0.1.0 • Pure Rust").size(10.0).color(MUTED));
                    });
                });

                ui.add_space(16.0);
                let nav_items = [
                    (Tab::Chat, "Chat Studio"),
                    (Tab::Models, "Models & Inspector"),
                    (Tab::Server, "OpenAI API Server"),
                    (Tab::Diagnostics, "Diagnostics & Bench"),
                ];
                for (tab, label) in nav_items {
                    let active = self.tab == tab;
                    let fill = if active { LIME_BG } else { Color32::TRANSPARENT };
                    let stroke = if active {
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(140, 255, 0, 110))
                    } else {
                        Stroke::NONE
                    };
                    let fg = if active { LIME } else { MUTED };
                    let btn = egui::Button::new(RichText::new(label).size(13.0).strong().color(fg))
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(CornerRadius::same(8))
                        .min_size(Vec2::new(ui.available_width(), 34.0));
                    if ui.add(btn).clicked() {
                        self.tab = tab;
                    }
                }

                ui.add_space(14.0);
                ui.separator();
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    ui.label(RichText::new("LOCAL GGUFS").size(10.0).strong().color(DIM));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Scan").clicked() {
                            self.discovered = discover_local_models();
                        }
                    });
                });
                ui.add_space(4.0);

                egui::ScrollArea::vertical().max_height(210.0).show(ui, |ui| {
                    let mut load_clicked: Option<PathBuf> = None;
                    for m in &self.discovered {
                        let is_loaded = self.loaded.as_ref().map(|l| l.path == m.path).unwrap_or(false);
                        let is_sel = self.selected_path.as_ref().map(|p| p == &m.path).unwrap_or(false);
                        let bg = if is_loaded {
                            LIME_BG
                        } else if is_sel {
                            BG_CARD
                        } else {
                            Color32::TRANSPARENT
                        };
                        let border = if is_loaded {
                            Color32::from_rgba_unmultiplied(140, 255, 0, 100)
                        } else {
                            LINE
                        };
                        let resp = egui::Frame::new()
                            .fill(bg)
                            .stroke(Stroke::new(1.0_f32, border))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                let short = if m.display_name.len() > 26 {
                                    format!("{}…", &m.display_name[..25])
                                } else {
                                    m.display_name.clone()
                                };
                                ui.label(
                                    RichText::new(short)
                                        .size(11.5)
                                        .strong()
                                        .color(if is_loaded { LIME } else { TEXT }),
                                );
                                ui.label(
                                    RichText::new(format!("{} • {}", format_bytes(m.size_bytes), m.source))
                                        .size(10.0)
                                        .color(MUTED),
                                );
                            })
                            .response
                            .interact(egui::Sense::click());
                        if resp.clicked() {
                            load_clicked = Some(m.path.clone());
                        }
                    }
                    if let Some(p) = load_clicked {
                        self.inspect_path(p.clone());
                        self.tab = Tab::Models;
                    }
                    if self.discovered.is_empty() {
                        ui.label(RichText::new("No .gguf found automatically.\nUse Open GGUF to browse.").size(11.0).color(DIM));
                    }
                });

                // Bottom pinned telemetry card
                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    ui.label(RichText::new("The Unlicense • Zero Electron").size(10.0).color(DIM));
                    ui.add_space(4.0);
                    let rss_mb = current_rss_bytes() as f64 / (1024.0 * 1024.0);
                    let peak_mb = peak_rss_bytes() as f64 / (1024.0 * 1024.0);
                    card_frame().inner_margin(Margin::same(10)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        let cap_f = self.ram_cap_mb.max(1) as f32;
                        draw_progress_bar(
                            ui,
                            "Host RSS / Cap",
                            &format!("{rss_mb:.0}/{:.0} MiB", cap_f),
                            rss_mb as f32 / cap_f,
                            if rss_mb > self.ram_cap_mb as f64 * 1.05 { RUST } else { CYAN },
                        );
                        ui.label(
                            RichText::new(format!("Peak {peak_mb:.1} MiB • Sys {}", format_bytes(self.sys_total_ram)))
                                .size(9.5)
                                .monospace()
                                .color(DIM),
                        );
                        if let Some(ref info) = self.loaded {
                            ui.add_space(4.0);
                            draw_progress_bar(
                                ui,
                                "VRAM Used",
                                &format!("{:.0}/{:.0} MiB", info.vram_used_mb, info.vram_total_mb),
                                (info.vram_used_mb / info.vram_total_mb.max(1.0)) as f32,
                                LIME,
                            );
                            ui.add_space(4.0);
                            if ui.add_enabled(!self.generating && !self.loading, egui::Button::new(RichText::new("Unload Model").size(11.0)).min_size(Vec2::new(ui.available_width(), 24.0))).clicked() {
                                self.worker.send(WorkerCmd::UnloadModel);
                            }
                        } else if self.srv_running {
                            pill(ui, "SERVER LIVE", LIME, LIME_BG);
                        }
                    });
                });
            });
    }

    fn ui_topbar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("lmx_topbar")
            .exact_height(50.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .inner_margin(Margin::symmetric(16, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    if let Some(ref info) = self.loaded {
                        pill(
                            ui,
                            if info.is_hybrid { "HYBRID SSD STREAM" } else { "FULL VRAM" },
                            if info.is_hybrid { CYAN } else { LIME },
                            if info.is_hybrid { CYAN_BG } else { LIME_BG },
                        );
                        ui.label(RichText::new(&info.model_name).strong().color(TEXT))
                            .on_hover_text(format!(
                                "{}\nGPU: {} ({})\nCtx: {} | Load RSS: {:.1} MiB / cap {} MiB",
                                info.summary, info.gpu_name, info.sm, info.max_ctx, info.rss_mb, info.ram_cap_mb
                            ));
                        ui.label(RichText::new(format!("{} • {}", info.arch, info.sm)).size(11.5).monospace().color(MUTED));
                        if info.unbuffered {
                            pill(ui, "DIRECT-NVME", RUST, RUST_BG);
                        }
                    } else if self.loading {
                        ui.spinner();
                        ui.label(RichText::new(&self.status_line).color(CYAN));
                    } else {
                        pill(ui, "IDLE", MUTED, BG_CARD);
                        ui.label(RichText::new(TAGLINE).color(MUTED));
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.tab == Tab::Chat {
                            let label = if self.show_settings { "Hide Inspector" } else { "Inspector" };
                            if ui.button(label).clicked() {
                                self.show_settings = !self.show_settings;
                            }
                        }
                        if ui.add_enabled(!self.loading && !self.generating, egui::Button::new("Open GGUF...")).clicked() {
                            if let Some(p) = self.browse_gguf() {
                                self.tab = Tab::Models;
                                let _ = p;
                            }
                        }
                        if self.srv_running {
                            pill(ui, &format!("API http://{}", self.srv_addr), LIME, LIME_BG);
                        }
                    });
                });
            });
    }

    fn ui_settings_drawer(&mut self, ctx: &egui::Context) {
        if self.tab != Tab::Chat || !self.show_settings {
            return;
        }
        egui::SidePanel::right("lmx_inspector_drawer")
            .resizable(false)
            .exact_width(276.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .inner_margin(Margin::same(14)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.label(RichText::new("LIVE TELEMETRY").size(10.5).strong().color(LIME));
                    ui.add_space(4.0);
                    card_frame().inner_margin(Margin::same(10)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("{:.1}", self.live_tok_s)).size(24.0).strong().monospace().color(LIME));
                            ui.label(RichText::new("tok/s").size(12.0).color(MUTED));
                        });
                        draw_sparkline(ui, &self.tok_spark, LIME, 46.0);
                        ui.add_space(6.0);
                        if let Some(ref st) = self.live_stats {
                            let hit_tot = st.expert_vram_hits + st.expert_vram_misses;
                            let hit_pct = if hit_tot > 0 {
                                format!("{:.1}% ({}/{})", st.expert_vram_hits as f64 * 100.0 / hit_tot as f64, st.expert_vram_hits, hit_tot)
                            } else {
                                "Full VRAM / Dense".into()
                            };
                            egui::Grid::new("live_stat_grid").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
                                ui.label(RichText::new("Prefill").size(11.0).color(MUTED));
                                ui.label(RichText::new(format!("{:.1} tok/s", st.prefill_tok_s)).size(11.0).monospace().color(TEXT));
                                ui.end_row();
                                ui.label(RichText::new("VRAM").size(11.0).color(MUTED));
                                ui.label(RichText::new(format!("{:.0}/{:.0} MiB", st.vram_used_mb, st.vram_total_mb)).size(11.0).monospace().color(TEXT));
                                ui.end_row();
                                ui.label(RichText::new("Host RSS").size(11.0).color(MUTED));
                                ui.label(RichText::new(format!("{:.1} / {:.1} pk", st.rss_mb, st.peak_rss_mb)).size(11.0).monospace().color(CYAN));
                                ui.end_row();
                                ui.label(RichText::new("Experts").size(11.0).color(MUTED));
                                ui.label(RichText::new(hit_pct).size(11.0).monospace().color(TEXT));
                                ui.end_row();
                                ui.label(RichText::new("NVMe Read").size(11.0).color(MUTED));
                                ui.label(RichText::new(format!("{:.2} MiB", st.nvme_streamed_mb)).size(11.0).monospace().color(RUST));
                                ui.end_row();
                            });
                        } else {
                            ui.label(RichText::new("Send a message to capture live RTX 5070 telemetry.").size(11.0).color(DIM));
                        }
                    });

                    ui.add_space(12.0);
                    ui.label(RichText::new("MEMORY TIERS (ON LOAD)").size(10.5).strong().color(CYAN));
                    ui.add_space(4.0);
                    card_frame().inner_margin(Margin::same(10)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new("VRAM Budget (MiB)").size(11.5).color(MUTED));
                        ui.add(egui::Slider::new(&mut self.vram_budget_mb, 2048..=24_576).step_by(256.0));
                        ui.label(RichText::new("Hard RAM Cap (MiB)").size(11.5).color(MUTED));
                        ui.add(egui::Slider::new(&mut self.ram_cap_mb, 256..=4096).step_by(64.0));
                        ui.label(RichText::new("Context Length").size(11.5).color(MUTED));
                        ui.add(egui::Slider::new(&mut self.max_ctx, 512..=16_384).step_by(512.0));
                        ui.checkbox(&mut self.direct_io, "Direct-NVMe Unbuffered I/O");
                        ui.checkbox(&mut self.use_chat_template, "Apply Chat Template");
                        if let Some(ref p) = self.selected_path.clone() {
                            ui.add_space(4.0);
                            if ui.add_enabled(!self.loading && !self.generating, egui::Button::new("Reload With Settings").min_size(Vec2::new(ui.available_width(), 26.0))).clicked() {
                                self.load_model(p.clone());
                            }
                        }
                    });

                    ui.add_space(12.0);
                    ui.label(RichText::new("SAMPLING").size(10.5).strong().color(RUST));
                    ui.add_space(4.0);
                    card_frame().inner_margin(Margin::same(10)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new("Max Tokens").size(11.5).color(MUTED));
                        ui.add(egui::Slider::new(&mut self.n_predict, 16..=2048).step_by(16.0));
                        ui.label(RichText::new("Temperature (0 = GPU argmax)").size(11.5).color(MUTED));
                        ui.add(egui::Slider::new(&mut self.temperature, 0.0..=1.5).step_by(0.05));
                        ui.label(RichText::new("Top-K").size(11.5).color(MUTED));
                        ui.add(egui::Slider::new(&mut self.top_k, 1..=120));
                        ui.label(RichText::new("Top-P").size(11.5).color(MUTED));
                        ui.add(egui::Slider::new(&mut self.top_p, 0.1..=1.0).step_by(0.05));
                        ui.label(RichText::new("Repeat Penalty").size(11.5).color(MUTED));
                        ui.add(egui::Slider::new(&mut self.repeat_penalty, 1.0..=1.4).step_by(0.02));
                    });
                });
            });
    }

    fn ui_chat(&mut self, ui: &mut egui::Ui) {
        if let Some(ref err) = self.last_error.clone() {
            accent_card_frame(RED).inner_margin(Margin::same(10)).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(err).color(Color32::from_rgb(255, 180, 195)));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Dismiss").clicked() {
                            self.last_error = None;
                        }
                    });
                });
            });
            ui.add_space(6.0);
        }

        let composer_h = 94.0;
        let feed_h = (ui.available_height() - composer_h - 10.0).max(120.0);

        egui::ScrollArea::vertical()
            .id_salt("chat_feed")
            .max_height(feed_h)
            .stick_to_bottom(self.generating)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                if self.messages.is_empty() {
                    self.ui_chat_welcome(ui);
                } else {
                    let msg_len = self.messages.len();
                    for idx in 0..msg_len {
                        let is_last = idx + 1 == msg_len;
                        let m = &mut self.messages[idx];
                        match m.role {
                            MsgRole::User => {
                                ui.horizontal(|ui| {
                                    ui.add_space(60.0);
                                    egui::Frame::new()
                                        .fill(Color32::from_rgb(22, 34, 52))
                                        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(34, 211, 238, 70)))
                                        .corner_radius(CornerRadius::same(12))
                                        .inner_margin(Margin::same(12))
                                        .show(ui, |ui| {
                                            ui.label(RichText::new("YOU").size(9.5).strong().color(CYAN));
                                            ui.label(RichText::new(&m.content).size(13.5).color(TEXT));
                                        });
                                });
                            }
                            MsgRole::Assistant => {
                                card_frame().inner_margin(Margin::same(14)).show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new("LLM MAXXER").size(10.0).strong().color(LIME));
                                        if m.cancelled {
                                            pill(ui, "STOPPED", RUST, RUST_BG);
                                        }
                                        if let Some(ref st) = m.stats {
                                            ui.label(
                                                RichText::new(format!(
                                                    "{:.2} tok/s • {} tok • RSS {:.1} MiB • NVMe {:.1} MiB",
                                                    st.decode_tok_s, st.generated_tokens, st.rss_mb, st.nvme_streamed_mb
                                                ))
                                                .size(10.5)
                                                .monospace()
                                                .color(DIM),
                                            );
                                        }
                                    });

                                    if !m.reasoning.is_empty() {
                                        ui.add_space(6.0);
                                        let arrow = if m.show_reasoning { "v Hide Reasoning" } else { "> Show Reasoning" };
                                        egui::Frame::new()
                                            .fill(Color32::from_rgb(13, 18, 28))
                                            .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(168, 85, 247, 85)))
                                            .corner_radius(CornerRadius::same(8))
                                            .inner_margin(Margin::same(9))
                                            .show(ui, |ui| {
                                                ui.set_width(ui.available_width());
                                                if ui.add(egui::Button::new(RichText::new(format!("{arrow}  ({} chars)", m.reasoning.len())).size(11.0).color(VIOLET)).frame(false)).clicked() {
                                                    m.show_reasoning = !m.show_reasoning;
                                                }
                                                if m.show_reasoning {
                                                    ui.add_space(3.0);
                                                    ui.label(RichText::new(&m.reasoning).size(12.0).color(MUTED));
                                                }
                                            });
                                    }

                                    ui.add_space(6.0);
                                    if m.content.is_empty() && m.reasoning.is_empty() && self.generating && is_last {
                                        ui.horizontal(|ui| {
                                            ui.spinner();
                                            ui.label(RichText::new("Prefilling & streaming tokens...").color(MUTED));
                                        });
                                    } else {
                                        ui.add(egui::Label::new(RichText::new(&m.content).size(13.5).color(TEXT)).selectable(true).wrap());
                                    }
                                });
                            }
                        }
                        ui.add_space(10.0);
                    }
                }
            });

        ui.add_space(6.0);
        // Composer bar
        card_frame().inner_margin(Margin::same(10)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            let mut submit = false;
            let text_resp = ui.add(
                egui::TextEdit::multiline(&mut self.composer)
                    .hint_text("Ask anything... (Enter to send, Shift+Enter for newline)")
                    .desired_rows(2)
                    .desired_width(ui.available_width())
                    .lock_focus(false),
            );
            if text_resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift) {
                // Remove trailing newline inserted by Enter
                if self.composer.ends_with('\n') {
                    self.composer.pop();
                }
                submit = true;
            }
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new(&self.status_line).size(11.0).color(MUTED));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.generating {
                        if danger_button(ui, "Stop").clicked() {
                            self.worker.request_cancel();
                        }
                    } else if primary_button(ui, "Send").clicked() {
                        submit = true;
                    }
                    if ui.add_enabled(!self.generating && !self.messages.is_empty(), egui::Button::new("Clear")).clicked() {
                        self.messages.clear();
                        self.tok_spark.clear();
                    }
                });
            });
            if submit {
                let msg = self.composer.clone();
                self.send_prompt(msg);
            }
        });
    }

    fn ui_chat_welcome(&mut self, ui: &mut egui::Ui) {
        ui.add_space(28.0);
        ui.vertical_centered(|ui| {
            draw_logo(ui, 56.0);
            ui.add_space(10.0);
            ui.label(RichText::new("LLM Maxxer Desktop").size(26.0).strong().color(TEXT));
            ui.label(RichText::new(TAGLINE).size(14.0).color(LIME));
            ui.label(
                RichText::new("Pure-Rust Blackwell PTX engine • Direct-NVMe SSD streaming • Zero Electron / Zero Python")
                    .size(12.0)
                    .color(MUTED),
            );
        });
        ui.add_space(22.0);

        if self.loaded.is_none() {
            ui.label(RichText::new("QUICK LOAD A LOCAL MODEL").size(10.5).strong().color(CYAN));
            ui.add_space(6.0);
            let mut to_load: Option<PathBuf> = None;
            for m in self.discovered.iter().take(4) {
                card_frame().inner_margin(Margin::same(12)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&m.display_name).strong().color(TEXT));
                            ui.label(RichText::new(format!("{} • {}", format_bytes(m.size_bytes), m.path.display())).size(11.0).color(DIM));
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add_enabled(!self.loading, egui::Button::new(RichText::new("Load").strong().color(LIME))).clicked() {
                                to_load = Some(m.path.clone());
                            }
                        });
                    });
                });
                ui.add_space(6.0);
            }
            if let Some(p) = to_load {
                self.load_model(p);
            }
            if self.discovered.is_empty() {
                card_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("No local GGUF models discovered yet.").color(MUTED));
                        if primary_button(ui, "Browse GGUF...").clicked() {
                            if let Some(p) = self.browse_gguf() {
                                self.load_model(p);
                            }
                        }
                    });
                });
            }
        } else {
            ui.label(RichText::new("STARTER PROMPTS").size(10.5).strong().color(LIME));
            ui.add_space(6.0);
            let prompts = [
                "What is the capital of France?",
                "Explain Mixture-of-Experts routing in three concise bullets.",
                "Write a short Rust function that checks if a number is prime.",
            ];
            let mut pick: Option<&str> = None;
            ui.horizontal_wrapped(|ui| {
                for p in prompts {
                    if ui.button(p).clicked() {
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
            ui.horizontal(|ui| {
                ui.heading("Models & 3-Tier Inspector");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if primary_button(ui, "Browse GGUF...").clicked() {
                        let _ = self.browse_gguf();
                    }
                    if ui.button("Rescan Local Models").clicked() {
                        self.discovered = discover_local_models();
                    }
                });
            });
            ui.label(RichText::new("Inspect GGUF headers, quant histograms, and VRAM / RAM / Direct-NVMe placement without allocating VRAM.").color(MUTED));
            ui.add_space(12.0);

            // Budget sliders shared with live LoadOptions
            card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("TIER BUDGETS").size(10.5).strong().color(CYAN));
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label("VRAM (MiB):");
                    ui.add(egui::Slider::new(&mut self.vram_budget_mb, 2048..=24_576).step_by(256.0));
                    ui.add_space(12.0);
                    ui.label("Hard RAM Cap (MiB):");
                    ui.add(egui::Slider::new(&mut self.ram_cap_mb, 256..=4096).step_by(64.0));
                    ui.add_space(12.0);
                    ui.label("Device:");
                    ui.add(egui::DragValue::new(&mut self.device).range(0..=7));
                    ui.checkbox(&mut self.direct_io, "Direct-NVMe I/O");
                });
            });
            ui.add_space(12.0);

            if let Some(ref err) = self.inspect_error {
                accent_card_frame(RED).show(ui, |ui| {
                    ui.label(RichText::new(format!("Inspector error: {err}")).color(RED));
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

                accent_card_frame(if plan.full_vram() { LIME } else { CYAN }).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&rep.model_name).size(18.0).strong().color(TEXT));
                            ui.label(RichText::new(rep.path.display().to_string()).size(11.0).monospace().color(DIM));
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add_enabled(!self.loading && !self.generating, egui::Button::new(RichText::new("Load Model").strong().color(BG_BASE)).fill(LIME).min_size(Vec2::new(112.0, 32.0))).clicked() {
                                self.load_model(rep.path.clone());
                                self.tab = Tab::Chat;
                            }
                            pill(
                                ui,
                                if plan.full_vram() { "FULL VRAM" } else { "HYBRID SSD STREAM" },
                                if plan.full_vram() { LIME } else { CYAN },
                                if plan.full_vram() { LIME_BG } else { CYAN_BG },
                            );
                        });
                    });

                    ui.add_space(10.0);
                    egui::Grid::new("inspect_meta").num_columns(4).spacing([22.0, 6.0]).show(ui, |ui| {
                        let meta_cells = [
                            ("Arch", rep.arch.clone()),
                            ("Disk Size", format_bytes(rep.total_tensor_bytes)),
                            ("Shards", format!("{} (GGUF v{})", rep.shards, rep.version)),
                            ("Tensors", rep.tensor_count.to_string()),
                            ("Layers", format!("{}{}", rep.n_layers, if rep.num_loops > 1 { format!(" x{}", rep.num_loops) } else { String::new() })),
                            ("Embed Dim", rep.n_embd.to_string()),
                            ("Experts", if rep.expert_count > 0 { format!("{} ({} active)", rep.expert_count, rep.expert_used) } else { "Dense".into() }),
                            ("Mode", if plan.full_vram() { "Full VRAM".into() } else { "Hybrid SSD".into() }),
                        ];
                        for (i, (k, v)) in meta_cells.iter().enumerate() {
                            ui.vertical(|ui| {
                                ui.label(RichText::new(*k).size(10.0).color(DIM));
                                ui.label(RichText::new(v).size(13.0).strong().monospace().color(TEXT));
                            });
                            if i == 3 {
                                ui.end_row();
                            }
                        }
                        ui.end_row();
                    });

                    ui.add_space(12.0);
                    draw_tier_bar(ui, 28.0, plan.trunk_bytes, plan.vram_expert_bytes, plan.ram_expert_bytes, plan.nvme_only_bytes);
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(format!("Trunk: {}", format_bytes(plan.trunk_bytes))).size(11.5).monospace().color(VIOLET));
                        ui.label(RichText::new(format!("VRAM Pool: {} exp ({})", plan.vram_expert_slots, format_bytes(plan.vram_expert_bytes))).size(11.5).monospace().color(LIME));
                        ui.label(RichText::new(format!("RAM Pool: {} exp ({})", plan.ram_expert_slots, format_bytes(plan.ram_expert_bytes))).size(11.5).monospace().color(CYAN));
                        ui.label(RichText::new(format!("Direct-NVMe: {} exp ({})", plan.nvme_only_experts, format_bytes(plan.nvme_only_bytes))).size(11.5).monospace().color(RUST));
                    });

                    ui.add_space(12.0);
                    ui.label(RichText::new("QUANTIZATION HISTOGRAM").size(10.5).strong().color(MUTED));
                    ui.add_space(4.0);
                    let max_b = rep.quant_hist.iter().map(|q| q.2).max().unwrap_or(1) as f32;
                    for (name, cnt, bytes) in rep.quant_hist.iter().take(8) {
                        draw_progress_bar(
                            ui,
                            &format!("{name} ({cnt} tensors)"),
                            &format_bytes(*bytes),
                            *bytes as f32 / max_b,
                            LIME,
                        );
                    }
                });
                ui.add_space(14.0);
            }

            // Discovered models table
            ui.label(RichText::new("DISCOVERED LOCAL CHECKPOINTS").size(10.5).strong().color(MUTED));
            ui.add_space(6.0);
            let mut action: Option<(bool, PathBuf)> = None;
            for m in &self.discovered {
                card_frame().inner_margin(Margin::same(11)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&m.display_name).strong().color(TEXT));
                            ui.label(RichText::new(format!("{} • {} • {}", format_bytes(m.size_bytes), m.source, m.path.display())).size(10.5).color(DIM));
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add_enabled(!self.loading && !self.generating, egui::Button::new(RichText::new("Load").color(LIME))).clicked() {
                                action = Some((true, m.path.clone()));
                            }
                            if ui.button("Inspect").clicked() {
                                action = Some((false, m.path.clone()));
                            }
                        });
                    });
                });
                ui.add_space(5.0);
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
            ui.heading("OpenAI-Compatible Local API Server");
            ui.label(RichText::new("Serve /health, /stats, /v1/models, and /v1/chat/completions (JSON + SSE streaming) straight from the loaded Rust engine.").color(MUTED));
            ui.add_space(12.0);

            accent_card_frame(if self.srv_running { LIME } else { LINE }).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    pill(
                        ui,
                        if self.srv_running { "LISTENING" } else { "STOPPED" },
                        if self.srv_running { LIME } else { MUTED },
                        if self.srv_running { LIME_BG } else { BG_INPUT },
                    );
                    if self.srv_running {
                        ui.label(RichText::new(format!("http://{}", self.srv_addr)).monospace().strong().color(CYAN));
                        ui.label(RichText::new(format!("• {} requests served", self.srv_requests)).color(MUTED));
                    } else if self.loaded.is_none() {
                        ui.label(RichText::new("Load a model first to start the API server.").color(RUST));
                    }
                });
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.label("Host:");
                    ui.add_enabled(!self.srv_running, egui::TextEdit::singleline(&mut self.srv_host).desired_width(130.0));
                    ui.label("Port:");
                    ui.add_enabled(!self.srv_running, egui::DragValue::new(&mut self.srv_port).range(1024..=65535));
                    ui.add_space(12.0);
                    if self.srv_running {
                        if danger_button(ui, "Stop Server").clicked() {
                            self.worker.send(WorkerCmd::StopServer);
                        }
                    } else if ui.add_enabled(self.loaded.is_some() && !self.generating, egui::Button::new(RichText::new("Start Server").strong().color(BG_BASE)).fill(LIME).min_size(Vec2::new(112.0, 30.0))).clicked() {
                        self.worker.send(WorkerCmd::StartServer {
                            host: self.srv_host.clone(),
                            port: self.srv_port,
                        });
                    }
                });
                if let Some(ref e) = self.srv_error {
                    ui.add_space(6.0);
                    ui.label(RichText::new(e).color(RED));
                }
            });

            ui.add_space(12.0);
            let curl_snippet = format!(
                "curl http://{}:{}/v1/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -d '{{\"messages\":[{{\"role\":\"user\",\"content\":\"What is the capital of France?\"}}],\"max_tokens\":128}}'",
                self.srv_host, self.srv_port
            );
            let py_snippet = format!(
                "from openai import OpenAI\nclient = OpenAI(base_url=\"http://{}:{}/v1\", api_key=\"local\")\nresp = client.chat.completions.create(model=\"local\", messages=[{{\"role\":\"user\",\"content\":\"Hello!\"}}])\nprint(resp.choices[0].message.content)",
                self.srv_host, self.srv_port
            );

            for (title, code) in [("cURL Example", curl_snippet), ("Python OpenAI SDK Example", py_snippet)] {
                card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(title).strong().color(TEXT));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(code.clone());
                            }
                        });
                    });
                    ui.add_space(4.0);
                    egui::Frame::new().fill(BG_INPUT).corner_radius(CornerRadius::same(8)).inner_margin(Margin::same(10)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(code).monospace().size(11.5).color(CYAN));
                    });
                });
                ui.add_space(8.0);
            }

            card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("REQUEST LOG").size(10.5).strong().color(MUTED));
                ui.add_space(4.0);
                egui::ScrollArea::vertical().max_height(180.0).stick_to_bottom(true).show(ui, |ui| {
                    if self.srv_logs.is_empty() {
                        ui.label(RichText::new("No HTTP requests recorded yet.").size(11.5).color(DIM));
                    } else {
                        for line in &self.srv_logs {
                            ui.label(RichText::new(line).monospace().size(11.0).color(MUTED));
                        }
                    }
                });
            });
        });
    }

    fn ui_diagnostics(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Diagnostics & RTX 5070 Benchmarks");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add_enabled(!self.diag_busy && !self.generating && !self.loading, egui::Button::new("Run Benchmarks")).clicked() {
                        self.diag_busy = true;
                        self.bench_err = None;
                        self.worker.send(WorkerCmd::RunBench {
                            device: self.device,
                            nvme_file: self.selected_path.clone(),
                        });
                    }
                    if ui.add_enabled(!self.diag_busy && !self.generating && !self.loading, egui::Button::new("Verify PTX Oracles")).clicked() {
                        self.diag_busy = true;
                        self.oracles.clear();
                        self.oracles_err = None;
                        self.worker.send(WorkerCmd::RunOracles { device: self.device });
                    }
                    if ui.add_enabled(!self.diag_busy && !self.generating && !self.loading, egui::Button::new(RichText::new("Run Doctor").strong().color(BG_BASE)).fill(LIME)).clicked() {
                        self.diag_busy = true;
                        self.doctor_err = None;
                        self.worker.send(WorkerCmd::RunDoctor { device: self.device });
                    }
                });
            });
            ui.label(RichText::new("Probe CUDA driver, JIT-compile all 34 clean-room PTX kernels, verify numerical oracles, and benchmark GDDR7 / PCIe / Direct-NVMe.").color(MUTED));
            if self.diag_busy {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new(&self.status_line).color(CYAN));
                });
            }
            ui.add_space(12.0);

            if let Some(ref e) = self.doctor_err {
                accent_card_frame(RED).show(ui, |ui| { ui.label(RichText::new(e).color(RED)); });
                ui.add_space(8.0);
            }
            if let Some(ref d) = self.doctor {
                accent_card_frame(LIME).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("DOCTOR REPORT").size(10.5).strong().color(LIME));
                    ui.add_space(4.0);
                    egui::Grid::new("doc_grid").num_columns(2).spacing([20.0, 4.0]).show(ui, |ui| {
                        let rows = [
                            ("GPU", format!("{} (device {})", d.gpu_name, d.device_index)),
                            ("Architecture", format!("{} • {} SMs • L2 {}", d.sm, d.sm_count, format_bytes(d.l2_cache_bytes))),
                            ("VRAM", format!("{} free / {} total (driver {})", format_bytes(d.free_vram), format_bytes(d.total_vram), d.driver_version)),
                            ("Theoretical BW", format!("{:.1} GB/s", d.peak_bw_gbs)),
                            ("PTX JIT", format!("{:.1} ms (34 clean-room kernels, zero nvcc)", d.jit_ms)),
                            ("Host RAM", format!("{} avail / {} total • Process RSS {}", format_bytes(d.avail_ram), format_bytes(d.total_ram), format_bytes(d.rss_now))),
                        ];
                        for (k, v) in rows {
                            ui.label(RichText::new(k).color(MUTED));
                            ui.label(RichText::new(v).monospace().color(TEXT));
                            ui.end_row();
                        }
                    });
                });
                ui.add_space(12.0);
            }

            if let Some(ref e) = self.bench_err {
                accent_card_frame(RED).show(ui, |ui| { ui.label(RichText::new(e).color(RED)); });
                ui.add_space(8.0);
            }
            if let Some(ref b) = self.bench {
                accent_card_frame(CYAN).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(format!("MICROBENCHMARKS — {} ({})", b.gpu.gpu_name, b.gpu.sm)).size(10.5).strong().color(CYAN));
                    ui.add_space(6.0);
                    let peak = 672.0f32; // RTX 5070 theoretical peak reference scale
                    draw_progress_bar(ui, "GDDR7 Copy (64 MiB v4)", &format!("{:.1} GB/s", b.gpu.vram_bw_gbs), b.gpu.vram_bw_gbs as f32 / peak, LIME);
                    for g in &b.gpu.gemvs {
                        draw_progress_bar(
                            ui,
                            &format!("GEMV {} ({}x{}, {:.1} us)", g.quant, g.rows, g.cols, g.us),
                            &format!("{:.1} GB/s", g.eff_gbs),
                            g.eff_gbs as f32 / peak,
                            CYAN,
                        );
                    }
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        pill(ui, &format!("PCIe H2D DMA: {:.2} GB/s", b.gpu.pcie_h2d_gbs), CYAN, CYAN_BG);
                        if let Some(nvme) = b.nvme_gbs {
                            pill(
                                ui,
                                &format!("Direct-NVMe (unbuf={}): {:.2} GB/s", b.nvme_unbuffered, nvme),
                                RUST,
                                RUST_BG,
                            );
                        }
                    });
                    if let Some(ref nm) = b.nvme_file {
                        ui.label(RichText::new(format!("NVMe probe file: {nm}")).size(10.5).color(DIM));
                    }
                });
                ui.add_space(12.0);
            }

            if let Some(ref e) = self.oracles_err {
                accent_card_frame(RED).show(ui, |ui| { ui.label(RichText::new(e).color(RED)); });
                ui.add_space(8.0);
            }
            if !self.oracles.is_empty() {
                let passed = self.oracles.iter().filter(|r| r.passed).count();
                card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new(format!("PTX KERNEL ORACLES — {passed}/{} PASSED", self.oracles.len()))
                            .size(10.5)
                            .strong()
                            .color(if passed == self.oracles.len() { LIME } else { RED }),
                    );
                    ui.add_space(6.0);
                    egui::Grid::new("oracle_grid").num_columns(3).spacing([14.0, 3.0]).show(ui, |ui| {
                        for r in &self.oracles {
                            pill(
                                ui,
                                if r.passed { "PASS" } else { "FAIL" },
                                if r.passed { LIME } else { RED },
                                if r.passed { LIME_BG } else { BG_INPUT },
                            );
                            ui.label(RichText::new(&r.name).monospace().size(11.5).color(TEXT));
                            ui.label(RichText::new(&r.detail).monospace().size(11.0).color(MUTED));
                            ui.end_row();
                        }
                    });
                });
            }
        });
    }
}

impl eframe::App for LmxApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_events();
        self.frame_tick = self.frame_tick.wrapping_add(1);
        if self.frame_tick % 120 == 0 {
            let (t, a) = system_ram_bytes();
            self.sys_total_ram = t;
            self.sys_avail_ram = a;
        }
        if self.generating || self.loading || self.diag_busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }

        self.ui_topbar(ctx);
        self.ui_sidebar(ctx);
        self.ui_settings_drawer(ctx);

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_BASE).inner_margin(Margin::same(16)))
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
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([980.0, 620.0])
            .with_icon(icon),
        ..Default::default()
    };
    eframe::run_native("LLM Maxxer", options, Box::new(|cc| Ok(Box::new(LmxApp::new(cc)))))
}
