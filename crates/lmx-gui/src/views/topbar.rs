//! Model switcher on the left; search and panel switches on the right.

use super::*;
use crate::util::format_ctx;
use crate::worker::WorkerCmd;
use crate::{LmxApp, Palette, Tab};
use eframe::egui::{CornerRadius, Margin, Pos2, Rect, Sense, Stroke, StrokeKind};
use lmx_core::planner::format_bytes;

impl LmxApp {
    pub(crate) fn ui_topbar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("lmx_topbar")
            .exact_height(54.0)
            .show_separator_line(true)
            .frame(egui::Frame::new().fill(CANVAS_BG).inner_margin(Margin::symmetric(14, 0)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if self.tab == Tab::Chat && !self.show_chats {
                        if icon_button(ui, Icon::Panel, 30.0, false).on_hover_text("Show chat list  (Ctrl+B)").clicked() {
                            self.show_chats = true;
                        }
                    }
                    self.ui_model_picker(ui);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if self.tab == Tab::Chat {
                            self.ui_panel_toggles(ui);
                        }
                        let open = ui.add_enabled_ui(!self.loading && !self.generating, |ui| {
                            if ui.available_width() > 240.0 {
                                toolbar_button(ui, Icon::Folder, "Open GGUF", None)
                            } else {
                                icon_button(ui, Icon::Folder, 30.0, false).on_hover_text("Open GGUF")
                            }
                        });
                        if open.inner.clicked() {
                            if let Some(path) = self.browse_gguf() {
                                self.load_model(path);
                            }
                        }
                        ui.add_space(6.0);
                        if ui.available_width() > 190.0 && search_button(ui, (ui.available_width() - 30.0).min(230.0)).clicked() {
                            self.palette = Some(Palette::default());
                        }
                    });
                });
            });
    }

    /// Inspector and Canvas share one slot when the window is too narrow for both.
    pub(crate) fn inspector_visible(&self, ctx: &egui::Context) -> bool {
        self.show_inspector && !(self.show_canvas && ctx.screen_rect().width() < 1520.0)
    }

    pub(crate) fn toggle_inspector(&mut self, ctx: &egui::Context) {
        let shown = self.tab == Tab::Chat && self.inspector_visible(ctx);
        if !shown && self.show_canvas && ctx.screen_rect().width() < 1520.0 {
            // Canvas was covering it.
            self.show_canvas = false;
        }
        self.show_inspector = !shown;
        self.tab = Tab::Chat;
    }

    fn ui_panel_toggles(&mut self, ui: &mut egui::Ui) {
        let shown = self.inspector_visible(ui.ctx());
        let wide = ui.ctx().screen_rect().width() > 1080.0;
        let n = self.chat_code_blocks().count();
        let label = if n > 0 { format!("Canvas ({n})") } else { "Canvas".to_string() };
        let inspector = if wide {
            toolbar_button(ui, Icon::Panel, "Inspector", shown.then_some((ACCENT, ACCENT_SOFT)))
        } else {
            icon_button(ui, Icon::Panel, 30.0, shown)
        };
        if inspector.on_hover_text("Model and sampling settings  (Ctrl+I)").clicked() {
            self.toggle_inspector(ui.ctx());
        }
        let canvas = if wide {
            toolbar_button(ui, Icon::Code, &label, self.show_canvas.then_some((CYAN, CYAN_SOFT)))
        } else {
            icon_button(ui, Icon::Code, 30.0, self.show_canvas)
        };
        if canvas.on_hover_text("Code editor  (Ctrl+J)").clicked() {
            self.toggle_canvas();
        }
    }

    fn ui_model_picker(&mut self, ui: &mut egui::Ui) {
        let width = (ui.available_width() * 0.42).clamp(220.0, 340.0);
        let (title, sub, dot) = if self.loading {
            ("Loading model…".to_string(), self.status_line.clone(), CYAN)
        } else if let Some(i) = &self.loaded {
            let mode = if i.is_hybrid { "SSD streaming" } else { "Full VRAM" };
            let sub = format!("{} · {} ctx · {} · {mode}", i.arch, format_ctx(i.max_ctx), i.kv_quant.label());
            (i.model_name.clone(), sub, if i.is_hybrid { CYAN } else { ACCENT })
        } else {
            ("Select a model".to_string(), "Nothing loaded".to_string(), TEXT_DIM)
        };

        let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 40.0), Sense::click());
        let popup = ui.make_persistent_id("model_picker");
        let open = ui.memory(|m| m.is_popup_open(popup));
        let p = ui.painter();
        let fill = if open || resp.hovered() { SURFACE_HI } else { SURFACE };
        let line = if open { ACCENT_BORDER } else { BORDER };
        p.rect(rect, CornerRadius::same(10), fill, Stroke::new(1.0_f32, line), StrokeKind::Inside);
        let text_x = rect.min.x + 30.0;
        let room = rect.width() - 58.0;
        truncated(p, Pos2::new(text_x, rect.center().y - 7.5), &title, semibold(13.0), TEXT, room);
        truncated(p, Pos2::new(text_x, rect.center().y + 8.5), &sub, body_font(10.8), TEXT_DIM, room);
        let mark = Pos2::new(rect.min.x + 16.0, rect.center().y);
        if self.loading {
            let (ctx, time) = (ui.ctx(), ui.input(|i| i.time) as f32 * 5.0);
            ctx.request_repaint_after(std::time::Duration::from_millis(60));
            let points = (0..=16).map(|k| mark + Vec2::angled(time + k as f32 * 0.28) * 5.0).collect();
            p.add(egui::Shape::line(points, Stroke::new(1.6_f32, CYAN)));
        } else {
            p.circle_filled(mark, 4.0, dot);
        }
        paint_icon(p, Rect::from_center_size(Pos2::new(rect.max.x - 15.0, rect.center().y), Vec2::splat(12.0)), Icon::Down, TEXT_SEC);
        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        if let Some(i) = self.loaded.as_ref().filter(|_| !open) {
            let rss = i.rss_mb.map(|mb| format!("{mb:.1} MiB")).unwrap_or_else(|| "unavailable".to_string());
            resp.clone().on_hover_text(format!(
                "{}\nGPU: {} ({})\nLoad RSS: {} / cap {} MiB\nDirect-NVMe reads: {}",
                i.summary, i.gpu_name, i.sm, rss, i.ram_cap_mb,
                if i.unbuffered { "on" } else { "off" }
            ));
        }
        if resp.clicked() && !self.loading {
            ui.memory_mut(|m| m.toggle_popup(popup));
        }

        let mut load = None;
        let mut unload = false;
        egui::popup_below_widget(ui, popup, &resp, egui::PopupCloseBehavior::CloseOnClick, |ui| {
            ui.set_min_width(width.max(360.0));
            ui.spacing_mut().item_spacing.y = 2.0;
            if self.discovered.is_empty() {
                let msg = if self.scanning { "Looking for models…" } else { "No models found yet" };
                ui.label(RichText::new(msg).color(TEXT_DIM));
            }
            egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                for m in &self.discovered {
                    let on = self.loaded.as_ref().is_some_and(|l| l.path == m.path);
                    if menu_row(ui, &m.display_name, &format_bytes(m.size_bytes), on).clicked() && !on {
                        load = Some(m.path.clone());
                    }
                }
            });
            if self.loaded.is_some() && !self.generating {
                ui.separator();
                unload = menu_row(ui, "Unload model", "Free GPU memory", false).clicked();
            }
        });
        if let Some(path) = load {
            self.load_model(path);
        }
        if unload {
            self.worker.send(WorkerCmd::UnloadModel);
        }
    }
}

/// Looks like a search box; opens the command palette.
fn search_button(ui: &mut egui::Ui, width: f32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 30.0), Sense::click());
    let p = ui.painter();
    let line = if resp.hovered() { BORDER_HI } else { BORDER };
    p.rect(rect, CornerRadius::same(8), SURFACE_IN, Stroke::new(1.0_f32, line), StrokeKind::Inside);
    paint_icon(p, Rect::from_center_size(Pos2::new(rect.min.x + 16.0, rect.center().y), Vec2::splat(13.0)), Icon::Search, TEXT_DIM);
    p.text(Pos2::new(rect.min.x + 30.0, rect.center().y), egui::Align2::LEFT_CENTER, "Search", body_font(12.0), TEXT_DIM);
    kbd(p, Pos2::new(rect.max.x - 6.0, rect.center().y), if cfg!(target_os = "macos") { "Cmd K" } else { "Ctrl K" });
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn menu_row(ui: &mut egui::Ui, label: &str, detail: &str, on: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 32.0), Sense::click());
    if resp.hovered() {
        ui.painter().rect_filled(rect, CornerRadius::same(7), SURFACE_HI);
    }
    let y = rect.center().y;
    let p = ui.painter();
    let color = if on { ACCENT } else { TEXT };
    truncated(p, Pos2::new(rect.left() + 8.0, y), label, body_font(13.0), color, rect.width() - 130.0);
    let right = if on { rect.max.x - 28.0 } else { rect.max.x - 8.0 };
    p.text(Pos2::new(right, y), egui::Align2::RIGHT_CENTER, detail, mono_font(11.0), TEXT_DIM);
    if on {
        paint_icon(p, Rect::from_center_size(Pos2::new(rect.max.x - 13.0, y), Vec2::splat(13.0)), Icon::Check, ACCENT);
    }
    resp
}
