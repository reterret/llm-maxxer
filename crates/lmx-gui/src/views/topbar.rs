use super::*;
use crate::{truncate_chars, LmxApp, Tab};
use eframe::egui::{Margin, Pos2, Rect};
use lmx_core::planner::format_bytes;

impl LmxApp {
    pub(crate) fn ui_topbar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("lmx_topbar")
            .exact_height(60.0)
            .show_separator_line(true)
            .frame(egui::Frame::new().fill(CANVAS_BG).inner_margin(Margin::symmetric(22, 0)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    self.ui_model_picker(ui);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if self.tab == Tab::Chat {
                            self.ui_panel_toggles(ui);
                        }
                        if ui.add_enabled_ui(!self.loading && !self.generating, |ui| toolbar_button(ui, Icon::Folder, "Open GGUF", None)).inner.clicked() {
                            if let Some(path) = self.browse_gguf() {
                                self.load_model(path);
                            }
                        }
                        ui.add_space(4.0);
                        if self.generating && ui.available_width() > 110.0 {
                            if self.live_tok_s > 0.0 {
                                pill(ui, &format!("{:.1} tok/s", self.live_tok_s), ACCENT, ACCENT_SOFT);
                            } else {
                                pill(ui, "PREFILL", CYAN, CYAN_SOFT);
                            }
                        }
                        if self.srv_running && ui.available_width() > 170.0 {
                            pill(ui, &format!("API {}", self.srv_addr), ACCENT, ACCENT_SOFT);
                        }
                        if let Some((msg, at)) = &self.toast {
                            let left = 2.6 - at.elapsed().as_secs_f32();
                            if left > 0.0 && ui.available_width() > 100.0 {
                                ui.add(egui::Label::new(RichText::new(msg).font(body_font(12.5)).color(TEXT_SEC)).truncate());
                                ctx.request_repaint_after(std::time::Duration::from_secs_f32(left));
                            }
                        }
                    });
                });
            });
    }

    /// Inspector and Canvas share one slot when the window is too narrow for both.
    pub(crate) fn inspector_visible(&self, ctx: &egui::Context) -> bool {
        self.show_inspector && !(self.show_canvas && ctx.screen_rect().width() < 1520.0)
    }

    fn ui_panel_toggles(&mut self, ui: &mut egui::Ui) {
        let shown = self.inspector_visible(ui.ctx());
        if toolbar_button(ui, Icon::Panel, "Inspector", shown.then_some((ACCENT, ACCENT_SOFT))).clicked() {
            if !shown && self.show_canvas && ui.ctx().screen_rect().width() < 1520.0 {
                // Canvas was covering it.
                self.show_canvas = false;
            }
            self.show_inspector = !shown;
        }
        let n = self.chat_code_blocks().count();
        let label = if n > 0 && ui.ctx().screen_rect().width() > 980.0 { format!("Canvas ({n})") } else { "Canvas".to_string() };
        if toolbar_button(ui, Icon::Code, &label, self.show_canvas.then_some((CYAN, CYAN_SOFT))).clicked() {
            self.toggle_canvas();
        }
    }

    fn ui_model_picker(&mut self, ui: &mut egui::Ui) {
        if self.loading {
            spinner(ui, 15.0, CYAN);
            ui.label(RichText::new("Loading model…").font(semibold(14.0)).color(CYAN)).on_hover_text(&self.status_line);
            return;
        }
        let compact = ui.available_width() < 860.0;
        let (dot, title) = match &self.loaded {
            Some(i) => (if i.is_hybrid { CYAN } else { ACCENT }, truncate_chars(&i.model_name, if compact { 18 } else { 32 })),
            None => (TEXT_SEC, "Select model".into()),
        };
        if self.loaded.is_some() {
            status_dot(ui, dot, 8.0);
        } else {
            let (r, _) = ui.allocate_exact_size(Vec2::splat(17.0), egui::Sense::hover());
            paint_icon(ui.painter(), r, Icon::Models, dot);
        }
        let mut load = None;
        ui.scope(|ui| {
            let w = &mut ui.visuals_mut().widgets;
            w.inactive.weak_bg_fill = Color32::TRANSPARENT;
            for state in [&mut w.inactive, &mut w.hovered, &mut w.open] {
                state.bg_stroke = egui::Stroke::NONE;
            }
            // Trailing spaces leave room for the chevron painted below.
            let label = RichText::new(format!("{title}      ")).font(semibold(13.8)).color(TEXT);
            let menu = ui.menu_button(label, |ui| {
                ui.set_min_width(320.0);
                ui.spacing_mut().item_spacing.y = 2.0;
                if self.discovered.is_empty() {
                    let msg = if self.scanning { "Looking for models…" } else { "No models found yet" };
                    ui.label(RichText::new(msg).color(TEXT_DIM));
                }
                egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                    for m in &self.discovered {
                        let on = self.loaded.as_ref().is_some_and(|l| l.path == m.path);
                        if menu_row(ui, &truncate_chars(&m.display_name, 36), &format_bytes(m.size_bytes), on).clicked() {
                            if !on {
                                load = Some(m.path.clone());
                            }
                            ui.close_menu();
                        }
                    }
                });
            });
            let r = menu.response.rect;
            let ir = Rect::from_center_size(Pos2::new(r.max.x - 17.0, r.center().y + 1.0), Vec2::splat(11.0));
            paint_icon(ui.painter(), ir, Icon::Down, TEXT_SEC);
            if let Some(i) = &self.loaded {
                let rss = i.rss_mb.map(|mb| format!("{mb:.1} MiB")).unwrap_or_else(|| "unavailable".to_string());
                menu.response.on_hover_text(format!(
                    "{}\nGPU: {} ({})\nCtx: {} | Load RSS: {} / cap {} MiB\nDirect-NVMe reads: {}",
                    i.summary, i.gpu_name, i.sm, i.max_ctx, rss, i.ram_cap_mb,
                    if i.unbuffered { "on" } else { "off" }
                ));
            }
        });
        if let Some(i) = self.loaded.as_ref().filter(|_| !compact) {
            if i.is_hybrid {
                pill(ui, "SSD STREAM", CYAN, CYAN_SOFT);
            } else {
                pill(ui, "FULL VRAM", ACCENT, ACCENT_SOFT);
            }
        }
        if let Some(path) = load {
            self.load_model(path);
        }
    }
}

fn menu_row(ui: &mut egui::Ui, label: &str, detail: &str, on: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 32.0), egui::Sense::click());
    if resp.hovered() {
        ui.painter().rect_filled(rect, egui::CornerRadius::same(7), SURFACE_HI);
    }
    let y = rect.center().y;
    let p = ui.painter();
    let color = if on { ACCENT } else { TEXT };
    let mut job = egui::text::LayoutJob::simple_singleline(label.into(), body_font(13.0), color);
    job.wrap = egui::text::TextWrapping::truncate_at_width((rect.width() - 112.0).max(1.0));
    let g = p.layout_job(job);
    p.galley(Pos2::new(rect.left() + 8.0, y - g.size().y * 0.5), g, color);
    let right = if on { rect.max.x - 28.0 } else { rect.max.x - 8.0 };
    p.text(Pos2::new(right, y), egui::Align2::RIGHT_CENTER, detail, mono_font(11.0), TEXT_DIM);
    if on {
        paint_icon(p, Rect::from_center_size(Pos2::new(rect.max.x - 13.0, y), Vec2::splat(13.0)), Icon::Check, ACCENT);
    }
    resp
}
