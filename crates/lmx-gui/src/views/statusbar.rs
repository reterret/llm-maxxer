//! One line across the bottom: what the engine is doing and what it is using.

use super::*;
use crate::util::format_ctx;
use crate::{LmxApp, Tab};
use eframe::egui::{CornerRadius, Margin, Rect, Sense, Stroke};

impl LmxApp {
    pub(crate) fn ui_statusbar(&mut self, ctx: &egui::Context) {
        if self.rss_sampled.elapsed().as_millis() > 500 {
            self.rss_mb = lmx_core::planner::try_current_rss_bytes().ok().map(|bytes| bytes as f64 / (1024.0 * 1024.0));
            self.rss_sampled = std::time::Instant::now();
        }
        egui::TopBottomPanel::bottom("lmx_status")
            .exact_height(27.0)
            .show_separator_line(true)
            .frame(egui::Frame::new().fill(SIDEBAR_BG).inner_margin(Margin::symmetric(12, 0)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 7.0;
                    let (dot, state) = if self.loading {
                        (CYAN, "Loading model")
                    } else if self.generating {
                        (CYAN, if self.live_tok_s > 0.0 { "Generating" } else { "Prefilling" })
                    } else if self.diag_busy {
                        (CYAN, "Running checks")
                    } else if self.loaded.is_some() {
                        (ACCENT, "Ready")
                    } else {
                        (TEXT_DIM, "No model loaded")
                    };
                    status_dot(ui, dot, 7.0);
                    ui.label(RichText::new(state).font(semibold(11.5)).color(TEXT_SEC)).on_hover_text(&self.status_line);
                    if let Some(i) = &self.loaded {
                        if ui.available_width() > 720.0 {
                            divider(ui);
                            item(ui, &i.gpu_name, TEXT_DIM);
                        }
                    }
                    if let Some((msg, at)) = &self.toast {
                        let left = 2.6 - at.elapsed().as_secs_f32();
                        if left > 0.0 && ui.available_width() > 560.0 {
                            divider(ui);
                            item(ui, msg, TEXT_SEC);
                            ctx.request_repaint_after(std::time::Duration::from_secs_f32(left));
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        self.ui_status_meters(ui);
                    });
                });
            });
    }

    /// Right-hand side, listed from the window edge inwards.
    fn ui_status_meters(&mut self, ui: &mut egui::Ui) {
        let cap = self.ram_cap_mb.max(1) as f64;
        match self.rss_mb {
            Some(rss) => {
                let color = if rss > cap * 1.05 { RUST } else { CYAN };
                meter(ui, "RAM", &format!("{rss:.0} / {cap:.0} MiB"), (rss / cap) as f32, color)
                    .on_hover_text("Host memory used by this app, against the cap");
            }
            None => item(ui, "RAM unavailable", RUST),
        }
        divider(ui);
        let loaded = self.loaded.as_ref();
        match loaded.and_then(|i| Some((i.vram_used_mb?, i.vram_total_mb?, i.vram_free_mb?, i.is_hybrid))) {
            Some((used, total, free, hybrid)) => {
                let text = format!("{:.1} / {:.1} GiB", used / 1024.0, total / 1024.0);
                meter(ui, "VRAM", &text, (used / total.max(1.0)) as f32, vram_color(free, hybrid))
                    .on_hover_text(format!("{free:.0} MiB free"));
            }
            None => match self.gpu_total {
                Some(total) => item(ui, &format!("GPU {:.1} GiB", total as f64 / (1u64 << 30) as f64), TEXT_DIM),
                None => item(ui, "GPU memory unknown", TEXT_DIM),
            },
        }
        if let Some(i) = loaded {
            if ui.available_width() > 320.0 {
                divider(ui);
                item(ui, &format!("{} ctx · {}", format_ctx(i.max_ctx), i.kv_quant.label()), TEXT_DIM);
            }
        }
        if self.srv_running && ui.available_width() > 260.0 {
            divider(ui);
            let label = RichText::new(format!("API {}", self.srv_addr)).font(mono_font(11.0)).color(ACCENT);
            if ui.add(egui::Label::new(label).sense(Sense::click())).on_hover_text("Open the server page").clicked() {
                self.tab = Tab::Server;
            }
        }
        if self.live_tok_s > 0.0 && self.loaded.is_some() && ui.available_width() > 200.0 {
            divider(ui);
            item(ui, &format!("{:.1} tok/s", self.live_tok_s), if self.generating { ACCENT } else { TEXT_DIM });
        }
    }
}

fn item(ui: &mut egui::Ui, text: &str, color: Color32) {
    ui.label(RichText::new(text).font(mono_font(11.0)).color(color));
}

fn divider(ui: &mut egui::Ui) {
    let (r, _) = ui.allocate_exact_size(Vec2::new(9.0, 13.0), Sense::hover());
    ui.painter().vline(r.center().x, r.y_range(), Stroke::new(1.0_f32, BORDER));
}

/// Value, small bar, name; drawn inside a right-to-left row.
fn meter(ui: &mut egui::Ui, name: &str, value: &str, frac: f32, color: Color32) -> egui::Response {
    ui.scope(|ui| {
        item(ui, value, TEXT_SEC);
        let (r, resp) = ui.allocate_exact_size(Vec2::new(52.0, 12.0), Sense::hover());
        let track = Rect::from_center_size(r.center(), Vec2::new(52.0, 5.0));
        ui.painter().rect_filled(track, CornerRadius::same(3), TRACK_BG);
        let mut fill = track;
        fill.set_width((track.width() * frac.clamp(0.0, 1.0)).max(3.0));
        ui.painter().rect_filled(fill, CornerRadius::same(3), color);
        ui.label(RichText::new(name).font(semibold(10.5)).color(TEXT_DIM));
        resp
    })
    .inner
}
