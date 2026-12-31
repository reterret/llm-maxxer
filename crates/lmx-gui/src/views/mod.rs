//! One file per screen area. Each adds an `impl LmxApp` block with its `ui_*` method.

mod canvas;
mod chat;
mod diagnostics;
mod inspector;
mod models;
mod palette;
mod server;
mod sidebar;
mod statusbar;
mod topbar;

pub(crate) use crate::theme::*;
use eframe::egui::{self, Color32, RichText, Vec2};

/// Widest line of chat text / page content, for comfortable reading.
pub const COLUMN: f32 = 820.0;

/// Centers content in a column no wider than `max_w`.
pub fn column<R>(ui: &mut egui::Ui, max_w: f32, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let avail = ui.available_width();
    let w = avail.min(max_w);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.add_space(((avail - w) * 0.5).floor());
        ui.spacing_mut().item_spacing.x = 8.0;
        ui.allocate_ui_with_layout(Vec2::new(w, 0.0), egui::Layout::top_down(egui::Align::LEFT), |ui| {
            ui.set_width(w);
            add(ui)
        })
        .inner
    })
    .inner
}

/// Page title and description on the left, actions on the right.
pub fn page_header(ui: &mut egui::Ui, title: &str, sub: &str, actions: impl FnOnce(&mut egui::Ui)) {
    ui.add_space(18.0);
    bar(ui, 36.0, |ui| {
        ui.label(RichText::new(title).font(semibold(25.0)).color(TEXT));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), actions);
    });
    ui.label(RichText::new(sub).font(body_font(14.0)).color(TEXT_SEC));
    ui.add_space(16.0);
}

/// A row of fixed height, so items of different heights share one centre line.
pub fn bar<R>(ui: &mut egui::Ui, height: f32, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let size = Vec2::new(ui.available_width(), height);
    ui.allocate_ui_with_layout(size, egui::Layout::left_to_right(egui::Align::Center), add).inner
}

/// Label on the left, value on the right.
pub fn row(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).font(body_font(12.0)).color(TEXT_SEC));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(value).font(mono_font(11.5)).color(color));
        });
    });
}

/// Small label above its value.
pub fn stat_cell(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.vertical(|ui| {
        ui.label(RichText::new(label).font(body_font(11.0)).color(TEXT_DIM));
        ui.add(egui::Label::new(RichText::new(value).font(mono_font(13.0)).color(TEXT)).truncate());
    });
}

/// Little free VRAM makes Windows page GPU memory, unless the model manages its own pool.
pub fn vram_color(free_mb: f64, pooled: bool) -> Color32 {
    match free_mb {
        f if pooled || f >= 500.0 => ACCENT,
        f if f >= 250.0 => CYAN,
        _ => RUST,
    }
}

/// Error text in a red card.
pub fn error_card(ui: &mut egui::Ui, text: &str) {
    surface_card().fill(RED_SOFT).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new(text).font(body_font(13.0)).color(Color32::from_rgb(255, 195, 206)));
    });
    ui.add_space(12.0);
}

/// One line of text, cut with an ellipsis at `max_w`, centred on `left_center`.
pub fn truncated(p: &egui::Painter, left_center: egui::Pos2, text: &str, font: egui::FontId, color: Color32, max_w: f32) {
    let mut job = egui::text::LayoutJob::simple_singleline(text.into(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(max_w.max(1.0));
    let g = p.layout_job(job);
    p.galley(egui::pos2(left_center.x, left_center.y - g.size().y * 0.5), g, color);
}

/// A rounded text box with a magnifier.
pub fn search_field(ui: &mut egui::Ui, text: &mut String, hint: &str, id: egui::Id) -> egui::Response {
    let focused = ui.memory(|m| m.has_focus(id));
    egui::Frame::new()
        .fill(SURFACE_IN)
        .stroke(egui::Stroke::new(1.0_f32, if focused { ACCENT_BORDER } else { BORDER }))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(9, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::splat(13.0), egui::Sense::hover());
                paint_icon(ui.painter(), r, Icon::Search, TEXT_DIM);
                ui.add(
                    egui::TextEdit::singleline(text)
                        .id(id)
                        .frame(false)
                        .font(body_font(13.0))
                        .hint_text(RichText::new(hint).color(TEXT_DIM))
                        .desired_width(f32::INFINITY),
                )
            })
            .inner
        })
        .inner
}

/// Label and colours saying whether a checkpoint fits the VRAM budget.
pub fn fit_tag(full_vram: bool) -> (&'static str, Color32, Color32) {
    if full_vram { ("Fits in VRAM", ACCENT, ACCENT_SOFT) } else { ("Streams", CYAN, CYAN_SOFT) }
}
