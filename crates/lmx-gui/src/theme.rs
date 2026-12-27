//! Obsidian / Lime / Cyan / Rust theme matching the LLM Maxxer landing page,
//! plus a zero-dependency pure-Rust brand icon rasterizer and telemetry widgets.

use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Pos2, Rect, RichText, Stroke, StrokeKind, Vec2};

pub const BG_BASE: Color32 = Color32::from_rgb(7, 10, 16);
pub const BG_PANEL: Color32 = Color32::from_rgb(12, 16, 24);
pub const BG_CARD: Color32 = Color32::from_rgb(17, 23, 36);
pub const BG_CARD_HI: Color32 = Color32::from_rgb(23, 31, 48);
pub const BG_INPUT: Color32 = Color32::from_rgb(9, 13, 20);
pub const LINE: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 20);
pub const LINE_STRONG: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 38);

pub const TEXT: Color32 = Color32::from_rgb(242, 245, 250);
pub const MUTED: Color32 = Color32::from_rgb(142, 155, 176);
pub const DIM: Color32 = Color32::from_rgb(94, 106, 126);

pub const LIME: Color32 = Color32::from_rgb(140, 255, 0);
pub const LIME_BG: Color32 = Color32::from_rgba_premultiplied(26, 48, 4, 210);
pub const LIME_DARK: Color32 = Color32::from_rgb(7, 12, 2);

pub const CYAN: Color32 = Color32::from_rgb(34, 211, 238);
pub const CYAN_BG: Color32 = Color32::from_rgba_premultiplied(8, 38, 46, 210);

pub const RUST: Color32 = Color32::from_rgb(255, 107, 43);
pub const RUST_BG: Color32 = Color32::from_rgba_premultiplied(48, 20, 8, 210);

pub const VIOLET: Color32 = Color32::from_rgb(168, 85, 247);
pub const RED: Color32 = Color32::from_rgb(244, 63, 94);

pub fn apply_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    let mut v = egui::Visuals::dark();

    v.override_text_color = Some(TEXT);
    v.panel_fill = BG_BASE;
    v.window_fill = BG_PANEL;
    v.extreme_bg_color = BG_INPUT;
    v.faint_bg_color = BG_CARD;
    v.code_bg_color = BG_INPUT;
    v.selection.bg_fill = Color32::from_rgba_premultiplied(40, 74, 0, 200);
    v.selection.stroke = Stroke::new(1.0_f32, LIME);
    v.hyperlink_color = CYAN;
    v.window_stroke = Stroke::new(1.0_f32, LINE_STRONG);
    v.window_corner_radius = CornerRadius::same(12);
    v.menu_corner_radius = CornerRadius::same(10);

    v.widgets.noninteractive.bg_fill = BG_PANEL;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, LINE);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, MUTED);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(8);

    v.widgets.inactive.bg_fill = BG_CARD;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, LINE);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    v.widgets.inactive.corner_radius = CornerRadius::same(8);

    v.widgets.hovered.bg_fill = BG_CARD_HI;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgba_premultiplied(140, 255, 0, 120));
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    v.widgets.hovered.corner_radius = CornerRadius::same(8);

    v.widgets.active.bg_fill = Color32::from_rgb(28, 39, 58);
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, LIME);
    v.widgets.active.fg_stroke = Stroke::new(1.0_f32, LIME);
    v.widgets.active.corner_radius = CornerRadius::same(8);

    style.visuals = v;
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 7.0);
    style.spacing.window_margin = egui::Margin::same(12);
    style.spacing.slider_width = 140.0;
    style.spacing.scroll.bar_width = 6.0;

    style.text_styles.insert(egui::TextStyle::Heading, FontId::new(22.0, FontFamily::Proportional));
    style.text_styles.insert(egui::TextStyle::Body, FontId::new(13.5, FontFamily::Proportional));
    style.text_styles.insert(egui::TextStyle::Button, FontId::new(13.0, FontFamily::Proportional));
    style.text_styles.insert(egui::TextStyle::Small, FontId::new(11.5, FontFamily::Proportional));
    style.text_styles.insert(egui::TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace));

    ctx.set_style(style);
}

pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, LINE))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(egui::Margin::same(14))
}

pub fn accent_card_frame(accent: Color32) -> egui::Frame {
    let border = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 95);
    egui::Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(egui::Margin::same(14))
}

pub fn pill(ui: &mut egui::Ui, label: &str, fg: Color32, bg: Color32) {
    let border = Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), 85);
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(20))
        .inner_margin(egui::Margin::symmetric(9, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(label).size(11.0).strong().color(fg));
        });
}

pub fn primary_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).strong().color(LIME_DARK))
            .fill(LIME)
            .stroke(Stroke::new(1.0_f32, LIME))
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(0.0, 30.0)),
    )
}

pub fn danger_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).strong().color(Color32::WHITE))
            .fill(RED)
            .stroke(Stroke::new(1.0_f32, RED))
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(0.0, 30.0)),
    )
}

/// Crisp vector LLM Maxxer brand mark (3 memory tiers + lightning thrust).
pub fn draw_logo(ui: &mut egui::Ui, size: f32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
    let p = ui.painter_at(rect);
    let s = size / 64.0;
    let pt = |x: f32, y: f32| Pos2::new(rect.min.x + x * s, rect.min.y + y * s);

    p.rect_filled(rect, CornerRadius::same((14.0 * s) as u8), Color32::from_rgb(14, 18, 26));
    p.rect_stroke(rect.shrink(1.0), CornerRadius::same((13.0 * s) as u8), Stroke::new(2.0_f32 * s, LIME), StrokeKind::Inside);

    p.add(egui::Shape::convex_polygon(
        vec![pt(16.0, 19.0), pt(38.0, 19.0), pt(33.0, 27.0), pt(16.0, 27.0)],
        LIME,
        Stroke::NONE,
    ));
    p.add(egui::Shape::convex_polygon(
        vec![pt(16.0, 30.0), pt(48.0, 30.0), pt(44.0, 37.0), pt(16.0, 37.0)],
        CYAN,
        Stroke::NONE,
    ));
    p.add(egui::Shape::convex_polygon(
        vec![pt(16.0, 41.0), pt(44.0, 41.0), pt(39.0, 49.0), pt(16.0, 49.0)],
        RUST,
        Stroke::NONE,
    ));
    // Lightning bolt (two convex triangles/quads so rendering is clean everywhere)
    p.add(egui::Shape::convex_polygon(
        vec![pt(40.0, 15.0), pt(45.0, 15.0), pt(37.0, 29.0), pt(29.0, 33.0)],
        Color32::WHITE,
        Stroke::NONE,
    ));
    p.add(egui::Shape::convex_polygon(
        vec![pt(39.0, 33.0), pt(48.0, 29.0), pt(32.0, 49.0), pt(34.0, 33.0)],
        Color32::WHITE,
        Stroke::NONE,
    ));
    resp
}

pub fn draw_progress_bar(ui: &mut egui::Ui, label: &str, value_text: &str, frac: f32, color: Color32) {
    let f = frac.clamp(0.0, 1.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(11.0).color(MUTED));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(value_text).size(11.0).monospace().color(TEXT));
        });
    });
    let w = ui.available_width().max(40.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 7.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(4), Color32::from_rgba_premultiplied(255, 255, 255, 16));
    if f > 0.001 {
        let fill = Rect::from_min_size(rect.min, Vec2::new((rect.width() * f).max(4.0), rect.height()));
        p.rect_filled(fill, CornerRadius::same(4), color);
    }
}

pub fn draw_tier_bar(ui: &mut egui::Ui, height: f32, trunk: u64, vram: u64, ram: u64, nvme: u64) {
    let total = trunk.saturating_add(vram).saturating_add(ram).saturating_add(nvme).max(1) as f32;
    let w = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, height), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(8), BG_INPUT);
    p.rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0_f32, LINE), StrokeKind::Inside);

    let segs = [
        (trunk, VIOLET, "Trunk", Color32::WHITE),
        (vram, LIME, "VRAM Pool", LIME_DARK),
        (ram, CYAN, "RAM", BG_BASE),
        (nvme, RUST, "Direct-NVMe", Color32::WHITE),
    ];
    let mut x = rect.min.x + 1.0;
    let inner_w = (rect.width() - 2.0).max(1.0);
    let inner_h = (rect.height() - 2.0).max(1.0);
    let inner_y = rect.min.y + 1.0;

    for (bytes, color, text, fg) in segs {
        if bytes == 0 {
            continue;
        }
        let sw = (bytes as f32 / total) * inner_w;
        let r = Rect::from_min_size(Pos2::new(x, inner_y), Vec2::new(sw, inner_h));
        p.rect_filled(r, CornerRadius::same(3), color);
        if sw > 68.0 {
            p.text(
                r.center(),
                egui::Align2::CENTER_CENTER,
                text,
                FontId::new(11.0, FontFamily::Proportional),
                fg,
            );
        }
        x += sw;
    }
}

pub fn draw_sparkline(ui: &mut egui::Ui, samples: &[f32], color: Color32, height: f32) {
    let w = ui.available_width().max(60.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, height), egui::Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(6), BG_INPUT);
    p.rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0_f32, LINE), StrokeKind::Inside);

    if samples.len() < 2 {
        p.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "waiting for tokens...",
            FontId::new(10.0, FontFamily::Monospace),
            DIM,
        );
        return;
    }
    let max_v = samples.iter().copied().fold(1.0f32, f32::max).max(1.0) * 1.15;
    let pad = 3.0;
    let inner_w = rect.width() - pad * 2.0;
    let inner_h = rect.height() - pad * 2.0;
    let n = samples.len();
    let mut pts = Vec::with_capacity(n);
    for (i, &v) in samples.iter().enumerate() {
        let tx = i as f32 / (n - 1) as f32;
        let ty = (v / max_v).clamp(0.0, 1.0);
        pts.push(Pos2::new(rect.min.x + pad + tx * inner_w, rect.max.y - pad - ty * inner_h));
    }
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 36);
    for win in pts.windows(2) {
        let a = win[0];
        let b = win[1];
        let base = rect.max.y - pad;
        p.add(egui::Shape::convex_polygon(
            vec![a, b, Pos2::new(b.x, base), Pos2::new(a.x, base)],
            fill,
            Stroke::NONE,
        ));
    }
    p.add(egui::Shape::line(pts, Stroke::new(1.8_f32, color)));
}

/// Pure-Rust 64x64 RGBA window icon matching `docs/assets/llm-maxxer.svg`.
pub fn make_window_icon() -> egui::IconData {
    let size = 64usize;
    let mut rgba = vec![0u8; size * size * 4];
    let set_px = |buf: &mut [u8], x: usize, y: usize, r: u8, g: u8, b: u8, a: u8| {
        if x < size && y < size {
            let i = (y * size + x) * 4;
            buf[i] = r;
            buf[i + 1] = g;
            buf[i + 2] = b;
            buf[i + 3] = a;
        }
    };
    let inside_rounded = |x: f32, y: f32, min: f32, max: f32, rad: f32| -> bool {
        let cx = x.clamp(min + rad, max - rad);
        let cy = y.clamp(min + rad, max - rad);
        (x - cx).powi(2) + (y - cy).powi(2) <= rad * rad
    };

    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            if !inside_rounded(fx, fy, 2.0, 62.0, 14.0) {
                continue;
            }
            if !inside_rounded(fx, fy, 4.5, 59.5, 11.5) {
                // Gradient border lime -> cyan -> rust
                let t = ((fx + fy) / 128.0).clamp(0.0, 1.0);
                let (r, g, b) = if t < 0.55 {
                    let u = t / 0.55;
                    (
                        (140.0 + (34.0 - 140.0) * u) as u8,
                        (255.0 + (211.0 - 255.0) * u) as u8,
                        (0.0 + 238.0 * u) as u8,
                    )
                } else {
                    let u = (t - 0.55) / 0.45;
                    (
                        (34.0 + (255.0 - 34.0) * u) as u8,
                        (211.0 + (107.0 - 211.0) * u) as u8,
                        (238.0 + (43.0 - 238.0) * u) as u8,
                    )
                };
                set_px(&mut rgba, x, y, r, g, b, 255);
                continue;
            }
            // Obsidian background
            let mut col = (14u8, 18u8, 26u8);
            // 3 stacked memory tier bars
            if (19.0..=27.0).contains(&fy) && fx >= 16.0 && fx <= 38.0 - (fy - 19.0) * 0.625 {
                col = (140, 255, 0);
            } else if (30.0..=37.0).contains(&fy) && fx >= 16.0 && fx <= 48.0 - (fy - 30.0) * 0.57 {
                col = (34, 211, 238);
            } else if (41.0..=49.0).contains(&fy) && fx >= 16.0 && fx <= 44.0 - (fy - 41.0) * 0.625 {
                col = (255, 107, 43);
            }
            // White lightning slash
            let upper = (15.0..=33.0).contains(&fy)
                && fx >= 40.0 - (fy - 15.0) * 0.61
                && fx <= 45.0 - (fy - 15.0) * 0.35;
            let lower = (30.0..=49.0).contains(&fy)
                && fx >= 39.0 - (fy - 30.0) * 0.38
                && fx <= 48.0 - (fy - 30.0) * 0.85;
            if upper || lower {
                col = (248, 250, 252);
            }
            set_px(&mut rgba, x, y, col.0, col.1, col.2, 255);
        }
    }
    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}
