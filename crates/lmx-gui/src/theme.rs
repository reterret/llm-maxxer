//! Flagship obsidian dark design system for LLM Maxxer Desktop.
//! Loads crisp native OS fonts at runtime (zero bundled copyrighted fonts),
//! applies proper non-broken premultiplied colors, enables Windows 11 immersive dark titlebar,
//! and provides bespoke vector icons, toggle switches, slim sliders, sparklines, and tier bars.

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Pos2, Rect,
    RichText, Sense, Stroke, StrokeKind, Vec2,
};
use std::sync::Arc;

// Layered neutral obsidian elevation (zero harsh wireframe white borders)
pub const SIDEBAR_BG: Color32 = Color32::from_rgb(10, 12, 16);
pub const CANVAS_BG: Color32 = Color32::from_rgb(14, 17, 23);
pub const SURFACE: Color32 = Color32::from_rgb(21, 25, 34);
pub const SURFACE_HI: Color32 = Color32::from_rgb(29, 35, 48);
pub const SURFACE_IN: Color32 = Color32::from_rgb(15, 19, 26);

pub const BORDER: Color32 = Color32::from_rgb(35, 41, 54);
pub const BORDER_HI: Color32 = Color32::from_rgb(53, 62, 82);
pub const TRACK_BG: Color32 = Color32::from_rgb(34, 40, 52);

pub const TEXT: Color32 = Color32::from_rgb(237, 241, 247);
pub const TEXT_SEC: Color32 = Color32::from_rgb(154, 164, 181);
pub const TEXT_DIM: Color32 = Color32::from_rgb(120, 132, 152);

pub const LIME: Color32 = Color32::from_rgb(155, 240, 11);
pub const LIME_SOFT: Color32 = Color32::from_rgb(25, 39, 14);
pub const LIME_BORDER: Color32 = Color32::from_rgb(66, 108, 18);
pub const LIME_INK: Color32 = Color32::from_rgb(10, 16, 4);

pub const CYAN: Color32 = Color32::from_rgb(56, 189, 248);
pub const CYAN_SOFT: Color32 = Color32::from_rgb(14, 34, 48);

pub const RUST: Color32 = Color32::from_rgb(251, 113, 56);
pub const RUST_SOFT: Color32 = Color32::from_rgb(44, 24, 16);

pub const VIOLET: Color32 = Color32::from_rgb(168, 122, 255);
pub const RED: Color32 = Color32::from_rgb(244, 63, 94);
pub const RED_SOFT: Color32 = Color32::from_rgb(46, 18, 25);

pub const FONT_SEMIBOLD: &str = "semibold";

pub fn semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FONT_SEMIBOLD.into()))
}

pub fn body_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

pub fn mono_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

/// Enable Windows 11 native dark caption & matching obsidian border color via DWM.
#[cfg(windows)]
pub fn enable_dark_titlebar() {
    extern "system" {
        fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> *mut core::ffi::c_void;
        fn DwmSetWindowAttribute(
            hwnd: *mut core::ffi::c_void,
            dw_attribute: u32,
            pv_attribute: *const core::ffi::c_void,
            cb_attribute: u32,
        ) -> i32;
    }
    let title: Vec<u16> = "LLM Maxxer — Big models. Tiny RAM. Pure Rust.\0".encode_utf16().collect();
    unsafe {
        let hwnd = FindWindowW(core::ptr::null(), title.as_ptr());
        if !hwnd.is_null() {
            let dark: i32 = 1;
            // DWMWA_USE_IMMERSIVE_DARK_MODE = 20
            let _ = DwmSetWindowAttribute(hwnd, 20, (&dark as *const i32).cast(), 4);
            // DWMWA_CAPTION_COLOR = 35 -> BGR 0x00100C0A (#0A0C10)
            let caption: u32 = 0x0010_0C0A;
            let _ = DwmSetWindowAttribute(hwnd, 35, (&caption as *const u32).cast(), 4);
            // DWMWA_BORDER_COLOR = 34 -> BGR 0x00241E1A (#1A1E24)
            let border: u32 = 0x0024_1E1A;
            let _ = DwmSetWindowAttribute(hwnd, 34, (&border as *const u32).cast(), 4);
        }
    }
}

#[cfg(not(windows))]
pub fn enable_dark_titlebar() {}

fn install_system_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    #[cfg(windows)]
    let (ui_paths, bold_paths, mono_paths) = (
        &["C:\\Windows\\Fonts\\segoeui.ttf", "C:\\Windows\\Fonts\\arial.ttf"][..],
        &[
            "C:\\Windows\\Fonts\\seguisb.ttf",
            "C:\\Windows\\Fonts\\segoeuib.ttf",
            "C:\\Windows\\Fonts\\arialbd.ttf",
        ][..],
        &["C:\\Windows\\Fonts\\CascadiaMono.ttf", "C:\\Windows\\Fonts\\consola.ttf"][..],
    );

    #[cfg(not(windows))]
    let (ui_paths, bold_paths, mono_paths) = (
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ][..],
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ][..],
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ][..],
    );

    let mut load_first = |name: &str, paths: &[&str]| -> bool {
        for p in paths {
            if let Ok(bytes) = std::fs::read(p) {
                let mut data = FontData::from_owned(bytes);
                if name == "sys_mono" {
                    // Sits on the same line as the body font when the two are mixed.
                    data.tweak.y_offset_factor = 0.1;
                }
                fonts.font_data.insert(name.into(), Arc::new(data));
                return true;
            }
        }
        false
    };

    if load_first("sys_ui", ui_paths) {
        fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "sys_ui".into());
    }
    if load_first("sys_semi", bold_paths) {
        fonts.families.insert(FontFamily::Name(FONT_SEMIBOLD.into()), vec!["sys_semi".into()]);
    } else {
        let fallback = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
        fonts.families.insert(FontFamily::Name(FONT_SEMIBOLD.into()), fallback);
    }
    if load_first("sys_mono", mono_paths) {
        fonts.families.entry(FontFamily::Monospace).or_default().insert(0, "sys_mono".into());
    }

    ctx.set_fonts(fonts);
}

pub fn apply_theme(ctx: &egui::Context) {
    // Force dark theme regardless of OS light mode!
    ctx.set_theme(egui::Theme::Dark);
    install_system_fonts(ctx);

    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    let mut v = egui::Visuals::dark();

    v.dark_mode = true;
    v.override_text_color = None;
    v.panel_fill = CANVAS_BG;
    v.window_fill = SURFACE;
    v.extreme_bg_color = SURFACE_IN;
    v.faint_bg_color = SURFACE;
    v.code_bg_color = SURFACE_IN;
    v.hyperlink_color = CYAN;
    v.warn_fg_color = RUST;
    v.error_fg_color = RED;

    v.selection.bg_fill = Color32::from_rgb(44, 72, 18);
    v.selection.stroke = Stroke::new(1.0_f32, LIME);

    v.window_stroke = Stroke::new(1.0_f32, BORDER_HI);
    v.window_corner_radius = CornerRadius::same(12);
    v.menu_corner_radius = CornerRadius::same(10);
    v.popup_shadow = egui::Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: Color32::from_rgba_unmultiplied(0, 0, 0, 140),
    };

    // Noninteractive
    v.widgets.noninteractive.bg_fill = CANVAS_BG;
    v.widgets.noninteractive.weak_bg_fill = CANVAS_BG;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_SEC);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(8);

    // Inactive — set BOTH bg_fill AND weak_bg_fill so buttons/inputs never flash white!
    v.widgets.inactive.bg_fill = SURFACE;
    v.widgets.inactive.weak_bg_fill = SURFACE;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    v.widgets.inactive.corner_radius = CornerRadius::same(8);

    // Hovered
    v.widgets.hovered.bg_fill = SURFACE_HI;
    v.widgets.hovered.weak_bg_fill = SURFACE_HI;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BORDER_HI);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    v.widgets.hovered.corner_radius = CornerRadius::same(8);

    // Active
    v.widgets.active.bg_fill = Color32::from_rgb(35, 43, 58);
    v.widgets.active.weak_bg_fill = Color32::from_rgb(35, 43, 58);
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, LIME_BORDER);
    v.widgets.active.fg_stroke = Stroke::new(1.0_f32, LIME);
    v.widgets.active.corner_radius = CornerRadius::same(8);

    // Open
    v.widgets.open.bg_fill = SURFACE_HI;
    v.widgets.open.weak_bg_fill = SURFACE_HI;
    v.widgets.open.bg_stroke = Stroke::new(1.0_f32, BORDER_HI);
    v.widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT);
    v.widgets.open.corner_radius = CornerRadius::same(8);

    style.visuals = v;
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 7.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.scroll.bar_width = 5.0;
    style.spacing.scroll.floating = true;
    style.spacing.scroll.handle_min_length = 28.0;

    style.text_styles.insert(egui::TextStyle::Heading, semibold(22.0));
    style.text_styles.insert(egui::TextStyle::Body, body_font(14.0));
    style.text_styles.insert(egui::TextStyle::Button, semibold(12.8));
    style.text_styles.insert(egui::TextStyle::Small, body_font(11.5));
    style.text_styles.insert(egui::TextStyle::Monospace, mono_font(12.0));

    ctx.set_style_of(egui::Theme::Dark, style.clone());
    ctx.set_style(style);
}

pub fn surface_card() -> egui::Frame {
    egui::Frame::new()
        .fill(SURFACE)
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(16))
}

/// Small tinted tag, for state that matters at a glance.
pub fn pill(ui: &mut egui::Ui, label: &str, fg: Color32, bg: Color32) {
    let galley = ui.painter().layout_no_wrap(label.to_owned(), semibold(10.5), fg);
    let (rect, _) = ui.allocate_exact_size(galley.size() + Vec2::new(18.0, 7.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(11), bg);
    ui.painter().galley(rect.center() - galley.size() * 0.5, galley, fg);
}

pub fn status_dot(ui: &mut egui::Ui, color: Color32, size: f32) {
    let (r, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    ui.painter().circle_filled(r.center(), size * 0.5, color);
}

pub fn primary_button(ui: &mut egui::Ui, label: &str, min_w: f32) -> egui::Response {
    let button =
        egui::Button::new(RichText::new(label).font(semibold(12.8)).color(LIME_INK))
            .fill(LIME)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(8));
    // Sized through `add_sized` so the label is centred.
    ui.add_sized(Vec2::new(min_w, 32.0), button)
}

pub fn icon_action_button(ui: &mut egui::Ui, icon: Icon, label: &str, fill: Color32, fg: Color32, min_w: f32) -> egui::Response {
    let text_w = label.len() as f32 * 7.5;
    let w = min_w.max(text_w + 40.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 32.0), Sense::click());
    let bg = if resp.hovered() {
        Color32::from_rgb(
            fill.r().saturating_add(16),
            fill.g().saturating_add(12),
            fill.b().saturating_add(12),
        )
    } else {
        fill
    };
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(8), bg);
    let ir = Rect::from_min_size(Pos2::new(rect.min.x + 12.0, rect.center().y - 7.0), Vec2::splat(14.0));
    paint_icon(p, ir, icon, fg);
    p.text(Pos2::new(rect.min.x + 32.0, rect.center().y), egui::Align2::LEFT_CENTER, label, semibold(12.6), fg);
    resp
}

/// Icon and label without an outline; tinted in `accent` while `active`.
pub fn toolbar_button(ui: &mut egui::Ui, icon: Icon, label: &str, active: Option<(Color32, Color32)>) -> egui::Response {
    let hover_fg = ui.visuals().strong_text_color();
    let galley = ui.painter().layout_no_wrap(label.to_owned(), semibold(12.0), Color32::PLACEHOLDER);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(galley.size().x + 40.0, 30.0), Sense::click());
    let (fg, bg) = match active {
        Some(on) => on,
        None if resp.hovered() => (hover_fg, SURFACE_HI),
        None => (TEXT_SEC, Color32::TRANSPARENT),
    };
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(8), bg);
    paint_icon(p, Rect::from_center_size(Pos2::new(rect.min.x + 17.0, rect.center().y), Vec2::splat(13.0)), icon, fg);
    p.galley(Pos2::new(rect.min.x + 30.0, rect.center().y - galley.size().y * 0.5), galley, fg);
    resp
}

pub fn secondary_button(ui: &mut egui::Ui, label: &str, min_w: f32) -> egui::Response {
    let button =
        egui::Button::new(RichText::new(label).font(semibold(12.5)).color(TEXT))
            .fill(SURFACE_HI)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(8));
    // Sized through `add_sized` so the label is centred.
    ui.add_sized(Vec2::new(min_w, 30.0), button)
}

pub fn ghost_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).font(body_font(12.5)).color(TEXT_SEC))
            .fill(Color32::TRANSPARENT)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(0.0, 29.0)),
    )
}

pub fn danger_button(ui: &mut egui::Ui, label: &str, min_w: f32) -> egui::Response {
    let button =
        egui::Button::new(RichText::new(label).font(semibold(12.8)).color(Color32::WHITE))
            .fill(RED)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(8));
    // Sized through `add_sized` so the label is centred.
    ui.add_sized(Vec2::new(min_w, 32.0), button)
}

/// Sleek vector micro-icons drawn via `egui::Painter`.
#[derive(Clone, Copy)]
pub enum Icon {
    Chat,
    Models,
    Server,
    Diag,
    Folder,
    Refresh,
    Panel,
    Send,
    Stop,
    Code,
    Plus,
    Copy,
    Save,
    Trash,
    Edit,
    Close,
    Down,
    Check,
}

pub fn paint_icon(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    let c = rect.center();
    let r = rect.width().min(rect.height()) * 0.42;
    let st = Stroke::new(1.6_f32, color);
    match icon {
        Icon::Chat => {
            let b = Rect::from_center_size(Pos2::new(c.x, c.y - r * 0.1), Vec2::new(r * 1.85, r * 1.45));
            painter.rect_stroke(b, CornerRadius::same(3), st, StrokeKind::Middle);
            painter.line_segment([Pos2::new(b.min.x + r * 0.4, b.max.y), Pos2::new(b.min.x + r * 0.15, b.max.y + r * 0.42)], st);
            painter.line_segment([Pos2::new(b.min.x + r * 0.15, b.max.y + r * 0.42), Pos2::new(b.min.x + r * 0.85, b.max.y)], st);
        }
        Icon::Models => {
            let pts_top = vec![
                Pos2::new(c.x, c.y - r * 0.9),
                Pos2::new(c.x + r * 0.95, c.y - r * 0.35),
                Pos2::new(c.x, c.y + r * 0.2),
                Pos2::new(c.x - r * 0.95, c.y - r * 0.35),
            ];
            painter.add(egui::Shape::closed_line(pts_top, st));
            painter.line_segment([Pos2::new(c.x - r * 0.95, c.y + r * 0.15), Pos2::new(c.x, c.y + r * 0.68)], st);
            painter.line_segment([Pos2::new(c.x, c.y + r * 0.68), Pos2::new(c.x + r * 0.95, c.y + r * 0.15)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.95, c.y + r * 0.55), Pos2::new(c.x, c.y + r * 1.05)], st);
            painter.line_segment([Pos2::new(c.x, c.y + r * 1.05), Pos2::new(c.x + r * 0.95, c.y + r * 0.55)], st);
        }
        Icon::Server => {
            let top = Rect::from_center_size(Pos2::new(c.x, c.y - r * 0.48), Vec2::new(r * 1.85, r * 0.72));
            let bot = Rect::from_center_size(Pos2::new(c.x, c.y + r * 0.48), Vec2::new(r * 1.85, r * 0.72));
            painter.rect_stroke(top, CornerRadius::same(2), st, StrokeKind::Middle);
            painter.rect_stroke(bot, CornerRadius::same(2), st, StrokeKind::Middle);
            painter.circle_filled(Pos2::new(top.max.x - r * 0.38, top.center().y), 1.4, color);
            painter.circle_filled(Pos2::new(bot.max.x - r * 0.38, bot.center().y), 1.4, color);
        }
        Icon::Diag => {
            painter.line_segment([Pos2::new(c.x - r, c.y), Pos2::new(c.x - r * 0.42, c.y)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.42, c.y), Pos2::new(c.x - r * 0.14, c.y - r * 0.85)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.14, c.y - r * 0.85), Pos2::new(c.x + r * 0.22, c.y + r * 0.78)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.22, c.y + r * 0.78), Pos2::new(c.x + r * 0.48, c.y)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.48, c.y), Pos2::new(c.x + r, c.y)], st);
        }
        Icon::Folder => {
            let b = Rect::from_center_size(Pos2::new(c.x, c.y + r * 0.1), Vec2::new(r * 1.9, r * 1.35));
            painter.rect_stroke(b, CornerRadius::same(2), st, StrokeKind::Middle);
            painter.line_segment([Pos2::new(b.min.x, b.min.y), Pos2::new(b.min.x + r * 0.72, b.min.y)], st);
            painter.line_segment([Pos2::new(b.min.x + r * 0.08, b.min.y - r * 0.28), Pos2::new(b.min.x + r * 0.65, b.min.y - r * 0.28)], st);
        }
        Icon::Refresh => {
            let segs = 14;
            let mut pts = Vec::with_capacity(segs);
            for i in 0..segs {
                let a = -0.3 + (i as f32 / (segs - 1) as f32) * 5.1;
                pts.push(Pos2::new(c.x + a.cos() * r * 0.8, c.y + a.sin() * r * 0.8));
            }
            painter.add(egui::Shape::line(pts, st));
            painter.circle_filled(Pos2::new(c.x + r * 0.76, c.y - r * 0.24), 1.8, color);
        }
        Icon::Panel => {
            let b = Rect::from_center_size(c, Vec2::new(r * 1.9, r * 1.55));
            painter.rect_stroke(b, CornerRadius::same(3), st, StrokeKind::Middle);
            painter.line_segment([Pos2::new(b.max.x - r * 0.6, b.min.y), Pos2::new(b.max.x - r * 0.6, b.max.y)], st);
        }
        Icon::Down => {
            painter.line_segment([Pos2::new(c.x - r * 0.55, c.y - r * 0.28), Pos2::new(c.x, c.y + r * 0.28)], st);
            painter.line_segment([Pos2::new(c.x, c.y + r * 0.28), Pos2::new(c.x + r * 0.55, c.y - r * 0.28)], st);
        }
        Icon::Check => {
            painter.line_segment([Pos2::new(c.x - r * 0.65, c.y + r * 0.05), Pos2::new(c.x - r * 0.15, c.y + r * 0.5)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.15, c.y + r * 0.5), Pos2::new(c.x + r * 0.7, c.y - r * 0.5)], st);
        }
        Icon::Send => {
            let pts = vec![
                Pos2::new(c.x - r * 0.85, c.y - r * 0.65),
                Pos2::new(c.x + r * 0.9, c.y),
                Pos2::new(c.x - r * 0.85, c.y + r * 0.65),
                Pos2::new(c.x - r * 0.45, c.y),
            ];
            painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        Icon::Stop => {
            let b = Rect::from_center_size(c, Vec2::splat(r * 1.15));
            painter.rect_filled(b, CornerRadius::same(2), color);
        }
        Icon::Code => {
            // Crisp </> glyph
            painter.line_segment([Pos2::new(c.x - r * 0.48, c.y - r * 0.52), Pos2::new(c.x - r * 0.95, c.y)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.95, c.y), Pos2::new(c.x - r * 0.48, c.y + r * 0.52)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.48, c.y - r * 0.52), Pos2::new(c.x + r * 0.95, c.y)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.95, c.y), Pos2::new(c.x + r * 0.48, c.y + r * 0.52)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.16, c.y + r * 0.68), Pos2::new(c.x + r * 0.16, c.y - r * 0.68)], st);
        }
        Icon::Plus => {
            painter.line_segment([Pos2::new(c.x - r * 0.68, c.y), Pos2::new(c.x + r * 0.68, c.y)], st);
            painter.line_segment([Pos2::new(c.x, c.y - r * 0.68), Pos2::new(c.x, c.y + r * 0.68)], st);
        }
        Icon::Copy => {
            let back = Rect::from_center_size(Pos2::new(c.x - r * 0.22, c.y - r * 0.22), Vec2::splat(r * 1.15));
            let front = Rect::from_center_size(Pos2::new(c.x + r * 0.22, c.y + r * 0.22), Vec2::splat(r * 1.15));
            painter.rect_stroke(back, CornerRadius::same(2), Stroke::new(1.3_f32, color), StrokeKind::Middle);
            painter.rect_filled(front, CornerRadius::same(2), SURFACE);
            painter.rect_stroke(front, CornerRadius::same(2), Stroke::new(1.3_f32, color), StrokeKind::Middle);
        }
        Icon::Save => {
            painter.line_segment([Pos2::new(c.x, c.y - r * 0.72), Pos2::new(c.x, c.y + r * 0.28)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.42, c.y - r * 0.12), Pos2::new(c.x, c.y + r * 0.3)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.42, c.y - r * 0.12), Pos2::new(c.x, c.y + r * 0.3)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.72, c.y + r * 0.68), Pos2::new(c.x + r * 0.72, c.y + r * 0.68)], st);
        }
        Icon::Trash => {
            let body = Rect::from_min_max(Pos2::new(c.x - r * 0.56, c.y - r * 0.32), Pos2::new(c.x + r * 0.56, c.y + r * 0.75));
            painter.rect_stroke(body, CornerRadius::same(2), Stroke::new(1.35_f32, color), StrokeKind::Middle);
            painter.line_segment([Pos2::new(c.x - r * 0.78, c.y - r * 0.35), Pos2::new(c.x + r * 0.78, c.y - r * 0.35)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.28, c.y - r * 0.68), Pos2::new(c.x + r * 0.28, c.y - r * 0.68)], st);
        }
        Icon::Edit => {
            painter.line_segment([Pos2::new(c.x - r * 0.65, c.y + r * 0.65), Pos2::new(c.x + r * 0.55, c.y - r * 0.55)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.32, c.y - r * 0.78), Pos2::new(c.x + r * 0.78, c.y - r * 0.32)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.72, c.y + r * 0.72), Pos2::new(c.x - r * 0.22, c.y + r * 0.62)], Stroke::new(1.2_f32, color));
        }
        Icon::Close => {
            painter.line_segment([Pos2::new(c.x - r * 0.58, c.y - r * 0.58), Pos2::new(c.x + r * 0.58, c.y + r * 0.58)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.58, c.y - r * 0.58), Pos2::new(c.x - r * 0.58, c.y + r * 0.58)], st);
        }
    }
}

/// Sleek sidebar navigation row with icon + soft active pill + subtle left indicator bar.
pub fn nav_row(ui: &mut egui::Ui, icon: Icon, label: &str, active: bool) -> egui::Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 36.0), Sense::click());
    let bg = if active {
        SURFACE_HI
    } else if resp.hovered() {
        Color32::from_rgb(20, 24, 33)
    } else {
        Color32::TRANSPARENT
    };
    let fg = if active {
        TEXT
    } else if resp.hovered() {
        Color32::from_rgb(215, 222, 234)
    } else {
        TEXT_SEC
    };
    let icon_col = if active { LIME } else { fg };

    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(8), bg);
    if active {
        let bar = Rect::from_min_size(Pos2::new(rect.min.x + 2.0, rect.min.y + 8.0), Vec2::new(3.0, rect.height() - 16.0));
        p.rect_filled(bar, CornerRadius::same(2), LIME);
    }
    let ir = Rect::from_min_size(Pos2::new(rect.min.x + 12.0, rect.center().y - 8.0), Vec2::splat(16.0));
    paint_icon(p, ir, icon, icon_col);
    p.text(
        Pos2::new(rect.min.x + 36.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        if active { semibold(13.2) } else { body_font(13.2) },
        fg,
    );
    resp
}

/// Square borderless icon button.
pub fn icon_button(ui: &mut egui::Ui, icon: Icon, size: f32, active: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
    if active || resp.hovered() {
        ui.painter().rect_filled(rect, CornerRadius::same(8), SURFACE_HI);
    }
    let fg = if active || resp.hovered() { TEXT } else { TEXT_SEC };
    paint_icon(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat((size * 0.5).round())), icon, fg);
    resp
}

/// Busy indicator that redraws about 16 times a second. The stock egui spinner redraws at the
/// full display rate, which takes GPU time away from the model.
pub fn spinner(ui: &mut egui::Ui, size: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(60));
    let start = ui.input(|i| i.time) as f32 * 5.0 % std::f32::consts::TAU;
    let points = (0..=18).map(|k| rect.center() + Vec2::angled(start + k as f32 * 0.25) * (size * 0.5 - 1.5)).collect();
    ui.painter().add(egui::Shape::line(points, Stroke::new(1.8_f32, color)));
}

/// Small capitals heading above a group.
pub fn section_title(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text.to_uppercase()).font(semibold(10.5)).color(TEXT_DIM));
}

/// One track split into equal choices; the chosen one is lime. Returns the index that was clicked.
pub fn segmented(ui: &mut egui::Ui, labels: &[&str], selected: Option<usize>, width: f32) -> Option<usize> {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 26.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(7), SURFACE_IN);
    let id = ui.next_auto_id();
    ui.skip_ahead_auto_ids(1);
    let w = rect.width() / labels.len().max(1) as f32;
    let mut clicked = None;
    for (i, label) in labels.iter().enumerate() {
        let r = Rect::from_min_size(Pos2::new(rect.min.x + w * i as f32, rect.min.y), Vec2::new(w, rect.height()));
        let resp = ui.interact(r, id.with(i), Sense::click());
        let on = selected == Some(i);
        if on {
            ui.painter().rect_filled(r.shrink(2.0), CornerRadius::same(5), LIME);
        }
        let fg = if on { LIME_INK } else if resp.hovered() { TEXT } else { TEXT_SEC };
        ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, label, semibold(11.0), fg);
        if resp.clicked() {
            clicked = Some(i);
        }
    }
    clicked
}

/// Custom pill toggle switch (replaces ugly default checkbox).
pub fn ui_toggle(ui: &mut egui::Ui, on: &mut bool, label: &str) -> egui::Response {
    let resp = ui
        .horizontal(|ui| {
            ui.label(RichText::new(label).font(body_font(12.5)).color(TEXT_SEC));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (rect, r) = ui.allocate_exact_size(Vec2::new(34.0, 18.0), Sense::click());
                if r.clicked() {
                    *on = !*on;
                }
                let t = ui.ctx().animate_bool_responsive(r.id, *on);
                let track = lerp_color(Color32::from_rgb(42, 49, 63), LIME, t);
                let knob = lerp_color(Color32::from_rgb(185, 195, 210), LIME_INK, t);
                let p = ui.painter();
                p.rect_filled(rect, CornerRadius::same(9), track);
                let cx = rect.min.x + 9.0 + t * (rect.width() - 18.0);
                p.circle_filled(Pos2::new(cx, rect.center().y), 6.5, knob);
                r
            })
            .inner
        })
        .inner;
    resp
}

/// Sleek custom dark slider row with right-aligned dark monospace value badge.
pub fn ui_slider_f32(
    ui: &mut egui::Ui,
    _id: impl std::hash::Hash,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f32,
    display_fn: impl FnOnce(f32) -> String,
    accent: Color32,
) {
    let display = display_fn(*value);
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).font(body_font(12.0)).color(TEXT_SEC));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(display).font(mono_font(11.5)).color(TEXT));
        });
    });

    let w = ui.available_width().max(80.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 18.0), Sense::click_and_drag());
    let min = *range.start();
    let max = *range.end();
    if resp.dragged() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let t = ((pos.x - (rect.min.x + 6.0)) / (rect.width() - 12.0).max(1.0)).clamp(0.0, 1.0);
            let mut v = min + t * (max - min);
            if step > 0.0 {
                v = ((v / step).round() * step).clamp(min, max);
            }
            *value = v;
        }
    }
    let t = ((*value - min) / (max - min).max(1e-6)).clamp(0.0, 1.0);
    let p = ui.painter();
    let track_h = 4.0;
    let track = Rect::from_min_size(Pos2::new(rect.min.x + 6.0, rect.center().y - track_h * 0.5), Vec2::new(rect.width() - 12.0, track_h));
    p.rect_filled(track, CornerRadius::same(2), TRACK_BG);
    let fill = Rect::from_min_size(track.min, Vec2::new(track.width() * t, track_h));
    p.rect_filled(fill, CornerRadius::same(2), accent);
    let kx = track.min.x + track.width() * t;
    let rad = if resp.hovered() || resp.dragged() { 7.0 } else { 5.8 };
    if resp.hovered() || resp.dragged() {
        p.circle_filled(Pos2::new(kx, rect.center().y), 11.0, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 40));
    }
    p.circle_filled(Pos2::new(kx, rect.center().y), rad, Color32::from_rgb(245, 248, 252));
    p.circle_stroke(Pos2::new(kx, rect.center().y), rad, Stroke::new(1.6_f32, accent));
}

pub fn ui_slider_u64(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash,
    label: &str,
    value: &mut u64,
    range: std::ops::RangeInclusive<u64>,
    step: u64,
    unit: &str,
    accent: Color32,
) {
    let mut f = *value as f32;
    let u = unit.to_string();
    ui_slider_f32(ui, id, label, &mut f, (*range.start() as f32)..=(*range.end() as f32), step as f32, |v| format!("{:.0}{u}", v), accent);
    *value = f.round() as u64;
}

pub fn ui_slider_usize(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash,
    label: &str,
    value: &mut usize,
    range: std::ops::RangeInclusive<usize>,
    step: usize,
    unit: &str,
    accent: Color32,
) {
    let mut f = *value as f32;
    let u = unit.to_string();
    ui_slider_f32(ui, id, label, &mut f, (*range.start() as f32)..=(*range.end() as f32), step as f32, |v| format!("{:.0}{u}", v), accent);
    *value = f.round() as usize;
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let f = |x: u8, y: u8| -> u8 { (x as f32 + (y as f32 - x as f32) * t).round().clamp(0.0, 255.0) as u8 };
    Color32::from_rgb(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()))
}

/// Crisp vector LLM Maxxer brand mark (3 stacked tiers + lightning thrust).
pub fn draw_logo(ui: &mut egui::Ui, size: f32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let p = ui.painter_at(rect);
    let s = size / 64.0;
    let pt = |x: f32, y: f32| Pos2::new(rect.min.x + x * s, rect.min.y + y * s);

    p.rect_filled(rect, CornerRadius::same((14.0 * s) as u8), Color32::from_rgb(16, 20, 28));
    p.rect_stroke(rect.shrink(1.0), CornerRadius::same((13.0 * s) as u8), Stroke::new(1.8_f32 * s, Color32::from_rgb(120, 205, 16)), StrokeKind::Inside);

    p.add(egui::Shape::convex_polygon(vec![pt(16.0, 19.0), pt(38.0, 19.0), pt(33.0, 27.0), pt(16.0, 27.0)], LIME, Stroke::NONE));
    p.add(egui::Shape::convex_polygon(vec![pt(16.0, 30.0), pt(48.0, 30.0), pt(44.0, 37.0), pt(16.0, 37.0)], CYAN, Stroke::NONE));
    p.add(egui::Shape::convex_polygon(vec![pt(16.0, 41.0), pt(44.0, 41.0), pt(39.0, 49.0), pt(16.0, 49.0)], RUST, Stroke::NONE));
    p.add(egui::Shape::convex_polygon(vec![pt(40.0, 15.0), pt(45.0, 15.0), pt(37.0, 29.0), pt(29.0, 33.0)], Color32::WHITE, Stroke::NONE));
    p.add(egui::Shape::convex_polygon(vec![pt(39.0, 33.0), pt(48.0, 29.0), pt(32.0, 49.0), pt(34.0, 33.0)], Color32::WHITE, Stroke::NONE));
    resp
}

pub fn draw_progress_bar(ui: &mut egui::Ui, label: &str, value_text: &str, frac: f32, color: Color32) {
    let f = frac.clamp(0.0, 1.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).font(body_font(11.5)).color(TEXT_SEC));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(value_text).font(mono_font(11.0)).color(TEXT));
        });
    });
    let w = ui.available_width().max(40.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 6.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(3), TRACK_BG);
    if f > 0.002 {
        let fill = Rect::from_min_size(rect.min, Vec2::new((rect.width() * f).max(4.0), rect.height()));
        p.rect_filled(fill, CornerRadius::same(3), color);
    }
}

pub fn draw_tier_bar(ui: &mut egui::Ui, height: f32, trunk: u64, vram: u64, ram: u64, nvme: u64) {
    let total = trunk.saturating_add(vram).saturating_add(ram).saturating_add(nvme).max(1) as f32;
    let w = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, height), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(8), SURFACE_IN);

    let segs = [
        (trunk, VIOLET, "Trunk", Color32::WHITE),
        (vram, LIME, "VRAM Pool", LIME_INK),
        (ram, CYAN, "RAM", SIDEBAR_BG),
        (nvme, RUST, "Direct-NVMe", Color32::WHITE),
    ];
    let mut x = rect.min.x + 2.0;
    let inner_w = (rect.width() - 4.0).max(1.0);
    let inner_h = (rect.height() - 4.0).max(1.0);
    let inner_y = rect.min.y + 2.0;

    for (bytes, color, text, fg) in segs {
        if bytes == 0 {
            continue;
        }
        let sw = (bytes as f32 / total) * inner_w;
        let r = Rect::from_min_size(Pos2::new(x, inner_y), Vec2::new((sw - 1.0).max(2.0), inner_h));
        p.rect_filled(r, CornerRadius::same(5), color);
        if sw > 72.0 {
            p.text(r.center(), egui::Align2::CENTER_CENTER, text, semibold(11.0), fg);
        }
        x += sw;
    }
}

pub fn draw_sparkline(ui: &mut egui::Ui, samples: &[f32], color: Color32, height: f32) {
    let w = ui.available_width().max(60.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, height), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(8), SURFACE_IN);

    if samples.len() < 2 {
        p.text(rect.center(), egui::Align2::CENTER_CENTER, "Waiting for tokens", body_font(11.5), TEXT_DIM);
        return;
    }
    let max_v = samples.iter().copied().fold(1.0f32, f32::max).max(1.0) * 1.15;
    let pad = 6.0;
    let inner_w = rect.width() - pad * 2.0;
    let inner_h = rect.height() - pad * 2.0;
    let n = samples.len();
    let mut pts = Vec::with_capacity(n);
    for (i, &v) in samples.iter().enumerate() {
        let tx = i as f32 / (n - 1) as f32;
        let ty = (v / max_v).clamp(0.0, 1.0);
        pts.push(Pos2::new(rect.min.x + pad + tx * inner_w, rect.max.y - pad - ty * inner_h));
    }
    let alpha = |a| Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), a);
    let mut fill = egui::Mesh::default();
    for (i, pt) in pts.iter().enumerate() {
        fill.colored_vertex(*pt, alpha(80));
        fill.colored_vertex(Pos2::new(pt.x, rect.max.y - pad), alpha(8));
        if i > 0 {
            let k = i as u32 * 2;
            fill.add_triangle(k - 2, k - 1, k);
            fill.add_triangle(k - 1, k, k + 1);
        }
    }
    p.add(egui::Shape::mesh(fill));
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
                let t = ((fx + fy) / 128.0).clamp(0.0, 1.0);
                let (r, g, b) = if t < 0.55 {
                    let u = t / 0.55;
                    ((155.0 + (56.0 - 155.0) * u) as u8, (240.0 + (189.0 - 240.0) * u) as u8, (11.0 + (248.0 - 11.0) * u) as u8)
                } else {
                    let u = (t - 0.55) / 0.45;
                    ((56.0 + (251.0 - 56.0) * u) as u8, (189.0 + (113.0 - 189.0) * u) as u8, (248.0 + (56.0 - 248.0) * u) as u8)
                };
                set_px(&mut rgba, x, y, r, g, b, 255);
                continue;
            }
            let mut col = (14u8, 17u8, 24u8);
            if (19.0..=27.0).contains(&fy) && fx >= 16.0 && fx <= 38.0 - (fy - 19.0) * 0.625 {
                col = (155, 240, 11);
            } else if (30.0..=37.0).contains(&fy) && fx >= 16.0 && fx <= 48.0 - (fy - 30.0) * 0.57 {
                col = (56, 189, 248);
            } else if (41.0..=49.0).contains(&fy) && fx >= 16.0 && fx <= 44.0 - (fy - 41.0) * 0.625 {
                col = (251, 113, 56);
            }
            let upper = (15.0..=33.0).contains(&fy) && fx >= 40.0 - (fy - 15.0) * 0.61 && fx <= 45.0 - (fy - 15.0) * 0.35;
            let lower = (30.0..=49.0).contains(&fy) && fx >= 39.0 - (fy - 30.0) * 0.38 && fx <= 48.0 - (fy - 30.0) * 0.85;
            if upper || lower {
                col = (248, 250, 252);
            }
            set_px(&mut rgba, x, y, col.0, col.1, col.2, 255);
        }
    }
    egui::IconData { rgba, width: size as u32, height: size as u32 }
}
