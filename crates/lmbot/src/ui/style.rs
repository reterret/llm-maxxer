//! LMBot's look: light and dark palettes, bot avatars, glyphs and small widgets.

use eframe::egui::{
    self, pos2, vec2, Color32 as Color, CursorIcon, FontId, Painter, Pos2, Rect, Response, Sense,
    Shape, Stroke, StrokeKind, Ui, Vec2,
};
use lmx_gui::theme::{body_font, paint_icon, semibold, Icon};
use std::{f32::consts::TAU, time::Duration};

pub struct Palette {
    pub bg: Color,
    pub side: Color,
    pub hover: Color,
    pub selected: Color,
    pub line: Color,
    /// Bot messages and inline cards.
    pub bubble: Color,
    pub sheet: Color,
    pub text: Color,
    pub sec: Color,
    pub dim: Color,
    /// User messages and primary buttons.
    pub ink: Color,
    pub on_ink: Color,
    pub code_inline: Color,
    pub good: Color,
    pub warn: Color,
    pub bad: Color,
    /// The working light.
    pub busy: Color,
}

const fn rgb(v: u32) -> Color {
    Color::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
}

pub const LIGHT: Palette = Palette {
    bg: rgb(0xFFFFFF),
    side: rgb(0xF6F6F4),
    hover: rgb(0xEFEFEC),
    selected: rgb(0xE7E7E4),
    line: rgb(0xE7E7E4),
    bubble: rgb(0xECECEA),
    sheet: rgb(0xFFFFFF),
    text: rgb(0x111111),
    sec: rgb(0x5C5C59),
    dim: rgb(0x858581),
    ink: rgb(0x0C0C0C),
    on_ink: rgb(0xFFFFFF),
    code_inline: rgb(0xDEDEDA),
    good: rgb(0x16874A),
    warn: rgb(0xB45309),
    bad: rgb(0xC92A37),
    busy: rgb(0x8B5CF6),
};

pub const DARK: Palette = Palette {
    bg: rgb(0x111112),
    side: rgb(0x19191B),
    hover: rgb(0x222225),
    selected: rgb(0x2A2A2E),
    line: rgb(0x2C2C30),
    bubble: rgb(0x242427),
    sheet: rgb(0x161618),
    text: rgb(0xEDEDEC),
    sec: rgb(0xB0B0AD),
    dim: rgb(0x85857F),
    ink: rgb(0xF1F1EF),
    on_ink: rgb(0x0C0C0C),
    code_inline: rgb(0x37373C),
    good: rgb(0x4ADE80),
    warn: rgb(0xFBBF6A),
    bad: rgb(0xFB7185),
    busy: rgb(0xA78BFA),
};

pub fn pal(ui: &Ui) -> &'static Palette {
    if ui.visuals().dark_mode {
        &DARK
    } else {
        &LIGHT
    }
}

/// Restyles egui on top of the fonts and spacing LLM Maxxer installs.
pub fn apply(ctx: &egui::Context, dark: bool) {
    let (theme, p, mut v) = if dark {
        (egui::Theme::Dark, &DARK, egui::Visuals::dark())
    } else {
        (egui::Theme::Light, &LIGHT, egui::Visuals::light())
    };
    let mut style = (*ctx.style()).clone();
    v.panel_fill = p.bg;
    v.window_fill = p.sheet;
    v.extreme_bg_color = p.sheet;
    v.faint_bg_color = p.bubble;
    v.code_bg_color = p.code_inline;
    v.hyperlink_color = rgb(if dark { 0x7AAFF5 } else { 0x1D5FD1 });
    v.warn_fg_color = p.warn;
    v.error_fg_color = p.bad;
    v.selection.bg_fill = rgb(if dark { 0x2F4A73 } else { 0xC9DDFB });
    v.selection.stroke = Stroke::new(1.0_f32, p.text);
    v.window_stroke = Stroke::new(1.0_f32, p.line);
    v.window_corner_radius = 16.into();
    v.menu_corner_radius = 12.into();
    v.popup_shadow = shadow(if dark { 130 } else { 36 });
    let w = &mut v.widgets;
    for (state, fill, stroke) in [
        (&mut w.noninteractive, p.bg, p.line),
        (&mut w.inactive, p.bubble, p.line),
        (&mut w.hovered, p.hover, p.dim),
        (&mut w.active, p.selected, p.dim),
        (&mut w.open, p.selected, p.line),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::new(1.0_f32, stroke);
        state.fg_stroke = Stroke::new(1.0_f32, p.text);
        state.corner_radius = 9.into();
        state.expansion = 0.;
    }
    style.visuals = v;
    style
        .text_styles
        .insert(egui::TextStyle::Body, body_font(14.));
    style
        .text_styles
        .insert(egui::TextStyle::Button, semibold(13.));
    ctx.set_theme(theme);
    ctx.set_style_of(theme, style);
    ctx.send_viewport_cmd(egui::ViewportCommand::SetTheme(if dark {
        egui::SystemTheme::Dark
    } else {
        egui::SystemTheme::Light
    }));
}

pub fn shadow(alpha: u8) -> egui::Shadow {
    egui::Shadow {
        offset: [0, 4],
        blur: 18,
        spread: 0,
        color: Color::from_black_alpha(alpha),
    }
}

// ---------------------------------------------------------------------------------------------
// Avatars: one flat shape per bot, with two eyes.

const AVATARS: usize = 8;

pub fn bot_color(i: usize) -> Color {
    rgb([
        0x8B55F6, 0xFF8A00, 0x00B8A0, 0xF8338F, 0x1483FF, 0x8F9096, 0xF0303F, 0x9A6B40,
    ][i % AVATARS])
}

#[derive(Clone, Copy, PartialEq)]
pub enum Mood {
    Idle,
    Working,
}

/// A polygon with rounded corners; `round` is the length cut from each side of a corner.
fn rounded(corners: &[Vec2], round: f32) -> Vec<Vec2> {
    let n = corners.len();
    let mut out = Vec::with_capacity(n * 7);
    for i in 0..n {
        let (a, b, c) = (corners[(i + n - 1) % n], corners[i], corners[(i + 1) % n]);
        let cut = |to: Vec2| b + (to - b).normalized() * round.min((to - b).length() * 0.5);
        let (from, to) = (cut(a), cut(c));
        for k in 0..=6 {
            let t = k as f32 / 6.;
            out.push(from * (1. - t) * (1. - t) + b * 2. * t * (1. - t) + to * t * t);
        }
    }
    out
}

fn body(p: &Painter, c: Pos2, r: f32, i: usize, color: Color) {
    let fill = |points: Vec<Vec2>| {
        p.add(Shape::convex_polygon(
            points.into_iter().map(|v| c + v * r).collect(),
            color,
            Stroke::NONE,
        ));
    };
    let ring = |n: usize, turn: f32| -> Vec<Vec2> {
        (0..n)
            .map(|k| Vec2::angled(turn + k as f32 * TAU / n as f32))
            .collect()
    };
    match i % AVATARS {
        0 => {
            p.circle_filled(c, r, color);
        }
        1 => fill(rounded(&ring(6, -TAU / 4.), 0.28)),
        2 => fill(rounded(
            &[
                vec2(-0.9, -0.9),
                vec2(0.9, -0.9),
                vec2(0.9, 0.9),
                vec2(-0.9, 0.9),
            ],
            0.62,
        )),
        3 => fill(rounded(
            &[vec2(0., -1.08), vec2(1.12, 0.86), vec2(-1.12, 0.86)],
            0.5,
        )),
        4 => {
            // A drop: a circle with a tip above it.
            let (centre, radius) = (vec2(0., 0.2), 0.82_f32);
            let half = (radius / 1.3).acos();
            let mut points = vec![vec2(0., -1.1)];
            let (from, to) = (-TAU / 4. + half, TAU * 0.75 - half);
            points.extend(
                (0..=28)
                    .map(|k| centre + Vec2::angled(from + (to - from) * k as f32 / 28.) * radius),
            );
            fill(points);
        }
        5 => {
            for (x, y, s) in [(-0.5, 0.18, 0.5), (0.5, 0.18, 0.5), (0.02, -0.2, 0.65)] {
                p.circle_filled(c + vec2(x, y) * r, s * r, color);
            }
            p.rect_filled(
                Rect::from_min_max(c + vec2(-0.5, 0.1) * r, c + vec2(0.5, 0.68) * r),
                0,
                color,
            );
        }
        6 => {
            p.rect_filled(
                Rect::from_center_size(c, vec2(2.1, 1.5) * r),
                (0.75 * r).min(127.),
                color,
            );
        }
        _ => fill(
            ring(48, 0.)
                .into_iter()
                .map(|v| vec2(v.x * 0.98, v.y * if v.y < 0. { 1.06 } else { 0.9 }))
                .collect(),
        ),
    }
}

pub fn avatar(ui: &Ui, p: &Painter, c: Pos2, r: f32, i: usize, mood: Mood) {
    let time = ui.input(|input| input.time) as f32;
    let (mut look, mut bob, mut open) = (vec2(0., 0.), 0., 1.);
    if mood == Mood::Working {
        ui.ctx().request_repaint_after(Duration::from_millis(60));
        look = vec2((time * 2.6).sin() * 0.24, (time * 1.7).cos() * 0.08);
        bob = (time * 5.2).sin() * 0.05 * r;
        if (time + i as f32) % 2.4 < 0.12 {
            open = 0.15;
        }
    }
    let c = c + vec2(0., bob);
    body(p, c, r, i, bot_color(i));
    let stroke = Stroke::new(r * 0.17, Color::WHITE);
    for (x, top) in [(-0.4, -0.42), (0.02, -0.3)] {
        let a = c + (vec2(x, top) + look) * r;
        let b = a + vec2(0.1, 0.3 * open) * r;
        p.line_segment([a, b], stroke);
        p.circle_filled(a, stroke.width * 0.5, Color::WHITE);
        p.circle_filled(b, stroke.width * 0.5, Color::WHITE);
    }
}

/// Reserves room in the layout and paints the avatar there.
pub fn avatar_widget(ui: &mut Ui, r: f32, i: usize, mood: Mood) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(r * 2.2), Sense::click());
    avatar(ui, ui.painter(), rect.center(), r, i, mood);
    resp
}

/// The window icon is the first bot's avatar.
pub fn window_icon() -> egui::IconData {
    let mut rgba = Vec::with_capacity(64 * 64 * 4);
    let eyes = [
        (pos2(19.6, 18.6), pos2(22.8, 28.2)),
        (pos2(32.6, 22.4), pos2(35.8, 32.)),
    ];
    for y in 0..64 {
        for x in 0..64 {
            let at = pos2(x as f32 + 0.5, y as f32 + 0.5);
            let cover = (31.0 - at.distance(pos2(32., 32.))).clamp(0., 1.);
            let eye = eyes
                .iter()
                .map(|&(a, b)| {
                    let t = ((at - a).dot(b - a) / (b - a).length_sq()).clamp(0., 1.);
                    (3.2 - at.distance(a + (b - a) * t)).clamp(0., 1.)
                })
                .fold(0., f32::max);
            let c = bot_color(0).lerp_to_gamma(Color::WHITE, eye);
            rgba.extend_from_slice(&[c.r(), c.g(), c.b(), (cover * 255.) as u8]);
        }
    }
    egui::IconData {
        rgba,
        width: 64,
        height: 64,
    }
}

// ---------------------------------------------------------------------------------------------
// Glyphs and widgets.

#[derive(Clone, Copy)]
pub enum Glyph {
    Plus,
    Compose,
    Search,
    Folder,
    Bolt,
    Save,
    Trash,
    Close,
    Down,
    Send,
    Stop,
    Monitor,
    Gear,
    Clock,
    Pause,
    Plug,
    Copy,
}

pub fn glyph(p: &Painter, c: Pos2, size: f32, kind: Glyph, color: Color) {
    let r = size * 0.42;
    let st = Stroke::new(1.5_f32, color);
    let at = |x: f32, y: f32| c + vec2(x, y) * r;
    let line = |a: (f32, f32), b: (f32, f32)| {
        p.line_segment([at(a.0, a.1), at(b.0, b.1)], st);
    };
    let outline = |a: (f32, f32), b: (f32, f32), radius: u8| {
        p.rect_stroke(
            Rect::from_min_max(at(a.0, a.1), at(b.0, b.1)),
            radius,
            st,
            StrokeKind::Middle,
        );
    };
    let shared = match kind {
        Glyph::Plus => Some(Icon::Plus),
        Glyph::Compose => Some(Icon::Edit),
        Glyph::Search => Some(Icon::Search),
        Glyph::Folder => Some(Icon::Folder),
        Glyph::Bolt => Some(Icon::Bolt),
        Glyph::Save => Some(Icon::Save),
        Glyph::Trash => Some(Icon::Trash),
        Glyph::Close => Some(Icon::Close),
        Glyph::Down => Some(Icon::Down),
        Glyph::Send => Some(Icon::Send),
        Glyph::Stop => Some(Icon::Stop),
        Glyph::Monitor => {
            outline((-0.95, -0.72), (0.95, 0.45), 3);
            line((0., 0.45), (0., 0.82));
            line((-0.45, 0.85), (0.45, 0.85));
            None
        }
        Glyph::Gear => {
            p.circle_stroke(c, r * 0.56, st);
            p.circle_stroke(c, r * 0.16, st);
            for k in 0..8 {
                let d = Vec2::angled(k as f32 * TAU / 8.);
                p.line_segment([c + d * r * 0.6, c + d * r * 0.95], st);
            }
            None
        }
        Glyph::Clock => {
            p.circle_stroke(c, r * 0.85, st);
            line((0., -0.42), (0., 0.));
            line((0., 0.), (0.36, 0.2));
            None
        }
        Glyph::Pause => {
            p.circle_stroke(c, r * 0.85, st);
            line((-0.23, -0.32), (-0.23, 0.32));
            line((0.23, -0.32), (0.23, 0.32));
            None
        }
        Glyph::Plug => {
            line((-0.35, -0.95), (-0.35, -0.45));
            line((0.35, -0.95), (0.35, -0.45));
            outline((-0.62, -0.45), (0.62, 0.38), 5);
            line((0., 0.38), (0., 0.95));
            None
        }
        Glyph::Copy => {
            outline((-0.28, -0.28), (0.72, 0.8), 3);
            line((-0.72, 0.36), (-0.72, -0.72));
            line((-0.72, -0.72), (0.28, -0.72));
            None
        }
    };
    if let Some(icon) = shared {
        paint_icon(p, Rect::from_center_size(c, Vec2::splat(size)), icon, color);
    }
}

/// A round, borderless icon button.
pub fn glyph_button(ui: &mut Ui, kind: Glyph, size: f32, active: bool, tip: &str) -> Response {
    let pal = pal(ui);
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
    if active || resp.hovered() {
        ui.painter().circle_filled(
            rect.center(),
            size * 0.5,
            if active { pal.selected } else { pal.hover },
        );
    }
    let fg = if active || resp.hovered() {
        pal.text
    } else {
        pal.sec
    };
    glyph(ui.painter(), rect.center(), (size * 0.52).round(), kind, fg);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, tip));
    resp.on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(tip)
}

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Primary,
    Secondary,
    Ghost,
}

pub fn button(ui: &mut Ui, label: &str, kind: Kind) -> Response {
    let pal = pal(ui);
    let (fill, fg) = match kind {
        Kind::Primary => (pal.ink, pal.on_ink),
        Kind::Secondary => (pal.selected, pal.text),
        Kind::Ghost => (Color::TRANSPARENT, pal.sec),
    };
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), semibold(13.), Color::PLACEHOLDER);
    let (rect, resp) = ui.allocate_exact_size(vec2(galley.size().x + 26., 31.), Sense::click());
    let fill = match kind {
        _ if !resp.hovered() || !ui.is_enabled() => fill,
        Kind::Primary => fill.lerp_to_gamma(pal.bg, 0.18),
        Kind::Secondary => fill.lerp_to_gamma(pal.dim, 0.18),
        Kind::Ghost => pal.hover,
    };
    ui.painter().rect_filled(rect, 9, fill);
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, fg);
    resp.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), label)
    });
    resp.on_hover_cursor(CursorIcon::PointingHand)
}

/// An on/off switch.
pub fn toggle(ui: &mut Ui, on: &mut bool, label: &str) -> Response {
    let pal = pal(ui);
    let (rect, mut resp) = ui.allocate_exact_size(vec2(36., 21.), Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let t = ui.ctx().animate_bool_responsive(resp.id, *on);
    ui.painter()
        .rect_filled(rect, 11, pal.selected.lerp_to_gamma(pal.good, t));
    ui.painter().circle_filled(
        pos2(
            egui::lerp(rect.left() + 10.5..=rect.right() - 10.5, t),
            rect.center().y,
        ),
        8.,
        Color::WHITE,
    );
    resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::Checkbox, true, *on, label));
    resp.on_hover_cursor(CursorIcon::PointingHand)
}

/// A small outlined state tag.
pub fn tag(ui: &mut Ui, text: &str, color: Color) {
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), semibold(11.), color);
    let (rect, _) = ui.allocate_exact_size(galley.size() + vec2(16., 6.), Sense::hover());
    ui.painter().rect_stroke(
        rect,
        10,
        Stroke::new(1.0_f32, color.gamma_multiply(0.45)),
        StrokeKind::Inside,
    );
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, color);
}

/// One line of text, cut with an ellipsis at `width`, vertically centred on `at`.
pub fn elided(p: &Painter, at: Pos2, text: &str, font: FontId, color: Color, width: f32) -> f32 {
    let first = text.split('\n').next().unwrap_or("").to_owned();
    let mut job = egui::text::LayoutJob::simple_singleline(first, font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(width.max(0.));
    let galley = p.layout_job(job);
    let size = galley.size();
    p.galley(pos2(at.x, at.y - size.y * 0.5), galley, color);
    size.x
}

/// A full-width clickable row with hover and selection fills.
pub fn row(ui: &mut Ui, height: f32, selected: bool, name: &str) -> (Rect, Response) {
    let pal = pal(ui);
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click());
    if selected || resp.hovered() {
        ui.painter()
            .rect_filled(rect, 11, if selected { pal.selected } else { pal.hover });
    }
    resp.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, selected, name)
    });
    (rect, resp.on_hover_cursor(CursorIcon::PointingHand))
}

pub fn caption(ui: &mut Ui, text: &str) {
    let color = pal(ui).dim;
    ui.label(egui::RichText::new(text).font(semibold(12.)).color(color));
}
