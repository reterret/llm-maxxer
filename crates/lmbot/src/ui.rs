use super::*;
use egui::{
    vec2, Align, Align2, Color32 as Color, CursorIcon, FontId, Frame, Id, Key, Layout, Margin,
    Modifiers, Painter, Pos2, Rect, RichText as Text, ScrollArea, Sense, Stroke, StrokeKind,
    TextEdit, Ui, Vec2,
};
use lmx_gui::{
    markdown::{draw_block, Block, MsgView},
    theme::*,
};

const AQUA: Color = Color::from_rgb(109, 235, 200);
const PANEL: Color = Color::from_rgb(21, 24, 30);
const BG: Color = Color::from_rgb(15, 17, 22);
const EDGE: Color = Color::from_rgb(43, 48, 58);
const SOFT: Color = Color::from_rgb(150, 160, 178);
const INK: Color = Color::from_rgb(12, 29, 32);
fn tint(i: usize) -> Color {
    [AQUA, VIOLET, RUST, CYAN, Color::from_rgb(255, 145, 175)][i % 5]
}

const SPRITE: [&str; 15] = [
    "       **       ",
    "       **       ",
    "       ++       ",
    "   **********   ",
    "  *##########*  ",
    " **#........#** ",
    " +##.**..**.##+ ",
    " +##.**..**.##+ ",
    "  *#........#*  ",
    "   +########+   ",
    "      ++++      ",
    "  **##****##**  ",
    "  ++##****##++  ",
    "    +######+    ",
    "     ++  ++     ",
];
fn pixel(c: char, color: Color) -> Color {
    match c {
        '#' => color,
        '*' => color.lerp_to_gamma(Color::WHITE, 0.43),
        '+' => color.lerp_to_gamma(INK, 0.38),
        '.' => INK,
        _ => Color::TRANSPARENT,
    }
}
pub fn window_icon() -> egui::IconData {
    let mut rgba = vec![];
    for y in 0..64 {
        for x in 0..64 {
            let c = SPRITE
                .get(y / 4)
                .map_or(' ', |r| r.as_bytes()[x / 4] as char);
            rgba.extend_from_slice(&pixel(c, AQUA).to_array());
        }
    }
    egui::IconData {
        rgba,
        width: 64,
        height: 64,
    }
}
fn robot(p: &Painter, center: Pos2, unit: f32, i: usize) {
    let origin = center - vec2(8., 7.5) * unit;
    for (y, row) in SPRITE.iter().enumerate() {
        for (x, c) in row.chars().enumerate() {
            if c != ' ' {
                let pos = origin + vec2(x as f32, y as f32) * unit;
                p.rect_filled(
                    Rect::from_min_size(pos, Vec2::splat(unit + 0.2)),
                    0,
                    pixel(c, tint(i)),
                );
            }
        }
    }
}
fn icon(p: &Painter, c: Pos2, kind: Icon, col: Color) {
    paint_icon(p, Rect::from_center_size(c, Vec2::splat(18.)), kind, col);
}
fn left(p: &Painter, at: Pos2, text: &str, font: FontId, col: Color) {
    p.text(at, Align2::LEFT_CENTER, text, font, col);
}
fn row(ui: &mut Ui, h: f32, active: bool) -> (Rect, egui::Response) {
    let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::click());
    if active || resp.hovered() {
        ui.painter()
            .rect_filled(r, 9, if active { SURFACE_HI } else { PANEL });
    }
    (r, resp.on_hover_cursor(CursorIcon::PointingHand))
}
fn card() -> Frame {
    Frame::new()
        .fill(PANEL)
        .stroke(Stroke::new(1.0_f32, EDGE))
        .inner_margin(16)
        .corner_radius(12)
}
fn bar(ui: &mut Ui, h: f32, f: impl FnOnce(&mut Ui)) {
    ui.allocate_ui_with_layout(
        vec2(ui.available_width(), h),
        Layout::left_to_right(Align::Center),
        f,
    );
}
fn end(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    ui.with_layout(Layout::right_to_left(Align::Center), f);
}
fn label(ui: &mut Ui, s: &str) {
    ui.label(Text::new(s).font(semibold(13.)).color(TEXT_SEC));
}
fn column(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    let margin = ((ui.available_width() - 770.) * 0.5).max(24.).floor() as i8;
    Frame::new()
        .inner_margin(Margin::symmetric(margin, 0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            f(ui);
        });
}
fn compact(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.into()
    } else {
        format!("{}…", s.chars().take(n - 1).collect::<String>())
    }
}
impl App {
    pub(super) fn render(&mut self, ctx: &Context) {
        if self.dialog.is_none() && ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::N)) {
            self.select(self.selected, None);
        }
        egui::SidePanel::left("bots")
            .exact_width(248.)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(BG)
                    .inner_margin(Margin::symmetric(15, 14)),
            )
            .show(ctx, |ui| self.sidebar(ui));
        egui::CentralPanel::default()
            .frame(Frame::new().fill(CANVAS_BG))
            .show(ctx, |ui| {
                self.header(ui);
                if !self.error.is_empty() {
                    bar(ui, 32., |ui| {
                        ui.add_space(16.);
                        ui.colored_label(RUST, &self.error);
                        if ghost_button(ui, "Dismiss").clicked() {
                            self.error.clear();
                        }
                    });
                }
                match self.page {
                    Page::Chat => self.chat(ui),
                    Page::Files => self.files_page(ui),
                    Page::Routines => self.routines(ui),
                    Page::Connections => self.connections_page(ui),
                }
            });
        self.modal(ctx);
    }
    fn sidebar(&mut self, ui: &mut Ui) {
        let p = ui.painter().clone();
        p.vline(
            ui.max_rect().right() + 14.,
            ui.clip_rect().y_range(),
            Stroke::new(1.0_f32, EDGE),
        );
        bar(ui, 42., |ui| {
            ui.add_space(6.);
            let r = ui.allocate_space(vec2(34., 35.)).1;
            robot(&p, r.center(), 2.4, 0);
            ui.label(Text::new("LMBot").color(TEXT).font(semibold(23.)));
        });
        ui.add_space(17.);
        let (r, resp) = row(ui, 41., false);
        p.rect_filled(r, 9, if resp.hovered() { AQUA } else { ACCENT });
        icon(&p, r.left_center() + vec2(21., 0.), Icon::Plus, INK);
        left(
            &p,
            r.left_center() + vec2(41., 0.),
            "New task",
            semibold(14.),
            INK,
        );
        p.text(
            r.right_center() - vec2(14., 0.),
            Align2::RIGHT_CENTER,
            "Ctrl N",
            body_font(12.),
            ACCENT_SOFT,
        );
        if resp.clicked() {
            self.select(self.selected, None);
        }
        ui.add_space(9.);
        for (page, kind, title) in [
            (Page::Routines, Icon::Bolt, "Routines"),
            (Page::Files, Icon::Folder, "Files"),
            (Page::Connections, Icon::Server, "Connections"),
        ] {
            let (r, resp) = row(ui, 35., self.page == page);
            icon(&p, r.left_center() + vec2(20., 0.), kind, SOFT);
            left(
                &p,
                r.left_center() + vec2(40., 0.),
                title,
                semibold(14.),
                TEXT_SEC,
            );
            if resp.clicked() {
                self.page = page;
                if page == Page::Files {
                    self.refresh_files();
                }
            }
        }
        ui.add_space(11.);
        ui.separator();
        ui.add_space(7.);
        bar(ui, 28., |ui| {
            ui.add_space(7.);
            ui.label(Text::new("MY BOTS").color(SOFT).font(semibold(11.)));
            end(ui, |ui| {
                if icon_button(ui, Icon::Plus, 25., false)
                    .on_hover_text("Create a bot")
                    .clicked()
                {
                    self.dialog = Some(Dialog::Bot(
                        None,
                        Bot {
                            name: String::new(),
                            role: String::new(),
                            instructions: String::new(),
                        },
                    ));
                }
            });
        });
        let height = (ui.available_height() - 82.).max(70.);
        ScrollArea::vertical()
            .id_salt("team")
            .max_height(height)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let p = ui.painter().clone();
                for i in 0..self.state.bots.len() {
                    let selected = self.selected == i && self.page == Page::Chat;
                    let (r, click) = row(ui, 54., selected);
                    if selected {
                        p.rect_filled(r, 10, tint(i).gamma_multiply(0.085));
                        p.rect_filled(
                            Rect::from_center_size(r.left_center() + vec2(2., 0.), vec2(3., 23.)),
                            2,
                            tint(i),
                        );
                    }
                    robot(&p, r.left_center() + vec2(27., 0.), 2., i);
                    let bot = &self.state.bots[i];
                    left(
                        &p,
                        r.left_center() + vec2(54., -9.),
                        &compact(&bot.name, 16),
                        semibold(14.8),
                        if selected { tint(i) } else { TEXT },
                    );
                    left(
                        &p,
                        r.left_center() + vec2(54., 10.),
                        &compact(&bot.role, 22),
                        body_font(12.),
                        SOFT,
                    );
                    if click.clicked() {
                        self.select(i, None);
                    }
                }
                ui.add_space(15.);
                ui.separator();
                ui.add_space(10.);
                ui.horizontal(|ui| {
                    ui.add_space(7.);
                    ui.label(Text::new("RECENT TASKS").color(SOFT).font(semibold(11.)));
                });
                ui.add_space(5.);
                if self.state.tasks.is_empty() {
                    ui.horizontal(|ui| {
                        ui.add_space(7.);
                        ui.label(
                            Text::new("No tasks yet")
                                .color(TEXT_DIM)
                                .font(body_font(13.)),
                        );
                    });
                }
                for i in 0..self.state.tasks.len() {
                    let t = &self.state.tasks[i];
                    let (r, resp) = row(
                        ui,
                        35.,
                        self.current == Some(t.id) && self.page == Page::Chat,
                    );
                    let waiting = self
                        .running
                        .as_ref()
                        .is_some_and(|r| r.id == t.id && r.approval.is_some());
                    let col = if t.pending.is_some() || waiting {
                        RUST
                    } else if self.busy(t.id) {
                        AQUA
                    } else {
                        TEXT_DIM
                    };
                    icon(
                        &p,
                        r.left_center() + vec2(16., 0.),
                        if t.pending.is_some() || waiting {
                            Icon::Save
                        } else if self.busy(t.id) {
                            Icon::Bolt
                        } else {
                            Icon::Chat
                        },
                        col,
                    );
                    let clip = p.with_clip_rect(r.intersect(ui.clip_rect()).shrink2(vec2(6., 0.)));
                    left(
                        &clip,
                        r.left_center() + vec2(34., 0.),
                        &t.title,
                        body_font(13.5),
                        TEXT_SEC,
                    );
                    if resp.on_hover_text(&t.title).clicked() {
                        self.select(t.bot, Some(t.id));
                    }
                }
            });
        ui.add_space(6.);
        ui.separator();
        let (r, resp) = row(ui, 55., false);
        let ok = self.status.is_ok();
        p.circle_filled(
            r.left_center() + vec2(14., -9.),
            4.,
            if ok { AQUA } else { RUST },
        );
        left(
            &p,
            r.left_center() + vec2(27., -10.),
            "LLM Maxxer",
            semibold(14.),
            TEXT,
        );
        let status = self.status.as_deref().unwrap_or(if self.probe.is_some() {
            "Connecting…"
        } else {
            "Offline · Check server"
        });
        left(
            &p,
            r.left_center() + vec2(27., 10.),
            &compact(status, 22),
            body_font(11.8),
            SOFT,
        );
        icon(&p, r.right_center() - vec2(17., 0.), Icon::Diag, SOFT);
        if resp.on_hover_text("Connection settings").clicked() {
            self.dialog = Some(Dialog::Port(self.state.port));
        }
    }
    fn header(&mut self, ui: &mut Ui) {
        Frame::new()
            .inner_margin(Margin::symmetric(25, 10))
            .show(ui, |ui| {
                bar(ui, 46., |ui| {
                    let name = &self.state.bots[self.selected].name;
                    let title = match self.page {
                        Page::Chat => name,
                        Page::Files => "Files",
                        Page::Routines => "Routines",
                        Page::Connections => "Connections",
                    };
                    let heading = Text::new(title).font(semibold(18.)).color(TEXT);
                    if let Some(id) = self.current.filter(|&id| {
                        self.page == Page::Chat
                            && !self.busy(id)
                            && self.state.task(id).pending.is_none()
                    }) {
                        let mut next = self.selected;
                        egui::ComboBox::from_id_salt("handoff")
                            .selected_text(heading)
                            .show_ui(ui, |ui| {
                                label(ui, "Hand off this conversation");
                                for (i, bot) in self.state.bots.iter().enumerate() {
                                    ui.selectable_value(&mut next, i, &bot.name);
                                }
                            });
                        if next != self.selected {
                            self.state.edit(id).bot = next;
                            self.selected = next;
                            self.save();
                        }
                    } else {
                        ui.label(heading);
                    }
                    if self.page == Page::Chat {
                        ui.label(Text::new("/").color(TEXT_DIM).size(18.));
                        ui.label(
                            Text::new(self.current.map_or("New task".into(), |id| {
                                compact(
                                    &self.state.task(id).title,
                                    if ui.available_width() < 500. { 14 } else { 26 },
                                )
                            }))
                            .font(body_font(14.))
                            .color(SOFT),
                        );
                    }
                    end(ui, |ui| match self.page {
                        Page::Connections => {
                            label(ui, "Approval required for every action");
                        }
                        Page::Chat => {
                            if let Some(id) = self.current {
                                if !self.busy(id)
                                    && icon_button(ui, Icon::Trash, 30., false)
                                        .on_hover_text("Delete task")
                                        .clicked()
                                {
                                    self.dialog = Some(Dialog::Delete(id));
                                }
                            }
                            if toolbar_button(ui, Icon::Edit, "Edit bot", None).clicked() {
                                self.dialog = Some(Dialog::Bot(
                                    Some(self.selected),
                                    self.state.bots[self.selected].clone(),
                                ));
                            }
                        }
                        Page::Routines => {
                            if primary_button(ui, "New routine", 120.).clicked() {
                                self.dialog = Some(Dialog::Routine(
                                    None,
                                    Routine {
                                        bot: self.selected,
                                        prompt: String::new(),
                                        minutes: 1440,
                                        next: 0,
                                        enabled: true,
                                    },
                                ));
                            }
                        }
                        Page::Files => {
                            if primary_button(ui, "Import file", 105.).clicked() {
                                self.import(false);
                            }
                        }
                    });
                });
            });
        ui.painter().hline(
            ui.max_rect().x_range(),
            ui.cursor().top(),
            Stroke::new(1.0_f32, EDGE),
        );
    }

    fn chat(&mut self, ui: &mut Ui) {
        let pending = self
            .current
            .is_some_and(|id| self.state.task(id).pending.is_some());
        let h = (ui.available_height() - if pending { 0. } else { 162. }).max(130.);
        ui.allocate_ui_with_layout(
            vec2(ui.available_width(), h),
            Layout::top_down(Align::LEFT),
            |ui| {
                ScrollArea::vertical()
                    .id_salt(("feed", self.current))
                    .stick_to_bottom(self.current.is_some())
                    .auto_shrink([false, false])
                    .max_height(h)
                    .show(ui, |ui| {
                        column(ui, |ui| {
                            if let Some(id) = self.current {
                                self.feed(ui, id);
                            } else {
                                self.welcome(ui, h);
                            }
                        });
                    });
            },
        );
        if !pending {
            column(ui, |ui| self.composer(ui));
        }
    }
    fn welcome(&mut self, ui: &mut Ui, h: f32) {
        let i = self.selected;
        let color = tint(i);
        let p = ui.painter().clone();
        ui.add_space(((h - 346.) * 0.45).max(3.));
        let r = ui.allocate_space(vec2(ui.available_width(), 120.)).1;
        let c = r.center();
        for y in -4..=4 {
            for x in -13..=13 {
                let distance = (x as f32 / 14.).powi(2) + (y as f32 / 5.).powi(2);
                if distance < 1. {
                    p.circle_filled(
                        c + vec2(x as f32, y as f32) * 14.,
                        1.1,
                        color.gamma_multiply((1. - distance) * 0.33),
                    );
                }
            }
        }
        for (dx, dy, sz) in [
            (-74., -22., 6.),
            (69., -35., 4.),
            (87., 16., 6.),
            (-92., 23., 3.),
        ] {
            let at = c + vec2(dx, dy);
            for dir in [Vec2::X, Vec2::Y] {
                p.line_segment([at - dir * sz, at + dir * sz], Stroke::new(2.0_f32, color));
            }
        }
        p.rect_filled(
            Rect::from_center_size(c + vec2(0., 49.), vec2(56., 4.)),
            3,
            color.gamma_multiply(0.15),
        );
        robot(&p, c - vec2(0., 5.), 6., i);
        ui.vertical_centered(|ui| {
            ui.label(
                Text::new("What should we work on?")
                    .font(semibold(31.))
                    .color(TEXT),
            );
            ui.add_space(5.);
            ui.label(
                Text::new(format!(
                    "Give {} a task or pick a starting point.",
                    self.state.bots[i].name
                ))
                .font(body_font(15.))
                .color(SOFT),
            );
        });
        ui.add_space(28.);
        let items=[
            (Icon::Chat,"Plan a project","Map out the next steps","Help me plan a project. Ask me about the goal, deadline and constraints, then suggest milestones."),
            (Icon::Search,"Review files","Find key takeaways","List the files in my workspace. Read the relevant files and summarize the key takeaways, citing each filename."),
            (Icon::Edit,"Draft a brief","Turn notes into a draft","Ask me for my notes and audience. Then draft a concise brief and propose saving it as brief.md.")
        ];
        let gap = 12.;
        let w = (ui.available_width() - gap * 2.) / 3.;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (j, (kind, title, detail, prompt)) in items.iter().enumerate() {
                let (r, resp) = ui.allocate_exact_size(vec2(w, 108.), Sense::click());
                let accent = tint(j);
                p.rect_filled(r, 13, if resp.hovered() { SURFACE_HI } else { PANEL });
                p.rect_stroke(
                    r,
                    13,
                    Stroke::new(1.0_f32, if resp.hovered() { accent } else { EDGE }),
                    StrokeKind::Inside,
                );
                let a = r.min + vec2(17., 14.);
                p.rect_filled(
                    Rect::from_min_size(a, Vec2::splat(30.)),
                    8,
                    accent.gamma_multiply(0.12),
                );
                icon(&p, a + Vec2::splat(15.), *kind, accent);
                p.text(
                    r.right_top() + vec2(-22., 24.),
                    Align2::CENTER_CENTER,
                    "↗",
                    body_font(17.),
                    if resp.hovered() { accent } else { SOFT },
                );
                left(&p, a + vec2(0., 47.), title, semibold(15.), TEXT);
                left(
                    &p,
                    a + vec2(0., 69.),
                    detail,
                    body_font(if w < 215. { 11.5 } else { 13. }),
                    SOFT,
                );
                if resp.on_hover_cursor(CursorIcon::PointingHand).clicked() {
                    self.drafts.insert(None, prompt.to_string());
                    self.tools = true;
                    self.focus = true;
                }
            }
        });
    }
    fn composer(&mut self, ui: &mut Ui) {
        let active = self.current.filter(|&id| self.busy(id));
        let mut send = false;
        let id = Id::new("composer");
        let border = if ui.memory(|m| m.has_focus(id)) {
            ACCENT_BORDER
        } else {
            BORDER_HI
        };
        Frame::new()
            .fill(PANEL)
            .stroke(Stroke::new(1.0_f32, border))
            .corner_radius(16)
            .inner_margin(Margin::symmetric(15, 11))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let draft = self.drafts.entry(self.current).or_default();
                if self.dialog.is_none() && ui.memory(|m| m.has_focus(id)) {
                    send = ui.input_mut(|i| {
                        !i.modifiers.shift && i.consume_key(Modifiers::NONE, Key::Enter)
                    });
                }
                ScrollArea::vertical()
                    .max_height(55.)
                    .min_scrolled_height(54.)
                    .show(ui, |ui| {
                        let resp = ui.add(
                            TextEdit::multiline(draft)
                                .id(id)
                                .desired_rows(2)
                                .desired_width(f32::INFINITY)
                                .frame(false)
                                .font(body_font(16.))
                                .text_color(TEXT)
                                .hint_text(format!(
                                    "Message {}…",
                                    self.state.bots[self.selected].name
                                )),
                        );
                        if self.focus && self.dialog.is_none() {
                            resp.request_focus();
                            self.focus = false;
                        }
                    });
                bar(ui, 36., |ui| {
                    if toolbar_button(ui, Icon::Plus, "Add file", None)
                        .on_hover_text("Copy a text file into Files and reference it here")
                        .clicked()
                    {
                        self.import(true);
                    }
                    if toolbar_button(
                        ui,
                        Icon::Bolt,
                        if self.tools { "Tools on" } else { "Tools off" },
                        self.tools.then_some((AQUA, ACCENT_SOFT)),
                    )
                    .on_hover_text("Read files, ask teammates and propose files")
                    .clicked()
                    {
                        self.tools = !self.tools;
                    }
                    end(ui, |ui| {
                        if let Some(id) = active {
                            if icon_action_button(ui, Icon::Stop, "Stop", RED_SOFT, RED, 80.)
                                .clicked()
                            {
                                self.stop(id);
                            }
                        } else {
                            let (r, resp) =
                                ui.allocate_exact_size(Vec2::splat(35.), Sense::click());
                            ui.painter().rect_filled(
                                r,
                                10,
                                if resp.hovered() { AQUA } else { ACCENT },
                            );
                            let c = r.center();
                            for (a, b) in [
                                ((0., 8.), (0., -8.)),
                                ((-7., -1.), (0., -8.)),
                                ((7., -1.), (0., -8.)),
                            ] {
                                ui.painter().line_segment(
                                    [c + vec2(a.0, a.1), c + vec2(b.0, b.1)],
                                    Stroke::new(2.0_f32, INK),
                                );
                            }
                            if resp
                                .on_hover_cursor(CursorIcon::PointingHand)
                                .on_hover_text("Send")
                                .clicked()
                            {
                                send = true;
                            }
                        }
                    });
                });
            });
        ui.add_space(4.);
        ui.vertical_centered(|ui| {
            if let Err(e) = &self.status {
                if ui.link(Text::new(e).color(RUST)).clicked() {
                    self.dialog = Some(Dialog::Port(self.state.port));
                }
            } else {
                ui.label(
                    Text::new("Enter to send     ·     Shift + Enter for a new line")
                        .font(body_font(12.))
                        .color(TEXT_DIM),
                );
            }
        });
        if send {
            self.send();
        }
    }
    fn feed(&mut self, ui: &mut Ui, id: u64) {
        ui.add_space(18.);
        let mut retry = false;
        let mut review = None;
        let mut save_as = None;
        let task = self.state.task(id);
        for (i, e) in task.history.iter().enumerate() {
            ui.push_id((id, i), |ui| match e {
                Entry::User(s) => {
                    card().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        label(ui, "You");
                        ui.label(Text::new(s).font(body_font(15.)).color(TEXT));
                    });
                    ui.add_space(10.);
                }
                Entry::Reply(name, s) => {
                    bar(ui, 28., |ui| {
                        let idx = self
                            .state
                            .bots
                            .iter()
                            .position(|b| &b.name == name)
                            .unwrap_or(task.bot);
                        let r = ui.allocate_space(vec2(24., 24.)).1;
                        robot(ui.painter(), r.center(), 1.5, idx);
                        ui.label(Text::new(name).font(semibold(15.)).color(tint(idx)));
                        end(ui, |ui| {
                            if icon_button(ui, Icon::Copy, 26., false)
                                .on_hover_text("Copy reply")
                                .clicked()
                            {
                                ui.ctx().copy_text(s.clone());
                            }
                            if task.pending.is_none()
                                && !self.busy(id)
                                && icon_button(ui, Icon::Save, 26., false)
                                    .on_hover_text("Save reply as a Markdown file")
                                    .clicked()
                            {
                                save_as = Some(store::Proposal {
                                    name: format!("reply-{id}-{i}.md"),
                                    content: s.clone(),
                                });
                            }
                        });
                    });
                    let mut msg = MsgView::default();
                    msg.update(s, true);
                    for (j, b) in msg.blocks.iter().enumerate() {
                        if let Block::Code { code, job } = b {
                            card().show(ui, |ui| {
                                bar(ui, 26., |ui| {
                                    label(ui, &code.lang);
                                    if ghost_button(ui, "Copy").clicked() {
                                        ui.ctx().copy_text(code.code.clone());
                                    }
                                });
                                ui.add(egui::Label::new(job.clone()).wrap().selectable(true));
                            });
                        } else {
                            draw_block(ui, b, ui.id().with(j));
                        }
                    }
                    ui.add_space(14.);
                }
                Entry::Activity(s) => {
                    ui.label(
                        Text::new(format!("•  {s}"))
                            .font(body_font(13.))
                            .color(SOFT),
                    );
                    ui.add_space(4.);
                }
                Entry::Error(e) => {
                    ui.colored_label(RUST, e);
                    if i + 1 == task.history.len()
                        && !self.busy(id)
                        && secondary_button(ui, "Retry", 78.).clicked()
                    {
                        retry = true;
                    }
                }
            });
        }
        if let Some(job) = self.running.as_mut().filter(|j| j.id == id) {
            if let Some(approval) = &job.approval {
                let mut decision = None;
                card().show(ui,|ui|{
                    ui.set_width(ui.available_width());
                    ui.label(Text::new("Allow this external action?").font(semibold(17.)).color(RUST));
                    ui.add_space(6.);
                    ui.label(Text::new(&approval.summary).color(TEXT).font(body_font(15.)));
                    ui.add_space(6.);
                    ui.label("Review the destination and any data being sent. Results go to LLM Maxxer. This request expires in 10 minutes.");
                    bar(ui,42.,|ui|{
                        if primary_button(ui,"Allow once",112.).clicked(){decision=Some(true);}
                        if secondary_button(ui,"Decline",90.).clicked(){decision=Some(false);}
                    });
                });
                if let Some(ok) = decision {
                    let _ = approval.reply.send(ok);
                    job.approval = None;
                }
            } else {
                bar(ui, 30., |ui| {
                    ui.spinner();
                    label(ui, "Working…");
                });
                ui.label(Text::new(&job.stream).color(TEXT).font(body_font(15.)));
            }
        } else if self.queue.contains(&id) {
            label(ui, "Queued for LLM Maxxer");
        }
        if let Some(file) = &mut self.state.edit(id).pending {
            card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(Text::new("Create a file?").font(semibold(17.)).color(RUST));
                ui.add(TextEdit::singleline(&mut file.name).desired_width(f32::INFINITY));
                ui.label("Review the full contents before saving to Files.");
                ui.add_space(9.);
                ui.label(Text::new(&file.content).monospace().color(TEXT));
                ui.add_space(12.);
                bar(ui, 34., |ui| {
                    if primary_button(ui, "Approve & save", 135.).clicked() {
                        review = Some(true);
                    }
                    if secondary_button(ui, "Decline", 90.).clicked() {
                        review = Some(false);
                    }
                });
            });
        }
        if retry {
            self.queue.push_back(id);
        }
        if let Some(proposal) = save_as {
            self.state.edit(id).pending = Some(proposal);
            self.save();
        }
        if let Some(ok) = review {
            self.review(id, ok);
        }
        ui.add_space(20.);
    }

    fn refresh_files(&mut self) {
        match store::list(&self.store.files) {
            Ok(files) => self.files = files,
            Err(e) => self.error = e,
        }
    }
    fn import(&mut self, attach: bool) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter(
                "Text",
                &[
                    "txt", "md", "toml", "rs", "json", "log", "csv", "tsv", "yaml", "yml",
                ],
            )
            .pick_file()
        else {
            return;
        };
        let (Some(root), Some(name)) = (path.parent(), path.file_name().and_then(|s| s.to_str()))
        else {
            return;
        };
        match store::read(root, name).and_then(|content| {
            store::create_file(
                &self.store.files,
                &store::Proposal {
                    name: name.into(),
                    content,
                },
            )
        }) {
            Ok(()) => {
                self.refresh_files();
                if attach {
                    self.reference(name);
                }
            }
            Err(e) => self.error = e,
        }
    }
    fn reference(&mut self, name: &str) {
        self.page = Page::Chat;
        self.drafts
            .entry(self.current)
            .or_default()
            .push_str(&format!(" Read \"{name}\" in Files. "));
        self.tools = true;
        self.focus = true;
    }
    fn files_page(&mut self, ui: &mut Ui) {
        ScrollArea::vertical().show(ui, |ui| {
            column(ui, |ui| {
                ui.add_space(25.);
                ui.label(
                    Text::new("Shared workspace")
                        .font(semibold(23.))
                        .color(TEXT),
                );
                ui.label("Bots share these files. Import UTF-8 text up to 256 KiB.");
                ui.add_space(12.);
                bar(ui, 34., |ui| {
                    if toolbar_button(ui, Icon::Folder, "Open folder", None).clicked() {
                        let cmd = if cfg!(windows) {
                            "explorer.exe"
                        } else if cfg!(target_os = "macos") {
                            "open"
                        } else {
                            "xdg-open"
                        };
                        if let Err(e) = std::process::Command::new(cmd)
                            .arg(&self.store.files)
                            .spawn()
                        {
                            self.error = e.to_string();
                        }
                    }
                    if ghost_button(ui, "Refresh").clicked() {
                        self.refresh_files();
                    }
                });
                ui.add_space(12.);
                if self.files.is_empty() {
                    label(ui, "Import a file to get started.");
                }
                for i in 0..self.files.len() {
                    let name = self.files[i].clone();
                    card().show(ui, |ui| {
                        bar(ui, 32., |ui| {
                            ui.label(Text::new(compact(&name, 38)).color(TEXT))
                                .on_hover_text(&name);
                            end(ui, |ui| {
                                if secondary_button(ui, "Use in chat", 104.).clicked() {
                                    self.reference(&name);
                                }
                                if ghost_button(ui, "Preview").clicked() {
                                    match store::read(&self.store.files, &name) {
                                        Ok(s) => self.dialog = Some(Dialog::Preview(name, s)),
                                        Err(e) => self.error = e,
                                    }
                                }
                            });
                        })
                    });
                }
            })
        });
    }
    fn connections_page(&mut self, ui: &mut Ui) {
        ScrollArea::vertical().id_salt("connections").show(ui,|ui|column(ui,|ui|{
            ui.add_space(22.);
            ui.label(Text::new("External tools").font(semibold(23.)).color(TEXT));
            ui.label("Enable tools for future turns. Each request pauses in the task for your review. Account credentials stay in the provider’s own client.");
            ui.add_space(14.);
            let mut changed=false;
            let mut example=None;
            let c=&mut self.state.connections;
            for (title,enabled,detail,draft) in [
                ("Browser",&mut c.browser,"Open pages, read text, fill fields and follow links in a temporary Chromium profile. Requires Chrome, Chromium or Edge.","/browse https://example.org Summarize this page."),
                ("GitHub",&mut c.github,"Read issues, pull requests and commits. Sign in with gh auth login.","/github reterret/llm-maxxer commits Summarize the changes."),
                ("GitLab",&mut c.gitlab,"Read issues, merge requests and commits on GitLab.com. Sign in with glab auth login.","/gitlab gitlab-org/gitlab issues Group by topic."),
                ("Cloud computers",&mut c.cloud,"Create, list and stop GitHub Codespaces. Run Git status, list files, or run Cargo checks and tests. Requires gh with Codespaces access. Compute and storage can cost money.","/spaces Show each repository and running state."),
            ]{
                card().show(ui,|ui|{
                    ui.set_width(ui.available_width());
                    bar(ui,32.,|ui|{
                        ui.label(Text::new(title).font(semibold(16.)).color(TEXT));
                        end(ui,|ui|{
                            let caption=if *enabled{"Enabled"}else{"Disabled"};
                            let old=*enabled;
                            ui.checkbox(enabled,caption);
                            changed|=old!=*enabled;
                            if *enabled && ghost_button(ui,"Try in chat").clicked(){example=Some(draft);}
                        });
                    });
                    ui.label(detail);
                });
                ui.add_space(8.);
            }
            if changed{self.save();}
            if let Some(draft)=example{
                self.select(self.selected,None);
                self.drafts.insert(None,draft.to_string());
            }
        }));
    }
    fn routines(&mut self, ui: &mut Ui) {
        ScrollArea::vertical().show(ui, |ui| {
            column(ui, |ui| {
                ui.add_space(25.);
                ui.label(Text::new("Recurring tasks").font(semibold(23.)).color(TEXT));
                ui.label("Keep both apps open. Each run creates a task with tools on.");
                ui.add_space(22.);
                if self.state.routines.is_empty() {
                    card().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        label(ui, "No routines yet");
                        ui.label("Try a daily summary of your notes.");
                    });
                }
                for i in 0..self.state.routines.len() {
                    let mut r = self.state.routines[i].clone();
                    card().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(Text::new(&r.prompt).font(semibold(16.)).color(TEXT));
                        let when = if !r.enabled {
                            "Paused".into()
                        } else if r.next <= now() {
                            "Due".into()
                        } else {
                            format!("Next in {} min", r.next.saturating_sub(now()).div_ceil(60))
                        };
                        ui.label(format!(
                            "{}   ·   Every {} min   ·   {when}",
                            self.state.bots[r.bot].name, r.minutes
                        ));
                        bar(ui, 38., |ui| {
                            if secondary_button(ui, "Run now", 93.).clicked() {
                                let id = self.state.create(r.bot, &r.prompt, true);
                                self.queue.push_back(id);
                                self.select(r.bot, Some(id));
                                self.save();
                            }
                            if ghost_button(ui, if r.enabled { "Pause" } else { "Resume" })
                                .clicked()
                            {
                                r.enabled = !r.enabled;
                                r.advance(now());
                                self.state.routines[i] = r.clone();
                                self.save();
                            }
                            if ghost_button(ui, "Edit").clicked() {
                                self.dialog = Some(Dialog::Routine(Some(i), r));
                            }
                        });
                    });
                    ui.add_space(8.);
                }
            })
        });
    }
    fn modal(&mut self, ctx: &Context) {
        let Some(mut dialog) = self.dialog.take() else {
            return;
        };
        let mut close = false;
        let response = egui::Modal::new(Id::new("details"))
            .frame(card().inner_margin(23))
            .show(ctx, |ui| {
                ui.set_width(430.);
                ui.spacing_mut().item_spacing.y = 9.;
                let title = match &dialog {
                    Dialog::Bot(None, _) => "Create bot",
                    Dialog::Bot(..) => "Edit bot",
                    Dialog::Routine(None, _) => "New routine",
                    Dialog::Routine(..) => "Edit routine",
                    Dialog::Port(_) => "LLM Maxxer connection",
                    Dialog::Delete(_) => "Delete this task?",
                    Dialog::Preview(name, _) => name.as_str(),
                };
                ui.label(Text::new(title).font(semibold(21.)).color(TEXT));
                ui.add_space(3.);
                let mut valid = true;
                match &mut dialog {
                    Dialog::Bot(idx, b) => {
                        label(ui, "Name");
                        ui.add(
                            TextEdit::singleline(&mut b.name)
                                .char_limit(18)
                                .desired_width(f32::INFINITY),
                        );
                        label(ui, "Role");
                        ui.add(
                            TextEdit::singleline(&mut b.role)
                                .char_limit(28)
                                .desired_width(f32::INFINITY),
                        );
                        label(ui, "Instructions and persistent notes");
                        ScrollArea::vertical().max_height(150.).show(ui, |ui| {
                            ui.add(
                                TextEdit::multiline(&mut b.instructions)
                                    .char_limit(1800)
                                    .desired_rows(5)
                                    .desired_width(f32::INFINITY),
                            );
                        });
                        valid = !b.name.trim().is_empty()
                            && !b.role.trim().is_empty()
                            && !self.state.bots.iter().enumerate().any(|(i, other)| {
                                Some(i) != *idx && other.name.eq_ignore_ascii_case(b.name.trim())
                            });
                        if !valid {
                            ui.label("Enter a unique name and a role.");
                        }
                    }
                    Dialog::Routine(idx, r) => {
                        label(ui, "Bot");
                        egui::ComboBox::from_id_salt("r_bot")
                            .selected_text(&self.state.bots[r.bot].name)
                            .show_ui(ui, |ui| {
                                for (i, b) in self.state.bots.iter().enumerate() {
                                    ui.selectable_value(&mut r.bot, i, &b.name);
                                }
                            });
                        label(ui, "Task");
                        ScrollArea::vertical().max_height(135.).show(ui, |ui| {
                            ui.add(
                                TextEdit::multiline(&mut r.prompt)
                                    .char_limit(1800)
                                    .desired_rows(4)
                                    .desired_width(f32::INFINITY),
                            );
                        });
                        ui.horizontal(|ui| {
                            label(ui, "Repeat every");
                            ui.add(
                                egui::DragValue::new(&mut r.minutes)
                                    .range(1..=525600)
                                    .suffix(" min"),
                            );
                            if ui.button("Hourly").clicked() {
                                r.minutes = 60;
                            }
                            if ui.button("Daily").clicked() {
                                r.minutes = 1440;
                            }
                            if ui.button("Weekly").clicked() {
                                r.minutes = 10080;
                            }
                        });
                        ui.label(
                            "Saving restarts the interval. Use Run now for an immediate result.",
                        );
                        valid = !r.prompt.trim().is_empty();
                        if let Some(i) = idx {
                            if ghost_button(ui, "Remove routine").clicked() {
                                self.state.routines.remove(*i);
                                self.save();
                                close = true;
                            }
                        }
                    }
                    Dialog::Port(port) => {
                        ui.label("Start the API server in LLM Maxxer.");
                        ui.horizontal(|ui| {
                            label(ui, "127.0.0.1");
                            ui.add(egui::DragValue::new(port).range(1..=65535));
                        });
                        match &self.status {
                            Ok(model) => {
                                ui.colored_label(AQUA, model);
                            }
                            Err(e) => {
                                ui.colored_label(RUST, e);
                            }
                        }
                        valid = self.running.is_none() && self.queue.is_empty()
                            || *port == self.state.port;
                        if !valid {
                            ui.label("Stop active and queued tasks before changing ports.");
                        }
                    }
                    Dialog::Delete(id) => {
                        ui.label(&self.state.task(*id).title);
                        ui.label("The conversation will be removed. Files are kept.");
                    }
                    Dialog::Preview(_, s) => {
                        ScrollArea::vertical().max_height(340.).show(ui, |ui| {
                            ui.label(Text::new(s.as_str()).monospace().color(TEXT));
                        });
                    }
                }
                ui.add_space(5.);
                bar(ui, 34., |ui| {
                    end(ui, |ui| {
                        let confirm = match &dialog {
                            Dialog::Delete(_) => "Delete",
                            Dialog::Preview(..) => "Use in chat",
                            Dialog::Port(_) => "Reconnect",
                            _ => "Save",
                        };
                        if ui
                            .add_enabled_ui(valid, |ui| primary_button(ui, confirm, 112.))
                            .inner
                            .clicked()
                        {
                            match &mut dialog {
                                Dialog::Bot(idx, b) => {
                                    b.name = b.name.trim().into();
                                    if let Some(i) = idx {
                                        self.state.bots[*i] = b.clone();
                                    } else {
                                        self.state.bots.push(b.clone());
                                        self.select(self.state.bots.len() - 1, None);
                                    }
                                }
                                Dialog::Routine(idx, r) => {
                                    r.advance(now());
                                    if let Some(i) = idx {
                                        self.state.routines[*i] = r.clone();
                                    } else {
                                        self.state.routines.push(r.clone());
                                    }
                                }
                                Dialog::Port(port) => {
                                    self.state.port = *port;
                                    self.probe = None;
                                    self.checked = None;
                                    self.status = Err("Connecting…".into());
                                }
                                Dialog::Delete(id) => {
                                    self.state.tasks.retain(|t| t.id != *id);
                                    self.drafts.remove(&Some(*id));
                                    self.select(self.selected, None);
                                }
                                Dialog::Preview(name, _) => self.reference(name),
                            }
                            self.save();
                            close = true;
                        }
                        if ghost_button(ui, "Cancel").clicked() {
                            close = true;
                        }
                    })
                });
            });
        if !close && !response.should_close() {
            self.dialog = Some(dialog);
        }
    }
}
