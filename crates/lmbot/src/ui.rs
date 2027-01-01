//! The window: bot roster, conversation header and the bot's side panel.

mod chat;
mod pages;
mod style;

use super::*;
use egui::{
    vec2, Align, Color32 as Color, Frame, Id, Key, Layout, Margin, Modifiers, RichText as Text,
    ScrollArea, Sense, Stroke, TextEdit, Ui, Vec2,
};
use lmx_gui::theme::{body_font, semibold};
use style::*;
pub use style::{apply as apply_style, window_icon};

const SIDEBAR: f32 = 268.;
const PANEL: f32 = 286.;
/// Below this window width the side panel stays closed.
const PANEL_FITS: f32 = 1020.;

fn compact(s: &str, n: usize) -> String {
    let line = s.split('\n').next().unwrap_or("");
    if line.chars().count() <= n {
        line.into()
    } else {
        format!("{}…", line.chars().take(n - 1).collect::<String>())
    }
}

fn ago(then: u64) -> String {
    let secs = now().saturating_sub(then);
    match secs {
        _ if then == 0 => String::new(),
        0..60 => "now".into(),
        60..3600 => format!("{}m", secs / 60),
        3600..86400 => format!("{}h", secs / 3600),
        86400..604800 => format!("{}d", secs / 86400),
        _ => format!("{}w", secs / 604800),
    }
}

fn every(minutes: u64) -> String {
    match minutes {
        60 => "Every hour".into(),
        1440 => "Every day".into(),
        10080 => "Every week".into(),
        m if m % 1440 == 0 => format!("Every {} days", m / 1440),
        m if m % 60 == 0 => format!("Every {} hours", m / 60),
        m => format!("Every {m} min"),
    }
}

fn new_bot() -> Dialog {
    Dialog::Bot(
        None,
        Bot {
            name: String::new(),
            role: String::new(),
            instructions: String::new(),
        },
    )
}

fn side_frame(fill: Color, x: i8) -> Frame {
    Frame::new()
        .fill(fill)
        .inner_margin(Margin::symmetric(x, 12))
}

impl App {
    /// The most recently active conversation with a bot.
    pub(super) fn latest(&self, bot: usize) -> Option<u64> {
        self.state
            .tasks
            .iter()
            .filter(|t| t.bot == bot)
            .max_by_key(|t| (t.updated, t.id))
            .map(|t| t.id)
    }
    fn needs_review(&self, id: u64) -> bool {
        self.state.task(id).pending.is_some()
            || self
                .running
                .as_ref()
                .is_some_and(|r| r.id == id && r.approval.is_some())
    }
    fn working(&self, bot: usize) -> bool {
        self.running
            .as_ref()
            .is_some_and(|r| r.approval.is_none() && self.state.task(r.id).bot == bot)
    }
    fn mood(&self, bot: usize) -> Mood {
        if self.working(bot) {
            Mood::Working
        } else {
            Mood::Idle
        }
    }

    pub(super) fn render(&mut self, ctx: &Context) {
        if self.dialog.is_none() && ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::N)) {
            self.select(self.selected, None);
        }
        let pal = if ctx.style().visuals.dark_mode {
            &DARK
        } else {
            &LIGHT
        };
        let left = egui::SidePanel::left("bots")
            .exact_width(SIDEBAR)
            .resizable(false)
            .show_separator_line(false)
            .frame(side_frame(pal.side, 10))
            .show(ctx, |ui| self.sidebar(ui));
        let line = Stroke::new(1.0_f32, pal.line);
        let border = ctx.layer_painter(egui::LayerId::background());
        border.vline(
            left.response.rect.right(),
            ctx.screen_rect().y_range(),
            line,
        );
        if self.panel && self.page == Page::Chat && ctx.screen_rect().width() >= PANEL_FITS {
            let right = egui::SidePanel::right("desk")
                .exact_width(PANEL)
                .resizable(false)
                .show_separator_line(false)
                .frame(side_frame(pal.bg, 14))
                .show(ctx, |ui| self.side_panel(ui));
            border.vline(
                right.response.rect.left(),
                ctx.screen_rect().y_range(),
                line,
            );
        }
        egui::CentralPanel::default()
            .frame(Frame::new().fill(pal.bg))
            .show(ctx, |ui| {
                self.header(ui);
                if !self.error.is_empty() {
                    Frame::new()
                        .inner_margin(Margin::symmetric(18, 8))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.colored_label(pal.bad, &self.error);
                                if button(ui, "Dismiss", Kind::Ghost).clicked() {
                                    self.error.clear();
                                }
                            });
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

    // -----------------------------------------------------------------------------------------
    // Sidebar

    fn sidebar(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        ui.spacing_mut().item_spacing.y = 2.;
        ui.horizontal(|ui| {
            ui.add_space(8.);
            ui.label(Text::new("LMBot").font(semibold(19.)).color(pal.text));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if glyph_button(ui, Glyph::Plus, 30., false, "Create a bot").clicked() {
                    self.dialog = Some(new_bot());
                }
            });
        });
        ui.add_space(8.);
        self.search_field(ui);
        ui.add_space(8.);

        egui::TopBottomPanel::bottom("nav")
            .show_separator_line(false)
            .frame(Frame::new())
            .show_inside(ui, |ui| self.nav(ui));
        egui::CentralPanel::default()
            .frame(Frame::new())
            .show_inside(ui, |ui| {
                ScrollArea::vertical()
                    .id_salt("team")
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.roster(ui));
            });
    }

    fn search_field(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        Frame::new()
            .fill(pal.selected.gamma_multiply(0.7))
            .corner_radius(10)
            .inner_margin(Margin::symmetric(9, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(vec2(14., 18.), Sense::hover());
                    glyph(ui.painter(), r.center(), 14., Glyph::Search, pal.dim);
                    let resp = ui.add(
                        TextEdit::singleline(&mut self.search)
                            .frame(false)
                            .desired_width(f32::INFINITY)
                            .hint_text(Text::new("Search").color(pal.dim)),
                    );
                    if resp.has_focus() && ui.input(|i| i.key_pressed(Key::Escape)) {
                        self.search.clear();
                    }
                });
            });
    }

    /// What a bot's row says under its name, and in which colour.
    fn preview(&self, bot: usize, id: Option<u64>, ui: &Ui) -> (String, Color) {
        let pal = pal(ui);
        let role = || (self.state.bots[bot].role.clone(), pal.dim);
        let Some(id) = id else {
            return role();
        };
        if self.needs_review(id) {
            return ("Needs your review".into(), pal.warn);
        }
        if self.running.as_ref().is_some_and(|r| r.id == id) {
            return ("Working…".into(), pal.busy);
        }
        if self.queue.contains(&id) {
            return ("Queued".into(), pal.busy);
        }
        match self.state.task(id).history.last() {
            Some(Entry::User(s)) => (format!("You: {s}"), pal.dim),
            Some(Entry::Reply(_, s)) => {
                (s.trim_start_matches(['#', '*', ' ', '\n']).into(), pal.dim)
            }
            Some(Entry::Activity(s)) => (s.clone(), pal.dim),
            Some(Entry::Error(s)) => (s.clone(), pal.bad),
            None => role(),
        }
    }

    fn roster(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        let query = self.search.trim().to_lowercase();
        let mut open = None;
        for i in 0..self.state.bots.len() {
            let bot = &self.state.bots[i];
            if !query.is_empty()
                && !bot.name.to_lowercase().contains(&query)
                && !bot.role.to_lowercase().contains(&query)
            {
                continue;
            }
            let selected = self.selected == i && self.page == Page::Chat;
            let latest = self.latest(i);
            let (r, resp) = row(ui, 60., selected, &bot.name);
            let p = ui.painter();
            let centre = r.left_center() + vec2(28., 0.);
            avatar(ui, p, centre, 18., i, self.mood(i));
            let time = latest.map_or(String::new(), |id| ago(self.state.task(id).updated));
            let time = p.layout_no_wrap(time, body_font(11.5), pal.dim);
            let width = r.width() - 66.;
            elided(
                p,
                r.left_center() + vec2(56., -10.),
                &bot.name,
                semibold(14.),
                pal.text,
                width - time.size().x - 6.,
            );
            p.galley(
                r.right_center() + vec2(-10. - time.size().x, -10. - time.size().y * 0.5),
                time,
                pal.dim,
            );
            let (preview, color) = self.preview(i, latest, ui);
            elided(
                p,
                r.left_center() + vec2(56., 10.),
                &preview,
                body_font(12.5),
                color,
                width,
            );
            // The activity light.
            let attention = self
                .state
                .tasks
                .iter()
                .any(|t| t.bot == i && self.needs_review(t.id));
            if attention || self.working(i) {
                let at = centre + vec2(13., 13.);
                p.circle_filled(at, 6., pal.side);
                p.circle_filled(at, 4., if attention { pal.warn } else { pal.busy });
            }
            if resp.clicked() {
                open = Some((i, latest));
            }
        }

        if !query.is_empty() {
            ui.add_space(10.);
            ui.horizontal(|ui| {
                ui.add_space(8.);
                caption(ui, "Conversations");
            });
            let mut found = false;
            for t in &self.state.tasks {
                if !t.title.to_lowercase().contains(&query) {
                    continue;
                }
                found = true;
                let (r, resp) = row(ui, 34., self.current == Some(t.id), &t.title);
                let p = ui.painter();
                avatar(
                    ui,
                    p,
                    r.left_center() + vec2(20., 0.),
                    8.,
                    t.bot,
                    Mood::Idle,
                );
                elided(
                    p,
                    r.left_center() + vec2(38., 0.),
                    &t.title,
                    body_font(13.),
                    pal.text,
                    r.width() - 46.,
                );
                if resp.on_hover_text(&t.title).clicked() {
                    open = Some((t.bot, Some(t.id)));
                }
            }
            if !found {
                ui.horizontal(|ui| {
                    ui.add_space(8.);
                    ui.label(Text::new("No matching conversations").color(pal.dim));
                });
            }
        }
        if let Some((bot, id)) = open {
            self.select(bot, id);
        }
    }

    fn nav(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        ui.spacing_mut().item_spacing.y = 2.;
        ui.add_space(6.);
        for (page, kind, title) in [
            (Page::Routines, Glyph::Clock, "Routines"),
            (Page::Files, Glyph::Folder, "Files"),
            (Page::Connections, Glyph::Plug, "Plugins"),
        ] {
            let (r, resp) = row(ui, 34., self.page == page, title);
            let p = ui.painter();
            glyph(p, r.left_center() + vec2(20., 0.), 17., kind, pal.sec);
            elided(
                p,
                r.left_center() + vec2(40., 0.),
                title,
                body_font(13.5),
                pal.text,
                r.width() - 50.,
            );
            if resp.clicked() {
                self.page = page;
                if page == Page::Files {
                    self.refresh_files();
                }
            }
        }
        ui.add_space(6.);
        let (r, resp) = row(ui, 48., false, "LLM Maxxer");
        let p = ui.painter();
        let light = if self.status.is_ok() {
            pal.good
        } else {
            pal.warn
        };
        p.circle_filled(r.left_center() + vec2(20., 0.), 12., pal.selected);
        p.circle_filled(r.left_center() + vec2(20., 0.), 4., light);
        elided(
            p,
            r.left_center() + vec2(40., -8.),
            "LLM Maxxer",
            semibold(13.),
            pal.text,
            r.width() - 70.,
        );
        let status = self.status.as_deref().unwrap_or(if self.probe.is_some() {
            "Connecting…"
        } else {
            "Offline · check server"
        });
        elided(
            p,
            r.left_center() + vec2(40., 9.),
            status,
            body_font(11.5),
            pal.dim,
            r.width() - 70.,
        );
        glyph(
            p,
            r.right_center() - vec2(16., 0.),
            16.,
            Glyph::Gear,
            pal.dim,
        );
        if resp.on_hover_text("Settings").clicked() {
            self.dialog = Some(Dialog::Port(self.state.port));
        }
    }

    // -----------------------------------------------------------------------------------------
    // Header

    fn header(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        let bar = Frame::new()
            .inner_margin(Margin::symmetric(16, 9))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.allocate_ui_with_layout(
                    vec2(ui.available_width(), 34.),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        if self.page == Page::Chat {
                            self.chat_title(ui);
                        } else {
                            let title = match self.page {
                                Page::Files => "Files",
                                Page::Routines => "Routines",
                                _ => "Plugins",
                            };
                            ui.label(Text::new(title).font(semibold(15.)).color(pal.text));
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            self.header_actions(ui)
                        });
                    },
                );
            });
        ui.painter().hline(
            bar.response.rect.x_range(),
            bar.response.rect.bottom(),
            Stroke::new(1.0_f32, pal.line),
        );
    }

    fn header_actions(&mut self, ui: &mut Ui) {
        match self.page {
            Page::Chat => {
                if ui.ctx().screen_rect().width() >= PANEL_FITS {
                    let tip = format!("{}’s desk", self.state.bots[self.selected].name);
                    if glyph_button(ui, Glyph::Monitor, 32., self.panel, &tip).clicked() {
                        self.panel = !self.panel;
                    }
                }
                if glyph_button(ui, Glyph::Compose, 32., false, "New task (Ctrl+N)").clicked() {
                    self.select(self.selected, None);
                }
            }
            Page::Routines => {
                if button(ui, "New routine", Kind::Primary).clicked() {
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
                if button(ui, "Import file", Kind::Primary).clicked() {
                    self.import(false);
                }
            }
            Page::Connections => {
                ui.label(
                    Text::new("Every action needs your approval")
                        .font(body_font(12.5))
                        .color(pal(ui).dim),
                );
            }
        }
    }

    /// Avatar, bot name and the conversation switcher.
    fn chat_title(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        let i = self.selected;
        let face = avatar_widget(ui, 11., i, self.mood(i));
        let name = ui.add(
            egui::Label::new(
                Text::new(&self.state.bots[i].name)
                    .font(semibold(15.))
                    .color(pal.text),
            )
            .selectable(false)
            .sense(Sense::click()),
        );
        if (face | name)
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text("Edit bot")
            .clicked()
        {
            self.dialog = Some(Dialog::Bot(Some(i), self.state.bots[i].clone()));
        }
        ui.add_space(4.);

        let title = self.current.map_or("New task".into(), |id| {
            let room = ((ui.available_width() - 130.) / 7.) as usize;
            compact(&self.state.task(id).title, room.clamp(8, 44))
        });
        let galley = ui.painter().layout_no_wrap(title, body_font(13.), pal.sec);
        let (r, resp) = ui.allocate_exact_size(vec2(galley.size().x + 34., 28.), Sense::click());
        let menu = Id::new("threads");
        if resp.hovered() || ui.memory(|m| m.is_popup_open(menu)) {
            ui.painter().rect_filled(r, 9, pal.hover);
        }
        let width = galley.size().x;
        ui.painter().galley(
            r.left_center() + vec2(10., -galley.size().y * 0.5),
            galley,
            pal.sec,
        );
        glyph(
            ui.painter(),
            r.left_center() + vec2(width + 20., 1.),
            13.,
            Glyph::Down,
            pal.dim,
        );
        let resp = resp
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text("Conversations");
        if resp.clicked() {
            ui.memory_mut(|m| m.toggle_popup(menu));
        }
        egui::popup_below_widget(
            ui,
            menu,
            &resp,
            egui::PopupCloseBehavior::CloseOnClick,
            |ui| self.thread_menu(ui),
        );
    }

    fn thread_menu(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        ui.set_width(280.);
        ui.spacing_mut().item_spacing.y = 2.;
        let bot = self.selected;
        let entry = |ui: &mut Ui, kind: Glyph, text: &str, color: Color, selected: bool| {
            let (r, resp) = row(ui, 30., selected, text);
            glyph(
                ui.painter(),
                r.left_center() + vec2(15., 0.),
                14.,
                kind,
                color,
            );
            elided(
                ui.painter(),
                r.left_center() + vec2(31., 0.),
                text,
                body_font(13.),
                color,
                r.width() - 39.,
            );
            resp.clicked()
        };
        if entry(
            ui,
            Glyph::Plus,
            "New task",
            pal.text,
            self.current.is_none(),
        ) {
            self.select(bot, None);
        }
        let mut open = None;
        ScrollArea::vertical().max_height(230.).show(ui, |ui| {
            for t in self.state.tasks.iter().filter(|t| t.bot == bot) {
                let on = self.current == Some(t.id);
                let (r, resp) = row(ui, 30., on, &t.title);
                let time = ui
                    .painter()
                    .layout_no_wrap(ago(t.updated), body_font(11.), pal.dim);
                elided(
                    ui.painter(),
                    r.left_center() + vec2(10., 0.),
                    &t.title,
                    body_font(13.),
                    pal.text,
                    r.width() - time.size().x - 28.,
                );
                ui.painter().galley(
                    r.right_center() - vec2(time.size().x + 8., time.size().y * 0.5),
                    time,
                    pal.dim,
                );
                if resp.clicked() {
                    open = Some(t.id);
                }
            }
        });
        if let Some(id) = open {
            self.select(bot, Some(id));
        }
        let Some(id) = self.current.filter(|&id| !self.busy(id)) else {
            return;
        };
        ui.separator();
        if self.state.task(id).pending.is_none() {
            let mut next = None;
            for (i, other) in self.state.bots.iter().enumerate() {
                if i == bot {
                    continue;
                }
                let (r, resp) = row(ui, 30., false, &other.name);
                avatar(
                    ui,
                    ui.painter(),
                    r.left_center() + vec2(15., 0.),
                    7.,
                    i,
                    Mood::Idle,
                );
                elided(
                    ui.painter(),
                    r.left_center() + vec2(31., 0.),
                    &format!("Hand off to {}", other.name),
                    body_font(13.),
                    pal.text,
                    r.width() - 39.,
                );
                if resp.clicked() {
                    next = Some(i);
                }
            }
            if let Some(next) = next {
                self.state.edit(id).bot = next;
                self.selected = next;
                self.save();
            }
        }
        if entry(ui, Glyph::Trash, "Delete conversation", pal.bad, false) {
            self.dialog = Some(Dialog::Delete(id));
        }
    }

    // -----------------------------------------------------------------------------------------
    // The bot's desk: what it is doing, its routines, and the shared files.

    fn side_panel(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        let i = self.selected;
        let name = self.state.bots[i].name.clone();
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if glyph_button(ui, Glyph::Close, 28., false, "Close panel").clicked() {
                    self.panel = false;
                }
                if glyph_button(ui, Glyph::Gear, 28., false, "Edit bot").clicked() {
                    self.dialog = Some(Dialog::Bot(Some(i), self.state.bots[i].clone()));
                }
            });
        });
        ui.add_space(8.);
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                self.screen(ui);
                ui.add_space(8.);
                ui.vertical_centered(|ui| {
                    ui.label(
                        Text::new(format!("{name}’s desk"))
                            .font(body_font(12.))
                            .color(pal.dim),
                    );
                });
                ui.add_space(16.);
                self.panel_routines(ui);
                ui.add_space(16.);
                self.panel_files(ui);
                ui.add_space(16.);
                let c = &self.state.connections;
                let on: Vec<&str> = [
                    (c.browser, "Browser"),
                    (c.github, "GitHub"),
                    (c.gitlab, "GitLab"),
                    (c.cloud, "Cloud computers"),
                ]
                .into_iter()
                .filter_map(|(on, name)| on.then_some(name))
                .collect();
                caption(ui, "Plugins");
                let text = if on.is_empty() {
                    "None enabled".into()
                } else {
                    on.join(", ")
                };
                ui.label(Text::new(text).font(body_font(13.)).color(pal.sec));
            });
    }

    /// A live view of the selected bot: its face, its state and the latest steps.
    fn screen(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        let i = self.selected;
        let w = ui.available_width();
        let (r, _) = ui.allocate_exact_size(vec2(w, (w * 0.66).round()), Sense::hover());
        let p = ui.painter_at(r);
        p.rect_filled(r, 12, pal.bg.lerp_to_gamma(bot_color(i), 0.11));
        let job = self
            .running
            .as_ref()
            .filter(|j| self.state.task(j.id).bot == i);
        let waiting = self
            .state
            .tasks
            .iter()
            .any(|t| t.bot == i && self.needs_review(t.id));
        let (state, color) = match job {
            _ if waiting => ("Waiting for you", pal.warn),
            Some(j) if j.stream.is_empty() => ("Thinking", pal.busy),
            Some(_) => ("Writing", pal.busy),
            None => ("Idle", pal.dim),
        };
        // Only this turn's steps, newest at the bottom.
        let steps: Vec<&str> = job.map_or(vec![], |j| {
            let mut steps: Vec<&str> = self
                .state
                .task(j.id)
                .history
                .iter()
                .rev()
                .take_while(|e| !matches!(e, Entry::User(_)))
                .filter_map(|e| match e {
                    Entry::Activity(s) => Some(s.as_str()),
                    _ => None,
                })
                .take(3)
                .collect();
            steps.reverse();
            steps
        });
        let lift = steps.len() as f32 * 9.;
        let face = r.center() - vec2(0., 12. + lift);
        avatar(ui, &p, face, 30., i, self.mood(i));
        let label = p.layout_no_wrap(state.to_owned(), semibold(11.5), color);
        let chip = egui::Rect::from_center_size(face + vec2(0., 52.), label.size() + vec2(18., 8.));
        p.rect_filled(chip, 11, pal.sheet);
        p.galley(chip.center() - label.size() * 0.5, label, color);
        let mut y = chip.bottom() + 12.;
        for step in steps {
            elided(
                &p,
                egui::pos2(r.left() + 14., y),
                step,
                body_font(11.5),
                pal.sec,
                r.width() - 28.,
            );
            y += 17.;
        }
    }

    fn panel_routines(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        let i = self.selected;
        ui.horizontal(|ui| {
            caption(ui, "Routines");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if glyph_button(ui, Glyph::Plus, 22., false, "New routine").clicked() {
                    self.dialog = Some(Dialog::Routine(
                        None,
                        Routine {
                            bot: i,
                            prompt: String::new(),
                            minutes: 1440,
                            next: 0,
                            enabled: true,
                        },
                    ));
                }
            });
        });
        let mut edit = None;
        for (n, routine) in self.state.routines.iter().enumerate() {
            if routine.bot != i {
                continue;
            }
            let (r, resp) = row(ui, 44., false, &routine.prompt);
            let p = ui.painter();
            let (kind, color) = if routine.enabled {
                (Glyph::Clock, pal.good)
            } else {
                (Glyph::Pause, pal.dim)
            };
            glyph(p, r.left_center() + vec2(12., 0.), 16., kind, color);
            let width = r.width() - 34.;
            elided(
                p,
                r.left_center() + vec2(28., -8.),
                &routine.prompt,
                body_font(13.),
                pal.text,
                width,
            );
            let when = if routine.enabled {
                every(routine.minutes)
            } else {
                "Paused".into()
            };
            elided(
                p,
                r.left_center() + vec2(28., 9.),
                &when,
                body_font(11.5),
                pal.dim,
                width,
            );
            if resp.on_hover_text(&routine.prompt).clicked() {
                edit = Some(n);
            }
        }
        if !self.state.routines.iter().any(|r| r.bot == i) {
            ui.label(
                Text::new("Nothing scheduled")
                    .font(body_font(13.))
                    .color(pal.sec),
            );
        }
        if let Some(n) = edit {
            self.dialog = Some(Dialog::Routine(Some(n), self.state.routines[n].clone()));
        }
    }

    fn panel_files(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        caption(ui, "Shared files");
        if self.files.is_empty() {
            ui.label(
                Text::new("No files yet")
                    .font(body_font(13.))
                    .color(pal.sec),
            );
        }
        let mut open = None;
        for name in self.files.iter().take(6) {
            let (r, resp) = row(ui, 30., false, name);
            let p = ui.painter();
            glyph(
                p,
                r.left_center() + vec2(12., 0.),
                15.,
                Glyph::Folder,
                pal.sec,
            );
            elided(
                p,
                r.left_center() + vec2(28., 0.),
                name,
                body_font(13.),
                pal.text,
                r.width() - 34.,
            );
            if resp.on_hover_text(name).clicked() {
                open = Some(name.clone());
            }
        }
        if let Some(name) = open {
            self.preview_file(name);
        }
    }
}
