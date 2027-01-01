//! The transcript: message bubbles, events, approval cards and the composer.

use super::*;
use egui::{pos2, text::LayoutJob, Rect};
use lmx_gui::{
    markdown::{Block, MsgView},
    theme::{SURFACE_HI, TEXT_SEC},
};

const COLUMN: f32 = 760.;
const BUBBLE: f32 = 600.;

/// Centres a reading column.
pub(super) fn column(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    let margin = ((ui.available_width() - COLUMN) * 0.5)
        .clamp(18., 127.)
        .floor() as i8;
    let width = (ui.available_width() - f32::from(margin) * 2.).min(COLUMN);
    ui.horizontal_top(|ui| {
        let spacing = ui.spacing().item_spacing.x;
        ui.spacing_mut().item_spacing.x = 0.;
        ui.add_space(((ui.available_width() - width) * 0.5).max(0.));
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.x = spacing;
            ui.set_width(width);
            f(ui);
        });
    });
}

/// Markdown is laid out in LLM Maxxer's dark colours; swap in this palette's.
fn recolor(job: &LayoutJob, pal: &Palette) -> LayoutJob {
    let mut job = job.clone();
    for section in &mut job.sections {
        let format = &mut section.format;
        format.color = if format.color == TEXT_SEC {
            pal.sec
        } else {
            pal.text
        };
        if format.background == SURFACE_HI {
            format.background = pal.code_inline;
        }
    }
    job
}

fn lead(indent: f32, marker: bool, quote: bool) -> f32 {
    indent
        + if marker {
            22.
        } else if quote {
            14.
        } else {
            0.
        }
}

/// The width a bubble needs, so short messages stay small.
fn natural_width(ui: &Ui, blocks: &[Block], max: f32) -> f32 {
    blocks
        .iter()
        .map(|block| match block {
            Block::Text {
                job,
                indent,
                marker,
                quote,
                ..
            } => {
                let lead = lead(*indent, marker.is_some(), *quote);
                let mut job = job.clone();
                job.wrap.max_width = max - lead;
                ui.fonts(|f| f.layout_job(job)).size().x + lead
            }
            _ => max,
        })
        .fold(0., f32::max)
        .ceil()
        .min(max)
}

fn code_block(ui: &mut Ui, lang: &str, code: &str, job: &LayoutJob) {
    // Code stays on a dark sheet in both themes, which its highlighting is made for.
    let fg = Color::from_gray(150);
    Frame::new()
        .fill(Color::from_rgb(22, 22, 25))
        .corner_radius(11)
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(Text::new(lang).font(body_font(11.5)).color(fg));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let copy = egui::Button::new(Text::new("Copy").font(body_font(11.5)).color(fg))
                        .frame(false);
                    if ui.add(copy).clicked() {
                        ui.ctx().copy_text(code.to_owned());
                    }
                });
            });
            ui.add(egui::Label::new(job.clone()).wrap().selectable(true));
        });
}

fn markdown(ui: &mut Ui, blocks: &[Block]) {
    let pal = pal(ui);
    ui.spacing_mut().item_spacing.y = 0.;
    for (n, block) in blocks.iter().enumerate() {
        let last = n + 1 == blocks.len();
        match block {
            Block::Text {
                job,
                indent,
                marker,
                quote,
                gap,
            } => {
                let pad = lead(*indent, marker.is_some(), *quote);
                let top = ui.cursor().min;
                let width = ui.available_width();
                let galley = {
                    let mut job = recolor(job, pal);
                    job.wrap.max_width = width - pad;
                    ui.fonts(|f| f.layout_job(job))
                };
                let (r, _) = ui.allocate_exact_size(vec2(width, galley.size().y), Sense::hover());
                // `put` would centre the line.
                let line = Rect::from_min_max(pos2(r.left() + pad, r.top()), r.max);
                ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(line)
                        .layout(Layout::top_down(Align::Min)),
                )
                .add(egui::Label::new(galley).selectable(true));
                if let Some(marker) = marker {
                    ui.painter().text(
                        pos2(top.x + indent + 14., top.y + 9.5),
                        egui::Align2::RIGHT_CENTER,
                        marker,
                        body_font(14.),
                        pal.sec,
                    );
                }
                if *quote {
                    ui.painter()
                        .vline(top.x + 2., r.y_range(), Stroke::new(2.0_f32, pal.dim));
                }
                if !last {
                    ui.add_space(*gap);
                }
            }
            Block::Table(rows) => {
                Frame::new()
                    .fill(pal.sheet)
                    .corner_radius(10)
                    .inner_margin(Margin::symmetric(12, 9))
                    .show(ui, |ui| {
                        ScrollArea::horizontal()
                            .id_salt(("table", n))
                            .show(ui, |ui| {
                                egui::Grid::new(("grid", n))
                                    .spacing(vec2(24., 9.))
                                    .striped(false)
                                    .show(ui, |ui| {
                                        for row in rows {
                                            for cell in row {
                                                ui.add(
                                                    egui::Label::new(recolor(cell, pal))
                                                        .selectable(true),
                                                );
                                            }
                                            ui.end_row();
                                        }
                                    });
                            });
                    });
                if !last {
                    ui.add_space(10.);
                }
            }
            Block::Rule => {
                let (r, _) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 15.), Sense::hover());
                ui.painter()
                    .hline(r.x_range(), r.center().y, Stroke::new(1.0_f32, pal.dim));
            }
            Block::Code { code, job } => {
                code_block(ui, &code.lang, &code.code, job);
                if !last {
                    ui.add_space(10.);
                }
            }
        }
    }
}

/// A grey bubble holding a bot's markdown.
fn reply(ui: &mut Ui, text: &str) {
    let pal = pal(ui);
    let mut msg = MsgView::default();
    msg.update(text, true);
    let max = (ui.available_width() - 70.).min(BUBBLE);
    let width = natural_width(ui, &msg.blocks, max);
    Frame::new()
        .fill(pal.bubble)
        .corner_radius(18)
        .inner_margin(Margin::symmetric(14, 9))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.set_width(width);
                markdown(ui, &msg.blocks);
            });
        });
}

/// The user's black bubble, on the right.
fn said(ui: &mut Ui, text: &str) {
    let pal = pal(ui);
    let max = (ui.available_width() * 0.74).min(BUBBLE);
    let galley = ui
        .painter()
        .layout(text.to_owned(), body_font(14.5), pal.on_ink, max);
    let size = galley.size() + vec2(28., 18.);
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), size.y), Sense::hover());
    let bubble = Rect::from_min_size(pos2(r.right() - size.x, r.top()), size);
    ui.painter().rect_filled(bubble, 18, pal.ink);
    ui.scope(|ui| {
        // Selected text has to stay readable on the inverted bubble.
        ui.visuals_mut().selection.bg_fill = pal.dim;
        ui.put(
            bubble.shrink2(vec2(14., 9.)),
            egui::Label::new(galley).selectable(true),
        );
    });
}

/// A centred line for something that happened.
fn event(ui: &mut Ui, text: &str) {
    let dim = pal(ui).dim;
    ui.vertical_centered(|ui| {
        ui.set_max_width(520.);
        ui.label(Text::new(text).font(body_font(12.)).color(dim));
    });
}

/// An inline widget: a titled grey card with a state tag.
fn card(ui: &mut Ui, title: &str, state: &str, f: impl FnOnce(&mut Ui)) {
    let pal = pal(ui);
    Frame::new()
        .fill(pal.bubble)
        .corner_radius(16)
        .inner_margin(10)
        .show(ui, |ui| {
            ui.set_width(ui.available_width().min(520.));
            ui.spacing_mut().item_spacing.y = 7.;
            ui.horizontal(|ui| {
                ui.add_space(3.);
                ui.label(Text::new(title).font(semibold(14.)).color(pal.text));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    tag(ui, state, pal.warn);
                });
            });
            ui.add_space(2.);
            f(ui);
        });
}

fn sheet(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    Frame::new()
        .fill(pal(ui).sheet)
        .corner_radius(10)
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            f(ui);
        });
}

fn dots(ui: &mut Ui, action: Option<&str>) {
    let pal = pal(ui);
    ui.horizontal(|ui| {
        let (r, resp) = ui.allocate_exact_size(vec2(54., 32.), Sense::hover());
        ui.painter().rect_filled(r, 16, pal.bubble);
        let time = ui.input(|i| i.time) as f32;
        for k in 0..3 {
            let lift = (time * 5. - k as f32 * 0.9).sin().max(0.);
            ui.painter().circle_filled(
                r.center() + vec2((k - 1) as f32 * 9., -lift * 3.),
                2.8,
                pal.dim.lerp_to_gamma(pal.text, lift * 0.5),
            );
        }
        ui.ctx().request_repaint_after(Duration::from_millis(60));
        if let Some(action) = action {
            resp.on_hover_text(action);
            ui.label(
                Text::new(compact(action, 60))
                    .font(body_font(12.))
                    .color(pal.dim),
            );
        }
    });
}

impl App {
    pub(super) fn chat(&mut self, ui: &mut Ui) {
        let pending = self
            .current
            .is_some_and(|id| self.state.task(id).pending.is_some());
        if !pending {
            egui::TopBottomPanel::bottom("composer")
                .show_separator_line(false)
                .frame(Frame::new().inner_margin(Margin {
                    top: 6,
                    bottom: 12,
                    ..Default::default()
                }))
                .show_inside(ui, |ui| column(ui, |ui| self.composer(ui)));
        }
        egui::CentralPanel::default()
            .frame(Frame::new())
            .show_inside(ui, |ui| {
                let h = ui.available_height();
                ScrollArea::vertical()
                    .id_salt(("feed", self.current))
                    .stick_to_bottom(self.current.is_some())
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        column(ui, |ui| {
                            if let Some(id) = self.current {
                                self.feed(ui, id);
                            } else {
                                self.welcome(ui, h);
                            }
                        });
                    });
            });
    }

    fn welcome(&mut self, ui: &mut Ui, h: f32) {
        let pal = pal(ui);
        let i = self.selected;
        ui.add_space(((h - 390.) * 0.4).max(10.));
        ui.vertical_centered(|ui| {
            avatar_widget(ui, 34., i, self.mood(i));
            ui.add_space(6.);
            let bot = &self.state.bots[i];
            ui.label(Text::new(&bot.name).font(semibold(24.)).color(pal.text));
            ui.label(Text::new(&bot.role).font(body_font(14.)).color(pal.dim));
        });
        ui.add_space(26.);
        let items = [
            (Glyph::Compose, "Plan a project", "Map out the next steps", "Help me plan a project. Ask me about the goal, deadline and constraints, then suggest milestones."),
            (Glyph::Search, "Review files", "Find the key takeaways", "List the files in my workspace. Read the relevant files and summarize the key takeaways, citing each filename."),
            (Glyph::Save, "Draft a brief", "Turn notes into a draft", "Ask me for my notes and audience. Then draft a concise brief and propose saving it as brief.md."),
        ];
        let w = ui.available_width().min(440.);
        for (kind, title, detail, prompt) in items {
            ui.vertical_centered(|ui| {
                let (r, resp) = ui.allocate_exact_size(vec2(w, 54.), Sense::click());
                let p = ui.painter();
                p.rect(
                    r,
                    16,
                    if resp.hovered() { pal.hover } else { pal.sheet },
                    Stroke::new(1.0_f32, pal.line),
                    egui::StrokeKind::Inside,
                );
                let disc = r.left_center() + vec2(28., 0.);
                p.circle_filled(disc, 15., pal.bubble);
                glyph(p, disc, 15., kind, pal.text);
                elided(
                    p,
                    r.left_center() + vec2(54., -9.),
                    title,
                    semibold(13.5),
                    pal.text,
                    w - 66.,
                );
                elided(
                    p,
                    r.left_center() + vec2(54., 9.),
                    detail,
                    body_font(12.),
                    pal.dim,
                    w - 66.,
                );
                resp.widget_info(|| {
                    egui::WidgetInfo::labeled(egui::WidgetType::Button, true, title)
                });
                if resp
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
                {
                    self.drafts.insert(None, prompt.to_string());
                    self.tools = true;
                    self.focus = true;
                }
            });
        }
    }

    fn composer(&mut self, ui: &mut Ui) {
        let pal = pal(ui);
        let active = self.current.filter(|&id| self.busy(id));
        let mut send = false;
        let id = Id::new("composer");
        let focused = ui.memory(|m| m.has_focus(id));
        Frame::new()
            .fill(pal.sheet)
            .stroke(Stroke::new(
                1.0_f32,
                if focused {
                    pal.dim.gamma_multiply(0.55)
                } else {
                    pal.line
                },
            ))
            .shadow(shadow(if ui.visuals().dark_mode { 90 } else { 20 }))
            .corner_radius(24)
            .inner_margin(Margin::symmetric(7, 6))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                // The buttons stay at the bottom as the draft grows.
                let draft = self.drafts.entry(self.current).or_default().clone();
                let height = ui
                    .fonts(|f| {
                        let width = ui.available_width() - 134.;
                        f.layout(draft, body_font(15.), pal.text, width)
                    })
                    .size()
                    .y
                    .clamp(22., 100.)
                    + 12.;
                let row = vec2(ui.available_width(), height.max(34.));
                ui.allocate_ui_with_layout(row, Layout::left_to_right(Align::Max), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.;
                    if glyph_button(
                        ui,
                        Glyph::Plus,
                        34.,
                        false,
                        "Copy a text file into Files and reference it here",
                    )
                    .clicked()
                    {
                        self.import(true);
                    }
                    let tip = if self.tools {
                        "Tools on. Read files, ask teammates and propose files"
                    } else {
                        "Tools off"
                    };
                    if glyph_button(ui, Glyph::Bolt, 34., self.tools, tip).clicked() {
                        self.tools = !self.tools;
                    }

                    let width = ui.available_width() - 40.;
                    let draft = self.drafts.entry(self.current).or_default();
                    if self.dialog.is_none() && ui.memory(|m| m.has_focus(id)) {
                        send = ui.input_mut(|i| {
                            !i.modifiers.shift && i.consume_key(Modifiers::NONE, Key::Enter)
                        });
                    }
                    ui.allocate_ui_with_layout(
                        vec2(width, row.y),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ScrollArea::vertical()
                                .id_salt("draft")
                                .max_height(row.y)
                                .min_scrolled_height(row.y)
                                .show(ui, |ui| {
                                    let name = &self.state.bots[self.selected].name;
                                    let resp = ui.add(
                                        TextEdit::multiline(draft)
                                            .id(id)
                                            .desired_rows(1)
                                            .desired_width(width)
                                            .frame(false)
                                            .margin(Margin::symmetric(4, 7))
                                            .font(body_font(15.))
                                            .text_color(pal.text)
                                            .hint_text(
                                                Text::new(format!("Message {name}")).color(pal.dim),
                                            ),
                                    );
                                    if self.focus && self.dialog.is_none() {
                                        resp.request_focus();
                                        self.focus = false;
                                    }
                                });
                        },
                    );

                    let empty = self
                        .drafts
                        .get(&self.current)
                        .is_none_or(|d| d.trim().is_empty());
                    let (r, resp) = ui.allocate_exact_size(Vec2::splat(34.), Sense::click());
                    let fill = if active.is_none() && empty {
                        pal.selected
                    } else {
                        pal.ink
                    };
                    let fg = if active.is_none() && empty {
                        pal.dim
                    } else {
                        pal.on_ink
                    };
                    ui.painter().circle_filled(r.center(), 16., fill);
                    let (kind, tip) = if active.is_some() {
                        (Glyph::Stop, "Stop")
                    } else {
                        (Glyph::Send, "Send")
                    };
                    glyph(ui.painter(), r.center(), 17., kind, fg);
                    resp.widget_info(|| {
                        egui::WidgetInfo::labeled(egui::WidgetType::Button, true, tip)
                    });
                    if resp
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text(tip)
                        .clicked()
                    {
                        match active {
                            Some(id) => self.stop(id),
                            None => send = true,
                        }
                    }
                });
            });
        if let Err(e) = &self.status {
            ui.add_space(5.);
            ui.vertical_centered(|ui| {
                let text = Text::new(e).font(body_font(12.)).color(pal.warn);
                if ui.link(text).clicked() {
                    self.dialog = Some(Dialog::Port(self.state.port));
                }
            });
        }
        if send {
            self.send();
        }
    }

    fn feed(&mut self, ui: &mut Ui, id: u64) {
        let pal = pal(ui);
        ui.add_space(16.);
        ui.spacing_mut().item_spacing.y = 3.;
        let mut retry = false;
        let mut review = None;
        let mut save_as = None;
        let task = self.state.task(id);
        let mut speaker = None;
        for (i, e) in task.history.iter().enumerate() {
            ui.push_id((id, i), |ui| match e {
                Entry::User(s) => {
                    ui.add_space(9.);
                    said(ui, s);
                    ui.add_space(9.);
                    speaker = None;
                }
                Entry::Reply(name, s) => {
                    // Name the author when it is not the bot in the header, such as
                    // after a handoff.
                    let author = self.state.bots.iter().position(|b| &b.name == name);
                    if author != Some(task.bot) && speaker != Some(name) {
                        ui.horizontal(|ui| {
                            if let Some(i) = author {
                                avatar_widget(ui, 7., i, Mood::Idle);
                            }
                            ui.label(Text::new(name).font(semibold(12.)).color(pal.dim));
                        });
                    }
                    speaker = Some(name);
                    reply(ui, s);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.;
                        if glyph_button(ui, Glyph::Copy, 24., false, "Copy reply").clicked() {
                            ui.ctx().copy_text(s.clone());
                        }
                        if task.pending.is_none()
                            && !self.busy(id)
                            && glyph_button(
                                ui,
                                Glyph::Save,
                                24.,
                                false,
                                "Save reply as a Markdown file",
                            )
                            .clicked()
                        {
                            save_as = Some(store::Proposal {
                                name: format!("reply-{id}-{i}.md"),
                                content: s.clone(),
                            });
                        }
                    });
                }
                Entry::Activity(s) => {
                    ui.add_space(4.);
                    event(ui, s);
                    ui.add_space(4.);
                }
                Entry::Error(e) => {
                    ui.add_space(6.);
                    ui.vertical_centered(|ui| {
                        ui.set_max_width(520.);
                        ui.label(Text::new(e).font(body_font(12.5)).color(pal.bad));
                        if i + 1 == task.history.len()
                            && !self.busy(id)
                            && button(ui, "Retry", Kind::Secondary).clicked()
                        {
                            retry = true;
                        }
                    });
                }
            });
        }

        if let Some(job) = self.running.as_mut().filter(|j| j.id == id) {
            ui.add_space(6.);
            if let Some(approval) = &job.approval {
                let mut decision = None;
                card(ui, "External action", "Needs approval", |ui| {
                    sheet(ui, |ui| {
                        ui.label(
                            Text::new(&approval.summary)
                                .color(pal.text)
                                .font(body_font(14.)),
                        );
                    });
                    ui.label(
                        Text::new("Review the destination and any data being sent. Results go to LLM Maxxer. This request expires in 10 minutes.")
                            .font(body_font(12.))
                            .color(pal.sec),
                    );
                    ui.horizontal(|ui| {
                        if button(ui, "Allow once", Kind::Primary).clicked() {
                            decision = Some(true);
                        }
                        if button(ui, "Decline", Kind::Secondary).clicked() {
                            decision = Some(false);
                        }
                    });
                });
                if let Some(ok) = decision {
                    let _ = approval.reply.send(ok);
                    job.approval = None;
                }
            } else if job.stream.is_empty() {
                let action = task
                    .history
                    .iter()
                    .rev()
                    .take_while(|e| !matches!(e, Entry::User(_)))
                    .find_map(|e| match e {
                        Entry::Activity(s) => Some(s.as_str()),
                        _ => None,
                    });
                dots(ui, action);
            } else {
                reply(ui, &job.stream);
            }
        } else if self.queue.contains(&id) {
            event(ui, "Queued for LLM Maxxer");
        }

        if let Some(file) = &mut self.state.edit(id).pending {
            ui.add_space(8.);
            card(ui, "New file", "Ready to save", |ui| {
                sheet(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(Text::new("Name").font(body_font(12.5)).color(pal.dim));
                        ui.add(
                            TextEdit::singleline(&mut file.name)
                                .frame(false)
                                .desired_width(f32::INFINITY),
                        );
                    });
                    ui.separator();
                    ScrollArea::vertical()
                        .id_salt("proposal")
                        .max_height(300.)
                        .show(ui, |ui| {
                            ui.label(Text::new(&file.content).monospace().color(pal.text));
                        });
                });
                ui.label(
                    Text::new("Review the full contents before saving to Files.")
                        .font(body_font(12.))
                        .color(pal.sec),
                );
                ui.horizontal(|ui| {
                    if button(ui, "Approve & save", Kind::Primary).clicked() {
                        review = Some(true);
                    }
                    if button(ui, "Decline", Kind::Secondary).clicked() {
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
            self.refresh_files();
        }
        ui.add_space(14.);
    }
}
