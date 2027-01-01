//! The Files, Routines and Plugins pages, and dialogs.

use super::chat::column;
use super::*;

fn page(ui: &mut Ui, id: &str, title: &str, detail: &str, f: impl FnOnce(&mut Ui)) {
    let pal = pal(ui);
    ScrollArea::vertical()
        .id_salt(id)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            column(ui, |ui| {
                ui.add_space(26.);
                ui.label(Text::new(title).font(semibold(23.)).color(pal.text));
                ui.label(Text::new(detail).font(body_font(13.5)).color(pal.sec));
                ui.add_space(16.);
                f(ui);
                ui.add_space(20.);
            });
        });
}

fn card(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    let pal = pal(ui);
    Frame::new()
        .fill(pal.sheet)
        .stroke(Stroke::new(1.0_f32, pal.line))
        .corner_radius(16)
        .inner_margin(14)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            f(ui);
        });
}

/// A grey disc holding a glyph.
fn disc(ui: &mut Ui, kind: Glyph) {
    let pal = pal(ui);
    let (r, _) = ui.allocate_exact_size(Vec2::splat(34.), Sense::hover());
    ui.painter().circle_filled(r.center(), 17., pal.bubble);
    glyph(ui.painter(), r.center(), 16., kind, pal.text);
}

fn field(ui: &mut Ui, text: &mut String, limit: usize) {
    ui.add(
        TextEdit::singleline(text)
            .char_limit(limit)
            .margin(Margin::symmetric(10, 7))
            .desired_width(f32::INFINITY),
    );
}

fn area(ui: &mut Ui, text: &mut String, rows: usize, height: f32) {
    ScrollArea::vertical().max_height(height).show(ui, |ui| {
        ui.add(
            TextEdit::multiline(text)
                .char_limit(1800)
                .desired_rows(rows)
                .margin(Margin::symmetric(10, 8))
                .desired_width(f32::INFINITY),
        );
    });
}

impl App {
    pub(crate) fn refresh_files(&mut self) {
        match store::list(&self.store.files) {
            Ok(files) => self.files = files,
            Err(e) => self.error = e,
        }
    }
    pub(super) fn import(&mut self, attach: bool) {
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
    pub(super) fn preview_file(&mut self, name: String) {
        match store::read(&self.store.files, &name) {
            Ok(s) => self.dialog = Some(Dialog::Preview(name, s)),
            Err(e) => self.error = e,
        }
    }

    pub(super) fn files_page(&mut self, ui: &mut Ui) {
        page(
            ui,
            "files",
            "Shared workspace",
            "Bots share these files. Import UTF-8 text up to 256 KiB.",
            |ui| {
                let pal = pal(ui);
                ui.horizontal(|ui| {
                    if button(ui, "Open folder", Kind::Secondary).clicked() {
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
                    if button(ui, "Refresh", Kind::Ghost).clicked() {
                        self.refresh_files();
                    }
                });
                ui.add_space(8.);
                if self.files.is_empty() {
                    card(ui, |ui| {
                        ui.label(Text::new("Import a file to get started.").color(pal.sec));
                    });
                }
                for i in 0..self.files.len() {
                    let name = self.files[i].clone();
                    card(ui, |ui| {
                        ui.horizontal(|ui| {
                            disc(ui, Glyph::Folder);
                            ui.label(Text::new(compact(&name, 34)).color(pal.text))
                                .on_hover_text(&name);
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if button(ui, "Use in chat", Kind::Secondary).clicked() {
                                    self.reference(&name);
                                }
                                if button(ui, "Preview", Kind::Ghost).clicked() {
                                    self.preview_file(name.clone());
                                }
                            });
                        });
                    });
                }
            },
        );
    }

    pub(super) fn connections_page(&mut self, ui: &mut Ui) {
        page(
            ui,
            "plugins",
            "Tools for your bots",
            "Give your bots external tools. Each request pauses in the chat for your review. Account credentials stay in the provider’s own client.",
            |ui| {
                let pal = pal(ui);
                let mut changed = false;
                let mut example = None;
                let c = &mut self.state.connections;
                for (title, enabled, detail, draft) in [
                    ("Browser", &mut c.browser, "Open pages, read text, fill fields and follow links in a temporary Chromium profile. Requires Chrome, Chromium or Edge.", "/browse https://example.org Summarize this page."),
                    ("GitHub", &mut c.github, "Read issues, pull requests and commits. Sign in with gh auth login.", "/github reterret/llm-maxxer commits Summarize the changes."),
                    ("GitLab", &mut c.gitlab, "Read issues, merge requests and commits on GitLab.com. Sign in with glab auth login.", "/gitlab gitlab-org/gitlab issues Group by topic."),
                    ("Cloud computers", &mut c.cloud, "Create, list and stop GitHub Codespaces. Run Git status, list files, or run Cargo checks and tests. Requires gh with Codespaces access. Compute and storage can cost money.", "/spaces Show each repository and running state."),
                ] {
                    card(ui, |ui| {
                        ui.horizontal(|ui| {
                            disc(ui, Glyph::Plug);
                            ui.label(Text::new(title).font(semibold(15.)).color(pal.text));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                changed |= toggle(ui, enabled, title).changed();
                                if *enabled && button(ui, "Try in chat", Kind::Ghost).clicked() {
                                    example = Some(draft);
                                }
                            });
                        });
                        ui.label(Text::new(detail).font(body_font(13.)).color(pal.sec));
                    });
                }
                if changed {
                    self.save();
                }
                if let Some(draft) = example {
                    self.select(self.selected, None);
                    self.drafts.insert(None, draft.to_string());
                }
            },
        );
    }

    pub(super) fn routines(&mut self, ui: &mut Ui) {
        page(
            ui,
            "routines",
            "Recurring tasks",
            "Keep both apps open. Each run creates a conversation with tools on.",
            |ui| {
                let pal = pal(ui);
                if self.state.routines.is_empty() {
                    card(ui, |ui| {
                        ui.label(
                            Text::new("No routines yet")
                                .font(semibold(14.))
                                .color(pal.text),
                        );
                        ui.label(Text::new("Try a daily summary of your notes.").color(pal.sec));
                    });
                }
                for i in 0..self.state.routines.len() {
                    let mut r = self.state.routines[i].clone();
                    card(ui, |ui| {
                        ui.horizontal(|ui| {
                            avatar_widget(ui, 15., r.bot, Mood::Idle);
                            let when = if !r.enabled {
                                "Paused".into()
                            } else if r.next <= now() {
                                "Due".into()
                            } else {
                                format!("Next in {} min", r.next.saturating_sub(now()).div_ceil(60))
                            };
                            let detail = format!(
                                "{} · {} · {when}",
                                self.state.bots[r.bot].name,
                                every(r.minutes)
                            );
                            ui.label(Text::new(detail).font(body_font(12.5)).color(pal.dim));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let mut on = r.enabled;
                                if toggle(ui, &mut on, "Enabled").changed() {
                                    r.enabled = on;
                                    r.advance(now());
                                    self.state.routines[i] = r.clone();
                                    self.save();
                                }
                            });
                        });
                        ui.label(Text::new(&r.prompt).font(semibold(14.5)).color(pal.text));
                        ui.horizontal(|ui| {
                            if button(ui, "Run now", Kind::Secondary).clicked() {
                                let id = self.state.create(r.bot, &r.prompt, true);
                                self.queue.push_back(id);
                                self.select(r.bot, Some(id));
                                self.save();
                            }
                            if button(ui, "Edit", Kind::Ghost).clicked() {
                                self.dialog = Some(Dialog::Routine(Some(i), r));
                            }
                        });
                    });
                }
            },
        );
    }

    pub(super) fn modal(&mut self, ctx: &Context) {
        let Some(mut dialog) = self.dialog.take() else {
            return;
        };
        let mut close = false;
        let pal = if ctx.style().visuals.dark_mode {
            &DARK
        } else {
            &LIGHT
        };
        let frame = Frame::new()
            .fill(pal.sheet)
            .stroke(Stroke::new(1.0_f32, pal.line))
            .shadow(shadow(70))
            .corner_radius(20)
            .inner_margin(22);
        let response = egui::Modal::new(Id::new("details"))
            .frame(frame)
            .show(ctx, |ui| {
                ui.set_width(430.);
                ui.spacing_mut().item_spacing.y = 8.;
                let title = match &dialog {
                    Dialog::Bot(None, _) => "New bot",
                    Dialog::Bot(..) => "Edit bot",
                    Dialog::Routine(None, _) => "New routine",
                    Dialog::Routine(..) => "Edit routine",
                    Dialog::Port(_) => "Settings",
                    Dialog::Delete(_) => "Delete this conversation?",
                    Dialog::Preview(name, _) => name.as_str(),
                };
                ui.label(Text::new(title).font(semibold(19.)).color(pal.text));
                ui.add_space(3.);
                let mut valid = true;
                match &mut dialog {
                    Dialog::Bot(idx, b) => {
                        ui.vertical_centered(|ui| {
                            let i = idx.unwrap_or(self.state.bots.len());
                            avatar_widget(ui, 26., i, Mood::Idle);
                        });
                        caption(ui, "Name");
                        field(ui, &mut b.name, 18);
                        caption(ui, "Role");
                        field(ui, &mut b.role, 28);
                        caption(ui, "Instructions and persistent notes");
                        area(ui, &mut b.instructions, 5, 150.);
                        valid = !b.name.trim().is_empty()
                            && !b.role.trim().is_empty()
                            && !self.state.bots.iter().enumerate().any(|(i, other)| {
                                Some(i) != *idx && other.name.eq_ignore_ascii_case(b.name.trim())
                            });
                        if !valid {
                            ui.label(Text::new("Enter a unique name and a role.").color(pal.dim));
                        }
                    }
                    Dialog::Routine(idx, r) => {
                        caption(ui, "Bot");
                        egui::ComboBox::from_id_salt("r_bot")
                            .selected_text(&self.state.bots[r.bot].name)
                            .show_ui(ui, |ui| {
                                for (i, b) in self.state.bots.iter().enumerate() {
                                    ui.selectable_value(&mut r.bot, i, &b.name);
                                }
                            });
                        caption(ui, "Task");
                        area(ui, &mut r.prompt, 4, 135.);
                        ui.horizontal(|ui| {
                            caption(ui, "Repeat every");
                            ui.add(
                                egui::DragValue::new(&mut r.minutes)
                                    .range(1..=525600)
                                    .suffix(" min"),
                            );
                            for (label, minutes) in
                                [("Hourly", 60), ("Daily", 1440), ("Weekly", 10080)]
                            {
                                if ui.selectable_label(r.minutes == minutes, label).clicked() {
                                    r.minutes = minutes;
                                }
                            }
                        });
                        ui.label(
                            Text::new(
                                "Saving restarts the interval. Use Run now for an immediate result.",
                            )
                            .font(body_font(12.))
                            .color(pal.dim),
                        );
                        valid = !r.prompt.trim().is_empty();
                        if let Some(i) = idx {
                            if button(ui, "Remove routine", Kind::Ghost).clicked() {
                                self.state.routines.remove(*i);
                                self.save();
                                close = true;
                            }
                        }
                    }
                    Dialog::Port(port) => {
                        caption(ui, "Appearance");
                        ui.horizontal(|ui| {
                            for (label, dark) in [("Light", false), ("Dark", true)] {
                                let kind = if self.state.dark == dark {
                                    Kind::Primary
                                } else {
                                    Kind::Secondary
                                };
                                if button(ui, label, kind).clicked() && self.state.dark != dark {
                                    self.state.dark = dark;
                                    apply_style(ui.ctx(), dark);
                                    self.save();
                                }
                            }
                        });
                        ui.add_space(4.);
                        caption(ui, "LLM Maxxer connection");
                        ui.label(
                            Text::new("Start the API server in LLM Maxxer.").color(pal.sec),
                        );
                        ui.horizontal(|ui| {
                            ui.label(Text::new("127.0.0.1").color(pal.text));
                            ui.add(egui::DragValue::new(port).range(1..=65535));
                        });
                        match &self.status {
                            Ok(model) => {
                                ui.colored_label(pal.good, model);
                            }
                            Err(e) => {
                                ui.colored_label(pal.warn, e);
                            }
                        }
                        valid = self.running.is_none() && self.queue.is_empty()
                            || *port == self.state.port;
                        if !valid {
                            ui.label("Stop active and queued tasks before changing ports.");
                        }
                    }
                    Dialog::Delete(id) => {
                        ui.label(Text::new(&self.state.task(*id).title).color(pal.text));
                        ui.label(
                            Text::new("The conversation will be removed. Files are kept.")
                                .color(pal.sec),
                        );
                    }
                    Dialog::Preview(_, s) => {
                        ScrollArea::vertical().max_height(340.).show(ui, |ui| {
                            ui.label(Text::new(s.as_str()).monospace().color(pal.text));
                        });
                    }
                }
                ui.add_space(6.);
                ui.allocate_ui_with_layout(
                    vec2(ui.available_width(), 32.),
                    Layout::right_to_left(Align::Center),
                    |ui| {
                        let confirm = match &dialog {
                            Dialog::Delete(_) => "Delete",
                            Dialog::Preview(..) => "Use in chat",
                            Dialog::Port(_) => "Reconnect",
                            _ => "Save",
                        };
                        if ui
                            .add_enabled_ui(valid, |ui| button(ui, confirm, Kind::Primary))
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
                                    self.select(self.selected, self.latest(self.selected));
                                }
                                Dialog::Preview(name, _) => self.reference(name),
                            }
                            self.save();
                            close = true;
                        }
                        if button(ui, "Cancel", Kind::Ghost).clicked() {
                            close = true;
                        }
                    },
                );
            });
        if !close && !response.should_close() {
            self.dialog = Some(dialog);
        }
    }
}
