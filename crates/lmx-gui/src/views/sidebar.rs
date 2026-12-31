//! The icon rail and, on the chat page, the searchable conversation list.

use super::*;
use crate::storage::{format_relative_time, now_unix_secs};
use crate::{LmxApp, Palette, Tab};
use eframe::egui::{CornerRadius, Margin, Pos2, Rect, Sense};

const ROW_H: f32 = 34.0;

enum Action {
    Open(String),
    Delete(String),
    StartRename(String, String),
    CommitRename,
    CancelRename,
}

impl LmxApp {
    pub(crate) fn ui_sidebar(&mut self, ctx: &egui::Context) {
        self.ui_rail(ctx);
        if self.tab == Tab::Chat && self.show_chats {
            self.ui_chats_panel(ctx);
        }
    }

    fn ui_rail(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("lmx_rail")
            .resizable(false)
            .exact_width(56.0)
            .frame(egui::Frame::new().fill(SIDEBAR_BG).inner_margin(Margin { left: 0, right: 0, top: 12, bottom: 10 }))
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                ui.vertical_centered(|ui| {
                    draw_logo(ui, 28.0).on_hover_text(concat!("LLM Maxxer ", env!("CARGO_PKG_VERSION")));
                });
                ui.add_space(14.0);
                for (icon, tab, tip) in [
                    (Icon::Chat, Tab::Chat, "Chat  (Ctrl+1)"),
                    (Icon::Models, Tab::Models, "Models  (Ctrl+2)"),
                    (Icon::Server, Tab::Server, "API server  (Ctrl+3)"),
                    (Icon::Diag, Tab::Diagnostics, "Diagnostics  (Ctrl+4)"),
                ] {
                    if rail_button(ui, icon, self.tab == tab, tip).clicked() {
                        self.tab = tab;
                    }
                }
                ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                    if rail_button(ui, Icon::Search, false, "Command palette  (Ctrl+K)").clicked() {
                        self.palette = Some(Palette::default());
                    }
                });
            });
    }

    fn ui_chats_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("lmx_chats")
            .resizable(false)
            .exact_width(if ctx.screen_rect().width() < 1100.0 { 200.0 } else { 244.0 })
            .frame(egui::Frame::new().fill(SIDEBAR_BG).inner_margin(Margin { left: 10, right: 10, top: 12, bottom: 8 }))
            .show(ctx, |ui| {
                bar(ui, 28.0, |ui| {
                    ui.add_space(4.0);
                    ui.label(RichText::new("Chats").font(semibold(15.0)).color(TEXT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        if icon_button(ui, Icon::Panel, 28.0, false).on_hover_text("Hide chat list  (Ctrl+B)").clicked() {
                            self.show_chats = false;
                        }
                        let new = ui.add_enabled_ui(!self.generating, |ui| icon_button(ui, Icon::Plus, 28.0, false)).inner;
                        if new.on_hover_text("New chat  (Ctrl+N)").clicked() {
                            self.new_chat_focused(ctx);
                        }
                    });
                });
                ui.add_space(8.0);
                search_field(ui, &mut self.chat_filter, "Search chats", egui::Id::new("chat_filter"));
                ui.add_space(8.0);
                self.ui_chat_list(ui);
            });
    }

    fn ui_chat_list(&mut self, ui: &mut egui::Ui) {
        let needle = self.chat_filter.trim().to_lowercase();
        let shown: Vec<usize> = (0..self.saved_chats.len())
            .filter(|&i| needle.is_empty() || self.saved_chats[i].title.to_lowercase().contains(&needle))
            .collect();
        if shown.is_empty() {
            ui.vertical_centered(|ui| {
                ui.add_space(28.0);
                let (title, detail) = if needle.is_empty() {
                    ("No conversations yet", "Chats stay on this device.")
                } else {
                    ("No matching chats", "Try a different word.")
                };
                ui.label(RichText::new(title).font(semibold(13.0)).color(TEXT_SEC));
                ui.label(RichText::new(detail).font(body_font(12.0)).color(TEXT_DIM));
            });
            return;
        }

        let now = now_unix_secs();
        let mut action = None;
        egui::ScrollArea::vertical().id_salt("sb_chats").auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            let mut group = "";
            for i in shown {
                let c = &self.saved_chats[i];
                let age = now.saturating_sub(c.updated_at);
                let label = if age < 86_400 { "Recent" } else if age < 7 * 86_400 { "This week" } else { "Earlier" };
                if label != group {
                    group = label;
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.add_space(8.0);
                        section_title(ui, group);
                    });
                    ui.add_space(2.0);
                }
                if self.renaming_chat_id.as_deref() == Some(c.id.as_str()) {
                    let te = ui.add_sized(
                        [ui.available_width(), ROW_H],
                        egui::TextEdit::singleline(&mut self.rename_buf)
                            .font(body_font(13.0))
                            .vertical_align(egui::Align::Center)
                            .margin(Margin::symmetric(8, 4)),
                    );
                    te.request_focus();
                    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        action = Some(Action::CancelRename);
                    } else if ui.input(|i| i.key_pressed(egui::Key::Enter)) || te.clicked_elsewhere() {
                        action = Some(Action::CommitRename);
                    }
                    continue;
                }

                let active = self.active_chat_id.as_deref() == Some(c.id.as_str());
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), ROW_H), Sense::click());
                if !ui.is_rect_visible(rect) {
                    continue;
                }
                // The row stays "hovered" while the pointer is on one of its two icons.
                let hovered = ui.rect_contains_pointer(rect);
                if active || hovered {
                    ui.painter().rect_filled(rect, CornerRadius::same(8), if active { ACCENT_SOFT } else { SURFACE_HI });
                }
                let color = if active { ACCENT } else if hovered { TEXT } else { TEXT_SEC };
                let font = if active { semibold(13.0) } else { body_font(13.0) };
                let room = rect.width() - if hovered { 60.0 } else { 18.0 };
                truncated(ui.painter(), Pos2::new(rect.min.x + 9.0, rect.center().y), &c.title, font, color, room);
                if hovered {
                    for (k, icon, tip) in [(0, Icon::Trash, "Delete"), (1, Icon::Edit, "Rename")] {
                        let r = Rect::from_center_size(Pos2::new(rect.max.x - 14.0 - 22.0 * k as f32, rect.center().y), Vec2::splat(20.0));
                        let b = ui.interact(r, resp.id.with(k), Sense::click()).on_hover_text(tip);
                        paint_icon(ui.painter(), r.shrink(3.5), icon, if b.hovered() { TEXT } else { TEXT_DIM });
                        if b.clicked() {
                            action = Some(if k == 0 {
                                Action::Delete(c.id.clone())
                            } else {
                                Action::StartRename(c.id.clone(), c.title.clone())
                            });
                        }
                    }
                }
                if resp.clicked() && action.is_none() {
                    action = Some(Action::Open(c.id.clone()));
                }
                let n = c.messages.len();
                resp.on_hover_text(format!(
                    "{}\n{n} message{} · {}",
                    c.title,
                    if n == 1 { "" } else { "s" },
                    format_relative_time(c.updated_at, now)
                ));
            }
        });

        match action {
            Some(Action::Open(id)) => {
                if self.active_chat_id.as_deref() != Some(id.as_str()) && !self.generating {
                    self.open_saved_chat(&id);
                }
            }
            Some(Action::Delete(id)) => self.delete_saved_chat(&id),
            Some(Action::StartRename(id, title)) => {
                self.renaming_chat_id = Some(id);
                self.rename_buf = title;
            }
            Some(Action::CommitRename) => self.commit_rename(),
            Some(Action::CancelRename) => self.renaming_chat_id = None,
            None => {}
        }
    }
}
