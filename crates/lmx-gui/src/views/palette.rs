//! Ctrl+K: every action, model and chat in one searchable list.

use super::*;
use crate::worker::WorkerCmd;
use crate::{LmxApp, Tab};
use eframe::egui::{Align2, CornerRadius, Margin, Pos2, Rect, Sense, Stroke};
use lmx_core::planner::format_bytes;
use std::path::PathBuf;

enum Cmd {
    NewChat,
    OpenFile,
    Go(Tab),
    Inspector,
    Canvas,
    ChatList,
    Unload,
    Load(PathBuf),
    OpenChat(String),
}

struct Entry {
    group: &'static str,
    icon: Icon,
    label: String,
    hint: String,
    cmd: Cmd,
}

/// Every word of the query appears somewhere in the text.
fn matches(text: &str, query: &str) -> bool {
    let text = text.to_lowercase();
    query.to_lowercase().split_whitespace().all(|w| text.contains(w))
}

impl LmxApp {
    fn palette_entries(&self) -> Vec<Entry> {
        let mut out = Vec::new();
        let mut add = |group, icon, label: String, hint: String, cmd| out.push(Entry { group, icon, label, hint, cmd });
        let idle = !self.generating && !self.loading;
        if !self.generating {
            add("Actions", Icon::Plus, "New chat".into(), "Ctrl N".into(), Cmd::NewChat);
        }
        if idle {
            add("Actions", Icon::Folder, "Open GGUF file…".into(), String::new(), Cmd::OpenFile);
        }
        add("Actions", Icon::Panel, "Toggle inspector".into(), "Ctrl I".into(), Cmd::Inspector);
        add("Actions", Icon::Code, "Toggle canvas".into(), "Ctrl J".into(), Cmd::Canvas);
        add("Actions", Icon::Chat, "Toggle chat list".into(), "Ctrl B".into(), Cmd::ChatList);
        if idle && self.loaded.is_some() {
            add("Actions", Icon::Close, "Unload model".into(), String::new(), Cmd::Unload);
        }
        for (icon, label, hint, tab) in [
            (Icon::Chat, "Go to Chat", "Ctrl 1", Tab::Chat),
            (Icon::Models, "Go to Models", "Ctrl 2", Tab::Models),
            (Icon::Server, "Go to API server", "Ctrl 3", Tab::Server),
            (Icon::Diag, "Go to Diagnostics", "Ctrl 4", Tab::Diagnostics),
        ] {
            add("Go to", icon, label.into(), hint.into(), Cmd::Go(tab));
        }
        if idle {
            for m in &self.discovered {
                add("Load model", Icon::Bolt, m.display_name.clone(), format_bytes(m.size_bytes), Cmd::Load(m.path.clone()));
            }
        }
        if !self.generating {
            for c in self.saved_chats.iter().take(50) {
                add("Chats", Icon::Chat, c.title.clone(), String::new(), Cmd::OpenChat(c.id.clone()));
            }
        }
        out
    }

    pub(crate) fn ui_palette(&mut self, ctx: &egui::Context) {
        let Some(mut palette) = self.palette.take() else { return };
        let (up, down, enter) = ctx.input_mut(|i| {
            let mut key = |k| i.consume_key(egui::Modifiers::NONE, k);
            (key(egui::Key::ArrowUp), key(egui::Key::ArrowDown), key(egui::Key::Enter))
        });
        let mut entries = self.palette_entries();
        entries.retain(|e| matches(&format!("{} {}", e.group, e.label), &palette.query));
        let last = entries.len().saturating_sub(1);
        if up {
            palette.selected = palette.selected.saturating_sub(1);
        }
        if down {
            palette.selected += 1;
        }
        palette.selected = palette.selected.min(last);

        let id = egui::Id::new("command_palette");
        let width = (ctx.screen_rect().width() - 80.0).min(560.0);
        let mut chosen = enter.then_some(palette.selected);
        let modal = egui::Modal::new(id)
            .area(egui::Modal::default_area(id).anchor(Align2::CENTER_TOP, [0.0, 84.0]))
            .backdrop_color(Color32::from_black_alpha(140))
            .frame(
                egui::Frame::new()
                    .fill(SURFACE)
                    .stroke(Stroke::new(1.0_f32, BORDER_HI))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::same(10))
                    .shadow(egui::Shadow { offset: [0, 16], blur: 48, spread: 0, color: Color32::from_black_alpha(160) }),
            )
            .show(ctx, |ui| {
                ui.set_width(width);
                let field = search_field(ui, &mut palette.query, "Search actions, models and chats", id.with("query"));
                field.request_focus();
                if field.changed() {
                    palette.selected = 0;
                }
                ui.add_space(6.0);
                egui::ScrollArea::vertical().max_height(360.0).min_scrolled_height(360.0).show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    if entries.is_empty() {
                        ui.add_space(14.0);
                        ui.vertical_centered(|ui| ui.label(RichText::new("No matches").color(TEXT_DIM)));
                        ui.add_space(14.0);
                    }
                    let mut group = "";
                    for (i, e) in entries.iter().enumerate() {
                        if e.group != group {
                            group = e.group;
                            ui.add_space(6.0);
                            section_title(ui, group);
                            ui.add_space(3.0);
                        }
                        let on = i == palette.selected;
                        let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 34.0), Sense::click());
                        if resp.hovered() && ui.input(|i| i.pointer.delta() != Vec2::ZERO) {
                            palette.selected = i;
                        }
                        if on && (up || down) {
                            ui.scroll_to_rect(rect, None);
                        }
                        let p = ui.painter();
                        if on {
                            p.rect_filled(rect, CornerRadius::same(8), ACCENT_SOFT);
                        }
                        let y = rect.center().y;
                        let icon = Rect::from_center_size(Pos2::new(rect.min.x + 18.0, y), Vec2::splat(15.0));
                        paint_icon(p, icon, e.icon, if on { ACCENT } else { TEXT_SEC });
                        truncated(p, Pos2::new(rect.min.x + 36.0, y), &e.label, body_font(13.5), TEXT, rect.width() - 150.0);
                        p.text(Pos2::new(rect.max.x - 10.0, y), Align2::RIGHT_CENTER, &e.hint, mono_font(11.0), TEXT_DIM);
                        if resp.clicked() {
                            chosen = Some(i);
                        }
                    }
                });
            });

        if let Some(entry) = chosen.and_then(|i| (i < entries.len()).then(|| entries.swap_remove(i))) {
            self.run_palette_command(ctx, entry.cmd);
        } else if !modal.should_close() {
            self.palette = Some(palette);
        }
    }

    fn run_palette_command(&mut self, ctx: &egui::Context, cmd: Cmd) {
        match cmd {
            Cmd::NewChat => {
                self.tab = Tab::Chat;
                self.new_chat_focused(ctx);
            }
            Cmd::OpenFile => {
                if let Some(path) = self.browse_gguf() {
                    self.load_model(path);
                }
            }
            Cmd::Go(tab) => self.tab = tab,
            Cmd::Inspector => self.toggle_inspector(ctx),
            Cmd::Canvas => {
                self.tab = Tab::Chat;
                self.toggle_canvas();
            }
            Cmd::ChatList => {
                self.tab = Tab::Chat;
                self.show_chats = !self.show_chats;
            }
            Cmd::Unload => self.worker.send(WorkerCmd::UnloadModel),
            Cmd::Load(path) => {
                self.tab = Tab::Chat;
                self.load_model(path);
            }
            Cmd::OpenChat(id) => {
                self.tab = Tab::Chat;
                self.open_saved_chat(&id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn palette_query_needs_every_word() {
        assert!(super::matches("Load model Muse Glimmer 30B", "muse load"));
        assert!(super::matches("Actions New chat", ""));
        assert!(!super::matches("Go to Models", "muse"));
    }
}
