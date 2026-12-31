use super::*;
use crate::storage::{format_relative_time, now_unix_secs};
use crate::{truncate_chars, LmxApp, SidebarList, Tab};
use eframe::egui::{CornerRadius, Margin, Pos2, Rect, Sense, Stroke};
use lmx_core::planner::format_bytes;

const ROW_H: f32 = 48.0;
/// Room kept below the lists for the memory bars.
const FOOTER_H: f32 = 62.0;
const FOOTER_LOADED_H: f32 = 148.0;

enum Action {
    Open(String),
    Delete(String),
    StartRename(String, String),
    CommitRename,
    CancelRename,
}

impl LmxApp {
    pub(crate) fn ui_sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("lmx_sidebar")
            .resizable(false)
            .exact_width(244.0)
            .frame(egui::Frame::new().fill(SIDEBAR_BG).inner_margin(Margin { left: 14, right: 14, top: 16, bottom: 14 }))
            .show(ctx, |ui| {
                bar(ui, 34.0, |ui| {
                    ui.add_space(5.0);
                    draw_logo(ui, 31.0);
                    ui.label(RichText::new("LLM Maxxer").font(semibold(18.0)).color(TEXT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add_space(4.0);
                        ui.label(RichText::new(concat!("v", env!("CARGO_PKG_VERSION"))).font(mono_font(11.0)).color(TEXT_DIM));
                    });
                });
                ui.add_space(14.0);
                if new_chat_button(ui, !self.generating).clicked() {
                    self.start_new_chat();
                    ctx.memory_mut(|m| m.request_focus(egui::Id::new("main_composer")));
                }
                ui.add_space(14.0);
                ui.spacing_mut().item_spacing.y = 3.0;
                for (icon, label, tab) in [
                    (Icon::Chat, "Chat", Tab::Chat),
                    (Icon::Models, "Models", Tab::Models),
                    (Icon::Server, "API Server", Tab::Server),
                    (Icon::Diag, "Diagnostics", Tab::Diagnostics),
                ] {
                    if nav_row(ui, icon, label, self.tab == tab).clicked() {
                        self.tab = tab;
                    }
                }
                ui.add_space(14.0);
                ui.separator();
                ui.add_space(10.0);
                self.ui_list_switch(ui);
                ui.add_space(10.0);
                let footer_h = if self.loaded.is_some() { FOOTER_LOADED_H } else { FOOTER_H };
                let list_h = (ui.available_height() - footer_h).max(60.0);
                ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), list_h), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                    ui.set_min_height(list_h);
                    match self.sidebar_list {
                        SidebarList::Chats => self.ui_chat_list(ui),
                        SidebarList::Models => self.ui_model_shortcuts(ui),
                    }
                });
                self.ui_memory_footer(ui);
            });
    }

    fn ui_list_switch(&mut self, ui: &mut egui::Ui) {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 26.0), Sense::hover());
        let mut x = rect.min.x + 2.0;
        for (list, label, count) in [
            (SidebarList::Chats, "Chats", self.saved_chats.len()),
            (SidebarList::Models, "Models", self.discovered.len()),
        ] {
            let on = self.sidebar_list == list;
            let name = ui.painter().layout_no_wrap(label.into(), semibold(13.5), TEXT);
            let num = ui.painter().layout_no_wrap(count.to_string(), body_font(11.5), TEXT_DIM);
            let w = name.size().x + 6.0 + num.size().x;
            let r = Rect::from_min_size(Pos2::new(x, rect.min.y), Vec2::new(w, rect.height()));
            let resp = ui.interact(r, ui.id().with(label), Sense::click());
            let color = if on || resp.hovered() { TEXT } else { TEXT_DIM };
            let p = ui.painter();
            p.galley_with_override_text_color(Pos2::new(x, r.center().y - name.size().y * 0.5 - 1.0), name.clone(), color);
            p.galley(Pos2::new(x + name.size().x + 6.0, r.center().y - num.size().y * 0.5), num, TEXT_DIM);
            if on {
                p.hline(x..=x + name.size().x, r.max.y - 1.0, Stroke::new(2.0_f32, ACCENT));
            }
            if resp.clicked() {
                self.sidebar_list = list;
            }
            x += w + 18.0;
        }
        if self.sidebar_list == SidebarList::Models {
            let r = Rect::from_center_size(Pos2::new(rect.max.x - 11.0, rect.center().y), Vec2::splat(20.0));
            if self.scanning {
                ui.put(r, |ui: &mut egui::Ui| {
                    ui.horizontal(|ui| spinner(ui, 13.0, TEXT_DIM)).response
                });
            } else {
                let b = ui.interact(r, ui.id().with("rescan"), Sense::click()).on_hover_text("Look for models again");
                paint_icon(ui.painter(), r.shrink(2.0), Icon::Refresh, if b.hovered() { TEXT } else { TEXT_DIM });
                if b.clicked() {
                    self.start_scan(ui.ctx());
                }
            }
        }
    }

    fn ui_model_shortcuts(&mut self, ui: &mut egui::Ui) {
        if self.discovered.is_empty() {
            let msg = if self.scanning { "Looking for models…" } else { "No models found yet.\nClick Open GGUF to add one." };
            ui.label(RichText::new(msg).font(body_font(12.0)).color(TEXT_DIM));
            return;
        }
        let mut pick = None;
        egui::ScrollArea::vertical().id_salt("sb_models").auto_shrink([false, false]).show_rows(ui, ROW_H, self.discovered.len(), |ui, range| {
            for m in &self.discovered[range] {
                let loaded = self.loaded.as_ref().is_some_and(|l| l.path == m.path);
                let selected = self.selected_path.as_ref() == Some(&m.path);
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), ROW_H), Sense::click());
                let sub = format!("{} · {}", format_bytes(m.size_bytes), m.source);
                two_line_row(ui, rect, &truncate_chars(&m.display_name, 27), &sub, loaded, selected || resp.hovered());
                if resp.on_hover_text(&m.display_name).clicked() {
                    pick = Some(m.path.clone());
                }
            }
        });
        if let Some(path) = pick {
            self.inspect_path(path);
            self.tab = Tab::Models;
        }
    }

    fn ui_memory_footer(&mut self, ui: &mut egui::Ui) {
        if self.rss_sampled.elapsed().as_millis() > 500 {
            self.rss_mb = lmx_core::planner::try_current_rss_bytes().ok().map(|bytes| bytes as f64 / (1024.0 * 1024.0));
            self.rss_sampled = std::time::Instant::now();
        }
        ui.separator();
        ui.add_space(9.0);
        ui.spacing_mut().item_spacing.y = 5.0;
        let cap = self.ram_cap_mb.max(1) as f64;
        if let Some(rss_mb) = self.rss_mb {
            let over = rss_mb > cap * 1.05;
            draw_progress_bar(ui, "Host RAM", &format!("{rss_mb:.0} / {cap:.0} MiB"), (rss_mb / cap) as f32, if over { RUST } else { CYAN });
        } else {
            ui.label(RichText::new("Host RAM: unavailable").font(body_font(11.5)).color(RUST));
        }
        let Some(info) = &self.loaded else { return };
        ui.add_space(4.0);
        if let (Some(used_mb), Some(total_mb), Some(free_mb)) = (info.vram_used_mb, info.vram_total_mb, info.vram_free_mb) {
            let used = (used_mb / total_mb.max(1.0)) as f32;
            let value = format!("{:.1} / {:.1} GiB", used_mb / 1024.0, total_mb / 1024.0);
            draw_progress_bar(ui, "VRAM", &value, used, vram_color(free_mb, info.is_hybrid));
        } else {
            ui.label(RichText::new("VRAM: unavailable").font(body_font(11.5)).color(RUST));
        }
        ui.add_space(6.0);
        let idle = !self.generating && !self.loading;
        let w = ui.available_width();
        if ui.add_enabled_ui(idle, |ui| secondary_button(ui, "Unload model", w)).inner.clicked() {
            self.worker.send(crate::worker::WorkerCmd::UnloadModel);
        }
    }

    fn ui_chat_list(&mut self, ui: &mut egui::Ui) {
        if self.saved_chats.is_empty() {
            if ui.available_height() < 100.0 {
                ui.label(RichText::new("No conversations yet").font(body_font(12.0)).color(TEXT_DIM));
                return;
            }
            ui.vertical_centered(|ui| {
                ui.add_space(20.0);
                let (r, _) = ui.allocate_exact_size(Vec2::splat(23.0), Sense::hover());
                paint_icon(ui.painter(), r, Icon::Chat, TEXT_DIM);
                ui.add_space(5.0);
                ui.label(RichText::new("No conversations yet").font(semibold(13.0)).color(TEXT_SEC));
                ui.label(RichText::new("Chats are saved on this device.").font(body_font(12.0)).color(TEXT_DIM));
            });
            return;
        }

        let now = now_unix_secs();
        let mut action = None;
        egui::ScrollArea::vertical().id_salt("sb_chats").auto_shrink([false, false]).show_rows(ui, ROW_H, self.saved_chats.len(), |ui, range| {
            for i in range {
                let c = &self.saved_chats[i];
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

                let active = self.tab == Tab::Chat && self.active_chat_id.as_deref() == Some(c.id.as_str());
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), ROW_H), Sense::click());
                // The row stays "hovered" while the pointer is on one of its two icons.
                let hovered = ui.rect_contains_pointer(rect);
                let n = c.messages.len();
                let sub = format!("{n} message{} · {}", if n == 1 { "" } else { "s" }, format_relative_time(c.updated_at, now));
                two_line_row(ui, rect, &truncate_chars(&c.title, if hovered { 20 } else { 27 }), &sub, active, hovered);
                if hovered {
                    for (k, icon, tip) in [(0, Icon::Trash, "Delete"), (1, Icon::Edit, "Rename")] {
                        let r = Rect::from_center_size(Pos2::new(rect.max.x - 15.0 - 22.0 * k as f32, rect.center().y), Vec2::splat(20.0));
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
                resp.on_hover_text(&c.title);
            }
        });

        match action {
            Some(Action::Open(id)) => {
                if self.active_chat_id.as_deref() == Some(id.as_str()) || self.generating {
                    self.tab = Tab::Chat;
                } else {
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

/// Title over a dim second line. The active row is teal with a soft teal fill.
fn two_line_row(ui: &egui::Ui, rect: Rect, title: &str, sub: &str, active: bool, hot: bool) {
    let p = ui.painter();
    if active || hot {
        p.rect_filled(rect, CornerRadius::same(8), if active { ACCENT_SOFT } else { SURFACE });
    }
    let x = rect.min.x + 10.0;
    p.text(Pos2::new(x, rect.min.y + 16.0), egui::Align2::LEFT_CENTER, title, semibold(13.0), if active { ACCENT } else { TEXT });
    p.text(Pos2::new(x, rect.min.y + 34.0), egui::Align2::LEFT_CENTER, sub, body_font(11.0), TEXT_DIM);
}

fn new_chat_button(ui: &mut egui::Ui, enabled: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 39.0), if enabled { Sense::click() } else { Sense::hover() });
    let bg = if resp.hovered() { Color32::from_rgb(133, 237, 213) } else { ACCENT };
    let fg = if enabled { ACCENT_INK } else { TEXT_DIM };
    let p = ui.painter();
    p.rect_filled(rect, 8, if enabled { bg } else { SURFACE_HI });
    let c = Pos2::new(rect.left() + 21.0, rect.center().y);
    paint_icon(p, Rect::from_center_size(c, Vec2::splat(18.0)), Icon::Plus, fg);
    p.text(c + Vec2::X * 20.0, egui::Align2::LEFT_CENTER, "New chat", semibold(14.0), fg);
    let shortcut = if cfg!(target_os = "macos") { "Cmd N" } else { "Ctrl N" };
    p.text(Pos2::new(rect.right() - 13.0, c.y), egui::Align2::RIGHT_CENTER, shortcut, body_font(12.0), fg);
    if enabled { resp.on_hover_cursor(egui::CursorIcon::PointingHand) } else { resp }
}
