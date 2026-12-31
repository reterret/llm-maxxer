use super::*;
use crate::code::{lang_accent, lang_display_name, line_numbers_text, CodeBlock};
use crate::markdown::{draw_block, Block, MsgView};
use crate::util::format_ctx;
use crate::truncate_chars;
use crate::{LmxApp, MsgRole, Tab};
use eframe::egui::text::LayoutJob;
use eframe::egui::{CornerRadius, Margin, Rect, Sense};
use lmx_core::planner::format_bytes;
use lmx_core::KvQuant;

/// Clicks collected while drawing messages, applied once the feed is done.
#[derive(Default)]
struct FeedActions {
    copy: Option<(String, String)>,
    canvas: Option<(usize, usize, CodeBlock)>,
}

impl LmxApp {
    pub(crate) fn ui_chat(&mut self, ui: &mut egui::Ui) {
        self.ui_notices(ui);
        if self.messages.is_empty() {
            self.ui_welcome(ui);
            return;
        }
        let mut actions = FeedActions::default();
        egui::ScrollArea::vertical()
            .id_salt(("chat_feed", self.active_chat_id.as_deref()))
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                column(ui, COLUMN, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    ui.add_space(12.0);
                    let width = ui.available_width();
                    for idx in 0..self.messages.len() {
                        // Taken out so drawing can borrow `self`; put back below.
                        let mut view = std::mem::take(&mut self.messages[idx].view);
                        let is_user = self.messages[idx].role == MsgRole::User;
                        view.update(&self.messages[idx].content, !is_user);

                        let top = ui.cursor().min;
                        let live = self.generating && idx + 1 == self.messages.len();
                        let off_screen = view
                            .size
                            .filter(|&(w, h)| w == width && !live && !ui.is_rect_visible(Rect::from_min_size(top, Vec2::new(w, h))));
                        if let Some((w, h)) = off_screen {
                            ui.allocate_space(Vec2::new(w, h));
                        } else {
                            let toggled = ui
                                .push_id(("msg", idx), |ui| {
                                    if is_user {
                                        self.ui_user_message(ui, idx, &view, &mut actions);
                                        false
                                    } else {
                                        self.ui_assistant_message(ui, idx, &view, live, &mut actions)
                                    }
                                })
                                .inner;
                            view.size = (!live && !toggled).then(|| (width, ui.cursor().min.y - top.y));
                        }
                        self.messages[idx].view = view;
                    }
                    ui.add_space(8.0);
                });
            });
        if let Some((tag, text)) = actions.copy {
            self.copy_with_feedback(ui.ctx(), tag, text);
        }
        if let Some((mi, bi, code)) = actions.canvas {
            self.open_in_canvas(mi, bi, code);
        }
    }

    fn ui_user_message(&self, ui: &mut egui::Ui, idx: usize, view: &MsgView, actions: &mut FeedActions) {
        let max_w = (ui.available_width() * 0.78).max(220.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
            egui::Frame::new()
                .fill(SURFACE_HI)
                .corner_radius(CornerRadius { nw: 16, ne: 16, sw: 16, se: 4 })
                .inner_margin(Margin::symmetric(16, 11))
                .show(ui, |ui| {
                    ui.set_max_width(max_w);
                    // Hug short messages instead of always filling the maximum width.
                    if let [Block::Text { job, .. }] = view.blocks.as_slice() {
                        ui.add(egui::Label::new(job.clone()).selectable(true).wrap());
                    } else {
                        ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                            self.ui_blocks(ui, idx, view, false, actions);
                        });
                    }
                });
        });
        ui.add_space(26.0);
    }

    /// Returns true when the message changed height because "Thinking" was opened or closed.
    fn ui_assistant_message(&mut self, ui: &mut egui::Ui, idx: usize, view: &MsgView, live: bool, actions: &mut FeedActions) -> bool {
        let mut toggled = false;
        let name = self.reply_author();
        let cancelled = self.messages[idx].cancelled;
        bar(ui, 22.0, |ui| {
            draw_logo(ui, 18.0);
            ui.label(RichText::new(truncate_chars(&name, 48)).font(semibold(13.5)).color(TEXT));
            if cancelled {
                pill(ui, "STOPPED", RUST, RUST_SOFT);
            }
        });
        ui.add_space(8.0);
        if !self.messages[idx].reasoning.is_empty() {
            let thinking = live && self.messages[idx].content.is_empty();
            let open = self.messages[idx].show_reasoning;
            let label = match (thinking, open) {
                (true, _) => "Thinking…",
                (false, true) => "Hide thinking",
                (false, false) => "Show thinking",
            };
            let link = ui.add(egui::Label::new(RichText::new(label).font(semibold(11.8)).color(VIOLET)).sense(Sense::click()));
            if link.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                self.messages[idx].show_reasoning = !open;
                toggled = true;
            }
            if open {
                ui.add_space(6.0);
                let r = ui
                    .horizontal(|ui| {
                        ui.add_space(14.0);
                        ui.vertical(|ui| {
                            let text = RichText::new(self.messages[idx].reasoning.trim()).font(body_font(13.0)).color(TEXT_SEC);
                            ui.add(egui::Label::new(text).selectable(true).wrap());
                        });
                    })
                    .response
                    .rect;
                ui.painter().vline(r.min.x + 2.0, r.y_range(), egui::Stroke::new(2.0_f32, Color32::from_rgb(76, 56, 118)));
            }
            ui.add_space(10.0);
        }

        if live && self.messages[idx].content.is_empty() && self.messages[idx].reasoning.is_empty() {
            ui.horizontal(|ui| {
                spinner(ui, 14.0, ACCENT);
                ui.label(RichText::new("Prefilling…").font(body_font(13.0)).color(TEXT_SEC));
            });
        }
        self.ui_blocks(ui, idx, view, live, actions);
        self.ui_reply_footer(ui, idx, live, actions);

        ui.add_space(22.0);
        toggled
    }

    /// The model that writes in this chat, for the header above each reply.
    fn reply_author(&self) -> String {
        let saved = self
            .active_chat_id
            .as_ref()
            .and_then(|id| self.saved_chats.iter().find(|c| &c.id == id))
            .map(|c| c.model_name.as_str())
            .filter(|n| !n.is_empty());
        saved.or(self.loaded.as_ref().map(|i| i.model_name.as_str())).unwrap_or("Assistant").to_string()
    }

    /// Speed and size of a reply, with its copy button.
    fn ui_reply_footer(&self, ui: &mut egui::Ui, idx: usize, live: bool, actions: &mut FeedActions) {
        let m = &self.messages[idx];
        if live && (self.live_tok_s <= 0.0) {
            return;
        }
        ui.add_space(2.0);
        bar(ui, 24.0, |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            if !live && !m.content.is_empty() {
                let tag = format!("msg-{idx}");
                let done = self.is_copied(&tag);
                if icon_button(ui, if done { Icon::Check } else { Icon::Copy }, 24.0, false).on_hover_text("Copy reply").clicked() {
                    actions.copy = Some((tag, m.content.clone()));
                }
            }
            let stats = if live {
                Some((self.live_tok_s as f64, self.live_tok_count))
            } else {
                m.stats.as_ref().map(|st| (st.decode_tok_s, st.generated_tokens))
            };
            if let Some((speed, tokens)) = stats {
                let text = format!("{speed:.1} tok/s  ·  {tokens} tokens");
                let color = if live { ACCENT } else { TEXT_DIM };
                ui.label(RichText::new(text).font(mono_font(10.8)).color(color));
            }
        });
    }

    fn ui_blocks(&self, ui: &mut egui::Ui, idx: usize, view: &MsgView, live: bool, actions: &mut FeedActions) {
        let mut code_idx = 0;
        for (k, block) in view.blocks.iter().enumerate() {
            if let Block::Code { code, job } = block {
                let tag = format!("code-{idx}-{code_idx}");
                let (copy, canvas) = code_card(ui, code, job, live && !code.closed, self.is_copied(&tag), &tag);
                if copy {
                    actions.copy = Some((tag, code.code.clone()));
                }
                if canvas {
                    actions.canvas = Some((idx, code_idx, code.clone()));
                }
                code_idx += 1;
            } else {
                draw_block(ui, block, ui.id().with(("table", k)));
            }
        }
    }

    /// Errors and the low-GPU-memory warning.
    fn ui_notices(&mut self, ui: &mut egui::Ui) {
        if let Some(err) = self.last_error.clone() {
            column(ui, COLUMN, |ui| {
                if notice(ui, &err, RED_SOFT, |_| {}) {
                    self.last_error = None;
                }
            });
        }

        let Some(info) = self.loaded.clone() else { return };
        let can_shrink = info.max_ctx > 512 || info.kv_quant == KvQuant::F16;
        let tight = info.vram_free_mb.is_some_and(|free| free < 250.0);
        let slow = self.live_stats.as_ref().is_some_and(|s| s.decode_tok_s > 0.0 && s.decode_tok_s < 18.0);
        if info.is_hybrid || !can_shrink || !(tight || slow) || self.dismissed_vram_warn_ctx == Some(info.max_ctx) {
            return;
        }
        let text = match info.vram_free_mb {
            Some(free) if free < 250.0 => format!("Only {free:.0} MB of GPU memory is free, which can slow replies down."),
            _ => "Replies are slow. Freeing GPU memory may help.".to_string(),
        };
        let mut reload = None;
        let busy = self.generating || self.loading;
        column(ui, COLUMN, |ui| {
            let dismissed = notice(ui, &text, RUST_SOFT, |ui| {
                if busy {
                    return;
                }
                if info.kv_quant != KvQuant::Q4_0 && ghost_button(ui, "Use Q4_0 KV").clicked() {
                    reload = Some((info.max_ctx, KvQuant::Q4_0));
                } else if info.max_ctx > 512 && ghost_button(ui, "Halve context").clicked() {
                    reload = Some(((info.max_ctx / 2).max(512), info.kv_quant));
                }
            });
            if dismissed {
                self.dismissed_vram_warn_ctx = Some(info.max_ctx);
            }
        });
        if let Some((ctx_len, kv)) = reload {
            self.max_ctx = ctx_len;
            self.kv_quant = kv;
            self.ctx_user_override = true;
            self.load_model(info.path);
        }
    }

    fn ui_welcome(&mut self, ui: &mut egui::Ui) {
        let height = ui.available_height();
        egui::ScrollArea::vertical().id_salt("welcome").auto_shrink([false, false]).show(ui, |ui| {
            column(ui, COLUMN, |ui| {
                let ready = self.loaded.is_some();
                let count = if ready { 3 } else { self.discovered.len().clamp(1, 5) };
                let room = height - 224.0 - count as f32 * 74.0;
                ui.add_space((room * 0.35).clamp(8.0, 92.0));
                welcome_heading(ui, ready);
                ui.add_space(18.0);
                if ready {
                    self.ui_suggested_prompts(ui);
                } else {
                    self.ui_quick_load(ui);
                }
                ui.add_space(16.0);
            });
        });
    }

    fn ui_suggested_prompts(&mut self, ui: &mut egui::Ui) {
        section_title(ui, "Try a prompt");
        ui.add_space(4.0);
        let prompts = [
            ("Explain", Icon::Models, "Explain how a mixture of experts chooses which experts to use."),
            ("Code", Icon::Code, "Write a Rust function to find duplicate files in a folder."),
            ("Plan", Icon::Edit, "Plan a weekend project I can build with a local language model."),
        ];
        let mut pick = None;
        if ui.available_width() >= 600.0 {
            ui.spacing_mut().item_spacing.x = 10.0;
            ui.columns(3, |cols| {
                for (col, (title, icon, prompt)) in cols.iter_mut().zip(prompts) {
                    if prompt_card(col, icon, title, prompt, !self.loading).clicked() {
                        pick = Some(prompt);
                    }
                }
            });
        } else {
            for (title, icon, prompt) in prompts {
                if launch_row(ui, icon, title, prompt, None, "Send", !self.loading).on_hover_text(prompt).clicked() {
                    pick = Some(prompt);
                }
            }
        }
        if let Some(prompt) = pick {
            self.submit_prompt(prompt.into());
        }
    }

    fn ui_quick_load(&mut self, ui: &mut egui::Ui) {
        bar(ui, 28.0, |ui| {
            section_title(ui, "Local models");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if text_button(ui, "View library", ACCENT).clicked() {
                    self.tab = Tab::Models;
                }
            });
        });
        if self.discovered.is_empty() {
            surface_card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.vertical_centered(|ui| {
                    ui.add_space(10.0);
                    if self.scanning {
                        spinner(ui, 18.0, ACCENT);
                        ui.label(RichText::new("Looking for local models…").color(TEXT_SEC));
                    } else {
                        ui.label(RichText::new("No GGUF files found").font(semibold(16.0)).color(TEXT));
                        if icon_action_button(ui, Icon::Folder, "Open GGUF", ACCENT, ACCENT_INK, 132.0).clicked() {
                            if let Some(path) = self.browse_gguf() {
                                self.load_model(path);
                            }
                        }
                    }
                    ui.add_space(10.0);
                });
            });
            return;
        }
        let mut load = None;
        for m in self.discovered.iter().take(5) {
            let auto = self.reports.get(&m.path).filter(|_| !self.ctx_user_override);
            let ctx_len = auto.map_or(self.max_ctx, |r| r.recommended_ctx_for(self.kv_quant));
            let tag = self.reports.get(&m.path).map(|r| fit_tag(self.tier_plan(r, ctx_len).full_vram()));
            let mut detail = format!("{}   ·   {} context", format_bytes(m.size_bytes), format_ctx(ctx_len));
            if ui.available_width() > 460.0 {
                detail.push_str(&format!("   ·   {}", m.source));
            }
            let pending = self.loading && self.selected_path.as_ref() == Some(&m.path);
            let action = if pending { "Loading…" } else { "Load" };
            if launch_row(ui, Icon::Models, &m.display_name, &detail, tag, action, !self.loading)
                .on_hover_text(m.path.display().to_string()).clicked() {
                load = Some(m.path.clone());
            }
        }
        if let Some(path) = load {
            self.load_model(path);
        }
    }

    pub(crate) fn ui_composer(&mut self, ctx: &egui::Context) {
        if self.tab != Tab::Chat {
            return;
        }
        egui::TopBottomPanel::bottom("lmx_composer")
            // The height on the very first frame; after that it follows the text.
            .default_height(136.0)
            .show_separator_line(false)
            .frame(egui::Frame::new().fill(CANVAS_BG).inner_margin(Margin { left: 24, right: 24, top: 8, bottom: 18 }))
            .show(ctx, |ui| {
                column(ui, COLUMN, |ui| {
                    let id = egui::Id::new("main_composer");
                    let hint = if self.loaded.is_some() { "Message your model…" } else { "Write a message…" };
                    let focused = ui.memory(|m| m.has_focus(id));
                    // Taken before the text box sees it, so Enter sends and Shift+Enter adds a line.
                    let mut submit =
                        focused && ui.input_mut(|i| !i.modifiers.shift && i.consume_key(egui::Modifiers::NONE, egui::Key::Enter));
                    egui::Frame::new()
                        .fill(SURFACE)
                        .stroke(egui::Stroke::new(1.0_f32, if focused { ACCENT_BORDER } else { BORDER_HI }))
                        .corner_radius(CornerRadius::same(16))
                        .inner_margin(Margin { left: 16, right: 11, top: 11, bottom: 10 })
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical().id_salt("composer_scroll").max_height(200.0).show(ui, |ui| {
                                ui.add(
                                    egui::TextEdit::multiline(&mut self.composer)
                                        .id(id)
                                        .frame(false)
                                        .font(body_font(15.5))
                                        .hint_text(RichText::new(hint).color(TEXT_DIM))
                                        .margin(Margin::ZERO)
                                        .desired_rows(2)
                                        .desired_width(f32::INFINITY),
                                );
                            });
                            ui.add_space(4.0);
                            submit |= bar(ui, 32.0, |ui| self.ui_composer_actions(ui));
                        });
                    if submit {
                        let text = self.composer.clone();
                        self.submit_prompt(text);
                    }
                });
            });
    }

    /// Setup summary on the left, buttons on the right. Returns true when Send was clicked.
    fn ui_composer_actions(&mut self, ui: &mut egui::Ui) -> bool {
        let meta = if self.loaded.is_some() {
            let mode = if self.temperature <= 1e-6 { "greedy" } else { "sampled" };
            format!("{mode} · up to {} tokens · Shift + Enter for a new line", self.n_predict)
        } else if ui.available_width() < 370.0 {
            "Enter to send".into()
        } else {
            "Enter to send    ·    Shift + Enter for a new line".into()
        };
        let narrow = ui.available_width() < 380.0;
        let meta_w = (ui.available_width() - if self.messages.is_empty() || self.generating {
            106.0
        } else if narrow {
            146.0
        } else {
            208.0
        }).max(30.0);
        ui.allocate_ui(Vec2::new(meta_w, 20.0), |ui| {
            ui.add(egui::Label::new(RichText::new(meta).font(body_font(12.0)).color(TEXT_DIM)).truncate());
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if self.generating {
                if icon_action_button(ui, Icon::Stop, "Stop", RED, Color32::WHITE, 82.0).clicked() {
                    self.worker.request_cancel();
                }
                return false;
            }
            let enabled = !self.composer.trim().is_empty();
            let send = ui.add_enabled_ui(enabled, |ui| icon_action_button(ui, Icon::Send, "Send", ACCENT, ACCENT_INK, 86.0)).inner.clicked();
            if !self.messages.is_empty() {
                let export = if narrow { icon_button(ui, Icon::Save, 30.0, false) } else { ghost_button(ui, "Export .md") };
                if export.on_hover_text("Save this chat as Markdown").clicked() {
                    self.export_active_chat_md();
                }
            }
            send
        })
        .inner
    }
}

/// An egui-only header. Lines taper into the canvas on both sides of the wave.
fn welcome_heading(ui: &mut egui::Ui, ready: bool) {
    let h = if ui.available_width() < 410.0 { 82.0 } else { 132.0 };
    let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), h), Sense::hover());
    let p = ui.painter_at(r);
    let compact = r.width() < 525.0;
    let (title, detail) = if ready {
        ("New conversation", "Send a message or try a prompt below.")
    } else {
        ("Start a conversation", "Load a local model to start chatting.")
    };
    let title = p.layout_no_wrap(title.into(), semibold(if compact { 25.0 } else { 32.0 }), TEXT);
    let detail = p.layout_no_wrap(detail.into(), body_font(if compact { 13.0 } else { 15.0 }), TEXT_SEC);
    let x0 = r.left() + title.size().x.max(detail.size().x) + 36.0;
    let width = r.right() - x0;
    p.galley(r.left_center() - Vec2::Y * if compact { 29.0 } else { 37.0 }, title, TEXT);
    p.galley(r.left_center() + Vec2::Y * 12.0, detail, TEXT_SEC);
    if width < 100.0 { return; }
    for layer in 0..27 {
        let t = layer as f32 / 26.0;
        let color = Color32::from_rgb((89.0 + 40.0 * t) as u8, (230.0 - 82.0 * t) as u8, (194.0 + 61.0 * t) as u8);
        let points = (0..=88).map(|i| {
            let x = i as f32 / 88.0;
            let envelope = (x * std::f32::consts::PI).sin();
            let y = (x * 9.0 + t * 2.6).sin() * 35.0 + (t - 0.5) * 38.0 + (x * 13.0 - t * 1.6).cos() * 12.0;
            egui::pos2(x0 + x * width, r.center().y + envelope * y)
        }).collect();
        let alpha = if layer % 6 == 0 { 0.93 } else { 0.48 };
        p.add(egui::Shape::line(points, egui::Stroke::new(1.1_f32, color.gamma_multiply(alpha))));
    }
}

/// A prompt suggestion as a tile.
fn prompt_card(ui: &mut egui::Ui, icon: Icon, title: &str, prompt: &str, enabled: bool) -> egui::Response {
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (r, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 118.0), sense);
    let hot = enabled && resp.hovered();
    let p = ui.painter();
    let (bg, line) = if hot { (SURFACE_HI, ACCENT_BORDER) } else { (SURFACE, BORDER) };
    p.rect(r, 12, bg, egui::Stroke::new(1.0_f32, line), egui::StrokeKind::Inside);
    let inner = r.shrink(14.0);
    paint_icon(p, Rect::from_min_size(inner.min, Vec2::splat(19.0)), icon, if hot { ACCENT } else { CYAN });
    p.text(egui::pos2(inner.min.x, inner.min.y + 34.0), egui::Align2::LEFT_CENTER, title, semibold(14.0), TEXT);
    let mut job = LayoutJob::simple(prompt.into(), body_font(12.0), TEXT_SEC, inner.width());
    job.wrap.max_rows = 3;
    job.wrap.overflow_character = Some('…');
    let g = p.layout_job(job);
    p.galley(egui::pos2(inner.min.x, inner.min.y + 45.0), g, TEXT_SEC);
    if enabled { resp.on_hover_cursor(egui::CursorIcon::PointingHand) } else { resp }
}

fn launch_row(ui: &mut egui::Ui, icon: Icon, title: &str, detail: &str, tag: Option<(&str, Color32, Color32)>, action: &str, enabled: bool) -> egui::Response {
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (r, response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 70.0), sense);
    let hot = enabled && (response.hovered() || response.has_focus());
    let p = ui.painter();
    let (bg, line) = if hot { (SURFACE_HI, ACCENT_BORDER) } else { (SURFACE, BORDER) };
    p.rect(r, 12, bg, egui::Stroke::new(1.0_f32, line), egui::StrokeKind::Inside);
    let y = r.center().y;
    let compact = r.width() < 410.0;
    let mut x = r.left() + 15.0;
    if !compact {
        let center = egui::pos2(x + 19.0, y);
        p.rect_filled(Rect::from_center_size(center, Vec2::splat(38.0)), 10, if hot { ACCENT_SOFT } else { CYAN_SOFT });
        paint_icon(p, Rect::from_center_size(center, Vec2::splat(21.0)), icon, if hot { ACCENT } else { CYAN });
        x += 52.0;
    }
    let button = Rect::from_center_size(egui::pos2(r.right() - 54.0, y), Vec2::new(78.0, 32.0));
    p.rect(button, 8, if hot { ACCENT } else { SURFACE_HI }, egui::Stroke::new(1.0_f32, if hot { ACCENT } else { BORDER_HI }), egui::StrokeKind::Inside);
    p.text(button.center(), egui::Align2::CENTER_CENTER, action, semibold(13.0), if hot { ACCENT_INK } else { TEXT });
    let mut w = (button.left() - x - 10.0).max(1.0);
    if let Some((label, fg, bg)) = tag.filter(|_| !compact) {
        let g = p.layout_no_wrap(label.into(), semibold(10.5), fg);
        let chip = Rect::from_center_size(egui::pos2(button.left() - 14.0 - g.size().x * 0.5 - 8.0, y), g.size() + Vec2::new(16.0, 8.0));
        p.rect_filled(chip, 11, bg);
        p.galley(chip.center() - g.size() * 0.5, g, fg);
        w = (chip.left() - x - 10.0).max(1.0);
    }
    for (text, font, color, dy) in [(title, semibold(15.0), TEXT, -11.0), (detail, body_font(12.8), TEXT_SEC, 11.0)] {
        let mut job = LayoutJob::simple_singleline(text.into(), font, color);
        job.wrap = egui::text::TextWrapping::truncate_at_width(w);
        let g = p.layout_job(job);
        p.galley(egui::pos2(x, y + dy - g.size().y * 0.5), g, color);
    }
    if enabled { response.on_hover_cursor(egui::CursorIcon::PointingHand) } else { response }
}

/// One-line message with optional actions. Returns true when dismissed.
fn notice(ui: &mut egui::Ui, text: &str, fill: Color32, actions: impl FnOnce(&mut egui::Ui)) -> bool {
    let mut dismissed = false;
    egui::Frame::new().fill(fill).corner_radius(CornerRadius::same(10)).inner_margin(Margin::symmetric(14, 4)).show(ui, |ui| {
        let size = Vec2::new(ui.available_width(), 30.0);
        ui.allocate_ui_with_layout(size, egui::Layout::right_to_left(egui::Align::Center), |ui| {
            dismissed = icon_button(ui, Icon::Close, 24.0, false).on_hover_text("Dismiss").clicked();
            actions(ui);
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(RichText::new(text).font(body_font(13.0)).color(TEXT)).wrap());
            });
        });
    });
    ui.add_space(8.0);
    dismissed
}

/// Highlighted code with Copy and Canvas buttons. Returns `(copy, canvas)`.
fn code_card(ui: &mut egui::Ui, code: &CodeBlock, job: &LayoutJob, live: bool, copied: bool, tag: &str) -> (bool, bool) {
    let (mut copy, mut canvas) = (false, false);
    let lines = code.code.lines().count().max(1);
    egui::Frame::new().fill(SURFACE_IN).corner_radius(CornerRadius::same(10)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 0.0;
        egui::Frame::new()
            .fill(Color32::from_rgb(20, 25, 35))
            .corner_radius(CornerRadius { nw: 10, ne: 10, sw: 0, se: 0 })
            .inner_margin(Margin { left: 14, right: 6, top: 2, bottom: 2 })
            .show(ui, |ui| {
                bar(ui, 30.0, |ui| {
                    status_dot(ui, lang_accent(&code.lang), 7.0);
                    ui.label(RichText::new(lang_display_name(&code.lang)).font(semibold(11.5)).color(TEXT));
                    let count = format!("{lines} line{}", if lines == 1 { "" } else { "s" });
                    ui.label(RichText::new(count).font(mono_font(10.5)).color(TEXT_DIM));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        if live {
                            ui.add_space(8.0);
                            spinner(ui, 12.0, CYAN);
                            return;
                        }
                        canvas = text_button(ui, "Canvas", CYAN).on_hover_text("Open in Canvas to edit or save").clicked();
                        copy = text_button(ui, if copied { "Copied" } else { "Copy" }, if copied { ACCENT } else { TEXT_SEC }).clicked();
                    });
                });
            });
        egui::Frame::new().inner_margin(Margin::symmetric(14, 10)).show(ui, |ui| {
            egui::ScrollArea::horizontal().id_salt(tag).show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 14.0;
                    let numbers = RichText::new(line_numbers_text(lines)).font(mono_font(12.8)).color(Color32::from_rgb(70, 82, 102));
                    ui.add(egui::Label::new(numbers).selectable(false));
                    ui.add(egui::Label::new(job.clone()).selectable(true).wrap_mode(egui::TextWrapMode::Extend));
                });
            });
        });
    });
    ui.add_space(12.0);
    (copy, canvas)
}

fn text_button(ui: &mut egui::Ui, label: &str, color: Color32) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).font(semibold(11.2)).color(color))
            .fill(Color32::TRANSPARENT)
            .stroke(egui::Stroke::NONE)
            .corner_radius(CornerRadius::same(6))
            .min_size(Vec2::new(0.0, 22.0)),
    )
}
