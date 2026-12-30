use super::*;
use crate::code::{lang_accent, lang_display_name, line_numbers_text, CodeBlock};
use crate::markdown::{draw_block, Block, MsgView};
use crate::util::format_ctx;
use crate::{truncate_chars, LmxApp, MsgRole, Tab};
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
                .fill(Color32::from_rgb(25, 34, 49))
                .corner_radius(CornerRadius::same(14))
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
        let m = &self.messages[idx];
        bar(ui, 22.0, |ui| {
            status_dot(ui, LIME, 8.0);
            ui.label(RichText::new("LLM Maxxer").font(semibold(12.5)).color(TEXT));
            if m.cancelled {
                pill(ui, "STOPPED", RUST, RUST_SOFT);
            }
            let mono = |t: String, color| RichText::new(t).font(mono_font(10.8)).color(color);
            if let Some(st) = &m.stats {
                ui.label(mono(format!("{:.1} tok/s · {} tok", st.decode_tok_s, st.generated_tokens), TEXT_DIM));
            } else if live && self.live_tok_s > 0.0 {
                ui.label(mono(format!("streaming · {:.1} tok/s · {} tok", self.live_tok_s, self.live_tok_count), LIME));
            }
            if !live && !m.content.is_empty() {
                let tag = format!("msg-{idx}");
                let done = self.is_copied(&tag);
                if icon_button(ui, if done { Icon::Check } else { Icon::Copy }, 22.0, false).on_hover_text("Copy reply").clicked() {
                    actions.copy = Some((tag, m.content.clone()));
                }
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
                spinner(ui, 14.0, LIME);
                ui.label(RichText::new("Prefilling…").font(body_font(13.0)).color(TEXT_SEC));
            });
        }
        self.ui_blocks(ui, idx, view, live, actions);

        ui.add_space(18.0);
        toggled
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
        egui::ScrollArea::vertical().id_salt("welcome").auto_shrink([false, false]).show(ui, |ui| {
            column(ui, 720.0, |ui| {
                ui.add_space(((ui.ctx().screen_rect().height() - 640.0) * 0.4).max(20.0));
                ui.vertical_centered(|ui| {
                    draw_logo(ui, 52.0);
                    ui.add_space(12.0);
                    ui.label(RichText::new("Run big models on tiny RAM.").font(semibold(26.0)).color(TEXT));
                    let sub = "Native Blackwell PTX engine · Unbuffered Direct-NVMe streaming · Zero Electron";
                    ui.label(RichText::new(sub).font(body_font(13.0)).color(TEXT_SEC));
                });
                ui.add_space(30.0);
                if self.loaded.is_some() {
                    self.ui_suggested_prompts(ui);
                } else {
                    self.ui_quick_load(ui);
                }
            });
        });
    }

    fn ui_suggested_prompts(&mut self, ui: &mut egui::Ui) {
        section_title(ui, "Suggested prompts");
        ui.add_space(4.0);
        let prompts = [
            "What is the capital of France?",
            "Explain Mixture-of-Experts routing in 3 concise bullets.",
            "Write a short Rust function checking if a number is prime.",
        ];
        for text in prompts {
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 42.0), Sense::click());
            let hot = resp.hovered();
            ui.painter().rect_filled(rect, CornerRadius::same(10), if hot { SURFACE_HI } else { SURFACE });
            let pos = egui::pos2(rect.min.x + 16.0, rect.center().y);
            ui.painter().text(pos, egui::Align2::LEFT_CENTER, text, body_font(13.5), if hot { LIME } else { TEXT });
            if resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                self.submit_prompt(text.into());
            }
        }
    }

    fn ui_quick_load(&mut self, ui: &mut egui::Ui) {
        section_title(ui, "Quick load");
        ui.add_space(4.0);
        if self.discovered.is_empty() {
            surface_card().show(ui, |ui| {
                ui.horizontal(|ui| {
                    let msg = if self.scanning { "Looking for models on this computer…" } else { "No GGUF models found on this computer." };
                    ui.label(RichText::new(msg).font(body_font(13.0)).color(TEXT_SEC));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if primary_button(ui, "Open GGUF", 104.0).clicked() {
                            if let Some(path) = self.browse_gguf() {
                                self.load_model(path);
                            }
                        }
                    });
                });
            });
            return;
        }
        let mut load = None;
        for m in self.discovered.iter().take(5) {
            let auto = self.reports.get(&m.path).filter(|_| !self.ctx_user_override);
            let ctx_len = auto.map_or(self.max_ctx, |r| r.recommended_ctx_for(self.kv_quant));
            surface_card().inner_margin(Margin::symmetric(16, 11)).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 3.0;
                        ui.label(RichText::new(truncate_chars(&m.display_name, 52)).font(semibold(13.8)).color(TEXT));
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            ui.label(RichText::new(format_bytes(m.size_bytes)).font(mono_font(11.0)).color(CYAN));
                            let rest = format!("· {} ctx · {}", format_ctx(ctx_len), m.source);
                            ui.label(RichText::new(rest).font(body_font(11.0)).color(TEXT_DIM));
                        });
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add_enabled_ui(!self.loading, |ui| primary_button(ui, "Load", 68.0)).inner.clicked() {
                            load = Some(m.path.clone());
                        }
                    });
                });
            });
            ui.add_space(2.0);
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
                    let focused = ui.memory(|m| m.has_focus(id));
                    // Taken before the text box sees it, so Enter sends and Shift+Enter adds a line.
                    let mut submit =
                        focused && ui.input_mut(|i| !i.modifiers.shift && i.consume_key(egui::Modifiers::NONE, egui::Key::Enter));
                    egui::Frame::new()
                        .fill(SURFACE)
                        .stroke(egui::Stroke::new(1.0_f32, if focused { LIME_BORDER } else { BORDER }))
                        .corner_radius(CornerRadius::same(16))
                        .inner_margin(Margin { left: 16, right: 11, top: 11, bottom: 10 })
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical().id_salt("composer_scroll").max_height(200.0).show(ui, |ui| {
                                ui.add(
                                    egui::TextEdit::multiline(&mut self.composer)
                                        .id(id)
                                        .frame(false)
                                        .font(body_font(14.0))
                                        .hint_text(RichText::new("Message your local model…").color(TEXT_DIM))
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
        let meta = if let Some(i) = &self.loaded {
            let mode = if self.temperature <= 1e-6 && self.repeat_penalty <= 1.0 { "greedy" } else { "sampled" };
            format!("{} · {} ctx · {} · {mode}", i.arch, format_ctx(i.max_ctx), i.kv_quant.label())
        } else {
            "Enter to send · Shift+Enter for a new line".to_string()
        };
        ui.label(RichText::new(meta).font(mono_font(10.8)).color(TEXT_DIM));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if self.generating {
                if icon_action_button(ui, Icon::Stop, "Stop", RED, Color32::WHITE, 82.0).clicked() {
                    self.worker.request_cancel();
                }
                return false;
            }
            let send = icon_action_button(ui, Icon::Send, "Send", LIME, LIME_INK, 82.0).clicked();
            if !self.messages.is_empty() && ghost_button(ui, "Export .md").on_hover_text("Save this chat as Markdown").clicked() {
                self.export_active_chat_md();
            }
            send
        })
        .inner
    }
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
                        copy = text_button(ui, if copied { "Copied" } else { "Copy" }, if copied { LIME } else { TEXT_SEC }).clicked();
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
