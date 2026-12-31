use super::*;
use crate::code::{lang_accent, detect_language, format_code_stats, highlight_code_layout, lang_display_name, line_numbers_text, SUPPORTED_LANGS};
use crate::{CanvasJob, LmxApp, Tab};
use eframe::egui::{CornerRadius, Margin};

impl LmxApp {
    pub(crate) fn ui_canvas(&mut self, ctx: &egui::Context) {
        if self.tab != Tab::Chat || !self.show_canvas {
            return;
        }
        let live = self.sync_canvas_with_reply();
        let inspector = if self.inspector_visible(ctx) { 294.0 } else { 0.0 };
        let max_w = (ctx.available_rect().width() - inspector - 415.0).clamp(340.0, 860.0);
        egui::SidePanel::right("lmx_canvas_panel")
            .resizable(true)
            .default_width(480.0)
            .width_range(340.0..=max_w)
            .show_separator_line(true)
            .frame(egui::Frame::new().fill(SIDEBAR_BG).inner_margin(Margin { left: 18, right: 12, top: 10, bottom: 10 }))
            .show(ctx, |ui| {
                bar(ui, 28.0, |ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(16.0), egui::Sense::hover());
                    paint_icon(ui.painter(), r, Icon::Code, CYAN);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if icon_button(ui, Icon::Close, 28.0, false).on_hover_text("Close Canvas").clicked() {
                            self.show_canvas = false;
                        }
                        if icon_button(ui, Icon::Save, 28.0, false).on_hover_text("Save to a file").clicked() {
                            self.save_canvas_to_file();
                        }
                        let done = self.is_copied("canvas");
                        if icon_button(ui, if done { Icon::Check } else { Icon::Copy }, 28.0, false).on_hover_text("Copy all").clicked() {
                            let text = self.canvas_code.clone();
                            self.copy_with_feedback(ctx, "canvas".into(), text);
                        }
                        if live {
                            pill(ui, "LIVE", ACCENT, ACCENT_SOFT);
                        }
                        ui.add(
                            egui::TextEdit::singleline(&mut self.canvas_title)
                                .font(semibold(13.5))
                                .frame(false)
                                .horizontal_align(egui::Align::LEFT)
                                .desired_width(ui.available_width()),
                        );
                    });
                });
                ui.add_space(6.0);
                let narrow = ui.available_width() < 410.0;
                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        // Centres the switch on the taller menus beside it.
                        ui.add_space(2.0);
                        if let Some(i) = segmented(ui, &["Preview", "Edit"], Some(self.canvas_edit_mode as usize), if narrow { 132.0 } else { 150.0 }) {
                            self.canvas_edit_mode = i == 1;
                        }
                    });
                    self.ui_canvas_language(ui);
                    if !narrow { self.ui_canvas_snippets(ui); }
                });
                if narrow { self.ui_canvas_snippets(ui); }
                ui.add_space(8.0);
                self.ui_canvas_body(ui);
                ui.add_space(4.0);
                let stats = format_code_stats(&self.canvas_code, &self.canvas_lang);
                ui.horizontal(|ui| {
                    status_dot(ui, lang_accent(&self.canvas_lang), 6.0);
                    ui.label(RichText::new(stats).font(mono_font(10.8)).color(TEXT_DIM));
                });
            });
    }

    /// Mirrors the linked code block while the newest reply is written. Returns true while it is still open.
    fn sync_canvas_with_reply(&mut self) -> bool {
        let Some((mi, bi)) = self.canvas_source else { return false };
        if mi + 1 != self.messages.len() {
            return false;
        }
        let m = &mut self.messages[mi];
        m.view.update(&m.content, true);
        let Some(block) = m.view.codes().nth(bi) else { return false };
        if block.code != self.canvas_code {
            self.canvas_code.clone_from(&block.code);
            self.canvas_lang.clone_from(&block.lang);
        }
        self.generating && !block.closed
    }

    fn ui_canvas_language(&mut self, ui: &mut egui::Ui) {
        let name = lang_display_name(&self.canvas_lang);
        let shown = if self.canvas_auto_detect { format!("{name} (auto)") } else { name.to_string() };
        egui::ComboBox::from_id_salt("canvas_lang_cb")
            .width(120.0)
            .selected_text(RichText::new(shown).font(body_font(12.5)).color(TEXT_SEC))
            .show_ui(ui, |ui| {
                if ui.selectable_label(self.canvas_auto_detect, "Detect automatically").clicked() {
                    self.canvas_auto_detect = true;
                    self.canvas_lang = detect_language(&self.canvas_code, None);
                }
                for &lang in SUPPORTED_LANGS {
                    if ui.selectable_label(!self.canvas_auto_detect && self.canvas_lang == lang, lang_display_name(lang)).clicked() {
                        self.canvas_auto_detect = false;
                        self.canvas_lang = lang.to_string();
                    }
                }
            });
    }

    /// Menu to jump between the chat's code blocks or start an empty page.
    fn ui_canvas_snippets(&mut self, ui: &mut egui::Ui) {
        let mut open = None;
        let mut blank = false;
        egui::ComboBox::from_id_salt("canvas_snippets")
            .width(110.0)
            .selected_text(RichText::new("Snippets").font(body_font(12.5)).color(TEXT_SEC))
            .show_ui(ui, |ui| {
                for (n, (mi, bi, block)) in self.chat_code_blocks().enumerate() {
                    let label = format!("{}. {}, {} lines", n + 1, lang_display_name(&block.lang), block.code.lines().count());
                    if ui.selectable_label(self.canvas_source == Some((mi, bi)), label).clicked() {
                        open = Some((mi, bi, block.clone()));
                    }
                }
                blank = ui.selectable_label(false, "New blank page").clicked();
            });
        if let Some((mi, bi, block)) = open {
            self.open_in_canvas(mi, bi, block);
        }
        if blank {
            self.canvas_title = "Scratchpad".into();
            self.canvas_code.clear();
            self.canvas_lang = "text".into();
            self.canvas_source = None;
            self.canvas_auto_detect = true;
            self.canvas_edit_mode = true;
        }
    }

    fn ui_canvas_body(&mut self, ui: &mut egui::Ui) {
        let h = (ui.available_height() - 50.0).max(120.0);
        egui::Frame::new().fill(SURFACE_IN).corner_radius(CornerRadius::same(10)).inner_margin(Margin::same(12)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_height(h);
            egui::ScrollArea::both().id_salt("canvas_body_scroll").auto_shrink([false, false]).show(ui, |ui| {
                if self.canvas_edit_mode {
                    let edit = egui::TextEdit::multiline(&mut self.canvas_code)
                        .font(mono_font(12.8))
                        .frame(false)
                        .desired_width(ui.available_width().max(420.0))
                        .code_editor()
                        .hint_text(RichText::new("Type or paste code").color(TEXT_DIM));
                    if ui.add(edit).changed() {
                        // An edited page no longer follows the chat.
                        self.canvas_source = None;
                        if self.canvas_auto_detect {
                            self.canvas_lang = detect_language(&self.canvas_code, None);
                        }
                    }
                    return;
                }
                if self.canvas_code.is_empty() {
                    ui.add(egui::Label::new(RichText::new("Open code from chat or switch to Edit.").font(body_font(13.0)).color(TEXT_DIM)).wrap());
                    return;
                }
                let fresh = self.canvas_job.as_ref().is_some_and(|j| j.code == self.canvas_code && j.lang == self.canvas_lang);
                if !fresh {
                    self.canvas_job = Some(CanvasJob {
                        code: self.canvas_code.clone(),
                        lang: self.canvas_lang.clone(),
                        numbers: line_numbers_text(self.canvas_code.lines().count()),
                        job: highlight_code_layout(&self.canvas_code, &self.canvas_lang, mono_font(12.8)),
                    });
                }
                if let Some(j) = &self.canvas_job {
                    ui.horizontal_top(|ui| {
                        ui.spacing_mut().item_spacing.x = 14.0;
                        ui.add(egui::Label::new(RichText::new(&j.numbers).font(mono_font(12.8)).color(BORDER_HI)).selectable(false));
                        ui.add(egui::Label::new(j.job.clone()).selectable(true).wrap_mode(egui::TextWrapMode::Extend));
                    });
                }
            });
        });
    }
}
