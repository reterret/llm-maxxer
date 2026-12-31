use super::*;
use crate::util::format_ctx;
use crate::{LmxApp, Tab};
use eframe::egui::Margin;
use lmx_core::planner::format_bytes;
use lmx_core::KvQuant;

const CTX_PRESETS: [usize; 9] = [512, 1024, 2048, 4096, 8192, 16_384, 32_768, 65_536, 131_072];
const CTX_LABELS: [&str; 10] = ["512", "1K", "2K", "4K", "8K", "16K", "32K", "64K", "128K", "Auto"];
const KV_MODES: [KvQuant; 3] = [KvQuant::F16, KvQuant::Q8_0, KvQuant::Q4_0];

impl LmxApp {
    pub(crate) fn ui_inspector(&mut self, ctx: &egui::Context) {
        if self.tab != Tab::Chat || !self.inspector_visible(ctx) {
            return;
        }
        egui::SidePanel::right("lmx_inspector")
            .resizable(false)
            .exact_width(294.0)
            .show_separator_line(true)
            .frame(egui::Frame::new().fill(SIDEBAR_BG).inner_margin(Margin { left: 19, right: 19, top: 18, bottom: 8 }))
            .show(ctx, |ui| {
                let labels = ["Model", "Sampling", "Stats"];
                if let Some(tab) = segmented(ui, &labels, Some(self.inspector_tab), ui.available_width()) {
                    self.inspector_tab = tab;
                }
                ui.add_space(8.0);
                egui::ScrollArea::vertical().id_salt(("settings", self.inspector_tab))
                    .auto_shrink([false, false]).show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;
                    match self.inspector_tab {
                        // Keep the active model and its configuration together.
                        0 => {
                            if let Some(path) = &self.selected_path {
                                let name = self.discovered.iter().find(|m| m.path == *path)
                                    .map(|m| m.display_name.as_str())
                                    .or_else(|| path.file_name()?.to_str()).unwrap_or("Selected model");
                                ui.add(egui::Label::new(RichText::new(name).font(semibold(14.0)).color(TEXT)).truncate())
                                    .on_hover_text(path.display().to_string());
                                ui.add_space(6.0);
                            }
                            group(ui, "Context", |ui| self.ui_context_controls(ui, 5));
                            group(ui, "Memory limits", |ui| self.ui_memory_controls(ui));
                            group(ui, "Runtime", |ui| {
                                ui_toggle(ui, &mut self.direct_io, "Direct NVMe reads");
                                ui.add_space(3.0);
                                ui_toggle(ui, &mut self.use_chat_template, "Chat template");
                            });
                            self.ui_load_button(ui);
                        }
                        1 => {
                            group(ui, "Style", |ui| self.ui_style_presets(ui));
                            group(ui, "Generation", |ui| {
                                ui_slider_usize(ui, "s_np", "Max tokens", &mut self.n_predict, 16..=16_384, 64, "", ACCENT);
                                ui_slider_f32(ui, "s_temp", "Temperature", &mut self.temperature, 0.0..=1.5, 0.05, |v| format!("{v:.2}"), ACCENT);
                                ui.add_enabled_ui(self.temperature > 1e-6, |ui| {
                                    ui_slider_usize(ui, "s_topk", "Top K", &mut self.top_k, 1..=120, 1, "", ACCENT);
                                    ui_slider_f32(ui, "s_topp", "Top P", &mut self.top_p, 0.1..=1.0, 0.05, |v| format!("{v:.2}"), ACCENT);
                                });
                                ui_slider_f32(ui, "s_rep", "Repeat penalty", &mut self.repeat_penalty, 1.0..=1.4, 0.02, |v| format!("{v:.2}"), ACCENT);
                            });
                            let hint = if self.temperature <= 1e-6 {
                                "Greedy decoding picks the highest scoring token. Increase temperature to enable Top K and Top P."
                            } else {
                                "Higher temperatures make replies more varied. Lower values favor likely tokens."
                            };
                            ui.label(RichText::new(hint).font(body_font(12.0)).color(TEXT_DIM));
                        }
                        _ => self.ui_telemetry(ui),
                    }
                    if self.inspector_tab != 2 && self.loaded.is_some() {
                        ui.add_space(14.0);
                        self.ui_telemetry(ui);
                    }
                    ui.add_space(12.0);
                });
            });
    }

    /// One-click sampler settings.
    fn ui_style_presets(&mut self, ui: &mut egui::Ui) {
        const PRESETS: [(&str, f32, usize, f32); 3] = [("Precise", 0.0, 40, 0.95), ("Balanced", 0.7, 40, 0.95), ("Creative", 1.0, 80, 0.95)];
        let current = PRESETS.iter().position(|&(_, t, k, p)| {
            (self.temperature - t).abs() < 1e-3 && (t == 0.0 || (self.top_k == k && (self.top_p - p).abs() < 1e-3))
        });
        if let Some(i) = segmented(ui, &PRESETS.map(|p| p.0), current, ui.available_width()) {
            let (_, t, k, p) = PRESETS[i];
            (self.temperature, self.top_k, self.top_p) = (t, k, p);
        }
    }

    /// VRAM budget (automatic unless set by hand) and the host RAM cap.
    pub(crate) fn ui_memory_controls(&mut self, ui: &mut egui::Ui) {
        let auto = self.vram_budget_mb == 0;
        let resolved = self.vram_budget_bytes() >> 20;
        row(ui, "VRAM budget", &if auto { format!("Auto · {resolved} MiB") } else { format!("{resolved} MiB") }, TEXT);
        if let Some(i) = segmented(ui, &["Auto", "Manual"], Some(!auto as usize), ui.available_width()) {
            self.vram_budget_mb = match (i, auto) {
                (0, _) => 0,
                (_, true) => resolved / 256 * 256,
                _ => self.vram_budget_mb,
            };
        }
        if self.vram_budget_mb != 0 {
            let top = self.gpu_total.map_or(24_576, |t| (t >> 20).max(2304));
            ui_slider_u64(ui, "s_vram", "Manual limit", &mut self.vram_budget_mb, 2048..=top, 256, " MiB", ACCENT);
        }
        ui.add_space(4.0);
        ui_slider_u64(ui, "s_ram", "Host RAM cap", &mut self.ram_cap_mb, 256..=4096, 64, " MiB", ACCENT);
    }

    fn ui_telemetry(&mut self, ui: &mut egui::Ui) {
        section_title(ui, "Live telemetry");
        ui.add_space(2.0);
        surface_card().inner_margin(Margin::same(13)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("{:.1}", self.live_tok_s)).font(mono_font(26.0)).color(ACCENT));
                ui.label(RichText::new("tok/s").font(body_font(12.5)).color(TEXT_DIM));
            });
            draw_sparkline(ui, &self.tok_spark, ACCENT, 40.0);
            ui.add_space(3.0);
            let vram = |used: f64, total: f64| format!("{used:.0} / {total:.0} MiB");
            if let Some(st) = &self.live_stats {
                let experts = st.expert_vram_hits + st.expert_vram_misses;
                let free = (st.vram_total_mb - st.vram_used_mb).max(0.0);
                row(ui, "Prefill", &format!("{:.0} tok/s", st.prefill_tok_s), TEXT);
                if st.reused_tokens > 0 {
                    row(ui, "Reused Prompt", &format!("{} / {} tok", st.reused_tokens, st.prompt_tokens), ACCENT);
                }
                row(ui, "VRAM", &vram(st.vram_used_mb, st.vram_total_mb), TEXT);
                row(ui, "VRAM Free", &format!("{free:.0} MiB"), vram_color(free, experts > 0));
                row(ui, "Peak RSS", &format!("{:.1} MiB", st.peak_rss_mb), CYAN);
                if experts > 0 {
                    row(ui, "Expert Hit", &format!("{:.1}%", st.expert_vram_hits as f64 * 100.0 / experts as f64), ACCENT);
                }
                let weights = st.weight_hits + st.weight_misses;
                if weights > 0 {
                    row(ui, "Weight Hit", &format!("{:.1}%", st.weight_hits as f64 * 100.0 / weights as f64), ACCENT);
                    row(ui, "Trunk Tiers", &format!("V {:.0} / R {:.0} / S {:.0} MiB", st.weight_vram_mb, st.weight_pinned_ram_mb, st.weight_ssd_tier_mb), CYAN);
                }
                if st.weight_working_vram_mb > 0.0 {
                    row(ui, "Weight Working VRAM", &format!("{:.1} MiB", st.weight_working_vram_mb), CYAN);
                }
                row(ui, "NVMe Read", &format!("{:.2} MiB", st.nvme_streamed_mb), RUST);
            } else if let Some(i) = &self.loaded {
                if let (Some(used), Some(total)) = (i.vram_used_mb, i.vram_total_mb) {
                    row(ui, "VRAM", &vram(used, total), TEXT);
                } else {
                    row(ui, "VRAM", "unavailable", TEXT);
                }
                if let Some(free) = i.vram_free_mb {
                    row(ui, "VRAM Free", &format!("{free:.0} MiB"), vram_color(free, i.is_hybrid));
                } else {
                    row(ui, "VRAM Free", "unavailable", TEXT);
                }
                row(ui, "Loaded Ctx", &format_ctx(i.max_ctx), VIOLET);
                let rss = i.rss_mb.map(|mb| format!("{mb:.1} MiB")).unwrap_or_else(|| "unavailable".to_string());
                row(ui, "Load RSS", &rss, CYAN);
            } else {
                ui.label(RichText::new("Load a model and send a message.").font(body_font(12.5)).color(TEXT_DIM));
            }
        });
    }

    /// Context length and KV cache precision. `per_row` presets share one line.
    pub(crate) fn ui_context_controls(&mut self, ui: &mut egui::Ui, per_row: usize) {
        let before = self.max_ctx;
        ui_slider_usize(ui, "s_ctx", "Context length", &mut self.max_ctx, 512..=131_072, 512, "", ACCENT);
        self.ctx_user_override |= self.max_ctx != before;

        let selected = if self.ctx_user_override { CTX_PRESETS.iter().position(|&c| c == self.max_ctx) } else { Some(CTX_PRESETS.len()) };
        for (k, labels) in CTX_LABELS.chunks(per_row).enumerate() {
            let first = k * per_row;
            let here = selected.and_then(|s| s.checked_sub(first)).filter(|&s| s < labels.len());
            if let Some(i) = segmented(ui, labels, here, ui.available_width()) {
                let preset = CTX_PRESETS.get(first + i);
                self.ctx_user_override = preset.is_some();
                self.max_ctx = preset.copied().unwrap_or(self.max_ctx);
                self.apply_auto_ctx();
            }
        }

        ui.add_space(4.0);
        ui.label(RichText::new("KV cache precision").font(body_font(13.0)).color(TEXT_SEC))
            .on_hover_text("Lower precision fits a longer context in the same VRAM");
        let labels = KV_MODES.map(|k| k.label());
        let current = KV_MODES.iter().position(|k| *k == self.kv_quant);
        if let Some(i) = segmented(ui, &labels, current, ui.available_width()) {
            self.kv_quant = KV_MODES[i];
            self.apply_auto_ctx();
        }
        if let Some(r) = &self.inspect {
            let kv = format_bytes(r.kv_bytes_for_ctx(self.max_ctx, self.kv_quant));
            let note = if r.expert_total_bytes == 0 {
                format!("KV {kv} · Est. GPU {}", format_bytes(r.est_gpu_bytes(self.max_ctx, self.kv_quant)))
            } else {
                format!("KV {kv} · MoE hybrid pool")
            };
            ui.label(RichText::new(note).font(mono_font(10.5)).color(TEXT_DIM));
        }
    }

    /// Without a manual choice, the context is the longest one that fits.
    fn apply_auto_ctx(&mut self) {
        if let (false, Some(r)) = (self.ctx_user_override, &self.inspect) {
            self.max_ctx = r.recommended_ctx_for(self.kv_quant);
        }
    }

    fn ui_load_button(&mut self, ui: &mut egui::Ui) {
        let Some(path) = self.selected_path.clone() else { return };
        let setup = format!("({} · {})", format_ctx(self.max_ctx), self.kv_quant.label());
        let (label, changed) = match &self.loaded {
            None => (format!("Load model  {setup}"), true),
            Some(l) if l.path != path => (format!("Load model  {setup}"), true),
            Some(l) if l.max_ctx != self.max_ctx || l.kv_quant != self.kv_quant => (format!("Apply {setup}"), true),
            Some(_) => ("Reload model".to_string(), false),
        };
        ui.add_space(4.0);
        let w = ui.available_width();
        let button = if changed { primary_button } else { secondary_button };
        if ui.add_enabled_ui(!self.loading && !self.generating, |ui| button(ui, &label, w)).inner.clicked() {
            self.load_model(path);
        }
    }
}
