use super::*;
use crate::util::format_ctx;
use crate::{LmxApp, Tab};
use eframe::egui::Margin;
use lmx_core::planner::{format_bytes, MemoryTierPlan, TierConfig};

const MIB: u64 = 1024 * 1024;

impl LmxApp {
    pub(crate) fn ui_models(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().id_salt("models_page").auto_shrink([false, false]).show(ui, |ui| {
            column(ui, 1000.0, |ui| {
                let sub = "Inspect GGUF headers and simulate VRAM / RAM / Direct-NVMe placement without using any VRAM.";
                page_header(ui, "Models & 3-Tier Inspector", sub, |ui| {
                    if primary_button(ui, "Browse GGUF", 112.0).clicked() {
                        self.browse_gguf();
                    }
                    if self.scanning {
                        spinner(ui, 15.0, CYAN);
                    } else if secondary_button(ui, "Rescan", 76.0).clicked() {
                        self.start_scan(ui.ctx());
                    }
                });
                surface_card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.spacing_mut().item_spacing.y = 5.0;
                    ui.spacing_mut().item_spacing.x = 32.0;
                    ui.columns(2, |cols| {
                        for c in cols.iter_mut() {
                            c.spacing_mut().item_spacing.x = 8.0;
                        }
                        self.ui_context_controls(&mut cols[0], 5);
                        let c = &mut cols[1];
                        ui_slider_u64(c, "m_vram", "VRAM Budget", &mut self.vram_budget_mb, 2048..=24_576, 256, " MiB", LIME);
                        ui_slider_u64(c, "m_ram", "Hard Host RAM Cap", &mut self.ram_cap_mb, 256..=4096, 64, " MiB", CYAN);
                        c.add_space(4.0);
                        ui_toggle(c, &mut self.direct_io, "Direct-NVMe Unbuffered I/O");
                        bar(c, 28.0, |ui| {
                            ui.label(RichText::new("CUDA Device").font(body_font(12.5)).color(TEXT_SEC));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.add(egui::DragValue::new(&mut self.device).range(0..=7));
                            });
                        });
                    });
                });
                ui.add_space(12.0);
                if let Some(err) = &self.inspect_error {
                    error_card(ui, &format!("Could not inspect file: {err}"));
                }
                self.ui_model_details(ui);

                section_title(ui, "Discovered local checkpoints");
                ui.add_space(4.0);
                self.ui_model_list(ui);
                ui.add_space(24.0);
            });
        });
    }

    fn ui_model_list(&mut self, ui: &mut egui::Ui) {
        if self.discovered.is_empty() && !self.scanning {
            ui.label(RichText::new("No models found in the usual folders.").font(body_font(13.0)).color(TEXT_DIM));
        }
        let mut action = None;
        for m in &self.discovered {
            let loaded = self.loaded.as_ref().is_some_and(|l| l.path == m.path);
            surface_card().inner_margin(Margin::symmetric(16, 11)).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if loaded {
                            pill(ui, "LOADED", LIME, LIME_SOFT);
                        } else if ui.add_enabled_ui(!self.loading && !self.generating, |ui| primary_button(ui, "Load", 68.0)).inner.clicked() {
                            action = Some((true, m.path.clone()));
                        }
                        if secondary_button(ui, "Inspect", 76.0).clicked() {
                            action = Some((false, m.path.clone()));
                        }
                        ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            ui.add(egui::Label::new(RichText::new(&m.display_name).font(semibold(13.5)).color(TEXT)).truncate());
                            let sub = format!("{} · {} · {}", format_bytes(m.size_bytes), m.source, m.path.display());
                            ui.add(egui::Label::new(RichText::new(sub).font(mono_font(10.8)).color(TEXT_DIM)).truncate());
                        });
                    });
                });
            });
        }
        if let Some((load, path)) = action {
            if load {
                self.load_model(path);
                self.tab = Tab::Chat;
            } else {
                self.inspect_path(path);
            }
        }
    }

    fn ui_model_details(&mut self, ui: &mut egui::Ui) {
        let Some(rep) = self.inspect.clone() else { return };
        let kv = rep.kv_bytes_for_ctx(self.max_ctx, self.kv_quant);
        let need = rep.est_gpu_bytes(self.max_ctx, self.kv_quant);
        let plan = MemoryTierPlan::compute(
            rep.gpu_trunk_bytes(),
            rep.expert_total_bytes,
            rep.expert_slot_bytes,
            rep.total_experts,
            TierConfig {
                vram_budget_bytes: self.vram_budget_mb * MIB,
                ram_cap_bytes: self.ram_cap_mb * MIB,
                kv_reserve_bytes: kv,
                workspace_reserve_bytes: 220 * MIB,
            },
        );
        let too_big = rep.expert_count == 0 && need > self.vram_budget_mb * MIB;

        let (state, fg, bg) = if too_big {
            ("OVER BUDGET", RUST, RUST_SOFT)
        } else if plan.full_vram() {
            ("FULL VRAM", LIME, LIME_SOFT)
        } else {
            ("HYBRID SSD STREAM", CYAN, CYAN_SOFT)
        };
        surface_card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let idle = !self.loading && !self.generating;
                    if ui.add_enabled_ui(idle, |ui| primary_button(ui, "Load Into VRAM", 128.0)).inner.clicked() {
                        self.load_model(rep.path.clone());
                        self.tab = Tab::Chat;
                    }
                    pill(ui, state, fg, bg);
                    ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.add(egui::Label::new(RichText::new(&rep.model_name).font(semibold(18.0)).color(TEXT)).truncate());
                        let path = rep.path.display().to_string();
                        ui.add(egui::Label::new(RichText::new(path).font(mono_font(11.0)).color(TEXT_DIM)).truncate());
                    });
                });
            });
            ui.add_space(12.0);
            let loops = if rep.num_loops > 1 { format!(" ×{}", rep.num_loops) } else { String::new() };
            let experts = if rep.expert_count > 0 { format!("{} ({} active)", rep.expert_count, rep.expert_used) } else { "Dense".into() };
            let cells = [
                ("Architecture".to_string(), rep.arch.clone()),
                ("Disk Size".into(), format_bytes(rep.total_tensor_bytes)),
                ("Layers".into(), format!("{}{loops}", rep.n_layers)),
                ("Embed Dim".into(), rep.n_embd.to_string()),
                (format!("KV Cache ({} · {})", format_ctx(self.max_ctx), self.kv_quant.label()), format_bytes(kv)),
                ("Est. GPU Total".into(), format_bytes(need)),
                ("Experts".into(), experts),
                ("Shards / Tensors".into(), format!("{} (v{}) · {}", rep.shards, rep.version, rep.tensor_count)),
            ];
            for line in cells.chunks(4) {
                ui.columns(4, |c| {
                    for (col, (label, value)) in c.iter_mut().zip(line) {
                        stat_cell(col, label, value);
                    }
                });
                ui.add_space(6.0);
            }
            if too_big {
                let fits = format_ctx(rep.recommended_ctx_for(self.kv_quant));
                let msg = format!("Needs more than the {} MiB VRAM budget. Try Q4_0 KV or {fits} ctx.", self.vram_budget_mb);
                ui.label(RichText::new(msg).font(body_font(12.5)).color(RUST));
            }
            ui.add_space(6.0);
            let nvme = plan.nvme_only_bytes + rep.embd_nvme_bytes;
            draw_tier_bar(ui, 30.0, plan.trunk_bytes, plan.vram_expert_bytes, plan.ram_expert_bytes, nvme);
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 16.0;
                legend(ui, VIOLET, &format!("Trunk {}", format_bytes(plan.trunk_bytes)));
                if rep.expert_count > 0 {
                    legend(ui, LIME, &format!("VRAM {} experts ({})", plan.vram_expert_slots, format_bytes(plan.vram_expert_bytes)));
                    legend(ui, CYAN, &format!("RAM {} experts ({})", plan.ram_expert_slots, format_bytes(plan.ram_expert_bytes)));
                }
                if nvme > 0 {
                    legend(ui, RUST, &format!("NVMe {}", format_bytes(nvme)));
                }
            });
            ui.add_space(12.0);
            section_title(ui, "Quantization histogram");
            let most = rep.quant_hist.iter().map(|q| q.2).max().unwrap_or(1).max(1) as f32;
            for (name, count, bytes) in rep.quant_hist.iter().take(6) {
                draw_progress_bar(ui, &format!("{name} · {count} tensors"), &format_bytes(*bytes), *bytes as f32 / most, LIME);
            }
        });
        ui.add_space(16.0);
    }
}

fn legend(ui: &mut egui::Ui, color: Color32, text: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        status_dot(ui, color, 8.0);
        ui.label(RichText::new(text).font(body_font(12.5)).color(TEXT_SEC));
    });
}
