use super::*;
use crate::worker::WorkerCmd;
use crate::LmxApp;
use lmx_core::planner::format_bytes;

impl LmxApp {
    pub(crate) fn ui_diagnostics(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().id_salt("diag_page").auto_shrink([false, false]).show(ui, |ui| {
            column(ui, 1000.0, |ui| {
                let sub = "Inspect your GPU, verify kernel accuracy and measure memory bandwidth.";
                page_header(ui, "Diagnostics", sub, |ui| {
                    if self.diag_busy || self.generating || self.loading {
                        ui.label(RichText::new(&self.status_line).font(body_font(13.0)).color(CYAN));
                        spinner(ui, 15.0, CYAN);
                        return;
                    }
                    let device = self.device;
                    if primary_button(ui, "Check GPU", 104.0).clicked() {
                        self.diag_busy = true;
                        self.doctor_err = None;
                        self.worker.send(WorkerCmd::RunDoctor { device });
                    }
                    if secondary_button(ui, "Test kernels", 104.0).clicked() {
                        self.diag_busy = true;
                        self.oracles.clear();
                        self.oracles_err = None;
                        self.worker.send(WorkerCmd::RunOracles { device });
                    }
                    if secondary_button(ui, "Benchmarks", 104.0).clicked() {
                        self.diag_busy = true;
                        self.bench_err = None;
                        self.worker.send(WorkerCmd::RunBench { device, nvme_file: self.selected_path.clone() });
                    }
                });
                for e in [&self.doctor_err, &self.bench_err, &self.oracles_err].into_iter().flatten() {
                    error_card(ui, e);
                }
                if self.doctor.is_none() && self.bench.is_none() && self.oracles.is_empty() && !self.diag_busy {
                    ui.columns(3, |cols| {
                        let cards = [
                            (Icon::Chip, "Check GPU", "Driver, memory, compute capability and how long the PTX kernels take to compile."),
                            (Icon::Check, "Test kernels", "Runs every hand-written kernel against a CPU reference and reports the largest error."),
                            (Icon::Bolt, "Benchmarks", "Measures GPU memory, matrix multiply, PCIe and drive read bandwidth."),
                        ];
                        for (c, (icon, title, text)) in cols.iter_mut().zip(cards) {
                            surface_card().show(c, |ui| {
                                ui.set_width(ui.available_width());
                                ui.set_min_height(108.0);
                                let (r, _) = ui.allocate_exact_size(Vec2::splat(22.0), eframe::egui::Sense::hover());
                                paint_icon(ui.painter(), r, icon, ACCENT);
                                ui.add_space(4.0);
                                ui.label(RichText::new(title).font(semibold(14.0)).color(TEXT));
                                ui.label(RichText::new(text).font(body_font(12.5)).color(TEXT_SEC));
                            });
                        }
                    });
                }
                if let Some(d) = &self.doctor {
                    result_card(ui, "Hardware & PTX JIT", ACCENT, |ui| {
                        let cells = [
                            ("GPU", format!("{} ({} #{})", d.gpu_name, d.sm, d.device_index)),
                            ("VRAM Free", format!("{} / {}", format_bytes(d.free_vram), format_bytes(d.total_vram))),
                            ("PTX JIT", format!("{:.1} ms", d.jit_ms)),
                            ("SMs / L2 Cache", format!("{} · {}", d.sm_count, format_bytes(d.l2_cache_bytes))),
                            ("Theoretical BW", format!("{:.1} GB/s", d.peak_bw_gbs)),
                            ("Driver", d.driver_version.to_string()),
                            ("Host RAM Free", format!("{} / {}", format_bytes(d.avail_ram), format_bytes(d.total_ram))),
                            ("App RSS", d.rss_now.map(format_bytes).unwrap_or_else(|| "unavailable".to_string())),
                        ];
                        for line in cells.chunks(3) {
                            ui.columns(3, |c| {
                                for (col, (label, value)) in c.iter_mut().zip(line) {
                                    stat_cell(col, label, value);
                                }
                            });
                            ui.add_space(4.0);
                        }
                    });
                }
                if let Some(b) = &self.bench {
                    result_card(ui, &format!("Bandwidth · {}", b.gpu.gpu_name), CYAN, |ui| {
                        let peak = 672.0f32;
                        draw_progress_bar(ui, "GDDR7 Copy", &format!("{:.1} GB/s", b.gpu.vram_bw_gbs), b.gpu.vram_bw_gbs as f32 / peak, ACCENT);
                        for g in &b.gpu.gemvs {
                            let label = format!("GEMV {} · {}×{} ({:.1} µs)", g.quant, g.rows, g.cols, g.us);
                            draw_progress_bar(ui, &label, &format!("{:.1} GB/s", g.eff_gbs), g.eff_gbs as f32 / peak, CYAN);
                        }
                        ui.add_space(4.0);
                        row(ui, "PCIe H2D", &format!("{:.2} GB/s", b.gpu.pcie_h2d_gbs), TEXT);
                        if let Some(nvme) = b.nvme_gbs {
                            row(ui, "Direct-NVMe Read", &format!("{nvme:.2} GB/s{}", if b.nvme_unbuffered { ", unbuffered" } else { "" }), TEXT);
                            if let Some(file) = &b.nvme_file {
                                row(ui, "NVMe Test File", file, TEXT_DIM);
                            }
                        }
                    });
                }
                if !self.oracles.is_empty() {
                    let passed = self.oracles.iter().filter(|r| r.passed).count();
                    let all = passed == self.oracles.len();
                    let title = format!("PTX kernel oracles · {passed}/{} passed", self.oracles.len());
                    result_card(ui, &title, if all { ACCENT } else { RED }, |ui| {
                        for r in &self.oracles {
                            ui.horizontal(|ui| {
                                status_dot(ui, if r.passed { ACCENT } else { RED }, 7.0);
                                ui.label(RichText::new(&r.name).font(mono_font(12.0)).color(TEXT));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.add(egui::Label::new(RichText::new(&r.detail).font(mono_font(11.0)).color(TEXT_DIM)).truncate());
                                });
                            });
                        }
                    });
                }
            });
        });
    }
}

fn result_card(ui: &mut egui::Ui, title: &str, accent: Color32, add: impl FnOnce(&mut egui::Ui)) {
    surface_card().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 6.0;
        ui.label(RichText::new(title.to_uppercase()).font(semibold(10.5)).color(accent));
        ui.add_space(4.0);
        add(ui);
    });
    ui.add_space(12.0);
}
