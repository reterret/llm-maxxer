use super::*;
use crate::worker::WorkerCmd;
use crate::LmxApp;

impl LmxApp {
    pub(crate) fn ui_server(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().id_salt("server_page").auto_shrink([false, false]).show(ui, |ui| {
            column(ui, 900.0, |ui| {
                page_header(ui, "OpenAI-Compatible API Server", "Use the loaded model from other apps: /v1/chat/completions, /v1/models, /health and /stats.", |_| {});
                surface_card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        if self.srv_running {
                            pill(ui, "LISTENING", LIME, LIME_SOFT);
                            ui.label(RichText::new(format!("http://{}", self.srv_addr)).font(mono_font(13.0)).color(CYAN));
                            ui.label(RichText::new(format!("{} requests", self.srv_requests)).font(body_font(12.5)).color(TEXT_SEC));
                        } else {
                            pill(ui, "STOPPED", TEXT_SEC, SURFACE_HI);
                            if self.loaded.is_none() {
                                ui.label(RichText::new("Load a model first to enable the server.").font(body_font(12.5)).color(RUST));
                            }
                        }
                    });
                    ui.add_space(10.0);
                    bar(ui, 32.0, |ui| {
                        ui.label(RichText::new("Host").font(body_font(13.0)).color(TEXT_SEC));
                        ui.add_enabled(!self.srv_running, egui::TextEdit::singleline(&mut self.srv_host).desired_width(130.0).min_size(Vec2::new(0.0, 30.0)).vertical_align(egui::Align::Center));
                        ui.add_space(8.0);
                        ui.label(RichText::new("Port").font(body_font(13.0)).color(TEXT_SEC));
                        ui.add_enabled(!self.srv_running, egui::DragValue::new(&mut self.srv_port).range(1024..=65535));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if self.srv_running {
                                if danger_button(ui, "Stop Server", 112.0).clicked() {
                                    self.worker.send(WorkerCmd::StopServer);
                                }
                            } else {
                                let ready = self.loaded.is_some() && !self.generating;
                                if ui.add_enabled_ui(ready, |ui| primary_button(ui, "Start Server", 112.0)).inner.clicked() {
                                    self.worker.send(WorkerCmd::StartServer { host: self.srv_host.clone(), port: self.srv_port });
                                }
                            }
                        });
                    });
                    if let Some(e) = &self.srv_error {
                        ui.add_space(6.0);
                        ui.label(RichText::new(e).font(body_font(13.0)).color(RED));
                    }
                });

                ui.add_space(10.0);
                let (host, port) = (&self.srv_host, self.srv_port);
                let curl = format!(
                    "curl http://{host}:{port}/v1/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -d '{{\"messages\":[{{\"role\":\"user\",\"content\":\"What is the capital of France?\"}}],\"max_tokens\":128}}'"
                );
                let python = format!(
                    "from openai import OpenAI\nclient = OpenAI(base_url=\"http://{host}:{port}/v1\", api_key=\"local\")\nr = client.chat.completions.create(model=\"local\", messages=[{{\"role\":\"user\",\"content\":\"Hello!\"}}])\nprint(r.choices[0].message.content)"
                );
                for (title, code) in [("cURL", curl), ("Python OpenAI SDK", python)] {
                    surface_card().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        bar(ui, 30.0, |ui| {
                            ui.label(RichText::new(title).font(semibold(13.0)).color(TEXT));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ghost_button(ui, if self.is_copied(title) { "Copied" } else { "Copy" }).clicked() {
                                    self.copy_with_feedback(ui.ctx(), title.into(), code.clone());
                                }
                            });
                        });
                        ui.add_space(2.0);
                        ui.add(egui::Label::new(RichText::new(code).font(mono_font(12.0)).color(CYAN)).selectable(true).wrap());
                    });
                    ui.add_space(8.0);
                }

                if !self.srv_logs.is_empty() {
                    ui.add_space(6.0);
                    section_title(ui, "Request log");
                    ui.add_space(4.0);
                    surface_card().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        egui::ScrollArea::vertical().id_salt("srv_log").max_height(200.0).stick_to_bottom(true).show(ui, |ui| {
                            for line in &self.srv_logs {
                                ui.label(RichText::new(line).font(mono_font(12.0)).color(TEXT_SEC));
                            }
                        });
                    });
                }
                ui.add_space(24.0);
            });
        });
    }
}
