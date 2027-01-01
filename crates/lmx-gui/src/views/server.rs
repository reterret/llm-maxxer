use super::*;
use crate::worker::WorkerCmd;
use crate::code::highlight_code_layout;
use crate::LmxApp;

impl LmxApp {
    pub(crate) fn ui_server(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().id_salt("server_page").auto_shrink([false, false]).show(ui, |ui| {
            column(ui, 900.0, |ui| {
                page_header(ui, "API server", "Connect other apps to your local model through the OpenAI-compatible API.", |_| {});
                surface_card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        if self.srv_running {
                            pill(ui, "LISTENING", ACCENT, ACCENT_SOFT);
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
                                let local = matches!(self.srv_host.as_str(), "127.0.0.1" | "localhost" | "0.0.0.0");
                                if ui.add_enabled_ui(local, |ui| secondary_button(ui, "Open LMBot", 112.0))
                                    .inner.on_hover_text("LMBot connects through 127.0.0.1").clicked()
                                {
                                    let launch = std::env::current_exe().and_then(|exe| {
                                        let bot = exe.with_file_name(format!("lmbot{}", std::env::consts::EXE_SUFFIX));
                                        std::process::Command::new(bot).arg("--port").arg(self.srv_port.to_string()).spawn()
                                    });
                                    self.srv_error = launch.err().map(|e| format!("Could not open LMBot. Build lmbot next to the desktop app. {e}"));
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
                surface_card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Endpoints").font(semibold(13.0)).color(TEXT));
                    for (method, path, note) in [
                        ("POST", "/v1/chat/completions", "Chat replies, with optional streaming"),
                        ("GET", "/v1/models", "The loaded model"),
                        ("GET", "/stats", "Memory use and the last generation"),
                        ("GET", "/health", "Liveness check"),
                    ] {
                        bar(ui, 22.0, |ui| {
                            let color = if method == "POST" { RUST } else { CYAN };
                            ui.allocate_ui_with_layout(Vec2::new(40.0, 20.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                ui.set_min_width(40.0);
                                ui.label(RichText::new(method).font(mono_font(11.0)).color(color));
                            });
                            ui.label(RichText::new(path).font(mono_font(12.0)).color(TEXT));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.add(egui::Label::new(RichText::new(note).font(body_font(12.0)).color(TEXT_DIM)).truncate());
                            });
                        });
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
                for (title, lang, code) in [("cURL", "bash", curl), ("Python OpenAI SDK", "python", python)] {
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
                        let mut job = highlight_code_layout(&code, lang, mono_font(12.0));
                        job.wrap.max_width = ui.available_width();
                        ui.add(egui::Label::new(job).selectable(true).wrap());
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
