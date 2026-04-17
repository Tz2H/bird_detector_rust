use eframe::egui;
use rfd::FileDialog;

use crate::startup::StartupIssueLevel;

use super::helpers::source_label;
use super::*;

impl eframe::App for BirdDetectorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_inference_results(ctx);

        if self.state.running {
            let should_process = self
                .last_processed_at
                .map(|last| last.elapsed() >= self.target_frame_interval())
                .unwrap_or(true);

            if should_process {
                self.process_frame(ctx);
            }
        }

        if self.state.running {
            ctx.request_repaint_after(self.target_frame_interval());
        } else {
            ctx.request_repaint_after(Duration::from_millis(250));
        }

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                let (display_width, display_height) = self.effective_frame_size();
                ui.heading(&self.config.app.title);
                ui.separator();
                ui.label(format!("Source: {}", source_label(&self.config.video.source)));
                ui.separator();
                ui.label(format!(
                    "{}x{} @ {:.1} FPS",
                    display_width,
                    display_height,
                    self.effective_target_fps()
                ));
            });
        });

        egui::SidePanel::left("control_panel")
            .default_width(290.0)
            .show(ctx, |ui| {
                ui.heading("Controls");
                if ui
                    .button(if self.state.running { "Stop" } else { "Start" })
                    .clicked()
                {
                    if self.state.running
                        && let Some(storage) = &self.storage
                        && let Err(err) = storage.flush()
                    {
                        self.last_error = Some(format!("storage flush failed: {err}"));
                    }
                    self.state.running = !self.state.running;
                }

                ui.separator();
                ui.label("Video source");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.source_mode, SourceMode::Camera, "Camera");
                    ui.selectable_value(&mut self.source_mode, SourceMode::Video, "Video file");
                });

                match self.source_mode {
                    SourceMode::Camera => {
                        ui.horizontal(|ui| {
                            ui.label("Camera index");
                            ui.add(egui::DragValue::new(&mut self.camera_index_input).speed(1.0));
                        });
                    }
                    SourceMode::Video => {
                        ui.horizontal(|ui| {
                            if ui.button("Import video").clicked()
                                && let Some(path) = FileDialog::new()
                                    .add_filter("video", &["mp4", "mov", "avi", "mkv", "webm"])
                                    .pick_file()
                            {
                                self.video_path_input =
                                    path.as_os_str().to_string_lossy().into_owned();
                            }
                        });
                        ui.text_edit_singleline(&mut self.video_path_input);
                    }
                }

                if ui.button("Apply source").clicked() {
                    self.apply_selected_source_mode();
                }

                ui.separator();
                ui.label("Detection thresholds");
                ui.label(format!(
                    "Confidence: {:.2}",
                    self.config.detection.confidence_threshold
                ));
                ui.label(format!(
                    "NMS IoU: {:.2}",
                    self.config.detection.nms_iou_threshold
                ));
                let focus_labels = if self.config.detection.target_labels.is_empty() {
                    "all".to_string()
                } else {
                    self.config.detection.target_labels.join(", ")
                };
                ui.label(format!("Focus labels: {}", focus_labels));

                ui.separator();
                ui.label("Runtime stats");
                ui.label(format!("FPS: {:.1}", self.state.stats.fps));
                ui.label(format!("Inference: {:.1} ms", self.state.stats.inference_ms));
                ui.label(format!("Queue depth: {}", self.state.stats.queue_depth));
                ui.label(format!("Dropped frames: {}", self.state.stats.dropped_frames));
                ui.label(format!("Stored detections: {}", self.storage_records));
                ui.label(format!("Heatmap peak: {}", self.heatmap_last_max));

                if let Some(path) = &self.storage_output_path {
                    ui.label(format!("Output: {}", path.display()));
                }

                if let Some(texture) = &self.heatmap_texture {
                    let source_size = texture.size_vec2();
                    if source_size.x > 0.0 && source_size.y > 0.0 {
                        let preview_width = 220.0;
                        let preview_height = (preview_width * source_size.y / source_size.x)
                            .max(70.0)
                            .min(140.0);
                        ui.image((texture.id(), egui::vec2(preview_width, preview_height)));
                    }
                }

                ui.separator();
                ui.label(format!("Last frame index: {}", self.last_frame_index));
                ui.label(format!("Detections: {}", self.last_detections.len()));
                for detection in self.last_detections.iter().take(5) {
                    ui.label(format!(
                        "- {} {:.0}% [{:.0},{:.0},{:.0},{:.0}]",
                        detection.label,
                        detection.confidence * 100.0,
                        detection.bbox.x,
                        detection.bbox.y,
                        detection.bbox.width,
                        detection.bbox.height
                    ));
                }

                if let Some(err) = &self.last_error {
                    ui.separator();
                    ui.colored_label(egui::Color32::from_rgb(175, 45, 45), err);
                }

                ui.separator();
                ui.heading("Startup checks");
                if self.startup.issues.is_empty() {
                    ui.colored_label(egui::Color32::from_rgb(30, 120, 55), "Ready");
                } else {
                    for issue in &self.startup.issues {
                        let color = match issue.level {
                            StartupIssueLevel::Error => egui::Color32::from_rgb(175, 45, 45),
                            StartupIssueLevel::Warning => egui::Color32::from_rgb(150, 95, 20),
                        };
                        ui.colored_label(color, &issue.message);
                    }
                }

                ui.separator();
                ui.label(format!(
                    "Uptime: {:.1}s",
                    self.launched_at.elapsed().as_secs_f32()
                ));
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Video Preview");
            ui.add_space(8.0);

            let available = ui.available_size();
            let panel_frame = egui::Frame::canvas(ui.style())
                .fill(egui::Color32::from_rgb(234, 238, 242))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(170, 180, 190)));

            panel_frame.show(ui, |ui| {
                ui.set_min_size(available);

                let canvas_rect = ui.max_rect();
                if let Some(texture) = &self.frame_texture {
                    let texture_size = texture.size_vec2();
                    if texture_size.x > 0.0 && texture_size.y > 0.0 {
                        let scale = (canvas_rect.width() / texture_size.x)
                            .min(canvas_rect.height() / texture_size.y)
                            .max(0.0);
                        let draw_size = texture_size * scale;
                        let draw_rect =
                            egui::Align2::CENTER_CENTER.align_size_within_rect(draw_size, canvas_rect);

                        ui.painter().image(
                            texture.id(),
                            draw_rect,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );

                        if let Some((frame_width, frame_height)) = self.last_frame_size {
                            self.draw_detection_boxes(ui.painter(), draw_rect, frame_width, frame_height);
                        }
                    }
                } else {
                    ui.vertical_centered(|ui| {
                        ui.add_space((available.y * 0.35).max(0.0));
                        ui.label("Waiting for first frame...");
                    });
                }
            });
        });
    }
}
