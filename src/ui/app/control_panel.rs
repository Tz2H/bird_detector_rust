use eframe::egui;
use rfd::FileDialog;

use crate::startup::StartupIssueLevel;

use super::view_widgets::{metric_row, section_card};
use super::*;

impl BirdDetectorApp {
    pub(super) fn render_control_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("control_panel")
            .default_width(328.0)
            .min_width(288.0)
            .frame(
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(246, 250, 254))
                    .stroke(egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgb(210, 221, 233),
                    ))
                    .inner_margin(egui::Margin::symmetric(12, 12)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.render_session_section(ui);
                        self.render_video_source_section(ui);
                        self.render_detection_config_section(ui);
                        self.render_runtime_section(ui);
                        self.render_recent_detections_section(ui);
                        self.render_startup_checks_section(ui);
                        self.render_last_error_section(ui);
                    });
            });
    }

    fn render_session_section(&mut self, ui: &mut egui::Ui) {
        section_card(ui, "Session", |ui| {
            let running = self.state.running;
            let (button_text, button_fill, button_stroke) = if running {
                (
                    "Stop detection",
                    egui::Color32::from_rgb(189, 74, 72),
                    egui::Color32::from_rgb(150, 52, 51),
                )
            } else {
                (
                    "Start detection",
                    egui::Color32::from_rgb(18, 143, 110),
                    egui::Color32::from_rgb(13, 109, 86),
                )
            };

            if ui
                .add_sized(
                    [ui.available_width(), 38.0],
                    egui::Button::new(
                        egui::RichText::new(button_text)
                            .strong()
                            .color(egui::Color32::from_rgb(244, 251, 255)),
                    )
                    .fill(button_fill)
                    .stroke(egui::Stroke::new(1.0, button_stroke)),
                )
                .clicked()
            {
                if self.state.running
                    && let Err(err) = self.flush_storage_now()
                {
                    self.last_error = Some(format!("storage flush failed: {err}"));
                }
                self.state.running = !self.state.running;
            }

            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(format!(
                    "Uptime: {:.1}s",
                    self.launched_at.elapsed().as_secs_f32()
                ))
                .monospace()
                .color(egui::Color32::from_rgb(77, 96, 117)),
            );
        });
    }

    fn render_video_source_section(&mut self, ui: &mut egui::Ui) {
        section_card(ui, "Video Source", |ui| {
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
                    if ui.button("Import video").clicked()
                        && let Some(path) = FileDialog::new()
                            .add_filter("video", &["mp4", "mov", "avi", "mkv", "webm"])
                            .pick_file()
                    {
                        self.video_path_input = path.as_os_str().to_string_lossy().into_owned();
                    }
                    ui.text_edit_singleline(&mut self.video_path_input);
                }
            }

            if ui
                .add_sized(
                    [ui.available_width(), 34.0],
                    egui::Button::new(egui::RichText::new("Apply source").strong())
                        .fill(egui::Color32::from_rgb(227, 238, 248)),
                )
                .clicked()
            {
                self.apply_selected_source_mode();
            }
        });
    }

    fn render_detection_config_section(&self, ui: &mut egui::Ui) {
        section_card(ui, "Detection Config", |ui| {
            let focus_labels = if self.config.detection.target_labels.is_empty() {
                "all".to_string()
            } else {
                self.config.detection.target_labels.join(", ")
            };

            metric_row(
                ui,
                "Confidence threshold",
                format!("{:.2}", self.config.detection.confidence_threshold),
            );
            metric_row(
                ui,
                "NMS IoU threshold",
                format!("{:.2}", self.config.detection.nms_iou_threshold),
            );
            metric_row(ui, "Focus labels", focus_labels);
        });
    }

    fn render_runtime_section(&self, ui: &mut egui::Ui) {
        section_card(ui, "Runtime", |ui| {
            metric_row(ui, "FPS", format!("{:.1}", self.state.stats.fps));
            metric_row(
                ui,
                "Inference latency",
                format!("{:.1} ms", self.state.stats.inference_ms),
            );
            metric_row(
                ui,
                "Preview FPS cap (adaptive)",
                format!("{:.1}", self.adaptive_preview_fps_cap()),
            );
            metric_row(
                ui,
                "Preview downscale",
                format!("x{}", self.preview_downscale_divisor()),
            );
            metric_row(ui, "Queue depth", self.state.stats.queue_depth.to_string());
            metric_row(
                ui,
                "Dropped frames",
                self.state.stats.dropped_frames.to_string(),
            );
            metric_row(ui, "Stored detections", self.storage_records.to_string());
            metric_row(ui, "Heatmap peak", self.heatmap_last_max.to_string());
            metric_row(
                ui,
                "UI frame p50 / p95",
                format!(
                    "{:.1} / {:.1} ms",
                    self.ui_frame_latency_p50(),
                    self.ui_frame_latency_p95()
                ),
            );
            metric_row(
                ui,
                "Capture p50 / p95",
                format!(
                    "{:.1} / {:.1} ms",
                    self.capture_latency_p50(),
                    self.capture_latency_p95()
                ),
            );
            metric_row(
                ui,
                "Upload p50 / p95",
                format!(
                    "{:.1} / {:.1} ms",
                    self.texture_upload_latency_p50(),
                    self.texture_upload_latency_p95()
                ),
            );
            metric_row(
                ui,
                "Flush p50 / p95",
                format!(
                    "{:.1} / {:.1} ms",
                    self.flush_latency_p50(),
                    self.flush_latency_p95()
                ),
            );

            if let Some(path) = &self.storage_output_path {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(path.display().to_string())
                        .small()
                        .monospace()
                        .color(egui::Color32::from_rgb(94, 111, 128)),
                );
            }

            if let Some(texture) = &self.heatmap_texture {
                let source_size = texture.size_vec2();
                if source_size.x > 0.0 && source_size.y > 0.0 {
                    let preview_width = 220.0;
                    let preview_height =
                        (preview_width * source_size.y / source_size.x).clamp(70.0, 140.0);
                    ui.add_space(6.0);
                    egui::Frame::new()
                        .fill(egui::Color32::from_rgb(231, 239, 247))
                        .stroke(egui::Stroke::new(
                            1.0,
                            egui::Color32::from_rgb(194, 208, 223),
                        ))
                        .corner_radius(9)
                        .inner_margin(6)
                        .show(ui, |ui| {
                            ui.image((texture.id(), egui::vec2(preview_width, preview_height)));
                        });
                }
            }
        });
    }

    fn render_recent_detections_section(&self, ui: &mut egui::Ui) {
        section_card(ui, "Recent Detections", |ui| {
            metric_row(ui, "Last frame", self.last_frame_index.to_string());
            metric_row(
                ui,
                "Detections in frame",
                self.last_detections.len().to_string(),
            );
            ui.add_space(2.0);
            egui::ScrollArea::vertical()
                .auto_shrink([false, true])
                .max_height(120.0)
                .show(ui, |ui| {
                    for detection in self.last_detections.iter().take(8) {
                        ui.label(format!(
                            "{} {:>3.0}% [{:.0},{:.0},{:.0},{:.0}]",
                            detection.label,
                            detection.confidence * 100.0,
                            detection.bbox.x,
                            detection.bbox.y,
                            detection.bbox.width,
                            detection.bbox.height
                        ));
                    }
                    if self.last_detections.is_empty() {
                        ui.label(
                            egui::RichText::new("No detections yet")
                                .italics()
                                .color(egui::Color32::from_rgb(112, 128, 146)),
                        );
                    }
                });
        });
    }

    fn render_startup_checks_section(&self, ui: &mut egui::Ui) {
        section_card(ui, "Startup Checks", |ui| {
            if self.startup.issues.is_empty() {
                ui.label(
                    egui::RichText::new("All checks passed")
                        .strong()
                        .color(egui::Color32::from_rgb(26, 120, 78)),
                );
            } else {
                for issue in &self.startup.issues {
                    let (dot, text) = match issue.level {
                        StartupIssueLevel::Error => (
                            egui::Color32::from_rgb(184, 64, 61),
                            egui::Color32::from_rgb(156, 47, 45),
                        ),
                        StartupIssueLevel::Warning => (
                            egui::Color32::from_rgb(191, 128, 27),
                            egui::Color32::from_rgb(158, 102, 12),
                        ),
                    };
                    ui.horizontal(|ui| {
                        ui.colored_label(dot, "●");
                        ui.colored_label(text, &issue.message);
                    });
                }
            }
        });
    }

    fn render_last_error_section(&self, ui: &mut egui::Ui) {
        if let Some(err) = &self.last_error {
            section_card(ui, "Last Error", |ui| {
                ui.colored_label(egui::Color32::from_rgb(176, 57, 57), err);
            });
        }
    }
}
