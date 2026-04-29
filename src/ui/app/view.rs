use eframe::egui;
use rfd::FileDialog;

use crate::startup::StartupIssueLevel;

use super::helpers::source_label;
use super::*;

impl eframe::App for BirdDetectorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let ui_started = Instant::now();
        self.handle_inference_results(ctx);
        self.poll_capture_events();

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

        self.paint_background(ctx);
        self.render_top_bar(ctx);
        self.render_control_panel(ctx);
        self.render_preview_panel(ctx);
        self.note_ui_frame_latency(ui_started.elapsed().as_secs_f64() as f32 * 1000.0);
    }
}

impl BirdDetectorApp {
    fn paint_background(&self, ctx: &egui::Context) {
        let rect = ctx.screen_rect();
        let painter = ctx.layer_painter(egui::LayerId::background());

        painter.rect_filled(rect, 0, egui::Color32::from_rgb(236, 243, 250));
        painter.circle_filled(
            rect.left_top() + egui::vec2(rect.width() * 0.2, rect.height() * 0.05),
            rect.width().max(rect.height()) * 0.35,
            egui::Color32::from_rgba_premultiplied(183, 214, 240, 70),
        );
        painter.circle_filled(
            rect.right_bottom() - egui::vec2(rect.width() * 0.12, rect.height() * 0.18),
            rect.width().max(rect.height()) * 0.28,
            egui::Color32::from_rgba_premultiplied(122, 168, 208, 50),
        );
    }

    fn render_top_bar(&self, ctx: &egui::Context) {
        let (display_width, display_height) = self.effective_frame_size();
        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(20, 34, 52))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(35, 58, 82)))
                    .inner_margin(egui::Margin::symmetric(16, 12)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        egui::RichText::new(&self.config.app.title)
                            .strong()
                            .size(24.0)
                            .color(egui::Color32::from_rgb(240, 247, 252)),
                    );
                    ui.add_space(8.0);

                    status_chip(
                        ui,
                        "Source",
                        source_label(&self.config.video.source),
                        egui::Color32::from_rgb(40, 63, 88),
                        egui::Color32::from_rgb(210, 228, 245),
                    );
                    status_chip(
                        ui,
                        "Stream",
                        format!(
                            "{}x{} @ {:.1} FPS",
                            display_width,
                            display_height,
                            self.effective_target_fps()
                        ),
                        egui::Color32::from_rgb(47, 77, 96),
                        egui::Color32::from_rgb(220, 236, 249),
                    );

                    let (state_bg, state_fg, state_text) = if self.state.running {
                        (
                            egui::Color32::from_rgb(18, 112, 88),
                            egui::Color32::from_rgb(222, 252, 241),
                            "Running",
                        )
                    } else {
                        (
                            egui::Color32::from_rgb(138, 102, 24),
                            egui::Color32::from_rgb(255, 244, 210),
                            "Paused",
                        )
                    };
                    status_chip(ui, "State", state_text.to_string(), state_bg, state_fg);
                });
            });
    }

    fn render_control_panel(&mut self, ctx: &egui::Context) {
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
                                if self.state.running {
                                    if let Err(err) = self.flush_storage_now() {
                                        self.last_error =
                                            Some(format!("storage flush failed: {err}"));
                                    }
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

                        section_card(ui, "Video Source", |ui| {
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut self.source_mode,
                                    SourceMode::Camera,
                                    "Camera",
                                );
                                ui.selectable_value(
                                    &mut self.source_mode,
                                    SourceMode::Video,
                                    "Video file",
                                );
                            });

                            match self.source_mode {
                                SourceMode::Camera => {
                                    ui.horizontal(|ui| {
                                        ui.label("Camera index");
                                        ui.add(
                                            egui::DragValue::new(&mut self.camera_index_input)
                                                .speed(1.0),
                                        );
                                    });
                                }
                                SourceMode::Video => {
                                    if ui.button("Import video").clicked()
                                        && let Some(path) = FileDialog::new()
                                            .add_filter(
                                                "video",
                                                &["mp4", "mov", "avi", "mkv", "webm"],
                                            )
                                            .pick_file()
                                    {
                                        self.video_path_input =
                                            path.as_os_str().to_string_lossy().into_owned();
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
                                    let preview_height = (preview_width * source_size.y
                                        / source_size.x)
                                        .max(70.0)
                                        .min(140.0);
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
                                            ui.image((
                                                texture.id(),
                                                egui::vec2(preview_width, preview_height),
                                            ));
                                        });
                                }
                            }
                        });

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

                        if let Some(err) = &self.last_error {
                            section_card(ui, "Last Error", |ui| {
                                ui.colored_label(egui::Color32::from_rgb(176, 57, 57), err);
                            });
                        }
                    });
            });
    }

    fn render_preview_panel(&self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(239, 245, 251))
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Live Preview")
                            .size(22.0)
                            .strong()
                            .color(egui::Color32::from_rgb(34, 50, 68)),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (bg, fg, text) = if self.state.running {
                            (
                                egui::Color32::from_rgb(219, 248, 237),
                                egui::Color32::from_rgb(18, 112, 88),
                                "RUNNING",
                            )
                        } else {
                            (
                                egui::Color32::from_rgb(255, 240, 214),
                                egui::Color32::from_rgb(156, 102, 12),
                                "PAUSED",
                            )
                        };
                        egui::Frame::new()
                            .fill(bg)
                            .stroke(egui::Stroke::new(1.0, fg.gamma_multiply(0.5)))
                            .corner_radius(255)
                            .inner_margin(egui::Margin::symmetric(10, 4))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(text)
                                        .size(12.0)
                                        .strong()
                                        .color(fg)
                                        .monospace(),
                                );
                            });
                    });
                });
                ui.add_space(8.0);

                let panel_frame = egui::Frame::new()
                    .fill(egui::Color32::from_rgb(14, 25, 38))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(53, 78, 105)))
                    .corner_radius(14)
                    .inner_margin(8);

                let available = ui.available_size();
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
                            let draw_rect = egui::Align2::CENTER_CENTER
                                .align_size_within_rect(draw_size, canvas_rect);

                            ui.painter().image(
                                texture.id(),
                                draw_rect,
                                egui::Rect::from_min_max(
                                    egui::pos2(0.0, 0.0),
                                    egui::pos2(1.0, 1.0),
                                ),
                                egui::Color32::WHITE,
                            );

                            if let Some((frame_width, frame_height)) = self.last_frame_size {
                                self.draw_detection_boxes(
                                    ui.painter(),
                                    draw_rect,
                                    frame_width,
                                    frame_height,
                                );
                            }
                        }
                    } else {
                        ui.painter().text(
                            canvas_rect.center() + egui::vec2(0.0, -10.0),
                            egui::Align2::CENTER_CENTER,
                            "Waiting for first frame",
                            egui::FontId::proportional(19.0),
                            egui::Color32::from_rgb(197, 214, 230),
                        );
                        ui.painter().text(
                            canvas_rect.center() + egui::vec2(0.0, 16.0),
                            egui::Align2::CENTER_CENTER,
                            "Press Start to begin capture",
                            egui::FontId::proportional(14.0),
                            egui::Color32::from_rgb(137, 163, 186),
                        );
                    }
                });
            });
    }
}

fn section_card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(egui::Color32::from_rgb(252, 254, 255))
        .stroke(egui::Stroke::new(
            1.0,
            egui::Color32::from_rgb(205, 217, 230),
        ))
        .corner_radius(12)
        .inner_margin(egui::Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(title)
                    .strong()
                    .size(15.0)
                    .color(egui::Color32::from_rgb(36, 54, 74)),
            );
            ui.add_space(8.0);
            add_contents(ui);
        });
    ui.add_space(10.0);
}

fn metric_row(ui: &mut egui::Ui, label: &str, value: String) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).color(egui::Color32::from_rgb(82, 101, 121)));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(value)
                    .monospace()
                    .strong()
                    .color(egui::Color32::from_rgb(36, 54, 73)),
            );
        });
    });
}

fn status_chip(
    ui: &mut egui::Ui,
    label: &str,
    value: String,
    background: egui::Color32,
    foreground: egui::Color32,
) {
    egui::Frame::new()
        .fill(background)
        .stroke(egui::Stroke::new(1.0, background.gamma_multiply(0.85)))
        .corner_radius(255)
        .inner_margin(egui::Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(label)
                        .size(11.0)
                        .color(foreground.gamma_multiply(0.85)),
                );
                ui.label(
                    egui::RichText::new(value)
                        .size(12.5)
                        .strong()
                        .color(foreground),
                );
            });
        });
}
