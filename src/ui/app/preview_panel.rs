use eframe::egui;

use super::*;

impl BirdDetectorApp {
    pub(super) fn render_preview_panel(&self, ctx: &egui::Context) {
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
