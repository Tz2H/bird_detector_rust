use eframe::egui;

use super::helpers::source_label;
use super::view_widgets::status_chip;
use super::*;

impl BirdDetectorApp {
    pub(super) fn render_top_bar(&self, ctx: &egui::Context) {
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
}
