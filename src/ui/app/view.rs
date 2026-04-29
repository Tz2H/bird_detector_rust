use eframe::egui;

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
}
