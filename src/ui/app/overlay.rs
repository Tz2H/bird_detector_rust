use eframe::egui;

use super::*;

impl BirdDetectorApp {
    pub(super) fn draw_detection_boxes(
        &self,
        painter: &egui::Painter,
        draw_rect: egui::Rect,
        frame_width: u32,
        frame_height: u32,
    ) {
        if frame_width == 0 || frame_height == 0 {
            return;
        }

        let x_scale = draw_rect.width() / frame_width as f32;
        let y_scale = draw_rect.height() / frame_height as f32;
        let stroke = egui::Stroke::new(2.0, egui::Color32::from_rgb(22, 185, 230));

        for detection in &self.last_detections {
            let x1 = draw_rect.left() + detection.bbox.x * x_scale;
            let y1 = draw_rect.top() + detection.bbox.y * y_scale;
            let x2 = draw_rect.left() + (detection.bbox.x + detection.bbox.width) * x_scale;
            let y2 = draw_rect.top() + (detection.bbox.y + detection.bbox.height) * y_scale;

            let rect = egui::Rect::from_min_max(egui::pos2(x1, y1), egui::pos2(x2, y2));
            painter.rect_filled(
                rect,
                6,
                egui::Color32::from_rgba_premultiplied(23, 168, 208, 26),
            );
            painter.rect_stroke(rect, 6, stroke, egui::StrokeKind::Outside);

            let label = format!("{} {:.0}%", detection.label, detection.confidence * 100.0);
            let label_pos = egui::pos2(x1, (y1 - 4.0).max(draw_rect.top() + 14.0));
            let text_size = egui::vec2((label.len() as f32 * 7.5).max(72.0), 18.0);
            let label_rect =
                egui::Rect::from_min_size(label_pos + egui::vec2(-4.0, -15.0), text_size);
            painter.rect_filled(
                label_rect,
                6,
                egui::Color32::from_rgba_premultiplied(228, 245, 252, 235),
            );
            painter.rect_stroke(
                label_rect,
                6,
                egui::Stroke::new(1.0, egui::Color32::from_rgb(86, 136, 165)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                label_pos,
                egui::Align2::LEFT_BOTTOM,
                label,
                egui::FontId::proportional(13.0),
                egui::Color32::from_rgb(23, 52, 73),
            );
        }

        let info_badge_rect = egui::Rect::from_min_size(
            draw_rect.left_top() + egui::vec2(8.0, 8.0),
            egui::vec2(196.0, 22.0),
        );
        painter.rect_filled(
            info_badge_rect,
            8,
            egui::Color32::from_rgba_premultiplied(224, 239, 251, 220),
        );
        painter.rect_stroke(
            info_badge_rect,
            8,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(117, 155, 181)),
            egui::StrokeKind::Inside,
        );
        painter.text(
            draw_rect.left_top() + egui::vec2(14.0, 12.0),
            egui::Align2::LEFT_TOP,
            format!(
                "Frame {} | {} detection(s)",
                self.last_frame_index,
                self.last_detections.len()
            ),
            egui::FontId::proportional(13.0),
            egui::Color32::from_rgb(28, 56, 78),
        );
    }
}
