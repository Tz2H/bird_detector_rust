use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui;

use crate::config::VideoSource;

use super::ABSOLUTE_MAX_INFERENCE_WORKERS;

pub(super) fn configure_visuals(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::light();
    style.spacing.item_spacing = egui::vec2(10.0, 10.0);
    style.spacing.button_padding = egui::vec2(12.0, 10.0);
    style.spacing.window_margin = egui::Margin::symmetric(16, 14);
    style.spacing.menu_margin = egui::Margin::symmetric(10, 8);
    style.visuals.panel_fill = egui::Color32::from_rgb(244, 248, 252);
    style.visuals.window_fill = egui::Color32::from_rgb(252, 253, 255);
    style.visuals.faint_bg_color = egui::Color32::from_rgb(236, 242, 248);
    style.visuals.extreme_bg_color = egui::Color32::from_rgb(228, 236, 246);
    style.visuals.code_bg_color = egui::Color32::from_rgb(231, 238, 246);
    style.visuals.override_text_color = Some(egui::Color32::from_rgb(32, 42, 55));
    style.visuals.hyperlink_color = egui::Color32::from_rgb(0, 123, 184);
    style.visuals.window_corner_radius = egui::CornerRadius::same(14);
    style.visuals.menu_corner_radius = egui::CornerRadius::same(10);
    style.visuals.window_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(205, 216, 228));
    style.visuals.selection.bg_fill = egui::Color32::from_rgb(28, 153, 206);
    style.visuals.selection.stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(238, 248, 255));

    style.visuals.widgets.noninteractive.corner_radius = egui::CornerRadius::same(10);
    style.visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(244, 248, 252);
    style.visuals.widgets.noninteractive.weak_bg_fill = egui::Color32::from_rgb(238, 244, 250);
    style.visuals.widgets.noninteractive.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(211, 222, 233));

    style.visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(10);
    style.visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(238, 245, 251);
    style.visuals.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(232, 240, 248);
    style.visuals.widgets.inactive.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(204, 216, 229));
    style.visuals.widgets.inactive.fg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(34, 46, 62));

    style.visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(10);
    style.visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(226, 239, 250);
    style.visuals.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(218, 233, 247);
    style.visuals.widgets.hovered.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(104, 166, 206));

    style.visuals.widgets.active.corner_radius = egui::CornerRadius::same(10);
    style.visuals.widgets.active.bg_fill = egui::Color32::from_rgb(13, 137, 190);
    style.visuals.widgets.active.weak_bg_fill = egui::Color32::from_rgb(13, 137, 190);
    style.visuals.widgets.active.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(8, 111, 154));
    style.visuals.widgets.active.fg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(245, 251, 255));

    style.visuals.widgets.open.corner_radius = egui::CornerRadius::same(10);
    style.visuals.widgets.open.bg_fill = egui::Color32::from_rgb(232, 244, 254);
    style.visuals.widgets.open.weak_bg_fill = egui::Color32::from_rgb(226, 239, 250);

    use egui::{FontFamily, FontId, TextStyle};
    style.text_styles = BTreeMap::from([
        (
            TextStyle::Heading,
            FontId::new(24.0, FontFamily::Proportional),
        ),
        (TextStyle::Body, FontId::new(14.5, FontFamily::Proportional)),
        (
            TextStyle::Button,
            FontId::new(14.0, FontFamily::Proportional),
        ),
        (
            TextStyle::Small,
            FontId::new(12.0, FontFamily::Proportional),
        ),
        (
            TextStyle::Monospace,
            FontId::new(13.0, FontFamily::Monospace),
        ),
    ]);
    ctx.set_style(style);
}

pub(super) fn source_label(source: &VideoSource) -> String {
    match source {
        VideoSource::Camera { index } => format!("Camera #{}", index),
        VideoSource::File { path } => format!("File {}", path.display()),
    }
}

pub(super) fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

pub(super) fn heatmap_rgb(value: u8) -> [u8; 3] {
    let t = value as f32 / 255.0;
    let r = (255.0 * t).round() as u8;
    let g = (255.0 * (1.0 - (2.0 * (t - 0.5).abs())).max(0.0)).round() as u8;
    let b = (255.0 * (1.0 - t)).round() as u8;
    [r, g, b]
}

pub(super) fn parse_path_input(input: &str) -> Option<PathBuf> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }

    let path = Path::new(trimmed);
    Some(path.to_path_buf())
}

pub(super) fn recommended_inference_worker_count(max_configured_workers: usize) -> usize {
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let workers = if cpu_cores >= 12 {
        3
    } else if cpu_cores >= 6 {
        2
    } else {
        1
    };

    workers.clamp(
        1,
        max_configured_workers.clamp(1, ABSOLUTE_MAX_INFERENCE_WORKERS),
    )
}
