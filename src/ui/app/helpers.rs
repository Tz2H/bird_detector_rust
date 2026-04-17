use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui;

use crate::config::VideoSource;

use super::MAX_INFERENCE_WORKERS;

pub(super) fn configure_visuals(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::light();
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(12.0, 8.0);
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

pub(super) fn recommended_inference_worker_count() -> usize {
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

    workers.clamp(1, MAX_INFERENCE_WORKERS)
}
