use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::*;

impl BirdDetectorApp {
    pub(super) fn note_ui_frame_latency(&mut self, frame_ms: f32) {
        self.ui_frame_latency_ms.record(frame_ms);
        let should_adjust = self
            .last_adaptive_adjust_at
            .map(|last| last.elapsed() >= Duration::from_secs(1))
            .unwrap_or(true);

        if !should_adjust {
            return;
        }

        let base_cap = self.config.performance.preview_fps_cap as f32;
        let ui_p95 = self.ui_frame_latency_ms.p95();
        if ui_p95 > 25.0 {
            self.adaptive_preview_fps_cap = (self.adaptive_preview_fps_cap - 2.0).max(15.0);
            self.preview_downscale_divisor =
                (self.preview_downscale_divisor + 1).min(MAX_PREVIEW_DOWNSCALE_DIVISOR);
        } else if ui_p95 < 16.0 {
            self.adaptive_preview_fps_cap = (self.adaptive_preview_fps_cap + 1.0).min(base_cap);
            self.preview_downscale_divisor =
                self.preview_downscale_divisor.saturating_sub(1).max(1);
        }
        self.capture_worker
            .preview_downscale_divisor
            .store(self.preview_downscale_divisor, Ordering::Relaxed);
        self.last_adaptive_adjust_at = Some(Instant::now());
    }

    pub(super) fn adaptive_preview_fps_cap(&self) -> f32 {
        self.adaptive_preview_fps_cap
    }

    pub(super) fn preview_downscale_divisor(&self) -> u32 {
        self.preview_downscale_divisor
    }

    pub(super) fn capture_latency_p50(&self) -> f32 {
        self.capture_latency_ms.p50()
    }

    pub(super) fn capture_latency_p95(&self) -> f32 {
        self.capture_latency_ms.p95()
    }

    pub(super) fn texture_upload_latency_p50(&self) -> f32 {
        self.texture_upload_latency_ms.p50()
    }

    pub(super) fn texture_upload_latency_p95(&self) -> f32 {
        self.texture_upload_latency_ms.p95()
    }

    pub(super) fn flush_latency_p50(&self) -> f32 {
        self.flush_latency_ms.p50()
    }

    pub(super) fn flush_latency_p95(&self) -> f32 {
        self.flush_latency_ms.p95()
    }

    pub(super) fn ui_frame_latency_p50(&self) -> f32 {
        self.ui_frame_latency_ms.p50()
    }

    pub(super) fn ui_frame_latency_p95(&self) -> f32 {
        self.ui_frame_latency_ms.p95()
    }
}
