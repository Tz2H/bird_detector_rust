use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::AtomicU32;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use eframe::egui;

use crate::app_state::AppState;
use crate::config::AppConfig;
use crate::detector::types::DetectionResult;
use crate::heatmap::accumulator::HeatmapAccumulator;
use crate::startup::StartupChecks;
use crate::storage::writer::JsonStorage;
use crate::video::frame::{FrameMetadata, VideoFrame};

const MAX_INFERENCE_SUBMIT_FPS: f32 = 12.0;
const MAX_INFERENCE_OUTPUTS_PER_TICK: usize = 2;
const HEATMAP_TEXTURE_UPDATE_INTERVAL: Duration = Duration::from_millis(125);
const ABSOLUTE_MAX_INFERENCE_WORKERS: usize = 2;
const LATENCY_WINDOW_CAPACITY: usize = 240;
const MAX_PREVIEW_DOWNSCALE_DIVISOR: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceMode {
    Camera,
    Video,
}

#[derive(Debug)]
struct InferenceTask {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    meta: FrameMetadata,
}

#[derive(Debug)]
struct CapturedFrame {
    frame: VideoFrame,
    capture_ms: f32,
    preview_width: u32,
    preview_height: u32,
    preview_rgba: Vec<u8>,
}

#[derive(Debug)]
struct InferenceOutput {
    frame_width: u32,
    frame_height: u32,
    detections: Vec<DetectionResult>,
    inference_ms: f32,
    error: Option<String>,
}

#[derive(Debug)]
enum CaptureEvent {
    EndOfStream,
    Error(String),
}

#[derive(Debug)]
struct CaptureWorker {
    latest_frame: Arc<Mutex<Option<CapturedFrame>>>,
    event_rx: Receiver<CaptureEvent>,
    preview_downscale_divisor: Arc<AtomicU32>,
    stop_tx: Option<Sender<()>>,
    join_handle: Option<JoinHandle<()>>,
}

#[derive(Debug)]
struct LatencyWindow {
    samples: VecDeque<f32>,
}

impl LatencyWindow {
    fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(LATENCY_WINDOW_CAPACITY),
        }
    }

    fn record(&mut self, value_ms: f32) {
        if !value_ms.is_finite() {
            return;
        }
        if self.samples.len() == LATENCY_WINDOW_CAPACITY {
            let _ = self.samples.pop_front();
        }
        self.samples.push_back(value_ms.max(0.0));
    }

    fn p50(&self) -> f32 {
        self.percentile(0.50)
    }

    fn p95(&self) -> f32 {
        self.percentile(0.95)
    }

    fn percentile(&self, p: f32) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<f32> = self.samples.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let idx = ((sorted.len() as f32 - 1.0) * p.clamp(0.0, 1.0)).round() as usize;
        sorted[idx]
    }
}

pub struct BirdDetectorApp {
    config: AppConfig,
    startup: StartupChecks,
    state: AppState,
    launched_at: Instant,
    session_id: String,
    source_mode: SourceMode,
    camera_index_input: i32,
    video_path_input: String,
    source_reported_fps: Option<f32>,
    source_reported_resolution: Option<(u32, u32)>,
    capture_worker: CaptureWorker,
    pending_inference_task: Arc<Mutex<Option<InferenceTask>>>,
    inference_notify: Arc<Condvar>,
    inference_rx: Receiver<InferenceOutput>,
    storage: Option<JsonStorage>,
    storage_output_path: Option<PathBuf>,
    storage_records: usize,
    last_inference_submit_at: Option<Instant>,
    heatmap: HeatmapAccumulator,
    heatmap_texture: Option<egui::TextureHandle>,
    heatmap_last_max: u8,
    heatmap_dirty: bool,
    last_heatmap_texture_update: Option<Instant>,
    frame_texture: Option<egui::TextureHandle>,
    last_frame_size: Option<(u32, u32)>,
    last_frame_index: u64,
    last_detections: Vec<DetectionResult>,
    last_processed_at: Option<Instant>,
    adaptive_preview_fps_cap: f32,
    preview_downscale_divisor: u32,
    last_adaptive_adjust_at: Option<Instant>,
    capture_latency_ms: LatencyWindow,
    texture_upload_latency_ms: LatencyWindow,
    flush_latency_ms: LatencyWindow,
    ui_frame_latency_ms: LatencyWindow,
    last_error: Option<String>,
}

mod capture_worker;
mod control_panel;
mod core;
mod helpers;
mod overlay;
mod preview_panel;
mod telemetry;
mod top_bar;
mod view;
mod view_widgets;
