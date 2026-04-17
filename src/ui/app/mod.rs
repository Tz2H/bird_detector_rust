use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;

use crate::app_state::AppState;
use crate::config::AppConfig;
use crate::detector::types::DetectionResult;
use crate::heatmap::accumulator::HeatmapAccumulator;
use crate::startup::StartupChecks;
use crate::storage::writer::JsonStorage;
use crate::video::capture::FrameCapture;
use crate::video::frame::{FrameMetadata, VideoFrame};

const MAX_INFERENCE_SUBMIT_FPS: f32 = 12.0;
const STORAGE_FLUSH_INTERVAL: Duration = Duration::from_secs(3);
const HEATMAP_TEXTURE_UPDATE_INTERVAL: Duration = Duration::from_millis(125);
const MAX_INFERENCE_WORKERS: usize = 3;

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
struct InferenceOutput {
    frame_width: u32,
    frame_height: u32,
    detections: Vec<DetectionResult>,
    inference_ms: f32,
    error: Option<String>,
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
    capture: Box<dyn FrameCapture>,
    pending_inference_task: Arc<Mutex<Option<InferenceTask>>>,
    inference_notify: Arc<Condvar>,
    inference_rx: Receiver<InferenceOutput>,
    storage: Option<JsonStorage>,
    storage_output_path: Option<PathBuf>,
    storage_records: usize,
    last_storage_flush: Option<Instant>,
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
    last_error: Option<String>,
}

mod core;
mod helpers;
mod view;
