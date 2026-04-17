use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use eframe::egui;
use tracing::{info, warn};

use crate::app_state::AppState;
use crate::config::{AppConfig, VideoSource};
use crate::detector::inference::InferenceEngine;
use crate::detector::types::DetectionResult;
use crate::heatmap::accumulator::HeatmapAccumulator;
use crate::startup::{StartupChecks, StartupIssueLevel};
use crate::storage::models::DetectionRecord;
use crate::storage::writer::JsonStorage;
use crate::video::capture::{CaptureConfig, FrameCapture, StubCapture, create_capture};
use crate::video::frame::{FrameMetadata, VideoFrame};

const MAX_INFERENCE_SUBMIT_FPS: f32 = 12.0;
const STORAGE_FLUSH_INTERVAL: Duration = Duration::from_secs(3);
const HEATMAP_TEXTURE_UPDATE_INTERVAL: Duration = Duration::from_millis(125);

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

impl BirdDetectorApp {
    pub fn new(
        creation_context: &eframe::CreationContext<'_>,
        config: AppConfig,
        startup: StartupChecks,
        inference: InferenceEngine,
    ) -> Self {
        configure_visuals(&creation_context.egui_ctx);
        let mut state = AppState::default();
        state.running = true;
        let capture_config = CaptureConfig {
            source: config.video.source.clone(),
            width: config.video.width,
            height: config.video.height,
            target_fps: config.video.target_fps,
        };
        let session_id = format!("session-{}", now_ms());
        let storage_output_path = if config.storage.auto_save {
            Some(
                config
                    .storage
                    .output_dir
                    .join(format!("{session_id}.detections.json")),
            )
        } else {
            None
        };
        let storage = storage_output_path.clone().map(JsonStorage::new);
        let heatmap_grid_width = (config.video.width / 20).clamp(16, 128);
        let heatmap_grid_height = (config.video.height / 20).clamp(9, 72);
        let heatmap = HeatmapAccumulator::new(heatmap_grid_width, heatmap_grid_height, 0.96);
        let pending_inference_task = Arc::new(Mutex::new(None::<InferenceTask>));
        let inference_notify = Arc::new(Condvar::new());
        let worker_pending_inference_task = Arc::clone(&pending_inference_task);
        let worker_inference_notify = Arc::clone(&inference_notify);
        let (inference_worker_tx, inference_rx) = mpsc::channel::<InferenceOutput>();

        std::thread::spawn(move || {
            let mut worker_inference = inference;
            loop {
                let task = {
                    let mut pending = worker_pending_inference_task
                        .lock()
                        .expect("inference task mutex poisoned");

                    while pending.is_none() {
                        pending = worker_inference_notify
                            .wait(pending)
                            .expect("inference task mutex poisoned");
                    }

                    pending.take().expect("pending inference task should exist")
                };

                let infer_started = Instant::now();
                let result = worker_inference.infer_with_metadata(
                    &task.rgba,
                    task.width,
                    task.height,
                    task.meta,
                );
                let inference_ms = infer_started.elapsed().as_secs_f64() as f32 * 1000.0;

                let output = match result {
                    Ok(detections) => InferenceOutput {
                        frame_width: task.width,
                        frame_height: task.height,
                        detections,
                        inference_ms,
                        error: None,
                    },
                    Err(err) => InferenceOutput {
                        frame_width: task.width,
                        frame_height: task.height,
                        detections: Vec::new(),
                        inference_ms,
                        error: Some(err.to_string()),
                    },
                };

                if inference_worker_tx.send(output).is_err() {
                    break;
                }
            }
        });

        let (capture, last_error) = match create_capture(capture_config.clone()) {
            Ok(capture) => {
                info!("video capture initialized via OpenCV");
                (capture, None)
            }
            Err(err) => {
                let message = format!("OpenCV capture init failed, fallback to stub: {err}");
                warn!("{}", message);
                (
                    Box::new(StubCapture::new(capture_config)) as Box<dyn FrameCapture>,
                    Some(message),
                )
            }
        };

        Self {
            config,
            startup,
            state,
            launched_at: Instant::now(),
            session_id,
            capture,
            pending_inference_task,
            inference_notify,
            inference_rx,
            storage,
            storage_output_path,
            storage_records: 0,
            last_storage_flush: None,
            last_inference_submit_at: None,
            heatmap,
            heatmap_texture: None,
            heatmap_last_max: 0,
            heatmap_dirty: false,
            last_heatmap_texture_update: None,
            frame_texture: None,
            last_frame_size: None,
            last_frame_index: 0,
            last_detections: Vec::new(),
            last_processed_at: None,
            last_error,
        }
    }

    fn target_frame_interval(&self) -> Duration {
        if self.config.video.target_fps == 0 {
            return Duration::from_millis(33);
        }
        Duration::from_secs_f32(1.0 / self.config.video.target_fps as f32)
    }

    fn inference_submit_interval(&self) -> Duration {
        Duration::from_secs_f32(1.0 / MAX_INFERENCE_SUBMIT_FPS)
    }

    fn process_frame(&mut self, ctx: &egui::Context) {
        let frame = match self.capture.read_frame() {
            Ok(Some(frame)) => frame,
            Ok(None) => return,
            Err(err) => {
                self.last_error = Some(format!("capture failed: {err}"));
                self.state.running = false;
                return;
            }
        };

        let frame_started = Instant::now();
        if let Some(last_tick) = self.last_processed_at {
            let dt = frame_started.duration_since(last_tick).as_secs_f32();
            if dt > 0.0 {
                self.state.stats.fps = 1.0 / dt;
            }
        }

        self.last_processed_at = Some(frame_started);
        self.last_frame_index = frame.meta.frame_index;
        self.last_frame_size = Some((frame.width, frame.height));

        let image = egui::ColorImage::from_rgba_unmultiplied(
            [frame.width as usize, frame.height as usize],
            &frame.rgba,
        );

        match &mut self.frame_texture {
            Some(texture) => texture.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.frame_texture =
                    Some(ctx.load_texture("live_preview", image, egui::TextureOptions::LINEAR));
            }
        }

        self.submit_inference_task(frame);
        self.handle_inference_results(ctx);
    }

    fn submit_inference_task(&mut self, frame: VideoFrame) {
        let submit_now = self
            .last_inference_submit_at
            .map(|last| last.elapsed() >= self.inference_submit_interval())
            .unwrap_or(true);

        if !submit_now {
            return;
        }

        let task = InferenceTask {
            rgba: frame.rgba,
            width: frame.width,
            height: frame.height,
            meta: frame.meta,
        };

        let replaced_pending = {
            let mut pending = self
                .pending_inference_task
                .lock()
                .expect("inference task mutex poisoned");
            let had_pending = pending.is_some();
            *pending = Some(task);
            had_pending
        };

        self.last_inference_submit_at = Some(Instant::now());
        self.state.stats.queue_depth = 1;
        if replaced_pending {
            self.state.stats.dropped_frames = self.state.stats.dropped_frames.saturating_add(1);
        }
        self.inference_notify.notify_one();
    }

    fn handle_inference_results(&mut self, ctx: &egui::Context) {
        let mut got_result = false;

        while let Ok(output) = self.inference_rx.try_recv() {
            got_result = true;
            self.state.stats.inference_ms = output.inference_ms;

            if let Some(err) = output.error {
                self.last_error = Some(format!("inference failed: {err}"));
                continue;
            }

            let detections = output.detections;
            let storage_error = self.update_detection_artifacts(
                &detections,
                output.frame_width,
                output.frame_height,
            );
            self.last_detections = detections;
            self.last_error = storage_error;
        }

        if got_result {
            self.state.stats.queue_depth = 0;
        }

        if self.heatmap_dirty {
            let should_refresh_heatmap = self
                .last_heatmap_texture_update
                .map(|last| last.elapsed() >= HEATMAP_TEXTURE_UPDATE_INTERVAL)
                .unwrap_or(true);

            if !should_refresh_heatmap {
                return;
            }

            self.update_heatmap_texture(ctx);
            self.heatmap_dirty = false;
            self.last_heatmap_texture_update = Some(Instant::now());
        }
    }

    fn update_detection_artifacts(
        &mut self,
        detections: &[DetectionResult],
        frame_width: u32,
        frame_height: u32,
    ) -> Option<String> {
        self.heatmap.apply_decay();

        let frame_width = frame_width.max(1) as f32;
        let frame_height = frame_height.max(1) as f32;
        for detection in detections {
            let center_x = (detection.bbox.x + detection.bbox.width * 0.5) / frame_width;
            let center_y = (detection.bbox.y + detection.bbox.height * 0.5) / frame_height;
            self.heatmap
                .add_point_normalized(center_x, center_y, detection.confidence.max(0.1));

            if let Some(storage) = &mut self.storage {
                storage.push(DetectionRecord::from_detection(&self.session_id, detection));
            }
        }

        if let Some(storage) = &mut self.storage {
            self.storage_records = storage.record_count();
            let should_flush = self
                .last_storage_flush
                .map(|last| last.elapsed() >= STORAGE_FLUSH_INTERVAL)
                .unwrap_or(true);

            if should_flush {
                match storage.flush() {
                    Ok(()) => {
                        self.last_storage_flush = Some(Instant::now());
                    }
                    Err(err) => {
                        return Some(format!("storage flush failed: {err}"));
                    }
                }
            }
        }

        self.heatmap_dirty = true;
        None
    }

    fn update_heatmap_texture(&mut self, ctx: &egui::Context) {
        let (width, height) = self.heatmap.dimensions();
        let heat_values = self.heatmap.normalized_u8();
        self.heatmap_last_max = heat_values.iter().copied().max().unwrap_or(0);

        let mut rgba = Vec::with_capacity(heat_values.len() * 4);
        for value in heat_values {
            let [r, g, b] = heatmap_rgb(value);
            rgba.extend_from_slice(&[r, g, b, 255]);
        }

        let image =
            egui::ColorImage::from_rgba_unmultiplied([width as usize, height as usize], &rgba);
        match &mut self.heatmap_texture {
            Some(texture) => texture.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.heatmap_texture =
                    Some(ctx.load_texture("heatmap_preview", image, egui::TextureOptions::LINEAR));
            }
        }
    }

    fn draw_detection_boxes(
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
        let stroke = egui::Stroke::new(2.0, egui::Color32::from_rgb(192, 45, 45));

        for detection in &self.last_detections {
            let x1 = draw_rect.left() + detection.bbox.x * x_scale;
            let y1 = draw_rect.top() + detection.bbox.y * y_scale;
            let x2 = draw_rect.left() + (detection.bbox.x + detection.bbox.width) * x_scale;
            let y2 = draw_rect.top() + (detection.bbox.y + detection.bbox.height) * y_scale;

            let tl = egui::pos2(x1, y1);
            let tr = egui::pos2(x2, y1);
            let bl = egui::pos2(x1, y2);
            let br = egui::pos2(x2, y2);

            painter.line_segment([tl, tr], stroke);
            painter.line_segment([tr, br], stroke);
            painter.line_segment([br, bl], stroke);
            painter.line_segment([bl, tl], stroke);

            let label = format!("{} {:.0}%", detection.label, detection.confidence * 100.0);
            let label_pos = egui::pos2(x1, (y1 - 4.0).max(draw_rect.top() + 14.0));
            painter.text(
                label_pos,
                egui::Align2::LEFT_BOTTOM,
                label,
                egui::FontId::proportional(13.0),
                egui::Color32::from_rgb(24, 24, 24),
            );
        }

        painter.text(
            draw_rect.left_top() + egui::vec2(8.0, 8.0),
            egui::Align2::LEFT_TOP,
            format!(
                "Frame {} | {} detection(s)",
                self.last_frame_index,
                self.last_detections.len()
            ),
            egui::FontId::proportional(13.0),
            egui::Color32::from_rgb(35, 45, 55),
        );
    }
}

impl eframe::App for BirdDetectorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_inference_results(ctx);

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

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading(&self.config.app.title);
                ui.separator();
                ui.label(format!(
                    "Source: {}",
                    source_label(&self.config.video.source)
                ));
                ui.separator();
                ui.label(format!(
                    "{}x{} @ {} FPS",
                    self.config.video.width, self.config.video.height, self.config.video.target_fps
                ));
            });
        });

        egui::SidePanel::left("control_panel")
            .default_width(290.0)
            .show(ctx, |ui| {
                ui.heading("Controls");
                if ui
                    .button(if self.state.running { "Stop" } else { "Start" })
                    .clicked()
                {
                    if self.state.running
                        && let Some(storage) = &self.storage
                        && let Err(err) = storage.flush()
                    {
                        self.last_error = Some(format!("storage flush failed: {err}"));
                    }
                    self.state.running = !self.state.running;
                }

                ui.separator();
                ui.label("Detection thresholds");
                ui.label(format!(
                    "Confidence: {:.2}",
                    self.config.detection.confidence_threshold
                ));
                ui.label(format!(
                    "NMS IoU: {:.2}",
                    self.config.detection.nms_iou_threshold
                ));
                let focus_labels = if self.config.detection.target_labels.is_empty() {
                    "all".to_string()
                } else {
                    self.config.detection.target_labels.join(", ")
                };
                ui.label(format!("Focus labels: {}", focus_labels));

                ui.separator();
                ui.label("Runtime stats");
                ui.label(format!("FPS: {:.1}", self.state.stats.fps));
                ui.label(format!(
                    "Inference: {:.1} ms",
                    self.state.stats.inference_ms
                ));
                ui.label(format!("Queue depth: {}", self.state.stats.queue_depth));
                ui.label(format!(
                    "Dropped frames: {}",
                    self.state.stats.dropped_frames
                ));
                ui.label(format!("Stored detections: {}", self.storage_records));
                ui.label(format!("Heatmap peak: {}", self.heatmap_last_max));

                if let Some(path) = &self.storage_output_path {
                    ui.label(format!("Output: {}", path.display()));
                }

                if let Some(texture) = &self.heatmap_texture {
                    let source_size = texture.size_vec2();
                    if source_size.x > 0.0 && source_size.y > 0.0 {
                        let preview_width = 220.0;
                        let preview_height = (preview_width * source_size.y / source_size.x)
                            .max(70.0)
                            .min(140.0);
                        ui.image((texture.id(), egui::vec2(preview_width, preview_height)));
                    }
                }

                ui.separator();
                ui.label(format!("Last frame index: {}", self.last_frame_index));
                ui.label(format!("Detections: {}", self.last_detections.len()));
                for detection in self.last_detections.iter().take(5) {
                    ui.label(format!(
                        "- {} {:.0}% [{:.0},{:.0},{:.0},{:.0}]",
                        detection.label,
                        detection.confidence * 100.0,
                        detection.bbox.x,
                        detection.bbox.y,
                        detection.bbox.width,
                        detection.bbox.height
                    ));
                }

                if let Some(err) = &self.last_error {
                    ui.separator();
                    ui.colored_label(egui::Color32::from_rgb(175, 45, 45), err);
                }

                ui.separator();
                ui.heading("Startup checks");
                if self.startup.issues.is_empty() {
                    ui.colored_label(egui::Color32::from_rgb(30, 120, 55), "Ready");
                } else {
                    for issue in &self.startup.issues {
                        let color = match issue.level {
                            StartupIssueLevel::Error => egui::Color32::from_rgb(175, 45, 45),
                            StartupIssueLevel::Warning => egui::Color32::from_rgb(150, 95, 20),
                        };
                        ui.colored_label(color, &issue.message);
                    }
                }

                ui.separator();
                ui.label(format!(
                    "Uptime: {:.1}s",
                    self.launched_at.elapsed().as_secs_f32()
                ));
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Video Preview");
            ui.add_space(8.0);

            let available = ui.available_size();
            let panel_frame = egui::Frame::canvas(ui.style())
                .fill(egui::Color32::from_rgb(234, 238, 242))
                .stroke(egui::Stroke::new(
                    1.0,
                    egui::Color32::from_rgb(170, 180, 190),
                ));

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
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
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
                    ui.vertical_centered(|ui| {
                        ui.add_space((available.y * 0.35).max(0.0));
                        ui.label("Waiting for first frame...");
                    });
                }
            });
        });
    }
}

fn configure_visuals(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::light();
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(12.0, 8.0);
    ctx.set_style(style);
}

fn source_label(source: &VideoSource) -> String {
    match source {
        VideoSource::Camera { index } => format!("Camera #{}", index),
        VideoSource::File { path } => format!("File {}", path.display()),
    }
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

fn heatmap_rgb(value: u8) -> [u8; 3] {
    let t = value as f32 / 255.0;
    let r = (255.0 * t).round() as u8;
    let g = (255.0 * (1.0 - (2.0 * (t - 0.5).abs())).max(0.0)).round() as u8;
    let b = (255.0 * (1.0 - t)).round() as u8;
    [r, g, b]
}
