use std::time::Instant;

use eframe::egui;
use tracing::{info, warn};

use crate::app_state::AppState;
use crate::config::VideoSource;
use crate::detector::inference::InferenceEngine;
use crate::detector::types::DetectionResult;
use crate::storage::models::DetectionRecord;
use crate::video::capture::CaptureConfig;
use crate::video::frame::VideoFrame;

use super::helpers::{configure_visuals, heatmap_rgb, now_ms, recommended_inference_worker_count};
use super::*;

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
        let (capture_worker, source_reported_fps, source_reported_resolution, last_error) =
            Self::build_capture_worker(
                capture_config,
                config.video.source.clone(),
                config.performance.preview_fps_cap,
            );

        let (source_mode, camera_index_input, video_path_input) = match &config.video.source {
            VideoSource::Camera { index } => (SourceMode::Camera, *index, String::new()),
            VideoSource::File { path } => (
                SourceMode::Video,
                0,
                path.as_os_str().to_string_lossy().into_owned(),
            ),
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
        let storage = storage_output_path
            .clone()
            .map(|path| JsonStorage::new(path, config.performance.async_storage));

        let heatmap_grid_width = (config.video.width / 20).clamp(16, 128);
        let heatmap_grid_height = (config.video.height / 20).clamp(9, 72);
        let heatmap = HeatmapAccumulator::new(heatmap_grid_width, heatmap_grid_height, 0.96);
        let preview_fps_cap = config.performance.preview_fps_cap as f32;

        let pending_inference_task = Arc::new(Mutex::new(None::<InferenceTask>));
        let inference_notify = Arc::new(Condvar::new());
        let (inference_worker_tx, inference_rx) = mpsc::channel::<InferenceOutput>();

        let desired_workers =
            recommended_inference_worker_count(config.performance.max_inference_workers);
        let mut inference_workers: Vec<InferenceEngine> = Vec::with_capacity(desired_workers);
        inference_workers.push(inference);

        for worker_index in 1..desired_workers {
            let mut extra_worker = match InferenceEngine::load_with_runtime_settings(
                config.model.model_path.clone(),
                config.detection.confidence_threshold,
                config.detection.nms_iou_threshold,
                &config.detection.target_labels,
                config.performance.ort_intra_threads.clone(),
            ) {
                Ok(worker) => worker,
                Err(err) => {
                    warn!("failed to initialize extra inference worker #{worker_index}: {err}");
                    continue;
                }
            };

            if let Err(err) = extra_worker.warmup() {
                warn!("failed to warm up extra inference worker #{worker_index}: {err}");
            }

            inference_workers.push(extra_worker);
        }

        info!(
            "inference worker pool initialized with {} worker(s)",
            inference_workers.len()
        );

        for mut worker_inference in inference_workers {
            let worker_pending_inference_task = Arc::clone(&pending_inference_task);
            let worker_inference_notify = Arc::clone(&inference_notify);
            let inference_worker_tx = inference_worker_tx.clone();

            std::thread::spawn(move || {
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
        }

        drop(inference_worker_tx);

        Self {
            config,
            startup,
            state,
            launched_at: Instant::now(),
            session_id,
            source_mode,
            camera_index_input,
            video_path_input,
            source_reported_fps,
            source_reported_resolution,
            capture_worker,
            pending_inference_task,
            inference_notify,
            inference_rx,
            storage,
            storage_output_path,
            storage_records: 0,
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
            adaptive_preview_fps_cap: preview_fps_cap,
            preview_downscale_divisor: 1,
            last_adaptive_adjust_at: None,
            capture_latency_ms: LatencyWindow::new(),
            texture_upload_latency_ms: LatencyWindow::new(),
            flush_latency_ms: LatencyWindow::new(),
            ui_frame_latency_ms: LatencyWindow::new(),
            last_error,
        }
    }

    pub(super) fn target_frame_interval(&self) -> Duration {
        let source_fps = self.effective_target_fps();
        let preview_cap = self.adaptive_preview_fps_cap;
        let fps = source_fps.min(preview_cap).max(1.0);
        Duration::from_secs_f32(1.0 / fps)
    }

    pub(super) fn effective_target_fps(&self) -> f32 {
        if matches!(self.config.video.source, VideoSource::File { .. })
            && let Some(source_fps) = self.source_reported_fps
        {
            return source_fps;
        }

        self.config.video.target_fps as f32
    }

    pub(super) fn effective_frame_size(&self) -> (u32, u32) {
        if matches!(self.config.video.source, VideoSource::File { .. }) {
            if let Some((width, height)) = self.source_reported_resolution {
                return (width, height);
            }
            if let Some((width, height)) = self.last_frame_size {
                return (width, height);
            }
        }

        (self.config.video.width, self.config.video.height)
    }

    fn inference_submit_interval(&self) -> Duration {
        Duration::from_secs_f32(1.0 / MAX_INFERENCE_SUBMIT_FPS)
    }

    pub(super) fn process_frame(&mut self, ctx: &egui::Context) {
        let captured = {
            let mut guard = self
                .capture_worker
                .latest_frame
                .lock()
                .expect("capture frame mutex poisoned");
            guard.take()
        };

        let Some(captured) = captured else {
            return;
        };

        let CapturedFrame {
            frame,
            capture_ms,
            preview_width,
            preview_height,
            preview_rgba,
        } = captured;
        self.capture_latency_ms.record(capture_ms);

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
        if matches!(self.config.video.source, VideoSource::File { .. })
            && self.source_reported_resolution.is_none()
        {
            self.source_reported_resolution = Some((frame.width, frame.height));
        }

        let upload_started = Instant::now();
        let image = egui::ColorImage::from_rgba_unmultiplied(
            [preview_width as usize, preview_height as usize],
            &preview_rgba,
        );

        match &mut self.frame_texture {
            Some(texture) => texture.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.frame_texture =
                    Some(ctx.load_texture("live_preview", image, egui::TextureOptions::LINEAR));
            }
        }
        let texture_upload_ms = upload_started.elapsed().as_secs_f64() as f32 * 1000.0;
        self.texture_upload_latency_ms.record(texture_upload_ms);

        self.submit_inference_task(frame);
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

    pub(super) fn flush_storage_now(&mut self) -> Result<(), String> {
        let Some(storage) = &mut self.storage else {
            return Ok(());
        };

        let started = Instant::now();
        let flush_result = storage.flush().map_err(|err| err.to_string());
        let flush_ms = started.elapsed().as_secs_f64() as f32 * 1000.0;
        self.flush_latency_ms.record(flush_ms);
        flush_result
    }

    pub(super) fn handle_inference_results(&mut self, ctx: &egui::Context) {
        let mut got_result = false;
        let mut processed = 0usize;

        while processed < MAX_INFERENCE_OUTPUTS_PER_TICK {
            let Ok(output) = self.inference_rx.try_recv() else {
                break;
            };
            got_result = true;
            processed = processed.saturating_add(1);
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
}
