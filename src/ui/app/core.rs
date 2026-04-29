use std::borrow::Cow;
use std::time::Instant;

use eframe::egui;
use tracing::{info, warn};

use crate::config::VideoSource;
use crate::detector::inference::InferenceEngine;
use crate::storage::models::DetectionRecord;
use crate::video::capture::{CaptureConfig, FrameCapture, StubCapture, create_capture};

use super::helpers::{
    configure_visuals, heatmap_rgb, now_ms, parse_path_input, recommended_inference_worker_count,
    source_label,
};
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

    pub(super) fn poll_capture_events(&mut self) {
        while let Ok(event) = self.capture_worker.event_rx.try_recv() {
            match event {
                CaptureEvent::EndOfStream => {
                    if matches!(self.config.video.source, VideoSource::File { .. }) {
                        self.last_error =
                            Some("video reached end and playback is stopped".to_string());
                        self.state.running = false;
                    }
                }
                CaptureEvent::Error(err) => {
                    self.last_error = Some(format!("capture failed: {err}"));
                    self.state.running = false;
                }
            }
        }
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

        self.capture_latency_ms.record(captured.capture_ms);

        let frame_started = Instant::now();
        if let Some(last_tick) = self.last_processed_at {
            let dt = frame_started.duration_since(last_tick).as_secs_f32();
            if dt > 0.0 {
                self.state.stats.fps = 1.0 / dt;
            }
        }

        let frame = captured.frame;
        self.last_processed_at = Some(frame_started);
        self.last_frame_index = frame.meta.frame_index;
        self.last_frame_size = Some((frame.width, frame.height));
        if matches!(self.config.video.source, VideoSource::File { .. })
            && self.source_reported_resolution.is_none()
        {
            self.source_reported_resolution = Some((frame.width, frame.height));
        }

        let upload_started = Instant::now();
        let (preview_width, preview_height, preview_rgba) = downsample_preview_rgba(
            &frame.rgba,
            frame.width,
            frame.height,
            self.preview_downscale_divisor,
        );
        let image = egui::ColorImage::from_rgba_unmultiplied(
            [preview_width as usize, preview_height as usize],
            preview_rgba.as_ref(),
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

    fn capture_config_for_source(&self, source: VideoSource) -> CaptureConfig {
        CaptureConfig {
            source,
            width: self.config.video.width,
            height: self.config.video.height,
            target_fps: self.config.video.target_fps,
        }
    }

    pub(super) fn apply_source_switch(&mut self, source: VideoSource) {
        let capture_config = self.capture_config_for_source(source.clone());
        let (new_worker, source_fps, source_resolution, capture_error) =
            Self::build_capture_worker(
                capture_config,
                source.clone(),
                self.config.performance.preview_fps_cap,
            );

        let old_worker = std::mem::replace(&mut self.capture_worker, new_worker);
        Self::shutdown_capture_worker(old_worker);

        self.source_reported_fps = source_fps;
        self.source_reported_resolution = source_resolution;
        self.config.video.source = source.clone();
        self.frame_texture = None;
        self.last_frame_size = None;
        self.last_frame_index = 0;
        self.last_detections.clear();
        self.last_processed_at = None;
        self.last_inference_submit_at = None;
        self.last_error = capture_error;
        self.state.running = true;

        info!("video source switched: {}", source_label(&source));
        if let VideoSource::File { .. } = source {
            if let Some(fps) = self.source_reported_fps {
                info!("video source FPS detected: {:.2}", fps);
            } else {
                warn!("video source FPS is unavailable, falling back to configured target_fps");
            }
            if let Some((width, height)) = self.source_reported_resolution {
                info!("video source resolution detected: {}x{}", width, height);
            } else {
                warn!(
                    "video source resolution is unavailable, falling back to configured width/height"
                );
            }
        }
    }

    pub(super) fn apply_selected_source_mode(&mut self) {
        match self.source_mode {
            SourceMode::Camera => {
                let index = self.camera_index_input.max(0);
                self.camera_index_input = index;
                self.apply_source_switch(VideoSource::Camera { index });
            }
            SourceMode::Video => {
                let Some(path) = parse_path_input(&self.video_path_input) else {
                    self.last_error = Some("please import or enter a video path first".to_string());
                    return;
                };
                self.apply_source_switch(VideoSource::File { path });
            }
        }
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
            self.preview_downscale_divisor = self.preview_downscale_divisor.saturating_sub(1).max(1);
        }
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

    fn build_capture_worker(
        capture_config: CaptureConfig,
        source: VideoSource,
        preview_fps_cap: u32,
    ) -> (
        CaptureWorker,
        Option<f32>,
        Option<(u32, u32)>,
        Option<String>,
    ) {
        match create_capture(capture_config.clone()) {
            Ok(capture) => {
                info!("video capture initialized via OpenCV");
                let source_fps = capture.reported_fps();
                let source_resolution = capture.reported_resolution();
                (
                    Self::spawn_capture_worker(capture, source, preview_fps_cap),
                    source_fps,
                    source_resolution,
                    None,
                )
            }
            Err(err) => {
                let message = format!("OpenCV capture init failed, fallback to stub: {err}");
                warn!("{}", message);
                let fallback = Box::new(StubCapture::new(capture_config)) as Box<dyn FrameCapture>;
                (
                    Self::spawn_capture_worker(fallback, source, preview_fps_cap),
                    None,
                    None,
                    Some(message),
                )
            }
        }
    }

    fn spawn_capture_worker(
        mut capture: Box<dyn FrameCapture>,
        source: VideoSource,
        preview_fps_cap: u32,
    ) -> CaptureWorker {
        let latest_frame = Arc::new(Mutex::new(None::<CapturedFrame>));
        let latest_frame_for_thread = Arc::clone(&latest_frame);
        let (event_tx, event_rx) = mpsc::channel::<CaptureEvent>();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let capped_fps = preview_fps_cap.max(1) as f32;
        let min_interval = Duration::from_secs_f32(1.0 / capped_fps);

        let join_handle = std::thread::spawn(move || {
            loop {
                if stop_rx.try_recv().is_ok() {
                    break;
                }

                let capture_started = Instant::now();
                match capture.read_frame() {
                    Ok(Some(frame)) => {
                        let capture_ms = capture_started.elapsed().as_secs_f64() as f32 * 1000.0;
                        let mut slot = latest_frame_for_thread
                            .lock()
                            .expect("capture frame mutex poisoned");
                        *slot = Some(CapturedFrame { frame, capture_ms });
                        let elapsed = capture_started.elapsed();
                        if elapsed < min_interval {
                            std::thread::sleep(min_interval - elapsed);
                        }
                    }
                    Ok(None) => {
                        if matches!(source, VideoSource::File { .. }) {
                            let _ = event_tx.send(CaptureEvent::EndOfStream);
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(err) => {
                        let _ = event_tx.send(CaptureEvent::Error(err.to_string()));
                        break;
                    }
                }
            }
        });

        CaptureWorker {
            latest_frame,
            event_rx,
            stop_tx: Some(stop_tx),
            join_handle: Some(join_handle),
        }
    }

    fn shutdown_capture_worker(mut worker: CaptureWorker) {
        if let Some(stop_tx) = worker.stop_tx.take() {
            let _ = stop_tx.send(());
        }
        if let Some(join_handle) = worker.join_handle.take() {
            let _ = join_handle.join();
        }
    }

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

fn downsample_preview_rgba<'a>(
    rgba: &'a [u8],
    width: u32,
    height: u32,
    divisor: u32,
) -> (u32, u32, Cow<'a, [u8]>) {
    if divisor <= 1 || width <= 1 || height <= 1 {
        return (width, height, Cow::Borrowed(rgba));
    }

    let downscale = divisor.max(1);
    let preview_width = (width / downscale).max(1);
    let preview_height = (height / downscale).max(1);

    if preview_width == width && preview_height == height {
        return (width, height, Cow::Borrowed(rgba));
    }

    let mut reduced = Vec::with_capacity(preview_width as usize * preview_height as usize * 4);
    for y in 0..preview_height {
        let src_y = (y.saturating_mul(downscale)).min(height - 1);
        for x in 0..preview_width {
            let src_x = (x.saturating_mul(downscale)).min(width - 1);
            let src_idx = ((src_y as usize * width as usize) + src_x as usize) * 4;
            reduced.extend_from_slice(&rgba[src_idx..src_idx + 4]);
        }
    }

    (preview_width, preview_height, Cow::Owned(reduced))
}

impl Drop for BirdDetectorApp {
    fn drop(&mut self) {
        let worker = std::mem::replace(
            &mut self.capture_worker,
            CaptureWorker {
                latest_frame: Arc::new(Mutex::new(None)),
                event_rx: mpsc::channel().1,
                stop_tx: None,
                join_handle: None,
            },
        );
        Self::shutdown_capture_worker(worker);
        if let Some(storage) = &mut self.storage {
            let _ = storage.shutdown();
        }
    }
}
