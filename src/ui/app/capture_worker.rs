use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use tracing::{info, warn};

use crate::config::VideoSource;
use crate::video::capture::{CaptureConfig, FrameCapture, StubCapture, create_capture};

use super::helpers::{parse_path_input, source_label};
use super::*;

impl BirdDetectorApp {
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
        let (new_worker, source_fps, source_resolution, capture_error) = Self::build_capture_worker(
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

    pub(super) fn build_capture_worker(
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
        let preview_downscale_divisor = Arc::new(AtomicU32::new(1));
        let preview_downscale_divisor_for_thread = Arc::clone(&preview_downscale_divisor);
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
                        let divisor = preview_downscale_divisor_for_thread
                            .load(Ordering::Relaxed)
                            .max(1)
                            .min(MAX_PREVIEW_DOWNSCALE_DIVISOR);
                        let (preview_width, preview_height, preview_rgba) = downsample_preview_rgba(
                            &frame.rgba,
                            frame.width,
                            frame.height,
                            divisor,
                        );
                        let mut slot = latest_frame_for_thread
                            .lock()
                            .expect("capture frame mutex poisoned");
                        *slot = Some(CapturedFrame {
                            frame,
                            capture_ms,
                            preview_width,
                            preview_height,
                            preview_rgba,
                        });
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
            preview_downscale_divisor,
            stop_tx: Some(stop_tx),
            join_handle: Some(join_handle),
        }
    }

    pub(super) fn shutdown_capture_worker(mut worker: CaptureWorker) {
        if let Some(stop_tx) = worker.stop_tx.take() {
            let _ = stop_tx.send(());
        }
        if let Some(join_handle) = worker.join_handle.take() {
            let _ = join_handle.join();
        }
    }
}

fn downsample_preview_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    divisor: u32,
) -> (u32, u32, Vec<u8>) {
    if divisor <= 1 || width <= 1 || height <= 1 {
        return (width, height, rgba.to_vec());
    }

    let downscale = divisor.max(1);
    let preview_width = (width / downscale).max(1);
    let preview_height = (height / downscale).max(1);

    if preview_width == width && preview_height == height {
        return (width, height, rgba.to_vec());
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

    (preview_width, preview_height, reduced)
}

impl Drop for BirdDetectorApp {
    fn drop(&mut self) {
        let worker = std::mem::replace(
            &mut self.capture_worker,
            CaptureWorker {
                latest_frame: Arc::new(Mutex::new(None)),
                event_rx: mpsc::channel().1,
                preview_downscale_divisor: Arc::new(AtomicU32::new(1)),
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
