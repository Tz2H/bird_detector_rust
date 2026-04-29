use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use opencv::core::{AlgorithmHint, Mat};
use opencv::imgproc;
use opencv::prelude::*;
use opencv::videoio;

use crate::config::VideoSource;
use crate::video::frame::{FrameMetadata, VideoFrame};

#[derive(Debug, Clone)]
pub struct CaptureConfig {
    pub source: VideoSource,
    pub width: u32,
    pub height: u32,
    pub target_fps: u32,
}

pub trait FrameCapture: Send {
    fn read_frame(&mut self) -> Result<Option<VideoFrame>>;

    fn reported_fps(&self) -> Option<f32> {
        None
    }

    fn reported_resolution(&self) -> Option<(u32, u32)> {
        None
    }
}

pub fn create_capture(config: CaptureConfig) -> Result<Box<dyn FrameCapture>> {
    Ok(Box::new(OpenCvCapture::new(config)?))
}

pub struct OpenCvCapture {
    cap: videoio::VideoCapture,
    source: VideoSource,
    source_fps: Option<f32>,
    source_resolution: Option<(u32, u32)>,
    next_frame_index: u64,
    bgr: Mat,
    rgba: Mat,
}

impl OpenCvCapture {
    pub fn new(config: CaptureConfig) -> Result<Self> {
        let mut cap = match &config.source {
            VideoSource::Camera { index } => {
                videoio::VideoCapture::new(*index, videoio::CAP_ANY)
                    .with_context(|| format!("failed to create camera capture for index {index}"))?
            }
            VideoSource::File { path } => {
                let path_str = path
                    .to_str()
                    .ok_or_else(|| anyhow!("video path is not valid UTF-8: {}", path.display()))?;
                videoio::VideoCapture::from_file(path_str, videoio::CAP_ANY)
                    .with_context(|| format!("failed to create file capture: {}", path.display()))?
            }
        };

        let opened = cap
            .is_opened()
            .context("failed to query whether capture source is opened")?;
        if !opened {
            match &config.source {
                VideoSource::Camera { index } => {
                    bail!("OpenCV cannot open camera index {index}");
                }
                VideoSource::File { path } => {
                    bail!("OpenCV cannot open video file {}", path.display());
                }
            }
        }

        if matches!(&config.source, VideoSource::Camera { .. }) {
            let _ = cap.set(videoio::CAP_PROP_FRAME_WIDTH, config.width as f64);
            let _ = cap.set(videoio::CAP_PROP_FRAME_HEIGHT, config.height as f64);
            if config.target_fps > 0 {
                let _ = cap.set(videoio::CAP_PROP_FPS, config.target_fps as f64);
            }
        }

        let source_fps = normalize_capture_fps(cap.get(videoio::CAP_PROP_FPS).unwrap_or(0.0));
        let source_resolution = normalize_capture_resolution(
            cap.get(videoio::CAP_PROP_FRAME_WIDTH).unwrap_or(0.0),
            cap.get(videoio::CAP_PROP_FRAME_HEIGHT).unwrap_or(0.0),
        );

        Ok(Self {
            cap,
            source: config.source,
            source_fps,
            source_resolution,
            next_frame_index: 0,
            bgr: Mat::default(),
            rgba: Mat::default(),
        })
    }
}

impl FrameCapture for OpenCvCapture {
    fn reported_fps(&self) -> Option<f32> {
        self.source_fps
    }

    fn reported_resolution(&self) -> Option<(u32, u32)> {
        self.source_resolution
    }

    fn read_frame(&mut self) -> Result<Option<VideoFrame>> {
        let read_ok = self
            .cap
            .read(&mut self.bgr)
            .context("OpenCV failed while reading next frame")?;
        if !read_ok || self.bgr.empty() {
            return Ok(None);
        }

        imgproc::cvt_color(
            &self.bgr,
            &mut self.rgba,
            imgproc::COLOR_BGR2RGBA,
            0,
            AlgorithmHint::ALGO_HINT_DEFAULT,
        )
        .context("failed to convert OpenCV BGR frame to RGBA")?;

        if !self.rgba.is_continuous() {
            self.rgba = self
                .rgba
                .try_clone()
                .context("failed to clone non-contiguous OpenCV frame")?;
        }

        let width = self.rgba.cols();
        let height = self.rgba.rows();
        if width <= 0 || height <= 0 {
            bail!("OpenCV returned invalid frame size {}x{}", width, height);
        }

        let rgba_bytes = self
            .rgba
            .data_bytes()
            .context("failed to access OpenCV frame bytes")?
            .to_vec();

        let timestamp_ms = match self.source {
            VideoSource::File { .. } => {
                let pos_ms = self.cap.get(videoio::CAP_PROP_POS_MSEC).unwrap_or(0.0);
                if pos_ms.is_finite() && pos_ms >= 0.0 {
                    pos_ms.round() as u128
                } else {
                    now_ms()
                }
            }
            VideoSource::Camera { .. } => now_ms(),
        };

        let frame = VideoFrame {
            width: width as u32,
            height: height as u32,
            rgba: rgba_bytes,
            meta: FrameMetadata {
                frame_index: self.next_frame_index,
                timestamp_ms,
            },
        };

        self.next_frame_index = self.next_frame_index.saturating_add(1);
        Ok(Some(frame))
    }
}

#[derive(Debug)]
pub struct StubCapture {
    config: CaptureConfig,
    next_frame_index: u64,
}

impl StubCapture {
    pub fn new(config: CaptureConfig) -> Self {
        Self {
            config,
            next_frame_index: 0,
        }
    }
}

impl FrameCapture for StubCapture {
    fn read_frame(&mut self) -> Result<Option<VideoFrame>> {
        let width = self.config.width as usize;
        let height = self.config.height as usize;
        let pixel_count = width
            .saturating_mul(self.config.height as usize)
            .saturating_mul(4);

        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();

        let mut rgba = vec![0_u8; pixel_count];
        for pixel in rgba.chunks_exact_mut(4) {
            pixel[0] = 20;
            pixel[1] = 26;
            pixel[2] = 34;
            pixel[3] = 255;
        }

        let vertical_x = (self.next_frame_index as usize) % width.max(1);
        let horizontal_y = ((self.next_frame_index as usize) * 2) % height.max(1);

        for y in 0..height {
            for dx in 0..8 {
                let x = (vertical_x + dx) % width;
                let idx = (y * width + x) * 4;
                rgba[idx] = 80;
                rgba[idx + 1] = 210;
                rgba[idx + 2] = 220;
            }
        }

        for x in 0..width {
            for dy in 0..6 {
                let y = (horizontal_y + dy) % height;
                let idx = (y * width + x) * 4;
                rgba[idx] = 245;
                rgba[idx + 1] = 165;
                rgba[idx + 2] = 40;
            }
        }

        let pulse = ((self.next_frame_index / 5) % 120) as usize;
        let square_size = 36;
        let max_x = width.saturating_sub(square_size + 1).max(1);
        let max_y = height.saturating_sub(square_size + 1).max(1);
        let square_x = (pulse * 3) % max_x;
        let square_y = (pulse * 2) % max_y;
        for y in square_y..(square_y + square_size).min(height) {
            for x in square_x..(square_x + square_size).min(width) {
                let idx = (y * width + x) * 4;
                rgba[idx] = 200;
                rgba[idx + 1] = 70;
                rgba[idx + 2] = 180;
            }
        }

        let frame = VideoFrame {
            width: self.config.width,
            height: self.config.height,
            rgba,
            meta: FrameMetadata {
                frame_index: self.next_frame_index,
                timestamp_ms: now_ms,
            },
        };

        self.next_frame_index = self.next_frame_index.saturating_add(1);
        Ok(Some(frame))
    }
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

fn normalize_capture_fps(raw_fps: f64) -> Option<f32> {
    if !raw_fps.is_finite() {
        return None;
    }

    let fps = raw_fps as f32;
    if (1.0..=240.0).contains(&fps) {
        Some(fps)
    } else {
        None
    }
}

fn normalize_capture_resolution(raw_width: f64, raw_height: f64) -> Option<(u32, u32)> {
    if !raw_width.is_finite() || !raw_height.is_finite() {
        return None;
    }

    let width = raw_width.round() as u32;
    let height = raw_height.round() as u32;
    if width == 0 || height == 0 {
        return None;
    }

    Some((width, height))
}
