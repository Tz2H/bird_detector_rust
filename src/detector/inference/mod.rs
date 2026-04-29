use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use ndarray::ArrayView4;
use ort::logging::LogLevel;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use tracing::info;

use crate::config::OrtIntraThreadsMode;
use crate::detector::postprocess::{filter_by_confidence, non_max_suppression};
use crate::detector::types::DetectionResult;
use crate::video::frame::FrameMetadata;

mod decode;
mod labels;
mod preprocess;
mod threading;

use decode::decode_model_output;
use labels::resolve_target_class_ids;
use preprocess::preprocess_rgba_to_chw_into;
use threading::resolve_ort_thread_plan;

const DEFAULT_INPUT_WIDTH: usize = 640;
const DEFAULT_INPUT_HEIGHT: usize = 640;

#[derive(Debug)]
pub struct InferenceEngine {
    model_path: PathBuf,
    session: Session,
    confidence_threshold: f32,
    nms_iou_threshold: f32,
    target_class_ids: Option<Vec<usize>>,
    input_width: usize,
    input_height: usize,
    input_chw_buffer: Vec<f32>,
}

impl InferenceEngine {
    pub fn load(model_path: PathBuf) -> Result<Self> {
        Self::load_with_settings(model_path, 0.25, 0.45, &[])
    }

    pub fn load_with_thresholds(
        model_path: PathBuf,
        confidence_threshold: f32,
        nms_iou_threshold: f32,
    ) -> Result<Self> {
        Self::load_with_settings(model_path, confidence_threshold, nms_iou_threshold, &[])
    }

    pub fn load_with_settings(
        model_path: PathBuf,
        confidence_threshold: f32,
        nms_iou_threshold: f32,
        target_labels: &[String],
    ) -> Result<Self> {
        Self::load_with_runtime_settings(
            model_path,
            confidence_threshold,
            nms_iou_threshold,
            target_labels,
            OrtIntraThreadsMode::AutoSafe,
        )
    }

    pub fn load_with_runtime_settings(
        model_path: PathBuf,
        confidence_threshold: f32,
        nms_iou_threshold: f32,
        target_labels: &[String],
        ort_intra_threads: OrtIntraThreadsMode,
    ) -> Result<Self> {
        if !model_path.exists() {
            bail!("model file not found: {}", model_path.display());
        }
        if !(0.0..=1.0).contains(&confidence_threshold) {
            bail!(
                "confidence_threshold out of range [0, 1]: {}",
                confidence_threshold
            );
        }
        if !(0.0..=1.0).contains(&nms_iou_threshold) {
            bail!(
                "nms_iou_threshold out of range [0, 1]: {}",
                nms_iou_threshold
            );
        }

        let mut builder = Session::builder()
            .map_err(|err| anyhow!("failed to create ONNX session builder: {err}"))?;
        let thread_plan = resolve_ort_thread_plan(ort_intra_threads);
        builder = builder
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|err| anyhow!("failed to configure graph optimization level: {err}"))?;
        builder = builder
            .with_intra_threads(thread_plan.intra_threads)
            .map_err(|err| anyhow!("failed to configure ONNX intra threads: {err}"))?;
        builder = builder
            .with_inter_threads(thread_plan.inter_threads)
            .map_err(|err| anyhow!("failed to configure ONNX inter threads: {err}"))?;
        builder = builder
            .with_parallel_execution(thread_plan.parallel_execution)
            .map_err(|err| anyhow!("failed to configure ONNX parallel execution: {err}"))?;
        builder = builder
            .with_log_level(LogLevel::Warning)
            .map_err(|err| anyhow!("failed to configure ONNX log level: {err}"))?;

        info!(
            "ONNX Runtime thread plan: intra_threads={}, inter_threads={}, parallel_execution={}",
            thread_plan.intra_threads, thread_plan.inter_threads, thread_plan.parallel_execution
        );

        let session = builder
            .commit_from_file(&model_path)
            .map_err(|err| anyhow!("failed to load ONNX model {}: {err}", model_path.display()))?;

        let target_class_ids = resolve_target_class_ids(target_labels);

        Ok(Self {
            model_path,
            session,
            confidence_threshold,
            nms_iou_threshold,
            target_class_ids,
            input_width: DEFAULT_INPUT_WIDTH,
            input_height: DEFAULT_INPUT_HEIGHT,
            input_chw_buffer: vec![114.0 / 255.0; 3 * DEFAULT_INPUT_WIDTH * DEFAULT_INPUT_HEIGHT],
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn warmup(&mut self) -> Result<()> {
        let blank = vec![0_u8; self.input_width * self.input_height * 4];
        let frame_meta = FrameMetadata {
            frame_index: 0,
            timestamp_ms: now_ms(),
        };
        let _ = self.infer_with_metadata(
            &blank,
            self.input_width as u32,
            self.input_height as u32,
            frame_meta,
        )?;
        Ok(())
    }

    pub fn infer(
        &mut self,
        rgba_frame: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<DetectionResult>> {
        let frame_meta = FrameMetadata {
            frame_index: 0,
            timestamp_ms: now_ms(),
        };
        self.infer_with_metadata(rgba_frame, width, height, frame_meta)
    }

    pub fn infer_with_metadata(
        &mut self,
        rgba_frame: &[u8],
        width: u32,
        height: u32,
        frame_meta: FrameMetadata,
    ) -> Result<Vec<DetectionResult>> {
        let letterbox = preprocess_rgba_to_chw_into(
            rgba_frame,
            width,
            height,
            self.input_width,
            self.input_height,
            &mut self.input_chw_buffer,
        )?;

        let input = ArrayView4::from_shape(
            (1, 3, self.input_height, self.input_width),
            &self.input_chw_buffer,
        )
        .context("failed to build model input tensor view")?;

        let outputs = self
            .session
            .run(ort::inputs![TensorRef::from_array_view(input)?])
            .context("ONNX Runtime inference failed")?;

        if outputs.len() == 0 {
            bail!("model produced no outputs")
        }

        let out = outputs[0]
            .try_extract_array::<f32>()
            .context("failed to extract first output tensor as f32 array")?;

        let out_slice = out
            .as_slice()
            .context("output tensor is not contiguous in memory")?;
        let decoded = decode_model_output(
            out_slice,
            out.shape(),
            &letterbox,
            &frame_meta,
            self.target_class_ids.as_deref(),
        );
        let filtered = filter_by_confidence(decoded, self.confidence_threshold);
        Ok(non_max_suppression(filtered, self.nms_iou_threshold))
    }
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

#[cfg(test)]
mod tests {
    use crate::video::frame::FrameMetadata;

    use super::decode::decode_model_output;
    use super::labels::{class_label, resolve_target_class_ids};
    use super::preprocess::{LetterboxInfo, preprocess_rgba_to_chw, remap_xywh_bbox};

    #[test]
    fn preprocess_returns_expected_tensor_size() {
        let rgba = vec![255_u8; 320 * 240 * 4];
        let (chw, meta) =
            preprocess_rgba_to_chw(&rgba, 320, 240, 640, 640).expect("preprocess should succeed");

        assert_eq!(chw.len(), 3 * 640 * 640);
        assert_eq!(meta.src_width, 320);
        assert_eq!(meta.src_height, 240);
        assert!(meta.scale > 0.0);
    }

    #[test]
    fn remaps_bbox_back_to_source_space() {
        let meta = LetterboxInfo {
            src_width: 640,
            src_height: 640,
            input_width: 640,
            input_height: 640,
            scale: 1.0,
            pad_x: 0,
            pad_y: 0,
        };
        let bbox = remap_xywh_bbox(320.0, 320.0, 100.0, 50.0, &meta).expect("bbox should be valid");
        assert!((bbox.x - 270.0).abs() < 1e-6);
        assert!((bbox.y - 295.0).abs() < 1e-6);
        assert!((bbox.width - 100.0).abs() < 1e-6);
    }

    #[test]
    fn decodes_yolo_attrs_first_output() {
        let mut output = vec![0.0_f32; 84 * 8400];
        let candidates = 8400;
        let candidate = 10;

        let write = |buf: &mut [f32], attr: usize, candidate: usize, value: f32| {
            buf[attr * candidates + candidate] = value;
        };
        write(&mut output, 0, candidate, 320.0);
        write(&mut output, 1, candidate, 320.0);
        write(&mut output, 2, candidate, 120.0);
        write(&mut output, 3, candidate, 80.0);
        write(&mut output, 4 + 14, candidate, 0.91);

        let meta = LetterboxInfo {
            src_width: 640,
            src_height: 640,
            input_width: 640,
            input_height: 640,
            scale: 1.0,
            pad_x: 0,
            pad_y: 0,
        };
        let frame = FrameMetadata {
            frame_index: 7,
            timestamp_ms: 100,
        };
        let out = decode_model_output(&output, &[1, 84, 8400], &meta, &frame, None);

        assert_eq!(out.len(), 1);
        assert_eq!(out[0].label, "bird");
        assert_eq!(out[0].frame.frame_index, 7);
        assert!((out[0].confidence - 0.91).abs() < 1e-6);
    }

    #[test]
    fn targeted_decode_keeps_bird_when_other_class_is_higher() {
        let mut output = vec![0.0_f32; 84 * 90];
        let candidates = 90;
        let candidate = 10;

        let write = |buf: &mut [f32], attr: usize, candidate: usize, value: f32| {
            buf[attr * candidates + candidate] = value;
        };
        write(&mut output, 0, candidate, 320.0);
        write(&mut output, 1, candidate, 320.0);
        write(&mut output, 2, candidate, 160.0);
        write(&mut output, 3, candidate, 120.0);
        write(&mut output, 4 + 0, candidate, 0.95);
        write(&mut output, 4 + 14, candidate, 0.89);

        let meta = LetterboxInfo {
            src_width: 640,
            src_height: 640,
            input_width: 640,
            input_height: 640,
            scale: 1.0,
            pad_x: 0,
            pad_y: 0,
        };
        let frame = FrameMetadata {
            frame_index: 7,
            timestamp_ms: 100,
        };

        let out_default = decode_model_output(&output, &[1, 84, 90], &meta, &frame, None);
        assert_eq!(out_default.len(), 1);
        assert_eq!(out_default[0].label, "person");

        let target_labels = vec!["bird".to_string()];
        let target_ids = resolve_target_class_ids(&target_labels).expect("bird class id exists");
        let out_targeted =
            decode_model_output(&output, &[1, 84, 90], &meta, &frame, Some(&target_ids));
        assert_eq!(out_targeted.len(), 1);
        assert_eq!(out_targeted[0].label, "bird");
        assert!((out_targeted[0].confidence - 0.89).abs() < 1e-6);
    }

    #[test]
    fn class_label_falls_back_for_unknown_class() {
        assert_eq!(class_label(14), "bird");
        assert_eq!(class_label(999), "class_999");
    }
}
