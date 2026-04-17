use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use ndarray::ArrayView4;
use ort::logging::LogLevel;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use tracing::warn;

use crate::detector::postprocess::{filter_by_confidence, non_max_suppression};
use crate::detector::types::{BoundingBox, DetectionResult};
use crate::video::frame::FrameMetadata;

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

#[derive(Debug, Clone, Copy)]
struct LetterboxInfo {
    src_width: u32,
    src_height: u32,
    input_width: usize,
    input_height: usize,
    scale: f32,
    pad_x: usize,
    pad_y: usize,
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
        let intra_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8);
        builder = builder
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|err| anyhow!("failed to configure graph optimization level: {err}"))?;
        builder = builder
            .with_intra_threads(intra_threads)
            .map_err(|err| anyhow!("failed to configure ONNX intra threads: {err}"))?;
        builder = builder
            .with_log_level(LogLevel::Warning)
            .map_err(|err| anyhow!("failed to configure ONNX log level: {err}"))?;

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

#[cfg(test)]
fn preprocess_rgba_to_chw(
    rgba: &[u8],
    src_width: u32,
    src_height: u32,
    input_width: usize,
    input_height: usize,
) -> Result<(Vec<f32>, LetterboxInfo)> {
    let mut chw = vec![0.0_f32; 3 * input_width * input_height];
    let meta = preprocess_rgba_to_chw_into(
        rgba,
        src_width,
        src_height,
        input_width,
        input_height,
        &mut chw,
    )?;
    Ok((chw, meta))
}

fn preprocess_rgba_to_chw_into(
    rgba: &[u8],
    src_width: u32,
    src_height: u32,
    input_width: usize,
    input_height: usize,
    out_chw: &mut [f32],
) -> Result<LetterboxInfo> {
    if src_width == 0 || src_height == 0 {
        bail!("source frame dimensions must be greater than 0")
    }

    let expected_chw_len = 3 * input_width * input_height;
    if out_chw.len() != expected_chw_len {
        bail!(
            "invalid CHW buffer length: expected {}, got {}",
            expected_chw_len,
            out_chw.len()
        );
    }

    let expected_len = (src_width as usize)
        .saturating_mul(src_height as usize)
        .saturating_mul(4);
    if rgba.len() != expected_len {
        bail!(
            "invalid RGBA frame length: expected {}, got {}",
            expected_len,
            rgba.len()
        );
    }

    let scale =
        (input_width as f32 / src_width as f32).min(input_height as f32 / src_height as f32);
    let resized_w = ((src_width as f32 * scale).round() as usize)
        .max(1)
        .min(input_width);
    let resized_h = ((src_height as f32 * scale).round() as usize)
        .max(1)
        .min(input_height);
    let pad_x = (input_width - resized_w) / 2;
    let pad_y = (input_height - resized_h) / 2;

    out_chw.fill(114.0 / 255.0);
    let plane = input_width * input_height;
    let src_stride = src_width as usize * 4;

    for dy in 0..resized_h {
        let sy = ((((dy as f32) + 0.5) / scale) - 0.5)
            .round()
            .clamp(0.0, src_height as f32 - 1.0) as usize;
        let out_y = dy + pad_y;

        for dx in 0..resized_w {
            let sx = ((((dx as f32) + 0.5) / scale) - 0.5)
                .round()
                .clamp(0.0, src_width as f32 - 1.0) as usize;
            let out_x = dx + pad_x;

            let src_idx = sy * src_stride + sx * 4;
            let out_idx = out_y * input_width + out_x;

            out_chw[out_idx] = rgba[src_idx] as f32 / 255.0;
            out_chw[plane + out_idx] = rgba[src_idx + 1] as f32 / 255.0;
            out_chw[2 * plane + out_idx] = rgba[src_idx + 2] as f32 / 255.0;
        }
    }

    Ok(LetterboxInfo {
        src_width,
        src_height,
        input_width,
        input_height,
        scale,
        pad_x,
        pad_y,
    })
}

fn decode_model_output(
    data: &[f32],
    shape: &[usize],
    letterbox: &LetterboxInfo,
    frame_meta: &FrameMetadata,
    target_class_ids: Option<&[usize]>,
) -> Vec<DetectionResult> {
    if shape.is_empty() {
        return Vec::new();
    }

    if shape.len() == 3 && shape[0] == 1 {
        let dim1 = shape[1];
        let dim2 = shape[2];
        if dim1 <= 128 && dim2 > dim1 {
            return decode_attrs_first(data, dim1, dim2, letterbox, frame_meta, target_class_ids);
        }
        if dim2 <= 128 && dim1 > dim2 {
            return decode_attrs_last(data, dim1, dim2, letterbox, frame_meta, target_class_ids);
        }
        if dim2 >= 6 {
            return decode_nms_like(data, dim1, dim2, letterbox, frame_meta, target_class_ids);
        }
    }

    if shape.len() == 2 {
        let rows = shape[0];
        let cols = shape[1];
        if cols >= 6 {
            return decode_nms_like(data, rows, cols, letterbox, frame_meta, target_class_ids);
        }
        if rows <= 128 && cols > rows {
            return decode_attrs_first(data, rows, cols, letterbox, frame_meta, target_class_ids);
        }
        if cols <= 128 && rows > cols {
            return decode_attrs_last(data, rows, cols, letterbox, frame_meta, target_class_ids);
        }
    }

    warn!("unsupported output shape from model: {:?}", shape);
    Vec::new()
}

fn decode_attrs_first(
    data: &[f32],
    attrs: usize,
    candidates: usize,
    letterbox: &LetterboxInfo,
    frame_meta: &FrameMetadata,
    target_class_ids: Option<&[usize]>,
) -> Vec<DetectionResult> {
    let has_objectness = attrs > 84;
    let class_start = if has_objectness { 5 } else { 4 };
    if class_start >= attrs {
        return Vec::new();
    }

    let class_count = attrs - class_start;
    let use_targeted_decode = target_class_ids
        .map(|ids| ids.iter().any(|id| *id < class_count))
        .unwrap_or(false);

    let mut out = Vec::new();
    for candidate in 0..candidates {
        let at = |attr: usize| data[attr * candidates + candidate];

        let cx = at(0);
        let cy = at(1);
        let w = at(2);
        let h = at(3);
        if w <= 0.0 || h <= 0.0 {
            continue;
        }

        let objectness = if has_objectness {
            normalize_confidence(at(4))
        } else {
            1.0
        };
        if objectness <= 0.0 {
            continue;
        }

        let Some(bbox) = remap_xywh_bbox(cx, cy, w, h, letterbox) else {
            continue;
        };

        if use_targeted_decode {
            if let Some(class_ids) = target_class_ids {
                for class_id in class_ids {
                    if *class_id >= class_count {
                        continue;
                    }

                    let class_score = normalize_confidence(at(class_start + *class_id));
                    let confidence = (objectness * class_score).clamp(0.0, 1.0);
                    if confidence <= 0.0 {
                        continue;
                    }

                    out.push(DetectionResult {
                        label: class_label(*class_id),
                        confidence,
                        bbox,
                        frame: frame_meta.clone(),
                    });
                }
            }
            continue;
        }

        let (class_id, class_score) = best_class_score(class_start, attrs, |class_offset| {
            at(class_start + class_offset)
        });
        let confidence = (objectness * normalize_confidence(class_score)).clamp(0.0, 1.0);
        if confidence <= 0.0 {
            continue;
        }

        out.push(DetectionResult {
            label: class_label(class_id),
            confidence,
            bbox,
            frame: frame_meta.clone(),
        });
    }

    out
}

fn decode_attrs_last(
    data: &[f32],
    candidates: usize,
    attrs: usize,
    letterbox: &LetterboxInfo,
    frame_meta: &FrameMetadata,
    target_class_ids: Option<&[usize]>,
) -> Vec<DetectionResult> {
    let has_objectness = attrs > 84;
    let class_start = if has_objectness { 5 } else { 4 };
    if class_start >= attrs {
        return Vec::new();
    }

    let class_count = attrs - class_start;
    let use_targeted_decode = target_class_ids
        .map(|ids| ids.iter().any(|id| *id < class_count))
        .unwrap_or(false);

    let mut out = Vec::new();
    for candidate in 0..candidates {
        let base = candidate * attrs;
        let at = |attr: usize| data[base + attr];

        let cx = at(0);
        let cy = at(1);
        let w = at(2);
        let h = at(3);
        if w <= 0.0 || h <= 0.0 {
            continue;
        }

        let objectness = if has_objectness {
            normalize_confidence(at(4))
        } else {
            1.0
        };
        if objectness <= 0.0 {
            continue;
        }

        let Some(bbox) = remap_xywh_bbox(cx, cy, w, h, letterbox) else {
            continue;
        };

        if use_targeted_decode {
            if let Some(class_ids) = target_class_ids {
                for class_id in class_ids {
                    if *class_id >= class_count {
                        continue;
                    }

                    let class_score = normalize_confidence(at(class_start + *class_id));
                    let confidence = (objectness * class_score).clamp(0.0, 1.0);
                    if confidence <= 0.0 {
                        continue;
                    }

                    out.push(DetectionResult {
                        label: class_label(*class_id),
                        confidence,
                        bbox,
                        frame: frame_meta.clone(),
                    });
                }
            }
            continue;
        }

        let (class_id, class_score) = best_class_score(class_start, attrs, |class_offset| {
            at(class_start + class_offset)
        });
        let confidence = (objectness * normalize_confidence(class_score)).clamp(0.0, 1.0);
        if confidence <= 0.0 {
            continue;
        }

        out.push(DetectionResult {
            label: class_label(class_id),
            confidence,
            bbox,
            frame: frame_meta.clone(),
        });
    }

    out
}

fn decode_nms_like(
    data: &[f32],
    rows: usize,
    cols: usize,
    letterbox: &LetterboxInfo,
    frame_meta: &FrameMetadata,
    target_class_ids: Option<&[usize]>,
) -> Vec<DetectionResult> {
    if cols < 6 {
        return Vec::new();
    }

    let mut out = Vec::new();
    for row in 0..rows {
        let base = row * cols;
        let mut x1 = data[base];
        let mut y1 = data[base + 1];
        let mut x2 = data[base + 2];
        let mut y2 = data[base + 3];
        let confidence = normalize_confidence(data[base + 4]);
        let class_id = data[base + 5].max(0.0) as usize;

        if confidence <= 0.0 {
            continue;
        }

        if let Some(selected_ids) = target_class_ids
            && !selected_ids.contains(&class_id)
        {
            continue;
        }

        if x2 <= 1.5 && y2 <= 1.5 {
            x1 *= letterbox.input_width as f32;
            x2 *= letterbox.input_width as f32;
            y1 *= letterbox.input_height as f32;
            y2 *= letterbox.input_height as f32;
        }

        if let Some(bbox) = remap_xyxy_bbox(x1, y1, x2, y2, letterbox) {
            out.push(DetectionResult {
                label: class_label(class_id),
                confidence,
                bbox,
                frame: frame_meta.clone(),
            });
        }
    }

    out
}

fn best_class_score(
    class_start: usize,
    attrs: usize,
    get_score: impl Fn(usize) -> f32,
) -> (usize, f32) {
    let class_count = attrs - class_start;
    let mut best_class = 0usize;
    let mut best_score = f32::MIN;
    for class_offset in 0..class_count {
        let score = get_score(class_offset);
        if score > best_score {
            best_score = score;
            best_class = class_offset;
        }
    }

    (best_class, best_score)
}

fn normalize_confidence(raw: f32) -> f32 {
    if raw.is_nan() {
        return 0.0;
    }

    if (0.0..=1.0).contains(&raw) {
        return raw;
    }

    (1.0 / (1.0 + (-raw).exp())).clamp(0.0, 1.0)
}

fn remap_xywh_bbox(
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    letterbox: &LetterboxInfo,
) -> Option<BoundingBox> {
    let x1 = cx - w / 2.0;
    let y1 = cy - h / 2.0;
    let x2 = cx + w / 2.0;
    let y2 = cy + h / 2.0;
    remap_xyxy_bbox(x1, y1, x2, y2, letterbox)
}

fn remap_xyxy_bbox(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    letterbox: &LetterboxInfo,
) -> Option<BoundingBox> {
    let mut x1 = (x1 - letterbox.pad_x as f32) / letterbox.scale;
    let mut y1 = (y1 - letterbox.pad_y as f32) / letterbox.scale;
    let mut x2 = (x2 - letterbox.pad_x as f32) / letterbox.scale;
    let mut y2 = (y2 - letterbox.pad_y as f32) / letterbox.scale;

    x1 = x1.clamp(0.0, letterbox.src_width as f32);
    y1 = y1.clamp(0.0, letterbox.src_height as f32);
    x2 = x2.clamp(0.0, letterbox.src_width as f32);
    y2 = y2.clamp(0.0, letterbox.src_height as f32);

    if x2 <= x1 || y2 <= y1 {
        return None;
    }

    Some(BoundingBox {
        x: x1,
        y: y1,
        width: x2 - x1,
        height: y2 - y1,
    })
}

fn class_label(class_id: usize) -> String {
    if let Some(name) = COCO_CLASSES.get(class_id) {
        (*name).to_string()
    } else {
        format!("class_{class_id}")
    }
}

fn class_id_for_label(name: &str) -> Option<usize> {
    COCO_CLASSES
        .iter()
        .position(|candidate| candidate.eq_ignore_ascii_case(name))
}

fn resolve_target_class_ids(labels: &[String]) -> Option<Vec<usize>> {
    if labels.is_empty() {
        return None;
    }

    let mut ids: Vec<usize> = Vec::new();
    for label in labels {
        let normalized = label.trim();
        if normalized.is_empty() {
            continue;
        }

        if let Some(class_id) = class_id_for_label(normalized) {
            if !ids.contains(&class_id) {
                ids.push(class_id);
            }
        } else {
            warn!(
                "target label '{}' is not in COCO classes and will be ignored",
                label
            );
        }
    }

    if ids.is_empty() { None } else { Some(ids) }
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

const COCO_CLASSES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

#[cfg(test)]
mod tests {
    use super::{
        LetterboxInfo, class_label, decode_model_output, preprocess_rgba_to_chw, remap_xywh_bbox,
        resolve_target_class_ids,
    };
    use crate::video::frame::FrameMetadata;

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
        let mut output = vec![0.0_f32; 1 * 84 * 8400];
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
        let mut output = vec![0.0_f32; 1 * 84 * 90];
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
