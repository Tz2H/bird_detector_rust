use tracing::warn;

use crate::detector::types::DetectionResult;
use crate::video::frame::FrameMetadata;

use super::labels::class_label;
use super::preprocess::{LetterboxInfo, remap_xywh_bbox, remap_xyxy_bbox};

pub(super) fn decode_model_output(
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
    decode_attrs_generic(
        candidates,
        attrs,
        letterbox,
        frame_meta,
        target_class_ids,
        |candidate, attr| data[attr * candidates + candidate],
    )
}

fn decode_attrs_last(
    data: &[f32],
    candidates: usize,
    attrs: usize,
    letterbox: &LetterboxInfo,
    frame_meta: &FrameMetadata,
    target_class_ids: Option<&[usize]>,
) -> Vec<DetectionResult> {
    decode_attrs_generic(
        candidates,
        attrs,
        letterbox,
        frame_meta,
        target_class_ids,
        |candidate, attr| data[candidate * attrs + attr],
    )
}

fn decode_attrs_generic(
    candidates: usize,
    attrs: usize,
    letterbox: &LetterboxInfo,
    frame_meta: &FrameMetadata,
    target_class_ids: Option<&[usize]>,
    at: impl Fn(usize, usize) -> f32,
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
        let cx = at(candidate, 0);
        let cy = at(candidate, 1);
        let w = at(candidate, 2);
        let h = at(candidate, 3);
        if w <= 0.0 || h <= 0.0 {
            continue;
        }

        let objectness = if has_objectness {
            normalize_confidence(at(candidate, 4))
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

                    let class_score = normalize_confidence(at(candidate, class_start + *class_id));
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

        let (class_id, class_score) =
            best_class_score(class_start, attrs, |class_offset| at(candidate, class_start + class_offset));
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
