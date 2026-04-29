use crate::detector::types::DetectionResult;

pub fn filter_by_confidence(
    results: impl IntoIterator<Item = DetectionResult>,
    min_confidence: f32,
) -> Vec<DetectionResult> {
    results
        .into_iter()
        .filter(|d| d.confidence >= min_confidence)
        .collect()
}

pub fn filter_by_labels(
    results: impl IntoIterator<Item = DetectionResult>,
    labels: &[String],
) -> Vec<DetectionResult> {
    let normalized: Vec<String> = labels
        .iter()
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|l| !l.is_empty())
        .collect();

    if normalized.is_empty() {
        return results.into_iter().collect();
    }

    results
        .into_iter()
        .filter(|d| {
            let label = d.label.to_ascii_lowercase();
            normalized.iter().any(|target| target == &label)
        })
        .collect()
}

pub fn iou(a: &crate::detector::types::BoundingBox, b: &crate::detector::types::BoundingBox) -> f32 {
    let ax2 = a.x + a.width;
    let ay2 = a.y + a.height;
    let bx2 = b.x + b.width;
    let by2 = b.y + b.height;

    let inter_x1 = a.x.max(b.x);
    let inter_y1 = a.y.max(b.y);
    let inter_x2 = ax2.min(bx2);
    let inter_y2 = ay2.min(by2);

    let inter_w = (inter_x2 - inter_x1).max(0.0);
    let inter_h = (inter_y2 - inter_y1).max(0.0);
    let inter_area = inter_w * inter_h;

    if inter_area <= 0.0 {
        return 0.0;
    }

    let union = a.area() + b.area() - inter_area;
    if union <= 0.0 {
        return 0.0;
    }

    inter_area / union
}

pub fn non_max_suppression(
    mut detections: Vec<DetectionResult>,
    iou_threshold: f32,
) -> Vec<DetectionResult> {
    if detections.len() <= 1 {
        return detections;
    }

    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));

    let mut selected: Vec<DetectionResult> = Vec::with_capacity(detections.len());
    'candidates: for candidate in detections {
        for chosen in &selected {
            if candidate.label == chosen.label
                && iou(&candidate.bbox, &chosen.bbox) >= iou_threshold
            {
                continue 'candidates;
            }
        }
        selected.push(candidate);
    }

    selected
}

#[cfg(test)]
mod tests {
    use crate::detector::types::{BoundingBox, DetectionResult};
    use crate::video::frame::FrameMetadata;

    use super::{filter_by_confidence, filter_by_labels, iou, non_max_suppression};

    #[test]
    fn filters_results_under_threshold() {
        let frame = FrameMetadata {
            frame_index: 1,
            timestamp_ms: 0,
        };

        let low = DetectionResult {
            label: "bird".to_string(),
            confidence: 0.31,
            bbox: BoundingBox {
                x: 0.0,
                y: 0.0,
                width: 10.0,
                height: 10.0,
            },
            frame: frame.clone(),
        };

        let high = DetectionResult {
            label: "bird".to_string(),
            confidence: 0.82,
            bbox: BoundingBox {
                x: 1.0,
                y: 1.0,
                width: 5.0,
                height: 5.0,
            },
            frame,
        };

        let out = filter_by_confidence(vec![low, high], 0.5);
        assert_eq!(out.len(), 1);
        assert!((out[0].confidence - 0.82).abs() < f32::EPSILON);
    }

    #[test]
    fn computes_iou() {
        let a = BoundingBox {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        };
        let b = BoundingBox {
            x: 5.0,
            y: 5.0,
            width: 10.0,
            height: 10.0,
        };

        let out = iou(&a, &b);
        assert!((out - (25.0 / 175.0)).abs() < 1e-6);
    }

    #[test]
    fn nms_keeps_highest_for_overlaps() {
        let frame = FrameMetadata {
            frame_index: 1,
            timestamp_ms: 0,
        };
        let high = DetectionResult {
            label: "bird".to_string(),
            confidence: 0.9,
            bbox: BoundingBox {
                x: 10.0,
                y: 10.0,
                width: 40.0,
                height: 40.0,
            },
            frame: frame.clone(),
        };

        let low = DetectionResult {
            label: "bird".to_string(),
            confidence: 0.6,
            bbox: BoundingBox {
                x: 12.0,
                y: 12.0,
                width: 39.0,
                height: 39.0,
            },
            frame,
        };

        let out = non_max_suppression(vec![low, high], 0.5);
        assert_eq!(out.len(), 1);
        assert!((out[0].confidence - 0.9).abs() < f32::EPSILON);
    }

    #[test]
    fn filters_results_by_label_case_insensitive() {
        let frame = FrameMetadata {
            frame_index: 1,
            timestamp_ms: 0,
        };
        let bird = DetectionResult {
            label: "bird".to_string(),
            confidence: 0.9,
            bbox: BoundingBox {
                x: 0.0,
                y: 0.0,
                width: 10.0,
                height: 10.0,
            },
            frame: frame.clone(),
        };
        let person = DetectionResult {
            label: "person".to_string(),
            confidence: 0.9,
            bbox: BoundingBox {
                x: 10.0,
                y: 10.0,
                width: 10.0,
                height: 10.0,
            },
            frame,
        };

        let labels = vec!["BIRD".to_string()];
        let out = filter_by_labels(vec![bird, person], &labels);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].label, "bird");
    }
}
