use serde::{Deserialize, Serialize};

use crate::detector::types::{BoundingBox, DetectionResult};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionRecord {
    pub session_id: String,
    pub frame_index: u64,
    pub timestamp_ms: u128,
    pub label: String,
    pub confidence: f32,
    pub bbox: BoundingBox,
}

impl DetectionRecord {
    pub fn from_detection(session_id: &str, detection: &DetectionResult) -> Self {
        Self {
            session_id: session_id.to_string(),
            frame_index: detection.frame.frame_index,
            timestamp_ms: detection.frame.timestamp_ms,
            label: detection.label.clone(),
            confidence: detection.confidence,
            bbox: detection.bbox,
        }
    }
}
