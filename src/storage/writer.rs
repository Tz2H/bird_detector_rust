use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};

use crate::storage::models::DetectionRecord;

#[derive(Debug, Clone)]
pub struct JsonStorage {
    output_path: PathBuf,
    buffer: Vec<DetectionRecord>,
}

impl JsonStorage {
    pub fn new(output_path: PathBuf) -> Self {
        Self {
            output_path,
            buffer: Vec::new(),
        }
    }

    pub fn push(&mut self, record: DetectionRecord) {
        self.buffer.push(record);
    }

    pub fn record_count(&self) -> usize {
        self.buffer.len()
    }

    pub fn flush(&self) -> Result<()> {
        if let Some(parent) = self.output_path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory {}", parent.display())
            })?;
        }

        let raw = serde_json::to_string(&self.buffer)
            .context("failed to serialize detection records")?;
        fs::write(&self.output_path, raw)
            .with_context(|| format!("failed to write {}", self.output_path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::detector::types::{BoundingBox, DetectionResult};
    use crate::storage::models::DetectionRecord;
    use crate::video::frame::FrameMetadata;

    use super::JsonStorage;

    #[test]
    fn flush_writes_json_file() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time should be valid")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("bird_detector_out_{unique}.json"));

        let detection = DetectionResult {
            label: "bird".to_string(),
            confidence: 0.9,
            bbox: BoundingBox {
                x: 10.0,
                y: 12.0,
                width: 50.0,
                height: 40.0,
            },
            frame: FrameMetadata {
                frame_index: 2,
                timestamp_ms: 1_000,
            },
        };

        let mut storage = JsonStorage::new(path.clone());
        storage.push(DetectionRecord::from_detection("session-1", &detection));
        storage.flush().expect("flush should succeed");

        let raw = std::fs::read_to_string(&path).expect("should read output file");
        let parsed: serde_json::Value =
            serde_json::from_str(&raw).expect("stored json should be valid");
        assert_eq!(parsed[0]["session_id"], "session-1");
        assert_eq!(parsed[0]["confidence"], 0.9);

        std::fs::remove_file(path).expect("should cleanup output file");
    }
}