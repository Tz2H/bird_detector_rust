use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AppConfig {
    #[serde(default)]
    pub app: AppSection,
    #[serde(default)]
    pub model: ModelSection,
    #[serde(default)]
    pub video: VideoSection,
    #[serde(default)]
    pub detection: DetectionSection,
    #[serde(default)]
    pub storage: StorageSection,
    #[serde(default)]
    pub performance: PerformanceSection,
}

impl AppConfig {
    pub fn load_from_optional_file(path: Option<&Path>) -> Result<Self> {
        match path {
            Some(path) => {
                let raw = fs::read_to_string(path)
                    .with_context(|| format!("failed to read config file {}", path.display()))?;
                let parsed: Self = toml::from_str(&raw)
                    .with_context(|| format!("invalid TOML in {}", path.display()))?;
                Ok(parsed)
            }
            None => Ok(Self::default()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppSection {
    pub title: String,
}

impl Default for AppSection {
    fn default() -> Self {
        Self {
            title: "Bird Detector".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSection {
    pub model_path: PathBuf,
}

impl Default for ModelSection {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("models/yolo11m.onnx"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoSection {
    #[serde(default)]
    pub source: VideoSource,
    pub width: u32,
    pub height: u32,
    pub target_fps: u32,
}

impl Default for VideoSection {
    fn default() -> Self {
        Self {
            source: VideoSource::default(),
            width: 1280,
            height: 720,
            target_fps: 60,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VideoSource {
    Camera { index: i32 },
    File { path: PathBuf },
}

impl Default for VideoSource {
    fn default() -> Self {
        Self::Camera { index: 0 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionSection {
    pub confidence_threshold: f32,
    pub nms_iou_threshold: f32,
    #[serde(default = "default_target_labels")]
    pub target_labels: Vec<String>,
}

impl Default for DetectionSection {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.25,
            nms_iou_threshold: 0.45,
            target_labels: default_target_labels(),
        }
    }
}

fn default_target_labels() -> Vec<String> {
    vec!["bird".to_string()]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageSection {
    pub output_dir: PathBuf,
    pub auto_save: bool,
}

impl Default for StorageSection {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("output"),
            auto_save: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceSection {
    pub preview_fps_cap: u32,
    pub max_inference_workers: usize,
    #[serde(default)]
    pub ort_intra_threads: OrtIntraThreadsMode,
    pub async_storage: bool,
}

impl Default for PerformanceSection {
    fn default() -> Self {
        Self {
            preview_fps_cap: 30,
            max_inference_workers: 1,
            ort_intra_threads: OrtIntraThreadsMode::AutoSafe,
            async_storage: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OrtIntraThreadsMode {
    #[default]
    AutoSafe,
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::{AppConfig, OrtIntraThreadsMode};

    #[test]
    fn load_default_config_when_path_missing() {
        let cfg = AppConfig::load_from_optional_file(None).expect("default config should load");
        assert_eq!(cfg.video.width, 1280);
        assert_eq!(cfg.video.height, 720);
    }

    #[test]
    fn load_config_from_toml_file() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time should be valid")
            .as_nanos();
        let temp_path = std::env::temp_dir().join(format!("bird_detector_cfg_{unique}.toml"));

        let raw = r#"
[app]
title = "Bird Detector Test"

[model]
model_path = "models/test.onnx"

[video]
width = 640
height = 480
target_fps = 24

[video.source]
kind = "camera"
index = 1

[detection]
confidence_threshold = 0.5
nms_iou_threshold = 0.4
target_labels = ["bird", "person"]

[storage]
output_dir = "output"
auto_save = true

[performance]
preview_fps_cap = 30
max_inference_workers = 1
ort_intra_threads = "auto_safe"
async_storage = true
"#;

        fs::write(&temp_path, raw).expect("should write temp config");
        let cfg =
            AppConfig::load_from_optional_file(Some(&temp_path)).expect("toml config should parse");
        fs::remove_file(PathBuf::from(&temp_path)).expect("should cleanup temp config");

        assert_eq!(cfg.app.title, "Bird Detector Test");
        assert_eq!(cfg.video.width, 640);
        assert_eq!(cfg.video.target_fps, 24);
        assert!((cfg.detection.confidence_threshold - 0.5).abs() < f32::EPSILON);
        assert_eq!(cfg.detection.target_labels, vec!["bird", "person"]);
        assert_eq!(cfg.performance.preview_fps_cap, 30);
        assert_eq!(cfg.performance.max_inference_workers, 1);
        assert_eq!(
            cfg.performance.ort_intra_threads,
            OrtIntraThreadsMode::AutoSafe
        );
        assert!(cfg.performance.async_storage);
    }
}
