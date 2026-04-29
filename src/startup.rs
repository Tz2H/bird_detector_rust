use tracing::{error, info, warn};

use crate::config::{AppConfig, VideoSource};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupIssueLevel {
    Error,
    Warning,
}

#[derive(Debug, Clone)]
pub struct StartupIssue {
    pub level: StartupIssueLevel,
    pub message: String,
}

#[derive(Debug, Clone, Default)]
pub struct StartupChecks {
    pub issues: Vec<StartupIssue>,
}

impl StartupChecks {
    pub fn has_errors(&self) -> bool {
        self.issues
            .iter()
            .any(|issue| issue.level == StartupIssueLevel::Error)
    }

    pub fn log_summary(&self) {
        if self.issues.is_empty() {
            info!("startup checks passed");
            return;
        }

        for issue in &self.issues {
            match issue.level {
                StartupIssueLevel::Error => error!("startup error: {}", issue.message),
                StartupIssueLevel::Warning => warn!("startup warning: {}", issue.message),
            }
        }

        let error_count = self
            .issues
            .iter()
            .filter(|i| i.level == StartupIssueLevel::Error)
            .count();
        let warning_count = self
            .issues
            .iter()
            .filter(|i| i.level == StartupIssueLevel::Warning)
            .count();

        info!(
            "startup check summary: {} error(s), {} warning(s)",
            error_count, warning_count
        );
    }
}

pub fn run_startup_checks(config: &AppConfig) -> StartupChecks {
    let mut checks = StartupChecks::default();

    if !config.model.model_path.exists() {
        checks.issues.push(StartupIssue {
            level: StartupIssueLevel::Error,
            message: format!(
                "model path not found: {}",
                config.model.model_path.display()
            ),
        });
    }

    match &config.video.source {
        VideoSource::Camera { index } => {
            if *index < 0 {
                checks.issues.push(StartupIssue {
                    level: StartupIssueLevel::Error,
                    message: format!("camera index must be non-negative, got {}", index),
                });
            }
        }
        VideoSource::File { path } => {
            if !path.exists() {
                checks.issues.push(StartupIssue {
                    level: StartupIssueLevel::Error,
                    message: format!("video file not found: {}", path.display()),
                });
            }
        }
    }

    if config.video.width == 0 || config.video.height == 0 {
        checks.issues.push(StartupIssue {
            level: StartupIssueLevel::Error,
            message: "video width and height must be greater than 0".to_string(),
        });
    }

    if config.video.target_fps == 0 {
        checks.issues.push(StartupIssue {
            level: StartupIssueLevel::Warning,
            message: "target_fps is 0; runtime loop timing will be undefined".to_string(),
        });
    }

    if config.performance.preview_fps_cap == 0 {
        checks.issues.push(StartupIssue {
            level: StartupIssueLevel::Warning,
            message:
                "performance.preview_fps_cap is 0; preview repaint loop may become too aggressive"
                    .to_string(),
        });
    }

    if config.performance.max_inference_workers == 0 {
        checks.issues.push(StartupIssue {
            level: StartupIssueLevel::Error,
            message: "performance.max_inference_workers must be greater than 0".to_string(),
        });
    }

    if !(0.0..=1.0).contains(&config.detection.confidence_threshold) {
        checks.issues.push(StartupIssue {
            level: StartupIssueLevel::Error,
            message: format!(
                "confidence_threshold out of range [0, 1]: {}",
                config.detection.confidence_threshold
            ),
        });
    }

    if !(0.0..=1.0).contains(&config.detection.nms_iou_threshold) {
        checks.issues.push(StartupIssue {
            level: StartupIssueLevel::Error,
            message: format!(
                "nms_iou_threshold out of range [0, 1]: {}",
                config.detection.nms_iou_threshold
            ),
        });
    }

    if config.storage.auto_save && !config.storage.output_dir.exists() {
        checks.issues.push(StartupIssue {
            level: StartupIssueLevel::Warning,
            message: format!(
                "output directory does not exist yet: {}",
                config.storage.output_dir.display()
            ),
        });
    }

    checks
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::config::AppConfig;

    use super::run_startup_checks;

    #[test]
    fn startup_check_flags_missing_model_as_error() {
        let mut cfg = AppConfig::default();
        cfg.model.model_path = PathBuf::from("models/definitely_missing_test_model.onnx");
        let checks = run_startup_checks(&cfg);
        assert!(checks.has_errors());
    }

    #[test]
    fn startup_check_passes_when_model_file_exists() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time should be valid")
            .as_nanos();
        let temp_model = std::env::temp_dir().join(format!("bird_detector_model_{unique}.onnx"));
        fs::write(&temp_model, b"stub model").expect("should write temp model");

        let mut cfg = AppConfig::default();
        cfg.model.model_path = temp_model.clone();

        let checks = run_startup_checks(&cfg);
        fs::remove_file(&temp_model).expect("should cleanup temp model");

        assert!(!checks.has_errors());
    }
}
