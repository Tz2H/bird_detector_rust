use std::path::PathBuf;

use anyhow::{Context, Result};
use bird_detector_rust::config::AppConfig;
use bird_detector_rust::detector::inference::InferenceEngine;
use bird_detector_rust::startup::{StartupChecks, run_startup_checks};
use bird_detector_rust::ui::app::BirdDetectorApp;
use clap::Parser;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(name = "bird-detector-rust")]
#[command(about = "Rust YOLO bird detection app bootstrap")]
struct Cli {
    #[arg(
        long,
        help = "Path to a TOML config file (default: config/default.toml)"
    )]
    config: Option<PathBuf>,

    #[arg(long, default_value_t = false, help = "Run startup checks only")]
    headless: bool,
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

fn launch_gui(config: AppConfig, startup: StartupChecks, inference: InferenceEngine) -> Result<()> {
    let app_title = config.app.title.clone();

    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title(&app_title)
            .with_inner_size([1200.0, 760.0]),
        ..Default::default()
    };

    eframe::run_native(
        &app_title,
        native_options,
        Box::new(move |creation_context| {
            Ok(Box::new(BirdDetectorApp::new(
                creation_context,
                config,
                startup,
                inference,
            )))
        }),
    )
    .map_err(|err| anyhow::anyhow!(err.to_string()))
}

fn main() -> Result<()> {
    init_tracing();

    let cli = Cli::parse();
    let config_path = cli
        .config
        .unwrap_or_else(|| PathBuf::from("config/default.toml"));
    let config = AppConfig::load_from_optional_file(Some(config_path.as_path()))
        .with_context(|| format!("failed to load app config from {}", config_path.display()))?;

    let startup = run_startup_checks(&config);
    startup.log_summary();

    if startup.has_errors() {
        error!("startup checks failed; fix configuration issues and retry");
        anyhow::bail!("startup checks failed")
    }

    let mut inference = InferenceEngine::load_with_runtime_settings(
        config.model.model_path.clone(),
        config.detection.confidence_threshold,
        config.detection.nms_iou_threshold,
        &config.detection.target_labels,
        config.performance.ort_intra_threads.clone(),
    )
    .context("failed to initialize ONNX Runtime inference engine")?;
    inference
        .warmup()
        .context("failed to run ONNX warmup inference")?;
    info!("ONNX Runtime loaded and warmup inference completed");

    if cli.headless {
        info!("headless mode: startup checks passed");
        return Ok(());
    }

    launch_gui(config, startup, inference)
}
