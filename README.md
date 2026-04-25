# Bird Detector Rust

Real-time bird detection desktop app built with Rust, ONNX Runtime, OpenCV, and egui.

## Features

- Camera mode and local video file mode with runtime switching.
- ONNX Runtime inference with a small worker pool for better CPU utilization.
- Live preview with detection boxes, runtime stats, and heatmap preview.
- Auto-save detection records as JSON for offline analysis.
- Headless startup check mode for CI/smoke verification.

## Quick Start

1. Make sure a YOLO ONNX model exists at `models/yolo11m.onnx`.
2. Run startup checks:

```bash
cargo run -- --headless
```

3. Launch the desktop app (uses `config/default.toml` by default):

```bash
cargo run
```

4. Run with explicit config file override:

```bash
cargo run -- --config config/custom.toml
```

## Runtime Inputs

- Camera source is selected by index.
- Video file source can be selected in UI by clicking `Import video`.
- In video mode, effective FPS and resolution follow source metadata when available.

## Output

- Detection records are saved to `output/session-<timestamp>.detections.json` when `storage.auto_save = true`.
- The app flushes JSON periodically and when stopping the stream.

## CLI

```text
--config <PATH>    Path to TOML config file (default: config/default.toml)
--headless         Run startup checks and inference warmup only
```

## Project Documentation

- [Getting Started](docs/getting-started.md)
- [Configuration Reference](docs/configuration.md)
- [Architecture Overview](docs/architecture.md)
- [Detection Output Format](docs/output-format.md)
- [Troubleshooting](docs/troubleshooting.md)

## Repository Layout

```text
config/         Runtime config templates
docs/           Project documentation
models/         ONNX model files
output/         Detection JSON outputs
src/            Rust source code
visualization/  Offline plotting utility (Python)
```
