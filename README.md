# Bird Detector Rust

Real-time bird detection desktop app built with Rust, ONNX Runtime, OpenCV, and egui.

## Features

- Camera mode and local video file mode with runtime switching.
- Dedicated capture worker thread and latest-frame handoff for low-latency preview.
- ONNX Runtime inference with configurable worker cap and runtime thread strategy.
- Adaptive preview tuning (dynamic preview FPS cap and preview downscale under UI pressure).
- Live preview with detection boxes, runtime stats, latency percentiles, and heatmap preview.
- Auto-save detection records with two storage modes:
  - async NDJSON append mode (default)
  - sync JSON-array flush mode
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
- Output format depends on `performance.async_storage`:
  - `true` (default): NDJSON (one JSON object per line)
  - `false`: JSON array (single document)
- Manual `Stop` triggers an explicit storage flush.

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
output/         Detection outputs
src/            Rust source code
visualization/  Offline plotting utility (Python)
```
