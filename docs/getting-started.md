# Getting Started

This guide helps you run the project from a clean environment.

## Prerequisites

- Rust toolchain with edition 2024 support.
- OpenCV runtime available on the machine.
- A compatible ONNX model file (default path: `models/yolo11m.onnx`).

## Build

```bash
cargo build
```

## Health Check (Headless)

Use this before GUI launch to validate configuration and inference initialization.

```bash
cargo run -- --headless
```

Headless mode does:

- Load TOML config (uses `config/default.toml` unless `--config` is provided).
- Run startup checks.
- Initialize ONNX Runtime session.
- Execute one warmup inference.

## Launch GUI

```bash
cargo run
```

Or with explicit config override:

```bash
cargo run -- --config config/custom.toml
```

## First Run Flow

1. Start in camera mode by default.
2. In the left control panel, select `Camera` or `Video file`.
3. For video files, click `Import video` and then `Apply source`.
4. Click `Start detection` / `Stop detection` to control runtime processing.

## Performance Defaults (Ver 2.0)

Default `config/default.toml` enables:

- `performance.preview_fps_cap = 30`
- `performance.max_inference_workers = 1`
- `performance.ort_intra_threads = "auto_safe"`
- `performance.async_storage = true`

## Output Notes

- Output file path: `output/session-<timestamp>.detections.json`.
- With `async_storage = true`, file content is NDJSON.
- With `async_storage = false`, file content is JSON array.

## Logging

Set log level through `RUST_LOG`.

```bash
RUST_LOG=info cargo run
```

## Next Documents

- [Configuration Reference](configuration.md)
- [Architecture Overview](architecture.md)
- [Detection Output Format](output-format.md)
- [Troubleshooting](troubleshooting.md)
