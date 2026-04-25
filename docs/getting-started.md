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
4. Click `Start` and `Stop` to control runtime processing.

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
