# Architecture Overview

This document describes the current runtime architecture and module responsibilities (Ver 2.0).

## High-Level Pipeline

1. Parse CLI and load config.
2. Run startup checks.
3. Initialize ONNX Runtime and warm up inference.
4. Start GUI loop.
5. Capture worker reads frames from camera/file source.
6. UI thread consumes the latest captured frame for preview.
7. UI submits latest frame to inference workers (single pending slot).
8. Inference workers decode, filter, and run NMS.
9. UI updates overlays, heatmap, and storage.

## Main Entry

- `src/main.rs`: CLI, tracing setup, config load, startup checks, inference warmup, GUI launch.

## Module Map

- `src/config.rs`: app config schema and TOML loading, including `[performance]` section.
- `src/startup.rs`: startup validation and issue reporting.
- `src/video/capture.rs`: OpenCV camera/file capture and RGBA frame conversion.
- `src/video/frame.rs`: frame payload and metadata types.
- `src/detector/inference/mod.rs`: inference engine lifecycle and ONNX session execution.
- `src/detector/inference/preprocess.rs`: letterbox resize and tensor preprocessing.
- `src/detector/inference/decode.rs`: output shape handling and detection decode.
- `src/detector/inference/threading.rs`: ONNX Runtime thread planning.
- `src/detector/inference/labels.rs`: COCO labels and target label resolution.
- `src/detector/postprocess.rs`: confidence filter and NMS.
- `src/ui/app/mod.rs`: UI app state struct, constants, and latency windows.
- `src/ui/app/core.rs`: runtime logic for capture worker lifecycle, frame processing, inference orchestration, storage flush hooks, and adaptive tuning.
- `src/ui/app/view.rs`: egui view rendering and controls.
- `src/ui/app/helpers.rs`: visuals/theme and helper functions.
- `src/heatmap/accumulator.rs`: decayed heatmap accumulation.
- `src/storage/models.rs`: serializable detection record schema.
- `src/storage/writer.rs`: dual storage backend (sync JSON array or async NDJSON worker).

## Capture Concurrency Model (Ver 2.0)

- Capture runs in a dedicated worker thread (`CaptureWorker`).
- Worker stores only the latest frame in a shared slot.
- End-of-stream and errors are sent back through capture events.
- Worker pacing is capped by `performance.preview_fps_cap`.

## Inference Concurrency Model

- UI keeps one pending inference task at a time.
- If a new task arrives while pending exists, pending task is replaced and counted as dropped.
- Inference submission rate is capped (`MAX_INFERENCE_SUBMIT_FPS = 12`).
- Worker pool size is chosen by CPU recommendation and bounded by:
  - `performance.max_inference_workers`
  - internal hard cap (`ABSOLUTE_MAX_INFERENCE_WORKERS = 2`)
- UI drains inference outputs with a per-tick cap (`MAX_INFERENCE_OUTPUTS_PER_TICK = 2`).

## ONNX Runtime Thread Plan

`ort_intra_threads = "auto_safe"` currently maps to:

- `intra_threads`:
  - CPU >= 10: `(cpu - 2)` clamped to `[2, 8]`
  - otherwise: `(cpu - 1)` clamped to `[1, 4]`
- `inter_threads = 1`
- `parallel_execution = false`

## Adaptive Preview and Latency Tracking

- Latency windows track p50/p95 for:
  - capture
  - texture upload
  - storage flush
  - UI frame duration
- Adaptive logic periodically adjusts:
  - `adaptive_preview_fps_cap`
  - `preview_downscale_divisor` (up to `x3`)
- Goal: keep UI responsive under load while preserving inference continuity.

## Storage and Heatmap

- Heatmap applies decay on each detection update and refreshes texture on a throttled interval.
- Storage has two modes:
  - async mode (`async_storage=true`): append NDJSON lines in worker thread.
  - sync mode (`async_storage=false`): buffer in memory and flush as JSON array.
- Manual stop triggers explicit flush; drop/shutdown path also flushes.

## UI Responsibilities

- Source switch between camera and video file.
- Live preview and detection box overlay.
- Runtime metrics (FPS, inference latency, queue, dropped frames, p50/p95 latencies).
- Startup check status and latest error display.
