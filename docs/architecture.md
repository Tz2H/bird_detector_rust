# Architecture Overview

This document describes the current runtime architecture and module responsibilities.

## High-Level Pipeline

1. Parse CLI and load config.
2. Run startup checks.
3. Initialize ONNX Runtime and warm up inference.
4. Start GUI loop.
5. Read video frames from camera/file source.
6. Submit latest frame to inference workers.
7. Decode, filter, and run NMS on detections.
8. Update UI overlays, heatmap, and JSON storage.

## Main Entry

- `src/main.rs`: CLI, tracing setup, config load, startup checks, inference warmup, GUI launch.

## Module Map

- `src/config.rs`: app config schema and TOML loading.
- `src/startup.rs`: startup validation and issue reporting.
- `src/video/capture.rs`: OpenCV camera/file capture and RGBA frame conversion.
- `src/video/frame.rs`: frame payload and metadata types.
- `src/detector/inference/mod.rs`: inference engine lifecycle and ONNX session execution.
- `src/detector/inference/preprocess.rs`: letterbox resize and tensor preprocessing.
- `src/detector/inference/decode.rs`: output shape handling and detection decode.
- `src/detector/inference/threading.rs`: ONNX Runtime thread planning.
- `src/detector/inference/labels.rs`: COCO labels and target label resolution.
- `src/detector/postprocess.rs`: confidence filter and NMS.
- `src/ui/app/mod.rs`: UI app state struct and shared constants.
- `src/ui/app/core.rs`: runtime logic for frame processing and worker orchestration.
- `src/ui/app/view.rs`: egui view rendering and controls.
- `src/ui/app/helpers.rs`: helper functions shared by UI core/view.
- `src/heatmap/accumulator.rs`: decayed heatmap accumulation.
- `src/storage/models.rs`: serializable detection record schema.
- `src/storage/writer.rs`: JSON buffering and file flushing.

## Inference Concurrency Model

- UI thread keeps only one pending inference task at a time.
- Worker pool size is chosen by CPU count (clamped to 1..3).
- If a new frame arrives while one task is pending, pending frame is replaced and counted as dropped.
- Inference submission rate is capped (`MAX_INFERENCE_SUBMIT_FPS = 12`).

## ONNX Runtime Thread Plan

- `intra_threads`: CPU cores clamped to 1..16.
- `inter_threads`: 2 when CPU cores >= 8, else 1.
- Parallel execution enabled when `inter_threads > 1`.

## Storage and Heatmap

- Detection records are stored in memory and periodically flushed to JSON.
- Default flush interval is 3 seconds.
- Heatmap applies decay every update cycle and is texture-refreshed at a throttled interval.

## UI Responsibilities

- Source switch between camera and video file.
- Live preview and detection box overlay.
- Runtime metrics: FPS, inference latency, queue depth, dropped frames.
- Startup check status and latest error display.
