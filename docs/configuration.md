# Configuration Reference

Runtime configuration is loaded from TOML.
If `--config <PATH>` is provided, that file is used; otherwise `config/default.toml` is used.

## Default Configuration

```toml
[app]
title = "Bird Detector"

[model]
model_path = "models/yolo11m.onnx"

[video]
width = 1280
height = 720
target_fps = 60

[video.source]
kind = "camera"
index = 0

[detection]
confidence_threshold = 0.25
nms_iou_threshold = 0.45
target_labels = ["bird"]

[storage]
output_dir = "output"
auto_save = true

[performance]
preview_fps_cap = 30
max_inference_workers = 1
ort_intra_threads = "auto_safe"
async_storage = true
```

## Section Details

### app

- `title` (string): window title and top bar title.

### model

- `model_path` (path): ONNX model file path.

### video

- `width` (u32): requested width for camera capture.
- `height` (u32): requested height for camera capture.
- `target_fps` (u32): source-side target processing FPS.

### video.source

Use one source mode.

Camera mode:

```toml
[video.source]
kind = "camera"
index = 0
```

Video file mode:

```toml
[video.source]
kind = "file"
path = "assets/sample.mp4"
```

### detection

- `confidence_threshold` (f32 in [0, 1]): minimum confidence after decoding.
- `nms_iou_threshold` (f32 in [0, 1]): IoU threshold used by NMS.
- `target_labels` (string array): class names to keep during decode, case-insensitive COCO labels.

### storage

- `output_dir` (path): directory for detection output files.
- `auto_save` (bool): enable storage output.

### performance

- `preview_fps_cap` (u32): capture-worker preview FPS cap baseline.
- `max_inference_workers` (usize): upper bound for spawned inference workers.
  - Actual worker count is also limited by CPU and internal hard cap.
- `ort_intra_threads` (enum): ONNX Runtime intra-thread mode.
  - Supported now: `"auto_safe"`.
- `async_storage` (bool): storage mode switch.
  - `true`: async NDJSON append mode.
  - `false`: sync JSON array flush mode.

## Validation Rules at Startup

Startup checks validate:

- model path exists.
- camera index is non-negative.
- video file path exists when file source is used.
- `video.width` and `video.height` are greater than 0.
- `detection.confidence_threshold` and `detection.nms_iou_threshold` are within [0, 1].
- `performance.max_inference_workers > 0`.

Warnings may be emitted for:

- `video.target_fps = 0`.
- `performance.preview_fps_cap = 0`.
- output directory missing while `storage.auto_save = true`.

## Runtime Behavior Notes

- In video file mode, effective FPS and resolution are read from source metadata when available.
- In camera mode, configured width/height/FPS are requested from OpenCV.
- UI repaint pace is controlled by `min(source_fps, adaptive_preview_fps_cap)`.
- `adaptive_preview_fps_cap` starts from `preview_fps_cap` and can be adjusted at runtime based on UI latency.
