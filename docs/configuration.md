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
```

## Section Details

### app

- `title` (string): window title and top bar title.

### model

- `model_path` (path): ONNX model file path.

### video

- `width` (u32): requested width for camera capture.
- `height` (u32): requested height for camera capture.
- `target_fps` (u32): target processing FPS.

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

- `output_dir` (path): directory for JSON output files.
- `auto_save` (bool): when true, detection records are persisted periodically.

## Validation Rules at Startup

Startup checks validate:

- model path exists.
- camera index is non-negative.
- video file path exists when file source is used.
- `video.width` and `video.height` are greater than 0.
- detection thresholds are within [0, 1].

Warnings may be emitted for:

- `target_fps = 0`.
- output directory missing while `auto_save = true`.

## Runtime Behavior Notes

- In video file mode, effective FPS and resolution are read from the source when available.
- For camera mode, configured width/height/FPS are requested from OpenCV.
