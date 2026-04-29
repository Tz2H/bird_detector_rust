# Detection Output Format

When `storage.auto_save = true`, the app writes detection results to files under `storage.output_dir`.

## Output Path

- Directory comes from `storage.output_dir` (default: `output`).
- File name format: `session-<timestamp>.detections.json`.

## Record Schema

Each detection record uses this schema:

```json
{
  "session_id": "session-1710000000000",
  "frame_index": 42,
  "timestamp_ms": 1234,
  "label": "bird",
  "confidence": 0.87,
  "bbox": {
    "x": 412.5,
    "y": 233.0,
    "width": 96.0,
    "height": 74.0
  }
}
```

Field description:

- `session_id`: unique runtime session identifier.
- `frame_index`: source frame sequence index.
- `timestamp_ms`: frame timestamp in milliseconds.
- `label`: decoded class label.
- `confidence`: confidence score after decode and filtering.
- `bbox`: bounding box in source frame pixel coordinates.

## File Encoding Modes

Actual file format depends on `performance.async_storage`.

### 1) Async Mode (`async_storage = true`, default)

- File is NDJSON (newline-delimited JSON).
- One record per line.
- Example:

```json
{"session_id":"session-1710000000000","frame_index":1,"timestamp_ms":11,"label":"bird","confidence":0.82,"bbox":{"x":10.0,"y":20.0,"width":50.0,"height":40.0}}
{"session_id":"session-1710000000000","frame_index":2,"timestamp_ms":45,"label":"bird","confidence":0.79,"bbox":{"x":14.0,"y":23.0,"width":48.0,"height":38.0}}
```

- Flush behavior:
  - periodic worker timeout flush (`~500ms`)
  - worker batch-size flush (`64` records)
  - explicit flush (for example pressing `Stop`)
  - shutdown/drop flush

### 2) Sync Mode (`async_storage = false`)

- File is a single JSON array.
- Records are buffered in memory and flushed as one full document.
- Example:

```json
[
  {
    "session_id": "session-1710000000000",
    "frame_index": 1,
    "timestamp_ms": 11,
    "label": "bird",
    "confidence": 0.82,
    "bbox": {"x": 10.0, "y": 20.0, "width": 50.0, "height": 40.0}
  }
]
```

## Offline Visualization

The repository includes a Python helper in `visualization/`.

It supports both JSON-array and NDJSON files.

Example:

```bash
cd visualization
uv sync
uv run python visualization.py --output-dir ../output --mode all --save ./summary.png
```

See `visualization/README.md` for details.
