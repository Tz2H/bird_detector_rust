# Detection Output Format

When `storage.auto_save = true`, the app writes detection results to JSON files.

## Output Path

- Directory comes from `storage.output_dir` (default: `output`).
- File name format: `session-<timestamp>.detections.json`.

## Record Schema

Each file stores a JSON array of objects.

```json
[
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
]
```

Field description:

- `session_id`: unique runtime session identifier.
- `frame_index`: source frame sequence index.
- `timestamp_ms`: frame timestamp in milliseconds.
- `label`: decoded class label.
- `confidence`: confidence score after decode and filtering.
- `bbox`: bounding box in source frame pixel coordinates.

## Flush Behavior

- Records are buffered in memory.
- Flush is triggered periodically (about every 3 seconds).
- A manual stop action also attempts a flush.

## Offline Visualization

The repository includes a Python helper in `visualization/`.

Example:

```bash
cd visualization
uv sync
uv run python visualization.py --output-dir ../output --mode all --save ./summary.png
```

See `visualization/README.md` for details.
