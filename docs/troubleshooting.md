# Troubleshooting

This page lists common runtime issues and practical fixes.

## Startup Failed: model path not found

Symptom:

- Startup check reports missing model file.

Fix:

- Put an ONNX model at the configured path.
- Or pass a config file with a valid `model.model_path`.

## Startup Failed: video file not found

Symptom:

- Startup check fails when source is configured as file.

Fix:

- Verify `[video.source] kind = "file"` and `path` exists.
- For quick smoke test, switch source to camera.

## Startup Failed: performance.max_inference_workers must be greater than 0

Symptom:

- Startup check reports worker-count configuration error.

Fix:

- Set `performance.max_inference_workers` to at least `1`.

## OpenCV Cannot Open Camera or Video

Symptom:

- Error such as `OpenCV cannot open camera index` or `OpenCV cannot open video file`.

Fix:

- Confirm camera index is correct.
- Confirm video codec/container is supported by local OpenCV build.
- Check OS camera permission settings.

Note:

- If capture initialization fails, the app can fall back to a synthetic stub source.

## No Detections

Symptom:

- Preview updates but no detection boxes appear.

Fix:

- Lower `detection.confidence_threshold`.
- Check `detection.target_labels` contains valid COCO labels (for example `bird`).
- Verify model input/output layout is compatible with current decode logic.

## Output File Exists But JSON Parsing Fails

Symptom:

- A downstream parser expects JSON array, but loading output fails.

Cause:

- `performance.async_storage = true` writes NDJSON (one JSON object per line).

Fix:

- Either update parser to support NDJSON.
- Or set `performance.async_storage = false` to emit JSON array format.

## Output Not Flushed Yet

Symptom:

- File exists but appears partially written or stale.

Fix:

- Click `Stop detection` to force explicit flush.
- In async mode, worker also flushes periodically (timeout/batch).
- Wait briefly before reading files immediately after start.

## Performance Is Lower Than Expected

Symptom:

- Low UI FPS or high inference latency.

Fix:

- Close CPU-heavy background tasks.
- Use lower-resolution camera settings in config.
- Keep `performance.max_inference_workers` conservative (often `1` works best for UI smoothness).
- Keep `performance.ort_intra_threads = "auto_safe"` (currently the supported mode).
- Check runtime panel p95 latency metrics (UI/Capture/Upload/Flush) to identify bottleneck.

## Useful Diagnostics

Run with logs:

```bash
RUST_LOG=info cargo run -- --config config/default.toml
```

Run startup + inference warmup without GUI:

```bash
cargo run -- --headless
```
