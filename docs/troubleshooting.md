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

## Output JSON Not Generated

Symptom:

- No files under `output/`.

Fix:

- Ensure `storage.auto_save = true`.
- Let the app run for a few seconds so periodic flush can happen.
- Click `Stop` once to force an additional flush attempt.

## Performance Is Lower Than Expected

Symptom:

- Low UI FPS or high inference latency.

Fix:

- Close CPU-heavy background tasks.
- Use lower-resolution camera settings in config.
- Try shorter/lighter video clips for testing.
- Check logs to verify worker pool and ONNX thread settings are applied.

## Useful Diagnostics

Run with logs:

```bash
RUST_LOG=info cargo run -- --config config/default.toml
```

Run startup + inference warmup without GUI:

```bash
cargo run -- --headless
```
