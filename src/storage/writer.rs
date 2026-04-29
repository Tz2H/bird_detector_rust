use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};

use crate::storage::models::DetectionRecord;

const WORKER_FLUSH_INTERVAL: Duration = Duration::from_millis(500);
const WORKER_FLUSH_BATCH_SIZE: usize = 64;

#[derive(Debug)]
enum StorageCommand {
    Record(DetectionRecord),
    Flush(Sender<std::result::Result<(), String>>),
    Shutdown(Sender<std::result::Result<(), String>>),
}

#[derive(Debug)]
enum StorageMode {
    Async {
        tx: Sender<StorageCommand>,
        worker: Option<JoinHandle<()>>,
        worker_error: Arc<Mutex<Option<String>>>,
    },
    Sync {
        buffer: Vec<DetectionRecord>,
    },
}

#[derive(Debug)]
pub struct JsonStorage {
    output_path: PathBuf,
    mode: StorageMode,
    record_count: usize,
}

impl JsonStorage {
    pub fn new(output_path: PathBuf, async_storage: bool) -> Self {
        if async_storage {
            let (tx, rx) = mpsc::channel::<StorageCommand>();
            let worker_error = Arc::new(Mutex::new(None::<String>));
            let worker_error_clone = Arc::clone(&worker_error);
            let output_path_clone = output_path.clone();

            let worker = std::thread::spawn(move || {
                run_storage_worker(output_path_clone, rx, worker_error_clone);
            });

            return Self {
                output_path,
                mode: StorageMode::Async {
                    tx,
                    worker: Some(worker),
                    worker_error,
                },
                record_count: 0,
            };
        }

        Self {
            output_path,
            mode: StorageMode::Sync { buffer: Vec::new() },
            record_count: 0,
        }
    }

    pub fn push(&mut self, record: DetectionRecord) {
        self.record_count = self.record_count.saturating_add(1);
        match &mut self.mode {
            StorageMode::Async { tx, .. } => {
                let _ = tx.send(StorageCommand::Record(record));
            }
            StorageMode::Sync { buffer } => {
                buffer.push(record);
            }
        }
    }

    pub fn record_count(&self) -> usize {
        self.record_count
    }

    pub fn flush(&mut self) -> Result<()> {
        let output_path = self.output_path.clone();
        match &mut self.mode {
            StorageMode::Async {
                tx, worker_error, ..
            } => {
                let (ack_tx, ack_rx) = mpsc::channel::<std::result::Result<(), String>>();
                tx.send(StorageCommand::Flush(ack_tx))
                    .context("failed to request async storage flush")?;
                let ack = ack_rx
                    .recv()
                    .map_err(|err| anyhow!("async storage flush ack failed: {err}"))?;
                if let Err(err) = ack {
                    return Err(anyhow!(err));
                }
                if let Some(err) = worker_error.lock().ok().and_then(|guard| guard.clone()) {
                    return Err(anyhow!(err));
                }
                Ok(())
            }
            StorageMode::Sync { buffer } => Self::flush_sync_buffer(&output_path, buffer),
        }
    }

    pub fn shutdown(&mut self) -> Result<()> {
        let output_path = self.output_path.clone();
        match &mut self.mode {
            StorageMode::Async {
                tx,
                worker,
                worker_error,
            } => {
                if worker.is_none() {
                    return Ok(());
                }

                let (ack_tx, ack_rx) = mpsc::channel::<std::result::Result<(), String>>();
                tx.send(StorageCommand::Shutdown(ack_tx))
                    .context("failed to send async storage shutdown command")?;
                let ack = ack_rx
                    .recv()
                    .map_err(|err| anyhow!("async storage shutdown ack failed: {err}"))?;

                if let Some(join) = worker.take() {
                    let _ = join.join();
                }

                if let Err(err) = ack {
                    return Err(anyhow!(err));
                }
                if let Some(err) = worker_error.lock().ok().and_then(|guard| guard.clone()) {
                    return Err(anyhow!(err));
                }
                Ok(())
            }
            StorageMode::Sync { buffer } => Self::flush_sync_buffer(&output_path, buffer),
        }
    }

    fn flush_sync_buffer(output_path: &PathBuf, buffer: &[DetectionRecord]) -> Result<()> {
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory {}", parent.display())
            })?;
        }

        let raw = serde_json::to_string(buffer).context("failed to serialize detection records")?;
        fs::write(output_path, raw)
            .with_context(|| format!("failed to write {}", output_path.display()))?;
        Ok(())
    }
}

impl Drop for JsonStorage {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn run_storage_worker(
    output_path: PathBuf,
    rx: mpsc::Receiver<StorageCommand>,
    worker_error: Arc<Mutex<Option<String>>>,
) {
    let mut writer = match open_ndjson_writer(&output_path) {
        Ok(writer) => writer,
        Err(err) => {
            set_worker_error(&worker_error, err.to_string());
            drain_commands_with_error(rx, &err.to_string());
            return;
        }
    };

    let mut pending_since_flush = 0usize;

    loop {
        match rx.recv_timeout(WORKER_FLUSH_INTERVAL) {
            Ok(StorageCommand::Record(record)) => {
                if let Err(err) = append_ndjson_record(&mut writer, &record) {
                    set_worker_error(&worker_error, err.to_string());
                    continue;
                }
                pending_since_flush = pending_since_flush.saturating_add(1);
                if pending_since_flush >= WORKER_FLUSH_BATCH_SIZE {
                    if let Err(err) = writer.flush() {
                        set_worker_error(&worker_error, err.to_string());
                    } else {
                        pending_since_flush = 0;
                    }
                }
            }
            Ok(StorageCommand::Flush(ack)) => {
                let flush_result = writer.flush().map_err(|err| err.to_string());
                let _ = ack.send(flush_result);
                pending_since_flush = 0;
            }
            Ok(StorageCommand::Shutdown(ack)) => {
                let flush_result = writer.flush().map_err(|err| err.to_string());
                let _ = ack.send(flush_result);
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if pending_since_flush > 0 {
                    if let Err(err) = writer.flush() {
                        set_worker_error(&worker_error, err.to_string());
                    } else {
                        pending_since_flush = 0;
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let _ = writer.flush();
                break;
            }
        }
    }
}

fn open_ndjson_writer(output_path: &PathBuf) -> Result<BufWriter<std::fs::File>> {
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    }

    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(output_path)
        .with_context(|| format!("failed to open {} for append", output_path.display()))?;
    Ok(BufWriter::new(file))
}

fn append_ndjson_record(
    writer: &mut BufWriter<std::fs::File>,
    record: &DetectionRecord,
) -> Result<()> {
    serde_json::to_writer(&mut *writer, record).context("failed to serialize detection record")?;
    writer
        .write_all(b"\n")
        .context("failed to write NDJSON newline")?;
    Ok(())
}

fn set_worker_error(worker_error: &Arc<Mutex<Option<String>>>, message: String) {
    if let Ok(mut guard) = worker_error.lock() {
        *guard = Some(message);
    }
}

fn drain_commands_with_error(rx: mpsc::Receiver<StorageCommand>, message: &str) {
    for cmd in rx {
        match cmd {
            StorageCommand::Record(_) => {}
            StorageCommand::Flush(ack) | StorageCommand::Shutdown(ack) => {
                let _ = ack.send(Err(message.to_string()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::detector::types::{BoundingBox, DetectionResult};
    use crate::storage::models::DetectionRecord;
    use crate::video::frame::FrameMetadata;

    use super::JsonStorage;

    fn test_detection() -> DetectionResult {
        DetectionResult {
            label: "bird".to_string(),
            confidence: 0.9,
            bbox: BoundingBox {
                x: 10.0,
                y: 12.0,
                width: 50.0,
                height: 40.0,
            },
            frame: FrameMetadata {
                frame_index: 2,
                timestamp_ms: 1_000,
            },
        }
    }

    #[test]
    fn flush_writes_json_file_in_sync_mode() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time should be valid")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("bird_detector_sync_out_{unique}.json"));

        let detection = test_detection();
        let mut storage = JsonStorage::new(path.clone(), false);
        storage.push(DetectionRecord::from_detection("session-1", &detection));
        storage.flush().expect("flush should succeed");

        let raw = std::fs::read_to_string(&path).expect("should read output file");
        let parsed: serde_json::Value =
            serde_json::from_str(&raw).expect("stored json should be valid");
        assert_eq!(parsed[0]["session_id"], "session-1");

        std::fs::remove_file(path).expect("should cleanup output file");
    }

    #[test]
    fn async_mode_appends_ndjson_records() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time should be valid")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("bird_detector_async_out_{unique}.json"));

        let detection = test_detection();
        let mut storage = JsonStorage::new(path.clone(), true);
        storage.push(DetectionRecord::from_detection("session-1", &detection));
        storage.push(DetectionRecord::from_detection("session-1", &detection));
        storage.flush().expect("flush should succeed");
        storage.shutdown().expect("shutdown should succeed");

        let raw = std::fs::read_to_string(&path).expect("should read output file");
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 2);
        let parsed: serde_json::Value =
            serde_json::from_str(lines[0]).expect("first line should be valid JSON");
        assert_eq!(parsed["session_id"], "session-1");

        std::fs::remove_file(path).expect("should cleanup output file");
    }
}
