#[derive(Debug, Clone)]
pub struct RuntimeStats {
    pub fps: f32,
    pub inference_ms: f32,
    pub queue_depth: usize,
    pub dropped_frames: u64,
}

impl Default for RuntimeStats {
    fn default() -> Self {
        Self {
            fps: 0.0,
            inference_ms: 0.0,
            queue_depth: 0,
            dropped_frames: 0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct AppState {
    pub running: bool,
    pub stats: RuntimeStats,
}
