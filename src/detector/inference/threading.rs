use crate::config::OrtIntraThreadsMode;

#[derive(Debug, Clone, Copy)]
pub(super) struct OrtThreadPlan {
    pub(super) intra_threads: usize,
    pub(super) inter_threads: usize,
    pub(super) parallel_execution: bool,
}

pub(super) fn resolve_ort_thread_plan(mode: OrtIntraThreadsMode) -> OrtThreadPlan {
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let intra_threads = match mode {
        OrtIntraThreadsMode::AutoSafe => {
            if cpu_cores >= 10 {
                cpu_cores.saturating_sub(2).clamp(2, 8)
            } else {
                cpu_cores.saturating_sub(1).clamp(1, 4)
            }
        }
    };

    let inter_threads = 1;
    let parallel_execution = false;

    OrtThreadPlan {
        intra_threads,
        inter_threads,
        parallel_execution,
    }
}
