#[derive(Debug, Clone, Copy)]
pub(super) struct OrtThreadPlan {
    pub(super) intra_threads: usize,
    pub(super) inter_threads: usize,
    pub(super) parallel_execution: bool,
}

pub(super) fn resolve_ort_thread_plan() -> OrtThreadPlan {
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let intra_threads = cpu_cores.clamp(1, 16);
    let inter_threads = if cpu_cores >= 8 { 2 } else { 1 };
    let parallel_execution = inter_threads > 1;

    OrtThreadPlan {
        intra_threads,
        inter_threads,
        parallel_execution,
    }
}
