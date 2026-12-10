//! The priority of the renderer's critical threads (issue #1, after victory-bogdy V1.6's raised
//! recording threads). The title runs threads at highest and time critical (vk377: 14 threads at
//! highest, 468 s of CPU; 7 at time critical, 147 s). With the title's priorities held at above
//! normal (boxon-hle kernel `SetThreadPriority`), the threads the frame waits for on our side (the
//! renderer, the list recorders, the tape recorders, the submission and descriptor helpers) run at
//! above normal too, on equal terms instead of behind them. `XUMA_RENDER_PRIORITY=0`: normal (A/B).

/// Raises the calling thread to above normal (once, at its start).
pub fn raise() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("XUMA_RENDER_PRIORITY").map_or(true, |v| v.trim() != "0")) {
        return;
    }
    #[cfg(windows)]
    // SAFETY: the calling thread's own pseudo-handle and a valid priority value.
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
}
