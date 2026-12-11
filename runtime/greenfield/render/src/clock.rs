//! The clocks a title reads in its timestamps: the GPU's (100 MHz ticks from the renderer's start)
//! and the system's (the title's QueryPerformanceCounter, in 100 ns ticks).

/// The GPU timestamp: 10 ns ticks since the first call.
pub fn gpu() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let start = *START.get_or_init(std::time::Instant::now);
    (start.elapsed().as_nanos() / 10) as u64
}

/// The system timestamp: QueryPerformanceCounter in 100 ns ticks.
#[cfg(windows)]
pub fn system() -> u64 {
    use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    static FREQ: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    let freq = *FREQ.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: a plain query into a local.
        unsafe { QueryPerformanceFrequency(&mut f) };
        f.max(1)
    });
    let mut qpc = 0i64;
    // SAFETY: as above.
    unsafe { QueryPerformanceCounter(&mut qpc) };
    ((qpc as u128 * 10_000_000) / freq as u128) as u64
}

#[cfg(not(windows))]
pub fn system() -> u64 {
    gpu() / 10
}
