//! CPU time of every thread of the process, by group, per frame record (frec.rs `tcpu=` and
//! `sysbusy=`): where a frame's CPU went beyond the renderer thread's own (`rcpu`), without an
//! elevated trace. The title's threads, the renderer's, the pipeline compile threads, the driver's,
//! DirectStorage's and the OS pools each show as one group, so a frame of a CPU-bound stretch can be
//! accounted for from the trace alone (2026-12-13: the boat at 2 fps left ~260 ms per frame
//! unexplained by the render core's counters).
//!
//! A group is the thread's name without its trailing number (`xuma-pipe-3` -> `xuma-pipe`); an
//! unnamed thread is grouped by the module its start address lies in (`title` for the title's
//! image, `m:<module>` otherwise). Times are the threads' cycle counts (`QueryThreadCycleTime`,
//! exact, unlike the 15.6 ms ticks of `GetThreadTimes`), turned into microseconds with the
//! time-stamp counter's rate measured against the performance counter.
//!
//! Cost: the thread list is taken again at most once a second (a Toolhelp snapshot); each record
//! reads one cycle count per thread (about a hundred system calls). Only when the latency trace
//! is on.

/// The group of a thread: its name without the trailing number and separators, else the module
/// its start address lies in.
pub fn group(name: Option<&str>, start_module: Option<&str>) -> String {
    if let Some(n) = name.map(str::trim).filter(|n| !n.is_empty()) {
        let t = n.trim_end_matches(|c: char| c.is_ascii_digit()).trim_end_matches([' ', '-', '_', '#']);
        return if t.is_empty() { n.to_owned() } else { t.to_owned() };
    }
    match start_module {
        Some(m) => {
            let base = m.rsplit(['\\', '/']).next().unwrap_or(m);
            let base = base.strip_suffix(".dll").or_else(|| base.strip_suffix(".exe")).or_else(|| base.strip_suffix(".DLL")).or_else(|| base.strip_suffix(".EXE")).unwrap_or(base);
            if base.starts_with("xuma_image") { "title".into() } else { format!("m:{}", base.to_ascii_lowercase()) }
        }
        None => "unknown".into(),
    }
}

/// Microseconds by group since the last call, largest first, groups under 1 ms left out:
/// `group:us,group:us`.
pub fn format(mut v: Vec<(String, u64)>) -> String {
    v.retain(|(_, us)| *us >= 1000);
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v.iter().map(|(g, us)| format!("{g}:{us}")).collect::<Vec<_>>().join(",")
}

#[cfg(windows)]
pub use imp::Census;

#[cfg(windows)]
mod imp {
    use std::collections::HashMap;
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next};
    use windows_sys::Win32::System::LibraryLoader::{GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW};
    use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetSystemTimes, GetThreadDescription, OpenThread, THREAD_QUERY_INFORMATION, THREAD_QUERY_LIMITED_INFORMATION};
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQueryInformationThread(thread: HANDLE, class: u32, info: *mut core::ffi::c_void, len: u32, ret: *mut u32) -> i32;
    }
    /// `ThreadQuerySetWin32StartAddress`.
    const START_ADDRESS: u32 = 9;

    struct Thread {
        handle: HANDLE,
        group: usize,
        last: u64,
        /// Seen in the last snapshot.
        alive: bool,
    }

    /// The per-thread state between records.
    pub struct Census {
        threads: HashMap<u32, Thread>,
        groups: Vec<String>,
        /// Cycles of threads that ended since the last record are lost (at most a second's worth
        /// of a thread that ended): the snapshot is not taken at each record.
        last_snapshot: std::time::Instant,
        tsc0: u64,
        qpc0: i64,
        qpf: i64,
        sys_last: Option<(u64, u64)>,
    }

    // SAFETY: the handles are only used by the thread that owns the census (the renderer's).
    unsafe impl Send for Census {}

    fn tsc() -> u64 {
        // SAFETY: rdtsc has no preconditions on x86-64.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_rdtsc()
        }
        #[cfg(not(target_arch = "x86_64"))]
        0
    }

    fn qpc() -> i64 {
        let mut v = 0i64;
        // SAFETY: an out pointer to a local.
        unsafe { QueryPerformanceCounter(&mut v) };
        v
    }

    impl Census {
        pub fn new() -> Census {
            let mut qpf = 0i64;
            // SAFETY: an out pointer to a local.
            unsafe { QueryPerformanceFrequency(&mut qpf) };
            Census { threads: HashMap::new(), groups: Vec::new(), last_snapshot: std::time::Instant::now() - std::time::Duration::from_secs(10), tsc0: tsc(), qpc0: qpc(), qpf, sys_last: None }
        }

        fn group_of(&mut self, h: HANDLE) -> usize {
            let mut name: Option<String> = None;
            let mut p: windows_sys::core::PWSTR = std::ptr::null_mut();
            // SAFETY: a thread handle opened with query rights; the string is freed below.
            if unsafe { GetThreadDescription(h, &mut p) } >= 0 && !p.is_null() {
                // SAFETY: a NUL-terminated wide string from the system.
                let len = (0..).take_while(|&i| unsafe { *p.add(i) } != 0).count();
                name = Some(String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, len) }));
                // SAFETY: the string GetThreadDescription allocated.
                unsafe { LocalFree(p as _) };
            }
            let mut module: Option<String> = None;
            if name.as_deref().is_none_or(|n| n.trim().is_empty()) {
                let mut start: usize = 0;
                // SAFETY: the out buffer is a usize, the length says so.
                let st = unsafe { NtQueryInformationThread(h, START_ADDRESS, &mut start as *mut usize as *mut _, std::mem::size_of::<usize>() as u32, std::ptr::null_mut()) };
                if st >= 0 && start != 0 {
                    let mut m = std::ptr::null_mut();
                    // SAFETY: an address in this process; the module's reference count is left alone.
                    if unsafe { GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, start as *const u16, &mut m) } != 0 {
                        let mut buf = [0u16; 260];
                        // SAFETY: a module handle and a buffer of the length given.
                        let n = unsafe { GetModuleFileNameW(m, buf.as_mut_ptr(), buf.len() as u32) } as usize;
                        module = Some(String::from_utf16_lossy(&buf[..n.min(buf.len())]));
                    } else {
                        module = Some("anonymous".into());
                    }
                }
            }
            let g = super::group(name.as_deref(), module.as_deref());
            match self.groups.iter().position(|x| *x == g) {
                Some(i) => i,
                None => {
                    self.groups.push(g);
                    self.groups.len() - 1
                }
            }
        }

        fn snapshot(&mut self) {
            for t in self.threads.values_mut() {
                t.alive = false;
            }
            // SAFETY: a system snapshot of the threads, closed below.
            let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
            if snap == INVALID_HANDLE_VALUE {
                return;
            }
            // SAFETY: plain query.
            let pid = unsafe { GetCurrentProcessId() };
            let mut e: THREADENTRY32 = unsafe { std::mem::zeroed() };
            e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
            // SAFETY: the snapshot handle and an entry with its size set.
            let mut ok = unsafe { Thread32First(snap, &mut e) } != 0;
            while ok {
                if e.th32OwnerProcessID == pid {
                    if let Some(t) = self.threads.get_mut(&e.th32ThreadID) {
                        t.alive = true;
                    } else {
                        // SAFETY: a thread of this process, opened for queries only.
                        let h = unsafe { OpenThread(THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, e.th32ThreadID) };
                        if !h.is_null() {
                            let group = self.group_of(h);
                            let mut c = 0u64;
                            // SAFETY: a thread handle with query rights.
                            unsafe { QueryThreadCycleTime(h, &mut c) };
                            self.threads.insert(e.th32ThreadID, Thread { handle: h, group, last: c, alive: true });
                        }
                    }
                }
                // SAFETY: as above.
                ok = unsafe { Thread32Next(snap, &mut e) } != 0;
            }
            // SAFETY: the snapshot handle.
            unsafe { CloseHandle(snap) };
            self.threads.retain(|_, t| {
                if !t.alive {
                    // SAFETY: a handle this census opened.
                    unsafe { CloseHandle(t.handle) };
                }
                t.alive
            });
        }

        /// Time-stamp counter ticks per microsecond, measured since the census started.
        fn tsc_per_us(&self) -> f64 {
            let dq = (qpc() - self.qpc0) as f64 / self.qpf.max(1) as f64 * 1e6;
            let dt = tsc().wrapping_sub(self.tsc0) as f64;
            if dq < 1000.0 || dt <= 0.0 { 3600.0 } else { dt / dq }
        }

        /// The words of one frame record: `tcpu=<group:us,...> sysbusy=<permille>`.
        pub fn words(&mut self) -> String {
            if self.last_snapshot.elapsed() >= std::time::Duration::from_secs(1) {
                self.snapshot();
                self.last_snapshot = std::time::Instant::now();
            }
            let rate = self.tsc_per_us();
            let mut by = vec![0u64; self.groups.len()];
            for t in self.threads.values_mut() {
                let mut c = 0u64;
                // SAFETY: a handle this census opened with query rights.
                if unsafe { QueryThreadCycleTime(t.handle, &mut c) } != 0 {
                    by[t.group] += c.saturating_sub(t.last);
                    t.last = c;
                }
            }
            let v: Vec<(String, u64)> = self.groups.iter().cloned().zip(by.into_iter().map(|c| (c as f64 / rate) as u64)).collect();
            let mut s = format!("tcpu={}", super::format(v));
            let (mut idle, mut kern, mut user): (FILETIME, FILETIME, FILETIME) = unsafe { std::mem::zeroed() };
            // SAFETY: out pointers to locals.
            if unsafe { GetSystemTimes(&mut idle, &mut kern, &mut user) } != 0 {
                let ft = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
                // Kernel time includes idle time.
                let (i, total) = (ft(idle), ft(kern) + ft(user));
                if let Some((i0, t0)) = self.sys_last {
                    let (di, dt) = (i.saturating_sub(i0), total.saturating_sub(t0));
                    if dt > 0 {
                        s.push_str(&format!(" sysbusy={}", 1000 - (di * 1000 / dt).min(1000)));
                    }
                }
                self.sys_last = Some((i, total));
            }
            s
        }
    }

    impl Drop for Census {
        fn drop(&mut self) {
            for t in self.threads.values() {
                // SAFETY: handles this census opened.
                unsafe { CloseHandle(t.handle) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_group_by_name_without_their_number_else_by_start_module() {
        assert_eq!(group(Some("xuma-pipe-13"), None), "xuma-pipe");
        assert_eq!(group(Some("dstorage 7"), None), "dstorage");
        assert_eq!(group(Some("title-main"), None), "title-main");
        assert_eq!(group(Some("vkback-live"), None), "vkback-live");
        assert_eq!(group(Some("42"), None), "42");
        assert_eq!(group(Some(""), Some(r"C:\x\xuma_image_b99f876b.dll")), "title");
        assert_eq!(group(None, Some(r"C:\WINDOWS\System32\amdvlk64.dll")), "m:amdvlk64");
        assert_eq!(group(None, Some(r"C:\WINDOWS\SYSTEM32\ntdll.dll")), "m:ntdll");
        assert_eq!(group(None, None), "unknown");
    }

    #[cfg(windows)]
    #[test]
    fn a_busy_named_thread_shows_with_its_cpu_time() {
        let go = std::sync::Arc::new(std::sync::Barrier::new(2));
        let g2 = go.clone();
        let h = std::thread::Builder::new()
            .name("census-spin-3".into())
            .spawn(move || {
                g2.wait();
                g2.wait();
                let t = std::time::Instant::now();
                let mut x = 0u64;
                while t.elapsed() < std::time::Duration::from_millis(80) {
                    x = std::hint::black_box(x.wrapping_add(1));
                }
                g2.wait();
            })
            .unwrap();
        go.wait();
        let mut c = Census::new();
        let _ = c.words();
        go.wait();
        go.wait();
        let w = c.words();
        h.join().unwrap();
        let us: u64 = w.split(['=', ',', ' ']).find_map(|p| p.strip_prefix("census-spin:")).and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("{w}"));
        assert!((50_000..400_000).contains(&us), "{w}");
    }

    #[test]
    fn the_record_lists_groups_largest_first_and_drops_those_under_a_millisecond() {
        let v = vec![("a".into(), 500), ("title".into(), 120_000), ("xuma-pipe".into(), 300_000), ("b".into(), 1000)];
        assert_eq!(format(v), "xuma-pipe:300000,title:120000,b:1000");
    }
}
