//! M0 instrument E1 (docs/xuma/memory-architecture-study.md 3.5): who writes a page after DirectStorage
//! filled it. `XUMA_E1_PAGES=<page>,<page>...` (title addresses of 64 KiB pages; diagnostic, off by
//! default, not a picture or performance run). Once a DirectStorage address request has written a
//! watched page, every view of it the page ledger knows (the title's address and its aliases, such as
//! the linear pool view) is made read-only. Each CPU write then faults here: the writer's instruction
//! address and thread, the written address and the 8 bytes there before and after the write are
//! logged; the instruction is run once with the page writable (single step) and the page is armed
//! again. Corruption G at a fixed address (vk138, vk140, vk145: 0x55a11d2d8) is read by the title
//! after bytes there changed since DirectStorage wrote them: this names the code that changed them.
//!
//! Not seen: GPU writes (E2), kernel writes (a read-only view makes a kernel write into it fail: a
//! DirectStorage raw read into a watched page after arming is retried by dstorage's own path).
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};

const PAGE: usize = 64 << 10;

static PAGES: LazyLock<Vec<usize>> = LazyLock::new(|| {
    std::env::var("XUMA_E1_PAGES")
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|p| usize::from_str_radix(p.trim().trim_start_matches("0x"), 16).ok())
                .map(|p| p & !(PAGE - 1))
                .collect()
        })
        .unwrap_or_default()
});

/// Armed views (64 KiB page address) -> the watched page they show.
static ARMED: LazyLock<Mutex<HashMap<usize, usize>>> = LazyLock::new(Default::default);
static STARTED: AtomicBool = AtomicBool::new(false);
static WRITES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The view this thread is single-stepping a write into, and the written address and old bytes.
    static STEPPING: std::cell::Cell<Option<(usize, usize, u64, usize)>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn on() -> bool {
    !PAGES.is_empty()
}

/// Registers the handler (first in line).
pub(crate) fn start() {
    if !on() || STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    // SAFETY: a handler that only acts on its own armed pages and its own single steps.
    unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
    tracing::warn!(pages = ?PAGES.iter().map(|p| format!("{p:#x}")).collect::<Vec<_>>(), "E1 write watch on (XUMA_E1_PAGES): not a picture or performance run");
}

/// DirectStorage wrote `[at, at + len)` through title addresses: watched pages in it are armed.
pub(crate) fn after_ds_write(at: usize, len: usize) {
    if !on() {
        return;
    }
    start();
    for &page in PAGES.iter() {
        if page < at + len && at < page + PAGE {
            arm(page, at, len);
        }
    }
}

fn arm(page: usize, at: usize, len: usize) {
    let views: Vec<usize> = {
        let ledger = umem::ledger::lock();
        ledger.shown_at(page as u64).map(|(_, p)| p.views.iter().map(|&v| v as usize).collect()).unwrap_or_else(|| vec![page])
    };
    let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    for v in views {
        let mut old = 0;
        // SAFETY: a view of title memory the ledger names; only its protection changes.
        if unsafe { VirtualProtect(v as *const _, PAGE, PAGE_READONLY, &mut old) } != 0 {
            armed.insert(v, page);
        }
    }
    tracing::warn!(page = format_args!("{page:#x}"), ds = format_args!("[{at:#x}+{len:#x})"), views = armed.len(), "E1: page armed after a DirectStorage write");
}

unsafe extern "system" fn on_fault(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_SINGLE_STEP, NTSTATUS};
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    const TRAP_FLAG: u32 = 0x100;
    // SAFETY: the system passes the exception being dispatched and its context.
    let (r, ctx) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if r.ExceptionCode == EXCEPTION_SINGLE_STEP as NTSTATUS {
        let Some((view, addr, before, rip)) = STEPPING.with(|s| s.take()) else { return CONTINUE_SEARCH };
        // SAFETY: the address was just written by the stepped instruction; the view is writable still.
        let after = unsafe { std::ptr::read_unaligned((addr & !7) as *const u64) };
        let mut old = 0;
        // SAFETY: as in `arm`.
        unsafe { VirtualProtect(view as *const _, PAGE, PAGE_READONLY, &mut old) };
        ctx.EFlags &= !TRAP_FLAG;
        let n = WRITES.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50_000 || n.is_power_of_two() {
            let (base, module) = module_of(rip);
            tracing::warn!(
                n,
                writer = format_args!("{module}+{:#x}", rip.wrapping_sub(base)),
                thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
                at = format_args!("{addr:#x}"),
                before = format_args!("{before:016x}"),
                after = format_args!("{after:016x}"),
                "E1: CPU write into a watched page"
            );
        }
        return CONTINUE_EXECUTION;
    }
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 || r.ExceptionInformation[0] != 1 {
        return CONTINUE_SEARCH;
    }
    let addr = r.ExceptionInformation[1];
    let view = addr & !(PAGE - 1);
    if !ARMED.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&view) {
        return CONTINUE_SEARCH;
    }
    // SAFETY: the page is readable (read-only).
    let before = unsafe { std::ptr::read_unaligned((addr & !7) as *const u64) };
    let mut old = 0;
    // SAFETY: as in `arm`.
    unsafe { VirtualProtect(view as *const _, PAGE, PAGE_READWRITE, &mut old) };
    STEPPING.with(|s| s.set(Some((view, addr, before, ctx.Rip as usize))));
    ctx.EFlags |= TRAP_FLAG;
    CONTINUE_EXECUTION
}

/// The module holding `rip` and its base (the title's image is a DLL of the loader's).
fn module_of(rip: usize) -> (usize, String) {
    use windows_sys::Win32::System::LibraryLoader::{GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW};
    let mut m = std::ptr::null_mut();
    // SAFETY: plain module lookup by address.
    if unsafe { GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, rip as *const u16, &mut m) } == 0 {
        return (0, "?".into());
    }
    let mut name = [0u16; 260];
    // SAFETY: a buffer of 260 units.
    let n = unsafe { GetModuleFileNameW(m, name.as_mut_ptr(), name.len() as u32) } as usize;
    let full = String::from_utf16_lossy(&name[..n]);
    (m as usize, full.rsplit(['\\', '/']).next().unwrap_or("?").to_string())
}
