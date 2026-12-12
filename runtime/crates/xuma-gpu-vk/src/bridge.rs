//! Calls into umem and vkback through the in-process bridge (`vkback-bridge`), and the end of the
//! process.
//!
//! Every call goes through [`call`], and every way the process ends calls [`close`] first: from
//! then on calls are refused at once ([`ENDING`]), and `close` waits for the calls under way to
//! come back (the longest wait inside is the fence watcher's, 50 ms), so no thread is inside umem
//! or vkback when the exit goes on. Exits that call [`close`]: the title's `TerminateProcess` of
//! itself and its unhandled-exception filter (xuma-hle kernel.rs), the end after a suspend
//! (lifecycle.rs), a removed device (d3d12x.rs), and the CRT's `exit` before the other threads end
//! (the loader's `detach_all`, through `xuma_loader::before_threads_end`). Not covered: the
//! loader's `end_process` after its 5 s detach deadline (it may not take locks or the heap) and a
//! crash of our own code.
//!
//! (The gate was made for the Wine transport, where a thread inside a unix call at the end was
//! unwound by force and aborted the process. Natively that cause is gone; the gate is kept for
//! the exit order it gives.)

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};

/// The bridge's call codes and argument block: one definition for both sides.
#[cfg(windows)]
pub use vkback_bridge::codes;

/// The status a refused call returns (`STATUS_PROCESS_IS_TERMINATING`).
pub const ENDING: i32 = 0xC000_010A_u32 as i32;

/// How long [`close`] waits for the calls under way.
const DRAIN: std::time::Duration = std::time::Duration::from_secs(2);

/// Calls under way, and whether the gate is closed.
static INSIDE: AtomicU32 = AtomicU32::new(0);
static CLOSED: AtomicBool = AtomicBool::new(false);

/// Formats an `OP_INIT` failure message, preserving driver diagnostics such as
/// `VK_EXT_external_memory_host` requirements.
pub fn format_init_error(status: i32, ret: i64, last_error: &str) -> String {
    let trimmed = last_error.trim();
    if trimmed.is_empty() {
        format!("umem: init failed (status={status:#x}, ret={ret})")
    } else {
        format!("umem: init failed (status={status:#x}, ret={ret}): {trimmed}")
    }
}

/// Calls entry `op` of the bridge with `call`, unless the process is ending ([`ENDING`]).
///
/// # Safety
/// `call` holds what entry `op` takes (pointers in it valid for the call).
#[cfg(windows)]
pub unsafe fn call(op: u32, call: &mut codes::Call) -> i32 {
    // SAFETY: forwarded from the caller.
    unsafe { gated(|| vkback_bridge::dispatch(op, call)) }
}

/// Runs `f` unless the process is ending ([`ENDING`]), counted as a call under way.
///
/// # Safety
/// As `f`.
unsafe fn gated(f: impl FnOnce() -> i32) -> i32 {
    // Counted before the look at the gate: a `close` that sees no call under way after closing
    // is never followed by a call that got in.
    INSIDE.fetch_add(1, SeqCst);
    if CLOSED.load(SeqCst) {
        INSIDE.fetch_sub(1, SeqCst);
        return ENDING;
    }
    let r = f();
    INSIDE.fetch_sub(1, SeqCst);
    r
}

/// The process is ending: refuses further calls and waits (2 s at most) for those under way.
/// Later calls do nothing.
pub fn close() {
    if CLOSED.swap(true, SeqCst) {
        return;
    }
    // Every wait a call can be in inside the bridge ends now (events refused, CPU-sync and remap
    // waiters released, fence waiters woken): the calls under way come back within their own
    // step, not after the renderer caught up (xr81: one still inside after 2 s, exit 139).
    #[cfg(windows)]
    vkback_bridge::ending();
    let started = std::time::Instant::now();
    while INSIDE.load(SeqCst) != 0 && started.elapsed() < DRAIN {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    match INSIDE.load(SeqCst) {
        0 => tracing::info!(ms = started.elapsed().as_millis() as u64, "process ending: no thread is in umem or vkback"),
        n => tracing::warn!(threads = n, "process ending: threads still in umem or vkback after 2 s; the process may abort on the way out"),
    }
}

/// Whether [`close`] was called.
pub fn closed() -> bool {
    CLOSED.load(SeqCst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn init_errors_keep_the_driver_diagnostic() {
        let missing_ext = umem::Error::Setup("missing device extension \"VK_EXT_external_memory_host\"".into());
        let propagated = format_init_error(0, -5, &missing_ext.to_string());
        assert!(propagated.contains("VK_EXT_external_memory_host"), "{propagated}");
        assert!(propagated.contains("ret=-5"), "{propagated}");

        let bad_align = umem::Error::Setup("VK_EXT_external_memory_host min alignment 131072 exceeds 64 KiB".into());
        let propagated_align = format_init_error(0, -5, &bad_align.to_string());
        assert!(propagated_align.contains("VK_EXT_external_memory_host"), "{propagated_align}");
        assert!(propagated_align.contains("64 KiB"), "{propagated_align}");
    }

    #[test]
    fn calls_pass_until_closed() {
        // SAFETY: the closure takes nothing.
        assert_eq!(unsafe { gated(|| 7) }, 7);
        close();
        assert!(closed());
        // SAFETY: as above.
        assert_eq!(unsafe { gated(|| 7) }, ENDING);
        assert_eq!(INSIDE.load(SeqCst), 0);
    }
}
