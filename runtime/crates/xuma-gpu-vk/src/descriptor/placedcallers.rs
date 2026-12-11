//! `XUMA_PLACED_CALLERS=1` (diagnostic, pass B item 3; owner: docs/xuma/pass-b.md "Lead's
//! decisions"; removal: once the release rule of placed view entries is decided): who in the
//! title makes views of placed memory (device methods 0x230 and 0x238), how often, over which
//! addresses, and how often an address comes back. It names the call sites a Ghidra audit then
//! reads (how the title recycles those views: its frame rings), instead of a static search for
//! a vtable offset that any structure may hold.
//!
//! Per (return address into the title, unordered): calls, distinct view addresses (up to a cap),
//! calls whose address was seen before at that site, lowest and highest address. A line every
//! 10 s with the busiest sites. Off (no switch): one relaxed load per call.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

/// Addresses kept per site for the distinct count.
const CAP: usize = 200_000;

#[derive(Default)]
struct Site {
    calls: u64,
    again: u64,
    seen: HashSet<u64>,
    low: u64,
    high: u64,
}

struct State {
    sites: HashMap<(usize, bool), Site>,
    last: std::time::Instant,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_PLACED_CALLERS").is_ok_and(|v| v == "1"))
}

/// The return address into the title of the device method that called `note` (three frames up),
/// as an offset into its module.
#[inline(never)]
fn title_site() -> usize {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        use windows_sys::Win32::System::LibraryLoader::{GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleHandleExW};
        let mut frame = std::ptr::null_mut();
        // SAFETY: room for one frame; skips this function, `note` and the device method.
        if unsafe { RtlCaptureStackBackTrace(3, 1, &mut frame, std::ptr::null_mut()) } == 1 {
            let mut module = std::ptr::null_mut();
            // SAFETY: looks up the module holding the address, no reference taken.
            let found = unsafe { GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, frame as *const u16, &mut module) };
            return if found != 0 { frame as usize - module as usize } else { frame as usize };
        }
    }
    0
}

/// A placed view of `address` was made (`unordered`: device method 0x238).
#[inline(never)]
pub(super) fn note(unordered: bool, address: u64) {
    if !on() {
        return;
    }
    let site = title_site();
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = g.get_or_insert_with(|| State { sites: HashMap::new(), last: std::time::Instant::now() });
    let s = st.sites.entry((site, unordered)).or_default();
    s.calls += 1;
    if s.calls == 1 || address < s.low {
        s.low = address;
    }
    s.high = s.high.max(address);
    if s.seen.contains(&address) {
        s.again += 1;
    } else if s.seen.len() < CAP {
        s.seen.insert(address);
    }
    if st.last.elapsed() >= std::time::Duration::from_secs(10) {
        st.last = std::time::Instant::now();
        let mut v: Vec<_> = st.sites.iter().collect();
        v.sort_by_key(|(_, s)| std::cmp::Reverse(s.calls));
        let total: u64 = st.sites.values().map(|s| s.calls).sum();
        let lines: Vec<String> = v
            .iter()
            .take(12)
            .map(|((site, uav), s)| format!("+{site:#x} {} calls {} distinct {}{} seen again {} range {:#x}..{:#x}", if *uav { "uav" } else { "srv" }, s.calls, s.seen.len(), if s.seen.len() >= CAP { "+" } else { "" }, s.again, s.low, s.high))
            .collect();
        tracing::info!("placed views by title call site ({} sites, {total} calls): {}", st.sites.len(), lines.join("; "));
    }
}
