//! Diagnostic: title addresses to watch, named at run time (docs/xuma/audit/memory.md, the xr80
//! zero vertex record). Whoever finds an address worth watching (the renderer's probe, at the
//! first draw of a watched program) asks for it here; the page history (xuma-hle xmem,
//! `XUMA_PAGE_HISTORY=1`) takes the requests, prints what the physical page under it went through
//! since startup, and samples its bytes from then on. Owners of writes (the renderer's GPU stores)
//! ask [`covers`] to say when one lands there.
//!
//! Off (one relaxed load) until the first request.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static ON: AtomicBool = AtomicBool::new(false);
/// Addresses asked for and not yet taken by the history, and every address asked for.
static STATE: Mutex<(Vec<u64>, Vec<u64>)> = Mutex::new((Vec::new(), Vec::new()));
/// At most this many addresses are watched (each is sampled every 50 ms).
const MAX: usize = 32;

/// Watch title address `at` (asked again: nothing new). False when the watch is full.
pub fn request(at: u64) -> bool {
    let mut s = STATE.lock().unwrap_or_else(|p| p.into_inner());
    if s.1.contains(&at) {
        return true;
    }
    if s.1.len() >= MAX {
        return false;
    }
    s.1.push(at);
    s.0.push(at);
    ON.store(true, Relaxed);
    true
}

/// The addresses asked for since the last call (the page history's).
pub fn take() -> Vec<u64> {
    if !ON.load(Relaxed) {
        return Vec::new();
    }
    std::mem::take(&mut STATE.lock().unwrap_or_else(|p| p.into_inner()).0)
}

/// Whether anything is watched.
#[inline]
pub fn on() -> bool {
    ON.load(Relaxed)
}

/// The watched addresses inside `[at, at + len)`.
pub fn covers(at: u64, len: u64) -> Vec<u64> {
    if !on() {
        return Vec::new();
    }
    STATE.lock().unwrap_or_else(|p| p.into_inner()).1.iter().copied().filter(|&a| a >= at && a < at.saturating_add(len)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_asked_for_is_taken_once_and_covered_from_then_on() {
        assert!(request(0xc8_8765_230));
        assert!(request(0xc8_8765_230), "asked again: nothing new");
        assert_eq!(take(), [0xc8_8765_230]);
        assert!(take().is_empty());
        assert_eq!(covers(0xc8_8765_200, 0x100), [0xc8_8765_230]);
        assert!(covers(0xc8_8765_240, 0x100).is_empty());
    }
}
