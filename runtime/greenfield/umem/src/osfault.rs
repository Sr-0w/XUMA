//! Failures of the host's view calls on demand, at the OS boundary (audit P1-13 test, remediation
//! step 5, docs/xuma/step5-tests.md).
//!
//! A mapping transition makes several host calls (`MapViewOfFile3` per 64 KiB view, `UnmapViewOfFile2`
//! per view taken away); the audit asks what the books say when one of them fails midway. The OS
//! cannot be made to refuse one of these calls on a valid placeholder from outside, so the failure is
//! made here, in place of the call's own result: everything above the call (umem's books, the bridge,
//! xmem, the page ledger) runs exactly as when the OS refuses, and the call's real error path
//! (placeholder restored, error returned or discarded) is the one exercised.
//!
//! Why this shape: one counter per call kind, armed with "the n-th next call fails"; always compiled
//! (the binary tested is the binary shipped, no `cfg(test)` path), and a disarmed counter costs one
//! relaxed load per host view call. Nothing arms it in production. Each injected failure is counted
//! ([`injected`]) so a test can tell an injected failure from a real one.
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// A host call that can be made to fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    /// `MapViewOfFile3` replacing a placeholder (one 64 KiB view of a section).
    MapView = 0,
    /// `UnmapViewOfFile2(.., MEM_PRESERVE_PLACEHOLDER)` taking a view away.
    UnmapView = 1,
}

const KINDS: usize = 2;
/// 0: disarmed; n: the n-th next call of the kind fails (then disarmed).
static ARMED: [AtomicU32; KINDS] = [const { AtomicU32::new(0) }; KINDS];
static INJECTED: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// The `nth` next call of `call` (1: the next one) fails with the host's out-of-resources error;
/// 0 disarms.
pub fn arm(call: Call, nth: u32) {
    ARMED[call as usize].store(nth, Ordering::SeqCst);
}

/// Disarms every kind.
pub fn disarm() {
    for a in &ARMED {
        a.store(0, Ordering::SeqCst);
    }
}

/// Whether `call` is still armed (the failure has not happened yet).
pub fn armed(call: Call) -> bool {
    ARMED[call as usize].load(Ordering::SeqCst) != 0
}

/// Failures injected so far for `call`.
pub fn injected(call: Call) -> u64 {
    INJECTED[call as usize].load(Ordering::SeqCst)
}

/// At the call site, before the host call: whether this call is to fail.
#[inline]
pub(crate) fn fails(call: Call) -> bool {
    let a = &ARMED[call as usize];
    if a.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let hit = a.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| (n != 0).then(|| n - 1)).is_ok_and(|n| n == 1);
    if hit {
        INJECTED[call as usize].fetch_add(1, Ordering::SeqCst);
    }
    hit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nth_call_fails_once() {
        assert!(!fails(Call::MapView));
        arm(Call::MapView, 3);
        assert!(!fails(Call::MapView));
        assert!(!fails(Call::MapView));
        assert!(fails(Call::MapView));
        assert!(!fails(Call::MapView));
        assert!(!armed(Call::MapView));
        assert_eq!(injected(Call::MapView), 1);
    }
}
