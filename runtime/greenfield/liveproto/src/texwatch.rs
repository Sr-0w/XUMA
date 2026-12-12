//! The page-guard requests between a renderer and the PE side (xuma-gpu-vk, through vkback-bridge
//! `OP_LIVE_GUARDS` and `OP_LIVE_ARM`): the channel both renderers use. The legacy renderer's
//! texture watch itself stays in vkback texwatch.rs.

use std::sync::Mutex;

/// Matching unit: the console's page, the guards' block.
pub const PAGE: u64 = 64 << 10;
/// Set in a request's length: stop guarding the range (the texture went).
pub const UNGUARD: u64 = 1 << 63;
// (Until 2026-12-07 a second flag, `SYNC`, asked the PE side to synchronise stores into the
// range, and the PE side kept that by the virtual block of this address. C8 step 3: it is a mark
// of the physical pages, set in the ledger where the write is recorded, `TexWatch::sync_on_store`.)

/// Ranges (title address, length | [`UNGUARD`]) the PE side is to guard, taken by `OP_LIVE_GUARDS`.
pub static GUARD_REQUESTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The PE side's entry that takes guard requests **now**, on the calling thread (pairs of title
/// address and length with the flag bits, their count): set once when the two sides share a
/// process (`OP_LIVE_ARM`). With it a copy's guard is up before its fill is recorded, so no store
/// can fall between the fill's execution and the guard (audit P1-5a, docs/xuma/step4.md). Without
/// it (the PE side in another address space) the requests wait in [`GUARD_REQUESTS`] for the PE
/// side's next batch, and that window stays.
static ARM_NOW: std::sync::OnceLock<extern "C" fn(*const u64, usize)> = std::sync::OnceLock::new();

/// See [`ARM_NOW`].
pub fn set_arm_now(arm: extern "C" fn(*const u64, usize)) {
    let _ = ARM_NOW.set(arm);
}

/// See [`ARM_NOW`]: the entry, once set.
pub fn arm_now() -> Option<&'static extern "C" fn(*const u64, usize)> {
    ARM_NOW.get()
}

/// Guard requests from another renderer (the new render core, `XUMA_RENDER=1`): (title address,
/// length, or length | [`UNGUARD`] to stop), handed to the PE side as `publish` hands them.
pub fn request_guards(requests: &[(u64, u64)]) {
    if requests.is_empty() {
        return;
    }
    let Some(arm) = ARM_NOW.get() else {
        umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner()).extend_from_slice(requests);
        return;
    };
    let mut all = std::mem::take(&mut *umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner()));
    all.extend_from_slice(requests);
    let flat: Vec<u64> = all.iter().flat_map(|&(a, n)| [a, n]).collect();
    arm(flat.as_ptr(), all.len());
}

/// Takes up to `max` requests.
pub fn take_requests(max: usize) -> Vec<(u64, u64)> {
    let mut r = umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner());
    let n = r.len().min(max);
    r.drain(..n).collect()
}
