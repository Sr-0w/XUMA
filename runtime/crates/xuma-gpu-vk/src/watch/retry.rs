//! Write faults on blocks the guards no longer hold are tried again before Windows is asked
//! (moved out of watch.rs, AGENTS.md rule 4). vk389 (ETW, CPU samples): 127 s of the title
//! threads' time went to VirtualQuery under the write fault handler; the block had most often been
//! opened by another thread since the fault.

thread_local! {
    /// The address of this thread's last write fault that was only tried again ([`retry_first`]).
    static RETRIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Retries counted ([`retry_first`]): tried again, and faulted again at the same address.
static RETRIES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a write fault at `at` on a block the guards do not hold is only tried again: true the
/// first time; false when this thread's previous fault was at `at` and was tried again already
/// (that store fails for a cause the guards know nothing of: the full path asks Windows).
pub(super) fn retry_first(at: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let again = RETRIED.with(|r| r.replace(at)) == at;
    if again {
        RETRIED.with(|r| r.set(0));
        RETRIES[1].fetch_add(1, Relaxed);
        return false;
    }
    RETRIES[0].fetch_add(1, Relaxed);
    true
}

/// Logs the counts of [`retry_first`] (at each doubling), with the mapping changes' line.
pub(super) fn report() {
    let tried = RETRIES[0].load(std::sync::atomic::Ordering::Relaxed);
    if tried != 0 {
        static SAID_TRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if tried >= 2 * SAID_TRIED.load(std::sync::atomic::Ordering::Relaxed) {
            SAID_TRIED.store(tried, std::sync::atomic::Ordering::Relaxed);
            let again = RETRIES[1].load(std::sync::atomic::Ordering::Relaxed);
            tracing::info!(tried, again, "write faults on blocks the guards no longer hold: tried again with no query, faulted again");
        }
    }
}

/// A write fault at `at` on a block the guards do not hold (`ours`: a fault of our own copies),
/// before any VirtualQuery: true when the store can go on. Such a block was most often opened by
/// another thread since the fault: the store is tried again first ([`retry_first`]). Faulted
/// again: a block vkback guards that the guards no longer hold is reopened from what we know of it
/// (vk391: a tenth of the retried faults came back, each then paying up to three queries before
/// this reopen). Otherwise the full path (the query, the guards' open, the wait for a mapping).
pub(super) fn before_query(at: usize, ours: bool) -> bool {
    (!ours && retry_first(at)) || super::live::live_reopen(at, ours)
}

/// Whether `at` is committed read-write memory now.
pub(super) fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}
