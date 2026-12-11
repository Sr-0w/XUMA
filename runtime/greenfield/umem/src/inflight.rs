//! Which title pages GPU work that is recorded, or submitted and not completed, names (C0's
//! recorded / submitted / completed tracking; remediation step 2, docs/xuma/remediation.md). The
//! renderer notes the pages each access it sets up reaches (`note`), seals what it recorded into the
//! batch about to be submitted (`seal`), and drops completed batches (`retire`); the title's unmap,
//! remap and release paths ask `over`: a hit means the title changes pages its own unfinished GPU
//! work names, which the console's semantics leaves to the title's discipline and XUMA checks
//! (rule 32 at the caller).
//!
//! Always on (it was the diagnostic E4 behind `XUMA_E4=1` until the audit of 2026-12-06). The limit,
//! declared: addresses a shader computes from data (by-address reads off the memory base) are not
//! set up by the renderer and are not seen; they read through the title window, whose binds follow
//! the call as the console's page tables do.
use std::collections::{BTreeMap, HashSet};
use std::sync::{LazyLock, Mutex};

const PAGE: u64 = 64 << 10;
/// Recording threads note concurrently (the tape's workers): one shard each, by thread.
const SHARDS: usize = 16;

/// Kept for callers that asked whether the tracking runs: it always does.
pub fn on() -> bool {
    true
}

#[derive(Default)]
struct Batches {
    /// Pages named by each sealed batch (timeline serial), until it completes.
    by_serial: BTreeMap<u64, HashSet<u64>>,
    done: u64,
}

/// Pages named by work recorded since the last seal (not submitted yet), by shard.
static RECORDING: LazyLock<Vec<Mutex<HashSet<u64>>>> = LazyLock::new(|| (0..SHARDS).map(|_| Mutex::default()).collect());
static BATCHES: LazyLock<Mutex<Batches>> = LazyLock::new(Default::default);

fn shard() -> usize {
    thread_local! {
        static SHARD: usize = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            std::thread::current().id().hash(&mut h);
            (h.finish() as usize) % SHARDS
        };
    }
    SHARD.with(|s| *s)
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Recorded work reaches `[addr, addr + len)` (a title address).
pub fn note(addr: u64, len: u64) {
    if len == 0 {
        return;
    }
    let _t = crate::span!("inflight note (C0 in-flight tracking)");
    let mut s = lock(&RECORDING[shard()]);
    let mut p = addr / PAGE;
    let end = (addr + len).div_ceil(PAGE);
    while p < end {
        s.insert(p);
        p += 1;
    }
}

/// What was recorded so far goes with the batch signalling `serial` on the renderer's timeline.
pub fn seal(serial: u64) {
    let _t = crate::span!("inflight seal (C0 in-flight tracking)");
    let mut pages = HashSet::new();
    for sh in RECORDING.iter() {
        let mut s = lock(sh);
        if !s.is_empty() {
            pages.extend(s.drain());
        }
    }
    if pages.is_empty() {
        return;
    }
    let mut b = lock(&BATCHES);
    // (A batch whose serial the timeline already passed completed: kept, it read as submitted
    // until the timeline moved again. Conformance D14.)
    if serial > b.done {
        b.by_serial.entry(serial).or_default().extend(pages);
    }
}

/// The renderer's timeline reached `done`: those batches completed.
pub fn retire(done: u64) {
    let mut s = lock(&BATCHES);
    if done <= s.done {
        return;
    }
    s.done = done;
    let keep = s.by_serial.split_off(&(done + 1));
    s.by_serial = keep;
}

/// Where unfinished GPU work names `[addr, addr + len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Over {
    /// Recorded, not submitted yet.
    Recorded,
    /// Submitted in the batch signalling this serial, not completed.
    Submitted(u64),
}

/// The first unfinished GPU work that names a page of `[addr, addr + len)` (None: none).
pub fn over(addr: u64, len: u64) -> Option<Over> {
    if len == 0 {
        return None;
    }
    let (first, end) = (addr / PAGE, (addr + len).div_ceil(PAGE));
    let hits = |set: &HashSet<u64>| {
        if (end - first) as usize <= set.len() {
            (first..end).any(|p| set.contains(&p))
        } else {
            set.iter().any(|p| (first..end).contains(p))
        }
    };
    if RECORDING.iter().any(|sh| hits(&lock(sh))) {
        return Some(Over::Recorded);
    }
    lock(&BATCHES).by_serial.iter().find(|(_, set)| hits(set)).map(|(&serial, _)| Over::Submitted(serial))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Recorded, then submitted with a serial, then completed: `over` answers each state, and
    /// pages of other ranges are not hits. (One process-wide state: one test.)
    #[test]
    fn recorded_submitted_completed() {
        let a = 0x7f00_0000_0000u64;
        note(a + 10, 100);
        assert_eq!(over(a, PAGE), Some(Over::Recorded));
        assert_eq!(over(a + PAGE, PAGE), None);
        seal(41);
        assert_eq!(over(a, 1), Some(Over::Submitted(41)));
        retire(40);
        assert_eq!(over(a, 1), Some(Over::Submitted(41)));
        retire(41);
        assert_eq!(over(a, 1), None);
        // A note from another thread lands in its own shard and is sealed all the same.
        std::thread::spawn(move || note(a + 3 * PAGE, 1)).join().unwrap();
        seal(42);
        assert_eq!(over(a + 3 * PAGE, 1), Some(Over::Submitted(42)));
        retire(42);
    }
}
