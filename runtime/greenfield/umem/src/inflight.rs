//! M0 instrument E4 (docs/xuma/memory-architecture-study.md 3.5): which title pages GPU work that
//! is recorded, or submitted and not completed, names. The renderer notes the pages each access it
//! sets up reaches (`note`), seals what it recorded into the batch about to be submitted (`seal`),
//! and drops completed batches (`retire`); the title's unmap, remap and free paths ask `over`: a
//! hit means the title changes pages its own unfinished GPU work still uses (families F1/F2).
//!
//! A lower bound: addresses a shader computes from data (by-address reads off the memory base) are
//! not set up by the renderer and are not seen. Off unless `XUMA_E4=1`; this is the seed of the
//! ledger's recorded / submitted / completed tracking (CONTRACTS.md C0, stage M2).
use std::collections::{BTreeMap, HashSet};
use std::sync::{LazyLock, Mutex};

const PAGE: u64 = 64 << 10;

pub fn on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("XUMA_E4").is_ok_and(|v| v == "1"));
    *ON
}

#[derive(Default)]
struct State {
    /// Pages named by work recorded since the last seal (not submitted yet).
    recording: HashSet<u64>,
    /// Pages named by each sealed batch (timeline serial), until it completes.
    batches: BTreeMap<u64, HashSet<u64>>,
    done: u64,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(Default::default);

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|p| p.into_inner())
}

/// Recorded work reaches `[addr, addr + len)` (a title address).
pub fn note(addr: u64, len: u64) {
    if !on() || len == 0 {
        return;
    }
    let mut s = state();
    let mut p = addr / PAGE;
    let end = (addr + len).div_ceil(PAGE);
    while p < end {
        s.recording.insert(p);
        p += 1;
    }
}

/// What was recorded so far goes with the batch signalling `serial` on the renderer's timeline.
pub fn seal(serial: u64) {
    if !on() {
        return;
    }
    let mut s = state();
    if s.recording.is_empty() {
        return;
    }
    let pages = std::mem::take(&mut s.recording);
    s.batches.entry(serial).or_default().extend(pages);
}

/// The renderer's timeline reached `done`: those batches completed.
pub fn retire(done: u64) {
    if !on() {
        return;
    }
    let mut s = state();
    if done <= s.done {
        return;
    }
    s.done = done;
    let keep = s.batches.split_off(&(done + 1));
    s.batches = keep;
}

/// Where unfinished GPU work names `[addr, addr + len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Over {
    /// Recorded, not submitted yet.
    Recorded,
    /// Submitted in the batch signalling this serial, not completed.
    Submitted(u64),
}

/// The first unfinished GPU work that names a page of `[addr, addr + len)` (None: none, or E4 off).
pub fn over(addr: u64, len: u64) -> Option<Over> {
    if !on() || len == 0 {
        return None;
    }
    let s = state();
    let (first, end) = (addr / PAGE, (addr + len).div_ceil(PAGE));
    let hits = |set: &HashSet<u64>| {
        if (end - first) as usize <= set.len() {
            (first..end).any(|p| set.contains(&p))
        } else {
            set.iter().any(|p| (first..end).contains(p))
        }
    };
    if hits(&s.recording) {
        return Some(Over::Recorded);
    }
    s.batches.iter().find(|(_, set)| hits(set)).map(|(&serial, _)| Over::Submitted(serial))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorded_submitted_completed() {
        // Unit test of the bookkeeping alone (the switch is read once: drive the state directly).
        let mut s = State::default();
        s.recording.insert(3);
        let pages = std::mem::take(&mut s.recording);
        s.batches.entry(7).or_default().extend(pages);
        assert!(s.batches[&7].contains(&3));
        let keep = s.batches.split_off(&8);
        assert!(keep.is_empty());
    }
}
