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
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex};

const PAGE: u64 = 64 << 10;
/// Recording threads note concurrently (the tape's workers): one shard each, by thread.
const SHARDS: usize = 16;
/// A note without a position of the title's stream ([`note`]).
const NO_POSITION: u64 = u64::MAX;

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

/// Pages named by work recorded since the last seal (not submitted yet), each with the positions
/// of the title's stream at which the work that names it was sent: the first one noted, and the
/// other ones apart (a page is mostly named by the work of one Execute).
#[derive(Default)]
struct Recorded {
    pages: HashMap<u64, u64>,
    more: HashSet<(u64, u64)>,
}

impl Recorded {
    fn add(&mut self, page: u64, sent: u64) {
        let first = *self.pages.entry(page).or_insert(sent);
        if first != sent {
            self.more.insert((page, sent));
        }
    }
}

/// By shard.
static RECORDING: LazyLock<Vec<Mutex<Recorded>>> = LazyLock::new(|| (0..SHARDS).map(|_| Mutex::default()).collect());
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

/// Recorded work reaches `[addr, addr + len)` (a title address). No position: the pages are
/// tracked from here on, and not checked against what the title did before ([`note_at`]).
pub fn note(addr: u64, len: u64) {
    note_at(addr, len, NO_POSITION)
}

std::thread_local! {
    /// The position of the title's stream of the work this thread records ([`recording`]).
    static SENT: std::cell::Cell<u64> = const { std::cell::Cell::new(NO_POSITION) };
}

/// This thread records, from now on, work the title sent at event `sent` of its stream (the
/// Execute that handed it to its queue): [`note_here`] stamps its notes with it.
pub fn recording(sent: u64) {
    SENT.with(|s| s.set(sent));
}

/// [`note_at`] with the position of the work this thread records ([`recording`]).
pub fn note_here(addr: u64, len: u64) {
    note_at(addr, len, SENT.with(|s| s.get()))
}

/// Recorded work reaches `[addr, addr + len)` (a title address); the title sent that work at
/// event `sent` of its stream. The work may be recorded long after it was sent (the renderer
/// behind the title, a queue held behind a wait): at the seal, a page the title took away or
/// replaced between the two is a rule-32 error (the work reads other memory than the title
/// sent it for).
pub fn note_at(addr: u64, len: u64, sent: u64) {
    if len == 0 {
        return;
    }
    let _t = crate::span!("inflight note (C0 in-flight tracking)");
    let mut s = lock(&RECORDING[shard()]);
    let mut p = addr / PAGE;
    let end = (addr + len).div_ceil(PAGE);
    while p < end {
        s.add(p, sent);
        p += 1;
    }
}

/// Counters, since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Pages sealed into batches, and of those the pages checked against the title's changes.
    pub sealed: u64,
    pub checked: u64,
    /// Pages the title changed between sending the work and its recording (each batch's are one
    /// rule-32 error), and pages with more changes than the ledger's history keeps.
    pub changed: u64,
    pub unknown: u64,
}

static STATS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

pub fn stats() -> Stats {
    Stats { sealed: STATS[0].load(Relaxed), checked: STATS[1].load(Relaxed), changed: STATS[2].load(Relaxed), unknown: STATS[3].load(Relaxed) }
}

/// A page work names that the title changed after sending the work, before it was recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Late {
    pub addr: u64,
    /// The position of the stream the work was sent at, and what the ledger says happened since.
    pub sent: u64,
    pub change: crate::ledger::Change,
}

/// What was recorded so far goes with the batch signalling `serial` on the renderer's timeline.
/// The pages noted with a position are checked against the process's ledger first: those the
/// title changed since it sent the work are a rule-32 error (C0).
pub fn seal(serial: u64) {
    let _t = crate::span!("inflight seal (C0 in-flight tracking)");
    let pages = recorded();
    if pages.pages.is_empty() {
        return;
    }
    // (The ledger's lock for the check only, with none of this module's held.)
    let late = check(&pages, &crate::ledger::lock());
    file(serial, pages);
    if let Some(first) = late.first() {
        crate::loud::fail("C0: the title changed pages its sent GPU work names, before the work was recorded", || {
            format!("{} pages in the batch signalling {serial}; first {:#x}: work sent at event {}, {:?}", late.len(), first.addr, first.sent, first.change)
        });
    }
}

/// [`seal`] against `ledger`; the pages changed are returned instead of said aloud.
pub fn seal_on(serial: u64, ledger: &crate::ledger::Ledger) -> Vec<Late> {
    let pages = recorded();
    let late = check(&pages, ledger);
    file(serial, pages);
    late
}

/// The pages noted since the last seal, with the positions noted for each.
fn recorded() -> Recorded {
    let mut all = Recorded::default();
    for sh in RECORDING.iter() {
        let mut s = lock(sh);
        for (p, sent) in s.pages.drain() {
            all.add(p, sent);
        }
        for (p, sent) in s.more.drain() {
            all.add(p, sent);
        }
    }
    all
}

/// The pages of `pages` the title changed after the position they were noted with.
fn check(pages: &Recorded, ledger: &crate::ledger::Ledger) -> Vec<Late> {
    let mut late: Vec<Late> = Vec::new();
    let (mut checked, mut unknown) = (0, 0);
    for (p, sent) in pages.pages.iter().map(|(&p, &s)| (p, s)).chain(pages.more.iter().copied()).filter(|(_, sent)| *sent != NO_POSITION) {
        checked += 1;
        match ledger.changed_after(p * PAGE, sent) {
            None => {}
            Some(crate::ledger::Change::Unknown) => unknown += 1,
            Some(change) => late.push(Late { addr: p * PAGE, sent, change }),
        }
    }
    // Each page once, for the earliest work it was changed under.
    late.sort_unstable_by_key(|l| (l.addr, l.sent));
    late.dedup_by_key(|l| l.addr);
    for (i, n) in [pages.pages.len() as u64, checked, late.len() as u64, unknown].into_iter().enumerate() {
        STATS[i].fetch_add(n, Relaxed);
    }
    late
}

fn file(serial: u64, pages: Recorded) {
    let pages = pages.pages;
    if pages.is_empty() {
        return;
    }
    let mut b = lock(&BATCHES);
    // (A batch whose serial the timeline already passed completed: kept, it read as submitted
    // until the timeline moved again. Conformance D14.)
    if serial > b.done {
        b.by_serial.entry(serial).or_default().extend(pages.into_keys());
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
    let recording = |set: &Recorded| {
        if (end - first) as usize <= set.pages.len() {
            (first..end).any(|p| set.pages.contains_key(&p))
        } else {
            set.pages.keys().any(|p| (first..end).contains(p))
        }
    };
    if RECORDING.iter().any(|sh| recording(&lock(sh))) {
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
