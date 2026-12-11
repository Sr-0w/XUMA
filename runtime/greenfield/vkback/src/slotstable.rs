//! Contract C9.4 for descriptor records the shaders read themselves (pass B, direct descriptors;
//! docs/xuma/pass-b.md "The stability check").
//!
//! On the console the GPU reads a heap slot's record when it executes the work. With direct
//! descriptors (`BOXON_DIRECT_DESC=1`) our GPU does the same, but later relative to the title's
//! CPU: a record the title rewrites after it recorded a call and before the submission that runs
//! the call has completed is read with its new words by work recorded with the old ones. Nothing
//! on the host stands in between (no slot write, no slot scope), so the guarantee is checked
//! here instead of assumed:
//!
//! * [`read`]: each slot a list call read through a table (boxon-gpu-vk `draw::State::bind`
//!   sends the words the title's memory held at the call), kept with the serial of the submission
//!   its op goes with at the latest;
//! * [`completed`]: when the timeline reaches that serial, **before** the completion is told to
//!   the title (the fences behind it move afterwards: vkback-bridge's watcher), the same slots are
//!   read again from title memory. A record that differs was rewritten while work that reads it
//!   was in flight: a rule-32 error in direct mode. In the slot path (direct mode off) the host
//!   shows the words of the call, so the same count is evidence only (`XUMA_C9_EVIDENCE=1`).
//!
//! Also said here, at the read: a call that reads a record naming a view-table entry at an older
//! generation. The slot path resolves it to nothing (null); a direct shader does not see
//! generations and shows whatever view the entry holds now.
//!
//! What it cannot see: slots a program picks by an index it computes (no call names them), and a
//! record changed and changed back inside the window. And, with direct descriptors and the skip
//! (`BOXON_DIRECT_SKIP=1`), the reads the PE side no longer sends: those of views the shaders
//! read from the record alone and at whose read the renderer does nothing (boxon-gpu-vk
//! `descriptor::read_is_sent`). Under `VKB_STRICT` and with `XUMA_C9_EVIDENCE=1` every read is
//! sent, so that the check covers every record a call reads: the validation runs' form.
//!
//! Threads: [`read`] on the renderer, [`completed`] on the thread that waits for the timeline
//! (the comparison never runs on the renderer). One mutex, taken once per list call's slots and
//! once per completed serial.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A page of slots is read at once (128 records).
const PAGE: u64 = 4096;
/// Reads kept at most (about ten seconds of play at 200,000 a frame): past it nothing completes
/// (no caller of [`completed`]) and the check says so instead of growing.
const MOST: usize = 32 << 20;

/// What the check is for in this process.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Off,
    /// The slot path shows the call's words: differences are counted (evidence).
    Evidence,
    /// Shaders read the records: a difference is a rule-32 error.
    Direct,
}

/// Direct mode: always (the contract's check). Else with `XUMA_C9_EVIDENCE=1`.
pub fn mode() -> Mode {
    static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        if crate::direct_desc() {
            Mode::Direct
        } else if crate::c9ev::on() {
            Mode::Evidence
        } else {
            Mode::Off
        }
    })
}

/// The rule-32 kinds of direct mode.
const STALE: &str = "C9.4 direct descriptors: a call reads a record naming a view-table entry at an older generation (the slot path shows nothing there; a direct shader shows the entry's current view)";
const REWRITTEN: &str = "C9.4 direct descriptors: a record the title rewrote before the submission that reads it completed (the GPU may have read the new words for work recorded with the old ones)";
const TWICE: &str = "C9.4 direct descriptors: one slot read with two records by calls of one submission (the GPU reads one of them for both)";

#[derive(Default)]
struct Pending {
    /// (serial the reads complete with, their slots), serials ascending.
    batches: VecDeque<(u64, Vec<(u64, [u32; 3])>)>,
    held: usize,
}

static PENDING: Mutex<Pending> = Mutex::new(Pending { batches: VecDeque::new(), held: 0 });

/// Since the start: reads kept, slots compared at a completion, records changed, slots whose page
/// could not be read, slots a batch read with two different records, stale entries read, ns spent
/// comparing, reads dropped for want of a completion.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Records changed since the call that held the Execute's words at completion (`Found::before_execute`).
static BEFORE_EXECUTE: AtomicU64 = AtomicU64::new(0);

/// The counters ([`COUNTS`]).
pub fn counts() -> [u64; 8] {
    std::array::from_fn(|i| COUNTS[i].load(Relaxed))
}

/// For the renderer's periodic lines; `None` when the check is off.
pub fn report() -> Option<String> {
    let mode = mode();
    if mode == Mode::Off {
        return None;
    }
    let c = counts();
    Some(format!(
        "  C9.4 records read by calls ({}): kept {}, compared at their submission's completion {}, changed since the call {} (filled before the Execute, read as the console reads them: {}), read with two records in one submission {}, page not readable {}, stale entries read {}, dropped {}; comparing {:.1} ms so far",
        if mode == Mode::Direct { "direct: a change after the Execute is a rule-32 error" } else { "slot path: evidence" },
        c[0], c[1], c[2], BEFORE_EXECUTE.load(Relaxed), c[4], c[3], c[5], c[7], c[6] as f64 / 1e6
    ))
}

/// The slots `slots` a list call read (view-heap slots only: `in_view_heap`), whose op is
/// submitted with `serial` at the latest. `generation_of`: the current generation of a view-table
/// entry, `None` past the table.
pub fn read(serial: u64, slots: &[frame::scan::SlotRead], in_view_heap: impl Fn(u64) -> bool, generation_of: impl Fn(u32) -> Option<u32>) {
    let mode = mode();
    if mode == Mode::Off || slots.is_empty() {
        return;
    }
    read_in(&PENDING, mode, serial, slots, in_view_heap, generation_of);
}

fn read_in(pending: &Mutex<Pending>, mode: Mode, serial: u64, slots: &[frame::scan::SlotRead], in_view_heap: impl Fn(u64) -> bool, generation_of: impl Fn(u32) -> Option<u32>) {
    let mut kept = Vec::with_capacity(slots.len());
    let mut stale = 0u64;
    for r in slots {
        let addr = r.addr & !crate::live::DEDUPED;
        if !in_view_heap(addr) {
            continue;
        }
        if let Some(e) = crate::direct_entry(r.words)
            && generation_of(e).is_some_and(|g| g != r.words[2])
        {
            stale += 1;
            if mode == Mode::Direct {
                let now = generation_of(e).unwrap_or(0);
                umem::loud::fail(STALE, || {
                    format!("slot {addr:#x} record {:x?}, entry {e} is at generation {now}", r.words)
                });
            }
        }
        kept.push((addr, r.words));
    }
    COUNTS[5].fetch_add(stale, Relaxed);
    if kept.is_empty() {
        return;
    }
    COUNTS[0].fetch_add(kept.len() as u64, Relaxed);
    let mut p = pending.lock().unwrap_or_else(|e| e.into_inner());
    if p.held + kept.len() > MOST {
        // Nothing completes: no thread calls `completed` (a tool without the timeline's watcher).
        let dropped = p.held as u64;
        p.batches.clear();
        p.held = 0;
        COUNTS[7].fetch_add(dropped, Relaxed);
        umem::loud::invariant("C9.4 record check: reads kept past the limit with no submission reported complete (dropped unchecked)", || format!("{dropped} reads"));
    }
    p.held += kept.len();
    match p.batches.back_mut() {
        Some((s, v)) if *s == serial => v.extend(kept),
        // (Serials only grow on the renderer; an older one would complete with the newer anyway.)
        Some((s, v)) if *s > serial => v.extend(kept),
        _ => p.batches.push_back((serial, kept)),
    }
}

/// The timeline reached `serial`: the records of every submission up to it are compared with
/// title memory now. Called before the completion is published to the title.
pub fn completed(serial: u64) {
    if mode() == Mode::Off {
        return;
    }
    completed_in(&PENDING, mode(), serial, &|addr, out| crate::live::read_self(addr, out));
}

fn completed_in(pending: &Mutex<Pending>, mode: Mode, serial: u64, read_page: &dyn Fn(u64, &mut [u8]) -> bool) {
    let mut due = Vec::new();
    {
        let mut p = pending.lock().unwrap_or_else(|e| e.into_inner());
        while p.batches.front().is_some_and(|b| b.0 <= serial) {
            let (s, v) = p.batches.pop_front().unwrap();
            p.held -= v.len();
            due.push((s, v));
        }
    }
    if due.is_empty() {
        return;
    }
    let t0 = std::time::Instant::now();
    for (s, mut reads) in due {
        let found = compare(&mut reads, read_page);
        COUNTS[1].fetch_add(found.compared, Relaxed);
        COUNTS[2].fetch_add(found.changed.0, Relaxed);
        COUNTS[3].fetch_add(found.unreadable, Relaxed);
        COUNTS[4].fetch_add(found.twice.0, Relaxed);
        BEFORE_EXECUTE.fetch_add(found.before_execute, Relaxed);
        if mode != Mode::Direct {
            continue;
        }
        if found.changed.0 > 0 {
            let (n, (addr, was, now)) = found.changed;
            umem::loud::fail(REWRITTEN, || {
                format!("submission {s}: {n} of {} records; first slot {addr:#x} at the call {was:x?}, at the completion {now:x?}", found.compared)
            });
        }
        if found.twice.0 > 0 {
            let (n, (addr, a, b)) = found.twice;
            umem::loud::fail(TWICE, || {
                format!("submission {s}: {n} slots; first slot {addr:#x} records {a:x?} then {b:x?}")
            });
        }
    }
    COUNTS[6].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Found {
    compared: u64,
    /// How many, and the first: (slot, words at the call, words now).
    changed: (u64, (u64, [u32; 3], [u32; 3])),
    unreadable: u64,
    /// Records the title filled after the call and before its Execute (not errors).
    before_execute: u64,
    /// Slots the batch read with two different records, and the first: (slot, first, second).
    twice: (u64, (u64, [u32; 3], [u32; 3])),
}

/// One submission's reads against memory now. A slot read several times with one record counts
/// once; with two records it is `twice` (the title rewrote it between two calls of the
/// submission) and its last record is the one compared.
fn compare(reads: &mut Vec<(u64, [u32; 3])>, read_page: &dyn Fn(u64, &mut [u8]) -> bool) -> Found {
    let mut f = Found::default();
    // Stable: for one slot the records stay in call order.
    reads.sort_by_key(|r| r.0);
    let mut page = [0u8; PAGE as usize];
    let mut have: Option<(u64, bool)> = None;
    let mut i = 0;
    while i < reads.len() {
        let addr = reads[i].0;
        let first = reads[i].1;
        let mut last = first;
        let mut differs = None;
        while i < reads.len() && reads[i].0 == addr {
            if reads[i].1 != last {
                differs.get_or_insert((last, reads[i].1));
                last = reads[i].1;
            }
            i += 1;
        }
        if let Some((a, b)) = differs {
            if f.twice.0 == 0 {
                f.twice.1 = (addr, a, b);
            }
            f.twice.0 += 1;
        }
        let base = addr & !(PAGE - 1);
        let off = (addr - base) as usize;
        let mut now = [0u8; 12];
        let ok = if off + 12 <= PAGE as usize {
            if have.is_none_or(|h| h.0 != base) {
                have = Some((base, read_page(base, &mut page)));
            }
            now.copy_from_slice(&page[off..off + 12]);
            have.is_some_and(|h| h.1)
        } else {
            // (A record across two pages: slots are 32 bytes on 32, so not a heap slot's; read alone.)
            read_page(addr, &mut now)
        };
        if !ok {
            f.unreadable += 1;
            continue;
        }
        f.compared += 1;
        let now: [u32; 3] = std::array::from_fn(|k| u32::from_le_bytes(now[4 * k..4 * k + 4].try_into().unwrap()));
        if now != last {
            // Filled after the call and before the title's Execute (umem c9exec): the work read
            // these words, as the console's GPU does.
            if umem::c9exec::at_execute(addr) == Some(now) {
                f.before_execute += 1;
                continue;
            }
            if f.changed.0 == 0 {
                f.changed.1 = (addr, last, now);
            }
            f.changed.0 += 1;
        }
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::scan::SlotRead;

    const TAG: u32 = frame::views::VIEW_TAG;

    /// A heap of `n` slots in this process's memory, and its page reader (a plain copy).
    struct Heap(Vec<u8>);

    impl Heap {
        fn new(n: usize) -> Heap {
            // (Two pages more: the slots start on a page boundary inside the allocation.)
            Heap(vec![0u8; n * 32 + 2 * PAGE as usize])
        }
        fn start(&self) -> u64 {
            (self.0.as_ptr() as u64).next_multiple_of(PAGE)
        }
        fn slot(&self, i: usize) -> u64 {
            self.start() + i as u64 * 32
        }
        fn write(&mut self, i: usize, words: [u32; 3]) {
            let at = (self.slot(i) - self.0.as_ptr() as u64) as usize;
            for (k, w) in words.iter().enumerate() {
                self.0[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        fn reader(&self) -> impl Fn(u64, &mut [u8]) -> bool + '_ {
            let (lo, hi) = (self.0.as_ptr() as u64, self.0.as_ptr() as u64 + self.0.len() as u64);
            move |addr, out| {
                if addr < lo || addr + out.len() as u64 > hi {
                    return false;
                }
                let at = (addr - lo) as usize;
                out.copy_from_slice(&self.0[at..at + out.len()]);
                true
            }
        }
    }

    fn rd(h: &Heap, i: usize, words: [u32; 3]) -> SlotRead {
        SlotRead { addr: h.slot(i), words }
    }

    #[test]
    fn an_unchanged_record_passes_and_a_rewritten_one_is_found() {
        let mut h = Heap::new(400);
        let (a, b) = ([TAG, 7, 3], [TAG, 9, 3]);
        h.write(5, a);
        h.write(300, b);
        let mut reads = vec![(h.slot(5), a), (h.slot(300), b), (h.slot(5), a)];
        let f = compare(&mut reads, &h.reader());
        assert_eq!((f.compared, f.changed.0, f.unreadable, f.twice.0), (2, 0, 0, 0));
        // The title rewrites slot 300 while the submission is in flight.
        h.write(300, [TAG, 11, 3]);
        let mut reads = vec![(h.slot(5), a), (h.slot(300), b)];
        let f = compare(&mut reads, &h.reader());
        assert_eq!((f.compared, f.changed.0), (2, 1));
        assert_eq!(f.changed.1, (h.slot(300), b, [TAG, 11, 3]));
    }

    #[test]
    fn a_slot_read_with_two_records_in_one_submission_is_said() {
        let mut h = Heap::new(8);
        h.write(2, [TAG, 2, 1]);
        // Call order: the first call read entry 1, the title rewrote the slot, the second read entry 2.
        let mut reads = vec![(h.slot(2), [TAG, 1, 1]), (h.slot(2), [TAG, 2, 1])];
        let f = compare(&mut reads, &h.reader());
        assert_eq!(f.twice, (1, (h.slot(2), [TAG, 1, 1], [TAG, 2, 1])));
        // The last record is what memory holds: not counted a second time as changed.
        assert_eq!((f.compared, f.changed.0), (1, 0));
    }

    #[test]
    fn a_page_that_cannot_be_read_is_counted_not_compared() {
        let h = Heap::new(8);
        let gone = h.start() + (64 << 20);
        let mut reads = vec![(gone, [TAG, 1, 1]), (gone + 32, [TAG, 2, 1])];
        let f = compare(&mut reads, &h.reader());
        assert_eq!((f.compared, f.unreadable, f.changed.0), (0, 2, 0));
    }

    #[test]
    fn reads_wait_for_their_serial_and_are_compared_once() {
        let mut h = Heap::new(8);
        h.write(1, [TAG, 1, 1]);
        h.write(2, [TAG, 2, 1]);
        let p = Mutex::new(Pending::default());
        let all = |_: u64| true;
        let generation = |_: u32| Some(1);
        read_in(&p, Mode::Evidence, 5, &[rd(&h, 1, [TAG, 1, 1])], all, generation);
        read_in(&p, Mode::Evidence, 5, &[rd(&h, 2, [TAG, 2, 1])], all, generation);
        read_in(&p, Mode::Evidence, 6, &[rd(&h, 2, [TAG, 2, 1])], all, generation);
        assert_eq!(p.lock().unwrap().held, 3);
        let before = counts();
        completed_in(&p, Mode::Evidence, 4, &h.reader());
        assert_eq!(p.lock().unwrap().held, 3, "serial 4 completes nothing recorded for 5");
        h.write(2, [TAG, 3, 1]);
        completed_in(&p, Mode::Evidence, 5, &h.reader());
        assert_eq!(p.lock().unwrap().held, 1);
        completed_in(&p, Mode::Evidence, 9, &h.reader());
        assert_eq!(p.lock().unwrap().held, 0);
        let after = counts();
        // (The counters are the process's: other tests of this module add to them too, so `>=`.)
        assert!(after[1] - before[1] >= 3 && after[2] - before[2] >= 2);
    }

    #[test]
    fn slots_outside_the_view_heaps_are_not_kept() {
        let h = Heap::new(4);
        let p = Mutex::new(Pending::default());
        read_in(&p, Mode::Evidence, 1, &[rd(&h, 1, [TAG, 1, 1])], |_| false, |_| None);
        assert_eq!(p.lock().unwrap().held, 0);
    }

    fn hook(text: &str) {
        HITS.with(|h| h.borrow_mut().push(text.to_owned()));
    }
    std::thread_local! {
        static HITS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Direct mode: the three errors are rule-32 errors (`umem::loud::fail`: counted, and an abort
    /// under `VKB_STRICT=1`).
    #[test]
    fn direct_mode_reports_rule_32() {
        let count = |kind: &str| umem::loud::count(kind);
        let mut h = Heap::new(8);
        h.write(1, [TAG, 1, 4]);
        let p = Mutex::new(Pending::default());
        let kinds = || (count(STALE), count(REWRITTEN), count(TWICE));
        let before = kinds();
        umem::loud::with_strict_hook(hook, || {
            // Entry 1 is at generation 5: the record's generation 4 is stale.
            read_in(&p, Mode::Direct, 2, &[rd(&h, 1, [TAG, 1, 4])], |_| true, |_| Some(5));
            read_in(&p, Mode::Direct, 2, &[rd(&h, 1, [TAG, 6, 4])], |_| true, |_| Some(4));
            h.write(1, [TAG, 8, 4]);
            completed_in(&p, Mode::Direct, 2, &h.reader());
        });
        let after = kinds();
        assert_eq!((after.0 - before.0, after.1 - before.1, after.2 - before.2), (1, 1, 1));
    }
}
