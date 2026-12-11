//! The process's ledger and registry under their real threads (adversarial interleavings): two
//! title threads that map, alias, unmap and free their pages, a writer that reports writes, and
//! the renderer's thread that settles batches of copies, advances and unregisters, all at once
//! on the process's own ledger and registry (the locks and the order production takes them in).
//!
//! Checked: nobody waits for ever (lock order), nothing panics, both books keep their own
//! invariants throughout, and at the end, every change applied, a copy still valid shows at each
//! of its addresses the page it showed when it was registered.

use crate::ledger_tests::{stream_source, STREAM};
use crate::{seeds, Rng};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use umem::derived::{self, Cause, DerivedId, Kind};
use umem::ledger::{self, Backing, FRAMES, PAGE};

const BASE: u64 = 0x60_0000_0000;
const SPAN: u64 = 16;

fn title(seed: u64, region: u64, sent: Arc<AtomicU64>, stop: Arc<AtomicBool>, section: u64) {
    let mut r = Rng::new(seed);
    let base = BASE + region * SPAN * PAGE;
    let mut next = 0u64;
    let mut pages: Vec<(u64, u64)> = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        // The title's events sent so far, as its own thread stamps a change.
        STREAM.with(|s| s.set(sent.fetch_add(r.below(2), Ordering::SeqCst)));
        let mut l = ledger::lock();
        match r.below(6) {
            0 | 1 if pages.len() < 12 => {
                let first = l.allocate(2, |i| Backing::Section(section, next + i)).expect("fresh backings");
                pages.extend([(first, next), (first + FRAMES, next + 1)]);
                next += 2;
            }
            2 | 3 if !pages.is_empty() => {
                let (_, index) = pages[r.below(pages.len() as u64) as usize];
                l.map_backing(base + r.below(SPAN) * PAGE, Backing::Section(section, index)).expect("a page of this thread");
            }
            4 => {
                l.unmap(base + r.below(SPAN) * PAGE, (1 + r.below(2)) * PAGE).expect("title pages only");
            }
            _ if !pages.is_empty() => {
                let (n, _) = pages.swap_remove(r.below(pages.len() as u64) as usize);
                l.free(&[n]).expect("owned, named once");
            }
            _ => {}
        }
        if r.chance(1, 64) {
            l.check().expect("the ledger's invariants, between two calls of the title");
        }
        drop(l);
        // (A title maps a few thousand times a second, not as fast as a core can: the renderer
        // gets the locks between two calls.)
        std::thread::yield_now();
    }
}

fn writer(seed: u64, stop: Arc<AtomicBool>, sent: Arc<AtomicU64>) {
    let mut r = Rng::new(seed);
    while !stop.load(Ordering::Relaxed) {
        STREAM.with(|s| s.set(sent.load(Ordering::SeqCst)));
        derived::wrote(BASE + r.below(2 * SPAN) * PAGE + r.below(PAGE), 1 + r.below(2 * PAGE));
        std::thread::yield_now();
    }
}

static STEP: AtomicU64 = AtomicU64::new(0);

/// A copy settled: registration, range, the backings of its pages at its registration, valid.
type Copy = (DerivedId, (u64, u64), Vec<(u64, Option<Backing>)>, bool);

fn renderer(seed: u64, steps: u64, sent: Arc<AtomicU64>) -> (u64, u64, Vec<Copy>) {
    let mut r = Rng::new(seed);
    let mut batch: umem::regbatch::Batch<u64> = umem::regbatch::Batch::new();
    let mut copies: Vec<Copy> = Vec::new();
    let (mut position, mut next, mut mapping, mut content) = (0u64, 0u64, 0u64, 0u64);
    let mut take = |copies: &mut Vec<Copy>| {
        for i in derived::take_invalidated() {
            match i.cause {
                Cause::Mapping => {
                    mapping += 1;
                    if let Some(c) = copies.iter_mut().find(|c| c.0 == i.id) {
                        c.3 = false;
                    }
                }
                _ => content += 1,
            }
        }
    };
    for step in 0..steps {
        STEP.store(step, Ordering::Relaxed);
        match r.below(8) {
            0..=2 => {
                next += 1;
                batch.add(next, Kind::TextureCopy, (BASE + r.below(2 * SPAN) * PAGE + r.below(PAGE), 1 + r.below(2 * PAGE)), true, r.chance(1, 2));
            }
            3 => {
                // One Execute: the renderer's position moves, the batch is settled there. What
                // the addresses showed at the position does not change until the next advance.
                position = position.max(sent.load(Ordering::SeqCst).saturating_sub(r.below(4)));
                let mut arms = 0;
                let made = batch.settle(position, |_| arms += 1);
                assert!(arms <= 1, "one arm call per settle");
                take(&mut copies);
                for (_, range, id) in made {
                    let snap = derived::backings_at_position(&[range]);
                    copies.push((id, range, snap, true));
                }
            }
            4 if !copies.is_empty() => {
                let c = copies.swap_remove(r.below(copies.len() as u64) as usize);
                derived::unregister(c.0);
            }
            5 => {
                derived::advance(position);
                take(&mut copies);
            }
            6 => derived::check().expect("the registry's invariants, between two calls of the renderer"),
            _ => std::thread::yield_now(),
        }
    }
    (mapping, content, copies)
}

/// The title stopped and every change applied: a copy still valid shows at each of its
/// addresses the page it showed when it was registered. How many are.
fn settle_the_end(mut copies: Vec<Copy>) -> u64 {
    derived::advance(u64::MAX);
    for i in derived::take_invalidated() {
        if let (Cause::Mapping, Some(c)) = (i.cause, copies.iter_mut().find(|c| c.0 == i.id)) {
            c.3 = false;
        }
    }
    let mut valid = 0;
    for (id, range, snap, alive) in &copies {
        assert_eq!(derived::is_valid(*id), *alive, "{id:?} over {range:x?}: valid in the registry, or told invalid, not both");
        if *alive {
            valid += 1;
            let l = ledger::lock();
            for (addr, backing) in snap {
                assert_eq!(l.shown_at(*addr).map(|(_, p)| p.backing), *backing, "{id:?} over {range:x?} is valid, and {addr:#x} shows another page than at its registration");
            }
        }
    }
    for (id, ..) in copies {
        derived::unregister(id);
    }
    valid
}

#[test]
fn concurrent_title_writer_and_renderer_keep_the_books_coherent() {
    stream_source();
    for seed in seeds(&[0x1, 0xc0c0, 0x2026_1211]) {
        let (sent, stop) = (Arc::new(AtomicU64::new(1)), Arc::new(AtomicBool::new(false)));
        let (tx, rx) = std::sync::mpsc::channel();
        let section = 0x7e57_0000 + (seed & 0xffff) * 4;
        let mut threads = Vec::new();
        for region in 0..2u64 {
            let (sent, stop) = (sent.clone(), stop.clone());
            threads.push(std::thread::spawn(move || title(seed ^ (region + 1), region, sent, stop, section + region)));
        }
        {
            let (sent, stop) = (sent.clone(), stop.clone());
            threads.push(std::thread::spawn(move || writer(seed ^ 0x77, stop, sent)));
        }
        {
            let (sent, stop) = (sent.clone(), stop.clone());
            std::thread::spawn(move || {
                let out = std::panic::catch_unwind(|| renderer(seed ^ 0x99, crate::steps(20_000), sent));
                stop.store(true, Ordering::Relaxed);
                let _ = tx.send(out);
            });
        }
        let out = rx.recv_timeout(std::time::Duration::from_secs(120)).unwrap_or_else(|_| panic!("concurrency conformance: seed {seed:#x}: the renderer did not finish in 120 s: at step {} (a thread waits for ever, or is starved of the locks)", STEP.load(Ordering::Relaxed)));
        let (mapping, content, copies) = out.unwrap_or_else(|_| panic!("concurrency conformance: seed {seed:#x}: the renderer's checks failed (above)"));
        for t in threads {
            t.join().unwrap_or_else(|_| panic!("concurrency conformance: seed {seed:#x}: a title thread failed (above)"));
        }
        let valid = settle_the_end(copies);
        ledger::lock().check().expect("the ledger at the end");
        assert!(mapping > 50 && content > 50, "seed {seed:#x}: {mapping} identity changes, {content} content reports, {valid} copies valid at the end");
        // The title's pages of this seed leave the process's ledger (the next seed starts clean).
        let mut l = ledger::lock();
        l.unmap(BASE, 2 * SPAN * PAGE).expect("title pages");
        let numbers: Vec<u64> = (0..2).flat_map(|region| (0..200_000u64).map(move |i| Backing::Section(section + region, i))).filter_map(|b| l.number_of(b)).collect();
        let owned: Vec<u64> = numbers.into_iter().filter(|n| l.page(*n).is_some_and(|p| p.state == umem::ledger::State::Owned)).collect();
        l.free(&owned).expect("owned");
        drop(l);
        derived::advance(u64::MAX);
        derived::take_invalidated();
    }
}
