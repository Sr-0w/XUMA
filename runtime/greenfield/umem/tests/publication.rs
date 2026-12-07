//! The publication of title views (contract C0, docs/xuma/ledger-publication-audit.md; umem
//! `publish.rs`): umem's mapping book and the page ledger change in one critical section, so no
//! thread sees a title page in one and not in the other, and an owner that makes an object of the
//! pages asks one question that holds both (`Memory::in_place`).
//! Synthetic and title-independent, through umem's own entry points (the ones xmem calls). The
//! concurrency is observed at umem's publication step (`observe_publications`: the mapping thread,
//! right after the state lock is released), not by timing. They need the GPU: never run them while
//! a game run is in progress.
mod common;
use common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use umem::ledger::{self, Backing};
use umem::*;

const PG: u64 = 64 * KIB;
const BROKEN: &str = "C0: umem's book maps title memory whose pages the ledger does not show";

/// The title's event stream position for the ledger's transitions in this test binary.
static SENT: AtomicU64 = AtomicU64::new(0);
fn sent() -> u64 {
    SENT.load(Ordering::SeqCst)
}

/// A pool of `pages` title pages, named in the ledger by a section identity of its own (the
/// ledger is the process's): what `XMemAllocatePhysicalPages` and the page pool's creation do.
fn title_pool(h: &Harness, pages: u64, chunk: u64) -> (Pool, u64) {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let section = (u64::from(std::process::id()) << 32) | NEXT.fetch_add(1, Ordering::Relaxed);
    let pool = h.mem.create_pool(Kind::GttCached, (pages * PG).next_multiple_of(chunk), chunk).unwrap();
    ledger::lock().allocate(pages, |i| Backing::Section(section, i)).expect("the ledger takes the title's pages");
    h.mem.pool_title_pages(pool, Backing::Section(section, 0)).expect("declared before the first view");
    (pool, section)
}

fn shown(at: usize) -> Option<Backing> {
    ledger::lock().shown_at(at as u64).map(|(_, p)| p.backing)
}

fn generation(backing: Backing) -> Option<u32> {
    let l = ledger::lock();
    l.number_of(backing).and_then(|n| l.page(n)).map(|p| p.gen)
}

/// At every publication step over `[base, base + len)`: the pages where the lookup maps something
/// and the ledger shows nothing, or the reverse.
struct Steps(Arc<Mutex<(u64, Vec<String>)>>);

impl Steps {
    fn watch(mem: &Arc<Memory>, base: usize, len: u64) -> Steps {
        let seen = Arc::new(Mutex::new((0, Vec::new())));
        let (out, mem) = (seen.clone(), mem.clone());
        observe_publications(Some(Arc::new(move |start, n, was_shown| {
            let mut out = out.lock().unwrap();
            for at in (start..start + n as usize).step_by(PG as usize).filter(|a| *a >= base && *a < base + len as usize) {
                out.0 += 1;
                let (book, ledger) = (mem.backing_of(at).is_some(), shown(at));
                if book != ledger.is_some() {
                    out.1.push(format!("{at:#x} ({}): the book {} it, the ledger shows {ledger:?}", if was_shown { "shown" } else { "hidden" }, if book { "maps" } else { "does not map" }));
                }
            }
        })));
        Steps(seen)
    }

    /// (pages looked at, disagreements) since the last call.
    fn take(&self) -> (u64, Vec<String>) {
        std::mem::take(&mut self.0.lock().unwrap())
    }
}

impl Drop for Steps {
    fn drop(&mut self) {
        observe_publications(None);
    }
}

/// Views of a title pool at title addresses are in the ledger exactly while they are in the book:
/// single views (GPU-only and CPU, across a chunk boundary), batches, a view replaced in place, a
/// part of a view unviewed (the rest untouched: no transition), whole unviews. The caller's own
/// window over the pool is no title address and is not published.
#[test]
fn title_views_are_in_the_ledger_exactly_while_they_are_in_the_book() {
    let h = harness(small_cfg());
    let chunk = 4 * MIB;
    let (pool, section) = title_pool(&h, 2 * chunk / PG, chunk);
    let page = |i: u64| Backing::Section(section, i);
    let a = window_low(64 * MIB);
    let at = |i: u64| a + (i * PG) as usize;
    let steps = Steps::watch(&h.mem, a, 64 * MIB);
    let mut bad = Vec::new();
    let mut looked = 0;
    let mut check = |what: &str, bad: &mut Vec<String>| {
        let (n, b) = steps.take();
        looked += n;
        bad.extend(b.into_iter().map(|b| format!("{what}: {b}")));
    };

    // One GPU-only view across the chunk boundary (two mappings, three pages).
    let first = chunk / PG - 1;
    h.mem.pool_view_gpu_only(pool, first * PG, 3 * PG, at(0), None).unwrap();
    check("GPU-only view", &mut bad);
    assert_eq!([shown(at(0)), shown(at(1)), shown(at(2))], [Some(page(first)), Some(page(first + 1)), Some(page(first + 2))]);

    // A batch: two new views, one over a page shown already (replaced in place), one unview.
    let ops = [(0, 2 * PG, at(8), None), (5 * PG, PG, at(1), None), (u64::MAX, PG, at(2), None)];
    h.mem.pool_view_gpu_only_batch(pool, &ops).unwrap();
    check("GPU-only batch", &mut bad);
    assert_eq!([shown(at(8)), shown(at(9)), shown(at(1)), shown(at(2))], [Some(page(0)), Some(page(1)), Some(page(5)), None]);
    assert_eq!(shown(at(0)), Some(page(first)), "the page beside the replaced one is untouched");

    // A part of a view unviewed: the rest stays in the book and in the ledger, unchanged.
    h.mem.pool_view_gpu_only(pool, 16 * PG, 3 * PG, at(16), None).unwrap();
    let kept = (generation(page(16)), generation(page(18)));
    h.mem.unview(at(17), PG).unwrap();
    check("part of a view unviewed", &mut bad);
    assert_eq!([shown(at(16)), shown(at(17)), shown(at(18))], [Some(page(16)), None, Some(page(18))]);
    assert_eq!((generation(page(16)), generation(page(18))), kept, "the kept pages saw a transition");

    if h.mem.supports_host_alias() {
        // CPU views: single, then a batch with a replace and an unview.
        h.mem.pool_view(pool, 24 * PG, 2 * PG, at(24)).unwrap();
        check("CPU view", &mut bad);
        assert_eq!([shown(at(24)), shown(at(25))], [Some(page(24)), Some(page(25))]);
        let ops = [(26 * PG, PG, at(26), None), (27 * PG, PG, at(24), None), (u64::MAX, PG, at(25), None)];
        h.mem.pool_view_cpu_batch(pool, &ops, false).unwrap();
        check("CPU batch", &mut bad);
        assert_eq!([shown(at(24)), shown(at(25)), shown(at(26))], [Some(page(27)), None, Some(page(26))]);
        // The caller's own window over the pool (DirectStorage's way to the pages): not a title view.
        let own = window(4 * MIB);
        h.mem.pool_view_cpu_batch(pool, &[(24 * PG, 2 * PG, own, None)], true).unwrap();
        assert_eq!(shown(own), None, "the pool's window was published as a title view");
        assert!(h.mem.backing_of(own).is_some());
        h.mem.unview(own, 2 * PG).unwrap();
        assert_eq!(shown(at(24)), Some(page(27)), "unviewing the window took a title view out of the ledger");
    } else {
        println!("  CPU views skipped: the driver rejects host-pointer aliasing");
    }

    // The pool goes with its views: nothing of it stays in the ledger's views.
    h.mem.destroy_pool(pool).unwrap();
    let left: Vec<u64> = (0..64).filter(|&i| shown(at(i)).is_some()).collect();
    drop(steps);
    assert!(left.is_empty(), "pages {left:?} still shown after their pool went");
    assert!(looked >= 10, "the publication steps were not observed ({looked} pages)");
    assert!(bad.is_empty(), "the book and the ledger apart at a publication step:\n{}", bad.join("\n"));
}

/// A split view whose host view goes whole (`title_keeps`): the parts the title keeps stay in the
/// ledger through the unview, a page the title freed while it is still shown there included (it
/// would leave the ledger with its last view: audit step 5, D1), and are the same pages, without
/// a transition, once they are mapped again.
#[test]
fn the_parts_a_title_keeps_stay_in_the_ledger_while_their_view_is_made_again() {
    let h = harness(small_cfg());
    let (pool, section) = title_pool(&h, 16, 4 * MIB);
    let page = |i: u64| Backing::Section(section, i);
    let a = window_low(16 * MIB);
    let at = |i: u64| a + (i * PG) as usize;
    h.mem.pool_view_gpu_only(pool, 0, 3 * PG, at(0), None).unwrap();
    // The title frees the first page while this view still shows it.
    let number = ledger::lock().number_of(page(0)).unwrap();
    assert!(ledger::lock().free(&[number]).unwrap().is_empty());
    let kept = (generation(page(0)), generation(page(2)));
    // The middle page is cut out: the host takes the whole view away and maps the rest again.
    h.mem.title_keeps(at(0), PG);
    h.mem.title_keeps(at(2), PG);
    h.mem.unview(at(0), 3 * PG).unwrap();
    assert_eq!([shown(at(0)), shown(at(1)), shown(at(2))], [Some(page(0)), None, Some(page(2))], "between the unview and the views made again");
    assert!(h.mem.backing_of(at(0)).is_none(), "the book still maps a part in transit");
    assert!(ledger::lock().take_released().is_empty(), "the freed page left the ledger with the view in transit");
    h.mem.pool_view_gpu_only(pool, 0, PG, at(0), None).unwrap();
    h.mem.pool_view_gpu_only(pool, 2 * PG, PG, at(2), None).unwrap();
    assert_eq!([shown(at(0)), shown(at(2))], [Some(page(0)), Some(page(2))]);
    assert_eq!((generation(page(0)), generation(page(2))), kept, "the kept pages saw a transition");
    // Mapped again: an unview is an unview again, and the freed page goes with its last view.
    h.mem.unview(at(0), PG).unwrap();
    assert_eq!(shown(at(0)), None);
    assert_eq!(ledger::lock().take_released(), vec![page(0)]);
    h.mem.destroy_pool(pool).unwrap();
}

/// `Memory::in_place`: the device memory of the pages an address showed at the owner's position,
/// from the book and the ledger together. A hole or a range over two mappings is not in place; a
/// page the title maps after the owner's event is pending until the owner reaches it; a page of
/// the book the ledger does not show (the state the old publication order left for a moment:
/// vk233) is a broken invariant, said aloud, and nothing is made over it.
#[test]
fn in_place_answers_from_the_book_and_the_ledger_together() {
    let h = harness(small_cfg());
    ledger::set_stream_source(sent);
    let (pool, section) = title_pool(&h, 16, 4 * MIB);
    let a = window_low(16 * MIB);
    let at = |i: u64| a + (i * PG) as usize;
    let position = sent();
    umem::derived::advance(position);
    h.mem.pool_view_gpu_only(pool, 0, 2 * PG, at(0), None).unwrap();
    let Some((memory, offset, _, ty)) = h.mem.memory_of(at(0) + 0x100) else { panic!("the view is not in the lookup") };
    assert!(matches!(h.mem.in_place(at(0) + 0x100, PG), InPlace::Memory(m, o, _, t) if (m, o, t) == (memory, offset, ty)));
    assert_eq!(h.mem.in_place(at(1), 2 * PG), InPlace::No, "a range past its mapping");
    assert_eq!(h.mem.in_place(at(4), PG), InPlace::No, "a hole");
    // Committed memory is in the ledger as umem's own pages.
    h.mem.commit(Kind::GttCached, at(32), 4 * PG).unwrap();
    assert!(matches!(h.mem.in_place(at(33), PG), InPlace::Memory(..)));

    // Mapped by the title after the event the owner handles: pending, then in place.
    SENT.store(position + 10, Ordering::SeqCst);
    h.mem.pool_view_gpu_only(pool, 4 * PG, PG, at(4), None).unwrap();
    assert_eq!(h.mem.in_place(at(4), PG), InPlace::Pending);
    umem::derived::advance(position + 10);
    assert!(matches!(h.mem.in_place(at(4), PG), InPlace::Memory(..)));

    // The ledger without a page the book maps (what a publication in two steps showed between
    // them): refused, loudly.
    let loud = umem::loud::count(BROKEN);
    ledger::lock().hide_title(at(4) as u64, PG).unwrap();
    umem::derived::advance(position + 10);
    assert_eq!(h.mem.in_place(at(4), PG), InPlace::No);
    assert_eq!(umem::loud::count(BROKEN), loud + 1);
    // And the ledger naming another page than the book's.
    ledger::lock().show_title(at(4) as u64, Backing::Section(section, 9)).unwrap();
    umem::derived::advance(position + 10);
    assert_eq!(h.mem.in_place(at(4), PG), InPlace::No);
    assert_eq!(umem::loud::count(BROKEN), loud + 2);

    h.mem.destroy_pool(pool).unwrap();
}
