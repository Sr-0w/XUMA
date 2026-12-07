//! The publication of a title mapping (contract C0, docs/xuma/ledger-publication-audit.md): at the
//! first instant another thread can see a change of the title's physical-page mappings in umem's
//! mapping book, the page ledger shows the same pages at the same addresses. The title's calls go
//! through boxon-hle's own entry points on the game's path (tests/common); the observation is made
//! at umem's publication step (`umem::observe_publications`: on the mapping thread, the state lock
//! just released), where a renderer thread could run: a deterministic step, no timing.
//!
//! vk233 (STRICT abort): the renderer made an image in place over a page umem's book held and the
//! ledger did not show yet (`derived: an object registered over title pages nobody knows`).
//! Needs the GPU; never during a game run.
#![cfg(windows)]

mod common;

use boxon_hle::modules::vk_hle::xmem::{XMemMapPhysicalPages, XMemMapPhysicalPagesScatter, map_alias, map_aliases};
use common::*;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

const UNKNOWN_PAGES: &str = "derived: an object registered over title pages nobody knows";

/// What a consumer saw at one publication step, for one 64 KiB page.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Step {
    at: usize,
    shown: bool,
    /// umem's lookup maps the page.
    book: bool,
    /// The ledger's page number there.
    ledger: Option<u64>,
    /// The stamp the CPU reads there (a CPU view the OS shows): the page the book and the OS map.
    cpu: Option<u64>,
    /// Rule-32 errors raised by an in-place registration over the page made at this step.
    unknown: u64,
    /// The owner's question (`Memory::in_place`) about a page the book maps: its answer, and the
    /// rule-32 errors it raised.
    in_place: Option<(umem::InPlace, u64)>,
}

/// Records, at every publication step over `spaces`, what a consumer on another thread could see.
struct Watch(Arc<Mutex<Vec<Step>>>);

impl Watch {
    fn new(spaces: &[Space]) -> Watch {
        let steps = Arc::new(Mutex::new(Vec::new()));
        let (seen, spaces) = (steps.clone(), spaces.to_vec());
        umem::observe_publications(Some(Arc::new(move |start, len, shown| {
            for at in (start..start + len as usize).step_by(PAGE) {
                let Some(space) = spaces.iter().find(|s| at >= s.base && at < s.base + s.pages * PAGE) else { continue };
                let book = memory().backing_of(at).is_some();
                let ledger = umem::ledger::lock().shown_at(at as u64).map(|(n, _)| n);
                // SAFETY: the OS shows committed memory there.
                let cpu = (!space.gpu_only && os_state(at).0).then(|| unsafe { std::ptr::read_volatile(at as *const u64) });
                // The renderer's registration of an image in place over a page the book maps (vk233).
                let (mut unknown, mut in_place) = (0, None);
                if book {
                    let before = umem::loud::total();
                    let answer = memory().in_place(at, PAGE as u64);
                    in_place = Some((answer, umem::loud::total() - before));
                    let before = umem::loud::count(UNKNOWN_PAGES);
                    let id = umem::derived::register(umem::derived::Kind::InPlaceImage, &[(at as u64, PAGE as u64)]);
                    umem::derived::unregister(id);
                    unknown = umem::loud::count(UNKNOWN_PAGES) - before;
                }
                seen.lock().unwrap().push(Step { at, shown, book, ledger, cpu, unknown, in_place });
            }
        })));
        Watch(steps)
    }

    fn take(&self) -> Vec<Step> {
        std::mem::take(&mut self.0.lock().unwrap())
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        umem::observe_publications(None);
    }
}

/// Every step: the book maps a page exactly where the ledger shows one, the page the CPU reads is
/// the one the ledger names, the owner's question about a page of the book is answered with its
/// memory, and a registration over it knows the page.
fn agree(what: &str, steps: &[Step]) -> Vec<String> {
    let mut bad = Vec::new();
    for s in steps {
        if s.book != s.ledger.is_some() {
            bad.push(format!("{what}: at {:#x} ({}) umem's book {} a page, the ledger shows {:?}", s.at, if s.shown { "shown" } else { "hidden" }, if s.book { "maps" } else { "does not map" }, s.ledger));
        }
        if let (Some(n), Some(c)) = (s.ledger, s.cpu)
            && c != stamp(n)
        {
            bad.push(format!("{what}: at {:#x} the ledger shows page {n:#x}, the book and the OS map the page stamped {c:#x}", s.at));
        }
        if let Some((answer, loud)) = s.in_place
            && (!matches!(answer, umem::InPlace::Memory(..)) || loud != 0)
        {
            bad.push(format!("{what}: at {:#x} the owner's question about a page of umem's book was answered {answer:?} with {loud} rule-32 error(s)", s.at));
        }
        if s.unknown != 0 {
            bad.push(format!("{what}: at {:#x} an in-place registration over a page of umem's book met a page nobody knows ({} rule-32)", s.at, s.unknown));
        }
    }
    bad
}

fn scatter(wanted: &[(usize, u64)]) -> bool {
    let at: Vec<*mut c_void> = wanted.iter().map(|w| w.0 as *mut c_void).collect();
    let pages: Vec<usize> = wanted.iter().map(|w| w.1 as usize).collect();
    XMemMapPhysicalPagesScatter(at.as_ptr(), at.len(), pages.as_ptr()) == 1
}

fn map(at: usize, pages: &[u64]) -> bool {
    let v: Vec<usize> = pages.iter().map(|&p| p as usize).collect();
    XMemMapPhysicalPages(at as *mut c_void, v.len(), v.as_ptr()) as usize == at
}

fn unmap(at: usize, n: usize) -> bool {
    XMemMapPhysicalPages(at as *mut c_void, n, std::ptr::null()) as usize == at
}

/// Map, remap in place, page-mapping copy and unmap, in a CPU space and a GPU-only space: at each
/// of umem's publication steps the ledger and the book agree (the map window of vk233, the
/// replace window where the ledger still named the old page, and the unmap window where the
/// ledger still showed a page the book no longer had).
#[test]
fn a_consumer_never_sees_umems_book_apart_from_the_ledger() {
    let _serial = serial();
    let h = Harness::new(1);
    let pages = h.new_pages(8);
    let (cpu, gpu) = (Space::new(8, false), Space::new(8, true));
    let watch = Watch::new(&[cpu, gpu]);
    let mut bad = Vec::new();
    for s in [cpu, gpu] {
        let space = if s.gpu_only { "GPU-only space" } else { "CPU space" };
        // One view of a run of pages (`map_with`), then one view per run (`map_runs`).
        assert!(map(s.slot(0), &pages[0..2]));
        bad.extend(agree(&format!("{space}: map of one run"), &watch.take()));
        assert!(map(s.slot(2), &[pages[3], pages[2], pages[5]]));
        bad.extend(agree(&format!("{space}: map of several runs"), &watch.take()));
        // The scatter form: new pages, then other pages in place of them (`change`: a view replaced).
        assert!(scatter(&[(s.slot(5), pages[6]), (s.slot(6), pages[7])]));
        bad.extend(agree(&format!("{space}: scatter"), &watch.take()));
        assert!(scatter(&[(s.slot(5), pages[7]), (s.slot(6), pages[6])]));
        bad.extend(agree(&format!("{space}: scatter over mapped pages"), &watch.take()));
        // Page-mapping copies (the GPU's `CopyPageMappings`): one range, then the batched form.
        assert!(map_alias(s.slot(7) as u64, s.slot(0) as u64, PAGE as u64));
        bad.extend(agree(&format!("{space}: page-mapping copy"), &watch.take()));
        assert!(map_aliases(&[(s.slot(7) as u64, s.slot(1) as u64, PAGE as u64), (s.slot(5) as u64, s.slot(2) as u64, 2 * PAGE as u64)]));
        bad.extend(agree(&format!("{space}: page-mapping copies, batched"), &watch.take()));
        // Unmaps: whole views, one call over several views, the scatter form.
        assert!(unmap(s.slot(0), 2));
        bad.extend(agree(&format!("{space}: unmap of one view"), &watch.take()));
        assert!(unmap(s.slot(2), 5));
        bad.extend(agree(&format!("{space}: unmap of several views"), &watch.take()));
        assert!(scatter(&[(s.slot(7), 0)]));
        bad.extend(agree(&format!("{space}: scatter unmap"), &watch.take()));
    }
    drop(watch);
    let (_, views) = four_views(&h, &[cpu, gpu], None);
    free(&pages);
    assert!(bad.is_empty(), "{} steps where a consumer saw the book apart from the ledger:\n{}", bad.len(), bad.join("\n"));
    assert!(views.is_empty(), "after the calls: {views:?}");
}

/// A view cut in two by an unmap of its middle (in process: umem unviews the cut alone): at every
/// publication step of the call the parts the title keeps are in umem's book and in the ledger,
/// the same pages without a transition (before: the whole view left the book and the kept parts
/// were mapped again, a moment in which the ledger showed pages the book did not map).
#[test]
fn the_kept_parts_of_a_split_view_never_leave_the_books() {
    let _serial = serial();
    let h = Harness::new(1);
    let pages = h.new_pages(4);
    let mut bad = Vec::new();
    for s in [Space::new(4, false), Space::new(4, true)] {
        let space = if s.gpu_only { "GPU-only space" } else { "CPU space" };
        assert!(map(s.slot(0), &pages));
        let kept = [(s.slot(0), pages[0]), (s.slot(3), pages[3])];
        let generations = |kept: &[(usize, u64)]| -> Vec<Option<u32>> {
            let l = umem::ledger::lock();
            kept.iter().map(|&(_, n)| l.page(n).map(|p| p.r#gen)).collect()
        };
        let before = generations(&kept);
        let seen = Arc::new(Mutex::new((0u32, Vec::new())));
        let out = seen.clone();
        umem::observe_publications(Some(Arc::new(move |start, len, shown| {
            let mut out = out.lock().unwrap();
            out.0 += 1;
            for (at, number) in kept {
                let book = memory().backing_of(at).is_some();
                let ledger = umem::ledger::lock().shown_at(at as u64).map(|(n, _)| n);
                if !book || ledger != Some(number) {
                    out.1.push(format!("at the step {start:#x}+{len:#x} ({}), kept page {at:#x}: umem's book {} it, the ledger shows {ledger:?}", if shown { "shown" } else { "hidden" }, if book { "maps" } else { "does not map" }));
                }
            }
        })));
        assert!(unmap(s.slot(1), 2));
        umem::observe_publications(None);
        let (steps, apart) = std::mem::take(&mut *seen.lock().unwrap());
        if steps == 0 {
            bad.push(format!("{space}: the unmap had no publication step"));
        }
        bad.extend(apart.into_iter().map(|a| format!("{space}: {a}")));
        if generations(&kept) != before {
            bad.push(format!("{space}: the kept pages saw a transition ({before:?} -> {:?})", generations(&kept)));
        }
        let (_, views) = four_views(&h, &[s], None);
        bad.extend(views.into_iter().map(|v| format!("{space}: after the unmap: {v}")));
        assert!(unmap(s.slot(0), 4));
    }
    free(&pages);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
