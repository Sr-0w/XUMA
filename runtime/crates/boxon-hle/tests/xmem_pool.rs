//! The title's memory calls through boxon-hle's entry points on the game's path (umem's pool on a real
//! device), against the four views of the state: the page ledger, Windows, umem's lookup and the GPU
//! (remediation step 5; audit P0-1, P1-13, P1-15; docs/xuma/step5-tests.md). Needs the GPU; never run
//! during a game run. One test at a time (`serial`): fault injection and the in-flight tracking are
//! process-wide.
#![cfg(windows)]

mod common;

use boxon_hle::modules::vk_hle::xmem::{
    XMemMapPhysicalPages, XMemMapPhysicalPagesScatter, map_alias, map_aliases, refused_counts,
};
use common::*;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;

/// A small deterministic generator (xorshift64*).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// A page number the ledger never gives (below its first number): "not the title's".
const UNKNOWN_PAGE: u64 = 0x10;

fn map(at: usize, pages: &[u64]) -> bool {
    let v: Vec<usize> = pages.iter().map(|&p| p as usize).collect();
    XMemMapPhysicalPages(at as *mut c_void, v.len(), v.as_ptr()) as usize == at
}

fn unmap(at: usize, n: usize) -> bool {
    XMemMapPhysicalPages(at as *mut c_void, n, std::ptr::null()) as usize == at
}

fn scatter(wanted: &[(usize, u64)]) -> bool {
    let at: Vec<*mut c_void> = wanted.iter().map(|w| w.0 as *mut c_void).collect();
    let pages: Vec<usize> = wanted.iter().map(|w| w.1 as usize).collect();
    XMemMapPhysicalPagesScatter(at.as_ptr(), at.len(), pages.as_ptr()) == 1
}

/// The model: what each title address shows (page number), the pages the title owns.
#[derive(Default, Clone)]
struct Model {
    shows: HashMap<usize, u64>,
    owned: Vec<u64>,
}

impl Model {
    fn owned_and_shown(&self, at: usize) -> Option<u64> {
        self.shows.get(&at).copied().filter(|p| self.owned.contains(p))
    }
}

/// P0-1 (audit): random sequences of map, unmap, scatter, page-mapping copies (single and batched),
/// free and allocate through the real entry points, over a CPU space and a GPU-only space; after
/// every call the ledger (index and extents, `Ledger::check`), Windows, umem's lookup and the GPU's
/// read through the title window agree with each other and with the model, and no rule-32 error was
/// raised (every call here is legal).
#[test]
fn p0_1_random_mapping_calls_keep_the_four_views_equal() {
    let _serial = serial();
    let h = Harness::new(1);
    for seed in [0x5eed_0001u64, 0x5eed_0002, 0x5eed_0003] {
        random_run(&h, seed, 250);
    }
}

fn random_run(h: &Harness, seed: u64, steps: usize) {
    let mut rng = Rng(seed);
    let spaces = [Space::new(12, false), Space::new(12, true)];
    let slots: Vec<usize> = spaces.iter().flat_map(|s| (0..s.pages).map(move |i| s.slot(i))).collect();
    let mut m = Model { owned: h.new_pages(10), ..Default::default() };
    let loud_before = loud_total();
    let check = |m: &Model, step: usize, what: &str| {
        let (_, bad) = four_views(h, &spaces, Some(&|at| m.shows.get(&at).copied()));
        let loud = loud_total() - loud_before;
        assert!(
            bad.is_empty() && loud == 0,
            "seed {seed:#x} step {step} ({what}): {} disagreement(s), {loud} rule-32 error(s):\n  {}",
            bad.len(),
            bad.join("\n  ")
        );
    };
    check(&m, 0, "start");
    for step in 1..=steps {
        let space = spaces[rng.below(2)];
        let what;
        match rng.below(100) {
            // Map a run of owned pages (repeats allowed: one call may alias a page).
            0..=24 => {
                let n = 1 + rng.below(4.min(space.pages));
                let s = rng.below(space.pages - n + 1);
                let pages: Vec<u64> = (0..n).map(|_| m.owned[rng.below(m.owned.len())]).collect();
                what = format!("map {:#x} {pages:x?}", space.slot(s));
                assert!(map(space.slot(s), &pages), "{what}: refused");
                for (k, &p) in pages.iter().enumerate() {
                    m.shows.insert(space.slot(s + k), p);
                }
            }
            // A list naming a page that is not the title's: null, nothing changes.
            25..=31 => {
                let n = 1 + rng.below(3);
                let s = rng.below(space.pages - n + 1);
                let mut pages: Vec<u64> = (0..n).map(|_| m.owned[rng.below(m.owned.len())]).collect();
                pages[rng.below(n)] = UNKNOWN_PAGE;
                what = format!("map with an unknown page {:#x} {pages:x?}", space.slot(s));
                let refused = refused_counts()[0];
                assert!(!map(space.slot(s), &pages), "{what}: accepted");
                assert_eq!(refused_counts()[0], refused + 1, "{what}: not counted as refused");
            }
            // Unmap a run.
            32..=46 => {
                let n = 1 + rng.below(4);
                let s = rng.below(space.pages - n + 1);
                what = format!("unmap {:#x}+{n}", space.slot(s));
                assert!(unmap(space.slot(s), n), "{what}: refused");
                for k in 0..n {
                    m.shows.remove(&space.slot(s + k));
                }
            }
            // Scatter over both spaces: a page or 0 (clear) per address.
            47..=61 => {
                let k = 2 + rng.below(4);
                let mut at: Vec<usize> = Vec::new();
                while at.len() < k {
                    let a = slots[rng.below(slots.len())];
                    if !at.contains(&a) {
                        at.push(a);
                    }
                }
                let wanted: Vec<(usize, u64)> =
                    at.into_iter().map(|a| (a, if rng.below(4) == 0 { 0 } else { m.owned[rng.below(m.owned.len())] })).collect();
                what = format!("scatter {wanted:x?}");
                assert!(scatter(&wanted), "{what}: refused");
                for &(a, p) in &wanted {
                    if p == 0 {
                        m.shows.remove(&a);
                    } else {
                        m.shows.insert(a, p);
                    }
                }
            }
            // A page-mapping copy from a range of owned pages (or one with a hole: refused).
            62..=76 => {
                let from_space = spaces[rng.below(2)];
                let n = 1 + rng.below(3);
                let f = rng.below(from_space.pages - n + 1);
                let t = rng.below(space.pages - n + 1);
                let (from, to) = (from_space.slot(f), space.slot(t));
                let src: Vec<Option<u64>> = (0..n).map(|k| m.owned_and_shown(from + k * PAGE)).collect();
                let all_shown = (0..n).all(|k| m.shows.contains_key(&(from + k * PAGE)));
                if all_shown && src.iter().any(Option::is_none) {
                    // A source page freed but still shown: the console's behaviour is not modelled here.
                    continue;
                }
                what = format!("map_alias to {to:#x} from {from:#x} {n} pages (source {src:x?})");
                let ok = map_alias(to as u64, from as u64, (n * PAGE) as u64);
                assert_eq!(ok, all_shown, "{what}");
                if all_shown {
                    for (k, p) in src.into_iter().enumerate() {
                        m.shows.insert(to + k * PAGE, p.expect("shown"));
                    }
                }
            }
            // Batched page-mapping copies, in order (an unmapping one among them).
            77..=83 => {
                let mut ranges = Vec::new();
                let mut next = m.clone();
                let mut ok = true;
                for _ in 0..2 + rng.below(2) {
                    let t = slots[rng.below(slots.len())];
                    if rng.below(4) == 0 {
                        ranges.push((t as u64, 0, PAGE as u64));
                        next.shows.remove(&t);
                        continue;
                    }
                    let f = slots[rng.below(slots.len())];
                    match next.owned_and_shown(f) {
                        Some(p) => {
                            ranges.push((t as u64, f as u64, PAGE as u64));
                            next.shows.insert(t, p);
                        }
                        None => ok = false,
                    }
                }
                if !ok {
                    continue;
                }
                what = format!("map_aliases {ranges:x?}");
                assert!(map_aliases(&ranges), "{what}: refused");
                m = next;
            }
            // Free some owned pages (shown or not): they stay readable where shown until unmapped.
            84..=91 => {
                if m.owned.len() <= 4 {
                    continue;
                }
                let k = 1 + rng.below(2);
                let mut gone = Vec::new();
                for _ in 0..k {
                    gone.push(m.owned.swap_remove(rng.below(m.owned.len())));
                }
                what = format!("free {gone:x?}");
                free(&gone);
            }
            // Allocate (and stamp) new pages.
            _ => {
                if m.owned.len() >= 24 {
                    continue;
                }
                let new = h.new_pages(1 + rng.below(3));
                what = format!("allocate {new:x?}");
                m.owned.extend(new);
            }
        }
        check(&m, step, &what);
    }
    // Clean up: unmap everything, free what is owned.
    for s in &spaces {
        assert!(unmap(s.base, s.pages));
    }
    free(&m.owned);
    m.shows.clear();
    m.owned.clear();
    check(&m, steps + 1, "cleanup");
}

/// What P0-1's random run found first (seed 0x5eed0001, step 23), on its own: a page the title freed
/// stays readable where it is shown until unmapped (`XMemFreePhysicalPages`); when a call changes another
/// page of the same view, the view is split, and the part kept must still show the freed page. The four
/// views must agree and nothing is loud (every call is legal).
#[test]
fn a_split_view_keeps_the_freed_page_it_still_shows() {
    let _serial = serial();
    let h = Harness::new(1);
    let space = Space::new(2, false);
    let p = h.new_pages(2);
    assert!(map(space.base, &p), "one view of two pages");
    free(&p[..1]);
    let loud = loud_total();
    // The second page goes; the first, freed, stays shown.
    assert!(unmap(space.slot(1), 1));
    let expected = |at: usize| (at == space.base).then_some(p[0]);
    let (_, bad) = four_views(&h, &[space], Some(&expected));
    let loud = loud_total() - loud;
    let _ = unmap(space.base, 2);
    free(&p[1..]);
    assert!(bad.is_empty() && loud == 0, "{} disagreement(s), {loud} rule-32 error(s):
  {}", bad.len(), bad.join("
  "));
}

/// Remediation step 1d (audit N-1): the production C0 check (`Memory::c0_check_sample`, run every
/// report window under xmem's lock) finds nothing on books that agree, and raises a rule-32 error
/// when a page of a view xmem records is unmapped behind xmem's back. (umem publishes its book in
/// the ledger, docs/xuma/ledger-publication-audit.md: the ledger's pages cannot be left behind any
/// more; what is left is xmem's extent over a page nobody shows.)
#[test]
fn the_production_c0_check_sees_umem_apart_from_the_ledger() {
    const KIND: &str = "C0: umem's books, the page ledger and the OS disagree";
    let _serial = serial();
    let h = Harness::new(1);
    let space = Space::new(3, false);
    let p = h.new_pages(3);
    assert!(map(space.base, &p), "one view of three pages");
    assert!(map_alias(space.slot(2) as u64, space.base as u64, PAGE as u64), "an alias of the first page");
    let before = umem::loud::count(KIND);
    let looked = memory().c0_check_sample(usize::MAX);
    assert!(looked >= 3, "the check looked at {looked} pages");
    assert_eq!(umem::loud::count(KIND), before, "books that agree: no error");
    // Behind xmem's back: umem unmaps the second page. The ledger's pages follow umem's book.
    memory().unview(space.slot(1), PAGE as u64).unwrap();
    assert!(umem::ledger::lock().shown_at(space.slot(1) as u64).is_none(), "umem unmapped a page and the ledger still shows it");
    memory().c0_check_sample(usize::MAX);
    let hits = umem::loud::count(KIND) - before;
    let _ = unmap(space.base, 3);
    free(&p);
    assert!(hits >= 1, "umem unmapped a page of a view xmem records, and the check said nothing");
}

/// P1-13 (audit): a host view call (`MapViewOfFile3`, `UnmapViewOfFile2`) fails in the middle of a
/// mapping transition, injected at the OS boundary (`umem::osfault`). After the call, the four views
/// agree (nothing changed, or the change is complete) or a rule-32 error was raised (a STRICT run
/// aborts there). Every case is listed; the test fails on the cases that are neither.
#[test]
fn p1_13_a_host_failure_midway_leaves_the_views_equal_or_is_loud() {
    use umem::osfault::Call;
    let _serial = serial();
    let h = Harness::new(1);
    let pages = h.new_pages(4);
    type Op = fn(&Space, &[u64]) -> bool;
    let ops: [(&str, Op); 6] = [
        ("remap the middle of a 4-page view", |s, p| map(s.slot(1), &[p[3], p[2]])),
        ("unmap the front of a 4-page view", |s, _| unmap(s.base, 2)),
        ("map 3 pages into empty slots", |s, p| map(s.slot(4), &p[..3])),
        ("scatter over two shown pages and an empty slot", |s, p| scatter(&[(s.slot(0), p[2]), (s.slot(2), 0), (s.slot(5), p[1])])),
        ("page-mapping copy of 2 pages into empty slots", |s, _| map_alias(s.slot(5) as u64, s.base as u64, 2 * PAGE as u64)),
        ("batched page-mapping copies", |s, _| map_aliases(&[(s.slot(4) as u64, s.slot(1) as u64, PAGE as u64), (s.slot(0) as u64, 0, PAGE as u64)])),
    ];
    let mut cases = Vec::new();
    let mut failures = Vec::new();
    for (name, op) in ops {
        for call in [Call::MapView, Call::UnmapView] {
            for nth in 1..=6u32 {
                // A fresh space per case: a failed case leaves its own state behind.
                let space = Space::new(8, false);
                assert!(map(space.base, &pages), "setup");
                let (_, bad) = four_views(&h, &[space], None);
                assert!(bad.is_empty(), "{name}: setup disagrees: {bad:?}");
                let (injected, loud) = (umem::osfault::injected(call), loud_total());
                umem::osfault::arm(call, nth);
                let ok = op(&space, &pages);
                umem::osfault::disarm();
                if umem::osfault::injected(call) == injected {
                    break; // the call makes fewer host calls of this kind: next kind
                }
                let loud = loud_total() - loud;
                let (_, bad) = four_views(&h, &[space], None);
                let line = format!(
                    "{name}, {call:?} #{nth} fails: call {}, {} disagreement(s), {loud} rule-32 error(s){}",
                    if ok { "succeeded" } else { "failed" },
                    bad.len(),
                    if bad.is_empty() { String::new() } else { format!(": {}", bad.join("; ")) }
                );
                if !bad.is_empty() && loud == 0 {
                    failures.push(line.clone());
                }
                cases.push(line);
                // Best effort: take the space back (the failure may have left views no book knows).
                let _ = unmap(space.base, space.pages);
            }
        }
    }
    println!("P1-13 cases ({}):\n  {}", cases.len(), cases.join("\n  "));
    assert!(!cases.is_empty(), "no failure could be injected");
    assert!(
        failures.is_empty(),
        "P1-13: {} of {} injected host failures left the views apart without a rule-32 error:\n  {}",
        failures.len(),
        cases.len(),
        failures.join("\n  ")
    );
}

/// Concurrency (C0, T9 through the entry points): two title threads map, unmap and scatter in their
/// own slots while a renderer stand-in reads every slot through the title window (GPU) and a third
/// thread reads the stable slots in place (CPU). Stable slots always read their page; a changing slot
/// reads one of the pages it may show, or nothing bound (zero); no fault; the four views agree at
/// the end.
#[test]
fn title_threads_map_while_the_gpu_and_cpu_read() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let _serial = serial();
    let h = Harness::new(2);
    let stable_pages = h.new_pages(4);
    let moving_pages = h.new_pages(4);
    let space = Space::new(12, false);
    assert!(map(space.base, &stable_pages));
    let stop = AtomicBool::new(false);
    let (gpu_reads, cpu_reads, maps) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let bad = std::sync::Mutex::new(Vec::<String>::new());
    let loud = loud_total();
    let allowed: HashSet<u64> = moving_pages.iter().map(|&p| stamp(p)).chain([0]).collect();
    std::thread::scope(|s| {
        // Two title threads, each over its own 4 slots.
        for t in 0..2usize {
            let (stop, maps, moving) = (&stop, &maps, &moving_pages);
            s.spawn(move || {
                let mut rng = Rng(0x7177 + t as u64);
                let first = 4 + 4 * t;
                while !stop.load(Ordering::Relaxed) {
                    let at = space.slot(first + rng.below(3));
                    let ok = match rng.below(3) {
                        0 => map(at, &[moving[rng.below(4)], moving[rng.below(4)]]),
                        1 => unmap(at, 1 + rng.below(2)),
                        _ => scatter(&[(at, moving[rng.below(4)]), (at + PAGE, 0)]),
                    };
                    assert!(ok, "title thread {t}: a legal call refused");
                    maps.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        // The renderer stand-in: the GPU reads every slot through the title window.
        {
            let (stop, gpu_reads, bad, h, allowed, stable) = (&stop, &gpu_reads, &bad, &h, &allowed, &stable_pages);
            s.spawn(move || {
                let mut i = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    let slot = i % space.pages;
                    i += 1;
                    let Some((a, b)) = h.gpu_read(1, space.slot(slot)) else {
                        if slot < 4 {
                            bad.lock().unwrap().push(format!("GPU read of stable slot {slot} refused"));
                        }
                        continue;
                    };
                    gpu_reads.fetch_add(1, Ordering::Relaxed);
                    let ok = if slot < 4 { (a, b) == (stamp(stable[slot]), stamp(stable[slot])) } else { allowed.contains(&a) && allowed.contains(&b) };
                    if !ok {
                        bad.lock().unwrap().push(format!("GPU read slot {slot}: {a:#x}/{b:#x}"));
                    }
                }
            });
        }
        // A CPU reader of the stable slots, in place.
        {
            let (stop, cpu_reads, bad, stable) = (&stop, &cpu_reads, &bad, &stable_pages);
            s.spawn(move || {
                let mut i = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    let slot = i % 4;
                    i += 1;
                    // SAFETY: stable slots stay mapped for the whole test.
                    let v = unsafe { std::ptr::read_volatile(space.slot(slot) as *const u64) };
                    cpu_reads.fetch_add(1, Ordering::Relaxed);
                    if v != stamp(stable[slot]) {
                        bad.lock().unwrap().push(format!("CPU read stable slot {slot}: {v:#x}"));
                    }
                }
            });
        }
        std::thread::sleep(std::time::Duration::from_secs(3));
        stop.store(true, Ordering::Relaxed);
    });
    let (_, views) = four_views(&h, &[space], None);
    let bad = bad.into_inner().unwrap();
    println!(
        "concurrency: {} mapping calls, {} GPU reads, {} CPU reads",
        maps.load(Ordering::Relaxed),
        gpu_reads.load(Ordering::Relaxed),
        cpu_reads.load(Ordering::Relaxed)
    );
    assert!(maps.load(Ordering::Relaxed) > 100 && gpu_reads.load(Ordering::Relaxed) > 100, "too little happened");
    let loud = loud_total() - loud;
    assert!(
        bad.is_empty() && views.is_empty() && loud == 0,
        "{} wrong reads, {} disagreements at the end, {loud} rule-32 errors:\n  {}\n  {}",
        bad.len(),
        views.len(),
        bad.iter().take(20).cloned().collect::<Vec<_>>().join("\n  "),
        views.join("\n  ")
    );
    assert!(unmap(space.base, space.pages));
    free(&stable_pages);
    free(&moving_pages);
}

/// Page recycling with GPU work in flight (C0 in-flight check, remediation step 2): the renderer
/// notes the pages its work names (`umem::inflight::note`, sealed with the submission's serial),
/// and the title frees a page and remaps, unmaps, scatters over or copies a mapping over an address
/// that work still names: each is the rule-32 error "C0: the title changes pages its unfinished GPU
/// work names". Once the timeline passes the serial (`retire`), the same calls are silent. The
/// views agree after each call (the console's semantics: the call takes effect, the check is loud).
/// A page-mapping copy (CopyPageMappings) is a GPU queue operation: applied at its queue position,
/// its binds ordered after the work submitted before it; never a conflict (vk185, 8b5683d7).
#[test]
fn recycling_a_page_under_unfinished_gpu_work_is_a_rule_32_error() {
    const KIND: &str = "C0: the title changes pages its unfinished GPU work names";
    let _serial = serial();
    let h = Harness::new(1);
    let space = Space::new(6, false);
    // The renderer's serials in this process (no renderer runs here): far above anything retired.
    let mut serial_no = 1_000_000u64;
    type Op = fn(&Space, &[u64]) -> bool;
    // (name, the call, whether it is ordered on the GPU queue: no conflict by construction)
    let cases: [(&str, Op, bool); 5] = [
        ("free the page, remap its address to another", |s, p| {
            free(&p[..1]);
            map(s.base, &p[1..2])
        }, false),
        ("unmap it", |s, _| unmap(s.base, 1), false),
        ("scatter over it", |s, p| scatter(&[(s.base, p[2]), (s.slot(3), p[3])]), false),
        ("page-mapping copy over it", |s, _| map_alias(s.base as u64, s.slot(2) as u64, PAGE as u64), true),
        ("remap the view that holds it", |s, p| map(s.base, &[p[3], p[2]]), false),
    ];
    let mut report = Vec::new();
    for (name, op, queue_ordered) in cases {
        for (state, retired) in [("submitted", false), ("recorded", false), ("completed", true)] {
            let fresh = h.new_pages(4);
            assert!(map(space.base, &fresh[..1]) && map(space.slot(2), &fresh[2..3]));
            umem::inflight::note(space.base as u64, 256);
            if state != "recorded" {
                serial_no += 1;
                umem::inflight::seal(serial_no);
            }
            if retired {
                umem::inflight::retire(serial_no);
            }
            let before = umem::loud::count(KIND);
            assert!(op(&space, &fresh), "{name} ({state}): a legal call refused");
            let hits = umem::loud::count(KIND) - before;
            // Retire what the case left (and seal recorded notes so they can retire).
            serial_no += 1;
            umem::inflight::seal(serial_no);
            umem::inflight::retire(serial_no);
            let (_, bad) = four_views(&h, &[space], None);
            report.push(format!("{name}, work {state}: {hits} hit(s), {} disagreement(s)", bad.len()));
            assert!(bad.is_empty(), "{name} ({state}): views apart: {bad:?}");
            if retired || queue_ordered {
                assert_eq!(hits, 0, "{name} ({state}): completed or queue-ordered, yet the check fired");
            } else {
                assert!(hits >= 1, "{name}: work {state} names the page, and the check did not fire");
            }
            assert!(unmap(space.base, space.pages));
            let left: Vec<u64> = if name.starts_with("free") { fresh[1..].to_vec() } else { fresh.clone() };
            free(&left);
        }
    }
    println!("recycling:\n  {}", report.join("\n  "));
}
