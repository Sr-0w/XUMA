//! Material tracker (docs/xuma/material-tracker.md section 9): synthetic, title-independent
//! scenarios of what the tracker must tell apart, run through the real page ledger and the real
//! derived-object registry (M4): a texture copy is registered over its pages as vkback's owner
//! registers it (`register_over_holes`, `Kind::TextureCopy`), a page change reaches it as an
//! invalidation the owner turns into texpath's `Put::Invalidated`, and each fill records the
//! generation the ledger shows, as `mattrack::tex_filled` does. The draws are what vkback's
//! `mattrack_op` hands over: a site and the textures its tables name. No GPU.

use umem::derived::{Kind, Registry};
use umem::ledger::{Backing, FRAMES, Ledger, PAGE};
use umem::mattrack::{Anomaly, Bound, Draw, Legit, OpKind, Tracker, pack_desc};
use umem::texpath::Put;

const A: u64 = 0x10_0000_0000;

/// A title with `n` pages allocated, the first mapped at `A`, watched by a registry.
struct Title {
    l: Ledger,
    r: Registry,
    pages: Vec<u64>,
    /// The texture copies registered, by texture id (the vkback owner's map).
    copies: Vec<(u64, umem::derived::DerivedId)>,
}

impl Title {
    fn new(n: u64) -> Title {
        let mut l = Ledger::new();
        l.watch_transitions();
        let first = l.allocate(n, |i| Backing::Pool(i * PAGE)).unwrap();
        let pages: Vec<u64> = (0..n).map(|i| first + i * FRAMES).collect();
        l.map(A, &pages[..1]).unwrap();
        let mut r = Registry::new();
        r.advance(&mut l, 0);
        Title { l, r, pages, copies: vec![] }
    }

    /// The owner registers its copy of texture `id` over `[addr, addr + len)` (at its fill).
    fn register(&mut self, id: u64, addr: u64, len: u64) {
        let d = self.r.register_over_holes(&mut self.l, Kind::TextureCopy, &[(addr, len)]);
        self.copies.push((id, d));
    }

    /// The first page's (number, generation) the ledger shows at `addr` (`mattrack::tex_filled`).
    fn backing(&self, addr: u64) -> Option<(u64, u32)> {
        self.l.shown_at(addr).map(|(n, p)| (n, p.r#gen))
    }

    /// The owner's step before its next recording (vkback `derived_reach`): the registry applies
    /// the transitions; each invalidated copy is told to the tracker as texpath's hook does.
    fn reach(&mut self, t: &mut Tracker, now: u64) {
        self.r.advance(&mut self.l, u64::MAX);
        for inv in self.r.take_invalidated() {
            let Some(i) = self.copies.iter().position(|c| c.1 == inv.id) else { continue };
            let (id, _) = self.copies.remove(i);
            t.on_put(id, Put::Invalidated, now);
        }
    }
}

const POS: u32 = 3 << 15 | 2;

fn bound(tex: u64, alive: bool, desc: u64) -> Bound {
    Bound { pos: POS, slot: 0x1234, tex, alive, desc, shows: if tex == 0 { umem::mattrack::Slot::Unknown } else { umem::mattrack::Slot::Texture } }
}

fn draw(site: u64, b: Vec<Bound>) -> Draw {
    Draw { site, geom: site ^ 0xff, pass: 7, shaders: 9, kind: OpKind::DrawIndexed, ordinal: 0, occurrence: 0, bound: b, geom_gen: 1, geom_addrs: vec![], shader_keys: vec![] }
}

fn d512() -> u64 {
    pack_desc(512, 512, 98, 10, 0)
}

/// 33 ms a frame.
fn at(frame: u64) -> u64 {
    1_000_000 + frame * 33_000
}

fn count(t: &Tracker, a: Anomaly) -> u64 {
    t.anomalies.get(&a).copied().unwrap_or(0)
}

/// A texture first drawn while its memory is not there (fills refused), whole once its page
/// arrives: a late texture on geometry already drawn, with the renderer's waits as its cause.
#[test]
fn late_texture() {
    let mut title = Title::new(2);
    let mut t = Tracker::default();
    let addr = A + PAGE; // nothing mapped there yet
    t.on_made(10, at(0));
    t.on_range(10, addr, PAGE, false);
    title.register(10, addr, PAGE);
    for f in 1..=3 {
        t.on_put(10, Put::Refused, at(f));
        t.frame(f, at(f), &[draw(1, vec![bound(10, true, d512())])]);
    }
    assert_eq!(t.sites[&1].draws, 3);
    // The page arrives: the copy registered over the hole is invalidated (its refill comes now,
    // not from a timer), and the fill finds all of its memory.
    title.l.map(addr, &[title.pages[1]]).unwrap();
    title.reach(&mut t, at(4));
    assert_eq!(t.texs[&10].stale_since, 0, "a texture never filled is empty, not an old generation");
    t.on_filled(10, false, title.backing(addr), at(4) + 100);
    t.frame(4, at(4) + 200, &[draw(1, vec![bound(10, true, d512())])]);
    assert_eq!(count(&t, Anomaly::LateTexture), 1);
    let e = t.events.iter().find(|e| e.what == Ok(Anomaly::LateTexture)).unwrap();
    assert_eq!((e.tex, e.frames), (10, 3));
    assert_eq!(e.dur, at(4) + 200 - at(1));
    assert!(e.cause.contains("3 refused"), "{}", e.cause);
    assert_eq!(count(&t, Anomaly::OldGeneration), 0);
}

/// The title remaps the page under a texture the geometry uses: the texture is drawn with its old
/// generation until its refill (anomaly), and the refill reads the new page (backing changed).
#[test]
fn remap_under_a_used_texture() {
    let mut title = Title::new(2);
    let mut t = Tracker::default();
    t.on_made(20, at(0));
    t.on_range(20, A, PAGE, false);
    title.register(20, A, PAGE);
    let before = title.backing(A);
    t.on_filled(20, false, before, at(0));
    for f in 1..=2 {
        t.frame(f, at(f), &[draw(2, vec![bound(20, true, d512())])]);
    }
    assert_eq!(t.anomalies.values().sum::<u64>(), 0, "whole from the start");
    // Remap A from page 0 to page 1.
    title.l.map(A, &[title.pages[1]]).unwrap();
    title.reach(&mut t, at(3));
    assert_ne!(t.texs[&20].stale_since, 0);
    for f in 3..=4 {
        t.frame(f, at(f), &[draw(2, vec![bound(20, true, d512())])]);
    }
    assert_eq!(count(&t, Anomaly::OldGeneration), 1, "one episode, however many draws");
    // The refill reads what A shows now.
    title.register(20, A, PAGE);
    let after = title.backing(A);
    assert_ne!(before, after);
    t.on_filled(20, false, after, at(5));
    t.frame(5, at(5), &[draw(2, vec![bound(20, true, d512())])]);
    assert_eq!(t.texs[&20].backing_changes, 1);
    assert_eq!(t.texs[&20].invalidations, 1);
    let late = t.events.iter().find(|e| e.what == Ok(Anomaly::LateTexture)).expect("the refill came frames after the change");
    assert_eq!(late.frames, 2);
}

/// A slot still names a texture the renderer let go.
#[test]
fn stale_descriptor() {
    let mut t = Tracker::default();
    t.on_made(30, at(0));
    t.on_filled(30, false, None, at(0));
    t.frame(1, at(1), &[draw(3, vec![bound(30, true, d512())])]);
    t.on_gone(30, at(2));
    t.frame(2, at(2), &[draw(3, vec![bound(30, false, 0)])]);
    t.frame(3, at(3), &[draw(3, vec![bound(30, false, 0)])]);
    assert_eq!(count(&t, Anomaly::StaleDescriptor), 1);
    assert_eq!(t.sites[&3].anomalies, 1);
}

/// A texture leaves a position (null slot) and comes back while site and shaders stay: a
/// disappearance; and since it stayed whole and alive all along, complete but absent.
#[test]
fn disappear_reappear_and_complete_but_absent() {
    let mut title = Title::new(1);
    let mut t = Tracker::default();
    t.on_made(40, at(0));
    t.on_range(40, A, PAGE, false);
    title.register(40, A, PAGE);
    t.on_filled(40, false, title.backing(A), at(0));
    t.on_published(40, at(0));
    t.frame(1, at(1), &[draw(4, vec![bound(40, true, d512())])]);
    for f in 2..=4 {
        t.frame(f, at(f), &[draw(4, vec![bound(0, false, 0)])]);
    }
    t.frame(5, at(5), &[draw(4, vec![bound(40, true, d512())])]);
    assert_eq!(count(&t, Anomaly::DisappearReappear), 1);
    assert_eq!(count(&t, Anomaly::CompleteButAbsent), 1);
    assert_eq!(count(&t, Anomaly::LateTexture), 0, "not late: it was there before");
    let gone = t.events.iter().find(|e| e.what == Ok(Anomaly::DisappearReappear)).unwrap();
    assert_eq!((gone.tex, gone.frames, gone.dur), (40, 3, at(5) - at(2)));
    let absent = t.events.iter().find(|e| e.what == Ok(Anomaly::CompleteButAbsent)).unwrap();
    assert_eq!((absent.tex, absent.frames), (40, 3));
}

/// A whole texture is replaced at its position by one not filled yet (a placeholder, or a
/// higher level of detail bound before its contents): the whole one is complete but absent until
/// the new one is whole, and the new one is late.
#[test]
fn complete_in_memory_but_absent_from_rendering() {
    let mut t = Tracker::default();
    let big = pack_desc(1024, 1024, 98, 11, 0);
    t.on_made(50, at(0));
    t.on_filled(50, false, None, at(0));
    t.on_made(51, at(0));
    t.frame(1, at(1), &[draw(5, vec![bound(50, true, d512())])]);
    for f in 2..=5 {
        t.frame(f, at(f), &[draw(5, vec![bound(51, true, big)])]);
    }
    assert_eq!(count(&t, Anomaly::CompleteButAbsent), 0, "still absent: counted when it ends");
    t.on_filled(51, false, None, at(6));
    t.frame(6, at(6), &[draw(5, vec![bound(51, true, big)])]);
    assert_eq!(count(&t, Anomaly::CompleteButAbsent), 1);
    assert_eq!(count(&t, Anomaly::LateTexture), 1);
    assert_eq!(t.legit.get(&Legit::Lod), Some(&1), "the change itself is a level of detail");
}

/// Legitimate changes are not anomalies: a level of detail, a material (another format), an
/// animation cycle, geometry not drawn for a while; and a render target (untracked) changing.
#[test]
fn legitimate_changes_are_not_anomalies() {
    let mut t = Tracker::default();
    for id in 60..70 {
        t.on_made(id, at(0));
        t.on_filled(id, false, None, at(0));
    }
    let mut f = 1;
    let frame = |t: &mut Tracker, f: &mut u64, site: u64, b: Bound| {
        t.frame(*f, at(*f), &[draw(site, vec![b])]);
        *f += 1;
    };
    frame(&mut t, &mut f, 6, bound(60, true, pack_desc(256, 256, 98, 9, 0)));
    frame(&mut t, &mut f, 6, bound(61, true, pack_desc(512, 512, 98, 10, 0)));
    frame(&mut t, &mut f, 6, bound(62, true, pack_desc(512, 512, 71, 10, 0)));
    for _ in 0..3 {
        for id in [63, 64, 65] {
            frame(&mut t, &mut f, 7, bound(id, true, d512()));
        }
    }
    f += 30;
    frame(&mut t, &mut f, 6, bound(62, true, pack_desc(512, 512, 71, 10, 0)));
    // Render targets: never filled from title memory.
    frame(&mut t, &mut f, 8, bound(900, true, d512()));
    frame(&mut t, &mut f, 8, bound(901, true, d512()));
    assert_eq!(t.anomalies.values().sum::<u64>(), 0, "{:?}", t.events.iter().filter(|e| e.what.is_ok()).collect::<Vec<_>>());
    for l in [Legit::Lod, Legit::Material, Legit::Animation, Legit::NotDrawn] {
        assert!(t.legit.get(&l).is_some_and(|&n| n > 0), "{l:?}: {:?}", t.legit);
    }
    assert_eq!(t.sites[&8].draws, 2);
}
