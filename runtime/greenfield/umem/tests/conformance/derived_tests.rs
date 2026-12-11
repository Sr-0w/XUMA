//! The derived-object registry against its model (contracts C1, C5, C8; docs/xuma/
//! memory-derived.md): a title that maps, remaps, aliases, frees and writes its pages while it
//! runs ahead of the renderer, and an owner that registers objects, reports writes and advances
//! its position through the title's stream.
//!
//! The model keeps the truth the registry is meant to reproduce:
//! * what each address showed **at the owner's position** (the transitions whose stream position
//!   is not above it, applied in order), by physical identity (a page's birth: numbers and
//!   backings are reused);
//! * for each object, what its addresses showed at its registration. It is invalid (**Mapping**)
//!   exactly when, after the changes applied together by one advance, one of its addresses shows
//!   another page, nothing any more, something where it showed nothing (not an RT structure,
//!   registered over the size bound of its console structure), or a page the title freed since;
//! * for each reported write, the physical bytes it wrote. An object registered before the
//!   report whose bytes it wrote **must** be told (a content cause) by the advance that reaches
//!   the write's position, whatever address the writer or the object used; an object is told
//!   only if a write reached bytes of it through some address; the cause is the strongest writer
//!   (exact title write, guard block, GPU).

use crate::ledger_model::MT;
use crate::ledger_tests::{Op, Pair, A, ADDRS, C, STREAM};
use crate::{seeds, steps, Rng};
use std::collections::{BTreeMap, HashSet, VecDeque};
use umem::derived::{Cause, DerivedId, Kind, Registry, Writer};
use umem::ledger::{Backing, Ledger, TransitionKind, FRAMES, NUMBER_LIMIT, PAGE};

/// What an address showed at the owner's position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shown {
    birth: u64,
    backing: Backing,
}

/// Physical bytes: a page by its birth, or an address nothing is shown at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Phys {
    Page(u64),
    Hole(u64),
}

struct MObject {
    kind: Kind,
    ranges: Vec<(u64, u64)>,
    /// Page address -> (birth, freed) at registration.
    snap: Vec<(u64, Option<(u64, bool)>)>,
    valid: bool,
    /// Writes reported before it was registered.
    after_write: u64,
}

struct MWrite {
    index: u64,
    stream: u64,
    by: Writer,
    except: Option<DerivedId>,
    /// The physical bytes written: (identity, offset in the page, length).
    phys: Vec<(Phys, u64, u64)>,
    /// Every address interval those bytes were shown at when the write was resolved.
    addrs: Vec<(u64, u64)>,
}

fn rank(w: Writer) -> u8 {
    match w {
        Writer::Gpu => 0,
        Writer::TitlePage => 1,
        Writer::Title => 2,
    }
}

fn cause_rank(c: Cause) -> u8 {
    match c {
        Cause::GpuContent => 0,
        Cause::PageContent => 1,
        Cause::Content => 2,
        Cause::Mapping => 3,
    }
}

fn pieces(addr: u64, len: u64) -> impl Iterator<Item = (u64, u64, u64)> {
    // (page address, offset in the page, length)
    let end = addr + len;
    let mut at = addr;
    std::iter::from_fn(move || {
        if at >= end {
            return None;
        }
        let page = at & !(PAGE - 1);
        let n = (page + PAGE - at).min(end - at);
        let out = (page, at - page, n);
        at += n;
        Some(out)
    })
}

fn meet(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.0 + b.1 && b.0 < a.0 + a.1
}

pub struct World {
    pair: Pair,
    reg: Registry,
    position: u64,
    at: BTreeMap<u64, Shown>,
    freed: HashSet<u64>,
    history: VecDeque<(u64, MT, Backing)>,
    writes: Vec<MWrite>,
    reported: u64,
    objects: BTreeMap<DerivedId, MObject>,
    pub mapping_told: u64,
    pub content_told: u64,
    pub behind: u64,
}

impl World {
    pub fn new(ledger: Ledger) -> World {
        let mut pair = Pair::new(ledger);
        pair.take_transitions = false;
        let mut w = World { pair, reg: Registry::new(), position: 0, at: BTreeMap::new(), freed: HashSet::new(), history: VecDeque::new(), writes: Vec::new(), reported: 0, objects: BTreeMap::new(), mapping_told: 0, content_told: 0, behind: 0 };
        w.reg.advance(&mut w.pair.real, 0);
        w
    }

    fn stream() -> u64 {
        STREAM.with(|s| s.get())
    }

    /// A call of the title's side on the ledger.
    pub fn title(&mut self, op: &Op) -> Result<(), String> {
        let made = self.pair.apply(op)?;
        let stream = Self::stream();
        for t in made {
            // (The backing of a page that left with this transition is the model's no more:
            // kept from the last time the address showed it.)
            let backing = self.pair.model.pages.get(&t.number).map(|p| p.backing).or_else(|| self.history.iter().rev().find(|h| h.1.birth == t.birth).map(|h| h.2)).or_else(|| self.at.values().find(|s| s.birth == t.birth).map(|s| s.backing));
            self.history.push_back((stream, t, backing.ok_or("model: a transition of a page never seen")?));
        }
        Ok(())
    }

    fn views_at_position(&self, birth: u64) -> Vec<u64> {
        self.at.iter().filter(|(_, s)| s.birth == birth).map(|(&a, _)| a).collect()
    }

    fn now(&self, addr: u64) -> Option<(u64, bool)> {
        self.at.get(&addr).map(|s| (s.birth, self.freed.contains(&s.birth)))
    }

    /// The owner handles event `position`: the registry advanced, what it tells compared with
    /// what the model expects.
    pub fn advance(&mut self, position: u64) -> Result<(), String> {
        self.position = self.position.max(position);
        self.reg.advance(&mut self.pair.real, position);
        let mut touched: HashSet<u64> = HashSet::new();
        // A change applies once the position reached it and every earlier change of its address
        // and of its page applied (changes are mostly stamped in order; a queue-ordered one is
        // stamped with its own event, below changes made before it).
        let (mut waiting_addrs, mut waiting_pages): (HashSet<u64>, HashSet<u64>) = (HashSet::new(), HashSet::new());
        let mut kept = VecDeque::new();
        let mut due = Vec::new();
        for h in std::mem::take(&mut self.history) {
            if h.0 <= self.position && !waiting_addrs.contains(&h.1.addr) && !waiting_pages.contains(&h.1.birth) {
                due.push(h);
            } else {
                waiting_addrs.insert(h.1.addr);
                waiting_pages.insert(h.1.birth);
                kept.push_back(h);
            }
        }
        self.history = kept;
        for (_, t, backing) in due {
            touched.insert(t.addr);
            match t.kind {
                TransitionKind::Shown => {
                    self.at.insert(t.addr, Shown { birth: t.birth, backing });
                }
                TransitionKind::Hidden => {
                    self.at.remove(&t.addr);
                }
                TransitionKind::Freed => {
                    self.freed.insert(t.birth);
                }
            }
        }
        let position = self.position;
        let (due, later): (Vec<MWrite>, Vec<MWrite>) = std::mem::take(&mut self.writes).into_iter().partition(|w| w.stream <= position);
        self.writes = later;
        // Identity.
        let mut changed: Vec<DerivedId> = Vec::new();
        for (&id, o) in &self.objects {
            if !o.valid {
                continue;
            }
            let differs = o.snap.iter().filter(|(a, _)| touched.contains(a)).any(|&(a, was)| match (was, self.now(a)) {
                (Some(w), Some(n)) => w != n,
                (Some(_), None) => true,
                (None, Some(_)) => o.kind != Kind::RtStructure,
                (None, None) => false,
            });
            if differs {
                changed.push(id);
            }
        }
        let out = self.reg.take_invalidated();
        let mut mapping: Vec<DerivedId> = out.iter().filter(|i| i.cause == Cause::Mapping).map(|i| i.id).collect();
        mapping.sort_unstable();
        if mapping != changed {
            let detail = |ids: &[DerivedId]| ids.iter().map(|id| format!("{id:?} {:?} over {:x?} made over {:x?}", self.objects[id].kind, self.objects[id].ranges, self.objects[id].snap)).collect::<Vec<_>>().join("; ");
            let missed: Vec<DerivedId> = changed.iter().filter(|c| !mapping.contains(c)).copied().collect();
            let extra: Vec<DerivedId> = mapping.iter().filter(|c| !changed.contains(c)).copied().collect();
            return Err(format!("identity at position {position}: not invalidated though its memory changed: [{}]; invalidated though it shows what it was made from: [{}]; addresses changed: {:x?}", detail(&missed), detail(&extra), touched));
        }
        self.mapping_told += mapping.len() as u64;
        // Content.
        let mut told: HashSet<DerivedId> = HashSet::new();
        for i in out.iter().filter(|i| i.cause != Cause::Mapping) {
            if !told.insert(i.id) {
                return Err(format!("content: {:?} told twice by one advance", i.id));
            }
        }
        for (&id, o) in &self.objects {
            if !o.valid || changed.contains(&id) {
                if told.contains(&id) {
                    return Err(format!("content: {id:?} told of a write though it is invalid"));
                }
                continue;
            }
            let bytes: Vec<(Phys, u64, u64)> = o
                .ranges
                .iter()
                .flat_map(|&(a, n)| pieces(a, n))
                .map(|(page, off, n)| (o.snap.iter().find(|s| s.0 == page).and_then(|s| s.1).map_or(Phys::Hole(page), |s| Phys::Page(s.0)), off, n))
                .collect();
            let reaches = |w: &MWrite| w.phys.iter().any(|&(p, off, n)| bytes.iter().any(|&(q, o2, n2)| p == q && meet((off, n), (o2, n2))));
            let through = |w: &MWrite| w.addrs.iter().any(|&x| o.ranges.iter().any(|&r| meet(x, r)));
            let must: Vec<&MWrite> = due.iter().filter(|w| w.except != Some(id) && w.index >= o.after_write && reaches(w)).collect();
            let may: Vec<&MWrite> = due.iter().filter(|w| w.except != Some(id) && (reaches(w) || through(w))).collect();
            let got = out.iter().find(|i| i.id == id && i.cause != Cause::Mapping);
            match got {
                None if !must.is_empty() => {
                    return Err(format!("content at position {position}: {id:?} ({:?} over {:x?}, made over {:x?}) was not told of a write of its bytes: {:x?} by {:?} through {:x?}", o.kind, o.ranges, o.snap, must[0].phys, must[0].by, must[0].addrs));
                }
                None => {}
                Some(i) => {
                    if may.is_empty() {
                        return Err(format!("content at position {position}: {id:?} over {:x?} told ({:?}) though no write reached its bytes", o.ranges, i.cause));
                    }
                    let (low, high) = (must.iter().map(|w| rank(w.by)).max().unwrap_or(0), may.iter().map(|w| rank(w.by)).max().unwrap_or(0));
                    if !(low..=high).contains(&cause_rank(i.cause)) {
                        return Err(format!("content at position {position}: {id:?} told {:?}; the writers that reached it: {:?}", i.cause, may.iter().map(|w| w.by).collect::<Vec<_>>()));
                    }
                    if i.whole {
                        // Every byte of the object lies in an exact title write of the batch.
                        let exact: Vec<(Phys, u64, u64)> = may.iter().filter(|w| w.by == Writer::Title).flat_map(|w| w.phys.iter().copied()).collect();
                        let covered = bytes.iter().all(|&(q, off, n)| {
                            let mut within: Vec<(u64, u64)> = exact.iter().filter(|e| e.0 == q).map(|e| (e.1, e.1 + e.2)).collect();
                            within.sort_unstable();
                            let mut at = off;
                            for (from, to) in within {
                                if from > at {
                                    break;
                                }
                                at = at.max(to);
                            }
                            at >= off + n
                        });
                        if !covered || i.cause != Cause::Content {
                            return Err(format!("content: {id:?} over {:x?} told it was written whole ({:?}); exact writes: {exact:x?}", o.ranges, i.cause));
                        }
                    }
                }
            }
        }
        self.content_told += told.len() as u64;
        for id in changed {
            self.objects.get_mut(&id).expect("listed").valid = false;
        }
        for (&id, o) in &self.objects {
            if self.reg.is_valid(id) != o.valid {
                return Err(format!("{id:?}: valid {} in the registry, {} in the model", self.reg.is_valid(id), o.valid));
            }
        }
        self.reg.check().map_err(|e| format!("the registry's own check: {e}"))
    }

    /// The owner registers an object over `ranges` at its position.
    pub fn register(&mut self, kind: Kind, ranges: &[(u64, u64)]) -> Result<DerivedId, String> {
        self.advance(self.position)?;
        let mut snap: Vec<(u64, Option<(u64, bool)>)> = Vec::new();
        for (page, _, _) in ranges.iter().flat_map(|&(a, n)| pieces(a, n)) {
            if !snap.iter().any(|s| s.0 == page) {
                snap.push((page, self.now(page)));
            }
        }
        // Over holes whenever a page shows nothing at the position (a strict registration there
        // is a rule-32 error, tested apart).
        let holes = snap.iter().any(|s| s.1.is_none());
        let id = if holes { self.reg.register_over_holes(&mut self.pair.real, kind, ranges) } else { self.reg.register(&mut self.pair.real, kind, ranges) };
        if self.history.iter().any(|h| snap.iter().any(|s| s.0 == h.1.addr)) {
            self.behind += 1;
        }
        self.objects.insert(id, MObject { kind, ranges: ranges.to_vec(), snap, valid: true, after_write: self.reported });
        Ok(id)
    }

    /// The owner settles a batch of copies at its position (umem `regbatch`): one arm call with
    /// every guard request, made before any copy is registered; then each copy registered as a
    /// registration of its own would be, in the order they were added.
    pub fn settle(&mut self, batch: &mut umem::regbatch::Batch<u64>, expect: &[(u64, (u64, u64), bool)], releases: &[(u64, u64)]) -> Result<Vec<(u64, DerivedId)>, String> {
        self.advance(self.position)?;
        let before = self.reg.len().0;
        let mut arms: Vec<Vec<(u64, u64)>> = Vec::new();
        let made = batch.settle_on(&mut self.reg, &mut self.pair.real, self.position, |r| arms.push(r.to_vec()));
        let mut requests: Vec<(u64, u64)> = releases.iter().map(|&(a, n)| (a, n | umem::regbatch::UNGUARD)).collect();
        requests.extend(expect.iter().filter(|e| e.2).map(|e| e.1));
        let expected_arms: Vec<Vec<(u64, u64)>> = if requests.is_empty() { Vec::new() } else { vec![requests] };
        if arms != expected_arms {
            return Err(format!("a settle's guard requests: {arms:x?}, expected one call with {expected_arms:x?}"));
        }
        if made.iter().map(|m| m.0).collect::<Vec<_>>() != expect.iter().map(|e| e.0).collect::<Vec<_>>() || self.reg.len().0 != before + expect.len() {
            return Err(format!("a settle registered {:?}, expected {:?}", made.iter().map(|m| m.0).collect::<Vec<_>>(), expect.iter().map(|e| e.0).collect::<Vec<_>>()));
        }
        for (&(_, settled, id), &(_, range, _)) in made.iter().zip(expect) {
            if settled != range {
                return Err(format!("a settle returns range {settled:x?} for a copy added over {range:x?}"));
            }
            let snap: Vec<(u64, Option<(u64, bool)>)> = pieces(range.0, range.1).map(|(page, _, _)| (page, self.now(page))).collect();
            self.objects.insert(id, MObject { kind: Kind::TextureCopy, ranges: vec![range], snap, valid: true, after_write: self.reported });
        }
        if !batch.is_empty() {
            return Err("a settled batch still holds copies or releases".into());
        }
        Ok(made.into_iter().map(|(tag, _, id)| (tag, id)).collect())
    }

    pub fn unregister(&mut self, id: DerivedId) {
        self.reg.unregister(id);
        self.objects.remove(&id);
    }

    fn report(&mut self, stream: u64, by: Writer, except: Option<DerivedId>, phys: Vec<(Phys, u64, u64)>, addrs: Vec<(u64, u64)>) {
        self.writes.push(MWrite { index: self.reported, stream, by, except, phys, addrs });
        self.reported += 1;
    }

    /// The title's side wrote `[addr, addr + len)` and reports it at the write (DirectStorage, a
    /// kernel read): resolved with what the title's addresses show now.
    pub fn title_wrote(&mut self, addr: u64, len: u64) {
        let (mut phys, mut addrs) = (Vec::new(), Vec::new());
        for (page, off, n) in pieces(addr, len) {
            match self.pair.model.shown(page) {
                Some((_, p)) => {
                    phys.push((Phys::Page(p.birth), off, n));
                    addrs.extend(p.views.iter().map(|v| (v + off, n)));
                }
                None => {
                    phys.push((Phys::Hole(page), off, n));
                    addrs.push((page + off, n));
                }
            }
        }
        let stream = Self::stream();
        self.reg.wrote(&self.pair.real, addr, len, stream);
        self.report(stream, Writer::Title, None, phys, addrs);
    }

    /// The title's side wrote into pages it names by number (a DirectStorage page list).
    pub fn title_wrote_pages(&mut self, numbers: &[u64], offset: u64, len: u64) -> Result<(), String> {
        let (mut phys, mut addrs, mut unknown) = (Vec::new(), Vec::new(), 0);
        for (page, off, n) in pieces(offset, len) {
            match numbers.get((page / PAGE) as usize).and_then(|n| self.pair.model.pages.get(n)) {
                Some(p) => {
                    phys.push((Phys::Page(p.birth), off, n));
                    addrs.extend(p.views.iter().map(|v| (v + off, n)));
                }
                None => unknown += 1,
            }
        }
        let stream = Self::stream();
        let said = self.reg.wrote_pages(&self.pair.real, numbers, offset, len, stream);
        if said != unknown {
            return Err(format!("a write by page numbers: {said} unknown pages counted, the model counts {unknown}"));
        }
        self.report(stream, Writer::Title, None, phys, addrs);
        Ok(())
    }

    /// The owner reports a write that belongs to the event at its position (its own GPU work, a
    /// guard note of the event stream): resolved with what the addresses showed at the position.
    pub fn owner_wrote(&mut self, addr: u64, len: u64, by: Writer, except: Option<DerivedId>) {
        let (mut phys, mut addrs) = (Vec::new(), Vec::new());
        for (page, off, n) in pieces(addr, len) {
            match self.at.get(&page) {
                Some(s) => {
                    phys.push((Phys::Page(s.birth), off, n));
                    addrs.extend(self.views_at_position(s.birth).iter().map(|v| (v + off, n)));
                }
                None => {
                    phys.push((Phys::Hole(page), off, n));
                    addrs.push((page + off, n));
                }
            }
        }
        self.reg.wrote_at(&mut self.pair.real, addr, len, self.position, except, by);
        self.report(self.position, by, except, phys, addrs);
    }

    /// The registry's questions about the owner's position, against the model.
    pub fn questions(&mut self, r: &mut Rng) -> Result<(), String> {
        self.advance(self.position)?;
        let base = if r.chance(1, 6) { C } else { A };
        let range = (base + r.below(ADDRS) * PAGE + r.below(PAGE), 1 + r.below(2 * PAGE));
        let pages: Vec<u64> = pieces(range.0, range.1).map(|p| p.0).collect();
        let pending = self.history.iter().any(|h| pages.contains(&h.1.addr));
        if self.reg.pending_over(&mut self.pair.real, &[range]) != pending {
            return Err(format!("pending_over({range:x?}) at position {}: the model says {pending}", self.position));
        }
        let backings = self.reg.backings_at_position(&mut self.pair.real, &[range]);
        let expected: Vec<(u64, Option<Backing>)> = pages.iter().map(|&a| (a, self.at.get(&a).map(|s| s.backing))).collect();
        if backings != expected {
            return Err(format!("backings_at_position({range:x?}) at position {}: {backings:x?}, the model {expected:x?}", self.position));
        }
        let ids: Vec<DerivedId> = self.objects.keys().copied().collect();
        if let Some(&id) = r.pick(&ids) {
            let o = &self.objects[&id];
            let mut expected: Vec<u64> = Vec::new();
            if let (true, 1, Some(&(first, Some((birth, _))))) = (o.valid, o.ranges.len(), o.snap.first()) {
                for view in self.views_at_position(birth) {
                    let whole = o.snap.iter().skip(1).all(|&(page, was)| was.is_some_and(|w| self.at.get(&(view + (page - first))).is_some_and(|s| s.birth == w.0)));
                    if view != first && whole {
                        expected.push(view + (o.ranges[0].0 - first));
                    }
                }
            }
            if o.ranges.len() == 1 {
                let mut got = self.reg.other_addresses_at_position(&mut self.pair.real, id);
                got.sort_unstable();
                expected.sort_unstable();
                if got != expected {
                    return Err(format!("other_addresses_at_position({id:?} over {:x?}) at position {}: {got:x?}, the model {expected:x?}", o.ranges, self.position));
                }
            }
        }
        Ok(())
    }

    /// One generated step: the title's side, the title sending events, or the owner.
    pub fn step(&mut self, r: &mut Rng) -> Result<String, String> {
        let range = |r: &mut Rng| {
            let base = if r.chance(1, 8) { C } else { A };
            let len = match r.below(4) {
                0 => 1 + r.below(64),
                1 => 1 + r.below(PAGE),
                _ => 1 + r.below(3 * PAGE),
            };
            (base + r.below(ADDRS) * PAGE + if r.chance(1, 3) { 0 } else { r.below(PAGE) }, len)
        };
        const KINDS: [Kind; 5] = [Kind::TextureCopy, Kind::TextureCopy, Kind::InPlaceImage, Kind::RtStructure, Kind::RtInput];
        let ids: Vec<DerivedId> = self.objects.keys().copied().collect();
        Ok(match r.below(100) {
            0..=38 => {
                let op = self.pair.generate(r);
                self.title(&op)?;
                format!("title: {op:x?}")
            }
            39..=41 => {
                // A queue-ordered change: applied now, stamped with the event the title sent it
                // at, somewhere between the owner's position and the events sent so far.
                let now = Self::stream();
                let at = self.position + r.below(now - self.position + 1);
                let op = self.pair.generate(r);
                STREAM.with(|s| s.set(at));
                let done = self.title(&op);
                STREAM.with(|s| s.set(now));
                done?;
                format!("title: {op:x?} queue-ordered, at event {at} of {now}")
            }
            42..=43 => {
                // The title's page recycler, in one stretch of its stream: a page leaves and
                // another one (after the limit, with its number) takes its address; or a freed
                // page is hidden and shown again where it was.
                let shown: Vec<(u64, u64)> = self.pair.model.at.iter().filter(|(a, n)| **a < C && !self.pair.model.pages[*n].freed).map(|(&a, &n)| (a, n)).collect();
                let Some(&(at, n)) = r.pick(&shown) else { return Ok(String::new()) };
                let backing = self.pair.model.pages[&n].backing;
                if self.pair.model.pages[&n].views.len() == 1 {
                    let free = (0..crate::ledger_tests::BACKINGS).map(crate::ledger_tests::backing).find(|b| self.pair.model.number_of(*b).is_none());
                    self.title(&Op::Unmap(at, PAGE))?;
                    self.title(&Op::Free(vec![n]))?;
                    if let Some(b) = free {
                        self.title(&Op::Allocate(vec![b]))?;
                        let new = self.pair.model.number_of(b).expect("allocated");
                        self.title(&Op::Map(at, vec![new]))?;
                    }
                    format!("title: page {n:#x} at {at:#x} recycled")
                } else {
                    self.title(&Op::Free(vec![n]))?;
                    self.title(&Op::Unmap(at, PAGE))?;
                    self.title(&Op::MapBacking(at, backing))?;
                    format!("title: page {n:#x} freed, hidden and shown again at {at:#x}")
                }
            }
            44..=51 => {
                let n = 1 + r.below(4);
                STREAM.with(|s| s.set(s.get() + n));
                format!("title: {n} events sent")
            }
            52..=63 => {
                let to = self.position + r.below(Self::stream() - self.position + 1);
                self.advance(to)?;
                format!("owner: advance to {to}")
            }
            64..=77 => {
                let kind = KINDS[r.below(KINDS.len() as u64) as usize];
                let ranges: Vec<(u64, u64)> = (0..if r.chance(1, 5) { 2 } else { 1 }).map(|_| range(r)).collect();
                let id = self.register(kind, &ranges)?;
                format!("owner: register {id:?} {kind:?} over {ranges:x?} at position {}", self.position)
            }
            78..=81 => match r.pick(&ids) {
                Some(&id) => {
                    self.unregister(id);
                    format!("owner: unregister {id:?}")
                }
                None => String::new(),
            },
            82..=88 => {
                let (a, n) = range(r);
                self.title_wrote(a, n);
                format!("title: wrote {a:#x}+{n:#x} at stream {}", Self::stream())
            }
            89..=90 => {
                let known = self.pair.numbers();
                let numbers: Vec<u64> = (0..1 + r.below(3)).map(|_| if r.chance(1, 10) { 0x30_0000 } else { r.pick(&known).copied().unwrap_or(0x30_0000) }).collect();
                let (offset, len) = (r.below(PAGE), 1 + r.below(numbers.len() as u64 * PAGE - PAGE + 1));
                let len = len.min(numbers.len() as u64 * PAGE - offset);
                self.title_wrote_pages(&numbers, offset, len)?;
                format!("title: wrote pages {numbers:x?} +{offset:#x} {len:#x}")
            }
            91..=95 => {
                let (a, n) = range(r);
                let by = [Writer::Gpu, Writer::TitlePage, Writer::Title][r.below(3) as usize];
                let except = if r.chance(1, 4) { r.pick(&ids).copied() } else { None };
                self.owner_wrote(a, n, by, except);
                format!("owner: wrote {a:#x}+{n:#x} by {by:?} except {except:?} at position {}", self.position)
            }
            _ => {
                self.questions(r)?;
                "owner: questions".to_owned()
            }
        })
    }
}

fn run(seed: u64, steps: u64, ledger: Ledger) -> World {
    STREAM.with(|s| s.set(0));
    let mut r = Rng::new(seed);
    let mut w = World::new(ledger);
    let mut trace: VecDeque<String> = VecDeque::new();
    for step in 0..steps {
        let done = w.step(&mut r).and_then(|what| {
            trace.push_back(what);
            if trace.len() > 40 {
                trace.pop_front();
            }
            // Not at every step: the registry applies what its position reached whenever it is
            // asked, and the model follows at the owner's own calls.
            if r.chance(1, 4) {
                w.advance(w.position)
            } else {
                Ok(())
            }
        });
        if let Err(e) = done {
            panic!("derived conformance: seed {seed:#x} step {step}: {e}\nlast steps:\n  {}\nrerun: XUMA_CONFORMANCE_SEED={seed:#x} cargo test --release -p umem --test conformance derived", trace.iter().cloned().collect::<Vec<_>>().join("\n  "));
        }
    }
    let end = World::stream();
    if let Err(e) = w.advance(end) {
        panic!("derived conformance: seed {seed:#x}, the final advance: {e}");
    }
    w
}

const SEEDS: [u64; 8] = [0x1, 0x2, 0xc0ffee, 0x5eed_0002, 0x9e37_79b9_7f4a_7c15, 0xdead_beef_0bad_f00d, 0x2026_1211, 0x7777_1234_abcd_0001];

#[test]
fn derived_generated_runs_match_the_model() {
    let (mut mapping, mut content, mut behind) = (0, 0, 0);
    for seed in seeds(&SEEDS) {
        let w = run(seed, steps(30_000), Ledger::new());
        mapping += w.mapping_told;
        content += w.content_told;
        behind += w.behind;
    }
    // The runs exercise what they are for.
    assert!(mapping > 1000 && content > 1000 && behind > 100, "{mapping} identity changes, {content} content reports, {behind} registrations behind a pending change");
}

/// The same once page numbers are given out again (the title's 21 bits ran out: a process
/// reaches it after 2^21 pages allocated): a page that takes the number of a page that left is
/// another page.
#[test]
fn derived_generated_runs_match_the_model_once_numbers_are_reused() {
    for seed in seeds(&SEEDS) {
        run(seed, steps(30_000), Ledger::starting_at(NUMBER_LIMIT - 3 * FRAMES));
    }
}

fn world_past_the_limit() -> World {
    STREAM.with(|s| s.set(0));
    // One page takes the last number below the limit: the next ones come from the free runs.
    let mut w = World::new(Ledger::starting_at(NUMBER_LIMIT - FRAMES));
    w.title(&Op::Allocate(vec![Backing::Pool(9 * PAGE)])).unwrap();
    w
}

/// D2: a page that takes the number of a page that left, shown at the same address between two
/// positions of the owner, is another page: the object made from the first one is invalid.
#[test]
fn a_page_with_the_number_of_one_that_left_is_another_page() {
    let mut w = world_past_the_limit();
    w.title(&Op::Allocate(vec![Backing::Pool(0)])).unwrap();
    let n = w.pair.numbers()[0];
    w.title(&Op::Map(A, vec![n])).unwrap();
    w.advance(0).unwrap();
    let o = w.register(Kind::TextureCopy, &[(A, PAGE)]).unwrap();
    w.title(&Op::Unmap(A, PAGE)).unwrap();
    w.title(&Op::Free(vec![n])).unwrap();
    w.title(&Op::Allocate(vec![Backing::Pool(PAGE)])).unwrap();
    assert_eq!(w.pair.numbers()[0], n, "the number is given out again");
    w.title(&Op::Map(A, vec![n])).unwrap();
    w.advance(0).unwrap();
    assert!(!w.reg.is_valid(o));
}

/// D3: a page the title freed, hidden and shown again at its address between two positions of
/// the owner, is a page whose owner changed: the object made from it is invalid.
#[test]
fn a_freed_page_shown_again_at_its_address_is_a_change() {
    STREAM.with(|s| s.set(0));
    let mut w = World::new(Ledger::new());
    w.title(&Op::Allocate(vec![Backing::Pool(0)])).unwrap();
    let n = w.pair.numbers()[0];
    w.title(&Op::Map(A, vec![n])).unwrap();
    w.title(&Op::Map(A + PAGE, vec![n])).unwrap();
    w.advance(0).unwrap();
    let o = w.register(Kind::TextureCopy, &[(A, PAGE)]).unwrap();
    w.title(&Op::Free(vec![n])).unwrap();
    w.title(&Op::Unmap(A, PAGE)).unwrap();
    w.title(&Op::MapBacking(A, Backing::Pool(0))).unwrap();
    w.advance(0).unwrap();
    assert!(!w.reg.is_valid(o));
}

/// D8: what an address showed at the owner's position is answered with the page's backing even
/// when the page left the ledger since (it was `None`, or the backing of the page that took its
/// number).
#[test]
fn the_backing_of_the_position_is_that_of_a_page_gone_since() {
    STREAM.with(|s| s.set(0));
    let mut w = World::new(Ledger::new());
    w.title(&Op::Allocate(vec![Backing::Pool(0)])).unwrap();
    let n = w.pair.numbers()[0];
    w.title(&Op::Map(A, vec![n])).unwrap();
    w.advance(0).unwrap();
    STREAM.with(|s| s.set(5));
    w.title(&Op::Unmap(A, PAGE)).unwrap();
    w.title(&Op::Free(vec![n])).unwrap();
    assert_eq!(w.reg.backings_at_position(&mut w.pair.real, &[(A, 1)]), vec![(A, Some(Backing::Pool(0)))]);
}

/// The batch front (umem `regbatch`; docs/xuma/streaming.md sections 2 and 5): copies added and
/// cancelled between settles while the title maps, frees and writes; each settle makes one arm
/// call ahead of its registrations, and the copies it registers follow the model as copies
/// registered one by one do (the generated steps go on around them).
#[test]
fn batched_registrations_and_guards_match_the_model() {
    for seed in seeds(&SEEDS[..4]) {
        STREAM.with(|s| s.set(0));
        let mut r = Rng::new(seed ^ 0xba7c);
        let mut w = World::new(Ledger::new());
        let mut batch: umem::regbatch::Batch<u64> = umem::regbatch::Batch::new();
        let (mut waiting, mut releases, mut settled): (Vec<(u64, (u64, u64), bool)>, Vec<(u64, u64)>, Vec<(u64, DerivedId, (u64, u64), bool)>) = (Vec::new(), Vec::new(), Vec::new());
        let mut next = 0u64;
        for step in 0..steps(12_000) {
            let done = match r.below(10) {
                0..=2 => {
                    next += 1;
                    let range = (A + r.below(ADDRS) * PAGE + r.below(PAGE), 1 + r.below(2 * PAGE));
                    let guarded = !r.chance(1, 5);
                    batch.add(next, Kind::TextureCopy, range, true, guarded);
                    waiting.push((next, range, guarded));
                    Ok(())
                }
                3 => {
                    // A copy ends: before its settle (cancelled), or after (unregistered, its
                    // guard released with the next settle).
                    if r.chance(1, 2) && !waiting.is_empty() {
                        let (tag, _, _) = waiting.remove(r.below(waiting.len() as u64) as usize);
                        if batch.cancel(&tag) { Ok(()) } else { Err(format!("copy {tag} waits and could not be cancelled")) }
                    } else if !settled.is_empty() {
                        let (tag, id, range, guarded) = settled.remove(r.below(settled.len() as u64) as usize);
                        if batch.cancel(&tag) {
                            Err(format!("copy {tag} was settled and cancelled all the same"))
                        } else {
                            w.unregister(id);
                            if guarded {
                                batch.release_guard(range);
                                releases.push(range);
                            }
                            Ok(())
                        }
                    } else {
                        Ok(())
                    }
                }
                4 => w.settle(&mut batch, &waiting, &releases).map(|made| {
                    settled.extend(made.into_iter().zip(waiting.drain(..)).map(|((tag, id), (_, range, guarded))| (tag, id, range, guarded)));
                    releases.clear();
                }),
                _ => w.step(&mut r).map(|_| ()),
            };
            if let Err(e) = done {
                panic!("batch conformance: seed {seed:#x} step {step}: {e}\nrerun: XUMA_CONFORMANCE_SEED={seed:#x} cargo test --release -p umem --test conformance batched");
            }
            // (A copy the generated steps unregistered is not one of ours.)
            settled.retain(|c| w.objects.contains_key(&c.1));
        }
        let s = batch.stats();
        assert!(s.settles > 100 && s.arms <= s.settles && s.cancelled > 100 && s.registered > 1000, "{s:?}");
        w.advance(World::stream()).unwrap();
    }
}

/// D9: a write through one view of a page while another view of it is hidden for a moment (the
/// title unmaps and maps the same page again, between two positions of the owner) reaches the
/// object made from the page through the hidden view: a write is a write of the page.
#[test]
fn a_write_reaches_the_object_at_a_view_hidden_and_shown_again() {
    STREAM.with(|s| s.set(0));
    let mut w = World::new(Ledger::new());
    w.title(&Op::Allocate(vec![Backing::Pool(0)])).unwrap();
    let n = w.pair.numbers()[0];
    w.title(&Op::Map(A, vec![n])).unwrap();
    w.title(&Op::Map(A + 4 * PAGE, vec![n])).unwrap();
    w.advance(0).unwrap();
    let o = w.register(Kind::TextureCopy, &[(A + 0x100, 0x400)]).unwrap();
    STREAM.with(|s| s.set(3));
    w.title(&Op::Unmap(A, PAGE)).unwrap();
    w.title_wrote(A + 4 * PAGE + 0x200, 0x10);
    w.title(&Op::Map(A, vec![n])).unwrap();
    w.advance(3).unwrap();
    assert!(w.reg.is_valid(o) && w.reg.content_version(o) == Some(1));
}
