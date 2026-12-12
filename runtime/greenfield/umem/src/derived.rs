//! Derived objects (docs/xuma/memory-interfaces.md 4, contract C0; stage M4 of the memory redesign):
//! every object made from title pages that outlives one command (an image bound in place, a texture
//! copy and its write-back, a buffer view or descriptor record naming title memory, an exact-home
//! copy, an RT structure and the geometry it is built from) is registered here with the pages it was
//! made from, and learns from here, and only from here, that those pages changed.
//!
//! * [`register`] snapshots each page's `(number, gen)` from the ledger.
//! * The registry is the one consumer of the ledger's transition stream (`watch_transitions`,
//!   `take_transitions`). An object stands for what its **addresses** show (C1, C5: the mapping
//!   address -> page). It is invalid when, after the transitions applied together, one of its
//!   addresses shows another page than at its registration, nothing any more, something where it
//!   showed nothing, or a page the title freed. Not when the same page is shown again at the same
//!   address (unmapped and mapped again between two of the owner's positions), and not when the
//!   page gains or loses a view at another address: neither changes what the object is made from.
//!   (Until 2026-12-06 a page shown elsewhere invalidated the objects over it, for the title's
//!   page recycler. The title aliases pages every frame, queue-ordered page-mapping copies
//!   included, so images in place were dropped and declined in a loop: vk149.)
//! * Positions. A transition carries the title's stream position (`Transition::stream`: the number
//!   of events the title had sent to the renderer at the change; events are numbered from 0, so
//!   the events sent before a change at `S` are `0..S` and the first one after it is number `S`).
//!   The owner tells which event it is about to handle ([`advance`]): a transition at `S` is
//!   applied once that event's number is `S` or more, so an object is valid for the work of the
//!   events below `S` and invalid for the work of event `S` and later ones. Until it is applied a transition is *pending*; [`pending_over`] tells an owner that
//!   resolves an address now (the CPU's view, already changed) that the pages there are not those of
//!   its position.
//! * [`take_invalidated`] gives the owner the objects that became invalid, with the `seq` and stream
//!   position; [`unregister`] ends an object.
//! * Rule 32 (never silent): the use of an object after its invalidation ([`check_use`]), a
//!   registration over pages nobody knows.
//!
//! Lock order: the registry's lock, then umem's state lock where a question needs the mapping book
//! too (`Memory::in_place`), then the ledger's (never the reverse; neither umem's mapping code nor
//! the ledger calls here). Nothing here calls Vulkan or the OS.
//!
//! Adapters, to be replaced by the ledger's owner (M1/M2; listed in docs/xuma/memory-derived.md):
//! * [`apply_pending`]: the changes of a queue-ordered page-mapping copy are applied when the copy
//!   is done, whatever their stamp.

use crate::ledger::{self, Ledger, PAGE};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;

/// The name of one registered object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DerivedId(u64);

/// What an object is (reports, error texts).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// An image bound in place over title memory.
    InPlaceImage,
    /// A texture of ours filled from title memory (arena or own memory).
    TextureCopy,
    /// The write-back of a GPU-written texture copy into title memory.
    WriteBack,
    /// A buffer view or descriptor record that keeps a resolution of title memory.
    BufferView,
    /// An exact-home copy of an unaligned buffer view.
    ExactHome,
    /// An RT structure, by the title memory its console structure lives in.
    RtStructure,
    /// The geometry (vertices, indices, instances) an RT build reads.
    RtInput,
    /// A card-side copy of a title page (cardcopy.rs), by the addresses that show the page.
    CardCopy,
    /// A page of a replica of title memory at its own address (ARCHITECTURE.md 13.2; vkback
    /// derived/replica.rs, its memory replica.rs).
    Replica,
    /// A texture the renderer's GPU work writes (render target, depth, unordered access), by the
    /// title memory it stands for: the image, not the page, holds what that work wrote.
    GpuImage,
}

const KINDS: [Kind; 10] = [Kind::InPlaceImage, Kind::TextureCopy, Kind::WriteBack, Kind::BufferView, Kind::ExactHome, Kind::RtStructure, Kind::RtInput, Kind::CardCopy, Kind::Replica, Kind::GpuImage];

impl Kind {
    fn index(self) -> usize {
        KINDS.iter().position(|k| *k == self).expect("listed")
    }
}

/// One object became invalid: at which transition, and at which position of the title's stream
/// (0: a change without a position, in the past of every event).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Invalidation {
    pub id: DerivedId,
    pub kind: Kind,
    pub seq: u64,
    pub stream: u64,
    pub cause: Cause,
    /// `Cause::Content` only: the exact writes of the batch cover every byte the object was made
    /// from (a fill from title memory then takes nothing but written bytes). False for a write of
    /// part of it, and for every other cause.
    pub whole: bool,
    /// A content cause: the first reported range of the batch that touched the object (address at
    /// one of the object's own views, length). (0, 0) otherwise.
    pub at: (u64, u64),
    /// A content cause: every write of the batch that touched the object, by any writer (the
    /// title's exact writes, the guards' blocks, our GPU's), at the object's own addresses,
    /// clipped to the bytes it was made from and merged per writer (a refill of those bytes only;
    /// a guard block, `Writer::TitlePage`, says a store may be somewhere in it, not that the bytes
    /// changed), in address order. Empty for `Cause::Mapping`.
    pub ranges: Vec<(u64, u64, Writer)>,
}

/// Who wrote title memory (contract C8.2; docs/xuma/one-write-path.md section 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writer {
    /// The title's side, byte for byte: DirectStorage, a kernel read, an HLE copy, a store of the
    /// title's own GPU programs into title memory (C9.5, the translator's writer sets).
    Title,
    /// The title's CPU as the page guards see it: a store somewhere in the range (the guards'
    /// block), not necessarily in the bytes of every object the range overlaps.
    TitlePage,
    /// The renderer's own GPU work, into title memory (a buffer copy, a label, a read-back, a
    /// write-back).
    Gpu,
}

/// Why an owner is told about one of its objects (contract C8, docs/xuma/CONTRACTS.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cause {
    /// **Identity**: one of its addresses shows something else. The object is invalid: its owner
    /// drops it (and makes it again over what the address shows, when it is needed).
    Mapping,
    /// **Content**: bytes it was made from were written (same pages, same addresses). The object
    /// stays registered and valid as an identity; what it holds is an older version, and its owner
    /// brings it up to date (a copy is filled again; an image in place is the bytes and has
    /// nothing to do). Told once per batch of changes, whatever the number of writes.
    Content,
    /// **Content written by the renderer's own GPU work** into title memory (a buffer copy, a
    /// label, a read-back, a write-back), and by nothing else in the batch. For a copy the title
    /// only reads it is a write like any other. For a copy **the GPU writes** it is not newer than
    /// the copy: the GPU copy is the authority for GPU-written content (C8.7), and title memory
    /// holds at best what a write-back put there.
    GpuContent,
    /// **Content, by page**: the page guards saw a CPU store in a block that overlaps the object,
    /// and no exact writer wrote it in the batch. The store may be in a neighbour's bytes. An
    /// owner whose copy title memory is the authority for fills it again; one whose copy holds
    /// GPU writes that are not in title memory cannot merge a store it does not know the bytes of
    /// (rule 32, docs/xuma/one-write-path.md section 4).
    PageContent,
}

/// What an address showed when an object was registered over it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    /// A page of the ledger: its number and generation, its birth (the page's identity: numbers
    /// and backings are given to later pages, a birth never is) and its backing.
    Page { number: u64, gen: u32, born: u64, backing: ledger::Backing },
    /// Nothing anybody knows (a rule-32 error at registration).
    Unknown,
}

struct Object {
    kind: Kind,
    /// The title bytes it was made from (C8: a write is matched by bytes, not by page), and how
    /// many batches of writes it was told of (its content version, counted from its registration).
    ranges: Vec<(u64, u64)>,
    content: u64,
    /// Page-aligned title addresses and what each showed.
    pages: Vec<(u64, Seen)>,
    invalid: Option<(u64, u64)>,
    /// Page transitions applied on the physical pages it showed (`views_versions`): what
    /// `other_addresses_at_position` answers for it changes only with this count.
    views: u64,
}

/// A change not yet reached by the owner's position.
#[derive(Clone, Copy, Debug)]
struct Pending {
    seq: u64,
    stream: u64,
    addr: u64,
    len: u64,
    /// The page the change names (`None`: a write).
    page: Option<PageChange>,
    /// A write (contract C8): content, not identity. Of the bytes `[addr, addr + len)` of the
    /// page born `born` (`addr`: the offset in the page), or, `born` 0, of the title addresses
    /// `[addr, addr + len)` where no page was shown.
    content: bool,
    born: u64,
    /// A write: the object that is not told (the writer's own, which holds what it wrote); 0: none.
    except: u64,
    /// A write: who made it.
    by: Writer,
    /// A transition stamped below one taken in before it (a queue-ordered change, stamped with
    /// its own event: `ledger::stamped_at`).
    early: bool,
}

/// A transition of the ledger, as a pending change keeps it.
#[derive(Clone, Copy, Debug)]
struct PageChange {
    number: u64,
    gen: u32,
    born: u64,
    backing: ledger::Backing,
    kind: ledger::TransitionKind,
}

/// Counters, since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub registered: [u64; 10],
    pub invalidated: [u64; 10],
    pub transitions: u64,
    /// Registrations made while a change over their pages was pending.
    pub registered_behind: u64,
    /// Registrations over pages nobody knows (each a rule-32 error).
    pub unknown_registrations: u64,
    /// Writes of title bytes applied (C8; one per page and view), and the ranges the guards
    /// reported by page.
    pub content_changes: u64,
    pub page_reports: u64,
}

#[derive(Default)]
pub struct Registry {
    next: u64,
    objects: HashMap<u64, Object>,
    by_addr: HashMap<u64, Vec<u64>>,
    /// The objects by the physical pages (births) they showed at registration (`Object::views`).
    by_page: HashMap<u64, Vec<u64>>,
    pending: VecDeque<Pending>,
    /// The pending transitions by address and by page (birth), each in order: what an address or
    /// a page was at the owner's position is asked for every page of every registration and
    /// write, and a scan of all the pending changes made each of them cost the title's lead
    /// (thousands of transitions while it streams).
    pending_at: HashMap<u64, VecDeque<PageChange>>,
    pending_of: HashMap<u64, VecDeque<(u64, ledger::TransitionKind)>>,
    /// The highest stream position of the transitions taken in, and how many pending ones are
    /// stamped below one taken in before them (`Pending::early`).
    newest: u64,
    early: usize,
    /// Reported writes not yet reached by the owner's position, apart from the transitions: a
    /// write is applied as soon as the position reaches its own stream position, whatever
    /// transition, stamped later, was recorded before it (audit P1-1: in one FIFO a write at event
    /// 101 waited behind a transition at event 150).
    writes: Vec<Pending>,
    /// The owner's position (the number of the event it handles): every change whose stream
    /// position is not above it is applied.
    position: u64,
    out: Vec<Invalidation>,
    stats: Stats,
    /// Page transitions applied at the owner's position: what the views of a page were at the
    /// position changes only with it (`other_addresses_at_position`).
    views_epoch: u64,
}

/// The per-key queues of the pending transitions: the first of a key leaves.
trait PendingIndex {
    fn pop(&mut self, key: u64);
}

impl<T> PendingIndex for HashMap<u64, VecDeque<T>> {
    fn pop(&mut self, key: u64) {
        if let Some(q) = self.get_mut(&key) {
            q.pop_front();
            if q.is_empty() {
                self.remove(&key);
            }
        }
    }
}

fn pages_of(ranges: &[(u64, u64)]) -> impl Iterator<Item = u64> + '_ {
    ranges.iter().filter(|r| r.1 > 0).flat_map(|&(addr, len)| {
        let first = addr & !(PAGE - 1);
        let last = (addr + len - 1) & !(PAGE - 1);
        (first..=last).step_by(PAGE as usize)
    })
}

fn unlink(map: &mut HashMap<u64, Vec<u64>>, key: u64, id: u64) {
    if let Some(v) = map.get_mut(&key) {
        v.retain(|x| *x != id);
        if v.is_empty() {
            map.remove(&key);
        }
    }
}

/// The parts of `writes` (address, length) inside `ranges`, sorted and merged.
fn clip_merge(ranges: &[(u64, u64)], writes: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = Vec::new();
    for &(a, n) in writes {
        for &(r, rn) in ranges {
            let (from, to) = (a.max(r), (a + n).min(r + rn));
            if from < to {
                v.push((from, to));
            }
        }
    }
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (from, to) in v {
        match out.last_mut() {
            Some(last) if from <= last.0 + last.1 => last.1 = last.1.max(to - last.0),
            _ => out.push((from, to - from)),
        }
    }
    out
}

/// Whether the union of `writes` (address, length) holds every byte of `ranges`.
fn covered(ranges: &[(u64, u64)], writes: impl Iterator<Item = (u64, u64)>) -> bool {
    let mut w: Vec<(u64, u64)> = writes.filter(|w| w.1 > 0).map(|(a, n)| (a, a + n)).collect();
    w.sort_unstable();
    ranges.iter().all(|&(start, len)| {
        let mut at = start;
        for &(from, to) in &w {
            if from > at {
                break;
            }
            at = at.max(to);
        }
        at >= start + len
    })
}

impl Registry {
    pub fn new() -> Registry {
        Registry::default()
    }

    /// The ledger's transitions since the last call join the pending changes.
    fn drain(&mut self, ledger: &mut Ledger) {
        for t in ledger.take_transitions() {
            self.stats.transitions += 1;
            if t.kind == ledger::TransitionKind::Shown {
                crate::texpath::page_shown(t.addr);
            }
            self.take_in(&t);
        }
    }

    /// One transition joins the pending changes (and their indexes).
    fn take_in(&mut self, t: &ledger::Transition) {
        let change = PageChange { number: t.number, gen: t.gen, born: t.born, backing: t.backing, kind: t.kind };
        self.pending_at.entry(t.addr).or_default().push_back(change);
        self.pending_of.entry(t.born).or_default().push_back((t.addr, t.kind));
        let early = t.stream < self.newest;
        self.newest = self.newest.max(t.stream);
        self.early += usize::from(early);
        self.pending.push_back(Pending { seq: t.seq, stream: t.stream, addr: t.addr, len: PAGE, page: Some(change), content: false, born: 0, except: 0, by: Writer::Title, early });
    }

    /// The first pending change leaves (it is the first of its address and of its page too).
    fn pop_pending(&mut self) -> Option<Pending> {
        let p = self.pending.pop_front()?;
        self.left(&p);
        Some(p)
    }

    /// A pending transition leaves the indexes (it is the first of its address and of its page).
    fn left(&mut self, p: &Pending) {
        if let Some(c) = p.page {
            self.pending_at.pop(p.addr);
            self.pending_of.pop(c.born);
        }
        self.early -= usize::from(p.early);
    }

    /// What `addr` (page-aligned) showed at the owner's position: the ledger's answer now, undone by
    /// the first pending change at that address.
    fn seen(&self, ledger: &Ledger, addr: u64) -> Seen {
        if let Some(c) = self.pending_at.get(&addr).and_then(|q| q.front()) {
            return match c.kind {
                // Hidden first: the address showed that page, one generation earlier.
                // Freed first (its owner changed, the address still shows it): the same page, one
                // generation earlier.
                ledger::TransitionKind::Hidden | ledger::TransitionKind::Freed => Seen::Page { number: c.number, gen: c.gen.wrapping_sub(1), born: c.born, backing: c.backing },
                // Shown first: nothing of the ledger's was there.
                ledger::TransitionKind::Shown => Seen::Unknown,
            };
        }
        match ledger.shown_at(addr) {
            Some((number, page)) => Seen::Page { number, gen: page.gen, born: page.born, backing: page.backing },
            None => Seen::Unknown,
        }
    }

    /// Registers an object made from `ranges` (title address, length) at the owner's position.
    /// Pages nobody knows are a rule-32 error; the object is registered all the same, so that a
    /// later change there still reaches its owner.
    pub fn register(&mut self, ledger: &mut Ledger, kind: Kind, ranges: &[(u64, u64)]) -> DerivedId {
        self.register_with(ledger, kind, ranges, false)
    }

    /// [`Self::register`] for an object that may cover addresses showing nothing (a partly streamed
    /// texture, a view running past its memory): no error for those; the object is told when
    /// something appears there, as for any other change.
    pub fn register_over_holes(&mut self, ledger: &mut Ledger, kind: Kind, ranges: &[(u64, u64)]) -> DerivedId {
        self.register_with(ledger, kind, ranges, true)
    }

    fn register_with(&mut self, ledger: &mut Ledger, kind: Kind, ranges: &[(u64, u64)], holes: bool) -> DerivedId {
        // Every change before the owner's position is in this object's past.
        self.advance(ledger, self.position);
        self.next += 1;
        let id = self.next;
        // (Each page once, in the order the ranges name them: the first is the object's own,
        // `other_addresses_at_position`. A set, not a scan of the list: RT inputs name thousands
        // of pages, and the scan made a registration quadratic, 1.8 ms per call at the boat.)
        let mut pages: Vec<(u64, Seen)> = Vec::new();
        let mut taken: HashSet<u64> = HashSet::new();
        for addr in pages_of(ranges) {
            if !taken.insert(addr) {
                continue;
            }
            pages.push((addr, self.seen(ledger, addr)));
        }
        let unknown: Vec<u64> = pages.iter().filter(|p| p.1 == Seen::Unknown).map(|p| p.0).collect();
        if !unknown.is_empty() && !holes {
            self.stats.unknown_registrations += 1;
            crate::loud::fail("derived: an object registered over title pages nobody knows", || {
                // Each with what the ledger shows there now: a page shown after the owner's position
                // (the title mapped it after the event being handled) or nothing at all.
                let shown: Vec<String> = unknown.iter().take(8).map(|a| match ledger.shown_at(*a) {
                    Some((n, _)) => format!("{a:#x} (page {n:#x} shown after the position)"),
                    None => format!("{a:#x} (no page)"),
                }).collect();
                format!("{kind:?} over {ranges:x?} at position {}: {} of {} pages show nothing in the ledger at the position: {}{}", self.position, unknown.len(), pages.len(), shown.join(" "), if unknown.len() > 8 { " ..." } else { "" })
            });
        }
        if pages.iter().any(|(a, _)| self.pending_at.contains_key(a)) {
            self.stats.registered_behind += 1;
        }
        for &(addr, seen) in &pages {
            self.by_addr.entry(addr).or_default().push(id);
            if let Seen::Page { born, .. } = seen {
                self.by_page.entry(born).or_default().push(id);
            }
        }
        self.stats.registered[kind.index()] += 1;
        self.objects.insert(id, Object { kind, pages, ranges: ranges.iter().copied().filter(|r| r.1 > 0).collect(), content: 0, invalid: None, views: 0 });
        DerivedId(id)
    }

    /// Whether a change over `ranges` (their addresses, or the pages they show now at any address)
    /// is pending: the pages the ledger shows there now are not those of the owner's position.
    pub fn pending_over(&mut self, ledger: &mut Ledger, ranges: &[(u64, u64)]) -> bool {
        self.advance(ledger, self.position);
        if self.pending.is_empty() {
            return false;
        }
        pages_of(ranges).any(|a| self.pending_at.contains_key(&a))
    }

    /// What each page of `ranges` showed at the owner's position: its address and the backing of
    /// the page there (`None`: nothing the ledger knows). The identity an object made of those
    /// pages is checked against (`Memory::in_place`).
    pub fn backings_at_position(&mut self, ledger: &mut Ledger, ranges: &[(u64, u64)]) -> Vec<(u64, Option<ledger::Backing>)> {
        self.advance(ledger, self.position);
        pages_of(ranges)
            // (The backing the transition named: the page may have left the ledger since, and
            // its number may be another page's. Conformance D8.)
            .map(|a| match self.seen(ledger, a) {
                Seen::Page { backing, .. } => (a, Some(backing)),
                Seen::Unknown => (a, None),
            })
            .collect()
    }

    /// The owner is about to handle event number `position` of the title's stream: every change made
    /// before that event was sent (stream position `<= position`) is applied, in order. A position
    /// never goes back: a smaller one applies what is before the position reached so far.
    pub fn advance(&mut self, ledger: &mut Ledger, position: u64) {
        self.drain(ledger);
        self.position = self.position.max(position);
        // In order: a change waits behind an earlier one that is not reached yet (positions never
        // decrease along the stream; one without a position, 0, goes with its predecessors).
        let mut batch = Vec::new();
        while self.pending.front().is_some_and(|p| p.stream <= self.position) {
            batch.extend(self.pop_pending());
        }
        // Changes stamped below earlier ones (queue-ordered: they belong to their own event):
        // each goes as soon as the position reached it, unless an earlier change of its address
        // or of its page still waits (what an address shows and where a page is shown change in
        // the order the changes were made).
        if self.early > 0 {
            let (mut addrs, mut pages): (HashSet<u64>, HashSet<u64>) = (HashSet::new(), HashSet::new());
            let mut kept = VecDeque::with_capacity(self.pending.len());
            for p in std::mem::take(&mut self.pending) {
                let born = p.page.map_or(0, |c| c.born);
                if p.stream <= self.position && !addrs.contains(&p.addr) && !pages.contains(&born) {
                    self.left(&p);
                    batch.push(p);
                } else {
                    addrs.insert(p.addr);
                    pages.insert(born);
                    kept.push_back(p);
                }
            }
            self.pending = kept;
        }
        // Every reported write the position reached, wherever it stands among the transitions.
        let position = self.position;
        let (due, later): (Vec<Pending>, Vec<Pending>) = std::mem::take(&mut self.writes).into_iter().partition(|w| w.stream <= position);
        self.writes = later;
        batch.extend(due);
        self.apply(&batch);
    }

    /// ADAPTER (module note): every change recorded so far is applied whatever its position. For
    /// the changes of a queue-ordered page-mapping copy, which the ledger stamps with the events
    /// sent when the copy is applied, not with the copy's own event: the work held behind the copy
    /// is recorded right after it and must see them. Goes when those transitions carry the copy's
    /// position.
    pub fn apply_pending(&mut self, ledger: &mut Ledger) {
        self.drain(ledger);
        let mut batch: Vec<Pending> = Vec::with_capacity(self.pending.len());
        while let Some(p) = self.pop_pending() {
            batch.push(p);
        }
        let position = self.position;
        let (due, later): (Vec<Pending>, Vec<Pending>) = std::mem::take(&mut self.writes).into_iter().partition(|w| w.stream <= position);
        self.writes = later;
        batch.extend(due);
        self.apply(&batch);
    }

    /// The changes of `batch` took effect together, as far as the owner is concerned (they all lie
    /// before its position): an object is invalid if one of its addresses does not show afterwards
    /// what it showed at the object's registration (module note).
    fn apply(&mut self, batch: &[Pending]) {
        if batch.is_empty() {
            return;
        }
        // Per address touched: the page it shows after the batch (`None`: nothing) and the last
        // change there. The pages the title freed in the batch: an address that still shows one,
        // or shows it again, shows a page whose owner changed (conformance D3: only the last
        // change of an address was looked at, so a freed page hidden and shown again at its
        // address read as unchanged).
        let mut after: HashMap<u64, (Option<u64>, u64, u64)> = HashMap::new();
        let mut freed: HashSet<u64> = HashSet::new();
        let mut gone: Vec<(u64, u64, u64)> = Vec::new();
        // Per object written: the first write that touched it and the strongest writer.
        // and the exact title writes, at the object's own addresses.
        #[allow(clippy::type_complexity)]
        let mut written: HashMap<u64, (u64, u64, (u64, u64), Writer, Vec<(u64, u64)>, Vec<(u64, u64, Writer)>)> = HashMap::new();
        let strength = |w: Writer| match w {
            Writer::Gpu => 0,
            Writer::TitlePage => 1,
            Writer::Title => 2,
        };
        for p in batch {
            if p.content {
                self.stats.content_changes += 1;
                // The objects made from the written bytes: by the page (whatever address the
                // writer used, whatever addresses show the page now), or by the address where
                // no page was. Each with the written bytes at its own address.
                let ids = if p.born != 0 { self.by_page.get(&p.born) } else { self.by_addr.get(&(p.addr & !(PAGE - 1))) };
                for id in ids.into_iter().flatten() {
                    let Some(o) = self.objects.get(id).filter(|_| *id != p.except) else { continue };
                    for &(page, seen) in &o.pages {
                        let at = match seen {
                            Seen::Page { born, .. } if p.born != 0 && born == p.born => page + p.addr,
                            Seen::Unknown if p.born == 0 && page == p.addr & !(PAGE - 1) => p.addr,
                            _ => continue,
                        };
                        if !o.ranges.iter().any(|r| r.0 < at + p.len && at < r.0 + r.1) {
                            continue;
                        }
                        let w = written.entry(*id).or_insert((p.seq, p.stream, (at, p.len), p.by, Vec::new(), Vec::new()));
                        if (p.seq, p.stream) < (w.0, w.1) {
                            (w.0, w.1, w.2) = (p.seq, p.stream, (at, p.len));
                        }
                        if strength(p.by) > strength(w.3) {
                            w.3 = p.by;
                        }
                        if p.by == Writer::Title {
                            w.4.push((at, p.len));
                        }
                        w.5.push((at, p.len, p.by));
                    }
                }
                continue;
            }
            if let Some(c) = p.page {
                self.views_epoch += 1;
                for id in self.by_page.get(&c.born).into_iter().flatten() {
                    if let Some(o) = self.objects.get_mut(id) {
                        o.views += 1;
                    }
                }
                let now = match c.kind {
                    ledger::TransitionKind::Shown => Some(c.born),
                    ledger::TransitionKind::Hidden => None,
                    ledger::TransitionKind::Freed => {
                        freed.insert(c.born);
                        Some(c.born)
                    }
                };
                after.insert(p.addr, (now, p.seq, p.stream));
            }
        }
        for (addr, (now, seq, stream)) in after {
            let Some(ids) = self.by_addr.get(&addr) else { continue };
            for &id in ids {
                let Some((seen, kind)) = self.objects.get(&id).and_then(|o| o.pages.iter().find(|p| p.0 == addr).map(|p| (p.1, o.kind))) else { continue };
                let changed = match (seen, now) {
                    (Seen::Page { born, .. }, Some(b)) => b != born || freed.contains(&b),
                    (Seen::Page { .. }, None) => true,
                    // An RT structure is registered over the size bound of its console structure, past
                    // the bytes the title backs: a page appearing in such a hole is not its memory
                    // changing (audit P1-9: static bottom levels were forgotten for good, never built
                    // again). Its own pages still change it as any page does.
                    (Seen::Unknown, Some(_)) => kind != Kind::RtStructure,
                    (Seen::Unknown, None) => false,
                };
                if changed {
                    gone.push((seq, stream, id));
                }
            }
        }
        // Content: each object once per batch, at the first write that touched it; not for one that
        // is (or becomes) invalid, whose owner drops it anyway.
        let going: HashSet<u64> = gone.iter().map(|g| g.2).collect();
        #[allow(clippy::type_complexity)]
        let mut told: Vec<(u64, u64, u64, (u64, u64), Writer, Vec<(u64, u64)>, Vec<(u64, u64, Writer)>)> = written.into_iter().filter(|(id, _)| !going.contains(id)).map(|(id, w)| (w.0, w.1, id, w.2, w.3, w.4, w.5)).collect();
        told.sort_unstable_by_key(|w| (w.0, w.1, w.2));
        for (seq, stream, id, at, by, exact, all) in told {
            let Some(o) = self.objects.get_mut(&id) else { continue };
            if o.invalid.is_none() {
                o.content += 1;
                // The strongest report decides: an exact write by the title's side, then a store
                // the guards saw somewhere in the block, then the renderer's own GPU write.
                let cause = match by {
                    Writer::Title => Cause::Content,
                    Writer::TitlePage => Cause::PageContent,
                    Writer::Gpu => Cause::GpuContent,
                };
                let whole = cause == Cause::Content && covered(&o.ranges, exact.into_iter());
                let mut ranges: Vec<(u64, u64, Writer)> = Vec::new();
                for by in [Writer::Title, Writer::TitlePage, Writer::Gpu] {
                    let mine: Vec<(u64, u64)> = all.iter().filter(|w| w.2 == by).map(|w| (w.0, w.1)).collect();
                    ranges.extend(clip_merge(&o.ranges, &mine).into_iter().map(|(a, n)| (a, n, by)));
                }
                ranges.sort_unstable_by_key(|r| (r.0, r.1));
                self.out.push(Invalidation { id: DerivedId(id), kind: o.kind, seq, stream, cause, whole, at, ranges });
            }
        }
        // In the order of the transitions (an object goes at the first one that changed it).
        gone.sort_unstable();
        for (seq, stream, id) in gone {
            let Some(o) = self.objects.get_mut(&id) else { continue };
            if o.invalid.is_none() {
                o.invalid = Some((seq, stream));
                self.stats.invalidated[o.kind.index()] += 1;
                self.out.push(Invalidation { id: DerivedId(id), kind: o.kind, seq, stream, cause: Cause::Mapping, whole: false, at: (0, 0), ranges: Vec::new() });
            }
        }
    }

    /// The objects that became invalid since the last call, in the order of their transitions.
    pub fn take_invalidated(&mut self) -> Vec<Invalidation> {
        std::mem::take(&mut self.out)
    }

    /// The owner dropped the object. Unknown ids are our own bookkeeping broken (rule 32c).
    pub fn unregister(&mut self, id: DerivedId) {
        let Some(o) = self.objects.remove(&id.0) else {
            crate::loud::invariant("derived: unregister of an object that is not registered", || format!("{id:?}"));
            return;
        };
        for (addr, seen) in o.pages {
            unlink(&mut self.by_addr, addr, id.0);
            if let Seen::Page { born, .. } = seen {
                unlink(&mut self.by_page, born, id.0);
            }
        }
        self.out.retain(|i| i.id != id);
    }

    /// Whether the object may be used by the work at the owner's position. Using one whose pages
    /// changed is a rule-32 error (`what` names the use).
    pub fn check_use(&self, id: DerivedId, what: &str) -> bool {
        match self.objects.get(&id.0) {
            Some(Object { invalid: None, .. }) => true,
            Some(o) => {
                let (seq, stream) = o.invalid.expect("matched");
                crate::loud::fail("derived: use of an object after its title pages changed", || format!("{:?} {id:?} used by {what}: invalid since transition {seq} (stream {stream}), owner position {}; first page {:x?}", o.kind, self.position, o.pages.first()));
                false
            }
            None => {
                crate::loud::invariant("derived: use of an object that is not registered", || format!("{id:?} used by {what}"));
                false
            }
        }
    }

    /// Whether the object is registered and valid, without any error (owners' own queries).
    pub fn is_valid(&self, id: DerivedId) -> bool {
        self.objects.get(&id.0).is_some_and(|o| o.invalid.is_none())
    }

    /// Bytes of title memory were written (contract C8: every writer says so: DirectStorage, the
    /// kernel, the CPU as far as the guards see it, the GPU's write-backs): `[addr, addr + len)`,
    /// at stream position `stream`, by a writer **on the title's side that reports at the write**:
    /// the address is resolved with what the ledger shows now. Reaches the objects made from those
    /// bytes **through any address that shows the same pages**: the ledger gives each page's
    /// views. `seq` orders it among the transitions.
    pub fn wrote(&mut self, ledger: &Ledger, addr: u64, len: u64, stream: u64) {
        self.wrote_by(ledger, addr, len, stream, None, Writer::Title, false)
    }

    /// [`Self::wrote`] reported **by the owner, for the event at its position** (the renderer's
    /// own writes into title memory, and the page guards' notes that travel in the event stream):
    /// the address is resolved with what it showed at the owner's position, not with what the
    /// title made it show since (audit P1-5c: resolved with the ledger as it is now, a write
    /// through A noted before the title unmapped A missed the page's other views). `except`: the
    /// writer if it is itself a derived object (a GPU-written copy written back into its title
    /// memory holds those bytes already and is not told).
    pub fn wrote_at(&mut self, ledger: &mut Ledger, addr: u64, len: u64, stream: u64, except: Option<DerivedId>, by: Writer) {
        self.drain(ledger);
        self.wrote_by(ledger, addr, len, stream, except, by, true)
    }

    /// The addresses that showed the page `number` born `born` at the owner's position: the
    /// ledger's views now (none if the page left, or if the number is another page's), with the
    /// changes still pending undone (a view hidden since is one; a view shown since is not).
    fn views_at_position(&self, ledger: &Ledger, number: u64, born: u64) -> Vec<u64> {
        let mut views: Vec<u64> = ledger.page(number).filter(|p| p.born == born).map(|p| p.views.clone()).unwrap_or_default();
        // The pending changes of the page, latest first: each one undone in turn.
        for &(addr, kind) in self.pending_of.get(&born).into_iter().flatten().rev() {
            match kind {
                ledger::TransitionKind::Hidden => {
                    if !views.contains(&addr) {
                        views.push(addr);
                    }
                }
                ledger::TransitionKind::Shown => views.retain(|v| *v != addr),
                ledger::TransitionKind::Freed => {}
            }
        }
        views
    }

    /// The birth of the page that had `number` at the owner's position: the ledger's page now,
    /// or the page a pending change names by that number (it left since).
    fn born_at_position(&self, ledger: &Ledger, number: u64) -> Option<u64> {
        // (The first pending change that names the number: the page that had it at the position.)
        self.pending.iter().find_map(|p| p.page.filter(|c| c.number == number).map(|c| c.born)).or_else(|| ledger.page(number).map(|p| p.born))
    }

    #[allow(clippy::too_many_arguments)]
    fn wrote_by(&mut self, ledger: &Ledger, addr: u64, len: u64, stream: u64, except: Option<DerivedId>, by: Writer, at_position: bool) {
        if len == 0 {
            return;
        }
        self.stats.page_reports += u64::from(by == Writer::TitlePage);
        let except = except.map_or(0, |e| e.0);
        let seq = ledger.seq();
        let mut at = addr;
        while at < addr + len {
            let page = at & !(PAGE - 1);
            let n = (page + PAGE - at).min(addr + len - at);
            // The page written: the one the address showed (at the owner's position, or now).
            // Its objects are found by the page when the write is applied, whatever addresses
            // show it then or showed it at the report (conformance D9: the write was expanded
            // to the views of the report's time, so an object at a view hidden then and shown
            // again before the owner's next position was never told). Where no page is: by this
            // address (objects registered over holes).
            let born = if at_position {
                match self.seen(ledger, page) {
                    Seen::Page { born, .. } => born,
                    Seen::Unknown => 0,
                }
            } else {
                ledger.shown_at(at).map_or(0, |(_, p)| p.born)
            };
            self.writes.push(Pending { seq, stream, addr: if born != 0 { at - page } else { at }, len: n, page: None, content: true, born, except, by, early: false });
            at += n;
        }
    }

    /// The same for a write into physical pages named by number (a DirectStorage page list):
    /// bytes `[offset, offset + len)` of the run of pages `numbers`. A page the ledger does not
    /// know is a write that reaches nobody: counted in the return value (the caller says it aloud).
    pub fn wrote_pages(&mut self, ledger: &Ledger, numbers: &[u64], offset: u64, len: u64, stream: u64) -> u64 {
        let seq = ledger.seq();
        let (except, by) = (0, Writer::Title);
        let (mut at, end) = (offset, offset + len);
        let mut unknown = 0;
        while at < end {
            let (i, within) = ((at / PAGE) as usize, at % PAGE);
            let n = (PAGE - within).min(end - at);
            match numbers.get(i).and_then(|&number| ledger.page(number)) {
                Some(p) => self.writes.push(Pending { seq, stream, addr: within, len: n, page: None, content: true, born: p.born, except, by, early: false }),
                None => unknown += 1,
            }
            at += n;
        }
        unknown
    }

    /// The objects registered over bytes of `[addr, addr + len)` (through this address).
    pub fn over(&self, addr: u64, len: u64) -> Vec<DerivedId> {
        let mut out: Vec<DerivedId> = Vec::new();
        for a in pages_of(&[(addr, len)]) {
            for id in self.by_addr.get(&a).into_iter().flatten() {
                if !out.contains(&DerivedId(*id)) && self.objects.get(id).is_some_and(|o| o.ranges.iter().any(|r| r.0 < addr + len && addr < r.0 + r.1)) {
                    out.push(DerivedId(*id));
                }
            }
        }
        out
    }

    /// Whether an object is registered over bytes of `[addr, addr + len)` (through this address).
    pub fn any_over(&self, addr: u64, len: u64) -> bool {
        pages_of(&[(addr, len)]).any(|a| self.by_addr.get(&a).into_iter().flatten().any(|id| self.objects.get(id).is_some_and(|o| o.ranges.iter().any(|r| r.0 < addr + len && addr < r.0 + r.1))))
    }

    /// C8 step 3 (pagesync.rs): the copy `owner`, made from `ranges`, is GPU-written from now on.
    /// The pages those addresses showed **at the owner's position** carry its mark in the ledger:
    /// a CPU write into one of them is synchronised first, through any address that shows it.
    /// How many pages were marked (an address that showed nothing marks nothing: no page, no
    /// write).
    pub fn sync_written(&mut self, ledger: &mut Ledger, owner: u64, ranges: &[(u64, u64)]) -> usize {
        self.drain(ledger);
        let numbers: Vec<u64> = pages_of(ranges)
            .filter_map(|a| match self.seen(ledger, a) {
                Seen::Page { number, .. } => Some(number),
                Seen::Unknown => None,
            })
            .collect();
        ledger.sync_written(owner, &numbers);
        numbers.len()
    }

    /// The objects made from bytes of `pages` (number, offset in the page, length), through
    /// **every address that showed the page at the owner's position** (C8 step 3: a CPU write is a
    /// write of the page; the copies it concerns are those made from the page, whatever address
    /// they were registered through and whatever address the writer used). [`Self::over`] answers
    /// through one address only (audit c8-store-audit.md C4: a synchronisation asked through
    /// another view reached no copy).
    pub fn over_pages_at_position(&mut self, ledger: &mut Ledger, pages: &[(u64, u64, u64)]) -> Vec<DerivedId> {
        self.drain(ledger);
        let mut out: Vec<DerivedId> = Vec::new();
        for &(number, offset, len) in pages {
            let Some(born) = self.born_at_position(ledger, number) else { continue };
            for view in self.views_at_position(ledger, number, born) {
                let (from, to) = (view + offset, view + offset + len);
                for id in self.by_addr.get(&view).into_iter().flatten() {
                    if !out.contains(&DerivedId(*id)) && self.objects.get(id).is_some_and(|o| o.invalid.is_none() && o.ranges.iter().any(|r| r.0 < to && from < r.0 + r.1)) {
                        out.push(DerivedId(*id));
                    }
                }
            }
        }
        out
    }

    /// The valid objects made from bytes of title range `[addr, addr + len)` **through every
    /// address that showed the same pages at the owner's position**: for each page of the range,
    /// the page it showed then and every view of that page, at the same offset (aliases, partial
    /// overlaps included). Where the range showed nothing: the objects registered through that
    /// address. What one identity of title memory shares with the others (C9.3: a GPU write of
    /// these bytes is not seen by the objects listed here).
    pub fn over_at_position(&mut self, ledger: &mut Ledger, addr: u64, len: u64) -> Vec<DerivedId> {
        self.drain(ledger);
        let mut out: Vec<DerivedId> = Vec::new();
        let end = addr.saturating_add(len);
        let mut push = |reg: &Registry, view: u64, from: u64, to: u64| {
            for id in reg.by_addr.get(&view).into_iter().flatten() {
                if !out.contains(&DerivedId(*id)) && reg.objects.get(id).is_some_and(|o| o.invalid.is_none() && o.ranges.iter().any(|r| r.0 < to && from < r.0 + r.1)) {
                    out.push(DerivedId(*id));
                }
            }
        };
        for page in pages_of(&[(addr, len)]) {
            let (lo, hi) = (addr.max(page) - page, end.min(page + PAGE) - page);
            match self.seen(ledger, page) {
                Seen::Page { number, born, .. } => {
                    for view in self.views_at_position(ledger, number, born) {
                        push(self, view, view + lo, view + hi);
                    }
                }
                Seen::Unknown => push(self, page, page + lo, page + hi),
            }
        }
        out
    }

    /// Changes when the views at the owner's position may have changed (a page transition applied):
    /// what `other_addresses_at_position` answered stands while it is the same.
    pub fn views_epoch(&self) -> u64 {
        self.views_epoch
    }

    /// Per object, the page transitions applied on the physical pages it showed, at the owner's
    /// position (`None`: not registered): its `other_addresses_at_position` changes only when
    /// this count does, whatever happens on other pages.
    pub fn views_versions(&mut self, ledger: &mut Ledger, ids: &[DerivedId]) -> Vec<Option<u64>> {
        self.drain(ledger);
        ids.iter().map(|id| self.objects.get(&id.0).map(|o| o.views)).collect()
    }

    /// The other addresses at which object `id` was seen whole at the owner's position (RT audit
    /// 4.4: a structure is named by any address that shows its pages): for each address that
    /// showed the page of its first byte, the same offset there, kept when every later page of
    /// the object showed at the same distance too. Its own address is not listed (the caller
    /// has it). Empty for an object invalidated, not registered, or over pages nobody knows.
    pub fn other_addresses_at_position(&mut self, ledger: &mut Ledger, id: DerivedId) -> Vec<u64> {
        self.drain(ledger);
        let Some(o) = self.objects.get(&id.0).filter(|o| o.invalid.is_none()) else { return vec![] };
        let (Some(&(addr, _)), Some(&(first, Seen::Page { number, born, .. }))) = (o.ranges.first(), o.pages.first()) else { return vec![] };
        let mut out = vec![];
        for view in self.views_at_position(ledger, number, born) {
            if view == first {
                continue;
            }
            let whole = o.pages.iter().skip(1).all(|&(page, seen)| match seen {
                Seen::Page { number, born, .. } => page >= first && self.views_at_position(ledger, number, born).contains(&(view + (page - first))),
                Seen::Unknown => false,
            });
            if whole {
                out.push(view + (addr - first));
            }
        }
        out
    }

    /// How many batches of writes object `id` was told of since its registration (its content
    /// version; `None`: not registered).
    pub fn content_version(&self, id: DerivedId) -> Option<u64> {
        self.objects.get(&id.0).map(|o| o.content)
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Objects registered now, and changes pending (transitions and reported writes).
    pub fn len(&self) -> (usize, usize) {
        (self.objects.len(), self.pending.len() + self.writes.len())
    }

    /// The registry's own invariants (tests): both indexes name registered objects and every object
    /// is indexed at each of its pages.
    pub fn check(&self) -> Result<(), String> {
        for (k, ids) in &self.by_addr {
            if ids.is_empty() {
                return Err(format!("empty address entry {k:#x}"));
            }
            if let Some(id) = ids.iter().find(|id| !self.objects.contains_key(id)) {
                return Err(format!("address {k:#x} names object {id}, which is not registered"));
            }
        }
        for (id, o) in &self.objects {
            for &(addr, _) in &o.pages {
                if !self.by_addr.get(&addr).is_some_and(|v| v.contains(id)) {
                    return Err(format!("object {id} not indexed at {addr:#x}"));
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The process's registry (over the process's ledger)
// ---------------------------------------------------------------------------------------------

struct Global {
    registry: Registry,
    watching: bool,
}

static GLOBAL: Mutex<Option<Global>> = Mutex::new(None);
/// Set once a registry exists: writes are reported only then.
static ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn with<R>(f: impl FnOnce(&mut Registry, &mut Ledger) -> R) -> R {
    with_between(|| (), |r, l, _| f(r, l))
}

/// The registry and the ledger, with the caller's own lock taken between the two (module note:
/// umem's state lock, for a question that needs the mapping book as well).
pub(crate) fn with_between<G, R>(between: impl FnOnce() -> G, f: impl FnOnce(&mut Registry, &mut Ledger, &G) -> R) -> R {
    // (Timed when waited for, as the ledger's lock is: `lockwait`.)
    let mut g = crate::lockwait::lock(&GLOBAL).unwrap_or_else(|p| p.into_inner());
    let g = g.get_or_insert_with(|| Global { registry: Registry::new(), watching: false });
    let between = between();
    let mut ledger = ledger::lock();
    if !g.watching {
        // The one consumer of the transition stream (interface 2).
        ledger.watch_transitions();
        g.watching = true;
        ACTIVE.store(true, std::sync::atomic::Ordering::Release);
    }
    f(&mut g.registry, &mut ledger, &between)
}

/// See [`Registry::register`].
pub fn register(kind: Kind, ranges: &[(u64, u64)]) -> DerivedId {
    with(|r, l| r.register(l, kind, ranges))
}

/// See [`Registry::register_over_holes`].
pub fn register_over_holes(kind: Kind, ranges: &[(u64, u64)]) -> DerivedId {
    with(|r, l| r.register_over_holes(l, kind, ranges))
}

/// The owner, at event `position` of the title's stream ([`Registry::advance`]), registers the
/// objects of `what` (kind, the one range each is made from, over holes or not), in order: one
/// round of the registry's and the ledger's locks for all of them. Textures come by the
/// thousand while the title streams (vk309: two lock rounds per texture, 46 us each, 7.5 s of a
/// 111 s scene on the renderer thread).
pub fn register_at(position: u64, what: &[(Kind, (u64, u64), bool)]) -> Vec<DerivedId> {
    with(|r, l| {
        r.advance(l, position);
        what.iter().map(|&(kind, range, holes)| r.register_with(l, kind, &[range], holes)).collect()
    })
}

/// See [`Registry::pending_over`].
pub fn pending_over(ranges: &[(u64, u64)]) -> bool {
    with(|r, l| r.pending_over(l, ranges))
}

/// See [`Registry::advance`].
pub fn advance(position: u64) {
    with(|r, l| r.advance(l, position))
}

/// See [`Registry::apply_pending`].
pub fn apply_pending() {
    with(|r, l| r.apply_pending(l))
}

/// See [`Registry::wrote`]: a writer of title memory reports the bytes it wrote, when they are
/// there. Stamped with the title's stream position now. Nothing is kept while no object exists.
pub fn wrote(addr: u64, len: u64) {
    xuma_debug::watch::note(addr, len, "write", || "by the title's side (published)".into());
    if ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        let stream = ledger::stream_position();
        with(|r, l| r.wrote(l, addr, len, stream));
    }
}

/// See [`Registry::wrote_at`]: a write that belongs to the event at stream position `stream` (the
/// renderer's own writes into title memory, and the guards' notes of the event stream: their
/// position is the event being handled, not the title's position now), by `except` if the writer
/// is a derived object.
pub fn wrote_at(addr: u64, len: u64, stream: u64, except: Option<DerivedId>, by: Writer) {
    xuma_debug::watch::note(addr, len, "write", || format!("{by:?} at stream {stream}"));
    if ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        with(|r, l| r.wrote_at(l, addr, len, stream, except, by));
    }
}

/// [`wrote_at`] for every range of `ranges`, in order, in one round of the locks (the guards'
/// notes of one event: vk314, 370 us an event with a round per range).
pub fn wrote_all_at(ranges: &[(u64, u64)], stream: u64, by: Writer) {
    ranges.iter().filter(|_| xuma_debug::watch::on()).for_each(|&(a, n)| xuma_debug::watch::note(a, n, "write", || format!("{by:?} at stream {stream}")));
    if ACTIVE.load(std::sync::atomic::Ordering::Acquire) && !ranges.is_empty() {
        with(|r, l| {
            r.drain(l);
            for &(addr, len) in ranges {
                r.wrote_by(l, addr, len, stream, None, by, true);
            }
        });
    }
}

/// See [`Registry::over`] (nothing while no registry exists).
pub fn over(addr: u64, len: u64) -> Vec<DerivedId> {
    if !ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return Vec::new();
    }
    with(|r, _| r.over(addr, len))
}

/// See [`Registry::over_at_position`] (nothing while no registry exists).
pub fn over_at_position(addr: u64, len: u64) -> Vec<DerivedId> {
    if !ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return Vec::new();
    }
    with(|r, l| r.over_at_position(l, addr, len))
}

/// See [`Registry::sync_written`]: on the process's registry and ledger.
pub fn sync_written(owner: u64, ranges: &[(u64, u64)]) -> usize {
    with(|r, l| {
        let n = r.sync_written(l, owner, ranges);
        crate::pagesync::changed(l);
        n
    })
}

/// See [`Registry::over_pages_at_position`] (nothing while no registry exists).
pub fn over_pages_at_position(pages: &[crate::pagesync::Owed]) -> Vec<DerivedId> {
    if !ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return Vec::new();
    }
    let pages: Vec<(u64, u64, u64)> = pages.iter().map(|p| (p.number, u64::from(p.offset), u64::from(p.len))).collect();
    with(|r, l| r.over_pages_at_position(l, &pages))
}

/// See [`Registry::any_over`] (false while no registry exists).
pub fn any_over(addr: u64, len: u64) -> bool {
    ACTIVE.load(std::sync::atomic::Ordering::Acquire) && with(|r, _| r.any_over(addr, len))
}

/// See [`Registry::views_epoch`] (0 while no registry exists).
pub fn views_epoch() -> u64 {
    if !ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return 0;
    }
    with(|r, _| r.views_epoch())
}

/// See [`Registry::views_versions`] (empty while no registry exists).
pub fn views_versions(ids: &[DerivedId]) -> Vec<Option<u64>> {
    if !ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return vec![None; ids.len()];
    }
    with(|r, l| r.views_versions(l, ids))
}

/// [`Registry::other_addresses_at_position`] for many objects under one lock: `(index in ids,
/// addresses)` for those seen at other addresses too.
pub fn other_addresses_at_position(ids: &[DerivedId]) -> Vec<(usize, Vec<u64>)> {
    with(|r, l| ids.iter().enumerate().filter_map(|(i, &id)| Some((i, r.other_addresses_at_position(l, id))).filter(|v| !v.1.is_empty())).collect())
}

/// See [`Registry::content_version`].
pub fn content_version(id: DerivedId) -> Option<u64> {
    with(|r, _| r.content_version(id))
}

/// See [`Registry::wrote_pages`].
pub fn wrote_pages(numbers: &[u64], offset: u64, len: u64) {
    if xuma_debug::watch::on() { ledger::lock().views_of_run(numbers, offset, len).into_iter().for_each(|(a, n)| xuma_debug::watch::note(a, n, "write", || format!("by the title's side into pages {numbers:?} at {offset:#x} (published)"))); }
    if ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        let stream = ledger::stream_position();
        let unknown = with(|r, l| r.wrote_pages(l, numbers, offset, len, stream));
        if unknown != 0 {
            // Rule 32 (C8.2): a write that reaches nobody is said aloud.
            crate::loud::fail("derived: a write into physical pages the ledger does not know (not reported to any derived object)", || format!("{unknown} of {} pages of the list unknown; offset {offset:#x}, {len:#x} bytes", numbers.len()));
        }
    }
}

/// See [`Registry::take_invalidated`].
pub fn take_invalidated() -> Vec<Invalidation> {
    with(|r, _| r.take_invalidated())
}

/// See [`Registry::unregister`].
pub fn unregister(id: DerivedId) {
    with(|r, _| r.unregister(id))
}

/// See [`Registry::check`]: the process's registry (diagnostics, the conformance suite).
pub fn check() -> Result<(), String> {
    with(|r, _| r.check())
}

/// See [`Registry::backings_at_position`]: on the process's registry and ledger.
pub fn backings_at_position(ranges: &[(u64, u64)]) -> Vec<(u64, Option<ledger::Backing>)> {
    with(|r, l| r.backings_at_position(l, ranges))
}

/// See [`Registry::check_use`].
pub fn check_use(id: DerivedId, what: &str) -> bool {
    with(|r, _| r.check_use(id, what))
}

/// See [`Registry::is_valid`].
pub fn is_valid(id: DerivedId) -> bool {
    with(|r, _| r.is_valid(id))
}

/// One line for the renderer's stats: objects by kind (registered / invalidated since the start),
/// those alive, changes pending, and the adapter's share.
pub fn report() -> Option<String> {
    let g = GLOBAL.lock().unwrap_or_else(|p| p.into_inner());
    let g = g.as_ref()?;
    let s = g.registry.stats();
    let kinds: Vec<String> = KINDS.iter().filter(|k| s.registered[k.index()] > 0).map(|k| format!("{k:?} {}/{}", s.registered[k.index()], s.invalidated[k.index()])).collect();
    let (alive, pending) = g.registry.len();
    Some(format!(
        "  derived objects (registered/invalidated): {}; {alive} alive, {pending} changes pending, {} transitions, {} registered behind a pending change, {} writes reported ({} by guard block)",
        if kinds.is_empty() { "none".to_owned() } else { kinds.join(", ") },
        s.transitions,
        s.registered_behind,
        s.content_changes,
        s.page_reports
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{Backing, FRAMES};

    fn pool(i: u64) -> Backing {
        Backing::Pool(i * PAGE)
    }
    const A: u64 = 0x10_0000_0000;
    const B: u64 = 0x20_0000_0000;

    /// A ledger with `n` pages mapped at `A` on, watched.
    fn setup(n: u64) -> (Ledger, Registry, Vec<u64>) {
        let mut l = Ledger::new();
        l.watch_transitions();
        let first = l.allocate(n, pool).unwrap();
        let numbers: Vec<u64> = (0..n).map(|i| first + i * FRAMES).collect();
        l.map(A, &numbers).unwrap();
        let mut r = Registry::new();
        r.advance(&mut l, 0);
        assert!(r.take_invalidated().is_empty());
        (l, r, numbers)
    }

    fn ids(v: &[Invalidation]) -> Vec<DerivedId> {
        v.iter().map(|i| i.id).collect()
    }

    #[test]
    fn an_unmap_invalidates_the_objects_over_it_at_its_seq() {
        let (mut l, mut r, _) = setup(4);
        let over0 = r.register(&mut l, Kind::InPlaceImage, &[(A + 0x100, 0x4000)]);
        let over12 = r.register(&mut l, Kind::TextureCopy, &[(A + PAGE, 2 * PAGE)]);
        let over3 = r.register(&mut l, Kind::BufferView, &[(A + 3 * PAGE + 8, 16)]);
        l.unmap(A + 2 * PAGE, PAGE).unwrap();
        let seq = l.seq();
        r.advance(&mut l, 0);
        let got = r.take_invalidated();
        assert_eq!(ids(&got), vec![over12]);
        assert_eq!((got[0].seq, got[0].kind), (seq, Kind::TextureCopy));
        assert!(r.is_valid(over0) && r.is_valid(over3) && !r.is_valid(over12));
        assert!(r.take_invalidated().is_empty(), "told once");
        r.check().unwrap();
    }

    #[test]
    fn a_remap_to_another_page_invalidates_once() {
        let (mut l, mut r, n) = setup(2);
        let o = r.register(&mut l, Kind::InPlaceImage, &[(A, PAGE)]);
        let before = l.seq();
        l.map(A, &[n[1]]).unwrap(); // hides n[0] at A, shows n[1] there (and n[1] stays at A + PAGE)
        r.advance(&mut l, 0);
        let got = r.take_invalidated();
        assert_eq!(ids(&got), vec![o]);
        assert_eq!(got[0].seq, before + 2, "the transition that left another page at the address");
    }

    /// The same page unmapped and mapped again at the same address, between two positions of the
    /// owner: the address shows what the object was made from. (The ledger records a hide and a
    /// show for every map call, whatever was there.)
    #[test]
    fn the_same_page_mapped_again_at_its_address_changes_nothing() {
        let (mut l, mut r, n) = setup(2);
        let image = r.register(&mut l, Kind::InPlaceImage, &[(A, 2 * PAGE)]);
        l.map(A, &[n[0], n[1]]).unwrap();
        l.unmap(A + PAGE, PAGE).unwrap();
        l.map(A + PAGE, &[n[1]]).unwrap();
        r.advance(&mut l, 0);
        assert!(r.take_invalidated().is_empty());
        assert!(r.check_use(image, "a test"));
        // Unmapped at one position and mapped again at a later one: gone in between.
        l.unmap(A, PAGE).unwrap();
        r.advance(&mut l, 0);
        l.map(A, &[n[0]]).unwrap();
        r.advance(&mut l, 0);
        assert_eq!(ids(&r.take_invalidated()), vec![image]);
    }

    #[test]
    fn a_page_freed_by_the_title_invalidates_the_objects_over_its_addresses() {
        let (mut l, mut r, n) = setup(2);
        let freed = r.register(&mut l, Kind::TextureCopy, &[(A, PAGE)]);
        let kept = r.register(&mut l, Kind::TextureCopy, &[(A + PAGE, PAGE)]);
        l.free(&[n[0]]).unwrap();
        r.advance(&mut l, 0);
        assert_eq!(ids(&r.take_invalidated()), vec![freed]);
        assert!(r.is_valid(kept));
    }

    /// The title shows pages at several addresses (the page recycler's transient aliases,
    /// console-semantics.md 1; queue-ordered page-mapping copies every frame). An object stands for
    /// what its own address shows: a view of its page elsewhere, made or removed, leaves it valid;
    /// it goes when its address is unmapped. (vk149: with the other rule, images in place were
    /// dropped and declined in a loop.)
    #[test]
    fn a_page_shown_elsewhere_leaves_the_objects_over_it_valid() {
        let (mut l, mut r, n) = setup(1);
        let o = r.register(&mut l, Kind::InPlaceImage, &[(A, 0x1000)]);
        l.map(B, &[n[0]]).unwrap();
        r.advance(&mut l, 0);
        assert!(r.take_invalidated().is_empty());
        assert!(!r.pending_over(&mut l, &[(A, 0x1000)]));
        l.unmap(B, PAGE).unwrap();
        r.advance(&mut l, 0);
        assert!(r.take_invalidated().is_empty(), "the alias went: the address still shows the page");
        l.map(B, &[n[0]]).unwrap();
        l.unmap(A, PAGE).unwrap();
        let hidden = l.seq();
        r.advance(&mut l, 0);
        let got = r.take_invalidated();
        assert_eq!((ids(&got), got[0].seq), (vec![o], hidden));
    }

    #[test]
    fn generations_are_snapshotted_at_registration() {
        let (mut l, mut r, n) = setup(1);
        let o = r.register(&mut l, Kind::TextureCopy, &[(A, PAGE)]);
        let gen = l.page(n[0]).unwrap().gen;
        assert!(matches!(r.objects[&o.0].pages[..], [(A, Seen::Page { number, gen: g, .. })] if number == n[0] && g == gen));
        // An object registered after a change is not hit by it.
        l.map(B, &[n[0]]).unwrap();
        let later = r.register(&mut l, Kind::TextureCopy, &[(B, PAGE)]);
        r.advance(&mut l, 0);
        assert!(r.take_invalidated().is_empty());
        assert!(r.is_valid(later) && r.is_valid(o));
        assert!(matches!(r.objects[&later.0].pages[0].1, Seen::Page { number, gen: g, .. } if number == n[0] && g == gen + 1));
    }

    #[test]
    fn use_after_invalidation_is_a_rule_32_error() {
        let (mut l, mut r, _) = setup(1);
        let o = r.register(&mut l, Kind::InPlaceImage, &[(A, PAGE)]);
        let kind = "derived: use of an object after its title pages changed";
        let before = crate::loud::count(kind);
        assert!(r.check_use(o, "a test"));
        assert_eq!(crate::loud::count(kind), before);
        l.unmap(A, PAGE).unwrap();
        // Not applied yet: the owner's work is still before the change.
        assert!(r.check_use(o, "a test"));
        r.advance(&mut l, 0);
        if !crate::loud::strict() {
            assert!(!r.check_use(o, "a test"));
            assert_eq!(crate::loud::count(kind), before + 1, "only this test uses an invalidated object");
        }
    }

    #[test]
    fn a_registration_over_unknown_pages_is_a_rule_32_error_and_still_follows_changes() {
        let (mut l, mut r, n) = setup(1);
        let kind = "derived: an object registered over title pages nobody knows";
        let before = crate::loud::count(kind);
        if crate::loud::strict() {
            return;
        }
        let o = r.register(&mut l, Kind::BufferView, &[(B, 2 * PAGE)]);
        // (The process's count is shared with the tests running beside this one.)
        assert!(crate::loud::count(kind) > before, "said aloud");
        assert_eq!(r.stats().unknown_registrations, 1);
        // The title maps a page there: what the object was made from (nothing) changed.
        l.map(B + PAGE, &[n[0]]).unwrap();
        r.advance(&mut l, 0);
        assert_eq!(ids(&r.take_invalidated()), vec![o]);
        r.check().unwrap();
    }

    #[test]
    fn an_object_over_holes_is_told_when_something_appears_there() {
        let (mut l, mut r, n) = setup(2);
        // A texture whose second page is not streamed in yet.
        l.unmap(A + PAGE, PAGE).unwrap();
        let o = r.register_over_holes(&mut l, Kind::TextureCopy, &[(A, 2 * PAGE)]);
        assert_eq!(r.stats().unknown_registrations, 0, "no error: holes are this object's to have");
        l.map(A + PAGE, &[n[1]]).unwrap();
        r.advance(&mut l, 0);
        assert_eq!(ids(&r.take_invalidated()), vec![o]);
    }

    /// Audit P1-9: an RT structure registered over the size bound of its console structure is not
    /// invalidated when a page appears in a hole of that bound (not its memory); a change of a page
    /// it was made over still invalidates it.
    #[test]
    fn an_rt_structure_is_not_told_when_a_page_appears_in_its_holes() {
        let (mut l, mut r, n) = setup(2);
        l.unmap(A + PAGE, PAGE).unwrap();
        let o = r.register_over_holes(&mut l, Kind::RtStructure, &[(A, 2 * PAGE)]);
        l.map(A + PAGE, &[n[1]]).unwrap();
        r.advance(&mut l, 0);
        assert!(r.take_invalidated().is_empty(), "a page in the hole is not the structure's memory");
        l.unmap(A, PAGE).unwrap();
        r.advance(&mut l, 0);
        assert_eq!(ids(&r.take_invalidated()), vec![o], "its own page changing still invalidates it");
    }

    #[test]
    fn unregistered_objects_are_not_told_and_leave_the_indexes() {
        let (mut l, mut r, _) = setup(2);
        let a = r.register(&mut l, Kind::ExactHome, &[(A, 2 * PAGE)]);
        let b = r.register(&mut l, Kind::ExactHome, &[(A, 2 * PAGE)]);
        r.unregister(a);
        r.check().unwrap();
        l.unmap(A, 2 * PAGE).unwrap();
        r.advance(&mut l, 0);
        assert_eq!(ids(&r.take_invalidated()), vec![b]);
        // Unregistered between its invalidation and the owner's take: not told.
        let n = l.allocate(1, |_| pool(77)).unwrap();
        l.map(B, &[n]).unwrap();
        let c = r.register(&mut l, Kind::ExactHome, &[(B, 16)]);
        l.unmap(B, PAGE).unwrap();
        r.advance(&mut l, 0);
        r.unregister(c);
        assert!(r.take_invalidated().is_empty());
        r.unregister(b);
        assert_eq!(r.len().0, 0);
        assert!(r.by_addr.is_empty());
    }

    /// Stream positions: a change at stream S (S events sent before it: 0..S) is applied when the
    /// owner handles event S or a later one.
    #[test]
    fn changes_wait_for_the_owners_position() {
        let (mut l, mut r, n) = setup(2);
        let o = r.register(&mut l, Kind::InPlaceImage, &[(A, PAGE)]);
        // The title, ahead of the renderer: events 0..=7 sent, then the remap.
        l.unmap(A, PAGE).unwrap();
        r.drain(&mut l);
        for p in r.pending.iter_mut() {
            p.stream = 8;
        }
        r.advance(&mut l, 7);
        assert!(r.take_invalidated().is_empty(), "event 7 precedes the change: its work sees the old page");
        assert!(r.check_use(o, "event 7"));
        assert!(r.pending_over(&mut l, &[(A, 16)]), "the address shows other pages now than at the owner's position");
        assert!(!r.pending_over(&mut l, &[(A + PAGE, 16)]));
        // An object made now for event 7's work is made from the old page, and goes with it.
        let late = r.register(&mut l, Kind::TextureCopy, &[(A, PAGE)]);
        assert!(matches!(r.objects[&late.0].pages[0].1, Seen::Page { number, .. } if number == n[0]), "the page of the position, not the ledger's now");
        assert_eq!(r.stats().registered_behind, 1);
        r.advance(&mut l, 8);
        let got = r.take_invalidated();
        assert_eq!(ids(&got), vec![o, late]);
        assert_eq!(got[0].stream, 8);
        assert!(!r.pending_over(&mut l, &[(A, 16)]));
    }

    #[test]
    fn a_queue_ordered_copy_applies_what_is_pending() {
        let (mut l, mut r, _) = setup(1);
        let o = r.register(&mut l, Kind::InPlaceImage, &[(A, PAGE)]);
        l.unmap(A, PAGE).unwrap();
        r.drain(&mut l);
        r.pending[0].stream = 900; // stamped with the events sent when the remapper applied it
        r.advance(&mut l, 10);
        assert!(r.take_invalidated().is_empty());
        r.apply_pending(&mut l);
        assert_eq!(ids(&r.take_invalidated()), vec![o]);
    }

    /// C8: a write changes content, not identity. The objects made from the written bytes are told
    /// once, stay valid, and count a new content version; a neighbour in the same page is not told.
    #[test]
    fn a_write_tells_the_objects_made_from_its_bytes_and_leaves_them_valid() {
        let (mut l, mut r, _) = setup(1);
        let copy = r.register(&mut l, Kind::TextureCopy, &[(A + 0x2000, 0x2000)]);
        let neighbour = r.register(&mut l, Kind::TextureCopy, &[(A + 0x4000, 0x2000)]);
        r.wrote(&l, A + 0x2800, 0x100, 0);
        r.wrote(&l, A + 0x3000, 0x100, 0);
        r.advance(&mut l, 0);
        let got = r.take_invalidated();
        assert_eq!(got.iter().map(|i| (i.id, i.cause)).collect::<Vec<_>>(), vec![(copy, Cause::Content)], "once for the two writes");
        assert!(r.is_valid(copy) && r.check_use(copy, "a test"));
        assert_eq!((r.content_version(copy), r.content_version(neighbour)), (Some(1), Some(0)));
        // No mapping changed: nothing more to tell.
        r.advance(&mut l, 0);
        assert!(r.take_invalidated().is_empty());
    }

    /// The pages of a range as the ledger showed them at the owner's position: a hole, or a page
    /// the title shows after the position, is nothing there; a page it hides after the position
    /// is still that page.
    #[test]
    fn the_backings_of_a_range_are_those_of_the_position() {
        let (mut l, mut r, n) = setup(2);
        assert_eq!(r.backings_at_position(&mut l, &[(A + 0x100, 2 * PAGE - 0x200)]), vec![(A, Some(pool(0))), (A + PAGE, Some(pool(1)))]);
        assert_eq!(r.backings_at_position(&mut l, &[(A + PAGE, 2 * PAGE)]), vec![(A + PAGE, Some(pool(1))), (A + 2 * PAGE, None)], "the third page is a hole");
        // Shown, and another hidden, ahead of the owner (stream 9): position 0 sees neither change.
        l.map(B, &[n[1]]).unwrap();
        l.unmap(A, PAGE).unwrap();
        r.drain(&mut l);
        for p in r.pending.iter_mut() {
            p.stream = 9;
        }
        assert_eq!(r.backings_at_position(&mut l, &[(B, 0x10), (A, 0x10)]), vec![(B, None), (A, Some(pool(0)))]);
        r.advance(&mut l, 9);
        assert_eq!(r.backings_at_position(&mut l, &[(B, 0x10), (A, 0x10)]), vec![(B, Some(pool(1))), (A, None)]);
    }

    /// RT audit 4.4: a structure is named by every address that shows all its pages in order at
    /// the owner's position; an address that shows only some of them, or in another order, does
    /// not name it; a view the title adds ahead of the position is not one yet, a view it removes
    /// ahead of the position still is.
    #[test]
    fn the_other_addresses_of_an_object_are_those_showing_it_whole_at_the_position() {
        const C: u64 = 0x30_0000_0000;
        const D: u64 = 0x40_0000_0000;
        const E: u64 = 0x50_0000_0000;
        let (mut l, mut r, n) = setup(3);
        l.map(B, &[n[0], n[1]]).unwrap(); // whole, in order
        l.map(C, &[n[0]]).unwrap(); // the first page only
        l.map(D, &[n[1], n[0]]).unwrap(); // both, in the other order
        r.advance(&mut l, 0);
        let o = r.register(&mut l, Kind::RtStructure, &[(A + 0x100, PAGE)]);
        let one_page = r.register(&mut l, Kind::RtStructure, &[(A + PAGE + 0x10, 0x20)]);
        assert_eq!(r.other_addresses_at_position(&mut l, o), vec![B + 0x100]);
        let mut got = r.other_addresses_at_position(&mut l, one_page);
        got.sort_unstable();
        assert_eq!(got, vec![B + PAGE + 0x10, D + 0x10]);
        // The title, ahead of the owner (stream 9): B unmapped, E mapped whole.
        l.unmap(B, 2 * PAGE).unwrap();
        l.map(E, &[n[0], n[1]]).unwrap();
        r.drain(&mut l);
        for p in r.pending.iter_mut() {
            p.stream = 9;
        }
        assert_eq!(r.other_addresses_at_position(&mut l, o), vec![B + 0x100], "at the owner's position B still shows it and E not yet");
        let epoch = r.views_epoch();
        let version = r.views_versions(&mut l, &[o])[0].unwrap();
        r.advance(&mut l, 9);
        assert!(r.views_epoch() > epoch, "the answer may change only with the epoch");
        assert!(r.views_versions(&mut l, &[o])[0].unwrap() > version, "and with the object's own views version");
        assert_eq!(r.other_addresses_at_position(&mut l, o), vec![E + 0x100]);
        // A transition on a page the object does not show moves the epoch, not its version.
        const F: u64 = 0x60_0000_0000;
        let (epoch, version) = (r.views_epoch(), r.views_versions(&mut l, &[o])[0].unwrap());
        l.map(F, &[n[2]]).unwrap();
        r.advance(&mut l, 9);
        assert!(r.views_epoch() > epoch);
        assert_eq!(r.views_versions(&mut l, &[o])[0], Some(version), "another page's transition is not its");
        // Invalidated (its own address unmapped): nowhere.
        l.unmap(A, 2 * PAGE).unwrap();
        r.advance(&mut l, 9);
        assert!(r.other_addresses_at_position(&mut l, o).is_empty());
    }

    /// C8 with C1: a write through one address of a page reaches the objects made from the same
    /// bytes at the page's other addresses (the title's aliases, a DirectStorage page list).
    #[test]
    fn a_write_through_an_alias_or_by_page_number_reaches_the_objects_at_the_other_address() {
        let (mut l, mut r, n) = setup(2);
        l.map(B, &[n[0]]).unwrap(); // page 0 at A and at B
        let at_a = r.register(&mut l, Kind::TextureCopy, &[(A + 0x100, 0x200)]);
        let other = r.register(&mut l, Kind::TextureCopy, &[(A + PAGE, 0x200)]);
        r.advance(&mut l, 0);
        r.take_invalidated();
        r.wrote(&l, B + 0x180, 0x10, 0);
        r.advance(&mut l, 0);
        assert_eq!(ids(&r.take_invalidated()), vec![at_a]);
        // By page number: bytes 0x100.. of the run [page 1, page 0] are page 1's; then page 0's.
        r.wrote_pages(&l, &[n[1], n[0]], 0x100, 0x80, 0);
        r.advance(&mut l, 0);
        assert_eq!(ids(&r.take_invalidated()), vec![other]);
        r.wrote_pages(&l, &[n[1], n[0]], PAGE + 0x100, 0x80, 0);
        r.advance(&mut l, 0);
        assert_eq!(ids(&r.take_invalidated()), vec![at_a]);
    }

    /// The alias census (C9.3): what covers a GPU texture's bytes is found through every address
    /// of its pages, partial overlaps included; `over` sees only the same address.
    #[test]
    fn the_objects_over_a_range_are_found_through_every_view_of_its_pages() {
        let (mut l, mut r, n) = setup(3);
        l.map(B, &[n[1], n[2]]).unwrap(); // pages 1 and 2 at A + PAGE.. and at B..
        let target = r.register(&mut l, Kind::GpuImage, &[(A + PAGE, 2 * PAGE)]);
        let via_b = r.register(&mut l, Kind::TextureCopy, &[(B + PAGE + 0x800, 0x100)]);
        let beside = r.register(&mut l, Kind::TextureCopy, &[(B + 0x100, 0x100)]);
        let page0 = r.register(&mut l, Kind::TextureCopy, &[(A, 0x100)]);
        let hole = r.register_over_holes(&mut l, Kind::GpuImage, &[(0x30_0000_0000, PAGE)]);
        r.advance(&mut l, 0);
        assert!(r.take_invalidated().is_empty());
        let mut found = r.over_at_position(&mut l, A + PAGE, 2 * PAGE);
        found.sort();
        assert_eq!(found, vec![target, via_b, beside], "through B, partly and beside the first view");
        assert_eq!(r.over(A + PAGE, 2 * PAGE), vec![target], "the same address only");
        // Bytes of page 2 (at B + PAGE): the copy there when they overlap it, not beside it.
        assert_eq!(r.over_at_position(&mut l, A + 2 * PAGE + 0x800, 0x10), vec![target, via_b]);
        assert_eq!(r.over_at_position(&mut l, A + 2 * PAGE + 0x10, 0x10), vec![target]);
        assert_eq!(r.over_at_position(&mut l, A, 0x10), vec![page0]);
        // Where nothing is mapped: by the address.
        assert_eq!(r.over_at_position(&mut l, 0x30_0000_0000 + 0x10, 0x10), vec![hole]);
        // An invalid object is not listed.
        l.unmap(B, 2 * PAGE).unwrap();
        r.advance(&mut l, 0);
        assert!(!r.take_invalidated().is_empty());
        assert_eq!(r.over_at_position(&mut l, A + PAGE, 2 * PAGE), vec![target]);
    }

    /// A content invalidation names every write of its batch, by any writer, at the object's own
    /// addresses, clipped to its bytes and merged (a refill of those bytes only); a mapping
    /// change names none.
    #[test]
    fn an_invalidation_names_the_written_bytes_of_every_writer() {
        let (mut l, mut r, n) = setup(2);
        l.map(B, &[n[1]]).unwrap(); // page 1 at A + PAGE and at B
        let _o = r.register(&mut l, Kind::TextureCopy, &[(A + 0x800, PAGE)]);
        r.advance(&mut l, 0);
        assert!(r.take_invalidated().is_empty());
        // An exact title write at A + 0x900, a guard block through the alias (B .. B + 0x400: the
        // object's A + PAGE ..), and our GPU writing beside the first, overlapping it.
        r.wrote(&l, A + 0x900, 0x100, 0);
        r.wrote_at(&mut l, B, 0x400, 0, None, Writer::TitlePage);
        r.wrote_at(&mut l, A + 0x980, 0x100, 0, None, Writer::Gpu);
        // Before the object: clipped away.
        r.wrote(&l, A, 0x100, 0);
        r.advance(&mut l, 0);
        let inv = r.take_invalidated();
        assert_eq!(inv.len(), 1);
        assert_eq!(inv[0].cause, Cause::Content);
        // Per writer: the exact write and our GPU's overlapping one are not merged together.
        assert_eq!(inv[0].ranges, vec![(A + 0x900, 0x100, Writer::Title), (A + 0x980, 0x100, Writer::Gpu), (A + PAGE, 0x400, Writer::TitlePage)]);
        // Clipped to its last byte.
        r.wrote(&l, A + PAGE + 0x700, 0x400, 0);
        r.advance(&mut l, 0);
        assert_eq!(r.take_invalidated()[0].ranges, vec![(A + PAGE + 0x700, 0x100, Writer::Title)]);
        // Two writes of one writer that touch are merged.
        r.wrote(&l, A + 0x800, 0x10, 0);
        r.wrote(&l, A + 0x810, 0x10, 0);
        r.advance(&mut l, 0);
        assert_eq!(r.take_invalidated()[0].ranges, vec![(A + 0x800, 0x20, Writer::Title)]);
        l.unmap(A, PAGE).unwrap();
        r.advance(&mut l, 0);
        let inv = r.take_invalidated();
        assert!(inv.iter().all(|i| i.cause == Cause::Mapping && i.ranges.is_empty()) && !inv.is_empty());
    }

    #[test]
    fn a_writer_that_is_a_derived_object_is_not_told_of_its_own_write() {
        let (mut l, mut r, _) = setup(1);
        let writer = r.register(&mut l, Kind::TextureCopy, &[(A, 0x1000)]);
        let reader = r.register(&mut l, Kind::ExactHome, &[(A + 0x800, 0x100)]);
        r.wrote_at(&mut l, A, 0x1000, 0, Some(writer), Writer::Gpu);
        r.advance(&mut l, 0);
        assert_eq!(ids(&r.take_invalidated()), vec![reader]);
        assert_eq!(r.content_version(writer), Some(0));
    }

    /// C8.7: a write by the renderer's own GPU work is told as such, unless another writer wrote
    /// the object's bytes in the same batch (then it is a write like any other).
    #[test]
    fn a_write_by_the_gpu_is_told_apart_unless_another_writer_wrote_too() {
        let (mut l, mut r, _) = setup(1);
        let a = r.register(&mut l, Kind::TextureCopy, &[(A, 0x100)]);
        let b = r.register(&mut l, Kind::TextureCopy, &[(A + 0x1000, 0x100)]);
        r.wrote_at(&mut l, A, 0x10, 0, None, Writer::Gpu);
        r.wrote_at(&mut l, A + 0x1000, 0x10, 0, None, Writer::Gpu);
        r.wrote(&l, A + 0x1008, 0x10, 0);
        r.advance(&mut l, 0);
        let got: Vec<(DerivedId, Cause)> = r.take_invalidated().iter().map(|i| (i.id, i.cause)).collect();
        assert_eq!(got, vec![(a, Cause::GpuContent), (b, Cause::Content)]);
    }

    /// C8 and stream positions: a write at stream S is told when the owner handles event S or a
    /// later one (the renderer behind the title); an object dropped for its mapping in the same
    /// batch is told of the mapping only.
    #[test]
    fn a_write_waits_for_the_owners_position_and_yields_to_a_mapping_change() {
        let (mut l, mut r, _) = setup(2);
        let copy = r.register(&mut l, Kind::TextureCopy, &[(A, 0x100)]);
        let moved = r.register(&mut l, Kind::TextureCopy, &[(A + PAGE, 0x100)]);
        r.wrote(&l, A, 0x10, 9);
        r.wrote(&l, A + PAGE, 0x10, 9);
        l.unmap(A + PAGE, PAGE).unwrap();
        r.drain(&mut l);
        r.pending.back_mut().unwrap().stream = 9;
        r.advance(&mut l, 8);
        assert!(r.take_invalidated().is_empty(), "event 8 was sent before the write");
        r.advance(&mut l, 9);
        let got: Vec<(DerivedId, Cause)> = r.take_invalidated().iter().map(|i| (i.id, i.cause)).collect();
        assert_eq!(got, vec![(copy, Cause::Content), (moved, Cause::Mapping)]);
    }

    /// Audit P1-1 (C8.4): a write reported for event 5 is told when the owner handles event 5,
    /// although a transition the title made later (stream 9) was recorded before it. In one FIFO
    /// the write waited behind that transition until the owner reached event 9.
    #[test]
    fn a_write_is_not_blocked_behind_a_transition_stamped_later() {
        let (mut l, mut r, _) = setup(2);
        let copy = r.register(&mut l, Kind::TextureCopy, &[(A, 0x100)]);
        // The title, ahead of the owner, unmaps another address at stream 9.
        l.unmap(A + PAGE, PAGE).unwrap();
        r.drain(&mut l);
        r.pending.back_mut().unwrap().stream = 9;
        // The owner, at event 5, reports a write of that event.
        r.wrote_at(&mut l, A, 0x10, 5, None, Writer::Title);
        r.advance(&mut l, 5);
        let got: Vec<(DerivedId, Cause)> = r.take_invalidated().iter().map(|i| (i.id, i.cause)).collect();
        assert_eq!(got, vec![(copy, Cause::Content)], "the write of event 5 is told at event 5, not at event 9");
        assert_eq!(r.len().1, 1, "the transition stays pending until its own position");
    }

    /// Audit P1-5c: a write reported for the owner's position is resolved with what its address
    /// showed at that position. The title wrote page 0 through B, then unmapped B (the owner has
    /// not reached the unmap): the object over the same page at A is told.
    #[test]
    fn a_write_reported_at_a_position_reaches_the_views_of_that_position() {
        let (mut l, mut r, n) = setup(2);
        l.map(B, &[n[0]]).unwrap(); // page 0 at A and at B
        r.advance(&mut l, 0);
        let at_a = r.register(&mut l, Kind::TextureCopy, &[(A + 0x100, 0x200)]);
        // The title, ahead: B goes at stream 9, and shows page 1 from stream 9 on.
        l.unmap(B, PAGE).unwrap();
        l.map(B, &[n[1]]).unwrap();
        r.drain(&mut l);
        for p in r.pending.iter_mut() {
            p.stream = 9;
        }
        let other = r.register(&mut l, Kind::TextureCopy, &[(A + PAGE + 0x100, 0x200)]);
        // The note of a write through B made before the unmap, handled at event 5.
        r.wrote_at(&mut l, B + 0x180, 0x10, 5, None, Writer::Title);
        r.advance(&mut l, 5);
        assert_eq!(ids(&r.take_invalidated()), vec![at_a], "the page B showed at event 5 is page 0: its other view is told, page 1's is not");
        assert!(r.is_valid(other));
    }

    /// Audit P1-4: a store the page guards saw is one more writer of the one path. It is told by
    /// page (`Cause::PageContent`) to every object the block overlaps, at every view of the page,
    /// exact homes included; an exact write of the same batch decides instead.
    #[test]
    fn a_guard_report_is_told_by_page_through_every_view() {
        let (mut l, mut r, n) = setup(2);
        l.map(B, &[n[0]]).unwrap();
        r.advance(&mut l, 0);
        let copy = r.register(&mut l, Kind::TextureCopy, &[(A + 0x100, 0x200)]);
        let home = r.register(&mut l, Kind::ExactHome, &[(B + 0x4000, 0x40)]);
        let exact_too = r.register(&mut l, Kind::TextureCopy, &[(A + 0x8000, 0x100)]);
        let elsewhere = r.register(&mut l, Kind::TextureCopy, &[(A + PAGE, 0x100)]);
        // The guards' block: the whole page, seen at A.
        r.wrote_at(&mut l, A, PAGE, 0, None, Writer::TitlePage);
        r.wrote(&l, A + 0x8000, 0x100, 0);
        r.advance(&mut l, 0);
        let mut got: Vec<(DerivedId, Cause, bool)> = r.take_invalidated().iter().map(|i| (i.id, i.cause, i.whole)).collect();
        got.sort();
        assert_eq!(got, vec![(copy, Cause::PageContent, false), (home, Cause::PageContent, false), (exact_too, Cause::Content, true)]);
        assert!(r.is_valid(elsewhere));
        assert_eq!(r.stats().page_reports, 1);
    }

    /// An exact write tells whether it holds every byte of the object (`Invalidation::whole`): a
    /// fill from title memory after a write of part of it takes bytes nobody wrote.
    /// C8 step 3: a synchronisation names pages; the copies it concerns are found through every
    /// address that showed the page at the owner's position, and a copy is marked by the pages its
    /// address showed at that position, not by what the title made the address show since.
    #[test]
    fn a_page_reaches_the_copies_made_from_it_through_every_view_of_the_position() {
        let (mut l, mut r, n) = setup(3);
        let (own, alias) = (0x4000_0000u64, 0x6000_0000u64);
        l.map(own, &n[..2]).unwrap();
        l.map(alias, &n[1..2]).unwrap();
        r.advance(&mut l, 0);
        let copy = r.register(&mut l, Kind::TextureCopy, &[(own + PAGE + 0x100, 0x200)]);
        let neighbour = r.register(&mut l, Kind::TextureCopy, &[(own + PAGE + 0x8000, 0x100)]);
        // The page named, whatever address the writer used: both copies over it; a byte range of
        // the page: the copy made from those bytes.
        assert_eq!(r.over(alias, PAGE), vec![], "through the alias address alone: nothing is registered there");
        assert_eq!(r.over_pages_at_position(&mut l, &[(n[1], 0, PAGE)]), vec![copy, neighbour]);
        assert_eq!(r.over_pages_at_position(&mut l, &[(n[1], 0x180, 0x10)]), vec![copy]);
        assert_eq!(r.over_pages_at_position(&mut l, &[(n[0], 0, PAGE), (n[2], 0, PAGE)]), vec![]);
        // The marks: by the pages of the position.
        assert_eq!(r.sync_written(&mut l, 41, &[(own + PAGE + 0x100, 0x200)]), 1);
        assert_eq!(l.sync_owed(alias + 0x100, 8).len(), 1, "a store through the other view owes the synchronisation");
        l.sync_written_end(41);
        // The title, ahead of the owner, shows another page at the copy's address: for the owner,
        // still behind, the copy is made from the old page, and that is the page it marks and is
        // found by; the alias, which still shows it, owes the synchronisation.
        l.map(own + PAGE, &n[2..]).unwrap();
        r.drain(&mut l);
        for p in r.pending.iter_mut() {
            p.stream = 9;
        }
        assert_eq!(r.sync_written(&mut l, 42, &[(own + PAGE + 0x100, 0x200)]), 1);
        assert!(l.sync_owed(own + PAGE, PAGE).is_empty(), "the address shows a page no copy is made from yet");
        assert_eq!(l.sync_owed(alias, PAGE).len(), 1);
        assert_eq!(r.over_pages_at_position(&mut l, &[(n[1], 0, PAGE)]), vec![copy, neighbour]);
    }

    #[test]
    fn an_exact_write_says_whether_it_covers_the_object() {
        let (mut l, mut r, _) = setup(1);
        let copy = r.register(&mut l, Kind::TextureCopy, &[(A + 0x1000, 0x2000)]);
        r.wrote(&l, A + 0x1000, 0x1000, 0);
        r.advance(&mut l, 0);
        assert_eq!(r.take_invalidated().iter().map(|i| (i.id, i.whole)).collect::<Vec<_>>(), vec![(copy, false)]);
        // Two writes that meet cover it.
        r.wrote(&l, A + 0x2000, 0x1800, 0);
        r.wrote(&l, A, 0x2000, 0);
        r.advance(&mut l, 0);
        assert_eq!(r.take_invalidated().iter().map(|i| (i.id, i.whole)).collect::<Vec<_>>(), vec![(copy, true)]);
        assert!(r.any_over(A + 0x2fff, 1) && !r.any_over(A + 0x3000, 0x100));
    }

    #[test]
    fn changes_are_applied_in_order_behind_one_not_reached() {
        let (mut l, mut r, _) = setup(2);
        let first = r.register(&mut l, Kind::BufferView, &[(A, 8)]);
        let second = r.register(&mut l, Kind::BufferView, &[(A + PAGE, 8)]);
        l.unmap(A, PAGE).unwrap();
        l.unmap(A + PAGE, PAGE).unwrap();
        r.drain(&mut l);
        r.pending[0].stream = 6;
        r.pending[1].stream = 0; // no position: goes with its predecessors
        r.advance(&mut l, 5);
        assert!(r.take_invalidated().is_empty());
        r.advance(&mut l, 6);
        assert_eq!(ids(&r.take_invalidated()), vec![first, second]);
    }

    /// Random maps, unmaps and registrations against a model: an object is invalid exactly when,
    /// after an operation, one of its addresses the operation touched does not show the page it
    /// showed at the object's registration.
    #[test]
    fn random_operations_match_the_model() {
        let mut l = Ledger::new();
        l.watch_transitions();
        let first = l.allocate(24, pool).unwrap();
        let mut r = Registry::new();
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % n
        };
        // Model: per object, its pages (addr, number) and whether it should be invalid.
        let mut model: Vec<(DerivedId, Vec<(u64, Option<u64>)>, bool)> = Vec::new();
        for _ in 0..6000 {
            match rnd(4) {
                0 | 1 => {
                    let (addr, n) = (A + rnd(32) * PAGE, first + rnd(24) * FRAMES);
                    l.map(addr, &[n]).unwrap();
                }
                2 => {
                    l.unmap(A + rnd(32) * PAGE, (1 + rnd(2)) * PAGE).unwrap();
                }
                _ => {
                    let (addr, pages) = (A + rnd(32) * PAGE, 1 + rnd(3));
                    let known = (0..pages).all(|i| l.shown_at(addr + i * PAGE).is_some());
                    let id = if known { r.register(&mut l, Kind::TextureCopy, &[(addr + 4, pages * PAGE - 8)]) } else { r.register_over_holes(&mut l, Kind::TextureCopy, &[(addr + 4, pages * PAGE - 8)]) };
                    model.push((id, (0..pages).map(|i| (addr + i * PAGE, l.shown_at(addr + i * PAGE).map(|p| p.0))).collect(), false));
                }
            }
            for t in l.take_transitions() {
                for m in model.iter_mut() {
                    if m.1.iter().any(|&(a, n)| a == t.addr && l.shown_at(a).map(|p| p.0) != n) {
                        m.2 = true;
                    }
                }
                r.take_in(&ledger::Transition { stream: 0, ..t });
            }
            r.advance(&mut l, 0);
            if rnd(16) == 0 && !model.is_empty() {
                let m = model.swap_remove(rnd(model.len() as u64) as usize);
                r.unregister(m.0);
            }
        }
        r.check().unwrap();
        for (id, pages, invalid) in &model {
            assert_eq!(!r.is_valid(*id), *invalid, "{id:?} over {pages:x?}");
        }
        assert!(model.iter().any(|m| m.2) && model.iter().any(|m| !m.2));
    }
}
