//! The page ledger (contract C0, docs/xuma/memory-ledger.md): the one authority on the title's
//! physical pages. Stage M1 block 1: the data model and its invariants, without GPU or OS effects.
//!
//! A title page is named by the number the title holds (`XMemAllocatePhysicalPages`' numbers, which
//! count 4 KiB frames: a 64 KiB page's number is a multiple of 16). The ledger gives those numbers
//! out, knows each page's physical backing, its state, its generation and every title address that
//! shows it. Addresses are keyed per 64 KiB page; a page may be shown at several addresses (the
//! title's own aliases, docs/xuma/console-semantics.md section 1: a page back on the free list may be
//! mapped at its new address before its old one is unmapped).
//!
//! Generations: bumped whenever the set of addresses showing a page, or its owner, changes. Work and
//! derived objects record the generation they saw (stages M2, M4).
//!
//! Who writes what (one publication point per fact, docs/xuma/ledger-publication-audit.md):
//! * the pages (`allocate`, `free`): the title's calls, in xmem;
//! * what an address shows, for every page umem maps (committed memory and the title's pool pages):
//!   umem, in the critical section that changes its mapping book (`show_committed`,
//!   `unmap_committed`, `show_title`, `hide_title`), so that whoever holds umem's state lock and
//!   this one sees the two agree;
//! * the extents (the title's views as its calls made them): xmem, under its mapping lock, over
//!   pages umem has published (`record_extent`, `forget_extent`, `cut_extent`);
//! * pages on a section of their own (past the pool: a rule-32 error at their allocation), which
//!   umem does not map: xmem, pages and extent together (`show_extent`, `hide_extent`,
//!   `split_extent`).
use std::collections::{BTreeMap, HashMap};

/// 64 KiB.
pub const PAGE: u64 = 64 << 10;
/// Page numbers count 4 KiB frames.
pub const FRAMES: u64 = PAGE >> 12;
/// The first number given out (0 stays unused, as the title passes 0 to clear an address).
pub const FIRST_NUMBER: u64 = 0x10_0000;
/// The title keeps 21 bits of `number >> 4`.
pub const NUMBER_LIMIT: u64 = 1 << 25;

/// Where a page's bytes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backing {
    /// umem's title pool, at this byte offset.
    Pool(u64),
    /// A section of its own (identity of the section, page index in it).
    Section(u64, u64),
    /// A page of a umem chunk committed for one of the title's virtual allocations (chunk id, byte
    /// offset in the chunk): memory-ledger.md 6. Its number is internal (above the title's numbers).
    Chunk(u32, u64),
}

impl Backing {
    /// The backing of the page `k` pages after this one in the same allocation.
    pub fn nth(self, k: u64) -> Backing {
        match self {
            Backing::Pool(offset) => Backing::Pool(offset + k * PAGE),
            Backing::Section(id, index) => Backing::Section(id, index + k),
            Backing::Chunk(id, offset) => Backing::Chunk(id, offset + k * PAGE),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Allocated to the title.
    Owned,
    /// Freed by the title while still shown somewhere: becomes `Free` when its last view goes.
    FreedShown,
}

#[derive(Clone, Debug)]
pub struct Page {
    pub backing: Backing,
    pub state: State,
    pub gen: u32,
    /// Its birth: a count no other page of the process's ledger ever has. Numbers and backings
    /// are given to later pages (a number as soon as the title's 21 bits ran out once); a
    /// consumer that must know "the same page" compares births (the derived registry).
    pub born: u64,
    /// Title addresses (page-aligned) that show it, in mapping order.
    pub views: Vec<u64>,
    /// The allocation it came from (first number of the call), for budgets and reports.
    pub allocation: u64,
}

/// One change of what a title address shows (C0, memory-interfaces.md 2): the stream every consumer of
/// page identity (derived objects M4, budgets M5, GPU ordering M2) reads instead of keeping its own
/// mapping facts. `seq` orders all transitions of the process; `gen` is the page's generation after
/// the change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub seq: u64,
    /// The title's event stream position at the change (`set_stream_source`: the number of events
    /// the title had sent to the renderer). Work from events after it sees the change; work from
    /// events up to it was issued before it (M2: the position a consumer acts at).
    pub stream: u64,
    pub addr: u64,
    pub number: u64,
    pub backing: Backing,
    pub gen: u32,
    /// The page's birth (`Page::born`).
    pub born: u64,
    pub kind: TransitionKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionKind {
    /// The address shows the page from now on.
    Shown,
    /// The address stops showing the page.
    Hidden,
    /// The title freed the page while this address still shows it (its owner changed: the title's
    /// page recycler maps it elsewhere before unmapping it here, console-semantics.md 1).
    Freed,
}

/// What the title did to an address after a position of its stream ([`Ledger::changed_after`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// The address showed the page born `was` at the position; it shows `now` (0: nothing)
    /// since the change at stream position `at`.
    Changed { was: u64, now: u64, at: u64 },
    /// More changes than the history keeps happened after the position: not known.
    Unknown,
}

/// Changes of an address kept ([`Ledger::changed_after`] answers exactly for a position that
/// has no more than this many changes of the address after it).
pub const HISTORY: usize = 3;

/// The last changes of what one address shows: (stream position, the birth of the page shown
/// from then on; 0: nothing), oldest first, and what it showed before them.
#[derive(Clone, Copy, Debug, Default)]
struct History {
    before: u64,
    /// The stream position of the last change that left the history (0: none did).
    dropped: u64,
    changes: [(u64, u64); HISTORY],
    len: u8,
}

impl History {
    fn now(&self) -> u64 {
        if self.len == 0 { self.before } else { self.changes[self.len as usize - 1].1 }
    }

    fn push(&mut self, stream: u64, born: u64) {
        let n = self.len as usize;
        // The same page shown again where it was hidden at the same stream position: no change
        // of the address any event can see (the title's aliases come and go every frame, and a
        // map call hides and shows).
        // (Only when the change that showed the page is not stamped above this position: a
        // queue-ordered change is stamped below changes made before it, and the pair then says
        // from where the page counts as shown.)
        if born != 0 && n > 0 && self.changes[n - 1] == (stream, 0) && (if n > 1 { self.changes[n - 2].1 == born && self.changes[n - 2].0 <= stream } else { self.before == born }) {
            self.len -= 1;
            return;
        }
        if n == HISTORY {
            (self.before, self.dropped) = (self.changes[0].1, self.changes[0].0);
            self.changes.copy_within(1.., 0);
            self.len -= 1;
        }
        self.changes[self.len as usize] = (stream, born);
        self.len += 1;
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    OutOfNumbers,
    UnknownNumber(u64),
    Unaligned(u64),
    UnknownBacking(Backing),
    /// A backing given to a page already (C0: one page per backing).
    BackingTaken(Backing),
    /// A mapping over another one still recorded (base, length).
    ExtentOverlap(u64, u64),
    /// C0 owner check (closure D2): a change asked by the component that does not own the page
    /// (the title's calls change its physical pages, Pool and Section; umem changes committed memory,
    /// Chunk). The page number or address named.
    NotOwner(u64),
    /// An extent recorded over an address that does not show the page its owner names (the
    /// publisher of the page views, umem, did not show it there).
    NotShown(u64),
}

#[derive(Default)]
pub struct Ledger {
    pages: HashMap<u64, Page>,
    /// Title address (page-aligned) -> page number. The one address index.
    at: BTreeMap<u64, u64>,
    /// Backing -> page number (one backing is one page: C0's single physical identity).
    by_backing: HashMap<Backing, u64>,
    /// The title's mappings as made, one entry per mapping (base -> length): the unit of a mapping
    /// call and of the OS view behind it. Every page of an extent is in `at`, showing consecutive
    /// pages of one physical allocation from the extent's first backing on. The single record of
    /// the title's views (audit P0-1: xmem kept its own; remediation step 1). Committed memory
    /// (`Backing::Chunk`) has no extents: umem's blocks are its unit.
    extents: BTreeMap<u64, u64>,
    /// Title pages that left the ledger in a change umem published (`show_title`, `hide_title`):
    /// pages freed earlier whose last view went. Their owner (xmem, which counts the pages of each
    /// allocation) takes them (`take_released`).
    released: Vec<Backing>,
    next: u64,
    /// Pages made so far (`Page::born`).
    births: u64,
    /// The next internal number (committed virtual memory's pages; never handed to the title).
    next_internal: u64,
    /// Transitions not yet taken by their consumer (`take_transitions`), recorded only while one is
    /// registered (`watch_transitions`).
    transitions: Vec<Transition>,
    watching: bool,
    seq: u64,
    /// DS-2 (C0): write leases: pages a DirectStorage request will write, from the title's Submit to
    /// its report (count per page number). Hiding or freeing a leased page is a rule-32 error.
    leases: HashMap<u64, u32>,
    /// What each address showed lately, by stream position ([`Self::changed_after`]): the C0
    /// check of work recorded after the title's later changes (inflight.rs).
    history: HashMap<u64, History>,
    /// C8 step 3: the synchronisation marks of the pages (pagesync.rs), kept with them: a page that
    /// leaves the ledger loses its marks (`drop_page`).
    pub(crate) sync: crate::pagesync::Marks,
}

static STREAM: std::sync::OnceLock<fn() -> u64> = std::sync::OnceLock::new();
static LAST_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The sequence number of the last transition, without the ledger's lock: a consumer that saw it
/// already has nothing new to take (memory-interfaces.md 2).
pub fn last_seq() -> u64 {
    LAST_SEQ.load(std::sync::atomic::Ordering::Acquire)
}

/// The title's event stream position now (0 before the GPU side registered its source). A transition
/// stamped `stream` = S came after the first S events (numbered 0..S): it applies to work from event S
/// on (memory-interfaces.md 2).
pub fn stream_position() -> u64 {
    if let Some(at) = STAMP.with(|s| s.get()) {
        return at;
    }
    STREAM.get().map_or(0, |f| f())
}

std::thread_local! {
    /// The position this thread's changes are stamped with instead of the stream's ([`stamped_at`]).
    static STAMP: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the changes this thread makes stamped as made at event `position` of the
/// title's stream: a **queue-ordered** change (a page-mapping copy the title put on a queue) is
/// applied when the renderer reaches its event, long after the title sent it, and belongs to
/// that event: the work of later events sees it, whatever the title sent meanwhile. (Stamped
/// with the events sent when it was applied, it invalidated the copies over its destination only
/// when the renderer reached that later position, and read as a change made after the work that
/// follows the copy was sent.)
pub fn stamped_at<R>(position: u64, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            STAMP.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(STAMP.with(|s| s.replace(Some(position))));
    f()
}

/// The title's event stream position, as the GPU side counts it (xuma-gpu-vk registers it once):
/// stamped on every transition (M2, memory-interfaces.md 6).
pub fn set_stream_source(f: fn() -> u64) {
    let _ = STREAM.set(f);
}

/// The process's ledger (the memory authority; its writers: the module note).
pub fn global() -> &'static std::sync::Mutex<Ledger> {
    static L: std::sync::LazyLock<std::sync::Mutex<Ledger>> = std::sync::LazyLock::new(|| std::sync::Mutex::new(Ledger::new()));
    &L
}

/// For crash reports (try-lock: a crash may happen under the lock): what the ledger knows of the page
/// at title address `addr`.
pub fn crash_note(addr: u64) -> String {
    let Ok(l) = global().try_lock() else { return " | ledger: locked".into() };
    match l.shown_at(addr) {
        None => " | ledger: no page shown here".into(),
        Some((n, p)) => {
            let views: Vec<String> = p.views.iter().map(|v| format!("{v:#x}")).collect();
            format!(" | ledger: page {n:#x} ({:?}) {:?} gen {} allocation {:#x}, shown at [{}]", p.backing, p.state, p.gen, p.allocation, views.join(" "))
        }
    }
}

/// Locks the process's ledger. A wait for it is timed by the caller's site (`lockwait`): the
/// title's threads and the renderer meet here (mappings, registrations, write reports), and
/// until 2026-12-09 that wait was in no instrument (vk314: the renderer off the CPU for 20 s of
/// the 51 s it was busy in the slow frames, 0.1 s of it in the timed locks).
#[track_caller]
pub fn lock() -> std::sync::MutexGuard<'static, Ledger> {
    crate::lockwait::lock(global()).unwrap_or_else(|p| p.into_inner())
}

impl Ledger {
    pub fn new() -> Ledger {
        Ledger { next: FIRST_NUMBER, next_internal: NUMBER_LIMIT, ..Default::default() }
    }

    /// A ledger whose first number is `first` (a multiple of [`FRAMES`] from [`FIRST_NUMBER`] to
    /// [`NUMBER_LIMIT`]): the conformance suite starts one near the limit, where numbers are
    /// taken from the free runs (a process reaches it after 2^21 pages allocated).
    pub fn starting_at(first: u64) -> Ledger {
        assert!(first % FRAMES == 0 && (FIRST_NUMBER..=NUMBER_LIMIT).contains(&first));
        Ledger { next: first, next_internal: NUMBER_LIMIT, ..Default::default() }
    }

    /// `n` new pages backed by `backing(i)`: their numbers, `FRAMES` apart, in one run.
    pub fn allocate(&mut self, n: u64, backing: impl Fn(u64) -> Backing) -> Result<u64, Refusal> {
        let mut seen = std::collections::HashSet::new();
        for i in 0..n {
            let b = backing(i);
            if self.by_backing.contains_key(&b) || !seen.insert(b) {
                return Err(Refusal::BackingTaken(b));
            }
        }
        let first = self.take(n)?;
        for i in 0..n {
            let number = first + i * FRAMES;
            let b = backing(i);
            self.by_backing.insert(b, number);
            self.births += 1;
            self.pages.insert(number, Page { backing: b, state: State::Owned, gen: 0, born: self.births, views: Vec::new(), allocation: first });
        }
        Ok(first)
    }

    fn take(&mut self, n: u64) -> Result<u64, Refusal> {
        let len = n.checked_mul(FRAMES).ok_or(Refusal::OutOfNumbers)?;
        if self.next.checked_add(len).is_some_and(|end| end <= NUMBER_LIMIT) {
            let first = self.next;
            self.next += len;
            return Ok(first);
        }
        // Past the title's 21 bits: the lowest run of free numbers.
        // (The title's numbers only: committed memory's internal ones lie above the limit, and
        // counted here they let a run end past it. Conformance D1.)
        let mut used: Vec<u64> = self.pages.keys().copied().filter(|n| *n < NUMBER_LIMIT).collect();
        used.sort_unstable();
        let mut start = FIRST_NUMBER;
        for at in used.into_iter().chain([NUMBER_LIMIT]) {
            if at >= start && at - start >= len {
                return Ok(start);
            }
            start = start.max(at + FRAMES);
        }
        Err(Refusal::OutOfNumbers)
    }

    /// The title frees pages: those shown nowhere are gone, the others wait for their last view.
    /// Returns the backings that became free.
    pub fn free(&mut self, numbers: &[u64]) -> Result<Vec<Backing>, Refusal> {
        // The title frees its physical pages only (closure D2: committed memory is umem's).
        if let Some(&bad) = numbers.iter().find(|n| self.pages.get(n).is_some_and(|p| matches!(p.backing, Backing::Chunk(..)))) {
            return Err(Refusal::NotOwner(bad));
        }
        self.free_any(numbers)
    }

    /// Refused whole, nothing changed: a number that names no page its owner still holds
    /// (unknown, or freed already and waiting for its last view), or a number named twice. (The
    /// list is the title's: a page named twice was a panic under the lock once the first naming
    /// had dropped it, and a page freed twice a second `Freed` for its views. Conformance D4.)
    fn free_any(&mut self, numbers: &[u64]) -> Result<Vec<Backing>, Refusal> {
        let mut named = std::collections::HashSet::with_capacity(numbers.len());
        if let Some(&bad) = numbers.iter().find(|n| !self.pages.get(n).is_some_and(|p| p.state == State::Owned) || !named.insert(**n)) {
            return Err(Refusal::UnknownNumber(bad));
        }
        if let Some(&n) = numbers.iter().find(|n| self.leases.contains_key(n)) {
            crate::loud::fail("DS-2 (C0): a page under a DirectStorage write lease is freed", || format!("page {n:#x}"));
        }
        let mut gone = Vec::new();
        for n in numbers {
            let page = self.pages.get_mut(n).expect("checked");
            page.gen = page.gen.wrapping_add(1);
            if page.views.is_empty() {
                gone.push(self.drop_page(*n));
            } else {
                page.state = State::FreedShown;
                let (gen, backing, views) = (page.gen, page.backing, page.views.clone());
                for v in views {
                    self.record(v, *n, backing, gen, TransitionKind::Freed);
                }
            }
        }
        Ok(gone)
    }

    /// `numbers[i]` shown at `at + i * PAGE` (0: the address shows nothing), in place of what those
    /// addresses showed. Nothing changes if a number is unknown. Returns the backings that became free
    /// (pages freed earlier whose last view this removed).
    pub fn map(&mut self, at: u64, numbers: &[u64]) -> Result<Vec<Backing>, Refusal> {
        if at % PAGE != 0 {
            return Err(Refusal::Unaligned(at));
        }
        if let Some(&bad) = numbers.iter().find(|&&n| n != 0 && !self.pages.get(&n).is_some_and(|p| p.state == State::Owned)) {
            return Err(Refusal::UnknownNumber(bad));
        }
        // The title maps its physical pages only (closure D2).
        if let Some(&bad) = numbers.iter().find(|&&n| n != 0 && self.pages.get(&n).is_some_and(|p| matches!(p.backing, Backing::Chunk(..)))) {
            return Err(Refusal::NotOwner(bad));
        }
        let mut gone = Vec::new();
        for (i, &n) in numbers.iter().enumerate() {
            let addr = at + i as u64 * PAGE;
            if let Some(b) = self.hide(addr) {
                gone.push(b);
            }
            if n != 0 {
                let page = self.pages.get_mut(&n).expect("checked");
                page.views.push(addr);
                page.gen = page.gen.wrapping_add(1);
                let (gen, backing) = (page.gen, page.backing);
                self.at.insert(addr, n);
                self.record(addr, n, backing, gen, TransitionKind::Shown);
            }
        }
        Ok(gone)
    }

    /// `[at, at + len)` shows nothing any more (only these addresses: other views of the same pages stay).
    pub fn unmap(&mut self, at: u64, len: u64) -> Result<Vec<Backing>, Refusal> {
        if at % PAGE != 0 {
            return Err(Refusal::Unaligned(at));
        }
        let mut gone = Vec::new();
        let addrs: Vec<u64> = self.at.range(at..at + len.div_ceil(PAGE) * PAGE).map(|(&a, _)| a).collect();
        // The title's unmap takes its physical pages only; committed memory is umem's
        // (`unmap_committed`): closure D2.
        if let Some(&bad) = addrs.iter().find(|a| self.at.get(a).and_then(|n| self.pages.get(n)).is_some_and(|p| matches!(p.backing, Backing::Chunk(..)))) {
            return Err(Refusal::NotOwner(bad));
        }
        for a in addrs {
            if let Some(b) = self.hide(a) {
                gone.push(b);
            }
        }
        Ok(gone)
    }

    /// umem's decommit or release of committed memory: `[at, at + len)` shows nothing any more; only
    /// committed pages may be there (closure D2: a view of a title page is refused, nothing changes).
    pub fn unmap_committed(&mut self, at: u64, len: u64) -> Result<Vec<Backing>, Refusal> {
        if at % PAGE != 0 {
            return Err(Refusal::Unaligned(at));
        }
        let addrs: Vec<u64> = self.at.range(at..at + len.div_ceil(PAGE) * PAGE).map(|(&a, _)| a).collect();
        if let Some(&bad) = addrs.iter().find(|a| self.at.get(a).and_then(|n| self.pages.get(n)).is_some_and(|p| !matches!(p.backing, Backing::Chunk(..)))) {
            return Err(Refusal::NotOwner(bad));
        }
        Ok(addrs.into_iter().filter_map(|a| self.hide(a)).collect())
    }

    fn hide(&mut self, addr: u64) -> Option<Backing> {
        let n = *self.at.get(&addr)?;
        if self.leases.contains_key(&n) {
            crate::loud::fail("DS-2 (C0): a page under a DirectStorage write lease stops being shown at an address", || format!("page {n:#x} at {addr:#x}"));
        }
        let n = self.at.remove(&addr)?;
        let page = self.pages.get_mut(&n).expect("index names a known page");
        page.views.retain(|&v| v != addr);
        page.gen = page.gen.wrapping_add(1);
        let (gen, backing) = (page.gen, page.backing);
        self.record(addr, n, backing, gen, TransitionKind::Hidden);
        let page = self.pages.get_mut(&n).expect("index names a known page");
        if page.views.is_empty() && page.state == State::FreedShown {
            return Some(self.drop_page(n));
        }
        None
    }

    fn drop_page(&mut self, n: u64) -> Backing {
        let b = self.pages.remove(&n).expect("present").backing;
        self.by_backing.remove(&b);
        self.sync.page_gone(n);
        b
    }

    fn record(&mut self, addr: u64, number: u64, backing: Backing, gen: u32, kind: TransitionKind) {
        xuma_debug::watch::note(addr, PAGE, "mapping", || format!("{kind:?} page {number} gen {gen} {backing:?}, shown at {:x?}", self.pages.get(&number).map(|p| &p.views)));
        self.seq += 1;
        LAST_SEQ.store(self.seq, std::sync::atomic::Ordering::Release);
        let stream = stream_position();
        let born = self.pages.get(&number).map_or(0, |p| p.born);
        match kind {
            TransitionKind::Shown => self.history.entry(addr).or_default().push(stream, born),
            TransitionKind::Hidden => self.history.entry(addr).or_default().push(stream, 0),
            // (The page stays where it is, with its bytes, until its last view goes.)
            TransitionKind::Freed => {}
        }
        if self.watching {
            self.transitions.push(Transition { seq: self.seq, stream, addr, number, backing, gen, born, kind });
        }
    }

    /// From now on transitions are kept for `take_transitions` (one consumer: the renderer's
    /// derived-object registry, M4).
    pub fn watch_transitions(&mut self) {
        self.watching = true;
    }

    /// No consumer any more (after a device loss): nothing is kept from now on.
    pub fn unwatch_transitions(&mut self) {
        self.watching = false;
        self.transitions.clear();
    }

    /// The transitions since the last call, in order.
    pub fn take_transitions(&mut self) -> Vec<Transition> {
        std::mem::take(&mut self.transitions)
    }

    /// The sequence number of the last transition (0: none).
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// The page with this backing shown at `at` as well (in place of what `at` showed): the form the
    /// mapping code uses, which knows backings (sections and pool offsets), not numbers. A page freed
    /// by the title and still shown is shown at one more address too (the title's transient aliases).
    pub fn map_backing(&mut self, at: u64, backing: Backing) -> Result<Vec<Backing>, Refusal> {
        let n = *self.by_backing.get(&backing).ok_or(Refusal::UnknownBacking(backing))?;
        if at % PAGE != 0 {
            return Err(Refusal::Unaligned(at));
        }
        let mut gone = Vec::new();
        if self.at.get(&at) == Some(&n) {
            return Ok(gone);
        }
        if let Some(b) = self.hide(at) {
            gone.push(b);
        }
        let page = self.pages.get_mut(&n).expect("indexed");
        page.views.push(at);
        page.gen = page.gen.wrapping_add(1);
        let gen = page.gen;
        self.at.insert(at, n);
        self.record(at, n, backing, gen, TransitionKind::Shown);
        Ok(gone)
    }

    /// umem's publication of a title view (module note): the title page with this backing is shown
    /// at `at` from now on, in place of what `at` showed. The same page already shown there is left
    /// as it is (no transition, no generation: a part of a split view made again). Pages freed
    /// earlier whose last view this removed wait in `take_released`.
    pub fn show_title(&mut self, at: u64, backing: Backing) -> Result<(), Refusal> {
        if matches!(backing, Backing::Chunk(..)) {
            return Err(Refusal::NotOwner(at));
        }
        if self.at.get(&at).and_then(|n| self.pages.get(n)).is_some_and(|p| matches!(p.backing, Backing::Chunk(..))) {
            return Err(Refusal::NotOwner(at));
        }
        let gone = self.map_backing(at, backing)?;
        self.released.extend(gone);
        Ok(())
    }

    /// umem's publication of the end of title views (module note): `[at, at + len)` shows nothing
    /// any more. The extents over it stay until their owner removes them (`forget_extent`,
    /// `cut_extent`). Pages freed earlier whose last view went wait in `take_released`.
    pub fn hide_title(&mut self, at: u64, len: u64) -> Result<(), Refusal> {
        let gone = self.unmap(at, len)?;
        self.released.extend(gone);
        Ok(())
    }

    /// The title pages that left the ledger in changes umem published, since the last call.
    pub fn take_released(&mut self) -> Vec<Backing> {
        std::mem::take(&mut self.released)
    }

    /// A page of committed virtual memory shown at `at` (memory-ledger.md 6): made the first time its
    /// backing is shown, with an internal number; shown at one more address when it is already known.
    pub fn show_committed(&mut self, at: u64, backing: Backing) -> Result<Vec<Backing>, Refusal> {
        // Committed memory only (closure D2); and over no view of the title's pages.
        if !matches!(backing, Backing::Chunk(..)) {
            return Err(Refusal::NotOwner(at));
        }
        if self.at.get(&at).and_then(|n| self.pages.get(n)).is_some_and(|p| !matches!(p.backing, Backing::Chunk(..))) {
            return Err(Refusal::NotOwner(at));
        }
        // (Before the page is made: a refused call leaves no page behind. Conformance D7.)
        if at % PAGE != 0 {
            return Err(Refusal::Unaligned(at));
        }
        if !self.by_backing.contains_key(&backing) {
            let number = self.next_internal;
            self.next_internal += FRAMES;
            self.by_backing.insert(backing, number);
            self.births += 1;
            self.pages.insert(number, Page { backing, state: State::Owned, gen: 0, born: self.births, views: Vec::new(), allocation: number });
        }
        self.map_backing(at, backing)
    }

    /// The committed memory behind these backings is given back (a decommit or release): pages shown
    /// nowhere go, the others when their last view goes.
    pub fn free_committed(&mut self, backings: &[Backing]) -> Vec<Backing> {
        // (Each page once, and not one given back already and still shown: `free_any` refuses
        // the whole list for those.)
        let mut numbers: Vec<u64> = Vec::new();
        for b in backings.iter().filter(|b| matches!(b, Backing::Chunk(..))) {
            if let Some(&n) = self.by_backing.get(b) {
                if self.pages[&n].state == State::Owned && !numbers.contains(&n) {
                    numbers.push(n);
                }
            }
        }
        self.free_any(&numbers).unwrap_or_default()
    }

    /// DS-2: write leases on `numbers` (pages the ledger knows; others are ignored), held by a
    /// DirectStorage request from the title's Submit to its report.
    pub fn lease(&mut self, numbers: &[u64]) {
        for n in numbers {
            if self.pages.contains_key(n) {
                *self.leases.entry(*n).or_default() += 1;
            }
        }
    }

    /// DS-2: the leases `lease` took on `numbers` go.
    pub fn unlease(&mut self, numbers: &[u64]) {
        for n in numbers {
            if let Some(c) = self.leases.get_mut(n) {
                *c -= 1;
                if *c == 0 {
                    self.leases.remove(n);
                }
            }
        }
    }

    /// Whether page `number` is under a write lease.
    pub fn leased(&self, number: u64) -> bool {
        self.leases.contains_key(&number)
    }

    /// The page number of a backing.
    pub fn number_of(&self, backing: Backing) -> Option<u64> {
        self.by_backing.get(&backing).copied()
    }

    /// Whether the title took away or replaced, after event `position` of its stream was sent,
    /// the page `addr` (any byte of it) showed for that event: `None` when the address shows now
    /// the page it showed then, or showed nothing then (a page that appears under work sent
    /// earlier is not a page taken from it). A change at stream position S applies to the work
    /// of events S and later (memory-interfaces.md 2).
    pub fn changed_after(&self, addr: u64, position: u64) -> Option<Change> {
        let h = self.history.get(&(addr & !(PAGE - 1)))?;
        let changes = &h.changes[..h.len as usize];
        let was = match changes.iter().rev().find(|c| c.0 <= position) {
            Some(c) => c.1,
            None if position < h.dropped => return Some(Change::Unknown),
            None => h.before,
        };
        let now = h.now();
        if was == 0 || was == now {
            return None;
        }
        // The first change after the position that took the page away.
        let at = changes.iter().find(|c| c.0 > position).map_or(0, |c| c.0);
        Some(Change::Changed { was, now, at })
    }

    /// The page number and backing shown at title address `addr` (any byte of the page).
    pub fn shown_at(&self, addr: u64) -> Option<(u64, &Page)> {
        let n = *self.at.get(&(addr & !(PAGE - 1)))?;
        Some((n, &self.pages[&n]))
    }

    /// A mapping of `backings.len()` pages at `base`, page `k` showing `backings[k]`: recorded as one
    /// extent, each page through [`Self::map_backing`]. Refused before anything changes: an
    /// overlap with another extent (the mapping code removes what it replaces first), a backing
    /// no page has. (Until the conformance suite, D6, a page whose backing was unknown was
    /// skipped and the extent recorded over an address showing nothing: the ledger's own
    /// invariant broken by a refused call.) Returns the backings that became free.
    pub fn show_extent(&mut self, base: u64, backings: &[Backing]) -> Result<Vec<Backing>, Refusal> {
        if base % PAGE != 0 {
            return Err(Refusal::Unaligned(base));
        }
        let len = backings.len() as u64 * PAGE;
        if let Some((b, l)) = self.extent_overlapping(base, base + len) {
            return Err(Refusal::ExtentOverlap(b, l));
        }
        if let Some(&b) = backings.iter().find(|b| !self.by_backing.contains_key(b)) {
            return Err(Refusal::UnknownBacking(b));
        }
        // A named page the title freed, still shown: it leaves the ledger if the pages placed
        // before it replace its last view, and could not be shown then.
        for (j, b) in backings.iter().enumerate() {
            let page = &self.pages[&self.by_backing[b]];
            if page.state != State::FreedShown {
                continue;
            }
            let mut views = page.views.clone();
            for (k, other) in backings[..j].iter().enumerate() {
                let at = base + k as u64 * PAGE;
                if other != b {
                    views.retain(|v| *v != at);
                } else if !views.contains(&at) {
                    views.push(at);
                }
                if views.is_empty() {
                    return Err(Refusal::UnknownBacking(*b));
                }
            }
        }
        let mut gone = Vec::new();
        for (k, &b) in backings.iter().enumerate() {
            gone.extend(self.map_backing(base + k as u64 * PAGE, b)?);
        }
        if len > 0 {
            self.extents.insert(base, len);
        }
        Ok(gone)
    }

    /// The extent of a view whose pages umem published (module note): `backings.len()` pages at
    /// `base`, page `k` showing `backings[k]`. Refused, nothing recorded, when it overlaps another
    /// extent or when an address does not show its page (the publication did not happen).
    pub fn record_extent(&mut self, base: u64, backings: &[Backing]) -> Result<(), Refusal> {
        if base % PAGE != 0 {
            return Err(Refusal::Unaligned(base));
        }
        let len = backings.len() as u64 * PAGE;
        if let Some((b, l)) = self.extent_overlapping(base, base + len) {
            return Err(Refusal::ExtentOverlap(b, l));
        }
        for (k, b) in backings.iter().enumerate() {
            let at = base + k as u64 * PAGE;
            if self.shown_at(at).map(|(_, p)| p.backing) != Some(*b) {
                return Err(Refusal::NotShown(at));
            }
        }
        if len > 0 {
            self.extents.insert(base, len);
        }
        Ok(())
    }

    /// The extent at `base` goes; its pages are umem's to hide (module note). Its length; `None`
    /// if no extent starts there.
    pub fn forget_extent(&mut self, base: u64) -> Option<u64> {
        self.extents.remove(&base)
    }

    /// The extent at `base` loses `[cut_from, cut_to)` and keeps the rest as extents of their own
    /// ([`Self::split_extent`] for a view whose pages umem publishes: nothing is hidden here).
    /// False if no extent starts at `base`.
    pub fn cut_extent(&mut self, base: u64, cut_from: u64, cut_to: u64) -> bool {
        let Some(len) = self.extents.remove(&base) else { return false };
        let (from, to) = (cut_from.max(base), cut_to.min(base + len));
        if from >= to {
            self.extents.insert(base, len);
            return true;
        }
        if from > base {
            self.extents.insert(base, from - base);
        }
        if to < base + len {
            self.extents.insert(to, base + len - to);
        }
        true
    }

    /// The extent at `base` after a host operation failed midway on a view whose pages umem
    /// publishes: cut down to the runs of its pages that are still shown (umem's book, and so the
    /// ledger's pages, hold what the operation left). Whether a page of it was gone.
    pub fn trim_extent(&mut self, base: u64) -> bool {
        let Some(len) = self.extents.remove(&base) else { return false };
        let (mut gone, mut run) = (false, None);
        for at in (base..=base + len).step_by(PAGE as usize) {
            let shown = at < base + len && self.at.contains_key(&at);
            gone |= at < base + len && !shown;
            match (run, shown) {
                (None, true) => run = Some(at),
                (Some(start), false) => {
                    self.extents.insert(start, at - start);
                    run = None;
                }
                _ => {}
            }
        }
        gone
    }

    /// The mapping at `base` goes (its pages show nothing): its length and the backings that became
    /// free. `None`: no extent starts at `base`.
    pub fn hide_extent(&mut self, base: u64) -> Option<(u64, Vec<Backing>)> {
        let len = self.extents.remove(&base)?;
        let gone = self.unmap(base, len).unwrap_or_default();
        Some((len, gone))
    }

    /// The mapping at `base` loses `[cut_from, cut_to)` (within it) and keeps the rest: only the cut
    /// pages show nothing now; the parts before and after stay recorded as extents of their own,
    /// their pages untouched (same page, same address: no transition, no generation change). The
    /// host re-makes the kept parts as views of their own; the books do not hide and show them again
    /// (audit step 5, D1: a freed page still shown in a kept part was dropped by the hide and could
    /// not be shown again). Returns the backings that became free, `None` if no extent starts at `base`.
    pub fn split_extent(&mut self, base: u64, cut_from: u64, cut_to: u64) -> Option<Vec<Backing>> {
        let len = *self.extents.get(&base)?;
        let (from, to) = (cut_from.max(base), cut_to.min(base + len));
        if from >= to {
            // A cut outside the extent: nothing to cut (the extent grew or moved to the cut's
            // bounds, over addresses showing nothing: conformance D5).
            return Some(Vec::new());
        }
        self.extents.remove(&base);
        let gone = if from < to { self.unmap(from, to - from).unwrap_or_default() } else { Vec::new() };
        if from > base {
            self.extents.insert(base, from - base);
        }
        if to < base + len {
            self.extents.insert(to, base + len - to);
        }
        Some(gone)
    }

    /// The extent holding `at`: (base, length).
    pub fn extent_at(&self, at: u64) -> Option<(u64, u64)> {
        self.extents.range(..=at).next_back().filter(|(&b, &l)| at < b + l).map(|(&b, &l)| (b, l))
    }

    /// Extents starting in `[from, to)`, in address order.
    pub fn extents_starting_in(&self, from: u64, to: u64) -> Vec<(u64, u64)> {
        if from >= to {
            return Vec::new();
        }
        self.extents.range(from..to).map(|(&b, &l)| (b, l)).collect()
    }

    /// Every extent, in address order.
    pub fn extents(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.extents.iter().map(|(&b, &l)| (b, l))
    }

    fn extent_overlapping(&self, from: u64, to: u64) -> Option<(u64, u64)> {
        self.extent_at(from).or_else(|| self.extents.range(from..to).next().map(|(&b, &l)| (b, l)))
    }

    /// Production C0 check: every address showing a page of the title's physical memory (pool or
    /// section backing) lies in an extent, as the title's mapping calls record them (xmem's
    /// `view_insert`). Committed memory (`Chunk`) has none: umem's blocks are its unit. (The
    /// per-page `map` API, which unit tests use directly, makes no extents.)
    pub fn check_extents_cover(&self) -> Result<(), String> {
        for (&addr, n) in &self.at {
            if !matches!(self.pages[n].backing, Backing::Chunk(..)) && self.extent_at(addr).is_none() {
                return Err(format!("{addr:#x} shows page {n:#x} ({:?}) outside any extent", self.pages[n].backing));
            }
        }
        Ok(())
    }

    /// Every title address the ledger shows a page at, with the page (C0 checks: compared with the
    /// tables of the components that still keep mapping facts).
    pub fn shown(&self) -> impl Iterator<Item = (u64, &Page)> + '_ {
        self.at.iter().map(|(&a, n)| (a, &self.pages[n]))
    }

    pub fn page(&self, number: u64) -> Option<&Page> {
        self.pages.get(&number)
    }

    /// Pages known (allocated, or freed and still shown).
    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Every invariant of C0's data model (tests; STRICT later): the address index and the pages'
    /// view lists agree both ways; a freed page is shown somewhere; numbers are FRAMES-aligned.
    pub fn check(&self) -> Result<(), String> {
        for (&addr, &n) in &self.at {
            let p = self.pages.get(&n).ok_or_else(|| format!("{addr:#x} names unknown page {n:#x}"))?;
            if !p.views.contains(&addr) {
                return Err(format!("{addr:#x} -> {n:#x}, but the page does not list it"));
            }
        }
        if self.by_backing.len() != self.pages.len() {
            return Err(format!("{} backings indexed for {} pages", self.by_backing.len(), self.pages.len()));
        }
        for (&n, p) in &self.pages {
            if self.by_backing.get(&p.backing) != Some(&n) {
                return Err(format!("page {n:#x}'s backing {:?} indexes {:?}", p.backing, self.by_backing.get(&p.backing)));
            }
            if n % FRAMES != 0 {
                return Err(format!("number {n:#x} not a multiple of {FRAMES}"));
            }
            for &v in &p.views {
                if self.at.get(&v) != Some(&n) {
                    return Err(format!("page {n:#x} lists {v:#x}, which shows {:?}", self.at.get(&v)));
                }
            }
            if p.state == State::FreedShown && p.views.is_empty() {
                return Err(format!("page {n:#x} freed and shown nowhere, still kept"));
            }
        }
        let mut end = 0u64;
        for (&b, &l) in &self.extents {
            if b < end {
                return Err(format!("extent {b:#x}+{l:#x} overlaps the one before"));
            }
            end = b + l;
            for k in 0..l / PAGE {
                if !self.at.contains_key(&(b + k * PAGE)) {
                    return Err(format!("extent {b:#x}+{l:#x}: page {:#x} shows nothing", b + k * PAGE));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(i: u64) -> Backing {
        Backing::Pool(i * PAGE)
    }

    #[test]
    fn allocate_map_unmap_free() {
        let mut l = Ledger::new();
        let first = l.allocate(4, pool).unwrap();
        assert_eq!(first, FIRST_NUMBER);
        let p: Vec<u64> = (0..4).map(|i| first + i * FRAMES).collect();
        l.map(0x10_0000_0000, &p).unwrap();
        assert_eq!(l.shown_at(0x10_0001_0004).unwrap().0, p[1]);
        l.check().unwrap();
        assert!(l.unmap(0x10_0000_0000, 2 * PAGE).unwrap().is_empty());
        assert!(l.shown_at(0x10_0000_0000).is_none());
        assert_eq!(l.shown_at(0x10_0002_0000).unwrap().0, p[2]);
        assert_eq!(l.free(&p).unwrap(), vec![pool(0), pool(1)], "pages shown nowhere are free at once");
        assert_eq!(l.len(), 2, "pages still shown wait for their last view");
        let gone = l.unmap(0x10_0000_0000, 4 * PAGE).unwrap();
        assert_eq!(gone, vec![pool(2), pool(3)]);
        assert!(l.is_empty());
        l.check().unwrap();
    }

    /// The title's page recycler (console-semantics.md 1): a page mapped at A goes back to the free list,
    /// is mapped at B, and only then is A unmapped. B must keep it.
    #[test]
    fn transient_alias_then_old_address_unmapped() {
        let mut l = Ledger::new();
        let n = l.allocate(1, pool).unwrap();
        let (a, b) = (0x20_0000_0000u64, 0x30_0000_0000u64);
        l.map(a, &[n]).unwrap();
        let g0 = l.page(n).unwrap().gen;
        l.map(b, &[n]).unwrap();
        assert_eq!(l.page(n).unwrap().views, vec![a, b]);
        l.unmap(a, PAGE).unwrap();
        assert_eq!(l.shown_at(b).unwrap().0, n, "unmapping the old address leaves the new one");
        assert!(l.shown_at(a).is_none());
        assert!(l.page(n).unwrap().gen > g0, "every view change is a new generation");
        l.check().unwrap();
    }

    #[test]
    fn mapping_over_an_address_replaces_only_it() {
        let mut l = Ledger::new();
        let first = l.allocate(2, pool).unwrap();
        let (p, q) = (first, first + FRAMES);
        l.map(0x1000_0000, &[p, p]).unwrap(); // one page at two addresses in one call: an alias
        assert_eq!(l.page(p).unwrap().views.len(), 2);
        l.map(0x1000_0000, &[q]).unwrap();
        assert_eq!(l.shown_at(0x1000_0000).unwrap().0, q);
        assert_eq!(l.page(p).unwrap().views, vec![0x1000_0000 + PAGE], "p keeps its other view");
        l.check().unwrap();
    }

    #[test]
    fn map_by_backing_and_freed_shown_pages() {
        let mut l = Ledger::new();
        let n = l.allocate(2, pool).unwrap();
        l.map_backing(0x7000_0000, pool(1)).unwrap();
        assert_eq!(l.shown_at(0x7000_0000).unwrap().0, n + FRAMES);
        l.free(&[n + FRAMES]).unwrap();
        // Freed and still shown: a second view of it is the title's transient alias (allowed).
        l.map_backing(0x7001_0000, pool(1)).unwrap();
        assert_eq!(l.unmap(0x7000_0000, 2 * PAGE).unwrap(), vec![pool(1)]);
        assert_eq!(l.map_backing(0x7000_0000, pool(1)), Err(Refusal::UnknownBacking(pool(1))));
        l.check().unwrap();
    }

    #[test]
    fn transitions_are_recorded_in_order_once_watched() {
        let mut l = Ledger::new();
        let n = l.allocate(1, pool).unwrap();
        l.map(0x9000_0000, &[n]).unwrap();
        assert!(l.take_transitions().is_empty(), "nothing kept before a consumer watches");
        l.watch_transitions();
        l.map_backing(0x9001_0000, pool(0)).unwrap();
        l.unmap(0x9000_0000, PAGE).unwrap();
        let t = l.take_transitions();
        assert_eq!(t.iter().map(|t| (t.addr, t.kind)).collect::<Vec<_>>(), vec![(0x9001_0000, TransitionKind::Shown), (0x9000_0000, TransitionKind::Hidden)]);
        assert!(t[0].seq < t[1].seq && t[0].gen < t[1].gen);
        assert_eq!(t[1].gen, l.page(n).unwrap().gen);
    }

    #[test]
    fn committed_pages_have_internal_numbers_and_aliases() {
        let mut l = Ledger::new();
        let b = Backing::Chunk(7, 3 * PAGE);
        l.show_committed(0x40_0000_0000, b).unwrap();
        l.show_committed(0x50_0000_0000, b).unwrap();
        let (n, p) = l.shown_at(0x50_0000_0000).unwrap();
        assert!(n >= NUMBER_LIMIT, "an internal number, never one of the title's");
        assert_eq!(p.views, vec![0x40_0000_0000, 0x50_0000_0000]);
        assert!(l.free_committed(&[b]).is_empty(), "still shown: freed when its last view goes");
        // (Committed memory leaves through umem's call: closure D2.)
        l.unmap_committed(0x40_0000_0000, PAGE).unwrap();
        assert_eq!(l.unmap_committed(0x50_0000_0000, PAGE).unwrap(), vec![b]);
        assert!(l.is_empty());
        l.check().unwrap();
    }

    #[test]
    fn one_page_per_backing() {
        let mut l = Ledger::new();
        l.allocate(2, pool).unwrap();
        assert_eq!(l.allocate(1, pool), Err(Refusal::BackingTaken(pool(0))));
        assert_eq!(l.allocate(2, |_| pool(9)), Err(Refusal::BackingTaken(pool(9))));
        l.check().unwrap();
    }

    #[test]
    fn unknown_or_freed_numbers_change_nothing() {
        let mut l = Ledger::new();
        let n = l.allocate(1, pool).unwrap();
        l.map(0x4000_0000, &[n]).unwrap();
        assert_eq!(l.map(0x5000_0000, &[n, 0x77 * FRAMES]), Err(Refusal::UnknownNumber(0x77 * FRAMES)));
        assert!(l.shown_at(0x5000_0000).is_none(), "a refused call maps nothing, partial or otherwise");
        l.free(&[n]).unwrap();
        assert_eq!(l.map(0x6000_0000, &[n]), Err(Refusal::UnknownNumber(n)), "a freed page is not mapped again");
        assert_eq!(l.unmap(0x4000_0001, PAGE), Err(Refusal::Unaligned(0x4000_0001)));
        l.check().unwrap();
    }

    #[test]
    fn numbers_past_the_title_bits_reuse_freed_runs() {
        let mut l = Ledger::new();
        l.next = NUMBER_LIMIT - 2 * FRAMES;
        let a = l.allocate(2, pool).unwrap();
        assert_eq!(a, NUMBER_LIMIT - 2 * FRAMES);
        let b = l.allocate(1, |i| pool(10 + i)).unwrap();
        assert_eq!(b, FIRST_NUMBER, "the lowest free run once the numbers are used up");
        l.free(&[b]).unwrap();
        assert_eq!(l.allocate(1, |i| pool(20 + i)).unwrap(), FIRST_NUMBER);
    }

    /// Random operations against the invariants.
    #[test]
    fn random_operations_keep_the_invariants() {
        let mut l = Ledger::new();
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % n
        };
        let mut owned: Vec<u64> = Vec::new();
        let mut next_backing = 0u64;
        for _ in 0..20_000 {
            match rnd(5) {
                0 => {
                    let base = next_backing;
                    let n = 1 + rnd(4);
                    next_backing += n;
                    let first = l.allocate(n, |i| pool(base + i)).unwrap();
                    let page = l.page(first).unwrap().allocation;
                    owned.extend((0..4).map(|i| page + i * FRAMES).filter(|n| l.page(*n).is_some_and(|p| p.state == State::Owned)));
                    owned.sort_unstable();
                    owned.dedup();
                }
                1 | 2 if !owned.is_empty() => {
                    let n = owned[rnd(owned.len() as u64) as usize];
                    l.map(0x1_0000_0000 + rnd(64) * PAGE, &[n]).unwrap();
                }
                3 => {
                    l.unmap(0x1_0000_0000 + rnd(64) * PAGE, (1 + rnd(3)) * PAGE).unwrap();
                }
                _ if !owned.is_empty() => {
                    let n = owned.swap_remove(rnd(owned.len() as u64) as usize);
                    l.free(&[n]).unwrap();
                }
                _ => {}
            }
        }
        l.check().unwrap();
    }

    /// Extents (remediation step 1): a mapping is one extent over its pages, found by any of its
    /// addresses; an overlapping mapping is refused before anything changes; hiding the extent
    /// hides its pages only; aliases of the same pages at another extent stay.
    #[test]
    fn extents_record_the_mappings() {
        let mut l = Ledger::new();
        l.allocate(4, pool).unwrap();
        let a = 0x20_0000_0000u64;
        let b = a + 0x100_0000;
        let gone = l.show_extent(a, &[pool(0), pool(1), pool(2)]).unwrap();
        assert!(gone.is_empty());
        assert_eq!(l.extent_at(a + 2 * PAGE + 7), Some((a, 3 * PAGE)));
        assert_eq!(l.extent_at(a + 3 * PAGE), None);
        assert!(matches!(l.show_extent(a + PAGE, &[pool(3)]), Err(Refusal::ExtentOverlap(x, _)) if x == a));
        assert!(l.shown_at(a + PAGE).is_some(), "a refused mapping changes nothing");
        l.show_extent(b, &[pool(1), pool(2)]).unwrap();
        l.check().unwrap();
        assert_eq!(l.extents_starting_in(a + 1, b + 1), vec![(b, 2 * PAGE)]);
        let (len, gone) = l.hide_extent(a).unwrap();
        assert_eq!((len, gone.len()), (3 * PAGE, 0));
        assert!(l.shown_at(a).is_none() && l.shown_at(b + PAGE).is_some(), "the alias stays");
        assert_eq!(l.hide_extent(a), None);
        l.check().unwrap();
    }

    /// D1: a mapping split by an unmap of its middle keeps the pages of the parts it keeps, a freed
    /// page among them included (it was dropped by a whole hide and could not be shown again).
    #[test]
    fn a_split_extent_keeps_its_kept_pages_freed_ones_too() {
        let mut l = Ledger::new();
        let first = l.allocate(3, pool).unwrap();
        let a = 0x40_0000_0000u64;
        l.show_extent(a, &[pool(0), pool(1), pool(2)]).unwrap();
        // The title frees the first page while this view still shows it.
        assert!(l.free(&[first]).unwrap().is_empty());
        let gone = l.split_extent(a, a + PAGE, a + 2 * PAGE).unwrap();
        assert!(gone.is_empty());
        assert_eq!(l.extent_at(a), Some((a, PAGE)));
        assert_eq!(l.extent_at(a + 2 * PAGE), Some((a + 2 * PAGE, PAGE)));
        assert!(l.shown_at(a).is_some(), "the freed page still shown in the kept part stays");
        assert!(l.shown_at(a + PAGE).is_none());
        l.check().unwrap();
    }

    /// The two publications of a title view (module note): umem shows and hides the pages, xmem
    /// records the extents over published pages only; a part kept through a split is shown again
    /// without a transition; a freed page whose last view goes waits for its owner.
    #[test]
    fn title_views_are_published_by_page_and_recorded_by_extent() {
        let mut l = Ledger::new();
        let first = l.allocate(3, pool).unwrap();
        l.watch_transitions();
        let a = 0x50_0000_0000u64;
        let backings = [pool(0), pool(1), pool(2)];
        assert_eq!(l.record_extent(a, &backings), Err(Refusal::NotShown(a)), "an extent over pages nobody published");
        for (k, b) in backings.iter().enumerate() {
            l.show_title(a + k as u64 * PAGE, *b).unwrap();
        }
        assert_eq!(l.record_extent(a, &[pool(0), pool(2), pool(1)]), Err(Refusal::NotShown(a + PAGE)), "another page than the one shown");
        l.record_extent(a, &backings).unwrap();
        l.check().unwrap();
        assert_eq!(l.take_transitions().len(), 3);
        // The same pages shown again where they are: nothing changes.
        let gen = l.page(first).unwrap().gen;
        l.show_title(a, pool(0)).unwrap();
        assert!(l.take_transitions().is_empty() && l.page(first).unwrap().gen == gen);
        // A split: the middle page hidden by its publisher, the extent cut by its owner.
        l.free(&[first + FRAMES]).unwrap();
        l.take_transitions();
        l.hide_title(a + PAGE, PAGE).unwrap();
        assert_eq!(l.take_released(), vec![pool(1)], "the freed page went with its last view");
        assert!(l.take_released().is_empty(), "taken once");
        assert!(l.cut_extent(a, a + PAGE, a + 2 * PAGE));
        assert_eq!((l.extent_at(a), l.extent_at(a + 2 * PAGE)), (Some((a, PAGE)), Some((a + 2 * PAGE, PAGE))));
        l.check().unwrap();
        // The end of a view.
        l.hide_title(a, PAGE).unwrap();
        assert_eq!(l.forget_extent(a), Some(PAGE));
        assert_eq!(l.forget_extent(a), None);
        l.check().unwrap();
        // An extent whose pages a failed host operation left partly hidden is cut to what is shown.
        let b = a + 0x100_0000;
        l.allocate(4, |i| pool(10 + i)).unwrap();
        let four = [pool(10), pool(11), pool(12), pool(13)];
        for (k, p) in four.iter().enumerate() {
            l.show_title(b + k as u64 * PAGE, *p).unwrap();
        }
        l.record_extent(b, &four).unwrap();
        assert!(!l.trim_extent(b), "every page shown: nothing to cut");
        l.hide_title(b + PAGE, PAGE).unwrap();
        assert!(l.check().is_err());
        assert!(l.trim_extent(b));
        assert_eq!((l.extent_at(b), l.extent_at(b + PAGE), l.extent_at(b + 3 * PAGE)), (Some((b, PAGE)), None, Some((b + 2 * PAGE, 2 * PAGE))));
        l.check().unwrap();
        l.hide_title(b, 4 * PAGE).unwrap();
        assert!(l.trim_extent(b) && l.trim_extent(b + 2 * PAGE) && l.extent_at(b + 2 * PAGE).is_none());
        l.check().unwrap();
        // Committed memory is not a title view.
        assert_eq!(l.show_title(a, Backing::Chunk(1, 0)), Err(Refusal::NotOwner(a)));
        l.show_committed(a, Backing::Chunk(1, 0)).unwrap();
        assert_eq!(l.show_title(a, pool(0)), Err(Refusal::NotOwner(a)), "a title page shown over committed memory");
        assert_eq!(l.hide_title(a, PAGE), Err(Refusal::NotOwner(a)));
        assert_eq!(Backing::Section(7, 2).nth(3), Backing::Section(7, 5));
        assert_eq!(pool(1).nth(2), pool(3));
    }

    /// `check` finds an extent whose page shows nothing (a page unmapped behind the extent's back).
    #[test]
    fn check_sees_an_extent_with_a_hole() {
        let mut l = Ledger::new();
        l.allocate(2, pool).unwrap();
        let a = 0x30_0000_0000u64;
        l.show_extent(a, &[pool(0), pool(1)]).unwrap();
        l.unmap(a + PAGE, PAGE).unwrap();
        assert!(l.check().is_err());
    }

    /// C0 owner check (closure D2): the title's calls change its physical pages only, umem's
    /// committed-memory calls committed pages only; a refusal changes nothing.
    #[test]
    fn each_kind_of_page_is_changed_by_its_owner_only() {
        let mut l = Ledger::new();
        let title = l.allocate(1, |_| Backing::Pool(0)).unwrap();
        l.map(0x10_0000_0000, &[title]).unwrap();
        l.show_committed(0x20_0000_0000, Backing::Chunk(1, 0)).unwrap();
        let committed = l.number_of(Backing::Chunk(1, 0)).unwrap();
        let before = l.seq();
        assert_eq!(l.free(&[committed]), Err(Refusal::NotOwner(committed)), "the title freed committed memory");
        assert_eq!(l.map(0x10_0001_0000, &[committed]), Err(Refusal::NotOwner(committed)), "the title mapped committed memory");
        assert_eq!(l.unmap_committed(0x10_0000_0000, PAGE), Err(Refusal::NotOwner(0x10_0000_0000)), "umem's unmap took a view of a title page");
        assert_eq!(l.unmap(0x20_0000_0000, PAGE), Err(Refusal::NotOwner(0x20_0000_0000)), "the title's unmap took committed memory");
        assert_eq!(l.show_committed(0x10_0000_0000, Backing::Chunk(1, PAGE)), Err(Refusal::NotOwner(0x10_0000_0000)), "committed memory shown over a title page");
        assert_eq!(l.show_committed(0x30_0000_0000, Backing::Pool(PAGE)), Err(Refusal::NotOwner(0x30_0000_0000)), "a title backing shown as committed memory");
        assert_eq!(l.seq(), before, "a refused change recorded a transition");
        assert!(l.shown_at(0x10_0000_0000).is_some() && l.shown_at(0x20_0000_0000).is_some());
        // The owners' own calls go through.
        l.unmap_committed(0x20_0000_0000, PAGE).unwrap();
        l.free(&[title]).unwrap();
    }

    /// DS-2 (C0): a page under a DirectStorage write lease that the title unmaps or frees is a
    /// rule-32 error; once the lease goes, the same calls are quiet.
    #[test]
    fn a_leased_page_unmapped_or_freed_is_loud() {
        const HIDE: &str = "DS-2 (C0): a page under a DirectStorage write lease stops being shown at an address";
        const FREE: &str = "DS-2 (C0): a page under a DirectStorage write lease is freed";
        let mut l = Ledger::new();
        let n = l.allocate(1, |_| Backing::Pool(0x77_0000)).unwrap();
        l.map(0x77_0000_0000, &[n]).unwrap();
        l.lease(&[n]);
        let (h, f) = (crate::loud::count(HIDE), crate::loud::count(FREE));
        l.unmap(0x77_0000_0000, PAGE).unwrap();
        l.free(&[n]).unwrap();
        assert_eq!((crate::loud::count(HIDE), crate::loud::count(FREE)), (h + 1, f + 1));
        l.unlease(&[n]);
        let m = l.allocate(1, |_| Backing::Pool(0x78_0000)).unwrap();
        l.map(0x78_0000_0000, &[m]).unwrap();
        l.unmap(0x78_0000_0000, PAGE).unwrap();
        assert_eq!(crate::loud::count(HIDE), h + 1, "an unleased page was reported");
    }
}
