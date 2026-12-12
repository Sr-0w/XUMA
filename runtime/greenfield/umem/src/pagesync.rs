//! Synchronisation marks of the title's physical pages (contracts C0 and C8.7; PLAN.md "C8
//! CPU-store coherence", step 3): whether a CPU write into a page must first wait for the renderer
//! is a fact of the **page**, kept in the ledger with the page and shared by every address that
//! shows it. A writer resolves what it is about to write to pages (an address through the ledger,
//! a DirectStorage page list by its numbers) and asks here; no component keeps the answer by
//! address. (Until 2026-12-07 the PE side kept three bit sets by the virtual 64 KiB block of the
//! texture's own address, and looked the other views up in a mapping book of its own:
//! docs/xuma/c8-store-audit.md section 1, the first broken link.)
//!
//! Two marks:
//! * **written**: a texture copy the GPU writes is made from the page. Set by the renderer for the
//!   pages its copy showed at the renderer's position ([`crate::derived::sync_written`]), under an
//!   owner token, and taken away by that token when the copy goes ([`written_end`]). Page numbers
//!   are given out again after a free, so a count per number could be changed by a stale owner;
//!   a token names exactly what it marked.
//! * **early**: a list the title executed writes a texture over the page on the GPU, and the
//!   renderer, behind the title, has not reached that Execute yet. Set by the PE side at the
//!   Execute with its stream position ([`early`]), cleared when the renderer acknowledges a later
//!   position ([`acknowledged`]): an older acknowledgement never clears a newer mark (step 4).
//!
//! A page that leaves the ledger loses its marks with it (`Ledger::drop_page`): the next page
//! under that number starts clean.
//!
//! Lock: the ledger's (the last of the order registry -> state -> ledger). [`any`] is one atomic
//! load for the callers that must not take a lock when nothing is marked (the write-fault handler).

use crate::ledger::{self, Ledger, PAGE};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The marks of a ledger's pages (module note).
#[derive(Default)]
pub struct Marks {
    /// Page number -> the owners (GPU-written copies) made from it.
    written: HashMap<u64, Vec<u64>>,
    /// Owner -> the pages it marked.
    owners: HashMap<u64, Vec<u64>>,
    /// Page number -> the stream position of the latest Execute that writes it on the GPU.
    early: HashMap<u64, u64>,
}

impl Marks {
    /// The page left the ledger.
    pub(crate) fn page_gone(&mut self, number: u64) {
        if let Some(owners) = self.written.remove(&number) {
            for o in owners {
                if let Some(pages) = self.owners.get_mut(&o) {
                    pages.retain(|p| *p != number);
                }
            }
        }
        self.early.remove(&number);
    }

    fn marked(&self) -> usize {
        self.written.len() + self.early.len()
    }
}

/// One page (or part of one) whose write waits for the renderer first: its number and the bytes
/// of it the write touches (offset in the page, length).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owed {
    pub number: u64,
    pub offset: u32,
    pub len: u32,
}

/// What the marks say of the page an address shows (diagnostics: the C8 trace, error texts).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    /// The page's number (0: the address shows no page).
    pub number: u64,
    pub written: bool,
    pub early: Option<u64>,
    /// How many addresses show the page.
    pub views: usize,
}

impl Ledger {
    /// The copy `owner` is GPU-written from now on and was made from pages `numbers`: a CPU write
    /// into one of them is synchronised first, through whatever address it is made. Numbers the
    /// ledger does not know are left out (no page, no write). An owner marks once: a second call
    /// adds pages.
    pub fn sync_written(&mut self, owner: u64, numbers: &[u64]) {
        for &n in numbers {
            if self.page(n).is_none() {
                continue;
            }
            let owners = self.sync.written.entry(n).or_default();
            if !owners.contains(&owner) {
                owners.push(owner);
                self.sync.owners.entry(owner).or_default().push(n);
            }
        }
    }

    /// The copy `owner` is gone (or no longer GPU-written): its marks go, wherever its pages are
    /// shown now.
    pub fn sync_written_end(&mut self, owner: u64) {
        for n in self.sync.owners.remove(&owner).unwrap_or_default() {
            if let Some(owners) = self.sync.written.get_mut(&n) {
                owners.retain(|o| *o != owner);
                if owners.is_empty() {
                    self.sync.written.remove(&n);
                }
            }
        }
    }

    /// The title executed, at stream position `position`, a list that writes `[at, at + len)` on
    /// the GPU: the pages those addresses show now carry an early mark of that position (the
    /// latest one stays). How many pages were marked.
    pub fn sync_early(&mut self, at: u64, len: u64, position: u64) -> usize {
        if len == 0 {
            return 0;
        }
        let mut marked = 0;
        let mut a = at & !(PAGE - 1);
        while a < at.saturating_add(len) {
            if let Some((n, _)) = self.shown_at(a) {
                let p = self.sync.early.entry(n).or_insert(0);
                *p = (*p).max(position);
                marked += 1;
            }
            a += PAGE;
        }
        marked
    }

    /// The renderer handled every Execute before stream position `position` and set its own marks
    /// for the copies they write: the early marks of earlier positions go, later ones stay.
    pub fn sync_acknowledged(&mut self, position: u64) {
        self.sync.early.retain(|_, p| *p >= position);
    }

    /// Whether a CPU write into page `number` waits for the renderer first.
    pub fn sync_owed_number(&self, number: u64) -> bool {
        self.sync.written.contains_key(&number) || self.sync.early.contains_key(&number)
    }

    /// The marked pages among those `[at, at + len)` shows now, each with the bytes of it the
    /// range covers, in address order.
    pub fn sync_owed(&self, at: u64, len: u64) -> Vec<Owed> {
        let mut out = Vec::new();
        let end = at.saturating_add(len);
        let mut a = at;
        while a < end {
            let page = a & !(PAGE - 1);
            let n = (page + PAGE).min(end) - a;
            if let Some((number, _)) = self.shown_at(page).filter(|(number, _)| self.sync_owed_number(*number)) {
                out.push(Owed { number, offset: (a - page) as u32, len: n as u32 });
            }
            a += n;
        }
        out
    }

    /// The same for bytes `[offset, offset + len)` of the run of pages `numbers` (a DirectStorage
    /// page list): by number, whether or not any address shows them.
    pub fn sync_owed_pages(&self, numbers: &[u64], offset: u64, len: u64) -> Vec<Owed> {
        let mut out = Vec::new();
        let (mut at, end) = (offset, offset.saturating_add(len));
        while at < end {
            let (i, within) = ((at / PAGE) as usize, at % PAGE);
            let n = (PAGE - within).min(end - at);
            if let Some(&number) = numbers.get(i).filter(|n| self.sync_owed_number(**n)) {
                out.push(Owed { number, offset: within as u32, len: n as u32 });
            }
            at += n;
        }
        out
    }

    /// Where the title sees bytes `[offset, offset + len)` of the run of pages `numbers` now:
    /// runs (address, bytes) in address order, byte for byte (a write into the pages through a
    /// view of the runtime's own lands at each of them). Empty if no address shows them.
    pub fn views_of_run(&self, numbers: &[u64], offset: u64, len: u64) -> Vec<(u64, u64)> {
        let mut pieces: Vec<(u64, u64)> = Vec::new();
        let (mut at, end) = (offset, offset.saturating_add(len));
        while at < end {
            let (i, within) = ((at / PAGE) as usize, at % PAGE);
            let n = (PAGE - within).min(end - at);
            if let Some(page) = numbers.get(i).and_then(|&number| self.page(number)) {
                pieces.extend(page.views.iter().map(|&view| (view + within, n)));
            }
            at += n;
        }
        pieces.sort_unstable();
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for (at, bytes) in pieces {
            match runs.last_mut() {
                Some((start, n)) if *start + *n == at => *n += bytes,
                _ => runs.push((at, bytes)),
            }
        }
        runs
    }

    /// The marks of the page `at` shows.
    pub fn sync_state(&self, at: u64) -> State {
        match self.shown_at(at) {
            Some((number, page)) => State { number, written: self.sync.written.contains_key(&number), early: self.sync.early.get(&number).copied(), views: page.views.len() },
            None => State::default(),
        }
    }

    /// Every address that shows the page `at` shows (its own page-aligned address among them;
    /// empty: no page there).
    pub fn views_at(&self, at: u64) -> Vec<u64> {
        self.shown_at(at).map(|(_, p)| p.views.clone()).unwrap_or_default()
    }
}

/// Marked pages of the process's ledger: the lock-free answer to "is anything marked at all".
static MARKED: AtomicUsize = AtomicUsize::new(0);
static OWNERS: AtomicU64 = AtomicU64::new(0);

fn with<R>(f: impl FnOnce(&mut Ledger) -> R) -> R {
    let mut l = ledger::lock();
    let r = f(&mut l);
    MARKED.store(l.sync.marked(), Ordering::Release);
    r
}

/// The process's ledger changed its marks under a lock the caller holds (the registry's
/// [`crate::derived::sync_written`]).
pub(crate) fn changed(ledger: &Ledger) {
    MARKED.store(ledger.sync.marked(), Ordering::Release);
}

/// A new owner token (one per GPU-written copy that marks pages).
pub fn new_owner() -> u64 {
    OWNERS.fetch_add(1, Ordering::Relaxed) + 1
}

/// Whether any page of the process's ledger carries a mark (one atomic load).
pub fn any() -> bool {
    MARKED.load(Ordering::Acquire) != 0
}

/// See [`Ledger::sync_written_end`], on the process's ledger.
pub fn written_end(owner: u64) {
    // Its pages' read guards go with the next arming of what is still ahead.
    RELEASES.fetch_add(1, Ordering::AcqRel);
    with(|l| l.sync_written_end(owner));
}

/// See [`Ledger::sync_early`], on the process's ledger.
pub fn early(at: u64, len: u64, position: u64) -> usize {
    with(|l| l.sync_early(at, len, position))
}

/// See [`Ledger::sync_acknowledged`], on the process's ledger.
pub fn acknowledged(position: u64) {
    if any() {
        with(|l| l.sync_acknowledged(position));
    }
}

/// See [`Ledger::sync_owed`], on the process's ledger (nothing, without the lock, while no page
/// is marked).
pub fn owed(at: u64, len: u64) -> Vec<Owed> {
    if !any() || len == 0 {
        return Vec::new();
    }
    ledger::lock().sync_owed(at, len)
}

/// See [`Ledger::sync_owed_pages`], on the process's ledger.
pub fn owed_pages(numbers: &[u64], offset: u64, len: u64) -> Vec<Owed> {
    if !any() || len == 0 {
        return Vec::new();
    }
    ledger::lock().sync_owed_pages(numbers, offset, len)
}

/// See [`Ledger::sync_state`], on the process's ledger.
pub fn state(at: u64) -> State {
    ledger::lock().sync_state(at)
}

/// Where the title sees the bytes of `pages` now: (address, bytes) runs at every address that
/// shows each page ([`Ledger::views_of_run`] per page), in address order.
pub fn views_of_pages(pages: &[Owed]) -> Vec<(u64, u64)> {
    let l = ledger::lock();
    let mut out: Vec<(u64, u64)> = pages.iter().flat_map(|p| l.views_of_run(&[p.number], u64::from(p.offset), u64::from(p.len))).collect();
    out.sort_unstable();
    out
}

/// The PE side's read guards (M18, xuma-gpu-vk watch/readguard.rs): given every view of the pages
/// of a copy that is ahead of its title memory, it takes their CPU access away until a read or a
/// write is synchronised. Set once by the PE side; unset in processes without it (tests).
static READ_HOOK: std::sync::OnceLock<fn(&[(u64, u64)])> = std::sync::OnceLock::new();
/// Counts the times pages armed for reads were given back (a synchronised read, a mark that
/// ended): the renderer arms its copies again after a change of it.
static RELEASES: AtomicU64 = AtomicU64::new(0);

/// Sets the read-guard hook (once).
pub fn set_read_hook(f: fn(&[(u64, u64)])) {
    let _ = READ_HOOK.set(f);
}

/// See [`RELEASES`].
pub fn releases() -> u64 {
    RELEASES.load(Ordering::Acquire)
}

/// A read guard was given back (the PE side, after the synchronisation of a read).
pub fn read_released() {
    RELEASES.fetch_add(1, Ordering::AcqRel);
}

/// The copy `owner` marked (`sync_written`) is ahead of its title memory: every view of its pages
/// is armed for reads (the hook), so that a CPU read waits for its write-back (C3, C8.7).
pub fn read_guard(owner: u64) {
    let Some(hook) = READ_HOOK.get() else { return };
    let views: Vec<(u64, u64)> = {
        let l = ledger::lock();
        let numbers = l.sync.owners.get(&owner).cloned().unwrap_or_default();
        numbers.iter().flat_map(|&n| l.views_of_run(&[n], 0, PAGE)).collect()
    };
    if !views.is_empty() {
        hook(&views);
    }
}

/// See [`Ledger::views_at`], on the process's ledger.
pub fn views_at(at: u64) -> Vec<u64> {
    ledger::lock().views_at(at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::Backing;

    fn pages(l: &mut Ledger, n: u64, id: u64) -> Vec<u64> {
        let first = l.allocate(n, |i| Backing::Section(id, i)).unwrap();
        (0..n).map(|i| first + i * ledger::FRAMES).collect()
    }

    /// C8 step 3: the mark is the page's. A copy made through one address marks the page; a write
    /// through any other address that shows the page owes the synchronisation, and a write
    /// through an address that shows another page does not.
    #[test]
    fn every_view_of_a_marked_page_owes_the_synchronisation() {
        let mut l = Ledger::new();
        let n = pages(&mut l, 3, 1);
        let (own, alias, other) = (0x1000_0000u64, 0x2000_0000u64, 0x3000_0000u64);
        l.map(own, &n[..2]).unwrap();
        l.map(alias, &n[1..2]).unwrap();
        l.map(other, &n[2..]).unwrap();
        assert!(l.sync_owed(own, 2 * PAGE).is_empty() && l.sync_owed(alias, PAGE).is_empty());
        // The copy at `own + PAGE` is GPU-written: it marks the page that address shows.
        l.sync_written(7, &n[1..2]);
        assert_eq!(l.sync_owed(own, 2 * PAGE), vec![Owed { number: n[1], offset: 0, len: PAGE as u32 }]);
        assert_eq!(l.sync_owed(alias + 0x100, 0x40), vec![Owed { number: n[1], offset: 0x100, len: 0x40 }], "a store through the other view of the page");
        assert!(l.sync_owed(other, PAGE).is_empty(), "another page");
        assert_eq!(l.sync_state(alias), State { number: n[1], written: true, early: None, views: 2 });
        // A view mapped after the mark shows a marked page from its first instant.
        let late = 0x4000_0000u64;
        l.map(late, &n[1..2]).unwrap();
        assert_eq!(l.sync_owed(late + PAGE - 1, 1).len(), 1);
        // The address the copy was made through is unmapped: the page is still marked, through
        // the views that stay.
        l.unmap(own, 2 * PAGE).unwrap();
        assert_eq!(l.sync_owed(alias, 1).len(), 1);
        assert_eq!(l.views_of_run(&[n[2], n[1]], PAGE - 8, 16), vec![(alias, 8), (other + PAGE - 8, 8), (late, 8)], "where the title sees a write into the pages");
        // By number, for a writer that names pages (a DirectStorage list), in the list's order.
        assert_eq!(l.sync_owed_pages(&[n[2], n[1]], PAGE - 8, 16), vec![Owed { number: n[1], offset: 0, len: 8 }]);
        // The copy goes: so does the mark, at every view.
        l.sync_written_end(7);
        assert!(l.sync_owed(alias, PAGE).is_empty() && l.sync_owed(late, PAGE).is_empty());
    }

    /// Two copies made from one page: the page stays marked until the last one goes. A partial
    /// page: a copy over part of a page marks the page (the unit of a guard and of a store's
    /// report), and the range a writer names is clipped to the bytes it touches.
    #[test]
    fn a_page_stays_marked_until_its_last_copy_goes() {
        let mut l = Ledger::new();
        let n = pages(&mut l, 2, 2);
        l.map(0x5000_0000, &n).unwrap();
        l.sync_written(1, &n[..1]);
        l.sync_written(2, &n);
        l.sync_written(2, &n); // once
        l.sync_written_end(1);
        assert_eq!(l.sync_owed(0x5000_0000 + PAGE - 4, 8), vec![Owed { number: n[0], offset: (PAGE - 4) as u32, len: 4 }, Owed { number: n[1], offset: 0, len: 4 }]);
        l.sync_written_end(2);
        assert!(l.sync_owed(0x5000_0000, 2 * PAGE).is_empty());
        // An owner the ledger never saw, and a page it does not know: nothing.
        l.sync_written_end(99);
        l.sync_written(3, &[0x77_0000]);
        assert!(!l.sync_owed_number(0x77_0000));
    }

    /// Step 4: an early mark is placed by page at the Execute and stays until a later position is
    /// acknowledged; an acknowledgement of an earlier position clears nothing.
    #[test]
    fn an_early_mark_is_the_pages_and_goes_with_a_later_acknowledgement() {
        let mut l = Ledger::new();
        let n = pages(&mut l, 1, 3);
        let (own, alias) = (0x6000_0000u64, 0x7000_0000u64);
        l.map(own, &n).unwrap();
        l.map(alias, &n).unwrap();
        assert_eq!(l.sync_early(own + 0x10, 0x20, 100), 1);
        assert_eq!(l.sync_early(0x7fff_0000, PAGE, 100), 0, "an address that shows no page marks nothing");
        assert_eq!(l.sync_owed(alias, 1).len(), 1, "through the other view too");
        l.sync_acknowledged(100);
        assert_eq!(l.sync_state(alias).early, Some(100), "the renderer answered a synchronisation sent before that Execute");
        l.sync_early(alias, PAGE, 150);
        l.sync_acknowledged(120);
        assert_eq!(l.sync_state(own).early, Some(150), "the latest Execute stays");
        l.sync_acknowledged(151);
        assert!(l.sync_owed(own, PAGE).is_empty());
    }

    /// A page that leaves the ledger takes its marks with it: the page that gets its number next
    /// is not marked, and the old owner's end does not touch it.
    #[test]
    fn the_marks_of_a_page_end_with_the_page() {
        let mut l = Ledger::new();
        let n = pages(&mut l, 1, 4);
        l.map(0x8000_0000, &n).unwrap();
        l.sync_written(5, &n);
        l.sync_early(0x8000_0000, PAGE, 9);
        // Freed while shown: still the page, still marked (the title's recycler writes it yet).
        l.free(&n).unwrap();
        assert!(l.sync_owed_number(n[0]));
        l.unmap(0x8000_0000, PAGE).unwrap();
        assert!(!l.sync_owed_number(n[0]) && l.sync.marked() == 0);
        l.sync_written_end(5);
        assert!(l.sync.owners.is_empty() && l.sync.written.is_empty());
    }
}
