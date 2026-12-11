//! The reference model of the page ledger (contract C0, docs/xuma/memory-ledger.md): what the
//! title's pages are and what each title address shows, written from the contract.
//!
//! * A page is one physical identity: its **birth** (a count no other page ever has), its backing
//!   and its number. Numbers and backings are reused by later pages; a birth never is.
//! * An address shows at most one page; a page is shown at any number of addresses.
//! * A page the title freed while an address still shows it stays (freed) until its last view
//!   goes; only then is its backing free.
//! * Every change of what an address shows, and a free of a shown page, is one transition, in
//!   order; a page's generation counts its changes.
//! * A refused call changes nothing.

use std::collections::{BTreeMap, HashMap};
use umem::ledger::{Backing, TransitionKind, FRAMES, NUMBER_LIMIT, PAGE};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MPage {
    pub birth: u64,
    pub backing: Backing,
    pub freed: bool,
    pub gen: u32,
    pub views: Vec<u64>,
}

/// A transition the model expects (the ledger's `Transition` without `seq` and `stream`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MT {
    pub addr: u64,
    pub number: u64,
    pub birth: u64,
    pub gen: u32,
    pub kind: TransitionKind,
}

#[derive(Default, Clone)]
pub struct Model {
    pub pages: HashMap<u64, MPage>,
    pub at: BTreeMap<u64, u64>,
    pub extents: BTreeMap<u64, u64>,
    pub births: u64,
    /// Transitions since the last `take`.
    pub out: Vec<MT>,
    /// Title pages that left in a change umem published (`show_title`, `hide_title`).
    pub released: Vec<Backing>,
}

fn chunk(b: Backing) -> bool {
    matches!(b, Backing::Chunk(..))
}

impl Model {
    pub fn take(&mut self) -> Vec<MT> {
        std::mem::take(&mut self.out)
    }

    pub fn number_of(&self, backing: Backing) -> Option<u64> {
        self.pages.iter().find(|(_, p)| p.backing == backing).map(|(&n, _)| n)
    }

    pub fn shown(&self, addr: u64) -> Option<(u64, &MPage)> {
        let n = *self.at.get(&(addr & !(PAGE - 1)))?;
        Some((n, &self.pages[&n]))
    }

    fn t(&mut self, addr: u64, number: u64, kind: TransitionKind) {
        let p = &self.pages[&number];
        self.out.push(MT { addr, number, birth: p.birth, gen: p.gen, kind });
    }

    fn hide(&mut self, addr: u64) -> Option<Backing> {
        let n = self.at.remove(&addr)?;
        let p = self.pages.get_mut(&n).expect("shown page known");
        p.views.retain(|v| *v != addr);
        p.gen = p.gen.wrapping_add(1);
        self.t(addr, n, TransitionKind::Hidden);
        let p = &self.pages[&n];
        if p.views.is_empty() && p.freed {
            return Some(self.pages.remove(&n).expect("present").backing);
        }
        None
    }

    fn show(&mut self, addr: u64, n: u64) {
        let p = self.pages.get_mut(&n).expect("known");
        p.views.push(addr);
        p.gen = p.gen.wrapping_add(1);
        self.at.insert(addr, n);
        self.t(addr, n, TransitionKind::Shown);
    }

    /// Whether `allocate(n, backing)` is accepted: every backing new and distinct.
    pub fn allocate_ok(&self, backings: &[Backing]) -> bool {
        backings.iter().enumerate().all(|(i, b)| self.number_of(*b).is_none() && !backings[..i].contains(b))
    }

    /// The ledger gave `first` for these backings: the numbers' own contract, then the pages.
    pub fn allocated(&mut self, first: u64, backings: &[Backing]) -> Result<(), String> {
        for (i, &b) in backings.iter().enumerate() {
            let n = first + i as u64 * FRAMES;
            if n % FRAMES != 0 || n == 0 {
                return Err(format!("number {n:#x} is not a non-zero multiple of {FRAMES}"));
            }
            if n >= NUMBER_LIMIT {
                return Err(format!("number {n:#x} given to the title passes its 21 bits ({NUMBER_LIMIT:#x})"));
            }
            if self.pages.contains_key(&n) {
                return Err(format!("number {n:#x} given out while a page still has it"));
            }
            self.births += 1;
            self.pages.insert(n, MPage { birth: self.births, backing: b, freed: false, gen: 0, views: Vec::new() });
        }
        Ok(())
    }

    /// The title frees pages. Refused, nothing changed: a number that names no page of the
    /// title's (unknown, freed already, committed memory) or named twice.
    pub fn free(&mut self, numbers: &[u64]) -> Result<Vec<Backing>, ()> {
        let ok = numbers.iter().enumerate().all(|(i, n)| self.pages.get(n).is_some_and(|p| !p.freed && !chunk(p.backing)) && !numbers[..i].contains(n));
        if !ok {
            return Err(());
        }
        Ok(self.free_known(numbers))
    }

    fn free_known(&mut self, numbers: &[u64]) -> Vec<Backing> {
        let mut gone = Vec::new();
        for &n in numbers {
            let p = self.pages.get_mut(&n).expect("checked");
            p.gen = p.gen.wrapping_add(1);
            if p.views.is_empty() {
                gone.push(self.pages.remove(&n).expect("present").backing);
            } else {
                p.freed = true;
                for v in p.views.clone() {
                    self.t(v, n, TransitionKind::Freed);
                }
            }
        }
        gone
    }

    /// `numbers[i]` at `at + i * PAGE` (0: nothing). Refused: unaligned, a number that is not a
    /// page the title owns.
    pub fn map(&mut self, at: u64, numbers: &[u64]) -> Result<Vec<Backing>, ()> {
        if at % PAGE != 0 || numbers.iter().any(|n| *n != 0 && !self.pages.get(n).is_some_and(|p| !p.freed && !chunk(p.backing))) {
            return Err(());
        }
        let mut gone = Vec::new();
        for (i, &n) in numbers.iter().enumerate() {
            let addr = at + i as u64 * PAGE;
            gone.extend(self.hide(addr));
            if n != 0 {
                self.show(addr, n);
            }
        }
        Ok(gone)
    }

    /// The title's unmap. Refused: unaligned, committed memory in the range.
    pub fn unmap(&mut self, at: u64, len: u64) -> Result<Vec<Backing>, ()> {
        self.unmap_where(at, len, |b| !chunk(b))
    }

    /// umem's decommit. Refused: unaligned, a title page in the range.
    pub fn unmap_committed(&mut self, at: u64, len: u64) -> Result<Vec<Backing>, ()> {
        self.unmap_where(at, len, chunk)
    }

    fn unmap_where(&mut self, at: u64, len: u64, allowed: impl Fn(Backing) -> bool) -> Result<Vec<Backing>, ()> {
        if at % PAGE != 0 {
            return Err(());
        }
        let addrs: Vec<u64> = self.at.range(at..at + len.div_ceil(PAGE) * PAGE).map(|(&a, _)| a).collect();
        if addrs.iter().any(|a| !allowed(self.pages[&self.at[a]].backing)) {
            return Err(());
        }
        Ok(addrs.into_iter().filter_map(|a| self.hide(a)).collect())
    }

    /// The page with this backing shown at `at` too. The same page there already: nothing.
    pub fn map_backing(&mut self, at: u64, backing: Backing) -> Result<Vec<Backing>, ()> {
        let Some(n) = self.number_of(backing) else { return Err(()) };
        if at % PAGE != 0 {
            return Err(());
        }
        if self.at.get(&at) == Some(&n) {
            return Ok(Vec::new());
        }
        let gone: Vec<Backing> = self.hide(at).into_iter().collect();
        self.show(at, n);
        Ok(gone)
    }

    /// umem's publication of a title view. Refused: committed memory named or replaced.
    pub fn show_title(&mut self, at: u64, backing: Backing) -> Result<(), ()> {
        if chunk(backing) || self.shown(at).is_some_and(|(_, p)| chunk(p.backing)) {
            return Err(());
        }
        let gone = self.map_backing(at, backing)?;
        self.released.extend(gone);
        Ok(())
    }

    pub fn hide_title(&mut self, at: u64, len: u64) -> Result<(), ()> {
        let gone = self.unmap(at, len)?;
        self.released.extend(gone);
        Ok(())
    }

    /// Committed memory shown at `at`. `number`: the one the ledger gave if the backing is new
    /// (internal: never one of the title's). Refused: a title backing, a title page replaced.
    pub fn show_committed(&mut self, at: u64, backing: Backing, number: impl FnOnce() -> Option<u64>) -> Result<Vec<Backing>, String> {
        if !chunk(backing) || self.shown(at).is_some_and(|(_, p)| !chunk(p.backing)) || at % PAGE != 0 {
            return Err(String::new());
        }
        if self.number_of(backing).is_none() {
            let n = number().ok_or("the ledger does not know the committed page it accepted")?;
            if n < NUMBER_LIMIT || self.pages.contains_key(&n) {
                return Err(format!("committed page given number {n:#x}: one of the title's, or taken"));
            }
            self.births += 1;
            self.pages.insert(n, MPage { birth: self.births, backing, freed: false, gen: 0, views: Vec::new() });
        }
        self.map_backing(at, backing).map_err(|_| String::new())
    }

    /// Committed memory given back: known committed backings only; the others are ignored.
    pub fn free_committed(&mut self, backings: &[Backing]) -> Vec<Backing> {
        let mut numbers: Vec<u64> = Vec::new();
        for b in backings.iter().filter(|b| chunk(**b)) {
            if let Some(n) = self.number_of(*b) {
                if !self.pages[&n].freed && !numbers.contains(&n) {
                    numbers.push(n);
                }
            }
        }
        self.free_known(&numbers)
    }

    fn extent_overlapping(&self, from: u64, to: u64) -> bool {
        self.extents.iter().any(|(&b, &l)| b < to && from < b + l)
    }

    /// A mapping call on a section of its own: pages and extent together. Refused: unaligned,
    /// over another extent, a backing no page has (nothing changes).
    pub fn show_extent(&mut self, base: u64, backings: &[Backing]) -> Result<Vec<Backing>, ()> {
        let len = backings.len() as u64 * PAGE;
        if base % PAGE != 0 || self.extent_overlapping(base, base + len) || backings.iter().any(|b| self.number_of(*b).is_none()) {
            return Err(());
        }
        // All or nothing: a page freed earlier whose last view the pages placed before it
        // replace is gone when its turn comes.
        let before = self.clone();
        let mut gone = Vec::new();
        for (k, &b) in backings.iter().enumerate() {
            match self.map_backing(base + k as u64 * PAGE, b) {
                Ok(g) => gone.extend(g),
                Err(()) => {
                    *self = before;
                    return Err(());
                }
            }
        }
        if len > 0 {
            self.extents.insert(base, len);
        }
        Ok(gone)
    }

    pub fn record_extent(&mut self, base: u64, backings: &[Backing]) -> Result<(), ()> {
        let len = backings.len() as u64 * PAGE;
        if base % PAGE != 0 || self.extent_overlapping(base, base + len) {
            return Err(());
        }
        if backings.iter().enumerate().any(|(k, b)| self.shown(base + k as u64 * PAGE).map(|(_, p)| p.backing) != Some(*b)) {
            return Err(());
        }
        if len > 0 {
            self.extents.insert(base, len);
        }
        Ok(())
    }

    pub fn hide_extent(&mut self, base: u64) -> Option<(u64, Vec<Backing>)> {
        let len = self.extents.remove(&base)?;
        let gone = self.unmap(base, len).unwrap_or_default();
        Some((len, gone))
    }

    pub fn forget_extent(&mut self, base: u64) -> Option<u64> {
        self.extents.remove(&base)
    }

    fn cut(&mut self, base: u64, from: u64, to: u64) -> Option<(u64, u64)> {
        let len = self.extents.remove(&base)?;
        let (from, to) = (from.max(base), to.min(base + len));
        if from >= to {
            self.extents.insert(base, len);
            return Some((from, from));
        }
        if from > base {
            self.extents.insert(base, from - base);
        }
        if to < base + len {
            self.extents.insert(to, base + len - to);
        }
        Some((from, to))
    }

    pub fn cut_extent(&mut self, base: u64, from: u64, to: u64) -> bool {
        self.cut(base, from, to).is_some()
    }

    pub fn split_extent(&mut self, base: u64, from: u64, to: u64) -> Option<Vec<Backing>> {
        let (from, to) = self.cut(base, from, to)?;
        Some(if from < to { self.unmap(from, to - from).unwrap_or_default() } else { Vec::new() })
    }

    /// The model's own invariants (a check of the checker).
    pub fn check(&self) -> Result<(), String> {
        for (&a, &n) in &self.at {
            if !self.pages.get(&n).is_some_and(|p| p.views.contains(&a)) {
                return Err(format!("model: {a:#x} -> {n:#x} not listed by the page"));
            }
        }
        for (n, p) in &self.pages {
            if p.freed && p.views.is_empty() {
                return Err(format!("model: page {n:#x} freed, shown nowhere, kept"));
            }
        }
        Ok(())
    }
}
