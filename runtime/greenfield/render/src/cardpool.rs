//! Card memory of GPU-written targets keyed by the title's physical pages (docs/xuma/audit/memory.md
//! M20, E3).
//!
//! On the console the title's transient targets are views of one pool of 64 KiB physical pages: a
//! page-mapping batch gives a target's virtual range pool pages, from a free list, in any order
//! (xr85: no target's pages formed one increasing run), and frame after frame the title gives the
//! same pages, in the same order, to its targets again. Targets over the same physical pages are
//! the same memory. Natively a target binds plain (never sparse: sparse targets lose their depth
//! metadata and colour speed, xr-target-probe 574bf3a), so:
//! * the card memory is keyed by the target's **ordered list of physical pages** (the ledger's
//!   backing of each 64 KiB of its title range): a target whose list is exactly the list of an
//!   allocation made already binds there, at offset 0. Inside the allocation the bytes stand in
//!   the list's order, so two images over the same list alias exactly what the console aliases:
//!   the same target made again over the same pages, another format over the same pages;
//! * a list met for the first time gets an allocation of its own (the list's bytes, or what the
//!   image needs if more); a list that shares some pages with another allocation but is not the
//!   same list keeps its own memory, counted ([`PoolStats::overlap`]): that is the duplication
//!   left;
//! * content across aliases is undefined (the title discards before the first use: E3), so
//!   sharing card bytes is a memory saving, never a correctness need. What correctness needs is
//!   that two images share card bytes only while both still show those pages: an allocation is
//!   taken only when every holder still shows its list (the caller says, `still_shows`);
//!   otherwise another allocation for the same list, counted;
//! * a holder is a ticket of its own (an image id may be made again before its old image ended);
//!   an allocation goes back once its last holder let go and the GPU passed it (the caller's
//!   retirement, by timeline).
//!
//! Pure bookkeeping (no device): the renderer makes the allocations it asks for and binds.

use std::collections::HashMap;

/// A page of the title's physical memory (64 KiB), as the ledger names it.
pub type Page = umem::ledger::Backing;

/// A page's bytes.
pub const PAGE: u64 = 64 << 10;

/// One card allocation standing for an ordered list of pages, and its holders.
#[derive(Debug)]
struct Alloc {
    pages: Box<[Page]>,
    /// The allocation's handle (the caller's, opaque here), memory type and bytes.
    memory: u64,
    ty: u32,
    size: u64,
    /// (ticket, image id).
    holders: Vec<(u64, u64)>,
}

/// Where a target is placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placed {
    /// At offset 0 of an allocation made already: its handle; the holder (allocation, ticket).
    Shared { memory: u64, holder: Holder },
    /// A new allocation of `size` bytes is to be made (then [`CardPool::made`]).
    New { size: u64 },
}

/// A holder of an allocation: the allocation and a ticket of its own (an image id may be made
/// again before its old image ended).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Holder {
    alloc: u64,
    ticket: u64,
}

/// Counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Targets bound in an allocation made already, and allocations made (count, bytes).
    pub shared: u64,
    pub made: (u64, u64),
    /// New allocations for a list one already stands for: a holder of it shows other pages now
    /// (a remap), the image needs more bytes, or another memory type.
    pub beside_moved: u64,
    pub beside_size: u64,
    pub beside_type: u64,
    /// New allocations whose list meets another allocation's pages without being its list: the
    /// pages held twice on the card (count, bytes of the new allocation).
    pub overlap: (u64, u64),
    pub freed: u64,
}

#[derive(Default)]
pub struct CardPool {
    allocs: HashMap<u64, Alloc>,
    /// The allocations standing for each list (several only when one could not be shared).
    by_list: HashMap<Box<[Page]>, Vec<u64>>,
    /// In how many allocations each page is.
    pages: HashMap<Page, u32>,
    next_alloc: u64,
    next_ticket: u64,
    pub stats: PoolStats,
}

impl CardPool {
    /// Where image `id` over the pages `list` binds; it needs `size` bytes of a memory type in
    /// `type_bits`. `still_shows(holder image id, list)`: whether a holder's title range still
    /// shows those pages (a remap since may have moved it).
    pub fn place(&mut self, id: u64, list: &[Page], size: u64, type_bits: u32, still_shows: impl Fn(u64, &[Page]) -> bool) -> Placed {
        let bytes = list.len() as u64 * PAGE;
        let mut why = None;
        for &a in self.by_list.get(list).into_iter().flatten() {
            let al = &self.allocs[&a];
            if al.size < size {
                why = why.or(Some(1));
            } else if type_bits & (1 << al.ty) == 0 {
                why = why.or(Some(2));
            } else if !al.holders.iter().all(|h| still_shows(h.1, list)) {
                why = why.or(Some(0));
            } else {
                self.next_ticket += 1;
                let ticket = self.next_ticket;
                let al = self.allocs.get_mut(&a).expect("listed");
                al.holders.push((ticket, id));
                self.stats.shared += 1;
                return Placed::Shared { memory: al.memory, holder: Holder { alloc: a, ticket } };
            }
        }
        match why {
            Some(0) => self.stats.beside_moved += 1,
            Some(1) => self.stats.beside_size += 1,
            Some(_) => self.stats.beside_type += 1,
            None => {}
        }
        Placed::New { size: size.max(bytes) }
    }

    /// The allocation asked for by [`Placed::New`] was made (`memory`, the caller's handle, of
    /// type `ty`); image `id` holds it.
    pub fn made(&mut self, id: u64, list: &[Page], size: u64, ty: u32, memory: u64) -> Holder {
        if list.iter().any(|p| self.pages.contains_key(p)) {
            self.stats.overlap = (self.stats.overlap.0 + 1, self.stats.overlap.1 + size);
        }
        for p in list {
            *self.pages.entry(*p).or_default() += 1;
        }
        self.next_alloc += 1;
        self.next_ticket += 1;
        let (a, ticket) = (self.next_alloc, self.next_ticket);
        self.allocs.insert(a, Alloc { pages: list.into(), memory, ty, size, holders: vec![(ticket, id)] });
        self.by_list.entry(list.into()).or_default().push(a);
        self.stats.made = (self.stats.made.0 + 1, self.stats.made.1 + size);
        Holder { alloc: a, ticket }
    }

    /// The holder let go (its image ended; its last use is the caller's to wait for). The
    /// allocation's handle when it has no holder left: the caller frees it once the GPU passed
    /// that use.
    pub fn release(&mut self, holder: Holder) -> Option<u64> {
        let a = holder.alloc;
        let al = self.allocs.get_mut(&a)?;
        let before = al.holders.len();
        al.holders.retain(|h| h.0 != holder.ticket);
        if al.holders.len() == before {
            return None;
        }
        if !al.holders.is_empty() {
            return None;
        }
        let al = self.allocs.remove(&a).expect("found");
        for p in al.pages.iter() {
            if let Some(n) = self.pages.get_mut(p) {
                *n -= 1;
                if *n == 0 {
                    self.pages.remove(p);
                }
            }
        }
        if let Some(v) = self.by_list.get_mut(&al.pages) {
            v.retain(|&x| x != a);
            if v.is_empty() {
                self.by_list.remove(&al.pages);
            }
        }
        self.stats.freed += 1;
        Some(al.memory)
    }

    /// The images holding the same allocation as `holder`, but it (an image written there makes
    /// theirs what it wrote: the console's one memory, M20).
    pub fn co_holders(&self, holder: Holder) -> impl Iterator<Item = u64> + '_ {
        self.allocs.get(&holder.alloc).into_iter().flat_map(move |a| a.holders.iter().filter(move |h| h.0 != holder.ticket).map(|h| h.1))
    }

    /// Whether any of `list` is in an allocation of the pool (the census of targets kept apart:
    /// would they have shared?).
    pub fn meets(&self, list: &[Page]) -> bool {
        list.iter().any(|p| self.pages.contains_key(p))
    }

    /// Allocations alive and their bytes.
    pub fn held(&self) -> (u64, u64) {
        (self.allocs.len() as u64, self.allocs.values().map(|a| a.size).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use umem::ledger::Backing;

    fn pages(idx: &[u64]) -> Vec<Page> {
        idx.iter().map(|&i| Backing::Pool(i * PAGE)).collect()
    }
    const ALL: u32 = !0;

    /// xr85's shape: the title gives a target scattered pool pages, then the same pages in the
    /// same order to the target it makes again, or to a target of another format: one allocation.
    #[test]
    fn targets_over_the_same_ordered_pages_share_one_allocation() {
        let mut p = CardPool::default();
        let l = pages(&[40, 7, 8, 91, 3]);
        let all = |_, _: &[Page]| true;
        assert_eq!(p.place(1, &l, 4 * PAGE, ALL, all), Placed::New { size: 5 * PAGE }, "the list's bytes at least");
        let t1 = p.made(1, &l, 5 * PAGE, 2, 0xa);
        let Placed::Shared { memory, holder: t2 } = p.place(2, &l, 5 * PAGE, ALL, all) else { panic!("same list") };
        assert_eq!(memory, 0xa);
        assert_ne!(t1, t2);
        // Same pages in another order: not the same bytes.
        let other = pages(&[7, 40, 8, 91, 3]);
        assert_eq!(p.place(3, &other, 5 * PAGE, ALL, all), Placed::New { size: 5 * PAGE });
        assert!(p.meets(&other));
        p.made(3, &other, 5 * PAGE, 2, 0xb);
        assert_eq!(p.stats.overlap, (1, 5 * PAGE), "pages held twice, counted");
        assert_eq!(p.held(), (2, 10 * PAGE));
        assert_eq!(p.stats.shared, 1);
        // What image 2 writes is image 1's (and the reverse); image 3 holds other memory.
        assert_eq!(p.co_holders(t2).collect::<Vec<_>>(), vec![1]);
        assert_eq!(p.co_holders(t1).collect::<Vec<_>>(), vec![2]);
    }

    /// An image needing more than an allocation made, or another memory type: one beside it.
    #[test]
    fn an_allocation_too_small_or_of_another_type_is_not_shared() {
        let mut p = CardPool::default();
        let l = pages(&[1, 2]);
        let all = |_, _: &[Page]| true;
        p.made(1, &l, 2 * PAGE, 3, 0xa);
        assert_eq!(p.place(2, &l, 3 * PAGE, ALL, all), Placed::New { size: 3 * PAGE });
        assert_eq!(p.place(3, &l, PAGE, 1 << 4, all), Placed::New { size: 2 * PAGE });
        assert_eq!((p.stats.beside_size, p.stats.beside_type), (1, 1));
        // The larger one made: a later large image shares it.
        p.made(2, &l, 3 * PAGE, 3, 0xb);
        assert!(matches!(p.place(4, &l, 3 * PAGE, ALL, all), Placed::Shared { memory: 0xb, .. }));
    }

    /// A holder whose title range shows other pages now (a remap) still binds the old card
    /// bytes: a new target over those pages does not share them with it.
    #[test]
    fn an_allocation_a_moved_holder_still_binds_is_not_shared() {
        let mut p = CardPool::default();
        let l = pages(&[5, 9]);
        p.made(1, &l, 2 * PAGE, 0, 0xa);
        assert_eq!(p.place(2, &l, PAGE, ALL, |id, _| id != 1), Placed::New { size: 2 * PAGE });
        assert_eq!(p.stats.beside_moved, 1);
        assert!(matches!(p.place(3, &l, PAGE, ALL, |_, _| true), Placed::Shared { memory: 0xa, .. }));
    }

    /// An allocation goes with its last holder; an image id made again holds by its own ticket,
    /// so the old image's end does not take the new one's memory.
    #[test]
    fn an_allocation_goes_with_its_last_holder() {
        let mut p = CardPool::default();
        let l = pages(&[0, 1, 2]);
        let all = |_, _: &[Page]| true;
        let t1 = p.made(7, &l, 3 * PAGE, 0, 0xa);
        let Placed::Shared { holder: t2, .. } = p.place(7, &l, 3 * PAGE, ALL, all) else { panic!() };
        assert_eq!(p.release(t1), None, "the same id made again holds it still");
        assert_eq!(p.release(t1), None, "let go already");
        assert_eq!(p.release(Holder { alloc: 99, ticket: 1 }), None, "not a holder");
        assert_eq!(p.release(t2), Some(0xa));
        assert_eq!(p.held(), (0, 0));
        assert!(!p.meets(&l), "the pages are free again");
        assert_eq!(p.place(8, &l, PAGE, ALL, all), Placed::New { size: 3 * PAGE });
    }
}
