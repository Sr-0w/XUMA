//! Card memory of GPU-written targets keyed by the title's pool pages (docs/xuma/audit/memory.md
//! M20, E3).
//!
//! On the console the title's transient targets are views of one pool of 64 KiB physical pages: a
//! page-mapping batch gives a target's virtual range runs of pool pages, and targets over the same
//! pool pages are the same memory. Natively, a target whose title range shows **one increasing run
//! of pool pages** binds plain (never sparse: sparse targets lose their depth metadata and colour
//! speed, xr-target-probe 574bf3a) at the card bytes that stand for that run:
//! * the card memory is kept per **interval of pool offsets**: a run inside an interval already
//!   made binds there, at its offset in it; a run apart from every interval gets an allocation of
//!   exactly its bytes; a run that partly overlaps one cannot be one plain binding: own memory,
//!   counted ([`Placed::Apart`]);
//! * content across aliases is undefined (the title discards before the first use: E3), so
//!   sharing card bytes is a memory saving, never a correctness need. What correctness needs is
//!   that two images share card bytes only while both still show those pool pages: a run is taken
//!   only where every holder of its bytes still shows them (the caller says, `still_shows`);
//!   otherwise apart, counted;
//! * an interval goes back once its last holder let go and the GPU passed it (the caller's
//!   retirement, by timeline).
//!
//! Pure bookkeeping (no device): the renderer makes the allocations it asks for and binds.

use std::collections::BTreeMap;

/// A pool page (64 KiB).
pub const PAGE: u64 = 64 << 10;

/// One card allocation standing for the pool bytes `[start, end)`, and its holders (image ids and
/// the pool runs they bind).
#[derive(Debug)]
struct Interval {
    end: u64,
    /// The allocation's handle (the caller's, opaque here).
    memory: u64,
    holders: Vec<(u64, u64, u64)>,
}

/// Where a target's run is placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placed {
    /// Inside an allocation made already: its handle and the byte offset in it.
    Shared { memory: u64, offset: u64 },
    /// A new allocation of `bytes` is to be made for the pool bytes from `start` (then
    /// [`CardPool::made`]).
    New { start: u64, bytes: u64 },
    /// Not one plain binding over pool card memory (a partial overlap, or a holder that does
    /// not show those pages any more): its own memory.
    Apart,
}

/// Counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub shared: u64,
    pub made: u64,
    pub made_bytes: u64,
    pub apart_overlap: u64,
    pub apart_moved: u64,
    pub freed: u64,
}

#[derive(Default)]
pub struct CardPool {
    /// Interval start (pool byte offset) -> interval.
    by_start: BTreeMap<u64, Interval>,
    pub stats: PoolStats,
}

/// The pool run a target's pages are, if they are one: the pool byte offsets of its pages, in
/// order (`None` for a page that is not a pool page). `Some((start, bytes))` when they increase
/// one page at a time.
pub fn run_of(pages: &[Option<u64>]) -> Option<(u64, u64)> {
    let first = (*pages.first()?)?;
    for (k, p) in pages.iter().enumerate() {
        if *p != Some(first + k as u64 * PAGE) {
            return None;
        }
    }
    Some((first, pages.len() as u64 * PAGE))
}

impl CardPool {
    /// Where image `id` over the pool bytes `[start, start + bytes)` binds. `still_shows(holder,
    /// start, bytes)`: whether a holder's title range still shows the pool bytes it bound (a
    /// remap since may have moved it).
    pub fn place(&mut self, id: u64, start: u64, bytes: u64, still_shows: impl Fn(u64, u64, u64) -> bool) -> Placed {
        let end = start + bytes;
        // The interval that starts at or before `start`, and any that starts inside the run.
        let before = self.by_start.range(..=start).next_back().map(|(&s, i)| (s, i.end));
        let inside = self.by_start.range(start + 1..end).next().is_some();
        match before {
            Some((s, e)) if e > start => {
                if end > e || inside {
                    self.stats.apart_overlap += 1;
                    return Placed::Apart;
                }
                let iv = self.by_start.get_mut(&s).expect("looked up");
                // Every holder of bytes this run takes still shows them.
                let fine = iv.holders.iter().filter(|h| h.1 < end && start < h.1 + h.2).all(|h| still_shows(h.0, h.1, h.2));
                if !fine {
                    self.stats.apart_moved += 1;
                    return Placed::Apart;
                }
                iv.holders.push((id, start, bytes));
                self.stats.shared += 1;
                Placed::Shared { memory: iv.memory, offset: start - s }
            }
            _ if inside => {
                self.stats.apart_overlap += 1;
                Placed::Apart
            }
            _ => Placed::New { start, bytes },
        }
    }

    /// The allocation asked for by [`Placed::New`] was made (`memory`, the caller's handle);
    /// image `id` holds it.
    pub fn made(&mut self, id: u64, start: u64, bytes: u64, memory: u64) {
        self.by_start.insert(start, Interval { end: start + bytes, memory, holders: vec![(id, start, bytes)] });
        self.stats.made += 1;
        self.stats.made_bytes += bytes;
    }

    /// Image `id` let go of its run from `start` (it ended; its last use is the caller's to
    /// wait for). The allocation's handle when it has no holder left: the caller frees it once
    /// the GPU passed that use.
    pub fn release(&mut self, id: u64, start: u64) -> Option<u64> {
        let (&s, iv) = self.by_start.range_mut(..=start).next_back()?;
        let before = iv.holders.len();
        iv.holders.retain(|h| !(h.0 == id && h.1 == start));
        if iv.holders.len() == before || !iv.holders.is_empty() {
            return None;
        }
        let memory = iv.memory;
        self.by_start.remove(&s);
        self.stats.freed += 1;
        Some(memory)
    }

    /// Whether the pool bytes `[start, start + bytes)` meet an allocation of the pool (the census
    /// of targets kept apart: would they have shared?).
    pub fn overlaps(&self, start: u64, bytes: u64) -> bool {
        let end = start + bytes;
        self.by_start.range(..end).next_back().is_some_and(|(_, i)| i.end > start)
    }

    /// Bytes of card memory the pool holds.
    pub fn bytes(&self) -> u64 {
        self.by_start.iter().map(|(s, i)| i.end - s).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: u64 = 1 << 20;

    #[test]
    fn a_run_is_pool_pages_increasing_one_at_a_time() {
        assert_eq!(run_of(&[Some(10 * PAGE), Some(11 * PAGE), Some(12 * PAGE)]), Some((10 * PAGE, 3 * PAGE)));
        assert_eq!(run_of(&[Some(10 * PAGE), Some(12 * PAGE)]), None, "a gap");
        assert_eq!(run_of(&[Some(10 * PAGE), None]), None, "a page not of the pool");
        assert_eq!(run_of(&[]), None);
    }

    /// xr79's shape: one large target whose pages the title gives to the smaller ones. Every
    /// smaller target binds inside its allocation: the card holds the union, once.
    #[test]
    fn targets_over_the_pages_of_a_larger_one_share_its_memory() {
        let mut p = CardPool::default();
        let all = |_, _, _| true;
        assert_eq!(p.place(1, 0, 32 * M, all), Placed::New { start: 0, bytes: 32 * M });
        p.made(1, 0, 32 * M, 0xa);
        assert_eq!(p.place(2, 4 * M, 8 * M, all), Placed::Shared { memory: 0xa, offset: 4 * M });
        assert_eq!(p.place(3, 0, 2 * M, all), Placed::Shared { memory: 0xa, offset: 0 });
        assert_eq!(p.bytes(), 32 * M, "the union, no duplicate");
        // Apart from it: its own interval.
        assert_eq!(p.place(4, 64 * M, M, all), Placed::New { start: 64 * M, bytes: M });
        p.made(4, 64 * M, M, 0xb);
        // Across its end: not one plain binding.
        assert_eq!(p.place(5, 30 * M, 4 * M, all), Placed::Apart);
        // Over a later interval's start.
        assert_eq!(p.place(6, 60 * M, 8 * M, all), Placed::Apart);
        assert_eq!((p.stats.shared, p.stats.apart_overlap), (2, 2));
        assert!(p.overlaps(31 * M, 2 * M) && !p.overlaps(40 * M, M));
    }

    /// A holder whose title range shows other pages now (a remap) still binds the old card
    /// bytes: a new target over those pool pages does not share them with it.
    #[test]
    fn bytes_a_moved_holder_still_binds_are_not_shared() {
        let mut p = CardPool::default();
        p.made(1, 0, 4 * M, 0xa);
        assert_eq!(p.place(2, 0, M, |id, _, _| id != 1), Placed::Apart);
        assert_eq!(p.stats.apart_moved, 1);
        // Bytes no moved holder takes: shared.
        assert_eq!(p.place(3, 0, M, |_, _, _| true), Placed::Shared { memory: 0xa, offset: 0 });
    }

    #[test]
    fn an_allocation_goes_with_its_last_holder() {
        let mut p = CardPool::default();
        p.made(1, 0, 4 * M, 0xa);
        assert_eq!(p.place(2, M, M, |_, _, _| true), Placed::Shared { memory: 0xa, offset: M });
        assert_eq!(p.release(1, 0), None, "image 2 holds it still");
        assert_eq!(p.release(9, 0), None, "not a holder");
        assert_eq!(p.release(2, M), Some(0xa));
        assert_eq!(p.bytes(), 0);
        // The pool bytes are free again: a new allocation.
        assert_eq!(p.place(3, 0, M, |_, _, _| true), Placed::New { start: 0, bytes: M });
    }
}
