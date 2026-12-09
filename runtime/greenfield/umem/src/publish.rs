//! The publication of what title addresses show (contract C0, docs/xuma/ledger-publication-audit.md).
//!
//! umem's mapping book (`State::maps`, the lookup's records, the sparse binds queued with them) and
//! the page ledger say the same thing about every page umem maps, for whoever holds the state lock:
//! the operation that enters a mapping in the book shows its pages in the ledger before it lets the
//! lock go, and the one that takes a mapping out hides them (`Memory::insert_mapping_with`,
//! `Memory::carve_with`). Committed memory is published as `Backing::Chunk` there; the title's
//! physical pages (a pool declared with [`Memory::pool_title_pages`]) by the functions below.
//!
//! *Why:* the title's pages were recorded in the ledger by xmem after umem's call returned, and
//! taken out of it after umem's unview: between the two a renderer thread saw a page in the book
//! that the ledger did not show (vk233: an image in place registered over "pages nobody knows", a
//! STRICT abort), the old page in the ledger under a new one in the book (a view replaced), or a
//! page in the ledger that the book no longer mapped.
//!
//! The lock-free lookup (`Memory::locate` and its kin) is read without the state lock: it answers
//! where an address is on the GPU, never which page it is. An owner that makes an object *of* the
//! pages asks [`Memory::in_place`] (inplace.rs), which holds both locks.
use crate::{ledger, Error, Kind, Memory, Pool, Result, State};
use std::sync::atomic::Ordering::Relaxed;

/// A step observer of the publications: called by each operation that shows or hides ranges, on the
/// calling thread, at the first instant another thread could see the change in the mapping book
/// (the state lock just released), with `(start, length, shown)`. The contract's tests look at the
/// book and the ledger from it: a deterministic step in place of a race. None in production (one
/// atomic load per operation).
type Observer = std::sync::Arc<dyn Fn(usize, u64, bool) + Send + Sync>;
static OBSERVED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static OBSERVER: std::sync::Mutex<Option<Observer>> = std::sync::Mutex::new(None);

/// Sets or removes the step observer of the publications.
pub fn observe_publications(f: Option<Observer>) {
    OBSERVED.store(f.is_some(), Relaxed);
    *OBSERVER.lock().unwrap_or_else(|e| e.into_inner()) = f;
}

/// The state lock is released: `[at, at + len)` was shown or hidden.
pub(crate) fn published(at: usize, len: u64, shown: bool) {
    if !OBSERVED.load(Relaxed) {
        return;
    }
    let f = OBSERVER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(f) = f {
        f(at, len, shown);
    }
}

/// [`published`] for the ops of a batch (`offset == u64::MAX`: an unview).
pub(crate) fn published_ops(ops: &[(u64, u64, usize, Option<Kind>)]) {
    if OBSERVED.load(Relaxed) {
        for &(offset, len, at, _) in ops {
            published(at, len, offset != u64::MAX);
        }
    }
}

impl Memory {
    /// The ledger's backing of the first page of a mapping being entered, if it is a view of title
    /// pages at a title address (`Mapping::title`).
    pub(crate) fn title_backing(st: &State, start: usize, len: u64, block: u64, chunk: u32, chunk_off: u64) -> Option<ledger::Backing> {
        let p = st.pools.values().find(|p| p.block == block)?;
        let first = p.title?;
        // The caller's own window over the pool is no title address.
        if st.in_host(start, len) {
            return None;
        }
        let index = p.backing.iter().position(|b| b.is_some_and(|b| b.0 == chunk))? as u64;
        if (start as u64 | len | chunk_off | p.chunk_size) % ledger::PAGE != 0 {
            crate::loud::invariant("C0: a view of title pages off the 64 KiB pages (not published in the ledger)", || format!("{start:#x}+{len:#x} at chunk offset {chunk_off:#x}"));
            return None;
        }
        Some(first.nth((index * p.chunk_size + chunk_off) / ledger::PAGE))
    }

    /// The ledger shows the title pages from `first` on at `[start, start + len)`, in the critical
    /// section that entered the mapping in the book. A page already shown there is left as it is.
    pub(crate) fn publish_title(&self, start: usize, len: u64, first: ledger::Backing) {
        let mut ledger = ledger::lock();
        let mut k = 0;
        while k < len {
            if let Err(e) = ledger.show_title(start as u64 + k, first.nth(k / ledger::PAGE)) {
                crate::loud::invariant("C0: the page ledger refused a title view umem mapped", || format!("{:#x} ({:?}): {e:?}", start as u64 + k, first.nth(k / ledger::PAGE)));
            }
            k += ledger::PAGE;
        }
    }

    /// The ledger stops showing title pages at `[from, to)`, in the critical section that took the
    /// mapping out of the book.
    pub(crate) fn unpublish_title(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        if let Err(e) = ledger::lock().hide_title(from as u64, (to - from) as u64) {
            crate::loud::invariant("C0: the page ledger refused the end of a title view umem unmapped", || format!("{from:#x}..{to:#x}: {e:?}"));
        }
    }

    /// `pool` holds title pages the ledger knows (`XMemAllocatePhysicalPages`' pages): the page at
    /// pool offset `o` is the ledger's `first.nth(o / 64 KiB)`. From now on every view of the pool
    /// at a title address (not the caller's own window, [`Self::host_range`]) is published in the
    /// ledger by the operation that maps it, and leaves it with the operation that unmaps it
    /// (contract C0). Declared before the pool's first view.
    pub fn pool_title_pages(&self, pool: Pool, first: ledger::Backing) -> Result<()> {
        let mut st = self.lock_state();
        let block = st.pools.get(&pool.0).ok_or(Error::UnknownBlock)?.block;
        if !st.blocks[&block].mappings.is_empty() {
            return Err(Error::Invalid("a pool is declared the title's pages before its first view"));
        }
        st.pools.get_mut(&pool.0).unwrap().title = Some(first);
        Ok(())
    }
}
