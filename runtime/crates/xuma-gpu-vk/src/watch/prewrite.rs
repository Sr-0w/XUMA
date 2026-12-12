//! The one pre-write entry (PLAN.md "C8 CPU-store coherence", step 5; contracts C8.2, C8.7): every
//! writer of title memory that can reach a copy the GPU writes passes here before its bytes
//! change, and its four steps are kept apart:
//!
//! 1. **Intent and synchronisation** ([`synchronise`]). The destination is resolved to physical
//!    pages (an address through the ledger as it is now; a DirectStorage page list by its
//!    numbers) and the ledger's marks say which of them a GPU-written copy is made from, or will
//!    be once the renderer reaches an Execute the title already made (`umem::pagesync`, step 3:
//!    the mark is the page's, whatever address the writer goes through). For those the renderer
//!    is sent one `SYNC` event at this position of the stream, naming the pages, and the thread
//!    waits until the copies that are ahead are written back into title memory.
//! 2. **Authorisation**. The guards over the destination are opened for the write: by the fault
//!    handler for a store of the title's; here for our own writers ([`title_write`]), for the
//!    kernel's write until the write is published (the kernel cannot fault into the handler). A
//!    write into physical pages through a view of the runtime's own opens nothing: the title's
//!    views keep their guards ([`title_write_pages`]). From the synchronisation on the renderer
//!    keeps title memory the authority of the copies concerned (written back behind every
//!    submission that writes them), so no GPU write recorded meanwhile can leave a copy ahead of
//!    the bytes being written.
//! 3. **The modification**: the writer's own (the title's instruction, the kernel's read, a
//!    worker's copy).
//! 4. **Publication** ([`TitleWrite::published`]; for a store of the title's, the guards' note
//!    with the next batch). The writer's bytes are reported to the derived registry where they
//!    are, once, at this position; the blocks opened for them are fingerprinted whole from here
//!    on; the renderer is told the write is over (a `SYNC` event, `PUBLISHED`).
//!
//! Who passes here: the write-fault handler ([`store`]: a fault on a guarded block, a block
//! opened again after a remapping, a fault that met a mapping change), kernel reads (files.rs),
//! DirectStorage (address destinations read by the kernel or copied by a worker, GPU-only
//! destinations, page lists whole and in part), the runtime's own writes of title memory
//! (xuma-hle xmem `write_title`: the GPU writes we emulate). A mapping change is not a write
//! and does not pass here (step 6).
//!
//! Never after the bytes: a synchronisation made once they are in the page writes the copy back
//! over them (0058feec's silent loss, docs/xuma/c8-store-audit.md section 6).

use super::*;

/// What is about to be written.
pub(super) enum Dest<'a> {
    /// Title memory `[at, at + len)`, through this address.
    At(usize, usize),
    /// Bytes `[offset, offset + len)` of the run of physical pages named by number.
    Pages(&'a [u64], usize, usize),
}

/// Step 1. `write`: the writer reports its own bytes (the copies stay open until its
/// publication); otherwise a store through the guards (until the guards' note). What was done
/// (`c8trace::SYNC_*`), and the token of a write the renderer was asked to keep open.
pub(super) fn synchronise(dest: &Dest<'_>, write: bool) -> (u64, Option<u64>) {
    synchronise_as(dest, if write { crate::vklive::SyncKind::Write } else { crate::vklive::SyncKind::Store })
}

/// [`synchronise`] for a kind of access: a store, a write of ours, or a read (readguard.rs).
pub(super) fn synchronise_as(dest: &Dest<'_>, kind: crate::vklive::SyncKind) -> (u64, Option<u64>) {
    let write = kind == crate::vklive::SyncKind::Write;
    let owed = match *dest {
        Dest::At(at, len) => umem::pagesync::owed(at as u64, len.min(usize::MAX - at) as u64),
        Dest::Pages(numbers, offset, len) => umem::pagesync::owed_pages(numbers, offset as u64, len as u64),
    };
    if owed.is_empty() {
        return (c8trace::SYNC_NONE, None);
    }
    #[cfg(feature = "vklive")]
    if let Some(token) = crate::vklive::sync_access(&owed, kind) {
        return (c8trace::SYNC_MADE, write.then_some(token));
    }
    let _ = (write, kind);
    (c8trace::SYNC_REFUSED, None)
}

/// Step 1 for a store of the title's that faulted at `at` (the write-fault handler), or that is
/// about to be made block by block with no fault (`titlewrite`), with no lock of ours held: the
/// page the address shows, whole (the store's bytes are not known).
pub(crate) fn store(at: usize) -> u64 {
    synchronise(&Dest::At(at / BLOCK * BLOCK, BLOCK), false).0
}

/// Step 1 for a read of the title's that faulted at `at` in a block armed for reads
/// (readguard.rs): the copies over the page that are ahead are written back; nothing is opened.
pub(crate) fn read(at: usize) -> u64 {
    synchronise_as(&Dest::At(at / BLOCK * BLOCK, BLOCK), crate::vklive::SyncKind::Read).0
}

/// How our own writer puts its bytes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    /// The kernel writes (a file read into title memory). It does not fault into the guards'
    /// handler: the blocks stay open, and no refresh guards them again, until the publication.
    Kernel,
    /// A thread of ours copies the bytes in: a block guarded again meanwhile faults into the
    /// handler like a store of the title's.
    Copy,
}

/// An observer of the entry (data-integrity tests of the writers: they check it is called for
/// every address that shows the destination before its bytes change). One atomic load when unset.
static PRE_WRITE_SEEN: std::sync::atomic::AtomicPtr<()> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Sets (or with `None` clears) the observer of the entry.
pub fn see_pre_writes(f: Option<fn(usize, usize)>) {
    PRE_WRITE_SEEN.store(f.map_or(std::ptr::null_mut(), |f| f as *mut ()), std::sync::atomic::Ordering::Release);
}

fn seen(at: usize, len: usize) {
    let seen = PRE_WRITE_SEEN.load(std::sync::atomic::Ordering::Acquire);
    if !seen.is_null() {
        // SAFETY: a `fn(usize, usize)` stored by `see_pre_writes`.
        let f: fn(usize, usize) = unsafe { std::mem::transmute(seen) };
        f(at, len);
    }
}

enum Written {
    At(usize),
    Pages(Vec<u64>, usize),
}

/// A write of title memory by a writer that reports its own bytes, from its synchronisation and
/// authorisation ([`title_write`], [`title_write_pages`]) to its publication
/// ([`TitleWrite::published`]). Dropped without one (the writer failed half way), it is published
/// for its whole destination: part of it may have been written, and a report without new bytes
/// only costs a fill (audit P1-5d).
pub struct TitleWrite {
    dest: Written,
    len: usize,
    synced: u64,
    token: Option<u64>,
    kernel: Option<(usize, usize)>,
    /// The write among the guards' list of our writes under way (`live::OWN_WRITES`).
    own: u64,
    published: bool,
}

/// Steps 1 and 2 for our own write of title memory `[at, at + len)` (module note). The length is
/// the writer's bound (`fread`'s size times count, saturated).
pub fn title_write(at: usize, len: usize, by: By) -> TitleWrite {
    seen(at, len);
    let state = c8trace::block_state(at / BLOCK);
    let (synced, token) = synchronise(&Dest::At(at, len), true);
    // Its bytes are ours from here to the publication: a block watched by its bytes leaves them
    // out (the blocks opened just below among them).
    let own = live::own_write_begins_at(at, len);
    // (The trace's instruction field holds the length for a write of ours: no instruction.)
    c8trace::note(c8trace::Path::Kernel, at, len, state, synced);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut kernel = None;
    if by == By::Kernel || !light() || PROTECTED.any(first, last) {
        let mut g = guards_timed();
        with_origin(origin::KERNEL, || open(&mut g, at, at.saturating_add(len)));
        if by == By::Kernel && len != 0 {
            // Nothing known of them stands while they are left alone.
            let absent: Vec<usize> = g.absent.range(first..last).collect();
            for block in absent {
                g.absent.remove(block);
                if g.held.remove(block) {
                    PUBLISHED.clear(block);
                }
            }
            // No refresh guards them again before the publication: one that did would make the
            // kernel's write fail, a read cut short, which the title takes for what the file holds.
            g.kernel.push((first, last));
            kernel = Some((first, last));
        }
    }
    TitleWrite { dest: Written::At(at), len, synced, token, kernel, own, published: false }
}

/// Steps 1 and 2 for our own write of bytes `[offset, offset + len)` of the run of physical pages
/// `numbers`, through a view of the runtime's own (a DirectStorage page list, whole or in part).
/// Nothing is opened: no title address is written through, and the title's views of the pages
/// keep their guards for the title's own stores.
pub fn title_write_pages(numbers: &[u64], offset: usize, len: usize) -> TitleWrite {
    let observed = !PRE_WRITE_SEEN.load(std::sync::atomic::Ordering::Acquire).is_null();
    let (synced, token) = synchronise(&Dest::Pages(numbers, offset, len), true);
    if observed {
        let shown = umem::ledger::lock().views_of_run(numbers, offset as u64, len as u64);
        for (at, n) in shown {
            seen(at as usize, n as usize);
        }
    }
    // A block that shows one of the pages and is watched by its bytes leaves these out of its
    // fingerprint (they are ours, reported exactly).
    let own = live::own_write_begins_pages(numbers, offset, len);
    c8trace::note(c8trace::Path::Kernel, 0, len, 0, synced);
    TitleWrite { dest: Written::Pages(numbers.to_vec(), offset), len, synced, token, kernel: None, own, published: false }
}

impl TitleWrite {
    /// Whether the renderer was synchronised for this write (false: nothing owed one, or it was
    /// refused: `vklive::sync_access`).
    pub fn synchronised(&self) -> bool {
        self.synced == c8trace::SYNC_MADE
    }

    /// Step 4: the first `written` bytes of the destination are there (module note).
    pub fn published(mut self, written: usize) {
        self.publish(written);
    }

    fn publish(&mut self, written: usize) {
        if std::mem::replace(&mut self.published, true) {
            return;
        }
        let written = written.min(self.len);
        // The bytes, to every object made from them, through every address that shows the pages.
        let landed: Vec<(usize, usize)> = match &self.dest {
            Written::At(at) => {
                umem::derived::wrote(*at as u64, written as u64);
                vec![(*at, written)]
            }
            Written::Pages(numbers, offset) => {
                umem::derived::wrote_pages(numbers, *offset as u64, written as u64);
                let shown = umem::ledger::lock().views_of_run(numbers, *offset as u64, written as u64);
                shown.into_iter().map(|(at, n)| (at as usize, n as usize)).collect()
            }
        };
        // The guards: a block watched by its bytes takes these in again from here on (a store of
        // the title's into them after this is a store like any other), and the guarded blocks
        // that lie under them, at every address that shows them, are no longer clean for whoever
        // tracks them (descriptor heaps).
        if let Some((first, last)) = self.kernel.take() {
            let mut g = guards();
            if let Some(i) = g.kernel.iter().position(|&r| r == (first, last)) {
                g.kernel.swap_remove(i);
            }
        }
        live::own_write_done(self.own);
        for (at, n) in landed {
            if n != 0 {
                landed_at(at, n);
            }
        }
        // The renderer: the write it kept title memory the authority for is over.
        #[cfg(feature = "vklive")]
        if let Some(token) = self.token.take() {
            crate::vklive::write_published(token);
        }
    }
}

impl Drop for TitleWrite {
    fn drop(&mut self) {
        let len = self.len;
        self.publish(len);
    }
}

/// The kernel refused a write into `[at, at + len)`, part of a destination a [`TitleWrite`] of
/// this thread already authorised: its guarded blocks, if any came up again, are opened again
/// before the next try (step 2 again; the write under way already synchronised).
pub fn title_write_reopen(at: usize, len: usize) {
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if !light() || PROTECTED.any(at / BLOCK, last) {
        let mut g = guards_timed();
        with_origin(origin::KERNEL, || open(&mut g, at, at.saturating_add(len)));
    }
}

/// Bytes of a write of ours are in title memory `[at, at + len)` (after them: this never
/// synchronises and reports nothing). For the trackers that ask the guards (descriptor heaps):
/// the guarded blocks under them, and the other views of their pages, are no longer clean, so
/// the next asking takes them again. The blocks stay read-only: a store of the title's after
/// this faults and is synchronised like any other. (Until 2026-12-07 this notice opened the
/// blocks, `writing` after the bytes, and a store before the next batch guarded them again was
/// not synchronised.)
fn landed_at(at: usize, len: usize) {
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    if light() && !PROTECTED.any(first, last) {
        return;
    }
    let mut g = guards_timed();
    let blocks: Vec<usize> = g.protected.range(first..last).collect();
    for block in blocks {
        g.clean.remove(block);
        PUBLISHED.clear(block);
        if g.aliased.contains(block) {
            for other in crate::sections::pages_of(block * BLOCK) {
                g.clean.remove(other / BLOCK);
                PUBLISHED.clear(other / BLOCK);
            }
        }
    }
}

/// A write of ours begun and published at once (the guards' tests: the blocks under it opened).
#[cfg(test)]
pub(super) fn writing(at: usize, len: usize) {
    title_write(at, len, By::Copy).published(len);
}

/// Step 1's question alone, for the tests (the synchronisation itself needs the renderer): the
/// pages of `dest` that owe one.
#[cfg(test)]
pub(super) fn owed(dest: &Dest<'_>) -> usize {
    match *dest {
        Dest::At(at, len) => umem::pagesync::owed(at as u64, len as u64).len(),
        Dest::Pages(numbers, offset, len) => umem::pagesync::owed_pages(numbers, offset as u64, len as u64).len(),
    }
}
