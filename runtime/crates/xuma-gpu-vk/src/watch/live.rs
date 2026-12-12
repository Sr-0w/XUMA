//! vkback live guards (split from watch.rs, AGENTS.md rule 4): the texture ranges vkback names are
//! guarded, writes to them are noted, and each batch takes the notes and guards the blocks again.

use super::*;

// ---- vkback live: title writes pushed to the renderer -------------------------------------------
//
// The D3D12 path asks, per submission, which pages of each texture it samples were written
// (`writes`). vkback live renders the title's GPU work itself and cannot ask; instead it
// names the texture ranges to guard (`OP_LIVE_GUARDS`, [`live_guard`]) and the stores the guards
// see come to it: every guard fault and every block whose guard was opened is noted, and at each
// batch handed to vkback ([`live_take_written`]) the notes go along and the blocks are
// guarded again. These notes are by block: a store somewhere in 64 KiB. The writers that know
// their bytes (kernel reads, DirectStorage) do not travel here: they report to
// `umem::derived::wrote` where they write, once, when the bytes are there (one write path,
// docs/xuma/one-write-path.md; until 2026-12-06 a second, "exact" list went with each batch, and
// remappings were sent in it as if they were writes).
// Blocks the D3D12 path guards stay its own: a block guarded again here is left out of its clean
// set, so its own asking still sees the write.

struct LiveGuards {
    /// Blocks vkback wants guarded, with the number of its ranges in each.
    blocks: BTreeMap<usize, u32>,
    /// Written blocks not guarded again yet (a remapping was under way).
    rearm: BTreeSet<usize>,
    /// Of those, the blocks of new ranges whose first guarding was put off, with a fingerprint of
    /// their bytes when it was (`None`: not readable then). When they are guarded, a block whose
    /// bytes are unchanged is not told as written (no store happened in the window: telling it
    /// would be a fabricated note, vk219: all 16 C8 errors of a run); a changed or unreadable one
    /// is told, as the store it is or may be ([`live_take_written`]).
    fresh_put_off: BTreeMap<usize, Option<u64>>,
    /// Blocks of other views made read-only for a vkback block ([`live_cover`]), with that block.
    /// A write through one opens only it ([`open`] with `XUMA_OPEN_ONE_VIEW`, the default), and
    /// is noted at its own address, which is no block of vkback's: this says which block to guard
    /// again (and so cover again) and tell as written. Stale entries (the block no longer
    /// vkback's) are skipped.
    covers: BTreeMap<usize, usize>,
    /// How many `covers` entries the last pruning kept: the next one waits until there are twice
    /// as many ([`live_guard`]).
    covers_kept: usize,
}

// (C8 step 3, 2026-12-07: whether a store is synchronised first is no longer kept here. It was
// three bit sets by virtual block, `SYNCED`, `SYNC_EARLY`, `SYNC_COVER`, set for the texture's
// own address and looked up for other views through the section book; it is a mark of the
// physical page, kept in the ledger and shared by every address that shows the page:
// `umem::pagesync`, asked by the one pre-write entry, prewrite.rs.)

/// The blocks that show the physical page `block` shows: itself and every other address of it,
/// by the ledger (C0: the one authority on what an address shows; until 2026-12-07 the section
/// book the runtime tells after each mapping, sections.rs, which lags the ledger).
fn same_page(block: usize) -> Vec<usize> {
    let mut v: Vec<usize> = umem::pagesync::views_at((block * BLOCK) as u64).into_iter().map(|a| a as usize / BLOCK).collect();
    if !v.contains(&block) {
        v.push(block);
    }
    v
}

/// For each of `blocks` whose page other addresses show too: the block and the blocks of those
/// addresses (one look at the ledger). Every view, however many (a view left out is a writer
/// nothing sees).
fn other_views(blocks: &[usize]) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || blocks.is_empty() {
        return Vec::new();
    }
    let l = umem::ledger::lock();
    blocks
        .iter()
        .filter_map(|&b| {
            // (Most pages have one view: nothing is made for those.)
            let (_, page) = l.shown_at((b * BLOCK) as u64).filter(|(_, page)| page.views.len() > 1)?;
            let others: Vec<usize> = page.views.iter().map(|&a| a as usize / BLOCK).filter(|&o| o != b).collect();
            (!others.is_empty()).then_some((b, others))
        })
        .collect()
}

/// A change of what `[at, at + len)` shows is done: blocks whose guarding was put off (or that a
/// mapping change opened) without a fingerprint, for want of a mapping, get it now that they
/// show memory: no store can have landed before (vk222: 10 of 26 C8 errors were put-off blocks
/// told for want of a fingerprint).
pub(super) fn mapped_now(at: usize, len: usize) {
    if !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) || len == 0 {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut l = live();
    let keys: Vec<usize> = l.fresh_put_off.range(first..last).filter(|(_, p)| p.is_none()).map(|(&b, _)| b).collect();
    for b in keys {
        l.fresh_put_off.insert(b, page_print(b));
    }
    drop(l);
    for u in unwatched().iter_mut() {
        if u.print.is_none() && (first..last).contains(&u.block) {
            u.print = page_print_ex(u.block, &spans(&u.ex));
        }
    }
}

/// The guard of `block` and the synchronisation marks of the page it shows now (`c8trace`).
pub(super) fn block_state(block: usize) -> u64 {
    use super::c8trace as t;
    let mut s = 0;
    if super::PROTECTED.any(block, block + 1) {
        s |= t::PROTECTED;
    }
    if umem::pagesync::any() {
        let page = umem::pagesync::state((block * BLOCK) as u64);
        if page.written {
            s |= t::SYNCED;
        }
        if page.early.is_some() {
            s |= t::EARLY;
        }
        if page.views > 1 {
            s |= t::COVER;
        }
    }
    s
}

/// `page_print` and `block_print` for the tests.
#[cfg(test)]
pub(super) fn prints_for_test(block: usize) -> (Option<u64>, Option<u64>) {
    (block_print(block), page_print(block))
}

static LIVE: Mutex<LiveGuards> = Mutex::new(LiveGuards {
    blocks: BTreeMap::new(),
    rearm: BTreeSet::new(),
    fresh_put_off: BTreeMap::new(),
    covers: BTreeMap::new(),
    covers_kept: 0,
});

/// Written since the last batch: (start, end). A lock of its own, held only to add or take, never
/// with another taken under it: noting a write (DirectStorage's workers, the fault handler) does not
/// wait for [`LIVE`], which the renderer holds while it guards blocks again (a `VirtualProtect` per
/// run of blocks, [`live_take_written`]). A note that comes while it does goes with the next batch,
/// as one that waited for [`LIVE`] did. (DirectStorage's workers waited 0.3-0.45 ms a request for
/// [`LIVE`] during streaming, dstor m3; the A/B switch `XUMA_LIVE_NOTE_SPLIT` was removed in the
/// merge, rule 28: live wait 132 -> 0 us a request, kept under rule 26, dstorage.md.)
static LIVE_WRITTEN: Mutex<Vec<(usize, usize, u16)>> = Mutex::new(Vec::new());

/// Why a block was noted written (closure C8, audit c8-store-audit.md: the decisive measurement):
/// a bit mask carried in the top 16 bits of each `WRITTEN` address (addresses fit in 48 bits).
pub(crate) mod origin {
    pub(crate) const FAULT: u16 = 1;
    pub(crate) const KERNEL: u16 = 2;
    pub(crate) const REOPEN: u16 = 4;
    pub(crate) const MAPPING: u16 = 8;
    pub(crate) const BESIDE: u16 = 16;
    pub(crate) const PUT_OFF: u16 = 32;
    pub(crate) const UNCOVERED: u16 = 64;
    pub(crate) const OTHER_VIEW: u16 = 128;
    pub(crate) const OTHER: u16 = 256;
    /// An exact write of our own (DirectStorage, HLE) reported by `title_memory_written`.
    pub(crate) const EXACT: u16 = 512;
    /// Bytes that changed while a mapping change had the block open (a store nothing else saw).
    pub(crate) const UNWATCHED: u16 = 1024;
    /// With PUT_OFF or UNWATCHED: no fingerprint before (not mapped then, nor when the remapping
    /// ended): told because unknown, not because changed.
    pub(crate) const UNKNOWN: u16 = 2048;
}

std::thread_local! {
    /// The origin `live_note` gives the blocks opened on this thread now.
    static ORIGIN: std::cell::Cell<u16> = const { std::cell::Cell::new(origin::OTHER) };
}

/// Runs `f` with the blocks it notes written given origin `o`.
pub(crate) fn with_origin<R>(o: u16, f: impl FnOnce() -> R) -> R {
    let before = ORIGIN.with(|c| c.replace(o));
    let r = f();
    ORIGIN.with(|c| c.set(before));
    r
}

fn live_written() -> std::sync::MutexGuard<'static, Vec<(usize, usize, u16)>> {
    LIVE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner())
}

static LIVE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn live() -> std::sync::MutexGuard<'static, LiveGuards> {
    if let Ok(l) = LIVE.try_lock() {
        return l;
    }
    lock_waited(1, || LIVE.lock().unwrap_or_else(|e| e.into_inner()))
}

/// A write fault opened a guarded block (counted for the stats line, diagnostics builds); takes the
/// handler's `drop` of its guards so the count costs no line in watch.rs (over its size limit).
pub(super) fn fault_opened(_dropped: ()) {
    #[cfg(feature = "vklive")]
    crate::vklive::LIVE_WAITS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// A block of vkback's (or another view of its page) that a store can reach without a fault, and
/// that no store was seen in: opened by a mapping change or for our own write, not guarded again
/// yet, or with a view that could not be made read-only. Such a block is **watched by its bytes**:
/// its fingerprint when the watch began, the block-relative byte spans left out of it (the bytes
/// our own writes under way fill: their writers report them exactly), and whether bytes outside
/// those spans were seen changed since (a store of another thread). With each batch it is
/// guarded and covered again, then looked at: told as written only if its bytes changed
/// ([`live_take_written`]); it stays here while it cannot be guarded or covered.
struct Unwatched {
    block: usize,
    /// The ledger's number of the page the block showed when the watch began (0: none): our own
    /// write into that page through another address, or by page number, is this block's too.
    page: u64,
    print: Option<u64>,
    /// The spans left out, each with the write of ours it belongs to ([`OWN_WRITES`]).
    ex: Vec<(u64, (usize, usize))>,
    changed: bool,
    /// Changed, as far as is known: there was no fingerprint to compare with.
    unknown: bool,
    /// Why it is watched: a view of its page could not be made read-only (else: it was opened).
    uncovered: bool,
}

impl Unwatched {
    /// The watch of `block` from now: without the bytes of our own writes under way into its page.
    fn new(block: usize, uncovered: bool) -> Unwatched {
        let page = umem::pagesync::state((block * BLOCK) as u64).number;
        let ex: Vec<(u64, (usize, usize))> = own_writes().iter().filter(|p| p.touches(block, page)).map(|p| (p.write, p.span)).collect();
        let print = page_print_ex(block, &spans(&ex));
        Unwatched { block, page, print, ex, changed: false, unknown: false, uncovered }
    }

    /// Looks at the block now: bytes that changed outside the spans left out are a store. A block
    /// that cannot be read now is not mapped: no store can have landed. One that could not be
    /// read before and can now: unknown, told. The fingerprint is the one just read from here on.
    fn look(&mut self) {
        let now = page_print_ex(self.block, &spans(&self.ex));
        match (self.print, now) {
            (_, None) => return,
            (Some(x), Some(y)) => self.changed |= x != y,
            (None, Some(_)) => {
                self.changed = true;
                self.unknown = true;
            }
        }
        self.print = now;
    }
}

/// The blocks vkback wants guarded ([`LiveGuards::blocks`]) and the other views made read-only
/// for them ([`LiveGuards::covers`], stale entries included until the next pruning): a look
/// without [`LIVE`] for `unguard`, which holds the guards' lock.
static LIVE_BLOCKS: Bits = Bits::new();

/// Whether vkback guards `block` (or a view of its pages).
pub(super) fn is_live_block(block: usize) -> bool {
    LIVE_BLOCKS.any(block, block + 1)
}

/// The blocks watched by their bytes ([`Unwatched`]; C8 step 6: a mapping fact is no write note,
/// our own write is reported by its writer, a view that cannot be guarded is no store). Its own
/// lock, as `LIVE_WRITTEN`'s: taken under the guards' lock, never with [`LIVE`]; the ledger's is
/// taken under it.
static LIVE_UNWATCHED: Mutex<Vec<Unwatched>> = Mutex::new(Vec::new());
/// How many are (a look without the lock for the writers that begin).
static LIVE_UNWATCHED_ANY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct UnwatchedGuard(std::sync::MutexGuard<'static, Vec<Unwatched>>);

impl std::ops::Deref for UnwatchedGuard {
    type Target = Vec<Unwatched>;
    fn deref(&self) -> &Vec<Unwatched> {
        &self.0
    }
}

impl std::ops::DerefMut for UnwatchedGuard {
    fn deref_mut(&mut self) -> &mut Vec<Unwatched> {
        &mut self.0
    }
}

impl Drop for UnwatchedGuard {
    fn drop(&mut self) {
        LIVE_UNWATCHED_ANY.store(self.0.len(), std::sync::atomic::Ordering::Release);
    }
}

fn unwatched() -> UnwatchedGuard {
    UnwatchedGuard(LIVE_UNWATCHED.lock().unwrap_or_else(|e| e.into_inner()))
}

fn spans(ex: &[(u64, (usize, usize))]) -> Vec<(usize, usize)> {
    ex.iter().map(|e| e.1).collect()
}

/// The part of `[s, e)` in `block`, relative to it.
fn span_in(block: usize, s: usize, e: usize) -> (usize, usize) {
    let lo = block * BLOCK;
    let hi = lo.saturating_add(BLOCK);
    (s.clamp(lo, hi) - lo, e.clamp(lo, hi) - lo)
}

/// `unguard` is about to open `block` with no store seen (C8 step 6): for a mapping change, or for
/// our own write, whose bytes its writer reports exactly (vk225: every remaining C8 error was a
/// kernel read's open told late as a page note over a copy the GPU wrote after the read). The
/// block is watched by its bytes from now, before it is writable (without the bytes of our own
/// writes under way: [`OWN_WRITES`]).
pub(super) fn opened_without_store(block: usize) -> bool {
    let o = ORIGIN.with(std::cell::Cell::get);
    if !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) || !(o == origin::MAPPING || o == origin::KERNEL) {
        return false;
    }
    // A block that is neither vkback's nor another view of one of its pages has nothing to
    // watch (and nothing to tell: not a store). One that becomes vkback's later is guarded and
    // filled anew then.
    if !LIVE_BLOCKS.any(block, block + 1) {
        return true;
    }
    let u = Unwatched::new(block, false);
    unwatched().push(u);
    true
}

/// One 64 KiB piece of a write of ours under way: the write, the block it goes through (a
/// write at an address), the ledger page it lands in (0: none known), the bytes of it.
pub(super) struct Piece {
    write: u64,
    block: Option<usize>,
    page: u64,
    span: (usize, usize),
}

impl Piece {
    /// Whether the piece lands in `block` (which shows page `page`).
    fn touches(&self, block: usize, page: u64) -> bool {
        self.span.0 < self.span.1 && (self.block == Some(block) || (self.page != 0 && self.page == page))
    }
}

/// Our own writes of title memory under way (the pre-write entry, prewrite.rs: from a write's
/// authorisation to its publication), by 64 KiB piece: their bytes are reported exactly by their
/// writers (C8.2), so a block watched by its bytes leaves them out of its fingerprint while the
/// write is under way, whether the watch began before the write or after it (two writes of ours
/// into one block, a write into a block a mapping change opened, a write through a view that
/// cannot be guarded: none is a store of the title's). Its own lock, held to add, take or read;
/// never with another taken under it.
static OWN_WRITES: Mutex<Vec<Piece>> = Mutex::new(Vec::new());

fn own_writes() -> std::sync::MutexGuard<'static, Vec<Piece>> {
    OWN_WRITES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The pieces of a write of title memory `[at, at + len)`.
fn pieces_at(at: usize, len: usize) -> Vec<(Option<usize>, u64, (usize, usize))> {
    let end = at.saturating_add(len);
    let l = umem::ledger::lock();
    (at / BLOCK..end.div_ceil(BLOCK)).map(|b| (Some(b), l.shown_at((b * BLOCK) as u64).map_or(0, |(n, _)| n), span_in(b, at, end))).collect()
}

/// The pieces of a write of bytes `[offset, offset + len)` of the run of pages `numbers`.
fn pieces_of_pages(numbers: &[u64], offset: usize, len: usize) -> Vec<(Option<usize>, u64, (usize, usize))> {
    let end = offset.saturating_add(len);
    (offset / BLOCK..end.div_ceil(BLOCK)).filter_map(|i| numbers.get(i).map(|&page| (None, page, span_in(i, offset, end)))).collect()
}

/// Our own write of title memory `[at, at + len)` begins: what [`own_write_done`] takes.
pub(super) fn own_write_begins_at(at: usize, len: usize) -> u64 {
    own_write_begins(pieces_at(at, len))
}

/// Our own write of bytes `[offset, offset + len)` of the run of pages `numbers` begins.
pub(super) fn own_write_begins_pages(numbers: &[u64], offset: usize, len: usize) -> u64 {
    own_write_begins(pieces_of_pages(numbers, offset, len))
}

fn own_write_begins(pieces: Vec<(Option<usize>, u64, (usize, usize))>) -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let write = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if pieces.is_empty() || !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return 0;
    }
    // On the list first: a watch that begins from here on takes the spans from it
    // (`Unwatched::new`). Then the blocks watched already: what changed outside the spans until
    // now is kept, and the write's bytes are left out from here. (The list's lock is not held
    // while the watched blocks' is taken.)
    own_writes().extend(pieces.iter().map(|&(block, page, span)| Piece { write, block, page, span }));
    if any_unwatched() {
        for u in unwatched().iter_mut() {
            if u.ex.iter().any(|e| e.0 == write) {
                continue; // began after the write was listed: it has the spans
            }
            let (block, page) = (u.block, u.page);
            let mine: Vec<(usize, usize)> = pieces.iter().filter(|p| p.2.0 < p.2.1 && (p.0 == Some(block) || (p.1 != 0 && p.1 == page))).map(|p| p.2).collect();
            if !mine.is_empty() {
                u.look();
                u.ex.extend(mine.into_iter().map(|span| (write, span)));
                u.print = page_print_ex(u.block, &spans(&u.ex));
            }
        }
    }
    write
}

/// Our own write `write` is published: its bytes are in the fingerprints again, so that a store of
/// the title's into them from here on is seen like any other. What changed outside them until
/// now is kept.
pub(super) fn own_write_done(write: u64) {
    if write == 0 {
        return;
    }
    own_writes().retain(|p| p.write != write);
    if any_unwatched() {
        for u in unwatched().iter_mut() {
            if u.ex.iter().any(|e| e.0 == write) {
                u.look();
                u.ex.retain(|e| e.0 != write);
                u.print = page_print_ex(u.block, &spans(&u.ex));
            }
        }
    }
}

/// Whether a block is watched by its bytes (one atomic load: the writers look before they
/// resolve their pieces).
pub(super) fn any_unwatched() -> bool {
    LIVE_UNWATCHED_ANY.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// A change of what title memory shows ended: the blocks that were not readable when their
/// guarding was put off (or when a mapping change opened them) get their fingerprint now. Nothing
/// can have been stored into memory that was not mapped, so this is the window's true start (vk220:
/// 13 of 16 C8 errors were put-off blocks told as written for want of a fingerprint).
pub(super) fn remapping_done() {
    if !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut l = live();
    for (&b, print) in l.fresh_put_off.iter_mut() {
        if print.is_none() {
            *print = page_print(b);
        }
    }
    drop(l);
    for u in unwatched().iter_mut() {
        if u.print.is_none() {
            u.print = page_print_ex(u.block, &spans(&u.ex));
        }
    }
}

/// Put-off blocks told as written because their bytes changed in the window or could not be read.
pub(crate) static PUT_OFF_SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A fingerprint of the bytes of `block` now (`None`: part of it is not committed and readable).
/// For the blocks whose first guarding was put off: equal before and after means no store landed
/// in between.
fn block_print(block: usize) -> Option<u64> {
    block_print_ex(block, &[])
}

/// `block_print` without the block-relative byte spans `ex`.
fn block_print_ex(block: usize, ex: &[(usize, usize)]) -> Option<u64> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let (start, end) = (block * BLOCK, (block + 1) * BLOCK);
    let mut at = start;
    while at < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 || info.State != MEM_COMMIT || info.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 || info.Protect == 0 {
            return None;
        }
        at = (info.BaseAddress as usize + info.RegionSize).max(at + 1);
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in (start..end).step_by(8) {
        if ex.iter().any(|e| (e.0..e.1).contains(&(w - start))) {
            continue;
        }
        // SAFETY: committed, readable memory (checked above); a read races no write of ours.
        let v = unsafe { std::ptr::read_volatile(w as *const u64) };
        h = (h ^ v).wrapping_mul(0x0100_0000_01b3);
    }
    Some(h)
}

/// The fingerprint of the physical page `block` shows, read through any view of it that the CPU
/// can read (vk224: 28 C8 errors were blocks of a GPU-only view, which has no CPU mapping, told as
/// written for want of a fingerprint; a store reaches such a page only through a CPU view).
fn page_print(block: usize) -> Option<u64> {
    page_print_ex(block, &[])
}

/// `page_print` without the block-relative byte spans `ex` (the same offsets at every view).
fn page_print_ex(block: usize, ex: &[(usize, usize)]) -> Option<u64> {
    block_print_ex(block, ex).or_else(|| same_page(block).into_iter().find_map(|b| block_print_ex(b, ex)))
}

/// Notes `[at, at + len)` written, for vkback.
pub(super) fn live_note(at: usize, len: usize) {
    if len == 0 || !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let o = ORIGIN.with(std::cell::Cell::get);
    live_written().push((at, at.saturating_add(len), o));
}

/// A write fault at `at` in a block vkback has guarded that the guards no longer hold as
/// read-only (a remapping cleared their note after we protected it): write access back, noted.
/// A store like any other (C8 step 5; audit A5: this path opened the block with no
/// synchronisation): `ours` false, it passes the pre-write entry first, with no lock held.
pub(super) fn live_reopen(at: usize, ours: bool) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let block = at / BLOCK;
    if !live().blocks.contains_key(&block) {
        return false;
    }
    let state = super::c8trace::block_state(block);
    let synced = if ours { super::c8trace::SYNC_NONE } else { super::prewrite::store(at) };
    super::c8trace::note(super::c8trace::Path::Reopen, at, 0, state, synced);
    let mut old = 0;
    // SAFETY: a block of title memory we may have made read-only.
    let ok = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0;
    if ok {
        live_written().push((block * BLOCK, (block + 1) * BLOCK, origin::REOPEN));
    }
    ok
}

/// Diagnostics, since the start: blocks vkback guards whose pages other views show (covered as
/// [`cover`] does), and of those, the times one could not be covered (then watched by its bytes:
/// [`Unwatched`]).
pub(crate) static LIVE_ALIASES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Makes the blocks read-only that are not already, and notes them guarded (not clean: the D3D12
/// path's own asking still copies them once). Leaves out blocks that fail (not mapped now) and
/// blocks the kernel writes or a remapping changes now (`Guards::kernel`, `Guards::changing`:
/// [`guard`] leaves those as they are too). Called with the guards held; [`PROTECTED`] is set
/// ahead of the protection, as [`guard`] does, so a fault in between waits for the lock.
///
/// Every other view of a guarded block's pages is made read-only too, as [`protect`] does with
/// [`cover`]: the title writes a texture's pages through another view of them (the Bink intro's
/// planes: guarded, read-only and never faulting while the video played, b3/b5), and [`open`]
/// then opens and notes every view, the texture's own among them. Returns the guarded blocks
/// whose other views could not all be made read-only: a write through those does not fault, so
/// the caller watches them by their bytes until they can be ([`Unwatched`]).
fn live_protect(g: &mut Guards, covers: &mut BTreeMap<usize, usize>, blocks: impl Iterator<Item = usize>) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let busy = |b: usize| g.kernel.iter().chain(&g.changing).any(|&(from, to)| from <= b && b < to);
    let asked: Vec<usize> = blocks.collect();
    let todo: Vec<usize> = asked.iter().copied().filter(|&b| !g.protected.contains(b) && !busy(b)).collect();
    let set = |from: usize, to: usize| {
        if super::gpu_only_blocks(from, to) {
            return true;
        }
        // Armed for reads (readguard.rs): no access now, read-only when disarmed.
        if (from..to).any(super::readguard::is_armed) {
            return (from..to).all(|b| super::readguard::keep(b, PAGE_READONLY) || {
                let mut old = 0;
                // SAFETY: title memory; only its protection changes.
                unsafe { VirtualProtect((b * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) != 0 }
            });
        }
        let mut old = 0;
        // SAFETY: title memory; only its protection changes.
        unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READONLY, &mut old) != 0 }
    };
    let mut i = 0;
    while i < todo.len() {
        let mut k = i + 1;
        while k < todo.len() && todo[k] == todo[k - 1] + 1 {
            k += 1;
        }
        for &b in &todo[i..k] {
            PROTECTED.set(b);
        }
        if set(todo[i], todo[k - 1] + 1) {
            for &b in &todo[i..k] {
                g.protected.insert(b);
            }
        } else {
            for &b in &todo[i..k] {
                if set(b, b + 1) {
                    g.protected.insert(b);
                } else {
                    PROTECTED.clear(b);
                }
            }
        }
        i = k;
    }
    live_cover(g, covers, &asked)
}

/// [`cover`] for vkback's blocks (in order): the other views of those of them that are guarded
/// now are made read-only ([`protect_alias`]) and noted in `covers`. Returns the blocks not all of
/// whose views could be. The views are the ledger's (C8 step 3: every address that shows the
/// page, [`other_views`]).
fn live_cover(g: &mut Guards, covers: &mut BTreeMap<usize, usize>, blocks: &[usize]) -> Vec<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut uncovered = vec![];
    for (block, others) in other_views(blocks) {
        if !g.protected.contains(block) {
            continue;
        }
        LIVE_ALIASES[0].fetch_add(1, Relaxed);
        g.aliased.insert(block);
        // Every view, not up to the first that fails.
        let covered = others.into_iter().fold(true, |all, other| {
            covers.insert(other, block);
            LIVE_BLOCKS.set(other);
            protect_alias(g, other) & all
        });
        if !covered {
            uncovered.push(block);
        }
    }
    if !uncovered.is_empty() {
        let n = LIVE_ALIASES[1].fetch_add(uncovered.len() as u64, Relaxed);
        static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !TOLD.swap(true, Relaxed) {
            tracing::info!(
                block = format_args!("{:#x}", uncovered[0] * BLOCK),
                so_far = n + uncovered.len() as u64,
                "vkback guards: another view of a guarded texture page could not be made read-only; \
                 watched by its bytes at each batch until it can (counted in LIVE_ALIASES)"
            );
        }
    }
    uncovered
}

/// The runtime mapped `[at, at + len)` (the ledger shows it already): a block of it that shows a
/// page guarded through another address is made read-only with it at once, before the title can
/// store through it (C8 step 6: a mapping is not a write; until 2026-12-07 every guarded view of
/// the page was opened instead and the new view stayed writable until the next batch, so the
/// stores that followed through it were not synchronised). Where the new view cannot be made
/// read-only now (the runtime is still changing it), the guarded views of its page are opened as
/// a mapping change opens them: fingerprinted, guarded and covered again with the next batch.
pub(super) fn views_mapped(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let blocks: Vec<usize> = (at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).collect();
    let pairs = other_views(&blocks);
    // (A block is noted in `PROTECTED` ahead of the look at its page's views.)
    if !pairs.iter().any(|(_, others)| others.iter().any(|&o| PROTECTED.any(o, o + 1))) {
        return;
    }
    let mut g = guards();
    let mut l = live();
    let mut open = vec![];
    for (block, others) in pairs {
        let guarded: Vec<usize> = others.into_iter().filter(|&o| g.protected.contains(o)).collect();
        if guarded.is_empty() || g.protected.contains(block) {
            continue;
        }
        if protect_alias(&mut g, block) {
            // The block of vkback's this view covers from now on (none: a tracker's guard).
            let target = guarded.iter().find_map(|o| if l.blocks.contains_key(o) { Some(*o) } else { l.covers.get(o).copied().filter(|t| l.blocks.contains_key(t)) });
            if let Some(target) = target {
                l.covers.insert(block, target);
                LIVE_BLOCKS.set(block);
            }
        } else {
            open.extend(guarded);
        }
    }
    drop(l);
    if !open.is_empty() {
        open.sort_unstable();
        open.dedup();
        with_origin(origin::MAPPING, || super::unguard(&mut g, &open));
    }
}

/// Blocks of vkback's a store can reach without a fault: guarded ones one of whose other views
/// could not be made read-only (`uncovered`, `live_cover`), or ones left open. Watched by their
/// bytes from now ([`Unwatched`]).
fn watch_uncovered(blocks: Vec<usize>, uncovered: bool) {
    if blocks.is_empty() {
        return;
    }
    let mut un = unwatched();
    for b in blocks {
        if !un.iter().any(|u| u.block == b) {
            let u = Unwatched::new(b, uncovered);
            un.push(u);
        }
    }
}

/// vkback's guard requests: (start, length) ranges to guard, or to stop guarding with
/// `length | 1 << 63`.
///
/// shortcut: a write between vkback's first fill (when the GPU runs it) and the guard going up
/// here is not seen until the next write. Counting each new range as written closed that, but
/// filled every texture twice: the title places thousands of textures anew a second during the
/// intro (tex-r3: 7.6 s of refills per 5 s).
pub(crate) fn live_guard(ranges: &[(u64, u64)]) {
    const UNGUARD: u64 = 1 << 63;
    if ranges.is_empty() {
        return;
    }
    LIVE_ON.store(true, std::sync::atomic::Ordering::Relaxed);
    install();
    // While a remapping is under way, protecting could outlive its note: then at the next batch.
    let reading = title_memory_reading_now();
    let mut g = guards();
    let mut l = live();
    let mut fresh = vec![];
    let mut began = vec![];
    for &(a, n) in ranges {
        let unguard = n & UNGUARD != 0;
        let (a, n) = (a as usize, (n & !UNGUARD) as usize);
        fault4k::ranged(a, n, unguard);
        for b in a / BLOCK..a.saturating_add(n).div_ceil(BLOCK) {
            if unguard {
                if let Some(c) = l.blocks.get_mut(&b) {
                    *c -= 1;
                    if *c == 0 {
                        l.blocks.remove(&b);
                        if !l.covers.contains_key(&b) {
                            LIVE_BLOCKS.clear(b);
                        }
                    }
                }
            } else {
                let n = l.blocks.entry(b).or_default();
                *n += 1;
                if *n == 1 {
                    began.push(b);
                }
                LIVE_BLOCKS.set(b);
                fresh.push(b);
            }
        }
    }
    fresh.sort_unstable();
    fresh.dedup();
    // A block vkback did not want until now: what was watched of it by its bytes belongs to a
    // guard that went (a mapping change opened it since). The copy this guard is for is filled
    // after the guard is up, so every store until now is in that fill: nothing of before is told.
    if !began.is_empty() && any_unwatched() {
        unwatched().retain(|u| !began.contains(&u.block));
    }
    // Entries of blocks vkback let go: dropped now and then, not per unguard (no reverse index).
    // Stale ones are skipped where they are read, so how often this runs changes no outcome; once
    // the map has grown to twice what the last pruning kept, the cost stays a constant per entry.
    // (The old rule pruned whenever the map held more than 65,536 entries: with more live entries than
    // that, a `retain` over the whole map at every batch, 10-14 % of the title's submitting thread in the
    // streaming, twait t2. The A/B switch `XUMA_LIVE_PRUNE_GROW` was removed in the merge, rule 28:
    // prunings 7.5-7.9 s -> 0 per 45 s of stream-in, title-waits.md.)
    let floor = (2 * l.covers_kept).max(1 << 16);
    if l.covers.len() > floor {
        let began = std::time::Instant::now();
        let LiveGuards { covers, blocks, covers_kept, .. } = &mut *l;
        covers.retain(|other, b| {
            let kept = blocks.contains_key(b);
            if !kept && !blocks.contains_key(other) {
                LIVE_BLOCKS.clear(*other);
            }
            kept
        });
        *covers_kept = covers.len();
        #[cfg(feature = "vklive")]
        {
            let w = &crate::vklive::LIVE_WAITS;
            w[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            w[5].fetch_add(began.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let _ = began;
    }
    if reading.is_some() {
        // A view that cannot be made read-only now: the block is watched by its bytes from here
        // (its own guard is up; the look comes after it). C8 step 6: until 2026-12-07 such a block
        // was told as written at every batch, a note with no store behind it.
        let uncovered = live_protect(&mut g, &mut l.covers, fresh.iter().copied());
        watch_uncovered(uncovered, true);
        // A new block the kernel writes or the runtime changes right now was left open: watched
        // by its bytes too, and guarded with a later batch. (Until 2026-12-07 it was left out
        // and nothing guarded it afterwards: stores into it were seen by nothing. A block that
        // is not mapped needs no watch: no store can land, and its mapping is an identity
        // change the ledger tells.)
        let busy: Vec<usize> = fresh.iter().copied().filter(|&b| !g.protected.contains(b) && g.left_alone(b)).collect();
        watch_uncovered(busy, false);
    } else {
        for &b in &fresh {
            l.fresh_put_off.entry(b).or_insert_with(|| page_print(b));
        }
        l.rearm.extend(fresh);
    }
}

/// vkback's guard requests taken at once, on the renderer's thread (vkback `texwatch::ARM_NOW`,
/// set through `OP_LIVE_ARM` when both sides share a process): `n` pairs (title address, length
/// with the flag bits) at `pairs`. The guard of a new copy is up when this returns, before the
/// copy's fill is recorded, so a store is either in the fill or faults into the guard (audit
/// P1-5a). Where the guarding has to be put off (a remapping under way), the block is told as
/// written once when it is guarded.
pub(crate) extern "C" fn live_arm_now(pairs: *const u64, n: usize) {
    if pairs.is_null() || n == 0 {
        return;
    }
    // SAFETY: the renderer passes `n` pairs that live for the call.
    let flat = unsafe { std::slice::from_raw_parts(pairs, 2 * n) };
    let ranges: Vec<(u64, u64)> = flat.chunks_exact(2).map(|p| (p[0], p[1])).collect();
    live_guard(&ranges);
}

/// `XUMA_WRITTEN_LOG=<file>` (diagnostic, page states): one line a batch, the blocks of vkback's
/// copies told written in it, by their physical page (the ledger's number, the same through every
/// alias) with `g` when the page is marked GPU-written (`umem::pagesync`) and its view count:
/// `<batch> <us> <number>[g]/<views> ...`. Read offline (scratch `pagestate.py`) to simulate
/// watched / CPU-active / GPU-owned states: the faults a CPU-active state removes and the fills
/// it adds.
fn written_log(merged: &[(usize, usize, u16)], blocks: &std::collections::BTreeMap<usize, u32>) {
    use std::fmt::Write as _;
    use std::io::Write as _;
    use std::sync::{Mutex, OnceLock};
    static LOG: OnceLock<Option<Mutex<(std::io::BufWriter<std::fs::File>, u64, std::time::Instant)>>> = OnceLock::new();
    let Some(m) = LOG
        .get_or_init(|| {
            let path = std::env::var("XUMA_WRITTEN_LOG").ok().filter(|p| !p.is_empty())?;
            let f = std::fs::File::create(path).ok()?;
            Some(Mutex::new((std::io::BufWriter::new(f), 0, std::time::Instant::now())))
        })
        .as_ref()
    else {
        return;
    };
    let mut line = String::new();
    {
        let ledger = umem::ledger::lock();
        let mut seen = std::collections::BTreeSet::new();
        for &(s, e, _) in merged {
            for b in s / BLOCK..e.div_ceil(BLOCK) {
                if !blocks.contains_key(&b) || !seen.insert(b) {
                    continue;
                }
                let st = ledger.sync_state((b * BLOCK) as u64);
                let _ = write!(line, " {}{}/{}", st.number, if st.written { "g" } else { "" }, st.views);
            }
        }
    }
    let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
    g.1 += 1;
    let (n, us) = (g.1, g.2.elapsed().as_micros());
    let _ = writeln!(g.0, "{n} {us}{line}");
}

/// Diagnostics: how the blocks guarded again spread (every 5 s, then reset): distinct blocks,
/// guardings in all, and the hottest blocks with their counts. A block guarded again at nearly
/// every batch is written between nearly every two: its guard tells nothing new each time and
/// costs a fault and two protection changes.
fn hot_blocks_note(want: &BTreeSet<usize>) {
    use std::sync::{Mutex, OnceLock};
    static HOT: OnceLock<Mutex<(std::time::Instant, std::collections::HashMap<usize, u32>, u64)>> = OnceLock::new();
    let m = HOT.get_or_init(|| Mutex::new((std::time::Instant::now(), std::collections::HashMap::new(), 0)));
    let mut h = m.lock().unwrap_or_else(|e| e.into_inner());
    h.2 += 1;
    for &b in want {
        *h.1.entry(b).or_default() += 1;
    }
    if h.0.elapsed().as_secs() >= 5 && !h.1.is_empty() {
        let total: u64 = h.1.values().map(|&n| u64::from(n)).sum();
        let mut top: Vec<(usize, u32)> = h.1.iter().map(|(&b, &n)| (b, n)).collect();
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let batches = h.2;
        let hot = top.iter().filter(|&&(_, n)| u64::from(n) * 2 >= batches).count();
        let hot_share: u64 = top.iter().filter(|&&(_, n)| u64::from(n) * 2 >= batches).map(|&(_, n)| u64::from(n)).sum();
        let list: Vec<String> = top.iter().take(12).map(|&(b, n)| format!("{:#x} {n}", b * BLOCK)).collect();
        tracing::info!(
            "blocks guarded again in 5 s: {} distinct, {total} guardings over {batches} batches; {hot} blocks at half the batches or more ({hot_share} guardings); hottest: {}",
            top.len(),
            list.join(", ")
        );
        *h = (std::time::Instant::now(), std::collections::HashMap::new(), 0);
    }
}

/// What was written since the last batch (merged ranges), with vkback's blocks among it guarded
/// again first: a write after this faults anew and goes with a later batch.
pub(crate) fn live_take_written() -> Vec<(usize, usize, u16)> {
    if !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return vec![];
    }
    let reading = title_memory_reading_now();
    let mut g = guards();
    let mut l = live();
    let mut w = std::mem::take(&mut *live_written());
    if w.is_empty() && !any_unwatched() && (l.rearm.is_empty() || reading.is_none()) {
        return vec![];
    }
    w.sort_unstable();
    let mut merged: Vec<(usize, usize, u16)> = vec![];
    for (s, e, o) in w {
        match merged.last_mut() {
            Some(m) if s <= m.1 => {
                m.1 = m.1.max(e);
                m.2 |= o;
            }
            _ => merged.push((s, e, o)),
        }
    }
    let mut want: BTreeSet<usize> = std::mem::take(&mut l.rearm);
    // New blocks whose guarding was put off: guarded with this batch (below, when no remapping is
    // under way; they are in `rearm`), then looked at: told as written only if their bytes changed
    // since (or cannot be read). The look comes after the guard is up: a store before it changed
    // the bytes, a store after it faults.
    let put_off = if reading.is_some() { std::mem::take(&mut l.fresh_put_off) } else { BTreeMap::new() };
    // Blocks watched by their bytes (opened by mapping changes or our own writes, or with a view
    // that could not be covered): guarded and covered again (when vkback still wants them),
    // looked at after. One that is another view of a vkback block's page (a kernel read or a
    // mapping change through an alias) names that block: guarding it again covers the view
    // again, and a store seen there is told at the block. (Until 2026-12-07 such a view was
    // dropped here and stayed writable: the title's later stores through it were seen by nothing.)
    let watched: Vec<(Unwatched, usize)> = if reading.is_some() {
        std::mem::take(&mut *unwatched())
            .into_iter()
            .filter_map(|u| {
                let target = if l.blocks.contains_key(&u.block) { Some(u.block) } else { l.covers.get(&u.block).copied().filter(|t| l.blocks.contains_key(t)) };
                target.map(|t| (u, t))
            })
            .collect()
    } else {
        // A remapping is under way: next batch.
        Vec::new()
    };
    want.extend(watched.iter().map(|(_, t)| *t));
    let mut through_other_views = vec![];
    for &(s, e, o) in &merged {
        want.extend(l.blocks.range(s / BLOCK..e.div_ceil(BLOCK)).map(|(&b, _)| b));
        // Written through another view of a vkback block's pages (the Bink planes: the title writes
        // them at title-0x600000000, b8): that block's bytes changed, and the view that was
        // written is open now; guarding the block again covers it again, as the D3D12 path's next
        // refresh of the texture does (`protect` -> `cover`).
        for (_, &b) in l.covers.range(s / BLOCK..e.div_ceil(BLOCK)) {
            if l.blocks.contains_key(&b) && want.insert(b) {
                through_other_views.push((b * BLOCK, (b + 1) * BLOCK, o | origin::OTHER_VIEW));
            }
        }
    }
    merged.extend(through_other_views);
    if reading.is_some() {
        // Blocks that fail are not mapped now: a mapping is an identity change the ledger tells,
        // and they are guarded again then.
        #[cfg(feature = "vklive")]
        crate::vklive::LIVE_WAITS[7].fetch_add(want.len() as u64, std::sync::atomic::Ordering::Relaxed);
        hot_blocks_note(&want);
        let uncovered = live_protect(&mut g, &mut l.covers, want.into_iter());
        let changed: Vec<(usize, bool)> = put_off.into_iter().filter(|(b, before)| l.blocks.contains_key(b) && (before.is_none() || *before != page_print(*b))).map(|(b, before)| (b, before.is_none())).collect();
        PUT_OFF_SEEN.fetch_add(changed.len() as u64, std::sync::atomic::Ordering::Relaxed);
        merged.extend(changed.into_iter().map(|(b, unknown)| (b * BLOCK, (b + 1) * BLOCK, origin::PUT_OFF | if unknown { origin::UNKNOWN } else { 0 })));
        // (A block unreadable now is not mapped: no store can have landed; its next mapping is an
        // identity change the ledger tells. Readable now but not then: unknown, told.)
        // The looks come after the guards are up: a store before changed the bytes, a store
        // after faults. A block that could not be guarded again (the kernel writes it, the
        // runtime changes it, it is not mapped), or one of whose views could not be covered,
        // stays watched by its bytes: a store there is seen by them, and only then told.
        let mut kept: Vec<Unwatched> = Vec::new();
        for (mut u, target) in watched {
            u.look();
            if std::mem::take(&mut u.changed) {
                let why = if u.uncovered { origin::UNCOVERED } else { origin::UNWATCHED };
                merged.push((target * BLOCK, (target + 1) * BLOCK, why | if target == u.block { 0 } else { origin::OTHER_VIEW } | if std::mem::take(&mut u.unknown) { origin::UNKNOWN } else { 0 }));
            }
            // Still open because the kernel writes it or the runtime changes it (one that is not
            // mapped needs no watch: no store can land there).
            let open = !g.protected.contains(u.block) && g.left_alone(u.block);
            u.uncovered = !open && uncovered.contains(&target);
            if (open || u.uncovered) && !kept.iter().any(|k| k.block == u.block) {
                kept.push(u);
            }
        }
        let fresh: Vec<usize> = uncovered.into_iter().filter(|b| !kept.iter().any(|k| k.block == *b)).collect();
        unwatched().extend(kept);
        watch_uncovered(fresh, true);
    } else {
        // A remapping is under way: protecting now could outlive its note; next batch.
        l.rearm = want;
    }
    written_log(&merged, &l.blocks);
    merged
}


/// `XUMA_FAULT_4K=1` (diagnostic, guard granularity, lead 2026-12-10): which write faults on
/// vkback's 64 KiB blocks land on a 4 KiB page that holds bytes of a watched range, and which land
/// on a 4 KiB page beside them (the 64 KiB block shared with other data). The second kind is what
/// guards of 4 KiB pages (`VirtualProtect`'s unit) would not take. Logged every 5 s.
pub(crate) mod fault4k {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};

    const P4: usize = 4096;
    static PAGES: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);
    /// Write faults on vkback blocks: on a watched 4 KiB page, beside one; faults elsewhere.
    static FAULTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("XUMA_FAULT_4K").is_ok_and(|v| v.trim() == "1"))
    }

    /// A range vkback asks to guard (or no longer: `unguard`), counted by its 4 KiB pages.
    pub(crate) fn ranged(a: usize, n: usize, unguard: bool) {
        if !on() || n == 0 {
            return;
        }
        let mut g = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(HashMap::new);
        for p in a / P4..(a + n).div_ceil(P4) {
            if unguard {
                if let Some(c) = m.get_mut(&p) {
                    *c -= 1;
                    if *c == 0 {
                        m.remove(&p);
                    }
                }
            } else {
                *m.entry(p).or_default() += 1;
            }
        }
    }

    /// A write fault at `at`; `live`: on a block vkback guards.
    pub(crate) fn fault(at: usize, live: bool) {
        if !on() {
            return;
        }
        let k = if !live {
            2
        } else if PAGES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.contains_key(&(at / P4))) {
            0
        } else {
            1
        };
        FAULTS[k].fetch_add(1, Relaxed);
        static SAID: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let mut s = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if s.is_none_or(|t| t.elapsed().as_secs() >= 5) {
            *s = Some(std::time::Instant::now());
            let f: Vec<u64> = FAULTS.iter().map(|c| c.load(Relaxed)).collect();
            tracing::info!("write faults since the start (XUMA_FAULT_4K): on a watched 4 KiB page {}, beside one in a vkback block {}, outside vkback blocks {}", f[0], f[1], f[2]);
        }
    }
}
