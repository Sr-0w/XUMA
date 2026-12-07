//! vkback live guards (split from watch.rs, AGENTS.md rule 4): the texture ranges vkback names are
//! guarded, writes to them are noted, and each batch takes the notes and guards the blocks again.

use super::*;

// ---- vkback live: title writes pushed to the renderer -------------------------------------------
//
// The D3D12 path asks, per submission, which pages of each texture it samples were written
// (`writes`). vkback (`BOXON_VKBACK`) renders in the unix library and cannot ask; instead it
// names the texture ranges to guard (`OP_LIVE_GUARDS`, [`live_guard`]) and the stores the guards
// see come to it: every guard fault and every block whose guard was opened is noted, and at each
// batch handed to the unix side ([`live_take_written`]) the notes go along and the blocks are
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
    /// A write through one opens only it ([`open`] with `BOXON_OPEN_ONE_VIEW`, the default), and
    /// is noted at its own address, which is no block of vkback's: this says which block to guard
    /// again (and so cover again) and tell as written. Stale entries (the block no longer
    /// vkback's) are skipped.
    covers: BTreeMap<usize, usize>,
    /// How many `covers` entries the last pruning kept: the next one waits until there are twice
    /// as many ([`live_guard`]).
    covers_kept: usize,
    /// Blocks of texture copies the GPU writes, with the number of such ranges in each: a store
    /// into one is synchronised first ([`sync_before_store`]).
    sync: BTreeMap<usize, u32>,
}

/// The blocks of [`LiveGuards::sync`], for the fault handler's look without a lock.
static SYNCED: Bits = Bits::new();

/// Blocks of textures the title's lists write on the GPU (copies, resolves) recorded since the
/// renderer last synchronised a store there: marked by the PE side when it records the write, so a
/// store the title makes before the renderer, behind it, reaches that write and asks for its own
/// marks ([`LiveGuards::sync`]) is synchronised too (vk214: 16 stores a run came 5,000-17,000
/// events after such a write and were not). Cleared by the synchronisation it causes; the next
/// recorded write marks again. An extra synchronisation costs a round trip and finds nothing
/// ahead; it never changes a result.
static SYNC_EARLY: Bits = Bits::new();

/// The stream position of each early mark (its Execute's): cleared only by an acknowledgement of a
/// later position (`early_acknowledged`), never by a synchronisation alone (C8 step 4).
static EARLY_AT: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());

/// The title executes a list that writes texture memory `[at, at + len)` on the GPU, at stream
/// position `position` (see [`SYNC_EARLY`]).
pub(crate) fn sync_early(at: usize, len: usize, position: u64) {
    if len == 0 {
        return;
    }
    let mut e = EARLY_AT.lock().unwrap_or_else(|e| e.into_inner());
    for b in at / BLOCK..at.saturating_add(len).div_ceil(BLOCK) {
        let p = e.entry(b).or_insert(0);
        *p = (*p).max(position);
        SYNC_EARLY.set(b);
    }
}

/// The renderer answered a synchronisation sent at stream position `position`: it handled every
/// Execute before it and published its own marks for the copies they write (vkback live.rs
/// answers after `TexWatch::publish`). Early marks of Executes before that position are covered and
/// go; later ones stay.
pub(crate) fn early_acknowledged(position: u64) {
    let mut e = EARLY_AT.lock().unwrap_or_else(|e| e.into_inner());
    let done: Vec<usize> = e.iter().filter(|&(_, &p)| p < position).map(|(&b, _)| b).collect();
    for b in done {
        e.remove(&b);
        SYNC_EARLY.clear(b);
    }
}

/// Blocks of other views of a [`SYNCED`] block's pages (`live_cover`; never cleared: a set bit
/// only says to look the block up).
static SYNC_COVER: Bits = Bits::new();

/// Synchronisation on CPU access (docs/xuma/cpu-access-sync.md), called by the write-fault handler
/// before it opens guarded block `block`, with no lock of ours held: if the block (or the block of
/// a texture whose pages this view shows) is memory a GPU-written texture copy is made from, the
/// renderer first writes the copies that are ahead back into title memory, and this thread waits
/// for it. The store then lands over what the GPU wrote.
/// The blocks that show the physical page `block` shows: itself and every other view of it (C8 step
/// 3: a synchronisation is a fact of the page, and every alias gets it; vk222: 16 of 26 C8 errors
/// were writes through another view of a marked page).
fn same_page(block: usize) -> Vec<usize> {
    let mut v: Vec<usize> = crate::sections::pages_of(block * BLOCK).into_iter().map(|a| a / BLOCK).collect();
    if !v.contains(&block) {
        v.push(block);
    }
    v
}

/// Whether the page `block` shows carries an early mark through any of its views (they stay
/// until the renderer acknowledges a later position: `early_acknowledged`).
fn take_early(block: usize) -> bool {
    same_page(block).into_iter().any(|b| SYNC_EARLY.any(b, b + 1))
}

/// Whether the page `block` shows is memory a GPU-written copy is made from, through any view.
fn page_synced(block: usize) -> bool {
    same_page(block).into_iter().any(|b| SYNCED.any(b, b + 1))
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
    for (b, print, ex) in LIVE_UNWATCHED.lock().unwrap_or_else(|e| e.into_inner()).iter_mut() {
        if print.is_none() && (first..last).contains(b) {
            *print = page_print_ex(*b, *ex);
        }
    }
}

/// The guard and synchronisation marks of `block` now (`c8trace`).
pub(super) fn block_state(block: usize) -> u64 {
    use super::c8trace as t;
    let mut s = 0;
    if super::PROTECTED.any(block, block + 1) {
        s |= t::PROTECTED;
    }
    if SYNCED.any(block, block + 1) {
        s |= t::SYNCED;
    }
    if SYNC_EARLY.any(block, block + 1) {
        s |= t::EARLY;
    }
    if SYNC_COVER.any(block, block + 1) {
        s |= t::COVER;
    }
    s
}

/// `sync_before_store`, saying what the synchronisation did (`c8trace::SYNC_*`).
pub(super) fn sync_before_store(block: usize) -> u64 {
    let early = take_early(block);
    let target = if page_synced(block) || early {
        Some(block)
    } else if SYNC_COVER.any(block, block + 1) {
        // Written through another view of such a texture's pages (the bit may be stale: looked up).
        let l = live();
        l.covers.get(&block).copied().filter(|b| l.sync.contains_key(b))
    } else {
        None
    };
    let Some(_block) = target else { return super::c8trace::SYNC_NONE };
    #[cfg(feature = "vklive")]
    if crate::vklive::sync_access(_block * BLOCK, BLOCK) {
        return super::c8trace::SYNC_MADE;
    }
    super::c8trace::SYNC_REFUSED
}

/// Synchronisation on CPU access for a write the kernel makes (a file read into title memory:
/// `kernel_writing`, `writing`): the kernel does not fault into our handler, so the blocks it
/// opens were never synchronised and its write was noted by page over copies still ahead (vk215:
/// all 16 errors of the class a run). Before the guards open, on the thread about to have the
/// kernel write: one synchronisation for the range when a block of it is memory a GPU-written
/// copy is made from (or carries an early mark). The file's bytes then land over what the GPU
/// wrote, as on the console. A runtime thread (a DirectStorage worker) is not synchronised here
/// (`vklive::sync_access` refuses it): its requests are ordered by DS-2.
pub(super) fn sync_before_kernel_write(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut any = false;
    for b in first..last {
        any |= take_early(b) | page_synced(b);
    }
    if !any && SYNC_COVER.any(first, last) {
        let l = live();
        any = (first..last).any(|b| l.covers.get(&b).is_some_and(|c| l.sync.contains_key(c)));
    }
    let state = block_state(first);
    let mut done = super::c8trace::SYNC_NONE;
    if any {
        done = super::c8trace::SYNC_REFUSED;
        #[cfg(feature = "vklive")]
        if crate::vklive::sync_access(at, len) {
            done = super::c8trace::SYNC_MADE;
        }
    }
    // (The trace's instruction field holds the length for a kernel write: no instruction.)
    super::c8trace::note(super::c8trace::Path::Kernel, at, len, state, done);
}

/// Whether `block` carries an early mark (tests).
#[cfg(test)]
pub(super) fn sync_early_marked(block: usize) -> bool {
    SYNC_EARLY.any(block, block + 1)
}

/// `page_synced` for the tests.
#[cfg(test)]
pub(super) fn page_synced_for_test(block: usize) -> bool {
    page_synced(block)
}

/// `page_print` and `block_print` for the tests.
#[cfg(test)]
pub(super) fn prints_for_test(block: usize) -> (Option<u64>, Option<u64>) {
    (block_print(block), page_print(block))
}

/// `take_early` for the tests (the synchronisation itself needs the renderer).
#[cfg(test)]
pub(super) fn take_early_for_test(block: usize) -> bool {
    take_early(block)
}

/// Whether a store into `block` is synchronised first (tests).
#[cfg(test)]
pub(super) fn sync_marked(block: usize) -> bool {
    SYNCED.any(block, block + 1)
}

static LIVE: Mutex<LiveGuards> = Mutex::new(LiveGuards {
    blocks: BTreeMap::new(),
    rearm: BTreeSet::new(),
    fresh_put_off: BTreeMap::new(),
    covers: BTreeMap::new(),
    covers_kept: 0,
    sync: BTreeMap::new(),
});

/// Written since the last batch: (start, end). A lock of its own, held only to add or take, never
/// with another taken under it: noting a write (DirectStorage's workers, the fault handler) does not
/// wait for [`LIVE`], which the renderer holds while it guards blocks again (a `VirtualProtect` per
/// run of blocks, [`live_take_written`]). A note that comes while it does goes with the next batch,
/// as one that waited for [`LIVE`] did. (DirectStorage's workers waited 0.3-0.45 ms a request for
/// [`LIVE`] during streaming, dstor m3; the A/B switch `BOXON_LIVE_NOTE_SPLIT` was removed in the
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

/// Blocks a mapping change opened (`unguard` with origin `MAPPING`), with their fingerprint then:
/// not a store (C8, step 6: a mapping fact is no write note), guarded again with the next batch and
/// told as written only if their bytes changed meanwhile ([`live_take_written`]). Its own lock, as
/// `LIVE_WRITTEN`'s: taken under the guards' lock, never with [`LIVE`].
/// Entries: (block, fingerprint, the block-relative byte span left out of it).
static LIVE_UNWATCHED: Mutex<Vec<(usize, Option<u64>, (usize, usize))>> = Mutex::new(Vec::new());

std::thread_local! {
    /// The range our own write (a kernel read, DirectStorage's copy) is about to fill: its bytes are
    /// reported exactly by the writer, at their position (C8.2), not by the guards.
    static OWN_WRITE: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Runs `f` (which opens blocks for our own write of `[at, at + len)`) with that range known.
pub(crate) fn with_own_write<R>(at: usize, len: usize, f: impl FnOnce() -> R) -> R {
    let before = OWN_WRITE.with(|c| c.replace((at, at.saturating_add(len))));
    let r = f();
    OWN_WRITE.with(|c| c.set(before));
    r
}

/// `unguard` is about to open `block` with no store seen (C8 step 6): for a mapping change, or for
/// our own write, whose bytes its writer reports exactly (vk225: every remaining C8 error was a
/// kernel read's open told late as a page note over a copy the GPU wrote after the read). The
/// block's fingerprint now, before it is writable (for our own write, without the bytes it fills),
/// and it is guarded again with the next batch and told as written only if those bytes changed
/// meanwhile: a store of another thread through the opened block.
pub(super) fn opened_without_store(block: usize) -> bool {
    let o = ORIGIN.with(std::cell::Cell::get);
    if !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) || !(o == origin::MAPPING || o == origin::KERNEL) {
        return false;
    }
    let ex = if o == origin::KERNEL {
        let (s, e) = OWN_WRITE.with(std::cell::Cell::get);
        if s >= e {
            return false;
        }
        let (lo, hi) = (block * BLOCK, (block + 1) * BLOCK);
        (s.clamp(lo, hi) - lo, e.clamp(lo, hi) - lo)
    } else {
        (0, 0)
    };
    let print = page_print_ex(block, ex);
    LIVE_UNWATCHED.lock().unwrap_or_else(|e| e.into_inner()).push((block, print, ex));
    true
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
    for (b, print, ex) in LIVE_UNWATCHED.lock().unwrap_or_else(|e| e.into_inner()).iter_mut() {
        if print.is_none() {
            *print = page_print_ex(*b, *ex);
        }
    }
}

/// Put-off blocks told as written because their bytes changed in the window or could not be read.
pub(crate) static PUT_OFF_SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A fingerprint of the bytes of `block` now (`None`: part of it is not committed and readable).
/// For the blocks whose first guarding was put off: equal before and after means no store landed
/// in between.
fn block_print(block: usize) -> Option<u64> {
    block_print_ex(block, (0, 0))
}

/// `block_print` without the block-relative bytes `[ex.0, ex.1)`.
fn block_print_ex(block: usize, ex: (usize, usize)) -> Option<u64> {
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
        if (ex.0..ex.1).contains(&(w - start)) {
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
    page_print_ex(block, (0, 0))
}

/// `page_print` without the block-relative bytes `[ex.0, ex.1)` (the same offsets at every view).
fn page_print_ex(block: usize, ex: (usize, usize)) -> Option<u64> {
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
pub(super) fn live_reopen(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let block = at / BLOCK;
    let l = live();
    if !l.blocks.contains_key(&block) {
        return false;
    }
    {
        // (c8trace: a store reopening a block vkback guards, with no synchronisation on this path.)
        super::c8trace::note(super::c8trace::Path::Reopen, at, 0, block_state(block), super::c8trace::SYNC_NONE);
    }
    let mut old = 0;
    // SAFETY: a block of title memory we may have made read-only.
    let ok = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0;
    if ok {
        live_written().push((block * BLOCK, (block + 1) * BLOCK, origin::REOPEN));
    }
    ok
}

/// Diagnostics, since the start: blocks vkback guards whose pages other views show (covered as
/// [`cover`] does), and of those, the times one could not be covered (then told as written).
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
/// whose other views could not all be made read-only: a write through those would not be seen,
/// so the caller tells them as written until they can be ([`cover`]: "not clean").
fn live_protect(g: &mut Guards, covers: &mut BTreeMap<usize, usize>, blocks: impl Iterator<Item = usize>) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let busy = |b: usize| g.kernel.iter().chain(&g.changing).any(|&(from, to)| from <= b && b < to);
    let asked: Vec<usize> = blocks.collect();
    let todo: Vec<usize> = asked.iter().copied().filter(|&b| !g.protected.contains(b) && !busy(b)).collect();
    let set = |from: usize, to: usize| {
        if super::gpu_only_blocks(from, to) {
            return true;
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
/// whose views could be.
fn live_cover(g: &mut Guards, covers: &mut BTreeMap<usize, usize>, blocks: &[usize]) -> Vec<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut uncovered = vec![];
    let mut i = 0;
    while i < blocks.len() {
        let mut k = i + 1;
        while k < blocks.len() && blocks[k] == blocks[k - 1] + 1 {
            k += 1;
        }
        for (page, others) in elsewhere(blocks[i] * BLOCK, (blocks[k - 1] + 1 - blocks[i]) * BLOCK) {
            let block = page / BLOCK;
            if !g.protected.contains(block) {
                continue;
            }
            LIVE_ALIASES[0].fetch_add(1, Relaxed);
            g.aliased.insert(block);
            // Every view, not up to the first that fails.
            let covered = others.into_iter().fold(true, |all, other| {
                covers.insert(other / BLOCK, block);
                if SYNCED.any(block, block + 1) {
                    SYNC_COVER.set(other / BLOCK);
                }
                protect_alias(g, other / BLOCK) & all
            });
            if !covered {
                uncovered.push(block);
            }
        }
        i = k;
    }
    if !uncovered.is_empty() {
        let n = LIVE_ALIASES[1].fetch_add(uncovered.len() as u64, Relaxed);
        static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !TOLD.swap(true, Relaxed) {
            tracing::info!(
                block = format_args!("{:#x}", uncovered[0] * BLOCK),
                so_far = n + uncovered.len() as u64,
                "vkback guards: another view of a guarded texture page could not be made read-only; \
                 told as written at each batch until it can (counted in LIVE_ALIASES)"
            );
        }
    }
    uncovered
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
    const SYNC: u64 = 1 << 62;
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
    for &(a, n) in ranges {
        let unguard = n & UNGUARD != 0;
        let sync = n & SYNC != 0;
        let (a, n) = (a as usize, (n & !(UNGUARD | SYNC)) as usize);
        if sync {
            // Not a guard request: which blocks a store is synchronised for (vkback texwatch.rs `SYNC`).
            for b in a / BLOCK..a.saturating_add(n).div_ceil(BLOCK) {
                if !unguard {
                    *l.sync.entry(b).or_default() += 1;
                    SYNCED.set(b);
                } else if let Some(c) = l.sync.get_mut(&b) {
                    *c -= 1;
                    if *c == 0 {
                        l.sync.remove(&b);
                        SYNCED.clear(b);
                    }
                }
            }
            continue;
        }
        for b in a / BLOCK..a.saturating_add(n).div_ceil(BLOCK) {
            if unguard {
                if let Some(c) = l.blocks.get_mut(&b) {
                    *c -= 1;
                    if *c == 0 {
                        l.blocks.remove(&b);
                    }
                }
            } else {
                *l.blocks.entry(b).or_default() += 1;
                fresh.push(b);
            }
        }
    }
    fresh.sort_unstable();
    fresh.dedup();
    // Entries of blocks vkback let go: dropped now and then, not per unguard (no reverse index).
    // Stale ones are skipped where they are read, so how often this runs changes no outcome; once
    // the map has grown to twice what the last pruning kept, the cost stays a constant per entry.
    // (The old rule pruned whenever the map held more than 65,536 entries: with more live entries than
    // that, a `retain` over the whole map at every batch, 10-14 % of the title's submitting thread in the
    // streaming, twait t2. The A/B switch `BOXON_LIVE_PRUNE_GROW` was removed in the merge, rule 28:
    // prunings 7.5-7.9 s -> 0 per 45 s of stream-in, title-waits.md.)
    let floor = (2 * l.covers_kept).max(1 << 16);
    if l.covers.len() > floor {
        let began = std::time::Instant::now();
        let LiveGuards { covers, blocks, covers_kept, .. } = &mut *l;
        covers.retain(|_, b| blocks.contains_key(b));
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
        let uncovered = live_protect(&mut g, &mut l.covers, fresh.into_iter());
        live_written().extend(uncovered.into_iter().map(|b| (b * BLOCK, (b + 1) * BLOCK, origin::UNCOVERED)));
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
    let unwatched_any = !LIVE_UNWATCHED.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
    if w.is_empty() && !unwatched_any && (l.rearm.is_empty() || reading.is_none()) {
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
    // Blocks opened by mapping changes: guarded again (when vkback still wants them), looked at after.
    let unwatched: Vec<(usize, Option<u64>, (usize, usize))> = std::mem::take(&mut *LIVE_UNWATCHED.lock().unwrap_or_else(|e| e.into_inner()));
    let unwatched: Vec<(usize, Option<u64>, (usize, usize))> = unwatched.into_iter().filter(|(b, _, _)| l.blocks.contains_key(b)).collect();
    if reading.is_none() {
        // A remapping is under way: next batch.
        LIVE_UNWATCHED.lock().unwrap_or_else(|e| e.into_inner()).extend(unwatched.iter().copied());
    }
    want.extend(unwatched.iter().map(|&(b, _, _)| b));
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
        // Blocks that fail are not mapped now: a mapping is noted written when it comes, and
        // guarded again then.
        // Blocks with a view left writable: told as written with the next batch too.
        #[cfg(feature = "vklive")]
        crate::vklive::LIVE_WAITS[7].fetch_add(want.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let uncovered = live_protect(&mut g, &mut l.covers, want.into_iter());
        live_written().extend(uncovered.into_iter().map(|b| (b * BLOCK, (b + 1) * BLOCK, origin::UNCOVERED)));
        let changed: Vec<(usize, bool)> = put_off.into_iter().filter(|(b, before)| l.blocks.contains_key(b) && (before.is_none() || *before != page_print(*b))).map(|(b, before)| (b, before.is_none())).collect();
        PUT_OFF_SEEN.fetch_add(changed.len() as u64, std::sync::atomic::Ordering::Relaxed);
        merged.extend(changed.into_iter().map(|(b, unknown)| (b * BLOCK, (b + 1) * BLOCK, origin::PUT_OFF | if unknown { origin::UNKNOWN } else { 0 })));
        // (A block unreadable now is not mapped: no store can have landed; its next mapping is an
        // identity change the ledger tells. Readable now but not then: unknown, told.)
        let moved: Vec<usize> = unwatched.into_iter().filter(|&(b, before, ex)| match (before, page_print_ex(b, ex)) {
            (_, None) => false,
            (Some(x), Some(y)) => x != y,
            (None, Some(_)) => true,
        }).map(|(b, _, _)| b).collect();
        merged.extend(moved.into_iter().map(|b| (b * BLOCK, (b + 1) * BLOCK, origin::UNWATCHED)));
    } else {
        // A remapping is under way: protecting now could outlive its note; next batch.
        l.rearm = want;
    }
    merged
}

