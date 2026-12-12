//! The guards' protection of title memory: which ranges are views, protecting and opening
//! blocks (with their aliases), read-only views kept with the pages they show.

use super::*;

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `XUMA_GUARD_HOLES=0` looks at the first address only, as before.
pub(super) fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| xuma_core::env::enabled_unless_zero("XUMA_GUARD_HOLES"));
    let mut at = start;
    loop {
        // umem's mappings are shared memory Windows knows as private: they are guarded like views.
        if umem_has(at) {
            return true;
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `XUMA_VIEW_GUARD=0` leaves the other views as they are, as before.
pub(super) fn protect(g: &mut Guards, from: usize, to: usize) {
    protect_here(g, from, to);
    cover(g, from, to);
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`XUMA_VIEW_GUARD`).
pub(super) fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| xuma_core::env::enabled_unless_zero("XUMA_VIEW_GUARD"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the blocks `[from, to)`, which are read-only by our hand where they
/// can be: every other view of their pages is made read-only too. Where one
/// cannot be (the kernel writes through it now, or the runtime is changing
/// it), a write through it would not be seen: that block is not clean, and
/// told as written at every asking, until it can. Whether all are covered.
pub(super) fn cover(g: &mut Guards, from: usize, to: usize) -> bool {
    let mut all = true;
    for (page, others) in elsewhere(from * BLOCK, (to - from) * BLOCK) {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.aliased.insert(block);
        let mut covered = true;
        for other in others {
            covered &= protect_alias(g, other / BLOCK);
        }
        if !covered {
            all = false;
            g.clean.remove(block);
        }
    }
    all
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
pub(super) fn protect_alias(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    g.aliased.insert(block);
    // Being made read-only by another thread ([`protect_unlocked`]): noted
    // guarded already, but maybe writable yet. Not counted as covered, so
    // the block whose other view this is stays not clean and is told as
    // written at the next asking.
    if g.flying(block, block + 1) {
        return false;
    }
    if g.protected.contains(block) {
        return true;
    }
    if g.left_alone(block) || g.rests(block, rest()) {
        return false;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    if gpu_only_blocks(block, block + 1) { g.protected.insert(block); return true; } // nothing CPU-mapped to protect
    // Armed for reads (readguard.rs): no access now, read-only when disarmed.
    if readguard::keep(block, PAGE_READONLY) {
        g.protected.insert(block);
        return true;
    }
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    false
}

/// Makes blocks `[from, to)` read-only; whether they are (else they are as
/// they were: one call failed, or what is there is not ours to guard).
pub(super) fn set_read_only(from: usize, to: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    if gpu_only_blocks(from, to) { return true; } // nothing CPU-mapped to protect (gpuonly.rs)
    // Blocks armed for reads (readguard.rs) keep no access and get read-only back when disarmed.
    if (from..to).any(readguard::is_armed) {
        return (from..to).fold(true, |all, b| (readguard::keep(b, PAGE_READONLY) || set_read_only(b, b + 1)) & all);
    }
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let mut done = unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READONLY, &mut old) != 0 };
    if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        // What is there is not for us to guard (code, or memory the
        // title protects itself): as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
        done = false;
    }
    #[cfg(feature = "diagnostics")]
    {
        tally(5, (to - from) as u64);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    done
}

/// [`protect`], or [`protect_unlocked`] with the switch: the guards' lock
/// `g` is given and given back (with that, let go meanwhile).
pub(super) fn protect_owned(
    mut g: std::sync::MutexGuard<'static, Guards>,
    from: usize,
    to: usize,
) -> std::sync::MutexGuard<'static, Guards> {
    if unlocked_protect() {
        return protect_unlocked(g, from, to);
    }
    protect(&mut g, from, to);
    g
}

/// [`protect`] with the change of protection made with the guards' lock let
/// go (`XUMA_GUARDS_UNLOCKED_PROTECT=1`). Decided under the lock, made
/// without it, finished under it again:
///
/// 1. Under the lock: the blocks are set in [`PROTECTED`] and noted guarded
///    and clean, as [`protect`] notes them after the change, and a
///    [`Flight`] for them joins `Guards::flights`.
/// 2. Without it: the one call that makes them read-only; then `landed`.
/// 3. Under it again: the flight leaves the list; if the call failed, the
///    blocks still guarded are done one by one as [`protect_here`] does
///    (holes noted absent, the rest left out); the other views are
///    covered; then `done`.
///
/// Why that is as safe as holding the lock throughout:
///
/// - A write of the title's to a block while it is still writable (before
///   the call landed) does not fault and leaves it noted clean. It is a
///   write before the guard, as one just before the decision is: the
///   caller of [`guard`] copies the block after this returns, so after the
///   call landed, and the copy has it. Writes after the call fault.
/// - A fault in a block of the flight (its page read-only already, or the
///   call reverting what was not ours) finds it guarded and opens it
///   ([`open`]); [`unguard`] first waits until the call has landed
///   (`Guards::land`, with the lock held: the flight's thread needs no lock
///   for the call), so the page cannot be made read-only after it was
///   opened. So too for every other opening (our own writes, the kernel's,
///   the runtime's mapped and written pages, freed memory) and for a change
///   of mapping (`title_memory_changed`, which every unmapping and
///   remapping goes through before it forgets the blocks).
/// - Step 3 touches only blocks still guarded: one opened or forgotten
///   meanwhile stays as that left it, and since it was opened after the
///   call landed it is writable. A block noted not clean meanwhile is not
///   made clean again (nothing is noted clean in step 3).
/// - What could take the window's "guarded and clean" for "read-only":
///   another asking over the same blocks waits until the flight is done
///   ([`guards_settled`]; the ranges asked are held apart by `ASKING`
///   besides), [`publish`] leaves a flying block out of the journal's bits,
///   and [`protect_alias`] counts a flying block as not covered. A failed
///   call's blocks are corrected in step 3 before any of those can look.
///
/// The failure path of step 3 changes protections under the lock as
/// before; it is the rare one (a range across views or holes).
pub(super) fn protect_unlocked(
    mut g: std::sync::MutexGuard<'static, Guards>,
    from: usize,
    to: usize,
) -> std::sync::MutexGuard<'static, Guards> {
    // 1. Decided.
    (from..to).for_each(|block| PROTECTED.set(block));
    g.protected.insert_all(from..to);
    g.clean.insert_all(from..to);
    let flight = std::sync::Arc::new(Flight {
        from,
        to,
        landed: std::sync::atomic::AtomicBool::new(false),
        done: std::sync::atomic::AtomicBool::new(false),
    });
    g.flights.push(flight.clone());
    drop(g);
    // 2. Made, with nobody waiting for the lock meanwhile.
    let all = set_read_only(from, to);
    flight.landed.store(true, std::sync::atomic::Ordering::SeqCst);
    // 3. Finished.
    let mut g = guards_timed();
    g.flights.retain(|f| !std::sync::Arc::ptr_eq(f, &flight));
    if !all {
        let mut uncommitted_until = from;
        for block in from..to {
            if !g.protected.contains(block) {
                continue; // opened or forgotten meanwhile: as that left it
            }
            if block >= uncommitted_until && set_read_only(block, block + 1) {
                continue; // read-only now: stays guarded and clean
            }
            g.protected.remove(block);
            g.clean.remove(block);
            PUBLISHED.clear(block);
            PROTECTED.clear(block);
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
                #[cfg(feature = "diagnostics")]
                tally(9, 1);
            }
            if block < uncommitted_until {
                g.absent.insert(block);
                if known_holes() && placeholder(block) {
                    g.held.insert(block);
                }
            }
        }
    }
    cover(&mut g, from, to);
    flight.done.store(true, std::sync::atomic::Ordering::SeqCst);
    g
}

/// [`protect`] for one range, without the other views of its pages.
pub(super) fn protect_here(g: &mut Guards, from: usize, to: usize) {
    let set = set_read_only;
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    if set(from, to) {
        note(g, from, to);
        return;
    }
    let mut uncommitted_until = from;
    for block in from..to {
        // (Not one question a block of a region that is not there.)
        if block >= uncommitted_until && set(block, block + 1) {
            note(g, block, block + 1);
            continue;
        }
        PROTECTED.clear(block);
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block < uncommitted_until {
            g.absent.insert(block);
            if known_holes() && placeholder(block) {
                g.held.insert(block);
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
pub(super) fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. The same physical pages at
/// every other view of them are written by that too (the write that faulted,
/// or is ours, `crate::host::copy_mapped`, goes through one view): they are
/// clean no longer, whether they are opened as well ([`open_one_view`]) or
/// not.
pub(super) fn open(g: &mut Guards, start: usize, end: usize) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    // A writer let in was synchronised: blocks armed for reads are disarmed (readguard.rs).
    readguard::opening(first, last);
    let mut blocks: Vec<usize> = g.protected.range(first..last).collect();
    let here = blocks.len();
    let aliased: Vec<usize> = g.aliased.range(first..last).collect();
    if !aliased.is_empty() {
        let one = open_one_view();
        for block in aliased {
            g.aliased.remove(block);
            for other in crate::sections::pages_of(block * BLOCK) {
                let other = other / BLOCK;
                if one {
                    // Before the first can be written.
                    g.clean.remove(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                g.aliased.remove(other);
                if !(first..last).contains(&other) && g.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    unguard(g, &blocks);
    here
}

/// Gives write access back to `blocks`, guarded ones.
pub(super) fn unguard(g: &mut Guards, blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // None is made read-only after this by a flight ([`protect_unlocked`]).
    if !g.flights.is_empty() {
        for &block in blocks {
            g.land(block, block + 1);
        }
    }
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    for &block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
    }
    for &block in blocks {
        // C8 step 6: a block opened by a mapping change is not a store; fingerprinted before it is
        // writable, guarded again with the next batch (`live::opened_by_mapping`).
        let mapping = live::opened_without_store(block);
        let mut old = 0;
        // SAFETY: a block we made read-only (a GPU-only one was never protected: nothing to give back).
        unsafe {
            if !gpu_only_blocks(block, block + 1) && VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
                && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
            {
                // Not what we left there: the address is other memory's
                // (code's, say), which keeps its protection.
                VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
            }
        }
        PROTECTED.clear(block);
        if !mapping {
            live_note(block * BLOCK, BLOCK);
        }
    }
    #[cfg(feature = "diagnostics")]
    if !blocks.is_empty() {
        tally(8, started.elapsed().as_nanos() as u64);
    }
}

// (Our own writes of title memory, the kernel's among them, pass the one pre-write entry:
// watch/prewrite.rs, `title_write` and `title_write_pages`. Until 2026-12-07 this file had three
// entries for them, `writing`, `about_to_write` and `kernel_writing`, of which only two
// synchronised, and an alternative notice, `title_memory_written` with `XUMA_PAGE_WRITES`, that
// told an exact write as a store by page as well.)
