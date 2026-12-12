//! Read guards over the memory of GPU-written texture copies (docs/xuma/audit/memory.md M18;
//! contracts C3, C8.7, C9.3).
//!
//! On the console a page has one copy of its bytes: once the title waited on the fence behind a
//! GPU write, its CPU reads see what the GPU wrote (E2 in memory.md). Here a texture the GPU writes
//! is a Vulkan image ahead of its title memory until it is written back. The store side is the
//! pre-write entry (prewrite.rs: a store faults on a read-only block and is synchronised first).
//! This is the read side, the same mechanism one step earlier: while a copy over a page is ahead,
//! every view of the page has **no access**; the first access faults, is synchronised (the
//! renderer writes back the copies that are ahead over the page, `SYNC` with "read"), and the
//! block gets its protection back. The renderer arms the pages again when its GPU writes the copy
//! again (`umem::pagesync::read_guard`), at recording, before the fence the title can wait on.
//!
//! Generic: no table of formats or sizes (the old renderer wrote back four kinds by their
//! description); any copy any CPU code reads is right, and a copy nothing reads costs nothing but
//! its arming.
//!
//! Interplay with the store guards. A block armed here is PAGE_NOACCESS whatever the guards set:
//! * a guard that makes it read-only records that as the protection to give back (`keep`);
//! * opening it for a writer (`open`: a store after its synchronisation, a kernel or runtime write
//!   after its pre-write entry, a mapping change) disarms it first: the writer was synchronised,
//!   and its write lands over the written-back bytes;
//! * an unmapping forgets it (the protection goes with the view).
//!
//! Lock: `ARMED`, after the guards' (never the other way round). The fault path takes it alone.

use super::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Armed blocks: one bit each, read lock-free by the fault handler.
static READ_ARMED: Bits = Bits::new();

/// Per armed block: the protection to give back, and the arming's number.
static ARMED: Mutex<Option<HashMap<usize, (u32, u64)>>> = Mutex::new(None);
static ARMINGS: AtomicU64 = AtomicU64::new(0);

/// Counters: blocks armed, read faults synchronised, blocks disarmed by a writer.
pub(crate) static READ_GUARDS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn armed() -> std::sync::MutexGuard<'static, Option<HashMap<usize, (u32, u64)>>> {
    ARMED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether block `block` is armed.
#[inline]
pub(super) fn is_armed(block: usize) -> bool {
    READ_ARMED.any(block, block + 1)
}

/// Arms the blocks of `views` (title addresses and lengths: every view of the pages of a copy
/// that is ahead). A block already armed, not committed, or not a title view (its protection is
/// neither read-write nor read-only) is left as it is.
pub(crate) fn arm(views: &[(u64, u64)]) {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let mut a = armed();
    let map = a.get_or_insert_with(HashMap::new);
    for &(at, len) in views {
        let (first, last) = (at as usize / BLOCK, (at + len).div_ceil(BLOCK as u64) as usize);
        for block in first..last {
            if is_armed(block) || gpu_only_blocks(block, block + 1) {
                continue;
            }
            let mut old = 0;
            // Ahead of the protection, as the guards do: a fault in between finds the bit.
            READ_ARMED.set(block);
            // SAFETY: title view memory; only its protection changes.
            let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_NOACCESS, &mut old) } != 0;
            if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
                map.insert(block, (old, ARMINGS.fetch_add(1, Ordering::Relaxed) + 1));
                READ_GUARDS[0].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if done {
                // Not ours to guard: as it was.
                // SAFETY: as above.
                unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
            }
            READ_ARMED.clear(block);
        }
    }
}

/// Gives block `block` its protection back if it is armed (and, with `arming`, only if it is
/// still that arming: one made after the caller looked stands). True when it was disarmed.
fn disarm(block: usize, arming: Option<u64>) -> bool {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let mut a = armed();
    let Some(map) = a.as_mut() else { return false };
    let Some(&(protect, n)) = map.get(&block) else { return false };
    if arming.is_some_and(|k| k != n) {
        return false;
    }
    map.remove(&block);
    let mut old = 0;
    // SAFETY: a block we made no-access; it gets back what it had.
    unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, protect, &mut old) };
    READ_ARMED.clear(block);
    true
}

/// Before a writer is let into `blocks` (it was synchronised: `open`): armed ones are disarmed.
pub(super) fn opening(first: usize, last: usize) {
    if !READ_ARMED.any(first, last) {
        return;
    }
    for block in first..last {
        if is_armed(block) && disarm(block, None) {
            READ_GUARDS[2].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A guard is about to make `block` read-only: while it is armed, read-only is what it gets back
/// when disarmed, and nothing changes now. True when the block is armed (the guard counts it
/// protected without a call).
pub(super) fn keep(block: usize, protect: u32) -> bool {
    if !is_armed(block) {
        return false;
    }
    let mut a = armed();
    match a.as_mut().and_then(|m| m.get_mut(&block)) {
        Some(e) => {
            e.0 = protect;
            true
        }
        None => false,
    }
}

/// `[from, to)` is unmapped: its protection goes with the view; what was armed is forgotten.
pub(super) fn forget(from: usize, to: usize) {
    if !READ_ARMED.any(from, to) {
        return;
    }
    let mut a = armed();
    for block in from..to {
        if is_armed(block) {
            if let Some(m) = a.as_mut() {
                m.remove(&block);
            }
            READ_ARMED.clear(block);
        }
    }
}

/// A read faulted at `at` in an armed block (the fault handler): the copies over the block's page
/// are written back first (the renderer, `SYNC` "read"), then the block gets its protection back
/// and the read runs again. True when the block is no longer armed (the access can run again).
pub(super) fn read_fault(at: usize) -> bool {
    let block = at / BLOCK;
    let arming = armed().as_ref().and_then(|m| m.get(&block)).map(|e| e.1);
    let Some(arming) = arming else { return !is_armed(block) };
    prewrite::read(at);
    READ_GUARDS[1].fetch_add(1, Ordering::Relaxed);
    // The renderer may arm it again (a later GPU write): only this arming is undone.
    let back = disarm(block, Some(arming)) || !is_armed(block);
    umem::pagesync::read_released();
    back
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualQuery, MEMORY_BASIC_INFORMATION};

    fn protection(at: usize) -> u32 {
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own allocation.
        unsafe { VirtualQuery(at as *const _, &mut m, std::mem::size_of_val(&m)) };
        m.Protect
    }

    /// M18, the fault path: a read of an armed block faults into the handler, is synchronised
    /// (here no page is marked: nothing to write back) and runs again over the block's old
    /// protection; the block is disarmed and the renderer told (a release).
    #[test]
    fn a_read_of_an_armed_block_is_synchronised_and_runs_again() {
        let _serial = super::super::live_serial();
        install();
        // SAFETY: a fresh allocation of one block, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        // SAFETY: our block.
        unsafe { std::ptr::write_volatile((p + 8) as *mut u32, 0x1234_5678) };
        let (faults, releases) = (READ_GUARDS[1].load(Ordering::Relaxed), umem::pagesync::releases());
        arm(&[(p as u64, 4)]);
        assert!(is_armed(p / BLOCK));
        // SAFETY: our block; the read faults and is let run again by the handler.
        let v = unsafe { std::ptr::read_volatile((p + 8) as *const u32) };
        assert_eq!(v, 0x1234_5678);
        assert!(!is_armed(p / BLOCK));
        assert_eq!(protection(p), PAGE_READWRITE);
        assert_eq!(READ_GUARDS[1].load(Ordering::Relaxed), faults + 1);
        assert!(umem::pagesync::releases() > releases);
        // A store into an armed block: synchronised as a store, the block opened.
        arm(&[(p as u64, 4)]);
        // SAFETY: as above.
        unsafe { std::ptr::write_volatile((p + 8) as *mut u32, 7) };
        assert!(!is_armed(p / BLOCK));
        // SAFETY: allocated above.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// M18: an armed block has no access; a guard that makes it read-only meanwhile is what it
    /// gets back; a writer let in disarms it; an unmapping forgets it; an arming made after a
    /// fault looked is not undone by that fault.
    #[test]
    fn an_armed_block_has_no_access_until_disarmed_and_gives_back_what_the_guards_set() {
        use windows_sys::Win32::System::Memory::PAGE_NOACCESS;
        // SAFETY: a fresh allocation of three blocks, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        let (b0, b1, b2) = (p / BLOCK, p / BLOCK + 1, p / BLOCK + 2);
        arm(&[(p as u64, 2 * BLOCK as u64)]);
        assert!(is_armed(b0) && is_armed(b1) && !is_armed(b2));
        assert_eq!(protection(p), PAGE_NOACCESS);
        assert_eq!(protection(p + 2 * BLOCK), PAGE_READWRITE);
        // A guard makes b1 read-only meanwhile: it stays no-access, read-only is given back.
        assert!(keep(b1, PAGE_READONLY));
        assert_eq!(protection(p + BLOCK), PAGE_NOACCESS);
        let n1 = armed().as_ref().unwrap()[&b1].1;
        assert!(disarm(b1, Some(n1)));
        assert_eq!(protection(p + BLOCK), PAGE_READONLY);
        // Armed again after a fault looked: that fault's disarm leaves it.
        arm(&[(p as u64 + BLOCK as u64, 1)]);
        assert!(!disarm(b1, Some(n1)) && is_armed(b1));
        // A writer let in: disarmed, its old protection back.
        opening(b0, b0 + 1);
        assert_eq!(protection(p), PAGE_READWRITE);
        assert!(!is_armed(b0));
        // An unmapping forgets b1 (its protection goes with the view).
        forget(b0, b2 + 1);
        assert!(!is_armed(b1));
        // SAFETY: allocated above.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }
}
