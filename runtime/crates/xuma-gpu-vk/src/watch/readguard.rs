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
//! * every protection the guards set goes through [`set_protection`], under this file's lock: on
//!   an armed block it is recorded as the protection to give back, never put on the block;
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

/// Whether the page at `at` is committed and allows a read now (a read that faulted on an armed
/// block may find it disarmed by another reader by the time the handler looks: it runs again).
fn readable_now(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut m, std::mem::size_of_val(&m)) };
    // PAGE_READONLY 2, READWRITE 4, WRITECOPY 8, EXECUTE_READ 0x20, _READWRITE 0x40, _WRITECOPY 0x80.
    n != 0 && m.State == MEM_COMMIT && m.Protect & PAGE_GUARD == 0 && matches!(m.Protect & 0xff, 2 | 4 | 8 | 0x20 | 0x40 | 0x80)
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

/// The guards set protection `want` (read-only or read-write) on blocks `[from, to)`, serialised
/// with arming and disarming (this file's lock is held across the calls): a block armed for reads
/// keeps no access and gets `want` when it is disarmed; the others get `want` now, run by run.
/// `theirs(old)`: whether the protection found is one the guards may replace; if not, it is put
/// back. True when every block has `want` now or when disarmed (false: a call failed, or a run
/// was not the guards' to change).
///
/// Until xr85 the guards looked at the arming, then set their protection and put back what they
/// found when it was not theirs, outside this lock: an arming in between was found as "no access,
/// not ours" and put back after a reader had disarmed the block, which then stayed without access
/// and without its bit, and the title's next read of it went to the crash reporter.
pub(super) fn set_protection(from: usize, to: usize, want: u32, theirs: impl Fn(u32) -> bool) -> bool {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let mut a = armed();
    let mut all = true;
    let mut b = from;
    while b < to {
        if is_armed(b) {
            if let Some(e) = a.as_mut().and_then(|m| m.get_mut(&b)) {
                e.0 = want;
            }
            b += 1;
            continue;
        }
        let mut e = b + 1;
        while e < to && !is_armed(e) {
            e += 1;
        }
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        let done = unsafe { VirtualProtect((b * BLOCK) as *const _, (e - b) * BLOCK, want, &mut old) } != 0;
        let ok = done && theirs(old);
        if done && !ok {
            // Not the guards' to change (code, or memory the title protects itself): as it was.
            // SAFETY: as above.
            unsafe { VirtualProtect((b * BLOCK) as *const _, (e - b) * BLOCK, old, &mut old) };
        }
        all &= ok;
        b = e;
    }
    drop(a);
    all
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

/// A read of the title's faulted at `at` (the fault handler). Whether it is the read guards' and
/// runs again, decided under this file's lock (every change of an armed block's protection holds
/// it, so the arming and the page's protection are seen together):
/// * armed: the copies over the block's page are written back first (the renderer, `SYNC`
///   "read"), the block gets its protection back, and the read runs again. A newer arming made
///   meanwhile stands (another reader of the block was let in, which released the renderer's
///   arming, and the renderer armed the block again at its next GPU write): the read faults again
///   and is synchronised for that write;
/// * not armed and the page allows the read (another reader disarmed it before this handler
///   looked): it runs again;
/// * otherwise: not the read guards' fault (false).
///
/// Until xr85 the first two cases could answer "not a read guard's" (the arming looked at outside
/// this lock), and the title's read went to the crash reporter (two job threads reading one
/// GPU-written buffer).
pub(super) fn read_fault(at: usize) -> bool {
    let block = at / BLOCK;
    let arming = {
        let a = armed();
        match a.as_ref().and_then(|m| m.get(&block)) {
            Some(e) => e.1,
            None => return readable_now(at),
        }
    };
    prewrite::read(at);
    #[cfg(test)]
    tests::synchronised(block);
    READ_GUARDS[1].fetch_add(1, Ordering::Relaxed);
    // Only this arming is undone: a newer one stands (see above).
    disarm(block, Some(arming));
    umem::pagesync::read_released();
    true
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
        // A guard makes b1 and b2 read-only meanwhile: b1 stays no-access with read-only given
        // back, b2 (not armed) is read-only now.
        assert!(set_protection(b1, b2 + 1, PAGE_READONLY, |o| matches!(o, PAGE_READWRITE | PAGE_READONLY)));
        assert_eq!(protection(p + BLOCK), PAGE_NOACCESS);
        assert_eq!(protection(p + 2 * BLOCK), PAGE_READONLY);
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

    /// The block whose next synchronised read fault the renderer arms again (one shot), and what
    /// that does: another reader of the block let in (disarmed, released), then the renderer's next
    /// GPU write arming it again, both while this read's synchronisation is under way (xr85).
    static REARM_DURING_SYNC: AtomicUsize = AtomicUsize::new(0);
    static REARMED: AtomicU64 = AtomicU64::new(0);
    use std::sync::atomic::AtomicUsize;

    pub(super) fn synchronised(block: usize) {
        if block != 0 && REARM_DURING_SYNC.compare_exchange(block, 0, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            assert!(disarm(block, None));
            umem::pagesync::read_released();
            arm(&[((block * BLOCK) as u64, 1)]);
            assert!(is_armed(block));
            REARMED.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn block_rw(blocks: usize) -> usize {
        // SAFETY: a fresh allocation, freed by the caller.
        let p = unsafe { VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        p
    }

    /// M18 (xr85): every way the title's CPU reads an armed block is synchronised and runs again,
    /// never sent to the crash reporter: a plain read, read-modify-writes (atomic and plain), reads
    /// crossing from one armed block into the next (scalar and vector), a read from another
    /// thread, and readers on several threads at once.
    #[test]
    fn every_kind_of_read_of_an_armed_block_is_synchronised_and_runs_again() {
        let _serial = super::super::live_serial();
        install();
        let p = block_rw(3);
        let (b0, b1) = (p / BLOCK, p / BLOCK + 1);
        // SAFETY (all accesses below): our blocks; a fault is taken by the handler.
        unsafe {
            for i in 0..(3 * BLOCK / 4) {
                std::ptr::write_volatile((p + 4 * i) as *mut u32, i as u32);
            }
        }
        let rearm = |at: usize, n: usize| arm(&[(at as u64, n as u64)]);
        // A plain read.
        rearm(p, BLOCK);
        assert_eq!(unsafe { std::ptr::read_volatile((p + 0x100) as *const u32) }, 0x40);
        assert!(!is_armed(b0));
        assert_eq!(protection(p), PAGE_READWRITE);
        // A read-modify-write, atomic (lock xadd: the fault may be told a read or a write).
        rearm(p, BLOCK);
        let a = unsafe { &*((p + 0x200) as *const std::sync::atomic::AtomicU32) };
        assert_eq!(a.fetch_add(1, Ordering::SeqCst), 0x80);
        assert_eq!(a.load(Ordering::SeqCst), 0x81);
        assert!(!is_armed(b0));
        // A plain read-modify-write (a read, then a store into the block the read opened).
        rearm(p, BLOCK);
        unsafe {
            let q = (p + 0x300) as *mut u32;
            std::ptr::write_volatile(q, std::ptr::read_volatile(q) + 2);
            assert_eq!(std::ptr::read_volatile(q), 0xc0 + 2);
        }
        // Reads crossing from one armed block into the next: a scalar u64 and 32 bytes.
        rearm(p, 2 * BLOCK);
        let at = p + BLOCK - 4;
        let v = unsafe { std::ptr::read_unaligned(at as *const u64) };
        assert_eq!(v, ((BLOCK / 4) as u64) << 32 | (BLOCK / 4 - 1) as u64);
        assert!(!is_armed(b0) && !is_armed(b1));
        rearm(p, 2 * BLOCK);
        let w = unsafe { std::ptr::read_unaligned((p + BLOCK - 16) as *const [u32; 8]) };
        assert_eq!(w[0], (BLOCK / 4 - 4) as u32);
        assert_eq!(w[7], (BLOCK / 4 + 3) as u32);
        assert!(!is_armed(b0) && !is_armed(b1));
        // A read from another thread.
        rearm(p, BLOCK);
        let got = std::thread::spawn(move || unsafe { std::ptr::read_volatile((p + 0x400) as *const u32) }).join().unwrap();
        assert_eq!(got, 0x100);
        // Readers on eight threads at once, each over the two armed blocks.
        rearm(p, 2 * BLOCK);
        let threads: Vec<_> = (0..8)
            .map(|t| {
                std::thread::spawn(move || {
                    let mut sum = 0u64;
                    for i in 0..64 {
                        let off = ((t * 64 + i) * 0x100) % (2 * BLOCK);
                        sum += unsafe { std::ptr::read_volatile((p + off) as *const u32) } as u64;
                    }
                    sum
                })
            })
            .collect();
        for h in threads {
            h.join().unwrap();
        }
        assert!(!is_armed(b0) && !is_armed(b1));
        // SAFETY: allocated above.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// M18, the xr85 crash: while a read of the title's is synchronised, another reader of the block
    /// is let in and the renderer arms the block again (its next GPU write). The first read's
    /// disarm does not undo the newer arming; the read runs again, faults again, is synchronised
    /// for that arming and gets its bytes (it was sent to the crash reporter).
    #[test]
    fn a_read_whose_block_is_armed_again_during_its_synchronisation_runs_again() {
        let _serial = super::super::live_serial();
        install();
        let p = block_rw(1);
        unsafe { std::ptr::write_volatile((p + 0x40) as *mut u32, 0xfeed) };
        let (faults, rearmed) = (READ_GUARDS[1].load(Ordering::Relaxed), REARMED.load(Ordering::Relaxed));
        arm(&[(p as u64, 4)]);
        REARM_DURING_SYNC.store(p / BLOCK, Ordering::Release);
        // SAFETY: our block; faults twice (the second time over the newer arming).
        assert_eq!(unsafe { std::ptr::read_volatile((p + 0x40) as *const u32) }, 0xfeed);
        assert_eq!(REARMED.load(Ordering::Relaxed), rearmed + 1);
        assert_eq!(READ_GUARDS[1].load(Ordering::Relaxed), faults + 2);
        assert!(!is_armed(p / BLOCK));
        assert_eq!(protection(p), PAGE_READWRITE);
        // SAFETY: allocated above.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// M18, the other xr85 path: the guards set read-only and read-write on blocks the renderer arms
    /// and readers disarm at the same time. No block is ever left without access and without its
    /// bit (the guards used to put back a "no access" they found, after a reader had disarmed);
    /// readers on two threads never fault unhandled; at the end the block has the guards' last
    /// protection.
    #[test]
    fn guards_arming_and_readers_at_once_never_leave_a_block_without_access() {
        use std::sync::atomic::AtomicBool;
        let _serial = super::super::live_serial();
        install();
        let p = block_rw(1);
        let b = p / BLOCK;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let spawn = |f: Box<dyn Fn(usize) + Send>| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut i = 0;
                while !stop.load(Ordering::Relaxed) {
                    f(i);
                    i += 1;
                }
            })
        };
        let threads = vec![
            // The renderer: arms at each GPU write.
            spawn(Box::new(move |_| arm(&[(p as u64, 1)]))),
            // The guards: read-only, then read-write (a store let in), as `protect` and `open` do.
            spawn(Box::new(move |i| {
                let want = if i % 2 == 0 { PAGE_READONLY } else { PAGE_READWRITE };
                assert!(set_protection(b, b + 1, want, |o| matches!(o, PAGE_READWRITE | PAGE_READONLY)));
            })),
            // Two readers of the title's.
            spawn(Box::new(move |_| {
                // SAFETY: our block; a fault is taken by the handler.
                unsafe { std::ptr::read_volatile((p + 8) as *const u32) };
            })),
            spawn(Box::new(move |_| {
                // SAFETY: as above.
                unsafe { std::ptr::read_volatile((p + 0x8000) as *const u32) };
            })),
        ];
        std::thread::sleep(std::time::Duration::from_millis(1500));
        stop.store(true, Ordering::Relaxed);
        for t in threads {
            t.join().unwrap();
        }
        // Whatever the last arming: disarmed, the block has a protection of the guards'.
        opening(b, b + 1);
        assert!(!is_armed(b));
        assert!(matches!(protection(p), PAGE_READONLY | PAGE_READWRITE));
        assert!(set_protection(b, b + 1, PAGE_READWRITE, |_| true));
        // SAFETY: allocated above.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }
}
