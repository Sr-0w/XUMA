//! The harness of the memory entry-point tests (docs/xuma/step5-tests.md): the title's memory calls
//! through boxon-hle's own entry points (`XMemAllocatePhysicalPages`, `XMemMapPhysicalPages`,
//! `XMemMapPhysicalPagesScatter`, `XMemFreePhysicalPages`, the page-mapping copies `map_alias` /
//! `map_aliases`) on the path the game takes: umem up on a real device through the in-process bridge
//! (`boxon_gpu_vk::unixgate`, the transport the game uses on Windows), every physical allocation in
//! umem's page pool. Nothing here makes a mapping: the harness only reads the four views of the state
//! and compares them.
//!
//! The four views of one title address (audit P0-1):
//! 1. the page ledger (`umem::ledger`): its per-page index (`shown_at`) and its extents (`extent_at`),
//!    with `Ledger::check`;
//! 2. Windows: `VirtualQuery` of the address (a CPU view is committed mapped memory; a GPU-only
//!    space keeps its placeholder);
//! 3. umem's lookup (`Memory::backing_of`, the lock-free table every GPU address resolution uses);
//! 4. the GPU: the page read back through the title window (`OP_GPU_COPY`, a GPU copy from the
//!    title window's address of the page into a readback buffer of committed GPU memory).
//! Contents: every physical page carries a stamp naming its number (first and last 8 bytes), so a
//! view that shows *a* page but not *the* page the ledger names is caught.
#![allow(dead_code)]

use boxon_hle::modules::vk_hle::xmem::{
    XMemAllocatePhysicalPages, XMemFreePhysicalPages, XMemMapPhysicalPages, XMemVirtualAlloc,
};
use std::ffi::c_void;
use windows_sys::Win32::System::Memory::{
    MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualQuery,
};

#[allow(dead_code, clippy::all)]
mod codes {
    include!("../../../../greenfield/wine/codes.rs");
}

pub const PAGE: usize = 64 << 10;
/// XMem's 64 KiB page reservation (`PAGES_2M | PAGES_64K_BIT`, xmem.rs).
pub const PAGES_64K: u32 = 0x2000_0000 | 0x40_0000;
/// Console protections of the title's view spaces (viewspace.rs): cached CPU, GPU without CPU,
/// write-combined.
pub const SPACE_CPU: u32 = PAGE_READWRITE;
pub const SPACE_GPU_ONLY: u32 = 0x800 | PAGE_READWRITE;
pub const SPACE_WRITE_COMBINED: u32 = 0x400 | PAGE_READWRITE;

/// One test at a time per process: the fault injection (`umem::osfault`) and the in-flight tracking
/// (`umem::inflight`) are process-wide, and the rule-32 counts a test reads must be its own.
pub fn serial() -> std::sync::MutexGuard<'static, ()> {
    static M: std::sync::Mutex<()> = std::sync::Mutex::new(());
    M.lock().unwrap_or_else(|e| e.into_inner())
}

/// The stamp of page `number` (its first and last 8 bytes).
pub fn stamp(number: u64) -> u64 {
    0x5a5a_0000_0000_0000 | number
}

/// A reservation of `pages` 64 KiB pages for physical-page views, with console protection `space`.
pub fn reserve(pages: usize, space: u32) -> usize {
    let at = XMemVirtualAlloc(std::ptr::null_mut(), pages * PAGE, MEM_RESERVE | PAGES_64K, 0, space) as usize;
    assert_ne!(at, 0, "XMemVirtualAlloc of {pages} pages");
    at
}

/// Rule-32 errors raised so far, umem's and the HLE's (a raise is what aborts a STRICT run).
pub fn loud_total() -> u64 {
    umem::loud::total() + boxon_hle::loud::total()
}

/// umem, as the game's calls reach it (the in-process bridge's instance). Panics if it is not up:
/// a test that would run without it does not test the game's path.
pub fn memory() -> &'static umem::Memory {
    vkback_bridge::memory().expect("umem is not up: these tests need the GPU (the game's path)")
}

pub struct Harness {
    /// A scratch CPU page where new pages are stamped.
    scratch: usize,
    /// Readback buffers of committed GPU memory (one page each), one per reader.
    readback: Vec<usize>,
}

impl Harness {
    /// Brings umem up the way the game does (its first physical allocation), checks that the pool
    /// backs physical pages, and makes the scratch page and `readers` readback pages.
    pub fn new(readers: usize) -> Harness {
        let probe = allocate(1);
        let backing = umem::ledger::lock().page(probe[0]).map(|p| p.backing);
        assert!(
            matches!(backing, Some(umem::ledger::Backing::Pool(_))),
            "physical pages are not in umem's pool ({backing:?}): not the game's path"
        );
        free(&probe);
        let _ = memory();
        let scratch = reserve(1, SPACE_CPU);
        // Committed GPU memory of a cached GPU space (0x2004): umem commits it (`commit_range`).
        let rb = XMemVirtualAlloc(std::ptr::null_mut(), readers.max(1) * PAGE, MEM_RESERVE, 3, 0x2004) as usize;
        assert_ne!(rb, 0, "readback allocation");
        assert!(memory().locate(rb).is_some(), "the readback buffer is not umem's memory");
        Harness { scratch, readback: (0..readers.max(1)).map(|i| rb + i * PAGE).collect() }
    }

    /// `n` new pages through `XMemAllocatePhysicalPages`, each stamped through a CPU view of its own
    /// (the title's way of writing a page).
    pub fn new_pages(&self, n: usize) -> Vec<u64> {
        let pages = allocate(n);
        for &p in &pages {
            assert_eq!(XMemMapPhysicalPages(self.scratch as *mut c_void, 1, [p as usize].as_ptr()) as usize, self.scratch);
            // SAFETY: the page is mapped read-write at `scratch`.
            unsafe {
                std::ptr::write_volatile(self.scratch as *mut u64, stamp(p));
                std::ptr::write_volatile((self.scratch + PAGE - 8) as *mut u64, stamp(p));
            }
            assert_eq!(XMemMapPhysicalPages(self.scratch as *mut c_void, 1, std::ptr::null()) as usize, self.scratch);
        }
        pages
    }

    /// One new page of an allocation of its own, first shown at `at` (a CPU-visible slot, whose space
    /// decides where umem places its chunk), stamped there and left mapped.
    pub fn new_pages_in(&self, at: usize) -> u64 {
        let p = allocate(1)[0];
        assert_eq!(XMemMapPhysicalPages(at as *mut c_void, 1, [p as usize].as_ptr()) as usize, at);
        // SAFETY: mapped read-write at `at`.
        unsafe {
            std::ptr::write_volatile(at as *mut u64, stamp(p));
            std::ptr::write_volatile((at + PAGE - 8) as *mut u64, stamp(p));
        }
        p
    }

    /// The first and last 8 bytes of the page the GPU reads at title address `at`, through the title
    /// window, into readback page `reader`. None: the GPU copy was refused (umem knows no mapping there).
    pub fn gpu_read(&self, reader: usize, at: usize) -> Option<(u64, u64)> {
        let rb = self.readback[reader];
        // SAFETY: committed read-write memory of ours.
        unsafe {
            std::ptr::write_volatile(rb as *mut u64, 0xdead_dead_dead_dead);
            std::ptr::write_volatile((rb + PAGE - 8) as *mut u64, 0xdead_dead_dead_dead);
        }
        if gpu_call(codes::OP_GPU_COPY, &[at as u64, rb as u64, PAGE as u64]) != 0 {
            return None;
        }
        // SAFETY: as above; the copy completed (the bridge waits for its fence).
        Some(unsafe { (std::ptr::read_volatile(rb as *const u64), std::ptr::read_volatile((rb + PAGE - 8) as *const u64)) })
    }
}

/// A call through the transport the game uses (`unixgate`, in-process bridge on Windows).
pub fn gpu_call(op: u32, a: &[u64]) -> i64 {
    let (f, funcs) = boxon_gpu_vk::unixgate::open_vkback().expect("the vkback transport");
    let mut call = codes::Call::default();
    call.a[..a.len()].copy_from_slice(a);
    // SAFETY: the dispatcher and the call block the transport expects.
    let st = unsafe { boxon_gpu_vk::unixgate::dispatch(f, funcs, op, (&raw mut call).cast()) };
    if st != 0 { -1 } else { call.ret }
}

pub fn allocate(n: usize) -> Vec<u64> {
    let mut pages = vec![0usize; n];
    let mut count = n;
    assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1, "XMemAllocatePhysicalPages({n})");
    assert_eq!(count, n);
    pages.into_iter().map(|p| p as u64).collect()
}

pub fn free(pages: &[u64]) {
    let v: Vec<usize> = pages.iter().map(|&p| p as usize).collect();
    assert_eq!(XMemFreePhysicalPages(v.len(), v.as_ptr()), 1, "XMemFreePhysicalPages");
}

/// `VirtualQuery` of `at`: (committed, mapped view).
pub fn os_state(at: usize) -> (bool, bool) {
    // SAFETY: plain data; a query of our own address space.
    unsafe {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(at as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()), 0);
        (mbi.State == MEM_COMMIT, mbi.Type == windows_sys::Win32::System::Memory::MEM_MAPPED)
    }
}

/// A title view space under test: `pages` slots from `base`, CPU-visible or GPU-only.
#[derive(Clone, Copy, Debug)]
pub struct Space {
    pub base: usize,
    pub pages: usize,
    pub gpu_only: bool,
}

impl Space {
    pub fn new(pages: usize, gpu_only: bool) -> Space {
        Space { base: reserve(pages, if gpu_only { SPACE_GPU_ONLY } else { SPACE_CPU }), pages, gpu_only }
    }
    pub fn slot(&self, i: usize) -> usize {
        self.base + i * PAGE
    }
}

/// What one address shows in each view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Seen {
    pub at: usize,
    /// The ledger's page number there, and the extent holding it.
    pub ledger: Option<u64>,
    pub extent: Option<(u64, u64)>,
    /// Windows: committed, mapped view.
    pub os: (bool, bool),
    /// umem's lookup: the physical backing.
    pub umem: Option<u64>,
    /// The CPU's read in place (when the OS shows a CPU view).
    pub cpu: Option<(u64, u64)>,
    /// The GPU's read through the title window (when umem knows a mapping).
    pub gpu: Option<(u64, u64)>,
}

/// Reads the four views of every slot of `spaces`; returns them and every disagreement found.
/// `expected`: the page number each address should show (None: no model, agreement only).
pub fn four_views(h: &Harness, spaces: &[Space], expected: Option<&dyn Fn(usize) -> Option<u64>>) -> (Vec<Seen>, Vec<String>) {
    let mut bad = Vec::new();
    let addresses: Vec<(usize, bool)> = spaces.iter().flat_map(|s| (0..s.pages).map(move |i| (s.slot(i), s.gpu_only))).collect();
    // The ledger first, under its lock once (a consistent snapshot), then the others without it.
    let snapshot: Vec<(Option<u64>, Option<(u64, u64)>)> = {
        let l = umem::ledger::lock();
        if let Err(e) = l.check() {
            bad.push(format!("Ledger::check: {e}"));
        }
        addresses.iter().map(|&(at, _)| (l.shown_at(at as u64).map(|(n, _)| n), l.extent_at(at as u64))).collect()
    };
    let m = memory();
    let mut seen = Vec::with_capacity(addresses.len());
    for (&(at, gpu_only), (ledger, extent)) in addresses.iter().zip(snapshot) {
        let os = os_state(at);
        let umem = m.backing_of(at).map(|b| b.0);
        let cpu = (os.0 && !gpu_only).then(|| {
            // SAFETY: the OS shows committed memory there.
            unsafe { (std::ptr::read_volatile(at as *const u64), std::ptr::read_volatile((at + PAGE - 8) as *const u64)) }
        });
        let gpu = umem.and_then(|_| h.gpu_read(0, at));
        let s = Seen { at, ledger, extent, os, umem, cpu, gpu };
        let shown = ledger.is_some();
        if shown != extent.is_some() {
            bad.push(format!("{at:#x}: ledger per-page index {ledger:?} but extent {extent:?}"));
        }
        if gpu_only {
            if os.0 {
                bad.push(format!("{at:#x}: GPU-only space, but Windows shows committed memory ({os:?})"));
            }
        } else if os != (shown, shown) {
            bad.push(format!("{at:#x}: ledger {ledger:?}, Windows (committed, mapped) {os:?}"));
        }
        if umem.is_some() != shown {
            bad.push(format!("{at:#x}: ledger {ledger:?}, umem lookup {umem:?}"));
        }
        if let Some(n) = ledger {
            let want = (stamp(n), stamp(n));
            if let Some(c) = cpu
                && c != want
            {
                bad.push(format!("{at:#x}: ledger page {n:#x}, the CPU reads {:#x}/{:#x}", c.0, c.1));
            }
            match gpu {
                Some(g) if g != want => bad.push(format!("{at:#x}: ledger page {n:#x}, the GPU reads {:#x}/{:#x} through the title window", g.0, g.1)),
                None if umem.is_some() => bad.push(format!("{at:#x}: ledger page {n:#x}, the GPU copy through the title window was refused")),
                _ => {}
            }
        }
        if let Some(e) = expected {
            let want = e(at);
            if want != ledger {
                bad.push(format!("{at:#x}: expected page {want:?}, the ledger shows {ledger:?}"));
            }
        }
        seen.push(s);
    }
    // Identity: two addresses show the same physical page in umem exactly when the ledger says so.
    for (i, a) in seen.iter().enumerate() {
        for b in &seen[i + 1..] {
            if let (Some(la), Some(lb), Some(ua), Some(ub)) = (a.ledger, b.ledger, a.umem, b.umem)
                && (la == lb) != (ua == ub)
            {
                bad.push(format!(
                    "{:#x} and {:#x}: ledger pages {la:#x}/{lb:#x}, umem backings {ua:#x}/{ub:#x} (identity differs)",
                    a.at, b.at
                ));
            }
        }
    }
    (seen, bad)
}
