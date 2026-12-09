//! Pass A v2 step 1 (docs/xuma/pass-a.md "v2"): which title pages the GPU reads by address, frame
//! by frame (`VKB_USAGE=1`, measurement for now; the placement feed later).
//!
//! Every setup of a GPU access to title memory for recorded work goes through `TitleMemory::locate_span`
//! or `device_address` (buffer views, root views, descriptors, copies, labels): each records its 64 KiB
//! pages here. Not seen: addresses a shader computes from data (by-address reads off the memory base),
//! counted apart by the draws/dispatches that get the memory base (`mem_base_users`).
//! At each present the frame's set is folded into an 8-frame history; every 60 presents a line:
//! pages used this frame, pages used in at least 6 of the last 8 frames (the steady set a VRAM home
//! would serve), and the memory-base users.
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex};

pub(crate) const PAGE: u64 = 64 << 10;

pub(crate) static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("VKB_USAGE").is_ok_and(|v| v != "0"));

/// Whether the pages are tracked: for the measurement (`VKB_USAGE`), or for card-side copies
/// (`UMEM_CARD_COPY_MB`: their selection reads the history, derived/card.rs).
#[inline]
pub(crate) fn tracking() -> bool {
    *ON || umem::cardcopy::LIMIT_MB.get() != 0
}

static FRAME: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(Default::default);
static HISTORY: LazyLock<Mutex<HashMap<u64, u8>>> = LazyLock::new(Default::default);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static MEM_BASE_USERS: AtomicU64 = AtomicU64::new(0);
/// Buffer resources by address: (end, resource flags) (D3D12_RESOURCE_FLAGS: 4 unordered access).
static BUFFERS: LazyLock<Mutex<std::collections::BTreeMap<u64, (u64, u32)>>> = LazyLock::new(Default::default);

/// A buffer resource made at `addr` (`len` bytes, resource flags).
pub(crate) fn buffer(addr: u64, len: u64, flags: u32) {
    if tracking() {
        BUFFERS.lock().unwrap_or_else(|p| p.into_inner()).insert(addr, (addr + len, flags));
    }
}

#[inline]
pub(crate) fn note(addr: u64, len: u64) {
    if len == 0 || !tracking() {
        return;
    }
    let mut f = FRAME.lock().unwrap_or_else(|p| p.into_inner());
    let mut p = addr / PAGE;
    let end = (addr + len).div_ceil(PAGE);
    while p < end {
        f.insert(p);
        p += 1;
    }
}

/// G investigation (`VKB_USAGE=1` + `BOXON_PAGE_USAGE=1`): pages the shaders read by address while
/// not mapped in the title window at the present (they read zeros on the GPU). Every new page is
/// logged with the present it was first seen at (first 32 per run in full, then counts), so a broken
/// run and a clean one compare by address and time.
pub(crate) fn unbound_reads(present: u64, pages: &[u64]) -> Option<String> {
    static SEEN: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(Default::default);
    static TOTAL: AtomicU64 = AtomicU64::new(0);
    if pages.is_empty() {
        return None;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
    let new: Vec<u64> = pages.iter().copied().filter(|p| seen.insert(*p)).collect();
    TOTAL.fetch_add(pages.len() as u64, Relaxed);
    if new.is_empty() {
        return None;
    }
    // With UMEM_TIMELINE=1, each new page's kind of hole (never mapped / mapped later / after an
    // unmap and how long ago: umem timeline.rs); otherwise the address alone.
    let shown: Vec<String> = new
        .iter()
        .take(16)
        .map(|p| {
            let kind = umem::timeline::hole("shader read by address (page mark)", p * PAGE);
            if kind.is_empty() { format!("{:#x}", p * PAGE) } else { format!("{:#x} [{kind}]", p * PAGE) }
        })
        .collect();
    Some(format!(
        "  GPU read of unmapped title pages (G): present {present}: {} pages this frame, {} new (distinct so far {}, reads so far {}): {}",
        pages.len(), new.len(), seen.len(), TOTAL.load(Relaxed), shown.join(" ")
    ))
}

/// G investigation: pages the shaders wrote by address this frame. Classes: the console's cached
/// CPU space (`0x1_0000_0000..0x7_0000_0000`, where the title's CPU heap lives), unmapped pages (with
/// umem's timeline kind under UMEM_TIMELINE=1), others. Every new page of the first two classes is
/// logged with its present; others are counted.
pub(crate) fn gpu_stores(present: u64, pages: &[u64], mapped: impl Fn(u64) -> bool, writer: impl Fn(u64) -> Option<String>) -> Option<String> {
    static SEEN: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(Default::default);
    static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static LAST: AtomicU64 = AtomicU64::new(0);
    if pages.is_empty() {
        return None;
    }
    // Every 300 presents a line with the totals, so an empty class is a measured zero.
    let periodic = present / 300 != LAST.swap(present / 300, Relaxed);
    let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
    let mut shown = Vec::new();
    for &p in pages {
        let a = p * PAGE;
        let cpu_space = (0x1_0000_0000..0x7_0000_0000).contains(&a);
        let unmapped = !mapped(p);
        let class = if unmapped { 0 } else if cpu_space { 1 } else { 2 };
        COUNTS[class].fetch_add(1, Relaxed);
        if class < 2 && seen.insert(p) && shown.len() < 16 {
            let kind = if unmapped { umem::timeline::hole("shader write by address (page mark)", a) } else { String::new() };
            let by = writer(p).map_or(String::new(), |w| format!(" by shader {w}"));
            shown.push(format!("{a:#x}{}{}{by}", if cpu_space { " cpu-space" } else { "" }, if unmapped { format!(" UNMAPPED [{kind}]") } else { String::new() }));
        }
    }
    if shown.is_empty() && !periodic {
        return None;
    }
    Some(format!(
        "  GPU writes by address (G): present {present}: {} pages this frame; so far unmapped {} cpu-space {} other {}; new: {}",
        pages.len(), COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed), COUNTS[2].load(Relaxed), shown.join(" ")
    ))
}

/// Pages the shaders marked by address this frame (`BOXON_PAGE_USAGE`), merged into the frame's set.
pub(crate) fn shader_pages(pages: &[u64]) {
    if pages.is_empty() || !tracking() {
        return;
    }
    let mut f = FRAME.lock().unwrap_or_else(|p| p.into_inner());
    f.extend(pages.iter().copied());
    SHADER_PAGES.fetch_add(pages.len() as u64, Relaxed);
}
pub(crate) static SHADER_PAGES: AtomicU64 = AtomicU64::new(0);

/// At a present: the frame's pages into the history; a summary line now and then.
pub(crate) fn present() -> Option<String> {
    if !tracking() {
        return None;
    }
    let frame: HashSet<u64> = std::mem::take(&mut *FRAME.lock().unwrap_or_else(|p| p.into_inner()));
    let mut h = HISTORY.lock().unwrap_or_else(|p| p.into_inner());
    for v in h.values_mut() {
        *v <<= 1;
    }
    for p in &frame {
        *h.entry(*p).or_insert(0) |= 1;
    }
    h.retain(|_, v| *v != 0);
    let n = PRESENTS.fetch_add(1, Relaxed) + 1;
    (*ON && n % 60 == 0).then(|| {
        let steady_pages: Vec<u64> = h.iter().filter(|(_, v)| v.count_ones() >= 6).map(|(p, _)| *p).collect();
        let steady = steady_pages.len() as u64;
        let mb = |pages: u64| pages * PAGE >> 20;
        // The steady pages by the resource they lie in (generic, by API declaration): a buffer the GPU
        // may write (unordered access), a buffer it only reads, or no buffer resource (raw memory the
        // title hands the GPU by address: descriptors, root views over its own allocations).
        let (mut uav, mut ro, mut none) = (0u64, 0u64, 0u64);
        {
            let b = BUFFERS.lock().unwrap_or_else(|p| p.into_inner());
            for p in &steady_pages {
                let at = p * PAGE;
                match b.range(..at + PAGE).next_back().filter(|(_, (end, _))| *end > at) {
                    Some((_, (_, f))) if f & 4 != 0 => uav += 1,
                    Some(_) => ro += 1,
                    None => none += 1,
                }
            }
        }
        format!(
            "  GPU use of title memory by address (VKB_USAGE): this frame {} MiB, steady (6 of 8 frames) {} MiB [in UAV buffers {} MiB, read-only buffers {} MiB, no buffer resource {} MiB], seen in 8 frames {} MiB; draws/dispatches given the memory base {} and page marks from shaders (BOXON_PAGE_USAGE) {} since the last line",
            mb(frame.len() as u64), mb(steady), mb(uav), mb(ro), mb(none), mb(h.len() as u64), MEM_BASE_USERS.swap(0, Relaxed), SHADER_PAGES.swap(0, Relaxed)
        )
    })
}

/// The history now: each page (title address / 64 KiB) read in the last 8 frames, with the frames
/// it was read in (bit 0: the last one).
pub(crate) fn history() -> Vec<(u64, u8)> {
    HISTORY.lock().unwrap_or_else(|p| p.into_inner()).iter().map(|(&p, &v)| (p, v)).collect()
}

/// `VKB_WATCH_WRITER=<writer id, 8 hex digits>` (with `VKB_USAGE=1` and a translation with
/// `BOXON_PAGE_USAGE=1`): every 30 presents, for up to 4 pages that shader stored into by address
/// this present, 32 bytes at the page's start as the title's CPU sees them (its own address) and as
/// umem's backing holds them (what the GPU wrote): equal and zero = nothing written upstream, equal
/// and non-zero = the CPU sees the GPU's result, different = a coherence violation (CONTRACTS.md
/// C1/C3). Measures the water read-back chain (`CS_BatchReadback`, runs/2026-12-05-night.md).
pub(crate) fn watch_writer() -> Option<u32> {
    static W: LazyLock<Option<u32>> = LazyLock::new(|| std::env::var("VKB_WATCH_WRITER").ok().and_then(|v| u32::from_str_radix(v.trim(), 16).ok()));
    *W
}

/// See [`watch_writer`]: the lines for this present (`writer(page)` the page's last writer id,
/// `backing(addr, out)` umem's read).
pub(crate) fn writer_pages(present: u64, pages: &[u64], writer: impl Fn(u64) -> Option<u32>, backing: impl Fn(u64, &mut [u8]) -> bool) -> Vec<String> {
    let Some(id) = watch_writer() else { return vec![] };
    if present % 30 != 0 {
        return vec![];
    }
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let mut out = vec![];
    for &p in pages.iter().filter(|&&p| writer(p) == Some(id)).take(4) {
        let at = p * PAGE;
        let mut back = [0u8; 32];
        let b = if backing(at, &mut back) { hex(&back) } else { "n/a".into() };
        let cpu = if cpu_readable(at as usize, 32) {
            // SAFETY: readable just now (VirtualQuery); the title's own address in this process.
            hex(unsafe { std::slice::from_raw_parts(at as *const u8, 32) })
        } else {
            "not mapped for the CPU".into()
        };
        let verdict = if cpu == b { if back.iter().all(|&x| x == 0) { "EQUAL, ZERO" } else { "EQUAL" } } else { "DIFFERENT" };
        out.push(format!("  writer {id:08x} page {at:#x} at present {present}: CPU {cpu} | backing {b} ({verdict})"));
    }
    out
}

/// Whether `[at, at + len)` is committed and readable in this process (Windows; elsewhere: no).
fn cpu_readable(at: usize, len: usize) -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery};
        let mut a = at;
        while a < at + len {
            // SAFETY: plain query of our own address space.
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let n = unsafe { VirtualQuery(a as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
            if n == 0 || mbi.State != MEM_COMMIT || mbi.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY) == 0 {
                return false;
            }
            a = mbi.BaseAddress as usize + mbi.RegionSize;
        }
        true
    }
    #[cfg(not(windows))]
    {
        let _ = (at, len);
        false
    }
}
