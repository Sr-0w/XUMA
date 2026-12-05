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

static FRAME: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(Default::default);
static HISTORY: LazyLock<Mutex<HashMap<u64, u8>>> = LazyLock::new(Default::default);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static MEM_BASE_USERS: AtomicU64 = AtomicU64::new(0);
/// Buffer resources by address: (end, resource flags) (D3D12_RESOURCE_FLAGS: 4 unordered access).
static BUFFERS: LazyLock<Mutex<std::collections::BTreeMap<u64, (u64, u32)>>> = LazyLock::new(Default::default);

/// A buffer resource made at `addr` (`len` bytes, resource flags).
pub(crate) fn buffer(addr: u64, len: u64, flags: u32) {
    if *ON {
        BUFFERS.lock().unwrap_or_else(|p| p.into_inner()).insert(addr, (addr + len, flags));
    }
}

#[inline]
pub(crate) fn note(addr: u64, len: u64) {
    if !*ON || len == 0 {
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
    if !*ON || pages.is_empty() {
        return;
    }
    let mut f = FRAME.lock().unwrap_or_else(|p| p.into_inner());
    f.extend(pages.iter().copied());
    SHADER_PAGES.fetch_add(pages.len() as u64, Relaxed);
}
pub(crate) static SHADER_PAGES: AtomicU64 = AtomicU64::new(0);

/// At a present: the frame's pages into the history; a summary line now and then.
pub(crate) fn present() -> Option<String> {
    if !*ON {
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
    (n % 60 == 0).then(|| {
        let steady_pages: Vec<u64> = h.iter().filter(|(_, v)| v.count_ones() >= 6).map(|(p, _)| *p).collect();
        let steady = steady_pages.len() as u64;
        // Pass A v2 PoC: the steady set to umem (moves it under `UMEM_HOMES_POC=hot`).
        umem::set_hot_pages(&steady_pages.iter().map(|p| p * PAGE).collect::<Vec<_>>());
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
