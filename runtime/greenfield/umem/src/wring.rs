//! The ring of what our side does to memory the title reads (`XUMA_WRING=<file>`; off without).
//!
//! The title faulting on wrong bytes in its own memory (the crashes of vk310-vk342) says where
//! the bytes were read, not who wrote them. This keeps, for a dump at the crash:
//! * **every command recorded on the device with a destination in a title window** (buffer
//!   copies, fills, updates, image-to-buffer copies, query results) and **every sparse bind of
//!   a window** (which memory a title address shows on the card). They are taken where the
//!   device's functions are called, not at the call sites: the device's function table is
//!   wrapped once ([`hook`]), so a new call site cannot be forgotten;
//! * **the views a program can store through** (unordered buffer views, by title address and
//!   length), **rows' state changes and slot updates** (vkback), in a second ring, which their
//!   number would otherwise empty the first with.
//!
//! Per 64 KiB page of title memory the last record of the first kind is kept as well (a table
//! by page, lossy only where two pages share a place), so the crash note of an address says
//! what last wrote its page even when the ring has turned ([`crash_note`]).
//!
//! Not seen here: what a shader stores through a view or a render target (only that the view
//! was written into a slot), CPU writes made outside the device (the PE side's DirectStorage
//! and page mappings have their own records), and a device object loaded elsewhere from the
//! same handle.

use ash::vk::{self, Handle};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{OnceLock, RwLock};

/// What a record says (`Rec::kind`). Below 32: a write of title memory through the device, or
/// a bind; from 32: the second ring.
pub const COPY: u8 = 1;
pub const FILL: u8 = 2;
pub const UPDATE: u8 = 3;
pub const IMAGE: u8 = 4;
pub const QUERY: u8 = 5;
pub const BIND: u8 = 6;
pub const UNBIND: u8 = 7;
/// A CPU write of title memory by our side (for callers outside the device).
pub const CPU: u8 = 8;
pub const STORE_VIEW: u8 = 32;
pub const ROW: u8 = 33;
pub const SLOT_UPDATE: u8 = 34;

fn label(kind: u8) -> &'static str {
    match kind {
        COPY => "copy (a: source buffer, b: its offset)",
        FILL => "fill (a: the word)",
        UPDATE => "update from host bytes",
        IMAGE => "image copied to buffer (a: image; len unknown)",
        QUERY => "query results (a: pool, b: first << 32 | count)",
        BIND => "sparse bind (a: memory, b: its offset)",
        UNBIND => "sparse unbind",
        CPU => "host write (a, b: the caller's)",
        STORE_VIEW => "view a program can store through (a: slot)",
        ROW => "row state (addr: entry, a: generation, b: 0 reset, 1 ready, 2 generation)",
        SLOT_UPDATE => "slot update recorded (addr: serial, len: pieces, a: records, b: copy faults)",
        _ => "?",
    }
}

#[derive(Clone, Copy, Default)]
struct Rec {
    seq: u64,
    ns: u64,
    addr: u64,
    len: u64,
    a: u64,
    b: u64,
    kind: u8,
}

const RING: usize = 1 << 20;
const PAGES: usize = 1 << 20;
const PAGE_SHIFT: u32 = 16;

struct State {
    path: String,
    start: std::time::Instant,
    rings: [Box<[UnsafeCell<Rec>]>; 2],
    heads: [AtomicU64; 2],
    /// Per page (by its number's low bits): the page and its last record of the first ring.
    last: Box<[UnsafeCell<(u64, Rec)>]>,
    /// The title windows' buffers and the title address of their first byte.
    windows: RwLock<Vec<(u64, u64)>>,
    dumped: AtomicBool,
    orig: OnceLock<(ash::DeviceFnV1_0, ash::DeviceFnV1_3)>,
}

// SAFETY: the cells are written by any thread without a lock: a record is diagnostic data, a
// torn one shows as a record whose `seq` is out of order and is said so at the dump.
unsafe impl Sync for State {}
unsafe impl Send for State {}

static STATE: OnceLock<Option<State>> = OnceLock::new();

fn state() -> Option<&'static State> {
    STATE
        .get_or_init(|| {
            let path = std::env::var("XUMA_WRING").ok().filter(|p| !p.is_empty() && p != "0")?;
            eprintln!("umem: write ring on (XUMA_WRING): dumped to {path} at a crash");
            Some(State::new(path))
        })
        .as_ref()
}

impl State {
    fn new(path: String) -> State {
        let ring = || (0..RING).map(|_| UnsafeCell::new(Rec::default())).collect::<Box<[_]>>();
        State {
            path,
            start: std::time::Instant::now(),
            rings: [ring(), ring()],
            heads: Default::default(),
            last: (0..PAGES).map(|_| UnsafeCell::new((u64::MAX, Rec::default()))).collect(),
            windows: RwLock::new(vec![]),
            dumped: AtomicBool::new(false),
            orig: OnceLock::new(),
        }
    }

    fn note(&self, kind: u8, addr: u64, len: u64, a: u64, b: u64) {
        let s = self;
        let which = usize::from(kind >= 32);
        let seq = s.heads[which].fetch_add(1, Relaxed);
        let rec = Rec { seq, ns: s.start.elapsed().as_nanos() as u64, addr, len, a, b, kind };
        // SAFETY: see `State`'s `Sync`.
        unsafe { *s.rings[which][seq as usize % RING].get() = rec };
        if which == 0 {
            // (At most 64 pages of a long write: the ring has its length.)
            let first = addr >> PAGE_SHIFT;
            let pages = ((addr + len.max(1) - 1) >> PAGE_SHIFT) - first + 1;
            for p in first..first + pages.min(64) {
                // SAFETY: as above.
                unsafe { *s.last[p as usize % PAGES].get() = (p, rec) };
            }
        }
    }

    /// The latest records of ring `which` over `at`, at most `most`.
    fn over(&self, which: usize, at: u64, most: usize, keep: impl Fn(&Rec) -> bool) -> Vec<Rec> {
        let head = self.heads[which].load(Relaxed);
        let mut out = vec![];
        for k in 0..head.min(RING as u64) {
            // SAFETY: see `State`'s `Sync`.
            let r = unsafe { *self.rings[which][((head - 1 - k) as usize) % RING].get() };
            if r.addr <= at && at < r.addr + r.len.max(1) && keep(&r) {
                out.push(r);
                if out.len() == most {
                    break;
                }
            }
        }
        out
    }

    /// What our side last did at title address `at` and at the other addresses that show the
    /// same bytes: `views` (the ledger's, the page's other addresses) and those the ring's
    /// binds give (the same memory bound elsewhere).
    fn crash_note(&self, at: u64, views: &[u64]) -> String {
        let s = self;
        if !s.dumped.swap(true, Relaxed) {
            dump(s);
        }
        let within = at & ((1 << PAGE_SHIFT) - 1);
        let mut same: Vec<u64> = vec![at];
        same.extend(views.iter().map(|v| (v & !((1 << PAGE_SHIFT) - 1)) + within));
        // The memory bound at any of them, and where else the ring saw it bound.
        let bound: Vec<(u64, u64)> = same.iter().filter_map(|&a| s.over(0, a, 1, |r| r.kind == BIND).first().map(|r| (r.a, r.b + (a - r.addr)))).collect();
        let head = s.heads[0].load(Relaxed);
        for k in head.saturating_sub(RING as u64)..head {
            // SAFETY: see `State`'s `Sync`.
            let r = unsafe { *s.rings[0][k as usize % RING].get() };
            if r.kind != BIND {
                continue;
            }
            if let Some(&(_, off)) = bound.iter().find(|m| m.0 == r.a && r.b <= m.1 && m.1 < r.b + r.len) {
                same.push(r.addr + (off - r.b));
            }
        }
        same.sort_unstable();
        same.dedup();
        let mut out = format!(" | write ring: the bytes show at {}", same.iter().map(|a| format!("{a:#x}")).collect::<Vec<_>>().join(" "));
        for &a in &same {
            let page = a >> PAGE_SHIFT;
            // SAFETY: see `State`'s `Sync`.
            let (p, last) = unsafe { *s.last[page as usize % PAGES].get() };
            if p == page {
                out += &format!("; last on the page of {a:#x} [{}]", line(&last));
            }
            for r in s.over(0, a, 4, |_| true) {
                out += &format!("; over {a:#x} [{}]", line(&r));
            }
            for r in s.over(1, a, 2, |r| r.kind == STORE_VIEW) {
                out += &format!("; a program could store at {a:#x} through [{}]", line(&r));
            }
        }
        if !out.contains("; ") {
            out += "; no write of ours on these pages, no view to store through over them";
        }
        out
    }
}

/// Whether the ring is kept.
#[inline]
pub fn on() -> bool {
    state().is_some()
}

/// One record: `kind` at title address `addr` for `len` bytes (the meaning of `a` and `b` is
/// the kind's, `label`).
pub fn note(kind: u8, addr: u64, len: u64, a: u64, b: u64) {
    if let Some(s) = state() {
        s.note(kind, addr, len, a, b);
    }
}

/// A title window's buffer: commands with it as their destination are title memory at `base`.
pub fn window(buffer: vk::Buffer, base: u64) {
    if let Some(s) = state() {
        s.windows.write().unwrap_or_else(|e| e.into_inner()).push((buffer.as_raw(), base));
    }
}

fn base_of(s: &State, buffer: vk::Buffer) -> Option<u64> {
    let raw = buffer.as_raw();
    s.windows.read().unwrap_or_else(|e| e.into_inner()).iter().find(|w| w.0 == raw).map(|w| w.1)
}

fn line(r: &Rec) -> String {
    format!("{:>10} {:>12.3} ms {:#x}+{:#x} a {:#x} b {:#x} {}", r.seq, r.ns as f64 / 1e6, r.addr, r.len, r.a, r.b, label(r.kind))
}

/// For the crash report: what our side last did to the bytes at title address `at` (`views`:
/// the other addresses of its page, as the ledger has them), from the page table and the
/// rings. The first call also writes both rings to the file.
pub fn crash_note(at: u64, views: &[u64]) -> String {
    state().map_or(String::new(), |s| s.crash_note(at, views))
}

fn dump(s: &State) {
    use std::io::Write;
    let Ok(f) = std::fs::File::create(&s.path) else { return };
    let mut f = std::io::BufWriter::new(f);
    let now = s.start.elapsed().as_nanos() as f64 / 1e6;
    for (which, name) in ["writes of title memory through the device, and binds", "views to store through, rows, slot updates"].iter().enumerate() {
        let head = s.heads[which].load(Relaxed);
        let _ = writeln!(f, "# ring {which}: {name}; {head} records in all, the last {} kept; dumped at {now:.3} ms", head.min(RING as u64));
        let _ = writeln!(f, "# seq, time, title address+length, a, b, kind");
        for k in head.saturating_sub(RING as u64)..head {
            // SAFETY: see `State`'s `Sync`.
            let r = unsafe { *s.rings[which][k as usize % RING].get() };
            let torn = if r.seq != k { " (torn or overtaken)" } else { "" };
            let _ = writeln!(f, "{}{torn}", line(&r));
        }
    }
    let _ = f.flush();
}

/// The device with the functions that write buffers, and the sparse binds, wrapped: each call
/// with a title window as its destination is noted before it is made. Without the ring: `device`.
pub fn hook(device: ash::Device) -> ash::Device {
    let Some(s) = state() else { return device };
    if s.orig.set((device.fp_v1_0().clone(), device.fp_v1_3().clone())).is_err() {
        // (A second device of the process: its calls are not noted.)
        eprintln!("umem: write ring: a second device is not wrapped");
        return device;
    }
    let (mut f0, mut f3) = (device.fp_v1_0().clone(), device.fp_v1_3().clone());
    f0.cmd_copy_buffer = h_copy_buffer;
    f0.cmd_fill_buffer = h_fill_buffer;
    f0.cmd_update_buffer = h_update_buffer;
    f0.cmd_copy_image_to_buffer = h_copy_image_to_buffer;
    f0.cmd_copy_query_pool_results = h_copy_query_pool_results;
    f0.queue_bind_sparse = h_queue_bind_sparse;
    f3.cmd_copy_buffer2 = h_copy_buffer2;
    f3.cmd_copy_image_to_buffer2 = h_copy_image_to_buffer2;
    ash::Device::from_parts_1_3(device.handle(), f0, device.fp_v1_1().clone(), device.fp_v1_2().clone(), f3)
}

fn orig() -> &'static (ash::DeviceFnV1_0, ash::DeviceFnV1_3) {
    state().and_then(|s| s.orig.get()).expect("hooked functions run only after `hook`")
}

/// # Safety
/// `p` points to `n` values (or `n` is 0), as the Vulkan call it comes from requires.
unsafe fn slice<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if p.is_null() || n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p, n as usize) } }
}

unsafe extern "system" fn h_copy_buffer(cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, n: u32, regions: *const vk::BufferCopy) {
    if let Some(base) = state().and_then(|s| base_of(s, dst)) {
        for r in unsafe { slice(regions, n) } {
            note(COPY, base + r.dst_offset, r.size, src.as_raw(), r.src_offset);
        }
    }
    unsafe { (orig().0.cmd_copy_buffer)(cb, src, dst, n, regions) }
}

unsafe extern "system" fn h_copy_buffer2(cb: vk::CommandBuffer, info: *const vk::CopyBufferInfo2<'_>) {
    if let Some((i, base)) = unsafe { info.as_ref() }.and_then(|i| state().and_then(|s| base_of(s, i.dst_buffer)).map(|base| (i, base))) {
        for r in unsafe { slice(i.p_regions, i.region_count) } {
            note(COPY, base + r.dst_offset, r.size, i.src_buffer.as_raw(), r.src_offset);
        }
    }
    unsafe { (orig().1.cmd_copy_buffer2)(cb, info) }
}

unsafe extern "system" fn h_fill_buffer(cb: vk::CommandBuffer, dst: vk::Buffer, offset: vk::DeviceSize, size: vk::DeviceSize, data: u32) {
    if let Some(base) = state().and_then(|s| base_of(s, dst)) {
        note(FILL, base + offset, size, u64::from(data), 0);
    }
    unsafe { (orig().0.cmd_fill_buffer)(cb, dst, offset, size, data) }
}

unsafe extern "system" fn h_update_buffer(cb: vk::CommandBuffer, dst: vk::Buffer, offset: vk::DeviceSize, size: vk::DeviceSize, data: *const std::ffi::c_void) {
    if let Some(base) = state().and_then(|s| base_of(s, dst)) {
        note(UPDATE, base + offset, size, 0, 0);
    }
    unsafe { (orig().0.cmd_update_buffer)(cb, dst, offset, size, data) }
}

unsafe extern "system" fn h_copy_image_to_buffer(cb: vk::CommandBuffer, image: vk::Image, layout: vk::ImageLayout, dst: vk::Buffer, n: u32, regions: *const vk::BufferImageCopy) {
    if let Some(base) = state().and_then(|s| base_of(s, dst)) {
        for r in unsafe { slice(regions, n) } {
            note(IMAGE, base + r.buffer_offset, 0, image.as_raw(), 0);
        }
    }
    unsafe { (orig().0.cmd_copy_image_to_buffer)(cb, image, layout, dst, n, regions) }
}

unsafe extern "system" fn h_copy_image_to_buffer2(cb: vk::CommandBuffer, info: *const vk::CopyImageToBufferInfo2<'_>) {
    if let Some((i, base)) = unsafe { info.as_ref() }.and_then(|i| state().and_then(|s| base_of(s, i.dst_buffer)).map(|base| (i, base))) {
        for r in unsafe { slice(i.p_regions, i.region_count) } {
            note(IMAGE, base + r.buffer_offset, 0, i.src_image.as_raw(), 0);
        }
    }
    unsafe { (orig().1.cmd_copy_image_to_buffer2)(cb, info) }
}

unsafe extern "system" fn h_copy_query_pool_results(cb: vk::CommandBuffer, pool: vk::QueryPool, first: u32, count: u32, dst: vk::Buffer, offset: vk::DeviceSize, stride: vk::DeviceSize, flags: vk::QueryResultFlags) {
    if let Some(base) = state().and_then(|s| base_of(s, dst)) {
        note(QUERY, base + offset, stride * u64::from(count), pool.as_raw(), u64::from(first) << 32 | u64::from(count));
    }
    unsafe { (orig().0.cmd_copy_query_pool_results)(cb, pool, first, count, dst, offset, stride, flags) }
}

unsafe extern "system" fn h_queue_bind_sparse(queue: vk::Queue, n: u32, infos: *const vk::BindSparseInfo<'_>, fence: vk::Fence) -> vk::Result {
    if let Some(s) = state() {
        for info in unsafe { slice(infos, n) } {
            for bb in unsafe { slice(info.p_buffer_binds, info.buffer_bind_count) } {
                let Some(base) = base_of(s, bb.buffer) else { continue };
                for b in unsafe { slice(bb.p_binds, bb.bind_count) } {
                    let bound = b.memory != vk::DeviceMemory::null();
                    note(if bound { BIND } else { UNBIND }, base + b.resource_offset, b.size, b.memory.as_raw(), b.memory_offset);
                }
            }
        }
    }
    unsafe { (orig().0.queue_bind_sparse)(queue, n, infos, fence) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record is found by its page after the ring turned, and by its
    /// address while the ring holds it; a page nothing wrote says so.
    #[test]
    fn the_last_write_of_a_page_is_kept_when_the_ring_has_turned() {
        let file = std::env::temp_dir().join(format!("xuma-wring-test-{}.txt", std::process::id()));
        let s = State::new(file.to_string_lossy().into_owned());
        s.note(COPY, 0x7_1234_5678, 0x100, 0xb0ff, 0x40);
        for k in 0..(RING as u64 + 10) {
            s.note(FILL, 0x9_0000_0000 + (k % 16) * 0x10_0000, 16, k, 0);
        }
        s.note(BIND, 0x5_0000_0000, 0x3_0000, 0xdead, 0);
        s.note(ROW, 7, 0, 3, 1);
        // The same memory bound at a second address: a write through one is found from the other.
        s.note(BIND, 0x8_0000_0000, 0x3_0000, 0xdead, 0);
        s.note(COPY, 0x8_0002_0000, 0x40, 0xb1, 0);
        s.note(STORE_VIEW, 0x8_0002_0000, 0x1000, 77, 0);
        let old = s.crash_note(0x7_1234_5600, &[]);
        let bound = s.crash_note(0x5_0002_0010, &[]);
        let none = s.crash_note(0x3_0000_0000, &[0x3_1000_0000]);
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        let _ = std::fs::remove_file(&file);
        assert!(old.contains("last on the page of 0x712345600") && old.contains("copy") && !old.contains("over 0x7"), "{old}");
        assert!(bound.contains("0x800020010") && bound.contains("over 0x800020010") && bound.contains("a 0xb1") && bound.contains("could store at 0x800020010"), "{bound}");
        assert!(none.contains("no write of ours") && none.contains("0x310000000"), "{none}");
        assert!(text.lines().count() > RING && text.contains("# ring 1"), "the dump is short: {} lines", text.lines().count());
    }
}
