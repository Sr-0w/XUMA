//! GPU breadcrumbs (`VKB_BREADCRUMB=1`, diagnostics, off by default): which draws and dispatches
//! were in flight when the device was lost.
//!
//! Each draw/dispatch a recording worker issues gets a sequence number (`begin`) and two tape ops
//! around it: `CrumbBegin` writes the number at the top of the pipe into `start[seq % RING]`,
//! `CrumbEnd` at the bottom of the pipe into `end[seq % RING]` (VK_AMD_buffer_marker, host-visible
//! coherent memory, so the values survive a device loss). After a loss, an op whose start holds its
//! number but whose end does not was started and never finished: the faulting op is among them
//! (`report`, with each op's title pipeline, kind and present). The per-op cost is two marker
//! writes; with the switch off, nothing is recorded.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use ash::vk;

/// Ops remembered (the newest `RING`; a loss is reported within one frame of work).
pub const RING: usize = 1 << 16;

/// The pipeline field of the ops other than draws and dispatches (`tape::crumbed_or_tape`): small
/// values no pipeline handle takes.
pub const TAG_COPY_BUFFER: u64 = 0xc1;
pub const TAG_COPY_TO_IMAGE: u64 = 0xc2;
pub const TAG_COPY_TO_BUFFER: u64 = 0xc3;
pub const TAG_COPY_IMAGE: u64 = 0xc4;
pub const TAG_RESOLVE: u64 = 0xc5;
pub const TAG_AS_BUILD: u64 = 0xa5;
pub const TAG_AS_COMPACT: u64 = 0xa6;

/// What an op was, for the report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    Draw = 0,
    Dispatch = 1,
}

struct Info {
    pipeline: Box<[AtomicU64]>,
    /// `kind << 31 | present` (present truncated to 31 bits).
    what: Box<[AtomicU32]>,
}

static SEQ: AtomicU32 = AtomicU32::new(1);
static PRESENT: AtomicU32 = AtomicU32::new(0);
static INFO: OnceLock<Info> = OnceLock::new();
/// The markers' memory: `start[RING]` then `end[RING]` u32 (mapped, host coherent).
static MARKS: AtomicU64 = AtomicU64::new(0);

/// The buffer the replay writes into (`tape::Fns::marker`), made once on a device with the extension.
pub fn make(d: &crate::dev::Dev) -> Option<(ash::amd::buffer_marker::Device, vk::Buffer)> {
    if !umem::buffer_marker_enabled() {
        if umem::breadcrumbs_requested() {
            eprintln!("vkback: VKB_BREADCRUMB=1 but the device has no VK_AMD_buffer_marker: no breadcrumbs");
        }
        return None;
    }
    let b = match d.buffer(umem::budget::Account::Other("crumbs"), (2 * RING * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST, true) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("vkback: breadcrumb buffer: {e}");
            return None;
        }
    };
    // SAFETY: `b.ptr` maps the whole buffer (2 * RING u32), kept for the process (never freed).
    unsafe { std::ptr::write_bytes(b.ptr, 0, 2 * RING * 4) };
    let _ = INFO.set(Info {
        pipeline: (0..RING).map(|_| AtomicU64::new(0)).collect(),
        what: (0..RING).map(|_| AtomicU32::new(0)).collect(),
    });
    MARKS.store(b.ptr as u64, Ordering::Release);
    eprintln!("vkback: GPU breadcrumbs on ({RING} ops)");
    Some((ash::amd::buffer_marker::Device::new(&d.instance, &d.dev), b.buf))
}

/// A sequence number for the op about to be recorded, or `None` with breadcrumbs off.
pub fn begin(pipeline: u64, kind: Kind) -> Option<u32> {
    let info = INFO.get()?;
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let i = seq as usize % RING;
    info.pipeline[i].store(pipeline, Ordering::Relaxed);
    info.what[i].store((kind as u32) << 31 | (PRESENT.load(Ordering::Relaxed) & 0x7fff_ffff), Ordering::Relaxed);
    Some(seq)
}

/// The renderer's present count, stamped on the ops recorded after it.
pub fn set_present(n: u64) {
    PRESENT.store(n as u32, Ordering::Relaxed);
}

/// Byte offset of `seq`'s start marker (`end` = false) or end marker.
pub fn offset(seq: u32, end: bool) -> u64 {
    ((usize::from(end) * RING + seq as usize % RING) * 4) as u64
}

/// The markers as the device left them: the ops started and not finished (newest first), the
/// newest started and the newest finished.
fn scan(p: *const u32) -> (Vec<u32>, u32, u32) {
    // SAFETY: `p` maps 2 * RING u32 for the process; the GPU no longer writes after the loss
    // (volatile reads: the memory is written by the device).
    let read = |k: usize| unsafe { std::ptr::read_volatile(p.add(k)) };
    let mut open = vec![];
    let mut last_done = 0u32;
    let mut last_started = 0u32;
    for i in 0..RING {
        let s = read(i);
        let e = read(RING + i);
        if s != 0 {
            last_started = last_started.max(s);
            if e != s {
                open.push(s);
            }
        }
        if e != 0 {
            last_done = last_done.max(e);
        }
    }
    open.sort_unstable_by(|a, b| b.cmp(a));
    (open, last_started, last_done)
}

/// After a device loss: the title pipelines of the ops started and not finished, each once, in
/// the order of [`report`] (newest op first; 0, the renderer's own dispatches, left out). The
/// caller names their programs (`VulkanBackend::pipeline_desc`): the faulting program is among
/// them, and its container can be translated and read offline.
pub fn open_pipelines() -> Vec<u64> {
    let (Some(info), p) = (INFO.get(), MARKS.load(Ordering::Acquire) as *const u32) else { return vec![] };
    if p.is_null() {
        return vec![];
    }
    let mut out = vec![];
    for q in scan(p).0 {
        let id = info.pipeline[q as usize % RING].load(Ordering::Relaxed);
        if id != 0 && !out.contains(&id) {
            out.push(id);
        }
    }
    out
}

/// After a device loss: the ops started and not finished (newest first, at most 24), and the
/// newest finished one.
pub fn report() -> Option<String> {
    let info = INFO.get()?;
    let p = MARKS.load(Ordering::Acquire) as *const u32;
    if p.is_null() {
        return None;
    }
    let issued = SEQ.load(Ordering::Relaxed);
    let (open, last_started, last_done) = scan(p);
    let describe = |seq: u32| {
        let i = seq as usize % RING;
        let w = info.what[i].load(Ordering::Relaxed);
        let kind = if w >> 31 == 1 { "dispatch" } else { "draw" };
        format!("#{seq} {kind} pipeline {:#x} present {}", info.pipeline[i].load(Ordering::Relaxed), w & 0x7fff_ffff)
    };
    let mut s = format!(
        "breadcrumbs: {} ops issued, newest started #{last_started}, newest finished #{last_done}; {} started and not finished",
        issued.saturating_sub(1),
        open.len()
    );
    for &q in open.iter().take(24) {
        s += &format!("\n  open {}", describe(q));
    }
    if last_done != 0 {
        s += &format!("\n  last finished {}", describe(last_done));
    }
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_split_start_and_end() {
        assert_eq!(offset(1, false), 4);
        assert_eq!(offset(1, true), (RING * 4 + 4) as u64);
        assert_eq!(offset(RING as u32 + 2, false), 8);
    }
}
