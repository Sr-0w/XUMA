//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

pub mod console;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
pub mod fence;
pub mod hwrt;
pub mod frame;
#[cfg(windows)]
mod sections;
#[cfg(windows)]
pub mod port_descriptors;
pub mod list;
pub mod unixgate;
pub mod object;
pub mod pipeline;
#[cfg(all(windows, feature = "vklive"))]
pub mod record;
#[cfg(all(windows, feature = "vklive"))]
pub(crate) mod vklive;
/// DirectStorage requests and bytes since the last title present (boxon-hle dstorage
/// `enqueue_request`), for the frame flight recorder (vklive.rs `frame_note`, vkback frec.rs).
pub static FRAME_IO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// Heap-sync microseconds since the last title present (`descriptor::sync_heaps`, all threads), the same.
pub(crate) static FRAME_SYNC_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(all(windows, feature = "vklive"))]
mod maporder;
#[cfg(all(windows, feature = "vklive"))]
mod deserialize;

/// boxon-hle (its input poll thread): hotkey `vk` (a Windows virtual-key code, F1-F12) went down; vkback
/// maps it to an action (greenfield/vkback hotkey.rs). Nothing without vkback live.
pub fn hotkey(vk: u8) {
    #[cfg(all(windows, feature = "vklive"))]
    vklive::hotkey(vk);
    #[cfg(not(all(windows, feature = "vklive")))]
    let _ = vk;
}

/// Set at the title's first Present (vklive `frame_note`): boxon's loading screen stays up until then,
/// so the desktop never shows between it and the game.
pub static PRESENTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// boxon-hle: send an overlay navigation/toggle action (`OP_LIVE_OVERLAY`), returning whether the overlay is open.
pub fn overlay_nav(action: u64) -> bool {
    #[cfg(all(windows, feature = "vklive"))]
    return vklive::overlay_nav(action);
    #[cfg(not(all(windows, feature = "vklive")))]
    {
        let _ = action;
        false
    }
}

/// boxon-hle: pass the title's storage directory path to `vkback` for external overlay configuration.
pub fn overlay_storage(path: &str) -> bool {
    #[cfg(all(windows, feature = "vklive"))]
    return vklive::overlay_storage(path);
    #[cfg(not(all(windows, feature = "vklive")))]
    {
        let _ = path;
        false
    }
}

/// boxon-hle: sync overlay state and Tier 2 live config from `vkback`.
pub fn overlay_sync() {
    #[cfg(all(windows, feature = "vklive"))]
    vklive::overlay_sync();
}

/// boxon-hle: the title made its top-level window `hwnd`; vkback presents into it.
pub fn title_window_made(hwnd: usize) {
    #[cfg(all(windows, feature = "vklive"))]
    vklive::title_window_made(hwnd);
    #[cfg(not(all(windows, feature = "vklive")))]
    let _ = hwnd;
}
pub mod query;
pub mod queue;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod safecopy;
pub mod sampler_feedback;
#[cfg(windows)]
mod spread;
#[cfg(windows)]
mod cores;
#[cfg(windows)]
pub mod shader_cache;
pub mod signature;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
mod upload_wait;
#[cfg(windows)]
mod watch;

#[cfg(windows)]
pub use upload::gpu_memory_by as upload_gpu_memory_by;

/// Title addresses the GPU reaches lie below `1 << TITLE_ADDRESS_BITS`.
pub const TITLE_ADDRESS_BITS: u32 = boxon_vkshader::emit::TITLE_ADDRESS_BITS;

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// What a caught panic carried, as text (for the log of a helper thread
/// that catches one).
pub(crate) fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s.clone()
    } else {
        "(no message)".to_owned()
    }
}

/// Whether `switch` is on now, if it is one of those `BOXON_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// boxon-hle (xmem's page remaps): `n` more of counter `which` on the vkback stats line
/// (0 page ops asked, 1 of them the page already there and skipped, 2 CopyPageMappings calls,
/// 3 their pages, 4 of those pages kind 1, one pool page shown at many addresses).
#[cfg(all(windows, feature = "vklive"))]
pub fn count_page_ops(which: usize, n: u64) {
    if let Some(c) = vklive::PAGE_OPS.get(which) {
        c.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Pass A (umem homes): umem parks and maps again CPU views of pages it moves between RAM and VRAM;
/// the write watch hears of it as of the runtime's own view changes.
/// Pass A: HLE writes into pages whose home is VRAM (umem `home_write_*`).
#[cfg(windows)]
pub use umem::{home_is_vram_va, home_write_pool, home_write_va, homes_any_moved, last_gpu_writer};

#[cfg(windows)]
pub fn install_umem_space_hook(f: fn(usize) -> u8) {
    umem::set_space_class_hook(f);
}

#[cfg(windows)]
pub fn install_umem_view_hook() {
    umem::set_cpu_view_hook(|at, len, mapped| if mapped { watch::title_memory_remapped(at, len) } else { watch::title_memory_unmapping(at, len) });
}

#[cfg(windows)]
pub use sections::{title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use watch::{
    kernel_writing, lock_waits, title_memory_allocated, title_memory_freed, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_splitting, title_memory_unmapping, title_memory_written,
    title_gpu_only_mapped, title_placeholder_reserved, title_umem_mapped,
    writing as kernel_will_write,
};

/// C0 in-flight tracking (umem inflight.rs, always on): unfinished GPU work (recorded, or submitted and
/// not completed) that names a page of `[at, at + len)`, as a log word.
#[cfg(windows)]
pub fn gpu_work_over(at: u64, len: u64) -> Option<String> {
    umem::inflight::over(at, len).map(|o| match o {
        umem::inflight::Over::Recorded => "recorded, not submitted".to_string(),
        umem::inflight::Over::Submitted(s) => format!("submitted (serial {s}), not completed"),
    })
}
#[cfg(not(windows))]
pub fn gpu_work_over(_at: u64, _len: u64) -> Option<String> {
    None
}

/// Diagnostic (corruption G): the event number of a queue-ordered page-mapping copy, registered and not yet
/// applied, whose destination overlaps `[at, at + len)` (a CPU write there lands before that remap).
#[cfg(all(windows, feature = "vklive"))]
pub fn remap_pending_over(at: u64, len: u64) -> Option<u64> {
    maporder::pending_over(at, len)
}
#[cfg(not(all(windows, feature = "vklive")))]
pub fn remap_pending_over(_at: u64, _len: u64) -> Option<u64> {
    None
}

/// Tests that publish completed frames (`umem::set_gpu_done_frame`, process-wide and only growing) run
/// one at a time: queue.rs T13 and descriptor/views.rs `release_tests`.
#[cfg(test)]
pub(crate) static FRAME_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());
