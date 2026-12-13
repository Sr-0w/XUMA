//! XUMA's render core (docs/xuma/render-core.md).
//!
//! The design comes from the measurements at the boat (vk452, 2026-12-11): the old renderer spent
//! its whole frame (~58 ms) on one thread, of which ~15 ms mirrored ~84,000 descriptor slots a
//! frame through a per-slot state machine and ~21 ms recorded the title's lists one after the
//! other. The comparison layer runs the same scene at ~26 ms because it does neither: every view is
//! made once, and the shaders read the title's records themselves. This crate is built on three
//! rules that remove that work instead of speeding it up:
//!
//! 1. **A view is made once** ([`views`]). A record names a view-table entry (or carries a
//!    constant or placed view inline); the host descriptor of an entry is written when the entry
//!    is made or changed, never when a slot that names it is read. Inline records are made once
//!    per distinct content. Nothing is done per slot read.
//! 2. **Lists are recorded in parallel** ([`workers`]). With no per-slot state, a title list is
//!    independent of every other: each is recorded from its own command tape ([`tape`]) on a
//!    worker into a command buffer of its own.
//! 3. **Submissions keep the title's order** ([`order`]). Recording finishes in any order; the
//!    submission thread hands the work to the queue in the title's order.
//!
//! Memory that the GPU may still read (descriptor slots, command buffers) is reused only after
//! the GPU passed the timeline value that last used it ([`retire`], [`arena`]).

pub mod arena;
pub mod audit;
pub mod barrier;
pub mod cardpool;
pub mod clock;
pub mod coherence;
pub mod compile;
pub mod contract;
pub mod crumbs;
pub mod desc;
pub mod dump;
pub mod entries;
pub mod fill;
pub mod front;
pub mod gfx;
pub mod gpu;
pub mod heap;
pub mod images;
pub mod indirect;
pub mod order;
pub mod parallel;
pub mod pipelines;
pub mod present;
pub mod present_fit;
pub mod probe;
pub mod push;
pub mod renderer;
pub mod retire;
pub mod ring;
pub mod rt;
pub mod rt_book;
pub mod sampler;
pub mod sched;
pub mod staging;
pub mod selfread;
pub mod stores;
pub mod stream;
pub mod tape;
pub mod twin;
pub mod target_desc;
pub mod translation;
pub mod views;
pub mod warm;
pub mod workers;
pub mod writeback;

/// Whether `[address, address + bytes)` lies in the title window the GPU reaches (umem: device
/// address = title address + bias, below `1 << TITLE_ADDRESS_BITS`). Past it, `bias + address`
/// is no memory of the device: a descriptor or a fill over it would fault the GPU.
#[inline]
pub fn in_title_window(address: u64, bytes: u64) -> bool {
    address.checked_add(bytes).is_some_and(|end| end <= 1 << umem::TITLE_ADDRESS_BITS)
}

#[cfg(test)]
mod window_tests {
    /// Every GPU access by title address stays in the window (device address = bias + address,
    /// below `1 << TITLE_ADDRESS_BITS`): a range that ends past it, a host address (xr98's
    /// placed entries past 2^40) or one that wraps is outside.
    #[test]
    fn the_title_window_bounds_gpu_addresses() {
        let end = 1u64 << umem::TITLE_ADDRESS_BITS;
        assert!(super::in_title_window(0, 0) && super::in_title_window(0x10000, 0x1000));
        assert!(super::in_title_window(end - 0x1000, 0x1000), "up to its last byte");
        assert!(!super::in_title_window(end - 0x1000, 0x1001), "one byte past it");
        assert!(!super::in_title_window(0x1cb_8e59_88f0, 1), "a host address past 2^40");
        assert!(!super::in_title_window(u64::MAX - 4, 16), "wrapping");
    }
}
