//! The title's textures as Vulkan images.
//!
//! An image is made from the title's resource description (frame `TextureInfo`: dimensions,
//! format, mips, layers, its tiling and where its bytes are in title memory). Every image lives in
//! the `GENERAL` layout from its first use on: no layout is tracked per image, so lists that use
//! the same image are recorded on different workers with nothing shared (design rule 3), and a
//! title barrier only orders memory (barrier.rs).
//!
//! Views are made from the title's view descriptions (`D3D12_SHADER_RESOURCE_VIEW_DESC` /
//! `D3D12_UNORDERED_ACCESS_VIEW_DESC` words) once per distinct view of an image and kept with it,
//! as are the attachment views made of it (`attach`).
//!
//! **An image's end** (docs/xuma/resource-lifetime.md). An image ends when the title lets it go,
//! when its id is made again, or when its owner ends it (a placed texture). It is destroyed, with
//! its views and its memory given back, once:
//! 1. the GPU completed the last submission that may use it (the value its end names); and
//! 2. no descriptor shows it. The image knows the slots its views were written to; those that
//!    still show it then read null from there on, and the image waits for the work submitted
//!    before that, which may have read the descriptor a moment earlier (`retire::TwoStep`).

use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use ash::vk;
use frame::texture::{Source, TextureInfo};

use crate::gpu::Gpu;
use crate::views::Fx;

/// `D3D12_RESOURCE_FLAGS`.
const ALLOW_RENDER_TARGET: u32 = 1;
const ALLOW_DEPTH_STENCIL: u32 = 2;
const ALLOW_UNORDERED_ACCESS: u32 = 4;

/// The default `Shader4ComponentMapping` (R, G, B, A).
const IDENTITY_MAPPING: u32 = 0x1688;

/// A view of an image as the title describes it, decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewKey {
    pub storage: bool,
    pub format: vk::Format,
    pub ty: vk::ImageViewType,
    pub aspect: vk::ImageAspectFlags,
    pub base_mip: u32,
    pub mips: u32,
    pub base_layer: u32,
    pub layers: u32,
    pub mapping: u32,
    /// The view's minimum LOD (ResourceMinLODClamp, VK_EXT_image_view_min_lod) in 1/256 levels; 0:
    /// none.
    pub min_lod: u32,
    /// The clamp lies past the view's last level: the null view (no view is made).
    pub null: bool,
}

pub struct Image {
    pub image: vk::Image,
    /// Its memory: a range of a shared block, or its own allocation.
    mem: Mem,
    pub format: vk::Format,
    pub depth: bool,
    pub stencil: bool,
    pub ty: vk::ImageType,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    /// The title's level that is this image's level 0 (`Images::make_from`): a placed texture the
    /// title holds from a level other than 0 has an image of those levels only. 0 otherwise.
    pub base: u32,
    /// Bytes of device memory it takes, and whether it is a colour attachment (its class).
    bytes: u64,
    target: bool,
    pub samples: vk::SampleCountFlags,
    pub info: TextureInfo,
    /// A streamed texture made as one sparse resident image (M7): the levels bound so far.
    resident: Option<Box<Resident>>,
    /// The formats a mutable image was made viewable in (empty: any, or not mutable).
    listed: Vec<vk::Format>,
    /// Made by `Images::make`, waiting for the layout change to `GENERAL` (`take_new`).
    fresh: bool,
    views: Vec<(ViewKey, vk::ImageView)>,
    /// Attachment views of it (render targets), destroyed with it.
    attachments: Vec<vk::ImageView>,
    /// The descriptor slots its views were written to.
    shown_at: crate::heap::ShownAt,
    /// The last timeline value of a submission that named it (made, a view written, a record
    /// naming it recorded or found live by the census: `Images::touch`). The reclaimer's age
    /// (C4): by submissions, never by frames.
    named_at: u64,
    /// A depth texture viewed for unordered access: the colour twins of its planes (twin.rs).
    twin: Option<Box<TwinOwned>>,
}

/// The twins of a depth image and what they hold: one colour image per plane, and what the lists
/// are given (`take_twins`).
struct TwinOwned {
    planes: Vec<(vk::Image, vk::DeviceMemory)>,
    bytes: u64,
    public: crate::twin::Twin,
}

/// What images were made and what was refused, counted (rule 5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageStats {
    pub made: u64,
    /// Streamed textures made as one sparse resident image (M7) and their bytes, level steps
    /// bound since, and steps refused (no memory: the texture keeps the levels it had).
    pub streamed: (u64, u64),
    pub streamed_levels: u64,
    pub streamed_refused: u64,
    /// Streamed textures made as held images instead (the device has no sparse residency for
    /// their format or shape, or no memory for it then).
    pub streamed_held: u64,
    pub views: u64,
    pub refused_format: u64,
    /// Images refused because the device cannot make them so (format, usage and flags, or
    /// extent, levels, layers, samples past its limits for them): rule 32.
    pub refused_unsupported: u64,
    pub refused_view: u64,
    pub min_lod_ignored: u64,
    /// Shader views whose clamp lies past their last level: the null view.
    pub min_lod_null: u64,
    pub destroyed: u64,
    /// Time (microseconds): vkCreateImage, memory taken, memory bound.
    pub create_us: u64,
    pub memory_us: u64,
    pub bind_us: u64,
    /// Shared blocks alive, and the bytes their images hold (the rest is free or fragmented):
    /// every range taken, sparse levels and mip tails too (before: only dense images were
    /// added, and a streamed texture's tail was taken off at its end, so the gauge ran low and
    /// the room it says the blocks have high). The blocks by the share of them taken [under
    /// 1/4, to 1/2, to 3/4, more], and their largest free ranges together (M19).
    pub blocks: u64,
    pub block_bytes_used: u64,
    pub block_fill: [u64; 4],
    pub block_largest_free: u64,
    /// At the card's limit (an allocation the budget does not hold; never a wait, never past
    /// it): block ranges of ended images taken before the GPU passed them (count, bytes; the
    /// first use of what is made there is ordered after the submitted work), and images put off
    /// to a later submission for want of room (made when room came back).
    pub reused_early: (u64, u64),
    /// Textures put off (each once, however often tried again: before, every retry counted, so
    /// xr94's 13,707 were attempts), the attempts, those put off now, and those made later.
    /// `put_off_stuck`: still put off once the GPU passed the submission its room was let go
    /// behind (rule 32, `retry_put_off`).
    pub put_off: u64,
    pub put_off_tries: u64,
    pub put_off_now: u64,
    pub put_off_made: u64,
    pub put_off_stuck: u64,
    /// The reclaimer's drains (`drain_plan`): blocks planned empty, of them those already
    /// draining (only ended images in them), the images let go for it and their bytes, and the
    /// blocks it could not use: held by an image the GPU writes, or by one named since the floor.
    pub drained_blocks: u64,
    pub drained_already: u64,
    pub drained_images: (u64, u64),
    pub drain_pinned: u64,
    pub drain_named: u64,
    /// Blocks partly drained (their images that may go let go, the others kept): room inside the
    /// block for textures put off, or a block on its way to empty. And the plans that could not
    /// make the room asked (rule 32: what is named needs more than the card holds).
    pub drained_partial: u64,
    pub room_short: u64,
    /// Placed textures a view-table entry shows: kept by the reclaimer while it does.
    pub drain_entry_shown: u64,
    /// Allocations the device refused though the budget held them (then put off too).
    pub device_refused: u64,
    /// What the images alive hold, by class (count, bytes): textures in the shared blocks;
    /// with memory of their own: render targets, depth, large textures. And the textures (not
    /// attachments) no view was ever made of: made, filled, and so far named by nothing.
    pub shared: (u64, u64),
    /// Targets bound in card memory keyed by their ordered list of physical pages (M20; the
    /// image bytes, count and bytes alive), and the card allocations those stand in (alive:
    /// count, bytes). The rest is in [`crate::cardpool::PoolStats`].
    pub pooled: (u64, u64),
    pub pool_held: (u64, u64),
    pub pool: crate::cardpool::PoolStats,
    /// Targets that could have been pooled and were not (count, image bytes): [title range not
    /// 64 KiB aligned, a page the ledger does not know at its creation (xr90: 278 of 852 targets;
    /// pages the title maps after it made the target)].
    pub pool_not_keyed: [(u64, u64); 2],
    /// Pooled targets by the kind of their first page (count, image bytes): [pool, section,
    /// umem chunk]; and of them, those whose title memory is one device-local range the image
    /// could be bound at in place (aligned, long enough, a memory type it takes): the card bytes
    /// binding targets at the title's own pages would save (xr90: 573 of 852 targets over chunk
    /// pages). Census only.
    pub pool_kind: [(u64, u64); 3],
    pub in_place_possible: (u64, u64),
    /// Depth targets of 32-bit depth kept in memory of their own (pooled, they lose about 15%:
    /// xr-target-probe 0b79de5), and of those, the ones whose pages meet pooled card memory
    /// (they would have shared it): count, bytes.
    pub depth_dedicated: (u64, u64),
    pub depth_over_pool: (u64, u64),
    pub own_targets: (u64, u64),
    pub own_depth: (u64, u64),
    pub own_large: (u64, u64),
    pub unviewed: (u64, u64),
    /// Textures declared and not made (nothing named them yet), those made when first named,
    /// and those whose making then failed.
    pub declared_waiting: u64,
    pub made_when_named: u64,
    pub named_failed: u64,
    /// Ended images some descriptor still showed when their own work was done, and how many
    /// descriptors (made null): of view-table entries (the title let the texture go and kept an
    /// entry of it), and of other slots (`stale_inline`: the host's own, which their owners
    /// take back before the image ends; counted apart because none is expected).
    pub stale_images: u64,
    pub stale_descriptors: u64,
    pub stale_inline: u64,
    /// Ids made again while their image was alive (the old image ended as if let go).
    pub remade: u64,
    /// Attachment views made of images, and destroyed with them.
    pub attachments: u64,
    /// Depth textures viewed for unordered access given colour twins (count, bytes alive), and
    /// unordered views of a depth texture refused (rule 32: no twin for its format, or not made).
    pub twins: (u64, u64),
    pub twins_refused: u64,
    /// Handles of twins or newly bound levels whose image ended before the setup that was to
    /// move them to `GENERAL`: left out (`still_live`), counted.
    pub stale_handles: u64,
}

struct Gone {
    image: vk::Image,
    mem: Mem,
    /// A sparse resident image's other memory (its levels: M7).
    more: Vec<Mem>,
    /// Every view of it: those descriptors may show, then its attachment views.
    views: Vec<vk::ImageView>,
    shown_at: crate::heap::ShownAt,
    twin: Option<Box<TwinOwned>>,
}

/// An image's memory: `(block, offset, bytes taken)` of a shared block, or its own allocation.
#[derive(Clone, Copy)]
enum Mem {
    Block(usize, u64, u64),
    Own(vk::DeviceMemory),
    /// None (a sparse image's levels are elsewhere), or given back early (`reuse_retiring`).
    None,
    /// Card memory keyed by the image's ordered list of physical pages (cardpool.rs, M20).
    Pooled(crate::cardpool::Holder),
}

impl Mem {
    /// Bytes of a block range (an own allocation's are the image's: not known here).
    fn size(&self) -> u64 {
        match *self {
            Mem::Block(_, _, take) => take,
            Mem::Own(_) | Mem::None | Mem::Pooled(..) => 0,
        }
    }

    fn release(self, g: &Gpu, blocks: &mut Blocks) {
        match self {
            Mem::Block(b, at, take) => blocks.free(g, b, at, take),
            Mem::Own(m) => umem::budget::free_memory(&g.dev, m),
            // (Given back through the card pool, `Images::completed`.)
            Mem::None | Mem::Pooled(..) => {}
        }
    }
}

/// Completions without a new allocation asked of a device that refused one.
const DEVICE_FULL_ROUNDS: u32 = 240;

/// Images up to this size share blocks; larger ones get their own allocation.
const SHARED_MAX: u64 = 64 << 20;
/// Bytes of a shared block.
const BLOCK: u64 = 256 << 20;

/// Shared blocks of device memory for images (one `vkAllocateMemory` per block, not per image:
/// the title places thousands of textures, and each allocation is a kernel call, which held the
/// renderer's thread for seconds: xr46). First fit in each block's free list (`rt::FreeList`,
/// fuzz-tested), the fullest block first.
///
/// The budget counts whole blocks: a range given back is room for another image, never for
/// anything else, and a block goes back to the device only once empty. Two rules keep blocks
/// from being held by a few ranges (xr93/xr94: 33-34 blocks, 8.4-8.7 GB, with 3.1-3.4 GB of
/// images in them, the rest of the card's budget refused to targets, RT and staging):
/// * the fullest block that fits takes each range, so the emptier blocks drain as images end;
/// * the images the reclaimer can make again from title memory (`refillable`) and the others
///   (written by the GPU, their content only in the image) never share a block: a block of
///   refillable images can always be emptied (`Images::drain_plan`).
#[derive(Default)]
struct Blocks {
    blocks: Vec<Option<(vk::DeviceMemory, u32, crate::rt::FreeList)>>,
    /// Bytes taken in each block, and in all: every range taken (images, sparse levels and mip
    /// tails) counted here, where it is taken and given back.
    used_in: Vec<u64>,
    used: u64,
    /// Whether each block holds refillable images (the other class: GPU-written ones).
    refill_in: Vec<bool>,
}

impl Blocks {
    /// `size` bytes aligned to `align` in a block of memory type `ty` that has room: the block,
    /// its memory, the aligned offset, and the range to give back.
    /// The fullest block of the class first: the emptier ones drain (struct note).
    fn alloc_in(&mut self, ty: u32, refill: bool, size: u64, align: u64) -> Option<(usize, vk::DeviceMemory, u64, (u64, u64))> {
        let (align, take) = (align.max(1), size);
        let mut order: Vec<usize> = (0..self.blocks.len()).filter(|&b| self.blocks[b].as_ref().is_some_and(|k| k.1 == ty) && self.refill_in[b] == refill && BLOCK - self.used_in[b] >= take).collect();
        order.sort_unstable_by(|&a, &b| self.used_in[b].cmp(&self.used_in[a]).then(a.cmp(&b)));
        for b in order {
            let Some((mem, _, list)) = self.blocks[b].as_mut() else { continue };
            if let Some(at) = list.alloc_aligned(take, align) {
                self.used_in[b] += take;
                self.used += take;
                return Some((b, *mem, at, (at, take)));
            }
        }
        None
    }

    /// Whether block `b` is the last of its memory type and class (kept when empty).
    fn last_of_kind(&self, b: usize) -> bool {
        let Some((_, ty, _)) = &self.blocks[b] else { return false };
        let n = (0..self.blocks.len()).filter(|&o| self.blocks[o].as_ref().is_some_and(|k| k.1 == *ty) && self.refill_in[o] == self.refill_in[b]).count();
        n <= 1
    }

    /// The same in a new block (`Err`: the device's refusal).
    fn alloc_new(&mut self, g: &Gpu, ty: u32, refill: bool, size: u64, align: u64) -> Result<(usize, vk::DeviceMemory, u64, (u64, u64)), vk::Result> {
        let (align, take) = (align.max(1), size);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(BLOCK).memory_type_index(ty);
        let mem = umem::budget::allocate_memory(&g.dev, &ai, umem::budget::Account::TextureCopy)?;
        let mut list = crate::rt::FreeList::new(BLOCK);
        let Some(at) = list.alloc_aligned(take, align) else {
            umem::budget::free_memory(&g.dev, mem);
            return Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY);
        };
        let b = match self.blocks.iter().position(Option::is_none) {
            Some(b) => b,
            None => {
                self.blocks.push(None);
                self.used_in.push(0);
                self.refill_in.push(false);
                self.blocks.len() - 1
            }
        };
        self.blocks[b] = Some((mem, ty, list));
        self.refill_in[b] = refill;
        self.used_in[b] = take;
        self.used += take;
        Ok((b, mem, at, (at, take)))
    }

    /// Gives a range back to its block's free list and nothing more: an image work in flight may
    /// still read stays bound there, so its block stays even when left empty (`sweep`). False
    /// when the range was not taken (said aloud).
    fn give_back(&mut self, b: usize, at: u64, take: u64) -> bool {
        let Some(Some((_, _, list))) = self.blocks.get_mut(b) else { return false };
        if !list.free(at, take) {
            umem::loud::invariant("xuma-render: an image's memory range given back twice or out of its block", || format!("block {b}, at {at:#x}, {take:#x} bytes"));
            return false;
        }
        self.used_in[b] -= take;
        self.used -= take;
        true
    }

    /// The blocks left empty go back to the device, but the last of each memory type and class
    /// (once no image is bound there any more: the caller's to know).
    fn sweep(&mut self, g: &Gpu) {
        for b in 0..self.blocks.len() {
            let Some((mem, _, list)) = &self.blocks[b] else { continue };
            let mem = *mem;
            if list.is_empty() && !self.last_of_kind(b) {
                self.blocks[b] = None;
                umem::budget::free_memory(&g.dev, mem);
            }
        }
    }

    /// Gives a range back; a block left empty goes back to the device unless it is the last of
    /// its memory type and class.
    fn free(&mut self, g: &Gpu, b: usize, at: u64, take: u64) {
        let Some(Some((mem, _, list))) = self.blocks.get_mut(b) else { return };
        if !list.free(at, take) {
            umem::loud::invariant("xuma-render: an image's memory range given back twice or out of its block", || format!("block {b}, at {at:#x}, {take:#x} bytes"));
            return;
        }
        self.used_in[b] -= take;
        self.used -= take;
        let (mem, empty) = (*mem, list.is_empty());
        if empty && !self.last_of_kind(b) {
            self.blocks[b] = None;
            umem::budget::free_memory(&g.dev, mem);
        }
    }
}

impl Blocks {
    /// The census of the blocks: (blocks alive, bytes taken, blocks by the share of them taken
    /// [under 1/4, 1/4 to 1/2, 1/2 to 3/4, more], bytes of their largest free ranges together).
    fn census(&self) -> (u64, u64, [u64; 4], u64) {
        let (mut n, mut fill, mut largest) = (0, [0u64; 4], 0);
        for (b, slot) in self.blocks.iter().enumerate() {
            let Some((_, _, list)) = slot else { continue };
            n += 1;
            fill[((self.used_in[b] * 4 / BLOCK) as usize).min(3)] += 1;
            largest += list.largest();
        }
        (n, self.used, fill, largest)
    }
}

/// Whether a view-table entry slot still shows one of image `i`'s views (the title holds that
/// descriptor: renderer/placed.rs `placed_entry`).
fn shown_by_entry(heap: &crate::heap::Heap, i: &Image) -> bool {
    i.shown_at.slots().iter().any(|&s| crate::heap::Heap::is_entry(s) && heap.shows(s).is_some_and(|v| i.views.iter().any(|x| x.1 == v)))
}

/// Cuts what still reaches ended image `x`: every slot that still shows one of its views reads
/// null from now on (`null_if_shows(slot, views)`, true when the slot showed one). View-table
/// entry slots go to `unshown` (their owner makes them again from the view table), the others to
/// `unshown_inline` (their owner forgets them). True when any slot still showed it.
fn cut_slots(x: &Gone, mut null_if_shows: impl FnMut(u32, &[vk::ImageView]) -> bool, stats: &mut ImageStats, unshown: &mut Vec<u32>, unshown_inline: &mut Vec<u32>) -> bool {
    let (mut entries, mut inline) = (0u64, 0u64);
    for &slot in x.shown_at.slots() {
        if null_if_shows(slot, &x.views) {
            if crate::heap::Heap::is_entry(slot) {
                entries += 1;
                unshown.push(slot);
            } else {
                inline += 1;
                unshown_inline.push(slot);
            }
        }
    }
    stats.stale_images += u64::from(entries + inline > 0);
    stats.stale_descriptors += entries + inline;
    stats.stale_inline += inline;
    entries + inline > 0
}

/// The block ranges of memory type `ty` that ended images only work submitted up to `upto` may
/// read go back to their blocks (`Images::reuse_retiring`); each image whose range came back is
/// cut first (`cut`: its descriptors read null). Returns the bytes that came back.
///
/// Why the cut: the image stays bound to its range until its own work is done, and its two-step
/// end only cuts its descriptors then. Without the cut here, work submitted between this reuse
/// and that cut could still reach it through a descriptor (an inline slot of a placed texture,
/// an entry the title kept) and read the bytes of the image made in its range, or, once the
/// block emptied and went back to the device (`Blocks::sweep`, as soon as the work submitted
/// before the reuse is done), memory no longer there: a GPU page fault.
fn reuse_ranges(retiring: &mut crate::retire::TwoStep<Gone>, blocks: &mut Blocks, upto: u64, ty: u32, mut cut: impl FnMut(&Gone) -> bool) -> u64 {
    let mut back = 0;
    retiring.each_upto(upto, |x| {
        let mut came_back = false;
        for m in std::iter::once(&mut x.mem).chain(x.more.iter_mut()) {
            if let Mem::Block(b, at, take) = *m {
                if blocks.blocks.get(b).and_then(Option::as_ref).is_some_and(|k| k.1 == ty) && blocks.give_back(b, at, take) {
                    back += take;
                    came_back = true;
                    *m = Mem::None;
                }
            }
        }
        if came_back {
            cut(x);
        }
    });
    back
}

#[derive(Default)]
pub struct Images {
    by_id: HashMap<u64, Image, BuildHasherDefault<Fx>>,
    blocks: Blocks,
    /// The images that ended (module note).
    retiring: crate::retire::TwoStep<Gone>,
    /// The descriptors the images are shown through; none in tools that have no heap.
    heap: Option<std::sync::Arc<crate::heap::Heap>>,
    /// View-table entry slots made null because the image they showed ended (`take_unshown`).
    unshown: Vec<u32>,
    /// The image each view is of (views by their handle), and the texture copies no slot shows
    /// (`unshown_copies`), kept as slots change instead of looked for over every image.
    view_owner: HashMap<u64, u64, BuildHasherDefault<Fx>>,
    idle: IdleCopies,
    /// Image views a slot stopped showing since `unshown_copies` last looked (`view_left`), told
    /// by the descriptor writer: owned here, no lock.
    left: Vec<u64>,
    /// Inline slots made null because the image they showed ended (`take_unshown_inline`): their
    /// owner forgets them, so that no lookup finds a null slot for a view it would make again.
    unshown_inline: Vec<u32>,
    /// The last value submitted to the renderer's timeline.
    submitted: u64,
    /// The images made and not yet handed to their first submission (`take_new`), and the bytes
    /// of title memory their fills will stage.
    fresh: Vec<u64>,
    fresh_bytes: u64,
    /// Levels of streamed images bound since the owner last asked (`take_grown`): their memory is
    /// new, so they go from `UNDEFINED` before their fill (texture, image, first level, level count).
    grown: Vec<(u64, vk::Image, u32, u32)>,
    /// Textures the title created that nothing named yet: their description, kept to make the
    /// image when a view or a copy first names it (`declare`, `ensure`).
    waiting: HashMap<u64, (TextureInfo, u32), BuildHasherDefault<Fx>>,
    /// Made when named since the owner last asked (`take_named`), and the errors of those that
    /// could not be made.
    named: Vec<u64>,
    named_errors: Vec<String>,
    /// The device refused an allocation: no new one is asked of it for this many completions
    /// yet, or until memory went back to it (a refused `vkAllocateMemory` is slow, and a load
    /// burst asked thousands in a row: xr58, 7,592 images refused, 17.9 s in image making).
    device_full: u32,
    /// The renderer's timeline: read (never waited on) at the card's limit (`make_room`).
    timeline: vk::Semaphore,
    /// Textures put off for want of room (in `waiting` too), tried again at each submission
    /// once memory came back since (`retry_put_off`); `room_epoch` counts the times it did.
    put_off: std::collections::BTreeMap<u64, PutOff>,
    room_epoch: u64,
    put_off_epoch: u64,
    /// The room the textures put off since the owner last asked need (`take_room_wanted`): the
    /// reclaimer lets that much go at once, so the room is back within a submission or two.
    room_wanted: Want,
    /// Block ranges were taken from images work in flight may still read: the first use of the
    /// images made since is ordered after all submitted work (`take_reused`).
    reused: bool,
    /// The last value submitted when block ranges were taken early: past it, empty blocks may go.
    reuse_upto: Option<u64>,
    /// Card memory of targets keyed by the title's pool pages (M20), and the allocations it asked
    /// for (by raw handle: the memory and its type).
    pool: crate::cardpool::CardPool,
    pool_mem: HashMap<u64, (vk::DeviceMemory, u32), BuildHasherDefault<Fx>>,
    /// The device's limits for an image of (format, type, usage, flags): asked once each.
    support: HashMap<(i32, i32, u32, u32), Option<vk::ImageFormatProperties>>,
    /// Twin images made since the owner last took them (for their move to `GENERAL`), and the
    /// depth textures whose twins the lists are to be given (`take_twins`).
    fresh_twins: Vec<(u64, vk::Image)>,
    /// Textures that ended with a twin since the owner last asked: the lists' twin catalog lets
    /// them go (an id made again without a GONE ends its old image here, not through the
    /// renderer's `gone`).
    ended_twins: Vec<u64>,
    /// Whether the device has VK_EXT_image_view_min_lod (asked once).
    min_lod_ext: Option<bool>,
    made_twins: Vec<u64>,
    pub stats: ImageStats,
}

/// A texture put off for want of room: the timeline value being built when it was, and whether
/// it was said aloud as still waiting past the submission that let its room go.
#[derive(Clone, Copy)]
struct PutOff {
    at: u64,
    told: bool,
    /// The timeline value the room let go for it comes back at (`room_planned`): once the GPU
    /// passed it, the texture is made or said aloud.
    room: Option<u64>,
}

/// Room the textures put off ask of the reclaimer (`Images::take_room_wanted`, `drain_plan`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Want {
    /// Budget room (bytes): memory the device gets back, for what takes its own allocation or
    /// a new block (targets, GPU-written textures, RT and staging asks).
    pub budget: u64,
    /// Room inside the blocks of refillable textures (bytes in all), and the largest single
    /// range one of them needs.
    pub holes: u64,
    pub largest: u64,
}

impl Want {
    pub fn is_empty(&self) -> bool {
        self.budget == 0 && self.holes == 0
    }
    /// Both asks together.
    pub fn and(self, o: Want) -> Want {
        Want { budget: self.budget + o.budget, holes: self.holes + o.holes, largest: self.largest.max(o.largest) }
    }
}

/// The reclaimer's plan: the ids to let go, the budget room planned (bytes of blocks that empty,
/// those draining already included), the room inside blocks planned (the largest free range of
/// each partly drained block once its images went), the ids' own bytes, and whether it covers
/// the ask.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct DrainPlan {
    pub ids: Vec<u64>,
    pub blocks: u64,
    pub holes: u64,
    pub bytes: u64,
    pub short: bool,
}

/// Whether the device has the alpha-only format (VK_KHR_maintenance5): asked once per process,
/// when a device is first at hand (the renderer's start, the warm-up), so that images, their
/// views and the pipelines' target formats agree.
static ALPHA8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Decides (once) and tells whether alpha-only textures are the device's alpha-only format.
pub fn alpha8_native(g: &Gpu) -> bool {
    *ALPHA8.get_or_init(|| g.mem.has_maintenance5())
}

/// The decision of [`alpha8_native`] where no device is at hand (false until it was made).
pub fn alpha8_decided() -> bool {
    ALPHA8.get().copied().unwrap_or(false)
}

/// Whether a texture of `info` is made again, the same, from title memory when it is next named:
/// filled from title memory and never written by the GPU (no render target, depth or unordered
/// access). Only such an image may be let go while the title keeps it (the reclaimer).
fn refillable_info(info: &TextureInfo) -> bool {
    info.desc.flags & 7 == 0 && matches!(info.source, frame::texture::Source::TitleMemory { .. })
}

fn refillable(i: &Image) -> bool {
    !i.target && !i.depth && refillable_info(&i.info)
}

/// Whether image `i` is a texture copy the reclaimer may let go when no slot shows it: a texture
/// the title made as an object, that the GPU does not write, held whole, of title memory.
/// The image handles of `items` (texture, image, what goes with it) whose texture still holds
/// that image (`live`): a handle queued for the next setup (a twin made, levels newly bound) whose
/// texture ended since is left out and counted in `dropped`, never recorded (a barrier on a
/// destroyed image reads freed driver memory).
fn still_live<T>(items: impl IntoIterator<Item = (u64, vk::Image, T)>, live: impl Fn(u64, vk::Image) -> bool, dropped: &mut u64) -> Vec<(vk::Image, T)> {
    let mut out = Vec::new();
    for (id, image, t) in items {
        if live(id, image) {
            out.push((image, t));
        } else {
            *dropped += 1;
        }
    }
    out
}

fn idle_kind(i: &Image) -> bool {
    !i.target && !i.depth && i.base == 0 && i.info.desc.flags & 7 == 0 && matches!(i.info.key, frame::texture::TexKey::Object(_)) && matches!(i.info.source, frame::texture::Source::TitleMemory { .. })
}

/// A streamed texture's one sparse resident image (M7; umem `bind_image_levels`): its mip tail is
/// bound at creation, each level above it when the title first names it, never copied.
struct Resident {
    /// The lowest level bound (the title's most detailed level named so far).
    from: u32,
    /// The first level of the mip tail (bound with the image), the sparse block's texels.
    tail_first: u32,
    granularity: vk::Extent3D,
    /// Each level bound above the tail: (level, its memory).
    levels: Vec<(u32, Mem)>,
}

/// Bytes of sparse blocks level `mip` of a 2D image of `extent` takes, with blocks of
/// `granularity` texels of [`SPARSE_BLOCK`] bytes each (standard block shapes).
fn level_blocks_bytes(extent: vk::Extent3D, mip: u32, granularity: vk::Extent3D) -> u64 {
    let (w, h) = ((extent.width >> mip).max(1), (extent.height >> mip).max(1));
    u64::from(w.div_ceil(granularity.width.max(1))) * u64::from(h.div_ceil(granularity.height.max(1))) * SPARSE_BLOCK
}

/// The levels `[from, to)` of a streamed texture not bound yet, given the lowest level bound
/// (`bound`, `None` for a new image) and its mip tail's first level: those to bind now, most
/// detailed first. The tail is never among them (bound with the image).
fn levels_to_bind(from: u32, bound: Option<u32>, tail_first: u32) -> std::ops::Range<u32> {
    let upto = bound.unwrap_or(tail_first).min(tail_first);
    from.min(upto)..upto
}

/// Whether a texture of `info` made from the title's level `base` is made as a streamed image
/// (M7): a placed 2D texture of one layer and sample, filled from title memory, that the GPU does
/// not write, held from a level above 0 (held.rs).
fn streamed_kind(info: &TextureInfo, base: u32) -> bool {
    base > 0
        && info.dimensions == 2
        && info.layers <= 1
        && info.samples <= 1
        && info.desc.flags & 7 == 0
        && matches!(info.key, frame::texture::TexKey::Placed { .. })
        && matches!(info.source, frame::texture::Source::TitleMemory { .. })
}

/// The sparse block of standard block shapes.
const SPARSE_BLOCK: u64 = 64 << 10;

/// Texture copies no slot shows, by size: added and taken out one at a time.
#[derive(Default)]
struct IdleCopies {
    by_size: std::collections::BTreeSet<(u64, u64)>,
    size_of: HashMap<u64, u64, BuildHasherDefault<Fx>>,
}

impl IdleCopies {
    fn insert(&mut self, id: u64, bytes: u64) {
        if let Some(old) = self.size_of.insert(id, bytes) {
            self.by_size.remove(&(old, id));
        }
        self.by_size.insert((bytes, id));
    }

    fn remove(&mut self, id: u64) {
        if let Some(b) = self.size_of.remove(&id) {
            self.by_size.remove(&(b, id));
        }
    }

    /// (id, bytes), largest first (ties: the lower id first).
    fn largest_first(&self) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = self.by_size.iter().rev().map(|&(b, id)| (id, b)).collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }
}

/// The ordered list of physical pages a title range shows at the owner's position (the ledger's
/// backing of each 64 KiB): the key of a target's card memory (M20). `None` when a page is not
/// one the ledger knows.
fn page_list(address: u64, bytes: u64) -> Option<Vec<crate::cardpool::Page>> {
    umem::derived::backings_at_position(&[(address, bytes.max(1))]).into_iter().map(|(_, b)| b).collect()
}

fn block_census(stats: &mut ImageStats, blocks: &Blocks) {
    (stats.blocks, stats.block_bytes_used, stats.block_fill, stats.block_largest_free) = blocks.census();
}

fn census(stats: &mut ImageStats, img: &Image, add: bool) {
    let class = match (&img.mem, img.depth, img.target) {
        (Mem::Block(..) | Mem::None, _, _) => &mut stats.shared,
        (Mem::Pooled(..), _, _) => &mut stats.pooled,
        (Mem::Own(_), true, _) => &mut stats.own_depth,
        (Mem::Own(_), false, true) => &mut stats.own_targets,
        (Mem::Own(_), false, false) => &mut stats.own_large,
    };
    let step = |c: &mut (u64, u64)| *c = if add { (c.0 + 1, c.1 + img.bytes) } else { (c.0.saturating_sub(1), c.1.saturating_sub(img.bytes)) };
    step(class);
    // A texture nothing made a view of (when it leaves: only if it still had none).
    if !img.target && !img.depth && img.views.is_empty() {
        step(&mut stats.unviewed);
    }
}

/// The depth format of a depth-stencil resource's DXGI format (typeless families included). 24-bit
/// depth is made 32-bit float: the AMD cards here take no D24 attachment, and every D24 value is
/// exact in a float.
pub fn depth_format(dxgi: u32) -> Option<vk::Format> {
    Some(match dxgi {
        19..=22 => vk::Format::D32_SFLOAT_S8_UINT,
        39..=41 => vk::Format::D32_SFLOAT,
        44..=47 => vk::Format::D32_SFLOAT_S8_UINT,
        // The console's 16-bit depth with stencil, and its depth and stencil views. Kept 16-bit: the
        // title stores class numbers in it (n / 65535) and draws with an EQUAL test, which a
        // float depth fails (the deferred lighting's tiles shaded no pixel: xr73).
        118..=120 => vk::Format::D16_UNORM_S8_UINT,
        53 | 55 | 56 => vk::Format::D16_UNORM,
        _ => return None,
    })
}

/// Whether the device's limits `props` for an image's format, type, usage and flags (None: the
/// device does not make it at all) hold an image of this extent, levels, layers and samples.
fn image_fits(props: Option<&vk::ImageFormatProperties>, extent: vk::Extent3D, mips: u32, layers: u32, samples: vk::SampleCountFlags) -> Result<(), String> {
    let Some(p) = props else { return Err("the device does not make this format with this usage and flags".into()) };
    let m = p.max_extent;
    if extent.width > m.width || extent.height > m.height || extent.depth > m.depth {
        return Err(format!("extent past the device's {}x{}x{}", m.width, m.height, m.depth));
    }
    if mips > p.max_mip_levels {
        return Err(format!("{mips} levels, the device {}", p.max_mip_levels));
    }
    if layers > p.max_array_layers {
        return Err(format!("{layers} layers, the device {}", p.max_array_layers));
    }
    if !p.sample_counts.contains(samples) {
        return Err(format!("{samples:?} samples, the device {:?}", p.sample_counts));
    }
    Ok(())
}

/// Whether an image may be viewed as cubes: a single-sampled 2D image of six layers or more, square
/// (a cube-compatible image must be: VUID-VkImageCreateInfo-flags-08865; an array of other shapes
/// has no cube view).
fn cube_compatible(ty: vk::ImageType, extent: vk::Extent3D, layers: u32, samples: u32) -> bool {
    ty == vk::ImageType::TYPE_2D && layers >= 6 && samples <= 1 && extent.width == extent.height
}

fn has_stencil(f: vk::Format) -> bool {
    matches!(f, vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D16_UNORM_S8_UINT | vk::Format::S8_UINT)
}

impl Images {
    /// The renderer's timeline (the values `gone` is called with are its).
    pub fn set_timeline(&mut self, timeline: vk::Semaphore) {
        self.timeline = timeline;
    }

    /// The heap the images' views are written to.
    pub fn set_heap(&mut self, heap: std::sync::Arc<crate::heap::Heap>) {
        self.heap = Some(heap);
    }

    /// The renderer submitted work up to timeline value `value`.
    pub fn set_submitted(&mut self, value: u64) {
        self.submitted = value;
    }

    /// The title created texture `id` (`info`, from level `base`): its image is made when
    /// something first names it (a view, a copy), not now. The title creates resource objects
    /// over its whole streaming pool; made and filled at creation, the textures nothing ever
    /// named held most of the card (xr58: 10.6 GB of copies with 229 MB of placed textures).
    /// The old renderer made a texture when a slot or a copy named it (`ensure_image_or`).
    pub fn declare(&mut self, id: u64, info: TextureInfo, base: u32) {
        if let Some(old) = self.by_id.remove(&id) {
            // The id was made again without a GONE between: the old image ends as if let go
            // (the submission being built may name it).
            self.stats.remade += 1;
            self.end(id, old, self.submitted + 1);
        }
        self.waiting.insert(id, (info, base));
        self.stats.declared_waiting = self.waiting.len() as u64;
    }

    /// Texture `id` is named: its image made now if it was only declared. True when the image
    /// exists. The owner takes the ids made here (`take_named`) before its next submission.
    pub fn ensure(&mut self, g: &Gpu, id: u64) -> bool {
        if self.by_id.contains_key(&id) {
            return true;
        }
        let made = self.make_declared(g, id);
        if made {
            self.stats.made_when_named += 1;
        }
        made
    }

    /// Declared texture `id` made now; the owner told (`named`) once it is. False when it is
    /// not declared, failed, or was put off again for want of room (declared still).
    fn make_declared(&mut self, g: &Gpu, id: u64) -> bool {
        let Some((info, base)) = self.waiting.remove(&id) else { return false };
        self.stats.declared_waiting = self.waiting.len() as u64;
        match self.make_from(g, id, info, base) {
            Ok(()) if !self.by_id.contains_key(&id) => false,
            Ok(()) => {
                self.put_off.remove(&id);
                self.stats.put_off_now = self.put_off.len() as u64;
                self.named.push(id);
                true
            }
            Err(e) => {
                self.stats.named_failed += 1;
                self.named_errors.push(e);
                false
            }
        }
    }

    /// Whether texture `id` is declared and not made.
    pub fn waits(&self, id: u64) -> bool {
        self.waiting.contains_key(&id)
    }

    /// The textures made when named since the last call, and the errors of those that failed.
    pub fn take_named(&mut self) -> (Vec<u64>, Vec<String>) {
        (std::mem::take(&mut self.named), std::mem::take(&mut self.named_errors))
    }

    /// The other images over the same card allocation as image `id` (pooled targets over the same
    /// ordered pages, M20): what `id` writes is theirs too.
    pub fn sharing(&self, id: u64) -> Vec<u64> {
        match self.by_id.get(&id).map(|i| i.mem) {
            Some(Mem::Pooled(h)) => self.pool.co_holders(h).filter(|&o| o != id).collect(),
            _ => Vec::new(),
        }
    }

    /// A target's memory from the card pool (cardpool.rs, M20): `None` when it is not pooled
    /// (memory of its own follows), `Some(None)` when it is but there is no room now (put off),
    /// `Some(Some(..))` the memory to bind and the offset. Colour targets and 16-bit depth are
    /// pooled, keyed by the ordered list of the physical pages their title range shows; 32-bit
    /// depth keeps memory of its own (pooled it loses about 15% of its depth speed,
    /// xr-target-probe 0b79de5: dedicated memory itself matters), counted.
    #[allow(clippy::too_many_arguments)]
    fn pool_place(&mut self, g: &Gpu, id: u64, info: &TextureInfo, req: &vk::MemoryRequirements, ty: u32, format: vk::Format, depth: bool) -> Option<Option<(Mem, vk::DeviceMemory, u64)>> {
        use crate::cardpool::{Placed, PAGE};
        let address = info.address.filter(|&a| a != 0)?;
        let title = info.tiled_bytes?;
        if address % PAGE != 0 {
            let n = &mut self.stats.pool_not_keyed[0];
            *n = (n.0 + 1, n.1 + req.size);
            return None;
        }
        let Some(list) = page_list(address, title) else {
            let n = &mut self.stats.pool_not_keyed[1];
            *n = (n.0 + 1, n.1 + req.size);
            return None;
        };
        if depth && format != vk::Format::D16_UNORM {
            self.stats.depth_dedicated = (self.stats.depth_dedicated.0 + 1, self.stats.depth_dedicated.1 + req.size);
            if self.pool.meets(&list) {
                self.stats.depth_over_pool = (self.stats.depth_over_pool.0 + 1, self.stats.depth_over_pool.1 + req.size);
            }
            return None;
        }
        // Whether a holder still shows the pages it bound (a remap since moved it): an ended
        // holder's memory is free to share (its last use comes first in submission order).
        let by_id = &self.by_id;
        let still = |h: u64, list: &[crate::cardpool::Page]| {
            let Some(a) = by_id.get(&h).and_then(|i| i.info.address) else { return true };
            page_list(a, list.len() as u64 * PAGE).is_some_and(|l| l == list)
        };
        let kind = match list.first() {
            Some(umem::ledger::Backing::Pool(_)) => 0,
            Some(umem::ledger::Backing::Section(..)) => 1,
            _ => 2,
        };
        let k = &mut self.stats.pool_kind[kind];
        *k = (k.0 + 1, k.1 + req.size);
        if let umem::inplace::InPlace::Memory(_, offset, remaining, t) = g.mem.in_place(address as usize, req.size) {
            if offset % req.alignment.max(1) == 0 && remaining >= req.size && req.memory_type_bits & (1 << t) != 0 && g.memory_type_flags(t).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                self.stats.in_place_possible = (self.stats.in_place_possible.0 + 1, self.stats.in_place_possible.1 + req.size);
            }
        }
        let placed = self.pool.place(id, &list, req.size, req.memory_type_bits, still);
        let got = match placed {
            Placed::Shared { memory, holder } => {
                // Over bytes another image binds: its first use after that image's work.
                self.reused = true;
                self.reuse_upto = Some(self.reuse_upto.unwrap_or(0).max(self.submitted));
                Some((Mem::Pooled(holder), self.pool_mem[&memory].0, 0))
            }
            Placed::New { size } => {
                if !self.make_room(g, size, ty) || self.device_full > 0 {
                    return Some(None);
                }
                let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
                match umem::budget::allocate_memory(&g.dev, &ai, umem::budget::Account::TextureCopy) {
                    Ok(m) => {
                        use ash::vk::Handle;
                        let holder = self.pool.made(id, &list, size, ty, m.as_raw());
                        self.pool_mem.insert(m.as_raw(), (m, ty));
                        Some((Mem::Pooled(holder), m, 0))
                    }
                    Err(_) => {
                        self.stats.device_refused += 1;
                        self.device_full = DEVICE_FULL_ROUNDS;
                        return Some(None);
                    }
                }
            }
        };
        self.stats.pool = self.pool.stats;
        self.stats.pool_held = self.pool.held();
        Some(got)
    }

    /// Whether the budget holds `bytes` more of memory type `ty` (no budget: yes).
    fn fits(g: &Gpu, bytes: u64, ty: u32) -> bool {
        umem::budget::for_device(g.dev.handle()).is_none_or(|b| b.fits_type(bytes, ty))
    }

    /// At the card's limit: `bytes` of memory type `ty` are about to be allocated and the budget
    /// does not hold them. The memory of the images that ended and that the GPU already passed
    /// comes back now (the timeline's value is read, never waited for). True when the budget
    /// holds them after it.
    fn make_room(&mut self, g: &Gpu, bytes: u64, ty: u32) -> bool {
        if Self::fits(g, bytes, ty) {
            return true;
        }
        if self.timeline != vk::Semaphore::null() {
            // SAFETY: a query of the renderer's live timeline.
            let done = unsafe { g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
            self.reclaim_done(g, done.min(self.submitted));
        }
        Self::fits(g, bytes, ty)
    }

    /// At the card's limit with the blocks full: the block ranges of memory type `ty` that ended
    /// images hold and that only submitted work may still read go back to their blocks now; the
    /// images themselves (and their views) stay until that work is done. What is made in those
    /// ranges is first used after all submitted work (`take_reused`: the setup's barrier from
    /// every earlier command; one queue, so submission order). Every descriptor that still shows
    /// such an image reads null from now on (`reuse_ranges`): work submitted later never reads
    /// an image whose memory another image holds, or whose block went back to the device
    /// (`sweep`, once the work submitted so far is done; xr98's device loss). True when some came
    /// back.
    fn reuse_retiring(&mut self, ty: u32) -> bool {
        let (heap, stats, unshown, unshown_inline) = (&self.heap, &mut self.stats, &mut self.unshown, &mut self.unshown_inline);
        let cut = |x: &Gone| heap.as_deref().is_some_and(|h| cut_slots(x, |slot, views| h.null_if_shows(slot, views), stats, unshown, unshown_inline));
        let back = reuse_ranges(&mut self.retiring, &mut self.blocks, self.submitted, ty, cut);
        if back > 0 {
            self.reused = true;
            self.reuse_upto = Some(self.submitted);
            self.stats.reused_early = (self.stats.reused_early.0 + 1, self.stats.reused_early.1 + back);
        }
        back > 0
    }

    /// Whether images were made since the last call in memory submitted work may still read: the
    /// owner orders their first use after every earlier command.
    pub fn take_reused(&mut self) -> bool {
        std::mem::take(&mut self.reused)
    }

    /// Texture `id` cannot be made for want of room now (`bytes` of it; `in_blocks`: a
    /// refillable texture of the shared blocks, which room inside them serves): kept declared,
    /// made at a later submission once memory came back (`retry_put_off`), or when named
    /// before. The room it needs is asked of the reclaimer at the next submission
    /// (`take_room_wanted`).
    fn put_off(&mut self, id: u64, info: TextureInfo, base: u32, bytes: u64, in_blocks: bool) {
        self.stats.put_off_tries += 1;
        if !self.put_off.contains_key(&id) {
            self.stats.put_off += 1;
            self.put_off.insert(id, PutOff { at: self.submitted + 1, told: false, room: None });
        }
        self.stats.put_off_now = self.put_off.len() as u64;
        let ask = if in_blocks { Want { budget: 0, holes: bytes, largest: bytes } } else { Want { budget: bytes, holes: 0, largest: 0 } };
        self.room_wanted = self.room_wanted.and(ask);
        self.waiting.insert(id, (info, base));
        self.stats.declared_waiting = self.waiting.len() as u64;
        self.put_off_epoch = self.room_epoch;
    }

    /// The room the textures put off since the last call need: the reclaimer's to make.
    pub fn take_room_wanted(&mut self) -> Want {
        std::mem::take(&mut self.room_wanted)
    }

    /// The reclaimer could not plan for `w` now (the room of its last plan is still on its way):
    /// asked again at the next submission, never dropped.
    pub fn want_again(&mut self, w: Want) {
        self.room_wanted = self.room_wanted.and(w);
    }

    /// The reclaimer let room go for the textures put off so far; it comes back once the GPU
    /// passed timeline value `until`. A texture still put off then is said aloud (`tell_stuck`).
    pub fn room_planned(&mut self, until: u64) {
        for p in self.put_off.values_mut() {
            if p.room.is_none() {
                p.room = Some(until);
            }
        }
    }

    /// Texture `id` was named by the submission being built (a view written, a record naming it
    /// recorded or found live by the census): it is not let go before the reclaimer's floor
    /// passes this value (`drain_plan`).
    #[inline]
    pub fn touch(&mut self, id: u64) {
        if let Some(i) = self.by_id.get_mut(&id) {
            i.named_at = self.submitted + 1;
        }
    }

    /// The textures put off for want of room, made now where memory came back since they were
    /// (each submission; nothing is tried while none did). The owner takes those made
    /// (`take_named`) and adopts them before its submission.
    pub fn retry_put_off(&mut self, g: &Gpu) {
        if self.put_off.is_empty() {
            return;
        }
        if self.timeline != vk::Semaphore::null() {
            // SAFETY: a query of the renderer's live timeline.
            let done = unsafe { g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
            self.completed(g, done.min(self.submitted));
        }
        if self.room_epoch != self.put_off_epoch {
            let ids: Vec<u64> = self.put_off.keys().copied().collect();
            for id in ids {
                if self.make_declared(g, id) {
                    self.stats.put_off_made += 1;
                }
            }
        }
        self.stats.put_off_now = self.put_off.len() as u64;
        // Still put off once the GPU passed the submission its room was let go behind: the room
        // came back and was not enough. The texture reads null meanwhile (black or flat
        // surfaces): a visible defect, said aloud once each.
        let done = if self.timeline != vk::Semaphore::null() {
            // SAFETY: a query of the renderer's live timeline.
            unsafe { g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0)
        } else {
            self.submitted
        };
        self.tell_stuck(done);
    }

    /// The textures still put off once the GPU (at `done`) passed the submission the room let
    /// go for them retires behind (`room_planned`): said aloud once each (rule 32), counted
    /// (`put_off_stuck`). One whose room is not planned yet waits for its plan (the reclaimer
    /// plans one at a time; a plan short of the ask is said aloud there, `room_short`).
    fn tell_stuck(&mut self, done: u64) {
        let mut stuck = 0;
        for (id, p) in self.put_off.iter_mut() {
            if !p.told && p.room.is_some_and(|r| done > r.max(p.at)) {
                p.told = true;
                stuck += 1;
                let (id, at) = (*id, p.at);
                umem::loud::invariant("xuma-render: a texture stays put off past the submission that let its room go (it reads null)", || format!("texture {id:#x}, put off at {at}, the GPU at {done}"));
            }
        }
        self.stats.put_off_stuck += stuck;
    }

    #[inline]
    pub fn get(&self, id: u64) -> Option<&Image> {
        self.by_id.get(&id)
    }

    /// Makes the image of texture `id`.
    pub fn make(&mut self, g: &Gpu, id: u64, info: TextureInfo) -> Result<(), String> {
        self.make_from(g, id, info, 0)
    }

    /// Makes the image of texture `id` from the title's level `base` on: its level 0 is the
    /// title's level `base`, its extent that level's, and it has the levels from there down
    /// (`Image::base`; views and fills name the title's levels and are moved by it). For a
    /// streamed texture whose memory holds only its smaller levels (frame `TextureInfo::base_level`).
    pub fn make_from(&mut self, g: &Gpu, id: u64, info: TextureInfo, base: u32) -> Result<(), String> {
        if base >= info.mips.max(1) || (base > 0 && (info.dimensions != 2 || info.layers != 1)) {
            return Err(format!("an image from level {base} of a texture of {} levels, {} layers, {} dimensions", info.mips, info.layers, info.dimensions));
        }
        // A placed texture the title holds from a level on is a streamed texture: one sparse
        // resident image of its whole chain, its levels bound as the title names them (M7,
        // `grow`). Where the device cannot (format, shape, memory), the held image (counted).
        if streamed_kind(&info, base) {
            match self.make_streamed(g, id, info.clone(), base) {
                Ok(()) => return Ok(()),
                Err(_) => self.stats.streamed_held += 1,
            }
        }
        // A resource the title makes depth-stencil takes a depth format for its (often typeless)
        // DXGI format; the others the table's.
        let (format, depth) = match depth_format(info.format).filter(|_| info.desc.flags & ALLOW_DEPTH_STENCIL != 0) {
            Some(f) => (f, true),
            None => {
                let Some(map) = info.vk.filter(|m| m.vk != 0) else {
                    self.stats.refused_format += 1;
                    return Err(format!("DXGI format {} has no Vulkan format", info.format));
                };
                (vk::Format::from_raw(map.vk as i32), map.depth)
            }
        };
        // The alpha-only format is its own format where the device has it (as a target it writes
        // alpha); elsewhere it is a red image read through a mapping (`format_mapping`).
        let alpha8 = alpha8_native(g);
        let format = if info.format == DXGI_A8_UNORM && alpha8 { vk::Format::A8_UNORM_KHR } else { format };
        let stencil = has_stencil(format);
        let flags = info.desc.flags;
        let (ty, extent, layers) = match info.dimensions {
            1 => (vk::ImageType::TYPE_1D, vk::Extent3D { width: info.width, height: 1, depth: 1 }, info.layers),
            2 => (vk::ImageType::TYPE_2D, vk::Extent3D { width: (info.width >> base).max(1), height: (info.height >> base).max(1), depth: 1 }, info.layers),
            _ => (vk::ImageType::TYPE_3D, vk::Extent3D { width: info.width, height: info.height, depth: info.depth }, 1),
        };
        type U = vk::ImageUsageFlags;
        let mut usage = U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST;
        let mut create = vk::ImageCreateFlags::empty();
        if depth {
            usage |= U::DEPTH_STENCIL_ATTACHMENT;
        } else {
            // Typed views of another format of the same size (typeless resources, UNORM/SRGB pairs),
            // and storage views of formats the base format does not take as storage.
            create |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            if flags & ALLOW_RENDER_TARGET != 0 {
                usage |= U::COLOR_ATTACHMENT;
            }
            if flags & ALLOW_UNORDERED_ACCESS != 0 {
                usage |= U::STORAGE;
            }
        }
        if flags & ALLOW_DEPTH_STENCIL != 0 && !depth {
            return Err(format!("a depth-stencil resource of colour format {}", info.format));
        }
        if cube_compatible(ty, extent, layers, info.samples) {
            create |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if ty == vk::ImageType::TYPE_3D && !depth {
            create |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        let samples = vk::SampleCountFlags::from_raw(info.samples.max(1));
        // The device must be able to make it so (VUID-VkImageCreateInfo-imageCreateMaxMipLevels-02251,
        // -extent-02252..02254, -mipLevels-02255, -arrayLayers-02256, -samples-02258): an image it
        // cannot make is refused, said, never made in another form.
        let props = *self.support.entry((format.as_raw(), ty.as_raw(), usage.as_raw(), create.as_raw())).or_insert_with(|| {
            // SAFETY: a query on the live physical device.
            unsafe { g.instance.get_physical_device_image_format_properties(g.pdev, format, ty, vk::ImageTiling::OPTIMAL, usage, create) }.ok()
        });
        if let Err(why) = image_fits(props.as_ref(), extent, info.mips.max(1) - base, layers.max(1), samples) {
            self.stats.refused_unsupported += 1;
            let what = format!("image {}x{}x{} {format:?} {ty:?} usage {usage:?} flags {create:?}: {why}", extent.width, extent.height, extent.depth);
            umem::loud::fail("xuma-render: an image the device cannot make (not made)", || what.clone());
            return Err(what);
        }
        // The formats it may be viewed in (its cast family): listed, the driver keeps its colour
        // compression for them (xr-target-probe 574bf3a: a mutable image with no list loses it).
        let listed = if create.contains(vk::ImageCreateFlags::MUTABLE_FORMAT) {
            let mut l = view_formats(info.format, format);
            if flags & (ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS) != 0 {
                l.extend(reinterpreted_formats(info.format));
            }
            l
        } else {
            Vec::new()
        };
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&listed);
        let ci = vk::ImageCreateInfo::default()
            .flags(create)
            .image_type(ty)
            .format(format)
            .extent(extent)
            .mip_levels(info.mips.max(1) - base)
            .array_layers(layers.max(1))
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut list);
        // SAFETY: object creation on a live device; the image is destroyed on any failure after.
        unsafe {
            let t0 = std::time::Instant::now();
            let image = g.dev.create_image(&ci, None).map_err(|e| format!("image {}x{}x{} fmt {format:?}: {e}", extent.width, extent.height, extent.depth))?;
            self.stats.create_us += t0.elapsed().as_micros() as u64;
            let t1 = std::time::Instant::now();
            let req = g.dev.get_image_memory_requirements(image);
            let ty_index = (0..32).find(|&i| req.memory_type_bits & (1 << i) != 0 && g.memory_type_flags(i).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
            let Some(ty_index) = ty_index else {
                g.dev.destroy_image(image, None);
                return Err("no device-local memory type for an image".into());
            };
            // Textures share blocks; render targets, depth and large images get their own
            // allocation (the driver's preference for attachments).
            let attachment = usage.intersects(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
            // Its blocks' class: an image made again from title memory, or one whose content
            // only the image holds (`Blocks`).
            let refill = !attachment && refillable_info(&info);
            // Never past the budget's limit and never a wait: a block with room; at the limit, the
            // memory of ended images the GPU passed, then block ranges of ended images only
            // submitted work may read (their first use ordered after it); a new block within the
            // limit; else the texture is put off to a later submission.
            let (mem, memory, offset) = if !attachment && req.size <= SHARED_MAX {
                let mut got = self.blocks.alloc_in(ty_index, refill, req.size, req.alignment);
                if got.is_none() && !self.make_room(g, BLOCK, ty_index) {
                    got = self.blocks.alloc_in(ty_index, refill, req.size, req.alignment);
                    if got.is_none() && self.reuse_retiring(ty_index) {
                        got = self.blocks.alloc_in(ty_index, refill, req.size, req.alignment);
                    }
                }
                if got.is_none() && self.device_full == 0 && Self::fits(g, BLOCK, ty_index) {
                    match self.blocks.alloc_new(g, ty_index, refill, req.size, req.alignment) {
                        Ok(x) => got = Some(x),
                        // The device refused what the budget held (its own count is the truth):
                        // no new block is asked of it until memory went back.
                        Err(_) => {
                            self.stats.device_refused += 1;
                            self.device_full = DEVICE_FULL_ROUNDS;
                        }
                    }
                }
                match got {
                    Some((b, memory, offset, (at, take))) => {
                        block_census(&mut self.stats, &self.blocks);
                        (Mem::Block(b, at, take), memory, offset)
                    }
                    None => {
                        g.dev.destroy_image(image, None);
                        // A refillable texture fits in room inside its class's blocks; the
                        // others need a new block.
                        let (bytes, in_blocks) = if refill { (req.size, true) } else { (BLOCK, false) };
                        self.put_off(id, info, base, bytes, in_blocks);
                        return Ok(());
                    }
                }
            } else if let Some(placed) = self.pool_place(g, id, &info, &req, ty_index, format, depth) {
                match placed {
                    Some(x) => x,
                    None => {
                        g.dev.destroy_image(image, None);
                        self.put_off(id, info, base, req.size, false);
                        return Ok(());
                    }
                }
            } else {
                // Memory of its own: what the GPU passed comes back; past the limit, put off.
                let got = if self.make_room(g, req.size, ty_index) && self.device_full == 0 {
                    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
                    let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty_index).push_next(&mut dedicated);
                    match umem::budget::allocate_memory(&g.dev, &ai, umem::budget::Account::TextureCopy) {
                        Ok(m) => Some(m),
                        Err(_) => {
                            self.stats.device_refused += 1;
                            self.device_full = DEVICE_FULL_ROUNDS;
                            None
                        }
                    }
                } else {
                    None
                };
                match got {
                    Some(m) => (Mem::Own(m), m, 0),
                    None => {
                        g.dev.destroy_image(image, None);
                        self.put_off(id, info, base, req.size, false);
                        return Ok(());
                    }
                }
            };
            self.stats.memory_us += t1.elapsed().as_micros() as u64;
            let t2 = std::time::Instant::now();
            let bound = g.dev.bind_image_memory(image, memory, offset);
            self.stats.bind_us += t2.elapsed().as_micros() as u64;
            if let Err(e) = bound {
                g.dev.destroy_image(image, None);
                mem.release(g, &mut self.blocks);
                return Err(format!("bind image memory: {e}"));
            }
            let mips = info.mips.max(1) - base;
            let made = Image {
                image,
                mem,
                format,
                depth,
                stencil,
                ty,
                extent,
                mips,
                layers: layers.max(1),
                base,
                bytes: req.size,
                target: usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT),
                samples,
                info,
                fresh: true,
                views: Vec::new(),
                attachments: Vec::new(),
                shown_at: Default::default(),
                named_at: self.submitted + 1,
                twin: None,
                resident: None,
                listed,
            };
            census(&mut self.stats, &made, true);
            self.fresh.push(id);
            self.fresh_bytes += made.info.contents_bytes;
            if let Some(old) = self.by_id.insert(id, made) {
                // The id was made again without a GONE between: the old image ends as if let go.
                self.stats.remade += 1;
                self.end(id, old, self.submitted + 1);
            }
        }
        self.stats.made += 1;
        Ok(())
    }

    /// A streamed texture (2D, one layer, filled from title memory) as one sparse resident image
    /// of its whole chain (M7): the mip tail bound now, the levels from the title's `first` (the
    /// image's level = the title's: base 0) bound now, the others when first named ([`grow`]).
    /// `info` is the texture held from the title's level `base` (held.rs): what is filled,
    /// registered and guarded. `Err` when the device does not offer sparse residency for the
    /// format: the caller makes the held image instead (counted).
    pub fn make_streamed(&mut self, g: &Gpu, id: u64, info: TextureInfo, base: u32) -> Result<(), String> {
        type U = vk::ImageUsageFlags;
        let Some(map) = info.vk.filter(|m| m.vk != 0) else { return Err(format!("DXGI format {} has no Vulkan format", info.format)) };
        let format = vk::Format::from_raw(map.vk as i32);
        let full = info.mips.max(1);
        if info.dimensions != 2 || info.layers > 1 || info.samples > 1 || info.desc.flags & 7 != 0 || base >= full {
            return Err("not a streamed 2D texture".into());
        }
        let extent = vk::Extent3D { width: info.width, height: info.height, depth: 1 };
        let usage = U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST;
        let flags = vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY | vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        // SAFETY: queries on the live physical device.
        let shapes = unsafe { g.instance.get_physical_device_sparse_image_format_properties(g.pdev, format, vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1, usage, vk::ImageTiling::OPTIMAL) };
        let Some(shape) = shapes.iter().find(|p| p.aspect_mask.contains(vk::ImageAspectFlags::COLOR)) else { return Err(format!("{format:?}: no sparse residency")) };
        if shape.flags.contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE) {
            return Err(format!("{format:?}: a non-standard sparse block"));
        }
        let listed = view_formats(info.format, format);
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&listed);
        let ci = vk::ImageCreateInfo::default().flags(flags).image_type(vk::ImageType::TYPE_2D).format(format).extent(extent).mip_levels(full).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED).push_next(&mut list);
        // SAFETY: object creation on a live device; destroyed on any failure below.
        unsafe {
            let image = g.dev.create_image(&ci, None).map_err(|e| format!("sparse image {extent:?} {format:?}: {e}"))?;
            let req = g.dev.get_image_memory_requirements(image);
            let sparse = g.dev.get_image_sparse_memory_requirements(image);
            let Some(sr) = sparse.iter().find(|r| r.format_properties.aspect_mask.contains(vk::ImageAspectFlags::COLOR)).copied() else {
                g.dev.destroy_image(image, None);
                return Err("no sparse requirements".into());
            };
            let Some(ty) = (0..32).find(|&i| req.memory_type_bits & (1 << i) != 0 && g.memory_type_flags(i).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)) else {
                g.dev.destroy_image(image, None);
                return Err("no device-local memory type".into());
            };
            let tail_first = sr.image_mip_tail_first_lod.min(full);
            let mut tail = None;
            let mut opaque = Vec::new();
            if tail_first < full && sr.image_mip_tail_size > 0 {
                let Some((b, memory, offset, take)) = self.sparse_alloc(g, ty, sr.image_mip_tail_size, req.alignment) else {
                    g.dev.destroy_image(image, None);
                    return Err("no memory for the mip tail".into());
                };
                opaque.push(vk::SparseMemoryBind::default().resource_offset(sr.image_mip_tail_offset).size(sr.image_mip_tail_size).memory(memory).memory_offset(offset));
                tail = Some(Mem::Block(b, take.0, take.1));
            }
            let mut resident = Resident { from: tail_first, tail_first, granularity: sr.format_properties.image_granularity, levels: Vec::new() };
            let binds = match self.bind_levels(g, ty, req.alignment, extent, &mut resident, base.min(tail_first)) {
                Ok(b) => b,
                Err(e) => {
                    for (_, m) in resident.levels {
                        m.release(g, &mut self.blocks);
                    }
                    if let Some(t) = tail {
                        t.release(g, &mut self.blocks);
                    }
                    g.dev.destroy_image(image, None);
                    return Err(e);
                }
            };
            g.mem.bind_image_levels(image, &opaque, &binds.iter().map(|b| b.0).collect::<Vec<_>>());
            let bytes = sr.image_mip_tail_size + resident.levels.iter().map(|l| l.1.size()).sum::<u64>();
            let made = Image {
                image,
                mem: tail.unwrap_or(Mem::None),
                format,
                depth: false,
                stencil: false,
                ty: vk::ImageType::TYPE_2D,
                extent,
                mips: full,
                layers: 1,
                base: 0,
                bytes,
                target: false,
                samples: vk::SampleCountFlags::TYPE_1,
                info,
                fresh: true,
                views: Vec::new(),
                attachments: Vec::new(),
                shown_at: Default::default(),
                named_at: self.submitted + 1,
                twin: None,
                resident: Some(Box::new(resident)),
                listed: listed.clone(),
            };
            census(&mut self.stats, &made, true);
            self.stats.streamed = (self.stats.streamed.0 + 1, self.stats.streamed.1 + bytes);
            self.fresh.push(id);
            self.fresh_bytes += made.info.contents_bytes;
            if let Some(old) = self.by_id.insert(id, made) {
                self.stats.remade += 1;
                self.end(id, old, self.submitted + 1);
            }
        }
        self.stats.made += 1;
        Ok(())
    }

    /// Streamed texture `id` is named from the title's level `base` now: the levels from there
    /// that are not bound yet are bound (memory for those levels only; the others and the tail
    /// stay as they are), and `info` (held from `base`) becomes what it is filled and registered
    /// from. Returns the title bytes that hold the levels bound now, to fill and nothing else:
    /// the console lays a chain out smallest level first, so a texture held from a lower level
    /// takes a longer prefix of the same memory and the new levels are the bytes between the two
    /// prefixes' ends (frame `Layout::bytes_from`). `None` when `id` is not a streamed image,
    /// holds the level already, or there is no memory for the new levels (counted: the caller
    /// makes the texture again).
    pub fn grow(&mut self, g: &Gpu, id: u64, info: TextureInfo, base: u32) -> Option<(u64, u64)> {
        let img = self.by_id.get(&id)?;
        let r = img.resident.as_ref()?;
        if base >= r.from {
            return None;
        }
        let (Source::TitleMemory { address, tiled_bytes: was }, Source::TitleMemory { address: at, tiled_bytes: now }) = (img.info.source, info.source) else { return None };
        if at != address || now <= was {
            return None;
        }
        // SAFETY: a query of the image made above.
        let req = unsafe { g.dev.get_image_memory_requirements(img.image) };
        let ty = (0..32).find(|&i| req.memory_type_bits & (1 << i) != 0 && g.memory_type_flags(i).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))?;
        let (image, extent) = (img.image, img.extent);
        let mut resident = self.by_id.get_mut(&id)?.resident.take()?;
        let had = resident.from;
        let binds = self.bind_levels(g, ty, req.alignment, extent, &mut resident, base);
        let img = self.by_id.get_mut(&id)?;
        let ok = match binds {
            Ok(b) => {
                g.mem.bind_image_levels(image, &[], &b.iter().map(|x| x.0).collect::<Vec<_>>());
                img.bytes += b.iter().map(|x| x.1).sum::<u64>();
                true
            }
            Err(_) => false,
        };
        let from = resident.from;
        img.resident = Some(resident);
        if !ok {
            self.stats.streamed_refused += 1;
            return None;
        }
        img.info = info;
        if from < had {
            self.grown.push((id, image, from, had - from));
        }
        self.stats.streamed_levels += 1;
        Some((address + was, now - was))
    }

    /// Levels of streamed images bound since the last call: (image, first level, count), to move
    /// from `UNDEFINED` before anything fills or reads them.
    pub fn take_grown(&mut self) -> Vec<(vk::Image, u32, u32)> {
        let by_id = &self.by_id;
        let grown = std::mem::take(&mut self.grown).into_iter().map(|(id, image, from, n)| (id, image, (from, n)));
        still_live(grown, |id, image| by_id.get(&id).is_some_and(|i| i.image == image), &mut self.stats.stale_handles).into_iter().map(|(image, (from, n))| (image, from, n)).collect()
    }

    /// Whether texture `id` is a streamed image (M7): it grows instead of being made again.
    pub fn is_streamed(&self, id: u64) -> bool {
        self.by_id.get(&id).is_some_and(|i| i.resident.is_some())
    }

    /// Binds the levels of `r` from `from` up to what is bound (each its own memory), the most
    /// detailed first; the binds made, with their bytes. Nothing is bound on an error (the memory
    /// taken for it is given back).
    fn bind_levels(&mut self, g: &Gpu, ty: u32, align: u64, extent: vk::Extent3D, r: &mut Resident, from: u32) -> Result<Vec<(vk::SparseImageMemoryBind, u64)>, String> {
        let bound = (r.from < r.tail_first).then_some(r.from);
        let mut out = Vec::new();
        let mut taken: Vec<(u32, Mem)> = Vec::new();
        for mip in levels_to_bind(from, bound, r.tail_first) {
            let size = level_blocks_bytes(extent, mip, r.granularity);
            let Some((b, memory, offset, take)) = self.sparse_alloc(g, ty, size, align) else {
                for (_, m) in taken {
                    m.release(g, &mut self.blocks);
                }
                return Err(format!("no memory for level {mip} ({size} B)"));
            };
            let level = vk::Extent3D { width: (extent.width >> mip).max(1), height: (extent.height >> mip).max(1), depth: 1 };
            let sub = vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: mip, array_layer: 0 };
            out.push((vk::SparseImageMemoryBind::default().subresource(sub).offset(vk::Offset3D::default()).extent(level).memory(memory).memory_offset(offset), size));
            taken.push((mip, Mem::Block(b, take.0, take.1)));
        }
        r.levels.extend(taken);
        r.from = r.from.min(from.min(r.tail_first));
        Ok(out)
    }

    /// Memory for sparse binds from the shared blocks (made room for first at the limit).
    /// (As an image's: never past the limit, never a wait; `None` when there is no room now.)
    fn sparse_alloc(&mut self, g: &Gpu, ty: u32, size: u64, align: u64) -> Option<(usize, vk::DeviceMemory, u64, (u64, u64))> {
        if let Some(x) = self.blocks.alloc_in(ty, true, size, align) {
            return Some(x);
        }
        if !self.make_room(g, BLOCK, ty) {
            if let Some(x) = self.blocks.alloc_in(ty, true, size, align) {
                return Some(x);
            }
            if self.reuse_retiring(ty) {
                if let Some(x) = self.blocks.alloc_in(ty, true, size, align) {
                    return Some(x);
                }
            }
            return None;
        }
        if self.device_full > 0 {
            return None;
        }
        self.blocks.alloc_new(g, ty, true, size, align).inspect_err(|_| {
            self.stats.device_refused += 1;
            self.device_full = DEVICE_FULL_ROUNDS;
        }).ok()
    }

    /// The id of the image with Vulkan handle `image`.
    pub fn id_of(&self, image: vk::Image) -> Option<u64> {
        self.by_id.iter().find(|(_, i)| i.image == image).map(|(&id, _)| id)
    }

    /// The images made since the last call, for their move to `GENERAL` (whole image) and their
    /// first fill: (id, image, aspects). At most those whose fills stage `limit` bytes of title
    /// memory together (one more than fit: at least one is handed out); the rest wait for the
    /// next call. (A list of the fresh ones: every image was looked at at every Execute, and
    /// each fresh one then found again by its handle among all of them.)
    pub fn take_new(&mut self, limit: u64, out: &mut Vec<(u64, vk::Image, vk::ImageAspectFlags)>) {
        let mut staged = 0;
        let mut taken = 0;
        for &id in &self.fresh {
            if staged >= limit {
                break;
            }
            taken += 1;
            // (An image that ended, or was made again, since: its later entry stands for it.)
            let Some(img) = self.by_id.get_mut(&id).filter(|i| i.fresh) else { continue };
            img.fresh = false;
            if idle_kind(img) && img.views.is_empty() {
                self.idle.insert(id, img.bytes);
            }
            staged += img.info.contents_bytes;
            out.push((id, img.image, aspect_all(img)));
        }
        self.fresh.drain(..taken);
        self.fresh_bytes = self.fresh_bytes.saturating_sub(staged);
        if self.fresh.is_empty() {
            self.fresh_bytes = 0;
        }
    }

    /// Bytes of title memory the fills of the images not yet taken will stage.
    pub fn fresh_bytes(&self) -> u64 {
        self.fresh_bytes
    }

    /// The view of image `id` that view words `d` describe (`srv`: a shader resource view, else an
    /// unordered access view; `None`: the resource's own format and whole range), made once.
    pub fn view(&mut self, g: &Gpu, id: u64, srv: bool, d: Option<&[u32; 10]>) -> Option<TexView> {
        // A view names the texture: made now if it was only declared.
        if !self.ensure(g, id) {
            return None;
        }
        let min_lod_ext = *self.min_lod_ext.get_or_insert_with(|| g.mem.has_min_lod());
        let img = self.by_id.get_mut(&id)?;
        let Some(key) = view_key(img, srv, d, min_lod_ext, &mut self.stats) else {
            self.stats.refused_view += 1;
            return None;
        };
        if key.null {
            self.stats.min_lod_null += 1;
            return Some(TexView::Null);
        }
        // Every unordered view of a depth texture is a view of a colour twin (no storage depth).
        if twin_routed(img.depth, &key) {
            return self.twin_view(g, id, key, d).map(TexView::View);
        }
        if let Some(&(_, v)) = img.views.iter().find(|(k, _)| *k == key) {
            return Some(TexView::View(v));
        }
        // A view format outside the image's list: rule 32 (the cast family holds every format the
        // API lets the title view it in).
        if !img.listed.is_empty() && !img.listed.contains(&key.format) {
            self.stats.refused_view += 1;
            umem::loud::fail("xuma-render: a view format outside the image's cast family (not made)", || format!("texture {id:#x} {key:?}, listed {:?}", img.listed));
            return None;
        }
        let mut lod = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(key.min_lod as f32 / 256.0);
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(if key.storage { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::SAMPLED });
        let ci = vk::ImageViewCreateInfo::default()
            .image(img.image)
            .view_type(key.ty)
            .format(key.format)
            .components(components(key.mapping))
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: key.aspect, base_mip_level: key.base_mip, level_count: key.mips, base_array_layer: key.base_layer, layer_count: key.layers })
            .push_next(&mut usage);
        let ci = if key.min_lod != 0 { ci.push_next(&mut lod) } else { ci };
        // SAFETY: object creation on a live device; the image is alive.
        let v = match unsafe { g.dev.create_image_view(&ci, None) } {
            Ok(v) => v,
            Err(e) => {
                self.stats.refused_view += 1;
                umem::loud::fail("xuma-render: an image view the device refused (its descriptor is not written)", || format!("texture {id:#x} {key:?}: {e}"));
                return None;
            }
        };
        if img.views.is_empty() && !img.target && !img.depth {
            self.stats.unviewed = (self.stats.unviewed.0.saturating_sub(1), self.stats.unviewed.1.saturating_sub(img.bytes));
        }
        img.views.push((key, v));
        self.view_owner.insert(ash::vk::Handle::as_raw(v), id);
        self.stats.views += 1;
        Some(TexView::View(v))
    }

    /// An unordered view of depth texture `id` (`key`: its plane by aspect, levels and layers):
    /// the same view of that plane's colour twin, in the view's format where it is one of the
    /// plane's size (twin.rs). Made once; the twins are made with the first such view. A view
    /// that cannot be given a twin is refused aloud (rule 32), never made over the depth image
    /// (which has no storage usage: the writes went nowhere, the lighting tiles of xr77).
    fn twin_view(&mut self, g: &Gpu, id: u64, key: ViewKey, d: Option<&[u32; 10]>) -> Option<vk::ImageView> {
        let refuse = |stats: &mut ImageStats, why: String| {
            stats.twins_refused += 1;
            umem::loud::fail("xuma-render: an unordered view of a depth texture without a colour twin (its writes would be lost)", || why);
            None
        };
        if self.by_id.get(&id).is_some_and(|i| i.twin.is_none()) {
            if let Err(e) = self.make_twin(g, id) {
                return refuse(&mut self.stats, format!("texture {id:#x}: {e}"));
            }
        }
        let img = self.by_id.get_mut(&id)?;
        let plane = usize::from(key.aspect == vk::ImageAspectFlags::STENCIL);
        let twin = img.twin.as_ref().expect("made above");
        let Some(p) = twin.public.planes.get(plane) else {
            return refuse(&mut self.stats, format!("texture {id:#x} {:?}: no plane {plane}", img.format));
        };
        let (texel, plane_image, plane_format) = (crate::twin::plane_format(img.format, plane as u32).map_or(0, |x| x.1), p.image, p.format);
        // The view's own format where it has the plane's texel size (R16_UINT of a 16-bit plane).
        let format = match d.map_or(0, |d| d[0]) {
            0 => plane_format,
            dxgi => match (frame::vkformat::vk_format(dxgi).filter(|m| m.vk != 0 && !m.depth), frame::tiling::format(dxgi)) {
                (Some(m), Some(f)) if u64::from(f.bytes) == texel && f.block <= 1 => vk::Format::from_raw(m.vk as i32),
                _ => plane_format,
            },
        };
        let tkey = ViewKey { format, aspect: vk::ImageAspectFlags::COLOR, ..key };
        if let Some(&(_, v)) = img.views.iter().find(|(k, _)| *k == tkey) {
            return Some(v);
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
        let ci = vk::ImageViewCreateInfo::default()
            .image(plane_image)
            .view_type(key.ty)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: key.base_mip, level_count: key.mips, base_array_layer: key.base_layer, layer_count: key.layers })
            .push_next(&mut usage);
        // SAFETY: object creation on a live device; the twin is alive with its depth image.
        match unsafe { g.dev.create_image_view(&ci, None) } {
            Ok(v) => {
                img.views.push((tkey, v));
                self.stats.views += 1;
                Some(v)
            }
            Err(e) => refuse(&mut self.stats, format!("texture {id:#x}: twin view {format:?}: {e}")),
        }
    }

    /// The colour twins of depth texture `id`'s planes, copied to and from them directly
    /// (VK_KHR_maintenance8; without it no twin is made: refused aloud by the caller).
    fn make_twin(&mut self, g: &Gpu, id: u64) -> Result<(), String> {
        if !umem::has_maintenance8() {
            return Err("the device has no VK_KHR_maintenance8 (depth/stencil <-> colour copies)".into());
        }
        let img = self.by_id.get(&id).ok_or("no image")?;
        let (fmt, extent, mips, layers, ty, depth_image) = (img.format, img.extent, img.mips, img.layers, img.ty, img.image);
        if img.samples != vk::SampleCountFlags::TYPE_1 {
            return Err("a multisampled depth texture".into());
        }
        // A 24-bit depth is a 32-bit float image here: its bits are not the title's.
        if matches!(img.info.format, 44..=47) {
            return Err(format!("DXGI {} (24-bit depth, made {fmt:?})", img.info.format));
        }
        let wanted: Vec<(vk::Format, u64, vk::ImageAspectFlags)> = (0..2).filter_map(|p| crate::twin::plane_format(fmt, p)).collect();
        if wanted.is_empty() {
            return Err(format!("no plane of {fmt:?} has a colour form"));
        }
        let mut planes: Vec<(vk::Image, vk::DeviceMemory)> = Vec::new();
        let mut public = Vec::new();
        let mut bytes = 0;
        let undo = |g: &Gpu, planes: &[(vk::Image, vk::DeviceMemory)]| {
            for &(i, m) in planes {
                // SAFETY: made here, never used.
                unsafe { g.dev.destroy_image(i, None) };
                umem::budget::free_memory(&g.dev, m);
            }
        };
        type U = vk::ImageUsageFlags;
        let usage = U::STORAGE | U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST;
        for &(format, _, aspect) in &wanted {
            let ci = vk::ImageCreateInfo::default()
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
                .image_type(ty)
                .format(format)
                .extent(extent)
                .mip_levels(mips)
                .array_layers(layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: object creation on a live device; undone on failure.
            let made = unsafe {
                let image = g.dev.create_image(&ci, None).map_err(|e| format!("twin {format:?}: {e}"))?;
                let req = g.dev.get_image_memory_requirements(image);
                let ty_index = (0..32).find(|&i| req.memory_type_bits & (1 << i) != 0 && g.memory_type_flags(i).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
                let got = ty_index.ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY).and_then(|t| {
                    let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(t).push_next(&mut dedicated);
                    umem::budget::allocate_memory(&g.dev, &ai, umem::budget::Account::TextureCopy)
                });
                match got.and_then(|m| g.dev.bind_image_memory(image, m, 0).map(|()| m).inspect_err(|_| umem::budget::free_memory(&g.dev, m))) {
                    Ok(m) => Ok((image, m, req.size)),
                    Err(e) => {
                        g.dev.destroy_image(image, None);
                        Err(format!("twin {format:?} memory: {e}"))
                    }
                }
            };
            let (image, mem, size) = match made {
                Ok(x) => x,
                Err(e) => {
                    undo(g, &planes);
                    return Err(e);
                }
            };
            planes.push((image, mem));
            bytes += size;
            let regions = crate::twin::regions(extent, mips, layers, aspect);
            public.push(crate::twin::TwinPlane { image, format, aspect, regions });
        }
        let public = crate::twin::Twin { depth: depth_image, mips, layers, planes: public };
        self.fresh_twins.extend(planes.iter().map(|p| (id, p.0)));
        self.made_twins.push(id);
        self.stats.twins = (self.stats.twins.0 + 1, self.stats.twins.1 + bytes);
        self.by_id.get_mut(&id).expect("looked up above").twin = Some(Box::new(TwinOwned { planes, bytes, public }));
        Ok(())
    }

    /// The twin images made since the last call (for their move to `GENERAL`, before any list
    /// uses them; those whose texture ended since are left out), the depth textures whose twins
    /// the lists are to be given, and those whose twins ended (to be taken from the lists).
    pub fn take_twins(&mut self) -> (Vec<vk::Image>, Vec<(u64, crate::twin::Twin)>, Vec<u64>) {
        let made = std::mem::take(&mut self.made_twins).into_iter().filter_map(|id| self.by_id.get(&id).and_then(|i| i.twin.as_ref()).map(|t| (id, t.public.clone()))).collect();
        let by_id = &self.by_id;
        let holds = |id: u64, image: vk::Image| by_id.get(&id).and_then(|i| i.twin.as_ref()).is_some_and(|t| t.planes.iter().any(|p| p.0 == image));
        let fresh = still_live(std::mem::take(&mut self.fresh_twins).into_iter().map(|(id, image)| (id, image, ())), holds, &mut self.stats.stale_handles).into_iter().map(|(image, ())| image).collect();
        (fresh, made, std::mem::take(&mut self.ended_twins))
    }

    /// A view of image `id` was written to descriptor slot `slot` (the heap's writer tells
    /// every such write): the image looks at that slot when it ends.
    #[inline]
    pub fn shown(&mut self, id: u64, slot: u32) {
        let now = self.submitted + 1;
        let (Some(img), Some(heap)) = (self.by_id.get_mut(&id), self.heap.as_ref()) else { return };
        self.idle.remove(id);
        img.named_at = now;
        let views = &img.views;
        img.shown_at.add(slot, |s| heap.shows(s).is_some_and(|v| views.iter().any(|x| x.1 == v)));
    }

    /// Attachment view `view` was made of image `id`: it is the image's from now on, destroyed
    /// with it. False when the image is not there (the view stays the caller's).
    pub fn attach(&mut self, id: u64, view: vk::ImageView) -> bool {
        let Some(img) = self.by_id.get_mut(&id) else { return false };
        img.attachments.push(view);
        self.stats.attachments += 1;
        true
    }

    /// The title let image `id` go; work up to timeline value `last_use` may still read it.
    pub fn gone(&mut self, id: u64, last_use: u64) {
        self.put_off.remove(&id);
        self.stats.put_off_now = self.put_off.len() as u64;
        if self.waiting.remove(&id).is_some() {
            self.stats.declared_waiting = self.waiting.len() as u64;
        }
        if let Some(img) = self.by_id.remove(&id) {
            self.end(id, img, last_use);
        }
        self.idle.remove(id);
    }

    /// Image `img` (out of the table already) ended; work up to `last_use` may use it.
    fn end(&mut self, id: u64, img: Image, last_use: u64) {
        census(&mut self.stats, &img, false);
        if img.fresh {
            self.fresh_bytes = self.fresh_bytes.saturating_sub(img.info.contents_bytes);
        }
        for v in &img.views {
            self.view_owner.remove(&ash::vk::Handle::as_raw(v.1));
        }
        let views = img.views.into_iter().map(|v| v.1).chain(img.attachments).collect();
        let more = img.resident.map(|r| r.levels.into_iter().map(|l| l.1).collect()).unwrap_or_default();
        if img.twin.is_some() {
            self.ended_twins.push(id);
        }
        self.retiring.push(last_use, Gone { image: img.image, mem: img.mem, more, views, shown_at: img.shown_at, twin: img.twin });
    }

    /// The view-table entry slots made null since the last call because the image they showed
    /// ended while the title kept the entry: their owner makes them again from what the view
    /// table says of them (the texture made again under its id), or leaves them waiting for it.
    pub fn take_unshown(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.unshown)
    }

    /// The reclaimer (renderer/room.rs): the memory of the images that ended and that the GPU
    /// already passed (`done`, the value the timeline reached) comes back now. Never a wait: what
    /// work in flight may still read comes back at a later call. True when some came back.
    pub fn reclaim_done(&mut self, g: &Gpu, done: u64) -> bool {
        let before = self.retiring.len();
        self.completed(g, done);
        self.retiring.len() < before
    }

    /// Texture copies of title memory that only a later naming would bring back: textures the
    /// title made as objects, that the GPU does not write, held whole (level 0 on), handed to a
    /// submission already, and that no descriptor shows now (none of the slots their views were
    /// written to still shows one). (id, bytes), largest first. Made again when named
    /// (`declare`, `ensure`): evicting one changes no picture, only its next use's fill.
    ///
    /// Kept as the slots change: a copy joins the set when a slot stops showing its last view
    /// (the heap's `take_left`) or when it is handed out unviewed, and leaves it when a view of it
    /// is written or it ends. The cost is that of the slots that changed, not of the images.
    pub fn unshown_copies(&mut self) -> Vec<(u64, u64)> {
        let Some(heap) = self.heap.as_ref() else { return Vec::new() };
        for raw in std::mem::take(&mut self.left) {
            let Some(&id) = self.view_owner.get(&raw) else { continue };
            let Some(i) = self.by_id.get(&id) else { continue };
            if !i.fresh && idle_kind(i) && !i.shown_at.slots().iter().any(|&s| heap.shows(s).is_some_and(|v| i.views.iter().any(|x| x.1 == v))) {
                self.idle.insert(id, i.bytes);
            }
        }
        self.idle.largest_first()
    }

    /// The reclaimer's plan (renderer/room.rs) for the room `want` asks: the images to let go.
    ///
    /// Two kinds of room (docs/xuma/audit/device-lost-xr98.md):
    /// * budget room comes only from blocks that empty (the budget counts blocks: a range let go
    ///   in a block that stays gives the device nothing; xr93/xr94);
    /// * a refillable texture put off needs a free range in a block of its class: room inside a
    ///   block that stays serves it. Asking whole blocks for it planned nothing in xr95-xr98
    ///   (33 blocks 97% full, each holding some named texture: 0 blocks drained in four runs,
    ///   up to 17,509 textures left reading null, then the card ran out: xr98).
    ///
    /// An image may go when it is made again, the same, when next named (`refillable`), is not
    /// waiting for its first fill, and nothing names it now:
    /// * a texture object's copy: no descriptor shows it (`unshown_copies`, kept as slots change);
    /// * any other (placed textures): not named since timeline value `floor` (the submission
    ///   being built when the latest census of every live view heap began: a texture the census
    ///   did not find and no record named since), and no view-table entry shows it (the title
    ///   keeps that descriptor and may copy it into a heap at any time: renderer/placed.rs
    ///   `placed_entry`);
    ///
    /// and the owner can end it now (`can_end(id, is a texture object)`: not filled again by the
    /// submission being built, a placed texture the placed table holds).
    ///
    /// The blocks are taken in the order of what stays in them (the fewest bytes kept first,
    /// then the longest unnamed): a block whose images may all go empties (budget room, and room
    /// for textures once it went back); for room inside blocks, every image that may go in a
    /// block is let go and the block counts its largest free range then. For budget room alone,
    /// one block that does not empty is drained per plan, the closest to empty, so that blocks
    /// empty over the plans without letting more go than a block. What is let go retires behind
    /// the submission being built (C4): the room comes back once the GPU passed it, never by a
    /// wait. `short`: the plan does not cover the ask (said aloud by the owner).
    pub fn drain_plan(&mut self, want: Want, floor: u64, can_end: impl Fn(u64, bool) -> bool) -> DrainPlan {
        if want.is_empty() {
            return DrainPlan::default();
        }
        let _ = self.unshown_copies();
        let n = self.blocks.blocks.len();
        // Per block: bytes taken, bytes of the images that may go, the newest naming of those,
        // whether one that stays is not refillable (pinned) or named.
        let (mut live, mut free, mut newest, mut pinned, mut named) = (vec![0u64; n], vec![0u64; n], vec![0u64; n], vec![false; n], vec![false; n]);
        let mut ids: Vec<Vec<u64>> = vec![Vec::new(); n];
        let mut ranges_of: Vec<Vec<(u64, u64)>> = vec![Vec::new(); n];
        let heap = self.heap.as_deref();
        let mut entry_shown = 0;
        for (&id, i) in &self.by_id {
            let ranges = std::iter::once(&i.mem).chain(i.resident.iter().flat_map(|r| r.levels.iter().map(|l| &l.1)));
            let kind_ok = refillable(i) && !i.fresh;
            let may_go = kind_ok
                && match i.info.key {
                    frame::texture::TexKey::Object(_) => i.base == 0 && self.idle.size_of.contains_key(&id) && can_end(id, true),
                    _ => {
                        let shown = i.named_at <= floor && heap.is_some_and(|h| shown_by_entry(h, i));
                        entry_shown += u64::from(shown);
                        i.named_at <= floor && !shown && can_end(id, false)
                    }
                };
            for m in ranges {
                let Mem::Block(b, at, take) = *m else { continue };
                live[b] += take;
                if may_go {
                    free[b] += take;
                    ranges_of[b].push((at, take));
                    if ids[b].last() != Some(&id) {
                        ids[b].push(id);
                    }
                    newest[b] = newest[b].max(i.named_at);
                } else if kind_ok {
                    named[b] = true;
                } else {
                    pinned[b] = true;
                }
            }
        }
        self.stats.drain_entry_shown = entry_shown;
        let mut order: Vec<usize> = Vec::new();
        let mut plan = DrainPlan::default();
        for b in 0..n {
            if self.blocks.blocks[b].is_none() || !self.blocks.refill_in[b] {
                continue;
            }
            if live[b] == 0 {
                // Only ended images' ranges: empty once the GPU passed them.
                if !self.blocks.last_of_kind(b) {
                    plan.blocks += BLOCK;
                    self.stats.drained_already += 1;
                }
            } else if free[b] == 0 {
                if pinned[b] {
                    self.stats.drain_pinned += 1;
                } else if named[b] {
                    self.stats.drain_named += 1;
                }
            } else {
                order.push(b);
            }
        }
        // What stays first, then the bytes to make again (the cheapest), then the longest unnamed.
        order.sort_unstable_by_key(|&b| (live[b] - free[b], free[b], newest[b], b));
        let covered = |p: &DrainPlan| p.blocks >= want.budget && p.blocks + p.holes >= want.holes;
        let mut partial_for_budget = false;
        let mut seen = std::collections::HashSet::new();
        for b in order {
            if covered(&plan) {
                break;
            }
            let empties = free[b] == live[b] && !self.blocks.last_of_kind(b);
            if empties {
                plan.blocks += BLOCK;
                self.stats.drained_blocks += 1;
            } else if plan.holes < want.holes || plan.blocks + plan.holes < want.holes {
                // Room inside the block: its largest free range once these images went.
                let largest = self.blocks.blocks[b].as_ref().map_or(0, |k| k.2.largest_with(&ranges_of[b]));
                if largest < want.largest {
                    // Too small a range for the largest texture put off: its images stay.
                    continue;
                }
                plan.holes += largest;
                self.stats.drained_partial += 1;
            } else if !partial_for_budget {
                // Budget room only: the block closest to empty drains on (it empties at a later
                // plan, once what stays in it is no longer named).
                partial_for_budget = true;
                self.stats.drained_partial += 1;
            } else {
                continue;
            }
            for &id in &ids[b] {
                if seen.insert(id) {
                    plan.bytes += self.by_id.get(&id).map_or(0, |i| i.bytes);
                    plan.ids.push(id);
                }
            }
        }
        plan.short = !covered(&plan);
        if plan.short {
            self.stats.room_short += 1;
        }
        self.stats.drained_images = (self.stats.drained_images.0 + plan.ids.len() as u64, self.stats.drained_images.1 + plan.bytes);
        plan
    }

    /// A slot stopped showing image view `raw` (the heap's writes return it): looked at by the
    /// reclaimer's next `unshown_copies`.
    #[inline]
    pub fn view_left(&mut self, raw: u64) {
        if self.view_owner.contains_key(&raw) {
            self.left.push(raw);
        }
    }

    /// The inline slots made null since the last call because the image they showed ended.
    pub fn take_unshown_inline(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.unshown_inline)
    }

    /// Images that ended and are not destroyed yet.
    pub fn retiring(&self) -> usize {
        self.retiring.len()
    }

    /// Destroys the images the GPU is done with (module note): `done` is a value the timeline
    /// reached, at most the last submitted (`set_submitted`).
    pub fn completed(&mut self, g: &Gpu, done: u64) {
        let blocks_before = self.stats.blocks;
        let mut own_freed = false;
        self.device_full = self.device_full.saturating_sub(1);
        let (heap, stats, unshown, unshown_inline) = (&self.heap, &mut self.stats, &mut self.unshown, &mut self.unshown_inline);
        let mut free = Vec::new();
        self.retiring.drain(
            done,
            self.submitted,
            // Its own work is done: the slots that still show it read null from here.
            |x| heap.as_deref().is_some_and(|h| cut_slots(x, |slot, views| h.null_if_shows(slot, views), stats, unshown, unshown_inline)),
            |x| free.push(x),
        );
        let freed_any = !free.is_empty();
        let stats = &mut self.stats;
        let blocks = &mut self.blocks;
        let (pool, pool_mem) = (&mut self.pool, &mut self.pool_mem);
        free.into_iter().for_each(|x| {
            // SAFETY: the GPU completed the last submission that may use it, and no descriptor
            // shows it since before the last submission still running (module note).
            unsafe {
                x.views.iter().for_each(|&v| g.dev.destroy_image_view(v, None));
                g.dev.destroy_image(x.image, None);
                if let Some(t) = x.twin {
                    for (image, mem) in t.planes {
                        g.dev.destroy_image(image, None);
                        umem::budget::free_memory(&g.dev, mem);
                    }
                    stats.twins = (stats.twins.0.saturating_sub(1), stats.twins.1.saturating_sub(t.bytes));
                }
            }
            own_freed |= matches!(x.mem, Mem::Own(_));
            if let Mem::Pooled(holder) = x.mem {
                if let Some(raw) = pool.release(holder) {
                    if let Some((m, _)) = pool_mem.remove(&raw) {
                        umem::budget::free_memory(&g.dev, m);
                        own_freed = true;
                    }
                }
            }
            x.mem.release(g, blocks);
            for m in x.more {
                m.release(g, blocks);
            }
            stats.destroyed += 1;
        });
        self.stats.pool = self.pool.stats;
        self.stats.pool_held = self.pool.held();
        block_census(&mut self.stats, &self.blocks);
        // Blocks left empty by ranges taken early, once the work that could read them is done.
        if self.reuse_upto.is_some_and(|v| done >= v) {
            self.reuse_upto = None;
            self.blocks.sweep(g);
            block_census(&mut self.stats, &self.blocks);
        }
        if freed_any {
            self.room_epoch += 1;
        }
        // Memory went back to the device: it may take an allocation again.
        if own_freed || self.stats.blocks < blocks_before {
            self.device_full = 0;
        }
    }
}

fn aspect_all(img: &Image) -> vk::ImageAspectFlags {
    match (img.depth, img.stencil) {
        (true, true) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        (true, false) if img.format == vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        (true, false) => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// `DXGI_FORMAT_A8_UNORM`.
const DXGI_A8_UNORM: u32 = 65;

/// The title's component mapping `mapping` of a view of DXGI format `dxgi`, with what the format
/// itself says of the channels it does not store, where the host's format does not say it:
/// * alpha-only (65) read from a red image (`alpha_native` false): red, green and blue are zero
///   and alpha is the stored channel;
/// * the formats without alpha (88, 92, 93: B8G8R8X8): alpha is one.
/// Each component of the title's mapping picks a source channel (0-3), zero (4) or one (5); the
/// source channels are replaced by what the format gives for them.
pub fn format_mapping(dxgi: u32, mapping: u32, alpha_native: bool) -> u32 {
    // What each source channel (R, G, B, A) reads: a component code.
    let source: [u32; 4] = match dxgi {
        DXGI_A8_UNORM if !alpha_native => [4, 4, 4, 0],
        88 | 92 | 93 => [0, 1, 2, 5],
        _ => return mapping,
    };
    let mut out = mapping & !0xfff;
    for i in 0..4 {
        let c = mapping >> (3 * i) & 7;
        let c = if c < 4 { source[c as usize] } else { c };
        out |= c << (3 * i);
    }
    out
}

/// The component swizzle of a `Shader4ComponentMapping`: three bits per component, 0-3 the
/// source R, G, B, A, 4 zero, 5 one.
pub fn components(mapping: u32) -> vk::ComponentMapping {
    let c = |i: u32| match mapping >> (3 * i) & 7 {
        0 => vk::ComponentSwizzle::R,
        1 => vk::ComponentSwizzle::G,
        2 => vk::ComponentSwizzle::B,
        3 => vk::ComponentSwizzle::A,
        4 => vk::ComponentSwizzle::ZERO,
        _ => vk::ComponentSwizzle::ONE,
    };
    vk::ComponentMapping { r: c(0), g: c(1), b: c(2), a: c(3) }
}

/// What a texture view is: a view made of the image, or the null view (a clamp past its levels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexView {
    View(vk::ImageView),
    Null,
}

/// Whether a view of an image is a view of its colour twin: every unordered view of a depth
/// image (Vulkan has no storage depth image; twin.rs).
fn twin_routed(depth: bool, key: &ViewKey) -> bool {
    depth && key.storage
}

/// Decodes a view of `img` from its description words.
fn view_key(img: &Image, srv: bool, d: Option<&[u32; 10]>, min_lod_ext: bool, stats: &mut ImageStats) -> Option<ViewKey> {
    use vk::ImageViewType as T;
    let all_mips = |first: u32, n: u32| -> (u32, u32) {
        let first = first.min(img.mips - 1);
        let rest = img.mips - first;
        (first, if n == 0 || n == u32::MAX { rest } else { n.min(rest) })
    };
    let all_layers = |first: u32, n: u32| -> (u32, u32) {
        let first = first.min(img.layers - 1);
        let rest = img.layers - first;
        (first, if n == 0 || n == u32::MAX { rest } else { n.min(rest) })
    };
    let whole_type = match (img.ty, img.layers) {
        (vk::ImageType::TYPE_1D, 1) => T::TYPE_1D,
        (vk::ImageType::TYPE_1D, _) => T::TYPE_1D_ARRAY,
        (vk::ImageType::TYPE_3D, _) => T::TYPE_3D,
        (_, 1) => T::TYPE_2D,
        _ => T::TYPE_2D_ARRAY,
    };
    let Some(d) = d else {
        let mapping = if srv { format_mapping(img.info.format, IDENTITY_MAPPING, img.format == vk::Format::A8_UNORM_KHR) } else { IDENTITY_MAPPING };
        // (A storage view of an sRGB image: its linear twin, desc::storage_format.)
        let format = if srv { img.format } else { crate::desc::storage_format(img.format) };
        return Some(ViewKey { storage: !srv, format, ty: whole_type, aspect: plane_aspect(img, 0), base_mip: 0, mips: if srv { img.mips } else { 1 }, base_layer: 0, layers: img.layers, mapping, min_lod: 0, null: false });
    };
    let dim = d[1];
    // The view names the title's levels; the image's level 0 is the title's level `img.base`. A
    // view that starts above what the image holds is refused (counted), never moved onto other
    // levels.
    let first_level = match (srv, dim) {
        (true, 2..=5 | 8..=10) => d[4],
        (false, 2..=5 | 8) => d[2],
        _ => 0,
    };
    if first_level < img.base {
        return None;
    }
    let all_mips = |first: u32, n: u32| all_mips(first - img.base, n);
    let (ty, (base_mip, mips), (base_layer, layers), plane, clamp, mapping) = if srv {
        let u = 4;
        match dim {
            2 => (T::TYPE_1D, all_mips(d[u], d[u + 1]), (0, 1), 0, d[u + 2], d[2]),
            3 => (T::TYPE_1D_ARRAY, all_mips(d[u], d[u + 1]), all_layers(d[u + 2], d[u + 3]), 0, d[u + 4], d[2]),
            4 => (T::TYPE_2D, all_mips(d[u], d[u + 1]), (0, 1), d[u + 2], d[u + 3], d[2]),
            5 => (T::TYPE_2D_ARRAY, all_mips(d[u], d[u + 1]), all_layers(d[u + 2], d[u + 3]), d[u + 4], d[u + 5], d[2]),
            6 => (T::TYPE_2D, (0, 1), (0, 1), 0, 0, d[2]),
            7 => (T::TYPE_2D_ARRAY, (0, 1), all_layers(d[u], d[u + 1]), 0, 0, d[2]),
            8 => (T::TYPE_3D, all_mips(d[u], d[u + 1]), (0, 1), 0, d[u + 2], d[2]),
            9 => (T::CUBE, all_mips(d[u], d[u + 1]), (0, 6), 0, d[u + 2], d[2]),
            10 => {
                let cubes = if d[u + 3] == 0 || d[u + 3] == u32::MAX { (img.layers - d[u + 2].min(img.layers)) / 6 } else { d[u + 3] };
                (T::CUBE_ARRAY, all_mips(d[u], d[u + 1]), (d[u + 2], 6 * cubes.max(1)), 0, d[u + 4], d[2])
            }
            _ => return None,
        }
    } else {
        let u = 2;
        match dim {
            2 => (T::TYPE_1D, ((d[u] - img.base).min(img.mips - 1), 1), (0, 1), 0, 0, IDENTITY_MAPPING),
            3 => (T::TYPE_1D_ARRAY, ((d[u] - img.base).min(img.mips - 1), 1), all_layers(d[u + 1], d[u + 2]), 0, 0, IDENTITY_MAPPING),
            4 => (T::TYPE_2D, ((d[u] - img.base).min(img.mips - 1), 1), (0, 1), d[u + 1], 0, IDENTITY_MAPPING),
            5 => (T::TYPE_2D_ARRAY, ((d[u] - img.base).min(img.mips - 1), 1), all_layers(d[u + 1], d[u + 2]), d[u + 3], 0, IDENTITY_MAPPING),
            6 => (T::TYPE_2D, (0, 1), (0, 1), 0, 0, IDENTITY_MAPPING),
            7 => (T::TYPE_2D_ARRAY, (0, 1), all_layers(d[u], d[u + 1]), 0, 0, IDENTITY_MAPPING),
            // A 3D UAV: its whole depth (a range of W slices is not a Vulkan view).
            8 => (T::TYPE_3D, ((d[u] - img.base).min(img.mips - 1), 1), (0, 1), 0, 0, IDENTITY_MAPPING),
            _ => return None,
        }
    };
    // A shader view's ResourceMinLODClamp (the old renderer's rule, desc::min_lod): above the
    // first level, the view's minimum LOD (or its first level rounded down without the
    // extension, counted as `min_lod_ignored`); past the last, the null view.
    let (mut base_mip, mut mips, mut min_lod, mut null) = (base_mip, mips, 0u32, false);
    if srv {
        match crate::desc::min_lod(clamp, img.base, base_mip, mips, min_lod_ext) {
            crate::desc::MinLod::Null => null = true,
            crate::desc::MinLod::Levels { first, count, min_lod: m } => {
                if (first, count) != (base_mip, mips) {
                    stats.min_lod_ignored += 1;
                }
                (base_mip, mips) = (first, count);
                min_lod = m.map_or(0, |v| (v * 256.0) as u32);
            }
        }
    }
    // A view type the image cannot take: a cube of a 2D image without six layers, an array view
    // of a 3D image.
    let ty = match (img.ty, ty) {
        (vk::ImageType::TYPE_3D, T::TYPE_3D) => ty,
        (vk::ImageType::TYPE_3D, _) => return None,
        (_, T::TYPE_3D) => return None,
        // (Only a square image is cube-compatible, `cube_compatible`; the API's cubes are square.)
        (_, T::CUBE | T::CUBE_ARRAY) if !cube_compatible(img.ty, img.extent, img.layers, img.samples.as_raw()) => return None,
        _ => ty,
    };
    let layers = if ty == T::TYPE_1D || ty == T::TYPE_2D || ty == T::TYPE_3D { 1 } else { layers };
    // A stencil view format of a depth image reads the stencil plane, in green, whatever its
    // plane field says (desc::stencil_read; vkback viewdesc).
    let stencil = srv && crate::desc::stencil_read(d[0], img.depth);
    let aspect = plane_aspect(img, if stencil { 1 } else { plane });
    let format = view_format(img, d[0], aspect)?;
    // What the view's format reads beyond its stored channels (alpha-only, no alpha).
    let dxgi = if d[0] != 0 { d[0] } else { img.info.format };
    // (A sampled view only: a storage view's texels are read and written as stored.)
    let mapping = if srv { format_mapping(dxgi, mapping, format == vk::Format::A8_UNORM_KHR) } else { mapping };
    let mapping = if stencil { crate::desc::stencil_mapping(mapping) } else { mapping };
    // No device stores to sRGB: a storage view is made in the linear twin (desc::storage_format).
    let format = if srv { format } else { crate::desc::storage_format(format) };
    Some(ViewKey { storage: !srv, format, ty, aspect, base_mip, mips, base_layer, layers, mapping, min_lod, null })
}

/// The aspect plane `plane` of the image is (depth-stencil formats: plane 1 the stencil).
fn plane_aspect(img: &Image, plane: u32) -> vk::ImageAspectFlags {
    if !img.depth {
        vk::ImageAspectFlags::COLOR
    } else if plane == 1 || img.format == vk::Format::S8_UINT {
        vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::DEPTH
    }
}

/// A view's format: the view's DXGI format where it has one of the image's size, the image's own
/// for a depth image (the depth or stencil aspect reads its own values).
/// The DXGI formats a resource of format `dxgi` may be viewed in: its cast family (the API's
/// typeless family; a format of no family, itself). Depth members are left out (a colour image).
pub fn cast_family(dxgi: u32) -> Vec<u32> {
    const FAMILIES: &[&[u32]] = &[
        &[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12, 13, 14], &[15, 16, 17, 18], &[23, 24, 25],
        &[27, 28, 29, 30, 31, 32], &[33, 34, 35, 36, 37, 38], &[39, 41, 42, 43], &[48, 49, 50, 51, 52],
        &[53, 54, 56, 57, 58, 59], &[60, 61, 62, 63, 64, 65], &[70, 71, 72], &[73, 74, 75], &[76, 77, 78],
        &[79, 80, 81], &[82, 83, 84], &[90, 87, 91], &[92, 88, 93], &[94, 95, 96], &[97, 98, 99],
    ];
    FAMILIES.iter().find(|f| f.contains(&dxgi)).map_or_else(|| vec![dxgi], |f| f.to_vec())
}

/// The Vulkan formats an image of `format` (DXGI `dxgi`) is listed viewable in: its cast family's
/// colour formats of its own size, the storage forms of those (sRGB storage views are linear),
/// and its own. An alpha-only image of its own format is viewed only so.
fn view_formats(dxgi: u32, format: vk::Format) -> Vec<vk::Format> {
    if format == vk::Format::A8_UNORM_KHR {
        return vec![format];
    }
    let mut out = vec![format];
    for f in cast_family(dxgi) {
        let Some(m) = frame::vkformat::vk_format(f).filter(|m| m.vk != 0 && !m.depth && !m.typeless) else { continue };
        for v in [vk::Format::from_raw(m.vk as i32), crate::desc::storage_format(vk::Format::from_raw(m.vk as i32))] {
            if !out.contains(&v) {
                out.push(v);
            }
        }
    }
    out
}

/// R9G9B9E5_SHAREDEXP: a format the API lets no GPU work write (no render target, no typed
/// unordered view). Its only producer is a shader storing the packed 32-bit words through the
/// raw word family below, read back by a view of the same memory in this format.
const DXGI_R9G9B9E5: u32 = 67;

/// The formats a texture the GPU writes is read in besides its cast family: those of its texel's
/// size no GPU work can write, when its family is the raw-word family of that size (R32: the
/// integer word a shader packs them in).
///
/// On the console a placed view names an address, its own format and the memory's layout; any
/// format of the texel's size reads the same bits there (the same tiling). The title packs
/// shared-exponent colour into R32_UINT texels with compute work and reads them through such a
/// view in R9G9B9E5 (xr87-xr89: 248-310 views over R32 textures, every one in that format). The
/// image is made mutable with a format list (to keep the driver's compression), so the format must
/// be in the list or the view cannot be made and reads null. The old renderer listed nothing (every
/// format of the size class allowed) and showed these textures.
fn reinterpreted_formats(dxgi: u32) -> Vec<vk::Format> {
    const DXGI_R32_UINT: u32 = 42;
    if !cast_family(dxgi).contains(&DXGI_R32_UINT) {
        return Vec::new();
    }
    frame::vkformat::vk_format(DXGI_R9G9B9E5).filter(|m| m.vk != 0).map(|m| vk::Format::from_raw(m.vk as i32)).into_iter().collect()
}

fn view_format(img: &Image, dxgi: u32, aspect: vk::ImageAspectFlags) -> Option<vk::Format> {
    if img.depth {
        // The aspect picks depth or stencil; the format stays the image's.
        let _ = aspect;
        return Some(img.format);
    }
    if dxgi == 0 {
        return Some(img.format);
    }
    // An alpha-only view: of an alpha-only image its own format; of an image of the 8-bit red
    // family (the API's typeless parent of alpha-only) a red view, read through `format_mapping`.
    if dxgi == DXGI_A8_UNORM {
        return Some(if img.format == vk::Format::A8_UNORM_KHR { img.format } else { vk::Format::R8_UNORM });
    }
    let m = frame::vkformat::vk_format(dxgi).filter(|m| m.vk != 0 && !m.depth)?;
    Some(vk::Format::from_raw(m.vk as i32))
}

#[cfg(test)]
mod tests {
    /// A handle queued for the next setup whose texture ended, or holds another image now, is left
    /// out and counted; the live ones keep their order and what goes with them.
    #[test]
    fn a_queued_handle_of_an_ended_image_is_left_out() {
        use ash::vk::Handle as _;
        let img = |n: u64| vk::Image::from_raw(n);
        let live: std::collections::HashMap<u64, vk::Image> = [(1, img(10)), (3, img(30))].into();
        let mut dropped = 0;
        let kept = super::still_live([(1, img(10), 'a'), (2, img(20), 'b'), (3, img(31), 'c'), (3, img(30), 'd')], |id, i| live.get(&id) == Some(&i), &mut dropped);
        assert_eq!(kept, [(img(10), 'a'), (img(30), 'd')]);
        assert_eq!(dropped, 2, "texture 2 ended; texture 3 was made again (another image)");
    }

    /// Every range taken from a block is counted where it is taken and given back, whoever
    /// takes it (a dense image, a sparse level, a mip tail: M19, the gauge ran low before), and
    /// the census says how full each block is.
    #[test]
    fn the_blocks_count_every_range_taken() {
        let mut b = super::Blocks::default();
        b.blocks.push(Some((ash::vk::DeviceMemory::null(), 0, crate::rt::FreeList::new(super::BLOCK))));
        b.used_in.push(0);
        b.refill_in.push(true);
        let (_, _, _, x) = b.alloc_in(0, true, 100 << 20, 4096).expect("room");
        let (_, _, _, y) = b.alloc_in(0, true, 8 << 20, 65536).expect("room");
        assert!(b.alloc_in(1, true, 4096, 1).is_none(), "another memory type");
        assert!(b.alloc_in(0, false, 4096, 1).is_none(), "another class");
        assert_eq!(b.census(), (1, 108 << 20, [0, 1, 0, 0], super::BLOCK - (108 << 20)));
        assert!(b.give_back(0, x.0, x.1));
        assert!(!umem::loud::with_strict_hook(|_| {}, || b.give_back(0, x.0, x.1)), "twice: refused, not counted");
        assert_eq!(b.census().1, 8 << 20);
        assert!(b.give_back(0, y.0, y.1));
        assert_eq!(b.census(), (1, 0, [1, 0, 0, 0], super::BLOCK));
    }

    /// The fullest block that fits takes a range, so that the emptier blocks drain.
    #[test]
    fn the_fullest_block_takes_a_range() {
        let mut b = super::Blocks::default();
        for used in [10u64 << 20, 100 << 20] {
            let mut list = crate::rt::FreeList::new(super::BLOCK);
            list.alloc_aligned(used, 1).expect("room");
            b.blocks.push(Some((ash::vk::DeviceMemory::null(), 0, list)));
            b.used_in.push(used);
            b.refill_in.push(true);
        }
        let (at, _, _, _) = b.alloc_in(0, true, 1 << 20, 4096).expect("room");
        assert_eq!(at, 1, "the fuller block");
        assert!(!b.last_of_kind(0) && !b.last_of_kind(1));
        b.refill_in[1] = false;
        assert!(b.last_of_kind(0) && b.last_of_kind(1), "one block of each class");
    }

    /// An ended image whose block range is reused before its own work is done (at the card's
    /// limit) has its descriptors cut first: work submitted after the reuse reads null, never the
    /// image made in its range or a block the device got back (xr98's device loss). An image work
    /// being built may still use keeps its range; one already given back is not cut twice.
    #[test]
    fn a_range_reused_early_is_cut_first() {
        use super::{reuse_ranges, Blocks, Gone, Mem, BLOCK};
        let mut b = Blocks::default();
        b.blocks.push(Some((ash::vk::DeviceMemory::null(), 0, crate::rt::FreeList::new(BLOCK))));
        b.used_in.push(0);
        b.refill_in.push(true);
        let (_, _, _, (at1, t1)) = b.alloc_in(0, true, 1 << 20, 4096).expect("room");
        let (_, _, _, (at2, t2)) = b.alloc_in(0, true, 2 << 20, 4096).expect("room");
        let gone = |mem: Mem, slot: u32| {
            let mut shown_at = crate::heap::ShownAt::default();
            shown_at.add(slot, |_| true);
            Gone { image: ash::vk::Image::null(), mem, more: Vec::new(), views: Vec::new(), shown_at, twin: None }
        };
        let mut q = crate::retire::TwoStep::default();
        q.push(5, gone(Mem::Block(0, at1, t1), 0x15_0000));
        q.push(9, gone(Mem::Block(0, at2, t2), 0x15_0001));
        let mut cut = Vec::new();
        let back = reuse_ranges(&mut q, &mut b, 7, 0, |x| {
            cut.push(x.shown_at.slots().to_vec());
            true
        });
        assert_eq!((back, cut.clone()), (t1, vec![vec![0x15_0000]]), "only what submitted work alone may read, cut");
        assert_eq!(b.used_in[0], t2);
        cut.clear();
        let back = reuse_ranges(&mut q, &mut b, 9, 0, |x| {
            cut.push(x.shown_at.slots().to_vec());
            true
        });
        assert_eq!((back, cut), (t2, vec![vec![0x15_0001]]), "the first is not given back or cut again");
        assert_eq!(b.used_in[0], 0);
    }

    /// The cut: slots that still show the image read null; entries go to their owner to be made
    /// again from the view table, the other slots to be forgotten.
    #[test]
    fn a_cut_tells_entries_and_inline_slots_apart() {
        use super::{cut_slots, Gone, Mem};
        let entry = crate::heap::VIEWS_AT + 3;
        let inline = crate::heap::VIEWS_AT + vkshader::emit::VIEW_ENTRIES + 5;
        let mut shown_at = crate::heap::ShownAt::default();
        for s in [entry, inline, 7] {
            shown_at.add(s, |_| true);
        }
        let x = Gone { image: ash::vk::Image::null(), mem: Mem::None, more: Vec::new(), views: Vec::new(), shown_at, twin: None };
        let (mut stats, mut unshown, mut unshown_inline) = (super::ImageStats::default(), Vec::new(), Vec::new());
        // Slot 7 shows something else by now.
        assert!(cut_slots(&x, |s, _| s != 7, &mut stats, &mut unshown, &mut unshown_inline));
        assert_eq!((unshown, unshown_inline), (vec![entry], vec![inline]));
        assert_eq!((stats.stale_images, stats.stale_descriptors, stats.stale_inline), (1, 2, 1));
        let (mut unshown, mut unshown_inline) = (Vec::new(), Vec::new());
        assert!(!cut_slots(&x, |_, _| false, &mut stats, &mut unshown, &mut unshown_inline), "nothing showed it");
    }

    /// The reclaimer empties whole blocks (xr93/xr94: textures let go one at a time in blocks
    /// that stayed gave the budget no room): a block is drained only when every image in it may
    /// go, the cheapest first; one named since the census floor, or written by the GPU, holds its
    /// block; what is draining already counts.
    #[test]
    fn the_reclaimer_empties_whole_blocks() {
        use super::{Images, Mem, BLOCK};
        let mut im = Images::default();
        for _ in 0..4 {
            im.blocks.blocks.push(Some((ash::vk::DeviceMemory::null(), 0, crate::rt::FreeList::new(BLOCK))));
            im.blocks.used_in.push(0);
            im.blocks.refill_in.push(true);
        }
        let placed = frame::texture::TexKey::Placed { address: 0x10000, desc: [0; 14] };
        let put = |im: &mut Images, id: u64, b: usize, mb: u64, named_at: u64, flags: u32| {
            let mut i = image_from(0);
            i.info.key = placed.clone();
            i.info.desc.flags = flags;
            i.mem = Mem::Block(b, 0, mb << 20);
            i.bytes = mb << 20;
            i.named_at = named_at;
            im.blocks.used_in[b] += mb << 20;
            im.by_id.insert(id, i);
        };
        put(&mut im, 1, 0, 10, 5, 0);
        put(&mut im, 2, 0, 20, 7, 0);
        put(&mut im, 3, 1, 5, 50, 0); // named after the floor
        put(&mut im, 4, 2, 100, 3, 0);
        put(&mut im, 5, 3, 1, 3, 4); // written by the GPU (unordered access)
        let all = |_: u64, _: bool| true;
        let budget = |b: u64| super::Want { budget: b, holes: 0, largest: 0 };
        let mut p = im.drain_plan(budget(1), 10, all);
        p.ids.sort_unstable();
        assert_eq!((p.ids, p.blocks, p.bytes, p.short), (vec![1, 2], BLOCK, 30 << 20, false), "the cheapest block, whole");
        let mut p = im.drain_plan(budget(BLOCK + 1), 10, all);
        p.ids.sort_unstable();
        assert_eq!((p.ids, p.blocks), (vec![1, 2, 4], 2 * BLOCK), "then the next; never the named or pinned ones");
        // Block 0 cannot empty (2 stays): budget room drains it on, one block per plan, and
        // block 2 empties.
        let mut p = im.drain_plan(budget(1), 10, |id, _| id != 2);
        p.ids.sort_unstable();
        assert_eq!((p.ids, p.blocks), (vec![4], BLOCK), "one the owner cannot end holds its block");
        let p = im.drain_plan(budget(2 * BLOCK), 10, |id, _| id != 2);
        assert_eq!((p.blocks, p.short), (BLOCK, true), "what cannot go is never counted");
        assert_eq!(p.ids.len(), 2, "the block that empties, and one drained on: {:?}", p.ids);
        // A block of ended images only is draining already: no image goes for it.
        im.by_id.remove(&1);
        im.by_id.remove(&2);
        let p = im.drain_plan(budget(1), 10, all);
        assert_eq!((p.ids, p.blocks), (Vec::new(), BLOCK));
    }

    /// A refillable texture put off needs a range in a block of its class, not a block back:
    /// the images that may go in a block that stays are let go for it (xr95-xr98: every block
    /// held a named texture, no block ever emptied, and up to 17,509 textures read null). The
    /// block counts its largest free range once they went, and one too small for the largest
    /// texture asked is left alone.
    #[test]
    fn room_inside_a_block_serves_the_textures_put_off() {
        use super::{Images, Mem, Want, BLOCK};
        let mut im = Images::default();
        for _ in 0..2 {
            im.blocks.blocks.push(Some((ash::vk::DeviceMemory::null(), 0, crate::rt::FreeList::new(BLOCK))));
            im.blocks.used_in.push(0);
            im.blocks.refill_in.push(true);
        }
        let placed = frame::texture::TexKey::Placed { address: 0x10000, desc: [0; 14] };
        // Ranges taken in order, each block filled: (id, block, MiB, named_at); 0 MiB: the rest.
        const MB: u64 = 1 << 20;
        let layout = [(1u64, 0usize, 8u64, 3u64), (10, 0, 8, 50), (2, 0, 8, 3), (11, 0, 0, 50), (4, 1, 1, 3), (12, 1, 1, 50), (6, 1, 1, 3), (13, 1, 0, 50)];
        for (id, b, mb, named_at) in layout {
            let size = if mb == 0 { BLOCK - im.blocks.used_in[b] } else { mb * MB };
            let list = &mut im.blocks.blocks[b].as_mut().unwrap().2;
            let at = list.alloc_aligned(size, 4096).unwrap();
            im.blocks.used_in[b] += size;
            im.blocks.used += size;
            let mut i = image_from(0);
            i.info.key = placed.clone();
            i.mem = Mem::Block(b, at, size);
            i.bytes = size;
            i.named_at = named_at;
            im.by_id.insert(id, i);
        }
        let all = |_: u64, _: bool| true;
        // Block 0 keeps 240 MiB, block 1 253: block 0 first. Its ranges once 1 and 2 went: 8 MiB
        // each, apart.
        let mut p = im.drain_plan(Want { budget: 0, holes: MB, largest: MB }, 10, all);
        p.ids.sort_unstable();
        assert_eq!((p.ids, p.blocks, p.holes, p.short), (vec![1, 2], 0, 8 * MB, false), "the block that keeps the least, partly");
        // A texture of 16 MiB: no block would have a range that long; nothing is let go for it.
        let p = im.drain_plan(Want { budget: 0, holes: 16 * MB, largest: 16 * MB }, 10, all);
        assert_eq!((p.ids, p.short), (Vec::new(), true), "ranges too short for it are left alone");
        // More than what may go: every block partly drained, short (said by the owner).
        let mut p = im.drain_plan(Want { budget: 0, holes: 12 * MB, largest: MB }, 10, all);
        p.ids.sort_unstable();
        assert_eq!((p.ids, p.holes, p.short), (vec![1, 2, 4, 6], 9 * MB, true));
        assert_eq!(im.stats.room_short, 2);
    }

    /// A texture put off is counted once however often it is tried again, asks the reclaimer
    /// for its room, and is said aloud once the GPU passed the submission after its own.
    #[test]
    fn a_texture_put_off_is_counted_once_and_said_aloud_when_it_stays() {
        let mut im = super::Images::default();
        im.set_submitted(7);
        let info = image_from(0).info;
        im.put_off(9, info.clone(), 0, 100, true);
        im.put_off(9, info.clone(), 0, 100, true);
        im.put_off(10, info, 0, 300, false);
        assert_eq!((im.stats.put_off, im.stats.put_off_tries, im.stats.put_off_now), (2, 3, 2));
        let want = im.take_room_wanted();
        assert_eq!(want, super::Want { budget: 300, holes: 200, largest: 100 });
        assert!(im.take_room_wanted().is_empty());
        // The reclaimer had a plan in flight: the ask waits for the next plan, never dropped.
        im.want_again(want);
        assert_eq!(im.take_room_wanted(), want);
        umem::loud::with_strict_hook(|_| {}, || {
            im.tell_stuck(9);
            assert_eq!(im.stats.put_off_stuck, 0, "no room planned for it yet: not stuck");
            im.room_planned(9);
            im.tell_stuck(9);
            assert_eq!(im.stats.put_off_stuck, 0, "its room is on its way");
            im.tell_stuck(10);
            im.tell_stuck(11);
            assert_eq!(im.stats.put_off_stuck, 2, "once each, once the GPU passed what its room retired behind");
        });
        im.gone(9, 9);
        im.gone(10, 9);
        assert_eq!(im.stats.put_off_now, 0);
    }

    /// A mutable image lists the formats the API lets the title view it in, no other: the cast
    /// family (typed members of its typeless family, sRGB with its linear storage form).
    #[test]
    fn a_mutable_image_lists_its_cast_family() {
        use ash::vk::Format as F;
        assert_eq!(super::cast_family(29), [27, 28, 29, 30, 31, 32]);
        assert_eq!(super::cast_family(91), [90, 87, 91]);
        assert_eq!(super::cast_family(26), [26], "R11G11B10 has no family");
        let l = super::view_formats(27, F::R8G8B8A8_UNORM);
        assert_eq!(l, [F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB, F::R8G8B8A8_UINT, F::R8G8B8A8_SNORM, F::R8G8B8A8_SINT]);
        assert_eq!(super::view_formats(10, F::R16G16B16A16_SFLOAT).len(), 5);
        assert_eq!(super::view_formats(39, F::R32_SFLOAT), [F::R32_SFLOAT, F::R32_UINT, F::R32_SINT], "no depth member");
        assert_eq!(super::view_formats(26, F::B10G11R11_UFLOAT_PACK32), [F::B10G11R11_UFLOAT_PACK32]);
    }

    /// xr87-xr89: compute work writes R32 textures (listed R32_UINT, R32_SFLOAT, R32_SINT) and
    /// placed views of the same memory read them in R9G9B9E5 (DXGI 67). The view was outside the
    /// list, never made, and read null (248-310 views a run). A texture the GPU writes in the R32
    /// family also lists the shared-exponent format; other families do not (no compression lost
    /// on them), and neither does any texture the GPU does not write (make_from).
    #[test]
    fn a_written_r32_texture_lists_the_shared_exponent_format_its_views_read() {
        use ash::vk::Format as F;
        for dxgi in [39, 41, 42, 43] {
            assert_eq!(super::reinterpreted_formats(dxgi), [F::E5B9G9R9_UFLOAT_PACK32], "R32 family member {dxgi}");
        }
        assert_eq!(frame::tiling::format(super::DXGI_R9G9B9E5).map(|f| (f.bytes, f.block)), frame::tiling::format(42).map(|f| (f.bytes, f.block)), "same texel size and layout as the word");
        for dxgi in [10, 24, 26, 28, 34, 53, 87] {
            assert!(super::reinterpreted_formats(dxgi).is_empty(), "family of {dxgi}");
        }
    }

    /// M7: a streamed texture binds the levels from the one named down to what is bound (the
    /// mip tail is bound with the image), each level's whole sparse blocks.
    #[test]
    fn a_streamed_texture_binds_only_the_levels_it_did_not_have() {
        use super::{level_blocks_bytes, levels_to_bind};
        // 4096 BC7, mip tail from level 5 (sparse-caps.log): named from level 3 first, then 1.
        assert_eq!(levels_to_bind(3, None, 5), 3..5);
        assert_eq!(levels_to_bind(1, Some(3), 5), 1..3);
        assert!(levels_to_bind(4, Some(3), 5).is_empty());
        assert!(levels_to_bind(7, None, 5).is_empty(), "inside the tail: nothing");
        // BC7 blocks of 256x256 texels: level 0 of 4096 is 16x16 blocks of 64 KiB (16 MiB).
        let e = ash::vk::Extent3D { width: 4096, height: 4096, depth: 1 };
        let g = ash::vk::Extent3D { width: 256, height: 256, depth: 1 };
        assert_eq!(level_blocks_bytes(e, 0, g), 16 << 20);
        assert_eq!(level_blocks_bytes(e, 4, g), 64 << 10);
    }

    /// The reclaimer's set of unshown copies is kept one change at a time: a copy enters and
    /// leaves by its id, the largest come first.
    #[test]
    fn unshown_copies_are_kept_one_change_at_a_time() {
        let mut c = super::IdleCopies::default();
        c.insert(1, 100);
        c.insert(2, 300);
        c.insert(3, 300);
        c.insert(1, 50);
        assert_eq!(c.largest_first(), [(2, 300), (3, 300), (1, 50)]);
        c.remove(2);
        c.remove(9);
        assert_eq!(c.largest_first(), [(3, 300), (1, 50)]);
    }

    /// An image past what the device makes is refused, with the reason (the device's limits for its
    /// format, usage and flags: none at all, or extent, levels, layers, samples past them).
    #[test]
    fn an_image_the_device_cannot_make_is_refused() {
        let e = |w, h, d| vk::Extent3D { width: w, height: h, depth: d };
        let p = vk::ImageFormatProperties { max_extent: e(16384, 16384, 1), max_mip_levels: 15, max_array_layers: 2048, sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4, max_resource_size: u64::MAX };
        let one = vk::SampleCountFlags::TYPE_1;
        assert!(image_fits(Some(&p), e(4096, 4096, 1), 13, 1, one).is_ok());
        assert!(image_fits(None, e(4, 4, 1), 1, 1, one).is_err(), "a format the device does not make (three-channel 32-bit as a sampled image)");
        assert!(image_fits(Some(&p), e(32768, 16, 1), 1, 1, one).is_err());
        assert!(image_fits(Some(&p), e(16, 16, 1), 16, 1, one).is_err());
        assert!(image_fits(Some(&p), e(16, 16, 1), 1, 4096, one).is_err());
        assert!(image_fits(Some(&p), e(16, 16, 1), 1, 1, vk::SampleCountFlags::TYPE_8).is_err());
    }

    /// A cube view of an image that is not cube-compatible is refused (VUID-VkImageViewCreateInfo-image-01003).
    #[test]
    fn no_cube_view_of_an_image_that_is_not_cube_compatible() {
        let mut st = ImageStats::default();
        let cube = [98, 9, IDENTITY_MAPPING, 0, 0, u32::MAX, 0, 0, 0, 0];
        let mut img = image_from(0);
        img.layers = 6;
        assert_eq!(view_key(&img, true, Some(&cube), false, &mut st).map(|k| k.ty), Some(vk::ImageViewType::CUBE));
        img.extent.height /= 2;
        assert!(view_key(&img, true, Some(&cube), false, &mut st).is_none(), "a non-square array has no cube view");
    }

    /// Only a square image of six layers or more is cube-compatible (VUID-VkImageCreateInfo-flags-08865).
    #[test]
    fn only_square_arrays_are_cube_compatible() {
        use ash::vk;
        let e = |w, h| vk::Extent3D { width: w, height: h, depth: 1 };
        assert!(super::cube_compatible(vk::ImageType::TYPE_2D, e(256, 256), 6, 1));
        assert!(!super::cube_compatible(vk::ImageType::TYPE_2D, e(512, 256), 8, 1), "a non-square array");
        assert!(!super::cube_compatible(vk::ImageType::TYPE_2D, e(256, 256), 4, 1));
        assert!(!super::cube_compatible(vk::ImageType::TYPE_2D, e(256, 256), 6, 4));
    }

    use super::*;

    /// An image of a 4096x4096 BC7 chain (13 levels) from the title's level `base` on.
    fn image_from(base: u32) -> Image {
        use ash::vk::Handle;
        let desc = frame::d3d::ResourceDesc { dimension: 3, alignment: 0, width: 4096, height: 4096, depth_or_array: 1, mips: 0, format: 98, samples: 1, quality: 0, layout: 0, flags: 0 };
        let info = TextureInfo::build(frame::texture::TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap();
        Image {
            image: vk::Image::from_raw(1),
            mem: Mem::Own(vk::DeviceMemory::null()),
            format: vk::Format::BC7_UNORM_BLOCK,
            depth: false,
            stencil: false,
            ty: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D { width: 4096 >> base, height: 4096 >> base, depth: 1 },
            mips: 13 - base,
            layers: 1,
            base,
            bytes: 0,
            target: false,
            samples: vk::SampleCountFlags::TYPE_1,
            info,
            fresh: false,
            views: Vec::new(),
            attachments: Vec::new(),
            shown_at: Default::default(),
            named_at: 0,
            twin: None,
            resident: None,
            listed: Vec::new(),
        }
    }

    /// A view names the title's levels; an image made from level 3 on shows them at its own
    /// levels, and refuses a view of a level it does not hold.
    /// ResourceMinLODClamp (the old renderer's rule, desc::min_lod): the view's minimum LOD with
    /// the extension, its first level rounded down without, the null view past its last level;
    /// the clamp names title levels, the image starts at its base.
    #[test]
    fn a_shader_views_min_lod_clamp_is_applied() {
        let mut st = ImageStats::default();
        let srv = |clamp: f32| [98, 4, IDENTITY_MAPPING, 0, 0, u32::MAX, 0, clamp.to_bits(), 0, 0];
        let img = image_from(0);
        let k = view_key(&img, true, Some(&srv(2.5)), true, &mut st).unwrap();
        assert_eq!((k.base_mip, k.mips, k.min_lod, k.null), (0, 13, 640, false));
        let k = view_key(&img, true, Some(&srv(2.5)), false, &mut st).unwrap();
        assert_eq!((k.base_mip, k.mips, k.min_lod), (2, 11, 0));
        assert!(view_key(&img, true, Some(&srv(20.0)), true, &mut st).unwrap().null, "past the last level: the null view");
        assert_eq!(view_key(&img, true, Some(&srv(0.0)), true, &mut st).unwrap().min_lod, 0);
        // An image held from level 3: a clamp at title level 4 is its level 1.
        let held = image_from(3);
        let d = [98, 4, IDENTITY_MAPPING, 0, 3, u32::MAX, 0, 4.0f32.to_bits(), 0, 0];
        assert_eq!(view_key(&held, true, Some(&d), true, &mut st).unwrap().min_lod, 256);
    }

    /// A stencil view format of a depth image views its stencil plane, stencil in green.
    #[test]
    fn a_stencil_view_reads_the_stencil_in_green() {
        let mut st = ImageStats::default();
        let img = Image { depth: true, stencil: true, format: vk::Format::D32_SFLOAT_S8_UINT, mips: 1, ..image_from(0) };
        for f in [22, 47, 120] {
            let k = view_key(&img, true, Some(&[f, 4, IDENTITY_MAPPING, 0, 0, u32::MAX, 0, 0, 0, 0]), true, &mut st).unwrap();
            assert_eq!(k.aspect, vk::ImageAspectFlags::STENCIL, "format {f}");
            assert_eq!(k.mapping & 0xfff, crate::desc::stencil_mapping(IDENTITY_MAPPING) & 0xfff);
        }
        // A depth view format keeps the depth plane.
        let k = view_key(&img, true, Some(&[21, 4, IDENTITY_MAPPING, 0, 0, u32::MAX, 0, 0, 0, 0]), true, &mut st).unwrap();
        assert_eq!(k.aspect, vk::ImageAspectFlags::DEPTH);
    }

    /// No device stores to sRGB: a storage view of an sRGB texture is made in its linear twin.
    #[test]
    fn storage_views_of_srgb_textures_are_linear() {
        let mut st = ImageStats::default();
        let img = Image { format: vk::Format::R8G8B8A8_SRGB, ..image_from(0) };
        let k = view_key(&img, false, Some(&[29, 4, 0, 0, 0, 0, 0, 0, 0, 0]), false, &mut st).unwrap();
        assert_eq!(k.format, vk::Format::R8G8B8A8_UNORM);
        assert_eq!(view_key(&img, false, None, false, &mut st).unwrap().format, vk::Format::R8G8B8A8_UNORM);
        // A shader view keeps its sRGB format.
        assert_eq!(view_key(&img, true, Some(&[29, 4, IDENTITY_MAPPING, 0, 0, u32::MAX, 0, 0, 0, 0]), false, &mut st).unwrap().format, vk::Format::R8G8B8A8_SRGB);
    }

    /// Every unordered view of a depth texture, of either plane, goes to its colour twin; shader
    /// views read the depth image.
    #[test]
    fn unordered_views_of_a_depth_texture_go_to_its_twin() {
        let mut st = ImageStats::default();
        let img = Image { depth: true, stencil: true, format: vk::Format::D16_UNORM_S8_UINT, mips: 1, ..image_from(0) };
        for (words, aspect) in [([56, 4, 0, 0, 0, 0, 0, 0, 0, 0], vk::ImageAspectFlags::DEPTH), ([62, 4, 0, 1, 0, 0, 0, 0, 0, 0], vk::ImageAspectFlags::STENCIL)] {
            let k = view_key(&img, false, Some(&words), false, &mut st).unwrap();
            assert!(twin_routed(img.depth, &k) && k.aspect == aspect, "{words:?}");
        }
        assert!(twin_routed(img.depth, &view_key(&img, false, None, false, &mut st).unwrap()));
        let k = view_key(&img, true, Some(&[56, 4, IDENTITY_MAPPING, 0, 0, u32::MAX, 0, 0, 0, 0]), false, &mut st).unwrap();
        assert!(!twin_routed(img.depth, &k));
        let colour = image_from(0);
        assert!(!twin_routed(colour.depth, &view_key(&colour, false, Some(&[98, 4, 0, 0, 0, 0, 0, 0, 0, 0]), false, &mut st).unwrap()));
    }

    #[test]
    fn views_of_an_image_made_from_a_level_on() {
        let mut st = ImageStats::default();
        let img = image_from(3);
        let srv = |first: u32, n: u32| [98, 4, IDENTITY_MAPPING, 0, first, n, 0, 0, 0, 0];
        let k = view_key(&img, true, Some(&srv(3, u32::MAX)), false, &mut st).unwrap();
        assert_eq!((k.base_mip, k.mips), (0, 10));
        let k = view_key(&img, true, Some(&srv(5, 2)), false, &mut st).unwrap();
        assert_eq!((k.base_mip, k.mips), (2, 2));
        assert!(view_key(&img, true, Some(&srv(2, u32::MAX)), false, &mut st).is_none(), "level 2 is not in the image");
        // An unordered view's mip slice moves the same way.
        let k = view_key(&img, false, Some(&[98, 4, 4, 0, 0, 0, 0, 0, 0, 0]), false, &mut st).unwrap();
        assert_eq!((k.base_mip, k.mips), (1, 1));
        assert!(view_key(&img, false, Some(&[98, 4, 1, 0, 0, 0, 0, 0, 0, 0]), false, &mut st).is_none());
        // The whole image: every level it has.
        let k = view_key(&img, true, None, false, &mut st).unwrap();
        assert_eq!((k.base_mip, k.mips), (0, 10));
        // An image of the whole chain is unchanged.
        let whole = image_from(0);
        let k = view_key(&whole, true, Some(&srv(3, u32::MAX)), false, &mut st).unwrap();
        assert_eq!((k.base_mip, k.mips), (3, 10));
    }

    /// Alpha-only read from a red image gives (0, 0, 0, stored); a format without alpha reads
    /// alpha as one; the title's own mapping is applied over that.
    #[test]
    fn formats_that_do_not_store_every_channel() {
        use vk::ComponentSwizzle as S;
        let sw = |m: u32| {
            let c = components(m);
            [c.r, c.g, c.b, c.a]
        };
        assert_eq!(sw(format_mapping(DXGI_A8_UNORM, IDENTITY_MAPPING, false)), [S::ZERO, S::ZERO, S::ZERO, S::R]);
        // The device's own alpha-only format already reads that way.
        assert_eq!(format_mapping(DXGI_A8_UNORM, IDENTITY_MAPPING, true), IDENTITY_MAPPING);
        assert_eq!(sw(format_mapping(88, IDENTITY_MAPPING, false)), [S::R, S::G, S::B, S::ONE]);
        // The title's mapping (alpha, alpha, alpha, one) over alpha-only from red.
        let title = 3 | 3 << 3 | 3 << 6 | 5 << 9 | 1 << 12;
        let m = format_mapping(DXGI_A8_UNORM, title, false);
        assert_eq!(sw(m), [S::R, S::R, S::R, S::ONE]);
        assert_eq!(m >> 12, 1, "the mapping's upper bits are kept");
        // Other formats: the title's mapping as it is.
        assert_eq!(format_mapping(28, title, false), title);
    }

    /// An alpha-only view of an image of the red family is a red view with the mapping; of an
    /// alpha-only image, its own format.
    #[test]
    fn alpha_only_views() {
        let mut st = ImageStats::default();
        let mut img = image_from(0);
        img.format = vk::Format::R8_UNORM;
        img.info.format = 60;
        let k = view_key(&img, true, Some(&[DXGI_A8_UNORM, 4, IDENTITY_MAPPING, 0, 0, u32::MAX, 0, 0, 0, 0]), false, &mut st).unwrap();
        assert_eq!(k.format, vk::Format::R8_UNORM);
        let c = components(k.mapping);
        assert_eq!((c.r, c.a), (vk::ComponentSwizzle::ZERO, vk::ComponentSwizzle::R));
        img.format = vk::Format::A8_UNORM_KHR;
        img.info.format = DXGI_A8_UNORM;
        let k = view_key(&img, true, Some(&[DXGI_A8_UNORM, 4, IDENTITY_MAPPING, 0, 0, u32::MAX, 0, 0, 0, 0]), false, &mut st).unwrap();
        assert_eq!((k.format, k.mapping), (vk::Format::A8_UNORM_KHR, IDENTITY_MAPPING));
        let k = view_key(&img, true, None, false, &mut st).unwrap();
        assert_eq!((k.format, k.mapping), (vk::Format::A8_UNORM_KHR, IDENTITY_MAPPING));
    }

    #[test]
    fn component_mappings() {
        let m = components(IDENTITY_MAPPING);
        assert_eq!((m.r, m.g, m.b, m.a), (vk::ComponentSwizzle::R, vk::ComponentSwizzle::G, vk::ComponentSwizzle::B, vk::ComponentSwizzle::A));
        // R, R, R, one (a luminance texture's mapping).
        let m = components(0 | 0 << 3 | 0 << 6 | 5 << 9);
        assert_eq!((m.g, m.a), (vk::ComponentSwizzle::R, vk::ComponentSwizzle::ONE));
    }

    /// The fresh images are handed out in the order made, by chunks of staged bytes; one that
    /// ended before its turn is skipped, and the count of bytes still to stage follows.
    #[test]
    fn fresh_images_are_taken_in_order_by_chunks() {
        let mut images = Images::default();
        let each = image_from(0).info.contents_bytes;
        assert!(each > 0);
        for id in 1..=6u64 {
            let mut i = image_from(0);
            i.fresh = true;
            images.by_id.insert(id, i);
            images.fresh.push(id);
            images.fresh_bytes += each;
        }
        // Image 2 ends before any submission took it.
        images.gone(2, 0);
        assert_eq!(images.fresh_bytes(), 5 * each);
        let mut out = Vec::new();
        images.take_new(2 * each, &mut out);
        assert_eq!(out.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 3], "two images' worth, the ended one skipped");
        assert_eq!(images.fresh_bytes(), 3 * each);
        out.clear();
        images.take_new(1, &mut out);
        assert_eq!(out.iter().map(|x| x.0).collect::<Vec<_>>(), [4], "at least one, whatever the limit");
        out.clear();
        images.take_new(u64::MAX, &mut out);
        assert_eq!(out.iter().map(|x| x.0).collect::<Vec<_>>(), [5, 6]);
        assert_eq!(images.fresh_bytes(), 0);
        out.clear();
        images.take_new(u64::MAX, &mut out);
        assert!(out.is_empty(), "taken once");
    }
}
