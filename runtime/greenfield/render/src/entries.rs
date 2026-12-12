//! A view made into the heap: the [`DescriptorWriter`] the view cache writes through.
//!
//! Buffers are named by title address: their device address is the title address plus umem's
//! window bias, a fixed offset, no lookup per view (design rule 2). A buffer resource is known
//! by its creation (address and size, [`Resources`]); a view of one not created yet is "not now"
//! and made at its next use. Images come with the image step; until then a texture view reads
//! null and is counted.
//!
//! Nothing here copies title memory: a view the heap cannot express (a buffer view that does not
//! start on the device's alignment) reads null and is counted, loudly (rule 32), never served
//! from a private copy.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use frame::views::View;

use crate::desc::{self, Access, BufferRange, DIM_BUFFER, DIM_STRUCTURE};
use crate::gpu::Gpu;
use crate::heap::{BufferClass, Heap, Texel, VIEWS_AT};
use crate::images::Images;
use crate::views::{DescriptorWriter, Fx, ViewRef};

/// A buffer resource: its title address and bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferRes {
    pub address: u64,
    pub size: u64,
}

/// The title's resources the views name, by object id.
#[derive(Default)]
pub struct Resources {
    buffers: HashMap<u64, BufferRes, BuildHasherDefault<Fx>>,
}

impl Resources {
    pub fn buffer_made(&mut self, id: u64, b: BufferRes) {
        self.buffers.insert(id, b);
    }

    pub fn gone(&mut self, id: u64) {
        self.buffers.remove(&id);
    }

    #[inline]
    pub fn buffer(&self, id: u64) -> Option<BufferRes> {
        self.buffers.get(&id).copied()
    }
}

/// What was made, and what could not be (rule 5: every view that reads null is counted).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntryStats {
    pub buffers: u64,
    pub constants: u64,
    pub structures: u64,
    pub unaligned_null: u64,
    pub format_null: u64,
    pub textures: u64,
    pub textures_pending: u64,
    pub samplers_pending: u64,
    pub resource_missing: u64,
}

/// Writes views into the heap.
pub struct EntryWriter<'a> {
    pub gpu: &'a Gpu,
    pub heap: &'a Heap,
    pub res: &'a Resources,
    pub images: &'a mut Images,
    /// Device address of title address 0 (umem `device_bias`).
    pub bias: u64,
    /// The device's storage buffer offset alignment.
    pub align: u64,
    pub stats: &'a mut EntryStats,
}

impl EntryWriter<'_> {
    /// Slot `slot` reads null; the image view it stopped showing is told to the images.
    #[inline]
    fn null(&mut self, slot: u32) {
        let left = self.heap.null_view(slot);
        self.left(left);
    }

    /// A heap write left image view `left` (its handle): the images keep the reclaimer's set of
    /// unshown copies from it (images.rs `view_left`).
    #[inline]
    fn left(&mut self, left: Option<u64>) {
        if let Some(v) = left {
            self.images.view_left(v);
        }
    }

    /// A buffer view over `[base, base + size)` of the title's memory.
    fn buffer(&mut self, slot: u32, class: BufferClass, base: u64, size: u64, format: u32, r: &BufferRange) -> bool {
        let Some(access) = Access::of(format, r) else {
            self.stats.format_null += 1;
            self.null(slot);
            return true;
        };
        let element = access.element();
        let off = r.first.saturating_mul(element);
        let len = r.count.saturating_mul(element).min(size.saturating_sub(off));
        let at = base + off;
        if at % self.align != 0 {
            self.stats.unaligned_null += 1;
            self.null(slot);
            return true;
        }
        let texel = match access {
            Access::Typed(f) => Some(Texel { format: f.vk, bytes: f.bytes }),
            _ => None,
        };
        let left = self.heap.buffer_view(self.gpu, slot, class, at + self.bias, len, texel, access.stride_word(format), at);
        self.left(left);
        self.entry_size(slot, len);
        self.stats.buffers += 1;
        true
    }

    fn constant(&mut self, slot: u32, address: u64, size: u32) -> bool {
        if address == 0 {
            self.null(slot);
            return true;
        }
        if address % self.align != 0 {
            self.stats.unaligned_null += 1;
            self.null(slot);
            return true;
        }
        let left = self.heap.buffer_view(self.gpu, slot, BufferClass::Cbv, address + self.bias, u64::from(size), None, 0, 0);
        self.left(left);
        self.entry_size(slot, u64::from(size));
        self.stats.constants += 1;
        true
    }

    #[inline]
    fn entry_size(&self, slot: u32, bytes: u64) {
        if slot >= VIEWS_AT {
            self.heap.set_entry_size(slot - VIEWS_AT, bytes);
        }
    }

    /// A texture view of image `resource`: made once per distinct view (images.rs); an image not
    /// made yet is "not now", made at the view's next use.
    fn texture(&mut self, slot: u32, srv: bool, resource: u64, d: Option<&[u32; 10]>) -> bool {
        let view = match self.images.view(self.gpu, resource, srv, d) {
            Some(crate::images::TexView::View(v)) => v,
            // A clamp past the view's levels: the null view (written, not pending).
            Some(crate::images::TexView::Null) => {
                self.null(slot);
                self.stats.textures += 1;
                return true;
            }
            None => {
                self.stats.textures_pending += 1;
                return false;
            }
        };
        let left = self.heap.image_view(self.gpu, slot, srv, view, ash::vk::ImageLayout::GENERAL);
        self.left(left);
        // The image looks at this slot when it ends (no descriptor outlives its image).
        self.images.shown(resource, slot);
        self.stats.textures += 1;
        true
    }

    fn resource_buffer(&mut self, slot: u32, class: BufferClass, resource: u64, d: &[u32; 10]) -> bool {
        let Some(b) = self.res.buffer(resource) else {
            self.stats.resource_missing += 1;
            return false;
        };
        let r = desc::buffer(class != BufferClass::Uav, d);
        self.buffer(slot, class, b.address, b.size, d[0], &r)
    }
}

impl DescriptorWriter for EntryWriter<'_> {
    fn write(&mut self, slot: u32, view: ViewRef<'_>) -> bool {
        match view {
            ViewRef::Constant { address, size } | ViewRef::Entry(&View::Constant { address, size }) => self.constant(slot, address, size),
            ViewRef::Entry(View::Shader { resource, desc: Some(d) }) if d[1] == DIM_BUFFER => self.resource_buffer(slot, BufferClass::Srv, *resource, d),
            ViewRef::Entry(View::Unordered { resource, desc: Some(d), .. }) if d[1] == DIM_BUFFER => self.resource_buffer(slot, BufferClass::Uav, *resource, d),
            ViewRef::Entry(View::Shader { desc: Some(d), .. }) if d[1] == DIM_STRUCTURE => {
                // A structure is walked by address: no descriptor, its address in the tables.
                self.null(slot);
                self.heap.set_table(slot, 0, desc::structure(d));
                self.stats.structures += 1;
                true
            }
            ViewRef::Placed { unordered, resource, rest, address } if resource[0] == DIM_BUFFER => {
                let d: &[u32; 10] = rest[..10].try_into().expect("a placed description has 14 words");
                if d[1] == DIM_STRUCTURE {
                    self.null(slot);
                    self.heap.set_table(slot, 0, address);
                    self.stats.structures += 1;
                    return true;
                }
                let size = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                let class = if unordered { BufferClass::Uav } else { BufferClass::Srv };
                let r = desc::buffer(!unordered, d);
                self.buffer(slot, class, address, size, d[0], &r)
            }
            ViewRef::Entry(View::Shader { resource, desc }) => self.texture(slot, true, *resource, desc.as_ref()),
            ViewRef::Entry(View::Unordered { resource, desc, .. }) => self.texture(slot, false, *resource, desc.as_ref()),
            // Samplers live in the sampler heap (the renderer keeps it in step with the title's);
            // an entry's own slot reads null.
            ViewRef::Entry(View::Sampler(_) | View::ConsoleSampler(_)) => {
                self.null(slot);
                self.stats.samplers_pending += 1;
                true
            }
            // Textures: the image step.
            _ => {
                self.stats.textures_pending += 1;
                false
            }
        }
    }

    fn null(&mut self, slot: u32) {
        self.null(slot);
    }
}
