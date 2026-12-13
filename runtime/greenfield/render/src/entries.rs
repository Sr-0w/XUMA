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
    /// Raw and structured views off the alignment, read by address through the tables.
    pub by_address: u64,
    /// Buffer views with the console's strided-typed flag (rule 32, not translated).
    pub strided_typed: u64,
    pub format_null: u64,
    pub textures: u64,
    pub textures_pending: u64,
    /// Sampler entries: their own slot in the resource heap reads null (the sampler heap's sync
    /// serves them). A state, not a failure.
    pub sampler_entries: u64,
    pub resource_missing: u64,
    /// Buffer and constant views past the GPU's title window (rule 32): null.
    pub outside_window: u64,
    /// Views of no resource (a null resource with a description): the null descriptor, made.
    pub null_resource: u64,
}

/// Where a buffer view's bytes are read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Its descriptor (and the tables).
    Descriptor,
    /// The tables alone: the view does not start on the device's alignment, and with direct
    /// descriptors a raw or structured view is read and written by address from its very byte
    /// (vkshader `buffer_view_by_address`; the console's buffer descriptor holds a byte address).
    /// The old renderer did the same (vkback `bufview.rs` `write_buffer_at`).
    ByAddress,
    /// Nothing can show it: a typed view (the driver converts its texels) off the alignment.
    Null,
}

/// The [`Placement`] of a buffer view at title address `at`.
pub fn placement(at: u64, align: u64, access: &Access, direct: bool) -> Placement {
    if at % align == 0 {
        Placement::Descriptor
    } else if direct && matches!(access, Access::Raw | Access::Structured(_)) {
        Placement::ByAddress
    } else {
        Placement::Null
    }
}

/// How a view is made in the heap, decided from its words alone (no device): the one place that
/// maps every view kind and dimension to its descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan<'a> {
    /// The null descriptor: a shader or unordered view of no resource. The API makes a null
    /// descriptor of a null resource with a description: every read returns zero, every write is
    /// dropped. Vulkan's null descriptor (robustness2 `nullDescriptor`, required by the renderer)
    /// is the same. It is made, not waiting: no resource will ever come for it.
    NullResource,
    /// A constant buffer view (address 0: the null view).
    Constant { address: u64, size: u32 },
    /// A buffer view of resource object `resource`, its description `desc`.
    ResourceBuffer { class: BufferClass, resource: u64, desc: &'a [u32; 10] },
    /// A buffer view of placed memory: its address, the resource's bytes, its description.
    PlacedBuffer { class: BufferClass, address: u64, size: u64, desc: &'a [u32; 10] },
    /// A ray-tracing structure view: walked by address, its address in the tables.
    Structure(u64),
    /// A texture view of image `resource`.
    Texture { srv: bool, resource: u64, desc: Option<&'a [u32; 10]> },
    /// A sampler entry: served by the sampler heap.
    Sampler,
    /// A texture view of placed memory: made by renderer/placed.rs (its image first, then the
    /// view as an entry view of that image; a view-table entry's through `placed_entry_view`),
    /// never through this writer.
    PlacedTexture,
}

/// The plan of `view` (module note).
pub fn plan<'a>(view: &ViewRef<'a>) -> Plan<'a> {
    match *view {
        ViewRef::Constant { address, size } | ViewRef::Entry(&View::Constant { address, size }) => Plan::Constant { address, size },
        // A structure's view names no resource (the API requires a null one): its address is in
        // the description.
        ViewRef::Entry(View::Shader { desc: Some(d), .. }) if d[1] == DIM_STRUCTURE => Plan::Structure(desc::structure(d)),
        ViewRef::Entry(View::Shader { resource: 0, .. } | View::Unordered { resource: 0, .. }) => Plan::NullResource,
        ViewRef::Entry(View::Shader { resource, desc: Some(d) }) if d[1] == DIM_BUFFER => Plan::ResourceBuffer { class: BufferClass::Srv, resource: *resource, desc: d },
        ViewRef::Entry(View::Unordered { resource, desc: Some(d), .. }) if d[1] == DIM_BUFFER => Plan::ResourceBuffer { class: BufferClass::Uav, resource: *resource, desc: d },
        ViewRef::Entry(View::Shader { resource, desc }) => Plan::Texture { srv: true, resource: *resource, desc: desc.as_ref() },
        ViewRef::Entry(View::Unordered { resource, desc, .. }) => Plan::Texture { srv: false, resource: *resource, desc: desc.as_ref() },
        ViewRef::Entry(View::Sampler(_) | View::ConsoleSampler(_)) => Plan::Sampler,
        ViewRef::Placed { unordered, resource, rest, address } if resource[0] == DIM_BUFFER => {
            let d: &[u32; 10] = rest[..10].try_into().expect("a placed description has 14 words");
            if d[1] == DIM_STRUCTURE {
                return Plan::Structure(address);
            }
            let size = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            Plan::PlacedBuffer { class: if unordered { BufferClass::Uav } else { BufferClass::Srv }, address, size, desc: d }
        }
        // A view-table entry of placed memory: its words as an inline placed view's (the view's
        // words 10 and 11 are its address), a buffer or structure made by address here.
        ViewRef::Entry(View::Placed { unordered, resource, desc }) if resource[0] == DIM_BUFFER || desc[1] == DIM_STRUCTURE => {
            let (_, address) = placed_entry_words(desc);
            let d: &[u32; 10] = desc[..10].try_into().expect("a placed view has 16 words");
            if d[1] == DIM_STRUCTURE {
                return Plan::Structure(address);
            }
            let size = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            Plan::PlacedBuffer { class: if *unordered { BufferClass::Uav } else { BufferClass::Srv }, address, size, desc: d }
        }
        ViewRef::Placed { .. } | ViewRef::Entry(View::Placed { .. }) => Plan::PlacedTexture,
    }
}

/// A placed view's 16 words (a view-table entry's, as the title made it) as an inline placed
/// view's: the view's words without the address (words 0-9, then 12-15) and the address (words
/// 10 and 11), the split the title side makes for its records (frame `views` shapes).
pub fn placed_entry_words(desc: &[u32; 16]) -> ([u32; 14], u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (rest, u64::from(desc[10]) | u64::from(desc[11]) << 32)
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
        if r.strided_typed {
            // The console's strided-typed buffer view (its count is a byte offset): no
            // translation yet; made as if the flag were clear, said aloud.
            self.stats.strided_typed += 1;
            umem::loud::fail("xuma-render: a buffer view with the console's strided-typed flag (not translated)", || format!("slot {slot} format {format} range {r:?}"));
        }
        let Some(access) = Access::of(format, r) else {
            self.stats.format_null += 1;
            self.null(slot);
            return true;
        };
        // The view's own bytes, not cut at the resource's (desc::buffer_span).
        let (off, len) = desc::buffer_span(r, &access, size);
        let at = base + off;
        if !crate::in_title_window(at, len) {
            return self.outside(slot, at, len);
        }
        match placement(at, self.align, &access, vkshader::emit::direct_desc()) {
            Placement::Descriptor => {}
            Placement::ByAddress => {
                // No descriptor can start there; the shaders read and write the view from its
                // very byte through the tables (its address, stride word and size).
                self.null(slot);
                self.heap.set_table(slot, access.stride_word(format), at);
                self.entry_size(slot, len);
                self.stats.by_address += 1;
                return true;
            }
            Placement::Null => {
                self.stats.unaligned_null += 1;
                umem::loud::fail("xuma-render: a typed or constant buffer view not on the device's alignment (null)", || format!("slot {slot} at {at:#x} format {format}"));
                self.null(slot);
                return true;
            }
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
        if !crate::in_title_window(address, u64::from(size)) {
            return self.outside(slot, address, u64::from(size));
        }
        if address % self.align != 0 {
            self.stats.unaligned_null += 1;
            umem::loud::fail("xuma-render: a constant buffer view not on the device's alignment (null)", || format!("slot {slot} at {address:#x}"));
            self.null(slot);
            return true;
        }
        let left = self.heap.buffer_view(self.gpu, slot, BufferClass::Cbv, address + self.bias, u64::from(size), None, 0, 0);
        self.left(left);
        self.entry_size(slot, u64::from(size));
        self.stats.constants += 1;
        true
    }

    /// A view of memory past the title window (`at`, `len` bytes): its descriptor would name
    /// `bias + at`, no memory of the device (a GPU page fault). Null, said aloud (rule 32).
    fn outside(&mut self, slot: u32, at: u64, len: u64) -> bool {
        self.stats.outside_window += 1;
        umem::loud::fail("xuma-render: a buffer view past the GPU's title window (null)", || format!("slot {slot} at {at:#x} + {len:#x}"));
        self.null(slot);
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
        match plan(&view) {
            Plan::NullResource => {
                self.null(slot);
                self.stats.null_resource += 1;
                true
            }
            Plan::Constant { address, size } => self.constant(slot, address, size),
            Plan::ResourceBuffer { class, resource, desc } => self.resource_buffer(slot, class, resource, desc),
            Plan::PlacedBuffer { class, address, size, desc: d } => {
                let r = desc::buffer(class != BufferClass::Uav, d);
                self.buffer(slot, class, address, size, d[0], &r)
            }
            Plan::Structure(address) => {
                self.null(slot);
                self.heap.set_table(slot, 0, address);
                self.stats.structures += 1;
                true
            }
            Plan::Texture { srv, resource, desc } => self.texture(slot, srv, resource, desc),
            Plan::Sampler => {
                self.null(slot);
                self.stats.sampler_entries += 1;
                true
            }
            Plan::PlacedTexture => {
                umem::loud::invariant("xuma-render: a placed texture view reached the entry writer", || format!("slot {slot}"));
                self.stats.textures_pending += 1;
                false
            }
        }
    }

    fn null(&mut self, slot: u32) {
        self.null(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn srv(format: u32, dim: u32) -> [u32; 10] {
        let mut d = [0u32; 10];
        (d[0], d[1], d[2]) = (format, dim, 0x1688);
        d
    }

    /// The probe's "entry NOT MADE srv fmt 42 dim 1 0x0 NO IMAGE": a buffer view of R32_UINT
    /// over no resource. It is the null descriptor, made at its event, never waiting for a
    /// resource (it was counted as a missing resource and retried for the run).
    #[test]
    fn a_view_of_no_resource_is_the_null_descriptor() {
        let d = srv(42, DIM_BUFFER);
        assert_eq!(plan(&ViewRef::Entry(&View::Shader { resource: 0, desc: Some(d) })), Plan::NullResource);
        // Of every dimension and both kinds; with or without a description.
        for dim in [DIM_BUFFER, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
            assert_eq!(plan(&ViewRef::Entry(&View::Shader { resource: 0, desc: Some(srv(28, dim)) })), Plan::NullResource, "srv dim {dim}");
            assert_eq!(plan(&ViewRef::Entry(&View::Unordered { resource: 0, counter: 0, desc: Some(srv(28, dim)) })), Plan::NullResource, "uav dim {dim}");
        }
        assert_eq!(plan(&ViewRef::Entry(&View::Shader { resource: 0, desc: None })), Plan::NullResource);
        // A structure's view has no resource object either: it is a structure, by its address.
        let mut s = srv(0, DIM_STRUCTURE);
        (s[4], s[5]) = (0x1000, 0x2);
        assert_eq!(plan(&ViewRef::Entry(&View::Shader { resource: 0, desc: Some(s) })), Plan::Structure(0x2_0000_1000));
    }

    /// Every other view kind goes where the heap's contract puts it.
    #[test]
    fn every_view_kind_has_its_plan() {
        let d = srv(42, DIM_BUFFER);
        assert_eq!(plan(&ViewRef::Entry(&View::Shader { resource: 7, desc: Some(d) })), Plan::ResourceBuffer { class: BufferClass::Srv, resource: 7, desc: &d });
        assert_eq!(plan(&ViewRef::Entry(&View::Unordered { resource: 7, counter: 9, desc: Some(d) })), Plan::ResourceBuffer { class: BufferClass::Uav, resource: 7, desc: &d });
        let t = srv(28, 4);
        assert_eq!(plan(&ViewRef::Entry(&View::Shader { resource: 7, desc: Some(t) })), Plan::Texture { srv: true, resource: 7, desc: Some(&t) });
        assert_eq!(plan(&ViewRef::Entry(&View::Unordered { resource: 7, counter: 0, desc: None })), Plan::Texture { srv: false, resource: 7, desc: None });
        assert_eq!(plan(&ViewRef::Entry(&View::Constant { address: 0x100, size: 256 })), Plan::Constant { address: 0x100, size: 256 });
        assert_eq!(plan(&ViewRef::Constant { address: 0, size: 0 }), Plan::Constant { address: 0, size: 0 });
        assert_eq!(plan(&ViewRef::Entry(&View::Sampler([0; 13]))), Plan::Sampler);
        assert_eq!(plan(&ViewRef::Entry(&View::ConsoleSampler([0; 27]))), Plan::Sampler);
        // Placed: a buffer by its address and the resource's bytes, a structure by its address,
        // a texture never here.
        let mut resource = [0u32; 14];
        (resource[0], resource[4]) = (DIM_BUFFER, 4096);
        let mut rest = [0u32; 14];
        rest[..10].copy_from_slice(&d);
        let placed = |resource: &[u32; 14], rest: &[u32; 14]| plan(&ViewRef::Placed { unordered: true, resource, rest, address: 0x10_0000 }).to_owned_kind();
        assert_eq!(placed(&resource, &rest), "placed buffer uav 0x100000 4096");
        rest[1] = DIM_STRUCTURE;
        assert_eq!(placed(&resource, &rest), "structure 0x100000");
        resource[0] = 3;
        assert_eq!(placed(&resource, &rest), "placed texture");
    }

    /// A view-table entry of placed memory (the title side makes one when the address does not
    /// fit an inline record): a buffer or structure is made here by its address, as an inline
    /// one; a texture never reaches the writer (the renderer makes it a view of its placed
    /// texture first). Its words split as the title side's records do.
    #[test]
    fn a_placed_view_table_entry_is_planned_as_an_inline_one() {
        let mut resource = [0u32; 14];
        (resource[0], resource[4]) = (DIM_BUFFER, 4096);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x100 + k as u32);
        (desc[0], desc[1], desc[10], desc[11]) = (42, DIM_BUFFER, 0x2000, 0x123);
        let (rest, address) = placed_entry_words(&desc);
        assert_eq!(address, 0x123_0000_2000, "past 2^40: an entry, not a record");
        assert_eq!((rest[9], rest[10], rest[13]), (0x109, 0x10c, 0x10f));
        let entry = View::Placed { unordered: false, resource, desc };
        assert_eq!(plan(&ViewRef::Entry(&entry)).to_owned_kind(), "placed buffer srv 0x12300002000 4096");
        // The same view as an inline record plans the same.
        assert_eq!(plan(&ViewRef::Placed { unordered: false, resource: &resource, rest: &rest, address }).to_owned_kind(), "placed buffer srv 0x12300002000 4096");
        let mut s = desc;
        s[1] = DIM_STRUCTURE;
        assert_eq!(plan(&ViewRef::Entry(&View::Placed { unordered: false, resource, desc: s })), Plan::Structure(0x123_0000_2000));
        resource[0] = 3;
        desc[1] = 4;
        assert_eq!(plan(&ViewRef::Entry(&View::Placed { unordered: true, resource, desc })), Plan::PlacedTexture);
    }

    /// A raw or structured view that does not start on the alignment (16-bit data at an address
    /// ending in 2) keeps its address, stride and size for the shaders' by-address reads; it read
    /// zero (its tables nulled) before. A typed one reads null, loudly.
    #[test]
    fn an_unaligned_raw_or_structured_view_is_read_by_address() {
        let typed = Access::of(42, &BufferRange { first: 0, count: 1, stride: 0, raw: false, strided_typed: false }).unwrap();
        for (at, access, direct, want) in [
            (0x1000, Access::Raw, true, Placement::Descriptor),
            (0x1002, Access::Raw, true, Placement::ByAddress),
            (0x1002, Access::Structured(6), true, Placement::ByAddress),
            (0x1002, typed, true, Placement::Null),
            (0x1002, Access::Raw, false, Placement::Null),
            (0x1004, typed, true, Placement::Descriptor),
        ] {
            assert_eq!(placement(at, 4, &access, direct), want, "{at:#x} {access:?} direct {direct}");
        }
    }

    impl Plan<'_> {
        /// The plan without borrows (placed descriptions are built in place in the test).
        fn to_owned_kind(self) -> String {
            match self {
                Plan::PlacedBuffer { class, address, size, .. } => format!("placed buffer {} {address:#x} {size}", if class == BufferClass::Uav { "uav" } else { "srv" }),
                Plan::Structure(a) => format!("structure {a:#x}"),
                Plan::PlacedTexture => "placed texture".into(),
                other => format!("{other:?}"),
            }
        }
    }
}
