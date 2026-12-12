//! The descriptor heap the translated shaders read, and the tables beside it.
//!
//! **The contract with the translator** (vkshader `emit::shader`, `emit::lower`):
//! * set 0 is the resource heap, bindings 0-6 in the order of [`SET0`] (sampled image, storage
//!   image, uniform texel buffer, storage texel buffer, storage buffer, storage buffer, uniform
//!   buffer), plus binding [`SET0_RTAS`], the top-level structure addresses. Set 1 is the sampler
//!   heap (2,048 samplers);
//! * a view at index `i` puts its descriptor in the binding of its type at index `i`:
//!   * a texture SRV in binding 0, a texture UAV in binding 1;
//!   * a raw or structured buffer SRV in binding 4;
//!   * a buffer UAV in binding 5 and binding 4 (the same bytes: both are storage buffers);
//!   * a constant buffer view in binding 6, and its raw twin in binding 4 at `i + RAW_TWIN`;
//!   * a typed buffer view also has its texel form in binding 2 (SRV) or 3 (UAV);
//!   * buffer views have a raw twin at `i + RAW_TWIN`: binding 4, plus binding 5 for a UAV;
//! * the tables buffer (`t255`) holds per index: the view's stride word ([`VIEW_STRIDE_BITS`]
//!   and flags), its title address, and, for view-table entries, its size; then the placed
//!   shapes' rows;
//! * index `RAW_VIEWS - 1` and the `NULL_RUN` below it stay null.
//!
//! Every write goes straight into mapped memory the GPU reads, and work already submitted sees
//! it as soon as it is made (nothing is copied at a submission). So a slot is rewritten only
//! when no work that may still run names it: a view-table entry is reused by the title only
//! after its old generation's readers completed (contract C4), and an inline slot goes through
//! the arena's retire queue and reads null from the moment it is free.
//!
//! **No descriptor names a destroyed view.** The heap knows which image view each slot shows
//! ([`Heap::shows`], one word per slot, written with the slot). The image keeps the slots its
//! views were written to (images.rs) and, before it is destroyed, makes those that still show it
//! null ([`Heap::null_if_shows`]). docs/xuma/resource-lifetime.md.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::gpu::{Buffer, Gpu, Place};

pub use vkshader::emit::{NULL_RUN, SLOT_STRIDES_BYTES, SLOT_STRIDES_COUNT, VIEW_ADDRESSES, VIEW_SHAPES, VIEW_SHAPE_ROWS, VIEW_SIZES, VIEWS_AT};

/// The raw twins' offset and the size of the shaders' view heap (vkshader `VKBACK_RAW_VIEWS`).
pub const RAW_TWIN: u32 = vkshader::emit::VKBACK_RAW_VIEWS;

/// Set 0's bindings, in binding order.
pub const SET0: [vk::DescriptorType; 7] = [
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER,
];
/// Set 0's top-level structure addresses (one storage buffer).
pub const SET0_RTAS: u32 = 7;
/// Samplers in set 1.
pub const SAMPLERS: u32 = 2048;
/// Descriptors per binding: the views and their raw twins.
pub const COUNTS: [u32; 7] = [RAW_TWIN, RAW_TWIN, RAW_TWIN, RAW_TWIN, 2 * RAW_TWIN, 2 * RAW_TWIN, 2 * RAW_TWIN];
/// The largest descriptor any device gives (bytes).
const DESC_MAX: usize = 256;

/// What kind of buffer view a slot shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferClass {
    Srv,
    Uav,
    Cbv,
}

/// A buffer view's texel form: its Vulkan format and bytes per element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texel {
    pub format: vk::Format,
    pub bytes: u32,
}

/// One descriptor's bytes.
#[derive(Clone, Copy)]
struct Blob {
    len: usize,
    bytes: [u8; DESC_MAX],
}

impl Blob {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

pub struct Heap {
    pub sets: [vk::DescriptorSetLayout; 2],
    pub resources: Buffer,
    pub samplers: Buffer,
    pub tables: Buffer,
    /// Bytes per descriptor of each binding and where each binding begins.
    size: [u64; 7],
    offset: [u64; 7],
    sampler_size: u64,
    sampler_offset: u64,
    rtas_offset: u64,
    null: [Blob; 7],
    limits: Limits,
    /// The image view each slot shows.
    shown: Shown,
    /// Image views that stopped being shown by a slot since the last `take_left` (the slot was
    /// written again or made null): what the reclaimer's set of unshown copies is kept from.
    /// One writer (the front thread): the lock is never contended.
    left: std::sync::Mutex<Vec<u64>>,
}

/// The image view each slot shows (its handle; 0: none), one word per slot, written with the
/// slot's descriptor. No lock and no allocation: the heap has one writer (the front thread), and
/// the words are atomics only so that the heap can be shared with the workers, which read its
/// addresses.
pub struct Shown {
    by_slot: Box<[AtomicU64]>,
}

impl Shown {
    pub fn new(slots: u32) -> Shown {
        Shown { by_slot: (0..slots).map(|_| AtomicU64::new(0)).collect() }
    }

    /// Slot `i` shows view `view` (0: nothing) from now on.
    #[inline]
    pub fn set(&self, i: u32, view: u64) {
        if let Some(s) = self.by_slot.get(i as usize) {
            s.store(view, Ordering::Relaxed);
        }
    }

    /// Slot `i` shows `view` from now on; what it showed before.
    #[inline]
    pub fn swap(&self, i: u32, view: u64) -> u64 {
        self.by_slot.get(i as usize).map_or(0, |s| s.swap(view, Ordering::Relaxed))
    }

    /// The view slot `i` shows (0: none).
    #[inline]
    pub fn get(&self, i: u32) -> u64 {
        self.by_slot.get(i as usize).map_or(0, |s| s.load(Ordering::Relaxed))
    }
}

/// The slots an image's views were written to, kept with the image: what is looked at when it
/// ends. A slot is added at each write; those that show something else since stay in the list
/// until it is tidied, which happens when it doubled since the last time: its length stays
/// within twice the slots that really show the image (plus [`SLOTS_SLACK`]), whatever the number
/// of writes, at an amortised constant cost per write.
#[derive(Default, Debug)]
pub struct ShownAt {
    slots: Vec<u32>,
    /// The length at which the list is tidied next.
    tidy_at: usize,
}

/// Slots a list may hold before it is first tidied.
const SLOTS_SLACK: usize = 16;

impl ShownAt {
    /// One of the image's views was written to `slot`. `shows(slot)`: whether a slot still shows
    /// one of them.
    #[inline]
    pub fn add(&mut self, slot: u32, shows: impl Fn(u32) -> bool) {
        if self.slots.last() == Some(&slot) {
            return;
        }
        if self.slots.len() >= self.tidy_at.max(SLOTS_SLACK) {
            self.slots.sort_unstable();
            self.slots.dedup();
            self.slots.retain(|&s| s == slot || shows(s));
            self.tidy_at = 2 * (self.slots.len() + 1);
            if self.slots.contains(&slot) {
                return;
            }
        }
        self.slots.push(slot);
    }

    /// The slots written (some more than once, some showing something else by now).
    pub fn slots(&self) -> &[u32] {
        &self.slots
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// The device's range limits for buffer descriptors.
#[derive(Clone, Copy)]
struct Limits {
    storage: u64,
    uniform: u64,
    texels: u64,
}

impl Heap {
    pub fn new(g: &Gpu) -> Result<Self, String> {
        let e = |x: vk::Result| format!("vulkan: {x}");
        let all = vk::ShaderStageFlags::ALL;
        let b0: Vec<_> = SET0
            .iter()
            .enumerate()
            .map(|(i, t)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(*t).descriptor_count(COUNTS[i]).stage_flags(all))
            .chain(std::iter::once(
                vk::DescriptorSetLayoutBinding::default().binding(SET0_RTAS).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(all),
            ))
            .collect();
        let b1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(SAMPLERS).stage_flags(all)];
        let flags = vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT;
        let p = &g.db_props;
        let size = [
            p.sampled_image_descriptor_size,
            p.storage_image_descriptor_size,
            p.robust_uniform_texel_buffer_descriptor_size,
            p.robust_storage_texel_buffer_descriptor_size,
            p.robust_storage_buffer_descriptor_size,
            p.robust_storage_buffer_descriptor_size,
            p.robust_uniform_buffer_descriptor_size,
        ]
        .map(|s| s as u64);
        if let Some(s) = size.iter().find(|&&s| s as usize > DESC_MAX) {
            return Err(format!("a descriptor of {s} B, more than the {DESC_MAX} B the heap handles"));
        }
        // SAFETY: object creation on a live device; the create infos outlive the calls.
        unsafe {
            let l0 = g.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&b0), None).map_err(e)?;
            let l1 = g.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&b1), None).map_err(e)?;
            let offset: [u64; 7] = std::array::from_fn(|i| g.db.get_descriptor_set_layout_binding_offset(l0, i as u32));
            let rtas_offset = g.db.get_descriptor_set_layout_binding_offset(l0, SET0_RTAS);
            let sampler_offset = g.db.get_descriptor_set_layout_binding_offset(l1, 0);
            let (size0, size1) = (g.db.get_descriptor_set_layout_size(l0), g.db.get_descriptor_set_layout_size(l1));
            let acct = umem::budget::Account::Descriptor;
            let resources = g.buffer(acct, size0, vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, Place::Upload)?;
            let samplers = g.buffer(acct, size1, vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT, Place::Upload)?;
            let tables = g.buffer(acct, u64::from(SLOT_STRIDES_BYTES), vk::BufferUsageFlags::STORAGE_BUFFER, Place::Upload)?;
            let limits = Limits {
                storage: u64::from(g.limits.max_storage_buffer_range),
                uniform: u64::from(g.limits.max_uniform_buffer_range),
                texels: u64::from(g.limits.max_texel_buffer_elements),
            };
            let mut h = Heap {
                sets: [l0, l1],
                resources,
                samplers,
                tables,
                size,
                offset,
                sampler_size: p.sampler_descriptor_size as u64,
                sampler_offset,
                rtas_offset,
                null: [Blob { len: 0, bytes: [0; DESC_MAX] }; 7],
                limits,
                shown: Shown::new(RAW_TWIN),
                left: Default::default(),
            };
            h.null = std::array::from_fn(|b| h.make(g, b as u32, None));
            // Everything starts null: the mapped memory is not zero-filled, and a zero descriptor
            // is not a null one on every device.
            std::ptr::write_bytes(h.tables.ptr, 0, h.tables.size as usize);
            for b in 0..7u32 {
                let blob = h.null[b as usize];
                for i in 0..COUNTS[b as usize] {
                    h.put(b, i, blob.as_slice());
                }
            }
            Ok(h)
        }
    }

    /// The descriptor of binding `b`'s type for `data` (`None`: the null descriptor).
    fn make(&self, g: &Gpu, b: u32, data: Option<Data>) -> Blob {
        let mut blob = Blob { len: self.size[b as usize] as usize, bytes: [0; DESC_MAX] };
        let ty = SET0[b as usize];
        let ai;
        let ii;
        let d = match data {
            None => match ty {
                vk::DescriptorType::SAMPLED_IMAGE => vk::DescriptorDataEXT { p_sampled_image: std::ptr::null() },
                vk::DescriptorType::STORAGE_IMAGE => vk::DescriptorDataEXT { p_storage_image: std::ptr::null() },
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER => vk::DescriptorDataEXT { p_uniform_texel_buffer: std::ptr::null() },
                vk::DescriptorType::STORAGE_TEXEL_BUFFER => vk::DescriptorDataEXT { p_storage_texel_buffer: std::ptr::null() },
                vk::DescriptorType::UNIFORM_BUFFER => vk::DescriptorDataEXT { p_uniform_buffer: std::ptr::null() },
                _ => vk::DescriptorDataEXT { p_storage_buffer: std::ptr::null() },
            },
            Some(Data::Buffer { addr, range, format }) => {
                ai = vk::DescriptorAddressInfoEXT::default().address(addr).range(range).format(format);
                match ty {
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER => vk::DescriptorDataEXT { p_uniform_texel_buffer: &ai },
                    vk::DescriptorType::STORAGE_TEXEL_BUFFER => vk::DescriptorDataEXT { p_storage_texel_buffer: &ai },
                    vk::DescriptorType::UNIFORM_BUFFER => vk::DescriptorDataEXT { p_uniform_buffer: &ai },
                    _ => vk::DescriptorDataEXT { p_storage_buffer: &ai },
                }
            }
            Some(Data::Image { view, layout }) => {
                ii = vk::DescriptorImageInfo::default().image_view(view).image_layout(layout);
                if ty == vk::DescriptorType::STORAGE_IMAGE {
                    vk::DescriptorDataEXT { p_storage_image: &ii }
                } else {
                    vk::DescriptorDataEXT { p_sampled_image: &ii }
                }
            }
        };
        // SAFETY: the data points at locals that outlive the call; the output has the type's size.
        unsafe { g.db.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(ty).data(d), &mut blob.bytes[..blob.len]) };
        blob
    }

    /// Writes descriptor bytes at index `i` of binding `b`; indices past the binding are refused.
    #[inline]
    fn put(&self, b: u32, i: u32, bytes: &[u8]) {
        if i >= COUNTS[b as usize] {
            debug_assert!(false, "index {i} past binding {b}");
            return;
        }
        let at = self.offset[b as usize] + u64::from(i) * self.size[b as usize];
        // SAFETY: inside the binding (checked); no running work reads the slot (module contract).
        unsafe { self.resources.write(at, bytes) };
    }

    /// Slot `i` shows nothing: null in every binding, its twin and its table words.
    pub fn null_view(&self, i: u32) {
        let was = self.shown.swap(i, 0);
        if was != 0 {
            self.left.lock().unwrap_or_else(|e| e.into_inner()).push(was);
        }
        for b in 0..7u32 {
            self.put(b, i, self.null[b as usize].as_slice());
        }
        self.put(4, i + RAW_TWIN, self.null[4].as_slice());
        self.put(5, i + RAW_TWIN, self.null[5].as_slice());
        self.set_table(i, 0, 0);
    }

    /// Slot `i` shows the buffer view `[addr, addr + len)` (device address) of class `class`,
    /// typed when `texel` says how. `stride_word` and `title_address` go to the tables.
    #[allow(clippy::too_many_arguments)]
    pub fn buffer_view(&self, g: &Gpu, i: u32, class: BufferClass, addr: vk::DeviceAddress, len: u64, texel: Option<Texel>, stride_word: u32, title_address: u64) {
        // One view per slot: what another class left there reads null.
        self.null_view(i);
        let range = len.min(self.limits.storage) & !3;
        if addr == 0 || range == 0 {
            self.set_table(i, stride_word, title_address);
            return;
        }
        let ssbo = self.make(g, 4, Some(Data::Buffer { addr, range, format: vk::Format::UNDEFINED }));
        match class {
            BufferClass::Srv => self.put(4, i, ssbo.as_slice()),
            BufferClass::Uav => {
                self.put(5, i, ssbo.as_slice());
                self.put(4, i, ssbo.as_slice());
            }
            BufferClass::Cbv => {
                let urange = len.min(self.limits.uniform) & !3;
                let ubo = self.make(g, 6, Some(Data::Buffer { addr, range: urange, format: vk::Format::UNDEFINED }));
                self.put(6, i, ubo.as_slice());
            }
        }
        // The raw twin views the same bytes.
        self.put(4, i + RAW_TWIN, ssbo.as_slice());
        if class == BufferClass::Uav {
            self.put(5, i + RAW_TWIN, ssbo.as_slice());
        }
        if let Some(t) = texel.filter(|_| class != BufferClass::Cbv) {
            let b = if class == BufferClass::Srv { 2 } else { 3 };
            let unit = u64::from(t.bytes.max(1));
            let trange = len.min(self.limits.texels * unit);
            let trange = trange - trange % unit;
            if trange >= unit {
                let blob = self.make(g, b, Some(Data::Buffer { addr, range: trange, format: t.format }));
                self.put(b, i, blob.as_slice());
            }
        }
        // A constant view has no title address in the tables (its reads go through binding 6).
        self.set_table(i, stride_word, if class == BufferClass::Cbv { 0 } else { title_address });
    }

    /// Slot `i` shows image view `view` (sampled when `srv`, else storage).
    pub fn image_view(&self, g: &Gpu, i: u32, srv: bool, view: vk::ImageView, layout: vk::ImageLayout) {
        self.null_view(i);
        let b = if srv { 0 } else { 1 };
        let blob = self.make(g, b, Some(Data::Image { view, layout }));
        self.put(b, i, blob.as_slice());
        use ash::vk::Handle;
        if i < COUNTS[b as usize] {
            self.shown.set(i, view.as_raw());
        }
    }

    /// The image view slot `i` shows (`None`: a buffer view, a structure or nothing).
    #[inline]
    /// The image views that stopped being shown by a slot since the last call (some may be
    /// shown by another slot still).
    pub fn take_left(&self) -> Vec<u64> {
        std::mem::take(&mut *self.left.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn shows(&self, i: u32) -> Option<vk::ImageView> {
        use ash::vk::Handle;
        Some(self.shown.get(i)).filter(|&v| v != 0).map(vk::ImageView::from_raw)
    }

    /// Slot `i` reads null from now on if it shows one of `views` (about to be destroyed). True
    /// when it did.
    pub fn null_if_shows(&self, i: u32, views: &[vk::ImageView]) -> bool {
        let shown = self.shows(i).is_some_and(|v| views.contains(&v));
        if shown {
            self.null_view(i);
        }
        shown
    }

    /// Whether slot `i` is a view-table entry's (the title's shaders index those by the entry
    /// number their records carry; the other slots are named by the host's tables only).
    #[inline]
    pub fn is_entry(i: u32) -> bool {
        (VIEWS_AT..VIEWS_AT + vkshader::emit::VIEW_ENTRIES).contains(&i)
    }

    /// Sampler `i` of set 1.
    pub fn sampler(&self, g: &Gpu, i: u32, s: vk::Sampler) {
        if i >= SAMPLERS {
            debug_assert!(false, "sampler {i} past the heap");
            return;
        }
        let mut out = [0u8; DESC_MAX];
        let n = self.sampler_size as usize;
        // SAFETY: the sampler is alive; the output has the sampler descriptor's size.
        unsafe {
            g.db.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLER).data(vk::DescriptorDataEXT { p_sampler: &s }), &mut out[..n]);
            self.samplers.write(self.sampler_offset + u64::from(i) * self.sampler_size, &out[..n]);
        }
    }

    /// The top-level structure addresses' buffer (set 0 binding 7).
    pub fn rtas_table(&self, g: &Gpu, addr: vk::DeviceAddress, range: u64) {
        let blob = self.make(g, 4, Some(Data::Buffer { addr, range, format: vk::Format::UNDEFINED }));
        // SAFETY: binding 7 is one storage buffer descriptor of binding 4's size.
        unsafe { self.resources.write(self.rtas_offset, blob.as_slice()) };
    }

    /// Index `i`'s stride word and title address in the tables (indices past the table: none).
    #[inline]
    pub fn set_table(&self, i: u32, stride_word: u32, title_address: u64) {
        if i >= SLOT_STRIDES_COUNT {
            return;
        }
        // SAFETY: inside the tables buffer (index checked).
        unsafe {
            self.tables.write(u64::from(i) * 4, &stride_word.to_le_bytes());
            self.tables.write(u64::from(VIEW_ADDRESSES) + u64::from(i) * 8, &title_address.to_le_bytes());
        }
    }

    /// View-table entry `e`'s size in bytes (buffer views a shader bounds by it).
    #[inline]
    pub fn set_entry_size(&self, e: u32, bytes: u64) {
        let index = VIEWS_AT + e;
        if index >= RAW_TWIN - 1 - NULL_RUN {
            return;
        }
        let word = bytes.min(u64::from(u32::MAX & !3)) as u32;
        // SAFETY: inside the sizes table (entry checked).
        unsafe { self.tables.write(u64::from(VIEW_SIZES) + u64::from(e) * 4, &word.to_le_bytes()) };
    }

    /// Placed table entry `e` (the translator's `PLACED_KEYS`): the record's words `w0`, `w1` and
    /// the heap index of its descriptor; `w1` = 0 empties it.
    pub fn set_placed(&self, e: u32, w0: u32, w1: u32, index: u32) {
        if e >= vkshader::emit::PLACED_TABLE_ENTRIES {
            return;
        }
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&w0.to_le_bytes());
        bytes[4..8].copy_from_slice(&w1.to_le_bytes());
        bytes[8..12].copy_from_slice(&index.to_le_bytes());
        // SAFETY: inside the placed table (entry checked).
        unsafe { self.tables.write(u64::from(vkshader::emit::PLACED_KEYS) + u64::from(e) * 16, &bytes) };
    }

    /// Placed table entry `e` as the shaders read it: the record's words, the descriptor's heap
    /// index, and whether that descriptor is a sampled image (diagnostics: reads mapped memory).
    pub fn placed_row(&self, e: u32) -> ([u32; 3], bool) {
        let at = vkshader::emit::PLACED_KEYS as usize + (e % vkshader::emit::PLACED_TABLE_ENTRIES) as usize * 16;
        // SAFETY: inside the mapped tables buffer (entry wrapped).
        let w = unsafe { std::ptr::read_unaligned(self.tables.ptr.add(at).cast::<[u32; 3]>()) };
        let n = self.size[0] as usize;
        let shown = w[2] < COUNTS[0] && {
            // SAFETY: slot `w[2]` of binding 0 of the mapped resource descriptors (checked).
            let d = unsafe { std::slice::from_raw_parts(self.resources.ptr.add((self.offset[0] + u64::from(w[2]) * self.size[0]) as usize), n) };
            d != &self.null[0].as_slice()[..n]
        };
        (w, shown)
    }

    /// Placed shape `n`'s row: first element offset (low, high), bytes, stride word.
    pub fn set_shape_row(&self, n: u32, row: [u32; 4]) {
        if n >= VIEW_SHAPE_ROWS {
            return;
        }
        let mut bytes = [0u8; 16];
        for (k, w) in row.iter().enumerate() {
            bytes[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
        // SAFETY: inside the shapes table (row checked).
        unsafe { self.tables.write(u64::from(VIEW_SHAPES) + u64::from(n) * 16, &bytes) };
    }

    /// The descriptor buffers' bindings for `vkCmdBindDescriptorBuffersEXT` (buffer 0: resources,
    /// buffer 1: samplers).
    pub fn bindings(&self) -> [vk::DescriptorBufferBindingInfoEXT<'static>; 2] {
        [
            vk::DescriptorBufferBindingInfoEXT::default().address(self.resources.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
            vk::DescriptorBufferBindingInfoEXT::default().address(self.samplers.addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
        ]
    }

    /// Destroys the heap (no GPU work may use it any more).
    pub fn destroy(self, g: &Gpu) {
        // SAFETY: the caller's contract.
        unsafe {
            g.dev.destroy_descriptor_set_layout(self.sets[0], None);
            g.dev.destroy_descriptor_set_layout(self.sets[1], None);
        }
        g.destroy(self.resources);
        g.destroy(self.samplers);
        g.destroy(self.tables);
    }
}

/// What a descriptor is made of.
#[derive(Clone, Copy)]
enum Data {
    Buffer { addr: vk::DeviceAddress, range: u64, format: vk::Format },
    Image { view: vk::ImageView, layout: vk::ImageLayout },
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slot shows the last view written to it; a slot past the heap shows nothing.
    #[test]
    fn a_slot_shows_what_was_last_written() {
        let s = Shown::new(8);
        assert_eq!(s.get(3), 0);
        s.set(3, 0x10);
        s.set(3, 0x20);
        assert_eq!(s.get(3), 0x20);
        s.set(3, 0);
        assert_eq!(s.get(3), 0);
        s.set(8, 0x30);
        assert_eq!(s.get(8), 0);
    }

    /// The title writes the same entries again and again (per-frame tables): the list of an
    /// image's slots stays within twice the slots that show it, whatever the number of writes.
    /// (The book this replaces pushed one element per write, for the image's whole life.)
    #[test]
    fn the_slots_of_an_image_stay_bounded_whatever_the_writes() {
        let shown = Shown::new(4096);
        let mut at = ShownAt::default();
        // 100,000 writes of one view over 8 slots, in turn.
        for n in 0..100_000u32 {
            let slot = 100 + n % 8;
            shown.set(slot, 7);
            at.add(slot, |s| shown.get(s) == 7);
        }
        assert!(at.len() <= 2 * 8 + SLOTS_SLACK, "{} slots kept for 8 shown", at.len());
        // Every slot that shows the view is in the list.
        for slot in 100..108 {
            assert!(at.slots().contains(&slot));
        }
    }

    /// Slots that show something else since leave the list when it is tidied; none that still
    /// shows the image is lost.
    #[test]
    fn slots_rewritten_since_leave_the_list() {
        let shown = Shown::new(1 << 16);
        let mut at = ShownAt::default();
        // The view moves over 10,000 slots: each is written, then given to another view.
        for slot in 0..10_000u32 {
            shown.set(slot, 7);
            at.add(slot, |s| shown.get(s) == 7);
            if slot % 100 != 0 {
                shown.set(slot, 9);
            }
        }
        let live: Vec<u32> = (0..10_000).filter(|&s| shown.get(s) == 7).collect();
        assert_eq!(live.len(), 100);
        assert!(live.iter().all(|s| at.slots().contains(s)), "a slot that shows the image left its list");
        assert!(at.len() <= 2 * live.len() + SLOTS_SLACK + 2, "{} slots kept for {} shown", at.len(), live.len());
    }

    #[test]
    fn entry_slots_are_the_view_table_range() {
        assert!(!Heap::is_entry(VIEWS_AT - 1));
        assert!(Heap::is_entry(VIEWS_AT));
        assert!(Heap::is_entry(VIEWS_AT + vkshader::emit::VIEW_ENTRIES - 1));
        assert!(!Heap::is_entry(VIEWS_AT + vkshader::emit::VIEW_ENTRIES));
    }
}
