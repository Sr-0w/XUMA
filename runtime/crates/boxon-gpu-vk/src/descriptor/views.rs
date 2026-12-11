//! The view table: every distinct view in use, and the record words that name one
//! (tag, index, generation; or the view whole for constant buffer views and views of placed
//! memory). Split from descriptor.rs.

use super::*;

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `BOXON_VIEW_INLINE=0`: every view is an entry, as before.
pub(super) struct Views {
    /// Each entry's view and generation.
    pub(super) list: Vec<(View, u32)>,
    pub(super) index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    pub(super) by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    pub(super) free: Vec<u32>,
    /// Entries freed at a present number, reusable only once the GPU cannot read their descriptor
    /// any more (pass B: shaders read an entry's own descriptor, written in place; reusing it while
    /// earlier frames' work is in flight hands that work another view: device loss, vk117).
    pub(super) cooling: std::collections::VecDeque<(u64, u32)>,
    /// The shapes of views of placed memory, and where each is.
    pub(super) shapes: Vec<Shape>,
    pub(super) shape_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
pub(super) static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    cooling: std::collections::VecDeque::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
});
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// The tag word of a view record (`VIEW_TAG`), for the standalone binding.
pub(crate) fn view_tag() -> u32 {
    VIEW_TAG
}

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
pub(super) const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
pub(super) const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
pub(super) const CONSTANT: u32 = 1;
pub(super) const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
pub(super) const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
pub(super) const PLACED_ADDRESS_BITS: u32 = 40;
pub(super) const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// How many shapes a record can name. With direct descriptors (pass B item 2) a shader finds a
/// placed buffer view's first element, bytes and stride in the host's shape rows
/// (boxon-vkshader `VIEW_SHAPE_ROWS`): a shape past them is a view-table entry instead.
fn shape_limit() -> usize {
    #[cfg(all(windows, feature = "vklive"))]
    if super::direct_desc() {
        return SHAPES.min(boxon_vkshader::emit::VIEW_SHAPE_ROWS as usize);
    }
    SHAPES
}

/// Pass B item 2: per shape number, whether it is a buffer view every access of which a direct
/// shader makes by address (`shape_by_address`): the heap sync does not send the slots of such
/// records (no lock on that path: one flag per shape row).
pub(super) static SHAPE_BY_ADDRESS: [std::sync::atomic::AtomicBool; 1 << 16] = [const { std::sync::atomic::AtomicBool::new(false) }; 1 << 16];
const _: () = assert!(SHAPE_BY_ADDRESS.len() == boxon_vkshader::emit::VIEW_SHAPE_ROWS as usize);

/// Whether `shape` is a raw or structured buffer view (boxon-vkshader
/// `buffer_view_by_address`, the rule vkback's `direct::shape_by_address` applies to the same
/// words): a buffer resource (dimension 1), not a ray-tracing structure's view (11), and the
/// view's format, stride and raw flag as its description words hold them.
pub(super) fn shape_by_address((unordered, resource, rest): &Shape) -> bool {
    if resource[0] != 1 || rest[1] == 11 {
        return false;
    }
    let words: &[u32; 10] = rest[..10].try_into().expect("a shape has 14 view words");
    let (stride, raw) = super::range::buffer_stride_raw(*unordered, words);
    boxon_vkshader::emit::buffer_view_by_address(rest[0], stride, raw)
}

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
pub(super) type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `BOXON_VIEW_INLINE=0`
/// makes every view a table entry, as before.
/// Pass B: placed views as table entries (`BOXON_DIRECT_PLACED=1` with `BOXON_DIRECT_DESC=1`, off).
/// Off by default since vk109: the title makes ~780k distinct placed views in 3 minutes (frame-ring
/// memory), entries are never freed and the virtual range fills; needs a release rule first.
fn direct_placed() -> bool {
    #[cfg(all(windows, feature = "vklive"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        return super::direct_desc() && *ON.get_or_init(|| boxon_core::env::var_os("BOXON_DIRECT_PLACED").is_some_and(|v| v == "1"));
    }
    #[cfg(not(all(windows, feature = "vklive")))]
    false
}

/// Pass B: placed views made table entries since the start.
pub(crate) static PLACED_ENTRIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::enabled_unless_zero("BOXON_VIEW_INLINE"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
pub(super) static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
pub(super) fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
pub(super) fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
pub(super) fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
pub(super) fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address. The resource description's
/// filler words are not part of it (`crate::resource::without_filler`):
/// the title leaves stack garbage there, and every new value made a new
/// shape (569 shapes became 321,829 in twelve minutes of play, each a
/// record nobody would name again). A view read back from its record has
/// them zeroed, as the texture it names is keyed anyway.
pub(super) fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, crate::resource::without_filler(resource), rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
pub(super) fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    pub(super) fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= shape_limit() {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        if (at as usize) < SHAPE_BY_ADDRESS.len() && shape_by_address(&shape) {
            SHAPE_BY_ADDRESS[at as usize].store(true, std::sync::atomic::Ordering::Release);
        }
        #[cfg(all(windows, feature = "vklive"))]
        live_shape(at, &shape);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    pub(super) fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// Freed entries whose last possible reader completed on the GPU (CONTRACTS.md C4): an entry
    /// freed during title frame `at` may be read by work up to that frame's end (present `at + 1`),
    /// so it is released once the renderer reports frame `at + 1` done (`umem::gpu_done_frame`),
    /// never after a count of presents. Its virtual slot is nulled then, not at the forget: work
    /// already submitted keeps reading the view it was recorded with.
    pub(crate) fn release_cooled(&mut self) {
        let done = umem::gpu_done_frame();
        while self.cooling.front().is_some_and(|&(at, _)| done > at) {
            let (_, i) = self.cooling.pop_front().unwrap();
            #[cfg(all(windows, feature = "vklive"))]
            live_release(i);
            self.free.push(i);
        }
    }

    /// The record words of `view` as a table entry, if it has one.
    pub(super) fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    pub(super) fn entry(&mut self, view: View) -> [u32; 2] {
        self.release_cooled();
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                #[cfg(all(windows, feature = "vklive"))]
                live_entry(i, self.list[i as usize].1, &view);
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
pub(super) fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) if direct_placed() => {
                // Pass B (direct descriptors): a placed view is a table entry too, keyed by its
                // address and shape without the filler words (the title's stack garbage), so the
                // shaders reach its own descriptor; entries live as long as the run (a view names
                // an address, valid across remaps, as the console's descriptor). A full virtual
                // range keeps the inline record (slot path).
                let key = View::Placed(*unordered, crate::resource::without_filler(resource), *desc);
                if let Some(words) = views_read().entry_of(&key) {
                    return words;
                }
                let mut v = views_write();
                if (v.list.len() as u32) < boxon_vkshader::emit::VIEW_ENTRIES || !v.free.is_empty() {
                    PLACED_ENTRIES.fetch_add(1, Relaxed);
                    return v.entry(key);
                }
                drop(v);
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    let known = views_read().shape_index.get(&shape).copied();
                    if let Some(shape) = known.or_else(|| views_write().shape(shape)) {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| views_write().shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        let words = placed_words(shape, address);
                        // The new render core makes the view's texture and descriptor from this
                        // (it reads no slots): told at each naming, in stream order.
                        #[cfg(all(windows, feature = "vklive"))]
                        if crate::xuma_render() {
                            crate::record::view_table(crate::record::Entry::ViewPlaced, &[&words[0] as &dyn crate::record::Arg, &words[1]]);
                        }
                        return words;
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

pub(super) fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}


#[cfg(test)]
mod release_tests {
    use super::*;

    /// Pass B item 2: which shapes of placed views are buffer views read by address alone, by
    /// this side's decoding (the windows crate's layouts) of the same vectors as vkback's
    /// `direct::tests::a_shapes_row_and_its_kind_follow_the_views_description`.
    #[test]
    fn raw_and_structured_buffer_shapes_are_read_by_address() {
        let shape = |unordered: bool, format: u32, stride: u32, raw: bool| -> Shape {
            let mut resource = [0u32; 14];
            resource[0] = 1;
            let mut rest = [0u32; 14];
            (rest[0], rest[1]) = (format, 1);
            if unordered {
                (rest[5], rest[8]) = (stride, u32::from(raw));
            } else {
                (rest[7], rest[8]) = (stride, u32::from(raw));
            }
            (unordered, resource, rest)
        };
        assert!(shape_by_address(&shape(false, 39, 0, true)), "a raw shader view");
        assert!(shape_by_address(&shape(true, 0, 24, false)), "a structured unordered view");
        assert!(shape_by_address(&shape(true, 39, 0, false)), "R32_TYPELESS reads raw, flag or not");
        assert!(!shape_by_address(&shape(false, 2, 0, false)), "a typed view keeps its descriptor");
        let mut texture = shape(false, 39, 0, true);
        texture.1[0] = 3;
        assert!(!shape_by_address(&texture));
        let mut structure = shape(false, 39, 0, true);
        structure.2[1] = 11;
        assert!(!shape_by_address(&structure));
    }

    /// CONTRACTS.md C4: an entry freed during title frame `at` stays out of reuse until the
    /// renderer reports frame `at + 1` done on the GPU, whatever the number of presents.
    #[test]
    fn a_freed_entry_is_reused_only_after_its_frame_completed_on_the_gpu() {
        let mut v = Views {
            list: Vec::new(),
            index: std::collections::BTreeMap::new(),
            by_resource: std::collections::BTreeMap::new(),
            free: Vec::new(),
            cooling: std::collections::VecDeque::new(),
            shapes: Vec::new(),
            shape_index: std::collections::BTreeMap::new(),
        };
        // The published frame is process-wide and only grows (other tests publish theirs, queue.rs T13):
        // this test's frame lies above whatever was published.
        let _frames = crate::FRAME_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let at = umem::gpu_done_frame() + 1_000_000;
        v.cooling.push_back((at, 3));
        umem::set_gpu_done_frame(at);
        v.release_cooled();
        assert!(v.free.is_empty(), "the frame's own work may still read it");
        umem::set_gpu_done_frame(at + 1);
        v.release_cooled();
        assert_eq!(v.free, vec![3]);
    }
}
