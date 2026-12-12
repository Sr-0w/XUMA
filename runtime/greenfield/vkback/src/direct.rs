//! Pass B, direct descriptors (docs/xuma/pass-b.md): the constants shared with the translator
//! (vkshader `emit::shader`, checked by lib.rs `t255_tests`), the switches, and the tests of a
//! record and an index that the shaders, the renderer and the PE side must make alike.

use crate::RAW_TWIN;

/// Pass B (vkshader `VIEWS_AT`, `VIEW_ENTRIES`, `VIRT_SLOTS`; checked by `t255_tests`): host index of
/// view-table entry 0, how many entries fit, and the virtual slots' address range.
pub const VIEWS_AT: u32 = xuma_vkshader::emit::VIEWS_AT;
pub const VIEW_ENTRIES: u32 = xuma_vkshader::emit::VIEW_ENTRIES;
pub const VIRT_SLOTS: u64 = xuma_vkshader::emit::VIRT_SLOTS;

/// Pass B item 2 (vkshader `VIEW_SIZES`, `VIEW_SHAPES`, `VIEW_SHAPE_ROWS`): the t255 buffer's
/// tables a shader reads a buffer view by address with: the bytes of each view-table entry's
/// buffer view, and a row per shape of views of placed memory.
pub(crate) const VIEW_SIZES: u64 = xuma_vkshader::emit::VIEW_SIZES as u64;
pub(crate) const VIEW_SHAPES: u64 = xuma_vkshader::emit::VIEW_SHAPES as u64;
pub(crate) const VIEW_SHAPE_ROWS: u32 = xuma_vkshader::emit::VIEW_SHAPE_ROWS;

/// Where in the t255 buffer the bytes of the buffer view at host index `index` are kept: a
/// view-table entry's own index only (title slots have no size entry: their buffer views are
/// read by the record's own address and shape, or through a descriptor).
#[inline(always)]
pub(crate) fn view_size_at(index: u32) -> Option<u64> {
    entry_index(index).then(|| VIEW_SIZES + u64::from(index - VIEWS_AT) * 4)
}

/// A view's bytes as its size entry holds them (a view of 4 GiB or more is bounded at 4 GiB less
/// a dword: no title buffer view is that long, and a shader's byte offset has 32 bits).
#[inline(always)]
pub(crate) fn view_size_word(len: u64) -> u32 {
    len.min(u64::from(u32::MAX & !3)) as u32
}

/// The row of shape `shape` in `VIEW_SHAPES` (vkshader's layout): the first element's byte
/// offset from the record's address, the view's bytes, its stride word. Zeros for a shape that is
/// no buffer view (a texture, a ray-tracing structure). The same decoding as a placed buffer
/// view's slot write (slotwrite.rs `write_slot`, bufview.rs `write_buffer_view_at`).
pub(crate) fn shape_row(shape: &frame::views::Shape) -> [u32; 4] {
    let (unordered, resource, rest) = shape;
    if resource[0] != 1 || rest[1] == crate::viewdesc::SRV_STRUCTURE {
        return [0; 4];
    }
    let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let words: &[u32; 10] = rest[..10].try_into().expect("a shape has 14 view words");
    let (first, num, stride, raw) = crate::viewdesc::buffer(!*unordered, words);
    let format = rest[0];
    // Format 39 (R32_TYPELESS) reads raw, flag or not (slotwrite.rs).
    let raw = raw || format == 39;
    let (esize, entry) = if raw {
        (4u64, 1u32)
    } else if stride != 0 && format == 0 {
        (u64::from(stride), stride)
    } else {
        let b = crate::fmt::dxgi(format, false).map_or(4, |f| f.1);
        (u64::from(b), b | crate::fmt::view_kind(format))
    };
    let off = first.saturating_mul(esize);
    let len = num.saturating_mul(esize).min(rsize.saturating_sub(off));
    [off as u32, (off >> 32) as u32, view_size_word(len), entry]
}

/// Whether a placed view of shape `shape` is a buffer view whose every access a direct shader
/// makes by address (raw or structured: no format the driver converts). Typed buffer views and
/// textures keep a host descriptor.
pub fn shape_by_address(shape: &frame::views::Shape) -> bool {
    let (_, resource, rest) = shape;
    if resource[0] != 1 || rest[1] == crate::viewdesc::SRV_STRUCTURE {
        return false;
    }
    let words: &[u32; 10] = rest[..10].try_into().expect("a shape has 14 view words");
    let (_, _, stride, raw) = crate::viewdesc::buffer(!shape.0, words);
    xuma_vkshader::emit::buffer_view_by_address(rest[0], stride, raw)
}

/// Pass B item 2: whether a slot's record names a buffer view a direct shader reads by address
/// alone, so that the host writes nothing at the slot: a constant buffer view named whole (kind
/// 1), or a view of placed memory whose shape is such a buffer view (`by_address`: per shape
/// number, `VulkanBackend::shape_direct`).
#[inline(always)]
pub fn record_by_address(words: [u32; 3], by_address: &[bool]) -> bool {
    if words[0] != frame::views::VIEW_TAG {
        return false;
    }
    match words[2] >> 30 {
        1 => true,
        2 => by_address.get(((words[2] >> 8) & 0x3f_ffff) as usize).copied().unwrap_or(false),
        _ => false,
    }
}

/// Pass B step 2 (`BOXON_DIRECT_SKIP=1`, with `BOXON_DIRECT_DESC=1`; vkback only, no translation
/// change): a title heap slot holding a view-table entry's record is not written (direct shaders
/// read the entry's own descriptor); its in-list reads run the slot hooks on the entry's index.
pub fn direct_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| direct_desc() && std::env::var("BOXON_DIRECT_SKIP").is_ok_and(|v| v == "1"))
}

/// Pass B: the view-table entry a slot's record words name, if the shaders reach it directly
/// (tag, kind 0, inside the virtual range): the same test as vkshader's `heap_index`.
#[inline(always)]
pub fn direct_entry(words: [u32; 3]) -> Option<u32> {
    (words[0] == frame::views::VIEW_TAG && words[2] >> 30 == 0 && words[1] < VIEW_ENTRIES).then_some(words[1])
}

/// Pass B: whether host index `index` is a view-table entry's own (`VIEWS_AT + i`, `i <
/// VIEW_ENTRIES`). The indices after the last entry, right below the raw twins, are the heap's
/// null run and null slot (vkshader `NULL_RUN`, `set_view_heap_limit`) and are never written.
#[inline(always)]
pub fn entry_index(index: u32) -> bool {
    index >= VIEWS_AT && index - VIEWS_AT < VIEW_ENTRIES
}

/// Pass B: the view-table entry whose virtual slot `addr` is (`VIRT_SLOTS + 32 i`), in direct mode.
#[inline(always)]
pub fn virtual_entry(addr: u64) -> Option<u32> {
    (direct_desc() && addr >= VIRT_SLOTS && addr < VIRT_SLOTS + u64::from(VIEW_ENTRIES) * 32 && (addr - VIRT_SLOTS) % 32 == 0).then(|| ((addr - VIRT_SLOTS) / 32) as u32)
}

/// Pass B diagnostic: descriptor writes at view-table entry indices (`VIEWS_AT..RAW_TWIN`, and their
/// raw twins), since start; logged with the step-2 line.
pub static VIRTUAL_DESC_WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline(always)]
pub fn note_virtual_desc(index: u32) {
    let i = if index >= RAW_TWIN { index - RAW_TWIN } else { index };
    if entry_index(i) {
        VIRTUAL_DESC_WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Pass B, direct descriptors (`BOXON_DIRECT_DESC=1`, as vkshader `direct_desc`).
pub fn direct_desc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BOXON_DIRECT_DESC").is_ok_and(|v| v == "1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The last index below the raw twins is the heap's null slot, and the `NULL_RUN` indices
    /// below it are null too (the translator clamps a table's slot once to the run's first,
    /// vkshader `table_index`): no entry has any of them, in the record test (`direct_entry`) or
    /// in the index test (`entry_index`), and no title heap slot reaches them.
    #[test]
    fn no_entry_takes_the_heaps_null_slot() {
        let null_slot = RAW_TWIN - 1;
        let run = xuma_vkshader::emit::NULL_RUN;
        assert_eq!(xuma_vkshader::emit::VKBACK_RAW_VIEWS - 1, null_slot);
        assert_eq!(xuma_vkshader::emit::VIEW_ENTRIES, VIEW_ENTRIES, "one null run for the renderer and the PE side");
        // (Between the entries and the null run: the render core's inline views.)
        assert_eq!(VIEWS_AT + VIEW_ENTRIES + xuma_vkshader::emit::INLINE_VIEWS, null_slot - run, "the entries and the inline views end where the null run starts");
        assert!((null_slot - run..=null_slot).all(|i| !entry_index(i)));
        assert!(entry_index(VIEWS_AT + VIEW_ENTRIES - 1) && !entry_index(VIEWS_AT + VIEW_ENTRIES) && entry_index(VIEWS_AT) && !entry_index(VIEWS_AT - 1) && !entry_index(RAW_TWIN));
        assert!(1_245_184 <= VIEWS_AT, "the title's heap slots stay below the entries and the null run (`with_dev` refuses more)");
        let tag = frame::views::VIEW_TAG;
        assert_eq!(direct_entry([tag, VIEW_ENTRIES - 1, 7]), Some(VIEW_ENTRIES - 1));
        assert_eq!(direct_entry([tag, VIEW_ENTRIES, 7]), None, "the entry that would sit on the null run keeps the slot path");
        assert_eq!(direct_entry([tag, 3, 1 << 30]), None, "a constant buffer view named whole is no entry");
        assert_eq!(direct_entry([0, 3, 7]), None);
    }

    /// A buffer resource of `bytes` bytes and a view of it: (unordered, resource, view words).
    fn shape(unordered: bool, bytes: u64, format: u32, first: u64, num: u32, stride: u32, raw: bool) -> frame::views::Shape {
        let mut resource = [0u32; 14];
        resource[0] = 1;
        (resource[4], resource[5]) = (bytes as u32, (bytes >> 32) as u32);
        let mut rest = [0u32; 14];
        (rest[0], rest[1]) = (format, 1);
        if unordered {
            // D3D12_BUFFER_UAV at word 2: FirstElement, NumElements, StructureByteStride, CounterOffsetInBytes, Flags.
            (rest[2], rest[3], rest[4], rest[5], rest[8]) = (first as u32, (first >> 32) as u32, num, stride, u32::from(raw));
        } else {
            // D3D12_BUFFER_SRV at word 4: FirstElement, NumElements, StructureByteStride, Flags.
            (rest[4], rest[5], rest[6], rest[7], rest[8]) = (first as u32, (first >> 32) as u32, num, stride, u32::from(raw));
        }
        (unordered, resource, rest)
    }

    /// Pass B item 2: a shape's row is what a placed buffer view's slot write makes of the same
    /// words (first element, bytes bounded by the resource, stride word), and only raw and
    /// structured views are read by address alone. The same vectors as xuma-gpu-vk's
    /// `descriptor::views` test of its own decoding of the rule.
    #[test]
    fn a_shapes_row_and_its_kind_follow_the_views_description() {
        // A raw view of 12 dwords from dword 2 of a 64-byte buffer.
        let raw = shape(false, 64, 39, 2, 12, 0, true);
        assert_eq!(shape_row(&raw), [8, 0, 48, 1]);
        assert!(shape_by_address(&raw));
        // A structured view (stride 24) that runs past its resource: bounded by it.
        let structured = shape(true, 100, 0, 1, 10, 24, false);
        assert_eq!(shape_row(&structured), [24, 0, 76, 24]);
        assert!(shape_by_address(&structured));
        // A typed view (R32G32B32A32_FLOAT, 16 bytes an element): a row, but it keeps its descriptor.
        let typed = shape(false, 1024, 2, 0, 8, 0, false);
        assert_eq!(shape_row(&typed)[..3], [0, 0, 128]);
        assert!(!shape_by_address(&typed));
        // A texture's shape and a ray-tracing structure's view: no row.
        let mut texture = raw;
        texture.1[0] = 3;
        assert_eq!(shape_row(&texture), [0; 4]);
        assert!(!shape_by_address(&texture));
        let mut structure = raw;
        structure.2[1] = crate::viewdesc::SRV_STRUCTURE;
        assert_eq!(shape_row(&structure), [0; 4]);
        assert!(!shape_by_address(&structure));
        // Records: a constant buffer view named whole always; a placed one by its shape's flag.
        let tag = frame::views::VIEW_TAG;
        let flags = [false, true, false];
        assert!(record_by_address([tag, 0x1000, 1 << 30], &flags));
        assert!(record_by_address([tag, 0x1000, 2 << 30 | 1 << 8], &flags));
        assert!(!record_by_address([tag, 0x1000, 2 << 30 | 2 << 8], &flags));
        assert!(!record_by_address([tag, 0x1000, 2 << 30 | 7 << 8], &flags), "a shape with no row yet");
        assert!(!record_by_address([tag, 5, 3], &flags), "a view-table entry");
        assert!(!record_by_address([0, 0x1000, 1 << 30], &flags), "no tag");
        // An entry's size lies at its entry number, not its host index.
        assert_eq!(view_size_at(VIEWS_AT + 3), Some(VIEW_SIZES + 12));
        assert_eq!(view_size_at(VIEWS_AT - 1), None);
        assert_eq!(view_size_word(1 << 33), u32::MAX & !3);
    }
}
