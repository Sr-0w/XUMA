//! Pass B, direct descriptors (docs/xuma/pass-b.md): the constants shared with the translator
//! (vkshader `emit::shader`, checked by lib.rs `t255_tests`), the switches, and the tests of a
//! record and an index that the shaders, the renderer and the PE side must make alike.

use crate::RAW_TWIN;

/// Pass B (vkshader `VIEWS_AT`, `VIEW_ENTRIES`, `VIRT_SLOTS`; checked by `t255_tests`): host index of
/// view-table entry 0, how many entries fit, and the virtual slots' address range.
pub const VIEWS_AT: u32 = 0x14_0000;
pub const VIEW_ENTRIES: u32 = RAW_TWIN - VIEWS_AT - 1;
pub const VIRT_SLOTS: u64 = 0x7e00_0000_0000;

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
/// VIEW_ENTRIES`). The index after the last entry, right below the raw twins, is the heap's null
/// slot (vkshader `set_view_heap_limit`) and is never written.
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

    /// The last index below the raw twins is the heap's null slot: no entry has it, in the
    /// record test (`direct_entry`) or in the index test (`entry_index`).
    #[test]
    fn no_entry_takes_the_heaps_null_slot() {
        let null_slot = RAW_TWIN - 1;
        assert_eq!(boxon_vkshader::emit::VKBACK_RAW_VIEWS - 1, null_slot);
        assert!(!entry_index(null_slot));
        assert!(entry_index(null_slot - 1) && entry_index(VIEWS_AT) && !entry_index(VIEWS_AT - 1) && !entry_index(RAW_TWIN));
        let tag = frame::views::VIEW_TAG;
        assert_eq!(direct_entry([tag, VIEW_ENTRIES - 1, 7]), Some(VIEW_ENTRIES - 1));
        assert_eq!(direct_entry([tag, VIEW_ENTRIES, 7]), None, "the entry that would sit on the null slot keeps the slot path");
        assert_eq!(direct_entry([tag, 3, 1 << 30]), None, "a constant buffer view named whole is no entry");
        assert_eq!(direct_entry([0, 3, 7]), None);
    }
}
