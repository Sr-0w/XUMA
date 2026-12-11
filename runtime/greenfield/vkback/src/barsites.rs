//! `VKB_BARRIER_SITES=1` (debug): every pipeline barrier recorded, counted by the code that asked for
//! it and by its destination (stages, accesses), reported with the window line. RGP showed ~2,800
//! barriers a frame where the sync counters see ~800 (vk435): this says where the rest come from
//! and which of them name indirect reads or every stage (the ones this driver writes back and
//! invalidates the L2 for).

use ash::vk;
use std::collections::HashMap;
use std::panic::Location;
use std::sync::{Mutex, OnceLock};

type Key = (&'static Location<'static>, u64, u64);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::envc!("VKB_BARRIER_SITES").is_ok_and(|v| v == "1"))
}

fn sites() -> &'static Mutex<HashMap<Key, u64>> {
    static S: OnceLock<Mutex<HashMap<Key, u64>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// One barrier recorded at `at` with destination `dst` (stages, accesses).
pub(crate) fn note(at: &'static Location<'static>, dst_stages: u64, dst_access: u64) {
    if on() {
        *sites().lock().unwrap_or_else(|e| e.into_inner()).entry((at, dst_stages, dst_access)).or_default() += 1;
    }
}

/// A sync2 dependency's destinations, one note per barrier in it.
pub(crate) fn note_dependency(at: &'static Location<'static>, di: &vk::DependencyInfo<'_>) {
    if !on() {
        return;
    }
    // SAFETY: the counts and pointers of a DependencyInfo the caller built from slices.
    unsafe {
        for i in 0..di.memory_barrier_count as usize {
            let m = &*di.p_memory_barriers.add(i);
            note(at, m.dst_stage_mask.as_raw(), m.dst_access_mask.as_raw());
        }
        for i in 0..di.buffer_memory_barrier_count as usize {
            let m = &*di.p_buffer_memory_barriers.add(i);
            note(at, m.dst_stage_mask.as_raw(), m.dst_access_mask.as_raw());
        }
        for i in 0..di.image_memory_barrier_count as usize {
            let m = &*di.p_image_memory_barriers.add(i);
            note(at, m.dst_stage_mask.as_raw(), m.dst_access_mask.as_raw());
        }
    }
}

/// The window's counts by site, most first, then cleared (None when off or empty).
pub(crate) fn report() -> Option<String> {
    if !on() {
        return None;
    }
    let mut m = std::mem::take(&mut *sites().lock().unwrap_or_else(|e| e.into_inner()));
    if m.is_empty() {
        return None;
    }
    let total: u64 = m.values().sum();
    let mut v: Vec<(Key, u64)> = m.drain().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    let indirect = vk::PipelineStageFlags2::DRAW_INDIRECT.as_raw() | vk::PipelineStageFlags2::ALL_COMMANDS.as_raw() | vk::PipelineStageFlags2::ALL_GRAPHICS.as_raw();
    let heavy: u64 = v.iter().filter(|((_, s, a), _)| s & indirect != 0 || a & vk::AccessFlags2::INDIRECT_COMMAND_READ.as_raw() != 0).map(|(_, n)| n).sum();
    let mut out = format!("  barriers by site (VKB_BARRIER_SITES): {total} this window, {heavy} with indirect reads or every stage in their destination;");
    for ((at, s, a), n) in v.iter().take(20) {
        out += &format!(" {}:{} dst {:?} / {:?} x{n};", at.file().rsplit(['/', '\\']).next().unwrap_or(""), at.line(), vk::PipelineStageFlags2::from_raw(*s), vk::AccessFlags2::from_raw(*a));
    }
    Some(out)
}
