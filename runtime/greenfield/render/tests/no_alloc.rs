//! Design rule 1 (render-core.md): no allocation per draw. A counting allocator checks that a
//! warm tape (from the pool) takes a list's draws without allocating, and that a record naming
//! a view already made costs no allocation either.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use frame::views::{View, ViewTable, VIEW_TAG};
use xuma_render::tape::{MemBarrier, Op, TapePool};
use xuma_render::views::{DescriptorWriter, Lookup, ViewCache, ViewRef};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards to the system allocator, counting.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn allocs() -> u64 {
    ALLOCS.load(Ordering::Relaxed)
}

/// A list of `draws` draws, each with its push constants, a barrier every 16.
fn fill(pool: &mut TapePool, draws: u32) -> xuma_render::tape::Tape {
    let mut t = pool.take();
    let b = MemBarrier {
        src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
        dst_access: vk::AccessFlags2::SHADER_READ,
    };
    for d in 0..draws {
        t.push_constants(vk::PipelineLayout::null(), 0, &d.to_le_bytes());
        t.op(Op::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 });
        if d % 16 == 0 {
            t.barrier(&[b], &[]);
        }
    }
    t
}

struct Null;
impl DescriptorWriter for Null {
    fn write(&mut self, _: u32, _: ViewRef<'_>) -> bool {
        true
    }
    fn null(&mut self, _: u32) {}
}

#[test]
fn warm_paths_do_not_allocate() {
    // Tapes: the first list warms the pool's tape; the second of the same shape allocates nothing.
    let mut pool = TapePool::default();
    let t = fill(&mut pool, 10_000);
    pool.give(t);
    let before = allocs();
    let t = fill(&mut pool, 10_000);
    assert_eq!(allocs() - before, 0, "a warm tape allocated while taking 10,000 draws");
    pool.give(t);

    // Views: a record whose entry is made costs no allocation, however often it is read.
    let mut table = ViewTable::default();
    table.entries.push((View::Shader { resource: 1, desc: None }, 4));
    let mut cache = ViewCache::new(0, 64, 1000, 64);
    let mut w = Null;
    cache.entry_changed(0, 4, &table.entries[0].0, &mut w);
    let words = [VIEW_TAG, 0, 4];
    let inline = [VIEW_TAG, 9, 0x4000_0010];
    let _ = cache.inline_slot(inline, ViewRef::Constant { address: 0x10_0000, size: 256 }, 1, &mut w);
    let before = allocs();
    for v in 0..100_000 {
        assert_eq!(cache.slot_of(words, &table, v, &mut w), Lookup::Slot(0));
        assert_eq!(cache.inline_slot(inline, ViewRef::Constant { address: 0x10_0000, size: 256 }, v, &mut w), Lookup::Slot(1000));
    }
    assert_eq!(allocs() - before, 0, "reading views already made allocated");
}
