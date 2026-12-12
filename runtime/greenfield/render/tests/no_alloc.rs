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

/// The counter is process-wide: the tests that read it run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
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

mod list {
    use super::{allocs, SERIAL};
    use ash::vk;
    use ash::vk::Handle;
    use frame::decode::Call;
    use xuma_render::entries::BufferRes;
    use xuma_render::front::{Catalog, ListBuilder, PipelineEntry};
    use xuma_render::push::{PushCtx, PushProgram, StageInterface};
    use xuma_render::tape::TapePool;

    struct Cat(PipelineEntry);
    impl Catalog for Cat {
        fn pipeline(&self, id: u64) -> Option<&PipelineEntry> {
            (id == 1).then_some(&self.0)
        }
        fn view_heap_start(&self, _: u64) -> Option<u64> {
            Some(0)
        }
        fn buffer(&self, _: u64) -> Option<BufferRes> {
            None
        }
        fn locate(&self, _: u64, _: u64) -> Option<(vk::Buffer, u64)> {
            None
        }
        fn push_ctx(&self) -> PushCtx {
            PushCtx::default()
        }
        fn target(&self, _: u64, _: &[u32; 6], _: bool) -> Option<xuma_render::front::TargetInfo> {
            None
        }
        fn image(&self, _: u64) -> Option<xuma_render::front::ImageRef> {
            None
        }
        fn signature(&self, _: u64) -> Option<&xuma_render::front::Signature> {
            None
        }
    }

    /// Rules 1 and 2 on the list builder: a warm builder turns 10,000 dispatches with changing
    /// constants into a tape without one allocation.
    #[test]
    fn a_warm_list_builder_does_not_allocate() {
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[('s', 255)], user_words: &[(0, 0, 0, 0)], user_dwords: 1 }]).unwrap();
        let cat = Cat(PipelineEntry { pipeline: vk::Pipeline::from_raw(5), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::COMPUTE, push, threads: [64, 1, 1], vertex_slots: 0, restart: false, stages: vk::ShaderStageFlags::COMPUTE, cached: true, stores: Default::default() });
        let consts: Vec<Call<'static>> = (0..10_000u32).map(|i| Call::ComputeConstant { slot: 0, value: i, offset: 0 }).collect();
        let dispatch = Call::Dispatch { x: 8, y: 8, z: 1 };
        let mut pool = TapePool::default();
        let mut b = ListBuilder::default();
        for round in 0..2 {
            b.begin(pool.take(), 1, 0);
            let before = allocs();
            for c in &consts {
                b.call(c, &cat, None);
                b.call(&dispatch, &cat, None);
            }
            let n = allocs() - before;
            if round == 1 {
                assert_eq!(n, 0, "a warm builder allocated while taking 10,000 dispatches");
            }
            pool.give(b.finish());
        }
    }
}
