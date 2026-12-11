//! A title list turned into a tape: the list's own state (pipeline, roots, heap), nothing shared
//! written (design rule 3), nothing resolved again that did not change (rule 2).
//!
//! What a list needs from outside (pipelines made, heaps, buffers, the title window) comes
//! through a read-only [`Catalog`]. While lists are built, nothing writes it: the front thread
//! changes it between Executes only, so every list of an Execute can be built on its own worker.
//!
//! Per draw or dispatch the builder writes: the pipeline bind when the pipeline changed, the push
//! block when its words changed, and the call. Nothing else.

use ash::vk;
use frame::decode::Call;
use frame::d3d::ResBarrier;

use crate::barrier;
use crate::entries::BufferRes;
use crate::push::{PUSH_WORDS, PushCtx, PushProgram, Roots};
use crate::tape::{MemBarrier, Op, Tape};

/// A pipeline ready to bind.
pub struct PipelineEntry {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub point: vk::PipelineBindPoint,
    pub push: PushProgram,
    /// A compute program's group size.
    pub threads: [u32; 3],
    /// Graphics: the vertex buffer slots the pipeline reads (bit per slot).
    pub vertex_slots: u16,
}

/// What lists read of the renderer's state.
pub trait Catalog: Sync {
    fn pipeline(&self, id: u64) -> Option<&PipelineEntry>;
    /// A shader-visible view heap's start address (None: not a view heap).
    fn view_heap_start(&self, id: u64) -> Option<u64>;
    fn buffer(&self, id: u64) -> Option<BufferRes>;
    /// The window buffer and offset of title bytes `[address, address + len)` (one buffer).
    fn locate(&self, address: u64, len: u64) -> Option<(vk::Buffer, u64)>;
    /// The block's values that are not the list's (bias, zero buffer, tables).
    fn push_ctx(&self) -> PushCtx;
}

/// What a list left out, counted (rule 5): calls this build does not handle yet, and references
/// to objects it does not know.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListStats {
    pub dispatches: u64,
    pub barriers: u64,
    pub copies: u64,
    pub pushes: u64,
    pub binds: u64,
    pub graphics_pending: u64,
    pub unknown_pipeline: u64,
    pub unknown_buffer: u64,
    pub other_pending: u64,
}

/// One list being built.
pub struct ListBuilder {
    pub tape: Tape,
    compute: Roots,
    graphics: Roots,
    pipeline: u64,
    heap_start: u64,
    bound: vk::Pipeline,
    offsets_for: vk::PipelineLayout,
    last_push: [u32; PUSH_WORDS],
    last_push_len: u8,
    last_push_layout: vk::PipelineLayout,
    pub stats: ListStats,
}

impl Default for ListBuilder {
    fn default() -> Self {
        Self {
            tape: Tape::default(),
            compute: Roots::default(),
            graphics: Roots::default(),
            pipeline: 0,
            heap_start: 0,
            bound: vk::Pipeline::null(),
            offsets_for: vk::PipelineLayout::null(),
            last_push: [0; PUSH_WORDS],
            last_push_len: 0,
            last_push_layout: vk::PipelineLayout::null(),
            stats: ListStats::default(),
        }
    }
}

/// Root constants from their bytes, without allocating (at most a slot's dwords).
#[inline]
fn words_of(bytes: &[u8], out: &mut [u32; crate::push::ROOT_DWORDS]) -> usize {
    let n = (bytes.len() / 4).min(out.len());
    for (k, c) in bytes.chunks_exact(4).take(n).enumerate() {
        out[k] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    n
}

impl ListBuilder {
    /// Starts a list into `tape` (a pooled one): the state a list begins with.
    pub fn begin(&mut self, tape: Tape, initial_pipeline: u64) {
        self.tape = tape;
        self.compute.reset();
        self.graphics.reset();
        self.pipeline = initial_pipeline;
        self.heap_start = 0;
        self.bound = vk::Pipeline::null();
        self.offsets_for = vk::PipelineLayout::null();
        self.last_push_len = 0;
        self.last_push_layout = vk::PipelineLayout::null();
        self.stats = ListStats::default();
    }

    /// One call of the list.
    pub fn call(&mut self, call: &Call<'_>, cat: &dyn Catalog) {
        let mut w = [0u32; crate::push::ROOT_DWORDS];
        match call {
            Call::SetPipeline(id) => self.pipeline = *id,
            Call::Heaps(heaps) => {
                if let Some(s) = heaps.iter().find_map(|&h| cat.view_heap_start(h)) {
                    self.heap_start = s;
                }
            }
            Call::ComputeConstant { slot, value, offset } => {
                self.compute.set_constants(*slot, *offset, &[*value]);
            }
            Call::GraphicsConstant { slot, value, offset } => {
                self.graphics.set_constants(*slot, *offset, &[*value]);
            }
            Call::ComputeConstants { slot, values, offset, .. } => {
                let n = words_of(values, &mut w);
                self.compute.set_constants(*slot, *offset, &w[..n]);
            }
            Call::GraphicsConstants { slot, values, offset, .. } => {
                let n = words_of(values, &mut w);
                self.graphics.set_constants(*slot, *offset, &w[..n]);
            }
            Call::ComputeTable { slot, handle } => {
                self.compute.set_table(*slot, *handle);
            }
            Call::GraphicsTable { slot, handle } => {
                self.graphics.set_table(*slot, *handle);
            }
            Call::ComputeView { slot, address } => {
                self.compute.set_view(*slot, *address);
            }
            Call::GraphicsView { slot, address } => {
                self.graphics.set_view(*slot, *address);
            }
            Call::Dispatch { x, y, z } => self.dispatch(*x, *y, *z, cat),
            Call::Barrier(list) => self.barrier(list),
            Call::CopyBufferRegion { dst, dst_offset, src, src_offset, len } => self.copy(*dst, *dst_offset, *src, *src_offset, *len, cat),
            Call::Draw { .. }
            | Call::DrawIndexed { .. }
            | Call::DispatchMesh { .. }
            | Call::DispatchMeshX { .. }
            | Call::Targets { .. }
            | Call::ClearRtv { .. }
            | Call::ClearDsv { .. } => self.stats.graphics_pending += 1,
            Call::Viewports(_) | Call::Scissors(_) | Call::Topology(_) | Call::StencilRef(_) | Call::BlendFactor(_) | Call::DepthBounds { .. } => {
                // Graphics state: the graphics step.
            }
            Call::IndexBuffer(_) | Call::VertexBuffers { .. } => {}
            Call::ListClose => {}
            _ => self.stats.other_pending += 1,
        }
    }

    /// Binds the current pipeline when it changed; the pipeline, or None (counted) if unknown.
    #[inline]
    fn bind<'c>(&mut self, cat: &'c dyn Catalog, point: vk::PipelineBindPoint) -> Option<&'c PipelineEntry> {
        let Some(p) = cat.pipeline(self.pipeline).filter(|p| p.point == point) else {
            self.stats.unknown_pipeline += 1;
            return None;
        };
        if self.bound != p.pipeline {
            self.tape.op(Op::BindPipeline { point, pipeline: p.pipeline });
            self.bound = p.pipeline;
            self.stats.binds += 1;
        }
        if self.offsets_for != p.layout {
            // Sets 0 and 1: the resource and sampler descriptor buffers, from their starts.
            self.tape.descriptor_offsets(point, p.layout, 0, &[0, 0]);
            self.offsets_for = p.layout;
        }
        Some(p)
    }

    /// The push block for `p` from `roots`, written only when its words changed.
    #[inline]
    fn push(&mut self, p: &PipelineEntry, compute: bool, threads_x: u32, cat: &dyn Catalog) {
        let mut ctx = cat.push_ctx();
        ctx.heap_start = self.heap_start;
        ctx.threads_x = threads_x;
        let mut block = [0u32; PUSH_WORDS];
        let roots = if compute { &self.compute } else { &self.graphics };
        p.push.fill(roots, &ctx, &mut block);
        let len = p.push.len;
        if len == 0 {
            return;
        }
        if self.last_push_layout == p.layout && self.last_push_len == len && self.last_push[..len as usize] == block[..len as usize] {
            return;
        }
        let bytes: &[u8] = bytemuck_words(&block[..len as usize]);
        self.tape.push_constants(p.layout, 0, bytes);
        self.last_push = block;
        self.last_push_len = len;
        self.last_push_layout = p.layout;
        self.stats.pushes += 1;
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32, cat: &dyn Catalog) {
        let Some(p) = self.bind(cat, vk::PipelineBindPoint::COMPUTE) else { return };
        let threads_x = x.saturating_mul(p.threads[0]);
        self.push(p, true, threads_x, cat);
        self.tape.op(Op::Dispatch { x, y, z });
        self.stats.dispatches += 1;
    }

    fn barrier(&mut self, list: &[ResBarrier]) {
        let mut m: Option<MemBarrier> = None;
        for b in list {
            match *b {
                ResBarrier::Transition { before, after, .. } => barrier::merge(&mut m, barrier::transition(before, after)),
                ResBarrier::Uav { .. } => barrier::merge(&mut m, barrier::uav()),
                // Aliasing: the memory's previous user done before the next starts.
                ResBarrier::Aliasing { .. } | ResBarrier::Other(_) => barrier::merge(&mut m, barrier::transition(0, 0)),
            }
        }
        if let Some(m) = m {
            self.tape.barrier(&[m], &[]);
            self.stats.barriers += 1;
        }
    }

    fn copy(&mut self, dst: u64, dst_offset: u64, src: u64, src_offset: u64, len: u64, cat: &dyn Catalog) {
        let (Some(d), Some(s)) = (cat.buffer(dst), cat.buffer(src)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let (Some((db, doff)), Some((sb, soff))) = (cat.locate(d.address + dst_offset, len), cat.locate(s.address + src_offset, len)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        self.tape.copy_buffer(sb, db, &[vk::BufferCopy { src_offset: soff, dst_offset: doff, size: len }]);
        self.stats.copies += 1;
    }

    /// The finished tape (the builder is ready for the next list).
    pub fn finish(&mut self) -> Tape {
        std::mem::take(&mut self.tape)
    }
}

/// `u32` words as bytes (little-endian host).
#[inline]
fn bytemuck_words(w: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and a stricter alignment than u8; the length is in bytes.
    unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), std::mem::size_of_val(w)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::push::StageInterface;
    use ash::vk::Handle;

    struct Cat {
        p: PipelineEntry,
    }

    impl Catalog for Cat {
        fn pipeline(&self, id: u64) -> Option<&PipelineEntry> {
            (id == 7).then_some(&self.p)
        }
        fn view_heap_start(&self, id: u64) -> Option<u64> {
            (id == 3).then_some(0x1000)
        }
        fn buffer(&self, id: u64) -> Option<BufferRes> {
            (id == 9).then_some(BufferRes { address: 0x10_0000, size: 4096 })
        }
        fn locate(&self, address: u64, _len: u64) -> Option<(vk::Buffer, u64)> {
            Some((vk::Buffer::from_raw(1), address))
        }
        fn push_ctx(&self) -> PushCtx {
            PushCtx { bias: 0x2000_0000_0000, zero: 0x99, tables: 0x55, ..Default::default() }
        }
    }

    fn cat() -> Cat {
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 0, 0), (1, 1, 2, 0)], user_dwords: 2 }]).unwrap();
        Cat { p: PipelineEntry { pipeline: vk::Pipeline::from_raw(5), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::COMPUTE, push, threads: [64, 1, 1], vertex_slots: 0 } }
    }

    #[test]
    fn a_dispatch_loop_binds_once_and_pushes_only_changes() {
        let c = cat();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7);
        b.call(&Call::Heaps(vec![3]), &c);
        b.call(&Call::ComputeTable { slot: 1, handle: 0x1000 + 64 }, &c);
        for i in 0..100 {
            b.call(&Call::ComputeConstant { slot: 0, value: i / 10, offset: 0 }, &c);
            b.call(&Call::Dispatch { x: 4, y: 1, z: 1 }, &c);
        }
        assert_eq!(b.stats.dispatches, 100);
        assert_eq!(b.stats.binds, 1, "one bind for a hundred dispatches of one pipeline");
        assert_eq!(b.stats.pushes, 10, "a push only when the constant changed");
        let t = b.finish();
        match t.ops[t.ops.iter().position(|o| matches!(o, Op::Push { .. })).unwrap()] {
            Op::Push { bytes, .. } => {
                let w: Vec<u32> = t.bytes[bytes.start as usize..(bytes.start + bytes.len) as usize].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                assert_eq!(w, [0, 64], "constant, then the table's byte offset from the heap's start");
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn barriers_merge_per_call_and_unknowns_are_counted() {
        let c = cat();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 1);
        b.call(&Call::Barrier(vec![ResBarrier::Uav { resource: 1 }, ResBarrier::Transition { resource: 2, subresource: 0, before: 0x8, after: 0x80, flags: 0 }]), &c);
        b.call(&Call::Dispatch { x: 1, y: 1, z: 1 }, &c);
        b.call(&Call::CopyBufferRegion { dst: 9, dst_offset: 0, src: 4, src_offset: 0, len: 16 }, &c);
        b.call(&Call::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }, &c);
        assert_eq!(b.stats.barriers, 1);
        assert_eq!(b.finish().mem_barriers.len(), 1);
        assert_eq!((b.stats.unknown_pipeline, b.stats.unknown_buffer, b.stats.graphics_pending), (1, 1, 1));
    }
}
