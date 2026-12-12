//! A title list as Vulkan commands, recorded later on any thread.
//!
//! The renderer turns a title list into a [`Tape`] (what to bind, draw, copy, which barriers),
//! then a worker replays the tape into a command buffer ([`Tape::record`]). A tape is plain data:
//! `Send`, no Vulkan structure with pointers in it (those are built at replay), so lists move to
//! the workers as they are and every list is recorded independently of the others.
//!
//! Layout: one `Vec<Op>` of small fixed-size ops; variable-size payloads (push constant bytes,
//! barriers, copy regions, rendering passes) live in side vectors the ops index, so recording a
//! tape walks one array and never allocates.

use ash::vk;

/// A range of a side vector: `[start, start + len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    #[inline]
    pub(crate) fn of<T>(v: &[T], s: Span) -> &[T] {
        &v[s.start as usize..(s.start + s.len) as usize]
    }
}

/// A memory barrier (`VkMemoryBarrier2` without its pointer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemBarrier {
    pub src_stage: vk::PipelineStageFlags2,
    pub src_access: vk::AccessFlags2,
    pub dst_stage: vk::PipelineStageFlags2,
    pub dst_access: vk::AccessFlags2,
}

/// An image barrier (`VkImageMemoryBarrier2` without its pointer; no queue family transfer).
#[derive(Clone, Copy, Debug)]
pub struct ImageBarrier {
    pub mem: MemBarrier,
    pub old_layout: vk::ImageLayout,
    pub new_layout: vk::ImageLayout,
    pub image: vk::Image,
    pub range: vk::ImageSubresourceRange,
}

/// One colour or depth attachment of a rendering pass.
#[derive(Clone, Copy)]
pub struct Attachment {
    pub view: vk::ImageView,
    pub layout: vk::ImageLayout,
    pub load: vk::AttachmentLoadOp,
    pub store: vk::AttachmentStoreOp,
    pub clear: vk::ClearValue,
}

/// A dynamic rendering pass: its area, colour attachments (a span of `attachments`) and depth.
#[derive(Clone, Copy)]
pub struct Pass {
    pub area: vk::Rect2D,
    pub colors: Span,
    pub depth: Option<Attachment>,
    pub stencil: bool,
    /// Layers of the pass (the fewest of its attachments' views; 1 without attachments): a
    /// shader that picks a layer of a layered target reaches it.
    pub layers: u32,
}

/// One command. Every variant is small and `Copy`; the large payloads are spans.
#[derive(Clone, Copy)]
pub enum Op {
    BindPipeline { point: vk::PipelineBindPoint, pipeline: vk::Pipeline },
    /// Push constant bytes (a span of `bytes`) at `offset` of the layout's range.
    Push { layout: vk::PipelineLayout, offset: u32, bytes: Span },
    /// Descriptor buffer offsets of sets `first..` of `layout` (a span of `offsets`; buffer
    /// indices 0, 1, ... in order).
    DescriptorOffsets { point: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, offsets: Span },
    /// The embedded immutable samplers of set `set` of `layout` (the pipelines' static samplers).
    EmbeddedSamplers { point: vk::PipelineBindPoint, layout: vk::PipelineLayout, set: u32 },
    BeginPass(u32),
    EndPass,
    /// Viewports and scissors with their count (the pipelines take both as dynamic state).
    Viewports(Span),
    Scissors(Span),
    Topology(vk::PrimitiveTopology),
    PrimitiveRestart(bool),
    StencilRef(u32),
    BlendConstants([f32; 4]),
    DepthBounds(f32, f32),
    /// Vertex buffers from slot `first` (a span of `vertex_buffers`: buffer, offset, size, stride).
    VertexBuffers { first: u32, buffers: Span },
    /// Clear a colour image's subresources (outside a pass; the image in `GENERAL`).
    ClearColor { image: vk::Image, value: vk::ClearColorValue, range: vk::ImageSubresourceRange },
    ClearDepth { image: vk::Image, value: vk::ClearDepthStencilValue, range: vk::ImageSubresourceRange },
    /// Clear attachments of the open pass (a span of `clears`: attachment, value, rect).
    ClearAttachments(Span),
    DrawMesh { x: u32, y: u32, z: u32 },
    /// Indirect draws with a count read by the GPU (at most `max`).
    DrawIndirectCount { buffer: vk::Buffer, offset: u64, count: vk::Buffer, count_offset: u64, max: u32, stride: u32 },
    DrawIndexedIndirectCount { buffer: vk::Buffer, offset: u64, count: vk::Buffer, count_offset: u64, max: u32, stride: u32 },
    DrawMeshIndirectCount { buffer: vk::Buffer, offset: u64, count: vk::Buffer, count_offset: u64, max: u32, stride: u32 },
    IndexBuffer { buffer: vk::Buffer, offset: u64, kind: vk::IndexType },
    Draw { vertices: u32, instances: u32, first_vertex: u32, first_instance: u32 },
    DrawIndexed { indices: u32, instances: u32, first_index: u32, vertex_offset: i32, first_instance: u32 },
    DrawIndirect { buffer: vk::Buffer, offset: u64, count: u32, stride: u32 },
    DrawIndexedIndirect { buffer: vk::Buffer, offset: u64, count: u32, stride: u32 },
    Dispatch { x: u32, y: u32, z: u32 },
    DispatchIndirect { buffer: vk::Buffer, offset: u64 },
    /// Memory barriers and image barriers (spans of `mem_barriers`, `image_barriers`).
    Barrier { mem: Span, images: Span },
    CopyBuffer { src: vk::Buffer, dst: vk::Buffer, regions: Span },
    /// Buffer to image regions (a span of `image_regions`), the image in `GENERAL`.
    CopyToImage { src: vk::Buffer, dst: vk::Image, regions: Span },
    /// Image to buffer regions (a span of `image_regions`).
    CopyFromImage { src: vk::Image, dst: vk::Buffer, regions: Span },
    /// Image to image regions (a span of `image_copies`), both in `GENERAL`.
    CopyImage { src: vk::Image, dst: vk::Image, regions: Span },
    /// A multisampled image resolved into a single-sampled one (regions: a span of
    /// `image_copies`, read as resolve regions), both in `GENERAL`.
    ResolveImage { src: vk::Image, dst: vk::Image, regions: Span },
    Fill { buffer: vk::Buffer, offset: u64, size: u64, value: u32 },
    /// Bytes (a span of `bytes`) the GPU writes into a buffer at its place (query results).
    UpdateBytes { buffer: vk::Buffer, offset: u64, bytes: Span },
    /// A small write of the GPU into a buffer (a title label: 4 or 8 bytes).
    Update { buffer: vk::Buffer, offset: u64, data: [u8; 8], len: u8 },
    /// ExecuteIndirect through device-generated commands (`generated[at]`): the rewrite pass
    /// (with its pipeline and layout), then, once the title's pipeline and state are bound, the
    /// execution.
    IndirectPass { at: u32, pipeline: vk::Pipeline, layout: vk::PipelineLayout },
    IndirectExecute(u32),
    /// A query reset and begun, and ended (a probe frame's statistics), outside any pass.
    QueryBegin { pool: vk::QueryPool, query: u32 },
    QueryEnd { pool: vk::QueryPool, query: u32 },
    /// Ray-tracing builds and copies (`rt[at]`), planned by the front.
    Rt(u32),
    /// An epoch's start (after a barrier, outside any pass): the ops placed there later
    /// (`prologues[k]`; `u32::MAX`: none). Filled in place, so placing ops at an epoch's start
    /// moves nothing.
    Prologue(u32),
}

/// Ops placed at an epoch's start: indirect rewrite passes (`pre`, contiguous), then the ops that
/// follow them once (`pre_tail`: their barrier, the compute state put back).
#[derive(Clone, Copy, Debug)]
pub struct Prologue {
    pub passes: Span,
    pub tail: Span,
}

/// A list's commands and their payloads.
#[derive(Default)]
pub struct Tape {
    pub ops: Vec<Op>,
    pub bytes: Vec<u8>,
    pub offsets: Vec<vk::DeviceSize>,
    pub viewports: Vec<vk::Viewport>,
    pub scissors: Vec<vk::Rect2D>,
    pub mem_barriers: Vec<MemBarrier>,
    pub image_barriers: Vec<ImageBarrier>,
    pub regions: Vec<vk::BufferCopy>,
    pub image_regions: Vec<vk::BufferImageCopy>,
    pub image_copies: Vec<vk::ImageCopy>,
    pub vertex_buffers: Vec<(vk::Buffer, u64, u64, u64)>,
    pub clears: Vec<(vk::ClearAttachment, vk::ClearRect)>,
    pub passes: Vec<Pass>,
    pub attachments: Vec<Attachment>,
    pub generated: Vec<crate::indirect::Generated>,
    pub rt: Vec<crate::rt::RtRecord>,
    pub prologues: Vec<Prologue>,
    pub pre: Vec<Op>,
    pub pre_tail: Vec<Op>,
}

// SAFETY: every field is plain data: Vulkan handles are integers and the structures kept here
// (`Viewport`, `Rect2D`, `BufferCopy`, `ClearValue`, flags) hold no pointers. A tape is read by
// one worker at a time.
unsafe impl Send for Tape {}
// SAFETY: as above; a tape is never written while it is shared.
unsafe impl Sync for Tape {}

#[inline]
fn push_span<T: Copy>(v: &mut Vec<T>, items: &[T]) -> Span {
    let start = v.len() as u32;
    v.extend_from_slice(items);
    Span { start, len: items.len() as u32 }
}

impl Tape {
    pub fn clear(&mut self) {
        self.ops.clear();
        self.bytes.clear();
        self.offsets.clear();
        self.viewports.clear();
        self.scissors.clear();
        self.mem_barriers.clear();
        self.image_barriers.clear();
        self.regions.clear();
        self.image_regions.clear();
        self.image_copies.clear();
        self.vertex_buffers.clear();
        self.clears.clear();
        self.passes.clear();
        self.attachments.clear();
        self.generated.clear();
        self.rt.clear();
        self.prologues.clear();
        self.pre.clear();
        self.pre_tail.clear();
    }

    /// Marks an epoch's start; its index in `ops`.
    #[inline]
    pub fn epoch_mark(&mut self) -> usize {
        self.ops.push(Op::Prologue(u32::MAX));
        self.ops.len() - 1
    }

    /// Places `pass` at the epoch marked at `mark`, after the passes already placed there. The
    /// first one also places the ops `tail` records (into `ops`, then moved to the prologue's
    /// tail: only those few ops move). An epoch's passes are placed while it is the current one,
    /// so they are contiguous in `pre`.
    pub fn place_at_epoch(&mut self, mark: usize, pass: Op, tail: impl FnOnce(&mut Tape)) {
        match self.ops[mark] {
            Op::Prologue(k) if k != u32::MAX => {
                let p = &mut self.prologues[k as usize];
                debug_assert_eq!((p.passes.start + p.passes.len) as usize, self.pre.len(), "an epoch's passes are contiguous");
                self.pre.push(pass);
                p.passes.len += 1;
            }
            _ => {
                let passes = push_span(&mut self.pre, &[pass]);
                let n = self.ops.len();
                tail(self);
                let start = self.pre_tail.len() as u32;
                self.pre_tail.extend(self.ops.drain(n..));
                let len = self.pre_tail.len() as u32 - start;
                let k = self.prologues.len() as u32;
                self.prologues.push(Prologue { passes, tail: Span { start, len } });
                self.ops[mark] = Op::Prologue(k);
            }
        }
    }

    /// The ops in the order they run: each prologue's ops in place of its mark.
    pub fn flat(&self) -> impl Iterator<Item = &Op> + '_ {
        self.ops.iter().flat_map(move |o| {
            let (a, b): (&[Op], &[Op]) = match *o {
                Op::Prologue(u32::MAX) => (&[], &[]),
                Op::Prologue(k) => {
                    let p = self.prologues[k as usize];
                    (Span::of(&self.pre, p.passes), Span::of(&self.pre_tail, p.tail))
                }
                _ => (std::slice::from_ref(o), &[]),
            };
            a.iter().chain(b.iter())
        })
    }

    #[inline]
    pub fn op(&mut self, op: Op) {
        self.ops.push(op);
    }

    #[inline]
    pub fn push_constants(&mut self, layout: vk::PipelineLayout, offset: u32, bytes: &[u8]) {
        let bytes = push_span(&mut self.bytes, bytes);
        self.ops.push(Op::Push { layout, offset, bytes });
    }

    #[inline]
    pub fn descriptor_offsets(&mut self, point: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, offsets: &[vk::DeviceSize]) {
        let offsets = push_span(&mut self.offsets, offsets);
        self.ops.push(Op::DescriptorOffsets { point, layout, first, offsets });
    }

    #[inline]
    pub fn viewports(&mut self, v: &[vk::Viewport]) {
        let s = push_span(&mut self.viewports, v);
        self.ops.push(Op::Viewports(s));
    }

    #[inline]
    pub fn scissors(&mut self, r: &[vk::Rect2D]) {
        let s = push_span(&mut self.scissors, r);
        self.ops.push(Op::Scissors(s));
    }

    /// Barriers; nothing when both lists are empty.
    #[inline]
    pub fn barrier(&mut self, mem: &[MemBarrier], images: &[ImageBarrier]) {
        if mem.is_empty() && images.is_empty() {
            return;
        }
        let mem = push_span(&mut self.mem_barriers, mem);
        let images = push_span(&mut self.image_barriers, images);
        self.ops.push(Op::Barrier { mem, images });
    }

    #[inline]
    pub fn copy_buffer(&mut self, src: vk::Buffer, dst: vk::Buffer, regions: &[vk::BufferCopy]) {
        let regions = push_span(&mut self.regions, regions);
        self.ops.push(Op::CopyBuffer { src, dst, regions });
    }

    #[inline]
    pub fn copy_to_image(&mut self, src: vk::Buffer, dst: vk::Image, regions: &[vk::BufferImageCopy]) {
        let regions = push_span(&mut self.image_regions, regions);
        self.ops.push(Op::CopyToImage { src, dst, regions });
    }

    /// Bytes the GPU writes at `offset` of `buffer` (a multiple of 4).
    pub fn update_bytes(&mut self, buffer: vk::Buffer, offset: u64, data: &[u8]) {
        let bytes = push_span(&mut self.bytes, data);
        self.ops.push(Op::UpdateBytes { buffer, offset, bytes });
    }

    #[inline]
    pub fn copy_from_image(&mut self, src: vk::Image, dst: vk::Buffer, regions: &[vk::BufferImageCopy]) {
        let regions = push_span(&mut self.image_regions, regions);
        self.ops.push(Op::CopyFromImage { src, dst, regions });
    }

    #[inline]
    pub fn copy_image(&mut self, src: vk::Image, dst: vk::Image, regions: &[vk::ImageCopy]) {
        let regions = push_span(&mut self.image_copies, regions);
        self.ops.push(Op::CopyImage { src, dst, regions });
    }

    #[inline]
    pub fn resolve_image(&mut self, src: vk::Image, dst: vk::Image, regions: &[vk::ImageCopy]) {
        let regions = push_span(&mut self.image_copies, regions);
        self.ops.push(Op::ResolveImage { src, dst, regions });
    }

    #[inline]
    pub fn vertex_buffers(&mut self, first: u32, buffers: &[(vk::Buffer, u64, u64, u64)]) {
        let buffers = push_span(&mut self.vertex_buffers, buffers);
        self.ops.push(Op::VertexBuffers { first, buffers });
    }

    #[inline]
    pub fn clear_attachments(&mut self, clears: &[(vk::ClearAttachment, vk::ClearRect)]) {
        if clears.is_empty() {
            return;
        }
        let s = push_span(&mut self.clears, clears);
        self.ops.push(Op::ClearAttachments(s));
    }

    /// Begins a rendering pass over `colors` and `depth`.
    pub fn begin_pass(&mut self, area: vk::Rect2D, colors: &[Attachment], depth: Option<Attachment>, stencil: bool) {
        self.begin_pass_layered(area, 1, colors, depth, stencil);
    }

    /// Begins a rendering pass of `layers` layers over `colors` and `depth`.
    pub fn begin_pass_layered(&mut self, area: vk::Rect2D, layers: u32, colors: &[Attachment], depth: Option<Attachment>, stencil: bool) {
        let colors = push_span(&mut self.attachments, colors);
        let n = self.passes.len() as u32;
        self.passes.push(Pass { area, colors, depth, stencil, layers: layers.max(1) });
        self.ops.push(Op::BeginPass(n));
    }

    /// Records the tape into `cb` (begun by the caller). `db`: the device's descriptor buffer
    /// functions, for [`Op::DescriptorOffsets`]. `scratch`: the recording thread's own (kept in
    /// its worker context), so a warm worker records without allocating.
    ///
    /// # Safety
    /// `cb` is in the recording state and used by this thread only; every handle in the tape is
    /// alive until the command buffer completes.
    pub unsafe fn record(&self, dev: &ash::Device, db: &ash::ext::descriptor_buffer::Device, mesh: &ash::ext::mesh_shader::Device, dgc: Option<&umem::vkext_dgc::Device>, rt: Option<&crate::rt::RtCtx>, crumbs: Option<(&crate::crumbs::Crumbs, u32)>, cb: vk::CommandBuffer, scratch: &mut Scratch) {
        let Scratch { colors, mems, imgs } = scratch;
        // Breadcrumbs (diagnostics): the id of the next command that does work.
        let mut step = crumbs.map(|(c, base)| (c, c.steps.keep(u64::from(base >> 16), (base >> 8) & 0xFF, self.steps())));
        for op in self.flat() {
            let marked = if step.is_some() && step_of(op).is_some() { step.as_mut().map(|(c, id)| (*c, std::mem::replace(id, *id + 1))) } else { None };
            if let Some((c, id)) = marked {
                // SAFETY: the caller's contract.
                unsafe { c.step(cb, id, false) };
            }
            // SAFETY: the caller's contract; each call's arguments come from this tape.
            unsafe {
                match *op {
                    Op::BindPipeline { point, pipeline } => dev.cmd_bind_pipeline(cb, point, pipeline),
                    Op::Push { layout, offset, bytes } => dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, offset, Span::of(&self.bytes, bytes)),
                    Op::DescriptorOffsets { point, layout, first, offsets } => {
                        let o = Span::of(&self.offsets, offsets);
                        let indices: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
                        db.cmd_set_descriptor_buffer_offsets(cb, point, layout, first, &indices[..o.len()], o);
                    }
                    Op::EmbeddedSamplers { point, layout, set } => db.cmd_bind_descriptor_buffer_embedded_samplers(cb, point, layout, set),
                    Op::BeginPass(n) => {
                        let p = &self.passes[n as usize];
                        colors.clear();
                        colors.extend(Span::of(&self.attachments, p.colors).iter().map(attachment));
                        let depth = p.depth.as_ref().map(attachment);
                        let mut info = vk::RenderingInfo::default().render_area(p.area).layer_count(p.layers).color_attachments(&colors);
                        if let Some(d) = depth.as_ref() {
                            info = info.depth_attachment(d);
                            if p.stencil {
                                info = info.stencil_attachment(d);
                            }
                        }
                        dev.cmd_begin_rendering(cb, &info);
                    }
                    Op::EndPass => dev.cmd_end_rendering(cb),
                    Op::Viewports(s) => dev.cmd_set_viewport_with_count(cb, Span::of(&self.viewports, s)),
                    Op::Scissors(s) => dev.cmd_set_scissor_with_count(cb, Span::of(&self.scissors, s)),
                    Op::Topology(t) => dev.cmd_set_primitive_topology(cb, t),
                    Op::PrimitiveRestart(on) => dev.cmd_set_primitive_restart_enable(cb, on),
                    Op::StencilRef(r) => dev.cmd_set_stencil_reference(cb, vk::StencilFaceFlags::FRONT_AND_BACK, r),
                    Op::BlendConstants(c) => dev.cmd_set_blend_constants(cb, &c),
                    Op::DepthBounds(a, b) => dev.cmd_set_depth_bounds(cb, a, b),
                    Op::VertexBuffers { first, buffers } => {
                        let v = Span::of(&self.vertex_buffers, buffers);
                        let mut bufs = [vk::Buffer::null(); 16];
                        let mut offs = [0u64; 16];
                        let mut sizes = [0u64; 16];
                        let mut strides = [0u64; 16];
                        let n = v.len().min(16);
                        for (k, &(b, o, sz, st)) in v.iter().take(n).enumerate() {
                            (bufs[k], offs[k], sizes[k], strides[k]) = (b, o, sz, st);
                        }
                        dev.cmd_bind_vertex_buffers2(cb, first, &bufs[..n], &offs[..n], Some(&sizes[..n]), Some(&strides[..n]));
                    }
                    Op::ClearColor { image, value, range } => dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &value, &[range]),
                    Op::ClearDepth { image, value, range } => dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &value, &[range]),
                    Op::ClearAttachments(s) => {
                        let c = Span::of(&self.clears, s);
                        for (a, r) in c {
                            dev.cmd_clear_attachments(cb, std::slice::from_ref(a), std::slice::from_ref(r));
                        }
                    }
                    Op::DrawMesh { x, y, z } => mesh.cmd_draw_mesh_tasks(cb, x, y, z),
                    Op::DrawIndirectCount { buffer, offset, count, count_offset, max, stride } => dev.cmd_draw_indirect_count(cb, buffer, offset, count, count_offset, max, stride),
                    Op::DrawIndexedIndirectCount { buffer, offset, count, count_offset, max, stride } => dev.cmd_draw_indexed_indirect_count(cb, buffer, offset, count, count_offset, max, stride),
                    Op::DrawMeshIndirectCount { buffer, offset, count, count_offset, max, stride } => mesh.cmd_draw_mesh_tasks_indirect_count(cb, buffer, offset, count, count_offset, max, stride),
                    Op::IndexBuffer { buffer, offset, kind } => dev.cmd_bind_index_buffer(cb, buffer, offset, kind),
                    Op::Draw { vertices, instances, first_vertex, first_instance } => dev.cmd_draw(cb, vertices, instances, first_vertex, first_instance),
                    Op::DrawIndexed { indices, instances, first_index, vertex_offset, first_instance } => {
                        dev.cmd_draw_indexed(cb, indices, instances, first_index, vertex_offset, first_instance)
                    }
                    Op::DrawIndirect { buffer, offset, count, stride } => dev.cmd_draw_indirect(cb, buffer, offset, count, stride),
                    Op::DrawIndexedIndirect { buffer, offset, count, stride } => dev.cmd_draw_indexed_indirect(cb, buffer, offset, count, stride),
                    Op::Dispatch { x, y, z } => dev.cmd_dispatch(cb, x, y, z),
                    Op::DispatchIndirect { buffer, offset } => dev.cmd_dispatch_indirect(cb, buffer, offset),
                    Op::Barrier { mem, images } => {
                        mems.clear();
                        mems.extend(Span::of(&self.mem_barriers, mem).iter().map(|m| {
                            vk::MemoryBarrier2::default().src_stage_mask(m.src_stage).src_access_mask(m.src_access).dst_stage_mask(m.dst_stage).dst_access_mask(m.dst_access)
                        }));
                        imgs.clear();
                        imgs.extend(Span::of(&self.image_barriers, images).iter().map(|b| {
                            vk::ImageMemoryBarrier2::default()
                                .src_stage_mask(b.mem.src_stage)
                                .src_access_mask(b.mem.src_access)
                                .dst_stage_mask(b.mem.dst_stage)
                                .dst_access_mask(b.mem.dst_access)
                                .old_layout(b.old_layout)
                                .new_layout(b.new_layout)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(b.image)
                                .subresource_range(b.range)
                        }));
                        dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mems).image_memory_barriers(&imgs));
                    }
                    Op::CopyBuffer { src, dst, regions } => dev.cmd_copy_buffer(cb, src, dst, Span::of(&self.regions, regions)),
                    Op::Fill { buffer, offset, size, value } => dev.cmd_fill_buffer(cb, buffer, offset, size, value),
                    Op::UpdateBytes { buffer, offset, bytes } => {
                        // vkCmdUpdateBuffer takes at most 65,536 bytes a call.
                        let all = Span::of(&self.bytes, bytes);
                        for (k, chunk) in all.chunks(65536).enumerate() {
                            dev.cmd_update_buffer(cb, buffer, offset + k as u64 * 65536, chunk);
                        }
                    }
                    Op::Update { buffer, offset, data, len } => dev.cmd_update_buffer(cb, buffer, offset, &data[..len as usize]),
                    Op::CopyToImage { src, dst, regions } => dev.cmd_copy_buffer_to_image(cb, src, dst, vk::ImageLayout::GENERAL, Span::of(&self.image_regions, regions)),
                    Op::CopyFromImage { src, dst, regions } => dev.cmd_copy_image_to_buffer(cb, src, vk::ImageLayout::GENERAL, dst, Span::of(&self.image_regions, regions)),
                    Op::CopyImage { src, dst, regions } => dev.cmd_copy_image(cb, src, vk::ImageLayout::GENERAL, dst, vk::ImageLayout::GENERAL, Span::of(&self.image_copies, regions)),
                    Op::ResolveImage { src, dst, regions } => {
                        for r in Span::of(&self.image_copies, regions) {
                            let region = vk::ImageResolve { src_subresource: r.src_subresource, src_offset: r.src_offset, dst_subresource: r.dst_subresource, dst_offset: r.dst_offset, extent: r.extent };
                            dev.cmd_resolve_image(cb, src, vk::ImageLayout::GENERAL, dst, vk::ImageLayout::GENERAL, &[region]);
                        }
                    }
                    Op::QueryBegin { pool, query } => {
                        dev.cmd_reset_query_pool(cb, pool, query, 1);
                        dev.cmd_begin_query(cb, pool, query, vk::QueryControlFlags::empty());
                    }
                    Op::QueryEnd { pool, query } => dev.cmd_end_query(cb, pool, query),
                    Op::IndirectPass { at, pipeline, layout } => self.generated[at as usize].record_pass(dev, cb, pipeline, layout),
                    // A tape with generated commands is only made by a builder that has them
                    // (`ListBuilder::dgc`), and recorded by the same worker.
                    // A tape with RT records is only made with the RT context (`Catalog::rt_record`).
                    // (`flat` yields a prologue's ops in its place.)
                    Op::Prologue(_) => {}
                    Op::Rt(at) => {
                        if let Some(c) = rt {
                            self.rt[at as usize].record(dev, c, cb, crumbs);
                        }
                    }
                    Op::IndirectExecute(at) => {
                        if let Some(f) = dgc {
                            self.generated[at as usize].record_execute(f, cb);
                        }
                    }
                }
                if let Some((c, id)) = marked {
                    c.step(cb, id, true);
                }
            }
        }
    }

    /// The tape's commands that do work, each with the pipeline bound for it.
    fn steps(&self) -> Vec<crate::crumbs::Step> {
        let (mut graphics, mut compute) = (0u64, 0u64);
        let mut out = Vec::new();
        for (op, o) in self.flat().enumerate() {
            if let Op::BindPipeline { point, pipeline } = *o {
                use ash::vk::Handle;
                *(if point == vk::PipelineBindPoint::COMPUTE { &mut compute } else { &mut graphics }) = pipeline.as_raw();
            }
            if let Some((what, bound, mut args)) = step_of(o) {
                if let Op::IndirectExecute(at) = *o {
                    let g = &self.generated[at as usize];
                    args = [g.max.into(), g.stream, g.count];
                }
                if let Op::IndirectPass { at, .. } = *o {
                    let g = &self.generated[at as usize];
                    args = [at.into(), g.slot.into(), g.max.into()];
                }
                let pipeline = match bound {
                    Bound::Graphics => graphics,
                    Bound::Compute => compute,
                    Bound::Nothing => 0,
                };
                out.push(crate::crumbs::Step { op: op as u32, what, pipeline, args });
            }
        }
        out
    }
}

/// Which pipeline a command runs.
enum Bound {
    Graphics,
    Compute,
    Nothing,
}

/// A command that does work on the GPU, for the breadcrumbs: its name, its pipeline, three numbers.
fn step_of(op: &Op) -> Option<(&'static str, Bound, [u64; 3])> {
    use ash::vk::Handle;
    use Bound::{Compute, Graphics, Nothing};
    Some(match *op {
        Op::ClearColor { image, .. } => ("clear color", Nothing, [image.as_raw(), 0, 0]),
        Op::ClearDepth { image, .. } => ("clear depth", Nothing, [image.as_raw(), 0, 0]),
        Op::DrawMesh { x, y, z } => ("draw mesh", Graphics, [x.into(), y.into(), z.into()]),
        Op::Draw { vertices, instances, first_vertex, .. } => ("draw", Graphics, [vertices.into(), instances.into(), first_vertex.into()]),
        Op::DrawIndexed { indices, instances, first_index, .. } => ("draw indexed", Graphics, [indices.into(), instances.into(), first_index.into()]),
        Op::DrawIndirect { offset, count, stride, .. } => ("draw indirect", Graphics, [offset, count.into(), stride.into()]),
        Op::DrawIndexedIndirect { offset, count, stride, .. } => ("draw indexed indirect", Graphics, [offset, count.into(), stride.into()]),
        Op::DrawIndirectCount { offset, max, stride, .. } => ("draw indirect count", Graphics, [offset, max.into(), stride.into()]),
        Op::DrawIndexedIndirectCount { offset, max, stride, .. } => ("draw indexed indirect count", Graphics, [offset, max.into(), stride.into()]),
        Op::DrawMeshIndirectCount { offset, max, stride, .. } => ("draw mesh indirect count", Graphics, [offset, max.into(), stride.into()]),
        Op::Dispatch { x, y, z } => ("dispatch", Compute, [x.into(), y.into(), z.into()]),
        Op::DispatchIndirect { offset, .. } => ("dispatch indirect", Compute, [offset, 0, 0]),
        Op::CopyBuffer { regions, .. } => ("copy buffer", Nothing, [regions.len.into(), 0, 0]),
        Op::CopyToImage { dst, regions, .. } => ("copy to image", Nothing, [dst.as_raw(), regions.len.into(), 0]),
        Op::CopyFromImage { src, regions, .. } => ("copy from image", Nothing, [src.as_raw(), regions.len.into(), 0]),
        Op::CopyImage { src, dst, .. } => ("copy image", Nothing, [src.as_raw(), dst.as_raw(), 0]),
        Op::ResolveImage { src, dst, .. } => ("resolve image", Nothing, [src.as_raw(), dst.as_raw(), 0]),
        Op::IndirectPass { at, pipeline, .. } => ("generated: rewrite pass", Nothing, [at.into(), pipeline.as_raw(), 0]),
        Op::IndirectExecute(at) => ("generated: execute", Graphics, [at.into(), 0, 0]), // (max, stream and count addresses: `Tape::steps`)
        Op::Rt(at) => ("rt", Nothing, [at.into(), 0, 0]),
        _ => return None,
    })
}

/// A recording thread's scratch: the Vulkan structures built per pass and per barrier, kept
/// across tapes so that recording does not allocate once warm.
#[derive(Default)]
pub struct Scratch {
    colors: Vec<vk::RenderingAttachmentInfo<'static>>,
    mems: Vec<vk::MemoryBarrier2<'static>>,
    imgs: Vec<vk::ImageMemoryBarrier2<'static>>,
}

// SAFETY: the structures are built with no `p_next` chain and no borrowed array (every pointer in
// them is null), and they are cleared before each use; the scratch belongs to one thread at a time.
unsafe impl Send for Scratch {}

/// Tapes handed back after their command buffer was recorded, reused with their capacity: a
/// list of the same shape as one before it fills its tape without allocating.
#[derive(Default)]
pub struct TapePool {
    free: Vec<Tape>,
}

impl TapePool {
    /// An empty tape (a reused one when there is one).
    #[inline]
    pub fn take(&mut self) -> Tape {
        self.free.pop().unwrap_or_default()
    }

    /// `tape` is recorded and not needed any more.
    #[inline]
    pub fn give(&mut self, mut tape: Tape) {
        tape.clear();
        self.free.push(tape);
    }

    pub fn len(&self) -> usize {
        self.free.len()
    }

    pub fn is_empty(&self) -> bool {
        self.free.is_empty()
    }
}

#[inline]
fn attachment(a: &Attachment) -> vk::RenderingAttachmentInfo<'static> {
    vk::RenderingAttachmentInfo::default().image_view(a.view).image_layout(a.layout).load_op(a.load).store_op(a.store).clear_value(a.clear)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payloads_are_spans_of_the_side_vectors() {
        let mut t = Tape::default();
        t.push_constants(vk::PipelineLayout::null(), 0, &[1, 2, 3, 4]);
        t.push_constants(vk::PipelineLayout::null(), 16, &[5, 6]);
        t.barrier(&[], &[]);
        assert_eq!(t.ops.len(), 2, "an empty barrier records nothing");
        match t.ops[1] {
            Op::Push { offset, bytes, .. } => {
                assert_eq!(offset, 16);
                assert_eq!(Span::of(&t.bytes, bytes), &[5, 6]);
            }
            _ => panic!("not a push"),
        }
        t.clear();
        assert!(t.ops.is_empty() && t.bytes.is_empty());
    }

    #[test]
    fn a_tape_moves_to_another_thread() {
        let mut t = Tape::default();
        t.op(Op::Dispatch { x: 1, y: 2, z: 3 });
        let n = std::thread::spawn(move || t.ops.len()).join().unwrap();
        assert_eq!(n, 1);
    }
}
