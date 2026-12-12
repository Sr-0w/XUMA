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
    /// Graphics: the title's strip cut value is set (primitive restart on strip topologies).
    pub restart: bool,
    /// The pipeline's shader stages.
    pub stages: vk::ShaderStageFlags,
    /// The driver found it in the pipeline cache (creation feedback): no cold compile.
    pub cached: bool,
    /// Where its programs store into title memory (C9.5, stores.rs).
    pub stores: crate::stores::StoreSet,
}

/// A render target or depth attachment the front made from a target record. Two are the same
/// attachment when they are the same view (a view is one image's one range).
#[derive(Clone, Copy, Debug)]
pub struct TargetInfo {
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub extent: vk::Extent2D,
    /// The view's subresources (for a clear outside a pass).
    pub range: vk::ImageSubresourceRange,
    pub depth: bool,
    pub stencil: bool,
    /// The view's format (the probe reads texels with it).
    pub format: vk::Format,
    /// The view's layers are depth slices of a 3D image: they cannot be cleared as image
    /// subresources (a 3D image has one layer), only as attachments of a pass.
    pub slices: bool,
}

impl PartialEq for TargetInfo {
    fn eq(&self, other: &Self) -> bool {
        self.view == other.view
    }
}
impl Eq for TargetInfo {}

/// An image as copies need it.
#[derive(Clone, Copy, Debug)]
pub struct ImageRef {
    pub image: vk::Image,
    pub extent: vk::Extent3D,
    pub mips: u32,
    pub layers: u32,
    pub aspect: vk::ImageAspectFlags,
    /// The title's DXGI format (element size and block for footprints).
    pub format: u32,
    /// Samples per texel.
    pub samples: u32,
    /// The image's own format (the probe reads texels with it).
    pub host_format: vk::Format,
}

impl ImageRef {
    /// A D3D12 subresource index: (mip, layer, aspect of its plane).
    pub fn subresource(&self, sub: u32) -> (u32, u32, vk::ImageAspectFlags) {
        let mips = self.mips.max(1);
        let layers = self.layers.max(1);
        let (mip, layer, plane) = (sub % mips, (sub / mips) % layers, sub / (mips * layers));
        let aspect = if self.aspect.contains(vk::ImageAspectFlags::STENCIL) && plane == 1 {
            vk::ImageAspectFlags::STENCIL
        } else if self.aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            self.aspect
        };
        (mip, layer, aspect)
    }

    /// Mip `mip`'s extent.
    pub fn level(&self, mip: u32) -> vk::Extent3D {
        vk::Extent3D { width: (self.extent.width >> mip).max(1), height: (self.extent.height >> mip).max(1), depth: (self.extent.depth >> mip).max(1) }
    }
}

pub use crate::indirect::Signature;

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
    /// The attachment of a target record (resource and its six description words), made by the
    /// front before the lists are built.
    fn target(&self, resource: u64, desc: &[u32; 6], depth: bool) -> Option<TargetInfo>;
    /// A texture resource's image.
    fn image(&self, id: u64) -> Option<ImageRef>;
    /// A command signature.
    fn signature(&self, id: u64) -> Option<&Signature>;
    /// The planned record of the list at position `list` in its Execute, RT call `ordinal`.
    fn rt_record(&self, _list: u32, _ordinal: u32) -> Option<&crate::rt::RtRecord> {
        None
    }
    /// The colour twins of a depth texture viewed for unordered access (twin.rs).
    fn twin(&self, _id: u64) -> Option<&crate::twin::Twin> {
        None
    }
}

/// What a list left out, counted (rule 5): calls this build does not handle yet, and references
/// to objects it does not know.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListStats {
    pub dispatches: u64,
    pub barriers: u64,
    /// Full barriers at ordering points without a title barrier: list starts, parts after a
    /// cut, value waits ([`ListBuilder::boundary`]).
    pub boundaries: u64,
    /// Barriers between two passes of a list over one image ([`ListBuilder::order_attachments`]).
    pub attachment_orders: u64,
    pub copies: u64,
    pub pushes: u64,
    pub binds: u64,
    pub draws: u64,
    pub passes: u64,
    pub clears: u64,
    pub unknown_target: u64,
    /// Draws with no colour or depth target bound (D3D12 allows it: UAV-only output), drawn in
    /// a pass without attachments (informative).
    pub draws_no_targets: u64,
    /// Target slots with no record in the list (a handle the title never wrote a view to).
    pub target_no_record: u64,
    /// The largest area (width, height) of a pass without attachments.
    pub no_target_area: (u32, u32),
    pub graphics_pending: u64,
    pub unknown_pipeline: u64,
    pub unknown_buffer: u64,
    pub other_pending: u64,
    pub labels: u64,
    pub indirect: u64,
    /// ExecuteIndirect calls refused whole (an argument type or signature the core cannot run).
    pub indirect_refused: u64,
    /// ExecuteIndirect calls whose generated commands could not be prepared (memory, layout).
    pub indirect_failed: u64,
    /// ExecuteIndirect calls run through device-generated commands.
    pub generated: u64,
    /// Ray tracing: postbuild answers written, answers of an unknown kind, builds and copies not
    /// made on the host yet.
    pub rt_postbuild: u64,
    pub rt_postbuild_unknown: u64,
    pub rt_builds_pending: u64,
    pub rt_copies_pending: u64,
    /// The list calls left out, a bit per entry number (below 64).
    pub other_entries: u64,
    /// Draws whose `D3D_PRIMITIVE_TOPOLOGY` the core does not know: not drawn.
    pub topology_unknown: u64,
    /// Query results written that were not measured (occlusion: every sample passed; pipeline
    /// statistics: zero), as the imported renderer writes them: a stand-in, counted.
    pub queries_not_measured: u64,
    /// Vertex slots a pipeline reads that the title left without a buffer: bound to no buffer
    /// (reads give zero, the API's unbound slot) and counted.
    pub vertex_unbound_reads: u64,
    /// Draws not made: a vertex buffer the title gave is not in title memory the device maps
    /// (rule 32).
    pub vertex_unlocated: u64,
}

impl ListStats {
    /// Adds another list's counts.
    pub fn add(&mut self, o: &ListStats) {
        self.dispatches += o.dispatches;
        self.barriers += o.barriers;
        self.boundaries += o.boundaries;
        self.attachment_orders += o.attachment_orders;
        self.copies += o.copies;
        self.pushes += o.pushes;
        self.binds += o.binds;
        self.draws += o.draws;
        self.passes += o.passes;
        self.clears += o.clears;
        self.unknown_target += o.unknown_target;
        self.draws_no_targets += o.draws_no_targets;
        self.target_no_record += o.target_no_record;
        if o.no_target_area.0 as u64 * o.no_target_area.1 as u64 > self.no_target_area.0 as u64 * self.no_target_area.1 as u64 {
            self.no_target_area = o.no_target_area;
        }
        self.graphics_pending += o.graphics_pending;
        self.unknown_pipeline += o.unknown_pipeline;
        self.unknown_buffer += o.unknown_buffer;
        self.other_pending += o.other_pending;
        self.labels += o.labels;
        self.indirect += o.indirect;
        self.indirect_refused += o.indirect_refused;
        self.indirect_failed += o.indirect_failed;
        self.generated += o.generated;
        self.vertex_unbound_reads += o.vertex_unbound_reads;
        self.vertex_unlocated += o.vertex_unlocated;
        self.rt_postbuild += o.rt_postbuild;
        self.rt_postbuild_unknown += o.rt_postbuild_unknown;
        self.rt_builds_pending += o.rt_builds_pending;
        self.rt_copies_pending += o.rt_copies_pending;
        self.other_entries |= o.other_entries;
        self.topology_unknown += o.topology_unknown;
        self.queries_not_measured += o.queries_not_measured;
    }
}

/// One list being built.
pub struct ListBuilder {
    pub tape: Tape,
    compute: Roots,
    graphics: Roots,
    pipeline: u64,
    heap_start: u64,
    bound: vk::Pipeline,
    /// The layout the descriptor buffers are bound for, per bind point (graphics, compute): each
    /// point has its own bindings, though both use the same layouts.
    offsets_for: [vk::PipelineLayout; 2],
    last_push: [u32; PUSH_WORDS],
    last_push_len: u8,
    last_push_layout: vk::PipelineLayout,
    gfx: Gfx,
    /// The timestamps the list writes: (address, kind 1 GPU / 2 system, count, stride). The CPU
    /// writes the clock there again once the list has run (as the D3D12 path does).
    pub stamps: Vec<(u64, u8, u32, u64)>,
    pub stats: ListStats,
    /// The worker's device-generated commands (None only in tests: ExecuteIndirect beyond plain
    /// draws is then refused).
    pub dgc: Option<crate::indirect::Dgc>,
    /// The first reason an ExecuteIndirect was refused or failed in this list.
    pub indirect_error: Option<String>,
    /// Title memory the list's GPU work writes (copies): (address, length), told to the derived
    /// registry so the copies made from those bytes are filled again (C8.7).
    pub gpu_writes: Vec<(u64, u64)>,
    /// Title memory the title's own programs store into (C9.5, stores.rs): ranges through roots,
    /// and the records of the table views they store through (resolved by the renderer).
    pub title_stores: Vec<(u64, u64)>,
    pub store_records: Vec<[u32; 3]>,
    pub store_counts: crate::stores::StoreCounts,
    /// The list's image writes, for the alias census (renderer/coherence.rs): the resources it
    /// binds as targets, the ones its barriers say were written, the destinations of its copies.
    pub writes: crate::coherence::Writes,
    /// The list's position in its Execute and its RT calls so far (`Catalog::rt_record`).
    list_pos: u32,
    rt_ordinal: u32,
    /// The index, in the list's recording, of the call being built: a target slot is read as that
    /// call read it (`ListRec::target_at`). Set by the caller before each `call`.
    pub at: u32,
    /// A probe frame's request (probe.rs), set by the worker for the round; the squares copied.
    pub probe: Option<std::sync::Arc<crate::probe::ProbeCfg>>,
    pub probe_sites: Vec<crate::probe::ProbeSite>,
    /// Of a probe frame: the squares' step in the list, and the dispatches run at the last one.
    probe_step: u32,
    probe_ran: u64,
    /// The images attachments of the list's passes wrote since a barrier last ordered attachment
    /// writes (`attached`; at most `ATTACHED`, `attached_full` past that).
    attached: [vk::Image; ATTACHED],
    attached_len: usize,
    attached_full: bool,
    /// Where the current epoch (the ops since the last barrier, outside any pass) starts in the
    /// tape, the indirect rewrite passes put there so far, and the compute state at that point
    /// (`hoist_indirect`).
    epoch: usize,
    epoch_state: EpochState,
    /// The bind point of `bound`.
    bound_point: vk::PipelineBindPoint,
    /// The tape's length right after a serialised operation's barrier (`serialize_after`).
    serialized_at: usize,
    /// The console's no-sync modes the list is in (`NO_SYNC_CLEAR`, `NO_SYNC_COPY`): its clears or
    /// copies get no synchronisation of their own (`DriverHintX`, ResetX flags).
    no_sync: u8,
}

/// `D3D12XBOX_FLUSH_BOP_TEXTURE_L2_WRITEBACK`: a bottom-of-pipe write's flush that writes the
/// texture L2 back (the earlier work's memory writes reach memory for the host).
const L2_WRITEBACK: u32 = 0x800;

const NO_SYNC_CLEAR: u8 = 1;
const NO_SYNC_COPY: u8 = 2;

/// What a rewrite pass put at an epoch's start disturbs, as it was there: the compute pipeline,
/// the compute descriptor offsets, the push block.
#[derive(Clone, Copy)]
struct EpochState {
    compute: vk::Pipeline,
    compute_layout: vk::PipelineLayout,
    push: [u32; PUSH_WORDS],
    push_len: u8,
    push_layout: vk::PipelineLayout,
}

impl Default for EpochState {
    fn default() -> Self {
        EpochState { compute: vk::Pipeline::null(), compute_layout: vk::PipelineLayout::null(), push: [0; PUSH_WORDS], push_len: 0, push_layout: vk::PipelineLayout::null() }
    }
}

/// Images a list remembers as written by attachments since the last barrier over them.
const ATTACHED: usize = 32;

/// A list's graphics state: what the title set, and what of it the tape already has.
#[derive(Clone, Copy)]
struct Gfx {
    topology: u32,
    viewports: [frame::d3d::Viewport; 16],
    viewport_count: usize,
    scissors: [frame::d3d::Rect; 16],
    scissor_count: usize,
    stencil_ref: u32,
    blend: [f32; 4],
    bounds: (f32, f32),
    index: Option<frame::d3d::IndexView>,
    vertex: [Option<frame::d3d::VertexView>; 16],
    colors: [Option<TargetInfo>; 8],
    color_count: usize,
    depth: Option<TargetInfo>,
    pass_open: bool,
    /// What changed since the tape last got it.
    dirty: u32,
    /// The restart value the tape has (None: not set yet).
    restart: Option<bool>,
    /// A mesh pipeline was bound since the vertex state was last set: the topology, restart and
    /// strides are undefined until a vertex pipeline sets them again (gfx.rs `dynamic_states`).
    mesh_bound: bool,
    /// The vertex binding slots the tape has a buffer and stride for (bit per slot).
    vertex_bound: u16,
}

const D_RECTS: u32 = 1;
const D_TOPOLOGY: u32 = 2;
const D_STENCIL: u32 = 4;
const D_BLEND: u32 = 8;
const D_BOUNDS: u32 = 16;
const D_VERTEX: u32 = 32;
const D_INDEX: u32 = 64;
const D_TARGETS: u32 = 128;
const D_ALL: u32 = 255;

impl Default for Gfx {
    fn default() -> Self {
        let vp = frame::d3d::Viewport { x: 0.0, y: 0.0, w: 0.0, h: 0.0, min_depth: 0.0, max_depth: 1.0 };
        let rc = frame::d3d::Rect { left: 0, top: 0, right: 0, bottom: 0 };
        Self {
            topology: 4,
            viewports: [vp; 16],
            viewport_count: 0,
            scissors: [rc; 16],
            scissor_count: 0,
            stencil_ref: 0,
            blend: [1.0; 4],
            bounds: (0.0, 1.0),
            index: None,
            vertex: [None; 16],
            colors: [None; 8],
            color_count: 0,
            depth: None,
            pass_open: false,
            dirty: D_ALL,
            restart: None,
            mesh_bound: false,
            vertex_bound: 0,
        }
    }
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
            offsets_for: [vk::PipelineLayout::null(); 2],
            last_push: [0; PUSH_WORDS],
            last_push_len: 0,
            last_push_layout: vk::PipelineLayout::null(),
            gfx: Gfx::default(),
            stamps: Vec::new(),
            stats: ListStats::default(),
            dgc: None,
            indirect_error: None,
            gpu_writes: Vec::new(),
            title_stores: Vec::new(),
            store_records: Vec::new(),
            store_counts: Default::default(),
            writes: Default::default(),
            list_pos: 0,
            rt_ordinal: 0,
            at: 0,
            probe: None,
            probe_sites: Vec::new(),
            probe_step: 0,
            probe_ran: 0,
            attached: [vk::Image::null(); ATTACHED],
            attached_len: 0,
            attached_full: false,
            epoch: 0,
            epoch_state: EpochState::default(),
            bound_point: vk::PipelineBindPoint::GRAPHICS,
            serialized_at: usize::MAX,
            no_sync: 0,
        }
    }
}

/// Root constants from their bytes, without allocating (at most a slot's dwords).
#[inline]
/// Whether draws with no target bound run (`XUMA_TARGETLESS`, default on; `=0` skips them,
/// counted). A/B, owner xuma-render (2026-12-11): the slowdown measured once they ran (xr35-xr36);
/// removed when its cause is known.
fn targetless_draws() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_TARGETLESS").map_or(true, |v| v != "0"))
}

fn words_of(bytes: &[u8], out: &mut [u32; crate::push::ROOT_DWORDS]) -> usize {
    let n = (bytes.len() / 4).min(out.len());
    for (k, c) in bytes.chunks_exact(4).take(n).enumerate() {
        out[k] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    n
}

impl ListBuilder {
    /// Starts a list into `tape` (a pooled one): the state a list begins with.
    pub fn begin(&mut self, tape: Tape, initial_pipeline: u64, list_pos: u32) {
        self.tape = tape;
        self.list_pos = list_pos;
        self.rt_ordinal = 0;
        self.at = 0;
        self.gpu_writes.clear();
        self.title_stores.clear();
        self.store_records.clear();
        self.store_counts = Default::default();
        self.writes.clear();
        self.compute.reset();
        self.graphics.reset();
        self.pipeline = initial_pipeline;
        self.heap_start = 0;
        self.bound = vk::Pipeline::null();
        self.offsets_for = [vk::PipelineLayout::null(); 2];
        self.last_push_len = 0;
        self.last_push_layout = vk::PipelineLayout::null();
        self.gfx = Gfx::default();
        self.stamps.clear();
        self.stats = ListStats::default();
        self.indirect_error = None;
        self.attached_len = 0;
        self.attached_full = false;
        self.no_sync = 0;
        self.serialized_at = usize::MAX;
        self.new_epoch();
    }

    /// Goes on into `tape` with the state the calls so far made: for a list's part after a cut
    /// at a value wait, its earlier calls are built into a scratch tape first (state only) and
    /// what they produced is dropped. Returns the scratch tape.
    pub fn resume(&mut self, tape: Tape) -> Tape {
        self.end_pass();
        self.gpu_writes.clear();
        self.title_stores.clear();
        self.store_records.clear();
        self.store_counts = Default::default();
        self.writes.clear();
        self.stamps.clear();
        self.stats = ListStats::default();
        self.indirect_error = None;
        let scratch = std::mem::replace(&mut self.tape, tape);
        self.new_epoch();
        scratch
    }

    /// One call of the list.
    pub fn call(&mut self, call: &Call<'_>, cat: &dyn Catalog, list: Option<&crate::stream::ListRec>) {
        if self.probe.is_some() {
            self.probed_call(call, cat, list);
        } else {
            self.call_inner(call, cat, list);
        }
    }

    /// Probe frame: a call, with its statistics and its targets' squares when it draws.
    fn probed_call(&mut self, call: &Call<'_>, cat: &dyn Catalog, list: Option<&crate::stream::ListRec>) {
        let Some(cfg) = self.probe.clone() else { return };
        let graphics = match call {
            Call::Draw { .. } | Call::DrawIndexed { .. } | Call::DispatchMesh { .. } | Call::DispatchMeshX { .. } | Call::ExecuteIndirect { .. } => cat.pipeline(self.pipeline).filter(|p| p.point == vk::PipelineBindPoint::GRAPHICS),
            _ => None,
        };
        let Some(p) = graphics else {
            self.call_inner(call, cat, list);
            // A watched program's dispatch: the bytes the watch asked, copied right after it.
            if matches!(call, Call::Dispatch { .. } | Call::DispatchX(_) | Call::ExecuteIndirect { .. }) {
                self.probe_bytes(&cfg, cat);
            }
            return;
        };
        // (A vertex or a mesh draw's statistics, each from its pool: probe.rs `take_query`.)
        let query = cfg.take_query(p.stages);
        if let Some((pool, query)) = query.map(|q| cfg.pool_of(q)) {
            self.end_pass();
            self.tape.op(Op::QueryBegin { pool, query });
        }
        let drawn = self.stats.draws + self.stats.indirect;
        self.call_inner(call, cat, list);
        if let Some((pool, query)) = query.map(|q| cfg.pool_of(q)) {
            self.end_pass();
            self.tape.op(Op::QueryEnd { pool, query });
        }
        if self.stats.draws + self.stats.indirect == drawn {
            return;
        }
        let what = if matches!(call, Call::ExecuteIndirect { .. }) { "indirect" } else { "draw" };
        self.probe_bytes(&cfg, cat);
        self.probe_after_draw(what);
        if query.is_some() {
            self.probe_sites.push(crate::probe::ProbeSite { execute: 0, list: self.list_pos, step: self.probe_step, what: "stats", query, draw: (self.stats.draws + self.stats.indirect) as u32, pipeline: self.pipeline, image: vk::Image::null(), format: vk::Format::UNDEFINED, extent: vk::Extent2D::default(), point: 0, x0: 0, y0: 0, w: 0, h: 0, offset: 0, bpp: 0 });
        }
    }

    /// Probe frame: the title bytes the watch asked for after this draw (probe.rs `ByteAsks`), copied
    /// from the title window at the draw's queue position: what the GPU reads there.
    fn probe_bytes(&mut self, cfg: &crate::probe::ProbeCfg, cat: &dyn Catalog) {
        let asks = cfg.asks_at(self.list_pos, self.at);
        if asks.is_empty() {
            return;
        }
        self.end_pass();
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let t2 = vk::PipelineStageFlags2::ALL_TRANSFER;
        self.tape.barrier(&[crate::tape::MemBarrier { src_stage: all, src_access: vk::AccessFlags2::MEMORY_WRITE, dst_stage: t2, dst_access: vk::AccessFlags2::TRANSFER_READ }], &[]);
        for (tag, at, len) in asks {
            // (Not in the window, or past what one buffer of it holds: no copy, reported as such.)
            let (Some((src, off)), Some(offset)) = (cat.locate(at, len), cfg.take(len)) else { continue };
            self.tape.copy_buffer(src, cfg.buffer, &[vk::BufferCopy { src_offset: off, dst_offset: offset, size: len }]);
            self.probe_sites.push(crate::probe::ProbeSite { execute: 0, list: self.list_pos, step: self.probe_step, what: "bytes", query: None, draw: tag, pipeline: self.pipeline, image: vk::Image::null(), format: vk::Format::UNDEFINED, extent: vk::Extent2D::default(), point: 0, x0: 0, y0: 0, w: len as u32, h: 1, offset, bpp: 1 });
        }
        self.tape.barrier(&[crate::tape::MemBarrier { src_stage: t2, src_access: vk::AccessFlags2::TRANSFER_READ, dst_stage: all, dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE }], &[]);
    }

    /// Probe frame (probe.rs): after a draw, the squares at the request's points of the draw's
    /// targets (the pass ends first and reopens at the next draw).
    fn probe_after_draw(&mut self, what: &'static str) {
        let targets: Vec<_> = self.gfx.colors[..self.gfx.color_count].iter().flatten().chain(self.gfx.depth.iter()).map(|t| {
            let aspect = if t.depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
            (t.image, t.format, t.extent, vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: t.range.base_mip_level, base_array_layer: t.range.base_array_layer, layer_count: 1 })
        }).collect();
        self.probe_images(what, &targets);
    }

    /// Probe frame: after a barrier that ends shader writes, the squares of the textures it
    /// names, when a dispatch ran since the last one.
    fn probe_after_compute(&mut self, written: &[u64], cat: &dyn Catalog) {
        let ran = self.stats.dispatches + self.stats.indirect;
        if std::mem::replace(&mut self.probe_ran, ran) == ran {
            return;
        }
        let mut images: Vec<(vk::Image, vk::Format, vk::Extent2D, vk::ImageSubresourceLayers)> = Vec::new();
        for &resource in written {
            if let Some(i) = cat.image(resource).filter(|i| i.samples <= 1 && i.extent.depth == 1) {
                let sub = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
                if i.aspect.contains(vk::ImageAspectFlags::COLOR) && !images.iter().any(|&(x, ..)| x == i.image) {
                    images.push((i.image, i.host_format, vk::Extent2D { width: i.extent.width, height: i.extent.height }, sub));
                }
            }
        }
        self.probe_images("compute", &images);
    }

    /// The squares at the request's points of `images`, copied to the probe buffer.
    fn probe_images(&mut self, what: &'static str, images: &[(vk::Image, vk::Format, vk::Extent2D, vk::ImageSubresourceLayers)]) {
        let Some(cfg) = self.probe.clone() else { return };
        self.probe_step += 1;
        let mut regions = Vec::new();
        for &(image, format, extent, sub) in images {
            let bpp = crate::probe::bpp(format);
            if bpp == 0 || extent.width < crate::probe::MIN_W || extent.height < crate::probe::MIN_H {
                continue;
            }
            for (k, &p) in cfg.points.iter().enumerate() {
                let (x0, y0, w, h) = crate::probe::square(extent.width, extent.height, p);
                let Some(offset) = cfg.take(u64::from(w) * u64::from(h) * u64::from(bpp)) else { continue };
                regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .image_subresource(sub)
                        .image_offset(vk::Offset3D { x: x0 as i32, y: y0 as i32, z: 0 })
                        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 }),
                );
                self.probe_sites.push(crate::probe::ProbeSite { execute: 0, list: self.list_pos, step: self.probe_step, what, query: None, draw: (self.stats.draws + self.stats.indirect) as u32, pipeline: self.pipeline, image, format, extent, point: k as u8, x0, y0, w, h, offset, bpp });
            }
            if !regions.is_empty() {
                self.end_pass();
                let all = vk::PipelineStageFlags2::ALL_COMMANDS;
                let t2 = vk::PipelineStageFlags2::ALL_TRANSFER;
                self.tape.barrier(&[crate::tape::MemBarrier { src_stage: all, src_access: vk::AccessFlags2::MEMORY_WRITE, dst_stage: t2, dst_access: vk::AccessFlags2::TRANSFER_READ }], &[]);
                self.tape.copy_from_image(image, cfg.buffer, &regions);
                self.tape.barrier(&[crate::tape::MemBarrier { src_stage: t2, src_access: vk::AccessFlags2::TRANSFER_READ, dst_stage: all, dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE }], &[]);
                regions.clear();
            }
        }
    }

    fn call_inner(&mut self, call: &Call<'_>, cat: &dyn Catalog, list: Option<&crate::stream::ListRec>) {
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
            Call::Dispatch { x, y, z } => {
                self.end_pass();
                self.dispatch(*x, *y, *z, cat)
            }
            Call::Barrier(b) => {
                self.end_pass();
                self.barrier(b);
                self.writes.barriers(b);
                crate::twin::at_barriers(&mut self.tape, cat, b);
                if self.probe.is_some() {
                    const UNORDERED: u32 = 0x8;
                    let written: Vec<u64> = b.iter().filter_map(|b| match *b {
                        ResBarrier::Transition { resource, before, .. } if before & UNORDERED != 0 => Some(resource),
                        ResBarrier::Uav { resource } => Some(resource),
                        _ => None,
                    }).collect();
                    self.probe_after_compute(&written, cat);
                }
            }
            Call::BarrierGroupsFull { groups } => {
                self.end_pass();
                let mut m: Option<MemBarrier> = None;
                for g in groups {
                    for b in &g.barriers {
                        let (sync, access) = match *b {
                            frame::d3d::GroupBarrier::Global { sync, access } => (sync, access),
                            frame::d3d::GroupBarrier::Texture { sync, access, .. } => (sync, access),
                            frame::d3d::GroupBarrier::Buffer { sync, access, .. } => (sync, access),
                        };
                        if let Some(x) = barrier::group(sync, access) {
                            barrier::merge(&mut m, x);
                        }
                    }
                }
                if let Some(m) = m {
                    self.emit(m);
                    self.stats.barriers += 1;
                }
                self.writes.groups(groups);
                crate::twin::at_groups(&mut self.tape, cat, groups);
                if self.probe.is_some() {
                    // (The access bit of unordered access.)
                    const UNORDERED: u32 = 0x10;
                    let written: Vec<u64> = groups.iter().flat_map(|g| &g.barriers).filter_map(|b| match *b {
                        frame::d3d::GroupBarrier::Texture { resource, access, .. } if access[0] & UNORDERED != 0 || access[0] == 0 => Some(resource),
                        _ => None,
                    }).collect();
                    self.probe_after_compute(&written, cat);
                }
            }
            // The console serialises copies: its driver synchronises before and after each one
            // (pipeline flushes and cache write-backs) unless the list is in the no-sync copy
            // mode (`copy_begin`).
            Call::CopyBufferRegion { dst, dst_offset, src, src_offset, len } => {
                let copies = self.copy_begin();
                self.copy(*dst, *dst_offset, *src, *src_offset, *len, cat);
                self.copy_end(copies);
            }
            Call::CopyTextureRegion { dst, x, y, z, src, src_box } => {
                let copies = self.copy_begin();
                self.copy_texture(*dst, [*x, *y, *z], *src, *src_box, cat);
                self.copy_end(copies);
            }
            Call::CopyResource { dst, src } => {
                let copies = self.copy_begin();
                self.copy_resource(*dst, *src, cat);
                self.copy_end(copies);
            }
            Call::Resolve { dst, dst_sub, src, src_sub, .. } => {
                let copies = self.copy_begin();
                self.resolve(*dst, *dst_sub, *src, *src_sub, cat);
                self.copy_end(copies);
            }
            Call::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
                if self.ready_to_draw(cat, true, false) {
                    self.tape.op(Op::Draw { vertices: *vertex_count, instances: *instance_count, first_vertex: *start_vertex, first_instance: *start_instance });
                    self.stats.draws += 1;
                }
            }
            Call::DrawIndexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
                if self.ready_to_draw(cat, true, true) {
                    self.tape.op(Op::DrawIndexed { indices: *index_count, instances: *instance_count, first_index: *start_index, vertex_offset: *base_vertex, first_instance: *start_instance });
                    self.stats.draws += 1;
                }
            }
            Call::DispatchMesh { x, y, z } => {
                if self.ready_to_draw(cat, false, false) {
                    self.tape.op(Op::DrawMesh { x: *x, y: *y, z: *z });
                    self.stats.draws += 1;
                }
            }
            // One range (`RTsSingleHandleToDescriptorRange`): the title gives the first handle and
            // the targets follow it a descriptor (128 bytes) apart, as the capture expands them
            // (xuma-gpu-vk list.rs `targets`, vkback, frame replay); only the first was bound.
            Call::Targets { count, handles, single: true, depth } => {
                let mut range = [0u64; 8];
                let n = if handles.is_empty() { 0 } else { (*count as usize).min(8) };
                for (k, h) in range[..n].iter_mut().enumerate() {
                    *h = handles[0] + 128 * k as u64;
                }
                self.targets(&range[..n], *depth, cat, list)
            }
            Call::Targets { handles, depth, .. } => self.targets(handles, *depth, cat, list),
            Call::ClearRtv { handle, color, rects } => self.clear(*handle, false, |_| (vk::ClearValue { color: vk::ClearColorValue { float32: *color } }, vk::ImageAspectFlags::COLOR), rects, cat, list),
            Call::ClearDsv { handle, flags, depth, stencil, rects } => {
                let (f, d, st) = (*flags, *depth, *stencil);
                self.clear(*handle, true, |t: &TargetInfo| {
                    let mut a = vk::ImageAspectFlags::empty();
                    if f & 1 != 0 {
                        a |= vk::ImageAspectFlags::DEPTH;
                    }
                    if f & 2 != 0 && t.stencil {
                        a |= vk::ImageAspectFlags::STENCIL;
                    }
                    (vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: d, stencil: u32::from(st) } }, a)
                }, rects, cat, list)
            }
            Call::Viewports(v) => {
                let n = v.len().min(16);
                self.gfx.viewports[..n].copy_from_slice(&v[..n]);
                self.gfx.viewport_count = n;
                self.gfx.dirty |= D_RECTS;
            }
            Call::Scissors(r) => {
                let n = r.len().min(16);
                self.gfx.scissors[..n].copy_from_slice(&r[..n]);
                self.gfx.scissor_count = n;
                self.gfx.dirty |= D_RECTS;
            }
            Call::Topology(t) => {
                if self.gfx.topology != *t {
                    self.gfx.topology = *t;
                    self.gfx.dirty |= D_TOPOLOGY;
                }
            }
            Call::StencilRef(r) => {
                self.gfx.stencil_ref = *r;
                self.gfx.dirty |= D_STENCIL;
            }
            Call::BlendFactor(f) => {
                self.gfx.blend = f.unwrap_or([1.0; 4]);
                self.gfx.dirty |= D_BLEND;
            }
            Call::DepthBounds { min, max } => {
                self.gfx.bounds = (*min, *max);
                self.gfx.dirty |= D_BOUNDS;
            }
            Call::IndexBuffer(v) => {
                self.gfx.index = *v;
                self.gfx.dirty |= D_INDEX;
            }
            Call::VertexBuffers { start, count, views } => {
                // `count` slots from `start`: those with a view take it, the others (no views
                // given, or fewer than `count`) are unbound, as the API says for a null array.
                for k in 0..(*count as usize).max(views.len()) {
                    if let Some(s) = self.gfx.vertex.get_mut(*start as usize + k) {
                        *s = views.get(k).copied().filter(|v| v.address != 0);
                    }
                }
                self.gfx.dirty |= D_VERTEX;
            }
            // The console's mesh dispatch `(groups, flags, indirect arguments, payload)`: `groups`
            // threadgroups in x (mesh programs are one-dimensional on the console). Flag 1
            // launches the amplification stage, which writes mesh dispatch records at the
            // indirect pointer; the payload pointer feeds the mesh program's payload. Both
            // pointers reach the program through its ABI, which the translation does not carry:
            // such a call is not run, said aloud (rule 32). The plain form is a mesh draw.
            Call::DispatchMeshX { groups, a: flags, b: indirect, c: payload } => {
                if *flags != 0 || *indirect != 0 || *payload != 0 {
                    self.stats.graphics_pending += 1;
                    umem::loud::fail("xuma-render: a DispatchMeshX with an amplification stage or a payload pointer (not run)", || format!("flags {flags:#x} indirect {indirect:#x} payload {payload:#x}"));
                } else if self.ready_to_draw(cat, false, false) {
                    self.tape.op(Op::DrawMesh { x: *groups, y: 1, z: 1 });
                    self.stats.draws += 1;
                }
            }
            Call::DispatchX(raw) => {
                self.end_pass();
                self.dispatch_x(raw, cat)
            }
            Call::ExecuteIndirect { signature, max, args, offset, count, count_offset } => self.indirect(*signature, *max, *args, *offset, *count, *count_offset, cat),
            // The timestamp flags are valid with the 64-bit write only: the 32-bit one writes its
            // value whatever they say (as vkback).
            Call::Write32 { address, value, a: flush, .. } => {
                self.end_pass();
                self.label(*address, &value.to_le_bytes(), *flush & L2_WRITEBACK != 0, cat)
            }
            Call::Write64 { address, value, a: flush, b } => {
                self.end_pass();
                // Flag 1: the GPU timestamp, 2: the system's; written now, and by the CPU again once
                // the list has run (`stamps`).
                let v = match *b {
                    1 => crate::clock::gpu(),
                    2 => crate::clock::system(),
                    _ => *value,
                };
                self.label(*address, &v.to_le_bytes(), *flush & L2_WRITEBACK != 0, cat);
                if *b == 1 || *b == 2 {
                    self.stamps.push((*address, *b as u8, 1, 8));
                }
            }
            Call::ResolveQueries { kind, count, buffer, offset, .. } => {
                self.end_pass();
                self.resolve_queries(*kind, *count, *buffer, *offset, cat);
            }
            // The queries' results are made at their resolve (`resolve_queries`).
            Call::QueryMark { .. } => {}
            // Value waits are kept before the list is built: the renderer cuts a list at a wait not
            // met and holds the rest of its queue until it is (renderer.rs `runnable`).
            // A wait met within the submission (a label written earlier in it, or in flight) is still
            // a dependency: what follows it runs after everything before it (C9.6).
            Call::WaitValue { .. } | Call::WaitValue64 { .. } => self.boundary(),
            Call::ListClose => self.end_pass(),
            // The console's extended copies are recorded beside the plain call, which carries
            // everything they run (frame decode): nothing more to do.
            Call::CopyTextureRegionX(_) | Call::CopyResourceX(_) => {}
            // Ray-tracing builds and copies: planned by the front in list order (rt.rs); the
            // record runs here at its place, then the postbuild answers the title reads.
            Call::HwRtBuild(_) | Call::HwRtCopy { .. } => {
                let ordinal = self.rt_ordinal;
                self.rt_ordinal += 1;
                let Some(r) = cat.rt_record(self.list_pos, ordinal) else {
                    if matches!(call, Call::HwRtBuild(_)) { self.stats.rt_builds_pending += 1 } else { self.stats.rt_copies_pending += 1 }
                    return;
                };
                self.end_pass();
                // Every part of the record, compacting copies included: a title's compacting copy of
                // a bottom level is nothing else, and left out its destination (named, published to
                // instance tables) was never written: the top-level builds that read it faulted
                // (the device losses after the identity fix, xr21-xr27).
                if !r.is_empty() {
                    let at = self.tape.rt.len() as u32;
                    // (Postbuild answers from size queries: their title addresses located, rt.rs.)
                    let mut r = r.clone();
                    self.stats.unknown_buffer += u64::from(r.locate(|a, n| cat.locate(a, n)));
                    self.tape.rt.push(r);
                    self.tape.op(Op::Rt(at));
                    // The inputs' pass binds a compute pipeline and push block of its own.
                    self.bound = vk::Pipeline::null();
                    self.offsets_for = [vk::PipelineLayout::null(); 2];
                    self.last_push_layout = vk::PipelineLayout::null();
                }
                for &(address, value) in &r.postbuild {
                    self.label(address, &value.to_le_bytes(), false, cat);
                    self.stats.rt_postbuild += 1;
                }
            }
            // A copy between title addresses.
            Call::CopyMemory { dst, src, len, .. } => {
                let copies = self.copy_begin();
                self.copy_memory(*dst, *src, *len, cat);
                self.copy_end(copies);
            }
            // The no-sync clear and copy modes (`D3D12XBOX_CMDLIST_DRIVER_HINT_DONT_SYNC_ON_CLEAR`
            // 2, `_COPY` 3, both 4): the driver synchronises at the hint, entering and leaving the
            // mode, and not at the clears or copies in between.
            Call::DriverHint { feature, value } => {
                let bits = match *feature {
                    2 => NO_SYNC_CLEAR,
                    3 => NO_SYNC_COPY,
                    4 => NO_SYNC_CLEAR | NO_SYNC_COPY,
                    _ => 0,
                };
                if bits != 0 {
                    self.end_pass();
                    // Going in: the operations of the mode wait for everything before the hint;
                    // going out: everything after the hint waits for them.
                    let mut op = (vk::PipelineStageFlags2::empty(), vk::AccessFlags2::empty());
                    for (bit, o) in [(NO_SYNC_CLEAR, barrier::CLEAR_IMAGE_OP), (NO_SYNC_CLEAR, barrier::CLEAR_PASS_OP), (NO_SYNC_COPY, barrier::COPY_OP)] {
                        if bits & bit != 0 {
                            op = (op.0 | o.0, op.1 | o.1);
                        }
                    }
                    if *value != 0 { self.serialize_before(op) } else { self.serialize_after(op) }
                    if *value != 0 { self.no_sync |= bits } else { self.no_sync &= !bits }
                }
            }
            // ResetX's flags (`D3D12XBOX_COMMAND_LIST_RESET_FLAGS`): 2 no-sync clears, 4 no-sync
            // copies, from the list's start (recorded after the plain reset it makes).
            Call::ListResetX(raw) => {
                let flags = if raw.len() >= 20 { frame::rd::u32_at(raw, 16) } else { 0 };
                if flags & 2 != 0 {
                    self.no_sync |= NO_SYNC_CLEAR;
                }
                if flags & 4 != 0 {
                    self.no_sync |= NO_SYNC_COPY;
                }
            }
            // SyncTopOfPipeX / SyncBottomOfPipeX: what its flushes name (`barrier::sync`).
            Call::Sync { a: flags, .. } => {
                if let Some(m) = barrier::sync(*flags) {
                    self.end_pass();
                    self.emit(m);
                    self.stats.barriers += 1;
                }
            }
            // The list's initial pipeline is taken at `begin`.
            Call::ListReset { .. } => {}
            // An upload block handed to the list while it was recorded: the address the title then
            // uses is title memory like any other; nothing runs (vkback: nothing either).
            Call::AllocateUpload { .. } => {}
            other => {
                self.stats.other_pending += 1;
                if let Some(e) = list_entry(other) {
                    self.stats.other_entries |= 1 << e;
                }
            }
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
            self.bound_point = point;
            self.stats.binds += 1;
        }
        let bound_for = &mut self.offsets_for[usize::from(point == vk::PipelineBindPoint::COMPUTE)];
        if *bound_for != p.layout {
            *bound_for = p.layout;
            // Sets 0 and 1: the resource and sampler descriptor buffers, from their starts; set 2:
            // the pipeline's static samplers, embedded in its layout.
            self.tape.descriptor_offsets(point, p.layout, 0, &[0, 0]);
            self.tape.op(Op::EmbeddedSamplers { point, layout: p.layout, set: 2 });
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
        // (Once per op: `push` runs right before each draw or dispatch.)
        crate::stores::note(&p.stores, |s| roots.view_at(s), |s| roots.table_at(s), crate::selfread::read, &mut self.title_stores, &mut self.store_records, &mut self.store_counts);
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

    /// `DispatchX(x, y, z, flags)`: flag 0x20 (thread dimensions) counts threads, not groups:
    /// whole groups run and the program is told the threads in x (host word 0x106), as vkback
    /// does. The other flags tune the console's wave launch and caches: nothing for the host.
    fn dispatch_x(&mut self, raw: &[u8], cat: &dyn Catalog) {
        const THREAD_DIMENSIONS: u32 = 0x20;
        if raw.len() < 16 {
            self.stats.other_pending += 1;
            umem::loud::fail("xuma-render: a DispatchX shorter than its four words (not run)", || format!("{} bytes", raw.len()));
            return;
        }
        let w = |i: usize| frame::rd::u32_at(raw, 4 * i);
        let (x, y, z, flags) = (w(0), w(1), w(2), w(3));
        if flags & THREAD_DIMENSIONS == 0 {
            return self.dispatch(x, y, z, cat);
        }
        let Some(p) = self.bind(cat, vk::PipelineBindPoint::COMPUTE) else { return };
        let size = p.threads.map(|t| t.max(1));
        let (gx, gy, gz) = (x.div_ceil(size[0]), y.div_ceil(size[1]), z.div_ceil(size[2]));
        self.push(p, true, x, cat);
        self.tape.op(Op::Dispatch { x: gx, y: gy, z: gz });
        self.stats.dispatches += 1;
    }

    /// An ordering point the title's queue semantics give without a barrier call (a list's start,
    /// a part after a cut, a value wait): everything before it done and visible to everything
    /// after it, as vkback's barrier at each list start (`need_barrier`).
    pub fn boundary(&mut self) {
        self.end_pass();
        self.emit(barrier::transition(0, 0));
        self.stats.boundaries += 1;
    }

    fn barrier(&mut self, list: &[ResBarrier]) {
        /// `D3D12_RESOURCE_BARRIER_FLAG_END_ONLY`.
        const END_ONLY: u32 = 0x2;
        let mut m: Option<MemBarrier> = None;
        for b in list {
            match *b {
                // A split transition is immediate at its near side, the first half; the second
                // half orders nothing more (the console's conversion of split barriers).
                ResBarrier::Transition { flags, .. } if flags & END_ONLY != 0 => {}
                ResBarrier::Transition { before, after, .. } => barrier::merge(&mut m, barrier::transition(before, after)),
                ResBarrier::Uav { .. } => barrier::merge(&mut m, barrier::uav()),
                // Aliasing: the memory's previous user done before the next starts. The console
                // waits on a fence for the bottom-of-pipe flushes, then synchronises the top of
                // the pipe (its documented translation of the legacy aliasing barrier): every
                // stage, as here.
                ResBarrier::Aliasing { .. } => barrier::merge(&mut m, barrier::transition(0, 0)),
                // A barrier type that is none of D3D12's three: said aloud, every stage ordered.
                ResBarrier::Other(t) => {
                    umem::loud::fail("xuma-render: a resource barrier of no D3D12 type (every stage ordered)", || format!("type {t}"));
                    barrier::merge(&mut m, barrier::transition(0, 0))
                }
            }
        }
        if let Some(m) = m {
            self.emit(m);
            self.stats.barriers += 1;
        }
    }

    /// `ExecuteIndirect`: `max` commands of signature `sig` at `args` + `offset`, their number
    /// read at `count` + `count_offset` when there is a count buffer (min(count, max)).
    ///
    /// A signature of only a draw or indexed draw, or one plain dispatch, is read by the GPU as
    /// it is (the native indirect draws and dispatch). Every other signature is rewritten on the
    /// GPU first ([`crate::indirect`]), at the epoch's start (`hoist_indirect`): its sizes held to
    /// what can run (an unfilled mesh record runs empty, as vkback's clamp), then run as ordinary indirect
    /// draws or dispatches when its commands change no state, or through device-generated
    /// commands, each with its own state, when they do (a shader that reads its threads in x too). Nothing is run in part: a signature the core cannot run is
    /// refused whole and counted.
    #[allow(clippy::too_many_arguments)]
    fn indirect(&mut self, sig: u64, max: u32, args: u64, offset: u64, count: u64, count_offset: u64, cat: &dyn Catalog) {
        let Some(s) = cat.signature(sig) else {
            self.stats.indirect_refused += 1;
            return;
        };
        if !s.refused.is_empty() {
            self.stats.indirect_refused += 1;
            self.note_indirect(|| format!("signature {sig:#x}: argument types {:?} not run", s.refused));
            return;
        }
        let Some((kind, run_at)) = s.run() else {
            self.stats.indirect_refused += 1;
            return;
        };
        if max == 0 {
            return;
        }
        let Some(a) = cat.buffer(args) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        // The commands' bytes: `max - 1` strides, then the last command up to its run's end.
        let len = u64::from(s.stride) * u64::from(max - 1) + u64::from(s.record_bytes());
        let Some((ab, ao)) = cat.locate(a.address + offset, len) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let counted = (count != 0).then(|| cat.buffer(count).and_then(|c| cat.locate(c.address + count_offset, 4).map(|l| (l, c.address + count_offset)))).flatten();
        if count != 0 && counted.is_none() {
            self.stats.unknown_buffer += 1;
            return;
        }
        let compute = kind == crate::indirect::ty::DISPATCH;
        let point = if compute { vk::PipelineBindPoint::COMPUTE } else { vk::PipelineBindPoint::GRAPHICS };
        let Some(p) = cat.pipeline(self.pipeline).filter(|p| p.point == point) else {
            self.stats.unknown_pipeline += 1;
            return;
        };
        // The native draws: a signature of only a draw, read by the GPU as the title wrote it
        // (the console's command processor reads the record as it is; the count is min(count,
        // max)). Nothing about such a record needs rewriting: vkback's clamp was for the mesh
        // records (x only, y and z left as found; unfilled all-ones slots), which the rewrite
        // keeps. A draw record that is garbage would be a memory fault at its source (stale or
        // unwritten arguments), not something to mask here.
        if s.plain() && (kind == crate::indirect::ty::DRAW || kind == crate::indirect::ty::DRAW_INDEXED) {
            if !self.ready_to_draw(cat, true, kind == crate::indirect::ty::DRAW_INDEXED) {
                return;
            }
            let (ao, stride) = (ao + u64::from(run_at), s.stride);
            let op = match (kind, counted) {
                (crate::indirect::ty::DRAW, None) => Op::DrawIndirect { buffer: ab, offset: ao, count: max, stride },
                (_, None) => Op::DrawIndexedIndirect { buffer: ab, offset: ao, count: max, stride },
                (crate::indirect::ty::DRAW, Some(((cb, co), _))) => Op::DrawIndirectCount { buffer: ab, offset: ao, count: cb, count_offset: co, max, stride },
                (_, Some(((cb, co), _))) => Op::DrawIndexedIndirectCount { buffer: ab, offset: ao, count: cb, count_offset: co, max, stride },
            };
            self.tape.op(op);
            self.stats.indirect += 1;
            return;
        }
        // One dispatch whose shader does not read its threads in x: the native indirect dispatch.
        if s.plain() && compute && max == 1 && counted.is_none() && !p.push.reads_threads_x() {
            self.end_pass();
            let Some(p) = self.bind(cat, point) else { return };
            self.push(p, true, 0, cat);
            self.tape.op(Op::DispatchIndirect { buffer: ab, offset: ao + u64::from(run_at) });
            self.stats.indirect += 1;
            return;
        }
        // Device-generated commands.
        let Some(d) = self.dgc.as_mut() else {
            self.stats.indirect_refused += 1;
            return;
        };
        let mut ctx = cat.push_ctx();
        ctx.heap_start = self.heap_start;
        let mut base = [0u32; PUSH_WORDS];
        p.push.fill(if compute { &self.compute } else { &self.graphics }, &ctx, &mut base);
        let prog = match crate::indirect::program(s, &p.push, &base, p.threads[0], self.heap_start) {
            Ok(x) => x,
            Err(e) => {
                self.stats.indirect_refused += 1;
                self.note_indirect(|| e);
                return;
            }
        };
        let args_device = a.address + offset + ctx.bias;
        let count_device = counted.map_or(0, |(_, title)| title + ctx.bias);
        let generated = match d.prepare(&prog, s.stride, max, args_device, count_device, p.pipeline, p.layout, p.stages, ctx.bias, ctx.zero) {
            Ok(g) => g,
            Err(e) => {
                self.stats.indirect_failed += 1;
                self.note_indirect(|| e);
                return;
            }
        };
        let (pass_pipeline, pass_layout) = (d.pass_pipeline, d.pass_layout);
        // The rewrite runs at the epoch's start, outside any pass (`hoist_indirect`).
        let at = self.tape.generated.len() as u32;
        self.tape.generated.push(generated);
        self.hoist_indirect(at, pass_pipeline, pass_layout);
        if compute {
            self.end_pass();
        }
        // The title's pipeline and state; the commands' own push words, vertex and index
        // buffers come from the generated stream.
        if compute {
            let Some(p) = self.bind(cat, point) else { return };
            self.push(p, true, 0, cat);
        } else if !self.ready_to_draw(cat, kind != crate::indirect::ty::DISPATCH_MESH, kind == crate::indirect::ty::DRAW_INDEXED && !s.sets_index()) {
            // (Counted by `ready_to_draw`; the rewrite already recorded writes only its own stream.)
            return;
        }
        // The run. Commands that only draw or dispatch change no state: an ordinary indirect draw
        // of the rewritten stream. (As device-generated commands, their mesh dispatches were where
        // the GPU stopped in every device loss of runs xr67 and xr68.)
        let (buffer, offset, stride) = (generated.stream_buffer, generated.stream_offset, 4 * prog.out_words());
        let (count, count_offset) = (buffer, offset + generated.stream_size);
        match kind {
            _ if prog.needs_generated(max) => self.tape.op(Op::IndirectExecute(at)),
            crate::indirect::ty::DRAW => self.tape.op(Op::DrawIndirectCount { buffer, offset, count, count_offset, max, stride }),
            crate::indirect::ty::DRAW_INDEXED => self.tape.op(Op::DrawIndexedIndirectCount { buffer, offset, count, count_offset, max, stride }),
            crate::indirect::ty::DISPATCH_MESH => self.tape.op(Op::DrawMeshIndirectCount { buffer, offset, count, count_offset, max, stride }),
            // (No count for dispatches: the commands past it are rewritten with no groups.)
            _ => (0..max).for_each(|k| self.tape.op(Op::DispatchIndirect { buffer, offset: offset + u64::from(k * stride) })),
        }
        self.stats.indirect += 1;
        self.stats.generated += u64::from(prog.needs_generated(max));
        // After generated commands the state their tokens set is undefined (Vulkan): the list's
        // own push block, vertex and index buffers go into the tape again before the next draw.
        self.last_push_layout = vk::PipelineLayout::null();
        if prog.changes_state() {
            self.gfx.dirty |= D_VERTEX | D_INDEX;
        }
    }

    /// The first reason an ExecuteIndirect was refused or failed (the report says it).
    fn note_indirect(&mut self, why: impl FnOnce() -> String) {
        if self.indirect_error.is_none() {
            self.indirect_error = Some(why());
        }
    }

    /// A texture copy region: between images, from a buffer footprint into an image, or out of an
    /// image into a buffer footprint.
    fn copy_texture(&mut self, dst: Option<frame::d3d::TexLoc>, at: [u32; 3], src: Option<frame::d3d::TexLoc>, bx: Option<frame::d3d::Box3>, cat: &dyn Catalog) {
        if let Some(d) = dst {
            self.writes.copy(d.resource);
        }
        use frame::d3d::TexLocKind as K;
        let (Some(d), Some(s)) = (dst, src) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let dst_off = vk::Offset3D { x: at[0] as i32, y: at[1] as i32, z: at[2] as i32 };
        match (d.what, s.what) {
            (K::Subresource(ds), K::Subresource(ss)) => {
                let (Some(di), Some(si)) = (cat.image(d.resource), cat.image(s.resource)) else {
                    self.stats.unknown_buffer += 1;
                    return;
                };
                let (dm, dl, da) = di.subresource(ds);
                let (sm, sl, sa) = si.subresource(ss);
                let full = si.level(sm);
                let (src_off, extent) = match bx {
                    Some(b) => (vk::Offset3D { x: b.left as i32, y: b.top as i32, z: b.front as i32 }, vk::Extent3D { width: b.right.saturating_sub(b.left), height: b.bottom.saturating_sub(b.top), depth: b.back.saturating_sub(b.front).max(1) }),
                    None => (vk::Offset3D::default(), full),
                };
                let r = vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers { aspect_mask: sa, mip_level: sm, base_array_layer: sl, layer_count: 1 },
                    src_offset: src_off,
                    dst_subresource: vk::ImageSubresourceLayers { aspect_mask: da, mip_level: dm, base_array_layer: dl, layer_count: 1 },
                    dst_offset: dst_off,
                    extent,
                };
                self.tape.copy_image(si.image, di.image, &[r]);
                self.stats.copies += 1;
            }
            (K::Subresource(ds), K::Placed { offset, format, width, height, depth, row_pitch }) => {
                let (Some(di), Some(b)) = (cat.image(d.resource), cat.buffer(s.resource)) else {
                    self.stats.unknown_buffer += 1;
                    return;
                };
                let (dm, dl, da) = di.subresource(ds);
                let f = frame::tiling::format(if format == 0 { di.format } else { format }).unwrap_or(frame::tiling::Format { bytes: 4, block: 1, stencil: false });
                let rows = height.div_ceil(f.block);
                let len = u64::from(row_pitch) * u64::from(rows) * u64::from(depth.max(1));
                let Some((buf, boff)) = cat.locate(b.address + offset, len.max(1)) else {
                    self.stats.unknown_buffer += 1;
                    return;
                };
                let (src_off, extent) = match bx {
                    Some(x) => ([x.left, x.top, x.front], vk::Extent3D { width: x.right.saturating_sub(x.left), height: x.bottom.saturating_sub(x.top), depth: x.back.saturating_sub(x.front).max(1) }),
                    None => ([0, 0, 0], vk::Extent3D { width, height, depth: depth.max(1) }),
                };
                let skip = u64::from(src_off[2]) * u64::from(row_pitch) * u64::from(rows) + u64::from(src_off[1] / f.block) * u64::from(row_pitch) + u64::from(src_off[0] / f.block) * u64::from(f.bytes);
                let r = vk::BufferImageCopy {
                    buffer_offset: boff + skip,
                    buffer_row_length: row_pitch / f.bytes.max(1) * f.block,
                    buffer_image_height: rows * f.block,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: da, mip_level: dm, base_array_layer: dl, layer_count: 1 },
                    image_offset: dst_off,
                    image_extent: extent,
                };
                self.tape.copy_to_image(buf, di.image, &[r]);
                self.stats.copies += 1;
            }
            (K::Placed { offset, format, height, depth, row_pitch, .. }, K::Subresource(ss)) => {
                let (Some(si), Some(b)) = (cat.image(s.resource), cat.buffer(d.resource)) else {
                    self.stats.unknown_buffer += 1;
                    return;
                };
                let (sm, sl, sa) = si.subresource(ss);
                let f = frame::tiling::format(if format == 0 { si.format } else { format }).unwrap_or(frame::tiling::Format { bytes: 4, block: 1, stencil: false });
                let rows = height.div_ceil(f.block);
                let len = u64::from(row_pitch) * u64::from(rows) * u64::from(depth.max(1));
                let Some((buf, boff)) = cat.locate(b.address + offset, len.max(1)) else {
                    self.stats.unknown_buffer += 1;
                    return;
                };
                let (src_off, extent) = match bx {
                    Some(x) => (vk::Offset3D { x: x.left as i32, y: x.top as i32, z: x.front as i32 }, vk::Extent3D { width: x.right.saturating_sub(x.left), height: x.bottom.saturating_sub(x.top), depth: x.back.saturating_sub(x.front).max(1) }),
                    None => (vk::Offset3D::default(), si.level(sm)),
                };
                let skip = u64::from(at[2]) * u64::from(row_pitch) * u64::from(rows) + u64::from(at[1] / f.block) * u64::from(row_pitch) + u64::from(at[0] / f.block) * u64::from(f.bytes);
                let r = vk::BufferImageCopy {
                    buffer_offset: boff + skip,
                    buffer_row_length: row_pitch / f.bytes.max(1) * f.block,
                    buffer_image_height: rows * f.block,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: sa, mip_level: sm, base_array_layer: sl, layer_count: 1 },
                    image_offset: src_off,
                    image_extent: extent,
                };
                self.tape.copy_from_image(si.image, buf, &[r]);
                // Title memory the GPU writes: the copies made from those bytes are filled again.
                self.gpu_writes.push((b.address + offset, len.max(1)));
                self.stats.copies += 1;
            }
            _ => self.stats.other_pending += 1,
        }
    }

    /// `ResolveSubresource`: subresource `src_sub` of a multisampled image resolved into
    /// subresource `dst_sub` of a single-sampled one (the device's resolve: the average for
    /// normalised and float formats, one sample for integer ones). A source with one sample is
    /// copied (the API's rule). A depth or stencil resolve is not a device resolve: counted.
    fn resolve(&mut self, dst: u64, dst_sub: u32, src: u64, src_sub: u32, cat: &dyn Catalog) {
        self.writes.copy(dst);
        let (Some(di), Some(si)) = (cat.image(dst), cat.image(src)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let (dm, dl, da) = di.subresource(dst_sub);
        let (sm, sl, sa) = si.subresource(src_sub);
        if sa != vk::ImageAspectFlags::COLOR || da != vk::ImageAspectFlags::COLOR || di.samples > 1 {
            self.stats.other_pending += 1;
            self.stats.other_entries |= 1 << (vicrec::Entry::Resolve as u32);
            return;
        }
        let r = vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers { aspect_mask: sa, mip_level: sm, base_array_layer: sl, layer_count: 1 },
            src_offset: vk::Offset3D::default(),
            dst_subresource: vk::ImageSubresourceLayers { aspect_mask: da, mip_level: dm, base_array_layer: dl, layer_count: 1 },
            dst_offset: vk::Offset3D::default(),
            extent: si.level(sm),
        };
        if si.samples > 1 {
            self.tape.resolve_image(si.image, di.image, &[r]);
        } else {
            self.tape.copy_image(si.image, di.image, &[r]);
        }
        self.stats.copies += 1;
    }

    /// A whole resource copied: buffer to buffer, or every subresource of an image.
    fn copy_resource(&mut self, dst: u64, src: u64, cat: &dyn Catalog) {
        self.writes.copy(dst);
        if let (Some(d), Some(s)) = (cat.buffer(dst), cat.buffer(src)) {
            return self.copy(dst, 0, src, 0, d.size.min(s.size), cat);
        }
        let (Some(di), Some(si)) = (cat.image(dst), cat.image(src)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let mut regions = [vk::ImageCopy::default(); 16];
        let mips = si.mips.min(di.mips).min(16);
        for (m, r) in regions.iter_mut().enumerate().take(mips as usize) {
            let m = m as u32;
            let layers = vk::ImageSubresourceLayers { aspect_mask: si.aspect, mip_level: m, base_array_layer: 0, layer_count: si.layers.min(di.layers) };
            *r = vk::ImageCopy { src_subresource: layers, src_offset: vk::Offset3D::default(), dst_subresource: vk::ImageSubresourceLayers { aspect_mask: di.aspect, ..layers }, dst_offset: vk::Offset3D::default(), extent: si.level(m) };
        }
        self.tape.copy_image(si.image, di.image, &regions[..mips as usize]);
        self.stats.copies += 1;
    }

    /// `ResolveQueryData` as the D3D12 reference path makes it: plausible results, not measured
    /// ones (occlusion: a million samples passed; binary occlusion: visible; timestamps: the GPU
    /// clock, written again at completion; pipeline statistics: zero), written on the GPU in list
    /// order.
    fn resolve_queries(&mut self, kind: u32, count: u32, buffer: u64, offset: u64, cat: &dyn Catalog) {
        let (first, bytes) = match kind {
            0 => (1u64 << 20, 8u64),
            1 => (1, 8),
            2 => (crate::clock::gpu(), 8),
            3 => (0, 88),
            _ => (0, 16),
        };
        let total = u64::from(count) * bytes;
        let Some(b) = cat.buffer(buffer).filter(|b| count > 0 && offset + total <= b.size) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let Some((buf, off)) = cat.locate(b.address + offset, total) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let mut data = vec![0u8; total as usize];
        for i in 0..count as usize {
            data[i * bytes as usize..i * bytes as usize + 8].copy_from_slice(&first.to_le_bytes());
        }
        let (before, after) = barrier::label_release(false);
        self.emit(before);
        self.tape.update_bytes(buf, off, &data);
        self.emit(after);
        if kind == 2 {
            self.stamps.push((b.address + offset, 1, count, bytes));
        } else {
            self.stats.queries_not_measured += u64::from(count);
        }
        self.gpu_writes.push((b.address + offset, total));
        self.stats.labels += 1;
    }

    /// A title label: `bytes` written at title `address` once the work before it is done (the
    /// title's CPU and other queues read it).
    /// `writeback`: the title's flush asks for the texture L2 write-back (`barrier::label_release`).
    fn label(&mut self, address: u64, bytes: &[u8], writeback: bool, cat: &dyn Catalog) {
        let Some((buffer, offset)) = cat.locate(address, bytes.len() as u64) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let (before, after) = barrier::label_release(writeback);
        self.emit(before);
        let mut data = [0u8; 8];
        data[..bytes.len()].copy_from_slice(bytes);
        self.tape.op(Op::Update { buffer, offset, data, len: bytes.len() as u8 });
        self.emit(after);
        self.stats.labels += 1;
    }

    fn copy(&mut self, dst: u64, dst_offset: u64, src: u64, src_offset: u64, len: u64, cat: &dyn Catalog) {
        // A copy of nothing copies nothing (a zero-sized region is not allowed: VUID-VkBufferCopy-size-01988).
        if len == 0 {
            return;
        }
        let (Some(d), Some(s)) = (cat.buffer(dst), cat.buffer(src)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let (Some((db, doff)), Some((sb, soff))) = (cat.locate(d.address + dst_offset, len), cat.locate(s.address + src_offset, len)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        self.tape.copy_buffer(sb, db, &[vk::BufferCopy { src_offset: soff, dst_offset: doff, size: len }]);
        self.gpu_writes.push((d.address + dst_offset, len));
        self.stats.copies += 1;
    }

    /// `len` bytes from title address `src` to title address `dst`, through the title window.
    fn copy_memory(&mut self, dst: u64, src: u64, len: u64, cat: &dyn Catalog) {
        if len == 0 {
            return;
        }
        let (Some((db, doff)), Some((sb, soff))) = (cat.locate(dst, len), cat.locate(src, len)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        self.tape.copy_buffer(sb, db, &[vk::BufferCopy { src_offset: soff, dst_offset: doff, size: len }]);
        self.gpu_writes.push((dst, len));
        self.stats.copies += 1;
    }

    /// The finished tape (the builder is ready for the next list).
    pub fn finish(&mut self) -> Tape {
        self.end_pass();
        std::mem::take(&mut self.tape)
    }

    #[inline]
    fn end_pass(&mut self) {
        if self.gfx.pass_open {
            self.tape.op(Op::EndPass);
            self.gfx.pass_open = false;
        }
    }

    /// The list's targets from their records (`depth`: the depth target's slot, if any).
    fn targets(&mut self, handles: &[u64], depth: Option<u64>, cat: &dyn Catalog, list: Option<&crate::stream::ListRec>) {
        let at = self.at;
        let resolve = |h: u64, is_depth: bool, stats: &mut ListStats| -> Option<(TargetInfo, u64)> {
            let Some(r) = list.and_then(|l| l.target_at(h, at)) else {
                stats.target_no_record += 1;
                return None;
            };
            let t = cat.target(r.resource, &r.desc, is_depth);
            if t.is_none() {
                stats.unknown_target += 1;
            }
            t.map(|t| (t, r.resource))
        };
        let mut colors = [None; 8];
        let n = handles.len().min(8);
        for (k, &h) in handles.iter().take(n).enumerate() {
            colors[k] = resolve(h, false, &mut self.stats).map(|(t, r)| {
                self.writes.target(r);
                t
            });
        }
        let d = depth.and_then(|h| resolve(h, true, &mut self.stats)).map(|(t, r)| {
            self.writes.target(r);
            t
        });
        if colors[..n] != self.gfx.colors[..self.gfx.color_count] || n != self.gfx.color_count || d != self.gfx.depth {
            self.end_pass();
            self.gfx.colors = colors;
            self.gfx.color_count = n;
            self.gfx.depth = d;
            self.gfx.dirty |= D_TARGETS | D_RECTS;
        }
    }

    /// The render area: the smallest extent of the bound attachments.
    fn area(&self) -> vk::Extent2D {
        let mut e = vk::Extent2D { width: u32::MAX, height: u32::MAX };
        for t in self.gfx.colors[..self.gfx.color_count].iter().flatten().chain(self.gfx.depth.iter()) {
            e.width = e.width.min(t.extent.width);
            e.height = e.height.min(t.extent.height);
        }
        if e.width != u32::MAX {
            return e;
        }
        // No attachment (D3D12 draws with no target bound, writing UAVs only): the viewports'
        // reach, within the largest framebuffer every device takes.
        let mut w = 1.0f32;
        let mut h = 1.0f32;
        for v in &self.gfx.viewports[..self.gfx.viewport_count] {
            w = w.max(v.x + v.w);
            h = h.max(v.y + v.h);
        }
        vk::Extent2D { width: (w.ceil() as u32).clamp(1, 16384), height: (h.ceil() as u32).clamp(1, 16384) }
    }

    /// The layers of a pass over the current targets: those every attachment has (a layered
    /// target: cube faces, cascades, depth slices), 1 without attachments.
    fn pass_layers(&self) -> u32 {
        self.gfx.colors[..self.gfx.color_count].iter().flatten().chain(self.gfx.depth.iter()).map(|t| t.range.layer_count).min().unwrap_or(1)
    }

    /// Opens the pass over the current targets when none is open.
    fn begin_pass(&mut self) {
        if self.gfx.pass_open {
            return;
        }
        let area = self.area();
        if self.gfx.color_count == 0 && self.gfx.depth.is_none() && u64::from(area.width) * u64::from(area.height) > u64::from(self.stats.no_target_area.0) * u64::from(self.stats.no_target_area.1) {
            self.stats.no_target_area = (area.width, area.height);
        }
        let colors: [crate::tape::Attachment; 8] = std::array::from_fn(|k| attachment_of(self.gfx.colors.get(k).copied().flatten()));
        let depth = self.gfx.depth.map(|t| attachment_of(Some(t)));
        let stencil = self.gfx.depth.is_some_and(|t| t.stencil);
        let layers = self.pass_layers();
        self.order_attachments();
        self.tape.begin_pass_layered(vk::Rect2D { offset: vk::Offset2D::default(), extent: area }, layers, &colors[..self.gfx.color_count], depth, stencil);
        self.gfx.pass_open = true;
        self.stats.passes += 1;
    }

    /// Before a title copy: the console's copy synchronisation (outside the no-sync copy mode).
    /// Returns the copies made so far (`copy_end`).
    fn copy_begin(&mut self) -> u64 {
        self.end_pass();
        if self.no_sync & NO_SYNC_COPY == 0 {
            self.serialize_before(barrier::COPY_OP);
        }
        self.stats.copies
    }

    /// After a title copy (when one was made, outside the no-sync copy mode).
    fn copy_end(&mut self, copies: u64) {
        if self.stats.copies != copies && self.no_sync & NO_SYNC_COPY == 0 {
            self.serialize_after(barrier::COPY_OP);
        }
    }

    /// Before a serialised operation of stages and accesses `op`: every earlier command done.
    /// Not again right after the previous serialised operation's own barrier: that operation
    /// waited for everything before it and everything after it waits for it.
    fn serialize_before(&mut self, op: (vk::PipelineStageFlags2, vk::AccessFlags2)) {
        if self.tape.ops.len() != self.serialized_at {
            self.emit(barrier::serialized_before(op));
        }
    }

    /// After a serialised operation: every later command waits for it.
    fn serialize_after(&mut self, op: (vk::PipelineStageFlags2, vk::AccessFlags2)) {
        self.emit(barrier::serialized_after(op));
        self.serialized_at = self.tape.ops.len();
    }

    /// A barrier into the tape (not again when the tape's last op is the same barrier). One whose
    /// source covers attachment output orders every attachment write before it: the pass written
    /// images are forgotten.
    fn emit(&mut self, m: MemBarrier) {
        // (Behind the empty epoch mark the last barrier recorded.)
        let ops = &self.tape.ops;
        let last = match ops.last() {
            Some(Op::Prologue(u32::MAX)) => ops.len().checked_sub(2).map(|i| &ops[i]),
            other => other,
        };
        if let Some(&Op::Barrier { mem, images }) = last {
            if images.len == 0 && mem.len == 1 && self.tape.mem_barriers[mem.start as usize] == m {
                return;
            }
        }
        type S = vk::PipelineStageFlags2;
        let s = m.src_stage;
        type A = vk::AccessFlags2;
        let attachment_writes = A::MEMORY_WRITE | A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
        if s.intersects(S::ALL_COMMANDS | S::ALL_GRAPHICS) || s.contains(S::COLOR_ATTACHMENT_OUTPUT | S::LATE_FRAGMENT_TESTS) && m.src_access.intersects(attachment_writes) {
            self.attached_len = 0;
            self.attached_full = false;
        }
        self.tape.barrier(&[m], &[]);
        if !self.gfx.pass_open {
            self.new_epoch();
        }
    }

    /// An epoch starts here (outside any pass): its mark, and the compute state its prologue's
    /// rewrite passes put back.
    fn new_epoch(&mut self) {
        self.epoch = self.tape.epoch_mark();
        self.epoch_state = EpochState {
            compute: if self.bound_point == vk::PipelineBindPoint::COMPUTE { self.bound } else { vk::Pipeline::null() },
            compute_layout: self.offsets_for[1],
            push: self.last_push,
            push_len: self.last_push_len,
            push_layout: self.last_push_layout,
        };
    }

    /// An indirect rewrite pass (`IndirectPass` of `generated[at]`) put at the current epoch's
    /// start, not where the call is: the title's arguments cannot change within the epoch (a
    /// GPU write to them needs a barrier, which starts a new epoch), and the call's pass goes on
    /// unbroken (vkback clamped its records in the epoch's prologue the same way). After the
    /// epoch's rewrite passes, the compute state they disturbed is put back as it was there.
    fn hoist_indirect(&mut self, at: u32, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        let st = self.epoch_state;
        self.tape.place_at_epoch(self.epoch, Op::IndirectPass { at, pipeline, layout }, |t| {
            // One barrier after all the epoch's rewrite passes, then the compute state as it was.
            t.barrier(&[crate::indirect::PASSES_DONE], &[]);
            if st.compute != vk::Pipeline::null() {
                t.op(Op::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline: st.compute });
            }
            if st.compute_layout != vk::PipelineLayout::null() {
                t.descriptor_offsets(vk::PipelineBindPoint::COMPUTE, st.compute_layout, 0, &[0, 0]);
                t.op(Op::EmbeddedSamplers { point: vk::PipelineBindPoint::COMPUTE, layout: st.compute_layout, set: 2 });
            }
            if st.push_layout != vk::PipelineLayout::null() && st.push_len > 0 {
                t.push_constants(st.push_layout, 0, bytemuck_words(&st.push[..st.push_len as usize]));
            }
        });
    }


    /// Before a pass: D3D12 orders draws to one target by itself, Vulkan only inside a render
    /// pass instance. A pass over an image an earlier pass of the list wrote since the last barrier
    /// over attachments waits for that pass's attachment writes (vkback `att_written`): blending,
    /// depth tests and loads read what the earlier pass wrote.
    fn order_attachments(&mut self) {
        let mut images = [vk::Image::null(); 9];
        for (k, t) in self.gfx.colors[..self.gfx.color_count].iter().flatten().chain(self.gfx.depth.iter()).enumerate() {
            images[k] = t.image;
        }
        let images = images.iter().copied().filter(|i| *i != vk::Image::null());
        let hit = self.attached_full || images.clone().any(|i| self.attached[..self.attached_len].contains(&i));
        if hit {
            type S = vk::PipelineStageFlags2;
            type A = vk::AccessFlags2;
            let stages = S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
            self.tape.barrier(&[MemBarrier { src_stage: stages, src_access: A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE, dst_stage: stages, dst_access: A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE }], &[]);
            self.stats.attachment_orders += 1;
            self.attached_len = 0;
            self.attached_full = false;
        }
        for i in images {
            if self.attached[..self.attached_len].contains(&i) {
                continue;
            }
            if self.attached_len == ATTACHED {
                self.attached_full = true;
                break;
            }
            self.attached[self.attached_len] = i;
            self.attached_len += 1;
        }
    }

    /// Everything a draw needs in the tape: the pass, the pipeline, the push block, the dynamic
    /// state that changed, the vertex and index buffers. False (counted) when it cannot draw.
    fn ready_to_draw(&mut self, cat: &dyn Catalog, vertices: bool, indexed: bool) -> bool {
        // No target bound: drawn in a pass without attachments over the viewports (counted, not
        // ignored).
        if self.gfx.color_count == 0 && self.gfx.depth.is_none() {
            self.stats.draws_no_targets += 1;
            if !targetless_draws() {
                return false;
            }
        }
        // A topology the core does not know draws nothing it could stand for (mesh draws have none).
        if vertices && crate::gfx::topology(self.gfx.topology).is_none() {
            self.stats.topology_unknown += 1;
            return false;
        }
        self.begin_pass();
        let Some(p) = self.bind(cat, vk::PipelineBindPoint::GRAPHICS) else { return false };
        self.push(p, false, 0, cat);
        let mut dirty = std::mem::take(&mut self.gfx.dirty);
        // A mesh pipeline takes no vertex state; the vertex pipeline after one sets it all again.
        let mesh = !p.stages.contains(vk::ShaderStageFlags::VERTEX);
        if mesh {
            self.gfx.mesh_bound = true;
            self.gfx.vertex_bound = 0;
            self.gfx.dirty |= dirty & (D_TOPOLOGY | D_VERTEX | D_INDEX);
            dirty &= !(D_TOPOLOGY | D_VERTEX | D_INDEX);
        } else if std::mem::take(&mut self.gfx.mesh_bound) {
            dirty |= D_TOPOLOGY | D_VERTEX;
            self.gfx.restart = None;
        }
        if dirty & D_RECTS != 0 {
            let (vps, scs, n) = crate::gfx::rects(&self.gfx.viewports[..self.gfx.viewport_count], &self.gfx.scissors[..self.gfx.scissor_count], self.area());
            self.tape.viewports(&vps[..n]);
            self.tape.scissors(&scs[..n]);
        }
        if dirty & D_TOPOLOGY != 0 {
            if let Some(t) = crate::gfx::topology(self.gfx.topology) {
                self.tape.op(Op::Topology(t));
            }
        }
        let strip = matches!(self.gfx.topology, 3 | 5 | 11 | 13);
        let restart = p.restart && strip;
        if !mesh && self.gfx.restart != Some(restart) {
            self.tape.op(Op::PrimitiveRestart(restart));
            self.gfx.restart = Some(restart);
        }
        if dirty & D_STENCIL != 0 {
            self.tape.op(Op::StencilRef(self.gfx.stencil_ref));
        }
        if dirty & D_BLEND != 0 {
            self.tape.op(Op::BlendConstants(self.gfx.blend));
        }
        if dirty & D_BOUNDS != 0 {
            self.tape.op(Op::DepthBounds(self.gfx.bounds.0, self.gfx.bounds.1));
        }
        // Every binding the pipeline reads gets a buffer and a stride (VUID-vkCmdDraw-None-04007,
        // -pStrides-04913): a pipeline that reads a slot the tape has not bound yet binds again.
        if vertices && !mesh && p.vertex_slots & !self.gfx.vertex_bound != 0 {
            dirty |= D_VERTEX;
        }
        if vertices && dirty & D_VERTEX != 0 {
            // Each slot up to the last one the pipeline reads or the title gave: the title's buffer
            // (its address, size and stride), or no buffer where the title gave none (reads give
            // zero: robustness2's null binding, the API's unbound slot).
            let mut bufs = [(vk::Buffer::null(), 0u64, 0u64, 0u64); 16];
            let given = self.gfx.vertex.iter().rposition(Option::is_some).map_or(0, |k| k + 1);
            let n = given.max(16 - p.vertex_slots.leading_zeros() as usize);
            for slot in 0..n {
                match self.gfx.vertex[slot] {
                    Some(v) => match cat.locate(v.address, u64::from(v.size).max(1)) {
                        Some((b, o)) => bufs[slot] = (b, o, u64::from(v.size), u64::from(v.stride)),
                        None => {
                            // Not drawn rather than drawn from other bytes.
                            self.stats.vertex_unlocated += 1;
                            umem::loud::fail("xuma-render: a vertex buffer outside the title memory the device maps (draw not made)", || format!("slot {slot} address {:#x} size {} stride {}", v.address, v.size, v.stride));
                            self.gfx.dirty |= dirty & (D_VERTEX | D_INDEX);
                            return false;
                        }
                    },
                    None if p.vertex_slots & (1 << slot) != 0 => self.stats.vertex_unbound_reads += 1,
                    None => {}
                }
            }
            if n > 0 {
                self.tape.vertex_buffers(0, &bufs[..n]);
            }
            self.gfx.vertex_bound = ((1u32 << n) - 1) as u16;
        }
        if indexed && dirty & D_INDEX != 0 {
            match self.gfx.index.and_then(|v| cat.locate(v.address, u64::from(v.size).max(1)).map(|(b, o)| (b, o, v.format))) {
                Some((b, o, f)) => self.tape.op(Op::IndexBuffer { buffer: b, offset: o, kind: if f == 57 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 } }),
                None => {
                    self.stats.unknown_buffer += 1;
                    self.gfx.dirty |= D_INDEX;
                    return false;
                }
            }
        } else if !indexed {
            // Keep the index buffer pending for the next indexed draw.
            self.gfx.dirty |= dirty & D_INDEX;
        }
        if !vertices {
            self.gfx.dirty |= dirty & D_VERTEX;
        }
        true
    }

    /// A clear of the target at slot `handle`:
    /// * rectangles of an attachment of the current pass: inside that pass;
    /// * rectangles of another target, or depth slices of a 3D target: in a pass of its own over
    ///   that target (an image clear takes neither rectangles nor a 3D image's slices; clearing
    ///   the whole image instead would clear what the title did not ask);
    /// * else the view's subresources, on the image outside any pass.
    fn clear(&mut self, handle: u64, depth: bool, value: impl Fn(&TargetInfo) -> (vk::ClearValue, vk::ImageAspectFlags), rects: &[frame::d3d::Rect], cat: &dyn Catalog, list: Option<&crate::stream::ListRec>) {
        let Some(t) = list.and_then(|l| l.target_at(handle, self.at)).and_then(|r| cat.target(r.resource, &r.desc, depth)) else {
            self.stats.unknown_target += 1;
            return;
        };
        let (v, aspect) = value(&t);
        if aspect.is_empty() {
            return;
        }
        self.stats.clears += 1;
        // The console serialises clears: its driver synchronises before and after each one (it may
        // clear with a dispatch while draws to the target are in flight), unless the list is in
        // the no-sync clear mode, where the title answers for the hazards.
        let sync = self.no_sync & NO_SYNC_CLEAR == 0;
        // (Its stages: those of an attachment clear in a pass of its own, or of an image clear.)
        let op = if !rects.is_empty() || t.slices { barrier::CLEAR_PASS_OP } else { barrier::CLEAR_IMAGE_OP };
        if !rects.is_empty() || t.slices {
            let whole = [frame::d3d::Rect { left: 0, top: 0, right: t.extent.width as i32, bottom: t.extent.height as i32 }];
            let rects = if rects.is_empty() { &whole[..] } else { rects };
            let bound = if depth { self.gfx.depth == Some(t) } else { self.gfx.colors[..self.gfx.color_count].iter().any(|c| *c == Some(t)) };
            // Inside the current pass only when that pass covers the target whole, with its layers.
            let in_pass = bound && self.pass_layers() == t.range.layer_count && self.area() == t.extent;
            let index = if in_pass && !depth { self.gfx.colors[..self.gfx.color_count].iter().position(|c| *c == Some(t)).unwrap_or(0) as u32 } else { 0 };
            if in_pass {
                self.begin_pass();
            } else {
                self.end_pass();
                if sync {
                    self.serialize_before(op);
                }
                let att = attachment_of(Some(t));
                let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: t.extent };
                if depth {
                    self.tape.begin_pass_layered(area, t.range.layer_count, &[], Some(att), t.stencil);
                } else {
                    self.tape.begin_pass_layered(area, t.range.layer_count, &[att], None, false);
                }
                self.stats.passes += 1;
            }
            // Rectangles in sixteens (the tape's payload is a slice; no allocation here).
            for chunk in rects.chunks(16) {
                let mut cl: [(vk::ClearAttachment, vk::ClearRect); 16] = [(vk::ClearAttachment::default(), vk::ClearRect::default()); 16];
                let mut n = 0;
                for r in chunk {
                    // The rectangle inside the target (an attachment clear outside it is not allowed).
                    let (x0, y0) = (r.left.clamp(0, t.extent.width as i32), r.top.clamp(0, t.extent.height as i32));
                    let (x1, y1) = (r.right.clamp(x0, t.extent.width as i32), r.bottom.clamp(y0, t.extent.height as i32));
                    if x1 == x0 || y1 == y0 {
                        continue;
                    }
                    cl[n] = (
                        vk::ClearAttachment { aspect_mask: aspect, color_attachment: index, clear_value: v },
                        vk::ClearRect { rect: vk::Rect2D { offset: vk::Offset2D { x: x0, y: y0 }, extent: vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 } }, base_array_layer: 0, layer_count: t.range.layer_count },
                    );
                    n += 1;
                }
                if n > 0 {
                    self.tape.clear_attachments(&cl[..n]);
                }
            }
            if !in_pass {
                self.tape.op(Op::EndPass);
                if sync {
                    self.serialize_after(op);
                }
            }
            return;
        }
        self.end_pass();
        let range = vk::ImageSubresourceRange { aspect_mask: aspect, ..t.range };
        // The clear writes after what came before and before what follows: a pass loading the
        // image after it read it unsynchronised (read after write, sync validation in xr17).
        if sync {
                    self.serialize_before(op);
                }
        // SAFETY: plain union reads of the value this clear made for its own aspect.
        if depth {
            self.tape.op(Op::ClearDepth { image: t.image, value: unsafe { v.depth_stencil }, range });
        } else {
            self.tape.op(Op::ClearColor { image: t.image, value: unsafe { v.color }, range });
        }
        if sync {
                    self.serialize_after(op);
                }
    }
}

/// The entry number of a list call (for the left-out mask).
fn list_entry(c: &Call<'_>) -> Option<u32> {
    use vicrec::Entry as E;
    Some(match c {
        Call::Resolve { .. } => E::Resolve,
        Call::CopyMemory { .. } => E::CopyMemory,
        Call::QueryMark { .. } => E::QueryMark,
        Call::ResolveQueries { .. } => E::ResolveQueries,
        Call::DispatchX(_) => E::DispatchX,
        Call::Sync { .. } => E::Sync,
        Call::AllocateUpload { .. } => E::AllocateUpload,
        Call::CopyTextureRegionX(_) => E::CopyTextureRegionX,
        Call::CopyResourceX(_) => E::CopyResourceX,
        Call::ListResetX(_) => E::ListResetX,
        Call::ListReset { .. } => E::ListReset,
        Call::HwRtBuild(_) => E::HwRtBuild,
        Call::HwRtCopy { .. } => E::HwRtCopy,
        _ => return None,
    } as u32)
}

/// The tape attachment of a target (loaded and stored: the title's contents carry over).
fn attachment_of(t: Option<TargetInfo>) -> crate::tape::Attachment {
    crate::tape::Attachment {
        view: t.map_or(vk::ImageView::null(), |t| t.view),
        layout: vk::ImageLayout::GENERAL,
        load: vk::AttachmentLoadOp::LOAD,
        store: vk::AttachmentStoreOp::STORE,
        clear: vk::ClearValue::default(),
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
        fn target(&self, _: u64, _: &[u32; 6], _: bool) -> Option<TargetInfo> {
            None
        }
        fn image(&self, _: u64) -> Option<ImageRef> {
            None
        }
        fn signature(&self, _: u64) -> Option<&Signature> {
            None
        }
    }

    fn cat() -> Cat {
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 0, 0), (1, 1, 2, 0)], user_dwords: 2 }]).unwrap();
        Cat { p: PipelineEntry { pipeline: vk::Pipeline::from_raw(5), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::COMPUTE, push, threads: [64, 1, 1], vertex_slots: 0, restart: false, stages: vk::ShaderStageFlags::COMPUTE, cached: true, stores: Default::default() } }
    }

    /// A catalog with one RT record: a title's compacting copy of a bottom level (nothing but the
    /// copy in it).
    struct RtCat(Cat, crate::rt::RtRecord);
    impl Catalog for RtCat {
        fn pipeline(&self, id: u64) -> Option<&PipelineEntry> {
            self.0.pipeline(id)
        }
        fn view_heap_start(&self, id: u64) -> Option<u64> {
            self.0.view_heap_start(id)
        }
        fn buffer(&self, id: u64) -> Option<BufferRes> {
            self.0.buffer(id)
        }
        fn locate(&self, address: u64, len: u64) -> Option<(vk::Buffer, u64)> {
            self.0.locate(address, len)
        }
        fn push_ctx(&self) -> PushCtx {
            self.0.push_ctx()
        }
        fn target(&self, r: u64, d: &[u32; 6], depth: bool) -> Option<TargetInfo> {
            self.0.target(r, d, depth)
        }
        fn image(&self, id: u64) -> Option<ImageRef> {
            self.0.image(id)
        }
        fn signature(&self, id: u64) -> Option<&Signature> {
            self.0.signature(id)
        }
        fn rt_record(&self, list: u32, ordinal: u32) -> Option<&crate::rt::RtRecord> {
            (list == 0 && ordinal == 0).then_some(&self.1)
        }
    }

    /// A compute and a graphics pipeline of one layout.
    struct Both(Cat, PipelineEntry);
    impl Catalog for Both {
        fn pipeline(&self, id: u64) -> Option<&PipelineEntry> {
            if id == 8 { Some(&self.1) } else { self.0.pipeline(id) }
        }
        fn view_heap_start(&self, id: u64) -> Option<u64> {
            self.0.view_heap_start(id)
        }
        fn buffer(&self, id: u64) -> Option<BufferRes> {
            self.0.buffer(id)
        }
        fn locate(&self, address: u64, len: u64) -> Option<(vk::Buffer, u64)> {
            self.0.locate(address, len)
        }
        fn push_ctx(&self) -> PushCtx {
            self.0.push_ctx()
        }
        fn target(&self, r: u64, d: &[u32; 6], depth: bool) -> Option<TargetInfo> {
            self.0.target(r, d, depth)
        }
        fn image(&self, id: u64) -> Option<ImageRef> {
            self.0.image(id)
        }
        fn signature(&self, id: u64) -> Option<&Signature> {
            self.0.signature(id)
        }
    }

    /// One layout tracked for both bind points left the graphics one without descriptors in every
    /// list that had dispatched first: pixel shaders read slots at random (xr30-xr72).
    #[test]
    fn each_bind_point_gets_its_descriptors_though_the_layout_is_the_same() {
        let compute = cat();
        let graphics = PipelineEntry { pipeline: vk::Pipeline::from_raw(8), point: vk::PipelineBindPoint::GRAPHICS, stages: vk::ShaderStageFlags::ALL_GRAPHICS, ..cat().p };
        let c = Both(compute, graphics);
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        for _ in 0..2 {
            b.pipeline = 7;
            b.bind(&c, vk::PipelineBindPoint::COMPUTE).unwrap();
            b.pipeline = 8;
            b.bind(&c, vk::PipelineBindPoint::GRAPHICS).unwrap();
        }
        let t = b.finish();
        for want in [vk::PipelineBindPoint::COMPUTE, vk::PipelineBindPoint::GRAPHICS] {
            let offsets = t.flat().filter(|o| matches!(o, Op::DescriptorOffsets { point, .. } if *point == want)).count();
            let samplers = t.flat().filter(|o| matches!(o, Op::EmbeddedSamplers { point, .. } if *point == want)).count();
            assert_eq!((offsets, samplers), (1, 1), "{want:?}");
        }
    }

    /// A title copy of zero bytes records no copy: Vulkan forbids a zero-sized region
    /// (VUID-VkBufferCopy-size-01988).
    #[test]
    fn a_copy_of_zero_bytes_records_nothing() {
        let c = cat();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::CopyBufferRegion { dst: 9, dst_offset: 0, src: 9, src_offset: 64, len: 0 }, &c, None);
        b.call(&Call::CopyBufferRegion { dst: 9, dst_offset: 0, src: 9, src_offset: 64, len: 16 }, &c, None);
        let t = b.finish();
        let sizes: Vec<u64> = t.flat().filter_map(|o| match *o { Op::CopyBuffer { regions, .. } => Some(t.regions[regions.start as usize].size), _ => None }).collect();
        assert_eq!(sizes, [16]);
    }

    fn barriers(t: &Tape) -> Vec<MemBarrier> {
        t.flat().filter_map(|o| match *o { Op::Barrier { mem, .. } => Some(crate::tape::Span::of(&t.mem_barriers, mem).to_vec()), _ => None }).flatten().collect()
    }

    /// DispatchX runs (vkback `dispatch_x`): plain counts as groups; with flag 0x20 the counts
    /// are threads, run as whole groups, the program told the threads in x.
    #[test]
    fn dispatch_x_runs_groups_or_threads() {
        let c = cat();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        let words = |w: [u32; 4]| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        b.call(&Call::DispatchX(&words([3, 2, 1, 0])), &c, None);
        b.call(&Call::DispatchX(&words([130, 1, 1, 0x20])), &c, None);
        let t = b.finish();
        let d: Vec<(u32, u32, u32)> = t.flat().filter_map(|o| match *o { Op::Dispatch { x, y, z } => Some((x, y, z)), _ => None }).collect();
        assert_eq!(d, [(3, 2, 1), (3, 1, 1)], "130 threads in groups of 64: 3 groups");
        assert_eq!(b.stats.other_pending, 0);
    }

    /// A direct DispatchMeshX draws `groups` mesh groups (vkback `dispatch_mesh_x`); one whose
    /// count is in GPU memory is not run and is counted.
    #[test]
    fn dispatch_mesh_x_draws_its_groups() {
        let compute = cat();
        let graphics = PipelineEntry { pipeline: vk::Pipeline::from_raw(8), point: vk::PipelineBindPoint::GRAPHICS, stages: vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT, ..cat().p };
        let c = Both(compute, graphics);
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 8, 0);
        b.call(&Call::DispatchMeshX { groups: 5, a: 0, b: 0, c: 0 }, &c, None);
        let t = b.finish();
        assert!(t.flat().any(|o| matches!(o, Op::DrawMesh { x: 5, y: 1, z: 1 })));
        assert_eq!((b.stats.draws, b.stats.graphics_pending), (1, 0));
        // An amplification launch or a payload pointer needs the program's pointer ABI: not run.
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 8, 0);
        b.call(&Call::DispatchMeshX { groups: 5, a: 0, b: 0, c: 0x1000 }, &c, None);
        assert_eq!((b.stats.draws, b.stats.graphics_pending), (0, 1));
    }

    /// Ordering points without a title barrier get a full one: a list's start (the worker calls
    /// `boundary`) and a value wait (C9.6; vkback's barrier at each list start).
    #[test]
    fn a_value_wait_and_a_list_start_are_full_barriers() {
        let c = cat();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.boundary();
        b.call(&Call::Dispatch { x: 1, y: 1, z: 1 }, &c, None);
        b.call(&Call::WaitValue { address: 0x10_0000, op: 3, value: 1, mask: u32::MAX }, &c, None);
        b.call(&Call::Dispatch { x: 1, y: 1, z: 1 }, &c, None);
        let t = b.finish();
        let all = barriers(&t);
        assert_eq!(all.len(), 2);
        for m in all {
            assert_eq!((m.src_stage, m.dst_stage), (vk::PipelineStageFlags2::ALL_COMMANDS, vk::PipelineStageFlags2::ALL_COMMANDS));
            assert!(m.src_access.contains(vk::AccessFlags2::MEMORY_WRITE) && m.dst_access.contains(vk::AccessFlags2::MEMORY_READ));
        }
        assert!(matches!(t.flat().next(), Some(Op::Barrier { .. })), "the list starts with it");
        assert_eq!(b.stats.boundaries, 2);
    }

    /// A label waits for every earlier command (the bottom of the pipe); their writes reach the
    /// host only when the title's flush asks for the texture L2 write-back; later GPU work does
    /// not wait for the label.
    #[test]
    fn a_label_waits_for_earlier_work_and_writes_back_when_asked() {
        type S = vk::PipelineStageFlags2;
        type A = vk::AccessFlags2;
        let c = cat();
        for (flush, writeback) in [(0, false), (L2_WRITEBACK, true)] {
            let mut b = ListBuilder::default();
            b.begin(Tape::default(), 7, 0);
            b.call(&Call::Write32 { address: 0x10_0000, value: 5, a: flush, b: 0 }, &c, None);
            let all = barriers(&b.finish());
            assert_eq!(all.len(), 2);
            assert_eq!(all[0].src_stage, S::ALL_COMMANDS);
            assert_eq!(all[0].src_access.contains(A::MEMORY_WRITE), writeback);
            assert_eq!(all[0].dst_access.contains(A::HOST_READ), writeback);
            assert!(all[1].src_access.contains(A::TRANSFER_WRITE) && all[1].dst_stage == S::HOST && all[1].dst_access == A::HOST_READ);
        }
    }

    fn clear_cat() -> (GfxCat, crate::stream::ListRec) {
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 0, 0)], user_dwords: 1 }]).unwrap();
        let c = GfxCat { p: PipelineEntry { pipeline: vk::Pipeline::from_raw(5), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::GRAPHICS, push, threads: [1, 1, 1], vertex_slots: 0, restart: false, stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, cached: true, stores: Default::default() } };
        let mut list = crate::stream::ListRec::default();
        list.targets.push((0x500, frame::views::TargetRecord { tag: 0, described: false, resource: 42, desc: [0; 6] }));
        (c, list)
    }

    /// Clears and copies are serialised (a full barrier before and after each), except in the
    /// console's no-sync modes, where only the hints that enter and leave them synchronise.
    #[test]
    fn clears_and_copies_are_serialised_outside_the_no_sync_modes() {
        let (g, list) = clear_cat();
        let c = SigCat(g, Signature::default());
        let clear = Call::ClearRtv { handle: 0x500, color: [0.0; 4], rects: vec![] };
        let copy = Call::CopyBufferRegion { dst: 9, dst_offset: 0, src: 9, src_offset: 64, len: 16 };
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&clear, &c, Some(&list));
        b.call(&copy, &c, Some(&list));
        let shape = |t: &Tape| t.flat().map(|o| match o { Op::Barrier { .. } => 'B', Op::ClearColor { .. } => 'L', Op::CopyBuffer { .. } => 'C', _ => '?' }).collect::<String>();
        let t = b.finish();
        assert_eq!(shape(&t), "BLBCB", "one barrier shared between the clear and the copy");
        // The clear waited for everything and everything waits for it, in its own stages; the copy
        // after it needs no barrier before it (the clear's covers it), one after.
        assert_eq!(barriers(&t), [barrier::serialized_before(barrier::CLEAR_IMAGE_OP), barrier::serialized_after(barrier::CLEAR_IMAGE_OP), barrier::serialized_after(barrier::COPY_OP)]);
        assert!(!barriers(&t)[0].dst_stage.intersects(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::FRAGMENT_SHADER));
        // DONT_SYNC_ON_CLEAR_OR_COPY (4): a barrier at the hint going in and going out only.
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::DriverHint { feature: 4, value: 1 }, &c, Some(&list));
        b.call(&clear, &c, Some(&list));
        b.call(&copy, &c, Some(&list));
        b.call(&Call::DriverHint { feature: 4, value: 0 }, &c, Some(&list));
        assert_eq!(shape(&b.finish()), "BLCB");
        // ResetX with flag 2 (no-sync clears): the clear bare, the copy serialised.
        let mut reset = vec![0u8; 20];
        reset[16..20].copy_from_slice(&2u32.to_le_bytes());
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::ListResetX(&reset), &c, Some(&list));
        b.call(&clear, &c, Some(&list));
        b.call(&copy, &c, Some(&list));
        assert_eq!(shape(&b.finish()), "LBCB");
    }

    /// A split transition is immediate at its BEGIN_ONLY half (the console's near side); its
    /// END_ONLY half records nothing.
    #[test]
    fn a_split_transition_waits_at_its_begin() {
        let c = cat();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::Barrier(vec![ResBarrier::Transition { resource: 2, subresource: 0, before: 0x8, after: 0x80, flags: 1 }]), &c, None);
        assert_eq!(barriers(&b.tape), [barrier::transition(0x8, 0x80)]);
        b.call(&Call::Barrier(vec![ResBarrier::Transition { resource: 2, subresource: 0, before: 0x8, after: 0x80, flags: 2 }]), &c, None);
        assert_eq!(barriers(&b.finish()).len(), 1);
    }

    #[test]
    fn a_compacting_copy_alone_is_recorded() {
        let rec = crate::rt::RtRecord { compactions: vec![(vk::AccelerationStructureKHR::from_raw(1), vk::AccelerationStructureKHR::from_raw(2))], ..Default::default() };
        let c = RtCat(cat(), rec);
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::HwRtCopy { dest: 0x2000, src: 0x1000, mode: 1 }, &c, None);
        let t = b.finish();
        assert_eq!(t.rt.len(), 1, "the copy's record is in the tape");
        assert!(t.flat().any(|o| matches!(o, Op::Rt(0))));
    }

    #[test]
    fn a_dispatch_loop_binds_once_and_pushes_only_changes() {
        let c = cat();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::Heaps(vec![3]), &c, None);
        b.call(&Call::ComputeTable { slot: 1, handle: 0x1000 + 64 }, &c, None);
        for i in 0..100 {
            b.call(&Call::ComputeConstant { slot: 0, value: i / 10, offset: 0 }, &c, None);
            b.call(&Call::Dispatch { x: 4, y: 1, z: 1 }, &c, None);
        }
        assert_eq!(b.stats.dispatches, 100);
        assert_eq!(b.stats.binds, 1, "one bind for a hundred dispatches of one pipeline");
        assert_eq!(b.stats.pushes, 10, "a push only when the constant changed");
        let t = b.finish();
        match *t.flat().find(|o| matches!(o, Op::Push { .. })).unwrap() {
            Op::Push { bytes, .. } => {
                let w: Vec<u32> = t.bytes[bytes.start as usize..(bytes.start + bytes.len) as usize].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                assert_eq!(w, [0, 64], "constant, then the table's byte offset from the heap's start");
            }
            _ => unreachable!(),
        }
    }

    struct GfxCat {
        p: PipelineEntry,
    }

    impl Catalog for GfxCat {
        fn pipeline(&self, id: u64) -> Option<&PipelineEntry> {
            (id == 7).then_some(&self.p)
        }
        fn view_heap_start(&self, _: u64) -> Option<u64> {
            Some(0)
        }
        fn buffer(&self, _: u64) -> Option<BufferRes> {
            None
        }
        fn locate(&self, address: u64, _: u64) -> Option<(vk::Buffer, u64)> {
            Some((vk::Buffer::from_raw(1), address))
        }
        fn push_ctx(&self) -> PushCtx {
            PushCtx::default()
        }
        fn target(&self, resource: u64, _: &[u32; 6], _: bool) -> Option<TargetInfo> {
            Some(TargetInfo {
                view: vk::ImageView::from_raw(resource),
                image: vk::Image::from_raw(resource),
                extent: vk::Extent2D { width: 1920, height: 1080 },
                range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
                depth: false,
                stencil: false,
                format: vk::Format::R8G8B8A8_UNORM,
                slices: false,
            })
        }
        fn image(&self, _: u64) -> Option<ImageRef> {
            None
        }
        fn signature(&self, _: u64) -> Option<&Signature> {
            None
        }
    }

    /// An indirect rewrite pass goes to the epoch's start (after the last barrier), before the
    /// epoch's ops; the compute state it disturbs is put back after the epoch's rewrite passes,
    /// and a second rewrite of the epoch goes after the first.
    #[test]
    fn indirect_rewrites_go_to_the_epoch_start_and_the_compute_state_is_put_back() {
        let c = cat();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::ComputeConstant { slot: 0, value: 3, offset: 0 }, &c, None);
        b.call(&Call::Dispatch { x: 1, y: 1, z: 1 }, &c, None);
        b.boundary();
        b.call(&Call::Dispatch { x: 2, y: 1, z: 1 }, &c, None);
        let (pp, pl) = (vk::Pipeline::from_raw(77), vk::PipelineLayout::from_raw(78));
        b.hoist_indirect(0, pp, pl);
        b.hoist_indirect(1, pp, pl);
        let t = b.finish();
        let shape: Vec<String> = t.flat().map(|o| match *o {
            Op::Barrier { .. } => "B".into(),
            Op::IndirectPass { at, .. } => format!("I{at}"),
            Op::BindPipeline { pipeline, .. } => format!("P{}", pipeline.as_raw()),
            Op::DescriptorOffsets { .. } => "O".into(),
            Op::EmbeddedSamplers { .. } => "S".into(),
            Op::Push { .. } => "U".into(),
            Op::Dispatch { x, .. } => format!("D{x}"),
            _ => "?".into(),
        }).collect();
        assert_eq!(shape.join(" "), "P5 O S U D1 B I0 I1 B P5 O S U D2");
        assert_eq!(barriers(&t)[1], crate::indirect::PASSES_DONE);
    }

    /// A graphics catalog with a draw-only signature (7) and an argument buffer (9).
    struct SigCat(GfxCat, Signature);
    impl Catalog for SigCat {
        fn pipeline(&self, id: u64) -> Option<&PipelineEntry> {
            self.0.pipeline(id)
        }
        fn view_heap_start(&self, id: u64) -> Option<u64> {
            self.0.view_heap_start(id)
        }
        fn buffer(&self, id: u64) -> Option<BufferRes> {
            (id == 9).then_some(BufferRes { address: 0x10_0000, size: 4096 })
        }
        fn locate(&self, address: u64, len: u64) -> Option<(vk::Buffer, u64)> {
            self.0.locate(address, len)
        }
        fn push_ctx(&self) -> PushCtx {
            self.0.push_ctx()
        }
        fn target(&self, r: u64, d: &[u32; 6], depth: bool) -> Option<TargetInfo> {
            self.0.target(r, d, depth)
        }
        fn image(&self, id: u64) -> Option<ImageRef> {
            self.0.image(id)
        }
        fn signature(&self, id: u64) -> Option<&Signature> {
            (id == 7).then_some(&self.1)
        }
    }

    /// A draw-only signature is the native indirect draw: no rewrite pass, the pass unbroken.
    #[test]
    fn a_draw_only_signature_is_a_native_indirect_draw() {
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 0, 0)], user_dwords: 1 }]).unwrap();
        let g = GfxCat { p: PipelineEntry { pipeline: vk::Pipeline::from_raw(5), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::GRAPHICS, push, threads: [1, 1, 1], vertex_slots: 0, restart: false, stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, cached: true, stores: Default::default() } };
        let mut desc = [0u8; 16];
        desc[..4].copy_from_slice(&crate::indirect::ty::DRAW.to_le_bytes());
        let c = SigCat(g, Signature::parse(16, &desc, 1));
        let mut list = crate::stream::ListRec::default();
        list.targets.push((0x500, frame::views::TargetRecord { tag: 0, described: false, resource: 42, desc: [0; 6] }));
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::Targets { count: 1, handles: vec![0x500], single: false, depth: None }, &c, Some(&list));
        b.call(&Call::Viewports(vec![frame::d3d::Viewport { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0, min_depth: 0.0, max_depth: 1.0 }]), &c, Some(&list));
        for _ in 0..2 {
            b.call(&Call::ExecuteIndirect { signature: 7, max: 4, args: 9, offset: 0, count: 0, count_offset: 0 }, &c, Some(&list));
        }
        let t = b.finish();
        assert_eq!(t.flat().filter(|o| matches!(o, Op::DrawIndirect { count: 4, stride: 16, .. })).count(), 2);
        assert!(!t.flat().any(|o| matches!(o, Op::IndirectPass { .. })));
        assert_eq!((b.stats.indirect, b.stats.passes, b.stats.indirect_refused), (2, 1, 0));
    }

    /// Targets given as one range: every target of the range is bound, a descriptor apart.
    #[test]
    fn a_target_range_binds_every_target() {
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 0, 0)], user_dwords: 1 }]).unwrap();
        let c = GfxCat { p: PipelineEntry { pipeline: vk::Pipeline::from_raw(5), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::GRAPHICS, push, threads: [1, 1, 1], vertex_slots: 0, restart: false, stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, cached: true, stores: Default::default() } };
        let mut list = crate::stream::ListRec::default();
        for k in 0..3u64 {
            list.targets.push((0x500 + 128 * k, frame::views::TargetRecord { tag: 0, described: false, resource: 42 + k, desc: [0; 6] }));
        }
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::Targets { count: 3, handles: vec![0x500], single: true, depth: None }, &c, Some(&list));
        assert_eq!(b.gfx.color_count, 3);
        let images: Vec<u64> = b.gfx.colors[..3].iter().map(|t| t.unwrap().image.as_raw()).collect();
        assert_eq!(images, [42, 43, 44]);
        assert_eq!(b.stats.target_no_record, 0);
    }

    /// Two passes of a list over one image are ordered (vkback `att_written`); a pass over
    /// another image is not, and a full barrier between them orders them already.
    #[test]
    fn a_second_pass_over_a_written_image_waits_for_the_first() {
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 0, 0)], user_dwords: 1 }]).unwrap();
        let c = GfxCat { p: PipelineEntry { pipeline: vk::Pipeline::from_raw(5), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::GRAPHICS, push, threads: [1, 1, 1], vertex_slots: 0, restart: false, stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, cached: true, stores: Default::default() } };
        let mut list = crate::stream::ListRec::default();
        list.targets.push((0x500, frame::views::TargetRecord { tag: 0, described: false, resource: 42, desc: [0; 6] }));
        list.targets.push((0x600, frame::views::TargetRecord { tag: 0, described: false, resource: 43, desc: [0; 6] }));
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        let draw = Call::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 };
        let on = |b: &mut ListBuilder, h: u64| b.call(&Call::Targets { count: 1, handles: vec![h], single: false, depth: None }, &c, Some(&list));
        b.call(&Call::Viewports(vec![frame::d3d::Viewport { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0, min_depth: 0.0, max_depth: 1.0 }]), &c, Some(&list));
        on(&mut b, 0x500);
        b.call(&draw, &c, Some(&list));
        on(&mut b, 0x600);
        b.call(&draw, &c, Some(&list));
        assert_eq!(b.stats.attachment_orders, 0, "another image");
        on(&mut b, 0x500);
        b.call(&draw, &c, Some(&list));
        assert_eq!(b.stats.attachment_orders, 1, "the first image again");
        b.call(&Call::Sync { a: 0, b: 0, c: 0, d: 0 }, &c, Some(&list));
        on(&mut b, 0x600);
        b.call(&draw, &c, Some(&list));
        assert_eq!(b.stats.attachment_orders, 1, "a full barrier ordered it already");
    }

    #[test]
    fn a_draw_loop_opens_one_pass_and_sets_state_once() {
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 0, 0)], user_dwords: 1 }]).unwrap();
        let c = GfxCat { p: PipelineEntry { pipeline: vk::Pipeline::from_raw(5), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::GRAPHICS, push, threads: [1, 1, 1], vertex_slots: 1, restart: false, stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, cached: true, stores: Default::default() } };
        let mut list = crate::stream::ListRec::default();
        list.targets.push((0x500, frame::views::TargetRecord { tag: 0, described: false, resource: 42, desc: [0; 6] }));
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::Targets { count: 1, handles: vec![0x500], single: false, depth: None }, &c, Some(&list));
        b.call(&Call::Viewports(vec![frame::d3d::Viewport { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0, min_depth: 0.0, max_depth: 1.0 }]), &c, Some(&list));
        b.call(&Call::VertexBuffers { start: 0, count: 1, views: vec![frame::d3d::VertexView { address: 0x1000, size: 4096, stride: 16 }] }, &c, Some(&list));
        for _ in 0..100 {
            b.call(&Call::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }, &c, Some(&list));
        }
        assert_eq!((b.stats.draws, b.stats.passes, b.stats.binds, b.stats.pushes), (100, 1, 1, 1));
        let t = b.finish();
        let count = |f: fn(&Op) -> bool| t.flat().filter(|o| f(o)).count();
        assert_eq!(count(|o| matches!(o, Op::Viewports(_))), 1);
        assert_eq!(count(|o| matches!(o, Op::VertexBuffers { .. })), 1);
        assert_eq!(count(|o| matches!(o, Op::EndPass)), 1, "the list's end closes its pass");
    }

    /// A vertex pipeline (7) and a mesh pipeline (8).
    struct MeshCat(GfxCat, PipelineEntry);
    impl Catalog for MeshCat {
        fn pipeline(&self, id: u64) -> Option<&PipelineEntry> {
            if id == 8 { Some(&self.1) } else { self.0.pipeline(id) }
        }
        fn view_heap_start(&self, id: u64) -> Option<u64> {
            self.0.view_heap_start(id)
        }
        fn buffer(&self, id: u64) -> Option<BufferRes> {
            self.0.buffer(id)
        }
        fn locate(&self, address: u64, len: u64) -> Option<(vk::Buffer, u64)> {
            self.0.locate(address, len)
        }
        fn push_ctx(&self) -> PushCtx {
            self.0.push_ctx()
        }
        fn target(&self, r: u64, d: &[u32; 6], depth: bool) -> Option<TargetInfo> {
            self.0.target(r, d, depth)
        }
        fn image(&self, id: u64) -> Option<ImageRef> {
            self.0.image(id)
        }
        fn signature(&self, id: u64) -> Option<&Signature> {
            self.0.signature(id)
        }
    }

    /// A mesh pipeline has no vertex dynamic state: nothing of it is set for a mesh draw, and the
    /// vertex draw after one sets topology, restart and vertex buffers (with their strides) again.
    /// Without it the strides were those of the mesh pipeline, undefined (vkback found the same:
    /// a full-screen pass drew vertex 0 three times and the exposure kept its first value).
    #[test]
    fn a_vertex_draw_after_a_mesh_draw_sets_its_vertex_state_again() {
        let push = || PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 0, 0)], user_dwords: 1 }]).unwrap();
        let entry = |id, stages| PipelineEntry { pipeline: vk::Pipeline::from_raw(id), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::GRAPHICS, push: push(), threads: [1, 1, 1], vertex_slots: 1, restart: false, stages, cached: true, stores: Default::default() };
        let c = MeshCat(GfxCat { p: entry(5, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT) }, entry(9, vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT));
        let mut list = crate::stream::ListRec::default();
        list.targets.push((0x500, frame::views::TargetRecord { tag: 0, described: false, resource: 42, desc: [0; 6] }));
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::Targets { count: 1, handles: vec![0x500], single: false, depth: None }, &c, Some(&list));
        b.call(&Call::Viewports(vec![frame::d3d::Viewport { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0, min_depth: 0.0, max_depth: 1.0 }]), &c, Some(&list));
        b.call(&Call::Topology(4), &c, Some(&list));
        b.call(&Call::VertexBuffers { start: 0, count: 1, views: vec![frame::d3d::VertexView { address: 0x1000, size: 4096, stride: 16 }] }, &c, Some(&list));
        let draw = Call::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 };
        b.call(&draw, &c, Some(&list));
        b.call(&Call::SetPipeline(8), &c, Some(&list));
        b.call(&Call::DispatchMesh { x: 4, y: 1, z: 1 }, &c, Some(&list));
        b.call(&Call::SetPipeline(7), &c, Some(&list));
        b.call(&draw, &c, Some(&list));
        let t = b.finish();
        let vertex_state = |o: &Op| matches!(o, Op::Topology(_) | Op::PrimitiveRestart(_) | Op::VertexBuffers { .. });
        let ops: Vec<Op> = t.flat().copied().collect();
        let mesh_at = ops.iter().position(|o| matches!(o, Op::DrawMesh { .. })).unwrap();
        let bind_mesh = ops[..mesh_at].iter().rposition(|o| matches!(o, Op::BindPipeline { .. })).unwrap();
        assert!(!ops[bind_mesh..mesh_at].iter().any(vertex_state), "no vertex state for the mesh draw");
        let after = &ops[mesh_at..];
        for (what, f) in [("topology", (|o: &Op| matches!(o, Op::Topology(_))) as fn(&Op) -> bool), ("restart", |o| matches!(o, Op::PrimitiveRestart(_))), ("vertex buffers", |o| matches!(o, Op::VertexBuffers { .. }))] {
            assert_eq!(after.iter().filter(|o| f(o)).count(), 1, "{what} set again after the mesh draw");
        }
    }

    /// A pipeline reads vertex slot 2 and the title gave only slot 0: slots 0 to 2 are bound (an
    /// unbound binding read by the shader is invalid, VUID-vkCmdDraw-None-04007); and a pipeline
    /// that reads a slot the one before it did not binds again though the title changed nothing.
    #[test]
    fn every_vertex_slot_the_pipeline_reads_is_bound() {
        let push = || PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 0, 0)], user_dwords: 1 }]).unwrap();
        let entry = |id, slots| PipelineEntry { pipeline: vk::Pipeline::from_raw(id), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::GRAPHICS, push: push(), threads: [1, 1, 1], vertex_slots: slots, restart: false, stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, cached: true, stores: Default::default() };
        let c = MeshCat(GfxCat { p: entry(5, 0b1) }, entry(9, 0b101));
        let mut list = crate::stream::ListRec::default();
        list.targets.push((0x500, frame::views::TargetRecord { tag: 0, described: false, resource: 42, desc: [0; 6] }));
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::Targets { count: 1, handles: vec![0x500], single: false, depth: None }, &c, Some(&list));
        b.call(&Call::Viewports(vec![frame::d3d::Viewport { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0, min_depth: 0.0, max_depth: 1.0 }]), &c, Some(&list));
        b.call(&Call::VertexBuffers { start: 0, count: 1, views: vec![frame::d3d::VertexView { address: 0x1000, size: 4096, stride: 16 }] }, &c, Some(&list));
        let draw = Call::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 };
        b.call(&draw, &c, Some(&list));
        b.call(&Call::SetPipeline(8), &c, Some(&list));
        b.call(&draw, &c, Some(&list));
        let t = b.finish();
        let binds: Vec<Vec<(vk::Buffer, u64, u64, u64)>> = t.flat().filter_map(|o| match *o { Op::VertexBuffers { first: 0, buffers } => Some(t.vertex_buffers[buffers.start as usize..(buffers.start + buffers.len) as usize].to_vec()), _ => None }).collect();
        assert_eq!(binds.len(), 2, "the second pipeline reads slot 2: bound again");
        assert_eq!(binds[0].len(), 1);
        assert_eq!(binds[1].len(), 3);
        assert_eq!(binds[1][0], (vk::Buffer::from_raw(1), 0x1000, 4096, 16), "slot 0: the title's buffer");
        assert!(binds[1][1..].iter().all(|b| *b == (vk::Buffer::null(), 0, 0, 0)), "slots 1 and 2: no buffer, reads give zero");
        assert_eq!(b.stats.vertex_unbound_reads, 1, "slot 2 is read and unbound");
    }

    /// A catalog whose targets are layered or depth slices by their resource number: 42 a plain
    /// 2D target, 43 six layers, 44 eight depth slices of a 3D image.
    struct ClearCat(GfxCat);
    impl Catalog for ClearCat {
        fn pipeline(&self, id: u64) -> Option<&PipelineEntry> {
            self.0.pipeline(id)
        }
        fn view_heap_start(&self, id: u64) -> Option<u64> {
            self.0.view_heap_start(id)
        }
        fn buffer(&self, id: u64) -> Option<BufferRes> {
            self.0.buffer(id)
        }
        fn locate(&self, address: u64, len: u64) -> Option<(vk::Buffer, u64)> {
            self.0.locate(address, len)
        }
        fn push_ctx(&self) -> PushCtx {
            self.0.push_ctx()
        }
        fn target(&self, resource: u64, d: &[u32; 6], depth: bool) -> Option<TargetInfo> {
            let mut t = self.0.target(resource, d, depth)?;
            t.range.layer_count = match resource {
                43 => 6,
                44 => 8,
                _ => 1,
            };
            t.slices = resource == 44;
            Some(t)
        }
        fn image(&self, id: u64) -> Option<ImageRef> {
            self.0.image(id)
        }
        fn signature(&self, id: u64) -> Option<&Signature> {
            self.0.signature(id)
        }
    }

    fn clear_setup() -> (ClearCat, crate::stream::ListRec) {
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 0, 0)], user_dwords: 1 }]).unwrap();
        let c = ClearCat(GfxCat { p: PipelineEntry { pipeline: vk::Pipeline::from_raw(5), layout: vk::PipelineLayout::from_raw(6), point: vk::PipelineBindPoint::GRAPHICS, push, threads: [1, 1, 1], vertex_slots: 0, restart: false, stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, cached: true, stores: Default::default() } });
        let mut list = crate::stream::ListRec::default();
        for (handle, resource) in [(0x500, 42), (0x600, 43), (0x700, 44)] {
            list.targets.push((handle, frame::views::TargetRecord { tag: 0, described: false, resource, desc: [0; 6] }));
        }
        (c, list)
    }

    /// A clear with rectangles of a target that is not bound clears those rectangles, in a pass
    /// of its own: never the whole image.
    #[test]
    fn a_rectangle_clear_of_an_unbound_target_clears_only_the_rectangles() {
        let (c, list) = clear_setup();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        let rects = vec![frame::d3d::Rect { left: 10, top: 20, right: 110, bottom: 70 }, frame::d3d::Rect { left: -5, top: 0, right: 4000, bottom: 8 }];
        b.call(&Call::ClearRtv { handle: 0x500, color: [1.0, 0.0, 0.0, 1.0], rects }, &c, Some(&list));
        let t = b.finish();
        assert!(!t.flat().any(|o| matches!(o, Op::ClearColor { .. })), "no whole-image clear");
        assert_eq!(t.passes.len(), 1);
        assert_eq!(t.passes[0].layers, 1);
        assert_eq!(t.clears.len(), 2);
        assert_eq!(t.clears[0].1.rect, vk::Rect2D { offset: vk::Offset2D { x: 10, y: 20 }, extent: vk::Extent2D { width: 100, height: 50 } });
        // The second rectangle, kept inside the target.
        assert_eq!(t.clears[1].1.rect, vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1920, height: 8 } });
        let order: Vec<u8> = t.flat().filter_map(|o| match o { Op::BeginPass(_) => Some(b'B'), Op::ClearAttachments(_) => Some(b'C'), Op::EndPass => Some(b'E'), _ => None }).collect();
        assert_eq!(order, b"BCE");
        assert_eq!(b.stats.clears, 1);
    }

    /// A whole clear of a layered target clears its subresources on the image; of depth slices of
    /// a 3D image, the slices as layers of a pass (an image clear would take the whole level).
    #[test]
    fn whole_clears_of_layers_and_of_depth_slices() {
        let (c, list) = clear_setup();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::ClearRtv { handle: 0x600, color: [0.0; 4], rects: vec![] }, &c, Some(&list));
        b.call(&Call::ClearRtv { handle: 0x700, color: [0.0; 4], rects: vec![] }, &c, Some(&list));
        let t = b.finish();
        let image_clears: Vec<u32> = t.flat().filter_map(|o| match o { Op::ClearColor { range, .. } => Some(range.layer_count), _ => None }).collect();
        assert_eq!(image_clears, [6], "the layered target, as subresources");
        assert_eq!(t.passes.len(), 1, "the slices, in a pass");
        assert_eq!(t.passes[0].layers, 8);
        assert_eq!((t.clears.len(), t.clears[0].1.layer_count), (1, 8));
        assert_eq!(t.clears[0].1.rect.extent, vk::Extent2D { width: 1920, height: 1080 });
    }

    /// A rectangle clear of a bound target goes inside the list's pass; a draw into a layered
    /// target opens a pass with its layers.
    #[test]
    fn clears_inside_the_pass_and_layered_passes() {
        let (c, list) = clear_setup();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::Targets { count: 1, handles: vec![0x600], single: false, depth: None }, &c, Some(&list));
        b.call(&Call::Viewports(vec![frame::d3d::Viewport { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0, min_depth: 0.0, max_depth: 1.0 }]), &c, Some(&list));
        b.call(&Call::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }, &c, Some(&list));
        b.call(&Call::ClearRtv { handle: 0x600, color: [0.0; 4], rects: vec![frame::d3d::Rect { left: 0, top: 0, right: 16, bottom: 16 }] }, &c, Some(&list));
        b.call(&Call::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }, &c, Some(&list));
        let t = b.finish();
        assert_eq!(t.passes.len(), 1, "one pass for the draws and the clear");
        assert_eq!(t.passes[0].layers, 6);
        assert_eq!(t.clears[0].1.layer_count, 6);
    }

    /// A draw of a topology the core does not know is not drawn as another one, and is counted.
    #[test]
    fn a_draw_of_an_unknown_topology_is_refused_and_counted() {
        let (c, list) = clear_setup();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::Targets { count: 1, handles: vec![0x500], single: false, depth: None }, &c, Some(&list));
        b.call(&Call::Topology(6), &c, Some(&list));
        b.call(&Call::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }, &c, Some(&list));
        assert_eq!((b.stats.draws, b.stats.topology_unknown), (0, 1));
        b.call(&Call::Topology(5), &c, Some(&list));
        b.call(&Call::Draw { vertex_count: 4, instance_count: 1, start_vertex: 0, start_instance: 0 }, &c, Some(&list));
        assert_eq!((b.stats.draws, b.stats.topology_unknown), (1, 1));
        let t = b.finish();
        assert!(t.flat().any(|o| matches!(o, Op::Topology(vk::PrimitiveTopology::TRIANGLE_STRIP))));
    }

    /// `IASetVertexBuffers` with no views (or fewer than its count) unbinds the slots it names.
    #[test]
    fn vertex_slots_without_a_view_are_unbound() {
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        let c = cat();
        let v = |a: u64| frame::d3d::VertexView { address: a, size: 64, stride: 16 };
        b.call(&Call::VertexBuffers { start: 0, count: 3, views: vec![v(0x1000), v(0x2000), v(0x3000)] }, &c, None);
        assert_eq!(b.gfx.vertex[..4].iter().map(|s| s.map(|v| v.address)).collect::<Vec<_>>(), [Some(0x1000), Some(0x2000), Some(0x3000), None]);
        // A null array: slots 1 and 2 unbound, slot 0 kept.
        b.call(&Call::VertexBuffers { start: 1, count: 2, views: vec![] }, &c, None);
        assert_eq!(b.gfx.vertex[..3].iter().map(|s| s.map(|v| v.address)).collect::<Vec<_>>(), [Some(0x1000), None, None]);
        // A view of address 0 is no buffer.
        b.call(&Call::VertexBuffers { start: 0, count: 1, views: vec![v(0)] }, &c, None);
        assert_eq!(b.gfx.vertex[0], None);
    }

    /// Query results that are not measured are counted, and the bytes written into title memory
    /// (results, timestamps) are told as GPU writes.
    #[test]
    fn query_results_are_counted_and_their_bytes_told() {
        let c = cat();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::ResolveQueries { heap: 1, kind: 0, first: 0, count: 4, buffer: 9, offset: 64 }, &c, None);
        b.call(&Call::ResolveQueries { heap: 1, kind: 2, first: 0, count: 2, buffer: 9, offset: 128 }, &c, None);
        assert_eq!(b.stats.queries_not_measured, 4, "occlusion results; timestamps are the clock");
        assert_eq!(b.gpu_writes, [(0x10_0000 + 64, 32), (0x10_0000 + 128, 16)]);
    }

    /// A catalog of two images: 5 multisampled, 6 single-sampled.
    struct ImageCat(Cat);
    impl Catalog for ImageCat {
        fn pipeline(&self, id: u64) -> Option<&PipelineEntry> {
            self.0.pipeline(id)
        }
        fn view_heap_start(&self, id: u64) -> Option<u64> {
            self.0.view_heap_start(id)
        }
        fn buffer(&self, id: u64) -> Option<BufferRes> {
            self.0.buffer(id)
        }
        fn locate(&self, address: u64, len: u64) -> Option<(vk::Buffer, u64)> {
            self.0.locate(address, len)
        }
        fn push_ctx(&self) -> PushCtx {
            self.0.push_ctx()
        }
        fn target(&self, r: u64, d: &[u32; 6], depth: bool) -> Option<TargetInfo> {
            self.0.target(r, d, depth)
        }
        fn image(&self, id: u64) -> Option<ImageRef> {
            let samples = match id {
                5 => 4,
                6 | 7 => 1,
                _ => return None,
            };
            Some(ImageRef { image: vk::Image::from_raw(id), extent: vk::Extent3D { width: 640, height: 360, depth: 1 }, mips: 1, layers: 2, aspect: vk::ImageAspectFlags::COLOR, format: 28, samples, host_format: vk::Format::R8G8B8A8_UNORM })
        }
        fn signature(&self, id: u64) -> Option<&Signature> {
            self.0.signature(id)
        }
    }

    /// A resolve of a multisampled subresource is the device's resolve; of a single-sampled
    /// source, a copy; an unknown image is counted.
    #[test]
    fn a_resolve_is_recorded() {
        let c = ImageCat(cat());
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 7, 0);
        b.call(&Call::Resolve { dst: 6, dst_sub: 1, src: 5, src_sub: 0, format: 28 }, &c, None);
        b.call(&Call::Resolve { dst: 6, dst_sub: 0, src: 7, src_sub: 0, format: 28 }, &c, None);
        b.call(&Call::Resolve { dst: 6, dst_sub: 0, src: 99, src_sub: 0, format: 28 }, &c, None);
        assert_eq!((b.stats.copies, b.stats.unknown_buffer, b.stats.other_pending), (2, 1, 0));
        let t = b.finish();
        let kinds: Vec<u8> = t.flat().filter_map(|o| match o { Op::ResolveImage { .. } => Some(b'R'), Op::CopyImage { .. } => Some(b'C'), _ => None }).collect();
        assert_eq!(kinds, b"RC");
        assert_eq!(t.image_copies[0].dst_subresource.base_array_layer, 1);
        assert_eq!(t.image_copies[0].extent, vk::Extent3D { width: 640, height: 360, depth: 1 });
    }

    #[test]
    fn barriers_merge_per_call_and_unknowns_are_counted() {
        let c = cat();
        let mut b = ListBuilder::default();
        b.begin(Tape::default(), 1, 0);
        b.call(&Call::Barrier(vec![ResBarrier::Uav { resource: 1 }, ResBarrier::Transition { resource: 2, subresource: 0, before: 0x8, after: 0x80, flags: 0 }]), &c, None);
        b.call(&Call::Dispatch { x: 1, y: 1, z: 1 }, &c, None);
        b.call(&Call::CopyBufferRegion { dst: 9, dst_offset: 0, src: 4, src_offset: 0, len: 16 }, &c, None);
        b.call(&Call::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }, &c, None);
        assert_eq!(b.stats.barriers, 1);
        // The title's two barriers merged into one; then the copy's serialisation before it (the
        // copy of an unknown buffer is not made, so none after it).
        assert_eq!(b.finish().mem_barriers.len(), 2);
        // The draw without targets is drawn (a pass without attachments), counted, and its unknown
        // pipeline counted like the dispatch's.
        assert_eq!((b.stats.unknown_pipeline, b.stats.unknown_buffer, b.stats.draws_no_targets), (2, 1, 1), "a draw without targets is counted");
    }
}
