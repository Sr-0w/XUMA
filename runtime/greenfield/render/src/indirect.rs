//! `ExecuteIndirect` with the whole semantics of D3D12 command signatures.
//!
//! A signature's command changes state, then draws or dispatches: root constants, root views,
//! vertex and index buffer views, then the draw, indexed draw, dispatch or mesh dispatch. Each
//! command has its own state; none is dropped.
//!
//! Vulkan's device-generated commands (`VK_EXT_device_generated_commands`) take a stream of
//! commands with the same shape (push constants, vertex buffers, an index buffer in DXGI layout,
//! then the draw or dispatch), but copy words as they are, and the core's push block is not the
//! title's root state word for word: a root view is a device address (title address + bias, the
//! zero buffer for 0), and a root constant may feed several words (vertex and pixel stages). So a
//! small compute pass (`shaders/indirect.comp`) rewrites the title's commands into the Vulkan
//! stream first, from a [`Program`] made once per ExecuteIndirect on the CPU: per output word its
//! source (the base block, a raw word of the command, an address made a device address, the
//! command's index). The pass also writes the number of commands, min(the title's count, max).
//!
//! The memory: each worker has its own rings (no lock on the workers' path), an upload ring for
//! the programs and a device ring for the rewritten commands, their count and the driver's
//! preprocess space; a chunk is reused once the timeline passed the last submission that used it.

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;

use crate::gpu::{Gpu, Place};
use crate::push::{PUSH_WORDS, PushProgram, Src};


const INDIRECT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/indirect.spv"));

/// D3D12_INDIRECT_ARGUMENT_TYPE.
pub mod ty {
    pub const DRAW: u32 = 0;
    pub const DRAW_INDEXED: u32 = 1;
    pub const DISPATCH: u32 = 2;
    pub const VERTEX_BUFFER_VIEW: u32 = 3;
    pub const INDEX_BUFFER_VIEW: u32 = 4;
    pub const CONSTANT: u32 = 5;
    pub const CONSTANT_BUFFER_VIEW: u32 = 6;
    pub const SHADER_RESOURCE_VIEW: u32 = 7;
    pub const UNORDERED_ACCESS_VIEW: u32 = 8;
    pub const DISPATCH_RAYS: u32 = 9;
    pub const DISPATCH_MESH: u32 = 10;
    /// Console argument types.
    pub const PADDING: u32 = 100;
    pub const PRIMITIVE_TOPOLOGY: u32 = 101;
    pub const DESCRIPTOR_TABLE: u32 = 102;
    pub const PIPELINE_STATE: u32 = 103;
    /// x, y, z and dispatch flags (16 bytes).
    pub const DISPATCHX: u32 = 104;
    /// `DISPATCH_L2`, also named `DISPATCH_SINGLE`: a dispatch's 12-byte record.
    pub const DISPATCH_SINGLE: u32 = 105;
    /// A binning hint (4 bytes): nothing for the host to do.
    pub const DPBB_BREAK_BATCH: u32 = 106;
    pub const DISPATCH_MESH_X: u32 = 107;
    pub const FLUSH_PIPELINEX: u32 = 108;
    pub const COMPUTE_SHADER_LAUNCH_PARAMETERSX: u32 = 109;
}

/// One argument of a signature, with its byte offset in each command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arg {
    Vertex { slot: u32, at: u32 },
    Index { at: u32 },
    Constant { root: u32, dest: u32, count: u32, at: u32 },
    /// A root constant, shader resource or unordered view's 64-bit address.
    View { root: u32, at: u32 },
    /// A root descriptor table's GPU descriptor handle (64 bits).
    Table { root: u32, at: u32 },
    /// The draw or dispatch: its type and offset.
    Run { kind: u32, at: u32 },
}

/// A command signature, parsed once at its creation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Signature {
    pub stride: u32,
    pub args: Vec<Arg>,
    /// The argument types the core cannot run (dispatch rays, types it does not know): a command
    /// signature with one is refused whole, loudly, never run in part.
    pub refused: Vec<u32>,
}

impl Signature {
    /// From the `D3D12_INDIRECT_ARGUMENT_DESC`s (16 bytes each: type, then the union: a vertex
    /// buffer's slot, or a root index with, for constants, the destination dword and count).
    pub fn parse(stride: u32, descs: &[u8], n: usize) -> Signature {
        let each = if n == 0 { 16 } else { (descs.len() / n).max(4) };
        let mut s = Signature { stride, ..Default::default() };
        let mut at = 0u32;
        for i in 0..n {
            let d = descs.get(i * each..).unwrap_or(&[]);
            let w = |k: usize| d.get(k..k + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            let t = w(0);
            let (arg, size) = match t {
                ty::DRAW => (Arg::Run { kind: t, at }, 16),
                ty::DRAW_INDEXED => (Arg::Run { kind: t, at }, 20),
                ty::DISPATCH | ty::DISPATCH_MESH => (Arg::Run { kind: t, at }, 12),
                ty::DISPATCH_SINGLE => (Arg::Run { kind: ty::DISPATCH, at }, 12),
                ty::DISPATCHX => (Arg::Run { kind: ty::DISPATCH, at }, 16),
                ty::DESCRIPTOR_TABLE => (Arg::Table { root: w(4), at }, 8),
                // Bytes with nothing in them, and a binning hint: only their size counts.
                ty::PADDING => {
                    at += w(4);
                    continue;
                }
                ty::DPBB_BREAK_BATCH => {
                    at += 4;
                    continue;
                }
                ty::VERTEX_BUFFER_VIEW => (Arg::Vertex { slot: w(4), at }, 16),
                ty::INDEX_BUFFER_VIEW => (Arg::Index { at }, 16),
                ty::CONSTANT => (Arg::Constant { root: w(4), dest: w(8), count: w(12), at }, 4 * w(12)),
                ty::CONSTANT_BUFFER_VIEW | ty::SHADER_RESOURCE_VIEW | ty::UNORDERED_ACCESS_VIEW => (Arg::View { root: w(4), at }, 8),
                other => {
                    s.refused.push(other);
                    continue;
                }
            };
            s.args.push(arg);
            at += size;
        }
        // D3D12: exactly one draw or dispatch, the last argument.
        if !matches!(s.args.last(), Some(Arg::Run { .. })) || s.args.iter().filter(|a| matches!(a, Arg::Run { .. })).count() != 1 {
            s.refused.push(u32::MAX);
        }
        s
    }

    /// The draw or dispatch.
    pub fn run(&self) -> Option<(u32, u32)> {
        match self.args.last() {
            Some(&Arg::Run { kind, at }) => Some((kind, at)),
            _ => None,
        }
    }

    /// Only the draw or dispatch (the GPU reads the title's commands as they are).
    pub fn plain(&self) -> bool {
        self.args.len() == 1
    }

    /// One command's bytes up to the end of its draw or dispatch arguments.
    pub fn record_bytes(&self) -> u32 {
        match self.run() {
            Some((ty::DRAW, at)) => at + 16,
            Some((ty::DRAW_INDEXED, at)) => at + 20,
            Some((_, at)) => at + 12,
            None => 0,
        }
    }

    pub fn sets_index(&self) -> bool {
        self.args.iter().any(|a| matches!(a, Arg::Index { .. }))
    }
}

/// Program ops (`shaders/indirect.comp`).
const OP_BASE: u32 = 0;
const OP_RAW: u32 = 1;
const OP_ADDR_LO: u32 = 2;
const OP_ADDR_HI: u32 = 3;
const OP_MUL: u32 = 4;
const OP_SUB: u32 = 5;
const OP_MESH: u32 = 6;
const OP_GROUPS: u32 = 7;
const OP_DRAW: u32 = 8;

#[inline]
fn op(kind: u32, src: u32) -> u32 {
    kind | src << 4
}

/// Dispatches of an `ExecuteIndirect` that changes no state recorded one by one.
const MOST_PLAIN_DISPATCHES: u32 = 16;

/// The rewrite of one ExecuteIndirect's commands.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Program {
    /// Per output word: (op, base value).
    pub words: Vec<[u32; 2]>,
    /// Push block words at the front of each command (0: the commands change no push word).
    pub push_len: u32,
    /// Vertex buffer slots, in the order of their views after the push block.
    pub vertex: Vec<u32>,
    pub index: bool,
    /// The draw or dispatch type.
    pub kind: u32,
}

impl Program {
    pub fn out_words(&self) -> u32 {
        self.words.len() as u32
    }

    /// Whether the commands change the list's state (push words, vertex or index buffers) as well
    /// as draw or dispatch.
    pub fn changes_state(&self) -> bool {
        self.push_len > 0 || !self.vertex.is_empty() || self.index
    }

    /// Whether `max` of these commands need device-generated commands: they change state, or are
    /// more dispatches than are recorded one by one. The rest are ordinary indirect draws and
    /// dispatches of the rewritten stream.
    pub fn needs_generated(&self, max: u32) -> bool {
        self.changes_state() || (self.kind == ty::DISPATCH && max > MOST_PLAIN_DISPATCHES)
    }

    /// Bytes of the vertex views, index view and run arguments after the push block.
    fn token_offsets(&self) -> (u32, u32, u32) {
        let vb = 4 * self.push_len;
        let ib = vb + 16 * self.vertex.len() as u32;
        let run = ib + if self.index { 16 } else { 0 };
        (vb, ib, run)
    }
}

/// The program of `sig` for a pipeline with push program `push`, whose block at the call is
/// `base` (the list's roots), and compute group size in x `threads_x`. `Err` names what cannot be
/// run.
pub fn program(sig: &Signature, push: &PushProgram, base: &[u32; PUSH_WORDS], threads_x: u32, heap_start: u64) -> Result<Program, String> {
    let base_heap = heap_start as u32;
    if !sig.refused.is_empty() {
        return Err(format!("signature argument types {:?} not run", sig.refused));
    }
    let Some((kind, run_at)) = sig.run() else { return Err("signature without a draw or dispatch".into()) };
    let mut p = Program { kind, ..Default::default() };
    // The push block: a word the commands change takes its source from them, the rest from the
    // base block. Without any changed word the block is left to the list's push.
    let len = push.len as usize;
    let mut block: Vec<[u32; 2]> = (0..len).map(|w| [op(OP_BASE, 0), base[w]]).collect();
    let mut changed = false;
    for &(at, src) in push.words() {
        let at = at as usize;
        let from = match src {
            Src::Const { slot, dword } => sig.args.iter().find_map(|a| match *a {
                Arg::Constant { root, dest, count, at } if root == u32::from(slot) && (dest..dest + count).contains(&u32::from(dword)) => Some(op(OP_RAW, at + 4 * (u32::from(dword) - dest))),
                _ => None,
            }),
            Src::ViewLo { slot } | Src::ViewHi { slot } | Src::TitleLo { slot } | Src::TitleHi { slot } => sig.args.iter().find_map(|a| match *a {
                Arg::View { root, at } if root == u32::from(slot) => Some(match src {
                    Src::ViewLo { .. } => op(OP_ADDR_LO, at),
                    Src::ViewHi { .. } => op(OP_ADDR_HI, at),
                    Src::TitleLo { .. } => op(OP_RAW, at),
                    _ => op(OP_RAW, at + 4),
                }),
                _ => None,
            }),
            // A table's offset from the view heap's start: the handle's low word minus the start's.
            Src::Table { slot } => sig.args.iter().find_map(|a| match *a {
                Arg::Table { root, at } if root == u32::from(slot) => Some((op(OP_SUB, at), base_heap)),
                _ => None,
            }).map(|(o, b)| {
                block[at] = [o, b];
                changed = true;
            }).and(None),
            // The dispatch's threads in x: its groups in x (the run's first word) times the group size.
            Src::ThreadsX if kind == ty::DISPATCH => {
                block[at] = [op(OP_MUL, run_at), threads_x];
                changed = true;
                None
            }
            _ => None,
        };
        if let Some(o) = from {
            block[at] = [o, 0];
            changed = true;
        }
    }
    if changed {
        p.push_len = len as u32;
        p.words = block;
    }
    for a in &sig.args {
        if let Arg::Vertex { slot, at } = *a {
            if slot >= 16 {
                return Err(format!("vertex buffer slot {slot}"));
            }
            p.vertex.push(slot);
            p.words.extend([[op(OP_ADDR_LO, at), 0], [op(OP_ADDR_HI, at), 0], [op(OP_RAW, at + 8), 0], [op(OP_RAW, at + 12), 0]]);
        }
    }
    if let Some(&Arg::Index { at }) = sig.args.iter().find(|a| matches!(a, Arg::Index { .. })) {
        p.index = true;
        p.words.extend([[op(OP_ADDR_LO, at), 0], [op(OP_ADDR_HI, at), 0], [op(OP_RAW, at + 8), 0], [op(OP_RAW, at + 12), 0]]);
    }
    // The sizes are held to what can run (`indirect.comp`).
    let size = |o: u32, k: u32| [op(o, run_at + 4 * k), k];
    let raw = |k: u32| [op(OP_RAW, run_at + 4 * k), 0];
    match kind {
        ty::DRAW => p.words.extend([size(OP_DRAW, 0), size(OP_DRAW, 1), raw(2), raw(3)]),
        ty::DRAW_INDEXED => p.words.extend([size(OP_DRAW, 0), size(OP_DRAW, 1), raw(2), raw(3), raw(4)]),
        // The console's mesh dispatches have one dimension: the title fills x only and leaves 0 or
        // anything in y and z ([1593, 0, 0] is a filled record).
        ty::DISPATCH_MESH => p.words.extend([size(OP_MESH, 0), [op(OP_BASE, 0), 1], [op(OP_BASE, 0), 1]]),
        _ => p.words.extend([size(OP_GROUPS, 0), size(OP_GROUPS, 1), size(OP_GROUPS, 2)]),
    }
    if 4 * p.words.len() > 2048 {
        return Err(format!("rewritten command of {} bytes", 4 * p.words.len()));
    }
    Ok(p)
}

use umem::vkext_dgc as dgc;

use crate::ring::Ring;

/// After the rewrite passes: the rewritten streams and their counts, read by the driver's
/// preprocessing and the indirect fetch.
pub const PASSES_DONE: crate::tape::MemBarrier = crate::tape::MemBarrier {
    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
    src_access: vk::AccessFlags2::SHADER_WRITE,
    dst_stage: vk::PipelineStageFlags2::from_raw(dgc::PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT.as_raw() | vk::PipelineStageFlags2::DRAW_INDIRECT.as_raw()),
    dst_access: vk::AccessFlags2::from_raw(dgc::ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT.as_raw() | vk::AccessFlags2::INDIRECT_COMMAND_READ.as_raw()),
};

/// The layout of the rewritten commands: what the driver needs to read them.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct LayoutKey {
    pipeline_layout: vk::PipelineLayout,
    stages: vk::ShaderStageFlags,
    push_len: u32,
    vertex_order: u64,
    vertex_count: u32,
    index: bool,
    kind: u32,
    stride: u32,
}

/// Bytes of the rewrite pass's push block.
pub const PASS_BYTES: usize = 88;

/// What a worker records for an ExecuteIndirect run through device-generated commands.
#[derive(Clone, Copy)]
pub struct Generated {
    /// The rewrite pass's push block (`shaders/indirect.comp`) and its grid.
    pub pass: [u8; PASS_BYTES],
    pub groups: [u32; 2],
    pub layout: dgc::IndirectCommandsLayoutEXT,
    pub pipeline: vk::Pipeline,
    pub stages: vk::ShaderStageFlags,
    /// The rewritten commands, their count right after them (`stream_size`).
    pub stream: u64,
    pub stream_size: u64,
    pub stream_buffer: vk::Buffer,
    pub stream_offset: u64,
    pub preprocess: u64,
    pub preprocess_size: u64,
    pub max: u32,
    pub count: u64,
    /// Its place in the report ([`Report::size_of`]).
    pub slot: u32,
}

/// What the rewrite passes of every worker tell the host (`indirect.comp`).
pub struct Report {
    buffer: crate::gpu::Buffer,
    next: std::sync::atomic::AtomicU32,
}

/// Calls whose first size is kept: more than the submissions in flight hold.
const REPORT_SLOTS: u32 = 1 << 16;

impl Report {
    pub fn new(g: &Gpu) -> Result<Arc<Report>, String> {
        let buffer = g.buffer(umem::budget::Account::Other("xuma indirect report"), 4 * (16 + u64::from(REPORT_SLOTS)), vk::BufferUsageFlags::STORAGE_BUFFER, Place::Host)?;
        // SAFETY: a mapped buffer nothing uses yet.
        unsafe { std::ptr::write_bytes(buffer.ptr, 0, buffer.size as usize) };
        Ok(Arc::new(Report { buffer, next: Default::default() }))
    }

    fn word(&self, i: u32) -> u32 {
        // SAFETY: inside the mapped buffer (callers' indices are); the shader writes whole words.
        unsafe { std::ptr::read_volatile(self.buffer.ptr.cast::<u32>().add(i as usize)) }
    }

    /// The commands run empty since the start, their sizes past what can run, and the first one
    /// (its rewrite op, three words).
    pub fn refused(&self) -> (u32, [u32; 4]) {
        (self.word(0), [self.word(1), self.word(2), self.word(3), self.word(4)])
    }

    /// The first size (groups in x, vertices) the title's memory held for the call of slot `slot`.
    pub fn size_of(&self, slot: u32) -> u32 {
        self.word(16 + slot % REPORT_SLOTS)
    }
}

impl Generated {
    /// Records the rewrite pass (its barrier to the readers is `PASSES_DONE`, after the epoch's
    /// passes); `record_execute` runs the generated commands (the title's pipeline,
    /// pass and state already in place for the execution).
    ///
    /// # Safety
    /// `cb` is recording; the buffers named are alive until the work completes.
    pub unsafe fn record_pass(&self, dev: &ash::Device, cb: vk::CommandBuffer, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        // SAFETY: the caller's contract.
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &self.pass);
            dev.cmd_dispatch(cb, self.groups[0], self.groups[1], 1);
            // (The barrier to the commands' readers follows the epoch's rewrite passes once:
            // `PASSES_DONE`.)
        }
    }

    /// # Safety
    /// As [`Generated::record_pass`], with the title's pipeline bound.
    pub unsafe fn record_execute(&self, f: &dgc::Device, cb: vk::CommandBuffer) {
        let mut pi = dgc::GeneratedCommandsPipelineInfoEXT { pipeline: self.pipeline, ..Default::default() };
        let info = dgc::GeneratedCommandsInfoEXT {
            p_next: (&mut pi as *mut dgc::GeneratedCommandsPipelineInfoEXT).cast(),
            shader_stages: self.stages,
            indirect_execution_set: dgc::IndirectExecutionSetEXT::NULL,
            indirect_commands_layout: self.layout,
            indirect_address: self.stream,
            indirect_address_size: self.stream_size,
            preprocess_address: self.preprocess,
            preprocess_size: self.preprocess_size,
            max_sequence_count: self.max,
            sequence_count_address: self.count,
            max_draw_count: 0,
            ..Default::default()
        };
        // SAFETY: the caller's contract; the chain lives across the call.
        unsafe { (f.cmd_execute_generated_commands_ext)(cb, vk::FALSE, &info) };
    }
}

/// A worker's device-generated commands: the rewrite pass, the layouts made, the rings.
pub struct Dgc {
    g: Arc<Gpu>,
    pub f: dgc::Device,
    pub pass_layout: vk::PipelineLayout,
    pub pass_pipeline: vk::Pipeline,
    layouts: HashMap<LayoutKey, dgc::IndirectCommandsLayoutEXT>,
    /// The driver's preprocess requirements: (size, alignment, memory type bits).
    sizes: HashMap<(dgc::IndirectCommandsLayoutEXT, vk::Pipeline, u32), (u64, u64, u32)>,
    upload: Ring,
    device: Ring,
    report: Arc<Report>,
    value: u64,
    done: u64,
}

// SAFETY: Vulkan handles and mapped buffers used by the worker's thread only.
unsafe impl Send for Dgc {}

impl Dgc {
    pub fn new(g: &Arc<Gpu>, report: Arc<Report>) -> Result<Dgc, String> {
        if !umem::device_generated_commands() {
            return Err("the device has no VK_EXT_device_generated_commands (ExecuteIndirect's signatures need it)".into());
        }
        let f = dgc::Device::load(&g.instance, &g.dev).ok_or("VK_EXT_device_generated_commands commands missing")?;
        let e = |x: vk::Result| format!("indirect rewrite pass: {x}");
        // SAFETY: object creation on a live device.
        let (pass_layout, pass_pipeline) = unsafe {
            let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: PASS_BYTES as u32 }];
            let layout = g.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).map_err(e)?;
            let code: Vec<u32> = INDIRECT_SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let module = g.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(e)?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let r = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None);
            g.dev.destroy_shader_module(module, None);
            (layout, r.map_err(|(_, x)| e(x))?[0])
        };
        Ok(Dgc {
            g: g.clone(),
            f,
            pass_layout,
            pass_pipeline,
            layouts: HashMap::new(),
            sizes: HashMap::new(),
            upload: Ring::new("xuma indirect programs", vk::BufferUsageFlags::STORAGE_BUFFER, vk::BufferUsageFlags2KHR::empty(), Place::Upload, 1 << 20),
            device: Ring::new("xuma indirect commands", vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER, dgc::BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT, Place::Device, 16 << 20),
            report,
            value: 0,
            done: 0,
        })
    }

    /// The round's timeline value and the GPU's progress.
    pub fn round(&mut self, value: u64, done: u64) {
        self.value = value;
        self.done = done;
    }

    fn layout(&mut self, key: LayoutKey, p: &Program) -> Result<dgc::IndirectCommandsLayoutEXT, String> {
        if let Some(&l) = self.layouts.get(&key) {
            return Ok(l);
        }
        let (vb, ib, run) = p.token_offsets();
        let push = dgc::IndirectCommandsPushConstantTokenEXT { update_range: vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::ALL, offset: 0, size: 4 * p.push_len } };
        let vertex: Vec<dgc::IndirectCommandsVertexBufferTokenEXT> = p.vertex.iter().map(|&s| dgc::IndirectCommandsVertexBufferTokenEXT { vertex_binding_unit: s }).collect();
        let index = dgc::IndirectCommandsIndexBufferTokenEXT { mode: dgc::IndirectCommandsInputModeFlagBitsEXT::VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT };
        type T = dgc::IndirectCommandsTokenTypeEXT;
        let token = |ty: T, data: dgc::IndirectCommandsTokenDataEXT, offset: u32| dgc::IndirectCommandsLayoutTokenEXT { ty, data, offset, ..Default::default() };
        let none = dgc::IndirectCommandsTokenDataEXT { p_push_constant: std::ptr::null() };
        let mut tokens = Vec::new();
        if p.push_len > 0 {
            tokens.push(token(T::VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT, dgc::IndirectCommandsTokenDataEXT { p_push_constant: &push }, 0));
        }
        for (k, v) in vertex.iter().enumerate() {
            tokens.push(token(T::VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_EXT, dgc::IndirectCommandsTokenDataEXT { p_vertex_buffer: v }, vb + 16 * k as u32));
        }
        if p.index {
            tokens.push(token(T::VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT, dgc::IndirectCommandsTokenDataEXT { p_index_buffer: &index }, ib));
        }
        let run_ty = match p.kind {
            ty::DRAW => T::VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT,
            ty::DRAW_INDEXED => T::VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT,
            ty::DISPATCH => T::VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT,
            _ => T::VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT,
        };
        tokens.push(token(run_ty, none, run));
        let ci = dgc::IndirectCommandsLayoutCreateInfoEXT {
            shader_stages: key.stages,
            indirect_stride: key.stride,
            pipeline_layout: key.pipeline_layout,
            token_count: tokens.len() as u32,
            p_tokens: tokens.as_ptr(),
            ..Default::default()
        };
        let mut l = dgc::IndirectCommandsLayoutEXT::NULL;
        // SAFETY: object creation on a live device; the tokens and their data live across the call.
        let r = unsafe { (self.f.create_indirect_commands_layout_ext)(self.g.dev.handle(), &ci, std::ptr::null(), &mut l) };
        if r != vk::Result::SUCCESS {
            return Err(format!("indirect commands layout: {r}"));
        }
        self.layouts.insert(key, l);
        Ok(l)
    }

    /// The driver's preprocess requirements for `max` commands of `layout` with `pipeline`.
    fn preprocess(&mut self, layout: dgc::IndirectCommandsLayoutEXT, pipeline: vk::Pipeline, max: u32) -> (u64, u64, u32) {
        let (f, dev) = (&self.f, self.g.dev.handle());
        *self.sizes.entry((layout, pipeline, max)).or_insert_with(|| {
            let mut pi = dgc::GeneratedCommandsPipelineInfoEXT { pipeline, ..Default::default() };
            let info = dgc::GeneratedCommandsMemoryRequirementsInfoEXT {
                p_next: (&mut pi as *mut dgc::GeneratedCommandsPipelineInfoEXT).cast(),
                indirect_execution_set: dgc::IndirectExecutionSetEXT::NULL,
                indirect_commands_layout: layout,
                max_sequence_count: max,
                max_draw_count: 0,
                ..Default::default()
            };
            let mut req = vk::MemoryRequirements2::default();
            // SAFETY: a query on live objects; the chain lives across the call.
            unsafe { (f.get_generated_commands_memory_requirements_ext)(dev, &info, &mut req) };
            let m = req.memory_requirements;
            (m.size, m.alignment, m.memory_type_bits)
        })
    }

    /// Everything to record an ExecuteIndirect of `max` commands at device address `args` (count
    /// at device address `count`, or 0) through `p`, for a pipeline of `layout` and `stages`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&mut self, p: &Program, stride: u32, max: u32, args: u64, count: u64, pipeline: vk::Pipeline, pipeline_layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, bias: u64, zero: u64) -> Result<Generated, String> {
        let key = LayoutKey {
            pipeline_layout,
            stages,
            push_len: p.push_len,
            vertex_order: p.vertex.iter().enumerate().fold(0u64, |a, (k, &s)| a | u64::from(s) << (4 * k as u64)),
            vertex_count: p.vertex.len() as u32,
            index: p.index,
            kind: p.kind,
            stride: 4 * p.out_words(),
        };
        let (layout, (pre_size, pre_align, pre_bits)) = if p.needs_generated(max) {
            let layout = self.layout(key, p)?;
            (layout, self.preprocess(layout, pipeline, max))
        } else {
            (dgc::IndirectCommandsLayoutEXT::NULL, (0, 1, u32::MAX))
        };
        let g = self.g.clone();
        let (value, done) = (self.value, self.done);
        // The program, into the upload ring.
        let prog_bytes = 8 * p.words.len() as u64;
        let (pi, po) = self.upload.alloc(&g, prog_bytes, 16, u32::MAX, value, done)?;
        let prog = self.upload.buffer(pi);
        // SAFETY: a mapped chunk of this worker's ring that no running GPU work reads.
        unsafe { prog.write(po, std::slice::from_raw_parts(p.words.as_ptr().cast::<u8>(), prog_bytes as usize)) };
        let program = prog.addr + po;
        // The rewritten commands and their count, in the device ring.
        let stream_size = u64::from(max) * 4 * u64::from(p.out_words());
        let (si, so) = self.device.alloc(&g, stream_size + 16, 16, u32::MAX, value, done)?;
        let stream = self.device.buffer(si).addr + so;
        let stream_buffer = self.device.buffer(si).buf;
        let out_count = stream + stream_size;
        // The driver's preprocess space: its size, alignment and memory types, as it asked.
        let preprocess = if pre_size > 0 {
            let (qi, qo) = self.device.alloc(&g, pre_size, pre_align, pre_bits, value, done)?;
            let b = self.device.buffer(qi);
            debug_assert!((b.addr + qo) % pre_align.max(1) == 0 && pre_bits & (1 << b.ty) != 0);
            b.addr + qo
        } else {
            0
        };
        let total = u64::from(max) * u64::from(p.out_words());
        let row = 64 * 65535u64;
        let groups = [total.div_ceil(64).clamp(1, 65535) as u32, total.div_ceil(row).max(1) as u32];
        let mut pass = [0u8; PASS_BYTES];
        for (k, v) in [program, args, count, stream, out_count, bias, zero].iter().enumerate() {
            pass[8 * k..8 * k + 8].copy_from_slice(&v.to_le_bytes());
        }
        for (k, v) in [max, stride, p.out_words(), row as u32].iter().enumerate() {
            pass[56 + 4 * k..60 + 4 * k].copy_from_slice(&v.to_le_bytes());
        }
        pass[72..80].copy_from_slice(&self.report.buffer.addr.to_le_bytes());
        let slot = self.report.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % REPORT_SLOTS;
        pass[80..84].copy_from_slice(&slot.to_le_bytes());
        Ok(Generated { pass, groups, layout, pipeline, stages, stream, stream_size, stream_buffer, stream_offset: so, preprocess, preprocess_size: pre_size, max, count: out_count, slot })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::push::StageInterface;

    fn desc(t: u32, a: u32, b: u32, c: u32) -> [u8; 16] {
        let mut d = [0u8; 16];
        for (k, v) in [t, a, b, c].iter().enumerate() {
            d[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        d
    }

    #[test]
    fn a_signature_with_constants_a_view_and_an_indexed_draw() {
        let mut d = Vec::new();
        d.extend(desc(ty::CONSTANT, 1, 2, 2));
        d.extend(desc(ty::SHADER_RESOURCE_VIEW, 3, 0, 0));
        d.extend(desc(ty::INDEX_BUFFER_VIEW, 0, 0, 0));
        d.extend(desc(ty::VERTEX_BUFFER_VIEW, 1, 0, 0));
        d.extend(desc(ty::DRAW_INDEXED, 0, 0, 0));
        let s = Signature::parse(64, &d, 5);
        assert!(s.refused.is_empty());
        assert_eq!(s.args, vec![Arg::Constant { root: 1, dest: 2, count: 2, at: 0 }, Arg::View { root: 3, at: 8 }, Arg::Index { at: 16 }, Arg::Vertex { slot: 1, at: 32 }, Arg::Run { kind: ty::DRAW_INDEXED, at: 48 }]);
        // A vertex stage reading root c1 dwords 2 and 3 and the root view s3.
        let roots = [('s', 3)];
        let words = [(0, 1, 0, 2), (1, 1, 0, 3), (2, 1, 0, 0), (3, 3, 6 + 0x104, 0)];
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &roots, user_words: &words, user_dwords: 4 }]).unwrap();
        let mut base = [0u32; PUSH_WORDS];
        base[4] = 0xbeef;
        let p = program(&s, &push, &base, 1, 0).unwrap();
        assert_eq!(p.push_len, 6);
        // Root view s3: device address words; then constants dwords 2 and 3; dword 0 from the
        // base; the title address low word raw.
        assert_eq!(p.words[0], [op(OP_ADDR_LO, 8), 0]);
        assert_eq!(p.words[1], [op(OP_ADDR_HI, 8), 0]);
        assert_eq!(p.words[2], [op(OP_RAW, 0), 0]);
        assert_eq!(p.words[3], [op(OP_RAW, 4), 0]);
        assert_eq!(p.words[4], [op(OP_BASE, 0), 0xbeef]);
        assert_eq!(p.words[5], [op(OP_RAW, 8), 0]);
        // Vertex view of slot 1, index view, five draw words.
        assert_eq!(p.vertex, vec![1]);
        assert!(p.index);
        assert_eq!(p.out_words(), 6 + 4 + 4 + 5);
        assert_eq!(p.words[6], [op(OP_ADDR_LO, 32), 0]);
        assert_eq!(p.words[10], [op(OP_ADDR_LO, 16), 0]);
        assert_eq!(p.words[14], [op(OP_DRAW, 48), 0]);
        assert_eq!(p.words[16], [op(OP_RAW, 56), 0]);
        assert_eq!(p.token_offsets(), (24, 40, 56));
    }

    #[test]
    fn a_signature_that_changes_no_push_word_leaves_the_block_alone() {
        let mut d = Vec::new();
        d.extend(desc(ty::CONSTANT, 7, 0, 1));
        d.extend(desc(ty::DISPATCH, 0, 0, 0));
        let s = Signature::parse(16, &d, 2);
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 1, 0, 0)], user_dwords: 1 }]).unwrap();
        let p = program(&s, &push, &[0; PUSH_WORDS], 1, 0).unwrap();
        assert_eq!(p.push_len, 0);
        assert_eq!(p.out_words(), 3);
        assert_eq!(p.words, [[op(OP_GROUPS, 4), 0], [op(OP_GROUPS, 8), 1], [op(OP_GROUPS, 12), 2]]);
    }

    /// The console's record has x only: the title leaves y and z 0 or garbage.
    #[test]
    fn a_mesh_dispatch_takes_its_groups_in_x_only() {
        let s = Signature::parse(12, &desc(ty::DISPATCH_MESH, 0, 0, 0), 1);
        let p = program(&s, &PushProgram::default(), &[0; PUSH_WORDS], 1, 0).unwrap();
        assert_eq!(p.words, [[op(OP_MESH, 0), 0], [op(OP_BASE, 0), 1], [op(OP_BASE, 0), 1]]);
    }

    #[test]
    fn an_indirect_dispatch_gets_its_threads_in_x() {
        let mut d = Vec::new();
        d.extend(desc(ty::DISPATCH, 0, 0, 0));
        let s = Signature::parse(12, &d, 1);
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 6 + 0x106, 0)], user_dwords: 1 }]).unwrap();
        let p = program(&s, &push, &[0; PUSH_WORDS], 64, 0).unwrap();
        assert_eq!(p.push_len, 1);
        assert_eq!(p.words[0], [op(OP_MUL, 0), 64]);
        assert_eq!(p.out_words(), 4);
    }

    #[test]
    fn the_console_single_dispatch_is_a_dispatch() {
        let s = Signature::parse(12, &desc(ty::DISPATCH_SINGLE, 0, 0, 0), 1);
        assert!(s.refused.is_empty());
        assert_eq!(s.run(), Some((ty::DISPATCH, 0)));
    }

    #[test]
    fn console_padding_tables_and_dispatchx() {
        let mut d = Vec::new();
        d.extend(desc(ty::PADDING, 8, 0, 0));
        d.extend(desc(ty::DESCRIPTOR_TABLE, 2, 0, 0));
        d.extend(desc(ty::DPBB_BREAK_BATCH, 0, 0, 0));
        d.extend(desc(ty::DISPATCHX, 0, 0, 0));
        let s = Signature::parse(48, &d, 4);
        assert!(s.refused.is_empty(), "{:?}", s.refused);
        assert_eq!(s.args, vec![Arg::Table { root: 2, at: 8 }, Arg::Run { kind: ty::DISPATCH, at: 20 }]);
        let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 2, 2, 0)], user_dwords: 1 }]).unwrap();
        let p = program(&s, &push, &[0; PUSH_WORDS], 1, 0x1000).unwrap();
        assert_eq!(p.words[0], [op(OP_SUB, 8), 0x1000]);
    }

    #[test]
    fn rays_or_a_misplaced_draw_are_refused_whole() {
        let mut d = Vec::new();
        d.extend(desc(ty::DISPATCH_RAYS, 0, 0, 0));
        assert!(!Signature::parse(64, &d, 1).refused.is_empty());
        let mut d = Vec::new();
        d.extend(desc(ty::DRAW, 0, 0, 0));
        d.extend(desc(ty::CONSTANT, 0, 0, 1));
        let s = Signature::parse(32, &d, 2);
        assert!(!s.refused.is_empty());
        assert!(program(&s, &PushProgram::default(), &[0; PUSH_WORDS], 1, 0).is_err());
    }
}
