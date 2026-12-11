//! Precise sync: epochs between barrier points, the barriers between them, and the command
//! buffers that carry an epoch's prologue (descriptor copies and ExecuteIndirect argument clamps).
//! Moved out of lib.rs (rule 4) with the clamp prologue of direct mode.

pub(crate) mod reach;

use crate::{VulkanBackend, STAGE_SIZE};
use ash::vk;

pub(crate) type StageScope = (vk::PipelineStageFlags2, vk::AccessFlags2);

#[inline]
fn or_scope(a: StageScope, b: StageScope) -> StageScope {
    (a.0 | b.0, a.1 | b.1)
}

/// The graphics stages a draw runs, without the indirect-argument read (`DRAW_INDIRECT`).
/// (`ALL_GRAPHICS` is one bit that includes `DRAW_INDIRECT`: the stages are named one by one.)
pub(crate) const GRAPHICS_SHADING: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::VERTEX_INPUT.as_raw()
        | vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS.as_raw()
        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
        | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.as_raw(),
);

/// The class a barrier at an op steps to: an indirect op's first step is for its clamp, a compute
/// program reading the title's argument buffer as shader reads (the draw or dispatch it issues
/// takes its own step at its own `pre_op`).
pub(crate) fn step_class(class: &str) -> &str {
    if class == crate::INDIRECT_CLASS && !step_indirect().0.is_empty() {
        class
    } else if class == crate::INDIRECT_CLASS {
        "op: dispatch"
    } else {
        class
    }
}

/// What a barrier at an op (`step_to_cs`, `step_to_gfx`) adds for indirect-argument reads. Every
/// indirect op reads arguments a clamp wrote (`epoch_clamps`, the clamp prologue's own barrier
/// orders them before the op: COMPUTE_SHADER -> DRAW_INDIRECT); the title's argument buffers are
/// read by the clamp's compute program as shader reads. So these steps need no indirect read, and
/// on this driver a destination with one makes the barrier write back and invalidate the L2 (RGP
/// vk435: 2,803 L2 invalidations a frame against LarpCity's 132 on the same scene).
/// `VKB_STEP_INDIRECT=1` keeps the indirect read in them (A/B).
fn step_indirect() -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| crate::envc!("VKB_STEP_INDIRECT").is_ok_and(|v| v == "1")) {
        (vk::PipelineStageFlags2::DRAW_INDIRECT, vk::AccessFlags2::INDIRECT_COMMAND_READ)
    } else {
        (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SyncScopes {
    /// Writes visible to `COMPUTE_SHADER`, deferred for `ALL_GRAPHICS` and `ALL_COMMANDS`.
    pub to_gfx: StageScope,
    /// Writes visible to `ALL_GRAPHICS`, deferred for `COMPUTE_SHADER` and `ALL_COMMANDS`.
    pub to_cs: StageScope,
    /// Writes visible to both `COMPUTE_SHADER` and `ALL_GRAPHICS`, deferred for `ALL_COMMANDS`.
    pub to_other: StageScope,
}

impl SyncScopes {
    #[inline]
    pub fn any(&self) -> bool {
        !self.to_gfx.0.is_empty() || !self.to_cs.0.is_empty() || !self.to_other.0.is_empty()
    }

    #[inline]
    pub fn take_all(&mut self, since: &mut StageScope) -> StageScope {
        let src = or_scope(*since, or_scope(self.to_gfx, or_scope(self.to_cs, self.to_other)));
        *since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        *self = Self::default();
        src
    }

    #[inline]
    pub fn step_to_cs(&mut self, since: &mut StageScope) -> Option<vk::MemoryBarrier2<'static>> {
        let src = or_scope(*since, self.to_cs);
        if src.0.is_empty() {
            return None;
        }
        self.to_gfx = or_scope(self.to_gfx, *since);
        self.to_other = or_scope(self.to_other, self.to_cs);
        *since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        self.to_cs = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        let mut dst_acc = if src == (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_WRITE) {
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE
        } else {
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | step_indirect().1
        };
        if src.1.contains(vk::AccessFlags2::TRANSFER_WRITE) {
            dst_acc |= vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT;
        }
        Some(
            vk::MemoryBarrier2::default()
                .src_stage_mask(src.0)
                .src_access_mask(src.1)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(dst_acc),
        )
    }

    #[inline]
    pub fn step_to_gfx(&mut self, since: &mut StageScope) -> Option<vk::MemoryBarrier2<'static>> {
        let src = or_scope(*since, self.to_gfx);
        if src.0.is_empty() {
            return None;
        }
        self.to_cs = or_scope(self.to_cs, *since);
        self.to_other = or_scope(self.to_other, self.to_gfx);
        *since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        self.to_gfx = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        let mut dst_acc = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | step_indirect().1;
        if src.1.contains(vk::AccessFlags2::TRANSFER_WRITE) {
            dst_acc |= vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT;
        }
        Some(
            vk::MemoryBarrier2::default()
                .src_stage_mask(src.0)
                .src_access_mask(src.1)
                .dst_stage_mask(GRAPHICS_SHADING | step_indirect().0)
                .dst_access_mask(dst_acc),
        )
    }

    #[inline]
    pub fn step_all(&mut self, since: &mut StageScope, narrow: bool) -> (vk::MemoryBarrier2<'static>, bool) {
        let raw = self.take_all(since);
        let (src, acc) = if narrow {
            raw
        } else {
            (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
        };
        let is_narrow = narrow && !src.intersects(vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::ALL_COMMANDS);
        let mut dst_acc = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::INDIRECT_COMMAND_READ;
        if !narrow || acc.contains(vk::AccessFlags2::TRANSFER_WRITE) {
            dst_acc |= vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT;
        }
        let b = vk::MemoryBarrier2::default()
            .src_stage_mask(if src.is_empty() { vk::PipelineStageFlags2::TOP_OF_PIPE } else { src })
            .src_access_mask(acc)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(dst_acc);
        (b, is_narrow)
    }
}

impl VulkanBackend {
    /// Every write recorded before it, ahead of the transfers that follow (the copies of `exact.rs`):
    /// the destination is the transfer stage alone, not every stage (RGP vk435: barriers whose
    /// destination is every stage write back and invalidate the L2 on this driver).
    pub(crate) fn barrier_to_transfer(&self, cb: vk::CommandBuffer) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
    }

    /// The transfers recorded before it, ahead of the shaders and transfers that follow (the ops that
    /// read the copies of `exact.rs`; they read them through descriptors as shader reads).
    pub(crate) fn barrier_from_transfer(&self, cb: vk::CommandBuffer) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(GRAPHICS_SHADING | vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::UNIFORM_READ | vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
    }

    /// Stages and write accesses of an op class (the source scope of a later barrier).
    pub(crate) fn class_scope(class: &str) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        match class {
            "op: dispatch" => (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_WRITE),
            "op: draw" => (vk::PipelineStageFlags2::ALL_GRAPHICS, vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
            "op: clear" | "op: copy" => (vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::ALL_GRAPHICS, vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
            // indirect: the draw/dispatch it issues registers itself
            _ => (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
        }
    }

    #[inline]
    fn emit_narrow_barrier(&mut self, cb: vk::CommandBuffer, b: vk::MemoryBarrier2<'_>) {
        let arr = [b];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&arr)) };
        self.sync_stats.barriers += 1;
        self.sync_stats.narrow_barriers += 1;
    }

    /// A barrier from everything recorded since the last one to every later command.
    pub(crate) fn barrier_since(&mut self, cb: vk::CommandBuffer) {
        let (b, is_narrow) = self.sync_stats.pending.step_all(&mut self.since, self.narrow);
        if is_narrow {
            self.sync_stats.narrow_barriers += 1;
        }
        let arr = [b];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&arr)) };
        self.sync_stats.barriers += 1;
        // Its source is every write since the last barrier (`step_all`: `since` and every pending
        // scope), its destination every stage's reads and writes: the attachments written since
        // are ordered by it. Kept, the next draw on one of them added an attachment barrier of
        // its own (vk364: 1.28 M after an indirect op, whose `pre_op` takes this path).
        self.att_written.clear();
    }

    /// Precise sync. Descriptor writes are hoisted to the start of the current epoch (one copy batch,
    /// executed before the epoch's first op) unless an op of the epoch already read the slot: then a new
    /// epoch starts. Between ops, a global barrier only where the title put one (D3D12 barriers are
    /// required for UAV and state hazards), around copies, after internal writes, and between two
    /// draws/clears on the same image (which D3D12 orders by itself).
    pub(crate) fn pre_op_precise(&mut self, cb: vk::CommandBuffer, class: &'static str) -> vk::CommandBuffer {
        self.sync_stats.ops += 1;
        let mut cb = cb;
        let is_copy = class == "op: copy";
        if is_copy && !self.need_barrier && !self.after_barrier {
            self.sync_stats.copy_barriers += 1;
        }
        if is_copy || std::mem::take(&mut self.after_barrier) {
            self.need_barrier = true;
        }
        // A barrier point (or a descriptor conflict) starts a new epoch; its prologue holds the barrier,
        // the epoch's descriptor copies and its indirect-argument clamps.
        if self.conflict || self.need_barrier {
            if self.conflict && !self.need_barrier {
                self.sync_stats.conflict_epochs += 1;
            }
            self.conflict = false;
            self.end_pass(cb);
            if self.direct && self.pending.is_empty() {
                // Nothing to hoist: the barrier goes in line, in the same command buffer.
                self.inline_epoch(cb, class);
            } else {
                cb = self.flush_epoch(cb);
            }
        }
        if self.narrow {
            let mut b = None;
            match step_class(class) {
                "op: dispatch" if !self.sync_stats.pending.to_cs.0.is_empty() => {
                    b = self.sync_stats.pending.step_to_cs(&mut self.since);
                }
                "op: draw" if !self.sync_stats.pending.to_gfx.0.is_empty() => {
                    b = self.sync_stats.pending.step_to_gfx(&mut self.since);
                    // A step to the graphics stages has every write since the last barrier as its source (attachment
                    // writes too) and every graphics stage's reads and writes as its destination: the draws'
                    // attachments are ordered by it, no attachment barrier after it.
                    if b.is_some() {
                        self.att_written.clear();
                    }
                }
                "op: dispatch" | "op: draw" => {}
                _ if self.sync_stats.pending.any() => {
                    self.end_pass(cb);
                    self.barrier_since(cb);
                }
                _ => {}
            }
            if let Some(bar) = b {
                self.end_pass(cb);
                self.emit_narrow_barrier(cb, bar);
            }
        } else if self.sync_stats.pending.any() {
            self.end_pass(cb);
            self.barrier_since(cb);
        }
        if !self.pending.is_empty() {
            let total: u64 = self.pending.iter().map(|w| u64::from(w.len)).sum();
            if self.stage_head + total > STAGE_SIZE {
                self.note("descriptor staging ring overflow (writes dropped)", || format!("{total} bytes"));
                self.pending.clear();
            }
            for w in std::mem::take(&mut self.pending) {
                let at = self.stage_head;
                unsafe { std::ptr::copy_nonoverlapping(w.data.as_ptr(), self.stage.ptr.add(at as usize), w.len as usize) };
                self.stage_head += u64::from(w.len);
                match self.epoch_copies.last_mut() {
                    Some((b, l)) if *b == w.buf && l.src_offset + l.size == at && l.dst_offset + l.size == w.off => l.size += u64::from(w.len),
                    _ => self.epoch_copies.push((w.buf, vk::BufferCopy { src_offset: at, dst_offset: w.off, size: u64::from(w.len) })),
                }
            }
        }
        let mut atts = [0u64; 9];
        let mut n_atts = 0usize;
        match class {
            "op: draw" => {
                for t in self.rec.targets.iter().chain(self.rec.depth_target.iter()) {
                    if n_atts < atts.len() {
                        atts[n_atts] = t.resource;
                        n_atts += 1;
                    }
                }
            }
            "op: clear" => {
                if let Some(a) = self.clear_att.take() {
                    atts[0] = a;
                    n_atts = 1;
                }
            }
            _ => {}
        }
        let atts = &atts[..n_atts];
        let continuing = class == "op: draw" && self.merge_pass && self.same_pass();
        if continuing {
            // Same pass: Vulkan keeps primitive order for attachment writes, as D3D12 does.
            self.sync_stats.merged_draws += 1;
        } else if atts.iter().any(|a| self.att_written.contains(a)) {
            self.sync_stats.attachment_barriers += 1;
            attwhy::count(self.pass_open.is_some());
            self.att_written.clear();
            self.end_pass(cb);
            if self.narrow {
                // Attachment to attachment (draws, clears): only the graphics/transfer stages.
                // Draws and clears on attachments: their stages, not the indirect-argument read (`ALL_GRAPHICS`).
                let st = crate::sync::GRAPHICS_SHADING | vk::PipelineStageFlags2::ALL_TRANSFER;
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(st)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(st)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
                self.sync_stats.barriers += 1;
            } else {
                self.sync_stats.barriers += 1;
                self.barrier_all(cb);
            }
        }
        self.att_written.extend(atts.iter().copied());
        attwhy::op(class);
        let (st, acc) = Self::class_scope(class);
        self.since.0 |= st;
        self.since.1 |= acc;
        self.body_ops += 1;
        self.scope_ops += 1;
        if is_copy {
            self.after_barrier = true;
        }
        // Drained, not taken: both sets keep their capacity from op to op.
        self.epoch_reads.extend(self.cur_reads.drain());
        cb
    }

    /// Precise with direct descriptors: a new epoch without a new command buffer (the barrier
    /// against everything recorded since the last one, in line).
    pub(crate) fn inline_epoch(&mut self, cb: vk::CommandBuffer, class: &str) {
        self.close_clamps();
        self.sync_stats.epochs += 1;
        if self.narrow {
            match step_class(class) {
                "op: dispatch" => {
                    if let Some(b) = self.sync_stats.pending.step_to_cs(&mut self.since) {
                        self.emit_narrow_barrier(cb, b);
                    }
                }
                "op: draw" => {
                    if let Some(b) = self.sync_stats.pending.step_to_gfx(&mut self.since) {
                        self.emit_narrow_barrier(cb, b);
                    }
                }
                _ if !self.since.0.is_empty() || self.sync_stats.pending.any() => {
                    self.barrier_since(cb);
                }
                _ => {}
            }
        } else {
            self.barrier_since(cb);
        }
        self.epoch_reads.clear();
        self.att_written.clear();
        self.need_barrier = false;
        self.body_ops = 0;
    }

    /// Precise: closes the epoch of `body` (its prologue: barrier, descriptor copies, barrier; then
    /// the body) and opens a new one.
    pub(crate) fn flush_epoch(&mut self, body: vk::CommandBuffer) -> vk::CommandBuffer {
        self.close_epoch(body);
        let cb = self.vk.new_cb();
        self.bound.0 = vk::CommandBuffer::null();
        self.cb = Some(cb);
        self.ts(cb);
        self.cb_gen += 1;
        self.mark(cb, "other (list start, non-op commands)");
        cb
    }

    pub(crate) fn close_epoch(&mut self, body: vk::CommandBuffer) {
        self.close_clamps();
        self.sync_stats.epochs += 1;
        self.end_pass(body);
        let copies = std::mem::take(&mut self.epoch_copies);
        let clamps = std::mem::take(&mut self.epoch_clamps);
        let body_ops = std::mem::take(&mut self.body_ops);
        unsafe {
            self.mark(body, "end");
            self.ts(body);
            self.vk.end(body);
            // An empty epoch with nothing to copy or clamp needs no prologue: the next one's barrier
            // covers everything recorded since the last barrier (`since`).
            if body_ops == 0 && copies.is_empty() && clamps.is_empty() && self.narrow {
                self.sync_stats.skipped_prologues += 1;
                self.ended.push(body);
            } else {
                let pro = self.vk.new_cb();
                self.ts(pro);
                self.cb_gen += 1;
                self.mark(pro, "sync: epoch prologue (barriers, descriptor copies, clamps)");
                // Prologue k runs after body k-1: order it (and earlier unsynchronised work) first.
                let ran = !self.since.0.is_empty() || self.sync_stats.pending.any() || !self.narrow;
                if ran {
                    self.barrier_since(pro);
                }
                if !copies.is_empty() || !clamps.is_empty() {
                    let mut by_buf: Vec<(vk::Buffer, Vec<vk::BufferCopy>)> = vec![];
                    for (b, c) in copies {
                        match by_buf.iter_mut().find(|x| x.0 == b) {
                            Some(x) => x.1.push(c),
                            None => by_buf.push((b, vec![c])),
                        }
                    }
                    for (buf, regions) in by_buf {
                        self.vk.cmd_copy_buffer(pro, self.stage.buf, buf, &regions);
                        self.since.0 |= vk::PipelineStageFlags2::COPY;
                        self.since.1 |= vk::AccessFlags2::TRANSFER_WRITE;
                    }
                    if !clamps.is_empty() {
                        self.vk.cmd_bind_pipeline(pro, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
                        for pc in &clamps {
                            self.vk.cmd_push_constants(pro, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, pc);
                            self.vk.cmd_dispatch(pro, 1, 1, 1);
                        }
                        self.since.0 |= vk::PipelineStageFlags2::COMPUTE_SHADER;
                        self.since.1 |= vk::AccessFlags2::SHADER_WRITE;
                    }
                    self.barrier_since(pro);
                }
                self.mark(pro, "end");
                self.ts(pro);
                self.vk.end(pro);
                self.ended.push(pro);
                self.ended.push(body);
            }
        }
        self.epoch_reads.clear();
        self.att_written.clear();
        self.need_barrier = false;
    }

    pub(crate) fn pro_uav_overlaps(&self, base: u64, arg_size: u64, count: Option<(u64, u64)>) -> bool {
        !self.pro_root_uavs.is_empty()
            && self.pro_root_uavs.iter().any(|&u| {
                (u >= base && u < base.saturating_add(arg_size)) || count.is_some_and(|(cb, csz)| u >= cb && u < cb.saturating_add(csz))
            })
    }

    /// Splits the open clamp prologue locally when a prior shader root-UAV write in this epoch
    /// overlaps the indirect op's argument or count buffer (`overlaps_uav`), ordering subsequent
    /// indirect clamps after a `SHADER_WRITE -> COMPUTE_SHADER` barrier without disturbing carry state.
    pub(crate) fn split_clamp_prologue(&mut self, mut cb: vk::CommandBuffer, overlaps_uav: bool) -> (vk::CommandBuffer, bool) {
        if overlaps_uav && self.clamp_pro.is_some() && self.epoch_copies.is_empty() {
            self.close_clamps();
            self.end_pass(cb);
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
            self.sync_stats.barriers += 1;
            cb = self.cb.unwrap_or(cb);
        }
        self.clamp_prologue(cb)
    }

    /// Direct mode: the command buffer that holds this epoch's ExecuteIndirect argument clamps, the
    /// clamp pipeline bound. The first clamp of an epoch ends the current command buffer there and
    /// puts the prologue between it and a new one for the rest of the epoch; later clamps of the epoch
    /// go into the same prologue, and `close_clamps` ends it at the next barrier point with one
    /// compute-to-indirect barrier. As the staged mode's epoch prologue (`close_epoch`), and as D3D12
    /// requires: the arguments are final at the epoch's barrier (an earlier writer needs a transition
    /// to INDIRECT_ARGUMENT), so every clamp of the epoch may run right after it. An inline clamp
    /// instead cost every indirect op a compute dispatch, a CS-to-indirect drain, the end of its
    /// render pass and an attachment barrier for the next draw (learnings perf-spikes.md, hand-off 6).
    /// Returns the buffer to record the clamp dispatch into (not `self.cb`) and whether it is `cb`
    /// itself (the in-line fallback: the caller then orders the clamp before the op with a barrier).
    pub(crate) fn clamp_prologue(&mut self, cb: vk::CommandBuffer) -> (vk::CommandBuffer, bool) {
        if let Some(p) = self.clamp_pro {
            return (p, false);
        }
        unsafe {
            if !self.epoch_copies.is_empty() {
                // Deliberate fallback: this epoch's descriptor copies go before `cb` (close_epoch),
                // so a prologue after part of it would split the epoch from its copies. Direct mode
                // stages copies only for buffers without a CPU mapping (`queue_write`); counted.
                self.note("ExecuteIndirect clamp in line (the epoch has staged descriptor copies)", String::new);
                self.end_pass(cb);
                self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
                self.bound.0 = vk::CommandBuffer::null();
                return (cb, true);
            }
            self.end_pass(cb);
            self.mark(cb, "end");
            self.ts(cb);
            self.vk.end(cb);
            self.ended.push(cb);
            let pro = self.vk.new_cb();
            self.vk.cmd_bind_pipeline(pro, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
            // Its place in submission order is taken now; it is ended before the list is.
            self.ended.push(pro);
            let body = self.vk.new_cb();
            self.bound.0 = vk::CommandBuffer::null();
            self.cb = Some(body);
            self.ts(body);
            self.cb_gen += 1;
            self.mark(body, "other (list start, non-op commands)");
            self.clamp_pro = Some(pro);
            self.pro_root_uavs.clear();
        self.pro_stores = 0;
            self.sync_stats.clamp_prologues += 1;
            (pro, false)
        }
    }

    /// `VKB_CLAMP_VERIFY=1` (gpu-hints #5): an indirect dispatch whose arguments a draw or dispatch
    /// of its epoch may have written after the epoch's clamp prologue read them gets a check right
    /// before it, in a command buffer of its own (as `clamp_prologue`, so the body's bindings and push
    /// constants stay untouched): clamp.comp in verify mode compares the record as it is now with the
    /// prologue's copy and reports a difference (clampreport.rs, why 64). Writes nothing the op reads.
    /// Owner up-ports-2; removal: once the count is answered (kept as a debug switch while the
    /// clamp's placement is open).
    pub(crate) fn verify_clamp(&mut self, cb: vk::CommandBuffer, pc: &[u8; 32]) {
        let mut v = *pc;
        let kind = u32::from_le_bytes(v[16..20].try_into().unwrap()) | 16;
        v[16..20].copy_from_slice(&kind.to_le_bytes());
        unsafe {
            self.end_pass(cb);
            self.mark(cb, "end");
            self.ts(cb);
            self.vk.end(cb);
            self.ended.push(cb);
            let check = self.vk.new_cb();
            // Everything before it (the epoch's writes) done and visible to its reads.
            self.barrier_all(check);
            self.vk.cmd_bind_pipeline(check, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
            self.vk.cmd_push_constants(check, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, &v);
            self.vk.cmd_dispatch(check, 1, 1, 1);
            self.vk.end(check);
            self.ended.push(check);
            let body = self.vk.new_cb();
            self.bound.0 = vk::CommandBuffer::null();
            self.cb = Some(body);
            self.ts(body);
            self.cb_gen += 1;
            self.mark(body, "other (list start, non-op commands)");
        }
        self.sync_stats.clamp_verifies += 1;
    }

    /// Queues an indirect clamp into the open clamp prologue (batched at `close_clamps`), or runs it
    /// in line immediately when the epoch already has staged descriptor copies.
    pub(crate) fn record_clamp(&mut self, pro: vk::CommandBuffer, inline: bool, pc: &[u8; 32]) {
        if inline {
            unsafe {
                self.vk.cmd_push_constants(pro, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, pc);
                self.vk.cmd_dispatch(pro, 1, 1, 1);
            }
            self.clamp_barrier(pro);
        } else {
            self.epoch_clamps.push(*pc);
        }
    }

    /// Ends the open clamp prologue (at a barrier point or the list's end): one barrier makes its
    /// clamps' writes visible to the indirect reads of the epoch's ops.
    pub(crate) fn close_clamps(&mut self) {
        let Some(pro) = self.clamp_pro.take() else { return };
        let n = self.epoch_clamps.len();
        if n == 1 {
            unsafe {
                self.vk.cmd_push_constants(pro, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, &self.epoch_clamps[0]);
                self.vk.cmd_dispatch(pro, 1, 1, 1);
            }
        } else if n > 1 {
            if n as u64 <= crate::SCRATCH_SLOTS {
                if let Some(s) = self.scratch.as_ref() {
                    let mut head = self.clamp_tags.job_head;
                    if head + n as u64 > crate::SCRATCH_SLOTS {
                        head = 0;
                    }
                    let byte_off = (crate::SCRATCH_SLOTS + head) * 32;
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.epoch_clamps.as_ptr().cast::<u8>(), s.ptr.add(byte_off as usize), n * 32);
                    }
                    self.clamp_tags.job_head = head + n as u64;
                    let mut pc = [0u8; 32];
                    pc[..8].copy_from_slice(&(s.addr + byte_off).to_le_bytes());
                    pc[16..20].copy_from_slice(&32u32.to_le_bytes());
                    pc[20..24].copy_from_slice(&(n as u32).to_le_bytes());
                    unsafe {
                        self.vk.cmd_push_constants(pro, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                        self.vk.cmd_dispatch(pro, (n as u32).div_ceil(64), 1, 1);
                    }
                }
            } else {
                for pc in &self.epoch_clamps {
                    unsafe {
                        self.vk.cmd_push_constants(pro, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, pc);
                        self.vk.cmd_dispatch(pro, 1, 1, 1);
                    }
                }
            }
        }
        self.epoch_clamps.clear();
        self.pro_root_uavs.clear();
        self.pro_stores = 0;
        self.clamp_barrier(pro);
        self.vk.end(pro);
    }

    /// Whether a program since the clamp prologue opened may have stored to the indirect record
    /// `record` (address, bytes) or its count at `count_at` (closure C3, the translator's store
    /// kinds, bounded by `reach`). When none can, the shared prologue reads them as final
    /// (vk281: 37 % of the clamps put at their op came from image-only programs, 63 % from
    /// programs with buffer stores).
    pub(crate) fn pro_stores_may_reach(&self, record: (u64, u64), count_at: Option<u64>) -> bool {
        // Buffer stores through descriptors (BUFFER, SCALAR) cannot reach the record unordered
        // with this op: D3D12 reads indirect arguments only in INDIRECT_ARGUMENT state, which a
        // buffer written for unordered access reaches through a transition barrier, and a barrier
        // starts a new epoch (and prologue). A buffer store in this epoch over the record would
        // be a race of the title's, undefined on the console too. So they do not split the
        // prologue (vk363: 931,140 clamps put at their op for buffer stores alone, each ending the
        // render pass: 1.32 M attachment barriers). Stores by address and of unknown kind still
        // do. `XUMA_CLAMP_BUFFER_REACH=1`: the old rule (A/B).
        use boxon_vkshader::emit::stores::{BUFFER, SCALAR};
        static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let old = *OLD.get_or_init(|| crate::envc!("XUMA_CLAMP_BUFFER_REACH").is_ok_and(|v| v == "1"));
        let m = if old { self.pro_stores } else { self.pro_stores & !(BUFFER | SCALAR) };
        if m == 0 {
            if self.pro_stores != 0 {
                self.pf_count("sync: clamp kept in the shared prologue: only buffer stores since (the D3D12 state rule) (count only)");
            }
            return false;
        }
        let reach = reach::may_reach(m, record.0, record.1) || count_at.is_some_and(|c| reach::may_reach(m, c, 4));
        if !reach {
            self.pf_count("sync: clamp kept in the shared prologue: no store since it can reach the record (count only)");
        }
        reach
    }

    /// A clamp put at its own op (closure C3), counted by the kinds of memory the programs since
    /// the prologue store to (`pro_stores`, the translator's reflection): which refinement of the
    /// rule would keep the shared prologue.
    pub(crate) fn count_clamp_split(&mut self) {
        use boxon_vkshader::emit::stores::{BUFFER, GLOBAL, IMAGE, SCALAR, UNKNOWN};
        self.sync_stats.clamp_splits += 1;
        let m = self.pro_stores;
        self.pf_count(match m {
            0 => "sync: clamp at its op: a root unordered view over the record (count only)",
            UNKNOWN => "sync: clamp at its op: a program of unknown stores (count only)",
            IMAGE => "sync: clamp at its op: image stores only (count only)",
            _ if m & GLOBAL != 0 => "sync: clamp at its op: stores by address (count only)",
            _ if m & (BUFFER | SCALAR) != 0 => "sync: clamp at its op: buffer stores, no store by address (count only)",
            _ => "sync: clamp at its op: other (count only)",
        });
    }

    /// Clamp writes (compute) before indirect argument reads.
    pub(crate) fn clamp_barrier(&mut self, cb: vk::CommandBuffer) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
        self.sync_stats.barriers += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What lets `barrier_since` drop the attachment set: `step_all`'s barrier has every attachment
    /// write since the last barrier as its source (also those a step moved to a pending scope) and
    /// every stage's reads and writes as its destination.
    #[test]
    fn a_barrier_since_orders_every_attachment_write_since_the_last_barrier() {
        let att = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
        for first in [VulkanBackend::class_scope("op: draw"), VulkanBackend::class_scope("op: clear")] {
            for step in [0, 1, 2] {
                let mut since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
                let mut pending = SyncScopes::default();
                since = or_scope(since, first);
                match step {
                    1 => {
                        let _ = pending.step_to_cs(&mut since);
                    }
                    2 => {
                        let _ = pending.step_to_gfx(&mut since);
                    }
                    _ => {}
                }
                let (b, _) = pending.step_all(&mut since, true);
                assert!(b.src_stage_mask.contains(first.0 & vk::PipelineStageFlags2::ALL_GRAPHICS), "step {step}");
                assert!(b.src_access_mask.contains(first.1 & att), "step {step}");
                assert!(b.dst_stage_mask.contains(vk::PipelineStageFlags2::ALL_COMMANDS));
                assert!(b.dst_access_mask.contains(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE));
            }
        }
    }

    /// What lets `pre_op_precise` drop its attachment set after a step to the graphics stages: the
    /// step's barrier orders every attachment write since the last barrier (draws, clears, and
    /// draws whose writes a dispatch step moved to `to_gfx`) before every later graphics access.
    #[test]
    fn a_graphics_step_orders_earlier_attachment_writes() {
        let draw = VulkanBackend::class_scope("op: draw");
        let clear = VulkanBackend::class_scope("op: clear");
        let att = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
        for first in [draw, clear] {
            // Directly, and through a dispatch step in between.
            for via_dispatch in [false, true] {
                let mut since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
                let mut pending = SyncScopes::default();
                since = or_scope(since, first);
                if via_dispatch {
                    let _ = pending.step_to_cs(&mut since);
                    since = or_scope(since, VulkanBackend::class_scope("op: dispatch"));
                }
                let b = pending.step_to_gfx(&mut since).expect("graphics step");
                assert!(b.src_stage_mask.contains(first.0 & vk::PipelineStageFlags2::ALL_GRAPHICS));
                assert!(b.src_access_mask.contains(first.1 & att));
                // Every graphics stage that reads or writes memory; the indirect-argument read is the
                // clamp prologue's barrier's (`step_indirect`).
                assert!(b.dst_stage_mask.contains(GRAPHICS_SHADING));
                assert!(b.dst_access_mask.contains(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE));
            }
        }
    }

    #[test]
    fn narrow_draw_defers_cs_and_dispatch_defers_gfx_with_to_other_preserved() {
        let mut since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        let mut pending = SyncScopes::default();

        // Draw writes color -> draw barrier narrows dst to the graphics stages and defers CS visibility.
        let gfx_scope = VulkanBackend::class_scope("op: draw");
        since = or_scope(since, gfx_scope);
        let b1 = pending.step_to_gfx(&mut since).expect("draw barrier");
        assert_eq!(b1.dst_stage_mask, GRAPHICS_SHADING | step_indirect().0);
        assert_eq!(pending.to_cs, gfx_scope);
        assert_eq!(pending.to_gfx.0, vk::PipelineStageFlags2::NONE);
        assert_eq!(since.0, vk::PipelineStageFlags2::NONE);

        // Next dispatch sees deferred gfx write and emits COMPUTE_SHADER barrier; original gfx write moves to `to_other`.
        let cs_scope = VulkanBackend::class_scope("op: dispatch");
        since = or_scope(since, cs_scope);
        let b2 = pending.step_to_cs(&mut since).expect("dispatch barrier");
        assert_eq!(b2.dst_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert!(b2.src_stage_mask.contains(vk::PipelineStageFlags2::ALL_GRAPHICS));
        assert!(b2.src_stage_mask.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert_eq!(pending.to_gfx, cs_scope);
        assert_eq!(pending.to_other, gfx_scope);
        assert_eq!(pending.to_cs.0, vk::PipelineStageFlags2::NONE);

        // Subsequent copy / ALL_COMMANDS flush synchronizes BOTH `to_gfx` and `to_other`.
        let (b3, is_narrow) = pending.step_all(&mut since, true);
        assert!(!is_narrow);
        assert_eq!(b3.dst_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert!(b3.src_stage_mask.contains(vk::PipelineStageFlags2::ALL_GRAPHICS));
        assert!(b3.src_stage_mask.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(!pending.any());
        assert_eq!(since.0, vk::PipelineStageFlags2::NONE);
    }

    #[test]
    fn narrow_compute_only_fast_path_uses_shader_rw_and_defers_gfx() {
        let cs_scope = VulkanBackend::class_scope("op: dispatch");
        let mut since = cs_scope;
        let mut pending = SyncScopes::default();

        let b = pending.step_to_cs(&mut since).expect("compute barrier");
        assert_eq!(b.src_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(b.src_access_mask, vk::AccessFlags2::SHADER_WRITE);
        assert_eq!(b.dst_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(b.dst_access_mask, vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        assert_eq!(pending.to_gfx, cs_scope);
        assert!(pending.to_cs.0.is_empty());
        assert!(since.0.is_empty());

        // Second compute dispatch with no writes since and empty `to_cs` emits no redundant barrier.
        assert!(pending.step_to_cs(&mut since).is_none());
    }
}

/// The stages and accesses of attachment writes and of the next draw's attachment accesses (the
/// clamp prologue's barrier, live/execworker.rs `close_clamps`): (stages, source writes,
/// destination reads and writes). Clears count: they are transfers or attachment writes.
pub(crate) fn attachment_scope() -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::AccessFlags2) {
    let st = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS | vk::PipelineStageFlags2::ALL_TRANSFER;
    let src = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::TRANSFER_WRITE;
    let dst = vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::TRANSFER_READ;
    (st, src, dst)
}

/// Why an attachment barrier was needed (diagnostics; GPU overlap work, 2026-12-10): a draw on an
/// attachment written since the last barrier whose pass is not the open one, by what came between
/// it and the draw that wrote the attachment: another pass open (its targets changed and came
/// back), or the last op recorded on this thread (a dispatch, a copy or clear, a draw of other
/// targets that ended the pass).
pub(crate) mod attwhy {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    const NAMES: [&str; 6] = ["targets changed and came back", "after a dispatch", "after a copy", "after a clear", "after a draw (pass ended between)", "after something else"];
    static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    thread_local!(static LAST: Cell<&'static str> = const { Cell::new("") });

    /// The op recorded last on this thread.
    pub(crate) fn op(class: &'static str) {
        LAST.with(|l| l.set(class));
    }

    /// An attachment barrier: `other_pass`, another pass is open.
    pub(crate) fn count(other_pass: bool) {
        let k = if other_pass {
            0
        } else {
            match LAST.with(Cell::get) {
                "op: dispatch" => 1,
                "op: copy" => 2,
                "op: clear" => 3,
                "op: draw" => 4,
                _ => 5,
            }
        };
        COUNTS[k].fetch_add(1, Relaxed);
    }

    /// The counts since the start, named.
    pub(crate) fn report() -> String {
        NAMES.iter().zip(&COUNTS).map(|(n, c)| format!("{n} {}", c.load(Relaxed))).collect::<Vec<_>>().join(", ")
    }
}
