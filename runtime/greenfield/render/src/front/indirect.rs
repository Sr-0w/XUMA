//! Indirect execution as the list builder records it: native indirect draws and dispatches, and the signatures rewritten on the GPU at the epoch's start.

use super::*;

impl ListBuilder {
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
    pub(super) fn indirect(&mut self, sig: u64, max: u32, args: u64, offset: u64, count: u64, count_offset: u64, cat: &dyn Catalog) {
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
    pub(super) fn note_indirect(&mut self, why: impl FnOnce() -> String) {
        if self.indirect_error.is_none() {
            self.indirect_error = Some(why());
        }
    }

    /// An indirect rewrite pass (`IndirectPass` of `generated[at]`) put at the current epoch's
    /// start, not where the call is: the title's arguments cannot change within the epoch (a
    /// GPU write to them needs a barrier, which starts a new epoch), and the call's pass goes on
    /// unbroken (vkback clamped its records in the epoch's prologue the same way). After the
    /// epoch's rewrite passes, the compute state they disturbed is put back as it was there.
    pub(super) fn hoist_indirect(&mut self, at: u32, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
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
}
