//! ExecuteIndirect on a list worker (moved out of execworker.rs, AGENTS.md rule 4).

use super::*;

impl<'a, 'b> WorkerCtx<'a, 'b> {
    pub(crate) fn execute_indirect(&mut self, sig: u64, max: u32, args: u64, args_offset: u64, count: u64, count_offset: u64) {
        self.pre_op(INDIRECT_CLASS);
        if self.cached_sig.0 != sig {
            self.cached_sig = (sig, self.snap.signatures.get(&sig).copied());
        }
        let Some(kind) = self.cached_sig.1 else {
            self.fail("ExecuteIndirect with an unknown signature", format!("{sig:#x}"));
            return;
        };
        if max != 1 {
            self.fail("ExecuteIndirect with max != 1 (first record only)", format!("max {max}"));
        }
        let count_range = (count != 0).then(|| self.buf_range(1, count)).flatten();
        let count_address = if count != 0 {
            match count_range.and_then(|(b, _)| self.device_addr_cached(b + count_offset)) {
                Some(va) => va,
                None => {
                    self.fail(
                        "ExecuteIndirect count buffer over memory that is not committed (record runs as written)",
                        format!("{count:#x}+{count_offset:#x}"),
                    );
                    0
                }
            }
        } else {
            0
        };
        let Some((base, arg_size)) = self.buf_range(0, args) else {
            self.fail("indirect arguments in an unknown buffer", format!("{args:#x}"));
            return;
        };
        let need = match kind {
            IndirectKind::Draw => 16,
            IndirectKind::DrawIndexed => 20,
            _ => 12,
        };
        let Some(loc) = self.span(base + args_offset, need, "indirect arguments past their buffer object run") else {
            self.fail("indirect arguments over memory that is not committed", format!("{:#x}", base + args_offset));
            return;
        };
        if loc.remaining < need {
            return;
        }
        // Draw records: read in place by the driver, no clamp (lib.rs `indirect_draw_native`).
        if matches!(kind, IndirectKind::Draw | IndirectKind::DrawIndexed) && loc.offset % 4 == 0 {
            let count = match count_range.filter(|_| count != 0) {
                Some((b, _)) => match self.span(b + count_offset, 4, "indirect count past its buffer object run") {
                    Some(c) if c.remaining >= 4 && c.offset % 4 == 0 => Some(Some((c.buffer, c.offset))),
                    _ => None,
                },
                None => Some(None),
            };
            if let Some(count) = count {
                self.draw_call(DrawCall::Indirect { kind, buffer: loc.buffer, offset: loc.offset, count });
                self.out.indirects += 1;
                return;
            }
        }
        let code = match kind {
            IndirectKind::Draw => 0u32,
            IndirectKind::DrawIndexed => 1,
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => 2,
            IndirectKind::DispatchMesh => 3,
            IndirectKind::Other(t) => {
                self.fail("indirect argument type not supported", format!("{t}"));
                return;
            }
        };
        let (sbuf, _, saddr) = self.snap.scratch.unwrap();
        let off = (self.scratch_cur % SCRATCH_SLOTS) * 32;
        self.scratch_cur += 1;
        let tag_n = self.scratch_cur;
        self.out.clamp_tags.push((tag_n, self.rec.cur_pipeline));
        let mut pc = [0u8; 32];
        pc[..8].copy_from_slice(&loc.device_address.to_le_bytes());
        pc[8..16].copy_from_slice(&(saddr + off).to_le_bytes());
        pc[16..20].copy_from_slice(&code.to_le_bytes());
        pc[20..24].copy_from_slice(&(tag_n as u32).to_le_bytes());
        pc[24..32].copy_from_slice(&count_address.to_le_bytes());
        let overlaps_uav = !self.pro_root_uavs.is_empty()
            && self.pro_root_uavs.iter().any(|&u| {
                (u >= base && u < base.saturating_add(arg_size)) || count_range.is_some_and(|(cb, csz)| u >= cb && u < cb.saturating_add(csz))
            });
        if self.clamp_pro_idx.is_some() && overlaps_uav {
            self.close_clamps();
            self.end_pass();
            let b = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
            self.cur_tape().mem_barrier2(b);
            self.out.sync.barriers += 1;
        }
        if self.clamp_pro_idx.is_none() {
            self.end_pass();
            let (pro_idx, _) = self.open_local_cb();
            let clamp_pipe = self.snap.clamp.0;
            self.out.cbs[pro_idx].push(Op::BindPipeline(vk::PipelineBindPoint::COMPUTE, clamp_pipe));
            let (body_idx, body_cb) = self.open_local_cb();
            self.cur_cb_idx = body_idx;
            self.local_cb = body_cb;
            self.bound.0 = vk::CommandBuffer::null();
            self.clamp_pro_idx = Some(pro_idx);
            self.pro_root_uavs.clear();
            self.out.sync.clamp_prologues += 1;
        }
        self.epoch_clamps.push(pc);
        self.out.sync.clamps += 1;
        self.out.dirty = true;
        match kind {
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => self.dispatch_call(None, Some((sbuf, off))),
            k => self.draw_call(DrawCall::Indirect { kind: k, buffer: sbuf, offset: off, count: None }),
        }
        self.out.indirects += 1;
    }
}
