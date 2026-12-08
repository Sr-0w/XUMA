//! XUMA_RT_PARITY (PLAN.md G2 step 2, CONTRACTS.md C10): every loop the lift would replace keeps
//! its software walk (the console's own traversal of the title's structure), and the hardware
//! query runs beside it from the same inputs, on the host structure built from the same build.
//! The comparison is counted on the GPU per program and per loop, in the diagnostic buffer after
//! the material tracker's bits (`shader.rs` `RT_PARITY_AT`), which the host reports
//! (vkback `flatviews.rs`). What the program computes is the walk's result: the query writes
//! nothing but the counters (the host's buffer), so title memory sees no extra effect. Without
//! the switch nothing here is emitted.
//!
//! Inputs: read at the end of the loop's single entry block, the walk's header joins bound to
//! what that block brings (the values the walk starts from; the same [`Lower::rq_inputs`] the
//! lift uses). Compared where the walk leaves, in its exit block (one exit, every predecessor in
//! the loop), in the lanes the query would trace:
//! - the hit status (the committed node pointer against its start value);
//! - ray T, barycentrics and front face where both hit (bit for bit);
//! - at each attribute load after the walk: instance, geometry, primitive, transform, the
//!   loaded words against the query's; an identity that differs with a T that does not is a tie
//!   between equidistant hits.
//!
//! A loop whose inputs or outputs cannot be read so (several entries, an exit shared with other
//! code, a candidate callback: not yet) is named "not covered" at translation
//! (`BOXON_HW_RT_WHY=1`) and never counts as validated.

use super::super::shader::{self, rq_op};
use super::{Attr, Bin, Cast, Lower, Reg, Stop, V, Val, Why, pred};
use super::rayquery::{AttrKind, AttrSource, IrIndex, LiveOutKind, Query, RqInputs};
use crate::ir::{EXEC, Value};
use crate::native::RootType;

use super::super::shader::rt_parity_word as word;

/// The inputs of a loop's query, read before the walk ([`Lower::parity_capture`]).
pub(in crate::emit) struct ParityIn {
    inputs: RqInputs,
    active: Option<V>,
    /// The walk's header joins as the entry block brings them (what the callback reads of the
    /// walk's starting state), and the accumulators' starts.
    header_entry: Vec<(Value, Val)>,
    acc_inits: Vec<V>,
}

/// A loop's query once traced at its exit ([`Lower::parity_check`]).
pub(in crate::emit) struct ParityOut {
    rq: V,
    /// The walk's committed T there, if it leaves one, and the exit block (IR).
    sw_t: Option<V>,
    exit: usize,
    /// Lanes the query traced (the walk's activity).
    traced: V,
}

impl<'a> Lower<'a> {
    /// The diagnostic buffer (`shader.rs` `FLAT_PAST`) and the byte of word `w` of this
    /// program's entry for query `qidx`.
    fn parity_at(&mut self, qidx: usize, w: u32) -> (V, V) {
        let c = self.cur;
        let base = self.host_word(RootType::Other(shader::USER_MEMORY_BASE), 0, 0);
        let k = self.s.m.i32(shader::FLAT_PAST);
        let at = self.s.m.bin(c, Bin::Add, base, k);
        let buf = self.s.heap_handle(c, at, false, false, (11 | 0x1000, 0));
        let entry = shader::rt_parity_entry(super::super::container_id(), qidx as u32);
        let byte = self.s.m.i32(shader::RT_PARITY_AT + (entry * shader::RT_PARITY_WORDS + w) * 4);
        (buf, byte)
    }

    /// Adds 1 to word `w` in each lane (of those running here) where `cond` holds. Per lane, no
    /// wave operation: a wave operation would make the program ask for a host wave size, which
    /// changes how the rest of it is lowered (`emit_program`); the comparison must not.
    fn parity_count(&mut self, qidx: usize, w: u32, cond: V) {
        let at = self.begin_guarded(Some(cond));
        let (buf, byte) = self.parity_at(qidx, w);
        let c = self.cur;
        let i32t = self.s.t.i32;
        let (iu, add, one) = (self.s.m.undef(i32t), self.s.m.i32(0), self.s.m.i32(1));
        self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[buf, add, byte, iu, iu, one]);
        self.end_guarded(at, &[]);
    }

    /// Stores `x` to word `w` where `cond` holds (a sample; the last writer wins).
    fn parity_store(&mut self, qidx: usize, w: u32, x: V, cond: V) {
        let at = self.begin_guarded(Some(cond));
        let (buf, byte) = self.parity_at(qidx, w);
        let c = self.cur;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let (iu, mask, four) = (self.s.m.undef(i32t), self.s.m.i8(1), self.s.m.i32(4));
        self.s.op(c, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[buf, byte, iu, x, iu, iu, iu, mask, four]);
        self.end_guarded(at, &[]);
    }

    /// At the end of IR block `b`: the inputs of each parity loop whose single entry block it is.
    pub(in crate::emit) fn parity_capture(&mut self, b: usize) {
        let Some(plan) = self.parity.as_ref() else { return };
        let queries: Vec<(usize, Query)> = plan.query_list.iter().cloned().enumerate().filter(|(_, q)| q.entry_preds == [b]).collect();
        for (qidx, q) in queries {
            let p = self.x.p;
            let header = &p.blocks[q.header];
            let Some(n) = header.preds.iter().position(|&x| x == b) else { continue };
            // The walk's header joins as this block brings them, for the inputs' reads only.
            let mut saved = Vec::new();
            for phi in &header.phis {
                if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    continue;
                }
                let v = self.get(phi.args[n]).unwrap_or(Val::Missing("a header join's entry value"));
                saved.push((phi.value, self.vals.insert(phi.value, v)));
            }
            let header_entry: Vec<(Value, Val)> = saved.iter().filter_map(|&(v, _)| self.vals.get(&v).map(|&x| (v, x))).collect();
            let read = (|| -> Result<ParityIn, Why> {
                let inputs = self.rq_inputs(&q)?;
                let active = match q.active_mask.and_then(|m| self.x.st.masks.get(&m).copied()) {
                    Some(node) => Some(self.boolean(node, self.cur)?),
                    None if q.active_mask.is_some() => return Err("an active mask the structure does not track"),
                    None => None,
                };
                let mut acc_inits = Vec::new();
                for acc in &q.accumulators {
                    acc_inits.push(self.i32_of(acc.header_phi)?);
                }
                Ok(ParityIn { inputs, active, header_entry, acc_inits })
            })();
            for (v, old) in saved {
                match old {
                    Some(o) => self.vals.insert(v, o),
                    None => self.vals.remove(&v),
                };
            }
            match read {
                Ok(i) => {
                    self.parity_in.insert(qidx, i);
                }
                Err(w) => self.parity_not_covered(qidx, &format!("inputs: {w}")),
            }
        }
    }

    fn parity_not_covered(&mut self, qidx: usize, why: &str) {
        if super::rayquery::why_enabled() {
            eprintln!("HWRT-PARITY not covered: container {:08x} query {qidx}: {why}", super::super::container_id());
        }
    }

    /// At IR block `b`, once its joins are made: for each parity loop that leaves to `b`, the
    /// query traced from the captured inputs and compared with what the walk left.
    pub(in crate::emit) fn parity_check(&mut self, b: usize) -> Result<(), Stop> {
        let Some(plan) = self.parity.as_ref() else { return Ok(()) };
        let queries: Vec<(usize, Query)> = plan.query_list.iter().cloned().enumerate().filter(|(_, q)| q.exit == b).collect();
        for (qidx, q) in queries {
            let p = self.x.p;
            if !p.blocks[b].preds.iter().all(|x| q.loop_blocks.contains(x)) {
                self.parity_not_covered(qidx, "an exit block other code reaches too");
                continue;
            }
            let Some(input) = self.parity_in.remove(&qidx) else { continue };
            let ir = IrIndex::build(p);
            // The walk's values here: those defined where they reach the exit.
            let sw = |l: &mut Self, v: Value| -> Option<V> {
                let def = ir.def_inst.get(&v).map(|s| s.0).or_else(|| ir.def_phi.get(&v).map(|d| d.0))?;
                if !ir.dominates(def, b) {
                    return None;
                }
                match l.vals.get(&v) {
                    Some(&Val::I32(x)) => Some(x),
                    _ => None,
                }
            };
            let c = self.cur;
            let t = self.s.m.bool(true);
            let traced = input.active.unwrap_or(t);
            let at = self.begin_guarded(Some(traced));
            let c0 = self.cur;
            let rq = self.s.allocate_ray_query(self.s.entry, q.const_ray_flags);
            let offset = p.blocks[b].offset;
            let flags = match q.dyn_ray_flags {
                Some(df) => self.i32_of(df).map_err(|w| super::unsupported(offset, w))?,
                None => self.s.m.i32(0),
            };
            let i = &input.inputs;
            self.s.ray_query_trace_inline(c0, rq, i.tlas, flags, i.instance_mask, i.origin, i.tmin, i.dir, i.tmax);
            let (done, acc_hw) = self.parity_proceed(&q, qidx, rq, c0, &input)?;
            self.cur = done;
            let d = done;
            let st = self.s.ray_query_state_i32(d, rq, rq_op::COMMITTED_STATUS);
            let k1 = self.s.m.i32(1);
            let hw_hit = self.s.m.cmp(d, pred::EQ, st, k1);
            let all = self.s.m.bool(true);
            self.parity_count(qidx, word::LANES, all);
            if let Some(e) = i.entry {
                let zero = self.s.m.i32(0);
                let d = self.cur;
                let none = self.s.m.cmp(d, pred::EQ, e, zero);
                self.parity_count(qidx, word::NO_STRUCTURE, none);
            }
            // The walk's hit status: its committed node pointer against its start value.
            let mut sw_hit = None;
            let mut sw_t = None;
            for &(v, kind, init) in &q.live_outs {
                let Some(x) = sw(self, v) else { continue };
                let d = self.cur;
                match kind {
                    LiveOutKind::CommittedHitSentinel if sw_hit.is_none() => {
                        let Some(m) = init.and_then(|h| ir.header_phi_entry_val(h, &q.loop_blocks)).filter(|&m| Some(m) != init) else { continue };
                        let Ok(m) = self.i32_of(m) else { continue };
                        sw_hit = Some(self.s.m.cmp(d, pred::NE, x, m));
                    }
                    LiveOutKind::CommittedRayT => sw_t = Some(x),
                    LiveOutKind::IterOverflowZero => {
                        let zero = self.s.m.i32(0);
                        let set = self.s.m.cmp(d, pred::NE, x, zero);
                        self.parity_count(qidx, word::OVERFLOW, set);
                    }
                    LiveOutKind::SpillEntry(e) => {
                        let Ok(e) = self.i32_of(e) else { continue };
                        let all = self.s.m.bool(true);
                        self.parity_count(qidx, word::SPILL_VALUES, all);
                        let d = self.cur;
                        let differs = self.s.m.cmp(d, pred::NE, x, e);
                        self.parity_count(qidx, word::SPILL_DIFF, differs);
                    }
                    _ => {}
                }
            }
            let Some(sw_hit) = sw_hit else {
                self.end_guarded(at, &[]);
                self.parity_not_covered(qidx, "no committed node pointer reaches the exit");
                let _ = c;
                continue;
            };
            let d = self.cur;
            let differ = self.s.m.bin(d, Bin::Xor, sw_hit, hw_hit);
            self.parity_count(qidx, word::STATUS, differ);
            let both = self.s.m.bin(self.cur, Bin::And, sw_hit, hw_hit);
            for &(v, kind, _) in &q.live_outs {
                let w = match kind {
                    LiveOutKind::CommittedRayT => word::T_BITS,
                    LiveOutKind::CommittedBaryU | LiveOutKind::CommittedBaryV => word::BARY_BITS,
                    LiveOutKind::CommittedFrontFace => word::FRONT_FACE,
                    _ => continue,
                };
                let Some(x) = sw(self, v) else { continue };
                let d = self.cur;
                let h = match kind {
                    LiveOutKind::CommittedRayT => {
                        let f = self.s.ray_query_state_f32(d, rq, rq_op::COMMITTED_RAY_T);
                        self.as_int(f)
                    }
                    LiveOutKind::CommittedBaryU | LiveOutKind::CommittedBaryV => {
                        let f = self.s.ray_query_state_vec_f32(d, rq, rq_op::COMMITTED_TRIANGLE_BARYCENTRICS, u8::from(matches!(kind, LiveOutKind::CommittedBaryV)));
                        self.as_int(f)
                    }
                    _ => {
                        let ff = self.s.ray_query_state_i1(d, rq, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
                        let (fe, ffk) = (self.s.m.i32(0xfe), self.s.m.i32(0xff));
                        self.s.m.select(d, ff, fe, ffk)
                    }
                };
                let ne = self.s.m.cmp(d, pred::NE, x, h);
                let bad = self.s.m.bin(d, Bin::And, ne, both);
                self.parity_count(qidx, w, bad);
                self.parity_count(qidx, word::VALUES, both);
                if w == word::FRONT_FACE {
                    self.parity_store(qidx, word::SAMPLE_SW, x, bad);
                    self.parity_store(qidx, word::SAMPLE_HW, h, bad);
                }
            }
            // The callback's accumulators (the walk's user state across candidates), in every
            // traced lane.
            for &(v, kind, _) in &q.live_outs {
                let LiveOutKind::Accumulator(n) = kind else { continue };
                let (Some(x), Some(&h)) = (sw(self, v), acc_hw.get(n)) else { continue };
                let d = self.cur;
                let ne = self.s.m.cmp(d, pred::NE, x, h);
                self.parity_count(qidx, word::ACC_VALUES, all);
                self.parity_count(qidx, word::ACC_DIFF, ne);
            }
            let d = self.cur;
            let swv = self.s.m.cast(d, Cast::ZExt, sw_hit, self.s.t.i32);
            let hwv = self.s.m.cast(d, Cast::ZExt, hw_hit, self.s.t.i32);
            self.parity_store(qidx, word::SAMPLE_SW, swv, differ);
            self.parity_store(qidx, word::SAMPLE_HW, hwv, differ);
            self.end_guarded(at, &[]);
            self.parity_out.insert(qidx, ParityOut { rq, sw_t, exit: b, traced });
            if super::rayquery::why_enabled() {
                eprintln!("HWRT-PARITY compared: container {:08x} query {qidx}", super::super::container_id());
            }
        }
        Ok(())
    }

    /// The query's `Proceed` loop after `c0` ([`Lower::rq_proceed`], the lift's own), its
    /// candidate callback lowered a second time, from the walk's starting state: on fresh DXIL
    /// blocks, its joins and loop counters filled at once, then everything the software walk's
    /// lowering keeps (values, lane bits, mask joins, blocks, tails, edges, pending joins and
    /// counters) put back as it was. The block after the loop, the accumulators there.
    fn parity_proceed(&mut self, q: &Query, qidx: usize, rq: V, c0: usize, input: &ParityIn) -> Result<(usize, Vec<V>), Stop> {
        if q.callback.is_none() {
            return self.rq_proceed(q, qidx, q.header, rq, c0, &input.acc_inits);
        }
        let cb = q.callback.as_ref().expect("a callback");
        let cb_blocks: Vec<usize> = match &cb.kind {
            super::rayquery::CallbackKind::Blocks { blocks, .. } => blocks.clone(),
            super::rayquery::CallbackKind::Inline { .. } => Vec::new(),
        };
        let walk: Vec<usize> = q.loop_blocks.iter().copied().filter(|b| !cb_blocks.contains(b)).collect();
        let (vals, lane_bits, mask_phis) = (self.vals.clone(), self.lane_bits.clone(), self.mask_phis.clone());
        let (floats, ballots) = (self.floats.clone(), self.ballots.clone());
        let (cur_ir, cur) = (self.cur_ir, self.cur);
        let blocks: Vec<(usize, Option<usize>, Option<usize>)> = q.loop_blocks.iter().map(|&b| (b, self.block[b], self.tail[b])).collect();
        let counters: Vec<(usize, (V, Vec<(V, usize)>))> = cb_blocks.iter().filter_map(|&b| self.counters.remove(&b).map(|c| (b, c))).collect();
        let edges: Vec<((usize, usize), usize)> = self.edges.iter().filter(|((f, t), _)| q.loop_blocks.contains(f) || q.loop_blocks.contains(t)).map(|(&k, &v)| (k, v)).collect();
        for (k, _) in &edges {
            self.edges.remove(k);
        }
        let (data, masks) = (std::mem::take(&mut self.data_phis), std::mem::take(&mut self.pending_masks));
        // As the lift sees the walk: its own blocks gone (no tail), the callback's fresh.
        for &b in &walk {
            self.tail[b] = None;
        }
        for &b in &cb_blocks {
            self.block[b] = Some(self.s.m.new_block());
            self.tail[b] = None;
        }
        // The walk's own values do not exist for the lift (its blocks are replaced): the
        // callback gets what the lift binds, and the header joins' starting values.
        let p = self.x.p;
        let inline: Option<(usize, std::ops::Range<usize>)> = match &cb.kind {
            super::rayquery::CallbackKind::Inline { block, start, end } => Some((*block, *start..*end)),
            super::rayquery::CallbackKind::Blocks { .. } => None,
        };
        for &b in &walk {
            let mut gone: Vec<Value> = p.blocks[b].phis.iter().map(|phi| phi.value).collect();
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inline.as_ref().is_some_and(|(ib, r)| *ib == b && r.contains(&i)) {
                    continue;
                }
                gone.extend(inst.writes.iter().map(|&(_, w)| w));
            }
            // (with every form the lowering keeps of them: float views, ballots, lane bits)
            for v in gone {
                self.vals.remove(&v);
                self.floats.remove(&v);
                self.ballots.remove(&v);
                self.lane_bits.remove(&v);
            }
        }
        for (v, x) in &input.header_entry {
            self.vals.insert(*v, *x);
        }
        let made = (|| -> Result<(usize, Vec<V>), Stop> {
            let out = self.rq_proceed(q, qidx, q.header, rq, c0, &input.acc_inits)?;
            self.in_phi_mask = true;
            let masks_made: Result<(), Stop> = (|| {
                while let Some((v, b, i)) = self.pending_masks.pop() {
                    self.fill_mask_phi(v, b, i)?;
                }
                Ok(())
            })();
            self.in_phi_mask = false;
            masks_made?;
            for (v, b, i) in std::mem::take(&mut self.data_phis) {
                self.fill_data_phi(v, b, i)?;
            }
            for &b in &cb_blocks {
                if let Some((phi, incoming)) = self.counters.remove(&b) {
                    self.s.m.set_phi(phi, incoming);
                }
            }
            Ok(out)
        })();
        // The software walk's lowering, as it was.
        self.vals = vals;
        self.floats = floats;
        self.ballots = ballots;
        self.lane_bits = lane_bits;
        self.mask_phis = mask_phis;
        self.cur_ir = cur_ir;
        let _ = cur;
        for (b, blk, tail) in blocks {
            self.block[b] = blk;
            self.tail[b] = tail;
        }
        for (b, c) in counters {
            self.counters.insert(b, c);
        }
        self.edges.retain(|(f, t), _| !q.loop_blocks.contains(f) && !q.loop_blocks.contains(t));
        self.edges.extend(edges);
        self.data_phis = data;
        self.pending_masks = masks;
        made
    }

    /// After the walk's own load at an attribute site `(b, i)` the lift would replace: its words
    /// against the query's, where the query traced and hit.
    pub(in crate::emit) fn parity_attr(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let Some(plan) = self.parity.as_ref() else { return Ok(()) };
        let Some(al) = plan.attr_loads.get(&(b, i)).copied() else { return Ok(()) };
        let AttrSource::Single(qidx) = al.source else { return Ok(()) };
        if al.candidate {
            return Ok(());
        }
        let Some(out) = self.parity_out.get(&qidx) else { return Ok(()) };
        let (rq, sw_t, exit, traced) = (out.rq, out.sw_t, out.exit, out.traced);
        let p = self.x.p;
        let ir = IrIndex::build(p);
        if !ir.dominates(exit, b) {
            return Ok(());
        }
        let inst = &p.blocks[b].insts[i];
        let words: Vec<Option<V>> = inst.writes.iter().map(|&(_, w)| match self.vals.get(&w) {
            Some(&Val::I32(x)) => Some(x),
            _ => None,
        }).collect();
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let st = self.s.ray_query_state_i32(c, rq, rq_op::COMMITTED_STATUS);
        let k1 = self.s.m.i32(1);
        let hit = self.s.m.cmp(c, pred::EQ, st, k1);
        let mut run = self.s.m.bin(c, Bin::And, hit, traced);
        if let Some(g) = guard {
            run = self.s.m.bin(c, Bin::And, run, g);
        }
        let at = self.begin_guarded(Some(run));
        let hw = self.emit_rq_attr_words(rq, false, al.kind);
        let d = self.cur;
        let mut differ = self.s.m.bool(false);
        for (n, h) in hw.iter().enumerate() {
            let Some(Some(x)) = words.get(n) else { continue };
            let ne = self.s.m.cmp(d, pred::NE, *x, *h);
            differ = self.s.m.bin(d, Bin::Or, differ, ne);
        }
        let all = self.s.m.bool(true);
        if matches!(al.kind, AttrKind::TriVertex(_) | AttrKind::UnquantisedHeader) {
            self.parity_count(qidx, word::VERTEX_WORDS, all);
            self.parity_count(qidx, word::VERTEX_DIFF, differ);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        self.parity_count(qidx, word::ATTR_LOADS, all);
        // A different identity at the same T: equidistant hits (a tie, legitimate).
        let same_t = match sw_t {
            Some(t) => {
                let d = self.cur;
                let f = self.s.ray_query_state_f32(d, rq, rq_op::COMMITTED_RAY_T);
                let h = self.as_int(f);
                self.s.m.cmp(d, pred::EQ, t, h)
            }
            None => self.s.m.bool(false),
        };
        let d = self.cur;
        let tru = self.s.m.bool(true);
        let not_same = self.s.m.bin(d, Bin::Xor, same_t, tru);
        let tie = self.s.m.bin(d, Bin::And, differ, same_t);
        let bad = self.s.m.bin(d, Bin::And, differ, not_same);
        self.parity_count(qidx, word::ATTR_TIE, tie);
        self.parity_count(qidx, word::ATTR_DIFF, bad);
        if let (Some(Some(x)), Some(&h)) = (words.first(), hw.first()) {
            self.parity_store(qidx, word::SAMPLE_SW, *x, bad);
            self.parity_store(qidx, word::SAMPLE_HW, h, bad);
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// Writes the program's id and each parity loop's index into its entries (at the program's
    /// start; every lane writes the same words).
    pub(in crate::emit) fn parity_label(&mut self) {
        self.taint_init();
        let Some(n) = self.parity.as_ref().map(|p| p.query_list.len()) else { return };
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        for qidx in 0..n {
            let (buf, byte) = self.parity_at(qidx, word::ID);
            let c = self.cur;
            let (iu, mask, four) = (self.s.m.undef(i32t), self.s.m.i8(3), self.s.m.i32(4));
            let (id, q) = (self.s.m.i32(super::super::container_id()), self.s.m.i32(qidx as u32));
            self.s.op(c, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[buf, byte, iu, id, q, iu, iu, mask, four]);
        }
    }

    /// XUMA_RT_SPILL_EXCEPTION under XUMA_RT_PARITY: the values the exception would change. Its
    /// sources are the spill registers' live-outs (the walk runs here, so the program has the
    /// console's values); the set is every value depending on them by data (reads to writes,
    /// arguments to joins).
    fn taint_init(&mut self) {
        if !shader::rt_spill_exception() {
            return;
        }
        let Some(plan) = self.parity.as_ref() else { return };
        for (qidx, q) in plan.query_list.iter().enumerate() {
            for &(v, kind, _) in &q.live_outs {
                if let LiveOutKind::SpillEntry(e) = kind {
                    self.taint_src.insert(v, (e, qidx));
                }
            }
        }
        if self.taint_src.is_empty() {
            return;
        }
        let p = self.x.p;
        let mut users: std::collections::HashMap<Value, Vec<Value>> = std::collections::HashMap::new();
        for blk in &p.blocks {
            for ph in &blk.phis {
                for &a in &ph.args {
                    users.entry(a).or_default().push(ph.value);
                }
            }
            for inst in &blk.insts {
                for &(_, r) in &inst.reads {
                    users.entry(r).or_default().extend(inst.writes.iter().map(|w| w.1));
                }
            }
        }
        let mut work: Vec<Value> = self.taint_src.keys().copied().collect();
        while let Some(v) = work.pop() {
            if !self.taint_set.insert(v) {
                continue;
            }
            if let Some(us) = users.get(&v) {
                work.extend(us.iter().copied());
            }
        }
    }

    /// The taint of a source defined here (where `v` is): the lanes where the walk left
    /// something else than the value from before it.
    fn taint_source(&mut self, v: Value) {
        let Some(&(e, _)) = self.taint_src.get(&v) else { return };
        let (Ok(x), Ok(e)) = (self.i32_of(v), self.i32_of(e)) else { return };
        let c = self.cur;
        let differs = self.s.m.cmp(c, pred::NE, x, e);
        self.taint.insert(v, differs);
    }

    /// A join of the taint set: its taint is a join too (filled with the data joins).
    pub(in crate::emit) fn taint_phi(&mut self, b: usize, i: usize) {
        let v = self.x.p.blocks[b].phis[i].value;
        if !self.taint_set.contains(&v) || self.taint_src.contains_key(&v) {
            return;
        }
        let t = self.s.m.phi(self.cur, self.s.t.i1);
        self.taint.insert(v, t);
        self.taint_phis.push((t, b, i));
    }

    /// The sources among block `b`'s joins, once they all exist.
    pub(in crate::emit) fn taint_phi_sources(&mut self, b: usize) {
        if self.taint_src.is_empty() {
            return;
        }
        let vals: Vec<Value> = self.x.p.blocks[b].phis.iter().map(|ph| ph.value).filter(|v| self.taint_src.contains_key(v)).collect();
        for v in vals {
            self.taint_source(v);
        }
    }

    /// After instruction `i` of block `b`: the taint of what it writes (its sources, or the
    /// union of its tainted reads'), and, at an observable instruction, the tainted lanes that
    /// run it counted.
    pub(in crate::emit) fn taint_inst(&mut self, b: usize, i: usize) {
        if self.taint_set.is_empty() {
            return;
        }
        let inst = &self.x.p.blocks[b].insts[i];
        let writes: Vec<Value> = inst.writes.iter().map(|w| w.1).collect();
        for &w in &writes {
            if self.taint_src.contains_key(&w) {
                self.taint_source(w);
            }
        }
        let tainted: Vec<V> = inst.reads.iter().filter_map(|&(_, r)| self.taint.get(&r).copied()).collect();
        let Some(&first) = tainted.first() else { return };
        let c = self.cur;
        let mut or = first;
        for &t in &tainted[1..] {
            or = self.s.m.bin(c, Bin::Or, or, t);
        }
        for &w in &writes {
            if self.taint_set.contains(&w) && !self.taint_src.contains_key(&w) {
                self.taint.insert(w, or);
            }
        }
        const OBSERVABLE: [&str; 15] = ["buffer_", "tbuffer_", "global_", "flat_", "scratch_", "image_", "ds_", "gds_", "s_load_", "s_buffer_", "s_store_", "s_atomic_", "exp", "s_sendmsg", "s_cbranch"];
        let n = inst.name();
        let observable = OBSERVABLE.iter().any(|m| n.starts_with(m)) || inst.writes.iter().any(|w| matches!(w.0, Reg::S(c) if c == EXEC || c == EXEC + 1));
        if observable {
            let qidx = self.taint_src.values().map(|&(_, q)| q).min().unwrap_or(0);
            let site = self.s.m.i32(inst.machine.offset as u32);
            self.parity_count(qidx, word::SPILL_OBS, or);
            self.parity_store(qidx, word::SPILL_SITE, site, or);
        }
    }

    /// The taint joins' inputs: each edge's taint, untainted where it has none.
    pub(in crate::emit) fn fill_taint_phis(&mut self) {
        let p = self.x.p;
        for (t, b, i) in std::mem::take(&mut self.taint_phis) {
            let phi = &p.blocks[b].phis[i];
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let x = match self.taint.get(&phi.args[n]) {
                    Some(&x) => x,
                    None => self.s.m.bool(false),
                };
                incoming.push((x, qb));
            }
            self.s.m.set_phi(t, incoming);
        }
    }

}
