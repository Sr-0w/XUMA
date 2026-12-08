//! Loads of title memory by address that share one view over the title window.
//!
//! [`Lower::memory`] picks a view over the title window by an address's 2 GiB slice (a heap handle
//! with each lane's own index). Console code reads a node's fields with a run of
//! `global_load_dword* v, v[a:a+1], off offset:N` from one register pair; one handle per load gave
//! each its own waterfall loop on RADV (f22a76fc, the frame's costliest ray walker: 376 loops,
//! gpu-time.md "Title memory by address"). Here a run takes one view at its first load's address
//! and reads every load at that byte plus its offset's difference. A lane whose load lies in
//! another slice than the first's takes that load again through its own view, exactly as before,
//! after all loads of the run: fix-ups between the loads would split them into one waterfall each
//! again (probe `<scratch>/gpu3/probe/ba` modes 10 and 11). Every lane reads the same bytes as with
//! one view per load: in the first load's slice, `(lo + off) & MASK` is `(lo + off0) & MASK + (off -
//! off0)`. (Since flatimpl a view reaches 64 KiB past its slice, so the fix-up is all but never
//! taken; it keeps the run exact at a slice's end.)

use super::{Attr, Lower, V, Why};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg};
use crate::native::NativeProgram;
use crate::resource::MEMORY;

/// Whether loads by address in `p` may go through the read-only binding of the views over title
/// memory (vkback writes both bindings of every view): the program never stores by address (no `global_store_*` or `global_atomic_*`; a program with a spilled user-data table,
/// the structure builder, also stores through its root views by address).
/// shortcut: a store through a descriptor (a UAV over title memory) followed by a load by address
/// of the same bytes in the same thread could be reordered by the host compiler; the 14 programs
/// that read by address only store results through typed UAVs and counters (gpu-3 census,
/// `<scratch>/gpu3/sh/native`). A census of every by-address program's UAV ranges against what it
/// walks would prove it.
pub(super) fn memory_reads_read_only(native: &NativeProgram, p: &Program) -> bool {
    // Pass B item 2: with direct descriptors a buffer store or atomic is a store by address too
    // (the same title bytes a load by address of this program may read), so the shortcut below
    // is gone there: such a program loads through the writable root.
    let direct = super::super::shader::direct_desc();
    !crate::spill::is_spilled(native)
        && !p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            let n = i.name();
            n.starts_with("global_store_") || n.starts_with("global_atomic_") || direct && (n.starts_with("buffer_store_") || n.starts_with("buffer_atomic_"))
        })
}

/// Dwords of a `global_load_dword*`.
fn dwords(name: &str) -> Option<u8> {
    match name.strip_prefix("global_load_")? {
        "dword" => Some(1),
        "dwordx2" => Some(2),
        "dwordx3" => Some(3),
        "dwordx4" => Some(4),
        _ => None,
    }
}

/// A load by address in the shape a run takes: (address VGPR, offset, dwords, first result VGPR).
fn plain_load(inst: &Inst) -> Option<(u8, i32, u8, u8)> {
    let Fields::Flat {
        dst: Some(Operand::Vector { reg: dst, .. }),
        addr: Some(Operand::Vector { reg: addr, .. }),
        saddr,
        offset,
        lds: false,
        ..
    } = &inst.fields
    else {
        return None;
    };
    if !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
        return None;
    }
    Some((*addr, i32::from(*offset), dwords(inst.name())?, *dst))
}

impl<'a> Lower<'a> {
    /// The loads by address that share the view of the one at `(b, i)`: it and the
    /// `global_load_*` right after it (only `s_nop` and waits between) that read the same values
    /// of the same kind of address register pair, under the same guard, outside whole-wave
    /// sections. Loads move up to the first one; nothing between them reads or writes memory.
    pub(super) fn flat_load_run(&self, b: usize, i: usize) -> Vec<usize> {
        let insts = &self.x.p.blocks[b].insts;
        let address = |inst: &Inst| {
            let (reg, ..) = plain_load(inst)?;
            Some((inst.read(Reg::V(reg))?, inst.read(Reg::V(reg + 1))?))
        };
        let Some(first) = address(&insts[i]) else {
            return vec![i];
        };
        let guard = self.x.st.guards[b][i];
        let sections = self.sections.get(&b);
        let mut run = vec![i];
        for (j, inst) in insts.iter().enumerate().skip(i + 1) {
            let name = inst.name();
            if name == "s_nop" || name.starts_with("s_waitcnt") {
                continue;
            }
            let member = address(inst) == Some(first)
                && self.scalar.get(&(b, j)).is_some_and(|a| a.param == MEMORY)
                && self.x.st.guards[b][j] == guard
                && sections.is_none_or(|s| !s.contains_key(&j));
            if !member {
                break;
            }
            run.push(j);
        }
        run
    }

    /// Lowers the run of loads `run` (in block `b`, [`Self::flat_load_run`]) at its first load:
    /// one view ([`Self::memory_loads`]), then each load's results written in order.
    pub(super) fn memory_load_run(&mut self, b: usize, run: &[usize]) -> Result<(), Why> {
        let insts: &'a [Inst] = &self.x.p.blocks[b].insts;
        let first = &insts[run[0]];
        let (areg, ..) = plain_load(first).ok_or("a global load")?;
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = first.read(Reg::V(areg + k)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let guard = self.effect_guard(b, run[0])?;
        let parts: Vec<(i32, u8)> = run
            .iter()
            .map(|&j| plain_load(&insts[j]).map(|(_, off, n, _)| (off, n)).ok_or("a global load"))
            .collect::<Result<_, _>>()?;
        for &j in &run[1..] {
            self.flat_done.insert((b, j));
        }
        let words = self.memory_loads(lo, hi, &parts, guard);
        for (&j, words) in run.iter().zip(words) {
            let inst = &insts[j];
            let (.., dst) = plain_load(inst).ok_or("a global load")?;
            for (k, x) in words.into_iter().enumerate() {
                self.write(inst, Reg::V(dst + k as u8), x, guard);
            }
        }
        Ok(())
    }

    /// Loads of `n` dwords each at title address `lo`, `hi` plus `off`, for each `(off, n)` of
    /// `parts`, through one view at the first part's address: every part at that byte plus its
    /// offset's difference, all in one block; then, for each later part, the lanes whose address
    /// lies in another slice than the first part's load it again through their own view (as
    /// [`Self::memory`] per part does). `guard`: the lanes that run, for the past-the-window count.
    /// Goes on in another block.
    pub(super) fn memory_loads(&mut self, lo: V, hi: V, parts: &[(i32, u8)], guard: Option<V>) -> Vec<Vec<V>> {
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let (iu, align) = (self.s.m.undef(i32t), self.s.m.i32(4));
        let load = |l: &mut Self, h: V, byte: V, n: u8| -> Vec<V> {
            let c = l.cur;
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[h, byte, iu, mask, align]);
            (0..n)
                .map(|k| {
                    let x = l.s.m.extract(c, r, u32::from(k));
                    l.as_int(x)
                })
                .collect()
        };
        // Each part at its own 64-bit address through the one title root: no slice to stay in.
        let mut words = Vec::with_capacity(parts.len());
        let (h, byte0) = self.memory(lo, hi, guard, false);
        self.memory_shared += parts.len() as u32 - 1;
        for &(off, n) in parts {
            let byte = self.title_plus(byte0, off);
            words.push(load(self, h, byte, n));
        }
        words
    }
}
