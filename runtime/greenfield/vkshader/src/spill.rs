//! The spilled user-data table of a compute program.
//!
//! A compute program has as many user SGPRs as `COMPUTE_PGM_RSRC2` says. A
//! root signature that needs more dwords than that keeps none of its
//! parameters in registers: user-data dwords 0 and 1 then hold the 40-bit
//! address of a table in memory (`s0`, and `s1 & 0xff` as bits 32-39), and
//! the parameter the layout declares at user-data index N (16 or above) is
//! at byte `4 * (N - 16)` of that table. The code reads it with
//! `s_load_dword*` through that pointer. (Every compute program of the
//! console's ray-tracing structure builder, `XboxBvhBuilder.dll`, is of this
//! kind; measured there: 118 of 118 such loads land on a declared parameter.)
//!
//! A root signature may also keep its first parameters in registers and
//! spill the rest: the parameters the layout declares below index 16 arrive
//! in the SGPR of that index, those at 16 and above are in the table (the
//! console compiler's output for a root signature of constants, tables and
//! root views that needs 20 dwords: measured, the conformance suite's
//! `spill` family). The system SGPRs (thread-group ids) follow the user
//! SGPRs there, at codes a table index may have too.
//!
//! [`user_data`] rewrites those loads away: each dword they read becomes the
//! entry value of an SGPR that stands for its user-data index
//! ([`entry_sgpr`]: past every register the hardware sets, so it is never a
//! system SGPR's), as if the parameter had arrived in a register. Resource
//! tracking and lowering then treat a spilled parameter like any other (the
//! host binds user data by root slot and dword, not by register).

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{self, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, StageIo};

/// The user-data index of the table's first dword.
const FIRST: u32 = 16;

/// How far above its user-data index the SGPR that stands for a spilled
/// dword is: a compute program has at most 16 user SGPRs, then up to five
/// the hardware sets (three group ids, the group info, the scratch offset),
/// codes 16 to 20 at most.
const ABOVE: u8 = 8;

/// The SGPR whose entry value is user-data dword `user_data` of a `stage`
/// program: the register the console passes it in, or for a dword of a
/// compute program's spilled table the code that stands for it once
/// [`user_data`] rewrote its loads.
pub fn entry_sgpr(stage: HwStage, user_data: u8) -> u8 {
    if stage == HwStage::Cs && u32::from(user_data) >= FIRST { user_data.saturating_add(ABOVE) } else { stage.user_sgpr(user_data) }
}

/// [`ir::build`] of `native`'s code as the hardware runs it, with the loads
/// of a spilled user-data table rewritten ([`user_data`]).
pub fn build(native: &NativeProgram) -> Result<Program, ShaderError> {
    let mut p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    user_data(&mut p, native);
    Ok(p)
}

/// Whether `native` is a compute program that keeps its root parameters in
/// a spilled user-data table (see the module): the entries no register
/// holds, as (first user-data index, dwords), if the table starts at index
/// 16 and the program has the two registers of its address.
fn spilled(native: &NativeProgram) -> Option<Vec<(u32, u32)>> {
    let StageIo::Cs(cs) = &native.io else {
        return None;
    };
    if native.stage != HwStage::Cs {
        return None;
    }
    let registers = u32::from(cs.user_sgprs());
    let spilled: Vec<(u32, u32)> = native
        .layout
        .iter()
        .filter(|e| e.sgprs > 0 && u32::from(e.user_data) >= registers)
        .map(|e| (u32::from(e.user_data), e.sgprs))
        .collect();
    // Only the one arrangement seen: the table starts at index 16.
    (spilled.iter().map(|e| e.0).min() == Some(FIRST) && registers >= 2).then_some(spilled)
}

/// Whether `native` reads every root parameter from a spilled user-data
/// table, none from a register. (In the title exactly the compute programs
/// of the console's ray-tracing structure builder do; the lowering treats
/// such a program's root views as title memory by address.) A program that
/// keeps some parameters in registers and spills the rest is not of this
/// kind: its spilled parameters are ordinary ones once [`user_data`] ran.
pub fn is_spilled(native: &NativeProgram) -> bool {
    spilled(native).is_some() && native.layout.iter().all(|e| e.sgprs == 0 || u32::from(e.user_data) >= FIRST)
}

/// Rewrites the loads of `native`'s spilled user-data table in `p`; returns
/// how many loads it replaced. Nothing changes unless the program is a
/// compute program whose layout has entries past its user SGPRs, the first
/// at index 16. A load is left alone (and resource tracking then refuses it
/// as before) when its offset is not a constant on a dword, or when a dword
/// it reads and the program uses is in no layout entry.
pub fn user_data(p: &mut Program, native: &NativeProgram) -> usize {
    let Some(spilled) = spilled(native) else {
        return 0;
    };
    let entry = |reg: Reg, p: &Program| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
    let (Some(low), Some(high)) = (entry(Reg::S(0), p), entry(Reg::S(1), p)) else {
        return 0;
    };

    // The pointer's halves: `s0` and its copies, `s1 & 0xff` and its copies.
    let mut lows = vec![low];
    let mut highs: Vec<Value> = Vec::new();
    let mut raw_highs = vec![high];
    // Instructions that only form the pointer: dropped when nothing reads
    // them any more.
    let mut forming: Vec<(usize, usize)> = Vec::new();
    loop {
        let mut changed = false;
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                let Fields::Sop { dst, src, .. } = &inst.fields else {
                    continue;
                };
                let Some(Operand::Scalar { code: d, .. }) = *dst else {
                    continue;
                };
                let Some(out) = inst.write(Reg::S(d)) else {
                    continue;
                };
                let read = |op: &Operand| match *op {
                    Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
                    _ => None,
                };
                let found = match (inst.name(), &src[..]) {
                    ("s_mov_b32", [s]) => match read(s) {
                        Some(v) if lows.contains(&v) => Some(&mut lows),
                        Some(v) if highs.contains(&v) => Some(&mut highs),
                        Some(v) if raw_highs.contains(&v) => Some(&mut raw_highs),
                        _ => None,
                    },
                    ("s_and_b32", [x, y]) => {
                        let masked = |a: &Operand, m: &Operand| {
                            matches!(*m, Operand::Literal(0xff))
                                && read(a).is_some_and(|v| raw_highs.contains(&v))
                        };
                        (masked(x, y) || masked(y, x)).then_some(&mut highs)
                    }
                    _ => None,
                };
                if let Some(set) = found
                    && !set.contains(&out)
                {
                    set.push(out);
                    forming.push((b, i));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    if highs.is_empty() {
        return 0;
    }

    // Values some instruction or phi reads.
    let mut read_somewhere = std::collections::HashSet::new();
    for block in &p.blocks {
        read_somewhere.extend(block.phis.iter().flat_map(|phi| phi.args.iter().copied()));
        read_somewhere.extend(block.insts.iter().flat_map(|i| i.reads.iter().map(|r| r.1)));
    }
    let mut next = p
        .inputs
        .iter()
        .map(|i| i.1)
        .chain(p.blocks.iter().flat_map(|b| {
            b.phis
                .iter()
                .map(|phi| phi.value)
                .chain(b.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1)))
        }))
        .map(|v| v.0 + 1)
        .max()
        .unwrap_or(0);

    // Each load through the pointer: its dwords become entry values.
    let mut replaced: std::collections::HashMap<Value, Value> = Default::default();
    let mut gone: Vec<(usize, usize)> = Vec::new();
    let mut inputs = p.inputs.clone();
    for (b, block) in p.blocks.iter().enumerate() {
        'insts: for (i, inst) in block.insts.iter().enumerate() {
            let Fields::Smem {
                data: Some(Operand::Scalar { code: first, .. }),
                base: Operand::Scalar { code: base, .. },
                offset,
                soffset,
                ..
            } = inst.fields
            else {
                continue;
            };
            if !inst.name().starts_with("s_load_dword")
                || !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128))
                || offset < 0
                || offset % 4 != 0
                || !inst.read(Reg::S(base)).is_some_and(|v| lows.contains(&v))
                || !inst.read(Reg::S(base + 1)).is_some_and(|v| highs.contains(&v))
            {
                continue;
            }
            let mut dwords = Vec::new();
            for &(reg, v) in &inst.writes {
                let Reg::S(code) = reg else {
                    continue 'insts;
                };
                let Some(k) = code.checked_sub(first) else {
                    continue 'insts;
                };
                let index = FIRST + offset as u32 / 4 + u32::from(k);
                let declared = spilled.iter().any(|&(at, n)| index >= at && index < at + n);
                if !declared {
                    if read_somewhere.contains(&v) {
                        continue 'insts;
                    }
                    continue;
                }
                // SGPR codes end at 105; no root signature reaches there.
                let Ok(index) = u8::try_from(index) else {
                    continue 'insts;
                };
                let code = entry_sgpr(native.stage, index);
                if code > 105 {
                    continue 'insts;
                }
                dwords.push((Reg::S(code), v));
            }
            for (reg, v) in dwords {
                let value = match inputs.iter().find(|e| e.0 == reg) {
                    Some(e) => e.1,
                    None => {
                        let value = Value(next);
                        next += 1;
                        inputs.push((reg, value));
                        value
                    }
                };
                replaced.insert(v, value);
            }
            gone.push((b, i));
        }
    }
    if gone.is_empty() {
        return 0;
    }
    p.inputs = inputs;
    let renamed = |v: &mut Value| {
        if let Some(&to) = replaced.get(v) {
            *v = to;
        }
    };
    for block in &mut p.blocks {
        for phi in &mut block.phis {
            phi.args.iter_mut().for_each(renamed);
        }
        for inst in &mut block.insts {
            inst.reads.iter_mut().for_each(|r| renamed(&mut r.1));
        }
    }
    // The loads go, then what only formed the pointer (last first, so a
    // copy goes before what it copied).
    let mut drop = gone.clone();
    loop {
        let read_somewhere = {
            let mut used = std::collections::HashSet::new();
            for (b, block) in p.blocks.iter().enumerate() {
                used.extend(block.phis.iter().flat_map(|phi| phi.args.iter().copied()));
                for (i, inst) in block.insts.iter().enumerate() {
                    if !drop.contains(&(b, i)) {
                        used.extend(inst.reads.iter().map(|r| r.1));
                    }
                }
            }
            used
        };
        let before = drop.len();
        for &site in &forming {
            let inst = &p.blocks[site.0].insts[site.1];
            if !drop.contains(&site) && inst.writes.iter().all(|w| !read_somewhere.contains(&w.1)) {
                drop.push(site);
            }
        }
        if drop.len() == before {
            break;
        }
    }
    for (b, block) in p.blocks.iter_mut().enumerate() {
        let mut i = 0;
        block.insts.retain(|_| {
            i += 1;
            !drop.contains(&(b, i - 1))
        });
    }
    // The pointer's registers are no inputs once nothing reads them.
    let mut read = std::collections::HashSet::new();
    for block in &p.blocks {
        read.extend(block.phis.iter().flat_map(|phi| phi.args.iter().copied()));
        read.extend(block.insts.iter().flat_map(|i| i.reads.iter().map(|r| r.1)));
    }
    p.inputs
        .retain(|&(reg, v)| !matches!(reg, Reg::S(0 | 1)) || read.contains(&v));
    gone.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, RootParam, RootType};

    fn param(root: RootType, user_data: u8, sgprs: u32, slot: u8) -> RootParam {
        RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        }
    }

    /// A compute program with `registers` user SGPRs and the group id after
    /// them.
    fn native(words: &[u32], registers: u32, layout: Vec<RootParam>) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout,
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: registers << 1 | 1 << 7,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    // s_and_b32 s3, s1, 0xff; s_mov_b32 s2, s0; s_load_dword s5, s[2:3],
    // 0x10; s_load_dwordx2 s[0:1], s[2:3], 0; s_endpgm.
    const TABLE: [u32; 8] = [
        0x8703_FF01,
        0x0000_00FF,
        0xBE82_0300,
        0xF400_0141,
        0xFA00_0010,
        0xF404_0001,
        0xFA00_0000,
        0xBF81_0000,
    ];

    #[test]
    fn loads_of_the_spilled_table_become_entry_registers() {
        let n = native(
            &TABLE,
            4,
            vec![
                param(RootType::Descriptor, 16, 2, 0),
                param(RootType::Descriptor, 18, 2, 1),
                param(RootType::Constants, 20, 16, 2),
            ],
        );
        let mut p = ir::build(&n.code, false, 256).unwrap();
        assert_eq!(user_data(&mut p, &n), 2);
        let names: Vec<&str> = p.blocks.iter().flat_map(|b| &b.insts).map(|i| i.name()).collect();
        assert!(!names.iter().any(|n| n.starts_with("s_load_")), "{names:?}");
        // The pointer is gone with the loads; byte 0x10 is index 20, the
        // first root constant, and bytes 0-7 are the first root view.
        let mut regs: Vec<Reg> = p.inputs.iter().map(|i| i.0).collect();
        regs.sort();
        assert_eq!(regs, [Reg::S(16 + ABOVE), Reg::S(17 + ABOVE), Reg::S(20 + ABOVE)]);
        assert!(is_spilled(&n));
    }

    /// Parameters in registers and others in the table (a root signature of 20 dwords): the
    /// group ids follow the 15 user SGPRs, at s15 and s16, and the table's first dword is
    /// user-data index 16 too. The spilled root view's dwords become entry values of their own,
    /// not s16's and s17's; the program is not one whose parameters are all spilled.
    #[test]
    fn a_spilled_dword_is_never_a_system_registers() {
        // s_and_b32 s3, s1, 0xff; s_mov_b32 s2, s0; s_load_dwordx2 s[20:21], s[2:3], 0;
        // s_add_i32 s22, s16, s20; s_endpgm.
        let words = [0x8703_FF01, 0x0000_00FF, 0xBE82_0300, 0xF404_0501, 0xFA00_0000, 0x8116_1410, 0xBF81_0000];
        let mut n = native(
            &words,
            15,
            vec![param(RootType::Constants, 4, 8, 0), param(RootType::Table, 12, 1, 1), param(RootType::Descriptor, 16, 2, 4)],
        );
        n.io = StageIo::Cs(ComputeIo { rsrc2: 15 << 1 | 3 << 7, threads: [8, 8, 1] });
        assert!(!is_spilled(&n));
        let mut p = ir::build(&n.code, false, 256).unwrap();
        assert_eq!(user_data(&mut p, &n), 1);
        let mut regs: Vec<Reg> = p.inputs.iter().map(|i| i.0).collect();
        regs.sort();
        // The group id y (s16) and the root view's two dwords.
        assert_eq!(regs, [Reg::S(16), Reg::S(16 + ABOVE), Reg::S(17 + ABOVE)]);
        let add = p.blocks.iter().flat_map(|b| &b.insts).find(|i| i.name() == "s_add_i32").unwrap();
        let entry = |r: Reg| p.inputs.iter().find(|i| i.0 == r).unwrap().1;
        assert_eq!(add.read(Reg::S(16)), Some(entry(Reg::S(16))));
        assert_eq!(add.read(Reg::S(20)), Some(entry(Reg::S(16 + ABOVE))));
        assert_eq!(entry_sgpr(HwStage::Cs, 12), 12);
        assert_eq!(entry_sgpr(HwStage::Cs, 16), 16 + ABOVE);
    }

    #[test]
    fn parameters_in_registers_are_left_alone() {
        // The same code where s0 and s1 are a root view the layout declares.
        let n = native(&TABLE, 6, vec![param(RootType::Descriptor, 0, 2, 0)]);
        let mut p = ir::build(&n.code, false, 256).unwrap();
        let before = p.clone();
        assert_eq!(user_data(&mut p, &n), 0);
        assert_eq!(p, before);
    }

    #[test]
    fn a_used_dword_no_parameter_declares_keeps_its_load() {
        // As above with `s_mov_b32 s6, s5` before the end: the dword at
        // byte 0x10 (index 20) is read, and here nothing declares it.
        let mut words = TABLE.to_vec();
        words.insert(7, 0xBE86_0305);
        let n = native(&words, 4, vec![param(RootType::Descriptor, 16, 2, 0)]);
        let mut p = ir::build(&n.code, false, 256).unwrap();
        assert_eq!(user_data(&mut p, &n), 1);
        let loads = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.name().starts_with("s_load_"))
            .count();
        assert_eq!(loads, 1);
        // The pointer is still read, by the load that stays.
        assert!(p.inputs.iter().any(|i| i.0 == Reg::S(0)));
    }
}
