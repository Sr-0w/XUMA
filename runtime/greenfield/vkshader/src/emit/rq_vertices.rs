//! G2 step 3 (CONTRACTS.md C10, docs/xuma/g2-ray-queries.md): the proofs that let the lift give
//! a committed triangle's vertices from the structure the query hit (position fetch) in place
//! of the title code's loads from the console's compressed triangle node.
//!
//! - **Which vertex each load reads.** The console's triangle node (RT IP 1.1) holds up to four
//!   triangles over five vertex slots; the triangle-id byte of the node type gives the vertex
//!   swizzle. AMD's runtime specifies the decode (gpurt, MIT,
//!   `CalcTriangleCompressionVertexIndices`, src/shadersClean/common/Common.hlsl): `y = I`,
//!   `z = J`, `x = 3 - y - z` (I at bits 0-1, J at bits 2-3), and the slots
//!   `(map[type] >> 4x) & 15`, ... with `map = {0x210, 0x231, 0x432, 0x042}`: the triangle's
//!   vertices in their original order, the one its barycentrics refer to. [`vertex_roles`]
//!   evaluates each load's slot index concretely over every node type and every well-formed
//!   triangle-id byte (I, J a permutation's last two of 0, 1, 2; the four flag bits all ways),
//!   every other input held at two different values: a load whose index is component c in
//!   every case reads vertex c.
//! - **The structure's quantisation header.** [`header_unread`]: given as the word that says
//!   "not quantised", every read of it is a compare that this word decides, and every other read
//!   (the dequantisation) is where that compare's other outcome is required: code that does not
//!   run. The positions the query gives are the structure's, already in object space (the host
//!   builds the bottom level from the title's decoded geometry, hwrt.rs).

use std::collections::{HashMap, HashSet};

use super::rayquery::IrIndex;
use super::{Fields, Inst, Operand, Reg, Site};
use crate::ir::{EXEC, Program, Value};
use crate::structure::{Atom, Structured};

/// The value of a 32-bit integer expression given `env`, if every leaf it reaches is in `env`
/// or a constant and every operation is one it models exactly (no modifiers).
pub(super) fn eval_u32(ir: &IrIndex<'_>, v: Value, env: &HashMap<Value, u32>, depth: u32) -> Option<u32> {
    if let Some(&x) = env.get(&v) {
        return Some(x);
    }
    if depth == 0 {
        return None;
    }
    let &site = ir.def_inst.get(&v)?;
    let inst = ir.inst(site);
    let srcs: &[Operand] = match &inst.fields {
        Fields::Valu(val) if val.sdwa.is_none() && val.dpp.is_none() && val.neg == 0 && val.abs == 0 && val.opsel == 0 && !val.clamp && val.omod == 0 => &val.src,
        Fields::Sop { src, .. } => src.as_slice(),
        _ => return None,
    };
    let op = |k: usize| -> Option<u32> {
        let o = srcs.get(k)?;
        match super::rayquery::const_u32(o) {
            Some(c) => Some(c),
            None => eval_u32(ir, super::rayquery::read_op(inst, o)?, env, depth - 1),
        }
    };
    let (a, b, c) = (|| op(0), || op(1), || op(2));
    Some(match inst.name() {
        "v_mov_b32" | "s_mov_b32" => a()?,
        "v_lshrrev_b32" => b()? >> (a()? & 31),
        "v_lshlrev_b32" => b()? << (a()? & 31),
        "s_lshr_b32" => a()? >> (b()? & 31),
        "s_lshl_b32" => a()? << (b()? & 31),
        "v_and_b32" | "s_and_b32" => a()? & b()?,
        "v_or_b32" | "s_or_b32" => a()? | b()?,
        "v_xor_b32" | "s_xor_b32" => a()? ^ b()?,
        "v_or3_b32" => a()? | b()? | c()?,
        "v_bfe_u32" => {
            let w = c()? & 31;
            (a()? >> (b()? & 31)) & if w == 0 { 0 } else { u32::MAX >> (32 - w) }
        }
        "v_add_nc_u32" | "v_add_u32" | "s_add_u32" | "s_add_i32" => a()?.wrapping_add(b()?),
        "v_sub_nc_u32" | "v_sub_u32" | "s_sub_u32" | "s_sub_i32" => a()?.wrapping_sub(b()?),
        "v_subrev_nc_u32" | "v_subrev_u32" => b()?.wrapping_sub(a()?),
        "v_mul_u32_u24" => (a()? & 0xFF_FFFF).wrapping_mul(b()? & 0xFF_FFFF),
        "v_mul_lo_u32" | "s_mul_i32" => a()?.wrapping_mul(b()?),
        "v_lshl_or_b32" => (a()? << (b()? & 31)) | c()?,
        "v_and_or_b32" => (a()? & b()?) | c()?,
        "v_lshl_add_u32" => (a()? << (b()? & 31)).wrapping_add(c()?),
        "v_add_lshl_u32" => a()?.wrapping_add(b()?) << (c()? & 31),
        _ => return None,
    })
}

/// gpurt's `CalcTriangleCompressionVertexIndices(node_type, triangle_id)`: the node's vertex slots
/// of the triangle's vertices, in their original order.
pub(super) fn spec_vertex_slots(node_type: u32, triangle_id: u32) -> [u32; 3] {
    const MAP: [u32; 4] = [0x210, 0x231, 0x432, 0x042];
    let byte = triangle_id >> ((8 * node_type) & 31);
    let y = byte & 3;
    let z = (byte >> 2) & 3;
    let x = 3u32.wrapping_sub(y).wrapping_sub(z);
    let m = MAP[node_type as usize];
    [x, y, z].map(|s| (m >> (s.wrapping_mul(4) & 31)) & 0xF)
}

/// Which vertex (0, 1, 2: the query's positions in index order) each of `loads`' slot indices
/// reads, proven by evaluation against [`spec_vertex_slots`] (module docs). `tid`: the values of
/// the triangle-id word's loads; `ptrs`: the committed triangle pointer's values (the node type
/// is its low bits).
pub(super) fn vertex_roles(ir: &IrIndex<'_>, loads: &[(Site, Value)], tid: &[Value], ptrs: &HashSet<Value>) -> Result<Vec<u8>, String> {
    // Well-formed swizzles: (I, J) of the permutations of 0, 1, 2.
    const IJ: [(u32, u32); 6] = [(1, 2), (2, 0), (0, 1), (2, 1), (0, 2), (1, 0)];
    let mut roles = Vec::with_capacity(loads.len());
    for &(site, idx) in loads {
        // The vertices this load can read, narrowed case by case.
        let mut can: u8 = 0b111;
        for node_type in 0..4u32 {
            for &(i, j) in &IJ {
                for flags in 0..16u32 {
                    let byte = i | j << 2 | flags << 4;
                    let want = spec_vertex_slots(node_type, byte << (8 * node_type));
                    // The other bytes of the word and the pointer's other bits, two ways.
                    let mut got = None;
                    for (rest, hi) in [(0x5A5A_5A5Au32, 0x1234_5670u32), (0xA5A5_A5A5, 0x0FED_CBA0)] {
                        let keep = !(0xFFu32 << (8 * node_type));
                        let word = (rest & keep) | byte << (8 * node_type);
                        let mut env: HashMap<Value, u32> = tid.iter().map(|&t| (t, word)).collect();
                        env.extend(ptrs.iter().map(|&p| (p, (hi & !7) | node_type)));
                        let x = eval_u32(ir, idx, &env, 64).ok_or_else(|| format!("B{}:{}: a vertex load's slot index this evaluation cannot follow", site.0, site.1))?;
                        if got.is_some_and(|g| g != x) {
                            return Err(format!("B{}:{}: a vertex load's slot index depends on more than the node type and triangle id", site.0, site.1));
                        }
                        got = Some(x);
                    }
                    let x = got.expect("two cases");
                    can &= (0..3u8).filter(|&c| want[c as usize] == x).fold(0, |m, c| m | 1 << c);
                    if can == 0 {
                        return Err(format!("B{}:{}: a vertex load reads no single vertex of its triangle in every case", site.0, site.1));
                    }
                }
            }
        }
        if can.count_ones() != 1 {
            return Err(format!("B{}:{}: a vertex load's vertex is not determined", site.0, site.1));
        }
        roles.push(can.trailing_zeros() as u8);
    }
    let mut seen = [false; 3];
    for &r in &roles {
        if std::mem::replace(&mut seen[r as usize], true) {
            return Err("two vertex loads read the same vertex".to_owned());
        }
    }
    Ok(roles)
}

/// The quantisation header word the lift gives: "not quantised" (no exponent byte).
pub(super) const UNQUANTISED_HEADER: u32 = 0x00FF_FFFF;

/// Whether the values `h` (a structure's quantisation header) change nothing once given as
/// [`UNQUANTISED_HEADER`] (module docs): every instruction outside the replaced walks that
/// reads them, or what is computed from them, is either a compare decided by that word, or
/// lies where such a compare's other outcome is required (`Bools::forced`).
pub(super) fn header_unread(p: &Program, ir: &IrIndex<'_>, st: &Structured, h: &[Value], skip: &HashSet<usize>) -> Result<(), String> {
    decided_by(p, ir, st, h, UNQUANTISED_HEADER, skip, "the quantisation header", true).map(|_| ())
}

/// Whether the instruction at `site` runs only where one of the compares `decided` (value, its
/// outcome) came out the other way: it never runs.
pub(super) fn never_runs(st: &Structured, (bb, i): (usize, usize), decided: &[(Value, bool)]) -> bool {
    let mut when = vec![(st.reach[bb], true)];
    if let Some(g) = st.guards[bb][i] {
        when.push((g, true));
    }
    decided.iter().any(|&(w, out)| st.bools.forced(&when, Atom::Lane(w)) == Some(!out) || st.bools.forced(&when, Atom::Uniform(w)) == Some(!out))
}

/// [`header_unread`] for any words `h` the lift gives as `word`: every instruction outside the
/// replaced walks that reads them, or what is computed from them, is a compare `word` decides or
/// lies where such a compare's other outcome is required. The compares decided, with their
/// outcomes. `strict` false: other readers are allowed (the word is the one the program is
/// meant to compute with), only the compares are collected.
pub(super) fn decided_by(p: &Program, ir: &IrIndex<'_>, st: &Structured, h: &[Value], word: u32, skip: &HashSet<usize>, what: &str, strict: bool) -> Result<Vec<(Value, bool)>, String> {
    let env: HashMap<Value, u32> = h.iter().map(|&v| (v, word)).collect();
    // The compares decided: their result values and outcomes.
    let mut decided: Vec<(Value, bool)> = Vec::new();
    let mut dep: HashSet<Value> = h.iter().copied().collect();
    loop {
        let mut grew = false;
        for (bb, blk) in p.blocks.iter().enumerate() {
            if skip.contains(&bb) {
                continue;
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                if !inst.reads.iter().any(|(_, v)| dep.contains(v)) {
                    continue;
                }
                if let Some(out) = compare_decided(ir, inst, &env) {
                    for &(r, w) in &inst.writes {
                        // A compare written into EXEC (`v_cmpx`) leaves EXEC as it was where it
                        // holds, so only its false outcome decides EXEC: no lane runs after it.
                        let exec = matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
                        if (!exec || !out) && !decided.iter().any(|d| d.0 == w) {
                            decided.push((w, out));
                            grew = true;
                        }
                    }
                    continue;
                }
                // Code that runs only where a decided compare came out the other way.
                let mut when = vec![(st.reach[bb], true)];
                if let Some(g) = st.guards[bb][i] {
                    when.push((g, true));
                }
                let dead = decided.iter().any(|&(w, out)| st.bools.forced(&when, Atom::Lane(w)) == Some(!out) || st.bools.forced(&when, Atom::Uniform(w)) == Some(!out));
                if dead {
                    continue;
                }
                // Arithmetic the evaluation models: what it computes is followed to its reads.
                let env_probe: HashMap<Value, u32> = dep.iter().map(|&d| (d, 0)).collect();
                let arith = inst.writes.len() == 1 && eval_u32(ir, inst.writes[0].1, &env_probe, 1).is_some();
                if arith {
                    grew |= dep.insert(inst.writes[0].1);
                    continue;
                }
                if strict {
                    return Err(format!("B{bb} {:#x} {} reads {what} where it runs", inst.machine.offset, inst.name()));
                }
            }
        }
        if !grew {
            return Ok(decided);
        }
    }
}

/// The outcome of a compare `inst` whose operands evaluate under `env`.
fn compare_decided(ir: &IrIndex<'_>, inst: &Inst, env: &HashMap<Value, u32>) -> Option<bool> {
    let n = inst.name();
    let (kind, ty) = n.strip_prefix("v_cmp_").or_else(|| n.strip_prefix("v_cmpx_")).or_else(|| n.strip_prefix("s_cmp_"))?.split_once('_')?;
    let srcs: &[Operand] = match &inst.fields {
        Fields::Valu(v) if v.sdwa.is_none() && v.dpp.is_none() && v.neg == 0 && v.abs == 0 => &v.src,
        Fields::Sop { src, .. } => src.as_slice(),
        _ => return None,
    };
    let val = |o: &Operand| super::rayquery::const_u32(o).or_else(|| eval_u32(ir, super::rayquery::read_op(inst, o)?, env, 64));
    let (a, b) = (val(srcs.first()?)?, val(srcs.get(1)?)?);
    let (sa, sb) = (a as i32, b as i32);
    Some(match (kind, ty) {
        ("eq", "u32" | "i32") => a == b,
        ("ne" | "lg", "u32" | "i32") => a != b,
        ("lt", "u32") => a < b,
        ("le", "u32") => a <= b,
        ("gt", "u32") => a > b,
        ("ge", "u32") => a >= b,
        ("lt", "i32") => sa < sb,
        ("le", "i32") => sa <= sb,
        ("gt", "i32") => sa > sb,
        ("ge", "i32") => sa >= sb,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::spec_vertex_slots;

    /// gpurt's node types: 0 -> V0 V1 V2, 1 -> V1 V3 V2, 2 -> V2 V3 V4, 3 -> V2 V4 V0, unrotated
    /// (I = 1, J = 2).
    #[test]
    fn the_specification_gives_each_node_types_slots_unrotated() {
        let byte = 1 | 2 << 2;
        assert_eq!(spec_vertex_slots(0, byte), [0, 1, 2]);
        assert_eq!(spec_vertex_slots(1, byte << 8), [1, 3, 2]);
        assert_eq!(spec_vertex_slots(2, byte << 16), [2, 3, 4]);
        assert_eq!(spec_vertex_slots(3, byte << 24), [2, 4, 0]);
    }

    /// A rotation (I = 2, J = 0) of node type 0: the slots rotate with it.
    #[test]
    fn a_rotated_triangle_reads_its_slots_rotated() {
        assert_eq!(spec_vertex_slots(0, 2 | 0 << 2), [1, 2, 0]);
    }
}
