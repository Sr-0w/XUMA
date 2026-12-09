//! Loops whose number of passes the code itself states (`XUMA_LOWER` COUNTED_LOOPS).
//!
//! The lowering gives every loop an iteration limit ([`super::lower::LOOP_LIMIT`] and its
//! per-stage shortcuts): a loop whose end depends on data can run four billion passes on data
//! the host has not got yet. That limit is a shortcut: a genuine loop of more passes is cut
//! short and its lane leaves the program (a pixel discards). It is not needed, and is wrong,
//! for a loop that ends by a count written in the code: `for (i = A; i < B; i += C)` with A,
//! B and C constants of the console code. Such a loop makes the same passes whatever the data,
//! so it is left as the console runs it: no counter, no second exit (which also leaves the
//! driver a loop with one exit and a known trip count, the form it unrolls and schedules best).
//!
//! The idea is larp-amd's (`larp-shader`, `emit/counted.rs`, which found three pixel programs
//! of a title cut short this way); the analysis here is written on this tree's IR.
//!
//! What is proved, on SSA values (so each holds wherever its instruction stands in the loop):
//! * the header has exactly one back edge, from a block (the latch) that ends in
//!   `s_cbranch_scc0` / `s_cbranch_scc1` with exactly one way back to the header;
//! * SCC there is a 32-bit scalar compare (`s_cmp_*`, `s_cmpk_*`) of `i + a` with a constant,
//!   `i` one of the header's joins and `a` a constant (through constant adds, subtractions and
//!   plain moves);
//! * `i` takes one and the same constant from every entry edge and `i + step` from the back
//!   edge, `step` a non-zero constant.
//!
//! The passes are then counted by running the count in 32-bit wrapping arithmetic. A scalar
//! instruction runs in every thread that reaches it (`structure::Structured::guards`), so
//! every thread that reaches the latch sees the same counter. Other exits of the loop only
//! make a lane leave earlier. A count not reached within [`FOLLOWED`] passes is not told from
//! a loop that does not end: the loop keeps its limit.

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};

/// The most passes a count is followed for: the lowering's default limit, so a loop left
/// without a counter is one the default limit could never have stopped.
pub(super) const FOLLOWED: u32 = super::lower::LOOP_LIMIT;

/// The loops of the program this thread lowered last (tools): the passes of each loop left
/// without a limit, and how many loops kept one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Loops {
    pub counted: Vec<u32>,
    pub limited: u32,
}

thread_local! {
    pub(super) static LAST: std::cell::RefCell<Loops> = const { std::cell::RefCell::new(Loops { counted: Vec::new(), limited: 0 }) };
}

/// [`Loops`] of the program this thread lowered last (the last form tried).
pub fn last_loops() -> Loops {
    LAST.with(|l| l.borrow().clone())
}

/// `base + add` (wrapping), or the constant `add` without a base.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Affine {
    base: Option<Value>,
    add: u32,
}

/// An integer immediate operand (inline integers and literals; not the inline floats).
fn integer(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=208) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

fn sext(k: u16) -> u32 {
    k as i16 as i32 as u32
}

fn is_reg(op: &Operand) -> bool {
    matches!(op, Operand::Scalar { dwords: 1, .. })
}

/// The scalar compares of a register with a constant, as (name suffix, signed, test).
fn relation(rel: &str) -> Option<fn(std::cmp::Ordering) -> bool> {
    use std::cmp::Ordering;
    Some(match rel {
        "eq" => Ordering::is_eq,
        "lg" => Ordering::is_ne,
        "gt" => Ordering::is_gt,
        "ge" => Ordering::is_ge,
        "lt" => Ordering::is_lt,
        "le" => Ordering::is_le,
        _ => return None,
    })
}

/// A compare at the latch: `test(value <=> k)`, signed or not.
struct Compare {
    test: fn(std::cmp::Ordering) -> bool,
    signed: bool,
    k: u32,
    value: Value,
}

impl Compare {
    fn of(inst: &Inst) -> Option<Self> {
        let name = inst.name();
        let (keyed, rest) = match name.strip_prefix("s_cmpk_") {
            Some(rest) => (true, rest),
            None => (false, name.strip_prefix("s_cmp_")?),
        };
        let (rel, ty) = rest.split_once('_')?;
        let signed = match ty {
            "i32" => true,
            "u32" => false,
            _ => return None,
        };
        let test = relation(rel)?;
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        let k = match (keyed, src.as_slice(), imm) {
            (true, [r], Some(k)) if is_reg(r) => {
                if signed {
                    sext(*k)
                } else {
                    u32::from(*k)
                }
            }
            (false, [r, k], _) if is_reg(r) => integer(k)?,
            _ => return None,
        };
        // exactly the one register read: the compared value
        let [(Reg::S(_), value)] = inst.reads.as_slice() else { return None };
        Some(Self { test, signed, k, value: *value })
    }

    fn holds(&self, v: u32) -> bool {
        let order = if self.signed { (v as i32).cmp(&(self.k as i32)) } else { v.cmp(&self.k) };
        (self.test)(order)
    }
}

/// A program's scalar definitions, for [`Counted::passes`].
pub(super) struct Counted<'a> {
    p: &'a Program,
    def: HashMap<Value, (u32, u32)>,
}

impl<'a> Counted<'a> {
    pub(super) fn new(p: &'a Program) -> Self {
        let mut def = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    def.insert(v, (b as u32, i as u32));
                }
            }
        }
        Self { p, def }
    }

    fn inst(&self, v: Value) -> Option<&'a Inst> {
        let &(b, i) = self.def.get(&v)?;
        Some(&self.p.blocks[b as usize].insts[i as usize])
    }

    /// One step of [`Self::affine`]: what the instruction that makes `v` says of it.
    fn step(&self, v: Value) -> Option<Affine> {
        let inst = self.inst(v)?;
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        let read = || match inst.reads.as_slice() {
            [(Reg::S(_), from)] => Some(*from),
            _ => None,
        };
        let from = |add: u32| Some(Affine { base: Some(read()?), add });
        match (inst.name(), src.as_slice(), imm) {
            ("s_mov_b32", [r], _) if is_reg(r) => from(0),
            ("s_mov_b32", [k], _) => Some(Affine { base: None, add: integer(k)? }),
            ("s_movk_i32", [], Some(k)) => Some(Affine { base: None, add: sext(*k) }),
            ("s_add_i32" | "s_add_u32", [r, k], _) | ("s_add_i32" | "s_add_u32", [k, r], _) if is_reg(r) => from(integer(k)?),
            ("s_sub_i32" | "s_sub_u32", [r, k], _) if is_reg(r) => from(integer(k)?.wrapping_neg()),
            ("s_addk_i32", [], Some(k)) => from(sext(*k)),
            _ => None,
        }
    }

    /// `v` through its constant adds, subtractions and moves: a value plus a constant, or a
    /// constant.
    fn affine(&self, v: Value) -> Affine {
        let mut at = Affine { base: Some(v), add: 0 };
        // (bounded: SSA chains of scalar instructions are acyclic, joins end them)
        for _ in 0..256 {
            let Some(base) = at.base else { break };
            let Some(s) = self.step(base) else { break };
            at = Affine { base: s.base, add: at.add.wrapping_add(s.add) };
        }
        at
    }

    /// The passes the loop at `header` makes each time it is entered, when the code states
    /// them (the module's comment). `back(q)`: predecessor `q` of the header is a back edge.
    pub(super) fn passes(&self, header: usize, back: impl Fn(usize) -> bool) -> Option<u32> {
        let h = &self.p.blocks[header];
        let mut latches = h.preds.iter().enumerate().filter(|&(_, &q)| back(q));
        let (latch_at, &latch) = latches.next()?;
        if latches.next().is_some() {
            return None;
        }
        let l = &self.p.blocks[latch];
        let Exit::Branch { taken, not_taken } = l.exit else { return None };
        if (taken == header) == (not_taken == header) {
            return None;
        }
        let branch = l.insts.last()?;
        let on_set = match branch.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return None,
        };
        // The loop goes round while the compare gives `stays`.
        let stays = on_set == (taken == header);
        let scc = branch.reads.iter().find(|r| r.0 == Reg::Scc)?.1;
        let cmp = Compare::of(self.inst(scc)?)?;
        let tested = self.affine(cmp.value);
        let join = h.phis.iter().find(|f| Some(f.value) == tested.base)?;
        if !matches!(join.reg, Reg::S(_)) || join.args.len() != h.preds.len() {
            return None;
        }
        let (mut start, mut step) = (None, 0u32);
        for (i, &arg) in join.args.iter().enumerate() {
            let a = self.affine(arg);
            if i == latch_at {
                if a.base != Some(join.value) || a.add == 0 {
                    return None;
                }
                step = a.add;
            } else {
                if a.base.is_some() || start.is_some_and(|s| s != a.add) {
                    return None;
                }
                start = Some(a.add);
            }
        }
        let mut i = start?;
        for n in 1..=FOLLOWED {
            if cmp.holds(i.wrapping_add(tested.add)) != stays {
                return Some(n);
            }
            i = i.wrapping_add(step);
        }
        None
    }
}
