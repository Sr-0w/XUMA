//! Finiteness of the legacy multiplies' factors (`XUMA_LOWER` FINITE, study S1), over the
//! finished module.
//!
//! The console multiplies with the D3D9 rule (`v_mul_legacy_f32`, `v_fma_legacy_f32`): a zero
//! factor gives +0 whatever the other one is. The lowering (`lower.rs` `legacy_mul`,
//! `legacy_fmad`) writes a product and a zero test that picks +0, unless a local look at the
//! factors (`opt.rs` [`Module::bounded`], within the block's straight-line code) proves the
//! test unnecessary. With FINITE it also records each test it writes ([`Legacy`]); once the
//! module is whole (every join filled in) this pass proves more factors finite, across joins
//! and register round trips (a register is an `i32` join of a float's bits), and drops the
//! tests that the lowering's own rule (`emit::rdna::LEGACY`) would have dropped had it seen
//! the proof:
//! - both factors finite numbers: the plain product (the rule only differs from IEEE where one
//!   factor is 0 and the other an infinity or no number; a zero product may then have the
//!   other sign, as for the lowering's own bounded factors);
//! - one factor finite: only that factor is tested for 0 (an infinity or no number in the
//!   other one meets the rule only there).
//!
//! The proof is an upper bound of the magnitude, as a power of two ([`Module::bounded`]'s
//! lattice), found by a fixed point over the joins: every join starts with no value, each round
//! takes the largest bound of what reaches it, and a join whose bound still grows after
//! [`WIDEN`] rounds (a loop that multiplies or adds into it) has none. A bound reached is one
//! every value of the join has on every path, so a product of two bounded factors cannot
//! overflow.

use std::collections::HashMap;

use super::{Bin, Cast, Const, Module, Op, TypeDef, V, pred};

/// A zero test the lowering wrote for a legacy product.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Legacy {
    /// `select(test, zero, product)`.
    pub select: V,
    /// The test: a comparison with 0 (of the smaller magnitude, or an `or` of both factors'
    /// comparisons).
    pub test: V,
    pub a: V,
    pub b: V,
}

/// Rounds after which a join whose bound still grows has none.
const WIDEN: usize = 6;
/// Rounds of the fixed point at most.
const ROUNDS: usize = 24;
/// Depth of straight-line code looked through per value.
const DEPTH: u32 = 32;
/// The largest bound that is a bound: a product of two must stay below 2^128.
const HELD: f32 = 126.0;

/// What the pass did, for the PoC's statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Proved {
    /// Tests recorded.
    pub tests: u32,
    /// Products made plain (both factors finite).
    pub plain: u32,
    /// Tests reduced to one factor.
    pub one: u32,
}

thread_local! {
    /// What [`Module::prove_legacy`] did in the module this thread wrote last.
    pub(crate) static LAST: std::cell::Cell<Proved> = const { std::cell::Cell::new(Proved { tests: 0, plain: 0, one: 0 }) };
}

/// What the finiteness pass did in the module this thread wrote last (tools).
pub fn last_proved() -> Proved {
    LAST.get()
}

struct Bounds {
    /// Per join instruction: its bound this round (`Some(-inf)`: nothing reached it yet).
    joins: HashMap<u32, Option<f32>>,
    memo: HashMap<V, Option<f32>>,
}

impl Module {
    /// Records a legacy product's zero test for [`Self::prove_legacy`].
    pub(crate) fn note_legacy(&mut self, l: Legacy) {
        self.legacy.push(l);
    }

    /// The FINITE pass (see the module's text). Run on a whole module, before the clean-up.
    pub(crate) fn prove_legacy(&mut self) -> Proved {
        let sites = std::mem::take(&mut self.legacy);
        let mut out = Proved { tests: sites.len() as u32, ..Proved::default() };
        if sites.is_empty() {
            return out;
        }
        let mut b = self.join_bounds();
        let mut why: std::collections::BTreeMap<String, u32> = std::collections::BTreeMap::new();
        let asked_why = std::env::var_os("XUMA_FINITE_WHY").is_some();
        for l in sites {
            let (V::Inst(sel), V::Inst(test)) = (l.select, l.test) else { continue };
            let Op::Select(_, zero, product) = self.insts[sel as usize].op else { continue };
            let (fa, fb) = (self.bound(&mut b, l.a, DEPTH).is_some(), self.bound(&mut b, l.b, DEPTH).is_some());
            // (a product of a value with itself: a zero factor is a zero product, +0)
            if fa && fb || l.a == l.b {
                let V::Inst(p) = product else { continue };
                let op = self.insts[p as usize].op.clone();
                self.insts[sel as usize].op = op;
                out.plain += 1;
            }
            if asked_why && !(fa && fb) && l.a != l.b {
                for (f, x) in [(fa, l.a), (fb, l.b)] {
                    if !f {
                        let r = self.unbounded_root(&mut b, x, 64);
                        *why.entry(r).or_insert(0u32) += 1;
                    }
                }
            }
            if !(fa && fb || l.a == l.b) && (fa || fb) {
                let one = if fa { l.a } else { l.b };
                // (the zero the select gives: +0, a float)
                let zero = match zero {
                    V::Const(_) => zero,
                    _ => {
                        let t = self.float();
                        self.constant(t, Const::Float(0))
                    }
                };
                self.insts[test as usize].op = Op::Cmp(pred::OEQ, one, zero);
                out.one += 1;
            }
        }
        if asked_why {
            eprintln!("FINITE-WHY {:?}", why);
        }
        out
    }

    /// Why `v` has no bound, for the diagnostic histogram (`XUMA_FINITE_WHY`): the kind of the
    /// first unbounded value met walking down its first unbounded operand.
    fn unbounded_root(&self, b: &mut Bounds, v: V, depth: u32) -> String {
        let V::Inst(i) = v else { return "a constant or argument".into() };
        if depth == 0 {
            return "deep".into();
        }
        let ops: Vec<V> = match &self.insts[i as usize].op {
            Op::Phi(inc) => inc.iter().map(|x| x.0).collect(),
            Op::Select(_, x, y) => vec![*x, *y],
            Op::Cast(Cast::Bitcast, x) => vec![*x],
            Op::Bin(Bin::Mul | Bin::Add | Bin::Sub, x, y) if self.is_float(v) => vec![*x, *y],
            Op::Call(f, args) => {
                let code = args.first().and_then(|a| self.int_k(*a)).map(|k| k.1).unwrap_or(0);
                let name = self.funcs[*f as usize].name.clone();
                let inner: Vec<V> = args[1..].iter().copied().filter(|a| self.is_float(*a)).collect();
                if matches!(code, 6 | 7 | 12 | 13 | 21 | 22 | 26..=29 | 35 | 36 | 46) && !inner.is_empty() {
                    inner
                } else {
                    return format!("call {name} {code}");
                }
            }
            Op::Extract(x, _) => match x {
                V::Inst(j) => match &self.insts[*j as usize].op {
                    Op::Call(f, args) => {
                        let code = args.first().and_then(|a| self.int_k(*a)).map(|k| k.1).unwrap_or(0);
                        return format!("extract of {} {code}", self.funcs[*f as usize].name);
                    }
                    _ => return "extract".into(),
                },
                _ => return "extract".into(),
            },
            Op::Bin(op, _, y) => return format!("bin {op:?} float={} k={:?}", self.is_float(v), self.int_k(*y).map(|k| k.1)),
            Op::Cast(c, _) => return format!("cast {c:?}"),
            other => return format!("{:?}", std::mem::discriminant(other)).chars().take(40).collect(),
        };
        match ops.into_iter().find(|&x| self.bound(b, x, DEPTH).is_none()) {
            Some(x) => self.unbounded_root(b, x, depth - 1),
            None => "bounded operands, product too large".into(),
        }
    }

    /// The bounds of every join, at their fixed point.
    fn join_bounds(&self) -> Bounds {
        let joins: Vec<u32> = self
            .blocks
            .iter()
            .flat_map(|b| b.phis.iter().copied())
            .filter(|&p| self.bits32(self.insts[p as usize].ty))
            .collect();
        let mut b = Bounds { joins: joins.iter().map(|&p| (p, Some(f32::NEG_INFINITY))).collect(), memo: HashMap::new() };
        for round in 0..ROUNDS {
            b.memo.clear();
            let mut next = Vec::with_capacity(joins.len());
            for &p in &joins {
                let Op::Phi(inc) = &self.insts[p as usize].op else { continue };
                let mut acc = Some(f32::NEG_INFINITY);
                for &(v, _) in inc {
                    acc = match (acc, self.bound(&mut b, v, DEPTH)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => None,
                    };
                    if acc.is_none() {
                        break;
                    }
                }
                next.push((p, acc));
            }
            let mut changed = false;
            for (p, new) in next {
                let old = b.joins[&p];
                if old != new {
                    changed = true;
                    // Still growing after WIDEN rounds: no bound.
                    let new = if round >= WIDEN { None } else { new };
                    b.joins.insert(p, new);
                }
            }
            if !changed {
                b.memo.clear();
                return b;
            }
        }
        // No fixed point: no join is bounded.
        for v in b.joins.values_mut() {
            *v = None;
        }
        b.memo.clear();
        b
    }

    /// A 32-bit float or integer type (a register's bits).
    fn bits32(&self, ty: super::Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Float | TypeDef::Int(32))
    }

    fn is_float(&self, v: V) -> bool {
        matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float)
    }

    /// A power of two the magnitude of the float `v` (or of the float whose bits the `i32` `v`
    /// holds) does not pass, on every path: a finite number. `None`: no proof.
    fn bound(&self, b: &mut Bounds, v: V, depth: u32) -> Option<f32> {
        if let Some(&r) = b.memo.get(&v) {
            return r;
        }
        let r = self.bound_uncached(b, v, depth);
        b.memo.insert(v, r);
        r
    }

    fn bound_uncached(&self, b: &mut Bounds, v: V, depth: u32) -> Option<f32> {
        let held = |x: f32| (x < HELD).then_some(x);
        let of_k = |k: f32| k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        match v {
            V::Const(i) => match &self.consts[i as usize] {
                (_, Const::Float(bits)) => of_k(f32::from_bits(*bits)),
                (ty, Const::Int(x)) if matches!(self.types[ty.0 as usize], TypeDef::Int(32)) => of_k(f32::from_bits(*x as u32)),
                _ => None,
            },
            V::Inst(i) => {
                let depth = depth.checked_sub(1)?;
                let ty = self.insts[i as usize].ty;
                if !self.bits32(ty) {
                    return None;
                }
                let float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                match &self.insts[i as usize].op {
                    Op::Phi(_) => b.joins.get(&i).copied().flatten(),
                    Op::Select(_, x, y) => {
                        let (x, y) = (*x, *y);
                        Some(self.bound(b, x, depth)?.max(self.bound(b, y, depth)?))
                    }
                    Op::Cast(Cast::Bitcast, x) => {
                        let x = *x;
                        if !self.bits32(self.type_of(x)) {
                            return None;
                        }
                        self.bound(b, x, depth)
                    }
                    Op::Cast(Cast::UiToFp | Cast::SiToFp, _) if float => Some(64.0),
                    // A float's sign bit cleared, flipped or set as integer bits (the console's
                    // `abs` and `neg` modifiers on a register read as an integer): same magnitude.
                    Op::Bin(op @ (Bin::And | Bin::Xor | Bin::Or), x, k) if !float => {
                        let (op, mut x, mut k) = (*op, *x, *k);
                        if self.int_k(x).is_some() {
                            std::mem::swap(&mut x, &mut k);
                        }
                        match (op, self.int_k(k).map(|k| k.1 as u32)) {
                            (Bin::And, Some(0x7FFF_FFFF)) | (Bin::Xor | Bin::Or, Some(0x8000_0000)) => self.bound(b, x, depth),
                            (Bin::And, Some(0x8000_0000)) => Some(-99.0),
                            _ => None,
                        }
                    }
                    Op::Bin(op, x, y) if float => {
                        let (op, x, y) = (*op, *x, *y);
                        match op {
                            Bin::Mul => held(self.bound(b, x, depth)? + self.bound(b, y, depth)?),
                            Bin::Add | Bin::Sub => held(self.bound(b, x, depth)?.max(self.bound(b, y, depth)?) + 1.0),
                            _ => None,
                        }
                    }
                    Op::Call(_, args) if float => {
                        let (_, code) = self.int_k(*args.first()?)?;
                        let args: Vec<V> = args[1..].to_vec();
                        match (code, args.as_slice()) {
                            // Saturated (a NaN gives 0).
                            (7, [_]) => Some(0.0),
                            // Magnitude, fraction, cosine, sine (of a number).
                            (6, [x]) => self.bound(b, *x, depth),
                            (22 | 12 | 13, [x]) => self.bound(b, *x, depth).map(|_| 0.0),
                            // Rounding.
                            (26..=29, [x]) => held(self.bound(b, *x, depth)? + 1.0),
                            // 2^x of |x| <= 2^6: at most 2^64.
                            (21, [x]) => {
                                let e = self.bound(b, *x, depth)?;
                                (e <= 6.0).then(|| 2f32.powf(e.max(0.0)))
                            }
                            // Maximum, minimum of two numbers.
                            (35 | 36, [x, y]) => {
                                let (x, y) = (*x, *y);
                                match (self.bound(b, x, depth), self.bound(b, y, depth)) {
                                    (Some(p), Some(q)) => Some(p.max(q)),
                                    // The lowering's own clamp idiom (a constant on each side).
                                    _ => self.bounded(v, 12),
                                }
                            }
                            // Fused multiply-add.
                            (46, [x, y, z]) => {
                                let (x, y, z) = (*x, *y, *z);
                                held((self.bound(b, x, depth)? + self.bound(b, y, depth)?).max(self.bound(b, z, depth)?) + 1.0)
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
        .or_else(|| self.is_float(v).then(|| self.bounded(v, 12)).flatten())
    }
}
