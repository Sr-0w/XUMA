//! G2 PoC (lead 2026-12-08): an SMT solver (z3) refutes a lane meet the structure's BDD cannot.
//!
//! The BDD over [`Atom`]s treats each compare result as an independent variable; the program's
//! compares are correlated (the same values compared again, in another way, after another walk).
//! Here a meet (a conjunction of the structure's conditions) is written as an SMT-LIB formula
//! whose atoms are the compares that define them, over the SSA values they read, and handed to
//! z3. Only `unsat` refutes the meet; `sat`, `unknown`, a timeout or any failure keep it (a
//! refusal stays a refusal).
//!
//! What is modelled exactly (RDNA2 semantics, one lane):
//! * `v_cmp_*`/`v_cmpx_*` and `s_cmp_*` on 32-bit integers (signed and unsigned) and `v_cmp_*_f32`
//!   in IEEE single precision (ordered and unordered forms; NaN and signed zeros as IEEE). A float
//!   compare with a subnormal operand is a free boolean: the program's denormal mode is not
//!   modelled.
//! * integer moves, add, sub, and, or, xor, shifts, `v_bfe_u32`, `v_mul_lo_u32`,
//!   `v_mul_u32_u24` on 32-bit bitvectors, and `v_cndmask_b32` by the lane's bit of its mask (the
//!   structure's condition for that mask).
//!
//! Everything else is a free variable named by its SSA value: joins (so no loop is unrolled and
//! no proof is bounded by an iteration count), float arithmetic, cross-lane operations, operands
//! with modifiers, values past a depth limit. A free variable is any value, so the formula only
//! grows more satisfiable: sound. One name per SSA value keeps two reads of the same value equal,
//! the same assumption the BDD makes for its atoms.
//!
//! Results are cached on disk by the formula's hash (`%LOCALAPPDATA%/xuma/g2smt`, or
//! `XUMA_G2SMT_CACHE`), offline: `XUMA_G2_SMT=1` is for the store census, not the game.

use super::rayquery::{const_u32, read_op};
use super::{Fields, Inst, Operand};
use crate::ir::{Program, Value};
use crate::structure::{Atom, Bool, Structured};
use std::collections::HashMap;
use std::fmt::Write as _;

/// `XUMA_G2_SMT=1`: the census asks z3 about the meets the BDD keeps at observable reads.
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_G2_SMT").is_ok_and(|v| v == "1"))
}

/// Counters of the run (queries, cache hits, unsat, sat, unknown or failed).
pub(super) static STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

const DEPTH: u32 = 48;

struct Enc<'p> {
    p: &'p Program,
    st: &'p Structured,
    def: &'p HashMap<Value, (usize, usize)>,
    decls: Vec<String>,
    declared: std::collections::HashSet<String>,
    fresh: u32,
    /// Shared definitions: each BDD node, term and compare written once (`define-fun`).
    bools: HashMap<Bool, String>,
    terms: HashMap<Value, String>,
    compares: HashMap<Value, Option<String>>,
}

impl Enc<'_> {
    fn declare(&mut self, name: &str, sort: &str) -> String {
        if self.declared.insert(name.to_owned()) {
            self.decls.push(format!("(declare-fun {name} () {sort})"));
        }
        name.to_owned()
    }

    fn fresh_bool(&mut self) -> String {
        self.fresh += 1;
        let n = format!("f{}", self.fresh);
        self.declare(&n, "Bool")
    }

    fn free_bv(&mut self, v: Value) -> String {
        self.declare(&format!("v{}", v.0), "(_ BitVec 32)")
    }

    fn lit(k: u32) -> String {
        format!("#x{k:08x}")
    }

    /// An operand of `inst` as a 32-bit term.
    fn operand(&mut self, inst: &Inst, op: &Operand, depth: u32) -> String {
        if let Some(k) = const_u32(op) {
            return Self::lit(k);
        }
        match read_op(inst, op) {
            Some(v) => self.term(v, depth),
            None => {
                self.fresh += 1;
                let n = format!("u{}", self.fresh);
                self.declare(&n, "(_ BitVec 32)")
            }
        }
    }

    /// The 32-bit value `v` holds in this lane (a shared definition).
    fn term(&mut self, v: Value, depth: u32) -> String {
        if let Some(t) = self.terms.get(&v) {
            return t.clone();
        }
        let e = self.term_expr(v, depth);
        let name = format!("t{}", v.0);
        if e != name && !e.starts_with('v') {
            self.decls.push(format!("(define-fun {name} () (_ BitVec 32) {e})"));
            self.terms.insert(v, name.clone());
            return name;
        }
        self.terms.insert(v, e.clone());
        e
    }

    fn term_expr(&mut self, v: Value, depth: u32) -> String {
        if depth == 0 {
            return self.free_bv(v);
        }
        let Some(&(b, i)) = self.def.get(&v) else { return self.free_bv(v) };
        let p = self.p;
        let inst = &p.blocks[b].insts[i];
        // Only the instruction's primary 32-bit result (its first write).
        if inst.writes.first().map(|w| w.1) != Some(v) {
            return self.free_bv(v);
        }
        let n = inst.name();
        let srcs: Vec<Operand> = match &inst.fields {
            Fields::Valu(f) if f.sdwa.is_none() && f.dpp.is_none() && f.neg == 0 && f.abs == 0 && !f.clamp && f.omod == 0 && f.opsel == 0 => f.src.clone(),
            Fields::Sop { src, .. } => src.clone(),
            _ => return self.free_bv(v),
        };
        let o = |e: &mut Self, k: usize| srcs.get(k).map(|op| e.operand(inst, op, depth - 1));
        let r = match n {
            "v_mov_b32" | "s_mov_b32" => o(self, 0),
            "v_add_nc_u32" | "v_add_u32" | "s_add_u32" | "s_add_i32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvadd {a} {b})")),
            "v_sub_nc_u32" | "v_sub_u32" | "s_sub_u32" | "s_sub_i32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvsub {a} {b})")),
            "v_subrev_nc_u32" | "v_subrev_u32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvsub {b} {a})")),
            "v_and_b32" | "s_and_b32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvand {a} {b})")),
            "v_or_b32" | "s_or_b32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvor {a} {b})")),
            "v_xor_b32" | "s_xor_b32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvxor {a} {b})")),
            "v_lshlrev_b32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvshl {b} (bvand {a} #x0000001f))")),
            "v_lshrrev_b32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvlshr {b} (bvand {a} #x0000001f))")),
            "v_ashrrev_i32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvashr {b} (bvand {a} #x0000001f))")),
            "s_lshl_b32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvshl {a} (bvand {b} #x0000001f))")),
            "s_lshr_b32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvlshr {a} (bvand {b} #x0000001f))")),
            "v_mul_lo_u32" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvmul {a} {b})")),
            "v_mul_u32_u24" => o(self, 0).zip(o(self, 1)).map(|(a, b)| format!("(bvmul (bvand {a} #x00ffffff) (bvand {b} #x00ffffff))")),
            "v_bfe_u32" => {
                let (a, off, w) = (o(self, 0), o(self, 1), o(self, 2));
                match (a, off, w) {
                    (Some(a), Some(off), Some(w)) => {
                        Some(format!("(bvand (bvlshr {a} (bvand {off} #x0000001f)) (bvsub (bvshl #x00000001 (bvand {w} #x0000001f)) #x00000001))"))
                    }
                    _ => None,
                }
            }
            "v_cndmask_b32" => {
                // src2 (or VCC): the lane's bit of that mask.
                let mask = match srcs.get(2) {
                    Some(op) => read_op(inst, op),
                    None => inst.reads.iter().find(|r| matches!(r.0, crate::ir::Reg::S(106))).map(|r| r.1),
                };
                let bit = mask.and_then(|m| self.st.masks.get(&m).copied());
                match (bit, o(self, 0), o(self, 1)) {
                    (Some(bit), Some(a), Some(b)) => {
                        let c = self.bool_of(bit, depth - 1);
                        Some(format!("(ite {c} {b} {a})"))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        r.unwrap_or_else(|| self.free_bv(v))
    }

    /// The condition `b` (a BDD node) as a formula.
    fn bool_of(&mut self, b: Bool, depth: u32) -> String {
        if b == Bool::TRUE {
            return "true".into();
        }
        if b == Bool::FALSE {
            return "false".into();
        }
        if let Some(n) = self.bools.get(&b) {
            return n.clone();
        }
        let Some((atom, lo, hi)) = self.st.bools.node(b) else { return self.fresh_bool() };
        let a = self.atom(atom, depth);
        let (l, h) = (self.bool_of(lo, depth), self.bool_of(hi, depth));
        let name = format!("b{}", self.bools.len());
        self.decls.push(format!("(define-fun {name} () Bool (ite {a} {h} {l}))"));
        self.bools.insert(b, name.clone());
        name
    }

    /// An atom: the compare that defines it, or a named free boolean.
    fn atom(&mut self, atom: Atom, depth: u32) -> String {
        let named = |e: &mut Self, tag: &str, v: Value| e.declare(&format!("{tag}{}", v.0), "Bool");
        match atom {
            Atom::Lane(v) | Atom::Uniform(v) => self.compare(v, depth).unwrap_or_else(|| named(self, "a", v)),
            Atom::Phi(v) => named(self, "p", v),
            Atom::Quad(v) => named(self, "q", v),
            Atom::Opaque(v) => named(self, "o", v),
            Atom::Constant(_) => self.fresh_bool(),
        }
    }

    /// The compare defining lane bit (or SCC) `v`, when it is one this models (shared).
    fn compare(&mut self, v: Value, depth: u32) -> Option<String> {
        if let Some(c) = self.compares.get(&v) {
            return c.clone();
        }
        let r = self.compare_expr(v, depth).map(|e| {
            let name = format!("c{}", v.0);
            self.decls.push(format!("(define-fun {name} () Bool {e})"));
            name
        });
        self.compares.insert(v, r.clone());
        r
    }

    fn compare_expr(&mut self, v: Value, depth: u32) -> Option<String> {
        let &(b, i) = self.def.get(&v)?;
        let inst = &self.p.blocks[b].insts[i];
        let n = inst.name();
        let rest = n.strip_prefix("v_cmpx_").or_else(|| n.strip_prefix("v_cmp_")).or_else(|| n.strip_prefix("s_cmp_"))?;
        let (kind, ty) = rest.split_once('_')?;
        let srcs: Vec<Operand> = match &inst.fields {
            Fields::Valu(f) if f.sdwa.is_none() && f.dpp.is_none() && f.neg == 0 && f.abs == 0 && f.opsel == 0 => f.src.clone(),
            Fields::Sop { src, .. } => src.clone(),
            _ => return None,
        };
        let (a, c) = (self.operand(inst, srcs.first()?, depth.saturating_sub(1)), self.operand(inst, srcs.get(1)?, depth.saturating_sub(1)));
        Some(match ty {
            "u32" | "i32" => {
                let s = ty == "i32";
                match kind {
                    "eq" => format!("(= {a} {c})"),
                    "ne" | "lg" => format!("(not (= {a} {c}))"),
                    "lt" => format!("({} {a} {c})", if s { "bvslt" } else { "bvult" }),
                    "le" => format!("({} {a} {c})", if s { "bvsle" } else { "bvule" }),
                    "gt" => format!("({} {a} {c})", if s { "bvsgt" } else { "bvugt" }),
                    "ge" => format!("({} {a} {c})", if s { "bvsge" } else { "bvuge" }),
                    _ => return None,
                }
            }
            "f32" => {
                let (fa, fc) = (format!("((_ to_fp 8 24) {a})"), format!("((_ to_fp 8 24) {c})"));
                let either_nan = format!("(or (fp.isNaN {fa}) (fp.isNaN {fc}))");
                let real = match kind {
                    "eq" => format!("(fp.eq {fa} {fc})"),
                    "lt" => format!("(fp.lt {fa} {fc})"),
                    "le" => format!("(fp.leq {fa} {fc})"),
                    "gt" => format!("(fp.gt {fa} {fc})"),
                    "ge" => format!("(fp.geq {fa} {fc})"),
                    "lg" => format!("(and (not {either_nan}) (not (fp.eq {fa} {fc})))"),
                    "o" => format!("(not {either_nan})"),
                    "u" => either_nan.clone(),
                    "neq" => format!("(not (fp.eq {fa} {fc}))"),
                    "nlt" => format!("(not (fp.lt {fa} {fc}))"),
                    "nle" => format!("(not (fp.leq {fa} {fc}))"),
                    "ngt" => format!("(not (fp.gt {fa} {fc}))"),
                    "nge" => format!("(not (fp.geq {fa} {fc}))"),
                    "nlg" => format!("(or {either_nan} (fp.eq {fa} {fc}))"),
                    _ => return None,
                };
                // The denormal mode is not modelled: with a subnormal operand, any outcome.
                let f = self.fresh_bool();
                format!("(ite (or (fp.isSubnormal {fa}) (fp.isSubnormal {fc})) {f} {real})")
            }
            _ => return None,
        })
    }
}

/// The definition site of every value of `p` (cached per program).
fn defs(p: &Program) -> std::rc::Rc<HashMap<Value, (usize, usize)>> {
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(usize, std::rc::Rc<HashMap<Value, (usize, usize)>>)>> = const { std::cell::RefCell::new(None) };
    }
    let key = p as *const Program as usize ^ p.blocks.len();
    CACHE.with(|c| {
        if let Some((k, m)) = c.borrow().as_ref()
            && *k == key
        {
            return m.clone();
        }
        let mut m = HashMap::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            for (i, inst) in blk.insts.iter().enumerate() {
                for w in &inst.writes {
                    m.insert(w.1, (b, i));
                }
            }
        }
        let m = std::rc::Rc::new(m);
        *c.borrow_mut() = Some((key, m.clone()));
        m
    })
}

/// Whether z3 proves the conjunction `all` empty (unsat). Any other answer: false.
pub(super) fn refutes(p: &Program, st: &Structured, all: &[(Bool, bool)]) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let def = defs(p);
    let mut e = Enc { p, st, def: &def, decls: Vec::new(), declared: Default::default(), fresh: 0, bools: HashMap::new(), terms: HashMap::new(), compares: HashMap::new() };
    let mut body = String::new();
    for &(b, h) in all {
        let f = e.bool_of(b, DEPTH);
        let _ = writeln!(body, "(assert {})", if h { f } else { format!("(not {f})") });
    }
    let text = format!("{}\n{}(check-sat)\n", e.decls.join("\n"), body);
    STATS[0].fetch_add(1, Relaxed);
    let key = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        text.hash(&mut h);
        format!("{:016x}-{}", h.finish(), text.len())
    };
    let dir = std::env::var_os("XUMA_G2SMT_CACHE").map(std::path::PathBuf::from).or_else(|| std::env::var_os("LOCALAPPDATA").map(|d| std::path::PathBuf::from(d).join("xuma").join("g2smt")));
    let cached = dir.as_ref().and_then(|d| std::fs::read_to_string(d.join(&key)).ok());
    let answer = match cached {
        Some(a) => {
            STATS[1].fetch_add(1, Relaxed);
            a
        }
        None => {
            let z3 = std::env::var("XUMA_Z3").unwrap_or_else(|_| std::env::var("APPDATA").map(|a| format!("{a}/Python/bin/z3.exe")).unwrap_or_else(|_| "z3".into()));
            let out = std::process::Command::new(z3)
                .args(["-in", "-smt2", "-T:5"])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .spawn()
                .and_then(|mut c| {
                    use std::io::Write;
                    c.stdin.take().expect("piped").write_all(text.as_bytes())?;
                    c.wait_with_output()
                });
            let a = out.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned()).unwrap_or_else(|_| "error".into());
            if let Some(d) = &dir
                && matches!(a.as_str(), "sat" | "unsat" | "unknown")
            {
                let _ = std::fs::create_dir_all(d);
                let _ = std::fs::write(d.join(&key), &a);
            }
            a
        }
    };
    let unsat = answer == "unsat";
    STATS[if unsat { 2 } else if answer == "sat" { 3 } else { 4 }].fetch_add(1, Relaxed);
    if let Some(d) = std::env::var_os("XUMA_G2SMT_DUMP") {
        eprintln!("HWRT-SMT {answer} ({} asserts, {} decls) {key}", all.len(), e.decls.len());
        let _ = std::fs::create_dir_all(&d);
        let _ = std::fs::write(std::path::Path::new(&d).join(format!("{key}.smt2")), &text);
    }
    unsat
}
