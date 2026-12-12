//! Hardware DXR 1.1 `RayQuery` lifting for GFX10 BVH traversal loops
//! (`XUMA_HW_RT=1`).
//!
//! Console ray-tracing compute shaders expand HLSL `RayQuery::TraceRayInline` /
//! `Proceed` into explicit BVH traversal loops built around
//! `image_bvh64_intersect_ray` (Template A: per-lane stack traversal) or
//! `image_bvh_intersect_ray` (Template B: wave-shared TLAS + per-lane BLAS).
//!
//! When `XUMA_HW_RT=1` is active, this module recognizes those traversal
//! loops before lowering, extracts each query's TLAS table binding, ray
//! parameters (`Origin`, `Direction`, `TMin`, `TMax`), `InstanceMask`,
//! `RAY_FLAG_*`, optional inlined non-opaque candidate callback subgraph, and
//! all candidate/committed attribute loads, and replaces the software traversal
//! loop with native SM 6.6 DXIL `RayQuery` instructions executed on the host
//! GPU's RT cores.
//!
//! Any query whose pattern cannot be verified completely (every live-out value
//! and every post-loop BVH memory load accounted for) is left untouched so it
//! safely falls back to the software `intersect.rs` lowering.
//!
//! Ported from Leslie-d-a/VIctory-NVIDIA-HWRT 570a7f7c (hwrt branch 7fdb87fa);
//! original by dakisback2/VIctory-Nvidia-Linux 85b0b11b (GPL-3.0). Adapted to
//! this tree's lowering; their tests (which read the title's shader cache) are
//! left out, ours are synthetic (`rayquery_tests.rs`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::super::shader::{SLOT_TLAS_BASE, SLOT_TLAS_MAX, rq_op};
use super::super::bitcode::Attr;
use super::{Bin, Fields, Inst, Lower, Operand, Parts, Reg, Site, Stop, Term, V, Val, Why, pred};
use crate::ir::{EXEC, Program, Value};
use crate::native::{HwStage, RootType};
use crate::structure::{Atom, Bool, LaneExit};

/// Whether the runtime binds structures read from `ResourceDescriptorHeap[]`: yes, through the
/// host's top-level table (`TLAS_KEYS` in shader.rs, set 0 binding 7 in vkback layout.rs).
const HEAP_TLAS_BOUND: bool = true;

/// DXR `RAY_FLAG_*` bit definitions (matches HLSL / D3D12).
pub(super) mod ray_flag {
    pub const NONE: u32 = 0x00;
    pub const FORCE_OPAQUE: u32 = 0x01;
    pub const FORCE_NON_OPAQUE: u32 = 0x02;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    pub const CULL_OPAQUE: u32 = 0x40;
    pub const CULL_NON_OPAQUE: u32 = 0x80;
}

/// Whether diagnostic lifting logs are enabled (`XUMA_HW_RT_WHY=1`).
pub(super) fn why_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env_var_os("XUMA_HW_RT_WHY").is_some_and(|v| v != "0"))
}

/// Ray TMin operand.
#[derive(Debug, Clone, Copy)]
pub(super) enum TMin {
    Zero,
    /// A constant the program compares with (its bits): the query's TMin written as a literal.
    Const(u32),
    Value(Value),
}

/// Instance inclusion mask operand (low 8 bits).
#[derive(Debug, Clone, Copy)]
pub(super) enum InstanceMask {
    Const(u8),
    /// Dynamic mask already in bits 7:0.
    Value(Value),
    /// Dynamic mask shifted into bits 31:24 (`val >> 24`).
    ValueShr24(Value),
}

/// Where the query's TLAS handle comes from.
#[derive(Debug, Clone, Copy)]
pub(super) enum TlasSource {
    /// Fixed entry in a descriptor table `(table_root_slot, table_dword)`,
    /// bound via a direct root `RaytracingAccelerationStructure` SRV at `tlas_slot`.
    RootTable {
        tlas_slot: u8,
    },
    /// Dynamic descriptor in `ResourceDescriptorHeap[]` at byte offset `byte_off`
    /// (`index = (byte_off + const_off) >> 5`).
    Heap {
        const_off: u32,
        dynamic: Option<Value>,
    },
}

/// How an `Atom::Lane(v)` defined inside the skipped BVH traversal before a
/// non-opaque candidate callback is materialized inside the callback.
#[derive(Debug, Clone, Copy)]
pub(super) enum PreboundLane {
    Const(bool),
    CandFrontFace,
}

/// How a lifted query's live-out SSA value is materialized after `Proceed()`.
#[derive(Debug, Clone, Copy)]
pub(super) enum LiveOutKind {
    CommittedRayT,
    CommittedHitSentinel,
    CommittedBaryU,
    CommittedBaryV,
    CommittedFrontFace,
    IterOverflowZero,
    /// Provably dead outside the loop (only referenced by non-pruned dead SSA PHIs).
    DeadZero,
    /// Index into `Query::accumulators`.
    Accumulator(usize),
    /// A register the walk spills its scalar state into ([`spill_entry`]): its value from before
    /// the walk, in every lane (lead 2026-12-08: the walk's stack state is not reproduced;
    /// XUMA_RT_PARITY counts the lanes where the walk left something else).
    SpillEntry(Value),
}

/// A user-level loop-carried accumulator updated inside a non-opaque candidate
/// callback (e.g. closest translucent/water/front-face distance).
#[derive(Debug, Clone)]
pub(super) struct Accumulator {
    /// Header PHI value in `H`.
    pub header_phi: Value,
    /// All in-loop copies/PHIs of `header_phi` (outside callback) that should
    /// resolve to the `proceed_hdr` PHI inside the callback.
    pub in_loop_vals: Vec<Value>,
    /// Value flowing out of the callback into `tri_commit_merge` / back-edge.
    pub next_val: Value,
    /// Additional SSA values inside `L` (e.g. post-`tri_commit_merge` copies)
    /// that resolve to this accumulator outside `L`.
    pub out_vals: Vec<Value>,
}

/// An inlined non-opaque candidate callback subgraph inside a lifted BVH loop.
#[derive(Debug, Clone)]
pub(super) struct Callback {
    /// Whether the callback is a separate multi-block CFG starting at
    /// `blocks[0]` and merging at `merge_block`, or an inline guarded slice
    /// `(inline_block, start_inst..end_inst)` inside a single block.
    pub kind: CallbackKind,
    /// SSA value of `v_t` (candidate ray T) read inside the callback.
    pub cand_t: Value,
    /// SSA value of `v_inv_d = rcp(denom)` (if read inside the callback).
    pub cand_inv_d: Option<Value>,
    /// SSA values of candidate barycentrics `u` and `v` (if computed before callback).
    pub cand_u: Option<Value>,
    pub cand_v: Option<Value>,
    /// SSA value of candidate front face `0xfe`/`0xff` (if computed before callback).
    pub cand_ff: Option<Value>,
    /// SSA values of `cur_tri`, `cur_inst`, `v_flags` read inside the callback.
    pub cand_tris: Vec<Value>,
    pub cand_insts: Vec<Value>,
    pub cand_flags: Vec<Value>,
    /// SSA value of `v_tmax_old` (current committed T) read inside the callback.
    pub committed_t_old: Value,
    /// SSA values of previous committed hit state read inside the callback.
    pub committed_tri_old: Option<Value>,
    pub committed_inst_old: Option<Value>,
    /// The walk's starting values of those (what they hold before any commit): the query gives
    /// them as `hit ? ((miss & !7) ^ 8) | 16 : miss` (C10; set when the query is made).
    pub committed_tri_miss: Option<Value>,
    pub committed_inst_miss: Option<Value>,
    pub committed_u_old: Option<Value>,
    pub committed_v_old: Option<Value>,
    pub committed_ff_old: Option<Value>,
    /// Instruction inside the callback that conditionally selects `v_t` vs
    /// `v_tmax_old` (or `cur_tri` vs `hit_tri_old`) to decide commit!
    pub commit_decision: CommitDecision,
    /// Whether committing a non-opaque hit also aborts traversal (`v_state = 0`).
    pub abort_on_commit: bool,
    /// `Atom::Lane(v)` values defined in `L \ callback` that must be pre-bound
    /// so guards/branches/masks inside the callback don't refer to skipped
    /// traversal blocks.
    pub prebound_lanes: Vec<(Value, PreboundLane)>,
    /// `Atom::Phi(id)` mask-PHI values defined in `L \ callback` that must be
    /// pre-bound to `true` inside the callback.
    pub prebound_mask_phis: Vec<Value>,
    /// Implicit old-dst VGPR reads on guarded instructions inside the callback
    /// whose defining sites are in `L \ callback` (bound to 0 so `Lower::write`
    /// never sees a missing value).
    pub dead_old_dsts: Vec<Value>,
    /// Read-only in-loop PHIs/copies (e.g. Template B `inner_header` PHIs)
    /// explicitly read inside the callback, mapped to the `outer_header` PHI or
    /// pre-loop value they carry into the callback.
    pub forwarded_in_loop_vals: Vec<(Value, Value)>,
    /// The lane bits and mask joins bound without a proof (pragmatic mode), with their reasons.
    pub heuristic: Vec<String>,
}

#[derive(Debug, Clone)]
pub(super) enum CallbackKind {
    /// Separate blocks in RPO order, ending by branching to `merge_block`.
    Blocks {
        blocks: Vec<usize>,
        merge_block: usize,
    },
    /// Straight-line predicated instructions in a single IR block.
    Inline {
        block: usize,
        start: usize,
        end: usize,
    },
}

/// How the candidate callback decides whether to commit the candidate triangle.
#[derive(Debug, Clone, Copy)]
pub(super) enum CommitDecision {
    /// Always commit (`Proceed` body unconditionally commits).
    Always,
    /// Never commit (side-effect-only callback).
    Never,
    /// Commit when lane mask `mask_val` is `true` (if `!invert`) or `false` (if `invert`).
    Mask { mask_val: Value, invert: bool },
}

/// Which `RayQuery` handle(s) back an attribute load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AttrSource {
    /// Single lifted query index in `Plan::query_list`.
    Single(usize),
    /// Cross-query merge index in `Plan::merged_queries` (e.g. Near + Far TLAS
    /// queries converging at a shared post-loop attribute block).
    Merged(usize),
}

/// A `global_load_dword*` replaced by a DXIL `RayQuery` attribute intrinsic.
#[derive(Debug, Clone, Copy)]
pub(super) struct AttrLoad {
    /// Query or cross-query merge backing this attribute load.
    pub source: AttrSource,
    /// Whether this load reads a candidate attribute (inside callback) or committed attribute.
    pub candidate: bool,
    pub kind: AttrKind,
}

/// A CFG merge block joining the committed hit outputs of 2+ lifted queries
/// (e.g. Near TLAS hit vs Far TLAS fallback hit).
#[derive(Debug, Clone)]
pub(super) struct MergedQuery {
    /// IR block where the queries' committed hit state merges.
    pub merge_block: usize,
    /// Sorted, deduplicated indices into `Plan::query_list`.
    pub queries: Vec<usize>,
    /// For each predecessor slot `n` of `p.blocks[merge_block].preds`:
    /// `Some(qidx)` if that edge carries hits from `qidx`, or `None` for a miss/unreachable edge.
    /// Empty when the query is chosen by value ([`Self::by_value`]).
    pub pred_query: Vec<Option<usize>>,
    /// The query chosen by the merged committed instance pointer's value: the pointer (a phi of
    /// the merge block) and each query's hit marker ([`hit_marker`]); none of them: no query.
    /// For joins of joins, where no edge brings one query alone.
    pub by_value: Option<(Value, Vec<(usize, u32)>)>,
}

/// The committed node pointer the lift gives query `qidx` for a hit, from the walk's starting
/// value `start`: `(((start & !7) ^ 8) | 16) ^ ((qidx + 1) << 16)`. A triangle node's type (low
/// bits 0), never the walk's starting value (bit 3 differs, or bit 4 where the start has it
/// clear), never 0 nor gpurt's `INVALID_NODE`; the query's tag in bits 16 and up makes two
/// queries' markers differ from the same start, so a pointer merged from several walks tells
/// by its value which walk hit (`MergedQuery::by_value`). One definition, folded here for a
/// constant start, emitted by `Lower::hit_pointer`.
pub(in crate::emit) fn hit_marker(start: u32, qidx: usize) -> u32 {
    (((start & !7) ^ 8) | 16) ^ marker_tag(qidx)
}

/// Query `qidx`'s tag in its hit markers.
fn marker_tag(qidx: usize) -> u32 {
    (qidx as u32 + 1) << 16
}

/// The dwords a `global_load_dword*` reads.
fn load_words(op: &str) -> Option<u32> {
    Some(match op {
        "global_load_dword" => 1,
        "global_load_dwordx2" => 2,
        "global_load_dwordx3" => 3,
        "global_load_dwordx4" => 4,
        _ => return None,
    })
}

/// The compression parameters of an instance whose structure is neither scaled, translated nor
/// rotated: the unscaled exponents, no flag bits (the console's `XDXR_UNSCALED_PACKED_EXPONENTS`).
pub(super) const UNTRANSFORMED_INSTANCE: u32 = 0x007F_7F7F;

/// The world-to-object matrix element (row, column) of each word of the instance node's three
/// uint4 at offsets 64, 80, 96: the console's instance layout keeps the translation first (its
/// traversal header's `XdxrMatrix_UnpackInstanceWorldToObject`).
pub(super) const WORLD_TO_OBJ_PACKED: [[(u8, u8); 4]; 3] = [
    [(0, 3), (1, 3), (2, 3), (0, 0)],
    [(0, 1), (0, 2), (1, 0), (1, 1)],
    [(1, 2), (2, 0), (2, 1), (2, 2)],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AttrKind {
    InstanceId,
    InstanceContribution,
    InstanceIndex,
    GeometryIndexShl8,
    PrimitiveIndex,
    ObjToWorldRow(u8),
    /// `count` words from word `first` of the instance node's object-to-world transform (node
    /// bytes 0-47, three rows of four), read in any width.
    ObjToWorldWords(u8, u8),
    /// `count` words from word `first` of the instance node's world-to-object transform (node
    /// bytes 64-111), in the console's packed order ([`WORLD_TO_OBJ_PACKED`]).
    WorldToObjPacked(u8, u8),
    /// The instance node's compression parameters (offset 120), given as "not transformed": the
    /// host's world-to-object matrix is already in object space, so none of the console's
    /// corrections (scale, translation to the bounds' centre, rotation) applies.
    UntransformedInstance,
    /// `n` words of a bottom level's scene bounds (header bytes 16-39), which the console's code
    /// reads only for a translated instance: proven never to run once the instance's compression
    /// parameters are [`UNTRANSFORMED_INSTANCE`] (`finalize_candidate`); zeros.
    UnreadBounds(u8),
    /// The committed (or candidate) triangle's vertex 0, 1 or 2 in the structure's index order,
    /// object space (position fetch; the role proven by `rq_vertices::vertex_roles`).
    TriVertex(u8),
    /// The structure's quantisation header, given as "not quantised" (`rq_vertices::header_unread`).
    UnquantisedHeader,
}

/// What a lifted query reads ([`Lower::rq_inputs`]).
pub(super) struct RqInputs {
    pub tlas: V,
    /// A heap structure's entry in the host's top-level table (0: the host has none for its
    /// address, the empty structure).
    pub entry: Option<V>,
    pub origin: [V; 3],
    pub dir: [V; 3],
    pub tmin: V,
    pub tmax: V,
    pub tmax_i32: V,
    pub instance_mask: V,
}

/// One lifted BVH traversal loop.
#[derive(Debug, Clone)]
pub(super) struct Query {
    /// The substitutions lifted without a proof (pragmatic mode), with their reasons: empty for
    /// a proven query.
    pub heuristic: Vec<String>,
    /// Loop header IR block `H`.
    pub header: usize,
    /// Loop latch IR block `T` (unique predecessor of `exit` inside the loop
    /// whose `tail` is wired to `done_blk`/`merge_blk`).
    pub latch: usize,
    /// Single exit IR block `E` outside the loop.
    pub exit: usize,
    /// All IR blocks belonging to the natural loop (including `header` and `latch`).
    pub loop_blocks: HashSet<usize>,
    /// Predecessors of `header` outside `loop_blocks`.
    pub entry_preds: Vec<usize>,
    /// Where the TLAS acceleration structure handle comes from.
    pub tlas: TlasSource,
    /// Ray input values (either `header` PHIs or loop-invariant values defined before `H`).
    pub origin_vals: [Value; 3],
    pub dir_vals: [Value; 3],
    pub tmax_val: Value,
    /// Optional per-lane active mask (Template B wave-shared loops: lanes with 0 bit
    /// skip `TraceRayInline` and preserve their pre-loop initial values).
    pub active_mask: Option<Value>,
    /// Initial `TMin`.
    pub tmin: TMin,
    /// `InstanceMask`.
    pub instance_mask: InstanceMask,
    /// Constant `RAY_FLAG_*` bits passed to `allocateRayQuery`.
    pub const_ray_flags: u32,
    /// Optional dynamic `RAY_FLAG_*` value passed to `TraceRayInline`.
    pub dyn_ray_flags: Option<Value>,
    /// Optional non-opaque candidate callback subgraph.
    pub callback: Option<Callback>,
    /// User loop-carried accumulators updated inside `callback`.
    pub accumulators: Vec<Accumulator>,
    /// Every SSA value defined inside `loop_blocks` that is used outside
    /// `loop_blocks` (in `exit` PHIs or later instructions), mapped to how it
    /// is materialized from the `RayQuery`, plus its optional pre-loop initial
    /// value (`header_phi`) preserved for inactive lanes when `active_mask` is set.
    pub live_outs: Vec<(Value, LiveOutKind, Option<Value>)>,
}

/// Complete lifting plan computed before `Lower::new` / `Lower::run`.
#[derive(Default)]
pub(super) struct Plan {
    /// All lifted queries in program order.
    pub query_list: Vec<Query>,
    /// Lookup by loop header block `H` -> index into `query_list`.
    pub by_header: HashMap<usize, usize>,
    /// All blocks in `L \ {H}` for every lifted query (skipped by `Lower::run`
    /// and excluded from wave64/LDS analysis; callback blocks are lowered
    /// explicitly inside `emit_ray_query`).
    pub skipped_blocks: HashSet<usize>,
    /// Blocks inside lifted queries that are actually lowered (callback blocks)
    /// — NOT skipped from wave64/LDS analysis!
    pub callback_blocks: HashSet<usize>,
    /// Instructions outside `skipped_blocks` that become dead once the BVH
    /// loops are lifted (TLAS+48 root load -> 0 or 1, pre-loop stack init
    /// `ds_write_b32`/`v_writelane_b32`/`v_mbcnt` -> 0, dead `[instance + 60]`
    /// BLAS base loads -> 0).
    pub dead_sites: HashMap<Site, u32>,
    /// `global_load_dword*` sites (in callbacks or post-loop) replaced with
    /// DXIL `RayQuery` attribute getters.
    pub attr_loads: HashMap<Site, AttrLoad>,
    /// Cross-query post-loop merge blocks whose committed attributes are
    /// dispatched dynamically by a merge-block selector PHI.
    pub merged_queries: Vec<MergedQuery>,
    /// Lookup by IR merge block -> indices into `merged_queries`.
    pub merged_by_block: HashMap<usize, Vec<usize>>,
    /// The sites the cross-query merges replace (their attribute loads and dead sites).
    pub merged_sites: HashSet<Site>,
    /// Unique `(tlas_slot, table_root_slot, table_dword)` bindings to declare.
    pub tlas_bindings: Vec<(u8, u8, u32)>,
    /// Traversal loops found (`bvh64` sites, `bvh32` outer loops and lone
    /// sites) and lifted, for the counters ([`super::super::RayQueries`]).
    pub found: [u16; 2],
    pub lifted: [u16; 2],
    /// Why the first loop left in software was.
    pub first_skip: Option<String>,
    /// Cross-query merges resting on a heuristic (pragmatic mode): the merge block and why.
    pub merge_heuristic: Vec<(usize, String)>,
}

/// Why a program whose lifted form the lowering refused keeps its software
/// walk: the lowering's reason, short.
pub(super) fn lowering_refused(e: &crate::ShaderError) -> String {
    let mut s = format!("lowering: {e}");
    s.truncate(96);
    s
}

impl Plan {
    pub(super) fn is_active(&self) -> bool {
        !self.query_list.is_empty()
    }

    /// The counters of this plan.
    pub(super) fn counts(&self) -> super::super::RayQueries {
        super::super::RayQueries {
            tlas_srvs: Vec::new(),
            found: self.found,
            lifted: self.lifted,
            heuristic: u16::try_from(self.query_list.iter().filter(|q| !q.heuristic.is_empty()).count()).unwrap_or(u16::MAX),
            why: self.first_skip.clone(),
            heuristics: self
                .query_list
                .iter()
                .enumerate()
                .flat_map(|(i, q)| q.heuristic.iter().map(move |h| format!("Q{i} B{}: {h}", q.header)))
                .chain(self.merge_heuristic.iter().filter(|(b, _)| self.merged_by_block.contains_key(b)).map(|(b, h)| format!("merge B{b}: {h}")))
                .collect(),
            merge_heuristic: u16::try_from(self.merged_by_block.keys().filter(|b| self.merge_heuristic.iter().any(|(m, _)| m == *b)).count()).unwrap_or(u16::MAX),
        }
    }

    fn skipped(&mut self, tag: &str, reason: &str) {
        if self.first_skip.is_none() {
            let mut s = format!("{tag}: {reason}");
            s.truncate(96);
            self.first_skip = Some(s);
        }
    }

    /// Whether an instruction at `(b, i)` is completely eliminated (either in
    /// a non-callback skipped loop block, or in `dead_sites`, or a replaced
    /// `attr_load`). Used by `Lower::new` so lifted software BVH loops don't
    /// poison wave64/LDS/barrier detection.
    pub(super) fn is_eliminated(&self, b: usize, i: usize) -> bool {
        if self.dead_sites.contains_key(&(b, i)) || self.attr_loads.contains_key(&(b, i)) {
            return true;
        }
        if self.by_header.contains_key(&b) {
            return true;
        }
        self.skipped_blocks.contains(&b) && !self.callback_blocks.contains(&b)
    }
}

// ---------------------------------------------------------------------------
// SSA & IR Analysis Helpers
// ---------------------------------------------------------------------------

pub(super) struct IrIndex<'a> {
    p: &'a Program,
    /// Defining instruction `(block, inst_idx)` for non-PHI SSA values.
    pub(super) def_inst: HashMap<Value, Site>,
    /// Defining PHI `(block, phi_idx)` for PHI SSA values.
    pub(super) def_phi: HashMap<Value, (usize, usize)>,
    /// Block defining each value (inst or PHI).
    def_block: HashMap<Value, usize>,
    /// All instruction uses `(block, inst_idx)` of each SSA value.
    inst_uses: HashMap<Value, Vec<Site>>,
    /// All PHI uses `(block, phi_idx)` of each SSA value.
    phi_uses: HashMap<Value, Vec<(usize, usize)>>,
    rpo: Vec<usize>,
    idom: Vec<usize>,
}

impl<'a> IrIndex<'a> {
    pub(super) fn build(p: &'a Program) -> Self {
        let mut def_inst = HashMap::new();
        let mut def_phi = HashMap::new();
        let mut def_block = HashMap::new();
        let mut inst_uses: HashMap<Value, Vec<Site>> = HashMap::new();
        let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (pi, phi) in block.phis.iter().enumerate() {
                def_phi.insert(phi.value, (b, pi));
                def_block.insert(phi.value, b);
                for &arg in &phi.args {
                    phi_uses.entry(arg).or_default().push((b, pi));
                }
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                for &(_, w) in &inst.writes {
                    def_inst.insert(w, (b, ii));
                    def_block.insert(w, b);
                }
                for &(_, r) in &inst.reads {
                    inst_uses.entry(r).or_default().push((b, ii));
                }
            }
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (idx, &b) in order.iter().enumerate() {
            rpo[b] = idx;
        }
        let idom = crate::ir::idoms(&p.blocks, &order, &rpo);
        Self {
            p,
            def_inst,
            def_phi,
            def_block,
            inst_uses,
            phi_uses,
            rpo,
            idom,
        }
    }

    pub(super) fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.rpo.get(a).copied().unwrap_or(usize::MAX) == usize::MAX
            || self.rpo.get(b).copied().unwrap_or(usize::MAX) == usize::MAX
        {
            return false;
        }
        while b != a {
            let next = self.idom[b];
            if next == b || next == usize::MAX {
                return false;
            }
            b = next;
        }
        true
    }

    pub(super) fn inst(&self, site: Site) -> &'a Inst {
        &self.p.blocks[site.0].insts[site.1]
    }

    /// Computes the natural loop for header `h` (union of all back-edges `u -> h`
    /// where `h` dominates `u`).
    fn natural_loop(&self, h: usize) -> Option<HashSet<usize>> {
        let mut back_edges = Vec::new();
        for &pred in &self.p.blocks[h].preds {
            if self.dominates(h, pred) {
                back_edges.push(pred);
            }
        }
        if back_edges.is_empty() {
            return None;
        }
        let mut body = HashSet::new();
        body.insert(h);
        let mut work = Vec::new();
        for u in back_edges {
            if body.insert(u) {
                work.push(u);
            }
        }
        while let Some(b) = work.pop() {
            for &pred in &self.p.blocks[b].preds {
                if body.insert(pred) {
                    work.push(pred);
                }
            }
        }
        Some(body)
    }

    /// Finds the innermost natural loop containing `target_block`.
    fn innermost_loop_containing(&self, target_block: usize) -> Option<(usize, HashSet<usize>)> {
        let mut best: Option<(usize, HashSet<usize>)> = None;
        for h in 0..self.p.blocks.len() {
            if !self.dominates(h, target_block) {
                continue;
            }
            if let Some(body) = self.natural_loop(h)
                && body.contains(&target_block)
            {
                let better = best
                    .as_ref()
                    .is_none_or(|(_, prev)| body.len() < prev.len());
                if better {
                    best = Some((h, body));
                }
            }
        }
        best
    }

    /// Follows plain `v_mov_b32` / `s_mov_b32` copies backward (up to 16 hops).
    fn strip_mov(&self, mut v: Value) -> Value {
        for _ in 0..16 {
            let Some(&site) = self.def_inst.get(&v) else {
                break;
            };
            let inst = self.inst(site);
            let next = match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                    read_op(inst, &val.src[0])
                }
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                    read_op(inst, &src[0])
                }
                _ => None,
            };
            match next {
                Some(n) if n != v => v = n,
                _ => break,
            }
        }
        v
    }

    /// Resolves a value to a constant `u32` if defined by a move or bit-reverse
    /// of an inline constant or literal.
    fn const_val(&self, v: Value) -> Option<u32> {
        let v = self.strip_mov(v);
        let site = *self.def_inst.get(&v)?;
        let inst = self.inst(site);
        match (inst.name(), &inst.fields) {
            ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => const_u32(&val.src[0]),
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => const_u32(&src[0]),
            ("s_movk_i32", Fields::Sop { imm: Some(imm), .. }) => Some((*imm as i16 as i32) as u32),
            ("s_brev_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                const_u32(&src[0]).map(u32::reverse_bits)
            }
            _ => None,
        }
    }

    /// Traces a value inside `loop_blocks` back to a `Phi` in `header` (following
    /// `v_mov_b32`, `s_mov_b32`, `v_cndmask_b32` where one arm is the PHI, and
    /// forward incoming edges of inner-loop / merge PHIs inside `loop_blocks`).
    fn trace_to_header_phi(&self, start: Value, header: usize, loop_blocks: &HashSet<usize>) -> Option<Value> {
        let mut visited = HashSet::new();
        let mut work = vec![start];
        while let Some(v) = work.pop() {
            if !visited.insert(v) || visited.len() > 64 {
                continue;
            }
            if let Some(&(b, pi)) = self.def_phi.get(&v) {
                if b == header {
                    return Some(v);
                }
                if loop_blocks.contains(&b) {
                    let blk = &self.p.blocks[b];
                    let phi = &blk.phis[pi];
                    // Follow forward edges (`rpo[pred] < rpo[b]`) so inner-loop PHIs
                    // trace cleanly back to outer-loop `header` PHIs!
                    for (&pred, &arg) in blk.preds.iter().zip(&phi.args) {
                        if self.rpo[pred] < self.rpo[b] {
                            work.push(arg);
                        }
                    }
                }
                continue;
            }
            let Some(&site) = self.def_inst.get(&v) else {
                continue;
            };
            if !loop_blocks.contains(&site.0) {
                continue;
            }
            let inst = self.inst(site);
            match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                    if let Some(a) = read_op(inst, &val.src[0]) {
                        work.push(a);
                    }
                }
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                    if let Some(a) = read_op(inst, &src[0]) {
                        work.push(a);
                    }
                }
                ("v_cndmask_b32", Fields::Valu(val)) if val.src.len() >= 2 => {
                    // Push src1 first so src0 (usually the carried PHI before TLAS reset) pops first.
                    if let Some(b) = read_op(inst, &val.src[1]) {
                        work.push(b);
                    }
                    if let Some(a) = read_op(inst, &val.src[0]) {
                        work.push(a);
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Traces a ray input operand (`origin[c]`, `dir[c]`, `tmax`) to either a
    /// `header` PHI (`is_phi = true`) or a loop-invariant value defined outside
    /// `loop_blocks` (`is_phi = false`).
    fn trace_ray_input(&self, v: Value, header: usize, loop_blocks: &HashSet<usize>) -> Option<(Value, bool)> {
        if let Some(hp) = self.trace_to_header_phi(v, header, loop_blocks) {
            return Some((hp, true));
        }
        let s = self.strip_mov(v);
        if !self.def_block.get(&s).is_some_and(|b| loop_blocks.contains(b)) {
            return Some((s, false));
        }
        None
    }

    /// Returns the incoming value(s) of a PHI at `header` from predecessors
    /// outside `loop_blocks`.
    pub(super) fn header_phi_entry_val(&self, phi_val: Value, loop_blocks: &HashSet<usize>) -> Option<Value> {
        let &(b, pi) = self.def_phi.get(&phi_val)?;
        let block = &self.p.blocks[b];
        let phi = &block.phis[pi];
        let mut entry = None;
        for (&pred, &arg) in block.preds.iter().zip(&phi.args) {
            if !loop_blocks.contains(&pred) {
                match entry {
                    None => entry = Some(arg),
                    Some(prev) if prev == arg => {}
                    Some(_) => return Some(phi_val), // multi-pred: read PHI itself
                }
            }
        }
        entry
    }
}

/// Decodes an integer constant from an instruction operand.
pub(super) fn const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Literal(k) => Some(k),
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((-(i32::from(c - 192))) as u32),
        Operand::Const(240) => Some(0.5f32.to_bits()),
        Operand::Const(241) => Some((-0.5f32).to_bits()),
        Operand::Const(242) => Some(1.0f32.to_bits()),
        Operand::Const(243) => Some((-1.0f32).to_bits()),
        Operand::Const(244) => Some(2.0f32.to_bits()),
        Operand::Const(245) => Some((-2.0f32).to_bits()),
        Operand::Const(246) => Some(4.0f32.to_bits()),
        Operand::Const(247) => Some((-4.0f32).to_bits()),
        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
        _ => None,
    }
}

/// Reads the SSA `Value` corresponding to source operand `op` of `inst` (word `word`).
fn read_op_word(inst: &Inst, op: &Operand, word: u8) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } if code != crate::gfx10::NULL => {
            inst.read(Reg::S(code + word))
        }
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg + u8::from(word))),
        _ => None,
    }
}

pub(super) fn read_op(inst: &Inst, op: &Operand) -> Option<Value> {
    read_op_word(inst, op, 0)
}

/// Returns the first written SSA value of `inst` (ignoring SCC/EXEC side-writes if a data reg is written).
fn primary_write(inst: &Inst) -> Option<Value> {
    match &inst.fields {
        Fields::Valu(v) => match v.dst {
            Some(Operand::Vector { reg, .. }) => inst.write(Reg::V(reg)),
            Some(Operand::Scalar { code, .. }) if code != crate::gfx10::NULL => {
                inst.write(Reg::S(code))
            }
            _ => None,
        },
        Fields::Sop { dst, .. } => match dst {
            Some(Operand::Scalar { code, .. }) if *code != crate::gfx10::NULL => {
                inst.write(Reg::S(*code))
            }
            _ => None,
        },
        Fields::Flat { dst: Some(Operand::Vector { reg, .. }), .. } => inst.write(Reg::V(*reg)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Main Analysis Entry Point
// ---------------------------------------------------------------------------

/// Analyzes `parts` and builds a [`Plan`] lifting every fully-verified BVH
/// traversal loop into DXIL `RayQuery`.
pub(super) fn analyze(parts: &Parts<'_>) -> Plan {
    analyze_excluding(parts, &HashSet::new(), None)
}

thread_local! {
    /// The header of the lifted query whose lowering was refused (set by `Lower` where it
    /// refuses: an exit mask it cannot give, a read of the skipped blocks, the query's own
    /// emission), for `lower_counted` to leave that query alone and lift the others.
    pub(in crate::emit) static REFUSED_QUERY: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// [`analyze`] with the loops whose headers are in `excluded` left on the software walk (their
/// lowering was refused), `why` the reason told for the first of them.
pub(super) fn analyze_excluding(parts: &Parts<'_>, excluded: &HashSet<usize>, why_excluded: Option<&str>) -> Plan {
    let plan = analyze_assuming(parts, excluded, why_excluded, &Assume::Sites(HashSet::new()));
    let total = |p: &Plan| u32::from(p.lifted[0]) + u32::from(p.lifted[1]);
    // Substitutions made without a proof (pragmatic mode): a load a merge replaces is one of
    // them until the merges are known, so the fixed point runs for them too.
    let unproven = |p: &Plan| p.query_list.iter().map(|q| q.heuristic.len()).sum::<usize>();
    let found = u32::from(plan.found[0]) + u32::from(plan.found[1]);
    if (total(&plan) == found && unproven(&plan) == 0) || total(&plan) == 0 && found < 2 {
        return why_heuristics(plan);
    }
    // Loads shared by two walks' committed pointers (a merge block after both) are replaced by
    // the cross-query merges (Phase 4), which see only walks that survived, while each walk is
    // refused for those very loads. A fixed point: assume every post-walk load replaced, take the
    // merges' sites, and redo with only those assumed until the merges replace exactly what was
    // assumed. The assumed set only shrinks (fewer assumed, fewer walks, fewer merges), and at
    // the end every assumption is a replacement.
    let lenient = analyze_assuming(parts, excluded, why_excluded, &Assume::AllLoads);
    let mut assumed = lenient.merged_sites.clone();
    let mut best = plan;
    for _ in 0..8 {
        if assumed.is_empty() {
            break;
        }
        let next = analyze_assuming(parts, excluded, why_excluded, &Assume::Sites(assumed.clone()));
        if next.merged_sites == assumed {
            if (total(&next), std::cmp::Reverse(unproven(&next))) > (total(&best), std::cmp::Reverse(unproven(&best))) {
                best = next;
            }
            break;
        }
        assumed = next.merged_sites.intersection(&assumed).copied().collect();
    }
    why_heuristics(best)
}

/// `XUMA_HW_RT_WHY`: the unproven substitutions of the plan kept (one line each).
fn why_heuristics(plan: Plan) -> Plan {
    if why_enabled() {
        for (qidx, q) in plan.query_list.iter().enumerate() {
            for h in &q.heuristic {
                eprintln!("HWRT-HEURISTIC Q{qidx} B{}: {h}", q.header);
            }
        }
    }
    plan
}

/// What a lift pass takes as replaced before the cross-query merges are known
/// ([`analyze_excluding`]'s fixed point).
enum Assume {
    /// These sites (the merges' sites of the pass before).
    Sites(HashSet<Site>),
    /// Every `global_load` outside the walks (to find what the merges can replace).
    AllLoads,
}

fn analyze_assuming(parts: &Parts<'_>, excluded: &HashSet<usize>, why_excluded: Option<&str>, assume: &Assume) -> Plan {
    let mut plan = Plan::default();
    if let Some(w) = why_excluded {
        plan.first_skip = Some(w.chars().take(96).collect());
    }
    if !super::super::hw_rt()
        || parts.native.stage != HwStage::Cs
        || parts.res.bvh.is_empty()
    {
        return plan;
    }

    let ir = IrIndex::build(parts.p);
    let why = why_enabled();

    // Collect all `image_bvh64_intersect_ray` and `image_bvh_intersect_ray` sites.
    let mut bvh64_sites: Vec<Site> = Vec::new();
    let mut bvh32_sites: Vec<Site> = Vec::new();
    for (b, block) in parts.p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            match inst.name() {
                "image_bvh64_intersect_ray" => bvh64_sites.push((b, i)),
                "image_bvh_intersect_ray" => bvh32_sites.push((b, i)),
                _ => {}
            }
        }
    }

    plan.found[0] = u16::try_from(bvh64_sites.len()).unwrap_or(u16::MAX);

    // Phase 1: Run structural analysis (Steps 1..7) on every `bvh64` site AND
    // every outer `bvh32` loop pair to collect all non-overlapping candidate loops!
    let mut candidates: Vec<LoopCandidate> = Vec::new();
    let mut claimed_blocks: HashSet<usize> = HashSet::new();
    for bvh_site in bvh64_sites {
        match analyze_bvh64_structure(parts, &ir, bvh_site, &claimed_blocks) {
            Ok(cand) => {
                claimed_blocks.extend(cand.loop_blocks.iter().copied());
                candidates.push(cand);
            }
            Err(reason) => {
                plan.skipped("bvh64", &reason);
                if why {
                    let off = parts.p.blocks[bvh_site.0].insts[bvh_site.1].machine.offset;
                    eprintln!(
                        "HWRT-SKIP bvh64 at B{}:{} ({off:#x}): {reason}",
                        bvh_site.0, bvh_site.1
                    );
                }
            }
        }
    }

    // For Template B (`image_bvh_intersect_ray`), first process every outer loop
    // (whose innermost natural loop contains exactly 2 `image_bvh_intersect_ray` sites).
    let mut bvh32_outer_candidates: Vec<(Site, usize, HashSet<usize>)> = Vec::new();
    let mut bvh32_other: Vec<Site> = Vec::new();
    for bvh_site in bvh32_sites {
        if let Some((h, body)) = ir.innermost_loop_containing(bvh_site.0) {
            let cnt = body
                .iter()
                .flat_map(|&b| parts.p.blocks[b].insts.iter())
                .filter(|i| i.name().starts_with("image_bvh"))
                .count();
            if cnt == 2 {
                bvh32_outer_candidates.push((bvh_site, h, body));
                continue;
            }
        }
        bvh32_other.push(bvh_site);
    }
    plan.found[1] = u16::try_from(bvh32_outer_candidates.len()).unwrap_or(u16::MAX);
    for (outer_bvh, outer_header, outer_blocks) in bvh32_outer_candidates {
        match analyze_bvh32_structure(
            parts,
            &ir,
            outer_bvh,
            outer_header,
            outer_blocks,
            &claimed_blocks,
        ) {
            Ok(cand) => {
                claimed_blocks.extend(cand.loop_blocks.iter().copied());
                candidates.push(cand);
            }
            Err(reason) => {
                plan.skipped("bvh32", &reason);
                if why {
                    let off = parts.p.blocks[outer_bvh.0].insts[outer_bvh.1].machine.offset;
                    eprintln!(
                        "HWRT-SKIP bvh32 at B{}:{} ({off:#x}): {reason}",
                        outer_bvh.0, outer_bvh.1
                    );
                }
            }
        }
    }
    for bvh_site in bvh32_other {
        if !claimed_blocks.contains(&bvh_site.0) {
            plan.found[1] = plan.found[1].saturating_add(1);
            plan.skipped("bvh32", "orphan inner/unpaired bvh32");
            if why {
                let off = parts.p.blocks[bvh_site.0].insts[bvh_site.1].machine.offset;
                eprintln!(
                    "HWRT-SKIP bvh32 at B{}:{} ({off:#x}): orphan inner/unpaired bvh32",
                    bvh_site.0, bvh_site.1
                );
            }
        }
    }

    // `XUMA_HW_RT_LIFT=0` (`hw_rt_lift`): the loops found stay counted, none
    // is lifted, so every one keeps the software walk, whose node test misses
    // with hardware ray tracing (`intersect::bvh_miss`).
    if !super::super::hw_rt_lift() {
        plan.first_skip = Some("XUMA_HW_RT_LIFT=0: no loop lifted".to_owned());
        return plan;
    }

    let assumed_sites: HashSet<Site> = match assume {
        Assume::Sites(s) => s.clone(),
        Assume::AllLoads => {
            let walks: HashSet<usize> = candidates.iter().flat_map(|c| c.loop_blocks.iter().copied()).collect();
            (0..parts.p.blocks.len())
                .filter(|b| !walks.contains(b))
                .flat_map(|b| (0..parts.p.blocks[b].insts.len()).map(move |i| (b, i)))
                .filter(|&(b, i)| parts.p.blocks[b].insts[i].name().starts_with("global_load"))
                .collect()
        }
    };

    // Phase 2: Fixed-point live-out & attribute verification (Steps 8..9) across
    // all active candidates simultaneously!
    // Analyzing sequentially when Q0 feeds into Q1's software loop caused Q1's
    // own dead `kind != 4` merge PHIs to falsely flag scratch VGPRs as live out
    // of Q0. By ignoring OTHER active candidates' non-callback loop blocks
    // (while still seeding their actual lifted inputs!) and dropping any
    // candidate that fails verification until fixed-point, we stay 100% sound
    // AND lift multi-query shaders completely!
    let mut active: Vec<bool> = candidates.iter().map(|c| !excluded.contains(&c.header)).collect();
    let mut final_results: Vec<Option<FinalizedCandidate>> = (0..candidates.len()).map(|_| None).collect();
    let mut skip_reasons: Vec<Option<String>> = vec![None; candidates.len()];

    loop {
        let mut dropped_any = false;
        for idx in 0..candidates.len() {
            if !active[idx] {
                continue;
            }
            // Build `other_skipped`, `other_dead_sites`, and `other_seeds` from all OTHER active candidates.
            let mut other_skipped: HashSet<usize> = HashSet::new();
            let mut other_dead_sites: HashSet<Site> = HashSet::new();
            let mut other_seeds: Vec<(Value, usize)> = Vec::new();
            let mut hit_seeds: HashMap<Value, Vec<Value>> = HashMap::new();
            let mut hit_lives: HashMap<Value, Value> = HashMap::new();
            let mut all_active_blocks: HashSet<usize> = HashSet::new();
            for (j, other) in candidates.iter().enumerate() {
                if active[j] {
                    all_active_blocks.extend(other.loop_blocks.iter().copied());
                }
            }
            for (j, other) in candidates.iter().enumerate() {
                if j == idx || !active[j] {
                    continue;
                }
                let cb_blocks: HashSet<usize> = match &other.tri_info.callback {
                    Some(cb) => match &cb.kind {
                        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
                        CallbackKind::Inline { .. } => HashSet::new(),
                    },
                    None => HashSet::new(),
                };
                for &b in &other.loop_blocks {
                    if !cb_blocks.contains(&b) {
                        other_skipped.insert(b);
                    }
                }
                // Include other active candidates' dead pre-loop `v_writelane_b32` stack-init sites
                // (so Q1's `v_writelane_b32 v_stack, 0, 12/13/14` doesn't falsely mark Q0's stack VGPR live!).
                for &ds in &other.bvh32_preloop_dead {
                    other_dead_sites.insert(ds);
                }
                other_seeds.extend(walk_inputs(parts, &ir, other, &mut hit_seeds, &mut hit_lives));
            }
            let _ = &all_active_blocks;

            match finalize_candidate(
                parts,
                &ir,
                &candidates[idx],
                &other_skipped,
                &other_dead_sites,
                &other_seeds,
                &hit_seeds,
                &hit_lives,
                &assumed_sites,
            ) {
                Ok(fin) => {
                    final_results[idx] = Some(fin);
                }
                Err(reason) => {
                    active[idx] = false;
                    final_results[idx] = None;
                    skip_reasons[idx] = Some(reason);
                    dropped_any = true;
                }
            }
        }
        if !dropped_any {
            break;
        }
    }

    // Phase 3: Assign TLAS root SRV slots & populate `Plan` for all surviving candidates.
    let mut tlas_slot_map: BTreeMap<(u8, u32), u8> = BTreeMap::new();
    let mut next_tlas_slot = SLOT_TLAS_BASE;
    let mut surviving_meta: Vec<SurvivingMeta> = Vec::new();

    for (idx, cand) in candidates.into_iter().enumerate() {
        let tag = if cand.is_bvh32 { "bvh32" } else { "bvh64" };
        let Some(fin) = final_results[idx].take() else {
            plan.skipped(tag, skip_reasons[idx].as_deref().unwrap_or("skipped"));
            if why {
                let off = parts.p.blocks[cand.bvh_site.0].insts[cand.bvh_site.1].machine.offset;
                let reason = skip_reasons[idx].as_deref().unwrap_or("skipped");
                eprintln!(
                    "HWRT-SKIP {tag} at B{}:{} ({off:#x}): {reason}",
                    cand.bvh_site.0, cand.bvh_site.1
                );
            }
            continue;
        };

        let tlas = match cand.tlas_info.kind {
            TlasKind::Table(table) => {
                let tlas_slot = if let Some(&slot) = tlas_slot_map.get(&table) {
                    slot
                } else {
                    if next_tlas_slot > SLOT_TLAS_MAX {
                        plan.skipped(tag, "more than 12 TLAS root SRV slots");
                        if why {
                            let off = parts.p.blocks[cand.bvh_site.0].insts[cand.bvh_site.1].machine.offset;
                            eprintln!(
                                "HWRT-SKIP {tag} at B{}:{} ({off:#x}): exceeded maximum TLAS root SRV slots (12)",
                                cand.bvh_site.0, cand.bvh_site.1
                            );
                        }
                        continue;
                    }
                    let slot = next_tlas_slot;
                    next_tlas_slot += 1;
                    tlas_slot_map.insert(table, slot);
                    slot
                };
                TlasSource::RootTable { tlas_slot }
            }
            TlasKind::Heap { .. } if !HEAP_TLAS_BOUND => {
                // A structure read from `ResourceDescriptorHeap[]` becomes dxil-spirv's bindless
                // acceleration-structure array (set 0, binding 7), which the runtime's layout does
                // not declare (vkback layout.rs: bindings 0-6): an invalid pipeline that the AMD
                // Windows driver crashes on at creation (amdvlk64 32.0.32029 +0x1116e8). The host
                // side has no heap of host structures either (a console descriptor holds the
                // console structure's address; only root tables are resolved, `draw.rs`). So the
                // query keeps the software walk until a GPU table maps console structure addresses
                // to host ones.
                plan.skipped(tag, "TLAS from a heap descriptor: no runtime binding");
                if why {
                    let off = parts.p.blocks[cand.bvh_site.0].insts[cand.bvh_site.1].machine.offset;
                    eprintln!(
                        "HWRT-SKIP {tag} at B{}:{} ({off:#x}): TLAS from a heap descriptor (no runtime binding)",
                        cand.bvh_site.0, cand.bvh_site.1
                    );
                }
                continue;
            }
            TlasKind::Heap { const_off, dynamic } => TlasSource::Heap { const_off, dynamic },
        };

        let qidx = plan.query_list.len();
        let kind = usize::from(cand.is_bvh32);
        plan.lifted[kind] = plan.lifted[kind].saturating_add(1);

        let entry_of = |hp: Option<Value>| hp.and_then(|h| ir.header_phi_entry_val(h, &cand.loop_blocks).filter(|&m| m != h));
        let (tri_miss, inst_miss) = (entry_of(cand.tri_info.hit_tri_phi), entry_of(cand.tri_info.hit_inst_phi));
        let query = Query {
            header: cand.header,
            latch: cand.latch,
            exit: cand.exit,
            loop_blocks: cand.loop_blocks,
            entry_preds: cand.entry_preds,
            tlas,
            origin_vals: cand.origin_vals,
            dir_vals: cand.dir_vals,
            tmax_val: cand.tmax_val,
            active_mask: cand.active_mask,
            tmin: cand.tri_info.tmin,
            instance_mask: cand.inst_block_info.mask,
            const_ray_flags: cand.const_ray_flags,
            dyn_ray_flags: cand.inst_block_info.dyn_ray_flags,
            callback: cand.tri_info.callback.map(|mut cb| {
                cb.committed_tri_miss = tri_miss;
                cb.committed_inst_miss = inst_miss;
                cb
            }),
            accumulators: fin.accumulators,
            live_outs: fin.live_outs,
            heuristic: fin.heuristic,
        };

        if why {
            let cb_kind = query.callback.as_ref().map(|cb| match &cb.kind {
                CallbackKind::Blocks { blocks, .. } => format!("blocks{}", blocks.len()),
                CallbackKind::Inline { .. } => "inline".to_string(),
            });
            let live: Vec<LiveOutKind> = query.live_outs.iter().map(|l| l.1).collect();
            let attrs: Vec<AttrKind> = fin.attr_loads.iter().map(|a| a.1.kind).collect();
            eprintln!("HWRT-SHAPE {tag} Q{qidx}: cb={cb_kind:?} acc={} live={live:?} attrs={attrs:?}", query.accumulators.len());
            eprintln!(
                "HWRT-LIFT {tag} Q{qidx}: header=B{} latch=B{} exit=B{} tlas={:?} flags={:#x} mask={:?} active={} cb={} live_outs={} attrs={} dead={}",
                query.header,
                query.latch,
                query.exit,
                query.tlas,
                query.const_ray_flags,
                query.instance_mask,
                query.active_mask.is_some(),
                query.callback.is_some(),
                query.live_outs.len(),
                fin.attr_loads.len(),
                fin.dead_sites.len(),
            );
        }

        plan.by_header.insert(query.header, qidx);
        for &b in &query.loop_blocks {
            if b != query.header {
                plan.skipped_blocks.insert(b);
            }
        }
        if let Some(cb) = &query.callback {
            match &cb.kind {
                CallbackKind::Blocks { blocks, .. } => {
                    plan.callback_blocks.extend(blocks.iter().copied());
                }
                CallbackKind::Inline { .. } => {}
            }
        }
        for (site, val) in fin.dead_sites {
            plan.dead_sites.insert(site, val);
        }
        for (site, mut al) in fin.attr_loads {
            al.source = AttrSource::Single(qidx);
            plan.attr_loads.insert(site, al);
        }
        surviving_meta.push(SurvivingMeta {
            tlas_shr8_lo_vals: cand.tlas_info.tlas_shr8_lo_vals,
            tlas_lo_vals: cand.tlas_info.tlas_lo_vals,
            committed_inst_vals: fin.committed_inst_vals,
            committed_tri_vals: fin.committed_tri_vals,
            inst_start: inst_miss.and_then(|m| ir.const_val(m)),
            tri_start: tri_miss.and_then(|m| ir.const_val(m)),
        });
        plan.query_list.push(query);
    }

    // Phase 4: Cross-query merged post-loop committed attribute loads
    // (e.g. Near + Far TLAS queries converging at a shared merge block `B_merge`).
    if plan.query_list.len() >= 2 {
        find_merged_attr_loads(parts, &ir, &surviving_meta, &mut plan, why);
    }

    // (The walks' set-up before them, the structure's root word and the stack's first entries,
    // runs as the title wrote it: the title's builder made what it reads (C10).)

    plan.tlas_bindings = tlas_slot_map
        .into_iter()
        .map(|((table_slot, table_dword), tlas_slot)| (tlas_slot, table_slot, table_dword))
        .collect();
    plan.tlas_bindings.sort_unstable();
    plan
}

struct SurvivingMeta {
    tlas_shr8_lo_vals: HashSet<Value>,
    tlas_lo_vals: HashSet<Value>,
    committed_inst_vals: HashSet<Value>,
    committed_tri_vals: HashSet<Value>,
    /// The committed instance and triangle pointers' starting values, when constant.
    inst_start: Option<u32>,
    tri_start: Option<u32>,
}

struct LoopCandidate {
    is_bvh32: bool,
    bvh_site: Site,
    header: usize,
    latch: usize,
    exit: usize,
    loop_blocks: HashSet<usize>,
    entry_preds: Vec<usize>,
    origin_vals: [Value; 3],
    dir_vals: [Value; 3],
    tmax_val: Value,
    tmax_phi: Option<Value>,
    active_mask: Option<Value>,
    tlas_info: TlasInfo,
    inst_block_info: InstanceBlockInfo,
    tri_info: TriHitInfo,
    const_ray_flags: u32,
    bvh32_preloop_dead: Vec<Site>,
}

struct FinalizedCandidate {
    live_outs: Vec<(Value, LiveOutKind, Option<Value>)>,
    accumulators: Vec<Accumulator>,
    attr_loads: Vec<(Site, AttrLoad)>,
    dead_sites: Vec<(Site, u32)>,
    committed_inst_vals: HashSet<Value>,
    committed_tri_vals: HashSet<Value>,
    /// The proofs that did not succeed, lifted anyway in the pragmatic mode (their reasons).
    heuristic: Vec<String>,
}

/// Steps 1..7: Structurally analyzes a single Template A (`image_bvh64_intersect_ray`)
/// traversal loop without touching live-outs yet.
fn analyze_bvh64_structure(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    bvh_site: Site,
    claimed_blocks: &HashSet<usize>,
) -> Result<LoopCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 1. Find innermost natural loop containing `bvh_site.0`.
    let (header, loop_blocks) = ir
        .innermost_loop_containing(bvh_site.0)
        .ok_or_else(|| "not inside a natural loop".to_owned())?;
    if loop_blocks.iter().any(|b| claimed_blocks.contains(b)) {
        return Err("overlaps an already-lifted loop".to_owned());
    }
    // Verify no second `image_bvh*_intersect_ray` inside this same loop.
    let bvh_count = loop_blocks
        .iter()
        .flat_map(|&b| p.blocks[b].insts.iter())
        .filter(|i| i.name().starts_with("image_bvh"))
        .count();
    if bvh_count != 1 {
        return Err(format!("loop contains {bvh_count} image_bvh instructions"));
    }

    // 2. Find loop entry preds and single exit edge `(latch -> exit)` in `st.exits`.
    let entry_preds: Vec<usize> = p.blocks[header]
        .preds
        .iter()
        .copied()
        .filter(|q| !loop_blocks.contains(q) && ir.rpo[*q] != usize::MAX)
        .collect();
    if entry_preds.is_empty() {
        return Err("no reachable entry predecessor outside loop".to_owned());
    }

    let mut exit_edges: Vec<(usize, usize)> = Vec::new();
    for &b in &loop_blocks {
        match st.exits[b] {
            LaneExit::Jump(t) if !loop_blocks.contains(&t) => exit_edges.push((b, t)),
            LaneExit::Branch { taken, not_taken, .. } => {
                if !loop_blocks.contains(&taken) {
                    exit_edges.push((b, taken));
                }
                if !loop_blocks.contains(&not_taken) {
                    exit_edges.push((b, not_taken));
                }
            }
            LaneExit::End | LaneExit::Indirect => {
                return Err(format!("block B{b} exits function directly inside BVH loop"));
            }
            _ => {}
        }
    }
    if exit_edges.len() != 1 {
        return Err(format!("expected 1 loop exit edge, found {exit_edges:?}"));
    }
    let (latch, exit) = exit_edges[0];
    // Verify `latch` branches both to `exit` and back inside `loop_blocks`
    // (GFX10 BVH loops branch to a 1-inst `s_and_b32/64 exec` back-edge block
    // that falls through to `header`!).
    let latch_succs = match st.exits[latch] {
        LaneExit::Branch { taken, not_taken, .. } => [taken, not_taken],
        _ => return Err("latch is not a conditional branch".to_owned()),
    };
    if !latch_succs.iter().any(|s| loop_blocks.contains(s)) {
        return Err("exit latch does not stay in loop".to_owned());
    }

    // 3. Extract `image_bvh64_intersect_ray` operands & results.
    let bvh_inst = ir.inst(bvh_site);
    let Fields::Image { data, addr, .. } = &bvh_inst.fields else {
        return Err("not an image instruction".to_owned());
    };
    let mut addr_regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            addr_regs.extend((0..dwords).map(|k| reg + u8::from(k)));
        }
    }
    if addr_regs.len() != 12 {
        return Err(format!("expected 12 addr VGPRs, got {}", addr_regs.len()));
    }
    let Operand::Vector { reg: bvh_dst_reg, .. } = *data else {
        return Err("bvh result is not vector".to_owned());
    };
    let bvh_addr: Vec<Value> = addr_regs
        .iter()
        .map(|&r| bvh_inst.read(Reg::V(r)).ok_or_else(|| format!("missing v{r} read")))
        .collect::<Result<_, _>>()?;
    let bvh_res: [Value; 4] = [0, 1, 2, 3]
        .map(|k| bvh_inst.write(Reg::V(bvh_dst_reg + k)).ok_or("missing bvh dst"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();

    // Trace `tmax`, `origin`, `dir` back to `header` PHIs (or pre-loop invariants).
    let (tmax_val, tmax_is_phi) = ir
        .trace_ray_input(bvh_addr[2], header, &loop_blocks)
        .ok_or_else(|| "cannot trace tmax to header PHI".to_owned())?;
    let tmax_phi = tmax_is_phi.then_some(tmax_val);
    let mut origin_vals = [Value(0); 3];
    let mut dir_vals = [Value(0); 3];
    for c in 0..3 {
        origin_vals[c] = ir
            .trace_ray_input(bvh_addr[3 + c], header, &loop_blocks)
            .ok_or_else(|| format!("cannot trace origin[{c}] to header PHI"))?
            .0;
        dir_vals[c] = ir
            .trace_ray_input(bvh_addr[6 + c], header, &loop_blocks)
            .ok_or_else(|| format!("cannot trace dir[{c}] to header PHI"))?
            .0;
    }

    // 4. Trace TLAS table descriptor `(table_root_slot, table_dword)` & `(s_tlas_lo, s_tlas_hi)`.
    let tlas_info = trace_tlas_source(parts, ir, bvh_addr[0], header, &loop_blocks)?;

    // 5. Find leaf/instance-fetch block (`global_load_dwordx4` right after `bvh_inst`)
    //    to identify `v_inst48`, `cur_inst`, `cur_tri`.
    let leaf_info = find_leaf_fetch_info(ir, bvh_site, header, &loop_blocks)?;

    // 6. Find instance block (`kind == 6`): extract `instance_mask` & `cull/opacity flags`.
    let inst_block_info = find_instance_block_info(ir, &leaf_info, &loop_blocks)?;

    // 7. Find triangle-hit block (`v_rcp_f32` of `bvh_res[1]`): extract `tmin`,
    //    `accept_first_hit`, committed hit PHIs, and optional non-opaque `Callback`.
    let tri_info = find_triangle_hit_info(
        parts,
        ir,
        header,
        latch,
        &loop_blocks,
        bvh_res,
        tmax_phi,
        &leaf_info,
        &inst_block_info,
    )?;

    // Combine constant ray flags.
    let mut const_ray_flags = inst_block_info.cull_flags;
    if tri_info.callback.is_none() {
        const_ray_flags |= if tri_info.cull_non_opaque {
            ray_flag::CULL_NON_OPAQUE
        } else if tri_info.cull_opaque {
            ray_flag::CULL_OPAQUE
        } else {
            ray_flag::FORCE_OPAQUE
        };
    } else {
        const_ray_flags |= inst_block_info.opacity_flags;
    }
    if tri_info.accept_first_hit {
        const_ray_flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    Ok(LoopCandidate {
        is_bvh32: false,
        bvh_site,
        header,
        latch,
        exit,
        loop_blocks,
        entry_preds,
        origin_vals,
        dir_vals,
        tmax_val,
        tmax_phi,
        active_mask: None,
        tlas_info,
        inst_block_info,
        tri_info,
        const_ray_flags,
        bvh32_preloop_dead: Vec::new(),
    })
}

/// Steps 1..7 for Template B (`image_bvh_intersect_ray`): wave-shared outer TLAS
/// loop (`outer_header`, `outer_blocks`) wrapping a per-lane inner BLAS loop
/// (`inner_header`, `inner_blocks`).
fn analyze_bvh32_structure(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    outer_bvh: Site,
    outer_header: usize,
    outer_blocks: HashSet<usize>,
    claimed_blocks: &HashSet<usize>,
) -> Result<LoopCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 1. Verify no overlap with previously claimed loops and find the unique
    //    inner `image_bvh_intersect_ray` loop nested strictly inside `outer_blocks`.
    if outer_blocks.iter().any(|b| claimed_blocks.contains(b)) {
        return Err("overlaps an already-lifted loop".to_owned());
    }
    let mut inner_bvh_opt = None;
    for &b in &outer_blocks {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "image_bvh_intersect_ray" && (b, i) != outer_bvh {
                inner_bvh_opt = Some((b, i));
            }
        }
    }
    let inner_bvh = inner_bvh_opt.ok_or("cannot find inner image_bvh_intersect_ray")?;
    let (_inner_header, inner_blocks) = ir
        .innermost_loop_containing(inner_bvh.0)
        .ok_or("inner image_bvh_intersect_ray not inside a natural loop")?;
    if !inner_blocks.is_subset(&outer_blocks) || inner_blocks.len() >= outer_blocks.len() {
        return Err("inner bvh32 loop is not strictly nested inside outer loop".to_owned());
    }

    // 2. Entry preds and single exit target block (Template B loops may have 1..3
    //    exit latches — box-node exit & post-BLAS pop-stack exits — often via
    //    1-instruction `s_branch label_exit` trampoline blocks, all jumping to
    //    the SAME single `exit` block!).
    let mut outer_blocks = outer_blocks;
    loop {
        let mut to_add = Vec::new();
        for &b in &outer_blocks {
            let succs: Vec<usize> = match st.exits[b] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
                _ => vec![],
            };
            for t in succs {
                if outer_blocks.contains(&t) || claimed_blocks.contains(&t) {
                    continue;
                }
                if let LaneExit::Jump(next) = st.exits[t]
                    && next != t
                    && !outer_blocks.contains(&next)
                    && p.blocks[t].preds.iter().all(|pr| outer_blocks.contains(pr))
                    && p.blocks[t]
                        .insts
                        .iter()
                        .all(|inst| matches!(inst.name(), "s_branch" | "s_nop"))
                {
                    to_add.push(t);
                }
            }
        }
        if to_add.is_empty() {
            break;
        }
        for t in to_add {
            outer_blocks.insert(t);
        }
    }

    let entry_preds: Vec<usize> = p.blocks[outer_header]
        .preds
        .iter()
        .copied()
        .filter(|q| !outer_blocks.contains(q) && ir.rpo[*q] != usize::MAX)
        .collect();
    if entry_preds.is_empty() {
        return Err("no reachable entry predecessor outside outer loop".to_owned());
    }

    let mut exit_edges: Vec<(usize, usize)> = Vec::new();
    for &b in &outer_blocks {
        match st.exits[b] {
            LaneExit::Jump(t) if !outer_blocks.contains(&t) => exit_edges.push((b, t)),
            LaneExit::Branch { taken, not_taken, .. } => {
                if !outer_blocks.contains(&taken) {
                    exit_edges.push((b, taken));
                }
                if !outer_blocks.contains(&not_taken) {
                    exit_edges.push((b, not_taken));
                }
            }
            LaneExit::End | LaneExit::Indirect => {
                return Err(format!("block B{b} exits function directly inside bvh32 loop"));
            }
            _ => {}
        }
    }
    if exit_edges.is_empty() {
        return Err("outer bvh32 loop has no exit edge".to_owned());
    }
    let exit = exit_edges[0].1;
    if !exit_edges.iter().all(|&(_, t)| t == exit) {
        return Err(format!("outer bvh32 loop exits to multiple targets: {exit_edges:?}"));
    }
    // Prefer the exit latch with highest RPO (the post-BLAS pop-stack exit latch).
    let latch = exit_edges
        .iter()
        .map(|&(b, _)| b)
        .max_by_key(|&b| ir.rpo[b])
        .unwrap();

    // 3. Extract outer (11 addr VGPRs + 4 rsrc SGPRs) and inner `image_bvh_intersect_ray` operands.
    let outer_inst = ir.inst(outer_bvh);
    let Fields::Image { addr: outer_addr_ops, rsrc: outer_rsrc, .. } = &outer_inst.fields else {
        return Err("outer bvh32 not an image instruction".to_owned());
    };
    let mut outer_addr_regs = Vec::new();
    for a in outer_addr_ops {
        if let Operand::Vector { reg, dwords } = *a {
            outer_addr_regs.extend((0..dwords).map(|k| reg + u8::from(k)));
        }
    }
    if outer_addr_regs.len() != 11 {
        return Err(format!("expected 11 outer bvh32 addr VGPRs, got {}", outer_addr_regs.len()));
    }
    let outer_addr: Vec<Value> = outer_addr_regs
        .iter()
        .map(|&r| outer_inst.read(Reg::V(r)).ok_or_else(|| format!("missing outer v{r} read")))
        .collect::<Result<_, _>>()?;
    let outer_rsrc_lo = read_op_word(outer_inst, outer_rsrc, 0)
        .ok_or("missing outer bvh32 rsrc word 0")?;

    let inner_inst = ir.inst(inner_bvh);
    let Fields::Image { data: inner_data, addr: inner_addr_ops, .. } = &inner_inst.fields else {
        return Err("inner bvh32 not an image instruction".to_owned());
    };
    let Operand::Vector { reg: inner_dst_reg, .. } = *inner_data else {
        return Err("inner bvh32 result is not vector".to_owned());
    };
    let inner_bvh_res: [Value; 4] = [0, 1, 2, 3]
        .map(|k| inner_inst.write(Reg::V(inner_dst_reg + k)).ok_or("missing inner bvh32 dst"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();
    let mut inner_addr_regs = Vec::new();
    for a in inner_addr_ops {
        if let Operand::Vector { reg, dwords } = *a {
            inner_addr_regs.extend((0..dwords).map(|k| reg + u8::from(k)));
        }
    }
    if inner_addr_regs.len() != 11 {
        return Err(format!("expected 11 inner bvh32 addr VGPRs, got {}", inner_addr_regs.len()));
    }
    let inner_v_node = inner_inst
        .read(Reg::V(inner_addr_regs[0]))
        .ok_or("missing inner v_node read")?;

    // Trace `tmax`, `origin`, `dir` from outer `image_bvh_intersect_ray`!
    // Layout: `[v_node, v_tmax, orig_x, orig_y, orig_z, dir_x, dir_y, dir_z, inv_dx, inv_dy, inv_dz]`.
    let (tmax_val, tmax_is_phi) = ir
        .trace_ray_input(outer_addr[1], outer_header, &outer_blocks)
        .ok_or("cannot trace outer bvh32 tmax")?;
    let tmax_phi = tmax_is_phi.then_some(tmax_val);
    let mut origin_vals = [Value(0); 3];
    let mut dir_vals = [Value(0); 3];
    for c in 0..3 {
        origin_vals[c] = ir
            .trace_ray_input(outer_addr[2 + c], outer_header, &outer_blocks)
            .ok_or_else(|| format!("cannot trace outer bvh32 origin[{c}]"))?
            .0;
        dir_vals[c] = ir
            .trace_ray_input(outer_addr[5 + c], outer_header, &outer_blocks)
            .ok_or_else(|| format!("cannot trace outer bvh32 dir[{c}]"))?
            .0;
    }

    // Extract scalar `cur_inst` (`s_node` feeding `v_mov_b32 v_node, s_node` -> `outer_addr[0]`)!
    let s_node_raw = ir.strip_mov(outer_addr[0]);
    let s_node_phi = ir
        .trace_to_header_phi(s_node_raw, outer_header, &outer_blocks)
        .ok_or("cannot trace outer bvh32 s_node to outer_header PHI")?;

    // Find per-lane active mask (`v_and_b32 v_tmp, s_active, v_lshlrev_b32(v_mbcnt, 1)`) in `outer_header`!
    let (active_mask, _) = find_bvh32_active_mask_and_preloop(ir, st, outer_header, &outer_blocks);

    // 4. Trace TLAS source & pre-loop `s_load_dword s_root, [TLAS + 48]`!
    let tlas_info = trace_tlas_source_bvh32(parts, ir, outer_rsrc_lo, outer_header, &outer_blocks)?;

    // Also record pre-loop `v_writelane_b32 v_stack, 0, 12/13/14` stack VGPR (and its chain
    // of `v_writelane_b32` sites feeding only `outer_blocks`) for dead pre-loop cleanup AND
    // cross-query liveness pruning!
    let mut bvh32_preloop_dead: Vec<Site> = Vec::new();
    let mut wl_seen: HashSet<Site> = HashSet::new();
    for phi in &p.blocks[outer_header].phis {
        if matches!(phi.reg, Reg::V(_))
            && let Some(ev) = ir.header_phi_entry_val(phi.value, &outer_blocks)
        {
            let mut wl_work = vec![ev];
            while let Some(v) = wl_work.pop() {
                if let Some(&s) = ir.def_inst.get(&v)
                    && !outer_blocks.contains(&s.0)
                    && ir.inst(s).name() == "v_writelane_b32"
                    && wl_seen.insert(s)
                {
                    let only_chain = ir.inst_uses.get(&v).is_none_or(|us| {
                        us.iter().all(|&u| {
                            outer_blocks.contains(&u.0)
                                || wl_seen.contains(&u)
                                || ir.inst(u).name() == "v_writelane_b32"
                        })
                    }) && ir.phi_uses.get(&v).is_none_or(|ps| {
                        ps.iter().all(|&(pb, _)| outer_blocks.contains(&pb))
                    });
                    if only_chain {
                        bvh32_preloop_dead.push(s);
                        for &(_, rv) in &ir.inst(s).reads {
                            wl_work.push(rv);
                        }
                    }
                }
            }
        }
    }

    // 5. Collect outer instance `dw0_vals`, scalar `cur_inst_vals`, and inner `cur_tri_vals`!
    let leaf_info = find_leaf_fetch_info_bvh32(
        ir,
        inner_bvh,
        inner_v_node,
        s_node_phi,
        outer_header,
        &outer_blocks,
        &inner_blocks,
    )?;

    // 6. Extract scalar instance mask (in `outer_blocks \ inner_blocks`) & `v_bfi_b32 ..., 60, ...` flags!
    let inst_block_info = find_instance_block_info_bvh32(ir, &leaf_info, &outer_blocks, &inner_blocks)?;

    // 7. Find triangle-hit block & optional non-opaque callback inside `inner_blocks`
    //    (tracing PHIs all the way back to `outer_header`!).
    let tri_info = find_triangle_hit_info(
        parts,
        ir,
        outer_header,
        latch,
        &outer_blocks,
        inner_bvh_res,
        tmax_phi,
        &leaf_info,
        &inst_block_info,
    )?;

    // Combine constant ray flags.
    let mut const_ray_flags = inst_block_info.cull_flags;
    if tri_info.callback.is_none() {
        const_ray_flags |= if tri_info.cull_non_opaque {
            ray_flag::CULL_NON_OPAQUE
        } else if tri_info.cull_opaque {
            ray_flag::CULL_OPAQUE
        } else {
            ray_flag::FORCE_OPAQUE
        };
    } else {
        const_ray_flags |= inst_block_info.opacity_flags;
    }
    if tri_info.accept_first_hit {
        const_ray_flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    Ok(LoopCandidate {
        is_bvh32: true,
        bvh_site: outer_bvh,
        header: outer_header,
        latch,
        exit,
        loop_blocks: outer_blocks,
        entry_preds,
        origin_vals,
        dir_vals,
        tmax_val,
        tmax_phi,
        active_mask,
        tlas_info,
        inst_block_info,
        tri_info,
        const_ray_flags,
        bvh32_preloop_dead,
    })
}

/// What walk `other`'s query reads once lifted, each with the block it is read for: its ray,
/// TMin and TMax, instance mask, dynamic flags, structure, the header joins its kept callback
/// reads, its committed node pointers' starting values (each also recorded in `hit_seeds` and
/// `hit_lives` for a chain) and, with an active mask, the committed state's starting values its
/// inactive lanes keep. A header join's value is given as its entry values.
fn walk_inputs(parts: &Parts<'_>, ir: &IrIndex<'_>, other: &LoopCandidate, hit_seeds: &mut HashMap<Value, Vec<Value>>, hit_lives: &mut HashMap<Value, Value>) -> Vec<(Value, usize)> {
    let mut other_seeds: Vec<(Value, usize)> = Vec::new();
    // Seed every entry input `other` actually reads when lifted!
    let seed_input = |other_seeds: &mut Vec<(Value, usize)>, v: Value| {
        if ir.def_phi.get(&v).is_some_and(|&(b, _)| b == other.header) {
            if let Some(ev) = ir.header_phi_entry_val(v, &other.loop_blocks) {
                other_seeds.push((ev, other.header));
            } else {
                for &ep in &other.entry_preds {
                    if let Some(pos) = parts.p.blocks[other.header].preds.iter().position(|&x| x == ep)
                        && let Some(&(_, pi)) = ir.def_phi.get(&v)
                    {
                        other_seeds.push((parts.p.blocks[other.header].phis[pi].args[pos], ep));
                    }
                }
            }
        } else {
            other_seeds.push((v, other.header));
        }
    };
    for c in 0..3 {
        seed_input(&mut other_seeds, other.origin_vals[c]);
        seed_input(&mut other_seeds, other.dir_vals[c]);
    }
    seed_input(&mut other_seeds, other.tmax_val);
    if let TMin::Value(v) = other.tri_info.tmin {
        other_seeds.push((v, other.header));
    }
    match other.inst_block_info.mask {
        InstanceMask::Const(_) => {}
        InstanceMask::Value(v) | InstanceMask::ValueShr24(v) => {
            other_seeds.push((v, other.header));
        }
    }
    if let Some(df) = other.inst_block_info.dyn_ray_flags {
        other_seeds.push((df, other.header));
    }
    if let TlasKind::Heap { dynamic: Some(v), .. } = other.tlas_info.kind {
        other_seeds.push((v, other.header));
    }
    // Also seed all header PHIs explicitly read inside `other`'s callback (user accumulators or invariants)!
    if let Some(cb) = &other.tri_info.callback {
        let cb_sites_set: HashSet<Site> = callback_sites(parts.p, cb).into_iter().collect();
        for phi in &parts.p.blocks[other.header].phis {
            if matches!(phi.reg, Reg::V(_))
                && other.tri_info.flags_phi != Some(phi.value)
            {
                let expanded = expand_forward_in_loop(ir, phi.value, other.header, &other.loop_blocks);
                let explicitly_read_in_cb = expanded.iter().any(|&v| {
                    ir.inst_uses.get(&v).is_some_and(|us| {
                        us.iter().any(|&u| {
                            cb_sites_set.contains(&u)
                                && ir.inst(u).reads.iter().any(|&(reg, rv)| {
                                    rv == v && is_explicit_read(ir.inst(u), reg)
                                })
                        })
                    })
                });
                if explicitly_read_in_cb {
                    seed_input(&mut other_seeds, phi.value);
                }
            }
        }
        for &(_, src_v) in &cb.forwarded_in_loop_vals {
            seed_input(&mut other_seeds, src_v);
        }
    }
    // Its committed node pointers' starting values: read by its query whatever its
    // active mask (`hit ? H(start) : start`), followed through it for a chain.
    for hp in [other.tri_info.hit_tri_phi, other.tri_info.hit_inst_phi].into_iter().flatten() {
        let Some(seed) = ir.header_phi_entry_val(hp, &other.loop_blocks) else {
            seed_input(&mut other_seeds, hp);
            continue;
        };
        other_seeds.push((seed, other.header));
        let outs: Vec<Value> = committed_outs(ir, other, hp);
        for &o in &outs {
            hit_lives.insert(o, seed);
        }
        hit_seeds.entry(seed).or_default().extend(outs);
    }
    // Also seed pre-loop initial values for active_mask inactive-lane preservation!
    if other.active_mask.is_some() {
        for hp in [
            other.tri_info.hit_tri_phi,
            other.tri_info.hit_inst_phi,
            other.tri_info.hit_u_phi,
            other.tri_info.hit_v_phi,
            other.tri_info.hit_ff_phi,
        ]
        .into_iter()
        .flatten()
        {
            seed_input(&mut other_seeds, hp);
        }
    }
    other_seeds
}

/// Live-out `v` of walk `cand` when it is the walk's spill register (G2 exception, lead
/// 2026-12-08, g2-ray-queries.md): a VGPR the walk writes with `v_writelane_b32` (by lane number,
/// whatever EXEC is) is the console compiler's storage for the walk's scalar state (its stack);
/// what it holds after the walk is that state, not a result of the ray. The lift gives it its
/// value from before the walk (the header join's single entry value, returned), in every lane.
/// The walk's results (T, hit, barycentrics, attributes, accumulators) are classified before and
/// stay proven.
fn spill_entry(ir: &IrIndex<'_>, cand: &LoopCandidate, v: Value) -> Option<Value> {
    let p = ir.p;
    let reg = match (ir.def_phi.get(&v), ir.def_inst.get(&v)) {
        (Some(&(b, pi)), _) => p.blocks[b].phis[pi].reg,
        (_, Some(&(b, i))) => p.blocks[b].insts[i].writes.iter().find(|w| w.1 == v)?.0,
        _ => return None,
    };
    if !matches!(reg, Reg::V(_)) {
        return None;
    }
    let spilled = cand.loop_blocks.iter().any(|&b| p.blocks[b].insts.iter().any(|i| i.name().starts_with("v_writelane") && i.writes.iter().any(|w| w.0 == reg)));
    if !spilled {
        return None;
    }
    let hp = p.blocks[cand.header].phis.iter().find(|ph| ph.reg == reg)?.value;
    ir.header_phi_entry_val(hp, &cand.loop_blocks)
}

/// The values walk `cand`'s exits leave of its committed node pointer `hp` (its header join):
/// those defined in the walk, used past it, that come back to `hp`.
fn committed_outs(ir: &IrIndex<'_>, cand: &LoopCandidate, hp: Value) -> Vec<Value> {
    let p = ir.p;
    let mut out = Vec::new();
    for &b in &cand.loop_blocks {
        let blk = &p.blocks[b];
        let vals = blk.phis.iter().map(|ph| ph.value).chain(blk.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1)));
        for v in vals {
            if (v == hp || find_updated_header_phi(ir, v, cand.header, &cand.loop_blocks) == Some(hp)) && is_used_outside(ir, v, &cand.loop_blocks) {
                out.push(v);
            }
        }
    }
    out
}

/// No value: an equality test against it is never taken as a status test (a chained walk's
/// tests count against the chain's miss constant only, [`chain_miss`]).
const NO_VALUE: Value = Value(u32::MAX);

/// The miss constant a committed pointer's starting value `m` comes from through a chain of
/// walks (G2): `m` through copies and joins is a constant `k`, or another lifted walk's committed
/// pointer (`hit_lives`, whose own start is followed the same way). Every walk of the chain gives
/// a hit as a value that is never `k` (`Lower::hit_pointer`), and the console's node pointers
/// are never a miss constant either, so equality with `k` tells whether any walk of the chain hit.
fn chain_miss(ir: &IrIndex<'_>, m: Value, hit_lives: &HashMap<Value, Value>) -> Option<u32> {
    let mut k = None;
    let mut seen = HashSet::new();
    let mut stack = vec![m];
    while let Some(u) = stack.pop() {
        if !seen.insert(u) {
            continue;
        }
        if seen.len() > 256 {
            return None;
        }
        if let Some(c) = ir.const_val(u) {
            if k.is_some_and(|w| w != c) {
                return None;
            }
            k = Some(c);
        } else if let Some(&start) = hit_lives.get(&u) {
            stack.push(start);
        } else if let Some(&(b, pi)) = ir.def_phi.get(&u) {
            stack.extend(ir.p.blocks[b].phis[pi].args.iter().copied());
        } else {
            let &(b, i) = ir.def_inst.get(&u)?;
            let inst = ir.inst((b, i));
            let plain = match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(f)) => f.sdwa.is_none() && f.dpp.is_none() && f.neg == 0 && f.abs == 0 && !f.clamp && f.omod == 0 && f.src.len() == 1 && inst.reads.iter().all(|&(r, _)| is_explicit_read(inst, r) || matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || matches!(r, Reg::V(_))),
                ("s_mov_b32", Fields::Sop { src, .. }) => src.len() == 1,
                _ => false,
            };
            if !plain {
                return None;
            }
            // A guarded copy keeps its old value in the other lanes: followed too.
            for &(r, x) in &inst.reads {
                if !matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    stack.push(x);
                }
            }
        }
    }
    k
}

/// Steps 8..10: Verifies live-outs, attribute loads, and dead pre-loop setup
/// for `cand`, ignoring `other_skipped` (non-callback blocks of other active
/// candidates) and `other_dead_sites` (their dead pre-loop stack-init chains)
/// while still seeding `other_seeds` (their lifted entry inputs).
fn finalize_candidate(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    cand: &LoopCandidate,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
    hit_seeds: &HashMap<Value, Vec<Value>>,
    hit_lives: &HashMap<Value, Value>,
    assumed: &HashSet<Site>,
) -> Result<FinalizedCandidate, String> {
    let p = parts.p;
    let st = parts.st;
    // A proof that does not succeed: a refusal in the proven mode, a heuristic substitution
    // otherwise (lead 2026-12-08, C10).
    let mut heuristic: Vec<String> = Vec::new();
    let pragmatic = !super::super::shader::rt_lift_proven();
    if let Some(cb) = &cand.tri_info.callback {
        heuristic.extend(cb.heuristic.iter().cloned());
    }

    // 8. Identify EVERY genuinely live-out SSA value defined in `loop_blocks` and
    //    used outside `loop_blocks`, and verify every single one is accounted for!
    let (mut live_outs, accumulators, committed_inst_vals, committed_tri_vals, unproven) = classify_live_outs(
        ir,
        st,
        cand.header,
        cand.latch,
        cand.exit,
        &cand.loop_blocks,
        other_skipped,
        other_dead_sites,
        other_seeds,
        cand.tmax_phi,
        &cand.tri_info,
    )?;

    // 9. Identify ALL `global_load_dword*` attribute loads (both candidate loads
    //    inside `callback` and committed loads outside `loop_blocks`), and verify
    //    there are ZERO unrecognized BVH memory loads (e.g. vertex position fetch
    //    `0x43312210`)!
    let mut attr_loads = Vec::new();
    let mut dead_sites_raw = Vec::new();

    // 9a. Candidate attribute loads inside callback (if any).
    if let Some(cb) = &cand.tri_info.callback {
        let cb_sites = callback_sites(p, cb);
        let cand_inst_set: HashSet<Value> = cb.cand_insts.iter().copied().collect();
        let cand_tri_set: HashSet<Value> = cb.cand_tris.iter().copied().collect();
        find_attr_loads(
            ir,
            st,
            &cb_sites,
            &cand.tlas_info,
            &cand_inst_set,
            &cand_tri_set,
            true,
            &mut attr_loads,
            &mut dead_sites_raw,
        )?;
    }

    // 9b. Committed attribute loads outside `loop_blocks` (ignoring other skipped loops).
    let post_sites: Vec<Site> = (0..p.blocks.len())
        .filter(|b| !cand.loop_blocks.contains(b) && !other_skipped.contains(b))
        .flat_map(|b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
        .collect();
    find_attr_loads(
        ir,
        st,
        &post_sites,
        &cand.tlas_info,
        &committed_inst_vals,
        &committed_tri_vals,
        false,
        &mut attr_loads,
        &mut dead_sites_raw,
    )?;


    if why_enabled() {
        let list: Vec<String> = attr_loads.iter().map(|&(s, al)| format!("{:#x}:{:?}", ir.inst(s).machine.offset, al.kind)).collect();
        eprintln!("HWRT-ATTR B{}: {}", cand.header, list.join(" "));
    }

    // 11. Every `DeadZero` value proven unobservable once the walks are queries: the replaced
    //     sites are this walk's attribute loads and dead sites and the other walks' dead sites;
    //     the other walks' inputs are what their queries read.
    // With the sites the cross-query merges replace (`assumed`, [`analyze_excluding`]).
    let sites: HashSet<Site> = attr_loads.iter().map(|&(s, _)| s).chain(dead_sites_raw.iter().copied()).chain(assumed.iter().copied()).collect();
    let others_inputs: HashSet<Value> = other_seeds.iter().map(|&(v, _)| v).collect();
    let (kept_blocks, kept_sites) = cand.tri_info.callback.as_ref().map_or_else(Default::default, |cb| kept_code(p, cb));
    let konst = |v: Value| ir.const_val(v);
    let no_accs: HashSet<Value> = HashSet::new();
    let own_inputs: HashSet<Value> = walk_inputs(parts, ir, cand, &mut HashMap::new(), &mut HashMap::new()).into_iter().map(|(v, _)| v).collect();
    let replaced = Replaced { own: &cand.loop_blocks, others: other_skipped, others_inputs: &others_inputs, sites: &sites, st, kept_blocks: &kept_blocks, kept_sites: &kept_sites, konst: &konst, hit_seeds, callback_only: false, acc_vals: &no_accs, own_inputs: Some(&own_inputs) };
    for &v in &unproven {
        let mut proof = observable_past(p, v, true, &replaced);
        if proof.is_err()
            && super::super::shader::rt_spill_exception()
            && let Some(e) = spill_entry(ir, cand, v)
        {
            if why_enabled() {
                eprintln!("HWRT-SPILL {v:?}: the walk's spill register, given its value from before the walk {e:?}");
            }
            for lo in live_outs.iter_mut().filter(|lo| lo.0 == v) {
                lo.1 = LiveOutKind::SpillEntry(e);
            }
            proof = Ok(());
        }
        if why_enabled() {
            eprintln!("HWRT-DZ {v:?}: {proof:?}");
        }
        if let Err(e) = proof {
            let def = match (ir.def_inst.get(&v), ir.def_phi.get(&v)) {
                (Some(&s), _) => format!("B{}:{} {}", s.0, s.1, ir.inst(s).name()),
                (_, Some(&(b, pi))) => format!("phi B{b}:{pi} {:?}", p.blocks[b].phis[pi].reg),
                _ => "?".to_owned(),
            };
            let why = format!("unrecognized live-out value {v:?} ({def}) that the program observes: {e}");
            if !pragmatic {
                return Err(why);
            }
            heuristic.push(why);
        }
    }

    // 12. A committed node pointer the query gives as `hit ? other : miss` (`miss` the walk's own
    //     starting value): its uses must be the replaced attribute loads and equality tests
    //     against `miss`, nothing else.
    // The query gives every exit's copy of one committed pointer (same header join) the same
    // value: they are followed together.
    let mut done_hit: HashSet<Value> = HashSet::new();
    for &(v, kind, init) in &live_outs {
        if !matches!(kind, LiveOutKind::CommittedHitSentinel) || !done_hit.insert(v) {
            continue;
        }
        let group: Vec<Value> = live_outs.iter().filter(|lo| matches!(lo.1, LiveOutKind::CommittedHitSentinel) && lo.2 == init && init.is_some()).map(|lo| lo.0).chain(std::iter::once(v)).collect::<HashSet<_>>().into_iter().collect();
        done_hit.extend(group.iter().copied());
        let miss = init.and_then(|hp| ir.header_phi_entry_val(hp, &cand.loop_blocks));
        let Some(miss) = miss.filter(|&m| Some(m) != init) else {
            return Err(format!("committed node pointer {v:?} without one starting value"));
        };
        // A start that is another walk's committed pointer (a chain): tests against the chain's
        // miss constant only.
        let test = match ir.const_val(miss) {
            Some(k) => (miss, Some(k)),
            None => match chain_miss(ir, miss, hit_lives) {
                Some(k) => (NO_VALUE, Some(k)),
                None => (miss, None),
            },
        };
        let proof = status_only_past(p, &group, &replaced, test);
        if why_enabled() {
            eprintln!("HWRT-HIT {v:?} miss {miss:?} = {:?}: {proof:?}; live-outs {:?}", ir.const_val(miss), live_outs.iter().map(|lo| (lo.0, lo.1, lo.2)).collect::<Vec<_>>());
            if proof.is_err() {
                for (b, blk) in p.blocks.iter().enumerate() {
                    for ph in &blk.phis {
                        if ph.args.contains(&v) {
                            let args: Vec<String> = ph.args.iter().map(|&a| format!("{a:?}={:?}", ir.const_val(a))).collect();
                            eprintln!("  HWRT-HIT-PHI B{b} {:?} {:?}: {}", ph.reg, ph.value, args.join(" "));
                        }
                    }
                }
            }
        }
        if let Err(e) = proof {
            let why = format!("committed node pointer {v:?} used past the walk beyond its hit status: {e}");
            if !pragmatic {
                return Err(why);
            }
            heuristic.push(why);
        }
    }

    // 13. What the callback is given in place of the walk's values (C10): candidate node
    //     pointers and flags read only by the replaced candidate attribute loads; `1 / denom`
    //     only by its sign (given from the front face); the committed pointers so far only by
    //     equality with their starting values; old destinations nothing reads.
    if let Some(cb) = &cand.tri_info.callback {
        let miss = |hp: Option<Value>| hp.and_then(|h| ir.header_phi_entry_val(h, &cand.loop_blocks).filter(|&m| m != h));
        let mut checks: Vec<(Value, Tests, &str)> = Vec::new();
        for &v in cb.cand_tris.iter().chain(&cb.cand_insts) {
            checks.push((v, Tests::Candidate, "candidate node pointer"));
        }
        // An old destination the callback's lowering binds to its real value first (the query's
        // committed and candidate state, forwarded values, accumulators: `Lower::emit_ray_query`
        // binds them before giving the rest 0) is not given 0: nothing to prove for it.
        let mut bound: HashSet<Value> = [Some(cb.cand_t), cb.cand_ff, cb.cand_inv_d, cb.cand_u, cb.cand_v, Some(cb.committed_t_old), cb.committed_u_old, cb.committed_v_old, cb.committed_ff_old, cb.committed_tri_old, cb.committed_inst_old]
            .into_iter()
            .flatten()
            .collect();
        bound.extend(cb.cand_tris.iter().chain(&cb.cand_insts).copied());
        bound.extend(cb.forwarded_in_loop_vals.iter().map(|&(rv, _)| rv));
        for acc in &accumulators {
            bound.insert(acc.header_phi);
            bound.extend(acc.in_loop_vals.iter().copied());
        }
        for &v in &cb.cand_flags {
            checks.push((v, Tests::None, "candidate flags"));
        }
        for &v in cb.dead_old_dsts.iter().filter(|v| !bound.contains(v) && !cb.cand_flags.contains(v)) {
            checks.push((v, Tests::None, "old destination given 0"));
        }
        if let Some(v) = cb.cand_inv_d {
            checks.push((v, Tests::Sign, "candidate 1 / denominator"));
        }
        for (old, hp) in [(cb.committed_tri_old, cand.tri_info.hit_tri_phi), (cb.committed_inst_old, cand.tri_info.hit_inst_phi)] {
            if let Some(v) = old {
                let Some(m) = miss(hp) else {
                    return Err(format!("committed node pointer so far {v:?} without one starting value"));
                };
                checks.push((v, Tests::EqualTo(m, ir.const_val(m)), "committed node pointer so far"));
            }
        }
        let acc_vals: HashSet<Value> = accumulators.iter().flat_map(|a| std::iter::once(a.header_phi).chain(std::iter::once(a.next_val)).chain(a.in_loop_vals.iter().copied()).chain(a.out_vals.iter().copied())).collect();
        let cb_replaced = Replaced { callback_only: true, acc_vals: &acc_vals, ..replaced };
        for (v, tests, what) in checks {
            let proof = observed_past(p, v, true, &cb_replaced, tests);
            if why_enabled() {
                eprintln!("HWRT-CB {what} {v:?}: {proof:?}");
            }
            if let Err(e) = proof {
                let def = match (ir.def_inst.get(&v), ir.def_phi.get(&v)) {
                    (Some(&s), _) => format!("{:#x} {}", ir.inst(s).machine.offset, ir.inst(s).name()),
                    (_, Some(&(b, pi))) => format!("phi B{b} {:?}", p.blocks[b].phis[pi].reg),
                    _ => "?".to_owned(),
                };
                let why = format!("{what} {v:?} ({def}) given a value the callback observes: {e}");
                if !pragmatic {
                    return Err(why);
                }
                heuristic.push(why);
            }
        }
    }

    // 15. The structure's quantisation header, given as "not quantised": it decides only the
    //     dequantisation the title's code would apply to the vertices the query gives already in
    //     object space (rq_vertices.rs).
    let headers: Vec<Value> = attr_loads
        .iter()
        .filter(|(_, al)| matches!(al.kind, AttrKind::UnquantisedHeader))
        .filter_map(|&(site, _)| primary_write(ir.inst(site)))
        .collect();
    if !headers.is_empty() {
        let skip: HashSet<usize> = cand.loop_blocks.iter().chain(other_skipped).copied().collect();
        if let Err(e) = super::rq_vertices::header_unread(p, ir, st, &headers, &skip) {
            let why = format!("the structure's quantisation header: {e}");
            if !pragmatic {
                return Err(why);
            }
            heuristic.push(why);
        }
    }

    // 15b. A bottom level's scene bounds, read by the console's code only for a translated
    //      instance: never run once the instance's compression parameters are given as
    //      "not transformed" (the world-to-object matrix is the host's, in object space).
    let bounds: Vec<Site> = attr_loads.iter().filter(|(_, al)| matches!(al.kind, AttrKind::UnreadBounds(_))).map(|&(s, _)| s).collect();
    if !bounds.is_empty() {
        let params: Vec<Value> = attr_loads
            .iter()
            .filter(|(_, al)| matches!(al.kind, AttrKind::UntransformedInstance))
            .filter_map(|&(site, _)| primary_write(ir.inst(site)))
            .collect();
        let skip: HashSet<usize> = cand.loop_blocks.iter().chain(other_skipped).copied().collect();
        // Not strict: the console's code computes its correction from these words (a scale of
        // exactly 1 for the unscaled exponents, no translation, no rotation), which the lift
        // gives as they are; only the bounds loads must not run.
        let proven = super::rq_vertices::decided_by(p, ir, st, &params, UNTRANSFORMED_INSTANCE, &skip, "the instance's compression parameters", false)
            .map_err(|e| format!("the instance's compression parameters: {e}"))
            .and_then(|decided| match bounds.iter().find(|&&s| !super::rq_vertices::never_runs(st, s, &decided)) {
                Some(s) => Err(format!("a scene-bounds load at B{}:{} runs for an untransformed instance", s.0, s.1)),
                None => Ok(()),
            });
        if let Err(why) = proven {
            if !pragmatic {
                return Err(why);
            }
            heuristic.push(why);
        }
    }

    // 14. The loads the lift drops (a bottom level's base through a node pointer it gives as
    //     another value): nothing observable depends on what they would have read.
    for &site in &dead_sites_raw {
        for &(r, w) in &p.blocks[site.0].insts[site.1].writes {
            if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || r == Reg::Scc {
                continue;
            }
            if let Err(e) = observed_past(p, w, cand.loop_blocks.contains(&site.0), &replaced, Tests::None) {
                let why = format!("a load the lift drops at B{}:{} is read: {e}", site.0, site.1);
                if !pragmatic {
                    return Err(why);
                }
                heuristic.push(why);
            }
        }
    }

    let dead_sites = dead_sites_raw.into_iter().map(|s| (s, 0u32)).collect();
    Ok(FinalizedCandidate {
        live_outs,
        accumulators,
        attr_loads,
        dead_sites,
        committed_inst_vals,
        committed_tri_vals,
        heuristic,
    })
}

// ---------------------------------------------------------------------------
// Step 4: TLAS Source Tracing
// ---------------------------------------------------------------------------

enum TlasKind {
    Table((u8, u32)),
    Heap { const_off: u32, dynamic: Option<Value> },
}

struct TlasInfo {
    kind: TlasKind,
    /// Masked TLAS VA low (`s_and_b32 ..., d0, 0xffffff00`).
    tlas_lo_vals: HashSet<Value>,
    /// Shifted TLAS base low (`s_lshr_b64 ..., [d0:d1], 8`) and its direct
    /// non-PHI register copies (used to identify cross-query merge PHIs).
    tlas_shr8_lo_vals: HashSet<Value>,
}

fn trace_tlas_source(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    bvh_ptr_lo: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<TlasInfo, String> {
    // `bvh_ptr_lo` is `v_add_co_u32(v_lshlrev_b64(cur_base, 5), cur_node)`.
    let add_site = *ir
        .def_inst
        .get(&bvh_ptr_lo)
        .ok_or("bvh ptr_lo has no def inst")?;
    let add_inst = ir.inst(add_site);
    let Fields::Valu(add_v) = &add_inst.fields else {
        return Err("bvh ptr_lo def is not VALU".to_owned());
    };
    let mut cur_base_val = None;
    for op in &add_v.src {
        if let Some(sv) = read_op(add_inst, op)
            && let Some(&shl_site) = ir.def_inst.get(&sv)
        {
            let shl_inst = ir.inst(shl_site);
            if shl_inst.name() == "v_lshlrev_b64"
                && let Fields::Valu(shl_v) = &shl_inst.fields
                && shl_v.src.len() >= 2
                && const_u32(&shl_v.src[0]) == Some(5)
            {
                cur_base_val = read_op_word(shl_inst, &shl_v.src[1], 0);
            }
        }
    }
    let cur_base_val = cur_base_val.ok_or("cannot find v_lshlrev_b64(..., 5) feeding bvh ptr")?;
    let base_phi = ir
        .trace_to_header_phi(cur_base_val, header, loop_blocks)
        .ok_or("cannot trace cur_base to header PHI")?;
    let entry_base = ir
        .header_phi_entry_val(base_phi, loop_blocks)
        .ok_or("cur_base PHI has no entry value")?;
    let tlas_base_lo = ir.strip_mov(entry_base);

    // `tlas_base_lo` comes from `s_lshr_b64 s[base_lo:base_hi], s[d0:d1], 8`.
    let shr_site = *ir
        .def_inst
        .get(&tlas_base_lo)
        .ok_or("tlas_base_lo has no def")?;
    trace_tlas_from_shr(parts, ir, shr_site)
}

/// Traces a Template B outer `image_bvh_intersect_ray`'s `rsrc[0]` (`tlas_base_lo`)
/// back through copies, `v_readlane_b32`/`v_readfirstlane_b32`, and `outer_header`
/// PHIs to `s_lshr_b64`.
fn trace_tlas_source_bvh32(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    rsrc_lo: Value,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
) -> Result<TlasInfo, String> {
    let mut cur = rsrc_lo;
    let mut visited = HashSet::new();
    let mut shr_site = None;
    for _ in 0..32 {
        if !visited.insert(cur) {
            break;
        }
        if let Some(&(pb, pi)) = ir.def_phi.get(&cur) {
            if pb == outer_header {
                if let Some(ev) = ir.header_phi_entry_val(cur, outer_blocks) {
                    cur = ev;
                    continue;
                }
                break;
            }
            let blk = &ir.p.blocks[pb];
            if let Some(&arg) = blk
                .preds
                .iter()
                .zip(&blk.phis[pi].args)
                .find(|&(&pr, _)| ir.rpo[pr] < ir.rpo[pb])
                .map(|(_, a)| a)
            {
                cur = arg;
                continue;
            }
            break;
        }
        let Some(&site) = ir.def_inst.get(&cur) else {
            break;
        };
        let inst = ir.inst(site);
        match (inst.name(), &inst.fields) {
            ("s_lshr_b64", _) => {
                shr_site = Some(site);
                break;
            }
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                if let Some(n) = read_op(inst, &src[0]) {
                    cur = n;
                    continue;
                }
            }
            ("v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32", Fields::Valu(val))
                if !val.src.is_empty() =>
            {
                if let Some(n) = read_op(inst, &val.src[0]) {
                    cur = n;
                    continue;
                }
            }
            _ => {}
        }
        break;
    }
    let shr_site = shr_site.ok_or("cannot trace bvh32 rsrc[0] back to s_lshr_b64")?;
    let tlas_info = trace_tlas_from_shr(parts, ir, shr_site)?;

    Ok(tlas_info)
}

fn trace_tlas_from_shr(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    shr_site: Site,
) -> Result<TlasInfo, String> {
    let shr_inst = ir.inst(shr_site);
    if shr_inst.name() != "s_lshr_b64" {
        return Err(format!("expected s_lshr_b64 for tlas_base, got {}", shr_inst.name()));
    }
    let Fields::Sop { src, dst, .. } = &shr_inst.fields else {
        return Err("s_lshr_b64 not Sop".to_owned());
    };
    let d0_raw = read_op_word(shr_inst, &src[0], 0).ok_or("missing s_lshr_b64 src lo")?;
    let d0 = ir.strip_mov(d0_raw);

    // `d0` is dword 0 of `s_load_dwordx4` (or `s_load_dwordx2`).
    let load_site = *ir.def_inst.get(&d0).ok_or("tlas d0 has no def")?;
    let load_inst = ir.inst(load_site);
    if !load_inst.name().starts_with("s_load_dword") {
        return Err(format!("expected s_load_dword* for TLAS descriptor, got {}", load_inst.name()));
    }
    let addr = parts
        .res
        .scalar
        .iter()
        .find(|&&(s, _)| s == load_site)
        .map(|&(_, a)| a)
        .ok_or("TLAS s_load not in res.scalar")?;
    let rp = parts
        .native
        .layout
        .get(addr.param)
        .copied()
        .ok_or("TLAS address param out of range")?;
    let kind = if rp.root == RootType::Table && addr.dynamic.is_none() && addr.offset.is_multiple_of(4) {
        TlasKind::Table((rp.slot, addr.offset / 4))
    } else if rp.root == RootType::ResourceHeap {
        TlasKind::Heap {
            const_off: addr.offset,
            dynamic: addr.dynamic,
        }
    } else {
        return Err(format!(
            "TLAS load not a supported table/heap source: root={:?} off={} dyn={:?}",
            rp.root, addr.offset, addr.dynamic
        ));
    };

    // Collect `d0` of `load_inst` and its masked VA forms:
    //  (1) `s_and_b32 ..., d0_copy, 0xffffff00`
    //  (2) `s_lshl_b64 ..., [base_lo_copy, _], 8` (Template B!)
    let Fields::Smem { data: Some(Operand::Scalar { code: ld_reg, dwords: ld_dw }), .. } =
        load_inst.fields
    else {
        return Err("TLAS s_load has non-scalar data".to_owned());
    };
    if ld_dw < 2 {
        return Err("TLAS s_load < 2 dwords".to_owned());
    }
    let ld_d0 = load_inst.write(Reg::S(ld_reg)).ok_or("missing ld_d0")?;

    let mut tlas_lo_vals = HashSet::new();
    let mut d0_copies = vec![ld_d0];
    let mut idx = 0;
    while idx < d0_copies.len() {
        let v = d0_copies[idx];
        idx += 1;
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                let ui = ir.inst(u);
                if ui.name() == "s_mov_b32"
                    && let Some(w) = primary_write(ui)
                    && !d0_copies.contains(&w)
                {
                    d0_copies.push(w);
                }
            }
        }
    }
    for &v in &d0_copies {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                let ui = ir.inst(u);
                if ui.name() == "s_and_b32"
                    && let Fields::Sop { src, .. } = &ui.fields
                    && src.iter().any(|o| const_u32(o) == Some(0xffff_ff00))
                    && let Some(w) = primary_write(ui)
                {
                    tlas_lo_vals.insert(w);
                }
            }
        }
    }

    // Also collect `s_lshl_b64 ..., [base_lo_copy, _], 8` from `shr_site` dst0,
    // and track direct non-PHI copies of `base_lo0` (`tlas_shr8_lo_vals`) for
    // cross-query Near+Far merge detection!
    let mut tlas_shr8_lo_vals = HashSet::new();
    if let Some(Operand::Scalar { code: shr_dst_reg, .. }) = *dst
        && let Some(base_lo0) = shr_inst.write(Reg::S(shr_dst_reg))
    {
        // Direct non-PHI copy closure for `tlas_shr8_lo_vals`.
        let mut shr_work = vec![base_lo0];
        tlas_shr8_lo_vals.insert(base_lo0);
        while let Some(bv) = shr_work.pop() {
            if let Some(uses) = ir.inst_uses.get(&bv) {
                for &u in uses {
                    let ui = ir.inst(u);
                    if matches!(ui.name(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32")
                        && ui.reads.iter().any(|&(r, rv)| rv == bv && is_explicit_read(ui, r))
                        && let Some(w) = primary_write(ui)
                        && tlas_shr8_lo_vals.insert(w)
                    {
                        shr_work.push(w);
                    }
                }
            }
        }

        let mut base_copies = vec![base_lo0];
        let mut seen_base = HashSet::from([base_lo0]);
        let mut bi = 0;
        while bi < base_copies.len() {
            let bv = base_copies[bi];
            bi += 1;
            if let Some(uses) = ir.inst_uses.get(&bv) {
                for &u in uses {
                    let ui = ir.inst(u);
                    if matches!(ui.name(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32")
                        && let Some(w) = primary_write(ui)
                        && seen_base.insert(w)
                    {
                        base_copies.push(w);
                    } else if ui.name() == "s_lshl_b64"
                        && let Fields::Sop { src: shl_src, dst: Some(Operand::Scalar { code: shl_dst, .. }), .. } = &ui.fields
                        && shl_src.len() >= 2
                        && const_u32(&shl_src[1]) == Some(8)
                        && read_op_word(ui, &shl_src[0], 0) == Some(bv)
                        && let Some(w) = ui.write(Reg::S(*shl_dst))
                    {
                        tlas_lo_vals.insert(w);
                    }
                }
            }
            if let Some(puses) = ir.phi_uses.get(&bv) {
                for &(pb, pi) in puses {
                    let pv = ir.p.blocks[pb].phis[pi].value;
                    if seen_base.insert(pv) {
                        base_copies.push(pv);
                    }
                }
            }
        }
    }

    let mut work: Vec<Value> = tlas_lo_vals.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                let ui = ir.inst(u);
                if matches!(ui.name(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32")
                    && let Some(w) = primary_write(ui)
                    && tlas_lo_vals.insert(w)
                {
                    work.push(w);
                }
            }
        }
    }

    Ok(TlasInfo {
        kind,
        tlas_lo_vals,
        tlas_shr8_lo_vals,
    })
}

/// Finds the Template B per-lane active mask (`v_and_b32 v_tmp, s_active, v_lshlrev_b32(v_mbcnt, 1)`)
/// in `outer_header` and returns `(Some(s_active_entry_mask_val), preloop_regs_to_clean)`.
fn find_bvh32_active_mask_and_preloop(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
) -> (Option<Value>, Vec<Value>) {
    let mut preloop_regs = Vec::new();
    let blk = &ir.p.blocks[outer_header];
    let mut lane_bit_vals: HashSet<Value> = HashSet::new();
    for inst in &blk.insts {
        if inst.name() == "v_lshlrev_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && const_u32(&v.src[1]) == Some(1)
            && let Some(w) = primary_write(inst)
        {
            lane_bit_vals.insert(w);
            if let Some(mb) = read_op(inst, &v.src[0]) {
                preloop_regs.push(mb);
            }
        }
    }
    for inst in &blk.insts {
        if inst.name() == "v_and_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            let s_act = if b.is_some_and(|x| lane_bit_vals.contains(&x)) {
                a
            } else if a.is_some_and(|x| lane_bit_vals.contains(&x)) {
                b
            } else {
                continue;
            };
            if let Some(sa) = s_act
                && let Some(sa_phi) = ir.trace_to_header_phi(sa, outer_header, outer_blocks)
                && let Some(entry_act) = ir.header_phi_entry_val(sa_phi, outer_blocks)
            {
                let m = if st.masks.contains_key(&entry_act) {
                    Some(entry_act)
                } else {
                    let s = ir.strip_mov(entry_act);
                    st.masks.contains_key(&s).then_some(s)
                };
                if m.is_some() {
                    return (m, preloop_regs);
                }
            }
        }
    }
    (None, preloop_regs)
}

// ---------------------------------------------------------------------------
// Step 5: Leaf / Instance Fetch Block
// ---------------------------------------------------------------------------

struct LeafFetchInfo {
    /// `inst_dwords[0]` plus any forward PHIs/copies inside `loop_blocks` (not crossing `header`).
    dw0_vals: HashSet<Value>,
    /// `cur_inst` VGPR/SGPR plus forward PHIs/copies inside `loop_blocks`.
    cur_inst_vals: HashSet<Value>,
    /// `cur_tri` VGPR written when `kind != 6` plus forward PHIs/copies inside `loop_blocks`.
    cur_tri_vals: HashSet<Value>,
    /// Triangle dword 12 (`tri_dw12`, loaded via `global_load_dword [tri+48]`), if separate from `dw0_vals`.
    tri_dw12_vals: HashSet<Value>,
}

/// Expands `root` forward through `v_mov_b32`, `s_mov_b32`, and PHIs inside `loop_blocks`
/// (stopping before `header` PHIs so we don't wrap around the back-edge).
fn expand_forward_in_loop(
    ir: &IrIndex<'_>,
    root: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> HashSet<Value> {
    let mut set = HashSet::from([root]);
    let mut work = vec![root];
    while let Some(v) = work.pop() {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                let is_mov = match (ui.name(), &ui.fields) {
                    ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                        read_op(ui, &val.src[0]) == Some(v)
                    }
                    ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                        read_op(ui, &src[0]) == Some(v)
                    }
                    _ => false,
                };
                if is_mov
                    && let Some(w) = primary_write(ui)
                    && set.insert(w)
                {
                    work.push(w);
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if pb != header && loop_blocks.contains(&pb) {
                    let pv = ir.p.blocks[pb].phis[pi].value;
                    if set.insert(pv) {
                        work.push(pv);
                    }
                }
            }
        }
    }
    set
}

fn find_leaf_fetch_info_bvh32(
    ir: &IrIndex<'_>,
    inner_bvh: Site,
    inner_v_node: Value,
    s_node_phi: Value,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
    inner_blocks: &HashSet<usize>,
) -> Result<LeafFetchInfo, String> {
    // 1. Collect outer instance `s_load_dwordx4` dword 0 values in `outer_blocks \ inner_blocks`
    //    (skipping the transform-matrix loads at offsets 0x40/0x50/0x60!).
    let mut dw0_vals = HashSet::new();
    for &b in outer_blocks {
        if inner_blocks.contains(&b) {
            continue;
        }
        for inst in &ir.p.blocks[b].insts {
            if inst.name() == "s_load_dwordx4"
                && let Fields::Smem { data: Some(Operand::Scalar { code, .. }), soffset, offset, .. } = &inst.fields
                && *offset == 0
                && const_u32(soffset) == Some(0)
                && let Some(d0) = inst.write(Reg::S(*code))
            {
                dw0_vals.extend(expand_forward_in_loop(ir, d0, outer_header, outer_blocks));
            }
        }
    }
    if dw0_vals.is_empty() {
        return Err("no outer s_load_dwordx4 instance fetch in bvh32 loop".to_owned());
    }

    // 2. Collect `cur_inst_vals` from scalar `s_node_phi`!
    let cur_inst_vals = expand_forward_in_loop(ir, s_node_phi, outer_header, outer_blocks);

    // 3. Inside `inner_blocks` (dominated by `inner_bvh.0`), find the `global_load_dword`
    //    fetching `[tri_node + 48]` and its companion `v_mov_b32 v_cur_tri, inner_v_node`!
    let mut cur_tri_val = None;
    let mut tri_dw12_val = None;
    for &b in inner_blocks {
        if !ir.dominates(inner_bvh.0, b) {
            continue;
        }
        let blk = &ir.p.blocks[b];
        let mut blk_has_tri_load = false;
        for inst in &blk.insts {
            if inst.name() == "global_load_dword"
                && let Fields::Flat { addr: Some(addr_op), .. } = &inst.fields
                && let Some(alo) = read_op_word(inst, addr_op, 0)
            {
                let (_, off) = strip_const_byte_offset(ir, alo, 0);
                if off == 48 {
                    blk_has_tri_load = true;
                    tri_dw12_val = primary_write(inst);
                }
            }
        }
        if blk_has_tri_load {
            for inst in &blk.insts {
                if inst.name() == "v_mov_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() == 1
                    && read_op(inst, &v.src[0]) == Some(inner_v_node)
                {
                    cur_tri_val = primary_write(inst);
                    break;
                }
            }
            if cur_tri_val.is_some() {
                break;
            }
        }
    }
    let cur_tri_val = cur_tri_val.ok_or("cannot find inner bvh32 cur_tri copy beside [tri+48] load")?;
    let cur_tri_vals = expand_forward_in_loop(ir, cur_tri_val, outer_header, outer_blocks);
    let tri_dw12_vals = tri_dw12_val
        .map(|v| expand_forward_in_loop(ir, v, outer_header, outer_blocks))
        .unwrap_or_default();

    Ok(LeafFetchInfo {
        dw0_vals,
        cur_inst_vals,
        cur_tri_vals,
        tri_dw12_vals,
    })
}

fn find_leaf_fetch_info(
    ir: &IrIndex<'_>,
    bvh_site: Site,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<LeafFetchInfo, String> {
    // Inside `loop_blocks`, dominated by `bvh_site.0`, find the single
    // `global_load_dwordx4` that loads 4 dwords at `node_addr | 48`.
    let mut found = None;
    for &b in loop_blocks {
        if !ir.dominates(bvh_site.0, b) {
            continue;
        }
        let block = &ir.p.blocks[b];
        for (i, inst) in block.insts.iter().enumerate() {
            // The leaf fetch reads at the node's own address (`node | 48`, no instruction
            // offset); a load at an offset reads another node field (the console's compiler
            // reads the triangle node's words at `inst_offset` from the node address).
            let at_node = matches!(inst.fields, Fields::Flat { offset: 0, .. });
            if inst.name() == "global_load_dwordx4" && at_node {
                if found.is_some() {
                    return Err("multiple global_load_dwordx4 inside BVH loop".to_owned());
                }
                found = Some((b, i));
            }
        }
    }
    let load_site = found.ok_or("no global_load_dwordx4 leaf/instance fetch in BVH loop")?;
    let load_inst = ir.inst(load_site);
    let Fields::Flat { dst: Some(Operand::Vector { reg, .. }), .. } = load_inst.fields else {
        return Err("leaf global_load_dwordx4 has non-vector dst".to_owned());
    };
    let inst_dwords: [Value; 4] = [0, 1, 2, 3]
        .map(|k| load_inst.write(Reg::V(reg + k)).ok_or("missing dwordx4 dst"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();

    // In the same block as `load_site`, find `v_cmp_eq_u32 is_inst, 6, v_kind`
    // and the two `v_cndmask_b32` writing `cur_inst` (when true) and `cur_tri` (when false)!
    let blk = &ir.p.blocks[load_site.0];
    let mut is_inst_mask = None;
    let mut cur_node_val = None;
    for inst in &blk.insts {
        if inst.name() == "v_lshrrev_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && const_u32(&v.src[0]) == Some(3)
        {
            cur_node_val = read_op(inst, &v.src[1]);
        }
        if inst.name() == "v_cmp_eq_u32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && (const_u32(&v.src[0]) == Some(6) || const_u32(&v.src[1]) == Some(6))
        {
            is_inst_mask = primary_write(inst);
        }
    }
    let is_inst_mask = is_inst_mask.ok_or("cannot find v_cmp_eq_u32(..., 6, kind) in leaf fetch block")?;
    let cur_node_val = cur_node_val.ok_or("cannot find cur_node in leaf fetch block")?;

    let mut cur_inst_val = None;
    let mut cur_tri_val = None;
    for inst in &blk.insts {
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 3
            && read_op(inst, &v.src[2]) == Some(is_inst_mask)
        {
            let s0 = read_op(inst, &v.src[0]);
            let s1 = read_op(inst, &v.src[1]);
            if s1 == Some(cur_node_val) {
                cur_inst_val = primary_write(inst);
            } else if s0 == Some(cur_node_val) {
                cur_tri_val = primary_write(inst);
            }
        }
    }
    let cur_inst_val = cur_inst_val.ok_or("cannot find cur_inst cndmask in leaf fetch block")?;
    let cur_tri_val = cur_tri_val.ok_or("cannot find cur_tri cndmask in leaf fetch block")?;
    let dw0_vals = expand_forward_in_loop(ir, inst_dwords[0], header, loop_blocks);
    let cur_inst_vals = expand_forward_in_loop(ir, cur_inst_val, header, loop_blocks);
    let cur_tri_vals = expand_forward_in_loop(ir, cur_tri_val, header, loop_blocks);

    Ok(LeafFetchInfo {
        tri_dw12_vals: dw0_vals.clone(),
        dw0_vals,
        cur_inst_vals,
        cur_tri_vals,
    })
}

// ---------------------------------------------------------------------------
// Step 6: Instance Block (`kind == 6`): Mask & Cull/Opacity Flags
// ---------------------------------------------------------------------------

struct InstanceBlockInfo {
    mask: InstanceMask,
    /// `RAY_FLAG_CULL_BACK_FACING_TRIANGLES` / `CULL_FRONT` / `NONE`.
    cull_flags: u32,
    /// `RAY_FLAG_FORCE_OPAQUE` / `FORCE_NON_OPAQUE` / `NONE`.
    opacity_flags: u32,
    /// Optional dynamic `RAY_FLAG_*` register passed directly to `TraceRayInline`.
    dyn_ray_flags: Option<Value>,
    /// The `v_flags` value updated by `v_bfi_b32 ..., 60, ...` (or its final `v_bfi_b32 ..., 0xffffff80, ...`).
    flags_bfi_val: Value,
}

fn find_instance_block_info(
    ir: &IrIndex<'_>,
    leaf: &LeafFetchInfo,
    loop_blocks: &HashSet<usize>,
) -> Result<InstanceBlockInfo, String> {
    // 6a. Extract instance mask from uses of `leaf.inst_dwords[0]` (offset 48:
    //     bits[23:0]=InstanceID, bits[31:24]=InstanceMask) inside `loop_blocks`.
    //     NOTE: in the triangle block `inst_dwords[0]` is ALSO used as tri_dw12
    //     (`v_lshrrev_b32 ..., 7, inst_dw0` and `v_and_or_b32 ..., inst_dw0, 1, ...`),
    //     so filter specifically for mask tests on bits 24..31!
    let mut mask = None;
    'mask_search: for &dw0 in &leaf.dw0_vals {
        let Some(uses) = ir.inst_uses.get(&dw0) else { continue };
        for &u in uses {
            if !loop_blocks.contains(&u.0) {
                continue;
            }
            let inst = ir.inst(u);
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            match inst.name() {
                "v_lshrrev_b32" if v.src.len() >= 2 => {
                    if let Some(shift) = const_u32(&v.src[0])
                        && (24..=31).contains(&shift)
                        && read_op(inst, &v.src[1]) == Some(dw0)
                    {
                        mask = Some(InstanceMask::Const(1u8 << (shift - 24)));
                        break 'mask_search;
                    }
                }
                "v_and_b32" if v.src.len() >= 2 => {
                    let other = if read_op(inst, &v.src[0]) == Some(dw0) {
                        &v.src[1]
                    } else if read_op(inst, &v.src[1]) == Some(dw0) {
                        &v.src[0]
                    } else {
                        continue;
                    };
                    let imm_opt = const_u32(other)
                        .or_else(|| read_op(inst, other).and_then(|x| ir.const_val(x)));
                    if let Some(imm) = imm_opt {
                        if imm != 0 && (imm & 0x00ff_ffff) == 0 {
                            mask = Some(InstanceMask::Const((imm >> 24) as u8));
                            break 'mask_search;
                        }
                    } else if let Some(sv) = read_op(inst, other) {
                        // Dynamic mask: check if `sv = raw_mask << 24`!
                        if let Some(&shl_site) = ir.def_inst.get(&sv) {
                            let shl_inst = ir.inst(shl_site);
                            let shifted = match (shl_inst.name(), &shl_inst.fields) {
                                ("s_lshl_b32", Fields::Sop { src, .. })
                                    if src.len() >= 2 && const_u32(&src[1]) == Some(24) =>
                                {
                                    read_op(shl_inst, &src[0])
                                }
                                ("v_lshlrev_b32", Fields::Valu(sv2))
                                    if sv2.src.len() >= 2 && const_u32(&sv2.src[0]) == Some(24) =>
                                {
                                    read_op(shl_inst, &sv2.src[1])
                                }
                                _ => None,
                            };
                            if let Some(raw) = shifted
                                && !ir.def_block.get(&raw).is_some_and(|b| loop_blocks.contains(b))
                            {
                                mask = Some(InstanceMask::Value(raw));
                                break 'mask_search;
                            }
                        }
                        if !ir.def_block.get(&sv).is_some_and(|b| loop_blocks.contains(b)) {
                            mask = Some(InstanceMask::ValueShr24(sv));
                            break 'mask_search;
                        }
                    }
                }
                // The console's compiler also writes the test straight into EXEC (`v_cmpx`).
                "v_cmp_lt_u32" | "v_cmpx_lt_u32" if v.src.len() >= 2 => {
                    // `K < dw0` where `K + 1 == 1 << N` (24 <= N <= 31), e.g. `0x00ffffff` -> 0xFF, `0x3fffffff` -> 0xC0!
                    if let Some(k) = const_u32(&v.src[0])
                        && read_op(inst, &v.src[1]) == Some(dw0)
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mask = mask.ok_or("cannot determine instance mask in kind==6 block")?;
    let (cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val) =
        extract_cull_opacity_from_bfi60(ir, loop_blocks)?;

    Ok(InstanceBlockInfo {
        mask,
        cull_flags,
        opacity_flags,
        dyn_ray_flags,
        flags_bfi_val,
    })
}

/// Template B (`bvh32`) scalar instance mask extraction (in `outer_blocks \ inner_blocks`)
/// plus shared `v_bfi_b32(..., 60, ...)` cull & opacity extraction.
fn find_instance_block_info_bvh32(
    ir: &IrIndex<'_>,
    leaf: &LeafFetchInfo,
    outer_blocks: &HashSet<usize>,
    inner_blocks: &HashSet<usize>,
) -> Result<InstanceBlockInfo, String> {
    let mut mask = None;
    'mask_search: for &dw0 in &leaf.dw0_vals {
        let Some(uses) = ir.inst_uses.get(&dw0) else { continue };
        for &u in uses {
            if !outer_blocks.contains(&u.0) || inner_blocks.contains(&u.0) {
                continue;
            }
            let inst = ir.inst(u);
            let Fields::Sop { src, .. } = &inst.fields else {
                continue;
            };
            match inst.name() {
                "s_and_b32" if src.len() >= 2 => {
                    let other = if read_op(inst, &src[0]) == Some(dw0) {
                        &src[1]
                    } else if read_op(inst, &src[1]) == Some(dw0) {
                        &src[0]
                    } else {
                        continue;
                    };
                    let imm_opt = const_u32(other)
                        .or_else(|| read_op(inst, other).and_then(|x| ir.const_val(x)));
                    if let Some(imm) = imm_opt {
                        if imm != 0 && (imm & 0x00ff_ffff) == 0 {
                            mask = Some(InstanceMask::Const((imm >> 24) as u8));
                            break 'mask_search;
                        }
                    } else if let Some(sv) = read_op(inst, other) {
                        if let Some(&shl_site) = ir.def_inst.get(&sv) {
                            let shl_inst = ir.inst(shl_site);
                            if shl_inst.name() == "s_lshl_b32"
                                && let Fields::Sop { src: ss, .. } = &shl_inst.fields
                                && ss.len() >= 2
                                && const_u32(&ss[1]) == Some(24)
                                && let Some(raw) = read_op(shl_inst, &ss[0])
                                && !ir.def_block.get(&raw).is_some_and(|b| outer_blocks.contains(b))
                            {
                                mask = Some(InstanceMask::Value(raw));
                                break 'mask_search;
                            }
                        }
                        if !ir.def_block.get(&sv).is_some_and(|b| outer_blocks.contains(b)) {
                            mask = Some(InstanceMask::ValueShr24(sv));
                            break 'mask_search;
                        }
                    }
                }
                // `s_cmp_lt_i32 dw0, 0` / `s_cmp_ge_i32 dw0, 0` / `s_cmp_gt_i32 0, dw0` -> bit 31 (`0x80`)!
                "s_cmp_lt_i32" | "s_cmp_ge_i32"
                    if src.len() >= 2
                        && read_op(inst, &src[0]) == Some(dw0)
                        && const_u32(&src[1]) == Some(0) =>
                {
                    mask = Some(InstanceMask::Const(0x80));
                    break 'mask_search;
                }
                "s_cmp_gt_i32" | "s_cmp_le_i32"
                    if src.len() >= 2
                        && const_u32(&src[0]) == Some(0)
                        && read_op(inst, &src[1]) == Some(dw0) =>
                {
                    mask = Some(InstanceMask::Const(0x80));
                    break 'mask_search;
                }
                // `s_lshr_b32 dst, dw0, shift` where `shift in 24..=31` (e.g. `s_lshr_b32 s0, s0, 30; s_and_b32 s0, 1, s0`)!
                "s_lshr_b32"
                    if src.len() >= 2
                        && read_op(inst, &src[0]) == Some(dw0)
                        && const_u32(&src[1]).is_some_and(|s| (24..=31).contains(&s)) =>
                {
                    let shift = const_u32(&src[1]).unwrap();
                    let mut m = 1u32 << (shift - 24);
                    // Check if shifted value is masked by a multi-bit constant (e.g. `s_and_b32 ..., k`)!
                    if let Some(w) = primary_write(inst)
                        && let Some(wuses) = ir.inst_uses.get(&w)
                    {
                        for &wu in wuses {
                            let wui = ir.inst(wu);
                            if wui.name() == "s_and_b32"
                                && let Fields::Sop { src: ws, .. } = &wui.fields
                                && ws.len() >= 2
                                && let Some(k) = const_u32(&ws[0]).or_else(|| const_u32(&ws[1]))
                            {
                                m = (k << (shift - 24)) & 0xff;
                                break;
                            }
                        }
                    }
                    if m != 0 {
                        mask = Some(InstanceMask::Const(m as u8));
                        break 'mask_search;
                    }
                }
                "s_bfe_u32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    if let Some(imm) = const_u32(&src[1]) {
                        let off = imm & 0x1f;
                        let width = (imm >> 16) & 0x7f;
                        if off >= 24 && (1..=8).contains(&width) {
                            let m = (((1u32 << width) - 1) << (off - 24)) & 0xff;
                            if m != 0 {
                                mask = Some(InstanceMask::Const(m as u8));
                                break 'mask_search;
                            }
                        }
                    }
                }
                "s_bitcmp1_b32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    if let Some(bit) = const_u32(&src[1])
                        && (24..=31).contains(&bit)
                    {
                        mask = Some(InstanceMask::Const(1u8 << (bit - 24)));
                        break 'mask_search;
                    }
                }
                "s_cmp_lt_u32" if src.len() >= 2 && read_op(inst, &src[1]) == Some(dw0) => {
                    let k_opt = const_u32(&src[0])
                        .or_else(|| read_op(inst, &src[0]).and_then(|x| ir.const_val(x)));
                    if let Some(k) = k_opt
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                "s_cmp_gt_u32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    let k_opt = const_u32(&src[1])
                        .or_else(|| read_op(inst, &src[1]).and_then(|x| ir.const_val(x)));
                    if let Some(k) = k_opt
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mask = mask.ok_or("cannot determine scalar instance mask in bvh32 outer loop")?;
    let (cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val) =
        extract_cull_opacity_from_bfi60(ir, outer_blocks)?;

    Ok(InstanceBlockInfo {
        mask,
        cull_flags,
        opacity_flags,
        dyn_ray_flags,
        flags_bfi_val,
    })
}

/// Shared Step 6b: extracts cull & opacity flags (plus optional dynamic `RayFlags`)
/// from `v_bfi_b32 ..., 60, ...`.
fn extract_cull_opacity_from_bfi60(
    ir: &IrIndex<'_>,
    loop_blocks: &HashSet<usize>,
) -> Result<(u32, u32, Option<Value>, Value), String> {
    let mut bfi_site = None;
    for &b in loop_blocks {
        for (i, inst) in ir.p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "v_bfi_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 3
                && const_u32(&v.src[0]) == Some(60)
            {
                bfi_site = Some((b, i));
                break;
            }
        }
    }
    let bfi_site = bfi_site.ok_or("cannot find v_bfi_b32(..., 60, ...) in instance block")?;
    let bfi_inst = ir.inst(bfi_site);
    let Fields::Valu(bfi_v) = &bfi_inst.fields else {
        unreachable!()
    };
    let flags_bfi_val = primary_write(bfi_inst).ok_or("missing bfi dst")?;
    let shl2_val = read_op(bfi_inst, &bfi_v.src[1]).ok_or("missing bfi src1")?;
    let shl2_site = *ir.def_inst.get(&shl2_val).ok_or("no def for bfi src1")?;
    let shl2_inst = ir.inst(shl2_site);
    if shl2_inst.name() != "v_lshlrev_b32" {
        return Err(format!("expected v_lshlrev_b32 feeding bfi 60, got {}", shl2_inst.name()));
    }
    let Fields::Valu(shl2_v) = &shl2_inst.fields else {
        unreachable!()
    };
    let packed_val = read_op(shl2_inst, &shl2_v.src[1]).ok_or("missing shl2 src1")?;
    let packed_site = *ir.def_inst.get(&packed_val).ok_or("no def for packed flags")?;
    let packed_inst = ir.inst(packed_site);

    // `packed_inst` is `v_and_or_b32 dst, cull_val, 3, opacity_op`
    // OR `v_or_b32 dst, opacity_op, v_and_b32(3, cull_val)`.
    let (cull_val, opacity_op) = match (packed_inst.name(), &packed_inst.fields) {
        ("v_and_or_b32", Fields::Valu(v)) if v.src.len() >= 3 && const_u32(&v.src[1]) == Some(3) => {
            (read_op(packed_inst, &v.src[0]).ok_or("missing and_or src0")?, v.src[2])
        }
        ("v_or_b32", Fields::Valu(v)) if v.src.len() >= 2 => {
            // Find which arm is `v_and_b32(..., 3, cull_val)`.
            let mut found = None;
            for (a, b) in [(0, 1), (1, 0)] {
                if let Some(av) = read_op(packed_inst, &v.src[a])
                    && let Some(&and_site) = ir.def_inst.get(&av)
                    && ir.inst(and_site).name() == "v_and_b32"
                    && let Fields::Valu(av2) = &ir.inst(and_site).fields
                    && av2.src.len() >= 2
                {
                    if const_u32(&av2.src[0]) == Some(3)
                        && let Some(cv) = read_op(ir.inst(and_site), &av2.src[1])
                    {
                        found = Some((cv, v.src[b]));
                    } else if const_u32(&av2.src[1]) == Some(3)
                        && let Some(cv) = read_op(ir.inst(and_site), &av2.src[0])
                    {
                        found = Some((cv, v.src[b]));
                    }
                }
            }
            found.ok_or("cannot parse v_or_b32 opacity/cull pattern")?
        }
        _ => return Err(format!("unexpected packed flags op: {}", packed_inst.name())),
    };

    let mut dyn_ray_flags = None;
    let opacity_flags = if let Some(c) = const_u32(&opacity_op) {
        match c {
            0 => ray_flag::NONE,
            4 => ray_flag::FORCE_OPAQUE,
            8 => ray_flag::FORCE_NON_OPAQUE,
            other => return Err(format!("unknown constant opacity bits {other}")),
        }
    } else {
        // Check if `opacity_op` comes from `v_cndmask_b32(inst_op, v_and_b32(12, v_lshlrev_b32(2, dyn_flags)), _)`
        // (dynamic `RayFlags` passed to `TraceRayInline`, e.g. `CS_RTShadowTrace32HQ`!).
        if let Some(ov) = read_op(packed_inst, &opacity_op)
            && let Some(&cm_site) = ir.def_inst.get(&ov)
            && ir.inst(cm_site).name() == "v_cndmask_b32"
            && let Fields::Valu(cm_v) = &ir.inst(cm_site).fields
            && cm_v.src.len() >= 2
        {
            for op in [&cm_v.src[0], &cm_v.src[1]] {
                if let Some(av) = read_op(ir.inst(cm_site), op)
                    && let Some(&asite) = ir.def_inst.get(&av)
                    && ir.inst(asite).name() == "v_and_b32"
                    && let Fields::Valu(av2) = &ir.inst(asite).fields
                    && av2.src.len() >= 2
                {
                    let inner = if const_u32(&av2.src[0]) == Some(12) {
                        read_op(ir.inst(asite), &av2.src[1])
                    } else if const_u32(&av2.src[1]) == Some(12) {
                        read_op(ir.inst(asite), &av2.src[0])
                    } else {
                        None
                    };
                    if let Some(shv) = inner
                        && let Some(&ssite) = ir.def_inst.get(&shv)
                        && ir.inst(ssite).name() == "v_lshlrev_b32"
                        && let Fields::Valu(sv2) = &ir.inst(ssite).fields
                        && sv2.src.len() >= 2
                        && const_u32(&sv2.src[0]) == Some(2)
                        && let Some(df) = read_op(ir.inst(ssite), &sv2.src[1])
                        && !ir.def_block.get(&df).is_some_and(|b| loop_blocks.contains(b))
                    {
                        dyn_ray_flags = Some(df);
                    }
                }
            }
        }
        // Register from `v_and_b32`/`s_and_b32 ..., 12, byte3(inst_dw1)` -> respect instance/geom flags!
        ray_flag::NONE
    };

    // `cull_val` comes from `v_mul_i32_i24 dst, K, inst_cull` (or dynamic cull when `dyn_ray_flags` is set).
    let cull_site = *ir.def_inst.get(&cull_val).ok_or("no def for cull_val")?;
    let cull_inst = ir.inst(cull_site);
    if cull_inst.name() != "v_mul_i32_i24" {
        return Err(format!("expected v_mul_i32_i24 for cull, got {}", cull_inst.name()));
    }
    let Fields::Valu(cv) = &cull_inst.fields else {
        unreachable!()
    };
    let cull_flags = if let Some(k) = const_u32(&cv.src[0]).or_else(|| const_u32(&cv.src[1])) {
        match k as i32 {
            0 => ray_flag::NONE,
            1 => ray_flag::CULL_BACK_FACING_TRIANGLES,
            -1 => ray_flag::CULL_FRONT_FACING_TRIANGLES,
            other => return Err(format!("unexpected cull multiplier {other}")),
        }
    } else if dyn_ray_flags.is_some() {
        // Dynamic cull bits are already carried in `dyn_ray_flags` passed to `TraceRayInline`!
        ray_flag::NONE
    } else {
        // Check for dynamic cull dir `v_max_i32(-1, v_bfe_i32(dyn_flags, 4, 2))`
        // (e.g. `CS_RTDistantLODLightShadow`)!
        let mut dyn_cull_flags = None;
        for op in [&cv.src[0], &cv.src[1]] {
            if let Some(mv) = read_op(cull_inst, op)
                && let Some(&msite) = ir.def_inst.get(&mv)
                && ir.inst(msite).name() == "v_max_i32"
                && let Fields::Valu(mv2) = &ir.inst(msite).fields
                && mv2.src.len() >= 2
            {
                let inner = if const_u32(&mv2.src[0]) == Some(u32::MAX) {
                    read_op(ir.inst(msite), &mv2.src[1])
                } else if const_u32(&mv2.src[1]) == Some(u32::MAX) {
                    read_op(ir.inst(msite), &mv2.src[0])
                } else {
                    None
                };
                if let Some(bv) = inner
                    && let Some(&bsite) = ir.def_inst.get(&bv)
                    && ir.inst(bsite).name() == "v_bfe_i32"
                    && let Fields::Valu(bv2) = &ir.inst(bsite).fields
                    && bv2.src.len() >= 3
                    && const_u32(&bv2.src[1]) == Some(4)
                    && const_u32(&bv2.src[2]) == Some(2)
                    && let Some(df) = read_op(ir.inst(bsite), &bv2.src[0])
                    && !ir.def_block.get(&df).is_some_and(|b| loop_blocks.contains(b))
                {
                    dyn_cull_flags = Some(df);
                }
            }
        }
        if let Some(df) = dyn_cull_flags {
            dyn_ray_flags = Some(df);
            ray_flag::NONE
        } else {
            return Err("dynamic cull multiplier not yet supported".to_owned());
        }
    };

    Ok((cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val))
}

// ---------------------------------------------------------------------------
// Step 7: Triangle Hit Block & Optional Non-Opaque Candidate Callback
// ---------------------------------------------------------------------------

struct TriHitInfo {
    tmin: TMin,
    accept_first_hit: bool,
    cull_non_opaque: bool,
    cull_opaque: bool,
    hit_tri_phi: Option<Value>,
    hit_inst_phi: Option<Value>,
    hit_u_phi: Option<Value>,
    hit_v_phi: Option<Value>,
    hit_ff_phi: Option<Value>,
    callback: Option<Callback>,
    /// `v_flags` header PHI (if any).
    flags_phi: Option<Value>,
}

#[allow(clippy::too_many_arguments)]
fn find_triangle_hit_info(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    header: usize,
    _latch: usize,
    loop_blocks: &HashSet<usize>,
    bvh_res: [Value; 4],
    tmax_phi: Option<Value>,
    leaf: &LeafFetchInfo,
    inst_info: &InstanceBlockInfo,
) -> Result<TriHitInfo, String> {
    let p = parts.p;
    let st = parts.st;

    // 7a. Find `v_rcp_f32 v_inv_d, denom` inside `loop_blocks` (expanding `bvh_res[0..4]`
    //     forward through non-header merge PHIs, since the box branch may clobber the same VGPRs!).
    let num_vals = expand_forward_in_loop(ir, bvh_res[0], header, loop_blocks);
    let denom_vals = expand_forward_in_loop(ir, bvh_res[1], header, loop_blocks);
    let u_num_vals = expand_forward_in_loop(ir, bvh_res[2], header, loop_blocks);
    let v_num_vals = expand_forward_in_loop(ir, bvh_res[3], header, loop_blocks);
    let rcp_site = denom_vals
        .iter()
        .find_map(|dv| {
            ir.inst_uses.get(dv).and_then(|uses| {
                uses.iter()
                    .copied()
                    .find(|&s| loop_blocks.contains(&s.0) && ir.inst(s).name() == "v_rcp_f32")
            })
        })
        .ok_or("cannot find v_rcp_f32 of bvh denom in triangle block")?;
    let tri_block = rcp_site.0;
    let rcp_inst = ir.inst(rcp_site);
    let inv_d = primary_write(rcp_inst).ok_or("missing rcp dst")?;

    // Find `v_t = v_mul[_legacy]_f32(inv_d, bvh_res[0])` in `tri_block`.
    let mut v_t = None;
    let mut flags_vals_roots: Vec<Value> = Vec::new();
    let mut flags_phi = None;
    for (ii, inst) in p.blocks[tri_block].insts.iter().enumerate() {
        let name = inst.name();
        if matches!(name, "v_mul_legacy_f32" | "v_mul_f32")
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            if (a == Some(inv_d) && b.is_some_and(|x| num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| num_vals.contains(&x)))
            {
                v_t = primary_write(inst);
            }
        }
        // Also find `v_bfe_i32 ..., v_flags, 2, 2` to identify `v_flags` and `flags_phi`!
        if name == "v_bfe_i32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 3
            && const_u32(&v.src[1]) == Some(2)
            && const_u32(&v.src[2]) == Some(2)
            && let Some(fv) = read_op(inst, &v.src[0])
        {
            flags_vals_roots.push(fv);
            flags_phi = ir.trace_to_header_phi(fv, header, loop_blocks);
            if let Some(fp) = flags_phi {
                flags_vals_roots.push(fp);
            }
            let _ = ii;
        }
    }
    let v_t = v_t.ok_or("cannot find t = inv_d * num in triangle block")?;
    flags_vals_roots.push(inst_info.flags_bfi_val);

    // 7b. Extract `tmin` and `tmax_in_tri` from comparisons against `v_t` in `tri_block`.
    let is_tmax_val = |tv: Value| {
        tmax_phi.is_some() && ir.trace_to_header_phi(tv, header, loop_blocks) == tmax_phi
    };
    let mut tmin = None;
    let mut tmax_in_tri = None;
    for inst in &p.blocks[tri_block].insts {
        let name = inst.name();
        if !name.starts_with("v_cmp_") || !name.ends_with("_f32") {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if v.src.len() < 2 {
            continue;
        }
        let s0 = read_op(inst, &v.src[0]);
        let s1 = read_op(inst, &v.src[1]);
        match name {
            // `0 > t` (miss if negative) -> tmin = 0.0; OR `tmax > t` -> record tmax_in_tri!
            "v_cmp_gt_f32" if s1 == Some(v_t) => {
                if const_u32(&v.src[0]) == Some(0) {
                    tmin = Some(TMin::Zero);
                } else if let Some(k) = const_u32(&v.src[0]) {
                    // `K > t` against a literal: the running TMax is a loop join, never a
                    // constant, so the literal is the query's TMin.
                    tmin = Some(TMin::Const(k));
                } else if let Some(tv) = s0 {
                    if is_tmax_val(tv) {
                        tmax_in_tri = Some(tv);
                    } else if !ir.def_block.get(&tv).is_some_and(|b| loop_blocks.contains(b)) {
                        // `tmin > t` with TMin a value from before the loop (a root constant).
                        tmin = Some(TMin::Value(tv));
                    }
                }
            }
            // `0 <= t` (hit if non-negative) -> tmin = 0.0
            "v_cmp_le_f32" if const_u32(&v.src[0]) == Some(0) && s1 == Some(v_t) => {
                tmin = Some(TMin::Zero);
            }
            // `t < tmax` (hit if closer) OR `t < tmin` (miss if below tmin)
            "v_cmp_lt_f32" if s0 == Some(v_t) => {
                if let Some(tv) = s1 {
                    if is_tmax_val(tv) {
                        tmax_in_tri = Some(tv);
                    } else if !ir.def_block.get(&tv).is_some_and(|b| loop_blocks.contains(b)) {
                        tmin = Some(TMin::Value(tv));
                    }
                } else if let Some(k) = const_u32(&v.src[1]) {
                    tmin = Some(if k == 0 { TMin::Zero } else { TMin::Const(k) });
                }
            }
            // `t >= tmin` (hit if >= tmin) or `t >= tmax` (miss if >= tmax)
            "v_cmp_ge_f32" if s0 == Some(v_t) => {
                if let Some(tv) = s1 {
                    if is_tmax_val(tv) {
                        tmax_in_tri = Some(tv);
                    } else if !ir.def_block.get(&tv).is_some_and(|b| loop_blocks.contains(b)) {
                        tmin = Some(TMin::Value(tv));
                    }
                }
            }
            _ => {}
        }
    }
    let tmin = tmin.ok_or("cannot determine TMin in triangle block")?;

    // 7c. Check if there is a non-opaque check `v_cmpx_ne_u32 exec, 1, v_opaque`
    //     in `tri_block` or its immediate accepted-hit successor `tri_accept_block`!
    //     First find `tri_accept_block` (if `tri_block` branches on `s_cbranch_execz`
    //     for `t in [tmin, tmax] && !culled`).
    let tri_accept_block = match st.exits[tri_block] {
        LaneExit::Branch { taken, not_taken, .. } => {
            // Look for which successor computes `v_and_or_b32 ..., 1, ...` or `v_cmp_lt_f32 0, inv_d`
            // (and is NOT the box-node block `v_and_b32 ..., 14, ...`).
            let is_accept = |b: usize| {
                loop_blocks.contains(&b)
                    && p.blocks[b].insts.iter().any(|inst| {
                        inst.name() == "v_cmpx_ne_u32"
                            || (inst.name() == "v_cmp_lt_f32"
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2 && read_op(inst, &v.src[1]) == Some(inv_d)))
                            || (matches!(inst.name(), "v_mul_f32" | "v_mul_legacy_f32")
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2
                                    && (read_op(inst, &v.src[0]) == Some(inv_d)
                                        || read_op(inst, &v.src[1]) == Some(inv_d))))
                            || (inst.name() == "v_mov_b32"
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 1 && read_op(inst, &v.src[0]) == Some(v_t)))
                    })
            };
            if is_accept(not_taken) {
                Some(not_taken)
            } else if is_accept(taken) {
                Some(taken)
            } else {
                None
            }
        }
        _ => None,
    };

    // Look for `v_cmpx_ne_u32 exec..., 1, v_opaque` in `tri_accept_block` (or `tri_block`).
    let search_blk = tri_accept_block.unwrap_or(tri_block);
    let nonop_idx = p.blocks[search_blk].insts.iter().position(|inst| {
        inst.name() == "v_cmpx_ne_u32"
            && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2 && const_u32(&v.src[0]) == Some(1))
    });

    // Helper: identify `cand_u`, `cand_v`, `cand_ff` computed in `search_blk` (before `nonop_idx` or whole block).
    let scan_end = nonop_idx.unwrap_or(p.blocks[search_blk].insts.len());
    let mut cand_u = None;
    let mut cand_v = None;
    let mut cand_ff = None;
    let mut opaque_sets_state_zero = false;
    for inst in &p.blocks[search_blk].insts[..scan_end] {
        let name = inst.name();
        if matches!(name, "v_mul_legacy_f32" | "v_mul_f32")
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            if (a == Some(inv_d) && b.is_some_and(|x| u_num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| u_num_vals.contains(&x)))
            {
                cand_u = primary_write(inst);
            } else if (a == Some(inv_d) && b.is_some_and(|x| v_num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| v_num_vals.contains(&x)))
            {
                cand_v = primary_write(inst);
            }
        }
        if name == "v_xor_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            // Check if one input is `v_cndmask_b32(..., 0xff, 0xfe, ...)`!
            let is_fe_ff = |op: &Operand| {
                read_op(inst, op)
                    .and_then(|val| ir.def_inst.get(&val).copied())
                    .is_some_and(|s| {
                        let di = ir.inst(s);
                        di.name() == "v_cndmask_b32"
                            && matches!(&di.fields, Fields::Valu(dv) if dv.src.len() >= 2
                                && (const_u32(&dv.src[0]) == Some(0xff)
                                    || const_u32(&dv.src[1]) == Some(0xff)))
                    })
            };
            if is_fe_ff(&v.src[0]) || is_fe_ff(&v.src[1]) {
                cand_ff = primary_write(inst);
            }
        }
        // Check for `v_cndmask_b32 v_state, 0, 3, miss` OR `v_cndmask_b32 v_state, 3, 0, hit`
        // (in opaque-only `tri_block`) feeding the latch state check!
        if name == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && ((const_u32(&v.src[0]) == Some(0) && const_u32(&v.src[1]) == Some(3))
                || (const_u32(&v.src[0]) == Some(3) && const_u32(&v.src[1]) == Some(0)))
            && let Some(w) = primary_write(inst)
            && feeds_latch_state_check(ir, w, loop_blocks)
        {
            opaque_sets_state_zero = true;
        }
    }
    if let Some(ni) = nonop_idx
        && ni > 0
    {
        // Check last few instructions before `v_cmpx_ne_u32` for `v_mov_b32 v_state, 0`
        // where `v_state` is later compared against 3 (`v_cmp[x]_ne_u32 ..., 3, v_state`)!
        for inst in &p.blocks[search_blk].insts[ni.saturating_sub(4)..ni] {
            if inst.name() == "v_mov_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 1
                && const_u32(&v.src[0]) == Some(0)
                && let Some(w) = primary_write(inst)
                && feeds_latch_state_check(ir, w, loop_blocks)
            {
                opaque_sets_state_zero = true;
            }
        }
    }

    // 7d. If NO non-opaque callback (`nonop_idx.is_none()`):
    //     Detect `RAY_FLAG_CULL_NON_OPAQUE` / `CULL_OPAQUE` (when `tri_block` is
    //     pre-filtered by `v_and_or_b32(..., tri_dw12, 1, ...) == 1` as in
    //     `CS_ComputeClosestDepth`), and trace which header PHIs are updated!
    if nonop_idx.is_none() {
        let mut cull_non_opaque = false;
        let mut cull_opaque = false;
        let check_blks: Vec<usize> = std::iter::once(tri_block)
            .chain(p.blocks[tri_block].preds.iter().copied().filter(|pr| loop_blocks.contains(pr)))
            .collect();
        for cb in check_blks {
            for inst in &p.blocks[cb].insts {
                if inst.name() == "v_and_or_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() >= 3
                    && const_u32(&v.src[1]) == Some(1)
                    && read_op(inst, &v.src[0]).is_some_and(|x| leaf.tri_dw12_vals.contains(&x))
                    && let Some(op_v) = primary_write(inst)
                    && let Some(uses) = ir.inst_uses.get(&op_v)
                {
                    for &u in uses {
                        if u.0 != cb {
                            continue;
                        }
                        let ui = ir.inst(u);
                        if let Fields::Valu(uv) = &ui.fields
                            && uv.src.len() >= 2
                            && (const_u32(&uv.src[0]) == Some(1) || const_u32(&uv.src[1]) == Some(1))
                        {
                            if matches!(ui.name(), "v_cmp_eq_u32" | "v_cmpx_eq_u32") {
                                cull_non_opaque = true;
                            } else if matches!(ui.name(), "v_cmp_ne_u32" | "v_cmpx_ne_u32") {
                                cull_opaque = true;
                            }
                        }
                    }
                }
            }
        }

        let mut hit_tri_phi = None;
        let mut hit_inst_phi = None;
        let mut hit_u_phi = None;
        let mut hit_v_phi = None;
        let mut hit_ff_phi = None;

        for inst in &p.blocks[search_blk].insts {
            let Some(w) = primary_write(inst) else { continue };
            let target_phi = find_updated_header_phi(ir, w, header, loop_blocks);
            let Some(phi_v) = target_phi else { continue };
            if tmax_phi == Some(phi_v) {
                continue;
            }
            // Check what value `inst` assigns to `phi_v` on hit!
            let assigned = match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(v)) if v.src.len() == 1 => read_op(inst, &v.src[0]),
                ("v_cndmask_b32", Fields::Valu(v)) if v.src.len() >= 2 => {
                    let s0 = read_op(inst, &v.src[0]);
                    let s1 = read_op(inst, &v.src[1]);
                    if s0.and_then(|x| ir.trace_to_header_phi(x, header, loop_blocks)) == Some(phi_v) {
                        s1
                    } else {
                        s0
                    }
                }
                _ => Some(w),
            };
            let Some(a) = assigned else { continue };
            if leaf.cur_tri_vals.contains(&a) || leaf.cur_tri_vals.contains(&ir.strip_mov(a)) {
                hit_tri_phi = Some(phi_v);
            } else if leaf.cur_inst_vals.contains(&a) || leaf.cur_inst_vals.contains(&ir.strip_mov(a)) {
                hit_inst_phi = Some(phi_v);
            } else if cand_u.is_some_and(|u| a == u || w == u) {
                hit_u_phi = Some(phi_v);
            } else if cand_v.is_some_and(|vv| a == vv || w == vv) {
                hit_v_phi = Some(phi_v);
            } else if cand_ff.is_some_and(|ff| a == ff || w == ff) {
                hit_ff_phi = Some(phi_v);
            }
        }

        return Ok(TriHitInfo {
            tmin,
            accept_first_hit: opaque_sets_state_zero,
            cull_non_opaque,
            cull_opaque,
            hit_tri_phi,
            hit_inst_phi,
            hit_u_phi,
            hit_v_phi,
            hit_ff_phi,
            callback: None,
            flags_phi,
        });
    }

    // 7e. Non-opaque callback exists at `(search_blk, ni)`!
    let ni = nonop_idx.unwrap();
    let (cb_kind, tri_merge_block, cb_inst_sites) =
        extract_callback_region(p, st, ir, search_blk, ni, loop_blocks)?;

    // Determine committed hit PHIs updated at `tri_merge_block` (right after `s_mov_b32/64 exec, saved`!).
    let mut hit_tri_phi = None;
    let mut hit_inst_phi = None;
    let mut hit_u_phi = None;
    let mut hit_v_phi = None;
    let mut hit_ff_phi = None;

    // Look at `v_mov_b32` writes in `tri_merge_block` (after the inline callback end, or whole block).
    let merge_start = match &cb_kind {
        CallbackKind::Blocks { .. } => 0,
        CallbackKind::Inline { end, .. } => *end,
    };

    // Also inspect the `v_cndmask_b32` instructions at the tail of the callback
    // (selecting between `old_committed` and `cand_*` based on commit mask!)!
    let mut commit_decision = None;
    let mut abort_on_commit = false;

    // Gather all values defined in `cb_inst_sites` that select `v_t` vs `tmax_old`!
    let tmax_old = tmax_in_tri.or(tmax_phi).unwrap_or(v_t);
    let mut committed_tri_old = None;
    let mut committed_inst_old = None;
    let mut committed_u_old = None;
    let mut committed_v_old = None;
    let mut committed_ff_old = None;

    // Identify `v_cndmask_b32` at the end of callback that feeds `tmax_phi`!
    for &site in cb_inst_sites.iter().rev() {
        let inst = ir.inst(site);
        if inst.name() != "v_cndmask_b32" {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if v.src.len() < 3 {
            continue;
        }
        let Some(w) = primary_write(inst) else { continue };
        let s0 = read_op(inst, &v.src[0]);
        let s1 = read_op(inst, &v.src[1]);
        let Some(mask_val) = read_op(inst, &v.src[2]) else { continue };

        // Check if this `cndmask` selects `v_t` vs `tmax_old`!
        let s0_is_t = s0 == Some(v_t);
        let s1_is_t = s1 == Some(v_t);
        let s0_is_old = s0.is_some_and(|x| x == tmax_old || is_tmax_val(x));
        let s1_is_old = s1.is_some_and(|x| x == tmax_old || is_tmax_val(x));
        if (s1_is_t && s0_is_old) || (s0_is_t && s1_is_old) {
            let invert = s0_is_t;
            commit_decision = Some(CommitDecision::Mask { mask_val, invert });
            break;
        }
        let _ = w;
    }

    // If no `cndmask` selected `v_t`, check if `v_t` flows unconditionally to `tmax_phi` (Always) or never (Never).
    let commit_decision = match commit_decision {
        Some(d) => d,
        None => {
            // Check if any instruction in `tri_merge_block[merge_start..]` copies `v_t` to `tmax_phi`.
            let direct_t = p.blocks[tri_merge_block].insts[merge_start..]
                .iter()
                .any(|inst| {
                    inst.name() == "v_mov_b32"
                        && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 1 && read_op(inst, &v.src[0]) == Some(v_t))
                });
            if direct_t {
                CommitDecision::Always
            } else {
                CommitDecision::Never
            }
        }
    };

    // Check `cndmask` instructions using the same `commit_decision` mask to identify
    // `hit_tri_phi`, `hit_inst_phi`, `hit_u_phi`, `hit_v_phi`, `hit_ff_phi`, AND `abort_on_commit`!
    if let CommitDecision::Mask { mask_val, invert } = commit_decision {
        for &site in &cb_inst_sites {
            let inst = ir.inst(site);
            if inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else { continue };
            if v.src.len() < 3 || read_op(inst, &v.src[2]) != Some(mask_val) {
                continue;
            }
            let Some(w) = primary_write(inst) else { continue };
            let (old_op, new_op) = if !invert {
                (&v.src[0], &v.src[1])
            } else {
                (&v.src[1], &v.src[0])
            };
            // Check `v_cndmask_b32 v_state, 3, 0, mask` (abort on commit!).
            if const_u32(old_op) == Some(3) && const_u32(new_op) == Some(0) {
                abort_on_commit = true;
                continue;
            }
            let Some(old_v) = read_op(inst, old_op) else { continue };
            let Some(new_v) = read_op(inst, new_op) else { continue };
            let Some(phi_v) = ir.trace_to_header_phi(old_v, header, loop_blocks) else {
                continue;
            };
            if tmax_phi == Some(phi_v) {
                continue;
            }
            let new_stripped = ir.strip_mov(new_v);
            if leaf.cur_tri_vals.contains(&new_v) || leaf.cur_tri_vals.contains(&new_stripped) {
                hit_tri_phi = Some(phi_v);
                committed_tri_old = Some(old_v);
            } else if leaf.cur_inst_vals.contains(&new_v) || leaf.cur_inst_vals.contains(&new_stripped) {
                hit_inst_phi = Some(phi_v);
                committed_inst_old = Some(old_v);
            } else if cand_u.is_some_and(|u| new_v == u || new_stripped == u) {
                hit_u_phi = Some(phi_v);
                committed_u_old = Some(old_v);
            } else if cand_v.is_some_and(|vv| new_v == vv || new_stripped == vv) {
                hit_v_phi = Some(phi_v);
                committed_v_old = Some(old_v);
            } else if cand_ff.is_some_and(|ff| new_v == ff || new_stripped == ff) {
                hit_ff_phi = Some(phi_v);
                committed_ff_old = Some(old_v);
            }
            let _ = w;
        }
    }

    // Also scan `tri_merge_block[merge_start..]` for any `v_mov_b32` updating `hit_*_phi`
    // directly (for `CommitDecision::Always` or opaque-bypass merges!).
    for inst in &p.blocks[tri_merge_block].insts[merge_start..] {
        if inst.name() != "v_mov_b32" {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else { continue };
        if v.src.len() != 1 {
            continue;
        }
        let Some(w) = primary_write(inst) else { continue };
        let Some(phi_v) = find_updated_header_phi(ir, w, header, loop_blocks) else {
            continue;
        };
        if tmax_phi == Some(phi_v) {
            continue;
        }
        let Some(src_v) = read_op(inst, &v.src[0]) else { continue };
        // If `src_v` is a PHI at `tri_merge_block` (merging opaque vs callback), check opaque arm!
        let check_val = |x: Value| {
            let xs = ir.strip_mov(x);
            if leaf.cur_tri_vals.contains(&x) || leaf.cur_tri_vals.contains(&xs) {
                return Some(0u8);
            }
            if leaf.cur_inst_vals.contains(&x) || leaf.cur_inst_vals.contains(&xs) {
                return Some(1u8);
            }
            if cand_u.is_some_and(|u| xs == u) {
                return Some(2u8);
            }
            if cand_v.is_some_and(|vv| xs == vv) {
                return Some(3u8);
            }
            if cand_ff.is_some_and(|ff| xs == ff) {
                return Some(4u8);
            }
            None
        };
        let mut kind = check_val(src_v);
        if kind.is_none()
            && let Some(&(pb, pi)) = ir.def_phi.get(&src_v)
            && pb == tri_merge_block
        {
            for &arg in &p.blocks[pb].phis[pi].args {
                if let Some(k) = check_val(arg) {
                    kind = Some(k);
                    break;
                }
            }
        }
        match kind {
            Some(0) => {
                hit_tri_phi.get_or_insert(phi_v);
            }
            Some(1) => {
                hit_inst_phi.get_or_insert(phi_v);
            }
            Some(2) => {
                hit_u_phi.get_or_insert(phi_v);
            }
            Some(3) => {
                hit_v_phi.get_or_insert(phi_v);
            }
            Some(4) => {
                hit_ff_phi.get_or_insert(phi_v);
            }
            _ => {}
        }
    }

    // Collect `prebound_lanes` and `prebound_mask_phis`: every `Atom::Lane(v)` and
    // `Atom::Phi(id)` referenced by `st.guards`, `st.exits`, `st.phi_masks`,
    // `st.masks` of reads inside the callback, or `commit_decision` whose defining
    // site is in `loop_blocks \ callback`!
    let cb_block_set: HashSet<usize> = match &cb_kind {
        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
        CallbackKind::Inline { block, .. } => HashSet::from([*block]),
    };
    let cb_site_set: HashSet<Site> = cb_inst_sites.iter().copied().collect();
    // Where the callback starts: the lanes that run it (its first block's reach, or the inline
    // slice's block reach and first instruction's guard). A walk's lane bit the callback reads
    // is given only where that implies its value (C10): the HW gives the candidate the walk
    // would have reached the callback with.
    let cb_when: Vec<(Bool, bool)> = match &cb_kind {
        CallbackKind::Blocks { blocks, .. } => vec![(st.reach[blocks[0]], true)],
        CallbackKind::Inline { block, start, .. } => {
            let mut w = vec![(st.reach[*block], true)];
            if let Some(g) = st.guards[*block][*start] {
                w.push((g, true));
            }
            w
        }
    };
    let mut unproven_lane: Option<String> = None;
    let mut heuristic_lanes: Vec<String> = Vec::new();
    let mut prebound_lanes = Vec::new();
    let mut prebound_mask_phis = Vec::new();
    let mut seen_lanes = HashSet::new();
    let mut seen_phis = HashSet::new();
    let mut collect_bool_atoms = |b: Bool| {
        for atom in st.bools.support(b) {
            match atom {
                Atom::Lane(lv) => {
                    if seen_lanes.insert(lv)
                        && let Some(&site) = ir.def_inst.get(&lv)
                        && loop_blocks.contains(&site.0)
                        && !cb_site_set.contains(&site)
                    {
                        // With XUMA_G2_SMT, what the BDD cannot force z3 may: the callback's lanes
                        // with the bit clear (or set) proven empty.
                        let smt_forced = || -> Option<bool> {
                            if !super::g2smt::enabled() {
                                return None;
                            }
                            let ab = st.bools.atom_bool(atom)?;
                            let with = |h: bool| {
                                let mut w = cb_when.clone();
                                w.push((ab, h));
                                w
                            };
                            if super::g2smt::refutes(p, st, &with(false)) {
                                Some(true)
                            } else if super::g2smt::refutes(p, st, &with(true)) {
                                Some(false)
                            } else {
                                None
                            }
                        };
                        let val = match st.bools.forced(&cb_when, atom).or_else(smt_forced) {
                            Some(b) => Some(PreboundLane::Const(b)),
                            // The front-face test of the candidate (`0 < 1 / denom`): what the
                            // query's candidate front face says (C10; XUMA_RT_PARITY compares).
                            None if candidate_front_face_test(ir, site, inv_d) => Some(PreboundLane::CandFrontFace),
                            None => None,
                        };
                        match val {
                            Some(v) => prebound_lanes.push((lv, v)),
                            // Pragmatic mode (C10): the callback runs for the candidates the walk let
                            // through, so its gating bit is taken as set there (heuristic).
                            None if !super::super::shader::rt_lift_proven() => {
                                prebound_lanes.push((lv, PreboundLane::Const(true)));
                                heuristic_lanes.push(format!("a walk lane bit the callback reads, taken as set where it runs: B{}:{} {}", site.0, site.1, ir.inst(site).name()));
                            }
                            None => {
                                unproven_lane.get_or_insert_with(|| format!("a walk lane bit the callback reads, not implied where it runs: B{}:{} {}", site.0, site.1, ir.inst(site).name()));
                            }
                        }
                    }
                }
                Atom::Phi(id) => {
                    if seen_phis.insert(id)
                        && let Some(&(pb, _)) = ir.def_phi.get(&id)
                        && loop_blocks.contains(&pb)
                        && (!cb_block_set.contains(&pb)
                            || matches!(cb_kind, CallbackKind::Inline { .. }))
                    {
                        // Given as "every lane" only where running the callback implies it (C10).
                        let smt_true = || {
                            super::g2smt::enabled()
                                && st.bools.atom_bool(atom).is_some_and(|ab| {
                                    let mut w = cb_when.clone();
                                    w.push((ab, false));
                                    super::g2smt::refutes(p, st, &w)
                                })
                        };
                        if st.bools.forced(&cb_when, atom) == Some(true) || smt_true() {
                            prebound_mask_phis.push(id);
                        } else if !super::super::shader::rt_lift_proven() {
                            // Pragmatic mode: as for a lane bit above, every lane running the
                            // callback taken as in the walk's mask (heuristic).
                            prebound_mask_phis.push(id);
                            heuristic_lanes.push(format!("a walk lane-mask join the callback reads, taken as every lane where it runs: B{pb}"));
                        } else {
                            unproven_lane.get_or_insert_with(|| format!("a walk lane-mask join the callback reads, not implied where it runs: B{pb}"));
                        }
                    }
                }
                _ => {}
            }
        }
    };
    // 1. Guards, exits, and phi_masks of callback blocks/instructions.
    match &cb_kind {
        CallbackKind::Blocks { blocks, .. } => {
            for &b in blocks {
                for i in 0..p.blocks[b].insts.len() {
                    if let Some(g) = st.guards[b][i] {
                        collect_bool_atoms(g);
                    }
                }
                if let LaneExit::Branch { when, .. } = st.exits[b] {
                    collect_bool_atoms(when);
                }
                for phi in &p.blocks[b].phis {
                    if let Some(masks) = st.phi_masks.get(&phi.value) {
                        for &m in masks {
                            collect_bool_atoms(m);
                        }
                    }
                }
            }
        }
        CallbackKind::Inline { block, start, end } => {
            for i in *start..*end {
                if let Some(g) = st.guards[*block][i] {
                    collect_bool_atoms(g);
                }
            }
        }
    }
    // 2. Lane masks read by ANY instruction inside the callback (`v_cndmask`, `s_and`, etc.)
    //    (in `structure.rs`, `v_cmp` inside callback intersects with `exec`, which carries
    //    pre-callback `Atom::Lane` and `Atom::Phi` atoms!).
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(_, rv) in &inst.reads {
            if let Some(&b) = st.masks.get(&rv) {
                collect_bool_atoms(b);
            }
            if let Some(&lo) = st.highs.get(&rv)
                && let Some(&b) = st.masks.get(&lo)
            {
                collect_bool_atoms(b);
            }
        }
    }
    // 3. `commit_decision` mask itself!
    if let CommitDecision::Mask { mask_val, .. } = commit_decision
        && let Some(&b) = st.masks.get(&mask_val)
    {
        collect_bool_atoms(b);
    }

    // Collect implicit old-dst VGPR reads on guarded instructions inside the callback
    // whose definitions lie in `loop_blocks \ cb_inst_sites` (e.g. `v_mov_b32 v50, v28`
    // right before `v_cmpx_ne_u32 exec, 1, v51` in `CS_ScreenProbes`!).
    let mut dead_old_dsts = Vec::new();
    let mut seen_old = HashSet::new();
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(reg, rv) in &inst.reads {
            if matches!(reg, Reg::S(_)) || reg == Reg::Scc || is_explicit_read(inst, reg) {
                continue;
            }
            if !seen_old.insert(rv) {
                continue;
            }
            let in_skipped_loop = ir
                .def_inst
                .get(&rv)
                .is_some_and(|s| loop_blocks.contains(&s.0) && !cb_site_set.contains(s))
                || ir.def_phi.get(&rv).is_some_and(|&(pb, _)| {
                    loop_blocks.contains(&pb)
                        && (!cb_block_set.contains(&pb)
                            || matches!(cb_kind, CallbackKind::Inline { .. }))
                });
            if in_skipped_loop {
                dead_old_dsts.push(rv);
            }
        }
    }

    let mut cand_flags_set: HashSet<Value> = HashSet::new();
    for root in flags_vals_roots {
        cand_flags_set.extend(expand_forward_in_loop(ir, root, header, loop_blocks));
    }

    // Collect read-only in-loop PHIs/copies (e.g. Template B `inner_header` PHIs)
    // explicitly read inside the callback so they resolve to their outer `header`
    // PHI or pre-loop value when `cb_body` is lowered!
    // Exclude values already explicitly bound as candidate/committed/flags inputs
    // so we never falsely seed dead pre-loop scratch values into other queries!
    let mut already_bound: HashSet<Value> = HashSet::new();
    already_bound.insert(v_t);
    already_bound.insert(inv_d);
    already_bound.insert(tmax_old);
    for v in [
        cand_u,
        cand_v,
        cand_ff,
        committed_tri_old,
        committed_inst_old,
        committed_u_old,
        committed_v_old,
        committed_ff_old,
        tmax_phi,
        hit_tri_phi,
        hit_inst_phi,
        hit_u_phi,
        hit_v_phi,
        hit_ff_phi,
        flags_phi,
    ]
    .into_iter()
    .flatten()
    {
        already_bound.insert(v);
    }
    already_bound.extend(leaf.cur_tri_vals.iter().copied());
    already_bound.extend(leaf.cur_inst_vals.iter().copied());
    already_bound.extend(cand_flags_set.iter().copied());

    let mut forwarded_in_loop_vals = Vec::new();
    let mut seen_fwd = HashSet::new();
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(reg, rv) in &inst.reads {
            if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                || reg == Reg::Scc
                || !is_explicit_read(inst, reg)
                || st.masks.contains_key(&rv)
                || st.highs.contains_key(&rv)
                || already_bound.contains(&rv)
            {
                continue;
            }
            if !seen_fwd.insert(rv) {
                continue;
            }
            // Only forward non-header PHIs in `loop_blocks \ cb_blocks` (Template B `inner_header` PHIs).
            let is_inner_phi = ir.def_phi.get(&rv).is_some_and(|&(pb, _)| {
                loop_blocks.contains(&pb)
                    && pb != header
                    && (!cb_block_set.contains(&pb)
                        || matches!(cb_kind, CallbackKind::Inline { .. }))
            });
            if !is_inner_phi {
                continue;
            }
            if let Some((src_v, _)) = ir.trace_ray_input(rv, header, loop_blocks)
                && src_v != rv
                && !already_bound.contains(&src_v)
            {
                forwarded_in_loop_vals.push((rv, src_v));
            }
        }
    }

    let cand_flags: Vec<Value> = cand_flags_set.into_iter().collect();
    if let Some(why) = unproven_lane {
        return Err(why);
    }
    let callback = Callback {
        kind: cb_kind,
        cand_t: v_t,
        cand_inv_d: Some(inv_d),
        cand_u,
        cand_v,
        cand_ff,
        cand_tris: leaf.cur_tri_vals.iter().copied().collect(),
        cand_insts: leaf.cur_inst_vals.iter().copied().collect(),
        cand_flags,
        committed_t_old: tmax_old,
        committed_tri_old,
        committed_inst_old,
        committed_tri_miss: None,
        committed_inst_miss: None,
        committed_u_old,
        committed_v_old,
        committed_ff_old,
        commit_decision,
        abort_on_commit,
        prebound_lanes,
        prebound_mask_phis,
        dead_old_dsts,
        forwarded_in_loop_vals,
        heuristic: heuristic_lanes,
    };


    Ok(TriHitInfo {
        tmin,
        accept_first_hit: opaque_sets_state_zero,
        cull_non_opaque: false,
        cull_opaque: false,
        hit_tri_phi,
        hit_inst_phi,
        hit_u_phi,
        hit_v_phi,
        hit_ff_phi,
        callback: Some(callback),
        flags_phi,
    })
}

/// Whether `site` is the candidate's front-face test `0 < inv_d` (`v_cmp_lt_f32 0, inv_d`, no
/// modifiers), `inv_d` the reciprocal of the triangle test's denominator.
fn candidate_front_face_test(ir: &IrIndex<'_>, site: Site, inv_d: Value) -> bool {
    let inst = ir.inst(site);
    let Fields::Valu(v) = &inst.fields else { return false };
    inst.name() == "v_cmp_lt_f32"
        && v.src.len() == 2
        && v.neg == 0
        && v.abs == 0
        && v.sdwa.is_none()
        && const_u32(&v.src[0]) == Some(0)
        && read_op(inst, &v.src[1]) == Some(inv_d)
}

/// Checks whether `v_state_val` flows into the loop latch's `v_cmp[x]_ne_u32 ..., 3, v_state`.
fn feeds_latch_state_check(ir: &IrIndex<'_>, start: Value, loop_blocks: &HashSet<usize>) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if matches!(ui.name(), "v_cmpx_ne_u32" | "v_cmp_ne_u32")
                    && matches!(&ui.fields, Fields::Valu(val) if val.src.len() >= 2 && const_u32(&val.src[0]) == Some(3))
                {
                    return true;
                }
                if matches!(ui.name(), "v_mov_b32" | "v_cndmask_b32")
                    && let Some(w) = primary_write(ui)
                {
                    work.push(w);
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if loop_blocks.contains(&pb) {
                    work.push(ir.p.blocks[pb].phis[pi].value);
                }
            }
        }
    }
    false
}

/// Follows a written value forward inside `loop_blocks` through PHIs and moves
/// to see which `header` PHI it updates on the back-edge.
fn find_updated_header_phi(
    ir: &IrIndex<'_>,
    start: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Option<Value> {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if pb == header {
                    return Some(ir.p.blocks[pb].phis[pi].value);
                }
                if loop_blocks.contains(&pb) {
                    work.push(ir.p.blocks[pb].phis[pi].value);
                }
            }
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if matches!(ui.name(), "v_mov_b32" | "v_cndmask_b32")
                    && let Some(w) = primary_write(ui)
                {
                    work.push(w);
                }
            }
        }
    }
    None
}

/// Extracts the non-opaque candidate callback region starting after
/// `v_cmpx_ne_u32 exec..., 1, v_opaque` at `(search_blk, ni)`.
fn extract_callback_region(
    p: &Program,
    st: &crate::structure::Structured,
    ir: &IrIndex<'_>,
    search_blk: usize,
    ni: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<(CallbackKind, usize, Vec<Site>), String> {
    let blk = &p.blocks[search_blk];
    // Case 1: Branched callback (`ni + 1` is the block's `s_cbranch_execz` terminator).
    if ni + 2 == blk.insts.len() && blk.insts[ni + 1].name() == "s_cbranch_execz" {
        let LaneExit::Branch { taken, not_taken, .. } = st.exits[search_blk] else {
            return Err("non-opaque branch exit is not LaneExit::Branch".to_owned());
        };
        // In `s_cbranch_execz label_merge`, `taken` is `tri_commit_merge` (when
        // opaque/execz -> skip callback), and `not_taken` is `callback_entry`!
        // Note: `structure.rs` reverses `taken`/`not_taken` if needed, so check
        // `p.blocks[search_blk].exit` directly!
        let crate::ir::Exit::Branch { taken: raw_taken, not_taken: raw_not_taken } = blk.exit else {
            return Err("raw exit of non-opaque block is not Branch".to_owned());
        };
        let _ = (taken, not_taken);
        let merge_block = raw_taken;
        let cb_entry = raw_not_taken;
        if !loop_blocks.contains(&cb_entry) || !loop_blocks.contains(&merge_block) {
            return Err("callback entry or merge outside loop".to_owned());
        }
        // BFS from `cb_entry` stopping at `merge_block`.
        let mut cb_set = HashSet::new();
        let mut work = vec![cb_entry];
        while let Some(b) = work.pop() {
            if b == merge_block || !cb_set.insert(b) {
                continue;
            }
            if !loop_blocks.contains(&b) {
                return Err(format!("callback block B{b} escapes loop"));
            }
            match st.exits[b] {
                LaneExit::Jump(t) => work.push(t),
                LaneExit::Branch { taken: t, not_taken: f, .. } => {
                    work.push(t);
                    work.push(f);
                }
                _ => return Err(format!("callback block B{b} has unsupported exit")),
            }
        }
        let mut blocks: Vec<usize> = cb_set.into_iter().collect();
        blocks.sort_by_key(|&b| ir.rpo[b]);
        let mut sites = Vec::new();
        for &b in &blocks {
            for i in 0..p.blocks[b].insts.len() {
                sites.push((b, i));
            }
        }
        return Ok((
            CallbackKind::Blocks {
                blocks,
                merge_block,
            },
            merge_block,
            sites,
        ));
    }

    // Case 1b: `without_execz_skips` (wave64->wave32 lowering) removed
    // `s_cbranch_execz` after `v_cmpx_ne_u32`, turning `Branch` into `Jump(cb_entry)`.
    // Trace forward from `cb_entry` until the block that restores `EXEC` from the
    // SGPR saved before `v_cmpx_ne_u32` (e.g. `s_mov_b64 s[56:57], exec`).
    if ni + 1 == blk.insts.len()
        && let crate::ir::Exit::Jump(cb_entry) = blk.exit
        && loop_blocks.contains(&cb_entry)
    {
        let saved_reg = blk.insts[..ni].iter().rev().find_map(|ins| {
            if matches!(
                ins.name(),
                "s_mov_b32" | "s_mov_b64" | "s_and_saveexec_b32" | "s_and_saveexec_b64"
            ) && ins.reads.iter().any(|&(r, _)| r == Reg::S(EXEC))
            {
                ins.writes.iter().find_map(|&(r, _)| match r {
                    Reg::S(sr) if sr != EXEC && sr != EXEC + 1 => Some(sr),
                    _ => None,
                })
            } else {
                None
            }
        });
        if let Some(saved_sr) = saved_reg {
            let is_restore_block = |b: usize| -> bool {
                p.blocks[b].insts.iter().any(|ins| {
                    matches!(ins.name(), "s_mov_b32" | "s_mov_b64")
                        && ins.writes.iter().any(|&(r, _)| r == Reg::S(EXEC))
                        && ins.reads.iter().any(|&(r, _)| r == Reg::S(saved_sr))
                })
            };
            let mut merge_found: Option<usize> = None;
            let mut cb_set = HashSet::new();
            let mut work = vec![cb_entry];
            let mut ok = true;
            while let Some(b) = work.pop() {
                if !loop_blocks.contains(&b) {
                    ok = false;
                    break;
                }
                if is_restore_block(b) {
                    match merge_found {
                        None => merge_found = Some(b),
                        Some(prev) if prev == b => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                    continue;
                }
                if !cb_set.insert(b) {
                    continue;
                }
                match st.exits[b] {
                    LaneExit::Jump(t) => work.push(t),
                    LaneExit::Branch { taken: t, not_taken: f, .. } => {
                        work.push(t);
                        work.push(f);
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok
                && let Some(merge_block) = merge_found
                && !cb_set.is_empty()
            {
                let mut blocks: Vec<usize> = cb_set.into_iter().collect();
                blocks.sort_by_key(|&b| ir.rpo[b]);
                let mut sites = Vec::new();
                for &b in &blocks {
                    for i in 0..p.blocks[b].insts.len() {
                        sites.push((b, i));
                    }
                }
                return Ok((
                    CallbackKind::Blocks {
                        blocks,
                        merge_block,
                    },
                    merge_block,
                    sites,
                ));
            }
        }
    }

    // Case 2: Inline predicated callback inside `search_blk` up to the matching
    // `s_mov_b32/b64 exec, saved`!
    let end = (ni + 1..blk.insts.len())
        .find(|&i| {
            let inst = &blk.insts[i];
            matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.writes.iter().any(|&(r, _)| r == Reg::S(EXEC))
        })
        .ok_or("cannot find exec restore ending inline non-opaque callback")?;
    let sites: Vec<Site> = (ni + 1..end).map(|i| (search_blk, i)).collect();
    Ok((
        CallbackKind::Inline {
            block: search_blk,
            start: ni + 1,
            end,
        },
        search_blk,
        sites,
    ))
}

fn callback_sites(p: &Program, cb: &Callback) -> Vec<Site> {
    match &cb.kind {
        CallbackKind::Blocks { blocks, .. } => blocks
            .iter()
            .flat_map(|&b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
            .collect(),
        CallbackKind::Inline { block, start, end } => {
            (*start..*end).map(|i| (*block, i)).collect()
        }
    }
}

// ---------------------------------------------------------------------------
// Step 8: Live-Out & User Accumulator Classification
// ---------------------------------------------------------------------------

/// Returns true if `inst` explicitly reads `reg` as a source operand (not merely
/// as the implicit old-destination VGPR preserved for inactive lanes).
fn is_explicit_read(inst: &Inst, reg: Reg) -> bool {
    let op_reads = |op: &Operand| match (*op, reg) {
        (Operand::Vector { reg: r, dwords }, Reg::V(q)) => q >= r && q < r + u8::from(dwords),
        (Operand::Scalar { code: c, dwords }, Reg::S(q)) if c != crate::gfx10::NULL => {
            q >= c && q < c + dwords
        }
        _ => false,
    };
    let name = inst.name();
    // Read-modify-write instructions read their dst as an operand too.
    let rmw = matches!(
        name,
        "v_fmac_f32" | "v_mac_f32" | "v_fmac_f16" | "v_dot2c_f32_f16" | "v_dot4c_i32_i8"
    ) || name.contains("atomic")
        || name.contains("wrxchg")
        || name.contains("inc_rtn")
        || name.contains("dec_rtn")
        || name.contains("movrel")
        || name.contains("swaprel");
    match &inst.fields {
        Fields::Valu(v) => {
            v.src.iter().any(op_reads) || (rmw && v.dst.as_ref().is_some_and(op_reads))
        }
        Fields::Sop { src, .. } => src.iter().any(op_reads),
        Fields::Smem { base, soffset, data, .. } => {
            op_reads(base)
                || op_reads(soffset)
                || (name.contains("store") && data.as_ref().is_some_and(op_reads))
        }
        Fields::Flat { addr, data, saddr, .. } => {
            addr.as_ref().is_some_and(op_reads)
                || saddr.as_ref().is_some_and(op_reads)
                || data.as_ref().is_some_and(op_reads)
        }
        Fields::Buffer { data, addr, rsrc, soffset, .. } => {
            op_reads(addr)
                || op_reads(rsrc)
                || op_reads(soffset)
                || ((name.contains("store") || name.contains("atomic"))
                    && data.as_ref().is_some_and(op_reads))
        }
        Fields::Image { data, addr, rsrc, sampler, .. } => {
            addr.iter().any(op_reads)
                || op_reads(rsrc)
                || sampler.as_ref().is_some_and(op_reads)
                || ((name.contains("store") || name.contains("atomic")) && op_reads(data))
        }
        Fields::Ds { addr, data, .. } => {
            addr.as_ref().is_some_and(op_reads) || data.iter().any(op_reads)
        }
        Fields::Vintrp { src, .. } => op_reads(src),
        Fields::Exp { src, .. } => src.iter().flatten().any(op_reads),
        Fields::Sopp { .. } => false,
    }
}

/// Returns true if `inst` uses `val` purely as a lane-mask operand (handled by
/// `Structured::masks`, never lowered via `Lower::i32_of`), OR if `inst` is a
/// pure lane-mask instruction (`s_mov_b32/64 exec`, `s_and/or/xor/andn2` whose
/// result is itself a tracked lane mask).
fn is_lane_mask_only_read(
    st: &crate::structure::Structured,
    inst: &Inst,
    reg: Reg,
    val: Value,
) -> bool {
    let is_mask_val = st.masks.contains_key(&val) || st.highs.contains_key(&val);
    if !is_mask_val {
        return false;
    }
    let name = inst.name();
    // `v_cndmask_b32` src[2] and `v_add/sub_co_ci` src[2] are lane masks!
    if matches!(name, "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32")
        && let Fields::Valu(v) = &inst.fields
        && let Some(op) = v.src.get(2)
        && matches!((*op, reg), (Operand::Scalar { code, dwords }, Reg::S(q)) if q >= code && q < code + dwords)
    {
        return true;
    }
    // Pure scalar lane-mask operations whose outputs are ALL EXEC/SCC/tracked masks.
    if matches!(
        name,
        "s_mov_b32"
            | "s_mov_b64"
            | "s_and_b32"
            | "s_and_b64"
            | "s_or_b32"
            | "s_or_b64"
            | "s_xor_b32"
            | "s_xor_b64"
            | "s_andn2_b32"
            | "s_andn2_b64"
            | "s_orn2_b32"
            | "s_orn2_b64"
            | "s_nand_b32"
            | "s_nand_b64"
            | "s_nor_b32"
            | "s_nor_b64"
            | "s_xnor_b32"
            | "s_xnor_b64"
            | "s_not_b32"
            | "s_not_b64"
            | "s_and_saveexec_b32"
            | "s_and_saveexec_b64"
            | "s_or_saveexec_b32"
            | "s_or_saveexec_b64"
            | "s_xor_saveexec_b32"
            | "s_xor_saveexec_b64"
            | "s_andn2_saveexec_b32"
            | "s_andn2_saveexec_b64"
            | "s_andn2_wrexec_b32"
            | "s_andn2_wrexec_b64"
            | "s_cselect_b32"
            | "s_cselect_b64"
            | "s_wqm_b32"
            | "s_wqm_b64"
    ) {
        let all_mask_writes = inst.writes.iter().all(|&(r, w)| {
            matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
                || r == Reg::Scc
                || st.masks.contains_key(&w)
                || st.highs.contains_key(&w)
        });
        if all_mask_writes {
            return true;
        }
    }
    false
}

/// A conjunction of `(Bool, polarity)` clauses holding at an observation site
/// (capped at 6 literals; fewer literals = strictly weaker = 100% sound).
#[derive(Debug, Clone, PartialEq, Eq)]
struct ClauseSet(Vec<(Bool, bool)>);

impl ClauseSet {
    fn from_pair(a: Bool, b: Bool) -> Self {
        let mut v = Vec::with_capacity(2);
        if a != Bool::TRUE {
            v.push((a, true));
        }
        if b != Bool::TRUE && b != a {
            v.push((b, true));
        }
        Self(v)
    }

    fn with_lit(&self, b: Bool, pol: bool) -> Self {
        if b == Bool::TRUE && pol {
            return self.clone();
        }
        if self.0.contains(&(b, pol)) || self.0.len() >= 12 {
            return self.clone();
        }
        let mut v = self.0.clone();
        v.push((b, pol));
        Self(v)
    }

    fn meets_with(
        &self,
        st: &crate::structure::Structured,
        extra: &[(Bool, bool)],
        meets: &mut crate::structure::Meets,
    ) -> bool {
        let mut all = Vec::with_capacity(self.0.len() + extra.len());
        all.extend_from_slice(&self.0);
        for &(b, p) in extra {
            if !(b == Bool::TRUE && p) {
                all.push((b, p));
            }
        }
        if all.is_empty() {
            return true;
        }
        st.bools.meet_seen(&all, meets)
    }
}

/// Disjunctive observation-condition lattice per SSA value:
/// - `Disj(sets)`: every live observation of `v` so far satisfies at least one
///   conjunction in `sets` (capped at 6 distinct sets before widening to `Any`).
/// - `Any`: `v` may be observed unconditionally.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ObsState {
    Disj(Vec<ClauseSet>),
    Any,
}

impl ObsState {
    fn single(cs: ClauseSet) -> Self {
        if cs.0.is_empty() {
            Self::Any
        } else {
            Self::Disj(vec![cs])
        }
    }

    /// Merges `cs` into `self`; returns `true` if `self` grew.
    fn merge_clause(&mut self, cs: ClauseSet) -> bool {
        if cs.0.is_empty() {
            if matches!(self, Self::Any) {
                return false;
            }
            *self = Self::Any;
            return true;
        }
        match self {
            Self::Any => false,
            Self::Disj(sets) => {
                if sets.contains(&cs) {
                    return false;
                }
                if sets.len() >= 16 {
                    *self = Self::Any;
                    return true;
                }
                sets.push(cs);
                true
            }
        }
    }
}

/// Computes the exact set of SSA values that are genuinely read by live
/// instructions outside `loop_blocks`, using `Structured`'s BDD (`st.bools`) to:
/// 1. Prune dead implicit old-dst VGPR reads on guarded overwrites whose results
///    are never observed by inactive lanes (recording `!def_g` on `old_v`!); and
/// 2. Prune impossible incoming PHI edges (e.g. `s_andn2` else-branch reads
///    after a merge PHI whose `then` arm ran the BVH loop!).
fn compute_live_outside(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
) -> HashSet<Value> {
    let mut obs: HashMap<Value, ObsState> = HashMap::new();
    let mut work: Vec<Value> = Vec::new();
    let mut meets = crate::structure::Meets::default();

    let mark = |obs: &mut HashMap<Value, ObsState>, work: &mut Vec<Value>, val: Value, cs: ClauseSet| {
        match obs.get_mut(&val) {
            None => {
                obs.insert(val, ObsState::single(cs));
                work.push(val);
            }
            Some(prev) => {
                if prev.merge_clause(cs) {
                    work.push(val);
                }
            }
        }
    };

    // 1. Seed with genuine explicit data reads of reachable instructions outside
    //    `loop_blocks` and `other_skipped`, PLUS entry inputs of other lifted queries!
    for &(sv, sb) in other_seeds {
        if !loop_blocks.contains(&sb) && ir.rpo[sb] != usize::MAX {
            mark(&mut obs, &mut work, sv, ClauseSet::from_pair(st.reach[sb], Bool::TRUE));
        }
    }
    for (b, block) in ir.p.blocks.iter().enumerate() {
        if loop_blocks.contains(&b) || other_skipped.contains(&b) || ir.rpo[b] == usize::MAX {
            continue;
        }
        let reach = st.reach[b];
        for (i, inst) in block.insts.iter().enumerate() {
            if other_dead_sites.contains(&(b, i)) {
                continue;
            }
            if matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.writes.iter().all(|&(r, _)| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1))
            {
                continue;
            }
            let guard = st.guards[b][i].unwrap_or(Bool::TRUE);
            let cs = ClauseSet::from_pair(reach, guard);
            for &(reg, val) in &inst.reads {
                if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) || reg == Reg::Scc {
                    continue;
                }
                if is_lane_mask_only_read(st, inst, reg, val) {
                    continue;
                }
                if is_explicit_read(inst, reg) {
                    mark(&mut obs, &mut work, val, cs.clone());
                }
            }
        }
    }

    // 2. Fixed-point backward propagation through:
    //    (a) PHIs outside `loop_blocks` (checking BDD satisfiability of each
    //        disjunct of `v_obs` against the incoming edge condition!), and
    //    (b) Guarded overwrites outside `loop_blocks` whose written value CAN be
    //        observed when the instruction's guard is FALSE (attaching `!def_g`!).
    while let Some(v) = work.pop() {
        let Some(v_obs) = obs.get(&v).cloned() else { continue };
        if ir.def_block.get(&v).is_some_and(|b| loop_blocks.contains(b)) {
            continue;
        }
        if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            let block = &ir.p.blocks[pb];
            let phi = &block.phis[pi];
            // Skip pure lane-mask PHIs (tracked by `Structured::phi_masks`).
            if st.masks.contains_key(&v) || st.highs.contains_key(&v) {
                continue;
            }
            for (&pred, &arg) in block.preds.iter().zip(&phi.args) {
                if ir.rpo[pred] == usize::MAX {
                    continue;
                }
                let mut edge_extra = Vec::with_capacity(2);
                if st.reach[pred] != Bool::TRUE {
                    edge_extra.push((st.reach[pred], true));
                }
                match st.exits[pred] {
                    LaneExit::Branch { when, taken, not_taken } if taken == pb && not_taken != pb => {
                        if when != Bool::TRUE {
                            edge_extra.push((when, true));
                        }
                    }
                    LaneExit::Branch { when, taken, not_taken } if not_taken == pb && taken != pb => {
                        edge_extra.push((when, false));
                    }
                    _ => {}
                }
                let forward = ir.rpo[pred] < ir.rpo[pb];
                match &v_obs {
                    ObsState::Any => {
                        if edge_extra.is_empty() || st.bools.meet_seen(&edge_extra, &mut meets) {
                            mark(&mut obs, &mut work, arg, ClauseSet(edge_extra));
                        }
                    }
                    ObsState::Disj(sets) => {
                        for cs in sets {
                            if !cs.meets_with(st, &edge_extra, &mut meets) {
                                continue;
                            }
                            let prop = if forward {
                                cs.clone()
                            } else {
                                ClauseSet(edge_extra.clone())
                            };
                            mark(&mut obs, &mut work, arg, prop);
                        }
                    }
                }
            }
        } else if let Some(&site) = ir.def_inst.get(&v) {
            // Only guarded instructions preserve an implicit old-dst VGPR!
            let Some(def_g) = st.guards[site.0][site.1] else {
                continue;
            };
            let inst = ir.inst(site);
            let mut old_vals = Vec::new();
            for &(wreg, wval) in &inst.writes {
                if wval == v
                    && let Some(old_v) = inst.read(wreg)
                    && !is_explicit_read(inst, wreg)
                {
                    old_vals.push(old_v);
                }
            }
            if old_vals.is_empty() {
                continue;
            }
            match &v_obs {
                ObsState::Any => {
                    let cs = ClauseSet(vec![(def_g, false)]);
                    for old_v in old_vals {
                        mark(&mut obs, &mut work, old_v, cs.clone());
                    }
                }
                ObsState::Disj(sets) => {
                    for cs in sets {
                        if !cs.meets_with(st, &[(def_g, false)], &mut meets) {
                            continue;
                        }
                        let next_cs = cs.with_lit(def_g, false);
                        for &old_v in &old_vals {
                            mark(&mut obs, &mut work, old_v, next_cs.clone());
                        }
                    }
                }
            }
        }
    }

    obs.into_keys().collect()
}

#[allow(clippy::too_many_arguments)]
fn classify_live_outs(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    header: usize,
    _latch: usize,
    _exit: usize,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
    tmax_phi: Option<Value>,
    tri: &TriHitInfo,
) -> Result<
    (
        Vec<(Value, LiveOutKind, Option<Value>)>,
        Vec<Accumulator>,
        HashSet<Value>,
        HashSet<Value>,
        Vec<Value>,
    ),
    String,
> {
    let p = ir.p;
    let live_outside = compute_live_outside(
        ir,
        st,
        loop_blocks,
        other_skipped,
        other_dead_sites,
        other_seeds,
    );

    // Collect EVERY SSA value defined inside `loop_blocks` that is referenced
    // anywhere outside `loop_blocks` (genuine reads go through full classification;
    // dead PHI-only args get `LiveOutKind::DeadZero` so `fill_phis` stays happy!).
    let mut live_out_vals: BTreeSet<Value> = BTreeSet::new();
    let mut dead_phi_args: BTreeSet<Value> = BTreeSet::new();
    for &b in loop_blocks {
        for phi in &p.blocks[b].phis {
            if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                continue;
            }
            if live_outside.contains(&phi.value) {
                live_out_vals.insert(phi.value);
            } else if is_used_outside(ir, phi.value, loop_blocks) {
                dead_phi_args.insert(phi.value);
            }
        }
        for inst in &p.blocks[b].insts {
            for &(r, w) in &inst.writes {
                if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || r == Reg::Scc {
                    continue;
                }
                if live_outside.contains(&w) {
                    live_out_vals.insert(w);
                } else if is_used_outside(ir, w, loop_blocks) {
                    dead_phi_args.insert(w);
                }
            }
        }
    }

    // Build sets of values inside `loop_blocks` corresponding to each known
    // committed state slot (starting from its header PHI and following copies/PHIs
    // inside `loop_blocks` that preserve that register down to `latch`).
    let mut live_outs: Vec<(Value, LiveOutKind, Option<Value>)> = Vec::new();
    // `DeadZero` values still to be proven unobservable (`finalize_candidate`).
    let mut unproven: Vec<Value> = Vec::new();
    let mut accumulators: Vec<Accumulator> = Vec::new();
    let mut acc_by_phi: HashMap<Value, usize> = HashMap::new();
    let mut committed_inst_vals: HashSet<Value> = HashSet::new();
    let mut committed_tri_vals: HashSet<Value> = HashSet::new();

    // Map EVERY back-edge value (from any predecessor of `header` inside `loop_blocks`) -> `header_phi`.
    let back_edge_indices: Vec<usize> = p.blocks[header]
        .preds
        .iter()
        .enumerate()
        .filter(|&(_, q)| loop_blocks.contains(q))
        .map(|(i, _)| i)
        .collect();
    if back_edge_indices.is_empty() {
        return Err("no back-edge pred in header preds".to_owned());
    }
    let mut back_to_header_phi: HashMap<Value, Value> = HashMap::new();
    for phi in &p.blocks[header].phis {
        for &bi in &back_edge_indices {
            back_to_header_phi.insert(phi.args[bi], phi.value);
        }
        back_to_header_phi.insert(phi.value, phi.value);
    }

    // Identify iteration-overflow flag & counter values:
    //  - `v_cndmask_b32(..., 0, -1, ...)`
    //  - `s_add_i32 s_iter, s_iter, 1`
    //  - `v_add_nc_u32 v_iter, 1, v_iter` (Template B per-lane iteration counter!)
    let is_iter_inst = |v: Value| -> bool {
        let vs = ir.strip_mov(v);
        let Some(&site) = ir.def_inst.get(&vs) else {
            return false;
        };
        let inst = ir.inst(site);
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(val) = &inst.fields
            && val.src.len() >= 2
            && const_u32(&val.src[0]) == Some(0)
            && const_u32(&val.src[1]) == Some(u32::MAX)
        {
            return true;
        }
        if inst.name() == "s_add_i32"
            && let Fields::Sop { src, .. } = &inst.fields
            && src.len() >= 2
            && const_u32(&src[1]) == Some(1)
        {
            return true;
        }
        if inst.name() == "v_add_nc_u32"
            && let Fields::Valu(val) = &inst.fields
            && val.src.len() >= 2
            && (const_u32(&val.src[0]) == Some(1) || const_u32(&val.src[1]) == Some(1))
        {
            return true;
        }
        false
    };
    let cb_site_set: HashSet<Site> = tri
        .callback
        .as_ref()
        .map(|cb| callback_sites(p, cb).into_iter().collect())
        .unwrap_or_default();
    let mut iter_counter_phis: HashSet<Value> = HashSet::new();
    for phi in &p.blocks[header].phis {
        if back_edge_indices
            .iter()
            .any(|&bi| is_iter_inst(phi.args[bi]))
        {
            iter_counter_phis.insert(phi.value);
        }
    }
    // Also detect loop-carried iteration counters whose back-edge passes through
    // inner-loop / box-join merge PHIs (`v_add_nc_u32 v_iter, 1, v_iter` or
    // `s_add_i32 s_iter, s_iter, 1` outside callback, reading & feeding the same header PHI)!
    for &b in loop_blocks {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if cb_site_set.contains(&(b, i)) {
                continue;
            }
            let src_val = match (inst.name(), &inst.fields) {
                ("v_add_nc_u32", Fields::Valu(val)) if val.src.len() >= 2 => {
                    if const_u32(&val.src[0]) == Some(1) {
                        read_op(inst, &val.src[1])
                    } else if const_u32(&val.src[1]) == Some(1) {
                        read_op(inst, &val.src[0])
                    } else {
                        None
                    }
                }
                ("s_add_i32", Fields::Sop { src, .. }) if src.len() >= 2 => {
                    if const_u32(&src[1]) == Some(1) {
                        read_op(inst, &src[0])
                    } else if const_u32(&src[0]) == Some(1) {
                        read_op(inst, &src[1])
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(sv) = src_val
                && let Some(w) = primary_write(inst)
                && let Some(hp) = ir.trace_to_header_phi(sv, header, loop_blocks)
                && find_updated_header_phi(ir, w, header, loop_blocks) == Some(hp)
            {
                iter_counter_phis.insert(hp);
            }
        }
    }

    for v in live_out_vals {
        // Resolve `v` to a header PHI if it's carried around the loop.
        let header_phi = back_to_header_phi
            .get(&v)
            .copied()
            .or_else(|| {
                // Check if `v` is a PHI at a merge inside `loop_blocks` that feeds a header PHI.
                find_updated_header_phi(ir, v, header, loop_blocks)
            });

        if is_iter_inst(v) || header_phi.is_some_and(|hp| iter_counter_phis.contains(&hp)) {
            live_outs.push((v, LiveOutKind::IterOverflowZero, None));
            continue;
        }

        if let Some(hp) = header_phi {
            if tmax_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedRayT, Some(hp)));
                continue;
            }
            if tri.hit_tri_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedHitSentinel, Some(hp)));
                committed_tri_vals.insert(v);
                continue;
            }
            if tri.hit_inst_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedHitSentinel, Some(hp)));
                committed_inst_vals.insert(v);
                continue;
            }
            if tri.hit_u_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedBaryU, Some(hp)));
                continue;
            }
            if tri.hit_v_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedBaryV, Some(hp)));
                continue;
            }
            if tri.hit_ff_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedFrontFace, Some(hp)));
                continue;
            }
            if tri.flags_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::DeadZero, None));
                unproven.push(v);
                continue;
            }
            // Otherwise, if there is a non-opaque callback, check if `hp` is a
            // user callback accumulator (modified inside `callback`!).
            if let Some(cb) = &tri.callback
                && let Some(next_val) = find_callback_accumulator_next(ir, hp, v, cb, loop_blocks)
            {
                let acc_idx = if let Some(&idx) = acc_by_phi.get(&hp) {
                    accumulators[idx].out_vals.push(v);
                    idx
                } else {
                    let idx = accumulators.len();
                    acc_by_phi.insert(hp, idx);
                    let in_loop_vals: Vec<Value> = expand_forward_in_loop(ir, hp, header, loop_blocks)
                        .into_iter()
                        .collect();
                    accumulators.push(Accumulator {
                        header_phi: hp,
                        in_loop_vals,
                        next_val,
                        out_vals: vec![v],
                    });
                    idx
                };
                live_outs.push((v, LiveOutKind::Accumulator(acc_idx), Some(hp)));
                continue;
            }
        }

        // Check if `v` is a scalar lane mask / EXEC-saved register only read by
        // `Structured` (e.g. `s_andn2_b32 s_active, s_active, exec`) — skip if
        // every outside use is in a `Structured` mask or `s_mov_b32 exec, ...`.
        if is_only_exec_or_dead_outside(ir, v, loop_blocks) {
            continue;
        }

        // Any other value the walk leaves: given 0 only if nothing the program observes
        // depends on it (`FinalizedCandidate`'s proof, [`observable_past`], once the replaced
        // attribute loads are known). There is no other ground: "BVH-internal scratch" or "only an
        // implicit old-destination read" are not proofs (a lane outside EXEC keeps the old value;
        // a walk register can hold a ray input: MiniVI's zeroed mutated origin).
        if why_enabled() {
            let reg = ir.def_phi.get(&v).map(|&(b, pi)| (b, p.blocks[b].phis[pi].reg)).or_else(|| ir.def_inst.get(&v).map(|&(b, i)| (b, p.blocks[b].insts[i].writes.iter().find(|w| w.1 == v).map_or(Reg::Scc, |w| w.0))));
            let entry = header_phi.and_then(|hp| ir.def_phi.get(&hp)).map(|&(b, pi)| {
                let ph = &p.blocks[b].phis[pi];
                ph.args.iter().enumerate().filter(|(n, _)| !loop_blocks.contains(&p.blocks[b].preds[*n])).map(|(_, &a)| (a, ir.const_val(a))).collect::<Vec<_>>()
            });
            // Whether the walk writes the register lane by lane regardless of EXEC (the console
            // compiler's scalar spill: `v_writelane_b32`).
            let spilled = reg.is_some_and(|(_, r)| loop_blocks.iter().any(|&b| p.blocks[b].insts.iter().any(|i| i.name().starts_with("v_writelane") && i.writes.iter().any(|w| w.0 == r))));
            eprintln!("HWRT-LIVEOUT {v:?} at {reg:?} spilled {spilled}: header phi {header_phi:?} (tmax {tmax_phi:?}, tri {:?}, inst {:?}), entry {entry:?}", tri.hit_tri_phi, tri.hit_inst_phi);
        }
        live_outs.push((v, LiveOutKind::DeadZero, None));
        unproven.push(v);
    }

    // Also include any user callback accumulator that is read/written inside the
    // callback even if it wasn't live-out (just in case it's carried across
    // multiple `Proceed()` calls internally).
    if let Some(cb) = &tri.callback {
        let cb_sites_set: HashSet<Site> = callback_sites(p, cb).into_iter().collect();
        for phi in &p.blocks[header].phis {
            let hp = phi.value;
            if tmax_phi == Some(hp)
                || tri.hit_tri_phi == Some(hp)
                || tri.hit_inst_phi == Some(hp)
                || tri.hit_u_phi == Some(hp)
                || tri.hit_v_phi == Some(hp)
                || tri.hit_ff_phi == Some(hp)
                || tri.flags_phi == Some(hp)
                || acc_by_phi.contains_key(&hp)
                || matches!(phi.reg, Reg::S(_))
            {
                continue;
            }
            // Check if `hp` (or any in-loop copy / inner_header PHI of `hp`) is read inside `cb_sites_set`!
            let expanded = expand_forward_in_loop(ir, hp, header, loop_blocks);
            let read_in_cb = expanded.iter().any(|ev| {
                ir.inst_uses
                    .get(ev)
                    .is_some_and(|uses| uses.iter().any(|u| cb_sites_set.contains(u)))
            });
            if read_in_cb {
                for &bi in &back_edge_indices {
                    let back_val = phi.args[bi];
                    if let Some(next_val) = find_callback_accumulator_next(ir, hp, back_val, cb, loop_blocks) {
                        let idx = accumulators.len();
                        acc_by_phi.insert(hp, idx);
                        let in_loop_vals: Vec<Value> = expanded.into_iter().collect();
                        accumulators.push(Accumulator {
                            header_phi: hp,
                            in_loop_vals,
                            next_val,
                            out_vals: Vec::new(),
                        });
                        break;
                    }
                }
            }
        }
    }

    // Bind dead non-pruned SSA PHI args to 0 so `fill_phis` never sees missing values.
    // (With the same proof as a read value: the liveness above is a guide, not a proof.)
    for dv in dead_phi_args {
        live_outs.push((dv, LiveOutKind::DeadZero, None));
        unproven.push(dv);
    }

    Ok((live_outs, accumulators, committed_inst_vals, committed_tri_vals, unproven))
}

/// What a lifted query reads (its ray, flags, mask, structure, active mask and accumulator
/// starts), each header join among them with its entry values too.
pub(super) fn query_inputs(p: &Program, q: &Query) -> Vec<Value> {
    let mut v: Vec<Value> = q.origin_vals.iter().chain(&q.dir_vals).copied().collect();
    v.push(q.tmax_val);
    if let TMin::Value(t) = q.tmin {
        v.push(t);
    }
    if let InstanceMask::Value(m) | InstanceMask::ValueShr24(m) = q.instance_mask {
        v.push(m);
    }
    v.extend(q.dyn_ray_flags);
    if let TlasSource::Heap { dynamic: Some(d), .. } = q.tlas {
        v.push(d);
    }
    v.extend(q.active_mask);
    v.extend(q.accumulators.iter().map(|a| a.header_phi));
    let h = &p.blocks[q.header];
    let entries: Vec<usize> = h.preds.iter().enumerate().filter(|(_, b)| !q.loop_blocks.contains(b)).map(|(n, _)| n).collect();
    for phi in &h.phis {
        if v.contains(&phi.value) {
            v.extend(entries.iter().map(|&n| phi.args[n]));
        }
    }
    v
}

/// The walk's code a lift keeps: its callback's blocks (none for an inline callback) and sites.
pub(super) fn kept_code(p: &Program, cb: &Callback) -> (HashSet<usize>, HashSet<Site>) {
    let blocks = match &cb.kind {
        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
        CallbackKind::Inline { .. } => HashSet::new(),
    };
    (blocks, callback_sites(p, cb).into_iter().collect())
}

/// What the lift replaces, for [`observable_past`].
pub(super) struct Replaced<'r> {
    /// The walk whose value is followed (its blocks become the query).
    pub own: &'r HashSet<usize>,
    /// The blocks of the other lifted walks (each becomes its own query).
    pub others: &'r HashSet<usize>,
    /// What the other lifted walks' queries read: their ray, flags, mask, structure, the
    /// active mask, accumulator starts, and each input header join's entry values.
    pub others_inputs: &'r HashSet<Value>,
    /// Instructions outside the walks the lift replaces with what the queries give (committed
    /// attribute loads) or with constants (dead sites): their reads observe nothing, their
    /// results depend on no register.
    pub sites: &'r HashSet<Site>,
    /// The structure: which instructions run under a lane guard.
    pub st: &'r crate::structure::Structured,
    /// The walk's code the lift keeps (its non-opaque candidate callback, run for each
    /// candidate inside the query's `Proceed` loop): blocks, and sites of an inline callback.
    pub kept_blocks: &'r HashSet<usize>,
    pub kept_sites: &'r HashSet<Site>,
    /// The constant a value is, where it is one (`IrIndex::const_val`).
    pub konst: &'r dyn Fn(Value) -> Option<u32>,
    /// The other lifted walks' committed node pointers' starting values (inputs of their queries,
    /// in `others_inputs`), each with that walk's committed pointer values its exits leave: the
    /// query gives them `hit ? ((start & !7) ^ 8) | 16 : start`, so a test of equality with a
    /// constant is decided by the two walks' hit status (a chain).
    pub hit_seeds: &'r HashMap<Value, Vec<Value>>,
    /// Only the walk's own blocks (its kept callback): for what the callback's lowering binds
    /// (candidate state, old destinations). Past the walk a value of it is a live-out, which the
    /// query's result materializes and its own proof covers, not the callback's binding.
    pub callback_only: bool,
    /// With `callback_only`: the callback's accumulators (header joins, in-walk copies and the
    /// values they carry out), which do take the callback's values past the walk; reaching one is
    /// refused.
    pub acc_vals: &'r HashSet<Value>,
    /// What the walk's own query reads (`walk_inputs`: ray, TMin, TMax, mask, flags, structure,
    /// committed starts, the header joins its kept callback reads; header joins as their entry
    /// values), where known. A value made past the walk that comes around an enclosing loop
    /// into the walk is observed only if it is one of these: the walk's other code is the
    /// query's, and every value the walk leaves is the query's result or a constant.
    pub own_inputs: Option<&'r HashSet<Value>>,
}

impl Replaced<'_> {
    /// Whether values `reads`, made past the walk and read again inside it (an enclosing loop),
    /// reach only code the query replaces ([`Replaced::own_inputs`]).
    fn only_walk_internal(&self, reads: impl IntoIterator<Item = Value>) -> bool {
        only_walk_internal(self.own_inputs, super::super::shader::rt_spill_exception(), reads)
    }
}

/// [`Replaced::only_walk_internal`]: none of `reads` is an input of the walk's query (`inputs`,
/// unknown: refused). Not with the spill exception, whose live-out takes the walk's entry value.
pub(super) fn only_walk_internal(inputs: Option<&HashSet<Value>>, spill_exception: bool, reads: impl IntoIterator<Item = Value>) -> bool {
    let Some(inputs) = inputs else { return false };
    !spill_exception && reads.into_iter().all(|a| !inputs.contains(&a))
}

/// Whether `inst` at `site` overwrites VGPR `reg` whole in every lane that runs it, so the
/// register's old value (an implicit read in the IR: lanes outside EXEC keep it) reaches nothing:
/// a plain vector ALU write (no SDWA or DPP, no 16-bit half, no lane-indexed or relative form)
/// or a whole-dword load, unguarded, outside a wave-wide region; as the lowering writes it (`Lower::write_placed` takes
/// the old value only under a guard; SDWA, DPP, 16-bit halves, `v_writelane`, permutes and
/// relative moves keep old bits).
fn overwrites_whole(inst: &Inst, site: Site, reg: Reg, st: &crate::structure::Structured) -> bool {
    let n = inst.name();
    let whole = match &inst.fields {
        Fields::Valu(v) => {
            v.sdwa.is_none()
                && v.dpp.is_none()
                && v.opsel == 0
                && !n.contains("16")
                && !["writelane", "permlane", "movrel", "swaprel", "mac", "dot"].iter().any(|k| n.contains(k))
        }
        // A load writes whole dwords in the lanes that run it (not a 16-bit half, not into LDS,
        // not an atomic's returned value): the lowering's `write` too.
        Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Ds { .. } | Fields::Image { .. } => {
            ["global_load_", "flat_load_", "scratch_load_", "buffer_load_", "tbuffer_load_", "ds_read", "image_load", "image_sample", "image_gather4"].iter().any(|k| n.starts_with(k))
                && !n.contains("d16")
                && !n.contains("lds")
                && !n.contains("atomic")
        }
        _ => false,
    };
    whole
        && matches!(reg, Reg::V(_))
        && !is_explicit_read(inst, reg)
        && inst.writes.iter().any(|&(w, _)| w == reg)
        && st.guards[site.0][site.1].is_none()
        && !st.wide.contains(&site.0)
}

/// Whether `start`, a value a walk leaves in a register, can change anything the program does
/// once the walks are replaced by queries: a forward dependence closure over the SSA form to a
/// fixed point (a join taking a dependent value is dependent; an instruction reading one makes
/// everything it writes dependent, SCC, VCC and EXEC included; an old destination a write keeps in
/// lanes outside EXEC is a read like any other). `Err` names the first dependent read that is
/// observable or not modelled:
/// - a memory access (loads too: an address), an export or message, a write of EXEC, a branch;
/// - an input of another lifted walk's query (`others_inputs`);
/// - inside this walk, a read of a value made past it (carried around an enclosing loop back
///   into the walk; `start` itself when not `start_in_walk`). The walk's reads of values its
///   kept callback made are its own state, which the query replaces.
///
/// Reads inside another lifted walk of what is not its input observe nothing (its blocks become
/// the query, whose outputs have their own proofs); so do reads by replaced sites. `Ok`: nothing
/// the program can observe depends on `start`, on any path, so the lift may give any value there.
pub(super) fn observable_past(p: &Program, start: Value, start_in_walk: bool, r: &Replaced<'_>) -> Result<(), String> {
    observed_past(p, start, start_in_walk, r, Tests::None)
}

/// [`observable_past`] for a committed node pointer the query gives as `hit ? other : miss`,
/// where `miss` is the walk's own starting value (`miss.0`, constant `miss.1` if it is one) and
/// `other` any value but that one: an equality test of it against `miss` gives exactly the hit
/// status, so its result depends on nothing else; every other observable use is refused as by
/// [`observable_past`].
pub(super) fn status_only_past(p: &Program, starts: &[Value], r: &Replaced<'_>, miss: (Value, Option<u32>)) -> Result<(), String> {
    observed_past_from(p, starts, true, r, Tests::EqualTo(miss.0, miss.1))
}

/// Whether `inst` tests a value's sign against zero (a float compare with +0 or -0).
fn tests_sign(inst: &Inst, copy: &HashSet<Value>) -> bool {
    let n = inst.name();
    let ordered = ["_gt_f32", "_lt_f32", "_ge_f32", "_le_f32", "_ngt_f32", "_nlt_f32", "_nge_f32", "_nle_f32"];
    if !(n.starts_with("v_cmp_") || n.starts_with("v_cmpx_")) || !ordered.iter().any(|k| n.ends_with(k)) {
        return false;
    }
    let Fields::Valu(v) = &inst.fields else { return false };
    if v.sdwa.is_some() || v.dpp.is_some() || v.neg != 0 || v.abs != 0 || v.src.len() != 2 {
        return false;
    }
    let zero = |op: &Operand| matches!(const_u32(op), Some(0 | 0x8000_0000));
    let ours = |op: &Operand| read_op(inst, op).is_some_and(|x| copy.contains(&x));
    (ours(&v.src[0]) && zero(&v.src[1])) || (ours(&v.src[1]) && zero(&v.src[0]))
}

/// The bits of a copy's node type `inst` takes (`v_and_b32 x, m` with `m` within 7, or
/// `v_bfe_u32 x, 0, 3`): the mask.
fn takes_node_type(inst: &Inst, copy: &HashSet<Value>) -> Option<u32> {
    let Fields::Valu(v) = &inst.fields else { return None };
    if v.sdwa.is_some() || v.dpp.is_some() || v.neg != 0 || v.abs != 0 {
        return None;
    }
    let ours = |o: &Operand| read_op(inst, o).is_some_and(|x| copy.contains(&x));
    let within = |m: Option<u32>| m.filter(|&m| m & !7 == 0);
    match inst.name() {
        "v_and_b32" if v.src.len() == 2 => {
            if ours(&v.src[0]) { within(const_u32(&v.src[1])) } else if ours(&v.src[1]) { within(const_u32(&v.src[0])) } else { None }
        }
        "v_bfe_u32" if v.src.len() == 3 && ours(&v.src[0]) && const_u32(&v.src[1]) == Some(0) && const_u32(&v.src[2]) == Some(3) => Some(7),
        _ => None,
    }
}

/// Whether `inst` compares a node type in `types` (with the bits it kept) with a constant and
/// gives the same outcome for every triangle node type (0 to 3): the query commits triangles only, so on a hit the outcome
/// is the console's whatever triangle it was.
fn tests_triangle_type(inst: &Inst, types: &HashMap<Value, u32>) -> bool {
    let n = inst.name();
    let Some(rest) = n.strip_prefix("v_cmp_").or_else(|| n.strip_prefix("v_cmpx_")) else { return false };
    let Some((kind, ty)) = rest.split_once('_') else { return false };
    let Fields::Valu(v) = &inst.fields else { return false };
    if v.sdwa.is_some() || v.dpp.is_some() || v.neg != 0 || v.abs != 0 || v.src.len() != 2 || !matches!(ty, "u32" | "i32") {
        return false;
    }
    let mask = |o: &Operand| read_op(inst, o).and_then(|x| types.get(&x).copied());
    let (k, type_first, m) = match (mask(&v.src[0]), mask(&v.src[1]), const_u32(&v.src[0]), const_u32(&v.src[1])) {
        (Some(m), _, _, Some(k)) => (k, true, m),
        (_, Some(m), Some(k), _) => (k, false, m),
        _ => return false,
    };
    let outcome = |t: u32| {
        let t = t & m;
        let (a, b) = if type_first { (t, k) } else { (k, t) };
        let (sa, sb) = (a as i32, b as i32);
        match (kind, ty) {
            ("eq", _) => Some(a == b),
            ("ne" | "lg", _) => Some(a != b),
            ("lt", "u32") => Some(a < b),
            ("le", "u32") => Some(a <= b),
            ("gt", "u32") => Some(a > b),
            ("ge", "u32") => Some(a >= b),
            ("lt", _) => Some(sa < sb),
            ("le", _) => Some(sa <= sb),
            ("gt", _) => Some(sa > sb),
            ("ge", _) => Some(sa >= sb),
            _ => None,
        }
    };
    let first = outcome(0);
    first.is_some() && (1..4).all(|t| outcome(t) == first)
}

/// gpurt's invalid node pointer (no node is at it).
const INVALID_NODE: u32 = u32::MAX;

/// Whether `inst` tests a value for equality with `miss` (either operand order), so its result is
/// the hit status when the value is a committed node pointer given as `hit ? other : miss`.
fn tests_against(inst: &Inst, dep: &HashSet<Value>, miss: (Value, Option<u32>), konst: &dyn Fn(Value) -> Option<u32>) -> bool {
    let n = inst.name();
    let eq = ["v_cmp_eq_u32", "v_cmp_ne_u32", "v_cmp_lg_u32", "v_cmp_eq_i32", "v_cmp_ne_i32", "v_cmpx_eq_u32", "v_cmpx_ne_u32", "v_cmpx_eq_i32", "v_cmpx_ne_i32", "s_cmp_eq_u32", "s_cmp_lg_u32", "s_cmp_eq_i32", "s_cmp_lg_i32"];
    if !eq.contains(&n) {
        return false;
    }
    let srcs: &[Operand] = match &inst.fields {
        Fields::Valu(v) if v.sdwa.is_none() && v.dpp.is_none() && v.neg == 0 && v.abs == 0 => &v.src,
        Fields::Sop { src, .. } => src,
        _ => return false,
    };
    if srcs.len() != 2 {
        return false;
    }
    let side = |op: &Operand| -> (Option<Value>, Option<u32>) { (read_op(inst, op), const_u32(op)) };
    let (a, b) = (side(&srcs[0]), side(&srcs[1]));
    let is_dep = |x: &(Option<Value>, Option<u32>)| x.0.is_some_and(|v| dep.contains(&v));
    let is_miss = |x: &(Option<Value>, Option<u32>)| x.0 == Some(miss.0) || (miss.1.is_some() && x.1.or_else(|| x.0.and_then(konst)) == miss.1);
    (is_dep(&a) && is_miss(&b)) || (is_dep(&b) && is_miss(&a))
}

/// The tests of the start value whose results depend on nothing else (see the callers).
#[derive(Clone, Copy)]
enum Tests {
    None,
    /// Equality with this value (or constant): `hit ? other : this`.
    EqualTo(Value, Option<u32>),
    /// Ordered comparison with zero: a value given by its sign.
    Sign,
    /// A candidate's node pointer, given as a triangle node's (`8`): its triangle-type tests, and
    /// equality with gpurt's `INVALID_NODE` (`0xFFFFFFFF`) or with 0 (offset 0 holds the
    /// structure's header, `AccelStructHeader`), which no node pointer is, have the outcome every
    /// triangle candidate gives (the query calls the callback for triangles only).
    Candidate,
}

/// Lanes as a disjunction of conjunctions of the structure's conditions (`(b, holds)` as in
/// [`crate::structure::Bools::meet`]); `[[]]` is every lane, `[]` none.
type Lanes = Vec<Vec<(Bool, bool)>>;

/// At most this many conjunctions per value, and conditions per conjunction: past it, the
/// value's lanes are taken as every lane (an over-approximation, never fewer lanes).
const MAX_CLAUSES: usize = 48;
const MAX_CONDS: usize = 24;

/// `a` with every conjunction also requiring `with`.
fn lanes_and(a: &Lanes, with: &[(Bool, bool)]) -> Lanes {
    a.iter()
        .map(|c| {
            let mut c = c.clone();
            for &w in with {
                if !c.contains(&w) {
                    c.push(w);
                }
            }
            c
        })
        .collect()
}

/// `into` with `add`'s conjunctions; whether it grew. Too many, or too long: every lane.
fn lanes_union(into: &mut Lanes, add: Lanes) -> bool {
    if into.iter().any(Vec::is_empty) {
        return false;
    }
    let mut grew = false;
    for mut c in add {
        c.sort_unstable();
        if c.len() > MAX_CONDS {
            c.clear();
        }
        if c.is_empty() {
            *into = vec![vec![]];
            return true;
        }
        if !into.contains(&c) {
            into.push(c);
            grew = true;
        }
    }
    if into.len() > MAX_CLAUSES {
        *into = vec![vec![]];
    }
    grew
}

fn observed_past(p: &Program, start: Value, start_in_walk: bool, r: &Replaced<'_>, tests: Tests) -> Result<(), String> {
    observed_past_from(p, &[start], start_in_walk, r, tests)
}

/// [`observed_past`] from several values at once, each holding the walk's value: the values the
/// query gives one result to (a committed node pointer at each of the walk's exits), so a join of
/// them is a copy too.
fn observed_past_from(p: &Program, starts: &[Value], start_in_walk: bool, r: &Replaced<'_>, tests: Tests) -> Result<(), String> {
    // A join taken as a copy because its other inputs did not depend on the walk is refuted
    // when one of them turns out to (the closure only grows): then everything is redone without
    // it.
    let mut refuted: HashSet<Value> = HashSet::new();
    loop {
        match observed_past_once(p, starts, start_in_walk, r, tests, &refuted) {
            Ok(r) => return r,
            Err(v) => {
                if !refuted.insert(v) {
                    return Err(format!("{v:?}: refuted twice"));
                }
            }
        }
    }
}

/// One pass of [`observed_past_from`]: `Err(join)` when a join taken as a copy is refuted.
fn observed_past_once(p: &Program, starts: &[Value], start_in_walk: bool, r: &Replaced<'_>, tests: Tests, refuted: &HashSet<Value>) -> Result<Result<(), String>, Value> {
    const MEMORY: [&str; 26] = ["buffer_", "tbuffer_", "global_", "flat_", "scratch_", "image_", "ds_", "gds_", "s_load_", "s_buffer_", "s_store_", "s_atomic_", "s_scratch_", "exp", "s_sendmsg", "s_cbranch", "s_setpc", "s_swappc", "s_getpc", "s_call", "s_trap", "s_rfe", "s_dcache", "s_icache", "s_memtime", "s_memrealtime"];
    let observable = |inst: &Inst| -> bool {
        let n = inst.name();
        MEMORY.iter().any(|m| n.starts_with(m)) || inst.writes.iter().any(|(w, _)| matches!(w, Reg::S(c) if *c == EXEC || *c == EXEC + 1))
    };
    let st = r.st;
    // The block each value is made in (for the loop headers' conditions below).
    let def_block: HashMap<Value, usize> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, blk)| blk.phis.iter().map(|ph| ph.value).chain(blk.insts.iter().flat_map(|i| i.writes.iter().map(|&(_, w)| w))).map(move |v| (v, b)))
        .collect();
    // The lanes that run instruction `i` of block `bb`.
    let at = |bb: usize, i: usize| -> Vec<(Bool, bool)> {
        let mut w = vec![(st.reach[bb], true)];
        if let Some(g) = st.guards[bb][i] {
            w.push((g, true));
        }
        w
    };
    // The lanes that go from block `q` to block `b` (a wave-wide block: every lane that reaches it).
    let edge = |q: usize, b: usize| -> Vec<(Bool, bool)> {
        let mut w = vec![(st.reach[q], true)];
        if let crate::structure::LaneExit::Branch { when, taken, not_taken } = st.exits[q]
            && taken != not_taken
            && !st.wide.contains(&q)
        {
            w.push((when, taken == b));
        }
        w
    };
    // Path sensitivity (G2 step 4; after dakisback2 5485daf's lane disjointness, GPL-3.0): each
    // dependent value with the lanes where it holds the walk's value. A read is observable only
    // where its lanes can meet those. A join at a loop header (an edge from a later block) loses
    // the conditions on atoms the loop defines: those may be another iteration's.
    let mut dep: HashMap<Value, Lanes> = starts.iter().map(|&x| (x, vec![vec![]])).collect();
    // How each dependent value became one (diagnostics): the value it came from and where.
    let mut via: HashMap<Value, (Value, String)> = HashMap::new();
    let chain = |via: &HashMap<Value, (Value, String)>, mut v: Value| -> String {
        let mut steps = Vec::new();
        while let Some((from, at)) = via.get(&v) {
            steps.push(at.clone());
            v = *from;
            if steps.len() >= 12 {
                break;
            }
        }
        steps.reverse();
        if steps.is_empty() { String::new() } else { format!(" (via {})", steps.join(", ")) }
    };
    // The dependent values that are the start value itself (plain copies and joins of copies).
    let mut copy: HashSet<Value> = starts.iter().copied().collect();
    // Joins taken as copies because their other inputs did not depend on the walk, with them.
    let mut partial: Vec<(Value, Vec<Value>)> = Vec::new();
    // Node types taken from copies (`Tests::EqualTo`: the hit value's type is a triangle's).
    let mut types: HashMap<Value, u32> = HashMap::new();
    // The dependent values made past the walk (outside its blocks): one of them read inside the
    // walk came around an enclosing loop into it. (Values its kept callback makes and the walk
    // reads are the walk's own state, which the query replaces.)
    let mut past: HashSet<Value> = if start_in_walk { HashSet::new() } else { starts.iter().copied().collect() };
    let meets = |l: &Lanes, w: &[(Bool, bool)]| l.iter().any(|c| {
        let mut all = c.clone();
        all.extend_from_slice(w);
        st.bools.meet(&all)
    });
    loop {
        let mut grew = false;
        for (bb, blk) in p.blocks.iter().enumerate() {
            // Past the walk, a value of the walk is a live-out the query materializes, unless it
            // is a callback accumulator's (`callback_only`).
            let walk_value = |a: &Value| r.callback_only && !r.own.contains(&bb) && def_block.get(a).is_some_and(|d| r.own.contains(d)) && !r.acc_vals.contains(a);
            let inside = r.own.contains(&bb) && !r.kept_blocks.contains(&bb);
            let other = !inside && r.others.contains(&bb);
            let header = blk.preds.iter().any(|&q| q >= bb);
            for ph in &blk.phis {
                let reads: Vec<(usize, Value)> = ph.args.iter().copied().enumerate().filter(|(_, a)| dep.contains_key(a) && !walk_value(a)).collect();
                if reads.is_empty() {
                    continue;
                }
                if inside {
                    if reads.iter().any(|(_, a)| past.contains(a)) && !r.only_walk_internal(reads.iter().map(|&(_, a)| a).chain([ph.value])) {
                        return Ok(Err(format!("B{bb}: a join of the walk takes it (an enclosing loop)")));
                    }
                    continue;
                }
                if other {
                    let inputs: Vec<Value> = reads.iter().map(|&(_, a)| a).filter(|a| r.others_inputs.contains(a)).chain(r.others_inputs.contains(&ph.value).then_some(ph.value)).collect();
                    if let Some(&a) = inputs.first() {
                        // A chain: another walk's committed pointer starting from this one, tested
                        // only against a constant here. Its exits' values are followed as copies.
                        if matches!(tests, Tests::EqualTo(_, Some(_))) && inputs.iter().all(|x| r.hit_seeds.contains_key(x)) {
                            for x in &inputs {
                                for &o in &r.hit_seeds[x] {
                                    if !dep.contains_key(&o) {
                                        dep.insert(o, vec![vec![]]);
                                        past.insert(o);
                                        via.entry(o).or_insert((a, format!("chained walk B{bb}")));
                                        grew = true;
                                    }
                                    grew |= copy.insert(o);
                                }
                            }
                            continue;
                        }
                        return Ok(Err(format!("B{bb}: an input of another lifted walk ({:?}){}", ph.reg, chain(&via, a))));
                    }
                    continue;
                }
                // At a loop header a condition whose atoms the loop defines may be another
                // iteration's: those are dropped (fewer conditions, more lanes). Conditions on
                // atoms defined outside the loop (before its header or after its last block)
                // hold the same in every iteration and are kept.
                let latch = blk.preds.iter().copied().filter(|&q| q >= bb).max().unwrap_or(bb);
                let stable = |c: &[(Bool, bool)]| -> Vec<(Bool, bool)> {
                    c.iter()
                        .copied()
                        .filter(|&(b, _)| {
                            st.bools.support(b).iter().all(|a| match a {
                                Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::Opaque(v) => def_block.get(v).is_some_and(|&d| d < bb || d > latch),
                                Atom::Constant(_) => true,
                            })
                        })
                        .collect()
                };
                let mut lanes: Lanes = Vec::new();
                for &(n, a) in &reads {
                    let q = blk.preds[n];
                    let mut l = lanes_and(&dep[&a], &edge(q, bb));
                    if header {
                        l = l.iter().map(|c| stable(c)).collect();
                    }
                    lanes_union(&mut lanes, l);
                }
                lanes.retain(|c| st.bools.meet(c));
                if lanes.is_empty() {
                    continue;
                }
                let was_new = !dep.contains_key(&ph.value);
                let entry = dep.entry(ph.value).or_default();
                if lanes_union(entry, lanes) || was_new {
                    grew = true;
                    if !r.own.contains(&bb) {
                        past.insert(ph.value);
                    }
                    via.entry(ph.value).or_insert((reads[0].1, format!("phi B{bb}")));
                }
                let is_copy = |a: &Value| copy.contains(a) || matches!(tests, Tests::EqualTo(m, k) if m == *a || (k.is_some() && (r.konst)(*a) == k));
                if ph.args.iter().all(is_copy) {
                    grew |= copy.insert(ph.value);
                } else if !refuted.contains(&ph.value) && ph.args.iter().all(|a| is_copy(a) || !dep.contains_key(a)) {
                    // A copy in every lane where it holds the walk's value: the others came from
                    // inputs that do not depend on it (checked again at the end).
                    if copy.insert(ph.value) {
                        grew = true;
                        partial.push((ph.value, ph.args.clone()));
                    }
                } else if why_enabled() && matches!(tests, Tests::EqualTo(..)) && !copy.contains(&ph.value) {
                    let args: Vec<String> = ph.args.iter().map(|a| format!("{a:?}{}{:?}", if copy.contains(a) { "c" } else { "" }, (r.konst)(*a))).collect();
                    eprintln!("  HWRT-NOCOPY B{bb} {:?} {:?}: {}", ph.reg, ph.value, args.join(" "));
                }
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                let inside = inside && !r.kept_sites.contains(&(bb, i));
                let lanes_here = at(bb, i);
                // Each dependent read with the lanes where the value it takes is the walk's.
                let mut reads: Vec<(Value, Lanes)> = Vec::new();
                for &(reg, v) in &inst.reads {
                    if walk_value(&v) {
                        continue;
                    }
                    let Some(l) = dep.get(&v) else { continue };
                    if overwrites_whole(inst, (bb, i), reg, st) {
                        continue;
                    }
                    let implicit = matches!(reg, Reg::V(_)) && !is_explicit_read(inst, reg) && inst.writes.iter().any(|&(w, _)| w == reg);
                    let mut lanes = if implicit {
                        // An old destination stays only in lanes the write leaves out: those
                        // outside the instruction's guard.
                        match st.guards[bb][i] {
                            Some(g) => lanes_and(l, &[(st.reach[bb], true), (g, false)]),
                            None => lanes_and(l, &[(st.reach[bb], true)]),
                        }
                    } else {
                        lanes_and(l, &lanes_here)
                    };
                    lanes.retain(|c| st.bools.meet(c));
                    if !lanes.is_empty() {
                        reads.push((v, lanes));
                    }
                }
                if reads.is_empty() {
                    continue;
                }
                if inside {
                    if reads.iter().any(|(a, _)| past.contains(a)) && !r.only_walk_internal(reads.iter().map(|&(a, _)| a)) {
                        return Ok(Err(format!("B{bb} {:#x} {} in the walk reads it (an enclosing loop)", inst.machine.offset, inst.name())));
                    }
                    continue;
                }
                if other {
                    let inputs: Vec<Value> = reads.iter().map(|(a, _)| *a).filter(|a| r.others_inputs.contains(a)).collect();
                    if let Some(&a) = inputs.first() {
                        // A chain (as for a join above).
                        if matches!(tests, Tests::EqualTo(_, Some(_))) && inputs.iter().all(|x| r.hit_seeds.contains_key(x)) {
                            for x in &inputs {
                                for &o in &r.hit_seeds[x] {
                                    if !dep.contains_key(&o) {
                                        dep.insert(o, vec![vec![]]);
                                        past.insert(o);
                                        via.entry(o).or_insert((a, format!("chained walk B{bb}")));
                                        grew = true;
                                    }
                                    grew |= copy.insert(o);
                                }
                            }
                            continue;
                        }
                        return Ok(Err(format!("B{bb} {:#x} {}: an input of another lifted walk{}", inst.machine.offset, inst.name(), chain(&via, a))));
                    }
                    continue;
                }
                if r.sites.contains(&(bb, i)) {
                    continue;
                }
                let cut = match tests {
                    Tests::None => false,
                    Tests::EqualTo(m, k) => tests_against(inst, &copy, (m, k), r.konst) || tests_triangle_type(inst, &types),
                    Tests::Sign => tests_sign(inst, &copy),
                    Tests::Candidate => tests_triangle_type(inst, &types) || [INVALID_NODE, 0].iter().any(|&k| tests_against(inst, &copy, (starts[0], Some(k)), r.konst)),
                };
                if cut {
                    continue;
                }
                if matches!(tests, Tests::EqualTo(..) | Tests::Candidate)
                    && let Some(m) = takes_node_type(inst, &copy)
                {
                    for &(_, w) in &inst.writes {
                        types.insert(w, m);
                    }
                }
                if observable(inst) {
                    // Observable only where the lanes that run it can hold the walk's value (with
                    // XUMA_G2_SMT, a meet the BDD keeps is asked of z3 too: unsat drops it).
                    let observed = |l: &Lanes| {
                        l.iter().any(|c| {
                            let mut all = c.clone();
                            all.extend_from_slice(&lanes_here);
                            st.bools.meet(&all) && !(super::g2smt::enabled() && super::g2smt::refutes(p, st, &all))
                        })
                    };
                    if reads.iter().any(|(_, l)| observed(l)) {
                        if why_enabled() {
                            let show = |c: &[(Bool, bool)]| c.iter().map(|&(b, h)| format!("{}{:?}", if h { "" } else { "!" }, st.bools.support(b))).collect::<Vec<_>>().join(" & ");
                            for (v, l) in &reads {
                                for c in l.iter().filter(|c| meets(&vec![(*c).clone()], &lanes_here)) {
                                    eprintln!("  HWRT-LANES {v:?} at {:#x}: walk value where [{}]; runs where [{}]", inst.machine.offset, show(c), show(&lanes_here));
                                }
                            }
                        }
                        return Ok(Err(format!("B{bb} {:#x} {} reads it{}", inst.machine.offset, inst.name(), chain(&via, reads[0].0))));
                    }
                    continue;
                }
                let copies = matches!(inst.name(), "v_mov_b32" | "s_mov_b32")
                    && match &inst.fields {
                        Fields::Valu(v) => v.sdwa.is_none() && v.dpp.is_none() && v.neg == 0 && v.abs == 0 && !v.clamp && v.omod == 0,
                        _ => true,
                    }
                    && inst.reads.iter().any(|&(reg, v)| copy.contains(&v) && is_explicit_read(inst, reg))
                    && st.guards[bb][i].is_none();
                let mut lanes: Lanes = Vec::new();
                for (_, l) in &reads {
                    lanes_union(&mut lanes, l.clone());
                }
                for &(_, w) in &inst.writes {
                    if copies {
                        grew |= copy.insert(w);
                    }
                    let was_new = !dep.contains_key(&w);
                    let entry = dep.entry(w).or_default();
                    if lanes_union(entry, lanes.clone()) || was_new {
                        grew = true;
                        if !r.own.contains(&bb) {
                            past.insert(w);
                        }
                        via.entry(w).or_insert((reads[0].0, format!("{:#x} {}", inst.machine.offset, inst.name())));
                    }
                }
            }
        }
        if !grew {
            // Each join taken as a copy by its other inputs' independence: still independent.
            for &(jv, ref args) in &partial {
                if args.iter().any(|a| dep.contains_key(a) && !copy.contains(a) && !matches!(tests, Tests::EqualTo(m, k) if m == *a || (k.is_some() && (r.konst)(*a) == k))) {
                    return Err(jv);
                }
            }
            return Ok(Ok(()));
        }
    }
}

/// Checks if `v` has any data use outside `loop_blocks`.
fn is_used_outside(ir: &IrIndex<'_>, v: Value, loop_blocks: &HashSet<usize>) -> bool {
    if let Some(uses) = ir.inst_uses.get(&v)
        && uses.iter().any(|&(b, _)| !loop_blocks.contains(&b))
    {
        return true;
    }
    if let Some(puses) = ir.phi_uses.get(&v)
        && puses.iter().any(|&(b, _)| !loop_blocks.contains(&b))
    {
        return true;
    }
    false
}

/// Returns true if all uses of `v` outside `loop_blocks` are dead EXEC restores
/// or dead PHIs (i.e. lane-mask bookkeeping only).
fn is_only_exec_or_dead_outside(
    ir: &IrIndex<'_>,
    v: Value,
    loop_blocks: &HashSet<usize>,
) -> bool {
    if let Some(uses) = ir.inst_uses.get(&v) {
        for &(b, i) in uses {
            if loop_blocks.contains(&b) {
                continue;
            }
            let inst = ir.inst((b, i));
            let is_exec_restore = matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.writes.iter().all(|&(r, _)| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1));
            if !is_exec_restore {
                return false;
            }
        }
    }
    if let Some(puses) = ir.phi_uses.get(&v) {
        for &(b, pi) in puses {
            if loop_blocks.contains(&b) {
                continue;
            }
            let phi = &ir.p.blocks[b].phis[pi];
            // Check if that PHI itself has any real uses!
            if ir.inst_uses.contains_key(&phi.value) || ir.phi_uses.contains_key(&phi.value) {
                return false;
            }
        }
    }
    true
}

/// Given a header PHI `hp` and its loop-exit/back-edge value `out_v`, traces
/// `out_v` back into `callback` to find the SSA value computed inside the
/// callback that produces the updated accumulator.
fn find_callback_accumulator_next(
    ir: &IrIndex<'_>,
    hp: Value,
    out_v: Value,
    cb: &Callback,
    loop_blocks: &HashSet<usize>,
) -> Option<Value> {
    let cb_sites: HashSet<Site> = callback_sites(ir.p, cb).into_iter().collect();
    let cb_blocks: HashSet<usize> = match &cb.kind {
        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
        CallbackKind::Inline { block, .. } => HashSet::from([*block]),
    };

    let mut visited = HashSet::new();
    let mut work = vec![out_v];
    let mut found = None;
    while let Some(v) = work.pop() {
        if !visited.insert(v) || v == hp {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&v) {
            if cb_sites.contains(&site) {
                found = Some(v);
                break;
            }
            // Follow `v_mov_b32` outside callback inside `loop_blocks`.
            if loop_blocks.contains(&site.0)
                && ir.inst(site).name() == "v_mov_b32"
                && let Fields::Valu(val) = &ir.inst(site).fields
                && val.src.len() == 1
                && let Some(src) = read_op(ir.inst(site), &val.src[0])
            {
                work.push(src);
            }
        } else if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            if cb_blocks.contains(&pb)
                && !matches!(cb.kind, CallbackKind::Inline { .. })
            {
                found = Some(v);
                break;
            }
            if loop_blocks.contains(&pb) {
                for &arg in &ir.p.blocks[pb].phis[pi].args {
                    if arg != hp {
                        work.push(arg);
                    }
                }
            }
        }
    }
    found
}

// ---------------------------------------------------------------------------
// Step 9: Attribute Load Recognition (Candidate & Committed)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn find_attr_loads(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    sites: &[Site],
    tlas: &TlasInfo,
    inst_ptr_roots: &HashSet<Value>,
    tri_ptr_roots: &HashSet<Value>,
    candidate: bool,
    attr_loads: &mut Vec<(Site, AttrLoad)>,
    dead_sites: &mut Vec<Site>,
) -> Result<(), String> {
    // Expand `inst_ptr_roots` and `tri_ptr_roots` through `v_mov_b32` and PHIs in `sites`.
    let site_blocks: HashSet<usize> = sites.iter().map(|&(b, _)| b).collect();
    let inst_ptrs = expand_ptr_vals(ir, inst_ptr_roots, &site_blocks);
    let tri_ptrs = expand_ptr_vals(ir, tri_ptr_roots, &site_blocks);
    let mut meets = crate::structure::Meets::default();

    // Pass 1: Find all instance-node loads (`tlas_base + ((inst_ptr >> 3) << 6) + offset`).
    //         Track `[instance + 60]` results as `blas_base_vals`!
    let mut blas_base_loads: Vec<(Site, Value)> = Vec::new();
    let mut blas_base_vals: HashSet<Value> = HashSet::new();
    let mut handled_loads: HashSet<Site> = HashSet::new();

    for &site in sites {
        let inst = ir.inst(site);
        if !inst.name().starts_with("global_load_") {
            continue;
        }
        let Fields::Flat { addr: Some(addr_op), offset: inst_off, .. } = &inst.fields else {
            continue;
        };
        let Some(addr_lo) = read_op_word(inst, addr_op, 0) else { continue };
        let Some(addr_hi) = read_op_word(inst, addr_op, 1) else { continue };
        let load_cond = make_load_cond(st, site);

        if let Some(byte_off) = match_instance_addr(
            ir,
            st,
            addr_lo,
            addr_hi,
            *inst_off,
            tlas,
            &inst_ptrs,
            &site_blocks,
            &load_cond,
            &mut meets,
        ) {
            match (inst.name(), byte_off) {
                ("global_load_dword", 48) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::InstanceId }));
                    handled_loads.insert(site);
                }
                ("global_load_dword", 52) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::InstanceContribution }));
                    handled_loads.insert(site);
                }
                ("global_load_dword", 112) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::InstanceIndex }));
                    handled_loads.insert(site);
                }
                ("global_load_dword", 60) => {
                    if let Some(w) = primary_write(inst) {
                        blas_base_loads.push((site, w));
                        blas_base_vals.insert(w);
                    }
                    handled_loads.insert(site);
                }
                ("global_load_dwordx4", 0) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::ObjToWorldRow(0) }));
                    handled_loads.insert(site);
                }
                ("global_load_dwordx4", 16) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::ObjToWorldRow(1) }));
                    handled_loads.insert(site);
                }
                ("global_load_dwordx4", 32) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::ObjToWorldRow(2) }));
                    handled_loads.insert(site);
                }
                ("global_load_dword", 120) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::UntransformedInstance }));
                    handled_loads.insert(site);
                }
                // Any other width or place inside the two transforms: word by word.
                (op, off) if load_words(op).is_some_and(|n| off % 4 == 0 && ((off < 48 && off / 4 + n <= 12) || (64..112).contains(&off) && (off - 64) / 4 + n <= 12)) => {
                    let n = load_words(op).unwrap_or(1) as u8;
                    let kind = if off < 48 { AttrKind::ObjToWorldWords((off / 4) as u8, n) } else { AttrKind::WorldToObjPacked(((off - 64) / 4) as u8, n) };
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind }));
                    handled_loads.insert(site);
                }
                (op, off) => {
                    return Err(format!("unsupported instance node load {op} at offset {off}"));
                }
            }
        }
    }

    // Pass 2: Find all BLAS triangle-node loads (`(blas_base << 8) + ((tri_ptr >> 3) << 6) + offset`).
    //         Verify that EVERY use of every `blas_base` value is accounted for!
    let mut tid_vals: Vec<Value> = Vec::new();
    let mut vertex_loads: Vec<(Site, Value)> = Vec::new();
    for &site in sites {
        if handled_loads.contains(&site) {
            continue;
        }
        let inst = ir.inst(site);
        if !inst.name().starts_with("global_load_") {
            continue;
        }
        let Fields::Flat { addr: Some(addr_op), offset: inst_off, .. } = &inst.fields else {
            continue;
        };
        let Some(addr_lo) = read_op_word(inst, addr_op, 0) else { continue };
        let Some(addr_hi) = read_op_word(inst, addr_op, 1) else { continue };
        let load_cond = make_load_cond(st, site);

        if let Some(tri_off) = match_blas_tri_addr(
            ir,
            st,
            addr_lo,
            addr_hi,
            *inst_off,
            &blas_base_vals,
            &tri_ptrs,
            &load_cond,
            &mut meets,
        ) {
            match (inst.name(), tri_off) {
                ("global_load_dword", TriNodeOff::Fixed(48)) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::GeometryIndexShl8 }));
                    handled_loads.insert(site);
                }
                ("global_load_dword", TriNodeOff::Fixed(52) | TriNodeOff::PrimIdDynamic) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::PrimitiveIndex }));
                    handled_loads.insert(site);
                }
                // G2 step 3 (rq_vertices.rs): the triangle's vertices, read from the structure the
                // query hit; the triangle-id word only says which (a dropped load, proven unread
                // once the vertex loads are replaced); the quantisation header given as "not
                // quantised" (proven in `finalize_candidate`).
                ("global_load_dword", TriNodeOff::Fixed(60)) => {
                    if let Some(w) = primary_write(inst) {
                        tid_vals.push(w);
                    }
                    dead_sites.push(site);
                    handled_loads.insert(site);
                }
                (op, TriNodeOff::BlasHeader(off)) if (16..40).contains(&off) && load_words(op).is_some_and(|n| off + 4 * n <= 40) => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::UnreadBounds(load_words(op).unwrap_or(1) as u8) }));
                    handled_loads.insert(site);
                }
                ("global_load_dword", TriNodeOff::BlasHeader(60)) if !candidate => {
                    attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::UnquantisedHeader }));
                    handled_loads.insert(site);
                }
                ("global_load_dwordx3", TriNodeOff::VertexDynamic(idx)) if !candidate => {
                    vertex_loads.push((site, idx));
                    handled_loads.insert(site);
                }
                (op, off) => {
                    return Err(format!("unsupported BLAS triangle node load {op} at {off:?}"));
                }
            }
        }
    }

    // The vertex loads' vertices, proven against the console's node format (rq_vertices.rs).
    if !vertex_loads.is_empty() {
        let roles = super::rq_vertices::vertex_roles(ir, &vertex_loads, &tid_vals, &tri_ptrs)?;
        for (&(site, _), role) in vertex_loads.iter().zip(roles) {
            attr_loads.push((site, AttrLoad { source: AttrSource::Single(0), candidate, kind: AttrKind::TriVertex(role) }));
        }
    }

    // Verify no `blas_base` value escapes into an unrecognized `global_load_*`.
    for (site, bv) in blas_base_loads {
        if blas_base_has_unhandled_load(ir, bv, &handled_loads, &site_blocks) {
            return Err(format!("BLAS base from B{}:{} feeds an unrecognized global_load (e.g. vertex fetch)", site.0, site.1));
        }
        dead_sites.push(site);
    }

    Ok(())
}

/// Phase 4: Recognizes post-loop committed attribute loads shared across 2+
/// lifted queries (e.g. Near TLAS hit vs Far TLAS fallback merging at `B_merge`),
/// creating a `MergedQuery` selector PHI in `B_merge` and lifting all downstream
/// instance/BLAS triangle attribute loads via dynamic query-handle dispatch.
fn find_merged_attr_loads(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    surviving: &[SurvivingMeta],
    plan: &mut Plan,
    why: bool,
) {
    let p = parts.p;
    let st = parts.st;

    // Build reverse maps from per-query committed sentinel values & TLAS shifted-base values.
    let mut inst_owner: HashMap<Value, usize> = HashMap::new();
    let mut inst_ambig: HashSet<Value> = HashSet::new();
    let mut tri_owner: HashMap<Value, usize> = HashMap::new();
    let mut tri_ambig: HashSet<Value> = HashSet::new();
    let mut tlas_shr8_owner: HashMap<Value, Vec<usize>> = HashMap::new();
    let mut tlas_lo_owner: HashMap<Value, Vec<usize>> = HashMap::new();

    for (qidx, meta) in surviving.iter().enumerate() {
        for &v in &meta.committed_inst_vals {
            if let Some(&prev) = inst_owner.get(&v)
                && prev != qidx
            {
                inst_ambig.insert(v);
            } else {
                inst_owner.insert(v, qidx);
            }
        }
        for &v in &meta.committed_tri_vals {
            if let Some(&prev) = tri_owner.get(&v)
                && prev != qidx
            {
                tri_ambig.insert(v);
            } else {
                tri_owner.insert(v, qidx);
            }
        }
        for &v in &meta.tlas_shr8_lo_vals {
            let e = tlas_shr8_owner.entry(v).or_default();
            if !e.contains(&qidx) {
                e.push(qidx);
            }
        }
        for &v in &meta.tlas_lo_vals {
            let e = tlas_lo_owner.entry(v).or_default();
            if !e.contains(&qidx) {
                e.push(qidx);
            }
        }
    }
    for v in inst_ambig {
        inst_owner.remove(&v);
    }
    for v in tri_ambig {
        tri_owner.remove(&v);
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Resolved {
        Query(usize),
        Zero,
        Unknown,
    }

    // Pragmatic mode: a value made before every lifted walk (the register's value where no walk
    // ran) cannot hold a committed pointer; the merge takes its path as "no query" (attributes 0)
    // without proving that path's loads unreached (a heuristic, told with XUMA_HW_RT_WHY).
    let pragmatic = !super::super::shader::rt_lift_proven();
    let first_walk = plan.query_list.iter().map(|q| ir.rpo[q.header]).min().unwrap_or(usize::MAX);
    let before_walks = |v: Value| {
        let db = ir.def_inst.get(&v).map(|s| s.0).or_else(|| ir.def_phi.get(&v).map(|d| d.0));
        pragmatic && db.is_some_and(|db| ir.rpo[db] < first_walk)
    };
    let merge_heuristic: std::cell::RefCell<Vec<(usize, String)>> = std::cell::RefCell::new(Vec::new());
    let resolve_unique_query = |start: Value,
                                owner: &HashMap<Value, usize>,
                                merge_block: usize,
                                max_rpo: usize|
     -> Resolved {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        let mut found: Option<usize> = None;
        let mut saw_zero = false;
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 24 {
                return Resolved::Unknown;
            }
            if let Some(&qidx) = owner.get(&v) {
                if ir.rpo[plan.query_list[qidx].header] >= max_rpo {
                    return Resolved::Unknown;
                }
                match found {
                    None => found = Some(qidx),
                    Some(prev) if prev == qidx => {}
                    Some(_) => return Resolved::Unknown,
                }
                continue;
            }
            // A value the program makes 0 by any instruction: the path where no query hit.
            if ir.const_val(v) == Some(0) {
                saw_zero = true;
                continue;
            }
            if before_walks(v) {
                if why {
                    eprintln!("HWRT-MERGE-HEURISTIC B{merge_block}: {v:?}, made before every walk, taken as no query");
                }
                merge_heuristic.borrow_mut().push((merge_block, format!("{v:?}, made before every walk, taken as no query")));
                saw_zero = true;
                continue;
            }
            if let Some(&site) = ir.def_inst.get(&v) {
                let inst = ir.inst(site);
                let is_guarded = st.guards[site.0][site.1].is_some();
                if is_guarded
                    && let Some(old_v) = inst.writes.iter().find_map(|&(wr, wv)| {
                        if wv == v && matches!(wr, Reg::V(_)) {
                            inst.read(wr)
                        } else {
                            None
                        }
                    })
                {
                    work.push(old_v);
                }
                match (inst.name(), &inst.fields) {
                    ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                        if const_u32(&val.src[0]) == Some(0) {
                            saw_zero = true;
                        } else if let Some(s) = read_op(inst, &val.src[0]) {
                            work.push(s);
                        } else {
                            return Resolved::Unknown;
                        }
                    }
                    ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                        if const_u32(&src[0]) == Some(0) {
                            saw_zero = true;
                        } else if let Some(s) = read_op(inst, &src[0]) {
                            work.push(s);
                        } else {
                            return Resolved::Unknown;
                        }
                    }
                    ("v_cndmask_b32", Fields::Valu(val)) if val.src.len() >= 2 => {
                        let mut handled = false;
                        if const_u32(&val.src[0]) == Some(0)
                            && let Some(s) = read_op(inst, &val.src[1])
                        {
                            saw_zero = true;
                            work.push(s);
                            handled = true;
                        } else if const_u32(&val.src[1]) == Some(0)
                            && let Some(s) = read_op(inst, &val.src[0])
                        {
                            saw_zero = true;
                            work.push(s);
                            handled = true;
                        }
                        if !handled {
                            return Resolved::Unknown;
                        }
                    }
                    _ => return Resolved::Unknown,
                }
            } else if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
                if pb == merge_block || ir.rpo[pb] >= max_rpo {
                    return Resolved::Unknown;
                }
                for (&pr, &arg) in p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args) {
                    if ir.rpo[pr] != usize::MAX {
                        work.push(arg);
                    }
                }
            } else {
                return Resolved::Unknown;
            }
        }
        match (found, saw_zero) {
            (Some(q), _) => Resolved::Query(q),
            (None, true) => Resolved::Zero,
            (None, false) => Resolved::Unknown,
        }
    };

    let val_tlas_queries = |start: Value,
                            owner: &HashMap<Value, Vec<usize>>,
                            merge_block: usize,
                            max_rpo: usize|
     -> HashSet<usize> {
        let mut out = HashSet::new();
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(v) = work.pop() {
            if !seen.insert(v) || seen.len() > 24 {
                continue;
            }
            if let Some(qs) = owner.get(&v) {
                for &q in qs {
                    if ir.rpo[plan.query_list[q].header] < max_rpo {
                        out.insert(q);
                    }
                }
                continue;
            }
            if let Some(&site) = ir.def_inst.get(&v) {
                let inst = ir.inst(site);
                if st.guards[site.0][site.1].is_some()
                    && let Some(old_v) = inst.writes.iter().find_map(|&(wr, wv)| {
                        if wv == v && matches!(wr, Reg::V(_)) {
                            inst.read(wr)
                        } else {
                            None
                        }
                    })
                {
                    work.push(old_v);
                }
                match (inst.name(), &inst.fields) {
                    ("v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32", Fields::Valu(val))
                        if !val.src.is_empty() =>
                    {
                        if let Some(s) = read_op(inst, &val.src[0]) {
                            work.push(s);
                        }
                    }
                    ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                        if let Some(s) = read_op(inst, &src[0]) {
                            work.push(s);
                        }
                    }
                    _ => {}
                }
            } else if let Some(&(pb, pi)) = ir.def_phi.get(&v)
                && pb != merge_block
                && ir.rpo[pb] < max_rpo
            {
                for (&pr, &arg) in p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args) {
                    if ir.rpo[pr] != usize::MAX {
                        work.push(arg);
                    }
                }
            }
        }
        out
    };

    // The queries whose committed pointer a value of the merge block `merge_block` can hold,
    // following phis and moves back: `None` when some source is neither one of them, nor 0, nor
    // (pragmatic mode) a value made before every walk.
    let sources = |start: Value, owner: &HashMap<Value, usize>, merge_block: usize, max_rpo: usize| -> Option<BTreeSet<usize>> {
        let mut out = BTreeSet::new();
        let mut seen = HashSet::new();
        let mut work: Vec<Value> = match ir.def_phi.get(&start) {
            Some(&(pb, pi)) if pb == merge_block => p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args).filter(|(pr, _)| ir.rpo[**pr] != usize::MAX).map(|(_, &a)| a).collect(),
            _ => vec![start],
        };
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 64 {
                return None;
            }
            if let Some(&q) = owner.get(&v) {
                if ir.rpo[plan.query_list[q].header] >= max_rpo {
                    return None;
                }
                out.insert(q);
                continue;
            }
            if ir.const_val(v) == Some(0) || before_walks(v) {
                continue;
            }
            if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
                if pb == merge_block || ir.rpo[pb] >= max_rpo {
                    return None;
                }
                for (&pr, &arg) in p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args) {
                    if ir.rpo[pr] != usize::MAX {
                        work.push(arg);
                    }
                }
                continue;
            }
            let &site = ir.def_inst.get(&v)?;
            let inst = ir.inst(site);
            match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => work.push(read_op(inst, &val.src[0])?),
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => work.push(read_op(inst, &src[0])?),
                _ => return None,
            }
            if st.guards[site.0][site.1].is_some()
                && let Some(old_v) = inst.writes.iter().find_map(|&(wr, wv)| if wv == v && matches!(wr, Reg::V(_)) { inst.read(wr) } else { None })
            {
                work.push(old_v);
            }
        }
        Some(out)
    };

    for b in 0..p.blocks.len() {
        let max_rpo = ir.rpo[b];
        if max_rpo == usize::MAX
            || plan.skipped_blocks.contains(&b)
            || plan.by_header.contains_key(&b)
            || p.blocks[b].preds.len() < 2
        {
            continue;
        }
        let blk = &p.blocks[b];

        // 1. Find all `hit_inst` PHIs in `b` merging >= 2 lifted queries, grouped by `pred_query`.
        let mut inst_groups: BTreeMap<Vec<Option<usize>>, Vec<Value>> = BTreeMap::new();
        for phi in &blk.phis {
            if !matches!(phi.reg, Reg::V(_)) {
                continue;
            }
            let mut pred_q = Vec::with_capacity(blk.preds.len());
            let mut distinct = BTreeSet::new();
            let mut ok = true;
            for (&pr, &arg) in blk.preds.iter().zip(&phi.args) {
                if ir.rpo[pr] == usize::MAX {
                    pred_q.push(None);
                    continue;
                }
                match resolve_unique_query(arg, &inst_owner, b, max_rpo) {
                    Resolved::Query(q) => {
                        distinct.insert(q);
                        pred_q.push(Some(q));
                    }
                    Resolved::Zero => pred_q.push(None),
                    Resolved::Unknown => {
                        if why && blk.preds.iter().zip(&phi.args).any(|(&pr, &a)| ir.rpo[pr] != usize::MAX && matches!(resolve_unique_query(a, &inst_owner, b, max_rpo), Resolved::Query(_))) {
                            let def = |v: Value| match (ir.def_inst.get(&v), ir.def_phi.get(&v)) {
                                (Some(&s), _) => format!("{:#x} {} reads {:?}", ir.inst(s).machine.offset, ir.inst(s).name(), ir.inst(s).reads.iter().map(|r| (r.1, ir.const_val(r.1), inst_owner.get(&r.1))).collect::<Vec<_>>()),
                                (_, Some(&(pb, pi))) => format!("phi B{pb} {:?}", p.blocks[pb].phis[pi].args.iter().map(|&a| (a, ir.const_val(a), inst_owner.get(&a))).collect::<Vec<_>>()),
                                _ => "?".to_owned(),
                            };
                            eprintln!("HWRT-MERGE-NOINST B{b} {:?}: arg {arg:?} from B{pr} resolves to no single query: {}", phi.reg, def(arg));
                        }
                        ok = false;
                        break;
                    }
                }
            }
            if why && ok && distinct.len() == 1 {
                eprintln!("HWRT-MERGE-ONE B{b} {:?}: one query {distinct:?}", phi.reg);
            }
            if ok && distinct.len() >= 2 {
                inst_groups.entry(pred_q).or_default().push(phi.value);
            }
        }
        // Joins of joins (no edge brings one query alone): the query is chosen by the merged
        // pointer's value, each query's hit marker a constant (its walk starts from one).
        let mut groups: Vec<(Option<Vec<Option<usize>>>, Vec<usize>, Vec<Value>)> = inst_groups
            .into_iter()
            .map(|(pq, vals)| {
                let qs: Vec<usize> = pq.iter().flatten().copied().collect::<BTreeSet<_>>().into_iter().collect();
                (Some(pq), qs, vals)
            })
            .collect();
        if groups.is_empty() {
            let mut by_set: BTreeMap<Vec<usize>, Vec<Value>> = BTreeMap::new();
            for phi in &blk.phis {
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                if let Some(qs) = sources(phi.value, &inst_owner, b, max_rpo)
                    && qs.len() >= 2
                    && qs.iter().all(|&q| surviving[q].inst_start.is_some() && surviving[q].tri_start.is_some())
                {
                    by_set.entry(qs.into_iter().collect()).or_default().push(phi.value);
                }
            }
            groups.extend(by_set.into_iter().map(|(qs, vals)| (None, qs, vals)));
        }
        if groups.is_empty() {
            continue;
        }

        for (pred_query, queries, inst_vals) in groups {
            let query_set: HashSet<usize> = queries.iter().copied().collect();

            // 2. Find matching `hit_tri` PHIs in `b` agreeing with `pred_query`.
            let mut tri_roots: HashSet<Value> = HashSet::new();
            for phi in &blk.phis {
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                let Some(pred_query) = &pred_query else {
                    if sources(phi.value, &tri_owner, b, max_rpo).is_some_and(|qs| !qs.is_empty() && qs.iter().all(|q| query_set.contains(q))) {
                        tri_roots.insert(phi.value);
                    }
                    continue;
                };
                let mut distinct = BTreeSet::new();
                let mut ok = true;
                for ((&pr, &arg), &expected) in
                    blk.preds.iter().zip(&phi.args).zip(pred_query)
                {
                    if ir.rpo[pr] == usize::MAX {
                        continue;
                    }
                    match (resolve_unique_query(arg, &tri_owner, b, max_rpo), expected) {
                        (Resolved::Query(q), Some(eq)) if q == eq => {
                            distinct.insert(q);
                        }
                        (Resolved::Zero, _) => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && distinct.len() >= 2 {
                    tri_roots.insert(phi.value);
                }
            }

            // 3. Find merged `tlas_shr8_lo` (or direct `tlas_lo`) PHIs in `b` covering >= 2 queries in `query_set`.
            let mut tlas_shr8_phis: Vec<Value> = Vec::new();
            let mut tlas_lo_phis: Vec<Value> = Vec::new();
            for phi in &blk.phis {
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                let mut shr_matched = HashSet::new();
                let mut lo_matched = HashSet::new();
                let Some(pred_query) = &pred_query else {
                    // By value: a join of the merged queries' structure bases only.
                    let live: Vec<Value> = blk.preds.iter().zip(&phi.args).filter(|(pr, _)| ir.rpo[**pr] != usize::MAX).map(|(_, &a)| a).collect();
                    for (owner, out) in [(&tlas_shr8_owner, &mut tlas_shr8_phis), (&tlas_lo_owner, &mut tlas_lo_phis)] {
                        let sets: Vec<HashSet<usize>> = live.iter().map(|&a| val_tlas_queries(a, owner, b, max_rpo)).collect();
                        let all: HashSet<usize> = sets.iter().flatten().copied().collect();
                        if all.len() >= 2 && all.is_subset(&query_set) && live.iter().zip(&sets).all(|(&a, s)| !s.is_empty() || ir.const_val(a) == Some(0) || before_walks(a)) {
                            out.push(phi.value);
                        }
                    }
                    continue;
                };
                for ((&pr, &arg), &expected) in
                    blk.preds.iter().zip(&phi.args).zip(pred_query)
                {
                    if ir.rpo[pr] == usize::MAX {
                        continue;
                    }
                    let Some(eq) = expected else { continue };
                    if val_tlas_queries(arg, &tlas_shr8_owner, b, max_rpo).contains(&eq) {
                        shr_matched.insert(eq);
                    }
                    if val_tlas_queries(arg, &tlas_lo_owner, b, max_rpo).contains(&eq) {
                        lo_matched.insert(eq);
                    }
                }
                if shr_matched.len() >= 2 && shr_matched.is_subset(&query_set) {
                    tlas_shr8_phis.push(phi.value);
                }
                if lo_matched.len() >= 2 && lo_matched.is_subset(&query_set) {
                    tlas_lo_phis.push(phi.value);
                }
            }

            // A structure base all the merged queries share (the same top level for each, so no
            // join of bases): the one value, made before the merge.
            let made_before = |v: Value| ir.def_inst.get(&v).map(|s| s.0).or_else(|| ir.def_phi.get(&v).map(|d| d.0)).is_some_and(|db| db != b && ir.dominates(db, b));
            for (owner, out) in [(&tlas_shr8_owner, &mut tlas_shr8_phis), (&tlas_lo_owner, &mut tlas_lo_phis)] {
                for (&v, qs) in owner {
                    if queries.iter().all(|q| qs.contains(q)) && made_before(v) && !out.contains(&v) {
                        out.push(v);
                    }
                }
            }

            // Expand `tlas_shr8_phis` forward to `v_lshlrev_b64(..., 8, ...)` / `s_lshl_b64(..., 8)`.
            let mut merged_tlas_lo_vals: HashSet<Value> = tlas_lo_phis.into_iter().collect();
            let mut shr_seen: HashSet<Value> = tlas_shr8_phis.iter().copied().collect();
            let mut shr_work: Vec<Value> = tlas_shr8_phis;
            while let Some(v) = shr_work.pop() {
                if let Some(uses) = ir.inst_uses.get(&v) {
                    for &u in uses {
                        if !ir.dominates(b, u.0)
                            || plan.skipped_blocks.contains(&u.0)
                            || plan.by_header.contains_key(&u.0)
                        {
                            continue;
                        }
                        let ui = ir.inst(u);
                        match (ui.name(), &ui.fields) {
                            ("v_mov_b32" | "s_mov_b32", _)
                                if ui.reads.iter().any(|&(r, rv)| rv == v && is_explicit_read(ui, r)) =>
                            {
                                if let Some(w) = primary_write(ui)
                                    && shr_seen.insert(w)
                                {
                                    shr_work.push(w);
                                }
                            }
                            (
                                "v_lshlrev_b64",
                                Fields::Valu(val),
                            ) if val.src.len() >= 2
                                && const_u32(&val.src[0]) == Some(8)
                                && read_op_word(ui, &val.src[1], 0) == Some(v) =>
                            {
                                if let Some(Operand::Vector { reg, .. }) = val.dst
                                    && let Some(w) = ui.write(Reg::V(reg))
                                {
                                    merged_tlas_lo_vals.insert(w);
                                }
                            }
                            (
                                "s_lshl_b64",
                                Fields::Sop {
                                    src,
                                    dst: Some(Operand::Scalar { code, .. }),
                                    ..
                                },
                            ) if src.len() >= 2
                                && const_u32(&src[1]) == Some(8)
                                && read_op_word(ui, &src[0], 0) == Some(v) =>
                            {
                                if let Some(w) = ui.write(Reg::S(*code)) {
                                    merged_tlas_lo_vals.insert(w);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(puses) = ir.phi_uses.get(&v) {
                    for &(pb, pi) in puses {
                        if ir.dominates(b, pb)
                            && !plan.skipped_blocks.contains(&pb)
                            && !plan.by_header.contains_key(&pb)
                        {
                            let pv = p.blocks[pb].phis[pi].value;
                            if shr_seen.insert(pv) {
                                shr_work.push(pv);
                            }
                        }
                    }
                }
            }
            // Expand `merged_tlas_lo_vals` through direct copies in dominated blocks.
            let mut lo_work: Vec<Value> = merged_tlas_lo_vals.iter().copied().collect();
            while let Some(v) = lo_work.pop() {
                if let Some(uses) = ir.inst_uses.get(&v) {
                    for &u in uses {
                        if !ir.dominates(b, u.0) {
                            continue;
                        }
                        let ui = ir.inst(u);
                        if matches!(ui.name(), "v_mov_b32" | "s_mov_b32")
                            && ui.reads.iter().any(|&(r, rv)| rv == v && is_explicit_read(ui, r))
                            && let Some(w) = primary_write(ui)
                            && merged_tlas_lo_vals.insert(w)
                        {
                            lo_work.push(w);
                        }
                    }
                }
            }
            if merged_tlas_lo_vals.is_empty() {
                if why {
                    eprintln!("HWRT-MERGE-NOTLAS B{b} queries={queries:?}: no merged structure base");
                }
                continue;
            }

            // 4. Match all post-merge attribute loads in blocks dominated by `b`!
            let post_sites: Vec<Site> = (0..p.blocks.len())
                .filter(|&sb| {
                    ir.dominates(b, sb)
                        && !plan.skipped_blocks.contains(&sb)
                        && !plan.by_header.contains_key(&sb)
                })
                .flat_map(|sb| (0..p.blocks[sb].insts.len()).map(move |si| (sb, si)))
                .filter(|s| !plan.dead_sites.contains_key(s) && !plan.attr_loads.contains_key(s))
                .collect();

            let inst_roots: HashSet<Value> = inst_vals.into_iter().collect();
            let merged_tlas = TlasInfo {
                kind: TlasKind::Table((0, 0)),
                tlas_lo_vals: merged_tlas_lo_vals,
                tlas_shr8_lo_vals: HashSet::new(),
            };
            let mut merged_attrs = Vec::new();
            let mut merged_dead = Vec::new();
            match find_attr_loads(
                ir,
                st,
                &post_sites,
                &merged_tlas,
                &inst_roots,
                &tri_roots,
                false,
                &mut merged_attrs,
                &mut merged_dead,
            ) {
                Ok(()) if !merged_attrs.is_empty() || !merged_dead.is_empty() => {
                    let midx = plan.merged_queries.len();
                    if why {
                        eprintln!(
                            "HWRT-MERGE M{midx}: block=B{b} queries={queries:?} attrs={} dead={}: {}",
                            merged_attrs.len(),
                            merged_dead.len(),
                            merged_attrs.iter().map(|(s, al)| format!("{:#x} {:?}", ir.inst(*s).machine.offset, al.kind)).chain(merged_dead.iter().map(|s| format!("{:#x} dropped", ir.inst(*s).machine.offset))).collect::<Vec<_>>().join(", "),
                        );
                    }
                    let by_value = pred_query.is_none().then(|| {
                        let markers = queries.iter().map(|&q| (q, hit_marker(surviving[q].inst_start.unwrap_or(0), q))).collect();
                        (inst_roots.iter().copied().min().unwrap(), markers)
                    });
                    plan.merged_queries.push(MergedQuery {
                        merge_block: b,
                        queries,
                        pred_query: pred_query.unwrap_or_default(),
                        by_value,
                    });
                    plan.merged_by_block.entry(b).or_default().push(midx);
                    for ds in merged_dead {
                        plan.dead_sites.insert(ds, 0);
                        plan.merged_sites.insert(ds);
                    }
                    for (site, mut al) in merged_attrs {
                        al.source = AttrSource::Merged(midx);
                        plan.attr_loads.insert(site, al);
                        plan.merged_sites.insert(site);
                    }
                }
                Ok(()) => {}
                Err(reason) => {
                    if why {
                        eprintln!("HWRT-MERGE-SKIP at B{b} queries={queries:?}: {reason}");
                    }
                }
            }
        }
    }    let mut seen = HashSet::new();
    plan.merge_heuristic.extend(merge_heuristic.into_inner().into_iter().filter(|(b, _)| seen.insert(*b)));
}

/// Builds the execution condition `(reach ∧ guard)` holding at `site`.
fn make_load_cond(st: &crate::structure::Structured, site: Site) -> Vec<(Bool, bool)> {
    let mut cond = Vec::with_capacity(2);
    let reach = st.reach[site.0];
    if reach != Bool::TRUE {
        cond.push((reach, true));
    }
    if let Some(g) = st.guards[site.0][site.1]
        && g != Bool::TRUE
        && g != reach
    {
        cond.push((g, true));
    }
    cond
}

/// If `v` is defined by a guarded VGPR instruction whose guard `def_g` can be
/// `false` when `load_cond` holds, returns `(Some(old_dst), new_can_reach)` where
/// `old_dst` is the pre-instruction VGPR value preserved for `!def_g` lanes and
/// `new_can_reach` is true iff `load_cond ∧ def_g` is satisfiable.
fn guarded_vgpr_split(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    v: Value,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> (Option<Value>, bool) {
    let Some(&def_site) = ir.def_inst.get(&v) else {
        return (None, true);
    };
    let Some(def_g) = st.guards[def_site.0][def_site.1] else {
        return (None, true);
    };
    let inst = ir.inst(def_site);
    let old = inst.writes.iter().find_map(|&(wreg, wval)| {
        if wval == v && matches!(wreg, Reg::V(_)) {
            inst.read(wreg)
        } else {
            None
        }
    });
    let Some(old_v) = old else {
        return (None, true);
    };
    let mut c_false = load_cond.to_vec();
    c_false.push((def_g, false));
    if !st.bools.meet_seen(&c_false, meets) {
        return (None, true);
    }
    let mut c_true = load_cond.to_vec();
    c_true.push((def_g, true));
    let new_can_reach = st.bools.meet_seen(&c_true, meets);
    (Some(old_v), new_can_reach)
}

/// Returns true if `start` matches a member of `set` directly or via `mov` /
/// BDD-reachable guarded old-dst VGPR forwarding.
fn in_set_guarded(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    set: &HashSet<Value>,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) || seen.len() > 24 {
            continue;
        }
        if set.contains(&cur) {
            return true;
        }
        let (old_v, new_ok) = guarded_vgpr_split(ir, st, cur, load_cond, meets);
        if let Some(ov) = old_v {
            work.push(ov);
        }
        if !new_ok {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&cur) {
            let inst = ir.inst(site);
            match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                    if let Some(s) = read_op(inst, &val.src[0]) {
                        work.push(s);
                    }
                }
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                    if let Some(s) = read_op(inst, &src[0]) {
                        work.push(s);
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn expand_ptr_vals(ir: &IrIndex<'_>, roots: &HashSet<Value>, allowed_blocks: &HashSet<usize>) -> HashSet<Value> {
    let mut set = roots.clone();
    let mut work: Vec<Value> = roots.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !allowed_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                // A copy only where `v` is the source operand: a `v_mov_b32` over the register
                // (its old value an implicit read, kept only in lanes outside EXEC) is a reset,
                // not a copy of the pointer (dakisback2 5485daf, GPL-3.0).
                if matches!(ui.name(), "v_mov_b32" | "s_mov_b32")
                    && ui.reads.iter().any(|&(reg, rv)| rv == v && is_explicit_read(ui, reg))
                    && let Some(w) = primary_write(ui)
                    && set.insert(w)
                {
                    work.push(w);
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if allowed_blocks.contains(&pb) {
                    let pv = ir.p.blocks[pb].phis[pi].value;
                    if set.insert(pv) {
                        work.push(pv);
                    }
                }
            }
        }
    }
    set
}

/// Matches `((ptr >> 3) << 6)` in either vector (`v_lshlrev_b64` + `v_lshrrev_b32`)
/// or scalar (`s_lshl_b64` + `s_lshr_b32`) form, stepping through BDD-reachable
/// guarded old-dst VGPR overwrites (e.g. disjoint `s_andn2` branches).
fn match_node_byte_offset(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    ptr_set: &HashSet<Value>,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 24 {
            continue;
        }
        let (old_v, new_ok) = guarded_vgpr_split(ir, st, v, load_cond, meets);
        if let Some(ov) = old_v {
            work.push(ov);
        }
        if !new_ok {
            continue;
        }
        let Some(&site) = ir.def_inst.get(&v) else {
            continue;
        };
        let inst = ir.inst(site);
        match (inst.name(), &inst.fields) {
            ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                if let Some(s) = read_op(inst, &val.src[0]) {
                    work.push(s);
                }
            }
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                if let Some(s) = read_op(inst, &src[0]) {
                    work.push(s);
                }
            }
            ("v_lshlrev_b64", Fields::Valu(val))
                if val.src.len() >= 2 && const_u32(&val.src[0]) == Some(6) =>
            {
                if let Some(src_lo0) = read_op_word(inst, &val.src[1], 0) {
                    let mut shr_seen = HashSet::new();
                    let mut shr_work = vec![src_lo0];
                    while let Some(src_lo) = shr_work.pop() {
                        if !shr_seen.insert(src_lo) || shr_seen.len() > 16 {
                            continue;
                        }
                        let (so, sn) = guarded_vgpr_split(ir, st, src_lo, load_cond, meets);
                        if let Some(ov) = so {
                            shr_work.push(ov);
                        }
                        if !sn {
                            continue;
                        }
                        if let Some(&shr_site) = ir.def_inst.get(&src_lo) {
                            let shr_inst = ir.inst(shr_site);
                            if shr_inst.name() == "v_mov_b32"
                                && let Fields::Valu(mv) = &shr_inst.fields
                                && mv.src.len() == 1
                                && let Some(ms) = read_op(shr_inst, &mv.src[0])
                            {
                                shr_work.push(ms);
                            } else if shr_inst.name() == "v_lshrrev_b32"
                                && let Fields::Valu(sv) = &shr_inst.fields
                                && sv.src.len() >= 2
                                && const_u32(&sv.src[0]) == Some(3)
                                && let Some(ptr) = read_op(shr_inst, &sv.src[1])
                                && in_set_guarded(ir, st, ptr, ptr_set, load_cond, meets)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            ("s_lshl_b64", Fields::Sop { src, .. })
                if src.len() >= 2 && const_u32(&src[1]) == Some(6) =>
            {
                if let Some(src_lo) = read_op_word(inst, &src[0], 0) {
                    let src_lo = ir.strip_mov(src_lo);
                    if let Some(&shr_site) = ir.def_inst.get(&src_lo) {
                        let shr_inst = ir.inst(shr_site);
                        if shr_inst.name() == "s_lshr_b32"
                            && let Fields::Sop { src: sv, .. } = &shr_inst.fields
                            && sv.len() >= 2
                            && const_u32(&sv[1]) == Some(3)
                            && let Some(ptr) = read_op(shr_inst, &sv[0])
                            && in_set_guarded(ir, st, ptr, ptr_set, load_cond, meets)
                        {
                            return true;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// One step of stripping a small constant byte offset (`< 256`) added via
/// `v_or_b32`, `s_or_b32`, `v_add_co_u32`, `v_add_nc_u32`, or `s_add_u32`.
fn peel_const_byte_offset_step(inst: &Inst) -> Option<(Value, u32)> {
    match (inst.name(), &inst.fields) {
        ("v_or_b32" | "v_add_co_u32" | "v_add_nc_u32", Fields::Valu(val)) if val.src.len() >= 2 => {
            if let Some(k) = const_u32(&val.src[0])
                && k < 256
                && let Some(r) = read_op(inst, &val.src[1])
            {
                return Some((r, k));
            }
            if let Some(k) = const_u32(&val.src[1])
                && k < 256
                && let Some(r) = read_op(inst, &val.src[0])
            {
                return Some((r, k));
            }
        }
        ("s_or_b32" | "s_add_u32", Fields::Sop { src, .. }) if src.len() >= 2 => {
            if let Some(k) = const_u32(&src[0])
                && k < 256
                && let Some(r) = read_op(inst, &src[1])
            {
                return Some((r, k));
            }
            if let Some(k) = const_u32(&src[1])
                && k < 256
                && let Some(r) = read_op(inst, &src[0])
            {
                return Some((r, k));
            }
        }
        _ => {}
    }
    None
}

/// Strips small constant byte offsets (`< 256`) added via `v_or_b32`, `s_or_b32`,
/// or `v_add_co_u32`/`v_add_nc_u32`/`s_add_u32`.
fn strip_const_byte_offset(ir: &IrIndex<'_>, mut v: Value, initial_off: i16) -> (Value, u32) {
    let mut off = initial_off.max(0) as u32;
    for _ in 0..4 {
        v = ir.strip_mov(v);
        let Some(&site) = ir.def_inst.get(&v) else {
            break;
        };
        if let Some((next, k)) = peel_const_byte_offset_step(ir.inst(site)) {
            off += k;
            v = next;
            continue;
        }
        break;
    }
    (v, off)
}

/// Matches a TLAS base value (possibly plus a small constant byte offset `< 256`),
/// stepping through `mov` and BDD-reachable guarded old-dst VGPR overwrites.
fn match_tlas_base_with_off(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    tlas_lo_vals: &HashSet<Value>,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> Option<u32> {
    let mut seen = HashSet::new();
    let mut work = vec![(start, 0u32)];
    while let Some((cur, off)) = work.pop() {
        if !seen.insert((cur, off)) || seen.len() > 24 {
            continue;
        }
        if tlas_lo_vals.contains(&cur) {
            return Some(off);
        }
        let (old_v, new_ok) = guarded_vgpr_split(ir, st, cur, load_cond, meets);
        if let Some(ov) = old_v {
            work.push((ov, off));
        }
        if !new_ok {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&cur) {
            let inst = ir.inst(site);
            if let Some((next, k)) = peel_const_byte_offset_step(inst) {
                work.push((next, off + k));
            } else if inst.name() == "v_mov_b32"
                && let Fields::Valu(val) = &inst.fields
                && val.src.len() == 1
                && let Some(s) = read_op(inst, &val.src[0])
            {
                work.push((s, off));
            } else if inst.name() == "s_mov_b32"
                && let Fields::Sop { src, .. } = &inst.fields
                && src.len() == 1
                && let Some(s) = read_op(inst, &src[0])
            {
                work.push((s, off));
            }
        }
    }
    None
}

/// Matches `addr = tlas_base + ((inst_ptr >> 3) << 6) + byte_off` (vector OR scalar),
/// tracing through PHI nodes inside `site_blocks` AND BDD-reachable guarded old-dst
/// VGPR overwrites (e.g. disjoint `s_andn2` branches).
#[allow(clippy::too_many_arguments)]
fn match_instance_addr(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    addr_lo: Value,
    _addr_hi: Value,
    inst_off: i16,
    tlas: &TlasInfo,
    inst_ptrs: &HashSet<Value>,
    site_blocks: &HashSet<usize>,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> Option<u32> {
    let off0 = inst_off.max(0) as u32;
    let mut seen = HashSet::new();
    let mut work = vec![(addr_lo, off0)];
    while let Some((cur, off)) = work.pop() {
        if !seen.insert((cur, off)) || seen.len() > 32 {
            continue;
        }
        let (old_v, new_ok) = guarded_vgpr_split(ir, st, cur, load_cond, meets);
        if let Some(ov) = old_v {
            work.push((ov, off));
        }
        if !new_ok {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&cur) {
            let inst = ir.inst(site);
            if let Some((next, k)) = peel_const_byte_offset_step(inst) {
                work.push((next, off + k));
            }
            match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                    if let Some(s) = read_op(inst, &val.src[0]) {
                        work.push((s, off));
                    }
                    continue;
                }
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                    if let Some(s) = read_op(inst, &src[0]) {
                        work.push((s, off));
                    }
                    continue;
                }
                _ => {}
            }
            let pair = match (inst.name(), &inst.fields) {
                ("v_add_co_u32" | "v_add_nc_u32", Fields::Valu(v)) if v.src.len() >= 2 => {
                    read_op(inst, &v.src[0]).zip(read_op(inst, &v.src[1]))
                }
                ("s_add_u32", Fields::Sop { src, .. }) if src.len() >= 2 => {
                    read_op(inst, &src[0]).zip(read_op(inst, &src[1]))
                }
                _ => None,
            };
            if let Some((a, b)) = pair {
                for (x, y) in [(a, b), (b, a)] {
                    if match_node_byte_offset(ir, st, x, inst_ptrs, load_cond, meets)
                        && let Some(extra) = match_tlas_base_with_off(
                            ir,
                            st,
                            y,
                            &tlas.tlas_lo_vals,
                            load_cond,
                            meets,
                        )
                    {
                        return Some(off + extra);
                    }
                }
            }
        } else if let Some(&(pb, pi)) = ir.def_phi.get(&cur)
            && site_blocks.contains(&pb)
        {
            for &arg in &ir.p.blocks[pb].phis[pi].args {
                work.push((arg, off));
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy)]
enum TriNodeOff {
    Fixed(u32),
    /// Dynamic `52 + 4 * subtri` (or `cndmask(52, 52 + 4*subtri, subtri < 2)`) for `PrimitiveIndex`.
    PrimIdDynamic,
    /// `(blas_base << 8) + off` (BLAS header word, e.g. `+60` quantization/rotation header).
    BlasHeader(u32),
    /// `(blas_base << 8) + ((tri_ptr >> 3) << 6) + (12 * vtx_idx)` (triangle vertex position),
    /// with `vtx_idx`.
    VertexDynamic(Value),
}

/// Matches `addr = (blas_base << 8) + ((tri_ptr >> 3) << 6) + off` (or `(blas_base << 8) + off`).
#[allow(clippy::too_many_arguments)]
fn match_blas_tri_addr(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    addr_lo: Value,
    _addr_hi: Value,
    inst_off: i16,
    blas_bases: &HashSet<Value>,
    tri_ptrs: &HashSet<Value>,
    load_cond: &[(Bool, bool)],
    meets: &mut crate::structure::Meets,
) -> Option<TriNodeOff> {
    if blas_bases.is_empty() {
        return None;
    }
    let is_blas_shl8 = |start: Value, meets: &mut crate::structure::Meets| -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(x) = work.pop() {
            if !seen.insert(x) || seen.len() > 16 {
                continue;
            }
            let (ov, new_ok) = guarded_vgpr_split(ir, st, x, load_cond, meets);
            if let Some(o) = ov {
                work.push(o);
            }
            if !new_ok {
                continue;
            }
            let Some(&s) = ir.def_inst.get(&x) else { continue };
            let si = ir.inst(s);
            if si.name() == "v_mov_b32"
                && let Fields::Valu(mv) = &si.fields
                && mv.src.len() == 1
                && let Some(ms) = read_op(si, &mv.src[0])
            {
                work.push(ms);
                continue;
            }
            if si.name() == "v_lshlrev_b64"
                && let Fields::Valu(sv) = &si.fields
                && sv.src.len() >= 2
                && const_u32(&sv.src[0]) == Some(8)
                && read_op_word(si, &sv.src[1], 0)
                    .is_some_and(|bv| in_set_guarded(ir, st, bv, blas_bases, load_cond, meets))
            {
                return true;
            }
        }
        false
    };

    let is_tri_node_base = |v: Value, meets: &mut crate::structure::Meets| -> bool {
        let v = ir.strip_mov(v);
        let Some(&s) = ir.def_inst.get(&v) else { return false };
        let si = ir.inst(s);
        if !matches!(si.name(), "v_add_co_u32" | "v_add_nc_u32") {
            return false;
        }
        let Fields::Valu(sv) = &si.fields else { return false };
        if sv.src.len() < 2 {
            return false;
        }
        let (Some(sa), Some(sb)) = (read_op(si, &sv.src[0]), read_op(si, &sv.src[1])) else {
            return false;
        };
        (is_blas_shl8(sa, meets) && match_node_byte_offset(ir, st, sb, tri_ptrs, load_cond, meets))
            || (is_blas_shl8(sb, meets) && match_node_byte_offset(ir, st, sa, tri_ptrs, load_cond, meets))
    };

    // `12 * vtx_idx`: `vtx_idx`.
    let mul12 = |v: Value| -> Option<Value> {
        let v = ir.strip_mov(v);
        let &s = ir.def_inst.get(&v)?;
        let si = ir.inst(s);
        let Fields::Valu(sv) = &si.fields else { return None };
        if !matches!(si.name(), "v_mul_u32_u24" | "v_mul_lo_u32") || sv.src.len() < 2 {
            return None;
        }
        match (const_u32(&sv.src[0]), const_u32(&sv.src[1])) {
            (Some(12), _) => read_op(si, &sv.src[1]),
            (_, Some(12)) => read_op(si, &sv.src[0]),
            _ => None,
        }
    };

    let mut seen = HashSet::new();
    let mut work = vec![(addr_lo, inst_off.max(0) as u32)];
    while let Some((base_lo, off)) = work.pop() {
        if !seen.insert((base_lo, off)) || seen.len() > 24 {
            continue;
        }
        let (ov, new_ok) = guarded_vgpr_split(ir, st, base_lo, load_cond, meets);
        if let Some(o) = ov {
            work.push((o, off));
        }
        if !new_ok {
            continue;
        }
        // Case 0: Direct BLAS header load `(blas_base << 8) + off` (e.g. offset 60).
        if is_blas_shl8(base_lo, meets) {
            return Some(TriNodeOff::BlasHeader(off));
        }

        let Some(&site) = ir.def_inst.get(&base_lo) else { continue };
        let inst = ir.inst(site);
        if let Some((next, k)) = peel_const_byte_offset_step(inst) {
            work.push((next, off + k));
        }
        if inst.name() == "v_mov_b32"
            && let Fields::Valu(val) = &inst.fields
            && val.src.len() == 1
            && let Some(s) = read_op(inst, &val.src[0])
        {
            work.push((s, off));
            continue;
        }
        if !matches!(inst.name(), "v_add_co_u32" | "v_add_nc_u32") {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else { continue };
        if v.src.len() < 2 {
            continue;
        }
        let (Some(a), Some(b)) = (read_op(inst, &v.src[0]), read_op(inst, &v.src[1])) else {
            continue;
        };

        // Case C: `v_add_co_u32(v_mul_u32_u24(12, vtx_idx), tri_node_base)` (triangle vertex fetch).
        if off == 0 {
            if let Some(idx) = mul12(a).filter(|_| is_tri_node_base(b, meets)) {
                return Some(TriNodeOff::VertexDynamic(idx));
            }
            if let Some(idx) = mul12(b).filter(|_| is_tri_node_base(a, meets)) {
                return Some(TriNodeOff::VertexDynamic(idx));
            }
        }

        for (x, y) in [(a, b), (b, a)] {
            if !is_blas_shl8(x, meets) {
                continue;
            }
            // Case A: `y` is directly `((tri_ptr >> 3) << 6)` -> fixed byte offset `off`!
            if match_node_byte_offset(ir, st, y, tri_ptrs, load_cond, meets) {
                return Some(TriNodeOff::Fixed(off));
            }
            // Case B: `y` is `v_add_co_u32(subtri_off, (tri_ptr >> 3) << 6)` where
            //         `subtri_off` is `v_cndmask(52, v_lshl_add_u32(subtri, 2, 52), ...)` or `v_lshl_add_u32(subtri, 2, 52)`!
            let y = ir.strip_mov(y);
            if let Some(&ys) = ir.def_inst.get(&y) {
                let yi = ir.inst(ys);
                if matches!(yi.name(), "v_add_co_u32" | "v_add_nc_u32")
                    && let Fields::Valu(yv) = &yi.fields
                    && yv.src.len() >= 2
                    && let (Some(ya), Some(yb)) = (read_op(yi, &yv.src[0]), read_op(yi, &yv.src[1]))
                {
                    for (p1, p2) in [(ya, yb), (yb, ya)] {
                        if match_node_byte_offset(ir, st, p1, tri_ptrs, load_cond, meets)
                            && is_prim_id_subtri_offset(ir, p2)
                        {
                            return Some(TriNodeOff::PrimIdDynamic);
                        }
                    }
                }
            }
        }
    }
    None
}

/// Checks if `v` is the primitive-index sub-triangle byte offset (`52 + 4 * (tri & 7)`
/// or `cndmask(52, 52 + 4 * subtri, 2 > subtri)`).
fn is_prim_id_subtri_offset(ir: &IrIndex<'_>, v: Value) -> bool {
    let v = ir.strip_mov(v);
    let Some(&s) = ir.def_inst.get(&v) else { return false };
    let inst = ir.inst(s);
    match (inst.name(), &inst.fields) {
        ("v_lshl_add_u32", Fields::Valu(val))
            if val.src.len() >= 3
                && const_u32(&val.src[1]) == Some(2)
                && const_u32(&val.src[2]) == Some(52) =>
        {
            true
        }
        ("v_cndmask_b32", Fields::Valu(val)) if val.src.len() >= 2 => {
            if const_u32(&val.src[0]) == Some(52)
                && let Some(r) = read_op(inst, &val.src[1])
            {
                return is_prim_id_subtri_offset(ir, r);
            }
            if const_u32(&val.src[1]) == Some(52)
                && let Some(r) = read_op(inst, &val.src[0])
            {
                return is_prim_id_subtri_offset(ir, r);
            }
            false
        }
        _ => false,
    }
}

/// Checks if `blas_base_val` explicitly flows into the address of any
/// `global_load_*` inside `allowed_blocks` that is NOT already in
/// `handled_loads` (e.g. vertex position or quantization scale fetch in
/// `CS_RaytraceVBuffer`).
fn blas_base_has_unhandled_load(
    ir: &IrIndex<'_>,
    start: Value,
    handled_loads: &HashSet<Site>,
    allowed_blocks: &HashSet<usize>,
) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !allowed_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                // Ignore implicit old-dst VGPR reads (register reuse under guard)!
                let explicitly_read = ui
                    .reads
                    .iter()
                    .any(|&(reg, rv)| rv == v && is_explicit_read(ui, reg));
                if !explicitly_read {
                    continue;
                }
                if ui.name().starts_with("global_load_") {
                    if !handled_loads.contains(&u) {
                        if crate::env_var("XUMA_HW_RT_WHY").ok().as_deref() == Some("2") {
                            eprintln!(
                                "  HWRT-WHY2 unhandled BLAS load at B{}:{} ({:#x}) {}",
                                u.0, u.1, ui.machine.offset, ui.name()
                            );
                        }
                        return true;
                    }
                    continue;
                }
                // Only propagate pointer taint through integer/address-calculation/copy ops
                // (never through floating-point math when a dead address register merges with
                // a float on a disjoint control-flow path!).
                let is_addr_op = matches!(
                    ui.name(),
                    "v_mov_b32"
                        | "v_cndmask_b32"
                        | "v_lshlrev_b64"
                        | "v_lshrrev_b64"
                        | "v_lshlrev_b32"
                        | "v_lshrrev_b32"
                        | "v_add_co_u32"
                        | "v_add_co_ci_u32"
                        | "v_add_nc_u32"
                        | "v_sub_co_u32"
                        | "v_sub_co_ci_u32"
                        | "v_sub_nc_u32"
                        | "v_add3_u32"
                        | "v_lshl_add_u32"
                        | "v_or_b32"
                        | "v_and_b32"
                        | "v_xor_b32"
                        | "v_and_or_b32"
                        | "v_or3_b32"
                        | "v_bfi_b32"
                        | "v_bfe_u32"
                );
                if !is_addr_op {
                    continue;
                }
                // Only propagate through vector data outputs (never scalar VCC/SCC carries!).
                for &(wreg, w) in &ui.writes {
                    if matches!(wreg, Reg::V(_)) {
                        work.push(w);
                    }
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if allowed_blocks.contains(&pb) && matches!(ir.p.blocks[pb].phis[pi].reg, Reg::V(_)) {
                    work.push(ir.p.blocks[pb].phis[pi].value);
                }
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// DXIL `RayQuery` Emission inside `Lower`
// ---------------------------------------------------------------------------

impl<'a> Lower<'a> {
    /// The node pointer the lift gives query `qidx` for a committed hit ([`hit_marker`], its one
    /// definition): a walk started from another walk's committed pointer (a chain) still tells a
    /// hit from every miss constant the chain began with, and a pointer merged from several walks
    /// tells which one hit. Its uses are equality tests against the start (or the chain's miss
    /// constant), triangle-type tests (C10, `observed_past`) and the merges' choice by value.
    fn hit_pointer(&mut self, block: usize, start: V, qidx: usize) -> V {
        let not7 = self.s.m.i32(!7);
        let k8 = self.s.m.i32(8);
        let k16 = self.s.m.i32(16);
        let tag = self.s.m.i32(marker_tag(qidx));
        let base = self.s.m.bin(block, Bin::And, start, not7);
        let flipped = self.s.m.bin(block, Bin::Xor, base, k8);
        let marked = self.s.m.bin(block, Bin::Or, flipped, k16);
        self.s.m.bin(block, Bin::Xor, marked, tag)
    }

    /// What a lifted query reads, computed at `self.cur` from the current values of its inputs:
    /// the top-level structure's handle (and, for a heap structure, whether the host has none
    /// for its address: entry 0), the ray, its t range, the instance mask. One definition for the
    /// lift ([`Self::emit_ray_query`]) and its parity check (`parity.rs`).
    pub(super) fn rq_inputs(&mut self, q: &Query) -> Result<RqInputs, Why> {
        let mut entry = None;
        let tlas_handle = match q.tlas {
            TlasSource::RootTable { tlas_slot, .. } => self.s.root_tlas_handle(tlas_slot),
            TlasSource::Heap { const_off, dynamic } => {
                let c = self.cur;
                let mut byte = self.s.m.i32(const_off);
                if let Some(dv) = dynamic {
                    let d = self.i32_of(dv)?;
                    byte = self.s.m.bin(c, Bin::Add, byte, d);
                }
                let k5 = self.s.m.i32(5);
                let idx = self.s.m.bin(c, Bin::LShr, byte, k5);
                // The heap descriptor holds the console structure's address; the host keeps it per
                // slot in `VIEW_ADDRESSES` and its top levels in the key table (`TLAS_KEYS`):
                // entry `j` of the heap's structure array (set 0 binding 7) is the host structure,
                // entry 0 the empty one (shader.rs `TLAS_KEYS`; vkback hwrt.rs).
                use super::super::shader::{SLOT_STRIDES, SLOT_STRIDES_COUNT, TLAS_KEYS, TLAS_PROBES, TLAS_TABLE_ENTRIES, VIEW_ADDRESSES};
                let h = self.s.root_srv_handle(SLOT_STRIDES);
                let i32t = self.s.t.i32;
                let last = self.s.m.i32(SLOT_STRIDES_COUNT - 1);
                let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[idx, last]);
                let three = self.s.m.i32(3);
                let at = self.s.m.bin(c, Bin::Shl, slot, three);
                let base = self.s.m.i32(VIEW_ADDRESSES);
                let at = self.s.m.bin(c, Bin::Add, at, base);
                let w = self.raw_dwords(h, at, 2);
                let (lo, hi) = (w[0], w[1]);
                // tlas_hash: ((lo >> 8) * 0x9E3779B1 ^ hi * 0x85EBCA6B) >> 20 & (N - 1), 0 -> 1.
                let k8 = self.s.m.i32(8);
                let a = self.s.m.bin(c, Bin::LShr, lo, k8);
                let m1 = self.s.m.i32(0x9E37_79B1);
                let a = self.s.m.bin(c, Bin::Mul, a, m1);
                let m2 = self.s.m.i32(0x85EB_CA6B);
                let b = self.s.m.bin(c, Bin::Mul, hi, m2);
                let hv = self.s.m.bin(c, Bin::Xor, a, b);
                let k20 = self.s.m.i32(20);
                let hv = self.s.m.bin(c, Bin::LShr, hv, k20);
                let mask = self.s.m.i32(TLAS_TABLE_ENTRIES - 1);
                let first = self.s.m.bin(c, Bin::And, hv, mask);
                let zero = self.s.m.i32(0);
                let one = self.s.m.i32(1);
                let is0 = self.s.m.cmp(c, pred::EQ, first, zero);
                let first = self.s.m.select(c, is0, one, first);
                // The probes, last to first, so the first match wins; none: entry 0.
                let keys = self.s.m.i32(TLAS_KEYS);
                let mut pick = zero;
                for k in (0..TLAS_PROBES).rev() {
                    let kk = self.s.m.i32(k);
                    let e = self.s.m.bin(c, Bin::Add, first, kk);
                    let e = self.s.m.bin(c, Bin::And, e, mask);
                    let e0 = self.s.m.cmp(c, pred::EQ, e, zero);
                    let e = self.s.m.select(c, e0, one, e);
                    let off = self.s.m.bin(c, Bin::Shl, e, three);
                    let off = self.s.m.bin(c, Bin::Add, off, keys);
                    let kw = self.raw_dwords(h, off, 2);
                    let el = self.s.m.cmp(c, pred::EQ, kw[0], lo);
                    let eh = self.s.m.cmp(c, pred::EQ, kw[1], hi);
                    let hit = self.s.m.bin(c, Bin::And, el, eh);
                    pick = self.s.m.select(c, hit, e, pick);
                }
                // An address of 0 (no structure in that slot): entry 0, the empty top level.
                let lz = self.s.m.cmp(c, pred::EQ, lo, zero);
                let hz = self.s.m.cmp(c, pred::EQ, hi, zero);
                let null = self.s.m.bin(c, Bin::And, lz, hz);
                let pick = self.s.m.select(c, null, zero, pick);
                // DXIL ResourceKind::RTAccelerationStructure = 16, props1 = 0.
                entry = Some(pick);
                self.s.heap_handle(c, pick, false, false, (16, 0))
            }
        };

        // 3. Read ray parameters at `self.cur` (inside `header_block`).
        let z = self.s.m.i32(0);
        let mut origin = [z; 3];
        let mut dir = [z; 3];
        for c in 0..3 {
            let ov = self.i32_of(q.origin_vals[c])?;
            let dv = self.i32_of(q.dir_vals[c])?;
            origin[c] = self.as_float(ov);
            dir[c] = self.as_float(dv);
        }
        let tmax_i32 = self.i32_of(q.tmax_val)?;
        let tmax = self.as_float(tmax_i32);
        let tmin = match q.tmin {
            TMin::Zero => self.s.m.f32(0.0f32.to_bits()),
            TMin::Const(k) => self.s.m.f32(k),
            TMin::Value(v) => {
                let tv = self.i32_of(v)?;
                self.as_float(tv)
            }
        };
        let entry_blk = self.cur;
        let instance_mask = match q.instance_mask {
            InstanceMask::Const(m) => self.s.m.i32(u32::from(m)),
            InstanceMask::Value(v) => {
                let mv = self.i32_of(v)?;
                let kff = self.s.m.i32(0xFF);
                self.s.m.bin(entry_blk, Bin::And, mv, kff)
            }
            InstanceMask::ValueShr24(v) => {
                let mv = self.i32_of(v)?;
                let k24 = self.s.m.i32(24);
                self.s.m.bin(entry_blk, Bin::LShr, mv, k24)
            }
        };
        Ok(RqInputs { tlas: tlas_handle, entry, origin, dir, tmin, tmax, tmax_i32, instance_mask })
    }

    /// Emits DXIL `RayQuery` code for the lifted query whose header is `header_block`.
    pub(super) fn emit_ray_query(&mut self, header_block: usize) -> Result<(), Stop> {
        let qidx = self.rq.by_header[&header_block];
        let q = self.rq.query_list[qidx].clone();
        let offset = self.x.p.blocks[header_block].offset;
        let fail = |w: Why| Stop::Fail(crate::ShaderError::Unsupported { offset, what: w });

        // 1. Bind `header_block`'s entry-only PHIs (only from predecessors outside `q.loop_blocks`).
        //    When there is only 1 entry pred, resolve directly from `self.vals` (no single-pred PHI);
        //    when there are >= 2 entry preds, create a DXIL PHI whose back-edge is skipped in `fill_phis`.
        let p = self.x.p;
        if q.entry_preds.len() == 1 {
            let ep = q.entry_preds[0];
            let ep_idx = p.blocks[header_block]
                .preds
                .iter()
                .position(|&x| x == ep)
                .unwrap();
            for phi in &p.blocks[header_block].phis {
                if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    continue;
                }
                let arg = phi.args[ep_idx];
                let val = match self.get(arg) {
                    Ok(v) => v,
                    Err(w) => Val::Missing(w),
                };
                self.vals.insert(phi.value, val);
            }
        } else {
            for (pi, phi) in p.blocks[header_block].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, header_block, pi));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, header_block, pi));
                        Val::I32(v)
                    }
                };
                self.vals.insert(phi.value, val);
            }
        }

        // 2. Allocate `RayQuery` handle in entry block (dominates all post-loop uses!)
        //    and obtain the TLAS SRV handle (either root TLAS SRV or `ResourceDescriptorHeap`).
        let rq = self.s.allocate_ray_query(self.s.entry, q.const_ray_flags);
        self.rq_handles.insert(qidx, rq);
        let RqInputs { tlas: tlas_handle, origin, dir, tmin, tmax, tmax_i32, instance_mask, .. } = self.rq_inputs(&q).map_err(fail)?;
        let entry_blk = self.cur;
        // Read initial values of user callback accumulators (if any).
        let mut acc_inits = Vec::with_capacity(q.accumulators.len());
        for (ai, acc) in q.accumulators.iter().enumerate() {
            let iv = self.i32_of(acc.header_phi).map_err(|w| {
                if why_enabled() {
                    eprintln!("  HWRT-EMIT-ERR Q{qidx} at {offset:#x}: acc[{ai}].header_phi {:?}: {w}", acc.header_phi);
                }
                fail(w)
            })?;
            acc_inits.push(iv);
        }

        // The committed node pointers' start values, read here before the callback's lowering
        // binds the walk's in-loop values (step 6 gives `hit ? ((start & !7) ^ 8) | 16 : start`, C10).
        let mut starts: HashMap<Value, V> = HashMap::new();
        for &(_, kind, init) in &q.live_outs {
            if let (LiveOutKind::CommittedHitSentinel, Some(hp)) = (kind, init)
                && let Ok(v) = self.i32_of(hp)
            {
                starts.insert(hp, v);
            }
        }

        // Spill registers' values from before the walk ([`LiveOutKind::SpillEntry`]).
        let mut spill_vals: HashMap<Value, V> = HashMap::new();
        for &(val, kind, _) in &q.live_outs {
            if let LiveOutKind::SpillEntry(e) = kind {
                spill_vals.insert(val, self.i32_of(e).map_err(fail)?);
            }
        }

        // 3b. Optional per-lane active-mask guard (Template B wave-shared loops:
        //     skip `TraceRayInline` + `Proceed` for lanes whose bit in `s_active` is 0,
        //     preserving their pre-loop initial values in `merge_blk`!).
        let zero = self.s.m.i32(0);
        let active_guard = if let Some(mask_v) = q.active_mask
            && let Some(&b_node) = self.x.st.masks.get(&mask_v)
            && self.x.st.bools.meet_seen(
                &[(self.x.st.reach[header_block], true), (b_node, false)],
                &mut crate::structure::Meets::default(),
            )
        {
            let active_cond = self.boolean(b_node, entry_blk).map_err(fail)?;
            // Capture pre-loop initial values for all live-outs before branching!
            let mut live_inits = Vec::with_capacity(q.live_outs.len());
            for &(val, kind, init_phi) in &q.live_outs {
                let iv = match kind {
                    LiveOutKind::IterOverflowZero | LiveOutKind::DeadZero => zero,
                    LiveOutKind::Accumulator(ai) => acc_inits[ai],
                    LiveOutKind::CommittedRayT => tmax_i32,
                    LiveOutKind::SpillEntry(_) => spill_vals[&val],
                    _ => init_phi
                        .and_then(|hp| self.i32_of(hp).ok())
                        .unwrap_or(zero),
                };
                live_inits.push(iv);
            }
            let trace_blk = self.s.m.new_block();
            let merge_blk = self.s.m.new_block();
            self.s
                .m
                .terminate(entry_blk, Term::CondBr(active_cond, trace_blk, merge_blk));
            self.cur = trace_blk;
            Some((trace_blk, merge_blk, live_inits))
        } else {
            None
        };

        let trace_c = self.cur;

        // 4. Emit `dx.op.rayQuery_TraceRayInline`!
        let dyn_flags = match q.dyn_ray_flags {
            Some(df) => self.i32_of(df).map_err(fail)?,
            None => self.s.m.i32(0),
        };
        self.s.ray_query_trace_inline(
            trace_c,
            rq,
            tlas_handle,
            dyn_flags,
            instance_mask,
            origin,
            tmin,
            dir,
            tmax,
        );

        // 5. The `while (rayQuery_Proceed(rq))` loop, with the candidate callback if any.
        let (done_blk, acc_phis) = self.rq_proceed(&q, qidx, header_block, rq, trace_c, &acc_inits)?;
        let i32t = self.s.t.i32;

        // 6. Materialize all live-out committed values in `done_blk`!
        self.cur = done_blk;
        let mut cached_t: Option<V> = None;
        let mut cached_sent: Option<V> = None;
        let mut cached_u: Option<V> = None;
        let mut cached_v: Option<V> = None;
        let mut cached_ff: Option<V> = None;

        let mut rq_live_vals = Vec::with_capacity(q.live_outs.len());
        for &(val, kind, init_phi) in &q.live_outs {
            let v = match kind {
                LiveOutKind::CommittedRayT => *cached_t.get_or_insert_with(|| {
                    let f = self.s.ray_query_state_f32(done_blk, rq, rq_op::COMMITTED_RAY_T);
                    self.as_int(f)
                }),
                // `hit ? ((miss & !7) ^ 8) | 16 : miss`, `miss` the walk's starting value: what the analysis
                // proved its uses read (the hit status, by equality with `miss`; step 12).
                LiveOutKind::CommittedHitSentinel => {
                    let hit = *cached_sent.get_or_insert_with(|| {
                        let st_i = self.s.ray_query_state_i32(done_blk, rq, rq_op::COMMITTED_STATUS);
                        let k1 = self.s.m.i32(1);
                        self.s.m.cmp(done_blk, pred::EQ, st_i, k1)
                    });
                    let miss = init_phi.and_then(|hp| starts.get(&hp).copied()).ok_or_else(|| fail("committed node pointer without its starting value"))?;

                    let other = self.hit_pointer(done_blk, miss, qidx);
                    self.s.m.select(done_blk, hit, other, miss)
                }
                LiveOutKind::CommittedBaryU => *cached_u.get_or_insert_with(|| {
                    let f = self.s.ray_query_state_vec_f32(
                        done_blk,
                        rq,
                        rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                        0,
                    );
                    self.as_int(f)
                }),
                LiveOutKind::CommittedBaryV => *cached_v.get_or_insert_with(|| {
                    let f = self.s.ray_query_state_vec_f32(
                        done_blk,
                        rq,
                        rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                        1,
                    );
                    self.as_int(f)
                }),
                LiveOutKind::CommittedFrontFace => *cached_ff.get_or_insert_with(|| {
                    let ff = self.s.ray_query_state_i1(
                        done_blk,
                        rq,
                        rq_op::COMMITTED_TRIANGLE_FRONT_FACE,
                    );
                    let k_fe = self.s.m.i32(0xfe);
                    let k_ff = self.s.m.i32(0xff);
                    self.s.m.select(done_blk, ff, k_fe, k_ff)
                }),
                LiveOutKind::IterOverflowZero | LiveOutKind::DeadZero => zero,
                LiveOutKind::Accumulator(idx) => acc_phis[idx],
                LiveOutKind::SpillEntry(_) => spill_vals[&val],
            };
            rq_live_vals.push(v);
        }

        // If `active_guard` wrapped the query, merge `done_blk` with `entry_blk` in `merge_blk`!
        let final_blk = if let Some((_, merge_blk, live_inits)) = active_guard {
            self.s.m.terminate(done_blk, Term::Br(merge_blk));
            self.cur = merge_blk;
            for ((&(val, kind, _), &rq_v), &init_v) in
                q.live_outs.iter().zip(&rq_live_vals).zip(&live_inits)
            {
                let merged = if matches!(kind, LiveOutKind::IterOverflowZero | LiveOutKind::DeadZero) {
                    zero
                } else {
                    let phi = self.s.m.phi(merge_blk, i32t);
                    self.s
                        .m
                        .set_phi(phi, vec![(rq_v, done_blk), (init_v, entry_blk)]);
                    phi
                };
                self.vals.insert(val, Val::I32(merged));
            }
            merge_blk
        } else {
            for (&(val, _, _), &rq_v) in q.live_outs.iter().zip(&rq_live_vals) {
                self.vals.insert(val, Val::I32(rq_v));
            }
            done_blk
        };

        // 7. Connect `final_blk` directly to `q.exit`, masquerading as `q.latch` for `q.exit`'s PHIs!
        self.tail[q.latch] = Some(final_blk);
        if self.rpo[q.exit] > self.rpo[q.latch] {
            self.enter_loop(q.latch, q.exit, final_blk);
        }
        let exit_dxil = self.block[q.exit].expect("reachable exit");
        self.s.m.terminate(final_blk, Term::Br(exit_dxil));
        Ok(())
    }

    /// The `while (rayQuery_Proceed(rq))` loop after `trace_c` (which traced `rq`), the
    /// candidate callback lowered inside it (the walk's own code, bound to the candidate's
    /// state); the block after it and the accumulators' values there. One definition for the
    /// lift ([`Self::emit_ray_query`]) and its parity check (`rt_parity.rs`).
    pub(super) fn rq_proceed(&mut self, q: &Query, qidx: usize, header_block: usize, rq: V, trace_c: usize, acc_inits: &[V]) -> Result<(usize, Vec<V>), Stop> {
        let offset = self.x.p.blocks[header_block].offset;
        let fail = |w: Why| Stop::Fail(crate::ShaderError::Unsupported { offset, what: w });
        let p = self.x.p;
        let zero = self.s.m.i32(0);
        let proceed_hdr = self.s.m.new_block();
        let done_blk = self.s.m.new_block();
        self.s.m.terminate(trace_c, Term::Br(proceed_hdr));

        // Create `proceed_hdr` PHIs for user callback accumulators.
        let i32t = self.s.t.i32;
        let mut acc_phis = Vec::with_capacity(q.accumulators.len());
        for _ in &q.accumulators {
            acc_phis.push(self.s.m.phi(proceed_hdr, i32t));
        }

        let has_more = self.s.ray_query_proceed(proceed_hdr, rq);

        if let Some(cb) = &q.callback {
            let cb_check = self.s.m.new_block();
            let cb_body = self.s.m.new_block();
            let cb_latch = self.s.m.new_block();
            self.s
                .m
                .terminate(proceed_hdr, Term::CondBr(has_more, cb_check, done_blk));

            // Guard: only run triangle candidate callback if `CandidateType(rq) == 0` (non-opaque triangle).
            let ctype = self.s.ray_query_state_i32(cb_check, rq, rq_op::CANDIDATE_TYPE);
            let k0 = self.s.m.i32(0);
            let is_tri = self.s.m.cmp(cb_check, pred::EQ, ctype, k0);
            self.s
                .m
                .terminate(cb_check, Term::CondBr(is_tri, cb_body, cb_latch));

            // Inside `cb_body`: bind candidate inputs, committed-so-far inputs,
            // accumulator PHIs, and prebound pre-callback lane bits!
            self.cur = cb_body;
            let cand_t_f = self
                .s
                .ray_query_state_f32(cb_body, rq, rq_op::CANDIDATE_TRIANGLE_RAY_T);
            let cand_t_i = self.as_int(cand_t_f);
            self.vals.insert(cb.cand_t, Val::I32(cand_t_i));

            let cand_ff_b =
                self.s
                    .ray_query_state_i1(cb_body, rq, rq_op::CANDIDATE_TRIANGLE_FRONT_FACE);
            let k_fe = self.s.m.i32(0xfe);
            let k_ff = self.s.m.i32(0xff);
            let cand_ff_i = self.s.m.select(cb_body, cand_ff_b, k_fe, k_ff);
            if let Some(ff_v) = cb.cand_ff {
                self.vals.insert(ff_v, Val::I32(cand_ff_i));
            }
            if let Some(inv_v) = cb.cand_inv_d {
                // `inv_d > 0` iff front-face (with `v_flags = 0`, so `ccw = 0`),
                // making inline front-face calculations evaluate identically!
                let pos1 = self.s.m.i32(1.0f32.to_bits());
                let neg1 = self.s.m.i32((-1.0f32).to_bits());
                let synth_inv_d = self.s.m.select(cb_body, cand_ff_b, pos1, neg1);
                self.vals.insert(inv_v, Val::I32(synth_inv_d));
            }
            if let Some(u_v) = cb.cand_u {
                let u_f = self.s.ray_query_state_vec_f32(
                    cb_body,
                    rq,
                    rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS,
                    0,
                );
                let u_i = self.as_int(u_f);
                self.vals.insert(u_v, Val::I32(u_i));
            }
            if let Some(v_v) = cb.cand_v {
                let v_f = self.s.ray_query_state_vec_f32(
                    cb_body,
                    rq,
                    rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS,
                    1,
                );
                let v_i = self.as_int(v_f);
                self.vals.insert(v_v, Val::I32(v_i));
            }
            let k8 = self.s.m.i32(8);
            for &ct_v in &cb.cand_tris {
                self.vals.insert(ct_v, Val::I32(k8));
            }
            for &ci_v in &cb.cand_insts {
                self.vals.insert(ci_v, Val::I32(k8));
            }
            for &cf_v in &cb.cand_flags {
                self.vals.insert(cf_v, Val::I32(zero));
            }
            // Bind committed-so-far values in case the callback reads them.
            let old_t_f = self.s.ray_query_state_f32(cb_body, rq, rq_op::COMMITTED_RAY_T);
            let old_t_i = self.as_int(old_t_f);
            self.vals.insert(cb.committed_t_old, Val::I32(old_t_i));
            if cb.committed_tri_old.is_some() || cb.committed_inst_old.is_some() {
                let st_i = self
                    .s
                    .ray_query_state_i32(cb_body, rq, rq_op::COMMITTED_STATUS);
                let k1 = self.s.m.i32(1);
                let is_hit = self.s.m.cmp(cb_body, pred::EQ, st_i, k1);
                // `hit ? ((miss & !7) ^ 8) | 16 : miss`: what the analysis proved the callback reads of it.
                for (old, miss) in [(cb.committed_tri_old, cb.committed_tri_miss), (cb.committed_inst_old, cb.committed_inst_miss)] {
                    if let Some(v) = old {
                        let miss = miss.ok_or_else(|| fail("committed node pointer so far without its starting value"))?;
                        let m = self.i32_of(miss).map_err(fail)?;
                        let other = self.hit_pointer(cb_body, m, qidx);
                        let sent = self.s.m.select(cb_body, is_hit, other, m);
                        self.vals.insert(v, Val::I32(sent));
                    }
                }
            }
            if let Some(v) = cb.committed_u_old {
                let u_f = self.s.ray_query_state_vec_f32(
                    cb_body,
                    rq,
                    rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                    0,
                );
                let u_i = self.as_int(u_f);
                self.vals.insert(v, Val::I32(u_i));
            }
            if let Some(v) = cb.committed_v_old {
                let v_f = self.s.ray_query_state_vec_f32(
                    cb_body,
                    rq,
                    rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                    1,
                );
                let v_i = self.as_int(v_f);
                self.vals.insert(v, Val::I32(v_i));
            }
            if let Some(v) = cb.committed_ff_old {
                let ff_b =
                    self.s
                        .ray_query_state_i1(cb_body, rq, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
                let ff_i = self.s.m.select(cb_body, ff_b, k_fe, k_ff);
                self.vals.insert(v, Val::I32(ff_i));
            }
            // Bind read-only in-loop PHIs/copies (e.g. Template B `inner_header` PHIs)
            // first so accumulator & candidate bindings below take precedence if any overlap!
            for &(rv, src_v) in &cb.forwarded_in_loop_vals {
                if !self.vals.contains_key(&rv)
                    && let Ok(v) = self.get(src_v)
                {
                    self.vals.insert(rv, v);
                }
            }
            // Bind accumulator header PHIs (and any in-loop copies/PHIs) to `proceed_hdr` PHIs.
            for (acc, &ap) in q.accumulators.iter().zip(&acc_phis) {
                self.vals.insert(acc.header_phi, Val::I32(ap));
                for &v in &acc.in_loop_vals {
                    self.vals.insert(v, Val::I32(ap));
                }
            }
            // Prebind outer lane-mask atoms and mask PHIs so guards/branches/masks inside callback work cleanly.
            for &(lv, kind) in &cb.prebound_lanes {
                let bit = match kind {
                    PreboundLane::Const(truth) => self.s.m.bool(truth),
                    PreboundLane::CandFrontFace => cand_ff_b,
                };
                self.lane_bits.insert(lv, bit);
            }
            for &pid in &cb.prebound_mask_phis {
                self.mask_phis.insert(pid, self.s.m.bool(true));
            }
            for &old_v in &cb.dead_old_dsts {
                self.vals.entry(old_v).or_insert(Val::I32(zero));
            }

            // Lower the callback instructions!
            let cb_end_dxil = match &cb.kind {
                CallbackKind::Inline { block, start, end } => {
                    self.cur_ir = *block;
                    for i in *start..*end {
                        self.inst(*block, i)?;
                    }
                    self.cur
                }
                CallbackKind::Blocks { blocks, merge_block } => {
                    // Allocate DXIL blocks for the callback blocks & redirect `merge_block`
                    // temporarily to `cb_commit_blk` so callback branches into `merge_block`
                    // land at our commit check!
                    let cb_commit_blk = self.s.m.new_block();
                    let saved_merge = self.block[*merge_block];
                    self.block[*merge_block] = Some(cb_commit_blk);

                    // Pre-create loop counters for any inner waterfall loops inside callback!
                    let cb_set: HashSet<usize> = blocks.iter().copied().collect();
                    for &b in blocks {
                        let is_hdr = p.blocks[b]
                            .preds
                            .iter()
                            .any(|&pr| cb_set.contains(&pr) && self.rpo[b] <= self.rpo[pr]);
                        if is_hdr {
                            let blk = self.block[b].expect("reachable");
                            let phi = self.s.m.phi(blk, self.s.t.i32);
                            self.counters.insert(b, (phi, Vec::new()));
                        }
                    }

                    let cb_entry_dxil = self.block[blocks[0]].expect("reachable");
                    self.enter_loop(header_block, blocks[0], cb_body);
                    self.s.m.terminate(cb_body, Term::Br(cb_entry_dxil));

                    for &b in blocks {
                        self.cur = self.block[b].expect("reachable");
                        self.cur_ir = b;
                        for (pi, phi) in p.blocks[b].phis.iter().enumerate() {
                            let val = match phi.reg {
                                Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                                _ if self.bad.contains_key(&phi.value) => {
                                    Val::Missing(self.bad[&phi.value])
                                }
                                Reg::Scc => {
                                    let v = self.s.m.phi(self.cur, self.s.t.i1);
                                    self.data_phis.push((v, b, pi));
                                    Val::Bit(v)
                                }
                                _ => {
                                    let v = self.s.m.phi(self.cur, self.s.t.i32);
                                    self.data_phis.push((v, b, pi));
                                    Val::I32(v)
                                }
                            };
                            self.vals.insert(phi.value, val);
                        }
                        let mut i = 0;
                        while i < p.blocks[b].insts.len() {
                            self.inst(b, i)?;
                            if let Some(end) =
                                self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end)
                            {
                                for j in i + 1..end {
                                    self.section_inst(b, j, i);
                                }
                                i = end;
                                continue;
                            }
                            i += 1;
                        }
                        // (as `run`: the tail, then the exit)
                        self.tail[b] = Some(self.cur);
                        self.exit(b)?;
                    }

                    // Restore `self.block[*merge_block]` (unused since `merge_block` is skipped).
                    self.block[*merge_block] = saved_merge;
                    cb_commit_blk
                }
            };

            // Emit commit / abort decision at `cb_end_dxil`!
            self.cur = cb_end_dxil;
            let mut acc_nexts = Vec::with_capacity(q.accumulators.len());
            for (ai, acc) in q.accumulators.iter().enumerate() {
                let nv = self.i32_of(acc.next_val).map_err(|w| {
                    if why_enabled() {
                        eprintln!("  HWRT-EMIT-ERR Q{qidx} at {offset:#x}: acc[{ai}].next_val {:?}: {w}", acc.next_val);
                    }
                    fail(w)
                })?;
                acc_nexts.push(nv);
            }

            let commit_cond = match cb.commit_decision {
                CommitDecision::Always => Some(self.s.m.bool(true)),
                CommitDecision::Never => None,
                CommitDecision::Mask { mask_val, invert } => {
                    let &b_node = self
                        .x
                        .st
                        .masks
                        .get(&mask_val)
                        .ok_or_else(|| fail("callback commit mask not tracked"))?;
                    let mut cond = self.boolean(b_node, cb_end_dxil).map_err(fail)?;
                    if invert {
                        let t = self.s.m.bool(true);
                        cond = self.s.m.bin(cb_end_dxil, Bin::Xor, cond, t);
                    }
                    Some(cond)
                }
            };

            if let Some(cond) = commit_cond {
                let do_commit = self.s.m.new_block();
                self.s
                    .m
                    .terminate(cb_end_dxil, Term::CondBr(cond, do_commit, cb_latch));
                self.s.ray_query_commit_non_opaque(do_commit, rq);
                if cb.abort_on_commit {
                    self.s.ray_query_abort(do_commit, rq);
                }
                self.s.m.terminate(do_commit, Term::Br(cb_latch));
                // Merge accumulator values at `cb_latch` from `cb_check` (non-tri), `cb_end_dxil`, `do_commit`.
                for ((acc_phi, &init), &next_v) in
                    acc_phis.iter().zip(acc_inits).zip(&acc_nexts)
                {
                    let latch_phi = self.s.m.phi(cb_latch, i32t);
                    self.s.m.set_phi(
                        latch_phi,
                        vec![
                            (*acc_phi, cb_check),
                            (next_v, cb_end_dxil),
                            (next_v, do_commit),
                        ],
                    );
                    self.s
                        .m
                        .set_phi(*acc_phi, vec![(init, trace_c), (latch_phi, cb_latch)]);
                }
            } else {
                self.s.m.terminate(cb_end_dxil, Term::Br(cb_latch));
                for ((acc_phi, &init), &next_v) in
                    acc_phis.iter().zip(acc_inits).zip(&acc_nexts)
                {
                    let latch_phi = self.s.m.phi(cb_latch, i32t);
                    self.s
                        .m
                        .set_phi(latch_phi, vec![(*acc_phi, cb_check), (next_v, cb_end_dxil)]);
                    self.s
                        .m
                        .set_phi(*acc_phi, vec![(init, trace_c), (latch_phi, cb_latch)]);
                }
            }
            self.s.m.terminate(cb_latch, Term::Br(proceed_hdr));
        } else {
            // Opaque-only: trivial `while (rayQuery_Proceed(rq)) {}` loop.
            self.s
                .m
                .terminate(proceed_hdr, Term::CondBr(has_more, proceed_hdr, done_blk));
        }

        Ok((done_blk, acc_phis))
    }

    /// Emits DXIL `RayQuery` state getter(s) for `kind` on `rq` in `self.cur`,
    /// returning the 1, 3, or 4 `i32` words to store into `dst..dst+N`.
    pub(super) fn emit_rq_attr_words(&mut self, rq: V, candidate: bool, kind: AttrKind) -> Vec<V> {
        let c = self.cur;
        match kind {
            AttrKind::InstanceId => {
                let op = if candidate {
                    rq_op::CANDIDATE_INSTANCE_ID
                } else {
                    rq_op::COMMITTED_INSTANCE_ID
                };
                vec![self.s.ray_query_state_i32(c, rq, op)]
            }
            AttrKind::InstanceContribution => {
                let op = if candidate {
                    rq_op::CANDIDATE_INSTANCE_CONTRIBUTION
                } else {
                    rq_op::COMMITTED_INSTANCE_CONTRIBUTION
                };
                vec![self.s.ray_query_state_i32(c, rq, op)]
            }
            AttrKind::InstanceIndex => {
                let op = if candidate {
                    rq_op::CANDIDATE_INSTANCE_INDEX
                } else {
                    rq_op::COMMITTED_INSTANCE_INDEX
                };
                vec![self.s.ray_query_state_i32(c, rq, op)]
            }
            AttrKind::GeometryIndexShl8 => {
                let op = if candidate {
                    rq_op::CANDIDATE_GEOMETRY_INDEX
                } else {
                    rq_op::COMMITTED_GEOMETRY_INDEX
                };
                let g = self.s.ray_query_state_i32(c, rq, op);
                let k8 = self.s.m.i32(8);
                vec![self.s.m.bin(c, Bin::Shl, g, k8)]
            }
            AttrKind::PrimitiveIndex => {
                let op = if candidate {
                    rq_op::CANDIDATE_PRIMITIVE_INDEX
                } else {
                    rq_op::COMMITTED_PRIMITIVE_INDEX
                };
                vec![self.s.ray_query_state_i32(c, rq, op)]
            }
            // The structure's own vertex (position fetch); the header says "not quantised": the
            // positions are the structure's, in object space (C10, rq_vertices.rs).
            AttrKind::TriVertex(k) => {
                let w = self.s.ray_query_triangle_positions(c, rq, candidate);
                let k = usize::from(k) * 3;
                vec![w[k], w[k + 1], w[k + 2]]
            }
            AttrKind::UnquantisedHeader => vec![self.s.m.i32(super::rq_vertices::UNQUANTISED_HEADER)],
            AttrKind::UntransformedInstance => vec![self.s.m.i32(super::rayquery::UNTRANSFORMED_INSTANCE)],
            AttrKind::UnreadBounds(n) => vec![self.s.m.i32(0); usize::from(n)],
            AttrKind::ObjToWorldRow(row) => {
                let op = if candidate {
                    rq_op::CANDIDATE_OBJ_TO_WORLD_3X4
                } else {
                    rq_op::COMMITTED_OBJ_TO_WORLD_3X4
                };
                (0..4u8)
                    .map(|col| {
                        let f = self.s.ray_query_state_matrix_f32(c, rq, op, row, col);
                        self.as_int(f)
                    })
                    .collect()
            }
            AttrKind::ObjToWorldWords(first, n) | AttrKind::WorldToObjPacked(first, n) => {
                let packed = matches!(kind, AttrKind::WorldToObjPacked(..));
                let op = match (packed, candidate) {
                    (false, true) => rq_op::CANDIDATE_OBJ_TO_WORLD_3X4,
                    (false, false) => rq_op::COMMITTED_OBJ_TO_WORLD_3X4,
                    (true, true) => rq_op::CANDIDATE_WORLD_TO_OBJ_3X4,
                    (true, false) => rq_op::COMMITTED_WORLD_TO_OBJ_3X4,
                };
                (first..first + n)
                    .map(|w| {
                        let (row, col) = if packed { super::rayquery::WORLD_TO_OBJ_PACKED[usize::from(w / 4)][usize::from(w % 4)] } else { (w / 4, w % 4) };
                        let f = self.s.ray_query_state_matrix_f32(c, rq, op, row, col);
                        self.as_int(f)
                    })
                    .collect()
            }
        }
    }

    /// Emits a DXIL `RayQuery` attribute state getter in place of a
    /// `global_load_dword*` reading an instance or BLAS triangle node.
    pub(super) fn emit_rq_attr_load(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let al = self.rq.attr_loads[&(b, i)];
        let inst = &self.x.p.blocks[b].insts[i];
        let Fields::Flat { dst: Some(Operand::Vector { reg, .. }), .. } = inst.fields else {
            return Err("attr load without vector dst");
        };
        let guard = self.guard(b, i)?;


        match al.source {
            AttrSource::Single(qidx) => {
                let rq = *self
                    .rq_handles
                    .get(&qidx)
                    .ok_or("RayQuery handle not yet allocated for attribute load")?;
                let words = self.emit_rq_attr_words(rq, al.candidate, al.kind);
                for (comp, w) in words.into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + comp as u8), w, guard);
                }
            }
            AttrSource::Merged(midx) => {
                let queries = self.rq.merged_queries[midx].queries.clone();
                let (sel_phi, has_none) = match self.rq.merged_queries[midx].by_value.clone() {
                    // The query whose hit marker the merged pointer holds (none: no query).
                    Some((pointer, markers)) => {
                        let ptr = self.i32_of(pointer)?;
                        let c = self.cur;
                        let mut sel = self.s.m.i32(u32::MAX);
                        for (q, k) in markers {
                            let kv = self.s.m.i32(k);
                            let eq = self.s.m.cmp(c, pred::EQ, ptr, kv);
                            let qv = self.s.m.i32(q as u32);
                            sel = self.s.m.select(c, eq, qv, sel);
                        }
                        (sel, true)
                    }
                    None => (
                        *self.rq_merge_phis.get(&midx).ok_or("RayQuery merge selector PHI not yet created")?,
                        self.rq.merged_queries[midx].pred_query.iter().any(|x| x.is_none()),
                    ),
                };
                let word_count = match al.kind {
                    AttrKind::ObjToWorldRow(_) => 4,
                    AttrKind::UnreadBounds(n) => usize::from(n),
                    AttrKind::ObjToWorldWords(_, n) | AttrKind::WorldToObjPacked(_, n) => usize::from(n),
                    AttrKind::TriVertex(_) => 3,
                    _ => 1,
                };
                let zero = self.s.m.i32(0);
                let join_blk = self.s.m.new_block();
                let mut incoming: Vec<Vec<(V, usize)>> = vec![Vec::new(); word_count];

                // Guard the query-handle dispatch so inactive lanes never call
                // `Committed*()` on a `RayQuery` handle that wasn't traced.
                if let Some(g) = guard {
                    let pre_blk = self.cur;
                    let dispatch_blk = self.s.m.new_block();
                    self.s
                        .m
                        .terminate(pre_blk, Term::CondBr(g, dispatch_blk, join_blk));
                    for inc in &mut incoming {
                        inc.push((zero, pre_blk));
                    }
                    self.cur = dispatch_blk;
                }

                for (pos, &qidx) in queries.iter().enumerate() {
                    let rq = *self
                        .rq_handles
                        .get(&qidx)
                        .ok_or("RayQuery handle not yet allocated for merged attribute load")?;
                    let is_last = pos + 1 == queries.len() && !has_none;
                    if is_last {
                        let words = self.emit_rq_attr_words(rq, false, al.kind);
                        let end_blk = self.cur;
                        self.s.m.terminate(end_blk, Term::Br(join_blk));
                        for (c, w) in words.into_iter().enumerate() {
                            incoming[c].push((w, end_blk));
                        }
                    } else {
                        let cur_blk = self.cur;
                        let hit_blk = self.s.m.new_block();
                        let next_blk = self.s.m.new_block();
                        let tag = self.s.m.i32(qidx as u32);
                        let eq = self.s.m.cmp(cur_blk, pred::EQ, sel_phi, tag);
                        self.s
                            .m
                            .terminate(cur_blk, Term::CondBr(eq, hit_blk, next_blk));
                        self.cur = hit_blk;
                        let words = self.emit_rq_attr_words(rq, false, al.kind);
                        let end_blk = self.cur;
                        self.s.m.terminate(end_blk, Term::Br(join_blk));
                        for (c, w) in words.into_iter().enumerate() {
                            incoming[c].push((w, end_blk));
                        }
                        self.cur = next_blk;
                    }
                }
                if has_none {
                    let end_blk = self.cur;
                    self.s.m.terminate(end_blk, Term::Br(join_blk));
                    for inc in &mut incoming {
                        inc.push((zero, end_blk));
                    }
                }

                self.cur = join_blk;
                // Emit ALL PHIs at the top of `join_blk` before any `select` from `self.write`.
                let mut phis = Vec::with_capacity(word_count);
                for inc in incoming {
                    let phi = self.s.m.phi(join_blk, self.s.t.i32);
                    self.s.m.set_phi(phi, inc);
                    phis.push(phi);
                }
                for (comp, phi) in phis.into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + comp as u8), phi, guard);
                }
            }
        }
        Ok(())
    }
}

