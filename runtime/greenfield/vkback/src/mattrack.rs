//! The renderer's side of the material tracker (`XUMA_TEXPATH=1 XUMA_MATTRACK=1|deep:...`;
//! umem `mattrack`, docs/xuma/material-tracker.md): for each draw, mesh dispatch, indirect draw
//! and dispatch it records, a stable identity and the textures its tables name, handed to umem's
//! tracker once per present; and level 3's marks (the heap slots shaders sampled, with
//! translations made with `XUMA_MATTRACK_SPV=1`).
//!
//! **Identity, independent of recycled addresses.** A draw's geometry is named by the title pages
//! its index, vertex and root shader-resource buffers lie in, as the ledger (C0) knows them: the
//! page number and the allocation it came from, plus the offset in the page and the size, never
//! the address alone. A buffer moved to another address over the same pages keeps its identity; an
//! address given to other pages gets another. Memory the ledger does not know (the title's virtual
//! allocations until commit regions are ledgered, memory-derived.md request 3) falls back to the
//! address, counted. With the shader keys (the shader store's, stable across runs), the draw's
//! counts that do not vary with culling (index or vertex count and start, base vertex: not the
//! instance count nor group counts), and the render pass (its targets' formats and sizes), that is
//! the *geometry*; the *site* adds how many draws of that geometry came before in the frame. The
//! ledger is asked once per page and present (`pages`, cleared at each present).
//!
//! **Bound textures.** The PE side sends, with each draw, the descriptor slots its shaders read
//! through tables (boxon-gpu-vk `draw::State::reads`: each used table entry), and leaves out a slot
//! it already sent in the same list with the same words. The tracker learns, per pipeline, where in
//! its root tables those reads fall (`Footprint`: table root slot and byte offset) from the reads it
//! does get, and names at every draw the slots at those offsets of the tables bound now, with the
//! last words the PE side sent for each (`words_at`, so that a pass-B view-table entry resolves to
//! its own host index). What a slot shows is the renderer's own `slot_img`. A slot the shaders read
//! only through a dynamic heap index (SM 6.6, bindless) is not in a table: level 3 sees it, this
//! does not.
//!
//! Parallel list recording (`execpar`): a worker captures each op from its own list state
//! ([`capture`]: tables, the call's slot reads, geometry buffers, targets), and the renderer
//! resolves the captures in list order at the merge ([`VulkanBackend::mattrack_resolve`]), after
//! the pre-pass wrote every slot of the Execute: what a slot shows is what the submission reads.
//!
//! Cost when off: one load of a `OnceLock<bool>` per hook.

use crate::{DrawCall, VulkanBackend};
use frame::backend::Stage;
use frame::indirect::IndirectKind;
use frame::scan::SlotRead;
use std::collections::HashMap;
use umem::mattrack as mt;

/// A slot read farther than this past a table's start is not that table's.
const TABLE_REACH: u64 = 1 << 20;
/// Entries a pipeline's footprint keeps (a table read past it is counted, not learned).
const FOOTPRINT_MOST: usize = 512;
/// Slot words kept (cleared wholesale past it; the PE side sends a slot again in each list).
const WORDS_MOST: usize = 1 << 21;

/// One place in a pipeline's tables its shaders read: the table's root slot, the byte offset in
/// it, and whether a slot there ever showed an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub root: u32,
    pub off: u32,
    pub image: bool,
}

#[derive(Default)]
pub(crate) struct Footprint {
    /// The pipeline's shader-set hash when learned (a pipeline id made again with other shaders
    /// starts over).
    shaders: u64,
    pub entries: Vec<Entry>,
}

#[derive(Default)]
pub(crate) struct DrawTrack {
    /// List calls run so far, and the call the stashed slot reads came with.
    call: u64,
    stash_call: u64,
    stash: Vec<SlotRead>,
    words_at: HashMap<u64, [u32; 3]>,
    footprints: HashMap<u64, Footprint>,
    shader_keys: HashMap<u32, u64>,
    /// The ledger's answer per page address this present: (number, allocation, generation).
    pages: HashMap<u64, Option<(u64, u64, u32)>>,
    occurrences: HashMap<u64, u32>,
    draws: Vec<mt::Draw>,
    ordinal: u32,
    /// Counters for the report line.
    pub unledgered: u64,
    pub past_footprint: u64,
    pub ops: u64,
}

/// `slot_why`'s code for a write that ended `Exit::Written` with a view of something (not the
/// title's null view): a slot written so and null now holds a buffer view the title gave no
/// memory (the only written views `write_buffer` nulls).
pub(crate) const WRITTEN: u8 = 0xff;

/// The cause of a null descriptor from `slot_why`'s code. A code that says the slot showed
/// something, on a slot that is null now, is a null nobody recorded ([`mt::Slot::Unknown`]).
pub(crate) fn null_cause(code: u8) -> mt::Slot {
    if code == WRITTEN {
        return mt::Slot::NullBuffer;
    }
    match mt::Slot::from_code(code) {
        mt::Slot::Texture | mt::Slot::Image | mt::Slot::Buffer => mt::Slot::Unknown,
        s => s,
    }
}

/// `slot_why`'s code for a slot write's exit (`null_view`: the view written names no resource).
pub(crate) fn exit_code(exit: crate::slotwrite::Exit, null_view: bool) -> u8 {
    use crate::slotwrite::Exit;
    (match exit {
        Exit::Written if null_view => mt::Slot::NullView,
        Exit::Written => return WRITTEN,
        Exit::Final(s) if s.starts_with("the words resolve to no view") => mt::Slot::NotAView,
        Exit::Final(_) => mt::Slot::Final,
        Exit::Retry => mt::Slot::Retry,
        Exit::Uncached => mt::Slot::Uncached,
        Exit::Own(s) if s.starts_with("hold_new") => mt::Slot::Held,
        Exit::Own(_) => mt::Slot::Refused,
    }) as u8
}

/// A 64-bit mix (splitmix64 finaliser over a running value): stable across runs and builds.
pub(crate) fn mix(h: u64, v: u64) -> u64 {
    let mut z = h ^ v.wrapping_add(0x9e37_79b9_7f4a_7c15).wrapping_add(h << 6).wrapping_add(h >> 2);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub(crate) fn hash_str(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// The table (root slot, start) a slot read at `addr` falls in: the bound table starting closest
/// below it, within `TABLE_REACH`; and the byte offset.
pub(crate) fn locate(tables: &[(u32, u64)], addr: u64) -> Option<(u32, u32)> {
    tables.iter().filter(|t| t.1 != 0 && t.1 <= addr && addr - t.1 < TABLE_REACH).max_by_key(|t| t.1).map(|t| (t.0, (addr - t.1) as u32))
}

/// Learns the places of `reads` in `tables` into `fp`; `image(addr)`: whether the slot read
/// there shows an image now. Returns the reads that fell in no table or past the footprint's cap.
pub(crate) fn learn(fp: &mut Footprint, tables: &[(u32, u64)], reads: &[u64], image: impl Fn(u64) -> bool) -> u64 {
    let mut missed = 0;
    for &a in reads {
        let Some((root, off)) = locate(tables, a) else {
            missed += 1;
            continue;
        };
        let img = image(a);
        let n = fp.entries.len();
        match fp.entries.iter_mut().find(|e| e.root == root && e.off == off) {
            Some(e) => e.image |= img,
            None if n < FOOTPRINT_MOST => fp.entries.push(Entry { root, off, image: img }),
            None => missed += 1,
        }
    }
    missed
}

/// One buffer of a draw's geometry: the ledger's page (number, allocation) or, for memory it does
/// not know, the address; the offset in the page and the size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mem {
    Page { number: u64, allocation: u64, offset: u64, size: u64 },
    Address { addr: u64, size: u64 },
}

/// The geometry's identity (see the module text).
pub(crate) fn geometry_id(shaders: u64, kind: mt::OpKind, counts: [u32; 3], pass: u64, mem: &[Mem]) -> u64 {
    let mut h = mix(shaders, kind as u64 + 1);
    for c in counts {
        h = mix(h, u64::from(c));
    }
    h = mix(h, pass);
    for m in mem {
        h = match *m {
            Mem::Page { number, allocation, offset, size } => mix(mix(mix(mix(h, 1), number), allocation), offset << 32 ^ size),
            Mem::Address { addr, size } => mix(mix(mix(h, 2), addr), size),
        };
    }
    h
}

/// A site: the geometry and how many draws of it came before in the frame.
pub(crate) fn site_id(geom: u64, occurrence: u32) -> u64 {
    mix(geom, u64::from(occurrence) | 1 << 40)
}

/// A draw's op kind, the counts that name its geometry, and whether it reads the index buffer.
pub(crate) type Op = (mt::OpKind, [u32; 3], bool);

/// [`Op`] of `call`; `None` when the tracker is off (the draw path calls it before `call` moves).
#[inline]
pub(crate) fn op_of(call: &DrawCall) -> Option<Op> {
    if !mt::on() {
        return None;
    }
    Some(match *call {
        DrawCall::Draw { vertex_count, start_vertex, .. } => (mt::OpKind::Draw, [vertex_count, start_vertex, 0], false),
        DrawCall::Indexed { index_count, start_index, base_vertex, .. } => (mt::OpKind::DrawIndexed, [index_count, start_index, base_vertex as u32], true),
        DrawCall::Mesh { .. } => (mt::OpKind::Mesh, [0; 3], false),
        DrawCall::Indirect { kind: IndirectKind::DispatchMesh, .. } => (mt::OpKind::MeshIndirect, [0; 3], false),
        DrawCall::Indirect { kind, .. } => (mt::OpKind::DrawIndirect, [0; 3], kind == IndirectKind::DrawIndexed),
    })
}

/// What the tracker needs of one recorded op, taken from the list's recording state alone (a
/// parallel list worker has no access to the renderer's tables): resolved later, in list order,
/// by [`VulkanBackend::mattrack_resolve`].
pub(crate) struct Capture {
    pipeline: u64,
    dispatch: bool,
    op: Op,
    /// The bound tables the shaders read: (root slot, title address).
    tables: Vec<(u32, u64)>,
    /// The slot reads the PE side sent with the call.
    reads: Vec<SlotRead>,
    /// The geometry's buffers: index buffer (when read), first vertex buffer, root SRVs.
    buffers: Vec<(u64, u64)>,
    /// The render targets (colour, then depth).
    targets: Vec<u64>,
}

/// [`Capture`] of the op `rec` records now; `None` when the tracker is off.
pub(crate) fn capture(rec: &crate::listrec::ListRec, op: Option<Op>, dispatch: bool, trs: &[crate::shader::Translated], vb_slots: &[u32], reads: Vec<SlotRead>) -> Option<Capture> {
    if !mt::on() {
        return None;
    }
    let stage = if dispatch { Stage::Compute } else { Stage::Graphics };
    let op = if dispatch { (mt::OpKind::Dispatch, [0; 3], false) } else { op? };
    // The bound tables the shaders read (user words of root code 2).
    let mut tables: Vec<(u32, u64)> = vec![];
    for tr in trs {
        for u in tr.user_words.iter().filter(|u| u.root == 2) {
            if !tables.iter().any(|t| t.0 == u.slot) {
                tables.push((u.slot, rec.root_table(stage, u.slot).unwrap_or(0)));
            }
        }
    }
    let mut buffers = vec![];
    if op.2 && let Some(v) = rec.index_view {
        buffers.push((v.address, u64::from(v.size)));
    }
    if !dispatch
        && let Some(&s) = vb_slots.first()
        && let Some(v) = rec.vertex_views.get(s as usize).copied().flatten()
    {
        buffers.push((v.address, u64::from(v.size)));
    }
    let srvs = trs.iter().flat_map(|t| t.roots.iter().filter(|r| r.0 == 's' && r.1 != 255 && !t.tlas.iter().any(|x| x.0 == r.1)).map(|r| r.1)).take(4);
    for s in srvs {
        if let Some(a) = rec.root_view(stage, s) {
            buffers.push((a, 0));
        }
    }
    let targets = if dispatch { vec![] } else { rec.targets.iter().map(|t| t.resource).chain(rec.depth_target.map(|t| t.resource)).collect() };
    Some(Capture { pipeline: rec.cur_pipeline, dispatch, op, tables, reads, buffers, targets })
}

impl VulkanBackend {
    /// A list call starts (live: before its slot reads and the call itself).
    #[inline]
    pub(crate) fn mattrack_call(&mut self) {
        if mt::on() {
            self.mattrack.call += 1;
        }
    }

    /// The slot reads the PE side sent with the current list call (not the Execute's index slots).
    #[inline]
    pub(crate) fn mattrack_slots(&mut self, slots: &[SlotRead]) {
        if !mt::on() || self.index_slots {
            return;
        }
        let t = &mut self.mattrack;
        if t.words_at.len() >= WORDS_MOST {
            t.words_at.clear();
        }
        for s in slots {
            // A read the PE side left out (`BOXON_VKBACK_DEDUPE=check`): what the slot showed already.
            let a = s.addr & !crate::live::DEDUPED;
            t.words_at.insert(a, s.words);
        }
        t.stash_call = t.call;
        t.stash.clear();
        t.stash.extend(slots.iter().filter(|s| s.addr & crate::live::DEDUPED == 0).copied());
    }

    fn mt_shaders(&mut self, pipeline: u64) -> (u64, Vec<String>) {
        let Some(p) = self.pipelines.get(&pipeline) else { return (mix(0, pipeline), vec![]) };
        let mut h = 0x5348_4144u64;
        let mut keys = Vec::with_capacity(p.shaders.len());
        for (stage, i) in &p.shaders {
            let key = self.cfg.shaders.get(*i as usize).map_or("?", |x| x.1.as_str());
            let k = *self.mattrack.shader_keys.entry(*i).or_insert_with(|| hash_str(key));
            h = mix(mix(h, hash_str(stage)), k);
            keys.push(key.to_owned());
        }
        (h, keys)
    }

    /// The ledger's (number, allocation, generation) of the page at `addr`, once per present.
    fn mt_page(&mut self, addr: u64) -> Option<(u64, u64, u32)> {
        let page = addr & !(umem::ledger::PAGE - 1);
        if let Some(&p) = self.mattrack.pages.get(&page) {
            return p;
        }
        let p = umem::ledger::lock().shown_at(page).map(|(n, pg)| (n, pg.allocation, pg.r#gen));
        self.mattrack.pages.insert(page, p);
        p
    }

    fn mt_mem(&mut self, addr: u64, size: u64, mem: &mut Vec<Mem>, gens: &mut u64, addrs: &mut Vec<(u64, u64)>) {
        if addr == 0 {
            return;
        }
        addrs.push((addr, size));
        match self.mt_page(addr) {
            Some((number, allocation, generation)) => {
                *gens = gens.wrapping_add(u64::from(generation));
                mem.push(Mem::Page { number, allocation, offset: addr & (umem::ledger::PAGE - 1), size });
            }
            None => {
                self.mattrack.unledgered += 1;
                mem.push(Mem::Address { addr, size });
            }
        }
    }

    fn mt_pass(&self, targets: &[u64]) -> u64 {
        let mut h = 0x5041_5353u64;
        for r in targets {
            h = match self.images.get(r) {
                Some(i) => mix(mix(mix(h, i.fmt.as_raw() as u64), i.desc.width), u64::from(i.desc.height)),
                None => mix(h, 0),
            };
        }
        h
    }

    /// A draw, mesh dispatch, indirect draw (`op`, from [`op_of`]) or dispatch (`dispatch`) was
    /// recorded by the renderer with the bound pipeline's translations `trs`: captured and resolved
    /// at once.
    pub(crate) fn mattrack_op(&mut self, op: Option<Op>, dispatch: bool, trs: &[crate::shader::Translated], vb_slots: &[u32]) {
        if !mt::on() {
            return;
        }
        let reads = if self.mattrack.stash_call == self.mattrack.call { std::mem::take(&mut self.mattrack.stash) } else { vec![] };
        if let Some(c) = capture(&self.rec, op, dispatch, trs, vb_slots, reads) {
            self.mattrack_resolve(c);
        }
    }

    /// Resolves a captured op against the renderer's state (on the renderer thread; a parallel list
    /// recording's captures in list order at its merge): the footprint learned and applied, what the
    /// slots show, the geometry's pages, the site.
    pub(crate) fn mattrack_resolve(&mut self, c: Capture) {
        let (kind, counts, _) = c.op;
        for r in &c.reads {
            self.mattrack.words_at.insert(r.addr, r.words);
        }
        let pipeline = c.pipeline;
        let (shaders, keys) = self.mt_shaders(pipeline);
        let reads: Vec<u64> = c.reads.iter().map(|r| r.addr).collect();
        let mut fp = self.mattrack.footprints.remove(&pipeline).unwrap_or_default();
        if fp.shaders != shaders {
            fp = Footprint { shaders, entries: vec![] };
        }
        let missed = learn(&mut fp, &c.tables, &reads, |a| self.mt_slot(a).is_some_and(|(_, tex, _)| tex != 0));
        self.mattrack.past_footprint += missed;
        // What the slots at the learned places of the tables bound then show.
        let mut bound = Vec::new();
        for e in fp.entries.iter_mut() {
            let Some(&(_, start)) = c.tables.iter().find(|t| t.0 == e.root) else { continue };
            if start == 0 {
                continue;
            }
            let Some((slot, tex, shows)) = self.mt_slot(start + u64::from(e.off)) else { continue };
            e.image |= tex != 0;
            if !e.image {
                continue;
            }
            let img = (tex != 0).then(|| self.images.get(&tex)).flatten();
            let desc = img.map_or(0, |i| mt::pack_desc(i.desc.width, i.desc.height, i.fmt.as_raw() as u32, i.mips, i.base));
            bound.push(mt::Bound { pos: e.root << 15 | (e.off >> 5).min(0x7fff), slot, tex, alive: img.is_some(), desc, shows });
        }
        self.mattrack.footprints.insert(pipeline, fp);
        // The geometry.
        let (mut mem, mut gens, mut addrs) = (vec![], 0u64, vec![]);
        for &(a, len) in &c.buffers {
            self.mt_mem(a, len, &mut mem, &mut gens, &mut addrs);
        }
        let pass = if c.dispatch { 0 } else { self.mt_pass(&c.targets) };
        let geom = geometry_id(shaders, kind, counts, pass, &mem);
        let n = self.mattrack.occurrences.entry(geom).or_insert(0);
        let occurrence = *n;
        *n += 1;
        let ordinal = self.mattrack.ordinal;
        self.mattrack.ordinal += 1;
        self.mattrack.ops += 1;
        self.mattrack.draws.push(mt::Draw { site: site_id(geom, occurrence), geom, pass, shaders, kind, ordinal, occurrence, bound, geom_gen: gens, geom_addrs: addrs, shader_keys: keys });
    }

    /// The host index and texture id of the slot at title address `addr` (pass B: a slot whose last
    /// words the PE side sent name a view-table entry resolves to the entry's own index).
    ///
    /// The third value is what the slot holds ([`mt::Slot`]), from the renderer's own state of the
    /// slot. `slot_img` names only textures filled from title memory (`slot_set`: placed or
    /// evictable); a slot that shows a render target, a depth twin, a GPU-written texture or a
    /// buffer view has no id there and is not null. A null descriptor's cause is how the last
    /// write of the slot ended (`slot_why`, kept by `slot_exit`, the not-a-view fast path and the
    /// paths that drop an image under its slots).
    fn mt_slot(&self, addr: u64) -> Option<(u32, u64, mt::Slot)> {
        let mut index = self.slot_index(addr)?;
        if crate::direct_desc()
            && let Some(e) = self.mattrack.words_at.get(&addr).and_then(|w| crate::direct_entry(*w))
        {
            index = crate::VIEWS_AT + e;
        }
        let i = index as usize;
        let tex = self.slot_img.get(i).copied().unwrap_or(0);
        let shows = if tex != 0 {
            mt::Slot::Texture
        } else if self.shown.0.get(i).is_some_and(|&m| m != 0) {
            mt::Slot::Image
        } else if self.buffer_slots.contains(index) || (u64::from(index) < crate::SLOT_STRIDES_COUNT && self.non_null_slots.contains(index)) {
            mt::Slot::Buffer
        } else {
            null_cause(self.slot_why.get(i).copied().unwrap_or(0))
        };
        Some((index, tex, shows))
    }

    /// The tracker's note of how a write of slot `index` ended (`why`: a [`mt::Slot`] or
    /// [`WRITTEN`]). One load of a `OnceLock<bool>` when the tracker is off.
    #[inline]
    pub(crate) fn mt_why(&mut self, index: u32, why: u8) {
        if !mt::on() {
            return;
        }
        let i = index as usize;
        if self.slot_why.len() <= i {
            self.slot_why.resize(i + 1, 0);
        }
        self.slot_why[i] = why;
    }

    /// At each present: level 3's marks, the frame's draws to umem's tracker, and every 120
    /// presents the run log's line (the report is rewritten beside texpath's).
    pub(crate) fn mattrack_present(&mut self, presents: u64) -> Option<String> {
        if !mt::on() {
            return None;
        }
        let frame = self.frame_no;
        if mt::spv() {
            self.mattrack_marks(frame);
        }
        let draws = std::mem::take(&mut self.mattrack.draws);
        mt::frame(frame, &draws);
        let t = &mut self.mattrack;
        t.pages.clear();
        t.occurrences.clear();
        t.ordinal = 0;
        if presents % 120 != 0 {
            return None;
        }
        let line = mt::summary()?;
        Some(format!("{line}; renderer: {} ops, {} pipelines learned, {} geometry buffers over memory the ledger does not know, {} table reads outside the footprints", t.ops, t.footprints.len(), t.unledgered, t.past_footprint))
    }

    /// Level 3: the heap slots shaders marked since the last present (taken and cleared; marks of
    /// work still running land in the next frame), as texture ids; and, in deep mode with a target
    /// texture, the watch on one of its slots.
    fn mattrack_marks(&mut self, frame: u64) {
        let Some(p) = self.flat_past.as_ref().map(|b| b.ptr) else { return };
        let mut texs = vec![];
        let mut unnamed = 0u64;
        // SAFETY: host-visible and coherent, `FLAT_PAST_BYTES` long (the region is inside it); the
        // GPU only ors bits in and counts with atomics.
        unsafe {
            let words = p.add(crate::flatviews::SAMPLED_AT as usize) as *mut u32;
            for w in 0..(crate::flatviews::SAMPLED_BYTES / 4) as usize {
                let v = std::ptr::read_volatile(words.add(w));
                if v == 0 {
                    continue;
                }
                std::ptr::write_volatile(words.add(w), 0);
                let mut bits = v;
                while bits != 0 {
                    let index = w * 32 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    match self.slot_img.get(index).copied().unwrap_or(0) {
                        0 => unnamed += 1,
                        id => texs.push(id),
                    }
                }
            }
        }
        texs.sort_unstable();
        texs.dedup();
        mt::sampled(frame, &texs, unnamed);
        let Some(mt::Mode::Deep(t)) = mt::mode() else { return };
        let Some(tex) = t.tex else { return };
        let slot = self.img_slots.get(&tex).and_then(|v| v.iter().copied().find(|&s| self.slot_img.get(s as usize) == Some(&tex)));
        // SAFETY: as above; the header's three words.
        unsafe {
            let head = p.add(crate::flatviews::SAMPLED_WATCH_AT as usize) as *mut u32;
            let (watched, hits, shader) = (std::ptr::read_volatile(head), std::ptr::read_volatile(head.add(1)), std::ptr::read_volatile(head.add(2)));
            if watched != u32::MAX && hits != 0 {
                mt::watch(frame, watched, tex, hits, shader);
            }
            std::ptr::write_volatile(head.add(1), 0);
            std::ptr::write_volatile(head, slot.unwrap_or(u32::MAX));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_fall_in_the_closest_table_below_them() {
        let tables = [(1, 0x1000_0000), (3, 0x1000_0400), (5, 0)];
        assert_eq!(locate(&tables, 0x1000_0040), Some((1, 0x40)));
        assert_eq!(locate(&tables, 0x1000_0420), Some((3, 0x20)));
        assert_eq!(locate(&tables, 0x0fff_ffe0), None, "below every table");
        assert_eq!(locate(&tables, 0x1000_0400 + TABLE_REACH), None, "too far");
    }

    /// The PE side leaves out a slot it already sent in the list: the footprint learned from the
    /// first draw names it for the next ones.
    /// Every exit of a slot write has a cause the tracker reports, and the two reasons told apart
    /// by their text are the ones `write_slot` and `hold_new`'s caller return (a reworded reason
    /// must fail here, not turn a held slot into a refused one in a report).
    #[test]
    fn every_slot_write_exit_has_a_cause() {
        use crate::slotwrite::Exit;
        let src = include_str!("slotwrite.rs");
        let finals: Vec<&str> = src.split("Exit::Final(\"").skip(1).map(|s| s.split('"').next().unwrap()).collect();
        let owns: Vec<&str> = src.split("Exit::Own(\"").skip(1).map(|s| s.split('"').next().unwrap()).collect();
        assert!(finals.len() >= 8 && owns.len() >= 3, "{} {}", finals.len(), owns.len());
        assert_eq!(finals.iter().filter(|s| s.starts_with("the words resolve to no view")).count(), 1);
        assert_eq!(owns.iter().filter(|s| s.starts_with("hold_new")).count(), 1);
        assert!(owns.iter().all(|s| s.starts_with("hold_new") || s.starts_with("refused_slots")), "{owns:?}");
        let code = |e| mt::Slot::from_code(exit_code(e, false));
        for f in &finals {
            let want = if f.starts_with("the words resolve to no view") { mt::Slot::NotAView } else { mt::Slot::Final };
            assert_eq!(exit_code(Exit::Final(Box::leak(f.to_string().into_boxed_str())), false), want as u8);
        }
        assert_eq!(code(Exit::Own("hold_new: x")), mt::Slot::Held);
        assert_eq!(code(Exit::Own("refused_slots: x")), mt::Slot::Refused);
        assert_eq!(code(Exit::Retry), mt::Slot::Retry);
        assert_eq!(code(Exit::Uncached), mt::Slot::Uncached);
        assert_eq!(exit_code(Exit::Written, true), mt::Slot::NullView as u8);
        assert_eq!(exit_code(Exit::Written, false), WRITTEN);
    }

    /// A null descriptor's cause: a slot written with a view and null now holds a buffer view
    /// without memory; a code that says the slot showed something explains no null.
    #[test]
    fn a_null_slots_cause_is_its_last_writes_exit() {
        assert_eq!(null_cause(WRITTEN), mt::Slot::NullBuffer);
        assert_eq!(null_cause(0), mt::Slot::Unknown);
        for s in [mt::Slot::Texture, mt::Slot::Image, mt::Slot::Buffer] {
            assert_eq!(null_cause(s as u8), mt::Slot::Unknown);
        }
        for s in [mt::Slot::NullView, mt::Slot::NotAView, mt::Slot::Held, mt::Slot::Retry, mt::Slot::Refused, mt::Slot::Dropped, mt::Slot::Final, mt::Slot::Uncached] {
            assert_eq!(null_cause(s as u8), s);
        }
        // Only the renderer's nulls count as null slots.
        assert!(!mt::Slot::NullView.renderer_null() && !mt::Slot::NotAView.renderer_null() && !mt::Slot::NullBuffer.renderer_null());
        assert!(mt::Slot::Held.renderer_null() && mt::Slot::Dropped.renderer_null() && mt::Slot::Unknown.renderer_null());
    }

    #[test]
    fn a_footprint_learned_once_names_the_slots_of_later_tables() {
        let mut fp = Footprint::default();
        let t1 = [(2, 0x2000_0000)];
        let missed = learn(&mut fp, &t1, &[0x2000_0000, 0x2000_0060, 0x3000_0000], |a| a == 0x2000_0060);
        assert_eq!(missed, 1);
        assert_eq!(fp.entries, vec![Entry { root: 2, off: 0, image: false }, Entry { root: 2, off: 0x60, image: true }]);
        // Next draw, the table moved, nothing sent (deduped): the entries apply to the new table.
        let t2 = [(2, 0x2000_8000)];
        let named: Vec<u64> = fp.entries.iter().filter(|e| e.image).map(|e| t2[0].1 + u64::from(e.off)).collect();
        assert_eq!(named, vec![0x2000_8060]);
    }

    #[test]
    fn geometry_identity_follows_pages_not_addresses() {
        let a = Mem::Page { number: 0x10_0000, allocation: 0x10_0000, offset: 0x100, size: 0x3000 };
        let moved = a; // the same pages shown at another address: the same Mem
        let other_pages = Mem::Page { number: 0x10_0040, allocation: 0x10_0040, offset: 0x100, size: 0x3000 };
        let realloc = Mem::Page { number: 0x10_0000, allocation: 0x10_0020, offset: 0x100, size: 0x3000 };
        let g = |m: Mem| geometry_id(7, mt::OpKind::DrawIndexed, [36, 0, 0], 9, &[m]);
        assert_eq!(g(a), g(moved));
        assert_ne!(g(a), g(other_pages), "an address recycled over other pages is other geometry");
        assert_ne!(g(a), g(realloc), "the page given to another allocation is other geometry");
        assert_ne!(geometry_id(7, mt::OpKind::DrawIndexed, [36, 0, 0], 9, &[a]), geometry_id(7, mt::OpKind::DrawIndexed, [36, 0, 0], 10, &[a]), "another pass");
        assert_ne!(site_id(g(a), 0), site_id(g(a), 1));
        assert_eq!(site_id(g(a), 1), site_id(g(a), 1));
    }

    #[test]
    fn hashes_are_stable() {
        // Fixed values: a change of the hash changes every id in every report (runs compared by id).
        assert_eq!(hash_str("abc"), 0xe71f_a219_0541_574b);
        assert_eq!(mix(0, 0), mix(0, 0));
        assert_ne!(mix(0, 1), mix(1, 0));
    }
}
