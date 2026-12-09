//! Replicas (ARCHITECTURE.md 13.2; docs/xuma/pass-a.md, "Card-side copies, second design: copies
//! at their own address, as larp"): read caches in the card's memory of title ranges the card reads
//! steadily, at an address of their own, which the accesses the renderer builds resolve to
//! (`resolve.rs`). umem owns their memory (replica.rs); this file decides which ranges, fills them,
//! keeps them equal to their home and lets them go. larp's model, as a comparison mode behind
//! `UMEM_CARD_COPY_MB` (0 = off: nothing here runs and every access gets the window, as before);
//! the first slice's copies bound into the window stay in card.rs, off (`UMEM_CARD_REBIND`).
//!
//! * **Authority.** The title window stays bound to the title's pages in RAM (their home): the home
//!   is the one authority. A replica is a derived object (`umem::derived`, kind `Replica`), one
//!   registration per 64 KiB page of its range, filled from the window and never written by
//!   anything but its fills and refreshes. It can go at any time: the accesses resolved to it are
//!   resolved to the window again first.
//! * **Selection** (each `SELECT_EVERY` presents). The ranges the slots' read-only buffer views
//!   show now (`resolve.rs`, `Replicas::slots`) and the pages the card read in at least `STEADY`
//!   of the last 8 frames (usage.rs: vertex and index buffers, root views, copies), merged into
//!   runs of whole views. Left out: the pages any recorded op may write (sync/reach.rs, buffers and
//!   images in place with unordered access), the ranges of unordered views in the slots, the pages
//!   under images in place and GPU-written texture copies, the pages a write of ours reached lately
//!   (`HOLD` presents), pages already replicated, and runs not wholly mapped or whose pages change
//!   after the renderer's position. The heaviest runs first (views pointing in, then read frames),
//!   at most a block each, within `UMEM_CARD_COPY_MB`.
//! * **Fill**: a replica's pages are guarded (CPU stores are reported), registered, and its fill
//!   from the window is recorded in the setup of the submission being recorded, before its ops;
//!   then the views the slots show now that it holds whole are resolved again onto it (in queue
//!   order, `resolve.rs`).
//! * **Coherence.** A write of a replicated page's bytes (the guards' `WRITTEN`, exact writers,
//!   `wrote_pages`) makes the page dirty: refreshed from the window in the setup of the submission
//!   being recorded, before its ops. A remap of a replicated page to another page (the title's page
//!   recycler) is filled again the same way, and the page registered again: the replica follows
//!   its title range, as the window does. A page that shows nothing any more, or whose pages change
//!   after the renderer's position, ends the replica (`Evict::Mapping`).
//! * **Writes of ours end a replica** before the next op: `derived_gpu_wrote`, unordered views and
//!   root UAVs over it, buffers or images in place with unordered access over it. The replica
//!   leaves the lookup at once (nothing resolved later reads it); its views are resolved again to
//!   the window and its piece given back at the next safe point between ops (`replica_settle`: an
//!   op's `pre_op`, a parallel chunk's pre-pass, `derived_reach`, the present). A write recorded
//!   after its op's `pre_op` is thus ahead of the views' rewrite by that one op. Stores by computed
//!   address land in the home and are not seen: the STRICT samples catch a replica they made stale
//!   (ARCHITECTURE.md 13.3's page marks would make that exact).
//! * **STRICT** (`VKB_STRICT=1`): at each present a rotating sample of clean replicated pages is
//!   read back beside the window's bytes; a difference is a rule-32 error naming the page and the
//!   last shader that stored there by address (when known), and the replica goes. Every view
//!   resolved to a replica is checked against the live replicas (`resolve.rs`, rule 32).
use super::Owner;
use crate::descjob::BufJob;
use ash::vk;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use umem::cardcopy::LIMIT_MB;
use umem::replica::replicas_on;
use umem::replica::{BLOCK, EVICT_KINDS, EVICT_NAMES, Evict, Refusal, ReplicaPiece};
use umem::derived::{Cause, DerivedId};

pub(crate) const PAGE: u64 = umem::ledger::PAGE;
/// A page read in at least this many of the last 8 frames is steady.
const STEADY: u32 = 6;
/// Presents a page stays out after a write of ours over it or its copy's eviction (hysteresis).
const HOLD: u64 = 600;
/// Most copies made in one selection.
const PER_SELECT: usize = 64;
/// Selection runs every this many presents.
const SELECT_EVERY: u64 = 8;
/// A copy written more than `HOT_WRITES` times within `HOT_WINDOW` presents goes (the CPU writes
/// it too often for a copy to pay) and is held out.
const HOT_WRITES: u32 = 60;
const HOT_WINDOW: u64 = 60;
/// STRICT: pages compared per sample.
const SAMPLES: usize = 4;
/// Write ranges kept per present, and pages they hold out per present (a bound on the work).
const WRITES_KEPT: usize = 1 << 16;
const HELD_PER_PRESENT: usize = 1 << 16;

/// Copies exist (read without the backend by sync/reach.rs).
static ANY: AtomicBool = AtomicBool::new(false);
/// Buffers with unordered access made since the last look (sync/reach.rs `buffer`).
static UAV_BUFFERS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// A buffer resource with unordered access made over `[addr, addr + len)`: a copy there goes before
/// the next op (`replica_drain_hazards`).
pub(crate) fn uav_buffer(addr: u64, len: u64) {
    if ANY.load(Relaxed) {
        UAV_BUFFERS.lock().unwrap_or_else(|e| e.into_inner()).push((addr, len));
    }
}

/// One copy: title range `[start, end)` (64 KiB aligned) at `piece`.
pub(crate) struct Replica {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) piece: ReplicaPiece,
    /// Each page's registration, in page order.
    regs: Vec<Option<DerivedId>>,
    /// The present of the last write report, and the reports in the current window.
    written: u64,
    writes: u32,
    window: u64,
}

struct Sample {
    serial: u64,
    present: u64,
    /// The pages compared (title address).
    pages: Vec<u64>,
    /// The readback buffer (handle, mapped pointer): page i's copy at `2i` pages, the window's at
    /// `2i + 1`.
    buf: vk::Buffer,
    ptr: usize,
}

/// Counters since the start (`replica_line`); `*_window`: since the last line.
#[derive(Default)]
pub(crate) struct Stats {
    pub(crate) made: u64,
    pub(crate) made_bytes: u64,
    pub(crate) uploads: u64,
    pub(crate) uploads_window: u64,
    pub(crate) refills: u64,
    pub(crate) presents_window: u64,
    /// Refused: no room, not mapped or pages changing, longer than a block, other.
    pub(crate) refused: [u64; 4],
    pub(crate) evicted: [u64; EVICT_KINDS],
    /// Reads retargeted to a copy: descriptors, vertex and index buffers, root constant views,
    /// copy sources (since the last line).
    pub(crate) retargeted: [u64; 4],
    /// Slot views written again onto a new copy, and back to the window at an eviction.
    pub(crate) rewritten_in: u64,
    pub(crate) rewritten_out: u64,
    pub(crate) checked: u64,
    pub(crate) unchecked: u64,
    pub(crate) differ: u64,
}

/// The replicas as `replica_counts` gives them.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ReplicaCounts {
    /// Live replicas, replicas out of the lookup whose views are not resolved again yet, slot views
    /// resolved to a replica.
    pub ranges: usize,
    pub leaving: usize,
    pub views: usize,
    pub made: u64,
    pub evicted: [u64; EVICT_KINDS],
    pub rewritten_in: u64,
    pub rewritten_out: u64,
    pub uploads: u64,
    pub refills: u64,
}

#[derive(Default)]
pub(crate) struct Replicas {
    /// Copies may exist (`UMEM_CARD_COPY_MB` was set): the slots' buffer views are tracked.
    pub(crate) on: bool,
    /// The live copies, by start.
    pub(crate) live: BTreeMap<u64, Replica>,
    /// Each copied page -> its copy's start.
    by_page: HashMap<u64, u64>,
    /// Copies out of the lookup whose views are not written back yet (`replica_settle`).
    pub(crate) leaving: Vec<(Replica, Evict)>,
    /// Pages to upload before the next ops.
    dirty: BTreeSet<u64>,
    /// Page address -> the present until which it is not selected.
    held: HashMap<u64, u64>,
    /// Ranges (start, end) a write of ours may land in since the last present.
    writes: Vec<(u64, u64)>,
    present: u64,
    sample: Option<Sample>,
    rotate: usize,
    pub(crate) stats: Stats,
    /// The last buffer view written at each slot (cardview.rs).
    pub(crate) slots: crate::fx::HashMap<u32, BufJob>,
    /// The copies as the recorders look them up (cardview.rs), remade when they change.
    pub(crate) table: Arc<super::resolve::Table>,
}

impl Replicas {
    fn hold(&mut self, page: u64) {
        self.held.insert(page & !(PAGE - 1), self.present + HOLD);
    }

    /// The present's write ranges, held out page by page (at most `HELD_PER_PRESENT` pages).
    fn fold_writes(&mut self) {
        let mut w = std::mem::take(&mut self.writes);
        w.sort_unstable();
        let mut pages = 0usize;
        let mut last_end = 0;
        for (s, e) in w {
            let mut p = s.max(last_end);
            while p < e && pages < HELD_PER_PRESENT {
                self.hold(p);
                p += PAGE;
                pages += 1;
            }
            last_end = last_end.max(e);
        }
    }

    /// The copy holding page `page`.
    fn of_page(&self, page: u64) -> Option<u64> {
        self.by_page.get(&(page & !(PAGE - 1))).copied()
    }

    fn remake_table(&mut self) {
        self.table = Arc::new(super::resolve::Table::of(self.live.values()));
        ANY.store(!self.live.is_empty(), Relaxed);
    }
}

impl crate::VulkanBackend {
    /// A write of ours may land in `[addr, addr + len)`: the pages are held out of the selection,
    /// and a copy there leaves the lookup now (its views go back to the window at the next safe
    /// point, before the next op).
    pub(crate) fn replica_hazard(&mut self, addr: u64, len: u64, why: Evict) {
        if len == 0 {
            return;
        }
        let first = addr & !(PAGE - 1);
        let end = addr.saturating_add(len);
        let cards = &mut self.derived.replicas;
        if replicas_on() && cards.writes.last() != Some(&(first, end)) && cards.writes.len() < WRITES_KEPT {
            // Held out of the selection at the present (`Cards::fold_writes`).
            cards.writes.push((first, end));
        }
        if cards.live.is_empty() {
            return;
        }
        // Copies starting before `end` and ending after `first` (they do not overlap: sorted ends).
        let hit: Vec<u64> = cards.live.range(..end).rev().take_while(|(_, c)| c.end > first).map(|(&s, _)| s).collect();
        for s in hit {
            self.replica_leave(s, why);
        }
    }

    /// The root UAVs of a draw or dispatch about to be recorded (address only: the page at it).
    pub(crate) fn replica_root_uavs(&mut self, stage: frame::backend::Stage, trs: &[crate::shader::Translated]) {
        if !replicas_on() && self.derived.replicas.live.is_empty() {
            return;
        }
        for tr in trs {
            for (c, slot) in &tr.roots {
                if *c == 'u'
                    && let Some(a) = self.rec.root_view(stage, *slot).filter(|&a| a != 0)
                {
                    self.replica_hazard(a, PAGE, Evict::Unordered);
                }
            }
        }
    }

    /// Copy `start` leaves the lookup (nothing recorded from now on reads it): its pages are
    /// unguarded, unregistered and held out; its views are written back and its piece given back at
    /// the next `replica_settle`.
    pub(crate) fn replica_leave(&mut self, start: u64, why: Evict) {
        let cards = &mut self.derived.replicas;
        let Some(c) = cards.live.remove(&start) else { return };
        let mut p = c.start;
        while p < c.end {
            cards.by_page.remove(&p);
            cards.dirty.remove(&p);
            cards.hold(p);
            self.texw.outbox.push((p, PAGE | crate::texwatch::UNGUARD));
            p += PAGE;
        }
        for id in c.regs.iter().flatten() {
            if self.derived.by_id.remove(id).is_some() {
                umem::derived::unregister(*id);
            }
        }
        let cards = &mut self.derived.replicas;
        cards.stats.evicted[why as usize] += 1;
        cards.leaving.push((c, why));
        cards.remake_table();
    }

    /// The safe point between ops (module note): the views on the copies that left are written back
    /// to the window, in queue order, and their pieces given back (freed once the reader passed the
    /// work recorded so far). The caller re-reads `self.cb`: the rewrites may begin a slot scope.
    pub(crate) fn replica_settle(&mut self) {
        if self.derived.replicas.leaving.is_empty() {
            return;
        }
        let gone = std::mem::take(&mut self.derived.replicas.leaving);
        let ranges: Vec<(u64, u64)> = gone.iter().map(|(c, _)| (c.piece.device_address, c.piece.device_address + c.piece.len)).collect();
        let n = self.replica_rewrite_slots(|j| ranges.iter().any(|&(s, e)| j.replica >= s && j.replica < e), |_| None);
        self.derived.replicas.stats.rewritten_out += n;
        let Some(m) = self.tm.as_ref().map(|t| t.m.clone()) else { return };
        for (c, why) in gone {
            m.replica_free(c.piece.id, why);
        }
        if umem::loud::strict() {
            self.replica_check_views(&ranges);
        }
        self.texw.publish();
    }

    /// The derived registry told page `page` of a copy (`derived_reach`): a write of its bytes makes
    /// it dirty (uploaded before the next ops), a write of our own GPU work ends the copy (it should
    /// have ended when the write was recorded), and a change of what its address shows fills it
    /// again from the window (registered again over the page there now), or ends the copy when the
    /// address shows nothing or changes again after the renderer's position.
    pub(crate) fn replica_told(&mut self, page: u64, cause: Cause) {
        let Some(start) = self.derived.replicas.of_page(page) else { return };
        match cause {
            Cause::Content | Cause::PageContent => {
                let present = self.derived.replicas.present;
                let Some(c) = self.derived.replicas.live.get_mut(&start) else { return };
                if present >= c.window + HOT_WINDOW {
                    c.window = present;
                    c.writes = 0;
                }
                c.written = present;
                c.writes += 1;
                if c.writes > HOT_WRITES {
                    self.replica_leave(start, Evict::CpuHot);
                } else {
                    self.derived.replicas.dirty.insert(page);
                }
            }
            Cause::GpuContent => self.replica_leave(start, Evict::GpuWrite),
            Cause::Mapping => {
                // (The registration is gone: `derived_reach` dropped it.)
                umem::derived::advance(self.cur_seq);
                let shown = self.tm.as_ref().is_some_and(|t| t.m.locate(page as usize).is_some()) && !umem::derived::pending_over(&[(page, PAGE)]);
                if !shown {
                    self.replica_leave(start, Evict::Mapping);
                    return;
                }
                let id = umem::derived::register(umem::derived::Kind::Replica, &[(page, PAGE)]);
                self.derived.by_id.insert(id, Owner::Replica(page));
                let cards = &mut self.derived.replicas;
                if let Some(c) = cards.live.get_mut(&start) {
                    c.regs[((page - c.start) / PAGE) as usize] = Some(id);
                }
                cards.dirty.insert(page);
                cards.stats.refills += 1;
            }
        }
    }

    /// The hazards reported without the backend (buffers with unordered access), taken now.
    pub(crate) fn replica_drain_hazards(&mut self) {
        if !ANY.load(Relaxed) && self.derived.replicas.live.is_empty() {
            return;
        }
        let buffers = std::mem::take(&mut *UAV_BUFFERS.lock().unwrap_or_else(|e| e.into_inner()));
        for (a, l) in buffers {
            self.replica_hazard(a, l, Evict::Unordered);
        }
    }

    /// The dirty pages are uploaded from the window in the setup of the submission being recorded
    /// (before its ops); the copies that left get their views back. Called at the end of
    /// `derived_reach`.
    pub(crate) fn replica_upload_dirty(&mut self) {
        self.replica_drain_hazards();
        self.replica_settle();
        if self.derived.replicas.dirty.is_empty() {
            return;
        }
        let pages: Vec<u64> = std::mem::take(&mut self.derived.replicas.dirty).into_iter().collect();
        let mut regions = vec![];
        for &p in &pages {
            let Some(start) = self.derived.replicas.of_page(p) else { continue };
            let piece = self.derived.replicas.live[&start].piece;
            self.replica_regions(p, PAGE, (piece.buffer, piece.offset + (p - start)), &mut regions);
        }
        let n = pages.len() as u64;
        if self.replica_copies(&regions, None).is_ok() {
            self.derived.replicas.stats.uploads += n;
            self.derived.replicas.stats.uploads_window += n;
        } else {
            // Not recorded: uploaded at the next try (said: the copy would be read stale meanwhile).
            self.note("replicas: an upload was not recorded (retried at the next Execute)", || format!("{n} pages"));
            self.derived.replicas.dirty.extend(pages);
        }
    }

    /// The copy regions from the window's bytes of `[addr, addr + len)` to `dst` (buffer, offset),
    /// split where the window's GPU ranges end.
    fn replica_regions(&self, addr: u64, len: u64, dst: (vk::Buffer, u64), out: &mut Vec<(vk::Buffer, vk::Buffer, vk::BufferCopy)>) -> bool {
        let Some(t) = self.tm.as_ref() else { return false };
        let mut at = 0;
        while at < len {
            let Some(l) = t.m.locate_span((addr + at) as usize, len - at).filter(|l| l.remaining > 0) else { return false };
            let n = l.remaining.min(len - at);
            out.push((l.buffer, dst.0, vk::BufferCopy { src_offset: l.offset, dst_offset: dst.1 + at, size: n }));
            at += n;
        }
        true
    }

    /// Records the copies `regions` in the setup job, between transfer barriers (earlier pieces of
    /// the setup may write the same bytes; the ops after it read them), and for a STRICT sample
    /// (`back`: the readback buffer) a barrier to the host.
    fn replica_copies(&mut self, regions: &[(vk::Buffer, vk::Buffer, vk::BufferCopy)], back: Option<vk::Buffer>) -> Result<(), String> {
        if regions.is_empty() {
            return Ok(());
        }
        let regions = regions.to_vec();
        self.record_setup(|d, cb| unsafe {
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
            d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
            for (src, dst, r) in &regions {
                d.dev.cmd_copy_buffer(cb, *src, *dst, std::slice::from_ref(r));
            }
            let (stage, access) = if back.is_some() { (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ) } else { (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ) };
            let h = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(stage)
                .dst_access_mask(access)];
            d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&h));
        })
    }

    /// The serial the setup recorded now goes with (0: it ran already, not live).
    fn replica_setup_serial(&self) -> u64 {
        if self.live { self.serial + 1 } else { 0 }
    }

    /// At each present (the live loop, after the frame's work): the usage history folded, the
    /// hazards taken, the copies past the limit let go, the selection run, the STRICT sample. Lines
    /// for the log.
    pub fn replica_present(&mut self, present: u64) -> Vec<String> {
        // (The usage history is folded by `card_present`, called first.)
        let mut lines: Vec<String> = vec![];
        self.derived.replicas.present = present;
        if replicas_on() {
            self.derived.replicas.on = true;
        }
        let Some(m) = self.tm.as_ref().map(|t| t.m.clone()) else { return lines };
        if !self.derived.replicas.on {
            return lines;
        }
        self.replica_drain_hazards();
        self.derived.replicas.fold_writes();
        // Past the limit (lowered at run time): the least-used copies go first.
        let limit = LIMIT_MB.get() << 20;
        let mut held: u64 = self.derived.replicas.live.values().map(|c| c.end - c.start).sum();
        if held > limit {
            for (_, s) in self.replica_by_use() {
                if held <= limit {
                    break;
                }
                held -= self.derived.replicas.live.get(&s).map_or(0, |c| c.end - c.start);
                self.replica_leave(s, Evict::Room);
            }
        }
        if replicas_on() && present % SELECT_EVERY == 0 && m.replica_on() {
            self.replica_select(&m, limit);
        }
        self.replica_settle();
        if umem::loud::strict() {
            self.replica_strict(&m, present);
            self.replica_check_views(&[]);
        }
        self.texw.publish();
        let s = &mut self.derived.replicas.stats;
        s.presents_window += 1;
        if present % 300 == 0 {
            lines.push(format!("  replicas: {}", self.replica_line()));
            let s = &mut self.derived.replicas.stats;
            s.uploads_window = 0;
            s.presents_window = 0;
            s.retargeted = [0; 4];
        }
        lines
    }

    /// The live copies by use, least first: (views pointing in + read frames of its pages, start).
    fn replica_by_use(&self) -> Vec<(u64, u64)> {
        let cards = &self.derived.replicas;
        let mut use_of: HashMap<u64, u64> = cards.live.keys().map(|&s| (s, 0)).collect();
        for j in cards.slots.values().filter(|j| j.replica != 0) {
            if let Some(s) = cards.table.start_of(j.replica) {
                *use_of.entry(s).or_default() += 8;
            }
        }
        for (p, b) in crate::usage::history() {
            if let Some(s) = cards.of_page(p * PAGE) {
                *use_of.entry(s).or_default() += u64::from(b.count_ones());
            }
        }
        let mut v: Vec<(u64, u64)> = use_of.into_iter().map(|(s, u)| (u, s)).collect();
        v.sort_unstable();
        v
    }

    /// The selection (module note): new copies made, guarded, registered, filled in the setup job,
    /// and the slots' views they cover written again onto them.
    fn replica_select(&mut self, m: &Arc<umem::Memory>, limit: u64) {
        let present = self.derived.replicas.present;
        self.derived.replicas.held.retain(|_, &mut until| until > present);
        let cand = self.replica_candidates();
        if cand.is_empty() {
            return;
        }
        let mut held: u64 = self.derived.replicas.live.values().map(|c| c.end - c.start).sum();
        let mut made: Vec<u64> = vec![];
        let mut regions = vec![];
        let mut cold: Option<Vec<(u64, u64)>> = None;
        for (_, s, e) in cand {
            if made.len() >= PER_SELECT {
                break;
            }
            let len = e - s;
            if len > BLOCK {
                self.derived.replicas.stats.refused[2] += 1;
                continue;
            }
            // Room by the coldest copies (no view on them, not read lately) when the limit is reached.
            while held + len > limit {
                let c = cold.get_or_insert_with(|| self.replica_by_use().into_iter().filter(|u| u.0 == 0).collect::<Vec<_>>());
                let Some((_, cs)) = c.pop() else { break };
                held -= self.derived.replicas.live.get(&cs).map_or(0, |c| c.end - c.start);
                self.replica_leave(cs, Evict::Room);
            }
            if held + len > limit {
                self.derived.replicas.stats.refused[0] += 1;
                break;
            }
            let mapped = (s..e).step_by(PAGE as usize).all(|p| m.locate(p as usize).is_some()) && !umem::derived::pending_over(&[(s, len)]);
            if !mapped {
                self.derived.replicas.stats.refused[1] += 1;
                self.derived.replicas.hold(s);
                continue;
            }
            let piece = match m.replica_alloc(len) {
                Ok(p) => p,
                Err(Refusal::NoRoom) => {
                    self.derived.replicas.stats.refused[0] += 1;
                    break;
                }
                Err(Refusal::Off) => break,
                Err(Refusal::TooLong) => {
                    self.derived.replicas.stats.refused[2] += 1;
                    continue;
                }
            };
            let mut r = vec![];
            if !self.replica_regions(s, len, (piece.buffer, piece.offset), &mut r) {
                m.replica_free(piece.id, Evict::Mapping);
                self.derived.replicas.stats.refused[3] += 1;
                continue;
            }
            regions.extend(r);
            // Registered page by page, guarded before the fill is recorded (a store is either in the
            // fill or reported after it).
            umem::derived::advance(self.cur_seq);
            let mut regs = vec![];
            for p in (s..e).step_by(PAGE as usize) {
                let id = umem::derived::register(umem::derived::Kind::Replica, &[(p, PAGE)]);
                self.derived.by_id.insert(id, Owner::Replica(p));
                regs.push(Some(id));
                self.derived.replicas.by_page.insert(p, s);
                self.texw.outbox.push((p, PAGE));
            }
            self.derived.replicas.live.insert(s, Replica { start: s, end: e, piece, regs, written: 0, writes: 0, window: present });
            held += len;
            made.push(s);
            let st = &mut self.derived.replicas.stats;
            st.made += 1;
            st.made_bytes += len;
        }
        if made.is_empty() {
            return;
        }
        self.texw.publish();
        if self.replica_copies(&regions, None).is_err() {
            for s in made {
                self.replica_leave(s, Evict::Room);
            }
            return;
        }
        self.derived.replicas.remake_table();
        // The views the slots show now that a new copy covers whole: written again onto it.
        let table = self.derived.replicas.table.clone();
        let n = self.replica_rewrite_slots(|j| j.replica == 0 && crate::derived::resolve::reads(j), |j| table.cover(j.addr, j.len).map(|l| (l.device_address, l.remaining)));
        self.derived.replicas.stats.rewritten_in += n;
    }

    /// Candidate runs, heaviest first: (weight, start, end), 64 KiB aligned (module note).
    fn replica_candidates(&self) -> Vec<(u64, u64, u64)> {
        let cards = &self.derived.replicas;
        // What our work may write, or is the bytes of an image: not copied.
        let mut out: Vec<(u64, u64)> = self.in_place.values().map(|v| (v.0, v.0 + v.1)).collect();
        out.extend(self.texw.gpu_kind.iter().filter_map(|id| self.derived.copy_ranges.get(id)).map(|&(a, l)| (a, a + l)));
        out.extend(cards.slots.values().filter(|j| !crate::derived::resolve::reads(j)).map(|j| (j.addr, j.addr + j.len)));
        out.sort_unstable();
        let mut merged: Vec<(u64, u64)> = vec![];
        for (s, e) in out {
            match merged.last_mut() {
                Some(l) if s <= l.1 => l.1 = l.1.max(e),
                _ => merged.push((s, e)),
            }
        }
        use boxon_vkshader::emit::stores::{BUFFER, IMAGE};
        let page_ok = |p: u64| {
            let k = merged.partition_point(|r| r.0 < p + PAGE);
            !(k > 0 && merged[k - 1].1 > p) && !cards.held.contains_key(&p) && !cards.by_page.contains_key(&p) && !crate::sync::reach::may_reach(IMAGE | BUFFER, p, PAGE)
        };
        let mut ok_memo: HashMap<u64, bool> = HashMap::new();
        let mut all_ok = |s: u64, e: u64| (s..e).step_by(PAGE as usize).all(|p| *ok_memo.entry(p).or_insert_with(|| page_ok(p)));
        // (start, end, weight): whole read views (8 each), steady pages (their read frames).
        let mut ranges: Vec<(u64, u64, u64)> = vec![];
        for j in cards.slots.values().filter(|j| j.replica == 0 && crate::derived::resolve::reads(j)) {
            let (s, e) = (j.addr & !(PAGE - 1), (j.addr + j.len).div_ceil(PAGE) * PAGE);
            if e - s <= BLOCK && all_ok(s, e) {
                ranges.push((s, e, 8));
            }
        }
        for (p, b) in crate::usage::history() {
            let n = b.count_ones();
            if n >= STEADY && all_ok(p * PAGE, p * PAGE + PAGE) {
                ranges.push((p * PAGE, p * PAGE + PAGE, u64::from(n)));
            }
        }
        ranges.sort_unstable();
        let mut runs: Vec<(u64, u64, u64)> = vec![];
        for (s, e, w) in ranges {
            match runs.last_mut() {
                Some(l) if s <= l.2 && e.max(l.2) - l.1 <= BLOCK => {
                    l.2 = l.2.max(e);
                    l.0 += w;
                }
                _ => runs.push((w, s, e)),
            }
        }
        runs.sort_unstable_by(|x, y| y.0.cmp(&x.0).then((y.2 - y.1).cmp(&(x.2 - x.1))).then(x.1.cmp(&y.1)));
        runs
    }

    /// STRICT (module note): the last sample compared once its submission completed and two
    /// presents passed (a store just before it has been reported by then); a new one recorded.
    fn replica_strict(&mut self, _m: &Arc<umem::Memory>, present: u64) {
        if let Some(s) = self.derived.replicas.sample.as_ref()
            && self.completed_serial() >= s.serial
            && present >= s.present + 2
        {
            let s = self.derived.replicas.sample.take().expect("above");
            for (i, &p) in s.pages.iter().enumerate() {
                let cards = &self.derived.replicas;
                let clean = cards.of_page(p).and_then(|st| cards.live.get(&st)).is_some_and(|c| c.written + 1 < s.present) && !cards.dirty.contains(&p);
                if !clean {
                    self.derived.replicas.stats.unchecked += 1;
                    continue;
                }
                // SAFETY: the readback buffer is mapped, 2 * SAMPLES pages; its submission completed.
                let (copy, ram) = unsafe { (std::slice::from_raw_parts((s.ptr + 2 * i * PAGE as usize) as *const u8, PAGE as usize), std::slice::from_raw_parts((s.ptr + (2 * i + 1) * PAGE as usize) as *const u8, PAGE as usize)) };
                self.derived.replicas.stats.checked += 1;
                if let Some(at) = copy.iter().zip(ram).position(|(a, b)| a != b) {
                    self.derived.replicas.stats.differ += 1;
                    let writer = umem::last_gpu_writer(p).map(|w| format!("{w:08x}")).unwrap_or_else(|| "not known (BOXON_PAGE_USAGE shaders name it)".into());
                    let word = |b: &[u8]| u32::from_le_bytes(b[at & !3..(at & !3) + 4].try_into().unwrap());
                    umem::loud::fail("replica differs from title memory", || format!("page {p:#x}, first difference at +{at:#x}: copy {:#010x}, title memory {:#010x}; last shader that stored there by address: {writer}", word(copy), word(ram)));
                    if let Some(st) = self.derived.replicas.of_page(p) {
                        self.replica_leave(st, Evict::Differs);
                    }
                }
            }
            // The buffer is freed at the next retire.
            for t in self.inflight_temps.iter_mut().filter(|t| t.1.iter().any(|b| b.buf == s.buf)) {
                t.0 = 0;
            }
        }
        if self.derived.replicas.sample.is_some() {
            return;
        }
        let cards = &self.derived.replicas;
        let mut pages: Vec<u64> = cards.by_page.keys().copied().filter(|p| !cards.dirty.contains(p)).collect();
        if pages.is_empty() {
            return;
        }
        pages.sort_unstable();
        let start = cards.rotate % pages.len();
        let pages: Vec<u64> = pages.iter().cycle().skip(start).take(SAMPLES.min(pages.len())).copied().collect();
        self.derived.replicas.rotate = start + pages.len();
        let Ok(buf) = self.d.buffer_readback(umem::budget::Account::Staging, 2 * SAMPLES as u64 * PAGE, vk::BufferUsageFlags::TRANSFER_DST) else {
            return;
        };
        let mut regions = vec![];
        for (i, &p) in pages.iter().enumerate() {
            let Some(c) = self.derived.replicas.of_page(p).and_then(|s| self.derived.replicas.live.get(&s)) else { continue };
            let off = c.piece.offset + (p - c.start);
            regions.push((c.piece.buffer, buf.buf, vk::BufferCopy { src_offset: off, dst_offset: 2 * i as u64 * PAGE, size: PAGE }));
            self.replica_regions(p, PAGE, (buf.buf, (2 * i as u64 + 1) * PAGE), &mut regions);
        }
        self.derived.replicas.sample = Some(Sample { serial: self.replica_setup_serial(), present, pages, buf: buf.buf, ptr: buf.ptr as usize });
        // Kept until it was read (then given its retire point), freed at the end at the latest.
        let b = buf.buf;
        self.inflight_temps.push((u64::MAX, vec![buf]));
        if self.replica_copies(&regions, Some(b)).is_err() {
            self.derived.replicas.sample = None;
        }
    }

    /// The replicas' state and counters (the memory contract tests).
    #[doc(hidden)]
    pub fn replica_counts(&self) -> ReplicaCounts {
        let r = &self.derived.replicas;
        let s = &r.stats;
        ReplicaCounts {
            ranges: r.live.len(),
            leaving: r.leaving.len(),
            views: r.slots.values().filter(|j| j.replica != 0).count(),
            made: s.made,
            evicted: s.evicted,
            rewritten_in: s.rewritten_in,
            rewritten_out: s.rewritten_out,
            uploads: s.uploads,
            refills: s.refills,
        }
    }

    /// The memory line's part for the copies (residency.rs `mem_report`): the first slice's under
    /// `UMEM_CARD_REBIND=1`, else the replicas'.
    pub(crate) fn copies_line(&self) -> String {
        if umem::cardcopy::REBIND.get() != 0 { self.card_line() } else { self.replica_line() }
    }

    /// The replicas' part of the memory line.
    pub(crate) fn replica_line(&self) -> String {
        let s = &self.derived.replicas.stats;
        if !replicas_on() && s.made == 0 {
            return "replicas off (UMEM_CARD_COPY_MB 0)".into();
        }
        let u = self.tm.as_ref().map(|t| t.m.replica_stats()).unwrap_or_default();
        let cards = &self.derived.replicas;
        let ev: Vec<String> = (0..EVICT_KINDS).filter(|&k| s.evicted[k] > 0).map(|k| format!("{} {}", EVICT_NAMES[k], s.evicted[k])).collect();
        let bytes: u64 = cards.live.values().map(|c| c.end - c.start).sum();
        let views = cards.slots.values().filter(|j| j.replica != 0).count();
        let frames = s.presents_window.max(1) as f64;
        let r = s.retargeted;
        let w = crate::derived::resolve::WORKER_READS.load(Relaxed);
        format!(
            "replicas (UMEM_CARD_COPY_MB {}): ranges {} ({} pages, {} MiB; memory held {} MiB, retiring {} KiB), made {} ({} MiB); slot views on copies {views}; retargeted per frame lately: descriptors {:.1}, vertex/index {:.1}, root constants {:.1}, copy sources {:.1} (parallel lists' reads since the start {w}); slot views written onto copies {}, back to the window {}; uploads {} pages ({:.1}/frame lately), refilled at remaps {}; evictions by cause: {}; pages held out {}; refused: no room {}, not mapped or changing {}, longer than a block {}, other {}; STRICT samples checked {} (left out, written since {}), differing {}",
            LIMIT_MB.get(),
            cards.live.len(),
            bytes / PAGE,
            bytes >> 20,
            u.held >> 20,
            u.retiring_bytes >> 10,
            s.made,
            s.made_bytes >> 20,
            r[0] as f64 / frames,
            r[1] as f64 / frames,
            r[2] as f64 / frames,
            r[3] as f64 / frames,
            s.rewritten_in,
            s.rewritten_out,
            s.uploads,
            s.uploads_window as f64 / frames,
            s.refills,
            if ev.is_empty() { "none".to_string() } else { ev.join(", ") },
            cards.held.len(),
            s.refused[0],
            s.refused[1],
            s.refused[2],
            s.refused[3],
            s.checked,
            s.unchecked,
            s.differ
        )
    }
}
