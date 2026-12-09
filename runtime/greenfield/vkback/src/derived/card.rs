//! The renderer's side of card-side copies bound into the title window (umem cardcopy.rs; the
//! first slice of docs/xuma/pass-a.md "Card-side copies: implementation plan"), kept off as the
//! window-rebinding path (ARCHITECTURE.md 13.7): it runs only under `UMEM_CARD_REBIND=1`, where
//! `UMEM_CARD_COPY_MB` drives it instead of the replicas (replica.rs). The first slice: which
//! pages get a copy, the copies' fills and uploads in the
//! setup of the submission that follows, their evictions before a write of ours lands, and the
//! STRICT samples. umem owns the copies, their memory and their binds; this file decides and
//! orders.
//!
//! * **Selection** (each `SELECT_EVERY` presents): the pages the card read in at least `STEADY` of
//!   the last 8 frames (usage.rs history: the addresses our recorded work set up for the GPU), less
//!   the pages any recorded op may write (sync/reach.rs: buffers and images in place with unordered
//!   access), the pages under images in place and GPU-written texture copies, and the pages held
//!   out (a write of ours, an eviction: `HOLD` presents, no ping-pong). The most-read first, longer
//!   runs before shorter, within `UMEM_CARD_COPY_MB`, at most `PER_PRESENT` new ones a present.
//! * **Fill and binds**: a copy's guards go up (every view, through texwatch's requests, before its
//!   fill is recorded), its fill is recorded in the setup job, and its binds are queued at the
//!   first present after that submission is published (`umem::Memory::card_enter`, batched there:
//!   one drain a present at most).
//! * **Uploads**: a copy is registered in the derived registry over its views; a write of its bytes
//!   (the guards' `WRITTEN`, exact writers, `wrote_pages`) makes it dirty, and the dirty copies are
//!   uploaded from the page's own memory in the setup of the submission `derived_reach` precedes,
//!   before its ops.
//! * **Evict on write**: a write of ours that may land in a copied page (`derived_gpu_wrote`, an
//!   unordered view or root UAV over it, a buffer or image in place with unordered access over it)
//!   evicts the copy at once, before the submission holding the write: it lands in RAM.
//! * **STRICT** (`VKB_STRICT=1`): at each present a rotating sample of clean copies is read back,
//!   the copy and the page's own memory side by side; a difference is a rule-32 error naming the
//!   page, its views and the last shader that stored there by address (when known). It catches the
//!   stores by computed address this file cannot see.
use super::Owner;
use ash::vk;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Mutex;
use umem::cardcopy::{Evict, Refusal, EVICT_KINDS, EVICT_NAMES, rebind_mb as limit_mb};
use umem::derived::{Cause, DerivedId};

const PAGE: u64 = umem::ledger::PAGE;
/// A page read in at least this many of the last 8 frames is steady.
const STEADY: u32 = 6;
/// Presents a page stays out after an eviction or a write of ours over it (hysteresis).
const HOLD: u64 = 600;
/// Most copies made in one present.
const PER_PRESENT: usize = 256;
/// Selection runs every this many presents.
const SELECT_EVERY: u64 = 8;
/// A copy written more than `HOT_WRITES` times within `HOT_WINDOW` presents goes (the CPU writes
/// it too often for a copy to pay) and is held out.
const HOT_WRITES: u32 = 60;
const HOT_WINDOW: u64 = 60;
/// STRICT: copies compared per sample.
const SAMPLES: usize = 4;
/// Write ranges kept per present, and pages they hold out per present (a bound on the work).
const WRITES_KEPT: usize = 1 << 16;
const HELD_PER_PRESENT: usize = 1 << 16;

/// Copies exist (read without the backend by sync/reach.rs).
static ANY: AtomicBool = AtomicBool::new(false);
/// Buffers with unordered access made since the last look (sync/reach.rs `buffer`).
static UAV_BUFFERS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// A buffer resource with unordered access made over `[addr, addr + len)`: a copy there is evicted
/// before the next Execute's work is recorded (`card_drain_hazards`).
pub(crate) fn uav_buffer(addr: u64, len: u64) {
    if ANY.load(Relaxed) {
        UAV_BUFFERS.lock().unwrap_or_else(|e| e.into_inner()).push((addr, len));
    }
}

struct Copy {
    id: DerivedId,
    views: Vec<u64>,
    /// The serial whose submission holds the fill (0: it ran already).
    fill: u64,
    entered: bool,
    /// The present of the last write report, and the reports in the current window.
    written: u64,
    writes: u32,
    window: u64,
}

struct Sample {
    serial: u64,
    present: u64,
    numbers: Vec<u64>,
    /// The readback buffer (handle, mapped pointer): copy i at `2i` pages, its RAM at `2i + 1`.
    buf: vk::Buffer,
    ptr: usize,
}

#[derive(Default)]
pub(crate) struct Stats {
    pub(crate) made: u64,
    pub(crate) uploads: u64,
    pub(crate) uploads_window: u64,
    pub(crate) presents_window: u64,
    pub(crate) refused: [u64; 4],
    pub(crate) checked: u64,
    pub(crate) unchecked: u64,
    pub(crate) differ: u64,
}

#[derive(Default)]
pub(crate) struct Cards {
    live: HashMap<u64, Copy>,
    /// Every view of a live copy -> its page number.
    by_addr: BTreeMap<u64, u64>,
    dirty: BTreeSet<u64>,
    /// Page address -> the present until which it is not selected.
    held: HashMap<u64, u64>,
    /// Ranges (start, end) a write of ours may land in since the last present.
    writes: Vec<(u64, u64)>,
    present: u64,
    sample: Option<Sample>,
    rotate: usize,
    pub(crate) stats: Stats,
}

impl Cards {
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
}

impl crate::VulkanBackend {
    /// A write of ours may land in `[addr, addr + len)`: the pages are held out of the selection,
    /// and a copy there is evicted now, so that the write lands in RAM (its binds back to RAM go
    /// in the flush the submission holding the write waits for).
    pub(crate) fn card_hazard(&mut self, addr: u64, len: u64, why: Evict) {
        if len == 0 {
            return;
        }
        let first = addr & !(PAGE - 1);
        let end = addr.saturating_add(len);
        let cards = &mut self.derived.cards;
        if limit_mb() != 0 && cards.writes.last() != Some(&(first, end)) && cards.writes.len() < WRITES_KEPT {
            // Held out of the selection at the present (`Cards::fold_writes`).
            cards.writes.push((first, end));
        }
        if cards.by_addr.is_empty() {
            return;
        }
        let hit: BTreeSet<u64> = self.derived.cards.by_addr.range(first..end).map(|(_, &n)| n).collect();
        for n in hit {
            self.card_evict(n, why);
        }
    }

    /// The root UAVs of a draw or dispatch about to be recorded (address only: the page at it).
    pub(crate) fn card_root_uavs(&mut self, stage: frame::backend::Stage, trs: &[crate::shader::Translated]) {
        if limit_mb() == 0 && self.derived.cards.by_addr.is_empty() {
            return;
        }
        for tr in trs {
            for (c, slot) in &tr.roots {
                if *c == 'u'
                    && let Some(a) = self.rec.root_view(stage, *slot).filter(|&a| a != 0)
                {
                    self.card_hazard(a, PAGE, Evict::Unordered);
                }
            }
        }
    }

    /// Evicts copy `n` (umem binds its views back to RAM) and forgets it, held out.
    fn card_evict(&mut self, n: u64, why: Evict) {
        if let Some(t) = self.tm.as_ref() {
            t.m.card_evict(n, why);
        }
        self.card_forget(n, true);
    }

    /// Copy `n` is gone in umem: its registration, guards and records go.
    fn card_forget(&mut self, n: u64, hold: bool) {
        let cards = &mut self.derived.cards;
        let Some(c) = cards.live.remove(&n) else { return };
        cards.dirty.remove(&n);
        for v in &c.views {
            if cards.by_addr.get(v) == Some(&n) {
                cards.by_addr.remove(v);
            }
            if hold {
                cards.hold(*v);
            }
            self.texw.outbox.push((*v, PAGE | crate::texwatch::UNGUARD));
        }
        ANY.store(!cards.live.is_empty(), Relaxed);
        if self.derived.by_id.remove(&c.id).is_some() {
            umem::derived::unregister(c.id);
        }
    }

    /// The derived registry told copy `n` (`derived_reach`): a write of its bytes makes it dirty
    /// (uploaded before the next ops), a write of our own GPU work into it evicts it (it should
    /// have been evicted when the write was recorded), and so does a change of its addresses.
    pub(crate) fn card_told(&mut self, n: u64, cause: Cause) {
        match cause {
            Cause::Content | Cause::PageContent => {
                let present = self.derived.cards.present;
                let Some(c) = self.derived.cards.live.get_mut(&n) else { return };
                if present >= c.window + HOT_WINDOW {
                    c.window = present;
                    c.writes = 0;
                }
                c.written = present;
                c.writes += 1;
                if c.writes > HOT_WRITES {
                    self.card_evict(n, Evict::CpuHot);
                } else {
                    self.derived.cards.dirty.insert(n);
                }
            }
            Cause::GpuContent => self.card_evict(n, Evict::GpuWrite),
            Cause::Mapping => {
                // umem evicts a copy at the mapping change itself: this one should be gone there.
                if self.tm.as_ref().is_some_and(|t| t.m.card_views(n).is_some()) {
                    self.card_evict(n, Evict::Mapping);
                } else {
                    self.card_forget(n, false);
                }
            }
        }
    }

    /// The hazards reported without the backend (buffers with unordered access), and the copies
    /// umem evicted itself (mapping changes), taken now.
    pub(crate) fn card_drain_hazards(&mut self) {
        if !ANY.load(Relaxed) && self.derived.cards.live.is_empty() {
            return;
        }
        let buffers = std::mem::take(&mut *UAV_BUFFERS.lock().unwrap_or_else(|e| e.into_inner()));
        for (a, l) in buffers {
            self.card_hazard(a, l, Evict::Unordered);
        }
        if self.derived.cards.live.is_empty() {
            return;
        }
        let dropped = self.tm.as_ref().map(|t| t.m.card_take_dropped()).unwrap_or_default();
        for (n, _) in dropped {
            // Held out too: an address the title remaps (its page recycler aliases pages every
            // frame) or a page it aliases is not copied again at once (each copy and eviction
            // overwrites a binding: a drain of the queue).
            self.card_forget(n, true);
        }
    }

    /// The dirty copies are uploaded from their pages' own memory in the setup of the submission
    /// that follows (before its ops). Called at the end of `derived_reach`.
    pub(crate) fn card_upload_dirty(&mut self) {
        self.card_drain_hazards();
        if self.derived.cards.dirty.is_empty() {
            return;
        }
        let numbers: Vec<u64> = std::mem::take(&mut self.derived.cards.dirty).into_iter().collect();
        let Some(t) = self.tm.as_ref() else { return };
        let at: Vec<umem::cardcopy::CardFill> = t.m.card_locations(&numbers).into_iter().flatten().collect();
        let n = at.len() as u64;
        if self.card_copies(&at, false).is_ok() {
            self.derived.cards.stats.uploads += n;
            self.derived.cards.stats.uploads_window += n;
        } else {
            // Not recorded: uploaded at the next try (said: the copy would be read stale meanwhile).
            self.note("card copies: an upload was not recorded (retried at the next Execute)", || format!("{n} pages"));
            self.derived.cards.dirty.extend(numbers);
        }
    }

    /// Records 64 KiB copies `src -> dst` of `at` (or `dst -> readback` and `src -> readback` for
    /// a STRICT sample, `back`) in the setup job, behind a transfer barrier (earlier pieces of the
    /// setup may write the same copies).
    fn card_copies(&mut self, at: &[umem::cardcopy::CardFill], back: bool) -> Result<(), String> {
        if at.is_empty() {
            return Ok(());
        }
        let rb = self.derived.cards.sample.as_ref().map(|s| s.buf);
        let at = at.to_vec();
        self.record_setup(|d, cb| unsafe {
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
            d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
            for (i, f) in at.iter().enumerate() {
                if back {
                    let rb = rb.expect("a sample's buffer");
                    d.dev.cmd_copy_buffer(cb, f.dst.0, rb, &[vk::BufferCopy { src_offset: f.dst.1, dst_offset: 2 * i as u64 * PAGE, size: PAGE }]);
                    d.dev.cmd_copy_buffer(cb, f.src.0, rb, &[vk::BufferCopy { src_offset: f.src.1, dst_offset: (2 * i as u64 + 1) * PAGE, size: PAGE }]);
                } else {
                    d.dev.cmd_copy_buffer(cb, f.src.0, f.dst.0, &[vk::BufferCopy { src_offset: f.src.1, dst_offset: f.dst.1, size: PAGE }]);
                }
            }
            if back {
                let h = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&h));
            }
        })
    }

    /// The serial the setup recorded now goes with (0: it ran already, not live).
    fn card_setup_serial(&self) -> u64 {
        if self.live { self.serial + 1 } else { 0 }
    }

    /// At each present (the live loop, after the frame's work): the usage history folded, the
    /// copies umem dropped forgotten, the copies whose fills are published brought in (one batch of
    /// binds), the selection run, the STRICT sample. Lines for the log.
    pub fn card_present(&mut self, present: u64) -> Vec<String> {
        let mut lines: Vec<String> = crate::usage::present().into_iter().collect();
        self.derived.cards.present = present;
        let Some(m) = self.tm.as_ref().map(|t| t.m.clone()) else { return lines };
        if limit_mb() == 0 && self.derived.cards.live.is_empty() {
            return lines;
        }
        self.card_drain_hazards();
        self.derived.cards.fold_writes();
        // Past the limit (lowered at run time): the least-read copies go first.
        let limit = (limit_mb() << 20) / PAGE;
        if self.derived.cards.live.len() as u64 > limit {
            let bits: HashMap<u64, u8> = crate::usage::history().into_iter().collect();
            let mut by: Vec<(u32, u64)> = self.derived.cards.live.iter().map(|(&n, c)| (c.views.iter().map(|v| bits.get(&(v / PAGE)).map_or(0, |b| b.count_ones())).max().unwrap_or(0), n)).collect();
            by.sort_unstable();
            for (_, n) in by.into_iter().take((self.derived.cards.live.len() as u64 - limit) as usize) {
                self.card_evict(n, Evict::Room);
            }
        }
        // Bring in the copies whose fill's submission is published: one batch of binds.
        let published = m.reader_submitted_value();
        let due: Vec<u64> = self.derived.cards.live.iter().filter(|(_, c)| !c.entered && c.fill <= published).map(|(&n, _)| n).collect();
        if !due.is_empty() {
            for (n, r) in due.iter().zip(m.card_enter(&due)) {
                match r {
                    Ok(()) => {
                        if let Some(c) = self.derived.cards.live.get_mut(n) {
                            c.entered = true;
                        }
                    }
                    Err(_) => self.card_forget(*n, false),
                }
            }
        }
        if limit_mb() != 0 && present % SELECT_EVERY == 0 && m.card_on() {
            self.card_select(&m, limit);
        }
        if umem::loud::strict() {
            self.card_strict(&m, present);
        }
        self.texw.publish();
        let s = &mut self.derived.cards.stats;
        s.presents_window += 1;
        if present % 300 == 0 {
            lines.push(format!("  card copies: {}", self.card_line()));
            let s = &mut self.derived.cards.stats;
            s.uploads_window = 0;
            s.presents_window = 0;
        }
        lines
    }

    /// The selection (module note): new copies made, guarded, filled in the setup job.
    fn card_select(&mut self, m: &std::sync::Arc<umem::Memory>, limit: u64) {
        let present = self.derived.cards.present;
        self.derived.cards.held.retain(|_, &mut until| until > present);
        let room = limit.saturating_sub(self.derived.cards.live.len() as u64).min(PER_PRESENT as u64) as usize;
        let history = crate::usage::history();
        let mut steady: Vec<(u64, u32)> = history.iter().filter(|(_, b)| b.count_ones() >= STEADY).map(|&(p, b)| (p, b.count_ones())).collect();
        if steady.is_empty() {
            return;
        }
        steady.sort_unstable();
        // Each page's run of steady neighbours (longer runs first among equals).
        let mut run = vec![1u32; steady.len()];
        let mut i = 0;
        while i < steady.len() {
            let mut j = i + 1;
            while j < steady.len() && steady[j].0 == steady[j - 1].0 + 1 {
                j += 1;
            }
            run[i..j].fill((j - i) as u32);
            i = j;
        }
        // What may be written by our work, or is the bytes of an image: not copied.
        let mut images: Vec<(u64, u64)> = self.in_place.values().map(|v| (v.0, v.0 + v.1)).collect();
        images.extend(self.texw.gpu_kind.iter().filter_map(|id| self.derived.copy_ranges.get(id)).map(|&(a, l)| (a, a + l)));
        images.sort_unstable();
        let under_image = |a: u64| {
            let k = images.partition_point(|r| r.0 < a + PAGE);
            images[..k].iter().rev().take(64).any(|r| r.1 > a)
        };
        let cards = &self.derived.cards;
        let mut cand: Vec<(u32, u32, u64)> = steady
            .iter()
            .zip(&run)
            .map(|(&(p, b), &r)| (b, r, p * PAGE))
            .filter(|&(_, _, a)| !cards.by_addr.contains_key(&a) && !cards.held.contains_key(&a))
            .collect();
        cand.sort_unstable_by(|x, y| y.0.cmp(&x.0).then(y.1.cmp(&x.1)).then(x.2.cmp(&y.2)));
        use boxon_vkshader::emit::stores::{BUFFER, IMAGE};
        let mut made: Vec<umem::cardcopy::CardFill> = vec![];
        let mut room_left = room;
        // Room by the coldest copies (not read in the last 8 frames) when the limit is reached.
        if room_left == 0 && !cand.is_empty() {
            let read: BTreeSet<u64> = history.iter().map(|h| h.0 * PAGE).collect();
            let cold: Vec<u64> = self.derived.cards.live.iter().filter(|(_, c)| c.entered && !c.views.iter().any(|v| read.contains(v))).map(|(&n, _)| n).take(cand.len().min(PER_PRESENT)).collect();
            room_left = cold.len();
            for n in cold {
                self.card_evict(n, Evict::Room);
            }
        }
        for (_, _, a) in cand {
            if made.len() >= room_left {
                break;
            }
            if under_image(a) || crate::sync::reach::may_reach(IMAGE | BUFFER, a, PAGE) {
                self.derived.cards.hold(a);
                continue;
            }
            match m.card_begin(a) {
                Ok(f) => made.push(f),
                Err(Refusal::NoRoom) => {
                    self.derived.cards.stats.refused[0] += 1;
                    break;
                }
                Err(Refusal::Off) => break,
                Err(Refusal::NotShown | Refusal::NotSettled) => self.derived.cards.stats.refused[1] += 1,
                Err(Refusal::Taken) => self.derived.cards.stats.refused[2] += 1,
                Err(_) => self.derived.cards.stats.refused[3] += 1,
            }
        }
        if made.is_empty() {
            return;
        }
        // Registered over their views, guarded before the fill is recorded (a store is either in
        // the fill or reported after it), then filled in the setup job.
        umem::derived::advance(self.cur_seq);
        for f in &made {
            let views = m.card_views(f.number).map(|v| v.0).unwrap_or_default();
            let ranges: Vec<(u64, u64)> = views.iter().map(|&v| (v, PAGE)).collect();
            let id = umem::derived::register(umem::derived::Kind::CardCopy, &ranges);
            self.derived.by_id.insert(id, Owner::Card(f.number));
            for &v in &views {
                self.derived.cards.by_addr.insert(v, f.number);
                self.texw.outbox.push((v, PAGE));
            }
            self.derived.cards.live.insert(f.number, Copy { id, views, fill: u64::MAX, entered: false, written: 0, writes: 0, window: present });
        }
        ANY.store(true, Relaxed);
        self.texw.publish();
        let serial = self.card_setup_serial();
        let ok = self.card_copies(&made, false).is_ok();
        for f in &made {
            if ok {
                m.card_fill_recorded(f.number, serial);
                if let Some(c) = self.derived.cards.live.get_mut(&f.number) {
                    c.fill = serial;
                }
            } else {
                self.card_evict(f.number, Evict::Room);
            }
        }
        self.derived.cards.stats.made += made.len() as u64;
    }

    /// STRICT (module note): the last sample compared once its submission completed and two
    /// presents passed (a store just before it has been reported by then); a new one recorded.
    fn card_strict(&mut self, m: &std::sync::Arc<umem::Memory>, present: u64) {
        if let Some(s) = self.derived.cards.sample.as_ref()
            && self.completed_serial() >= s.serial
            && present >= s.present + 2
        {
            let s = self.derived.cards.sample.take().expect("above");
            for (i, n) in s.numbers.iter().enumerate() {
                let cards = &self.derived.cards;
                let clean = cards.live.get(n).is_some_and(|c| c.entered && c.written + 1 < s.present) && !cards.dirty.contains(n);
                if !clean {
                    self.derived.cards.stats.unchecked += 1;
                    continue;
                }
                // SAFETY: the readback buffer is mapped, 2 * SAMPLES pages; its submission completed.
                let (copy, ram) = unsafe { (std::slice::from_raw_parts((s.ptr + 2 * i * PAGE as usize) as *const u8, PAGE as usize), std::slice::from_raw_parts((s.ptr + (2 * i + 1) * PAGE as usize) as *const u8, PAGE as usize)) };
                self.derived.cards.stats.checked += 1;
                if let Some(at) = copy.iter().zip(ram).position(|(a, b)| a != b) {
                    self.derived.cards.stats.differ += 1;
                    let views = m.card_views(*n).map(|v| v.0).unwrap_or_default();
                    let writer = views.iter().find_map(|&v| umem::last_gpu_writer(v).map(|w| format!("{w:08x}"))).unwrap_or_else(|| "not known (BOXON_PAGE_USAGE shaders name it)".into());
                    let word = |b: &[u8]| u32::from_le_bytes(b[at & !3..(at & !3) + 4].try_into().unwrap());
                    umem::loud::fail("card copy differs from title memory", || format!("page {n:#x}, views {views:x?}, first difference at +{at:#x}: copy {:#010x}, title memory {:#010x}; last shader that stored there by address: {writer}", word(copy), word(ram)));
                    self.card_evict(*n, Evict::GpuWrite);
                }
            }
            // The buffer is freed at the next retire.
            for t in self.inflight_temps.iter_mut().filter(|t| t.1.iter().any(|b| b.buf == s.buf)) {
                t.0 = 0;
            }
        }
        if self.derived.cards.sample.is_some() {
            return;
        }
        let mut entered: Vec<u64> = self.derived.cards.live.iter().filter(|(n, c)| c.entered && !self.derived.cards.dirty.contains(n)).map(|(&n, _)| n).collect();
        if entered.is_empty() {
            return;
        }
        entered.sort_unstable();
        let start = self.derived.cards.rotate % entered.len();
        let numbers: Vec<u64> = entered.iter().cycle().skip(start).take(SAMPLES.min(entered.len())).copied().collect();
        self.derived.cards.rotate = start + numbers.len();
        let at: Vec<umem::cardcopy::CardFill> = m.card_locations(&numbers).into_iter().flatten().collect();
        let Ok(buf) = self.d.buffer_readback(umem::budget::Account::Staging, 2 * SAMPLES as u64 * PAGE, vk::BufferUsageFlags::TRANSFER_DST) else {
            return;
        };
        let numbers: Vec<u64> = at.iter().map(|f| f.number).collect();
        self.derived.cards.sample = Some(Sample { serial: self.card_setup_serial(), present, numbers, buf: buf.buf, ptr: buf.ptr as usize });
        // Kept until it was read (then given its retire point), freed at the end at the latest.
        self.inflight_temps.push((u64::MAX, vec![buf]));
        if self.card_copies(&at, true).is_err() {
            self.derived.cards.sample = None;
        }
    }

    /// The memory line's part (residency.rs `mem_report`).
    pub(crate) fn card_line(&self) -> String {
        let s = &self.derived.cards.stats;
        if limit_mb() == 0 && s.made == 0 {
            return "card copies off (UMEM_CARD_COPY_MB 0)".into();
        }
        let u = self.tm.as_ref().map(|t| t.m.card_stats()).unwrap_or_default();
        let ev: Vec<String> = (0..EVICT_KINDS).filter(|&k| u.evicted[k] > 0).map(|k| format!("{} {}", EVICT_NAMES[k], u.evicted[k])).collect();
        let held = self.derived.cards.held.len();
        format!(
            "card copies (UMEM_CARD_COPY_MB {}): pages copied {} ({} MiB; {} filling, {} retiring; memory held {} MiB), made {}, brought in {}; uploads {} ({:.1} pages/frame lately); evictions by cause: {}; pages held out {held}; refused: no room {}, not settled {}, taken {}, other {}; STRICT samples checked {} (left out, written since {}), differing {}",
            limit_mb(),
            u.bound,
            u.bound * PAGE >> 20,
            u.filling,
            u.retiring,
            u.held >> 20,
            s.made,
            u.entered,
            s.uploads,
            s.uploads_window as f64 / s.presents_window.max(1) as f64,
            if ev.is_empty() { "none".to_string() } else { ev.join(", ") },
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
