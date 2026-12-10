//! Live's slot reads (`SlotRead`s an Execute or a list call brings): the slot cache, the resolve and
//! `write_view`. Moved out of live.rs (AGENTS.md
//! rule 4).

use super::*;

const PARALLEL_SLOTS_MIN: usize = usize::MAX;

/// Canonical sentinel stored in `SlotCache` for any non-view descriptor (`words[0] != VIEW_TAG`).
/// Must be non-zero (`!= [0; 3]`, which `Paged::pages` reserves for unset slots) and distinct from `VIEW_TAG`.
const NON_VIEW_WORDS: [u32; 3] = [1, 0, 0];
const _: () = assert!(frame::views::VIEW_TAG != 1);

#[inline(always)]
fn cache_words_for(words: [u32; 3]) -> [u32; 3] {
    if words[0] == frame::views::VIEW_TAG { words } else { NON_VIEW_WORDS }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChunkItem {
    HitHook { addr: u64, idx: u32 },
    Buf { addr: u64, fidx: u32, words: [u32; 3], index: u32, kind: u32, cbv: bool, twin: bool, buf_addr: u64, len: u64, entry: u32 },
    Null { addr: u64, fidx: Option<u32>, words: [u32; 3] },
    Fallback { slot_idx: u32, hits_before: u64 },
}

pub(super) struct ChunkOut {
    pub(super) items: Vec<ChunkItem>,
    pub(super) hits: u64,
    pub(super) buf_count: usize,
    pub(super) sorted_unique: bool,
    pub(super) first_addr: u64,
    pub(super) last_addr: u64,
}

pub(super) struct SlotPrepSnap<'a> {
    pub(super) slot_cache: crate::slotcache::PagedSnap<'a, [u32; 3]>,
    pub(super) table: &'a ViewTable,
    pub(super) view_heaps: &'a [(u64, u64)],
    pub(super) buffers: &'a HashMap<u64, (u64, u64)>,
    pub(super) read_hooks: &'a crate::slotcache::SlotBits,
    pub(super) image_slots: &'a crate::slotcache::SlotBits,
    pub(super) heap_slots: u32,
    pub(super) strides_cap: u64,
    pub(super) view_align: u64,
    pub(super) fast_aside: bool,
    pub(super) index_slots: bool,
    /// Slots nulled by a supersede (`Live::stale_words`): left to the serial path, whose check
    /// of their words they need.
    pub(super) stale: &'a HashMap<u64, [u32; 3]>,
}

#[inline(always)]
fn slot_index_in(view_heaps: &[(u64, u64)], last_heap: &mut (u64, u64), addr: u64) -> Option<u32> {
    if addr >= last_heap.0 && addr < last_heap.1 {
        return Some(((addr - last_heap.0) >> 5) as u32);
    }
    let &(s, e) = view_heaps.iter().find(|&&(s, e)| addr >= s && addr < e)?;
    *last_heap = (s, e);
    Some(((addr - s) >> 5) as u32)
}

#[inline(always)]
fn pure_fast_idx(snap: &SlotPrepSnap<'_>, fidx: Option<u32>) -> Option<u32> {
    let idx = fidx?;
    if idx < snap.heap_slots
        && u64::from(idx) < snap.strides_cap
        && !snap.image_slots.contains(idx)
        && !snap.read_hooks.contains(idx)
    {
        Some(idx)
    } else {
        None
    }
}

fn prepare_slots_chunk(snap: &SlotPrepSnap<'_>, slots: &[SlotRead], base_idx: usize) -> ChunkOut {
    let mut last_heap = (0u64, 0u64);
    let mut hits = 0u64;
    let mut buf_count = 0usize;
    let mut sorted_unique = true;
    let mut prev_addr = 0u64;
    let mut items = Vec::new();
    let n = slots.len();
    let first_addr = slots.first().map_or(0, |r| r.addr);
    let last_addr = slots.last().map_or(0, |r| r.addr);

    for i in 0..n {
        if i + 12 < n {
            snap.slot_cache.prefetch(unsafe { slots.get_unchecked(i + 12).addr });
        }
        let r = unsafe { slots.get_unchecked(i) };
        if r.addr & DEDUPED != 0 {
            sorted_unique = false;
            items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            continue;
        }
        if i > 0 && r.addr <= prev_addr {
            sorted_unique = false;
        }
        prev_addr = r.addr;

        if !snap.stale.is_empty() && snap.stale.contains_key(&r.addr) {
            items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            continue;
        }
        let (hit, fidx) = snap.slot_cache.fast_holds(r.addr, cache_words_for(r.words));
        if hit {
            hits += 1;
            if !snap.index_slots {
                match fidx {
                    Some(idx) => {
                        if snap.read_hooks.contains(idx) {
                            items.push(ChunkItem::HitHook { addr: r.addr, idx });
                        }
                    }
                    None => {
                        if let Some(idx) = slot_index_in(snap.view_heaps, &mut last_heap, r.addr) {
                            if snap.read_hooks.contains(idx) {
                                items.push(ChunkItem::HitHook { addr: r.addr, idx });
                            }
                        }
                    }
                }
            }
            continue;
        }

        if r.words[0] != frame::views::VIEW_TAG {
            items.push(ChunkItem::Null { addr: r.addr, fidx, words: r.words });
            continue;
        }
        if let Some((address, size)) = frame::views::decode_constant_words(r.words) {
            if snap.fast_aside && address != 0 && address % snap.view_align == 0 {
                if let Some(idx) = pure_fast_idx(snap, fidx) {
                    buf_count += 1;
                    items.push(ChunkItem::Buf {
                        addr: r.addr,
                        fidx: idx,
                        words: r.words,
                        index: idx,
                        kind: 0,
                        cbv: true,
                        twin: false,
                        buf_addr: address,
                        len: u64::from(size),
                        entry: 0,
                    });
                    continue;
                }
            }
            items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            continue;
        }

        match snap.table.resolve_ref(r.words) {
            frame::views::ResolvedRef::Placed { unordered, resource, rest, address }
                if rest[1] != crate::viewdesc::SRV_STRUCTURE && resource[0] == 1 =>
            {
                if snap.fast_aside && address != 0 && address % snap.view_align == 0 {
                    if let Some(idx) = pure_fast_idx(snap, fidx) {
                        let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                        let desc: [u32; 10] = rest[..10].try_into().unwrap();
                        let (first, num, stride, raw0) = crate::viewdesc::buffer(!unordered, &desc);
                        let raw = raw0 || desc[0] == 39;
                        if first == 0 && (raw || (stride != 0 && desc[0] == 0)) {
                            let (esize, entry) = if raw { (4u64, 1u32) } else { (u64::from(stride), stride) };
                            let len = num.saturating_mul(esize).min(rsize);
                            let kind = if unordered { 1 } else { 0 };
                            buf_count += 1;
                            items.push(ChunkItem::Buf {
                                addr: r.addr,
                                fidx: idx,
                                words: r.words,
                                index: idx,
                                kind,
                                cbv: false,
                                twin: true,
                                buf_addr: address,
                                len,
                                entry,
                            });
                            continue;
                        }
                    }
                }
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(&frame::views::View::Constant { address, size }) => {
                if snap.fast_aside && address != 0 && address % snap.view_align == 0 {
                    if let Some(idx) = pure_fast_idx(snap, fidx) {
                        buf_count += 1;
                        items.push(ChunkItem::Buf {
                            addr: r.addr,
                            fidx: idx,
                            words: r.words,
                            index: idx,
                            kind: 0,
                            cbv: true,
                            twin: false,
                            buf_addr: address,
                            len: u64::from(size),
                            entry: 0,
                        });
                        continue;
                    }
                }
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { resource, desc: Some(d) })
                if d[1] == 1 =>
            {
                if snap.fast_aside {
                    if let (Some(idx), Some(&(base, rsize))) = (pure_fast_idx(snap, fidx), snap.buffers.get(resource)) {
                        let (first, num, stride, raw) = crate::viewdesc::buffer(true, d);
                        if raw || (stride != 0 && d[0] == 0) {
                            let (esize, entry) = if raw { (4u64, 1u32) } else { (u64::from(stride), stride) };
                            if let Some(off) = first.checked_mul(esize) {
                                if let Some(at) = base.checked_add(off) {
                                    if at != 0 && at % snap.view_align == 0 {
                                        let len = num.saturating_mul(esize).min(rsize.saturating_sub(off));
                                        buf_count += 1;
                                        items.push(ChunkItem::Buf {
                                            addr: r.addr,
                                            fidx: idx,
                                            words: r.words,
                                            index: idx,
                                            kind: 0,
                                            cbv: false,
                                            twin: true,
                                            buf_addr: at,
                                            len,
                                            entry,
                                        });
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Unordered { resource, desc: Some(d), .. })
                if d[1] == 1 =>
            {
                if snap.fast_aside {
                    if let (Some(idx), Some(&(base, rsize))) = (pure_fast_idx(snap, fidx), snap.buffers.get(resource)) {
                        let (first, num, stride, raw) = crate::viewdesc::buffer(false, d);
                        if raw || (stride != 0 && d[0] == 0) {
                            let (esize, entry) = if raw { (4u64, 1u32) } else { (u64::from(stride), stride) };
                            if let Some(off) = first.checked_mul(esize) {
                                if let Some(at) = base.checked_add(off) {
                                    if at != 0 && at % snap.view_align == 0 {
                                        let len = num.saturating_mul(esize).min(rsize.saturating_sub(off));
                                        buf_count += 1;
                                        items.push(ChunkItem::Buf {
                                            addr: r.addr,
                                            fidx: idx,
                                            words: r.words,
                                            index: idx,
                                            kind: 1,
                                            cbv: false,
                                            twin: true,
                                            buf_addr: at,
                                            len,
                                            entry,
                                        });
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Stale => {
                items.push(ChunkItem::Null { addr: r.addr, fidx, words: r.words });
            }
            _ => {
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
        }
    }

    ChunkOut { items, hits, buf_count, sorted_unique, first_addr, last_addr }
}

pub(super) fn prepare_slots_parallel(snap: &SlotPrepSnap<'_>, slots: &[SlotRead], threads: usize) -> Vec<ChunkOut> {
    let n_chunks = threads.clamp(1, 4).min(slots.len().div_ceil(256).max(1));
    if n_chunks <= 1 {
        return vec![prepare_slots_chunk(snap, slots, 0)];
    }
    let chunk_len = slots.len().div_ceil(n_chunks);
    let mut ranges = Vec::with_capacity(n_chunks);
    let mut start = 0;
    while start < slots.len() {
        let end = (start + chunk_len).min(slots.len());
        ranges.push((start, end));
        start = end;
    }
    let (first, rest) = ranges.split_first().unwrap();
    std::thread::scope(|s| {
        let handles: Vec<_> = rest
            .iter()
            .map(|&(a, b)| s.spawn(move || prepare_slots_chunk(snap, &slots[a..b], a)))
            .collect();
        let mut out = Vec::with_capacity(ranges.len());
        out.push(prepare_slots_chunk(snap, &slots[first.0..first.1], first.0));
        for h in handles {
            out.push(h.join().expect("slot prep worker panicked"));
        }
        out
    })
}

/// Sampled cost of the serial slot path by what a slot turned out to be (profile labels
/// `SLOT_KINDS`): one slot in 64 is timed, its time counted 64 times, every slot counted.
const SLOT_KINDS: [&str; 11] = [
    "live:   slot kind: unclassified (sampled x64)",
    "live:   slot kind: cache hit (sampled x64)",
    "live:   slot kind: not a view (sampled x64)",
    "live:   slot kind: constant view in the record (sampled x64)",
    "live:   slot kind: placed buffer view (sampled x64)",
    "live:   slot kind: placed texture view (sampled x64)",
    "live:   slot kind: buffer view of a resource (sampled x64)",
    "live:   slot kind: texture view of a resource (sampled x64)",
    "live:   slot kind: stale record (sampled x64)",
    "live:   slot kind: slow path (sampled x64)",
    "live:   slot kind: expanded on the card, or a row written (sampled x64)",
];

thread_local! {
    static SLOT_SAMPLES: std::cell::Cell<[(u64, u64); 11]> = const { std::cell::Cell::new([(0, 0); 11]) };
}

/// One slot's kind and, for one in 64, its time (`SLOT_KINDS`), added when the slot is done.
struct SlotTimer {
    t0: Option<std::time::Instant>,
    kind: usize,
}

impl Drop for SlotTimer {
    fn drop(&mut self) {
        if self.t0.is_some() {
            // (A cache hit is its own kind's time: no steps.)
            if self.kind != 1 {
                crate::slotwrite::lap(8);
            }
            crate::slotwrite::lap_start(false);
        }
        let ns = self.t0.map_or(0, |t| t.elapsed().as_nanos() as u64 * 64);
        SLOT_SAMPLES.with(|c| {
            let mut a = c.get();
            a[self.kind].0 += ns;
            a[self.kind].1 += 1;
            c.set(a);
        });
    }
}

/// The view-table entry and generation a slot's words name (kind 0), for the entry cache.
#[inline]
fn table_entry(words: [u32; 3]) -> Option<(u32, u32)> {
    (words[0] == frame::views::VIEW_TAG && words[2] >> 30 == 0).then_some((words[1], words[2]))
}

fn has_duplicates_or_deduped(slots: &[SlotRead]) -> bool {
    let mut seen = crate::fx::HashSet::with_capacity_and_hasher(slots.len(), Default::default());
    for r in slots {
        if r.addr & DEDUPED != 0 || !seen.insert(r.addr) {
            return true;
        }
    }
    false
}

impl Live {
    /// The slots the backend did not write as their words say leave the cache (`uncache`); those
    /// nulled by a supersede leave it too and their words are remembered (`stale_words`).
    #[inline]
    fn forget_slots(&mut self) {
        if !self.be.xp_left.is_empty() {
            // Pass B v2: the slots whose record names a row that left the card are read again
            // through the renderer (a scan of the cache: a rare event, counted).
            let left = std::mem::take(&mut self.be.xp_left);
            let n = self.slot_cache.forget_where(|w| w[0] == frame::views::VIEW_TAG && left.iter().any(|&(e, g)| w[1] == e && w[2] == g));
            self.be.xp_uncached(n);
        }
        if self.be.superseded.is_empty() && self.be.uncache.is_empty() {
            return;
        }
        // (Those first: their words are read from the cache.)
        for a in self.be.superseded.drain(..) {
            let words = self.slot_cache.get(a);
            if words[0] == frame::views::VIEW_TAG {
                self.stale_words.insert(a, words);
                self.slot_cache.remove(a);
            }
        }
        for a in self.be.uncache.drain(..) {
            self.slot_cache.remove(a);
        }
    }

    /// The slots to write again at this Execute, with the words title memory holds now: those
    /// refused for want of texture room now there is room, those held back for a new image, and
    /// those left null for a cause that can pass whose retry is due
    /// (`VulkanBackend::take_retry_slots`).
    pub(super) fn retry_slot_reads(&mut self) -> Vec<SlotRead> {
        let retry = self
            .be
            .take_retry_slots()
            .into_iter()
            .filter_map(|addr| {
                // Pass B: a view-table entry's virtual slot is no title memory; its record is the
                // entry's, from the view table. (Until 2026-12-07 it was read as title memory, not
                // readable, and dropped: an entry whose image went under it, or was not there yet
                // when the entry was made, stayed null for the rest of the run.)
                let words: [u32; 3] = if let Some(e) = self.be.row_entry(addr) {
                    match self.table.entries.get(e as usize) {
                        Some(&(_, generation)) if generation >> 30 == 0 => [frame::views::VIEW_TAG, e, generation],
                        _ => {
                            self.be.retry_dropped(addr, "view-table entry to write again is no longer in the table (left as it is)");
                            return None;
                        }
                    }
                } else {
                    let mut b = [0u8; 12];
                    if !peek_small(addr, &mut b) {
                        // Counted (rule 5; dropped without a word until 2026-11-28).
                        self.be.retry_dropped(addr, "slot to write again is no longer readable title memory (left as it is)");
                        return None;
                    }
                    std::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
                };
                let gone_res = match self.table.resolve_ref(words) {
                    frame::views::ResolvedRef::Borrowed(
                        frame::views::View::Shader { resource, .. }
                        | frame::views::View::Unordered { resource, .. },
                    ) if *resource != 0 => Some(*resource),
                    _ => None,
                };
                if gone_res.is_some_and(|res| self.objects.latest(res).is_some_and(|o| o.gone.is_some())) {
                    self.be.retry_dropped(addr, "slot to write again names a destroyed resource (left as it is)");
                    return None;
                }
                Some(SlotRead { addr, words })
            })
            .collect();
        // (The retries that came due are uncached by `take_retry_slots`: out of the cache before
        // they are read, or the read is a cache hit and writes nothing.)
        self.forget_slots();
        retry
    }

    /// `XUMA_TEXPRESENCE`: a list call's slot reads, after its slot writes (mattrack/texpresence.rs).
    #[inline]
    pub(super) fn texp_call(&mut self, entry: u16, slots: &[SlotRead]) {
        if crate::mattrack::texpresence::on() {
            let stale = &self.stale_words;
            self.be.texp_reads(entry, slots, &self.table, |a| stale.contains_key(&a));
        }
    }

    pub(super) fn slot_reads(&mut self, slots: &[SlotRead], seq: u64) {
        if slots.is_empty() {
            return;
        }
        self.be.mattrack_slots(slots);
        // C9.4: the records calls read are compared again when their submission completes
        // (slotstable.rs). Slots an Execute brings by index are no call's reads.
        if !self.be.index_slots && crate::slotstable::mode() != crate::slotstable::Mode::Off {
            let virt_lo = crate::VIRT_SLOTS - u64::from(crate::VIEWS_AT) * 32;
            let (be, table) = (&self.be, &self.table);
            crate::slotstable::read(be.serial + 1, slots, |a| a < virt_lo && be.slot_index(a).is_some(), |e| table.entries.get(e as usize).map(|x| x.1));
        }
        let t0 = crate::tick::Tick::now();
        // Latency trace: the split of a slot read pass that made images (`imgbatch`, image-create).
        let before = (crate::lat::on() && self.be.index_slots).then(|| (self.be.prof_snap(), crate::lat::thread_usage()));
        self.slot_reads_inner(slots, seq);
        let samples = SLOT_SAMPLES.with(|c| c.replace([(0, 0); 11]));
        for (k, &(ns, n)) in samples.iter().enumerate() {
            if n > 0 {
                self.be.pf_add_n(SLOT_KINDS[k], std::time::Duration::from_nanos(ns), n);
            }
        }
        for (k, (ns, n)) in crate::slotwrite::lap_take().into_iter().enumerate() {
            if n > 0 {
                self.be.pf_add_n(crate::slotwrite::LAP_STAGES[k], std::time::Duration::from_nanos(ns), n);
            }
        }
        if let Some((snap, use0)) = before {
            let wall = t0.elapsed();
            crate::lat::split_line("imgbatch", "be:  of which placed image creation (write_view)", 20, slots.len(), &snap, &self.be.prof_snap(), wall, use0);
        }
        // (Two labels: the slots an Execute brings, picked by index, are most of the writes.)
        self.be.pf(if self.be.index_slots { "live: slot_reads at Execute (index slots)" } else { "live: slot_reads in lists (resolve, cache, write_view)" }, t0);
    }

    fn slot_reads_inner(&mut self, slots: &[SlotRead], seq: u64) {
        self.ev_counts[4] += slots.len() as u64;
        if self.trace.is_none() && self.be.direct {
            // (The title's heap: the entries' virtual range is larger than it and would take the
            // flat range, leaving every title slot on the paged path.)
            if let Some((s, e)) = self.be.largest_title_view_heap() {
                self.slot_cache.set_fast_range(s, e);
            }
            // Pass B v2 step F: the route scan takes the records of ready rows; the rest goes on.
            let scanned: Vec<SlotRead>;
            let slots = if self.be.index_slots && self.be.slot_expand() && self.be.watch.is_none() && self.be.slot_dbg.is_empty() {
                match self.xp_scan(slots) {
                    Some(rest) => {
                        scanned = rest;
                        &scanned[..]
                    }
                    None => slots,
                }
            } else {
                slots
            };
            if slots.is_empty() {
                return;
            }
            // An Execute's slots picked by index are one reading of title memory: a slot read twice
            // there holds the same words, and no hook runs on them (`slot_read_hooks`). Only the
            // last read of each address is kept, so the batch takes the parallel path.
            let deduped: Vec<SlotRead>;
            let slots = if self.be.index_slots && slots.len() >= PARALLEL_SLOTS_MIN && !slots.iter().any(|r| r.addr & DEDUPED != 0) && has_duplicates_or_deduped(slots) {
                let mut seen = crate::fx::HashSet::with_capacity_and_hasher(slots.len(), Default::default());
                let mut v: Vec<SlotRead> = slots.iter().rev().filter(|r| seen.insert(r.addr)).cloned().collect();
                v.reverse();
                deduped = v;
                &deduped[..]
            } else {
                slots
            };
            if slots.len() >= PARALLEL_SLOTS_MIN
                && self.be.live
                && self.be.watch.is_none()
                && self.be.slot_dbg.is_empty()
            {
                let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(2, 4);
                let fast_aside = self.be.can_fast_aside_buf();
                self.be.stride_zeros_owed();
                let tp = crate::tick::Tick::now();
                let chunks = {
                    let snap = SlotPrepSnap {
                        slot_cache: self.slot_cache.snap(),
                        table: &self.table,
                        view_heaps: &self.be.view_heaps,
                        buffers: &self.be.buffers,
                        read_hooks: &self.be.read_hooks,
                        image_slots: &self.be.image_slots,
                        heap_slots: self.be.cfg.heap_slots,
                        strides_cap: self.be.non_null_slots.bit_cap(),
                        view_align: self.be.view_align(),
                        fast_aside,
                        index_slots: self.be.index_slots,
                        stale: &self.stale_words,
                    };
                    prepare_slots_parallel(&snap, slots, threads)
                };
                self.be.pf("live:  slot reads: prepare (parallel decode)", tp);
                // How the slots read went (count only): cache hits, buffer views on the fast path,
                // non-views, and records left to the serial path (textures, placed views...).
                let mut n = [0u64; 4];
                for c in &chunks {
                    n[0] += c.hits;
                    for it in &c.items {
                        match it {
                            ChunkItem::Buf { .. } => n[1] += 1,
                            ChunkItem::Null { .. } => n[2] += 1,
                            ChunkItem::Fallback { .. } => n[3] += 1,
                            ChunkItem::HitHook { .. } => {}
                        }
                    }
                }
                self.be.pf_count_n("live:  slot reads: cache hits (count only)", n[0]);
                self.be.pf_count_n("live:  slot reads: buffer views, fast path (count only)", n[1]);
                self.be.pf_count_n("live:  slot reads: not views (count only)", n[2]);
                self.be.pf_count_n("live:  slot reads: to the serial path, textures and others (count only)", n[3]);
                let mut all_sorted_unique = chunks.iter().all(|c| c.sorted_unique);
                if all_sorted_unique {
                    for w in chunks.windows(2) {
                        if w[0].last_addr >= w[1].first_addr {
                            all_sorted_unique = false;
                            break;
                        }
                    }
                }
                if all_sorted_unique || !has_duplicates_or_deduped(slots) {
                    let tc = crate::tick::Tick::now();
                    self.commit_prepared_chunks(slots, &chunks, seq);
                    self.be.pf("live:  slot reads: commit (serial: caches, writes, jobs)", tc);
                    return;
                }
            }
            let batch = slots.len() >= 256 && self.be.live;
            if batch {
                self.be.begin_aside_batch();
            }
            let (ts, c0) = (crate::tick::Tick::now(), crate::lat::cpu_start());
            self.slot_reads_fast_serial(slots, seq);
            self.be.pf("live:  slot reads: serial path (duplicates or small batches)", ts);
            self.be.pf_cpu("cpu: live:  slot reads: serial path", c0);
            if batch {
                self.be.flush_aside_batch();
            }
            return;
        }
        for r in slots {
            self.slot_read_one(r, seq);
        }
    }

    fn commit_prepared_chunks(&mut self, slots: &[SlotRead], chunks: &[ChunkOut], seq: u64) {
        self.be.begin_aside_batch();
        let total_bufs: usize = chunks.iter().map(|c| c.buf_count).sum();
        self.be.aside.get_mut().reserve_sharded(total_bufs.div_ceil(4));
        let base_rep0 = self.be.base_replaced;
        let mut hits = 0u64;
        let mut bailed_at: Option<usize> = None;

        'outer: for chunk in chunks {
            let items = &chunk.items;
            let m = items.len();
            for (ii, item) in items.iter().enumerate() {
                if ii + 8 < m {
                    let na = match items[ii + 8] {
                        ChunkItem::Buf { addr, .. } | ChunkItem::Null { addr, .. } | ChunkItem::HitHook { addr, .. } => addr,
                        ChunkItem::Fallback { slot_idx, .. } => slots[slot_idx as usize].addr,
                    };
                    self.slot_cache.prefetch(na);
                    self.be.view_addr.prefetch(na);
                }
                match *item {
                    ChunkItem::HitHook { addr, idx } => {
                        self.be.slot_read_at_index(addr, idx);
                    }
                    ChunkItem::Buf { addr, fidx, words, index, kind, cbv, twin, buf_addr, len, entry } => {
                        if self.be.stride_owed.is_some() {
                            self.be.stride_zeros_owed();
                        }
                        if self.be.slot_expand() {
                            self.be.xp_cpu_write(index);
                        }
                        self.be.view_addr.insert_at(addr, Some(fidx), buf_addr);
                        let entry_opt = if cbv {
                            self.be.buffer_slots.remove(index).then_some(0)
                        } else {
                            self.be.buffer_slots.insert(index);
                            Some(entry)
                        };
                        self.be.non_null_slots.insert(index);
                        let mut job = crate::descjob::BufJob { index, kind, cbv, twin, addr: buf_addr, len, texel: None, entry: entry_opt, replica: 0, replica_len: 0 };
                        self.be.replica_buf_job(&mut job);
                        self.be.aside.get_mut().push_buf_sharded(job);
                        self.be.slot_writes.0 += 1;
                        if !self.be.slot_retry.is_empty() {
                            if let Some(tries) = self.be.slot_retry.done(addr) {
                                self.be.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                            }
                        }
                        self.be.hot_counts.inc_write_view();
                        self.slot_cache.insert_at(addr, Some(fidx), words);
                    }
                    ChunkItem::Null { addr, fidx, words } => {
                        if self.be.write_not_a_view_slot(addr, fidx, words) {
                            self.slot_cache.insert_at(addr, fidx, cache_words_for(words));
                        }
                    }
                    ChunkItem::Fallback { slot_idx, hits_before } => {
                        // Only a supersede this read made (new superseded slots) or a replaced base
                        // makes the rest of the prepared items stale.
                        let stale0 = self.stale_words.len();
                        self.slot_read_one(&slots[slot_idx as usize], seq);
                        if self.stale_words.len() > stale0 || self.be.base_replaced != base_rep0 {
                            hits += hits_before;
                            bailed_at = Some(slot_idx as usize + 1);
                            break 'outer;
                        }
                    }
                }
            }
            hits += chunk.hits;
        }
        self.be.flush_aside_batch();
        self.ev_counts[6] += hits;
        if let Some(next) = bailed_at {
            if next < slots.len() {
                self.slot_reads_fast_serial(&slots[next..], seq);
            }
        }
    }

    fn slot_reads_fast_serial(&mut self, slots: &[SlotRead], seq: u64) {
        {
            let index_slots = self.be.index_slots;
            let view_align = self.be.view_align();
            let mut stale_empty = self.stale_words.is_empty();
            let mut fast_aside = self.be.can_fast_aside_buf();
            let n = slots.len();
            let mut hits = 0u64;
            let skip = crate::direct_skip();
            let expand = self.be.slot_expand();
            let virt_lo = crate::VIRT_SLOTS - u64::from(crate::VIEWS_AT) * 32;
            for i in 0..n {
                if i + 12 < n {
                    let next_addr = unsafe { slots.get_unchecked(i + 12).addr };
                    self.slot_cache.prefetch(next_addr);
                    if index_slots {
                        self.be.view_addr.prefetch(next_addr);
                    }
                }
                let r = unsafe { slots.get_unchecked(i) };
                let mut tm = SlotTimer { t0: (r.addr >> 5 & 63 == 0).then(std::time::Instant::now), kind: 0 };
                crate::slotwrite::lap_start(tm.t0.is_some());
                // Pass B step 2: a title view-heap slot naming a view-table entry is not written;
                // an in-list read runs the hooks on the entry's own index.
                if skip {
                    let a = r.addr & !DEDUPED;
                    if let Some(e) = crate::direct_entry(r.words)
                        && a < virt_lo
                        && let Some(idx) = self.be.slot_index(a)
                    {
                        if self.be.slot_holds(idx) {
                            self.be.slot_given_to_entry(idx);
                            self.slot_cache.remove(a);
                            DIRECT_LET_GO.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        let vi = crate::VIEWS_AT + e;
                        let virt = crate::VIRT_SLOTS + u64::from(e) * 32;
                        if !index_slots && self.be.read_hooks.contains(vi) {
                            self.be.slot_read_at_index(virt, vi);
                        }
                        // The slot is not written, yet the host still answers the view-address
                        // words of a table (vkshader `USER_VIEW_ADDRESS`, draw.rs) by slot
                        // address: the entry's address stands at the title slot. (Until
                        // 2026-12-07 a skipped slot kept the address of what it showed before,
                        // or 0: a buffer view read by address through a fixed table place read
                        // other memory.)
                        let at = self.be.view_addr.get(virt);
                        if self.be.view_addr.get(a) != at {
                            self.be.view_addr.insert(a, at);
                        }
                        DIRECT_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        continue;
                    }
                    // Pass B item 2: a constant buffer view named whole, or a raw or structured
                    // view of placed memory: the shaders read it by address from the record, the
                    // host writes nothing (no descriptor, no stride, no copy of an unaligned view).
                    if crate::record_by_address(r.words, &self.be.shape_direct)
                        && a < virt_lo
                        && let Some(idx) = self.be.slot_index(a)
                    {
                        if self.be.slot_holds(idx) {
                            self.be.slot_given_to_entry(idx);
                            self.slot_cache.remove(a);
                            DIRECT_LET_GO.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        DIRECT_BY_ADDRESS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        continue;
                    }
                }
                if r.addr & DEDUPED == 0 {
                    let cw = cache_words_for(r.words);
                    let (hit, fidx) = self.slot_cache.fast_holds(r.addr, cw);
                    if hit {
                        tm.kind = 1;
                        hits += 1;
                        match fidx {
                            Some(idx) => {
                                if self.be.read_hooks.contains(idx) {
                                    self.be.slot_read_at_index(r.addr, idx);
                                }
                            }
                            None => self.be.slot_read_at(r.addr),
                        }
                        continue;
                    }
                    crate::slotwrite::lap(0);
                    // Pass B v2: the record of a view-table entry is expanded on the card from the
                    // entry's row (expand.rs); what the card does not take falls through.
                    if expand && r.words[0] == frame::views::VIEW_TAG && r.words[2] >> 30 == 0 {
                        let done = self.xp_try(r, fidx, seq);
                        stale_empty = self.stale_words.is_empty();
                        fast_aside = self.be.can_fast_aside_buf();
                        if done {
                            tm.kind = 10;
                            continue;
                        }
                    }
                    // Only a slot nulled by a supersede (`stale_words`) needs the slow path's check
                    // of its words; every other slot takes the fast path, whatever that map holds.
                    if stale_empty || !self.stale_words.contains_key(&r.addr) {
                        if r.words[0] != frame::views::VIEW_TAG {
                            tm.kind = 2;
                            if self.be.write_not_a_view_slot(r.addr, fidx, r.words) {
                                self.slot_cache.insert_at(r.addr, fidx, NON_VIEW_WORDS);
                                continue;
                            }
                        } else if let Some((address, size)) = frame::views::decode_constant_words(r.words) {
                            tm.kind = 3;
                            if fast_aside && address != 0 && address % view_align == 0 {
                                if let Some(idx) = fidx {
                                    if self.be.write_aligned_buf_aside(r.addr, idx, 0, true, false, address, u64::from(size), 0) {
                                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        continue;
                                    }
                                }
                            }
                            if self.be.write_constant_slot(r.addr, fidx, address, size) {
                                self.slot_cache.insert_at(r.addr, fidx, r.words);
                                continue;
                            }
                        } else {
                            enum MissAct {
                                Const(u64, u32),
                                PlacedBuf(bool, u64, u64, [u32; 10]),
                                PlacedTex(bool, [u32; 14], [u32; 14], u64),
                                ResBuf(bool, u64, [u32; 10]),
                                ResTex(bool, u64, [u32; 10]),
                                Stale,
                                Slow,
                            }
                            let act = match self.table.resolve_ref(r.words) {
                                frame::views::ResolvedRef::Placed { unordered, resource, rest, address }
                                    if rest[1] != crate::viewdesc::SRV_STRUCTURE =>
                                {
                                    if resource[0] == 1 {
                                        let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                                        let desc: [u32; 10] = rest[..10].try_into().unwrap();
                                        MissAct::PlacedBuf(unordered, address, rsize, desc)
                                    } else {
                                        MissAct::PlacedTex(unordered, *resource, *rest, address)
                                    }
                                }
                                frame::views::ResolvedRef::Borrowed(&frame::views::View::Constant { address, size }) => {
                                    MissAct::Const(address, size)
                                }
                                frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { resource, desc: Some(d) })
                                    if d[1] != crate::viewdesc::SRV_STRUCTURE =>
                                {
                                    if d[1] == 1 { MissAct::ResBuf(true, *resource, *d) } else { MissAct::ResTex(true, *resource, *d) }
                                }
                                frame::views::ResolvedRef::Borrowed(frame::views::View::Unordered { resource, desc: Some(d), .. })
                                    if d[1] != crate::viewdesc::SRV_STRUCTURE =>
                                {
                                    if d[1] == 1 { MissAct::ResBuf(false, *resource, *d) } else { MissAct::ResTex(false, *resource, *d) }
                                }
                                frame::views::ResolvedRef::Stale => MissAct::Stale,
                                _ => MissAct::Slow,
                            };
                            tm.kind = match act {
                                MissAct::Const(..) => 3,
                                MissAct::PlacedBuf(..) => 4,
                                MissAct::PlacedTex(..) => 5,
                                MissAct::ResBuf(..) => 6,
                                MissAct::ResTex(..) => 7,
                                MissAct::Stale => 8,
                                MissAct::Slow => 9,
                            };
                            crate::slotwrite::lap(1);
                            match act {
                                MissAct::PlacedBuf(unordered, address, rsize, desc) => {
                                    if fast_aside && address != 0 && address % view_align == 0 {
                                        if let Some(idx) = fidx {
                                            let (first, num, stride, raw0) = crate::viewdesc::buffer(!unordered, &desc);
                                            let raw = raw0 || desc[0] == 39;
                                            if first == 0 && (raw || (stride != 0 && desc[0] == 0)) {
                                                let (esize, entry) = if raw { (4u64, 1u32) } else { (u64::from(stride), stride) };
                                                let len = (num * esize).min(rsize);
                                                let kind = if unordered { 1 } else { 0 };
                                                if self.be.write_aligned_buf_aside(r.addr, idx, kind, false, true, address, len, entry) {
                                                    self.slot_cache.insert_at(r.addr, fidx, r.words);
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                    if self.be.write_placed_buffer_slot(r.addr, fidx, unordered, address, rsize, &desc) {
                                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        continue;
                                    }
                                }
                                MissAct::PlacedTex(unordered, resource, rest, address) => {
                                    if let Some(cache) = self.be.write_placed_texture_slot(r.addr, fidx, unordered, &resource, &rest, address) {
                                        if cache {
                                            self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        } else {
                                            self.forget_slots();
                                            stale_empty = self.stale_words.is_empty();
                                        }
                                        continue;
                                    }
                                }
                                MissAct::Const(address, size) => {
                                    if fast_aside && address != 0 && address % view_align == 0 {
                                        if let Some(idx) = fidx {
                                            if self.be.write_aligned_buf_aside(r.addr, idx, 0, true, false, address, u64::from(size), 0) {
                                                self.slot_cache.insert_at(r.addr, fidx, r.words);
                                                continue;
                                            }
                                        }
                                    }
                                    if self.be.write_constant_slot(r.addr, fidx, address, size) {
                                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        continue;
                                    }
                                }
                                MissAct::ResBuf(srv, resource, desc) => {
                                    if self.be.write_resource_buffer_slot(r.addr, fidx, srv, resource, &desc) {
                                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        continue;
                                    }
                                }
                                MissAct::ResTex(srv, resource, desc) => {
                                    if let Some(cache) = self.be.write_existing_texture_slot(r.addr, fidx, srv, resource, &desc, false, table_entry(r.words)) {
                                        if cache {
                                            self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        } else {
                                            self.forget_slots();
                                            stale_empty = self.stale_words.is_empty();
                                        }
                                        continue;
                                    }
                                }
                                MissAct::Stale => {
                                    if self.be.write_not_a_view_slot(r.addr, fidx, r.words) {
                                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        continue;
                                    }
                                }
                                MissAct::Slow => {}
                            }
                        }
                    }
                    self.slot_read_miss(r, fidx, seq);
                    stale_empty = self.stale_words.is_empty();
                    fast_aside = self.be.can_fast_aside_buf();
                    continue;
                }
                self.slot_read_one(r, seq);
                stale_empty = self.stale_words.is_empty();
                fast_aside = self.be.can_fast_aside_buf();
            }
            self.ev_counts[6] += hits;
        }
    }

    #[inline]
    pub(super) fn slot_read_one(&mut self, r: &SlotRead, seq: u64) {
        // A read the PE side left out (`BOXON_VKBACK_DEDUPE=check`, address bit 63): not
        // processed (as with the dedupe on), only checked: it must neither change the slot
        // nor touch a depth twin.
        if r.addr & DEDUPED != 0 {
            let a = r.addr & !DEDUPED;
            self.dedupe_check[0] += 1;
            if !self.slot_cache.holds(a, cache_words_for(r.words)) {
                self.dedupe_check[1] += 1;
            }
            if self.be.twin_relevant(a) {
                self.dedupe_check[2] += 1;
            }
            return;
        }
        let mut fast_idx = None;
        // The words this slot last resolved to a view with: nothing to resolve or write again,
        // only the read to note (precise sync's epoch read set).
        if self.trace.is_none() {
            let (hit, fidx) = self.slot_cache.fast_holds(r.addr, cache_words_for(r.words));
            fast_idx = fidx;
            if hit {
                self.ev_counts[6] += 1;
                match fidx {
                    Some(idx) => {
                        if !self.be.direct || self.be.read_hooks.contains(idx) {
                            self.be.slot_read_at_index(r.addr, idx);
                        }
                    }
                    None => self.be.slot_read_at(r.addr),
                }
                return;
            }
            if self.be.slot_expand() && self.xp_try(r, fast_idx, seq) {
                return;
            }
        }
        self.slot_read_miss(r, fast_idx, seq);
    }

    /// Pass B v2 step F, the route scan of an Execute's index slots (expand.rs `xp_fast`). One
    /// pass over the records: a record of a view-table entry at a title slot that missed the
    /// cache, whose row is ready, goes to the card with one load of the row's class word; a
    /// cache hit with no hook is done. Every other record is returned, in order, for the slot
    /// loop (counted there by kind and cause). None: the records are not in slot order with
    /// each slot once (the loop's order between two records of one slot must hold), counted.
    fn xp_scan(&mut self, slots: &[SlotRead]) -> Option<Vec<SlotRead>> {
        let t0 = crate::tick::Tick::now();
        if !slots.windows(2).all(|w| w[0].addr < w[1].addr) {
            self.be.pf_count_n("live: slot records: route scan left out, records not in slot order (count only)", slots.len() as u64);
            return None;
        }
        // (Slots of rows that left the card are not hits.)
        if !self.be.xp_left.is_empty() {
            self.forget_slots();
        }
        let heap_slots = self.be.cfg.heap_slots;
        let stale_empty = self.stale_words.is_empty();
        let batch = slots.len() >= 256 && self.be.live;
        if batch {
            self.be.begin_aside_batch();
        }
        let mut rest: Vec<SlotRead> = Vec::new();
        let mut hits = 0u64;
        for r in slots {
            if r.words[0] == frame::views::VIEW_TAG && r.words[2] >> 30 == 0 && r.addr & DEDUPED == 0 {
                let (hit, fidx) = self.slot_cache.fast_holds(r.addr, r.words);
                if let Some(idx) = fidx.filter(|&i| i < heap_slots) {
                    if hit {
                        if !self.be.read_hooks.contains(idx) {
                            hits += 1;
                            continue;
                        }
                    } else if (stale_empty || !self.stale_words.contains_key(&r.addr)) && self.be.xp_fast(r.addr, idx, r.words[1], r.words[2]) {
                        self.slot_cache.insert_at(r.addr, Some(idx), r.words);
                        continue;
                    }
                }
            }
            rest.push(*r);
        }
        if batch {
            self.be.flush_aside_batch();
        }
        self.ev_counts[6] += hits;
        self.be.pf_count_n("live: slot records: route scan: cache hits (count only)", hits);
        self.be.pf_count_n("live: slot records: route scan: to the slot loop (count only)", rest.len() as u64);
        self.be.pf("live: slot records: route scan (index slots)", t0);
        Some(rest)
    }

    /// Pass B v2 (expand.rs): a slot read that missed the cache and holds the record of a
    /// view-table entry. A title slot whose entry's row is ready (or can be made ready now) is
    /// expanded on the card: one record, no translation. A row's own virtual slot (a retry of the
    /// row, `retry_slot_reads`) is written through the row's making. False: the caller writes
    /// the slot as before (counted by cause in the backend).
    fn xp_try(&mut self, r: &SlotRead, fidx: Option<u32>, seq: u64) -> bool {
        let done = self.xp_try_record(r, fidx, seq);
        // (Slots of a row that left the card are read again through the renderer from now on.)
        if !self.be.uncache.is_empty() || !self.be.xp_left.is_empty() {
            self.forget_slots();
        }
        done
    }

    fn xp_try_record(&mut self, r: &SlotRead, fidx: Option<u32>, seq: u64) -> bool {
        if r.words[0] != frame::views::VIEW_TAG || r.words[2] >> 30 != 0 {
            return false;
        }
        let (e, generation) = (r.words[1], r.words[2]);
        if let Some(row) = self.be.row_entry(r.addr) {
            if row != e {
                return false;
            }
            self.xp_row(e, generation, seq);
            return true;
        }
        let Some(idx) = fidx.filter(|&i| i < self.be.cfg.heap_slots) else { return false };
        // (A slot nulled by a supersede keeps the serial path's check of its words.)
        if !self.stale_words.is_empty() && self.stale_words.contains_key(&r.addr) {
            return false;
        }
        match self.be.xp_route(e, generation) {
            crate::expand::Route::Card => {}
            crate::expand::Route::Cpu => return false,
            crate::expand::Route::Row => {
                if !self.xp_row(e, generation, seq) {
                    return false;
                }
            }
        }
        if !self.be.xp_slot(r.addr, idx, e, generation) {
            return false;
        }
        self.slot_cache.insert_at(r.addr, Some(idx), r.words);
        true
    }

    /// Writes the row of view-table entry `e` at `generation`: the entry's virtual slot, through
    /// the ordinary slot write. True: the row is ready, its records may be expanded.
    fn xp_row(&mut self, e: u32, generation: u32, seq: u64) -> bool {
        let resource = match self.table.entries.get(e as usize) {
            Some((view, current)) if *current == generation => match VulkanBackend::xp_expandable(view) {
                Ok(resource) => resource,
                Err(why) => {
                    self.be.xp_to_cpu(why);
                    return false;
                }
            },
            _ => {
                self.be.xp_to_cpu(crate::expand::CPU_STALE);
                return false;
            }
        };
        let virt = SlotRead { addr: crate::VIRT_SLOTS + u64::from(e) * 32, words: [frame::views::VIEW_TAG, e, generation] };
        self.be.xp_row_begin(e, generation);
        // (Its own words in the cache would make the write a hit.)
        self.slot_cache.remove(virt.addr);
        self.slot_read_miss(&virt, None, seq);
        let ready = self.be.xp_row_end(e, generation, resource);
        self.forget_slots();
        ready
    }

    #[inline(never)]
    fn slot_read_miss(&mut self, r: &SlotRead, fast_idx: Option<u32>, seq: u64) {
        // A slot nulled because its placed texture was superseded, read with the words it had
        // then: left null at the index slots, written again when a list reads it (a draw's
        // table), as boxon-gpu-vk makes such a record's texture only at its first use
        // (`VulkanBackend::supersede_placed`). Other words: an ordinary write.
        if !self.stale_words.is_empty() {
            if self.be.index_slots && self.stale_words.get(&r.addr) == Some(&r.words) {
                self.be.retry_dropped(r.addr, "slot of a superseded placed texture read with its old words at the index slots (null until a list reads it)");
                return;
            }
            // Counted: how often the reference's "a draw's read makes it again" happens here.
            if self.stale_words.remove(&r.addr) == Some(r.words) {
                self.be.note("slot of a superseded placed texture read by a list with its old words (written again)", || format!("{:#x}", r.addr));
            }
        }
        if self.trace.is_none() {
            if r.words[0] != frame::views::VIEW_TAG {
                if self.be.write_not_a_view_slot(r.addr, fast_idx, r.words) {
                    self.slot_cache.insert_at(r.addr, fast_idx, NON_VIEW_WORDS);
                    return;
                }
            } else if let Some((address, size)) = frame::views::decode_constant_words(r.words) {
                if self.be.write_constant_slot(r.addr, fast_idx, address, size) {
                    self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                    return;
                }
            } else {
                enum TableFast {
                    Const(u64, u32),
                    ResBuf(bool, u64, [u32; 10]),
                    ResTex(bool, u64, [u32; 10]),
                    Stale,
                    None,
                }
                let tfast = match self.table.resolve_ref(r.words) {
                    frame::views::ResolvedRef::Placed { unordered, resource, rest, address }
                        if rest[1] != crate::viewdesc::SRV_STRUCTURE =>
                    {
                        if resource[0] == 1 {
                            let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                            let desc: &[u32; 10] = rest[..10].try_into().unwrap();
                            if self.be.write_placed_buffer_slot(r.addr, fast_idx, unordered, address, rsize, desc) {
                                self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                                return;
                            }
                        } else if let Some(cache) = self.be.write_placed_texture_slot(r.addr, fast_idx, unordered, resource, rest, address) {
                            if cache {
                                self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                            } else {
                                self.forget_slots();
                            }
                            return;
                        }
                        TableFast::None
                    }
                    frame::views::ResolvedRef::Borrowed(&frame::views::View::Constant { address, size }) => {
                        TableFast::Const(address, size)
                    }
                    frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { resource, desc: Some(d) })
                        if d[1] != crate::viewdesc::SRV_STRUCTURE =>
                    {
                        if d[1] == 1 {
                            TableFast::ResBuf(true, *resource, *d)
                        } else {
                            TableFast::ResTex(true, *resource, *d)
                        }
                    }
                    frame::views::ResolvedRef::Borrowed(frame::views::View::Unordered { resource, desc: Some(d), .. })
                        if d[1] != crate::viewdesc::SRV_STRUCTURE =>
                    {
                        if d[1] == 1 {
                            TableFast::ResBuf(false, *resource, *d)
                        } else {
                            TableFast::ResTex(false, *resource, *d)
                        }
                    }
                    frame::views::ResolvedRef::Stale => TableFast::Stale,
                    _ => TableFast::None,
                };
                match tfast {
                    TableFast::Const(address, size) if self.be.write_constant_slot(r.addr, fast_idx, address, size) => {
                        self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                        return;
                    }
                    TableFast::ResBuf(srv, resource, desc) => {
                        if resource != 0 {
                            self.obj(resource, seq);
                        }
                        if self.be.write_resource_buffer_slot(r.addr, fast_idx, srv, resource, &desc) {
                            self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                            return;
                        }
                    }
                    TableFast::ResTex(srv, resource, desc) => {
                        if resource != 0 {
                            self.obj(resource, seq);
                        }
                        if let Some(cache) = self.be.write_existing_texture_slot(r.addr, fast_idx, srv, resource, &desc, false, table_entry(r.words)) {
                            if cache {
                                self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                            } else {
                                self.forget_slots();
                            }
                            return;
                        }
                    }
                    TableFast::Stale if self.be.write_not_a_view_slot(r.addr, fast_idx, r.words) => {
                        self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                        return;
                    }
                    _ => {}
                }
            }
        }
        let resolved = self.resolve(r.words);
        let sv = SlotView { addr: r.addr, words: r.words, resolved };
        if let Some(t) = self.trace.as_mut() {
            use std::io::Write;
            let mut line = format!("    slot {:#x} {:x?} -> {:?}", r.addr, r.words, sv.resolved);
            line.truncate(400);
            let _ = writeln!(t, "{line}");
        }
        if self.trace.is_some() && self.slot_cache.holds(r.addr, r.words) {
            self.be.slot_read(&sv);
            return;
        }
        // Permanent negative results (`NotAView`, `Stale`) cannot become a valid view without
        // the slot's words changing in title memory; caching them avoids re-resolving thousands
        // of non-view slots every frame. `BeyondTable` and `BadShape` stay uncached because
        // later table/shape events in the stream can make the same words resolve.
        if should_cache_resolved(&sv.resolved) {
            self.slot_cache.insert_at(r.addr, fast_idx, cache_words_for(r.words));
        } else {
            (self.ev_counts[7], self.ev_counts[8]) = (self.ev_counts[7] + 1, self.ev_counts[8] + u64::from(self.be.index_slots));
            self.slot_cache.remove(r.addr);
        }
        if let Resolved::View(v) = &sv.resolved {
            for res in v.resource_pair() {
                if res != 0 {
                    self.obj(res, seq);
                }
            }
        }
        self.be.write_view(&sv);
        self.forget_slots();
    }
}

fn should_cache_resolved(resolved: &Resolved) -> bool {
    matches!(resolved, Resolved::View(_) | Resolved::NotAView(_) | Resolved::Stale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::views::{VIEW_TAG, View};

    #[test]
    fn caches_views_notaview_and_stale_only() {
        let mut table = ViewTable::default();
        table.entries.push((View::Constant { address: 0x2000, size: 64 }, 3));

        // Permanent non-view tag (`0`) and stale entry generation (`2 != 3`) are safe to cache.
        assert!(should_cache_resolved(&table.resolve([0, 0, 0])));
        assert!(should_cache_resolved(&table.resolve([0x1234_5678, 0, 0])));
        assert!(should_cache_resolved(&table.resolve([VIEW_TAG, 0, 2])));

        // Live valid view is cached.
        assert!(should_cache_resolved(&table.resolve([VIEW_TAG, 0, 3])));

        // Stream-dependent misses (`BeyondTable`, `BadShape`) must remain uncached.
        assert!(!should_cache_resolved(&table.resolve([VIEW_TAG, 1, 0])));
        assert!(!should_cache_resolved(&table.resolve([VIEW_TAG, 0, 2 << 30])));
    }

    #[test]
    fn parallel_slots_preparation_matches_serial_exactly() {
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 4096u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;

        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);

        let mut table = ViewTable::default();
        // Entry 0: constant CBV (aligned)
        table.entries.push((View::Constant { address: 0x4000_0000, size: 256 }, 1));
        // Entry 1: SRV buffer view (raw)
        let mut srv_desc = [0u32; 10];
        srv_desc[0] = 39; // R32_TYPELESS
        srv_desc[1] = 1; // dimension 1 = buffer
        srv_desc[4] = 0; // FirstElement lo
        srv_desc[5] = 0;
        srv_desc[6] = 64; // NumElements
        srv_desc[8] = 1; // raw flag
        table.entries.push((View::Shader { resource: 0xABCD, desc: Some(srv_desc) }, 2));
        // Entry 2: Texture SRV (fallback)
        let mut tex_desc = [0u32; 10];
        tex_desc[1] = 4; // 2D texture
        table.entries.push((View::Shader { resource: 0xDEAD, desc: Some(tex_desc) }, 3));

        // Shape 0: Placed buffer (raw)
        let mut res = [0u32; 14];
        res[0] = 1; // buffer
        res[4] = 4096; // size lo
        let mut rest = [0u32; 14];
        rest[..10].copy_from_slice(&srv_desc);
        table.shapes.push((false, res, rest));

        let mut buffers = HashMap::default();
        buffers.insert(0xABCDu64, (0x5000_0000u64, 4096u64));

        let mut read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        read_hooks.insert(10);
        read_hooks.insert(11);
        let mut image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        image_slots.insert(12);

        let const_words = |addr: u64, size: u32| -> [u32; 3] {
            let payload = (addr & ((1 << 47) - 1)) | (u64::from(size) << 47);
            [VIEW_TAG, payload as u32, ((payload >> 32) as u32) | (1 << 30)]
        };
        let placed_words = |addr: u64, shape: u64| -> [u32; 3] {
            let payload = (addr & ((1 << 40) - 1)) | (shape << 40);
            [VIEW_TAG, payload as u32, ((payload >> 32) as u32) | (2 << 30)]
        };

        let mut slots = Vec::with_capacity(2048);
        for i in 0..2048u32 {
            let addr = heap_start + u64::from(i) * 32;
            let words = match i % 10 {
                0 => {
                    let w = [VIEW_TAG, 0, 1];
                    cache.insert(addr, w);
                    w // cache hit (i == 10 triggers HitHook)
                }
                1 => [0, 0, 0], // NotAView -> Null
                2 => [VIEW_TAG, 0, 99], // Stale -> Null
                3 => const_words(0x6000_0000 + u64::from(i) * 256, 256), // inline CBV aligned -> Buf
                4 => const_words(0x6000_0001, 64), // inline CBV unaligned -> Fallback
                5 => placed_words(0x7000_0000 + u64::from(i) * 64, 0), // placed buf -> Buf (i == 12 falls back due to image_slots)
                6 => [VIEW_TAG, 1, 2], // ResBuf -> Buf
                7 => [VIEW_TAG, 2, 3], // ResTex -> Fallback
                8 => [VIEW_TAG, 999, 0], // BeyondTable -> Fallback
                _ => [VIEW_TAG, 0, 1], // Table CBV -> Buf
            };
            slots.push(SlotRead { addr, words });
        }

        let view_heaps = vec![(heap_start, heap_end)];
        let no_stale: HashMap<u64, [u32; 3]> = HashMap::new();
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            fast_aside: true,
            index_slots: false,
            stale: &no_stale,
        };

        let serial = prepare_slots_chunk(&snap, &slots, 0);
        let parallel = prepare_slots_parallel(&snap, &slots, 4);
        // A slot nulled by a supersede goes to the serial path whatever its words (its check).
        let stale_one: HashMap<u64, [u32; 3]> = [(slots[3].addr, slots[3].words)].into_iter().collect();
        let with_stale = prepare_slots_chunk(&SlotPrepSnap { stale: &stale_one, ..snap }, &slots, 0);
        assert!(with_stale.items.iter().any(|it| matches!(it, ChunkItem::Fallback { slot_idx: 3, .. })), "a superseded slot did not go to the serial path");

        assert_eq!(parallel.len(), 4);
        assert_eq!(parallel.iter().map(|c| c.hits).sum::<u64>(), serial.hits);
        assert_eq!(parallel.iter().map(|c| c.buf_count).sum::<usize>(), serial.buf_count);
        assert!(parallel.iter().all(|c| c.sorted_unique));

        let mut flat_items = Vec::new();
        let mut chunk_hits_acc = 0u64;
        for c in &parallel {
            for &it in &c.items {
                let normalized = match it {
                    ChunkItem::Fallback { slot_idx, hits_before } => {
                        ChunkItem::Fallback { slot_idx, hits_before: chunk_hits_acc + hits_before }
                    }
                    other => other,
                };
                flat_items.push(normalized);
            }
            chunk_hits_acc += c.hits;
        }
        assert_eq!(flat_items, serial.items);
    }

    #[test]
    fn non_view_words_canonicalize_in_slot_cache() {
        let heap_start = 0x1_0000_0000u64;
        let heap_end = heap_start + 4096 * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);

        let a_fast = heap_start + 64;
        let a_paged = heap_start + 8192 * 32;
        cache.insert(a_fast, cache_words_for([0x1234_5678, 1, 2]));
        cache.insert(a_paged, cache_words_for([0xdead_beef, 3, 4]));
        // Sibling unset slot on same 4 KiB page must NOT match NON_VIEW_WORDS.
        assert!(!cache.fast_holds(a_paged + 32, NON_VIEW_WORDS).0);
        // Varying non-view words hit the canonical sentinel.
        assert!(cache.fast_holds(a_fast, cache_words_for([0x9999_0000, 9, 8])).0);
        assert!(cache.fast_holds(a_paged, cache_words_for([0, 0, 0])).0);
        // Any real VIEW_TAG misses canonical non-view entry and evicts cleanly.
        assert!(!cache.fast_holds(a_fast, cache_words_for([VIEW_TAG, 7, 1])).0);
    }
}

/// Pass B step 2: title view-heap slot reads left out (their entry is read directly), since start.
pub(crate) static DIRECT_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Pass B step 2: title slots whose earlier host state was let go when a view-table entry's record
/// came to them (`VulkanBackend::slot_given_to_entry`).
pub(crate) static DIRECT_LET_GO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Pass B item 2: slot reads left out because the record names a buffer view read by address.
pub(crate) static DIRECT_BY_ADDRESS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
