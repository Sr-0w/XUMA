//! Writing one descriptor slot (`Backend::write_view`): what the slot shows (its image, twin,
//! copy of an unaligned view, stride table entries) and its descriptors, made on the renderer or
//! as jobs (`descjob`). Moved out of lib.rs (AGENTS.md rule 4) unchanged.

use crate::*;

/// Resources destroyed lately, by id: when and in which frame (`destroyed`). A view of an id the
/// backend does not know says whether that id was destroyed before (a stale descriptor) or never
/// seen (its creation not decoded yet), in the rule-32 line (memtimeline 2026-11-29: one hit each
/// of "buffer view of an unknown buffer" and "view of a resource without an image" per gate run).
/// Renderer thread only; cleared when full.
static GONE: std::sync::Mutex<Option<std::collections::HashMap<u64, (std::time::Instant, u64)>>> = std::sync::Mutex::new(None);
const GONE_MAX: usize = 1 << 16;

/// `destroy_object` let go of `id` in frame `frame`.
pub(crate) fn destroyed(id: u64, frame: u64) {
    let mut g = GONE.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if m.len() >= GONE_MAX {
        m.clear();
    }
    m.insert(id, (std::time::Instant::now(), frame));
}

/// What is known of an id the backend does not hold, for a rule-32 line.
pub(crate) fn gone_text(id: u64, frame: u64) -> String {
    let g = GONE.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_ref().and_then(|m| m.get(&id)) {
        Some((t, f)) => format!("(destroyed {:.1} ms ago, frame {f}, now {frame})", t.elapsed().as_secs_f64() * 1e3),
        None => format!("(not destroyed lately: creation not seen yet, frame {frame})"),
    }
}

/// Whether `destroy_object` already released `id` (`GONE`). A descriptor still naming `id` in
/// the title's 1M-slot heap is a stale leftover of a released resource, not a missing creation.
pub(crate) fn was_destroyed(id: u64) -> bool {
    let g = GONE.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref().is_some_and(|m| m.contains_key(&id))
}

/// How a slot write ended (`write_slot`). Every exit names one, so none leaves live's slot cache
/// holding the words for a view the slot does not show without a reason (AGENTS.md rule 24): the
/// cache skips every later read of the same words, so a slot nulled on a failure and left cached
/// was never written again (audit A2: twelve such exits after the fix 2d4f44a9).
/// `tests::every_exit_of_write_slot_is_named` walks the exits in this file's text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Exit {
    /// The slot shows what its words name (a buffer view: made or nulled by `write_buffer` from
    /// the words' address).
    Written,
    /// Null or untouched, and these words can give nothing else: the reason. The words stay
    /// cached; only other words change the slot.
    Final(&'static str),
    /// Null for a cause that can pass (a resource or image that is not there yet, a creation
    /// that failed): written again from title memory after 1, 2, 4 ... 64 presents (`backoff`,
    /// `take_retry_slots`), uncached then so that the retry really writes. Until it is due the
    /// words stay cached: uncached at once, every read of the slot (each draw's table) would be
    /// a failed write again (tex-r25: 3 million refusals).
    Retry,
    /// Not written; the words leave the cache now, so the next read of the slot writes.
    Uncached,
}

/// What an exit asks for (`VulkanBackend::slot_exit`).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum After {
    /// The words stay cached; a retry owed from an earlier failure is over.
    Keep,
    /// A retry is scheduled (and uncaches when due).
    Retry,
    /// The words leave the cache now.
    Uncache,
}

impl Exit {
    pub(crate) fn after(self) -> After {
        match self {
            Exit::Written | Exit::Final(_) => After::Keep,
            Exit::Retry => After::Retry,
            Exit::Uncached => After::Uncache,
        }
    }
}

impl VulkanBackend {
    /// Looks up the descriptor heap slot index for `addr`, caching the most recent heap span.
    #[inline(always)]
    pub(crate) fn slot_index(&self, addr: u64) -> Option<u32> {
        let (s, e) = self.hot_counts.view_heap_cached();
        if addr >= s && addr < e {
            return Some(((addr - s) >> 5) as u32);
        }
        let &(s, e) = self.view_heaps.iter().find(|&&(s, e)| addr >= s && addr < e)?;
        self.hot_counts.set_view_heap((s, e));
        Some(((addr - s) >> 5) as u32)
    }

    /// Whether a view index has descriptors: a title heap slot, or a view-table entry's own
    /// index (`crate::entry_index`): with direct descriptors (pass B), or as the row the card
    /// expands the entry's records from (pass B v2, expand.rs).
    #[inline(always)]
    pub(crate) fn slot_in_arrays(&self, index: u32) -> bool {
        index < self.cfg.heap_slots || ((crate::direct_desc() || self.xp.on) && crate::entry_index(index))
    }

    /// The address of host index `index`, for the paths that write a slot again from its record
    /// (`retry_slots`, `uncache`, `slot_retry`): a view-table entry's own index is its virtual
    /// slot, whose record is the entry's (live/slots.rs `retry_slot_reads`); any other index is a
    /// slot of the title heap at `heap`.
    #[inline]
    pub(crate) fn slot_addr(&self, heap: u64, index: u32) -> u64 {
        if (crate::direct_desc() || self.xp.on) && crate::entry_index(index) {
            crate::VIRT_SLOTS + u64::from(index - crate::VIEWS_AT) * 32
        } else {
            heap + u64::from(index) * 32
        }
    }

    /// The largest of the title's view heaps (the slot cache's flat range, live/slots.rs): never
    /// the view-table entries' virtual range, which `rebuild_view_heaps` adds in direct mode.
    pub(crate) fn largest_title_view_heap(&self) -> Option<(u64, u64)> {
        let virt_lo = crate::VIRT_SLOTS - u64::from(crate::VIEWS_AT) * 32;
        self.view_heaps.iter().copied().filter(|&(s, _)| s != virt_lo).max_by_key(|&(s, e)| e - s)
    }

    /// Whether the host still keeps something at slot `index` from an earlier write (an image,
    /// a hook, a buffer view's stride and address, a descriptor that is not null).
    #[inline(always)]
    pub(crate) fn slot_holds(&self, index: u32) -> bool {
        self.image_slots.contains(index) || self.read_hooks.contains(index) || self.buffer_slots.contains(index) || (u64::from(index) < SLOT_STRIDES_COUNT && self.non_null_slots.contains(index))
    }

    /// Pass B step 2: title slot `index` now holds the record of a view-table entry the shaders
    /// read at the entry's own index, so the slot is not written; what an earlier record left at
    /// it is let go (an image it showed stayed "shown" and out of the budget's reach, its twin,
    /// write-back and exact-copy hooks stayed armed).
    pub(crate) fn slot_given_to_entry(&mut self, index: u32) {
        self.slot_reset(index);
        self.write_null_slot(index);
        self.stride_zeros_owed();
    }

    pub(crate) fn rebuild_view_heaps(&mut self) {
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::HeapRebuilds, 1);
        self.view_heaps = self.heaps.values().filter(|h| h.kind == 0).map(|h| (h.start, h.start + u64::from(h.count) * 32)).collect();
        self.hot_counts.clear_view_heap();
        if let Some(&(s, e)) = self.view_heaps.iter().max_by_key(|&&(s, e)| e - s) {
            self.view_addr.set_fast_range(s, e);
        }
        // Pass B (`BOXON_DIRECT_DESC=1`): the view-table entries' virtual slots, so that the slot at
        // `VIRT_SLOTS + 32 i` resolves to host index `VIEWS_AT + i` (the range starts VIEWS_AT slots
        // below VIRT_SLOTS; nothing lies there). After the title's heaps: `slot_index` finds those first.
        // Pass B v2: the same slots are the rows' (expand.rs).
        if crate::direct_desc() || self.xp.on {
            use crate::{VIEW_ENTRIES, VIEWS_AT, VIRT_SLOTS};
            self.view_heaps.push((VIRT_SLOTS - u64::from(VIEWS_AT) * 32, VIRT_SLOTS + u64::from(VIEW_ENTRIES) * 32));
        }
    }

    /// Shared hook dispatch when a live in-list op actually reads slot `index` (`!index_slots`).
    #[inline(always)]
    fn slot_read_hooks(&mut self, addr: u64, index: u32) {
        if self.index_slots {
            return;
        }
        if self.precise && !self.direct {
            self.cur_reads.insert(addr);
        }
        if !self.read_hooks.contains(index) {
            return;
        }
        if !self.twins.is_empty() {
            self.twin_read(index);
        }
        if !self.exact.is_empty() {
            self.exact.read(index);
        }
        self.texback_read(index);
    }

    /// Index-direct `slot_read_at` when caller already resolved the flat view-heap slot index.
    #[inline(always)]
    pub fn slot_read_at_index(&mut self, addr: u64, index: u32) {
        self.slot_read_hooks(addr, index);
    }

    pub(crate) fn flush_hot_notes(&mut self) {
        let extra = self.hot_counts.take_not_a_view_extra();
        if extra > 0 {
            if let Some(e) = self.issues.get_mut("slot is not a view") {
                e.n += extra;
            }
        }
        let zextra = self.hot_counts.take_addr_zero_extra();
        if zextra > 0 {
            if let Some(e) = self.issues.get_mut("buffer view of address 0 (null)") {
                e.n += zextra;
            }
        }
    }

    /// A slot read whose words are unchanged (live's cache hit): only precise sync's read set.
    #[inline(always)]
    pub fn slot_read_at(&mut self, addr: u64) {
        if self.index_slots {
            return;
        }
        if self.precise && !self.direct {
            self.cur_reads.insert(addr);
        }
        if self.twins.is_empty() && self.exact.is_empty() && self.texback.slots_empty() {
            return;
        }
        let Some(index) = self.slot_index(addr) else { return };
        // Most slots read show neither a twin nor an unaligned copy: one bit, not two lookups.
        if !self.read_hooks.contains(index) {
            return;
        }
        if !self.twins.is_empty() {
            self.twin_read(index);
        }
        if !self.exact.is_empty() {
            self.exact.read(index);
        }
        self.texback_read(index);
    }

    /// `Backend::write_view`: slot `v.addr` shows the view its words resolved to.
    pub(crate) fn write_slot(&mut self, v: &SlotView) {
        if self.precise && !self.direct {
            if self.epoch_reads.contains(&v.addr) {
                self.conflict = true;
            }
            if !self.index_slots {
                self.cur_reads.insert(v.addr);
            }
        }
        let mut body = || -> Exit {
        let Resolved::View(view) = &v.resolved else {
            self.note("slot is not a view", || format!("{:#x} {:x?}", v.addr, v.words));
            // As D3D12: a slot that names no view (any more) reads as null, not as the view it
            // held before.
            if matches!(v.resolved, Resolved::NotAView(_) | Resolved::Stale) {
                if let Some(index) = self.slot_index(v.addr) {
                    // What a view write resets first (below), so the slot is null in every part:
                    // as boxon-gpu-vk's `HostHeap::make_at` with no view kept (`null_for`, then
                    // `twin_made(index, false)`, `keep(index, None)`). Until 2026-11-27 this path
                    // left the slot's twin and stride entries, so a nulled slot that had shown a
                    // depth texture's twin still marked the twin written at every read.
                    self.slot_reset(index);
                    self.write_null_slot(index);
                }
            }
            return Exit::Final("the words resolve to no view; live caches only resolved words (live/slots.rs), so the next read resolves them again");
        };
        // The console's sampler description, as boxon-gpu-vk's sampler::console turns it into the
        // D3D12 form (filter, address x3, bias, anisotropy, comparison, border x4, min/max LOD).
        let console_sampler = if let View::ConsoleSampler(c) = view { Some(console_sampler(c)) } else { None };
        let view = match &console_sampler {
            Some(w) => &View::Sampler(*w),
            None => view,
        };
        if let View::Sampler(w) = view {
            let Some(h) = self.heaps.values().find(|h| h.kind == 1 && v.addr >= h.start && v.addr < h.start + u64::from(h.count) * 16) else {
                self.fail("sampler slot outside the sampler heap", || format!("{:#x}", v.addr));
                return Exit::Uncached;
            };
            let idx = ((v.addr - h.start) / 16) as u32;
            if idx >= 2048 {
                self.fail("sampler slot past the 2048 of the backend's sampler heap (not written)", || format!("{:#x} slot {idx}", v.addr));
                return Exit::Uncached;
            }
            let epoch = crate::config_overlay::sampler_epoch();
            if self.sampler_epoch != epoch {
                self.sampler_cache.clear();
                self.sampler_epoch = epoch;
            }
            let q = viewdesc::sampler(w);
            let made = match self.sampler_cache.get(w) {
                Some(&s) => Ok(s),
                None => {
                    let t1 = crate::tick::Tick::now();
                    let made = self.make_sampler(Some(&q), false);
                    self.pf("be:  of which vkCreateSampler (write_view)", t1);
                    if let Ok(s) = made {
                        self.sampler_cache.insert(*w, s);
                        self.heap_samplers.push(s);
                    }
                    made
                }
            };
            match made {
                Ok(s) => {
                    let blob = self.sampler_blob(s);
                    let buf = self.dbuf1.buf;
                    let off = u64::from(idx) * self.sampler_size;
                    self.queue_write(buf, off, &blob);
                    return Exit::Written;
                }
                Err(e) => {
                    self.note("sampler creation failed", || e);
                    return Exit::Retry;
                }
            }
        }
        let Some(index) = self.slot_index(v.addr) else {
            self.fail("view slot outside the CBV/SRV/UAV heap", || format!("{:#x}", v.addr));
            // Not written: the live side must not take these words for written (`slot_cache`).
            return Exit::Uncached;
        };
        // What the slot showed before this write (`supersede_placed`, the idle sweep, twins). A view
        // that cannot be made below reads as null, not as the slot's previous view, as boxon-gpu-vk's
        // `HostHeap::make_at` (descriptor/host.rs: `if kept.is_none() { null_for(view, ..) }`).
        self.slot_reset(index);
        self.slot_writes.0 += 1;
        // Replay statistics only: a set of every slot ever written was a cache miss per write live.
        if !self.live && !self.written.insert(index) {
            self.slot_writes.1 += 1;
        }
        if self.watch.is_some() || crate::envc!("VKB_WATCH_SHADER").is_ok() {
            self.slot_dbg.insert(index, format!("{:?}", view).chars().take(400).collect());
        }
        if !self.slot_in_arrays(index) {
            self.fail("slot beyond the descriptor array", || format!("{index}"));
            return Exit::Final("the slot's index is past the backend's descriptor array (cfg.heap_slots), whatever its words");
        }
        // Pass B diagnostic (`VKB_DIRECT_NULL=cbv,srvbuf,uavbuf,srvtex,uavtex,struct,other`): a view-table
        // entry's own descriptor of these classes is left null (reads 0, writes dropped), to find which
        // class of directly read view faults the device (vk117/vk120/vk121 device loss).
        if crate::entry_index(index) {
            if let Some(list) = direct_null() {
                let class = match view {
                    View::Constant { .. } => "cbv",
                    View::Shader { desc: Some(d), .. } if d[1] == 1 => "srvbuf",
                    View::Unordered { desc: Some(d), .. } if d[1] == 1 => "uavbuf",
                    View::Shader { desc: Some(d), .. } if d[1] == viewdesc::SRV_STRUCTURE => "struct",
                    View::Shader { .. } => "srvtex",
                    View::Unordered { .. } => "uavtex",
                    _ => "other",
                };
                if list.iter().any(|c| c == class) {
                    self.write_null_slot(index);
                    return Exit::Written;
                }
            }
        }
        match view {
            View::Constant { address, size } => {
                let _ = self.write_buffer(index, v.addr, 0, *address, u64::from(*size), 0, true, false, None, false);
                return Exit::Written;
            }
            View::Shader { resource, desc: Some(d) } if d[1] == 1 => {
                let (first, num, stride, raw) = viewdesc::buffer(true, d);
                let Some(&(base, rsize)) = self.buffers.get(resource) else {
                    self.write_null_slot(index);
                    if *resource == 0 {
                        return Exit::Final("the words name no buffer (resource 0)");
                    }
                    let (r, f) = (*resource, self.frame_no);
                    if was_destroyed(r) {
                        self.note("buffer view of a destroyed resource (null, stale descriptor)", || format!("{r:#x} {}", gone_text(r, f)));
                        return Exit::Final("the resource was destroyed; only new words at this slot can show a live view");
                    }
                    // Its creation may not have been seen yet.
                    self.fail("buffer view of an unknown buffer", || format!("{r:#x} {}", gone_text(r, f)));
                    return Exit::Retry;
                };
                self.write_buffer_view(index, v.addr, true, base, rsize, d[0], first, num, stride, raw);
                return Exit::Written;
            }
            View::Unordered { resource, desc: Some(d), .. } if d[1] == 1 => {
                let (first, num, stride, raw) = viewdesc::buffer(false, d);
                let Some(&(base, rsize)) = self.buffers.get(resource) else {
                    self.write_null_slot(index);
                    if *resource == 0 {
                        return Exit::Final("the words name no buffer (resource 0)");
                    }
                    let (r, f) = (*resource, self.frame_no);
                    if was_destroyed(r) {
                        self.note("buffer view of a destroyed resource (null, stale descriptor)", || format!("{r:#x} {}", gone_text(r, f)));
                        return Exit::Final("the resource was destroyed; only new words at this slot can show a live view");
                    }
                    // Its creation may not have been seen yet.
                    self.fail("buffer view of an unknown buffer", || format!("{r:#x} {}", gone_text(r, f)));
                    return Exit::Retry;
                };
                self.write_buffer_view(index, v.addr, false, base, rsize, d[0], first, num, stride, raw);
                return Exit::Written;
            }
            // A ray-tracing structure's view has no resource and names its structure by address.
            View::Shader { desc: Some(d), .. } if d[1] == viewdesc::SRV_STRUCTURE => {
                self.write_structure_view(index, v.addr, viewdesc::structure(d), d);
                return Exit::Written;
            }
            View::Placed { unordered: false, desc: d, .. } if d[1] == viewdesc::SRV_STRUCTURE => {
                let words: &[u32; 10] = d[..10].try_into().expect("a placed description has 16 words");
                self.write_structure_view(index, v.addr, viewdesc::structure(words), words);
                return Exit::Written;
            }
            View::Placed { unordered, resource, desc: d } if resource[0] == 1 => {
                let base = u64::from(d[10]) | u64::from(d[11]) << 32;
                let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                // Words 0-9 are a plain D3D12 SRV/UAV description (words 10/11 the address), decoded
                // through the same layout as a resource's buffer view, FirstElement included: as
                // boxon-gpu-vk `buffer_range` / `unordered_range` (descriptor/host.rs:3500-3630), which
                // read `srv_desc(desc[..10])` / `uav_desc(..)` and start at base + FirstElement * element.
                // The old "first-element field holds other bits" note was about word 3, the SRV
                // padding word, read before the union offset was fixed (title-crash.md round 5).
                let words: &[u32; 10] = d[..10].try_into().expect("a placed description has 16 words");
                let (first, num, stride, raw) = viewdesc::buffer(!*unordered, words);
                // Format 39 (R32_TYPELESS) reads raw as before, flag or not (the stride table says untyped).
                let raw = raw || d[0] == 39;
                if first != 0 {
                    self.note("placed buffer view with a first element", || format!("slot {index} first {first} num {num} stride {stride} fmt {}", d[0]));
                }
                self.write_buffer_view(index, v.addr, !*unordered, base, rsize, d[0], first, num, stride, raw);
                return Exit::Written;
            }
            _ => {}
        }
        let placed_desc;
        let (srv, resource, desc) = match view {
            View::Shader { resource, desc } => (true, *resource, desc),
            View::Unordered { resource, desc, .. } => (false, *resource, desc),
            View::Placed { unordered, resource: r, desc: d } => {
                let address = view.placed_address().unwrap_or(0);
                self.life.heap = v.addr - u64::from(index) * 32;
                // Without the filler of the layout (words 1 and 13: what the title's stack held),
                // as boxon-gpu-vk's `without_filler`: two views of one texture that differ only
                // there are one texture.
                let mut key_words = *r;
                key_words[1] = 0;
                key_words[13] = 0;
                let r = &key_words;
                // (A counter, not the map's length: superseded keys leave the map.)
                let next = 0x8000_0000_0000_0000u64 | self.placed_next;
                let id = *self.placed_ids.entry((address, *r)).or_insert(next);
                if id == next {
                    self.placed_next += 1;
                }
                let parse_rd = || {
                    let mut b = [0u8; 56];
                    for (i, w) in r.iter().enumerate() {
                        b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                    ResourceDesc::parse(&b)
                };
                // A view placed over a texture the GPU writes (an R9G9B9E5 view of an R32_UINT
                // texture compute writes: the sky, the light probes) shows that texture, through
                // a view of the other format, as boxon-gpu-vk's `alias_of` does; a texture filled
                // from title memory, which nothing writes, read black.
                let lat = crate::lat::on();
                let ta = lat.then(crate::tick::Tick::now);
                let rd = if self.targets_at.contains_key(&address) { parse_rd() } else { None };
                let alias = rd.as_ref().and_then(|rd| self.alias_at(address, rd));
                if let Some(ta) = ta {
                    self.pf("be:   placed: key, alias_at", ta);
                }
                if address == 0 {
                    // Diagnostic: views at address 0, and those a target registered at 0 answers
                    // (`targets_at` holds one id per address: a shared key, not an identity).
                    self.at_zero.0 += 1;
                    if alias.is_some() {
                        self.at_zero.1 += 1;
                    }
                }
                if alias.is_none() && rd.is_some() && address != 0 {
                    // C9.3 (audit P1-B): a view of another description placed where the GPU writes a
                    // texture: made from title memory, it would not see the texture's bytes.
                    if let Some(&target) = self.targets_at.get(&address) {
                        // Both descriptions, to tell the title's aliasing of a placed heap from a
                        // stale record (dimension, size, levels, format, flags).
                        let d = |r: &ResourceDesc| format!("dim {} {}x{}x{} mips {} fmt {} flags {:#x}", r.dimension, r.width, r.height, r.depth_or_array, r.mips, r.format, r.flags);
                        let (view, tex) = (rd.as_ref().map(d).unwrap_or_default(), self.images.get(&target).map(|i| d(&i.desc)).unwrap_or_else(|| "no image".into()));
                        self.fail("C9: a placed view of another description over a texture the GPU writes (it would read title memory, not the texture)", || format!("view {id:#x} at {address:#x} ({view}), texture {target:#x} ({tex})"));
                    }
                }
                let id = alias.unwrap_or(id);
                if alias.is_none() {
                    // The level the view starts at, as boxon-gpu-vk's `resource::first_mip`
                    // (resource.rs:1312): shader views of 2D textures (dimension 4) only.
                    let first = if !*unordered && d[1] == 4 { d[4].min(15) } else { 0 };
                    let filled = r[12] & 7 == 0;
                    let ta = lat.then(crate::tick::Tick::now);
                    self.hold_lower(id, first, filled, v.addr - u64::from(index) * 32, index);
                    if let Some(ta) = ta {
                        self.pf("be:   placed: hold_lower", ta);
                    }
                }
                if alias.is_none() && !self.images.contains_key(&id) {
                    let Some(rd) = rd.or_else(parse_rd) else {
                        self.fail("placed view with a bad resource description", || format!("{r:x?}"));
                        self.write_null_slot(index);
                        return Exit::Final("the resource description is part of the slot's words");
                    };
                    // A copy let go because its source went (srclife.rs), whose memory is not back: null, tried again.
                    if self.lazy_source_gone(id) {
                        self.write_null_slot(index);
                        return Exit::Retry;
                    }
                    // Where it is made, by the budget's room (`texture_place`: the card, or the PC's
                    // memory when the card has no room and nothing to evict). Never refused: a slot
                    // the title wrote shows its texture at once, memory short or not (audit P1-11:
                    // until 2026-12-06 it read null past both lines until a later poll found room;
                    // vk165: 182,005 slots paced at 256 images or 4 ms per present were drawn null
                    // for 2.5 s median, up to 14 s, though their textures were whole).
                    self.lazy.remove(&id);
                    let t1 = crate::tick::Tick::now();
                    let made = self.make_image(&rd, id, Some(frame::texture::TexKey::Placed { address, desc: *r }));
                    self.pf("be:  of which placed image creation (write_view)", t1);
                    match made {
                        Ok(i) => {
                            self.images.insert(id, i);
                            self.reserve.gains += 1;
                            self.unnamed_put(id);
                            let ta = crate::tick::Tick::now();
                            self.supersede_placed(id, address, *r, v.addr - u64::from(index) * 32);
                            self.pf("be:   placed: supersede_placed", ta);
                            if rd.flags & 7 != 0 {
                                if address == 0 {
                                    self.at_zero.2 += 1;
                                }
                                self.target_at(address, id);
                            }
                        }
                        Err(e) => {
                            self.note("placed image creation failed", || e);
                            self.write_null_slot(index);
                            return Exit::Retry;
                        }
                    }
                }
                let mut w = [0u32; 10];
                w.copy_from_slice(&d[..10]);
                placed_desc = Some(w);
                (!*unordered, id, &placed_desc)
            }
            other => {
                self.fail("view kind not supported yet", || format!("{other:?}").chars().take(100).collect());
                self.write_null_slot(index);
                return Exit::Final("the view's kind is its words'");
            }
        };
        let Some(desc) = desc else {
            self.fail("view without description", || format!("{:#x}", v.addr));
            self.write_null_slot(index);
            return Exit::Final("the words name a view record without a description");
        };
        let binding = if srv { 0 } else { 1 };
        if resource != 0 && !self.images.contains_key(&resource) && self.lazy.contains_key(&resource) {
            // A texture let go is made again now, whatever the room (the reclaimer makes it,
            // residency.rs); a creation that failed is tried again (noted in `ensure_image_or`).
            if self.ensure_image_or(resource) == residency::Ensured::Failed {
                self.write_null_slot(index);
                return Exit::Retry;
            }
        }
        let r = if resource == 0 {
            self.mt_null_view = true;
            self.null_view(desc[1], !srv)
        } else {
            let Some(img) = self.images.get(&resource) else {
                let (f, lazy) = (self.frame_no, self.lazy.contains_key(&resource));
                if was_destroyed(resource) {
                    self.note("view of a destroyed resource (null, stale descriptor)", || format!("{resource:#x} {} lazy {lazy}", gone_text(resource, f)));
                    self.write_null_slot(index);
                    return Exit::Final("the resource was destroyed; only new words at this slot can show a live view");
                }
                self.fail("view of a resource without an image", || format!("{resource:#x} {} lazy {lazy}", gone_text(resource, f)));
                self.write_null_slot(index);
                return Exit::Retry;
            };
            let (ty, mut mip, mut mips, layer, layers) = match view_range(srv, desc, img) {
                Ok(r) => r,
                Err(NoRange::Dimension) => {
                    let dim = desc[1];
                    self.fail("view dimension not supported", || format!("{dim}"));
                    self.write_null_slot(index);
                    return Exit::Final("the view's dimension is its words'");
                }
                // The image begins above the view's first level (`Img::base`: made from the levels
                // the title held; `hold_lower` lowered `held_from` but could not fill or replace
                // it yet). Until 2026-11-28 counted as "view dimension not supported".
                Err(NoRange::BelowBase) => {
                    let (base, first) = (img.base, viewdesc::range(srv, desc, img.mips + img.base, img.layers).map_or(0, |r| r.1));
                    self.note("view starts below its image's first level (null until the image has that level)", || format!("{resource:#x} view from {first}, image from {base}"));
                    self.write_null_slot(index);
                    return Exit::Retry;
                }
            };
            let vfmt = if desc[0] == 0 || img.depth { img.fmt } else { fmt::dxgi(desc[0], false).map_or(img.fmt, |f| f.0) };
            // ResourceMinLODClamp, as vkd3d-proton's vkd3d_setup_texture_view (resource.c:5806-5830): the clamp
            // is absolute; past the view's last level the view is null; above its first level it becomes the
            // view's minLod (VK_EXT_image_view_min_lod), else the first level rounds down to it. A streaming
            // title clamps sampling above the levels it has not loaded yet: their memory holds other bytes.
            let mut min_lod = 0;
            let clamp = if srv { (viewdesc::srv_min_lod(desc) - img.base as f32).max(0.0) } else { 0.0 };
            if clamp > 0.0 {
                let fixed = |v: f32| (v * 256.0) as i64;
                if fixed(clamp) > fixed((mip + mips).saturating_sub(1) as f32) {
                    self.note("texture view clamped past its last level (null, as vkd3d-proton)", || format!("{resource:#x} clamp {clamp} levels {mip}+{mips}"));
                    self.write_null_slot(index);
                    return Exit::Final("the clamp is the words' and past the view's last level (an image replaced by one with more levels has its slots written again, hold_lower)");
                }
                if clamp > mip as f32 {
                    self.min_lod_views += 1;
                    if self.d.min_lod {
                        min_lod = (fixed(clamp) as f32 / 256.0).to_bits();
                    } else {
                        let first = clamp as u32;
                        mips -= first - mip;
                        mip = first;
                    }
                }
            }
            let key = ViewKey { image: img.image, ty, fmt: vfmt, mip, mips, layer, layers, min_lod, comps: viewdesc::components(srv, desc, img.depth) };
            if let Some(d) = self.slot_dbg.get_mut(&index) {
                d.push_str(&format!(" => {ty:?} {vfmt:?} mips {mip}+{mips} layers {layer}+{layers} of {}x{} ({} mips)", img.desc.width, img.desc.height, img.mips));
            }
            let depth = img.depth;
            if depth && !srv {
                // Unordered access to a depth texture: a view of the colour twin of the plane it
                // names (`depth_twin`, boxon-gpu-vk `twin_uav`).
                let plane = if viewdesc::uav_stencil(desc) { PLANE_STENCIL } else { PLANE_DEPTH };
                match self.twin_view(resource, plane, key) {
                    Some(r) => {
                        self.twin_slots.insert(index, (resource, plane));
                        // C9 evidence (closure C4): a twin shown in a slot written with the Execute's
                        // index slots (reached by a computed index) until a table read names it.
                        if self.index_slots {
                            self.twin_indexed.insert(index);
                        }
                        self.read_hooks.insert(index);
                        r
                    }
                    None => {
                        self.fail("unordered view of a depth texture without a twin", || format!("{resource:#x} {vfmt:?} plane {plane}"));
                        self.write_null_slot(index);
                        return Exit::Retry;
                    }
                }
            } else {
                let key = if srv { Some(key) } else { self.uav_key(key, img.fmt, &{ img.desc }) };
                let Some(key) = key else {
                    self.write_null_slot(index);
                    return Exit::Final("the device cannot store to the view's format, or the image was made without storage usage (noted in uav_key)");
                };
                self.view_for(key, depth, srv)
            }
        };
        match r {
            Ok(view) => {
                let im = match self.twin_slots.get(&index) {
                    Some(&k) if k.0 == resource => self.twins.get(&k).map(|t| t.image),
                    _ => self.images.get(&resource).map(|i| i.image),
                };
                self.texback_slot(index, (!srv).then_some(resource));
                // (An image made while earlier batches run is shown at once: the slot changes with
                // the next submission's slot update, which no earlier batch reads, slotstore.rs.)
                let blob = self.img_blob(binding, view);
                self.queue_desc(binding, index, &blob);
                self.replica_slot_image(index);
                self.show_image(index, im);
                if self.placed_keys.contains_key(&resource) || self.evictable(resource) {
                    self.slot_set(index, Some(resource));
                }
                self.xp_built(index);
                self.slot_read_hooks(v.addr, index);
                Exit::Written
            }
            Err(e) => {
                self.note("view creation failed", || e);
                self.write_null_slot(index);
                Exit::Retry
            }
        }
    };
        let exit = body();
        self.slot_exit(v.addr, exit);
        self.stride_zeros_owed();
        // Counted, not timed (two clock reads per write were a measurable cost; the time is in
        // live's slot_reads).
        self.hot_counts.inc_write_view();
    }

    /// Shared setup for fast-path slot writes (`write_constant_slot`, `write_placed_buffer_slot`):
    /// runs `slot_read_at` hooks, conflict detection, and resets only image/read-hook state
    /// (avoiding `buffer_slots.remove` + `stride_owed` churn since `write_buffer` overwrites the
    /// slot's stride/buffer state immediately). Returns `None` when watch logging is enabled or
    /// the slot is out of heap bounds.
    #[inline]
    fn begin_fast_slot(&mut self, addr: u64, fast_idx: Option<u32>) -> Option<u32> {
        static WATCH_SH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if self.watch.is_some() || *WATCH_SH.get_or_init(|| crate::envc!("VKB_WATCH_SHADER").is_ok()) {
            return None;
        }
        let index = match fast_idx {
            Some(i) => i,
            None => self.slot_index(addr)?,
        };
        if !self.slot_in_arrays(index) {
            return None;
        }
        if self.precise && !self.direct {
            if !self.index_slots {
                self.cur_reads.insert(addr);
            }
            if self.epoch_reads.contains(&addr) {
                self.conflict = true;
            }
        }
        if self.image_slots.contains(index) && self.image_slots.remove(index) {
            self.slot_set(index, None);
            self.show_image(index, None);
        }
        if self.read_hooks.remove(index) {
            self.twin_slots.remove(&index);
            self.texback_slot(index, None);
            self.exact.detach(index, self.hold_serial());
        }
        if self.stride_owed.is_some() {
            self.stride_zeros_owed();
        }
        self.slot_writes.0 += 1;
        if !self.live && !self.written.insert(index) {
            self.slot_writes.1 += 1;
        }
        // A buffer view's write (the fast paths write nothing else): null after it, the view has no memory.
        self.mt_why(index, crate::mattrack::WRITTEN);
        lap(2);
        Some(index)
    }

    /// Shared teardown for fast-path slot writes (retry cleanup, counter).
    #[inline]
    fn end_fast_slot(&mut self, addr: u64) {
        if !self.slot_retry.is_empty() {
            if let Some(tries) = self.slot_retry.done(addr) {
                self.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
            }
        }
        self.hot_counts.inc_write_view();
        lap(7);
    }

    /// Fast path for `ResolvedRef::NotAView` / `Stale` (`live/slots.rs`): avoids building `SlotView`,
    /// closure overhead in `write_slot`, and redundant `Job::Null` writes when the slot is already null.
    #[inline]
    pub(crate) fn write_not_a_view_slot(&mut self, addr: u64, fast_idx: Option<u32>, words: [u32; 3]) -> bool {
        if self.watch.is_some() {
            return false;
        }
        let index = fast_idx.or_else(|| self.slot_index(addr));
        if self.precise && !self.direct {
            if !self.index_slots {
                self.cur_reads.insert(addr);
            }
            if self.epoch_reads.contains(&addr) {
                self.conflict = true;
            }
        }
        if self.hot_counts.record_not_a_view() {
            self.note("slot is not a view", || format!("{addr:#x} {words:x?}"));
        }
        if let Some(index) = index {
            // Pass B v2: a slot the card expanded is nulled there, by one record (expand.rs).
            if self.xp.on && self.xp_null(addr, index) {
                self.mt_why(index, umem::mattrack::Slot::NotAView as u8);
                self.end_fast_slot(addr);
                return true;
            }
            if !self.image_slots.contains(index)
                && !self.read_hooks.contains(index)
                && self.stride_owed.is_none()
            {
                let had_buf = self.buffer_slots.remove(index);
                let had_nn = u64::from(index) >= SLOT_STRIDES_COUNT || self.non_null_slots.remove(index);
                if had_nn {
                    self.desc_job(descjob::Job::Null {
                        index,
                        zero_stride: had_buf && self.strides.is_some(),
                    });
                } else if had_buf {
                    if let Some(st) = self.strides.as_ref().map(|b| b.buf) {
                        self.queue_write(st, u64::from(index) * 4, &0u32.to_le_bytes());
                        self.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
                    }
                }
            } else {
                self.slot_reset(index);
                self.write_null_slot(index);
                self.stride_zeros_owed();
            }
            lap(4);
            self.mt_why(index, umem::mattrack::Slot::NotAView as u8);
        }
        self.end_fast_slot(addr);
        true
    }

    /// True when the renderer is collecting `descjob` batches in live direct mode with no debug
    /// watches active, allowing aligned non-zero buffer/CBV slot writes to push `BufJob` directly.
    #[inline]
    pub(crate) fn can_fast_aside_buf(&self) -> bool {
        static DEBUG_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dbg = *DEBUG_ENV.get_or_init(|| {
            crate::envc!("VKB_WATCH_SHADER").is_ok()
                || crate::envc!("VKB_COVER").is_ok()
                || crate::envc!("VKB_WATCH_BIND").is_ok()
        });
        !dbg
            && self.live
            && self.direct
            && self.watch.is_none()
            && self.slot_dbg.is_empty()
            && self.strides.is_some()
            && self.aside.borrow().is_collecting()
    }

    /// Ultra-fast inline path for aligned non-zero untyped buffer / CBV slot writes while
    /// `can_fast_aside_buf()` holds.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_aligned_buf_aside(
        &mut self,
        slot_addr: u64,
        index: u32,
        kind: u32,
        cbv: bool,
        twin: bool,
        addr: u64,
        len: u64,
        entry: u32,
    ) -> bool {
        if !self.slot_in_arrays(index)
            || u64::from(index) >= SLOT_STRIDES_COUNT
            || self.image_slots.contains(index)
            || self.read_hooks.contains(index)
            || self.stride_owed.is_some()
        {
            return false;
        }
        // (This path collects its job itself: no scope check passes, expand.rs `xp_cpu_write`.)
        if self.xp.on {
            self.xp_cpu_write(index);
        }
        self.view_addr.insert_at(slot_addr, Some(index), addr);
        lap(6);
        let entry_opt = if cbv {
            self.buffer_slots.remove(index).then_some(0)
        } else {
            self.buffer_slots.insert(index);
            Some(entry)
        };
        self.non_null_slots.insert(index);
        let mut job = descjob::BufJob { index, kind, cbv, twin, addr, len, texel: None, entry: entry_opt, replica: 0, replica_len: 0 };
        self.replica_buf_job(&mut job);
        self.aside.get_mut().push_buf(job);
        lap(4);
        self.slot_writes.0 += 1;
        self.end_fast_slot(slot_addr);
        true
    }

    /// Fast path for inline `View::Shader` / `View::Unordered` buffer writes (`d[1] == 1`).
    pub(crate) fn write_resource_buffer_slot(&mut self, addr: u64, fast_idx: Option<u32>, srv: bool, resource: u64, desc: &[u32; 10]) -> bool {
        let Some(&(base, rsize)) = self.buffers.get(&resource) else {
            return false;
        };
        let Some(index) = self.begin_fast_slot(addr, fast_idx) else {
            return false;
        };
        let (first, num, stride, raw) = viewdesc::buffer(srv, desc);
        self.write_buffer_view_at(index, addr, fast_idx, srv, base, rsize, desc[0], first, num, stride, raw);
        self.end_fast_slot(addr);
        true
    }

    /// Fast path for inline `View::Constant` writes (`live/slots.rs`): avoids `SlotView`
    /// resolution and duplicate `slot_index` lookups. Returns `false` when the slot needs
    /// full `write_slot` handling.
    pub(crate) fn write_constant_slot(&mut self, addr: u64, fast_idx: Option<u32>, address: u64, size: u32) -> bool {
        let Some(index) = self.begin_fast_slot(addr, fast_idx) else {
            return false;
        };
        let _ = self.write_buffer_at(index, addr, fast_idx, 0, address, u64::from(size), 0, true, false, None, false);
        self.end_fast_slot(addr);
        true
    }

    /// Fast path for inline `View::Placed` buffer writes (`resource[0] == 1`): avoids building a
    /// full 128-byte `View::Placed` + `SlotView` copy.
    pub(crate) fn write_placed_buffer_slot(&mut self, addr: u64, fast_idx: Option<u32>, unordered: bool, base: u64, rsize: u64, desc: &[u32; 10]) -> bool {
        let Some(index) = self.begin_fast_slot(addr, fast_idx) else {
            return false;
        };
        let (first, num, stride, raw) = viewdesc::buffer(!unordered, desc);
        let raw = raw || desc[0] == 39;
        if first != 0 {
            self.note("placed buffer view with a first element", || format!("slot {index} first {first} num {num} stride {stride} fmt {}", desc[0]));
        }
        self.write_buffer_view_at(index, addr, fast_idx, !unordered, base, rsize, desc[0], first, num, stride, raw);
        self.end_fast_slot(addr);
        true
    }

    /// Fast path for existing texture SRV/UAV writes (`Some(true)` = written & cacheable,
    /// `None` = fall back to `write_slot`).
    pub(crate) fn write_existing_texture_slot(
        &mut self,
        addr: u64,
        fast_idx: Option<u32>,
        srv: bool,
        resource: u64,
        desc: &[u32; 10],
        known_placed: bool,
        entry: Option<(u32, u32)>,
    ) -> Option<bool> {
        static WATCH_SH_TEX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if resource == 0 || self.watch.is_some() || *WATCH_SH_TEX.get_or_init(|| crate::envc!("VKB_WATCH_SHADER").is_ok()) {
            return None;
        }
        let index = fast_idx.or_else(|| self.slot_index(addr))?;
        if !self.slot_in_arrays(index) {
            return None;
        }
        let &img = self.images.get(&resource)?;
        // The entry's translation, when this record was translated before (into another slot):
        // only the slot's own writes remain.
        if let Some((e, generation)) = entry
            && let Some(Some(hit)) = self.tex_entry_cache[usize::from(!srv)].get(e as usize)
            && hit.generation == generation
            && hit.resource == resource
            && hit.epoch == img.epoch
        {
            let hit = *hit;
            lap(3);
            return self.write_texture_slot_bytes(addr, index, srv, resource, hit.image, hit.binding, &hit.blob, hit.min_lod, known_placed);
        }
        if img.depth && !srv {
            return None;
        }
        let (ty, mut mip, mut mips, layer, layers) = view_range(srv, desc, &img).ok()?;
        let orig_mip = mip;
        let vfmt = if desc[0] == 0 || img.depth { img.fmt } else { fmt::dxgi(desc[0], false).map_or(img.fmt, |f| f.0) };
        let mut min_lod = 0;
        let clamp = if srv { (viewdesc::srv_min_lod(desc) - img.base as f32).max(0.0) } else { 0.0 };
        if clamp > 0.0 {
            let fixed = |v: f32| (v * 256.0) as i64;
            if fixed(clamp) > fixed((mip + mips).saturating_sub(1) as f32) {
                return None;
            }
            if clamp > mip as f32 {
                if self.d.min_lod {
                    min_lod = (fixed(clamp) as f32 / 256.0).to_bits();
                } else {
                    let first = clamp as u32;
                    mips -= first - mip;
                    mip = first;
                }
            }
        }
        let key = ViewKey { image: img.image, ty, fmt: vfmt, mip, mips, layer, layers, min_lod, comps: viewdesc::components(srv, desc, img.depth) };
        let key = if srv { Some(key) } else { self.uav_key(key, img.fmt, &img.desc) }?;
        let view = self.view_for(key, img.depth, srv).ok()?;
        let binding = if srv { 0 } else { 1 };
        let blob = self.img_blob(binding, view);
        let min_lod = clamp > orig_mip as f32;
        if let Some((e, generation)) = entry {
            let cache = &mut self.tex_entry_cache[usize::from(!srv)];
            if cache.len() <= e as usize {
                cache.resize(e as usize + 1, None);
            }
            cache[e as usize] = Some(crate::imgview::TexEntryHit { generation, resource, epoch: img.epoch, image: img.image, binding, blob, min_lod });
        }
        lap(3);
        self.write_texture_slot_bytes(addr, index, srv, resource, img.image, binding, &blob, min_lod, known_placed)
    }

    /// A texture view's slot writes, its translation done: the descriptor bytes, the slot's state
    /// (strides, unordered views, the image it shows, the budget's naming) and its hooks.
    #[allow(clippy::too_many_arguments)]
    fn write_texture_slot_bytes(&mut self, addr: u64, index: u32, srv: bool, resource: u64, image: vk::Image, binding: u32, blob: &crate::Blob, min_lod: bool, known_placed: bool) -> Option<bool> {
        let index = self.begin_fast_slot(addr, Some(index))?;
        if self.buffer_slots.remove(index) {
            self.stride_owed = Some(index);
            self.stride_zeros_owed();
        }
        if min_lod {
            self.min_lod_views += 1;
        }
        self.texback_slot(index, (!srv).then_some(resource));
        self.queue_desc(binding, index, blob);
        self.replica_slot_image(index);
        lap(4);
        self.show_image(index, Some(image));
        if known_placed || self.placed_keys.contains_key(&resource) || self.evictable(resource) {
            self.slot_set(index, Some(resource));
        }
        self.xp_built(index);
        lap(5);
        self.slot_read_hooks(addr, index);
        self.end_fast_slot(addr);
        Some(true)
    }

    /// Fast path for placed texture SRV/UAV writes whose placed image already exists.
    pub(crate) fn write_placed_texture_slot(
        &mut self,
        addr: u64,
        fast_idx: Option<u32>,
        unordered: bool,
        resource: &[u32; 14],
        rest: &[u32; 14],
        address: u64,
    ) -> Option<bool> {
        if address == 0 {
            return None;
        }
        let mut key_words = *resource;
        key_words[1] = 0;
        key_words[13] = 0;
        let alias = if self.targets_at.contains_key(&address) {
            let mut b = [0u8; 56];
            for (i, w) in key_words.iter().enumerate() {
                b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            ResourceDesc::parse(&b).and_then(|rd| self.alias_at(address, &rd))
        } else {
            None
        };
        let id = match alias {
            Some(aid) => aid,
            None => {
                let &pid = self.placed_ids.get(&(address, key_words))?;
                let first = if !unordered && rest[1] == 4 { rest[4].min(15) } else { 0 };
                if self.held_from.get(&pid).is_some_and(|&h| first < h) {
                    return None;
                }
                pid
            }
        };
        let desc: &[u32; 10] = rest[..10].try_into().unwrap();
        self.write_existing_texture_slot(addr, fast_idx, !unordered, id, desc, alias.is_none(), None)
    }

    /// What a slot write's exit asks for (`Exit::after`): the retry of a failure that can pass, the
    /// words out of live's cache, or nothing.
    fn slot_exit(&mut self, addr: u64, exit: Exit) {
        // The material tracker's cause of a null slot (mattrack.rs `mt_slot`).
        let null_view = std::mem::take(&mut self.mt_null_view);
        if crate::mattrack::why_on()
            && let Some(index) = self.slot_index(addr)
        {
            self.mt_why(index, crate::mattrack::exit_code(exit, null_view));
        }
        match exit.after() {
            After::Retry => {
                self.slot_retry.clock(self.frame_no);
                let tries = self.slot_retry.failed(addr);
                self.note("slot left null for a cause that can pass (written again later)", || format!("{addr:#x} (try {tries})"));
                return;
            }
            After::Uncache => self.uncache.push(addr),
            After::Keep => {}
        }
        // Whatever retry the slot owed is over: it is written, or its words changed.
        if !self.slot_retry.is_empty() {
            if let Some(tries) = self.slot_retry.done(addr) {
                if exit == Exit::Written {
                    self.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                }
            }
        }
    }

    /// A slot due to be written again (`take_retry_slots`) is not written after all: its words
    /// are no longer readable title memory, or Live leaves it null (`Live::stale_words`). Its
    /// retry is over; the title's next write of the slot is an ordinary one.
    pub fn retry_dropped(&mut self, addr: u64, why: &str) {
        self.slot_retry.done(addr);
        self.note(why, || format!("{addr:#x}"));
    }

    /// Before a slot is written (`write_view`): what it showed goes (its image, twin, copy of an
    /// unaligned view, stride table entries).
    pub(crate) fn slot_reset(&mut self, index: u32) {
        if self.image_slots.remove(index) {
            self.slot_set(index, None);
            self.show_image(index, None);
        }
        if self.read_hooks.remove(index) {
            self.twin_slots.remove(&index);
            self.texback_slot(index, None);
            self.exact.detach(index, self.hold_serial());
        }
        // As boxon-gpu-vk's slot write: stride 0 and address 0 unless the new view is a buffer's
        // (`write_buffer` writes those); only for slots that held a buffer view, the rest are 0.
        // Owed until the write ends (`write_slot`): a buffer view written over a buffer view
        // writes its own entries, and the zeros before them were two jobs per slot for nothing.
        self.stride_zeros_owed();
        if self.buffer_slots.remove(index) {
            self.stride_owed = Some(index);
        }
    }

    /// The zero stride entries `slot_reset` owes, unless `write_buffer` wrote the slot's own.
    pub(crate) fn stride_zeros_owed(&mut self) {
        let Some(index) = self.stride_owed.take() else { return };
        if let Some(st) = self.strides.as_ref().map(|b| b.buf) {
            self.queue_write(st, u64::from(index) * 4, &0u32.to_le_bytes());
            self.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
        }
    }

    /// Slot `index` shows `new` now (None: no evictable image).
    pub(crate) fn slot_set(&mut self, index: u32, new: Option<u64>) {
        // Rule 32 (stage M4): a slot shows an image bound in place only while its pages are the title's.
        if !self.in_place.is_empty()
            && let Some(image) = new.and_then(|id| self.images.get(&id)).map(|i| i.image)
        {
            self.in_place_use(image, "a descriptor slot showing an image bound in place");
        }
        if let Some(id) = new {
            umem::texpath::published(id);
            // A descriptor shows it from now on: an owed fill (C8.4) is made ahead of this
            // Execute's lists (`refresh_dirty` follows the slot writes).
            if self.derived_fill_owed(id) {
                self.texw.dirty.insert(id);
                self.texw.forced.insert(id);
            }
        }
        let old = self.slot_img.get_mut(index as usize).map_or(0, std::mem::take);
        if old != 0 {
            if let Some(n) = self.naming.get_mut(&old) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    self.naming.remove(&old);
                    self.reserve.naming.del(old);
                    self.unnamed_put(old);
                }
            }
        }
        if let Some(id) = new {
            if self.slot_img.len() <= index as usize {
                self.slot_img.resize(index as usize + 1, 0);
            }
            self.slot_img[index as usize] = id;
            self.image_slots.insert(index);
            // Pass B item 4: a view-table entry just given a copy is in use (the frames that
            // sample it are still to come), and no longer the null one of an eviction.
            if crate::entry_index(index) {
                self.entry_use.touch(index, self.entry_use_present);
                self.entry_use.evicted.remove(&index);
                self.entry_use.idle_copies.remove(&id);
            }
            if !self.twins.is_empty() && self.has_twin(id) {
                self.read_hooks.insert(index);
            }
            if !self.naming.contains_key(&id) {
                self.reserve.naming.add(id);
            }
            let n = self.naming.entry(id).or_insert(0);
            *n += 1;
            let naming = *n as usize;
            let slots = self.img_slots.entry(id).or_default();
            slots.push(index);
            // A list of every slot that ever showed `id` (its readers filter by `slot_img`): the
            // title writes the same views into a ring of slots, so it grew by a push per write
            // without end. Kept to the slots that show it now when it is twice that long.
            if slots.len() > 2 * naming + 16 {
                let img = &self.slot_img;
                slots.retain(|&s| img.get(s as usize) == Some(&id));
                slots.sort_unstable();
                slots.dedup();
            }
            self.unnamed_drop(id);
            if self.texw.wake_deferred(id) && !self.index_slots {
                self.refresh_dirty();
            }
        }
    }

    /// Null descriptors at a shader-visible slot, in every binding it can be read through (and its
    /// raw twin).
    pub(crate) fn write_null_slot(&mut self, index: u32) {
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::NullWrites, 1);
        if self.image_slots.contains(index) {
            self.show_image(index, None);
        }
        // Its copy of an unaligned view, if any, is no longer shown here.
        if self.read_hooks.contains(index) && !self.exact.is_empty() {
            self.exact.detach(index, self.hold_serial());
        }
        let zero_stride = self.stride_owed == Some(index) && self.strides.is_some();
        if zero_stride {
            self.stride_owed = None;
        }
        let need_null = u64::from(index) >= SLOT_STRIDES_COUNT || self.non_null_slots.remove(index);
        if need_null {
            self.desc_job(descjob::Job::Null { index, zero_stride });
        } else if zero_stride {
            if let Some(st) = self.strides.as_ref().map(|b| b.buf) {
                self.queue_write(st, u64::from(index) * 4, &0u32.to_le_bytes());
                self.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rule 24 for each kind of exit: the words stay in live's cache only where the slot shows
    /// what they name or can show nothing else.
    #[test]
    fn an_exit_that_did_not_write_uncaches_or_says_why_it_is_final() {
        assert_eq!(Exit::Written.after(), After::Keep);
        assert_eq!(Exit::Final("the words name no buffer").after(), After::Keep);
        assert_eq!(Exit::Retry.after(), After::Retry);
        assert_eq!(Exit::Uncached.after(), After::Uncache);
    }

    /// The body of `write_slot`'s closure, from this file's own text.
    fn write_slot_body() -> &'static str {
        let text = include_str!("slotwrite.rs");
        let from = text.find("let mut body = || -> Exit {").expect("write_slot's body");
        let to = from + text[from..].find("let exit = body();").expect("the body's end");
        &text[from..to]
    }

    /// Walks the exits of `write_slot` (audit proposal P1): every `return` names an [`Exit`], every
    /// slot nulled is followed by its exit within a few lines, a final exit gives a reason, an exit
    /// left to another mechanism names it, and nothing uncaches behind the exits' back.
    #[test]
    fn every_exit_of_write_slot_is_named() {
        let body = write_slot_body();
        let lines: Vec<&str> = body.lines().collect();
        let mut returns = 0;
        for (i, l) in lines.iter().enumerate() {
            let code = l.split("//").next().unwrap_or("");
            if code.contains("return") {
                returns += 1;
                assert!(code.contains("return Exit::"), "write_slot line {}: a return without an Exit: {l}", i + 1);
            }
            if code.contains("self.write_null_slot(index)") {
                let exit_follows = lines[i + 1..(i + 8).min(lines.len())].iter().any(|n| n.contains("Exit::"));
                assert!(exit_follows, "write_slot line {}: a slot nulled without an exit named after it", i + 1);
            }
            assert!(!code.contains("self.uncache.push"), "write_slot line {}: uncache through Exit::Uncached, not by hand", i + 1);
            let kind = "Exit::Final(\"";
            if let Some(at) = code.find(kind) {
                let reason = code[at + kind.len()..].split('"').next().unwrap_or("");
                assert!(reason.len() >= 20, "write_slot line {}: {kind} needs its reason: {l}", i + 1);
            }
        }
        // The exits known on 2026-11-28; a new one is added here on purpose. 31 with the two
        // structure-view exits (shader and placed shader view of dimension 11): `Exit::Written`, the
        // slot shows all such a view has to show (a null descriptor; its address is in the tables).
        // 32 with vram-3's: a copy let go because its source went, whose memory is not back (`Exit::Retry`).
        // 35 with the three destroyed-resource stale-descriptor exits (`was_destroyed`: `Exit::Final`).
        // 36 with pass B's bisection exit (`VKB_DIRECT_NULL`: an entry descriptor left null).
        // 35 without `hold_new`'s (2026-12-06: slots change with a submission's slot update, slotstore.rs).
        // 33 without the two refusals for want of room (2026-12-06: the budget's reclaimer makes room, residency.rs).
        assert_eq!(returns, 33, "write_slot's returns changed: name the new exit and update this count");
        assert_eq!(body.matches("Exit::Retry").count(), 10, "the exits tried again");
    }
}

/// See `VKB_DIRECT_NULL` in `write_slot`.
fn direct_null() -> Option<&'static Vec<String>> {
    static L: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    L.get_or_init(|| std::env::var("VKB_DIRECT_NULL").ok().map(|v| v.split(',').map(|s| s.trim().to_owned()).collect())).as_ref()
}

/// The sampled split of a slot's write into its steps (profile labels `LAP_STAGES`): for the slots
/// live/slots.rs `SlotTimer` times (one in 64), each `lap` gives the time since the last one to its
/// step, counted 64 times. Unsampled slots pay one thread-local read a lap.
pub(crate) const LAP_STAGES: [&str; 9] = [
    "live:    slot step: lookup (slot cache, index) (sampled x64)",
    "live:    slot step: resolve (view table) (sampled x64)",
    "live:    slot step: begin (slot index, the old image and hooks let go) (sampled x64)",
    "live:    slot step: texture translation (image, view, bytes) (sampled x64)",
    "live:    slot step: descriptor write (scope check, store, jobs) (sampled x64)",
    "live:    slot step: naming (show_image, slot_set) (sampled x64)",
    "live:    slot step: view address and stride state (sampled x64)",
    "live:    slot step: hooks and end (sampled x64)",
    "live:    slot step: the rest (cache insert, fallbacks) (sampled x64)",
];

thread_local! {
    static LAP: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
    static LAPS: std::cell::Cell<[(u64, u64); 9]> = const { std::cell::Cell::new([(0, 0); 9]) };
}

/// Starts (`on`) or ends the laps of a slot.
#[inline]
pub(crate) fn lap_start(on: bool) {
    LAP.with(|l| l.set(on.then(std::time::Instant::now)));
}

/// The time since the last lap of a sampled slot goes to step `k`.
#[inline]
pub(crate) fn lap(k: usize) {
    LAP.with(|l| {
        if let Some(t) = l.get() {
            let now = std::time::Instant::now();
            LAPS.with(|c| {
                let mut a = c.get();
                a[k].0 += (now - t).as_nanos() as u64 * 64;
                a[k].1 += 64;
                c.set(a);
            });
            l.set(Some(now));
        }
    });
}

/// The steps' sums since the last take.
pub(crate) fn lap_take() -> [(u64, u64); 9] {
    LAPS.with(|c| c.replace([(0, 0); 9]))
}

