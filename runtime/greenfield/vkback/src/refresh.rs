//! Live: keeping the textures filled from title memory up to date. The write watch's upkeep
//! (`watch_texture`, `gpu_wrote`, `title_written`) and the refills: `refresh_dirty` for the
//! textures the registry told (`derived_reach`) and those whose last refill was refused
//! (`TexWatch::refused`), and the polled `refresh_textures` (`VKB_TEX_POLL=1`). Moved out of
//! lib.rs (AGENTS.md rule 4) with the fix of audit A1. One write path: docs/xuma/one-write-path.md.

use crate::*;

impl VulkanBackend {
    /// Live: from now on, copy `id` is told of every write of its title memory (C8) and of every
    /// change of its pages (C0), through the derived registry. Every copy filled from title memory,
    /// the ones the GPU writes included: on the console the memory is the texture, and a copy is
    /// either what title memory holds or ahead of it (`TexWatch::gpu_ahead`).
    pub(crate) fn watch_texture(&mut self, id: u64, img: &Img, info: &frame::texture::TextureInfo) {
        const GPU_WRITTEN: u32 = 1 | 2 | 4;
        const UNORDERED: u32 = 4;
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { return };
        // Stage M4: the copy is what these title pages hold; when the title shows other pages there
        // it is filled again from what the address shows then (`derived_reach`).
        let t0 = crate::tick::Tick::now();
        self.derived_copy(id, (address, tiled_bytes));
        self.pf("tex:   watch: derived copy registered (umem)", t0);
        if self.tex_poll {
            return;
        }
        let t0 = crate::tick::Tick::now();
        self.texw.add(id, (address, tiled_bytes));
        self.pf("tex:   watch: added", t0);
        if img.desc.flags & GPU_WRITTEN != 0 {
            self.texw.gpu_kind.insert(id);
            self.texw.sync_on_store(id);
        }
        // An unordered texture that is not written back has no read hook on its slots
        // (`texback_slot`): which list stores through them is not known.
        if img.desc.flags & UNORDERED != 0 && !crate::texback::wanted(&img.desc) {
            self.texw.unordered_unhooked.insert(id);
        }
        // (An unordered slot written before the copy was watched shows it all the same.)
        if self.texw.unordered_unhooked.contains(&id) && self.texback.unordered_shows(id) {
            self.texw.unordered_named.insert(id);
        }
        // (`XUMA_TEXSTREAM`: with the batch, `stream_arm`, before the fills are submitted.)
        if !self.stream_batched() {
            let t0 = crate::tick::Tick::now();
            self.texw.publish();
            self.pf("tex:   watch: page guards armed (publish)", t0);
        }
    }

    /// Live: the GPU writes copy `id` in the list being recorded (the destination of a copy or a
    /// resolve, a bound target, a clear). A fill from title memory still due to it is recorded
    /// first, so that it runs ahead of this write on the queue (a write of part of the texture
    /// lands over what title memory held, as on the console); from then on the copy is ahead of its
    /// title memory. It stays watched (audit P1-2: until 2026-12-06 a copy destination left the
    /// watch here and was never told again, of writes or of remaps).
    pub(crate) fn gpu_wrote(&mut self, id: u64) {
        if !self.texw.watched(id) {
            return;
        }
        // (`XUMA_TEXSTREAM`: guards batched to the submission, `stream_arm`.) The copy's guard
        // must be up before a GPU write to it is recorded: a store that lands between the two is
        // then seen in its order (before: in title memory, under the GPU write, as on the
        // console; after: a fault reported after the write). Armed later, the store was only
        // found by a fingerprint at the batch and its order to the GPU write was lost (vk329:
        // C8 "a missed synchronisation" under STRICT).
        if self.stream_batched() && self.texw.has_requests() {
            self.texw.publish();
            self.stream.counts[5] += 1;
        }
        // (An owed fill goes first whatever the copy's authority: an exact title write or a page
        // change made title memory its truth, and this GPU write lands over it. A fill that is only
        // due, not owed, is not made over a copy that is ahead.)
        if self.derived_fill_owed(id) || (!self.texw.gpu_ahead.contains(&id) && (self.texw.wake_deferred(id) || self.texw.dirty.contains(&id))) {
            self.refill_before_gpu_write(id);
            self.texw.dirty.insert(id);
            self.texw.forced.insert(id);
            self.refresh_dirty();
        }
        self.texw.gpu_writes(id);
    }

    /// Live: the page guards saw stores in `ranges` of title memory (`vicrec::event::WRITTEN`: 64
    /// KiB blocks, in the batch the event being handled leads). One write path (contract C8,
    /// audit P1-4): reported to the derived registry as a write by page, at the event being
    /// handled; every object the blocks overlap, through any address that showed their pages at
    /// this position, is told at the next `derived_reach`. Until 2026-12-06 the texture watch
    /// matched these itself against indexes of its own and dropped those over GPU-written copies.
    pub fn title_written(&mut self, ranges: &[(u64, u64)]) {
        // (The top 16 bits of each address: why the PE side noted the range, boxon-gpu-vk
        // watch/live.rs `origin`; kept per block for the C8 error, `derived_store_conflict`.)
        let ranges: Vec<(u64, u64)> = ranges.iter().map(|&(a, l)| {
            let o = (a >> 48) as u16;
            let a = a & ((1 << 48) - 1);
            if self.write_origin.len() > 1 << 16 {
                self.write_origin.clear();
            }
            let mut b = a >> 16;
            while b < (a + l).div_ceil(1 << 16) {
                self.write_origin.insert(b, o);
                b += 1;
            }
            (a, l)
        }).collect();
        self.gap_reports(&ranges);
        let t0 = crate::tick::Tick::now();
        umem::derived::wrote_all_at(&ranges, self.cur_seq, umem::derived::Writer::TitlePage);
        self.pf_batch("tex:  guard reports told to the registry (one lock round an event)", t0, ranges.len() as u64);
    }

    /// A copy read `id`: idle from now on, not since its last slot went, and wakes any
    /// deferred dirty refill of `id` before the copy reads it.
    pub(crate) fn used_now(&mut self, id: u64) {
        self.life.partial_copied += u64::from(self.texw.is_partial(id));
        if let Some(u) = self.unnamed.get_mut(&id) {
            *u = (std::time::Instant::now(), self.frame_no);
            self.reserve.touched_frame = self.frame_no;
        }
        // An owed fill (C8.4) is made before this use, wherever the texture waits: deferred, dirty,
        // or in the retry queue of an earlier refusal (a texture made before its pages arrived: its
        // first fill was refused, the page shown since owes it one; until 2026-12-06 that fill
        // waited for the retry's next present and the copy was read empty meanwhile).
        if self.texw.wake_deferred(id) || self.texw.dirty.contains(&id) || self.derived_fill_owed(id) {
            self.texw.dirty.insert(id);
            self.texw.forced.insert(id);
            self.refresh_dirty();
        }
        self.derived_check_stale_uses(Some(id));
    }

    /// Live: fills the dirty textures again, all of them into the setup command buffer (which goes
    /// ahead of the next batch: no submission or wait of their own). Called before each Execute's
    /// lists and at presents.
    pub fn refresh_dirty(&mut self) {
        let (byte_limit, limit_us) = crate::texwatch::refresh_limits();
        if self.tex_poll {
            return self.refresh_textures(byte_limit);
        }
        // The textures the slot reads noticed: registered now, filled first below.
        self.stream_drain();
        let c0 = crate::lat::cpu_start();
        self.refresh_dirty_inner(byte_limit, limit_us);
        self.pf_cpu("cpu: tex: refresh dirty", c0);
    }

    /// A/B `XUMA_GUARDS=refresh` (texwatch.rs `guards_mode`): with no guard, every watched copy a
    /// slot shows is due and forced (outside the budget), at each Execute before its lists.
    pub(crate) fn refresh_all_shown(&mut self) {
        if crate::texwatch::guards_mode() != crate::texwatch::GuardsMode::Refresh {
            return;
        }
        let shown: Vec<u64> = self.naming.keys().copied().filter(|&id| self.texw.watched(id)).collect();
        for id in shown {
            self.texw.dirty.insert(id);
            self.texw.forced.insert(id);
        }
    }

    fn refresh_dirty_inner(&mut self, byte_limit: u64, limit_us: u64) {
        self.texw.refresh_begin_frame(self.frame_no);
        // The refused refills whose next try is due (`backoff`) are dirty again.
        self.texw.tick(self.frame_no);
        if self.texw.dirty.is_empty() || self.tex.is_none() {
            return;
        }
        // Forced IDs (woken by `used_now` before a copy reads them) always go first and ignore
        // the remaining per-present budget so copy sources are never stale.
        let (mut active, mut normal) = (Vec::new(), Vec::new());
        for id in self.texw.take_dirty() {
            if self.texw.forced.remove(&id) {
                active.push((id, true));
            } else if self.naming.contains_key(&id) && self.tex_keys.get(&id).is_some_and(|k| k.1 == GPU_UNFILLED) {
                // Never filled and a slot shows it: its first fill is owed before the next lists
                // (C3: the bytes are in title memory; C8.4), not inside the refresh budget. vk166:
                // 4,218 textures a slot showed were never filled (black for up to 470 s): the budget
                // went to forced refills every present and their turn never came.
                active.push((id, true));
            } else if self.naming.contains_key(&id) {
                normal.push((id, false));
            } else {
                umem::texpath::put(id, umem::texpath::Put::Unnamed);
                self.texw.deferred.insert(id);
            }
        }
        // No texture waits behind the same ones present after present (the dirty set comes in id
        // order and the budget cuts the list): those never filled go first, then the turn goes on
        // from where the last refresh stopped (`texwatch::refresh_order`).
        let unfilled: std::collections::HashSet<u64> = normal.iter().map(|n| n.0).filter(|id| self.tex_keys.get(id).is_some_and(|k| k.1 == GPU_UNFILLED)).collect();
        crate::texwatch::refresh_order(&mut normal, self.texw.refresh_cursor, |id| unfilled.contains(&id));
        active.extend(normal);
        if active.is_empty() {
            return;
        }
        // Bounded per present (`VKB_REFRESH_MS`, default 4 ms of recording, and `VKB_REFRESH_MB`,
        // default 64 MiB): the renderer thread also answers the title's fences; what is left stays
        // dirty for the next present.
        let t0 = crate::tick::Tick::now();
        let (mut temps, mut work) = (vec![], vec![]);
        self.texw.in_refresh = true;
        let mut ids = active.into_iter();
        while let Some((id, is_forced)) = ids.next() {
            if !is_forced && self.texw.refresh_over_budget_with(self.frame_no, t0.elapsed().as_micros() as u64, byte_limit, limit_us) {
                self.texw.dirty.insert(id);
                umem::texpath::put(id, umem::texpath::Put::Budget);
                for (rest, _) in ids.by_ref() {
                    umem::texpath::put(rest, umem::texpath::Put::Budget);
                    self.texw.dirty.insert(rest);
                }
                break;
            }
            let (Some(img), Some(&(k, old))) = (self.images.get(&id).copied(), self.tex_keys.get(&id)) else {
                umem::texpath::put(id, umem::texpath::Put::Unwatched);
                // Rule 32 (C8.2, audit P1-2): a copy whose image is alive never leaves the watch
                // while writes of its memory can still be reported. (Its image gone: nothing left
                // to fill.)
                if self.images.contains_key(&id) {
                    self.fail("texture watch: a live copy due a fill has no key to be filled with (it leaves the watch: later writes of its memory do not reach it)", || format!("{id:#x}"));
                }
                // No image or no key to fill it from title memory: it leaves the watch, and no fill
                // can be owed any more (C8.6). vk170: one copy that left the watch this way kept its
                // owed mark and raised the stale-use error at its next use.
                self.derived_copy_unwatched(id);
                self.texw.remove(id);
                continue;
            };
            // The authority (docs/xuma/one-write-path.md section 4): a copy ahead of its title
            // memory is filled from it only when a fill is owed (an exact title write, other
            // pages at its address). Anything else that made it dirty (a retry due by time, a
            // partial fill's turn) would put older bytes over the GPU's.
            if old != GPU_UNFILLED && self.texw.gpu_ahead.contains(&id) && !self.derived_fill_owed(id) {
                self.texw.authority_kept += 1;
                continue;
            }
            if !is_forced {
                self.texw.refresh_cursor = id;
            }
            if old == GPU_UNFILLED {
                // Its first fill was refused for now: the whole first fill again (`upload`: the
                // provider's description, the levels held, the watch). Refused again, it keeps
                // its place in the retries; anything else that leaves it without a key ends them.
                self.tex_keys.remove(&id);
                let r = self.upload(id, &img, Some(k));
                if let Err(e) = r {
                    self.note("texture first fill failed at a retry (tried again later)", || format!("{id:#x}: {e}"));
                    self.tex_key_put(id, (k, GPU_UNFILLED));
                    self.texw.refused(id);
                } else if self.tex_filled(id) {
                    self.refreshed.0 += 1;
                    self.texw.refresh_bytes += crate::img_bytes(&img);
                    self.refill_counted(id, crate::img_bytes(&img), is_forced);
                    self.note("texture filled at a retry of its first fill (its memory was not all there before)", || format!("{id:#x}"));
                } else if !self.tex_keys.contains_key(&id) {
                    // Not filled from title memory after all (the provider's answer now): it leaves
                    // the watch and the registry together.
                    umem::texpath::put(id, umem::texpath::Put::Unwatched);
                    self.derived_copy_unwatched(id);
                    self.texw.remove(id);
                }
                continue;
            }
            // GPU-filled: the description is kept from the first fill (no provider call), shared, not
            // copied (a deep clone of its subresources per refresh before).
            let kept = if old == GPU_FILLED { self.fill_info.get(&id).cloned() } else { None };
            // A partly filled texture due by time alone: read again only if more of its memory is mapped now.
            let timer = self.texw.by_timer(id);
            if timer {
                umem::texpath::put(id, umem::texpath::Put::Timer);
            }
            if let (true, Some(info)) = (timer, kept.as_ref()) {
                let held = self.tm.as_ref().map_or(0, |t| t.backing_held(fill::address_of(info), fill::tiled_of(info)).iter().map(|r| r.1).sum());
                if self.texw.partial_unchanged(id, held) {
                    self.derived_fill_not_owed(id);
                    continue;
                }
            }
            let got = match kept {
                Some(info) => Some((info, None)),
                None => {
                    let t1 = crate::tick::Tick::now();
                    let r = (self.tex.as_mut().unwrap())(&k);
                    self.pf("tex:  of which provider (description, CPU detile)", t1);
                    r.map(|(i, d)| (std::sync::Arc::new(i), d))
                }
            };
            match got {
                Some((info, None)) if old == GPU_FILLED => {
                    let t1 = crate::tick::Tick::now();
                    // A refill may be put off when the fill ring is full (it has contents already and
                    // comes again). Not a forced one: it is owed before the lists of this Execute
                    // (C8.4), so it waits for room in the ring as a first fill does (vk156: fifteen
                    // forced refills met a full ring, were put off, and their copies drawn behind
                    // the reported writes).
                    let prepared = self.gpu_fill_prepare(&img, &info, &mut temps, &mut work, !is_forced, true);
                    self.pf("tex:  of which fill prepare (runs, buffers)", t1);
                    match prepared {
                        Ok(fill::Prepared::Yes) => {
                            self.refreshed.0 += 1;
                            self.refreshed.1 += info.contents_bytes;
                            self.texw.refresh_bytes += info.contents_bytes;
                            self.refill_counted(id, info.contents_bytes, is_forced);
                            let t1 = crate::tick::Tick::now();
                            let (pieces, partial) = work.last().map(|w| (w.pieces.clone(), w.partial)).unwrap_or_default();
                            let held: u64 = pieces.iter().map(|r| r.1).sum();
                            // Filled from the pages there now: registered again if they had changed.
                            self.derived_copy(id, (fill::address_of(&info), fill::tiled_of(&info)));
                            self.derived_copy_filled(id, partial);
                            self.pf("tex:  of which watch upkeep (registration)", t1);
                            if partial {
                                let named = self.naming.contains_key(&id);
                                self.texw.partial(id, held, named);
                            } else {
                                self.texw.partial_complete(id, timer);
                                self.refill_recovered(id);
                            }
                        }
                        // Not now: it keeps the contents of its last fill and stays on the list
                        // (`TexWatch::refused`, tried again by `backoff`'s rule).
                        // The fill ring is full: this one and the rest of the list stay dirty for the next
                        // call (the GPU frees the ring meanwhile); they keep their last contents.
                        Ok(fill::Prepared::Busy) => {
                            umem::texpath::put(id, umem::texpath::Put::Ring);
                            self.note("texture refills put off: the fill ring is full (the rest of the list at the next refresh)", || format!("{id:#x}, {} more", ids.len()));
                            self.texw.dirty.insert(id);
                            if is_forced {
                                self.texw.forced.insert(id);
                            }
                            for (rest_id, rest_forced) in ids.by_ref() {
                                self.texw.dirty.insert(rest_id);
                                if rest_forced {
                                    self.texw.forced.insert(rest_id);
                                }
                            }
                        }
                        Ok(fill::Prepared::NotNow(held)) => {
                            umem::texpath::put(id, umem::texpath::Put::Refused);
                            // (Its memory is not there: the copy keeps its last fill, and none is
                            // owed until a page arrives, which invalidates it again.)
                            self.derived_fill_not_owed(id);
                            // Subscribed to its pages again (stage M4; its registration went with the
                            // invalidation that brought this try): the page that arrives brings the
                            // next one, not only the retry timer.
                            self.derived_copy(id, (fill::address_of(&info), fill::tiled_of(&info)));
                            let _ = held;
                            self.texw.stale_mark(id, crate::texwatch::Stale::Old);
                            let what = if fill::partial_fill_on() { "texture refill put off: none of its memory is mapped (streamed out; the last fill kept, tried again later)" } else { "texture refill refused for now: stale until its memory is all there (tried again later)" };
                            self.refill_refused(id, what);
                        }
                        // For good: a texture filled once whose shape the pass no longer takes cannot
                        // happen by reading (the shape is the kept description's); counted if it does.
                        Ok(fill::Prepared::Never) => {
                            umem::texpath::put(id, umem::texpath::Put::Never);
                            self.note("texture refill refused for good (stale, no retry)", || format!("{id:#x}"));
                        }
                        Err(e) => {
                            self.note("texture refill failed: a buffer could not be made (tried again later)", || format!("{id:#x}: {e}"));
                            self.texw.refused(id);
                        }
                    }
                    let t1 = crate::tick::Tick::now();
                    self.record_fills(&mut work, &mut temps);
                    self.pf("tex:  of which record (setup work, its flushes)", t1);
                }
                Some((info, Some(data))) => {
                    // The key (the contents' hash) only once the upload is recorded: a failed
                    // upload leaves the texture as it was, to be tried again.
                    match self.upload_info(&img, &info, &data) {
                        Ok(()) => {
                            self.tex_key_put(id, (k, hash_bytes(&data)));
                            self.derived_copy(id, (fill::address_of(&info), fill::tiled_of(&info)));
                            self.derived_copy_filled(id, false);
                            self.refreshed.0 += 1;
                            self.refreshed.1 += data.len() as u64;
                            self.texw.refresh_bytes += data.len() as u64;
                            self.refill_counted(id, data.len() as u64, is_forced);
                            self.refill_recovered(id);
                        }
                        Err(e) => {
                            self.note("texture refresh upload failed (tried again later)", || format!("{id:#x}: {e}"));
                            self.texw.refused(id);
                        }
                    }
                }
                // A texture the CPU filled before whose memory the GPU fills now (umem memory, or not
                // readable by the CPU): how a texture is filled follows its memory as it is now, not
                // the way its first fill went. Filled again as a first fill (`upload`: the GPU fill,
                // its refusal when the memory is not there, C8.6, and the watch), as a retry of a
                // refused first fill is (vk158, vk162: such a copy stayed behind a reported write,
                // "without contents from the provider", until a STRICT abort).
                Some((info, None)) if matches!(info.source, frame::texture::Source::TitleMemory { .. }) => {
                    self.tex_keys.remove(&id);
                    match self.upload(id, &img, Some(k)) {
                        Err(e) => {
                            self.note("texture refill failed: its memory is filled by the GPU now and the fill could not be made (tried again later)", || format!("{id:#x}: {e}"));
                            self.tex_key_put(id, (k, old));
                            self.texw.refused(id);
                        }
                        Ok(()) if self.tex_filled(id) => {
                            self.refreshed.0 += 1;
                            self.refreshed.1 += info.contents_bytes;
                            self.texw.refresh_bytes += info.contents_bytes;
                            self.refill_counted(id, info.contents_bytes, is_forced);
                            self.note("texture filled by the GPU at a refill (filled by the CPU before; its memory is the GPU's now)", || format!("{id:#x}"));
                        }
                        // Not now (its memory is not there: not owed, C8.6) or refused: the copy keeps
                        // its last contents and its key; the next page brings the next try.
                        Ok(()) => {
                            if !self.tex_keys.contains_key(&id) {
                                self.tex_key_put(id, (k, old));
                            }
                        }
                    }
                }
                // The description has no source in title memory now (no address: the object's
                // memory is gone; or not filled from title memory at all): nothing it could be
                // filled from, so no fill is owed (C8.6); it keeps its last contents.
                Some((info, None)) => {
                    self.derived_fill_not_owed(id);
                    let tries = self.texw.refused(id);
                    self.note("texture refresh without a source in title memory now: the last contents kept", || format!("{id:#x} {:?} (try {tries})", info.source));
                }
                None => {
                    self.derived_fill_not_owed(id);
                    self.refill_refused(id, "texture refresh without a description now (its object is gone): the last contents kept");
                }
            }
        }
        self.texw.in_refresh = false;
        if let Err(e) = self.gpu_fill_submit(std::mem::take(&mut work)) {
            self.note("texture refresh on the GPU failed", || e);
        }
        for t in temps {
            self.release_temp(t);
        }
        self.texw.refresh_us = self.texw.refresh_us.saturating_add(t0.elapsed().as_micros() as u64);
        // (`XUMA_TEXSTREAM`: one place arms, `stream_arm`, ahead of the submission of these fills.)
        if !self.stream_batched() {
            self.texw.publish();
        }
        self.pf("tex: refresh dirty (recorded, no wait)", t0);
    }

    /// A refill of `id` was refused for a cause that can pass: counted under `what` with how often
    /// it has failed in a row, and tried again later (`TexWatch::refused`).
    fn refill_refused(&mut self, id: u64, what: &str) {
        let tries = self.texw.refused(id);
        self.note(what, || format!("{id:#x} (try {tries})"));
    }

    /// A refill of `id` worked: if earlier ones were refused, that is over (counted: the audit's
    /// question whether a refused refill ever succeeds later).
    fn refill_recovered(&mut self, id: u64) {
        if let Some(tries) = self.texw.filled(id) {
            self.note("texture refilled after refusals (its memory is all there again)", || format!("{id:#x} after {tries} refused"));
        }
    }

    /// `VKB_TEX_POLL=1`: re-reads textures from title memory, in turns, about `budget` bytes per
    /// call, and uploads those whose contents changed (the blind refresh before `texwatch`).
    pub fn refresh_textures(&mut self, budget: u64) {
        if self.tex_keys.is_empty() || self.tex.is_none() {
            return;
        }
        let t0 = crate::tick::Tick::now();
        let mut spent = 0u64;
        let (mut temps, mut work) = (vec![], vec![]);
        let ids: Vec<u64> = self.tex_keys.range(self.refresh_at..).chain(self.tex_keys.range(..self.refresh_at)).map(|(&id, _)| id).collect();
        for id in ids {
            if spent >= budget {
                break;
            }
            self.refresh_at = id + 1;
            let (k, old) = self.tex_keys[&id];
            let Some(img) = self.images.get(&id).copied() else {
                self.tex_keys.remove(&id);
                continue;
            };
            spent += (img.desc.width * u64::from(img.desc.height) * u64::from(img.bpp.max(1)) * u64::from(img.layers.max(1))).max(4096);
            if old == GPU_FILLED {
                if let Some(info) = self.fill_info.get(&id).map(|i| (**i).clone()) {
                    // (The poll comes round to every texture again: a refusal needs no retry of
                    // its own here, only the count; refusals are counted in the prepare.)
                    match self.gpu_fill_prepare(&img, &info, &mut temps, &mut work, false, true) {
                        Ok(fill::Prepared::Yes) => {
                            self.refreshed.0 += 1;
                            self.refreshed.1 += info.contents_bytes;
                        }
                        Ok(_) => {}
                        Err(e) => self.note("texture refill failed: a buffer could not be made (polled again)", || format!("{id:#x}: {e}")),
                    }
                    self.record_fills(&mut work, &mut temps);
                }
                continue;
            }
            let Some((info, Some(data))) = (self.tex.as_mut().unwrap())(&k) else { continue };
            let h = hash_bytes(&data);
            if h == old {
                continue;
            }
            // The hash only once the upload is recorded: after a failed one the next turn's
            // hash differs again and the texture is uploaded then.
            match self.upload_info(&img, &info, &data) {
                Ok(()) => {
                    self.tex_key_put(id, (k, h));
                    self.refreshed.0 += 1;
                    self.refreshed.1 += data.len() as u64;
                }
                Err(e) => self.note("texture refresh upload failed (polled again)", || format!("{id:#x}: {e}")),
            }
        }
        if let Err(e) = self.gpu_fill_submit(std::mem::take(&mut work)) {
            self.note("texture refresh on the GPU failed", || e);
        }
        for t in temps {
            self.release_temp(t);
        }
        self.pf("tex: refresh (polled; provider, detile, hash, record)", t0);
    }
}
