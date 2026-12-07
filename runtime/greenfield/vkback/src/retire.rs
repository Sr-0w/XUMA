//! The renderer's retirement: what the GPU finished (the timeline), let go in order (moved out of
//! lib.rs, AGENTS.md rule 4).

use super::*;

impl VulkanBackend {
    pub(crate) fn retire(&mut self) {
        let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        umem::inflight::retire(done);
        umem::texpath::completed(done);
        umem::budget::retire(self.d.dev.handle(), done);
        if let Some(s) = &self.slots {
            s.retire(done);
        }
        while self.frame_ends.front().is_some_and(|&(_, s)| s <= done) {
            let (f, _) = self.frame_ends.pop_front().unwrap();
            umem::set_gpu_done_frame(f);
        }
        self.lat_collect(done);
        self.fill_clock_collect(done);
        let mut keep = vec![];
        for (s, cbs) in std::mem::take(&mut self.inflight) {
            if s <= done {
                // Taped ones are the recording threads' (they reuse them, tape.rs). Setup buffers are
                // kept for the next setup work (cbpool.rs).
                self.vk.ledger.free(&self.d.dev, self.d.pool, &cbs, done);
            } else {
                keep.push((s, cbs));
            }
        }
        self.inflight = keep;
        self.cb_notes();
        self.trim_pool();
        let mut keep = vec![];
        for (s, bufs) in std::mem::take(&mut self.inflight_temps) {
            if s <= done {
                for b in bufs {
                    self.d.free_buf(b);
                }
            } else {
                keep.push((s, bufs));
            }
        }
        self.inflight_temps = keep;
        if let Some((_, r)) = self.fill_ring.as_mut() {
            r.retire(done);
        }
        self.exact.retire(done);
        self.derived_exact_gone();
        if let Some(h) = self.hwrt.as_mut() {
            let unresolved = h.stats.unresolved_instances;
            let altered = h.stats.altered;
            let pieces = h.retire(&self.d, done);
            let now = h.stats.unresolved_instances - unresolved;
            let altered_now: Vec<(usize, u64)> = (0..4).map(|k| (k, h.stats.altered[k] - altered[k])).filter(|a| a.1 != 0).collect();
            let gone = h.inputs_done(done);
            for id in gone {
                self.derived_drop(id);
            }
            self.hwrt_return_pieces(pieces);
            if !altered_now.is_empty() {
                // RT audit F12: the host structure holds this geometry differently from what
                // the title gave the builder (never silent: counted on the GPU by the prep).
                let what: Vec<String> = altered_now.iter().map(|&(k, n)| format!("{n} {}", crate::hwrt::ALTERED[k])).collect();
                self.fail("hardware RT: build inputs altered by the prep", || format!("in the builds the GPU ran up to serial {done}: {}", what.join("; ")));
            }
            if now > 0 {
                // C9.7 (audit P2-H): a ray misses geometry the console's structure holds.
                let what: Vec<String> = self.hwrt.as_ref().map(|h| h.unresolved_keys.iter().take(6).map(|k| {
                    // (RT audit, first step: measured only.) How it was made, its registered footprint
                    // against the title's mapping extent at its address, which pages differ, and the
                    // first header words of the console bytes there.
                    let (how, told) = h.made_how.get(k).copied().unwrap_or((0, 0));
                    let how = ["?", "built", "rehydrated", "copied"][how as usize];
                    let extent = umem::ledger::lock().extent_at(*k).map_or_else(|| "no extent".to_string(), |(b, l)| format!("extent {b:#x}+{l:#x}, footprint {} its end by {:#x}", if *k + told > b + l { "passes" } else { "within" }, (*k + told).abs_diff(b + l)));
                    let mut hdr = [0u8; 8];
                    let words = if crate::selfread::read_self(*k, &mut hdr) { format!("{:#010x} {:#010x}", u32::from_le_bytes(hdr[..4].try_into().unwrap()), u32::from_le_bytes(hdr[4..].try_into().unwrap())) } else { "unreadable".into() };
                    format!("{k:#x} (built there {}, forgotten there {}; {how}, told {told:#x}, {extent}; header {words})", h.built_at.get(k).copied().unwrap_or(0), h.forgotten_at.get(k).copied().unwrap_or(0))
                }).collect()).unwrap_or_default();
                self.fail("C9: hardware RT top level: an instance names an address with no host bottom level (inactive)", || format!("{now} instances in the builds the GPU finished up to serial {done}; addresses: {}", what.join(", ")));
            }
        }
        if let Some((_, r)) = self.run_ring.as_mut() {
            r.retire(done);
        }
        if let Some((_, r)) = self.upload_ring.as_mut() {
            r.retire(done);
        }
        if self.retired.iter().any(|r| r.0 <= done) {
            // In place, so the list keeps its capacity: a partition into two new Vecs was a fresh
            // allocation per retire, 10 % of the renderer's minor faults (streaming.md, hand-off 4).
            let mut freed_arena = false;
            let passed: Vec<_> = self.retired.extract_if(.., |r| r.0 <= done).collect();
            for (_, views, img) in passed {
                unsafe {
                    for v in views {
                        self.d.dev.destroy_image_view(v, None);
                    }
                    if let Some(i) = img {
                        self.d.dev.destroy_image(i.image, None);
                        umem::budget::free_memory(&self.d.dev, i.mem);
                        if let Some(p) = self.arena_of.remove(&i.image) {
                            self.arena.free(p);
                            freed_arena = true;
                        }
                    }
                }
            }
            if freed_arena {
                self.arena.reclaim_empty(&self.d.dev, true);
            }
        }
    }
}
