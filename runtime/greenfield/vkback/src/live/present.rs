//! The present step of [`Live`] (moved out of live.rs to keep it under the rule-4 line limit, 2026-11-29).
use super::*;

impl Live {
    pub(super) fn present(&mut self, resources: &[u64]) {
        if *crate::usage::ON {
            let marks = self.be.take_page_marks();
            // G investigation: pages the shaders read by address that are not mapped in the title
            // window at this present (the GPU reads zeros there: residencyNonResidentStrict).
            if let Some(tm) = self.be.tm.as_ref() {
                let unbound: Vec<u64> = marks.iter().copied().filter(|&p| tm.locate(p * crate::usage::PAGE).is_none()).collect();
                if let Some(line) = crate::usage::unbound_reads(self.stats.presents, &unbound) {
                    (self.log)(&line);
                }
            }
            // G: pages written by address, classed (CPU-only cached space, unmapped and what kind).
            let stores = self.be.take_store_marks();
            if let Some(tm) = self.be.tm.as_ref() {
                let be = &self.be;
                if let Some(line) = crate::usage::gpu_stores(self.stats.presents, &stores, |p| tm.locate(p * crate::usage::PAGE).is_some(), |p| be.page_writer(p)) {
                    (self.log)(&line);
                }
                for line in crate::usage::writer_pages(self.stats.presents, &stores, |p| be.page_writer_id(p), |a, out| tm.m.read_backing(a as usize, out).is_ok()) {
                    (self.log)(&line);
                }
            }
            crate::usage::shader_pages(&marks);
        }
        if crate::direct_desc() && self.stats.presents % 300 == 0 {
            (self.log)(&format!("  pass B: descriptors written at view-table entry indices: {} so far", crate::VIRTUAL_DESC_WRITES.load(std::sync::atomic::Ordering::Relaxed)));
        }
        if crate::direct_skip() && self.stats.presents % 300 == 0 {
            (self.log)(&format!("  pass B step 2: title view-heap slot reads left out (entry read directly): {} so far; left out as buffer views read by address {}; slots whose earlier view was let go {}", super::slots::DIRECT_SKIPPED.load(std::sync::atomic::Ordering::Relaxed), super::slots::DIRECT_BY_ADDRESS.load(std::sync::atomic::Ordering::Relaxed), super::slots::DIRECT_LET_GO.load(std::sync::atomic::Ordering::Relaxed)));
        }
        if self.stats.presents % 300 == 0
            && let Some(line) = crate::slotstable::report()
        {
            (self.log)(&line);
        }
        self.be.derived_reach();
        // `XUMA_TEXPATH=1`: the texture path's line, and its report rewritten in the run's folder.
        if self.stats.presents % 120 == 0
            && let Some(line) = umem::texpath::summary()
        {
            (self.log)(&line);
        }
        // The use marks the shaders set (pass B, the material tracker's level 3): taken once,
        // before their consumers.
        self.be.entry_use_take(self.stats.presents);
        // Pass B v2: rows no slot uses stop naming their image; the counts go to the profile.
        self.be.xp_present();
        self.be.xp_counts();
        self.be.xp_pass_times();
        if let Some(line) = self.be.entry_use_line(self.stats.presents) {
            (self.log)(&line);
        }
        // `XUMA_MATTRACK`: the frame's draws to the material tracker; its line every 120 presents.
        if let Some(line) = self.be.mattrack_present(self.stats.presents) {
            (self.log)(&line);
        }
        // `XUMA_TEXPRESENCE`: the textures the frame's draws read, by class; spikes at once.
        for line in self.be.texp_present(self.stats.presents) {
            (self.log)(&line);
        }
        if self.stats.presents % 300 == 0 {
            for line in self.be.derived_lines() {
                (self.log)(&line);
            }
            if let Some(line) = self.be.stream_line() {
                (self.log)(&format!("  {line}"));
            }
            if let Some(line) = self.be.stream_census_line() {
                (self.log)(&format!("  texture stream census: {line}"));
            }
        }
        // The usage history folded, then card-side copies (derived/card.rs).
        let mut card = self.be.card_present(self.stats.presents);
        card.extend(self.be.replica_present(self.stats.presents));
        for line in card {
            (self.log)(&line);
        }
        let arm = self.frec.at_present(self.stats.presents, self.busy_us, self.be.prof_snap());
        self.store_poll();
        let mark_rdc = self.mark();
        let now = std::time::Instant::now();
        if matches!(self.stats.presents, 1 | 2 | 3) {
            let gap = now.duration_since(self.frame_started).as_secs_f64() * 1e3;
            (self.log)(&format!("vkback live: present {} after {gap:.0} ms; profile: {}", self.stats.presents, self.be.prof_report()));
            self.frec.prof_cleared();
        }
        self.frame_ms.push(now.duration_since(self.frame_started).as_secs_f64() * 1e3);
        self.frame_started = now;
        if self.frame_ms.len() >= 60 || (now.duration_since(self.last_log).as_secs() >= 5 && !self.frame_ms.is_empty()) {
            self.last_log = now;
            let mut ck: Vec<(&str, std::time::Instant)> = vec![("start", now)];
            let mut v = std::mem::take(&mut self.frame_ms);
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = v[v.len() / 2];
            let s = &self.stats;
            let line = format!(
                "vkback live: {:.1} fps, {:.1} ms/frame median ({:.1} ms/frame recording and submitting lists) | lists run {} dropped {} | presents {} shown {} | lag {} MB | pipelines built {} | textures {} empty {} refreshed {} ({} MB) | targets unresolved {} | issues {} | slots written again at an Execute {} | {}",
                1000.0 / med.max(0.001),
                med,
                self.gpu_ms / v.len() as f64,
                s.lists_run,
                s.dropped_lists,
                s.presents,
                s.shown,
                self.lag >> 20,
                self.be.pipelines_built(),
                s.textures_uploaded,
                s.textures_empty,
                self.be.refreshed.0,
                self.be.refreshed.1 >> 20,
                s.targets_unresolved,
                self.be.issues.len(),
                s.slots_retried, self.be.remade.report()
            );
            ck.push(("line", std::time::Instant::now()));
            (self.log)(&line);
            if let Some(slots) = self.be.slot_updates_report() {
                (self.log)(&format!("  {slots}"));
            }
            ck.push(("slots", std::time::Instant::now()));
            (self.log)(&format!("  {}; slot scopes opened inside submissions {}; clamps put at their op {}; depth-twin slots reached only by index now {}", self.be.c9.report(self.be.slots_rewritten(), self.wait_stats.1), self.be.sync_stats.slot_scopes, self.be.sync_stats.clamp_splits, self.be.twin_indexed.len()));
            // Frame times (present to present), per window and over the run: the tail, not only the
            // median (lead 2026-12-06: P95/P99 at scene cuts and fast moves).
            let pct = |v: &[f64], q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
            self.frame_all.extend(v.iter().map(|&x| x as f32));
            let mut all: Vec<f32> = self.frame_all.clone();
            all.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let pa = |q: f64| all[((all.len() - 1) as f64 * q).round() as usize];
            let over = |ms: f32| all.iter().filter(|&&x| x > ms).count();
            ck.push(("c9", std::time::Instant::now()));
            (self.log)(&format!(
                "  frame times: window p50 {:.1} p95 {:.1} p99 {:.1} max {:.1} ms ({} frames); run p50 {:.1} p95 {:.1} p99 {:.1} p99.9 {:.1} max {:.1} ms ({} frames; over 50 ms {}, over 100 ms {}, over 250 ms {})",
                pct(&v, 0.5), pct(&v, 0.95), pct(&v, 0.99), v[v.len() - 1], v.len(),
                pa(0.5), pa(0.95), pa(0.99), pa(0.999), all[all.len() - 1], all.len(), over(50.0), over(100.0), over(250.0)
            ));
            ck.push(("frame times", std::time::Instant::now()));
            (self.log)(&format!("  profile since the last line: {}", self.be.prof_report()));
            self.frec.prof_cleared();
            for line in crate::lat::thread_lines() {
                (self.log)(&line);
            }
            ck.push(("profile", std::time::Instant::now()));
            (self.log)(&format!("  events since the last line: slot-read {} list-call {} view-table {} other-call {}; replayed slot reads {} (slot cache hits {}, misses not a view {} of them {} index slots) list calls {}", self.ev_counts[0], self.ev_counts[1], self.ev_counts[2], self.ev_counts[3], self.ev_counts[4], self.ev_counts[6], self.ev_counts[7], self.ev_counts[8], self.ev_counts[5]));
            self.ev_counts = [0; 9];
            if let Some(t) = self.be.tm.as_ref() {
                let u = t.m.stats();
                (self.log)(&format!("  umem so far: {} mappings entered, {} runs of earlier mappings rewritten (span_of upkeep), {} sparse bind flushes ({} binds queued, {} sent after merging); lookups answered 'not mapped' for a mapping caught in a change {}; unviews left bound (UMEM_LAZY_UNBIND) {}, replaced by a bind {}, unbound later {}; stray-write detector checks {} (failed {}), changed while shown elsewhere {}, changed while shown nowhere {}", u.maps_entered, u.run_updates, u.bind_flushes, u.binds_queued, u.binds_sent, u.lookup_busy, u.unbinds_left, u.unbinds_saved, u.unbinds_late, u.stale_checks, u.stale_checks_failed, u.stale_changed_viewed, u.stale_strays));
            }
            ck.push(("events/umem", std::time::Instant::now()));
            (self.log)(&format!("  {}", crate::maporder::report()));
            if self.dedupe_check[0] > 0 {
                (self.log)(&format!("  dedupe check so far: {} reads left out by the PE side, {} would have changed the slot, {} would have touched a depth twin", self.dedupe_check[0], self.dedupe_check[1], self.dedupe_check[2]));
            }
            ck.push(("maporder", std::time::Instant::now()));
            {
                let ss = &self.be.sync_stats;
                (self.log)(&format!("  sync so far: {} ops, {} epochs ({} by descriptor conflicts, {} prologues skipped), {} barriers ({} title, {} title skipped, {} attachment, {} narrow steps, {} around copies; clamps put at their op {}), {} indirect clamps in {} prologues ({} checked in line), {} submits; {}", ss.ops, ss.epochs, ss.conflict_epochs, ss.skipped_prologues, ss.barriers, ss.title_barriers, ss.title_barriers_skipped, ss.attachment_barriers, ss.narrow_barriers, ss.copy_barriers, ss.clamp_splits, ss.clamps, ss.clamp_prologues, ss.clamp_verifies, self.be.submits, self.be.vk.report()));
                (self.log)(&format!("  attachment barriers by cause: {}", crate::sync::attwhy::report()));
            }
            ck.push(("sync", std::time::Instant::now()));
            (self.log)(&format!(
                "  view table: entries {} shapes {}; events applied {} unparsed {}; textures filled by the GPU {}; submissions held behind waits {}, waits passed unmet at a present {}, wait values unreadable {}, small reads from umem's backing (GPU-only views) {}",
                self.table.entries.len(),
                self.table.shapes.len(),
                self.table_events[0],
                self.table_events[1],
                self.be.gpu_filled,
                self.wait_stats.0,
                self.wait_stats.1,
                self.value_unreadable.get(),
                crate::selfread::backing_reads()
            ));
            {
                let [lin, sw, xor, other, xor_mem] = self.be.tex_tiling;
                let w = &self.be.texw;
                (self.log)(&format!("  textures watched {} ({} ahead of title memory (GPU writes not in it), {} of them filled again from an exact title write; {} fills left out, the GPU copy being the authority); tiling: linear {lin} (in place {}, {} of them with levels, layers or depth, {} page by page) swizzled {sw} xor {xor} (from title memory {xor_mem}) other {other}; CPU detile errors {}; GPU fills with byte runs {} ({} runs); pipelines queued {} draws dropped being made {}; placed textures superseded {} filled again from lower levels {}; placed views at 0 {} (target answered {}, targets at 0 {}); images from a level above 0 {} replaced {}; views with a min LOD clamp {}; copies evicted for the budget {}, textures made at their first use while memory was short {}; refills refused {} (put off though written again {}, filled later {}, waiting now {})", w.len(), w.gpu_ahead.len(), w.exact_refills, w.authority_kept, self.be.tex_in_place, self.be.in_place_shapes, crate::imgmake::IN_PLACE_SPARSE.load(std::sync::atomic::Ordering::Relaxed), frame::texture::detile_errors(), self.be.byte_run_fills.0, self.be.byte_run_fills.1, self.be.pipe_stats.0, self.be.pipe_stats.1, self.be.placed_gone, self.be.held_refills, self.be.at_zero.0, self.be.at_zero.1, self.be.at_zero.2, self.be.base_images, self.be.base_replaced, self.be.min_lod_views, self.be.let_go.0, self.be.let_go.1, w.put_off.0, w.put_off.1, w.put_off.2, w.refused_now()));
                (self.log)(&(format!("  CPU stores reported by page over GPU-written copies (one-write-path.md 4): {} applied by a fill ahead of the next lists (title memory was the authority); {} on {} textures not applied (the copy held GPU writes not in title memory: each a rule-32 error; {} of them wholly inside the texture's own bytes); synchronisations before a CPU store {} ({} wrote back, {} copies written back, {} could not be), {} copies open to CPU stores now", w.stores_applied, w.store_conflicts.0, w.store_conflicts.1.len(), w.store_conflicts.1.values().map(|c| c.own).sum::<u64>(), self.be.cpu_syncs()[0], self.be.cpu_syncs()[1], self.be.cpu_syncs()[2], self.be.cpu_syncs()[3], w.cpu_open.len() + w.cpu_writes.len()) + format!("; their origins (mask: count): {:?}", self.be.conflict_origins).as_str()));
                // The textures with the most stores not applied (which ones, and whether the stores are their own).
                let mut worst: Vec<(u64, u64, u64, u64)> = w.store_conflicts.1.iter().map(|(id, c)| (c.reports, c.own, *id, c.address)).collect();
                worst.sort_unstable_by(|a, b| b.cmp(a));
                for (reports, own, id, address) in worst.into_iter().take(8) {
                    (self.log)(&format!("    stores not applied: texture {id:#x} at {address:#x}: {reports} reports, {own} wholly inside its own bytes"));
                }
                (self.log)(&self.be.life_report());
            }
            ck.push(("textures/life", std::time::Instant::now()));
            (self.log)(&format!("  shaders so far: cache entries unusable and made again {}; {}", crate::shader::cache_remade_report(), crate::xlate::report()));
            ck.push(("shaders", std::time::Instant::now()));
            (self.log)(&format!("  {}", self.be.cfg.tools.report()));
            ck.push(("tools", std::time::Instant::now()));
            let mem = self.be.mem_report();
            ck.push(("mem report", std::time::Instant::now()));
            (self.log)(&format!("  memory: {mem}; {}; {}", self.be.hold_report(), self.be.store_report()));
            ck.push(("holds+store", std::time::Instant::now()));
            if let Some(line) = self.be.budget_line() {
                (self.log)(&format!("  {line}"));
                (self.log)(&self.be.reclaim_report());
            }
            ck.push(("memory+budget", std::time::Instant::now()));
            (self.log)(&format!("  pipeline state since the last line: {}", self.be.pstate.report()));
            if let Some(h) = self.be.hwrt.as_ref() {
                (self.log)(&format!("  {}; the title's own builder (hybrid): {} dispatches since the start", h.line(), self.be.hwrt_builder_dispatches));
            }
            ck.push(("pstate+rt", std::time::Instant::now()));
            self.be.flush_hot_notes();
            ck.push(("hot notes", std::time::Instant::now()));
            for l in crate::notes::window_lines(&mut self.be.issues) {
                (self.log)(&l);
            }
            for l in umem::loud::summary().into_iter().chain(umem::timeline::summary()) {
                (self.log)(&l);
            }
            self.gpu_ms = 0.0;
            ck.push(("notes", std::time::Instant::now()));
            // The window line itself must not be the hitch (lead 2026-12-09: a stutter every few seconds).
            let total = ck[ck.len() - 1].1.duration_since(ck[0].1).as_secs_f64() * 1e3;
            if total >= 2.0 {
                let parts: Vec<String> = ck.windows(2).map(|w| format!("{} {:.1}", w[1].0, w[1].1.duration_since(w[0].1).as_secs_f64() * 1e3)).collect();
                (self.log)(&format!("  window line took {total:.1} ms: {}", parts.join(", ")));
            }
        }
        if let Some(base) = crate::envc!("VKB_LIVE_SHOT").ok().map(std::ffi::OsStr::new).map(std::path::PathBuf::from) {
            // RenderDoc (ENABLE_VULKAN_RENDERDOC_CAPTURE=1): while `<shot>.rdc` exists, one frame
            // (present to present) is captured to `<shot>-rdc*.rdc`. A number N in the file: N
            // frames in a row, each its own capture (frame-against-frame comparisons).
            let rdc = base.with_extension("rdc");
            if self.rdc_on {
                rdc_call(21, self.be.d.instance.handle());
                self.rdc_on = false;
                (self.log)("vkback live: RenderDoc frame captured");
                match crate::present::count_left(&rdc) {
                    Some(n) => {
                        let _ = std::fs::write(&rdc, n.to_string());
                        rdc_call(19, self.be.d.instance.handle());
                        self.rdc_on = true;
                    }
                    None => {
                        let _ = std::fs::remove_file(&rdc);
                    }
                }
            } else if let Some(n) = mark_rdc {
                // A mark (hotkey.rs) with the layer loaded: this frame, present to present.
                rdc_template(&format!("{}-mark{n}-rdc", base.display()));
                rdc_call(19, self.be.d.instance.handle());
                self.rdc_on = true;
            } else if rdc.exists() {
                if rdc_template(&format!("{}-rdc", base.display())) {
                    rdc_call(19, self.be.d.instance.handle());
                    self.rdc_on = true;
                } else {
                    let _ = std::fs::remove_file(&rdc);
                    (self.log)("vkback live: RenderDoc is not loaded (ENABLE_VULKAN_RENDERDOC_CAPTURE=1)");
                }
            }
            self.be.skip_file_at_present(&base, &mut |l| (self.log)(l));
            self.toggles.at_present(&base, self.stats.presents, &mut |l| (self.log)(l));
            // `<shot>.gpuprof`: GPU time of the next frame by op class and title pipeline (gpuprof.rs).
            let gp = base.with_extension("gpuprof");
            // `VKB_FREC_ARM` (frec.rs): every frame of a window, reports kept for the slow ones only.
            let windowed = std::mem::take(&mut self.frec_window);
            if std::mem::take(&mut self.gpuprof) {
                let lines = self.be.gpu_prof_report();
                if !windowed || arm.keep_report {
                    (self.log)(&format!("gpuprof: frame of present {} follows", self.stats.presents.saturating_sub(1)));
                    for line in lines {
                        (self.log)(&line);
                    }
                }
                let _ = std::fs::remove_file(&gp);
            }
            if arm.start || gp.exists() {
                self.be.gpu_prof_start();
                self.gpuprof = true;
                self.frec_window = arm.start;
            }
            // `<shot>.texcheck`: the texture contents against title memory now (`texcheck`).
            let tc = base.with_extension("texcheck");
            if tc.exists() {
                let dir = base.parent().map(std::path::Path::to_path_buf).unwrap_or_default();
                for line in self.be.tex_check(&dir) {
                    (self.log)(&line);
                }
                let _ = std::fs::remove_file(&tc);
            }
            // `<shot>.dump`: raw contents of the images it names by description (`dump`).
            let dp = base.with_extension("dump");
            if let Ok(spec) = std::fs::read_to_string(&dp) {
                for line in self.be.dump_images(&base, &spec) {
                    (self.log)(&line);
                }
                let _ = std::fs::remove_file(&dp);
            }
            let flag = base.with_extension("trace");
            if let Some(mut t) = self.trace.take() {
                use std::io::Write;
                let _ = writeln!(t, "present: call {:x?} hint {:x?} -> {:?}", resources, self.present_hint, self.present_hint.or(resources.first().copied()).and_then(|r| self.be.image_info(r)));
                for line in self.be.target_census() {
                    let _ = writeln!(t, "census {line}");
                }
                self.be.debug_ops(false);
                let _ = std::fs::remove_file(&flag);
            } else if flag.exists() {
                self.trace = std::fs::File::create(base.with_extension("trace.txt")).ok();
                self.be.debug_ops(true);
                if let Some(t) = self.trace.as_mut() {
                    use std::io::Write;
                    let _ = writeln!(t, "present source {:x?}; issues {:?}", resources, self.be.issues);
                }
            }
        }
        // Per-op frames asked for through `<shot>.watch` or by the structure check (watch.rs, rtcheck.rs).
        if let Some(on) = crate::watch::frame_mode(self.trace.is_some()) {
            self.be.debug_ops(on);
        }
        // What the ExecuteIndirect clamp changed in the title's records since the last present (rule 32).
        self.be.present_no = self.stats.presents;
        for l in self.be.clamp_reports() {
            (self.log)(&l);
        }
        // Title memory reached by address past the title window, per shader (rule 32).
        if let Some(l) = self.be.past_report(self.stats.presents) {
            (self.log)(&l);
        }
        // XUMA_RT_PARITY: the lifted loops' queries against their walks (C10).
        for l in self.be.rt_parity_report(self.stats.presents) {
            (self.log)(&l);
        }
        // `<shot>.probe`: one frame's pixel history (pixprobe.rs), in per-op mode.
        if let Some(base) = crate::envc!("VKB_LIVE_SHOT").ok().map(std::ffi::OsStr::new).map(std::path::PathBuf::from) {
            match self.be.probe_at_present(&base, &mut |l| (self.log)(l)) {
                Some(true) => self.be.debug_ops(true),
                Some(false) if self.trace.is_none() => self.be.debug_ops(false),
                _ => {}
            }
        }
        crate::rtcheck::present(self.stats.presents);
        self.be.trim();
        self.be.refresh_dirty();
        let t0 = crate::tick::Tick::now();
        self.be.flush_setup();
        self.be.pf("present: setup flush (incl. waiting for the submission thread)", t0);
        let t0 = crate::tick::Tick::now();
        let complete = self.be.pipelines_at_present(&mut *self.log);
        self.be.pf("present: pipelines (compile hold, collect, warm-up, sweep)", t0);
        let planes = std::mem::take(&mut self.present_planes);
        let Some(src) = resources.first().copied().or_else(|| planes.first().copied()).or(self.present_hint) else { return };
        let Some((img, w, h, fmt)) = self.be.image_of(src) else { return };
        let over_id = resources.get(1).copied().filter(|&r| r != src).or_else(|| planes.iter().copied().rfind(|&r| r != src));
        let over = over_id.and_then(|id| self.be.image_of(id));
        if let Some((_, ow, oh, ofmt)) = over
            && !self.logged_two_plane
        {
            self.logged_two_plane = true;
            (self.log)(&format!("vkback live: compositing 2 planes: scene {w}x{h} {fmt:?} + overlay {ow}x{oh} {ofmt:?}"));
        }
        if self.lag > self.lag_limit || !complete {
            return;
        }
        let t0 = crate::tick::Tick::now();
        if self.be.show_title(img, w, h, fmt, over, &mut *self.log) {
            self.stats.shown += 1;
        }
        self.be.pf("present: window show (acquire, record the blit)", t0);
    }
}
