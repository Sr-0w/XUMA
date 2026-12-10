//! The lifecycle of textures filled from title memory (docs/xuma/streaming.md; CONTRACTS.md C11):
//! what is done once per batch instead of once per texture while the title streams.
//!
//! * **Notice, then drain.** A texture first named by an Execute's index slots is *noticed*: its
//!   image exists (the slot's descriptor needs the view), nothing is registered or filled. The
//!   drain (`stream_drain`, at the head of `refresh_dirty`: after the Execute's slot reads,
//!   before its lists) registers every noticed texture with the derived registry in one round of
//!   its locks, at the renderer's position, and hands them to the refresh, which records their
//!   first fills into the setup job ahead of the lists. No time budget stands before a first fill.
//! * **One guard arm per batch.** The page guards of the textures watched since the last
//!   submission are asked for in one call, in `take_setup`: before the setup job that holds their
//!   fills is handed to the queue. A fill reads its texture's memory when the GPU executes it, so
//!   a store made before the arm is in what the fill reads, and one made after it faults and is
//!   reported (C8): the invariant of audit P1-5a, held at the submission instead of at each
//!   texture's recording.
//! * **Rule 32.** A submission made while a noticed texture is still not handed to the refresh
//!   would show it without contents ordered: said aloud (`stream_check_submit`).
//!
//! `XUMA_TEXSTREAM` (ab, default 0; owner: branch xuma/streaming). 1 = the above. Reason: vk309,
//! 20.1 s of guard calls and 7.5 s of registrations per 111 s of streaming scenes, each paid per
//! texture and twice. Removal: when the game A/B (latency trace, picture, STRICT) confirms it:
//! then it is the code, and the per-texture path goes.

use crate::VulkanBackend;

/// The level asked for by `XUMA_TEXSTREAM` (read once; a backend takes it at its creation).
pub(crate) fn env_level() -> u32 {
    static L: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *L.get_or_init(|| crate::envc!("XUMA_TEXSTREAM").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

#[derive(Default)]
pub(crate) struct Stream {
    /// See the module note (0: every step per texture, as before).
    pub(crate) level: u32,
    /// Noticed and not drained: the texture and the title range its copy is made from.
    noticed: Vec<(u64, (u64, u64))>,
    /// Since the start: textures noticed, drained (registered by a drain), gone before their
    /// drain, drains that registered something, guard arms that carried requests.
    pub(crate) counts: [u64; 5],
    /// The replacement census (`stream_census_placed`).
    census: Census,
}

/// What the head rule of `supersede_placed` does, counted, to decide its replacement by the
/// ledger's facts (streaming.md section 4) on a run's numbers rather than on a guess:
/// * what it ends: textures at the same start with another length, textures that start
///   elsewhere within the head, and of all of them those a slot showed, those behind a reported
///   write of their bytes, and those the GPU wrote;
/// * what it ends wrongly: a key ended and made again (the title still used it), by how many
///   presents later;
/// * what it misses (one placement in `SAMPLE`): textures filled from title memory whose bytes
///   the new one overlaps and that stay.
#[derive(Default)]
struct Census {
    placed: u64,
    ended: [u64; 5],
    /// Keys ended: (address, description) -> the present of the end.
    ended_keys: crate::fx::HashMap<(u64, [u32; 14]), u64>,
    /// Made again within 1 present, within 60, later.
    again: [u64; 3],
    sampled: u64,
    overlapped_kept: u64,
}

/// One placement in this many is searched for the overlaps the head rule leaves.
const SAMPLE: u64 = 64;
/// How far before a placement's start the search for overlapping textures goes.
const REACH: u64 = 16 << 20;
/// Ended keys remembered.
const ENDED_MAX: usize = 1 << 16;

impl Stream {
    pub(crate) fn at(level: u32) -> Stream {
        Stream { level, ..Stream::default() }
    }
}

impl VulkanBackend {
    /// `XUMA_TEXSTREAM`'s level for this backend (tests set it; the game takes the environment's).
    pub fn set_texstream(&mut self, level: u32) {
        self.stream.level = level;
        self.texw.batched = level >= 1;
    }

    pub(crate) fn stream_batched(&self) -> bool {
        self.stream.level >= 1
    }

    /// Texture `id`, just made, is filled from `range` of title memory by the next drain.
    pub(crate) fn stream_notice(&mut self, id: u64, range: (u64, u64)) {
        self.stream.noticed.push((id, range));
        self.stream.counts[0] += 1;
    }

    /// Every noticed texture that still exists is registered with the ledger's derived registry
    /// (one round of its locks, at the renderer's position) and watched; its first fill is the
    /// refresh's that follows (`refresh_dirty`: a never-filled texture a slot shows goes first).
    pub(crate) fn stream_drain(&mut self) {
        if self.stream.noticed.is_empty() {
            return;
        }
        let t0 = crate::tick::Tick::now();
        let noticed = std::mem::take(&mut self.stream.noticed);
        let before = noticed.len();
        // (Gone since: superseded or destroyed within the same batch of slot reads. A texture the
        // refresh reached already through another caller is registered: left as it is.)
        let live: Vec<(u64, (u64, u64))> = noticed.into_iter().filter(|&(id, range)| range.1 != 0 && self.images.contains_key(&id) && self.tex_keys.contains_key(&id) && !self.derived_copy_registered(id)).collect();
        self.stream.counts[2] += (before - live.len()) as u64;
        if live.is_empty() {
            return;
        }
        self.derived_copies(&live);
        for &(id, range) in &live {
            self.texw.add(id, range);
            // Its first fill is this refresh's, whoever names it: owed ahead of the lists that
            // follow (C8.4), outside the refresh's budget. (The refresh takes a never-filled
            // texture first only if a slot names it, and the slot write names an object's texture
            // only once it is filled: without this such a texture, made again at a slot write
            // after an eviction, waited unfilled behind its own slot.)
            self.texw.dirty.insert(id);
            self.texw.forced.insert(id);
        }
        self.stream.counts[1] += live.len() as u64;
        self.stream.counts[3] += 1;
        self.pf_batch("tex: stream drain (noticed textures registered, one lock round)", t0, live.len() as u64);
    }

    /// The setup work is about to be handed to the queue: the guards of everything watched since
    /// the last arm go up first (module note), and those of what left the watch come down.
    pub(crate) fn stream_arm(&mut self) {
        if !self.stream_batched() || !self.texw.has_requests() {
            return;
        }
        let (t0, c0) = (crate::tick::Tick::now(), crate::lat::cpu_start());
        self.texw.publish();
        self.stream.counts[4] += 1;
        self.pf("tex: stream guards armed (one call per submission)", t0);
        self.pf_cpu("cpu: tex: stream guards armed", c0);
    }

    /// Rule 32 at a submission: a texture noticed and not drained would be shown by this
    /// submission's slots with no fill ordered ahead of it.
    pub(crate) fn stream_check_submit(&mut self) {
        self.evacuated_check_submit();
        let waiting = self.stream.noticed.iter().filter(|&&(id, _)| self.images.contains_key(&id) && self.naming.contains_key(&id)).count();
        if waiting != 0 {
            let first = self.stream.noticed.iter().find(|&&(id, _)| self.images.contains_key(&id) && self.naming.contains_key(&id)).map_or(0, |n| n.0);
            self.fail("texture stream: a submission while textures its slots show were noticed and not drained (no fill ordered ahead of it)", || format!("{waiting} textures, first {first:#x}"));
        }
    }

    /// The stats line of the stream (None with the per-texture path).
    pub(crate) fn stream_line(&self) -> Option<String> {
        (self.stream.level != 0).then(|| self.stream_report())
    }

    /// For tests: this present's refresh budget is spent (first fills named by index slots are
    /// then put off to the refresh, `upload`).
    #[doc(hidden)]
    pub fn refresh_budget_spent(&mut self) {
        self.texw.refresh_record(self.frame_no, u64::MAX / 4, 0);
    }

    /// For tests: the arena's empty blocks go back to the device now (as the reclaimer's first
    /// step does at the limit).
    #[doc(hidden)]
    pub fn arena_give_back_empty(&mut self) -> usize {
        self.arena.take_made();
        self.arena.reclaim_empty(&self.d.dev, false)
    }

    /// For tests: the slots to read again at this Execute, as the live loop takes them after an
    /// Execute's slot reads (`Live::retry_slot_reads`).
    #[doc(hidden)]
    pub fn retry_slots_now(&mut self) -> Vec<u64> {
        self.take_retry_slots()
    }

    /// For tests: what the timeline passed is freed now (`retire`).
    #[doc(hidden)]
    pub fn retire_now(&mut self) {
        self.retire();
    }

    /// For tests: `evacuate` for the card's heap, as the reclaimer calls it at the limit.
    #[doc(hidden)]
    pub fn evacuate_now(&mut self) -> u64 {
        self.evacuate(umem::Kind::Vram, 0, true)
    }

    /// The stream's counts since the start.
    #[doc(hidden)]
    pub fn stream_report(&self) -> String {
        let c = self.stream.counts;
        format!("texture stream (XUMA_TEXSTREAM={}): noticed {}, registered by drains {} in {} drains, gone before their drain {}, guard arms {}", self.stream.level, c[0], c[1], c[3], c[2], c[4])
    }
    /// Placed texture `id` was made over `[address, end)` with description `desc`, and the head
    /// rule ends `gone` (`Census`).
    pub(crate) fn stream_census_placed(&mut self, id: u64, address: u64, end: u64, desc: [u32; 14], gone: &[u64]) {
        let frame = self.frame_no;
        let c = &mut self.stream.census;
        c.placed += 1;
        if let Some(at) = c.ended_keys.remove(&(address, desc)) {
            let later = frame.saturating_sub(at);
            c.again[if later <= 1 { 0 } else if later <= 60 { 1 } else { 2 }] += 1;
        }
        for &old in gone {
            let Some(&key) = self.placed_keys.get(&old) else { continue };
            let (named, owed, written) = (self.naming.contains_key(&old), self.derived_fill_owed(old), self.images.get(&old).is_some_and(|i| i.desc.flags & 7 != 0));
            let c = &mut self.stream.census;
            c.ended[usize::from(key.0 != address)] += 1;
            c.ended[2] += u64::from(named);
            c.ended[3] += u64::from(owed);
            c.ended[4] += u64::from(written);
            if c.ended_keys.len() >= ENDED_MAX {
                c.ended_keys.clear();
            }
            c.ended_keys.insert(key, frame);
        }
        if self.stream.census.placed % SAMPLE == 0 {
            let kept = self
                .placed_at
                .range((address.saturating_sub(REACH), 0)..(end, 0))
                .filter(|&(&(at, other), &e)| other != id && !gone.contains(&other) && e > address && at < end && self.images.get(&other).is_some_and(|i| i.desc.flags & 7 == 0))
                .count();
            let c = &mut self.stream.census;
            c.sampled += 1;
            c.overlapped_kept += kept as u64;
        }
    }

    /// The replacement census's line (None before any placement).
    pub(crate) fn stream_census_line(&self) -> Option<String> {
        let c = &self.stream.census;
        (c.placed != 0).then(|| format!(
            "placed textures made {}; ended by the head rule: {} at the same start with another length, {} starting elsewhere in the head (of all: {} a slot showed, {} behind a reported write, {} GPU-written); ended keys made again: {} within a present, {} within 60, {} later; of {} placements sampled, {} textures whose bytes they overlap stayed",
            c.placed, c.ended[0], c.ended[1], c.ended[2], c.ended[3], c.ended[4], c.again[0], c.again[1], c.again[2], c.sampled, c.overlapped_kept
        ))
    }

    /// `destroy_object`'s part for a texture: its watch, keys, twins, write-back and registrations
    /// end. `was_depth`: the object's image was a depth texture, or it had none.
    pub(crate) fn texture_state_gone(&mut self, id: u64, was_depth: bool) {
        use crate::twin::PLANES;
        use crate::Img;
        if self.texw.watched(id) {
            self.texw.remove(id);
            // (`XUMA_TEXSTREAM`: the guard's release leaves with the next submission's requests.)
            if !self.stream_batched() {
                self.texw.publish();
            }
        }
        self.tex_keys.remove(&id);
        self.fill_info.remove(&id);
        self.held_from.remove(&id);
        self.lazy.remove(&id);
        let mut had_twin = false;
        for p in PLANES {
            if let Some(t) = self.twins.remove(&(id, p)) {
                had_twin = true;
                // The twin goes with its depth texture, once the GPU is past them.
                let views = self.take_views(t.image);
                self.retire_image(Img { image: t.image, mem: t.mem, desc: t.desc, fmt: t.fmt, bpp: 0, layers: 1, mips: 1, depth: false, base: 0, epoch: 0 }, views, "depth twin destroyed while descriptors show it");
                self.inflight_temps.push((self.serial + 1, vec![t.buf]));
            }
        }
        // (Slots get a twin's view only of a depth texture, slotwrite.rs: no scan of them for a
        // texture copy; `texback_gone` scans its maps only for a texture an unordered slot showed.)
        if was_depth || had_twin {
            self.twin_slots.retain(|_, v| v.0 != id);
        }
        self.texback_gone(id);
        self.derived_texture_gone(id);
    }
}
