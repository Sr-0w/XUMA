//! Compaction of bottom levels: their compacted sizes queried after a build, and those that save
//! enough copied compacted into a structure of their size (provisioned from the arena first).

use super::*;

impl VulkanBackend {
    /// The compacted sizes of the bottom levels just built, into the query ring (after the builds'
    /// barrier, in the same command buffer).
    pub(crate) fn hwrt_query_compacted(&mut self, cb: vk::CommandBuffer) {
        let serial = self.hold_serial();
        let frame = self.frame_no;
        let Some(h) = self.hwrt.as_mut() else { return };
        let fresh = std::mem::take(&mut h.fresh);
        let pool = h.qpool;
        let mut writes = vec![];
        for (key, w) in fresh {
            let Some(a) = w.upgrade() else { continue };
            let query = h.qnext % COMPACT_QUERIES;
            h.qnext = h.qnext.wrapping_add(1);
            // The oldest query of the ring is given up when it is still waiting.
            while h.compacts.len() >= COMPACT_QUERIES as usize {
                h.compacts.pop_front();
            }
            writes.push((a.accel, query));
            h.stats.compact_queried += 1;
            let built = a.built;
            h.compacts.push_back(Compact { key, a: w, built, query, serial, frame });
        }
        for (accel, q) in writes {
            unsafe {
                self.vk.cmd_reset_query_pool(cb, pool, q, 1);
                self.vk.cmd_as_compacted_size(cb, accel, pool, q);
            }
        }
    }

    /// Bottom levels that kept unchanged for `COMPACT_AFTER_FRAMES` frames and whose query the GPU
    /// answered: those that save at least `COMPACT_MIN_SAVING` are copied compacted into a smaller
    /// structure, which takes their place in the map (the old one goes to the graves; top levels
    /// holding it keep it until they are rebuilt; the instance table follows `version`).
    pub(crate) fn hwrt_compact_due(&mut self, cb: vk::CommandBuffer) {
        self.hwrt_provision();
        let done = self.refresh_done_serial();
        let (frame, serial) = (self.frame_no, self.hold_serial());
        // The structures due and their compacted sizes; each then gets room of its size from the
        // arena (the store does not grow by itself: `BufHeap::provisioned`) before it is made.
        let mut due: Vec<(u64, Arc<HostAs>, u64)> = vec![];
        {
            let d = &self.d as *const Dev;
            let Some(h) = self.hwrt.as_mut() else { return };
            // SAFETY: `self.d` is not touched through `h` (a separate field).
            let d = unsafe { &*d };
            while let Some(c) = h.compacts.front() {
                if c.serial > done || c.frame + COMPACT_AFTER_FRAMES > frame {
                    break;
                }
                let c = h.compacts.pop_front().unwrap();
                let Some(a) = c.a.upgrade().filter(|a| a.built == c.built && h.map.get(&c.key).is_some_and(|m| Arc::ptr_eq(m, a))) else {
                    h.stats.compact_changed += 1;
                    continue;
                };
                let mut size = [0u64; 1];
                let got = unsafe { d.dev.get_query_pool_results(h.qpool, c.query, &mut size, vk::QueryResultFlags::TYPE_64) };
                if got.is_err() || size[0] == 0 {
                    h.stats.compact_query_failed += 1;
                    continue;
                }
                if (size[0] as f64) > a.buf.size as f64 * (1.0 - COMPACT_MIN_SAVING) {
                    h.stats.compact_small_saving += 1;
                    continue;
                }
                due.push((c.key, a, size[0]));
            }
        }
        let mut copies = vec![];
        for (key, a, size) in due {
            self.hwrt_provision_for(size.next_multiple_of(256), 0);
            let d = &self.d as *const Dev;
            let Some(h) = self.hwrt.as_mut() else { return };
            // SAFETY: as above.
            let d = unsafe { &*d };
            // Still the structure at its key (nothing in between changes the map, but say it).
            if !h.map.get(&key).is_some_and(|m| Arc::ptr_eq(m, &a)) {
                h.stats.compact_changed += 1;
                continue;
            }
            // (No room even so: the arena could not give it; the structure stays uncompacted.)
            let Ok(mut n) = h.create(d, size, false) else { continue };
            n.updatable = false;
            n.prims = a.prims.clone();
            copies.push((a.accel, n.accel));
            h.stats.compacted += 1;
            h.stats.compacted_saved += a.buf.size.saturating_sub(n.buf.size);
            let old = h.map.insert(key, Arc::new(n));
            if let Some(old) = old {
                h.bury(serial, old);
            }
            h.version += 1;
        }
        if copies.is_empty() {
            return;
        }
        for (s, t) in copies {
            unsafe { self.vk.cmd_copy_as_compact(cb, s, t) };
        }
        self.barrier_all(cb);
        self.dirty = true;
    }
}
