//! The top levels' instance table (moved out of hwrt.rs, AGENTS.md rule 4): every bottom level
//! at every address that shows it whole at the build's position, sorted by console address.

use super::*;

impl HwRt {
    /// Makes the instance table of `key` (the bottom levels' version, the views epoch); the old
    /// one is released after `hold`.
    pub(super) fn make_table(&mut self, d: &Dev, key: (u64, u64), hold: u64) -> Result<(), String> {
        let t_table = std::time::Instant::now();
        let mut rows: Vec<(u64, Arc<HostAs>)> = self.map.iter().filter(|(_, a)| !a.top).map(|(&k, a)| (k, a.clone())).collect();
        let ids: Vec<umem::derived::DerivedId> = rows.iter().filter_map(|r| self.dests.get(&r.0).map(|d| d.0)).collect();
        let at: Vec<usize> = rows.iter().enumerate().filter(|(_, r)| self.dests.contains_key(&r.0)).map(|(i, _)| i).collect();
        // The aliases from the cache where the structure's views version is the one they were
        // read at; the ledger asked for the rest.
        let versions = umem::derived::views_versions(&ids);
        let missing: Vec<(umem::derived::DerivedId, u64)> = ids.iter().zip(&versions).filter_map(|(&id, v)| {
            let v = (*v)?;
            (self.aliases.get(&id).map(|a| a.0) != Some(v)).then_some((id, v))
        }).collect();
        self.stats.alias_asked += missing.len() as u64;
        let ask: Vec<umem::derived::DerivedId> = missing.iter().map(|m| m.0).collect();
        for &(id, v) in &missing {
            self.aliases.insert(id, (v, vec![]));
        }
        for (i, others) in umem::derived::other_addresses_at_position(&ask) {
            if let Some(a) = self.aliases.get_mut(&ask[i]) {
                a.1 = others;
            }
        }
        if self.aliases.len() > 2 * ids.len() + 1024 {
            let live: std::collections::HashSet<umem::derived::DerivedId> = ids.iter().copied().collect();
            self.aliases.retain(|id, _| live.contains(id));
        }
        // STRICT: the cache against the ledger now (rule 32 if a structure's aliases moved
        // without its views version changing).
        if umem::loud::strict() {
            for (i, fresh) in umem::derived::other_addresses_at_position(&ids) {
                if self.aliases.get(&ids[i]).map(|a| &a.1) != Some(&fresh) {
                    umem::loud::fail("hardware RT: a bottom level's other addresses changed with no change of its views version (instance table cache)", || format!("{:?}", ids[i]));
                }
            }
        }
        for (i, id) in ids.iter().enumerate() {
            // (A structure the ledger no longer knows shows nowhere else.)
            if versions[i].is_none() {
                continue;
            }
            let Some(others) = self.aliases.get(id).map(|a| &a.1).filter(|o| !o.is_empty()) else { continue };
            let a = rows[at[i]].1.clone();
            self.stats.alias_rows += others.len() as u64;
            rows.extend(others.iter().map(|&o| (o, a.clone())));
        }
        rows.sort_by_key(|r| r.0);
        // One structure per address: two registrations naming one address is the ledger's
        // contradiction, said aloud.
        if let Some(w) = rows.windows(2).find(|w| w[0].0 == w[1].0 && !Arc::ptr_eq(&w[0].1, &w[1].1)) {
            umem::loud::fail("C9: hardware RT instance table: two bottom levels at one address at the build's position", || format!("{:#x}", w[0].0));
        }
        rows.dedup_by_key(|r| r.0);
        let tb = self.lease(d, (rows.len() as u64 * 16).max(16), true)?;
        for (i, (k, a)) in rows.iter().enumerate() {
            // SAFETY: host visible, mapped, 16 bytes an entry inside the lease.
            unsafe {
                let at = tb.ptr.add(i * 16) as *mut u64;
                at.write_unaligned(*k);
                at.add(1).write_unaligned(a.addr);
            }
        }
        if let Some((_, old, _, _)) = self.table.take() {
            // The old table may still be read by work in flight.
            self.release(old, true, hold);
        }
        let entries = rows.len() as u32;
        self.table = Some((key, tb, entries, rows.into_iter().map(|r| r.1).collect()));
        self.stats.tables += 1;
        self.stats.table_ns += t_table.elapsed().as_nanos() as u64;
        Ok(())
    }
}
