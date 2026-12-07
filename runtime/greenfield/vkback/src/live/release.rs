//! Release of what the queues hold, as far as their waits are met (moved out of live.rs, AGENTS.md
//! rule 4).

use super::*;

impl Live {
    /// boxon-gpu-vk `queue::release_held`: runs what queues hold as far as their waits are met
    /// (`present_queue`: at a present, runs everything except independent async queue remaps), each
    /// queue's in order, until nothing moves.
    pub(crate) fn release(&mut self, present_queue: Option<u64>) {
        let all = present_queue.is_some();
        if self.held.values().all(|h| h.is_empty()) {
            return;
        }
        loop {
            let mut moved = false;
            let queues: Vec<u64> = self.held.keys().copied().collect();
            for q in queues {
                loop {
                    if matches!(self.held.get(&q).and_then(|h| h.front()), Some(Held::Remap { .. })) {
                        let wait = present_queue.is_some_and(|pq| self.remap_blocks_present(q, pq));
                        if !self.remap_front(q, wait) {
                            break;
                        }
                        // Stage M4: the page-mapping copy changed title pages at this queue position;
                        // the objects derived from them are acted on before the parts held behind it.
                        self.be.derived_reach_after_copy();
                        moved = true;
                        continue;
                    }
                    let done = self.be.completed_serial();
                    let ready = match self.held.get(&q).and_then(|h| h.front()) {
                        None => break,
                        Some(Held::Part { gate, .. }) => {
                            let gate = gate.clone();
                            let mut met = true;
                            for w in &gate {
                                if !self.value_met(w, done) {
                                    met = false;
                                    break;
                                }
                            }
                            if !met && all {
                                self.wait_stats.1 += 1;
                                umem::loud::fail("C6: a queue's wait for a memory value was given up at a present (its dependency did not hold)", || format!("queue {q:#x} runs on ({gate:x?})"));
                            }
                            met || all
                        }
                        Some(Held::Wait { fence, value }) => {
                            let met = self.fence_values.get(fence).copied().unwrap_or(0) >= *value;
                            if all && !met {
                                // C6/C9.1 (audit P2-F): a dependency ends when it holds, never at a
                                // frame boundary: giving it up is a rule-32 error.
                                self.be.c9.fence_waits_given_up += 1;
                                let (f, v, have) = (*fence, *value, self.fence_values.get(fence).copied().unwrap_or(0));
                                umem::loud::fail("C6: a queue's fence wait was given up at a present (its dependency did not hold)", || format!("queue {q:#x} fence {f:#x} waits for {v}, has {have}"));
                            }
                            all || met
                        }
                        Some(Held::Signal { .. }) => true,
                        // Handled above.
                        Some(Held::Remap { .. }) => false,
                    };
                    if !ready {
                        break;
                    }
                    moved = true;
                    match self.held.get_mut(&q).and_then(|h| h.pop_front()) {
                        Some(Held::Part { list, src, cut, .. }) => {
                            if cut.is_whole() {
                                let mut local_labels: HashMap<u64, u64> = src.label_writes.iter().copied().collect();
                                let mut batch: Vec<(u64, Arc<ClosedList>)> = vec![(list, src)];
                                loop {
                                    let next_gate = match self.held.get(&q).and_then(|h| h.front()) {
                                        Some(Held::Part { cut: c, gate: g, .. }) if c.is_whole() => g.clone(),
                                        _ => break,
                                    };
                                    let mut met = true;
                                    for w in &next_gate {
                                        if w.address != 0 && local_labels.get(&w.address).is_some_and(|&v| w.holds_for(v)) {
                                            continue;
                                        }
                                        if !self.value_met(w, done) {
                                            met = false;
                                            break;
                                        }
                                    }
                                    if !met && !all {
                                        break;
                                    }
                                    if !met && all {
                                        self.wait_stats.1 += 1;
                                        umem::loud::fail("C6: a queue's wait for a memory value was given up at a present (its dependency did not hold)", || format!("queue {q:#x} runs on ({next_gate:x?})"));
                                    }
                                    if let Some(Held::Part { list: l2, src: s2, .. }) = self.held.get_mut(&q).and_then(|h| h.pop_front()) {
                                        for &(a, v) in &s2.label_writes {
                                            local_labels.insert(a, v);
                                        }
                                        batch.push((l2, s2));
                                    }
                                }
                                let refs: Vec<(u64, &Arc<ClosedList>)> = batch.iter().map(|(l, s)| (*l, s)).collect();
                                self.run_whole_lists(&refs);
                                let ran_ids: Vec<u64> = batch.iter().map(|&(l, _)| l).collect();
                                self.be.submit(q, &ran_ids);
                                let serial = self.be.submitted_serial();
                                for (a, v) in local_labels {
                                    self.label_writes.insert(a, (v, serial));
                                }
                            } else {
                                self.run_list(list, &src, cut.picks());
                                self.stats.lists_run += 1;
                                self.be.submit(q, &[list]);
                                let serial = self.be.submitted_serial();
                                for (a, v) in label_writes_of(cut.picks().map(|(i, _)| &src[i])) {
                                    self.label_writes.insert(a, (v, serial));
                                }
                            }
                        }
                        Some(Held::Signal { fence, value }) => self.signal_now(q, fence, value),
                        Some(Held::Wait { .. }) | Some(Held::Remap { .. }) | None => {}
                    }
                }
            }
            if !moved {
                break;
            }
        }
        self.held.retain(|_, h| !h.is_empty());
    }
}
