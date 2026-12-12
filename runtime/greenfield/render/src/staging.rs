//! The fills' staging ring, as a policy with no Vulkan (fill.rs holds the buffers): blocks of
//! card memory the detile pass writes and the copy into the image reads. A fill takes bytes
//! linearly from the current block; a block is used again from its start once the GPU completed
//! the last submission that reads it (fills complete in submission order: no per-range book).
//!
//! What the old renderer's ring kept and this one lost when it became a growing ring of blocks
//! (xr56: 12 blocks, 3 GiB of card memory held for good after the load bursts, with the textures
//! refused for want of memory):
//! * **bounded**: past [`MAX_BLOCKS`] a fill is put off to a later submission (no CPU wait on the
//!   submit path; the GPU frees blocks meanwhile), instead of taking more card memory;
//! * **trimmed**: a block the GPU is done with and that no fill took for [`IDLE_ROUNDS`]
//!   completions goes back to the device, down to [`KEEP_IDLE`] spare.

/// Blocks before fills are put off rather than another taken (1 GiB).
pub const MAX_BLOCKS: usize = 4;
/// Spare blocks kept when idle.
pub const KEEP_IDLE: usize = 1;
/// Completions (the renderer's retirements) a spare block stays without a fill before it goes.
pub const IDLE_ROUNDS: u64 = 600;

#[derive(Clone, Copy, Debug)]
struct Slot {
    head: u64,
    /// The last timeline value of a submission that reads this block.
    last_use: u64,
    /// The completion count when a fill last took bytes of it.
    touched: u64,
}

/// What a fill does to get `bytes` of staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take {
    /// At `offset` of block `block`.
    At { block: usize, offset: u64 },
    /// Make a block and call [`Ring::added`].
    New,
    /// The ring is at its bound and no block is free: the fill goes with a later submission.
    Full,
}

#[derive(Debug, Default)]
pub struct Ring {
    block: u64,
    slots: Vec<Option<Slot>>,
    current: Option<usize>,
    done: u64,
    rounds: u64,
}

impl Ring {
    /// A ring of blocks of `block` bytes.
    pub fn new(block: u64) -> Ring {
        Ring { block, ..Default::default() }
    }

    /// Blocks alive.
    pub fn blocks(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    /// `bytes` (at most a block) for a fill of the submission of timeline value `use_value`.
    pub fn take(&mut self, bytes: u64, use_value: u64) -> Take {
        let (block, rounds) = (self.block, self.rounds);
        if let Some(c) = self.current {
            if let Some(s) = self.slots[c].as_mut().filter(|s| s.head + bytes <= block) {
                let offset = s.head;
                s.head += bytes;
                s.last_use = s.last_use.max(use_value);
                s.touched = rounds;
                return Take::At { block: c, offset };
            }
        }
        // A block the GPU is done with, from its start.
        let done = self.done;
        let free = self.slots.iter().position(|s| s.is_some_and(|s| s.last_use <= done));
        if let Some(k) = free {
            self.slots[k] = Some(Slot { head: bytes, last_use: use_value, touched: rounds });
            self.current = Some(k);
            return Take::At { block: k, offset: 0 };
        }
        if self.blocks() >= MAX_BLOCKS {
            return Take::Full;
        }
        Take::New
    }

    /// The owner made a block: its index; the fill takes `bytes` at its start.
    pub fn added(&mut self, bytes: u64, use_value: u64) -> usize {
        let slot = Some(Slot { head: bytes, last_use: use_value, touched: self.rounds });
        let k = match self.slots.iter().position(Option::is_none) {
            Some(k) => {
                self.slots[k] = slot;
                k
            }
            None => {
                self.slots.push(slot);
                self.slots.len() - 1
            }
        };
        self.current = Some(k);
        k
    }

    /// The GPU completed the submissions up to `done`. The blocks to give back to the device:
    /// done with, not taken from for [`IDLE_ROUNDS`] completions, beyond [`KEEP_IDLE`] spare.
    pub fn completed(&mut self, done: u64) -> Vec<usize> {
        self.done = self.done.max(done);
        self.rounds += 1;
        let (done, rounds) = (self.done, self.rounds);
        let mut idle: Vec<(u64, usize)> = self.slots.iter().enumerate().filter_map(|(k, s)| s.filter(|s| s.last_use <= done && rounds - s.touched > IDLE_ROUNDS).map(|s| (s.touched, k))).collect();
        // The most recently used stay.
        idle.sort_unstable_by(|a, b| b.cmp(a));
        let spare = self.slots.iter().flatten().filter(|s| s.last_use <= done).count();
        let keep = KEEP_IDLE.saturating_sub(spare - idle.len());
        let gone: Vec<usize> = idle.into_iter().skip(keep).map(|x| x.1).collect();
        for &k in &gone {
            self.slots[k] = None;
            if self.current == Some(k) {
                self.current = None;
            }
        }
        gone
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_is_bounded_trimmed_and_never_reuses_bytes_in_flight() {
        const BLOCK: u64 = 1 << 20;
        let mut seed = 0x2026_1212_0000_0001u64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut ring = Ring::new(BLOCK);
        // Per block: the ranges taken and the timeline value that reads each.
        let mut live: Vec<Vec<(u64, u64, u64)>> = Vec::new();
        let (mut value, mut done) = (1u64, 0u64);
        let (mut full, mut trimmed, mut peak) = (0u64, 0u64, 0usize);
        for step in 0..300_000u64 {
            // Bursts (a scene load) and calm stretches.
            let burst = (step / 5_000) % 4 == 0;
            match rnd(if burst { 12 } else { 400 }) {
                0..=7 => {
                    let bytes = (1 + rnd(if burst { 600 } else { 64 })) * 1024;
                    {
                        match ring.take(bytes, value) {
                            Take::At { block, offset } => {
                                assert!(offset + bytes <= BLOCK, "step {step}: past the block");
                                let ranges = &mut live[block];
                                ranges.retain(|r| r.2 > done);
                                assert!(ranges.iter().all(|&(a, n, _)| offset + bytes <= a || a + n <= offset), "step {step}: bytes of block {block} handed out while a submission in flight reads them");
                                ranges.push((offset, bytes, value));
                            }
                            Take::New => {
                                let k = ring.added(bytes, value);
                                if live.len() <= k {
                                    live.resize(k + 1, Vec::new());
                                }
                                assert!(live[k].is_empty(), "step {step}: a block made over one that is alive");
                                live[k].push((0, bytes, value));
                                assert!(ring.blocks() <= MAX_BLOCKS, "step {step}: the ring passed its bound");
                            }
                            // Full: the fill is put off (no wait); only at the bound, with no
                            // block the GPU is done with.
                            Take::Full => {
                                assert_eq!(ring.blocks(), MAX_BLOCKS, "step {step}: full below the bound");
                                assert!(live.iter().all(|b| b.iter().any(|r| r.2 > done)), "step {step}: full though a block was free");
                                full += 1;
                            }
                        }
                    }
                    peak = peak.max(ring.blocks());
                }
                8 | 9 => value += 1,
                _ => {
                    // The GPU completes some of what was submitted.
                    done = (done + rnd(3)).min(value - 1);
                    for k in ring.completed(done) {
                        assert!(live[k].iter().all(|r| r.2 <= done), "step {step}: block {k} given back while a submission in flight reads it");
                        live[k].clear();
                        trimmed += 1;
                    }
                }
            }
        }
        assert!(full > 100 && trimmed > 10 && peak == MAX_BLOCKS, "{full} fills put off, {trimmed} blocks trimmed, peak {peak} blocks");
        // A calm stretch leaves the spare blocks only.
        for _ in 0..2 * IDLE_ROUNDS {
            ring.completed(value);
        }
        assert!(ring.blocks() <= KEEP_IDLE, "{} blocks kept idle", ring.blocks());
    }
}
