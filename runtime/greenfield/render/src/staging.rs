//! The fills' staging ring, as a policy with no Vulkan (fill.rs holds the buffers): blocks of
//! card memory the detile pass writes and the copy into the image reads. A fill takes bytes
//! linearly from the current block; a block is used again from its start once the GPU completed
//! the last submission that reads it (fills complete in submission order: no per-range book).
//!
//! What the old renderer's ring kept and this one lost when it became a growing ring of blocks
//! (xr56: 12 blocks, 3 GiB of card memory held for good after the load bursts, with the textures
//! refused for want of memory):
//! * **bounded**: past [`MAX_BLOCKS`] the owner waits for the GPU to finish the oldest
//!   submission that reads a block, instead of taking more card memory (the old ring: 256 MiB,
//!   16 waits and 10 ms in 235 s of streaming, vk309). Only what one submission stages by itself
//!   may pass the bound: nothing submitted can be waited for then;
//! * **trimmed**: a block the GPU is done with and that no fill took for [`IDLE_ROUNDS`]
//!   completions goes back to the device, down to [`KEEP_IDLE`] spare.

/// Blocks before the owner waits for the GPU rather than take another (1 GiB).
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
    /// Wait for the GPU to complete the submission of this timeline value, call
    /// [`Ring::completed`] and take again.
    Wait(u64),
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
        // At the bound: the oldest submission that reads a block, if one is submitted (the
        // blocks of the submission being recorded cannot be waited for).
        if self.blocks() >= MAX_BLOCKS {
            if let Some(v) = self.slots.iter().flatten().map(|s| s.last_use).filter(|&v| v < use_value).min() {
                return Take::Wait(v);
            }
        }
        Take::New
    }

    /// The device refused a new block (the card is full): the oldest submitted submission that
    /// reads a block, to wait for as at the bound, whatever the number of blocks; `None` when no
    /// block is read by a submitted one (the fill is tried again later, nothing waited for).
    pub fn refused(&self, use_value: u64) -> Option<u64> {
        self.slots.iter().flatten().map(|s| s.last_use).filter(|&v| v < use_value).min()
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

    /// A block the device refused: the owner waits for the oldest submitted reader of a block,
    /// below the bound too, and is told when there is none to wait for.
    #[test]
    fn a_refused_block_waits_for_the_oldest_submitted_reader() {
        let mut r = Ring::new(100);
        assert_eq!(r.refused(1), None, "no block: nothing to wait for");
        assert_eq!(r.take(80, 1), Take::New);
        r.added(80, 1);
        assert_eq!(r.take(80, 2), Take::New, "below the bound a fill asks for a block");
        assert_eq!(r.refused(2), Some(1), "refused: the reader of submission 1 is waited for");
        assert_eq!(r.refused(1), None, "the submission being recorded is not waited for");
        r.completed(1);
        assert_eq!(r.take(80, 2), Take::At { block: 0, offset: 0 }, "after the wait the block is used again");
    }

    /// Generated fills, submissions and completions against a model of the GPU: no byte of a
    /// block is handed out again before the GPU completed the submission that reads it; the ring
    /// passes its bound only for what one submission stages by itself; idle blocks go.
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
        let (mut waits, mut trimmed, mut peak, mut over_bound) = (0u64, 0u64, 0usize, 0u64);
        for step in 0..300_000u64 {
            // Bursts (a scene load) and calm stretches.
            let burst = (step / 5_000) % 4 == 0;
            match rnd(if burst { 12 } else { 400 }) {
                0..=7 => {
                    let bytes = (1 + rnd(if burst { 600 } else { 64 })) * 1024;
                    let mut staged_alone = false;
                    loop {
                        match ring.take(bytes, value) {
                            Take::At { block, offset } => {
                                assert!(offset + bytes <= BLOCK, "step {step}: past the block");
                                let ranges = &mut live[block];
                                ranges.retain(|r| r.2 > done);
                                assert!(ranges.iter().all(|&(a, n, _)| offset + bytes <= a || a + n <= offset), "step {step}: bytes of block {block} handed out while a submission in flight reads them");
                                ranges.push((offset, bytes, value));
                                break;
                            }
                            Take::New => {
                                let k = ring.added(bytes, value);
                                if live.len() <= k {
                                    live.resize(k + 1, Vec::new());
                                }
                                assert!(live[k].is_empty(), "step {step}: a block made over one that is alive");
                                live[k].push((0, bytes, value));
                                if ring.blocks() > MAX_BLOCKS {
                                    staged_alone = true;
                                    // Past the bound: every block is read by this submission.
                                    assert!(live.iter().all(|b| b.iter().map(|r| r.2).max().is_none_or(|last| last == value || last <= done)), "step {step}: the ring passed its bound though a submitted block could be waited for");
                                }
                                break;
                            }
                            Take::Wait(v) => {
                                assert!(v > done && v < value, "step {step}: a wait for {v} with the GPU at {done} and the recording at {value}");
                                waits += 1;
                                done = v;
                                for k in ring.completed(done) {
                                    live[k].clear();
                                }
                            }
                        }
                    }
                    over_bound += u64::from(staged_alone);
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
        assert!(waits > 100 && trimmed > 10 && peak >= MAX_BLOCKS, "{waits} waits, {trimmed} blocks trimmed, peak {peak} blocks, {over_bound} fills past the bound");
        // A calm stretch leaves the spare blocks only.
        for _ in 0..2 * IDLE_ROUNDS {
            ring.completed(value);
        }
        assert!(ring.blocks() <= KEEP_IDLE, "{} blocks kept idle", ring.blocks());
    }
}
