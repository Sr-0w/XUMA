//! The census of placed records (renderer/placed.rs): what the shaders can name. Shaders read
//! placed records only from the shader-visible view heaps, which are title memory the host can
//! read. A thread reads every such heap about twice a second and keeps the set of placed records
//! there; at a Present the renderer takes the latest set and:
//! * marks the textures it names as named (they never end as idle or unnamed while named);
//! * makes the textures of named records it lacks (a record the title copied whose texture had
//!   ended: without this, a texture that ended under VRAM pressure stayed null for good, 5,234
//!   missing views in xr52).
//!
//! A slot read while the title writes it may be torn; a torn record names a shape and address the
//! table resolves or refuses (counted), and a texture made from one ends as unnamed.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use frame::views::VIEW_TAG;

use super::Renderer;

/// Presents before a record whose view could not be made is tried again.
const RETRY_PRESENTS: u64 = 600;

/// Records made per Present at most (the rest at the next ones).
const MAKE_PER_PRESENT: usize = 4096;

#[derive(Default)]
pub(super) struct Census {
    /// Shader-visible view heaps: (heap object, start, bytes).
    heaps: Arc<Mutex<Vec<(u64, u64, u64)>>>,
    /// The latest census: its number, the timeline value being built when it began (the
    /// reclaimer's floor: room.rs), and the placed records seen.
    latest: Arc<Mutex<(u64, u64, Arc<HashSet<(u32, u32)>>)>>,
    /// The timeline value being built, read by the census thread when a census begins.
    pub(super) building: Arc<std::sync::atomic::AtomicU64>,
    /// The floor of the latest census taken (`latest`).
    pub(super) floor: u64,
    taken: u64,
    started: bool,
    /// Records the census found whose view could not be made, and the Present of the attempt:
    /// tried again only after [`RETRY_PRESENTS`] (stale records left in heap slots name shapes or
    /// memory that make no texture; retrying each census held the renderer: 640,719 attempts, xr53).
    failed: std::collections::HashMap<(u32, u32), u64>,
    pub(super) stats: CensusStats,
}

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct CensusStats {
    pub censuses: u64,
    pub records_seen: u64,
    pub made_from_census: u64,
    pub failed_records: u64,
}

impl Census {
    /// A shader-visible view heap made: `count` descriptors of 32 bytes from `start`.
    pub(super) fn heap_made(&mut self, id: u64, start: u64, count: u64) {
        self.heaps.lock().unwrap_or_else(|e| e.into_inner()).push((id, start, count * 32));
        if !self.started {
            self.started = true;
            let (heaps, latest, building) = (self.heaps.clone(), self.latest.clone(), self.building.clone());
            let _ = std::thread::Builder::new().name("xuma-census".into()).spawn(move || run(heaps, latest, building));
        }
    }

    pub(super) fn heap_gone(&mut self, id: u64) {
        self.heaps.lock().unwrap_or_else(|e| e.into_inner()).retain(|h| h.0 != id);
    }

    /// The latest census if newer than the last taken.
    fn take(&mut self) -> Option<Arc<HashSet<(u32, u32)>>> {
        let l = self.latest.lock().unwrap_or_else(|e| e.into_inner());
        (l.0 > self.taken).then(|| {
            self.taken = l.0;
            self.floor = l.1;
            l.2.clone()
        })
    }
}

fn run(heaps: Arc<Mutex<Vec<(u64, u64, u64)>>>, latest: Arc<Mutex<(u64, u64, Arc<HashSet<(u32, u32)>>)>>, building: Arc<std::sync::atomic::AtomicU64>) {
    let mut buf = vec![0u8; 32 * 1024];
    let mut n = 0u64;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(500));
        // (Read before the heaps: a record written after is named by a later submission.)
        let began = building.load(std::sync::atomic::Ordering::Acquire);
        let list = heaps.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut seen = HashSet::new();
        for (_, start, bytes) in list {
            let mut at = 0;
            while at < bytes {
                let len = (bytes - at).min(buf.len() as u64) as usize;
                if crate::selfread::read(start + at, &mut buf[..len]) {
                    for slot in buf[..len].chunks_exact(32) {
                        let w = |i: usize| u32::from_le_bytes([slot[4 * i], slot[4 * i + 1], slot[4 * i + 2], slot[4 * i + 3]]);
                        if w(0) == VIEW_TAG && w(2) >> 30 == 2 {
                            seen.insert((w(1), w(2)));
                        }
                    }
                }
                at += len as u64;
            }
        }
        n += 1;
        *latest.lock().unwrap_or_else(|e| e.into_inner()) = (n, began, Arc::new(seen));
    }
}

impl Renderer {
    /// At a Present: the latest census applied (module note).
    pub(super) fn placed_census(&mut self) {
        let Some(seen) = self.census.take() else { return };
        self.census.stats.censuses += 1;
        self.census.stats.records_seen = seen.len() as u64;
        // Records no longer in any heap leave the failed set.
        self.census.failed.retain(|r, _| seen.contains(r));
        self.census.stats.failed_records = self.census.failed.len() as u64;
        let mut made = 0;
        for &(w0, w1) in seen.iter() {
            if self.placed_mark_named(w0, w1) {
                continue;
            }
            if made >= MAKE_PER_PRESENT {
                continue;
            }
            if self.census.failed.get(&(w0, w1)).is_some_and(|&p| self.presents.saturating_sub(p) < RETRY_PRESENTS) {
                continue;
            }
            self.placed_view(w0, w1);
            made += 1;
            self.census.stats.made_from_census += 1;
            if self.placed_mark_named(w0, w1) {
                self.census.failed.remove(&(w0, w1));
            } else {
                self.census.failed.insert((w0, w1), self.presents);
            }
        }
    }
}
