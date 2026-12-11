//! Page-mapping copies in queue order (vkback live; the roadmap, learnings map-order.md).
//!
//! `CopyPageMappingsBatchX` is a queue operation on the console: it runs after the work submitted to
//! the queue before it and before the work after it ("order CopyPageMappingsBatchX behind a queue's
//! timeline"): the batch is read at the call
//! (the title's arrays may be reused at once) and mapped when the queue gets there. Here the queue is
//! vkback's live renderer: the call is recorded and registered with vkback (`vklive::remap`),
//! the renderer releases it at its queue position (vkback maporder.rs, live.rs `remap_reached`) and
//! waits, and this module's remapper thread maps it. Earlier D3D12-path races (a remap under a running
//! submission faulted it, or GPU writes landed before a remap) are handled by vkback's umem binds:
//! they wait for the submitted work on the GPU and vkback lands no
//! writes by CPU copy into remapped title memory, so nothing more is needed for them.
//!
//! Deviation: the console's XMemMapPhysicalPages* calls stay immediate (CPU calls);
//! only the queue operation waits. The source pool pages are read when the remap runs, as the
//! console's GPU reads the pool's page entries when it gets there.

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::queue::PageOp;

/// Remaps registered as deferred, by event sequence number: the pool and the ops read at the call.
static PENDING: Mutex<BTreeMap<u64, (u64, Vec<PageOp>)>> = Mutex::new(BTreeMap::new());
/// Diagnostic (corruption G, 2026-12-04): destination ranges of remaps registered and not yet applied,
/// so a CPU write (DirectStorage) can tell it lands where a queue-ordered remap is still to come.
static PENDING_DESTS: Mutex<BTreeMap<u64, Vec<(u64, u64)>>> = Mutex::new(BTreeMap::new());

/// Diagnostic (corruption G, `BOXON_REMAP_IDCHECK=1`): per remap, the hash of its source pool pages'
/// physical identities at the call, compared when it is applied: a difference means the title changed
/// the pool's pages between its call and our (late) apply, so the copy maps other pages than at the call.
static SOURCE_IDS: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());

pub(crate) fn idcheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BOXON_REMAP_IDCHECK").is_ok_and(|v| v != "0"))
}

/// The hash of the source pages' identities of `ops` (title thread, outside the event lock).
pub(crate) fn source_ids(ops: &[PageOp]) -> Option<u64> {
    let f = crate::resource::identity_hash()?;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for op in ops {
        let v = match *op {
            PageOp::Copy { source, len, .. } => f(source, len),
            PageOp::Fill { source, .. } => f(source, 0x10000),
            _ => continue,
        };
        h = (h ^ v).wrapping_mul(0x100_0000_01b3);
    }
    Some(h)
}

fn check_sources(seq: u64, ops: &[PageOp]) {
    let Some(then) = SOURCE_IDS.lock().unwrap_or_else(|p| p.into_inner()).remove(&seq) else { return };
    static CHECKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = CHECKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if source_ids(ops) != Some(then) {
        let c = CHANGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if c <= 20 || c.is_power_of_two() {
            tracing::warn!(seq, changed = c, checked = n, "BOXON_REMAP_IDCHECK: a page-mapping copy's source pool pages changed between the call and its apply");
        }
    } else if n.is_power_of_two() && n >= 1024 {
        tracing::info!(checked = n, changed = CHANGED.load(std::sync::atomic::Ordering::Relaxed), "BOXON_REMAP_IDCHECK: source identities checked");
    }
}

/// Diagnostic (corruption G, causal test `BOXON_REMAP_SYNC=1`): the highest remap number applied.
static APPLIED: (Mutex<u64>, std::sync::Condvar) = (Mutex::new(0), std::sync::Condvar::new());

/// `BOXON_REMAP_SYNC=1`: the title's CopyPageMappings call returns only once its remap is applied
/// (CPU views and GPU binds together, at its queue position), up to 2 s. Diagnostic only: it
/// removes the window where the title runs on after the call while its mapping is not there yet.
pub(crate) fn wait_applied_if_sync(seq: u64) {
    static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*SYNC.get_or_init(|| std::env::var("BOXON_REMAP_SYNC").is_ok_and(|v| v != "0")) {
        return;
    }
    static WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static TIMEOUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let t0 = std::time::Instant::now();
    let (m, cv) = &APPLIED;
    let mut g = m.lock().unwrap_or_else(|p| p.into_inner());
    while *g < seq {
        let left = std::time::Duration::from_secs(2).saturating_sub(t0.elapsed());
        if left.is_zero() {
            let n = TIMEOUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(n, seq, "BOXON_REMAP_SYNC: page-mapping copy not applied within 2 s; the call returns");
            }
            return;
        }
        g = cv.wait_timeout(g, left).unwrap_or_else(|p| p.into_inner()).0;
    }
    drop(g);
    let n = WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n == 1 || n.is_power_of_two() {
        tracing::info!(n, ms = t0.elapsed().as_secs_f64() * 1e3, "BOXON_REMAP_SYNC: the call waited for its page-mapping copy");
    }
}

/// The first registered, not yet applied remap whose destination overlaps `[at, at + len)`.
pub(crate) fn pending_over(at: u64, len: u64) -> Option<u64> {
    let g = PENDING_DESTS.lock().unwrap_or_else(|p| p.into_inner());
    g.iter().find(|(_, d)| d.iter().any(|&(a, n)| a < at + len && at < a + n)).map(|(&s, _)| s)
}

/// The call was recorded as event `seq`, under the event buffer's lock (`record_queue_call_then`):
/// registers it with vkback. None: deferred (kept here, mapped once released); the ops: the
/// caller maps them now (no renderer to release them). The legacy immediate call-time path
/// is gone: it applied every remap ahead of its queue position (learnings map-order.md).
pub(crate) fn registered(seq: u64, pool: u64, ops: Vec<PageOp>, dests: &[(u64, u64)], ids: Option<u64>) -> Option<Vec<PageOp>> {
    use crate::vklive::codes::REMAP_DEFERRED;
    if let Some(ids) = ids {
        SOURCE_IDS.lock().unwrap_or_else(|p| p.into_inner()).insert(seq, ids);
    }
    // Into PENDING before vkback can release it (the renderer sees the event only after this
    // call returns: we are under the event buffer's lock).
    PENDING.lock().unwrap_or_else(|p| p.into_inner()).insert(seq, (pool, ops));
    PENDING_DESTS.lock().unwrap_or_else(|p| p.into_inner()).insert(seq, dests.to_vec());
    if crate::vklive::remap(seq, dests, REMAP_DEFERRED) {
        start_remapper();
        return None;
    }
    // Refused (the renderer stopped or never started): mapped now, counted.
    static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::warn!(seq, "page-mapping copy not deferred (no vkback renderer to release it): mapped at the call");
    }
    crate::vklive::remap(seq, &[], crate::vklive::codes::REMAP_APPLYING);
    PENDING_DESTS.lock().unwrap_or_else(|p| p.into_inner()).remove(&seq);
    PENDING.lock().unwrap_or_else(|p| p.into_inner()).remove(&seq).map(|p| p.1)
}

/// The remapper thread: maps released remaps in order, reports them done with its next wait.
fn start_remapper() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("vkback-remaps".into()).spawn(|| {
            let mut out = [0u64; 64];
            let mut done = 0;
            loop {
                let Some(n) = crate::vklive::remaps_released(&mut out, 50, done) else {
                    tracing::warn!("vkback live: no answer from the remapper wait (process ending or renderer stopped); the remapper stops");
                    return;
                };
                for &seq in &out[..n] {
                    let job = PENDING.lock().unwrap_or_else(|p| p.into_inner()).remove(&seq);
                    match job {
                        Some((pool, ops)) => {
                            crate::vklive::remap(seq, &[], crate::vklive::codes::REMAP_APPLYING);
                            if idcheck() {
                                check_sources(seq, &ops);
                            }
                            // The copy is event `seq` of the title's stream: its changes are
                            // the ledger's at that position (the work of later events sees
                            // them), not at the events sent by now.
                            umem::ledger::stamped_at(seq, || crate::queue::apply_page_mappings(pool, &ops));
                            PENDING_DESTS.lock().unwrap_or_else(|p| p.into_inner()).remove(&seq);
                        }
                        // Rule 32: our own bookkeeping; loud.
                        None => tracing::error!(seq, "vkback live: a released page-mapping copy is not pending (map-order bookkeeping)"),
                    }
                    done = done.max(seq);
                }
                if n > 0 {
                    let (m, cv) = &APPLIED;
                    *m.lock().unwrap_or_else(|p| p.into_inner()) = done;
                    cv.notify_all();
                }
            }
        });
        if let Err(e) = spawned {
            tracing::error!(%e, "vkback live: no remapper thread; deferred page-mapping copies never run");
        }
    });
}
