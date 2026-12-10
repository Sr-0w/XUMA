//! Diagnostic (corruption G, 2026-12-04): GPU write views into the title's cached-CPU view space.
//!
//! `VKB_CPU_SPACE_WRITES=<file>`: every unordered buffer view (descriptor slot or root view) whose
//! bytes lie in [`LO`, `HI`) (the title's 24 GiB space of protection 0x4) is noted by (pipeline,
//! address, length) with its first and last use and count; a thread of its own rewrites the file
//! every 2 s (AGENTS.md rule 31: the renderer takes one lock around a map insert). vk58/vk59 showed
//! that dropping the GPU's writes there ends corruption G (and breaks water and skinning, so those
//! writes are legitimate): this names the pipelines that write there, to match against the bytes a
//! crash finds overwritten. Remove once G is closed.
use std::collections::HashMap;
use std::io::Write;
use std::sync::{LazyLock, Mutex};

pub(crate) const LO: u64 = 0x1_0000_0000;
pub(crate) const HI: u64 = 0x7_0000_0000;

struct Use {
    first_ms: u64,
    last_ms: u64,
    count: u64,
}

static START: LazyLock<std::time::Instant> = LazyLock::new(std::time::Instant::now);
static MAP: LazyLock<Mutex<HashMap<(u64, u64, u64, u8), Use>>> = LazyLock::new(Default::default);
static ON: LazyLock<bool> = LazyLock::new(|| {
    let Ok(path) = std::env::var("VKB_CPU_SPACE_WRITES") else { return false };
    let spawned = std::thread::Builder::new().name("vkb-cpuwrites".into()).spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(2));
        let mut rows: Vec<String> = {
            let m = MAP.lock().unwrap_or_else(|p| p.into_inner());
            m.iter()
                .map(|(&(pipe, at, len, kind), u)| format!("{}\t{pipe:#x}\t{at:#x}\t{len:#x}\t{}\t{}\t{}\n", kind as char, u.first_ms, u.last_ms, u.count))
                .collect()
        };
        rows.sort_unstable();
        let tmp = format!("{path}.tmp");
        if let Ok(mut f) = std::fs::File::create(&tmp) {
            let _ = writeln!(f, "# kind pipeline address length first_ms last_ms count (now {} ms)", START.elapsed().as_millis());
            for r in &rows {
                let _ = f.write_all(r.as_bytes());
            }
            drop(f);
            let _ = std::fs::rename(&tmp, &path);
        }
    });
    spawned.is_ok()
});

/// `XUMA_WRING`: the root views programs can store through in the submission being recorded
/// (pipeline, address), each noted once per submission; and that submission's serial.
static ROOTS: LazyLock<Mutex<std::collections::HashSet<(u64, u64)>>> = LazyLock::new(Default::default);
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The lists recorded so far went as `serial`: the next root views are the next submission's.
pub(crate) fn submitted(serial: u64) {
    if umem::wring::on() {
        SERIAL.store(serial + 1, std::sync::atomic::Ordering::Relaxed);
        ROOTS.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }
}

/// A write view of `[at, at + len)` used by `pipe`; `kind` 'u' slot, 'r' root view.
pub(crate) fn note(pipe: u64, at: u64, len: u64, kind: u8) {
    // The write ring: a root view has no length (the program stores from its address on); a
    // slot's view is noted where its descriptor is made (descjob.rs) and here, on the
    // renderer's own path.
    if umem::wring::on() {
        match kind {
            b'r' if at != 0 => {
                if ROOTS.lock().unwrap_or_else(|p| p.into_inner()).insert((pipe, at)) {
                    umem::wring::note(umem::wring::STORE_ROOT, at, 0, pipe, SERIAL.load(std::sync::atomic::Ordering::Relaxed));
                }
            }
            b'u' => umem::wring::note(umem::wring::STORE_VIEW, at, len, pipe, 1),
            _ => {}
        }
    }
    if at >= HI || at.saturating_add(len.max(1)) <= LO || !*ON {
        return;
    }
    let t = START.elapsed().as_millis() as u64;
    let mut m = MAP.lock().unwrap_or_else(|p| p.into_inner());
    let u = m.entry((pipe, at, len, kind)).or_insert(Use { first_ms: t, last_ms: t, count: 0 });
    u.last_ms = t;
    u.count += 1;
}
