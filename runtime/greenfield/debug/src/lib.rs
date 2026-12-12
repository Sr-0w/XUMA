//! xuma-debug: XUMA's diagnostics infrastructure (docs/xuma/xuma-debug.md). A permanent component,
//! at the bottom of the dependency graph (no dependencies): umem, the render core and the title
//! side report through it.
//!
//! * [`Cat`] categories, each enabled on its own ([`enable`], `XUMA_DEBUG=cat,cat` at start, the
//!   control channel during the run); [`on`] is one relaxed atomic load, the whole cost of a
//!   disabled call site.
//! * [`record`]: an event into the circular history (lock-free; a record is six words).
//! * [`violation`]: an invariant broken (rule 32, umem's loud failures, the RT audit). Always
//!   recorded; the **first** one of the run fires the hooks ([`on_first_violation`]: the renderer
//!   asks a capture) and dumps the ring, so a run reaches its first violation, not only its
//!   consequences (the old corruption G).
//! * [`dump_ring`]: the history as text, on request, on device loss, on panic
//!   ([`install_panic_hook`]).
//! * [`control`]: the control channel (`XUMA_DEBUG_DIR/ctl`), commands a CLI or a script writes
//!   during a run.
//!
//! Nothing here changes what the renderer does: it observes, records and writes files.

pub mod control;
pub mod watch;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Event categories (bits of the enabled mask).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cat {
    /// Executes, submissions, cuts at value waits, releases.
    Exec = 0,
    /// Value and fence waits, holds, signals.
    Wait = 1,
    /// Texture fills and refills from title memory.
    Fill = 2,
    /// Placed views: textures made and ended, table entries.
    Placed = 3,
    /// Ray tracing: builds, compactions, publications, ends.
    Rt = 4,
    /// Memory: binds, registry invalidations, budget.
    Mem = 5,
    /// Presents and frame pacing.
    Present = 6,
    /// Broken invariants (always recorded).
    Violation = 7,
    /// Images and views: made, ended.
    Image = 8,
    /// Texture contents audit: title memory fingerprinted at each fill (costly: off by default).
    Audit = 9,
}

impl Cat {
    pub const ALL: [Cat; 10] = [Cat::Exec, Cat::Wait, Cat::Fill, Cat::Placed, Cat::Rt, Cat::Mem, Cat::Present, Cat::Violation, Cat::Image, Cat::Audit];

    pub fn name(self) -> &'static str {
        match self {
            Cat::Exec => "exec",
            Cat::Wait => "wait",
            Cat::Fill => "fill",
            Cat::Placed => "placed",
            Cat::Rt => "rt",
            Cat::Mem => "mem",
            Cat::Present => "present",
            Cat::Violation => "violation",
            Cat::Image => "image",
            Cat::Audit => "audit",
        }
    }

    pub fn from_name(n: &str) -> Option<Cat> {
        Cat::ALL.into_iter().find(|c| c.name() == n)
    }
}

/// Enabled categories (bit per [`Cat`]); violations are always on.
static MASK: AtomicU64 = AtomicU64::new(1 << Cat::Violation as u8);
static ENV_READ: OnceLock<()> = OnceLock::new();

fn read_env() {
    ENV_READ.get_or_init(|| {
        if let Ok(v) = std::env::var("XUMA_DEBUG") {
            for name in v.split(',').map(str::trim) {
                if name == "all" {
                    MASK.fetch_or(u64::MAX, Relaxed);
                } else if let Some(c) = Cat::from_name(name) {
                    MASK.fetch_or(1 << c as u8, Relaxed);
                }
            }
        }
    });
}

/// Whether category `c` records (one relaxed load once the environment was read).
#[inline]
pub fn on(c: Cat) -> bool {
    if ENV_READ.get().is_none() {
        read_env();
    }
    MASK.load(Relaxed) & (1 << c as u8) != 0
}

/// Turns category `c` on or off.
pub fn enable(c: Cat, yes: bool) {
    read_env();
    if c == Cat::Violation {
        return;
    }
    if yes {
        MASK.fetch_or(1 << c as u8, Relaxed);
    } else {
        MASK.fetch_and(!(1 << c as u8), Relaxed);
    }
}

/// Records in the ring (a power of two).
const RING: usize = 1 << 16;

/// One record: time (ns since the first record), category and kind (an index into [`KINDS`]),
/// three free words (object ids, positions, timeline values, sizes).
struct Slot {
    seq: AtomicU64,
    time: AtomicU64,
    what: AtomicU64,
    a: AtomicU64,
    b: AtomicU64,
    c: AtomicU64,
}

struct Ring {
    next: AtomicU64,
    slots: Vec<Slot>,
    start: Instant,
}

fn ring() -> &'static Ring {
    static R: OnceLock<Ring> = OnceLock::new();
    R.get_or_init(|| Ring {
        next: AtomicU64::new(0),
        slots: (0..RING)
            .map(|_| Slot { seq: AtomicU64::new(u64::MAX), time: AtomicU64::new(0), what: AtomicU64::new(0), a: AtomicU64::new(0), b: AtomicU64::new(0), c: AtomicU64::new(0) })
            .collect(),
        start: Instant::now(),
    })
}

/// The names of record kinds (a kind is recorded by its index).
static KINDS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

fn kind_index(kind: &'static str) -> u64 {
    let mut k = KINDS.lock().unwrap_or_else(|e| e.into_inner());
    match k.iter().position(|&n| std::ptr::eq(n, kind) || n == kind) {
        Some(i) => i as u64,
        None => {
            k.push(kind);
            (k.len() - 1) as u64
        }
    }
}

/// Records an event of category `c` (call behind [`on`]): `kind` a static name, three words.
pub fn record(c: Cat, kind: &'static str, a: u64, b: u64, cw: u64) {
    let r = ring();
    let n = r.next.fetch_add(1, Relaxed);
    let s = &r.slots[n as usize & (RING - 1)];
    s.seq.store(u64::MAX, Relaxed);
    s.time.store(r.start.elapsed().as_nanos() as u64, Relaxed);
    s.what.store(kind_index(kind) << 8 | c as u64, Relaxed);
    s.a.store(a, Relaxed);
    s.b.store(b, Relaxed);
    s.c.store(cw, Relaxed);
    s.seq.store(n, std::sync::atomic::Ordering::Release);
}

/// Long texts of violations (the ring keeps words): the first ones in full.
static VIOLATIONS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static FIRST: AtomicBool = AtomicBool::new(false);
type Hook = Box<dyn Fn(&str) + Send + Sync>;
static HOOKS: Mutex<Vec<Hook>> = Mutex::new(Vec::new());

/// Runs `hook` with the first violation's text when it happens (once per run).
pub fn on_first_violation(hook: impl Fn(&str) + Send + Sync + 'static) {
    HOOKS.lock().unwrap_or_else(|e| e.into_inner()).push(Box::new(hook));
}

/// An invariant broken: recorded always; its text kept (the first 256); the first of the run
/// fires the hooks and dumps the ring (when `XUMA_DEBUG_DIR` is set).
pub fn violation(kind: &str, detail: &str) {
    let n = {
        let mut v = VIOLATIONS.lock().unwrap_or_else(|e| e.into_inner());
        if v.len() < 256 {
            v.push(format!("{kind}: {detail}"));
        }
        v.len() as u64
    };
    record(Cat::Violation, "violation", n, 0, 0);
    if !FIRST.swap(true, Relaxed) {
        let text = format!("{kind}: {detail}");
        for h in HOOKS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            h(&text);
        }
        if let Some(dir) = dir() {
            let _ = dump_ring(&dir, "first-violation");
        }
    }
}

/// The diagnostics directory (`XUMA_DEBUG_DIR`), if set.
pub fn dir() -> Option<std::path::PathBuf> {
    std::env::var_os("XUMA_DEBUG_DIR").map(std::path::PathBuf::from)
}

/// Writes the ring (oldest first) and the violations' texts to `dir/ring-<reason>-<n>.txt`.
pub fn dump_ring(dir: &std::path::Path, reason: &str) -> std::io::Result<std::path::PathBuf> {
    use std::io::Write;
    static DUMPS: AtomicU64 = AtomicU64::new(0);
    let _ = std::fs::create_dir_all(dir);
    let path = dir.join(format!("ring-{reason}-{}.txt", DUMPS.fetch_add(1, Relaxed)));
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
    let r = ring();
    let end = r.next.load(Relaxed);
    let first = end.saturating_sub(RING as u64);
    let kinds = KINDS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    writeln!(f, "xuma-debug ring, {reason}: records {first}..{end}")?;
    for n in first..end {
        let s = &r.slots[n as usize & (RING - 1)];
        if s.seq.load(std::sync::atomic::Ordering::Acquire) != n {
            continue;
        }
        let what = s.what.load(Relaxed);
        let cat = Cat::ALL.get((what & 0xff) as usize).map_or("?", |c| c.name());
        let kind = kinds.get((what >> 8) as usize).copied().unwrap_or("?");
        let t = s.time.load(Relaxed);
        writeln!(f, "{n} {:.6} {cat} {kind} {:#x} {:#x} {:#x}", t as f64 / 1e9, s.a.load(Relaxed), s.b.load(Relaxed), s.c.load(Relaxed))?;
    }
    writeln!(f, "violations:")?;
    for v in VIOLATIONS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        writeln!(f, "  {v}")?;
    }
    Ok(path)
}

/// Dumps the ring when the process panics (with `XUMA_DEBUG_DIR`), then runs the panic hook
/// that was there.
pub fn install_panic_hook() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if let Some(d) = dir() {
                let _ = dump_ring(&d, "panic");
            }
            prev(info);
        }));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_reach_the_ring_and_the_first_violation_fires_once() {
        enable(Cat::Exec, true);
        assert!(on(Cat::Exec));
        record(Cat::Exec, "execute", 1, 2, 3);
        static FIRED: AtomicU64 = AtomicU64::new(0);
        on_first_violation(|_| {
            FIRED.fetch_add(1, Relaxed);
        });
        violation("test", "one");
        violation("test", "two");
        assert_eq!(FIRED.load(Relaxed), 1);
        let d = std::env::temp_dir().join("xuma-debug-test");
        let p = dump_ring(&d, "test").unwrap();
        let text = std::fs::read_to_string(p).unwrap();
        assert!(text.contains("exec execute 0x1 0x2 0x3"), "{text}");
        assert!(text.contains("test: one"));
        enable(Cat::Exec, false);
        assert!(!on(Cat::Exec));
    }
}
