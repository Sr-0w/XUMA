//! `XUMA_C8_TRACE=<file>` (diagnostic, closure C8 store class; owner: closure.md "C8 open item";
//! removal: when the class has no error in a run): every write the guards see, end to end, so a
//! store that reaches a GPU-written copy unsynchronised can be followed link by link: which path
//! noted it (a fault, our own copy's fault, a block opened again after a remap, a kernel write, a
//! store made beside), the instruction, the thread, the address, the title's stream position,
//! the guard and synchronisation marks of the block then, and what the synchronisation did.
//!
//! The fault handler records into a fixed ring (no allocation, no lock); the thread `xuma-c8trace`
//! writes the ring to the file. Off (no switch): one relaxed load per write fault.

use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Where a write was seen.
#[derive(Clone, Copy)]
#[repr(u64)]
pub(crate) enum Path {
    /// A title store faulted in a guarded block.
    Fault = 1,
    /// A fault of our own copy (`safecopy`): no synchronisation on that path.
    OursFault = 2,
    /// A block guarded for vkback opened again after a remapping cleared its note (`live_reopen`).
    Reopen = 3,
    /// A kernel write (a file read) opens the blocks (`writing`, `kernel_writing`).
    Kernel = 4,
    /// A store made beside the block (`titlewrite`), after the fault.
    Beside = 5,
}

/// Block state bits: the block is guarded; the page it shows carries the ledger's written mark
/// (a GPU-written copy is made from it), its early mark (an Execute the renderer has not
/// reached writes it), and is shown at more than one address (`umem::pagesync`, C8 step 3).
pub(crate) const PROTECTED: u64 = 1;
pub(crate) const SYNCED: u64 = 2;
pub(crate) const EARLY: u64 = 4;
pub(crate) const COVER: u64 = 8;
/// What the synchronisation did: none asked, made, refused (runtime thread or inside one), no renderer.
pub(crate) const SYNC_NONE: u64 = 0;
pub(crate) const SYNC_MADE: u64 = 1;
pub(crate) const SYNC_REFUSED: u64 = 2;

const N: usize = 1 << 16;
const W: usize = 8;
static RING: [[AtomicU64; W]; N] = [const { [const { AtomicU64::new(0) }; W] }; N];
static HEAD: AtomicU64 = AtomicU64::new(0);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_C8_TRACE").is_ok_and(|v| !v.is_empty()))
}

/// The block's state bits for a note ([`super::live::block_state`]), only while the trace is on:
/// off, 0 with no lock taken. Every write fault and every write of ours asked for them, and they
/// take the ledger's lock (umem pagesync): vk399, the title threads waited 250-300 ms per window
/// for that lock at the fault, for a trace that was off.
pub(crate) fn block_state(block: usize) -> u64 {
    if on() { super::live::block_state(block) } else { 0 }
}

/// Starts the writer thread (with the switch); called where the guards are installed.
pub(crate) fn start() {
    if !on() {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let Ok(path) = std::env::var("XUMA_C8_TRACE") else { return };
        let _ = std::thread::Builder::new().name("xuma-c8trace".into()).spawn(move || writer(&path));
    });
}

/// One write seen on `path` at `at` (`rip`: the instruction, 0 if none), the block's state bits and
/// what the synchronisation did.
pub(crate) fn note(path: Path, at: usize, rip: usize, state: u64, sync: u64) {
    if !on() {
        return;
    }
    let i = HEAD.fetch_add(1, Relaxed);
    let e = &RING[(i as usize) % N];
    // SAFETY: a plain query of the calling thread's id.
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64;
    let vals = [i + 1, path as u64, at as u64, rip as u64, tid, crate::record::stream_position(), state, sync];
    for (k, v) in vals.into_iter().enumerate().skip(1) {
        e[k].store(v, Relaxed);
    }
    // The sequence last: the writer takes the entry once it shows its own number.
    e[0].store(vals[0], std::sync::atomic::Ordering::Release);
}

fn writer(path: &str) {
    let Ok(f) = std::fs::File::create(path) else { return };
    let mut f = std::io::BufWriter::new(f);
    let _ = writeln!(f, "# seq path at rip tid stream state(1 protected 2 synced 4 early 8 cover) sync(0 none 1 made 2 refused)");
    let mut next = 0u64;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let head = HEAD.load(std::sync::atomic::Ordering::Acquire);
        if head > next + N as u64 {
            let _ = writeln!(f, "# lost {} entries", head - next - N as u64);
            next = head - N as u64;
        }
        while next < head {
            let e = &RING[(next as usize) % N];
            if e[0].load(std::sync::atomic::Ordering::Acquire) != next + 1 {
                break;
            }
            let v: Vec<u64> = e.iter().map(|x| x.load(Relaxed)).collect();
            let _ = writeln!(f, "{} {} {:#x} {:#x} {} {} {} {}", v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
            next += 1;
        }
        let _ = f.flush();
    }
}
