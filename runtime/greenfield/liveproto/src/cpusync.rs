//! Synchronisation on CPU access (docs/xuma/cpu-access-sync.md; contracts C1, C3, C8.7): the
//! answer side. A thread of the title that is about to store into title memory a GPU-written
//! texture copy is made from sends a `vicrec::event::SYNC` event and waits here. The renderer
//! handles the event at its position of the stream, after every submission the title made before
//! it: the copies there that are ahead of their title memory are written back into it
//! (`VulkanBackend::sync_cpu_access`, texback.rs), and the token is answered with the timeline value
//! of the submission that holds the write-backs. The waiting thread then waits for that value:
//! when it returns, title memory holds what the GPU wrote, and the store lands over it as it does
//! on the console. A dependency, not a delay: nothing here is timed.

use ash::vk;
use std::collections::BTreeMap;
use std::sync::{Condvar, Mutex, OnceLock};

struct State {
    /// Answered tokens: the timeline value to wait for (0: nothing was written back).
    done: BTreeMap<u64, u64>,
    /// The renderer stopped: nothing will be answered any more.
    stopped: bool,
}

static STATE: Mutex<State> = Mutex::new(State { done: BTreeMap::new(), stopped: false });
static ANSWERED: Condvar = Condvar::new();
static TIMELINE: OnceLock<(ash::Device, vk::Semaphore)> = OnceLock::new();

/// What a `SYNC` event says (PLAN.md "C8 CPU-store coherence", step 5: the one pre-write entry of
/// the PE side, xuma-gpu-vk watch/prewrite.rs).
pub mod what {
    /// A store of the title's is about to land through a guard (a write fault): the copies made
    /// from the pages are written back and stay open to the CPU until the guards report the
    /// store by page. Answered.
    pub const STORE: u64 = 0;
    /// A writer that reports its own bytes (a kernel read, DirectStorage, a write of the
    /// runtime's) is about to write: the copies are written back and stay open to the CPU until
    /// that writer has published its bytes ([`PUBLISHED`] with the same token). Answered.
    pub const WRITE: u64 = 1;
    /// The writer of `token` reported its bytes: its copies are no longer open on its account.
    /// Not answered (nobody waits).
    pub const PUBLISHED: u64 = 2;
    /// A read of the title's faulted on a page armed for reads (the copies over it are ahead of
    /// it, docs/xuma/audit/memory.md M18): the copies are written back; nothing is opened.
    /// Answered.
    pub const READ: u64 = 3;
}

/// A `SYNC` event's request.
#[derive(Debug, PartialEq, Eq)]
pub struct Request {
    pub token: u64,
    /// One of [`what`].
    pub what: u64,
    /// The physical pages about to be written, by their ledger numbers, with the bytes of each
    /// the write touches (C8 step 3: a write is a write of the page; the copies it concerns are
    /// those made from the page through any address).
    pub pages: Vec<umem::pagesync::Owed>,
}

/// The payload of a `SYNC` event: token, what, then (page number, offset << 32 | length) pairs.
/// `None`: not this layout (a 24-byte payload is the layout of before 2026-12-07, address,
/// length, token, which nothing sends any more).
pub fn parse(p: &[u8]) -> Option<Request> {
    if p.len() < 16 || p.len() % 16 != 0 {
        return None;
    }
    let w = |i: usize| u64::from_le_bytes(p[i * 8..i * 8 + 8].try_into().unwrap());
    let pages = (1..p.len() / 16).map(|k| umem::pagesync::Owed { number: w(2 * k), offset: (w(2 * k + 1) >> 32) as u32, len: w(2 * k + 1) as u32 }).collect();
    Some(Request { token: w(0), what: w(1), pages })
}

/// The payload [`parse`] reads.
pub fn payload(token: u64, what: u64, pages: &[umem::pagesync::Owed]) -> Vec<u8> {
    let mut p = Vec::with_capacity(16 + 16 * pages.len());
    p.extend_from_slice(&token.to_le_bytes());
    p.extend_from_slice(&what.to_le_bytes());
    for o in pages {
        p.extend_from_slice(&o.number.to_le_bytes());
        p.extend_from_slice(&(u64::from(o.offset) << 32 | u64::from(o.len)).to_le_bytes());
    }
    p
}

/// The renderer's device and timeline, for the waiting threads.
pub fn set_timeline(dev: ash::Device, timeline: vk::Semaphore) {
    let _ = TIMELINE.set((dev, timeline));
}

/// The renderer handled the request of `token`: the write-backs are in the submission of timeline
/// value `serial` (0: none was needed).
pub fn done(token: u64, serial: u64) {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).done.insert(token, serial);
    ANSWERED.notify_all();
}

/// The renderer stopped (device lost, the title ended): every waiting thread goes on, now and
/// from now on.
pub fn stop() {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).stopped = true;
    ANSWERED.notify_all();
}

/// Waits until the request of `token` is answered and the GPU has run its write-backs. False: the
/// renderer stopped, or the wait on the timeline failed (device lost).
pub fn wait(token: u64) -> bool {
    let serial = {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(serial) = s.done.remove(&token) {
                break serial;
            }
            if s.stopped {
                return false;
            }
            s = ANSWERED.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    };
    if serial == 0 {
        return true;
    }
    let Some((dev, timeline)) = TIMELINE.get() else { return false };
    // In bounded steps: a stop (the renderer's, or the process ending) ends the wait too.
    loop {
        // SAFETY: the renderer's device and timeline semaphore, alive for the process.
        match unsafe { dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(std::slice::from_ref(timeline)).values(&[serial]), 100_000_000) } {
            Ok(()) => return true,
            Err(vk::Result::TIMEOUT) if !STATE.lock().unwrap_or_else(|e| e.into_inner()).stopped => continue,
            Err(_) => return false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_is_answered_once_and_a_stop_releases_the_rest() {
        let pages = [umem::pagesync::Owed { number: 0x10_0010, offset: 0x100, len: 0x40 }, umem::pagesync::Owed { number: 0x10_0020, offset: 0, len: 1 << 16 }];
        assert_eq!(parse(&payload(3, what::WRITE, &pages)), Some(Request { token: 3, what: what::WRITE, pages: pages.to_vec() }));
        assert_eq!(parse(&payload(4, what::PUBLISHED, &[])), Some(Request { token: 4, what: what::PUBLISHED, pages: vec![] }));
        // The layout of before (address, length, token) is not read as a request.
        assert_eq!(parse(&[0; 24]), None);
        assert_eq!(parse(&[0; 15]), None);
        // Nothing to wait for on the GPU: answered with 0.
        let t = std::thread::spawn(|| wait(0xffff_0001));
        done(0xffff_0001, 0);
        assert!(t.join().unwrap());
        // (No test stops the process's state: other tests of this binary may wait on it.)
    }
}
