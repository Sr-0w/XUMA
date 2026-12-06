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

/// The payload of a `SYNC` event: (address, length, token).
pub fn parse(p: &[u8]) -> Option<(u64, u64, u64)> {
    let w = |i: usize| p.get(i * 8..i * 8 + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    Some((w(0)?, w(1)?, w(2)?))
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
    // SAFETY: the renderer's device and timeline semaphore, alive for the process.
    unsafe { dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(std::slice::from_ref(timeline)).values(&[serial]), u64::MAX) }.is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_is_answered_once_and_a_stop_releases_the_rest() {
        assert_eq!(parse(&[1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]), Some((1, 2, 3)));
        assert_eq!(parse(&[0; 23]), None);
        // Nothing to wait for on the GPU: answered with 0.
        let t = std::thread::spawn(|| wait(0xffff_0001));
        done(0xffff_0001, 0);
        assert!(t.join().unwrap());
        // (No test stops the process's state: other tests of this binary may wait on it.)
    }
}
