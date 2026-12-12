//! The process's end releases every wait a call can be in inside the bridge (its own test binary:
//! the stops it raises are the process's).

/// A title thread waiting for a CPU-sync answer the renderer never gives (it is far behind, or
/// gone) comes back once the process is ending, instead of holding the exit (xr81: exit 139).
#[test]
fn the_end_releases_a_cpu_sync_waiter() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let answered = xuma_liveproto::cpusync::wait(0x7777_0001);
        tx.send(answered).ok();
    });
    // The waiter is in its wait (nothing answers it).
    assert!(rx.recv_timeout(std::time::Duration::from_millis(200)).is_err(), "nothing answered: still waiting");
    vkback_bridge::ending();
    let answered = rx.recv_timeout(std::time::Duration::from_secs(1)).expect("the waiter came back within a second of the end");
    assert!(!answered, "released, not answered");
    // And a remap waiter, from now on, does not wait.
    assert!(xuma_liveproto::maporder::is_done(u64::MAX));
}
