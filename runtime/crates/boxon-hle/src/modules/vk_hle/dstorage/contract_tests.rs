//! T8, the streaming contract (docs/xuma/CONTRACTS.md C0 and C3; memory-architecture-study.md
//! 2.4, 4.5 and the test table of 6.1): synthetic, title-independent checks of what a title may
//! rely on from DirectStorage. They go through the objects' own method tables, as the title does,
//! and run on the real workers.
//! - a status observed complete means every byte of the requests before it is in memory;
//! - overlapping requests of one queue land in enqueue order;
//! - a status entry is not reused while it is pending;
//! - a request whose data is shorter than its destination is never silent.
//! The second and third are expected to fail before stage M3 of the memory redesign; the fourth
//! states a contract the console's behaviour still has to confirm (memory-ledger.md section 1).
//!
//! Rule-32 kinds the last two accept as "said aloud" (`crate::loud::count`): the fix uses these texts.

use std::time::{Duration, Instant};

use super::*;
use crate::modules::xgameruntime::method;

/// A status entry enqueued again while its earlier use is still pending (study 4.5: refused).
const STATUS_REUSED: &str = "dstorage: a status entry enqueued again while pending";
/// A request that wrote fewer bytes than its destination holds.
const SHORT_OUTPUT: &str = "dstorage: a request wrote fewer bytes than its destination";

fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
    // SAFETY: every object here starts with the runtime header.
    method(unsafe { &*object.cast::<Object>() }, slot)
}

fn factory() -> *mut c_void {
    let mut factory = std::ptr::null_mut();
    assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
    factory
}

fn status_array(capacity: u32) -> *mut c_void {
    let create: extern "system" fn(*mut c_void, u32, *const c_char, *const Guid, Out) -> HRESULT = call(factory(), 0x28);
    let mut array = std::ptr::null_mut();
    assert_eq!(create(factory(), capacity, c"contract".as_ptr(), std::ptr::null(), &mut array), S_OK);
    array
}

/// A queue of memory sources (source type 1).
fn memory_queue() -> *mut c_void {
    let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT = call(factory(), 0x50);
    let desc = QueueDesc { source_type: 1, capacity: 0x80, priority: 0, name: c"contract".as_ptr(), unknown: 1 };
    let mut queue = std::ptr::null_mut();
    assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
    queue
}

/// A request reading `source` (in memory; zlib data with `ZLIB`) into `destination`.
fn memory_request(options: u64, destination: &mut [u8], source: &[u8]) -> Request {
    Request {
        options: options | MEMORY_SOURCE,
        destination: destination.as_mut_ptr().cast(),
        page_offset: 0,
        destination_size: destination.len() as u32,
        source: source.as_ptr().cast(),
        offset: 0,
        source_size: source.len() as u32,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    }
}

fn enqueue(queue: *mut c_void, request: &Request) {
    let f: extern "system" fn(*mut c_void, *const Request) = call(queue, 0x18);
    f(queue, request);
}

fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
    let f: extern "system" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
    f(queue, array, index);
}

fn submit_queue(queue: *mut c_void) {
    let f: extern "system" fn(*mut c_void) = call(queue, 0x30);
    f(queue);
}

/// Ends the queue; returns once the reads already running have finished.
fn close_queue(queue: *mut c_void) {
    let f: extern "system" fn(*mut c_void) = call(queue, 0x40);
    f(queue);
}

fn result(array: *mut c_void, index: u32) -> HRESULT {
    let f: extern "system" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
    f(array, index)
}

/// Polls `is_complete` without sleeping (the observation is as early as it can be), then returns
/// the entry's result.
fn observe(array: *mut c_void, index: u32) -> HRESULT {
    let done: extern "system" fn(*mut c_void, u32) -> bool = call(array, 0x18);
    let start = Instant::now();
    while !done(array, index) {
        assert!(start.elapsed() < Duration::from_secs(30), "never completed");
        std::hint::spin_loop();
    }
    result(array, index)
}

/// Waits (up to 30 s) until the `want.len()` bytes at `buffer` equal `want`: a request still
/// running when a test has made its observation finishes before its buffers go. Through a raw
/// pointer read again each time: the workers write the bytes meanwhile.
fn settle(buffer: *const u8, want: &[u8]) {
    let start = Instant::now();
    loop {
        // SAFETY: the caller's buffer of `want.len()` bytes; only equality at the end matters.
        let now = unsafe { std::slice::from_raw_parts(std::hint::black_box(buffer), want.len()) };
        if now == want || start.elapsed() > Duration::from_secs(30) {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Bytes of six random bits each (xorshift): zlib packs them with Huffman codes alone, so inflating
/// them is symbol by symbol and takes the time their size says.
fn noise(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8 & 0x3f
        })
        .collect()
}

fn compress_zlib(plain: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
    let (packed, rc) = zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(1));
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    packed.to_vec()
}

/// Index of the first byte where `got` is not `want`.
fn first_difference(got: &[u8], want: &[u8]) -> Option<usize> {
    got.iter().zip(want).position(|(a, b)| a != b)
}

/// T8.1 (C3 "DirectStorage writes land in the page itself before the request's status is
/// signalled"; study 2.4 "the copy is not atomic for the title"): the instant a status entry is
/// seen complete, every byte of every request enqueued before it is in its destination. Three
/// requests a round (raw, a large and a small zlib stream), polled without a pause.
#[test]
fn t8_a_status_observed_means_the_bytes_are_there() {
    let plain = [noise(64 << 10, 1), noise(2 << 20, 2), noise(200_000, 3)];
    let packed = [compress_zlib(&plain[1]), compress_zlib(&plain[2])];
    let (queue, array) = (memory_queue(), status_array(8));
    let mut out = [vec![0u8; plain[0].len()], vec![0u8; plain[1].len()], vec![0u8; plain[2].len()]];
    let mut late = Vec::new();
    for round in 0..48u32 {
        for o in out.iter_mut() {
            o.fill(0);
        }
        let [raw, big, small] = out.each_mut();
        enqueue(queue, &memory_request(0, raw, &plain[0]));
        enqueue(queue, &memory_request(ZLIB, big, &packed[0]));
        enqueue(queue, &memory_request(ZLIB, small, &packed[1]));
        let entry = round % 8;
        enqueue_status(queue, array, entry);
        assert_eq!(result(array, entry), E_PENDING, "pending until submitted and done");
        submit_queue(queue);
        let hr = observe(array, entry);
        // Looked at before anything else: what the title would read on seeing the entry complete.
        let missing: Vec<String> = (0..3).filter_map(|i| first_difference(&out[i], &plain[i]).map(|at| format!("request {i} at byte {at:#x} of {:#x}", plain[i].len()))).collect();
        assert_eq!(hr, S_OK);
        if !missing.is_empty() {
            late.push(format!("round {round}: {}", missing.join(", ")));
            for i in 0..3 {
                settle(out[i].as_ptr(), &plain[i]);
            }
        }
    }
    close_queue(queue);
    assert!(late.is_empty(), "T8.1 (C3, study 2.4): a status was complete before its requests' bytes were in memory, {} times: {:?}", late.len(), &late[..late.len().min(4)]);
}

/// T8.2 (C0 "leases", study 2.4 "no landing order between overlapping requests", 4.5 "overlapping
/// in-flight destinations run in submit order"): two requests of one queue write the same
/// destination; the first is slow (a large zlib stream), the second fast (a small raw copy).
/// Whatever the workers do, the destination must end as if they had run in enqueue order: the
/// second request's bytes at the start, the first's after them.
/// Expected to fail before M3: the workers run both at once and the older, slower one lands last.
#[test]
#[ignore = "M3 (leases, DS order): expected to fail on today's code; run with --ignored"]
fn t8_overlapping_requests_land_in_enqueue_order() {
    let first = noise(8 << 20, 11);
    let first_packed = compress_zlib(&first);
    let second = noise(64 << 10, 12);
    let (queue, array) = (memory_queue(), status_array(1));
    let mut destination = vec![0u8; first.len()];
    let mut wrong = Vec::new();
    for round in 0..8 {
        destination.fill(0);
        let whole = memory_request(ZLIB, &mut destination, &first_packed);
        let start = memory_request(0, &mut destination[..second.len()], &second);
        enqueue(queue, &whole);
        enqueue(queue, &start);
        enqueue_status(queue, array, 0);
        submit_queue(queue);
        assert_eq!(observe(array, 0), S_OK);
        if let Some(at) = first_difference(&destination[..second.len()], &second) {
            let older = destination[..second.len()] == first[..second.len()];
            wrong.push(format!("round {round}: byte {at:#x} is not the later request's{}", if older { " (the whole range holds the earlier request's bytes: it landed last)" } else { "" }));
        }
        assert_eq!(first_difference(&destination[second.len()..], &first[second.len()..]), None, "the part only the first request writes");
    }
    close_queue(queue);
    assert!(wrong.is_empty(), "T8.2 (C0 leases, study 2.4): overlapping requests of one queue did not land in enqueue order in {} of 8 rounds: {:?}", wrong.len(), &wrong[..wrong.len().min(3)]);
}

/// T8.3 (study 2.4 "status entry reuse: two statuses in flight on one entry let the first flush
/// report the second complete", 4.5 "a status entry refuses a second enqueue while pending"):
/// a fast request, a status on entry 0, a slow request, a status on entry 0 again, one submit.
/// The title waits on entry 0 for its second batch. When it sees the entry complete, either the
/// slow request's bytes are there (the entry stayed pending for its last use), or the second
/// enqueue was refused aloud (rule-32 kind [`STATUS_REUSED`]).
/// Expected to fail before M3: the first status's flush completes the entry.
#[test]
#[ignore = "M3 (DS status entries): expected to fail on today's code; run with --ignored"]
fn t8_a_status_entry_is_not_reused_while_pending() {
    let fast = noise(4096, 21);
    let slow = noise(8 << 20, 22);
    let slow_packed = compress_zlib(&slow);
    let (queue, array) = (memory_queue(), status_array(1));
    let (mut fast_out, mut slow_out) = (vec![0u8; fast.len()], vec![0u8; slow.len()]);
    let said_before = crate::loud::count(STATUS_REUSED);
    enqueue(queue, &memory_request(0, &mut fast_out, &fast));
    enqueue_status(queue, array, 0);
    enqueue(queue, &memory_request(ZLIB, &mut slow_out, &slow_packed));
    enqueue_status(queue, array, 0);
    submit_queue(queue);
    let hr = observe(array, 0);
    let missing = first_difference(&slow_out, &slow);
    let refused = crate::loud::count(STATUS_REUSED) > said_before;
    settle(slow_out.as_ptr(), &slow);
    close_queue(queue);
    assert_eq!(hr, S_OK);
    assert_eq!(fast_out, fast);
    assert!(missing.is_none() || refused, "T8.3 (study 2.4, 4.5): status entry 0, enqueued twice while pending, read complete while the request before its second use was still being written (first missing byte {:#x} of {:#x}), and the reuse was not refused", missing.unwrap_or(0), slow.len());
}

/// T8.4 (study 2.4 "short output leaves stale tail bytes with no state change"; AGENTS.md rule 8
/// "never hide an error"): a request whose data ends before its destination does. Either its
/// status is a failure, or the bytes it did not write are counted as a rule-32 error
/// ([`SHORT_OUTPUT`]); a success that leaves the destination's old bytes in the tail without a
/// word is the silent case. Two shapes: a zlib stream that inflates to less than the destination,
/// and a raw source smaller than the destination.
/// What the console does with such a request is still to be verified (memory-ledger.md section 1);
/// this test states XUMA's side of it: never silent.
#[test]
#[ignore = "M3 (rule-32 short output): expected to fail on today's code; run with --ignored"]
fn t8_short_output_is_never_silent() {
    let short = noise(1000, 31);
    let packed = compress_zlib(&short);
    let (queue, array) = (memory_queue(), status_array(2));
    let mut silent = Vec::new();
    for (entry, (options, source)) in [(ZLIB, &packed), (0, &short)].into_iter().enumerate() {
        let mut out = vec![0xEEu8; 4096];
        let said_before = crate::loud::count(SHORT_OUTPUT);
        enqueue(queue, &memory_request(options, &mut out, source));
        enqueue_status(queue, array, entry as u32);
        submit_queue(queue);
        let hr = observe(array, entry as u32);
        let said = crate::loud::count(SHORT_OUTPUT) > said_before;
        let stale = out[short.len()..].iter().filter(|&&b| b == 0xEE).count();
        if hr == S_OK {
            assert_eq!(out[..short.len()], short[..], "the bytes the request has are written");
        }
        if hr == S_OK && stale > 0 && !said {
            silent.push(format!("{}: success, {stale} of {} tail bytes left as they were, nothing counted", if options & ZLIB != 0 { "zlib stream shorter than its destination" } else { "raw source smaller than its destination" }, out.len() - short.len()));
        }
    }
    close_queue(queue);
    assert!(silent.is_empty(), "T8.4 (study 2.4): short output passed silently: {silent:?}");
}
