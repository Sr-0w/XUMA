//! Memory contract tests, second part (docs/xuma/memory-architecture-study.md section 6.1,
//! CONTRACTS.md C0; the first part, T1-T3 and T7, is tests/contracts.rs): T4 (submit race),
//! T9 (concurrent reader during a transition), T10 (failure paths), T11 (books against the OS)
//! and the umem part of T12 (watch).
//! Synthetic and title-independent. They need the GPU: never run them while a game run is in
//! progress. Several are expected to fail on the code before the memory redesign M1-M2; a
//! failure message names the contract and the study section.
mod common;
use ash::vk;
use common::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use umem::*;

const PAGE: u64 = 64 * KIB;
const PG: usize = PAGE as usize;

fn wait_timeline(d: &ash::Device, sem: vk::Semaphore, value: u64, what: &str) {
    unsafe { d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[sem]).values(&[value]), 60_000_000_000) }.unwrap_or_else(|e| panic!("{what}: {e}"));
}

// ---------------------------------------------------------------------------------------------
// T4: submit race
// ---------------------------------------------------------------------------------------------

/// T4, deterministic form (C0 "for the GPU between the submissions that hold events before and
/// after it"; study 2.3 path 2). `Memory::queue_submit` is `bind_wait()`, `vkQueueSubmit`, then
/// `reader_submitted(v)`. This test runs those three steps itself, with the title's remap placed
/// where a hook inside `queue_submit` would place it: after `vkQueueSubmit` returned and before the
/// value is published. The submission is held on the GPU by a gate, so it is still pending when
/// the remap's bind batch is prepared. The batch must not run before the submission completed
/// (it was submitted first and did not wait for the batch), and the write must land in the page
/// the address showed when it was submitted.
/// Expected to fail before M2: the batch reads `reader_submitted` = v-1 and waits for nothing.
/// With the hook proposed in the report this runs on the real `queue_submit`.
#[test]
fn t4_remap_inside_the_submit_window() {
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        panic!("T4: no host alias");
    }
    // As in the game (vkback-bridge): sparse binds go out on umem's sender thread.
    h.mem.start_bind_sender();
    let d = h.mem.device().clone();
    let (win, _) = h.mem.title_window().expect("T4: a sparse title window");
    let (reader, gate) = (timeline_semaphore(&d, 0), timeline_semaphore(&d, 0));
    h.mem.set_reader_timeline(reader);
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    let canon = w + 32 * MIB as usize;
    h.mem.pool_view(pool, 0, 2 * PAGE, canon).unwrap();
    let a = w;
    h.mem.pool_view(pool, 0, PAGE, a).unwrap(); // A shows P
    unsafe {
        wr(canon, 0x1111_1111);
        wr(canon + PG, 0x2222_2222);
    }
    assert!(h.mem.wait_binds(5_000_000_000));
    h.mem.reader_reserve(1);
    let cb = h.record(|d, cb| unsafe { d.cmd_fill_buffer(cb, win, a as u64, 4, 0x4444_4444) });
    let (ran_early, p, q) = unsafe {
        // queue_submit's steps: its bind wait and the publication of its reader value (one step,
        // `submit_wait`), then vkQueueSubmit (held by the gate).
        let bw = h.mem.submit_wait(Some((reader, 1)));
        let (mut ws, mut wv) = (vec![gate], vec![1u64]);
        if let Some((s, v)) = bw {
            ws.push(s);
            wv.push(v);
        }
        let st = vec![vk::PipelineStageFlags::ALL_COMMANDS; ws.len()];
        let (ss, sv) = ([reader], [1u64]);
        let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
        let cbs = [cb];
        d.queue_submit(h.queue, &[vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&st).signal_semaphores(&ss).push_next(&mut tsi)], vk::Fence::null()).unwrap();
        // The hook point: another title thread remaps A to Q now.
        h.mem.pool_view(pool, PAGE, PAGE, a).unwrap();
        let (bt, bv) = h.mem.bind_wait().expect("T4: the remap queued a bind");
        std::thread::sleep(std::time::Duration::from_millis(100));
        let ran_early = d.get_semaphore_counter_value(bt).unwrap() >= bv;
        d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate).value(1)).unwrap();
        wait_timeline(&d, reader, 1, "T4: the submission completed");
        assert!(h.mem.wait_binds(10_000_000_000));
        d.free_command_buffers(h.pool, &cbs);
        (ran_early, rd(canon), rd(canon + PG))
    };
    h.mem.set_reader_timeline(vk::Semaphore::null());
    h.mem.destroy_pool(pool).unwrap();
    unsafe {
        d.destroy_semaphore(reader, None);
        d.destroy_semaphore(gate, None);
    }
    assert!(!ran_early, "T4 (C0 order, study 2.3 path 2): the rebind of A ran while a submission made before the remap was still pending and had not waited for it: the two are unordered (window between vkQueueSubmit and reader_submitted). Pages after: P {p:#x} Q {q:#x}");
    assert_eq!((p, q), (0x4444_4444, 0x2222_2222), "T4 (C0 order): a write submitted before the remap of A did not land in the page A showed then (P, Q)");
}

/// T4, the race itself on the real `Memory::queue_submit` (C0 order; study 2.3 path 2): one
/// thread submits without waiting, another unviews address A and views another page there, as
/// two title threads would. Each submission writes two words at A with long GPU work between
/// them. Whatever order the two threads take, a submission is wholly before or wholly after each
/// rebind: its two words are in the same page (or both nowhere, when A was unmapped). Two words
/// of one submission in different places mean a rebind ran in the middle of it: the submission
/// and the bind batch were not ordered.
/// The window is one `vkQueueSubmit` call: a pass here does not prove the order (the deterministic
/// form above does), a failure proves its absence. It does not say which cause split a
/// submission: the window of path 2, or a rebind taking effect before work submitted earlier
/// has run (what the T2 probe below measures without any race).
#[test]
#[ignore = "stricter than the console contract: a pure bind of an unmapped address takes effect at once, as the console GPU translates at execution; unbinds and overwrites are ordered after earlier submissions (C0), which t4_remap_inside_the_submit_window checks. E4 measured 0 such title patterns in game (vk144). Run with --ignored to see the mixed cases."]
fn t4_submit_race() {
    const SUBMISSIONS: u64 = 3000;
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        panic!("T4: no host alias");
    }
    // As in the game (vkback-bridge): sparse binds go out on umem's sender thread.
    h.mem.start_bind_sender();
    let d = h.mem.device().clone();
    let (win, _) = h.mem.title_window().expect("T4: a sparse title window");
    let reader = timeline_semaphore(&d, 0);
    h.mem.set_reader_timeline(reader);
    let w = window_low(128 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let canon = w + 32 * MIB as usize;
    h.mem.pool_view(pool, 0, 2 * PAGE, canon).unwrap();
    let scratch = w + 64 * MIB as usize;
    let scratch_len = 16 * MIB;
    h.mem.pool_view(pool, 16 * MIB, scratch_len, scratch).unwrap();
    let a = w;
    h.mem.pool_view(pool, 0, PAGE, a).unwrap();
    unsafe {
        std::ptr::write_bytes(canon as *mut u8, 0, 2 * PG);
    }
    assert!(h.mem.wait_binds(5_000_000_000));
    let stop = AtomicBool::new(false);
    let remaps = AtomicU64::new(0);
    let mut cbs = Vec::new();
    std::thread::scope(|s| {
        let (mem, stop, remaps) = (&h.mem, &stop, &remaps);
        s.spawn(move || {
            let mut n = 0u64;
            while !stop.load(Ordering::Acquire) {
                mem.unview(a, PAGE).unwrap();
                mem.pool_view(pool, (n & 1) * PAGE, PAGE, a).unwrap();
                n += 1;
                std::thread::yield_now();
            }
            // A ends mapped (the last submissions are checked as the others).
            remaps.store(n, Ordering::Release);
        });
        for v in 1..=SUBMISSIONS {
            h.mem.reader_reserve(v);
            let at = a as u64 + v * 16;
            let cb = h.record(|d, cb| unsafe {
                d.cmd_fill_buffer(cb, win, at, 4, v as u32);
                d.cmd_fill_buffer(cb, win, scratch as u64, scratch_len, v as u32);
                d.cmd_fill_buffer(cb, win, scratch as u64, scratch_len, !(v as u32));
                d.cmd_fill_buffer(cb, win, at + 4, 4, v as u32);
            });
            h.mem.queue_submit(h.queue, &[cb], Some((reader, v)), vk::Fence::null()).unwrap();
            cbs.push(cb);
            if v % 8 == 0 {
                wait_timeline(&d, reader, v, "T4: submissions complete");
            }
        }
        stop.store(true, Ordering::Release);
    });
    wait_timeline(&d, reader, SUBMISSIONS, "T4: submissions complete");
    assert!(h.mem.wait_binds(30_000_000_000));
    let (mut in_p, mut in_q, mut nowhere) = (0u64, 0u64, 0u64);
    let mut split = Vec::new();
    for v in 1..=SUBMISSIONS {
        let o = (v * 16) as usize;
        let x = v as u32;
        let got = unsafe { [rd(canon + o) == x, rd(canon + o + 4) == x, rd(canon + PG + o) == x, rd(canon + PG + o + 4) == x] };
        match got {
            [true, true, false, false] => in_p += 1,
            [false, false, true, true] => in_q += 1,
            [false, false, false, false] => nowhere += 1,
            _ => split.push((v, got)),
        }
    }
    println!("  T4: {SUBMISSIONS} submissions against {} remaps: {in_p} in P, {in_q} in Q, {nowhere} while A was unmapped, {} split", remaps.load(Ordering::Acquire), split.len());
    unsafe { d.free_command_buffers(h.pool, &cbs) };
    h.mem.set_reader_timeline(vk::Semaphore::null());
    h.mem.destroy_pool(pool).unwrap();
    unsafe { d.destroy_semaphore(reader, None) };
    assert!(split.is_empty(), "T4 (C0 order, study 2.3 path 2): {} of {SUBMISSIONS} submissions had a rebind of A run in the middle of them (submission, [first word in P, second in P, first in Q, second in Q]): {:?}", split.len(), &split[..split.len().min(8)]);
}

/// A probe for T2 (the gate "rebind order under load", tests/contracts.rs), not a contract test:
/// where does the order between rebinds and submissions break? The same stream as T2 (16 slots
/// remapped at random among 64 pool pages, a GPU fill through the remapped or another slot after
/// each step, 2,000 steps), run in five ways. Every slot is viewed once in ascending order first,
/// so no view lands on the end of a free placeholder (see
/// `t11_a_view_just_below_another_view`). Prints the pages that end with another fill than the
/// stream's order gives, per way; asserts nothing.
/// Measured 2026-12-05 on the RX 7800 XT: 4 to 11 wrong pages of 64 without CPU waits (with or
/// without umem's sender thread), each holding an older fill than expected (its last fill went
/// to the page its slot was remapped to afterwards: the rebind took effect before a fill
/// submitted before it had run); 0 when the CPU waits for each submission before going on; 0 or
/// 1 when the CPU only waits for the bind timeline after each remap.
#[test]
#[ignore = "probe: prints, asserts nothing; run with --ignored --nocapture"]
fn t2_probe_where_the_order_breaks() {
    const SENDER: u32 = 1; // umem's bind sender thread, as in the game
    const WAIT_SUBMISSION: u32 = 2; // the CPU waits for each submission to complete
    const WAIT_BINDS: u32 = 4; // the CPU waits for the bind timeline after each remap
    for round in 0..3 {
        for mode in [0, SENDER, WAIT_SUBMISSION, WAIT_BINDS, WAIT_SUBMISSION | WAIT_BINDS] {
            let h = harness(small_cfg());
            if !h.mem.supports_host_alias() {
                panic!("T2 probe: no host alias");
            }
            if mode & SENDER != 0 {
                h.mem.start_bind_sender();
            }
            let d = h.mem.device().clone();
            let (win, _) = h.mem.title_window().expect("a sparse title window");
            let reader = timeline_semaphore(&d, 0);
            h.mem.set_reader_timeline(reader);
            let w = window_low(256 * MIB);
            let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
            let (pages, slots) = (64u64, 16u64);
            let canon = w + 128 * MIB as usize;
            h.mem.pool_view(pool, 0, pages * PAGE, canon).unwrap();
            for p in 0..pages as usize {
                unsafe { wr(canon + p * PG, 0) };
            }
            let slot_at = |s: u64| w + (s * PAGE) as usize;
            let mut shown: Vec<u64> = (0..slots).collect();
            for s in 0..slots {
                h.mem.pool_view(pool, s * PAGE, PAGE, slot_at(s)).unwrap();
            }
            let mut model = vec![0u32; pages as usize];
            let mut rng = XorShift(0x72);
            let mut cbs = Vec::new();
            for step in 1..=2000u64 {
                let s = rng.below(slots);
                if rng.below(3) == 0 {
                    let p = rng.below(pages);
                    h.mem.pool_view(pool, p * PAGE, PAGE, slot_at(s)).unwrap();
                    shown[s as usize] = p;
                    if mode & WAIT_BINDS != 0 {
                        assert!(h.mem.wait_binds(10_000_000_000));
                    }
                }
                let v = 0x7200_0000 | step as u32;
                h.mem.reader_reserve(step);
                let cb = h.record(|d, cb| unsafe { d.cmd_fill_buffer(cb, win, slot_at(s) as u64, 4, v) });
                h.mem.queue_submit(h.queue, &[cb], Some((reader, step)), vk::Fence::null()).unwrap();
                cbs.push(cb);
                if mode & WAIT_SUBMISSION != 0 {
                    wait_timeline(&d, reader, step, "T2 probe");
                }
                model[shown[s as usize] as usize] = v;
            }
            wait_timeline(&d, reader, 2000, "T2 probe");
            assert!(h.mem.wait_binds(10_000_000_000));
            let wrong: Vec<(usize, u32, u32)> = (0..pages as usize).map(|p| (p, model[p], unsafe { rd(canon + p * PG) })).filter(|x| x.1 != x.2).collect();
            let older = wrong.iter().filter(|x| x.2 < x.1).count();
            println!("  T2 probe round {round}, sender {}, CPU waits each submission {}, CPU waits binds after each remap {}: {} of {pages} pages wrong ({older} hold an older fill than expected) {:x?}", mode & SENDER != 0, mode & WAIT_SUBMISSION != 0, mode & WAIT_BINDS != 0, wrong.len(), &wrong[..wrong.len().min(4)]);
            unsafe { d.free_command_buffers(h.pool, &cbs) };
            h.mem.set_reader_timeline(vk::Semaphore::null());
            h.mem.destroy_pool(pool).unwrap();
            unsafe { d.destroy_semaphore(reader, None) };
        }
    }
}

// ---------------------------------------------------------------------------------------------
// T9: concurrent reader during a transition
// ---------------------------------------------------------------------------------------------

/// What a page of the T9 pool holds at word `k * 1024` (16 words a page).
fn stamp(page: u64, k: usize) -> u32 {
    0x9000_0000 | (page as u32) << 8 | k as u32
}

/// T9 (C0 "transactions touch only the pages they name"; study 1.3, 4.8 "atomic CPU remap: no,
/// the design must never need it"): while one thread unviews and remaps some 64 KiB pages of a
/// range, other threads read the pages beside them. A neighbour is never named by a transition:
/// reading it must never fault and must always give its own page's bytes. A read of a page in
/// transition may fault (the title's own race, as on the console) but, when it succeeds, gives
/// the bytes of one of the pages the transitions put there, never another's.
/// Four shapes: single-page views; pages inside one multi-page view; batched unview+view
/// (`pool_view_cpu_batch`); two-page ranges replaced at once.
#[cfg(windows)]
#[test]
fn t9_concurrent_reader_during_a_transition() {
    const SLOTS: usize = 16;
    const ROUNDS: u64 = 1500;
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        panic!("T9: no host alias");
    }
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    // Every pool page stamped through a fixed view of the whole pool.
    let canon = w + 32 * MIB as usize;
    h.mem.pool_view(pool, 0, 16 * MIB, canon).unwrap();
    for p in 0..256u64 {
        for k in 0..16 {
            unsafe { wr(canon + p as usize * PG + k * 4096, stamp(p, k)) };
        }
    }
    let slot = |i: usize| w + i * PG;
    // Slot i shows pool page i; the transitions bring pages 64..128 and take them away again.
    for i in 0..SLOTS {
        h.mem.pool_view(pool, i as u64 * PAGE, PAGE, slot(i)).unwrap();
    }
    let odd: u64 = (0..SLOTS).filter(|i| i % 2 == 1).fold(0, |m, i| m | 1 << i);
    let pairs: u64 = (0..SLOTS).filter(|i| i % 4 == 1 || i % 4 == 2).fold(0, |m, i| m | 1 << i);
    let watch = faults::watch(w, SLOTS, odd);
    let moving = AtomicU64::new(odd);
    let stop = AtomicBool::new(false);
    let wrong: std::sync::Mutex<Vec<String>> = Default::default();
    let reads = AtomicU64::new(0);
    std::thread::scope(|s| {
        for t in 0..2u64 {
            let (moving, stop, wrong, reads) = (&moving, &stop, &wrong, &reads);
            s.spawn(move || {
                let mut rng = XorShift(0x79_0000 + t);
                let mut n = 0u64;
                while !stop.load(Ordering::Acquire) {
                    let i = rng.below(SLOTS as u64) as usize;
                    let k = rng.below(16) as usize;
                    // Read before and after: a slot whose class changed around the read is skipped.
                    let before = moving.load(Ordering::Acquire);
                    let got = unsafe { rd(slot(i) + k * 4096) };
                    if moving.load(Ordering::Acquire) != before {
                        continue;
                    }
                    let page = u64::from(got >> 8 & 0xff);
                    let ok = if before >> i & 1 == 1 {
                        got == stamp(page, k) && (page == i as u64 || (64..128).contains(&page))
                    } else {
                        got == stamp(i as u64, k)
                    };
                    if !ok {
                        let mut wv = wrong.lock().unwrap();
                        if wv.len() < 8 {
                            wv.push(format!("slot {i} ({}) word {k}: read {got:#010x}, its page holds {:#010x}", if before >> i & 1 == 1 { "in transition" } else { "stable" }, stamp(i as u64, k)));
                        }
                    }
                    n += 1;
                }
                reads.fetch_add(n, Ordering::Relaxed);
            });
        }
        let mem = &h.mem;
        let mut rng = XorShift(0x79);
        let other = |rng: &mut XorShift| (64 + rng.below(64)) * PAGE;
        // 1. Single-page views.
        for _ in 0..ROUNDS {
            let i = 1 + 2 * rng.below(SLOTS as u64 / 2) as usize;
            match rng.below(3) {
                0 => {
                    mem.unview(slot(i), PAGE).unwrap();
                    mem.pool_view(pool, other(&mut rng), PAGE, slot(i)).unwrap();
                }
                1 => mem.pool_view(pool, other(&mut rng), PAGE, slot(i)).unwrap(),
                _ => mem.pool_view(pool, i as u64 * PAGE, PAGE, slot(i)).unwrap(),
            }
        }
        // 2. The same inside one multi-page view (made while every slot counts as in transition).
        moving.store(u64::MAX, Ordering::Release);
        watch.set_may_fault(u64::MAX);
        mem.unview(slot(0), SLOTS as u64 * PAGE).unwrap();
        mem.pool_view(pool, 0, SLOTS as u64 * PAGE, slot(0)).unwrap();
        watch.set_may_fault(odd);
        moving.store(odd, Ordering::Release);
        for _ in 0..ROUNDS {
            let i = 1 + 2 * rng.below(SLOTS as u64 / 2) as usize;
            match rng.below(3) {
                0 => {
                    mem.unview(slot(i), PAGE).unwrap();
                    mem.pool_view(pool, i as u64 * PAGE, PAGE, slot(i)).unwrap();
                }
                1 => mem.pool_view(pool, other(&mut rng), PAGE, slot(i)).unwrap(),
                _ => mem.pool_view(pool, i as u64 * PAGE, PAGE, slot(i)).unwrap(),
            }
        }
        // 3. Batches: unview and view of several odd slots in one call.
        for _ in 0..ROUNDS / 4 {
            let mut ops = Vec::new();
            let first = rng.below(SLOTS as u64 / 2) as usize;
            for j in 0..3 {
                let i = 1 + 2 * ((first + j) % (SLOTS / 2));
                ops.push((u64::MAX, PAGE, slot(i), None));
                ops.push((if rng.below(2) == 0 { other(&mut rng) } else { i as u64 * PAGE }, PAGE, slot(i), None));
            }
            mem.pool_view_cpu_batch(pool, &ops, false).unwrap();
        }
        for i in (1..SLOTS).step_by(2) {
            mem.pool_view(pool, i as u64 * PAGE, PAGE, slot(i)).unwrap();
        }
        // 4. Two-page ranges (slots 4k+1, 4k+2) replaced by one call; 4k and 4k+3 are the neighbours.
        // (Every slot is mapped and at rest here: the classes change with nothing in transition.)
        moving.store(pairs, Ordering::Release);
        watch.set_may_fault(pairs);
        for _ in 0..ROUNDS {
            let i = 1 + 4 * rng.below(SLOTS as u64 / 4) as usize;
            match rng.below(3) {
                0 => {
                    mem.unview(slot(i), 2 * PAGE).unwrap();
                    mem.pool_view(pool, i as u64 * PAGE, 2 * PAGE, slot(i)).unwrap();
                }
                1 => mem.pool_view(pool, (64 + 2 * rng.below(31)) * PAGE, 2 * PAGE, slot(i)).unwrap(),
                _ => mem.pool_view(pool, i as u64 * PAGE, 2 * PAGE, slot(i)).unwrap(),
            }
        }
        for i in (1..SLOTS).step_by(4) {
            mem.pool_view(pool, i as u64 * PAGE, 2 * PAGE, slot(i)).unwrap();
        }
        stop.store(true, Ordering::Release);
    });
    let (bad, first_bad, allowed) = watch.counts();
    drop(watch);
    let wrong = wrong.into_inner().unwrap();
    println!("  T9: {} reads; faults on pages in transition {allowed}, on stable neighbours {bad}", reads.load(Ordering::Relaxed));
    assert!(h.mem.wait_binds(10_000_000_000));
    h.mem.destroy_pool(pool).unwrap();
    assert_eq!(bad, 0, "T9 (C0, study 1.3): {bad} reads of a stable neighbour faulted while another page was unmapped or remapped (first at {first_bad:#x}, slot {})", first_bad.wrapping_sub(w) / PG);
    assert!(wrong.is_empty(), "T9 (C0, study 1.3): a concurrent reader saw another page's bytes: {wrong:?}");
}

// ---------------------------------------------------------------------------------------------
// T10: failure paths
// ---------------------------------------------------------------------------------------------

/// Two pool pages shown and stamped at `at` and `at + 64 KiB` (pool pages `first`, `first + 1`).
fn show_two(h: &Harness, pool: Pool, first: u64, at: usize) {
    h.mem.pool_view(pool, first * PAGE, 2 * PAGE, at).unwrap();
    unsafe {
        wr(at, 0xA000_0000 | first as u32);
        wr(at + PG, 0xA000_0000 | (first as u32 + 1));
    }
}

/// After a refused or failed call: the books and the OS agree on both pages at `at`, and say so
/// with the cause when they do not.
fn agree_after(h: &Harness, what: &str, at: usize) -> Vec<String> {
    (0..2).filter_map(|i| books_vs_os(&h.mem, at + i * PG).err().map(|e| format!("after {what}: {e}"))).collect()
}

/// T10, calls refused before anything is changed (C0 "a failure aborts the transaction before the
/// books are published"; study 2.1): a view of pool offsets outside the pool, of a range outside
/// a block, of an unknown pool, at an unaligned address, over pages that show something. Each
/// must return an error and leave the old view as it was, in the books and in the OS.
#[test]
fn t10_refused_views_change_nothing() {
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        panic!("T10: no host alias");
    }
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    let a = w + MIB as usize;
    show_two(&h, pool, 3, a);
    let block = h.mem.commit(Kind::GttCached, w + 8 * MIB as usize, 4 * PAGE).unwrap();
    let mut bad = Vec::new();
    let mut refused = |what: &str, r: Result<()>| {
        if r.is_ok() {
            bad.push(format!("{what}: accepted"));
        }
        bad.extend(agree_after(&h, what, a));
        let got = unsafe { (rd(a), rd(a + PG)) };
        if got != (0xA000_0003, 0xA000_0004) {
            bad.push(format!("after {what}: the old view no longer shows its pages ({got:x?})"));
        }
    };
    refused("a pool view past the pool's end", h.mem.pool_view(pool, 16 * MIB - PAGE, 2 * PAGE, a));
    refused("a pool view at an offset beyond the pool", h.mem.pool_view(pool, 64 * MIB, 2 * PAGE, a));
    refused("a pool view at an unaligned pool offset", h.mem.pool_view(pool, 0x1234, 2 * PAGE, a));
    refused("a view of an unknown pool", h.mem.pool_view(Pool(u64::MAX - 1), 0, 2 * PAGE, a));
    refused("a view past its block's end", h.mem.view(&block, 3 * PAGE, 2 * PAGE, a));
    refused("a pool view of zero bytes", h.mem.pool_view(pool, 0, 0, a));
    refused("a pool view at an unaligned address", h.mem.pool_view(pool, 0, PAGE, a + 0x1000));
    refused("a batch whose last view is outside the pool", h.mem.pool_view_cpu_batch(pool, &[(8 * PAGE, PAGE, a, None), (64 * MIB, PAGE, a + PG, None)], false));
    h.mem.decommit(&block).unwrap();
    h.mem.destroy_pool(pool).unwrap();
    assert!(bad.is_empty(), "T10 (C0, study 2.1): {} problems after refused calls:\n  {}", bad.len(), bad.join("\n  "));
}

/// T10, a failure of the OS in the middle of a view (C0 "a failure aborts the transaction before
/// the books name a mapping the OS refused"; study 2.1 "`map_view` unmaps the whole range first; a
/// later `MapViewOfFile3` failure leaves holes while the books name the old mapping"). Injected
/// from outside, without a hook: a view of four pages whose last two lie past the end of the
/// reserved address space, so the third `MapViewOfFile3` has no placeholder to replace
/// (exhausted address space). The first two pages showed other pool pages before. The call must
/// fail, and afterwards the books and the OS must agree on those two pages: both the old pages,
/// or both the new, or both unmapped.
/// Failures that cannot be made from outside and need an injection hook in umem (proposed in the
/// report): `MapViewOfFile3` failing on a range that is reserved, `map_none`'s
/// `UnmapViewOfFile2` failing (its error is discarded), `vkQueueBindSparse` failing (the binds
/// are dropped and the flush number still signalled), a chunk allocation failing in the middle of
/// a multi-chunk pool view.
#[test]
fn t10_a_view_failing_midway_leaves_books_and_os_in_agreement() {
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        panic!("T10: no host alias");
    }
    let len = 4 * MIB;
    let w = window_low(len);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    // The new pages hold other bytes than the old ones.
    let stage = w;
    h.mem.pool_view(pool, 32 * PAGE, 4 * PAGE, stage).unwrap();
    for i in 0..4 {
        unsafe { wr(stage + i * PG, 0xB000_0000 | i as u32) };
    }
    let a = w + len as usize - 2 * PG;
    show_two(&h, pool, 3, a);
    let r = h.mem.pool_view(pool, 32 * PAGE, 4 * PAGE, a);
    let mut bad = agree_after(&h, "a pool view of 4 pages whose last 2 are past the reservation", a);
    if r.is_ok() {
        bad.push("the view past the reservation was accepted".into());
    }
    // The same through the batch call (after putting the old view back if it went).
    let _ = h.mem.unview(a, 2 * PAGE);
    show_two(&h, pool, 3, a);
    let r = h.mem.pool_view_cpu_batch(pool, &[(32 * PAGE, 4 * PAGE, a, None)], false);
    bad.extend(agree_after(&h, "a batch viewing 4 pages whose last 2 are past the reservation", a));
    if r.is_ok() {
        bad.push("the batch past the reservation was accepted".into());
    }
    let _ = h.mem.unview(a, 2 * PAGE);
    h.mem.destroy_pool(pool).unwrap();
    assert!(bad.is_empty(), "T10 (C0, study 2.1): {} problems after a view failed midway:\n  {}", bad.len(), bad.join("\n  "));
}

// ---------------------------------------------------------------------------------------------
// T11: books against the OS
// ---------------------------------------------------------------------------------------------

/// A physical page as the T11 model names it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Ident {
    Pool(u64),
    Block(usize, u64),
}

/// T11 (C0 check "ledger vs OS comparison"; study 2.1 "nothing compares the books with the OS",
/// 3.5 E6): random sequences of view, unview, pool release, commit, block view, decommit and
/// batched views over 32 title pages, against a model that knows which physical page each title
/// page shows. After every step group and at the end, for every title page:
/// - the OS maps it exactly when the model does, and so do umem's lookup and its mappings;
/// - its 64 KiB read through the address are the bytes of the page the books name, read through
///   its chunk's canonical view (`read_backing`);
/// - it holds the stamp the model expects (so the books name the right page, not only a page);
/// - two title pages have the same backing (`backing_of`) and memory (`memory_of`) exactly when
///   the model says they show the same physical page.
#[test]
fn t11_books_against_the_os() {
    const SLOTS: usize = 32;
    const CHUNK_PAGES: u64 = 16;
    const POOL_PAGES: u64 = 128;
    const BLOCKS: usize = 4;
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        panic!("T11: no host alias");
    }
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, POOL_PAGES * PAGE, CHUNK_PAGES * PAGE).unwrap();
    let slot = |i: usize| w + i * PG;
    let home = |b: usize| w + (16 + 4 * b) * MIB as usize;
    let mut shown: Vec<Option<Ident>> = vec![None; SLOTS];
    let mut blocks: Vec<Option<(Block, u64)>> = (0..BLOCKS).map(|_| None).collect();
    let mut stamps: HashMap<Ident, u32> = HashMap::new();
    let mut next_stamp = 0xC000_0000u32;
    let mut rng = XorShift(0x7b);
    let mut counts = [0u32; 8];
    // The calls made so far, for a failure's message (the last ones are printed).
    let mut calls: Vec<String> = Vec::new();
    fn failed(step: u32, e: Error, calls: &[String]) -> ! {
        panic!("T11 step {step}: umem refused a valid call: {e:?}
  last calls (title pages as slot numbers, 64 KiB each):
    {}", calls[calls.len().saturating_sub(16)..].join("
    "))
    }
    // A page seen for the first time (or again after its chunk was released) is stamped through the view.
    fn stamp_at(at: usize, v: u32) {
        unsafe {
            wr(at, v);
            wr(at + PG - 4, !v);
        }
    }
    let check = |shown: &[Option<Ident>], blocks: &[Option<(Block, u64)>], stamps: &HashMap<Ident, u32>, step: u32| {
        let mut bad = Vec::new();
        let mut seen: Vec<(usize, Ident, u64, Option<(vk::DeviceMemory, u64)>)> = Vec::new();
        let mut all: Vec<(usize, Option<Ident>)> = shown.iter().enumerate().map(|(i, s)| (slot(i), *s)).collect();
        for (b, blk) in blocks.iter().enumerate() {
            if let Some((_, pages)) = blk {
                all.extend((0..*pages).map(|p| (home(b) + p as usize * PG, Some(Ident::Block(b, p)))));
            }
        }
        for (at, want) in all {
            match (books_vs_os(&h.mem, at), want) {
                (Err(e), _) => bad.push(e),
                (Ok(None), None) => {}
                (Ok(None), Some(id)) => bad.push(format!("{at:#x}: unmapped, the model shows {id:?} there")),
                (Ok(Some(_)), None) => bad.push(format!("{at:#x}: mapped, the model shows nothing there")),
                (Ok(Some(b)), Some(id)) => {
                    let v = stamps[&id];
                    let got = unsafe { (rd(at), rd(at + PG - 4)) };
                    if got != (v, !v) {
                        bad.push(format!("{at:#x}: shows {id:?} in the model (stamp {v:#x}) but reads {:#x}: another page", got.0));
                    }
                    seen.push((at, id, b, h.mem.memory_of(at).map(|m| (m.0, m.1))));
                }
            }
        }
        for (i, x) in seen.iter().enumerate() {
            for y in &seen[i + 1..] {
                if (x.1 == y.1) != (x.2 == y.2) || (x.1 == y.1) != (x.3 == y.3) {
                    bad.push(format!("{:#x} ({:?}) and {:#x} ({:?}): backing {:#x} / {:#x}, memory {:?} / {:?}", x.0, x.1, y.0, y.1, x.2, y.2, x.3, y.3));
                }
            }
        }
        assert!(bad.is_empty(), "T11 (C0, study 2.1) at step {step}: the books and the OS disagree on {} title pages:\n  {}", bad.len(), bad[..bad.len().min(12)].join("\n  "));
    };
    for step in 0..2500u32 {
        let op = rng.below(16);
        match op {
            // A pool view of 1-3 pages.
            0..=5 => {
                let n = 1 + rng.below(3);
                let s = rng.below(SLOTS as u64 - n + 1) as usize;
                let p = rng.below(POOL_PAGES - n + 1);
                calls.push(format!("pool_view(pool pages {p}..{}, at slots {s}..{})", p + n, s as u64 + n));
                h.mem.pool_view(pool, p * PAGE, n * PAGE, slot(s)).unwrap_or_else(|e| failed(step, e, &calls));
                for k in 0..n {
                    let id = Ident::Pool(p + k);
                    shown[s + k as usize] = Some(id);
                    stamps.entry(id).or_insert_with(|| {
                        next_stamp += 1;
                        stamp_at(slot(s + k as usize), next_stamp);
                        next_stamp
                    });
                }
                counts[0] += 1;
            }
            // An unview of 1-4 pages.
            6..=8 => {
                let n = 1 + rng.below(4);
                let s = rng.below(SLOTS as u64 - n + 1) as usize;
                calls.push(format!("unview(slots {s}..{})", s as u64 + n));
                h.mem.unview(slot(s), n * PAGE).unwrap_or_else(|e| failed(step, e, &calls));
                shown[s..s + n as usize].fill(None);
                counts[1] += 1;
            }
            // A pool chunk released: its pages leave every view; their bytes are gone.
            9 => {
                let c = rng.below(POOL_PAGES / CHUNK_PAGES);
                calls.push(format!("pool_release(pool pages {}..{})", c * CHUNK_PAGES, (c + 1) * CHUNK_PAGES));
                h.mem.pool_release(pool, c * CHUNK_PAGES * PAGE, CHUNK_PAGES * PAGE).unwrap_or_else(|e| failed(step, e, &calls));
                let gone = |id: &Ident| matches!(id, Ident::Pool(p) if p / CHUNK_PAGES == c);
                for s in shown.iter_mut() {
                    if s.as_ref().is_some_and(gone) {
                        *s = None;
                    }
                }
                stamps.retain(|id, _| !gone(id));
                counts[2] += 1;
            }
            // A commit (a block of 1-4 pages at its own address), or a decommit of it.
            10 | 11 => {
                let b = rng.below(BLOCKS as u64) as usize;
                if let Some((blk, _)) = blocks[b].take() {
                    calls.push(format!("decommit(block {b})"));
                    h.mem.decommit(&blk).unwrap_or_else(|e| failed(step, e, &calls));
                    let gone = |id: &Ident| matches!(id, Ident::Block(x, _) if *x == b);
                    for s in shown.iter_mut() {
                        if s.as_ref().is_some_and(gone) {
                            *s = None;
                        }
                    }
                    stamps.retain(|id, _| !gone(id));
                    counts[4] += 1;
                } else {
                    let pages = 1 + rng.below(4);
                    calls.push(format!("commit(block {b}, {pages} pages)"));
                    let blk = h.mem.commit(Kind::GttCached, home(b), pages * PAGE).unwrap_or_else(|e| failed(step, e, &calls));
                    for p in 0..pages {
                        next_stamp += 1;
                        stamp_at(home(b) + p as usize * PG, next_stamp);
                        stamps.insert(Ident::Block(b, p), next_stamp);
                    }
                    blocks[b] = Some((blk, pages));
                    counts[3] += 1;
                }
            }
            // A view of one page of a block.
            12 | 13 => {
                let b = rng.below(BLOCKS as u64) as usize;
                if let Some((blk, pages)) = &blocks[b] {
                    let p = rng.below(*pages);
                    let s = rng.below(SLOTS as u64) as usize;
                    calls.push(format!("view(block {b} page {p}, at slot {s})"));
                    h.mem.view(blk, p * PAGE, PAGE, slot(s)).unwrap_or_else(|e| failed(step, e, &calls));
                    shown[s] = Some(Ident::Block(b, p));
                    counts[5] += 1;
                }
            }
            // A batch: unviews and views of single pages at distinct slots.
            14 => {
                let mut ops = Vec::new();
                let first = rng.below(SLOTS as u64) as usize;
                let mut after = Vec::new();
                for j in 0..4 {
                    let s = (first + j * 5) % SLOTS;
                    if rng.below(3) == 0 {
                        ops.push((u64::MAX, PAGE, slot(s), None));
                        after.push((s, None));
                    } else {
                        let p = rng.below(POOL_PAGES);
                        ops.push((p * PAGE, PAGE, slot(s), None));
                        after.push((s, Some(Ident::Pool(p))));
                    }
                }
                calls.push(format!("pool_view_cpu_batch({})", after.iter().map(|(s, id)| match id { Some(Ident::Pool(p)) => format!("pool page {p} at slot {s}"), _ => format!("unview slot {s}") }).collect::<Vec<_>>().join(", ")));
                h.mem.pool_view_cpu_batch(pool, &ops, false).unwrap_or_else(|e| failed(step, e, &calls));
                for (s, id) in after {
                    shown[s] = id;
                    if let Some(id) = id {
                        stamps.entry(id).or_insert_with(|| {
                            next_stamp += 1;
                            stamp_at(slot(s), next_stamp);
                            next_stamp
                        });
                    }
                }
                counts[6] += 1;
            }
            // The CPU writes a page through one of its views: every other view shows it.
            _ => {
                let s = rng.below(SLOTS as u64) as usize;
                if let Some(id) = shown[s] {
                    next_stamp += 1;
                    stamp_at(slot(s), next_stamp);
                    stamps.insert(id, next_stamp);
                    counts[7] += 1;
                }
            }
        }
        if step % 25 == 24 {
            check(&shown, &blocks, &stamps, step);
        }
    }
    check(&shown, &blocks, &stamps, u32::MAX);
    println!("  T11: pool views {}, unviews {}, pool releases {}, commits {}, decommits {}, block views {}, batches {}, writes {}", counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6], counts[7]);
    for (blk, _) in blocks.into_iter().flatten() {
        h.mem.decommit(&blk).unwrap();
    }
    h.mem.destroy_pool(pool).unwrap();
}

/// Found by T11 (C0 "the OS executes what the books say"; study 2.1): a view of the last 64 KiB
/// of a free stretch of reserved address space, just below a page that is already viewed, with
/// free space before it. A valid call: it must succeed, in any order of the two views.
/// Fails on the code of 2026-12-05 with Windows error 487 from `MapViewOfFile3`:
/// `os_win.rs::take_placeholder` takes `VirtualQuery`'s `BaseAddress` for the start of the
/// placeholder, but it is the queried page; when the view ends where the placeholder ends
/// nothing is split off and the view is asked to replace part of a larger placeholder.
/// T2 and T11 as written stop on this before they reach their own checks.
#[test]
fn t11_a_view_just_below_another_view() {
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        panic!("T11: no host alias");
    }
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    let upper = h.mem.pool_view(pool, 0, PAGE, w + 5 * PG);
    let below = h.mem.pool_view(pool, PAGE, PAGE, w + 4 * PG);
    let books = (4..6).map(|i| books_vs_os(&h.mem, w + i * PG)).collect::<Vec<_>>();
    let _ = h.mem.destroy_pool(pool);
    assert!(upper.is_ok(), "the first view: {upper:?}");
    assert!(below.is_ok(), "T11 (C0, study 2.1): a view of the 64 KiB just below a viewed page, at the end of free reserved space, was refused: {below:?} (books against the OS for the two pages afterwards: {books:?})");
}

// ---------------------------------------------------------------------------------------------
// T12: watch (the part umem can show)
// ---------------------------------------------------------------------------------------------

#[cfg(windows)]
fn protection(at: usize) -> u32 {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
    unsafe {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(at as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()), 0);
        mbi.Protect
    }
}

/// T12, the fact under the watch (C0 "the watch covers every alias the ledger knows"; study 2.5,
/// 2.6 "`VirtualProtect` is per view"): a page made read-only at title address A stays writable
/// through its other view B, and the write is seen at A. So a write watch armed on one view of a
/// page reports nothing of the writes through its other views: the watch has to arm every alias
/// (the title's linear pool view and our own pool window included).
/// umem has no write watch (it lives in boxon-gpu-vk `watch.rs`): the full T12 is specified in
/// the report (write through alias B of a page armed at A is reported; a write between the first
/// fill and the arming is reported; a kernel write into a guarded block succeeds and is reported).
#[cfg(windows)]
#[test]
fn t12_a_protection_is_per_view() {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        panic!("T12: no host alias");
    }
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    let (a, b) = (w, w + 32 * MIB as usize);
    h.mem.pool_view(pool, 0, PAGE, a).unwrap();
    h.mem.pool_view(pool, 0, PAGE, b).unwrap();
    unsafe { wr(a, 0x1212_0000) };
    h.mem.protect(a, PAGE, Prot::Read).unwrap();
    assert_eq!(protection(a), PAGE_READONLY, "T12: the armed view is read-only");
    assert_eq!(protection(b), PAGE_READWRITE, "T12 (study 2.6): arming view A changed the protection of view B of the same page; the per-view assumption of the watch design is wrong on this system");
    unsafe {
        wr(b, 0x1212_0001);
        assert_eq!(rd(a), 0x1212_0001, "T12: a write through alias B is seen at the armed view A");
    }
    // A view made after the arming is writable too: arming must follow every new alias.
    let c = w + 48 * MIB as usize;
    h.mem.pool_view(pool, 0, PAGE, c).unwrap();
    assert_eq!(protection(c), PAGE_READWRITE);
    h.mem.protect(a, PAGE, Prot::ReadWrite).unwrap();
    h.mem.destroy_pool(pool).unwrap();
}
