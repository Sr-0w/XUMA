//! Memory whose reuse waits for the GPU (contract C4): the budget's books and the in-flight
//! book, against models.
//!
//! * Budget (`umem::budget::Accounts`): a charge is accepted exactly when its heap holds it
//!   within the limit; released bytes leave at once; bytes released **after GPU use** stay
//!   booked (they are still memory the card holds) until the reader timeline passed the value
//!   they were released behind, whatever order the timeline's values are reported in.
//! * In-flight (`umem::inflight`): title pages named by recorded work are "recorded" until the
//!   seal, "submitted" until the timeline passed their serial, and nothing afterwards.

use crate::{seeds, steps, Rng};
use umem::budget::{Account, Accounts, Charge};
use umem::Kind;

const ACCOUNTS: [Account; 4] = [Account::TextureCopy, Account::RtStructure, Account::Staging, Account::Other("conformance")];
const KINDS: [Kind; 3] = [Kind::Vram, Kind::GttCached, Kind::GttWriteCombined];
const HEAP: [usize; 3] = [0, 1, 1];
const LIMITS: [u64; 2] = [1 << 20, 3 << 19];

#[test]
fn budget_generated_charges_match_the_model() {
    for seed in seeds(&[0x1, 0xb0d6e7, 0x2026_1211, 0x9e37_79b9_7f4a_7c15]) {
        let mut r = Rng::new(seed);
        let books = Accounts::with_limits(&LIMITS, [0, 1, 1], &[(Kind::Vram, 0), (Kind::GttCached, 1), (Kind::GttWriteCombined, 1)]);
        // The model: bytes per heap and account (retiring included), the live charges, the
        // retiring ones (the value they wait for), the timeline.
        let (mut heap, mut account) = ([0u64; 2], [0u64; 4]);
        let mut live: Vec<(Charge, usize, usize, u64)> = Vec::new();
        let mut retiring: Vec<(u64, usize, usize, u64)> = Vec::new();
        let mut done = 0u64;
        for step in 0..steps(40_000) {
            let fail = |what: String| -> ! { panic!("budget conformance: seed {seed:#x} step {step}: {what}\nrerun: XUMA_CONFORMANCE_SEED={seed:#x} cargo test --release -p umem --test conformance budget") };
            match r.below(10) {
                0..=4 => {
                    let (a, k, bytes) = (r.below(4) as usize, r.below(3) as usize, 1 + r.below(LIMITS[0] / 6));
                    let fits = heap[HEAP[k]] + bytes <= LIMITS[HEAP[k]];
                    match books.charge(ACCOUNTS[a], bytes, KINDS[k]) {
                        Ok(c) if fits => {
                            heap[HEAP[k]] += bytes;
                            account[a] += bytes;
                            live.push((c, a, k, bytes));
                        }
                        Ok(_) => fail(format!("{bytes} B accepted on heap {} holding {} of {}", HEAP[k], heap[HEAP[k]], LIMITS[HEAP[k]])),
                        Err(e) if fits => fail(format!("{bytes} B refused ({e}) on heap {} holding {} of {}", HEAP[k], heap[HEAP[k]], LIMITS[HEAP[k]])),
                        // Refused: nothing is booked (the caller does not allocate).
                        Err(e) => drop(e),
                    }
                }
                5..=6 if !live.is_empty() => {
                    let (c, a, k, bytes) = live.swap_remove(r.below(live.len() as u64) as usize);
                    if r.chance(1, 2) {
                        if c.release() != bytes {
                            fail("a release returns other bytes than charged".into());
                        }
                    } else {
                        drop(c);
                    }
                    heap[HEAP[k]] -= bytes;
                    account[a] -= bytes;
                }
                7..=8 if !live.is_empty() => {
                    // Released after GPU use: behind a value the timeline has or has not passed.
                    let (c, a, k, bytes) = live.swap_remove(r.below(live.len() as u64) as usize);
                    let after = done.saturating_sub(2) + r.below(8);
                    c.release_after(after);
                    retiring.push((after, a, k, bytes));
                }
                _ => {
                    // The timeline's value as a caller read it: mostly ahead, sometimes an older
                    // reading than the last one reported.
                    let read = if r.chance(1, 5) { done.saturating_sub(r.below(3)) } else { done + r.below(4) };
                    done = done.max(read);
                    let mut freed = 0;
                    retiring.retain(|&(after, a, k, bytes)| {
                        if after <= done {
                            heap[HEAP[k]] -= bytes;
                            account[a] -= bytes;
                            freed += bytes;
                            false
                        } else {
                            true
                        }
                    });
                    let said = books.retire(read);
                    if said != freed {
                        fail(format!("retire({read}) with the timeline at {done} released {said} B, the model {freed} B"));
                    }
                }
            }
            for (a, acc) in ACCOUNTS.iter().enumerate() {
                if books.held(*acc) != account[a] {
                    fail(format!("{acc} holds {} B, the model {} B", books.held(*acc), account[a]));
                }
            }
            for (k, kind) in KINDS.iter().enumerate() {
                if books.held_on(*kind) != heap[HEAP[k]] || books.room(*kind) != LIMITS[HEAP[k]] as i64 - heap[HEAP[k]] as i64 {
                    fail(format!("{kind:?}: {} B held, room {}; the model holds {} of {}", books.held_on(*kind), books.room(*kind), heap[HEAP[k]], LIMITS[HEAP[k]]));
                }
            }
        }
    }
}

/// The in-flight book against its states (one process-wide book: one test). `BASE` is this
/// test's own range of title addresses.
#[test]
fn inflight_pages_follow_recorded_submitted_completed() {
    use umem::inflight::{note, over, retire, seal, Over};
    const PAGE: u64 = 64 << 10;
    const BASE: u64 = 0x5a00_0000_0000;
    for seed in seeds(&[0x1, 0x1f, 0x2026_1211]) {
        let mut r = Rng::new(seed);
        // Model: per page, the state of the latest work that names it.
        #[derive(Clone, Copy, PartialEq, Debug)]
        enum S {
            Recorded,
            Submitted(u64),
        }
        let mut pages: Vec<Vec<S>> = vec![Vec::new(); 16];
        let (mut serial, mut done) = (retire_floor(), retire_floor());
        for step in 0..steps(20_000) {
            match r.below(8) {
                0..=3 => {
                    let (first, n) = (r.below(16), 1 + r.below(3));
                    note(BASE + first * PAGE + r.below(PAGE), (n - 1) * PAGE + 1);
                    for p in first..(first + n).min(16) {
                        if !pages[p as usize].contains(&S::Recorded) {
                            pages[p as usize].push(S::Recorded);
                        }
                    }
                }
                4..=5 => {
                    // A seal names the serial the batch signals: a new one, or (a submission
                    // with nothing of the title's in between) one the timeline already passed.
                    let s = if r.chance(1, 8) {
                        done
                    } else {
                        serial += 1;
                        serial
                    };
                    seal(s);
                    for p in pages.iter_mut() {
                        p.retain(|x| *x != S::Recorded || s > done);
                        for x in p.iter_mut().filter(|x| **x == S::Recorded) {
                            *x = S::Submitted(s);
                        }
                    }
                }
                _ => {
                    done = (done + r.below(3)).min(serial);
                    retire(done);
                    for p in pages.iter_mut() {
                        p.retain(|x| !matches!(x, S::Submitted(s) if *s <= done));
                    }
                }
            }
            for (i, p) in pages.iter().enumerate() {
                let expected = if p.contains(&S::Recorded) {
                    Some(Over::Recorded)
                } else {
                    p.iter().filter_map(|x| if let S::Submitted(s) = x { Some(*s) } else { None }).min().map(Over::Submitted)
                };
                let got = over(BASE + i as u64 * PAGE + 5, 1);
                assert_eq!(got, expected, "in-flight conformance: seed {seed:#x} step {step}: page {i}, the model holds {p:?}");
            }
        }
        seal(serial + 1);
        retire(serial + 1);
    }
}

/// A serial above every one an earlier seed or test retired in this process.
fn retire_floor() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1 << 20);
    NEXT.fetch_add(1 << 20, std::sync::atomic::Ordering::Relaxed)
}
