//! Budget (interface 5, docs/xuma/memory-interfaces.md) on a real device, through umem's production
//! entry points: chunks are booked to their account when they are made, and a chunk that dies while
//! the reader's GPU work may still use it stays booked until the reader timeline passes that work.
//! They need the GPU: never run them while a game run is in progress.
mod common;
use ash::vk;
use common::*;
use umem::budget::{self, Account};
use umem::*;

const PAGE: u64 = 64 * KIB;

fn timeline(d: &ash::Device, v: u64) -> vk::Semaphore {
    let mut t = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(v);
    unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut t), None).unwrap() }
}

const INVARIANTS: [&str; 4] = [
    "budget: device memory freed that the budget never booked",
    "budget: device memory retired that the budget never booked",
    "budget: a release of bytes the account does not hold",
    "budget: GPU memory on a device the budget does not know",
];

fn invariant_hits() -> u64 {
    INVARIANTS.iter().map(|k| loud::count(k)).sum()
}

#[test]
fn pool_chunks_and_commits_are_booked_to_their_accounts() {
    let h = harness(small_cfg());
    let books = budget::for_device(h.mem.device().handle()).expect("umem's device has books");
    let before = invariant_hits();
    let (pool0, chunk0) = (books.held(Account::PoolPages), books.held(Account::Chunk(Kind::GttCached)));
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    h.mem.pool_view(pool, 0, 8 * PAGE, w).unwrap();
    assert_eq!(books.held(Account::PoolPages) - pool0, 4 * MIB, "one pool chunk backs the view");
    let c = h.mem.commit(Kind::GttCached, w + 32 * MIB as usize, PAGE).unwrap();
    assert!(books.held(Account::Chunk(Kind::GttCached)) - chunk0 >= PAGE, "the commit's chunk is booked");
    h.mem.note_budget_fragments();
    let r = books.report();
    let a = r.account(Account::Chunk(Kind::GttCached)).unwrap();
    assert!(a.frag.units >= 1 && a.frag.partial >= 1, "a shared chunk with one page used is partly used: {r}");
    h.mem.decommit(&c).unwrap();
    h.mem.destroy_pool(pool).unwrap();
    // No reader registered: nothing records against umem's memory, the pool chunk leaves at once.
    assert_eq!(books.held(Account::PoolPages), pool0);
    assert_eq!(invariant_hits(), before);
}

#[test]
fn a_chunk_freed_under_work_in_flight_stays_booked_until_the_reader_passed() {
    let h = harness(small_cfg());
    let d = h.mem.device().clone();
    let books = budget::for_device(d.handle()).unwrap();
    let before = invariant_hits();
    let pool0 = books.held(Account::PoolPages);
    let reader = timeline(&d, 0);
    h.mem.set_reader_timeline(reader);
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    h.mem.pool_view(pool, 0, 8 * PAGE, w).unwrap();
    // Work recorded now signals 3 on the reader timeline once submitted (vkback: `bump_serial`).
    h.mem.reader_reserve(3);
    h.mem.destroy_pool(pool).unwrap();
    assert_eq!(books.held(Account::PoolPages) - pool0, 4 * MIB, "a release after GPU use is never at once");
    assert_eq!(budget::retire(d.handle(), 2), 0, "the reader has not passed 3");
    assert_eq!(books.held(Account::PoolPages) - pool0, 4 * MIB);
    unsafe { d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(reader).value(3)).unwrap() };
    // vkback's retire passes the value its timeline reached.
    assert_eq!(budget::retire(d.handle(), 3), 4 * MIB);
    assert_eq!(books.held(Account::PoolPages), pool0);
    h.mem.set_reader_timeline(vk::Semaphore::null());
    unsafe { d.destroy_semaphore(reader, None) };
    assert_eq!(invariant_hits(), before);
}
