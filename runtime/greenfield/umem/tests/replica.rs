//! Replicas' memory (umem replica.rs; ARCHITECTURE.md 13.2; docs/xuma/pass-a.md "Card-side copies,
//! second design"), on the real device: a replica is a piece of device-local memory at an address
//! of its own, which the card reads and writes through the replicas' buffer; the title window is
//! not touched (its addresses keep reading their home); a piece given back waits for the reader to
//! pass the work recorded before; the limit holds. Through umem's production entry points
//! (`replica_alloc`, `replica_free`, `reader_reserve`), with the fills recorded as the renderer
//! records them (a buffer copy from the window to the replica).
mod common;
use ash::vk;
use common::*;
use umem::cardcopy::{LIMIT_MB, REBIND};
use umem::replica::{Evict, Refusal, ReplicaPiece};
use umem::*;

const P: u64 = 64 << 10;

fn on(h: &Harness, mb: &str) {
    REBIND.set("0").unwrap();
    LIMIT_MB.set(mb).unwrap();
    assert!(h.mem.replica_on(), "replicas set up (a device-local type for their buffer)");
}

/// The renderer's fill: `len` bytes from title address `at` (through the window) to the replica.
fn fill(h: &Harness, at: usize, r: &ReplicaPiece, len: u64) {
    let (sb, so, _) = h.mem.gpu_address_of(at).expect("title memory");
    h.gpu(|d, cb| unsafe { d.cmd_copy_buffer(cb, sb, r.buffer, &[vk::BufferCopy { src_offset: so, dst_offset: r.offset, size: len }]) });
}

/// The word the card reads at `off` in the replica, copied to title address `out`.
fn replica_word(h: &Harness, r: &ReplicaPiece, off: u64, out: usize) -> u32 {
    unsafe { wr(out, 0) };
    let (db, d_o, _) = h.mem.gpu_address_of(out).expect("title memory");
    h.gpu(|d, cb| unsafe { d.cmd_copy_buffer(cb, r.buffer, db, &[vk::BufferCopy { src_offset: r.offset + off, dst_offset: d_o, size: 4 }]) });
    unsafe { rd(out) }
}

#[test]
fn a_replica_lives_at_its_own_address_and_the_window_keeps_reading_its_home() {
    let h = harness(small_cfg());
    on(&h, "16");
    let w = window_low(64 * MIB);
    let a = h.mem.commit(Kind::GttCached, w, 4 * MIB).unwrap();
    let out = w + 2 * MIB as usize;
    for k in 0..(2 * P as usize / 4) {
        unsafe { wr(w + 4 * k, 0x1100_0000 | k as u32) };
    }
    let r = h.mem.replica_alloc(2 * P).expect("a replica of two pages");
    let r2 = h.mem.replica_alloc(P).expect("another replica");
    fill(&h, w, &r, 2 * P);
    // A CPU store the replica is not told of: the window reads the home, the replica its fill.
    unsafe { wr(w + P as usize + 8, 0x2200_0002) };
    let in_replica = replica_word(&h, &r, P + 8, out);
    h.copy(w + P as usize + 8, out, 4);
    let in_window = unsafe { rd(out) };
    let window_da = h.mem.gpu_address_of(w).unwrap().2;
    let st = h.mem.replica_stats();
    h.mem.replica_free(r.id, Evict::Room);
    h.mem.replica_free(r2.id, Evict::Room);
    h.mem.collect_retired();
    let after = h.mem.replica_stats();
    h.mem.decommit(&a).unwrap();
    assert_eq!(in_replica, 0x1100_0000 | (P as u32 + 8) / 4, "the replica does not hold its fill");
    assert_eq!(in_window, 0x2200_0002, "the window did not read the home");
    assert!(r.device_address != 0 && r.device_address % P == 0, "a replica's device address: {:#x}", r.device_address);
    assert_ne!(r.device_address, window_da, "the replica is at the window's address");
    assert!(r2.device_address >= r.device_address + 2 * P || r2.device_address + P <= r.device_address, "two replicas overlap");
    assert_eq!((st.live, st.live_bytes), (2, 3 * P));
    assert_eq!((after.live, after.retiring), (0, 0), "pieces given back with no reader did not go back at once");
    assert_eq!(after.freed[Evict::Room as usize], 2);
}

#[test]
fn a_piece_given_back_waits_for_the_reader_to_pass_the_work_recorded_before() {
    let h = harness(small_cfg());
    on(&h, "16");
    let d = h.mem.device().clone();
    let reader = timeline_semaphore(&d, 0);
    h.mem.set_reader_timeline(reader);
    let host = |v: u64| unsafe { d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(reader).value(v)).unwrap() };
    let r = h.mem.replica_alloc(P).unwrap();
    // Work recorded up to reader value 3 may read the replica (a descriptor, a vertex binding).
    h.mem.reader_reserve(3);
    assert!(h.mem.replica_free(r.id, Evict::GpuWrite));
    h.mem.collect_retired();
    let held = h.mem.replica_stats().retiring;
    host(2);
    h.mem.collect_retired();
    let still = h.mem.replica_stats().retiring;
    host(3);
    h.mem.collect_retired();
    let freed = h.mem.replica_stats().retiring;
    h.mem.set_reader_timeline(vk::Semaphore::null());
    unsafe { d.destroy_semaphore(reader, None) };
    assert_eq!((held, still), (1, 1), "the piece went back before the reader passed the work recorded before it was given back");
    assert_eq!(freed, 0, "the piece did not go back once the reader passed");
}

#[test]
fn replicas_stay_within_the_limit_and_off_with_the_first_slice() {
    let h = harness(small_cfg());
    on(&h, "1");
    let made: Vec<std::result::Result<ReplicaPiece, Refusal>> = (0..5).map(|_| h.mem.replica_alloc(4 * P)).collect();
    let ok = made.iter().filter(|r| r.is_ok()).count();
    let st = h.mem.replica_stats();
    let too_long = h.mem.replica_alloc(umem::replica::BLOCK + P);
    for r in made.iter().flatten() {
        h.mem.replica_free(r.id, Evict::Room);
    }
    h.mem.collect_retired();
    // The first slice selected (`UMEM_CARD_REBIND=1`): no replica.
    REBIND.set("1").unwrap();
    let off = (h.mem.replica_on(), h.mem.replica_alloc(P).err());
    REBIND.set("0").unwrap();
    LIMIT_MB.set("0").unwrap();
    let zero = h.mem.replica_alloc(P).err();
    LIMIT_MB.set("16").unwrap();
    assert_eq!(ok, 4, "1 MiB holds 4 replicas of 256 KiB");
    assert_eq!(made[4].as_ref().err(), Some(&Refusal::NoRoom));
    assert!(st.held <= MIB, "more memory than the limit: {} bytes", st.held);
    assert_eq!(too_long.err(), Some(Refusal::TooLong));
    assert_eq!(off, (false, Some(Refusal::Off)), "replicas made beside the first slice's copies");
    assert_eq!(zero, Some(Refusal::Off), "a replica made with UMEM_CARD_COPY_MB=0");
}
