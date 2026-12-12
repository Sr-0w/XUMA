//! Synthetic tests of the budget (interface 5): the production books ([`Accounts`]) on a synthetic
//! device description, through the same entry points the allocation sites use.
use super::*;
use crate::freelist::FreeList;
use crate::MIB;

/// A device with a VRAM heap (0) and a host heap (1); type 0 VRAM, 1 host cached, 2 host
/// write-combined.
fn books(vram: u64, host: u64) -> Arc<Accounts> {
    let b = Accounts::with_limits(&[vram, host], [0, 1, 1], &[(Kind::Vram, 0), (Kind::GttCached, 1), (Kind::GttWriteCombined, 1)]);
    b.set_profile(None);
    b
}

#[test]
fn charge_and_release_keep_held_and_peak() {
    let b = books(64 * MIB, 64 * MIB);
    let a = b.charge(Account::TextureCopy, 8 * MIB, Kind::Vram).unwrap();
    let c = b.charge(Account::TextureCopy, 4 * MIB, Kind::Vram).unwrap();
    let s = b.charge(Account::Staging, MIB, Kind::GttCached).unwrap();
    assert_eq!(b.held(Account::TextureCopy), 12 * MIB);
    assert_eq!(a.release(), 8 * MIB);
    drop(c); // RAII: released
    let r = b.report();
    let t = r.account(Account::TextureCopy).unwrap();
    assert_eq!((t.held, t.peak, t.count), (0, 12 * MIB, 0));
    assert_eq!(r.heaps[0].held, 0);
    assert_eq!(r.heaps[1].held, MIB);
    assert_eq!(s.release(), MIB);
    assert_eq!(b.report().heaps[1].held, 0);
}

#[test]
fn a_release_after_gpu_use_waits_for_the_reader_timeline() {
    let b = books(64 * MIB, 64 * MIB);
    // Work recorded up to reader value 7 may still use the memory.
    b.charge(Account::RtScratch, 2 * MIB, Kind::Vram).unwrap().release_after(7);
    let r = b.report();
    assert_eq!(r.account(Account::RtScratch).unwrap().held, 2 * MIB, "a release after GPU use is never at once");
    assert_eq!(r.account(Account::RtScratch).unwrap().retiring, 2 * MIB);
    assert_eq!(r.retiring, 1);
    assert_eq!(b.retire(6), 0, "the timeline has not passed 7");
    assert_eq!(b.held(Account::RtScratch), 2 * MIB);
    assert_eq!(b.retire(7), 2 * MIB);
    let r = b.report();
    let a = r.account(Account::RtScratch).unwrap();
    assert_eq!((a.held, a.retiring, a.count, r.retiring), (0, 0, 0, 0));
    assert_eq!(r.done, 7);
}

#[test]
fn retiring_charges_hold_their_room_until_the_gpu_passed() {
    // Work in flight: a full heap whose memory was let go but is still read by submitted work.
    let b = books(16 * MIB, 64 * MIB);
    b.charge(Account::TextureCopy, 16 * MIB, Kind::Vram).unwrap().release_after(3);
    let e = b.charge(Account::TextureCopy, 8 * MIB, Kind::Vram).unwrap_err();
    assert_eq!(e.limit, Limit::Heap { heap: 0, held: 16 * MIB, limit: 16 * MIB });
    // The caller keeps its work: it waits for its own timeline, then charges again.
    b.retire(2);
    let e = e.retry().unwrap_err();
    b.retire(3);
    let c = e.retry().expect("room once the reader passed the retiring charge");
    assert_eq!(c.bytes(), 8 * MIB);
    assert_eq!(b.report().refusals, 2);
}

#[test]
fn a_limit_is_a_budget_error_and_an_eviction_makes_room() {
    let b = books(32 * MIB, 64 * MIB);
    let old = b.charge(Account::TextureCopy, 24 * MIB, Kind::Vram).unwrap();
    let e = b.charge(Account::RtStructure, 16 * MIB, Kind::Vram).unwrap_err();
    assert_eq!((e.account(), e.kind(), e.bytes()), (Account::RtStructure, Kind::Vram, 16 * MIB));
    // Nothing was booked for the refused charge.
    assert_eq!(b.held(Account::RtStructure), 0);
    // Another kind on another heap is not limited by this one.
    let host = b.charge(Account::Staging, 16 * MIB, Kind::GttWriteCombined).unwrap();
    // The caller evicts what it can justify and retries: the work goes on.
    old.release();
    let rt = e.retry().unwrap();
    assert_eq!(b.held(Account::RtStructure), 16 * MIB);
    drop((rt, host));
}

#[test]
fn an_overrun_keeps_the_work_and_is_a_rule32_error() {
    let b = books(8 * MIB, 64 * MIB);
    let _a = b.charge(Account::TextureCopy, 8 * MIB, Kind::Vram).unwrap();
    let before = crate::loud::count("budget: an allocation passes its memory limit");
    let e = b.charge(Account::Descriptor, MIB, Kind::Vram).unwrap_err();
    let c = crate::loud::with_strict_hook(|_| {}, || e.overrun());
    assert_eq!(crate::loud::count("budget: an allocation passes its memory limit"), before + 1, "never silent");
    assert_eq!(b.held(Account::Descriptor), MIB, "the memory is kept and booked");
    let r = b.report();
    assert_eq!((r.overruns, r.heaps[0].held), (1, 9 * MIB));
    assert!(r.to_string().contains("overruns 1"), "{r}");
    c.release();
}

#[test]
fn the_console_profile_bounds_the_title_memory_only() {
    let b = books(u64::MAX / 4, u64::MAX / 4);
    b.set_profile(Some(Profile { console: "test console", title_bytes: 10 * MIB }));
    let pool = b.charge(Account::PoolPages, 6 * MIB, Kind::GttCached).unwrap();
    let chunk = b.charge(Account::Chunk(Kind::Vram), 4 * MIB, Kind::GttWriteCombined).unwrap();
    let e = b.charge(Account::PoolPages, MIB, Kind::GttCached).unwrap_err();
    assert_eq!(e.limit, Limit::Profile { console: "test console", held: 10 * MIB, limit: 10 * MIB });
    drop(e);
    // The renderer's own memory is not the title's.
    let tex = b.charge(Account::TextureCopy, 64 * MIB, Kind::Vram).unwrap();
    let r = b.report();
    assert_eq!(r.title, Some(("test console", 10 * MIB, 10 * MIB)));
    assert!(r.to_string().contains("title 10/10 MB (test console)"), "{r}");
    drop((pool, chunk, tex));
    assert_eq!(b.report().title, Some(("test console", 0, 10 * MIB)));
}

#[test]
fn charges_by_memory_type_land_on_its_heap() {
    let b = books(64 * MIB, 64 * MIB);
    let c = b.charge_type(Account::Upload, 3 * MIB, 2).unwrap();
    assert_eq!(c.kind(), Kind::GttWriteCombined);
    let r = b.report();
    assert_eq!((r.heaps[0].held, r.heaps[1].held), (0, 3 * MIB));
    drop(c);
}

#[test]
fn a_release_of_bytes_not_held_is_an_invariant_error() {
    let b = books(64 * MIB, 64 * MIB);
    let kind = "budget: a release of bytes the account does not hold";
    let before = crate::loud::count(kind);
    crate::loud::with_strict_hook(|_| {}, || b.unbook(Booking { account: Account::Staging, kind: Kind::Vram, heap: 0, bytes: 1 }));
    assert_eq!(crate::loud::count(kind), before + 1);
    assert_eq!(b.report().heaps[0].held, 0, "the books are not changed by a bad release");
}

/// A suballocator's units counted the way umem and vkback count theirs: four 1 MiB chunks, one
/// empty, one full, two partly used with known holes.
#[test]
fn fragmentation_report_on_a_known_pattern() {
    let b = books(64 * MIB, 64 * MIB);
    let mut chunks: Vec<FreeList> = (0..4).map(|_| FreeList::new(MIB)).collect();
    // Chunk 1 full.
    chunks[1].alloc(MIB, 4096).unwrap();
    // Chunk 2: 4 pieces of 256 KiB, the 2nd and 4th freed: 512 KiB free in two holes.
    let p: Vec<u64> = (0..4).map(|_| chunks[2].alloc(256 << 10, 4096).unwrap()).collect();
    chunks[2].free(p[1], 256 << 10);
    chunks[2].free(p[3], 256 << 10);
    // Chunk 3: one 64 KiB piece: 960 KiB free.
    chunks[3].alloc(64 << 10, 4096).unwrap();
    let mut f = Fragments::default();
    for c in &chunks {
        f.add_unit(MIB, c.free_bytes());
    }
    assert_eq!(f, Fragments { free: (512 << 10) + (960 << 10), partial: 2, units: 4 });
    b.note_fragments("test chunks", Account::Chunk(Kind::GttCached), f);
    // A second source of the same account adds to it; a note replaces that source's last one.
    b.note_fragments("test blocks", Account::Chunk(Kind::GttCached), Fragments { free: 1, partial: 1, units: 9 });
    b.note_fragments("test blocks", Account::Chunk(Kind::GttCached), Fragments { free: MIB, partial: 1, units: 2 });
    let r = b.report();
    let a = r.account(Account::Chunk(Kind::GttCached)).unwrap();
    assert_eq!(a.frag, Fragments { free: (512 << 10) + (960 << 10) + MIB, partial: 3, units: 6 });
    let line = r.to_string();
    assert!(line.contains("chunks GTT 0 MB") && line.contains("2 MB free in 3 of 6 partly used units"), "{line}");
}

/// Every `vkAllocateMemory` and `vkFreeMemory` in umem's sources goes through the budget
/// (`allocate_memory`, `free_memory`), except the frees of buried chunks in binds.rs, booked out at
/// the burial (`Memory::budget_bury`). vkback has the same test over its sources.
#[test]
fn every_allocation_goes_through_the_budget() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let found = unbooked_calls(&dir, &[("binds.rs", ".free_memory(", 2)]);
    assert!(found.is_empty(), "allocation sites outside the budget:\n{}", found.join("\n"));
}

#[test]
fn a_device_refusal_is_the_limit_until_it_is_old() {
    // The driver's budget says 64 MiB; others hold part of the card and the device refuses at 40.
    let b = books(64 * MIB, 64 * MIB);
    let held = b.charge(Account::TextureCopy, 40 * MIB, Kind::Vram).unwrap();
    let c = b.charge(Account::TextureCopy, 8 * MIB, Kind::Vram).unwrap();
    b.refused(c, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    assert_eq!(b.room(Kind::Vram), 0, "the refused charge left the books and no room is left");
    assert!(b.charge(Account::TextureCopy, MIB, Kind::Vram).is_err());
    // Memory let go is room again, under the same limit.
    held.release();
    assert_eq!(b.room(Kind::Vram), 40 * MIB as i64);

    let t = std::time::Instant::now();
    let mut h = Heap { held: 40 * MIB, device_budget: 64 * MIB, ..Default::default() };
    h.refuse(t);
    h.set_limit(t + REFUSAL_HOLDS / 2);
    assert_eq!(h.limit, 40 * MIB);
    h.set_limit(t + REFUSAL_HOLDS);
    assert_eq!((h.limit, h.refused), (64 * MIB, None), "an old refusal no longer bounds");
    // Another failure (a host one) says nothing about the card.
    let b = books(64 * MIB, 64 * MIB);
    let c = b.charge(Account::TextureCopy, 8 * MIB, Kind::Vram).unwrap();
    b.refused(c, vk::Result::ERROR_OUT_OF_HOST_MEMORY);
    assert_eq!(b.room(Kind::Vram), 64 * MIB as i64);
}
