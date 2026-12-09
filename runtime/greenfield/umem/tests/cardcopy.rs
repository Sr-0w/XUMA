//! Card-side copies bound into the title window (umem cardcopy.rs, the first slice kept under
//! `UMEM_CARD_REBIND=1`; docs/xuma/pass-a.md "Card-side copies: implementation plan"), on the real
//! device: the title window's binding of a copied page points at its copy in
//! the card's memory, for every view of the page, and back at the page's own memory when the copy
//! goes. Through umem's production entry points (`card_begin`, `card_fill_recorded`, `card_enter`,
//! `card_evict`, the mapping calls), with the fills and uploads recorded as the renderer records
//! them (a buffer copy from the page's own memory to the copy).
mod common;
use ash::vk;
use common::*;
use umem::cardcopy::{CardFill, Evict, Refusal, LIMIT_MB, REBIND};
use umem::*;

const P: usize = 64 << 10;

/// The first slice runs under `UMEM_CARD_REBIND=1` (the replicas are `UMEM_CARD_COPY_MB`'s default).
fn on(h: &Harness) {
    REBIND.set("1").unwrap();
    LIMIT_MB.set("16").unwrap();
    assert!(h.mem.card_on(), "card copies set up (a device-local type the title window binds)");
}

/// The renderer's fill or upload of a copy: 64 KiB from the page's own memory to the copy.
fn upload(h: &Harness, f: &CardFill) {
    h.gpu(|d, cb| unsafe { d.cmd_copy_buffer(cb, f.src.0, f.dst.0, &[vk::BufferCopy { src_offset: f.src.1, dst_offset: f.dst.1, size: P as u64 }]) });
}

/// What the card reads at title address `at` (through the title window), copied to `out`.
fn card_reads(h: &Harness, at: usize, out: usize) -> u32 {
    unsafe { wr(out, 0) };
    h.copy(at, out, 4);
    unsafe { rd(out) }
}

/// A copy of the page at `at`, filled and bound in (no reader registered: the fill ran already).
fn copied(h: &Harness, at: usize) -> CardFill {
    let f = h.mem.card_begin(at as u64).expect("a copy of the page");
    upload(h, &f);
    h.mem.card_fill_recorded(f.number, 0);
    assert_eq!(h.mem.card_enter(&[f.number]), vec![Ok(())]);
    assert!(h.mem.wait_binds(5_000_000_000));
    f
}

#[test]
fn reads_through_the_window_see_the_copy_and_an_upload_brings_a_cpu_write() {
    let h = harness(small_cfg());
    on(&h);
    let w = window_low(64 * MIB);
    let a = h.mem.commit(Kind::GttCached, w, 4 * MIB).unwrap();
    let out = w + 2 * MIB as usize;
    unsafe { wr(w + 64, 0xAAAA_0001) };
    let f = copied(&h, w);
    assert_eq!(card_reads(&h, w + 64, out), 0xAAAA_0001, "the copy holds the page");
    // A CPU write not uploaded: the card still reads the copy (proof that it reads VRAM).
    unsafe { wr(w + 64, 0xBBBB_0002) };
    let before = card_reads(&h, w + 64, out);
    // The upload a reported write brings, in the next submission's setup.
    let now = h.mem.card_locations(&[f.number])[0].expect("the copy lives");
    upload(&h, &now);
    let after = card_reads(&h, w + 64, out);
    let st = h.mem.card_stats();
    h.mem.card_evict(f.number, Evict::Room);
    h.mem.decommit(&a).unwrap();
    assert_eq!(before, 0xAAAA_0001, "the card read RAM, not the copy: the window's binding was not moved");
    assert_eq!(after, 0xBBBB_0002, "an upload of a CPU write is not seen by the next submission");
    assert_eq!(st.bound, 1, "one copy bound in");
}

#[test]
fn evict_brings_ram_back_and_the_piece_waits_for_its_flush_and_the_reader() {
    let h = harness(small_cfg());
    on(&h);
    let d = h.mem.device().clone();
    let reader = timeline_semaphore(&d, 0);
    h.mem.set_reader_timeline(reader);
    let host = |v: u64| unsafe { d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(reader).value(v)).unwrap() };
    let w = window_low(64 * MIB);
    let a = h.mem.commit(Kind::GttCached, w, 4 * MIB).unwrap();
    let out = w + 2 * MIB as usize;
    unsafe { wr(w, 0x1111_0001) };
    let f = h.mem.card_begin(w as u64).unwrap();
    upload(&h, &f);
    // The fill went with the reader's submission 1, published and done.
    h.mem.reader_submitted(1);
    host(1);
    h.mem.card_fill_recorded(f.number, 1);
    assert_eq!(h.mem.card_enter(&[f.number]), vec![Ok(())]);
    assert!(h.mem.wait_binds(5_000_000_000));
    unsafe { wr(w, 0x2222_0002) };
    let copy = card_reads(&h, w, out);
    // Work recorded up to reader value 3 may still read the copy.
    h.mem.reader_reserve(3);
    assert!(h.mem.card_evict(f.number, Evict::GpuWrite));
    assert!(h.mem.wait_binds(5_000_000_000));
    let ram = card_reads(&h, w, out);
    h.mem.collect_retired();
    let held = h.mem.card_stats().retiring;
    host(3);
    h.mem.collect_retired();
    let freed = h.mem.card_stats().retiring;
    let st = h.mem.card_stats();
    h.mem.decommit(&a).unwrap();
    h.mem.set_reader_timeline(vk::Semaphore::null());
    unsafe { d.destroy_semaphore(reader, None) };
    assert_eq!(copy, 0x1111_0001, "the card did not read the copy before the eviction");
    assert_eq!(ram, 0x2222_0002, "after the eviction the card reads the page's own memory");
    assert_eq!(held, 1, "the piece was freed before the reader passed the work recorded before the eviction");
    assert_eq!(freed, 0, "the piece did not go back once its flush ran and the reader passed");
    assert_eq!(st.evicted[Evict::GpuWrite as usize] >= 1, true);
}

#[test]
fn an_unview_or_a_new_view_of_a_copied_page_unbinds_the_copy() {
    let h = harness(small_cfg());
    on(&h);
    let w = window_low(64 * MIB);
    let blk = h.mem.commit(Kind::GttCached, w, 4 * MIB).unwrap();
    let (v, v2, out) = (w + 8 * MIB as usize, w + 9 * MIB as usize, w + 2 * MIB as usize);
    // A copied page shown at `v` (a view of the block's page 1); then the title unviews `v`.
    h.mem.view(&blk, P as u64, P as u64, v).unwrap();
    let f = copied(&h, v);
    let before = h.mem.card_stats().evicted;
    h.mem.unview(v, P as u64).unwrap();
    let unviewed = (h.mem.card_at(v as u64), h.mem.card_views(f.number), h.mem.card_stats().evicted[Evict::Mapping as usize] - before[Evict::Mapping as usize]);
    let dropped = h.mem.card_take_dropped();
    // A copied page that gets one more view: the copy goes, every view reads RAM.
    unsafe { wr(w, 0x3333_0003) };
    let g = copied(&h, w);
    unsafe { wr(w, 0x4444_0004) };
    let stale = card_reads(&h, w, out);
    h.mem.view(&blk, 0, P as u64, v2).unwrap();
    assert!(h.mem.wait_binds(5_000_000_000));
    let new_view = (h.mem.card_views(g.number), card_reads(&h, w, out), card_reads(&h, v2, out));
    let dropped2 = h.mem.card_take_dropped();
    h.mem.unview(v2, P as u64).unwrap();
    h.mem.decommit(&blk).unwrap();
    assert_eq!(unviewed.0, None, "the unviewed address still names the copy");
    assert_eq!(unviewed.1, None, "the copy of a page whose address was unviewed survived");
    assert_eq!(unviewed.2, 1, "the unview did not evict the copy by mapping");
    assert_eq!(dropped, vec![(f.number, Evict::Mapping)], "the renderer is not told of the copy umem dropped");
    assert_eq!(stale, 0x3333_0003, "the second copy was not read (setup)");
    assert_eq!(new_view, (None, 0x4444_0004, 0x4444_0004), "a new view of a copied page left a view on the copy");
    assert_eq!(dropped2, vec![(g.number, Evict::NewView)]);
}

#[test]
fn two_views_of_one_page_share_its_copy() {
    let h = harness(small_cfg());
    on(&h);
    let w = window_low(64 * MIB);
    let blk = h.mem.commit(Kind::GttCached, w, 4 * MIB).unwrap();
    let (v, out) = (w + 8 * MIB as usize, w + 2 * MIB as usize);
    h.mem.view(&blk, 0, P as u64, v).unwrap();
    unsafe { wr(w + 8, 0x5555_0005) };
    let f = copied(&h, w);
    let twice = h.mem.card_begin(v as u64);
    unsafe { wr(w + 8, 0x6666_0006) };
    let reads = (card_reads(&h, w + 8, out), card_reads(&h, v + 8, out));
    let views = h.mem.card_views(f.number).map(|(mut v, b)| {
        v.sort();
        (v, b)
    });
    h.mem.card_evict(f.number, Evict::Room);
    h.mem.unview(v, P as u64).unwrap();
    h.mem.decommit(&blk).unwrap();
    assert_eq!(twice.err(), Some(Refusal::Taken), "a second copy of the same page through its other view");
    assert_eq!(views, Some((vec![w as u64, v as u64], true)), "the copy does not serve both views");
    assert_eq!(reads, (0x5555_0005, 0x5555_0005), "a view of the page does not read its copy");
}

#[test]
fn a_bind_queued_before_its_fills_submission_is_published_is_refused() {
    let h = harness(small_cfg());
    on(&h);
    let d = h.mem.device().clone();
    let reader = timeline_semaphore(&d, 0);
    h.mem.set_reader_timeline(reader);
    let w = window_low(64 * MIB);
    let a = h.mem.commit(Kind::GttCached, w, 4 * MIB).unwrap();
    let f = h.mem.card_begin(w as u64).unwrap();
    const KIND: &str = "card copy bound before its fill was published";
    let errors = loud::count(KIND);
    // Not recorded at all, then recorded in a submission (reader value 7) not published yet.
    let unrecorded = h.mem.card_enter(&[f.number]);
    h.mem.card_fill_recorded(f.number, 7);
    let unpublished = h.mem.card_enter(&[f.number]);
    let errors = loud::count(KIND) - errors;
    let bound = h.mem.card_views(f.number).map(|v| v.1);
    h.mem.card_evict(f.number, Evict::Room);
    h.mem.decommit(&a).unwrap();
    h.mem.set_reader_timeline(vk::Semaphore::null());
    unsafe { d.destroy_semaphore(reader, None) };
    assert_eq!(unrecorded, vec![Err(Refusal::NotPublished)]);
    assert_eq!(unpublished, vec![Err(Refusal::NotPublished)]);
    assert_eq!(errors, 2, "a refusal is a rule-32 error");
    assert_eq!(bound, Some(false), "the copy was bound in before its fill was published");
}

#[test]
fn copies_stay_within_the_limit() {
    let h = harness(small_cfg());
    REBIND.set("1").unwrap();
    LIMIT_MB.set("1").unwrap();
    assert!(h.mem.card_on());
    let w = window_low(64 * MIB);
    let a = h.mem.commit(Kind::GttCached, w, 4 * MIB).unwrap();
    let made: Vec<std::result::Result<CardFill, Refusal>> = (0..17).map(|k| h.mem.card_begin((w + k * P) as u64)).collect();
    let ok = made.iter().filter(|r| r.is_ok()).count();
    let st = h.mem.card_stats();
    for f in made.iter().flatten() {
        h.mem.card_evict(f.number, Evict::Room);
    }
    h.mem.decommit(&a).unwrap();
    LIMIT_MB.set("16").unwrap();
    assert_eq!(ok, 16, "1 MiB holds 16 copies of 64 KiB");
    assert_eq!(made[16].as_ref().err(), Some(&Refusal::NoRoom));
    assert!(st.held <= MIB, "more memory than the limit: {} bytes", st.held);
}
