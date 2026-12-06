//! Memory pressure on the game's path (remediation step 5; audit P1-11, P1-12; docs/xuma/step5-tests.md):
//! page recycling inside an allocation, the pool's limit, and what umem's budget accounting says while
//! pages come and go. A process of its own: these tests use up the pool's offset space, which every
//! other memory test of the process would then miss. Needs the GPU; never during a game run.
//! Budget *enforcement* (one authority, reclaim before overrun) is being built elsewhere (step 4): these
//! tests check only what exists and name what is missing.
#![cfg(windows)]

mod common;

use common::*;

/// The pool offset of page `number` (the ledger's backing): None if not a pool page.
fn pool_offset(number: u64) -> Option<u64> {
    match umem::ledger::lock().page(number)?.backing {
        umem::ledger::Backing::Pool(o) => Some(o),
        _ => None,
    }
}

/// P1-12 (audit): "allocate 1024 pages once, free the odd ones, allocate 512 singly: pool usage
/// unchanged". Page-granular recycling means the new pages take the freed pages' pool offsets; the
/// pool takes 64 MiB of offsets per allocation call today, released only when every page of the call
/// is freed and unmapped.
#[test]
#[ignore = "audit P1-12 (P2 after confrontation): page-granular reuse of freed pool offsets is not built; the title makes three physical allocations and recycles pages itself, so it is dormant; docs/xuma/remediation.md step 4. Kept as the specification."]
fn p1_12_freed_pages_are_recycled_page_by_page() {
    let _serial = serial();
    let _h = Harness::new(1);
    let first = allocate(1024);
    let odd: Vec<u64> = first.iter().copied().skip(1).step_by(2).collect();
    let freed: std::collections::HashSet<u64> = odd.iter().map(|&p| pool_offset(p).expect("pool page")).collect();
    free(&odd);
    let mut new = Vec::new();
    for _ in 0..odd.len() {
        new.extend(allocate(1));
    }
    let offsets: Vec<Option<u64>> = new.iter().map(|&p| pool_offset(p)).collect();
    let recycled = offsets.iter().filter(|o| o.is_some_and(|o| freed.contains(&o))).count();
    let on_sections = offsets.iter().filter(|o| o.is_none()).count();
    let even: Vec<u64> = first.iter().copied().step_by(2).collect();
    free(&even);
    free(&new);
    assert_eq!(
        (recycled, on_sections),
        (odd.len(), 0),
        "P1-12: of {} single-page allocations after freeing {} pages, {recycled} took a freed pool page, \
         {on_sections} were left on sections (pool offsets exhausted: one 64 MiB range per call)",
        new.len(),
        odd.len()
    );
}

/// P1-12 (audit): "Pool limit forced small: the call fails or counts rule-32". The pool's offset space
/// (16 GiB) is used up by single-page allocations (64 MiB of offsets each); the allocation past it must
/// be refused, as the console refuses one it cannot serve, or be a rule-32 error, never a page silently
/// placed elsewhere (a section: pagefile memory outside umem and every budget).
#[test]
fn p1_12_an_allocation_past_the_pool_is_refused_or_loud() {
    let _serial = serial();
    let _h = Harness::new(1);
    let mut taken = Vec::new();
    let mut outcome = None;
    // 16 GiB / 64 MiB = 256 calls fill the offsets; a few more to see what the next one does.
    for call in 0..300 {
        let loud = loud_total();
        let mut page = [0usize; 1];
        let mut n = 1usize;
        let ok = boxon_hle::modules::vk_hle::xmem::XMemAllocatePhysicalPages(0, &mut n, page.as_mut_ptr()) == 1;
        if !ok {
            outcome = Some(format!("call {call} refused"));
            break;
        }
        taken.push(page[0] as u64);
        if pool_offset(page[0] as u64).is_none() {
            let loud = loud_total() - loud;
            outcome = Some(format!("call {call} placed on a section, {loud} rule-32 error(s)"));
            if loud == 0 {
                free(&taken);
                panic!("P1-12: past the pool's offsets, XMemAllocatePhysicalPages succeeded with a section-backed page and no rule-32 error (call {call})");
            }
            break;
        }
    }
    free(&taken);
    println!("pool limit: {}", outcome.as_deref().unwrap_or("300 calls served by the pool"));
    assert!(outcome.is_some(), "300 single-page allocations all served by the pool: the 16 GiB offset limit is not where it was");
}

/// What umem's books say while pool pages come and go (the existing accounting, no enforcement):
/// a chunk shown through a cached CPU space is held as GTT; one shown first through a write-combined
/// space is VRAM; both go back when the allocation's last page is freed and unmapped. And the cap umem
/// is given (`TITLE_VRAM_MAX`, 3.5 GiB): shown write-combined chunks past it spill (counted) and keep
/// their bytes.
#[test]
fn pool_chunks_are_accounted_and_vram_spills_at_its_cap() {
    use umem::Kind;
    let _serial = serial();
    let h = Harness::new(1);
    let m = memory();
    let held = |k| m.budget(k).held;
    let (gtt0, vram0) = (held(Kind::GttCached), held(Kind::Vram));
    // One allocation of one chunk (1024 pages), one page shown through a cached CPU space.
    let a = h.new_pages(1);
    let gtt1 = held(Kind::GttCached);
    assert!(gtt1 >= gtt0 + (64 << 20), "a pool chunk shown for the CPU is not held as GTT ({gtt0} -> {gtt1})");
    free(&a);
    // Its section goes when its last page is freed and unmapped: the chunk is released.
    let gtt2 = held(Kind::GttCached);
    assert!(gtt2 + (64 << 20) <= gtt1, "the freed allocation's chunk is still held ({gtt1} -> {gtt2})");

    // Write-combined spaces: one page per allocation, each a chunk of its own, until VRAM spills.
    let wc = reserve(80, SPACE_WRITE_COMBINED);
    let spills0 = m.stats().spills;
    let mut pages = Vec::new();
    let mut spilled_at = None;
    for i in 0..80usize {
        let p = h.new_pages_in(wc + i * PAGE);
        pages.push(p);
        if m.stats().spills > spills0 {
            spilled_at = Some(i);
            break;
        }
    }
    let vram1 = held(Kind::Vram);
    // Every page shown so far still reads its stamp, on the CPU and the GPU.
    let mut bad = Vec::new();
    for (i, &p) in pages.iter().enumerate() {
        let at = wc + i * PAGE;
        // SAFETY: mapped read-write (write-combined: slow, correct).
        let cpu = unsafe { std::ptr::read_volatile(at as *const u64) };
        let gpu = h.gpu_read(0, at).map(|g| g.0);
        if cpu != stamp(p) || gpu != Some(stamp(p)) {
            bad.push(format!("slot {i}: CPU {cpu:#x}, GPU {gpu:x?}"));
        }
    }
    println!(
        "VRAM held {} MiB -> {} MiB over {} write-combined chunks; spill at chunk {spilled_at:?}",
        vram0 >> 20,
        vram1 >> 20,
        pages.len()
    );
    for i in 0..pages.len() {
        assert!(boxon_hle::modules::vk_hle::xmem::XMemMapPhysicalPages((wc + i * PAGE) as *mut _, 1, std::ptr::null()) as usize == wc + i * PAGE);
    }
    free(&pages);
    assert!(bad.is_empty(), "pages read wrong around the VRAM cap: {bad:?}");
    assert!(vram1 > vram0, "write-combined chunks are not in VRAM");
    assert!(spilled_at.is_some(), "80 write-combined chunks (5 GiB) shown and no spill counted: the VRAM cap is not enforced");
}
