//! Memory contract tests (docs/xuma/memory-architecture-study.md section 6.1, CONTRACTS.md C0):
//! synthetic, title-independent checks of what the memory redesign M0-M5 relies on.
//! T1 and T2 are the gate tests of the Windows/Vulkan primitives (PLAN.md "Memory redesign"):
//! if they fail on this driver, the primitives are not kept.
//! They need the GPU: never run them while a game run is in progress.
mod common;
use ash::vk;
use common::*;
use umem::*;

const PAGE: u64 = 64 * KIB;

/// A small deterministic generator (no dependency): xorshift64*.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn timeline(d: &ash::Device, v: u64) -> vk::Semaphore {
    let mut t = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(v);
    unsafe { d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut t), None).unwrap() }
}

fn record(h: &Harness, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> vk::CommandBuffer {
    let d = h.mem.device();
    unsafe {
        let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(h.pool).command_buffer_count(1)).unwrap()[0];
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        f(d, cb);
        let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        d.end_command_buffer(cb).unwrap();
        cb
    }
}

/// T1 (gate): one physical page seen at two title addresses (two section views, both imported as
/// host memory and bound in the sparse title window). Every write, CPU through either view or GPU
/// through the window at either address, is seen by every later read through every other path,
/// with only the ordering a submission gives (host writes before vkQueueSubmit; the GPU's writes
/// after its fence). Random interleavings against a model, for each memory kind.
#[test]
fn t1_alias_coherence_under_import() {
    let h = harness(small_cfg());
    if !h.mem.supports_host_alias() {
        panic!("T1 gate: the driver refuses host-pointer import of section views (no alias): the primitives cannot hold C0");
    }
    let (win, _) = h.mem.title_window().expect("T1 gate: a sparse title window");
    for kind in Kind::ALL {
        println!("  kind {kind:?}");
        let w = window_low(64 * MIB);
        let pool = h.mem.create_pool(kind, 16 * MIB, 4 * MIB).unwrap();
        let pages = 8u64;
        let (a, b) = (w, w + 32 * MIB as usize);
        h.mem.pool_view(pool, 0, pages * PAGE, a).unwrap();
        h.mem.pool_view(pool, 0, pages * PAGE, b).unwrap();
        assert!(h.mem.wait_binds(5_000_000_000));
        // A read-back area (another pool page range) the GPU copies into.
        let check = w + 48 * MIB as usize;
        h.mem.pool_view(pool, 8 * MIB, PAGE, check).unwrap();
        let mut model = vec![0u32; (pages * PAGE / 4) as usize];
        unsafe {
            for i in 0..model.len() {
                wr(a + i * 4, 0);
            }
        }
        let mut rng = Rng(0x7131_u64 ^ kind as u64);
        for step in 0..3000u32 {
            let page = rng.below(pages) as usize;
            let word = rng.below(PAGE / 4 - 64) as usize;
            let idx = page * (PAGE as usize / 4) + word;
            let at = |base: usize| base + idx * 4;
            let via = if rng.below(2) == 0 { a } else { b };
            let v = 0x5100_0000 | step;
            match rng.below(4) {
                0 => unsafe {
                    wr(at(via), v);
                    model[idx] = v;
                },
                1 => {
                    // GPU writes 64 words through the window at `via`.
                    h.gpu(|d, cb| unsafe { d.cmd_fill_buffer(cb, win, at(via) as u64, 256, v) });
                    for k in 0..64 {
                        model[idx + k] = v;
                    }
                }
                2 => {
                    // GPU reads through the window at `via` (copy to `check`), CPU compares.
                    let (cbuf, coff, _) = h.mem.gpu_address_of(check).unwrap();
                    h.gpu(|d, cb| unsafe {
                        d.cmd_copy_buffer(cb, win, cbuf, &[vk::BufferCopy { src_offset: at(via) as u64, dst_offset: coff, size: 256 }]);
                    });
                    for k in 0..64 {
                        let got = unsafe { rd(check + k * 4) };
                        assert_eq!(got, model[idx + k], "T1 gate ({kind:?}, step {step}): GPU read through {} saw a stale word", if via == a { "A" } else { "B" });
                    }
                }
                _ => {
                    let other = if via == a { b } else { a };
                    let got = unsafe { rd(at(other)) };
                    assert_eq!(got, model[idx], "T1 gate ({kind:?}, step {step}): CPU read at the other view saw a stale word");
                }
            }
        }
        h.mem.destroy_pool(pool).unwrap();
    }
}

/// T2 (gate): the GPU follows the title's order of remaps and submissions. Slots of a title range
/// are remapped at random to pages of a pool (CPU-immediate, as XMem on the console) and between
/// remaps GPU fills through the title window are submitted without waiting; each fill must land in
/// the page its slot showed when it was submitted, and no earlier fill may land in a page mapped
/// after it. Every page is then compared, through a fixed view of the whole pool, with the model.
#[test]
fn t2_rebind_order_under_load() {
    let h = harness(small_cfg());
    // As in production (vkback-bridge): binds go out on umem's sender thread, which meets each batch's
    // dependencies before vkQueueBindSparse (binds.rs).
    h.mem.start_bind_sender();
    if !h.mem.supports_host_alias() {
        panic!("T2 gate: no host alias");
    }
    let d = h.mem.device().clone();
    let (win, _) = h.mem.title_window().expect("T2 gate: a sparse title window");
    let reader = timeline(&d, 0);
    h.mem.set_reader_timeline(reader);
    let w = window_low(256 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let (pages, slots) = (64u64, 16u64);
    let canon = w + 128 * MIB as usize;
    h.mem.pool_view(pool, 0, pages * PAGE, canon).unwrap();
    unsafe {
        for p in 0..pages as usize {
            wr(canon + p * PAGE as usize, 0);
        }
    }
    let slot_at = |s: u64| w + (s * PAGE) as usize;
    let mut shown = vec![None::<u64>; slots as usize];
    let mut model = vec![0u32; pages as usize];
    let mut rng = Rng(0x72);
    let mut cbs = Vec::new();
    let mut serial = 0u64;
    for step in 0..2000u32 {
        let s = rng.below(slots);
        if rng.below(3) == 0 || shown[s as usize].is_none() {
            let p = rng.below(pages);
            h.mem.pool_view(pool, p * PAGE, PAGE, slot_at(s)).unwrap();
            shown[s as usize] = Some(p);
        }
        let v = 0x7200_0000 | step;
        let cb = record(&h, |d, cb| unsafe { d.cmd_fill_buffer(cb, win, slot_at(s) as u64, 4, v) });
        serial += 1;
        h.mem.queue_submit(h.queue, &[cb], Some((reader, serial)), vk::Fence::null()).unwrap();
        cbs.push(cb);
        model[shown[s as usize].unwrap() as usize] = v;
    }
    unsafe {
        d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[reader]).values(&[serial]), 30_000_000_000).expect("T2: the fills completed");
    }
    assert!(h.mem.wait_binds(10_000_000_000));
    let mut wrong = Vec::new();
    for p in 0..pages as usize {
        let got = unsafe { rd(canon + p * PAGE as usize) };
        if got != model[p] {
            wrong.push((p, model[p], got));
        }
    }
    assert!(wrong.is_empty(), "T2 gate: {} of {pages} pages hold another fill than the title's order gives (page, want, got): {:x?}", wrong.len(), &wrong[..wrong.len().min(8)]);
    unsafe { d.free_command_buffers(h.pool, &cbs) };
    h.mem.set_reader_timeline(vk::Semaphore::null());
    h.mem.destroy_pool(pool).unwrap();
    unsafe { d.destroy_semaphore(reader, None) };
}

/// T3 (C0, console semantics): a GPU write recorded while address A showed page P1 and submitted
/// after the title remapped A to P2 (CPU-immediate) lands in P2, as on the console whose GPU
/// translates addresses when it executes; P1 keeps the bytes the CPU put there. The renderer's
/// recorded-work reservation (`reader_reserve`) must not make the remap wait for the very submission
/// that waits for the remap (a cycle).
#[test]
fn t3_recorded_then_remapped_then_submitted() {
    let h = harness(small_cfg());
    // As in production (vkback-bridge): binds go out on umem's sender thread, which meets each batch's
    // dependencies before vkQueueBindSparse (binds.rs).
    h.mem.start_bind_sender();
    if !h.mem.supports_host_alias() {
        panic!("T3: no host alias");
    }
    let d = h.mem.device().clone();
    let (win, _) = h.mem.title_window().unwrap();
    let reader = timeline(&d, 0);
    h.mem.set_reader_timeline(reader);
    let w = window_low(64 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 16 * MIB, 4 * MIB).unwrap();
    let canon = w + 32 * MIB as usize;
    h.mem.pool_view(pool, 0, 2 * PAGE, canon).unwrap();
    let a = w;
    h.mem.pool_view(pool, 0, PAGE, a).unwrap(); // A shows P1
    unsafe {
        wr(canon, 0x1111_1111);
        wr(canon + PAGE as usize, 0x2222_2222);
    }
    h.mem.reader_reserve(1);
    let cb = record(&h, |d, cb| unsafe { d.cmd_fill_buffer(cb, win, a as u64, 4, 0x3333_3333) });
    h.mem.pool_view(pool, PAGE, PAGE, a).unwrap(); // A shows P2 now
    h.mem.queue_submit(h.queue, &[cb], Some((reader, 1)), vk::Fence::null()).unwrap();
    unsafe {
        d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[reader]).values(&[1]), 10_000_000_000)
            .expect("T3: the submission completed (no cycle between the remap and the recorded work)");
        assert_eq!(rd(canon), 0x1111_1111, "T3: P1, unmapped from A before the submission, was written");
        assert_eq!(rd(canon + PAGE as usize), 0x3333_3333, "T3: the write did not land in the page A showed at execution");
        d.free_command_buffers(h.pool, &[cb]);
    }
    h.mem.set_reader_timeline(vk::Semaphore::null());
    h.mem.destroy_pool(pool).unwrap();
    unsafe { d.destroy_semaphore(reader, None) };
}

/// T7 (C4): memory freed by the title while submitted GPU work still reads it is not given to a new
/// owner before that work completed. A piece smaller than a chunk is decommitted while a gated copy
/// reads it; new commits of the same size are made and filled by the CPU; then the copy runs and
/// must read the old bytes. Expected to fail on today's code (study 2.2: pieces reused at once).
#[test]
fn t7_reuse_with_work_in_flight() {
    let h = harness(small_cfg());
    // As in production (vkback-bridge): binds go out on umem's sender thread, which meets each batch's
    // dependencies before vkQueueBindSparse (binds.rs).
    h.mem.start_bind_sender();
    let d = h.mem.device().clone();
    let reader = timeline(&d, 0);
    let gate = timeline(&d, 0);
    h.mem.set_reader_timeline(reader);
    let w = window_low(64 * MIB);
    let keep = h.mem.commit(Kind::GttCached, w + 60 * MIB as usize, PAGE).unwrap(); // the chunk stays alive
    let a = h.mem.commit(Kind::GttCached, w, PAGE).unwrap();
    let dst = h.mem.commit(Kind::GttCached, w + 40 * MIB as usize, PAGE).unwrap();
    unsafe {
        for i in 0..16 {
            wr(w + i * 4, 0xA0A0_0000 + i as u32);
            wr(dst.addr + i * 4, 0);
        }
        let (sb, so, _) = h.mem.gpu_address_of(a.addr).unwrap();
        let (db, d_o, _) = h.mem.gpu_address_of(dst.addr).unwrap();
        // Recorded against A's piece directly (a backing resolved at record time, as in-place images are).
        let (mem_a, off_a, _, _) = h.mem.memory_of(a.addr).unwrap();
        let _ = (mem_a, off_a);
        let cb = record(&h, |d, cb| d.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: so, dst_offset: d_o, size: 64 }]));
        let (bt, bv) = h.mem.bind_wait().unwrap_or((gate, 0));
        let (ws, wv) = ([gate, bt], [1u64, bv]);
        let st = [vk::PipelineStageFlags::ALL_COMMANDS; 2];
        let (ss, sv) = ([reader], [1u64]);
        let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
        let cbs = [cb];
        d.queue_submit(h.queue, &[vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&st).signal_semaphores(&ss).push_next(&mut tsi)], vk::Fence::null()).unwrap();
        h.mem.reader_submitted(1);
        h.mem.decommit(&a).unwrap();
        // New owners of the same size elsewhere: a piece reused at once would now be theirs.
        let mut news = Vec::new();
        for k in 0..8usize {
            let at = w + (8 + k) * MIB as usize;
            let n = h.mem.commit(Kind::GttCached, at, PAGE).unwrap();
            for i in 0..16 {
                wr(at + i * 4, 0xBEEF_0000 + i as u32);
            }
            news.push(n);
        }
        let reused = news.iter().any(|n| h.mem.memory_of(n.addr).map(|m| (m.0, m.1)) == Some((mem_a, off_a)));
        d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate).value(1)).unwrap();
        d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[reader]).values(&[1]), 10_000_000_000).unwrap();
        let got = rd(dst.addr + 8);
        d.free_command_buffers(h.pool, &cbs);
        for n in &news {
            h.mem.decommit(n).unwrap();
        }
        h.mem.decommit(&dst).unwrap();
        h.mem.decommit(&keep).unwrap();
        h.mem.set_reader_timeline(vk::Semaphore::null());
        d.destroy_semaphore(reader, None);
        d.destroy_semaphore(gate, None);
        assert!(!reused, "T7 (C4): the freed piece was given to a new owner while submitted work still read it");
        assert_eq!(got, 0xA0A0_0002, "T7 (C4): the in-flight copy read another owner's bytes");
    }
}
