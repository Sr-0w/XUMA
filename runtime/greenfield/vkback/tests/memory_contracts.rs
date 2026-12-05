//! Memory contract tests at the renderer's level (docs/xuma/memory-architecture-study.md section
//! 6.1, CONTRACTS.md C0): T5 (in-place image across a remap), T6 (derived-object invalidation at
//! stream position) and T13 (Present back-pressure, as an executable specification).
//! Synthetic and title-independent. T5 and T6 need the GPU: never run them while a game run is in
//! progress.
//!
//! What is real here and what is a model. Real: umem (`umem::Memory`, pools, views, the sparse
//! title window, the unmap watch), vkback's device (`vkback::dev::Dev::from_umem`) and its one
//! submission path (`Dev::submit` -> `dev::submit_on` -> `Memory::queue_submit`), and the Vulkan
//! calls vkback makes for an image bound in place (the create info, memory and layout checks of
//! `imgmake.rs::make_linear_in_place`) and for an unordered clear (`clear.rs`: a colour clear in
//! `GENERAL`). A model: the renderer's stream processing (`Renderer` below), because
//! `VulkanBackend` cannot be made without a capture, the shader tools and a live event stream, and
//! its in-place and invalidation methods are `pub(crate)`. The model applies today's rule, read in
//! `live.rs` (`Call::Execute`: `title_unmapped()` first, then the lists are recorded and
//! submitted) and `imgmake.rs` (`drop_unmapped_in_place`, an image named again is made over the
//! memory there now). Tests that depend on the model are `#[ignore]`d with that reason; run them
//! with `--ignored`. The hook that would let them drive the real backend is in each reason.

use ash::vk;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};
use umem::{Config, Kind, Memory, Pool, KIB, MIB};
use vkback::dev::Dev;

const PAGE: u64 = 64 * KIB;
const PG: usize = PAGE as usize;
/// The test image: 64x64 RGBA8, 256-byte rows as the console's linear textures (16 KiB).
const SIDE: u32 = 64;
const IMG_BYTES: u64 = (SIDE * SIDE * 4) as u64;
const IMG_WORDS: usize = (SIDE * SIDE) as usize;

static GPU_TESTS: Mutex<()> = Mutex::new(());

struct H {
    dev: Dev,
    mem: Arc<Memory>,
    win: vk::Buffer,
    /// The renderer's timeline (`VulkanBackend::timeline`): one value per submission.
    timeline: vk::Semaphore,
    _guard: MutexGuard<'static, ()>,
}

fn harness() -> H {
    let guard = GPU_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = Config { chunk_size: 16 * MIB, vram_headroom: 256 * MIB, log: Arc::new(|s| println!("    [log] {s}")), ..Default::default() };
    let mem = Arc::new(Memory::new(cfg).expect("Memory::new"));
    // As the game (vkback-bridge): sparse binds go out on umem's sender thread.
    mem.start_bind_sender();
    let dev = Dev::from_umem(mem.clone()).expect("Dev::from_umem");
    let (win, _) = mem.title_window().expect("a sparse title window");
    let mut t = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
    let timeline = unsafe { dev.dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut t), None).unwrap() };
    mem.set_reader_timeline(timeline);
    mem.reader_reserve(1);
    H { dev, mem, win, timeline, _guard: guard }
}

impl Drop for H {
    fn drop(&mut self) {
        unsafe {
            self.dev.dev.device_wait_idle().ok();
            self.mem.set_reader_timeline(vk::Semaphore::null());
            self.dev.dev.destroy_semaphore(self.timeline, None);
            self.dev.dev.destroy_command_pool(self.dev.pool, None);
        }
        self.dev.keep = None;
        // umem's sender thread upgrades its weak reference for a moment: wait until this is the last one.
        while Arc::strong_count(&self.mem) > 1 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Reserved title address space of `len` bytes below the title window's end.
fn window_low(len: u64) -> usize {
    for i in 0..56usize {
        let at = 0x2_0000_0000 + ((i + std::process::id() as usize) % 56) * 0x8000_0000;
        if at + len as usize <= 1usize << umem::TITLE_ADDRESS_BITS {
            if let Ok(a) = umem::reserve(Some(at), len) {
                return a;
            }
        }
    }
    panic!("no free title address range of {len:#x} bytes");
}

unsafe fn rd(a: usize) -> u32 {
    unsafe { std::ptr::read_volatile(a as *const u32) }
}
unsafe fn wr(a: usize, v: u32) {
    unsafe { std::ptr::write_volatile(a as *mut u32, v) }
}

/// `words` words at `at`: `tag | index`.
fn fill_words(at: usize, words: usize, tag: u32) {
    for i in 0..words {
        unsafe { wr(at + i * 4, tag | i as u32) };
    }
}

/// How many of `words` words at `at` are not `tag | index`, and the first that is not.
fn wrong_words(at: usize, words: usize, tag: u32) -> (usize, Option<(usize, u32)>) {
    let mut first = None;
    let mut n = 0;
    for i in 0..words {
        let got = unsafe { rd(at + i * 4) };
        if got != tag | i as u32 {
            n += 1;
            first.get_or_insert((i, got));
        }
    }
    (n, first)
}

/// The renderer as far as these tests need it: lists recorded, images bound in place over title
/// memory, and the processing of an Execute with today's rule for derived objects.
struct Renderer<'a> {
    h: &'a H,
    /// `VulkanBackend::serial`: the timeline value of the last submission.
    serial: u64,
    /// `VulkanBackend::in_place_at` / `in_place`: title address -> (image, bytes).
    in_place: BTreeMap<u64, (vk::Image, u64)>,
    /// Images dropped, destroyed at the end (vkback: once the timeline passed their last use).
    retired: Vec<vk::Image>,
    /// Setup commands of images made since the last Execute (`record_setup`), submitted ahead of its lists.
    setup: Vec<vk::CommandBuffer>,
    lists: Vec<vk::CommandBuffer>,
    /// Ranges umem reported unmapped or remapped, as drained at Executes.
    drained: Vec<(u64, u64)>,
}

impl<'a> Renderer<'a> {
    fn new(h: &'a H) -> Self {
        // The timeline goes on from where an earlier renderer on this device left it.
        let serial = unsafe { h.dev.dev.get_semaphore_counter_value(h.timeline) }.expect("the timeline's value");
        Renderer { h, serial, in_place: BTreeMap::new(), retired: vec![], setup: vec![], lists: vec![], drained: vec![] }
    }

    /// A recorded command buffer (not submitted): a title list as vkback holds it before its Execute.
    fn record(&mut self, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> vk::CommandBuffer {
        let h = self.h;
        let d = &h.dev.dev;
        unsafe {
            let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(h.dev.pool).command_buffer_count(1)).unwrap()[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            f(d, cb);
            let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_READ);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            d.end_command_buffer(cb).unwrap();
            self.lists.push(cb);
            cb
        }
    }

    /// The image bound in place over the title memory at `address` (`make_linear_in_place`: same
    /// create info, same fit checks, bound to umem's memory at the page's offset, its contents kept
    /// by a PREINITIALIZED -> GENERAL transition). The one already there if any. `None`: the driver
    /// does not take the layout (vkback would then fill a copy instead).
    fn image_at(&mut self, address: u64) -> Option<vk::Image> {
        if let Some(&(image, _)) = self.in_place.get(&address) {
            return Some(image);
        }
        let h = self.h;
        let d = &h.dev.dev;
        let (mem, off, remaining, ty) = h.mem.memory_in_place(address as usize, IMG_BYTES)?;
        let ci = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: SIDE, height: SIDE, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST)
            .initial_layout(vk::ImageLayout::PREINITIALIZED);
        unsafe {
            let image = d.create_image(&ci, None).ok()?;
            let layout = d.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, array_layer: 0 });
            let req = d.get_image_memory_requirements(image);
            let fits = layout.offset == 0 && layout.row_pitch == u64::from(SIDE) * 4 && req.memory_type_bits & (1 << ty) != 0 && off % req.alignment.max(1) == 0 && req.size <= remaining;
            if !fits || d.bind_image_memory(image, mem, off).is_err() {
                println!("    in place refused: pitch {} offset {} type bits {:#x} (type {ty}) align {:#x} size {}/{remaining}", layout.row_pitch, layout.offset, req.memory_type_bits, req.alignment, req.size);
                d.destroy_image(image, None);
                return None;
            }
            let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(h.dev.pool).command_buffer_count(1)).unwrap()[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            let b = vk::ImageMemoryBarrier::default()
                .image(image)
                .old_layout(vk::ImageLayout::PREINITIALIZED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ)
                .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1));
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
            d.end_command_buffer(cb).unwrap();
            self.setup.push(cb);
            umem::watch_unmaps();
            self.in_place.insert(address, (image, IMG_BYTES));
            Some(image)
        }
    }

    /// `title_unmapped` (imgmake.rs), today's rule: images bound in place over a title range umem
    /// unmapped or remapped since the last call go.
    fn title_unmapped(&mut self) {
        let ranges = umem::take_unmapped();
        for &(s, n) in &ranges {
            let hit: Vec<u64> = self.in_place.range(s.saturating_sub(64 << 20)..s + n).filter(|&(&at, &(_, len))| at + len > s).map(|(&at, _)| at).collect();
            for at in hit {
                let (image, _) = self.in_place.remove(&at).unwrap();
                self.retired.push(image);
            }
        }
        self.drained.extend(ranges);
    }

    /// Submits the setup commands and `lists` as one submission (`Dev::submit`); its timeline value.
    fn submit(&mut self, lists: &[vk::CommandBuffer]) -> u64 {
        let mut cbs = std::mem::take(&mut self.setup);
        cbs.extend_from_slice(lists);
        self.serial += 1;
        self.h.dev.submit(&cbs, Some((self.h.timeline, self.serial)), vk::Fence::null()).expect("submit");
        // What is recorded from now on signals at most the next value (`bump_serial`).
        self.h.mem.reader_reserve(self.serial + 1);
        self.serial
    }

    fn wait(&self, serial: u64) {
        unsafe { self.h.dev.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.h.timeline]).values(&[serial]), 60_000_000_000) }.expect("the submission completed");
    }
}

impl Drop for Renderer<'_> {
    fn drop(&mut self) {
        let h = self.h;
        let d = &h.dev.dev;
        unsafe {
            d.device_wait_idle().ok();
            for (_, (image, _)) in std::mem::take(&mut self.in_place) {
                d.destroy_image(image, None);
            }
            for image in self.retired.drain(..) {
                d.destroy_image(image, None);
            }
            if !self.lists.is_empty() {
                d.free_command_buffers(h.dev.pool, &self.lists);
            }
        }
    }
}

fn image_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}

/// Copies the whole test image into the title window at `to`.
fn copy_image_out(d: &ash::Device, cb: vk::CommandBuffer, image: vk::Image, win: vk::Buffer, to: usize) {
    let region = vk::BufferImageCopy::default()
        .buffer_offset(to as u64)
        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
        .image_extent(vk::Extent3D { width: SIDE, height: SIDE, depth: 1 });
    unsafe { d.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::GENERAL, win, &[region]) };
}

struct Scene {
    pool: Pool,
    /// A fixed view of the first 16 pool pages (for checks), and where title addresses A and B are.
    canon: usize,
    a: usize,
    b: usize,
    /// Read-back area (4 pages) and scratch (16 MiB of GPU busy work).
    out: usize,
    scratch: usize,
}

const SCRATCH: u64 = 16 * MIB;

fn scene(h: &H) -> Scene {
    let w = window_low(256 * MIB);
    let pool = h.mem.create_pool(Kind::GttCached, 64 * MIB, 4 * MIB).unwrap();
    let s = Scene { pool, a: w, b: w + 8 * MIB as usize, canon: w + 32 * MIB as usize, out: w + 64 * MIB as usize, scratch: w + 128 * MIB as usize };
    h.mem.pool_view(pool, 0, 16 * PAGE, s.canon).unwrap();
    h.mem.pool_view(pool, 4 * MIB, 4 * PAGE, s.out).unwrap();
    h.mem.pool_view(pool, 16 * MIB, SCRATCH, s.scratch).unwrap();
    unsafe { std::ptr::write_bytes(s.out as *mut u8, 0, 4 * PG) };
    s
}

/// GPU work that takes a while (keeps a submission in flight): fills of the scratch range.
fn busy(d: &ash::Device, cb: vk::CommandBuffer, win: vk::Buffer, s: &Scene, times: u32) {
    for i in 0..times {
        unsafe { d.cmd_fill_buffer(cb, win, s.scratch as u64, SCRATCH, i) };
    }
}

/// T5, the fact it rests on (C1 "every view of a page, an image bound in place included, reads
/// and writes that page"; study 2.6 "the in-place image is created without an external-memory
/// chain while host-imported memory is bound to it: to be checked"): an image bound in place over
/// a title page is that page. The GPU reads through the image what the CPU wrote at the address;
/// an unordered clear of the image is read by the CPU at the address and at an alias of the page.
/// Not a model: only umem, vkback's device and submission path, and the driver.
#[test]
fn t5_gate_an_image_in_place_is_the_title_page() {
    let h = harness();
    if !h.mem.supports_host_alias() {
        panic!("T5 gate: no host alias");
    }
    let s = scene(&h);
    let mut r = Renderer::new(&h);
    h.mem.pool_view(s.pool, 0, PAGE, s.a).unwrap();
    h.mem.pool_view(s.pool, 0, PAGE, s.b).unwrap();
    fill_words(s.a, IMG_WORDS, 0x5100_0000);
    let Some(image) = r.image_at(s.a as u64) else {
        println!("  T5 gate skipped: this driver does not take the in-place layout (vkback fills a copy then)");
        return;
    };
    let (win, out) = (h.win, s.out);
    let l = r.record(|d, cb| copy_image_out(d, cb, image, win, out));
    let v = r.submit(&[l]);
    r.wait(v);
    let (n, first) = wrong_words(s.out, IMG_WORDS, 0x5100_0000);
    assert_eq!(n, 0, "T5 gate (C1): the GPU read through the in-place image other bytes than the CPU wrote at its address ({n} of {IMG_WORDS} words; first (index, value) {first:x?})");
    let l = r.record(|d, cb| unsafe { d.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [1.0, 0.0, 1.0, 0.0] }, &[image_range()]) });
    let v = r.submit(&[l]);
    r.wait(v);
    let cleared = |at: usize| (0..IMG_WORDS).filter(|i| unsafe { rd(at + i * 4) } == 0x00ff_00ff).count();
    assert_eq!(cleared(s.a), IMG_WORDS, "T5 gate (C1): the CPU does not read at the address what the GPU cleared through the in-place image");
    assert_eq!(cleared(s.b), IMG_WORDS, "T5 gate (C1): an alias of the page does not show the clear");
    drop(r);
    h.mem.destroy_pool(s.pool).unwrap();
}

/// T5 (C0 "derived objects are invalidated at the transaction's position"; study 2.2 "an
/// unordered-access write through an in-place image reaches the physical page even after the
/// title gave the address other pages"): an unordered clear is recorded on an image bound in
/// place over page P at address A. Before the list is executed the title unviews A, views P at B
/// and writes a pattern there (P has a new owner). Then the Execute comes and the list is
/// submitted. B's pattern must be intact: the clear was aimed at A, which no longer shows P.
/// Expected to fail before M4: the image holds the physical memory, not the address; the drain at
/// the Execute drops the image from the registers but the recorded clear still runs.
#[test]
#[ignore = "drives a model of vkback's Execute processing (live.rs: title_unmapped, then record and submit) on the real umem, device and submission path. Hook needed to run on the real backend: a test constructor of VulkanBackend over a umem device with no capture, and its in-place and Execute entry points reachable from a test (see the report)"]
fn t5_in_place_image_across_a_remap() {
    let h = harness();
    if !h.mem.supports_host_alias() {
        panic!("T5: no host alias");
    }
    let s = scene(&h);
    let mut r = Renderer::new(&h);
    h.mem.pool_view(s.pool, 0, PAGE, s.a).unwrap(); // A shows P
    fill_words(s.a, IMG_WORDS, 0x5200_0000);
    let Some(image) = r.image_at(s.a as u64) else {
        println!("  T5 skipped: this driver does not take the in-place layout");
        return;
    };
    // The image exists on the GPU (its setup went with an earlier Execute).
    let v = r.submit(&[]);
    r.wait(v);
    // The title's list: an unordered clear of the image.
    let list = r.record(|d, cb| unsafe { d.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [1.0, 0.0, 1.0, 0.0] }, &[image_range()]) });
    // The title moves P from A to B and writes it there.
    h.mem.unview(s.a, PAGE).unwrap();
    h.mem.pool_view(s.pool, 0, PAGE, s.b).unwrap();
    fill_words(s.b, IMG_WORDS, 0x5500_0000);
    // The Execute: today's rule, then the list goes to the GPU.
    r.title_unmapped();
    let told = r.drained.iter().any(|&(at, n)| at <= s.a as u64 && s.a as u64 + PAGE <= at + n);
    let dropped = !r.in_place.contains_key(&(s.a as u64));
    let v = r.submit(&[list]);
    r.wait(v);
    let (n, first) = wrong_words(s.b, IMG_WORDS, 0x5500_0000);
    drop(r);
    h.mem.destroy_pool(s.pool).unwrap();
    assert_eq!(n, 0, "T5 (C0 derived objects, study 2.2): an unordered clear recorded on an in-place image over A before the title moved its page to B ran after the move and overwrote {n} of {IMG_WORDS} words of the pattern the new owner wrote at B (first (index, value) {first:x?}); umem reported the unmap of A at the Execute: {told}, image dropped from the registers then: {dropped}");
}

/// T6 (C0 "a transaction takes effect for the GPU between the submissions that hold events before
/// and after it; derived objects are invalidated at the transaction's position"; C5; study 2.3,
/// 4.3): an image bound in place and a buffer view (the title window at the address, resolved at
/// slot write: `locate_span`) over a title page at A. The title's stream is: Execute E1 (reads
/// both), remap of A from page P1 to page P2, Execute E2 (reads both). E1 must see P1 through
/// both objects and E2 must see P2.
/// Two timings of the same stream:
/// 1. the renderer in step with the title: E1 is submitted before the title's remap call;
/// 2. the renderer behind the title (`Present` never blocks, study 2.7): the title's remap call
///    happens on the CPU before the renderer has processed E1.
/// Expected to fail before M2/M4 in timing 2: the remap is not a stream event, so E1, processed
/// after it, finds the image dropped and made again over P2 and the window already rebound.
/// Timing 1 rests on umem's order between a rebind and the work submitted before it (gate T2):
/// where a rebind takes effect before that work has run, E1 reads P2 through the buffer view.
/// The third derived object of the study's T6, an RT structure whose geometry inputs are
/// remapped, is not built here (it needs the ray-query pipeline): specified in the report.
#[test]
#[ignore = "drives a model of vkback's Execute processing (live.rs: title_unmapped, then record and submit; an in-place image named again is made over the memory there now) on the real umem, device and submission path. Hook needed: as for T5, plus a stream position on umem's remap calls (the M2 transaction interface)"]
fn t6_derived_objects_follow_the_stream_position() {
    let h = harness();
    if !h.mem.supports_host_alias() {
        panic!("T6: no host alias");
    }
    let s = scene(&h);
    let mut bad = Vec::new();
    for behind in [false, true] {
        let mut r = Renderer::new(&h);
        // P1 = pool page 0 at A; P2 = pool page 1, filled through the fixed view.
        let _ = h.mem.unview(s.a, PAGE);
        h.mem.pool_view(s.pool, 0, PAGE, s.a).unwrap();
        let (x1, x2) = if behind { (0x6300_0000, 0x6400_0000) } else { (0x6100_0000, 0x6200_0000) };
        fill_words(s.a, IMG_WORDS, x1);
        fill_words(s.canon + PG, IMG_WORDS, x2);
        unsafe { std::ptr::write_bytes(s.out as *mut u8, 0, 4 * PG) };
        // The buffer view: resolved once, when the title wrote the slot.
        let view = h.mem.locate_span(s.a, IMG_BYTES).expect("A is title memory");
        let (win, out) = (h.win, s.out);
        // What an Execute does in the renderer: today's rule for derived objects, the image named
        // by the list (made if it is not there), the list recorded and submitted.
        let execute = |r: &mut Renderer, slot: usize, wait_work: bool| -> Option<u64> {
            r.title_unmapped();
            let image = r.image_at(s.a as u64)?;
            let l = r.record(|d, cb| {
                if wait_work {
                    busy(d, cb, win, &s, 24);
                }
                copy_image_out(d, cb, image, win, out + slot * PG);
                unsafe { d.cmd_copy_buffer(cb, view.buffer, win, &[vk::BufferCopy { src_offset: view.offset, dst_offset: (out + (slot + 1) * PG) as u64, size: IMG_BYTES }]) };
            });
            Some(r.submit(&[l]))
        };
        let remap = || h.mem.pool_view(s.pool, PAGE, PAGE, s.a).unwrap();
        let last = if behind {
            // The title: E1 enqueued, remap (CPU-immediate), E2 enqueued. The renderer: E1, E2.
            remap();
            let Some(_) = execute(&mut r, 0, false) else {
                println!("  T6 skipped: this driver does not take the in-place layout");
                return;
            };
            execute(&mut r, 2, false).unwrap()
        } else {
            // E1 submitted (still running on the GPU), then the remap, then E2.
            let Some(_) = execute(&mut r, 0, true) else {
                println!("  T6 skipped: this driver does not take the in-place layout");
                return;
            };
            remap();
            execute(&mut r, 2, false).unwrap()
        };
        r.wait(last);
        let timing = if behind { "renderer behind the title" } else { "renderer in step" };
        for (slot, what, want, page) in [(0, "E1 (before the remap) through the in-place image", x1, "P1"), (1, "E1 (before the remap) through the buffer view", x1, "P1"), (2, "E2 (after the remap) through the in-place image", x2, "P2"), (3, "E2 (after the remap) through the buffer view", x2, "P2")] {
            let (n, first) = wrong_words(s.out + slot * PG, IMG_WORDS, want);
            if n > 0 {
                let other = if want == x1 { x2 } else { x1 };
                let saw = match first {
                    Some((i, got)) if got == other | i as u32 => "the other page's bytes".to_string(),
                    Some((i, got)) => format!("word {i} = {got:#x}"),
                    None => String::new(),
                };
                bad.push(format!("{timing}: {what} did not read {page} ({n} of {IMG_WORDS} words; {saw})"));
            }
        }
        drop(r);
    }
    h.mem.destroy_pool(s.pool).unwrap();
    assert!(bad.is_empty(), "T6 (C0 stream order of transitions and derived objects, C5): {} of 8 reads saw the wrong page:\n  {}", bad.len(), bad.join("\n  "));
}

// ---------------------------------------------------------------------------------------------
// T13: Present back-pressure (executable specification)
// ---------------------------------------------------------------------------------------------

/// What `Present` has to be for the title (C0/C6 as rewritten by study 4.4: "the return of
/// `Present` means the GPU is within the console's swap depth of the title"). The intended
/// interface of the M3 progress contract, as small as the test needs it.
trait PresentGate: Sync {
    /// The title's `Present` of frame `frame` (1, 2, ...): returns when the title may go on.
    fn present(&self, frame: u64);
    /// The renderer: every submission up to the end of `frame` has completed on the GPU.
    fn completed(&self, frame: u64);
}

/// Today's behaviour (boxon-gpu-vk `queue.rs::present`: records the call and returns; vkback's
/// live `lag_limit` is `u64::MAX` in the game, vkback-bridge `lib.rs:529`).
struct ReturnsAtOnce;
impl PresentGate for ReturnsAtOnce {
    fn present(&self, _frame: u64) {}
    fn completed(&self, _frame: u64) {}
}

/// The contract's reference: `present(n)` returns once frame `n - depth` has completed.
struct BoundedLag {
    depth: u64,
    done: Mutex<u64>,
    moved: std::sync::Condvar,
}
impl PresentGate for BoundedLag {
    fn present(&self, frame: u64) {
        let mut done = self.done.lock().unwrap();
        while frame > *done + self.depth {
            done = self.moved.wait(done).unwrap();
        }
    }
    fn completed(&self, frame: u64) {
        *self.done.lock().unwrap() = frame;
        self.moved.notify_all();
    }
}

/// A title that never waits presents `frames` frames as fast as `Present` lets it, against a
/// renderer that completes one frame every `frame_time`; the largest lag (frames presented and
/// not completed) seen when a `Present` returns.
fn largest_lag(gate: &dyn PresentGate, frames: u64, frame_time: std::time::Duration) -> u64 {
    let completed = std::sync::atomic::AtomicU64::new(0);
    let presented = std::sync::atomic::AtomicU64::new(0);
    let mut worst = 0;
    std::thread::scope(|s| {
        let (completed, presented) = (&completed, &presented);
        s.spawn(move || {
            // The renderer: frame n completes `frame_time` after it could start.
            for n in 1..=frames {
                while presented.load(std::sync::atomic::Ordering::Acquire) < n {
                    std::thread::yield_now();
                }
                std::thread::sleep(frame_time);
                completed.store(n, std::sync::atomic::Ordering::Release);
                gate.completed(n);
            }
        });
        for n in 1..=frames {
            presented.store(n, std::sync::atomic::Ordering::Release);
            gate.present(n);
            worst = worst.max(n - completed.load(std::sync::atomic::Ordering::Acquire));
        }
    });
    worst
}

/// T13 (C6 as rewritten, study 1.7 "`Present` returns at once and the renderer may lag without
/// bound", 4.4): a producer that never waits; the lag at the return of `Present` stays within the
/// swap depth. The depth the title expects is still to be read from its present path
/// (memory-ledger.md section 1); 2 is used here.
/// The reference gate passes, which checks the test itself. The real `Present` cannot be called
/// from a test: it is an `extern "system"` method of the title's queue object that records an
/// event into the live recorder's global state (boxon-gpu-vk `queue.rs::present`,
/// `record::at_present`, `vklive::frame_presented`), and the renderer's progress is another
/// process-wide state (`umem::gpu_done_frame`). The model of today's behaviour stands in for it
/// and fails.
#[test]
#[ignore = "specification: runs on a model of today's Present (returns at once). Hook needed: the present path's wait as a value of its own (a `PresentGate` with `present(frame)` and `completed(frame)`) that queue.rs::present calls and the renderer's timeline feeds, so this test takes the real one"]
fn t13_present_back_pressure() {
    const DEPTH: u64 = 2;
    let frame_time = std::time::Duration::from_millis(2);
    let reference = BoundedLag { depth: DEPTH, done: Mutex::new(0), moved: std::sync::Condvar::new() };
    let lag = largest_lag(&reference, 200, frame_time);
    assert!(lag <= DEPTH, "T13: the reference gate let the title get {lag} frames ahead (bound {DEPTH}): the test is wrong");
    let lag = largest_lag(&ReturnsAtOnce, 200, frame_time);
    assert!(lag <= DEPTH, "T13 (C6, study 1.7): a title that never waits got {lag} frames ahead of the GPU at the return of Present; the bound is the swap depth, {DEPTH}");
}
