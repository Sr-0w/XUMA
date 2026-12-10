//! Memory contract tests at the renderer's level (docs/xuma/memory-architecture-study.md section
//! 6.1, CONTRACTS.md C0): T5 (in-place image across a remap), T6 (derived-object invalidation at
//! stream position) and T13 (Present back-pressure, as an executable specification).
//! Synthetic and title-independent. T5 and T6 need the GPU: never run them while a game run is in
//! progress.
//!
//! What is real here. umem (`umem::Memory`, pools, views, the sparse title window), the page ledger
//! (`umem::ledger`) and the derived-object registry (`umem::derived`), and vkback's renderer itself:
//! a `VulkanBackend` made as the game makes it (`VulkanBackend::with_dev` over a umem device and
//! title memory, live) and driven through its production entry points: the `Backend` trait
//! (`create_object`, `tick`, `begin_list`, `copy_texture_region`, `copy_buffer_region`, `end_list`,
//! `submit`) and `derived_reach`, which the live loop calls at each Execute before the submission's
//! slots and lists (`live.rs`). Nothing of the renderer is modelled.
//!
//! What stands in for another component. The title's memory calls: `Title` below does what xmem
//! does for `XMemAllocatePhysicalPages` / `XMemMapPhysicalPages` / unmap (the ledger transaction
//! and umem's view, in xmem's order), because boxon-hle is not a dependency of this crate. The live
//! loop's event decoding: the tests call the backend as `live.rs` does for the events of their
//! stream (an object made alive when an event names it, `tick` with the event's sequence number).
//!
//! T5's gate (`t5_gate_...`) keeps its own small harness: it checks a driver fact, below vkback.
//!
//! Not here yet: T6 with the renderer *behind* the title (the remap made on the CPU before the
//! renderer handled the Execute sent before it). It needs `ledger::Transition::stream` and the
//! stream-ordered rebind of the title window (M2); the registry's side of it is unit-tested in
//! `umem/src/derived.rs` (`changes_wait_for_the_owners_position`). T6's RT part (a structure whose
//! geometry is remapped) needs the ray-query device path and build records; the registry's rule for
//! build inputs is in `hwrt.rs`/`derived.rs` and is not exercised on a GPU here.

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
/// The console layout of the tests' textures: linear for one layer (an image in place where the
/// driver takes it), else the swizzled mode SW_4KB_S, which needs a conversion: a copy. (Since E3
/// S5 linear textures with layers are in place too.) Texel (0, 0) of layer 0 is at the texture's
/// address in both.
fn copy_layout(layers: u16) -> u32 {
    if layers > 1 { 0x100 | 5 } else { 1 }
}

/// `tag | index` for each texel of `layers` layers of `SIDE` x `SIDE` RGBA8 (layer after layer),
/// written at `at` in the swizzled layout of `copy_layout`: the texture's detiled contents are
/// then the pattern `fill_words` writes for a linear one.
fn fill_words_swizzled(at: usize, layers: u16, tag: u32) {
    use frame::tiling::{Dimension, Swizzle, Texture, TextureDesc};
    let t = Texture::new(&TextureDesc { dimension: Dimension::Tex2d, width: SIDE, height: SIDE, depth_or_array: u32::from(layers), mips: 1, format: RGBA8, samples: 1, swizzle: Swizzle(5) }).expect("the console layout of the test texture");
    let l = &t.planes[0].layout;
    let mut tiled = vec![0u8; l.size as usize];
    for layer in 0..u32::from(layers) {
        let base = layer as usize * IMG_WORDS;
        let linear: Vec<u8> = (0..IMG_WORDS).flat_map(|i| (tag | (base + i) as u32).to_le_bytes()).collect();
        l.tile(&mut tiled, 0, layer, &linear, SIDE as usize * 4, IMG_BYTES as usize).expect("tiling the test pattern");
    }
    unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), at as *mut u8, tiled.len()) };
}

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

/// T5's gate only: command buffers and an image bound in place with vkback's create info, on
/// vkback's device and submission path (the driver fact under `make_linear_in_place`).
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
}

impl<'a> Renderer<'a> {
    fn new(h: &'a H) -> Self {
        // The timeline goes on from where an earlier renderer on this device left it.
        let serial = unsafe { h.dev.dev.get_semaphore_counter_value(h.timeline) }.expect("the timeline's value");
        Renderer { h, serial, in_place: BTreeMap::new(), retired: vec![], setup: vec![], lists: vec![] }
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
        let (mem, off, remaining, ty) = h.mem.memory_of(address as usize)?;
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
            self.in_place.insert(address, (image, IMG_BYTES));
            Some(image)
        }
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

// ---------------------------------------------------------------------------------------------
// T5, T6 on the renderer itself
// ---------------------------------------------------------------------------------------------

use frame::backend::Backend;
use frame::d3d::{ResourceDesc, TexLoc, TexLocKind};
use frame::objects::{Kind as ObjectKind, Object, ResourceInfo};
use umem::ledger::{self, Backing};
use vkback::VulkanBackend;

/// DXGI_FORMAT_R8G8B8A8_UNORM.
const RGBA8: u32 = 28;
/// Object ids of the test stream.
const QUEUE: u64 = 0x10;
const LIST: u64 = 0x20;
const ALLOCATOR: u64 = 0x21;

const USE_AFTER: &str = "derived: use of an object after its title pages changed";
const UNKNOWN_PAGES: &str = "derived: an object registered over title pages nobody knows";

/// The title's physical pages and its mapping calls, as xmem makes them
/// (`XMemAllocatePhysicalPages`: pages in the ledger, backed by a umem pool declared the title's
/// pages; `XMemMapPhysicalPages` and its unmap: umem's view, which umem publishes in the ledger
/// with its mapping book, contract C0).
struct Title {
    mem: Arc<Memory>,
    pool: Pool,
    /// The identity of this test's pages in the ledger (one per test: the ledger is the process's).
    section: u64,
    mapped: Vec<usize>,
}

impl Title {
    fn new(mem: &Arc<Memory>, pages: u64) -> Title {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let section = (u64::from(std::process::id()) << 32) | NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let pool = mem.create_pool(Kind::GttCached, (pages * PAGE).next_multiple_of(4 * MIB), 4 * MIB).unwrap();
        ledger::lock().allocate(pages, |i| Backing::Section(section, i)).expect("the ledger takes the title's pages");
        mem.pool_title_pages(pool, Backing::Section(section, 0)).expect("the pool holds the title's pages");
        Title { mem: mem.clone(), pool, section, mapped: vec![] }
    }

    /// The title shows its page `index` at `at` (in place of what `at` showed).
    fn map(&mut self, at: usize, index: u64) {
        self.mem.pool_view(self.pool, index * PAGE, PAGE, at).unwrap();
        if !self.mapped.contains(&at) {
            self.mapped.push(at);
        }
    }

    /// The ledger's number of the title's page `index`.
    fn number(&self, index: u64) -> u64 {
        ledger::lock().number_of(Backing::Section(self.section, index)).expect("a page of this title")
    }

    /// The title unmaps `at`.
    fn unmap(&mut self, at: usize) {
        self.mem.unview(at, PAGE).unwrap();
        self.mapped.retain(|a| *a != at);
    }

    fn end(mut self) {
        for at in std::mem::take(&mut self.mapped) {
            self.unmap(at);
        }
        self.mem.destroy_pool(self.pool).unwrap();
    }
}

/// vkback's renderer as the game makes it (vkback-bridge: `Dev::from_umem`, `TitleMemory::new`,
/// `VulkanBackend::with_dev`, live), with the texture descriptions the live loop's provider would
/// give for the objects of the test's stream.
struct Rig {
    be: Option<VulkanBackend>,
    mem: Arc<Memory>,
    textures: Arc<Mutex<std::collections::HashMap<u64, (ResourceDesc, u64)>>>,
    /// The provider gives the bytes read by the CPU (as the live provider does for memory that is
    /// not umem's) instead of leaving the fill to the GPU.
    cpu_reads: Arc<std::sync::atomic::AtomicBool>,
    /// The title's event stream position (the sequence number of the last event handled).
    seq: u64,
    dir: std::path::PathBuf,
    _guard: MutexGuard<'static, ()>,
}

/// The sequence number of the last event any rig of this process handled.
static STREAM_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn rig() -> Rig {
    let guard = GPU_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    // The game's pipeline cache is not this test's to load or to write back (`VulkanBackend`'s
    // drop saves it): the renderer's own switch, set before any backend exists and under the
    // tests' lock.
    // SAFETY: no other thread of this process reads the environment now (the GPU tests' lock is
    // held and no backend, with its threads, exists yet).
    unsafe { std::env::set_var("VKB_NO_PIPELINE_CACHE", "1") };
    // Image arena blocks of 4 MiB (the renderer's own switch; 256 MiB in a run): the budget tests
    // fill and empty whole blocks with a few megabytes of textures.
    unsafe { std::env::set_var("VKB_ARENA_BLOCK_MB", "4") };
    // The device as the game makes it with hardware RT (`BOXON_HW_RT=1`, umem reads it once): the
    // RT heaps exist for the tests that need them (closure E2).
    unsafe { std::env::set_var("BOXON_HW_RT", "1") };
    // The device as the renderer needs it (descriptor buffers and the rest: `full_features`).
    let cfg = Config { chunk_size: 16 * MIB, vram_headroom: 256 * MIB, full_features: true, log: Arc::new(|s| println!("    [log] {s}")), ..Default::default() };
    let mem = Arc::new(Memory::new(cfg).expect("Memory::new"));
    mem.start_bind_sender();
    let dev = Dev::from_umem(mem.clone()).expect("Dev::from_umem");
    let tm = vkback::tmem::TitleMemory::new(mem.clone());
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("xuma-memory-contracts-{}-{}", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    // No shader of the title is used: the tools' places exist and stay empty.
    let tools = vkback::shader::Tools::live(None, dir.join("tr.sqlite"), dir.join("translate"), dir.join("probe"));
    let cfg = vkback::Config { tools, capture: dir.clone(), shaders: vec![], skip_upload: Default::default(), heap_slots: 4096, heap_addrs: Default::default() };
    let mut be = VulkanBackend::with_dev(cfg, dev, Some(tm)).expect("VulkanBackend::with_dev");
    be.live = true;
    let textures: Arc<Mutex<std::collections::HashMap<u64, (ResourceDesc, u64)>>> = Arc::default();
    let known = textures.clone();
    let cpu_reads = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cpu = cpu_reads.clone();
    be.set_texture_provider(Box::new(move |k| {
        // (A placed texture is its own description, as the live provider reads it: `live.rs` `provide`.)
        let (desc, address) = match k {
            frame::texture::TexKey::Object(id) => *known.lock().unwrap().get(id)?,
            frame::texture::TexKey::Placed { address, desc } => {
                let bytes: Vec<u8> = desc.iter().flat_map(|w| w.to_le_bytes()).collect();
                (ResourceDesc::parse(&bytes)?, *address)
            }
        };
        let info = frame::texture::TextureInfo::build(*k, desc, Some(address), None, 0)?;
        if !cpu.load(std::sync::atomic::Ordering::Acquire) {
            return Some((info, None));
        }
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { return Some((info, None)) };
        // SAFETY: the test's title memory, mapped and CPU readable for the whole of the texture.
        let tiled = unsafe { std::slice::from_raw_parts(address as *const u8, tiled_bytes as usize) }.to_vec();
        let data = info.detile_counted(&tiled);
        Some((info, data))
    }));
    // One title stream for the process (the registry's position is the process's, as in the game):
    // a rig goes on from the last event of the one before it.
    Rig { be: Some(be), mem, textures, cpu_reads, seq: STREAM_SEQ.load(std::sync::atomic::Ordering::Acquire), dir, _guard: guard }
}

impl Rig {
    fn be(&mut self) -> &mut VulkanBackend {
        self.be.as_mut().unwrap()
    }

    /// The next event of the title's stream is handled.
    fn event(&mut self) -> u64 {
        self.seq += 1;
        let seq = self.seq;
        STREAM_SEQ.store(seq, std::sync::atomic::Ordering::Release);
        self.be().tick(seq);
        seq
    }

    /// A linear 64x64 RGBA8 texture with unordered access whose memory is at `address` (an event
    /// names it: made alive in the backend, `Live::obj`).
    fn texture(&mut self, id: u64, address: usize) {
        self.texture_with(id, address, 4)
    }

    /// The same with the description's flags (4: unordered access; 0: a texture the title only reads).
    fn texture_with(&mut self, id: u64, address: usize, flags: u32) {
        self.texture_layers(id, address, flags, 1)
    }

    /// The same with `layers` array layers (more than one: never an image in place, always a copy).
    fn texture_layers(&mut self, id: u64, address: usize, flags: u32, layers: u16) {
        let desc = ResourceDesc { dimension: 3, alignment: 0, width: u64::from(SIDE), height: SIDE, depth_or_array: layers, mips: 1, format: RGBA8, samples: 1, quality: 0, layout: copy_layout(layers), flags };
        self.textures.lock().unwrap().insert(id, (desc, address as u64));
        let seq = self.event();
        let info = ResourceInfo { desc: Some(desc), address: Some(address as u64), size: IMG_BYTES, size_is_estimate: false, heap: None };
        self.be().create_object(&Object { id, kind: ObjectKind::Resource(info), entry: None, created: seq, gone: None, in_window: true, addresses: vec![] });
    }

    /// A texture of `side` x `side` RGBA8 texels and `layers` layers the title only reads, its
    /// memory at `address` (more than one layer: a swizzled layout, always a copy: `copy_layout`).
    fn texture_sized(&mut self, id: u64, address: usize, side: u32, layers: u16) {
        let desc = ResourceDesc { dimension: 3, alignment: 0, width: u64::from(side), height: side, depth_or_array: layers, mips: 1, format: RGBA8, samples: 1, quality: 0, layout: copy_layout(layers), flags: 0 };
        self.textures.lock().unwrap().insert(id, (desc, address as u64));
        let seq = self.event();
        let info = ResourceInfo { desc: Some(desc), address: Some(address as u64), size: u64::from(side) * u64::from(side) * 4 * u64::from(layers), size_is_estimate: false, heap: None };
        self.be().create_object(&Object { id, kind: ObjectKind::Resource(info), entry: None, created: seq, gone: None, in_window: true, addresses: vec![] });
    }

    /// A buffer of `size` bytes at `address`.
    fn buffer(&mut self, id: u64, address: usize, size: u64) {
        let seq = self.event();
        let info = ResourceInfo { desc: None, address: Some(address as u64), size, size_is_estimate: false, heap: None };
        self.be().create_object(&Object { id, kind: ObjectKind::Resource(info), entry: None, created: seq, gone: None, in_window: true, addresses: vec![] });
    }

    /// An Execute of one list whose calls are `record`, as `live.rs` handles it: derived objects
    /// whose pages changed are acted on, then the list is recorded and the submission made. The
    /// submission's timeline value.
    fn execute(&mut self, record: impl FnOnce(&mut VulkanBackend)) -> u64 {
        self.event();
        let be = self.be();
        be.derived_reach();
        // Textures whose memory was written or whose pages changed: filled again ahead of the lists.
        be.refresh_dirty();
        be.begin_list(LIST, ALLOCATOR, 0);
        record(be);
        be.end_list(LIST);
        be.submit(QUEUE, &[LIST]);
        be.submitted_serial()
    }

    /// A writer on the title's side that knows its bytes (DirectStorage, a kernel read) wrote
    /// `[addr, addr + len)` and reports it (contract C8.2), at the stream position reached.
    fn title_wrote(&mut self, addr: usize, len: u64) {
        let seq = self.event();
        umem::derived::wrote_at(addr as u64, len, seq, None, umem::derived::Writer::Title);
    }

    /// The page guards saw a store of the title's CPU in the 64 KiB block of `addr`: the note
    /// travels in the event stream and the live loop hands it to the renderer (`live.rs`:
    /// `vicrec::event::WRITTEN` -> `title_written`).
    fn guard_reported(&mut self, addr: usize) {
        self.event();
        self.be().title_written(&[(addr as u64 & !(PAGE - 1), PAGE)]);
    }

    /// A thread of the title is about to store into the 64 KiB block of `addr` and waits: what the
    /// PE side's pre-write entry does (boxon-gpu-vk watch/prewrite.rs). It asks the ledger's marks
    /// which pages of the block owe a synchronisation (`umem::pagesync::owed`: the mark is the
    /// page's, whatever address the store goes through); for those the `SYNC` event as the live
    /// loop handles it (`live.rs` -> `sync_cpu_access`), then the wait for the submission that
    /// holds the write-backs (the bridge's `OP_LIVE_SYNC`). Whether a synchronisation was owed.
    fn sync_before_store(&mut self, addr: usize) -> bool {
        self.event();
        let owed = umem::pagesync::owed(addr as u64 & !(PAGE - 1), PAGE);
        if owed.is_empty() {
            return false;
        }
        let serial = self.be().sync_cpu_access(&owed, None);
        if serial != 0 {
            self.wait(serial);
        }
        true
    }

    /// A writer that reports its own bytes (DirectStorage, a kernel read) is about to write
    /// `owed` (the marked pages of its destination) and waits: the pre-write entry's first step
    /// for it (`SYNC` event, `WRITE`), under `token`.
    fn sync_before_write(&mut self, owed: &[umem::pagesync::Owed], token: u64) {
        self.event();
        let serial = self.be().sync_cpu_access(owed, Some(token));
        if serial != 0 {
            self.wait(serial);
        }
    }

    /// That writer published its bytes (`SYNC` event, `PUBLISHED`), after its report.
    fn write_published(&mut self, token: u64) {
        self.event();
        self.be().cpu_write_published(token);
    }

    /// A Present, as far as the renderer's clock goes (`live/present.rs`: the tick of its retries).
    fn present(&mut self) {
        self.event();
        self.be().pipelines_at_present(&mut |_| {});
    }

    fn wait(&mut self, serial: u64) {
        let timeline = self.be().timeline();
        unsafe { self.mem.device().wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[timeline]).values(&[serial]), 60_000_000_000) }.expect("the submission completed");
    }

    fn end(mut self) {
        unsafe { self.mem.device().device_wait_idle().ok() };
        drop(self.be.take());
        let _ = std::fs::remove_dir_all(&self.dir);
        // umem's sender thread upgrades its weak reference for a moment: wait until this is the last one.
        while Arc::strong_count(&self.mem) > 1 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// The footprint of the test image in a buffer (256-byte rows).
fn footprint(resource: u64, offset: u64) -> Option<TexLoc> {
    Some(TexLoc { resource, what: TexLocKind::Placed { offset, format: RGBA8, width: SIDE, height: SIDE, depth: 1, row_pitch: SIDE * 4 } })
}

fn whole(resource: u64) -> Option<TexLoc> {
    Some(TexLoc { resource, what: TexLocKind::Subresource(0) })
}

/// E3 S5 (CONTRACTS.md C1 driver facts): a linear texture with levels and layers is an image
/// bound in place over its title page, every level and layer where the console has it: the GPU
/// reads level 1 of layer 1 through the image as the bytes the CPU wrote at the console's offset of
/// that subresource. (Before S5 only one level of one layer went in place.)
#[test]
fn s5_a_linear_texture_with_levels_and_layers_is_in_place() {
    use frame::tiling::{Dimension, Swizzle, Texture, TextureDesc};
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, out) = (w, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    title.map(a, 0);
    title.map(out, 1);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    const LEVELS: u16 = 3;
    const LAYERS: u16 = 2;
    let l = Texture::new(&TextureDesc { dimension: Dimension::Tex2d, width: SIDE, height: SIDE, depth_or_array: u32::from(LAYERS), mips: u32::from(LEVELS), format: RGBA8, samples: 1, swizzle: Swizzle::LINEAR }).expect("the console's linear layout").planes[0].layout.clone();
    assert!(l.size <= PAGE, "the test texture fits one page");
    fill_words(a, (l.size / 4) as usize, 0x5700_0000);
    const TEX: u64 = 0x1501;
    const OUT: u64 = 0x2501;
    r.buffer(OUT, out, PAGE);
    let desc = ResourceDesc { dimension: 3, alignment: 0, width: u64::from(SIDE), height: SIDE, depth_or_array: LAYERS, mips: LEVELS, format: RGBA8, samples: 1, quality: 0, layout: 1, flags: 0 };
    r.textures.lock().unwrap().insert(TEX, (desc, a as u64));
    let seq = r.event();
    let info = ResourceInfo { desc: Some(desc), address: Some(a as u64), size: l.size, size_is_estimate: false, heap: None };
    r.be().create_object(&Object { id: TEX, kind: ObjectKind::Resource(info), entry: None, created: seq, gone: None, in_window: true, addresses: vec![] });
    let in_place = r.be().in_place_images();
    // Level 1 of layer 1 (subresource level + layer * levels), 32 x 32, to the buffer in 256-byte rows.
    let (level, layer) = (1u32, 1u32);
    let side = SIDE >> level;
    let m = l.mips[level as usize];
    let (offset, pitch) = (u64::from(layer) * l.slice_size + m.offset, u64::from(m.pitch) * 4);
    let to = Some(TexLoc { resource: OUT, what: TexLocKind::Placed { offset: 0, format: RGBA8, width: side, height: side, depth: 1, row_pitch: 256 } });
    let from = Some(TexLoc { resource: TEX, what: TexLocKind::Subresource(level + layer * u32::from(LEVELS)) });
    let v = r.execute(|be| be.copy_texture_region(to, 0, 0, 0, from, None));
    r.wait(v);
    let mut wrong = 0usize;
    for y in 0..side as usize {
        for x in 0..side as usize {
            let want = unsafe { rd(a + (offset + pitch * y as u64) as usize + x * 4) };
            if unsafe { rd(out + y * 256 + x * 4) } != want {
                wrong += 1;
            }
        }
    }
    title.end();
    r.end();
    assert_eq!(in_place, 1, "S5: a linear texture with {LEVELS} levels and {LAYERS} layers was not bound in place");
    assert_eq!(wrong, 0, "S5 (C1): level {level} of layer {layer} read through the in-place image differs from the title's bytes at the console's offset ({wrong} texels)");
}

/// T5 (C0 "derived objects are invalidated at the transaction's position"; study 2.2 "an
/// unordered-access write through an in-place image reaches the physical page even after the
/// title gave the address other pages"). A texture bound in place over page P at address A. A
/// list writes it (a copy into the texture). Before the Execute the title unmaps A, maps P at B
/// and writes a pattern there (P has a new owner). The Execute comes: B's pattern must be intact,
/// because the image over P was invalidated at the unmap, before this Execute's work.
/// First the same write in step, which must reach A: the test's own check that the write is real.
#[test]
fn t5_in_place_image_across_a_remap() {
    let mut r = rig();
    if !r.mem.supports_host_alias() {
        panic!("T5: no host alias");
    }
    let w = window_low(64 * MIB);
    let (a, b, c) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 4);
    let (use_after, unknown) = (umem::loud::count(USE_AFTER), umem::loud::count(UNKNOWN_PAGES));
    title.map(a, 0); // A shows P
    title.map(c, 1); // the copy's source
    fill_words(a, IMG_WORDS, 0x5200_0000);
    fill_words(c, IMG_WORDS, 0x5300_0000);
    const TEX: u64 = 0x1001;
    const SRC: u64 = 0x2001;
    r.texture(TEX, a);
    r.buffer(SRC, c, IMG_BYTES);
    if r.be().in_place_images() != 1 {
        println!("  T5 skipped: this driver does not take the in-place layout (vkback fills a copy then)");
        title.end();
        r.end();
        return;
    }
    // In step: the list's write reaches the title's page through the image.
    let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
    r.wait(v);
    let (n, first) = wrong_words(a, IMG_WORDS, 0x5300_0000);
    assert_eq!(n, 0, "T5: a copy into the in-place texture did not reach its title memory ({n} of {IMG_WORDS} words; first {first:x?}): the test's write is not real");
    // The title moves P from A to B and writes it there; then the Execute of a list that writes
    // the texture comes.
    title.unmap(a);
    title.map(b, 0);
    fill_words(b, IMG_WORDS, 0x5500_0000);
    fill_words(c, IMG_WORDS, 0x5600_0000);
    let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
    r.wait(v);
    let (n, first) = wrong_words(b, IMG_WORDS, 0x5500_0000);
    let (left, acted) = (r.be().in_place_images(), r.be().derived_acted());
    let (use_after_now, unknown_now) = (umem::loud::count(USE_AFTER), umem::loud::count(UNKNOWN_PAGES));
    title.end();
    r.end();
    assert_eq!(n, 0, "T5 (C0 derived objects, study 2.2): a write to an in-place texture over A, submitted after the title moved its page to B, overwrote {n} of {IMG_WORDS} words of the pattern the new owner wrote at B (first (index, value) {first:x?})");
    assert_eq!((left, acted[0]), (0, 1), "T5: the image over the moved page was not dropped at the Execute (images in place left, dropped)");
    assert_eq!(use_after_now, use_after, "T5: an invalidated object was used (rule 32)");
    assert_eq!(unknown_now, unknown, "T5: a registration over unknown pages (rule 32)");
}

/// T5, aliases (console-semantics.md 1; the title's queue-ordered page-mapping copies): the title
/// shows page P at a second address B while A still shows it. The image over P at A is what A
/// shows: it stays, through the alias being made and removed (vk149: a rule that dropped it there
/// dropped and declined in-place images every frame). It goes when A itself is unmapped.
#[test]
fn t5_in_place_image_keeps_through_an_alias_of_its_page() {
    let mut r = rig();
    if !r.mem.supports_host_alias() {
        panic!("T5: no host alias");
    }
    let w = window_low(64 * MIB);
    let (a, b) = (w, w + 8 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    let use_after = umem::loud::count(USE_AFTER);
    title.map(a, 0);
    fill_words(a, IMG_WORDS, 0x5700_0000);
    const TEX: u64 = 0x1002;
    r.texture(TEX, a);
    if r.be().in_place_images() != 1 {
        println!("  T5 skipped: this driver does not take the in-place layout");
        title.end();
        r.end();
        return;
    }
    let mut seen = Vec::new();
    title.map(b, 0); // the alias: P at B too
    let v = r.execute(|_| {});
    r.wait(v);
    seen.push(r.be().in_place_images());
    title.unmap(b);
    let v = r.execute(|_| {});
    r.wait(v);
    seen.push(r.be().in_place_images());
    title.map(b, 0);
    title.unmap(a); // the title's own address goes: the image with it
    let v = r.execute(|_| {});
    r.wait(v);
    seen.push(r.be().in_place_images());
    let acted = r.be().derived_acted();
    let use_after_now = umem::loud::count(USE_AFTER);
    title.end();
    r.end();
    assert_eq!((seen, acted[0]), (vec![1, 1, 0], 1), "T5 (C1, C5): images in place after the alias was made, after it was removed, after the image's own address was unmapped; images dropped");
    assert_eq!(use_after_now, use_after, "T5: an invalidated object was used (rule 32)");
}

/// Texture latency (PLAN.md criterion, docs/xuma/texture-latency.md): a texture made while its
/// memory is not there has its fill refused; the retries back off (1, 2, 4 ... presents). When the
/// title's page arrives the fill must follow at the next present, because the copy is registered
/// over its (missing) pages and the page shown invalidates it: the dependency, not the timer.
#[test]
fn a_refused_fill_follows_the_arrival_of_its_page() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, out) = (w, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    title.map(out, 1);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    const TEX: u64 = 0x1004;
    const OUT: u64 = 0x2006;
    r.buffer(OUT, out, PAGE);
    // Nothing at A yet: no image in place, the first fill is refused.
    r.texture_with(TEX, a, 0);
    assert_eq!(r.be().in_place_images(), 0);
    // Eight presents without its memory: the retries have backed off to several presents.
    for _ in 0..8 {
        let v = r.execute(|_| {});
        r.wait(v);
        r.present();
    }
    let before = r.be().derived_acted();
    // The title's page arrives with its bytes.
    title.map(a, 0);
    fill_words(a, IMG_WORDS, 0x7100_0000);
    // The next Execute learns it; one present later the fill is made; a list then reads the texture.
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
    r.wait(v);
    let (n, first) = wrong_words(out, IMG_WORDS, 0x7100_0000);
    let after = r.be().derived_acted();
    title.end();
    r.end();
    assert_eq!(after[1], before[1] + 1, "the page's arrival did not invalidate the refused copy (copies filled again by a page change)");
    assert_eq!(n, 0, "texture latency: one present after its page arrived the texture does not hold the page's bytes ({n} of {IMG_WORDS} words; first {first:x?}): its fill waited for a retry timer");
}

/// C3 ("DirectStorage writes land in the page before the request's status; work submitted after
/// sees them") and docs/xuma/texture-latency.md 7: a copy filled from its pages, then bytes written
/// there byte for byte (a writer that reports its bytes: DirectStorage, the kernel), with
/// no guard report beside it. The copy must hold the new bytes when a list next reads it. Before
/// the fix an exact write marked GPU-written textures only: this copy kept the older bytes.
#[test]
fn bytes_written_exactly_after_a_fill_reach_the_copy() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, out) = (w, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    title.map(out, 1);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    const TEX: u64 = 0x1005;
    const OUT: u64 = 0x2007;
    r.buffer(OUT, out, PAGE);
    // A copy (not an image in place): made while nothing is at A, filled when its page arrives.
    r.texture_with(TEX, a, 0);
    assert_eq!(r.be().in_place_images(), 0);
    title.map(a, 0);
    fill_words(a, IMG_WORDS, 0x7200_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
    r.wait(v);
    let (first, _) = wrong_words(out, IMG_WORDS, 0x7200_0000);
    // The streamed bytes land, and the write is reported exactly (no guard report).
    fill_words(a, IMG_WORDS, 0x7300_0000);
    r.title_wrote(a, IMG_BYTES);
    let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
    r.wait(v);
    let (n, got) = wrong_words(out, IMG_WORDS, 0x7300_0000);
    title.end();
    r.end();
    assert_eq!(first, 0, "the copy was not filled from its page in the first place ({first} words): the test's setup is wrong");
    assert_eq!(n, 0, "C3: after an exact write of its memory the copy still holds older bytes ({n} of {IMG_WORDS} words; first {got:x?})");
}

/// C8.4 with the fill method following the memory: a copy the CPU filled first (the provider read
/// its bytes) whose memory the GPU fills afterwards (umem memory: the provider gives no bytes, as
/// the live provider does). An exact write of its memory owes the copy a fill; it must be made by
/// the GPU, not left stale "without contents from the provider" (vk158, vk162: STRICT aborts).
#[test]
fn a_copy_the_cpu_filled_is_filled_by_the_gpu_once_its_memory_is_the_gpus() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, out) = (w, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    title.map(out, 1);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    const TEX: u64 = 0x1015;
    const OUT: u64 = 0x2017;
    r.buffer(OUT, out, PAGE);
    // A copy (two layers, swizzled: `copy_layout`) of a page there at its creation, filled by the
    // CPU (the provider reads the bytes).
    title.map(a, 0);
    fill_words_swizzled(a, 2, 0x7400_0000);
    r.cpu_reads.store(true, std::sync::atomic::Ordering::Release);
    r.texture_layers(TEX, a, 0, 2);
    assert_eq!(r.be().in_place_images(), 0);
    let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
    r.wait(v);
    let (first, first_got) = wrong_words(out, IMG_WORDS, 0x7400_0000);
    // From now on its memory is the GPU's to fill: the provider gives no bytes.
    r.cpu_reads.store(false, std::sync::atomic::Ordering::Release);
    fill_words_swizzled(a, 2, 0x7500_0000);
    r.title_wrote(a, IMG_BYTES);
    let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
    r.wait(v);
    let (n, got) = wrong_words(out, IMG_WORDS, 0x7500_0000);
    title.end();
    r.end();
    assert_eq!(first, 0, "the copy was not filled by the CPU in the first place ({first} words; first {first_got:x?}): the test's setup is wrong");
    assert_eq!(n, 0, "C8.4: after an exact write, a copy whose memory the GPU fills now still holds older bytes ({n} of {IMG_WORDS} words; first {got:x?})");
}

/// Contract C8 (content, not identity) with C1 (aliases) and C3: a copy made from page P at A.
/// DirectStorage then writes P, first through another address B that shows it, then by page
/// number (a page list), and reports each write where it makes it (`umem::derived::wrote`,
/// `wrote_pages`: what `dstorage.rs` calls when a request's bytes are there). No mapping changes,
/// no guard reports, no note in the event stream. The copy must hold the bytes at the next list
/// that reads it, each time. (vk151: copies filled before the last request over their pages ended
/// kept the older bytes.)
#[test]
fn a_late_write_through_an_alias_or_a_page_list_reaches_the_copy() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, b, out) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    title.map(out, 1);
    const TEX: u64 = 0x1006;
    const OUT: u64 = 0x2008;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 0); // a copy: nothing at A yet
    assert_eq!(r.be().in_place_images(), 0);
    title.map(a, 0);
    title.map(b, 0); // the same page at B
    fill_words(a, IMG_WORDS, 0x7400_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    let mut read = |r: &mut Rig, want: u32| {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
        r.wait(v);
        wrong_words(out, IMG_WORDS, want)
    };
    let first = read(&mut r, 0x7400_0000);
    // A write through the alias, reported by the bytes written there.
    fill_words(b, IMG_WORDS, 0x7500_0000);
    umem::derived::wrote(b as u64, IMG_BYTES);
    let alias = read(&mut r, 0x7500_0000);
    // A write by page number (bytes 0.. of the page).
    fill_words(b, IMG_WORDS, 0x7600_0000);
    umem::derived::wrote_pages(&[title.number(0)], 0, IMG_BYTES);
    let by_number = read(&mut r, 0x7600_0000);
    // Nothing written: nothing is filled again.
    let fills = r.be().derived_content();
    let quiet = read(&mut r, 0x7600_0000);
    let fills_after = r.be().derived_content();
    title.end();
    r.end();
    assert_eq!(first.0, 0, "the copy was not filled from its page in the first place: the test's setup is wrong ({first:x?})");
    assert_eq!(alias.0, 0, "C8/C1: a write through another address of its page did not reach the copy ({alias:x?})");
    assert_eq!(by_number.0, 0, "C8: a write by page number did not reach the copy ({by_number:x?})");
    assert_eq!((quiet.0, fills_after), (0, fills), "no write: the copy is right and nothing was marked");
}

const STALE_USE: &str = "derived: a texture copy used while behind a reported write of its bytes";

/// Contract C8, the renderer's own writes: a list copies bytes **on the GPU** into title memory a
/// texture copy was made from (no CPU write, no DirectStorage, no mapping change). The copy must
/// hold them when a later list reads it, and no use of a copy behind a write is reported (C8.4).
#[test]
fn a_gpu_write_into_title_memory_reaches_the_copy_made_from_it() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, c, out) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(out, 1);
    title.map(c, 2);
    let stale_uses = umem::loud::count(STALE_USE);
    const TEX: u64 = 0x1007;
    const OUT: u64 = 0x2009;
    const AT_A: u64 = 0x200a;
    const SRC: u64 = 0x200b;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 0); // a copy: nothing at A yet
    title.map(a, 0);
    r.buffer(AT_A, a, IMG_BYTES);
    r.buffer(SRC, c, IMG_BYTES);
    fill_words(a, IMG_WORDS, 0x7700_0000);
    fill_words(c, IMG_WORDS, 0x7800_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    let mut read = |r: &mut Rig, want: u32| {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
        r.wait(v);
        wrong_words(out, IMG_WORDS, want)
    };
    let first = read(&mut r, 0x7700_0000);
    // The title's list copies C's bytes over A's on the GPU.
    let v = r.execute(|be| be.copy_buffer_region(AT_A, 0, SRC, 0, IMG_BYTES));
    r.wait(v);
    let after = read(&mut r, 0x7800_0000);
    let stale_uses_now = umem::loud::count(STALE_USE);
    title.end();
    r.end();
    assert_eq!(first.0, 0, "the copy was not filled from its page in the first place: the test's setup is wrong ({first:x?})");
    assert_eq!(after.0, 0, "C8: a GPU copy into the title memory of a texture copy did not reach it ({after:x?})");
    assert_eq!(stale_uses_now, stale_uses, "C8.4: a copy was used behind a reported write");
}

/// Contract C9.2 (GPU -> GPU audit P1-A): a texture copy first used in the same list as a GPU write
/// of its title memory recorded before that use. The console's sampler reads the bytes the copy
/// wrote; the copy's fill must run after that write (in line at its consumer), not in the batch's
/// setup ahead of it. Written to fail on the audit's reading; it passes on today's code (2026-12-06):
/// P1-A is not reproduced through a buffer copy before the first use (kept as a guard; the other
/// writers of P1-A, shader stores among them, are open).
#[test]
fn c9_a_copy_first_used_after_a_gpu_write_of_its_source_in_the_same_list_sees_it() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, c, out) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(out, 1);
    title.map(c, 2);
    title.map(a, 0);
    const TEX: u64 = 0x1107;
    const OUT: u64 = 0x2109;
    const AT_A: u64 = 0x210a;
    const SRC: u64 = 0x210b;
    r.buffer(OUT, out, PAGE);
    r.buffer(AT_A, a, IMG_BYTES);
    r.buffer(SRC, c, IMG_BYTES);
    r.texture_with(TEX, a, 0);
    fill_words(a, IMG_WORDS, 0x7900_0000);
    fill_words(c, IMG_WORDS, 0x7a00_0000);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    // One list: the title copies C over A on the GPU, then reads the texture at A for the first time.
    let v = r.execute(|be| {
        be.copy_buffer_region(AT_A, 0, SRC, 0, IMG_BYTES);
        be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None);
    });
    r.wait(v);
    let got = wrong_words(out, IMG_WORDS, 0x7a00_0000);
    title.end();
    r.end();
    assert_eq!(got.0, 0, "C9.2: the copy's fill ran ahead of a GPU write of its source recorded before its first use ({got:x?})");
}

/// Contract C8.7 (the GPU copy is the authority for GPU-written content; the water's wave
/// simulation, lost from vk149 to vk153): a texture the GPU writes (unordered access), held as a
/// copy, whose title memory holds older bytes than the copy. Its GPU state must stay through an
/// alias of its page made elsewhere and through a write our own GPU work makes into its title
/// memory (a buffer copy; the same report as a label, a read-back or a write-back): neither is
/// newer than the copy. A write by the title's side (DirectStorage, the kernel: an exact write)
/// is: the copy then takes the title's bytes, as it did before M4.
#[test]
fn a_gpu_written_copy_keeps_its_state_until_the_title_writes_its_memory() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, b, c, out) = (w, w + 4 * MIB as usize, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 4);
    title.map(out, 1);
    title.map(c, 2);
    const TEX: u64 = 0x1009;
    const OUT: u64 = 0x200d;
    const AT_A: u64 = 0x200e;
    const SRC: u64 = 0x200f;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 4); // GPU-written, a copy: nothing at A yet
    assert_eq!(r.be().in_place_images(), 0);
    title.map(a, 0);
    r.buffer(AT_A, a, IMG_BYTES);
    r.buffer(SRC, c, IMG_BYTES);
    fill_words(a, IMG_WORDS, 0x8100_0000); // the state streamed into its memory (the warm start)
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    let mut read = |r: &mut Rig, want: u32| {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
        r.wait(v);
        wrong_words(out, IMG_WORDS, want)
    };
    let warm = read(&mut r, 0x8100_0000);
    // The GPU writes the texture: its copy holds 0x82.., its title memory still 0x81...
    fill_words(c, IMG_WORDS, 0x8200_0000);
    let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
    r.wait(v);
    let written = read(&mut r, 0x8200_0000);
    // An alias of its page elsewhere: not a change of what its address shows.
    title.map(b, 0);
    let alias = read(&mut r, 0x8200_0000);
    // Our own GPU work writes its title memory (a buffer copy): not newer than the copy.
    fill_words(c, IMG_WORDS, 0x8300_0000);
    let v = r.execute(|be| be.copy_buffer_region(AT_A, 0, SRC, 0, IMG_BYTES));
    r.wait(v);
    let gpu_copy = read(&mut r, 0x8200_0000);
    let kept = r.be().derived_content()[2];
    // The title's side writes its memory byte for byte: the copy takes it.
    fill_words(a, IMG_WORDS, 0x8400_0000);
    r.title_wrote(a, IMG_BYTES);
    let exact = read(&mut r, 0x8400_0000);
    title.end();
    r.end();
    assert_eq!(warm.0, 0, "the GPU-written copy did not start from its title memory (C1) ({warm:x?})");
    assert_eq!(written.0, 0, "the GPU's write is not in the copy: setup wrong ({written:x?})");
    assert_eq!(alias.0, 0, "C8.7: an alias of its page elsewhere replaced the GPU-written state ({alias:x?})");
    assert_eq!(gpu_copy.0, 0, "C8.7: a write by our own GPU work into its title memory replaced the GPU-written state with older bytes ({gpu_copy:x?})");
    assert!(kept >= 1, "C8.7: the write by the GPU was not told to the copy at all");
    assert_eq!(exact.0, 0, "C8: an exact write of its memory by the title's side did not reach the GPU-written copy ({exact:x?})");
}

const STORE_CONFLICT: &str = "derived: a CPU store reported by page over a texture copy that holds GPU writes not in title memory (the store is not applied)";
const UNWATCHED_WRITE: &str = "derived: a write of title memory reported for a texture copy that is not watched (not applied)";

/// Audit P0-3, first half (docs/xuma/one-write-path.md section 4; C1 "the memory is the texture"):
/// a texture the GPU writes (a render target), held as a copy, filled from its title memory and
/// not written by the GPU since. The title's CPU stores a pattern into its memory; the page
/// guards report the block (the production path: `title_written`). The next list that reads the
/// texture must read the pattern. Before the fix the report was dropped for every GPU-written
/// copy (`TexWatch::exact_only`) and the list read the older bytes.
#[test]
fn a_cpu_store_into_a_gpu_written_copys_memory_reaches_what_the_gpu_next_reads() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, out) = (w, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    title.map(out, 1);
    let conflicts = umem::loud::count(STORE_CONFLICT);
    const TEX: u64 = 0x1021;
    const OUT: u64 = 0x2021;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 1); // a render target, a copy: nothing at A yet
    assert_eq!(r.be().in_place_images(), 0);
    title.map(a, 0);
    fill_words(a, IMG_WORDS, 0x9100_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    let mut read = |r: &mut Rig, want: u32| {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
        r.wait(v);
        wrong_words(out, IMG_WORDS, want)
    };
    let first = read(&mut r, 0x9100_0000);
    let causes = r.be().refills_by_cause();
    // The title's CPU initialises the texture with plain stores; the guards see the block.
    fill_words(a, IMG_WORDS, 0x9200_0000);
    r.guard_reported(a);
    let stored = read(&mut r, 0x9200_0000);
    // Then a writer that knows its bytes writes all of the texture, and then half of it.
    fill_words(a, IMG_WORDS, 0x9500_0000);
    r.title_wrote(a, IMG_BYTES);
    let whole_write = read(&mut r, 0x9500_0000);
    r.title_wrote(a, IMG_BYTES / 2);
    let _ = read(&mut r, 0x9500_0000);
    let causes_now = r.be().refills_by_cause();
    let more = |why: usize| (causes_now[why][0] - causes[why][0], causes_now[why][1] - causes[why][1], causes_now[why][2] - causes[why][2]);
    let (applied, refused) = r.be().store_reports();
    let conflicts_now = umem::loud::count(STORE_CONFLICT);
    title.end();
    r.end();
    assert_eq!(first.0, 0, "the GPU-written copy did not start from its title memory: the test's setup is wrong ({first:x?})");
    assert_eq!(stored.0, 0, "P0-3: a CPU store into the memory of a GPU-written copy, reported by the guards, did not reach what the GPU next read ({stored:x?})");
    assert_eq!((applied, refused, conflicts_now), (1, 0, conflicts), "P0-3: the store was applied once and no conflict was raised (applied, not applied, rule-32 errors)");
    assert_eq!(whole_write.0, 0, "an exact write of the whole texture did not reach the copy ({whole_write:x?})");
    // The refill instrument (docs/xuma/refill-volume.md): one fill per report, each under its cause,
    // owed ahead of the lists with the texture's bytes; nothing else was filled.
    assert_eq!((more(4), more(1), more(2)), ((1, IMG_BYTES, 0), (1, IMG_BYTES, 0), (1, IMG_BYTES, 0)), "refills by cause (owed, their bytes, budgeted): a guard report reaching outside the texture, an exact write of the whole, an exact write of a part");
    assert_eq!((0..8).filter(|w| ![1, 2, 4].contains(w)).map(|w| more(w).0 + more(w).2).sum::<u64>(), 0, "a refill was counted under another cause");
}

/// Audit P0-3, the order with GPU writes, and rule 32 (C8.2 "never a silent path"). The GPU writes
/// the copy (a list copies into it): the copy is ahead of its title memory. A store the guards
/// then report in its block cannot be merged (its bytes are not known): the copy must keep what
/// the GPU wrote (title memory holds older bytes for the rest of the texture), and the store is a
/// rule-32 error, not a counter. Before the fix it was dropped with a log line outside rule 32.
#[test]
fn a_cpu_store_over_gpu_writes_that_are_not_in_title_memory_is_a_rule_32_error() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, c, out) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(out, 1);
    title.map(c, 2);
    let conflicts = umem::loud::count(STORE_CONFLICT);
    const TEX: u64 = 0x1022;
    const OUT: u64 = 0x2022;
    const SRC: u64 = 0x2023;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 1);
    title.map(a, 0);
    r.buffer(SRC, c, IMG_BYTES);
    fill_words(a, IMG_WORDS, 0x9300_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    let mut read = |r: &mut Rig, want: u32| {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
        r.wait(v);
        wrong_words(out, IMG_WORDS, want)
    };
    // The GPU writes the texture: its copy holds 0x94.., its title memory still 0x93...
    fill_words(c, IMG_WORDS, 0x9400_0000);
    let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
    r.wait(v);
    let written = read(&mut r, 0x9400_0000);
    // A store somewhere in its block (one word of a neighbour, say): reported by page.
    r.guard_reported(a);
    let kept = read(&mut r, 0x9400_0000);
    let (applied, refused) = r.be().store_reports();
    let conflicts_now = umem::loud::count(STORE_CONFLICT);
    title.end();
    r.end();
    assert_eq!(written.0, 0, "the GPU's write is not in the copy: the test's setup is wrong ({written:x?})");
    assert_eq!(kept.0, 0, "C8.7: a store reported by page replaced the GPU's writes with the older bytes of title memory ({kept:x?})");
    assert_eq!((applied, refused), (0, 1), "the store over GPU writes was counted as not applied (applied, not applied)");
    assert_eq!(conflicts_now, conflicts + 1, "rule 32 (C8.2): a store that cannot be applied is said aloud");
}

/// Synchronisation on CPU access (docs/xuma/cpu-access-sync.md; C1 "the memory is the texture",
/// C3): the GPU wrote a copy, so the copy is ahead of its title memory. A thread of the title
/// stores into part of the texture's memory. On the console the result is the GPU's bytes with
/// the store on top. Here the store waits for the copy's write-back: title memory then holds the
/// GPU's bytes, the store lands over them, the next list reads the merged texture, and the guards'
/// report is applied (no rule-32 error). Then the GPU writes the copy again while the block is
/// still open to stores: title memory follows (written back behind the submission), so the report
/// that comes later still finds nothing to merge. Before this change the store was a rule-32
/// error and was not applied (`a_cpu_store_over_gpu_writes_that_are_not_in_title_memory_...`).
#[test]
fn a_cpu_store_over_gpu_writes_waits_for_the_write_back_and_is_merged() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, c, out) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(out, 1);
    title.map(c, 2);
    let conflicts = umem::loud::count(STORE_CONFLICT);
    const TEX: u64 = 0x1031;
    const OUT: u64 = 0x2031;
    const SRC: u64 = 0x2032;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 1);
    title.map(a, 0);
    r.buffer(SRC, c, IMG_BYTES);
    fill_words(a, IMG_WORDS, 0xc100_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    // The GPU writes the texture: its copy holds 0xc2.., its title memory still 0xc1...
    fill_words(c, IMG_WORDS, 0xc200_0000);
    let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
    r.wait(v);
    let before = wrong_words(a, IMG_WORDS, 0xc100_0000);
    // The store faults on the guard: synchronised first (the page carries the copy's mark).
    assert!(r.sync_before_store(a), "C8 step 3: the page of a GPU-written copy carries no synchronisation mark");
    let synced = wrong_words(a, IMG_WORDS, 0xc200_0000);
    // The store: the first half of the texture.
    const HALF: usize = IMG_WORDS / 2;
    fill_words(a, HALF, 0xc300_0000);
    let mut read = |r: &mut Rig| {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
        r.wait(v);
        let low = wrong_words(out, HALF, 0xc300_0000).0;
        let high = (HALF..IMG_WORDS).filter(|i| unsafe { rd(out + i * 4) } != 0xc200_0000 | *i as u32).count();
        (low, high)
    };
    // A list reads the texture before the guards' report has come: it reads the merged bytes.
    let merged_early = read(&mut r);
    // The GPU writes the texture again while the block is open; title memory follows.
    fill_words(c, IMG_WORDS, 0xc400_0000);
    let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
    let behind = r.be().submitted_serial();
    r.wait(v.max(behind));
    let followed = wrong_words(a, IMG_WORDS, 0xc400_0000);
    // The guards report the store's block (with the next batch): applied, nothing to merge.
    r.guard_reported(a);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
    r.wait(v);
    let after_report = wrong_words(out, IMG_WORDS, 0xc400_0000);
    let (syncs, conflicts_now) = (r.be().cpu_syncs(), umem::loud::count(STORE_CONFLICT));
    title.end();
    r.end();
    assert_eq!(before.0, 0, "title memory changed before any synchronisation: the test's setup is wrong ({before:x?})");
    assert_eq!(synced.0, 0, "C3: after the synchronisation title memory does not hold what the GPU wrote ({synced:x?})");
    assert_eq!(merged_early, (0, 0), "C1: the list after the store did not read the store over the GPU's bytes (wrong words in the stored half, in the other half)");
    assert_eq!(followed.0, 0, "a GPU write while the block is open to stores was not written back behind its submission ({followed:x?})");
    assert_eq!(after_report.0, 0, "the guards' report after the synchronisation replaced the texture with other bytes ({after_report:x?})");
    assert_eq!((syncs[0], syncs[2], syncs[3]), (1, 2, 0), "synchronisations asked, copies written back (the synchronisation's and the one behind the GPU write), copies that could not be");
    assert_eq!(conflicts_now, conflicts, "rule 32: a store that was synchronised raised the error of a store that cannot be merged");
}

/// C8 step 3 (docs/xuma/c8-store-audit.md: holes 1-3 and C4), data integrity through an alias:
/// the texture's page is shown at a second address, and the title stores through that one. The
/// synchronisation is owed by the **page** (the copy marked the page it is made from, in the
/// ledger), the renderer finds the copy **through the page** whatever address the store uses,
/// title memory then holds the GPU's bytes, the store lands over them, and the guards' report at
/// the alias is applied. Before: the mark was a bit of the texture's own address (a store through
/// another view was not synchronised unless a cover bit happened to be set), and a
/// synchronisation asked through another view reached no copy (`umem::derived::over`).
#[test]
fn a_cpu_store_through_another_view_of_a_gpu_written_copys_page_waits_and_is_merged() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, b, c, out) = (w, w + 4 * MIB as usize, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(out, 1);
    title.map(c, 2);
    let conflicts = umem::loud::count(STORE_CONFLICT);
    const TEX: u64 = 0x1041;
    const OUT: u64 = 0x2041;
    const SRC: u64 = 0x2042;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 1);
    title.map(a, 0);
    title.map(b, 0); // the same page at B
    r.buffer(SRC, c, IMG_BYTES);
    fill_words(a, IMG_WORDS, 0xd100_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    // (A copy with a GPU-written description is watched, and asked to synchronise, before the
    // title maps its memory: the mark is on the pages its registration is over, once they are.)
    let marked = umem::pagesync::owed(b as u64, PAGE).len();
    // The GPU writes the texture: its copy holds 0xd2.., its title memory still 0xd1...
    fill_words(c, IMG_WORDS, 0xd200_0000);
    let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
    r.wait(v);
    let before = wrong_words(b, IMG_WORDS, 0xd100_0000);
    // The store faults on the guard of the other view: synchronised first, by the page.
    let owed = r.sync_before_store(b);
    let synced = wrong_words(b, IMG_WORDS, 0xd200_0000);
    let open = r.be().cpu_open_now();
    // The store, through the other view: the first half of the texture.
    const HALF: usize = IMG_WORDS / 2;
    fill_words(b, HALF, 0xd300_0000);
    let mut read = |r: &mut Rig| {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
        r.wait(v);
        let low = wrong_words(out, HALF, 0xd300_0000).0;
        let high = (HALF..IMG_WORDS).filter(|i| unsafe { rd(out + i * 4) } != 0xd200_0000 | *i as u32).count();
        (low, high)
    };
    let merged_early = read(&mut r);
    // The guards report the store where it was made (the other view's block).
    r.guard_reported(b);
    let merged = read(&mut r);
    let (syncs, conflicts_now, closed) = (r.be().cpu_syncs(), umem::loud::count(STORE_CONFLICT), r.be().cpu_open_now());
    title.end();
    r.end();
    assert_eq!(marked, 1, "a copy the GPU may write, watched before its memory was mapped, did not mark the page it is made from (through every view)");
    assert_eq!(before.0, 0, "title memory changed before any synchronisation: the test's setup is wrong ({before:x?})");
    assert!(owed, "C8 step 3: a store through another view of a GPU-written copy's page owes no synchronisation");
    assert_eq!(synced.0, 0, "C3: after the synchronisation asked through the other view, title memory does not hold what the GPU wrote ({synced:x?})");
    assert_eq!(open, (1, 0), "the copy is not open to the store after its synchronisation");
    assert_eq!(merged_early, (0, 0), "C1: the list after the store did not read the store over the GPU's bytes (wrong words in the stored half, in the other half)");
    assert_eq!(merged, (0, 0), "the guards' report at the other view replaced the texture with other bytes");
    assert_eq!((syncs[0], syncs[2], syncs[3]), (1, 1, 0), "synchronisations asked, copies written back, copies that could not be");
    assert_eq!(closed, (0, 0), "the guards' report did not close the copy");
    assert_eq!(conflicts_now, conflicts, "rule 32: a store through another view that was synchronised raised the error of a store that cannot be merged");
}

const PART_OVER_GPU: &str = "derived: an exact title write of part of a texture copy that holds GPU writes not in title memory (the fill from title memory replaces all of it)";

/// C8 steps 2 and 5, data integrity of a writer that reports its own bytes (a DirectStorage
/// page list, in part) over a page that holds **newer GPU data**: the pre-write entry asks the
/// page by number, the copy is written back before the bytes change, the bytes land over the
/// GPU's, and the publication (the exact report, then the end of the write) brings the copy to
/// the merged bytes with no rule-32 error. While the write is under way a GPU write of the copy
/// is written back behind its submission (title memory stays the authority from the
/// authorisation to the publication); after the publication the copy is open for nobody.
/// Without the synchronisation the same write is the rule-32 error of a partial exact write
/// over GPU writes that are not in title memory (the control at the end).
#[test]
fn an_exact_partial_write_over_a_page_with_newer_gpu_data_keeps_both() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, c, out) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(out, 1);
    title.map(c, 2);
    let (conflicts, parts) = (umem::loud::count(STORE_CONFLICT), umem::loud::count(PART_OVER_GPU));
    const TEX: u64 = 0x1051;
    const OUT: u64 = 0x2051;
    const SRC: u64 = 0x2052;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 1);
    title.map(a, 0);
    r.buffer(SRC, c, IMG_BYTES);
    fill_words(a, IMG_WORDS, 0xe100_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    const HALF: usize = IMG_WORDS / 2;
    let number = title.number(0);
    let gpu_writes = |r: &mut Rig, tag: u32| {
        fill_words(c, IMG_WORDS, tag);
        let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
        let behind = r.be().submitted_serial();
        r.wait(v.max(behind));
    };
    let read = |r: &mut Rig, low: u32, high: u32| {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
        r.wait(v);
        (wrong_words(out, HALF, low).0, (HALF..IMG_WORDS).filter(|i| unsafe { rd(out + i * 4) } != high | *i as u32).count())
    };
    // The GPU writes the texture: its copy holds 0xe2.., its title memory still 0xe1...
    gpu_writes(&mut r, 0xe200_0000);
    // The writer's destination: the first half of the texture, by page number.
    let owed = umem::pagesync::owed_pages(&[number], 0, (HALF * 4) as u64);
    r.sync_before_write(&owed, 71);
    let synced = wrong_words(a, IMG_WORDS, 0xe200_0000);
    let open = r.be().cpu_open_now();
    // The bytes (through a view of the runtime's own in the game; the page is the page).
    fill_words(a, HALF, 0xe300_0000);
    // Published: the exact report by page number, then the end of the write.
    r.event();
    umem::derived::wrote_pages(&[number], 0, (HALF * 4) as u64);
    r.write_published(71);
    let closed = r.be().cpu_open_now();
    let merged = read(&mut r, 0xe300_0000, 0xe200_0000);
    let in_memory = (wrong_words(a, HALF, 0xe300_0000).0, (HALF..IMG_WORDS).filter(|i| unsafe { rd(a + i * 4) } != 0xe200_0000 | *i as u32).count());
    // A second write; the GPU writes the copy while it is under way: title memory follows.
    let owed_again = umem::pagesync::owed_pages(&[number], 0, (HALF * 4) as u64);
    r.sync_before_write(&owed_again, 72);
    gpu_writes(&mut r, 0xe400_0000);
    let followed = wrong_words(a, IMG_WORDS, 0xe400_0000);
    fill_words(a, HALF, 0xe500_0000);
    r.event();
    umem::derived::wrote_pages(&[number], 0, (HALF * 4) as u64);
    r.write_published(72);
    let merged_again = read(&mut r, 0xe500_0000, 0xe400_0000);
    let (syncs, conflicts_now, parts_now, closed_again) = (r.be().cpu_syncs(), umem::loud::count(STORE_CONFLICT), umem::loud::count(PART_OVER_GPU), r.be().cpu_open_now());
    // The control: the same partial write over newer GPU data with no synchronisation.
    gpu_writes(&mut r, 0xe600_0000);
    fill_words(a, HALF, 0xe700_0000);
    r.event();
    umem::derived::wrote_pages(&[number], 0, (HALF * 4) as u64);
    let v = r.execute(|_| {});
    r.wait(v);
    let parts_control = umem::loud::count(PART_OVER_GPU);
    title.end();
    r.end();
    assert_eq!(owed.len(), 1, "C8 step 3: a page list naming the page of a GPU-written copy owes no synchronisation");
    assert_eq!(synced.0, 0, "the copy was not written back before the writer's bytes ({synced:x?})");
    assert_eq!(open, (0, 1), "the copy is not open for the write after its synchronisation (stores, writes)");
    assert_eq!(closed, (0, 0), "the publication did not close the copy");
    assert_eq!(merged, (0, 0), "the copy does not hold the written bytes over the GPU's (wrong words in the written half, in the other half)");
    assert_eq!(in_memory, (0, 0), "title memory does not hold the written bytes over the GPU's");
    assert_eq!(owed_again.len(), 1, "the page lost its mark while its copy lives");
    assert_eq!(followed.0, 0, "a GPU write while the write is under way was not written back behind its submission ({followed:x?})");
    assert_eq!(merged_again, (0, 0), "the copy does not hold the second write over the GPU's later bytes");
    assert_eq!(closed_again, (0, 0), "the second publication did not close the copy");
    assert_eq!((syncs[0], syncs[2]), (2, 2), "synchronisations asked, copies written back (the first synchronisation's and the one behind the GPU write)");
    assert_eq!((conflicts_now, parts_now), (conflicts, parts), "rule 32: a synchronised write raised an error");
    assert_eq!(parts_control, parts + 1, "the control: an unsynchronised partial write over newer GPU data is said aloud");
}

/// docs/xuma/refill-volume.md section 8 (vk179: one 3840x2160 target filled 1,269 times, 40 GB):
/// our own GPU work writes the title memory of a copy with a GPU-written description that is not
/// ahead and that no slot shows, several times. Nothing can see what the copy holds, so nothing is
/// filled; the fill is owed and made once, when the copy is next used, and it then holds what the
/// memory holds (C8.4: "one nothing names: when it is named"). Before the fix each write filled
/// the whole texture at once.
#[test]
fn gpu_writes_into_the_memory_of_an_unused_gpu_written_copy_fill_it_once_at_its_next_use() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, c, out) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(out, 1);
    title.map(c, 2);
    let stale_uses = umem::loud::count(STALE_USE);
    const TEX: u64 = 0x1041;
    const OUT: u64 = 0x2041;
    const AT_A: u64 = 0x2042;
    const SRC: u64 = 0x2043;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 1); // a render target, a copy: nothing at A yet
    title.map(a, 0);
    r.buffer(AT_A, a, IMG_BYTES);
    r.buffer(SRC, c, IMG_BYTES);
    fill_words(a, IMG_WORDS, 0xd100_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    let before = r.be().refills_by_cause();
    // The title's lists copy into the texture's memory on the GPU, three Executes in a row.
    for tag in [0xd200_0000u32, 0xd300_0000, 0xd400_0000] {
        fill_words(c, IMG_WORDS, tag);
        let v = r.execute(|be| be.copy_buffer_region(AT_A, 0, SRC, 0, IMG_BYTES));
        r.wait(v);
    }
    // One more Execute, so that the last write's report has been handled.
    let v = r.execute(|_| {});
    r.wait(v);
    let unused = r.be().refills_by_cause();
    // The texture is used: a list reads it.
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
    r.wait(v);
    let read = wrong_words(out, IMG_WORDS, 0xd400_0000);
    let used = r.be().refills_by_cause();
    let stale_uses_now = umem::loud::count(STALE_USE);
    title.end();
    r.end();
    let fills = |t: &[[u64; 4]; 8]| t.iter().map(|c| c[0] + c[2]).sum::<u64>();
    assert_eq!(fills(&unused) - fills(&before), 0, "a copy nothing uses was filled for writes of our GPU work into its title memory");
    assert_eq!((used[5][0] - before[5][0], used[5][1] - before[5][1], fills(&used) - fills(&before)), (1, IMG_BYTES, 1), "at its next use: one fill, under the cause of the GPU writes (fills, bytes, fills in all)");
    assert_eq!(read.0, 0, "C8.4: the copy used after the writes does not hold what its memory holds ({read:x?})");
    assert_eq!(stale_uses_now, stale_uses, "C8.4: a copy was used behind a reported write");
}

/// Audit P1-2 (C8.3, C8.5): a texture the title only reads, held as a copy, is the destination of
/// a GPU copy. It stays subscribed: an exact write of its memory by the title's side reaches it,
/// and so does a change of the pages at its address. Before the fix `gpu_wrote` took it out of the
/// watch for good: it kept the GPU copy's bytes through both.
#[test]
fn a_copy_destination_keeps_receiving_writes_and_remaps() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, c, out) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 4);
    title.map(out, 1);
    title.map(c, 2);
    let unwatched = umem::loud::count(UNWATCHED_WRITE);
    const TEX: u64 = 0x1023;
    const OUT: u64 = 0x2024;
    const SRC: u64 = 0x2025;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 0); // an ordinary texture, a copy: nothing at A yet
    title.map(a, 0);
    r.buffer(SRC, c, IMG_BYTES);
    fill_words(a, IMG_WORDS, 0xa100_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    let mut read = |r: &mut Rig, want: u32| {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
        r.wait(v);
        wrong_words(out, IMG_WORDS, want)
    };
    let first = read(&mut r, 0xa100_0000);
    // One CopyTextureRegion into it.
    fill_words(c, IMG_WORDS, 0xa200_0000);
    let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
    r.wait(v);
    let copied = read(&mut r, 0xa200_0000);
    // The title streams new data into its memory (an exact report).
    fill_words(a, IMG_WORDS, 0xa300_0000);
    r.title_wrote(a, IMG_BYTES);
    let streamed = read(&mut r, 0xa300_0000);
    // The GPU writes it again, then the title shows another page at its address.
    let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
    r.wait(v);
    title.map(a, 3);
    fill_words(a, IMG_WORDS, 0xa400_0000);
    let remapped = read(&mut r, 0xa400_0000);
    let unwatched_now = umem::loud::count(UNWATCHED_WRITE);
    title.end();
    r.end();
    assert_eq!(first.0, 0, "the copy was not filled from its page in the first place: the test's setup is wrong ({first:x?})");
    assert_eq!(copied.0, 0, "the GPU copy into the texture is not in it: the test's setup is wrong ({copied:x?})");
    assert_eq!(streamed.0, 0, "P1-2: a copy destination was not told of an exact write of its memory ({streamed:x?})");
    assert_eq!(remapped.0, 0, "P1-2: a copy destination was not told that its address shows another page ({remapped:x?})");
    assert_eq!(unwatched_now, unwatched, "P1-2: a write reached a copy that had left the watch (rule 32)");
}

/// Audit P1-3 (C8.1, C8.7) at the renderer: the title maps a second view of the page of a
/// GPU-written copy, and unmaps it. Neither is a write. The copy, ahead of its title memory, keeps
/// the GPU's bytes and no content report reaches it. (The hooks that sent every map and unmap as
/// an exact write, boxon-gpu-vk `title_memory_remapped` / `title_memory_unmapping`, no longer
/// report anything: the registry learns identity from the ledger's transitions alone, which is
/// what this test drives.)
#[test]
fn a_remap_elsewhere_is_not_a_write_of_a_gpu_written_copy() {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, b, c, out) = (w, w + 4 * MIB as usize, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(out, 1);
    title.map(c, 2);
    const TEX: u64 = 0x1024;
    const OUT: u64 = 0x2026;
    const SRC: u64 = 0x2027;
    r.buffer(OUT, out, PAGE);
    r.texture_with(TEX, a, 1);
    title.map(a, 0);
    r.buffer(SRC, c, IMG_BYTES);
    fill_words(a, IMG_WORDS, 0xb100_0000);
    let v = r.execute(|_| {});
    r.wait(v);
    r.present();
    fill_words(c, IMG_WORDS, 0xb200_0000);
    let v = r.execute(|be| be.copy_texture_region(whole(TEX), 0, 0, 0, footprint(SRC, 0), None));
    r.wait(v);
    let told = r.be().derived_content();
    let mut read = |r: &mut Rig, want: u32| {
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
        r.wait(v);
        wrong_words(out, IMG_WORDS, want)
    };
    title.map(b, 0); // the page at B too
    let aliased = read(&mut r, 0xb200_0000);
    title.unmap(b);
    let unaliased = read(&mut r, 0xb200_0000);
    let told_now = r.be().derived_content();
    title.end();
    r.end();
    assert_eq!(aliased.0, 0, "P1-3: a view of its page made elsewhere refilled a GPU-written copy from title memory ({aliased:x?})");
    assert_eq!(unaliased.0, 0, "P1-3: a view of its page removed elsewhere refilled a GPU-written copy from title memory ({unaliased:x?})");
    assert_eq!(told_now, told, "P1-3 (C8.1): a mapping change elsewhere was told to the copy as a write (fills marked, exact homes, GPU writes left)");
}

/// A copy made while nothing is at its address, whose page then arrives with its bytes, read by
/// the first list after the map with no present between (docs/xuma/texture-latency.md 11): the
/// streaming case. `flags`: 4 a GPU-written copy (its fill is forced at the first Execute after
/// the map), 0 an ordinary one (its fill is owed and made when the list's copy names it).
fn first_fill_right_after_the_map(flags: u32, tag: u32) -> (usize, Option<(usize, u32)>) {
    let mut r = rig();
    let w = window_low(64 * MIB);
    let (a, out) = (w, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    title.map(out, 1);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    r.buffer(0x2010, out, PAGE);
    r.texture_with(0x100a, a, flags);
    title.map(a, 0);
    fill_words(a, IMG_WORDS, tag);
    let v = r.execute(|_| {});
    r.wait(v);
    let v = r.execute(|be| be.copy_texture_region(footprint(0x2010, 0), 0, 0, 0, whole(0x100a), None));
    r.wait(v);
    let got = wrong_words(out, IMG_WORDS, tag);
    title.end();
    r.end();
    got
}

#[test]
fn a_gpu_written_copy_starts_from_its_title_memory() {
    let (n, first) = first_fill_right_after_the_map(4, 0x8500_0000);
    assert_eq!(n, 0, "C1/C3: a GPU-written copy filled when its page arrived does not hold the page's bytes ({n} of {IMG_WORDS} words; first {first:x?})");
}

#[test]
fn an_ordinary_copy_filled_right_after_the_map_holds_its_page() {
    let (n, first) = first_fill_right_after_the_map(0, 0x8600_0000);
    assert_eq!(n, 0, "C3: a copy filled at the first use after its page arrived does not hold the page's bytes ({n} of {IMG_WORDS} words; first {first:x?})");
}

/// The title's event stream position for the ledger's transitions in this test binary (`ledger::
/// set_stream_source`: the title side registers its own in the game): events the title has sent.
static TITLE_SENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn title_sent() -> u64 {
    TITLE_SENT.load(std::sync::atomic::Ordering::Acquire)
}

/// T6, the renderer **behind** the title (study 2.7): the title has sent the texture's creation
/// and Execute E1, then remaps A from P1 to P2 on the CPU, then sends E2; the renderer handles the
/// three events afterwards. What M4 owns of it: at the creation and at E1 the memory at A is not
/// that position's (the remap is ahead), so no image is bound in place there (a copy stands in);
/// at E2 the change is reached, the stand-in goes and the texture is made in place over P2, which
/// E2's list reads. (What E1 reads through the title window is umem's stream-ordered rebind, M2:
/// not asserted here.)
#[test]
fn t6_behind_the_title_no_image_is_bound_over_pages_of_a_later_position() {
    use std::sync::atomic::Ordering::Release;
    let mut r = rig();
    if !r.mem.supports_host_alias() {
        panic!("T6: no host alias");
    }
    ledger::set_stream_source(title_sent);
    let w = window_low(64 * MIB);
    let (a, out) = (w, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(out, 2);
    title.map(a, 0);
    fill_words(a, IMG_WORDS, 0x7900_0000);
    const TEX: u64 = 0x1008;
    const OUT: u64 = 0x200c;
    r.buffer(OUT, out, PAGE);
    // The title: creation (event n+1) and E1 (n+2) sent, then the remap, then E2 (n+3). Events
    // are numbered from 0 on the title's side: after event k it has sent k + 1.
    let n = r.seq;
    TITLE_SENT.store(n + 3, Release);
    title.map(a, 1); // A shows P2 from stream position n + 3 on
    fill_words(a, IMG_WORDS, 0x7a00_0000);
    // The renderer, behind: the creation, then E1.
    r.texture(TEX, a);
    let at_creation = r.be().in_place_images();
    let v = r.execute(|_| {});
    r.wait(v);
    let at_e1 = r.be().in_place_images();
    // E2: the change is reached.
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
    r.wait(v);
    let at_e2 = r.be().in_place_images();
    let (wrong, first) = wrong_words(out, IMG_WORDS, 0x7a00_0000);
    TITLE_SENT.store(0, Release);
    title.end();
    r.end();
    if (at_creation, at_e1, at_e2) == (0, 0, 0) {
        println!("  T6 behind: this driver does not take the in-place layout (nothing to tell apart)");
        return;
    }
    assert_eq!((at_creation, at_e1), (0, 0), "T6 behind (C0, C5): an image was bound in place over pages the title maps after the event being handled (images in place at the creation, at E1)");
    assert_eq!(at_e2, 1, "T6 behind: at the event after the remap the texture is not in place over the new page");
    assert_eq!(wrong, 0, "T6 behind: E2 did not read the new page through the texture ({wrong} words; first {first:x?})");
}

/// T6 (C0 "a transaction takes effect for the GPU between the submissions that hold events before
/// and after it; derived objects are invalidated at the transaction's position"; C5; study 2.3,
/// 4.3), the renderer in step with the title: a texture bound in place and a buffer view over a
/// title page at A. The stream: Execute E1 (reads both), remap of A from page P1 to page P2,
/// Execute E2 (reads both). E1 must see P1 through both objects and E2 must see P2: the image over
/// P1 is dropped at E2 and the texture, named again, is made over P2; the buffer view is the title
/// window at A, rebound by umem behind E1's submission.
/// (The renderer behind the title, and the RT part: see the file's note.)
#[test]
fn t6_derived_objects_follow_the_stream_position() {
    let mut r = rig();
    if !r.mem.supports_host_alias() {
        panic!("T6: no host alias");
    }
    let w = window_low(256 * MIB);
    let (a, canon, out, scratch) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize, w + 64 * MIB as usize);
    // Title pages: 0 = P1, 1 = P2, 2..6 = the read-back area.
    let mut title = Title::new(&r.mem, 6);
    // Busy work that keeps E1 in flight while the title remaps: 16 MiB of umem memory, copied.
    let busy = r.mem.create_pool(Kind::GttCached, 2 * SCRATCH, 4 * MIB).unwrap();
    r.mem.pool_view(busy, 0, 2 * SCRATCH, scratch).unwrap();
    let (use_after, unknown) = (umem::loud::count(USE_AFTER), umem::loud::count(UNKNOWN_PAGES));
    title.map(a, 0);
    title.map(canon, 1);
    for i in 0..4 {
        title.map(out + i * PG, 2 + i as u64);
    }
    let (x1, x2) = (0x6100_0000, 0x6200_0000);
    fill_words(a, IMG_WORDS, x1);
    fill_words(canon, IMG_WORDS, x2);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, 4 * PG) };
    const TEX: u64 = 0x1003;
    const VIEW: u64 = 0x2003;
    const OUT: u64 = 0x2004;
    const BUSY: u64 = 0x2005;
    r.texture(TEX, a);
    r.buffer(VIEW, a, IMG_BYTES);
    r.buffer(OUT, out, 4 * PAGE);
    r.buffer(BUSY, scratch, 2 * SCRATCH);
    if r.be().in_place_images() != 1 {
        println!("  T6 skipped: this driver does not take the in-place layout");
        r.mem.unview(scratch, 2 * SCRATCH).unwrap();
        r.mem.destroy_pool(busy).unwrap();
        title.end();
        r.end();
        return;
    }
    // What an Execute reads: the texture into slot `slot` of the read-back area, the buffer view
    // into the next one.
    let reads = |be: &mut VulkanBackend, slot: u64| {
        be.copy_texture_region(footprint(OUT, slot * PAGE), 0, 0, 0, whole(TEX), None);
        be.copy_buffer_region(OUT, (slot + 1) * PAGE, VIEW, 0, IMG_BYTES);
    };
    // E1, still running on the GPU when the title remaps.
    r.execute(|be| {
        for _ in 0..24 {
            be.copy_buffer_region(BUSY, SCRATCH, BUSY, 0, SCRATCH);
        }
        reads(be, 0);
    });
    // The title: A shows P2 from now on.
    title.unmap(canon);
    title.map(a, 1);
    // E2: the image over P1 goes at the Execute; the list names the texture, which is made again
    // over the pages there now (the resource is the title's and lives on).
    r.event();
    let last = {
        let be = r.be();
        be.derived_reach();
        let dropped = be.in_place_images() == 0;
        be.begin_list(LIST, ALLOCATOR, 0);
        reads(be, 2);
        be.end_list(LIST);
        be.submit(QUEUE, &[LIST]);
        assert!(dropped, "T6: the image over P1 was not dropped at E2");
        be.submitted_serial()
    };
    r.wait(last);
    let mut bad = Vec::new();
    for (slot, what, want, page) in [(0, "E1 (before the remap) through the in-place image", x1, "P1"), (1, "E1 (before the remap) through the buffer view", x1, "P1"), (2, "E2 (after the remap) through the in-place image", x2, "P2"), (3, "E2 (after the remap) through the buffer view", x2, "P2")] {
        let (n, first) = wrong_words(out + slot * PG, IMG_WORDS, want);
        if n > 0 {
            let other = if want == x1 { x2 } else { x1 };
            let saw = match first {
                Some((i, got)) if got == other | i as u32 => "the other page's bytes".to_string(),
                Some((i, got)) => format!("word {i} = {got:#x}"),
                None => String::new(),
            };
            bad.push(format!("{what} did not read {page} ({n} of {IMG_WORDS} words; {saw})"));
        }
    }
    let (in_place, acted) = (r.be().in_place_images(), r.be().derived_acted());
    let (use_after_now, unknown_now) = (umem::loud::count(USE_AFTER), umem::loud::count(UNKNOWN_PAGES));
    unsafe { r.mem.device().device_wait_idle().ok() };
    r.mem.unview(scratch, 2 * SCRATCH).unwrap();
    r.mem.destroy_pool(busy).unwrap();
    title.end();
    r.end();
    assert!(bad.is_empty(), "T6 (C0 stream order of transitions and derived objects, C5): {} of 4 reads saw the wrong page:\n  {}", bad.len(), bad.join("\n  "));
    assert_eq!((in_place, acted[0]), (1, 1), "T6: one image dropped at the remap and one made over the new page (images in place, dropped)");
    assert_eq!(use_after_now, use_after, "T6: an invalidated object was used (rule 32)");
    assert_eq!(unknown_now, unknown, "T6: a registration over unknown pages (rule 32)");
}

// ---------------------------------------------------------------------------------------------
// C4: descriptor slots take effect at a queue position (audit P1-10)
// ---------------------------------------------------------------------------------------------

/// The descriptor heap of the slot tests (object id) and its slot count.
const SLOT_HEAP: u64 = 0x30;
const SLOT_HEAP_SLOTS: u32 = 4096;
/// A D3D12 shader view of a 2D texture: its format, dimension 4, the default component mapping,
/// from level 0, every level.
const SRV_2D: [u32; 10] = [RGBA8, 4, 5768, 0, 0, u32::MAX, 0, 0, 0, 0];
/// What the slot probe stores after the texel (`VulkanBackend::probe_slot`).
const PROBE_RAN: u32 = 0x600d_600d;

/// The renderer as the live loop starts it (`live.rs`): descriptors written by the CPU side
/// (`use_direct_descriptors`), submissions on their own thread.
fn live_rig() -> Rig {
    let mut r = rig();
    r.be().use_direct_descriptors();
    r.be().start_submitter();
    r
}

impl Rig {
    /// The title's shader-visible view heap at `start` (title address of slot 0; 32 bytes a slot).
    fn view_heap(&mut self, start: usize) {
        let seq = self.event();
        let kind = ObjectKind::DescriptorHeap { kind: 0, count: SLOT_HEAP_SLOTS, flags: 1, start: Some(start as u64) };
        self.be().create_object(&Object { id: SLOT_HEAP, kind, entry: None, created: seq, gone: None, in_window: true, addresses: vec![] });
    }

    /// An Execute as `live.rs` handles it, with the slots the title's side brought up to date
    /// before the submission (`slots`: slot address, the texture its view names): derived objects
    /// reached, the index slots written, dirty textures filled again, the list recorded, the
    /// submission made. The submission's timeline value.
    fn execute_with_slots(&mut self, slots: &[(usize, u64)], record: impl FnOnce(&mut VulkanBackend)) -> u64 {
        let seq = self.event();
        let be = self.be();
        be.derived_reach();
        be.index_slots_begin();
        for &(addr, texture) in slots {
            let view = frame::views::View::Shader { resource: texture, desc: Some(SRV_2D) };
            // (The words are the title's record of the view: only their change matters to Live's cache.)
            be.write_view(&frame::backend::SlotView { addr: addr as u64, words: [seq as u32, texture as u32, 1], resolved: frame::views::Resolved::View(view) });
        }
        be.index_slots_end();
        be.refresh_dirty();
        be.begin_list(LIST, ALLOCATOR, 0);
        record(be);
        be.end_list(LIST);
        be.submit(QUEUE, &[LIST]);
        be.submitted_serial()
    }
}

/// The scene of the slot tests: three textures' memory (tags `tags`), a read-back page, busy work.
struct SlotScene {
    title: Title,
    busy: Pool,
    tex: [usize; 3],
    out: usize,
    scratch: usize,
    heap: usize,
}

const SLOT_BUSY: u64 = 0x2011;

fn slot_scene(r: &mut Rig, tags: [u32; 3]) -> SlotScene {
    let w = window_low(256 * MIB);
    let mut title = Title::new(&r.mem, 4);
    let tex = [w, w + MIB as usize, w + 2 * MIB as usize];
    let (out, heap, scratch) = (w + 16 * MIB as usize, w + 32 * MIB as usize, w + 64 * MIB as usize);
    for (i, (&at, tag)) in tex.iter().zip(tags).enumerate() {
        title.map(at, i as u64);
        fill_words(at, IMG_WORDS, tag);
    }
    title.map(out, 3);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    let busy = r.mem.create_pool(Kind::GttCached, 2 * SCRATCH, 4 * MIB).unwrap();
    r.mem.pool_view(busy, 0, 2 * SCRATCH, scratch).unwrap();
    r.buffer(SLOT_BUSY, scratch, 2 * SCRATCH);
    r.view_heap(heap);
    SlotScene { title, busy, tex, out, scratch, heap }
}

impl SlotScene {
    fn slot(&self, index: u32) -> usize {
        self.heap + index as usize * 32
    }

    /// The two words probe `n` stored (the texel, the probe's mark).
    fn probe(&self, n: usize) -> (u32, u32) {
        unsafe { (rd(self.out + n * 8), rd(self.out + n * 8 + 4)) }
    }

    fn end(self, r: Rig) {
        r.mem.unview(self.scratch, 2 * SCRATCH).unwrap();
        r.mem.destroy_pool(self.busy).unwrap();
        self.title.end();
        r.end();
    }
}

/// GPU work that keeps a submission running for a while: 1 GiB of buffer copies.
fn slot_busy_work(be: &mut VulkanBackend) {
    for _ in 0..64 {
        be.copy_buffer_region(SLOT_BUSY, SCRATCH, SLOT_BUSY, 0, SCRATCH);
    }
}

/// C4 / audit P1-10: a slot write takes effect at a queue position. A long batch (E2) reads slot
/// `i` at its end; while it runs the title's next Execute (E3) comes with slot `i` showing another
/// texture. E2 must read the texture the slot showed when E2 was recorded, E3 the new one, and
/// neither a null descriptor. Written in place, the slot changed under E2: it read E3's texture.
#[test]
fn c4_a_batch_in_flight_reads_the_slot_it_was_recorded_with() {
    let mut r = live_rig();
    let (ta, tb) = (0xa100_0000u32, 0xb100_0000u32);
    let s = slot_scene(&mut r, [ta, tb, 0]);
    const A: u64 = 0x1021;
    const B: u64 = 0x1022;
    r.texture_with(A, s.tex[0], 0);
    r.texture_with(B, s.tex[1], 0);
    let (i, j) = (7u32, 9u32);
    let out = s.out as u64;
    // E1: both textures are shown and read once (their images exist and the GPU is past them).
    let v = r.execute_with_slots(&[(s.slot(i), A), (s.slot(j), B)], |be| {
        assert!(be.probe_slot(i, out) && be.probe_slot(j, out + 8), "the slot probe was not recorded");
    });
    r.wait(v);
    let first = (s.probe(0), s.probe(1));
    // E2: long, reads slot i at its end.
    let e2 = r.execute_with_slots(&[], |be| {
        slot_busy_work(be);
        be.probe_slot(i, out + 16);
    });
    // E3, while E2 runs: slot i shows B.
    let e3 = r.execute_with_slots(&[(s.slot(i), B)], |be| {
        be.probe_slot(i, out + 24);
    });
    let e2_done_at_e3 = r.be().completed_serial() >= e2;
    r.wait(e3);
    let (in_e2, in_e3) = (s.probe(2), s.probe(3));
    s.end(r);
    assert_eq!(first, ((ta, PROBE_RAN), (tb, PROBE_RAN)), "the slots do not show their textures in step: the test's setup is wrong (texel, mark of slots i and j)");
    assert!(!e2_done_at_e3, "E2 had completed when E3 was submitted: the test's busy work is too short to show anything");
    assert_eq!(in_e2, (ta, PROBE_RAN), "C4 (P1-10): the batch in flight did not read the texture slot {i} showed when it was recorded (A {ta:#x}; B {tb:#x}; 0: a null descriptor)");
    assert_eq!(in_e3, (tb, PROBE_RAN), "C4 (P1-10): the Execute that brought the slot's new view did not read it (B {tb:#x}; A {ta:#x}; 0: a null descriptor)");
}

/// C9.4 / C9-10: a slot whose content changes inside one Execute, after an op that reads it was
/// recorded. The op recorded before the change reads the slot's earlier texture, the op after it
/// the new one (on the console each op reads the heap at its own place in the queue; here a slot
/// rewritten in a list, as a supersede or a derived object remade between two calls does). With
/// one slot update at the head of the submission both read the new texture.
#[test]
fn c9_a_slot_changed_inside_an_execute_shows_each_op_its_content_at_that_op() {
    let mut r = live_rig();
    let (ta, tb) = (0xa300_0000u32, 0xb300_0000u32);
    let s = slot_scene(&mut r, [ta, tb, 0]);
    const A: u64 = 0x1031;
    const B: u64 = 0x1032;
    r.texture_with(A, s.tex[0], 0);
    r.texture_with(B, s.tex[1], 0);
    let (i, j) = (11u32, 13u32);
    let out = s.out as u64;
    // E1: both textures shown and read once (their images exist).
    let v = r.execute_with_slots(&[(s.slot(i), A), (s.slot(j), B)], |be| {
        assert!(be.probe_slot(i, out) && be.probe_slot(j, out + 8), "the slot probe was not recorded");
    });
    r.wait(v);
    let first = (s.probe(0), s.probe(1));
    // E2: probe slot i (shows A), then slot i comes to show B inside the list, then probe it again.
    let seq = r.event();
    let addr = s.slot(i) as u64;
    let e2 = r.execute_with_slots(&[], |be| {
        be.probe_slot(i, out + 16);
        let view = frame::views::View::Shader { resource: B, desc: Some(SRV_2D) };
        be.write_view(&frame::backend::SlotView { addr, words: [seq as u32, B as u32, 1], resolved: frame::views::Resolved::View(view) });
        be.probe_slot(i, out + 24);
    });
    r.wait(e2);
    let (before, after) = (s.probe(2), s.probe(3));
    s.end(r);
    assert_eq!(first, ((ta, PROBE_RAN), (tb, PROBE_RAN)), "the slots do not show their textures in step: the test's setup is wrong");
    assert_eq!(before, (ta, PROBE_RAN), "C9.4 (C9-10): the op recorded before the slot changed read its later content (A {ta:#x}; B {tb:#x}; 0: null)");
    assert_eq!(after, (tb, PROBE_RAN), "C9.4: the op recorded after the slot changed did not read the new content (B {tb:#x}; A {ta:#x}; 0: null)");
}

/// C9.4 with a setup flush in the middle of an Execute. A slot changes inside a list after an op
/// read it (a slot scope opens: the earlier content waits for the Execute's submission); then a
/// texture is made and the setup work is flushed before the list ends. The flush is a submission
/// of its own, ahead of the Execute's. If it carried the store's newer content, the Execute's
/// submission would then apply the older scope over it: the op after the change, and every later
/// one, would read the slot's old texture. Each op must read the content of its own place.
#[test]
fn c9_a_setup_flush_inside_an_execute_does_not_put_newer_slot_content_under_an_older_scope() {
    let mut r = live_rig();
    let (ta, tb, tc) = (0xaa00_0000u32, 0xba00_0000u32, 0xca00_0000u32);
    let s = slot_scene(&mut r, [ta, tb, tc]);
    const A: u64 = 0x1091;
    const B: u64 = 0x1092;
    const C: u64 = 0x1093;
    r.texture_with(A, s.tex[0], 0);
    r.texture_with(B, s.tex[1], 0);
    let (i, j) = (51u32, 53u32);
    let out = s.out as u64;
    let v = r.execute_with_slots(&[(s.slot(i), A), (s.slot(j), B)], |be| {
        assert!(be.probe_slot(i, out) && be.probe_slot(j, out + 8), "the slot probe was not recorded");
    });
    r.wait(v);
    let first = (s.probe(0), s.probe(1));
    // The texture made in the middle of E2 (its creation is the setup work the flush carries).
    r.texture_with(C, s.tex[2], 0);
    let seq = r.event();
    let (addr_i, addr_j) = (s.slot(i) as u64, s.slot(j) as u64);
    let show = move |be: &mut VulkanBackend, addr: u64, texture: u64, n: u32| {
        let view = frame::views::View::Shader { resource: texture, desc: Some(SRV_2D) };
        be.write_view(&frame::backend::SlotView { addr, words: [seq as u32 + n, texture as u32, 1], resolved: frame::views::Resolved::View(view) });
    };
    let e2 = r.execute_with_slots(&[], |be| {
        be.probe_slot(i, out + 16);
        // Slot i comes to show B: a scope opens, the slot's earlier content (A) waits.
        show(be, addr_i, B, 1);
        // Slot j comes to show the new texture; its setup work is flushed now.
        show(be, addr_j, C, 2);
        be.flush_setup();
        be.probe_slot(i, out + 24);
        be.probe_slot(j, out + 32);
    });
    r.wait(e2);
    let (before, after_i, after_j) = (s.probe(2), s.probe(3), s.probe(4));
    // E3 reads them again: what the slots hold for good.
    let e3 = r.execute_with_slots(&[], |be| {
        be.probe_slot(i, out + 40);
        be.probe_slot(j, out + 48);
    });
    r.wait(e3);
    let kept = (s.probe(5), s.probe(6));
    s.end(r);
    assert_eq!(first, ((ta, PROBE_RAN), (tb, PROBE_RAN)), "the slots do not show their textures: the test's setup is wrong");
    assert_eq!(before, (ta, PROBE_RAN), "C9.4: the op recorded before the slot changed read its later content");
    assert_eq!((after_i, after_j), ((tb, PROBE_RAN), (tc, PROBE_RAN)), "C9.4: the ops recorded after the slots changed did not read the new content (a setup flush in between; A {ta:#x} B {tb:#x} C {tc:#x})");
    assert_eq!(kept, ((tb, PROBE_RAN), (tc, PROBE_RAN)), "the slots hold older content for good: an older scope's update was applied over a newer one");
}

/// C4 / audit P1-10, the image made while earlier batches run: its slot shows it in the Execute
/// that brings the slot, with no null frame, and the batch in flight still reads the slot's
/// earlier texture. (`hold_new` showed null in both until the GPU had passed the earlier batches.)
#[test]
fn c4_a_slot_shows_an_image_made_while_a_batch_is_in_flight_without_a_null_frame() {
    let mut r = live_rig();
    let (ta, tc) = (0xa200_0000u32, 0xc200_0000u32);
    let s = slot_scene(&mut r, [ta, 0, tc]);
    const A: u64 = 0x1023;
    const C: u64 = 0x1024;
    r.texture_with(A, s.tex[0], 0);
    let i = 11u32;
    let out = s.out as u64;
    let v = r.execute_with_slots(&[(s.slot(i), A)], |be| {
        assert!(be.probe_slot(i, out), "the slot probe was not recorded");
    });
    r.wait(v);
    let first = s.probe(0);
    let e2 = r.execute_with_slots(&[], |be| {
        slot_busy_work(be);
        be.probe_slot(i, out + 8);
    });
    // The title makes a texture while E2 runs, and E3 shows it at slot i.
    r.texture_with(C, s.tex[2], 0);
    let e3 = r.execute_with_slots(&[(s.slot(i), C)], |be| {
        be.probe_slot(i, out + 16);
    });
    let e2_done_at_e3 = r.be().completed_serial() >= e2;
    r.wait(e3);
    let (in_e2, in_e3) = (s.probe(1), s.probe(2));
    s.end(r);
    assert_eq!(first, (ta, PROBE_RAN), "the slot does not show its texture in step: the test's setup is wrong");
    assert!(!e2_done_at_e3, "E2 had completed when E3 was submitted: the test's busy work is too short to show anything");
    assert_eq!(in_e3, (tc, PROBE_RAN), "C4 (P1-10): the Execute that brought the slot of a texture made while a batch was in flight did not read it (C {tc:#x}; A {ta:#x}; 0: a null descriptor)");
    assert_eq!(in_e2, (ta, PROBE_RAN), "C4 (P1-10): the batch in flight did not read the texture slot {i} showed when it was recorded (A {ta:#x}; C {tc:#x}; 0: a null descriptor)");
}

/// C4, the volume of a real Execute: thousands of slots written at once (the descriptor helper's
/// threads, a slot update of thousands of blocks) all reach the device with that submission, and
/// all change again with the next one while the first is still running.
#[test]
fn c4_a_large_slot_update_reaches_every_slot_at_its_submission() {
    let mut r = live_rig();
    let (ta, tb) = (0xa300_0000u32, 0xb300_0000u32);
    let s = slot_scene(&mut r, [ta, tb, 0]);
    const A: u64 = 0x1025;
    const B: u64 = 0x1026;
    r.texture_with(A, s.tex[0], 0);
    r.texture_with(B, s.tex[1], 0);
    const N: u32 = 3000;
    // Slots probed: both ends, neighbours (one 32-byte block can hold two descriptors) and the middle.
    let probed = [0u32, 1, 2, 1023, 1024, 1500, 1501, N - 2, N - 1];
    let out = s.out as u64;
    // E1: even slots show A, odd slots B. Long: its probes run after the busy work.
    let first: Vec<(usize, u64)> = (0..N).map(|i| (s.slot(i), if i % 2 == 0 { A } else { B })).collect();
    let e1 = r.execute_with_slots(&first, |be| {
        slot_busy_work(be);
        for (n, &i) in probed.iter().enumerate() {
            assert!(be.probe_slot(i, out + n as u64 * 8), "the slot probe was not recorded");
        }
    });
    // E2, while E1 runs: every slot shows the other texture.
    let second: Vec<(usize, u64)> = (0..N).map(|i| (s.slot(i), if i % 2 == 0 { B } else { A })).collect();
    let e2 = r.execute_with_slots(&second, |be| {
        for (n, &i) in probed.iter().enumerate() {
            be.probe_slot(i, out + (probed.len() + n) as u64 * 8);
        }
    });
    let e1_done_at_e2 = r.be().completed_serial() >= e1;
    r.wait(e2);
    let got: Vec<(u32, u32)> = (0..2 * probed.len()).map(|n| s.probe(n)).collect();
    let report = r.be().slot_updates_report();
    s.end(r);
    println!("  {}", report.unwrap_or_default());
    assert!(!e1_done_at_e2, "E1 had completed when E2 was submitted: the test's busy work is too short to show anything");
    for (n, &i) in probed.iter().enumerate() {
        let (in_e1, in_e2) = if i % 2 == 0 { (ta, tb) } else { (tb, ta) };
        assert_eq!(got[n], (in_e1, PROBE_RAN), "C4: slot {i} in the first Execute (written with {N} slots, read while the next Execute rewrote them all)");
        assert_eq!(got[probed.len() + n], (in_e2, PROBE_RAN), "C4: slot {i} in the second Execute");
    }
}

// ---------------------------------------------------------------------------------------------
// Pass B v2: slots expanded on the card (docs/xuma/pass-b.md, src/expand.rs, src/slotstore/rows.rs)
// ---------------------------------------------------------------------------------------------

/// As `live_rig`, with the card expanding the records of view-table entries (`VKB_SLOT_EXPAND=1`)
/// and every expansion compared on the card with the renderer's own bytes (`VKB_EXPAND_CHECK=1`).
fn expand_rig() -> Rig {
    let mut r = rig();
    r.be().slot_expand_wanted(1);
    r.be().use_direct_descriptors();
    r.be().start_submitter();
    assert!(r.be().slot_expand(), "the store was made without rows: the card expands nothing (the test shows nothing)");
    r
}

/// The counts of `VulkanBackend::slot_expand_counts`, by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
struct Expanded {
    entries: u64,
    released: u64,
    rows_ready: u64,
    sweeps: u64,
    swept: u64,
    swept_null: u64,
    not_ready: u64,
    checks: u64,
    checked: u64,
    mismatch: u64,
    buffers: u64,
}

impl Rig {
    fn expanded(&mut self) -> Expanded {
        let [entries, released, rows_ready, sweeps, swept, swept_null, not_ready, checks, checked, mismatch, buffers] = self.be().slot_expand_counts().expect("a store with rows");
        Expanded { entries, released, rows_ready, sweeps, swept, swept_null, not_ready, checks, checked, mismatch, buffers }
    }

    /// As `execute_with_slots`, the index slots holding records of view-table entries (slot
    /// address, entry, generation, the texture the entry's view names), routed as live/slots.rs
    /// `xp_try` routes them.
    fn execute_with_records(&mut self, slots: &[(usize, u32, u32, u64)], record: impl FnOnce(&mut VulkanBackend)) -> u64 {
        self.event();
        let be = self.be();
        be.derived_reach();
        be.index_slots_begin();
        // (As live's route scan: the records are collected by shard, in compact runs.)
        be.begin_aside_batch();
        for &(addr, e, generation, texture) in slots {
            record_slot(be, addr, e, generation, texture);
        }
        be.flush_aside_batch();
        be.index_slots_end();
        be.refresh_dirty();
        be.begin_list(LIST, ALLOCATOR, 0);
        record(be);
        be.end_list(LIST);
        be.submit(QUEUE, &[LIST]);
        be.submitted_serial()
    }
}

/// The slot write of a view-table entry's record (`[tag, e, generation]`: a shader view of
/// `texture`) at the entry's virtual slot or at a title slot, as the renderer's own path makes it.
fn entry_view(be: &mut VulkanBackend, addr: u64, e: u32, generation: u32, texture: u64) {
    let view = frame::views::View::Shader { resource: texture, desc: Some(SRV_2D) };
    be.write_view(&frame::backend::SlotView { addr, words: [frame::views::VIEW_TAG, e, generation], resolved: frame::views::Resolved::View(view) });
}

/// The row of entry `e` is written (again). Whether it is ready.
fn make_row(be: &mut VulkanBackend, e: u32, generation: u32, texture: u64) -> bool {
    be.xp_row_begin(e, generation);
    entry_view(be, vkback::VIRT_SLOTS + u64::from(e) * 32, e, generation, texture);
    be.xp_row_end(e, generation, texture)
}

/// A title slot comes to hold the record of entry `e` (live/slots.rs `xp_try`): expanded on the
/// card when the row is or can be made ready, else written by the renderer.
fn record_slot(be: &mut VulkanBackend, addr: usize, e: u32, generation: u32, texture: u64) {
    use vkback::expand::Route;
    let index = ((addr - SLOT_HEAP_AT.with(|h| h.get())) / 32) as u32;
    // (Step F: the route scan's one-load path first, as live's `xp_scan` takes it.)
    if be.xp_fast(addr as u64, index, e, generation) {
        return;
    }
    let card = match be.xp_route(e, generation) {
        Route::Card => true,
        Route::Row => make_row(be, e, generation, texture),
        Route::Cpu => false,
    };
    if !(card && be.xp_slot(addr as u64, index, e, generation)) {
        entry_view(be, addr as u64, e, generation, texture);
    }
}

thread_local! {
    /// The address of slot 0 of the scene's view heap (`slot_scene`, the budget test's own heap).
    static SLOT_HEAP_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Pass B v2 step B: a title slot holding a view-table entry's record shows the entry's texture
/// when the card expands it from the entry's row, with one record and no slot write of the
/// renderer; a slot the renderer then writes itself is the renderer's again; and a batch in
/// flight reads the slot as it was when the batch was submitted (C4). Every expansion is compared
/// on the card with the bytes the renderer's write stores (the check: none differs).
#[test]
fn b2_an_expanded_slot_shows_its_entrys_texture_at_its_place_in_the_queue() {
    let mut r = expand_rig();
    let (ta, tb) = (0xa500_0000u32, 0xb500_0000u32);
    let s = slot_scene(&mut r, [ta, tb, 0]);
    SLOT_HEAP_AT.with(|h| h.set(s.heap));
    const A: u64 = 0x1041;
    const B: u64 = 0x1042;
    r.texture_with(A, s.tex[0], 0);
    r.texture_with(B, s.tex[1], 0);
    let (i, j, k) = (7u32, 8u32, 300u32);
    let out = s.out as u64;
    // E1: entry 3 is a view of A, entry 4 of B; slots i and k hold entry 3's record, slot j entry 4's.
    let v = r.execute_with_records(&[(s.slot(i), 3, 1, A), (s.slot(j), 4, 1, B), (s.slot(k), 3, 1, A)], |be| {
        assert!(be.probe_slot(i, out) && be.probe_slot(j, out + 8) && be.probe_slot(k, out + 16), "the slot probe was not recorded");
    });
    r.wait(v);
    let first = (s.probe(0), s.probe(1), s.probe(2));
    let c1 = r.expanded();
    // E2: slot i takes entry 4's record (expanded); slot j is written by the renderer with a view
    // of A that is no entry's record path (a slot write of its own).
    let seq = r.event();
    let addr_j = s.slot(j) as u64;
    let v = r.execute_with_records(&[(s.slot(i), 4, 1, B)], |be| {
        let view = frame::views::View::Shader { resource: A, desc: Some(SRV_2D) };
        be.write_view(&frame::backend::SlotView { addr: addr_j, words: [seq as u32, A as u32, 1], resolved: frame::views::Resolved::View(view) });
        be.probe_slot(i, out + 24);
        be.probe_slot(j, out + 32);
    });
    r.wait(v);
    let second = (s.probe(3), s.probe(4));
    let c2 = r.expanded();
    // E3: long, reads slot i at its end. E4, while E3 runs: slot i holds entry 3's record again.
    let e3 = r.execute_with_records(&[], |be| {
        slot_busy_work(be);
        be.probe_slot(i, out + 40);
    });
    let e4 = r.execute_with_records(&[(s.slot(i), 3, 1, A)], |be| {
        be.probe_slot(i, out + 48);
    });
    let e3_done_at_e4 = r.be().completed_serial() >= e3;
    r.wait(e4);
    let (in_e3, in_e4) = (s.probe(5), s.probe(6));
    let c4 = r.expanded();
    let report = r.be().slot_updates_report();
    s.end(r);
    println!("  {}", report.unwrap_or_default());
    assert_eq!(first, ((ta, PROBE_RAN), (tb, PROBE_RAN), (ta, PROBE_RAN)), "expanded slots do not show their entries' textures (A {ta:#x}, B {tb:#x}; 0: a null descriptor)");
    assert_eq!((c1.entries, c1.rows_ready, c1.released), (3, 2, 0), "three records expanded from two rows, no slot written by the renderer: {c1:?}");
    assert_eq!(second, ((tb, PROBE_RAN), (ta, PROBE_RAN)), "slot {i} expanded from another row, slot {j} written by the renderer over an expansion (B {tb:#x}, A {ta:#x})");
    assert_eq!((c2.entries, c2.rows_ready, c2.released), (4, 2, 1), "one more record on the card, no row written again, slot {j} given back to the renderer: {c2:?}");
    assert!(!e3_done_at_e4, "E3 had completed when E4 was submitted: the test's busy work is too short to show anything");
    assert_eq!(in_e3, (tb, PROBE_RAN), "C4: the batch in flight did not read the texture the expanded slot showed when it was recorded (B {tb:#x}; A {ta:#x})");
    assert_eq!(in_e4, (ta, PROBE_RAN), "C4: the Execute that brought the slot's new record did not read its texture (A {ta:#x}; B {tb:#x})");
    assert_eq!((c4.not_ready, c4.mismatch), (0, 0), "rule 32: an expansion from a row not ready, or an expanded slot that differs from the renderer's bytes: {c4:?}");
    assert_eq!((c4.checks, c4.checked), (c4.entries, c4.entries), "every expansion was to be compared on the card: {c4:?}");
}

/// Pass B v2: a row that changes takes its slots along at the same place of the queue (the
/// sweep). A row written again under the same generation (its image remade or replaced) shows
/// in every slot expanded from it without a record for any of them; an entry freed or given
/// another view (another generation) leaves the slots that still hold its old record showing the
/// old view until the title writes them (the console's heap keeps a record's bytes).
#[test]
fn b2_a_row_that_changes_takes_its_slots_along() {
    let mut r = expand_rig();
    let (ta, tb) = (0xa600_0000u32, 0xb600_0000u32);
    let s = slot_scene(&mut r, [ta, tb, 0]);
    SLOT_HEAP_AT.with(|h| h.set(s.heap));
    const A: u64 = 0x1051;
    const B: u64 = 0x1052;
    r.texture_with(A, s.tex[0], 0);
    r.texture_with(B, s.tex[1], 0);
    let (i, j) = (21u32, 22u32);
    let out = s.out as u64;
    let v = r.execute_with_records(&[(s.slot(i), 5, 1, A), (s.slot(j), 5, 1, A)], |be| {
        assert!(be.probe_slot(i, out) && be.probe_slot(j, out + 8), "the slot probe was not recorded");
    });
    r.wait(v);
    let first = (s.probe(0), s.probe(1));
    // The row is written again under the same generation, showing B (as when its image is
    // replaced): no slot gets a record.
    r.event();
    let v = r.execute_with_records(&[], |be| {
        be.probe_slot(i, out + 16);
        be.probe_slot(j, out + 24);
    });
    r.wait(v);
    let unchanged = (s.probe(2), s.probe(3));
    r.event();
    let be = r.be();
    be.index_slots_begin();
    assert!(make_row(be, 5, 1, B), "the row was not ready after its second write");
    be.index_slots_end();
    let v = r.execute_with_records(&[], |be| {
        be.probe_slot(i, out + 32);
        be.probe_slot(j, out + 40);
    });
    r.wait(v);
    let swept = (s.probe(4), s.probe(5));
    let c1 = r.expanded();
    // The entry is given another view: generation 2, of A. Slot i gets the new record; slot j
    // still holds the old one.
    r.event();
    r.be().xp_entry_changed(5, 2);
    let v = r.execute_with_records(&[(s.slot(i), 5, 2, A)], |be| {
        be.probe_slot(i, out + 48);
        be.probe_slot(j, out + 56);
    });
    r.wait(v);
    let freed = (s.probe(6), s.probe(7));
    let c2 = r.expanded();
    // Step G: the card's counts of the rows' slots are those the records imply, at every update
    // read back (one follower of generation 2 and one slot still showing generation 1's view).
    // Step F, S4: the image of the freed generation is held while slot j shows its view, and
    // let go once the card answers that no slot shows a freed view of the entry: after slot j
    // took another record, not before.
    let round = |r: &mut Rig, slots: &[(usize, u32, u32, u64)]| {
        r.be().xp_present();
        r.present();
        let v = r.execute_with_records(slots, |be| {
            be.probe_slot(i, out + 64);
        });
        r.wait(v);
        r.be().retire_now();
        r.be().xp_present();
        r.be().xp_row_named(5).1
    };
    let held_before = r.be().xp_row_named(5).1;
    let held_shown = [round(&mut r, &[]), round(&mut r, &[])];
    let mut held_after = round(&mut r, &[(s.slot(j), 5, 2, A)]);
    for _ in 0..3 {
        if held_after != 0 {
            held_after = round(&mut r, &[]);
        }
    }
    let c3 = r.expanded();
    let counted = r.be().slot_count_check().expect("a store with rows and the check");
    s.end(r);
    assert_eq!((held_before, held_shown), (1, [1, 1]), "the image of the freed generation is to be held while a slot still shows its view");
    assert_eq!(held_after, 0, "the image of the freed generation was still held after its last slot took another record and the card answered");
    assert_eq!((c3.not_ready, c3.mismatch), (0, 0), "rule 32: {c3:?}");
    assert!(counted[0] >= 2 && counted[1] >= 2, "the rows' counts were not read back from the card: {counted:?}");
    assert_eq!((counted[2], counted[3]), (0, 0), "rule 32: the card's counts of a row's slots differ from the records sent: {counted:?}");
    assert_eq!(counted[4], 0, "rule 32 (step E): the renderer wrote a slot the card owned with no release before: {counted:?}");
    assert_eq!(first, ((ta, PROBE_RAN), (ta, PROBE_RAN)), "the slots do not show their entry's texture: the test's setup is wrong");
    assert_eq!(unchanged, ((ta, PROBE_RAN), (ta, PROBE_RAN)), "expanded slots changed although neither they nor their row did");
    assert_eq!(swept, ((tb, PROBE_RAN), (tb, PROBE_RAN)), "the slots expanded from a row written again do not show what the row shows now (B {tb:#x}; A {ta:#x}; 0: null)");
    assert_eq!((c1.entries, c1.swept, c1.swept_null), (2, 2, 0), "two slots expanded once, both expanded again by the sweep: {c1:?}");
    assert_eq!(freed, ((ta, PROBE_RAN), (tb, PROBE_RAN)), "after the entry changed: the slot with its new record shows the new view (A {ta:#x}); the slot that still holds the old record shows the old view (B {tb:#x}) until the title writes it, as on the console (0: nulled)");
    assert_eq!((c2.entries, c2.swept_null), (3, 1), "one slot expanded from the new generation, the slot of the old one let go by the sweep: {c2:?}");
    assert_eq!((c2.not_ready, c2.mismatch), (0, 0), "rule 32: {c2:?}");
}

/// C9.4 with an expansion: a slot that takes another entry's record inside one Execute, after an
/// op that reads it was recorded. The op before reads the first entry's texture, the op after the
/// second's: the expansion belongs to a slot scope behind the first op, as a slot write does.
#[test]
fn b2_a_slot_expanded_inside_an_execute_shows_each_op_its_content_at_that_op() {
    let mut r = expand_rig();
    let (ta, tb) = (0xa700_0000u32, 0xb700_0000u32);
    let s = slot_scene(&mut r, [ta, tb, 0]);
    SLOT_HEAP_AT.with(|h| h.set(s.heap));
    const A: u64 = 0x1061;
    const B: u64 = 0x1062;
    r.texture_with(A, s.tex[0], 0);
    r.texture_with(B, s.tex[1], 0);
    let (i, j) = (31u32, 33u32);
    let out = s.out as u64;
    let v = r.execute_with_records(&[(s.slot(i), 6, 1, A), (s.slot(j), 7, 1, B)], |be| {
        assert!(be.probe_slot(i, out) && be.probe_slot(j, out + 8), "the slot probe was not recorded");
    });
    r.wait(v);
    let first = (s.probe(0), s.probe(1));
    let addr = s.slot(i);
    let e2 = r.execute_with_records(&[], |be| {
        be.probe_slot(i, out + 16);
        record_slot(be, addr, 7, 1, B);
        be.probe_slot(i, out + 24);
    });
    r.wait(e2);
    let (before, after) = (s.probe(2), s.probe(3));
    let c = r.expanded();
    s.end(r);
    assert_eq!(first, ((ta, PROBE_RAN), (tb, PROBE_RAN)), "the slots do not show their entries' textures: the test's setup is wrong");
    assert_eq!(before, (ta, PROBE_RAN), "C9.4: the op recorded before the slot's expansion read its later content (A {ta:#x}; B {tb:#x}; 0: null)");
    assert_eq!(after, (tb, PROBE_RAN), "C9.4: the op recorded after the slot's expansion did not read the new content (B {tb:#x}; A {ta:#x}; 0: null)");
    assert_eq!((c.entries, c.rows_ready, c.not_ready, c.mismatch), (3, 2, 0, 0), "{c:?}");
}

/// One contract for every category of view (identity, the address and stride words a shader
/// reads, the descriptors of every binding): a view-table entry's row holds exactly what the
/// renderer's slot write of the same view stores at a title slot, a slot expanded from the row
/// answers the same view address, and the card's copy of the row is the row (the check). The
/// categories a program can store through, and those with no row's form, are refused by the one
/// place that decides (`xp_expandable`) and keep the renderer's slot write.
#[test]
fn b2_every_category_of_view_is_in_a_row_what_the_slot_write_stores() {
    use frame::views::View;
    let mut r = expand_rig();
    let (ta, tb) = (0xa900_0000u32, 0xb900_0000u32);
    let s = slot_scene(&mut r, [ta, tb, 0]);
    SLOT_HEAP_AT.with(|h| h.set(s.heap));
    const A: u64 = 0x1081;
    const BUF: u64 = 0x1082;
    r.texture_with(A, s.tex[0], 0);
    r.buffer(BUF, s.tex[1], 4096);
    // D3D12 buffer views of BUF: (format, dimension 1, ..) with FirstElement, NumElements,
    // StructureByteStride, Flags at words 4-8 (shader views) or 2-8 (unordered views).
    let categories: Vec<(&str, View)> = vec![
        ("texture, shader view", View::Shader { resource: A, desc: Some(SRV_2D) }),
        ("buffer, raw shader view", View::Shader { resource: BUF, desc: Some([39, 1, 0, 0, 2, 0, 64, 0, 1, 0]) }),
        ("buffer, structured shader view", View::Shader { resource: BUF, desc: Some([0, 1, 0, 0, 1, 0, 32, 16, 0, 0]) }),
        ("buffer, typed shader view", View::Shader { resource: BUF, desc: Some([42, 1, 0, 0, 0, 0, 128, 0, 0, 0]) }),
        ("constant buffer view", View::Constant { address: s.tex[1] as u64 + 256, size: 256 }),
        ("buffer, unordered view", View::Unordered { resource: BUF, counter: 0, desc: Some([39, 1, 0, 0, 64, 0, 0, 0, 1, 0]) }),
        ("texture, unordered view", View::Unordered { resource: A, counter: 0, desc: Some(SRV_2D) }),
        ("sampler", View::Sampler([0; 13])),
        ("ray-tracing structure's view", View::Shader { resource: 0, desc: Some([0, 11, 0, 0, 0, 0, 0, 0, 0, 0]) }),
        ("shader view without description", View::Shader { resource: A, desc: None }),
    ];
    let seq = r.event();
    let heap = s.heap;
    let be = r.be();
    be.derived_reach();
    be.index_slots_begin();
    // Category n: entry 40 + n, its row; slot 100 + n written by the renderer, slot 200 + n expanded.
    let (mut rows, mut refused, mut hooked) = (vec![], vec![], vec![]);
    for (n, (name, view)) in categories.iter().enumerate() {
        let (e, a, b) = (40 + n as u32, 100 + n as u32, 200 + n as u32);
        let write = |be: &mut VulkanBackend, addr: u64, words: [u32; 3]| be.write_view(&frame::backend::SlotView { addr, words, resolved: frame::views::Resolved::View(view.clone()) });
        match VulkanBackend::xp_expandable(view) {
            Ok(resource) => {
                be.xp_row_begin(e, 1);
                write(be, vkback::VIRT_SLOTS + u64::from(e) * 32, [frame::views::VIEW_TAG, e, 1]);
                if !be.xp_row_end(e, 1, resource) {
                    hooked.push(*name);
                    continue;
                }
                assert!(be.xp_slot((heap + b as usize * 32) as u64, b, e, 1), "{name}: not expanded");
                write(be, (heap + a as usize * 32) as u64, [seq as u32, n as u32, 1]);
                rows.push((*name, e, a, b));
            }
            Err(_) => refused.push(*name),
        }
    }
    be.index_slots_end();
    be.begin_list(LIST, ALLOCATOR, 0);
    assert!(be.probe_slot(200, s.out as u64), "the slot probe was not recorded");
    be.end_list(LIST);
    be.submit(QUEUE, &[LIST]);
    let v = be.submitted_serial();
    r.wait(v);
    let probe = s.probe(0);
    let c = r.expanded();
    let mut wrong = vec![];
    for &(name, e, a, b) in &rows {
        let be = r.be();
        let (row, _) = be.slot_contract(vkback::VIEWS_AT + e, 0);
        let (slot, address) = be.slot_contract(a, (heap + a as usize * 32) as u64);
        let (_, expanded) = be.slot_contract(b, (heap + b as usize * 32) as u64);
        // (A buffer view the card built from one record at the renderer's slot, step C: the
        // store holds no descriptor of it to compare; its bytes are checked against the
        // driver's by the store's own test.)
        let on_card = c.buffers > 0 && slot[..slot.len() - 3].iter().all(|w| *w == 0);
        if row != slot && !on_card {
            let at = row.iter().zip(&slot).position(|(x, y)| x != y);
            wrong.push(format!("{name}: the row's words are not the slot write's (first at word {at:?})"));
        }
        if address != expanded {
            wrong.push(format!("{name}: the slot write answers view address {address:#x}, the expanded slot {expanded:#x}"));
        }
    }
    s.end(r);
    println!("  in rows: {:?}; rows that need the renderer: {hooked:?}; refused: {refused:?}", rows.iter().map(|x| x.0).collect::<Vec<_>>());
    assert!(wrong.is_empty(), "a category's row is not what the renderer's slot write stores:
  {}", wrong.join("
  "));
    assert_eq!(refused, ["buffer, unordered view", "texture, unordered view", "sampler", "ray-tracing structure's view", "shader view without description"], "the categories the card must not expand");
    // (The raw view of this scene keeps the renderer on this device: listed, not required.)
    for must in ["texture, shader view", "buffer, structured shader view", "constant buffer view"] {
        assert!(rows.iter().any(|x| x.0 == must), "{must}: no row was made ready (the test shows nothing of it)");
    }
    assert_eq!(probe, (ta, PROBE_RAN), "the expanded texture slot does not show its texture");
    assert_eq!((c.checked, c.mismatch, c.not_ready), (rows.len() as u64, 0, 0), "every expansion compared on the card with its row: {c:?}");
}

#[test]
#[ignore = "study: prints the driver's buffer descriptors on umem's device"]
fn b2_study_buffer_descriptors() {
    let mut r = expand_rig();
    let s = slot_scene(&mut r, [1, 2, 3]);
    let b = 0x2000_0000_0000u64;
    let cases = [(b + 0x1000, 0x100), (b + 0x1004, 0x100), (b + 0x2000, 0x100), (b + 0x1000, 0x104), (b + 0x1000, 0x1cf9abe0), (b + (1 << 30), 0x100), (b + (1 << 34), 0x100), (b + (1 << 36) + 0x1000, 0x100), (0x280beaa8e3e4, 0x1cf9abe0), (0x280beaa8e3e4, 0x100), (0x80beaa8e3e4, 0x100), (0x80beaa8e3e4, 0x1cf9abe0), (0x1000, 0x100), (s.tex[0] as u64 + b, 0x100)];
    for l in r.be().bufdesc_diag(&cases) {
        println!("  {l}");
    }
    // The same view many times, and random ones: which words ever differ from the plain form.
    let same = r.be().bufdesc_diag(&vec![(0x280beaa8e3e4, 0x1cf9abe0); 4000]);
    let mut kinds = std::collections::BTreeMap::new();
    for l in &same[1..] {
        *kinds.entry(l.clone()).or_insert(0u32) += 1;
    }
    println!("  the same view 4000 times: {kinds:?}");
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let random: Vec<(u64, u64)> = (0..4000).map(|_| ((next() & 0x7fff_ffff_fffc).max(256), ((next() as u32 as u64) & 0x7fff_fffc).max(4))).collect();
    let mut tails = std::collections::BTreeMap::new();
    for (l, &(a, r)) in r.be().bufdesc_diag(&random)[1..].iter().zip(&random) {
        let hex = l.split(": ").nth(1).unwrap();
        let plain = format!("{}{}", a.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect::<String>(), (r as u32).to_le_bytes().iter().map(|b| format!("{b:02x}")).collect::<String>());
        *tails.entry((hex[..24] == plain[..24], hex[24..].to_string())).or_insert(0u32) += 1;
    }
    println!("  4000 random views: (address and range plain, last word) -> count: {tails:?}");
    s.end(r);
}

/// Pass B v2 step C: a constant buffer view its record names whole is built on the card from
/// one record (the driver's template, the title window's address): a list op reads the view's
/// first word through the slot. Then the same slot takes a view-table entry's record (expanded
/// from its row), then the constant view again: each op reads what the slot holds at its place.
#[test]
fn b2_a_buffer_view_named_whole_is_built_on_the_card() {
    let mut r = expand_rig();
    let (ta, tb) = (0xa800_0000u32, 0xb800_0000u32);
    let s = slot_scene(&mut r, [ta, tb, 0]);
    SLOT_HEAP_AT.with(|h| h.set(s.heap));
    const B: u64 = 0x1072;
    r.texture_with(B, s.tex[1], 0);
    let (i, j) = (42u32, 43u32);
    let out = s.out as u64;
    let constant = |be: &mut VulkanBackend, addr: usize, at: usize, seq: u32| {
        let view = frame::views::View::Constant { address: at as u64, size: 256 };
        be.write_view(&frame::backend::SlotView { addr: addr as u64, words: [seq, 7, 1 << 30], resolved: frame::views::Resolved::View(view) });
    };
    let (slot_i, slot_j, mem_a) = (s.slot(i), s.slot(j), s.tex[0]);
    // E1: slot i is a constant view of A's memory, slot j (the next slot
    // ) holds entry 9's record, a view of texture B.
    r.event();
    let be = r.be();
    be.derived_reach();
    be.index_slots_begin();
    constant(be, slot_i, mem_a, 1);
    record_slot(be, slot_j, 9, 1, B);
    be.index_slots_end();
    be.begin_list(LIST, ALLOCATOR, 0);
    assert!(be.probe_buffer_slot(i, out, true) && be.probe_slot(j, out + 8), "the slot probe was not recorded");
    be.end_list(LIST);
    be.submit(QUEUE, &[LIST]);
    let v = be.submitted_serial();
    r.wait(v);
    let first = (s.probe(0), s.probe(1));
    let c1 = r.expanded();
    // E2: slot i takes entry 9's record; E3: the constant view again.
    let v = r.execute_with_records(&[(slot_i, 9, 1, B)], |be| {
        be.probe_slot(i, out + 16);
    });
    r.wait(v);
    let second = s.probe(2);
    r.event();
    let be = r.be();
    be.index_slots_begin();
    constant(be, slot_i, mem_a, 2);
    be.index_slots_end();
    be.begin_list(LIST, ALLOCATOR, 0);
    be.probe_buffer_slot(i, out + 24, true);
    be.probe_slot(j, out + 32);
    be.end_list(LIST);
    be.submit(QUEUE, &[LIST]);
    let v = be.submitted_serial();
    r.wait(v);
    let third = (s.probe(3), s.probe(4));
    let c3 = r.expanded();
    s.end(r);
    if c1.buffers == 0 {
        eprintln!("this driver's buffer descriptors are not a template (or no title window): buffer views stay on the renderer's job, nothing to check");
        return;
    }
    assert_eq!(first, ((ta, PROBE_RAN), (tb, PROBE_RAN)), "the constant view built on the card does not read its memory's first word (A's {ta:#x}), or its neighbour's expansion is wrong (B {tb:#x})");
    assert_eq!(second, (tb, PROBE_RAN), "the slot expanded from a row over a buffer view the card built");
    assert_eq!(third, ((ta, PROBE_RAN), (tb, PROBE_RAN)), "the constant view built again over an expanded slot, its neighbour untouched");
    assert_eq!((c3.buffers, c3.entries, c3.not_ready, c3.mismatch), (2, 2, 0, 0), "two buffer views and two entry records on the card: {c3:?}");
}

/// The budget with rows (the rule stays "an image is named while a slot shows it"): as
/// `p1_11_allocations_past_the_budget_evict_idle_copies_and_succeed`, every slot holding a
/// view-table entry's record expanded on the card. Rows whose last slot took another record stop
/// naming their image at the present, so allocations past the limit evict those images and
/// succeed, while the rows four slots still use keep theirs (they read right in every round).
#[test]
fn b2_rows_no_slot_uses_let_the_budget_evict_their_images() {
    let mut r = expand_rig();
    const SIDE_B: u32 = 256;
    const LAYERS: u16 = 2;
    const TEX_BYTES: u64 = (SIDE_B * SIDE_B * 4) as u64 * LAYERS as u64;
    const ROUNDS: usize = 10;
    let pages_per = TEX_BYTES / PAGE;
    let textures = 4 + ROUNDS * 4;
    let w = window_low(256 * MIB);
    let mut title = Title::new(&r.mem, textures as u64 * pages_per + 1);
    let (tex0, out, heap) = (w, w + 128 * MIB as usize, w + 160 * MIB as usize);
    let at = |n: usize| tex0 + n * TEX_BYTES as usize;
    let tag = |n: usize| 0x1200_0000u32 + ((n as u32) << 16);
    for n in 0..textures {
        for p in 0..pages_per {
            title.map(at(n) + (p * PAGE) as usize, n as u64 * pages_per + p);
        }
        fill_words(at(n), (TEX_BYTES / 4) as usize, tag(n));
    }
    title.map(out, textures as u64 * pages_per);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    r.view_heap(heap);
    SLOT_HEAP_AT.with(|h| h.set(heap));
    let slot = |i: u32| heap + i as usize * 32;
    let id = |n: usize| 0x3100 + n as u64;
    let books = umem::budget::for_device(r.mem.device().handle()).expect("the device's books");
    let outp = out as u64;
    // Entry n is the view of texture n. The four that stay shown (slots 4-7).
    let mut stay = vec![];
    for n in 0..4 {
        r.texture_sized(id(n), at(n), SIDE_B, LAYERS);
        stay.push((slot(4 + n as u32), n as u32, 1, id(n)));
    }
    let v = r.execute_with_records(&stay, |be| {
        assert!(be.probe_slot(4, outp), "the slot probe was not recorded");
    });
    r.wait(v);
    r.be().xp_present();
    r.present();
    let limit = books.held_on(Kind::Vram) + 12 * MIB;
    books.set_cap(Kind::Vram, Some(limit));
    let before = books.report();
    let mut wrong = vec![];
    for round in 0..ROUNDS {
        let first = 4 + round * 4;
        let mut slots = vec![];
        for k in 0..4 {
            r.texture_sized(id(first + k), at(first + k), SIDE_B, LAYERS);
            slots.push((slot(k as u32), (first + k) as u32, 1, id(first + k)));
        }
        let v = r.execute_with_records(&slots, |be| {
            for i in 0..8u32 {
                be.probe_slot(i, outp + u64::from(i) * 8);
            }
        });
        r.wait(v);
        for i in 0..8usize {
            let want = if i < 4 { tag(first + i) } else { tag(i - 4) };
            let got = unsafe { (rd(out + i * 8), rd(out + i * 8 + 4)) };
            if got != (want, PROBE_RAN) {
                wrong.push(format!("round {round} slot {i}: read {:#x} (mark {:#x}), its texture is {want:#x}", got.0, got.1));
            }
        }
        r.be().xp_present();
        r.present();
    }
    let after = books.report();
    let held = books.held_on(Kind::Vram);
    let reclaim = r.be().reclaim_report();
    let c = r.expanded();
    books.set_cap(Kind::Vram, None);
    title.end();
    r.end();
    println!("  {after}\n{reclaim}");
    assert!(wrong.is_empty(), "a slot expanded on the card did not show its texture under memory pressure (0: a null descriptor):\n  {}", wrong.join("\n  "));
    assert_eq!(after.overruns, before.overruns, "allocations passed the memory limit (rule 32) although the images of rows no slot used could be evicted");
    assert!(held <= limit, "VRAM held {held} past the limit {limit}");
    assert!(after.reclaimed.1 > before.reclaimed.1, "nothing was evicted although {} MiB of copies were made within {} MiB: rows no slot uses kept naming their images (or the limit did not bind)", textures as u64 * TEX_BYTES >> 20, 12);
    assert_eq!(c.entries, (4 + ROUNDS * 4) as u64, "every record was to be expanded on the card: {c:?}");
    assert_eq!((c.not_ready, c.mismatch), (0, 0), "rule 32: {c:?}");
}

// ---------------------------------------------------------------------------------------------
// The budget enforces (audit P1-11)
// ---------------------------------------------------------------------------------------------

/// Audit P1-11: the budget is one authority that enforces. The VRAM limit is cut to what the
/// renderer holds plus three image blocks; the title then streams in ten rounds of four textures
/// (20 MiB of copies in all), each round shown at the same four slots, while four textures of the
/// first round stay shown at four other slots. Every allocation past the limit must be met by
/// evicting copies no slot shows (and succeed): no overrun of the limit, no null slot, and the
/// textures that stay shown are never evicted (they read right in every round).
#[test]
fn p1_11_allocations_past_the_budget_evict_idle_copies_and_succeed() {
    let mut r = live_rig();
    const SIDE_B: u32 = 256;
    const LAYERS: u16 = 2;
    const TEX_BYTES: u64 = (SIDE_B * SIDE_B * 4) as u64 * LAYERS as u64;
    const ROUNDS: usize = 10;
    let pages_per = TEX_BYTES / PAGE;
    let textures = 4 + ROUNDS * 4;
    let w = window_low(256 * MIB);
    let mut title = Title::new(&r.mem, textures as u64 * pages_per + 1);
    let (tex0, out, heap) = (w, w + 128 * MIB as usize, w + 160 * MIB as usize);
    let at = |n: usize| tex0 + n * TEX_BYTES as usize;
    let tag = |n: usize| 0x1100_0000u32 + ((n as u32) << 16);
    for n in 0..textures {
        for p in 0..pages_per {
            title.map(at(n) + (p * PAGE) as usize, n as u64 * pages_per + p);
        }
        fill_words(at(n), (TEX_BYTES / 4) as usize, tag(n));
    }
    title.map(out, textures as u64 * pages_per);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    r.view_heap(heap);
    let slot = |i: u32| heap + i as usize * 32;
    let id = |n: usize| 0x3000 + n as u64;
    let books = umem::budget::for_device(r.mem.device().handle()).expect("the device's books");
    let outp = out as u64;
    // The four textures that stay shown (slots 4-7), made and read once: the renderer then holds
    // what it holds without the stream (descriptor buffers, staging, the fill rings made at the
    // first fill, one image block).
    let mut stay = vec![];
    for n in 0..4 {
        r.texture_sized(id(n), at(n), SIDE_B, LAYERS);
        stay.push((slot(4 + n as u32), id(n)));
    }
    let v = r.execute_with_slots(&stay, |be| {
        assert!(be.probe_slot(4, outp), "the slot probe was not recorded");
    });
    r.wait(v);
    r.present();
    // The limit: that and three image blocks more.
    let limit = books.held_on(Kind::Vram) + 12 * MIB;
    books.set_cap(Kind::Vram, Some(limit));
    let before = books.report();
    let mut wrong = vec![];
    for round in 0..ROUNDS {
        let first = 4 + round * 4;
        let mut slots = vec![];
        for k in 0..4 {
            r.texture_sized(id(first + k), at(first + k), SIDE_B, LAYERS);
            slots.push((slot(k as u32), id(first + k)));
        }
        let v = r.execute_with_slots(&slots, |be| {
            for i in 0..8u32 {
                be.probe_slot(i, outp + u64::from(i) * 8);
            }
        });
        r.wait(v);
        for i in 0..8usize {
            let want = if i < 4 { tag(first + i) } else { tag(i - 4) };
            let got = unsafe { (rd(out + i * 8), rd(out + i * 8 + 4)) };
            if got != (want, PROBE_RAN) {
                wrong.push(format!("round {round} slot {i}: read {:#x} (mark {:#x}), its texture is {want:#x}", got.0, got.1));
            }
        }
        r.present();
    }
    let after = books.report();
    let held = books.held_on(Kind::Vram);
    let reclaim = r.be().reclaim_report();
    let signatures = r.be().reserve_signatures_agree();
    books.set_cap(Kind::Vram, None);
    title.end();
    r.end();
    println!("  {after}
{reclaim}");
    assert!(signatures, "C3: a signature of the reserve's sets is not its set (after ten rounds of evictions)");
    assert!(wrong.is_empty(), "P1-11: a slot did not show its texture under memory pressure (0: a null descriptor):\n  {}", wrong.join("\n  "));
    assert_eq!(after.overruns, before.overruns, "P1-11: allocations passed the memory limit (rule 32) although copies no slot showed could be evicted");
    assert!(held <= limit, "P1-11: VRAM held {held} past the limit {limit}");
    assert!(after.reclaimed.1 > before.reclaimed.1, "P1-11: nothing was evicted although {} MiB of copies were made within {} MiB: the limit did not bind (the test shows nothing)", textures as u64 * TEX_BYTES >> 20, 12);
}

/// docs/xuma/streaming.md section 10 (vk312): the card at its limit with two blocks of texture
/// copies in which every other copy is shown by a slot. A texture twice a copy's size then needs
/// a contiguous range no window of idle copies gives, and no block is idle copies alone: until
/// 2026-12-09 the allocation passed the limit (rule 32). A block of copies is emptied whole
/// instead: its idle copies evicted, the ones slots show released and made again when their
/// records are read again. No overrun, the large texture reads right, and so does every texture
/// the slots show at the next Execute.
/// The copies made again are objects' textures made at a slot write with this present's refresh
/// budget spent: their first fill is owed ahead of the lists all the same (a texture a slot
/// shows is never left unfilled behind it), with the per-texture path and with the stream's.
#[test]
fn a_block_of_copies_is_evacuated_before_an_allocation_passes_the_limit() {
    for level in [0u32, 1] {
        let mut r = live_rig();
        r.be().set_texstream(level);
        const SIDE_B: u32 = 256;
        const SMALL: u64 = (SIDE_B * SIDE_B * 4) as u64 * 2;
        const LARGE: u64 = (SIDE_B * SIDE_B * 4) as u64 * 4;
        const N: usize = 16;
        let pages = (N as u64 * SMALL + LARGE) / PAGE;
        let w = window_low(256 * MIB);
        let mut title = Title::new(&r.mem, pages + 1);
        let (tex0, out, heap) = (w, w + 128 * MIB as usize, w + 160 * MIB as usize);
        let at = |n: usize| tex0 + n * SMALL as usize;
        let tag = |n: usize| 0x3300_0000u32 + ((n as u32) << 16);
        for p in 0..pages {
            title.map(tex0 + (p * PAGE) as usize, p);
        }
        for n in 0..N {
            fill_words(at(n), (SMALL / 4) as usize, tag(n));
        }
        fill_words(at(N), (LARGE / 4) as usize, tag(N));
        title.map(out, pages);
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        r.view_heap(heap);
        let slot = |i: u32| heap + i as usize * 32;
        let id = |n: usize| 0x7000 + n as u64;
        let books = umem::budget::for_device(r.mem.device().handle()).expect("the device's books");
        let outp = out as u64;
        // One texture made and read: the renderer holds what it holds without the copies.
        r.texture_sized(id(0), at(0), SIDE_B, 2);
        let v = r.execute_with_slots(&[(slot(0), id(0))], |be| {
            assert!(be.probe_slot(0, outp), "the slot probe was not recorded");
        });
        r.wait(v);
        // The other fifteen, each shown at its slot: two blocks of copies.
        let mut shown = vec![(slot(0), id(0))];
        for n in 1..N {
            r.texture_sized(id(n), at(n), SIDE_B, 2);
            shown.push((slot(n as u32), id(n)));
        }
        let v = r.execute_with_slots(&shown, |_| {});
        r.wait(v);
        // Every other slot shows texture 0 instead: the odd textures are idle, between shown ones.
        let odd: Vec<(usize, u64)> = (1..N).step_by(2).map(|n| (slot(n as u32), id(0))).collect();
        let v = r.execute_with_slots(&odd, |_| {});
        r.wait(v);
        // The limit: what is held once the spare blocks went back. With presents at the limit
        // (level 1) the reserve evacuates a block ahead of the allocation; without (level 0) the
        // reclaimer does at the allocation.
        books.set_cap(Kind::Vram, Some(books.held_on(Kind::Vram)));
        if level == 0 {
            // (The arena's maker may still hand over a block asked for ahead.)
            std::thread::sleep(std::time::Duration::from_millis(200));
            r.be().arena_give_back_empty();
        } else {
            r.present();
            r.present();
        }
        let limit = books.held_on(Kind::Vram);
        books.set_cap(Kind::Vram, Some(limit));
        let before = books.report();
        let counts = r.be().reclaim_report();
        // An Execute as the live loop makes it: the slots written, then the records of the slots
        // released meanwhile read again (`Live::retry_slot_reads`: here, what each slot shows).
        let mut showing: std::collections::HashMap<usize, u64> = (0..N).map(|n| (slot(n as u32), if n % 2 == 0 { id(n) } else { id(0) })).collect();
        let mut execute = |r: &mut Rig, slots: &[(usize, u64)], record: &dyn Fn(&mut VulkanBackend)| {
            let seq = r.event();
            let be = r.be();
            be.derived_reach();
            be.index_slots_begin();
            let write = |be: &mut VulkanBackend, addr: usize, texture: u64, pass: u32| {
                let view = frame::views::View::Shader { resource: texture, desc: Some(SRV_2D) };
                be.write_view(&frame::backend::SlotView { addr: addr as u64, words: [seq as u32, texture as u32, pass], resolved: frame::views::Resolved::View(view) });
            };
            for &(addr, texture) in slots {
                showing.insert(addr, texture);
                write(be, addr, texture, 1);
            }
            for addr in be.retry_slots_now() {
                if let Some(&texture) = showing.get(&(addr as usize)) {
                    write(be, addr as usize, texture, 2);
                }
            }
            be.index_slots_end();
            be.refresh_dirty();
            be.begin_list(LIST, ALLOCATOR, 0);
            record(be);
            be.end_list(LIST);
            be.submit(QUEUE, &[LIST]);
            be.submitted_serial()
        };
        let (errors, said) = (umem::loud::total(), umem::loud::count("budget: slots released by an evacuation at the limit read null in this submission (their records are read again at the next Execute)"));
        // The large texture, shown at slot 20 and read.
        r.texture_sized(id(N), at(N), SIDE_B, 4);
        let v = execute(&mut r, &[(slot(20), id(N))], &|be| {
            be.probe_slot(20, outp);
        });
        r.wait(v);
        let large = unsafe { (rd(out), rd(out + 4)) };
        // The next Execute reads the records of the even slots again (the live loop's retries do;
        // here the test writes them), with the refresh budget of the present spent.
        r.be().refresh_budget_spent();
        let even: Vec<(usize, u64)> = (0..N).step_by(2).map(|n| (slot(n as u32), id(n))).collect();
        let v = execute(&mut r, &even, &|be| {
            for n in (0..N).step_by(2) {
                be.probe_slot(n as u32, outp + 8 + n as u64 * 4);
            }
        });
        r.wait(v);
        // (At the limit, level 0, the block freed went to the large texture's own memory: making
        // the released copies again evacuates a second block during the retries, whose slots are
        // read again only at the next Execute. That is the error the reclaimer says then; the
        // present's evacuation, level 1, is what keeps a run out of this case.)
        const NULL_AT_SUBMIT: &str = "budget: slots released by an evacuation at the limit read null in this submission (their records are read again at the next Execute)";
        let errors = umem::loud::total() - errors - if level == 0 { umem::loud::count(NULL_AT_SUBMIT) - said } else { 0 };
        let mut wrong = vec![];
        for n in (0..N).step_by(2) {
            let got = unsafe { (rd(out + 8 + n * 4), rd(out + 12 + n * 4)) };
            if got != (tag(n), PROBE_RAN) {
                wrong.push(format!("slot {n}: read {:#x} (mark {:#x}), its texture is {:#x}", got.0, got.1, tag(n)));
            }
        }
        let after = books.report();
        let held = books.held_on(Kind::Vram);
        let reclaim = r.be().reclaim_report();
        books.set_cap(Kind::Vram, None);
        title.end();
        r.end();
        println!("level {level}:\n{counts}\n{reclaim}");
        assert_eq!(large, (tag(N), PROBE_RAN), "level {level}: the large texture does not read right");
        assert_eq!(after.overruns, before.overruns, "level {level}: the allocation passed the memory limit although a block of copies could be emptied\n{reclaim}");
        assert!(held <= limit, "level {level}: VRAM held {held} past the limit {limit}");
        let not = if level == 0 { "blocks of copies evacuated 0 at the limit" } else { ", 0 at presents" };
        assert!(!reclaim.contains(not), "level {level}: no block was evacuated where expected (the test shows nothing): {reclaim}");
        assert!(wrong.is_empty(), "level {level}: a texture a slot shows does not read right after the evacuation:\n  {}", wrong.join("\n  "));
        assert_eq!(errors, 0, "level {level}: rule-32 errors under the limit: {:?}\n{reclaim}", umem::loud::summary());
    }
}

/// CONTRACTS.md C11 L1: an image let go between two lists of one Execute is read by the first
/// list, recorded and not submitted. A setup flush made before the Execute's submission takes
/// the next serial and completes first: the image must outlive it (stamped with the Execute's
/// own submission, `hold_serial`). Until 2026-12-09 only an open command buffer counted as
/// recorded work: between two lists the image was stamped with the next serial and destroyed
/// when the flush completed, before the list that reads it ran.
#[test]
fn c11_l1_an_image_let_go_between_two_lists_outlives_a_setup_flush_before_their_submission() {
    let mut r = live_rig();
    let (ta, tb, tc) = (0xa600_0000u32, 0xb600_0000u32, 0xc600_0000u32);
    let s = slot_scene(&mut r, [0, 0, 0]);
    for (at, tag) in s.tex.iter().zip([ta, tb, tc]) {
        fill_words_swizzled(*at, 2, tag);
    }
    const A: u64 = 0x1031;
    const B: u64 = 0x1032;
    const C: u64 = 0x1033;
    r.texture_layers(A, s.tex[0], 0, 2);
    r.texture_layers(B, s.tex[1], 0, 2);
    let i = 5u32;
    let out = s.out as u64;
    let v = r.execute_with_slots(&[(s.slot(i), A)], |be| {
        assert!(be.probe_slot(i, out), "the slot probe was not recorded");
    });
    r.wait(v);
    let first = s.probe(0);
    // The Execute: its first list reads slot i (A).
    let seq = r.event();
    let be = r.be();
    be.derived_reach();
    be.index_slots_begin();
    be.index_slots_end();
    be.refresh_dirty();
    be.begin_list(LIST, ALLOCATOR, 0);
    be.probe_slot(i, out + 8);
    be.end_list(LIST);
    // Between its lists: slot i shows B from here on, and the title lets A go.
    let view = frame::views::View::Shader { resource: B, desc: Some(SRV_2D) };
    be.write_view(&frame::backend::SlotView { addr: s.slot(i) as u64, words: [seq as u32, B as u32, 1], resolved: frame::views::Resolved::View(view) });
    be.destroy_object(A);
    let held = be.mem_report();
    // Setup work of its own (a texture made now), flushed and completed before the submission.
    r.texture_layers(C, s.tex[2], 0, 2);
    let be = r.be();
    be.flush_setup();
    let flushed = be.submitted_serial();
    r.wait(flushed);
    let be = r.be();
    be.retire_now();
    let after_flush = be.mem_report();
    // The second list, and the submission of both.
    be.begin_list(LIST, ALLOCATOR, 0);
    be.probe_slot(i, out + 16);
    be.end_list(LIST);
    be.submit(QUEUE, &[LIST]);
    let v = be.submitted_serial();
    r.wait(v);
    let (in_first, in_second) = (s.probe(1), s.probe(2));
    s.end(r);
    assert_eq!(first, (ta, PROBE_RAN), "the slot does not show its texture: the test's setup is wrong");
    assert!(held.contains("retired, not freed yet 1 "), "the image let go is not in the retire queue (the test shows nothing): {held}");
    assert!(after_flush.contains("retired, not freed yet 1 "), "C11 L1: the image a recorded list reads was destroyed when a setup flush completed, before the list's submission: {after_flush}");
    // The GPU reads a slot's descriptor when the list executes, as the console reads its heap:
    // the first list sees B, written before the submission. What L1 guards is that A, which it
    // could still reference, was not freed under it: the probe reads a live texture's bytes.
    assert!(in_first == (ta, PROBE_RAN) || in_first == (tb, PROBE_RAN), "C11 L1: the first list read no live texture (freed memory?): {in_first:x?}");
    assert_eq!(in_second, (tb, PROBE_RAN), "the second list did not read the texture the slot shows since");
}

/// CONTRACTS.md C11 L3: a block of copies slots show is not evacuated while a list is recorded
/// and not submitted (open, or closed and waiting for the Execute's submission): the list may
/// read the copies through their slots, so their images could not be freed before its
/// submission. Once the lists are submitted the same call empties the block.
#[test]
fn c11_l3_no_evacuation_under_recorded_lists() {
    let mut r = live_rig();
    let s = slot_scene(&mut r, [0, 0, 0]);
    fill_words_swizzled(s.tex[0], 2, 0xa200_0000);
    const A: u64 = 0x1041;
    r.texture_layers(A, s.tex[0], 0, 2);
    let i = 6u32;
    let out = s.out as u64;
    let v = r.execute_with_slots(&[(s.slot(i), A)], |_| {});
    r.wait(v);
    r.event();
    let be = r.be();
    be.derived_reach();
    be.begin_list(LIST, ALLOCATOR, 0);
    be.probe_slot(i, out);
    let open = be.evacuate_now();
    be.end_list(LIST);
    let closed = be.evacuate_now();
    be.submit(QUEUE, &[LIST]);
    let v = be.submitted_serial();
    let submitted = be.evacuate_now();
    let line = be.reclaim_report();
    r.wait(v);
    let got = s.probe(0);
    s.end(r);
    assert_eq!((open, closed), (0, 0), "C11 L3: a block of copies was evacuated under a recorded list ({open} copies with the list open, {closed} with it closed)");
    assert!(line.contains("2 not made inside recorded lists"), "the refusals are not counted: {line}");
    assert!(submitted >= 1, "the block was not evacuated once its readers were submitted (the test shows nothing)");
    assert_eq!(got, (0xa200_0000, PROBE_RAN), "the list did not read the texture its slot showed");
}

/// Audit C3 (performance-architecture-audit.md): with the card at its limit the reserve is short
/// at every present. The search for copies to evict (every image no slot names, every block) runs
/// when a copy may have become evictable since a search that took all there was, not at every
/// present; a copy that becomes idle is still evicted at the next present; and the signatures the
/// decision rests on are the sets themselves (`reserve_signatures_agree`).
#[test]
fn c3_the_reserve_searches_only_when_a_copy_may_have_become_evictable() {
    let mut r = live_rig();
    const SIDE_B: u32 = 256;
    const LAYERS: u16 = 2;
    const TEX_BYTES: u64 = (SIDE_B * SIDE_B * 4) as u64 * LAYERS as u64;
    let pages_per = TEX_BYTES / PAGE;
    let textures = 12usize;
    let w = window_low(256 * MIB);
    let mut title = Title::new(&r.mem, textures as u64 * pages_per + 1);
    let (tex0, out, heap) = (w, w + 128 * MIB as usize, w + 160 * MIB as usize);
    let at = |n: usize| tex0 + n * TEX_BYTES as usize;
    for n in 0..textures {
        for p in 0..pages_per {
            title.map(at(n) + (p * PAGE) as usize, n as u64 * pages_per + p);
        }
        fill_words(at(n), (TEX_BYTES / 4) as usize, 0x2200_0000u32 + ((n as u32) << 16));
    }
    title.map(out, textures as u64 * pages_per);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    r.view_heap(heap);
    let slot = |i: u32| heap + i as usize * 32;
    let id = |n: usize| 0x5000 + n as u64;
    let books = umem::budget::for_device(r.mem.device().handle()).expect("the device's books");
    let outp = out as u64;
    // Slots 0-3 show textures 0-3.
    let show = |r: &mut Rig, first: usize| {
        let mut slots = vec![];
        for k in 0..4 {
            r.texture_sized(id(first + k), at(first + k), SIDE_B, LAYERS);
            slots.push((slot(k as u32), id(first + k)));
        }
        let v = r.execute_with_slots(&slots, |be| {
            be.probe_slot(0, outp);
        });
        r.wait(v);
        r.present();
    };
    show(&mut r, 0);
    assert!(r.be().reserve_signatures_agree(), "C3: a signature of the reserve's sets is not its set (after the first slots)");
    // The card is at its limit from here on: the reserve is short at every present.
    books.set_cap(Kind::Vram, Some(books.held_on(Kind::Vram)));
    // Presents with nothing changed: once a search has taken all there is, the next are left out.
    let settle = |r: &mut Rig, what: &str| {
        for _ in 0..8 {
            let before = r.be().reserve_counts();
            r.present();
            let after = r.be().reserve_counts();
            if after.0 == before.0 && after.1 > before.1 {
                return;
            }
        }
        panic!("C3: {what}: eight presents with nothing changed and the reserve still searches at each (counts {:?})", r.be().reserve_counts());
    };
    settle(&mut r, "at the limit");
    let quiet = r.be().reserve_counts();
    for _ in 0..5 {
        r.present();
    }
    let still = r.be().reserve_counts();
    assert_eq!(still.0, quiet.0, "C3: the reserve searched at a present although nothing it decides from changed");
    assert!(still.1 >= quiet.1 + 5, "C3: the reserve was not short at these presents (the test shows nothing)");
    // Slots 0-3 show other textures: 0-3 are idle copies now, and go at the next present.
    let evicted = r.be().reclaim_counts()[4];
    show(&mut r, 4);
    let searched = r.be().reserve_counts();
    assert!(searched.0 > still.0, "C3: copies became idle and the reserve did not search");
    // (How many go is the reclaimer's rule, unchanged: whole blocks for the device's room, pieces
    // while the blocks' own room is under the reserve.)
    assert!(r.be().reclaim_counts()[4] > evicted, "C3: no idle copy was evicted ahead of the limit ({} before, {} after)", evicted, r.be().reclaim_counts()[4]);
    assert!(r.be().reserve_signatures_agree(), "C3: a signature of the reserve's sets is not its set (after an eviction)");
    // And it settles again (the evicted images' pieces come back with the timeline: one more change).
    settle(&mut r, "after the eviction");
    // An evicted copy named again is made again and shown (slots 0-3 back to textures 0-3).
    show(&mut r, 0);
    let got = unsafe { rd(out) };
    assert!(r.be().reserve_signatures_agree(), "C3: a signature of the reserve's sets is not its set (after copies were made again)");
    let reclaim = r.be().reclaim_report();
    books.set_cap(Kind::Vram, None);
    title.end();
    r.end();
    println!("{reclaim}");
    assert_eq!(got, 0x2200_0000, "C3: an evicted copy named again does not show its texture");
}

/// P1-11 / closure E2 / E3 S3: at the VRAM limit the hardware-RT heaps (structures, scratch) get
/// their blocks from the image arena, never as new device memory past the limit (vk199/vk200: RT
/// structure blocks of 256 MiB overran with 2 GB free inside image blocks). With arena classes
/// (S3) they take no room inside a block of texture copies (vk207: those holes were at most 52 MiB
/// against 64 MiB RT heap blocks, cut by copies of every size and age): the copies of earlier
/// frames that no slot shows are evicted by whole blocks, and the emptied block serves the RT
/// class. No overrun, no more memory held.
#[test]
fn e2_rt_heaps_take_arena_room_at_the_limit_without_an_overrun() {
    let mut r = live_rig();
    let w = window_low(64 * MIB);
    let mut title = Title::new(&r.mem, 2);
    title.map(w, 0);
    let out = w + 8 * MIB as usize;
    title.map(out, 1);
    fill_words(w, 2 * IMG_WORDS, 0x5100_0000);
    const TEX: u64 = 0x1301;
    const OUT: u64 = 0x2301;
    r.buffer(OUT, out, PAGE);
    // Two layers: a copy (an image in the arena), as the game's texture copies.
    r.texture_layers(TEX, w, 0, 2);
    // One copy in a fresh arena block of the copy class (its first use makes it): the rest of the
    // block is room for copies only.
    let v = r.execute(|be| be.copy_texture_region(footprint(OUT, 0), 0, 0, 0, whole(TEX), None));
    r.wait(v);
    // A frame passes: no slot shows the copy, it may go for the budget.
    r.present();
    if r.be().hwrt_heap_room().is_none() {
        title.end();
        r.end();
        println!("no hardware RT on this device: nothing to show");
        return;
    }
    let books = umem::budget::for_device(r.mem.device().handle()).expect("the device's books");
    let held = books.held_on(Kind::Vram);
    books.set_cap(Kind::Vram, Some(held));
    let before = books.report();
    println!("  before: {}
  {before}", r.be().mem_report());
    r.be().hwrt_provision();
    let room = r.be().hwrt_heap_room();
    let after = books.report();
    let held_after = books.held_on(Kind::Vram);
    books.set_cap(Kind::Vram, None);
    drop(books);
    title.end();
    r.end();
    let block = vkback::arena::block() / 4;
    assert_eq!(after.overruns, before.overruns, "E2: provisioning the RT heaps at the limit passed it (rule 32)");
    assert!(held_after <= held, "E2: the RT heaps took new device memory at the limit ({held} -> {held_after})");
    assert!(room.is_some_and(|(s, t)| s >= block && t >= block), "E2: the RT heaps have no block of room from the arena ({room:?}, block {block})");
}

/// P1-11: memory made ahead of its use (the image arena's next block) is a prediction, not a need:
/// at the limit it is not made, books nothing and is no overrun. (The at-limit test below failed
/// in the full suite when the arena's maker thread made its spare block at the limit: an overrun
/// by timing.)
#[test]
fn p1_11_memory_made_ahead_never_passes_the_limit() {
    let r = rig();
    let mem = r.mem.clone();
    let dev = mem.device();
    let books = umem::budget::for_device(dev.handle()).expect("the device's books");
    let ty = (0..32u32).find(|&t| books.kind_of_type(t) == Some(Kind::Vram)).expect("a VRAM memory type");
    let held = books.held_on(Kind::Vram);
    books.set_cap(Kind::Vram, Some(held));
    let before = books.report();
    let info = vk::MemoryAllocateInfo::default().allocation_size(4 * MIB).memory_type_index(ty);
    let at_limit = umem::budget::allocate_memory_within(dev, &info, umem::budget::Account::TextureCopy).expect("vkAllocateMemory");
    let after = books.report();
    let held_after = books.held_on(Kind::Vram);
    books.set_cap(Kind::Vram, None);
    let at_limit = at_limit.map(|m| umem::budget::free_memory(dev, m));
    let within = umem::budget::allocate_memory_within(dev, &info, umem::budget::Account::TextureCopy).expect("vkAllocateMemory");
    let made_within = within.is_some();
    if let Some(m) = within {
        umem::budget::free_memory(dev, m);
    }
    // (`Rig::end` waits for the last other holder of the memory: this test's clone goes first.)
    drop(books);
    drop(mem);
    r.end();
    assert!(at_limit.is_none(), "P1-11: memory made ahead passed the limit");
    assert_eq!(after.overruns, before.overruns, "P1-11: memory made ahead counted an overrun (rule 32)");
    assert_eq!(held_after, held, "P1-11: memory not made ahead was booked");
    assert!(made_within, "P1-11: memory made ahead within the limit was not made");
}

/// Audit P1-11, at the limit: memory becomes short at once (the limit is cut to exactly what the
/// renderer holds, as when another owner took the room) while copies no slot shows are held from
/// earlier frames. The next textures the title shows, within one frame, need a new image block:
/// the reclaimer must evict, wait for the GPU to pass the evicted images, free them, and the
/// allocation must then succeed within the limit, with every slot showing its texture.
#[test]
fn p1_11_an_allocation_at_the_limit_evicts_waits_for_the_gpu_and_succeeds() {
    let mut r = live_rig();
    const SIDE_B: u32 = 256;
    const LAYERS: u16 = 2;
    const TEX_BYTES: u64 = (SIDE_B * SIDE_B * 4) as u64 * LAYERS as u64;
    const EARLIER: usize = 10;
    const AT_LIMIT: usize = 6;
    let pages_per = TEX_BYTES / PAGE;
    let textures = (EARLIER + AT_LIMIT) * 4;
    let w = window_low(256 * MIB);
    let mut title = Title::new(&r.mem, textures as u64 * pages_per + 1);
    let (tex0, out, heap) = (w, w + 128 * MIB as usize, w + 160 * MIB as usize);
    let at = |n: usize| tex0 + n * TEX_BYTES as usize;
    let tag = |n: usize| 0x2200_0000u32 + ((n as u32) << 16);
    for n in 0..textures {
        for p in 0..pages_per {
            title.map(at(n) + (p * PAGE) as usize, n as u64 * pages_per + p);
        }
        fill_words(at(n), (TEX_BYTES / 4) as usize, tag(n));
    }
    title.map(out, textures as u64 * pages_per);
    unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
    r.view_heap(heap);
    let slot = |i: u32| heap + i as usize * 32;
    let id = |n: usize| 0x4000 + n as u64;
    let books = umem::budget::for_device(r.mem.device().handle()).expect("the device's books");
    let outp = out as u64;
    let mut wrong = vec![];
    let mut round = |r: &mut Rig, n: usize, present: bool, wrong: &mut Vec<String>| {
        let first = n * 4;
        let mut slots = vec![];
        for k in 0..4 {
            r.texture_sized(id(first + k), at(first + k), SIDE_B, LAYERS);
            slots.push((slot(k as u32), id(first + k)));
        }
        let v = r.execute_with_slots(&slots, |be| {
            for i in 0..4u32 {
                be.probe_slot(i, outp + u64::from(i) * 8);
            }
        });
        r.wait(v);
        for i in 0..4usize {
            let got = unsafe { (rd(out + i * 8), rd(out + i * 8 + 4)) };
            if got != (tag(first + i), PROBE_RAN) {
                wrong.push(format!("round {n} slot {i}: read {:#x} (mark {:#x}), its texture is {:#x}", got.0, got.1, tag(first + i)));
            }
        }
        if present {
            r.present();
        }
    };
    // Earlier frames, with room: their copies stay, no slot showing them once the next round came.
    for n in 0..EARLIER {
        round(&mut r, n, true, &mut wrong);
    }
    let limit = books.held_on(Kind::Vram);
    books.set_cap(Kind::Vram, Some(limit));
    let (before, counts_before) = (books.report(), r.be().reclaim_counts());
    // One frame at the limit: six rounds, 12 MiB of new copies (more than the blocks have free:
    // a spare block and what is left in the last one), no present in between.
    for n in EARLIER..EARLIER + AT_LIMIT {
        round(&mut r, n, false, &mut wrong);
    }
    let (after, counts) = (books.report(), r.be().reclaim_counts());
    let held = books.held_on(Kind::Vram);
    let reclaim = r.be().reclaim_report();
    books.set_cap(Kind::Vram, None);
    title.end();
    r.end();
    println!("  {after}
{reclaim}");
    assert!(wrong.is_empty(), "P1-11: a slot did not show its texture at the memory limit (0: a null descriptor):
  {}", wrong.join("
  "));
    assert_eq!(after.overruns, before.overruns, "P1-11: an allocation passed the memory limit (rule 32) although copies no slot showed could be evicted (limit set {limit} B; before: {before}; after: {after})");
    assert!(held <= limit, "P1-11: VRAM held {held} past the limit {limit}");
    assert!(counts[0] > counts_before[0] && counts[3] > counts_before[3] && counts[2] > counts_before[2], "P1-11: the reclaimer did not evict at the limit and wait for the GPU (at the limit, found nothing, waits, evicted at the limit, evicted ahead: {counts_before:?} -> {counts:?}): the test shows nothing");
    assert_eq!(counts[1], counts_before[1], "P1-11: the reclaimer found nothing to evict although copies no slot showed were held");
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
#[ignore = "specification on a model of the Present of before M3 (returns at once); the real gate (boxon-gpu-vk queue.rs `present_gate`) is tested by boxon-gpu-vk `queue::tests::t13_present_returns_within_the_swap_depth` (docs/xuma/step5-tests.md)"]
fn t13_present_back_pressure() {
    const DEPTH: u64 = 2;
    let frame_time = std::time::Duration::from_millis(2);
    let reference = BoundedLag { depth: DEPTH, done: Mutex::new(0), moved: std::sync::Condvar::new() };
    let lag = largest_lag(&reference, 200, frame_time);
    assert!(lag <= DEPTH, "T13: the reference gate let the title get {lag} frames ahead (bound {DEPTH}): the test is wrong");
    let lag = largest_lag(&ReturnsAtOnce, 200, frame_time);
    assert!(lag <= DEPTH, "T13 (C6, study 1.7): a title that never waits got {lag} frames ahead of the GPU at the return of Present; the bound is the swap depth, {DEPTH}");
}


/// Closure A2 (C9.7, audit P2-H): a hardware-RT copy whose source has no host structure (its
/// destination would name nothing) is a rule-32 error, not a silent count.
#[test]
fn a2_an_rt_copy_of_a_missing_structure_is_loud() {
    const KIND: &str = "C9: hardware RT copy of a structure that has no host structure";
    let mut r = rig();
    if r.be().hwrt_heap_room().is_none() {
        r.end();
        println!("no hardware RT on this device: nothing to show");
        return;
    }
    let before = umem::loud::count(KIND);
    r.be().hwrt_copy(0x9_0000_0000, 0x8_0000_0000, 0);
    let after = umem::loud::count(KIND);
    r.end();
    assert_eq!(after, before + 1, "A2: a copy of a missing RT structure was not said aloud");
}

// ---- Hardware RT (docs/xuma/rt-architecture-audit.md section 6): the manager driven by builder
// records as the live loop does (`Call::HwRtBuild` -> `hwrt_build`), geometry and instances in
// title memory read by the GPU through the title window. No game.

const UNRESOLVED: &str = "C9: hardware RT top level: an instance names an address with no host bottom level (inactive)";
const ALTERED: &str = "hardware RT: build inputs altered by the prep";

/// A bottom level of one geometry: `verts` float3 vertices at `vb`, `indices` 16-bit indices at
/// `ib`, built at console address `dest`, the title told `told` bytes for it.
fn rt_bottom(dest: usize, told: u64, vb: usize, verts: u32, ib: usize, indices: u32) -> frame::hwrt::Build {
    // DXGI: R32G32B32_FLOAT 6, R16_UINT 57.
    let g = frame::hwrt::Geometry { kind: 0, flags: 1, data: [0, 57 | 6 << 32, u64::from(indices) | u64::from(verts) << 32, ib as u64, vb as u64, 12] };
    frame::hwrt::Build { dest: dest as u64, kind: 1, num_descs: 1, told, geometries: vec![g], ..Default::default() }
}

/// A top level of `n` instances (64 bytes each at `instances`) at console address `dest`.
fn rt_top(dest: usize, told: u64, instances: usize, n: u32) -> frame::hwrt::Build {
    frame::hwrt::Build { dest: dest as u64, kind: 0, num_descs: n, instances: instances as u64, told, ..Default::default() }
}

/// An instance description (`D3D12_RAYTRACING_INSTANCE_DESC`) at `at` naming the bottom level at
/// console address `bottom`: identity transform, mask 0xff.
fn rt_instance(at: usize, bottom: usize) {
    let mut words = [0u32; 16];
    for (i, w) in words.iter_mut().enumerate().take(12) {
        *w = if i % 5 == 0 { 1.0f32.to_bits() } else { 0 };
    }
    words[12] = 0xff << 24;
    words[14] = bottom as u64 as u32;
    words[15] = (bottom as u64 >> 32) as u32;
    for (i, w) in words.iter().enumerate() {
        unsafe { wr(at + i * 4, *w) };
    }
}

/// One triangle list at `at`: `verts` float3 vertices, then at `at + 0x1000` the 16-bit indices.
fn rt_geometry(at: usize, verts: &[[f32; 3]], indices: &[u16]) -> (usize, usize) {
    for (i, v) in verts.iter().enumerate() {
        for (k, c) in v.iter().enumerate() {
            unsafe { wr(at + i * 12 + k * 4, c.to_bits()) };
        }
    }
    let ib = at + 0x1000;
    for (i, x) in indices.iter().enumerate() {
        unsafe { std::ptr::write_volatile((ib + i * 2) as *mut u16, *x) };
    }
    (at, ib)
}

impl Rig {
    /// One call of the title's builder (`Call::HwRtBuild`) in an Execute of its own, run by the
    /// GPU, and what it used let go (the retire that reads the GPU's counters).
    fn rt_build(&mut self, builds: &[frame::hwrt::Build]) {
        let record = frame::hwrt::encode_builds(builds);
        let v = self.execute(|be| be.hwrt_build(&record));
        self.wait(v);
        self.present();
        let v = self.execute(|_| {});
        self.wait(v);
    }
}

/// RT audit F5, F11 (T-E2, T-E5): a structure is its console bytes at its position.
/// * An instance naming a built bottom level resolves on the GPU; one naming an address with no
///   structure is counted there and said aloud.
/// * An exact title-side write into the structure's footprint ends it, with no mapping change
///   (before: the host structure outlived its console bytes); a store the guards saw somewhere
///   in the block does not (it may be a neighbour's). A builder record there makes a new one.
/// * A rebuild at a registered destination with a larger footprint is registered again over it:
///   a page of the larger footprint that goes then ends the structure (before: the first
///   build's span stayed, and the change was missed).
#[test]
fn rt_a_structure_ends_with_its_console_bytes_and_follows_its_footprint() {
    let mut r = rig();
    if r.be().hwrt_heap_room().is_none() {
        r.end();
        println!("no hardware RT on this device: nothing to show");
        return;
    }
    let w = window_low(64 * MIB);
    let (geo, dest, inst, top) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize, w + 24 * MIB as usize);
    let mut title = Title::new(&r.mem, 5);
    title.map(geo, 0);
    title.map(dest, 1);
    title.map(dest + PG, 2);
    title.map(inst, 3);
    title.map(top, 4);
    let (vb, ib) = rt_geometry(geo, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[0, 1, 2]);
    rt_instance(inst, dest);
    let unresolved = umem::loud::count(UNRESOLVED);
    let start = r.be().hwrt_counts().unwrap_or_default();
    // A bottom level whose console bytes are the first 0x8000 of the page at `dest`, and a top
    // level naming it.
    r.rt_build(&[rt_bottom(dest, 0x8000, vb, 3, ib, 3)]);
    let built = (r.be().hwrt_registered_span(dest as u64), r.be().hwrt_counts().unwrap());
    r.rt_build(&[rt_top(top, 0x1000, inst, 1)]);
    let resolved = r.be().hwrt_counts().unwrap();
    // A store the guards saw somewhere in the block: not the structure's end.
    r.guard_reported(dest);
    r.rt_build(&[]);
    let after_page_note = r.be().hwrt_registered_span(dest as u64);
    // An exact write of the title's side into the footprint (DirectStorage, a kernel read).
    r.title_wrote(dest + 0x40, 0x100);
    r.rt_build(&[]);
    let ended = (r.be().hwrt_registered_span(dest as u64), r.be().hwrt_counts().unwrap());
    // The top level built again: its instance names an address with no structure.
    r.rt_build(&[rt_top(top, 0x1000, inst, 1)]);
    let (missing, said) = (r.be().hwrt_counts().unwrap(), umem::loud::count(UNRESOLVED));
    // A builder record at the address: a new structure; the instance resolves again.
    r.rt_build(&[rt_bottom(dest, 0x8000, vb, 3, ib, 3)]);
    r.rt_build(&[rt_top(top, 0x1000, inst, 1)]);
    let again = (r.be().hwrt_registered_span(dest as u64), r.be().hwrt_counts().unwrap());
    // An exact write beside the footprint (the same page, past the structure's bytes): not its end.
    r.title_wrote(dest + 0x9000, 0x100);
    r.rt_build(&[]);
    let beside = r.be().hwrt_registered_span(dest as u64);
    // F11: built again there with a footprint that reaches the next page.
    r.rt_build(&[rt_bottom(dest, 0x1_8000, vb, 3, ib, 3)]);
    let larger = (r.be().hwrt_registered_span(dest as u64), r.be().hwrt_counts().unwrap());
    // The title unmaps the second page of the larger footprint: the structure's own pages.
    title.unmap(dest + PG);
    r.rt_build(&[]);
    let unmapped = (r.be().hwrt_registered_span(dest as u64), r.be().hwrt_counts().unwrap());
    title.end();
    r.end();
    assert_eq!((built.0, built.1.blas - start.blas), (Some(0x8000), 1), "the bottom level is not registered over its console bytes");
    assert_eq!((resolved.tlas - start.tlas, resolved.unresolved_instances - start.unresolved_instances), (1, 0), "an instance naming a built bottom level did not resolve on the GPU");
    assert_eq!(after_page_note, Some(0x8000), "a store somewhere in the block ended the structure (it may be a neighbour's)");
    assert_eq!((ended.0, ended.1.ended_by_write - start.ended_by_write), (None, 1), "F5: an exact title-side write into the structure's console bytes did not end it");
    assert_eq!((missing.unresolved_instances - start.unresolved_instances, said - unresolved), (1, 1), "an instance naming an ended structure is not counted on the GPU and said aloud");
    assert_eq!((again.0, again.1.unresolved_instances - start.unresolved_instances), (Some(0x8000), 1), "a builder record at the address did not make a new structure that resolves");
    assert_eq!(beside, Some(0x8000), "an exact write past the structure's bytes ended it");
    assert_eq!((larger.0, larger.1.respanned - start.respanned), (Some(0x1_8000), 1), "F11: a rebuild with a larger footprint kept the first build's span");
    assert_eq!((unmapped.0, unmapped.1.forgotten - larger.1.forgotten), (None, 1), "a page of the larger footprint went and the structure stayed");
}

/// RT audit F12: what the prep alters in a build's inputs is counted on the GPU and said aloud
/// when the build completed (before: triangles and vertices were dropped silently). A triangle
/// naming a vertex past the vertex count and a vertex farther than 1e10 are counted; a vertex
/// whose x is NaN is the title's own inactive triangle and is not; a clean build counts nothing.
#[test]
fn rt_inputs_the_prep_alters_are_counted_on_the_gpu_and_said_aloud() {
    let mut r = rig();
    if r.be().hwrt_heap_room().is_none() {
        r.end();
        println!("no hardware RT on this device: nothing to show");
        return;
    }
    let w = window_low(64 * MIB);
    let (geo, dest) = (w, w + 8 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    title.map(geo, 0);
    title.map(dest, 1);
    let said = umem::loud::count(ALTERED);
    let start = r.be().hwrt_counts().unwrap_or_default();
    // Clean: one triangle.
    let (vb, ib) = rt_geometry(geo, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[0, 1, 2]);
    r.rt_build(&[rt_bottom(dest, 0x8000, vb, 3, ib, 3)]);
    let clean = (r.be().hwrt_counts().unwrap(), umem::loud::count(ALTERED));
    // Six vertices (one too far, one whose x is NaN), three triangles (one naming vertex 9).
    let (vb, ib) = rt_geometry(geo, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0e20, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]], &[0, 1, 2, 0, 1, 9, 3, 4, 5]);
    r.rt_build(&[rt_bottom(dest, 0x8000, vb, 6, ib, 9)]);
    let dirty = (r.be().hwrt_counts().unwrap(), umem::loud::count(ALTERED));
    title.end();
    r.end();
    assert_eq!((clean.0.altered, clean.1), (start.altered, said), "a clean build counted altered inputs");
    let now: Vec<u64> = (0..4).map(|k| dirty.0.altered[k] - start.altered[k]).collect();
    assert_eq!(now, vec![1, 0, 1, 0], "F12: altered inputs counted on the GPU (triangles past the vertex count, meshlet triangles, vertices made inactive, quantised vertices)");
    assert_eq!(dirty.1, said + 1, "F12: altered inputs were not said aloud");
}

/// Contracts of direct descriptors (pass B) on this rig. They need `BOXON_DIRECT_DESC=1` in the
/// process before the renderer is first used, which reads its switches once: run by
/// tests/direct_contracts.rs, a process of its own, never by this file's tests.
#[allow(dead_code)]
pub mod direct_mode {
    use super::*;

    pub fn all() -> Vec<(&'static str, fn())> {
        vec![("the_budget_evicts_a_copy_idle_by_its_entries_marks_and_a_later_read_is_said", budget_by_use_marks)]
    }

    /// Pass B item 4. A texture copy shown only by a view-table entry is "in use" by the
    /// shaders' own account: the use bit its entry's index gets from texel reads. With the card
    /// at its limit:
    /// * while the entry is marked now and then, the copy stays, however long;
    /// * unmarked for `IDLE_PRESENTS`, it is the budget's to evict: its entry shows nothing;
    /// * a texel read that reaches the entry afterwards is a rule-32 error (the read met a null
    ///   descriptor), and the entry is owed a write, which makes the copy again.
    fn budget_by_use_marks() {
        use vkback::entryuse::IDLE_PRESENTS;
        assert!(vkback::direct_desc() && vkback::direct_skip(), "this process runs with direct descriptors");
        let mut r = live_rig();
        const SIDE_B: u32 = 256;
        const LAYERS: u16 = 2;
        const TEX_BYTES: u64 = (SIDE_B * SIDE_B * 4) as u64 * LAYERS as u64;
        let pages_per = TEX_BYTES / PAGE;
        let w = window_low(256 * MIB);
        let mut title = Title::new(&r.mem, 2 * pages_per + 1);
        let (tex0, out, heap) = (w, w + 128 * MIB as usize, w + 160 * MIB as usize);
        let at = |n: usize| tex0 + n * TEX_BYTES as usize;
        for n in 0..2 {
            for p in 0..pages_per {
                title.map(at(n) + (p * PAGE) as usize, n as u64 * pages_per + p);
            }
            fill_words(at(n), (TEX_BYTES / 4) as usize, 0x3300_0000u32 + ((n as u32) << 16));
        }
        title.map(out, 2 * pages_per);
        unsafe { std::ptr::write_bytes(out as *mut u8, 0, PG) };
        r.view_heap(heap);
        let books = umem::budget::for_device(r.mem.device().handle()).expect("the device's books");
        let outp = out as u64;
        // Two view-table entries, 3 and 4, each showing a texture: their virtual slots and their
        // own host indices.
        let virt = |e: u32| (vkback::VIRT_SLOTS + u64::from(e) * 32) as usize;
        let index = |e: u32| vkback::VIEWS_AT + e;
        let (kept, idle) = (0x6000u64, 0x6001u64);
        r.texture_sized(kept, at(0), SIDE_B, LAYERS);
        r.texture_sized(idle, at(1), SIDE_B, LAYERS);
        let mut present = 1u64;
        let mut step = |r: &mut Rig, present: &mut u64| {
            r.be().entry_use_take(*present);
            r.present();
            *present += 1;
        };
        let v = r.execute_with_slots(&[(virt(3), kept), (virt(4), idle)], |be| {
            assert!(be.probe_slot(index(3), outp) && be.probe_slot(index(4), outp + 8), "the entry probes were not recorded");
        });
        r.wait(v);
        let shown = unsafe { (rd(out), rd(out + 8)) };
        step(&mut r, &mut present);
        assert_eq!(shown, (0x3300_0000, 0x3301_0000), "an entry's own index does not show its texture");
        assert!(r.be().use_mark_as_a_shader(index(3)), "no use-mark buffer on this rig");
        // The card at its limit: the reserve is short at every present.
        books.set_cap(Kind::Vram, Some(books.held_on(Kind::Vram)));
        // Entry 3 is sampled every 50 presents, entry 4 never.
        for _ in 0..IDLE_PRESENTS + 20 {
            if present % 50 == 0 {
                r.be().use_mark_as_a_shader(index(3));
            }
            step(&mut r, &mut present);
            if present <= IDLE_PRESENTS {
                assert!(r.be().image_info(idle).is_some(), "a copy was evicted {present} presents after it was shown, before its entry could count as idle");
            }
        }
        let counts = r.be().entry_use_counts();
        let (kept_there, idle_there) = (r.be().image_info(kept).is_some(), r.be().image_info(idle).is_some());
        let v = r.execute_with_slots(&[], |be| {
            be.probe_slot(index(3), outp);
            be.probe_slot(index(4), outp + 8);
        });
        r.wait(v);
        let after = unsafe { (rd(out), rd(out + 8)) };
        // A texel read reaches the evicted entry: said, and the entry is owed a write.
        let said = |n: &str| umem::loud::count(n);
        const NULL_READ: &str = "pass B: a texture copy the budget evicted as idle was sampled through its view-table entry (read null until made again)";
        let before = said(NULL_READ);
        r.be().use_mark_as_a_shader(index(4));
        step(&mut r, &mut present);
        let (told, counts_after) = (said(NULL_READ) - before, r.be().entry_use_counts());
        // The renderer's live loop writes the owed entries again at the next Execute (from the
        // view table); the rig does that write itself.
        let v = r.execute_with_slots(&[(virt(4), idle)], |be| {
            be.probe_slot(index(4), outp + 8);
        });
        r.wait(v);
        let again = unsafe { rd(out + 8) };
        let line = r.be().reclaim_report();
        let agree = r.be().reserve_signatures_agree();
        books.set_cap(Kind::Vram, None);
        title.end();
        r.end();
        println!("{line}");
        assert!(kept_there, "item 4: a copy whose entry was marked every 50 presents was evicted");
        assert!(!idle_there, "item 4: a copy whose entry went unmarked for {} presents was not evicted with the card at its limit", IDLE_PRESENTS + 20);
        assert_eq!(counts[0], 1, "item 4: copies evicted as idle by their entries' marks");
        assert_eq!(after.0, 0x3300_0000, "item 4: the entry in use no longer shows its texture");
        assert_eq!(after.1, 0, "item 4: the evicted copy's entry still shows something");
        assert_eq!((told, counts_after[1], counts_after[2]), (1, 1, 0), "item 4: a texel read of an evicted entry was not said aloud (rule 32) once");
        assert_eq!(again, 0x3301_0000, "item 4: the entry written again does not show its texture");
        assert!(agree, "C3: a signature of the reserve's sets is not its set");
    }
}

/// RT audit F9: a copy (clone) is the source's snapshot. A refit of the source made after the
/// copy changes the source's structure, never the clone's (before: the refit was in place in
/// the host structure both addresses shared).
#[test]
fn rt_a_refit_of_a_copied_structure_leaves_the_copy_alone() {
    // SAFETY: read once by vkback (`refit_enabled`); no other test of this binary updates a
    // structure.
    unsafe { std::env::set_var("BOXON_HW_RT_REFIT", "1") };
    let mut r = rig();
    if r.be().hwrt_heap_room().is_none() {
        r.end();
        println!("no hardware RT on this device: nothing to show");
        return;
    }
    let w = window_low(64 * MIB);
    let (geo, src, copy) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(geo, 0);
    title.map(src, 1);
    title.map(copy, 2);
    let (vb, ib) = rt_geometry(geo, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[0, 1, 2]);
    let start = r.be().hwrt_counts().unwrap_or_default();
    // An updatable bottom level, then its copy.
    let mut b = rt_bottom(src, 0x8000, vb, 3, ib, 3);
    b.flags = 1;
    r.rt_build(&[b.clone()]);
    let v = r.execute(|be| be.hwrt_copy(copy as u64, src as u64, 0));
    r.wait(v);
    let before = (r.be().hwrt_host_address(src as u64), r.be().hwrt_host_address(copy as u64));
    // The source refitted (an update from itself).
    b.flags = 1 | 0x20;
    b.source = src as u64;
    r.rt_build(&[b]);
    let after = (r.be().hwrt_host_address(src as u64), r.be().hwrt_host_address(copy as u64), r.be().hwrt_counts().unwrap());
    title.end();
    r.end();
    unsafe { std::env::remove_var("BOXON_HW_RT_REFIT") };
    assert!(before.0.is_some() && before.0 == before.1, "the copy does not show the source's structure: {before:x?}");
    assert_eq!(after.2.refits - start.refits, 1, "the update was not a refit");
    assert_eq!(after.1, before.1, "F9: the copy's structure changed with the source's refit");
    assert!(after.0.is_some() && after.0 != after.1, "the refit wrote into the structure the copy shows: {after:x?}");
}

/// vk261: an update whose geometry has another shape than its source's (here the highest vertex)
/// is built whole, never refitted. Vulkan's update repeats the source build's geometry
/// description; one that did not took the driver down at the submit.
#[test]
fn rt_an_update_of_another_shape_is_built_whole_not_refitted() {
    let mut r = rig();
    if r.be().hwrt_heap_room().is_none() {
        r.end();
        println!("no hardware RT on this device: nothing to show");
        return;
    }
    let w = window_low(64 * MIB);
    let (geo, dest) = (w, w + 8 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    title.map(geo, 0);
    title.map(dest, 1);
    // One triangle over three vertices, then the same triangle over four (the highest vertex
    // differs: another shape, the same primitive count).
    let (vb, ib) = rt_geometry(geo, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], &[0, 1, 2]);
    let start = r.be().hwrt_counts().unwrap_or_default();
    let mut b = rt_bottom(dest, 0x8000, vb, 3, ib, 3);
    b.flags = 1;
    r.rt_build(&[b.clone()]);
    let mut u = rt_bottom(dest, 0x8000, vb, 4, ib, 3);
    u.flags = 1 | 0x20;
    u.source = dest as u64;
    r.rt_build(&[u]);
    let after = r.be().hwrt_counts().unwrap();
    // The same shape again: a refit.
    let mut same = rt_bottom(dest, 0x8000, vb, 4, ib, 3);
    same.flags = 1 | 0x20;
    same.source = dest as u64;
    r.rt_build(&[same]);
    let again = r.be().hwrt_counts().unwrap();
    title.end();
    r.end();
    assert_eq!(after.refits - start.refits, 0, "an update of another shape was refitted");
    assert_eq!(again.refits - after.refits, 1, "an update of the same shape was not refitted");
}

// ---------------------------------------------------------------------------------------------
// Card-side copies (umem cardcopy.rs, vkback derived/card.rs; docs/xuma/pass-a.md)
// ---------------------------------------------------------------------------------------------

const CARD_EARLY: &str = "card copy bound before its fill was published";

/// Pass A, card-side copies, on the renderer: a page a list reads every frame gets a copy in the
/// card's memory (selected from the usage history at a present, filled in a setup job, bound in at
/// a present once that submission is published), and the title window reads the copy from then
/// on. A write of the page's bytes reaches the copy whatever reports it (the guards' `WRITTEN`, a
/// write by page number, an exact title write): uploaded ahead of the next list. A write of our
/// own GPU work into the page evicts the copy before it lands: the bytes are in title memory.
#[test]
fn card_copies_are_reached_by_written_wrote_pages_and_evicted_by_gpu_writes() {
    // The first slice: copies bound into the window, under `UMEM_CARD_REBIND=1`.
    let mut r = rig();
    umem::cardcopy::REBIND.set("1").unwrap();
    umem::cardcopy::LIMIT_MB.set("16").unwrap();
    let early = umem::loud::count(CARD_EARLY);
    let w = window_low(64 * MIB);
    let (a, out, src) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize);
    let mut title = Title::new(&r.mem, 3);
    title.map(a, 0);
    title.map(out, 1);
    title.map(src, 2);
    const AT_A: u64 = 0x2101;
    const OUT: u64 = 0x2102;
    const SRC: u64 = 0x2103;
    r.buffer(AT_A, a, PAGE);
    r.buffer(OUT, out, PAGE);
    r.buffer(SRC, src, PAGE);
    fill_words(a, 64, 0x1100_0000);
    fill_words(src, 64, 0x2200_0000);
    let mut present = 0u64;
    // A list copies A's first bytes to OUT (the GPU reads A through the title window), then a
    // present: what the GPU read.
    let mut read = |r: &mut Rig| -> u32 {
        unsafe { wr(out, 0) };
        let v = r.execute(|be| be.copy_buffer_region(OUT, 0, AT_A, 0, 256));
        r.wait(v);
        r.present();
        present += 1;
        r.be().card_present(present);
        unsafe { rd(out) }
    };
    let mut frames = 0;
    let copied = |r: &Rig| r.mem.card_at(a as u64).and_then(|n| r.mem.card_views(n)).is_some_and(|v| v.1);
    while !copied(&r) && frames < 24 {
        read(&mut r);
        frames += 1;
    }
    let bound = copied(&r);
    let number = r.mem.card_at(a as u64);
    // A CPU store nobody reported: the card reads the copy (it reads VRAM, not the page).
    fill_words(a, 64, 0x3300_0000);
    let unreported = read(&mut r);
    r.guard_reported(a);
    let written = read(&mut r);
    fill_words(a, 64, 0x4400_0000);
    umem::derived::wrote_pages(&[title.number(0)], 0, 256);
    let by_number = read(&mut r);
    fill_words(a, 64, 0x5500_0000);
    r.title_wrote(a, 256);
    let exact = read(&mut r);
    let line = r.be().mem_report();
    // Our GPU work copies SRC over A: the copy goes first, the bytes land in title memory.
    let v = r.execute(|be| be.copy_buffer_region(AT_A, 0, SRC, 0, 256));
    r.wait(v);
    let evicted = r.mem.card_at(a as u64);
    let in_ram = unsafe { rd(a) };
    let after = read(&mut r);
    let stats = r.mem.card_stats();
    let early = umem::loud::count(CARD_EARLY) - early;
    umem::cardcopy::LIMIT_MB.set("0").unwrap();
    umem::cardcopy::REBIND.set("0").unwrap();
    title.end();
    r.end();
    assert!(bound, "no copy of a page read every frame was bound in after {frames} frames ({number:?}); {line}");
    assert_eq!(unreported, 0x1100_0000, "the GPU did not read the copy (a store nobody reported was seen)");
    assert_eq!(written, 0x3300_0000, "a store the guards reported (WRITTEN) did not reach the copy");
    assert_eq!(by_number, 0x4400_0000, "a write by page number (wrote_pages) did not reach the copy");
    assert_eq!(exact, 0x5500_0000, "an exact title write did not reach the copy");
    assert!(line.contains("card copies (UMEM_CARD_COPY_MB 16): pages copied 1"), "the memory line: {line}");
    assert_eq!(evicted, None, "a GPU write of ours into a copied page left the copy in");
    assert_eq!((in_ram, after), (0x2200_0000, 0x2200_0000), "the GPU write did not land in title memory");
    assert!(stats.evicted[umem::cardcopy::Evict::GpuWrite as usize] >= 1);
    assert_eq!(early, 0, "a copy was bound in before its fill's submission was published");
}

// ---------------------------------------------------------------------------------------------
// The texture stream (vkback texstream.rs; docs/xuma/streaming.md; `XUMA_TEXSTREAM`)
// ---------------------------------------------------------------------------------------------

/// The title's record of a shader view placed over a swizzled texture of `layers` layers at
/// `address` (no resource object: the description words, then the view's with the address in
/// words 10 and 11). Swizzled, so always a copy filled from title memory.
fn placed_texture(address: usize, layers: u16) -> frame::views::View {
    let mut resource = [0u32; 14];
    resource[0] = 3;
    resource[4] = SIDE;
    resource[6] = SIDE;
    resource[7] = u32::from(layers) | 1 << 16;
    resource[8] = RGBA8;
    resource[9] = 1;
    resource[11] = copy_layout(layers);
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&SRV_2D);
    desc[10] = address as u32;
    desc[11] = (address as u64 >> 32) as u32;
    frame::views::View::Placed { unordered: false, resource, desc }
}

const STREAM_NOT_DRAINED: &str = "texture stream: a submission while textures its slots show were noticed and not drained (no fill ordered ahead of it)";

/// The stream's batch (streaming.md sections 3 and 5), on the production path of placed textures
/// named by an Execute's index slots:
/// * the textures are noticed at their slot writes and nothing is asked of the guard layer then;
/// * the drain ahead of the lists registers them and orders their first fills: the lists read
///   their contents, never an empty texture;
/// * a store made after the notice and before the submission is in what the fill reads (the fill
///   runs on the GPU behind the submission);
/// * the guards of the whole batch are asked for before the submission that holds the fills is
///   handed to the queue, in one call: none waits past it;
/// * there is no final state: a write reported after the fill (an exact writer, then the guards)
///   reaches the copy before the next lists.
/// The same reads with the per-texture path (`XUMA_TEXSTREAM=0`) as the control.
#[test]
fn stream_placed_textures_are_registered_guarded_and_filled_with_their_batch() {
    for level in [0u32, 1] {
        let mut r = live_rig();
        r.be().set_texstream(level);
        let (ta, tb) = (0xa700_0000u32, 0xb700_0000u32);
        let s = slot_scene(&mut r, [0, 0, 0]);
        fill_words_swizzled(s.tex[0], 2, ta);
        fill_words_swizzled(s.tex[1], 2, tb);
        let (i, j) = (11u32, 12u32);
        let out = s.out as u64;
        let errors = umem::loud::count(STREAM_NOT_DRAINED);
        let _ = vkback::texwatch::take_requests(usize::MAX);
        // The Execute, step by step as `live.rs` makes it.
        r.event();
        let be = r.be();
        be.derived_reach();
        be.index_slots_begin();
        for (slot, at) in [(i, s.tex[0]), (j, s.tex[1])] {
            be.write_view(&frame::backend::SlotView { addr: s.slot(slot) as u64, words: [1, slot, 2], resolved: frame::views::Resolved::View(placed_texture(at, 2)) });
        }
        be.index_slots_end();
        let asked_at_the_notice = vkback::texwatch::take_requests(usize::MAX).len();
        // A store of the title between the notice and the submission.
        let tb2 = 0xb800_0000u32;
        fill_words_swizzled(s.tex[1], 2, tb2);
        be.refresh_dirty();
        let asked_at_the_drain = vkback::texwatch::take_requests(usize::MAX).len();
        be.begin_list(LIST, ALLOCATOR, 0);
        assert!(be.probe_slot(i, out) && be.probe_slot(j, out + 8), "the slot probe was not recorded");
        be.end_list(LIST);
        be.submit(QUEUE, &[LIST]);
        let asked_at_the_submission = vkback::texwatch::take_requests(usize::MAX);
        let waiting = be.texw.has_requests();
        let v = be.submitted_serial();
        r.wait(v);
        let first = (s.probe(0), s.probe(1));
        // No final state: an exact write, then a store the guards report.
        let ta2 = 0xa900_0000u32;
        fill_words_swizzled(s.tex[0], 2, ta2);
        r.title_wrote(s.tex[0], PAGE);
        let tb3 = 0xba00_0000u32;
        fill_words_swizzled(s.tex[1], 2, tb3);
        r.guard_reported(s.tex[1]);
        // (A report by page is filled within the refresh's budget of the present: a new one.)
        r.present();
        let v = r.execute_with_slots(&[], |be| {
            be.probe_slot(i, out + 16);
            be.probe_slot(j, out + 24);
        });
        r.wait(v);
        let later = (s.probe(2), s.probe(3));
        let errors = umem::loud::count(STREAM_NOT_DRAINED) - errors;
        s.end(r);
        assert_eq!(first, ((ta, PROBE_RAN), (tb2, PROBE_RAN)), "level {level}: the lists did not read the textures' contents at their first use (texel, mark of slots i and j); the second holds the store made before its submission");
        assert_eq!(later, ((ta2, PROBE_RAN), (tb3, PROBE_RAN)), "level {level}: a write reported after the first fill did not reach the copy");
        assert_eq!(errors, 0, "level {level}: a submission left with noticed textures");
        let guards = |v: &[(u64, u64)]| v.iter().filter(|r| r.1 & vkback::texwatch::UNGUARD == 0).count();
        if level >= 1 {
            assert_eq!((asked_at_the_notice, asked_at_the_drain), (0, 0), "guards were asked for per texture, before the batch's submission");
            assert_eq!(guards(&asked_at_the_submission), 2, "the batch's guards were not asked for with its submission: {asked_at_the_submission:x?}");
            assert!(!waiting, "guard requests waited past the submission that holds their fills");
        } else {
            assert!(asked_at_the_notice + asked_at_the_drain >= 2, "the control arm did not take the per-texture path");
        }
    }
}

/// A texture noticed by an Execute whose lists are left out (dropped under lag: no drain, no
/// submission) is drained by the next Execute: its guard goes up with the submission that holds
/// its first fill, and that fill holds a store made in between.
#[test]
fn stream_a_texture_noticed_by_one_execute_and_drained_by_a_later_one_is_guarded_with_its_fill() {
    let mut r = live_rig();
    r.be().set_texstream(1);
    let ta = 0xa300_0000u32;
    let s = slot_scene(&mut r, [0, 0, 0]);
    fill_words_swizzled(s.tex[0], 2, ta);
    let i = 21u32;
    let out = s.out as u64;
    let _ = vkback::texwatch::take_requests(usize::MAX);
    r.event();
    let be = r.be();
    be.derived_reach();
    be.index_slots_begin();
    be.write_view(&frame::backend::SlotView { addr: s.slot(i) as u64, words: [1, i, 2], resolved: frame::views::Resolved::View(placed_texture(s.tex[0], 2)) });
    be.index_slots_end();
    // (No refresh, no lists, no submission: the Execute's lists were dropped.)
    let asked_early = vkback::texwatch::take_requests(usize::MAX).len();
    let ta2 = 0xa400_0000u32;
    fill_words_swizzled(s.tex[0], 2, ta2);
    let v = r.execute_with_slots(&[], |be| {
        be.probe_slot(i, out);
    });
    let asked = vkback::texwatch::take_requests(usize::MAX);
    let waiting = r.be().texw.has_requests();
    r.wait(v);
    let got = s.probe(0);
    s.end(r);
    assert_eq!(asked_early, 0, "a guard was asked for at the notice");
    assert_eq!(asked.iter().filter(|r| r.1 & vkback::texwatch::UNGUARD == 0).count(), 1, "the guard did not go up with the submission of the fill: {asked:x?}");
    assert!(!waiting);
    assert_eq!(got, (ta2, PROBE_RAN), "the first fill, made by a later drain, does not hold the bytes there at its submission");
}

/// A texture noticed and ended within one batch of slot reads (another description placed at its
/// address before the drain) is not registered, filled or guarded; the one that replaced it is.
#[test]
fn stream_a_texture_superseded_before_its_drain_leaves_nothing_behind() {
    let mut r = live_rig();
    r.be().set_texstream(1);
    let ta = 0xa500_0000u32;
    let s = slot_scene(&mut r, [0, 0, 0]);
    fill_words_swizzled(s.tex[0], 3, ta);
    let (i, j) = (31u32, 32u32);
    let out = s.out as u64;
    let _ = vkback::texwatch::take_requests(usize::MAX);
    let before = umem::loud::total();
    let v = r.execute_views(&[(s.slot(i), placed_texture(s.tex[0], 2)), (s.slot(j), placed_texture(s.tex[0], 3))], |be| {
        be.probe_slot(j, out);
    });
    let asked = vkback::texwatch::take_requests(usize::MAX);
    r.wait(v);
    let got = s.probe(0);
    let line = r.be().stream_report();
    let errors = umem::loud::total() - before;
    s.end(r);
    assert_eq!(got, (ta, PROBE_RAN), "the texture placed last does not hold its memory's bytes");
    assert_eq!(asked.len(), 1, "one guard request, for the texture that stayed: {asked:x?}");
    assert!(line.contains("noticed 2, registered by drains 1 in 1 drains, gone before their drain 1"), "the stream's line: {line}");
    assert_eq!(errors, 0, "rule-32 errors in the batch");
}

// ---------------------------------------------------------------------------------------------
// Replicas (umem replica.rs, vkback derived/replica.rs and derived/resolve.rs; ARCHITECTURE.md
// 13.2; docs/xuma/pass-a.md "Card-side copies, second design")
// ---------------------------------------------------------------------------------------------

const REPLICA_STALE_VIEW: &str = "replicas: a slot view names a replica that left or does not hold the view";

/// A raw shader view of the first `bytes` bytes of a buffer (`D3D12_SHADER_RESOURCE_VIEW_DESC`:
/// dimension buffer, the default mapping, `FirstElement` 0, `NumElements` in words, flag raw).
fn raw_srv(bytes: u32) -> [u32; 10] {
    [0, 1, 5768, 0, 0, 0, bytes / 4, 0, 1, 0]
}

/// The same as an unordered view (`D3D12_UNORDERED_ACCESS_VIEW_DESC`).
fn raw_uav(bytes: u32) -> [u32; 10] {
    [0, 1, 0, 0, bytes / 4, 0, 0, 0, 1, 0]
}

impl Rig {
    /// `execute_with_slots` with any views (slot address, view).
    fn execute_views(&mut self, views: &[(usize, frame::views::View)], record: impl FnOnce(&mut VulkanBackend)) -> u64 {
        let seq = self.event();
        let be = self.be();
        be.derived_reach();
        be.index_slots_begin();
        for (addr, view) in views {
            be.write_view(&frame::backend::SlotView { addr: *addr as u64, words: [seq as u32, *addr as u32, 2], resolved: frame::views::Resolved::View(view.clone()) });
        }
        be.index_slots_end();
        be.refresh_dirty();
        be.begin_list(LIST, ALLOCATOR, 0);
        record(be);
        be.end_list(LIST);
        be.submit(QUEUE, &[LIST]);
        be.submitted_serial()
    }

    /// A present as the live loop makes it, with the copies' turn (`live/present.rs`).
    fn replica_present(&mut self, n: &mut u64) {
        self.present();
        *n += 1;
        let p = *n;
        self.be().card_present(p);
        self.be().replica_present(p);
    }
}

/// Replicas, end to end on the renderer, with what a shader reads through the slots (the slot
/// probe, binding 4 for a shader view and 6 for a constant view):
/// * a shader view and a constant view the slots show over a buffer get a replica at a present,
///   and the slots, written once (the live cache keeps them), are resolved onto it: the GPU reads
///   the replica (a CPU store nobody reported is not seen);
/// * a reported CPU store is refreshed into the replica before the next ops;
/// * a remap of the replicated address to another page is filled again: the views read the page
///   the address shows now, never the old one;
/// * a GPU write of ours into the range ends the replica before the write's op: the views are
///   resolved to the window again (the reads after it see the write), and the piece goes back
///   once the reader passed.
#[test]
fn replicas_serve_read_views_and_follow_cpu_writes_remaps_and_gpu_writes() {
    // (Set under the GPU tests' lock the rig holds: the switches are the process's.)
    let mut r = live_rig();
    umem::cardcopy::REBIND.set("0").unwrap();
    umem::cardcopy::LIMIT_MB.set("16").unwrap();
    let stale = umem::loud::count(REPLICA_STALE_VIEW);
    let w = window_low(64 * MIB);
    let (buf, out, other, src, heap) = (w, w + 8 * MIB as usize, w + 16 * MIB as usize, w + 24 * MIB as usize, w + 32 * MIB as usize);
    let mut title = Title::new(&r.mem, 4);
    title.map(buf, 0);
    title.map(out, 1);
    title.map(other, 2);
    title.map(src, 3);
    const BUF: u64 = 0x2201;
    const SRC: u64 = 0x2202;
    r.buffer(BUF, buf, PAGE);
    r.buffer(SRC, src, PAGE);
    r.view_heap(heap);
    fill_words(buf, 64, 0x1100_0000);
    fill_words(other, 64, 0x4400_0000);
    fill_words(src, 64, 0x5500_0000);
    let (i, j) = (21u32, 23u32);
    let views = [(heap + i as usize * 32, frame::views::View::Shader { resource: BUF, desc: Some(raw_srv(4096)) }), (heap + j as usize * 32, frame::views::View::Constant { address: buf as u64, size: 256 })];
    let o = out as u64;
    let read = |r: &mut Rig, views: &[(usize, frame::views::View)], before: &mut dyn FnMut(&mut VulkanBackend)| -> (u32, u32) {
        unsafe {
            wr(out, 0);
            wr(out + 16, 0);
        }
        let v = r.execute_views(views, |be| {
            before(be);
            assert!(be.probe_buffer_slot(i, o, false) && be.probe_buffer_slot(j, o + 16, true), "the slot probe was not recorded");
        });
        r.wait(v);
        unsafe { (rd(out), rd(out + 16)) }
    };
    let mut n = 0u64;
    let first = read(&mut r, &views, &mut |_| {});
    let mut frames = 0;
    while r.be().replica_counts().views < 2 && frames < 32 {
        read(&mut r, &[], &mut |_| {});
        r.replica_present(&mut n);
        frames += 1;
    }
    let made = r.be().replica_counts();
    // (The fill runs in the next submission's setup: one list after it.)
    read(&mut r, &[], &mut |_| {});
    // A store nobody reported: the views read the replica.
    unsafe { wr(buf, 0x3300_0000) };
    let unreported = read(&mut r, &[], &mut |_| {});
    // The guards report it: refreshed before the next ops.
    r.guard_reported(buf);
    let reported = read(&mut r, &[], &mut |_| {});
    // The title shows another page at the address: filled again.
    title.map(buf, 2);
    let remapped = read(&mut r, &[], &mut |_| {});
    let after_remap = r.be().replica_counts();
    // Our GPU work copies SRC over the range, then the views are read in the same list.
    let gpu = read(&mut r, &[], &mut |be| be.copy_buffer_region(BUF, 0, SRC, 0, 256));
    let after_write = r.be().replica_counts();
    let line = r.be().mem_report();
    r.mem.collect_retired();
    let held = r.mem.replica_stats();
    let stale = umem::loud::count(REPLICA_STALE_VIEW) - stale;
    umem::cardcopy::LIMIT_MB.set("0").unwrap();
    title.end();
    r.end();
    assert_eq!(first, (0x1100_0000, 0x1100_0000), "the views do not read their buffer (setup)");
    assert!(made.views >= 2, "no replica of the views' range after {frames} frames: {made:?}");
    assert!(made.rewritten_in >= 2, "the slots written before the replica was made were not resolved onto it: {made:?}");
    assert_eq!(unreported, (0x1100_0000, 0x1100_0000), "the GPU did not read the replica (a store nobody reported was seen): {made:?}");
    assert_eq!(reported, (0x3300_0000, 0x3300_0000), "a reported CPU store was not refreshed into the replica");
    assert_eq!(remapped, (0x4400_0000, 0x4400_0000), "after a remap the views did not read the page the address shows now");
    assert!(after_remap.refills >= 1 && after_remap.views >= 2, "a remap ended the replica instead of filling it again: {after_remap:?}");
    assert_eq!(gpu, (0x5500_0000, 0x5500_0000), "a GPU write of ours into the range was not seen by the views after it");
    assert_eq!(after_write.views, 0, "views still on a replica after a GPU write into its range: {after_write:?}");
    assert!(after_write.evicted[umem::replica::Evict::GpuWrite as usize] >= 1 && after_write.rewritten_out >= 2, "{after_write:?}");
    assert_eq!(held.live as usize, after_write.ranges, "a replica's piece left live: {held:?} {after_write:?}");
    assert!(line.contains("replicas (UMEM_CARD_COPY_MB 16)"), "the memory line: {line}");
    assert_eq!(stale, 0, "a slot view named a replica that left");
}

/// An unordered view written over a replicated range ends the replica before the next op: writers
/// always get the window, and the shader views over the range read the window again.
#[test]
fn an_unordered_view_over_a_replica_sends_its_readers_back_to_the_window() {
    // (Set under the GPU tests' lock the rig holds: the switches are the process's.)
    let mut r = live_rig();
    umem::cardcopy::REBIND.set("0").unwrap();
    umem::cardcopy::LIMIT_MB.set("16").unwrap();
    let w = window_low(64 * MIB);
    let (buf, out, heap) = (w, w + 8 * MIB as usize, w + 32 * MIB as usize);
    let mut title = Title::new(&r.mem, 2);
    title.map(buf, 0);
    title.map(out, 1);
    const BUF: u64 = 0x2301;
    r.buffer(BUF, buf, PAGE);
    r.view_heap(heap);
    fill_words(buf, 64, 0x6600_0000);
    let (i, k) = (31u32, 33u32);
    let srv = [(heap + i as usize * 32, frame::views::View::Shader { resource: BUF, desc: Some(raw_srv(4096)) })];
    let o = out as u64;
    let read = |r: &mut Rig, views: &[(usize, frame::views::View)]| -> u32 {
        unsafe { wr(out, 0) };
        let v = r.execute_views(views, |be| {
            be.probe_buffer_slot(i, o, false);
        });
        r.wait(v);
        unsafe { rd(out) }
    };
    let mut n = 0u64;
    read(&mut r, &srv);
    let mut frames = 0;
    while r.be().replica_counts().views < 1 && frames < 32 {
        read(&mut r, &[]);
        r.replica_present(&mut n);
        frames += 1;
    }
    let made = r.be().replica_counts();
    read(&mut r, &[]);
    unsafe { wr(buf, 0x7700_0000) };
    let on_replica = read(&mut r, &[]);
    let uav = [(heap + k as usize * 32, frame::views::View::Unordered { resource: BUF, counter: 0, desc: Some(raw_uav(4096)) })];
    let on_window = read(&mut r, &uav);
    let after = r.be().replica_counts();
    umem::cardcopy::LIMIT_MB.set("0").unwrap();
    title.end();
    r.end();
    assert!(made.views >= 1, "no replica after {frames} frames: {made:?}");
    assert_eq!(on_replica, 0x6600_0000, "the view did not read the replica");
    assert_eq!(on_window, 0x7700_0000, "after an unordered view over the range the shader view still read the replica");
    assert_eq!(after.views, 0, "{after:?}");
    assert!(after.evicted[umem::replica::Evict::Unordered as usize] >= 1, "{after:?}");
}
