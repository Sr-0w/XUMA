//! The render core assembled: the title's stream in, command buffers out, in the title's order.
//!
//! The front thread owns every table: objects (resources, images, heaps, pipelines), the view
//! cache and the heap. It handles the stream's items in order:
//! * creations and the view-table events update the tables (a view's descriptor is written when
//!   its entry changes, never per slot read);
//! * an Execute builds its lists' tapes and records one command buffer: first the setup (new
//!   images to `GENERAL`, texture fills), then each list's tape. The command buffer is submitted
//!   with the next timeline value, after umem's binds so far (the reader contract);
//! * a Signal maps the queue's last timeline value to the title's fence value, answered when the
//!   GPU reaches it (`on_signal`, the bridge's fence watcher).
//!
//! What is not handled yet is counted by kind and reported (`report`), never dropped silently.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::Arc;

use ash::vk;
use frame::decode::{self, Call, Create};
use frame::views::{View, ViewTable};
use vicrec::Entry;

use crate::entries::{BufferRes, EntryStats, EntryWriter, Resources};
use crate::fill::Fills;
use crate::front::{Catalog, PipelineEntry, TargetInfo};

mod alias;
mod back;
mod census;
mod coherence;
mod diag;
mod framerec;
mod copies;
mod held;
mod hold;
mod placed;
mod placed_table;
mod probe_frame;
mod review;
mod room;
mod targets;
use crate::gpu::Gpu;
use crate::heap::{Heap, RAW_TWIN, VIEWS_AT};
use crate::images::Images;
use crate::pipelines::Pipelines;
use crate::push::PushCtx;
use crate::sampler::SamplerLimits;
use crate::stream::{Intake, Item};
use crate::tape::{Scratch, Tape, TapePool};
use crate::views::{Fx, ViewCache};

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

/// Inline views' arena: below the null run at the top of the shaders' heap.
const INLINE_VIEWS: u32 = vkshader::emit::INLINE_VIEWS;

/// Called with (timeline value, title fence, fence value) for each Signal.
pub type OnSignal = Box<dyn FnMut(u64, u64, u64) + Send>;
/// Called with page-guard requests: (title address, length, or length with bit 63 set to stop).
/// The PE side guards those ranges and reports the title's stores in them (`WRITTEN` events).
pub type OnGuard = Box<dyn FnMut(&[(u64, u64)]) + Send>;
/// Called with a submission's timeline value and the timestamps its lists wrote (address, kind,
/// count, stride), before `OnSubmit` for it.
pub type OnStamps = Box<dyn FnMut(u64, Vec<(u64, u8, u32, u64)>) + Send>;
/// Called with each submission's timeline value.
pub type OnSubmit = Box<dyn FnMut(u64) + Send>;
/// Called with (token, timeline value) to answer a synchronisation request before a CPU store
/// (`vicrec::event::SYNC`): the thread that sent it waits for the answer, then for the value (0:
/// nothing to wait for).
pub type OnSync = Box<dyn FnMut(u64, u64) + Send>;
/// Called with a page-mapping copy's event sequence number when the render queue reaches it, every
/// earlier submission already queued (the map-order protocol: the remap happens there, and the
/// work built after it sees the new mapping). Returns once the remap is done.
pub type OnRemap = Box<dyn FnMut(u64) + Send>;

/// Counts of what the renderer did and left out (rule 5).
#[derive(Clone, Copy, Debug, Default)]
pub struct Counts {
    /// Front time building and submitting (µs); the most submissions the GPU was behind at one.
    pub submit_us: u64,
    /// Of the front's time (µs): placed views, setup (images, fills), lists' recording, submit call.
    pub placed_us: u64,
    pub setup_us: u64,
    pub record_us: u64,
    pub queue_us: u64,
    /// Of those: images made, copies registered (registry and guards), fills recorded.
    pub image_make_us: u64,
    pub register_us: u64,
    pub fill_us: u64,
    pub gpu_behind_max: u64,
    pub gpu_behind_last: u64,
    pub executes: u64,
    pub lists: u64,
    pub lists_unknown: u64,
    pub lists_failed: u64,
    pub submits: u64,
    pub creates_failed: u64,
    pub pipelines_made: u64,
    /// Pipelines of objects the title let go or made again, destroyed after the GPU.
    pub pipelines_destroyed: u64,
    pub pipelines_failed: u64,
    pub pipelines_untranslated: u64,
    pub images_failed: u64,
    pub calls_undecoded: u64,
    pub calls_pending: u64,
    pub remaps: u64,
    pub refills: u64,
    /// Submissions of first fills sent ahead of an Execute (a load burst: renderer/copies.rs).
    pub fills_ahead: u64,
    pub samplers: u64,
    pub rect_stages_missing: u64,
    pub written: u64,
    /// Pipelines the driver found in the cache, and those compiled cold (creation feedback).
    pub pipelines_cache_hits: u64,
    pub pipelines_cold: u64,
    /// Pipelines with host words the push program cannot fill yet (0x101/0x102).
    pub pipelines_unserved_words: u64,
    /// Executes that waited for their pipelines, and the time they waited.
    pub pipeline_waits: u64,
    /// Textures whose title memory another live texture covers, buffers over a texture's memory.
    pub textures_aliased: u64,
    /// Title memory ranges the renderer's copies wrote, told to the derived registry.
    pub gpu_writes: u64,
    /// The title's own GPU stores into title memory (C9.5, stores.rs): ranges told, and what could
    /// not be turned into bytes.
    pub title_stores: u64,
    pub stores: crate::stores::StoreCounts,
    pub buffers_over_textures: u64,
    pub pipeline_wait_us: u64,
    /// Of the setup (µs, the frame record's split of `setup_us`): the copies' bookkeeping (made,
    /// named, registered, put off), RT planning and its maintenance, the lists' preparation
    /// (pipelines asked, targets made), the setup's fills (first fills, refills, flush); and the
    /// write-backs after the submission (outside the setup).
    pub setup_copies_us: u64,
    pub setup_rt_us: u64,
    pub setup_prepare_us: u64,
    pub setup_fill_us: u64,
    pub back_us: u64,
}

/// A title pipeline as created: its shaders (stage, container hash) and graphics state.
struct PipelineSource {
    shaders: Vec<(String, String)>,
    graphics: Option<Box<frame::gfx::GraphicsState>>,
}

/// What the lists read while they are built: written by the front between Executes only, read
/// by the builders (`Catalog`), shared by reference with no lock.
pub struct Tables {
    mem: Arc<umem::Memory>,
    entries: FxMap<u64, PipelineEntry>,
    view_heaps: FxMap<u64, u64>,
    res: Resources,
    targets: FxMap<(u64, [u32; 6], bool), TargetInfo>,
    images: FxMap<u64, crate::front::ImageRef>,
    signatures: FxMap<u64, crate::front::Signature>,
    zero: u64,
    tables: u64,
    /// This Execute's RT records by (list position, RT call ordinal), planned by the front.
    rt: FxMap<(u32, u32), crate::rt::RtRecord>,
    /// Colour twins of depth textures viewed for unordered access (twin.rs).
    twins: FxMap<u64, crate::twin::Twin>,
}

pub struct Renderer {
    pub g: Arc<Gpu>,
    t: Tables,
    heap: Arc<Heap>,
    table: ViewTable,
    views: ViewCache,
    images: Images,
    fills: Fills,
    pipes: Pipelines,
    compiler: crate::compile::Compiler,
    sources: FxMap<u64, PipelineSource>,
    heaps: FxMap<u64, u64>,
    intake: Intake,
    tapes: TapePool,
    scratch: Scratch,
    workers: crate::workers::Pool<crate::parallel::ListJob>,
    front_worker: crate::parallel::Worker,
    translations: rusqlite::Connection,
    /// The zero buffer root views never set read (its address is `t.zero`), kept alive here.
    _zero: crate::gpu::Buffer,
    presenter: crate::present::Presenter,
    /// View-table entries waiting for the resource they name, by resource.
    waiting_for: FxMap<u64, Vec<u32>>,
    /// The first pipeline build error (the report).
    first_pipeline_error: Option<String>,
    first_indirect_error: Option<String>,
    /// The first image that could not be made (the report).
    first_image_error: Option<String>,
    pipelines_failed_ids: std::collections::HashSet<u64>,
    /// The `rect-gs` tool's build (its rectangle stages in the translations database are keyed by it).
    rect_tool: String,
    /// Diagnostics (`XUMA_RENDER_PROBE=1`): pixels of the presented image read back every 60 presents.
    probe: Option<crate::gpu::Buffer>,
    pub probe_line: Option<String>,
    queue: vk::Queue,
    pool: vk::CommandPool,
    timeline: vk::Semaphore,
    serial: u64,
    /// Pipelines the title let go (or made again under their id), destroyed after the GPU.
    dead_pipelines: crate::retire::RetireQueue<vk::Pipeline>,
    mesh: ash::ext::mesh_shader::Device,
    rt: Option<crate::rt::Rt>,
    crumbs: Option<crate::crumbs::Crumbs>,
    crumb_buffer: crate::gpu::Buffer,
    /// What the indirect rewrites told (commands run empty, sizes).
    indirect_report: Arc<crate::indirect::Report>,
    /// Live textures' title memory: start to (end, resource), for the aliasing counts.
    texture_spans: std::collections::BTreeMap<u64, (u64, u64)>,
    span_of: FxMap<u64, u64>,
    /// Submissions in flight and what they hold; the device lost once said.
    flight: std::collections::VecDeque<(u64, String)>,
    device_lost: bool,
    in_flight: std::collections::VecDeque<(u64, vk::CommandBuffer)>,
    pub entry_stats: EntryStats,
    /// Texture copies registered with umem's derived registry (contract C8): registration -> image,
    /// and image -> (registration, title range).
    derived: FxMap<umem::derived::DerivedId, u64>,
    derived_of: FxMap<u64, (umem::derived::DerivedId, (u64, u64))>,
    /// Copies made since the last settle: registered and guarded by the batch, once per Execute,
    /// ahead of their fills (umem `regbatch`; docs/xuma/streaming.md sections 2 and 5).
    copies: umem::regbatch::Batch<u64>,
    /// Images to fill again (their title memory changed) before the next lists.
    refill: Vec<u64>,
    /// The title's queues in order: what waits behind value and fence waits (renderer/hold.rs).
    sched: hold::Sched,
    /// Render targets not made, by reason: count, first (resource, description).
    targets_missing: HashMap<&'static str, (u64, String)>,
    /// Frame dumps (`XUMA_DUMP_DIR`, dump.rs).
    dumper: Option<crate::dump::Dumper>,
    /// Views of placed memory: their textures and table entries (renderer/placed.rs).
    placed: placed::Placed,
    /// Placed views over textures the GPU writes (renderer/alias.rs).
    aliases: alias::Aliases,
    coherence: coherence::Coherence,
    /// Write-backs of GPU-written textures read through their title memory (renderer/back.rs).
    back: back::Back,
    room_stats: room::RoomStats,
    /// The census of placed records in the shader-visible view heaps (renderer/census.rs).
    census: census::Census,
    /// The diagnostics control channel (`XUMA_DEBUG_DIR/ctl`, xuma-debug).
    control: Option<xuma_debug::control::Control>,
    pixprobe: probe_frame::ProbeFrame,
    /// The frame record in the latency trace (`VKB_LAT`, renderer/framerec.rs).
    frame_rec: framerec::FrameRec,
    /// The fingerprint of each registered texture's title memory at its last fill (with dumps).
    fill_prints: FxMap<u64, u64>,
    /// With dumps: GPU copies into each texture and its fills from title memory.
    copies_in: FxMap<u64, u32>,
    fill_counts: FxMap<u64, u32>,
    audit: crate::audit::AuditStats,
    audit_first: Vec<String>,
    target_fail_first: Option<String>,
    /// The shader-visible sampler heap (start, its own slot count: xr57), its slots' words as last
    /// written into the host's sampler heap, and the samplers made, by description.
    sampler_heap: Option<(u64, usize)>,
    sampler_words: Vec<[u32; 3]>,
    samplers: FxMap<[u32; 13], vk::Sampler>,
    /// Calls not handled, by entry (the report's top ones).
    pending_by: FxMap<u16, u64>,
    /// The stream position of the item being handled.
    position: u64,
    /// Title presents handled, and each frame's last timeline value (contract C4: the PE side
    /// reuses what a frame may read once its work completed, `umem::set_gpu_done_frame`).
    presents: u64,
    frame_ends: std::collections::VecDeque<(u64, u64)>,
    list_stats: crate::front::ListStats,
    pub counts: Counts,
    pub on_signal: Option<OnSignal>,
    pub on_submit: Option<OnSubmit>,
    pub on_remap: Option<OnRemap>,
    pub on_stamps: Option<OnStamps>,
    pub on_guard: Option<OnGuard>,
    pub on_sync: Option<OnSync>,
    /// The completeness review's counters (renderer/review.rs).
    review: review::ReviewCounts,
    /// The timestamps of the lists being submitted.
    stamps: Vec<(u64, u8, u32, u64)>,
}

impl Renderer {
    /// The renderer on umem's device; `translations`: the translator's database to read.
    /// `translations`: the shaders' database, `contract`: the key of the contract it states.
    pub fn new(mem: Arc<umem::Memory>, translations: &std::path::Path, contract: &str) -> Result<Renderer, String> {
        let g = Arc::new(Gpu::new(mem.clone()));
        // Decided before any pipeline or image is made (images.rs).
        crate::images::alpha8_native(&g);
        let heap = Arc::new(Heap::new(&g)?);
        let lim = SamplerLimits::of(&g);
        for l in crate::pipelines::claim_cache(&g, contract)? {
            eprintln!("xuma-render: {l}");
        }
        let pipes = Pipelines::new(&g.dev, heap.sets, lim)?;
        let fills = Fills::new(&g)?;
        // Pipeline builds: the cores the workers leave. A draw never waits for its pipeline in a
        // later Execute: the Execute that needs it waits here (`wait_pipelines`).
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(2);
        let compiler = crate::compile::Compiler::new(g.dev.clone(), threads).map_err(|e| format!("compile threads: {e}"))?;
        // The passes are the title's targets and the pipelines its states' formats: where one has
        // an attachment the other does not, only VK_EXT_dynamic_rendering_unused_attachments makes
        // the draw valid (umem create.rs).
        if !umem::dynamic_rendering_unused_attachments() {
            umem::loud::fail("xuma-render: the device has no VK_EXT_dynamic_rendering_unused_attachments", || "draws whose pipeline and pass name different attachments are invalid usage".into());
        }
        // Unbound vertex slots and null views are bound to no buffer (front.rs `ready_to_draw`, heap.rs).
        if !umem::null_descriptor() {
            umem::loud::fail("xuma-render: the device has no robustness2 nullDescriptor", || "null vertex bindings and descriptors are invalid usage".into());
        }
        let zero = g.buffer(umem::budget::Account::Other("xuma zero"), 1 << 16, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER, crate::gpu::Place::Upload)?;
        // SAFETY: the mapped zero buffer is not read by the GPU yet.
        unsafe { std::ptr::write_bytes(zero.ptr, 0, zero.size as usize) };
        let translations = rusqlite::Connection::open_with_flags(translations, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(|e| format!("translations {}: {e}", translations.display()))?;
        // Entries up to the translator's `VIEW_ENTRIES`, the inline arena right above them.
        let inline_base = VIEWS_AT + vkshader::emit::VIEW_ENTRIES;
        debug_assert!(inline_base + INLINE_VIEWS <= RAW_TWIN - 1 - crate::heap::NULL_RUN);
        let views = ViewCache::new(VIEWS_AT, vkshader::emit::VIEW_ENTRIES, inline_base, INLINE_VIEWS);
        // SAFETY: object creation on a live device.
        let (queue, pool, timeline) = unsafe {
            let queue = g.dev.get_device_queue(g.family, 0);
            let pool = g
                .dev
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(|e| format!("command pool: {e}"))?;
            let mut tl = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let timeline = g.dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl), None).map_err(|e| format!("timeline: {e}"))?;
            (queue, pool, timeline)
        };
        // umem's unbinds wait for the reader timeline at the last value submitted (the contract
        // every reader of title memory keeps): this timeline is the reader.
        mem.set_reader_timeline(timeline);
        mem.reader_reserve(1);
        // It publishes completed frames: the title's Present is paced on them (C6), freed view-table
        // entries wait for them (C4).
        umem::register_frame_pacing_renderer();
        umem::derived::advance(0);
        let mesh = ash::ext::mesh_shader::Device::new(&g.instance, &g.dev);
        // Workers: the cores the title's threads leave (the front thread works in every round too).
        let n = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(4).clamp(1, 8);
        let indirect_report = crate::indirect::Report::new(&g)?;
        let ctxs = (0..n).map(|_| crate::parallel::Worker::new(&g, &indirect_report)).collect::<Result<Vec<_>, _>>()?;
        let workers = crate::workers::Pool::new(ctxs, "xuma-list").map_err(|e| format!("workers: {e}"))?;
        let front_worker = crate::parallel::Worker::new(&g, &indirect_report)?;
        let g_ref = g.clone();
        let t = Tables {
            mem: mem.clone(),
            entries: FxMap::default(),
            view_heaps: FxMap::default(),
            res: Resources::default(),
            targets: FxMap::default(),
            images: FxMap::default(),
            signatures: FxMap::default(),
            zero: zero.addr,
            tables: heap.tables.addr,
            rt: FxMap::default(),
            twins: FxMap::default(),
        };
        // Hardware RT: the top-level table at set 0 binding 7 (entry 0 the empty top level).
        let rt = crate::rt::Rt::new(&g, &heap)?;
        let crumb_buffer = g.buffer(umem::budget::Account::Other("xuma breadcrumbs"), 256, vk::BufferUsageFlags::TRANSFER_DST, crate::gpu::Place::Upload)?;
        let crumbs = crate::crumbs::Crumbs::new(&g.instance, &g.dev, crumb_buffer.buf);
        if let Some(r) = rt.as_ref() {
            heap.rtas_table(&g, r.table_buffer.addr, r.table_buffer.size);
        }
        // Every sampler slot starts as one defined sampler (the API's default description): the
        // sampler heap's mapped memory is not initialised, and a slot the title has not written
        // yet (or whose record does not resolve yet) must not hold random descriptor bytes.
        let default_sampler = crate::sampler::make(&g.dev, &crate::sampler::state(&review::default_sampler(), &lim))?;
        for i in 0..crate::heap::SAMPLERS {
            heap.sampler(&g, i, default_sampler);
        }
        Ok(Renderer {
            g,
            t,
            heap: heap.clone(),
            table: ViewTable::default(),
            views,
            images: {
                // (At the card's limit it waits on the timeline for the memory of ended images.)
                let mut images = Images::default();
                images.set_timeline(timeline);
                images.set_heap(heap.clone());
                images
            },
            fills,
            pipes,
            compiler,
            sources: FxMap::default(),
            heaps: FxMap::default(),
            intake: Intake::default(),
            tapes: TapePool::default(),
            scratch: Scratch::default(),
            workers,
            front_worker,
            translations,
            presenter: crate::present::Presenter::new(&g_ref),
            probe: std::env::var_os("XUMA_RENDER_PROBE").filter(|v| v == "1").and_then(|_| g_ref.buffer(umem::budget::Account::Staging, 4096, vk::BufferUsageFlags::TRANSFER_DST, crate::gpu::Place::Upload).ok()),
            probe_line: None,
            rect_tool: xuma_translate::contract::translator_source()[..16].to_owned(),
            waiting_for: FxMap::default(),
            first_pipeline_error: None,
            first_indirect_error: None,
            first_image_error: None,
            pipelines_failed_ids: std::collections::HashSet::new(),
            _zero: zero,
            queue,
            pool,
            timeline,
            serial: 0,
            dead_pipelines: crate::retire::RetireQueue::new(),
            mesh,
            rt,
            crumbs,
            crumb_buffer,
            indirect_report,
            texture_spans: std::collections::BTreeMap::new(),
            span_of: FxMap::default(),
            flight: std::collections::VecDeque::new(),
            device_lost: false,
            in_flight: std::collections::VecDeque::new(),
            entry_stats: EntryStats::default(),
            derived: FxMap::default(),
            derived_of: FxMap::default(),
            copies: umem::regbatch::Batch::new(),
            refill: Vec::new(),
            sched: hold::Sched::default(),
            targets_missing: HashMap::new(),
            dumper: crate::dump::Dumper::from_env(),
            placed: placed::Placed::default(),
            aliases: alias::Aliases::default(),
            coherence: coherence::Coherence::new(),
            back: back::Back::default(),
            room_stats: room::RoomStats::default(),
            census: census::Census::default(),
            control: xuma_debug::control::Control::from_env(),
            pixprobe: Default::default(),
            frame_rec: Default::default(),
            fill_prints: FxMap::default(),
            copies_in: FxMap::default(),
            fill_counts: FxMap::default(),
            audit: crate::audit::AuditStats::default(),
            audit_first: Vec::new(),
            target_fail_first: None,
            pending_by: FxMap::default(),
            sampler_heap: None,
            sampler_words: vec![[0; 3]; crate::heap::SAMPLERS as usize],
            samplers: FxMap::default(),
            position: 0,
            presents: 0,
            frame_ends: std::collections::VecDeque::new(),
            list_stats: crate::front::ListStats::default(),
            counts: Counts::default(),
            on_signal: None,
            on_submit: None,
            on_remap: None,
            on_stamps: None,
            on_guard: None,
            on_sync: None,
            review: review::ReviewCounts::default(),
            stamps: Vec::new(),
        })
    }

    pub fn timeline(&self) -> vk::Semaphore {
        self.timeline
    }

    /// One batch of the title's stream.
    pub fn batch(&mut self, bytes: &[u8]) {
        let mut intake = std::mem::take(&mut self.intake);
        intake.batch(bytes, |intake, item| self.item(intake, item));
        self.intake = intake;
    }

    fn item(&mut self, intake: &Intake, item: Item<'_>) {
        self.position = match &item {
            Item::Create { seq, .. } | Item::Gone { seq, .. } | Item::Call { seq, .. } | Item::Execute { seq, .. } | Item::Written { seq, .. } | Item::Sync { seq, .. } => *seq,
        };
        match item {
            Item::Create { entry, this, made, addresses, args, .. } => self.create(entry, this, made, addresses, args),
            Item::Gone { id, .. } => self.gone(id),
            Item::Call { entry, this, args, seq } => self.call(entry, this, args, seq),
            Item::Execute { queue, lists, .. } => self.execute(intake, queue, lists),
            Item::Sync { payload, .. } => self.cpu_sync(payload),
            Item::Written { ranges, seq } => {
                // The title's stores into guarded memory, told to the derived registry at their
                // position (C8): the copies over them are filled again before later work.
                let r: Vec<(u64, u64)> = ranges
                    .chunks_exact(16)
                    .map(|c| (frame::rd::u64_at(c, 0) & ((1 << 48) - 1), frame::rd::u64_at(c, 8)))
                    .collect();
                umem::derived::wrote_all_at(&r, seq, umem::derived::Writer::TitlePage);
                self.probe_written(&r, seq);
                self.counts.written += r.len() as u64;
                self.poll_held();
            }
        }
    }

    fn create(&mut self, entry: u16, this: u64, made: u64, addresses: &[u8], args: &[u8]) {
        let Ok(c) = decode::decode_create(entry, this, made, addresses, args) else {
            self.counts.creates_failed += 1;
            return;
        };
        if made == 0 {
            return;
        }
        let first = c.addresses.first().copied();
        match c.create {
            Create::DescriptorHeap { desc } => {
                let d = desc.unwrap_or(&[]);
                let kind = frame::rd::u32_at(d, 0);
                if let Some(start) = frame::objects::placed_heap_start(d).or(first) {
                    if kind == 0 {
                        self.t.view_heaps.insert(made, start);
                        if frame::rd::u32_at(d, 8) & 1 != 0 {
                            self.census.heap_made(made, start, u64::from(frame::rd::u32_at(d, 4)));
                        }
                    }
                    // A shader-visible sampler heap (flag 1): the shaders index its slots.
                    if kind == 1 && frame::rd::u32_at(d, 8) & 1 != 0 {
                        self.review.sampler_heap_made(made);
                        self.sampler_heap = Some((start, crate::sampler::heap_slots(frame::rd::u32_at(d, 4))));
                        self.sampler_words.iter_mut().for_each(|w| *w = [0; 3]);
                    }
                }
            }
            Create::Signature { desc, args, .. } => {
                let d = desc.unwrap_or(&[]);
                let (stride, n) = (frame::rd::u32_at(d, 0), frame::rd::u32_at(d, 4) as usize);
                self.t.signatures.insert(made, crate::front::Signature::parse(stride, args.unwrap_or(&[]), n));
            }
            Create::Fence { initial, .. } => {
                self.sched.fence_made(made, initial);
            }
            Create::Heap { .. } => {
                if let Some(a) = first {
                    self.heaps.insert(made, a);
                }
            }
            Create::Committed { desc: Some(d), .. } | Create::Committed3 { desc: Some(d), .. } => self.resource(made, d, first),
            Create::AtAddress { address, desc: Some(d), .. } => self.resource(made, d, Some(address)),
            Create::Placed { heap, offset, desc: Some(d), .. } => {
                let at = self.heaps.get(&heap).map(|h| h + offset);
                self.resource(made, d, at);
            }
            Create::Pipeline { shaders, graphics } => {
                let list = shaders.iter().map(|(stage, code)| ((*stage).to_owned(), hex16(code))).collect();
                let graphics = graphics.and_then(frame::gfx::GraphicsState::parse).map(Box::new);
                self.sources.insert(made, PipelineSource { shaders: list, graphics });
                self.pipeline_gone(made);
                self.compiler.forget(made);
                self.pipelines_failed_ids.remove(&made);
            }
            _ => {}
        }
    }

    fn resource(&mut self, id: u64, d: frame::d3d::ResourceDesc, address: Option<u64>) {
        self.resource_inner(id, d, address);
        // Views made before their resource: made now (only those naming it).
        if let Some(entries) = self.waiting_for.remove(&id) {
            let mut w = EntryWriter { gpu: &self.g, heap: &self.heap, res: &self.t.res, images: &mut self.images, bias: self.g.mem.device_bias(), align: 4, stats: &mut self.entry_stats };
            for i in entries {
                self.views.retry(i, &self.table, &mut w);
            }
        }
    }

    fn resource_inner(&mut self, id: u64, d: frame::d3d::ResourceDesc, address: Option<u64>) {
        if d.is_buffer() {
            if let Some(a) = address {
                self.t.res.buffer_made(id, BufferRes { address: a, size: d.width });
                // A buffer over a texture's memory (the title may write the texture's bytes
                // through it: measured, see `texture_spans`).
                if self.overlaps(a, d.width.max(1), id) {
                    self.counts.buffers_over_textures += 1;
                }
            }
            return;
        }
        let key = frame::texture::TexKey::Object(id);
        let Some(info) = frame::texture::TextureInfo::build(key, d, address, None, 0) else { return };
        self.texture_made(id, info, 0);
    }

    /// The image of texture `id` from `info`, its level 0 the title's level `base` (0 but for a
    /// placed texture held from a level on, renderer/held.rs); registered as a copy of the title
    /// memory `info` reads when the GPU does not write it.
    fn texture_made(&mut self, id: u64, info: frame::texture::TextureInfo, base: u32) {
        // The id made again without a GONE between: the texture it named ends first, as if let
        // go (its attachment views, registration, aliases and write-backs name the old image).
        if self.images.get(id).is_some() || self.images.waits(id) {
            self.images.stats.remade += 1;
            self.gone(id);
        }
        let (d, address) = (info.desc, info.address);
        // The title memory the texture takes: what it is filled from when that is narrower than
        // the whole description (a texture held from a level on).
        let span = match info.source {
            frame::texture::Source::TitleMemory { tiled_bytes, .. } => Some(tiled_bytes),
            _ => info.tiled_bytes,
        };
        if let (Some(a), Some(n)) = (address, span) {
            if self.overlaps(a, n.max(1), id) {
                self.counts.textures_aliased += 1;
            }
            self.texture_spans.insert(a, (a + n.max(1), id));
            self.span_of.insert(id, a);
        }
        // A texture the title made as an object, that the GPU does not write and that takes its
        // contents from title memory: its image is made when a view or a copy first names it
        // (`Images::declare`; renderer/copies.rs `adopt_named`), not here.
        let lazy = base == 0 && matches!(info.key, frame::texture::TexKey::Object(_)) && matches!(info.source, frame::texture::Source::TitleMemory { .. }) && d.flags & 7 == 0;
        if lazy {
            self.copy_noted(id, &d, address, base);
            self.images.declare(id, info, base);
            return;
        }
        let t_make = std::time::Instant::now();
        let made = self.images.make_from(&self.g, id, info, base);
        self.counts.image_make_us += t_make.elapsed().as_micros() as u64;
        match made {
            Err(e) => {
                self.counts.images_failed += 1;
                self.first_image_error.get_or_insert(e);
            }
            Ok(()) => self.texture_adopted(id),
        }
    }

    /// The host's sampler heap brought to the title's: each slot whose words changed since it was
    /// last written gets its sampler (made once per description). 2,048 slots of 16 bytes, read
    /// where the title keeps them.
    fn sync_samplers(&mut self) {
        let Some((start, count)) = self.sampler_heap else { return };
        for i in 0..count {
            // SAFETY: the sampler heap's `count` slots are the title's committed memory, mapped at
            // its address for the heap's life; a word read torn is read again at the next Execute.
            let w: [u32; 3] = unsafe { std::ptr::read_volatile((start as usize + 16 * i) as *const [u32; 3]) };
            if w == self.sampler_words[i] {
                continue;
            }
            let desc = match self.table.resolve_ref(w) {
                frame::views::ResolvedRef::Borrowed(View::Sampler(d)) => crate::sampler::SamplerDesc::from_d3d(d),
                frame::views::ResolvedRef::Borrowed(View::ConsoleSampler(c)) => crate::sampler::SamplerDesc::from_console(c),
                // The slot is read where the title keeps it, which may be ahead of the stream: a
                // record whose entry event has not come yet does not resolve now. Its words are
                // not kept, so it is read again at the next Execute (kept, the slot would have
                // stayed on its old sampler for good); what does not resolve is counted by slot.
                _ => {
                    self.review.sampler_unresolved(i, w != [0; 3]);
                    continue;
                }
            };
            self.review.sampler_unresolved(i, false);
            let key = desc.key();
            let s = match self.samplers.get(&key) {
                Some(&s) => s,
                None => {
                    let lim = SamplerLimits::of(&self.g);
                    match crate::sampler::make(&self.g.dev, &crate::sampler::state(&desc, &lim)) {
                        Ok(s) => {
                            self.samplers.insert(key, s);
                            s
                        }
                        Err(e) => {
                            self.review.samplers_failed += 1;
                            self.review.first_sampler_error.get_or_insert(e);
                            continue;
                        }
                    }
                }
            };
            self.sampler_words[i] = w;
            self.heap.sampler(&self.g, i as u32, s);
            self.counts.samplers += 1;
        }
    }

    fn gone(&mut self, id: u64) {
        // A copy that ended before its settle was never registered or guarded; a settled one
        // is unregistered now and its guard released with the next settle's arm.
        if !self.copies.cancel(&id) {
            if let Some((d, range)) = self.derived_of.remove(&id) {
                umem::derived::unregister(d);
                self.derived.remove(&d);
                self.copies.release_guard(range);
            }
        }
        self.t.res.gone(id);
        self.review.sampler_heap_gone(id);
        self.written_gone(id);
        self.coherence_gone(id);
        if let Some(a) = self.span_of.remove(&id) {
            if self.texture_spans.get(&a).is_some_and(|v| v.1 == id) {
                self.texture_spans.remove(&a);
            }
        }
        // (The submission being built may name it already.)
        self.images.gone(id, self.serial + 1);
        self.t.images.remove(&id);
        self.pipeline_gone(id);
        self.sources.remove(&id);
        self.t.view_heaps.remove(&id);
        self.census.heap_gone(id);
        self.t.targets.retain(|k, _| k.0 != id);
    }

    fn call(&mut self, entry: u16, this: u64, args: &[u8], seq: u64) {
        if entry == Entry::CopyPageMappings as u16 || entry == Entry::CopyPageMappingsRanges as u16 {
            self.counts.remaps += 1;
            if let Some(f) = self.on_remap.as_mut() {
                f(seq);
            }
            return;
        }
        let Ok(rec) = decode::decode_call(entry, this, args) else {
            self.counts.calls_undecoded += 1;
            return;
        };
        if self.table.apply(&rec.call) {
            match rec.call {
                Call::ViewEntry { i, generation, .. } => {
                    if let Some((view, g)) = self.table.entries.get(i as usize).cloned() {
                        if g == generation {
                            let mut w = EntryWriter { gpu: &self.g, heap: &self.heap, res: &self.t.res, images: &mut self.images, bias: self.g.mem.device_bias(), align: 4, stats: &mut self.entry_stats };
                            self.views.entry_changed(i, generation, &view, &mut w);
                            // Waiting for its resource: retried when that resource is made.
                            if self.views.is_pending(i) {
                                if let View::Shader { resource, .. } | View::Unordered { resource, .. } = view {
                                    self.waiting_for.entry(resource).or_default().push(i);
                                }
                            }
                        }
                    }
                }
                Call::ViewForget { i, .. } => {
                    let mut w = EntryWriter { gpu: &self.g, heap: &self.heap, res: &self.t.res, images: &mut self.images, bias: self.g.mem.device_bias(), align: 4, stats: &mut self.entry_stats };
                    self.views.entry_forgotten(i, &mut w);
                }
                Call::ViewShape { number, .. } => {
                    if let Some(shape) = self.table.shapes.get(number as usize) {
                        self.heap.set_shape_row(number, shape_row(shape));
                    }
                }
                _ => {}
            }
            return;
        }
        match rec.call {
            // A queue's operations keep their place behind its held work.
            Call::Signal { fence, value } => self.scheduled(|s, r| s.signal(r, this, fence, value)),
            Call::ViewPlaced { w0, w1 } => {
                let t0 = std::time::Instant::now();
                self.placed_view(w0, w1);
                self.counts.placed_us += t0.elapsed().as_micros() as u64;
            }
            Call::Present { resources, planes, params, details } => {
                // What the present says of its planes goes with it to where it is shown (the
                // scheduler may hold it): review.rs.
                self.review.present_noted(&frame::d3d::present_planes(planes, params, &resources, details), planes);
                self.scheduled(|s, r| s.present(r, this, resources))
            }
            // A GPU wait for a fence: met by a Signal already placed (or the fence's start or a
            // CPU signal), else the queue holds until it is.
            Call::Wait { fence, value } => self.scheduled(|s, r| s.wait(r, this, fence, value)),
            Call::FenceSignal { value } => self.scheduled(|s, r| s.fence_signal(r, this, value)),
            // Covered elsewhere: a view's descriptor comes from its view-table event, not from the
            // call that made it; a pipeline builder names a pipeline the creation already gave.
            Call::CreateCbv { .. }
            | Call::CreateSrv { .. }
            | Call::CreateUav { .. }
            | Call::CreateRtv { .. }
            | Call::CreateDsv { .. }
            | Call::CreateSampler { .. }
            | Call::CreateSamplerX { .. }
            | Call::CreatePlacedSrv { .. }
            | Call::CreatePlacedUav { .. }
            | Call::CopyDescriptorsSimple { .. }
            | Call::CopyDescriptors { .. }
            | Call::PipelineBuilder { .. } => {}
            _ => {
                self.counts.calls_pending += 1;
                *self.pending_by.entry(entry).or_insert(0) += 1;
            }
        }
    }

    /// Pipeline `id` ended (let go, or made again): it is destroyed once the GPU completed the
    /// submission being built, the last that may bind it (it was dropped and never destroyed).
    /// Its layout is the cache's, shared by content.
    fn pipeline_gone(&mut self, id: u64) {
        if let Some(p) = self.t.entries.remove(&id) {
            self.dead_pipelines.push(self.serial + 1, p.pipeline);
            self.counts.pipelines_destroyed += 1;
        }
    }

    /// The pipeline `id`, made on first use from its translations.
    fn pipeline(&mut self, id: u64) {
        if self.t.entries.contains_key(&id) || self.compiler.asked(id) {
            return;
        }
        let Some(src) = self.sources.get(&id) else { return };
        let db = &self.translations;
        let mut stages = Vec::with_capacity(src.shaders.len());
        for (stage, hash) in &src.shaders {
            let base = if stage == "pixel" || stage == "PS" { 32 } else { 0 };
            let row: Option<(Vec<u8>, Vec<u8>)> = db
                .query_row("SELECT s.meta, c.code FROM shaders s JOIN spirv c ON c.hash = s.hash AND c.base = s.base WHERE s.hash = ?1 AND s.base = ?2", rusqlite::params![hash, base], |r| Ok((r.get(0)?, r.get(1)?)))
                .ok();
            match row.and_then(|(m, c)| crate::translation::parse(&m, &c, base).ok()) {
                Some(t) => stages.push(t),
                None => {
                    self.counts.pipelines_untranslated += 1;
                    return;
                }
            }
        }
        // A rectangle pipeline (the console's topology type 19) gets the geometry stage that
        // completes each rectangle from its three vertices, made for its vertex and pixel shaders.
        const RECT_PIPELINE: u32 = 19;
        if src.graphics.as_ref().is_some_and(|g| g.topology == RECT_PIPELINE) {
            let hash_of = |st: &str| src.shaders.iter().find(|(s, _)| s == st).map(|(_, h)| h.clone());
            let gs: Option<Vec<u8>> = match (Some(&self.rect_tool), hash_of("vertex")) {
                (Some(tool), Some(vs)) => {
                    let ps = hash_of("pixel").unwrap_or_else(|| "none".into());
                    db.query_row("SELECT spirv FROM rectgs WHERE tool = ?1 AND vs = ?2 AND ps = ?3", rusqlite::params![tool, vs, ps], |r| r.get(0)).ok()
                }
                _ => None,
            };
            match gs {
                Some(b) if b.len() % 4 == 0 && b.len() >= 20 => stages.push(crate::pipelines::Translation {
                    spirv: b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                    stage: vk::ShaderStageFlags::GEOMETRY,
                    push_base: 0,
                    roots: Vec::new(),
                    user_words: Vec::new(),
                    user_dwords: 0,
                    static_samplers: [None; crate::pipelines::STATIC_SAMPLERS],
                    threads: [1, 1, 1],
                    wave: None,
                    inputs: Vec::new(),
                    stores: crate::stores::StoreSet::none(),
                }),
                // Without it the rectangle would be half a rectangle: not drawn, and named.
                _ => {
                    self.counts.rect_stages_missing += 1;
                    umem::loud::fail("a rectangle pipeline without its geometry stage (its draws are left out)", || format!("xuma-render: {:?}, maker {}", src.shaders, self.rect_tool));
                    return;
                }
            }
        }
        let refs: Vec<&crate::pipelines::Translation> = stages.iter().collect();
        let layout = match &src.graphics {
            Some(_) => self.pipes.layout_for(&self.g.dev, &refs),
            None if stages.len() == 1 => self.pipes.layout_for(&self.g.dev, &refs),
            None => Err("a pipeline without state of several stages".into()),
        };
        match layout {
            Ok(layout) => {
                let graphics = src.graphics.clone();
                let cache = self.pipes.cache_for(src.shaders.iter().map(|(s, h)| (s.as_str(), h.as_str())));
                self.compiler.request(crate::compile::Job { id, cache, layout, stages, graphics });
            }
            Err(_) => self.counts.pipelines_failed += 1,
        }
    }

    /// The pipelines the compile threads made since the last Execute.
    fn take_made(&mut self) {
        let (entries, counts, first, failed) = (&mut self.t.entries, &mut self.counts, &mut self.first_pipeline_error, &mut self.pipelines_failed_ids);
        self.compiler.ready(|id, r| Self::made(entries, counts, first, failed, id, r));
    }

    fn made(entries: &mut FxMap<u64, PipelineEntry>, counts: &mut Counts, first: &mut Option<String>, failed: &mut std::collections::HashSet<u64>, id: u64, r: Result<PipelineEntry, String>) {
        match r {
            Ok(p) => {
                counts.pipelines_made += 1;
                if p.cached {
                    counts.pipelines_cache_hits += 1;
                } else {
                    counts.pipelines_cold += 1;
                }
                if !p.push.unsupported.is_empty() {
                    counts.pipelines_unserved_words += 1;
                }
                entries.insert(id, p);
            }
            Err(e) => {
                counts.pipelines_failed += 1;
                failed.insert(id);
                first.get_or_insert_with(|| format!("pipeline {id:#x}: {e}"));
            }
        }
    }

    /// Waits until every pipeline the Execute's lists set is made or failed: no draw or dispatch
    /// is left out because its pipeline was still being built.
    fn wait_pipelines(&mut self, lists: &[&crate::stream::ListRec]) {
        let t0 = std::time::Instant::now();
        let mut waited = false;
        loop {
            let pending = lists.iter().any(|r| {
                r.calls.iter().any(|c| {
                    if c.entry != Entry::SetPipeline as u16 && c.entry != Entry::ListReset as u16 {
                        return false;
                    }
                    let a = r.args(c);
                    let id = if c.entry == Entry::SetPipeline as u16 { frame::rd::u64_at(a, 0) } else { frame::rd::u64_at(a, 8) };
                    id != 0 && self.compiler.asked(id) && !self.t.entries.contains_key(&id) && !self.pipelines_failed_ids.contains(&id)
                })
            });
            if !pending {
                break;
            }
            let Some((id, r)) = self.compiler.wait_one() else { break };
            waited = true;
            Self::made(&mut self.t.entries, &mut self.counts, &mut self.first_pipeline_error, &mut self.pipelines_failed_ids, id, r);
        }
        if waited {
            self.counts.pipeline_waits += 1;
            self.counts.pipeline_wait_us += t0.elapsed().as_micros() as u64;
        }
    }

    /// Before a list is built: its pipelines made, its targets' views made (the build only reads).
    fn prepare(&mut self, list: &crate::stream::ListRec) {
        self.back_note_list(0, list);
        if self.dumper.is_some() {
            self.dump_note_list(list);
        }
        for c in &list.calls {
            if c.entry == Entry::SetPipeline as u16 || c.entry == Entry::ListReset as u16 {
                let a = list.args(c);
                let id = if c.entry == Entry::SetPipeline as u16 { frame::rd::u64_at(a, 0) } else { frame::rd::u64_at(a, 8) };
                if id != 0 {
                    self.pipeline(id);
                }
            }
        }
        for (_, r) in &list.targets {
            let depth = r.tag == frame::views::DSV_TAG;
            let key = (r.resource, r.desc, depth);
            if !self.t.targets.contains_key(&key) {
                if let Some(t) = self.make_target(r.resource, &r.desc, depth) {
                    self.t.targets.insert(key, t);
                }
            }
            if let (Some(d), Some(t), Some(img)) = (self.dumper.as_mut(), self.t.targets.get(&key), self.images.get(r.resource)) {
                d.note(crate::dump::Shot { image: t.image, format: img.format, extent: t.extent, mip: t.range.base_mip_level, layer: t.range.base_array_layer, depth: t.depth, resource: r.resource, title: 0, copies_in: 0, fills: 0 });
            }
        }
    }

    /// Plans the RT builds and copies of the list at position `pos` (front thread, list order:
    /// the identity map moves as the title's calls do).
    fn plan_rt(&mut self, pos: u32, list_id: u64, list: &crate::stream::ListRec, range: std::ops::Range<usize>, sent: u64) {
        // (RT taken out of `self` while it plans: its allocations ask the reclaimer, `Renderer::room`.)
        let Some(mut rt) = self.rt.take() else { return };
        let g = self.g.clone();
        let bias = g.mem.device_bias();
        let mut ordinal = 0u32;
        for (k, c) in list.calls.iter().enumerate() {
            if c.entry != Entry::HwRtBuild as u16 && c.entry != Entry::HwRtCopy as u16 {
                continue;
            }
            // Ordinals count from the list's start (the builder's do); only the part's are planned.
            if !range.contains(&k) {
                ordinal += 1;
                continue;
            }
            let position = self.position;
            let mut room = |k, n| self.room(k, n);
            let mut sp = crate::rt::Space { g: &g, room: &mut room };
            let rec = match decode::decode_call(c.entry, list_id, list.args(c)) {
                Ok(r) => match r.call {
                    Call::HwRtBuild(bytes) => match frame::hwrt::parse_builds(bytes) {
                        Ok(builds) => rt.plan_build(&mut sp, &builds, bias, position, sent),
                        Err(e) => {
                            rt.stats.builds_failed += 1;
                            rt.first_error.get_or_insert(format!("build record: {e}"));
                            crate::rt::RtRecord::default()
                        }
                    },
                    Call::HwRtCopy { dest, src, mode } => rt.plan_copy(&mut sp, dest, src, mode, position),
                    _ => crate::rt::RtRecord::default(),
                },
                Err(_) => crate::rt::RtRecord::default(),
            };
            self.t.rt.insert((pos, ordinal), rec);
            ordinal += 1;
        }
        self.rt = Some(rt);
    }

    /// Whether `[a, a + n)` overlaps a live texture's title memory other than `id`'s.
    fn overlaps(&self, a: u64, n: u64, id: u64) -> bool {
        self.texture_spans.range(..a + n).next_back().is_some_and(|(_, &(end, other))| end > a && other != id)
    }


    /// Builds and submits `parts` (list, recording, calls) as one submission.
    /// Submits `parts` (list, recording, calls) in order as one submission; `sent[i]`: the
    /// position of the title's stream part `i` was sent at (its Execute).
    /// `ordered[i]`: part `i` starts behind everything submitted before it (the first run of a
    /// queue after a fence Wait, `sched::Run::ordered`).
    fn submit_parts(&mut self, parts: &[(u64, &crate::stream::ListRec, std::ops::Range<usize>)], sent: &[u64], ordered: &[bool]) {
        let t0 = std::time::Instant::now();
        self.submit_parts_inner(parts, sent, ordered);
        // Read textures the submission may have written go back into title memory (back.rs).
        let t_back = std::time::Instant::now();
        self.write_back_ahead();
        self.counts.back_us += t_back.elapsed().as_micros() as u64;
        self.counts.submit_us += t0.elapsed().as_micros() as u64;
        // SAFETY: a timeline query on a live semaphore.
        let done = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        self.counts.gpu_behind_last = self.serial.saturating_sub(done);
        self.counts.gpu_behind_max = self.counts.gpu_behind_max.max(self.counts.gpu_behind_last);
    }

    fn submit_parts_inner(&mut self, parts: &[(u64, &crate::stream::ListRec, std::ops::Range<usize>)], sent: &[u64], ordered: &[bool]) {
        let t_setup = std::time::Instant::now();
        let us = |t: std::time::Instant| t.elapsed().as_micros() as u64;
        self.take_made();
        let t = std::time::Instant::now();
        // The textures made when views named them since the last Execute; then those the
        // lists' copies name (renderer/copies.rs).
        self.adopt_named();
        for (_, r, _) in parts {
            self.ensure_copied(r);
        }
        self.counts.setup_copies_us += us(t);
        let t = std::time::Instant::now();
        // A load burst's first fills in submissions of their own (renderer/copies.rs).
        self.fill_ahead();
        self.counts.setup_fill_us += us(t);
        let value = self.serial + 1;
        // umem's reader contract (binds.rs `reader_reserve`): everything recorded from here signals
        // at most `value`; title memory dying meanwhile keeps its pages until the timeline passed
        // it. Reserved once at start only, umem unbound pages this submission still read (the
        // device losses of xr10-xr24; GPU-AV, which waits for each submission, hid them in xr25).
        self.g.mem.reader_reserve(value);
        // SAFETY: a timeline query on a live semaphore.
        let done_now = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        let t = std::time::Instant::now();
        if let Some(r) = self.rt.as_mut() {
            r.round(&self.g, value, done_now);
        }
        self.counts.setup_rt_us += us(t);
        self.t.rt.clear();
        for (pos, (l, r, range)) in parts.iter().enumerate() {
            let t = std::time::Instant::now();
            self.prepare(r);
            if self.dumper.as_ref().is_some_and(|d| d.due()) || self.pixprobe.active() {
                self.trace_draws(pos as u32, *l, r, range.clone());
            }
            self.watch_ranges_list(*l, r);
            self.counts.setup_prepare_us += us(t);
            let t = std::time::Instant::now();
            self.plan_rt(pos as u32, *l, r, range.clone(), sent.get(pos).copied().unwrap_or(u64::MAX));
            self.counts.setup_rt_us += us(t);
        }
        let recs: Vec<&crate::stream::ListRec> = parts.iter().map(|p| p.1).collect();
        self.wait_pipelines(&recs);
        self.sync_samplers();
        // Setup: the empty top level once, the top levels forgotten pointed at it; new images to
        // GENERAL, then their fills.
        let mut setup = self.tapes.take();
        let t = std::time::Instant::now();
        // (RT taken out of `self` while it plans: its allocations ask the reclaimer, `Renderer::room`.)
        if let Some(mut rt) = self.rt.take() {
            let g = self.g.clone();
            let mut room = |k, n| self.room(k, n);
            let mut sp = crate::rt::Space { g: &g, room: &mut room };
            let mut rec = match rt.start(&mut sp) {
                Some(Ok(r)) => r,
                Some(Err(e)) => {
                    rt.first_error.get_or_insert(e);
                    crate::rt::RtRecord::default()
                }
                None => crate::rt::RtRecord::default(),
            };
            // Entries of top levels forgotten, then the front's own compactions, before any list.
            rec.table.append(&mut rt.pending_table);
            let own = rt.maintenance(&mut sp);
            rec.compactions.extend(own.compactions);
            if !rec.is_empty() {
                setup.rt.push(rec);
                setup.op(crate::tape::Op::Rt(0));
            }
            self.rt = Some(rt);
        }
        self.counts.setup_rt_us += us(t);
        let t = std::time::Instant::now();
        // The copies made since the last Execute: registered and guarded before their fills.
        self.retry_put_off();
        self.settle_copies();
        self.counts.setup_copies_us += us(t);
        let t = std::time::Instant::now();
        self.fill_fresh(&mut setup, value, u64::MAX);
        // Copies whose title memory changed since they were filled.
        self.reach();
        for id in std::mem::take(&mut self.refill) {
            if let Some(i) = self.images.get(id) {
                { let t_fill = std::time::Instant::now(); if self.fills.refill_owed(&self.g, &mut setup, id, i, value) == crate::fill::Filled::Later { self.refill.push(id); } self.counts.fill_us += t_fill.elapsed().as_micros() as u64; }
            } else { self.fills.forget(id); }
            self.print_fill(id);
            if xuma_debug::on(xuma_debug::Cat::Fill) {
                xuma_debug::record(xuma_debug::Cat::Fill, "refill", id, value, 0);
            }
        }
        self.fills.flush(&mut setup);
        self.counts.setup_fill_us += us(t);
        // The lists built and recorded on the workers (the front works too), in parallel.
        let refs: Vec<(u64, &crate::stream::ListRec, std::ops::Range<usize>)> = parts.to_vec();
        let n = refs.len();
        let tapes: Vec<Tape> = (0..n).map(|_| self.tapes.take()).collect();
        // SAFETY: a timeline query on a live semaphore.
        let done = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        // SAFETY: the tables and the recordings are not changed before `run` returns.
        let job = Arc::new(unsafe { crate::parallel::ListJob::new(self.g.clone(), self.mesh.clone(), self.rt.as_ref().map(crate::rt::Rt::ctx), self.crumbs.clone(), self.heap.bindings(), &self.t, refs, sent.to_vec(), tapes, value, done) }.with_probe(self.probe_cfg()).with_ordered(ordered.to_vec()));
        self.counts.setup_us += t_setup.elapsed().as_micros() as u64;
        let t_rec = std::time::Instant::now();
        let built = match self.workers.run(job, n, &mut self.front_worker) {
            Ok(b) => b,
            Err(crate::workers::Panicked(ix)) => {
                self.counts.lists_failed += ix.len() as u64;
                Vec::new()
            }
        };
        let mut cbs = Vec::with_capacity(built.len());
        let mut ex = crate::front::ListStats::default();
        for mut b in built {
            self.probe_take(&mut b.probe_sites, value);
            ex.add(&b.stats);
            self.counts.lists += 1;
            self.counts.calls_undecoded += b.undecoded;
            self.list_stats.add(&b.stats);
            self.stamps.extend_from_slice(&b.stamps);
            if self.first_indirect_error.is_none() {
                self.first_indirect_error = b.indirect_error;
            }
            // The renderer's own writes into title memory, at this Execute's position: the copies
            // made from those bytes are filled again before later work (C8.7).
            self.coherence_list(&b.writes);
            if !b.gpu_writes.is_empty() {
                umem::derived::wrote_all_at(&b.gpu_writes, self.position, umem::derived::Writer::Gpu);
                self.counts.gpu_writes += b.gpu_writes.len() as u64;
            }
            self.title_stores_told(b.title_stores, &b.store_records, &b.store_counts);
            if b.cb != vk::CommandBuffer::null() {
                cbs.push(b.cb);
            }
            self.tapes.give(b.tape);
        }
        // What this submission holds, said if the device is lost while it is in flight.
        let rt_builds: usize = self.t.rt.values().map(|r| r.builds.len()).sum();
        let rt_compactions: usize = self.t.rt.values().map(|r| r.compactions.len()).sum();
        let (mut geoms, mut aabbs, mut max_prims, mut max_inst) = (0usize, 0usize, 0u32, 0u32);
        for r in self.t.rt.values() {
            for b in &r.builds {
                for (g, &n) in b.geoms.iter().zip(&b.counts) {
                    match g {
                        crate::rt::Geom::Instances { .. } => max_inst = max_inst.max(n),
                        crate::rt::Geom::Aabbs { .. } => {
                            aabbs += 1;
                            max_prims = max_prims.max(n);
                        }
                        crate::rt::Geom::Triangles { .. } => max_prims = max_prims.max(n),
                    }
                    geoms += 1;
                }
            }
        }
        let summary = format!(
            "{} lists, {} draws, {} dispatches, {} indirect ({} generated), {} copies, {} fills in setup, rt {} builds {} compactions ({} geometries, {} AABB, max {} primitives, max {} instances)",
            parts.len(), ex.draws, ex.dispatches, ex.indirect, ex.generated, ex.copies, setup.ops.iter().filter(|o| matches!(o, crate::tape::Op::CopyToImage { .. } | crate::tape::Op::Dispatch { .. })).count(), rt_builds, rt_compactions, geoms, aabbs, max_prims, max_inst
        );
        self.counts.record_us += t_rec.elapsed().as_micros() as u64;
        let t_q = std::time::Instant::now();
        self.submit(setup, cbs, value, summary);
        self.counts.queue_us += t_q.elapsed().as_micros() as u64;
    }

    /// The device was lost: said once, with the GPU's own fault report and what the submissions in
    /// flight held (the fault is in one of them).
    fn lost(&mut self, at: &str) {
        if self.device_lost {
            return;
        }
        self.device_lost = true;
        // SAFETY: a timeline query on a live semaphore handle (it fails on a lost device).
        let done = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) };
        eprintln!("xuma-render: DEVICE LOST at {at}; completed {done:?}, submitted {}", self.serial);
        xuma_debug::violation("device lost", &format!("at {at}; completed {done:?}, submitted {}", self.serial));
        if let Some(d) = xuma_debug::dir() {
            if let Ok(p) = xuma_debug::dump_ring(&d, "device-lost") {
                eprintln!("xuma-render: diagnostics ring written to {}", p.display());
            }
        }
        eprintln!("xuma-render: {}", self.g.mem.fault_report());
        if self.crumbs.is_some() {
            // SAFETY: host-coherent words the GPU wrote; read as they are.
            let w = unsafe { std::slice::from_raw_parts(self.crumb_buffer.ptr.cast::<u32>(), 4) };
            eprintln!("xuma-render: breadcrumbs: last started {} ({:#x}), last finished {} ({:#x})", crate::crumbs::describe(w[0]), w[0], crate::crumbs::describe(w[1]), w[1]);
            let shaders = |s: &crate::crumbs::Step| {
                use ash::vk::Handle;
                if s.what == "generated: rewrite pass" {
                    return format!("first size {}", self.indirect_report.size_of(s.args[1] as u32));
                }
                let p = s.pipeline;
                if p == 0 {
                    return String::new();
                }
                let id = self.t.entries.iter().find(|(_, e)| e.pipeline.as_raw() == p).map(|(id, _)| *id);
                let names = id.and_then(|id| self.sources.get(&id)).map(|s| s.shaders.iter().map(|(st, h)| format!("{st}:{h}")).collect::<Vec<_>>().join(" "));
                names.unwrap_or_else(|| format!("pipeline {p:#x} (the renderer's own)"))
            };
            if let Some(c) = &self.crumbs {
                for l in c.steps.report(w[2], w[3], shaders) {
                    eprintln!("xuma-render: breadcrumbs: {l}");
                }
            }
        }
        for (v, s) in &self.flight {
            eprintln!("xuma-render: in flight {v}: {s}");
        }
    }

    fn submit(&mut self, setup: Tape, lists: Vec<vk::CommandBuffer>, value: u64, summary: String) {
        // SAFETY: the setup command buffer recorded on this thread from a tape whose handles are
        // alive until it completes; the lists' command buffers were recorded by the workers.
        unsafe {
            let cb = match self.g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)) {
                Ok(v) => v[0],
                Err(_) => return,
            };
            let _ = self.g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT));
            // The submission's start timestamp (the frame record, off without `VKB_LAT`).
            self.frame_rec_begin(cb, value);
            self.g.db.cmd_bind_descriptor_buffers(cb, &self.heap.bindings());
            let rt = self.rt.as_ref().map(crate::rt::Rt::ctx);
            let crumbs = self.crumbs.as_ref().map(|c| (c, crate::crumbs::base(value, 0xFF)));
            if let Some((c, b)) = crumbs {
                c.mark(cb, b, crate::crumbs::phase::SETUP, false);
            }
            setup.record(&self.g.dev, &self.g.db, &self.mesh, None, rt.as_ref(), crumbs, cb, &mut self.scratch);
            if let Some((c, b)) = crumbs {
                c.mark(cb, b, crate::crumbs::phase::SETUP, true);
            }
            let _ = self.g.dev.end_command_buffer(cb);
            let w = self.g.mem.submit_wait(Some((self.timeline, value)));
            let (ws, wv) = match w {
                Some((s, v)) => (vec![s], vec![v]),
                None => (vec![], vec![]),
            };
            let st = vec![vk::PipelineStageFlags::ALL_COMMANDS; ws.len()];
            let sig = [self.timeline];
            let sv = [value];
            let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
            let mut cbs = Vec::with_capacity(lists.len() + 2);
            cbs.push(cb);
            cbs.extend_from_slice(&lists);
            // The submission's end timestamp (the frame record, off without `VKB_LAT`).
            let stamp_end = self.frame_rec_end();
            cbs.extend(stamp_end);
            let si = vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&st).signal_semaphores(&sig).push_next(&mut tsi);
            let r = self.g.dev.queue_submit(self.queue, &[si], vk::Fence::null());
            // C0's in-flight book: the title pages the lists named go with this submission
            // until the timeline passed `value` (and are checked against what the title did
            // since it sent them: umem inflight.rs).
            umem::inflight::seal(value);
            if r == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.lost("submit");
            }
            // `XUMA_SERIAL_SUBMIT=1` (debug, device-loss investigation): each submission completes
            // before the front goes on (what GPU-AV does, which hid the losses in xr25).
            if r.is_ok() && std::env::var("XUMA_SERIAL_SUBMIT").is_ok_and(|v| v == "1") {
                let _ = self.g.dev.queue_wait_idle(self.queue);
            }
            if r.is_ok() {
                self.flight.push_back((value, summary));
                if self.flight.len() > 64 {
                    self.flight.pop_front();
                }
                self.serial = value;
                self.submitted_now(value);
                self.counts.submits += 1;
                if !self.stamps.is_empty() {
                    let stamps = std::mem::take(&mut self.stamps);
                    if let Some(f) = self.on_stamps.as_mut() {
                        f(value, stamps);
                    }
                }
                self.in_flight.push_back((value, cb));
                if let Some(e) = stamp_end {
                    self.in_flight.push_back((value, e));
                }
                if let Some(f) = self.on_submit.as_mut() {
                    f(value);
                }
            }
        }
        self.tapes.give(setup);
        self.retire();
    }

    /// The title's present: its first resource's image blitted to the window, after the frame.
    fn present(&mut self, resources: &[u64]) {
        let noted_rect = self.review.present_take();
        self.debug_at_present();
        self.frame_rec_at_present();
        self.placed_census();
        self.placed_pressure();
        self.keep_room();
        if self.dumper.as_ref().is_some_and(|d| d.due()) {
            self.audit_textures();
            self.dump_pick_textures();
        }
        let Some(img) = resources.first().and_then(|&r| self.images.get(r)) else {
            self.presenter.stats.no_image += 1;
            return;
        };
        let (src, extent) = (img.image, vk::Extent2D { width: img.extent.width, height: img.extent.height });
        // The part of the image the title shows (its source rectangle, kept inside the image).
        let shown_rect = self.review.present_rect(noted_rect, extent);
        let aspect = if img.depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        // A capture (xuma-debug): its copies go into this Present's command buffer; a worker
        // finishes it once the GPU reached the Present's timeline value.
        let capture_shot = crate::dump::Shot { image: src, format: img.format, extent, mip: 0, layer: 0, depth: img.depth, resource: resources[0], title: 0, copies_in: 0, fills: 0 };
        let capturing = match self.dumper.as_mut() {
            Some(d) if d.due() => {
                if !d.has_worker() {
                    d.start_worker(self.g.clone(), self.timeline);
                }
                true
            }
            Some(d) => {
                d.frame.clear();
                false
            }
            None => false,
        };
        let mut pending = None;
        let value = self.serial + 1;
        self.g.mem.reader_reserve(value);
        // SAFETY: one command buffer recorded and submitted on this thread.
        unsafe {
            let Ok(cbs) = self.g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)) else { return };
            let cb = cbs[0];
            let _ = self.g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT));
            if capturing {
                pending = self.dumper.as_mut().map(|d| d.record(&self.g, cb, Some(capture_shot)));
            }
            let probing = self.probe.is_some() && self.presents % 60 == 0;
            if let (true, Some(pb)) = (probing, self.probe.as_ref()) {
                // Five 4x4 blocks: the centre and the four quarter points.
                let (w, h) = (extent.width, extent.height);
                let at = [(w / 2, h / 2), (w / 4, h / 4), (3 * w / 4, h / 4), (w / 4, 3 * h / 4), (3 * w / 4, 3 * h / 4)];
                let regions: Vec<vk::BufferImageCopy> = at
                    .iter()
                    .enumerate()
                    .map(|(k, &(x, y))| vk::BufferImageCopy {
                        buffer_offset: k as u64 * 256,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                        image_offset: vk::Offset3D { x: x.min(w.saturating_sub(4)) as i32, y: y.min(h.saturating_sub(4)) as i32, z: 0 },
                        image_extent: vk::Extent3D { width: 4.min(w), height: 4.min(h), depth: 1 },
                    })
                    .collect();
                let b = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::COPY).dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
                self.g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&b)));
                self.g.dev.cmd_copy_image_to_buffer(cb, src, vk::ImageLayout::GENERAL, pb.buf, &regions);
            }
            let shown = self.presenter.record(&self.g, cb, src, shown_rect, aspect);
            let _ = self.g.dev.end_command_buffer(cb);
            let mut waits = vec![];
            let mut wvals = vec![];
            let mut signals = vec![self.timeline];
            let mut svals = vec![value];
            if let Some(s) = &shown {
                waits.push(s.acquire);
                wvals.push(0);
                signals.push(s.done);
                svals.push(0);
            }
            let st = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
            let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wvals).signal_semaphore_values(&svals);
            let cbs = [cb];
            let si = vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&waits).wait_dst_stage_mask(&st).signal_semaphores(&signals).push_next(&mut tsi);
            if self.g.dev.queue_submit(self.queue, &[si], vk::Fence::null()).is_ok() {
                self.serial = value;
                self.submitted_now(value);
                self.in_flight.push_back((value, cb));
                self.presents += 1;
                self.frame_ends.push_back((self.presents, value));
                if let Some(s) = &shown {
                    self.presenter.finish(self.queue, s);
                }
                if let (true, Some(pb)) = (probing, self.probe.as_ref()) {
                    let sem = [self.timeline];
                    let vals = [value];
                    let _ = self.g.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sem).values(&vals), 2_000_000_000);
                    let bytes = std::slice::from_raw_parts(pb.ptr, 5 * 256);
                    let px: Vec<String> = (0..5).map(|k| bytes[k * 256..k * 256 + 8].iter().map(|b| format!("{b:02x}")).collect::<String>()).collect();
                    let id = resources.first().copied().unwrap_or(0);
                    let fmt = self.images.get(id).map(|i| i.format);
                    self.probe_line = Some(format!("xuma-render probe: present {} image {id:#x} {}x{} {:?} of {} resources; first texels at centre and quarters: {}", self.presents, extent.width, extent.height, fmt, resources.len(), px.join(" ")));
                }
                if let Some(f) = self.on_submit.as_mut() {
                    f(value);
                }
            }
        }
        if let (Some(p), Some(d)) = (pending, self.dumper.as_mut()) {
            d.submitted(&self.g, p, (self.serial == value).then_some(value));
        }
        self.retire();
    }

    /// Frees what the GPU is done with.
    fn retire(&mut self) {
        // SAFETY: a timeline query on a live semaphore.
        let done = match unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) } {
            Ok(d) => d,
            Err(e) => {
                if e == vk::Result::ERROR_DEVICE_LOST {
                    self.lost("timeline query");
                }
                0
            }
        };
        while self.flight.front().is_some_and(|f| f.0 <= done) {
            self.flight.pop_front();
        }

        while let Some(&(v, cb)) = self.in_flight.front() {
            if v > done {
                break;
            }
            // SAFETY: the command buffer completed.
            unsafe { self.g.dev.free_command_buffers(self.pool, &[cb]) };
            self.in_flight.pop_front();
        }
        // umem's books follow the timeline: what the GPU finished is let go there too.
        umem::inflight::retire(done);
        umem::texpath::completed(done);
        umem::budget::retire(self.g.dev.handle(), done);
        while self.frame_ends.front().is_some_and(|&(_, v)| v <= done) {
            if let Some((f, _)) = self.frame_ends.pop_front() {
                umem::set_gpu_done_frame(f);
            }
        }
        let dev = &self.g.dev;
        // SAFETY: the GPU completed the last submission that could bind it.
        self.dead_pipelines.drain(done, |p| unsafe { dev.destroy_pipeline(p, None) });
        // The inline slots the GPU is done with read null before the images they showed are
        // destroyed (docs/xuma/resource-lifetime.md).
        let mut w = EntryWriter { gpu: &self.g, heap: &self.heap, res: &self.t.res, images: &mut self.images, bias: self.g.mem.device_bias(), align: 4, stats: &mut self.entry_stats };
        self.views.sweep(done.saturating_sub(64), done, &mut w);
        self.placed_completed(done);
        self.images.set_submitted(self.serial);
        self.images.completed(&self.g, done);
        { let s = self.images.take_unshown_inline(); self.views.forget_slots(&s, self.serial); }
        self.entries_lost();
        self.fills.completed(&self.g, done);
    }

    /// The view-table entries whose image ended while the title kept them (their slots read null
    /// since): each is made again from what the view table says of it now (its texture made
    /// again under the same id: the title side sends no event for a view it already has), or
    /// waits for that resource.
    fn entries_lost(&mut self) {
        let slots = self.images.take_unshown();
        for slot in slots {
            let i = slot - VIEWS_AT;
            self.views.entry_lost(i);
            let mut w = EntryWriter { gpu: &self.g, heap: &self.heap, res: &self.t.res, images: &mut self.images, bias: self.g.mem.device_bias(), align: 4, stats: &mut self.entry_stats };
            self.views.retry(i, &self.table, &mut w);
            if self.views.is_pending(i) {
                if let Some((View::Shader { resource, .. } | View::Unordered { resource, .. }, _)) = self.table.entries.get(i as usize) {
                    self.waiting_for.entry(*resource).or_default().push(i);
                }
            }
        }
    }

    /// Every operation the core did not run as the title asked, by kind. No visual or performance
    /// result counts while any is above zero.
    pub fn ignored(&self) -> Vec<(&'static str, u64)> {
        let (c, e, i, f, l) = (&self.counts, &self.entry_stats, &self.images.stats, &self.fills.stats, &self.list_stats);
        vec![
            ("lists_unknown", c.lists_unknown),
            ("lists_failed", c.lists_failed),
            ("creates_failed", c.creates_failed),
            ("pipelines_failed", c.pipelines_failed),
            ("pipelines_untranslated", c.pipelines_untranslated),
            ("pipelines_with_unserved_host_words", c.pipelines_unserved_words),
            ("images_failed", c.images_failed),
            ("calls_undecoded", c.calls_undecoded),
            ("calls_pending", c.calls_pending),
            ("rect_stages_missing", c.rect_stages_missing),
            ("views_unaligned_null", e.unaligned_null),
            ("views_format_null", e.format_null),
            // View-table entries whose view is not made now (their resource is missing or its
            // image failed): a state. The attempts (`textures_pending`, `resource_missing` in the
            // entry counters) also count views made later, and sampler entries are served by the
            // sampler heap's sync (`sampler_entries` counts every one of them): as sums in
            // this list they could never return to zero.
            ("view_entries_waiting_now", self.views.pending_entries().count() as u64),
            ("images_refused_format", i.refused_format),
            ("images_refused_view", i.refused_view),
            ("images_min_lod_ignored", i.min_lod_ignored),
            ("fills_no_contents", f.no_contents - self.fills.unfilled_by_design()),
            ("fills_runs_failed", f.runs_failed),
            ("fills_depth_skipped", f.depth_skipped),
            ("draws_unknown_target", l.unknown_target),
            ("target_slots_no_record", l.target_no_record),
            ("draws_graphics_pending", l.graphics_pending),
            ("ops_unknown_pipeline", l.unknown_pipeline),
            ("ops_unknown_buffer", l.unknown_buffer),
            ("list_calls_pending", l.other_pending),
            ("value_waits_unreadable", self.sched.census.unreadable),
            ("value_waits_given_up", self.sched.census.given_up),
            // C0: pages of sent work the title changed before the work was recorded (rule 32).
            ("pages_changed_under_sent_work", umem::inflight::stats().changed),
            ("indirect_refused", l.indirect_refused),
            ("indirect_failed", l.indirect_failed),
            ("indirect_run_empty", u64::from(self.indirect_report.refused().0)),
            ("rt_builds_pending", l.rt_builds_pending),
            ("rt_copies_pending", l.rt_copies_pending),
            ("rt_builds_failed", self.rt.as_ref().map_or(0, |r| r.stats.builds_failed)),
            ("rt_copies_refused", self.rt.as_ref().map_or(0, |r| r.stats.copies_refused)),
            ("rt_geometries_refused", self.rt.as_ref().map_or(0, |r| r.stats.geometries_refused)),
            ("rt_table_full", self.rt.as_ref().map_or(0, |r| r.stats.table_full)),
            ("rt_instances_unresolved", self.rt.as_ref().map_or(0, |r| r.stats.instances_unresolved)),
            ("draws_unknown_topology", l.topology_unknown),
            ("events_unknown_kind", self.intake.stats.unknown_kinds),
            ("events_malformed", self.intake.stats.malformed),
            ("cpu_syncs_without_write_back", self.review.syncs_answered),
            ("cpu_syncs_malformed", self.review.syncs_malformed),
            ("presents_with_planes_not_shown", self.review.presents_more_planes),
            ("presents_in_a_colour_space_not_converted", self.review.presents_other_colour_space),
            ("sampler_slots_unresolved_now", self.review.samplers_unresolved_now()),
            ("samplers_failed", self.review.samplers_failed),
            ("sampler_heaps_beyond_the_one_mirrored", self.review.sampler_heaps_concurrent),
            ("placed_views_not_made", self.placed.stats.not_made),
            ("placed_table_full", self.placed.stats.table_full),
            ("written_textures_not_written_back", self.back.stats.not_written_back),
            ("placed_alias_views_not_made", self.aliases.stats.not_made),
        ]
    }

    fn report_counts(&self) -> String {
        let mut s = format!(
            "xuma-render: {:?}; entries {:?}; images {:?}; fills {:?}; intake {:?}; lists {:?}; present {:?}; rt {:?} (first error: {}; unresolved: {})",
            self.counts, self.entry_stats, self.images.stats, self.fills.stats, self.intake.stats, self.list_stats, self.presenter.stats,
            self.rt.as_ref().map(|r| r.stats), self.rt.as_ref().and_then(|r| r.first_error.as_deref()).unwrap_or("none"),
            self.rt.as_ref().map(|r| r.unresolved_sample()).unwrap_or_default()
        );
        // `XUMA_VK_VALIDATION` (umem validation.rs): the layer's messages so far.
        if let Some(v) = umem::validation::summary() {
            s.push_str("; ");
            s.push_str(&v);
        }
        s
    }
}

impl Catalog for Tables {
    fn pipeline(&self, id: u64) -> Option<&PipelineEntry> {
        self.entries.get(&id)
    }
    fn view_heap_start(&self, id: u64) -> Option<u64> {
        self.view_heaps.get(&id).copied()
    }
    fn buffer(&self, id: u64) -> Option<BufferRes> {
        self.res.buffer(id)
    }
    fn locate(&self, address: u64, len: u64) -> Option<(vk::Buffer, u64)> {
        let l = self.mem.locate_span(address as usize, len)?;
        // One buffer must hold all of it: a range that reaches past a window border further
        // than the border's seam does is answered in the window, cut at its end (umem
        // `locate_span`), and bound whole would read and write past the buffer.
        if !holds(l.remaining, len) {
            LOCATE_PAST_BUFFER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            umem::loud::fail("xuma-render: a title range past what one window buffer reaches (refused, not bound)", || format!("{address:#x}+{len:#x}: {:#x} bytes in its buffer", l.remaining));
            return None;
        }
        // C0's in-flight book: the title pages the list being recorded on this thread names
        // (its buffers, labels, copies, timestamps), with the position its Execute was sent at.
        umem::inflight::note_here(address, len.max(1));
        Some((l.buffer, l.offset))
    }
    fn push_ctx(&self) -> PushCtx {
        PushCtx { bias: self.mem.device_bias(), zero: self.zero, tables: self.tables, heap_start: 0, memory_base: 0, threads_x: 0 }
    }
    fn target(&self, resource: u64, desc: &[u32; 6], depth: bool) -> Option<TargetInfo> {
        self.targets.get(&(resource, *desc, depth)).copied()
    }
    fn image(&self, id: u64) -> Option<crate::front::ImageRef> {
        self.images.get(&id).copied()
    }
    fn signature(&self, id: u64) -> Option<&crate::front::Signature> {
        self.signatures.get(&id)
    }
    fn rt_record(&self, list: u32, ordinal: u32) -> Option<&crate::rt::RtRecord> {
        self.rt.get(&(list, ordinal))
    }
    fn twin(&self, id: u64) -> Option<&crate::twin::Twin> {
        self.twins.get(&id)
    }
}

/// Title ranges `locate` refused: past what one window buffer reaches (the review line).
pub(crate) static LOCATE_PAST_BUFFER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a located range's buffer holds all of its `len` bytes (`remaining`: what the buffer
/// holds from the range's start).
fn holds(remaining: u64, len: u64) -> bool {
    len <= remaining
}

/// A placed shape's row in the tables (the translator's `VIEW_SHAPES`): first element offset
/// (low, high), bytes, stride word; zeros for a shape that is no buffer view.
fn shape_row(shape: &frame::views::Shape) -> [u32; 4] {
    let (unordered, resource, rest) = shape;
    if resource[0] != crate::desc::DIM_BUFFER || rest[1] == crate::desc::DIM_STRUCTURE {
        return [0; 4];
    }
    let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let words: &[u32; 10] = rest[..10].try_into().expect("a shape has 14 view words");
    let r = crate::desc::buffer(!*unordered, words);
    let Some(access) = crate::desc::Access::of(rest[0], &r) else { return [0; 4] };
    let (off, len) = crate::desc::buffer_span(&r, &access, rsize);
    [off as u32, (off >> 32) as u32, len.min(u64::from(u32::MAX & !3)) as u32, access.stride_word(rest[0])]
}

/// The store's content address of a container: the first 16 bytes of its BLAKE3 hash, in hex.
fn hex16(code: &[u8]) -> String {
    let h = blake3::hash(code);
    h.as_bytes()[..16].iter().map(|b| format!("{b:02x}")).collect()
}

#[allow(dead_code)]
fn is_view(v: &View) -> bool {
    !matches!(v, View::Sampler(_) | View::ConsoleSampler(_))
}

#[cfg(test)]
mod locate_tests {
    /// A range is bound only where its one buffer holds all of it. Over a window border its
    /// seam holds it (`remaining` reaches the seam's end); a range past the seam is answered in
    /// the window, `remaining` cut at the window's end, and is refused (the study's case: more
    /// than 1 GiB past the border on each side).
    #[test]
    fn a_range_past_its_buffer_is_refused() {
        const GIB: u64 = 1 << 30;
        assert!(super::holds(0x1000, 0x1000), "exactly what the buffer holds");
        assert!(super::holds(GIB, 0x100), "inside its seam");
        assert!(!super::holds(GIB / 2, GIB + 0x10), "past the window's end: cut, refused");
        assert!(super::holds(0, 0), "nothing to hold");
    }
}
