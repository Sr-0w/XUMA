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

mod hold;
use hold::{Held, WaitCensus};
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
const INLINE_VIEWS: u32 = 1 << 16;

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
/// Called with a page-mapping copy's event sequence number when the render queue reaches it, every
/// earlier submission already queued (the map-order protocol: the remap happens there, and the
/// work built after it sees the new mapping). Returns once the remap is done.
pub type OnRemap = Box<dyn FnMut(u64) + Send>;

/// Counts of what the renderer did and left out (rule 5).
#[derive(Clone, Copy, Debug, Default)]
pub struct Counts {
    /// The front's time building and submitting (microseconds), and the most submissions the GPU
    /// was behind at a submission.
    pub submit_us: u64,
    pub gpu_behind_max: u64,
    pub gpu_behind_last: u64,
    pub executes: u64,
    pub lists: u64,
    pub lists_unknown: u64,
    pub lists_failed: u64,
    pub submits: u64,
    pub creates_failed: u64,
    pub pipelines_made: u64,
    pub pipelines_failed: u64,
    pub pipelines_untranslated: u64,
    pub images_failed: u64,
    pub calls_undecoded: u64,
    pub calls_pending: u64,
    pub remaps: u64,
    pub refills: u64,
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
    /// Textures whose title memory another live texture also covers, and buffers made over a
    /// texture's memory (the title writing a texture's bytes through another resource).
    pub textures_aliased: u64,
    /// Title memory ranges the renderer's copies wrote, told to the derived registry.
    pub gpu_writes: u64,
    pub buffers_over_textures: u64,
    pub pipeline_wait_us: u64,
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
}

pub struct Renderer {
    pub g: Arc<Gpu>,
    t: Tables,
    heap: Heap,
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
    translations: Option<rusqlite::Connection>,
    /// The zero buffer root views never set read (its address is `t.zero`), kept alive here.
    _zero: crate::gpu::Buffer,
    presenter: crate::present::Presenter,
    /// View-table entries waiting for the resource they name, by resource.
    waiting_for: FxMap<u64, Vec<u32>>,
    /// The first pipeline build error (the report).
    first_pipeline_error: Option<String>,
    first_indirect_error: Option<String>,
    pipelines_failed_ids: std::collections::HashSet<u64>,
    /// The `rect-gs` tool's build (its rectangle stages in the translations database are keyed by it).
    rect_tool: Option<String>,
    /// Diagnostics (`XUMA_RENDER_PROBE=1`): pixels of the presented image read back every 60 presents.
    probe: Option<crate::gpu::Buffer>,
    pub probe_line: Option<String>,
    queue: vk::Queue,
    pool: vk::CommandPool,
    timeline: vk::Semaphore,
    serial: u64,
    mesh: ash::ext::mesh_shader::Device,
    rt: Option<crate::rt::Rt>,
    crumbs: Option<crate::crumbs::Crumbs>,
    crumb_buffer: crate::gpu::Buffer,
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
    /// Images to fill again (their title memory changed) before the next lists.
    refill: Vec<u64>,
    /// Value waits at their Execute (diagnostic, wait census): met by a write earlier in the same
    /// submission, by a GPU write of an earlier one, by title memory now; not met; and the first
    /// unmet ones (queue, address, op, value, memory).
    waits: WaitCensus,
    /// Per queue: what is held behind a wait not met yet, in order, and the Execute count when
    /// it started holding.
    held: Vec<(u64, std::collections::VecDeque<Held>, u64)>,
    /// Each fence's value reached by the work placed so far (its start, Signals placed, CPU signals).
    fences: HashMap<u64, u64>,
    /// Render targets not made, by reason: count, first (resource, description).
    targets_missing: HashMap<&'static str, (u64, String)>,
    /// Frame dumps (`XUMA_DUMP_DIR`, dump.rs).
    dumper: Option<crate::dump::Dumper>,
    /// The fingerprint of each registered texture's title memory at its last fill (with dumps).
    fill_prints: FxMap<u64, u64>,
    /// With dumps: GPU copies into each texture and its fills from title memory.
    copies_in: FxMap<u64, u32>,
    fill_counts: FxMap<u64, u32>,
    audit: crate::audit::AuditStats,
    audit_first: Vec<String>,
    target_fail_first: Option<String>,
    /// The title's shader-visible sampler heap (start), its slots' words as last written into the
    /// host's sampler heap, and the samplers made, by description.
    sampler_heap: Option<u64>,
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
    /// The timestamps of the lists being submitted.
    stamps: Vec<(u64, u8, u32, u64)>,
}

impl Renderer {
    /// The renderer on umem's device; `translations`: the translator's database to read.
    pub fn new(mem: Arc<umem::Memory>, translations: Option<&std::path::Path>) -> Result<Renderer, String> {
        let g = Arc::new(Gpu::new(mem.clone()));
        let heap = Heap::new(&g)?;
        let lim = SamplerLimits { max_aniso: g.limits.max_sampler_anisotropy, max_bias: g.limits.max_sampler_lod_bias, custom_border: true };
        let pipes = Pipelines::new(&g.dev, heap.sets, lim)?;
        let fills = Fills::new(&g)?;
        // Pipeline builds: the cores the workers leave. A draw never waits for its pipeline in a
        // later Execute: the Execute that needs it waits here (`wait_pipelines`).
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(2);
        let compiler = crate::compile::Compiler::new(g.dev.clone(), threads).map_err(|e| format!("compile threads: {e}"))?;
        let zero = g.buffer(umem::budget::Account::Other("xuma zero"), 1 << 16, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER, crate::gpu::Place::Upload)?;
        // SAFETY: the mapped zero buffer is not read by the GPU yet.
        unsafe { std::ptr::write_bytes(zero.ptr, 0, zero.size as usize) };
        let translations = translations.and_then(|p| rusqlite::Connection::open_with_flags(p, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).ok());
        let inline_base = RAW_TWIN - 1 - crate::heap::NULL_RUN - INLINE_VIEWS;
        let views = ViewCache::new(VIEWS_AT, inline_base - VIEWS_AT, inline_base, INLINE_VIEWS);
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
        let ctxs = (0..n).map(|_| crate::parallel::Worker::new(&g)).collect::<Result<Vec<_>, _>>()?;
        let workers = crate::workers::Pool::new(ctxs, "xuma-list").map_err(|e| format!("workers: {e}"))?;
        let front_worker = crate::parallel::Worker::new(&g)?;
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
        };
        // Hardware RT: the top-level table at set 0 binding 7 (entry 0 the empty top level).
        let rt = crate::rt::Rt::new(&g, &heap)?;
        let crumb_buffer = g.buffer(umem::budget::Account::Other("xuma breadcrumbs"), 256, vk::BufferUsageFlags::TRANSFER_DST, crate::gpu::Place::Upload)?;
        let crumbs = crate::crumbs::Crumbs::new(&g.instance, &g.dev, crumb_buffer.buf);
        if let Some(r) = rt.as_ref() {
            heap.rtas_table(&g, r.table_buffer.addr, r.table_buffer.size);
        }
        Ok(Renderer {
            g,
            t,
            heap,
            table: ViewTable::default(),
            views,
            images: Images::default(),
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
            rect_tool: None,
            waiting_for: FxMap::default(),
            first_pipeline_error: None,
            first_indirect_error: None,
            pipelines_failed_ids: std::collections::HashSet::new(),
            _zero: zero,
            queue,
            pool,
            timeline,
            serial: 0,
            mesh,
            rt,
            crumbs,
            crumb_buffer,
            texture_spans: std::collections::BTreeMap::new(),
            span_of: FxMap::default(),
            flight: std::collections::VecDeque::new(),
            device_lost: false,
            in_flight: std::collections::VecDeque::new(),
            entry_stats: EntryStats::default(),
            derived: FxMap::default(),
            derived_of: FxMap::default(),
            refill: Vec::new(),
            waits: WaitCensus::default(),
            held: Vec::new(),
            fences: HashMap::new(),
            targets_missing: HashMap::new(),
            dumper: crate::dump::Dumper::from_env(),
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
            stamps: Vec::new(),
        })
    }

    /// The translator's folder: the `rect-gs` tool beside `translate-dir` keys the rectangle stages.
    pub fn set_translate_dir(&mut self, translate_dir: &std::path::Path) {
        let p = translate_dir.with_file_name(format!("rect-gs{}", std::env::consts::EXE_SUFFIX));
        self.rect_tool = std::fs::read(p).ok().map(|b| blake3::hash(&b).to_hex()[..16].to_owned());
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
            Item::Create { seq, .. } | Item::Gone { seq, .. } | Item::Call { seq, .. } | Item::Execute { seq, .. } | Item::Written { seq, .. } => *seq,
        };
        match item {
            Item::Create { entry, this, made, addresses, args, .. } => self.create(entry, this, made, addresses, args),
            Item::Gone { id, .. } => self.gone(id),
            Item::Call { entry, this, args, seq } => self.call(entry, this, args, seq),
            Item::Execute { queue, lists, .. } => self.execute(intake, queue, lists),
            Item::Written { ranges, seq } => {
                // The title's stores into guarded memory, told to the derived registry at their
                // position (C8): the copies over them are filled again before later work.
                let r: Vec<(u64, u64)> = ranges
                    .chunks_exact(16)
                    .map(|c| (frame::rd::u64_at(c, 0) & ((1 << 48) - 1), frame::rd::u64_at(c, 8)))
                    .collect();
                umem::derived::wrote_all_at(&r, seq, umem::derived::Writer::TitlePage);
                self.counts.written += r.len() as u64;
                if !self.held.is_empty() {
                    self.release();
                }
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
                    }
                    // A shader-visible sampler heap (flag 1): the shaders index its slots.
                    if kind == 1 && frame::rd::u32_at(d, 8) & 1 != 0 {
                        self.sampler_heap = Some(start);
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
                self.fences.insert(made, initial);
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
                self.t.entries.remove(&made);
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
        if let (Some(a), Some(n)) = (address, info.tiled_bytes) {
            if self.overlaps(a, n.max(1), id) {
                self.counts.textures_aliased += 1;
            }
            self.texture_spans.insert(a, (a + n.max(1), id));
            self.span_of.insert(id, a);
        }
        let format = info.format;
        // A texture the GPU does not write takes its contents from title memory: registered with
        // the derived registry, filled again when its memory changes (C8).
        let from_title = match info.source {
            frame::texture::Source::TitleMemory { address, tiled_bytes } if d.flags & 7 == 0 => Some((address, tiled_bytes)),
            _ => None,
        };
        if self.images.make(&self.g, id, info).is_err() {
            self.counts.images_failed += 1;
        } else if let Some(i) = self.images.get(id) {
            let aspect = match (i.depth, i.stencil) {
                (true, true) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                (true, false) => vk::ImageAspectFlags::DEPTH,
                _ => vk::ImageAspectFlags::COLOR,
            };
            self.t.images.insert(id, crate::front::ImageRef { image: i.image, extent: i.extent, mips: i.mips, layers: i.layers, aspect, format });
            if let Some(range) = from_title {
                self.register(id, range);
            }
        }
    }

    /// The host's sampler heap brought to the title's: each slot whose words changed since it was
    /// last written gets its sampler (made once per description). 2,048 slots of 16 bytes, read
    /// where the title keeps them.
    fn sync_samplers(&mut self) {
        let Some(start) = self.sampler_heap else { return };
        for i in 0..crate::heap::SAMPLERS as usize {
            // SAFETY: the sampler heap is the title's committed memory, mapped at its address for
            // the heap's life; a word read torn is read again at the next Execute.
            let w: [u32; 3] = unsafe { std::ptr::read_volatile((start as usize + 16 * i) as *const [u32; 3]) };
            if w == self.sampler_words[i] {
                continue;
            }
            self.sampler_words[i] = w;
            let desc = match self.table.resolve_ref(w) {
                frame::views::ResolvedRef::Borrowed(View::Sampler(d)) => crate::sampler::SamplerDesc::from_d3d(d),
                frame::views::ResolvedRef::Borrowed(View::ConsoleSampler(c)) => crate::sampler::SamplerDesc::from_console(c),
                _ => continue,
            };
            let key = desc.key();
            let s = match self.samplers.get(&key) {
                Some(&s) => s,
                None => {
                    let lim = SamplerLimits { max_aniso: self.g.limits.max_sampler_anisotropy, max_bias: self.g.limits.max_sampler_lod_bias, custom_border: true };
                    match crate::sampler::make(&self.g.dev, &crate::sampler::state(&desc, &lim)) {
                        Ok(s) => {
                            self.samplers.insert(key, s);
                            s
                        }
                        Err(_) => continue,
                    }
                }
            };
            self.heap.sampler(&self.g, i as u32, s);
            self.counts.samplers += 1;
        }
    }

    /// Image `id` registered as a copy of title `range` at the renderer's position, its range
    /// guarded (the title's stores there come back as `WRITTEN` events).
    fn register(&mut self, id: u64, range: (u64, u64)) {
        if let Some(f) = self.on_guard.as_mut() {
            f(&[range]);
        }
        let d = umem::derived::register_at(self.position, &[(umem::derived::Kind::TextureCopy, range, false)])[0];
        self.derived.insert(d, id);
        self.derived_of.insert(id, (d, range));
    }

    /// The registry at this position: the copies whose memory changed are filled again before the
    /// work that follows; one whose pages were mapped elsewhere is registered again too.
    fn reach(&mut self) {
        umem::derived::advance(self.position);
        for inv in umem::derived::take_invalidated() {
            if let (Some(rt), Some(guard)) = (self.rt.as_mut(), self.on_guard.as_mut()) {
                if rt.invalidated(inv.id, inv.cause, &mut **guard) {
                    continue;
                }
            } else if let Some(rt) = self.rt.as_mut() {
                if rt.invalidated(inv.id, inv.cause, &mut |_| {}) {
                    continue;
                }
            }
            let Some(&id) = self.derived.get(&inv.id) else { continue };
            if inv.cause == umem::derived::Cause::Mapping {
                umem::derived::unregister(inv.id);
                self.derived.remove(&inv.id);
                if let Some((_, range)) = self.derived_of.remove(&id) {
                    self.register(id, range);
                }
            }
            if !self.refill.contains(&id) {
                self.refill.push(id);
            }
            self.counts.refills += 1;
        }
    }

    fn gone(&mut self, id: u64) {
        if let Some((d, range)) = self.derived_of.remove(&id) {
            umem::derived::unregister(d);
            self.derived.remove(&d);
            if let Some(f) = self.on_guard.as_mut() {
                f(&[(range.0, range.1 | 1 << 63)]);
            }
        }
        self.t.res.gone(id);
        if let Some(a) = self.span_of.remove(&id) {
            if self.texture_spans.get(&a).is_some_and(|v| v.1 == id) {
                self.texture_spans.remove(&a);
            }
        }
        self.images.gone(id, self.serial);
        self.t.images.remove(&id);
        self.t.entries.remove(&id);
        self.sources.remove(&id);
        self.t.view_heaps.remove(&id);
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
            Call::Signal { fence, value } => {
                if self.queue_held(this) {
                    self.hold(this, Held::Signal { fence, value });
                } else {
                    self.signal(fence, value);
                    self.release();
                }
            }
            Call::Present { resources, .. } => {
                if self.queue_held(this) {
                    self.hold(this, Held::Present { resources });
                } else {
                    self.present(&resources);
                }
            }
            // A GPU wait for a fence: met by a Signal already placed (or the fence's start or a
            // CPU signal), else the queue holds until it is.
            Call::Wait { fence, value } => {
                if self.queue_held(this) || !self.fences.get(&fence).is_some_and(|&r| r >= value) {
                    self.hold(this, Held::Wait { fence, value });
                }
            }
            Call::FenceSignal { value } => {
                let r = self.fences.entry(this).or_insert(0);
                *r = (*r).max(value);
                self.release();
            }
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

    /// The pipeline `id`, made on first use from its translations.
    fn pipeline(&mut self, id: u64) {
        if self.t.entries.contains_key(&id) || self.compiler.asked(id) {
            return;
        }
        let Some(src) = self.sources.get(&id) else { return };
        let Some(db) = self.translations.as_ref() else { return };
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
            let gs: Option<Vec<u8>> = match (self.rect_tool.as_ref(), hash_of("vertex")) {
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
                }),
                _ => self.counts.rect_stages_missing += 1,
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
        // With dumps: the textures the list's barriers name (what its passes, compute too, write),
        // and the GPU copies into textures.
        if self.dumper.is_some() {
            for c in &list.calls {
                if c.entry == Entry::CopyTextureRegion as u16 || c.entry == Entry::CopyResource as u16 {
                    if let Ok(rec) = decode::decode_call(c.entry, 0, list.args(c)) {
                        let dst = match rec.call {
                            Call::CopyTextureRegion { dst: Some(d), .. } => Some(d.resource),
                            Call::CopyResource { dst, .. } => Some(dst),
                            _ => None,
                        };
                        if let Some(d) = dst {
                            *self.copies_in.entry(d).or_insert(0) += 1;
                        }
                    }
                }
                if c.entry != Entry::Barrier as u16 {
                    continue;
                }
                let Ok(rec) = decode::decode_call(c.entry, 0, list.args(c)) else { continue };
                let Call::Barrier(bars) = rec.call else { continue };
                for b in bars {
                    let r = match b {
                        frame::d3d::ResBarrier::Transition { resource, .. } | frame::d3d::ResBarrier::Uav { resource } => resource,
                        _ => continue,
                    };
                    if let (Some(img), Some(d)) = (self.images.get(r), self.dumper.as_mut()) {
                        if img.samples == vk::SampleCountFlags::TYPE_1 && img.ty == vk::ImageType::TYPE_2D {
                            d.note(crate::dump::Shot { image: img.image, format: img.format, extent: vk::Extent2D { width: img.extent.width, height: img.extent.height }, mip: 0, layer: 0, depth: img.depth, resource: r, title: 0, copies_in: 0, fills: 0 });
                        }
                    }
                }
            }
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
    fn plan_rt(&mut self, pos: u32, list_id: u64, list: &crate::stream::ListRec, range: std::ops::Range<usize>) {
        let Some(rt) = self.rt.as_mut() else { return };
        let bias = self.g.mem.device_bias();
        let mut ordinal = 0u32;
        let mut noguard = |_: &[(u64, u64)]| {};
        for (k, c) in list.calls.iter().enumerate() {
            if c.entry != Entry::HwRtBuild as u16 && c.entry != Entry::HwRtCopy as u16 {
                continue;
            }
            // Ordinals count from the list's start (the builder's do); only the part's are planned.
            if !range.contains(&k) {
                ordinal += 1;
                continue;
            }
            let guard: &mut dyn FnMut(&[(u64, u64)]) = match self.on_guard.as_mut() {
                Some(g) => &mut **g,
                None => &mut noguard,
            };
            let rec = match decode::decode_call(c.entry, list_id, list.args(c)) {
                Ok(r) => match r.call {
                    Call::HwRtBuild(bytes) => match frame::hwrt::parse_builds(bytes) {
                        Ok(builds) => rt.plan_build(&self.g, &builds, bias, self.position, guard),
                        Err(e) => {
                            rt.stats.builds_failed += 1;
                            rt.first_error.get_or_insert(format!("build record: {e}"));
                            crate::rt::RtRecord::default()
                        }
                    },
                    Call::HwRtCopy { dest, src, mode } => rt.plan_copy(&self.g, dest, src, mode, self.position, guard),
                    _ => crate::rt::RtRecord::default(),
                },
                Err(_) => crate::rt::RtRecord::default(),
            };
            self.t.rt.insert((pos, ordinal), rec);
            ordinal += 1;
        }
    }

    /// Whether `[a, a + n)` overlaps a live texture's title memory other than `id`'s.
    fn overlaps(&self, a: u64, n: u64, id: u64) -> bool {
        self.texture_spans.range(..a + n).next_back().is_some_and(|(_, &(end, other))| end > a && other != id)
    }

    /// An attachment view of image `resource` from its RTV/DSV description words.
    fn make_target(&mut self, resource: u64, d: &[u32; 6], depth: bool) -> Option<TargetInfo> {
        let Some(img) = self.images.get(resource) else {
            let known = self.t.res.buffer(resource).is_some();
            self.target_missing(if known { "a buffer" } else { "no image" }, resource, d);
            return None;
        };
        let (image, extent0, mips, layers, img_depth, img_stencil, format) = (img.image, img.extent, img.mips, img.layers, img.depth, img.stencil, img.format);
        // RTV/DSV: format, dimension, then (DSV: flags) the union; a texture 2D: mip slice, an array:
        // mip slice, first slice, size.
        let (u, dim) = if depth { (3usize, d[1]) } else { (2usize, d[1]) };
        let (mip, first, count) = match dim {
            3 | 5 | 7 => (if dim == 7 { 0 } else { d[u] }, if dim == 7 { d[u] } else { d[u + 1] }, if dim == 7 { d[u + 1] } else { d[u + 2] }),
            8 => (d[u], d[u + 1], d[u + 2]),
            _ => (d[u.min(5)], 0, 1),
        };
        let mip = mip.min(mips.saturating_sub(1));
        let first = first.min(layers.saturating_sub(1));
        let count = if count == 0 || count == u32::MAX { layers - first } else { count.min(layers - first) };
        let aspect = if img_depth {
            if img_stencil { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH }
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let view_format = if img_depth || d[0] == 0 { format } else { frame::vkformat::vk_format(d[0]).filter(|m| m.vk != 0).map_or(format, |m| vk::Format::from_raw(m.vk as i32)) };
        let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: mip, level_count: 1, base_array_layer: first, layer_count: count.max(1) };
        let ty = if count > 1 { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(if img_depth { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::COLOR_ATTACHMENT });
        let ci = vk::ImageViewCreateInfo::default().image(image).view_type(ty).format(view_format).subresource_range(range).push_next(&mut usage);
        // SAFETY: object creation on a live device; the image is alive (kept until its GONE).
        let view = match unsafe { self.g.dev.create_image_view(&ci, None) } {
            Ok(v) => v,
            Err(e) => {
                let why = format!("view {e:?}: image {format:?} view {view_format:?} mip {mip} layers {first}+{count}");
                self.target_missing("view failed", resource, d);
                self.target_fail_first.get_or_insert(why);
                return None;
            }
        };
        let extent = vk::Extent2D { width: (extent0.width >> mip).max(1), height: (extent0.height >> mip).max(1) };
        Some(TargetInfo { view, image, extent, range, depth: img_depth, stencil: img_stencil })
    }

    /// With dumps: the fingerprint of texture `id`'s title memory as it is filled.
    fn print_fill(&mut self, id: u64) {
        if self.dumper.is_none() {
            return;
        }
        *self.fill_counts.entry(id).or_insert(0) += 1;
        let Some(&(_, (a, len))) = self.derived_of.get(&id) else { return };
        let mem = self.g.mem.clone();
        if let Some((h, zero)) = crate::audit::fingerprint(a, len, |at, out| mem.read_backing(at as usize, out).is_ok() || crate::selfread::read(at, out)) {
            self.fill_prints.insert(id, h);
            if zero {
                self.audit.filled_empty += 1;
            }
        }
    }

    /// With dumps: every registered texture's title memory against its fill (audit.rs).
    fn audit_textures(&mut self) {
        let mut a = crate::audit::AuditStats { filled_empty: self.audit.filled_empty, ..Default::default() };
        let mut first = Vec::new();
        for (&id, &(_, (addr, len))) in self.derived_of.iter() {
            a.registered += 1;
            let mem = &self.g.mem;
            match crate::audit::fingerprint(addr, len, |at, out| mem.read_backing(at as usize, out).is_ok() || crate::selfread::read(at, out)) {
                None => a.unreadable += 1,
                Some((h, zero)) => {
                    if zero {
                        a.empty_now += 1;
                    }
                    if self.fill_prints.get(&id).is_some_and(|&f| f != h) {
                        a.stale += 1;
                        if first.len() < 8 {
                            let shape = self.images.get(id).map(|i| format!("{}x{}x{} fmt {} mips {} {:?}", i.info.width, i.info.height, i.info.layers.max(i.info.depth), i.info.format, i.info.mips, i.info.tiling)).unwrap_or_default();
                            first.push(format!("{id:#x} at {addr:#x} +{len:#x} {shape}"));
                        }
                    }
                }
            }
        }
        self.audit = a;
        self.audit_first = first;
        eprintln!("xuma-render: texture audit {:?}; first stale: {}", self.audit, self.audit_first.join("; "));
    }

    /// A render target that could not be made: counted by reason, the first of each kept.
    fn target_missing(&mut self, why: &'static str, resource: u64, d: &[u32; 6]) {
        let e = self.targets_missing.entry(why).or_insert((0, String::new()));
        e.0 += 1;
        if e.1.is_empty() {
            e.1 = format!("resource {resource:#x} desc {d:x?}");
        }
    }

    /// Builds and submits `parts` (list, recording, calls) as one submission.
    fn submit_parts(&mut self, parts: &[(u64, &crate::stream::ListRec, std::ops::Range<usize>)]) {
        let t0 = std::time::Instant::now();
        self.submit_parts_inner(parts);
        self.counts.submit_us += t0.elapsed().as_micros() as u64;
        // SAFETY: a timeline query on a live semaphore.
        let done = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        self.counts.gpu_behind_last = self.serial.saturating_sub(done);
        self.counts.gpu_behind_max = self.counts.gpu_behind_max.max(self.counts.gpu_behind_last);
    }

    fn submit_parts_inner(&mut self, parts: &[(u64, &crate::stream::ListRec, std::ops::Range<usize>)]) {
        self.take_made();
        let value = self.serial + 1;
        // umem's reader contract (binds.rs `reader_reserve`): everything recorded from here signals
        // at most `value`; title memory dying meanwhile keeps its pages until the timeline passed
        // it. Reserved once at start only, umem unbound pages this submission still read (the
        // device losses of xr10-xr24; GPU-AV, which waits for each submission, hid them in xr25).
        self.g.mem.reader_reserve(value);
        // SAFETY: a timeline query on a live semaphore.
        let done_now = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        if let Some(r) = self.rt.as_mut() {
            r.round(&self.g, value, done_now);
        }
        self.t.rt.clear();
        for (pos, (l, r, range)) in parts.iter().enumerate() {
            self.prepare(r);
            self.plan_rt(pos as u32, *l, r, range.clone());
        }
        let recs: Vec<&crate::stream::ListRec> = parts.iter().map(|p| p.1).collect();
        self.wait_pipelines(&recs);
        self.sync_samplers();
        // Setup: the empty top level once, the top levels forgotten pointed at it; new images to
        // GENERAL, then their fills.
        let mut setup = self.tapes.take();
        if let Some(rt) = self.rt.as_mut() {
            let mut rec = match rt.start(&self.g) {
                Some(Ok(r)) => r,
                Some(Err(e)) => {
                    rt.first_error.get_or_insert(e);
                    crate::rt::RtRecord::default()
                }
                None => crate::rt::RtRecord::default(),
            };
            // Entries of top levels forgotten, then the front's own compactions, before any list.
            rec.table.append(&mut rt.pending_table);
            let own = rt.maintenance(&self.g);
            rec.compactions.extend(own.compactions);
            if !rec.is_empty() {
                setup.rt.push(rec);
                setup.op(crate::tape::Op::Rt(0));
            }
        }
        let mut fresh = Vec::new();
        self.images.take_new(&mut fresh);
        let mut fills = Vec::new();
        for &(image, aspect) in &fresh {
            let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS };
            setup.barrier(
                &[],
                &[crate::tape::ImageBarrier {
                    mem: crate::tape::MemBarrier { src_stage: vk::PipelineStageFlags2::NONE, src_access: vk::AccessFlags2::NONE, dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS, dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE },
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::GENERAL,
                    image,
                    range,
                }],
            );
            fills.push(image);
        }
        for img in fills {
            if let Some(id) = self.images.id_of(img) {
                if let Some(i) = self.images.get(id) {
                    self.fills.fill(&self.g, &mut setup, i, value);
                }
                self.refill.retain(|&r| r != id);
                self.print_fill(id);
            }
        }
        // Copies whose title memory changed since they were filled.
        self.reach();
        for id in std::mem::take(&mut self.refill) {
            if let Some(i) = self.images.get(id) {
                self.fills.fill(&self.g, &mut setup, i, value);
            }
            self.print_fill(id);
        }
        // The lists built and recorded on the workers (the front works too), in parallel.
        let refs: Vec<(u64, &crate::stream::ListRec, std::ops::Range<usize>)> = parts.to_vec();
        let n = refs.len();
        let tapes: Vec<Tape> = (0..n).map(|_| self.tapes.take()).collect();
        // SAFETY: a timeline query on a live semaphore.
        let done = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        // SAFETY: the tables and the recordings are not changed before `run` returns.
        let job = Arc::new(unsafe { crate::parallel::ListJob::new(self.g.clone(), self.mesh.clone(), self.rt.as_ref().map(crate::rt::Rt::ctx), self.crumbs.clone(), self.heap.bindings(), &self.t, refs, tapes, value, done) });
        let built = match self.workers.run(job, n, &mut self.front_worker) {
            Ok(b) => b,
            Err(crate::workers::Panicked(ix)) => {
                self.counts.lists_failed += ix.len() as u64;
                Vec::new()
            }
        };
        let mut cbs = Vec::with_capacity(built.len());
        let mut ex = crate::front::ListStats::default();
        for b in built {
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
            if !b.gpu_writes.is_empty() {
                umem::derived::wrote_all_at(&b.gpu_writes, self.position, umem::derived::Writer::Gpu);
                self.counts.gpu_writes += b.gpu_writes.len() as u64;
            }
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
        self.submit(setup, cbs, value, summary);
        // The label writes these parts carry ran before anything submitted later (one queue).
        for (id, r, range) in parts {
            for c in &r.calls[range.clone()] {
                if c.entry != Entry::Write32 as u16 && c.entry != Entry::Write64 as u16 {
                    continue;
                }
                match decode::decode_call(c.entry, *id, r.args(c)).map(|d| d.call) {
                    Ok(Call::Write32 { address, value, b: 0, .. }) => {
                        self.waits.labels.insert(address, u64::from(value));
                    }
                    Ok(Call::Write64 { address, value, b: 0, .. }) => {
                        self.waits.labels.insert(address, value);
                    }
                    _ => {}
                }
            }
        }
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
        eprintln!("xuma-render: {}", self.g.mem.fault_report());
        if self.crumbs.is_some() {
            // SAFETY: host-coherent words the GPU wrote; read as they are.
            let w = unsafe { std::slice::from_raw_parts(self.crumb_buffer.ptr.cast::<u32>(), 2) };
            eprintln!("xuma-render: breadcrumbs: last started {} ({:#x}), last finished {} ({:#x})", crate::crumbs::describe(w[0]), w[0], crate::crumbs::describe(w[1]), w[1]);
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
            let mut cbs = Vec::with_capacity(lists.len() + 1);
            cbs.push(cb);
            cbs.extend_from_slice(&lists);
            let si = vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&st).signal_semaphores(&sig).push_next(&mut tsi);
            let r = self.g.dev.queue_submit(self.queue, &[si], vk::Fence::null());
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
                self.counts.submits += 1;
                if !self.stamps.is_empty() {
                    let stamps = std::mem::take(&mut self.stamps);
                    if let Some(f) = self.on_stamps.as_mut() {
                        f(value, stamps);
                    }
                }
                self.in_flight.push_back((value, cb));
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
        if self.dumper.as_ref().is_some_and(|d| d.due()) {
            self.audit_textures();
        }
        let Some(img) = resources.first().and_then(|&r| self.images.get(r)) else {
            self.presenter.stats.no_image += 1;
            return;
        };
        let (src, extent) = (img.image, vk::Extent2D { width: img.extent.width, height: img.extent.height });
        let aspect = if img.depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        if self.dumper.as_ref().is_some_and(|d| d.due()) {
            // 48 textures copied from title memory, spread over the registry.
            let ids: Vec<u64> = self.derived_of.keys().copied().collect();
            let step = (ids.len() / 48).max(1);
            let mut texs = Vec::new();
            for &id in ids.iter().step_by(step).take(48) {
                if let Some(i) = self.images.get(id) {
                    if i.samples == vk::SampleCountFlags::TYPE_1 && i.ty == vk::ImageType::TYPE_2D {
                        // A small mip: a streaming title gives memory to the small ones first.
                        let mip = i.mips.saturating_sub(1).min(2);
                        let extent = vk::Extent2D { width: (i.extent.width >> mip).max(1), height: (i.extent.height >> mip).max(1) };
                        // Its title memory now, through umem's view of the pages.
                        let title = match self.derived_of.get(&id) {
                            Some(&(_, (a, len))) => {
                                let mem = &self.g.mem;
                                match crate::audit::fingerprint(a, len, |at, out| mem.read_backing(at as usize, out).is_ok() || crate::selfread::read(at, out)) {
                                    Some((_, true)) => 1,
                                    Some((_, false)) => 2,
                                    None => 3,
                                }
                            }
                            None => 0,
                        };
                        texs.push(crate::dump::Shot { image: i.image, format: i.format, extent, mip, layer: 0, depth: i.depth, resource: id, title, copies_in: self.copies_in.get(&id).copied().unwrap_or(0), fills: self.fill_counts.get(&id).copied().unwrap_or(0) });
                    }
                }
            }
            if let Some(d) = self.dumper.as_mut() {
                d.textures = texs;
            }
        }
        if let Some(d) = self.dumper.as_mut() {
            if d.due() {
                let shot = crate::dump::Shot { image: src, format: img.format, extent, mip: 0, layer: 0, depth: img.depth, resource: resources[0], title: 0, copies_in: 0, fills: 0 };
                d.dump(&self.g, self.queue, self.pool, Some(shot));
            } else {
                d.frame.clear();
            }
        }
        let value = self.serial + 1;
        self.g.mem.reader_reserve(value);
        // SAFETY: one command buffer recorded and submitted on this thread.
        unsafe {
            let Ok(cbs) = self.g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)) else { return };
            let cb = cbs[0];
            let _ = self.g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT));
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
            let shown = self.presenter.record(&self.g, cb, src, extent, aspect);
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
        self.images.completed(&self.g, done);
        self.fills.completed(&self.g, done);
        self.views.sweep(done.saturating_sub(64), done);
    }

    /// One line of what was done and left out.
    pub fn report(&self) -> String {
        let mut top: Vec<(u16, u64)> = self.pending_by.iter().map(|(&e, &n)| (e, n)).collect();
        top.sort_by_key(|x| std::cmp::Reverse(x.1));
        let top: Vec<String> = top.iter().take(8).map(|(e, n)| format!("{:?} {n}", Entry::from_u16(*e).map_or_else(|| format!("#{e}"), |x| format!("{x:?}")))).collect();
        let ignored = self.ignored();
        let total: u64 = ignored.iter().map(|x| x.1).sum();
        let list: Vec<String> = ignored.iter().filter(|x| x.1 > 0).map(|(n, v)| format!("{n} {v}")).collect();
        format!(
            "{} | pending calls: {} | first pipeline error: {} | first indirect error: {} | unfilled textures: {} | waits: local {} earlier GPU {} memory {} held {} unreadable {} given up {} (queues {}), held now {} | targets not made: {} {} | XOR fills: {}\nxuma-render: IGNORED {total}{}{}{}",
            self.report_counts(),
            top.join(", "),
            self.first_pipeline_error.as_deref().unwrap_or("none"),
            self.first_indirect_error.as_deref().unwrap_or("none"),
            self.fills.unfilled().iter().map(|(w, n, first)| format!("{w}: {n} (first {first})")).collect::<Vec<_>>().join("; "),
            self.waits.local,
            self.waits.earlier_gpu,
            self.waits.memory,
            self.waits.held,
            self.waits.unreadable,
            self.waits.given_up,
            self.waits.queues_given_up,
            self.held.iter().map(|(_, v, _)| v.len()).sum::<usize>(),
            self.targets_missing.iter().map(|(w, (n, f))| format!("{w}: {n} (first {f})")).collect::<Vec<_>>().join("; "),
            self.target_fail_first.as_deref().unwrap_or(""),
            self.fills.xor_filled().join("; "),
            if total > 0 { ": " } else { " (every operation run)" },
            list.join(", "),
            self.probe_line.as_ref().map_or(String::new(), |l| format!("\n{l}"))
        )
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
            ("views_textures_pending", e.textures_pending),
            ("views_samplers_pending", e.samplers_pending),
            ("views_resource_missing", e.resource_missing),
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
            ("label_stamps_pending", l.label_stamps_pending),
            ("value_waits_unreadable", self.waits.unreadable),
            ("value_waits_given_up", self.waits.given_up),
            ("indirect_refused", l.indirect_refused),
            ("indirect_failed", l.indirect_failed),
            ("rt_builds_pending", l.rt_builds_pending),
            ("rt_copies_pending", l.rt_copies_pending),
            ("rt_builds_failed", self.rt.as_ref().map_or(0, |r| r.stats.builds_failed)),
            ("rt_copies_refused", self.rt.as_ref().map_or(0, |r| r.stats.copies_refused)),
            ("rt_geometries_refused", self.rt.as_ref().map_or(0, |r| r.stats.geometries_refused)),
            ("rt_table_full", self.rt.as_ref().map_or(0, |r| r.stats.table_full)),
            ("rt_instances_unresolved", self.rt.as_ref().map_or(0, |r| r.stats.instances_unresolved)),
        ]
    }

    fn report_counts(&self) -> String {
        format!(
            "xuma-render: {:?}; entries {:?}; images {:?}; fills {:?}; intake {:?}; lists {:?}; present {:?}; rt {:?} (first error: {}; unresolved: {})",
            self.counts, self.entry_stats, self.images.stats, self.fills.stats, self.intake.stats, self.list_stats, self.presenter.stats,
            self.rt.as_ref().map(|r| r.stats), self.rt.as_ref().and_then(|r| r.first_error.as_deref()).unwrap_or("none"),
            self.rt.as_ref().map(|r| r.unresolved_sample()).unwrap_or_default()
        )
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
    let e = access.element();
    let off = r.first.saturating_mul(e);
    let len = r.count.saturating_mul(e).min(rsize.saturating_sub(off));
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

