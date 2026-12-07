//! `VulkanBackend`: drives the frame replayer's `Backend` on Vulkan (RADV),
//! with shaders from boxon-vkshader -> dxil-spirv (greenfield/shaders).
//!
//! Descriptors: three persistent update-after-bind sets (0: one bindless
//! array per descriptor type, indexed by the title's descriptor slot number;
//! 1: samplers; 2: static samplers). Images stay in GENERAL layout; every
//! dispatch/draw is followed by a global barrier (correct, not fast).
/// `std::env::var(name)`, read once per call site: the per-op paths test debug variables, and a
/// read of the environment takes its lock and scans it (Wine's is long).
#[macro_export]
macro_rules! envc {
    ($name:literal) => {{
        static V: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
        V.get_or_init(|| std::env::var($name).ok().map(|v| &*Box::leak(v.into_boxed_str()))).ok_or(std::env::VarError::NotPresent)
    }};
}

pub mod collect;
pub mod c9ev;
pub mod cpusync;
pub mod tape;
pub mod crumbs;
pub mod bufheap;
mod cbpool;
mod desccheck;
pub mod dev;
pub mod tmem;
pub mod fmt;
pub mod shader;
pub mod viewdesc;
pub mod live;
pub mod switches;
mod remade;
mod selfread;
pub mod present;
pub mod hotkey;
pub mod config_overlay;
pub mod texwatch;
pub mod backoff;
pub mod pipejob;
pub mod layout;
pub mod pipestate;
mod readback;
mod census;
mod uav;
mod texback;
pub mod arena;
pub mod fx;
pub mod warm;
pub mod lat;
pub mod frec;
pub mod slotcache;
pub mod tick;
mod exact;
mod derived;
pub(crate) mod hwrt;
mod texcheck;
mod flatviews;
mod mattrack;
mod clear;
mod draw;
mod msdebug;
mod opwatch;
mod placed;
mod bufview;
mod descjob;
mod slotwrite;
mod slotprobe;
mod slotstore;
mod skiplist;
mod pixprobe;
mod imgview;
mod residency;
mod srclife;
mod fill;
mod refresh;
mod fillgpu;
mod submit;
mod twin;
mod copysub;
pub(crate) mod viewport;
mod dump;
mod rtcheck;
mod watch;
mod coherent;
mod cpuwrites;
mod usage;
mod dualsrc;
mod valdump;
mod clampreport;
use twin::{DepthTwin, PLANE_DEPTH, PLANE_STENCIL, PLANES};
pub(crate) mod listrec;
mod sync;
pub mod maporder;
pub(crate) mod gpuprof;
pub mod notes;
pub mod landing;
mod pipewait;
mod imgmake;
mod xlate;
pub mod shaderstore;
pub mod shaderdb;
pub mod shtest;

use ash::vk;
use dev::{Buf, Dev};
use submit::Submitter;
use frame::backend::*;
use frame::d3d::{ResourceDesc, TexLoc};
use frame::hostbin::{self, HostIndex};
use frame::indirect::IndirectKind;
use frame::objects::{Kind, Object, PipelineInfo};
use frame::views::{Resolved, View};
use shader::{Tools, Translated};
use fx::{FxNew, HashMap, HashSet};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Gives the texture description and contents of a key (the dry-run replayer behind it).
pub type TexProvider = Box<dyn FnMut(&frame::texture::TexKey) -> Option<(frame::texture::TextureInfo, Option<Vec<u8>>)>>;

pub struct Config {
    pub tools: Tools,
    pub capture: PathBuf,
    /// (stage, hash hex) per `ShaderIdx` of the object table.
    pub shaders: Vec<(String, String)>,
    /// Resources whose host.bin content must NOT be uploaded (reference outputs).
    pub skip_upload: HashSet<u64>,
    /// Entries per bindless array in set 0.
    pub heap_slots: u32,
    /// Title address of each memory heap object (for placed resources).
    pub heap_addrs: HashMap<u64, u64>,
}

/// One texture's GPU fill: detile dispatches (their pass, push constants, run count), then the image copy.
struct FillWork {
    dispatches: Vec<(vk::Pipeline, [u8; 32], u32)>,
    /// The byte runs (not on 4 bytes): buffer copies from the umem buffer behind them into `lin`.
    byte_copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    lin: vk::Buffer,
    image: vk::Image,
    regions: Vec<vk::BufferImageCopy>,
    /// The title memory read, as backing ranges (address, length), for the write matching (`texwatch`).
    pieces: Vec<(u64, u64)>,
    /// Where the texture's linear contents begin in `lin` (`texcheck`).
    lin_off: u64,
    /// Bytes the fill writes (the setup job's size).
    bytes: u64,
    /// Read from the mapped part of the texture's memory, zeros for the rest (`fill::partial_fill_on`).
    partial: bool,
}

/// `tex_keys` hash of a texture the GPU fills from title memory (refreshed without a CPU read).
const GPU_FILLED: u64 = u64::MAX;
/// `tex_keys` hash of a texture the GPU is to fill from title memory whose first fill was refused
/// for now (`fill::Prepared::NotNow`: part of its memory is not umem's yet). It is watched and
/// its fill tried again (`refresh_dirty`); until one works it counts as not filled
/// (`tex_filled`): cleared, not evictable. Before 2026-11-28 such a texture had no key and no
/// watch, and stayed without contents for good (audit A1; 93 in run n3).
const GPU_UNFILLED: u64 = u64::MAX - 1;

/// Raw twins sit this many slots above the title's slot (`emit::set_vkback_host`; checked
/// against `emit::VKBACK_RAW_VIEWS` by `t255_tests`).
pub const RAW_TWIN: u32 = 1 << 21;

/// Pass B (vkshader `VIEWS_AT`, `VIEW_ENTRIES`, `VIRT_SLOTS`; checked by `t255_tests`): host index of
/// view-table entry 0, how many entries fit, and the virtual slots' address range.
pub const VIEWS_AT: u32 = 0x14_0000;
pub const VIEW_ENTRIES: u32 = RAW_TWIN - VIEWS_AT;
pub const VIRT_SLOTS: u64 = 0x7e00_0000_0000;

/// Pass B step 2 (`BOXON_DIRECT_SKIP=1`, with `BOXON_DIRECT_DESC=1`; vkback only, no translation
/// change): a title heap slot holding a view-table entry's record is not written (direct shaders
/// read the entry's own descriptor); its in-list reads run the slot hooks on the entry's index.
pub fn direct_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| direct_desc() && std::env::var("BOXON_DIRECT_SKIP").is_ok_and(|v| v == "1"))
}

/// Pass B: the view-table entry a slot's record words name, if the shaders reach it directly
/// (tag, kind 0, inside the virtual range): the same test as vkshader's `heap_index`.
#[inline(always)]
pub fn direct_entry(words: [u32; 3]) -> Option<u32> {
    (words[0] == frame::views::VIEW_TAG && words[2] >> 30 == 0 && words[1] < VIEW_ENTRIES).then_some(words[1])
}

/// Pass B diagnostic: descriptor writes at view-table entry indices (`VIEWS_AT..RAW_TWIN`, and their
/// raw twins), since start; logged with the step-2 line.
pub static VIRTUAL_DESC_WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline(always)]
pub fn note_virtual_desc(index: u32) {
    let i = if index >= RAW_TWIN { index - RAW_TWIN } else { index };
    if i >= VIEWS_AT && i < RAW_TWIN {
        VIRTUAL_DESC_WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Pass B, direct descriptors (`BOXON_DIRECT_DESC=1`, as vkshader `direct_desc`).
pub fn direct_desc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BOXON_DIRECT_DESC").is_ok_and(|v| v == "1"))
}

/// Slots per resource-descriptor binding (set 0, bindings 0-6) for `heap_slots`: the layout, the null
/// fill and the slot-range check (desccheck.rs) all read it.
pub(crate) fn desc_counts(heap_slots: u32) -> [u32; 7] {
    let m = heap_slots.max(RAW_TWIN);
    [m, m, m, m, 1 << 22, 1 << 22, 1 << 22]
}
pub(crate) const SCRATCH_SLOTS: u64 = 1 << 16;
/// Rect-list scratch: slots of four vertices of up to 64 words each.
pub(crate) const RECT_SLOTS: u64 = 4096;
pub(crate) const RECT_SLOT: u64 = 1024;
pub(crate) const TS_CAP: u32 = 16384;
pub(crate) const MK_CAP: u32 = 1 << 16;
/// Timestamp queries of the latency trace (a ring; two per merged submission).
const LAT_QUERIES: u32 = 4096;
const STAGE_SIZE: u64 = 192 << 20;
/// The op class of ExecuteIndirect (its clamp; the draw or dispatch registers as its own class).
pub(crate) const INDIRECT_CLASS: &str = "op: indirect (clamp + draw/dispatch)";

#[derive(Clone, Copy)]
pub(crate) struct Img {
    pub(crate) image: vk::Image,
    pub(crate) mem: vk::DeviceMemory,
    pub(crate) desc: ResourceDesc,
    pub(crate) fmt: vk::Format,
    pub(crate) bpp: u32,
    pub(crate) layers: u32,
    pub(crate) mips: u32,
    pub(crate) depth: bool,
    /// The title's level that is the image's level 0: placed textures read from a level other than 0
    /// get images of those levels only (`TextureInfo::base_level`, `held_from`), as boxon-gpu-vk's host
    /// copies (resource.rs `base_level`, `Made::base`). 0 for every other image.
    pub(crate) base: u32,
}

impl Img {
    /// The image's level that holds the title's level `mip`, if it has one.
    fn level(&self, mip: u32) -> Option<u32> {
        mip.checked_sub(self.base).filter(|&l| l < self.mips)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ViewKey {
    pub(crate) image: vk::Image,
    pub(crate) ty: vk::ImageViewType,
    pub(crate) fmt: vk::Format,
    pub(crate) mip: u32,
    pub(crate) mips: u32,
    pub(crate) layer: u32,
    pub(crate) layers: u32,
    /// The SRV's ResourceMinLODClamp as f32 bits (0: none), when it lies inside the view's levels.
    pub(crate) min_lod: u32,
    /// Components and aspect (`viewdesc::components`; 0: identity, default aspect).
    pub(crate) comps: u32,
}

pub(crate) struct Pipe {
    pub(crate) pipeline: vk::Pipeline,
    /// Vertex buffer slots its input layout reads (strides are dynamic).
    pub(crate) vb_slots: std::sync::Arc<[u32]>,
    /// 32-bit float words of a slot-0 vertex (rect lists' fourth corner).
    pub(crate) vb_floats: u32,
    /// Made for rectangle lists with the geometry stage that completes them (`rect_stage`).
    pub(crate) rect_gs: bool,
    /// Whether any stage declares a root UAV (`'u'`), for `pro_root_uavs` tracking.
    pub(crate) has_root_uav: bool,
    /// Shared (cloned per draw), without SPIR-V (only the interface is read after building).
    pub(crate) trs: std::sync::Arc<Vec<Translated>>,
    pub(crate) layout: vk::PipelineLayout,
    set2_layout: vk::DescriptorSetLayout,
    samplers: Vec<vk::Sampler>,
}

/// A pipeline the workers are making: what goes with it once it is there.
struct PartPipe {
    vb_slots: Vec<u32>,
    vb_floats: u32,
    rect_gs: bool,
    trs: Vec<Translated>,
    layout: vk::PipelineLayout,
    set2_layout: vk::DescriptorSetLayout,
    samplers: Vec<vk::Sampler>,
}

/// A write the GPU must see in command order (descriptor memory, stride table).
struct PendingWrite {
    buf: vk::Buffer,
    off: u64,
    data: [u8; DESC_MAX],
    len: u8,
}

pub(crate) struct Heap {
    pub(crate) kind: u32,
    pub(crate) start: u64,
    pub(crate) count: u32,
}

pub(crate) enum DrawCall {
    Draw { vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32 },
    Indexed { index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32 },
    Mesh { x: u32, y: u32, z: u32 },
    Indirect { kind: IndirectKind, buffer: vk::Buffer, offset: u64 },
}

/// What one list did (per-pass status for the driver's log).
#[derive(Clone, Debug, Default)]
pub struct ListStatus {
    pub list: u64,
    pub dispatches: u64,
    pub draws: u64,
    pub indirects: u64,
    /// New issue counts during the list, by category.
    pub issues: BTreeMap<String, u64>,
}

pub struct VulkanBackend {
    /// What the list being recorded owns (listrec.rs), reset at every `begin_list`.
    rec: listrec::ListRec,
    pub status: Vec<ListStatus>,
    list_start: (u64, u64, u64, BTreeMap<String, u64>),
    pub d: Dev,
    pub cfg: Config,
    host: HostIndex,
    host_path: PathBuf,
    // layouts
    set_layouts: [vk::DescriptorSetLayout; 2],
    pipe_layout: vk::PipelineLayout,
    dbx: ash::ext::descriptor_buffer::Device,
    /// Descriptor sizes per set-0 binding, and the sampler descriptor size.
    dsz: [u64; 7],
    /// The null descriptor of each set-0 binding (made once in `null_fill`: a slot is nulled tens of
    /// thousands of times a frame, and each `vkGetDescriptorEXT` of the same constant cost a call).
    null_blobs: [Blob; 7],
    sampler_size: u64,
    boff: Vec<u64>,
    pub(crate) dbuf0: Buf,
    pub(crate) dbuf1: Buf,
    /// Host-visible staging for GPU-ordered descriptor and stride-table writes.
    stage: Buf,
    stage_head: u64,
    pub(crate) pending: Vec<PendingWrite>,
    /// A previous op wrote memory a later op may read.
    pub(crate) dirty: bool,
    timeline: vk::Semaphore,
    pub(crate) serial: u64,
    /// Title frames ended and the serial their work goes with at the latest (`note_frame_end`);
    /// published to umem as each completes (`retire`, CONTRACTS.md C4).
    pub(crate) frame_ends: std::collections::VecDeque<(u64, u64)>,
    /// Highest observed completed value of `timeline` (`refresh_done_serial`).
    pub(crate) done_serial: u64,
    inflight: Vec<(u64, Vec<vk::CommandBuffer>)>,
    samplers: Vec<vk::Sampler>,
    // objects
    pub(crate) images: HashMap<u64, Img>,
    graveyard: Vec<Img>,
    /// Pass E (`BOXON_HW_RT=1`): the acceleration-structure manager, made at the first build.
    pub(crate) hwrt: Option<Box<hwrt::HwRt>>,
    /// Pass E: the manager could not be made (said once).
    pub(crate) hwrt_refused: bool,
    /// Pass E: dispatches of the title's own structure builder since the start (the hybrid builder).
    pub(crate) hwrt_builder_dispatches: u64,
    /// Objects destroyed once the timeline passes the serial (the last batch that may use them):
    /// images of destroyed resources and their views.
    retired: Vec<(u64, Vec<vk::ImageView>, Option<Img>)>,
    /// Live: image memory suballocated from large blocks (`arena`), by image.
    arena: arena::Arena,
    arena_of: HashMap<vk::Image, arena::Piece>,
    /// Closure E2: buffer pieces (hardware-RT heap blocks) in each arena block, by block index:
    /// a block holding one cannot be emptied by evicting images.
    pub(crate) arena_buf_pieces: HashMap<usize, usize>,
    /// C9 evidence (closure C4): twin slots written as index slots and not read by a table since
    /// (a twin a shader may store to through a computed index, with no per-op hook).
    pub(crate) twin_indexed: std::collections::HashSet<u32>,
    /// E3 S0: arena blocks made past the limit, by requester (count, bytes asked).
    pub(crate) arena_past: std::collections::BTreeMap<&'static str, (u64, u64)>,
    /// Live: the fills' linear staging, one persistent buffer handed out as a ring.
    fill_ring: Option<(Buf, arena::Ring)>,
    /// Zeros a partial fill reads where a texture's memory is not mapped (`fill::zero_pieces`), and the
    /// lifetime of copies by their source memory, the spill to GTT (`srclife`).
    /// (Not `zero_buf`: that one is the null views' stand-in, which a shader may write; this one only fills read.)
    fill_zeros: Option<Buf>,
    life: srclife::Life,
    /// Live: detile runs of textures split over several umem pieces (host visible, a ring).
    run_ring: Option<(Buf, arena::Ring)>,
    /// Live: staging of CPU-detiled uploads (host visible, a ring), and their count and bytes.
    upload_ring: Option<(Buf, arena::Ring)>,
    pub cpu_uploads: (u64, u64),
    /// Render-target views by subresource (one per target, not one per bind).
    pub(crate) attach_cache: HashMap<(ViewKey, u32), vk::ImageView>,
    /// Heap samplers by description (one per description, not one per slot write).
    sampler_cache: HashMap<[u32; 13], vk::Sampler>,
    sampler_epoch: u64,
    img_blobs: HashMap<(u32, u64), Blob>,
    views: HashMap<ViewKey, vk::ImageView>,
    /// The keys of `views` by image: an image's views go with it without a scan of every view
    /// (the scan per destroyed or let-go image was 2.5 % of the renderer in the world, p28).
    views_of: HashMap<vk::Image, Vec<ViewKey>>,
    nulls: HashMap<(u32, bool), (Img, vk::ImageView)>,
    pub(crate) pipelines: HashMap<u64, PipelineInfo>,
    pub(crate) built: HashMap<u64, Pipe>,
    pub(crate) heaps: HashMap<u64, Heap>,
    /// The view heaps' (start, end) addresses, for `slot_index` (a lookup per slot read).
    pub(crate) view_heaps: Vec<(u64, u64)>,
    // state
    pub tm: Option<tmem::TitleMemory>,
    tex: Option<TexProvider>,
    placed_ids: HashMap<(u64, [u32; 14]), u64>,
    placed_next: u64,
    /// Live: textures the GPU writes, by the address of their memory (`alias_at`).
    targets_at: BTreeMap<u64, u64>,
    /// How many addresses of `targets_at` name each id (`target_at`): `destroy_object` scans
    /// `targets_at` only for an id it holds.
    target_ids: HashMap<u64, u32>,
    /// Images bound in place over title memory: (address, length, unordered, registration) by image
    /// (`imgmake.rs` `make_linear_in_place`; dropped when their pages change, `derived.rs`).
    pub(crate) in_place: HashMap<vk::Image, (u64, u64, bool, umem::derived::DerivedId)>,
    /// Stage M4: our objects derived from title memory, as owners of `umem::derived` registrations.
    pub(crate) derived: derived::Owners,
    /// The keys of `attach_cache` by image, for `destroy_object`. `destroy_object` scanned every attachment
    /// view and every GPU-written texture's address for each object gone; superseded placed textures go by the
    /// thousand in the stream-in. These two indexes name what to remove; the same entries go. It was the A/B
    /// switch `VKB_DESTROY_INDEX`, removed in the merge (rule 28; image-create ABBA: supersede_placed 193-206
    /// against 317-329 ms per 45 s of stream-in).
    attach_of: HashMap<vk::Image, Vec<(ViewKey, u32)>>,
    /// Live: placed textures by (address, id): the end of their memory at full size; their keys,
    /// and which slot shows which.
    placed_at: BTreeMap<(u64, u64), u64>,
    /// Live: placed textures read from a level other than 0: the first level filled and watched
    /// (`TextureInfo::hold_from`), the lowest any of their views has started at.
    held_from: HashMap<u64, u32>,
    /// The image each slot's descriptor shows (raw handle, 0: none) and how many slots show each
    /// image (`show_image`): an image retired while slots show it is kept for them (`retire_image`).
    shown: (Vec<u64>, HashMap<u64, u32>),
    /// Images retired while slots still show them, kept until the last of those is written (`retire_image`).
    kept_shown: HashMap<u64, (Vec<vk::ImageView>, Img)>,
    placed_keys: HashMap<u64, (u64, [u32; 14])>,
    /// By slot index (0: none). Dense: every descriptor write clears its slot's entry.
    slot_img: Vec<u64>,
    /// Material tracker only (empty when off): by slot index, how the last write of the slot ended
    /// (a `umem::mattrack::Slot` or `mattrack::WRITTEN`), the cause it reports for a null slot.
    slot_why: Vec<u8>,
    /// The slot write under way wrote the title's null view (a view of no resource).
    mt_null_view: bool,
    /// Live, texture residency under the budget (residency.rs): textures filled from title memory
    /// that are known but have no image now (evicted, or not made yet), how many slots name each
    /// image, the images no slot names (since when, the frame of their last use), the frame count.
    lazy: HashMap<u64, (ResourceDesc, frame::texture::TexKey)>,
    naming: HashMap<u64, u32>,
    unnamed: HashMap<u64, (std::time::Instant, u64)>,
    frame_no: u64,
    /// What the budget's reclaimer did (residency.rs).
    pub(crate) reclaimed: residency::Reclaimed,
    /// When the command pool was last trimmed (`trim_pool`).
    pool_trimmed: std::time::Instant,
    /// Copies evicted for the budget; textures made at their first use while memory was short.
    pub let_go: (u64, u64),
    /// Colour twins of depth textures with unordered access (`depth_twin`), by the depth texture
    /// and plane (`PLANE_DEPTH`, `PLANE_STENCIL`); the slots whose unordered view shows a twin.
    twins: HashMap<(u64, u8), DepthTwin>,
    twin_slots: HashMap<u32, (u64, u8)>,
    /// Buffer views that do not start on 4 bytes (`exact`): their copies and the slots showing
    /// them; the buffer the copies live in.
    pub(crate) exact: exact::Homes,
    exact_buf: Option<Buf>,
    /// Slots whose t255 entries (stride, view address) are not 0 (`write_buffer`).
    pub(crate) buffer_slots: crate::slotcache::SlotBits,
    /// Slots whose reads may act on a depth twin or a copy of an unaligned view (`slot_read_at`):
    /// set where a slot gets a twin (`twin_slots`), a copy (`exact_view`) or an image with a twin
    /// (`slot_set`, `depth_twin`); cleared by `slot_reset`. A set bit only means "look".
    pub(crate) read_hooks: crate::slotcache::SlotBits,
    pub(crate) image_slots: crate::slotcache::SlotBits,
    pub(crate) non_null_slots: crate::slotcache::SlotBits,
    /// A slot whose zero stride entries `slot_reset` owes until its write ends (`write_slot`).
    stride_owed: Option<u32>,
    /// Copies of unordered views to write back after the op (device addresses of the copy, of its
    /// snapshot and of the title bytes; bytes).
    exact_back: Vec<(u64, u64, u64, u64)>,
    /// Copies written back into title memory (`exact_write_back`).
    pub exact_backs: u64,
    /// Copies between depth textures and twins recorded at a use (`twin_bring`).
    pub twin_copies: u64,
    /// Copies of unaligned buffer views (`exact_copy_due`).
    pub exact_copies: u64,
    /// Live: the slots being written are ones picked by index (the Execute's resync, no table
    /// read names them).
    pub index_slots: bool,
    /// Slots not written as their words say (`slotwrite::Exit::Uncached`, a retry come due, a
    /// slot whose image went): Live forgets their words, so the next write of the same words is
    /// not skipped.
    pub uncache: Vec<u64>,
    /// Slots to be written again from title memory at the next Execute (`Live`): the slots of an
    /// image that went under them (its pages changed, an image with more levels replaced it) and
    /// retries come due. boxon-gpu-vk sends a slot only when the title writes it
    /// (`descriptor::sent`), so nothing else would send these again.
    pub retry_slots: Vec<u64>,
    /// Slots left null for a cause that can pass (`slotwrite::Exit::Retry`), and when each is
    /// written again (`take_retry_slots`).
    pub(crate) slot_retry: backoff::Backoff,
    /// Slots nulled because the placed texture they showed was superseded (`supersede_placed`):
    /// Live takes their words out of its cache and remembers them (`Live::stale_words`).
    pub superseded: Vec<u64>,
    /// Slot rewrites vkback started itself (remade.rs).
    pub remade: remade::Remade,
    img_slots: HashMap<u64, Vec<u32>>,
    pub placed_gone: u64,
    /// Placed textures filled again from a lower level for a view that starts lower (`hold_from`).
    pub held_refills: u64,
    /// Images made from a level other than 0 (`Img::base`), and replaced for a view that starts lower.
    pub base_images: u64,
    pub base_replaced: u64,
    /// Diagnostic: placed views at address 0, of them answered by a target registered at 0, and
    /// targets registered at 0.
    pub at_zero: (u64, u64, u64),
    /// Texture SRVs made with a ResourceMinLODClamp above their first level (`write_view`).
    pub min_lod_views: u64,
    /// Our root buffers: the stride table (t255) and a zeroed buffer.
    pub(crate) zero_buf: Option<Buf>,
    pub(crate) strides: Option<Buf>,
    /// Pass E: the host top levels' device addresses by table entry (set 0 binding 7, `layout::SET0_RTAS`;
    /// keys in t255 at `TLAS_KEYS`), kept by hwrt.rs in submission order.
    pub(crate) tlas_addrs: Option<Buf>,
    /// Live (`use_direct_descriptors`): the slot store, the host copy of the descriptor buffers
    /// and the stride table whose changed blocks each submission's slot update writes into the
    /// device's buffers (slotstore.rs, contract C4).
    pub(crate) slots: Option<std::sync::Arc<slotstore::Store>>,
    pub(crate) buffers: HashMap<u64, (u64, u64)>,
    /// slot address -> title address of the buffer view there.
    pub(crate) view_addr: slotcache::Paged<u64>,
    /// View heap slot of the first view over title memory (`flatviews.rs`; user word 0x100).
    pub(crate) mem_base: u32,
    pub pstate: pipestate::Counts,
    last_vb_slots: Vec<u32>,
    last_vb_floats: u32,
    pub(crate) cb: Option<vk::CommandBuffer>,
    pub(crate) ended: Vec<vk::CommandBuffer>,
    attach_views: Vec<vk::ImageView>,
    buffer_views: Vec<vk::BufferView>,
    /// Every vkCmd* of the backend's own command buffers: straight to Vulkan, or taped for the recording threads (tape.rs).
    pub(crate) vk: tape::Tape,
    pub(crate) signatures: HashMap<u64, IndirectKind>,
    pub(crate) scratch: Option<Buf>,
    pub(crate) scratch_next: u64,
    pub(crate) clamp: (vk::Pipeline, vk::PipelineLayout),
    /// The clamp's report of records it changed (clampreport.rs) and the ops' tags.
    clamp_rep: Option<dev::Buf>,
    /// The past-the-window count shaders write and its value at the last report (`flatviews.rs`).
    flat_past: Option<dev::Buf>,
    /// `XUMA_MATTRACK`: the material tracker's per-draw side (mattrack.rs).
    mattrack: mattrack::DrawTrack,
    flat_past_seen: u32,
    /// Per entry of the count's per-shader table: its count at the last report.
    flat_past_counts: Vec<u32>,
    pub(crate) clamp_tags: clampreport::Tags,
    /// The live present count (set by live.rs at each present): the frame in reports.
    pub(crate) present_no: u64,
    /// Live: the GPU detile pass (title memory runs to a linear buffer).
    detile: (vk::Pipeline, vk::PipelineLayout),
    /// Live: translation jobs not done, by key (xlate.rs).
    translating: xlate::Jobs,
    /// Detile runs by texture shape, flat and row-factored, and the row-factored pass (fill.rs).
    runs: fill::RunCaches,
    /// Live: textures filled by the GPU from title memory (and refreshed that way).
    pub gpu_filled: u64,
    /// Live: GPU fills with byte runs (buffer copies for runs off 4 bytes, `fill::byte_runs`) and those runs.
    pub byte_run_fills: (u64, u64),
    /// Rect lists (topology 17): the fourth corner of each rectangle, computed into `rect_buf`.
    rect: (vk::Pipeline, vk::PipelineLayout),
    /// Writes changed bytes of unordered-view copies back (`exact_write_back`, shaders/writeback.comp).
    writeback: (vk::Pipeline, vk::PipelineLayout),
    /// The slot probe's pipeline, made at its first use (slotprobe.rs).
    slot_probe: vk::Pipeline,
    rect_buf: Option<Buf>,
    rect_next: u64,
    heap_samplers: Vec<vk::Sampler>,
    /// Render targets cleared or drawn to, in order of first touch.
    pub touched: Vec<u64>,
    pub issues: notes::Issues,
    pub dispatches: u64,
    pub indirects: u64,
    pub lost: bool,
    pub submits: u64,
    /// User word 0x106 (`USER_DISPATCH_THREADS_X`) of the dispatch being recorded: the threads
    /// along X that run, 0 for all of every group (boxon-gpu-vk `host_word`, `dispatch`).
    threads_x: u32,
    pub(crate) watch: Option<u64>,
    pub(crate) snap: Option<(u64, Vec<u8>)>,
    written: fx::FxSet<u32>,
    texback: texback::TexBack,
    pub slot_writes: (u64, u64),
    pub(crate) msdebug: Option<Buf>,
    mem_watch: HashMap<u64, Vec<u32>>,
    qpool: vk::QueryPool,
    pub(crate) qstats: bool,
    pub(crate) slot_dbg: HashMap<u32, String>,
    /// Watched ops saved so far (`watch_save`, VKB_WATCH_SAVE).
    watch_saved: u32,
    /// Batch many ops into one submit (VKB_BATCH): descriptor writes then also change what earlier recorded ops see.
    pub(crate) batch: bool,
    pub(crate) prev_pipe: u64,
    skip_pipes: HashSet<String>,
    /// `<shot>.probe`: the pixel history of the frame being probed (pixprobe.rs).
    pub(crate) probe: Option<pixprobe::Probe>,
    /// Pipelines of the ray-tracing structure builder (boxon-gpu-vk's decision, `Call::PipelineBuilder`).
    pub(crate) builders: HashSet<u64>,
    /// Compute shader hashes whose pipelines are dropped (VKB_NO_RTBUILD: the structure builder).
    pub skip_hashes: HashSet<String>,
    cur_seq: u64,
    pub draws: u64,
    /// Live: the GPU clock (100 MHz) for timestamp query results, set before each resolve.
    pub gpu_clock: u64,
    /// Live: timestamps written at record time that are written again once the GPU has run them
    /// (address, kind 1 GPU clock / 2 system clock, count, stride), as the D3D12 path writes
    /// them when the list has run. Taken by the live driver after each submission.
    pub stamps: Vec<(u64, u8, u32, u64)>,
    /// The pipeline `build_pipeline` is building.
    building: u64,
    pub live: bool,
    /// Live: textures filled from title memory, refreshed in turns at presents (the title streams
    /// and decodes into them after creation): id, key, hash of the last contents.
    tex_keys: BTreeMap<u64, (frame::texture::TexKey, u64)>,
    /// Live: the description of each GPU-filled texture, kept for its refills.
    fill_info: HashMap<u64, std::sync::Arc<frame::texture::TextureInfo>>,
    refresh_at: u64,
    pub refreshed: (u64, u64),
    /// Contract C9 evidence counters (`c9ev.rs`).
    pub c9: c9ev::C9Evidence,
    /// GPU writes of title memory recorded in the open batch (title address, length): C9 evidence
    /// for fills placed ahead of them (cleared at each submission's serial).
    pub(crate) batch_gpu_writes: Vec<(u64, u64)>,
    /// Live: the textures filled from title memory that the PE side's write reports mark dirty
    /// (`texwatch`); only those are filled again (`VKB_TEX_POLL=1`: the old turns at presents).
    pub texw: texwatch::TexWatch,
    tex_poll: bool,
    /// Live: image clears, uploads and GPU fills, recorded here instead of a submit and an idle
    /// wait each; submitted ahead of the next batch (`flush_setup`, `submit`).
    setup: Option<vk::CommandBuffer>,
    setup_ops: u32,
    setup_temps: Vec<Buf>,
    /// Fills of the setup job, recorded at its end in two phases (`take_setup`), and their bytes.
    setup_fills: Vec<FillWork>,
    setup_bytes: u64,
    /// Temporary buffers of submitted setup work, freed once the timeline passes the serial.
    inflight_temps: Vec<(u64, Vec<Buf>)>,
    /// Live: textures by console tiling (linear, swizzled, XOR host-rendered, other, XOR from title memory) at creation.
    pub tex_tiling: [u64; 5],
    /// Live: linear textures bound in place over title memory (`VKB_LINEAR_INPLACE=0`: filled).
    linear_inplace: bool,
    pub tex_in_place: u64,
    /// Of those, with levels, layers or depth (E3 S5).
    pub in_place_shapes: u64,
    /// Why the PE side noted each 64 KiB block written last (C8 diagnosis; refresh.rs).
    pub(crate) write_origin: HashMap<u64, u16>,
    /// C8 errors by the origin mask of their note (all of them, not only the first said).
    pub conflict_origins: std::collections::BTreeMap<u16, u64>,
    /// The pipeline cache (saved under ~/.cache/boxon/vkback, `pipejob`), and when it was last
    /// saved with how many pipelines built then.
    pcache: vk::PipelineCache,
    pcache_path: Option<PathBuf>,
    /// Why the shared pipeline cache is neither loaded nor saved in this run (capture tools), if it isn't.
    pcache_off: Option<&'static str>,
    pcache_saved: (std::time::Instant, usize),
    /// Live: pipelines made by workers (`pipejob`): queued ones by object, failures, the per-frame
    /// wait budget and what this frame waited.
    workers: Option<pipejob::Workers>,
    making: HashMap<u64, (u64, PartPipe)>,
    making_n: u64,
    pipe_failed: HashMap<u64, String>,
    /// Pipelines the driver refused with the rectangle geometry stage: made again without it, as
    /// boxon-gpu-vk pipeline/host.rs:838-845 does (`if made.is_err() && rect_gs.is_some()`).
    rect_refused: HashSet<u64>,
    /// Live: the compile hold and the game window's presenter (`pipewait`).
    hold: pipewait::Hold,
    /// The shader store (`shaderstore`): recording what draws use, and its warm-up.
    pub sstore: shaderstore::Store,
    /// Live: pipelines queued for the workers, draws/dispatches dropped while theirs was being made.
    pub pipe_stats: (u64, u64),
    /// CPU time per category (seconds, calls): VKB timing breakdown.
    /// CPU time per label: keyed by the label's address (a string compare per sample was a
    /// measurable cost at a million samples a second); labels are merged by text in the report.
    pub prof: std::cell::RefCell<crate::lat::Snap>,
    /// High-frequency count-only labels flushed into `prof` when inspected.
    pub(crate) hot_counts: crate::lat::HotCounts,
    /// Labels timed lately that no enclosing label has claimed yet, as (start, length) in ns on the
    /// profile clock (`pf_span`): what gives each label its own time.
    prof_open: std::cell::RefCell<Vec<(u64, u64)>>,
    /// The descriptor bytes of an Execute's index slots, made on a helper thread (`descjob`).
    aside: std::cell::RefCell<descjob::Aside>,
    ts_pool: vk::QueryPool,
    pub(crate) ts_n: u32,
    /// GPU op-class timeline: (query, label, command buffer generation).
    mk_pool: vk::QueryPool,
    pub(crate) marks: Vec<(u32, &'static str, u64)>,
    pub(crate) cb_gen: u64,
    /// Precise sync (default when batched; VKB_SYNC=global restores a barrier after every writing op).
    pub(crate) precise: bool,
    /// Live (`use_direct_descriptors`): descriptors and strides are written by the CPU into the
    /// slot store (`slots`) when the op that needs them is recorded, as the D3D12 path writes its
    /// shader-visible heap at record time, and reach the device's buffers with the submission's
    /// slot update; no staging copies per epoch, no epoch prologues, and the title's barriers are
    /// recorded in line.
    pub(crate) direct: bool,
    /// Live: command buffers of an Execute on their way to the submission thread, and the serial
    /// the submission signals (`flush_held`).
    held: std::cell::RefCell<(Vec<vk::CommandBuffer>, u64)>,
    /// C9-10 slot scopes of the held command buffers: (position in `held.0` where a scope begins,
    /// the update of the scope before it: its round's ticket and what was gathered on the renderer).
    held_cuts: std::cell::RefCell<Vec<crate::descjob::SlotCut>>,
    /// C9-10: ops recorded in the current slot scope (a slot change after one opens a new scope).
    pub(crate) scope_ops: u64,
    /// C9-10: the last job of each slot (its hash), across submissions.
    pub(crate) slot_last: crate::fx::HashMap<u64, u64>,
    /// C9-10: scope cuts of the command buffers in `ended` (positions in `ended`).
    pub(crate) slot_cuts: Vec<crate::descjob::SlotCut>,
    held_failed: std::cell::Cell<bool>,
    /// The submission thread (`start_submitter`).
    pub(crate) submitter: Option<Submitter>,
    /// Live: the pipeline warm-up list (`warm`), and pipelines it started not yet drawn with.
    warm: Option<warm::Warm>,
    warm_started: HashSet<u64>,
    /// Pipelines the title created that the warm-up starts, with their key, before the backend
    /// object exists (Live makes objects at their first use).
    warm_infos: HashMap<u64, ([u8; 16], PipelineInfo)>,
    /// Pipeline objects put into `pipelines` by the warm-up (kept at the first use if the key
    /// matches).
    warm_inserted: HashSet<u64>,
    /// Latency trace (`lat`): timestamp queries around each merged submission, (serial, first
    /// query) not read yet, and the two command buffers of each, freed once done.
    lat_pool: vk::QueryPool,
    lat_next: std::cell::Cell<u32>,
    lat_pending: std::cell::RefCell<Vec<(u64, u32, [vk::CommandBuffer; 2])>>,
    fill_clock: fillgpu::FillClock,
    /// Precise: a global barrier is due before the next op (title barrier, copy, internal write).
    pub(crate) need_barrier: bool,
    /// Precise: the previous op was a copy or an internal write; barrier before the next op.
    pub(crate) after_barrier: bool,
    /// Precise: images drawn to or cleared since the last barrier (D3D12 orders those without barriers).
    pub(crate) att_written: HashSet<u64>,
    clear_att: Option<u64>,
    /// Precise: descriptor slots read by ops of the current epoch / by the op being set up.
    epoch_reads: fx::FxSet<u64>,
    cur_reads: fx::FxSet<u64>,
    /// A descriptor write hits a slot an op of this epoch already read: start a new epoch.
    pub(crate) conflict: bool,
    /// Descriptor copies (staging ring -> descriptor buffers) applied at the start of the epoch.
    pub(crate) epoch_copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    /// Indirect-argument clamps (push constants) run in the epoch prologue.
    pub(crate) epoch_clamps: Vec<[u8; 32]>,
    /// Direct mode: the open command buffer with this epoch's clamps (sync.rs `clamp_prologue`).
    pub(crate) clamp_pro: Option<vk::CommandBuffer>,
    /// Direct mode: root UAV VAs bound after `clamp_pro` opened, for selective indirect overlap splitting.
    pub(crate) pro_root_uavs: Vec<u64>,
    /// C9.2/C9.5 (closure C3): an op recorded since the clamp prologue opened runs a program that may
    /// store to memory (its `stores` mask, or unknown): a later clamp cannot read its record early.
    pub(crate) pro_stores: bool,
    /// Precise: narrow barrier source scopes to the stages that ran since the last barrier (VKB_NARROW=0 off).
    pub(crate) narrow: bool,
    /// Stages and write accesses of work recorded since the last barrier.
    pub(crate) since: (vk::PipelineStageFlags2, vk::AccessFlags2),
    /// Ops recorded in the current epoch body.
    pub(crate) body_ops: u32,
    /// Precise: keep one dynamic-rendering pass across consecutive draws to the same targets (VKB_MERGE_PASS=0 off).
    pub(crate) merge_pass: bool,
    pub(crate) pass_open: Option<(Vec<TargetRef>, Option<TargetRef>, vk::Extent2D)>,
    pub(crate) bound: (vk::CommandBuffer, [vk::Pipeline; 2], [vk::PipelineLayout; 2]),
    pub(crate) marks_on: bool,
    /// Per mark: (pipeline, list number, pass number) of the profiled frame (gpuprof.rs).
    mark_tags: Vec<(u64, u32, u32)>,
    /// gpuprof.rs: list and pass numbering of the profiled frame.
    prof_tags: gpuprof::ProfTags,
    /// gpuprof.rs: the profiled frame's indirect ops (pipeline, scratch slot offset, kind code), so
    /// the report can give the clamped argument sizes per pipeline.
    prof_indirect: Vec<(u64, u64, u32)>,
    /// The per-format clear value conversion (clear.rs `color_value`) on; `VKB_CLEAR_CONVERT=0` turns it
    /// off (A/B; s1 switched it within one run through a `<shot>.convert` trigger since removed).
    /// Owner: correctness/sentinel agent. Removed once a run on main with it on has shown nothing
    /// that needs the float bits back (the c5/c5b losses were a build confound, correctness.md).
    pub clear_convert: bool,
    pub sync_stats: SyncStats,
}

/// Counters of the precise sync mode.
#[derive(Default, Debug, Clone)]
pub struct SyncStats {
    pub epochs: u64,
    pub conflict_epochs: u64,
    pub barriers: u64,
    pub title_barriers: u64,
    pub title_barriers_skipped: u64,
    pub title_syncs: u64,
    pub attachment_barriers: u64,
    pub copy_barriers: u64,
    pub merged_draws: u64,
    pub skipped_prologues: u64,
    pub narrow_barriers: u64,
    pub ops: u64,
    /// ExecuteIndirect argument clamps, and the prologue command buffers that hold them (direct mode).
    pub clamps: u64,
    pub clamp_prologues: u64,
    /// `VKB_CLAMP_VERIFY=1`: in-line checks of indirect dispatches' records (sync.rs `verify_clamp`).
    pub clamp_verifies: u64,
    /// C9-10: slot scopes opened inside submissions (a slot changed after ops that read it).
    pub slot_scopes: u64,
    /// Closure C3: clamps put at their own op because an op since the prologue may store.
    pub clamp_splits: u64,
    pub(crate) pending: sync::SyncScopes,
}

impl VulkanBackend {
    pub fn new(cfg: Config) -> Result<VulkanBackend, String> {
        crate::tick::calibrate();
        Self::with_dev(cfg, Dev::new()?, None)
    }

    pub fn with_dev(cfg: Config, d: Dev, tm: Option<tmem::TitleMemory>) -> Result<VulkanBackend, String> {
        // VKB_VALDUMP: the intermediate-value buffer, before any pipeline is made (valdump.rs).
        valdump::init(&d);
        let host_path = cfg.capture.join("host.bin");
        // Live (no capture): no host.bin, the index is empty.
        let host = if host_path.exists() { hostbin::index(&host_path).map_err(|e| format!("host.bin: {e}"))? } else { HostIndex { packed: false, textures: vec![] } };
        let n = cfg.heap_slots;
        let e = |x: vk::Result| format!("vulkan: {x}");
        unsafe {
            let layout = layout::make(&d, n)?;
            let [l0, _] = layout.sets;
            let dbx = ash::ext::descriptor_buffer::Device::new(&d.instance, &d.dev);
            let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            d.instance.get_physical_device_properties2(d.phys, &mut p2);
            let dsz = [
                props.sampled_image_descriptor_size as u64,
                props.storage_image_descriptor_size as u64,
                props.uniform_texel_buffer_descriptor_size as u64,
                props.storage_texel_buffer_descriptor_size as u64,
                props.storage_buffer_descriptor_size as u64,
                props.storage_buffer_descriptor_size as u64,
                props.uniform_buffer_descriptor_size as u64,
            ];
            let sampler_size = props.sampler_descriptor_size as u64;
            let boff: Vec<u64> = (0..7).map(|i| dbx.get_descriptor_set_layout_binding_offset(l0, i)).collect();
            let size0 = dbx.get_descriptor_set_layout_size(l0);
            // Whole blocks of the slot store (slotstore.rs): a slot update carries blocks. TRANSFER_SRC:
            // the store is loaded from them (`use_direct_descriptors`).
            let whole = |n: u64| n.next_multiple_of(slotstore::BLOCK);
            let dbuf0 = d.buffer(umem::budget::Account::Descriptor, whole(size0), vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, false)?;
            let dbuf1 = d.buffer(umem::budget::Account::Descriptor, whole(2048 * sampler_size), vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, false)?;
            desccheck::set_bases(dbuf0.addr, dbuf1.addr);
            let stage = d.buffer(umem::budget::Account::Staging, STAGE_SIZE, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
            let mut tl = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let timeline = d.dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl), None).map_err(e)?;
            // umem's sparse unbinds wait for this timeline at the last value submitted (`dev::submit_on`).
            if let Some(m) = &d.keep {
                m.set_reader_timeline(timeline); m.reader_reserve(1); // work recorded before the first submission signals 1 (`bump_serial`)
                umem::register_frame_pacing_renderer(); // it publishes completed frames (`retire`): Present is paced on it (C6)
            }
            let (set_layouts, pipe_layout) = (layout.sets, layout.pipe);
            let samplers: Vec<vk::Sampler> = vec![];
            let mesh = ash::ext::mesh_shader::Device::new(&d.instance, &d.dev);
            // The registry watches the ledger from the renderer's start, not from its first object: a
            // change the title makes before the first registration, ahead of the events the renderer
            // has handled, must be pending when that object is made (T6 behind the title).
            umem::derived::advance(0);
            // Pass E: acceleration structures only with `BOXON_HW_RT=1` on a device umem made with them.
            let accel = (hwrt::requested() && d.keep.as_ref().is_some_and(|m| m.has_ray_tracing())).then(|| ash::khr::acceleration_structure::Device::new(&d.instance, &d.dev));
            let marker = crumbs::make(&d);
            let vk = tape::Tape::new(tape::Fns { dev: d.dev.clone(), m5: d.m5.clone(), mesh, dbx: dbx.clone(), accel, marker }, d.pool, d.family);
            let mut be = VulkanBackend {
                status: vec![],
                list_start: (0, 0, 0, BTreeMap::new()),
                d,
                cfg,
                host,
                host_path,
                set_layouts,
                pipe_layout,
                dbx,
                dsz,
                null_blobs: [Blob::new(0); 7],
                sampler_size,
                boff,
                dbuf0,
                dbuf1,
                stage,
                stage_head: 0,
                pending: vec![],
                dirty: true,
                timeline,
                serial: 0,
                frame_ends: std::collections::VecDeque::new(),
                done_serial: 0,
                inflight: vec![],
                samplers,
                images: HashMap::new(),
                graveyard: vec![],
                hwrt: None,
                hwrt_refused: false,
                hwrt_builder_dispatches: 0,
                retired: vec![],
                attach_cache: HashMap::new(),
                arena: Default::default(),
                arena_of: HashMap::new(),
                arena_buf_pieces: HashMap::new(),
                twin_indexed: Default::default(),
                arena_past: Default::default(),
                fill_ring: None,
                fill_zeros: None,
                life: Default::default(),
                run_ring: None,
                upload_ring: None,
                cpu_uploads: (0, 0),
                sampler_cache: HashMap::new(),
                sampler_epoch: 0,
                img_blobs: HashMap::new(),
                views: HashMap::new(),
                views_of: HashMap::new(),
                nulls: HashMap::new(),
                pipelines: HashMap::new(),
                built: HashMap::new(),
                heaps: HashMap::new(),
                view_heaps: Vec::new(),
                tm,
                tex: None,
                placed_ids: HashMap::new(),
                placed_next: 0,
                targets_at: BTreeMap::new(),
                target_ids: HashMap::new(),
                in_place: HashMap::new(),
                derived: derived::Owners::default(),
                attach_of: HashMap::new(),
                placed_at: BTreeMap::new(),
                held_from: HashMap::new(),
                shown: Default::default(),
                kept_shown: HashMap::new(),
                placed_keys: HashMap::new(),
                slot_img: Vec::new(),
                slot_why: Vec::new(),
                mt_null_view: false,
                lazy: HashMap::new(),
                naming: HashMap::new(),
                unnamed: HashMap::new(),
                frame_no: 0,
                reclaimed: Default::default(),
                pool_trimmed: std::time::Instant::now(),
                let_go: (0, 0),
                twins: HashMap::new(),
                twin_slots: HashMap::new(),
                exact: exact::Homes::default(),
                exact_buf: None,
                buffer_slots: crate::slotcache::SlotBits::new(SLOT_STRIDES_COUNT),
                read_hooks: crate::slotcache::SlotBits::new(SLOT_STRIDES_COUNT),
                image_slots: crate::slotcache::SlotBits::new(SLOT_STRIDES_COUNT),
                non_null_slots: crate::slotcache::SlotBits::new(SLOT_STRIDES_COUNT),
                stride_owed: None,
                exact_back: Vec::new(),
                exact_backs: 0,
                exact_copies: 0,
                twin_copies: 0,
                index_slots: false,
                uncache: vec![],
                retry_slots: vec![],
                slot_retry: Default::default(),
                superseded: vec![],
                remade: Default::default(),
                img_slots: HashMap::new(),
                held_refills: 0,
                base_images: 0,
                base_replaced: 0,
                at_zero: (0, 0, 0),
                placed_gone: 0,
                min_lod_views: 0,
                zero_buf: None,
                strides: None,
                tlas_addrs: None,
                slots: None,
                buffers: HashMap::new(),
                view_addr: Default::default(),
                mem_base: n.min(RAW_TWIN - flatviews::SLOTS - 1),
                rec: listrec::ListRec::new(),
                pstate: Default::default(),
                last_vb_slots: vec![],
                last_vb_floats: 0,
                cb: None,
                ended: vec![],
                attach_views: vec![],
                buffer_views: vec![],
                vk,
                signatures: HashMap::new(),
                scratch: None,
                scratch_next: 0,
                clamp: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                clamp_rep: None,
                flat_past: None,
                mattrack: Default::default(),
                flat_past_seen: 0,
                flat_past_counts: Vec::new(),
                clamp_tags: clampreport::Tags::default(),
                present_no: 0,
                detile: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                translating: Default::default(),
                runs: Default::default(),
                byte_run_fills: (0, 0),
                gpu_filled: 0,
                rect: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                writeback: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                slot_probe: vk::Pipeline::null(),
                rect_buf: None,
                rect_next: 0,
                heap_samplers: vec![],
                touched: vec![],
                issues: BTreeMap::new(),
                dispatches: 0,
                threads_x: 0,
                indirects: 0,
                lost: false,
                submits: 0,
                qpool: vk::QueryPool::null(),
                qstats: crate::envc!("VKB_STATS").is_ok(),
                snap: None,
                written: Default::default(),
                texback: Default::default(),
                slot_writes: (0, 0),
                msdebug: None,
                mem_watch: HashMap::new(),
                // VKB_WATCH_PIPELINE=<hex id>: dumps the push words of that pipeline's draws and
                // dispatches, and notes slot views for the dump. Owner: vkback (greenfield/main).
                // Reason: debugging one pass's bindings. Remove once the world renders as on the
                // D3D12 path and per-draw diffs (rule 8) replace hand dumps.
                watch: crate::envc!("VKB_WATCH_PIPELINE").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()),
                slot_dbg: HashMap::new(),
                watch_saved: 0,
                batch: crate::envc!("VKB_SYNC_OPS").is_err(),
                prev_pipe: 0,
                probe: None,
                skip_pipes: crate::envc!("VKB_SKIP_FILE").ok().and_then(|f| std::fs::read_to_string(f).ok()).map(|t| skiplist::parse(&t)).unwrap_or_default(),
                cur_seq: 0,
                draws: 0,
                gpu_clock: 0,
                stamps: Vec::new(),
                building: 0,
                live: false,
                tex_keys: BTreeMap::new(),
                fill_info: HashMap::new(),
                refresh_at: 0,
                texw: Default::default(),
                tex_poll: crate::envc!("VKB_TEX_POLL").is_ok_and(|v| v == "1"),
                setup: None,
                setup_ops: 0,
                setup_temps: vec![],
                setup_fills: vec![],
                setup_bytes: 0,
                inflight_temps: vec![],
                tex_tiling: [0; 5],
                linear_inplace: crate::envc!("VKB_LINEAR_INPLACE").map_or(true, |v| v != "0"),
                tex_in_place: 0,
                in_place_shapes: 0,
                write_origin: HashMap::default(),
                conflict_origins: Default::default(),
                pcache: vk::PipelineCache::null(),
                pcache_path: None,
                pcache_off: None,
                pcache_saved: (std::time::Instant::now(), 0),
                workers: None,
                making: HashMap::new(),
                making_n: 0,
                pipe_failed: HashMap::new(),
                rect_refused: Default::default(),
                hold: pipewait::Hold::new(),
                sstore: Default::default(),
                pipe_stats: (0, 0),
                refreshed: (0, 0),
                c9: Default::default(),
                batch_gpu_writes: Vec::new(),
                skip_hashes: HashSet::new(),
                builders: HashSet::default(),
                prof: Default::default(),
                hot_counts: Default::default(),
                prof_open: Default::default(),
                aside: Default::default(),
                ts_pool: vk::QueryPool::null(),
                ts_n: 0,
                mk_pool: vk::QueryPool::null(),
                marks: vec![],
                cb_gen: 0,
                direct: false,
                held: Default::default(),
                held_cuts: Default::default(),
                scope_ops: 0,
                slot_last: Default::default(),
                slot_cuts: Vec::new(),
                held_failed: Default::default(),
                submitter: None,
                warm: None,
                warm_started: HashSet::new(),
                warm_infos: HashMap::new(),
                warm_inserted: HashSet::new(),
                lat_pool: vk::QueryPool::null(),
                lat_next: Default::default(),
                lat_pending: Default::default(),
                fill_clock: Default::default(),
                precise: crate::envc!("VKB_SYNC_OPS").is_err() && crate::envc!("VKB_SYNC").map_or(true, |v| v != "global"),
                need_barrier: false,
                after_barrier: false,
                att_written: HashSet::new(),
                clear_att: None,
                epoch_reads: Default::default(),
                cur_reads: Default::default(),
                conflict: false,
                epoch_copies: vec![],
                epoch_clamps: vec![],
                clamp_pro: None,
                pro_root_uavs: Vec::new(),
                pro_stores: false,
                narrow: crate::envc!("VKB_NARROW").map_or(true, |v| v != "0"),
                since: (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                body_ops: 0,
                merge_pass: crate::envc!("VKB_MERGE_PASS").map_or(true, |v| v != "0"),
                pass_open: None,
                bound: (vk::CommandBuffer::null(), [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]),
                marks_on: crate::envc!("VKB_MARKS").map_or(true, |v| v != "0"),
                mark_tags: vec![],
                prof_tags: gpuprof::ProfTags::default(),
                prof_indirect: vec![],
                clear_convert: crate::envc!("VKB_CLEAR_CONVERT").map_or(true, |v| v != "0"),
                sync_stats: SyncStats::default(),
            };
            be.mk_pool = be.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(MK_CAP), None).map_err(|e| format!("timestamp pool: {e}"))?;
            let mp = be.mk_pool;
            be.d.one_shot(|cb| be.d.dev.cmd_reset_query_pool(cb, mp, 0, MK_CAP))?;
            be.ts_pool = be.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(TS_CAP), None).map_err(|e| format!("timestamp pool: {e}"))?;
            let tp = be.ts_pool;
            be.d.one_shot(|cb| be.d.dev.cmd_reset_query_pool(cb, tp, 0, TS_CAP))?;
            if be.qstats {
                let flags = vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS | vk::QueryPipelineStatisticFlags::TASK_SHADER_INVOCATIONS_EXT | vk::QueryPipelineStatisticFlags::MESH_SHADER_INVOCATIONS_EXT;
                be.qpool = be.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::PIPELINE_STATISTICS).query_count(1).pipeline_statistics(flags), None).map_err(|e| format!("query pool: {e}"))?;
            }
            be.pcache_path = if crate::envc!("VKB_NO_PIPELINE_CACHE").ok().map(std::ffi::OsStr::new).is_some() { None } else { pipejob::cache_path(&be.d.instance.get_physical_device_properties(be.d.phys)) };
            be.pcache_off = pipejob::cache_skip_reason(std::env::var("MESA_VK_TRACE").ok().as_deref(), std::env::var("ENABLE_VULKAN_RENDERDOC_CAPTURE").ok().as_deref());
            let (cache, how) = pipejob::load_cache(&be.d.dev, be.pcache_path.as_ref(), be.pcache_off);
            be.pcache = cache;
            match how {
                pipejob::CacheLoad::Empty => {}
                pipejob::CacheLoad::Loaded(n) => eprintln!("vkback: pipeline cache loaded: {:.1} MB", n as f64 / 1048576.0),
                pipejob::CacheLoad::TooBig(n) => {
                    let ex = format!("{:.1} MB > {} MB: {:?}", n as f64 / 1048576.0, pipejob::MAX_CACHE_BYTES >> 20, be.pcache_path);
                    eprintln!("vkback: pipeline cache not loaded (over the size limit): {ex}");
                    be.note("pipeline cache not loaded (over the size limit)", || ex);
                }
                pipejob::CacheLoad::Skipped(r) => {
                    eprintln!("vkback: pipeline cache neither loaded nor saved: {r}");
                    be.note("pipeline cache neither loaded nor saved (capture tool)", || r.to_owned());
                }
            }
            be.budget_caps();
            be.setup_root_buffers()?;
            Ok(be)
        }
    }

    /// t255, the zeroed buffer, and the views over title memory (`flatviews.rs`).
    fn setup_root_buffers(&mut self) -> Result<(), String> {
        self.null_fill()?;
        let dz = self.d.buffer(umem::budget::Account::Other("zeros"), 16 << 20, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, dz.buf, 0, vk::WHOLE_SIZE, 0) })?;
        self.zero_buf = Some(dz);
        // Device-local: entries are written in command order through the staging copies (a CPU write would race recorded ops).
        let st = self.d.buffer(umem::budget::Account::Descriptor, SLOT_STRIDES_BYTES.next_multiple_of(slotstore::BLOCK), vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, false)?;
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, st.buf, 0, vk::WHOLE_SIZE, 0) })?;
        // Pass E: the heap RTAS buffer and its descriptor at set 0 binding 7 (written once; entries in
        // command order by hwrt.rs). Entry 0 is the empty top level once hardware RT makes it.
        let tb = self.d.buffer(umem::budget::Account::RtStructure, u64::from(boxon_vkshader::emit::TLAS_TABLE_ENTRIES) * 8, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false)?;
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, tb.buf, 0, vk::WHOLE_SIZE, 0) })?;
        let blob = self.buf_blob(4, tb.addr, tb.size, vk::Format::UNDEFINED);
        let off = unsafe { self.dbx.get_descriptor_set_layout_binding_offset(self.set_layouts[0], crate::layout::SET0_RTAS) };
        unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), self.stage.ptr, blob.len()) };
        let (sb, db, n) = (self.stage.buf, self.dbuf0.buf, blob.len() as u64);
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: 0, dst_offset: off, size: n }]) })?;
        self.tlas_addrs = Some(tb);
        let bar = crate::envc!("VKB_ROOT_VRAM").map_or(true, |v| v != "0");
        let scratch = (bar.then(|| self.d.buffer_bar(umem::budget::Account::Other("scratch slots"), SCRATCH_SLOTS * 64, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER).ok()).flatten()).map_or_else(|| self.d.buffer(umem::budget::Account::Other("scratch slots"), SCRATCH_SLOTS * 64, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER, true), Ok)?;
        self.scratch = Some(scratch);
        unsafe {
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/clamp.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
            let pl = self.d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(|e| e.to_string())?;
            // The report buffer's address as the shader's specialization constants 0 and 1 (clampreport.rs).
            let rep = self.d.buffer_readback(umem::budget::Account::Other("clamp report"), clampreport::BYTES, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            std::ptr::write_bytes(rep.ptr, 0, clampreport::BYTES as usize);
            let words = [rep.addr as u32, (rep.addr >> 32) as u32];
            let entries = [vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4), vk::SpecializationMapEntry::default().constant_id(1).offset(4).size(4)];
            let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let spec = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
            self.clamp_rep = Some(rep);
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&spec)).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.clamp = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/rect.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.rect = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/writeback.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.writeback = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/detile.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
            let pl2 = self.d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl2);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.detile = (p, pl2);
            self.runs.rows_pipe = self.make_detile_rows(pl2)?;
        }
        self.rect_buf = Some(self.d.buffer(umem::budget::Account::Other("rects"), RECT_SLOTS * RECT_SLOT, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER, false)?);
        self.strides = Some(st);
        self.write_flat_views();
        Ok(())
    }

    /// `binding`: 2 UTB, 3 STB, 4/5 SSBO, 6 UBO. `addr` 0 gives the null descriptor.
    fn buf_blob(&self, binding: u32, addr: u64, range: u64, format: vk::Format) -> Blob {
        descjob::buf_blob(&self.dbx, &self.dsz, binding, addr, range, format)
    }

    fn sampler_blob(&self, s: vk::Sampler) -> Blob {
        let mut out = Blob::new(self.sampler_size);
        let g = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLER).data(vk::DescriptorDataEXT { p_sampler: &s });
        unsafe { self.dbx.get_descriptor(&g, &mut out) };
        out
    }

    fn desc_off(&self, binding: u32, index: u32) -> u64 {
        self.boff[binding as usize] + u64::from(index) * self.dsz[binding as usize]
    }

    /// A write of descriptor or stride-table bytes the GPU sees in command order: with direct
    /// descriptors through the slot store and the next submission's slot update, else copied from
    /// staging before the next op.
    fn queue_write(&mut self, buf: vk::Buffer, off: u64, bytes: &[u8]) {
        if self.direct {
            // An Execute's slots made aside: behind the helper's jobs, in order (`descjob`).
            if self.collecting() {
                if let Some(sel) = self.sel_of(buf) {
                    let mut data = [0u8; DESC_MAX];
                    data[..bytes.len()].copy_from_slice(bytes);
                    self.desc_job(descjob::Job::Bytes { sel, len: bytes.len() as u8, off, data });
                    return;
                }
            }
            // (As `run_job`'s check, for the bytes written without a job: image and sampler
            // descriptors, audit A0.)
            if self.aside_in_flight() {
                let (index_slots, in_list) = (self.index_slots, self.cb.is_some());
                self.note("descriptor bytes written on the renderer while a helper batch is in flight (order lost)", || format!("+{off:#x} len {}; index slots {index_slots}, in a list {in_list}", bytes.len()));
            }
            // Into the slot store: the next submission's slot update carries them (slotstore.rs).
            if let Some(sel) = self.sel_of(buf).filter(|_| self.slots.is_some()) {
                let mut data = [0u8; DESC_MAX];
                data[..bytes.len()].copy_from_slice(bytes);
                self.slot_scope_check(&descjob::Job::Bytes { sel, len: bytes.len() as u8, off, data });
                if let Some(store) = self.slots.as_ref() {
                    store.write(sel, off, bytes);
                }
                return;
            }
        }
        let mut data = [0u8; DESC_MAX];
        data[..bytes.len()].copy_from_slice(bytes);
        self.pending.push(PendingWrite { buf, off, data, len: bytes.len() as u8 });
    }

    fn queue_desc(&mut self, binding: u32, index: u32, blob: &[u8]) {
        // Past the binding's slots the bytes would land in the next binding or past the buffer:
        // not written, counted (desccheck.rs).
        if !desccheck::check_slot(binding, index, desc_counts(self.cfg.heap_slots)[binding as usize]) {
            return;
        }
        self.non_null_slots.insert(if index >= RAW_TWIN { index - RAW_TWIN } else { index });
        note_virtual_desc(index);
        let (buf, off) = (self.dbuf0.buf, self.desc_off(binding, index));
        self.queue_write(buf, off, blob);
    }

    /// Fills a whole descriptor array with one blob (initial state), through staging, immediately.
    fn fill_array(&mut self, binding: u32, count: u32, blob: &[u8]) -> Result<(), String> {
        let sz = blob.len() as u64;
        let total = u64::from(count) * sz;
        let base = self.boff[binding as usize];
        if blob.iter().all(|b| *b == 0) {
            let buf = self.dbuf0.buf;
            return self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, buf, base, total, 0) });
        }
        let chunk = (STAGE_SIZE / sz) * sz;
        let mut done = 0;
        while done < total {
            let n = chunk.min(total - done);
            for i in 0..(n / sz) {
                unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), self.stage.ptr.add((i * sz) as usize), sz as usize) };
            }
            let (sb, db) = (self.stage.buf, self.dbuf0.buf);
            self.one_shot_timed(|cb| unsafe { self.vk.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: 0, dst_offset: base + done, size: n }]) })?;
            done += n;
        }
        Ok(())
    }

    /// Every descriptor starts as a null descriptor (robustness2) so a read of a slot the replay never wrote returns 0
    /// instead of faulting the GPU; samplers start as a default sampler.
    fn null_fill(&mut self) -> Result<(), String> {
        let counts = desc_counts(self.cfg.heap_slots);
        for (b, &cnt) in counts.iter().enumerate() {
            let blob = if b < 2 { self.img_blob(b as u32, vk::ImageView::null()) } else { self.buf_blob(b as u32, 0, 0, vk::Format::UNDEFINED) };
            self.null_blobs[b] = blob;
            self.fill_array(b as u32, cnt, &blob)?;
        }
        self.desc_ctx_reset();
        let s = self.make_sampler(None, false)?;
        self.heap_samplers.push(s);
        let blob = self.sampler_blob(s);
        let sz = blob.len();
        let mut all = Vec::with_capacity(2048 * sz);
        for _ in 0..2048 {
            all.extend_from_slice(&blob);
        }
        unsafe { std::ptr::copy_nonoverlapping(all.as_ptr(), self.stage.ptr, all.len()) };
        let (sb, db) = (self.stage.buf, self.dbuf1.buf);
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: all.len() as u64 }]) })?;
        Ok(())
    }

    fn one_shot_timed(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<(), String> {
        self.flush_held();
        self.drain_submits();
        let t0 = crate::tick::Tick::now();
        let r = self.d.one_shot(f);
        self.pf("wait: one_shot submit+idle (image init/upload)", t0);
        r
    }

    /// Records setup work (image init, uploads, GPU fills): live, into the setup command buffer
    /// that goes ahead of the next batch, with a full barrier between pieces; otherwise one
    /// submission, waited for, as before.
    fn record_setup(&mut self, f: impl FnOnce(&Dev, vk::CommandBuffer)) -> Result<(), String> {
        if !self.live {
            return self.one_shot_timed(|cb| f(&self.d, cb));
        }
        let t0 = crate::tick::Tick::now();
        let cb = match self.setup {
            Some(cb) => cb,
            None => {
                let ta = crate::tick::Tick::now();
                // A setup buffer the GPU is done with, reset with its command-stream memory kept
                // (cbpool.rs), else a new one.
                let cb = self.vk.alloc_real()?;
                self.pf("rec:  setup command buffer allocated and begun", ta);
                self.setup = Some(cb);
                self.setup_ops = 0;
                cb
            },
        };
        // Before the first piece: earlier batches (which may still sample the old contents) are
        // done with the images. Pieces write different images (a clear only goes to an image no
        // fill covers), so no barrier between them; the fills' phases have theirs (`take_setup`).
        if self.setup_ops == 0 {
            self.barrier_all(cb);
        }
        f(&self.d, cb);
        self.setup_ops += 1;
        self.pf("rec: setup work (image init/upload/fills)", t0);
        Ok(())
    }

    pub fn pf(&self, k: &'static str, t0: impl crate::tick::Stamp) {
        let (d, end) = t0.span();
        self.pf_span_n(k, d, Some(end), 1);
    }

    pub fn pf_batch(&self, k: &'static str, t0: impl crate::tick::Stamp, count: u64) {
        if count > 0 {
            let (d, end) = t0.span();
            self.pf_span_n(k, d, Some(end), count);
        }
    }

    /// A profile count without time.
    pub fn pf_count(&self, k: &'static str) {
        self.pf_span_n(k, std::time::Duration::ZERO, None, 1);
    }

    /// Time from elsewhere (other threads, the GPU, a sum of pieces) under a label: counted in its total,
    /// no own time (it is not one span of this thread, so it cannot hold or be held by other labels).
    fn pf_add(&self, k: &'static str, d: std::time::Duration) {
        self.pf_span_n(k, d, None, 1);
    }

    /// `d` under label `k`; `end` (profile clock, `tick::Tick::ns`) when it is one span of this thread
    /// that just ended; its own time is `lat::own_time`.
    fn pf_span_n(&self, k: &'static str, d: std::time::Duration, end: Option<u64>, count: u64) {
        crate::selfread::attribute(k);
        let own = end.map_or(std::time::Duration::ZERO, |end| crate::lat::own_time(&mut self.prof_open.borrow_mut(), end, d));
        let mut p = self.prof.borrow_mut();
        // Few labels (about 80): a linear scan by address beats hashing the text; a hit moves one
        // place forward, so the per-op labels end up first.
        match p.iter().position(|e| std::ptr::eq(e.k, k)) {
            Some(i) => {
                let e = &mut p[i];
                e.t += d;
                e.n += count;
                e.own += own;
                if i > 0 {
                    p.swap(i, i - 1);
                }
            }
            None => p.push(crate::lat::Label { k, t: d, n: count, own }),
        }
    }

    /// GPU timestamp at a command buffer's start or end (pairs: start, end).
    fn ts(&mut self, cb: vk::CommandBuffer) {
        if self.ts_n < TS_CAP {
            unsafe { self.vk.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.ts_pool, self.ts_n) };
            self.ts_n += 1;
        }
    }

    /// Op-class timeline mark: the GPU time until the next mark in the same command buffer counts for `label`.
    fn mark(&mut self, cb: vk::CommandBuffer, label: &'static str) {
        let n = self.marks.len() as u32;
        if n < MK_CAP && self.marks_on {
            let t = self.prof_tags.tag(label);
            self.mark_tags.push((self.rec.cur_pipeline, t.0, t.1));
            unsafe { self.vk.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.mk_pool, n) };
            self.marks.push((n, label, self.cb_gen));
        }
    }

    /// Sum of the GPU time between each start/end timestamp pair, in seconds (after `finish`).
    pub fn gpu_seconds(&self) -> Option<f64> {
        let n = self.ts_n as usize & !1;
        if n == 0 {
            return None;
        }
        let mut r = vec![0u64; n];
        unsafe { self.d.dev.get_query_pool_results(self.ts_pool, 0, &mut r, vk::QueryResultFlags::TYPE_64) }.ok()?;
        let period = unsafe { self.d.instance.get_physical_device_properties(self.d.phys) }.limits.timestamp_period as f64;
        Some(r.chunks_exact(2).map(|p| p[1].saturating_sub(p[0]) as f64).sum::<f64>() * period * 1e-9)
    }

    /// Waits for every submitted batch (timeline semaphore).
    fn wait_gpu(&mut self) {
        if self.serial == 0 {
            return;
        }
        let t0 = crate::tick::Tick::now();
        self.wait_gpu_inner();
        self.pf("wait: wait_gpu (timeline)", t0);
    }

    fn wait_gpu_inner(&mut self) {
        self.flush_held();
        self.drain_submits();
        let sems = [self.timeline];
        let vals = [self.serial];
        let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
        if unsafe { self.d.dev.wait_semaphores(&info, u64::MAX) }.is_err() {
            self.lost = true;
        }
        self.retire();
    }

    /// Frees command buffers of finished batches.
    /// Title frame `frame` ended: its work, flushed at the present (`flush_held`, `flush_setup`), went
    /// with the current serial at the latest, which is submitted already.
    pub(crate) fn note_frame_end(&mut self, frame: u64) {
        self.frame_ends.push_back((frame, self.serial));
    }

    fn retire(&mut self) {
        let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        umem::inflight::retire(done);
        umem::texpath::completed(done);
        umem::budget::retire(self.d.dev.handle(), done);
        if let Some(s) = &self.slots {
            s.retire(done);
        }
        while self.frame_ends.front().is_some_and(|&(_, s)| s <= done) {
            let (f, _) = self.frame_ends.pop_front().unwrap();
            umem::set_gpu_done_frame(f);
        }
        self.lat_collect(done);
        self.fill_clock_collect(done);
        let mut keep = vec![];
        for (s, cbs) in std::mem::take(&mut self.inflight) {
            if s <= done {
                // Taped ones are the recording threads' (they reuse them, tape.rs). Setup buffers are
                // kept for the next setup work (cbpool.rs).
                self.vk.ledger.free(&self.d.dev, self.d.pool, &cbs, done);
            } else {
                keep.push((s, cbs));
            }
        }
        self.inflight = keep;
        self.cb_notes();
        self.trim_pool();
        let mut keep = vec![];
        for (s, bufs) in std::mem::take(&mut self.inflight_temps) {
            if s <= done {
                for b in bufs {
                    self.d.free_buf(b);
                }
            } else {
                keep.push((s, bufs));
            }
        }
        self.inflight_temps = keep;
        if let Some((_, r)) = self.fill_ring.as_mut() {
            r.retire(done);
        }
        self.exact.retire(done);
        self.derived_exact_gone();
        if let Some(h) = self.hwrt.as_mut() {
            let unresolved = h.stats.unresolved_instances;
            let pieces = h.retire(&self.d, done);
            let now = h.stats.unresolved_instances - unresolved;
            let gone = h.inputs_done(done);
            for id in gone {
                self.derived_drop(id);
            }
            self.hwrt_return_pieces(pieces);
            if now > 0 {
                // C9.7 (audit P2-H): a ray misses geometry the console's structure holds.
                let what: Vec<String> = self.hwrt.as_ref().map(|h| h.unresolved_keys.iter().take(6).map(|k| {
                    // (A2) What its address shows now against the pages it was built in.
                    let pages = match h.built_pages.get(k) {
                        Some((_, built)) => {
                            let now = crate::hwrt::shown_pages(*k, built.len());
                            if now == *built { "same pages".to_string() } else if now.iter().all(Option::is_none) { "nothing shown".to_string() } else { format!("other pages ({} of {} differ)", now.iter().zip(built).filter(|(a, b)| a != b).count(), built.len()) }
                        }
                        None => "pages not recorded".to_string(),
                    };
                    // (RT audit, first step: measured only.) How it was made, its registered footprint
                    // against the title's mapping extent at its address, which pages differ, and the
                    // first header words of the console bytes there.
                    let (how, told) = h.made_how.get(k).copied().unwrap_or((0, 0));
                    let how = ["?", "built", "rehydrated", "copied"][how as usize];
                    let extent = umem::ledger::lock().extent_at(*k).map_or_else(|| "no extent".to_string(), |(b, l)| format!("extent {b:#x}+{l:#x}, footprint {} its end by {:#x}", if *k + told > b + l { "passes" } else { "within" }, (*k + told).abs_diff(b + l)));
                    let differ: Vec<usize> = h.built_pages.get(k).map(|(_, built)| {
                        let now = crate::hwrt::shown_pages(*k, built.len());
                        now.iter().zip(built).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).take(8).collect()
                    }).unwrap_or_default();
                    let mut hdr = [0u8; 8];
                    let words = if crate::selfread::read_self(*k, &mut hdr) { format!("{:#010x} {:#010x}", u32::from_le_bytes(hdr[..4].try_into().unwrap()), u32::from_le_bytes(hdr[4..].try_into().unwrap())) } else { "unreadable".into() };
                    format!("{k:#x} (built there {}, forgotten there {}, suspended {}, now: {pages}; {how}, told {told:#x}, {extent}; differing pages {differ:?}; header {words})", h.built_at.get(k).copied().unwrap_or(0), h.forgotten_at.get(k).copied().unwrap_or(0), h.suspended.contains_key(k))
                }).collect()).unwrap_or_default();
                self.fail("C9: hardware RT top level: an instance names an address with no host bottom level (inactive)", || format!("{now} instances in the builds the GPU finished up to serial {done}; addresses: {}", what.join(", ")));
            }
        }
        if let Some((_, r)) = self.run_ring.as_mut() {
            r.retire(done);
        }
        if let Some((_, r)) = self.upload_ring.as_mut() {
            r.retire(done);
        }
        if self.retired.iter().any(|r| r.0 <= done) {
            // In place, so the list keeps its capacity: a partition into two new Vecs was a fresh
            // allocation per retire, 10 % of the renderer's minor faults (streaming.md, hand-off 4).
            let mut freed_arena = false;
            let passed: Vec<_> = self.retired.extract_if(.., |r| r.0 <= done).collect();
            for (_, views, img) in passed {
                unsafe {
                    for v in views {
                        self.d.dev.destroy_image_view(v, None);
                    }
                    if let Some(i) = img {
                        self.d.dev.destroy_image(i.image, None);
                        umem::budget::free_memory(&self.d.dev, i.mem);
                        if let Some(p) = self.arena_of.remove(&i.image) {
                            self.arena.free(p);
                            freed_arena = true;
                        }
                    }
                }
            }
            if freed_arena {
                self.arena.reclaim_empty(&self.d.dev, true);
            }
        }
    }

    /// Before an op: applies queued descriptor/stride writes in command order (staging copy + barriers),
    /// or a global barrier when only a previous op's writes are the hazard.
    /// Returns the command buffer to record the op into (precise mode may start a new epoch).
    fn pre_op(&mut self, cb: vk::CommandBuffer, class: &'static str) -> vk::CommandBuffer {
        // An indirect op leaves the pass to the draw or dispatch it issues when its clamp runs
        // out of line (precise: the epoch's prologue).
        let keeps = class == "op: draw" || (self.precise && class == INDIRECT_CLASS);
        if self.pass_open.is_some() && (!keeps || !self.same_pass()) {
            self.end_pass(cb);
        }
        self.mark(cb, "sync: barriers + descriptor copies");
        let cb = if self.precise { self.pre_op_precise(cb, class) } else { self.pre_op_inner(cb); cb };
        // Copies of unaligned views the op reads, after the descriptor writes and barriers above.
        self.exact_copy_due(cb);
        self.mark(cb, class);
        self.hot_counts.inc_pre_op();
        cb
    }

    fn same_pass(&self) -> bool {
        self.pass_open.as_ref().is_some_and(|(t, d, _)| *t == self.rec.targets && *d == self.rec.depth_target)
    }

    fn end_pass(&mut self, cb: vk::CommandBuffer) {
        if self.pass_open.take().is_some() {
            unsafe { self.vk.cmd_end_rendering(cb) };
        }
    }

    fn pre_op_inner(&mut self, cb: vk::CommandBuffer) {
        if self.pending.is_empty() {
            if self.dirty {
                self.barrier_all(cb);
                self.dirty = false;
            }
            return;
        }
        let total: u64 = self.pending.iter().map(|w| u64::from(w.len)).sum();
        if self.stage_head + total > STAGE_SIZE {
            self.note("descriptor staging ring overflow (writes dropped)", || format!("{total} bytes"));
            self.pending.clear();
            return;
        }
        let mut by_buf: HashMap<vk::Buffer, Vec<vk::BufferCopy>> = HashMap::new();
        for w in std::mem::take(&mut self.pending) {
            let at = self.stage_head;
            unsafe { std::ptr::copy_nonoverlapping(w.data.as_ptr(), self.stage.ptr.add(at as usize), w.len as usize) };
            self.stage_head += u64::from(w.len);
            let v = by_buf.entry(w.buf).or_default();
            match v.last_mut() {
                Some(l) if l.src_offset + l.size == at && l.dst_offset + l.size == w.off => l.size += u64::from(w.len),
                _ => v.push(vk::BufferCopy { src_offset: at, dst_offset: w.off, size: u64::from(w.len) }),
            }
        }
        unsafe {
            let pre = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
            self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&pre));
            for (buf, regions) in by_buf {
                self.vk.cmd_copy_buffer(cb, self.stage.buf, buf, &regions);
            }
            let post = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT)];
            self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&post));
        }
        self.dirty = false;
    }

    /// Binds pipeline and descriptor buffers, skipping what this command buffer already has bound.
    fn bind_cached(&mut self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        let i = usize::from(bp == vk::PipelineBindPoint::COMPUTE);
        if self.bound.0 != cb {
            self.bound = (cb, [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]);
            self.rec.list_state.set.cb = vk::CommandBuffer::null();
        }
        unsafe {
            if self.bound.1[i] != pipeline {
                self.vk.cmd_bind_pipeline(cb, bp, pipeline);
                self.bound.1[i] = pipeline;
            }
        }
        if self.bound.2[i] != layout {
            self.bind_descriptors(cb, bp, layout);
            self.bound.2[i] = layout;
        } else if !self.vk.desc.has(cb, i) {
            // The cache says bound, the command buffer has no bind (desccheck.rs `Bound`): RADV would
            // run the shader with whatever set pointer its user SGPR held. Counted; bound now.
            // Our own cache disagreeing with the command buffer: a rule-32c invariant error.
            umem::loud::invariant("title draw/dispatch without descriptor buffers bound in its command buffer", || format!("vkback: {cb:?} bind point {i} pipeline {:#x}", self.rec.cur_pipeline));
            self.note("title draw/dispatch without descriptor buffers bound in its command buffer (bound now)", || format!("{cb:?} bind point {i}"));
            self.bind_descriptors(cb, bp, layout);
        }
    }

    fn bind_descriptors(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout) {
        // Both descriptor buffers, sets 0 and 1 at their starts, set 2's embedded samplers (tape.rs `Op::BindDescriptors`).
        unsafe { self.vk.bind_descriptor_buffers(cb, bp, layout, [self.dbuf0.addr, self.dbuf1.addr]) };
    }

    /// Title memory `[addr, addr + len)` as one GPU range (`TitleMemory::locate_span`). When the range runs past the
    /// run of its buffer object, the bytes past the run are not the title's next bytes: counted as `what` (rule 5).
    /// The caller must then bind or use at most `remaining` bytes, or refuse the operation; a caller that reads by
    /// raw device address past the run reads another object's bytes (spans review #8, #9).
    fn span(&mut self, addr: u64, len: u64, what: &'static str) -> Option<umem::GpuLocation> {
        let l = self.tm.as_ref().and_then(|t| t.locate_span(addr, len))?;
        if l.remaining < len {
            self.note(what, || format!("{addr:#x}+{len:#x} run {:#x}", l.remaining));
        }
        Some(l)
    }

    /// A placed footprint's bytes as one GPU range (`span`): from its first byte to the last row's last byte (the
    /// last row has no padding to the pitch). `None`, counted, when it is not committed (`uncommitted`) or when its
    /// run ends before the footprint does (`what`).
    #[allow(clippy::too_many_arguments)]
    fn footprint_span(&mut self, addr: u64, format: u32, width: u32, height: u32, depth: u32, row_pitch: u32, what: &'static str, uncommitted: &'static str) -> Option<umem::GpuLocation> {
        let len = copysub::footprint_len(format, width, height, depth, row_pitch);
        let Some(l) = self.span(addr, len, what) else {
            self.note(uncommitted, || format!("{addr:#x}"));
            return None;
        };
        (l.remaining >= len).then_some(l)
    }

    // ---- images ------------------------------------------------------------------

    pub fn set_texture_provider(&mut self, p: TexProvider) {
        self.tex = Some(p);
    }

    /// Records the prepared fills into the setup work at once (a full fill ring flushes the setup
    /// work, which must then hold every fill prepared so far) and hands their buffers to it.
    fn record_fills(&mut self, work: &mut Vec<FillWork>, temps: &mut Vec<Buf>) {
        let w = std::mem::take(work);
        if let Err(e) = self.gpu_fill_submit(w) {
            self.note("texture fill on the GPU failed", || e);
        }
        for t in std::mem::take(temps) {
            self.release_temp(t);
        }
    }

    /// A temporary buffer the recorded setup work reads: freed with the setup's batch (live), or
    /// now (the setup was submitted and waited for).
    fn release_temp(&mut self, b: Buf) {
        if self.live && (self.setup.is_some() || !self.setup_fills.is_empty()) {
            self.setup_temps.push(b);
        } else if self.live {
            // The job that reads it was sent already (a full job flushes itself): with its serial.
            self.inflight_temps.push((self.serial, vec![b]));
        } else {
            self.d.free_buf(b);
        }
    }

    /// Fallback: the object's host.bin record (footprint layout).
    fn upload_host(&mut self, id: u64, img: &Img) -> Result<(), String> {
        let Some(t) = self.host.textures.iter().find(|t| t.resource == id && t.which == 0) else { return Ok(()) };
        let mut data = hostbin::read_data(&self.host_path, self.host.packed, t).map_err(|e| e.to_string())?;
        // Test hook: VKB_FILL=0xRES=value replaces an R32_FLOAT texture's contents with a constant ramp.
        if let Ok(f) = crate::envc!("VKB_FILL") {
            if let Some((r, v)) = f.split_once('=') {
                if u64::from_str_radix(r.trim_start_matches("0x"), 16) == Ok(id) && img.bpp == 4 {
                    let v: f32 = v.parse().unwrap_or(0.5);
                    let w = img.desc.width as usize;
                    for (i, c) in data.chunks_exact_mut(4).enumerate() {
                        c.copy_from_slice(&(v * (1.0 + (i % w) as f32 / w as f32) / 2.0).to_le_bytes());
                    }
                }
            }
        }
        let st = self.d.buffer(umem::budget::Account::Staging, data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), st.ptr, data.len()) };
        let mut regions = vec![];
        let mut unmapped = None;
        for (k, fp) in t.footprints.iter().enumerate() {
            let (mip, layer) = (k as u32 % img.mips, k as u32 / img.mips);
            let Some((_, bpp)) = fmt::dxgi(fp.format, img.depth) else {
                unmapped = Some(fp.format);
                continue;
            };
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(fp.offset)
                    .buffer_row_length(if fmt::is_bc(img.fmt) { fp.row_pitch / bpp * 4 } else { fp.row_pitch / bpp })
                    .buffer_image_height(fp.height)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect_of(img.fmt, false)).mip_level(mip).base_array_layer(layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: fp.width, height: fp.height, depth: fp.depth }),
            );
        }
        if let Some(f) = unmapped {
            self.fail("host.bin footprint format unmapped", || format!("{f}"));
        }
        let (sb, image) = (st.buf, img.image);
        let r = self.record_setup(|d, cb| unsafe {
            d.dev.cmd_copy_buffer_to_image(cb, sb, image, vk::ImageLayout::GENERAL, &regions);
        });
        self.release_temp(st);
        r
    }

    /// Reads a texture's mip 0 (all layers/slices), tightly packed.
    /// Standalone check: dispatch one compute shader (by `ShaderIdx`) with every descriptor null/dummy and zero push data.
    pub fn test_dispatch(&mut self, shader: u32, groups: (u32, u32, u32)) -> Result<f64, String> {
        let info = PipelineInfo { shaders: vec![("compute".to_owned(), shader)], graphics: None, graphics_bad: false };
        self.pipelines.insert(1, info);
        self.rec.cur_pipeline = 1;
        self.batch = true;
        unsafe {
            let cb = self.d.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.d.pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
            self.d.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            self.cb = Some(cb);
            self.dispatch_call(Some(groups), None);
            self.cb = None;
            self.d.dev.end_command_buffer(cb).map_err(|e| e.to_string())?;
            let t = crate::tick::Tick::now();
            let cbs = [cb];
            self.d.submit(&cbs, None, vk::Fence::null()).map_err(|e| e.to_string())?;
            self.d.dev.queue_wait_idle(self.d.queue).map_err(|e| e.to_string())?;
            Ok(t.elapsed().as_secs_f64() * 1e3)
        }
    }

    /// Waits for all submitted work.
    pub fn finish(&mut self) {
        self.wait_gpu();
    }

    /// Pages of the VKB_DIFFBUF region that changed since the first list began.
    pub fn diff_report(&self) {
        let Some((a, v)) = &self.snap else { return };
        let mut ranges: Vec<(u64, u64)> = vec![];
        for i in 0..v.len() / 4096 {
            let mut cur = [0u8; 4096];
            unsafe { std::ptr::copy_nonoverlapping((*a as usize + i * 4096) as *const u8, cur.as_mut_ptr(), 4096) };
            if cur[..] != v[i * 4096..(i + 1) * 4096] {
                let p = a + i as u64 * 4096;
                match ranges.last_mut() {
                    Some(l) if l.1 == p => l.1 = p + 4096,
                    _ => ranges.push((p, p + 4096)),
                }
            }
        }
        let total: u64 = ranges.iter().map(|r| r.1 - r.0).sum();
        println!("diff of {:#x}+{:#x}: {} KiB changed in {} ranges", a, v.len(), total >> 10, ranges.len());
        for r in ranges.iter().take(400) {
            println!("  changed {:#x}..{:#x} (+{:#x})", r.0, r.1, r.0 - a);
        }
    }

    pub fn applied_bytes(&self) -> u64 {
        self.tm.as_ref().map_or(0, |t| t.applied_bytes)
    }

    // ---- descriptors ----------------------------------------------------------------

    /// The image behind a texture resource (live present): image, width, height, format.
    pub fn image_of(&self, id: u64) -> Option<(vk::Image, u32, u32, vk::Format)> {
        self.images.get(&id).map(|i| (i.image, i.desc.width as u32, i.desc.height, i.fmt))
    }

    pub fn pipelines_built(&self) -> usize {
        self.built.len()
    }

    /// Live standalone: the timeline serial of the last submit (what a queue signal waits for).
    pub fn submitted_serial(&self) -> u64 {
        self.serial
    }

    /// Latency trace: the timestamp query pool (`VKB_LAT`).
    pub fn lat_init(&mut self) {
        if !lat::on() || self.lat_pool != vk::QueryPool::null() {
            return;
        }
        unsafe {
            if let Ok(p) = self.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(LAT_QUERIES), None) {
                self.lat_pool = p;
            }
            let props = self.d.instance.get_physical_device_properties(self.d.phys);
            lat::ev("period_ps", (props.limits.timestamp_period * 1000.0) as u64, 0);
        }
    }

    /// Latency trace: GPU start/end of the merged submissions the timeline has passed.
    fn lat_collect(&mut self, done: u64) {
        if self.lat_pool == vk::QueryPool::null() {
            return;
        }
        let mut pend = self.lat_pending.borrow_mut();
        let mut free = vec![];
        pend.retain(|&(serial, q, two)| {
            if serial > done {
                return true;
            }
            let mut r = [0u64; 2];
            if unsafe { self.d.dev.get_query_pool_results(self.lat_pool, q, &mut r, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                lat::ev("gpu", serial, r[0]);
                lat::ev("gpuend", serial, r[1]);
            }
            free.extend(two);
            false
        });
        drop(pend);
        if !free.is_empty() {
            self.vk.ledger.free(&self.d.dev, self.d.pool, &free, done);
        }
    }

    /// Whether a held submission failed (the device is lost); taken.
    pub fn held_failed(&mut self) -> bool {
        if self.submitter.as_ref().is_some_and(|sub| umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).failed) {
            self.held_failed.set(true);
        }
        if self.held_failed.take() {
            self.note("submit failed (device lost?)", || "merged submission".into());
            self.lost = true;
        }
        self.lost
    }

    /// Live: descriptors, samplers and stride-table entries are written by the CPU from now on
    /// (`direct`), into the slot store, and reach the device's buffers with each submission's slot
    /// update (slotstore.rs, contract C4): at a queue position, never under work in flight. The
    /// store starts as what the buffers hold now. Not when precise sync is off (the staged path
    /// then serves).
    pub fn use_direct_descriptors(&mut self) {
        if !self.precise || self.direct {
            return;
        }
        self.wait_gpu();
        let made = (|| -> Result<slotstore::Store, String> {
            let st = self.strides.as_ref().ok_or("no stride table")?;
            let bufs = [&self.dbuf0, &self.dbuf1, st];
            let store = slotstore::Store::new(&self.d, bufs)?;
            // What the device's buffers hold (the null fill, the views over title memory, the
            // top-level table's descriptor): read back part by part.
            const PART: u64 = 32 << 20;
            let back = match self.d.buffer_readback(umem::budget::Account::Staging, PART, vk::BufferUsageFlags::TRANSFER_DST) {
                Ok(b) => b,
                Err(e) => {
                    store.destroy();
                    return Err(e);
                }
            };
            let mut read = Ok(());
            'bufs: for (sel, b) in bufs.iter().enumerate() {
                let mut done = 0;
                while done < b.size {
                    let n = PART.min(b.size - done);
                    let (src, dst) = (b.buf, back.buf);
                    read = self.d.one_shot(|cb| unsafe { self.vk.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset: done, dst_offset: 0, size: n }]) });
                    if read.is_err() {
                        break 'bufs;
                    }
                    // SAFETY: the readback buffer is mapped and `PART` bytes; the GPU is idle (`one_shot`).
                    store.load(sel as u8, done, unsafe { std::slice::from_raw_parts(back.ptr, n as usize) });
                    done += n;
                }
            }
            self.d.free_buf(back);
            if let Err(e) = read {
                store.destroy();
                return Err(e);
            }
            Ok(store)
        })();
        let store = match made {
            Ok(s) => std::sync::Arc::new(s),
            Err(e) => {
                self.note("direct descriptors unavailable (staged writes stay)", || e);
                return;
            }
        };
        self.slots = Some(store.clone());
        // Staged writes not flushed yet go into the store, in their order: the first slot update
        // carries them (before the switch they were copied at the next op's epoch).
        for w in std::mem::take(&mut self.pending) {
            match self.sel_of(w.buf) {
                Some(sel) => store.write(sel, w.off, &w.data[..w.len as usize]),
                None => self.fail("staged descriptor write to a buffer the direct switch does not know (dropped)", || format!("+{:#x} len {}", w.off, w.len)),
            }
        }
        self.direct = true;
        self.desc_ctx_reset();
    }

    /// The slot store's line for the stats (updates, blocks, staging; slotstore.rs). None without
    /// direct descriptors.
    pub fn slot_updates_report(&self) -> Option<String> {
        self.slots.as_ref().map(|s| s.report())
    }

    /// C9 evidence: slot bytes rewritten with other bytes within one submission (`XUMA_C9_EVIDENCE=1`).
    pub fn slots_rewritten(&self) -> Option<(u64, u64)> {
        self.slots.as_ref().and_then(|s| s.rewritten())
    }

    /// C9 evidence: the title's Execute being handled (`slotstore::Store::set_exec`).
    pub fn slots_execute(&self, seq: u64) {
        if let Some(s) = &self.slots {
            s.set_exec(seq);
        }
    }

    /// The CPU time profile (`pf`) so far by label: (seconds, count).
    /// The CPU time profile as it stands (a copy of the label list, no merging: `lat::prof_delta` compares two).
    pub fn prof_snap(&self) -> crate::lat::Snap {
        self.hot_counts.flush_into(&mut self.prof.borrow_mut());
        self.prof.borrow().clone()
    }

    pub fn prof_map(&self) -> BTreeMap<&'static str, (f64, u64)> {
        self.hot_counts.flush_into(&mut self.prof.borrow_mut());
        let mut m: BTreeMap<&'static str, (f64, u64)> = BTreeMap::new();
        for l in self.prof.borrow().iter() {
            let e = m.entry(l.k).or_insert((0.0, 0));
            e.0 += l.t.as_secs_f64();
            e.1 += l.n;
        }
        m
    }

    /// The CPU time profile (`pf`) so far, largest first, and resets it.
    pub fn prof_report(&self) -> String {
        let mut v: Vec<(&'static str, (f64, u64))> = self.prof_map().into_iter().collect();
        self.submit_thread_prof(&mut v);
        v.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap());
        self.prof.borrow_mut().clear();
        // The 24 costliest timed labels, then every count-only one (`pf_count`: no time to sort by).
        v.iter().filter(|(_, (t, _))| *t > 0.0).take(24).chain(v.iter().filter(|(_, (t, _))| *t == 0.0)).map(|(k, (t, n))| format!("{k} {:.0} ms/{n}", t * 1e3)).collect::<Vec<_>>().join("; ")
    }

    /// Live debugging: every op submitted and waited for alone, with pipeline statistics per draw
    /// (needs VKB_STATS at start for the query pool).
    pub fn debug_ops(&mut self, on: bool) {
        self.batch = !on;
        self.qstats = on && self.qpool != vk::QueryPool::null();
    }

    /// A pipeline's graphics state and shaders, for the live trace.
    pub fn pipeline_desc(&self, id: u64) -> String {
        match self.pipelines.get(&id) {
            Some(p) => {
                let shaders: Vec<String> = p.shaders.iter().map(|(s, i)| format!("{s}:{}", self.cfg.shaders.get(*i as usize).map_or("?", |x| x.1.as_str()))).collect();
                let g = p.graphics.as_deref().map(|g| format!("inputs {:?} cull {} ccw {} depth {} rt {:?} blend0 {:?} clip {}", g.inputs, g.cull_mode, g.front_ccw, g.depth_enable, &g.rt_formats[..g.rt_count as usize], g.blend[0], g.depth_clip));
                format!("{shaders:?} {g:?}")
            }
            None => "unknown".into(),
        }
    }

    /// The resource a target handle resolved to, its image size and format (live trace).
    /// Diagnostics (live trace frame): every render target, depth or UAV texture (2D, one sample,
    /// not depth), mip 0 layer 0 read back after the GPU is idle: id, size, format, the share of
    /// sampled texels that are non-zero, and for 16-bit float formats the largest finite value and
    /// the NaN/Inf count. Finds the first stage of a frame whose outputs are empty.
    pub fn target_census(&mut self) -> Vec<String> {
        self.wait_gpu();
        let ids: Vec<u64> = self.images.iter().filter(|(_, i)| i.desc.flags & 7 != 0 && i.desc.dimension == 3 && i.desc.samples <= 1 && !i.depth).map(|(&id, _)| id).collect();
        let mut out = vec![];
        for id in ids {
            let Some(i) = self.images.get(&id) else { continue };
            let (img, w, h, fmt, bpp) = (i.image, i.desc.width as u32, i.desc.height.max(1), i.fmt, i.bpp.max(1));
            let bytes = u64::from(w) * u64::from(h) * u64::from(bpp);
            if bytes == 0 || bytes > (256 << 20) {
                continue;
            }
            let Ok(buf) = self.d.buffer(umem::budget::Account::Staging, bytes, vk::BufferUsageFlags::TRANSFER_DST, true) else { continue };
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            let r = self.d.one_shot(|cb| unsafe {
                let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
                self.vk.cmd_copy_image_to_buffer(cb, img, vk::ImageLayout::GENERAL, buf.buf, &[region]);
            });
            if r.is_ok() {
                let data = unsafe { std::slice::from_raw_parts(buf.ptr, bytes as usize) };
                let texels = (bytes / u64::from(bpp)) as usize;
                let step = (texels / 20000).max(1);
                let (mut nz, mut n, mut maxf, mut bad) = (0usize, 0usize, 0f32, 0usize);
                let half = matches!(fmt, vk::Format::R16G16B16A16_SFLOAT | vk::Format::R16G16_SFLOAT | vk::Format::R16_SFLOAT);
                let single = matches!(fmt, vk::Format::R32_SFLOAT | vk::Format::R32G32_SFLOAT | vk::Format::R32G32B32A32_SFLOAT);
                let (mut minf, mut maxs) = (f32::INFINITY, f32::NEG_INFINITY);
                for t in (0..texels).step_by(step) {
                    let px = &data[t * bpp as usize..(t + 1) * bpp as usize];
                    n += 1;
                    if px.iter().any(|&b| b != 0) {
                        nz += 1;
                    }
                    if single {
                        for c in px.chunks_exact(4) {
                            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            if v.is_finite() { minf = minf.min(v); maxs = maxs.max(v); } else { bad += 1; }
                        }
                    }
                    if half {
                        for c in px.chunks_exact(2) {
                            let v = half_to_f32(u16::from_le_bytes([c[0], c[1]]));
                            if v.is_finite() { maxf = maxf.max(v.abs()); } else { bad += 1; }
                        }
                    }
                }
                let flags = i.desc.flags & 7;
                out.push(format!("{id:#x} {w}x{h} {fmt:?} flags {flags} non-zero {:.1}%{}", 100.0 * nz as f64 / n.max(1) as f64, if half { format!(" max {maxf:.3} nan/inf {bad}") } else if single { format!(" min {minf} max {maxs} nan/inf {bad}") } else { String::new() }));
            }
            self.d.free_buf(buf);
        }
        out.sort();
        out
    }

    pub fn image_info(&self, id: u64) -> Option<(u32, u32, vk::Format)> {
        self.images.get(&id).map(|i| (i.desc.width as u32, i.desc.height, i.fmt))
    }

    /// Live standalone: the timeline semaphore the submits signal.
    pub fn timeline(&self) -> vk::Semaphore {
        self.timeline
    }

    /// Live: boxon-gpu-vk's decisions for pipeline `id` (`Call::PipelineBuilder`).
    pub fn set_builder(&mut self, id: u64, builder: bool) {
        if builder {
            self.builders.insert(id);
        } else {
            self.builders.remove(&id);
        }
    }

    /// Diagnostics: zeroes `[addr, addr + len)` of title memory on the GPU, ahead of everything
    /// recorded after (`VKB_WATCH_ZERO`, at the start of a traced frame).
    pub fn zero_range(&mut self, addr: u64, len: u64) {
        let Some(loc) = self.tm.as_ref().and_then(|t| t.locate(addr)) else { return };
        let n = len.min(loc.remaining) & !3;
        let _ = self.d.one_shot(|cb| unsafe { self.vk.cmd_fill_buffer(cb, loc.buffer, loc.offset, n, 0) });
    }

    /// After a lost device: frees what recording holds (ended and in-flight command buffers,
    /// setup work and its buffers); nothing runs on this device any more.
    pub fn release_after_loss(&mut self) {
        // An open clamp prologue is in `ended` already.
        self.clamp_pro = None;
        self.pro_root_uavs.clear();
        self.pro_stores = false;
        let (dev, pool) = (&self.d.dev, self.d.pool);
        self.vk.ledger.free_lost(dev, pool, &std::mem::take(&mut self.ended));
        if let Some(cb) = self.cb.take() {
            self.vk.ledger.free_lost(dev, pool, &[cb]);
        }
        self.vk.store.clear();
        self.vk.pending.borrow_mut().clear();
        if let Some(cb) = self.setup.take() {
            self.vk.ledger.free_lost(dev, pool, &[cb]);
        }
        for (_, cbs) in std::mem::take(&mut self.inflight) {
            self.vk.ledger.free_lost(dev, pool, &cbs);
        }
        for b in std::mem::take(&mut self.setup_temps) {
            self.d.free_buf(b);
        }
        for (_, bufs) in std::mem::take(&mut self.inflight_temps) {
            for b in bufs {
                self.d.free_buf(b);
            }
        }
    }

    /// Live: the last serial the GPU has completed (the timeline's value).
    pub fn completed_serial(&self) -> u64 {
        unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0)
    }

    /// Live: forget per-list bookkeeping that would grow without end.
    pub fn trim(&mut self) {
        self.status.clear();
        self.touched.clear();
    }

    /// Live: whether `id` is a texture filled from title memory that only slots keep alive (not a
    /// render target, depth or UAV texture, nothing the GPU wrote (a copy ahead of its title memory
    /// cannot be made again from it), not bound in place).
    fn evictable(&self, id: u64) -> bool {
        self.live && self.tex_filled(id) && !self.texw.gpu_ahead.contains(&id) && self.images.get(&id).is_some_and(|i| i.desc.flags & 7 == 0)
    }

    pub(crate) fn build_pipeline(&mut self, id: u64) -> Result<(), pipewait::NotMade> {
        use pipewait::{Being, NotMade};
        if self.warm_started.remove(&id) {
            self.pf_count("warm: a draw's pipeline was started early (built or being made)");
        }
        if self.built.contains_key(&id) {
            return Ok(());
        }
        if self.hold.is_stuck(id) {
            // Given up before: not waited for again (pipewait.rs `stuck_draw`).
            return self.stuck_draw(id);
        }
        // A draw wants it: its key goes on the warm-up list for the next run.
        if let Some(k) = self.pipelines.get(&id).and_then(|info| warm::key(info, &self.cfg.shaders)) {
            self.warm_used(k);
        }
        self.store_used(id);
        self.hold_want(id);
        let t0 = crate::tick::Tick::now();
        let mut r = self.build_pipeline_inner(id, true);
        if r == Err(NotMade::Being(Being::AgainWithoutRect)) {
            // Refused with the rectangle geometry stage: made again without it, waited for too.
            r = self.build_pipeline_inner(id, true);
        }
        self.wait_over();
        self.pf("build: pipeline (translate lookup + vkCreate)", t0);
        // Only a wait given up (pipewait `STUCK`), or a job past it, leaves a pipeline being made
        // here: the draw is dropped and the pipeline is stuck from now on (`stuck_draw`).
        if let Err(NotMade::Being(_)) = r {
            self.gave_up(id);
        }
        r
    }

    /// Wait once a draw asks for it.
    fn build_pipeline_inner(&mut self, id: u64, wait: bool) -> Result<(), pipewait::NotMade> {
        if let Some(e) = self.pipe_failed.get(&id) {
            return Err(pipewait::NotMade::Failed(e.clone()));
        }
        if self.making.contains_key(&id) {
            if !wait {
                return Ok(());
            }
            // Queued by the warm-up and still waiting for a worker: first in line now.
            if let Some(w) = self.workers.as_ref() {
                w.promote(id);
            }
            return self.wait_made(id);
        }
        let info = self.pipelines.get(&id).ok_or("pipeline object unknown")?.clone();
        // Live: shaders not translated yet are translated on background threads (translate-dir and
        // dxil-spirv are processes, 0.1-1 s each). A draw waits for them until they are done
        // (pipewait.rs: no drops): boxon-gpu-vk translates on the worker that makes the pipeline
        // (pipeline/host.rs:502-504 `s.translated()?` in `HostPipeline::new`) and `ready` drops past
        // `wait_budget` (pipeline/make.rs:352-401, 433-490); vkback does not drop (pipewait.rs).
        if self.live {
            while self.translations_pending(&info, wait)? {
                if !wait || !self.wait_translation("wait: shaders translating") {
                    return Err(pipewait::NotMade::Being(pipewait::Being::Translating));
                }
            }
        }
        let rect_gs = if self.rect_refused.contains(&id) { None } else { self.rect_stage(&info, wait)? };
        self.building = id;
        let mut trs = vec![];
        let mut stages = vec![];
        for (stage, idx) in &info.shaders {
            let (cstage, hash) = self.cfg.shaders[*idx as usize].clone();
            let t1 = crate::tick::Tick::now();
            // Live without the mesh debug patch: the interface only, from memory (no file is read
            // here); the maker reads the SPIR-V on its own thread (`pipejob::Code::Db`). An entry
            // a maker found unusable meanwhile is being made again: not ready.
            let in_place = self.live && crate::envc!("VKB_MSDEBUG").is_err();
            let tr = if in_place { self.cfg.tools.ready(&cstage, &hash).map(|t| (*t).clone()).ok_or(pipewait::NotMade::Being(pipewait::Being::Translating))? } else { self.cfg.tools.translate(&cstage, &hash).map_err(|e| format!("{stage} {hash}: {e}"))? };
            self.pf("build:  of which translate lookup (cache read)", t1);
            if let Some(why) = &tr.kept_per_lane {
                umem::loud::fail(
                    "pipeline with a program whose lane branches stayed per lane (lanes that skip them read old scalars, lane writes lost)",
                    || format!("vkback: {stage} {hash}: the wave-wide form was refused: {why}"),
                );
            }
            let st = match stage.as_str() {
                "compute" => vk::ShaderStageFlags::COMPUTE,
                "vertex" => vk::ShaderStageFlags::VERTEX,
                "pixel" => vk::ShaderStageFlags::FRAGMENT,
                "mesh" => vk::ShaderStageFlags::MESH_EXT,
                "amplification" | "task" => vk::ShaderStageFlags::TASK_EXT,
                o => return Err(format!("stage {o} not supported yet").into()),
            };
            let code = if in_place {
                pipejob::Code::Db(self.cfg.tools.clone(), cstage, hash.clone())
            } else {
                let mut code = tr.spirv.clone();
                // VKB_MSDEBUG=1 patches every mesh shader; a list of hash prefixes only those.
                let wanted = crate::envc!("VKB_MSDEBUG").is_ok_and(|v| v == "1" || v.split(',').any(|h| !h.is_empty() && hash.starts_with(h)));
                if st == vk::ShaderStageFlags::MESH_EXT && wanted {
                    match self.patch_mesh_debug(&tr.spirv, &hash) {
                        Ok(c) => code = c,
                        Err(e) => self.note("mesh debug patch failed", || e),
                    }
                }
                pipejob::Code::Words(code)
            };
            stages.push((st, code, tr.waves));
            trs.push(tr);
        }
        if let Some(gs) = &rect_gs {
            stages.push((vk::ShaderStageFlags::GEOMETRY, pipejob::Code::Shared(gs.clone()), None));
        }
        let (layout, set2_layout, samplers) = self.pipeline_layout(&trs)?;
        let gfx = info.graphics.as_deref().map(|g| {
            let (vbinds, vattrs) = self.vertex_input(g);
            self.last_vb_slots = vbinds.iter().map(|b| b.binding).collect();
            let (g, notes) = pipestate::host_state(g, self.d.depth_bounds, self.d.conservative);
            for (what, ex) in notes {
                self.note(what, || format!("pipeline {id:#x}: {ex}"));
            }
            pipejob::Gfx { g, vbinds, vattrs }
        });
        let part = PartPipe { vb_slots: std::mem::take(&mut self.last_vb_slots), vb_floats: std::mem::take(&mut self.last_vb_floats), rect_gs: rect_gs.is_some(), trs, layout, set2_layout, samplers };
        self.making_n += 1;
        let job = pipejob::Job { id, n: self.making_n, stages, layout, gfx };
        if self.live {
            // Live: made by the workers; a draw waits for it (`wait_made`, no drops).
            if self.workers.is_none() {
                // All the busy count made, the play count at work (pipewait `workers_busy`).
                self.workers = Some(pipejob::Workers::new(&self.d.dev, self.pcache, pipejob::busy_threads(), pipejob::play_threads()));
                self.hold_workers_made();
            }
            match self.workers.as_ref().unwrap().send(job, wait) {
                Ok(()) => {
                    self.pipe_stats.0 += 1;
                    self.making.insert(id, (self.making_n, part));
                    return if wait { self.wait_made(id) } else { Ok(()) };
                }
                Err(job) => {
                    // Made here, on the renderer: a stall like the waits (`overlay_tick`).
                    self.overlay_tick();
                    return self.pipe_made(id, pipejob::make(&self.d.dev, self.pcache, &job), part);
                }
            }
        }
        let r = pipejob::make(&self.d.dev, self.pcache, &job);
        self.pipe_made(id, r, part)
    }

    /// A pipeline is made (or failed): into `built`, or noted failed (not tried again).
    fn pipe_made(&mut self, id: u64, r: Result<vk::Pipeline, String>, part: PartPipe) -> Result<(), pipewait::NotMade> {
        match r {
            Ok(pipeline) => {
                let PartPipe { vb_slots, vb_floats, rect_gs, mut trs, layout, set2_layout, samplers } = part;
                for t in &mut trs {
                    t.spirv = Vec::new();
                }
                let has_root_uav = trs.iter().any(|t| t.roots.iter().any(|(c, _)| *c == 'u'));
                self.built.insert(id, Pipe { pipeline, vb_slots: vb_slots.into(), vb_floats, rect_gs, has_root_uav, trs: std::sync::Arc::new(trs), layout, set2_layout, samplers });
                Ok(())
            }
            Err(e) => {
                unsafe {
                    self.d.dev.destroy_pipeline_layout(part.layout, None);
                    self.d.dev.destroy_descriptor_set_layout(part.set2_layout, None);
                    for s in part.samplers {
                        self.d.dev.destroy_sampler(s, None);
                    }
                }
                if part.rect_gs {
                    // Made again without the geometry stage at its next draw (the rectangles then
                    // fall back, noted at the draw).
                    self.note("pipeline refused with the rectangle geometry stage (made again without it)", || format!("{id:#x}: {e}"));
                    self.rect_refused.insert(id);
                    return Err(pipewait::NotMade::Being(pipewait::Being::AgainWithoutRect));
                }
                if self.live {
                    self.pipe_failed.insert(id, e.clone());
                }
                Err(pipewait::NotMade::Failed(e))
            }
        }
    }

    /// Pipeline layout whose set 2 holds this pipeline's static samplers (s0..s8 as its shaders
    /// declare them; `layout::pipeline_layout_for`).
    fn pipeline_layout(&mut self, trs: &[Translated]) -> Result<(vk::PipelineLayout, vk::DescriptorSetLayout, Vec<vk::Sampler>), String> {
        layout::pipeline_layout_for(&self.d, self.set_layouts, trs)
    }

    /// A D3D12 sampler (static description or heap sampler) as a Vulkan sampler (`layout::sampler`).
    fn make_sampler(&self, q: Option<&shader::SamplerDesc>, border_enum: bool) -> Result<vk::Sampler, String> {
        let _ = border_enum;
        layout::sampler(&self.d, q)
    }

    /// The pipeline's input layout as Vulkan bindings (one per slot, stride set at draw time) and
    /// attributes (location = the vertex shader's input register, from its container's signature).
    fn vertex_input(&mut self, g: &frame::gfx::GraphicsState) -> (Vec<vk::VertexInputBindingDescription>, Vec<vk::VertexInputAttributeDescription>) {
        if g.inputs.is_empty() {
            return (vec![], vec![]);
        }
        let sig = self.vs_signature();
        let (binds, attrs, vb_floats, fails) = pipestate::vertex_input_from(g, sig.as_deref());
        self.last_vb_floats |= vb_floats;
        for (what, detail) in fails {
            self.fail(what, || detail);
        }
        (binds, attrs)
    }

    /// The input signature of the vertex shader of the pipeline being built.
    fn vs_signature(&self) -> Option<Vec<(String, u32, u32, u32)>> {
        let info = self.pipelines.get(&self.building)?;
        let (_, idx) = info.shaders.iter().find(|(s, _)| s == "vertex")?;
        let (cstage, hash) = &self.cfg.shaders[*idx as usize];
        // From the translation's interface in memory (`shader::Translated::inputs`): the container
        // was read here, on the renderer, for every graphics pipeline.
        self.cfg.tools.ready(cstage, hash)?.inputs.clone()
    }

    /// The attachment view a target record names: its format, mip and slices, as the D3D12
    /// path's `RtvRecord::host_desc` makes the host view (an undescribed record: mip 0, slice 0,
    /// the resource's format). Returns the view, the mip's extent and the layers it covers.
    pub(crate) fn attach_view(&mut self, t: &TargetRef) -> Result<(vk::ImageView, vk::Extent2D, u32), String> {
        let (image, fmt, mip, layer, layers, ext, aspect) = self.target_sub(t)?;
        let ty = if layers > 1 { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let key = (ViewKey { image, ty, fmt, mip, mips: 1, layer, layers, min_lod: 0, comps: 0 }, aspect.as_raw());
        if let Some(&v) = self.attach_cache.get(&key) {
            return Ok((v, ext, layers));
        }
        // The view's usage is its attachment use only, as vkd3d-proton's RTV and DSV views (resource.c:8892,
        // 9008, through `vkd3d_setup_texture_view`'s VkImageViewUsageCreateInfo, 5834): inherited, a storage
        // image's STORAGE usage is invalid on a view in a format without storage (an sRGB target view, also of
        // the sRGB images `storage_needs_extended_usage` gives STORAGE; VUID-VkImageViewCreateInfo-usage-02275).
        let only = if aspect.contains(vk::ImageAspectFlags::COLOR) { vk::ImageUsageFlags::COLOR_ATTACHMENT } else { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(only);
        let ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(ty)
            .format(fmt)
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).base_mip_level(mip).level_count(1).base_array_layer(layer).layer_count(layers))
            .push_next(&mut usage);
        let v = unsafe { self.d.dev.create_image_view(&ci, None) }.map_err(|e| e.to_string())?;
        self.attach_cache.insert(key, v);
        self.attach_of.entry(image).or_default().push(key);
        Ok((v, ext, layers))
    }

    /// What a target record names of its image: (image, view format, mip, first layer, layers,
    /// the mip's extent, aspects).
    #[allow(clippy::type_complexity)]
    pub(crate) fn target_sub(&self, t: &TargetRef) -> Result<(vk::Image, vk::Format, u32, u32, u32, vk::Extent2D, vk::ImageAspectFlags), String> {
        let resource = t.resource;
        let img = self.images.get(&resource).ok_or_else(|| format!("target {resource:#x} has no image"))?;
        let (mut mip, mut layer, mut layers) = (0, 0, 1);
        let mut fmt = img.fmt;
        if let Some(d) = t.desc {
            (mip, layer, layers) = viewdesc::target(t.depth, &d);
            // The view's format where it is the image's size class (MUTABLE_FORMAT images);
            // depth images keep their own (the D3D12 path's DSV formats map to the same).
            if d[0] != 0 && !img.depth {
                if let Some((f, bpp)) = fmt::dxgi(pc_format(d[0]), false) {
                    if bpp == img.bpp {
                        fmt = f;
                    }
                }
            }
        }
        let mip = mip.min(img.mips.saturating_sub(1));
        let total = if img.desc.dimension == 4 { u32::from(img.desc.depth_or_array).max(1) >> mip } else { img.layers }.max(1);
        let layer = layer.min(total - 1);
        let layers = if layers == 0 || layers == u32::MAX { total - layer } else { layers.min(total - layer) }.max(1);
        let ext = vk::Extent2D { width: ((img.desc.width as u32) >> mip).max(1), height: (img.desc.height >> mip).max(1) };
        Ok((img.image, fmt, mip, layer, layers, ext, aspect_of(img.fmt, true)))
    }

    fn barrier_all(&self, cb: vk::CommandBuffer) {
        let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        unsafe { self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[b], &[], &[]) };
    }
}

/// Largest descriptor any binding writes (RDNA2 RADV: sampled image 64 bytes; RDNA4: 32).
pub(crate) const DESC_MAX: usize = 64;

/// A descriptor blob (at most [`DESC_MAX`] bytes), without a heap allocation per descriptor.
#[derive(Clone, Copy)]
pub(crate) struct Blob {
    data: [u8; DESC_MAX],
    len: usize,
}

impl Blob {
    pub(crate) fn new(len: u64) -> Blob {
        assert!(len <= DESC_MAX as u64, "descriptor of {len} bytes");
        Blob { data: [0; DESC_MAX], len: len as usize }
    }
}

impl std::ops::Deref for Blob {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.data[..self.len]
    }
}

impl std::ops::DerefMut for Blob {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.data[..self.len]
    }
}

pub(crate) fn hash_bytes(b: &[u8]) -> u64 {
    // FNV-1a over 8-byte words: cheap, enough to see a texture change.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut words = b.chunks_exact(8);
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x100_0000_01b3);
    }
    for &x in words.remainder() {
        h = (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
    }
    h ^ b.len() as u64
}

fn aspect_of(f: vk::Format, all: bool) -> vk::ImageAspectFlags {
    if fmt::is_depth(f) {
        if all && fmt::has_stencil(f) { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH }
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

/// The t255 buffer's layout, as boxon-vkshader's `emit::shader` has it (checked against it in
/// `tests::slot_tables_match_the_translator`): one stride dword per view heap slot, then from
/// `VIEW_ADDRESSES` two dwords per slot, the title address of the buffer view there (0 for any
/// other view). Shaders that pick a buffer view at a computed index and walk the memory behind it
/// read its address from the second table. vkback had only the first (8 MiB): those reads went past
/// the buffer's end.
/// The layout is the translator's, imported (CONTRACTS.md C7: one definition).
const SLOT_STRIDES_COUNT: u64 = boxon_vkshader::emit::SLOT_STRIDES_COUNT as u64;
const VIEW_ADDRESSES: u64 = boxon_vkshader::emit::VIEW_ADDRESSES as u64;
const SLOT_STRIDES_BYTES: u64 = boxon_vkshader::emit::SLOT_STRIDES_BYTES as u64;

/// Why `view_range` has no range: the two causes end differently (`slotwrite::Exit`), and were one
/// `None` counted as "view dimension not supported" until 2026-11-28 (audit A2).
enum NoRange {
    /// `viewdesc::range` does not know the view's dimension: for good.
    Dimension,
    /// The view starts below the image's first level (`Img::base`): until the image has it.
    BelowBase,
}

/// Mip/layer range and view type of a D3D12 SRV/UAV description (`viewdesc::range`), in the
/// image's levels (`Img::base`).
fn view_range(srv: bool, d: &[u32; 10], img: &Img) -> Result<(vk::ImageViewType, u32, u32, u32, u32), NoRange> {
    let (ty, mip, mips, layer, layers) = viewdesc::range(srv, d, img.mips + img.base, img.layers).ok_or(NoRange::Dimension)?;
    Ok((ty, mip.checked_sub(img.base).ok_or(NoRange::BelowBase)?, mips, layer, layers))
}

impl Backend for VulkanBackend {
    fn tick(&mut self, seq: u64) {
        // The Execute's own tick is the largest so far: the lists it runs were recorded earlier.
        self.cur_seq = self.cur_seq.max(seq);
        self.texw.stream = self.cur_seq;
    }

    fn create_object(&mut self, obj: &Object) {
        let t0 = crate::tick::Tick::now();
        let mut body = || {
        match &obj.kind {
            Kind::DescriptorHeap { kind, count, start, flags } => {
                // Only shader-visible heaps own slots of the descriptor buffers (all of them share
                // its index space). A CPU-only heap's slots, written there, landed on the bound
                // heap's slots of the same index: heapsync/hs3-hs4, once every heap was made at its
                // creation (dozens of the title's staging heaps), culled the world's near geometry.
                if flags & 1 == 0 {
                    return;
                }
                // Placed in title memory (`start`, only when boxon-gpu-vk's test says so:
                // `objects::placed_heap_start`), else boxon-gpu-vk's own memory, whose address it
                // notes with the creation.
                if let Some(s) = start.or(obj.addresses.first().copied()) {
                    // A live heap whose range the new one overlaps (rule 32: two live heaps never
                    // share memory; a released one is gone from `heaps`, `destroy_object`).
                    let bytes = |k: u32, n: u32| u64::from(n) * if k == 0 { 32 } else { 16 };
                    let end = s + bytes(*kind, *count);
                    if let Some(o) = self.heaps.values().find(|h| h.start < end && s < h.start + bytes(h.kind, h.count)) {
                        let ex = format!("new kind {kind} {s:#x}+{:#x}, live kind {} {:#x}+{:#x}", end - s, o.kind, o.start, bytes(o.kind, o.count));
                        self.note("shader-visible descriptor heap made over a live one", || ex);
                    }
                    self.heaps.insert(obj.id, Heap { kind: *kind, start: s, count: *count });
                    self.rebuild_view_heaps();
                }
            }
            Kind::Signature { args, .. } => {
                if let Some(t) = args.first() {
                    self.signatures.insert(obj.id, IndirectKind::from_type(*t));
                }
            }
            Kind::Pipeline(p) => {
                // Started by the warm-up for this same pipeline: what is built or being made stays.
                let warmed = self.warm_inserted.remove(&obj.id) && self.warm_infos.remove(&obj.id).is_some_and(|(k, _)| warm::key(p, &self.cfg.shaders) == Some(k));
                self.pipelines.insert(obj.id, p.clone());
                if !warmed {
                    self.built.remove(&obj.id);
                    self.making.remove(&obj.id);
                }
            }
            Kind::Resource(r) => {
                if let Some(d) = r.desc.filter(|d| !d.is_buffer()) {
                    if self.images.contains_key(&obj.id) {
                        return;
                    }
                    if self.live && d.flags & 7 == 0 && self.memory_short() {
                        // Made when a slot or a copy first names it (`ensure_image`): by use.
                        self.let_go.1 += 1;
                        self.lazy.insert(obj.id, (d, frame::texture::TexKey::Object(obj.id)));
                        return;
                    }
                    match self.make_image(&d, obj.id, Some(frame::texture::TexKey::Object(obj.id))) {
                        Ok(i) => {
                            self.images.insert(obj.id, i);
                            // Written by the GPU: what views placed at its address show (`alias_at`).
                            if d.flags & 7 != 0 {
                                if let Some(a) = r.address.or(obj.addresses.first().copied()).or_else(|| r.heap.and_then(|(h, off)| self.cfg.heap_addrs.get(&h).map(|b| b + off))) {
                                    if a == 0 {
                                        self.at_zero.2 += 1;
                                    }
                                    self.target_at(a, obj.id);
                                }
                            }
                            if self.live {
                                self.unnamed.insert(obj.id, (std::time::Instant::now(), self.frame_no));
                            }
                        }
                        Err(e) => self.note("image creation failed", || format!("{:#x}: {e}", obj.id)),
                    }
                } else if let Some(a) = r.address.or_else(|| r.heap.and_then(|(h, off)| self.cfg.heap_addrs.get(&h).map(|b| b + off))) {
                    self.buffers.insert(obj.id, (a, r.size));
                    crate::usage::buffer(a, r.size, r.desc.map_or(0, |d| d.flags));
                } else {
                    let known = r.heap.map(|(h, _)| self.cfg.heap_addrs.contains_key(&h));
                    self.fail("buffer resource without an address", || format!("{:#x} entry {:?} heap {:?} (heap address known {known:?}) size {} noted {:x?}", obj.id, obj.entry, r.heap, r.size, obj.addresses));
                }
            }
            _ => {}
        }
    };
        body();
        self.pf("be: create_object (incl. images)", t0);
    }

    fn destroy_object(&mut self, id: Id) {
        // A shader-visible heap the title released no longer resolves slot addresses: a heap made
        // later over the same memory with another start must not find this one first
        // (`slot_index`, the sampler lookup in slotwrite.rs). As boxon-gpu-vk's descriptor.rs
        // `Heap::drop`, which takes the heap out of SHADER_HEAPS (and fork 53126284e /
        // 47747d623, a released heap's state serving the next heap at its address). Counted.
        if let Some(h) = self.heaps.remove(&id) {
            self.rebuild_view_heaps();
            self.note("shader-visible descriptor heap released (its slots resolve no more)", || format!("kind {} start {:#x} count {}", h.kind, h.start, h.count));
        }
        // An image goes with its views (a new image may get the same handle), once the GPU is past
        // the last batch that may use them. Descriptors written earlier may still name the views,
        // but the title no longer reads a destroyed resource through them (as on D3D12).
        // `VKB_KEEP_DESTROYED=1`: keep them all, as before.
        if let Some(img) = self.images.remove(&id) {
            let mut views = self.take_views(img.image);
            let indexed = self.attach_of.remove(&img.image);
            let akeys: Vec<(ViewKey, u32)> = match indexed {
                Some(k) => k,
                _ => self.attach_cache.keys().filter(|k| k.0.image == img.image).copied().collect(),
            };
            views.extend(akeys.iter().filter_map(|k| self.attach_cache.remove(k)));
            static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *KEEP.get_or_init(|| crate::envc!("VKB_KEEP_DESTROYED").is_ok_and(|v| v == "1")) {
                self.attach_views.extend(views);
                self.forget_in_place(img.image);
                self.graveyard.push(img);
            } else {
                self.retire_image(img, views, "image destroyed or superseded while descriptors show it");
            }
        }
        if self.texw.watched(id) {
            self.texw.remove(id);
            self.texw.publish();
        }
        self.tex_keys.remove(&id);
        self.fill_info.remove(&id);
        self.held_from.remove(&id);
        self.lazy.remove(&id);
        for p in PLANES {
            if let Some(t) = self.twins.remove(&(id, p)) {
                // The twin goes with its depth texture, once the GPU is past them.
                let views = self.take_views(t.image);
                self.retire_image(Img { image: t.image, mem: t.mem, desc: t.desc, fmt: t.fmt, bpp: 0, layers: 1, mips: 1, depth: false, base: 0 }, views, "depth twin destroyed while descriptors show it");
                self.inflight_temps.push((self.serial + 1, vec![t.buf]));
            }
        }
        self.twin_slots.retain(|_, v| v.0 != id);
        self.texback_gone(id);
        self.derived_texture_gone(id);
        // (Scanned only for an id it holds, `target_ids`; every insert goes through `target_at`.)
        if self.target_ids.remove(&id).is_some() {
            self.targets_at.retain(|_, v| *v != id);
        }
        self.naming.remove(&id);
        crate::slotwrite::destroyed(id, self.frame_no);
        self.unnamed.remove(&id);
        self.buffers.remove(&id);
        self.pipelines.remove(&id);
        // A pipeline being made for it is dropped when it comes (`collect_made`).
        self.making.remove(&id);
        self.pipe_failed.remove(&id);
        self.hold.gone(id);
        self.rect_refused.remove(&id);
    }

    fn slot_read(&mut self, v: &SlotView) {
        self.slot_read_at(v.addr);
    }
    fn barrier(&mut self, b: &[frame::d3d::ResBarrier]) {
        use frame::d3d::ResBarrier as B;
        // D3D12 states: these bits are write states; any other non-zero state only reads.
        const WRITES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000;
        let read_only = |s: u32| s != 0 && s & WRITES == 0;
        static SKIP_RR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let skip_rr = *SKIP_RR.get_or_init(|| crate::envc!("VKB_SYNC").map_or(true, |v| v != "title-all"));
        let needed = b.iter().any(|x| match *x {
            // A split barrier's BEGIN_ONLY half needs no synchronisation; its END_ONLY half does.
            B::Transition { flags, .. } if flags & 1 != 0 && skip_rr => false,
            // Read state to read state: no memory hazard and no write to order against.
            B::Transition { before, after, .. } if skip_rr && read_only(before) && read_only(after) => false,
            _ => true,
        });
        self.sync_stats.title_barriers += 1;
        if needed {
            self.need_barrier = true;
        } else {
            self.sync_stats.title_barriers_skipped += 1;
        }
    }
    fn barrier_groups(&mut self, _g: &[frame::d3d::BarrierGroup]) {
        self.need_barrier = true;
        self.sync_stats.title_barriers += 1;
    }
    fn sync(&mut self, _a: u32, _b: u32, _c: u64, _d: u64) {
        self.need_barrier = true;
        self.sync_stats.title_syncs += 1;
    }
    fn write_view(&mut self, v: &SlotView) {
        self.write_slot(v);
    }

    fn set_heaps(&mut self, h: &[Id]) {
        self.rec.bound_heaps.clear(); self.rec.bound_heaps.extend_from_slice(h);
    }
    fn set_pipeline(&mut self, p: Id) {
        self.rec.cur_pipeline = p;
    }
    fn set_root_constants(&mut self, stage: Stage, slot: u32, offset: u32, values: &[u32]) {
        self.rec.set_root_constants(stage, slot, offset, values);
    }
    fn set_root_table(&mut self, stage: Stage, slot: u32, handle: u64) {
        self.rec.set_root_table(stage, slot, handle);
    }
    fn set_root_view(&mut self, stage: Stage, slot: u32, address: u64) {
        static COVER: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        if let Some(c) = *COVER.get_or_init(|| crate::envc!("VKB_COVER").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())) {
            if address <= c && c < address + (1 << 24) {
                eprintln!("[cover] root view {stage:?}{slot} = {address:#x} (<=16MiB before {c:#x}) pipeline {:#x}", self.rec.cur_pipeline);
            }
        }
        self.rec.set_root_view(stage, slot, address);
    }

    fn set_targets(&mut self, t: &[TargetRef], depth: Option<TargetRef>) {
        self.rec.targets.clear(); self.rec.targets.extend_from_slice(t);
        // The draws of this list write them: copies ahead of their title memory from here on
        // (docs/xuma/one-write-path.md section 4).
        for id in t.iter().chain(depth.as_ref()).map(|r| r.resource) {
            self.gpu_wrote(id);
        }
        // The read-only planes of the DSV: the draws' depth writes and stencil write mask
        // (`pipestate::ListState::record`, as vkd3d-proton command.c:15350).
        let ro = depth.as_ref().and_then(|d| d.desc).map_or((false, false), |w| viewdesc::dsv_read_only(&w));
        self.rec.list_state.dsv_read_only = ro;
        if let Some(d) = &depth {
            self.depth_written(d.resource, [!ro.0, !ro.1]);
        }
        self.rec.depth_target = depth;
    }
    fn set_viewports(&mut self, v: &[frame::d3d::Viewport]) {
        self.rec.viewports.clear(); self.rec.viewports.extend_from_slice(v);
    }
    fn set_scissors(&mut self, r: &[frame::d3d::Rect]) {
        self.rec.scissors.clear(); self.rec.scissors.extend_from_slice(r);
    }
    fn set_topology(&mut self, t: u32) {
        self.rec.topology = t;
    }
    fn set_stencil_ref(&mut self, r: u32) {
        self.rec.list_state.stencil_ref = r;
    }
    fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.pstate.set_bounds(min, max);
        self.rec.list_state.depth_bounds = [min, max];
    }

    fn clear_rtv(&mut self, t: TargetRef, color: [f32; 4], rects: &[frame::d3d::Rect]) {
        self.gpu_wrote(t.resource);
        self.clear_color(t, color, rects);
    }
    fn clear_dsv(&mut self, t: TargetRef, flags: u32, depth: f32, stencil: u8, rects: &[frame::d3d::Rect]) {
        self.gpu_wrote(t.resource);
        self.clear_depth(t, flags, depth, stencil, rects);
    }

    fn draw(&mut self, vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32) {
        self.draw_call(DrawCall::Draw { vertex_count, instance_count, start_vertex, start_instance });
    }
    fn draw_indexed(&mut self, index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32) {
        self.draw_call(DrawCall::Indexed { index_count, instance_count, start_index, base_vertex, start_instance });
    }
    fn set_vertex_buffers(&mut self, first: u32, views: &[frame::d3d::VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(s) = self.rec.vertex_views.get_mut(first as usize + i) {
                *s = Some(*v);
            }
        }
    }
    fn set_index_buffer(&mut self, view: Option<frame::d3d::IndexView>) {
        self.rec.index_view = view;
    }
    fn set_blend_factor(&mut self, f: Option<[f32; 4]>) {
        self.rec.list_state.blend_constants = f.unwrap_or([1.0; 4]);
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)` as boxon-gpu-vk's list.rs takes it: `x`
    /// groups; one whose group count is in GPU memory (indirect) is dropped there too.
    fn dispatch_mesh_x(&mut self, groups: u32, _flags: u64, indirect: u64, _payload: u64) {
        if indirect != 0 {
            self.fail("indirect DispatchMeshX dropped (as on the D3D12 path)", || format!("{indirect:#x}"));
            return;
        }
        self.dispatch_mesh(groups, 1, 1);
    }

    /// `DispatchMesh(x, y, z)`: the title's mesh programs are one-dimensional and take `x` groups only,
    /// as boxon-gpu-vk's list.rs `dispatch_mesh` -> draw.rs `DispatchMesh(x, 1, 1)` (y and z counted when not 1,
    /// there warned once); the indirect records likewise (clamp.comp, shore-jar).
    fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        if y != 1 || z != 1 {
            self.fail("mesh dispatch with y or z groups not 1 (run as x, 1, 1)", || format!("{x} {y} {z}"));
        }
        self.draw_call(DrawCall::Mesh { x, y: 1, z: 1 });
    }

    fn execute_indirect(&mut self, sig: Id, max: u32, args: Id, args_offset: u64, count: Id, count_offset: u64) {
        let Some(cb) = self.cb else { return };
        let cb = self.pre_op(cb, INDIRECT_CLASS);
        let Some(&kind) = self.signatures.get(&sig) else {
            self.fail("ExecuteIndirect with an unknown signature", || format!("{sig:#x}"));
            return;
        };
        if max != 1 {
            self.fail("ExecuteIndirect with max != 1 (first record only)", || format!("max {max}"));
        }
        // The count buffer, as boxon-gpu-vk's clamp reads it: a count of 0 runs the record empty.
        let count_range = (count != 0).then(|| self.buffers.get(&count).copied()).flatten();
        let count_address = if count != 0 {
            count_range.and_then(|(b, _)| self.tm.as_ref().and_then(|t| t.locate(b + count_offset))).map_or_else(|| {
                self.fail("ExecuteIndirect count buffer over memory that is not committed (record runs as written)", || format!("{count:#x}+{count_offset:#x}"));
                0
            }, |l| l.device_address)
        } else {
            0
        };
        let Some(&(base, arg_size)) = self.buffers.get(&args) else {
            self.fail("indirect arguments in an unknown buffer", || format!("{args:#x}"));
            return;
        };
        // The record's own size (D3D12_DRAW_ARGUMENTS 16 B, DRAW_INDEXED 20 B, DISPATCH 12 B).
        let need = match kind {
            IndirectKind::Draw => 16,
            IndirectKind::DrawIndexed => 20,
            _ => 12,
        };
        let Some(loc) = self.span(base + args_offset, need, "indirect arguments past their buffer object run") else {
            self.fail("indirect arguments over memory that is not committed", || format!("{:#x}", base + args_offset));
            return;
        };
        // The clamp reads the record by raw device address: a record cut by its run would be read from another
        // object's bytes, so the op is not run (counted by `span` above; spans review #9).
        if loc.remaining < need {
            return;
        }
        let code = match kind {
            IndirectKind::Draw => 0u32,
            IndirectKind::DrawIndexed => 1,
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => 2,
            IndirectKind::DispatchMesh => 3,
            IndirectKind::Other(t) => {
                self.fail("indirect argument type not supported", || format!("{t}"));
                return;
            }
        };
        if crate::envc!("VKB_TRACE").is_ok() {
            let p = (base + args_offset) as *const u32;
            let w: Vec<u32> = (0..5).map(|i| unsafe { std::ptr::read_volatile(p.add(i)) }).collect();
            eprintln!("[indirect] {kind:?} args {args:#x}+{args_offset:#x} words {w:x?} pipeline {:#x}", self.rec.cur_pipeline);
        }
        let (sbuf, saddr) = {
            let s = self.scratch.as_ref().unwrap();
            (s.buf, s.addr)
        };
        let off = (self.scratch_next % SCRATCH_SLOTS) * 32;
        self.scratch_next += 1;
        let mut pc = [0u8; 32];
        pc[..8].copy_from_slice(&loc.device_address.to_le_bytes());
        pc[8..16].copy_from_slice(&(saddr + off).to_le_bytes());
        pc[16..20].copy_from_slice(&code.to_le_bytes());
        let tag = self.clamp_tags.tag(self.scratch_next, self.rec.cur_pipeline, self.present_no);
        pc[20..24].copy_from_slice(&tag.to_le_bytes());
        pc[24..32].copy_from_slice(&count_address.to_le_bytes());
        if self.marks_on && self.prof_indirect.len() < MK_CAP as usize {
            self.prof_indirect.push((self.rec.cur_pipeline, off, code));
        }
        if self.precise && !self.direct {
            // Under D3D12 rules the arguments are final at the epoch's barrier: clamp them in its prologue.
            self.epoch_clamps.push(pc);
        } else if self.direct {
            // C9.2 (closure C3): the shared prologue reads the record before the ops recorded since
            // it opened; one that may store (root views overlapping the record, or any store of a
            // program: `pro_stores`) puts this clamp at its own op.
            let overlaps_uav = self.clamp_pro.is_some() && (self.pro_uav_overlaps(base, arg_size, count_range) || self.pro_stores);
            if overlaps_uav {
                self.sync_stats.clamp_splits += 1;
            }
            let at_risk = overlaps_uav && !self.epoch_copies.is_empty();
            if at_risk {
                let p = self.rec.cur_pipeline;
                self.fail("C9: ExecuteIndirect clamped in its epoch's prologue after ops that may write its record (staged descriptor copies keep it there)", || format!("pipeline {p:#x} kind {kind:?}"));
            }
            let (pro, inline) = self.split_clamp_prologue(cb, overlaps_uav);
            self.record_clamp(pro, inline, &pc);
            self.sync_stats.clamps += 1;
            if at_risk && crate::envc!("VKB_CLAMP_VERIFY").is_ok_and(|v| v == "1") && matches!(kind, IndirectKind::Dispatch | IndirectKind::DispatchSingle) {
                let body = self.cb.unwrap_or(cb);
                self.verify_clamp(body, &pc);
            }
        } else {
            unsafe {
                self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.clamp.0);
                self.vk.cmd_push_constants(cb, self.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.vk.cmd_dispatch(cb, 1, 1, 1);
            }
            self.bound.0 = vk::CommandBuffer::null();
        }
        self.dirty = true;
        if !self.batch {
            self.sync_op(|| "clamp".to_string());
            if let Some(sc) = &self.scratch {
                let w: Vec<u32> = (0..5).map(|i| unsafe { std::ptr::read_volatile((sc.ptr.add(off as usize) as *const u32).add(i)) }).collect();
                // Per-op mode (the live trace frame): the record in title memory now, every op before
                // it having run (the clamp itself runs in the epoch's prologue, later).
                let mut raw = [0u8; 20];
                let ok = crate::live::peek_small(base + args_offset, &mut raw);
                let r: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let _ = &w;
                eprintln!("[indirect-src] {kind:?} {} {:x?} pipeline {:#x} at {base:#x}+{args_offset:#x} buffer {args:#x}", if ok { "read" } else { "unreadable" }, r, self.rec.cur_pipeline);
            }
            if self.cb.is_none() {
                return;
            }
        }
        let cb = self.cb.unwrap_or(cb);
        let _ = cb;
        match kind {
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => self.dispatch_call(None, Some((sbuf, off))),
            k => self.draw_call(DrawCall::Indirect { kind: k, buffer: sbuf, offset: off }),
        }
        self.indirects += 1;
    }

    fn copy_buffer_region(&mut self, dst: Id, dst_offset: u64, src: Id, src_offset: u64, len: u64) {
        let Some(cb) = self.cb else { return };
        let (Some(&(db, _)), Some(&(sb, _))) = (self.buffers.get(&dst), self.buffers.get(&src)) else {
            self.fail("buffer copy of an unknown buffer", || format!("{dst:#x} <- {src:#x}"));
            return;
        };
        self.copy_memory_range(cb, db + dst_offset, sb + src_offset, len);
    }

    fn resolve_queries(&mut self, _heap: Id, kind: u32, _first: u32, count: u32, buffer: Id, offset: u64) {
        self.resolve_query_data(kind, count, buffer, offset);
    }

    fn write_value(&mut self, address: u64, value: u64, bits: u8) {
        self.write_label(address, value, bits);
    }

    fn copy_memory(&mut self, dst: u64, src: u64, len: u64, _flags: u32) {
        let Some(cb) = self.cb else { return };
        self.copy_memory_range(cb, dst, src, len);
    }

    fn copy_resource(&mut self, dst: Id, src: Id) {
        self.ensure_image(dst);
        self.ensure_image(src);
        self.used_now(src);
        self.census_copy_dst(dst);
        self.gpu_wrote(dst);
        self.twin_copy_use(dst, src);
        let Some(cb) = self.cb else { return };
        let cb = self.pre_op(cb, "op: copy");
        if let (Some(&(db, dsz)), Some(&(sb, ssz))) = (self.buffers.get(&dst), self.buffers.get(&src)) {
            self.copy_memory_range(cb, db, sb, dsz.min(ssz));
            return;
        }
        if !self.images.contains_key(&dst) || !self.images.contains_key(&src) {
            self.fail("CopyResource of unknown resources", || format!("{dst:#x} <- {src:#x}"));
            return;
        }
        let ext = |i: &Img| match i.desc.dimension {
            4 => vk::Extent3D { width: i.desc.width as u32, height: i.desc.height, depth: u32::from(i.desc.depth_or_array) },
            _ => vk::Extent3D { width: i.desc.width as u32, height: i.desc.height.max(1), depth: 1 },
        };
        let (Some(&d), Some(&s)) = (self.images.get(&dst), self.images.get(&src)) else { return };
        if d.depth != s.depth {
            // Depth with colour: each mip and layer of the depth plane through a buffer (copysub.rs).
            for n in 0..d.mips.min(s.mips) * d.layers.min(s.layers) {
                let (m, l) = (n % d.mips.min(s.mips), n / d.mips.min(s.mips));
                let e = ext(&s);
                let r = vk::ImageCopy::default().src_subresource(copysub::sub_layers(s.fmt, s.mips, s.layers, l * s.mips + m)).dst_subresource(copysub::sub_layers(d.fmt, d.mips, d.layers, l * d.mips + m)).extent(vk::Extent3D { width: (e.width >> m).max(1), height: (e.height >> m).max(1), depth: (e.depth >> m).max(1) });
                self.copy_image_region(cb, &s, &d, r);
            }
            self.dirty = true;
            self.sync_op(|| format!("copy resource {dst:#x} <- {src:#x}"));
            return;
        }
        let regions: Vec<_> = (0..d.mips.min(s.mips))
            .map(|m| {
                let sub = |i: &Img| vk::ImageSubresourceLayers::default().aspect_mask(aspect_of(i.fmt, true)).mip_level(m).layer_count(i.layers.min(d.layers));
                let e = ext(&s);
                vk::ImageCopy::default().src_subresource(sub(&s)).dst_subresource(sub(&d)).extent(vk::Extent3D { width: (e.width >> m).max(1), height: (e.height >> m).max(1), depth: (e.depth >> m).max(1) })
            })
            .collect();
        unsafe { self.vk.cmd_copy_image(cb, s.image, vk::ImageLayout::GENERAL, d.image, vk::ImageLayout::GENERAL, &regions) };
        self.dirty = true;
        self.sync_op(|| format!("copy resource {dst:#x} <- {src:#x}"));
    }

    fn copy_texture_region(&mut self, dst: Option<TexLoc>, x: u32, y: u32, z: u32, src: Option<TexLoc>, b: Option<frame::d3d::Box3>) {
        let Some(cb) = self.cb else { return };
        if let (Some(d), Some(s)) = (dst, src) {
            self.twin_copy_use(d.resource, s.resource);
        }
        let cb = self.pre_op(self.cb.unwrap_or(cb), "op: copy");
        let (Some(dst), Some(src)) = (dst, src) else { return };
        // An empty source box copies nothing, in every direction (D3D12; vkd3d-proton
        // command.c:11151-11155 returns on `!validate_d3d12_box(src_box)`). Counted: the extents
        // below were plain subtractions of the title's words before.
        if let Some(bx) = b.filter(|bx| matches!(copysub::box_extent(bx), (0, _, _) | (_, 0, _) | (_, _, 0))) {
            self.fail("texture copy with an empty source box (nothing copied)", || format!("{bx:?}: {:#x} <- {:#x}", dst.resource, src.resource));
            return;
        }
        self.ensure_image(dst.resource);
        self.ensure_image(src.resource);
        self.used_now(src.resource);
        self.census_copy_dst(dst.resource);
        self.gpu_wrote(dst.resource);
        use frame::d3d::TexLocKind::*;
        match (dst.what, src.what) {
            (Subresource(n), Placed { offset, width, height, depth, row_pitch, format }) => {
                let (Some(_), Some(&(base, _))) = (self.images.get(&dst.resource), self.buffers.get(&src.resource)) else {
                    self.fail("texture upload of unknown resources", || format!("{:#x} <- {:#x}", dst.resource, src.resource));
                    return;
                };
                // One GPU range (`upload_source`; memory umem does not back is a rule-32 error).
                let Some((sbuf, soff)) = self.upload_source(base + offset, format, width, height, depth, row_pitch, dst.resource) else {
                    return;
                };
                let img = &self.images[&dst.resource];
                let sub = copysub::sub_layers(img.fmt, img.mips, img.layers, n);
                let bpp = copysub::plane_texel_bytes(img.fmt, sub.aspect_mask).or(fmt::dxgi(format, false).map(|f| f.1)).unwrap_or(img.bpp);
                // The source box: its corner is an offset into the footprint (`footprint_corner`, as
                // vkd3d-proton command.c:9551-9557 adds it; until 2026-11-28 the copy read the
                // footprint's top-left texels whatever the box named, audit A27), its extent the
                // copy's. The corner is counted in the footprint's own format, as the reference's
                // `src_format`; the image's where that format is not mapped.
                let (w, h, d) = b.map_or((width, height, depth), |b| copysub::box_extent(&b));
                let mut corner = 0;
                if let Some(b) = b {
                    if b.right > width || b.bottom > height || b.back > depth.max(1) {
                        // Not valid in D3D12, and its rows would be read past the memory
                        // `upload_source` found for the footprint.
                        self.fail("texture upload with a source box outside its footprint (not copied)", || format!("box {b:?} of {width}x{height}x{depth} into {:#x}", dst.resource));
                        return;
                    }
                    if (b.left, b.top, b.front) != (0, 0, 0) {
                        let (fbc, fbytes) = fmt::dxgi(format, false).map_or((fmt::is_bc(img.fmt), bpp), |f| (fmt::is_bc(f.0), f.1));
                        corner = copysub::footprint_corner(fbc, fbytes, row_pitch, height, (b.left, b.top, b.front));
                        self.note("texture upload with a source box whose corner is not (0, 0, 0) (offset into the footprint)", || format!("box {b:?} of {width}x{height}x{depth} pitch {row_pitch}: +{corner:#x} into {:#x}", dst.resource));
                    }
                }
                let img = &self.images[&dst.resource];
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(soff + corner)
                    .buffer_row_length(if fmt::is_bc(img.fmt) { row_pitch / bpp * 4 } else { row_pitch / bpp })
                    .buffer_image_height(height)
                    .image_subresource(sub)
                    .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: d.max(1) });
                unsafe { self.vk.cmd_copy_buffer_to_image(cb, sbuf, img.image, vk::ImageLayout::GENERAL, &[region]) };
            }
            (Placed { offset, row_pitch, width, height, format, depth }, Subresource(n)) => {
                let (Some(_), Some(&(base, _))) = (self.images.get(&src.resource), self.buffers.get(&dst.resource)) else {
                    self.fail("texture readback of unknown resources", || format!("{:#x} -> {:#x}", src.resource, dst.resource));
                    return;
                };
                self.derived_gpu_wrote(base + offset, u64::from(row_pitch) * u64::from(height.max(1)) * u64::from(depth.max(1)), None);
                self.read_back(cb, src.resource, n, base + offset, (format, width, height, depth, row_pitch), (x, y, z), b);
            }
            (Subresource(dn), Subresource(sn)) => {
                let (Some(&d), Some(&s)) = (self.images.get(&dst.resource), self.images.get(&src.resource)) else {
                    self.fail("texture copy of unknown resources", || format!("{:#x} <- {:#x}", dst.resource, src.resource));
                    return;
                };
                let e = |v: u32| (v >> (sn % s.mips)).max(1);
                let (w, h, dp) = match s.desc.dimension {
                    4 => (e(s.desc.width as u32), e(s.desc.height), e(u32::from(s.desc.depth_or_array))),
                    _ => (e(s.desc.width as u32), e(s.desc.height), 1),
                };
                let (bx, by, bz) = b.map_or((0, 0, 0), |b| (b.left, b.top, b.front));
                let (bw, bh, bd) = b.map_or((w, h, dp), |b| copysub::box_extent(&b));
                let region = vk::ImageCopy::default()
                    .src_subresource(copysub::sub_layers(s.fmt, s.mips, s.layers, sn))
                    .src_offset(vk::Offset3D { x: bx as i32, y: by as i32, z: bz as i32 })
                    .dst_subresource(copysub::sub_layers(d.fmt, d.mips, d.layers, dn))
                    .dst_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                    .extent(vk::Extent3D { width: bw, height: bh, depth: bd.max(1) });
                self.copy_image_region(cb, &s, &d, region);
            }
            _ => self.fail("texture copy kind not supported", || String::new()),
        }
        self.dirty = true;
        self.sync_op(|| format!("texture copy {:#x} <- {:#x}", dst.resource, src.resource));
    }

    /// ResolveSubresource. Arguments used: both subresources, clipped to the smaller extent
    /// (`resolve_extent`). Ignored, against the reference: `format`. vkd3d-proton picks the path
    /// from it and the resources' formats (command.c:12755-12810
    /// `d3d12_command_list_resolve_subresource` -> `select_resolve_path(.., format, mode)`), with a
    /// render-pass or compute resolve in the given typed format; here it is vkCmdResolveImage in
    /// the images' own format, and a typeless image is an integer one in vkback (fmt.rs `dxgi`),
    /// which Vulkan resolves by taking one sample, not the average: unresolved edges. Not proven
    /// that the title does this; the note below counts it (audit A28). If it fires: resolve
    /// through a pass with views in `format`.
    fn resolve(&mut self, dst: Id, dst_sub: u32, src: Id, src_sub: u32, format: u32) {
        self.gpu_wrote(dst);
        self.twin_copy_use(dst, src);
        let Some(cb) = self.cb else { return };
        let cb = self.pre_op(cb, "op: copy");
        let (Some(&d), Some(&s)) = (self.images.get(&dst), self.images.get(&src)) else {
            self.fail("resolve of unknown resources", || format!("{dst:#x} <- {src:#x}"));
            return;
        };
        // vkCmdResolveImage takes colour images of one format; others are counted, not recorded (invalid).
        if s.depth || d.depth || s.fmt != d.fmt {
            self.fail("resolve not recorded (depth, or formats differ: needs a render-pass resolve)", || format!("{dst:#x} {:?} <- {src:#x} {:?}", d.fmt, s.fmt));
            return;
        }
        if fmt::is_vk_integer(s.fmt) && !fmt::is_integer(format) {
            self.fail("resolve of an integer-mapped (typeless) image in a format that is not an integer one: one sample taken, not the average", || format!("{dst:#x} <- {src:#x} {:?} (resource format {}), resolve format {format}", s.fmt, s.desc.format));
        }
        let (ss, ds) = (copysub::sub_layers(s.fmt, s.mips, s.layers, src_sub), copysub::sub_layers(d.fmt, d.mips, d.layers, dst_sub));
        let ext = copysub::resolve_extent((s.desc.width as u32, s.desc.height), (d.desc.width as u32, d.desc.height), ss.mip_level, ds.mip_level);
        let r = vk::ImageResolve::default().src_subresource(ss).dst_subresource(ds).extent(ext);
        unsafe { self.vk.cmd_resolve_image(cb, s.image, vk::ImageLayout::GENERAL, d.image, vk::ImageLayout::GENERAL, &[r]) };
        self.dirty = true;
    }

    fn begin_list(&mut self, list: Id, _allocator: Id, pipeline: Id) {
        // A list starts from the default state, as boxon-gpu-vk's `State::reset` (draw.rs:960,
        // `*self = State::default(); self.pipeline = pipeline`) and D3D12's Reset: no heaps,
        // roots, buffers or targets, the default viewports, topology, stencil reference and
        // blend factor (D3D12_DEFAULT_BLEND_FACTOR_* = 1.0), and the list's initial pipeline (0:
        // none). An indexed draw before the list's own IASetIndexBuffer used the previous list's
        // buffer, and a dispatch before its own tables would read the previous list's.
        self.rec.reset(pipeline);
        self.pro_root_uavs.clear();
        self.pro_stores = false;
        self.status.push(ListStatus { list, ..Default::default() });
        let seq = self.cur_seq;
        if self.tm.as_ref().is_some_and(|t| t.pending_until(seq)) {
            // CPU memory writes must not race batches still running on the GPU.
            self.wait_gpu();
            let t0 = crate::tick::Tick::now();
            if let Some(t) = self.tm.as_mut() {
                t.apply_until(seq);
            }
            self.pf("replay: apply CPU memory writes", t0);
        }
        // Copies of views not on 4 bytes are made afresh in each list (CPU writes between lists
        // pass no barrier the sync epochs count); covers present too, the next frame's reads come
        // in new lists.
        self.exact.stale_all();
        if self.snap.is_none() {
            if let Some((a, n)) = crate::envc!("VKB_DIFFBUF").ok().and_then(|v| v.split_once(',').map(|(a, n)| (a.to_owned(), n.to_owned()))) {
                if let (Ok(a), Ok(n)) = (u64::from_str_radix(a.trim_start_matches("0x"), 16), n.parse::<usize>()) {
                    if self.tm.as_ref().is_some_and(|t| t.is_committed(a, n as u64)) {
                        let mut v = vec![0u8; n];
                        for i in 0..n / 4096 {
                            unsafe { std::ptr::copy_nonoverlapping((a as usize + i * 4096) as *const u8, v.as_mut_ptr().add(i * 4096), 4096) };
                        }
                        self.snap = Some((a, v));
                    }
                }
            }
        }
        // The issues per list are for vk-replay's report (`status`); live never reads them, and the
        // copy of every issue name per list was ~200 map copies a present (coordinator, perf-9).
        let issues = if self.live { BTreeMap::new() } else { self.issues.iter().map(|(k, v)| (k.clone(), v.n)).collect() };
        self.list_start = (self.dispatches, self.draws, self.indirects, issues);
        // Taped for the recording threads in live batches (tape.rs); per-op mode submits real ones itself.
        self.vk.list_taping.set(self.vk.taping(self.live && self.batch && !self.qstats && self.submitter.is_some()));
        let cb = self.vk.new_cb();
        self.bound.0 = vk::CommandBuffer::null();
        self.cb = Some(cb);
        self.ts(cb);
        self.cb_gen += 1;
        if self.marks_on && self.marks.len() < MK_CAP as usize {
            self.prof_tags.list_start(list);
        }
        self.mark(cb, "other (list start, non-op commands)");
        if self.direct {
            // Lists are decided serially on the renderer thread before tape replay, so `self.since`
            // and `pending` already hold the exact writes since the last barrier; mark a
            // barrier point for the first op of the list so it emits a narrow barrier (or skips if empty).
            self.need_barrier = true;
        }
    }
    fn end_list(&mut self, _list: Id) {
        self.twins_to_depth();
        self.textures_back();
        let (d0, w0, i0, ref is0) = self.list_start;
        if let Some(st) = self.status.last_mut() {
            st.dispatches = self.dispatches - d0;
            st.draws = self.draws - w0;
            st.indirects = self.indirects - i0;
            for (k, v) in self.issues.iter().filter(|_| !self.live) {
                let d = v.n - is0.get(k).copied().unwrap_or(0);
                if d > 0 {
                    st.issues.insert(k.clone(), d);
                }
            }
        }
        self.close_clamps();
        if let Some(cb) = self.cb.take() {
            if self.precise && !(self.direct && self.epoch_copies.is_empty() && self.epoch_clamps.is_empty()) {
                self.close_epoch(cb);
            } else {
                self.end_pass(cb);
                self.mark(cb, "end");
                self.ts(cb);
                self.vk.end(cb);
                self.ended.push(cb);
            }
        }
    }
    fn submit(&mut self, _queue: Id, lists: &[Id]) {
        if self.ended.is_empty() || self.lost {
            return;
        }
        let mut cbs = std::mem::take(&mut self.ended);
        let mut cuts = std::mem::take(&mut self.slot_cuts);
        self.scope_ops = 0;
        // The setup work (image init, uploads, fills) goes first, in the same submission.
        let setup = self.take_setup();
        if let Some((first, _)) = &setup {
            cbs.splice(0..0, first.iter().copied());
            for c in &mut cuts {
                c.at += first.len();
            }
        }
        let seq = self.cur_seq;
        if crate::envc!("VKB_TRACE").is_ok() {
            eprintln!("[submit] lists {:x?}", lists);
        }
        self.bump_serial();
        // The authority of the copies (texwatch.rs): fills recorded from now on run after these lists.
        self.texw.submitted();
        let cpu_open = !self.texw.cpu_open.is_empty();
        // Taped lists go to the recording threads now; the submission waits for them (tape.rs).
        let tapes = self.vk.take(&cbs, self.serial, self.timeline);
        let r = if self.submitter.is_some() && self.batch {
            self.vk.pending.borrow_mut().extend(tapes);
            let base = self.held.borrow().0.len();
            self.held_cuts.borrow_mut().extend(cuts.into_iter().map(|mut c| {
                c.at += base;
                c
            }));
            self.held.borrow_mut().0.extend_from_slice(&cbs);
            self.held.borrow_mut().1 = self.serial;
            self.flush_held();
            Ok(())
        } else {
            self.flush_held();
            let t0 = crate::tick::Tick::now();
            let mut real = cbs.clone();
            tape::resolve(&mut real, tapes.as_slice());
            // The submission begins with its slot update (slotstore.rs); C9-10: each later scope's
            // update at its cut.
            if cuts.is_empty() {
                if let Some(cb) = self.slot_update_cb(self.serial) {
                    real.insert(0, cb);
                }
            } else if let Some(store) = self.slots.clone() {
                self.aside_join();
                let last = self.aside_take_updates_pub().into_iter().chain(self.gather_now(Some(self.serial))).collect();
                crate::submit::place_slot_scopes(&store, self.serial, &mut real, cuts, last);
            }
            let r = self.d.submit(&real, Some((self.timeline, self.serial)), vk::Fence::null());
            self.pf("rec: vkQueueSubmit", t0);
            r
        };
        if let Err(e) = r {
            eprintln!("[submit] FAILED for lists {:x?}: {e}", lists);
            self.note("submit failed (device lost?)", || format!("{lists:x?}: {e}"));
            self.lost = true;
            // The timeline never reaches a serial that was not submitted: queue signals take the
            // last one submitted, so the title's fences still move (with nothing drawn).
            self.serial -= 1;
            return;
        }
        self.vk.ledger.submitted(&cbs, self.serial);
        self.inflight.push((self.serial, cbs));
        if let Some((_, temps)) = setup {
            self.inflight_temps.push((self.serial, temps));
        }
        self.submits += 1;
        if cpu_open {
            // Title memory stays the authority of the copies the CPU is storing into (texback.rs).
            self.cpu_open_after_submit();
        }
        if !self.batch || crate::envc!("VKB_PEEK").is_ok() {
            self.wait_gpu();
        }
        if self.stage_head > STAGE_SIZE / 2 {
            // The staging ring restarts only when nothing can still read it.
            self.wait_gpu();
            self.stage_head = 0;
        }
        self.retire();
        if let Ok(p) = crate::envc!("VKB_PEEK") {
            for a in p.split(',') {
                if let Ok(a) = u64::from_str_radix(a.trim_start_matches("0x"), 16) {
                    if !self.tm.as_ref().is_some_and(|t| t.is_committed(a, 24)) {
                        eprintln!("[peek] {a:#x} not committed");
                        continue;
                    }
                    let w: Vec<u32> = (0..6).map(|i| unsafe { std::ptr::read_volatile((a as *const u32).add(i)) }).collect();
                    eprintln!("[peek] seq {seq} {a:#x}: {w:x?}");
                }
            }
        }
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        // Pass E: the title's own structure builder still running (the hybrid builder): its cost.
        if self.hwrt.is_some() && self.builders.contains(&self.rec.cur_pipeline) {
            self.hwrt_builder_dispatches += 1;
        }
        self.dispatch_call(Some((x, y, z)), None);
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        if let Some(w) = self.workers.as_ref() {
            w.close();
        }
        if let Some(path) = self.pcache_path.as_ref().filter(|_| self.pcache_off.is_none()) {
            let _ = pipejob::save_cache(&self.d.dev, self.pcache, path);
        }
        // The helper writes the descriptor buffers freed below.
        self.aside_join();
        unsafe {
            let _ = self.d.dev.device_wait_idle();
            self.vk.shutdown();
            for (_, p) in self.built.drain() {
                self.d.dev.destroy_pipeline(p.pipeline, None);
                self.d.dev.destroy_pipeline_layout(p.layout, None);
                self.d.dev.destroy_descriptor_set_layout(p.set2_layout, None);
                for s in p.samplers {
                    self.d.dev.destroy_sampler(s, None);
                }
            }
            for v in self.buffer_views.drain(..) {
                self.d.dev.destroy_buffer_view(v, None);
            }
            for v in self.attach_views.drain(..) {
                self.d.dev.destroy_image_view(v, None);
            }
            self.attach_of.clear();
            for (_, v) in self.attach_cache.drain() {
                self.d.dev.destroy_image_view(v, None);
            }
            for (_, views, img) in self.retired.drain(..) {
                for v in views {
                    self.d.dev.destroy_image_view(v, None);
                }
                if let Some(i) = img {
                    self.d.dev.destroy_image(i.image, None);
                    umem::budget::free_memory(&self.d.dev, i.mem);
                }
            }
            for i in self.graveyard.drain(..) {
                self.d.dev.destroy_image(i.image, None);
                umem::budget::free_memory(&self.d.dev, i.mem);
            }
            self.views_of.clear();
            for (_, v) in self.views.drain() {
                self.d.dev.destroy_image_view(v, None);
            }
            for (_, i) in self.images.drain() {
                self.d.dev.destroy_image(i.image, None);
                umem::budget::free_memory(&self.d.dev, i.mem);
            }
            for (_, (i, _)) in self.nulls.drain() {
                self.d.dev.destroy_image(i.image, None);
                umem::budget::free_memory(&self.d.dev, i.mem);
            }
            for b in [self.strides.take(), self.zero_buf.take(), self.fill_zeros.take()].into_iter().flatten() {
                self.d.free_buf(b);
            }
            self.arena_of.clear();
            self.arena.destroy(&self.d.dev);
            for (b, _) in [self.fill_ring.take(), self.run_ring.take(), self.upload_ring.take()].into_iter().flatten() {
                self.d.free_buf(b);
            }
            self.tm = None;
            self.wait_gpu();
            for b in std::mem::take(&mut self.setup_temps) {
                self.d.free_buf(b);
            }
            self.d.free_buf(std::mem::replace(&mut self.dbuf0, Buf { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), size: 0, addr: 0 }));
            // (No thread uses the store now: the helper joined, the submissions drained, the GPU idle.)
            if let Some(s) = self.slots.take() {
                s.destroy();
            }
            if let Some(m) = &self.d.keep {
                m.set_reader_timeline(vk::Semaphore::null());
            }
            self.d.dev.destroy_semaphore(self.timeline, None);
            self.d.dev.destroy_pipeline(self.clamp.0, None);
            self.d.dev.destroy_pipeline_layout(self.clamp.1, None);
            if let Some(b) = self.clamp_rep.take() {
                self.d.free_buf(b);
            }
            if let Some(b) = self.flat_past.take() {
                self.d.free_buf(b);
            }
            if let Some(b) = self.scratch.take() {
                self.d.free_buf(b);
            }
            self.d.dev.destroy_pipeline(self.slot_probe, None);
            self.d.dev.destroy_pipeline_layout(self.pipe_layout, None);
            for l in self.set_layouts {
                self.d.dev.destroy_descriptor_set_layout(l, None);
            }
            for s in self.heap_samplers.drain(..) {
                self.d.dev.destroy_sampler(s, None);
            }
            for s in &self.samplers {
                self.d.dev.destroy_sampler(*s, None);
            }
        }
    }
}

#[allow(dead_code)]
fn _unused(_: Buf) {}

/// boxon-gpu-vk `sampler::console`: the console's 27-word sampler description as the D3D12 13-word one.
fn console_sampler(words: &[u32; 27]) -> [u32; 13] {
    let (mag, min, mip, mode) = (words[1], words[2], words[3], words[5]);
    let linear = |f: u32| u32::from(f == 1 || f == 3);
    let aniso = mag >= 2 || min >= 2;
    let compare = words[16];
    let compares = (2..=7).contains(&compare);
    let reduction = match mode {
        1 => 2,
        2 => 3,
        _ => u32::from(compares),
    };
    // boxon-gpu-vk `sampler::Fields::host`: anisotropic with point mips (Vulkan has it, so its
    // `aniso_point_mip` is true here), LODs made finite, max at least min, and no mip filter
    // clamping sampling to the minimum LOD.
    let filter = if aniso { 0x54 | u32::from(mip == 2) } else { linear(min) << 4 | linear(mag) << 2 | u32::from(mip == 2) };
    let lod = |w: u32, fallback: f32| {
        let v = f32::from_bits(w);
        if v.is_nan() { fallback } else { v.clamp(-f32::MAX, f32::MAX) }
    };
    let min_lod = lod(words[9], 0.0);
    let max_lod = if mip == 0 { min_lod } else { lod(words[10], min_lod).max(min_lod) };
    let bias = f32::from_bits(words[11]);
    let bias = if bias.is_nan() { 0.0 } else { bias.clamp(-16.0, 15.99) };
    // Address modes outside 1..=5 become clamp, as there (boxon-gpu-vk sampler.rs `address_mode`). The
    // console's encoding of these words is not proven (the reference's 1..=5 are D3D12's enum): a value
    // outside it is a rule-32 error, so a title that uses another encoding shows up at once.
    let address = |m: u32| {
        if (1..=5).contains(&m) {
            m
        } else {
            umem::loud::fail("console sampler address mode outside 1..5 (clamp taken)", || format!("vkback: mode {m}; sampler words {words:x?}"));
            3
        }
    };
    if aniso && !(1..=16).contains(&words[13]) {
        // boxon-gpu-vk `Fields::host` clamps to 1..=16 too; a log2 encoding would land here (rule 32).
        umem::loud::fail("console sampler anisotropy outside 1..16 (clamped)", || format!("vkback: anisotropy word {}; sampler words {words:x?}", words[13]));
    }
    [
        reduction << 7 | filter,
        address(words[6]),
        address(words[7]),
        address(words[8]),
        bias.to_bits(),
        if aniso { words[13].clamp(1, 16) } else { 1 },
        if reduction == 1 { compare } else { 1 },
        words[17],
        words[18],
        words[19],
        words[20],
        min_lod.to_bits(),
        max_lod.to_bits(),
    ]
}

/// boxon-gpu-vk's `resource::pc_format`: the console's depth formats 118-120 as the PC's 45-47.
fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// About the bytes an image takes (no padding or alignment).
/// Block-compressed formats: `bpp` is bytes per 4x4 block (as the copies use it), so the sides count
/// in blocks; texels counted as blocks made BC images 16 times too large (mem_report showed 104 GB in
/// a 6.4 GB arena, and the idle sweep freed a sixteenth of what it meant to).
fn img_bytes(i: &Img) -> u64 {
    let d = &i.desc;
    let side = |v: u64| if fmt::is_bc(i.fmt) { v.max(1).div_ceil(4) } else { v.max(1) };
    let b = side(d.width >> i.base) * side(u64::from(d.height >> i.base)) * u64::from(d.depth_or_array.max(1)) * u64::from(i.bpp.max(1)) * u64::from(d.samples.max(1));
    if i.mips > 1 { b * 4 / 3 } else { b }
}

fn half_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = f32::from(h & 0x3ff);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => if m == 0.0 { s * f32::INFINITY } else { f32::NAN },
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(i32::from(e) - 15),
    }
}

#[cfg(test)]
mod t255_tests {
    /// The t255 layout is the translator's (single source: boxon-vkshader `emit::shader`).
    #[test]
    fn slot_tables_match_the_translator() {
        use boxon_vkshader::emit::{SLOT_STRIDES_BYTES, SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
        assert_eq!(super::SLOT_STRIDES_COUNT, u64::from(SLOT_STRIDES_COUNT));
        assert_eq!(super::VIEW_ADDRESSES, u64::from(VIEW_ADDRESSES));
        assert_eq!(super::SLOT_STRIDES_BYTES, u64::from(SLOT_STRIDES_BYTES));
        assert_eq!(super::RAW_TWIN, boxon_vkshader::emit::VKBACK_RAW_VIEWS);
        assert_eq!(super::VIEWS_AT, boxon_vkshader::emit::VIEWS_AT);
        assert_eq!(super::VIEW_ENTRIES, boxon_vkshader::emit::VIEW_ENTRIES);
        assert_eq!(super::VIRT_SLOTS, boxon_vkshader::emit::VIRT_SLOTS);
    }
}

/// The descriptor kind a buffer view range is bound as (`descjob::Ctx::view_range`): each has its own device limit.
#[derive(Clone, Copy, Debug)]
enum RangeKind {
    Storage,
    Uniform,
    /// A texel buffer view with elements of this many bytes.
    Texel(u32),
}
