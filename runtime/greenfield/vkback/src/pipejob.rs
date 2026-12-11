//! Pipelines made off the submit thread, and the pipeline cache on disk.
//!
//! Mirrors the host GPU backend (pipeline/make.rs): a first use queues the pipeline for
//! the workers and waits for it; unlike a half-second budget, the draw or dispatch
//! waits until it is made (pipewait.rs: no drops). Everything a worker needs is owned
//! by its [`Job`]: SPIR-V, the layout (made on the submit thread, cheap) and the graphics state
//! with its vertex input already worked out.
//!
//! The `VkPipelineCache` is shared by the workers (it is internally synchronised) and saved to
//! `~/.cache/boxon/vkback/` (`$XDG_CACHE_HOME` first); the driver checks that saved data
//! belongs to this device and driver and ignores it otherwise.
use ash::vk;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

/// The graphics part of a job.
pub struct Gfx {
    pub g: frame::gfx::GraphicsState,
    pub vbinds: Vec<vk::VertexInputBindingDescription>,
    pub vattrs: Vec<vk::VertexInputAttributeDescription>,
}

/// One pipeline to make: `id` (the title's pipeline object) and `n` (which request, so a result
/// for an object that went meanwhile is recognised).
pub struct Job {
    pub id: u64,
    pub n: u64,
    /// Each stage with its SPIR-V and the wave sizes its DXIL asks for (`shader::Waves`, for
    /// [`subgroup_size`]; `None` for the rectangle geometry stage and caches made before them).
    pub stages: Vec<(vk::ShaderStageFlags, Code, Option<crate::shader::Waves>)>,
    pub layout: vk::PipelineLayout,
    pub gfx: Option<Gfx>,
}

/// Pipelines made whose shaders use fragment shader interlock, and those whose alpha to coverage
/// was turned off because the pixel shader writes the sample mask (`pipestate::spirv_uses`).
pub static INTERLOCK_PIPES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static A2C_OFF_PIPES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Graphics pipelines made with conservative rasterization (since the start).
pub static CONSERVATIVE_PIPES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Dual-source graphics pipelines made (dualsrc.rs), those whose pixel shader's second target was
/// moved to source 1, and those with outputs at Location 2 and up left in place (since the start).
pub static DUAL_SOURCE_PIPES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub type Done = (u64, u64, Result<vk::Pipeline, String>);

/// A stage's SPIR-V: in hand, or a translated shader's that the maker reads on its own thread
/// from the shader database (live: a read of the cache file, 200 KB on average and up to several
/// MB, took ~17 ms on the renderer thread, a cause of the world's frame spikes, greenfield/main-cpu
/// g5; and SPIR-V read ahead for every queued pipeline would sit in memory).
pub enum Code {
    Words(Vec<u32>),
    /// In memory and shared (a rectangle geometry stage, `shader::Mem`).
    Shared(std::sync::Arc<Vec<u32>>),
    /// The translation of console shader (stage, hash): `Tools::code`.
    Db(crate::shader::Tools, String, String),
}

impl Code {
    fn words(&self) -> Result<std::borrow::Cow<'_, [u32]>, String> {
        match self {
            Code::Words(w) => Ok(std::borrow::Cow::Borrowed(w)),
            Code::Shared(w) => Ok(std::borrow::Cow::Borrowed(w)),
            // Whole words with the magic number, or an error (then the row is removed and counted,
            // and the shader translated again at its next need).
            Code::Db(tools, stage, hash) => tools.code(stage, hash).map(std::borrow::Cow::Owned),
        }
    }
}

/// Compute stages made with 64 lanes because their cache had no wave sizes (`Translated::waves`
/// `None`, a cache from before gpu-3), and those made with the size vkd3d-proton would pick.
pub static WAVES_UNKNOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WAVE32_STAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The required subgroup size of a stage, 0 lanes = none (`None`).
/// Mesh and task stages keep 64 lanes: RADV compiles mesh shaders as wave64 anyway
/// (vkback-descriptors-and-hangs.md, `api_subgroup_size 64`), and the choice below was only
/// measured for compute. Graphics stages ask for none (as before).
fn stage_size(st: vk::ShaderStageFlags, waves: Option<crate::shader::Waves>) -> Option<u32> {
    // AGENTS.md rule 29: a compute stage runs at the wave size the console ran it ([`console_size`]),
    // never forced against a declaration. The A/B switch VKB_WAVES (64, vkd3d, driver) and its bisect
    // list VKB_WAVES_ONLY were removed in the instance-node merge (2026-11-29, rule 28): their removal
    // condition was met (interior scenes light correctly at console sizes with the structure builder on).
    match st {
        vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TASK_EXT => Some(64),
        vk::ShaderStageFlags::COMPUTE => match waves {
            Some(w) => {
                let n = console_size(w);
                if n == 32 {
                    WAVE32_STAGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Some(n)
            }
            // (counted, reported with the pipeline counts: a cache made before the wave sizes were kept)
            None => {
                WAVES_UNKNOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some(64)
            }
        },
        _ => None,
    }
}

/// The subgroup size the console ran a compute stage with: what its `[WaveSize]` declares (resolved
/// as vkd3d-proton resolves a declared size; a range it leaves to the driver gets 64), else 64
/// lanes, the console's default for programs without one. No heuristic: dxil-spirv's guess put
/// console 64-lane programs on 32 lanes and darkened interior lighting (84ccf3e7, bisect3).
pub fn console_size(w: crate::shader::Waves) -> u32 {
    if w.min == 0 {
        return 64;
    }
    subgroup_size(crate::shader::Waves { heuristic_min: 0, heuristic_max: 0, ..w }, true).unwrap_or(64)
}

/// The subgroup size vkd3d-proton requires for a compute stage on a device with waves of 32 to 64
/// lanes (RDNA), `None` where it requires none and lets the driver choose. Mirrors
/// vkd3d-shader dxil.c:1713-1765 (`promote_wave_size_heuristics`: with no `[WaveSize]`,
/// dxil-spirv's heuristic maximum, else minimum, becomes the preferred size) and state.c:3195-3283
/// (`vkd3d_setup_shader_stage`: only for shaders with subgroup operations or a `[WaveSize]`; the
/// preferred size if the device has it; a range the device exceeds clamped to its top on AMD).
/// Left out: the wave64-only and Intel branches and the app quirks (no such device or app here).
/// Where vkd3d-proton requires nothing, RADV chooses (64 lanes for this title's 64-thread groups,
/// <scratch>/gpu3/sh/stats-w0).
pub fn subgroup_size(w: crate::shader::Waves, subgroups: bool) -> Option<u32> {
    const LANES_MIN: u32 = 32;
    const LANES_MAX: u32 = 64;
    let mut preferred = w.preferred;
    if w.min == 0 {
        if w.heuristic_max != 0 && LANES_MAX > w.heuristic_max && LANES_MIN <= w.heuristic_max {
            preferred = w.heuristic_max;
        } else if w.heuristic_min != 0 && LANES_MAX >= w.heuristic_min && LANES_MIN < w.heuristic_min {
            preferred = w.heuristic_min;
        }
    }
    let max = if w.max == 0 { w.min } else { w.max };
    if !(subgroups || w.min != 0) {
        return None;
    }
    if preferred != 0 && (LANES_MIN..=LANES_MAX).contains(&preferred) {
        Some(preferred)
    } else if max != 0 && max < LANES_MIN {
        None
    } else if w.min != 0 && (w.min > LANES_MIN || max < LANES_MAX) {
        Some(max.min(LANES_MAX))
    } else {
        None
    }
}

/// Makes the pipeline of `job` (any thread).
pub fn make(dev: &ash::Device, cache: vk::PipelineCache, job: &Job) -> Result<vk::Pipeline, String> {
    let t0 = std::time::Instant::now();
    let r = make_with(dev, cache, job, vk::PipelineCreateFlags::empty());
    let us = t0.elapsed().as_micros() as u64;
    crate::frec::add(crate::frec::C::PipeN, 1);
    crate::frec::add(crate::frec::C::PipeUs, us);
    // The driver's word on the pipeline cache (VK_EXT_pipeline_creation_feedback): a pipeline the
    // precompile baked must be a hit; a miss compiles in the driver (seconds for world shaders).
    use std::sync::atomic::Ordering::Relaxed;
    match CACHE_HIT.with(|h| h.take()) {
        Some(true) => {
            CACHE_STATS[0].fetch_add(1, Relaxed);
        }
        Some(false) => {
            CACHE_STATS[1].fetch_add(1, Relaxed);
            CACHE_STATS[2].fetch_add(us, Relaxed);
            if us > 300_000 && CACHE_STATS[3].fetch_add(1, Relaxed) < 40 {
                eprintln!("vkback pipeline cache miss: {} ms, {}", us / 1000, describe(job));
            }
        }
        None => {}
    }
    r
}

/// VKB_PIPE_FP=<file>: every pipeline creation's full input, one line each (cache-miss hunt).
pub fn fp_on() -> bool {
    static ON: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    fp_file(&ON).is_some()
}
fn fp_file(on: &'static std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>>) -> Option<&'static std::sync::Mutex<std::fs::File>> {
    on.get_or_init(|| std::env::var("VKB_PIPE_FP").ok().and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok()).map(std::sync::Mutex::new)).as_ref()
}
static FP_FILE: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
static LAYOUTS: std::sync::Mutex<Option<std::collections::HashMap<u64, String>>> = std::sync::Mutex::new(None);
pub fn layout_fp(raw: u64, what: String) {
    LAYOUTS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(raw, what);
}
fn fp_write(line: String) {
    if let Some(f) = fp_file(&FP_FILE) {
        use std::io::Write;
        let _ = writeln!(f.lock().unwrap_or_else(|e| e.into_inner()), "{line}");
    }
}

thread_local! {
    static FP_STAGES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Set by the creation call: whether the driver found the pipeline in the pipeline cache.
    static CACHE_HIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
/// Pipeline cache hits, misses, microseconds in misses, slow misses logged.
pub static CACHE_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The cache verdict of a creation with `fb` chained.
fn note_feedback(fb: &vk::PipelineCreationFeedback) {
    if fb.flags.contains(vk::PipelineCreationFeedbackFlags::VALID) {
        CACHE_HIT.with(|h| h.set(Some(fb.flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT))));
    }
}

/// What tells a pipeline apart, for a cache miss line: stages by shader, and the fixed state.
fn describe(job: &Job) -> String {
    let stages: Vec<String> = job
        .stages
        .iter()
        .map(|(st, c, _)| match c {
            Code::Db(_, name, hash) => format!("{name}:{}", &hash[..hash.len().min(12)]),
            _ => format!("{st:?}:inline"),
        })
        .collect();
    let state = job.gfx.as_ref().map(|g| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        use std::hash::{Hash, Hasher};
        format!("{:?}", g.g).hash(&mut h);
        let vi: Vec<String> = g.vattrs.iter().map(|a| format!("{}:{}:{:?}+{}", a.location, a.binding, a.format, a.offset)).collect();
        format!(" state {:016x} vbinds {} vattrs [{}]", h.finish(), g.vbinds.len(), vi.join(" "))
    });
    format!("{}{}", stages.join(" "), state.unwrap_or_default())
}

/// [`make`] with extra creation flags for a compute pipeline (the offline cost tool's capture
/// flags, vk-xlcost): the same SPIR-V patches and subgroup sizes as a run.
pub fn make_with(dev: &ash::Device, cache: vk::PipelineCache, job: &Job, extra: vk::PipelineCreateFlags) -> Result<vk::Pipeline, String> {
    let cache = shard_of(cache, job);
    unsafe {
        let mut modules = vec![];
        let mut uses = crate::pipestate::SpirvUses::default();
        for (stage, code, _) in &job.stages {
            let code_of = code;
            let mut code = match code.words() {
                Ok(c) => c,
                Err(e) => {
                    for m in modules {
                        dev.destroy_shader_module(m, None);
                    }
                    return Err(e);
                }
            };
            // The layout contract (layout.rs): a module using a binding the layout does not declare is an
            // invalid pipeline (undefined behaviour; a driver crash on AMD Windows): refused, loudly.
            if let Err(why) = crate::layout::check_spirv(&code) {
                for m in modules {
                    dev.destroy_shader_module(m, None);
                }
                return Err(why);
            }
            // Globally coherent accesses run in the device scope, as on the console (coherent.rs).
            crate::coherent::device_scope(&mut code);
            // Dual-source blending: SV_Target1 is blend source 1 (dualsrc.rs, vkd3d-proton state.c:3154).
            if *stage == vk::ShaderStageFlags::FRAGMENT && job.gfx.as_ref().is_some_and(|g| crate::dualsrc::is_dual_source(&g.g.blend[0])) {
                let a = crate::dualsrc::apply(&mut code);
                use std::sync::atomic::Ordering::Relaxed;
                DUAL_SOURCE_PIPES[0].fetch_add(1, Relaxed);
                DUAL_SOURCE_PIPES[1].fetch_add(a.moved as u64, Relaxed);
                DUAL_SOURCE_PIPES[2].fetch_add(u64::from(a.higher > 0), Relaxed);
            }
            // VKB_VALDUMP: every intermediate value of one pixel shader (valdump.rs, debug).
            if *stage == vk::ShaderStageFlags::FRAGMENT {
                if let Code::Db(_, _, hash) = code_of {
                    crate::valdump::maybe_patch(&mut code, hash);
                }
            }
            if fp_on() {
                let words: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
                FP_STAGES.with(|v| v.borrow_mut().push(format!("{stage:?}={}", &blake3::hash(&words).to_hex()[..16])));
            }
            let u = crate::pipestate::spirv_uses(&code);
            uses.interlock |= u.interlock;
            uses.subgroups |= u.subgroups;
            uses.writes_sample_mask |= u.writes_sample_mask && *stage == vk::ShaderStageFlags::FRAGMENT;
            match dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) {
                Ok(m) => modules.push(m),
                Err(e) => {
                    for m in modules {
                        dev.destroy_shader_module(m, None);
                    }
                    return Err(e.to_string());
                }
            }
        }
        let mut sizes: Vec<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo> = job.stages.iter().map(|(st, _c, w)| vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(stage_size(*st, *w).unwrap_or(0))).collect();
        let mut sci = vec![];
        for (((st, _, _), m), sz) in job.stages.iter().zip(&modules).zip(sizes.iter_mut()) {
            let mut ci = vk::PipelineShaderStageCreateInfo::default().stage(*st).module(*m).name(c"main");
            if sz.required_subgroup_size != 0 {
                ci = ci.push_next(sz);
            }
            sci.push(ci);
        }
        if fp_on() {
            let st = FP_STAGES.with(|v| std::mem::take(&mut *v.borrow_mut())).join(" ");
            let sizes: Vec<u32> = job.stages.iter().map(|(st, _c, w)| stage_size(*st, *w).unwrap_or(0)).collect();
            let lay = LAYOUTS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&vk::Handle::as_raw(job.layout)).cloned()).unwrap_or_default();
            let gfx = job.gfx.as_ref().map(|g| format!("{:?} | {:?} | {:?}", g.g, g.vbinds, g.vattrs)).unwrap_or_default();
            let h = |x: &str| blake3::hash(x.as_bytes()).to_hex()[..16].to_string();
            let keys: Vec<String> = job.stages.iter().filter_map(|(_, c, _)| if let Code::Db(_, st, hs) = c { Some(format!("{st}/{hs}")) } else { None }).collect();
            fp_write(format!("{} | code {st} | sizes {sizes:?} extra {:?} | layout {} | gfx {} | uses {:?} | shard {} {}", describe(job).split(" state").next().unwrap_or(""), extra, h(&lay), h(&gfx), (uses.interlock, uses.subgroups, uses.writes_sample_mask), shard_index(job), keys.join(",")));
        }
        let r = match &job.gfx {
            Some(g) => make_gfx(dev, cache, g, &sci, job.layout, &uses),
            None => {
                let mut fb = vk::PipelineCreationFeedback::default();
                let mut fbi = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut fb);
                let ci = vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT | extra).stage(sci[0]).layout(job.layout).push_next(&mut fbi);
                let r = dev.create_compute_pipelines(cache, &[ci], None).map(|p| p[0]).map_err(|(_, e)| format!("compute pipeline: {e}"));
                note_feedback(&fb);
                r
            }
        };
        for m in modules {
            dev.destroy_shader_module(m, None);
        }
        if let Ok(p) = r {
            if umem::objnames::requested() {
                let name: Vec<String> = job.stages.iter().filter_map(|(_, c, _)| if let Code::Db(_, st, hs) = c { Some(format!("{st} {}", &hs[..hs.len().min(16)])) } else { None }).collect();
                umem::objnames::name_pipeline(p, &name.join(" + "));
            }
        }
        if uses.interlock && r.is_ok() {
            INTERLOCK_PIPES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        r
    }
}

/// Dynamic state of every graphics pipeline, recorded at each draw (`pipestate::ListState::record`).
/// Viewports and scissors with their counts (viewport.rs, command.c:8406). Depth write enable and the
/// stencil write mask are dynamic as in vkd3d-proton (state.c:4764,
/// command.c:8481-8493): the bound DSV's read-only flags turn them off.
pub const DYNAMIC: [vk::DynamicState; 7] = [
    vk::DynamicState::VIEWPORT_WITH_COUNT,
    vk::DynamicState::SCISSOR_WITH_COUNT,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::DEPTH_BOUNDS,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::STENCIL_WRITE_MASK,
];
/// Dynamic input assembly state of pipelines with a vertex stage (a mesh pipeline must not have it,
/// VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-07065). Primitive restart is dynamic as in
/// vkd3d-proton (state.c:4807, set per draw at command.c:8542): it depends on the topology.
pub const DYNAMIC_INPUT: [vk::DynamicState; 2] = [vk::DynamicState::PRIMITIVE_TOPOLOGY, vk::DynamicState::PRIMITIVE_RESTART_ENABLE];

/// Whether a graphics pipeline with `bindings` vertex buffer bindings has their strides as dynamic
/// state (VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE): one with vertex inputs. The one place that
/// says so, for the pipeline's creation and for the vertex bind cache, which must bind again after
/// a pipeline without it (`pipestate::DynSet::pipeline`).
pub fn strides_dynamic(bindings: usize) -> bool {
    bindings > 0
}

/// VK_EXT_depth_clip_enable is on (umem's device, `Dev::from_umem`): pipelines clamp depth always and
/// clip by DepthClipEnable, as vkd3d-proton (state.c:3772-3782); else depth clamp stands in for "no
/// clip" (state.c:3742), which also leaves depth unclamped where the title clips.
pub static DEPTH_CLIP_EXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The rasterizer's depth clamp and, with the extension, its depth clip info for DepthClipEnable `clip`.
pub(crate) fn depth_clip(clip: bool, ext: bool) -> (bool, Option<vk::PipelineRasterizationDepthClipStateCreateInfoEXT<'static>>) {
    if ext {
        (true, Some(vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default().depth_clip_enable(clip)))
    } else {
        (!clip, None)
    }
}

/// The device sets the pipelines' fixed-function state per draw (umem `has_dynamic_fixed`,
/// `pipestate::FixedDyn`): a graphics pipeline holds its shaders, attachment formats, sample
/// count, polygon mode, alpha to coverage and sample mask, and [`FIXED_DYNAMIC`] is dynamic.
pub static DYN_FIXED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// VK_EXT_conservative_rasterization is enabled (umem's device): with [`DYN_FIXED`], the
/// conservative mode is dynamic too.
pub static CONSERVATIVE_EXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The fixed-function state dynamic with [`DYN_FIXED`] (`pipestate::fixed_changes` sets it):
/// rasterizer (cull, front face, depth bias, depth clamp and clip), depth-stencil (tests,
/// compare ops, stencil ops and compare mask) and blend (enable, equation, write mask), as
/// vkd3d-proton makes them dynamic where the device allows it.
pub const FIXED_DYNAMIC: [vk::DynamicState; 16] = [
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT,
    vk::DynamicState::DEPTH_CLIP_ENABLE_EXT,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
    vk::DynamicState::COLOR_BLEND_EQUATION_EXT,
    vk::DynamicState::COLOR_WRITE_MASK_EXT,
    vk::DynamicState::CONSERVATIVE_RASTERIZATION_MODE_EXT,
];

/// [`FIXED_DYNAMIC`] on this device (the conservative mode only with its extension).
fn fixed_dynamic() -> &'static [vk::DynamicState] {
    if CONSERVATIVE_EXT.load(std::sync::atomic::Ordering::Relaxed) { &FIXED_DYNAMIC } else { &FIXED_DYNAMIC[..15] }
}

/// The depth format a pipeline renders to (UNDEFINED: none, or not mapped: a rule-32 error).
pub(crate) fn depth_format(g: &frame::gfx::GraphicsState) -> vk::Format {
    if g.depth_format == 0 {
        return vk::Format::UNDEFINED;
    }
    crate::fmt::dxgi(g.depth_format, true).map_or_else(
        || {
            umem::loud::fail("pipeline depth format not mapped (made without depth)", || format!("vkback: DXGI format {}", g.depth_format));
            vk::Format::UNDEFINED
        },
        |f| f.0,
    )
}

/// What a pipeline is made from, as [`make`] sees it: two jobs with the same key make the same
/// pipeline (the same create info, so one driver compile and one cache entry). The stages by
/// identity; for a graphics job with [`DYN_FIXED`], only what [`make_gfx`] writes besides its
/// placeholders (vertex input, attachment formats, sample count and mask, polygon mode, alpha to
/// coverage, dual-source blending, which rewrites the pixel shader, and the attachment count),
/// without it the whole state. The layout is the stages' (`layout::pipeline_layout_for`).
pub fn form_key(job: &Job) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    for (st, code, waves) in &job.stages {
        h.update(&st.as_raw().to_le_bytes());
        match code {
            Code::Db(_, stage, hash) => {
                h.update(b"db:");
                h.update(stage.as_bytes());
                h.update(hash.as_bytes());
            }
            Code::Words(w) => {
                h.update(b"words:");
                h.update(bytemuck_words(w));
            }
            Code::Shared(w) => {
                h.update(b"words:");
                h.update(bytemuck_words(w));
            }
        }
        h.update(format!("{waves:?}").as_bytes());
    }
    if let Some(gx) = &job.gfx {
        let g = &gx.g;
        for b in &gx.vbinds {
            h.update(format!("b{} {:?};", b.binding, b.input_rate).as_bytes());
        }
        for a in &gx.vattrs {
            h.update(format!("a{} {} {:?} {};", a.location, a.binding, a.format, a.offset).as_bytes());
        }
        if DYN_FIXED.load(std::sync::atomic::Ordering::Relaxed) {
            let dual = crate::dualsrc::is_dual_source(&g.blend[0]);
            h.update(format!("dyn {:?} {} {} {} {} {} {} {dual}", &g.rt_formats[..g.rt_count.min(8) as usize], g.rt_count, g.depth_format, g.samples, g.sample_mask, g.fill_mode, g.alpha_to_coverage).as_bytes());
        } else {
            h.update(format!("{g:?}").as_bytes());
        }
    }
    h.finalize().as_bytes()[..16].try_into().unwrap()
}

fn bytemuck_words(w: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding; the bytes of the slice, in place.
    unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), std::mem::size_of_val(w)) }
}

fn make_gfx(dev: &ash::Device, cache: vk::PipelineCache, gx: &Gfx, sci: &[vk::PipelineShaderStageCreateInfo], layout: vk::PipelineLayout, uses: &crate::pipestate::SpirvUses) -> Result<vk::Pipeline, String> {
    use crate::fmt;
    let g = &gx.g;
    let dynamic = DYN_FIXED.load(std::sync::atomic::Ordering::Relaxed);
    let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&gx.vbinds).vertex_attribute_descriptions(&gx.vattrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    // Counts set per draw (VIEWPORT_WITH_COUNT, viewport.rs), as vkd3d-proton (state.c dynamic viewports).
    let vp = vk::PipelineViewportStateCreateInfo::default();
    let dfmt = depth_format(g);
    let depth_clip_ext = DEPTH_CLIP_EXT.load(std::sync::atomic::Ordering::Relaxed);
    let fx = crate::pipestate::fixed_state(g, dfmt, depth_clip_ext);
    // With DYN_FIXED the fixed-function state is set per draw: the pipeline holds the same
    // placeholder values for every state, so the pipelines of one shader set and attachment
    // formats are one create info (one driver compile, one pipeline cache entry).
    let shown = if dynamic {
        crate::pipestate::FixedDyn {
            cull: vk::CullModeFlags::NONE,
            front: vk::FrontFace::COUNTER_CLOCKWISE,
            bias: (false, [0; 3]),
            clamp: false,
            clip: None,
            conservative: false,
            depth_test: false,
            depth_op: vk::CompareOp::NEVER,
            bounds_test: false,
            stencil_test: false,
            stencil_ops: [[vk::StencilOp::KEEP; 3]; 2],
            stencil_cmp: [vk::CompareOp::NEVER; 2],
            stencil_read: 0,
            blend: vec![(false, [0; 6], vk::ColorComponentFlags::empty()); fx.blend.len()],
        }
    } else {
        fx.clone()
    };
    let f = f32::from_bits;
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(shown.clamp)
        .polygon_mode(if g.fill_mode == 2 { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
        .cull_mode(shown.cull)
        .front_face(shown.front)
        .depth_bias_enable(shown.bias.0)
        .depth_bias_constant_factor(f(shown.bias.1[0]))
        .depth_bias_clamp(f(shown.bias.1[1]))
        .depth_bias_slope_factor(f(shown.bias.1[2]))
        .line_width(1.0);
    // ConservativeRaster ON: overestimate, no extra size, as vkd3d-proton rs_conservative_info_from_d3d12
    // (state.c:3757-3770). `host_state` has turned it off where the device lacks the extension.
    let mut cons = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
        .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE)
        .extra_primitive_overestimation_size(0.0);
    if fx.conservative {
        CONSERVATIVE_PIPES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let rs = if shown.conservative { rs.push_next(&mut cons) } else { rs };
    let mut clip_info = shown.clip.map(|c| vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default().depth_clip_enable(c));
    let rs = match clip_info.as_mut() {
        Some(c) => rs.push_next(c),
        None => rs,
    };
    // Alpha to coverage and the sample mask (host GPU pipeline/host.rs passes BlendState.AlphaToCoverageEnable
    // and SampleMask to vkd3d-proton, which sets them at state.c:4600 and 4636). Alpha to coverage goes off when
    // the pixel shader writes the sample mask (vkd3d-proton state.c:5092-5094). One mask word: at most 32 samples.
    let a2c = g.alpha_to_coverage && !uses.writes_sample_mask;
    if g.alpha_to_coverage && uses.writes_sample_mask {
        A2C_OFF_PIPES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let mask = [g.sample_mask];
    let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::from_raw(g.samples.max(1))).sample_mask(&mask).alpha_to_coverage_enable(a2c);
    let face = |k: usize| {
        let [fail, pass, dfail] = shown.stencil_ops[k];
        vk::StencilOpState::default().fail_op(fail).pass_op(pass).depth_fail_op(dfail).compare_op(shown.stencil_cmp[k]).compare_mask(shown.stencil_read).write_mask(if dynamic { 0 } else { u32::from(g.stencil_write_mask) })
    };
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(shown.depth_test)
        // Dynamic in both forms (DYNAMIC): a placeholder with DYN_FIXED, as the rest.
        .depth_write_enable(!dynamic && g.depth_write_mask != 0)
        .depth_compare_op(shown.depth_op)
        .depth_bounds_test_enable(shown.bounds_test)
        .stencil_test_enable(shown.stencil_test)
        .front(face(0))
        .back(face(1));
    let mut cfmt = vec![];
    for i in 0..g.rt_count as usize {
        let f = fmt::dxgi(g.rt_formats[i], false).map_or_else(
            || {
                if g.rt_formats[i] != 0 {
                    umem::loud::fail("pipeline render target format not mapped (target not written)", || format!("vkback: target {i} DXGI format {}", g.rt_formats[i]));
                }
                vk::Format::UNDEFINED
            },
            |f| f.0,
        );
        cfmt.push(f);
    }
    let att: Vec<vk::PipelineColorBlendAttachmentState> = shown
        .blend
        .iter()
        .map(|&(on, e, mask)| {
            let a = vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask);
            if !on {
                return a;
            }
            a.blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::from_raw(e[0]))
                .dst_color_blend_factor(vk::BlendFactor::from_raw(e[1]))
                .color_blend_op(vk::BlendOp::from_raw(e[2]))
                .src_alpha_blend_factor(vk::BlendFactor::from_raw(e[3]))
                .dst_alpha_blend_factor(vk::BlendFactor::from_raw(e[4]))
                .alpha_blend_op(vk::BlendOp::from_raw(e[5]))
        })
        .collect();
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
    let is_mesh = sci.iter().any(|x| x.stage == vk::ShaderStageFlags::MESH_EXT);
    let mut dyn_states = DYNAMIC.to_vec();
    if !is_mesh {
        dyn_states.extend(DYNAMIC_INPUT);
    }
    if strides_dynamic(gx.vbinds.len()) {
        dyn_states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
    }
    if dynamic {
        dyn_states.extend_from_slice(fixed_dynamic());
    }
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&cfmt).depth_attachment_format(if fmt::is_depth(dfmt) { dfmt } else { vk::Format::UNDEFINED }).stencil_attachment_format(if fmt::has_stencil(dfmt) { dfmt } else { vk::Format::UNDEFINED });
    let mut ci = vk::GraphicsPipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stages(sci);
    if !is_mesh {
        ci = ci.vertex_input_state(&vi).input_assembly_state(&ia);
    }
    let mut fb = vk::PipelineCreationFeedback::default();
    let mut fbi = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut fb);
    let ci = ci.viewport_state(&vp).rasterization_state(&rs).multisample_state(&ms).depth_stencil_state(&ds).color_blend_state(&cb).dynamic_state(&dy).layout(layout).push_next(&mut ri).push_next(&mut fbi);
    let r = unsafe { dev.create_graphics_pipelines(cache, &[ci], None) }.map(|p| p[0]).map_err(|(_, e)| format!("graphics pipeline: {e}"));
    note_feedback(&fb);
    r
}

/// The workers: jobs in, results out (with a condition variable for whoever waits).
pub struct Workers {
    queue: Arc<(Mutex<Queues>, Condvar)>,
    pub done: Arc<(Mutex<Vec<Done>>, Condvar)>,
    /// Threads made (`all`): the most that may work at once.
    pub all: usize,
}

/// Pipeline workers during play (`VKB_PIPE_THREADS`, tune, default 3): few, beside the title's own
/// threads. While the renderer waits for pipelines (a draw's wait, the compile hold) or the store's
/// warm-up is starting recorded pipelines, every worker works ([`busy_threads`]: all cores but
/// two), as the user asked (2026-11-27: the precompile used 3 of 16 cores while the game waited).
pub fn play_threads() -> usize {
    crate::envc!("VKB_PIPE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(3).max(1)
}

/// Workers while loading or waiting for pipelines: all cores but two (at least the play count).
pub fn busy_threads() -> usize {
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    cores.saturating_sub(2).max(play_threads())
}

/// Jobs not taken yet: those a draw waits for go first, the warm-up's after them (a draw that
/// wants a pipeline still queued for the warm-up moves it forward, `promote`).
#[derive(Default)]
struct Queues {
    urgent: std::collections::VecDeque<Job>,
    warm: std::collections::VecDeque<Job>,
    closed: bool,
    /// Workers with an index below this take jobs; the others wait ([`Workers::set_active`]).
    active: usize,
}

impl Workers {
    /// `all` threads, `active` of them taking jobs at first.
    pub fn new(dev: &ash::Device, cache: vk::PipelineCache, all: usize, active: usize) -> Workers {
        let all = all.max(1);
        let queue: Arc<(Mutex<Queues>, Condvar)> = Arc::new((Mutex::new(Queues { active: active.clamp(1, all), ..Default::default() }), Condvar::new()));
        let done: Arc<(Mutex<Vec<Done>>, Condvar)> = Arc::default();
        for i in 0..all {
            let (dev, queue, done) = (dev.clone(), queue.clone(), done.clone());
            let _ = std::thread::Builder::new().name(format!("vkback-pipe{i}")).spawn(move || {
                loop {
                    let job = {
                        let mut q = umem::lockwait::lock(&queue.0).unwrap_or_else(|e| e.into_inner());
                        loop {
                            if q.closed && q.urgent.is_empty() && q.warm.is_empty() {
                                return;
                            }
                            if i < q.active {
                                if let Some(j) = q.urgent.pop_front().or_else(|| q.warm.pop_front()) {
                                    break j;
                                }
                            }
                            q = queue.1.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(&dev, cache, &job))).unwrap_or_else(|_| Err("pipeline make panicked".into()));
                    umem::lockwait::lock(&done.0).unwrap_or_else(|e| e.into_inner()).push((job.id, job.n, r));
                    done.1.notify_all();
                }
            });
        }
        Workers { queue, done, all }
    }

    /// How many workers take jobs from now on (1..=all); the others finish their job and wait.
    pub fn set_active(&self, n: usize) {
        let mut q = umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner());
        let n = n.clamp(1, self.all);
        if q.active != n {
            q.active = n;
            drop(q);
            self.queue.1.notify_all();
        }
    }

    /// Jobs not taken by a worker yet (urgent, warm-up).
    pub fn queued(&self) -> (usize, usize) {
        let q = umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner());
        (q.urgent.len(), q.warm.len())
    }

    /// Queues `job`: first in line when a draw waits for it (`urgent`), else behind those.
    pub fn send(&self, job: Job, urgent: bool) -> Result<(), Job> {
        let mut q = umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner());
        if q.closed {
            return Err(job);
        }
        if urgent { q.urgent.push_back(job) } else { q.warm.push_back(job) }
        drop(q);
        // All: a waiting worker above the active count would take the wake-up and wait again.
        self.queue.1.notify_all();
        Ok(())
    }

    /// A draw waits for pipeline `id`: if the warm-up queued it and no worker took it yet, it
    /// goes first.
    pub fn promote(&self, id: u64) {
        let mut q = umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner());
        if let Some(at) = q.warm.iter().position(|j| j.id == id) {
            let job = q.warm.remove(at).unwrap();
            q.urgent.push_back(job);
        }
    }

    /// Takes the finished results; waits up to `timeout` for one if there is none.
    pub fn take(&self, timeout: std::time::Duration) -> Vec<Done> {
        let (lock, cv) = &*self.done;
        let mut v = umem::lockwait::lock(&lock).unwrap_or_else(|e| e.into_inner());
        if v.is_empty() && !timeout.is_zero() {
            v = cv.wait_timeout(v, timeout).unwrap_or_else(|e| e.into_inner()).0;
        }
        std::mem::take(&mut *v)
    }

    /// No more jobs: the workers end when the queue is empty.
    pub fn close(&self) {
        umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner()).closed = true;
        self.queue.1.notify_all();
    }
}

fn resolve_host_path(p: PathBuf) -> PathBuf {
    if let Some(s) = p.to_str()
        && s.starts_with('/')
    {
        return PathBuf::from(format!("Z:{}", s.replace('/', "\\")));
    }
    p
}

fn pid_alive(pid: u32) -> bool {
    {
        use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ACCESS_DENIED};
        use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
        const STILL_ACTIVE: u32 = 259;
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h.is_null() {
            return unsafe { GetLastError() } == ERROR_ACCESS_DENIED;
        }
        let mut code = 0u32;
        let ok = unsafe { GetExitCodeProcess(h, &mut code) };
        unsafe { CloseHandle(h) };
        ok != 0 && code == STILL_ACTIVE
    }
}

/// Where the pipeline cache of this device is kept.
pub fn cache_path(props: &vk::PhysicalDeviceProperties) -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(|v| resolve_host_path(PathBuf::from(v)).join("boxon"))
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| resolve_host_path(PathBuf::from(h)).join(".cache").join("boxon")));
    let base = base.or_else(|| std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(|l| PathBuf::from(l).join("Boxon")));
    let base = base?;
    let uuid: String = props.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
    Some(base.join("vkback").join(format!("pipelines-{:04x}-{:04x}-{uuid}.bin", props.vendor_id, props.device_id)))
}

/// Removes the temporary files `save_cache` left when its process was killed mid-save
/// (`<cache>.tmp<pid>` whose pid is not running any more).
fn remove_stale_temps(path: &std::path::Path) {
    let (Some(dir), Some(stem)) = (path.parent(), path.file_stem().and_then(|s| s.to_str())) else { return };
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let prefix = format!("{stem}.tmp");
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(pid) = name.to_str().and_then(|n| n.strip_prefix(&prefix)).and_then(|p| p.parse::<u32>().ok()) else { continue };
        if !pid_alive(pid) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// Above this the saved cache is not loaded: typical multi-thousand-pipeline caches already use ~300 MB, so 2 GiB
/// leaves ample headroom for extended play without re-introducing multi-GB RGP capture caches.
pub const MAX_CACHE_BYTES: u64 = 2 << 30;

/// Why the shared pipeline cache must be neither loaded nor saved in this process, if it must not:
/// `mesa_vk_trace` is MESA_VK_TRACE (any value: RADV keeps shader IR in its pipelines for RGP, and saving would put
/// that into the shared file), `renderdoc` is ENABLE_VULKAN_RENDERDOC_CAPTURE (RenderDoc keeps a copy of
/// vkCreatePipelineCache's initial data for the whole run). Both are external switches, read here only.
pub fn cache_skip_reason(mesa_vk_trace: Option<&str>, renderdoc: Option<&str>) -> Option<&'static str> {
    if mesa_vk_trace.is_some() {
        return Some("MESA_VK_TRACE is set (RADV keeps shader IR for RGP)");
    }
    if renderdoc.is_some_and(|v| !v.is_empty() && v != "0") {
        return Some("ENABLE_VULKAN_RENDERDOC_CAPTURE is on (RenderDoc keeps a copy of the initial data)");
    }
    None
}

/// What `load_cache` did with the saved data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheLoad {
    /// No path, or no file.
    Empty,
    Loaded(u64),
    /// Above `MAX_CACHE_BYTES`: not read, an empty cache instead.
    TooBig(u64),
    /// `cache_skip_reason` said so: not read, an empty cache instead.
    Skipped(&'static str),
}

/// Pipeline caches per pipeline, in [`SHARDS`] parts: the AMD Windows driver hands back at most
/// ~1.43 GiB from vkGetPipelineCacheData (2026-12-04: 83,668 pipelines 1,184 MB, 93,406 and 101,397
/// both 1,461.5 MB), so one cache past that saved only part of what it held: the precompile's bake
/// hit everything in its own process and the run, reading the file, compiled thousands again
/// (4-5 s per world compute pipeline, the title's watchdog at world entry). Each pipeline goes to
/// the part its shaders name ([`shard_index`]), the same in the bake and the run; each part is a
/// file of its own (`<cache>-s<k>.bin`), far below the driver's limit.
pub const SHARDS: usize = 8;
static SHARD_SETS: std::sync::Mutex<Option<std::collections::HashMap<u64, Vec<vk::PipelineCache>>>> = std::sync::Mutex::new(None);

/// The file of part `k` of the cache at `path`.
pub fn shard_path(path: &std::path::Path, k: usize) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("pipelines");
    path.with_file_name(format!("{stem}-s{k}.bin"))
}

/// The part of the cache a pipeline goes to: by its shaders (stage and console hash), so the bake and
/// the run agree whatever the state.
fn shard_index(job: &Job) -> usize {
    let mut h = blake3::Hasher::new();
    let mut any = false;
    for (_, c, _) in &job.stages {
        if let Code::Db(_, stage, hash) = c {
            h.update(stage.as_bytes());
            h.update(hash.as_bytes());
            any = true;
        }
    }
    if !any {
        return 0;
    }
    (h.finalize().as_bytes()[0] as usize) % SHARDS
}

/// The cache part `job` is made with: `cache` is the handle [`load_cache`] returned.
fn shard_of(cache: vk::PipelineCache, job: &Job) -> vk::PipelineCache {
    let sets = SHARD_SETS.lock().unwrap_or_else(|e| e.into_inner());
    match sets.as_ref().and_then(|m| m.get(&vk::Handle::as_raw(cache))) {
        Some(parts) => parts[shard_index(job)],
        None => cache,
    }
}

/// The caches, with the saved data if there is any (the driver ignores data that is not its), unless
/// `skip` or the size limit says no. The handle returned stands for all [`SHARDS`] parts.
pub fn load_cache(dev: &ash::Device, path: Option<&PathBuf>, skip: Option<&'static str>) -> (vk::PipelineCache, CacheLoad) {
    let mut how = CacheLoad::Empty;
    let mut parts = Vec::with_capacity(SHARDS);
    let mut total = 0u64;
    for k in 0..SHARDS {
        let mut data = Vec::new();
        if let Some(r) = skip {
            how = CacheLoad::Skipped(r);
        } else if let Some(p) = path.map(|p| shard_path(p, k)) {
            remove_stale_temps(&p);
            match std::fs::metadata(&p).map(|m| m.len()) {
                Ok(n) if n > MAX_CACHE_BYTES => how = CacheLoad::TooBig(n),
                Ok(_) => {
                    if let Ok(d) = std::fs::read(&p) {
                        total += d.len() as u64;
                        data = d;
                    }
                }
                Err(_) => {}
            }
        }
        let ci = vk::PipelineCacheCreateInfo::default().initial_data(&data);
        let cache = unsafe { dev.create_pipeline_cache(&ci, None) }
            .or_else(|_| unsafe { dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) })
            .unwrap_or(vk::PipelineCache::null());
        parts.push(cache);
    }
    if total > 0 && !matches!(how, CacheLoad::TooBig(_)) {
        how = CacheLoad::Loaded(total);
    }
    let first = parts[0];
    if first != vk::PipelineCache::null() {
        SHARD_SETS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(vk::Handle::as_raw(first), parts);
    }
    (first, how)
}

/// Writes the cache's data to `path` (through a temporary file, so a run stopped meanwhile leaves
/// the old file). Returns the bytes written. The data is everything the cache holds, which includes every entry
/// `load_cache` read: the file only ever grows (entries of pipelines no run makes any more stay).
pub fn save_cache(dev: &ash::Device, cache: vk::PipelineCache, path: &PathBuf) -> Result<usize, String> {
    if cache == vk::PipelineCache::null() {
        return Ok(0);
    }
    crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::CacheSaves, 1);
    let parts = SHARD_SETS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&vk::Handle::as_raw(cache)).cloned()).unwrap_or_else(|| vec![cache]);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let mut total = 0;
    for (k, part) in parts.into_iter().enumerate() {
        let data = unsafe { dev.get_pipeline_cache_data(part) }.map_err(|e| e.to_string())?;
        let p = shard_path(path, k);
        let tmp = p.with_extension(format!("tmp{}", std::process::id()));
        std::fs::write(&tmp, &data).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &p).map_err(|e| e.to_string())?;
        total += data.len();
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_cache_lives_under_boxon_vkback_and_names_the_device() {
        let mut p = ash::vk::PhysicalDeviceProperties::default();
        p.vendor_id = 0x1002;
        p.device_id = 0x7550;
        p.pipeline_cache_uuid[0] = 0xab;
        let path = super::cache_path(&p).unwrap();
        let s = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
        assert!(s.contains("boxon/vkback/pipelines-1002-7550-ab00"), "{s}");
    }

    #[test]
    fn capture_tools_turn_the_shared_cache_off() {
        use super::cache_skip_reason as r;
        assert_eq!(r(None, None), None);
        assert_eq!(r(None, Some("0")), None);
        assert_eq!(r(None, Some("")), None);
        assert!(r(Some("rgp"), None).is_some());
        assert!(r(Some(""), None).is_some());
        assert!(r(None, Some("1")).is_some());
    }
}

#[cfg(test)]
mod depth_clip_tests {
    use super::depth_clip;

    #[test]
    fn with_the_extension_depth_is_clamped_and_clipped_by_the_title() {
        let (clamp, info) = depth_clip(false, true);
        assert!(clamp);
        assert_eq!(info.unwrap().depth_clip_enable, ash::vk::FALSE);
        let (clamp, info) = depth_clip(true, true);
        assert!(clamp && info.unwrap().depth_clip_enable == ash::vk::TRUE);
        // Without it: clamp stands in for "no clip" (state.c:3742).
        assert_eq!(depth_clip(false, false).0, true);
        assert!(depth_clip(true, false).1.is_none());
    }
}

#[cfg(test)]
mod wave_tests {
    use super::{console_size, subgroup_size};
    use crate::shader::Waves;

    fn w(wave: [u32; 3], hwave: [u32; 2]) -> Waves {
        Waves { min: wave[0], max: wave[1], preferred: wave[2], heuristic_min: hwave[0], heuristic_max: hwave[1] }
    }

    /// The numbers dxil-probe reports for the costliest dispatches of the settled cell
    /// (<scratch>/gpu3/sh, gpu-3 2026-11-27).
    #[test]
    fn picks_as_vkd3d_proton() {
        // 2dc364df (8x4 group, ballots): dxil-spirv suggests at most 32
        assert_eq!(subgroup_size(w([0, 0, 0], [0, 32]), true), Some(32));
        // ... but only shaders with subgroup operations get a size (state.c:3195)
        assert_eq!(subgroup_size(w([0, 0, 0], [0, 32]), false), None);
        // f22a76fc / df11dcd0: [WaveSize(32)] from boxon-vkshader
        assert_eq!(subgroup_size(w([32, 0, 0], [0, 0]), true), Some(32));
        assert_eq!(subgroup_size(w([32, 0, 0], [0, 0]), false), Some(32));
        // 4a05640e (64 threads, ballots) and 4115dd63 (none): the driver's choice
        assert_eq!(subgroup_size(w([0, 0, 0], [0, 0]), true), None);
        assert_eq!(subgroup_size(w([0, 0, 0], [0, 0]), false), None);
        // SM 6.8 ranges: the preferred size, else the device's top within the range
        assert_eq!(subgroup_size(w([32, 64, 64], [0, 0]), true), Some(64));
        assert_eq!(subgroup_size(w([64, 128, 0], [0, 0]), true), Some(64));
        assert_eq!(subgroup_size(w([32, 64, 0], [0, 0]), true), None);
        // a [WaveSize] is not overridden by the heuristic
        assert_eq!(subgroup_size(w([64, 0, 0], [0, 32]), true), Some(64));
    }

    #[test]
    fn console_size_takes_the_declared_size_else_64() {
        // [WaveSize(32)]: 32, with or without a heuristic
        assert_eq!(console_size(w([32, 0, 0], [0, 0])), 32);
        assert_eq!(console_size(w([32, 0, 0], [0, 32])), 32);
        // no [WaveSize]: 64 even where dxil-spirv's heuristic says 32 (interior wave64 case)
        assert_eq!(console_size(w([0, 0, 0], [0, 32])), 64);
        assert_eq!(console_size(w([0, 0, 0], [0, 0])), 64);
        // ranges: as vkd3d resolves them, 64 where it leaves the choice to the driver
        assert_eq!(console_size(w([32, 64, 64], [0, 0])), 64);
        assert_eq!(console_size(w([32, 64, 0], [0, 0])), 64);
    }

    #[test]
    fn probe_line_gives_the_wave_sizes() {
        let line = r#"{"status":"ok","wg":[8,4,1],"wave":[32,0,0],"hwave":[0,32],"warn":"","res":{}}"#;
        assert_eq!(Waves::from_probe(line), Some(w([32, 0, 0], [0, 32])));
        assert_eq!(Waves::from_probe(r#"{"status":"fail"}"#), None);
    }
}
