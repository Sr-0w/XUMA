//! Pipelines from the translator's output.
//!
//! A translated stage comes as a [`Translation`]: SPIR-V, its interface (roots, user words, push
//! base), its static samplers, its group size and wave size. A pipeline is made once: its layout
//! (sets 0 and 1, the heap; set 2, the stage's static samplers as immutable samplers), its push
//! program, its Vulkan pipeline, with descriptor buffers. Layouts and samplers are shared by
//! content: two pipelines with the same static samplers share one set 2 layout.

use std::collections::HashMap;

use ash::vk;

use crate::front::PipelineEntry;
use crate::push::{PushProgram, StageInterface};
use crate::sampler::{self, SamplerDesc, SamplerLimits};

/// Static samplers a stage may declare (the translator's set 2: s0..s8).
pub const STATIC_SAMPLERS: usize = 9;

/// A translated stage.
pub struct Translation {
    pub spirv: Vec<u32>,
    pub stage: vk::ShaderStageFlags,
    pub push_base: u32,
    pub roots: Vec<(char, u32)>,
    /// (index, slot, kind, dword).
    pub user_words: Vec<(u32, u32, u32, u32)>,
    pub user_dwords: u32,
    /// `s0`.. as the shader declares them (`None`: the default sampler).
    pub static_samplers: [Option<SamplerDesc>; STATIC_SAMPLERS],
    pub threads: [u32; 3],
    /// The subgroup size the program needs (None: the driver's choice).
    pub wave: Option<u32>,
    /// A vertex shader's input signature: (semantic name, index, register, system value).
    pub inputs: Vec<(String, u32, u32, u32)>,
    /// The device extensions the module needs (`translation::needs`).
    pub needs: u8,
}

/// A set 2 layout and its samplers, by the samplers' description.
struct StaticSet {
    layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    #[allow(dead_code)]
    samplers: Vec<vk::Sampler>,
}

/// The key of a static set: the descriptions' bits.
type StaticKey = [[u32; 12]; STATIC_SAMPLERS];

fn static_key(s: &[Option<SamplerDesc>; STATIC_SAMPLERS]) -> StaticKey {
    std::array::from_fn(|i| match s[i] {
        None => [u32::MAX; 12],
        Some(d) => {
            let b = d.border_rgba.unwrap_or([f32::NAN; 4]);
            [d.filter, d.address[0], d.address[1], d.address[2], d.bias.to_bits(), d.aniso, d.cmp, d.border, b[0].to_bits() ^ b[1].to_bits().rotate_left(8) ^ b[2].to_bits().rotate_left(16) ^ b[3].to_bits().rotate_left(24), d.min_lod.to_bits(), d.max_lod.to_bits(), 0]
        }
    })
}

/// The default static sampler (a stage that declares a sampler the title did not describe).
const DEFAULT_SAMPLER: SamplerDesc = SamplerDesc { filter: 0x15, address: [1, 1, 1], bias: 0.0, aniso: 1, cmp: 8, border: 0, border_rgba: None, min_lod: 0.0, max_lod: f32::MAX };

/// The pipeline cache in parts: the AMD Windows driver hands back at most ~1.43 GiB from one
/// `vkGetPipelineCacheData` (STATE.md vk24-vk25, 2026-12-04: a cache past that saved only part of
/// what it held, and the run compiled thousands again). Each pipeline goes to the part its shaders
/// name ([`cache_part`]), the same when warming and in a run; each part is a file of its own.
pub const CACHE_PARTS: usize = 8;

/// Part `k` of the render core's pipeline cache on disk, beside the shader store's databases.
pub fn cache_file(k: usize) -> Option<std::path::PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    Some(std::path::PathBuf::from(home).join(format!(".local/share/xuma/shader-store/xuma-render-s{k}.pcache")))
}

/// Writes part `k`'s data to its file in place of the old one, whole or not at all: a temporary
/// file, flushed to the disk, then renamed over it (a crash leaves the old file or the new one).
pub fn write_part(k: usize, data: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let path = cache_file(k).ok_or("no home folder for the pipeline cache")?;
    let tmp = path.with_extension("tmp");
    let e = |p: &std::path::Path, x: std::io::Error| format!("{}: {x}", p.display());
    let mut f = std::fs::File::create(&tmp).map_err(|x| e(&tmp, x))?;
    f.write_all(data).map_err(|x| e(&tmp, x))?;
    f.sync_all().map_err(|x| e(&tmp, x))?;
    drop(f);
    std::fs::rename(&tmp, &path).map_err(|x| e(&path, x))
}

/// The files of the render core's pipeline cache (contract.rs).
pub fn cache_files() -> Option<crate::contract::CacheFiles> {
    let parts: Vec<_> = (0..CACHE_PARTS).filter_map(cache_file).collect();
    let dir = parts.first()?.parent()?.to_owned();
    Some(crate::contract::CacheFiles { parts, marker: dir.join("xuma-render-warm.txt"), contract: dir.join("xuma-render-pipelines.contract") })
}

/// The cache on disk made ready for `translations` on this device, before it is read
/// ([`Pipelines::new`]): parts of another contract are deleted. What is in use and what went, as
/// lines for the log.
pub fn claim_cache(g: &crate::gpu::Gpu, translations: &str) -> Result<Vec<String>, String> {
    let want = crate::contract::pipelines(translations, g.mem.instance(), g.mem.physical_device());
    let files = cache_files().ok_or("no home folder for the pipeline cache")?;
    let gone = files.claim(&want)?;
    let mut out: Vec<String> = want.rows().map(|(n, v)| format!("pipeline cache contract: {n} = {v}")).collect();
    if !gone.is_empty() {
        out.push(format!("pipeline cache deleted, of another contract: {}", gone.join("; ")));
    }
    Ok(out)
}

/// The cache part of a pipeline made of these shaders ((stage, translation hash) as recorded).
pub fn cache_part<'a>(shaders: impl IntoIterator<Item = (&'a str, &'a str)>) -> usize {
    let mut h = blake3::Hasher::new();
    for (stage, hash) in shaders {
        h.update(stage.as_bytes());
        h.update(hash.as_bytes());
    }
    h.finalize().as_bytes()[0] as usize % CACHE_PARTS
}

pub struct Pipelines {
    heap_sets: [vk::DescriptorSetLayout; 2],
    limits: SamplerLimits,
    statics: HashMap<StaticKey, StaticSet>,
    /// The cache parts ([`CACHE_PARTS`]).
    pub(crate) caches: Vec<vk::PipelineCache>,
    /// Bytes read from the cache files at start.
    pub cache_loaded: u64,
}

impl Pipelines {
    pub fn new(dev: &ash::Device, heap_sets: [vk::DescriptorSetLayout; 2], limits: SamplerLimits) -> Result<Self, String> {
        // The cache `xr-warm` wrote (every recorded pipeline, as the core makes it): a pipeline the
        // driver finds there is made in well under a millisecond. The driver checks the header
        // (vendor, device, driver UUID) and starts empty on a mismatch.
        let mut caches = Vec::with_capacity(CACHE_PARTS);
        let mut cache_loaded = 0;
        for k in 0..CACHE_PARTS {
            let data = cache_file(k).and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
            // SAFETY: object creation on a live device; the data lives across the call.
            let cache = unsafe { dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&data), None) }
                .map(|c| {
                    cache_loaded += data.len() as u64;
                    c
                })
                .or_else(|_| unsafe { dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) })
                .map_err(|e| format!("pipeline cache: {e}"))?;
            caches.push(cache);
        }
        Ok(Self { heap_sets, limits, statics: HashMap::new(), caches, cache_loaded })
    }

    /// The cache part of a pipeline made of `shaders` (Vulkan synchronises a cache: builds on any
    /// thread share it).
    pub fn cache_for<'a>(&self, shaders: impl IntoIterator<Item = (&'a str, &'a str)>) -> vk::PipelineCache {
        self.caches[cache_part(shaders)]
    }

    /// Part `k`'s data as the driver gives it now.
    pub fn part_data(&self, dev: &ash::Device, k: usize) -> Result<Vec<u8>, String> {
        // SAFETY: a query on a live cache (internally synchronized).
        unsafe { dev.get_pipeline_cache_data(self.caches[k]) }.map_err(|e| format!("pipeline cache data: {e}"))
    }

    /// Writes every part to its [`cache_file`] (whole, through a temporary file): (part, bytes).
    /// A part near the driver's limit is said: its data would come back cut.
    pub fn save_cache(&self, dev: &ash::Device) -> Result<Vec<(usize, u64)>, String> {
        let mut out = Vec::new();
        for (k, &c) in self.caches.iter().enumerate() {
            // SAFETY: a query on a live cache.
            let data = unsafe { dev.get_pipeline_cache_data(c) }.map_err(|e| format!("pipeline cache data: {e}"))?;
            write_part(k, &data)?;
            out.push((k, data.len() as u64));
        }
        Ok(out)
    }

    /// The pipeline layout for these static samplers (made once per distinct set).
    pub(crate) fn layout(&mut self, dev: &ash::Device, s: &[Option<SamplerDesc>; STATIC_SAMPLERS]) -> Result<vk::PipelineLayout, String> {
        let key = static_key(s);
        if let Some(e) = self.statics.get(&key) {
            return Ok(e.pipeline_layout);
        }
        let mut samplers = Vec::with_capacity(STATIC_SAMPLERS);
        for d in s {
            let st = sampler::state(d.as_ref().unwrap_or(&DEFAULT_SAMPLER), &self.limits);
            match sampler::make(dev, &st) {
                Ok(x) => samplers.push(x),
                Err(e) => {
                    // SAFETY: the samplers made so far are this device's and unused.
                    unsafe { samplers.iter().for_each(|&x| dev.destroy_sampler(x, None)) };
                    return Err(e);
                }
            }
        }
        let b: Vec<_> = (0..STATIC_SAMPLERS as u32)
            .map(|i| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(vk::DescriptorType::SAMPLER).stage_flags(vk::ShaderStageFlags::ALL).immutable_samplers(std::slice::from_ref(&samplers[i as usize])))
            .collect();
        let flags = vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT | vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT;
        // SAFETY: object creation on a live device; the infos and samplers outlive the calls.
        let (layout, pipeline_layout) = unsafe {
            let l2 = dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&b), None).map_err(|e| format!("set 2 layout: {e}"))?;
            let sets = [self.heap_sets[0], self.heap_sets[1], l2];
            let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).offset(0).size(256)];
            match dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None) {
                Ok(pl) => (l2, pl),
                Err(e) => {
                    dev.destroy_descriptor_set_layout(l2, None);
                    return Err(format!("pipeline layout: {e}"));
                }
            }
        };
        self.statics.insert(key, StaticSet { layout, pipeline_layout, samplers });
        Ok(pipeline_layout)
    }

    /// A compute pipeline from its one stage.
    pub fn compute(&mut self, dev: &ash::Device, t: &Translation) -> Result<PipelineEntry, String> {
        if t.stage != vk::ShaderStageFlags::COMPUTE {
            return Err(format!("a compute pipeline from a {:?} stage", t.stage));
        }
        let layout = self.layout(dev, &t.static_samplers)?;
        build_compute(dev, self.caches[0], layout, t)
    }
    /// Destroys every layout and sampler made (no pipeline may be used any more).
    pub fn destroy(&mut self, dev: &ash::Device) {
        // SAFETY: the caller's contract.
        unsafe {
            for (_, s) in self.statics.drain() {
                dev.destroy_pipeline_layout(s.pipeline_layout, None);
                dev.destroy_descriptor_set_layout(s.layout, None);
                s.samplers.iter().for_each(|&x| dev.destroy_sampler(x, None));
            }
            self.caches.drain(..).for_each(|c| dev.destroy_pipeline_cache(c, None));
        }
    }
}

/// A compute pipeline built with `layout` (any thread; `Pipelines::layout` made the layout).
pub fn build_compute(dev: &ash::Device, cache: vk::PipelineCache, layout: vk::PipelineLayout, t: &Translation) -> Result<PipelineEntry, String> {
    if t.stage != vk::ShaderStageFlags::COMPUTE {
        return Err(format!("a compute pipeline from a {:?} stage", t.stage));
    }
    let push = PushProgram::compile(&[StageInterface { push_base: t.push_base, roots: &t.roots, user_words: &t.user_words, user_dwords: t.user_dwords }])?;
    crate::gfx::extensions_enabled(&[t], crate::gfx::raster_decided())?;

        // SAFETY: object creation on a live device; the module is destroyed once the pipeline is made.
        unsafe {
            let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&t.spirv), None).map_err(|e| format!("shader module: {e}"))?;
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(t.wave.unwrap_or(0));
            let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            if t.wave.is_some() {
                stage = stage.push_next(&mut size);
            }
            let mut fb = vk::PipelineCreationFeedback::default();
            let mut fbi = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut fb);
            let ci = vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stage(stage).layout(layout).push_next(&mut fbi);
            let r = dev.create_compute_pipelines(cache, &[ci], None);
            let cached = fb.flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
            dev.destroy_shader_module(module, None);
            let pipeline = r.map_err(|(_, e)| format!("compute pipeline: {e}"))?[0];
            Ok(PipelineEntry { pipeline, layout, point: vk::PipelineBindPoint::COMPUTE, push, threads: t.threads, vertex_slots: 0, restart: false, stages: vk::ShaderStageFlags::COMPUTE, cached, depth_write: false, stencil_write: 0 })
        }
}
