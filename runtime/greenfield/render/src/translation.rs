//! Translations as the translator stores them: one SQLite database per translator build
//! (`shaders`: hash, push base, meta; `spirv`: hash, push base, code), the meta a JSON object.
//!
//! **The meta's contract** (translate-dir): `stage` ("VS", "PS", "CS", ...), `user_data` rows of
//! four numbers (index, slot, kind, dword), `user_dwords`, `root_cbvs` / `root_srvs` /
//! `root_uavs` (slots, pushed in that order), `samplers` (static samplers: filter, address[3],
//! bias, aniso, cmp, border, min_lod, max_lod), `threads` (a compute group), `waves` (`wave`:
//! declared min, max, preferred; `hwave`: the converter's heuristic min, max).

use ash::vk;

use crate::pipelines::{STATIC_SAMPLERS, Translation};
use crate::sampler::SamplerDesc;

/// A translation's stage from the meta's name.
pub fn stage_of(name: &str) -> Option<vk::ShaderStageFlags> {
    use vk::ShaderStageFlags as S;
    Some(match name {
        "VS" | "vertex" => S::VERTEX,
        "PS" | "pixel" => S::FRAGMENT,
        "CS" | "compute" => S::COMPUTE,
        "GS" | "geometry" => S::GEOMETRY,
        "MS" | "mesh" => S::MESH_EXT,
        "AS" | "amplification" | "task" => S::TASK_EXT,
        _ => return None,
    })
}

/// The wave sizes the converter read from the program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Waves {
    pub min: u32,
    pub max: u32,
    pub preferred: u32,
}

/// The subgroup size a compute stage runs at: the size the console ran it at (AGENTS.md rule 29).
/// A declared `[WaveSize]` gives it (its preferred size, else the top of its range on a device of
/// 32 to 64 lanes); without a declaration the console ran 64 lanes.
pub fn compute_wave(w: Option<Waves>) -> u32 {
    let Some(w) = w.filter(|w| w.min != 0) else { return 64 };
    let max = if w.max == 0 { w.min } else { w.max };
    if (32..=64).contains(&w.preferred) {
        w.preferred
    } else if max < 32 {
        // A range below the device's: no size required, the driver's 64.
        64
    } else if w.min > 32 || max < 64 {
        max.min(64)
    } else {
        64
    }
}

/// Parses a meta and its SPIR-V into a translation.
pub fn parse(meta: &[u8], spirv_bytes: &[u8], push_base: u32) -> Result<Translation, String> {
    let m: serde_json::Value = serde_json::from_slice(meta).map_err(|e| format!("meta: {e}"))?;
    let stage_name = m["stage"].as_str().ok_or("meta: no stage")?;
    let stage = stage_of(stage_name).ok_or_else(|| format!("meta: stage {stage_name} unknown"))?;
    let num = |v: &serde_json::Value, what: &str| v.as_u64().map(|x| x as u32).ok_or_else(|| format!("meta: {what} is not a number"));
    let mut user_words = Vec::new();
    let mut max_index = 0;
    for row in m["user_data"].as_array().ok_or("meta: no user_data list")? {
        let w = (num(&row[0], "user index")?, num(&row[1], "user slot")?, num(&row[2], "user kind")?, num(&row[3], "user dword")?);
        max_index = max_index.max(w.0 + 1);
        user_words.push(w);
    }
    let user_dwords = m["user_dwords"].as_u64().map_or(max_index.div_ceil(4) * 4, |v| v as u32);
    let mut roots = Vec::new();
    for (key, class) in [("root_cbvs", 'c'), ("root_srvs", 's'), ("root_uavs", 'u')] {
        for s in m[key].as_array().into_iter().flatten() {
            roots.push((class, num(s, key)?));
        }
    }
    let mut static_samplers: [Option<SamplerDesc>; STATIC_SAMPLERS] = [None; STATIC_SAMPLERS];
    for (i, q) in m["samplers"].as_array().into_iter().flatten().enumerate().take(STATIC_SAMPLERS) {
        let f = |v: &serde_json::Value, what: &str| v.as_f64().map(|x| x as f32).ok_or_else(|| format!("meta: sampler {what} missing"));
        static_samplers[i] = Some(SamplerDesc {
            filter: num(&q["filter"], "sampler filter")?,
            address: [num(&q["address"][0], "sampler address")?, num(&q["address"][1], "sampler address")?, num(&q["address"][2], "sampler address")?],
            bias: f(&q["bias"], "bias")?,
            aniso: num(&q["aniso"], "sampler aniso")?,
            cmp: num(&q["cmp"], "sampler cmp")?,
            border: num(&q["border"], "sampler border")?,
            border_rgba: None,
            min_lod: f(&q["min_lod"], "min_lod")?,
            max_lod: f(&q["max_lod"], "max_lod")?,
        });
    }
    let threads = match m["threads"].as_array() {
        Some(t) if t.len() == 3 => [num(&t[0], "threads")?, num(&t[1], "threads")?, num(&t[2], "threads")?],
        _ => [1, 1, 1],
    };
    let waves = m["waves"]["wave"].as_array().filter(|a| a.len() == 3).map(|a| Waves {
        min: a[0].as_u64().unwrap_or(0) as u32,
        max: a[1].as_u64().unwrap_or(0) as u32,
        preferred: a[2].as_u64().unwrap_or(0) as u32,
    });
    if spirv_bytes.len() % 4 != 0 || spirv_bytes.len() < 20 {
        return Err(format!("SPIR-V of {} bytes", spirv_bytes.len()));
    }
    let spirv: Vec<u32> = spirv_bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let wave = match stage {
        vk::ShaderStageFlags::COMPUTE => Some(compute_wave(waves)),
        vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TASK_EXT => Some(64),
        _ => None,
    };
    let inputs = m["vs_inputs"]
        .as_array()
        .map(|rows| rows.iter().filter_map(|r| Some((r[0].as_str()?.to_owned(), r[1].as_u64()? as u32, r[2].as_u64()? as u32, r[3].as_u64()? as u32))).collect())
        .unwrap_or_default();
    let needs = needs(&spirv)?;
    Ok(Translation { spirv, stage, push_base, roots, user_words, user_dwords, static_samplers, threads, wave, inputs, needs })
}

/// The device extensions a translation's module needs beyond Vulkan 1.3 ([`needs`]), one bit
/// each; [`EXTENSIONS`] names them.
pub mod need {
    pub const DERIVATIVES: u8 = 1;
    pub const IMAGE_INT64: u8 = 2;
    pub const RAY_QUERY: u8 = 4;
    pub const POSITION_FETCH: u8 = 8;
    pub const INTERLOCK: u8 = 16;
    pub const BARYCENTRIC: u8 = 32;
    pub const MESH: u8 = 64;
}

/// The extension behind each [`need`] bit.
pub const EXTENSIONS: [(u8, &std::ffi::CStr); 7] = [
    (need::DERIVATIVES, c"VK_KHR_compute_shader_derivatives"),
    (need::IMAGE_INT64, c"VK_EXT_shader_image_atomic_int64"),
    (need::RAY_QUERY, c"VK_KHR_ray_query"),
    (need::POSITION_FETCH, c"VK_KHR_ray_tracing_position_fetch"),
    (need::INTERLOCK, c"VK_EXT_fragment_shader_interlock"),
    (need::BARYCENTRIC, c"VK_KHR_fragment_shader_barycentric"),
    (need::MESH, c"VK_EXT_mesh_shader"),
];

/// What a module's capabilities need of the device, read once per translation from its
/// capability instructions (they follow the header, before anything else): the [`need`] bits.
/// The capabilities Vulkan 1.3 has with the features the device turns on (umem create.rs: every
/// queried feature stays on) need nothing more. A capability outside this table is an error: a
/// module the renderer cannot tell it can run is not made (rule 32).
///
/// The extension-backed ones and what in a console program brings them: a compute derivative
/// group (quad operations in a compute or mesh program: the console's quad is threads 4n..4n+3,
/// which only the linear group fixes on the host), 64-bit image atomics (`image_atomic_*` with a
/// two-dword texel), ray queries (lifted traversal loops) and their vertex fetch, ordered pixel
/// sections, barycentrics, mesh programs.
pub fn needs(spirv: &[u32]) -> Result<u8, String> {
    let mut bits = 0;
    let mut i = 5;
    while let Some(&w) = spirv.get(i) {
        let (len, op) = ((w >> 16) as usize, w & 0xFFFF);
        if len == 0 || op != 17 {
            break;
        }
        let cap = spirv.get(i + 1).copied().unwrap_or(0);
        bits |= match cap {
            // Shader, Float64, Int64, Int64Atomics, ClipDistance, CullDistance, MinLod, Sampled1D,
            // Image1D, SampledBuffer, ImageBuffer, ImageQuery, StorageImageRead/WriteWithoutFormat,
            // GroupNonUniform (Vote, Arithmetic, Ballot, Shuffle, Quad), DrawParameters,
            // DenormPreserve, SignedZeroInfNanPreserve, RuntimeDescriptorArray and the
            // non-uniform indexings, VulkanMemoryModel, PhysicalStorageBufferAddresses,
            // DemoteToHelperInvocation.
            1 | 10 | 11 | 12 | 32 | 33 | 42 | 43 | 44 | 46 | 47 | 50 | 55 | 56 | 61..=68 | 4427 | 4464 | 4466 | 5302..=5312 | 5345 | 5347 | 5379 => 0,
            5288 | 5350 => need::DERIVATIVES,
            5016 => need::IMAGE_INT64,
            4472 | 4478 => need::RAY_QUERY,
            5391 => need::POSITION_FETCH,
            5378 => need::INTERLOCK,
            5284 => need::BARYCENTRIC,
            5283 => need::MESH,
            c => return Err(format!("a module declaring SPIR-V capability {c}, which the renderer does not know a device feature for")),
        };
        i += len;
    }
    Ok(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module header then `OpCapability c` for each of `caps`, then an OpMemoryModel.
    fn module(caps: &[u32]) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        for &c in caps {
            w.extend([2 << 16 | 17, c]);
        }
        w.extend([3 << 16 | 14, 5348, 3]);
        w
    }

    /// The capabilities a translation needs of the device (the store's whole set, translations
    /// of 2026-12-12: 40 capabilities), and the extension each brings. Proof: the converter
    /// declares a compute derivative group for quad operations in mesh programs (the console's
    /// `ds_swizzle_b32 offset:28/60/92`, quad broadcasts, in 42 mesh programs) and Int64ImageEXT
    /// for the console's 64-bit `image_atomic_umax` (dmask 0x3, 679 programs). Gap: the device was
    /// made without either extension, so those modules were invalid (VUID 08740, 08742, 10153).
    #[test]
    fn what_each_capability_needs_of_the_device() {
        let core = [1, 10, 11, 12, 32, 33, 42, 43, 44, 46, 47, 50, 55, 56, 61, 62, 63, 64, 65, 68, 4427, 4464, 4466, 5302, 5307, 5308, 5311, 5312, 5345, 5347, 5379];
        assert_eq!(needs(&module(&core)), Ok(0));
        for (cap, bit) in [(5350, need::DERIVATIVES), (5288, need::DERIVATIVES), (5016, need::IMAGE_INT64), (4472, need::RAY_QUERY), (4478, need::RAY_QUERY), (5391, need::POSITION_FETCH), (5378, need::INTERLOCK), (5284, need::BARYCENTRIC), (5283, need::MESH)] {
            assert_eq!(needs(&module(&[1, cap])), Ok(bit), "capability {cap}");
        }
        assert_eq!(needs(&module(&[5283, 5350, 61])), Ok(need::MESH | need::DERIVATIVES));
        assert!(needs(&module(&[1, 4479])).is_err(), "a capability the renderer cannot tell is refused");
        // Every bit has its extension.
        assert_eq!(EXTENSIONS.iter().fold(0, |m, (b, _)| m | b), 0x7F);
    }

    #[test]
    fn a_meta_as_the_translator_writes_it() {
        let meta = br#"{"stage":"CS","user_data":[[0,0,0,0],[1,2,2,0],[2,0,262,0]],"user_dwords":4,"root_cbvs":[],"root_srvs":[255,3],"root_uavs":[1],"samplers":[{"filter":21,"address":[1,1,3],"bias":0.0,"aniso":1,"cmp":8,"border":0,"min_lod":0.0,"max_lod":3.4e38}],"threads":[64,1,1],"waves":{"wave":[32,32,32],"hwave":[0,0]}}"#;
        let spirv = [0x07230203u32, 0x10000, 0, 1, 0].map(u32::to_le_bytes).concat();
        let t = parse(meta, &spirv, 0).unwrap();
        assert_eq!(t.stage, vk::ShaderStageFlags::COMPUTE);
        assert_eq!(t.roots, [('s', 255), ('s', 3), ('u', 1)]);
        assert_eq!(t.user_words[2], (2, 0, 262, 0));
        assert_eq!(t.threads, [64, 1, 1]);
        assert_eq!(t.wave, Some(32));
        assert_eq!(t.static_samplers[0].unwrap().filter, 21);
        assert!(t.static_samplers[1].is_none());
    }

    #[test]
    fn waves_follow_the_console() {
        assert_eq!(compute_wave(None), 64);
        assert_eq!(compute_wave(Some(Waves { min: 0, max: 0, preferred: 0 })), 64);
        assert_eq!(compute_wave(Some(Waves { min: 32, max: 32, preferred: 32 })), 32);
        assert_eq!(compute_wave(Some(Waves { min: 32, max: 64, preferred: 0 })), 64);
    }
}
