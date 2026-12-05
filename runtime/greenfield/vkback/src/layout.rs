//! The pipeline layout every translated shader is made with: set 0 = the resource descriptor
//! buffer (bindings 0-6, `desc_counts`), set 1 = 2,048 samplers, set 2 = the pipeline's own static
//! samplers (nine embedded immutable samplers, `with_samplers`), 256 bytes of push constants, all
//! stages. The renderer (`VulkanBackend::with_dev`, `pipeline_layout`) and the offline cost tool
//! (`vk-xlcost`) both make it here, so the tool compiles a shader exactly as a run does (RADV folds
//! the static samplers into the code).
use crate::dev::Dev;
use crate::shader::SamplerDesc;
use crate::viewdesc;
use ash::vk;

pub struct Layout {
    pub sets: [vk::DescriptorSetLayout; 2],
    pub pipe: vk::PipelineLayout,
}

/// Set 0, the resource heap: its bindings' types, in binding order. **The contract with the shader
/// side** (dxil-probe, `tools/probe.cpp` `SET_RES`/`B_*`): a translated shader may only use the
/// (set, binding) pairs [`declared`] gives; [`check_spirv`] refuses a pipeline that uses another
/// (an undeclared binding is an invalid pipeline: the AMD Windows driver crashed on one, 2026-12-05).
pub const SET0: [vk::DescriptorType; 7] = [
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER,
];
/// Set 0 binding 7: the heap's acceleration-structure array as dxil-spirv reads it (`RTASHeap`, one
/// storage buffer of host top-level device addresses indexed by the lifted query's lookup: vkback
/// `tlas_addrs`, hwrt.rs; vkshader shader.rs `TLAS_KEYS`). dxil-probe binds heap RTAS there as SSBO.
pub const SET0_RTAS: u32 = 7;
/// Set 1: the sampler heap (binding 0). Set 2: the pipeline's static samplers s0..s8.
pub const STATIC_SAMPLERS: u32 = 9;

/// Whether the layout declares (set, binding).
pub fn declared(set: u32, binding: u32) -> bool {
    match set {
        0 => (binding as usize) < SET0.len() || binding == SET0_RTAS,
        1 => binding == 0,
        2 => binding < STATIC_SAMPLERS,
        _ => false,
    }
}

/// The (set, binding) pairs a SPIR-V module decorates (`OpDecorate` DescriptorSet and Binding on
/// the same id; a Binding without a DescriptorSet is set 0).
pub fn spirv_bindings(words: &[u32]) -> Vec<(u32, u32)> {
    use std::collections::BTreeMap;
    let mut sets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut binds: BTreeMap<u32, u32> = BTreeMap::new();
    let mut i = 5;
    while i < words.len() {
        let w = words[i];
        let (n, op) = ((w >> 16) as usize, w & 0xffff);
        if n == 0 {
            break;
        }
        // OpDecorate (71): target, decoration, literal. DescriptorSet = 34, Binding = 33.
        if op == 71 && n >= 4 && i + 3 < words.len() {
            match words[i + 2] {
                34 => {
                    sets.insert(words[i + 1], words[i + 3]);
                }
                33 => {
                    binds.insert(words[i + 1], words[i + 3]);
                }
                _ => {}
            }
        }
        i += n;
    }
    binds.iter().map(|(id, b)| (sets.get(id).copied().unwrap_or(0), *b)).collect()
}

/// `Err` naming the first (set, binding) the module uses that the layout does not declare.
pub fn check_spirv(words: &[u32]) -> Result<(), String> {
    match spirv_bindings(words).into_iter().find(|&(s, b)| !declared(s, b)) {
        Some((s, b)) => Err(format!("shader uses set {s} binding {b}, which the pipeline layout does not declare")),
        None => Ok(()),
    }
}

/// Makes the layout for a heap of `heap_slots` view slots.
pub fn make(d: &Dev, heap_slots: u32) -> Result<Layout, String> {
    let e = |x: vk::Result| format!("vulkan: {x}");
    let all = vk::ShaderStageFlags::ALL;
    let ty = SET0;
    let counts = crate::desc_counts(heap_slots);
    let b0: Vec<_> = ty
        .iter()
        .enumerate()
        .map(|(i, t)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(*t).descriptor_count(counts[i]).stage_flags(all))
        .chain(std::iter::once(vk::DescriptorSetLayoutBinding::default().binding(SET0_RTAS).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(all)))
        .collect();
    // SAFETY: plain object creation on a live device; the create infos outlive the calls.
    unsafe {
        let l0 = d.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&b0), None).map_err(e)?;
        let b1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(2048).stage_flags(all)];
        let l1 = d.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&b1), None).map_err(e)?;
        let sets = [l0, l1];
        let push = [vk::PushConstantRange::default().stage_flags(all).offset(0).size(256)];
        let pipe = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None).map_err(e)?;
        Ok(Layout { sets, pipe })
    }
}

/// The layout of one pipeline: sets 0 and 1 of [`make`] plus set 2 with its static samplers
/// (`descs[i]` = s`i` as its shaders declare it, `None` = the default sampler). Returns the layout,
/// set 2's layout and the nine samplers (the caller destroys all three with the pipeline).
pub fn with_samplers(d: &Dev, sets: [vk::DescriptorSetLayout; 2], descs: &[Option<SamplerDesc>; 9]) -> Result<(vk::PipelineLayout, vk::DescriptorSetLayout, Vec<vk::Sampler>), String> {
    let e = |x: vk::Result| format!("vulkan: {x}");
    let mut samplers = vec![];
    for q in descs {
        samplers.push(sampler(d, q.as_ref())?);
    }
    let b2: Vec<_> = (0..STATIC_SAMPLERS)
        .map(|i| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(vk::DescriptorType::SAMPLER).stage_flags(vk::ShaderStageFlags::ALL).immutable_samplers(std::slice::from_ref(&samplers[i as usize])))
        .collect();
    // SAFETY: plain object creation on a live device; the create infos and samplers outlive the calls.
    unsafe {
        let l2 = d.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT | vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT).bindings(&b2), None).map_err(e)?;
        let layouts = [sets[0], sets[1], l2];
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).offset(0).size(256)];
        let pl = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push), None).map_err(e)?;
        if crate::pipejob::fp_on() {
            // What the layout is made of (VKB_PIPE_FP): the static samplers as the device gets them.
            let q: Vec<String> = descs.iter().map(|q| format!("{:?}", q.map(|q| { let mut r = q; let b = crate::config_overlay::mip_lod_bias(); if b != 0.0 && !r.bias.is_nan() { r.bias += b; } viewdesc::sanitise_sampler(&r, d.limits.max_sampler_lod_bias) }))).collect();
            crate::pipejob::layout_fp(vk::Handle::as_raw(pl), q.join(";"));
        }
        Ok((pl, l2, samplers))
    }
}

/// Pipeline layout whose set 2 holds the static samplers declared across `trs` (`s0..s8`).
pub fn pipeline_layout_for(
    d: &Dev,
    sets: [vk::DescriptorSetLayout; 2],
    trs: &[crate::shader::Translated],
) -> Result<(vk::PipelineLayout, vk::DescriptorSetLayout, Vec<vk::Sampler>), String> {
    let mut descs: [Option<SamplerDesc>; 9] = [None; 9];
    for tr in trs {
        for (i, q) in tr.samplers.iter().enumerate().take(9) {
            descs[i].get_or_insert(*q);
        }
    }
    with_samplers(d, sets, &descs)
}

/// A D3D12 sampler (static description or heap sampler) as a Vulkan sampler.
pub fn sampler(d: &Dev, q: Option<&SamplerDesc>) -> Result<vk::Sampler, String> {
    let dflt = SamplerDesc { filter: 0x15, address: [3, 3, 3], bias: 0.0, aniso: 1, cmp: 1, border: 0, border_rgba: None, min_lod: 0.0, max_lod: 1000.0 };
    let mut raw = q.copied().unwrap_or(dflt);
    let bias_offset = crate::config_overlay::mip_lod_bias();
    if bias_offset != 0.0 && !raw.bias.is_nan() {
        raw.bias += bias_offset;
    }
    let q = viewdesc::sanitise_sampler(&raw, d.limits.max_sampler_lod_bias);
    let lin = |b: bool| if b { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let addr = |a: u32| match a {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    };
    let f = q.filter;
    // D3D12_FILTER_ANISOTROPIC (0x55) and MIN_MAG_ANISOTROPIC_MIP_POINT (0x54), with their
    // comparison and min/max forms: the anisotropic bit.
    let aniso = f & 0x40 != 0;
    let cmp = f & 0x180 == 0x80 || f & 0x180 == 0x80;
    let reduction = match f & 0x180 {
        0x100 => Some(vk::SamplerReductionMode::MIN),
        0x180 => Some(vk::SamplerReductionMode::MAX),
        _ => None,
    };
    let forced_aniso = crate::config_overlay::aniso_override();
    let linear_non_cmp = !cmp && (aniso || (f & 0x14 == 0x14));
    let (aniso_en, max_aniso) = if forced_aniso > 0 && linear_non_cmp {
        (true, q.aniso.max(u32::from(forced_aniso)).clamp(1, 16) as f32)
    } else {
        (aniso && q.aniso > 1, q.aniso.clamp(1, 16) as f32)
    };
    let mut ci = vk::SamplerCreateInfo::default()
        .mag_filter(lin(f & 4 != 0))
        .min_filter(lin(f & 0x10 != 0))
        .mipmap_mode(if f & 1 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
        .address_mode_u(addr(q.address[0]))
        .address_mode_v(addr(q.address[1]))
        .address_mode_w(addr(q.address[2]))
        .mip_lod_bias(q.bias)
        .anisotropy_enable(aniso_en)
        .max_anisotropy(max_aniso)
        .compare_enable(cmp)
        .compare_op(vk::CompareOp::from_raw(q.cmp.saturating_sub(1).min(7) as i32))
        .min_lod(q.min_lod)
        .max_lod(q.max_lod);
    let (border, custom) = match viewdesc::border_color(&q, d.custom_border) {
        (_, Some(_)) if !viewdesc::custom_border_room() => (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None),
        b => b,
    };
    ci = ci.border_color(border);
    let mut cbc = vk::SamplerCustomBorderColorCreateInfoEXT::default().custom_border_color(vk::ClearColorValue { float32: custom.unwrap_or_default() });
    if custom.is_some() {
        ci = ci.push_next(&mut cbc);
    }
    let mut red = vk::SamplerReductionModeCreateInfo::default();
    if let Some(r) = reduction {
        red = red.reduction_mode(r);
        ci = ci.push_next(&mut red);
    }
    // SAFETY: plain object creation; the chained structs outlive the call.
    unsafe { d.dev.create_sampler(&ci, None) }.map_err(|e| format!("sampler: {e}"))
}

#[cfg(test)]
mod contract_tests {
    use super::*;

    /// A module header and `OpDecorate %id DescriptorSet set` / `Binding b` for each pair.
    fn module(pairs: &[(u32, u32)]) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        for (k, &(s, b)) in pairs.iter().enumerate() {
            let id = 10 + k as u32;
            w.extend([4 << 16 | 71, id, 34, s]);
            w.extend([4 << 16 | 71, id, 33, b]);
        }
        w
    }

    #[test]
    fn declared_bindings_pass_and_undeclared_ones_are_refused() {
        assert!(check_spirv(&module(&[(0, 0), (0, 6), (1, 0), (2, 8)])).is_ok());
        // Set 0 binding 7 is the heap RTAS buffer; binding 8 and dxil-probe's SET_META (set 3) are not.
        assert!(check_spirv(&module(&[(0, 7)])).is_ok());
        assert!(check_spirv(&module(&[(0, 8)])).unwrap_err().contains("set 0 binding 8"));
        assert!(check_spirv(&module(&[(3, 0)])).is_err());
        assert!(check_spirv(&module(&[(2, 9)])).is_err());
    }

    /// `VKB_SPIRV_DIR=<dir of .spv>`: every module there checked against the layout (e.g.
    /// `vk-xlcost --isa` output). Skipped without the variable.
    #[test]
    fn translated_corpus_uses_only_declared_bindings() {
        let Ok(dir) = std::env::var("VKB_SPIRV_DIR") else { return };
        let mut bad = vec![];
        let mut n = 0;
        for e in std::fs::read_dir(&dir).unwrap().flatten() {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "spv") {
                let b = std::fs::read(&p).unwrap();
                let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                n += 1;
                if let Err(why) = check_spirv(&w) {
                    bad.push(format!("{}: {why}", p.display()));
                }
            }
        }
        assert!(bad.is_empty(), "{} of {n} modules break the layout contract:\n{}", bad.len(), bad.join("\n"));
    }
}
