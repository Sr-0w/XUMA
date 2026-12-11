//! A title sampler (`D3D12_SAMPLER_DESC` / static sampler as the translator's meta gives it) as a
//! Vulkan sampler: the API's encoding, decoded here.
//!
//! `Filter`: bit 0 mip linear, bit 2 mag linear, bit 4 min linear, bit 6 anisotropic, bits 7-8 the
//! reduction (0 standard, 1 comparison, 2 minimum, 3 maximum). Address modes 1 wrap, 2 mirror,
//! 3 clamp, 4 border, 5 mirror once. Comparison 1 never .. 8 always.

use ash::vk;

/// A sampler as the title describes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerDesc {
    pub filter: u32,
    pub address: [u32; 3],
    pub bias: f32,
    pub aniso: u32,
    pub cmp: u32,
    /// Static border colour: 0 transparent black, 1 opaque black, 2 opaque white (3, 4: the
    /// integer opaque black and white).
    pub border: u32,
    /// A heap sampler's own border colour.
    pub border_rgba: Option<[f32; 4]>,
    pub min_lod: f32,
    pub max_lod: f32,
}

/// What the device takes (limits the description is clamped to).
#[derive(Clone, Copy, Debug)]
pub struct SamplerLimits {
    pub max_aniso: f32,
    pub max_bias: f32,
    /// VK_EXT_custom_border_color usable without a format.
    pub custom_border: bool,
}

/// The Vulkan sampler state of `d`: create info fields, the reduction mode, and the custom border
/// colour when one is needed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerState {
    pub mag: vk::Filter,
    pub min: vk::Filter,
    pub mip: vk::SamplerMipmapMode,
    pub address: [vk::SamplerAddressMode; 3],
    pub bias: f32,
    pub aniso: Option<f32>,
    pub compare: Option<vk::CompareOp>,
    pub reduction: vk::SamplerReductionMode,
    pub border: vk::BorderColor,
    pub custom_border: Option<[f32; 4]>,
    pub min_lod: f32,
    pub max_lod: f32,
}

fn address(m: u32) -> vk::SamplerAddressMode {
    match m {
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::REPEAT,
    }
}

fn compare(c: u32) -> vk::CompareOp {
    match c {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    }
}

/// Decodes `d` for a device with `lim`.
pub fn state(d: &SamplerDesc, lim: &SamplerLimits) -> SamplerState {
    let f = d.filter;
    let lin = |bit: u32| if f >> bit & 1 != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let anisotropic = f & 0x40 != 0;
    let reduction_kind = f >> 7 & 3;
    let (mag, min, mip) = if anisotropic {
        (vk::Filter::LINEAR, vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR)
    } else {
        (lin(2), lin(4), if f & 1 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
    };
    let reduction = match reduction_kind {
        2 => vk::SamplerReductionMode::MIN,
        3 => vk::SamplerReductionMode::MAX,
        _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
    };
    let (border, custom_border) = match d.border_rgba {
        Some(c) if c == [0.0; 4] => (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None),
        Some(c) if c == [0.0, 0.0, 0.0, 1.0] => (vk::BorderColor::FLOAT_OPAQUE_BLACK, None),
        Some(c) if c == [1.0; 4] => (vk::BorderColor::FLOAT_OPAQUE_WHITE, None),
        Some(c) if lim.custom_border => (vk::BorderColor::FLOAT_CUSTOM_EXT, Some(c)),
        Some(_) => (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None),
        None => (
            match d.border {
                1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
                2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
                3 => vk::BorderColor::INT_OPAQUE_BLACK,
                4 => vk::BorderColor::INT_OPAQUE_WHITE,
                _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            },
            None,
        ),
    };
    let finite = |x: f32, or: f32| if x.is_finite() { x } else { or };
    let min_lod = finite(d.min_lod, 0.0).max(0.0);
    SamplerState {
        mag,
        min,
        mip,
        address: d.address.map(address),
        bias: finite(d.bias, 0.0).clamp(-lim.max_bias, lim.max_bias),
        aniso: (anisotropic && d.aniso > 1).then(|| (d.aniso as f32).min(lim.max_aniso)),
        compare: (reduction_kind == 1).then(|| compare(d.cmp)),
        reduction,
        border,
        custom_border,
        min_lod,
        max_lod: finite(d.max_lod, vk::LOD_CLAMP_NONE).max(min_lod),
    }
}

/// Makes the sampler.
pub fn make(dev: &ash::Device, s: &SamplerState) -> Result<vk::Sampler, String> {
    let mut red = vk::SamplerReductionModeCreateInfo::default().reduction_mode(s.reduction);
    let mut cb = vk::SamplerCustomBorderColorCreateInfoEXT::default();
    let mut ci = vk::SamplerCreateInfo::default()
        .mag_filter(s.mag)
        .min_filter(s.min)
        .mipmap_mode(s.mip)
        .address_mode_u(s.address[0])
        .address_mode_v(s.address[1])
        .address_mode_w(s.address[2])
        .mip_lod_bias(s.bias)
        .anisotropy_enable(s.aniso.is_some())
        .max_anisotropy(s.aniso.unwrap_or(1.0))
        .compare_enable(s.compare.is_some())
        .compare_op(s.compare.unwrap_or(vk::CompareOp::ALWAYS))
        .min_lod(s.min_lod)
        .max_lod(s.max_lod)
        .border_color(s.border);
    if s.reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE {
        ci = ci.push_next(&mut red);
    }
    if let Some(c) = s.custom_border {
        cb = cb.custom_border_color(vk::ClearColorValue { float32: c });
        ci = ci.push_next(&mut cb);
    }
    // SAFETY: object creation on a live device; the chain lives across the call.
    unsafe { dev.create_sampler(&ci, None) }.map_err(|e| format!("sampler: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIM: SamplerLimits = SamplerLimits { max_aniso: 16.0, max_bias: 15.99, custom_border: true };

    fn desc(filter: u32) -> SamplerDesc {
        SamplerDesc { filter, address: [1, 3, 4], bias: 0.0, aniso: 16, cmp: 4, border: 2, border_rgba: None, min_lod: 0.0, max_lod: f32::MAX }
    }

    #[test]
    fn filters_and_modes() {
        // MIN_MAG_MIP_LINEAR = 0x15.
        let s = state(&desc(0x15), &LIM);
        assert_eq!((s.min, s.mag, s.mip), (vk::Filter::LINEAR, vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR));
        assert_eq!(s.address, [vk::SamplerAddressMode::REPEAT, vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::SamplerAddressMode::CLAMP_TO_BORDER]);
        assert_eq!((s.aniso, s.compare), (None, None));
        assert_eq!(s.border, vk::BorderColor::FLOAT_OPAQUE_WHITE);
        // MIN_MAG_POINT_MIP_LINEAR = 0x1.
        let s = state(&desc(0x1), &LIM);
        assert_eq!((s.min, s.mag, s.mip), (vk::Filter::NEAREST, vk::Filter::NEAREST, vk::SamplerMipmapMode::LINEAR));
    }

    #[test]
    fn anisotropy_comparison_and_reduction() {
        // ANISOTROPIC = 0x55, COMPARISON_MIN_MAG_MIP_LINEAR = 0x95, MAXIMUM_MIN_MAG_MIP_POINT = 0x180.
        assert_eq!(state(&desc(0x55), &LIM).aniso, Some(16.0));
        assert_eq!(state(&desc(0x95), &LIM).compare, Some(vk::CompareOp::LESS_OR_EQUAL));
        assert_eq!(state(&desc(0x180), &LIM).reduction, vk::SamplerReductionMode::MAX);
    }

    #[test]
    fn a_heap_border_colour_and_bad_lods() {
        let mut d = desc(0);
        d.border_rgba = Some([0.5, 0.25, 0.0, 1.0]);
        d.max_lod = f32::NAN;
        d.min_lod = -2.0;
        let s = state(&d, &LIM);
        assert_eq!((s.border, s.custom_border), (vk::BorderColor::FLOAT_CUSTOM_EXT, Some([0.5, 0.25, 0.0, 1.0])));
        assert_eq!((s.min_lod, s.max_lod), (0.0, vk::LOD_CLAMP_NONE));
    }
}
