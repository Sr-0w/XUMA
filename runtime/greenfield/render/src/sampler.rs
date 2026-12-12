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

impl SamplerDesc {
    /// A `D3D12_SAMPLER_DESC` (13 dwords: filter, address U/V/W, bias, anisotropy, comparison,
    /// border colour x4, min and max LOD).
    pub fn from_d3d(w: &[u32; 13]) -> SamplerDesc {
        let f = f32::from_bits;
        SamplerDesc { filter: w[0], address: [w[1], w[2], w[3]], bias: f(w[4]), aniso: w[5], cmp: w[6], border: 0, border_rgba: Some([f(w[7]), f(w[8]), f(w[9]), f(w[10])]), min_lod: f(w[11]), max_lod: f(w[12]) }
    }

    /// The console's 27-dword sampler description: magnification, minification and mip filters
    /// (words 1-3; 2 and up for the min/mag filters means anisotropic, mip 2 linear), the reduction
    /// mode (word 5: 1 minimum, 2 maximum), address modes (6-8, the D3D12 numbering), min and max
    /// LOD (9, 10), bias (11), anisotropy (13), comparison (16) and border colour (17-20).
    pub fn from_console(w: &[u32; 27]) -> SamplerDesc {
        let (mag, min, mip, mode) = (w[1], w[2], w[3], w[5]);
        let linear = |x: u32| u32::from(x == 1 || x == 3);
        let aniso = mag >= 2 || min >= 2;
        let compare = w[16];
        let compares = (2..=7).contains(&compare);
        let reduction = match mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        // The XY filters are point (0), bilinear (1), anisotropic with point taps (2) and
        // anisotropic with bilinear taps (3): min and mag are linear for 1 and 3 only, the
        // anisotropic bit for 2 and 3, the mip filter its own (none 0, point 1, linear 2). The
        // title makes clamp samplers with anisotropic point taps, point mips and a ratio of 1:
        // point sampling (xr76 probes: words [0, 2, 2, 1, 1, ...], ratio 1).
        let filter = u32::from(aniso) << 6 | linear(min) << 4 | linear(mag) << 2 | u32::from(mip == 2);
        let lod = |x: u32, or: f32| {
            let v = f32::from_bits(x);
            if v.is_nan() { or } else { v.clamp(-f32::MAX, f32::MAX) }
        };
        let min_lod = lod(w[9], 0.0);
        // No mip filter: sampling stays at the minimum LOD.
        let max_lod = if mip == 0 { min_lod } else { lod(w[10], min_lod).max(min_lod) };
        let bias = f32::from_bits(w[11]);
        // Address modes outside 1..=5 become clamp; the console's other modes (half border,
        // mirror-once border) have no Vulkan form: a rule-32 error, as the old renderer
        // (vkback `console_sampler`).
        let address = |m: u32| {
            if (1..=5).contains(&m) {
                m
            } else {
                umem::loud::fail("xuma-render: console sampler address mode outside 1..5 (clamp taken)", || format!("mode {m}; sampler words {w:x?}"));
                3
            }
        };
        if aniso && !(1..=16).contains(&w[13]) {
            umem::loud::fail("xuma-render: console sampler anisotropy outside 1..16 (clamped)", || format!("anisotropy word {}; sampler words {w:x?}", w[13]));
        }
        let f = f32::from_bits;
        SamplerDesc {
            filter: reduction << 7 | filter,
            address: [address(w[6]), address(w[7]), address(w[8])],
            bias: if bias.is_nan() { 0.0 } else { bias.clamp(-16.0, 15.99) },
            aniso: if aniso { w[13].clamp(1, 16) } else { 1 },
            cmp: if reduction == 1 { compare } else { 1 },
            border: 0,
            border_rgba: Some([f(w[17]), f(w[18]), f(w[19]), f(w[20])]),
            min_lod,
            max_lod,
        }
    }

    /// The description's bits (a cache key).
    pub fn key(&self) -> [u32; 13] {
        let b = self.border_rgba.unwrap_or([f32::NAN; 4]);
        [self.filter, self.address[0], self.address[1], self.address[2], self.bias.to_bits(), self.aniso, self.cmp, b[0].to_bits(), b[1].to_bits(), b[2].to_bits(), b[3].to_bits(), self.min_lod.to_bits(), self.max_lod.to_bits() ^ self.border]
    }
}

/// The slots of a shader-visible sampler heap of `count` descriptors the renderer serves. The
/// API caps such a heap at 2,048 samplers, the size of the renderer's sampler heap
/// (`heap::SAMPLERS`); a larger one breaks that contract: rule 32, its first 2,048 served.
pub fn heap_slots(count: u32) -> usize {
    if count > crate::heap::SAMPLERS {
        umem::loud::fail("xuma-render: a shader-visible sampler heap past 2048 samplers (the rest not served)", || format!("{count} samplers"));
    }
    count.min(crate::heap::SAMPLERS) as usize
}

/// What the device takes (limits the description is clamped to).
#[derive(Clone, Copy, Debug)]
pub struct SamplerLimits {
    pub max_aniso: f32,
    pub max_bias: f32,
    /// VK_EXT_custom_border_color usable without a format.
    pub custom_border: bool,
}

impl SamplerLimits {
    /// The device's limits: anisotropy and bias, and custom border colours only where
    /// VK_EXT_custom_border_color is enabled (umem). Also arms the custom border budget
    /// ([`make`]) with the device's `maxCustomBorderColorSamplers`.
    pub fn of(g: &crate::gpu::Gpu) -> SamplerLimits {
        // One device per process: asked once (the extension list is enumerated).
        static LIMITS: std::sync::OnceLock<SamplerLimits> = std::sync::OnceLock::new();
        *LIMITS.get_or_init(|| Self::query(g))
    }

    fn query(g: &crate::gpu::Gpu) -> SamplerLimits {
        let custom_border = g.mem.has_custom_border_color();
        if custom_border {
            let mut cb = vk::PhysicalDeviceCustomBorderColorPropertiesEXT::default();
            let mut p = vk::PhysicalDeviceProperties2::default().push_next(&mut cb);
            // SAFETY: a query on the live physical device; the chain lives across the call.
            unsafe { g.instance.get_physical_device_properties2(g.pdev, &mut p) };
            let max = cb.max_custom_border_color_samplers;
            CUSTOM_BORDER_ROOM.get_or_init(|| std::sync::atomic::AtomicU32::new(max));
        }
        SamplerLimits { max_aniso: g.limits.max_sampler_anisotropy, max_bias: g.limits.max_sampler_lod_bias, custom_border }
    }
}

/// Custom border colour samplers the device can still make (its `maxCustomBorderColorSamplers`
/// less those made; samplers are made once per distinct description and kept).
static CUSTOM_BORDER_ROOM: std::sync::OnceLock<std::sync::atomic::AtomicU32> = std::sync::OnceLock::new();

/// Takes room for one custom border colour sampler; false when the device has none left (or
/// no budget was armed).
fn custom_border_room() -> bool {
    CUSTOM_BORDER_ROOM.get().is_some_and(|r| r.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |n| n.checked_sub(1)).is_ok())
}

/// The border a sampler is made with when its custom colour finds no room: the colour cannot
/// be expressed (rule 32), transparent black taken.
fn without_custom(s: &SamplerState) -> SamplerState {
    umem::loud::fail("xuma-render: a custom border colour sampler past the device's limit (transparent black taken)", || format!("{:?}", s.custom_border));
    SamplerState { border: vk::BorderColor::FLOAT_TRANSPARENT_BLACK, custom_border: None, ..*s }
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
        1 => vk::SamplerAddressMode::REPEAT,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        // The console's half-border and mirror-once-border modes (6-8) and unknown values: clamp,
        // as the old renderer (vkback `layout::sampler`), loudly (made once per distinct sampler).
        _ => {
            umem::loud::fail("xuma-render: sampler address mode with no Vulkan form (clamp taken)", || format!("mode {m}"));
            vk::SamplerAddressMode::CLAMP_TO_EDGE
        }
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
    // Every filter from its bits, anisotropic ones too: 0x55 is linear in all three, 0x54
    // (anisotropic with point mips, the console's aniso filter with a point mip filter) keeps
    // its point mips (vkback `layout::sampler`).
    let (mag, min, mip) = (lin(2), lin(4), if f & 1 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST });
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
        Some(c) => {
            umem::loud::fail("xuma-render: a custom border colour without VK_EXT_custom_border_color (transparent black taken)", || format!("{c:?}"));
            (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None)
        }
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
    let fallback;
    let s = if s.custom_border.is_some() && !custom_border_room() {
        fallback = without_custom(s);
        &fallback
    } else {
        s
    };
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

    /// The console's anisotropic filter with point mips (`0x54`, from its separate mip filter)
    /// keeps point mips; the API's anisotropic filter (`0x55`) is linear in all three.
    #[test]
    fn anisotropic_point_mips_stay_point() {
        let s = state(&desc(0x54), &LIM);
        assert_eq!((s.min, s.mag, s.mip, s.aniso), (vk::Filter::LINEAR, vk::Filter::LINEAR, vk::SamplerMipmapMode::NEAREST, Some(16.0)));
        let s = state(&desc(0x55), &LIM);
        assert_eq!(s.mip, vk::SamplerMipmapMode::LINEAR);
        // From the console's words: aniso bilinear (3), mip point (1), anisotropy 8.
        let mut w = [0u32; 27];
        (w[1], w[2], w[3], w[6], w[7], w[8], w[13], w[16]) = (3, 3, 1, 1, 1, 1, 8, 1);
        w[10] = 13.0f32.to_bits();
        let s = state(&SamplerDesc::from_console(&w), &LIM);
        assert_eq!((s.mip, s.aniso, s.compare), (vk::SamplerMipmapMode::NEAREST, Some(8.0), None));
    }

    /// Address modes the device has no form of are clamp (counted loudly), never repeat.
    #[test]
    fn unknown_address_modes_clamp() {
        let mut d = desc(0x15);
        d.address = [6, 7, 0];
        assert_eq!(state(&d, &LIM).address, [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3]);
    }

    /// A custom border colour needs the extension: without it the colour cannot be expressed
    /// (loud) and transparent black is taken, never a silent stand-in.
    #[test]
    fn a_custom_border_without_the_extension_is_transparent_black() {
        let mut d = desc(0);
        d.border_rgba = Some([0.5, 0.25, 0.0, 1.0]);
        let s = state(&d, &SamplerLimits { custom_border: false, ..LIM });
        assert_eq!((s.border, s.custom_border), (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None));
        // Standard colours need nothing.
        d.border_rgba = Some([1.0; 4]);
        assert_eq!(state(&d, &SamplerLimits { custom_border: false, ..LIM }).border, vk::BorderColor::FLOAT_OPAQUE_WHITE);
    }

    /// The custom border budget: none armed, no room; armed, it runs out.
    #[test]
    fn the_custom_border_budget_runs_out() {
        assert!(CUSTOM_BORDER_ROOM.get().is_none() && !custom_border_room());
        CUSTOM_BORDER_ROOM.get_or_init(|| std::sync::atomic::AtomicU32::new(2));
        assert!(custom_border_room() && custom_border_room() && !custom_border_room());
        let s = SamplerState { custom_border: Some([0.5; 4]), border: vk::BorderColor::FLOAT_CUSTOM_EXT, ..state(&desc(0), &LIM) };
        assert_eq!(without_custom(&s).border, vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
    }

    #[test]
    fn a_sampler_heap_is_served_up_to_the_apis_limit() {
        assert_eq!(heap_slots(16), 16);
        assert_eq!(heap_slots(2048), 2048);
        assert_eq!(heap_slots(4096), 2048);
    }

    /// The title's own console samplers (xr76 probe words): anisotropic point taps with point
    /// mips and a ratio of 1 sample as point; anisotropic bilinear taps with linear mips are the
    /// API's anisotropic filter at their ratio.
    #[test]
    fn the_titles_console_samplers() {
        let w = |mag: u32, min: u32, mip: u32, z: u32, addr: u32, ratio: u32| {
            let mut w = [0u32; 27];
            (w[1], w[2], w[3], w[4]) = (mag, min, mip, z);
            (w[6], w[7], w[8]) = (addr, addr, addr);
            (w[10], w[13], w[16]) = (12.0f32.to_bits(), ratio, 1);
            w
        };
        let s = state(&SamplerDesc::from_console(&w(2, 2, 1, 1, 3, 1)), &LIM);
        assert_eq!((s.mag, s.min, s.mip, s.aniso, s.compare), (vk::Filter::NEAREST, vk::Filter::NEAREST, vk::SamplerMipmapMode::NEAREST, None, None));
        assert_eq!(s.address, [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3]);
        let s = state(&SamplerDesc::from_console(&w(3, 3, 2, 2, 1, 8)), &LIM);
        assert_eq!((s.mag, s.min, s.mip, s.aniso), (vk::Filter::LINEAR, vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR, Some(8.0)));
        assert_eq!(SamplerDesc::from_console(&w(3, 3, 2, 2, 1, 8)).filter, 0x55, "the API's anisotropic filter");
        let s = state(&SamplerDesc::from_console(&w(1, 1, 2, 2, 4, 1)), &LIM);
        assert_eq!((s.mag, s.min, s.mip, s.aniso), (vk::Filter::LINEAR, vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR, None));
    }
}
