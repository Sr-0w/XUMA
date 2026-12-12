//! The title's view descriptions as the stream carries them: the words of a
//! `D3D12_SHADER_RESOURCE_VIEW_DESC` / `D3D12_UNORDERED_ACCESS_VIEW_DESC` (ten dwords), and DXGI
//! formats. Laid out by the API the title builds against (an Xbox contract), decoded here.
//!
//! SRV: `Format`, `ViewDimension`, `Shader4ComponentMapping`, then the union at dword 4 (it holds
//! 64-bit fields, so it is 8-byte aligned). UAV: `Format`, `ViewDimension`, the union at dword 2.
//! Buffer SRV union: `FirstElement` (u64), `NumElements`, `StructureByteStride`, `Flags`.
//! Buffer UAV union: `FirstElement` (u64), `NumElements`, `StructureByteStride`,
//! `CounterOffsetInBytes` (u64), `Flags`.

use ash::vk;

/// `D3D12_SRV_DIMENSION_BUFFER` / `D3D12_UAV_DIMENSION_BUFFER`.
pub const DIM_BUFFER: u32 = 1;
/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`.
pub const DIM_STRUCTURE: u32 = 11;
/// `D3D12_BUFFER_SRV_FLAG_RAW` / `D3D12_BUFFER_UAV_FLAG_RAW`.
const FLAG_RAW: u32 = 1;
/// The console's `*_FLAG_STRIDED_TYPED`.
const FLAG_STRIDED_TYPED: u32 = 2;
const SRV_UNION: usize = 4;
const UAV_UNION: usize = 2;

/// A buffer view's elements: first, count, structure stride, raw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferRange {
    pub first: u64,
    pub count: u64,
    pub stride: u32,
    pub raw: bool,
    /// The console's strided-typed flag (0x2): the count field then holds a byte offset and a
    /// stride goes with a typed format. Not translated: the writer reports it (rule 32).
    pub strided_typed: bool,
}

/// The buffer part of a view description (`srv`: an SRV's layout, else a UAV's).
pub fn buffer(srv: bool, d: &[u32; 10]) -> BufferRange {
    let (o, flags) = if srv { (SRV_UNION, SRV_UNION + 4) } else { (UAV_UNION, UAV_UNION + 6) };
    BufferRange { first: u64::from(d[o]) | u64::from(d[o + 1]) << 32, count: u64::from(d[o + 2]), stride: d[o + 3], raw: d[flags] & FLAG_RAW != 0, strided_typed: d[flags] & FLAG_STRIDED_TYPED != 0 }
}

/// A ray-tracing structure view's location (its structure's address).
pub fn structure(d: &[u32; 10]) -> u64 {
    u64::from(d[SRV_UNION]) | u64::from(d[SRV_UNION + 1]) << 32
}

/// `R32_TYPELESS`: read raw, whatever the flag says.
pub const DXGI_R32_TYPELESS: u32 = 39;

/// The stride-table flags of an integer format (the translator's `VIEW_INTEGER`, `VIEW_SIGNED`).
pub fn integer_bits(format: u32) -> u32 {
    use vkshader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match buffer_format(format) {
        Some(f) if f.signed => VIEW_INTEGER | VIEW_SIGNED,
        Some(f) if f.integer => VIEW_INTEGER,
        _ => 0,
    }
}

/// A DXGI format a buffer view can be typed with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferFormat {
    pub vk: vk::Format,
    pub bytes: u32,
    pub integer: bool,
    pub signed: bool,
}

/// The texel form of a typed buffer view of DXGI format `f` (typeless formats read as unsigned
/// integers). `None` for formats no texel buffer takes.
pub fn buffer_format(f: u32) -> Option<BufferFormat> {
    use vk::Format as F;
    let (vk, bytes, integer, signed) = match f {
        1 | 3 => (F::R32G32B32A32_UINT, 16, true, false),
        2 => (F::R32G32B32A32_SFLOAT, 16, false, false),
        4 => (F::R32G32B32A32_SINT, 16, true, true),
        5 | 7 => (F::R32G32B32_UINT, 12, true, false),
        6 => (F::R32G32B32_SFLOAT, 12, false, false),
        8 => (F::R32G32B32_SINT, 12, true, true),
        9 | 12 => (F::R16G16B16A16_UINT, 8, true, false),
        10 => (F::R16G16B16A16_SFLOAT, 8, false, false),
        11 => (F::R16G16B16A16_UNORM, 8, false, false),
        13 => (F::R16G16B16A16_SNORM, 8, false, false),
        14 => (F::R16G16B16A16_SINT, 8, true, true),
        15 | 17 => (F::R32G32_UINT, 8, true, false),
        16 => (F::R32G32_SFLOAT, 8, false, false),
        18 => (F::R32G32_SINT, 8, true, true),
        23 | 25 => (F::A2B10G10R10_UINT_PACK32, 4, true, false),
        24 => (F::A2B10G10R10_UNORM_PACK32, 4, false, false),
        26 => (F::B10G11R11_UFLOAT_PACK32, 4, false, false),
        27 | 30 => (F::R8G8B8A8_UINT, 4, true, false),
        28 | 29 => (F::R8G8B8A8_UNORM, 4, false, false),
        31 => (F::R8G8B8A8_SNORM, 4, false, false),
        32 => (F::R8G8B8A8_SINT, 4, true, true),
        33 | 36 => (F::R16G16_UINT, 4, true, false),
        34 => (F::R16G16_SFLOAT, 4, false, false),
        35 => (F::R16G16_UNORM, 4, false, false),
        37 => (F::R16G16_SNORM, 4, false, false),
        38 => (F::R16G16_SINT, 4, true, true),
        39 | 42 => (F::R32_UINT, 4, true, false),
        40 | 41 => (F::R32_SFLOAT, 4, false, false),
        43 => (F::R32_SINT, 4, true, true),
        48 | 50 => (F::R8G8_UINT, 2, true, false),
        49 => (F::R8G8_UNORM, 2, false, false),
        51 => (F::R8G8_SNORM, 2, false, false),
        52 => (F::R8G8_SINT, 2, true, true),
        53 | 57 => (F::R16_UINT, 2, true, false),
        54 => (F::R16_SFLOAT, 2, false, false),
        55 | 56 => (F::R16_UNORM, 2, false, false),
        58 => (F::R16_SNORM, 2, false, false),
        59 => (F::R16_SINT, 2, true, true),
        60 | 62 => (F::R8_UINT, 1, true, false),
        61 => (F::R8_UNORM, 1, false, false),
        63 => (F::R8_SNORM, 1, false, false),
        64 => (F::R8_SINT, 1, true, true),
        87 | 88 | 91 => (F::B8G8R8A8_UNORM, 4, false, false),
        _ => return None,
    };
    Some(BufferFormat { vk, bytes, integer, signed })
}

/// How a buffer view is read: by raw dwords, as structures of `stride` bytes, or typed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Raw,
    Structured(u32),
    Typed(BufferFormat),
}

impl Access {
    /// The access of a buffer view of format `format` and range `r`; `None` for a typed view of a
    /// format no texel buffer takes.
    pub fn of(format: u32, r: &BufferRange) -> Option<Access> {
        if r.raw || format == DXGI_R32_TYPELESS {
            Some(Access::Raw)
        } else if format == 0 && r.stride != 0 {
            Some(Access::Structured(r.stride))
        } else {
            buffer_format(format).map(Access::Typed)
        }
    }

    /// Bytes per element.
    pub fn element(&self) -> u64 {
        match *self {
            Access::Raw => 4,
            Access::Structured(s) => u64::from(s),
            Access::Typed(f) => u64::from(f.bytes),
        }
    }

    /// The stride table's word: 1 for raw, the stride for structured, bytes and integer flags
    /// for typed (the translator's `SLOT_STRIDES` dword).
    pub fn stride_word(&self, format: u32) -> u32 {
        match *self {
            Access::Raw => 1,
            Access::Structured(s) => s,
            Access::Typed(f) => f.bytes | integer_bits(format),
        }
    }
}

/// What a texture SRV's `ResourceMinLODClamp` makes of its levels (the rule of the old renderer,
/// vkback `slotwrite.rs`, itself vkd3d-proton's `vkd3d_setup_texture_view`). A streaming title
/// clamps sampling above the levels it has not loaded yet: their memory holds other bytes, so a
/// view that ignores the clamp samples them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MinLod {
    /// The view's levels, and the minimum LOD it samples at (image levels; `None`: no clamp).
    Levels { first: u32, count: u32, min_lod: Option<f32> },
    /// The clamp lies past the view's last level: the null view.
    Null,
}

/// The clamp `clamp_bits` (the description's float, title levels) applied to a view of image
/// levels `[first, first + count)` of an image whose level 0 is the title's level `base`. With
/// `min_lod_ext` (VK_EXT_image_view_min_lod) a clamp above the first level becomes the view's
/// `minLod`, in 1/256 steps; without it the first level rounds down to the clamp.
pub fn min_lod(clamp_bits: u32, base: u32, first: u32, count: u32, min_lod_ext: bool) -> MinLod {
    let raw = f32::from_bits(clamp_bits);
    let clamp = if raw.is_finite() && raw > 0.0 { (raw - base as f32).max(0.0) } else { 0.0 };
    let unchanged = MinLod::Levels { first, count, min_lod: None };
    if clamp <= 0.0 || count == 0 {
        return unchanged;
    }
    let fixed = |v: f32| (v * 256.0) as i64;
    if fixed(clamp) > fixed((first + count - 1) as f32) {
        return MinLod::Null;
    }
    if clamp <= first as f32 {
        return unchanged;
    }
    if min_lod_ext {
        MinLod::Levels { first, count, min_lod: Some(fixed(clamp) as f32 / 256.0) }
    } else {
        let at = clamp as u32;
        MinLod::Levels { first: at, count: count - (at - first), min_lod: None }
    }
}

/// The format a storage (unordered) view of a texture is made in: an sRGB format in its linear
/// twin (no device stores to sRGB; the API's unordered views of sRGB textures write the encoded
/// bytes as UNORM), as the old renderer (vkback `uav.rs` `uav_key`, shaderstore `linear_of`).
pub fn storage_format(f: vk::Format) -> vk::Format {
    match f {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        vk::Format::A8B8G8R8_SRGB_PACK32 => vk::Format::A8B8G8R8_UNORM_PACK32,
        _ => f,
    }
}

/// Whether a shader view of format `dxgi` of a depth image reads its stencil plane: the stencil
/// view formats (X32_TYPELESS_G8X24_UINT 22, X24_TYPELESS_G8_UINT 47, the console's
/// X16_TYPELESS_G8_UINT 120), whatever the plane field says (vkback `viewdesc::components`).
pub fn stencil_read(dxgi: u32, depth_image: bool) -> bool {
    depth_image && matches!(dxgi, 22 | 47 | 120)
}

/// A `Shader4ComponentMapping` (3 bits per component: 0-3 source R, G, B, A; 4 zero; 5 one) made
/// for a stencil view: the API reads the stencil in the green channel, a Vulkan stencil view in
/// red; the other channels read zero (vkback `viewdesc::components`).
pub fn stencil_mapping(mapping: u32) -> u32 {
    // What each of the API's source channels reads in the Vulkan view.
    const SOURCE: [u32; 4] = [4, 0, 4, 4];
    let mut out = mapping & !0xfff;
    for i in 0..4 {
        let c = mapping >> (3 * i) & 7;
        out |= if c < 4 { SOURCE[c as usize] } else { c } << (3 * i);
    }
    out
}

/// Buffer views whose range runs past their resource's bytes (placed descriptions and resource
/// objects alike): read through the title window as the console reads them (counted).
pub static PAST_RESOURCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A buffer view's bytes: (offset from the resource's start, length). The console's buffer
/// descriptor bounds an indexed access by its record count, which the runtime takes from the
/// view's `NumElements` (the element size from the format, the stride or raw dwords); the
/// resource's width does not bound it. A view of placed memory names a resource description,
/// not an object, and the title sizes some smaller than the view reads (the skinning remap table:
/// width 0xf38, 1948 dwords, entries read up to 1783 and beyond 974). The length is therefore the
/// view's own; past the resource it reads the title memory there (through the window), counted.
pub fn buffer_span(r: &BufferRange, access: &Access, resource_bytes: u64) -> (u64, u64) {
    let element = access.element();
    let off = r.first.saturating_mul(element);
    let len = r.count.saturating_mul(element);
    if off.saturating_add(len) > resource_bytes {
        PAST_RESOURCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    (off, len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srv_and_uav_buffer_unions_sit_where_the_api_puts_them() {
        // SRV: format, dimension, mapping, padding, then first (u64), count, stride, flags.
        let srv = [0, DIM_BUFFER, 0x1688, 0, 10, 0, 100, 16, 0, 0];
        assert_eq!(buffer(true, &srv), BufferRange { first: 10, count: 100, stride: 16, raw: false, strided_typed: false });
        // UAV: format, dimension, then first (u64), count, stride, counter offset (u64), flags.
        let uav = [39, DIM_BUFFER, 4, 0, 64, 0, 0, 0, FLAG_RAW, 0];
        assert_eq!(buffer(false, &uav), BufferRange { first: 4, count: 64, stride: 0, raw: true, strided_typed: false });
    }

    #[test]
    fn access_and_stride_words() {
        let r = BufferRange { first: 0, count: 1, stride: 0, raw: false, strided_typed: false };
        assert_eq!(Access::of(DXGI_R32_TYPELESS, &r), Some(Access::Raw));
        assert_eq!(Access::of(0, &BufferRange { stride: 48, ..r }).map(|a| a.stride_word(0)), Some(48));
        let t = Access::of(42, &r).unwrap();
        assert_eq!(t.element(), 4);
        assert_eq!(t.stride_word(42), 4 | vkshader::emit::VIEW_INTEGER);
        assert_eq!(Access::of(9999, &r), None);
    }

    /// The clamp as the old renderer applied it: nothing at or below the first level, the null
    /// view past the last, `minLod` between (or the first level rounded down without the
    /// extension); title levels made image levels by the image's base.
    #[test]
    fn min_lod_clamp_follows_the_old_renderer() {
        let c = |v: f32| v.to_bits();
        let lv = |first, count, min_lod| MinLod::Levels { first, count, min_lod };
        assert_eq!(min_lod(0, 0, 0, 10, true), lv(0, 10, None));
        assert_eq!(min_lod(c(f32::NAN), 0, 0, 10, true), lv(0, 10, None));
        assert_eq!(min_lod(c(-1.0), 0, 0, 10, true), lv(0, 10, None));
        assert_eq!(min_lod(c(2.0), 0, 3, 4, true), lv(3, 4, None), "below the first level");
        assert_eq!(min_lod(c(3.5), 0, 0, 10, true), lv(0, 10, Some(3.5)));
        assert_eq!(min_lod(c(3.5), 0, 0, 10, false), lv(3, 7, None));
        assert_eq!(min_lod(c(9.0), 0, 0, 10, true), lv(0, 10, Some(9.0)), "at the last level");
        assert_eq!(min_lod(c(9.5), 0, 0, 10, true), MinLod::Null, "past the last level");
        // An image held from title level 4: a clamp of 6 is image level 2.
        assert_eq!(min_lod(c(6.0), 4, 0, 6, true), lv(0, 6, Some(2.0)));
        assert_eq!(min_lod(c(3.0), 4, 0, 6, true), lv(0, 6, None));
    }

    #[test]
    fn storage_views_of_srgb_are_linear() {
        assert_eq!(storage_format(vk::Format::R8G8B8A8_SRGB), vk::Format::R8G8B8A8_UNORM);
        assert_eq!(storage_format(vk::Format::B8G8R8A8_SRGB), vk::Format::B8G8R8A8_UNORM);
        assert_eq!(storage_format(vk::Format::R16G16B16A16_SFLOAT), vk::Format::R16G16B16A16_SFLOAT);
    }

    /// A stencil view reads the stencil plane in green, whatever its plane field; other views of
    /// a depth image and colour images are untouched.
    #[test]
    fn stencil_views_read_the_stencil_in_green() {
        assert!(stencil_read(47, true) && stencil_read(22, true) && stencil_read(120, true));
        assert!(!stencil_read(47, false) && !stencil_read(41, true));
        // The default mapping (R, G, B, A = 0, 1, 2, 3 with the always-set bit 0x1000).
        let default = 0x1688;
        let m = stencil_mapping(default);
        let c = |i: u32| m >> (3 * i) & 7;
        assert_eq!((c(0), c(1), c(2), c(3)), (4, 0, 4, 4));
        assert_eq!(m & !0xfff, default & !0xfff);
        // A mapping that puts green in red: the stencil in red.
        let g_in_r = default & !7 | 1;
        assert_eq!(stencil_mapping(g_in_r) & 7, 0);
        // Constants stay constants.
        assert_eq!(stencil_mapping(default & !(7 << 9) | 5 << 9) >> 9 & 7, 5);
    }

    #[test]
    fn the_strided_typed_flag_is_seen() {
        let srv = [42, DIM_BUFFER, 0x1688, 0, 0, 0, 64, 16, FLAG_STRIDED_TYPED, 0];
        assert!(buffer(true, &srv).strided_typed);
        let uav = [42, DIM_BUFFER, 0, 0, 64, 16, 0, 0, FLAG_STRIDED_TYPED | FLAG_RAW, 0];
        let r = buffer(false, &uav);
        assert!(r.strided_typed && r.raw);
    }

    /// The skinning remap table of xr88 (placed record 0x5eca4640 0x8024060d): R32_TYPELESS,
    /// 1948 elements over a resource description 0xf38 bytes wide. The view holds 1948 dwords,
    /// as the console's buffer descriptor does; it used to stop at 0xf38 (974 dwords), so the
    /// element 1783 the shader reads read zero and every bone remapped to 0 (the T-pose).
    #[test]
    fn a_buffer_view_is_bounded_by_its_elements_not_its_resource() {
        let d = [39, DIM_BUFFER, 0x1688, 0, 0, 0, 0x79c, 0, 0, 0];
        let r = buffer(true, &d);
        let access = Access::of(d[0], &r).unwrap();
        assert_eq!(access, Access::Raw);
        assert_eq!(access.element(), 4, "R32_TYPELESS is a dword per element");
        let before = PAST_RESOURCE.load(std::sync::atomic::Ordering::Relaxed);
        let (off, len) = buffer_span(&r, &access, 0xf38);
        assert_eq!((off, len), (0, 1948 * 4));
        assert!(1783 * 4 + 4 <= len, "the element the shader reads is inside");
        assert!(PAST_RESOURCE.load(std::sync::atomic::Ordering::Relaxed) > before, "counted");
        // Every typed format's element size is its texel's.
        for (f, bytes) in [(2, 16), (6, 12), (10, 8), (16, 8), (24, 4), (26, 4), (28, 4), (34, 4), (41, 4), (42, 4), (49, 2), (54, 2), (56, 2), (61, 1), (62, 1), (87, 4)] {
            let r = BufferRange { first: 0, count: 1, stride: 0, raw: false, strided_typed: false };
            assert_eq!(Access::of(f, &r).map(|a| a.element()), Some(bytes), "format {f}");
        }
    }
}
