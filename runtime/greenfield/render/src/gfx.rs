//! Graphics pipelines from the title's graphics state (a D3D12 pipeline state: blend, raster,
//! depth-stencil, input layout, topology type, target formats, samples), decoded here as the API
//! defines it, and the translated stages.
//!
//! What changes per draw is dynamic state, never another pipeline: viewports and scissors (with
//! count), stencil reference, blend constants, depth bounds, primitive topology and restart, and
//! the vertex buffers' strides.

use ash::vk;
use frame::gfx::{GraphicsState, RtBlend};

use crate::front::PipelineEntry;
use crate::pipelines::{Pipelines, Translation};
use crate::push::{PushProgram, StageInterface};

pub fn blend_factor(f: u32) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match f {
        1 => B::ZERO,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        // The blend factor's alpha, for colour and alpha alike (the API's ALPHA_FACTOR).
        20 => B::CONSTANT_ALPHA,
        21 => B::ONE_MINUS_CONSTANT_ALPHA,
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        _ => B::ONE,
    }
}

/// An alpha factor: the colour factors that stand for alpha read alpha.
fn alpha_factor(f: u32) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match blend_factor(f) {
        B::SRC_COLOR => B::SRC_ALPHA,
        B::ONE_MINUS_SRC_COLOR => B::ONE_MINUS_SRC_ALPHA,
        B::DST_COLOR => B::DST_ALPHA,
        B::ONE_MINUS_DST_COLOR => B::ONE_MINUS_DST_ALPHA,
        B::SRC1_COLOR => B::SRC1_ALPHA,
        B::ONE_MINUS_SRC1_COLOR => B::ONE_MINUS_SRC1_ALPHA,
        B::CONSTANT_COLOR => B::CONSTANT_ALPHA,
        B::ONE_MINUS_CONSTANT_COLOR => B::ONE_MINUS_CONSTANT_ALPHA,
        x => x,
    }
}

pub fn blend_op(o: u32) -> vk::BlendOp {
    match o {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

pub fn logic_op(o: u32) -> vk::LogicOp {
    use vk::LogicOp as L;
    match o {
        0 => L::CLEAR,
        1 => L::SET,
        3 => L::COPY_INVERTED,
        4 => L::NO_OP,
        5 => L::INVERT,
        6 => L::AND,
        7 => L::NAND,
        8 => L::OR,
        9 => L::NOR,
        10 => L::XOR,
        11 => L::EQUIVALENT,
        12 => L::AND_REVERSE,
        13 => L::AND_INVERTED,
        14 => L::OR_REVERSE,
        15 => L::OR_INVERTED,
        _ => L::COPY,
    }
}

pub fn compare(c: u32) -> vk::CompareOp {
    use vk::CompareOp as C;
    match c {
        1 => C::NEVER,
        2 => C::LESS,
        3 => C::EQUAL,
        4 => C::LESS_OR_EQUAL,
        5 => C::GREATER,
        6 => C::NOT_EQUAL,
        7 => C::GREATER_OR_EQUAL,
        _ => C::ALWAYS,
    }
}

pub fn stencil_op(o: u32) -> vk::StencilOp {
    use vk::StencilOp as S;
    match o {
        2 => S::ZERO,
        3 => S::REPLACE,
        4 => S::INCREMENT_AND_CLAMP,
        5 => S::DECREMENT_AND_CLAMP,
        6 => S::INVERT,
        7 => S::INCREMENT_AND_WRAP,
        8 => S::DECREMENT_AND_WRAP,
        _ => S::KEEP,
    }
}

/// The topology a pipeline is made with for its `D3D12_PRIMITIVE_TOPOLOGY_TYPE` (the draw's own
/// topology of that class is set dynamically).
pub fn topology_class(t: u32) -> vk::PrimitiveTopology {
    match t {
        1 => vk::PrimitiveTopology::POINT_LIST,
        2 => vk::PrimitiveTopology::LINE_LIST,
        4 => vk::PrimitiveTopology::PATCH_LIST,
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

/// D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE.
const RECTS: usize = 16;

/// The Vulkan viewports and scissors of the title's `vps` and `scs` over a render area `ext`:
/// negative heights (the translated shaders write the D3D clip space), each scissor clamped to its
/// viewport and the render area (out of spec in Vulkan otherwise). Missing ones are the area.
pub fn rects(vps: &[frame::d3d::Viewport], scs: &[frame::d3d::Rect], ext: vk::Extent2D) -> ([vk::Viewport; RECTS], [vk::Rect2D; RECTS], usize) {
    use frame::d3d::{Rect, Viewport};
    let n = vps.len().clamp(1, RECTS);
    let full_vp = Viewport { x: 0.0, y: 0.0, w: ext.width as f32, h: ext.height as f32, min_depth: 0.0, max_depth: 1.0 };
    let full_sc = Rect { left: 0, top: 0, right: ext.width as i32, bottom: ext.height as i32 };
    let mut out_vp = [vk::Viewport::default(); RECTS];
    let mut out_sc = [vk::Rect2D::default(); RECTS];
    for i in 0..n {
        let vp = vps.get(i).copied().unwrap_or(full_vp);
        let sc = scs.get(i).copied().unwrap_or(full_sc);
        // A viewport without width draws nothing (its scissor below is empty); Vulkan wants a
        // positive width all the same (VUID-VkViewport-width-01770).
        let width = if vp.w > 0.0 { vp.w } else { 1.0 };
        out_vp[i] = vk::Viewport { x: vp.x, y: vp.y + vp.h, width, height: -vp.h, min_depth: vp.min_depth, max_depth: vp.max_depth };
        let tl_x = sc.left.max(vp.x.max(0.0) as i32);
        let tl_y = sc.top.max(vp.y.min(vp.y + vp.h).max(0.0) as i32);
        let br_x = (ext.width as i32).min((vp.x + vp.w).max(0.0) as i32).max(tl_x);
        let br_y = (ext.height as i32).min(vp.y.max(vp.y + vp.h).max(0.0) as i32).max(tl_y);
        // The scissor's own right and bottom edges, kept inside the viewport and the area (its
        // width from a left edge that was moved in would reach past its right edge).
        let (r, b) = (sc.right.min(br_x).max(tl_x), sc.bottom.min(br_y).max(tl_y));
        out_sc[i] = vk::Rect2D { offset: vk::Offset2D { x: tl_x, y: tl_y }, extent: vk::Extent2D { width: (r - tl_x) as u32, height: (b - tl_y) as u32 } };
    }
    (out_vp, out_sc, n)
}

/// A draw's `D3D_PRIMITIVE_TOPOLOGY`.
pub fn topology(t: u32) -> Option<vk::PrimitiveTopology> {
    use vk::PrimitiveTopology as P;
    Some(match t {
        1 => P::POINT_LIST,
        2 => P::LINE_LIST,
        3 => P::LINE_STRIP,
        4 => P::TRIANGLE_LIST,
        5 => P::TRIANGLE_STRIP,
        // The console's triangle fan (an extension of the API's list; the hardware draws it).
        6 => P::TRIANGLE_FAN,
        // The console's rectangle list: three vertices a rectangle, completed by the pipeline's
        // geometry stage (`rect-gs`); without it each rectangle draws as its first triangle.
        17 => P::TRIANGLE_LIST,
        10 => P::LINE_LIST_WITH_ADJACENCY,
        11 => P::LINE_STRIP_WITH_ADJACENCY,
        12 => P::TRIANGLE_LIST_WITH_ADJACENCY,
        13 => P::TRIANGLE_STRIP_WITH_ADJACENCY,
        33..=64 => P::PATCH_LIST,
        _ => return None,
    })
}

/// Whether `f` is an integer colour format: no blending into it (the API blends only into
/// normalised and float targets and ignores the blend state of an integer one; Vulkan forbids
/// enabling it where the format cannot blend, VUID-VkGraphicsPipelineCreateInfo-renderPass-06062).
pub fn integer_format(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        f,
        F::R8_UINT | F::R8_SINT | F::R8G8_UINT | F::R8G8_SINT | F::R8G8B8_UINT | F::R8G8B8_SINT | F::B8G8R8_UINT | F::B8G8R8_SINT
            | F::R8G8B8A8_UINT | F::R8G8B8A8_SINT | F::B8G8R8A8_UINT | F::B8G8R8A8_SINT | F::A8B8G8R8_UINT_PACK32 | F::A8B8G8R8_SINT_PACK32
            | F::A2R10G10B10_UINT_PACK32 | F::A2R10G10B10_SINT_PACK32 | F::A2B10G10R10_UINT_PACK32 | F::A2B10G10R10_SINT_PACK32
            | F::R16_UINT | F::R16_SINT | F::R16G16_UINT | F::R16G16_SINT | F::R16G16B16_UINT | F::R16G16B16_SINT | F::R16G16B16A16_UINT | F::R16G16B16A16_SINT
            | F::R32_UINT | F::R32_SINT | F::R32G32_UINT | F::R32G32_SINT | F::R32G32B32_UINT | F::R32G32B32_SINT | F::R32G32B32A32_UINT | F::R32G32B32A32_SINT
            | F::R64_UINT | F::R64_SINT | F::R64G64_UINT | F::R64G64_SINT | F::R64G64B64_UINT | F::R64G64B64_SINT | F::R64G64B64A64_UINT | F::R64G64B64A64_SINT
    )
}

fn attachment(b: &RtBlend, format: vk::Format) -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::Bool32::from(b.blend_enable && !integer_format(format)),
        src_color_blend_factor: blend_factor(b.src),
        dst_color_blend_factor: blend_factor(b.dst),
        color_blend_op: blend_op(b.op),
        src_alpha_blend_factor: alpha_factor(b.src_alpha),
        dst_alpha_blend_factor: alpha_factor(b.dst_alpha),
        alpha_blend_op: blend_op(b.op_alpha),
        color_write_mask: vk::ColorComponentFlags::from_raw(u32::from(b.write_mask) & 0xf),
    }
}

/// A colour target format for the pipeline (the title's typeless formats as their default type).
fn target_format(dxgi: u32) -> vk::Format {
    // An alpha-only target is the device's alpha-only format where images are made in it.
    if dxgi == 65 && crate::images::alpha8_decided() {
        return vk::Format::A8_UNORM_KHR;
    }
    frame::vkformat::vk_format(dxgi).filter(|m| m.vk != 0).map_or(vk::Format::UNDEFINED, |m| vk::Format::from_raw(m.vk as i32))
}

/// The state set per draw. A mesh pipeline has no vertex input or input assembly: Vulkan forbids
/// it the topology, primitive restart and binding strides as dynamic state (VUID 07065, 07066).
/// They are then undefined for the vertex pipeline bound after it, which sets them again
/// (front.rs `ready_to_draw`).
pub fn dynamic_states(mesh: bool) -> &'static [vk::DynamicState] {
    const VERTEX: [vk::DynamicState; 10] = [
        vk::DynamicState::VIEWPORT_WITH_COUNT,
        vk::DynamicState::SCISSOR_WITH_COUNT,
        vk::DynamicState::STENCIL_REFERENCE,
        vk::DynamicState::BLEND_CONSTANTS,
        vk::DynamicState::DEPTH_BOUNDS,
        // The bound depth-stencil view's read-only planes turn writes off (front.rs `draw_writes`).
        vk::DynamicState::DEPTH_WRITE_ENABLE,
        vk::DynamicState::STENCIL_WRITE_MASK,
        vk::DynamicState::PRIMITIVE_TOPOLOGY,
        vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
        vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
    ];
    if mesh { &VERTEX[..7] } else { &VERTEX }
}

/// The rules that turn a recorded state into a Vulkan pipeline, by number: raised when one changes
/// what is made (a format, a fixed state), so that the pipeline cache's warm runs again and makes
/// what changed; the rest it finds in the cache.
/// 2: the console's 16-bit depth with stencil is 16-bit (images.rs `depth_format`).
/// 3: mesh pipelines without vertex dynamic state.
/// 4: no blending into integer targets.
/// 6: depth writes and the stencil write mask dynamic (read-only depth-stencil views).
/// 5: depth clamped to the viewport's range with clipping apart, conservative rasterization,
///    dual-source blending (target 0's second source, the other attachments unwritten).
pub const STATE_RULES: u32 = 6;

/// The device's rasterizer extensions the pipelines use, decided once per process
/// ([`raster_native`]) before any pipeline is made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Raster {
    /// VK_EXT_depth_clip_enable: depth clipping apart from depth clamping.
    pub depth_clip: bool,
    /// VK_EXT_conservative_rasterization.
    pub conservative: bool,
    /// The extensions the device was made with, of those translations need
    /// (`translation::need` bits).
    pub extensions: u8,
}

static RASTER: std::sync::OnceLock<Raster> = std::sync::OnceLock::new();

/// Decides (once) and tells the device's rasterizer extensions.
pub fn raster_native(g: &crate::gpu::Gpu) -> Raster {
    *RASTER.get_or_init(|| Raster { depth_clip: g.mem.has_depth_clip_enable(), conservative: g.mem.has_conservative(), extensions: crate::translation::EXTENSIONS.iter().filter(|(_, n)| umem::extension_enabled(n)).fold(0, |m, (b, _)| m | b) })
}

/// The decision of [`raster_native`] where no device is at hand (neither extension until it was
/// made: pipelines stay valid on any device).
pub fn raster_decided() -> Raster {
    RASTER.get().copied().unwrap_or_default()
}

/// Depth clamp and depth clip of a pipeline. The API always clamps a fragment's depth to the
/// viewport's range and clips against the near and far planes only with DepthClipEnable; Vulkan
/// clamps only with depthClampEnable, which also turns clipping off unless
/// VK_EXT_depth_clip_enable sets it apart. Without that extension a pipeline that clips cannot
/// clamp (the clamp only matters for depths the clip would have removed or a shader's own depth).
pub fn depth_clamp_clip(clip: bool, r: Raster) -> (bool, Option<bool>) {
    if r.depth_clip { (true, Some(clip)) } else { (!clip, None) }
}

/// Whether the pipeline rasterizes conservatively (D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON),
/// `Err` where the device cannot: a state the title asked for and the host cannot give is an
/// error (rule 32), not a pipeline drawn without it.
pub fn conservative(mode: u32, r: Raster) -> Result<bool, String> {
    match (mode, r.conservative) {
        (0, _) => Ok(false),
        (1, true) => Ok(true),
        (1, false) => Err("conservative rasterization without VK_EXT_conservative_rasterization".into()),
        (m, _) => Err(format!("conservative rasterization mode {m} outside the API's 0..1")),
    }
}

/// Whether the device was made with every extension the stages' modules need
/// (`Translation::needs`), `Err` naming the first missing one. A module needing an extension the
/// device lacks is invalid (VUID-VkShaderModuleCreateInfo-pCode-08740/08742,
/// VUID-RuntimeSpirv-meshAndTaskShaderDerivatives-10153): refused (rule 32), never made.
pub fn extensions_enabled(stages: &[&Translation], r: Raster) -> Result<(), String> {
    for t in stages {
        if let Some((_, name)) = crate::translation::EXTENSIONS.iter().find(|(b, _)| t.needs & b != 0 && r.extensions & b == 0) {
            return Err(format!("a {:?} program needing {name:?}, which the device was not made with", t.stage));
        }
    }
    Ok(())
}

/// The colour blend attachments of `g` for `colors`: per target its blend (integer targets never
/// blend); with dual-source blending on target 0 the other targets take no writes, as the API's
/// dual-source rule writes target 0 only.
pub fn blend_attachments(g: &GraphicsState, colors: &[vk::Format]) -> Vec<vk::PipelineColorBlendAttachmentState> {
    let dual = crate::dualsrc::is_dual_source(&g.blend[0]);
    (0..colors.len())
        .map(|i| {
            if dual && i > 0 {
                return vk::PipelineColorBlendAttachmentState::default();
            }
            attachment(&g.blend[if g.independent_blend { i } else { 0 }], colors[i])
        })
        .collect()
}

/// The vertex input of `g` against the vertex shader's input signature: bindings (strides set
/// per draw), attributes, and the slots read. Elements the shader does not read are left out.
pub fn vertex_input(g: &GraphicsState, sig: &[(String, u32, u32, u32)]) -> (Vec<vk::VertexInputBindingDescription>, Vec<vk::VertexInputAttributeDescription>, u16, u32) {
    let (mut binds, mut attrs, mut slots, mut refused) = (Vec::new(), Vec::new(), 0u16, 0u32);
    let mut next = [0u32; 16];
    for e in &g.inputs {
        // Beyond 16 bindings, or an instance step rate other than 1 (none in the title's
        // states; Vulkan needs a divisor extension): refused, never read from other bytes.
        if e.slot > 15 || (e.class == 1 && e.step_rate != 1) {
            refused += 1;
            continue;
        }
        let Some(bytes) = crate::desc::buffer_format(e.format).map(|f| f.bytes) else {
            refused += 1;
            continue;
        };
        let format = target_format(e.format);
        // D3D12_APPEND_ALIGNED_ELEMENT: after the slot's previous element, aligned to 4 at most.
        let offset = if e.offset == u32::MAX { next[e.slot as usize].next_multiple_of(bytes.clamp(1, 4)) } else { e.offset };
        next[e.slot as usize] = offset + bytes;
        let Some(&(_, _, reg, _)) = sig.iter().find(|(n, i, _, sv)| n.eq_ignore_ascii_case(&e.name) && *i == e.semantic_index && *sv == 0) else { continue };
        if slots & (1 << e.slot) == 0 {
            slots |= 1 << e.slot;
            let rate = if e.class == 1 { vk::VertexInputRate::INSTANCE } else { vk::VertexInputRate::VERTEX };
            binds.push(vk::VertexInputBindingDescription { binding: e.slot, stride: 0, input_rate: rate });
        }
        attrs.push(vk::VertexInputAttributeDescription { location: reg, binding: e.slot, format, offset });
    }
    (binds, attrs, slots, refused)
}

impl Pipelines {
    /// A graphics pipeline from its stages (vertex or mesh/task, pixel, ...) and the title's state.
    pub fn graphics(&mut self, dev: &ash::Device, stages: &[&Translation], g: &GraphicsState) -> Result<PipelineEntry, String> {
        let layout = self.layout_for(dev, stages)?;
        build_graphics(dev, self.caches[0], layout, stages, g)
    }

    /// The pipeline layout of `stages` (made once per distinct set of static samplers): one set 2
    /// for all stages, the first stage that declares static samplers gives them (the translator
    /// gives every stage of a pipeline the same root signature's samplers).
    pub fn layout_for(&mut self, dev: &ash::Device, stages: &[&Translation]) -> Result<vk::PipelineLayout, String> {
        let statics = stages.iter().find(|t| t.static_samplers.iter().any(Option::is_some)).map_or([None; crate::pipelines::STATIC_SAMPLERS], |t| t.static_samplers);
        self.layout(dev, &statics)
    }

}

/// A graphics pipeline built with `layout` (any thread; `Pipelines::layout_for` made the layout).
pub fn build_graphics(dev: &ash::Device, cache: vk::PipelineCache, layout: vk::PipelineLayout, stages: &[&Translation], g: &GraphicsState) -> Result<PipelineEntry, String> {
    {
        let ifaces: Vec<StageInterface<'_>> = stages.iter().map(|t| StageInterface { push_base: t.push_base, roots: &t.roots, user_words: &t.user_words, user_dwords: t.user_dwords }).collect();
        let push = PushProgram::compile(&ifaces)?;
        let vs = stages.iter().find(|t| t.stage == vk::ShaderStageFlags::VERTEX);
        let (binds, attrs, vertex_slots, refused) = vs.map_or((Vec::new(), Vec::new(), 0, 0), |v| vertex_input(g, &v.inputs));
        if refused > 0 {
            return Err(format!("{refused} vertex input elements the host cannot fetch (slot past 15, unknown format or instance step rate)"));
        }
        // The console's stencil operations past the API's eight (ONE, REPLACE_OP, AND, OR, XOR,
        // NAND, NOR, XNOR: 9 to 16) have no Vulkan operation.
        if g.stencil_enable && g.stencil_faces.iter().any(|f| f[..3].iter().any(|&o| !(1..=8).contains(&o))) {
            return Err(format!("stencil operations outside the API's 1..8: {:?}", g.stencil_faces));
        }

        let count = (g.rt_count as usize).min(8);
        let colors: Vec<vk::Format> = (0..count).map(|i| target_format(g.rt_formats[i])).collect();
        let blends = blend_attachments(g, &colors);
        let raster = raster_decided();
        let (clamp, clip) = depth_clamp_clip(g.depth_clip, raster);
        let conservative = conservative(g.conservative, raster)?;
        extensions_enabled(stages, raster)?;
        // Dual-source blending: the pixel stage's second target becomes source 1 in this
        // pipeline's copy of its module (dualsrc.rs).
        let dual = crate::dualsrc::is_dual_source(&g.blend[0]);
        let mut codes: Vec<std::borrow::Cow<'_, [u32]>> = Vec::with_capacity(stages.len());
        for t in stages {
            let moved = if dual && t.stage == vk::ShaderStageFlags::FRAGMENT { crate::dualsrc::apply(&t.spirv)? } else { None };
            codes.push(moved.map_or(std::borrow::Cow::Borrowed(&t.spirv[..]), std::borrow::Cow::Owned));
        }
        // The same depth format the depth image was made with (images.rs).
        let depth_format = if g.depth_format == 0 { vk::Format::UNDEFINED } else { crate::images::depth_format(g.depth_format).unwrap_or_else(|| target_format(g.depth_format)) };
        let stencil_format = match depth_format {
            vk::Format::D16_UNORM_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT | vk::Format::S8_UINT => depth_format,
            _ => vk::Format::UNDEFINED,
        };
        let logic = g.blend[0].logic_enable;
        let samples = vk::SampleCountFlags::from_raw(g.samples.max(1));
        let sample_mask = [g.sample_mask];
        let face = |f: &[u32; 4]| vk::StencilOpState {
            fail_op: stencil_op(f[0]),
            depth_fail_op: stencil_op(f[1]),
            pass_op: stencil_op(f[2]),
            compare_op: compare(f[3]),
            compare_mask: u32::from(g.stencil_read_mask),
            write_mask: u32::from(g.stencil_write_mask),
            reference: 0,
        };
        let mesh = stages.iter().any(|t| t.stage == vk::ShaderStageFlags::MESH_EXT);
        let dynamic = dynamic_states(mesh);
        // SAFETY: object creation on a live device; every create info lives across the call and
        // the modules go once the pipeline is made.
        unsafe {
            let mut modules = Vec::with_capacity(stages.len());
            for code in &codes {
                match dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None) {
                    Ok(m) => modules.push(m),
                    Err(e) => {
                        modules.iter().for_each(|&m| dev.destroy_shader_module(m, None));
                        return Err(format!("shader module: {e}"));
                    }
                }
            }
            let mut sizes: Vec<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>> =
                stages.iter().map(|t| vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(t.wave.unwrap_or(0))).collect();
            let mut sci = Vec::with_capacity(stages.len());
            for ((t, &m), sz) in stages.iter().zip(&modules).zip(sizes.iter_mut()) {
                let mut ci = vk::PipelineShaderStageCreateInfo::default().stage(t.stage).module(m).name(c"main");
                if t.wave.is_some() {
                    ci = ci.push_next(sz);
                }
                sci.push(ci);
            }
            let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&binds).vertex_attribute_descriptions(&attrs);
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology_class(g.topology));
            let vp = vk::PipelineViewportStateCreateInfo::default();
            let mut clip_ci = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default().depth_clip_enable(clip.unwrap_or(false));
            let mut cons_ci = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default().conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE);
            let mut rs = vk::PipelineRasterizationStateCreateInfo::default()
                .depth_clamp_enable(clamp)
                .polygon_mode(if g.fill_mode == 2 { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
                .cull_mode(match g.cull_mode {
                    2 => vk::CullModeFlags::FRONT,
                    3 => vk::CullModeFlags::BACK,
                    _ => vk::CullModeFlags::NONE,
                })
                .front_face(if g.front_ccw { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE })
                .depth_bias_enable(g.depth_bias != 0 || g.slope_scaled_bias != 0.0)
                .depth_bias_constant_factor(g.depth_bias as f32)
                .depth_bias_clamp(g.depth_bias_clamp)
                .depth_bias_slope_factor(g.slope_scaled_bias)
                .line_width(1.0);
            if clip.is_some() {
                rs = rs.push_next(&mut clip_ci);
            }
            if conservative {
                rs = rs.push_next(&mut cons_ci);
            }
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples).sample_mask(&sample_mask).alpha_to_coverage_enable(g.alpha_to_coverage);
            let ds = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(g.depth_enable)
                .depth_write_enable(g.depth_enable && g.depth_write_mask != 0)
                .depth_compare_op(compare(g.depth_func))
                .depth_bounds_test_enable(g.depth_bounds)
                .stencil_test_enable(g.stencil_enable)
                .front(face(&g.stencil_faces[0]))
                .back(face(&g.stencil_faces[1]))
                .min_depth_bounds(0.0)
                .max_depth_bounds(1.0);
            let cb = vk::PipelineColorBlendStateCreateInfo::default().logic_op_enable(logic).logic_op(logic_op(g.blend[0].logic_op)).attachments(&blends);
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic);
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&colors).depth_attachment_format(depth_format).stencil_attachment_format(stencil_format);
            let mut ci = vk::GraphicsPipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .stages(&sci)
                .viewport_state(&vp)
                .rasterization_state(&rs)
                .multisample_state(&ms)
                .depth_stencil_state(&ds)
                .color_blend_state(&cb)
                .dynamic_state(&dy)
                .layout(layout)
                .push_next(&mut rendering);
            let mut fb = vk::PipelineCreationFeedback::default();
            let mut fbi = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut fb);
            ci = ci.push_next(&mut fbi);
            if !mesh {
                ci = ci.vertex_input_state(&vi).input_assembly_state(&ia);
            }
            let r = dev.create_graphics_pipelines(cache, &[ci], None);
            let cached = fb.flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
            modules.iter().for_each(|&m| dev.destroy_shader_module(m, None));
            let pipeline = r.map_err(|(_, e)| format!("graphics pipeline: {e}"))?[0];
            let stage_flags = stages.iter().fold(vk::ShaderStageFlags::empty(), |a, t| a | t.stage);
            let depth_write = g.depth_enable && g.depth_write_mask != 0;
            let stencil_write = if g.stencil_enable { g.stencil_write_mask } else { 0 };
            Ok(PipelineEntry { pipeline, layout, point: vk::PipelineBindPoint::GRAPHICS, push, threads: [1, 1, 1], vertex_slots, restart: g.strip_cut != 0, stages: stage_flags, cached, depth_write, stencil_write })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::gfx::InputElement;

    /// A scissor keeps its own right and bottom edges when its left or top edge lies outside the
    /// viewport (the rectangle is cut, not moved).
    #[test]
    fn a_scissor_cut_by_its_viewport_keeps_its_far_edges() {
        use frame::d3d::{Rect, Viewport};
        let ext = vk::Extent2D { width: 1920, height: 1080 };
        let vp = Viewport { x: 100.0, y: 50.0, w: 800.0, h: 600.0, min_depth: 0.0, max_depth: 1.0 };
        // Left and top edges before the viewport's: the rectangle ends at its own right and bottom.
        let (_, sc, n) = rects(&[vp], &[Rect { left: -20, top: 0, right: 300, bottom: 200 }], ext);
        assert_eq!(n, 1);
        assert_eq!(sc[0], vk::Rect2D { offset: vk::Offset2D { x: 100, y: 50 }, extent: vk::Extent2D { width: 200, height: 150 } });
        // Inside the viewport: unchanged.
        let (_, sc, _) = rects(&[vp], &[Rect { left: 200, top: 100, right: 300, bottom: 200 }], ext);
        assert_eq!(sc[0], vk::Rect2D { offset: vk::Offset2D { x: 200, y: 100 }, extent: vk::Extent2D { width: 100, height: 100 } });
        // Past the viewport's far edges: cut there. Wholly outside: empty.
        let (_, sc, _) = rects(&[vp], &[Rect { left: 800, top: 600, right: 5000, bottom: 5000 }], ext);
        assert_eq!(sc[0], vk::Rect2D { offset: vk::Offset2D { x: 800, y: 600 }, extent: vk::Extent2D { width: 100, height: 50 } });
        let (_, sc, _) = rects(&[vp], &[Rect { left: 0, top: 0, right: 50, bottom: 20 }], ext);
        assert_eq!(sc[0].extent, vk::Extent2D { width: 0, height: 0 });
    }

    /// The API ignores the blend state of an integer target; Vulkan forbids blending into a
    /// format that cannot blend (VUID-VkGraphicsPipelineCreateInfo-renderPass-06062).
    #[test]
    fn no_blending_into_an_integer_target() {
        let b = RtBlend { blend_enable: true, logic_enable: false, src: 5, dst: 6, op: 1, src_alpha: 2, dst_alpha: 1, op_alpha: 1, logic_op: 4, write_mask: 15 };
        assert_eq!(attachment(&b, vk::Format::R16G16B16A16_SFLOAT).blend_enable, vk::TRUE);
        assert_eq!(attachment(&b, vk::Format::R8G8B8A8_UNORM).blend_enable, vk::TRUE);
        for f in [vk::Format::R32_UINT, vk::Format::R8G8B8A8_UINT, vk::Format::R16G16_SINT, vk::Format::A2B10G10R10_UINT_PACK32] {
            assert_eq!(attachment(&b, f).blend_enable, vk::FALSE, "{f:?}");
        }
        // Every integer format of the title's table is one.
        for dxgi in [3u32, 4, 7, 8, 12, 14, 17, 18, 25, 30, 32, 36, 38, 42, 43, 50, 52, 57, 59, 62, 64] {
            let f = target_format(dxgi);
            assert!(integer_format(f), "dxgi {dxgi}: {f:?}");
        }
    }

    /// A viewport of no width (the API takes it and draws nothing) is given a positive width
    /// (VUID-VkViewport-width-01770) and an empty scissor: still nothing drawn.
    #[test]
    fn a_viewport_without_width_draws_nothing_and_is_valid() {
        use frame::d3d::Viewport;
        let ext = vk::Extent2D { width: 1920, height: 1080 };
        let vp = Viewport { x: 100.0, y: 50.0, w: 0.0, h: 600.0, min_depth: 0.0, max_depth: 1.0 };
        let (v, sc, n) = rects(&[vp], &[], ext);
        assert_eq!(n, 1);
        assert!(v[0].width > 0.0);
        assert_eq!(sc[0].extent.width, 0);
    }

    /// The API clamps every fragment's depth to the viewport's range and clips only with
    /// DepthClipEnable: with VK_EXT_depth_clip_enable the clamp is always on and the clip follows
    /// the state; without it a clipping pipeline cannot clamp and a non-clipping one clamps.
    #[test]
    fn depth_is_clamped_as_the_api_clamps() {
        let ext = Raster { depth_clip: true, conservative: false, extensions: 0 };
        assert_eq!(depth_clamp_clip(true, ext), (true, Some(true)));
        assert_eq!(depth_clamp_clip(false, ext), (true, Some(false)));
        let none = Raster::default();
        assert_eq!(depth_clamp_clip(true, none), (false, None));
        assert_eq!(depth_clamp_clip(false, none), (true, None));
    }

    /// ConservativeRaster ON rasterizes conservatively; a device without the extension refuses
    /// the pipeline rather than drawing it without (rule 32).
    #[test]
    fn a_module_needing_an_extension_the_device_lacks_is_refused() {
        use crate::translation::need;
        let t = |needs: u8| Translation { spirv: vec![], stage: vk::ShaderStageFlags::MESH_EXT, push_base: 0, roots: vec![], user_words: vec![], user_dwords: 0, static_samplers: [None; crate::pipelines::STATIC_SAMPLERS], threads: [128, 1, 1], wave: Some(64), inputs: vec![], needs };
        let (mesh, quads) = (t(need::MESH), t(need::MESH | need::DERIVATIVES));
        let without = Raster { extensions: need::MESH, ..Raster::default() };
        let with = Raster { extensions: need::MESH | need::DERIVATIVES, ..Raster::default() };
        assert!(extensions_enabled(&[&mesh], without).is_ok());
        let e = extensions_enabled(&[&mesh, &quads], without).unwrap_err();
        assert!(e.contains("VK_KHR_compute_shader_derivatives"), "{e}");
        assert!(extensions_enabled(&[&quads], with).is_ok());
    }

    #[test]
    fn conservative_rasterization_is_made_or_refused() {
        let ext = Raster { depth_clip: true, conservative: true, extensions: 0 };
        assert_eq!(conservative(0, ext), Ok(false));
        assert_eq!(conservative(1, ext), Ok(true));
        assert!(conservative(1, Raster { conservative: false, ..ext }).is_err());
        assert!(conservative(2, ext).is_err());
        assert_eq!(conservative(0, Raster::default()), Ok(false));
    }

    /// With a source-1 factor on target 0, only target 0 is written and blended.
    #[test]
    fn dual_source_blending_writes_target_0_only() {
        let mut g = state();
        g.rt_count = 2;
        g.blend[0] = RtBlend { blend_enable: true, logic_enable: false, src: 2, dst: 18, op: 1, src_alpha: 2, dst_alpha: 1, op_alpha: 1, logic_op: 4, write_mask: 15 };
        let colors = [vk::Format::R16G16B16A16_SFLOAT, vk::Format::R8G8B8A8_UNORM];
        let b = blend_attachments(&g, &colors);
        assert_eq!(b[0].blend_enable, vk::TRUE);
        assert_eq!(b[0].dst_color_blend_factor, vk::BlendFactor::SRC1_ALPHA);
        assert_eq!((b[1].blend_enable, b[1].color_write_mask), (vk::FALSE, vk::ColorComponentFlags::empty()));
        // Without a source-1 factor the second target keeps the shared description.
        g.blend[0].dst = 6;
        let b = blend_attachments(&g, &colors);
        assert_eq!((b[1].blend_enable, b[1].color_write_mask), (vk::TRUE, vk::ColorComponentFlags::RGBA));
    }

    /// The console's topologies the host draws as they are; the line loop and quads have no
    /// Vulkan topology and are refused (the draw is counted, not drawn as something else).
    #[test]
    fn console_topologies() {
        assert_eq!(topology(6), Some(vk::PrimitiveTopology::TRIANGLE_FAN));
        assert_eq!(topology(17), Some(vk::PrimitiveTopology::TRIANGLE_LIST));
        for t in [0, 7, 18, 19, 20, 21] {
            assert_eq!(topology(t), None, "{t}");
        }
    }

    #[test]
    fn blend_factors_and_alpha() {
        assert_eq!(blend_factor(5), vk::BlendFactor::SRC_ALPHA);
        assert_eq!(alpha_factor(3), vk::BlendFactor::SRC_ALPHA, "a colour factor in the alpha slot reads alpha");
        assert_eq!(alpha_factor(20), vk::BlendFactor::CONSTANT_ALPHA);
        // ALPHA_FACTOR in the colour slot multiplies by the blend factor's alpha, not its colour.
        assert_eq!(blend_factor(20), vk::BlendFactor::CONSTANT_ALPHA);
        assert_eq!(blend_factor(21), vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA);
        assert_eq!(blend_factor(14), vk::BlendFactor::CONSTANT_COLOR);
        assert_eq!(alpha_factor(14), vk::BlendFactor::CONSTANT_ALPHA);
        assert_eq!(blend_op(5), vk::BlendOp::MAX);
    }

    /// A title writes class numbers n / 65535 to its 16-bit depth and draws each class with an
    /// EQUAL test: the host's depth must round as the console's does.
    #[test]
    fn the_consoles_16_bit_depth_stays_16_bit() {
        for dxgi in 118..=120 {
            assert_eq!(crate::images::depth_format(dxgi), Some(vk::Format::D16_UNORM_S8_UINT));
        }
        for n in [1u32, 2, 127, 65535] {
            let written = n as f32 / 65535.0;
            let drawn = n as f32 * 1.525_902_2e-5;
            let stored = |z: f32| (z * 65535.0).round() as u16;
            assert_eq!(stored(written), stored(drawn), "{n}");
        }
    }

    fn state() -> GraphicsState {
        let b = RtBlend { blend_enable: false, logic_enable: false, src: 2, dst: 1, op: 1, src_alpha: 2, dst_alpha: 1, op_alpha: 1, logic_op: 4, write_mask: 15 };
        GraphicsState {
            alpha_to_coverage: false,
            independent_blend: false,
            blend: [b; 8],
            sample_mask: u32::MAX,
            fill_mode: 3,
            cull_mode: 3,
            front_ccw: false,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_bias: 0.0,
            depth_clip: true,
            multisample: false,
            aa_lines: false,
            forced_samples: 0,
            conservative: 0,
            depth_enable: false,
            depth_write_mask: 0,
            depth_func: 8,
            depth_bounds: false,
            stencil_enable: false,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            stencil_faces: [[1, 1, 1, 8]; 2],
            inputs: vec![],
            strip_cut: 0,
            topology: 3,
            rt_formats: [0; 8],
            rt_count: 0,
            depth_format: 0,
            host_rt_formats: [0; 8],
            host_depth_format: 0,
            samples: 1,
            sample_quality: 0,
        }
    }

    /// Every vertex format of the title's input layouts (the store's recorded states: 2, 6, 10,
    /// 16, 17, 24, 28, 30, 41) maps to its Vulkan format and size.
    #[test]
    fn the_titles_vertex_formats() {
        use vk::Format as F;
        for (dxgi, vkf, bytes) in [
            (2, F::R32G32B32A32_SFLOAT, 16),
            (6, F::R32G32B32_SFLOAT, 12),
            (10, F::R16G16B16A16_SFLOAT, 8),
            (16, F::R32G32_SFLOAT, 8),
            (17, F::R32G32_UINT, 8),
            (24, F::A2B10G10R10_UNORM_PACK32, 4),
            (28, F::R8G8B8A8_UNORM, 4),
            (30, F::R8G8B8A8_UINT, 4),
            (41, F::R32_SFLOAT, 4),
        ] {
            assert_eq!(target_format(dxgi), vkf, "{dxgi}");
            assert_eq!(crate::desc::buffer_format(dxgi).map(|f| f.bytes), Some(bytes), "{dxgi}");
        }
    }

    /// An instance step rate other than 1 and a slot past 15 are refused, not read as another.
    #[test]
    fn vertex_inputs_the_host_cannot_fetch_are_refused() {
        let mut g = state();
        g.inputs = vec![InputElement { name: "INST".into(), semantic_index: 0, format: 2, slot: 1, offset: 0, class: 1, step_rate: 2 }];
        let sig = vec![("INST".into(), 0, 0, 0)];
        assert_eq!(vertex_input(&g, &sig).3, 1);
        g.inputs[0].step_rate = 1;
        assert_eq!(vertex_input(&g, &sig).3, 0);
        g.inputs[0].slot = 16;
        assert_eq!(vertex_input(&g, &sig).3, 1);
    }

    #[test]
    fn vertex_inputs_follow_the_signature_and_append_aligned() {
        let mut g = state();
        g.inputs = vec![
            InputElement { name: "POSITION".into(), semantic_index: 0, format: 6, slot: 0, offset: u32::MAX, class: 0, step_rate: 0 },
            InputElement { name: "UNREAD".into(), semantic_index: 0, format: 16, slot: 0, offset: u32::MAX, class: 0, step_rate: 0 },
            InputElement { name: "TEXCOORD".into(), semantic_index: 1, format: 49, slot: 0, offset: u32::MAX, class: 0, step_rate: 0 },
            InputElement { name: "INST".into(), semantic_index: 0, format: 2, slot: 3, offset: 0, class: 1, step_rate: 1 },
        ];
        let sig = vec![("POSITION".into(), 0, 0, 0), ("texcoord".into(), 1, 1, 0), ("INST".into(), 0, 2, 0)];
        let (binds, attrs, slots, refused) = vertex_input(&g, &sig);
        assert_eq!(refused, 0);
        assert_eq!(slots, 1 | 1 << 3);
        assert_eq!(binds.len(), 2);
        assert_eq!(binds[1].input_rate, vk::VertexInputRate::INSTANCE);
        // POSITION 12 B at 0, the unread R32G32 at 12, TEXCOORD1 (R8G8) after it at 20.
        assert_eq!(attrs.iter().map(|a| (a.location, a.offset)).collect::<Vec<_>>(), [(0, 0), (1, 20), (2, 0)]);
    }
}
