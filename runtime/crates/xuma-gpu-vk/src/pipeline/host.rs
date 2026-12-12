//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`xuma_vkshader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    pub(super) blend: D3D12_BLEND_DESC,
    pub(super) sample_mask: u32,
    pub(super) rasterizer: D3D12_RASTERIZER_DESC,
    pub(super) depth: D3D12_DEPTH_STENCIL_DESC,
    pub(super) depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    pub(super) inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    pub(super) names: Vec<CString>,
    pub(super) strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    pub(super) depth_format: DXGI_FORMAT,
    pub(super) samples: DXGI_SAMPLE_DESC,
    /// The title's own target and depth formats, before `pc_format` and `target_format` (the
    /// stand-ins above): vkback makes its images in these, so its pipelines take them
    /// (`to_bytes`, frame::gfx). Not part of the host pipeline.
    pub(super) title_targets: D3D12_RT_FORMAT_ARRAY,
    pub(super) title_depth_format: DXGI_FORMAT,
}

/// A plain `#[repr(C)]` value's bytes (the recorder's pipeline events).
#[cfg(feature = "vklive")]
fn put_pod<T: Copy>(out: &mut Vec<u8>, value: &T) {
    // SAFETY: a plain value's own bytes.
    out.extend_from_slice(unsafe { std::slice::from_raw_parts(std::ptr::from_ref(value).cast::<u8>(), size_of::<T>()) });
}

#[cfg(feature = "vklive")]
impl GraphicsState {
    /// The state as bytes (`crate::record`'s CreatePipeline, read by vkback's
    /// `frame::gfx`): input element names as text, `depth_bounds` as a u32, then the title's own
    /// target and depth formats (`title_targets`, `title_depth_format`) at the end.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        put_pod(&mut out, &self.blend);
        put_pod(&mut out, &self.sample_mask);
        put_pod(&mut out, &self.rasterizer);
        put_pod(&mut out, &self.depth);
        put_pod(&mut out, &(self.inputs.len() as u32));
        for input in &self.inputs {
            // SAFETY: the name points into `names`, which this state holds.
            let name = unsafe { std::ffi::CStr::from_ptr(input.SemanticName.0.cast()) }.to_bytes();
            put_pod(&mut out, &(name.len() as u32));
            out.extend_from_slice(name);
            let mut plain = *input;
            plain.SemanticName = windows::core::PCSTR::null();
            put_pod(&mut out, &plain);
        }
        put_pod(&mut out, &self.strip_cut);
        put_pod(&mut out, &self.topology);
        put_pod(&mut out, &self.targets);
        put_pod(&mut out, &self.depth_format);
        put_pod(&mut out, &self.samples);
        put_pod(&mut out, &u32::from(self.depth_bounds));
        put_pod(&mut out, &self.title_targets);
        put_pod(&mut out, &self.title_depth_format);
        out
    }
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            title_targets: D3D12_RT_FORMAT_ARRAY::default(),
            title_depth_format: DXGI_FORMAT_UNKNOWN,
        }
    }
}



impl GraphicsState {

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => self.input_layout(&at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned()),
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => self.target_formats(data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned()),
                16 => self.depth_stencil_format(data.cast::<u32>().read_unaligned()),
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                25 => console_options("pixel shader", pixel_shader_options(&data.cast::<[u32; 8]>().read_unaligned())),
                26 => console_options("depth-stencil", depth_stencil_options(&data.cast::<[u8; 22]>().read_unaligned())),
                // 27 to 29: how many waves and compute units the console gives the stages, no
                // effect on what they compute.
                _ => {}
            }
        }
    }

    /// The state of a plain description (the console's has the API's layout): the same fields a
    /// stream gives, from their places in the description.
    ///
    /// # Safety
    /// The input layout's elements and names are readable.
    pub(crate) unsafe fn of_desc(d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> GraphicsState {
        let mut g = GraphicsState { blend: d.BlendState, sample_mask: d.SampleMask, rasterizer: d.RasterizerState, depth: d.DepthStencilState, strip_cut: d.IBStripCutValue, topology: d.PrimitiveTopologyType, samples: d.SampleDesc, ..GraphicsState::default() };
        // SAFETY: the caller's.
        unsafe { g.input_layout(&d.InputLayout) };
        g.target_formats(D3D12_RT_FORMAT_ARRAY { RTFormats: d.RTVFormats, NumRenderTargets: d.NumRenderTargets });
        g.depth_stencil_format(d.DSVFormat.0 as u32);
        g
    }

    /// # Safety
    /// The layout's elements and their names are readable.
    unsafe fn input_layout(&mut self, layout: &D3D12_INPUT_LAYOUT_DESC) {
        if layout.pInputElementDescs.is_null() {
            return;
        }
        // SAFETY: the caller's.
        let elements = unsafe { std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize) };
        // SAFETY: the caller's.
        self.names = elements.iter().map(|e| unsafe { CStr::from_ptr(e.SemanticName.0.cast()) }.to_owned()).collect();
        self.inputs = elements
            .iter()
            .zip(&self.names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC { SemanticName: PCSTR(name.as_ptr().cast()), Format: DXGI_FORMAT(crate::resource::pc_format(e.Format.0 as u32) as i32), ..*e })
            .collect();
    }

    fn target_formats(&mut self, targets: D3D12_RT_FORMAT_ARRAY) {
        self.targets = targets;
        self.title_targets = targets;
        for f in &mut self.targets.RTFormats {
            f.0 = crate::resource::pc_format(f.0 as u32) as i32;
        }
    }

    fn depth_stencil_format(&mut self, f: u32) {
        self.title_depth_format = DXGI_FORMAT(f as i32);
        self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }



    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // An appended element starts at the next multiple of
                // min(4, its size) after the previous one, where D3D12 (and
                // vkd3d) place it; the host pipeline gets the title's
                // descriptions, so the offsets read here must match.
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                        .checked_next_multiple_of(bytes.clamp(1, 4))
                        .unwrap_or(u32::MAX)
                } else {
                    e.AlignedByteOffset
                };
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// The console's pixel shader options (8 words: per-sample iteration, Z order, texture kill,
/// execution on hierarchical fail, execution on no-op, depth before shader, conservative Z
/// export, out-of-order rasterization) that change what is drawn: the first six when not their
/// default 0. Conservative Z export (a promise the shader keeps about its depth) and out-of-order
/// rasterization (the console may blend out of order; in order is one of its results) do not.
fn pixel_shader_options(w: &[u32; 8]) -> Vec<String> {
    const NAMES: [&str; 6] = ["per-sample iteration", "Z order", "texture kill", "execution on hierarchical fail", "execution on no-op", "depth before shader"];
    NAMES.iter().zip(w).filter(|(_, v)| **v != 0).map(|(n, v)| format!("{n} {v}")).collect()
}

/// The console's depth-stencil options (back face disable, depth bounds disable, colour writes
/// on depth fail, colour writes on depth pass disabled, the back face's stencil read and write
/// masks, test and operation reference values per face) away from their defaults (0, and 1 for
/// the operation references).
fn depth_stencil_options(b: &[u8; 22]) -> Vec<String> {
    let word = |k: usize| u32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]);
    let mut out = Vec::new();
    for (k, n) in ["back face disable", "depth bounds disable", "colour writes on depth fail", "colour writes on depth pass disabled"].iter().enumerate() {
        if word(k) != 0 {
            out.push(format!("{n} {}", word(k)));
        }
    }
    for (k, (n, default)) in [("back stencil read mask", 0), ("back stencil write mask", 0), ("front stencil test reference", 0), ("back stencil test reference", 0), ("front stencil operation reference", 1), ("back stencil operation reference", 1)].iter().enumerate() {
        if b[16 + k] != *default {
            out.push(format!("{n} {}", b[16 + k]));
        }
    }
    out
}

/// A console pipeline option the host pipelines do not make: an error (rule 32), never a
/// pipeline drawn as if the title had not asked.
fn console_options(what: &str, set: Vec<String>) {
    if !set.is_empty() {
        umem::loud::fail("console pipeline options the host does not make", || format!("{what}: {}", set.join(", ")));
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;

/// One stage of a pipeline: the shader, translated.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("pipelines are made from translated shaders")
    }
}

/// What the PE side keeps of a title pipeline for vkback: its translated stages, from which a
/// draw's descriptor slot reads follow (`draw::State::reads`), and what decides whether a draw
/// reads them (its kind, the rectangle stage). Nothing is made on a host device: vkback makes
/// the pipelines.
pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`xuma_vkshader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports.
    pub(crate) name: String,
    /// What its stages read through tables, worked out at the first draw (`draw::ReadPlan`).
    pub(crate) read_plan: std::sync::OnceLock<crate::draw::ReadPlan>,
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no pipeline: {reason} (logged once)");
    }
    None
}

impl HostPipeline {
    /// The pipeline of vertex (or mesh) and pixel shaders with the graphics state `g`, or of
    /// one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none() && shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return refuse("only vertex, mesh, pixel and compute stages are translated", shaders);
        }
        let mesh = find("mesh");
        let stages: Vec<&Arc<Shader>> = if let Some(cs) = compute {
            vec![cs]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => ms,
                (None, Some(vs)) => vs,
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel"));
            stages
        };
        for s in &stages {
            s.translated()?;
        }
        let bound: Vec<Stage> = stages.iter().map(|&s| Stage { shader: s.clone() }).collect();
        let name = format!("{shaders:?}");
        if compute.is_some() || mesh.is_some() {
            return Some(HostPipeline { compute: compute.is_some(), mesh: mesh.is_some(), stages: bound, inputs: Vec::new(), rects: false, name, read_plan: Default::default() });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        // A pipeline the title makes for rectangles has a geometry stage that completes each one
        // from the three vertices the vertex shader made; whether it translates decides which
        // of its draws read their slots (`draw::State::draw_indexed`).
        let mut rects = false;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|s| s.translated());
            let vs = &stages[0].translated()?.host.dxil;
            match xuma_vkshader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(_) => rects = true,
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        Some(HostPipeline { compute: false, mesh: false, stages: bound, inputs: g.elements(), rects, name, read_plan: Default::default() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element(format: DXGI_FORMAT, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(c"TEXCOORD".as_ptr().cast()),
            SemanticIndex: 0,
            Format: format,
            InputSlot: 0,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }
    }

    fn offsets(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<u32> {
        let state = GraphicsState {
            inputs: inputs.to_vec(),
            ..GraphicsState::default()
        };
        state.elements().iter().map(|e| e.offset).collect()
    }

    /// An appended element after one of 1 or 2 bytes started right after
    /// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
    /// read its vertices from the wrong bytes.
    #[test]
    fn appended_elements_are_aligned() {
        const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
        // RG8 (2 bytes) then RG32 float: 4, not 2.
        let a = [
            element(DXGI_FORMAT_R8G8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&a), [0, 4]);
        // R8 then R16 float: 2, not 1; then R8 packs right after it.
        let b = [
            element(DXGI_FORMAT_R8_UNORM, 0),
            element(DXGI_FORMAT_R16_FLOAT, APPEND),
            element(DXGI_FORMAT_R8_UNORM, APPEND),
        ];
        assert_eq!(offsets(&b), [0, 2, 4]);
        // Already aligned layouts are unchanged.
        let c = [
            element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
            element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&c), [0, 4, 12]);
    }

    /// A plain description gives the state a stream would: blend, rasterizer, depth, inputs,
    /// topology, target and depth formats, samples. Before, it kept the shaders alone and its
    /// draws had no state.
    #[test]
    fn a_plain_description_keeps_its_state() {
        let inputs = [element(DXGI_FORMAT_R32G32_FLOAT, 0)];
        let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC { SampleMask: 0xf, PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, NumRenderTargets: 1, DSVFormat: DXGI_FORMAT_D32_FLOAT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() };
        d.RasterizerState.CullMode = D3D12_CULL_MODE_FRONT;
        d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        d.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: inputs.as_ptr(), NumElements: 1 };
        // SAFETY: the layout lives across the call.
        let g = unsafe { GraphicsState::of_desc(&d) };
        assert_eq!((g.sample_mask, g.rasterizer.CullMode, g.depth.DepthFunc), (0xf, D3D12_CULL_MODE_FRONT, D3D12_COMPARISON_FUNC_GREATER_EQUAL));
        assert_eq!((g.targets.NumRenderTargets, g.title_targets.RTFormats[0], g.title_depth_format), (1, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_D32_FLOAT));
        assert_eq!((g.inputs.len(), g.names[0].to_bytes()), (1, &b"TEXCOORD"[..]));
        assert_eq!(g.topology, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    }

    /// The console's options at their defaults ask nothing; any other value is named.
    #[test]
    fn console_options_away_from_their_defaults_are_named() {
        assert!(pixel_shader_options(&[0; 8]).is_empty());
        // Conservative Z export and out-of-order rasterization change nothing drawn.
        assert!(pixel_shader_options(&[0, 0, 0, 0, 0, 0, 3, 4]).is_empty());
        assert_eq!(pixel_shader_options(&[0, 2, 0, 0, 0, 1, 0, 0]), ["Z order 2", "depth before shader 1"]);
        let mut d = [0u8; 22];
        d[20] = 1;
        d[21] = 1;
        assert!(depth_stencil_options(&d).is_empty());
        d[0] = 1;
        d[17] = 0x0f;
        d[21] = 3;
        assert_eq!(depth_stencil_options(&d), ["back face disable 1", "back stencil write mask 15", "back stencil operation reference 3"]);
    }

    /// An explicit offset near 4 GiB overflowed the next appended offset
    /// (a panic in debug builds).
    #[test]
    fn a_huge_explicit_offset_does_not_overflow() {
        let inputs = [
            element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
            element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
        ];
        let _ = offsets(&inputs);
    }
}
