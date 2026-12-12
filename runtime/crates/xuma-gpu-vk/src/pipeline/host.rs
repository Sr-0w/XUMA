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

use super::Shader;
#[cfg(feature = "translate")]
use super::Translated;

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
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    self.title_targets = self.targets;
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::pc_format(f.0 as u32) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.title_depth_format = DXGI_FORMAT(f as i32);
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    #[cfg(feature = "translate")]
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



    /// Whether the pipeline reads per-vertex data (an input element of the per-vertex class).
    #[cfg(feature = "translate")]
    fn per_vertex(&self) -> bool {
        self.inputs.iter().any(|e| e.InputSlotClass != D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA)
    }
}

/// The console's own primitive topology types.
#[cfg(feature = "translate")]
const RECTANGLES: i32 = 19;

/// One stage of a pipeline: the shader, translated.
// (Made only by the title side's translation: never in a build without it.)
#[cfg_attr(not(feature = "translate"), allow(dead_code))]
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
}

#[cfg(feature = "translate")]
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
#[cfg_attr(not(feature = "translate"), allow(dead_code))]
pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// It reads per-vertex data (its vertex shader has per-vertex input elements).
    pub(crate) per_vertex: bool,
    /// Has the geometry stage that completes the console's rectangles
    /// (`xuma_vkshader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// What its stages read through tables, worked out at the first draw (`draw::ReadPlan`).
    pub(crate) read_plan: std::sync::OnceLock<crate::draw::ReadPlan>,
}

/// Logs a pipeline that gets no host pipeline, once per reason.
#[cfg(feature = "translate")]
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no pipeline: {reason} (logged once)");
    }
    None
}

#[cfg(feature = "translate")]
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
        if compute.is_some() || mesh.is_some() {
            return Some(HostPipeline { compute: compute.is_some(), mesh: mesh.is_some(), stages: bound, per_vertex: false, rects: false, read_plan: Default::default() });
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
        Some(HostPipeline { compute: false, mesh: false, stages: bound, per_vertex: g.per_vertex(), rects, read_plan: Default::default() })
    }
}
