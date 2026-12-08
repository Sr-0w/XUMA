//! The semantic tests on the chain XUMA runs (docs/xuma/shader-harness.md, level 1): a program a
//! test builds is lowered twice, as before for the D3D12 host ([`super::host`]) and with vkback's
//! host conventions ([`lower::with_vkback_host`], what translate-dir sets with
//! `set_vkback_host`), and the second runs on vkback's test host (`vkback::shtest`: dxil-probe,
//! vkback's pipeline layout and pipeline maker, its descriptor buffer layout and push block). The
//! test's own check runs on each backend's result, labelled "vulkan" for this one: the same
//! expectations on both.
//!
//! Where it lives: vkback depends on boxon-vkshader (the t255 tables, the record format), so
//! boxon-vkshader's tests reach vkback through a dev-dependency, a cycle cargo allows for tests.
//! Their boxon-vkshader is then a second copy of the crate, whose types are not vkback's: what
//! crosses is plain data, the DXIL and the translate-dir meta ([`super::vkback_meta`], the one
//! writer of the interface a run reads), as in a run.
//!
//! `XUMA_SHADER_HOSTS` (comma list of `d3d12`, `vulkan`; default both) picks the backends.
//! Without a Vulkan device or dxil-probe the Vulkan runs are skipped, as the D3D12 ones are
//! without a device.

use std::cell::Cell;
use std::sync::{Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::*;

use super::HostShader;
use super::host::{Dispatch, Host, Root, Stride, View};
use super::lower;
use crate::native::RootType;
use vkback::shtest;

/// Whether the backend `name` runs (`XUMA_SHADER_HOSTS`).
fn host_on(name: &str) -> bool {
    std::env::var("XUMA_SHADER_HOSTS").map_or(true, |v| v.split(',').any(|h| h.trim().eq_ignore_ascii_case(name)))
}

pub(super) fn d3d12_on() -> bool {
    host_on("d3d12")
}

pub(super) fn vulkan_on() -> bool {
    host_on("vulkan")
}

/// A test program lowered for both hosts.
pub(super) struct Both {
    /// As the D3D12 host's tests always lowered it.
    pub d3d12: HostShader,
    /// With vkback's host conventions; `Err`: the lowering refused it (or the Vulkan host is off).
    pub vulkan: Result<HostShader, String>,
}

impl std::ops::Deref for Both {
    type Target = HostShader;
    fn deref(&self) -> &HostShader {
        &self.d3d12
    }
}

thread_local! {
    /// Set while [`both`] lowers a program with vkback's conventions (for [`host_wave`]).
    static ON_VKBACK: Cell<bool> = const { Cell::new(false) };
}

/// The host wave a test's builder asks for (`lower::TEST_HOST_WAVE`): `d3d12`, the D3D12 device's
/// it was written for, or vkback's (64, `set_vkback_host`) while [`both`] lowers for vkback. The
/// lowering of console wave64 programs for two 32-lane host waves is the D3D12 host's alone: vkback
/// makes every pipeline at the console's wave size.
pub(super) fn host_wave(d3d12: u32) -> u32 {
    if ON_VKBACK.get() { 64 } else { d3d12 }
}

/// `make` (a test's builder) for the D3D12 host, then under vkback's conventions.
pub(super) fn both(make: impl Fn() -> HostShader) -> Both {
    let d3d12 = make();
    let vulkan = if vulkan_on() {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            struct Off;
            impl Drop for Off {
                fn drop(&mut self) {
                    ON_VKBACK.set(false);
                }
            }
            ON_VKBACK.set(true);
            let _off = Off;
            lower::with_vkback_host(&make)
        }))
        .map_err(|p| {
            p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned())).unwrap_or_else(|| "panic".to_owned())
        })
    } else {
        Err("Vulkan host off (XUMA_SHADER_HOSTS)".to_owned())
    };
    Both { d3d12, vulkan }
}

/// The process's Vulkan test host, made at first use (`None` inside: none on this machine).
static HOST: Mutex<Option<Option<shtest::Host>>> = Mutex::new(None);

/// A pipeline of `shader`'s Vulkan lowering on the Vulkan test host, for [`Vulkan::dispatch`].
pub(super) struct Vulkan<'a> {
    host: std::sync::MutexGuard<'static, Option<Option<shtest::Host>>>,
    compute: Option<shtest::Compute>,
    shader: &'a Both,
}

impl<'a> Vulkan<'a> {
    /// `None` without the Vulkan backend (off, no device, no dxil-probe: said on stderr). Panics
    /// if the program does not lower or its pipeline cannot be made: a test failure on Vulkan.
    pub(super) fn new(shader: &'a Both) -> Option<Vulkan<'a>> {
        if !vulkan_on() {
            return None;
        }
        let mut host = HOST.lock().unwrap_or_else(|e| e.into_inner());
        let h = host.get_or_insert_with(|| match shtest::Host::new() {
            Ok(h) => {
                eprintln!("Vulkan test host: {}, title window at {:#x}", h.d.name, h.title_base());
                Some(h)
            }
            Err(e) => {
                eprintln!("no Vulkan test host ({e}); Vulkan runs skipped");
                None
            }
        });
        let h = h.as_mut()?;
        let vk = shader.vulkan.as_ref().unwrap_or_else(|e| panic!("vulkan: the lowering with vkback's conventions refused the program: {e}"));
        let meta = super::vkback_meta(vk, None);
        let compute = h.compute(&vk.dxil, &meta).unwrap_or_else(|e| panic!("vulkan: pipeline: {e}"));
        Some(Vulkan { host, compute: Some(compute), shader })
    }

    /// The SPIR-V dxil-probe made of the program.
    pub(super) fn spirv(&self) -> &[u32] {
        &self.compute.as_ref().expect("pipeline").spirv
    }

    fn host(&self) -> &shtest::Host {
        self.host.as_ref().and_then(Option::as_ref).expect("Vulkan host")
    }

    /// Runs `d` (bindings as the D3D12 host takes them) and returns each UAV's contents in heap
    /// order, as `Host::dispatch` does.
    pub(super) fn dispatch(&self, d: &Dispatch) -> Result<Vec<Vec<u32>>, String> {
        self.dispatch_at(d, &[], 0)
    }

    /// Material tracker level 3: `d` run with the watch on heap index `watch` (`u32::MAX`: none);
    /// the heap indices the texel reads marked, the watch's hits and last shader id.
    pub(super) fn dispatch_marks(&self, d: &Dispatch, watch: u32) -> Result<(Vec<u32>, u32, u32), String> {
        self.host().set_watch(watch);
        let r = self.run(d, &[], 0);
        self.host().set_watch(u32::MAX);
        let ran = r?;
        Ok((ran.sampled, ran.watch_hits, ran.watch_shader))
    }

    /// [`Vulkan::dispatch`] with title memory written before it (`memory`: title address,
    /// dwords; the rest of the window is zero) and the host word `USER_DISPATCH_THREADS_X`
    /// (`threads_x`, 0 = all), which the D3D12 host takes as a user word.
    pub(super) fn dispatch_at(&self, d: &Dispatch, memory: &[(u64, &[u32])], threads_x: u32) -> Result<Vec<Vec<u32>>, String> {
        self.run(d, memory, threads_x).map(|ran| ran.uavs)
    }

    fn run(&self, d: &Dispatch, memory: &[(u64, &[u32])], threads_x: u32) -> Result<shtest::Ran, String> {
        let (d3d12, vk) = (&self.shader.d3d12, self.shader.vulkan.as_ref().map_err(Clone::clone)?);
        let compute = self.compute.as_ref().expect("pipeline");
        // The D3D12 root signature's parameters (`root_signature_for`): 0 the user data, then the
        // root views by slot, then kind.
        let mut views: Vec<(u8, u8)> = d3d12.root_cbvs.iter().map(|&r| (r, 0)).chain(d3d12.root_srvs.iter().map(|&r| (r, 1))).chain(d3d12.root_uavs.iter().map(|&r| (r, 2))).collect();
        views.sort_unstable();
        views.dedup();
        let mut ud: &[u32] = &[];
        let mut roots: Vec<((char, u32), &[u32])> = vec![];
        for (param, arg) in &d.roots {
            match (param, arg) {
                (0, Root::Constants(data)) => ud = data,
                (p, Root::View { data, .. }) if *p >= 1 => {
                    let &(slot, kind) = views.get(*p as usize - 1).ok_or_else(|| format!("root parameter {p}: no root view there"))?;
                    roots.push(((['c', 's', 'u'][kind as usize], u32::from(slot)), data));
                }
                (p, _) => return Err(format!("root parameter {p}: not a compute binding the Vulkan host maps")),
            }
        }
        // The console's words by their (root, slot, dword), at the Vulkan lowering's indices.
        let mut user = vec![0u32; vk.user_data_dwords() as usize];
        for u in &vk.user_data {
            if !matches!(u.root, RootType::Constants | RootType::Table) {
                continue;
            }
            let from = d3d12.user_data.iter().find(|w| (w.root, w.slot, w.dword) == (u.root, u.slot, u.dword)).ok_or_else(|| format!("the Vulkan lowering reads user word {u:?}, the D3D12 one does not"))?;
            user[u.index as usize] = *ud.get(from.index as usize).ok_or_else(|| format!("user word {} not given", from.index))?;
        }
        let views: Vec<shtest::View> = d
            .views
            .iter()
            .map(|v| match *v {
                View::Texture(w, h, t) => shtest::View::Texture(w, h, t),
                View::Cube(n, m, t) => shtest::View::Cube(n, m, t),
                View::RawUav(n) => shtest::View::RawUav(n),
                View::TextureUav(w, h) => shtest::View::TextureUav(w, h),
                View::UintTextureUav(w, h) => shtest::View::UintTextureUav(w, h),
                View::HalfUav(n) => shtest::View::HalfUav(n),
                View::Cbv(data) => shtest::View::Cbv(data),
                View::Buffer { data, stride } => shtest::View::Buffer {
                    data,
                    stride: match stride {
                        Stride::Raw => shtest::Stride::Raw,
                        Stride::Typed => shtest::Stride::Typed,
                        Stride::Structured(s) => shtest::Stride::Structured(s),
                        Stride::Format(f, b) => shtest::Stride::Format(f.0 as u32, b),
                    },
                },
            })
            .collect();
        let samplers: Vec<vkback::shader::SamplerDesc> = d.samplers.iter().map(sampler).collect();
        let ran = self.host().dispatch(compute, &shtest::Dispatch { user: &user, roots: &roots, views: &views, samplers: &samplers, groups: d.groups, memory, threads_x })?;
        if ran.past_window != 0 {
            return Err(format!("{} accesses by address past the title window", ran.past_window));
        }
        Ok(ran)
    }
}

impl Drop for Vulkan<'_> {
    fn drop(&mut self) {
        if let (Some(c), Some(Some(h))) = (self.compute.take(), self.host.as_ref()) {
            h.free(c);
        }
    }
}

/// A heap sampler as vkback takes the title's (`SamplerDesc`: D3D12's numbers).
fn sampler(s: &D3D12_SAMPLER_DESC) -> vkback::shader::SamplerDesc {
    vkback::shader::SamplerDesc {
        filter: s.Filter.0 as u32,
        address: [s.AddressU.0 as u32, s.AddressV.0 as u32, s.AddressW.0 as u32],
        bias: s.MipLODBias,
        aniso: s.MaxAnisotropy,
        cmp: s.ComparisonFunc.0 as u32,
        border: 0,
        border_rgba: Some(s.BorderColor),
        min_lod: s.MinLOD,
        max_lod: s.MaxLOD,
    }
}

/// A test program's pipelines on every backend that is on: the D3D12 devices of `devices` (label,
/// WARP) present on this machine, then the Vulkan test host ("vulkan") when `devices` has the
/// hardware adapter (a case for WARP alone stays WARP's). Holds the GPU tests' lock
/// (`valu_tests::ONE_AT_A_TIME`) while it lives.
pub(super) struct Backends<'a> {
    d3d12: Vec<(&'static str, Host, ID3D12RootSignature, ID3D12PipelineState)>,
    vulkan: Option<Vulkan<'a>>,
    _one: MutexGuard<'static, ()>,
}

/// What [`Backends`] does when a D3D12 device does not take a program.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Refused {
    /// A test failure.
    Fails,
    /// Skipped with a line (the test was written so: e.g. a device without the wave size).
    Skipped,
}

impl<'a> Backends<'a> {
    /// The hardware adapter and WARP, then Vulkan; a pipeline a device refuses fails the test.
    pub(super) fn new(shader: &'a Both) -> Self {
        Self::on(shader, &[("hardware", false), ("warp", true)], Refused::Fails)
    }

    pub(super) fn on(shader: &'a Both, devices: &[(&'static str, bool)], refused: Refused) -> Self {
        Self::with(shader, devices, refused, devices.iter().any(|&(_, warp)| !warp))
    }

    /// As [`Backends::on`], and the Vulkan test host even when `devices` is WARP alone.
    pub(super) fn and_vulkan(shader: &'a Both, devices: &[(&'static str, bool)], refused: Refused) -> Self {
        Self::with(shader, devices, refused, true)
    }

    fn with(shader: &'a Both, devices: &[(&'static str, bool)], refused: Refused, vulkan: bool) -> Self {
        let one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut d3d12 = Vec::new();
        for &(label, warp) in devices.iter().filter(|_| d3d12_on()) {
            let host = match Host::new(warp) {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            match host.compute_pipeline(&shader.d3d12) {
                Ok((root, pso)) => d3d12.push((label, host, root, pso)),
                Err(e) if refused == Refused::Skipped => eprintln!("the {label} device does not take this program: {e}; not run"),
                Err(e) => panic!("{label}: compute_pipeline failed: {e}"),
            }
        }
        let vulkan = if vulkan { Vulkan::new(shader) } else { None };
        Backends { d3d12, vulkan, _one: one }
    }

    /// Whether any backend runs the program.
    pub(super) fn any(&self) -> bool {
        !self.d3d12.is_empty() || self.vulkan.is_some()
    }

    /// Runs `d` on each backend: (label, each UAV's contents). A failed dispatch fails the test.
    pub(super) fn each(&self, d: &Dispatch) -> Vec<(&'static str, Vec<Vec<u32>>)> {
        self.each_at(d, &[], None)
    }

    /// [`Backends::each`] with title memory for Vulkan (D3D12 has no title window) and Vulkan's
    /// host word `USER_DISPATCH_THREADS_X` (0x106; the D3D12 lowering takes the count as a user
    /// word, which the test sets in `d`'s constants).
    pub(super) fn each_at(&self, d: &Dispatch, memory: &[(u64, &[u32])], threads_x: Option<u32>) -> Vec<(&'static str, Vec<Vec<u32>>)> {
        let mut out = Vec::new();
        for (label, host, root, pso) in &self.d3d12 {
            let r = host.dispatch(root, pso, d).unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            out.push((*label, r));
        }
        if let Some(vk) = &self.vulkan {
            let r = vk.dispatch_at(d, memory, threads_x.unwrap_or(0)).unwrap_or_else(|e| panic!("vulkan: dispatch failed: {e}"));
            out.push(("vulkan", r));
        }
        out
    }
}
