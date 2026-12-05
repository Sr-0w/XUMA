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

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;

use super::HostShader;
use super::host::{Dispatch, Root, Stride, View};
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

/// `make` (a test's builder) for the D3D12 host, then under vkback's conventions.
pub(super) fn both(make: impl Fn() -> HostShader) -> Both {
    let d3d12 = make();
    let vulkan = if vulkan_on() {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lower::with_vkback_host(&make))).map_err(|p| {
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

    fn host(&self) -> &shtest::Host {
        self.host.as_ref().and_then(Option::as_ref).expect("Vulkan host")
    }

    /// Runs `d` (bindings as the D3D12 host takes them) and returns each UAV's contents in heap
    /// order, as `Host::dispatch` does.
    pub(super) fn dispatch(&self, d: &Dispatch) -> Result<Vec<Vec<u32>>, String> {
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
        let ran = self.host().dispatch(compute, &shtest::Dispatch { user: &user, roots: &roots, views: &views, samplers: &samplers, groups: d.groups, memory: &[], threads_x: 0 })?;
        if ran.past_window != 0 {
            return Err(format!("{} accesses by address past the title window", ran.past_window));
        }
        Ok(ran.uavs)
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
