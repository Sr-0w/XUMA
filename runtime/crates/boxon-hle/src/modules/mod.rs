//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `boxon census` over your targets to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

#[cfg(windows)]
pub mod apu;
pub mod audio;
pub mod d3d12x;
pub mod display;
pub mod dsp;
#[cfg(windows)]
pub mod dstorage;
#[cfg(windows)]
pub mod dualsense;
#[cfg(windows)]
pub mod files;
pub mod gameinput;
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
#[cfg(windows)]
pub mod media;
#[cfg(windows)]
pub mod net;
pub mod party;
pub mod speech;
pub mod storage;
pub mod video;
pub mod vk_hle;
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(windows)]
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xsapi;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

/// DLLs whose module wraps the title's own copy (`registry::wraps`): pass E's hybrid builder
/// keeps the title's `XboxBvhBuilder.dll` behind ours while it may be needed.
pub(crate) fn wrapping() -> Vec<&'static str> {
    let mut w = Vec::new();
    if crate::is_vulkan_backend() && boxon_gpu_vk::hwrt::builder_allowed() {
        w.push("xboxbvhbuilder.dll");
    }
    w
}

pub(crate) fn all() -> Vec<HleModule> {
    let vulkan = crate::is_vulkan_backend();
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        if vulkan {
            vk_hle::d3d12x::module()
        } else {
            d3d12x::module()
        },
        audio::module(),
        dsp::module(),
        xg::module(),
        xsapi::module(),
        party::module(),
    ];
    #[cfg(windows)]
    all.push(apu::module());
    #[cfg(windows)]
    all.push(media::module());
    #[cfg(windows)]
    all.push(if vulkan {
        vk_hle::dstorage::module()
    } else {
        dstorage::module()
    });
    #[cfg(windows)]
    all.push(files::module());
    #[cfg(windows)]
    all.push(lifecycle::module());
    #[cfg(windows)]
    all.push(net::module());
    #[cfg(windows)]
    all.push(if vulkan {
        vk_hle::xmem::module()
    } else {
        xmem::module()
    });
    #[cfg(windows)]
    all.push(xsystem::module());
    // Pass E (`BOXON_HW_RT=1`, off by default): the title's ray-tracing structure builder is
    // ours; with the switch off its own DLL loads and its builder programs run translated.
    if vulkan && boxon_gpu_vk::hwrt::requested() {
        all.push(vk_hle::xboxbvh::module());
    }
    all
}
