//! Pass E (`BOXON_HW_RT=1`, off by default): our `XboxBvhBuilder.dll` on the Vulkan backend.
//!
//! The title's DLL builds and refits its ray-tracing structures with 52 compute programs in the
//! console's node format, which the title's traversal loops then walk. With the switch on, its
//! 12 exports are ours: each build, rehydration and copy is recorded into the title's command
//! list (boxon-gpu-vk `hwrt.rs`) and replayed by vkback as `VK_KHR_acceleration_structure`
//! builds; the translator lifts the traversal loops to `RayQuery` over those host structures
//! (boxon-vkshader `emit/rayquery.rs`). Registered only with the switch (`modules::all`), so
//! with it off the title loads its own DLL as before.
//!
//! The hybrid builder (`BOXON_HW_RT_BUILDER`, boxon-gpu-vk `hwrt::builder_forwarding`): where
//! a translated program keeps a traversal loop on the software walk, the title's own DLL is
//! kept loaded behind this module (`modules::wrapping`, the app maps it) and every call is
//! forwarded to it as well, so the console structures are written as without the switch and
//! those loops walk them. Its answers (prebuild sizes, postbuild writes, HRESULTs) are then the
//! title's; the host structures are recorded beside.
//!
//! Ported from the Victory D3D12 tree (`victory-hle` `xboxbvh.rs`), after
//! Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0; original by dakisback2/VIctory-Nvidia-Linux
//! ecc49d5b (GPL-3.0).

use std::ffi::c_void;

use boxon_gpu_vk::hwrt::{self, XboxBatchedBuildDesc2, XboxBuildDesc, XboxBuildInputs, XboxPostbuildDesc, XboxPrebuildInfo};

use crate::{HleExport, HleModule};

const S_OK: i32 = 0;
const DLL: &str = "xboxbvhbuilder.dll";

/// The title's own export of that name, while its builder runs too (the hybrid builder).
fn real<F: Copy>(name: &str) -> Option<F> {
    if !hwrt::builder_forwarding() {
        return None;
    }
    let at = crate::registry::wrapped(DLL, name);
    if at.is_none() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::error!(name, "hardware RT: the title's builder should run, but its DLL is not loaded behind ours (loops left on the software walk read structures nobody writes)"));
    }
    debug_assert_eq!(size_of::<F>(), size_of::<usize>());
    // SAFETY: `F` is the export's own `extern "system"` signature (the same as ours, below).
    at.map(|a| unsafe { std::mem::transmute_copy::<usize, F>(&a) })
}

const CTOR: &str = "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z";
const DTOR: &str = "??1XboxBvhBuilder@@QEAA@XZ";
const MORTON: &str = "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z";
const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";
const BUILD: &str = "?BuildRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@IPEBUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC@@@Z";
const BATCHED2: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const COPY: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
const REHYDRATE2: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
const REHYDRATE: &str = "?RehydrateRaytracingAccelerationStructureBatchedX@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z";
const REHYDRATE_CPU: &str = "?RehydrateRaytracingAccelerationStructureX@XboxBvhBuilder@@QEAAJPEAUID3D12Device11@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z";
const VALIDATE: &str = "?ValidateRehydrateAccelerationStructureBuildDesc@XboxBvhBuilder@@QEAAJPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z";
const CPU_VALIDATE: &str = "?CpuValidateResultX@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z";

/// `XboxBvhBuilder::XboxBvhBuilder(ID3D12Device11*, bool)`: the object is 24 bytes; the MSVC
/// x64 constructor returns `this`.
extern "system" fn ctor(this: *mut [usize; 3], device: *const c_void, rehydrate_only: bool) -> *mut [usize; 3] {
    if let Some(f) = real::<extern "system" fn(*mut [usize; 3], *const c_void, bool) -> *mut [usize; 3]>(CTOR) {
        tracing::info!(rehydrate_only, "HLE XboxBvhBuilder constructed (pass E, host acceleration structures, the title's builder too)");
        return f(this, device, rehydrate_only);
    }
    if !this.is_null() {
        // SAFETY: the title allocates the 24-byte object.
        unsafe { this.write_unaligned([0, 0, 0]) };
    }
    tracing::info!(rehydrate_only, "HLE XboxBvhBuilder constructed (pass E, host acceleration structures)");
    this
}

/// `XboxBvhBuilder::~XboxBvhBuilder()`.
extern "system" fn dtor(this: *mut [usize; 3]) {
    if let Some(f) = real::<extern "system" fn(*mut [usize; 3])>(DTOR) {
        return f(this);
    }
    if !this.is_null() {
        // SAFETY: the title's 24-byte object.
        unsafe { this.write_unaligned([0, 0, 0]) };
    }
}

/// `XboxBvhBuilder::Set64BitMortonCodes(bool)`: a choice of the console builder's own.
extern "system" fn set_64bit_morton(this: *mut c_void, enable: bool) {
    if let Some(f) = real::<extern "system" fn(*mut c_void, bool)>(MORTON) {
        f(this, enable);
    }
}

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(...)`.
extern "system" fn get_prebuild_info(this: *mut c_void, inputs: *const XboxBuildInputs, stream_desc: *const u8, out: *mut XboxPrebuildInfo) {
    // (the title's builder writes its structures: its sizes stand)
    if let Some(f) = real::<extern "system" fn(*mut c_void, *const XboxBuildInputs, *const u8, *mut XboxPrebuildInfo)>(PREBUILD) {
        return f(this, inputs, stream_desc, out);
    }
    hwrt::prebuild_info(inputs, stream_desc, out);
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure(...)`.
extern "system" fn build_single(this: *mut c_void, list: *const c_void, desc: *const XboxBuildDesc, num_postbuild: u32, postbuild: *const XboxPostbuildDesc) {
    if let Some(f) = real::<extern "system" fn(*mut c_void, *const c_void, *const XboxBuildDesc, u32, *const XboxPostbuildDesc)>(BUILD) {
        f(this, list, desc, num_postbuild, postbuild);
        hwrt::note_forwarded();
    }
    hwrt::build_single(list.cast(), desc, num_postbuild, postbuild);
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(...)`.
extern "system" fn build_batched2(this: *mut c_void, list: *const c_void, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if let Some(f) = real::<extern "system" fn(*mut c_void, *const c_void, u32, *const XboxBatchedBuildDesc2)>(BATCHED2) {
        f(this, list, num_descs, descs);
        hwrt::note_forwarded();
    }
    hwrt::build_batched2(list.cast(), num_descs, descs);
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure(...)`.
extern "system" fn copy_as(this: *mut c_void, list: *const c_void, dest_va: u64, src_va: u64, mode: u32) {
    if let Some(f) = real::<extern "system" fn(*mut c_void, *const c_void, u64, u64, u32)>(COPY) {
        f(this, list, dest_va, src_va, mode);
        hwrt::note_forwarded();
    }
    hwrt::copy_as(list.cast(), dest_va, src_va, mode);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(...)`.
extern "system" fn rehydrate_batched2(this: *mut c_void, list: *const c_void, num_descs: u32, descs: *const XboxBuildDesc, src_vas: *const u64) -> i32 {
    if let Some(f) = real::<extern "system" fn(*mut c_void, *const c_void, u32, *const XboxBuildDesc, *const u64) -> i32>(REHYDRATE2) {
        let hr = f(this, list, num_descs, descs, src_vas);
        hwrt::note_forwarded();
        let _ = hwrt::rehydrate_batched2(list.cast(), num_descs, descs, src_vas);
        return hr;
    }
    hwrt::rehydrate_batched2(list.cast(), num_descs, descs, src_vas)
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatchedX(...)`.
extern "system" fn rehydrate_batched(this: *mut c_void, list: *const c_void, num_descs: u32, descs: *const XboxBuildDesc) -> i32 {
    if let Some(f) = real::<extern "system" fn(*mut c_void, *const c_void, u32, *const XboxBuildDesc) -> i32>(REHYDRATE) {
        let hr = f(this, list, num_descs, descs);
        hwrt::note_forwarded();
        let _ = hwrt::rehydrate_batched2(list.cast(), num_descs, descs, std::ptr::null());
        return hr;
    }
    hwrt::rehydrate_batched2(list.cast(), num_descs, descs, std::ptr::null())
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureX(...)`: the CPU form. The host makes
/// structures on the GPU path only (`rehydrate_batched*`): a CPU rehydrate leaves its destination
/// without a host structure, whatever the title's DLL writes into the console bytes (RT audit F8:
/// it returned success silently). Rule 32 (counted; STRICT stops); forwarded when the DLL is kept.
extern "system" fn rehydrate_cpu(this: *mut c_void, device: *const c_void, desc: *const XboxBuildDesc) -> i32 {
    crate::loud::fail("hardware RT: a CPU rehydrate (no host structure is made at its destination)", || format!("desc {desc:p}, device {device:p}"));
    if let Some(f) = real::<extern "system" fn(*mut c_void, *const c_void, *const XboxBuildDesc) -> i32>(REHYDRATE_CPU) {
        return f(this, device, desc);
    }
    S_OK
}

/// `XboxBvhBuilder::ValidateRehydrateAccelerationStructureBuildDesc(...)`: a check of the
/// description only: no structure is made or changed, so answering it changes nothing on the host
/// side (RT audit F8 reviewed).
extern "system" fn validate_rehydrate(this: *mut c_void, desc: *const XboxBuildDesc) -> i32 {
    if let Some(f) = real::<extern "system" fn(*mut c_void, *const XboxBuildDesc) -> i32>(VALIDATE) {
        return f(this, desc);
    }
    S_OK
}

/// `XboxBvhBuilder::CpuValidateResultX(...)`: a debugging aid of the console builder's.
extern "system" fn cpu_validate(this: *mut c_void, list: *const c_void, desc: *const XboxBuildDesc) {
    if let Some(f) = real::<extern "system" fn(*mut c_void, *const c_void, *const XboxBuildDesc)>(CPU_VALIDATE) {
        f(this, list, desc);
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xboxbvh",
        dlls: &["xboxbvhbuilder.dll"],
        exports: vec![
            HleExport { name: CTOR, address: ctor as *const () as usize },
            HleExport { name: DTOR, address: dtor as *const () as usize },
            HleExport { name: MORTON, address: set_64bit_morton as *const () as usize },
            HleExport {
                name: "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
                address: get_prebuild_info as *const () as usize,
            },
            HleExport {
                name: "?BuildRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@IPEBUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC@@@Z",
                address: build_single as *const () as usize,
            },
            HleExport {
                name: "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
                address: build_batched2 as *const () as usize,
            },
            HleExport {
                name: "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
                address: copy_as as *const () as usize,
            },
            HleExport {
                name: "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
                address: rehydrate_batched2 as *const () as usize,
            },
            HleExport {
                name: "?RehydrateRaytracingAccelerationStructureBatchedX@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
                address: rehydrate_batched as *const () as usize,
            },
            HleExport {
                name: "?RehydrateRaytracingAccelerationStructureX@XboxBvhBuilder@@QEAAJPEAUID3D12Device11@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
                address: rehydrate_cpu as *const () as usize,
            },
            HleExport {
                name: "?ValidateRehydrateAccelerationStructureBuildDesc@XboxBvhBuilder@@QEAAJPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
                address: validate_rehydrate as *const () as usize,
            },
            HleExport {
                name: "?CpuValidateResultX@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
                address: cpu_validate as *const () as usize,
            },
        ],
    }
}
