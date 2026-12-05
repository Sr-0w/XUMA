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
//! Ported from the Victory D3D12 tree (`victory-hle` `xboxbvh.rs`), after
//! Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0; original by dakisback2/VIctory-Nvidia-Linux
//! ecc49d5b (GPL-3.0).

use std::ffi::c_void;

use boxon_gpu_vk::hwrt::{self, XboxBatchedBuildDesc2, XboxBuildDesc, XboxBuildInputs, XboxPostbuildDesc, XboxPrebuildInfo};

use crate::{HleExport, HleModule};

const S_OK: i32 = 0;

/// `XboxBvhBuilder::XboxBvhBuilder(ID3D12Device11*, bool)`: the object is 24 bytes; the MSVC
/// x64 constructor returns `this`.
extern "system" fn ctor(this: *mut [usize; 3], _device: *const c_void, rehydrate_only: bool) -> *mut [usize; 3] {
    if !this.is_null() {
        // SAFETY: the title allocates the 24-byte object.
        unsafe { this.write_unaligned([0, 0, 0]) };
    }
    tracing::info!(rehydrate_only, "HLE XboxBvhBuilder constructed (pass E, host acceleration structures)");
    this
}

/// `XboxBvhBuilder::~XboxBvhBuilder()`.
extern "system" fn dtor(this: *mut [usize; 3]) {
    if !this.is_null() {
        // SAFETY: the title's 24-byte object.
        unsafe { this.write_unaligned([0, 0, 0]) };
    }
}

/// `XboxBvhBuilder::Set64BitMortonCodes(bool)`: a choice of the console builder's own.
extern "system" fn set_64bit_morton(_this: *mut c_void, _enable: bool) {}

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(...)`.
extern "system" fn get_prebuild_info(_this: *mut c_void, inputs: *const XboxBuildInputs, stream_desc: *const u8, out: *mut XboxPrebuildInfo) {
    hwrt::prebuild_info(inputs, stream_desc, out);
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure(...)`.
extern "system" fn build_single(_this: *mut c_void, list: *const c_void, desc: *const XboxBuildDesc, num_postbuild: u32, postbuild: *const XboxPostbuildDesc) {
    hwrt::build_single(list.cast(), desc, num_postbuild, postbuild);
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(...)`.
extern "system" fn build_batched2(_this: *mut c_void, list: *const c_void, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    hwrt::build_batched2(list.cast(), num_descs, descs);
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure(...)`.
extern "system" fn copy_as(_this: *mut c_void, list: *const c_void, dest_va: u64, src_va: u64, mode: u32) {
    hwrt::copy_as(list.cast(), dest_va, src_va, mode);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(...)`.
extern "system" fn rehydrate_batched2(_this: *mut c_void, list: *const c_void, num_descs: u32, descs: *const XboxBuildDesc, src_vas: *const u64) -> i32 {
    hwrt::rehydrate_batched2(list.cast(), num_descs, descs, src_vas)
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatchedX(...)`.
extern "system" fn rehydrate_batched(_this: *mut c_void, list: *const c_void, num_descs: u32, descs: *const XboxBuildDesc) -> i32 {
    hwrt::rehydrate_batched2(list.cast(), num_descs, descs, std::ptr::null())
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureX(...)`: the CPU form; the host
/// rebuilds from the source geometry on the GPU path, nothing to do here.
extern "system" fn rehydrate_cpu(_this: *mut c_void, _device: *const c_void, _desc: *const XboxBuildDesc) -> i32 {
    S_OK
}

/// `XboxBvhBuilder::ValidateRehydrateAccelerationStructureBuildDesc(...)`.
extern "system" fn validate_rehydrate(_this: *mut c_void, _desc: *const XboxBuildDesc) -> i32 {
    S_OK
}

/// `XboxBvhBuilder::CpuValidateResultX(...)`: a debugging aid of the console builder's.
extern "system" fn cpu_validate(_this: *mut c_void, _list: *const c_void, _desc: *const XboxBuildDesc) {}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xboxbvh",
        dlls: &["xboxbvhbuilder.dll"],
        exports: vec![
            HleExport { name: "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z", address: ctor as *const () as usize },
            HleExport { name: "??1XboxBvhBuilder@@QEAA@XZ", address: dtor as *const () as usize },
            HleExport { name: "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z", address: set_64bit_morton as *const () as usize },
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
