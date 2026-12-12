//! umem-caps: everything the driver says about the capabilities umem's memory model rests on, in
//! one run (docs/xuma/umem-conformance-study.md, "Driver facts"). Queries only, plus a few object
//! creations without GPU work (buffers without memory, a host-pointer query, an exported handle),
//! each filed with the validation messages it raised.
//!
//! Run: `umem-caps` (validation: VK_ADD_LAYER_PATH=<vvl dir> VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation).

use ash::vk;
use std::ffi::c_void;
use umem_study::*;

const PLACED_FEATURES: i32 = 1_000_272_000; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT
const PLACED_PROPS: i32 = 1_000_272_001; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT

#[repr(C)]
struct PlacedFeatures {
    s_type: i32,
    p_next: *mut c_void,
    memory_map_placed: vk::Bool32,
    memory_map_range_placed: vk::Bool32,
    memory_unmap_reserve: vk::Bool32,
}
#[repr(C)]
struct PlacedProps {
    s_type: i32,
    p_next: *mut c_void,
    min_placed_memory_map_alignment: u64,
}

fn handle_types() -> Vec<(&'static str, vk::ExternalMemoryHandleTypeFlags)> {
    use vk::ExternalMemoryHandleTypeFlags as H;
    vec![
        ("OPAQUE_WIN32", H::OPAQUE_WIN32),
        ("OPAQUE_WIN32_KMT", H::OPAQUE_WIN32_KMT),
        ("D3D11_TEXTURE", H::D3D11_TEXTURE),
        ("D3D11_TEXTURE_KMT", H::D3D11_TEXTURE_KMT),
        ("D3D12_HEAP", H::D3D12_HEAP),
        ("D3D12_RESOURCE", H::D3D12_RESOURCE),
        ("HOST_ALLOCATION", H::HOST_ALLOCATION_EXT),
        ("HOST_MAPPED_FOREIGN", H::HOST_MAPPED_FOREIGN_MEMORY_EXT),
        ("OPAQUE_FD", H::OPAQUE_FD),
        ("DMA_BUF", H::DMA_BUF_EXT),
    ]
}

fn handle_names(f: vk::ExternalMemoryHandleTypeFlags) -> String {
    let v: Vec<&str> = handle_types().into_iter().filter(|(_, h)| f.contains(*h)).map(|(n, _)| n).collect();
    if v.is_empty() { "-".into() } else { v.join("|") }
}

fn feature_names(f: vk::ExternalMemoryFeatureFlags) -> String {
    let mut v = Vec::new();
    if f.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY) { v.push("DEDICATED_ONLY"); }
    if f.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE) { v.push("EXPORTABLE"); }
    if f.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE) { v.push("IMPORTABLE"); }
    if v.is_empty() { "none".into() } else { v.join("|") }
}

fn flag_sets() -> Vec<(&'static str, vk::BufferCreateFlags)> {
    use vk::BufferCreateFlags as F;
    vec![
        ("plain", F::empty()),
        ("CR", F::DEVICE_ADDRESS_CAPTURE_REPLAY),
        ("SB", F::SPARSE_BINDING),
        ("SB|RES", F::SPARSE_BINDING | F::SPARSE_RESIDENCY),
        ("SB|RES|AL", F::SPARSE_BINDING | F::SPARSE_RESIDENCY | F::SPARSE_ALIASED),
        ("SB|CR", F::SPARSE_BINDING | F::DEVICE_ADDRESS_CAPTURE_REPLAY),
        ("SB|RES|CR", F::SPARSE_BINDING | F::SPARSE_RESIDENCY | F::DEVICE_ADDRESS_CAPTURE_REPLAY),
        ("SB|RES|AL|CR", F::SPARSE_BINDING | F::SPARSE_RESIDENCY | F::SPARSE_ALIASED | F::DEVICE_ADDRESS_CAPTURE_REPLAY),
    ]
}

fn main() {
    let ctx = match Ctx::new() {
        Ok(c) => c,
        Err(e) => {
            println!("FAIL setup: {e}");
            std::process::exit(2);
        }
    };
    unsafe { caps(&ctx) };
}

unsafe fn caps(ctx: &Ctx) {
    let inst = &ctx.instance;
    let pdev = ctx.pdev;

    // ---- identity
    let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut m3 = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut placed_props = PlacedProps { s_type: PLACED_PROPS, p_next: std::ptr::null_mut(), min_placed_memory_map_alignment: 0 };
    let placed_ext = has(&ctx.dev_exts, c"VK_EXT_map_memory_placed");
    let mut pp2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p12).push_next(&mut p11).push_next(&mut m4).push_next(&mut m3);
    if ctx.host_ptr.is_some() {
        pp2 = pp2.push_next(&mut hp);
    }
    if placed_ext {
        placed_props.p_next = pp2.p_next;
        pp2.p_next = &mut placed_props as *mut _ as *mut c_void;
    }
    inst.get_physical_device_properties2(pdev, &mut pp2);
    let l = ctx.props.limits;
    let sp = ctx.props.sparse_properties;
    println!("== DEVICE");
    println!("name: {}", ctx.device_name());
    println!("api: {}.{}.{}  driver version: {:#x}", vk::api_version_major(ctx.props.api_version), vk::api_version_minor(ctx.props.api_version), vk::api_version_patch(ctx.props.api_version), ctx.props.driver_version);
    println!(
        "driver: {:?} {} / {}",
        p12.driver_id,
        p12.driver_name_as_c_str().unwrap_or_default().to_string_lossy(),
        p12.driver_info_as_c_str().unwrap_or_default().to_string_lossy()
    );
    println!("LUID valid: {}  LUID: {:02x?}", p11.device_luid_valid == vk::TRUE, p11.device_luid);

    println!();
    println!("== EXTENSIONS OF INTEREST");
    for e in [
        "VK_EXT_map_memory_placed",
        "VK_EXT_external_memory_host",
        "VK_KHR_external_memory_win32",
        "VK_KHR_external_memory_fd",
        "VK_EXT_external_memory_dma_buf",
        "VK_KHR_win32_keyed_mutex",
        "VK_EXT_pageable_device_local_memory",
        "VK_EXT_memory_priority",
        "VK_EXT_memory_budget",
        "VK_AMD_memory_overallocation_behavior",
        "VK_EXT_device_address_binding_report",
        "VK_EXT_descriptor_buffer",
        "VK_EXT_device_generated_commands",
        "VK_KHR_maintenance5",
        "VK_KHR_maintenance6",
        "VK_KHR_maintenance7",
        "VK_KHR_maintenance8",
        "VK_KHR_maintenance9",
        "VK_KHR_device_address_commands",
        "VK_EXT_external_memory_acquire_unmodified",
        "VK_KHR_external_semaphore_win32",
        "VK_EXT_host_image_copy",
    ] {
        let c = std::ffi::CString::new(e).unwrap();
        println!("{:3} {e}", if has(&ctx.dev_exts, &c) { "yes" } else { "no" });
    }
    println!("all device extensions ({}): {}", ctx.dev_exts.len(), ctx.dev_exts.join(" "));

    println!();
    println!("== LIMITS AND PROPERTIES");
    println!("maxBufferSize (maintenance4): {:#x} ({} MiB)", m4.max_buffer_size, m4.max_buffer_size / MIB);
    println!("maxMemoryAllocationSize (maintenance3): {:#x} ({} MiB)", m3.max_memory_allocation_size, m3.max_memory_allocation_size / MIB);
    println!("maxMemoryAllocationCount: {}", l.max_memory_allocation_count);
    println!("sparseAddressSpaceSize: {:#x} ({} GiB)", l.sparse_address_space_size, l.sparse_address_space_size / GIB);
    println!("bufferImageGranularity: {:#x}", l.buffer_image_granularity);
    println!("maxStorageBufferRange: {:#x}  maxUniformBufferRange: {:#x}  maxTexelBufferElements: {:#x}", l.max_storage_buffer_range, l.max_uniform_buffer_range, l.max_texel_buffer_elements);
    println!("maxVertexInputBindingStride: {}  maxVertexInputAttributeOffset: {}", l.max_vertex_input_binding_stride, l.max_vertex_input_attribute_offset);
    println!("minMemoryMapAlignment: {:#x}  nonCoherentAtomSize: {:#x}", l.min_memory_map_alignment, l.non_coherent_atom_size);
    println!("minImportedHostPointerAlignment: {:#x}", hp.min_imported_host_pointer_alignment);
    println!(
        "sparse properties: residencyStandard2DBlockShape={} residencyAlignedMipSize={} residencyNonResidentStrict={}",
        sp.residency_standard2_d_block_shape, sp.residency_aligned_mip_size, sp.residency_non_resident_strict
    );
    if placed_ext {
        println!("minPlacedMemoryMapAlignment: {:#x}", placed_props.min_placed_memory_map_alignment);
    }

    println!();
    println!("== FEATURES");
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut pf = PlacedFeatures { s_type: PLACED_FEATURES, p_next: std::ptr::null_mut(), memory_map_placed: 0, memory_map_range_placed: 0, memory_unmap_reserve: 0 };
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
    if placed_ext {
        pf.p_next = f2.p_next;
        f2.p_next = &mut pf as *mut _ as *mut c_void;
    }
    inst.get_physical_device_features2(pdev, &mut f2);
    let f = f2.features;
    println!(
        "sparseBinding={} sparseResidencyBuffer={} sparseResidencyAliased={} vertexPipelineStoresAndAtomics={} shaderInt64={}",
        f.sparse_binding, f.sparse_residency_buffer, f.sparse_residency_aliased, f.vertex_pipeline_stores_and_atomics, f.shader_int64
    );
    println!(
        "bufferDeviceAddress={} captureReplay={} multiDevice={} timelineSemaphore={} maintenance4={}",
        f12.buffer_device_address, f12.buffer_device_address_capture_replay, f12.buffer_device_address_multi_device, f12.timeline_semaphore, f13.maintenance4
    );
    if placed_ext {
        println!("memoryMapPlaced={} memoryMapRangePlaced={} memoryUnmapReserve={}", pf.memory_map_placed, pf.memory_map_range_placed, pf.memory_unmap_reserve);
    } else {
        println!("VK_EXT_map_memory_placed: not exposed (no placed CPU mapping of Vulkan memory)");
    }

    println!();
    println!("== MEMORY");
    for h in 0..ctx.mem_props.memory_heap_count {
        let hh = ctx.mem_props.memory_heaps[h as usize];
        println!("heap {h}: {} MiB {:?}", hh.size / MIB, hh.flags);
    }
    for t in 0..ctx.mem_props.memory_type_count {
        let tt = ctx.mem_props.memory_types[t as usize];
        println!("type {t}: heap {} {:?}", tt.heap_index, tt.property_flags);
    }
    println!();
    println!("== QUEUE FAMILIES");
    for (i, q) in inst.get_physical_device_queue_family_properties(pdev).iter().enumerate() {
        println!("family {i}: {:?} x{}", q.queue_flags, q.queue_count);
    }

    // ---- external buffer matrix
    println!();
    println!("== EXTERNAL BUFFER PROPERTIES (vkGetPhysicalDeviceExternalBufferProperties)");
    println!("handle | create flags | usage -> features ; exportFromImported ; compatible");
    let usages: [(&str, vk::BufferUsageFlags); 3] = [
        ("title", title_usage()),
        ("xfer", vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST),
        ("storage+bda", vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
    ];
    for (hn, h) in handle_types() {
        for (fname, fl) in flag_sets() {
            for (un, u) in usages {
                let info = vk::PhysicalDeviceExternalBufferInfo::default().flags(fl).usage(u).handle_type(h);
                let mut out = vk::ExternalBufferProperties::default();
                inst.get_physical_device_external_buffer_properties(pdev, &info, &mut out);
                let m = out.external_memory_properties;
                println!(
                    "{hn:20} | {fname:13} | {un:11} -> {} ; {} ; {}",
                    feature_names(m.external_memory_features),
                    handle_names(m.export_from_imported_handle_types),
                    handle_names(m.compatible_handle_types)
                );
            }
        }
    }

    // ---- external image matrix (images over title pages, `bind_image_pages`)
    println!();
    println!("== EXTERNAL IMAGE PROPERTIES (R8G8B8A8_UNORM 2D, sampled|storage|transfer)");
    let iflags: [(&str, vk::ImageCreateFlags); 2] = [
        ("plain", vk::ImageCreateFlags::empty()),
        ("SB|RES|AL", vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY | vk::ImageCreateFlags::SPARSE_ALIASED),
    ];
    for (hn, h) in handle_types() {
        for (tn, tiling) in [("LINEAR", vk::ImageTiling::LINEAR), ("OPTIMAL", vk::ImageTiling::OPTIMAL)] {
            for (fname, fl) in iflags {
                let mut ext = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(h);
                let info = vk::PhysicalDeviceImageFormatInfo2::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .ty(vk::ImageType::TYPE_2D)
                    .tiling(tiling)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                    .flags(fl)
                    .push_next(&mut ext);
                let mut eout = vk::ExternalImageFormatProperties::default();
                let mut out = vk::ImageFormatProperties2::default().push_next(&mut eout);
                let r = inst.get_physical_device_image_format_properties2(pdev, &info, &mut out);
                let m = eout.external_memory_properties;
                println!(
                    "{hn:20} | {tn:7} | {fname:9} -> {} ; {} ; {} ; {}",
                    match r { Ok(()) => "ok".to_string(), Err(e) => format!("{e}") },
                    feature_names(m.external_memory_features),
                    handle_names(m.export_from_imported_handle_types),
                    handle_names(m.compatible_handle_types)
                );
            }
        }
    }

    // ---- objects
    println!();
    println!("== OBJECTS (creation only, no GPU work)");
    let dev = &ctx.device;
    let sizes = [m4.max_buffer_size, 2 * GIB, 4 * GIB, 16 * GIB, 32 * GIB];
    let mut cr_next = BIAS + 0x100_0000_0000; // away from the title window's addresses
    for &size in &sizes {
        for (fname, fl) in [
            ("plain", vk::BufferCreateFlags::empty()),
            ("SB|RES|AL", vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY | if ctx.aliased { vk::BufferCreateFlags::SPARSE_ALIASED } else { vk::BufferCreateFlags::empty() }),
            ("SB|RES|AL|CR", vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY | if ctx.aliased { vk::BufferCreateFlags::SPARSE_ALIASED } else { vk::BufferCreateFlags::empty() }),
        ] {
            let name = format!("buffer {:#x} {fname}", size);
            step(&name);
            let cr = fl.contains(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY);
            let want = cr_next;
            let mut cap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(want);
            let mut ci = vk::BufferCreateInfo::default().size(size).usage(title_usage()).flags(fl);
            if cr {
                ci = ci.push_next(&mut cap);
                cr_next += 0x10_0000_0000 * 4; // 64 GiB apart
            }
            match dev.create_buffer(&ci, None) {
                Ok(b) => {
                    let req = dev.get_buffer_memory_requirements(b);
                    let da = dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b));
                    println!(
                        "{name}: created; requirements size {:#x} align {:#x} types {:#x}; address {da:#x}{}",
                        req.size,
                        req.alignment,
                        req.memory_type_bits,
                        if cr { format!(" (asked {want:#x}: {})", if da == want { "exact" } else { "MOVED" }) } else { String::new() }
                    );
                    dev.destroy_buffer(b, None);
                }
                Err(e) => println!("{name}: {e}"),
            }
            print_messages(&name);
        }
    }

    // A sparse window that declares the host-allocation handle type (what 02731 asks), and the
    // other Windows handle types: the driver's answer and the validation layer's.
    for (hn, h) in handle_types().into_iter().take(7) {
        let name = format!("sparse 2 GiB buffer declaring {hn}");
        step(&name);
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(h);
        let ci = vk::BufferCreateInfo::default()
            .size(2 * GIB)
            .usage(title_usage())
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
            .push_next(&mut ext);
        match dev.create_buffer(&ci, None) {
            Ok(b) => {
                println!("{name}: created by the driver");
                dev.destroy_buffer(b, None);
            }
            Err(e) => println!("{name}: {e}"),
        }
        print_messages(&name);
    }

    host_pointer_and_handles(ctx);
}

#[cfg(windows)]
unsafe fn host_pointer_and_handles(ctx: &Ctx) {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::*;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let dev = &ctx.device;
    let size = 64 * MIB;

    // Memory types a host pointer can be imported as: private memory and a section view.
    if let Some(hp) = &ctx.host_ptr {
        step("host pointer types");
        let p = VirtualAlloc(std::ptr::null(), size as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        let r = (hp.fp().get_memory_host_pointer_properties_ext)(dev.handle(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT, p, &mut props);
        println!("host pointer (VirtualAlloc): {r:?} memoryTypeBits {:#x}", props.memory_type_bits);
        VirtualFree(p, 0, MEM_RELEASE);
        let sec = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, (size >> 32) as u32, size as u32, std::ptr::null());
        let view = MapViewOfFile3(sec, GetCurrentProcess(), std::ptr::null(), 0, size as usize, 0, PAGE_READWRITE, std::ptr::null_mut(), 0);
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        let r = (hp.fp().get_memory_host_pointer_properties_ext)(dev.handle(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT, view.Value, &mut props);
        println!("host pointer (section view): {r:?} memoryTypeBits {:#x}", props.memory_type_bits);
        for t in 0..ctx.mem_props.memory_type_count {
            if props.memory_type_bits & (1 << t) != 0 {
                println!("  importable as type {t}: {:?}", ctx.mem_props.memory_types[t as usize].property_flags);
            }
        }
        // A section handle given to the driver as an opaque Win32 handle (not a handle of its own).
        if let Some(w) = &ctx.win32 {
            step("section handle as OPAQUE_WIN32");
            let mut hprops = vk::MemoryWin32HandlePropertiesKHR::default();
            let r = (w.fp().get_memory_win32_handle_properties_khr)(dev.handle(), vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32, sec as isize, &mut hprops);
            println!("vkGetMemoryWin32HandlePropertiesKHR(section handle, OPAQUE_WIN32): {r:?} types {:#x}", hprops.memory_type_bits);
            print_messages("section handle as OPAQUE_WIN32");
        }
        UnmapViewOfFile(view);
        CloseHandle(sec);
        print_messages("host pointer types");
    }

    // Vulkan memory exported as Win32 handles: can the OS map such a handle at a chosen address?
    let Some(w) = &ctx.win32 else {
        println!("VK_KHR_external_memory_win32 absent: export probe skipped");
        return;
    };
    for (hn, h) in [("OPAQUE_WIN32", vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32), ("OPAQUE_WIN32_KMT", vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32_KMT)] {
        let name = format!("export {hn}");
        step(&name);
        let info = vk::PhysicalDeviceExternalBufferInfo::default().usage(title_usage()).handle_type(h);
        let mut out = vk::ExternalBufferProperties::default();
        ctx.instance.get_physical_device_external_buffer_properties(ctx.pdev, &info, &mut out);
        let dedicated = out.external_memory_properties.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY);
        let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default().handle_types(h);
        let buffer = match dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(title_usage()).push_next(&mut ext_buf), None) {
            Ok(b) => b,
            Err(e) => {
                println!("{name}: buffer: {e}");
                continue;
            }
        };
        let req = dev.get_buffer_memory_requirements(buffer);
        let Some(ty) = ctx.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, vk::MemoryPropertyFlags::empty()) else {
            println!("{name}: no host-visible type");
            dev.destroy_buffer(buffer, None);
            continue;
        };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(h);
        let mut ded = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let mut ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut export);
        if dedicated {
            ai = ai.push_next(&mut ded);
        }
        let memory = match dev.allocate_memory(&ai, None) {
            Ok(m) => m,
            Err(e) => {
                println!("{name}: allocate: {e}");
                dev.destroy_buffer(buffer, None);
                continue;
            }
        };
        let mut handle: isize = 0;
        let r = (w.fp().get_memory_win32_handle_khr)(dev.handle(), &vk::MemoryGetWin32HandleInfoKHR::default().memory(memory).handle_type(h), &mut handle);
        println!("{name}: host-visible type {ty}, dedicated-only {dedicated}: handle {r:?} {handle:#x}");
        if r == vk::Result::SUCCESS && handle != 0 {
            let view = MapViewOfFile3(handle as _, GetCurrentProcess(), std::ptr::null(), 0, size as usize, 0, PAGE_READWRITE, std::ptr::null_mut(), 0);
            if view.Value.is_null() {
                println!("  MapViewOfFile3 on the exported handle: refused, error {}", GetLastError());
            } else {
                println!("  MapViewOfFile3 on the exported handle: MAPPED at {:p} (the OS sees a section)", view.Value);
                UnmapViewOfFile(view);
            }
            if h == vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32 {
                CloseHandle(handle as _);
            }
        }
        dev.free_memory(memory, None);
        dev.destroy_buffer(buffer, None);
        print_messages(&name);
    }
}

#[cfg(not(windows))]
unsafe fn host_pointer_and_handles(_ctx: &Ctx) {
    println!("host pointer and Win32 handle probes: Windows only");
}
