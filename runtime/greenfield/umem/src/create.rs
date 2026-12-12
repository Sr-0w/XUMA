//! Memory creation (`Memory::new`): the Vulkan instance and device, the memory types and the
//! title window.

use super::*;

impl Memory {
    pub fn new(cfg: Config) -> Result<Memory> {
        unsafe {
            let entry = os::load_entry()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            // full_features (a renderer on this device): the surface extensions too, so it can present.
            let iexts_avail = entry.enumerate_instance_extension_properties(None).unwrap_or_default();
            let ihas = |n: &std::ffi::CStr| iexts_avail.iter().any(|e| e.extension_name_as_c_str().map(|x| x == n).unwrap_or(false));
            let mut iexts = vec![];
            if cfg.full_features {
                for n in os::instance_surface_exts() {
                    if ihas(n) { iexts.push(n.as_ptr()); }
                }
            }
            // The bind log names every VA range the device maps (bindlog.rs, VK_EXT_device_address_binding_report).
            let surface = !iexts.is_empty();
            let va_report = bindlog::on() && ihas(ash::ext::debug_utils::NAME);
            // `VKB_NAME_PIPELINES=1` (debug): objects named for profilers (RGP), `objnames.rs`.
            let names = crate::objnames::requested() && ihas(ash::ext::debug_utils::NAME);
            if va_report || names { iexts.push(ash::ext::debug_utils::NAME.as_ptr()); }
            // `XUMA_VK_VALIDATION` (diagnostics): the Khronos validation layer, its messages counted
            // and each logged once (validation.rs).
            let validation = crate::validation::checked().map_err(Error::Setup)?;
            let layer_settings = match validation {
                Some(_) => crate::validation::prepare(&entry, &mut iexts).map_err(Error::Setup)?,
                None => false,
            };
            let layers = [crate::validation::LAYER.as_ptr()];
            let settings = crate::validation::settings(validation.unwrap_or_default());
            let mut settings_ci = vk::LayerSettingsCreateInfoEXT::default().settings(&settings);
            let mut messenger_ci = crate::validation::messenger_info();
            let mut ici = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&iexts);
            if validation.is_some() {
                ici = ici.enabled_layer_names(&layers).push_next(&mut messenger_ci);
                if layer_settings { ici = ici.push_next(&mut settings_ci); }
            }
            let instance = entry.create_instance(&ici, None)?;
            if validation.is_some() { crate::validation::attach(&entry, &instance); }
            if va_report { bindlog::attach(&entry, &instance); }
            let pdevs = instance.enumerate_physical_devices()?;
            let pdev = match cfg.device_index {
                Some(i) => *pdevs.get(i).ok_or(Error::Setup("no such device".into()))?,
                None => *pdevs.iter().find(|p| instance.get_physical_device_properties(**p).device_type
                    == vk::PhysicalDeviceType::DISCRETE_GPU).ok_or(Error::Setup("no discrete GPU".into()))?,
            };
            let avail = instance.enumerate_device_extension_properties(pdev)?;
            let has = |n: &std::ffi::CStr| avail.iter().any(|e| e.extension_name_as_c_str().map(|x| x == n).unwrap_or(false));
            let mut exts = vec![];
            {
                if !has(ash::ext::external_memory_host::NAME) {
                    return Err(Error::Setup("missing device extension \"VK_EXT_external_memory_host\"".into()));
                }
                exts.push(ash::ext::external_memory_host::NAME.as_ptr());
            }
            let has_budget = has(ash::ext::memory_budget::NAME);
            if has_budget { exts.push(ash::ext::memory_budget::NAME.as_ptr()); }
            let va_report = va_report && has(ash::ext::device_address_binding_report::NAME);
            if va_report { exts.push(ash::ext::device_address_binding_report::NAME.as_ptr()); }
            let mut vaf = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default().report_address_binding(va_report);
            let qf = instance.get_physical_device_queue_family_properties(pdev).iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER)
                    || q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or(Error::Setup("no graphics queue".into()))? as u32;
            let mut sup12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut sup = vk::PhysicalDeviceFeatures2::default().push_next(&mut sup12);
            instance.get_physical_device_features2(pdev, &mut sup);
            let sparse_ok = {
                let f = instance.get_physical_device_features(pdev);
                f.sparse_binding == vk::TRUE && f.sparse_residency_buffer == vk::TRUE
            };
            let capture_replay = sup12.buffer_device_address_capture_replay == vk::TRUE;
            // Timeline semaphores: sparse binds are ordered on the GPU (`binds`).
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true)
                .buffer_device_address_capture_replay(capture_replay).timeline_semaphore(true);
            let prio = [1.0f32];
            let prio2 = [1.0f32, 1.0f32];
            let qfs = instance.get_physical_device_queue_family_properties(pdev);
            // Binds go through their own queue (a compute family if there is one),
            // so they never need the caller's queue.
            let bind_qf = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
                && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)).map(|i| i as u32);
            // The caller's family gives a second queue for presents (`present_queue`) where it has one.
            // A present queue must take graphics work: overlays that draw into the swapchain at the
            // present (RTSS, Steam, OBS, Discord) record their draws on the queue the present names, and
            // graphics commands on a compute queue fault the GPU (vk430-vk433: a read of address 0 at the
            // first presents, the device lost, whenever an overlay drew).
            let two_main = qfs[qf as usize].queue_count >= 2;
            let mut qci = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(if two_main { &prio2 } else { &prio })];
            if let Some(b) = bind_qf {
                qci.push(vk::DeviceQueueCreateInfo::default().queue_family_index(b).queue_priorities(&prio));
            }
            let feats = vk::PhysicalDeviceFeatures::default()
                .sparse_binding(sparse_ok).sparse_residency_buffer(sparse_ok);
            let device = if cfg.full_features {
                let mut g11 = vk::PhysicalDeviceVulkan11Features::default();
                let mut g12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut g13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
                let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
                let mut quad = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
                let mut maxrec = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
                let mut rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
                let mut descbuf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
                let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
                let mut minlod = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
                let mut interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
                let mut depth_clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
                let mut border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
                let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
                let mut mprio = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
                let mut unused = vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
                let mut exts = exts.clone();
                let mut g2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut g11).push_next(&mut g12).push_next(&mut g13);
                if has(ash::ext::mesh_shader::NAME) { exts.push(ash::ext::mesh_shader::NAME.as_ptr()); g2 = g2.push_next(&mut mesh); }
                if has(ash::khr::fragment_shader_barycentric::NAME) { exts.push(ash::khr::fragment_shader_barycentric::NAME.as_ptr()); g2 = g2.push_next(&mut bary); }
                if has(ash::khr::shader_quad_control::NAME) { exts.push(ash::khr::shader_quad_control::NAME.as_ptr()); g2 = g2.push_next(&mut quad); }
                if has(ash::khr::shader_maximal_reconvergence::NAME) { exts.push(ash::khr::shader_maximal_reconvergence::NAME.as_ptr()); g2 = g2.push_next(&mut maxrec); }
                if has(ash::khr::swapchain::NAME) && surface { exts.push(ash::khr::swapchain::NAME.as_ptr()); }
                if has(ash::ext::descriptor_buffer::NAME) { exts.push(ash::ext::descriptor_buffer::NAME.as_ptr()); g2 = g2.push_next(&mut descbuf); }
                // (Its nullDescriptor: a vertex slot the title left unbound is bound to no buffer and
                // reads zero, `null_descriptor`.)
                let null_ok = has(ash::ext::robustness2::NAME) && {
                    let mut f = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
                    instance.get_physical_device_features2(pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f));
                    f.null_descriptor == vk::TRUE
                };
                NULL_DESCRIPTOR.store(null_ok, std::sync::atomic::Ordering::Relaxed);
                if has(ash::ext::robustness2::NAME) { exts.push(ash::ext::robustness2::NAME.as_ptr()); g2 = g2.push_next(&mut rob2); }
                // Sized index buffer binds (vkCmdBindIndexBuffer2KHR), as vkd3d-proton requires it (device.c:2653):
                // without a size an index view reads on to its buffer object's end (spans review #6).
                if has(ash::khr::maintenance5::NAME) { exts.push(ash::khr::maintenance5::NAME.as_ptr()); g2 = g2.push_next(&mut m5); }
                // ResourceMinLODClamp of texture SRVs (VkImageViewMinLodCreateInfoEXT), as vkd3d-proton maps it
                // (resource.c vkd3d_setup_texture_view): streamed textures clamp sampling above levels not loaded yet.
                if has(ash::ext::image_view_min_lod::NAME) { exts.push(ash::ext::image_view_min_lod::NAME.as_ptr()); g2 = g2.push_next(&mut minlod); }
                // Fragment shader interlock: rasterizer ordered views (`xuma-vkshader` makes the console's
                // ordered sections into them, the hair cards), as vkd3d-proton enables it (device.c:133, 1587) and
                // reports ROVs with pixel and sample interlock (device.c:9306).
                if has(ash::ext::fragment_shader_interlock::NAME) { exts.push(ash::ext::fragment_shader_interlock::NAME.as_ptr()); g2 = g2.push_next(&mut interlock); }
                // Conservative rasterization (D3D12 ConservativeRaster), as vkd3d-proton enables it (device.c:112) and
                // applies it per pipeline (state.c:3757-3770). No feature struct.
                if has(ash::ext::conservative_rasterization::NAME) { exts.push(ash::ext::conservative_rasterization::NAME.as_ptr()); }
                // Depth clip apart from depth clamp (D3D12 DepthClipEnable; D3D always clamps), as vkd3d-proton
                // enables it (device.c) and applies it per pipeline (state.c:3772-3782).
                if has(ash::ext::depth_clip_enable::NAME) { exts.push(ash::ext::depth_clip_enable::NAME.as_ptr()); g2 = g2.push_next(&mut depth_clip); }
                // Border colours other than the three standard ones (heap samplers' BorderColor), as vkd3d-proton
                // (resource.c:8505-8540, without format).
                if has(ash::ext::custom_border_color::NAME) { exts.push(ash::ext::custom_border_color::NAME.as_ptr()); g2 = g2.push_next(&mut border); }
                // The pipelines' fixed-function state set per draw (vkback pipestate.rs `FixedDyn`,
                // docs/xuma/pipeline-compile.md): one pipeline per shaders and attachment formats,
                // not one per rasterizer, depth-stencil and blend description.
                if has(ash::ext::extended_dynamic_state3::NAME) { exts.push(ash::ext::extended_dynamic_state3::NAME.as_ptr()); g2 = g2.push_next(&mut eds3); }
                // Passes and pipelines whose attachments differ where one side has none, as the
                // title's do (a pipeline state's target formats against the targets bound: a target
                // bound that the state does not name, or named and not bound, takes no writes; the
                // counts may differ). Without it each such draw is invalid usage
                // (VUID-vkCmdDraw-colorAttachmentCount-06179, -dynamicRenderingUnusedAttachments-08912/08913/08916).
                let unused_ok = has(ash::ext::dynamic_rendering_unused_attachments::NAME) && {
                    let mut f = vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
                    instance.get_physical_device_features2(pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f));
                    f.dynamic_rendering_unused_attachments == vk::TRUE
                };
                UNUSED_ATTACHMENTS.store(unused_ok, std::sync::atomic::Ordering::Relaxed);
                if unused_ok { exts.push(ash::ext::dynamic_rendering_unused_attachments::NAME.as_ptr()); g2 = g2.push_next(&mut unused); }
                // Allocation priorities by the budget's account (budget.rs `priority`, larp City's
                // residency tiers): with VRAM at its limit, the OS pages the low ones out first.
                let prio_ok = has(ash::ext::memory_priority::NAME) && {
                    let mut f = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
                    instance.get_physical_device_features2(pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f));
                    f.memory_priority == vk::TRUE
                };
                if prio_ok { exts.push(ash::ext::memory_priority::NAME.as_ptr()); g2 = g2.push_next(&mut mprio); }
                // Compute derivatives in mesh and task programs (VK_KHR_compute_shader_derivatives, its
                // linear group): a console mesh program's quad is threads 4n..4n+3 of its group, and
                // its translation reads such quads through quad operations, whose host grouping in a
                // mesh program only the linear derivative group fixes (render gfx.rs `Raster`).
                // (ash 0.38 has the NV structure only: the KHR feature structure is its alias.)
                let mut derivs = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
                if crate::derivatives_offered(&instance, pdev) { exts.push(crate::COMPUTE_SHADER_DERIVATIVES.as_ptr()); g2 = g2.push_next(&mut derivs); }
                // 64-bit image atomics (the console's `image_atomic_umax` with dmask 0x3: a 64-bit
                // texel, Int64ImageEXT in the translation), as vkd3d-proton enables it.
                let mut image_int64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
                if has(ash::ext::shader_image_atomic_int64::NAME) { exts.push(ash::ext::shader_image_atomic_int64::NAME.as_ptr()); g2 = g2.push_next(&mut image_int64); }
                crate::budget::MEMORY_PRIORITY.store(prio_ok, std::sync::atomic::Ordering::Relaxed);
                // Pass E (`XUMA_HW_RT=1`, off by default): hardware ray tracing. Acceleration
                // structures (built by vkback `hwrt.rs` from the title's builder calls) and ray queries
                // (the translator's lifted traversal loops: SPV_KHR_ray_query). Only with the switch:
                // off, the device is created as before.
                let mut accel_f = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
                let mut rq_f = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
                // The hit triangle's vertices read from the bottom level the query hit (G2 step 3:
                // the lift gives the title's code the real vertices; the structures are built with
                // ALLOW_DATA_ACCESS, vkback hwrt.rs).
                let mut pos_f = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default();
                if hw_rt_requested() && has(ash::khr::acceleration_structure::NAME) && has(ash::khr::ray_query::NAME) && has(ash::khr::deferred_host_operations::NAME) {
                    exts.push(ash::khr::acceleration_structure::NAME.as_ptr());
                    exts.push(ash::khr::ray_query::NAME.as_ptr());
                    exts.push(ash::khr::deferred_host_operations::NAME.as_ptr());
                    g2 = g2.push_next(&mut accel_f).push_next(&mut rq_f);
                    if has(ash::khr::ray_tracing_position_fetch::NAME) {
                        exts.push(ash::khr::ray_tracing_position_fetch::NAME.as_ptr());
                        g2 = g2.push_next(&mut pos_f);
                    }
                }
                // Every queried feature stays on, robustBufferAccess included: robustBufferAccess2 requires it
                // (VUID-VkPhysicalDeviceRobustness2FeaturesEXT-robustBufferAccess2-04000), and vkd3d-proton
                // enables both (device.c:2625 requires robustness2; it never turns robustBufferAccess off).
                // Device memory by owner (UMEM_MEMREPORT=1, diagnostics; memreport.rs): full_features devices only.
                let report = memreport::enabled() && has(ash::ext::device_memory_report::NAME) && {
                    let mut f = vk::PhysicalDeviceDeviceMemoryReportFeaturesEXT::default();
                    instance.get_physical_device_features2(pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f));
                    f.device_memory_report == vk::TRUE
                };
                let mut report_f = vk::PhysicalDeviceDeviceMemoryReportFeaturesEXT::default();
                // The GPU's own account of a device loss (faulting addresses, VK_EXT_device_fault): `fault_report`.
                let mut fault_f = vk::PhysicalDeviceFaultFeaturesEXT::default();
                if has(ash::ext::device_fault::NAME) { exts.push(ash::ext::device_fault::NAME.as_ptr()); g2 = g2.push_next(&mut fault_f); }
                // Device-generated commands: ExecuteIndirect's multi-argument signatures (per-command
                // root constants and views, vertex and index buffers before the draw or dispatch).
                // (Bindings generated from Khronos' registry, `vkext_dgc`: ash 0.38 predates the
                // extension; its structure goes into the chain by hand.)
                let mut dgc_f = crate::vkext_dgc::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT::default();
                let dgc = has(crate::vkext_dgc::NAME);
                if dgc {
                    exts.push(crate::vkext_dgc::NAME.as_ptr());
                    dgc_f.p_next = g2.p_next;
                    g2.p_next = (&mut dgc_f as *mut crate::vkext_dgc::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT).cast();
                }
                // Copies between a depth or stencil aspect and a colour image of the same texel size
                // (VK_KHR_maintenance8): the colour twins of depth planes (xuma-render twin.rs) are
                // copied into each other directly. Bindings generated from the registry (`vkext_m8`).
                let mut m8_f = crate::vkext_m8::PhysicalDeviceMaintenance8FeaturesKHR::default();
                let m8 = has(crate::vkext_m8::NAME);
                if m8 {
                    exts.push(crate::vkext_m8::NAME.as_ptr());
                    m8_f.p_next = g2.p_next;
                    g2.p_next = (&mut m8_f as *mut crate::vkext_m8::PhysicalDeviceMaintenance8FeaturesKHR).cast();
                }
                // GPU breadcrumbs (`VKB_BREADCRUMB=1`, diagnostics; vkback crumbs.rs): markers written
                // at the start and end of each draw/dispatch name the ops in flight at a device loss.
                if breadcrumbs_requested() && has(ash::amd::buffer_marker::NAME) {
                    exts.push(ash::amd::buffer_marker::NAME.as_ptr());
                    BUFFER_MARKER.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                if report { exts.push(ash::ext::device_memory_report::NAME.as_ptr()); g2 = g2.push_next(&mut report_f); }
                instance.get_physical_device_features2(pdev, &mut g2);
                crate::features::drop_unmet((&mut g2 as *mut vk::PhysicalDeviceFeatures2<'_>).cast());
                DEVICE_GENERATED_COMMANDS.store(dgc && dgc_f.device_generated_commands == vk::TRUE, std::sync::atomic::Ordering::Relaxed);
                MAINTENANCE8.store(m8 && m8_f.maintenance8 == vk::TRUE, std::sync::atomic::Ordering::Relaxed);
                let mut report_ci = vk::DeviceDeviceMemoryReportCreateInfoEXT::default().pfn_user_callback(Some(memreport::callback));
                crate::set_enabled_extensions(&exts);
                let mut dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&exts).push_next(&mut g2);
                if va_report { dci = dci.push_next(&mut vaf); }
                if report { dci = dci.push_next(&mut report_ci); }
                instance.create_device(pdev, &dci, None)?
            } else {
                crate::set_enabled_extensions(&exts);
                let mut dci = vk::DeviceCreateInfo::default()
                    .enabled_features(&feats).queue_create_infos(&qci).enabled_extension_names(&exts).push_next(&mut f12);
                if va_report { dci = dci.push_next(&mut vaf); }
                instance.create_device(pdev, &dci, None)?
            };
            if names { crate::objnames::attach(&instance, &device); }
            let mut ext = os::create_ext_dev(&instance, &device);

            if !(sparse_ok && capture_replay) {
                return Err(Error::Setup("umem needs sparse binding + capture replay (the title windows)".into()));
            }
            let sparse_queue = match bind_qf {
                Some(b) => device.get_device_queue(b, 0),
                None => return Err(Error::Setup("no queue family for sparse binds".into())),
            };
            let present_queue = two_main.then(|| (device.get_device_queue(qf, 1), qf));
            let order = binds::Order::new(&device)?;
            let mp = instance.get_physical_device_memory_properties(pdev);
            type F = vk::MemoryPropertyFlags;
            let find = |want: F, not: F| (0..mp.memory_type_count).find(|&i| {
                let f = mp.memory_types[i as usize].property_flags;
                f.contains(want) && !f.intersects(not)
            });
            let types = [
                find(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, F::HOST_CACHED),
                find(F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, F::DEVICE_LOCAL),
                find(F::HOST_VISIBLE | F::HOST_COHERENT, F::DEVICE_LOCAL | F::HOST_CACHED),
            ];
            // Before the first allocation (the import probe): every allocation is booked.
            budget::register_device(&instance, pdev, &device, has_budget, true);
            os::probe_device(&device, &mut ext, &types);
            let heaps = types.map(|t| t.map(|t| mp.memory_types[t as usize].heap_index).unwrap_or(0));
            let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p11 = vk::PhysicalDeviceMaintenance3Properties::default();
            let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut m4);
            {
                p2 = p2.push_next(&mut host_props);
            }
            instance.get_physical_device_properties2(pdev, &mut p2);
            if host_props.min_imported_host_pointer_alignment == 0
                || host_props.min_imported_host_pointer_alignment > os::WIN_GRAN
            {
                return Err(Error::Setup(format!(
                    "VK_EXT_external_memory_host min alignment {} exceeds 64 KiB",
                    host_props.min_imported_host_pointer_alignment
                )));
            }
            // A window is one buffer: no larger than maxBufferSize (VUID-VkBufferCreateInfo-size-06409).
            if m4.max_buffer_size < WIN_SIZE {
                return Err(Error::Setup(format!("maxBufferSize {:#x} is below umem's window of {WIN_SIZE:#x}", m4.max_buffer_size)));
            }
            let max_bo = cfg.max_bo.min(p11.max_memory_allocation_size) / PAGE * PAGE;
            let mem = Memory {
                cfg, _entry: entry, instance, pdev, device, ext, queue_family: qf, has_budget, capture_replay, sparse_queue, present_queue, order, device_bias: 0.into(),
                types, heaps, max_bo, lookup: Lookup::new(), state: Mutex::new(State::new()), idle: Condvar::new(),
                held: Default::default(), used: Default::default(), host_cache: HostCache::new(), seam_pub: seams::Published::new(),
            };
            // The title windows take their fixed device addresses (capture/replay) before anything else
            // of ours is placed in the device's address space: made later, on first use, the driver
            // could have put another object there (vk155: window 2 refused with ERROR_UNKNOWN mid-run,
            // a page mapping failed and the title stopped). A refusal now is a setup error, said at start.
            if mem.capture_replay {
                let mut st = mem.lock_state();
                mem.window(&mut st, 0)?;
            }
            // The one declared deviation (CONTRACTS C1, VUID-VkSparseMemoryBind-memory-02731): title
            // memory both the CPU and the GPU see is host memory bound sparse, which the driver does
            // not report compatible with sparse buffers but implements. It is proven here, on this
            // device, before any title page depends on it: a refusal stops the start.
            if let Err(e) = os::probe_host_sparse(&mem) {
                crate::loud::fail("C1: host memory bound sparse does not show the same bytes to the CPU and the GPU", || format!("umem: start-up probe: {e}"));
                return Err(Error::Setup(format!("the host-memory sparse probe failed: {e}")));
            }
            mem.log("umem: start-up probe passed: host memory bound sparse shows the same bytes CPU (alias view) -> GPU and GPU -> CPU, and after a remap (declared deviation VUID-VkSparseMemoryBind-memory-02731, CONTRACTS C1)");
            Ok(mem)
        }
    }
}
