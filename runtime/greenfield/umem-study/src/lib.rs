//! Shared pieces of the umem conformance study (docs/xuma/umem-conformance-study.md): one Vulkan
//! instance and device, a debug messenger that files every validation message under the step that
//! raised it, and small helpers for memory, sparse binds and one-shot submissions.
//!
//! The study is isolated from umem on purpose: it reproduces umem's memory model and the candidate
//! alternatives with nothing else around them, so a validation message names one cause.

use ash::vk;
use std::collections::BTreeMap;
use std::ffi::{c_void, CStr};
use std::sync::Mutex;

pub const KIB: u64 = 1 << 10;
pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;
/// The device address umem asks for title address 0 (umem `BIAS_REQUEST`).
pub const BIAS: u64 = 0x2000_0000_0000;
/// Title addresses the GPU reaches lie below `1 << TITLE_ADDRESS_BITS` (umem).
pub const TITLE_ADDRESS_BITS: u32 = 37;

/// Every usage umem gives the buffers over title memory (umem `TITLE_BUFFER_USAGE`).
pub fn title_usage() -> vk::BufferUsageFlags {
    use vk::BufferUsageFlags as U;
    U::TRANSFER_SRC
        | U::TRANSFER_DST
        | U::SHADER_DEVICE_ADDRESS
        | U::STORAGE_BUFFER
        | U::UNIFORM_BUFFER
        | U::UNIFORM_TEXEL_BUFFER
        | U::STORAGE_TEXEL_BUFFER
        | U::VERTEX_BUFFER
        | U::INDEX_BUFFER
        | U::INDIRECT_BUFFER
}

// ---------------------------------------------------------------------------------------------
// Validation messages, filed by step.

#[derive(Default)]
struct Log {
    step: String,
    /// (step, message id) -> (count, first message)
    seen: BTreeMap<(String, String), (u32, String)>,
}

static LOG: Mutex<Option<Log>> = Mutex::new(None);

fn with_log<R>(f: impl FnOnce(&mut Log) -> R) -> R {
    let mut g = LOG.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Log::default))
}

/// Name the step that the next validation messages belong to.
pub fn step(name: &str) {
    with_log(|l| l.step = name.to_string());
}

/// The validation messages of one step: (id, count, first message).
pub fn messages_of(step: &str) -> Vec<(String, u32, String)> {
    with_log(|l| {
        l.seen
            .iter()
            .filter(|((s, _), _)| s == step)
            .map(|((_, id), (n, m))| (id.clone(), *n, m.clone()))
            .collect()
    })
}

/// Print a step's validation messages, indented, and return how many distinct ids there were.
pub fn print_messages(step: &str) -> usize {
    let m = messages_of(step);
    for (id, n, msg) in &m {
        let short: String = msg.chars().take(420).collect();
        println!("    VALIDATION [{id}] x{n}: {short}");
    }
    m.len()
}

unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    if !severity.intersects(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        return vk::FALSE;
    }
    let d = &*data;
    let id = if d.p_message_id_name.is_null() { "(no id)".to_string() } else { CStr::from_ptr(d.p_message_id_name).to_string_lossy().into_owned() };
    let msg = if d.p_message.is_null() { String::new() } else { CStr::from_ptr(d.p_message).to_string_lossy().into_owned() };
    with_log(|l| {
        let key = (l.step.clone(), id);
        let e = l.seen.entry(key).or_insert((0, msg));
        e.0 += 1;
    });
    vk::FALSE
}

// ---------------------------------------------------------------------------------------------
// Instance and device.

pub struct Ctx {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub qf: u32,
    pub queue: vk::Queue,
    /// Up to four queues of the family (`queue` is the first): parallel sparse binds (K7).
    pub queues: Vec<vk::Queue>,
    pub props: vk::PhysicalDeviceProperties,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub dev_exts: Vec<String>,
    pub validation: bool,
    pub aliased: bool,
    pub host_ptr: Option<ash::ext::external_memory_host::Device>,
    pub win32: Option<ash::khr::external_memory_win32::Device>,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pool: vk::CommandPool,
}

pub fn has(list: &[String], name: &CStr) -> bool {
    let n = name.to_string_lossy();
    list.iter().any(|e| *e == n)
}

impl Ctx {
    /// Instance (1.3, debug utils when present), the first discrete GPU (or `UMEM_STUDY_DEVICE`),
    /// one queue family with graphics, compute and sparse binding, and every feature the study uses
    /// that the device offers.
    pub fn new() -> Result<Ctx, String> {
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("vulkan-1: {e}"))?;
            let layers: Vec<String> = entry
                .enumerate_instance_layer_properties()
                .unwrap_or_default()
                .iter()
                .map(|l| l.layer_name_as_c_str().unwrap_or_default().to_string_lossy().into_owned())
                .collect();
            let inst_exts: Vec<String> = entry
                .enumerate_instance_extension_properties(None)
                .unwrap_or_default()
                .iter()
                .map(|e| e.extension_name_as_c_str().unwrap_or_default().to_string_lossy().into_owned())
                .collect();
            let want_vvl = std::env::var("VK_INSTANCE_LAYERS").map(|v| v.contains("VK_LAYER_KHRONOS_validation")).unwrap_or(false)
                || std::env::var("XUMA_VK_VALIDATION").is_ok();
            let vvl_present = layers.iter().any(|l| l == "VK_LAYER_KHRONOS_validation");
            let mut layer_ptrs = Vec::new();
            // The loader enables the layer itself under VK_INSTANCE_LAYERS; XUMA_VK_VALIDATION asks here.
            if std::env::var("XUMA_VK_VALIDATION").is_ok() && vvl_present {
                layer_ptrs.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
            }
            let debug_ok = has(&inst_exts, ash::ext::debug_utils::NAME);
            let mut ext_ptrs = Vec::new();
            if debug_ok {
                ext_ptrs.push(ash::ext::debug_utils::NAME.as_ptr());
            }
            let app = vk::ApplicationInfo::default().application_name(c"umem-study").api_version(vk::API_VERSION_1_3);
            let mut dbg_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::GENERAL | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE)
                .pfn_user_callback(Some(on_message));
            let mut ici = vk::InstanceCreateInfo::default().application_info(&app).enabled_layer_names(&layer_ptrs).enabled_extension_names(&ext_ptrs);
            if debug_ok {
                ici = ici.push_next(&mut dbg_info);
            }
            let instance = entry.create_instance(&ici, None).map_err(|e| format!("vkCreateInstance: {e}"))?;
            let messenger = if debug_ok {
                let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let m = du.create_debug_utils_messenger(&dbg_info, None).map_err(|e| format!("messenger: {e}"))?;
                Some((du, m))
            } else {
                None
            };
            let validation = want_vvl && vvl_present;
            println!("validation layer: {} (present: {vvl_present}, requested: {want_vvl}); debug utils: {debug_ok}", if validation { "ON" } else { "OFF" });

            let pdevs = instance.enumerate_physical_devices().map_err(|e| format!("{e}"))?;
            let pick = std::env::var("UMEM_STUDY_DEVICE").ok().and_then(|v| v.parse::<usize>().ok());
            let pdev = match pick {
                Some(i) => *pdevs.get(i).ok_or("UMEM_STUDY_DEVICE out of range")?,
                None => *pdevs
                    .iter()
                    .find(|&&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
                    .or(pdevs.first())
                    .ok_or("no Vulkan device")?,
            };
            let props = instance.get_physical_device_properties(pdev);
            let mem_props = instance.get_physical_device_memory_properties(pdev);
            let dev_exts: Vec<String> = instance
                .enumerate_device_extension_properties(pdev)
                .unwrap_or_default()
                .iter()
                .map(|e| e.extension_name_as_c_str().unwrap_or_default().to_string_lossy().into_owned())
                .collect();
            let qfs = instance.get_physical_device_queue_family_properties(pdev);
            let need = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::SPARSE_BINDING;
            let qf = qfs.iter().position(|q| q.queue_flags.contains(need)).ok_or("no queue family with graphics + compute + sparse binding")? as u32;

            // Features: what the device offers among those the study needs.
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
            instance.get_physical_device_features2(pdev, &mut f2);
            let f = f2.features;
            let aliased = f.sparse_residency_aliased == vk::TRUE;
            let core = vk::PhysicalDeviceFeatures::default()
                .sparse_binding(f.sparse_binding == vk::TRUE)
                .sparse_residency_buffer(f.sparse_residency_buffer == vk::TRUE)
                .sparse_residency_aliased(aliased)
                .vertex_pipeline_stores_and_atomics(f.vertex_pipeline_stores_and_atomics == vk::TRUE)
                .shader_int64(f.shader_int64 == vk::TRUE);
            let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .buffer_device_address_capture_replay(f12.buffer_device_address_capture_replay == vk::TRUE)
                .timeline_semaphore(true)
                .scalar_block_layout(f12.scalar_block_layout == vk::TRUE);
            let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
                .maintenance4(true)
                .dynamic_rendering(true)
                .synchronization2(true);
            let mut want_exts: Vec<*const i8> = Vec::new();
            for e in [ash::ext::external_memory_host::NAME, ash::khr::external_memory_win32::NAME, ash::ext::memory_budget::NAME] {
                if has(&dev_exts, e) {
                    want_exts.push(e.as_ptr());
                }
            }
            let nq = qfs[qf as usize].queue_count.min(4) as usize;
            let prio = vec![1.0f32; nq];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
            let dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_extension_names(&want_exts)
                .enabled_features(&core)
                .push_next(&mut e12)
                .push_next(&mut e13);
            let device = instance.create_device(pdev, &dci, None).map_err(|e| format!("vkCreateDevice: {e}"))?;
            let queue = device.get_device_queue(qf, 0);
            let queues: Vec<vk::Queue> = (0..nq as u32).map(|i| device.get_device_queue(qf, i)).collect();
            let host_ptr = has(&dev_exts, ash::ext::external_memory_host::NAME).then(|| ash::ext::external_memory_host::Device::new(&instance, &device));
            let win32 = has(&dev_exts, ash::khr::external_memory_win32::NAME).then(|| ash::khr::external_memory_win32::Device::new(&instance, &device));
            let pool = device
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(|e| format!("{e}"))?;
            Ok(Ctx { entry, instance, pdev, device, qf, queue, queues, props, mem_props, dev_exts, validation, aliased, host_ptr, win32, messenger, pool })
        }
    }

    pub fn device_name(&self) -> String {
        self.props.device_name_as_c_str().unwrap_or_default().to_string_lossy().into_owned()
    }

    /// A memory type in `bits` with every flag of `want` and none of `avoid`.
    pub fn mem_type(&self, bits: u32, want: vk::MemoryPropertyFlags, avoid: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| {
            let f = self.mem_props.memory_types[i as usize].property_flags;
            bits & (1 << i) != 0 && f.contains(want) && !f.intersects(avoid)
        })
    }

    pub fn alloc(&self, size: u64, ty: u32, device_address: bool) -> Result<vk::DeviceMemory, String> {
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
        if device_address {
            info = info.push_next(&mut flags);
        }
        unsafe { self.device.allocate_memory(&info, None) }.map_err(|e| format!("vkAllocateMemory({size:#x}, type {ty}): {e}"))
    }

    /// A plain buffer with its own memory of a host-visible coherent type, mapped, with its address.
    pub fn host_buffer(&self, size: u64) -> Result<HostBuf, String> {
        unsafe {
            let buffer = self
                .device
                .create_buffer(&vk::BufferCreateInfo::default().size(size).usage(title_usage()), None)
                .map_err(|e| format!("{e}"))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let ty = self
                .mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, vk::MemoryPropertyFlags::empty())
                .ok_or("no host-visible coherent type")?;
            let memory = self.alloc(req.size, ty, true)?;
            self.device.bind_buffer_memory(buffer, memory, 0).map_err(|e| format!("{e}"))?;
            let ptr = self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(|e| format!("{e}"))? as *mut u32;
            let addr = self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Ok(HostBuf { buffer, memory, ptr, addr, size })
        }
    }

    pub fn free_host_buffer(&self, b: HostBuf) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    /// One `vkQueueBindSparse` of these buffer binds, then wait for the queue (the study orders by
    /// idling the queue; umem orders by timeline semaphores).
    pub fn bind(&self, binds: &[(vk::Buffer, vk::SparseMemoryBind)]) -> Result<(), String> {
        let mut by_buf: BTreeMap<u64, (vk::Buffer, Vec<vk::SparseMemoryBind>)> = BTreeMap::new();
        for (b, m) in binds {
            by_buf.entry(ash::vk::Handle::as_raw(*b)).or_insert((*b, Vec::new())).1.push(*m);
        }
        let infos: Vec<vk::SparseBufferMemoryBindInfo> = by_buf.values().map(|(b, v)| vk::SparseBufferMemoryBindInfo::default().buffer(*b).binds(v)).collect();
        let bi = [vk::BindSparseInfo::default().buffer_binds(&infos)];
        unsafe {
            self.device.queue_bind_sparse(self.queue, &bi, vk::Fence::null()).map_err(|e| format!("vkQueueBindSparse: {e}"))?;
            self.device.queue_wait_idle(self.queue).map_err(|e| format!("vkQueueWaitIdle: {e}"))
        }
    }

    /// Record with `f`, submit, wait.
    pub fn run(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<(), String> {
        unsafe {
            let cb = self
                .device
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1))
                .map_err(|e| format!("{e}"))?[0];
            self.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("{e}"))?;
            f(cb);
            self.device.end_command_buffer(cb).map_err(|e| format!("{e}"))?;
            let cbs = [cb];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let r = self.device.queue_submit(self.queue, &si, vk::Fence::null()).and_then(|_| self.device.queue_wait_idle(self.queue));
            self.device.free_command_buffers(self.pool, &cbs);
            r.map_err(|e| format!("submit: {e}"))
        }
    }

    /// Full memory barrier inside a command buffer (the study's prototypes are not about barriers).
    pub fn barrier(&self, cb: vk::CommandBuffer) {
        let mb = [
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE),
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ),
        ];
        unsafe { self.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    }

    pub fn command_pool(&self) -> vk::CommandPool {
        self.pool
    }
}

impl Drop for Ctx {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            if let Some((du, m)) = self.messenger.take() {
                du.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

pub struct HostBuf {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub ptr: *mut u32,
    pub addr: u64,
    pub size: u64,
}

impl HostBuf {
    pub fn words(&self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, (self.size / 4) as usize) }
    }
}

pub fn sparse_bind(off: u64, size: u64, memory: vk::DeviceMemory, moff: u64) -> vk::SparseMemoryBind {
    vk::SparseMemoryBind::default().resource_offset(off).size(size).memory(memory).memory_offset(moff)
}

/// A word pattern that differs by location and tag.
pub fn pattern(tag: u32, i: u64) -> u32 {
    (tag.wrapping_mul(0x9e37_79b9)) ^ (i as u32).wrapping_mul(0x85eb_ca6b) ^ ((i >> 32) as u32)
}

/// Result of one property check.
pub struct Outcome {
    pub name: String,
    pub pass: Option<bool>,
    pub detail: String,
}

pub fn report(results: &[Outcome]) -> bool {
    println!();
    println!("== SUMMARY");
    let mut all = true;
    for r in results {
        let tag = match r.pass {
            Some(true) => "PASS",
            Some(false) => {
                all = false;
                "FAIL"
            }
            None => "SKIP",
        };
        println!("{tag:4} {}: {}", r.name, r.detail);
        let n = messages_of(&r.name).len();
        if n > 0 {
            println!("     ({n} distinct validation message ids in this step, listed above)");
        }
    }
    all
}
