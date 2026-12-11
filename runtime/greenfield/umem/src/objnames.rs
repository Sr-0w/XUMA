//! `VKB_NAME_PIPELINES=1` (debug): Vulkan objects named through VK_EXT_debug_utils, so a profiler
//! (RGP) lists the title's programs by their console hashes, as gpuprof does. Off: the instance
//! is made without the extension and nothing is named.

use ash::vk;
use std::sync::OnceLock;

static NAMER: OnceLock<ash::ext::debug_utils::Device> = OnceLock::new();

/// Whether names were asked for (read before the instance is made).
pub fn requested() -> bool {
    std::env::var_os("VKB_NAME_PIPELINES").is_some_and(|v| v == "1")
}

/// The device's namer, once it exists (the instance has the extension: `requested`).
pub(crate) fn attach(instance: &ash::Instance, device: &ash::Device) {
    let _ = NAMER.set(ash::ext::debug_utils::Device::new(instance, device));
}

/// Names `pipeline` (no effect when off).
pub fn name_pipeline(pipeline: vk::Pipeline, name: &str) {
    let Some(n) = NAMER.get() else { return };
    let Ok(c) = std::ffi::CString::new(name) else { return };
    let info = vk::DebugUtilsObjectNameInfoEXT::default().object_handle(pipeline).object_name(&c);
    // SAFETY: a live pipeline of the namer's device; the name outlives the call.
    unsafe {
        let _ = n.set_debug_utils_object_name(&info);
    }
}
