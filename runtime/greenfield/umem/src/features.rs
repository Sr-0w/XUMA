//! The renderer device enables every feature the device supports (create.rs), except those whose
//! own requirements the device is not made with: enabling one of them is invalid usage of
//! vkCreateDevice.

use ash::vk;

/// Turns off, in the queried feature chain at `head`, the supported features whose requirements
/// are not enabled on this device:
/// * mesh shaders' primitiveFragmentShadingRateMeshShader needs primitiveFragmentShadingRate of
///   VK_KHR_fragment_shading_rate, which the device is not made with
///   (VUID-VkPhysicalDeviceMeshShaderFeaturesEXT-primitiveFragmentShadingRateMeshShader-07033).
///
/// # Safety
/// `head` starts a valid chain of Vulkan output structures.
pub(crate) unsafe fn drop_unmet(head: *mut vk::BaseOutStructure<'_>) {
    let mut p = head;
    while let Some(s) = unsafe { p.as_mut() } {
        if s.s_type == vk::StructureType::PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT {
            // SAFETY: the structure type says what it is.
            let mesh = unsafe { &mut *p.cast::<vk::PhysicalDeviceMeshShaderFeaturesEXT<'_>>() };
            mesh.primitive_fragment_shading_rate_mesh_shader = vk::FALSE;
        }
        p = s.p_next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_mesh_shading_rate_without_the_shading_rate_extension() {
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true).task_shader(true).primitive_fragment_shading_rate_mesh_shader(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let mut g2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut mesh);
        // SAFETY: a chain of live structures.
        unsafe { drop_unmet((&mut g2 as *mut vk::PhysicalDeviceFeatures2<'_>).cast()) };
        let _ = g2;
        assert_eq!(mesh.primitive_fragment_shading_rate_mesh_shader, vk::FALSE);
        assert_eq!((mesh.mesh_shader, mesh.task_shader, f12.timeline_semaphore), (vk::TRUE, vk::TRUE, vk::TRUE), "the others stay");
    }
}
