//! What the renderer device offers and was made with: extensions and features the renderers ask about before they use them.

use super::*;

impl Memory {
    /// VK_EXT_conservative_rasterization enabled (full_features and offered: no feature struct).
    pub fn has_conservative(&self) -> bool {
        self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::conservative_rasterization::NAME)))
    }

    /// VK_EXT_image_view_min_lod enabled with its `minLod` feature (full_features, offered and supported).
    pub fn has_min_lod(&self) -> bool {
        let offered = self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::image_view_min_lod::NAME)));
        offered && {
            let mut f = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            unsafe { self.instance.get_physical_device_features2(self.pdev, &mut f2) };
            f.min_lod == vk::TRUE
        }
    }

    /// VK_EXT_depth_clip_enable enabled with its `depthClipEnable` feature (full_features, offered and supported).
    pub fn has_depth_clip_enable(&self) -> bool {
        let offered = self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::depth_clip_enable::NAME)));
        offered && {
            let mut f = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            unsafe { self.instance.get_physical_device_features2(self.pdev, &mut f2) };
            f.depth_clip_enable == vk::TRUE
        }
    }

    /// VK_EXT_extended_dynamic_state3 enabled with every feature the per-draw fixed-function state
    /// needs (vkback pipestate.rs `FixedDyn`): depth clamp, depth clip (with
    /// VK_EXT_depth_clip_enable), colour blend enable, equation and write mask, and the
    /// conservative rasterization mode where VK_EXT_conservative_rasterization is enabled.
    pub fn has_dynamic_fixed(&self) -> bool {
        let offered = self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::extended_dynamic_state3::NAME)));
        offered && self.has_depth_clip_enable() && {
            let mut f = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            unsafe { self.instance.get_physical_device_features2(self.pdev, &mut f2) };
            let t = |b: vk::Bool32| b == vk::TRUE;
            t(f.extended_dynamic_state3_depth_clamp_enable)
                && t(f.extended_dynamic_state3_depth_clip_enable)
                && t(f.extended_dynamic_state3_color_blend_enable)
                && t(f.extended_dynamic_state3_color_blend_equation)
                && t(f.extended_dynamic_state3_color_write_mask)
                && (!self.has_conservative() || t(f.extended_dynamic_state3_conservative_rasterization_mode))
        }
    }

    /// VK_EXT_custom_border_color enabled with customBorderColors and customBorderColorWithoutFormat.
    pub fn has_custom_border_color(&self) -> bool {
        let offered = self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::custom_border_color::NAME)));
        offered && {
            let mut f = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            unsafe { self.instance.get_physical_device_features2(self.pdev, &mut f2) };
            f.custom_border_colors == vk::TRUE && f.custom_border_color_without_format == vk::TRUE
        }
    }

    /// Pass E: VK_KHR_acceleration_structure and VK_KHR_ray_query enabled on the device
    /// (`XUMA_HW_RT=1`, full_features, offered by it, and both features on).
    pub fn has_ray_tracing(&self) -> bool {
        if !(self.cfg.full_features && hw_rt_requested()) {
            return false;
        }
        let offered = unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }.is_ok_and(|v| {
            [ash::khr::acceleration_structure::NAME, ash::khr::ray_query::NAME, ash::khr::deferred_host_operations::NAME]
                .iter()
                .all(|n| v.iter().any(|e| e.extension_name_as_c_str() == Ok(*n)))
        });
        offered && {
            let mut a = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut r = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut a).push_next(&mut r);
            unsafe { self.instance.get_physical_device_features2(self.pdev, &mut f2) };
            a.acceleration_structure == vk::TRUE && r.ray_query == vk::TRUE
        }
    }

    /// G2 step 3: VK_KHR_ray_tracing_position_fetch enabled with ray tracing (the hit
    /// triangle's vertices read from the bottom level).
    pub fn has_position_fetch(&self) -> bool {
        self.has_ray_tracing()
            && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
                .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::ray_tracing_position_fetch::NAME)))
            && {
                let mut f = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
                unsafe { self.instance.get_physical_device_features2(self.pdev, &mut f2) };
                f.ray_tracing_position_fetch == vk::TRUE
            }
    }

    /// VK_KHR_maintenance5 enabled on the device (full_features and offered by it).
    pub fn has_maintenance5(&self) -> bool {
        self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::maintenance5::NAME)))
    }
}
