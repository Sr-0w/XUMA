//! The renderer's side of the shader contract (xuma-translate `contract.rs`): the descriptors as
//! this renderer lays them out, stated from its own code and compared with the translator's at
//! every start; and the identity of its pipeline cache.
//!
//! **The pipeline cache.** The driver finds a pipeline by its whole content, so a cache never gives
//! a wrong one; what it can do silently is not serve (a new driver refuses the file and starts
//! empty: every pipeline then compiles in game) or keep the pipelines of dead shaders for ever
//! (the driver hands back at most ~1.4 GiB a part). So the cache states what it was made for, beside
//! its parts: the store of translations, this layout, the device and its driver. Parts made for
//! anything else are deleted, with the marker of the warm that made them, and warmed again.

use ash::vk;
use xuma_translate::contract::Contract;

use crate::heap::{RAW_TWIN, SET0, SET0_RTAS};

/// The descriptors as the heap's layouts, the push block and the tables have them.
pub fn descriptors() -> Contract {
    let at = |t: vk::DescriptorType| SET0.iter().position(|&x| x == t).map_or("none".to_owned(), |i| i.to_string());
    // Two bindings are storage buffers: reads in the first, writes in the second (heap.rs).
    let storage: Vec<usize> = (0..SET0.len()).filter(|&i| SET0[i] == vk::DescriptorType::STORAGE_BUFFER).collect();
    let nth = |k: usize| storage.get(k).map_or("none".to_owned(), |i| i.to_string());
    let mut c = Contract::default();
    // The order of the set layouts in every pipeline layout (pipelines.rs `layout`).
    c.set("set.resources", 0).set("set.samplers", 1).set("set.static_samplers", 2);
    c.set("binding.sampled_image", at(vk::DescriptorType::SAMPLED_IMAGE));
    c.set("binding.storage_image", at(vk::DescriptorType::STORAGE_IMAGE));
    c.set("binding.uniform_texel_buffer", at(vk::DescriptorType::UNIFORM_TEXEL_BUFFER));
    c.set("binding.storage_texel_buffer", at(vk::DescriptorType::STORAGE_TEXEL_BUFFER));
    c.set("binding.storage_buffer_read", nth(0));
    c.set("binding.storage_buffer_write", nth(1));
    c.set("binding.uniform_buffer", at(vk::DescriptorType::UNIFORM_BUFFER));
    c.set("binding.acceleration_structures", SET0_RTAS);
    c.set("heap.raw_twin", RAW_TWIN);
    c.set("push.bytes", crate::push::PUSH_WORDS * 4);
    c
}

/// The device and driver a pipeline cache belongs to.
fn device(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> Contract {
    // SAFETY: a query on a live instance's physical device.
    let p = unsafe { instance.get_physical_device_properties(pdev) };
    let mut c = Contract::default();
    c.set("device", format!("{:04x}:{:04x} {}", p.vendor_id, p.device_id, p.device_name_as_c_str().map_or_else(|_| "?".into(), |n| n.to_string_lossy())));
    c.set("driver", format!("{:#x}", p.driver_version));
    c.set("driver.cache", p.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect::<String>());
    c
}

/// The contract of a pipeline cache on this device for the translations named `translations`.
pub fn pipelines(translations: &str, instance: &ash::Instance, pdev: vk::PhysicalDevice) -> Contract {
    let mut c = Contract::default();
    c.set("contract", xuma_translate::contract::VERSION);
    c.set("translations", translations);
    c.set("descriptors", descriptors().key());
    for (n, v) in device(instance, pdev).rows() {
        c.set(n, v);
    }
    c
}

/// [`pipelines`] before any device of ours exists (the loading screen asks whether the cache still
/// holds): an instance of its own, on the GPU umem takes (the first discrete one).
pub fn pipelines_of_this_machine(translations: &str) -> Result<Contract, String> {
    // SAFETY: the loader library; an instance made and destroyed here, queries only between.
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("vulkan: {e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("instance: {e}"))?;
        let found = instance
            .enumerate_physical_devices()
            .ok()
            .and_then(|all| all.into_iter().find(|&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU))
            .map(|p| pipelines(translations, &instance, p))
            .ok_or_else(|| "no discrete GPU".to_owned());
        instance.destroy_instance(None);
        found
    }
}

/// The cache's files: its parts, the warm's marker, its contract.
pub struct CacheFiles {
    pub parts: Vec<std::path::PathBuf>,
    pub marker: std::path::PathBuf,
    pub contract: std::path::PathBuf,
}

impl CacheFiles {
    /// What differs between `want` and what the files state; nothing when there are no parts.
    pub fn differences(&self, want: &Contract) -> Vec<String> {
        if self.parts.iter().all(|p| !p.is_file()) {
            return vec![];
        }
        want.differences(&std::fs::read_to_string(&self.contract).map(|t| Contract::parse(&t)).unwrap_or_default())
    }

    /// The files made ready for `want`: kept when they state it, else deleted (the parts, the
    /// marker) and the contract written. What differed. `Err`: a stale part cannot be deleted.
    pub fn claim(&self, want: &Contract) -> Result<Vec<String>, String> {
        let differs = self.differences(want);
        if !differs.is_empty() {
            for p in self.parts.iter().chain([&self.marker]).filter(|p| p.is_file()) {
                std::fs::remove_file(p).map_err(|e| format!("{}: of another contract ({}) and cannot be deleted: {e}", p.display(), differs.join("; ")))?;
            }
        }
        std::fs::write(&self.contract, want.text()).map_err(|e| format!("{}: {e}", self.contract.display()))?;
        Ok(differs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_renderer_lays_out_what_the_translator_assumes() {
        xuma_translate::contract::descriptors().agree("the translator", &descriptors(), "the renderer").unwrap();
    }

    #[test]
    fn parts_of_another_contract_are_deleted_and_those_of_this_one_kept() {
        let d = std::env::temp_dir().join(format!("xuma-render-contract-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let f = CacheFiles { parts: vec![d.join("p0"), d.join("p1")], marker: d.join("marker"), contract: d.join("contract") };
        let mut a = Contract::default();
        a.set("translations", "one").set("driver", "0x1");
        // No cache yet: nothing differs, the contract is stated.
        assert!(f.claim(&a).unwrap().is_empty());
        for p in [&f.parts[0], &f.parts[1], &f.marker] {
            std::fs::write(p, b"x").unwrap();
        }
        assert!(f.claim(&a).unwrap().is_empty());
        assert!(f.parts[0].is_file() && f.marker.is_file());
        // A new driver: the parts and the marker go, and the reason is named.
        a.set("driver", "0x2");
        assert_eq!(f.claim(&a).unwrap(), ["driver: expected 0x2, found 0x1"]);
        assert!(!f.parts[0].is_file() && !f.parts[1].is_file() && !f.marker.is_file());
        // Parts that state nothing (made before caches stated it) are another contract's.
        std::fs::write(&f.parts[0], b"x").unwrap();
        std::fs::remove_file(&f.contract).unwrap();
        assert_eq!(f.claim(&a).unwrap().len(), 2);
        assert!(!f.parts[0].is_file());
        let _ = std::fs::remove_dir_all(&d);
    }
}
