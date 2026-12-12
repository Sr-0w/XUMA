//! Image views made once per key, and the colour twins of depth textures viewed for unordered access.

use super::*;

impl Images {
    /// The view of image `id` that view words `d` describe (`srv`: a shader resource view, else an
    /// unordered access view; `None`: the resource's own format and whole range), made once.
    pub fn view(&mut self, g: &Gpu, id: u64, srv: bool, d: Option<&[u32; 10]>) -> Option<TexView> {
        // A view names the texture: made now if it was only declared.
        if !self.ensure(g, id) {
            return None;
        }
        let min_lod_ext = *self.min_lod_ext.get_or_insert_with(|| g.mem.has_min_lod());
        let img = self.by_id.get_mut(&id)?;
        let Some(key) = view_key(img, srv, d, min_lod_ext, &mut self.stats) else {
            self.stats.refused_view += 1;
            return None;
        };
        if key.null {
            self.stats.min_lod_null += 1;
            return Some(TexView::Null);
        }
        // Every unordered view of a depth texture is a view of a colour twin (no storage depth).
        if twin_routed(img.depth, &key) {
            return self.twin_view(g, id, key, d).map(TexView::View);
        }
        if let Some(&(_, v)) = img.views.iter().find(|(k, _)| *k == key) {
            return Some(TexView::View(v));
        }
        // A view format outside the image's list: rule 32 (the cast family holds every format the
        // API lets the title view it in).
        if !img.listed.is_empty() && !img.listed.contains(&key.format) {
            self.stats.refused_view += 1;
            umem::loud::fail("xuma-render: a view format outside the image's cast family (not made)", || format!("texture {id:#x} {key:?}, listed {:?}", img.listed));
            return None;
        }
        let mut lod = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(key.min_lod as f32 / 256.0);
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(if key.storage { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::SAMPLED });
        let ci = vk::ImageViewCreateInfo::default()
            .image(img.image)
            .view_type(key.ty)
            .format(key.format)
            .components(components(key.mapping))
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: key.aspect, base_mip_level: key.base_mip, level_count: key.mips, base_array_layer: key.base_layer, layer_count: key.layers })
            .push_next(&mut usage);
        let ci = if key.min_lod != 0 { ci.push_next(&mut lod) } else { ci };
        // SAFETY: object creation on a live device; the image is alive.
        let v = match unsafe { g.dev.create_image_view(&ci, None) } {
            Ok(v) => v,
            Err(e) => {
                self.stats.refused_view += 1;
                umem::loud::fail("xuma-render: an image view the device refused (its descriptor is not written)", || format!("texture {id:#x} {key:?}: {e}"));
                return None;
            }
        };
        if img.views.is_empty() && !img.target && !img.depth {
            self.stats.unviewed = (self.stats.unviewed.0.saturating_sub(1), self.stats.unviewed.1.saturating_sub(img.bytes));
        }
        img.views.push((key, v));
        self.view_owner.insert(ash::vk::Handle::as_raw(v), id);
        self.stats.views += 1;
        Some(TexView::View(v))
    }

    /// An unordered view of depth texture `id` (`key`: its plane by aspect, levels and layers):
    /// the same view of that plane's colour twin, in the view's format where it is one of the
    /// plane's size (twin.rs). Made once; the twins are made with the first such view. A view
    /// that cannot be given a twin is refused aloud (rule 32), never made over the depth image
    /// (which has no storage usage: the writes went nowhere, the lighting tiles of xr77).
    pub(super) fn twin_view(&mut self, g: &Gpu, id: u64, key: ViewKey, d: Option<&[u32; 10]>) -> Option<vk::ImageView> {
        let refuse = |stats: &mut ImageStats, why: String| {
            stats.twins_refused += 1;
            umem::loud::fail("xuma-render: an unordered view of a depth texture without a colour twin (its writes would be lost)", || why);
            None
        };
        if self.by_id.get(&id).is_some_and(|i| i.twin.is_none()) {
            if let Err(e) = self.make_twin(g, id) {
                return refuse(&mut self.stats, format!("texture {id:#x}: {e}"));
            }
        }
        let img = self.by_id.get_mut(&id)?;
        let plane = usize::from(key.aspect == vk::ImageAspectFlags::STENCIL);
        let twin = img.twin.as_ref().expect("made above");
        let Some(p) = twin.public.planes.get(plane) else {
            return refuse(&mut self.stats, format!("texture {id:#x} {:?}: no plane {plane}", img.format));
        };
        let (texel, plane_image, plane_format) = (crate::twin::plane_format(img.format, plane as u32).map_or(0, |x| x.1), p.image, p.format);
        // The view's own format where it has the plane's texel size (R16_UINT of a 16-bit plane).
        let format = match d.map_or(0, |d| d[0]) {
            0 => plane_format,
            dxgi => match (frame::vkformat::vk_format(dxgi).filter(|m| m.vk != 0 && !m.depth), frame::tiling::format(dxgi)) {
                (Some(m), Some(f)) if u64::from(f.bytes) == texel && f.block <= 1 => vk::Format::from_raw(m.vk as i32),
                _ => plane_format,
            },
        };
        let tkey = ViewKey { format, aspect: vk::ImageAspectFlags::COLOR, ..key };
        if let Some(&(_, v)) = img.views.iter().find(|(k, _)| *k == tkey) {
            return Some(v);
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
        let ci = vk::ImageViewCreateInfo::default()
            .image(plane_image)
            .view_type(key.ty)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: key.base_mip, level_count: key.mips, base_array_layer: key.base_layer, layer_count: key.layers })
            .push_next(&mut usage);
        // SAFETY: object creation on a live device; the twin is alive with its depth image.
        match unsafe { g.dev.create_image_view(&ci, None) } {
            Ok(v) => {
                img.views.push((tkey, v));
                self.stats.views += 1;
                Some(v)
            }
            Err(e) => refuse(&mut self.stats, format!("texture {id:#x}: twin view {format:?}: {e}")),
        }
    }

    /// The colour twins of depth texture `id`'s planes, copied to and from them directly
    /// (VK_KHR_maintenance8; without it no twin is made: refused aloud by the caller).
    pub(super) fn make_twin(&mut self, g: &Gpu, id: u64) -> Result<(), String> {
        if !umem::has_maintenance8() {
            return Err("the device has no VK_KHR_maintenance8 (depth/stencil <-> colour copies)".into());
        }
        let img = self.by_id.get(&id).ok_or("no image")?;
        let (fmt, extent, mips, layers, ty, depth_image) = (img.format, img.extent, img.mips, img.layers, img.ty, img.image);
        if img.samples != vk::SampleCountFlags::TYPE_1 {
            return Err("a multisampled depth texture".into());
        }
        // A 24-bit depth is a 32-bit float image here: its bits are not the title's.
        if matches!(img.info.format, 44..=47) {
            return Err(format!("DXGI {} (24-bit depth, made {fmt:?})", img.info.format));
        }
        let wanted: Vec<(vk::Format, u64, vk::ImageAspectFlags)> = (0..2).filter_map(|p| crate::twin::plane_format(fmt, p)).collect();
        if wanted.is_empty() {
            return Err(format!("no plane of {fmt:?} has a colour form"));
        }
        let mut planes: Vec<(vk::Image, vk::DeviceMemory)> = Vec::new();
        let mut public = Vec::new();
        let mut bytes = 0;
        let undo = |g: &Gpu, planes: &[(vk::Image, vk::DeviceMemory)]| {
            for &(i, m) in planes {
                // SAFETY: made here, never used.
                unsafe { g.dev.destroy_image(i, None) };
                umem::budget::free_memory(&g.dev, m);
            }
        };
        type U = vk::ImageUsageFlags;
        let usage = U::STORAGE | U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST;
        for &(format, _, aspect) in &wanted {
            let ci = vk::ImageCreateInfo::default()
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
                .image_type(ty)
                .format(format)
                .extent(extent)
                .mip_levels(mips)
                .array_layers(layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: object creation on a live device; undone on failure.
            let made = unsafe {
                let image = g.dev.create_image(&ci, None).map_err(|e| format!("twin {format:?}: {e}"))?;
                let req = g.dev.get_image_memory_requirements(image);
                let ty_index = (0..32).find(|&i| req.memory_type_bits & (1 << i) != 0 && g.memory_type_flags(i).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
                let got = ty_index.ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY).and_then(|t| {
                    let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(t).push_next(&mut dedicated);
                    umem::budget::allocate_memory(&g.dev, &ai, umem::budget::Account::TextureCopy)
                });
                match got.and_then(|m| g.dev.bind_image_memory(image, m, 0).map(|()| m).inspect_err(|_| umem::budget::free_memory(&g.dev, m))) {
                    Ok(m) => Ok((image, m, req.size)),
                    Err(e) => {
                        g.dev.destroy_image(image, None);
                        Err(format!("twin {format:?} memory: {e}"))
                    }
                }
            };
            let (image, mem, size) = match made {
                Ok(x) => x,
                Err(e) => {
                    undo(g, &planes);
                    return Err(e);
                }
            };
            planes.push((image, mem));
            bytes += size;
            let regions = crate::twin::regions(extent, mips, layers, aspect);
            public.push(crate::twin::TwinPlane { image, format, aspect, regions });
        }
        let public = crate::twin::Twin { depth: depth_image, mips, layers, planes: public };
        self.fresh_twins.extend(planes.iter().map(|p| p.0));
        self.made_twins.push(id);
        self.stats.twins = (self.stats.twins.0 + 1, self.stats.twins.1 + bytes);
        self.by_id.get_mut(&id).expect("looked up above").twin = Some(Box::new(TwinOwned { planes, bytes, public }));
        Ok(())
    }

    /// The twin images made since the last call (for their move to `GENERAL`, before any list
    /// uses them), and the depth textures whose twins the lists are to be given.
    pub fn take_twins(&mut self) -> (Vec<vk::Image>, Vec<(u64, crate::twin::Twin)>) {
        let made = std::mem::take(&mut self.made_twins).into_iter().filter_map(|id| self.by_id.get(&id).and_then(|i| i.twin.as_ref()).map(|t| (id, t.public.clone()))).collect();
        (std::mem::take(&mut self.fresh_twins), made)
    }
}
