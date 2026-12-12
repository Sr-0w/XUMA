//! Streamed textures as one sparse resident image (M7): levels bound as they stream in, from blocks of the card's memory.

use super::*;

impl Images {
    /// A streamed texture (2D, one layer, filled from title memory) as one sparse resident image
    /// of its whole chain (M7): the mip tail bound now, the levels from the title's `first` (the
    /// image's level = the title's: base 0) bound now, the others when first named ([`grow`]).
    /// `info` is the texture held from the title's level `base` (held.rs): what is filled,
    /// registered and guarded. `Err` when the device does not offer sparse residency for the
    /// format: the caller makes the held image instead (counted).
    pub fn make_streamed(&mut self, g: &Gpu, id: u64, info: TextureInfo, base: u32) -> Result<(), String> {
        type U = vk::ImageUsageFlags;
        let Some(map) = info.vk.filter(|m| m.vk != 0) else { return Err(format!("DXGI format {} has no Vulkan format", info.format)) };
        let format = vk::Format::from_raw(map.vk as i32);
        let full = info.mips.max(1);
        if info.dimensions != 2 || info.layers > 1 || info.samples > 1 || info.desc.flags & 7 != 0 || base >= full {
            return Err("not a streamed 2D texture".into());
        }
        let extent = vk::Extent3D { width: info.width, height: info.height, depth: 1 };
        let usage = U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST;
        let flags = vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY | vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        // SAFETY: queries on the live physical device.
        let shapes = unsafe { g.instance.get_physical_device_sparse_image_format_properties(g.pdev, format, vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1, usage, vk::ImageTiling::OPTIMAL) };
        let Some(shape) = shapes.iter().find(|p| p.aspect_mask.contains(vk::ImageAspectFlags::COLOR)) else { return Err(format!("{format:?}: no sparse residency")) };
        if shape.flags.contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE) {
            return Err(format!("{format:?}: a non-standard sparse block"));
        }
        let listed = view_formats(info.format, format);
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&listed);
        let ci = vk::ImageCreateInfo::default().flags(flags).image_type(vk::ImageType::TYPE_2D).format(format).extent(extent).mip_levels(full).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED).push_next(&mut list);
        // SAFETY: object creation on a live device; destroyed on any failure below.
        unsafe {
            let image = g.dev.create_image(&ci, None).map_err(|e| format!("sparse image {extent:?} {format:?}: {e}"))?;
            let req = g.dev.get_image_memory_requirements(image);
            let sparse = g.dev.get_image_sparse_memory_requirements(image);
            let Some(sr) = sparse.iter().find(|r| r.format_properties.aspect_mask.contains(vk::ImageAspectFlags::COLOR)).copied() else {
                g.dev.destroy_image(image, None);
                return Err("no sparse requirements".into());
            };
            let Some(ty) = (0..32).find(|&i| req.memory_type_bits & (1 << i) != 0 && g.memory_type_flags(i).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)) else {
                g.dev.destroy_image(image, None);
                return Err("no device-local memory type".into());
            };
            let tail_first = sr.image_mip_tail_first_lod.min(full);
            let mut tail = None;
            let mut opaque = Vec::new();
            if tail_first < full && sr.image_mip_tail_size > 0 {
                let Some((b, memory, offset, take)) = self.sparse_alloc(g, ty, sr.image_mip_tail_size, req.alignment) else {
                    g.dev.destroy_image(image, None);
                    return Err("no memory for the mip tail".into());
                };
                opaque.push(vk::SparseMemoryBind::default().resource_offset(sr.image_mip_tail_offset).size(sr.image_mip_tail_size).memory(memory).memory_offset(offset));
                tail = Some(Mem::Block(b, take.0, take.1));
            }
            let mut resident = Resident { from: tail_first, tail_first, granularity: sr.format_properties.image_granularity, levels: Vec::new() };
            let binds = match self.bind_levels(g, ty, req.alignment, extent, &mut resident, base.min(tail_first)) {
                Ok(b) => b,
                Err(e) => {
                    for (_, m) in resident.levels {
                        m.release(g, &mut self.blocks);
                    }
                    if let Some(t) = tail {
                        t.release(g, &mut self.blocks);
                    }
                    g.dev.destroy_image(image, None);
                    return Err(e);
                }
            };
            g.mem.bind_image_levels(image, &opaque, &binds.iter().map(|b| b.0).collect::<Vec<_>>());
            let bytes = sr.image_mip_tail_size + resident.levels.iter().map(|l| l.1.size()).sum::<u64>();
            let made = Image {
                image,
                mem: tail.unwrap_or(Mem::None),
                format,
                depth: false,
                stencil: false,
                ty: vk::ImageType::TYPE_2D,
                extent,
                mips: full,
                layers: 1,
                base: 0,
                bytes,
                target: false,
                samples: vk::SampleCountFlags::TYPE_1,
                info,
                fresh: true,
                views: Vec::new(),
                attachments: Vec::new(),
                shown_at: Default::default(),
                twin: None,
                resident: Some(Box::new(resident)),
                listed: listed.clone(),
            };
            census(&mut self.stats, &made, true);
            self.stats.streamed = (self.stats.streamed.0 + 1, self.stats.streamed.1 + bytes);
            self.fresh.push(id);
            self.fresh_bytes += made.info.contents_bytes;
            if let Some(old) = self.by_id.insert(id, made) {
                self.stats.remade += 1;
                self.end(old, self.submitted + 1);
            }
        }
        self.stats.made += 1;
        Ok(())
    }

    /// Streamed texture `id` is named from the title's level `base` now: the levels from there
    /// that are not bound yet are bound (memory for those levels only; the others and the tail
    /// stay as they are), and `info` (held from `base`) becomes what it is filled and registered
    /// from. Returns the title bytes that hold the levels bound now, to fill and nothing else:
    /// the console lays a chain out smallest level first, so a texture held from a lower level
    /// takes a longer prefix of the same memory and the new levels are the bytes between the two
    /// prefixes' ends (frame `Layout::bytes_from`). `None` when `id` is not a streamed image,
    /// holds the level already, or there is no memory for the new levels (counted: the caller
    /// makes the texture again).
    pub fn grow(&mut self, g: &Gpu, id: u64, info: TextureInfo, base: u32) -> Option<(u64, u64)> {
        let img = self.by_id.get(&id)?;
        let r = img.resident.as_ref()?;
        if base >= r.from {
            return None;
        }
        let (Source::TitleMemory { address, tiled_bytes: was }, Source::TitleMemory { address: at, tiled_bytes: now }) = (img.info.source, info.source) else { return None };
        if at != address || now <= was {
            return None;
        }
        // SAFETY: a query of the image made above.
        let req = unsafe { g.dev.get_image_memory_requirements(img.image) };
        let ty = (0..32).find(|&i| req.memory_type_bits & (1 << i) != 0 && g.memory_type_flags(i).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))?;
        let (image, extent) = (img.image, img.extent);
        let mut resident = self.by_id.get_mut(&id)?.resident.take()?;
        let had = resident.from;
        let binds = self.bind_levels(g, ty, req.alignment, extent, &mut resident, base);
        let img = self.by_id.get_mut(&id)?;
        let ok = match binds {
            Ok(b) => {
                g.mem.bind_image_levels(image, &[], &b.iter().map(|x| x.0).collect::<Vec<_>>());
                img.bytes += b.iter().map(|x| x.1).sum::<u64>();
                true
            }
            Err(_) => false,
        };
        let from = resident.from;
        img.resident = Some(resident);
        if !ok {
            self.stats.streamed_refused += 1;
            return None;
        }
        img.info = info;
        if from < had {
            self.grown.push((image, from, had - from));
        }
        self.stats.streamed_levels += 1;
        Some((address + was, now - was))
    }

    /// Levels of streamed images bound since the last call: (image, first level, count), to move
    /// from `UNDEFINED` before anything fills or reads them.
    pub fn take_grown(&mut self) -> Vec<(vk::Image, u32, u32)> {
        std::mem::take(&mut self.grown)
    }

    /// Whether texture `id` is a streamed image (M7): it grows instead of being made again.
    pub fn is_streamed(&self, id: u64) -> bool {
        self.by_id.get(&id).is_some_and(|i| i.resident.is_some())
    }

    /// Binds the levels of `r` from `from` up to what is bound (each its own memory), the most
    /// detailed first; the binds made, with their bytes. Nothing is bound on an error (the memory
    /// taken for it is given back).
    pub(super) fn bind_levels(&mut self, g: &Gpu, ty: u32, align: u64, extent: vk::Extent3D, r: &mut Resident, from: u32) -> Result<Vec<(vk::SparseImageMemoryBind, u64)>, String> {
        let bound = (r.from < r.tail_first).then_some(r.from);
        let mut out = Vec::new();
        let mut taken: Vec<(u32, Mem)> = Vec::new();
        for mip in levels_to_bind(from, bound, r.tail_first) {
            let size = level_blocks_bytes(extent, mip, r.granularity);
            let Some((b, memory, offset, take)) = self.sparse_alloc(g, ty, size, align) else {
                for (_, m) in taken {
                    m.release(g, &mut self.blocks);
                }
                return Err(format!("no memory for level {mip} ({size} B)"));
            };
            let level = vk::Extent3D { width: (extent.width >> mip).max(1), height: (extent.height >> mip).max(1), depth: 1 };
            let sub = vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: mip, array_layer: 0 };
            out.push((vk::SparseImageMemoryBind::default().subresource(sub).offset(vk::Offset3D::default()).extent(level).memory(memory).memory_offset(offset), size));
            taken.push((mip, Mem::Block(b, take.0, take.1)));
        }
        r.levels.extend(taken);
        r.from = r.from.min(from.min(r.tail_first));
        Ok(out)
    }

    /// Memory for sparse binds from the shared blocks (made room for first at the limit).
    /// (As an image's: never past the limit, never a wait; `None` when there is no room now.)
    pub(super) fn sparse_alloc(&mut self, g: &Gpu, ty: u32, size: u64, align: u64) -> Option<(usize, vk::DeviceMemory, u64, (u64, u64))> {
        if let Some(x) = self.blocks.alloc_in(ty, size, align) {
            return Some(x);
        }
        if !self.make_room(g, BLOCK, ty) {
            if let Some(x) = self.blocks.alloc_in(ty, size, align) {
                return Some(x);
            }
            if self.reuse_retiring(ty) {
                if let Some(x) = self.blocks.alloc_in(ty, size, align) {
                    return Some(x);
                }
            }
            return None;
        }
        if self.device_full > 0 {
            return None;
        }
        self.blocks.alloc_new(g, ty, size, align).inspect_err(|_| {
            self.stats.device_refused += 1;
            self.device_full = DEVICE_FULL_ROUNDS;
        }).ok()
    }
}
