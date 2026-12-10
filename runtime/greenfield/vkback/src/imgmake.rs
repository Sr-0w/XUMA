//! Making an image for a texture (`make_image`: a placed or object texture, its memory, its first fill) and the
//! indexes `destroy_object` uses to let one go. Moved out of lib.rs unchanged (AGENTS.md rule 4, image-create).

use crate::*;

impl VulkanBackend {
    pub(crate) fn make_image(&mut self, desc: &ResourceDesc, id: u64, key: Option<frame::texture::TexKey>) -> Result<Img, String> {
        umem::texpath::made(id, desc.flags & 7 != 0);
        let made = self.make_image_inner(desc, id, key);
        if made.is_err() {
            umem::texpath::gone(id);
        }
        made
    }

    fn make_image_inner(&mut self, desc: &ResourceDesc, id: u64, key: Option<frame::texture::TexKey>) -> Result<Img, String> {
        if let Some(k) = key.filter(|_| self.live && self.linear_inplace) {
            let t0 = crate::tick::Tick::now();
            let made = self.make_linear_in_place(desc, k)?;
            self.pf("img:  linear in place (try)", t0);
            if let Some(img) = made {
                if let Some(&(address, bytes, ..)) = self.in_place.get(&img.image) {
                    umem::texpath::range(id, address, bytes, true);
                }
                self.tex_in_place += 1;
                return Ok(img);
            }
            // Declined because its pages change after the renderer's position: the copy made below
            // goes at that change (derived.rs).
            if std::mem::take(&mut self.derived.declined) {
                self.derived_copy_behind(id);
            }
        }
        let depth_cap = desc.flags & 2 != 0;
        let (fmt, bpp) = fmt::dxgi(desc.format, depth_cap).ok_or_else(|| format!("DXGI format {} unmapped", desc.format))?;
        let is_depth = fmt::is_depth(fmt);
        let (ty, extent, layers) = match desc.dimension {
            2 => (vk::ImageType::TYPE_1D, vk::Extent3D { width: desc.width as u32, height: 1, depth: 1 }, u32::from(desc.depth_or_array)),
            3 => (vk::ImageType::TYPE_2D, vk::Extent3D { width: desc.width as u32, height: desc.height, depth: 1 }, u32::from(desc.depth_or_array)),
            4 => (vk::ImageType::TYPE_3D, vk::Extent3D { width: desc.width as u32, height: desc.height, depth: u32::from(desc.depth_or_array) }, 1),
            _ => return Err("not a texture".into()),
        };
        let mut mips = desc.mip_levels();
        if desc.mips == 0 {
            // Counted: MipLevels 0 used to make one level here while the fill counted the chain.
            self.note("texture with MipLevels 0 (full chain)", || format!("{}x{} fmt {} -> {mips} levels", desc.width, desc.height, desc.format));
        }
        let (mut extent, mut base) = (extent, 0);
        // A placed texture read from a level other than 0: only the levels from there on.
        if let (true, Some(k @ frame::texture::TexKey::Placed { .. }), Some(&first)) = (self.live && desc.flags & 7 == 0, key, self.held_from.get(&id)) {
            base = self.tex.as_mut().and_then(|p| p(&k)).map_or(0, |(info, _)| info.base_level(first)).min(mips - 1);
            if base > 0 {
                extent = vk::Extent3D { width: (extent.width >> base).max(1), height: (extent.height >> base).max(1), depth: 1 };
                mips -= base;
                self.base_images += 1;
            }
        }
        let tp = crate::tick::Tick::now();
        let props = unsafe { self.d.instance.get_physical_device_format_properties(self.d.phys, fmt) }.optimal_tiling_features;
        self.pf("img:   of which format properties (vkGetPhysicalDeviceFormatProperties)", tp);
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let extended = self.storage_needs_extended_usage(desc, fmt, props);
        if props.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) || extended {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        self.census_target(desc, fmt, is_depth || props.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT));
        if is_depth {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else if props.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
        if extended {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        if ty == vk::ImageType::TYPE_2D && layers % 6 == 0 && extent.width == extent.height {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if ty == vk::ImageType::TYPE_3D {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        let ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty)
            .format(fmt)
            .extent(extent)
            .mip_levels(mips)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::from_raw(desc.samples.max(1)))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        unsafe {
            let t0 = crate::tick::Tick::now();
            let image = self.d.dev.create_image(&ci, None).map_err(|e| format!("create_image {desc:?}: {e}"))?;
            self.pf("img:   of which vkCreateImage", t0);
            let tq = crate::tick::Tick::now();
            let req = self.d.dev.get_image_memory_requirements(image);
            self.pf("img:   of which vkGetImageMemoryRequirements", tq);
            let tq = crate::tick::Tick::now();
            // Live: from a block (one allocation per 256 MiB, not per image); its memory is null in
            // the Img and goes back to the arena with the image.
            let ty = self.d.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL);
            // (E3 S0: the requester, for the census of blocks made past the limit.)
            let (class, who) = if desc.flags & 7 != 0 { (crate::arena::Class::Written, "a GPU-written image") } else { (crate::arena::Class::Copy, "a texture copy") };
            let sub = if self.live { ty.and_then(|ty| self.arena_memory(ty, class, req, who)) } else { None };
            let mem = match sub {
                Some((m, off, piece)) => {
                    let tb = crate::tick::Tick::now();
                    self.d.dev.bind_image_memory(image, m, off).map_err(|e| e.to_string())?;
                    self.pf("img:    of which vkBindImageMemory", tb);
                    self.arena_of.insert(image, piece);
                    vk::DeviceMemory::null()
                }
                None => {
                    let mem = self.own_memory(req)?;
                    self.d.dev.bind_image_memory(image, mem, 0).map_err(|e| e.to_string())?;
                    mem
                }
            };
            self.pf("img:   of which arena/own memory + vkBindImageMemory", tq);
            self.pf("img:  vkCreateImage + memory (arena or own)", t0);
            let aspect = aspect_of(fmt, false);
            let range = vk::ImageSubresourceRange::default().aspect_mask(aspect_of(fmt, true)).level_count(vk::REMAINING_MIP_LEVELS).layer_count(vk::REMAINING_ARRAY_LAYERS);
            let clear_color = vk::ClearColorValue::default();
            let clear_depth = vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 };
            // Live: the clear only for images no fill covers (a filled texture is all overwritten).
            let live = self.live;
            if live {
                self.texw.queue_img_barrier(image, range);
            } else {
                self.record_setup(|d, cb| {
                    let b = img_init_barrier(image, range);
                    let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&b));
                    d.dev.cmd_pipeline_barrier2(cb, &dep);
                    if is_depth {
                        d.dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &clear_depth, &[range]);
                    } else {
                        d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear_color, &[range]);
                    }
                })?;
            }
            let _ = aspect;
            let img = Img { image, mem, desc: *desc, fmt, bpp, layers, mips, depth: is_depth, base, epoch: crate::imgview::next_epoch() };
            let t0 = crate::tick::Tick::now();
            self.upload(id, &img, key)?;
            self.pf("img:  upload (provider, fill prepare, record)", t0);
            if live && !self.tex_filled(id) {
                self.texw.queue_img_clear(image, range, is_depth);
            }
            Ok(img)
        }
    }

    /// Emits one batched `UNDEFINED -> GENERAL` `cmd_pipeline_barrier2` for all pending setup
    /// images, followed by any pending whole-image zero clears.
    pub(crate) fn flush_pending_img_barriers(&mut self) -> Result<(), String> {
        let (pending, clears) = self.texw.take_pending_img_setup();
        if pending.is_empty() && clears.is_empty() {
            return Ok(());
        }
        let barriers: Vec<vk::ImageMemoryBarrier2<'_>> = pending.into_iter().map(|(image, range)| img_init_barrier(image, range)).collect();
        let clear_color = vk::ClearColorValue::default();
        let clear_depth = vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 };
        self.record_setup(|d, cb| unsafe {
            if !barriers.is_empty() {
                let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                d.dev.cmd_pipeline_barrier2(cb, &dep);
            }
            let cleared = !clears.is_empty();
            for (image, range, is_depth) in clears {
                if is_depth {
                    d.dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &clear_depth, &[range]);
                } else {
                    d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear_color, &[range]);
                }
            }
            // The clears are ordered before whatever the same setup work writes into these images
            // next (the fill of a texture whose first fill was refused and whose page arrived before
            // this work was submitted: clear and fill are two transfer writes of one image, and
            // without a barrier between them the fill's texels could be cleared again; seen as a
            // varying part of a GPU-written copy reading zeros, docs/xuma/texture-latency.md 10).
            if cleared {
                let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[m], &[], &[]);
            }
        })
    }

    /// Live: a linear console texture as a linear-tiling image bound over its own title memory
    /// (umem): no fill, no refresh, the title's writes are the image's, and shaders' writes through
    /// unordered views are the title's (one memory, as on the console: the ocean's linear maps the
    /// CPU reads for simulation, texback.rs). Only where the layouts agree: not block compressed,
    /// not a render target or depth (B2), the memory type and alignment fitting, and every level's and
    /// layer's offset, row pitch and depth pitch the driver gives equal to the console's linear layout
    /// (`TextureInfo::linear_subresources`). `None`: made the usual way (filled).
    ///
    /// E3 S5: levels, layers and 3D (S1, `vk-linprobe`: the driver's LINEAR layout is the console's
    /// for every shape probed); before, one level and one layer of a 2D texture only.
    pub(crate) fn make_linear_in_place(&mut self, desc: &ResourceDesc, k: frame::texture::TexKey) -> Result<Option<Img>, String> {
        const TARGET: u32 = 1 | 2;
        const UNORDERED: u32 = 4;
        // `XUMA_INPLACE_WHY=1`: why linear console textures are not made in place, counted by
        // cause (one provider question more per texture to know its layout first).
        let why_on = inplace_why_on();
        let linear = why_on && self.tex.as_mut().and_then(|p| p(&k)).is_some_and(|(i, _)| matches!(i.tiling, frame::texture::Tiling::Linear));
        let out = |cause: usize| {
            if linear {
                INPLACE_WHY[cause].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(None)
        };
        if !matches!(desc.dimension, 2..=4) {
            return out(0);
        }
        if desc.flags & TARGET != 0 {
            return out(1);
        }
        if desc.samples > 1 {
            return out(2);
        }
        let uav = desc.flags & UNORDERED != 0;
        let Some((fmt, bpp)) = fmt::dxgi(desc.format, false) else { return out(3) };
        if fmt::is_depth(fmt) {
            return out(4);
        }
        if fmt::is_bc(fmt) {
            return out(5);
        }
        let Some(info) = self.tex.as_mut().and_then(|p| p(&k)).map(|(i, _)| i) else { return out(6) };
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { return out(6) };
        let three = desc.dimension == 4;
        // 1D (vk395: 12,846 linear 1D textures were filled and guarded; the usual image is TYPE_1D
        // too, imgmake `make_image`).
        let one_d = desc.dimension == 2;
        let (w, h) = (desc.width as u32, if one_d { 1 } else { desc.height.max(1) });
        let (depth, layers) = if three { (u32::from(desc.depth_or_array).max(1), 1) } else { (1, u32::from(desc.depth_or_array).max(1)) };
        let mips = desc.mip_levels();
        // The whole chain from level 0 (a texture held from a higher level is filled).
        if info.mips != mips || info.subresources.first().is_some_and(|s| s.mip != 0) || (!three && info.layers != layers) {
            return out(7);
        }
        let Some((bytes, subs)) = info.linear_subresources() else { return out(8) };
        if tiled_bytes < bytes {
            return out(9);
        }
        // Stage M4: the address is resolved now, on the CPU, where the title's remaps took effect at
        // their calls. If the title changed these pages after the event being handled, the memory
        // there now is not this event's: a copy (filled through the title window, whose rebinds are
        // ordered with the submissions) stands in until event processing reaches the change.
        // The memory of the pages the address showed at the event being handled (umem: one
        // identity per page, C1), from one question that holds the mapping book, the ledger and the
        // pending changes together (`Memory::in_place`; vk233: the book and the ledger were asked
        // apart, and a page of the book had no ledger record yet).
        umem::derived::advance(self.cur_seq);
        // One run of memory, or (the pages scattered over several of the title's mappings, the
        // texture on a page boundary) page by page: a sparse image bound to each page, as umem's
        // windows are (vk398: 6,220 linear textures kept as guarded copies so; the driver takes
        // SPARSE_BINDING with LINEAR tiling at 64 KiB, vk-linprobe).
        enum Over {
            Run(vk::DeviceMemory, u64, u64, u32),
            Pages(Vec<(vk::DeviceMemory, u64, u32)>),
        }
        let pending = |be: &mut Self| {
            be.note("linear texture not in place yet: its title pages change after the event being handled (a copy until then)", || format!("{w}x{h} fmt {} at {address:#x}+{bytes:#x}", desc.format));
            be.derived.declined = true;
        };
        let over = match self.tm.as_ref().map(|t| t.m.in_place(address as usize, bytes)) {
            Some(umem::InPlace::Memory(mem, off, remaining, ty)) => Over::Run(mem, off, remaining, ty),
            Some(umem::InPlace::Pending) => {
                pending(self);
                return out(10);
            }
            Some(umem::InPlace::No) if address % 0x10000 == 0 && inplace_pages_on() && self.tm.as_ref().is_some_and(|t| t.m.sparse_aliased()) => {
                match self.tm.as_ref().map(|t| t.m.in_place_pages(address as usize, bytes)) {
                    Some(umem::InPlacePages::Pages(p)) => Over::Pages(p),
                    Some(umem::InPlacePages::Pending) => {
                        pending(self);
                        return out(10);
                    }
                    _ => return out(15),
                }
            }
            Some(umem::InPlace::No) if address % 0x10000 != 0 => return out(14),
            Some(umem::InPlace::No) | None => return out(11),
        };
        let sparse = matches!(over, Over::Pages(_));
        let feats = unsafe { self.d.instance.get_physical_device_format_properties(self.d.phys, fmt) }.linear_tiling_features;
        if !feats.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) || (uav && !feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)) {
            return out(12);
        }
        // Unordered views store to it; ClearUnorderedAccessView clears it as a transfer.
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | if uav { vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST } else { vk::ImageUsageFlags::empty() };
        let ty_img = if three {
            vk::ImageType::TYPE_3D
        } else if one_d {
            vk::ImageType::TYPE_1D
        } else {
            vk::ImageType::TYPE_2D
        };
        // The views the usual image allows (cube views of square arrays of six, 2D views of 3D):
        // in place only where the driver allows them with LINEAR tiling.
        let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
        if sparse {
            flags |= vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_ALIASED;
        }
        if !three && !one_d && layers % 6 == 0 && w == h {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if three {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        let allowed = unsafe { self.d.instance.get_physical_device_image_format_properties(self.d.phys, fmt, ty_img, vk::ImageTiling::LINEAR, usage, flags) };
        let fits_limits = allowed.is_ok_and(|p| p.max_mip_levels >= mips && p.max_array_layers >= layers && p.max_extent.width >= w && p.max_extent.height >= h && p.max_extent.depth >= depth);
        if !fits_limits {
            self.note("linear texture not in place (the driver does not allow this shape with LINEAR tiling)", || format!("{w}x{h}x{depth} levels {mips} layers {layers} fmt {} flags {flags:?}", desc.format));
            return out(13);
        }
        let ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty_img)
            .format(fmt)
            .extent(vk::Extent3D { width: w, height: h, depth })
            .mip_levels(mips)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(usage)
            .initial_layout(vk::ImageLayout::PREINITIALIZED);
        unsafe {
            let Ok(image) = self.d.dev.create_image(&ci, None) else { return Ok(None) };
            let req = self.d.dev.get_image_memory_requirements(image);
            // Every level and layer where the console has it.
            let differ = subs.iter().find(|&&(level, layer, offset, row, depth_pitch)| {
                let l = self.d.dev.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: level, array_layer: layer });
                // (A 1D image has one row: its row pitch says nothing; each level's and layer's offset does.)
                l.offset != offset || (!one_d && l.row_pitch != row) || (three && l.depth_pitch != depth_pitch)
            });
            let fits = differ.is_none()
                && subs.len() == (mips * layers) as usize
                && match &over {
                    Over::Run(_, off, remaining, ty) => req.memory_type_bits & (1 << ty) != 0 && off % req.alignment.max(1) == 0 && req.size <= *remaining && req.size <= bytes,
                    // Every page's memory type allowed; the image's pages are the title's 64 KiB pages
                    // (the last one may reach past the texture, into the page the title has there).
                    Over::Pages(p) => 0x10000 % req.alignment.max(1) == 0 && req.size <= p.len() as u64 * 0x10000 && p.iter().all(|&(_, _, ty)| req.memory_type_bits & (1 << ty) != 0),
                };
            if !fits {
                self.note("linear texture not in place (layout or memory does not fit)", || format!("{w}x{h}x{depth} levels {mips} layers {layers} fmt {} sparse {sparse}: first differing subresource {differ:?}, align {:#x} size {} console {bytes}", desc.format, req.alignment, req.size));
                self.d.dev.destroy_image(image, None);
                return out(13);
            }
            match &over {
                Over::Run(mem, off, _, _) => {
                    if self.d.dev.bind_image_memory(image, *mem, *off).is_err() {
                        self.d.dev.destroy_image(image, None);
                        return Ok(None);
                    }
                }
                Over::Pages(p) => {
                    let n = req.size.div_ceil(0x10000) as usize;
                    let pages: Vec<(vk::DeviceMemory, u64)> = p[..n].iter().map(|&(m, o, _)| (m, o)).collect();
                    // Bound in umem's next flush, which every submission that reads it waits for.
                    if let Some(t) = self.tm.as_ref() {
                        t.m.bind_image_pages(image, &pages);
                    }
                    IN_PLACE_SPARSE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            // PREINITIALIZED -> GENERAL keeps the contents (the title's).
            self.record_setup(|d, cb| {
                let b = vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::PREINITIALIZED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags::HOST_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(vk::REMAINING_MIP_LEVELS).layer_count(vk::REMAINING_ARRAY_LAYERS));
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
            })?;
            self.count_tiling(&info);
            if mips > 1 || layers > 1 || three {
                self.in_place_shapes += 1;
            }
            // The image is these pages (C1): it goes when the title shows other pages at the address
            // or these pages elsewhere (derived.rs).
            let registration = self.derived_register(umem::derived::Kind::InPlaceImage, &[(address, bytes)], crate::derived::Owner::InPlace(image), false);
            self.in_place.insert(image, (address, bytes, uav, registration));
            if uav {
                crate::sync::reach::uav_image(image, Some((address, bytes)));
                self.card_hazard(address, bytes, umem::cardcopy::Evict::InPlace);
                self.replica_hazard(address, bytes, umem::replica::Evict::InPlace);
            }
            // The memory is umem's: never freed with the image (a null memory frees nothing).
            Ok(Some(Img { image, mem: vk::DeviceMemory::null(), desc: *desc, fmt, bpp, layers, mips, depth: false, base: 0, epoch: crate::imgview::next_epoch() }))
        }
    }

    /// `targets_at[address] = id`, with the ids' counts (`target_ids`) kept.
    pub(crate) fn target_at(&mut self, address: u64, id: u64) {
        *self.target_ids.entry(id).or_insert(0) += 1;
        if let Some(old) = self.targets_at.insert(address, id) {
            if let Some(n) = self.target_ids.get_mut(&old) {
                *n -= 1;
                if *n == 0 {
                    self.target_ids.remove(&old);
                }
            }
        }
    }
}

fn img_init_barrier(image: vk::Image, range: vk::ImageSubresourceRange) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image)
        .subresource_range(range)
}

impl VulkanBackend {
    /// Pass E memory at each Execute: bottom levels due for compaction (`hwrt_compact_due`).
    pub(crate) fn hwrt_execute_upkeep(&mut self) {
        if self.hwrt.is_some()
            && let Some(cb) = self.cb
        {
            let cb = self.pre_op(cb, "op: copy");
            self.hwrt_compact_due(cb);
        }
    }

    /// Images bound in place over title memory now.
    pub fn in_place_images(&self) -> usize {
        self.in_place.len()
    }

    /// An image bound in place leaves the register (retired, destroyed or dropped) and its
    /// registration ends.
    pub(crate) fn forget_in_place(&mut self, image: vk::Image) {
        if let Some((_, _, uav, registration)) = self.in_place.remove(&image) {
            if uav {
                crate::sync::reach::uav_image(image, None);
            }
            self.derived_drop(registration);
        }
    }

    /// The work being recorded uses `image`: if it is bound in place, its pages must still be the
    /// title's at that address (a rule-32 error otherwise: `umem::derived::check_use`).
    pub(crate) fn in_place_use(&self, image: vk::Image, what: &str) {
        if let Some(&(.., registration)) = self.in_place.get(&image) {
            self.derived_use(registration, what);
        }
    }

    /// Pass C, stage M4: an image over title memory shows what the title's address shows. The pages
    /// under it changed (`derived_reach`): it goes, as a superseded placed texture does (its slots
    /// null and re-resolved, its key forgotten); named again, it is made over the memory there then.
    pub(crate) fn drop_stale_in_place(&mut self, image: vk::Image) {
        // For the instrument: whether its address still shows memory (remapped: the texture is
        // due again there) or nothing (the title unmapped it: nothing to make until it maps again).
        let unmapped = self.in_place.get(&image).is_some_and(|e| self.tm.as_ref().is_some_and(|t| t.locate(e.0).is_none()));
        if unmapped {
            if let Some(id) = self.images.iter().find(|(_, i)| i.image == image).map(|(&id, _)| id) {
                umem::texpath::gone_as(id, umem::texpath::Gone::StaleUnmapped);
            }
        }
        self.forget_in_place(image);
        let Some(id) = self.images.iter().find(|(_, i)| i.image == image).map(|(&id, _)| id) else { return };
        self.drop_stale_texture(id, "in-place image dropped: its title address was remapped or freed (made again over the memory there when named)");
    }

    /// Texture `id` no longer stands for its title memory: its slots read null and are resolved
    /// again, its placed key is forgotten and the object goes; named again, it is made anew.
    pub(crate) fn drop_stale_texture(&mut self, id: u64, why: &str) {
        if !self.images.contains_key(&id) {
            return;
        }
        let heap = self.view_heaps.first().map_or(0, |&(s, _)| s);
        // Read again from title memory at the next Execute and written again (`Release::Reread`,
        // as when an image is replaced by one with more levels): the title's descriptor did not
        // change, only the pages under its texture did. Until 2026-12-06 these went to
        // `superseded`, which waits for the title to write the slot again: it never does, and
        // the slot read null from then on (docs/xuma/texture-latency.md 6, vk151: 6,225 of
        // 6,235 dropped in-place textures never shown again).
        let released = self.slots_release(id, crate::slotrelease::Release::Reread, heap, None);
        self.count_remade(crate::remade::Why::Supersede, released);
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::StaleNulled, released as u64);
        self.texp_life(id, crate::mattrack::texpresence::Life::LetGo);
        self.note(why, || format!("id {id:#x}"));
        umem::texpath::gone_as(id, umem::texpath::Gone::Stale);
        if let Some(key) = self.placed_keys.remove(&id) {
            // A placed texture: its key is forgotten; the slot read again makes a new one.
            self.placed_ids.remove(&key);
            self.placed_at.remove(&(key.0, id));
            self.destroy_object(id);
            return;
        }
        // The title's resource lives on: only our image of it goes. It stays a texture to make
        // (`lazy`, as one let go idle), so that the slot read again, or a copy that names it, makes
        // it over the pages there then. `destroy_object` forgot the resource for good here until
        // 2026-12-06: the live loop makes an object once, at its creation event, so nothing made
        // it again and its slots read null from then on (docs/xuma/texture-latency.md 6).
        let Some(img) = self.images.remove(&id) else { return };
        let key = self.tex_key_of(id);
        self.lazy.insert(id, (img.desc, key));
        self.unnamed_drop(id);
        let views = self.take_views(img.image);
        self.retire_image(img, views, "image dropped as its title pages changed while descriptors show it");
        if self.texw.watched(id) {
            self.texw.remove(id);
            self.texw.publish();
        }
        self.tex_keys.remove(&id);
        self.fill_info.remove(&id);
        self.texback_drop_job(id);
        self.derived_texture_gone(id);
    }
}

/// Causes of [`VulkanBackend::make_linear_in_place`] declining a linear console texture
/// (`XUMA_INPLACE_WHY=1`), in the order of its checks.
pub(crate) const INPLACE_WHY_NAMES: [&str; 16] = ["not 1D, 2D or 3D", "render target", "multisampled", "format unknown", "depth", "block compressed", "not from title memory", "levels or layers held apart", "no linear layout", "title memory shorter", "pages change after the event", "memory not umem's", "format not sampled with LINEAR tiling", "shape or layout the driver gives differs", "scattered pages, not on a 64 KiB page", "scattered pages, refused page by page"];
pub(crate) static INPLACE_WHY: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

pub(crate) fn inplace_why_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_INPLACE_WHY").is_ok_and(|v| v.trim() == "1"))
}

/// One line of [`INPLACE_WHY`] (None when off or nothing counted).
pub(crate) fn inplace_why_line() -> Option<String> {
    if !inplace_why_on() {
        return None;
    }
    let parts: Vec<String> = INPLACE_WHY.iter().zip(INPLACE_WHY_NAMES).filter_map(|(n, w)| {
        let n = n.load(std::sync::atomic::Ordering::Relaxed);
        (n > 0).then(|| format!("{w} {n}"))
    }).collect();
    let no: Vec<u64> = umem::inplace::IN_PLACE_NO.iter().map(|n| n.load(std::sync::atomic::Ordering::Relaxed)).collect();
    (!parts.is_empty()).then(|| {
        format!(
            "  linear textures not made in place, by cause (since the start): {}; umem's \"no\" (all textures): no mapping {}, past its mapping into contiguous ones of the same chunk {}, past it otherwise {}, book and ledger differ {}, no memory {}",
            parts.join(", "),
            no[0],
            no[1],
            no[2],
            no[3],
            no[4]
        )
    })
}

/// Linear textures made in place page by page (sparse, their pages scattered), since the start.
pub(crate) static IN_PLACE_SPARSE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `XUMA_INPLACE_PAGES=0` (A/B): no linear texture made in place page by page (sparse).
fn inplace_pages_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_INPLACE_PAGES").map_or(true, |v| v.trim() != "0"))
}
