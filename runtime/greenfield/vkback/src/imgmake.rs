//! Making an image for a texture (`make_image`: a placed or object texture, its memory, its first fill) and the
//! indexes `destroy_object` uses to let one go. Moved out of lib.rs unchanged (AGENTS.md rule 4, image-create).

use crate::*;

impl VulkanBackend {
    pub(crate) fn make_image(&mut self, desc: &ResourceDesc, id: u64, key: Option<frame::texture::TexKey>) -> Result<Img, String> {
        // Past the VRAM line, a texture filled from title memory goes to GTT (`texture_place`, srclife.rs); taken here
        // so no other image takes it.
        let gtt_wanted = std::mem::take(&mut self.life.next_in_gtt);
        if let Some(k) = key.filter(|_| self.live && self.linear_inplace) {
            let t0 = crate::tick::Tick::now();
            let made = self.make_linear_in_place(desc, k)?;
            self.pf("img:  linear in place (try)", t0);
            if let Some(img) = made {
                self.tex_in_place += 1; self.arena.made(img.image, self.last_draw_serial);
                return Ok(img);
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
            let gtt = gtt_wanted.then(|| self.gtt_memory_type(req.memory_type_bits)).flatten();
            let ty = gtt.or_else(|| self.d.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL));
            let sub = if self.live { ty.and_then(|ty| self.arena_memory(image, ty, req)) } else { None };
            let mem = match sub {
                Some((m, off, piece)) => {
                    let tb = crate::tick::Tick::now();
                    self.d.dev.bind_image_memory(image, m, off).map_err(|e| e.to_string())?;
                    self.pf("img:    of which vkBindImageMemory", tb);
                    self.arena_of.insert(image, piece);
                    if gtt.is_some() {
                        self.life.in_gtt(image, req.size);
                    }
                    vk::DeviceMemory::null()
                }
                None => {
                    let mem = self.own_memory(req, image)?;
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
            let img = Img { image, mem, desc: *desc, fmt, bpp, layers, mips, depth: is_depth, base };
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
            for (image, range, is_depth) in clears {
                if is_depth {
                    d.dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &clear_depth, &[range]);
                } else {
                    d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear_color, &[range]);
                }
            }
        })
    }

    /// Live: a linear console texture as a linear-tiling image bound over its own title memory
    /// (umem): no fill, no refresh, the title's writes are the image's, and shaders' writes through
    /// unordered views are the title's (one memory, as on the console: the ocean's linear maps the
    /// CPU reads for simulation, texback.rs). Only where the layouts agree: 2D, one mip and layer, not
    /// block compressed, not a render target or depth, the driver's row pitch equal to the console's
    /// (256-byte rows), the memory type and alignment fitting. `None`: made the usual way (filled).
    pub(crate) fn make_linear_in_place(&mut self, desc: &ResourceDesc, k: frame::texture::TexKey) -> Result<Option<Img>, String> {
        const TARGET: u32 = 1 | 2;
        const UNORDERED: u32 = 4;
        if desc.dimension != 3 || desc.flags & TARGET != 0 || desc.samples > 1 || desc.depth_or_array > 1 || desc.mip_levels() > 1 {
            return Ok(None);
        }
        let uav = desc.flags & UNORDERED != 0;
        let Some((fmt, bpp)) = fmt::dxgi(desc.format, false) else { return Ok(None) };
        if fmt::is_depth(fmt) || fmt::is_bc(fmt) {
            return Ok(None);
        }
        let Some(info) = self.tex.as_mut().and_then(|p| p(&k)).map(|(i, _)| i) else { return Ok(None) };
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { return Ok(None) };
        if info.tiling != frame::texture::Tiling::Linear || info.mips != 1 || info.layers != 1 {
            return Ok(None);
        }
        let (w, h) = (desc.width as u32, desc.height.max(1));
        let pitch = (u64::from(w) * u64::from(bpp)).next_multiple_of(256);
        if tiled_bytes < pitch * u64::from(h) {
            return Ok(None);
        }
        // Pass A: bound in place, its pages stay in RAM (umem pins them); None if part of it is in VRAM.
        let Some((mem, off, remaining, ty)) = self.tm.as_ref().and_then(|t| t.m.memory_in_place(address as usize, pitch * u64::from(h))) else { return Ok(None) };
        let feats = unsafe { self.d.instance.get_physical_device_format_properties(self.d.phys, fmt) }.linear_tiling_features;
        if !feats.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) || (uav && !feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)) {
            return Ok(None);
        }
        // Unordered views store to it; ClearUnorderedAccessView clears it as a transfer.
        let usage = if uav { vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST } else { vk::ImageUsageFlags::empty() };
        let ci = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D)
            .format(fmt)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | usage)
            .initial_layout(vk::ImageLayout::PREINITIALIZED);
        unsafe {
            let Ok(image) = self.d.dev.create_image(&ci, None) else { return Ok(None) };
            let layout = self.d.dev.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, array_layer: 0 });
            let req = self.d.dev.get_image_memory_requirements(image);
            let fits = layout.offset == 0 && layout.row_pitch == pitch && req.memory_type_bits & (1 << ty) != 0 && off % req.alignment.max(1) == 0 && req.size <= remaining;
            if !fits {
                self.note("linear texture not in place (layout or memory does not fit)", || format!("{w}x{h} fmt {} pitch {pitch} driver {} off {off:#x} align {:#x} size {}/{remaining}", desc.format, layout.row_pitch, req.alignment, req.size));
                self.d.dev.destroy_image(image, None);
                return Ok(None);
            }
            if self.d.dev.bind_image_memory(image, mem, off).is_err() {
                self.d.dev.destroy_image(image, None);
                return Ok(None);
            }
            // PREINITIALIZED -> GENERAL keeps the contents (the title's).
            self.record_setup(|d, cb| {
                let b = vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::PREINITIALIZED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags::HOST_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1));
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
            })?;
            self.count_tiling(&info);
            self.in_place.insert(image, (address, pitch * u64::from(h), mem, off, uav, false));
            self.in_place_at.insert(address, image);
            umem::watch_unmaps();
            // The memory is umem's: never freed with the image (a null memory frees nothing).
            Ok(Some(Img { image, mem: vk::DeviceMemory::null(), desc: *desc, fmt, bpp, layers: 1, mips: 1, depth: false, base: 0 }))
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
    /// G investigation: every image bound in place whose title address is now backed by other
    /// memory than the image's binding (the title remapped or freed it): the image writes (UAV) or
    /// reads the old physical pages. One line per image, the first time; counts of all checked.
    pub(crate) fn check_in_place(&mut self) -> Vec<String> {
        let Some(tm) = self.tm.as_ref() else { return vec![] };
        let mut out = vec![];
        let mut stale = vec![];
        if self.in_place_unmapped > 0 && self.frame_no % 300 == 0 {
            out.push(format!("  in-place images dropped at Executes for unmapped/remapped title memory: {} so far", self.in_place_unmapped));
        }
        let live: usize = self.in_place.len();
        for (image, (address, len, mem, off, uav, said)) in self.in_place.iter_mut() {
            if *said {
                continue;
            }
            let now = tm.m.memory_at(*address as usize);
            if now != Some((*mem, *off)) {
                *said = true;
                stale.push(*image);
                let tl = umem::timeline::hole("in-place image over title memory", *address);
                out.push(format!(
                    "  in-place image no longer over its title memory (G): image {:?} at {address:#x}+{len:#x} unordered {uav}: bound to {:?}+{off:#x}, title address now {:?} {tl} ({live} in-place images)",
                    image, mem, now
                ));
            }
        }
        // Pass C: an image over title memory shows what the title's address shows now. One whose
        // address was remapped or freed goes, as a superseded placed texture does (its slots null and
        // re-resolved, its key forgotten): named again, it is made over the memory there now.
        if inplace_drop() {
            for image in stale {
                self.drop_stale_in_place(image);
            }
        }
        out
    }

    /// Pass C, at each Execute (before its slots are read): images bound in place over a title range
    /// umem unmapped or remapped since the last call go now, before any list of this submission
    /// uses them (`check_in_place` at presents stays as the check that none was missed).
    /// Title ranges umem unmapped or remapped since the last call (`umem::take_unmapped`), drained
    /// once and given to every object derived from title memory: in-place images and hardware RT
    /// structures (CONTRACTS.md C5).
    pub(crate) fn title_unmapped(&mut self) {
        if self.in_place.is_empty() && self.hwrt.is_none() {
            return;
        }
        let ranges = umem::take_unmapped();
        if ranges.is_empty() {
            return;
        }
        self.drop_unmapped_in_place(&ranges);
        let serial = self.serial + 1;
        if let Some(h) = self.hwrt.as_mut() {
            h.forget_over(&ranges, serial);
            // The forgotten top levels' table entries show the empty one before anything recorded
            // from now on, in the submission their structures stay alive through (`graves`).
            if let Some(cb) = self.cb {
                let cb = self.pre_op(cb, "op: copy");
                self.hwrt_publish_tops(cb);
            }
        }
    }

    /// Pass E memory at each Execute: bottom levels due for compaction (`hwrt_compact_due`).
    pub(crate) fn hwrt_execute_upkeep(&mut self) {
        if self.hwrt.is_some()
            && let Some(cb) = self.cb
        {
            let cb = self.pre_op(cb, "op: copy");
            self.hwrt_compact_due(cb);
        }
    }

    fn drop_unmapped_in_place(&mut self, ranges: &[(u64, u64)]) {
        if self.in_place.is_empty() || !inplace_drop() {
            return;
        }
        // The largest in-place image (bounds the look-back below each range's start).
        const MOST: u64 = 64 << 20;
        let mut hit = Vec::new();
        for &(s, n) in ranges {
            for (&at, &image) in self.in_place_at.range(s.saturating_sub(MOST)..s + n) {
                if let Some(&(_, len, ..)) = self.in_place.get(&image) {
                    if at + len > s {
                        hit.push(image);
                    }
                }
            }
        }
        hit.sort_unstable_by_key(|i| vk::Handle::as_raw(*i));
        hit.dedup();
        for image in hit {
            self.in_place_unmapped += 1;
            self.drop_stale_in_place(image);
        }
    }

    /// An image bound in place leaves both registers (retired, destroyed or dropped).
    pub(crate) fn forget_in_place(&mut self, image: vk::Image) {
        if let Some((address, ..)) = self.in_place.remove(&image) {
            if self.in_place_at.get(&address) == Some(&image) {
                self.in_place_at.remove(&address);
            }
        }
    }

    fn drop_stale_in_place(&mut self, image: vk::Image) {
        self.forget_in_place(image);
        let Some(id) = self.images.iter().find(|(_, i)| i.image == image).map(|(&id, _)| id) else { return };
        let heap = self.view_heaps.first().map_or(0, |&(s, _)| s);
        let slots: Vec<u32> = self.img_slots.remove(&id).unwrap_or_default().into_iter().filter(|&s| self.slot_img.get(s as usize) == Some(&id)).collect();
        self.count_remade(crate::remade::Why::Supersede, slots.len());
        for s in slots {
            self.slot_set(s, None);
            self.write_null_slot(s);
            self.superseded.push(heap + u64::from(s) * 32);
        }
        if let Some(key) = self.placed_keys.remove(&id) {
            self.placed_ids.remove(&key);
            self.placed_at.remove(&(key.0, id));
        }
        self.note("in-place image dropped: its title address was remapped or freed (made again over the memory there when named)", || format!("id {id:#x}"));
        self.destroy_object(id);
    }
}

/// Pass C diagnostic switch (`VKB_INPLACE_DROP=0`: in-place images whose title memory changed are
/// only reported, not dropped), to tell its effect from others (device loss study, 2026-12-05).
fn inplace_drop() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VKB_INPLACE_DROP").map_or(true, |v| v != "0"))
}

