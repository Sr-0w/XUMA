//! The title's copies, resolves, query resolves and labels, as the list builder records them, with the console's copy synchronisation (outside its no-sync modes).

use super::*;

impl ListBuilder {
    /// A texture copy region: between images, from a buffer footprint into an image, or out of an
    /// image into a buffer footprint.
    pub(super) fn copy_texture(&mut self, dst: Option<frame::d3d::TexLoc>, at: [u32; 3], src: Option<frame::d3d::TexLoc>, bx: Option<frame::d3d::Box3>, cat: &dyn Catalog) {
        if let Some(d) = dst {
            self.writes.copy(d.resource);
        }
        use frame::d3d::TexLocKind as K;
        let (Some(d), Some(s)) = (dst, src) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let dst_off = vk::Offset3D { x: at[0] as i32, y: at[1] as i32, z: at[2] as i32 };
        match (d.what, s.what) {
            (K::Subresource(ds), K::Subresource(ss)) => {
                let (Some(di), Some(si)) = (cat.image(d.resource), cat.image(s.resource)) else {
                    self.stats.unknown_buffer += 1;
                    return;
                };
                let (dm, dl, da) = di.subresource(ds);
                let (sm, sl, sa) = si.subresource(ss);
                let full = si.level(sm);
                let (src_off, extent) = match bx {
                    Some(b) => (vk::Offset3D { x: b.left as i32, y: b.top as i32, z: b.front as i32 }, vk::Extent3D { width: b.right.saturating_sub(b.left), height: b.bottom.saturating_sub(b.top), depth: b.back.saturating_sub(b.front).max(1) }),
                    None => (vk::Offset3D::default(), full),
                };
                let r = vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers { aspect_mask: sa, mip_level: sm, base_array_layer: sl, layer_count: 1 },
                    src_offset: src_off,
                    dst_subresource: vk::ImageSubresourceLayers { aspect_mask: da, mip_level: dm, base_array_layer: dl, layer_count: 1 },
                    dst_offset: dst_off,
                    extent,
                };
                self.tape.copy_image(si.image, di.image, &[r]);
                self.stats.copies += 1;
            }
            (K::Subresource(ds), K::Placed { offset, format, width, height, depth, row_pitch }) => {
                let (Some(di), Some(b)) = (cat.image(d.resource), cat.buffer(s.resource)) else {
                    self.stats.unknown_buffer += 1;
                    return;
                };
                let (dm, dl, da) = di.subresource(ds);
                let f = frame::tiling::format(if format == 0 { di.format } else { format }).unwrap_or(frame::tiling::Format { bytes: 4, block: 1, stencil: false });
                let rows = height.div_ceil(f.block);
                let len = u64::from(row_pitch) * u64::from(rows) * u64::from(depth.max(1));
                let Some((buf, boff)) = cat.locate(b.address + offset, len.max(1)) else {
                    self.stats.unknown_buffer += 1;
                    return;
                };
                let (src_off, extent) = match bx {
                    Some(x) => ([x.left, x.top, x.front], vk::Extent3D { width: x.right.saturating_sub(x.left), height: x.bottom.saturating_sub(x.top), depth: x.back.saturating_sub(x.front).max(1) }),
                    None => ([0, 0, 0], vk::Extent3D { width, height, depth: depth.max(1) }),
                };
                let skip = u64::from(src_off[2]) * u64::from(row_pitch) * u64::from(rows) + u64::from(src_off[1] / f.block) * u64::from(row_pitch) + u64::from(src_off[0] / f.block) * u64::from(f.bytes);
                let r = vk::BufferImageCopy {
                    buffer_offset: boff + skip,
                    buffer_row_length: row_pitch / f.bytes.max(1) * f.block,
                    buffer_image_height: rows * f.block,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: da, mip_level: dm, base_array_layer: dl, layer_count: 1 },
                    image_offset: dst_off,
                    image_extent: extent,
                };
                self.tape.copy_to_image(buf, di.image, &[r]);
                self.stats.copies += 1;
            }
            (K::Placed { offset, format, height, depth, row_pitch, .. }, K::Subresource(ss)) => {
                let (Some(si), Some(b)) = (cat.image(s.resource), cat.buffer(d.resource)) else {
                    self.stats.unknown_buffer += 1;
                    return;
                };
                let (sm, sl, sa) = si.subresource(ss);
                let f = frame::tiling::format(if format == 0 { si.format } else { format }).unwrap_or(frame::tiling::Format { bytes: 4, block: 1, stencil: false });
                let rows = height.div_ceil(f.block);
                let len = u64::from(row_pitch) * u64::from(rows) * u64::from(depth.max(1));
                let Some((buf, boff)) = cat.locate(b.address + offset, len.max(1)) else {
                    self.stats.unknown_buffer += 1;
                    return;
                };
                let (src_off, extent) = match bx {
                    Some(x) => (vk::Offset3D { x: x.left as i32, y: x.top as i32, z: x.front as i32 }, vk::Extent3D { width: x.right.saturating_sub(x.left), height: x.bottom.saturating_sub(x.top), depth: x.back.saturating_sub(x.front).max(1) }),
                    None => (vk::Offset3D::default(), si.level(sm)),
                };
                let skip = u64::from(at[2]) * u64::from(row_pitch) * u64::from(rows) + u64::from(at[1] / f.block) * u64::from(row_pitch) + u64::from(at[0] / f.block) * u64::from(f.bytes);
                let r = vk::BufferImageCopy {
                    buffer_offset: boff + skip,
                    buffer_row_length: row_pitch / f.bytes.max(1) * f.block,
                    buffer_image_height: rows * f.block,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: sa, mip_level: sm, base_array_layer: sl, layer_count: 1 },
                    image_offset: src_off,
                    image_extent: extent,
                };
                self.tape.copy_from_image(si.image, buf, &[r]);
                // Title memory the GPU writes: the copies made from those bytes are filled again.
                self.gpu_writes.push((b.address + offset, len.max(1)));
                self.stats.copies += 1;
            }
            _ => self.stats.other_pending += 1,
        }
    }

    /// `ResolveSubresource`: subresource `src_sub` of a multisampled image resolved into
    /// subresource `dst_sub` of a single-sampled one (the device's resolve: the average for
    /// normalised and float formats, one sample for integer ones). A source with one sample is
    /// copied (the API's rule). A depth or stencil resolve is not a device resolve: counted.
    pub(super) fn resolve(&mut self, dst: u64, dst_sub: u32, src: u64, src_sub: u32, cat: &dyn Catalog) {
        self.writes.copy(dst);
        let (Some(di), Some(si)) = (cat.image(dst), cat.image(src)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let (dm, dl, da) = di.subresource(dst_sub);
        let (sm, sl, sa) = si.subresource(src_sub);
        if sa != vk::ImageAspectFlags::COLOR || da != vk::ImageAspectFlags::COLOR || di.samples > 1 {
            self.stats.other_pending += 1;
            self.stats.other_entries |= 1 << (vicrec::Entry::Resolve as u32);
            return;
        }
        let r = vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers { aspect_mask: sa, mip_level: sm, base_array_layer: sl, layer_count: 1 },
            src_offset: vk::Offset3D::default(),
            dst_subresource: vk::ImageSubresourceLayers { aspect_mask: da, mip_level: dm, base_array_layer: dl, layer_count: 1 },
            dst_offset: vk::Offset3D::default(),
            extent: si.level(sm),
        };
        if si.samples > 1 {
            self.tape.resolve_image(si.image, di.image, &[r]);
        } else {
            self.tape.copy_image(si.image, di.image, &[r]);
        }
        self.stats.copies += 1;
    }

    /// A whole resource copied: buffer to buffer, or every subresource of an image.
    pub(super) fn copy_resource(&mut self, dst: u64, src: u64, cat: &dyn Catalog) {
        self.writes.copy(dst);
        if let (Some(d), Some(s)) = (cat.buffer(dst), cat.buffer(src)) {
            return self.copy(dst, 0, src, 0, d.size.min(s.size), cat);
        }
        let (Some(di), Some(si)) = (cat.image(dst), cat.image(src)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let mut regions = [vk::ImageCopy::default(); 16];
        let mips = si.mips.min(di.mips).min(16);
        for (m, r) in regions.iter_mut().enumerate().take(mips as usize) {
            let m = m as u32;
            let layers = vk::ImageSubresourceLayers { aspect_mask: si.aspect, mip_level: m, base_array_layer: 0, layer_count: si.layers.min(di.layers) };
            *r = vk::ImageCopy { src_subresource: layers, src_offset: vk::Offset3D::default(), dst_subresource: vk::ImageSubresourceLayers { aspect_mask: di.aspect, ..layers }, dst_offset: vk::Offset3D::default(), extent: si.level(m) };
        }
        self.tape.copy_image(si.image, di.image, &regions[..mips as usize]);
        self.stats.copies += 1;
    }

    /// `ResolveQueryData` as the D3D12 reference path makes it: plausible results, not measured
    /// ones (occlusion: a million samples passed; binary occlusion: visible; timestamps: the GPU
    /// clock, written again at completion; pipeline statistics: zero), written on the GPU in list
    /// order.
    pub(super) fn resolve_queries(&mut self, kind: u32, count: u32, buffer: u64, offset: u64, cat: &dyn Catalog) {
        let (first, bytes) = match kind {
            0 => (1u64 << 20, 8u64),
            1 => (1, 8),
            2 => (crate::clock::gpu(), 8),
            3 => (0, 88),
            _ => (0, 16),
        };
        let total = u64::from(count) * bytes;
        let Some(b) = cat.buffer(buffer).filter(|b| count > 0 && offset + total <= b.size) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let Some((buf, off)) = cat.locate(b.address + offset, total) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let mut data = vec![0u8; total as usize];
        for i in 0..count as usize {
            data[i * bytes as usize..i * bytes as usize + 8].copy_from_slice(&first.to_le_bytes());
        }
        let (before, after) = barrier::label_release(false);
        self.emit(before);
        self.tape.update_bytes(buf, off, &data);
        self.emit(after);
        if kind == 2 {
            self.stamps.push((b.address + offset, 1, count, bytes));
        } else {
            self.stats.queries_not_measured += u64::from(count);
        }
        self.gpu_writes.push((b.address + offset, total));
        self.stats.labels += 1;
    }

    /// A title label: `bytes` written at title `address` once the work before it is done (the
    /// title's CPU and other queues read it).
    /// `writeback`: the title's flush asks for the texture L2 write-back (`barrier::label_release`).
    pub(super) fn label(&mut self, address: u64, bytes: &[u8], writeback: bool, cat: &dyn Catalog) {
        let Some((buffer, offset)) = cat.locate(address, bytes.len() as u64) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let (before, after) = barrier::label_release(writeback);
        self.emit(before);
        let mut data = [0u8; 8];
        data[..bytes.len()].copy_from_slice(bytes);
        self.tape.op(Op::Update { buffer, offset, data, len: bytes.len() as u8 });
        self.emit(after);
        self.stats.labels += 1;
    }

    pub(super) fn copy(&mut self, dst: u64, dst_offset: u64, src: u64, src_offset: u64, len: u64, cat: &dyn Catalog) {
        // A copy of nothing copies nothing (a zero-sized region is not allowed: VUID-VkBufferCopy-size-01988).
        if len == 0 {
            return;
        }
        let (Some(d), Some(s)) = (cat.buffer(dst), cat.buffer(src)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        let (Some((db, doff)), Some((sb, soff))) = (cat.locate(d.address + dst_offset, len), cat.locate(s.address + src_offset, len)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        self.tape.copy_buffer(sb, db, &[vk::BufferCopy { src_offset: soff, dst_offset: doff, size: len }]);
        self.gpu_writes.push((d.address + dst_offset, len));
        self.stats.copies += 1;
    }

    /// `len` bytes from title address `src` to title address `dst`, through the title window.
    pub(super) fn copy_memory(&mut self, dst: u64, src: u64, len: u64, cat: &dyn Catalog) {
        if len == 0 {
            return;
        }
        let (Some((db, doff)), Some((sb, soff))) = (cat.locate(dst, len), cat.locate(src, len)) else {
            self.stats.unknown_buffer += 1;
            return;
        };
        self.tape.copy_buffer(sb, db, &[vk::BufferCopy { src_offset: soff, dst_offset: doff, size: len }]);
        self.gpu_writes.push((dst, len));
        self.stats.copies += 1;
    }

    /// Before a title copy: the console's copy synchronisation (outside the no-sync copy mode).
    /// Returns the copies made so far (`copy_end`).
    pub(super) fn copy_begin(&mut self) -> u64 {
        self.end_pass();
        if self.no_sync & NO_SYNC_COPY == 0 {
            self.serialize_before(barrier::COPY_OP);
        }
        self.stats.copies
    }

    /// After a title copy (when one was made, outside the no-sync copy mode).
    pub(super) fn copy_end(&mut self, copies: u64) {
        if self.stats.copies != copies && self.no_sync & NO_SYNC_COPY == 0 {
            self.serialize_after(barrier::COPY_OP);
        }
    }

    /// Before a serialised operation of stages and accesses `op`: every earlier command done.
    /// Not again right after the previous serialised operation's own barrier: that operation
    /// waited for everything before it and everything after it waits for it.
    pub(super) fn serialize_before(&mut self, op: (vk::PipelineStageFlags2, vk::AccessFlags2)) {
        if self.tape.ops.len() != self.serialized_at {
            self.emit(barrier::serialized_before(op));
        }
    }

    /// After a serialised operation: every later command waits for it.
    pub(super) fn serialize_after(&mut self, op: (vk::PipelineStageFlags2, vk::AccessFlags2)) {
        self.emit(barrier::serialized_after(op));
        self.serialized_at = self.tape.ops.len();
    }
}
