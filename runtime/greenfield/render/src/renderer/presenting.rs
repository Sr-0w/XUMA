//! A title Present on the render core: the presented image to the swapchain, the frame's end.

use super::*;

impl Renderer {
    /// The title's present: its first resource's image blitted to the window, after the frame.
    pub(super) fn present(&mut self, resources: &[u64]) {
        let noted_rect = self.review.present_take();
        self.debug_at_present();
        self.placed_census();
        self.placed_pressure();
        self.keep_room();
        if self.dumper.as_ref().is_some_and(|d| d.due()) {
            self.audit_textures();
            self.dump_pick_textures();
        }
        let Some(img) = resources.first().and_then(|&r| self.images.get(r)) else {
            self.presenter.stats.no_image += 1;
            return;
        };
        let (src, extent) = (img.image, vk::Extent2D { width: img.extent.width, height: img.extent.height });
        // The part of the image the title shows (its source rectangle, kept inside the image).
        let shown_rect = self.review.present_rect(noted_rect, extent);
        let aspect = if img.depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        // A capture (xuma-debug): its copies go into this Present's command buffer; a worker
        // finishes it once the GPU reached the Present's timeline value.
        let capture_shot = crate::dump::Shot { image: src, format: img.format, extent, mip: 0, layer: 0, depth: img.depth, resource: resources[0], title: 0, copies_in: 0, fills: 0 };
        let capturing = match self.dumper.as_mut() {
            Some(d) if d.due() => {
                if !d.has_worker() {
                    d.start_worker(self.g.clone(), self.timeline);
                }
                true
            }
            Some(d) => {
                d.frame.clear();
                false
            }
            None => false,
        };
        let mut pending = None;
        let value = self.serial + 1;
        self.g.mem.reader_reserve(value);
        // SAFETY: one command buffer recorded and submitted on this thread.
        unsafe {
            let Ok(cbs) = self.g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)) else { return };
            let cb = cbs[0];
            let _ = self.g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT));
            if capturing {
                pending = self.dumper.as_mut().map(|d| d.record(&self.g, cb, Some(capture_shot)));
            }
            let probing = self.probe.is_some() && self.presents % 60 == 0;
            if let (true, Some(pb)) = (probing, self.probe.as_ref()) {
                // Five 4x4 blocks: the centre and the four quarter points.
                let (w, h) = (extent.width, extent.height);
                let at = [(w / 2, h / 2), (w / 4, h / 4), (3 * w / 4, h / 4), (w / 4, 3 * h / 4), (3 * w / 4, 3 * h / 4)];
                let regions: Vec<vk::BufferImageCopy> = at
                    .iter()
                    .enumerate()
                    .map(|(k, &(x, y))| vk::BufferImageCopy {
                        buffer_offset: k as u64 * 256,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                        image_offset: vk::Offset3D { x: x.min(w.saturating_sub(4)) as i32, y: y.min(h.saturating_sub(4)) as i32, z: 0 },
                        image_extent: vk::Extent3D { width: 4.min(w), height: 4.min(h), depth: 1 },
                    })
                    .collect();
                let b = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::COPY).dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
                self.g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&b)));
                self.g.dev.cmd_copy_image_to_buffer(cb, src, vk::ImageLayout::GENERAL, pb.buf, &regions);
            }
            let shown = self.presenter.record(&self.g, cb, src, shown_rect, aspect);
            let _ = self.g.dev.end_command_buffer(cb);
            let mut waits = vec![];
            let mut wvals = vec![];
            let mut signals = vec![self.timeline];
            let mut svals = vec![value];
            if let Some(s) = &shown {
                waits.push(s.acquire);
                wvals.push(0);
                signals.push(s.done);
                svals.push(0);
            }
            let st = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
            let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wvals).signal_semaphore_values(&svals);
            let cbs = [cb];
            let si = vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&waits).wait_dst_stage_mask(&st).signal_semaphores(&signals).push_next(&mut tsi);
            if self.g.dev.queue_submit(self.queue, &[si], vk::Fence::null()).is_ok() {
                self.serial = value;
                self.in_flight.push_back((value, cb));
                self.presents += 1;
                self.frame_ends.push_back((self.presents, value));
                if let Some(s) = &shown {
                    self.presenter.finish(self.queue, s);
                }
                if let (true, Some(pb)) = (probing, self.probe.as_ref()) {
                    let sem = [self.timeline];
                    let vals = [value];
                    let _ = self.g.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sem).values(&vals), 2_000_000_000);
                    let bytes = std::slice::from_raw_parts(pb.ptr, 5 * 256);
                    let px: Vec<String> = (0..5).map(|k| bytes[k * 256..k * 256 + 8].iter().map(|b| format!("{b:02x}")).collect::<String>()).collect();
                    let id = resources.first().copied().unwrap_or(0);
                    let fmt = self.images.get(id).map(|i| i.format);
                    self.probe_line = Some(format!("xuma-render probe: present {} image {id:#x} {}x{} {:?} of {} resources; first texels at centre and quarters: {}", self.presents, extent.width, extent.height, fmt, resources.len(), px.join(" ")));
                }
                if let Some(f) = self.on_submit.as_mut() {
                    f(value);
                }
            }
        }
        if let (Some(p), Some(d)) = (pending, self.dumper.as_mut()) {
            d.submitted(&self.g, p, (self.serial == value).then_some(value));
        }
        self.retire();
    }
}
