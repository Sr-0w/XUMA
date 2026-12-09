//! Setup of the backend's own buffers and paths: root buffers, direct descriptors, the target
//! census (moved out of lib.rs, AGENTS.md rule 4).

use super::*;

impl VulkanBackend {
    /// t255, the zeroed buffer, and the views over title memory (`flatviews.rs`).
    pub(crate) fn setup_root_buffers(&mut self) -> Result<(), String> {
        self.null_fill()?;
        let dz = self.d.buffer(umem::budget::Account::Other("zeros"), 16 << 20, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, dz.buf, 0, vk::WHOLE_SIZE, 0) })?;
        self.zero_buf = Some(dz);
        // Device-local: entries are written in command order through the staging copies (a CPU write would race recorded ops).
        let st = self.d.buffer(umem::budget::Account::Descriptor, SLOT_STRIDES_BYTES.next_multiple_of(slotstore::BLOCK), vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, false)?;
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, st.buf, 0, vk::WHOLE_SIZE, 0) })?;
        // Pass E: the heap RTAS buffer and its descriptor at set 0 binding 7 (written once; entries in
        // command order by hwrt.rs). Entry 0 is the empty top level once hardware RT makes it.
        let tb = self.d.buffer(umem::budget::Account::RtStructure, u64::from(boxon_vkshader::emit::TLAS_TABLE_ENTRIES) * 8, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false)?;
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, tb.buf, 0, vk::WHOLE_SIZE, 0) })?;
        let blob = self.buf_blob(4, tb.addr, tb.size, vk::Format::UNDEFINED);
        let off = unsafe { self.dbx.get_descriptor_set_layout_binding_offset(self.set_layouts[0], crate::layout::SET0_RTAS) };
        unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), self.stage.ptr, blob.len()) };
        let (sb, db, n) = (self.stage.buf, self.dbuf0.buf, blob.len() as u64);
        self.one_shot_timed(|cb| unsafe { self.vk.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: 0, dst_offset: off, size: n }]) })?;
        self.tlas_addrs = Some(tb);
        let bar = crate::envc!("VKB_ROOT_VRAM").map_or(true, |v| v != "0");
        let scratch = (bar.then(|| self.d.buffer_bar(umem::budget::Account::Other("scratch slots"), SCRATCH_SLOTS * 64, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER).ok()).flatten()).map_or_else(|| self.d.buffer(umem::budget::Account::Other("scratch slots"), SCRATCH_SLOTS * 64, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER, true), Ok)?;
        self.scratch = Some(scratch);
        unsafe {
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/clamp.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
            let pl = self.d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(|e| e.to_string())?;
            // The report buffer's address as the shader's specialization constants 0 and 1 (clampreport.rs).
            let rep = self.d.buffer_readback(umem::budget::Account::Other("clamp report"), clampreport::BYTES, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            std::ptr::write_bytes(rep.ptr, 0, clampreport::BYTES as usize);
            let words = [rep.addr as u32, (rep.addr >> 32) as u32];
            let entries = [vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4), vk::SpecializationMapEntry::default().constant_id(1).offset(4).size(4)];
            let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let spec = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
            self.clamp_rep = Some(rep);
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&spec)).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.clamp = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/rect.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.rect = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/writeback.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.writeback = (p, pl);
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/detile.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
            let pl2 = self.d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl2);
            let p = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            self.d.dev.destroy_shader_module(m, None);
            self.detile = (p, pl2);
            self.runs.rows_pipe = self.make_detile_rows(pl2)?;
        }
        self.rect_buf = Some(self.d.buffer(umem::budget::Account::Other("rects"), RECT_SLOTS * RECT_SLOT, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER, false)?);
        self.strides = Some(st);
        self.write_flat_views();
        Ok(())
    }

    /// Live: descriptors, samplers and stride-table entries are written by the CPU from now on
    /// (`direct`), into the slot store, and reach the device's buffers with each submission's slot
    /// update (slotstore.rs, contract C4): at a queue position, never under work in flight. The
    /// store starts as what the buffers hold now. Not when precise sync is off (the staged path
    /// then serves).
    pub fn use_direct_descriptors(&mut self) {
        if !self.precise || self.direct {
            return;
        }
        self.wait_gpu();
        let made = (|| -> Result<slotstore::Store, String> {
            let st = self.strides.as_ref().ok_or("no stride table")?;
            let bufs = [&self.dbuf0, &self.dbuf1, st];
            // Pass B v2: with the rows when the expansion on the card was asked for (expand.rs). A
            // device or a layout the rows refuse keeps every slot on the renderer, said aloud.
            let store = match self.xp_setup() {
                Some(setup) => match slotstore::Store::new(&self.d, bufs, Some(setup)) {
                    Ok(s) => s,
                    Err(e) => {
                        umem::loud::fail("slot expansion asked for and unavailable (every slot stays the renderer's)", || format!("vkback: {e}"));
                        slotstore::Store::new(&self.d, bufs, None)?
                    }
                },
                None => slotstore::Store::new(&self.d, bufs, None)?,
            };
            // What the device's buffers hold (the null fill, the views over title memory, the
            // top-level table's descriptor): read back part by part.
            const PART: u64 = 32 << 20;
            let back = match self.d.buffer_readback(umem::budget::Account::Staging, PART, vk::BufferUsageFlags::TRANSFER_DST) {
                Ok(b) => b,
                Err(e) => {
                    store.destroy();
                    return Err(e);
                }
            };
            let mut read = Ok(());
            'bufs: for (sel, b) in bufs.iter().enumerate() {
                let mut done = 0;
                while done < b.size {
                    let n = PART.min(b.size - done);
                    let (src, dst) = (b.buf, back.buf);
                    read = self.d.one_shot(|cb| unsafe { self.vk.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset: done, dst_offset: 0, size: n }]) });
                    if read.is_err() {
                        break 'bufs;
                    }
                    // SAFETY: the readback buffer is mapped and `PART` bytes; the GPU is idle (`one_shot`).
                    store.load(sel as u8, done, unsafe { std::slice::from_raw_parts(back.ptr, n as usize) });
                    done += n;
                }
            }
            self.d.free_buf(back);
            if let Err(e) = read {
                store.destroy();
                return Err(e);
            }
            Ok(store)
        })();
        let store = match made {
            Ok(s) => std::sync::Arc::new(s),
            Err(e) => {
                self.note("direct descriptors unavailable (staged writes stay)", || e);
                return;
            }
        };
        self.slots = Some(store.clone());
        // Staged writes not flushed yet go into the store, in their order: the first slot update
        // carries them (before the switch they were copied at the next op's epoch).
        for w in std::mem::take(&mut self.pending) {
            match self.sel_of(w.buf) {
                Some(sel) => store.write(sel, w.off, &w.data[..w.len as usize]),
                None => self.fail("staged descriptor write to a buffer the direct switch does not know (dropped)", || format!("+{:#x} len {}", w.off, w.len)),
            }
        }
        self.direct = true;
        self.desc_ctx_reset();
        self.xp_started();
    }

    /// The resource a target handle resolved to, its image size and format (live trace).
    /// Diagnostics (live trace frame): every render target, depth or UAV texture (2D, one sample,
    /// not depth), mip 0 layer 0 read back after the GPU is idle: id, size, format, the share of
    /// sampled texels that are non-zero, and for 16-bit float formats the largest finite value and
    /// the NaN/Inf count. Finds the first stage of a frame whose outputs are empty.
    pub fn target_census(&mut self) -> Vec<String> {
        self.wait_gpu();
        let ids: Vec<u64> = self.images.iter().filter(|(_, i)| i.desc.flags & 7 != 0 && i.desc.dimension == 3 && i.desc.samples <= 1 && !i.depth).map(|(&id, _)| id).collect();
        let mut out = vec![];
        for id in ids {
            let Some(i) = self.images.get(&id) else { continue };
            let (img, w, h, fmt, bpp) = (i.image, i.desc.width as u32, i.desc.height.max(1), i.fmt, i.bpp.max(1));
            let bytes = u64::from(w) * u64::from(h) * u64::from(bpp);
            if bytes == 0 || bytes > (256 << 20) {
                continue;
            }
            let Ok(buf) = self.d.buffer(umem::budget::Account::Staging, bytes, vk::BufferUsageFlags::TRANSFER_DST, true) else { continue };
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            let r = self.d.one_shot(|cb| unsafe {
                let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
                self.vk.cmd_copy_image_to_buffer(cb, img, vk::ImageLayout::GENERAL, buf.buf, &[region]);
            });
            if r.is_ok() {
                let data = unsafe { std::slice::from_raw_parts(buf.ptr, bytes as usize) };
                let texels = (bytes / u64::from(bpp)) as usize;
                let step = (texels / 20000).max(1);
                let (mut nz, mut n, mut maxf, mut bad) = (0usize, 0usize, 0f32, 0usize);
                let half = matches!(fmt, vk::Format::R16G16B16A16_SFLOAT | vk::Format::R16G16_SFLOAT | vk::Format::R16_SFLOAT);
                let single = matches!(fmt, vk::Format::R32_SFLOAT | vk::Format::R32G32_SFLOAT | vk::Format::R32G32B32A32_SFLOAT);
                let (mut minf, mut maxs) = (f32::INFINITY, f32::NEG_INFINITY);
                for t in (0..texels).step_by(step) {
                    let px = &data[t * bpp as usize..(t + 1) * bpp as usize];
                    n += 1;
                    if px.iter().any(|&b| b != 0) {
                        nz += 1;
                    }
                    if single {
                        for c in px.chunks_exact(4) {
                            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            if v.is_finite() { minf = minf.min(v); maxs = maxs.max(v); } else { bad += 1; }
                        }
                    }
                    if half {
                        for c in px.chunks_exact(2) {
                            let v = half_to_f32(u16::from_le_bytes([c[0], c[1]]));
                            if v.is_finite() { maxf = maxf.max(v.abs()); } else { bad += 1; }
                        }
                    }
                }
                let flags = i.desc.flags & 7;
                out.push(format!("{id:#x} {w}x{h} {fmt:?} flags {flags} non-zero {:.1}%{}", 100.0 * nz as f64 / n.max(1) as f64, if half { format!(" max {maxf:.3} nan/inf {bad}") } else if single { format!(" min {minf} max {maxs} nan/inf {bad}") } else { String::new() }));
            }
            self.d.free_buf(buf);
        }
        out.sort();
        out
    }
}
