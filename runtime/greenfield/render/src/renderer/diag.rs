//! Diagnostics of the renderer (with the frame dumps, `XUMA_DUMP_DIR`): the texture contents
//! audit and the render targets that could not be made, by reason.

use ash::vk;
use frame::decode::{self, Call};
use frame::views::View;
use vicrec::Entry;

use super::Renderer;

/// Set by the first-violation hook: the next Present captures.
static VIOLATION_CAPTURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Renderer {
    /// At each Present: the control channel's commands, a capture after the first violation,
    /// the Present in the history. Installs the panic hook and the violation hook once.
    pub(super) fn debug_at_present(&mut self) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            xuma_debug::install_panic_hook();
            xuma_debug::on_first_violation(|_| VIOLATION_CAPTURE.store(true, std::sync::atomic::Ordering::Relaxed));
        });
        if xuma_debug::on(xuma_debug::Cat::Present) {
            xuma_debug::record(xuma_debug::Cat::Present, "present", self.presents, self.serial, self.counts.executes);
        }
        let mut ask = VIOLATION_CAPTURE.swap(false, std::sync::atomic::Ordering::Relaxed);
        let mut probes = Vec::new();
        if let Some(c) = self.control.as_mut() {
            for cmd in c.poll() {
                match cmd {
                    xuma_debug::control::Command::Capture(_) => ask = true,
                    xuma_debug::control::Command::Ring => {
                        if let Ok(p) = xuma_debug::dump_ring(c.dir(), "asked") {
                            c.log(&format!("ring written to {}", p.display()));
                        }
                    }
                    xuma_debug::control::Command::Other(line) if line.starts_with("probe") => probes.push(line),
                    xuma_debug::control::Command::Other(line) => c.log(&format!("{line}: not a renderer command yet")),
                }
            }
        }
        for line in probes {
            let outcome = self.probe_ask(&line);
            if let Some(c) = self.control.as_ref() {
                c.log(&outcome);
            }
        }
        self.probe_at_present();
        if ask {
            if let Some(d) = self.dumper.as_mut() {
                d.ask();
            }
        }
    }

    /// With dumps: the fingerprint of texture `id`'s title memory as it is filled.
    pub(super) fn print_fill(&mut self, id: u64) {
        if !xuma_debug::on(xuma_debug::Cat::Audit) {
            return;
        }
        *self.fill_counts.entry(id).or_insert(0) += 1;
        let Some(&(_, (a, len))) = self.derived_of.get(&id) else { return };
        let mem = self.g.mem.clone();
        if let Some((h, zero)) = crate::audit::fingerprint(a, len, |at, out| mem.read_backing(at as usize, out).is_ok() || crate::selfread::read(at, out)) {
            self.fill_prints.insert(id, h);
            if zero {
                self.audit.filled_empty += 1;
            }
        }
    }

    /// With dumps: every registered texture's title memory against its fill (audit.rs).
    pub(super) fn audit_textures(&mut self) {
        if !xuma_debug::on(xuma_debug::Cat::Audit) {
            return;
        }
        let mut a = crate::audit::AuditStats { filled_empty: self.audit.filled_empty, ..Default::default() };
        let mut first = Vec::new();
        for (&id, &(_, (addr, len))) in self.derived_of.iter() {
            a.registered += 1;
            let mem = &self.g.mem;
            match crate::audit::fingerprint(addr, len, |at, out| mem.read_backing(at as usize, out).is_ok() || crate::selfread::read(at, out)) {
                None => a.unreadable += 1,
                Some((h, zero)) => {
                    if zero {
                        a.empty_now += 1;
                    }
                    if self.fill_prints.get(&id).is_some_and(|&f| f != h) {
                        a.stale += 1;
                        if first.len() < 8 {
                            let shape = self.images.get(id).map(|i| format!("{}x{}x{} fmt {} mips {} {:?}", i.info.width, i.info.height, i.info.layers.max(i.info.depth), i.info.format, i.info.mips, i.info.tiling)).unwrap_or_default();
                            first.push(format!("{id:#x} at {addr:#x} +{len:#x} {shape}"));
                        }
                    }
                }
            }
        }
        self.audit = a;
        self.audit_first = first;
        eprintln!("xuma-render: texture audit {:?}; first stale: {}", self.audit, self.audit_first.join("; "));
    }

    /// A render target that could not be made: counted by reason, the first of each kept.
    pub(super) fn target_missing(&mut self, why: &'static str, resource: u64, d: &[u32; 6]) {
        let e = self.targets_missing.entry(why).or_insert((0, String::new()));
        e.0 += 1;
        if e.1.is_empty() {
            e.1 = format!("resource {resource:#x} desc {d:x?}");
        }
    }

    /// With dumps: the textures a list's barriers name (what its passes, compute too, write) and
    /// its GPU copies into textures.
    pub(super) fn dump_note_list(&mut self, list: &crate::stream::ListRec) {
            for c in &list.calls {
                if c.entry == Entry::CopyTextureRegion as u16 || c.entry == Entry::CopyResource as u16 {
                    if let Ok(rec) = decode::decode_call(c.entry, 0, list.args(c)) {
                        let dst = match rec.call {
                            Call::CopyTextureRegion { dst: Some(d), .. } => Some(d.resource),
                            Call::CopyResource { dst, .. } => Some(dst),
                            _ => None,
                        };
                        if let Some(d) = dst {
                            *self.copies_in.entry(d).or_insert(0) += 1;
                        }
                    }
                }
                if c.entry != Entry::Barrier as u16 {
                    continue;
                }
                let Ok(rec) = decode::decode_call(c.entry, 0, list.args(c)) else { continue };
                let Call::Barrier(bars) = rec.call else { continue };
                for b in bars {
                    let r = match b {
                        frame::d3d::ResBarrier::Transition { resource, .. } | frame::d3d::ResBarrier::Uav { resource } => resource,
                        _ => continue,
                    };
                    if let (Some(img), Some(d)) = (self.images.get(r), self.dumper.as_mut()) {
                        if img.samples == vk::SampleCountFlags::TYPE_1 && img.ty == vk::ImageType::TYPE_2D {
                            d.note(crate::dump::Shot { image: img.image, format: img.format, extent: vk::Extent2D { width: img.extent.width, height: img.extent.height }, mip: 0, layer: 0, depth: img.depth, resource: r, title: 0, copies_in: 0, fills: 0 });
                        }
                    }
                }
            }
    }

    /// With a capture due: the descriptor trace of a list's draws. For each draw, the records of
    /// the first 8 slots of each bound graphics table, read where the title keeps them, and what
    /// each one names on the host: an entry (its descriptor made at that generation or not), a
    /// view of placed memory (in the placed table or MISSING: the shader reads a null), a constant
    /// buffer (read by address), or no record. Facts only: the slot's role in the shader is not
    /// known here.
    pub(super) fn trace_draws(&mut self, list_id: u64, list: &crate::stream::ListRec) {
        use frame::views::VIEW_TAG;
        const SLOTS: u64 = 8;
        const MAX_LINES: usize = 400;
        let mut tables: std::collections::BTreeMap<u32, u64> = Default::default();
        let mut pipeline = 0u64;
        let mut draw = 0u32;
        let mut lines = Vec::new();
        // The fixed state a draw runs with, as the title set it last.
        let mut buffers: std::collections::BTreeMap<u32, String> = Default::default();
        let mut state: std::collections::BTreeMap<&'static str, String> = Default::default();
        for c in &list.calls {
            let Ok(rec) = decode::decode_call(c.entry, list_id, list.args(c)) else { continue };
            match rec.call {
                Call::VertexBuffers { start, views, .. } => {
                    for (k, v) in views.iter().enumerate() {
                        buffers.insert(start + k as u32, format!("{v:x?} {}", floats(v.address, 16)));
                    }
                }
                Call::IndexBuffer(v) => {
                    state.insert("index", format!("{v:x?}"));
                }
                Call::Viewports(v) => {
                    state.insert("viewport", format!("{:?}", v.first()));
                }
                Call::Scissors(r) => {
                    state.insert("scissor", format!("{:?}", r.first()));
                }
                Call::GraphicsConstants { values, offset, .. } => {
                    let w: Vec<String> = values.chunks_exact(4).take(16).map(|b| format!("{:#x}", u32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect();
                    state.insert("constants", format!("+{offset} [{}]", w.join(" ")));
                }
                Call::GraphicsTable { slot, handle } => {
                    tables.insert(slot, handle);
                }
                Call::SetPipeline(p) => pipeline = p,
                ref d @ (Call::Draw { .. } | Call::DrawIndexed { .. }) => {
                    let what = format!("{d:?}");
                    draw += 1;
                    let mut parts = Vec::new();
                    for (&slot, &handle) in &tables {
                        let mut names = Vec::new();
                        for k in 0..SLOTS {
                            let mut b = [0u8; 12];
                            if !crate::selfread::read(handle + 32 * k, &mut b) {
                                names.push("unreadable".to_owned());
                                continue;
                            }
                            let w = |i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                            let (tag, w0, w1) = (w(0), w(1), w(2));
                            names.push(if tag != VIEW_TAG {
                                if tag == 0 && w0 == 0 && w1 == 0 { "zero".to_owned() } else { format!("raw {tag:#x}") }
                            } else {
                                match w1 >> 30 {
                                    0 => match self.views.entry_generation(w0) {
                                        Some(g) if g == w1 => format!("entry {w0} {}", self.entry_trace_name(w0)),
                                        Some(g) => format!("entry {w0} STALE (host gen {g:#x}, record {w1:#x})"),
                                        None => format!("entry {w0} NOT MADE {}", self.entry_trace_name(w0)),
                                    },
                                    // (Its address and bytes as the shaders decode them.)
                                    1 => format!("constant {}", floats(u64::from(w0 & !3) | u64::from(w1 & 0xff) << 32, 16)),
                                    2 => self.placed_trace_name(w0, w1),
                                    _ => format!("record kind {}", w1 >> 30),
                                }
                            });
                        }
                        parts.push(format!("t{slot}@{handle:#x}[{}]", names.join(", ")));
                    }
                    if lines.len() < MAX_LINES {
                        let shaders: Vec<String> = self.sources.get(&pipeline).map(|s| s.shaders.iter().map(|(st, h)| format!("{st}:{h}")).collect()).unwrap_or_default();
                        let fixed: Vec<String> = state.iter().map(|(k, v)| format!("{k} {v}")).chain(buffers.iter().map(|(k, v)| format!("vb{k} {v}"))).collect();
                        lines.push(format!("list {list_id:#x} draw {draw} pipeline {pipeline:#x} {}: {} | {what} {}", shaders.join(" "), parts.join(" "), fixed.join(" ")));
                    }
                }
                _ => {}
            }
        }
        self.probe_inputs(&lines);
        if let Some(d) = self.dumper.as_mut().filter(|d| d.due()) {
            let room = MAX_LINES.saturating_sub(d.trace.len());
            d.trace.extend(lines.into_iter().take(room));
        }
    }

    /// What the images `ids` hold on the GPU now (a debug frame: the GPU is idle): of a square in
    /// the middle of their first level, the bytes that are not zero and the first ones.
    pub(super) fn image_contents(&self, ids: &[u64]) -> Vec<String> {
        const SIDE: u32 = 64;
        // 16 bytes a texel at most (no block format has more).
        const EACH: u64 = (SIDE * SIDE * 16) as u64;
        let images: Vec<(u64, &crate::images::Image)> = ids.iter().filter_map(|&id| self.images.get(id).map(|i| (id, i))).filter(|(_, i)| i.samples == vk::SampleCountFlags::TYPE_1 && !i.depth).collect();
        if images.is_empty() {
            return Vec::new();
        }
        let buf = match self.g.buffer(umem::budget::Account::Other("xuma probe"), EACH * images.len() as u64, vk::BufferUsageFlags::TRANSFER_DST, crate::gpu::Place::Host) {
            Ok(b) => b,
            Err(e) => return vec![format!("image contents: no readback buffer ({e})")],
        };
        // SAFETY: a command buffer of the renderer's pool recorded on its thread, submitted to its
        // queue and waited for; the images are in GENERAL, their layout between submissions, and
        // the regions lie inside them and the buffer.
        let done = unsafe {
            std::ptr::write_bytes(buf.ptr, 0, (EACH * images.len() as u64) as usize);
            (|| -> Result<(), vk::Result> {
                let d = &self.g.dev;
                let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1))?[0];
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                let all = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).dst_access_mask(vk::AccessFlags2::MEMORY_READ);
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[all]));
                for (k, (_, i)) in images.iter().enumerate() {
                    // Block formats copy whole blocks: the corner on a multiple of 4.
                    let at = |e: u32| (e.saturating_sub(SIDE) / 2) & !3;
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(EACH * k as u64)
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                        .image_offset(vk::Offset3D { x: at(i.extent.width) as i32, y: at(i.extent.height) as i32, z: 0 })
                        .image_extent(vk::Extent3D { width: SIDE.min(i.extent.width), height: SIDE.min(i.extent.height), depth: 1 });
                    d.cmd_copy_image_to_buffer(cb, i.image, vk::ImageLayout::GENERAL, buf.buf, &[region]);
                }
                d.end_command_buffer(cb)?;
                let r = d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], vk::Fence::null()).and_then(|()| d.queue_wait_idle(self.queue));
                if r.is_ok() {
                    d.free_command_buffers(self.pool, &[cb]);
                }
                r
            })()
        };
        let mut out = Vec::new();
        for (k, (id, i)) in images.iter().enumerate() {
            // SAFETY: the mapped readback buffer, written by the copies waited for above.
            let b = unsafe { std::slice::from_raw_parts(buf.ptr.add(EACH as usize * k), EACH as usize) };
            let used = b.iter().filter(|&&x| x != 0).count();
            out.push(format!("holds {id:#x} {:?} {}x{}: {used} bytes not zero in its middle {SIDE}x{SIDE}, first {:02x?}{}", i.format, i.extent.width, i.extent.height, &b[..16], if let Err(e) = done { format!(" (copy failed: {e})") } else { String::new() }));
        }
        self.g.destroy(buf);
        out
    }

    /// What table entry `i` names, for the trace.
    fn entry_trace_name(&self, i: u32) -> String {
        match self.table.entries.get(i as usize).map(|e| &e.0) {
            Some(View::Shader { resource, desc }) => format!("srv{} {}", desc.map_or(String::new(), |d| format!(" fmt {} dim {}", d[0], d[1])), self.texture_trace_name(*resource)),
            Some(View::Unordered { resource, .. }) => format!("uav {}", self.texture_trace_name(*resource)),
            Some(_) => "another view".to_owned(),
            None => "beyond the table".to_owned(),
        }
    }

    /// The state of resource `id` as a texture, for the trace: its image (format, size, levels,
    /// the title's level it starts at), its fills and the GPU copies into it, and whether its
    /// title memory holds anything now.
    fn texture_trace_name(&self, id: u64) -> String {
        let Some(i) = self.images.get(id) else {
            return if self.t.res.buffer(id).is_some() { format!("buffer {id:#x}") } else { format!("{id:#x} NO IMAGE") };
        };
        let title = match self.derived_of.get(&id) {
            Some(&(_, (a, len))) => {
                let mut b = vec![0u8; len.min(1 << 20) as usize];
                let read = self.g.mem.read_backing(a as usize, &mut b).is_ok() || crate::selfread::read(a, &mut b);
                let used = b.iter().filter(|&&x| x != 0).count();
                if read { format!("title {a:#x}+{len:#x} {}% nonzero", used * 100 / b.len().max(1)) } else { format!("title {a:#x}+{len:#x} UNREADABLE") }
            }
            None => "no title copy".to_owned(),
        };
        format!("{id:#x} {:?} {}x{} mips {} base {} fills {} copies {} {title}", i.format, i.extent.width, i.extent.height, i.mips, i.base, self.fill_counts.get(&id).copied().unwrap_or(0), self.copies_in.get(&id).copied().unwrap_or(0))
    }

    /// What a placed record names on the host, for the trace: a texture view in the placed table
    /// (`placed`), a buffer view (read by address through its shape's row: never in the table), a
    /// texture view the table lacks (`MISSING`: the shader reads a null), or a record of a shape
    /// the table does not know.
    fn placed_trace_name(&self, w0: u32, w1: u32) -> String {
        use frame::views::{ResolvedRef, VIEW_TAG};
        if let Some((id, address)) = self.placed.texture_of(w0, w1) {
            // What a shader's lookup finds, read from the table it reads.
            let found = super::placed_table::window(w0, w1).map(|e| (e, self.heap.placed_row(e))).find(|(_, (w, _))| w[0] == w0 && w[1] == w1);
            let found = match found {
                Some((e, (w, true))) => format!("found at {e}, descriptor {}", w[2]),
                Some((e, (w, false))) => format!("FOUND AT {e}, DESCRIPTOR {} NULL", w[2]),
                None => "NOT FOUND by its probes".to_owned(),
            };
            let desc = match self.table.resolve_ref([VIEW_TAG, w0, w1]) {
                ResolvedRef::Placed { rest, .. } => format!("{:x?}", &rest[..10]),
                _ => "no shape".to_owned(),
            };
            return format!("placed at {address:#x} ({w0:#x} {w1:#x} {found}, view {desc}) {}", self.texture_trace_name(id));
        }
        match self.table.resolve_ref([VIEW_TAG, w0, w1]) {
            ResolvedRef::Placed { resource, .. } if resource[0] == crate::desc::DIM_BUFFER => "placed buffer".to_owned(),
            ResolvedRef::Placed { .. } => format!("placed MISSING ({w0:#x} {w1:#x})"),
            _ => format!("placed BAD SHAPE ({w0:#x} {w1:#x})"),
        }
    }

    /// With dumps, at a dump: 48 textures copied from title memory to check.
    pub(super) fn dump_pick_textures(&mut self) {
            // 48 textures copied from title memory, spread over the registry.
            let ids: Vec<u64> = self.derived_of.keys().copied().collect();
            let step = (ids.len() / 48).max(1);
            let mut texs = Vec::new();
            for &id in ids.iter().step_by(step).take(48) {
                if let Some(i) = self.images.get(id) {
                    if i.samples == vk::SampleCountFlags::TYPE_1 && i.ty == vk::ImageType::TYPE_2D {
                        // A small mip: a streaming title gives memory to the small ones first.
                        let mip = i.mips.saturating_sub(1).min(2);
                        let extent = vk::Extent2D { width: (i.extent.width >> mip).max(1), height: (i.extent.height >> mip).max(1) };
                        // Its title memory now, through umem's view of the pages.
                        let title = match self.derived_of.get(&id) {
                            Some(&(_, (a, len))) => {
                                let mem = &self.g.mem;
                                match crate::audit::fingerprint(a, len, |at, out| mem.read_backing(at as usize, out).is_ok() || crate::selfread::read(at, out)) {
                                    Some((_, true)) => 1,
                                    Some((_, false)) => 2,
                                    None => 3,
                                }
                            }
                            None => 0,
                        };
                        texs.push(crate::dump::Shot { image: i.image, format: i.format, extent, mip, layer: 0, depth: i.depth, resource: id, title, copies_in: self.copies_in.get(&id).copied().unwrap_or(0), fills: self.fill_counts.get(&id).copied().unwrap_or(0) });
                    }
                }
            }
            if let Some(d) = self.dumper.as_mut() {
                d.textures = texs;
            }
    }

    /// One line of what was done and left out.
    pub fn report(&self) -> String {
        let mut top: Vec<(u16, u64)> = self.pending_by.iter().map(|(&e, &n)| (e, n)).collect();
        top.sort_by_key(|x| std::cmp::Reverse(x.1));
        let top: Vec<String> = top.iter().take(8).map(|(e, n)| format!("{:?} {n}", Entry::from_u16(*e).map_or_else(|| format!("#{e}"), |x| format!("{x:?}")))).collect();
        let ignored = self.ignored();
        let total: u64 = ignored.iter().map(|x| x.1).sum();
        let list: Vec<String> = ignored.iter().filter(|x| x.1 > 0).map(|(n, v)| format!("{n} {v}")).collect();
        format!(
            "{} | pending calls: {} | first pipeline error: {} | first indirect error: {} | unfilled textures: {} | waits: local {} earlier GPU {} memory {} held {} unreadable {} given up {} (queues {}), held now {} | targets not made: {} {} | budget {} | staging blocks {} | placed views {:?} {:?} first fails: {:?} {:?} {:?} {:?} | XOR fills: {}\nxuma-render: IGNORED {total}{}{}{}",
            self.report_counts(),
            top.join(", "),
            self.first_pipeline_error.as_deref().unwrap_or("none"),
            self.first_indirect_error.as_deref().unwrap_or("none"),
            self.fills.unfilled().iter().map(|(w, n, first)| format!("{w}: {n} (first {first})")).collect::<Vec<_>>().join("; "),
            self.sched.census.local,
            self.sched.census.in_flight,
            self.sched.census.memory,
            self.sched.census.held,
            self.sched.census.unreadable,
            self.sched.census.given_up,
            self.sched.census.queues_given_up,
            self.sched.held_items(),
            self.targets_missing.iter().map(|(w, (n, f))| format!("{w}: {n} (first {f})")).collect::<Vec<_>>().join("; "),
            self.target_fail_first.as_deref().unwrap_or(""),
            umem::budget::for_device(self.g.dev.handle()).map(|a| a.report().to_string()).unwrap_or_default(),
            self.fills.staging_report(),
            self.placed.stats,
            self.census.stats,
            self.placed.first_fail,
            self.placed.first_fail_texture,
            self.placed.first_fail_image,
            self.placed.first_fail_view,
            self.fills.xor_filled().join("; "),
            if total > 0 { ": " } else { " (every operation run)" },
            list.join(", "),
            self.probe_line.as_ref().map_or(String::new(), |l| format!("\n{l}"))
        ) + &self.review_line()
    }

}

/// `n` floats of title memory at `address`, for the trace.
fn floats(address: u64, n: usize) -> String {
    let mut b = vec![0u8; 4 * n];
    if !crate::selfread::read(address, &mut b) {
        return format!("{address:#x} unreadable");
    }
    let v: Vec<String> = b.chunks_exact(4).map(|c| format!("{:.5}", f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
    format!("{address:#x} ({})", v.join(" "))
}
