//! Textures shaders write that the title's own CPU code then reads (the D3D12 path's
//! `boxon-gpu-vk` texback.rs, 895c0b8f). On the console the CPU and the GPU share one
//! memory: what a compute pass stores into a texture is in title memory, in the console's tiling,
//! for the CPU to read. Here a texture is an image of ours (vkback's arena, DEVICE_LOCAL, RADV's
//! optimal tiling), so its title memory keeps what it held before. Simulation passes write
//! a 256x256 R32_FLOAT height map and an R32G32_FLOAT displacement map that CPU
//! code samples for heightfield physics (run rw1, `BOXON_READ_WATCH=1`: about 30 title code
//! addresses read those kinds). Without them the simulation reads stale zero heights.
//!
//! Mechanism: a list in which an op reads a slot holding an unordered view of a texture of the
//! kinds below (`texback_read`, from the per-op slot reads: the D3D12 path's `readable` ->
//! `texture_written`, draw.rs, for `View::Unordered`) re-tiles that texture into its title memory
//! before it closes (`textures_back`, called from `end_list` right after `twins_to_depth`, as the
//! D3D12 path's `HostList::close` calls `textures_back` after `twins_to_depth`): the image is
//! copied into a linear buffer of ours, then the detile pass runs backwards (shaders/detile.comp
//! with each run's tiled and linear offsets swapped) from that buffer into the title's umem memory.
//! The bytes are in title memory once the list has run, before the fences behind it move: no CPU
//! landing, no host copy (unlike the D3D12 path, whose title memory is ordinary memory: there the
//! texels go to a readback buffer and are tiled by `boxon_formats::Layout::tile` on the CPU).
//! Bytes of the allocation no run covers (padding) are left alone, where boxon-gpu-vk rewrites them
//! with what it read just before.
//!
//! Linear maps need no pass: the console keeps the 64x64 f16, 128x128 f36 and the 256x256
//! f41 maps linear (run b2), and a linear texture with unordered access is bound in place over its
//! title memory (`make_linear_in_place`), so shaders write the title's bytes as on the console.
//! Only textures that are copies (own or arena memory: swizzled, or linear where the layouts do
//! not fit) are re-tiled here (`texback_slot`).
//!
//! Guards carried over from boxon-gpu-vk: kinds by (width, height, DXGI format) of 2D single-sample
//! textures; one plane only (`title_texture`: depth/stencil formats have none here, those go
//! through twins); a texture whose allocation changed (released/replaced/remapped tickets) is not
//! written: here the job is rebuilt when the image or its GPU range changes and dropped with the
//! image (`texback_gone` from `destroy_object`). Left out: the read-back buffer pool and
//! `Layout::tile` (no CPU step). Different: kinds are a constant, not `BOXON_TEXTURE_BACK` (no
//! toggle: the mechanism is what the console does; rule 2).
//!
//! shortcut (as the D3D12 path's): by kind, not by texture, so textures of these kinds the title
//! never reads are written back too (~1 MB per such list), and a slot read counts as a write
//! (the twins' rule). What would prove the kinds complete: boxon-gpu-vk's `BOXON_READ_WATCH` on a
//! longer run than rw1.

use crate::*;

/// The kinds written back: (width, height, DXGI format). The D3D12 path's default
/// (`"256x256f41,256x256f16,64x64f16,128x128f36"`, texback.rs `kinds`): those boxon-gpu-vk's read
/// watch found the title's CPU code reading (R32_FLOAT, R32G32_FLOAT, R16G16_UINT).
const KINDS: [(u64, u32, u32); 4] = [(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)];

/// One texture's write-back, built on its first use and kept with the image.
struct Job {
    image: vk::Image,
    /// The title range's GPU address and length the job writes, and its title address.
    dst: (u64, u64),
    title: u64,
    /// The job's registration over the title range it writes (stage M4, derived.rs): dropped when
    /// those pages change, built again at its next use.
    registration: umem::derived::DerivedId,
    /// Linear copy of the image (device local) and the swapped runs (host visible).
    lin: Buf,
    runs: Buf,
    count: u32,
    regions: Vec<vk::BufferImageCopy>,
}

#[derive(Default)]
pub(crate) struct TexBack {
    /// Slots holding an unordered view of a texture of the kinds: slot index -> image id.
    slots: fx::FxMap<u32, u64>,
    /// Slots holding an unordered view of any texture: slot index -> image id, and one bit per
    /// such slot.
    unordered: fx::FxMap<u32, u64>,
    unordered_bits: Option<crate::slotcache::SlotBits>,
    /// Textures the list being recorded wrote (in first-use order).
    written: Vec<u64>,
    jobs: HashMap<u64, Job>,
    /// Textures an unordered slot has shown (`slots`, `unordered`; `written` holds only such):
    /// the ones `texback_gone` has anything to take out for. Superseded texture copies go by the
    /// thousand while textures stream in and are in none of these maps (vk309: 633 us per
    /// destroyed copy, part of it these scans).
    shown: std::collections::HashSet<u64>,
    /// Write-backs recorded, and their texel bytes.
    pub(crate) made: (u64, u64),
    /// Synchronisation on CPU access (`sync_cpu_access`): requests, those that wrote a copy back,
    /// copies written back, copies that could not be.
    pub(crate) synced: [u64; 4],
}

/// Title-memory destination `(address, tiled_bytes)` for a shader-written texture read back to the CPU.
///
/// `TextureInfo::build` sets `source = Source::None(...)` on GPU-written XOR textures so initial upload
/// does not stage uninitialized title bytes into host-rendered targets, while still keeping `address`
/// and `tiled_bytes`. Writeback uses that address directly so XOR-swizzled ocean maps are updated.
pub(crate) fn texback_destination(info: &frame::texture::TextureInfo) -> Option<(u64, u64)> {
    match info.source {
        frame::texture::Source::TitleMemory { address, tiled_bytes } if address != 0 => Some((address, tiled_bytes)),
        _ => info.address.filter(|&a| a != 0).zip(info.tiled_bytes),
    }
}

/// Whether a texture of description `d` is of a kind written back.
pub(crate) fn wanted(d: &ResourceDesc) -> bool {
    d.dimension == 3 && d.samples <= 1 && KINDS.contains(&(d.width, d.height, d.format))
}

impl TexBack {
    /// Whether an unordered slot shows texture `id` now.
    pub(crate) fn unordered_shows(&self, id: u64) -> bool {
        self.unordered.values().any(|v| *v == id)
    }

    pub(crate) fn slots_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    pub(crate) fn has_slot(&self, index: u32) -> bool {
        self.slots.contains_key(&index)
    }
}

impl VulkanBackend {
    /// Slot `index` is written: from now on it shows image `uav` through an unordered view (`None`:
    /// anything else).
    pub(crate) fn texback_slot(&mut self, index: u32, uav: Option<u64>) {
        // The authority of copies without a read hook (texwatch.rs): an unordered slot shows it.
        // One bit per slot decides (this runs for every slot written, hundreds of thousands a
        // frame: until 2026-12-06 it was a map insert or removal each time, which showed in the
        // slot reads at Execute, vk179). The map is touched only when the slot's state changes.
        let bits = self.texback.unordered_bits.get_or_insert_with(|| crate::slotcache::SlotBits::new(SLOT_STRIDES_COUNT));
        match uav {
            Some(id) => {
                if !bits.contains(index) || self.texback.unordered.get(&index) != Some(&id) {
                    bits.insert(index);
                    self.texback.unordered.insert(index, id);
                    self.texback.shown.insert(id);
                    self.texw.unordered_slot_shows(id);
                }
            }
            None => {
                if bits.remove(index) {
                    self.texback.unordered.remove(&index);
                }
            }
        }
        // A linear texture bound in place over its title memory (`make_linear_in_place`: neither
        // its own memory nor the arena's) needs no pass: shaders write the title's bytes.
        let copied = |b: &Self, i: &Img| i.mem != vk::DeviceMemory::null() || b.arena_of.contains_key(&i.image);
        match uav.filter(|id| self.images.get(id).is_some_and(|i| wanted(&i.desc) && copied(self, i))) {
            Some(id) => {
                self.texback.slots.insert(index, id);
                self.read_hooks.insert(index);
            }
            None => {
                if !self.texback.slots.is_empty() {
                    self.texback.slots.remove(&index);
                }
            }
        }
    }

    /// An op reads slot `index`: if it is an unordered view of a texture of the kinds, the list
    /// writes that texture (the shortcut in the module note).
    pub(crate) fn texback_read(&mut self, index: u32) {
        if let Some(&id) = self.texback.slots.get(&index) {
            if !self.texback.written.contains(&id) {
                self.texback.written.push(id);
                // The list may store through the slot: the copy is ahead of its title memory until
                // its write-back at the end of the list (docs/xuma/one-write-path.md section 4). (A
                // fill owed to it was recorded ahead of this Execute's lists: `derived_reach`
                // forces the fills of copies with a GPU-written description.)
                self.texw.gpu_writes(id);
            }
        }
    }

    /// Texture `id` is destroyed: its job goes once the GPU is past it.
    pub(crate) fn texback_gone(&mut self, id: u64) {
        if !self.texback.shown.remove(&id) {
            // No unordered slot ever showed it: it is in no map but, possibly, the jobs.
            self.texback_drop_job(id);
            return;
        }
        self.texback.slots.retain(|_, v| *v != id);
        if self.texback.unordered.values().any(|v| *v == id) {
            let gone: Vec<u32> = self.texback.unordered.iter().filter(|e| *e.1 == id).map(|e| *e.0).collect();
            for index in gone {
                self.texback.unordered.remove(&index);
                if let Some(bits) = self.texback.unordered_bits.as_mut() {
                    bits.remove(index);
                }
            }
        }
        self.texback.written.retain(|v| *v != id);
        self.texback_drop_job(id);
    }

    /// The job of texture `id` goes once the GPU is past it (the texture went, or the title pages
    /// the job writes changed: `derived_reach`).
    pub(crate) fn texback_drop_job(&mut self, id: u64) {
        if let Some(j) = self.texback.jobs.remove(&id) {
            self.inflight_temps.push((self.hold_serial(), vec![j.lin, j.runs]));
        }
    }

    /// Before the list closes: every texture of the kinds its shaders wrote goes into its title
    /// memory, in the console's tiling, recorded at the end of the list (module note).
    pub(crate) fn textures_back(&mut self) {
        if self.texback.written.is_empty() {
            return;
        }
        // Diagnostic (corruption G, 2026-12-04; remove once G is closed): `VKB_NO_TEXBACK=1` drops
        // every write-back, to test whether stale write-backs land on memory the title reused.
        if crate::envc!("VKB_NO_TEXBACK").is_ok_and(|v| v != "0") {
            self.texback.written.clear();
            return;
        }
        let Some(cb) = self.cb else { return };
        let ids = std::mem::take(&mut self.texback.written);
        let mut ready = vec![];
        for id in ids {
            if self.texback_job(id) {
                ready.push(id);
            }
        }
        if ready.is_empty() || self.detile.0 == vk::Pipeline::null() {
            return;
        }
        // Contract C8: the write-backs change title bytes; the other objects made from them (not the
        // written texture's own copy, which holds them) are told.
        let wrote: Vec<(u64, u64, u64)> = ready.iter().map(|id| (self.texback.jobs[id].title, self.texback.jobs[id].dst.1, *id)).collect();
        for (address, len, id) in wrote {
            self.derived_gpu_wrote(address, len, Some(id));
            // From the end of this list on, title memory is what the copy holds.
            self.texw.synced_by_write_back(id);
        }
        self.end_pass(cb);
        let (pipe, layout) = self.detile;
        unsafe {
            // The shaders' writes before the copies.
            self.barrier_all(cb);
            for id in &ready {
                let j = &self.texback.jobs[id];
                // Rule 32: a job whose title pages changed was dropped before this event's work.
                self.derived_use(j.registration, "a texture write-back into title memory");
                self.vk.cmd_copy_image_to_buffer(cb, j.image, vk::ImageLayout::GENERAL, j.lin.buf, &j.regions);
            }
            let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[m], &[], &[]);
            self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            for id in &ready {
                let j = &self.texback.jobs[id];
                // detile.comp: dst.w[l] = src.w[t] per run; with the runs' offsets swapped, src is the
                // linear copy and dst the title memory.
                let mut pc = [0u8; 32];
                pc[..8].copy_from_slice(&j.lin.addr.to_le_bytes());
                pc[8..16].copy_from_slice(&j.dst.0.to_le_bytes());
                pc[16..24].copy_from_slice(&j.runs.addr.to_le_bytes());
                pc[24..28].copy_from_slice(&j.count.to_le_bytes());
                self.vk.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.vk.cmd_dispatch(cb, j.count.div_ceil(64), 1, 1);
                self.texback.made.0 += 1;
                self.texback.made.1 += j.lin.size;
            }
            // The title's CPU reads them once the list has run; later GPU work may read them too.
            let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[m], &[], &[]);
        }
        // The list's own state is gone (a compute pipeline of ours is bound).
        self.bound.0 = vk::CommandBuffer::null();
        self.need_barrier = true;
        self.pf_count("tex: shader-written textures into title memory (texback)");
    }

    /// Synchronisation on CPU access (docs/xuma/cpu-access-sync.md): a thread of the title is about
    /// to store into `ranges` of title memory and waits. Every watched copy made from bytes there
    /// that is ahead of its title memory (the GPU wrote it since the two were last equal) is written
    /// back into it now, in a submission of its own behind everything submitted so far; from that
    /// point of the queue the two are equal, so the store that follows, reported by the guards, is
    /// applied by a fill without undoing a GPU write. Called by the live loop for a `SYNC` event,
    /// between Executes. The timeline value to wait for (0: nothing was written back).
    ///
    /// `pages`: the physical pages about to be written, by ledger number, with the bytes of each
    /// the write touches (C8 step 3): the copies are found through every address that showed a
    /// page at this position, whatever address the writer goes through and whatever address a
    /// copy was made through. `write`: the token of a writer that reports its own bytes (step 5);
    /// its copies stay open until [`Self::cpu_write_published`] with that token. `None`: a store
    /// through the guards, whose copies stay open until the guards report it.
    pub fn sync_cpu_access(&mut self, pages: &[umem::pagesync::Owed], write: Option<u64>) -> u64 {
        self.texback.synced[0] += 1;
        if self.cb.is_some() {
            self.fail("cpu sync: asked while a list is being recorded (nothing written back)", || format!("{pages:x?}"));
            return 0;
        }
        // The objects as they are at this position of the stream.
        self.derived_reach();
        let mut ids: Vec<u64> = Vec::new();
        for did in umem::derived::over_pages_at_position(pages) {
            if let Some(id) = self.derived_copy_of(did).filter(|id| self.texw.watched(*id) && !ids.contains(id)) {
                ids.push(id);
            }
        }
        // From here until the store is reported (by the guards, or by the writer itself), the
        // CPU may write these copies' memory at any time: title memory is kept their authority
        // (`TexWatch::cpu_open`, `TexWatch::cpu_writes`).
        match write {
            Some(token) => self.texw.cpu_write_begins(token, &ids),
            None => self.texw.cpu_open.extend(ids.iter().copied()),
        }
        ids.retain(|id| self.texw.gpu_ahead.contains(id));
        self.write_back_now(ids)
    }

    /// C8 step 5, publication: the writer whose synchronisation was `token` reported its bytes
    /// (`umem::derived::wrote`, stamped before this event): the copies it opened are closed on
    /// its account. The fill its report owes them is the registry's to tell, at its position.
    pub fn cpu_write_published(&mut self, token: u64) {
        if !self.texw.cpu_write_ends(token) {
            self.fail("cpu sync: the publication of a write the renderer was never asked to synchronise", || format!("token {token}"));
        }
    }

    /// After a submission: the copies whose memory the title's CPU may be writing (`cpu_open`)
    /// that the submission's lists wrote, or may have, are written back right behind it, so that
    /// title memory stays what they hold.
    pub(crate) fn cpu_open_after_submit(&mut self) {
        if !self.texw.cpu_open_any() {
            return;
        }
        let mut ids: Vec<u64> = self.texw.cpu_open.iter().chain(self.texw.cpu_writes.keys()).copied().filter(|id| self.texw.gpu_ahead.contains(id)).collect();
        ids.sort_unstable();
        ids.dedup();
        self.write_back_now(ids);
    }

    /// Writes the copies `ids` back into their title memory now, in a submission of its own behind
    /// everything submitted so far; they are equal to it from there on. The submission's timeline
    /// value (0: nothing was written back).
    fn write_back_now(&mut self, ids: Vec<u64>) -> u64 {
        if ids.is_empty() {
            return 0;
        }
        // Fills recorded so far run before the write-backs (a fill owed to one of these copies).
        self.flush_setup();
        struct Back {
            id: u64,
            image: vk::Image,
            lin: (vk::Buffer, u64),
            dst: u64,
            runs: u64,
            count: u32,
            regions: Vec<vk::BufferImageCopy>,
            title: (u64, u64),
        }
        let mut backs: Vec<Back> = Vec::new();
        for id in ids {
            if self.texback_job(id) {
                let j = &self.texback.jobs[&id];
                self.derived_use(j.registration, "a texture write-back into title memory for a CPU access");
                backs.push(Back { id, image: j.image, lin: (j.lin.buf, j.lin.addr), dst: j.dst.0, runs: j.runs.addr, count: j.count, regions: j.regions.clone(), title: (j.title, j.dst.1) });
            } else {
                // Rule 32: the store lands on older bytes and its report will find the copy ahead.
                self.texback.synced[3] += 1;
                self.fail("cpu sync: a texture copy ahead of its title memory cannot be written back before a CPU store", || format!("texture {id:#x}"));
            }
        }
        let (pipe, layout) = self.detile;
        if backs.is_empty() || pipe == vk::Pipeline::null() {
            return 0;
        }
        let recorded = self.record_setup(|d, cb| unsafe {
            for b in &backs {
                d.dev.cmd_copy_image_to_buffer(cb, b.image, vk::ImageLayout::GENERAL, b.lin.0, &b.regions);
            }
            let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ);
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[m], &[], &[]);
            d.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            for b in &backs {
                // detile.comp with the runs' offsets swapped: the linear copy into title memory.
                let mut pc = [0u8; 32];
                pc[..8].copy_from_slice(&b.lin.1.to_le_bytes());
                pc[8..16].copy_from_slice(&b.dst.to_le_bytes());
                pc[16..24].copy_from_slice(&b.runs.to_le_bytes());
                pc[24..28].copy_from_slice(&b.count.to_le_bytes());
                d.dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                d.dev.cmd_dispatch(cb, b.count.div_ceil(64), 1, 1);
            }
            let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[m], &[], &[]);
        });
        if let Err(e) = recorded {
            self.fail("cpu sync: the write-backs could not be recorded", || e);
            return 0;
        }
        // Contract C8: the write-backs change title bytes; the other objects made from them are told.
        for b in &backs {
            self.derived_gpu_wrote(b.title.0, b.title.1, Some(b.id));
        }
        self.flush_setup();
        if self.lost {
            return 0;
        }
        // After the submission (which marks the unordered copies written again, texwatch.rs): from
        // the end of it, title memory is what each copy holds.
        for b in &backs {
            self.texw.synced_by_write_back(b.id);
        }
        self.texback.synced[1] += 1;
        self.texback.synced[2] += backs.len() as u64;
        self.serial
    }

    /// Synchronisations on CPU access since the start: requests, those that wrote a copy back,
    /// copies written back, copies that could not be.
    pub fn cpu_syncs(&self) -> [u64; 4] {
        self.texback.synced
    }

    /// Copies whose title memory is kept their authority for a CPU write under way: for a store
    /// through the guards (until the guards' report), for a writer that reports its own bytes
    /// (until its publication).
    pub fn cpu_open_now(&self) -> (usize, usize) {
        (self.texw.cpu_open.len(), self.texw.cpu_writes.len())
    }

    /// The job of texture `id`, made or brought up to date. False, noted, when it cannot be made.
    fn texback_job(&mut self, id: u64) -> bool {
        let Some(img) = self.images.get(&id).copied() else { return false };
        // The texture's key, from the placed key or the object.
        let key = self.tex_key_of(id);
        let info = match self.fill_info.get(&id) {
            Some(i) => Some((**i).clone()),
            None => self.tex.as_mut().and_then(|p| p(&key)).map(|(i, _)| i),
        };
        let d = img.desc;
        let what = || format!("{id:#x} {}x{} fmt {}", d.width, d.height, d.format);
        let Some(info) = info else {
            self.note("texback: shader-written texture the provider does not know (not written back)", what);
            return false;
        };
        let Some((address, tiled_bytes)) = texback_destination(&info) else {
            let why = format!("{:?}", info.source);
            self.note("texback: shader-written texture without title memory (not written back)", || format!("{} {why}", what()));
            return false;
        };
        // One GPU range for the whole allocation (the fill path splits runs over umem pieces; these
        // textures are 16-512 KiB and one range so far: counted if not).
        let Some(loc) = self.tm.as_ref().and_then(|t| t.locate_span(address, tiled_bytes)).filter(|l| l.remaining >= tiled_bytes && l.device_address % 4 == 0) else {
            // Rule 32 (memtimeline 2026-11-29): no CPU path behind it; the title would read stale texels.
            let tl = umem::timeline::hole("texback destination not one GPU range", address);
            self.fail("texback: title memory not one GPU range (not written back)", || format!("{} at {address:#x}+{tiled_bytes:#x} {tl}", what()));
            return false;
        };
        let dst = (loc.device_address, tiled_bytes);
        if self.texback.jobs.get(&id).is_some_and(|j| j.image == img.image && j.dst == dst) {
            return true;
        }
        if let Some(old) = self.texback.jobs.remove(&id) {
            self.inflight_temps.push((self.hold_serial(), vec![old.lin, old.runs]));
        }
        let registration = self.derived_write_back(id, (address, tiled_bytes));
        let runs = match info.detile_runs() {
            Ok(r) if !r.is_empty() && r.iter().all(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0 && r[0] + r[2] <= tiled_bytes && r[1] < 1 << 32) => r,
            r => {
                let e = format!("{:?}", r.map(|r| r.len()));
                self.note("texback: no 4-byte detile runs (not written back)", || format!("{} {e}", what()));
                return false;
            }
        };
        // First use: what the console's tiling is (the question whether a linear image in place
        // would do, plan item 8).
        self.note("texback: texture written back (first use; tiling, address)", || format!("{} {:?} swizzle {:?} mips {} at {address:#x}+{tiled_bytes:#x}, {} runs", what(), info.tiling, info.swizzle, info.mips, runs.len()));
        // G investigation: every written-back texture once, in full (the note keeps 9 samples), so the
        // title memory the CPU reads can be watched (`BOXON_PEEK`).
        eprintln!("texback: written back: {} at {address:#x}+{tiled_bytes:#x} {:?}", what(), info.tiling);
        let words: Vec<u32> = runs.iter().flat_map(|r| [r[1] as u32, r[0] as u32, r[2] as u32]).collect();
        let Ok(rb) = self.d.buffer(umem::budget::Account::Staging, words.len() as u64 * 4, vk::BufferUsageFlags::STORAGE_BUFFER, true) else { return false };
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), rb.ptr, words.len() * 4) };
        let lin_len = info.contents_bytes.next_multiple_of(4);
        let Ok(lin) = self.d.buffer(umem::budget::Account::Staging, lin_len, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false) else {
            self.d.free_buf(rb);
            return false;
        };
        let aspect = aspect_of(img.fmt, false);
        let regions = info
            .subresources
            .iter()
            .filter(|s| img.level(s.mip).is_some() && s.layer < img.layers)
            .map(|s| {
                vk::BufferImageCopy::default()
                    .buffer_offset(s.offset)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(s.mip - img.base).base_array_layer(s.layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: s.depth.max(1) })
            })
            .collect();
        let count = runs.len() as u32;
        self.texback.jobs.insert(id, Job { image: img.image, dst, title: address, registration, lin, runs: rb, count, regions });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::texture::{Source, TexKey, TextureInfo};

    #[test]
    fn xor_depth_stays_host_rendered() {
        let desc = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format: 40, samples: 1, quality: 0, layout: 0x100 | 27, flags: 2 };
        let info = TextureInfo::build(TexKey::Object(0x77e5_e3e0), desc, Some(0x1_0000_0000), None, 1).expect("texture info");
        assert!(matches!(info.source, Source::None(_)), "{:?}", info.source);
    }

    #[test]
    fn kinds_are_the_water_maps() {
        let d = |width, height, format| ResourceDesc { dimension: 3, alignment: 0, width, height, depth_or_array: 1, mips: 1, format, samples: 1, quality: 0, layout: 0, flags: 4 };
        assert!(wanted(&d(256, 256, 41)));
        assert!(wanted(&d(256, 256, 16)));
        assert!(!wanted(&d(256, 256, 2)));
        assert!(!wanted(&ResourceDesc { samples: 4, ..d(256, 256, 41) }));
    }

    #[test]
    fn texback_destination_accepts_xor_uav_and_computes_4byte_runs() {
        for (format, layout, flags) in [(41, 0x100 | 27, 4), (41, 0, 1 | 4), (16, 0x100 | 27, 4)] {
            let desc = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format, samples: 1, quality: 0, layout, flags };
            let info = TextureInfo::build(TexKey::Object(0x77e5_e3e0), desc, Some(0x1_0000_0000), None, 1).expect("texture info");
            // CONTRACTS.md C1: a colour/UAV texture the GPU writes starts from its title memory.
            assert!(matches!(info.source, Source::TitleMemory { address: 0x1_0000_0000, .. }), "XOR GPU-written colour/UAV starts from title memory: {:?}", info.source);
            let (addr, tiled_bytes) = texback_destination(&info).expect("XOR UAV texture still has title memory address");
            assert_eq!(addr, 0x1_0000_0000);
            let runs = info.detile_runs().expect("SW_64KB_R_X detile runs");
            assert!(!runs.is_empty());
            assert!(runs.iter().all(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0 && r[0] + r[2] <= tiled_bytes && r[1] < (1 << 32)));
        }

        let no_addr_desc = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format: 41, samples: 1, quality: 0, layout: 0x100 | 27, flags: 4 };
        let no_addr = TextureInfo::build(TexKey::Object(1), no_addr_desc, None, None, 1).unwrap();
        assert_eq!(texback_destination(&no_addr), None);
        let zero_addr = TextureInfo::build(TexKey::Object(2), no_addr_desc, Some(0), None, 1).unwrap();
        assert_eq!(texback_destination(&zero_addr), None);
    }

    #[test]
    fn slot_read_hooks_source_has_no_pre_reset_stale_reads() {
        let src = include_str!("slotwrite.rs");
        assert!(src.contains("self.slot_read_hooks(v.addr, index);"));
        assert!(src.contains("self.slot_read_hooks(addr, index);"));
        let begin_fast_from = src.find("fn begin_fast_slot(").unwrap();
        let begin_fast_to = src[begin_fast_from..].find("fn end_fast_slot(").unwrap() + begin_fast_from;
        let begin_fast = &src[begin_fast_from..begin_fast_to];
        assert!(!begin_fast.contains("texback_read("), "begin_fast_slot must not attribute an overwrite to the old slot occupant");
        assert!(!begin_fast.contains("twin_read("), "begin_fast_slot must not attribute an overwrite to the old slot occupant");
    }
}
