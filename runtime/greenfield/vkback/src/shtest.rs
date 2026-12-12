//! XUMA shader execution harness, level 1 (docs/xuma/shader-harness.md): runs one translated
//! compute shader on the device exactly as a run makes and binds it, outside the game, and returns
//! what it wrote. The translator's semantic tests (xuma-vkshader `emit/*_tests.rs`) use it through
//! `emit::vkhost` to run their synthetic programs on the chain XUMA runs (DXIL -> dxil-probe ->
//! SPIR-V -> this device), beside the D3D12 host they were written for.
//!
//! What is the run's own code, not a copy:
//! * the translation's interface: translate-dir's meta (`emit::vkback_meta`, one writer) read by
//!   [`shader::parse`] as a run reads its shader database;
//! * dxil-probe with the run's arguments (`--push-base`, `--user-dwords`, `--root`, `--title-base`;
//!   `Tools::probe_one`), its wave sizes ([`Waves::from_probe`]);
//! * the pipeline: [`layout::make`] (set 0 the resource descriptor buffer, set 1 the sampler heap,
//!   256 bytes of push constants), [`layout::with_samplers`] (set 2, the static samplers) and
//!   [`pipejob::make_with`] (the layout contract `check_spirv`, the coherence patch, the console's
//!   wave size);
//! * descriptors: the bytes [`descjob::buf_blob`] makes, at the slots and bindings `descjob`'s
//!   `buf_view` writes them (an SRV in binding 4, a UAV in 5 and 4, a CBV in 6, every buffer's raw
//!   twin at `RAW_TWIN + slot` in 4 and 5, typed buffers also in 2 or 3), images in 0 and 1;
//! * the push block: root views as device addresses from word `push_base`, two words each, in the
//!   meta's order, then the user words (`draw.rs` `push_one`).
//!
//! What stands in for the run: the title window is one host-visible buffer whose device address is
//! the probe's `--title-base` (title address `a` is byte `a` of it, [`TITLE_WINDOW`] bytes; umem's
//! sparse window in a run); heap slot `i` is view `i` of the dispatch (the title's heap in a run);
//! buffer views (SRVs and UAVs) are title memory, in the window from [`VIEWS_AT`], as a run's are;
//! the stride table (root `t255`, vkback's `strides`: bytes per element and title address per slot)
//! is filled from the views unless the test gives its own; the past-the-window counter is a small
//! buffer at `MEM_BASE + FLAT_PAST`.
//!
//! Host words a level-1 program cannot have a meaning for (the title address in a table's buffer
//! view, 0x101/0x102; a root view's title address, 0x104/0x105) are refused, not invented (AGENTS.md
//! rule 3).
use crate::descjob::buf_blob;
use crate::dev::{Buf, Dev};
use crate::shader::{SamplerDesc, Translated, Waves};
use crate::{layout, pipejob, Blob, RAW_TWIN};
use ash::vk;
use std::path::PathBuf;

/// Bytes of the title window: title addresses `0..TITLE_WINDOW` are backed.
pub const TITLE_WINDOW: u64 = 16 << 20;
/// The heap slot the host word `USER_MEMORY_BASE` (0x100) names: the past-the-window counter sits
/// at `MEM_BASE + FLAT_PAST` (far above any test's views, below the raw twins).
pub const MEM_BASE: u32 = 1 << 20;
/// Bytes of the past-the-window buffer (the count, the per-shader table, the page bitmaps, the
/// last writers and the material tracker's level-3 watch and bitmap), as a run's (`flatviews.rs`).
const PAST_BYTES: u64 = {
    use xuma_vkshader::emit::{MATTRACK_SAMPLED_AT, MATTRACK_SAMPLED_BYTES};
    (MATTRACK_SAMPLED_AT + MATTRACK_SAMPLED_BYTES) as u64
};
/// Where buffer views live in the title window: a run's buffer views are title memory, so their
/// title addresses (the stride table's, `VIEW_ADDRESSES`) are where their bytes are. A dispatch's
/// `memory` stays below.
pub const VIEWS_AT: u64 = 8 << 20;
/// The stride table (root SRV `t255`, vkshader `SLOT_STRIDES`) as vkback keeps it.
const STRIDES_BYTES: u64 = xuma_vkshader::emit::SLOT_STRIDES_BYTES as u64;
/// An address of [`Dispatch::memory`] from here on is a byte of the stride table instead of title
/// memory (`TABLE_AT + offset`): the entries a run's host keeps for view-table entries and for
/// shapes of placed views (vkshader `VIEW_ADDRESSES`, `VIEW_SIZES`, `VIEW_SHAPES`), which a test
/// of direct descriptors gives itself. Zeroed again before the next dispatch.
pub const TABLE_AT: u64 = 1 << 40;
/// How long a dispatch may run before it counts as a GPU hang.
const TIMEOUT_NS: u64 = 20_000_000_000;

/// How [`View::Buffer`] is viewed (as D3D12's buffer SRV descriptions).
#[derive(Clone, Copy, Debug)]
pub enum Stride {
    Raw,
    /// RGBA32F elements.
    Typed,
    /// Structured, elements of this many bytes.
    Structured(u32),
    /// Typed, elements of this DXGI format of this many bytes.
    Format(u32, u32),
}

/// A view at heap slot `i` (its position in [`Dispatch::views`]).
#[derive(Clone, Copy, Debug)]
pub enum View<'a> {
    /// An RGBA32F texture (width, height, texels).
    Texture(u32, u32, &'a [[f32; 4]]),
    /// An RGBA32F cube (face size, mips, texels in D3D12 subresource order: face by face, each mip).
    Cube(u32, u16, &'a [[f32; 4]]),
    /// A raw buffer UAV of this many dwords, zeroed.
    RawUav(u32),
    /// An RGBA32F storage texture (width, height), zeroed.
    TextureUav(u32, u32),
    /// An R32_UINT storage texture (width, height), zeroed.
    UintTextureUav(u32, u32),
    /// A typed RGBA16F buffer UAV of this many elements, zeroed.
    HalfUav(u32),
    /// A constant buffer of these dwords.
    Cbv(&'a [u32]),
    /// A buffer SRV over these dwords.
    Buffer { data: &'a [u32], stride: Stride },
}

/// One dispatch's inputs.
pub struct Dispatch<'a> {
    /// The console's user-data words by user-data index (root kinds 0 and 2; the table words are
    /// heap slots, as the D3D12 host's). Host words (kinds 6 and up) are the host's to fill.
    pub user: &'a [u32],
    /// Root views by (class 'c'/'s'/'u', root slot): their dwords.
    pub roots: &'a [((char, u32), &'a [u32])],
    pub views: &'a [View<'a>],
    /// The sampler heap, slots 0..
    pub samplers: &'a [SamplerDesc],
    pub groups: [u32; 3],
    /// Title memory written before the dispatch: (title address, dwords). The rest of the window
    /// is zero.
    pub memory: &'a [(u64, &'a [u32])],
    /// Host word 0x106 (`USER_DISPATCH_THREADS_X`): threads along X that run, 0 = all.
    pub threads_x: u32,
}

/// What a dispatch wrote.
pub struct Ran {
    /// Each UAV's contents in heap order (textures row by row, tight; float texels as bits).
    pub uavs: Vec<Vec<u32>>,
    /// Accesses by address past the window (dword 0 of the past-the-window buffer).
    pub past_window: u32,
    /// Material tracker level 3 (`XUMA_MATTRACK_SPV` translations): the heap indices the texel
    /// reads marked, and the watch header's hits and last shader id.
    pub sampled: Vec<u32>,
    pub watch_hits: u32,
    pub watch_shader: u32,
}

/// A compute pipeline made from one translation.
pub struct Compute {
    pipe: vk::Pipeline,
    layout: vk::PipelineLayout,
    set2: vk::DescriptorSetLayout,
    samplers: Vec<vk::Sampler>,
    pub tr: Translated,
    /// The SPIR-V dxil-probe made (for a test that wants to look at it).
    pub spirv: Vec<u32>,
    /// The subgroup size the pipeline was made with (`pipejob::console_size`).
    pub subgroup: u32,
}

/// The device, the pipeline layout of every translated shader and the descriptor buffers.
pub struct Host {
    pub d: Dev,
    layout: layout::Layout,
    dbx: ash::ext::descriptor_buffer::Device,
    dsz: [u64; 7],
    boff: [u64; 7],
    cnt: [u32; 7],
    null: [Blob; 7],
    sampler_size: u64,
    res: Buf,
    smp: Buf,
    window: Buf,
    past: Buf,
    strides: Buf,
    probe: PathBuf,
    tmp: PathBuf,
    made: u64,
    /// The heap index the level-3 watch looks at in the next dispatches (`u32::MAX`: none, as a
    /// run starts).
    watch: std::cell::Cell<u32>,
    /// Stride table entries the last dispatch was given (`TABLE_AT`): (byte offset, dwords).
    tables_given: std::cell::Cell<Vec<(u64, usize)>>,
}

// SAFETY: the mapped pointers in `Buf` point into memory owned by the host; the host is used from
// one thread at a time (its users hold a lock, as the D3D12 host's do).
unsafe impl Send for Host {}

fn vkerr(e: vk::Result) -> String {
    format!("vulkan: {e}")
}

/// dxil-probe: `XUMA_DXIL_PROBE`, else where vkback installs its tools (`shader::installed_tool`),
/// else `%USERPROFILE%/.local/share/xuma/vkback`.
pub fn probe_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("XUMA_DXIL_PROBE").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(p));
    }
    if let Some(p) = crate::shader::installed_tool("dxil-probe") {
        return Some(p);
    }
    let p = PathBuf::from(std::env::var_os("USERPROFILE")?).join(".local/share/xuma/vkback").join(format!("dxil-probe{}", std::env::consts::EXE_SUFFIX));
    p.is_file().then_some(p)
}

impl Host {
    pub fn new() -> Result<Host, String> {
        let probe = probe_path().ok_or("no dxil-probe (XUMA_DXIL_PROBE, or vkback's tool folder)")?;
        let d = Dev::new()?;
        let layout = layout::make(&d, 0)?;
        let dbx = ash::ext::descriptor_buffer::Device::new(&d.instance, &d.dev);
        let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            // SAFETY: a plain query into live structures.
            unsafe { d.instance.get_physical_device_properties2(d.phys, &mut p2) };
        }
        // SAFETY: plain queries and object creation on a live device.
        unsafe {
            let dsz = [
                props.sampled_image_descriptor_size as u64,
                props.storage_image_descriptor_size as u64,
                props.uniform_texel_buffer_descriptor_size as u64,
                props.storage_texel_buffer_descriptor_size as u64,
                props.storage_buffer_descriptor_size as u64,
                props.storage_buffer_descriptor_size as u64,
                props.uniform_buffer_descriptor_size as u64,
            ];
            let l0 = layout.sets[0];
            let boff: [u64; 7] = std::array::from_fn(|i| dbx.get_descriptor_set_layout_binding_offset(l0, i as u32));
            let size0 = dbx.get_descriptor_set_layout_size(l0);
            let sampler_size = props.sampler_descriptor_size as u64;
            // Host visible: the descriptors of a dispatch are written before it is recorded and
            // after the previous one completed (a run writes through staging copies in command order).
            let res = d.buffer(umem::budget::Account::Other("shader test"), size0, vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, true)?;
            let smp = d.buffer(umem::budget::Account::Other("shader test"), 2048 * sampler_size, vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT, true)?;
            std::ptr::write_bytes(res.ptr, 0, size0 as usize);
            std::ptr::write_bytes(smp.ptr, 0, (2048 * sampler_size) as usize);
            // Buffer views live in it (`VIEWS_AT`), typed ones too.
            let window = d.buffer(umem::budget::Account::Other("shader test"), TITLE_WINDOW, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER, true)?;
            let past = d.buffer_readback(umem::budget::Account::Other("shader test"), PAST_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            let strides = d.buffer(umem::budget::Account::Other("shader test"), STRIDES_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
            std::ptr::write_bytes(strides.ptr, 0, STRIDES_BYTES as usize);
            let null: [Blob; 7] = std::array::from_fn(|b| match b {
                0 | 1 => {
                    let ty = if b == 0 { vk::DescriptorType::SAMPLED_IMAGE } else { vk::DescriptorType::STORAGE_IMAGE };
                    let info = vk::DescriptorImageInfo::default();
                    let mut out = Blob::new(dsz[b]);
                    let data = if b == 0 { vk::DescriptorDataEXT { p_sampled_image: &info } } else { vk::DescriptorDataEXT { p_storage_image: &info } };
                    dbx.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(ty).data(data), &mut out);
                    out
                }
                _ => buf_blob(&dbx, &dsz, b as u32, 0, 0, vk::Format::UNDEFINED),
            });
            let tmp = std::env::temp_dir().join(format!("xuma-shtest-{}", std::process::id()));
            std::fs::create_dir_all(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
            let h = Host { cnt: crate::desc_counts(0), d, layout, dbx, dsz, boff, null, sampler_size, res, smp, window, past, strides, probe, tmp, made: 0, watch: std::cell::Cell::new(u32::MAX), tables_given: Default::default() };
            // Every slot a level-1 program can reach starts null (zeros need not be a null
            // descriptor), as the run's null fill leaves the heap: the views' slots below
            // `MEM_BASE`'s, the null slot the translator clamps to, and the twins of both.
            for i in (0..4096).chain([RAW_TWIN - 1]) {
                h.null_slot(i);
            }
            let past_slot = MEM_BASE + xuma_vkshader::emit::FLAT_PAST;
            let blob = buf_blob(&h.dbx, &h.dsz, 4, h.past.addr, PAST_BYTES, vk::Format::UNDEFINED);
            for (b, i) in [(4, past_slot), (5, past_slot), (4, past_slot + RAW_TWIN), (5, past_slot + RAW_TWIN)] {
                h.desc(b, i, &blob);
            }
            Ok(h)
        }
    }

    /// The heap index the material tracker's level-3 watch looks at from the next dispatch on
    /// (`u32::MAX`: none).
    pub fn set_watch(&self, index: u32) {
        self.watch.set(index);
    }

    /// The device address of title address 0 (dxil-probe's `--title-base`).
    pub fn title_base(&self) -> u64 {
        self.window.addr
    }

    /// `dwords` of title memory at `addr` (after a dispatch).
    pub fn title_read(&self, addr: u64, dwords: usize) -> Result<Vec<u32>, String> {
        if addr % 4 != 0 || addr + dwords as u64 * 4 > TITLE_WINDOW {
            return Err(format!("title read {addr:#x} + {dwords} dwords outside the window"));
        }
        // SAFETY: inside the mapped window, which no dispatch is writing (each one is waited for).
        Ok(unsafe { std::slice::from_raw_parts(self.window.ptr.add(addr as usize).cast::<u32>(), dwords) }.to_vec())
    }

    fn desc(&self, binding: u32, index: u32, blob: &[u8]) {
        let b = binding as usize;
        assert!(index < self.cnt[b], "slot {index} past binding {binding}'s {}", self.cnt[b]);
        let off = self.boff[b] + u64::from(index) * self.dsz[b];
        // SAFETY: inside the mapped set-0 buffer (the slot is below the binding's count).
        unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), self.res.ptr.add(off as usize), blob.len()) };
    }

    /// Null descriptors in every binding of slot `i`, and in its raw twin's (`descjob` `null_slot`).
    fn null_slot(&self, i: u32) {
        for b in 0..7u32 {
            let blob = self.null[b as usize];
            self.desc(b, i, &blob);
            if b == 4 || b == 5 {
                self.desc(b, i + RAW_TWIN, &blob);
            }
        }
    }

    /// Slot `i`'s stride table entries (`bufview.rs` `write_buffer_view`): the bytes per element
    /// (1 raw, the stride of a structured view, a typed view's bytes and `fmt::view_kind`; 0 none)
    /// and the view's title address (0 for a constant view or an image).
    fn stride_entry(&self, i: u32, entry: u32, addr: u64) {
        use xuma_vkshader::emit::{SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
        if i >= SLOT_STRIDES_COUNT {
            return;
        }
        // SAFETY: inside the mapped stride table (`i` below its count).
        unsafe {
            self.strides.ptr.cast::<u32>().add(i as usize).write(entry);
            self.strides.ptr.add(VIEW_ADDRESSES as usize + 8 * i as usize).cast::<u64>().write_unaligned(addr);
        }
    }

    /// Translates `dxil` (with translate-dir's `meta`) to SPIR-V with dxil-probe as a run does, and
    /// makes its compute pipeline.
    pub fn compute(&mut self, dxil: &[u8], meta: &str) -> Result<Compute, String> {
        let tr = xuma_shaderstore::parse_shader_meta("CS", meta.as_bytes())?;
        let v: serde_json::Value = serde_json::from_str(meta).map_err(|e| format!("meta: {e}"))?;
        let (dwords, roots) = crate::shader::interface(&v)?;
        self.made += 1;
        let (dx, spv) = (self.tmp.join(format!("{}.dxil", self.made)), self.tmp.join(format!("{}.spv", self.made)));
        std::fs::write(&dx, dxil).map_err(|e| format!("{}: {e}", dx.display()))?;
        let mut cmd = std::process::Command::new(&self.probe);
        cmd.arg(&dx).arg(&spv).arg("--push-base").arg(tr.push_base.to_string()).arg("--user-dwords").arg(dwords.to_string());
        cmd.arg("--title-base").arg(format!("{:#x}", self.title_base()));
        if !roots.is_empty() {
            cmd.arg("--root").arg(roots.iter().map(|(c, s)| format!("{c}:{s}")).collect::<Vec<_>>().join(","));
        }
        let out = cmd.output().map_err(|e| format!("{}: {e}", self.probe.display()))?;
        let said = String::from_utf8_lossy(&out.stdout).into_owned();
        let _ = std::fs::remove_file(&dx);
        if !said.contains("\"status\":\"ok\"") {
            let _ = std::fs::remove_file(&spv);
            return Err(format!("dxil-spirv: {} {}", said.trim(), String::from_utf8_lossy(&out.stderr).trim()));
        }
        let waves = Waves::from_probe(&said);
        let bytes = std::fs::read(&spv).map_err(|e| format!("{}: {e}", spv.display()))?;
        let _ = std::fs::remove_file(&spv);
        let mut spirv = crate::shader::spirv_words(&bytes)?;
        // Diagnostic `XUMA_SHTEST_NAN_PRESERVE=1` (off by default, said on stderr when it acts):
        // the module declares SignedZeroInfNanPreserve for its float widths, which dxil-probe does
        // not (FLOAT_CONTROLS_2 off), to tell a NaN/Inf difference of the driver from one of the
        // translation. Not a fix: what the run's pipelines get is the probe's output.
        if std::env::var("XUMA_SHTEST_NAN_PRESERVE").is_ok_and(|v| v == "1") {
            nan_preserve(&mut spirv);
            eprintln!("shtest: XUMA_SHTEST_NAN_PRESERVE: SignedZeroInfNanPreserve added (diagnostic)");
        }
        // `XUMA_SHTEST_KEEP=<dir>`: each pipeline's DXIL, SPIR-V and meta kept there (`<n>.*`).
        if let Some(dir) = std::env::var_os("XUMA_SHTEST_KEEP").map(PathBuf::from) {
            let _ = std::fs::create_dir_all(&dir);
            let n = format!("{}-{}", std::process::id(), self.made);
            let _ = std::fs::write(dir.join(format!("{n}.dxil")), dxil);
            let _ = std::fs::write(dir.join(format!("{n}.spv")), &bytes);
            let _ = std::fs::write(dir.join(format!("{n}.meta.json")), meta);
        }
        let mut descs: [Option<SamplerDesc>; 9] = [None; 9];
        for (i, q) in tr.samplers.iter().enumerate().take(9) {
            descs[i] = Some(*q);
        }
        let (pl, set2, samplers) = layout::with_samplers(&self.d, self.layout.sets, &descs)?;
        let job = pipejob::Job { id: 0, n: 0, stages: vec![(vk::ShaderStageFlags::COMPUTE, pipejob::Code::Words(spirv.clone()), waves)], layout: pl, gfx: None };
        let subgroup = waves.map_or(64, pipejob::console_size);
        match pipejob::make_with(&self.d.dev, vk::PipelineCache::null(), &job, vk::PipelineCreateFlags::empty()) {
            Ok(pipe) => Ok(Compute { pipe, layout: pl, set2, samplers, tr, spirv, subgroup }),
            Err(e) => {
                // SAFETY: nothing uses them.
                unsafe {
                    self.d.dev.destroy_pipeline_layout(pl, None);
                    self.d.dev.destroy_descriptor_set_layout(set2, None);
                    for s in samplers {
                        self.d.dev.destroy_sampler(s, None);
                    }
                }
                Err(e)
            }
        }
    }

    /// Destroys a pipeline made by [`Host::compute`].
    pub fn free(&self, c: Compute) {
        // SAFETY: every dispatch with it was waited for.
        unsafe {
            self.d.dev.destroy_pipeline(c.pipe, None);
            self.d.dev.destroy_pipeline_layout(c.layout, None);
            self.d.dev.destroy_descriptor_set_layout(c.set2, None);
            for s in c.samplers {
                self.d.dev.destroy_sampler(s, None);
            }
        }
    }

    /// The push block of `c` for `x` (`draw.rs` `push_one`): root view addresses, then user words.
    fn push_block(&self, c: &Compute, x: &Dispatch, root_addr: &[u64]) -> Result<Vec<u32>, String> {
        let tr = &c.tr;
        let mut w = vec![0u32; 64];
        for (i, a) in root_addr.iter().enumerate() {
            let at = tr.push_base as usize + 2 * i;
            w[at] = *a as u32;
            w[at + 1] = (*a >> 32) as u32;
        }
        let base = tr.push_base as usize + 2 * tr.roots.len();
        for u in &tr.user_words {
            let v = match u.root {
                0 | 2 => *x.user.get(u.index as usize).ok_or_else(|| format!("user word {} (root {} slot {} dword {}) not given", u.index, u.root, u.slot, u.dword))?,
                r if r >= 6 => match r - 6 {
                    0x100 => MEM_BASE,
                    0x103 => 0,
                    0x106 => x.threads_x,
                    // The heap starts at slot 0 (pass B's `USER_HEAP_BASE`).
                    0x107 | 0x108 => 0,
                    k => return Err(format!("host word {k:#x} has no meaning in the level-1 host")),
                },
                r => return Err(format!("user word kind {r} not filled")),
            };
            let at = base + u.index as usize;
            *w.get_mut(at).ok_or_else(|| format!("push block word {at} past 256 bytes"))? = v;
        }
        Ok(w)
    }

    /// Runs `c` once with `x` and returns what it wrote.
    pub fn dispatch(&self, c: &Compute, x: &Dispatch) -> Result<Ran, String> {
        let mut keep = Keep::default();
        let r = self.dispatch_in(c, x, &mut keep);
        keep.free(self);
        r
    }

    fn dispatch_in(&self, c: &Compute, x: &Dispatch, k: &mut Keep) -> Result<Ran, String> {
        let d = &self.d;
        if x.views.len() >= MEM_BASE as usize || x.samplers.len() > 2048 {
            return Err(format!("{} views, {} samplers: too many", x.views.len(), x.samplers.len()));
        }
        // SAFETY: the window and the past buffer are mapped; the previous dispatch was waited for.
        unsafe {
            std::ptr::write_bytes(self.window.ptr, 0, TITLE_WINDOW as usize);
            std::ptr::write_bytes(self.past.ptr, 0, PAST_BYTES as usize);
            std::ptr::write_volatile(self.past.ptr.add(xuma_vkshader::emit::MATTRACK_WATCH_AT as usize).cast::<u32>(), self.watch.get());
        }
        // The stride table entries the dispatch before this one was given.
        for (off, dwords) in self.tables_given.take() {
            // SAFETY: inside the mapped stride table (checked when they were written).
            unsafe { std::ptr::write_bytes(self.strides.ptr.add(off as usize), 0, dwords * 4) };
        }
        let mut given = vec![];
        for (addr, data) in x.memory {
            if let Some(off) = addr.checked_sub(TABLE_AT) {
                if off % 4 != 0 || off + data.len() as u64 * 4 > STRIDES_BYTES {
                    return Err(format!("stride table bytes {off:#x} + {} dwords outside the table", data.len()));
                }
                // SAFETY: inside the mapped stride table.
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.strides.ptr.add(off as usize).cast::<u32>(), data.len()) };
                given.push((off, data.len()));
                continue;
            }
            if addr % 4 != 0 || addr + data.len() as u64 * 4 > VIEWS_AT {
                return Err(format!("title memory {addr:#x} + {} dwords outside the window below its views ({VIEWS_AT:#x})", data.len()));
            }
            // SAFETY: inside the mapped window.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.window.ptr.add(*addr as usize).cast::<u32>(), data.len()) };
        }
        self.tables_given.set(given);
        // Root views: host-visible buffers of their dwords, by address in the push block.
        let mut root_addr = vec![];
        for &(cl, slot) in &c.tr.roots {
            let Some(data) = x.roots.iter().find(|r| r.0 == (cl, slot)).map(|r| r.1) else {
                // The host's own: the stride table vkback keeps (`draw.rs`), filled below from the views.
                if (cl, u32::from(xuma_vkshader::emit::SLOT_STRIDES)) == ('s', slot) {
                    root_addr.push(self.strides.addr);
                    continue;
                }
                return Err(format!("root view {cl}{slot} not given"));
            };
            let b = k.host_buf(d, data, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER)?;
            root_addr.push(b);
        }
        let push = self.push_block(c, x, &root_addr)?;
        let cb = k.cb(d)?;
        // SAFETY: recording into a fresh command buffer; every object it names lives in `k` until
        // the submission completes.
        unsafe {
            d.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr)?;
        }
        // (heap slot, readback): what to read after the dispatch.
        let mut reads: Vec<Read> = vec![];
        // Buffer views in the title window from `VIEWS_AT` (on 256 bytes).
        let mut next = VIEWS_AT;
        let mut place = |bytes: u64| -> Result<(u64, *mut u8), String> {
            let at = next;
            next = (at + bytes.max(16)).next_multiple_of(256);
            if next > TITLE_WINDOW {
                return Err(format!("buffer views past the title window ({next:#x})"));
            }
            // SAFETY: inside the mapped window.
            Ok((self.window.addr + at, unsafe { self.window.ptr.add(at as usize) }))
        };
        for (i, v) in x.views.iter().enumerate() {
            let i = i as u32;
            k.slots.push(i);
            match *v {
                View::Texture(w, h, t) => {
                    let img = k.image(d, cb, vk::Format::R32G32B32A32_SFLOAT, w, h, 1, 1, false, Some(t))?;
                    self.desc(0, i, &self.img_blob(0, img));
                }
                View::Cube(n, mips, t) => {
                    let img = k.image(d, cb, vk::Format::R32G32B32A32_SFLOAT, n, n, u32::from(mips), 6, true, Some(t))?;
                    self.desc(0, i, &self.img_blob(0, img));
                }
                View::TextureUav(w, h) | View::UintTextureUav(w, h) => {
                    let (fmt, words) = if matches!(v, View::TextureUav(..)) { (vk::Format::R32G32B32A32_SFLOAT, 4) } else { (vk::Format::R32_UINT, 1) };
                    let img = k.image(d, cb, fmt, w, h, 1, 1, false, None)?;
                    self.desc(1, i, &self.img_blob(1, img));
                    let rb = d.buffer_readback(umem::budget::Account::Other("shader test"), u64::from(w * h * words) * 4, vk::BufferUsageFlags::TRANSFER_DST)?;
                    reads.push(Read::Image(k.images.last().unwrap().0, w, h, rb.buf, rb.ptr.cast::<u32>(), (w * h * words) as usize));
                    k.bufs.push(rb);
                }
                View::RawUav(n) | View::HalfUav(n) => {
                    let (bytes, texel, entry) = match *v {
                        // R16G16B16A16_FLOAT (DXGI 10)
                        View::HalfUav(e) => (u64::from(e) * 8, Some(vk::Format::R16G16B16A16_SFLOAT), 8 | crate::fmt::view_kind(10)),
                        _ => (u64::from(n) * 4, None, 1),
                    };
                    // In the window, which is zeroed: read back from there.
                    let (addr, ptr) = place(bytes)?;
                    let ssbo = buf_blob(&self.dbx, &self.dsz, 4, addr, bytes, vk::Format::UNDEFINED);
                    for (bind, at) in [(5, i), (4, i), (4, i + RAW_TWIN), (5, i + RAW_TWIN)] {
                        self.desc(bind, at, &ssbo);
                    }
                    if let Some(f) = texel {
                        self.desc(3, i, &buf_blob(&self.dbx, &self.dsz, 3, addr, bytes, f));
                    }
                    self.stride_entry(i, entry, addr - self.window.addr);
                    reads.push(Read::Buffer(ptr.cast::<u32>(), (bytes / 4) as usize));
                }
                View::Cbv(data) => {
                    let (addr, bytes) = k.host_buf_sized(d, data, vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER)?;
                    let urange = bytes.min(u64::from(d.limits.max_uniform_buffer_range));
                    self.desc(6, i, &buf_blob(&self.dbx, &self.dsz, 6, addr, urange, vk::Format::UNDEFINED));
                    self.desc(4, i + RAW_TWIN, &buf_blob(&self.dbx, &self.dsz, 4, addr, bytes, vk::Format::UNDEFINED));
                }
                View::Buffer { data, stride } => {
                    let bytes = ((data.len() * 4) as u64).next_multiple_of(16).max(16);
                    let (addr, ptr) = place(bytes)?;
                    // SAFETY: inside the mapped window, `bytes` long.
                    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u32>(), data.len()) };
                    let entry = match stride {
                        Stride::Raw => 1,
                        Stride::Structured(s) => s,
                        // R32G32B32A32_FLOAT (DXGI 2)
                        Stride::Typed => 16 | crate::fmt::view_kind(2),
                        Stride::Format(f, b) => b | crate::fmt::view_kind(f),
                    };
                    self.stride_entry(i, entry, addr - self.window.addr);
                    let ssbo = buf_blob(&self.dbx, &self.dsz, 4, addr, bytes, vk::Format::UNDEFINED);
                    self.desc(4, i, &ssbo);
                    self.desc(4, i + RAW_TWIN, &ssbo);
                    let texel = match stride {
                        Stride::Typed => Some(vk::Format::R32G32B32A32_SFLOAT),
                        Stride::Format(f, _) => Some(crate::fmt::dxgi(f, false).ok_or_else(|| format!("DXGI format {f} has no Vulkan format"))?.0),
                        Stride::Raw | Stride::Structured(_) => None,
                    };
                    if let Some(f) = texel {
                        self.desc(2, i, &buf_blob(&self.dbx, &self.dsz, 2, addr, bytes, f));
                    }
                }
            }
        }
        for (i, q) in x.samplers.iter().enumerate() {
            let s = layout::sampler(d, Some(q))?;
            k.samplers.push(s);
            let mut out = Blob::new(self.sampler_size);
            let g = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLER).data(vk::DescriptorDataEXT { p_sampler: &s });
            // SAFETY: a live sampler; `out` is the device's sampler descriptor size.
            unsafe {
                self.dbx.get_descriptor(&g, &mut out);
                std::ptr::copy_nonoverlapping(out.as_ptr(), self.smp.ptr.add(i * self.sampler_size as usize), out.len());
            }
        }
        // SAFETY: as above.
        unsafe {
            // Uploads and clears before the shader reads and writes.
            let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::HOST_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            d.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, c.pipe);
            let infos = [
                vk::DescriptorBufferBindingInfoEXT::default().address(self.res.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                vk::DescriptorBufferBindingInfoEXT::default().address(self.smp.addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
            ];
            self.dbx.cmd_bind_descriptor_buffers(cb, &infos);
            self.dbx.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, c.layout, 0, &[0, 1], &[0, 0]);
            self.dbx.cmd_bind_descriptor_buffer_embedded_samplers(cb, vk::PipelineBindPoint::COMPUTE, c.layout, 2);
            let bytes: Vec<u8> = push.iter().flat_map(|w| w.to_le_bytes()).collect();
            d.dev.cmd_push_constants(cb, c.layout, vk::ShaderStageFlags::ALL, 0, &bytes);
            let [gx, gy, gz] = x.groups;
            d.dev.cmd_dispatch(cb, gx, gy, gz);
            let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::HOST_READ);
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            for r in &reads {
                if let Read::Image(img, w, h, rb, ..) = r {
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                        .image_extent(vk::Extent3D { width: *w, height: *h, depth: 1 });
                    d.dev.cmd_copy_image_to_buffer(cb, *img, vk::ImageLayout::GENERAL, *rb, &[region]);
                }
            }
            let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            d.dev.end_command_buffer(cb).map_err(vkerr)?;
            let fence = d.dev.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vkerr)?;
            k.fence = fence;
            d.submit(&[cb], None, fence).map_err(vkerr)?;
            match d.dev.wait_for_fences(&[fence], true, TIMEOUT_NS) {
                Ok(()) => {}
                Err(vk::Result::TIMEOUT) => {
                    k.leak = true;
                    return Err(format!("dispatch did not complete in {} s (GPU hang?)", TIMEOUT_NS / 1_000_000_000));
                }
                Err(e) => {
                    k.leak = true;
                    return Err(format!("dispatch: {e}"));
                }
            }
        }
        let uavs = reads
            .iter()
            .map(|r| {
                let (p, n) = match *r {
                    Read::Buffer(p, n) | Read::Image(_, _, _, _, p, n) => (p, n),
                };
                // SAFETY: mapped readback memory (kept in `k`) the completed submission wrote.
                unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
            })
            .collect();
        // SAFETY: mapped readback memory.
        let past_window = unsafe { *self.past.ptr.cast::<u32>() };
        let word = |at: u32| unsafe { std::ptr::read_volatile(self.past.ptr.add(at as usize).cast::<u32>()) };
        let (at, bytes) = (xuma_vkshader::emit::MATTRACK_SAMPLED_AT, xuma_vkshader::emit::MATTRACK_SAMPLED_BYTES);
        let mut sampled = vec![];
        for w in 0..bytes / 4 {
            let mut v = word(at + 4 * w);
            while v != 0 {
                sampled.push(w * 32 + v.trailing_zeros());
                v &= v - 1;
            }
        }
        let watch = xuma_vkshader::emit::MATTRACK_WATCH_AT;
        Ok(Ran { uavs, past_window, sampled, watch_hits: word(watch + 4), watch_shader: word(watch + 8) })
    }

    fn img_blob(&self, binding: u32, view: vk::ImageView) -> Blob {
        let info = vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL);
        let mut out = Blob::new(self.dsz[binding as usize]);
        let (ty, data) = if binding == 0 { (vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorDataEXT { p_sampled_image: &info }) } else { (vk::DescriptorType::STORAGE_IMAGE, vk::DescriptorDataEXT { p_storage_image: &info }) };
        // SAFETY: a live view; `out` is the binding's descriptor size.
        unsafe { self.dbx.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(ty).data(data), &mut out) };
        out
    }
}

/// A UAV to read after the dispatch: its mapped words (the buffers are in [`Keep`]).
/// `XUMA_SHTEST_NAN_PRESERVE`: `OpCapability SignedZeroInfNanPreserve` and the execution mode for
/// 32-bit floats (and 16/64 where the module declares Float16/Float64) on every entry point
/// (SPIR-V 1.4+: float controls are core).
fn nan_preserve(w: &mut Vec<u32>) {
    const CAP: u32 = 4466;
    const MODE: u32 = 4461;
    let (mut i, mut last_cap, mut first_mode, mut entries, mut widths) = (5, 5, None, vec![], vec![32u32]);
    while i < w.len() {
        let (n, op) = ((w[i] >> 16) as usize, w[i] & 0xffff);
        if n == 0 {
            return;
        }
        match op {
            17 => {
                last_cap = i + n;
                match w[i + 1] {
                    9 => widths.push(16),
                    10 => widths.push(64),
                    _ => {}
                }
            }
            15 => entries.push(w[i + 2]),
            16 if first_mode.is_none() => first_mode = Some(i),
            _ => {}
        }
        i += n;
    }
    let Some(at) = first_mode else { return };
    let modes: Vec<u32> = entries.iter().flat_map(|&e| widths.iter().flat_map(move |&b| [4 << 16 | 16, e, MODE, b])).collect();
    w.splice(at..at, modes);
    w.splice(last_cap..last_cap, [2 << 16 | 17, CAP]);
}

enum Read {
    Buffer(*const u32, usize),
    /// (image, width, height, readback buffer, its mapped words)
    Image(vk::Image, u32, u32, vk::Buffer, *const u32, usize),
}

/// What one dispatch made, destroyed after it (or leaked if the GPU did not finish with it).
#[derive(Default)]
struct Keep {
    bufs: Vec<Buf>,
    images: Vec<(vk::Image, vk::ImageView, vk::DeviceMemory)>,
    samplers: Vec<vk::Sampler>,
    slots: Vec<u32>,
    cb: Option<vk::CommandBuffer>,
    fence: vk::Fence,
    leak: bool,
}

impl Keep {
    fn cb(&mut self, d: &Dev) -> Result<vk::CommandBuffer, String> {
        // SAFETY: allocation from the device's pool (one user at a time).
        let cb = unsafe { d.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(d.pool).command_buffer_count(1)) }.map_err(vkerr)?[0];
        self.cb = Some(cb);
        Ok(cb)
    }

    /// A host-visible buffer holding `data` (at least 16 bytes); its device address.
    fn host_buf(&mut self, d: &Dev, data: &[u32], usage: vk::BufferUsageFlags) -> Result<u64, String> {
        self.host_buf_sized(d, data, usage).map(|(a, _)| a)
    }

    /// As [`Keep::host_buf`], with the bytes the view covers (the data rounded up to 16 bytes).
    fn host_buf_sized(&mut self, d: &Dev, data: &[u32], usage: vk::BufferUsageFlags) -> Result<(u64, u64), String> {
        let bytes = ((data.len() * 4) as u64).next_multiple_of(16).max(16);
        let b = d.buffer(umem::budget::Account::Other("shader test"), bytes, usage, true)?;
        // SAFETY: mapped, at least `data` long.
        unsafe {
            std::ptr::write_bytes(b.ptr, 0, bytes as usize);
            std::ptr::copy_nonoverlapping(data.as_ptr(), b.ptr.cast::<u32>(), data.len());
        }
        let a = b.addr;
        self.bufs.push(b);
        Ok((a, bytes))
    }

    /// A 2D image (array of `layers`, cube-compatible with `cube`) in the GENERAL layout, filled
    /// from `texels` (D3D12 subresource order) or cleared to zero; its view.
    #[allow(clippy::too_many_arguments)]
    fn image(&mut self, d: &Dev, cb: vk::CommandBuffer, fmt: vk::Format, w: u32, h: u32, mips: u32, layers: u32, cube: bool, texels: Option<&[[f32; 4]]>) -> Result<vk::ImageView, String> {
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | if texels.is_none() { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::empty() };
        // SAFETY: object creation and recording on a live device; the staging buffers stay in
        // `self` until the submission completes.
        unsafe {
            let ci = vk::ImageCreateInfo::default()
                .flags(if cube { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() })
                .image_type(vk::ImageType::TYPE_2D)
                .format(fmt)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(mips)
                .array_layers(layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let img = d.dev.create_image(&ci, None).map_err(vkerr)?;
            let req = d.dev.get_image_memory_requirements(img);
            let mem = match d.alloc(umem::budget::Account::Other("shader test"), req, vk::MemoryPropertyFlags::DEVICE_LOCAL, false) {
                Ok(m) => m,
                Err(e) => {
                    d.dev.destroy_image(img, None);
                    return Err(e);
                }
            };
            d.dev.bind_image_memory(img, mem, 0).map_err(vkerr)?;
            let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(mips).layer_count(layers);
            let view_ty = if cube { vk::ImageViewType::CUBE } else { vk::ImageViewType::TYPE_2D };
            let view = d.dev.create_image_view(&vk::ImageViewCreateInfo::default().image(img).view_type(view_ty).format(fmt).subresource_range(range), None).map_err(vkerr)?;
            self.images.push((img, view, mem));
            let to = |old, new, src, dst| vk::ImageMemoryBarrier::default().old_layout(old).new_layout(new).src_access_mask(src).dst_access_mask(dst).image(img).subresource_range(range);
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to(vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE)]);
            match texels {
                Some(mut t) => {
                    let mut regions = vec![];
                    let mut words: Vec<u32> = vec![];
                    for sub in 0..mips * layers {
                        let (layer, mip) = (sub / mips, sub % mips);
                        let (mw, mh) = ((w >> mip).max(1), (h >> mip).max(1));
                        let n = (mw * mh) as usize;
                        if t.len() < n {
                            return Err(format!("{} texels for a {w}x{h} image of {mips} mips and {layers} layers", t.len()));
                        }
                        let (level, rest) = t.split_at(n);
                        t = rest;
                        regions.push(
                            vk::BufferImageCopy::default()
                                .buffer_offset(words.len() as u64 * 4)
                                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(mip).base_array_layer(layer).layer_count(1))
                                .image_extent(vk::Extent3D { width: mw, height: mh, depth: 1 }),
                        );
                        words.extend(level.iter().flat_map(|p| p.map(f32::to_bits)));
                    }
                    let stage = d.buffer(umem::budget::Account::Other("shader test"), (words.len() * 4) as u64, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
                    std::ptr::copy_nonoverlapping(words.as_ptr(), stage.ptr.cast::<u32>(), words.len());
                    d.dev.cmd_copy_buffer_to_image(cb, stage.buf, img, vk::ImageLayout::GENERAL, &regions);
                    self.bufs.push(stage);
                }
                None => d.dev.cmd_clear_color_image(cb, img, vk::ImageLayout::GENERAL, &vk::ClearColorValue { uint32: [0; 4] }, &[range]),
            }
            Ok(view)
        }
    }

    fn free(self, h: &Host) {
        if self.leak {
            // The GPU may still use them: kept (a hung test leaks; the next dispatch reports the
            // lost device).
            std::mem::forget(self);
            return;
        }
        for &i in &self.slots {
            h.null_slot(i);
            h.stride_entry(i, 0, 0);
        }
        let d = &h.d;
        // SAFETY: the submission that used them completed.
        unsafe {
            if self.fence != vk::Fence::null() {
                d.dev.destroy_fence(self.fence, None);
            }
            if let Some(cb) = self.cb {
                d.dev.free_command_buffers(d.pool, &[cb]);
            }
            for s in self.samplers {
                d.dev.destroy_sampler(s, None);
            }
            for (img, view, mem) in self.images {
                d.dev.destroy_image_view(view, None);
                d.dev.destroy_image(img, None);
                umem::budget::free_memory(&d.dev, mem);
            }
        }
        for b in self.bufs {
            d.free_buf(b);
        }
    }
}
