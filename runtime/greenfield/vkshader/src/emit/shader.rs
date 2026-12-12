//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;
/// The title's memory by address (`TITLE_ADDRESS_BITS`), in this space: `t0` read only, `u0`
/// read and written, `u1` read and written, globally coherent. Each is one root structured buffer of dwords whose
/// base is the title space's GPU address (umem's windows, bias `0x2000_0000_0000` on Windows), a
/// constant of the host shader (dxil-probe's `DXIL_SPV_OPTION_WIDE_ROOT_SPACE`): an access is
/// `rawBufferLoad/Store`, atomics, with the 64-bit title address as its two coordinates (index =
/// low 32 bits, element offset = high bits; a structured buffer so DXIL validates both), one 64-bit add and a `global_load` on the GPU. No
/// view per slice, no waterfall, no directory (lead 2026-12-04, ARCHITECTURE.md section 1).
pub const TITLE_SPACE: u32 = 2;
/// G2 step 3: the space of the structured buffer a lifted query's triangle-position reads go
/// through (`u0` here, never bound: dxil-probe gives it to dxil-spirv as NVAPI's extension
/// slot, which turns the read into SPIR-V's position fetch from the structure the query hit,
/// `OpRayQueryGetIntersectionTriangleVertexPositionsKHR`; vkback `tools/probe.cpp`).
pub const RT_POSITIONS_SPACE: u32 = 7;
/// NVAPI's opcodes for the committed and candidate triangle's object-space positions
/// (nvHLSLExtnsInternal.h, `NV_EXTN_OP_RT_*_TRIANGLE_OBJECT_POSITIONS`).
const NV_COMMITTED_TRIANGLE_POSITIONS: u32 = 98;
const NV_CANDIDATE_TRIANGLE_POSITIONS: u32 = 97;
/// Byte offset of `src0u` in NVAPI's 256-byte record.
const NV_SRC0U: u32 = 76;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name.
pub const SLOT_STRIDES: u8 = 255;
/// The bits of a [`SLOT_STRIDES`] dword that hold the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << 30) - 1;
/// In a [`SLOT_STRIDES`] dword: a typed buffer view of an integer format
/// (`UINT` or `SINT`), whose 16-bit typed accesses (`_d16`) pass bits.
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;
/// Dwords of the [`SLOT_STRIDES`] buffer's strides: heap indices are
/// clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// Where the [`SLOT_STRIDES`] buffer's second table begins (bytes): two
/// dwords per view heap slot, the title address of the buffer view (or
/// ray-tracing structure) there, low 32 bits first; 0 for anything else.
/// Read by a program that takes the address out of a descriptor it picks
/// at a computed index and walks the memory behind it.
pub const VIEW_ADDRESSES: u32 = SLOT_STRIDES_COUNT * 4;
/// Pass E: where the [`SLOT_STRIDES`] buffer's third table begins (bytes): the keys of the
/// host's top-level table, an open-addressing table of [`TLAS_TABLE_ENTRIES`] entries of two dwords,
/// each the title address of a console top-level structure the host built (low 32 bits first; 0 =
/// empty). A lifted ray query whose structure comes from a heap descriptor reads that descriptor's
/// address from [`VIEW_ADDRESSES`], finds it here (probes from [`tlas_hash`], at most
/// [`TLAS_PROBES`]) and names entry `j` of the heap's acceleration-structure array (set 0 binding 7:
/// one storage buffer of [`TLAS_TABLE_ENTRIES`] host device addresses, entry 0 the empty top level,
/// what a key not found gives). vkback `hwrt.rs` keeps both tables in submission order.
pub const TLAS_KEYS: u32 = VIEW_ADDRESSES + SLOT_STRIDES_COUNT * 8;
/// Entries of the top-level table (a power of two; entry 0 is never a key's).
pub const TLAS_TABLE_ENTRIES: u32 = 1 << 12;
/// Entries a lookup probes from the key's hash before it gives entry 0.
pub const TLAS_PROBES: u32 = 8;
/// Pass B (placed and constant buffers by address, docs/xuma/pass-b.md item 2): where the
/// [`SLOT_STRIDES`] buffer's fourth table begins (bytes): one dword per view-table entry `i`
/// ([`VIEW_ENTRIES`]), the bytes of the buffer view the entry is (0: none or not a buffer). With
/// the entry's stride ([`SLOT_STRIDES`] dword [`VIEWS_AT`] `+ i`) and title address
/// ([`VIEW_ADDRESSES`]) it is all a shader needs to read the view's bytes by address, bounded as
/// the host's descriptor bounds them.
pub const VIEW_SIZES: u32 = TLAS_KEYS + TLAS_TABLE_ENTRIES * 8;
/// Pass B: where the fifth table begins (bytes): [`VIEW_SHAPE_ROWS`] rows of four dwords, row `n`
/// what the shape numbered `n` of views of placed memory (xuma-gpu-vk `descriptor::views`
/// `Shape`: a view's description without its address) says of a buffer view: the byte offset of
/// the view's first element from the record's address (low, high), the view's bytes, and its
/// stride word as [`SLOT_STRIDES`] holds it. All zero for a shape that is no buffer view. Written
/// once per shape, when the title first makes a view of it.
pub const VIEW_SHAPES: u32 = VIEW_SIZES + VIEW_ENTRIES_ROUNDED * 4;
/// Rows of [`VIEW_SHAPES`]: a record names a shape above them only as a view-table entry
/// (xuma-gpu-vk keeps the inline record for shapes below).
pub const VIEW_SHAPE_ROWS: u32 = 1 << 16;
/// [`VIEW_ENTRIES`] rounded up to the store's 32-byte blocks (8 dwords).
const VIEW_ENTRIES_ROUNDED: u32 = (1 << 21) - VIEWS_AT;
/// Views of placed memory (docs/xuma/render-core.md "View lifetime"): where the sixth table begins
/// (bytes): an open-addressing table of [`PLACED_TABLE_ENTRIES`] entries of four dwords, the two
/// words of a placed record after its tag (`w0`, `w1`; `w1` = 0: an empty entry, a placed record's
/// `w1` never is), the heap index of the descriptor the host made for that record, and a spare
/// dword. A lookup probes [`PLACED_PROBES`] entries from [`placed_hash`]; a record not found reads
/// its title slot (null on the host: counted by the host, rule 32). The host writes an entry before
/// the submission that may read it and clears it only after the GPU completed its readers.
pub const PLACED_KEYS: u32 = VIEW_SHAPES + VIEW_SHAPE_ROWS * 16;
/// Entries of the placed table (a power of two).
pub const PLACED_TABLE_ENTRIES: u32 = 1 << 18;
/// Entries a lookup probes from the record's hash.
pub const PLACED_PROBES: u32 = 4;
/// The entries a placed record's lookup probes: the first, and the step to each next one (odd).
/// Scattered, not side by side: neighbours' windows then hardly overlap, so the host can always
/// open a full one by moving occupants (side by side, 24 records found no room with the table a
/// third full, xr61; scattered, none in a simulation at 84 %).
pub const fn placed_hash(w0: u32, w1: u32) -> (u32, u32) {
    let h = w0.wrapping_mul(0x9E37_79B1) ^ w1.wrapping_mul(0x85EB_CA6B);
    (h >> 14, (h & (PLACED_TABLE_ENTRIES - 1)) | 1)
}
/// Bytes of the whole [`SLOT_STRIDES`] buffer.
pub const SLOT_STRIDES_BYTES: u32 = PLACED_KEYS + PLACED_TABLE_ENTRIES * 16;

/// Pass B item 2, the one rule both sides share: whether a buffer view of this DXGI format,
/// structure stride and raw flag is one whose every access a direct shader makes by address (a
/// raw view, R32_TYPELESS read raw, or a structured view): the host keeps no descriptor for it,
/// and the PE side does not send its slots. A typed view (a format the driver converts) keeps
/// its descriptor.
pub const fn buffer_view_by_address(format: u32, stride: u32, raw: bool) -> bool {
    raw || format == 39 || (format == 0 && stride != 0)
}

/// The first entry a lookup of the top-level structure at title address `lo | hi << 32` probes
/// (then `+1`, wrapping, skipping entry 0). The same function on both sides (the translator emits
/// it; vkback `hwrt.rs` inserts with it).
pub const fn tlas_hash(lo: u32, hi: u32) -> u32 {
    let h = (lo >> 8).wrapping_mul(0x9E37_79B1) ^ hi.wrapping_mul(0x85EB_CA6B);
    let s = (h >> 20) & (TLAS_TABLE_ENTRIES - 1);
    if s == 0 { 1 } else { s }
}

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host binds all GPU title memory
/// into one sparse window at device address `bias + title address` (umem's
/// title window), as the console's GPU sees the title's own addresses: one
/// address scheme, no copies and no directory (flatimpl, 2026-11-29).
/// A shader reaches it through [`FLAT_VIEWS`] raw buffer views of that
/// window at view-heap slots `base + k`, `base` the user-data dword of kind
/// [`USER_MEMORY_BASE`]: view `k` begins at title address `k << FLAT_SLICE_BITS`
/// and is [`FLAT_VIEW_BYTES`] long (a slice and some bytes more, so an access
/// of several dwords that begins at a slice's end stays in one view). Slot
/// `base + FLAT_VIEWS` is the null view (reads zeros, drops writes): where an
/// address is at or above `1 << TITLE_ADDRESS_BITS`; such an access is counted
/// in the raw buffer at slot `base + FLAT_PAST` (dword 0 the count, dwords 1
/// and 2 a recent address, low then high; from byte [`FLAT_PAST_TABLE`] on,
/// [`FLAT_PAST_ENTRIES`] entries of four dwords by container id, `id %
/// entries`: count, the id (`emit::translate`'s container id), a recent
/// address), which the host reports per shader (rule 5/32: a 40-bit pointer
/// past the window is a stale or corrupt one). A page nothing is bound to
/// reads zeros through the window (residencyNonResidentStrict, flatva.md).
/// A view, not a 64-bit address: DXIL has no per-lane 64-bit load (a buffer
/// offset is 32 bits), so the slice picks the view; RADV makes a waterfall
/// loop of the picked view, which runs once where a wave's lanes share one
/// slice (a view picked per lane costs nothing while the lanes share it).
/// Title addresses the GPU reaches lie below `1 << TITLE_ADDRESS_BITS`: the
/// one definition of that limit (`xuma-hle` xmem, `xuma-gpu-vk` upload, and
/// umem's title window, checked by vkback's tests, derive from it).
pub const TITLE_ADDRESS_BITS: u32 = 37;
/// See [`TITLE_ADDRESS_BITS`]: title bytes per view (2 GiB: a view's byte
/// offset is a 32-bit number and a view is at most 4 GiB long).
pub const FLAT_SLICE_BITS: u32 = 31;
/// See [`TITLE_ADDRESS_BITS`]: views over title memory (the null view after them).
pub const FLAT_VIEWS: u32 = 1 << (TITLE_ADDRESS_BITS - FLAT_SLICE_BITS);
/// See [`TITLE_ADDRESS_BITS`]: the slot (after `base`) of the past-the-window count.
pub const FLAT_PAST: u32 = FLAT_VIEWS + 1;
/// See [`TITLE_ADDRESS_BITS`]: where the per-shader table of the past-the-window count begins (bytes).
pub const FLAT_PAST_TABLE: u32 = 64;
/// See [`TITLE_ADDRESS_BITS`]: entries of that table (16 bytes each).
pub const FLAT_PAST_ENTRIES: u32 = 1024;
/// Diagnostic `XUMA_PAGE_USAGE=1` (pass A v2): a bitmap of the title's 64 KiB pages read by address
/// (2^21 bits for the 2^37-byte space), from this byte of the past-the-window buffer.
pub const PAGE_USAGE_AT: u32 = FLAT_PAST_TABLE + FLAT_PAST_ENTRIES * 16;
pub const PAGE_USAGE_BYTES: u32 = 1 << (super::shader::TITLE_ADDRESS_BITS - 16 - 3);

/// First root SRV `t<n>` in [`ROOT_CBV_SPACE`] of the hardware ray-tracing
/// acceleration structures (`XUMA_HW_RT=1`, `rayquery.rs`): a console
/// traversal loop lifted to a DXR 1.1 `RayQuery` reads its top-level
/// structure through a root `RaytracingAccelerationStructure` SRV here, which
/// the host binds to the host structure it built for the console one the
/// title's descriptor names. Twelve slots, `t230..=t241`: below our own root
/// views (250 and up), above any title root parameter.
/// (Ported from SandBar-developer/VIctory-SandBar, after
/// Leslie-d-a/VIctory-NVIDIA-HWRT 570a7f7c; original by
/// dakisback2/VIctory-Nvidia-Linux 85b0b11b, which used `t240..=t251`.)
pub const SLOT_TLAS_BASE: u8 = 230;
/// Last root SRV slot of [`SLOT_TLAS_BASE`]'s range.
pub const SLOT_TLAS_MAX: u8 = 241;

/// Bytes of the last-writer table after the two page bitmaps (one dword per 64 KiB page; vkback
/// `PAGE_WRITER_BYTES`).
pub const PAGE_WRITER_BYTES: u32 = 4 << (TITLE_ADDRESS_BITS - 16);
/// Material tracker level 3 (`XUMA_MATTRACK_SPV`, docs/xuma/material-tracker.md section 8), in the
/// past-the-window buffer after the last-writer table: a watch header of four dwords (the host heap
/// index watched, `u32::MAX` for none; hits; the last hitting shader's container id; unused), then
/// one bit per host heap index below the raw twins that a texel read used (vkback `flatviews.rs`
/// `SAMPLED_WATCH_AT`, `SAMPLED_AT`, `SAMPLED_BYTES`, checked by its tests). **The interface any
/// lowering keeps** (the DXIL path here, a direct SPIR-V lowering later): every texel read
/// (sample, gather, load; not a size or level-of-detail query) through a descriptor taken from the
/// heap marks the host index the descriptor was read at, under the reading lanes' guard, with at
/// most one atomic per distinct index per wave.
pub const MATTRACK_WATCH_AT: u32 = PAGE_USAGE_AT + 2 * PAGE_USAGE_BYTES + PAGE_WRITER_BYTES;
pub const MATTRACK_SAMPLED_AT: u32 = MATTRACK_WATCH_AT + 16;
pub const MATTRACK_SAMPLED_BYTES: u32 = super::lower::VKBACK_RAW_VIEWS / 8;
/// XUMA_RT_PARITY (G2, `rt_parity.rs`): after the material tracker's bits, a table of
/// [`RT_PARITY_ENTRIES`] entries of [`RT_PARITY_WORDS`] dwords, one per (program, lifted loop)
/// ([`rt_parity_entry`]; the entry's first two words name them, the host skips one that names
/// another): the parity counts the host reports (vkback `flatviews.rs`).
pub const RT_PARITY_AT: u32 = MATTRACK_SAMPLED_AT + MATTRACK_SAMPLED_BYTES;
pub const RT_PARITY_ENTRIES: u32 = 4096;
pub const RT_PARITY_WORDS: u32 = 23;
/// The entry of loop `query` of the program with container id `id`.
pub const fn rt_parity_entry(id: u32, query: u32) -> u32 {
    (id.wrapping_mul(0x9E37_79B1) ^ query.wrapping_mul(0x85EB_CA6B)) % RT_PARITY_ENTRIES
}
/// Words of an [`RT_PARITY_AT`] entry (lowering `rt_parity.rs`; vkback `flatviews.rs` reads them).
pub mod rt_parity_word {
    /// The program's container id and the loop's query index (plain stores).
    pub const ID: u32 = 0;
    pub const QUERY: u32 = 1;
    /// Lanes compared at the exit.
    pub const LANES: u32 = 2;
    /// Hit in one, miss in the other (functional).
    pub const STATUS: u32 = 3;
    /// Both hit: ray T differs (bits).
    pub const T_BITS: u32 = 4;
    /// Both hit: barycentrics differ (bits).
    pub const BARY_BITS: u32 = 5;
    /// Both hit: front face differs (functional).
    pub const FRONT_FACE: u32 = 6;
    /// Attribute loads compared, and those whose words differ with T different (functional) or
    /// T equal (a tie between equidistant hits, legitimate).
    pub const ATTR_LOADS: u32 = 7;
    pub const ATTR_DIFF: u32 = 8;
    pub const ATTR_TIE: u32 = 9;
    /// The walk's iteration-overflow flag set (the console's walk stopped early).
    pub const OVERFLOW: u32 = 10;
    /// The host had no structure for the title's (heap entry 0).
    pub const NO_STRUCTURE: u32 = 11;
    /// Live-outs compared, and a sample of the last functional divergence's lane values.
    pub const VALUES: u32 = 12;
    pub const SAMPLE_SW: u32 = 13;
    pub const SAMPLE_HW: u32 = 14;
    /// The callback's accumulators: compared, and those that differ (functional).
    pub const ACC_VALUES: u32 = 15;
    pub const ACC_DIFF: u32 = 16;
    /// Triangle vertex words compared (G2 step 3), and those that differ: the walk's words are
    /// the console node's, quantised where its header says so, so a difference is evidence to
    /// read with the header, not a divergence by itself.
    pub const VERTEX_WORDS: u32 = 17;
    pub const VERTEX_DIFF: u32 = 18;
    /// Spill register live-outs (G2 exception, lead 2026-12-08: the walk's spilled stack state is
    /// not reproduced, the register keeps its value from before the walk): lanes compared, and
    /// those where the walk left something else (by design, not a functional divergence).
    pub const SPILL_VALUES: u32 = 19;
    pub const SPILL_DIFF: u32 = 20;
    /// The consequences: lanes that run an observable instruction (a memory access, a branch,
    /// an EXEC write, a traversal) reading a value the spill exception would change (a taint
    /// carried from those lanes through every data dependency, `Lower::taint_inst`), and the
    /// last such instruction's offset.
    pub const SPILL_OBS: u32 = 21;
    pub const SPILL_SITE: u32 = 22;
}

/// `XUMA_RT_SPILL_EXCEPTION=1` (G2, experimental, lead 2026-12-08, off by default): a walk's
/// spill register (a VGPR it writes with `v_writelane`) is given its value from before the walk
/// in every lane instead of being proven unobserved (`rayquery::spill_entry`). Not C10-conformant
/// until measured: XUMA_RT_PARITY counts the lanes where the walk left something else and where
/// those lanes reach an observable use; a functional or graphical divergence refuses it.
pub fn rt_spill_exception() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_RT_SPILL_EXCEPTION").is_ok_and(|v| v == "1"))
}

/// G2's lift mode (lead 2026-12-08, CONTRACTS.md C10): `XUMA_RT_LIFT=proven` lifts a walk only
/// when every value it substitutes is proven unobservable (the formal validation mode); by
/// default (`pragmatic`) a proof that does not succeed no longer refuses the walk: the
/// substitution is lifted as heuristic, recorded with its reason (`Query::heuristic`), and
/// XUMA_RT_PARITY measures its observable consequences in the game.
pub fn rt_lift_proven() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_RT_LIFT").is_ok_and(|v| v == "proven"))
}

/// `XUMA_RT_PARITY=1`: the lifted loops keep their walks and are compared with their queries.
pub fn rt_parity() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_RT_PARITY").is_ok_and(|v| v == "1"))
}

/// `XUMA_MATTRACK_SPV`: 0 (off, unset), 1 (texel reads mark their heap slot), 2 (and the watched
/// slot counts its hits). In the translation fingerprint (`translation_fingerprint`).
pub fn mattrack_spv() -> u8 {
    #[cfg(test)]
    if let Some(level) = MATTRACK_HERE.get() {
        return level;
    }
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("XUMA_MATTRACK_SPV").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Whether texel reads mark the host heap index their descriptor was read at
/// ([`MATTRACK_SAMPLED_AT`]): the material tracker's level 3, and pass B's direct descriptors,
/// where the mark is the use bit of a view-table entry (no slot write tells the host which
/// textures a frame uses any more; the budget's "in use" is measured on the GPU: lead,
/// 2026-12-07). The level: 0 none, 1 marks, 2 marks and the watch ([`mattrack_spv`]).
pub fn use_marks() -> u8 {
    if render_core() {
        0
    } else {
        mattrack_spv().max(u8::from(direct_desc()))
    }
}

/// Match the runtime's renderer selection. The render core has no reader of the use bitmap.
fn render_core() -> bool {
    #[cfg(test)]
    if let Some(on) = RENDER_CORE_HERE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XUMA_RENDER").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    pub(crate) static RENDER_CORE_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// [`mattrack_spv`] for a test's thread alone (as [`VIEW_LIMIT_HERE`]).
    pub(crate) static MATTRACK_HERE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Whether translations mark the pages they read by address (`XUMA_PAGE_USAGE=1`; part of the
/// translation cache key, xuma-gpu-vk shader_cache.rs).
pub fn page_usage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env_var("XUMA_PAGE_USAGE").is_ok_and(|v| v == "1"))
}
/// See [`TITLE_ADDRESS_BITS`]: bytes of each view (the last one ends with the window).
pub const FLAT_VIEW_BYTES: u64 = (1 << FLAT_SLICE_BITS) + (1 << 16);
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the first view over title memory ([`TITLE_ADDRESS_BITS`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address in the root view of root parameter `slot`;
/// [`USER_ROOT_ADDRESS`] + 1: its bits from 32 up. Programs with a spilled
/// user-data table (the ray-tracing structure builder's) reach what their
/// root views name as title memory by address ([`TITLE_ADDRESS_BITS`]): their
/// byte offsets are signed 40-bit address arithmetic (an offset may reach below
/// the address), which a root descriptor's unsigned 32-bit offset cannot carry.
/// (Was: the D3D12 path's host copy of a root view could end inside it.)
pub const USER_ROOT_ADDRESS: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host sets at a dispatch
/// counted in threads (the console's `DispatchX`): how many of the threads
/// numbered along X run (0: all of every group). The metadata's `dword` is
/// the group's width. Asked for by the structure builder's programs
/// ([`crate::spill::is_spilled`]).
pub const USER_DISPATCH_THREADS_X: u32 = 0x106;

/// `RootType::Other` code of a user-data dword the host computes: the low 32 bits of the title
/// address that the host subtracted from every descriptor-table user word (the shader-visible
/// view heap's start); [`USER_HEAP_BASE`] + 1: its bits from 32 up. With it a shader turns a
/// table word back into the title address of the slot, and reads the slot's record there as the
/// console reads its descriptor (pass B, [`direct_desc`]).
pub const USER_HEAP_BASE: u32 = 0x107;

/// Pass B: where the host keeps the descriptor of view-table entry `i` (xuma-gpu-vk
/// `descriptor::views`): heap index `VIEWS_AT + i`, above the title's heap slots (vkback
/// `heap_slots` 1,245,184) and below the raw twins (`RAW_VIEWS`, 2^21). The host writes it once per
/// entry, through the virtual slot at [`VIRT_SLOTS`] `+ 32 i`, not per heap slot write.
pub const VIEWS_AT: u32 = 0x14_0000;
/// Pass B: entries that fit between [`VIEWS_AT`] and the raw twins, less the heap's null run
/// ([`NULL_RUN`]) and the last index below them: that one is the host heap's null slot
/// (`set_view_heap_limit`: an index past the heap reads it). No entry may write either.
pub const VIEW_ENTRIES: u32 = (1 << 21) - VIEWS_AT - 1 - NULL_RUN - INLINE_VIEWS;
/// The new render core's inline arena (constant and placed views made once per content, found
/// through the placed table): the heap indices `[VIEWS_AT + VIEW_ENTRIES, +INLINE_VIEWS)`, above
/// the entries. Part of the entries' range before: an entry index there named an inline view.
pub const INLINE_VIEWS: u32 = 1 << 18;
/// Pass B: the address range of the virtual slots (one per view-table entry, 32 bytes apart); no
/// title memory (above the 47-bit user space).
pub const VIRT_SLOTS: u64 = 0x7e00_0000_0000;
/// The record tag (xuma-gpu-vk `descriptor::VIEW_TAG`, "vVIE").
pub const VIEW_TAG_WORD: u32 = u32::from_le_bytes(*b"vVIE");

/// Pass B, direct descriptors (`XUMA_DIRECT_DESC=1`, off by default; in the translation cache key, xuma-gpu-vk
/// shader_cache.rs): shaders read the heap slot's record from title memory and decode it
/// (docs/xuma/pass-b.md).
pub fn direct_desc() -> bool {
    #[cfg(test)]
    if let Some(on) = DIRECT_DESC_HERE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env_var("XUMA_DIRECT_DESC").is_ok_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`direct_desc`] for a test's thread alone (as [`RAW_VIEWS_HERE`]).
    pub(crate) static DIRECT_DESC_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    /// ForceEarlyDepthStencil: HLSL's `[earlydepthstencil]` (no `SFI0` bit).
    pub const EARLY_DEPTH_STENCIL: u64 = 1 << 3;
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    /// Unordered views in a vertex, geometry or mesh program.
    pub const UAVS_EVERY_STAGE: u64 = 1 << 16;
    pub const ROVS: u64 = 1 << 18;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    pub const INT64: u64 = 1 << 20;
    /// DXR 1.1 inline ray tracing (`RayQuery`), `ShaderFlags` bit 25 (`SFI0` `0x10_0000`).
    pub const RAYTRACING_TIER_1_1: u64 = 1 << 25;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

/// DXIL `dx.op.rayQuery_*` opcodes (SM 6.5/6.6, DXR 1.1).
/// (Ported from Leslie-d-a/VIctory-NVIDIA-HWRT 570a7f7c; original by dakisback2 85b0b11b.)
#[allow(dead_code)]
pub(crate) mod rq_op {
    pub const ALLOCATE: u32 = 178;
    pub const TRACE_INLINE: u32 = 179;
    pub const PROCEED: u32 = 180;
    pub const ABORT: u32 = 181;
    pub const COMMIT_NON_OPAQUE_TRIANGLE: u32 = 182;
    pub const COMMITTED_STATUS: u32 = 184;
    pub const CANDIDATE_TYPE: u32 = 185;
    pub const CANDIDATE_OBJ_TO_WORLD_3X4: u32 = 186;
    pub const COMMITTED_OBJ_TO_WORLD_3X4: u32 = 187;
    pub const CANDIDATE_WORLD_TO_OBJ_3X4: u32 = 188;
    pub const COMMITTED_WORLD_TO_OBJ_3X4: u32 = 189;
    pub const CANDIDATE_TRIANGLE_FRONT_FACE: u32 = 191;
    pub const COMMITTED_TRIANGLE_FRONT_FACE: u32 = 192;
    pub const CANDIDATE_TRIANGLE_BARYCENTRICS: u32 = 193;
    pub const COMMITTED_TRIANGLE_BARYCENTRICS: u32 = 194;
    pub const RAY_FLAGS: u32 = 195;
    pub const WORLD_RAY_ORIGIN: u32 = 196;
    pub const WORLD_RAY_DIR: u32 = 197;
    pub const RAY_T_MIN: u32 = 198;
    pub const CANDIDATE_TRIANGLE_RAY_T: u32 = 199;
    pub const COMMITTED_RAY_T: u32 = 200;
    pub const CANDIDATE_INSTANCE_INDEX: u32 = 201;
    pub const CANDIDATE_INSTANCE_ID: u32 = 202;
    pub const CANDIDATE_GEOMETRY_INDEX: u32 = 203;
    pub const CANDIDATE_PRIMITIVE_INDEX: u32 = 204;
    pub const CANDIDATE_OBJECT_RAY_ORIGIN: u32 = 205;
    pub const CANDIDATE_OBJECT_RAY_DIR: u32 = 206;
    pub const COMMITTED_INSTANCE_INDEX: u32 = 207;
    pub const COMMITTED_INSTANCE_ID: u32 = 208;
    pub const COMMITTED_GEOMETRY_INDEX: u32 = 209;
    pub const COMMITTED_PRIMITIVE_INDEX: u32 = 210;
    pub const COMMITTED_OBJECT_RAY_ORIGIN: u32 = 211;
    pub const COMMITTED_OBJECT_RAY_DIR: u32 = 212;
    pub const CANDIDATE_INSTANCE_CONTRIBUTION: u32 = 214;
    pub const COMMITTED_INSTANCE_CONTRIBUTION: u32 = 215;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a complex workload's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The slots right below the null slot ([`set_view_heap_limit`]) that the host keeps null too,
/// so that `NULL_RUN + 1` slots end its view heap: a view index made from a table's slot clamped
/// once to the run's first (`lower.rs` `table_index`), plus the descriptor's place in the table
/// (less than this), lands at or below the null slot without a clamp per descriptor. The host
/// writes nothing there: vkback `VIEW_ENTRIES` ends before the run.
pub const NULL_RUN: u32 = 4096;

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    #[cfg(test)]
    if let Some(null_slot) = VIEW_LIMIT_HERE.get() {
        return null_slot;
    }
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// [`VIEW_LIMIT`] for a test's thread alone (as [`RAW_VIEWS_HERE`]).
    pub(crate) static VIEW_LIMIT_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Where the host's raw twins of its buffer views start in its view heaps (0: there are none).
///
/// A buffer a shader picks from the heap by an index it computes is read as raw bytes whatever
/// view the title has there, and the index comes from data: a record of a mesh long gone, a list
/// entry nothing wrote. On AMD a raw load through a view that is not raw (typed, structured, a
/// constant buffer's) has no end: it reads whatever lies there, up to 4 GiB on, and loses the
/// device where nothing does; and a texture's descriptor read as a buffer's is a wild address.
/// So the host keeps, for slot `i`, a raw view of the same bytes at this place + `i` (a constant
/// buffer view of a constant buffer in a title slot, a null raw view of everything else), and
/// shaders translated while this is set read picked buffers there, and tables' buffers that they
/// read as raw bytes.
/// A power of two above every slot index.
static RAW_VIEWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    /// For a test's thread alone.
    pub(crate) static RAW_VIEWS_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// See [`RAW_VIEWS`].
pub fn set_raw_views(first: u32) {
    debug_assert!(first == 0 || first.is_power_of_two());
    RAW_VIEWS.store(first, std::sync::atomic::Ordering::Relaxed);
}

/// See [`RAW_VIEWS`]: where shaders translated now read the buffers they pick (0: in place).
pub fn raw_views() -> u32 {
    #[cfg(test)]
    if let Some(first) = RAW_VIEWS_HERE.get() {
        return first;
    }
    RAW_VIEWS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    /// The title-space roots ([`TITLE_SPACE`]): `t0`, `u0`, `u1` (coherent), once made.
    pub title: [Option<V>; 3],
    /// The high bits of each title-space byte offset made (`Lower::memory`, `Lower::title_plus`):
    /// an access through a title root takes them as its second coordinate ([`Self::op`]).
    pub hi_of: std::collections::HashMap<V, V>,
    /// Title-space accesses whose byte offset had no high bits known: a lowering bug; the
    /// translation fails rather than reach a wrong address (`Lower`).
    pub title_unknown_hi: u32,
    /// Root `RaytracingAccelerationStructure` SRVs ([`SLOT_TLAS_BASE`]), likewise.
    pub root_tlas: Vec<(u8, V)>,
    /// The triangle-position reads' structured buffer ([`RT_POSITIONS_SPACE`]), once made.
    pub positions: Option<V>,
    pub flags: u64,
    /// Heap handles made with a non-uniform index.
    pub nonuniform_handles: u32,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    /// Of those, the program's own (the first ones; the translation's follow): the bound of the
    /// program's LDS accesses (`Lower::ds`).
    pub title_lds_dwords: u32,
    lds: Option<V>,
    main: V,
    pub entry: usize,
}

impl Shader {
    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            title: [None; 3],
            positions: None,
            hi_of: std::collections::HashMap::new(),
            title_unknown_hi: 0,
            root_tlas: Vec::new(),
            flags: 0,
            nonuniform_handles: 0,
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            title_lds_dwords: 0,
            lds: None,
            main,
            entry,
        }
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        // A raw access through a title-space root: its second coordinate is the address's high bits
        // (index = low 32 bits, element offset = high bits; dxil-probe's wide root space).
        let mut patched;
        let args = match (opcode, args.first()) {
            (139 | 140 | 78 | 79, Some(h)) if self.title.contains(&Some(*h)) => {
                let (lo, hi) = match opcode {
                    78 => (2, 3),
                    _ => (1, 2),
                };
                patched = args.to_vec();
                match self.hi_of.get(&args[lo]) {
                    Some(&x) => patched[hi] = x,
                    None => self.title_unknown_hi += 1,
                }
                &patched[..]
            }
            _ => args,
        };
        let mut params = vec![self.t.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let f = self
            .m
            .function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(block, f, all)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of a root `RaytracingAccelerationStructure` SRV at `t<slot>`
    /// in [`ROOT_CBV_SPACE`], made in the entry block.
    pub fn root_tlas_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_tlas.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        // DXIL ResourceKind::RTAccelerationStructure = 16, props1 = 0.
        let h = self.annotate(block, h, 16, 0);
        self.root_tlas.push((slot, h));
        h
    }

    /// The triangle-position reads' handle ([`RT_POSITIONS_SPACE`]), made in the entry block: a
    /// structured buffer of 256-byte records with a counter (NVAPI's extension slot).
    fn positions_handle(&mut self) -> V {
        if let Some(h) = self.positions {
            return h;
        }
        let r = self.m.i32(0);
        let bind = [r, r, self.m.i32(RT_POSITIONS_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(block, "createHandleFromBinding", Attr::ReadNone, self.t.handle, 217, &[bind, r, f]);
        // Structured buffer (12), UAV, with a counter; 256-byte records.
        let h = self.annotate(block, h, 12 | 0x1000 | 0x8000, 256);
        self.positions = Some(h);
        h
    }

    /// The committed (or candidate) triangle's three object-space vertices of query `rq`, as nine
    /// `i32` words (vertex 0 x, y, z, then vertices 1 and 2), in the structure's index order:
    /// NVAPI's `NvRt{Committed,Candidate}TriangleObjectPositions` sequence (a counter for the
    /// record, the opcode and the query's ray-flags read stored into it, nine counters for the
    /// results), which dxil-spirv turns into the position fetch ([`RT_POSITIONS_SPACE`]).
    pub fn ray_query_triangle_positions(&mut self, block: usize, rq: V, candidate: bool) -> [V; 9] {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let h = self.positions_handle();
        let (i32t, void) = (self.t.i32, self.t.void);
        let one = self.m.i8(1);
        let index = self.op(block, "bufferUpdateCounter", Attr::NoUnwind, i32t, 70, &[h, one]);
        let (iu, mask, align) = (self.m.undef(i32t), self.m.i8(1), self.m.i32(4));
        let opcode = self.m.i32(if candidate { NV_CANDIDATE_TRIANGLE_POSITIONS } else { NV_COMMITTED_TRIANGLE_POSITIONS });
        let at0 = self.m.i32(0);
        self.op(block, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[h, index, at0, opcode, iu, iu, iu, mask, align]);
        let flags_read = self.ray_query_state_i32(block, rq, rq_op::RAY_FLAGS);
        let at_src0 = self.m.i32(NV_SRC0U);
        self.op(block, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[h, index, at_src0, flags_read, iu, iu, iu, mask, align]);
        std::array::from_fn(|_| self.op(block, "bufferUpdateCounter", Attr::NoUnwind, i32t, 70, &[h, one]))
    }

    /// Allocates a DXR 1.1 `RayQuery` handle (`dx.op.allocateRayQuery`).
    pub fn allocate_ray_query(&mut self, block: usize, const_ray_flags: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f = self.m.i32(const_ray_flags);
        let i32t = self.t.i32;
        self.op(block, "allocateRayQuery", Attr::NoUnwind, i32t, rq_op::ALLOCATE, &[f])
    }

    /// Starts an inline ray traversal (`dx.op.rayQuery_TraceRayInline`).
    #[allow(clippy::too_many_arguments)]
    pub fn ray_query_trace_inline(
        &mut self,
        block: usize,
        rq: V,
        tlas: V,
        ray_flags: V,
        instance_mask: V,
        origin: [V; 3],
        tmin: V,
        dir: [V; 3],
        tmax: V,
    ) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            rq_op::TRACE_INLINE,
            &[
                rq,
                tlas,
                ray_flags,
                instance_mask,
                origin[0],
                origin[1],
                origin[2],
                tmin,
                dir[0],
                dir[1],
                dir[2],
                tmax,
            ],
        );
    }

    /// Advances an inline ray query (`dx.op.rayQuery_Proceed.i1`); returns `i1`.
    pub fn ray_query_proceed(&mut self, block: usize, rq: V) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let i1t = self.t.i1;
        self.op(block, "rayQuery_Proceed.i1", Attr::NoUnwind, i1t, rq_op::PROCEED, &[rq])
    }

    /// Aborts traversal (`dx.op.rayQuery_Abort`).
    pub fn ray_query_abort(&mut self, block: usize, rq: V) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(block, "rayQuery_Abort", Attr::NoUnwind, void, rq_op::ABORT, &[rq]);
    }

    /// Commits the current non-opaque triangle candidate (`dx.op.rayQuery_CommitNonOpaqueTriangleHit`).
    pub fn ray_query_commit_non_opaque(&mut self, block: usize, rq: V) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            void,
            rq_op::COMMIT_NON_OPAQUE_TRIANGLE,
            &[rq],
        );
    }

    /// Scalar `i32` state getter (`dx.op.rayQuery_StateScalar.i32`).
    pub fn ray_query_state_i32(&mut self, block: usize, rq: V, opcode: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let i32t = self.t.i32;
        self.op(block, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, opcode, &[rq])
    }

    /// Scalar `i1` state getter (`dx.op.rayQuery_StateScalar.i1`).
    pub fn ray_query_state_i1(&mut self, block: usize, rq: V, opcode: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let i1t = self.t.i1;
        self.op(block, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1t, opcode, &[rq])
    }

    /// Scalar `f32` state getter (`dx.op.rayQuery_StateScalar.f32`).
    pub fn ray_query_state_f32(&mut self, block: usize, rq: V, opcode: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.t.f32;
        self.op(block, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, opcode, &[rq])
    }

    /// Vector `f32` component state getter (`dx.op.rayQuery_StateVector.f32`).
    pub fn ray_query_state_vec_f32(&mut self, block: usize, rq: V, opcode: u32, comp: u8) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.t.f32;
        let c = self.m.i8(comp);
        self.op(block, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, opcode, &[rq, c])
    }

    /// Matrix `f32` (3x4) element state getter (`dx.op.rayQuery_StateMatrix.f32`).
    pub fn ray_query_state_matrix_f32(
        &mut self,
        block: usize,
        rq: V,
        opcode: u32,
        row: u8,
        col: u8,
    ) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.t.f32;
        let r = self.m.i32(u32::from(row));
        let c = self.m.i8(col);
        self.op(block, "rayQuery_StateMatrix.f32", Attr::ReadOnly, f32t, opcode, &[rq, r, c])
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of title-space root `which` ([`TITLE_SPACE`]): 0 read only (`t0`), 1 read and
    /// written (`u0`), 2 read and written, globally coherent (`u1`). Made in the entry block.
    pub fn title_handle(&mut self, which: usize) -> V {
        if let Some(h) = self.title[which] {
            return h;
        }
        // Structured buffers of dwords (shape 12, stride 4): index and element offset are both
        // coordinates, which carry the address's low and high bits.
        let (reg, class, props): (u32, u8, u32) = match which {
            0 => (0, 0, 12),
            1 => (0, 1, 12 | 0x1000),
            _ => (1, 1, 12 | 0x1000 | 0x4000),
        };
        let r = self.m.i32(reg);
        let bind = [r, r, self.m.i32(TITLE_SPACE), self.m.i8(class)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(block, "createHandleFromBinding", Attr::ReadNone, self.t.handle, 217, &[bind, r, f]);
        let h = self.annotate(block, h, props, 4);
        self.flags |= flags::RAW_BUFFERS;
        self.title[which] = Some(h);
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        self.annotate(block, h, 14 | cmp, 0)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        self.heap_handle_at(block, index, sampler, nonuniform, props, false)
    }

    /// [`Shader::heap_handle`]; `bounded`: the index is inside the host's heap already
    /// ([`raw_views`]).
    pub fn heap_handle_at(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
        bounded: bool,
    ) -> V {
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        // (the raw twins of buffer views lie past it: such an index comes bounded)
        let limit = if bounded { 0 } else { view_heap_limit() };
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler && limit != 0 {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, null]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        self.nonuniform_handles += u32::from(nonuniform);
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        self.annotate(block, h, props.0, props.1)
    }

    /// The finished container.
    pub fn finish(mut self) -> Vec<u8> {
        if self.pixel {
            // Reading a per-vertex value with attributeAtVertex needs a
            // constant input, even when the source declaration was smooth.
            // D3D requires all components packed into the same register to
            // share a mode, including the ones the shader never reads.
            for index in 0..self.inputs.len() {
                let unused = &self.inputs[index];
                if unused.kind != 0 || unused.usage != 0 || unused.row.is_none() {
                    continue;
                }
                let mut modes = self.inputs.iter()
                    .filter(|e| e.row == unused.row && e.usage != 0)
                    .map(|e| e.interp);
                if let Some(mode) = modes.next()
                    && (mode == 1 || unused.comp == 9)
                    && modes.all(|other| other == mode)
                {
                    self.inputs[index].interp = mode;
                }
            }
        }
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses).
        // `XUMA_LOWER` FINITE: the legacy products' zero tests the whole module proves
        // unnecessary (`bitcode::finite`), before the clean-up drops what they read.
        let proved = self.m.prove_legacy();
        super::bitcode::finite::LAST.set(proved);
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        if passes != 0 {
            self.m.optimise(passes);
            let used = self.m.usage();
            for (flag, used) in [
                (flags::ROVS, used.rovs),
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
                (flags::RAYTRACING_TIER_1_1, used.raytracing_tier_1_1),
            ] {
                if !used {
                    self.flags &= !flag;
                }
            }
        }
        // Unordered views outside pixel and compute programs (memory by
        // address), as DXC counts them: ranges declared below, not views
        // picked from the heap.
        let compute = self.threads.is_some() && self.mesh.is_none() && self.geometry.is_none();
        if (!self.root_uavs.is_empty() || self.title[1].is_some() || self.title[2].is_some()) && !self.pixel && !compute {
            self.flags |= flags::UAVS_EVERY_STAGE;
        }
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_tlas.is_empty()
            || !self.root_uavs.is_empty()
            || self.title.iter().any(Option::is_some)
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            let mut list = Vec::new();
            if !self.root_srvs.is_empty() || self.title[0].is_some() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                if self.title[0].is_some() {
                    // A structured buffer of dwords (shape 12, element stride 4): its two
                    // coordinates carry the 64-bit title address ([`TITLE_SPACE`]).
                    let tty = self.m.named_struct("struct.StructuredBuffer<uint>", vec![self.t.i32]);
                    let tp = self.m.ptr(tty);
                    let tu = self.m.undef(tp);
                    let tags = vec![Some(i32c(&mut self, 1)), Some(i32c(&mut self, 4))];
                    let tags = self.m.md_node(tags);
                    let ops = vec![
                        Some(i32c(&mut self, list.len() as u32)),
                        Some(self.m.md_value(tu)),
                        Some(empty),
                        Some(i32c(&mut self, TITLE_SPACE)),
                        Some(i32c(&mut self, 0)),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 12)),
                        Some(i32c(&mut self, 0)),
                        Some(tags),
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding { kind: 5, space: TITLE_SPACE, register: 0, dxil_kind: 12 });
                }
            }
            if !self.root_tlas.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RaytracingAccelerationStructure", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                // Extra tag 0 (ElementType) = 4 (I32), as DXC writes it.
                let e0 = Some(i32c(&mut self, 0));
                let e4 = Some(i32c(&mut self, 4));
                let elem_ty = self.m.md_node(vec![e0, e4]);
                for (slot, _) in self.root_tlas.clone() {
                    let id = list.len() as u32;
                    let ops = vec![
                        Some(i32c(&mut self, id)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 16)),
                        Some(i32c(&mut self, 0)),
                        Some(elem_ty),
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 16,
                    });
                }
            }
            if !list.is_empty() {
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() || self.title[1].is_some() || self.title[2].is_some() || self.positions.is_some() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                for (reg, coherent) in [(0u32, false), (1, true)] {
                    if self.title[1 + reg as usize].is_none() {
                        continue;
                    }
                    let tty = self.m.named_struct("struct.RWStructuredBuffer<uint>", vec![self.t.i32]);
                    let tp = self.m.ptr(tty);
                    let tu = self.m.undef(tp);
                    let tags = vec![Some(i32c(&mut self, 1)), Some(i32c(&mut self, 4))];
                    let tags = self.m.md_node(tags);
                    let gc = self.m.bool(coherent);
                    let gc = self.m.md_value(gc);
                    let ops = vec![
                        Some(i32c(&mut self, list.len() as u32)),
                        Some(self.m.md_value(tu)),
                        Some(empty),
                        Some(i32c(&mut self, TITLE_SPACE)),
                        Some(i32c(&mut self, reg)),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 12)),
                        Some(gc),
                        Some(no),
                        Some(no),
                        Some(tags),
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding { kind: 8, space: TITLE_SPACE, register: reg, dxil_kind: 12 });
                }
                // The triangle-position reads' records (G2 step 3): structured, 256 bytes, with a
                // counter (PSV kind 9).
                if self.positions.is_some() {
                    let fields = vec![self.t.i32; 64];
                    let pty = self.m.named_struct("struct.RWStructuredBuffer<NvShaderExtnStruct>", fields);
                    let pp = self.m.ptr(pty);
                    let pu = self.m.undef(pp);
                    let tags = vec![Some(i32c(&mut self, 1)), Some(i32c(&mut self, 256))];
                    let tags = self.m.md_node(tags);
                    let yes = self.m.bool(true);
                    let yes = self.m.md_value(yes);
                    let ops = vec![
                        Some(i32c(&mut self, list.len() as u32)),
                        Some(self.m.md_value(pu)),
                        Some(empty),
                        Some(i32c(&mut self, RT_POSITIONS_SPACE)),
                        Some(i32c(&mut self, 0)),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 12)),
                        Some(no),
                        Some(yes),
                        Some(no),
                        Some(tags),
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding { kind: 9, space: RT_POSITIONS_SPACE, register: 0, dxil_kind: 12 });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            // (Every UAV kind with the UAVs, in the module's order: typed 6, raw 7, structured 8,
            // structured with a counter 9.)
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                6..=9 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        if self.pixel {
            container::same_mode_per_row(&mut self.inputs, true);
        } else {
            container::same_mode_per_row(&mut self.outputs, false);
        }
        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.threads {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("xuma");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        let bitcode = self.m.write();
        super::bitcode::census::note(&self.m, &bitcode);
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::UAVS_EVERY_STAGE != 0 {
            features |= 0x4;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::ROVS != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::RAYTRACING_TIER_1_1 != 0 {
            features |= 0x10_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.threads.unwrap_or_default(),
            wave_size: self.wave_size,
        });
        let hash = [0u8; 20];
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}
