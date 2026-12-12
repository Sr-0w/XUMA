//! The title's barriers as Vulkan barriers.
//!
//! A barrier exists where the title put one: those are the real dependencies (design rule 4).
//! What it covers is decided by how the translated shaders reach memory: they read and write the
//! title's buffers by address through one window, whatever resource a barrier names. So a title
//! buffer transition is a **global memory** barrier, and a state that means "a shader reads it"
//! covers every shader stage, not only the one the state names. (Narrowing the stages to the
//! state's own once brought back a crash of garbage reads: 4016f2b, reverted e2cbd4d.)

use ash::vk;

use crate::tape::MemBarrier;

type S = vk::PipelineStageFlags2;
type A = vk::AccessFlags2;

const SHADERS: S = S::from_raw(
    S::VERTEX_SHADER.as_raw()
        | S::FRAGMENT_SHADER.as_raw()
        | S::COMPUTE_SHADER.as_raw()
        | S::TASK_SHADER_EXT.as_raw()
        | S::MESH_SHADER_EXT.as_raw()
        | S::GEOMETRY_SHADER.as_raw(),
);

/// The console's resource-state modifiers (`PRESERVE_*` compression and expansion hints, bits 25
/// to 30): they ask the driver to keep a compression state, they name no access.
const PRESERVE: u32 = 0x7E00_0000;
/// The console's `PRESENT` state (not `COMMON` there): the present engine reads the resource.
const PRESENT: u32 = 0x10_0000;
/// The video engine's states: no work of this renderer is in them.
const VIDEO_STATES: u32 = 0x1_0000 | 0x2_0000 | 0x4_0000 | 0x8_0000 | 0x20_0000 | 0x80_0000;

/// The stages and accesses a D3D12 resource state stands for, by the console's state values.
/// `COMMON` (0) is the state of a resource another engine or the CPU accessed, and of one used
/// through implicit promotion: any stage may have accessed it, so it stands for every stage. A
/// bit that is no console state is said aloud (rule 32) and stands for everything.
pub fn state_scope(state: u32) -> (S, A) {
    let state = state & !PRESERVE;
    if state == 0 {
        return (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
    }
    const KNOWN: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x40_0000 | 0x100_0000 | PRESENT | VIDEO_STATES;
    if state & !KNOWN != 0 {
        umem::loud::fail("xuma-render: a resource state with bits that are no console state (every stage ordered)", || format!("{state:#x}"));
        return (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
    }
    let (mut s, mut a) = (S::empty(), A::empty());
    let mut add = |bit: u32, st: S, ac: A| {
        if state & bit != 0 {
            s |= st;
            a |= ac;
        }
    };
    // Vertex and constant buffers, index buffer: read by shaders by address too.
    add(0x1, S::VERTEX_INPUT | SHADERS, A::MEMORY_READ);
    add(0x2, S::INDEX_INPUT | SHADERS, A::MEMORY_READ);
    add(0x4, S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE);
    add(0x8, SHADERS, A::MEMORY_READ | A::MEMORY_WRITE);
    add(0x10, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS, A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE);
    add(0x20, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS | SHADERS, A::DEPTH_STENCIL_ATTACHMENT_READ | A::MEMORY_READ);
    add(0x40 | 0x80, SHADERS, A::MEMORY_READ);
    add(0x100, SHADERS, A::MEMORY_READ | A::MEMORY_WRITE);
    add(0x200, S::DRAW_INDIRECT | SHADERS, A::INDIRECT_COMMAND_READ | A::MEMORY_READ);
    add(0x400 | 0x1000, S::ALL_TRANSFER, A::TRANSFER_WRITE);
    add(0x800 | 0x2000, S::ALL_TRANSFER, A::TRANSFER_READ);
    add(0x40_0000, S::ACCELERATION_STRUCTURE_BUILD_KHR | SHADERS, A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR | A::MEMORY_READ);
    // A shading-rate source: the device has no shading-rate attachment (VK_KHR_fragment_shading_rate
    // is not enabled, and a barrier may not name its stage then: VUID-VkMemoryBarrier2-srcStageMask-07316),
    // so only shaders read it, by address.
    add(0x100_0000, SHADERS, A::MEMORY_READ);
    // Presented: the present's copy reads it (present.rs orders its own copy after the frame).
    add(PRESENT, S::ALL_TRANSFER, A::TRANSFER_READ);
    (s, a)
}

/// The barrier a transition from `before` to `after` needs: the writes of `before` made visible
/// to the accesses of `after`.
pub fn transition(before: u32, after: u32) -> MemBarrier {
    let (ss, sa) = state_scope(before);
    let (ds, da) = state_scope(after);
    MemBarrier { src_stage: ss, src_access: sa & writes(), dst_stage: ds, dst_access: da }
}

/// A UAV barrier: shader writes before, shader reads and writes after.
pub fn uav() -> MemBarrier {
    MemBarrier { src_stage: SHADERS, src_access: A::MEMORY_WRITE | A::SHADER_STORAGE_WRITE, dst_stage: SHADERS, dst_access: A::MEMORY_READ | A::MEMORY_WRITE }
}

/// The accesses that are writes (the only ones a barrier's source side has to make available).
fn writes() -> A {
    A::MEMORY_WRITE
        | A::SHADER_STORAGE_WRITE
        | A::COLOR_ATTACHMENT_WRITE
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE
        | A::TRANSFER_WRITE
        | A::ACCELERATION_STRUCTURE_WRITE_KHR
}

/// The stages a `D3D12_BARRIER_SYNC` stands for (shading covers every shader stage, as for the
/// resource states; `ALL` stands for everything; the video engine's syncs for none of this
/// renderer's work). A bit that is no console sync is said aloud and stands for everything.
pub fn sync_stages(sync: u32) -> S {
    const VIDEO: u32 = 0x10_0000 | 0x20_0000 | 0x40_0000;
    const KNOWN: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x4000 | 0x8000 | VIDEO | 0x80_0000 | 0x100_0000 | 0x8000_0000;
    if sync & !KNOWN != 0 {
        umem::loud::fail("xuma-render: a barrier sync with bits that are no console sync (every stage ordered)", || format!("{sync:#x}"));
        return S::ALL_COMMANDS;
    }
    if sync & 1 != 0 {
        return S::ALL_COMMANDS;
    }
    let mut s = S::empty();
    let mut add = |bits: u32, st: S| {
        if sync & bits != 0 {
            s |= st;
        }
    };
    add(0x2, S::ALL_GRAPHICS);
    add(0x4, S::INDEX_INPUT | S::VERTEX_INPUT);
    add(0x8 | 0x10 | 0x80 | 0x100 | 0x1000 | 0x2000 | 0x8000, SHADERS);
    add(0x20, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS);
    add(0x40, S::COLOR_ATTACHMENT_OUTPUT);
    add(0x200 | 0x400 | 0x4000 | 0x8000, S::ALL_TRANSFER);
    add(0x800, S::DRAW_INDIRECT | SHADERS);
    add(0x80_0000 | 0x100_0000, S::ACCELERATION_STRUCTURE_BUILD_KHR | S::ALL_TRANSFER);
    s
}

/// `SyncTopOfPipeX`/`SyncBottomOfPipeX(flags, control, address, size)`: the console's explicit
/// pipeline synchronisation. Its partial flushes wait for the shader work of their kind (compute,
/// vertex, pixel), its block flushes for the colour and depth back-ends, `SYNC_CPDMA` for the
/// command processor's copies, `IDLE` for everything; its cache invalidations and write-backs
/// order no work of their own (what they make visible was completed by a wait or a flush). While
/// it waits, the command processor's micro-engine blocks every later packet (the console's
/// synchronisation guide: a partial flush blocks all subsequent packets until the shader stage has
/// drained): every later command waits. `None`: nothing to wait for.
pub fn sync(flags: u32) -> Option<MemBarrier> {
    const IDLE: u32 = 0x8000_0000;
    let mut s = S::empty();
    let mut add = |bits: u32, st: S| {
        if flags & bits != 0 {
            s |= st;
        }
    };
    add(0x2_0000, S::ALL_TRANSFER);
    add(0x10_0000, S::COMPUTE_SHADER | S::ACCELERATION_STRUCTURE_BUILD_KHR);
    add(0x20_0000, S::PRE_RASTERIZATION_SHADERS);
    add(0x40_0000, S::FRAGMENT_SHADER);
    add(0x4_0000 | 0x800_0000, S::COLOR_ATTACHMENT_OUTPUT);
    add(0x8_0000 | 0x1000_0000, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS);
    if flags & IDLE != 0 {
        s = S::ALL_COMMANDS;
    }
    (!s.is_empty()).then_some(MemBarrier { src_stage: s, src_access: A::MEMORY_WRITE, dst_stage: S::ALL_COMMANDS, dst_access: A::MEMORY_READ | A::MEMORY_WRITE })
}

/// An enhanced barrier (`D3D12_GLOBAL/TEXTURE/BUFFER_BARRIER`): sync and access before and after,
/// as a memory barrier over every title byte (layouts: every image stays in `GENERAL`).
///
/// A split barrier (`D3D12_BARRIER_SYNC_SPLIT`) is two calls: the first names its work before and
/// `SPLIT` after, the second `SPLIT` before and its work after. The console makes it an immediate
/// barrier at its near side, the first call, and ignores the far side. The first call names its
/// accesses after (only its sync after is `SPLIT`): its work before is waited for by the stages
/// that make those accesses; the second call records nothing.
pub fn group(sync: [u32; 2], access: [u32; 2]) -> Option<MemBarrier> {
    const NO_ACCESS: u32 = 0x8000_0000;
    const SPLIT: u32 = 0x8000_0000;
    if sync[0] == SPLIT {
        return None;
    }
    let src = sync_stages(sync[0]);
    let dst = if sync[1] == SPLIT { access_stages(access[1]) } else { sync_stages(sync[1]) };
    if src.is_empty() && dst.is_empty() {
        return None;
    }
    let src_access = if access[0] & NO_ACCESS != 0 || src.is_empty() { A::empty() } else { A::MEMORY_WRITE };
    let dst_access = if access[1] & NO_ACCESS != 0 { A::empty() } else { A::MEMORY_READ | A::MEMORY_WRITE };
    let src_stage = if src.is_empty() { S::NONE } else { src };
    let dst_stage = if dst.is_empty() { S::NONE } else { dst };
    Some(MemBarrier { src_stage, src_access, dst_stage, dst_access })
}

/// The barriers around a label (or a query result, a postbuild answer) the renderer writes into
/// title memory. The console's bottom-of-pipe write lands once every earlier shader and render
/// back-end operation has completed, but not necessarily their memory writes: those reach memory
/// for others only through the write-back the title asks for in the call's flush argument (the
/// texture L2 write-back). So the write always waits for every earlier command; it makes their
/// writes available to the host only with `writeback`; then the label itself reaches the host.
/// Later GPU work does not wait for it: a value wait the label meets orders what follows it
/// (`front`, `WaitValue`).
pub fn label_release(writeback: bool) -> (MemBarrier, MemBarrier) {
    let (src_access, dst_access) = if writeback { (A::MEMORY_WRITE, A::TRANSFER_WRITE | A::HOST_READ) } else { (A::empty(), A::TRANSFER_WRITE) };
    let before = MemBarrier { src_stage: S::ALL_COMMANDS, src_access, dst_stage: S::COPY | S::HOST, dst_access };
    let after = MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: S::HOST, dst_access: A::HOST_READ };
    (before, after)
}

/// The stages and accesses of a copy (buffer, image, resolve, memory to memory).
pub const COPY_OP: (S, A) = (S::ALL_TRANSFER, A::from_raw(A::TRANSFER_READ.as_raw() | A::TRANSFER_WRITE.as_raw()));
/// Of an image clear outside a pass.
pub const CLEAR_IMAGE_OP: (S, A) = (S::CLEAR, A::TRANSFER_WRITE);
/// Of a clear made in a pass of its own (rectangles, depth slices: attachment loads and clears).
pub const CLEAR_PASS_OP: (S, A) = (
    S::from_raw(S::COLOR_ATTACHMENT_OUTPUT.as_raw() | S::EARLY_FRAGMENT_TESTS.as_raw() | S::LATE_FRAGMENT_TESTS.as_raw()),
    A::from_raw(A::COLOR_ATTACHMENT_READ.as_raw() | A::COLOR_ATTACHMENT_WRITE.as_raw() | A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw() | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()),
);

/// The console's serialisation of a clear or copy (outside the no-sync modes), before it: the
/// driver does not know what in-flight work the operation depends on, so every earlier command
/// completes, its writes visible to the operation (`op`: its stages and accesses).
pub fn serialized_before(op: (S, A)) -> MemBarrier {
    MemBarrier { src_stage: S::ALL_COMMANDS, src_access: A::MEMORY_WRITE, dst_stage: op.0, dst_access: op.1 }
}

/// After it: the driver completes the operation before the queue proceeds (its command processor
/// blocks every later packet), its writes visible to every later command.
pub fn serialized_after(op: (S, A)) -> MemBarrier {
    MemBarrier { src_stage: op.0, src_access: op.1 & writes(), dst_stage: S::ALL_COMMANDS, dst_access: A::MEMORY_READ | A::MEMORY_WRITE }
}

/// The stages a `D3D12_BARRIER_ACCESS` (the console's enum) is made in; `COMMON` (0) every stage,
/// `NO_ACCESS` none.
pub fn access_stages(access: u32) -> S {
    if access & 0x8000_0000 != 0 {
        return S::empty();
    }
    if access == 0 {
        return S::ALL_COMMANDS;
    }
    let mut s = S::empty();
    let mut add = |bits: u32, st: S| {
        if access & bits != 0 {
            s |= st;
        }
    };
    add(0x1, S::VERTEX_INPUT | SHADERS);
    add(0x2 | 0x10 | 0x80 | 0x100 | 0x1_0000, SHADERS);
    add(0x4, S::INDEX_INPUT | SHADERS);
    add(0x8, S::COLOR_ATTACHMENT_OUTPUT);
    add(0x20 | 0x40, S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS);
    add(0x200, S::DRAW_INDIRECT | SHADERS);
    add(0x400 | 0x800 | 0x1000 | 0x2000, S::ALL_TRANSFER);
    add(0x4000, S::ACCELERATION_STRUCTURE_BUILD_KHR | SHADERS);
    add(0x8000, S::ACCELERATION_STRUCTURE_BUILD_KHR | S::ALL_TRANSFER);
    s
}

/// Merges barriers into one: the union of their scopes (one `vkCmdPipelineBarrier2` per title
/// barrier call, not one per transition it lists).
pub fn merge(into: &mut Option<MemBarrier>, b: MemBarrier) {
    match into {
        Some(m) => {
            m.src_stage |= b.src_stage;
            m.src_access |= b.src_access;
            m.dst_stage |= b.dst_stage;
            m.dst_access |= b.dst_access;
        }
        None => *into = Some(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shader_read_state_covers_every_shader_stage() {
        let (s, _) = state_scope(0x80);
        assert!(s.contains(S::VERTEX_SHADER | S::COMPUTE_SHADER | S::FRAGMENT_SHADER));
    }

    /// No state or sync names a stage of a feature the device does not enable: shading-rate
    /// attachments (VK_KHR_fragment_shading_rate is not enabled; VUID-VkMemoryBarrier2-srcStageMask-07316).
    #[test]
    fn no_barrier_names_the_shading_rate_attachment_stage() {
        for bit in 0..32 {
            let (s, a) = state_scope(1 << bit);
            assert!(!s.contains(S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR) && !a.contains(A::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR), "state bit {bit}");
            assert!(!sync_stages(1 << bit).contains(S::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR), "sync bit {bit}");
        }
    }

    /// A split barrier is immediate at its first half (the console's near side): its work before,
    /// every later command after; the second half records nothing.
    #[test]
    fn a_split_barrier_is_immediate_at_its_first_half() {
        const SPLIT: u32 = 0x8000_0000;
        const COMPUTE: u32 = 0x80;
        const UAV: u32 = 0x8;
        const SHADER_RESOURCE: u32 = 0x80;
        const RENDER_TARGET: u32 = 0x8;
        let begin = group([COMPUTE, SPLIT], [UAV, SHADER_RESOURCE]).unwrap();
        assert!(begin.src_stage.contains(S::COMPUTE_SHADER) && begin.dst_stage == SHADERS, "waited for by the stages of its access after");
        assert!(begin.src_access.contains(A::MEMORY_WRITE) && begin.dst_access.contains(A::MEMORY_READ));
        assert_eq!(group([COMPUTE, SPLIT], [UAV, RENDER_TARGET]).unwrap().dst_stage, S::COLOR_ATTACHMENT_OUTPUT);
        assert!(group([SPLIT, COMPUTE], [UAV, UAV]).is_none());
    }

    /// The console's states: PRESERVE modifiers name no access; PRESENT (0x100000) is read by
    /// the present's copy; video states order none of this renderer's work.
    #[test]
    fn console_states_are_read_by_their_values() {
        assert_eq!(state_scope(0x80 | 0x1000_0000), state_scope(0x80), "a preserve modifier changes nothing");
        assert_eq!(state_scope(PRESENT), (S::ALL_TRANSFER, A::TRANSFER_READ));
        assert_eq!(state_scope(0x1_0000).0, S::empty());
        assert_eq!(sync_stages(0x10_0000), S::empty());
    }

    /// A sync waits for the work its flushes name; cache operations alone order nothing; IDLE
    /// orders everything.
    #[test]
    fn a_sync_waits_for_the_work_it_flushes() {
        let cs = sync(0x10_0000 | 0x4000).unwrap();
        assert!(cs.src_stage.contains(S::COMPUTE_SHADER) && !cs.src_stage.contains(S::FRAGMENT_SHADER));
        assert_eq!(cs.dst_stage, S::ALL_COMMANDS);
        assert!(sync(0x4000 | 0x8000 | 0x80).is_none(), "GL2 invalidate and write-back, K-cache invalidate");
        assert_eq!(sync(0x8000_0000).unwrap().src_stage, S::ALL_COMMANDS);
        assert_eq!(sync(0x40_0000 | 0x4_0000).unwrap().src_stage, S::FRAGMENT_SHADER | S::COLOR_ATTACHMENT_OUTPUT);
    }

    #[test]
    fn unknown_bits_and_common_cover_everything() {
        assert_eq!(state_scope(0).0, S::ALL_COMMANDS);
        assert_eq!(state_scope(0x8000_0000).0, S::ALL_COMMANDS);
    }

    #[test]
    fn a_transition_makes_only_writes_available() {
        let b = transition(0x8, 0x80);
        assert!(!b.src_access.contains(A::MEMORY_READ));
        assert!(b.src_access.contains(A::MEMORY_WRITE));
        assert!(b.dst_access.contains(A::MEMORY_READ));
    }
}
