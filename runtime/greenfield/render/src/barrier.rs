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

/// The stages and accesses a D3D12 resource state stands for (unknown bits, and `COMMON`, stand
/// for everything).
pub fn state_scope(state: u32) -> (S, A) {
    if state == 0 {
        return (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
    }
    const KNOWN: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x40_0000 | 0x100_0000;
    if state & !KNOWN != 0 {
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
/// resource states; unknown bits and `ALL` stand for everything).
pub fn sync_stages(sync: u32) -> S {
    const KNOWN: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x4000 | 0x8000 | 0x80_0000 | 0x100_0000 | 0x8000_0000;
    if sync & 1 != 0 || sync & !KNOWN != 0 {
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

/// An enhanced barrier (`D3D12_GLOBAL/TEXTURE/BUFFER_BARRIER`): sync and access before and after,
/// as a memory barrier over every title byte (layouts: every image stays in `GENERAL`).
///
/// A split barrier (`D3D12_BARRIER_SYNC_SPLIT`) is two calls: the first names its work before and
/// `SPLIT` after, the second `SPLIT` before and its work after. The first orders nothing yet; the
/// second must wait for the first's work, which only the first call named: it waits for every
/// earlier command (wider, never weaker). Read as plain sync bits, `SPLIT` named no stage and the
/// second half waited for nothing.
pub fn group(sync: [u32; 2], access: [u32; 2]) -> Option<MemBarrier> {
    const NO_ACCESS: u32 = 0x8000_0000;
    const SPLIT: u32 = 0x8000_0000;
    if sync[1] == SPLIT {
        return None;
    }
    let src = if sync[0] == SPLIT { S::ALL_COMMANDS } else { sync_stages(sync[0]) };
    let dst = sync_stages(sync[1]);
    let access = if sync[0] == SPLIT { [0, access[1]] } else { access };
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
/// title memory: the console's end-of-pipe write with its cache write-back. The write waits for
/// every earlier command (the end of the pipe) and makes their writes available to the host
/// (vkback's `label_release`, its "crash G" fix: the title polls the label and reuses the memory
/// it guards at once); then the label reaches the host. Later GPU work does not wait for it, as
/// on the console: a value wait that the label meets orders what follows it (`front`,
/// `WaitValue`), and the timeline orders other submissions' readers.
pub fn label_release() -> (MemBarrier, MemBarrier) {
    let before = MemBarrier { src_stage: S::ALL_COMMANDS, src_access: A::MEMORY_WRITE, dst_stage: S::COPY | S::HOST, dst_access: A::TRANSFER_WRITE | A::HOST_READ };
    let after = MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: S::HOST, dst_access: A::HOST_READ };
    (before, after)
}

/// Around a clear: the attachment stages and the clear stage (an image clear), writes before,
/// reads and writes after (`front::clear`).
pub fn clear_order() -> MemBarrier {
    const ATT: S = S::from_raw(S::COLOR_ATTACHMENT_OUTPUT.as_raw() | S::EARLY_FRAGMENT_TESTS.as_raw() | S::LATE_FRAGMENT_TESTS.as_raw() | S::CLEAR.as_raw());
    MemBarrier {
        src_stage: ATT,
        src_access: A::from_raw(A::COLOR_ATTACHMENT_WRITE.as_raw() | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw() | A::TRANSFER_WRITE.as_raw()),
        dst_stage: ATT,
        dst_access: A::from_raw(A::COLOR_ATTACHMENT_READ.as_raw() | A::COLOR_ATTACHMENT_WRITE.as_raw() | A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw() | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw() | A::TRANSFER_WRITE.as_raw()),
    }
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

    /// A split barrier: the first half records nothing, the second waits for every earlier
    /// command and makes its writes visible.
    #[test]
    fn a_split_barrier_waits_at_its_second_half() {
        const SPLIT: u32 = 0x8000_0000;
        const COMPUTE: u32 = 0x80;
        const UAV: u32 = 0x8;
        assert!(group([COMPUTE, SPLIT], [UAV, UAV]).is_none());
        let end = group([SPLIT, COMPUTE], [UAV, UAV]).unwrap();
        assert_eq!(end.src_stage, S::ALL_COMMANDS);
        assert!(end.src_access.contains(A::MEMORY_WRITE));
        assert!(end.dst_stage.contains(S::COMPUTE_SHADER));
        assert!(end.dst_access.contains(A::MEMORY_READ));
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
