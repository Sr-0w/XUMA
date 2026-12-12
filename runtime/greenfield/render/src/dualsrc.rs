//! Dual-source blending: the pixel shader's second target becomes blend source 1.
//!
//! A pipeline whose render target 0 blends with a `SRC1_*` factor (D3D12_BLEND 16 to 19) blends
//! with the pixel shader's `SV_Target1` as its second source: on the console the shader exports
//! MRT0 and MRT1 and the colour block reads MRT1 as source 1. In Vulkan source 1 is the fragment
//! output at `Location 0, Index 1`, and only attachment 0 is written. The translations are made
//! once per shader, not per pipeline, so a dual-source pipeline moves the output in its own copy
//! of the module ([`apply`]) and keeps only attachment 0 active (gfx.rs). Without it `SV_Target1`
//! goes to attachment 1 and the source-1 factor reads whatever the export left (vkback's
//! `dualsrc.rs` found it on glass draws: values up to 321 in the HDR target).

use frame::gfx::RtBlend;

/// SPIR-V opcodes, storage class and decorations (SPIR-V 1.5, 3.7, 3.20, 3.32).
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const STORAGE_OUTPUT: u32 = 3;
const DEC_LOCATION: u32 = 30;
const DEC_INDEX: u32 = 32;

/// D3D12_BLEND_SRC1_COLOR .. D3D12_BLEND_INV_SRC1_ALPHA.
fn src1(b: u32) -> bool {
    (16..=19).contains(&b)
}

/// Whether render target 0's blend is dual-source: blending on, a channel written, a source-1
/// factor anywhere in its equation.
pub fn is_dual_source(b: &RtBlend) -> bool {
    b.blend_enable && b.write_mask != 0 && (src1(b.src) || src1(b.dst) || src1(b.src_alpha) || src1(b.dst_alpha))
}

/// Moves the fragment output at `Location 1` to `Location 0, Index 1`; `None` when the module
/// has no such output (left as it is). Outputs past `Location 1` stay: the pipeline's other
/// attachments take no writes (gfx.rs), as the API's dual-source rule writes target 0 only.
/// `Err` for a module whose instruction stream is broken.
pub fn apply(code: &[u32]) -> Result<Option<Vec<u32>>, String> {
    let mut outputs = std::collections::HashSet::new();
    let mut locs = vec![];
    let mut at = 5;
    while at < code.len() {
        let (op, len) = (code[at] & 0xffff, (code[at] >> 16) as usize);
        if len == 0 || at + len > code.len() {
            return Err(format!("SPIR-V instruction at word {at} of length {len}"));
        }
        match op {
            OP_VARIABLE if len >= 4 && code[at + 3] == STORAGE_OUTPUT => {
                outputs.insert(code[at + 2]);
            }
            OP_DECORATE if len == 4 && code[at + 2] == DEC_LOCATION => locs.push((at, code[at + 1], code[at + 3])),
            _ => {}
        }
        at += len;
    }
    let mut moved = None;
    for &(at, id, loc) in &locs {
        if !outputs.contains(&id) {
            continue;
        }
        if loc == 1 {
            moved = Some((at, id));
        }
    }
    let Some((at, id)) = moved else { return Ok(None) };
    let mut words = code.to_vec();
    words[at + 3] = 0;
    words.splice(at + 4..at + 4, [(4 << 16) | OP_DECORATE, id, DEC_INDEX, 1]);
    Ok(Some(words))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![(operands.len() as u32 + 1) << 16 | op];
        v.extend_from_slice(operands);
        v
    }

    fn header() -> Vec<u32> {
        vec![0x0723_0203, 0x10500, 0, 100, 0]
    }

    /// The converter's decorations for a pixel shader with an input at Location 1 and two
    /// targets: only the second target moves.
    #[test]
    fn moves_the_second_target_only() {
        let mut m = header();
        m.extend(inst(OP_DECORATE, &[10, DEC_LOCATION, 1])); // an input
        m.extend(inst(OP_DECORATE, &[20, DEC_LOCATION, 0])); // SV_Target0
        m.extend(inst(OP_DECORATE, &[21, DEC_LOCATION, 1])); // SV_Target1
        m.extend(inst(OP_VARIABLE, &[5, 10, 1]));
        m.extend(inst(OP_VARIABLE, &[6, 20, STORAGE_OUTPUT]));
        m.extend(inst(OP_VARIABLE, &[6, 21, STORAGE_OUTPUT]));
        let got = apply(&m).unwrap().expect("moved");
        let mut want = header();
        want.extend(inst(OP_DECORATE, &[10, DEC_LOCATION, 1]));
        want.extend(inst(OP_DECORATE, &[20, DEC_LOCATION, 0]));
        want.extend(inst(OP_DECORATE, &[21, DEC_LOCATION, 0]));
        want.extend(inst(OP_DECORATE, &[21, DEC_INDEX, 1]));
        want.extend(inst(OP_VARIABLE, &[5, 10, 1]));
        want.extend(inst(OP_VARIABLE, &[6, 20, STORAGE_OUTPUT]));
        want.extend(inst(OP_VARIABLE, &[6, 21, STORAGE_OUTPUT]));
        assert_eq!(got, want);
    }

    #[test]
    fn one_target_is_left_alone_and_a_third_stays() {
        let mut m = header();
        m.extend(inst(OP_DECORATE, &[20, DEC_LOCATION, 0]));
        m.extend(inst(OP_VARIABLE, &[6, 20, STORAGE_OUTPUT]));
        assert_eq!(apply(&m), Ok(None));
        m.extend(inst(OP_DECORATE, &[22, DEC_LOCATION, 2]));
        m.extend(inst(OP_VARIABLE, &[6, 22, STORAGE_OUTPUT]));
        m.extend(inst(OP_DECORATE, &[21, DEC_LOCATION, 1]));
        m.extend(inst(OP_VARIABLE, &[6, 21, STORAGE_OUTPUT]));
        let got = apply(&m).unwrap().expect("moved");
        assert!(got.windows(4).any(|w| w == [4 << 16 | OP_DECORATE, 22, DEC_LOCATION, 2]), "Location 2 kept");
        assert!(got.windows(4).any(|w| w == [4 << 16 | OP_DECORATE, 21, DEC_INDEX, 1]));
    }

    #[test]
    fn dual_source_needs_a_source_1_factor_on_a_blending_target() {
        let b = RtBlend { blend_enable: true, logic_enable: false, src: 2, dst: 18, op: 1, src_alpha: 2, dst_alpha: 1, op_alpha: 1, logic_op: 4, write_mask: 15 };
        assert!(is_dual_source(&b));
        assert!(!is_dual_source(&RtBlend { blend_enable: false, ..b }));
        assert!(!is_dual_source(&RtBlend { write_mask: 0, ..b }));
        assert!(!is_dual_source(&RtBlend { dst: 6, ..b }));
    }
}
