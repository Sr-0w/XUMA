//! A translation's interface as vkback reads it (the translate-dir meta, JSON): one writer, used by
//! translate-dir for the shader store and by the Vulkan test host (`vkhost_tests`), read by vkback
//! `shader::parse` (docs/xuma/CONTRACTS.md C7). Moved here unchanged from translate-dir's
//! `main.rs` (2026-12-05) so the tests hand vkback the same interface a run reads.
use std::fmt::Write as _;

use super::HostShader;
use crate::native::{HwStage, RootType};

/// The stage's folder name in translate-dir's output (and the meta's `stage`).
pub fn stage_name(s: HwStage) -> &'static str {
    match s {
        HwStage::Ls => "LS",
        HwStage::Hs => "HS",
        HwStage::Es => "ES",
        HwStage::Gs => "GS",
        HwStage::Vs => "VS",
        HwStage::Ps => "PS",
        HwStage::Ms => "MS",
        HwStage::Cs => "CS",
    }
}

/// vkback's `UserWord::root` code of a root type.
fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn list(v: &[u8]) -> String {
    format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
}

/// `text` as a JSON string (the refusal texts are plain ASCII; quotes and backslashes escaped).
fn json_str(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}

/// The meta of a translation: user data, root views, static samplers and, for a compute program,
/// its group size (`threads`).
pub fn vkback_meta(s: &HostShader, threads: Option<[u32; 3]>) -> String {
    let mut o = String::new();
    write!(o, "{{\"stage\":\"{}\",\"user_data\":[", stage_name(s.stage)).unwrap();
    o += &s.user_data.iter().map(|u| format!("[{},{},{},{}]", u.index, u.slot, root_code(u.root), u.dword)).collect::<Vec<_>>().join(",");
    write!(o, "],\"user_dwords\":{},\"root_cbvs\":{},\"root_srvs\":{},\"root_uavs\":{},\"root_indexed_views\":[", s.user_data_dwords(), list(&s.root_cbvs), list(&s.root_srvs), list(&s.root_uavs)).unwrap();
    o += &s.root_indexed_views.iter().map(|v| format!("[{},{},{},{},{}]", v.table_slot, v.constant_slot, v.constant_dword, v.byte_offset, v.shift)).collect::<Vec<_>>().join(",");
    write!(o, "],\"static_samplers\":{},\"samplers\":[", s.static_samplers.len()).unwrap();
    o += &s.static_samplers.iter().map(|q| format!("{{\"filter\":{},\"address\":[{},{},{}],\"bias\":{},\"aniso\":{},\"cmp\":{},\"border\":{},\"min_lod\":{},\"max_lod\":{}}}", q.filter_for_host(true), q.address[0], q.address[1], q.address[2], q.mip_lod_bias, q.max_anisotropy, q.comparison, q.border, q.min_lod, q.max_lod)).collect::<Vec<_>>().join(",");
    o += "]";
    // A compute program's group size: a dispatch counted in threads (`DispatchX` flag 0x20) runs
    // the groups that hold them, as xuma-gpu-vk's `dispatch_groups` does. Taken from the native
    // programs as xuma-gpu-vk's `pipeline::translate` takes it.
    if let Some([x, y, z]) = threads {
        write!(o, ",\"threads\":[{x},{y},{z}]").unwrap();
    }
    // Lane branches the console runs for every lane that stayed per lane, and why (xuma-vkshader
    // `HostShader::kept_per_lane`): vkback counts the pipeline (rule 32).
    if let Some(why) = s.kept_per_lane {
        write!(o, ",\"kept_per_lane\":{}", json_str(why)).unwrap();
    }
    // Contract C9.5: the kinds of memory stores the program makes (vkback: the op's writer set),
    // and where it stores into title memory (docs/xuma/audit/memory.md M9; absent: not known).
    write!(o, ",\"store_kinds\":{}", s.stores).unwrap();
    if let Some(set) = &s.store_set {
        o += &super::stores::meta_json(set);
    }
    // Pass E (`XUMA_HW_RT=1`): the traversal loops found and lifted to `RayQuery`, and the root
    // acceleration-structure SRVs the host fills (xuma-vkshader `HostShader::ray_queries`):
    // `[tlas_root_slot, table_root_slot, table_dword]`; the TLAS slot is also in `root_srvs`, so
    // dxil-probe gives it a push-block root address (OpConvertUToAccelerationStructureKHR).
    let q = &s.ray_queries;
    if q.found() > 0 || !q.tlas_srvs.is_empty() {
        let tlas = q.tlas_srvs.iter().map(|(t, b, d)| format!("[{t},{b},{d}]")).collect::<Vec<_>>().join(",");
        write!(o, ",\"ray_queries\":{{\"tlas\":[{tlas}],\"found\":[{},{}],\"lifted\":[{},{}]", q.found[0], q.found[1], q.lifted[0], q.lifted[1]).unwrap();
        if let Some(why) = &q.why {
            write!(o, ",\"why\":{}", json_str(why)).unwrap();
        }
        o += "}";
    }
    o += "}";
    o
}
