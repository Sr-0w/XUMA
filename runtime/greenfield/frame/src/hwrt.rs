//! Pass E (`BOXON_HW_RT=1`): the records of the title's structure builds (boxon-gpu-vk
//! `hwrt.rs` `encode_builds`, the one definition of the layout), parsed for vkback's
//! acceleration-structure manager (`vkback/src/hwrt.rs`).

/// Version word the parser reads (boxon-gpu-vk `hwrt::BUILD_RECORD_VERSION`).
pub const VERSION: u32 = 1;

/// A geometry slot the title left null (boxon-gpu-vk `hwrt::NULL_GEOMETRY_KIND`).
pub const NULL_GEOMETRY: u32 = 0xffff;

/// One geometry description as the title gave it (`D3D12_RAYTRACING_GEOMETRY_DESC`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    /// 0 triangles, 1 procedural AABBs, [`NULL_GEOMETRY`] a null slot.
    pub kind: u32,
    /// `D3D12_RAYTRACING_GEOMETRY_FLAGS` (opaque 1, no duplicate any-hit 2).
    pub flags: u32,
    pub data: [u64; 6],
}

impl Geometry {
    /// Triangles: the 3x4 transform's address (0: none).
    pub fn transform(&self) -> u64 {
        self.data[0]
    }
    /// Triangles: index format (console DXGI number; 0 none).
    pub fn index_format(&self) -> u32 {
        self.data[1] as u32
    }
    /// Triangles: vertex format (console DXGI number).
    pub fn vertex_format(&self) -> u32 {
        (self.data[1] >> 32) as u32
    }
    pub fn index_count(&self) -> u32 {
        self.data[2] as u32
    }
    pub fn vertex_count(&self) -> u32 {
        (self.data[2] >> 32) as u32
    }
    pub fn index_buffer(&self) -> u64 {
        self.data[3]
    }
    pub fn vertex_buffer(&self) -> u64 {
        self.data[4]
    }
    pub fn vertex_stride(&self) -> u64 {
        self.data[5]
    }
    /// AABBs: count, address, stride.
    pub fn aabbs(&self) -> (u64, u64, u64) {
        (self.data[0], self.data[1], self.data[2])
    }
}

/// One recorded build.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Build {
    /// Console destination address: the structure's identity.
    pub dest: u64,
    /// Console source of an update (0: none).
    pub source: u64,
    /// 0 top level, 1 bottom level.
    pub kind: u32,
    /// Console build flags (`ALLOW_UPDATE` 1, `ALLOW_COMPACTION` 2, `PREFER_FAST_TRACE` 4,
    /// `PREFER_FAST_BUILD` 8, `MINIMIZE_MEMORY` 0x10, `PERFORM_UPDATE` 0x20; higher bits console).
    pub flags: u32,
    /// Instances (top level) or geometry count (bottom level).
    pub num_descs: u32,
    /// A top level's instance descriptions (GPU address of `num_descs` 64-byte
    /// `D3D12_RAYTRACING_INSTANCE_DESC`).
    pub instances: u64,
    /// The size the title was told (postbuild answers).
    pub told: u64,
    /// A shipped packed structure rebuilt from its source geometry.
    pub rehydrate: bool,
    pub geometries: Vec<Geometry>,
    /// Postbuild requests: address, `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE`.
    pub postbuild: Vec<(u64, u32)>,
}

impl Build {
    pub fn is_top(&self) -> bool {
        self.kind == 0
    }
    /// `PERFORM_UPDATE` with a source: a refit of `source` into `dest`.
    pub fn is_update(&self) -> bool {
        self.flags & 0x20 != 0 && self.source != 0
    }
}

/// The builds of a record, or why it does not parse.
pub fn parse_builds(b: &[u8]) -> Result<Vec<Build>, String> {
    let mut at = 0usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let s = b.get(at..at + n).ok_or_else(|| format!("hwrt record truncated at byte {at} of {}", b.len()))?;
        at += n;
        Ok(s)
    };
    let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
    let u64_ = |s: &[u8]| u64::from_le_bytes(s.try_into().unwrap());
    let version = u32_(take(4)?);
    if version != VERSION {
        return Err(format!("hwrt record version {version}, this reader knows {VERSION}"));
    }
    let count = u32_(take(4)?) as usize;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let dest = u64_(take(8)?);
        let source = u64_(take(8)?);
        let kind = u32_(take(4)?);
        let flags = u32_(take(4)?);
        let num_descs = u32_(take(4)?);
        let instances = u64_(take(8)?);
        let told = u64_(take(8)?);
        let rehydrate = u32_(take(4)?) != 0;
        let ngeom = u32_(take(4)?) as usize;
        let npost = u32_(take(4)?) as usize;
        let _pad = take(4)?;
        let mut geometries = Vec::with_capacity(ngeom.min(4096));
        for _ in 0..ngeom {
            let k = u32_(take(4)?);
            let f = u32_(take(4)?);
            let mut data = [0u64; 6];
            for d in &mut data {
                *d = u64_(take(8)?);
            }
            geometries.push(Geometry { kind: k, flags: f, data });
        }
        let mut postbuild = Vec::with_capacity(npost.min(64));
        for _ in 0..npost {
            let a = u64_(take(8)?);
            let t = u32_(take(4)?);
            let _ = take(4)?;
            postbuild.push((a, t));
        }
        out.push(Build { dest, source, kind, flags, num_descs, instances, told, rehydrate, geometries, postbuild });
    }
    if at != b.len() {
        return Err(format!("hwrt record: {} bytes left over", b.len() - at));
    }
    Ok(out)
}

/// The record of `builds`, in the layout boxon-gpu-vk `hwrt::encode_builds` writes (the one
/// definition of the layout; its test pins the same sizes): for the tests and tools on this side
/// that drive the manager with builder records.
pub fn encode_builds(builds: &[Build]) -> Vec<u8> {
    let mut o = Vec::new();
    o.extend_from_slice(&VERSION.to_le_bytes());
    o.extend_from_slice(&(builds.len() as u32).to_le_bytes());
    for b in builds {
        for v in [b.dest, b.source] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        for v in [b.kind, b.flags, b.num_descs] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        for v in [b.instances, b.told] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        for v in [u32::from(b.rehydrate), b.geometries.len() as u32, b.postbuild.len() as u32, 0] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        for g in &b.geometries {
            o.extend_from_slice(&g.kind.to_le_bytes());
            o.extend_from_slice(&g.flags.to_le_bytes());
            for d in g.data {
                o.extend_from_slice(&d.to_le_bytes());
            }
        }
        for &(a, t) in &b.postbuild {
            o.extend_from_slice(&a.to_le_bytes());
            o.extend_from_slice(&t.to_le_bytes());
            o.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(builds: &[Build]) -> Vec<u8> {
        encode_builds(builds)
    }

    #[test]
    fn builds_come_back_as_recorded() {
        let blas = Build {
            dest: 0x10_0000,
            kind: 1,
            flags: 2,
            num_descs: 1,
            told: 512,
            geometries: vec![Geometry { kind: 0, flags: 1, data: [0, 0x2_0000_002a, 3 | 3 << 32, 0x1000, 0x2000, 12] }],
            postbuild: vec![(0x8000, 0)],
            ..Default::default()
        };
        let tlas = Build { dest: 0x20_0000, kind: 0, num_descs: 4, instances: 0x30_0000, told: 768, ..Default::default() };
        let bytes = record(&[blas.clone(), tlas.clone()]);
        assert_eq!(bytes.len(), 8 + 60 + 56 + 16 + 60);
        let got = parse_builds(&bytes).unwrap();
        assert_eq!(got, vec![blas.clone(), tlas]);
        assert_eq!(got[0].geometries[0].index_count(), 3);
        assert_eq!(got[0].geometries[0].vertex_format(), 2);
        assert!(parse_builds(&bytes[..bytes.len() - 1]).is_err());
    }
}
