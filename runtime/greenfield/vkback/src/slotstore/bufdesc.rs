//! Buffer descriptors the card can build itself (pass B v2, `docs/xuma/pass-b.md`).
//!
//! On a driver whose buffer descriptors (`VK_EXT_descriptor_buffer`) are a fixed template with
//! the address and the size written into fields, a descriptor is the template XOR one mask per
//! set bit of the address and of the size (`vk-descprobe`: AMD 26.11.2, 0 mismatches on 2,000
//! samples per type). [`Templates::probe`] reads those masks from `vkGetDescriptorEXT` once, then
//! checks the model on random samples: a driver it refuses keeps every buffer descriptor on the
//! CPU, said in the log at start (a capability, not a silent fallback).
//!
//! The card's side is `shaders/bufdesc.glsl` (`build_desc`): the same XOR of masks, read from a
//! buffer laid out by [`Templates::words`].

use ash::vk;

/// The buffer descriptor types the renderer writes, in the order of [`Templates::words`].
pub const TYPES: [vk::DescriptorType; 4] = [
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
];

/// Address bits the masks cover (on 4 bytes, below the 47-bit device addresses).
pub const ADDR_BITS: std::ops::Range<u32> = 2..47;
/// Size bits the masks cover (on 4 bytes, below 2 GiB).
pub const SIZE_BITS: std::ops::Range<u32> = 2..31;

/// One type's model: the descriptor of (`A0`, `R0`) and, per covered bit, what flipping it XORs in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    pub base: Vec<u8>,
    pub addr: Vec<Vec<u8>>,
    pub size: Vec<Vec<u8>>,
}

/// The base address and size the masks are taken against: two bits set each, so that no single
/// flipped bit gives address or size 0 (a null descriptor, which a driver may write apart).
pub const A0: u64 = 1 << 32 | 1 << 8;
pub const R0: u64 = 1 << 30 | 1 << 2;

/// The models of every type in [`TYPES`] (one texel format: `R32_UINT`, the one the renderer's
/// raw views use; typed views keep the CPU path).
#[derive(Clone, Debug)]
pub struct Templates {
    pub size: usize,
    pub types: Vec<Template>,
}

/// The driver's descriptor of `(ty, addr, range)`.
pub fn driver_desc(dbx: &ash::ext::descriptor_buffer::Device, ty: vk::DescriptorType, size: usize, addr: u64, range: u64) -> Vec<u8> {
    let ai = vk::DescriptorAddressInfoEXT::default().address(addr).range(range).format(vk::Format::R32_UINT);
    let data = match ty {
        vk::DescriptorType::STORAGE_BUFFER => vk::DescriptorDataEXT { p_storage_buffer: &ai },
        vk::DescriptorType::UNIFORM_BUFFER => vk::DescriptorDataEXT { p_uniform_buffer: &ai },
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER => vk::DescriptorDataEXT { p_uniform_texel_buffer: &ai },
        _ => vk::DescriptorDataEXT { p_storage_texel_buffer: &ai },
    };
    let mut out = vec![0u8; size];
    // SAFETY: `out` is the type's descriptor size; the address info lives through the call.
    unsafe { dbx.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(ty).data(data), &mut out) };
    out
}

impl Template {
    /// The model's descriptor of `(addr, range)`.
    pub fn build(&self, addr: u64, range: u64) -> Vec<u8> {
        let mut m = self.base.clone();
        let mut xor = |f: &[u8]| {
            for (x, y) in m.iter_mut().zip(f) {
                *x ^= y;
            }
        };
        for (k, b) in ADDR_BITS.enumerate() {
            if (addr ^ A0) >> b & 1 == 1 {
                xor(&self.addr[k]);
            }
        }
        for (k, b) in SIZE_BITS.enumerate() {
            if (range ^ R0) >> b & 1 == 1 {
                xor(&self.size[k]);
            }
        }
        m
    }
}

impl Templates {
    /// Reads every type's model from the driver and checks it on `samples` random pairs. `Err`
    /// says why the card may not build this driver's buffer descriptors.
    pub fn probe(dbx: &ash::ext::descriptor_buffer::Device, sizes: [usize; 4], samples: u32) -> Result<Templates, String> {
        let size = sizes[0];
        if sizes.iter().any(|&s| s != size) || size % 4 != 0 || size > 32 {
            return Err(format!("buffer descriptor sizes {sizes:?} differ or are not whole words up to 32 bytes"));
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut types = Vec::with_capacity(TYPES.len());
        for ty in TYPES {
            let base = driver_desc(dbx, ty, size, A0, R0);
            let xor = |a: Vec<u8>| a.iter().zip(&base).map(|(x, y)| x ^ y).collect::<Vec<u8>>();
            // (Each bit flipped, also those the base has set: a mask is what the bit's change changes.)
            let addr = ADDR_BITS.map(|b| xor(driver_desc(dbx, ty, size, A0 ^ 1 << b, R0))).collect();
            let size_m = SIZE_BITS.map(|b| xor(driver_desc(dbx, ty, size, A0, R0 ^ 1 << b))).collect();
            let t = Template { base, addr, size: size_m };
            for _ in 0..samples {
                let a = (next() & ((1u64 << ADDR_BITS.end) - 1) & !((1 << ADDR_BITS.start) - 1)).max(1 << 8);
                let r = ((next() as u32 as u64) & ((1u64 << SIZE_BITS.end) - 1) & !((1 << SIZE_BITS.start) - 1)).max(4);
                let (model, driver) = (t.build(a, r), driver_desc(dbx, ty, size, a, r));
                if model != driver {
                    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
                    return Err(format!("{ty:?}: the template model differs from the driver at address {a:#x} size {r:#x}: model {} driver {}", hex(&model), hex(&driver)));
                }
            }
            types.push(t);
        }
        Ok(Templates { size, types })
    }

    /// The card's table (`shaders/bufdesc.glsl`): per type, the base then the address masks then
    /// the size masks, each `size / 4` words.
    pub fn words(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let mut push = |b: &[u8]| out.extend(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
        for t in &self.types {
            push(&t.base);
            for m in t.addr.iter().chain(&t.size) {
                push(m);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::Dev;

    /// The card builds, with `shaders/bufdesc.glsl`, the very bytes the driver writes for every
    /// buffer descriptor type, on random addresses and sizes (and the edges: smallest, largest).
    #[test]
    fn the_card_builds_the_drivers_buffer_descriptors() {
        let d = Dev::new().expect("device");
        let dbx = ash::ext::descriptor_buffer::Device::new(&d.instance, &d.dev);
        let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        // SAFETY: a properties query on the live instance.
        unsafe { d.instance.get_physical_device_properties2(d.phys, &mut p2) };
        let sizes = [props.storage_buffer_descriptor_size, props.uniform_buffer_descriptor_size, props.uniform_texel_buffer_descriptor_size, props.storage_texel_buffer_descriptor_size];
        let t = match Templates::probe(&dbx, sizes, 200) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("this driver's buffer descriptors are not a template ({e}): the CPU path stays, nothing to check");
                return;
            }
        };
        let dw = t.size / 4;
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let amask = ((1u64 << ADDR_BITS.end) - 1) & !3;
        let mut cases: Vec<(u32, u64, u64)> = Vec::new();
        for ty in 0..TYPES.len() as u32 {
            cases.push((ty, 1 << 8, 4));
            cases.push((ty, amask, 0x7FFF_FFFC));
            cases.push((ty, A0, R0));
            for _ in 0..4096 {
                cases.push((ty, (next() & amask).max(1 << 8), ((next() as u32 as u64) & 0x7FFF_FFFC).max(4)));
            }
        }
        let acc = umem::budget::Account::Other("bufdesc test");
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let words = t.words();
        let tab = d.buffer(acc, words.len() as u64 * 4, usage, true).unwrap();
        let pairs = d.buffer(acc, cases.len() as u64 * 16, usage, true).unwrap();
        let out = d.buffer(acc, (cases.len() * t.size) as u64, usage, true).unwrap();
        // SAFETY: the buffers are mapped, host-coherent and as large as written.
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), tab.ptr.cast::<u32>(), words.len());
            let p = std::slice::from_raw_parts_mut(pairs.ptr.cast::<u32>(), cases.len() * 4);
            for (i, &(ty, a, r)) in cases.iter().enumerate() {
                p[i * 4..i * 4 + 4].copy_from_slice(&[ty, a as u32, (a >> 32) as u32, r as u32]);
            }
        }
        let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/bufdesc_test.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        // SAFETY: plain object creation and one dispatch on the live device, waited for.
        unsafe {
            let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(32)];
            let layout = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pcr), None).unwrap();
            let module = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let pipe = d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| e).unwrap()[0];
            let mut pc = Vec::with_capacity(32);
            for a in [tab.addr, pairs.addr, out.addr] {
                pc.extend_from_slice(&a.to_le_bytes());
            }
            pc.extend_from_slice(&(cases.len() as u32).to_le_bytes());
            pc.extend_from_slice(&(dw as u32).to_le_bytes());
            d.one_shot(|cb| {
                d.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                d.dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                d.dev.cmd_dispatch(cb, (cases.len() as u32).div_ceil(64), 1, 1);
            })
            .unwrap();
            let got = std::slice::from_raw_parts(out.ptr, cases.len() * t.size);
            let mut bad = 0;
            for (i, &(ty, a, r)) in cases.iter().enumerate() {
                let want = driver_desc(&dbx, TYPES[ty as usize], t.size, a, r);
                let card = &got[i * t.size..(i + 1) * t.size];
                if card != want.as_slice() {
                    if bad < 4 {
                        eprintln!("{:?} address {a:#x} size {r:#x}: card {card:02x?} driver {want:02x?}", TYPES[ty as usize]);
                    }
                    bad += 1;
                }
            }
            d.dev.destroy_pipeline(pipe, None);
            d.dev.destroy_shader_module(module, None);
            d.dev.destroy_pipeline_layout(layout, None);
            for b in [tab, pairs, out] {
                d.free_buf(b);
            }
            assert_eq!(bad, 0, "{bad} of {} descriptors the card built differ from the driver's", cases.len());
        }
    }
}
