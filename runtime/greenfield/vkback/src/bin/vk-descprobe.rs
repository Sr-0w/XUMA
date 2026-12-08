//! vk-descprobe: whether this driver's buffer descriptors (`VK_EXT_descriptor_buffer`,
//! `vkGetDescriptorEXT`) are a fixed template with the address and the size written into
//! fields, so the card can build them itself (pass B v2, `docs/xuma/pass-b.md`).
//!
//! For each buffer descriptor type the renderer uses, the descriptor of a base (address, size)
//! is taken, then each bit of the address and of the size is flipped alone: the descriptor bits
//! that change with it give the field. The model (template XOR the fields of the set bits) is
//! then checked against the driver on random (address, size) pairs. Calls only, no GPU work.
//!
//! Usage: `vk-descprobe [samples, default 2000]`.
use ash::vk;
use vkback::dev::Dev;

fn main() -> Result<(), String> {
    let samples: u32 = std::env::args().nth(1).map_or(2000, |s| s.parse().expect("samples"));
    let d = Dev::new()?;
    let dbx = ash::ext::descriptor_buffer::Device::new(&d.instance, &d.dev);
    let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    unsafe { d.instance.get_physical_device_properties2(d.phys, &mut p2) };
    let types = [
        ("storage buffer", vk::DescriptorType::STORAGE_BUFFER, props.storage_buffer_descriptor_size),
        ("uniform buffer", vk::DescriptorType::UNIFORM_BUFFER, props.uniform_buffer_descriptor_size),
        ("uniform texel buffer (R32_UINT)", vk::DescriptorType::UNIFORM_TEXEL_BUFFER, props.uniform_texel_buffer_descriptor_size),
        ("storage texel buffer (R32_UINT)", vk::DescriptorType::STORAGE_TEXEL_BUFFER, props.storage_texel_buffer_descriptor_size),
    ];
    println!("{}: descriptor sizes: storage {} uniform {} uniform texel {} storage texel {}", d.name, props.storage_buffer_descriptor_size, props.uniform_buffer_descriptor_size, props.uniform_texel_buffer_descriptor_size, props.storage_texel_buffer_descriptor_size);
    let get = |ty: vk::DescriptorType, size: usize, addr: u64, range: u64| -> Vec<u8> {
        let ai = vk::DescriptorAddressInfoEXT::default().address(addr).range(range).format(vk::Format::R32_UINT);
        let data = match ty {
            vk::DescriptorType::STORAGE_BUFFER => vk::DescriptorDataEXT { p_storage_buffer: &ai },
            vk::DescriptorType::UNIFORM_BUFFER => vk::DescriptorDataEXT { p_uniform_buffer: &ai },
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER => vk::DescriptorDataEXT { p_uniform_texel_buffer: &ai },
            _ => vk::DescriptorDataEXT { p_storage_texel_buffer: &ai },
        };
        let mut out = vec![0u8; size];
        unsafe { dbx.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(ty).data(data), &mut out) };
        out
    };
    let xor = |a: &[u8], b: &[u8]| a.iter().zip(b).map(|(x, y)| x ^ y).collect::<Vec<u8>>();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for (name, ty, size) in types {
        let size = size;
        // Base: an address on 256 bytes and a size on 4, both with every probed bit clear.
        let (a0, r0) = (0x1_0000_0000u64, 4u64);
        let base = get(ty, size, a0, r0);
        // Address bits 2..47 (aligned to 4) and size bits 2..31.
        let abits: Vec<(u32, Vec<u8>)> = (2..47).filter(|&b| a0 & (1 << b) == 0).map(|b| (b, xor(&get(ty, size, a0 | 1 << b, r0), &base))).collect();
        let rbits: Vec<(u32, Vec<u8>)> = (3..31).map(|b| (b, xor(&get(ty, size, a0, r0 | 1 << b), &base))).collect();
        let model = |addr: u64, range: u64| -> Vec<u8> {
            let mut m = base.clone();
            for (b, f) in &abits {
                if (addr ^ a0) >> b & 1 == 1 {
                    for (x, y) in m.iter_mut().zip(f) {
                        *x ^= y;
                    }
                }
            }
            for (b, f) in &rbits {
                if (range ^ r0) >> b & 1 == 1 {
                    for (x, y) in m.iter_mut().zip(f) {
                        *x ^= y;
                    }
                }
            }
            m
        };
        let mut bad = 0u32;
        let mut first = String::new();
        for _ in 0..samples {
            let addr = (next() & ((1u64 << 47) - 1) & !3) | a0;
            let range = ((next() as u32 as u64) & 0x7FFF_FFF8) | r0;
            let got = get(ty, size, addr, range);
            let want = model(addr, range);
            if got != want {
                bad += 1;
                if first.is_empty() {
                    first = format!("addr {addr:#x} range {range:#x}: driver {got:02x?} model {want:02x?}");
                }
            }
        }
        let fields: usize = abits.iter().chain(&rbits).filter(|(_, f)| f.iter().any(|&x| x != 0)).count();
        println!("{name}: {size} bytes; {fields} of {} probed bits move the descriptor; model against the driver on {samples} samples: {bad} mismatches {first}", abits.len() + rbits.len());
    }
    Ok(())
}
