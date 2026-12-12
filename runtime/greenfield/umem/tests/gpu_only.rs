//! GPU-only title memory in native VRAM (umem `commit_gpu_only`; protection.rs `Placement::GpuOnly`),
//! through umem's real path, without the title: GPU write then GPU read through the window, an alias
//! at a second title address (one VRAM page), a remap at the same address, our own write through the
//! BAR, the VRAM books, no host import, and the refusal of a CPU view. GPU test
//! (docs/xuma/umem-conformance-study.md).
mod common;
use ash::vk;
use common::*;
use umem::*;

fn device_local(h: &Harness, at: usize) -> bool {
    let (_, _, _, ty) = h.mem.memory_of(at).expect("memory behind the address");
    let mp = unsafe { h.mem.instance().get_physical_device_memory_properties(h.mem.physical_device()) };
    mp.memory_types[ty as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
}

#[test]
fn gpu_only_title_memory_is_one_vram_page_per_title_page() {
    let h = harness(small_cfg());
    let len = 4 * MIB;
    let w = window_low(16 * MIB);
    let (gpu, alias, host) = (w, w + 4 * MIB as usize, w + 8 * MIB as usize);
    let books = budget::for_device(h.mem.device().handle()).expect("umem's device is booked");

    // A host-visible title commit to read results back with the CPU.
    let back = h.mem.commit(Kind::GttCached, host, len).unwrap();

    // The protection word decides it: CPU no access, GPU read-write.
    assert_eq!(protection::placement(0x2001), Some(Placement::GpuOnly));
    let imports = Memory::host_imports();
    let vram_before = books.held_on(Kind::Vram);
    let chunks_before = books.held(budget::Account::Chunk(Kind::Vram));
    let a = h.mem.commit_gpu_only(gpu, len).unwrap();
    println!("  GPU-only block {} at {gpu:#x}: kind {:?}, device address {:#x}", a.id, a.kind, a.device_address());
    assert_eq!(Memory::host_imports(), imports, "no host import for GPU-only memory");
    assert!(h.mem.is_native(gpu, len), "the range is native VRAM");
    assert!(device_local(&h, gpu), "its memory type is device-local");
    assert_eq!(a.device_address(), h.mem.device_bias() + gpu as u64, "bound at bias + a");
    let vram_after = books.held_on(Kind::Vram);
    let chunks_after = books.held(budget::Account::Chunk(Kind::Vram));
    println!("  VRAM heap booked {} -> {} MiB; account Chunk(Vram) {} -> {} MiB", vram_before >> 20, vram_after >> 20, chunks_before >> 20, chunks_after >> 20);
    assert!(vram_after >= vram_before + len, "booked on the device-local heap");
    assert!(chunks_after >= chunks_before + len, "booked to umem's VRAM chunk account");

    // GPU write, then GPU read, through the window; the CPU checks the copy.
    h.fill(gpu, len, 0x0A0A_0001);
    h.copy(gpu, host, len);
    unsafe {
        for i in (0..(len / 4) as usize).step_by(1021) {
            assert_eq!(rd(host + 4 * i), 0x0A0A_0001, "GPU write -> GPU read, word {i}");
        }
    }

    // An alias: the block's second MiB shown for the GPU at another title address: one VRAM page.
    h.mem.view_gpu_only(&a, MIB, MIB, alias).unwrap();
    assert_eq!(Memory::host_imports(), imports, "an alias imports nothing");
    let (m1, o1, _, _) = h.mem.memory_of(gpu + MIB as usize).unwrap();
    let (m2, o2, _, _) = h.mem.memory_of(alias).unwrap();
    assert_eq!((m1, o1), (m2, o2), "both addresses name the same VRAM page");
    h.fill(alias, MIB, 0x0B0B_0002);
    h.copy(gpu + MIB as usize, host, MIB);
    unsafe {
        for i in (0..(MIB / 4) as usize).step_by(509) {
            assert_eq!(rd(host + 4 * i), 0x0B0B_0002, "written at the alias, read at the first address, word {i}");
        }
    }
    h.mem.unview(alias, MIB).unwrap();

    // Our own write through the BAR (DirectStorage destinations), read by the GPU.
    let data: Vec<u8> = (0..65536u32).map(|i| (i * 7) as u8).collect();
    match h.mem.write_native(gpu + 2 * MIB as usize, &data) {
        Ok(()) => {
            h.copy(gpu + 2 * MIB as usize, host, data.len() as u64);
            let got = unsafe { std::slice::from_raw_parts(host as *const u8, data.len()) };
            assert_eq!(got, &data[..], "our write through the BAR, read by the GPU");
            println!("  write through the BAR: equal");
        }
        Err(e) => println!("  write through the BAR: not available ({e}): no host-visible device-local type"),
    }

    // No CPU view: CPU access and a CPU alias are refused (rule 32), the GPU keeps its view.
    assert!(h.mem.protect(gpu, len, Prot::ReadWrite).is_err(), "CPU access over GPU-only memory is refused");
    assert!(h.mem.view(&a, 0, MIB, alias).is_err(), "a CPU view of GPU-only memory is refused");

    // A remap: the block goes, a new one at the same address; same device address, new page.
    let da = h.mem.gpu_address_of(gpu).unwrap().2;
    let (old_mem, _, _, _) = h.mem.memory_of(gpu).unwrap();
    h.mem.decommit(&a).unwrap();
    let b = h.mem.commit_gpu_only(gpu, len).unwrap();
    assert_eq!(h.mem.gpu_address_of(gpu).unwrap().2, da, "the device address stays");
    let (new_mem, _, _, _) = h.mem.memory_of(gpu).unwrap();
    println!("  remap: memory {:#x} -> {:#x}", vk::Handle::as_raw(old_mem), vk::Handle::as_raw(new_mem));
    h.fill(gpu, len, 0x0C0C_0003);
    h.copy(gpu, host, len);
    unsafe {
        for i in (0..(len / 4) as usize).step_by(1021) {
            assert_eq!(rd(host + 4 * i), 0x0C0C_0003, "after the remap, word {i}");
        }
    }
    assert_eq!(Memory::host_imports(), imports, "still no host import");
    let s = h.mem.stats();
    assert!(s.gpu_only_commits >= 2 && s.gpu_only_bytes >= 2 * len);
    h.mem.decommit(&b).unwrap();
    h.mem.decommit(&back).unwrap();
}
