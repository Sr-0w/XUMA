//! The render core's heap on the real device: makes umem's device, the heap, then writes a buffer
//! view, a constant view and a null view and checks the bytes each binding holds against the
//! descriptors the driver gives for the same data. Exit code 0 when every check holds.

use std::sync::Arc;
use std::time::Instant;

use ash::vk;
use xuma_render::gpu::{Gpu, Place};
use xuma_render::heap::{BufferClass, Heap, RAW_TWIN, VIEWS_AT};

fn main() {
    let t0 = Instant::now();
    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Gpu::new(mem);
    println!("device up in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let t1 = Instant::now();
    let heap = Heap::new(&g).expect("heap");
    println!(
        "heap made and nulled in {:.0} ms: resources {} MB, samplers {} KB, tables {} MB",
        t1.elapsed().as_secs_f64() * 1e3,
        heap.resources.size >> 20,
        heap.samplers.size >> 10,
        heap.tables.size >> 20
    );
    let target = g.buffer(umem::budget::Account::Other("xr probe"), 1 << 20, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER, Place::Device).expect("buffer");
    let mut failures = 0;
    let p = g.db_props;
    let ssbo_size = p.robust_storage_buffer_descriptor_size;
    let ubo_size = p.robust_uniform_buffer_descriptor_size;

    let driver = |ty: vk::DescriptorType, addr: u64, range: u64, n: usize| -> Vec<u8> {
        let ai = vk::DescriptorAddressInfoEXT::default().address(addr).range(range);
        let d = match ty {
            vk::DescriptorType::UNIFORM_BUFFER => vk::DescriptorDataEXT { p_uniform_buffer: &ai },
            _ => vk::DescriptorDataEXT { p_storage_buffer: &ai },
        };
        let mut out = vec![0u8; n];
        // SAFETY: the data outlives the call; the output has the type's size.
        unsafe { g.db.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(ty).data(d), &mut out) };
        out
    };
    let at = |binding: u32, i: u32, n: usize| -> Vec<u8> {
        // SAFETY: a host-visible coherent buffer; nothing writes it meanwhile.
        unsafe {
            let off = g.db.get_descriptor_set_layout_binding_offset(heap.sets[0], binding) + u64::from(i) * n as u64;
            std::slice::from_raw_parts(heap.resources.ptr.add(off as usize), n).to_vec()
        }
    };
    let mut check = |what: &str, ok: bool| {
        println!("{} {what}", if ok { "ok  " } else { "FAIL" });
        failures += usize::from(!ok);
    };

    // An SRV at a view-table entry: binding 4 and its raw twin, nothing in binding 6.
    let e = VIEWS_AT + 5;
    let _ = heap.buffer_view(&g, e, BufferClass::Srv, target.addr + 256, 4096, None, 4, 0x1234_5000);
    let want = driver(vk::DescriptorType::STORAGE_BUFFER, target.addr + 256, 4096, ssbo_size);
    check("SRV in binding 4", at(4, e, ssbo_size) == want);
    check("SRV's raw twin in binding 4", at(4, e + RAW_TWIN, ssbo_size) == want);
    // A CBV at the next entry: binding 6 and the raw twin.
    let _ = heap.buffer_view(&g, e + 1, BufferClass::Cbv, target.addr, 256, None, 0, 0);
    check("CBV in binding 6", at(6, e + 1, ubo_size) == driver(vk::DescriptorType::UNIFORM_BUFFER, target.addr, 256, ubo_size));
    check("CBV's raw twin in binding 4", at(4, e + 1 + RAW_TWIN, ssbo_size) == driver(vk::DescriptorType::STORAGE_BUFFER, target.addr, 256, ssbo_size));
    // The SRV's slot made null: binding 4 holds what a fresh null slot holds.
    let null4 = at(4, e + 100, ssbo_size);
    let _ = heap.null_view(e);
    check("a slot made null holds the null descriptor", at(4, e, ssbo_size) == null4);
    // A null constant buffer view (the API's null CBV: reads zero; the entry writer's
    // `constant` with address 0 makes the slot null): binding 6 holds the driver's null uniform
    // buffer descriptor, made from a null `pUniformBuffer` (robustness2 nullDescriptor), never
    // an address-0, range-0 one (VUID-VkDescriptorAddressInfoEXT-range-08940, -nullDescriptor-08938).
    let null_ubo = {
        let mut out = vec![0u8; ubo_size];
        // SAFETY: a null descriptor of the type's size; the device has nullDescriptor.
        unsafe { g.db.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::UNIFORM_BUFFER).data(vk::DescriptorDataEXT { p_uniform_buffer: std::ptr::null() }), &mut out) };
        out
    };
    let _ = heap.buffer_view(&g, e + 2, BufferClass::Cbv, target.addr, 256, None, 0, 0);
    let _ = heap.null_view(e + 2);
    check("a null CBV holds the driver's null uniform buffer descriptor", at(6, e + 2, ubo_size) == null_ubo);
    // Tables: stride word and address of the entry.
    // SAFETY: as above.
    let (stride, addr) = unsafe {
        let s = std::ptr::read_unaligned(heap.tables.ptr.add((e + 1) as usize * 4).cast::<u32>());
        let a = std::ptr::read_unaligned(heap.tables.ptr.add(xuma_render::heap::VIEW_ADDRESSES as usize + (e + 1) as usize * 8).cast::<u64>());
        (s, a)
    };
    check("a CBV has no title address in the tables", stride == 0 && addr == 0);

    // The chain the stream drives: a view-table entry naming a buffer resource, through the view
    // cache and the entry writer, lands as the heap descriptor of the resource's window address.
    {
        use frame::views::{View, ViewTable, VIEW_TAG};
        use xuma_render::entries::{BufferRes, EntryStats, EntryWriter, Resources};
        use xuma_render::views::{Lookup, ViewCache};
        let bias = g.mem.device_bias();
        let mut res = Resources::default();
        res.buffer_made(77, BufferRes { address: 0x40_0000, size: 1 << 16 });
        let mut table = ViewTable::default();
        // A raw SRV of the buffer from element 16 (64 bytes in), 256 elements.
        let srv = [39, 1, 0x1688, 0, 16, 0, 256, 0, 1, 0];
        table.entries.push((View::Shader { resource: 77, desc: Some(srv) }, 3));
        let mut cache = ViewCache::new(VIEWS_AT, 1 << 16, RAW_TWIN - 1 - 4096 - 1024, 1024);
        let mut stats = EntryStats::default();
        let mut images = xuma_render::images::Images::default();
        let mut w = EntryWriter { gpu: &g, heap: &heap, res: &res, images: &mut images, bias, align: 4, stats: &mut stats };
        cache.entry_changed(0, 3, &table.entries[0].0, &mut w);
        let got = cache.slot_of([VIEW_TAG, 0, 3], &table, 1, &mut w);
        check("the entry's slot is VIEWS_AT", got == Lookup::Slot(VIEWS_AT));
        let want = driver(vk::DescriptorType::STORAGE_BUFFER, 0x40_0000 + 64 + bias, 1024, ssbo_size);
        check("the entry's descriptor views the title window at the view's bytes", at(4, VIEWS_AT, ssbo_size) == want);
        check("one buffer made, nothing pending", stats.buffers == 1 && stats.resource_missing == 0);
        // A stale generation reads null and writes nothing.
        let mut w = EntryWriter { gpu: &g, heap: &heap, res: &res, images: &mut images, bias, align: 4, stats: &mut stats };
        check("a stale record reads null", cache.slot_of([VIEW_TAG, 0, 2], &table, 2, &mut w) == Lookup::Null);
    }

    g.destroy(target);
    heap.destroy(&g);
    println!("{} failure(s)", failures);
    std::process::exit(i32::from(failures != 0));
}
