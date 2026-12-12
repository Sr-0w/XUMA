//! The image blocks at the card's limit, on the real device: with the budget capped, images fill
//! the blocks the cap holds; some end behind a submission the GPU has not completed; the next
//! image waits for that submission, takes the memory that came back and passes no limit. Without
//! anything retiring, the allocation is made past the limit and said (the image is needed).
//! Exit code 0 when every check holds.

use std::sync::Arc;

use ash::vk;
use frame::d3d::ResourceDesc;
use frame::texture::{TexKey, TextureInfo};
use xuma_render::gpu::Gpu;
use xuma_render::images::Images;

fn info(id: u64) -> TextureInfo {
    // 4096 x 4096 RGBA8, one level: 64 MiB, the largest image that shares a block.
    let desc = ResourceDesc { dimension: 3, alignment: 0, width: 4096, height: 4096, depth_or_array: 1, mips: 1, format: 28, samples: 1, quality: 0, layout: 1, flags: 0 };
    TextureInfo::build(TexKey::Object(id), desc, Some(0x3_0000_0000), None, 0).expect("texture info")
}

fn main() {
    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Gpu::new(mem.clone());
    let books = umem::budget::for_device(g.dev.handle()).expect("the device's books");
    let mut tl = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
    // SAFETY: object creation on a live device.
    let timeline = unsafe { g.dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl), None) }.expect("timeline");
    let mut images = Images::default();
    images.set_timeline(timeline);
    let mut failures = 0;
    let mut check = |ok: bool, what: &str| {
        println!("{} {what}", if ok { "ok  " } else { "FAIL" });
        failures += u32::from(!ok);
    };

    // Two blocks' worth of images, then the cap right above what the card holds now.
    for id in 1..=8 {
        images.make(&g, id, info(id)).expect("image");
    }
    check(images.stats.blocks == 2, "eight 64 MiB images take two 256 MiB blocks");
    let held = books.held_on(umem::Kind::Vram);
    books.set_cap(umem::Kind::Vram, Some(held + (64 << 20)));
    let overruns = books.report().overruns;

    // Four of them end behind submission 1, which the GPU has not completed; it completes
    // 150 ms from now (the timeline signalled as the queue would).
    for id in [1, 3, 5, 7] {
        images.gone(id, 1);
    }
    let dev = g.dev.clone();
    let signal = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(150));
        // SAFETY: a timeline semaphore of this device, signalled forward.
        unsafe { dev.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(timeline).value(1)) }.expect("signal");
    });
    // The blocks are full and a third does not fit the cap: the ninth image waits for the GPU
    // and takes what came back.
    let t0 = std::time::Instant::now();
    images.make(&g, 9, info(9)).expect("image");
    let waited = t0.elapsed();
    signal.join().expect("signal thread");
    check(images.stats.limit_waits == 1 && waited >= std::time::Duration::from_millis(100), "the image at the limit waits for the submission its room is behind");
    check(images.stats.blocks == 2 && images.stats.limit_overruns == 0, "it takes the memory that came back: no third block");
    check(books.report().overruns == overruns, "the budget saw no allocation past the limit");
    for id in 10..=12 {
        images.make(&g, id, info(id)).expect("image");
    }
    check(images.stats.blocks == 2 && images.stats.limit_waits == 1, "the three other ranges are taken without a wait");

    // Nothing retiring and the blocks full: the allocation is made past the limit, and said.
    images.make(&g, 13, info(13)).expect("image");
    check(images.stats.blocks == 3 && images.stats.limit_overruns == 1 && books.report().overruns == overruns + 1, "with nothing to wait for, the block is made past the limit and counted");

    // Everything ends; the blocks go back but one.
    for id in [2, 4, 6, 8, 9, 10, 11, 12, 13] {
        images.gone(id, 2);
    }
    // SAFETY: as above.
    unsafe { g.dev.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(timeline).value(2)) }.expect("signal");
    images.completed(&g, 2);
    check(images.stats.blocks == 1 && images.stats.block_bytes_used == 0, "all ended and completed: one empty block kept");
    books.set_cap(umem::Kind::Vram, None);
    println!("{failures} failure(s)");
    std::process::exit(i32::from(failures != 0));
}
