//! The image blocks at the card's limit, on the real device: with the budget capped, images fill
//! the blocks the cap holds; some end behind a submission the GPU has not completed; the next
//! images take their block ranges at once (no wait; their first use is ordered after the
//! submitted work) and pass no limit. With nothing to take, the image is put off (never made past
//! the limit) and made at a later submission once memory came back.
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
    // (Submission 2 is the last: the ended images below wait for 1 and 2.)
    images.set_submitted(2);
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

    // Four of them end behind submission 1, which the GPU has not completed.
    for id in [1, 3, 5, 7] {
        images.gone(id, 1);
    }
    // The blocks are full and a third does not fit the cap: the ninth image takes a range of an
    // ended image at once, without waiting for the GPU.
    let t0 = std::time::Instant::now();
    images.make(&g, 9, info(9)).expect("image");
    let took = t0.elapsed();
    check(images.get(9).is_some() && images.stats.reused_early.0 == 1 && took < std::time::Duration::from_millis(50), "the image at the limit takes the range of an ended image without a wait");
    check(images.take_reused(), "its owner is told to order its first use after the submitted work");
    check(images.stats.blocks == 2 && books.report().overruns == overruns, "no third block, no allocation past the limit");
    for id in 10..=12 {
        images.make(&g, id, info(id)).expect("image");
    }
    check((10..=12).all(|id| images.get(id).is_some()) && images.stats.blocks == 2, "the three other ranges are taken too");

    // Nothing left to take and the blocks full: put off, never made past the limit.
    images.make(&g, 13, info(13)).expect("put off is no error");
    check(images.get(13).is_none() && images.waits(13) && images.stats.put_off == 1 && images.stats.blocks == 2 && books.report().overruns == overruns, "with nothing to take, the image is put off within the limit");
    images.retry_put_off(&g);
    check(images.get(13).is_none() && images.stats.put_off == 1, "nothing came back: it is not tried again");

    // Image 2 ends behind submission 2; the GPU passes 1 and 2: its range comes back, and the
    // image put off is made in it at the next submission.
    images.gone(2, 2);
    // SAFETY: a timeline semaphore of this device, signalled forward as the queue would.
    unsafe { g.dev.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(timeline).value(2)) }.expect("signal");
    images.retry_put_off(&g);
    let (named, _) = images.take_named();
    check(images.get(13).is_some() && named.contains(&13) && images.stats.put_off_made == 1 && images.stats.blocks == 2 && books.report().overruns == overruns, "memory back: the image put off is made, within the limit, and handed to its owner");

    // Everything ends; the blocks go back but one.
    for id in [4, 6, 8, 9, 10, 11, 12, 13] {
        images.gone(id, 2);
    }
    images.completed(&g, 2);
    check(images.stats.blocks == 1 && images.stats.block_bytes_used == 0, "all ended and completed: one empty block kept");
    books.set_cap(umem::Kind::Vram, None);

    // A texture declared is not made (no memory) until a view names it; one that ends before
    // is never made.
    let (made, held) = (images.stats.made, books.held(umem::budget::Account::TextureCopy));
    images.declare(20, info(20), 0);
    images.declare(21, info(21), 0);
    check(images.get(20).is_none() && images.waits(20) && images.stats.made == made && books.held(umem::budget::Account::TextureCopy) == held, "a declared texture has no image and no memory");
    images.gone(21, 2);
    check(!images.waits(21) && !images.ensure(&g, 21), "a declared texture that ended is never made");
    let view = images.view(&g, 20, true, None);
    let (named, errors) = images.take_named();
    check(view.is_some() && images.get(20).is_some() && named == [20] && errors.is_empty() && images.stats.made_when_named == 1, "its first view makes it, and the owner is told once");
    let mut fresh = Vec::new();
    images.take_new(u64::MAX, &mut fresh);
    check(fresh.iter().any(|f| f.0 == 20) && images.take_named().0.is_empty(), "it is filled with the next submission's fresh images");

    // No descriptor outlives its image (docs/xuma/resource-lifetime.md). A view of an image is
    // written to a view-table entry's slot (10,000 times: the title writes its tables again and
    // again) and to an inline slot its owner takes back before the image ends.
    use xuma_render::heap::{Heap, VIEWS_AT};
    let heap = Arc::new(Heap::new(&g).expect("heap"));
    images.set_heap(heap.clone());
    images.set_submitted(4);
    let (entry, inline) = (VIEWS_AT + 5, VIEWS_AT + vkshader::emit::VIEW_ENTRIES + 5);
    images.make(&g, 30, info(30)).expect("image");
    let Some(xuma_render::images::TexView::View(v)) = images.view(&g, 30, true, None) else { panic!("view") };
    for _ in 0..10_000 {
        let _ = heap.image_view(&g, entry, true, v, vk::ImageLayout::GENERAL);
        images.shown(30, entry);
    }
    let _ = heap.image_view(&g, inline, true, v, vk::ImageLayout::GENERAL);
    images.shown(30, inline);
    check(heap.shows(entry) == Some(v) && heap.shows(inline) == Some(v), "the heap knows the view each slot shows");
    let _ = heap.null_view(inline);
    // It ends behind submission 3; 4 is submitted too.
    images.gone(30, 3);
    let (destroyed, stale) = (images.stats.destroyed, images.stats.stale_descriptors);
    images.completed(&g, 2);
    check(heap.shows(entry) == Some(v) && images.stats.destroyed == destroyed, "while its own work runs, its descriptor and the image stay");
    images.completed(&g, 3);
    check(heap.shows(entry).is_none() && images.stats.stale_descriptors == stale + 1 && images.stats.stale_inline == 0, "its own work done: the one slot that still showed it reads null, counted once");
    check(images.stats.destroyed == destroyed && images.retiring() == 1, "the image waits for the work submitted before its descriptor was made null");
    images.completed(&g, 4);
    check(images.stats.destroyed == destroyed + 1 && images.retiring() == 0, "that work done: the image is destroyed");

    // An image no slot shows any more is destroyed when its own work is done; its attachment
    // views go with it.
    images.make(&g, 31, info(31)).expect("image");
    let Some(xuma_render::images::TexView::View(v)) = images.view(&g, 31, true, None) else { panic!("view") };
    let _ = heap.image_view(&g, entry, true, v, vk::ImageLayout::GENERAL);
    images.shown(31, entry);
    let _ = heap.null_view(entry);
    let image = images.get(31).expect("image").image;
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
    let ci = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R8G8B8A8_UNORM).subresource_range(range).push_next(&mut usage);
    // SAFETY: object creation on a live device; the image is alive.
    let extra = unsafe { g.dev.create_image_view(&ci, None) }.expect("view");
    check(images.attach(31, extra) && !images.attach(999, extra), "a view made of an image is the image's; of no image, the caller's");
    images.set_submitted(9);
    images.gone(31, 5);
    let (destroyed, stale) = (images.stats.destroyed, images.stats.stale_images);
    images.completed(&g, 5);
    check(images.stats.destroyed == destroyed + 1 && images.stats.stale_images == stale, "an image no slot shows is destroyed when its own work is done, whatever is in flight");
    println!("{failures} failure(s)");
    std::process::exit(i32::from(failures != 0));
}
