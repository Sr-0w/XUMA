//! The title's frame shown in its own window: a Win32 surface on the title's HWND (handed over by
//! the PE side), a swapchain made again when the window's size changes, and per present one blit
//! of the title's present image (in `GENERAL`) to the swapchain image, scaled, on the render
//! queue after the frame's work.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

use crate::gpu::Gpu;

/// The title's window (an HWND; 0 until the PE side names it).
static WINDOW: AtomicU64 = AtomicU64::new(0);

/// The PE side named the title's window.
pub fn set_window(hwnd: u64) {
    WINDOW.store(hwnd, Relaxed);
}

#[cfg(windows)]
fn client_size(hwnd: u64) -> Option<(u32, u32)> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetClientRect, IsIconic, IsWindow};
    let h = hwnd as usize as windows_sys::Win32::Foundation::HWND;
    let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    // SAFETY: plain window queries on a handle the PE side named.
    let ok = unsafe { IsWindow(h) != 0 && IsIconic(h) == 0 && GetClientRect(h, &mut r) != 0 };
    let (w, ht) = ((r.right - r.left) as i64, (r.bottom - r.top) as i64);
    (ok && w > 0 && ht > 0).then_some((w as u32, ht as u32))
}

#[cfg(not(windows))]
fn client_size(_hwnd: u64) -> Option<(u32, u32)> {
    None
}

struct Chain {
    hwnd: u64,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    extent: vk::Extent2D,
    /// Per swapchain image: the semaphore its blit signals for the present.
    done: Vec<vk::Semaphore>,
    /// Acquire semaphores, used in turn.
    acquire: Vec<vk::Semaphore>,
    next: usize,
}

/// Presents shown and refused (rule 5).
#[derive(Clone, Copy, Debug, Default)]
pub struct PresentStats {
    pub shown: u64,
    pub no_window: u64,
    pub no_image: u64,
    pub errors: u64,
    pub chains: u64,
}

pub struct Presenter {
    surface_fns: ash::khr::surface::Instance,
    #[cfg(windows)]
    win32: ash::khr::win32_surface::Instance,
    swap: ash::khr::swapchain::Device,
    chain: Option<Chain>,
    pub stats: PresentStats,
}

impl Presenter {
    pub fn new(g: &Gpu) -> Self {
        let entry = umem::load_entry().expect("the Vulkan loader umem already loaded");
        Self {
            surface_fns: ash::khr::surface::Instance::new(&entry, &g.instance),
            #[cfg(windows)]
            win32: ash::khr::win32_surface::Instance::new(&entry, &g.instance),
            swap: ash::khr::swapchain::Device::new(&g.instance, &g.dev),
            chain: None,
            stats: PresentStats::default(),
        }
    }

    /// The swapchain for the current window and size (made, or made again).
    fn chain(&mut self, g: &Gpu) -> Option<&mut Chain> {
        let hwnd = WINDOW.load(Relaxed);
        let Some((w, h)) = client_size(hwnd) else {
            self.stats.no_window += 1;
            return None;
        };
        let stale = self.chain.as_ref().is_none_or(|c| c.hwnd != hwnd || c.extent.width != w || c.extent.height != h);
        if stale {
            self.drop_chain(g);
            match self.make_chain(g, hwnd, w, h) {
                Ok(c) => {
                    self.chain = Some(c);
                    self.stats.chains += 1;
                }
                Err(_) => {
                    self.stats.errors += 1;
                    return None;
                }
            }
        }
        self.chain.as_mut()
    }

    #[cfg(windows)]
    fn make_chain(&self, g: &Gpu, hwnd: u64, w: u32, h: u32) -> Result<Chain, String> {
        let e = |x: vk::Result| format!("vulkan: {x}");
        // SAFETY: object creation on live instance and device, from a valid window.
        unsafe {
            let hinstance = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null());
            let ci = vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinstance as isize).hwnd(hwnd as isize);
            let surface = self.win32.create_win32_surface(&ci, None).map_err(e)?;
            if !self.surface_fns.get_physical_device_surface_support(g.pdev, g.family, surface).unwrap_or(false) {
                self.surface_fns.destroy_surface(surface, None);
                return Err("the render queue cannot present to this window".into());
            }
            let caps = self.surface_fns.get_physical_device_surface_capabilities(g.pdev, surface).map_err(e)?;
            let formats = self.surface_fns.get_physical_device_surface_formats(g.pdev, surface).map_err(e)?;
            let format = formats
                .iter()
                .find(|f| f.format == vk::Format::B8G8R8A8_UNORM && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
                .copied()
                .unwrap_or(formats[0]);
            let modes = self.surface_fns.get_physical_device_surface_present_modes(g.pdev, surface).map_err(e)?;
            // FIFO: the title paces its frames on our fences; no tearing.
            let mode = if modes.contains(&vk::PresentModeKHR::FIFO) { vk::PresentModeKHR::FIFO } else { modes[0] };
            let extent = vk::Extent2D { width: w.clamp(caps.min_image_extent.width, caps.max_image_extent.width.max(1)), height: h.clamp(caps.min_image_extent.height, caps.max_image_extent.height.max(1)) };
            let count = (caps.min_image_count + 1).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
            let sci = vk::SwapchainCreateInfoKHR::default()
                .surface(surface)
                .min_image_count(count)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(mode)
                .clipped(true);
            let swapchain = self.swap.create_swapchain(&sci, None).map_err(e)?;
            let images = self.swap.get_swapchain_images(swapchain).map_err(e)?;
            let sem = || g.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None);
            let done = images.iter().map(|_| sem()).collect::<Result<Vec<_>, _>>().map_err(e)?;
            let acquire = (0..images.len() + 1).map(|_| sem()).collect::<Result<Vec<_>, _>>().map_err(e)?;
            Ok(Chain { hwnd, surface, swapchain, images, extent, done, acquire, next: 0 })
        }
    }

    #[cfg(not(windows))]
    fn make_chain(&self, _g: &Gpu, _hwnd: u64, _w: u32, _h: u32) -> Result<Chain, String> {
        Err("no presentation outside Windows yet".into())
    }

    fn drop_chain(&mut self, g: &Gpu) {
        if let Some(c) = self.chain.take() {
            // SAFETY: the device is idle with respect to the chain once its queue is.
            unsafe {
                let _ = g.dev.device_wait_idle();
                c.done.iter().chain(c.acquire.iter()).for_each(|&s| g.dev.destroy_semaphore(s, None));
                self.swap.destroy_swapchain(c.swapchain, None);
                self.surface_fns.destroy_surface(c.surface, None);
            }
        }
    }

    /// Acquires a swapchain image and records the blit of `src` (`GENERAL`, `src_extent`) into
    /// `cb` (`src_rect`: the part of it shown); returns what the submission waits for and signals and what `finish` presents.
    pub fn record(&mut self, g: &Gpu, cb: vk::CommandBuffer, src: vk::Image, src_rect: vk::Rect2D, src_aspect: vk::ImageAspectFlags) -> Option<Shown> {
        let src_extent = src_rect.extent;
        let swap = self.swap.clone();
        let chain = self.chain(g)?;
        let acquire = chain.acquire[chain.next];
        chain.next = (chain.next + 1) % chain.acquire.len();
        // SAFETY: the swapchain and semaphore are alive.
        let index = match unsafe { swap.acquire_next_image(chain.swapchain, u64::MAX, acquire, vk::Fence::null()) } {
            Ok((i, _)) => i,
            Err(_) => {
                self.stats.errors += 1;
                self.chain_stale();
                return None;
            }
        };
        let dst = chain.images[index as usize];
        let extent = chain.extent;
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let to_dst = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::BLIT | vk::PipelineStageFlags2::CLEAR)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(dst)
            .subresource_range(range);
        let src_ready = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
        let to_present = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::BLIT)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::NONE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .image(dst)
            .subresource_range(range);
        // The picture keeps its aspect ratio (present_fit.rs); the window around it is black.
        let fit = crate::present_fit::letterbox(src_extent, extent);
        let bars = fit.extent != extent;
        let blit = vk::ImageBlit {
            src_subresource: vk::ImageSubresourceLayers { aspect_mask: src_aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 },
            src_offsets: [vk::Offset3D { x: src_rect.offset.x, y: src_rect.offset.y, z: 0 }, vk::Offset3D { x: src_rect.offset.x + src_extent.width as i32, y: src_rect.offset.y + src_extent.height as i32, z: 1 }],
            dst_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
            dst_offsets: [vk::Offset3D { x: fit.offset.x, y: fit.offset.y, z: 0 }, vk::Offset3D { x: fit.offset.x + fit.extent.width as i32, y: fit.offset.y + fit.extent.height as i32, z: 1 }],
        };
        // SAFETY: recording into the caller's command buffer; both images are alive.
        unsafe {
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&src_ready)).image_memory_barriers(std::slice::from_ref(&to_dst)));
            if bars {
                g.dev.cmd_clear_color_image(cb, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &[range]);
                // The blit writes after the clear (both transfers on the same image).
                let after_clear = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::CLEAR).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE).dst_stage_mask(vk::PipelineStageFlags2::BLIT).dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE);
                g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&after_clear)));
            }
            g.dev.cmd_blit_image(cb, src, vk::ImageLayout::GENERAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[blit], vk::Filter::LINEAR);
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_present)));
        }
        Some(Shown { swapchain: chain.swapchain, index, acquire, done: chain.done[index as usize] })
    }

    /// Presents what `record` acquired, once its submission is queued.
    pub fn finish(&mut self, queue: vk::Queue, s: &Shown) {
        let sw = [s.swapchain];
        let idx = [s.index];
        let wait = [s.done];
        let pi = vk::PresentInfoKHR::default().wait_semaphores(&wait).swapchains(&sw).image_indices(&idx);
        // SAFETY: the swapchain and semaphore are alive; the queue is the render queue.
        match unsafe { self.swap.queue_present(queue, &pi) } {
            Ok(_) => self.stats.shown += 1,
            Err(_) => {
                self.stats.errors += 1;
                self.chain_stale();
            }
        }
    }

    /// The next present makes the chain again (out of date, lost surface).
    fn chain_stale(&mut self) {
        if let Some(c) = self.chain.as_mut() {
            c.extent = vk::Extent2D::default();
        }
    }
}

/// An acquired swapchain image waiting for its present.
pub struct Shown {
    pub swapchain: vk::SwapchainKHR,
    pub index: u32,
    pub acquire: vk::Semaphore,
    pub done: vk::Semaphore,
}
