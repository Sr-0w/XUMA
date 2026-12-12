//! The device queue, shared by the renderer (either one), its submission thread and umem's copies
//! (vkback-bridge `gpu_run`, title threads).

use ash::{vk, Device};

/// Every submission to the device queue goes here. With umem owning the device, it waits for the
/// sparse binds queued before it and publishes the timeline value it signals, so umem's unbinds wait for
/// it (`umem::Memory::queue_submit`, the port of vkd3d-proton's sparse flush on the queue timeline,
/// command.c:26335-26385; xuma-gpu-vk tiles.rs keeps UpdateTileMappings on the queue for the same reason).
pub fn submit_on(dev: &Device, queue: vk::Queue, mem: Option<&umem::Memory>, cbs: &[vk::CommandBuffer], signal: Option<(vk::Semaphore, u64)>, fence: vk::Fence) -> ash::prelude::VkResult<()> {
    let _q = queue_lock();
    match mem {
        Some(m) => m.queue_submit(queue, cbs, signal, fence),
        None => {
            let (ss, sv) = match signal { Some((s, v)) => (vec![s], vec![v]), None => (vec![], vec![]) };
            let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sv);
            unsafe { dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(cbs).signal_semaphores(&ss).push_next(&mut tsi)], fence) }
        }
    }
}

/// The device queue is shared by vkback's renderer, its submission thread and umem's copies
/// (vkback-bridge `gpu_run`, title threads): Vulkan wants submissions to one queue serialised.
static QUEUE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Held while submitting to (or presenting on, or waiting idle for) the device queue.
pub fn queue_lock() -> std::sync::MutexGuard<'static, ()> {
    umem::lockwait::lock(&QUEUE).unwrap_or_else(|p| p.into_inner())
}
