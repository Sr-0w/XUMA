//! The renderer behind the title's event stream (vkback live), fed the events boxon-gpu-vk records
//! (vicrec format: kind, sequence, length, payload): closure D5 and A1. A process of its own: the
//! live loop starts threads (the watcher, the shader store) that keep umem's windows for the rest
//! of the process, which no other test of it could then reserve.

use std::sync::Arc;
use umem::{Config, Memory, MIB};
use vkback::dev::Dev;
use vkback::VulkanBackend;

/// The renderer as vkback-bridge makes it for the game (`Memory`, `Dev::from_umem`,
/// `TitleMemory`, `VulkanBackend::with_dev`), handed to a live loop.
fn live() -> vkback::live::Live {
    // SAFETY: no other thread of this process reads the environment yet.
    unsafe { std::env::set_var("VKB_NO_PIPELINE_CACHE", "1") };
    let cfg = Config { chunk_size: 16 * MIB, vram_headroom: 256 * MIB, full_features: true, log: Arc::new(|s| println!("    [log] {s}")), ..Default::default() };
    let mem = Arc::new(Memory::new(cfg).expect("Memory::new"));
    mem.start_bind_sender();
    let dev = Dev::from_umem(mem.clone()).expect("Dev::from_umem");
    let tm = vkback::tmem::TitleMemory::new(mem.clone());
    let dir = std::env::temp_dir().join(format!("xuma-live-contracts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tools = vkback::shader::Tools::live(None, dir.join("tr.sqlite"), dir.join("translate"), dir.join("probe"));
    let cfg = vkback::Config { tools, capture: dir.clone(), shaders: vec![], skip_upload: Default::default(), heap_slots: 4096, heap_addrs: Default::default() };
    let be = VulkanBackend::with_dev(cfg, dev, Some(tm)).expect("VulkanBackend::with_dev");
    vkback::live::Live::new(be, Box::new(|_| {}))
}

/// One CALL event: `entry` (boxon-gpu-vk record.rs `Entry`) on object `this`, `args` encoded.
fn call_event(seq: u64, entry: u16, this: u64, args: &[u8]) -> Vec<u8> {
    let mut payload = entry.to_le_bytes().to_vec();
    payload.extend_from_slice(&this.to_le_bytes());
    payload.extend_from_slice(args);
    let mut e = vec![1u8];
    e.extend_from_slice(&seq.to_le_bytes());
    e.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    e.extend_from_slice(&payload);
    e
}

/// Closure A1 (C6/C9.1): a queue's wait for a fence the title has not signalled, given up at the
/// next present, is a rule-32 error (before: a log line for value waits, nothing for fence waits).
#[test]
fn a1_a_fence_wait_given_up_at_a_present_is_loud() {
    const KIND: &str = "C6: a queue's fence wait was given up at a present (its dependency did not hold)";
    const WAIT: u16 = 102;
    const PRESENT: u16 = 103;
    let mut live = live();
    let (queue, fence) = (0x7100u64, 0x7200u64);
    let before = umem::loud::count(KIND);
    let mut events = vec![];
    let mut wait = fence.to_le_bytes().to_vec();
    wait.extend_from_slice(&5u64.to_le_bytes());
    events.extend(call_event(1, WAIT, queue, &wait));
    // Present: planes 0, no parameters (length u32::MAX: null), no resources.
    let mut present = 0u32.to_le_bytes().to_vec();
    present.extend_from_slice(&u32::MAX.to_le_bytes());
    present.extend_from_slice(&u32::MAX.to_le_bytes());
    events.extend(call_event(2, PRESENT, queue, &present));
    live.batch(&events);
    assert_eq!(umem::loud::count(KIND), before + 1, "A1: a fence wait given up at a present was not said aloud");
}
