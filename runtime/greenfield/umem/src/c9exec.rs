//! Contract C9.4, the reference a direct-mode record is checked against: the words a heap slot held
//! at the title's Execute. The console's GPU reads a slot when it executes the work, so a record the
//! title fills after recording a call and before its Execute is what the work reads, on the console
//! as with direct descriptors. boxon-gpu-vk (`record::c9_check_execute`, on the title's thread, after
//! the heaps are brought up to date) notes the slots whose words changed since the call; vkback
//! (`slotstable.rs`) counts a record that differs at completion from both the call's and the Execute's
//! words as rewritten under work in flight, and one equal to the Execute's as filled before it.

use std::collections::HashMap;
use std::sync::Mutex;

static AT_EXECUTE: Mutex<Option<HashMap<u64, [u32; 3]>>> = Mutex::new(None);

/// Slot `slot` held `words` at an Execute that runs work recorded with other words.
pub fn note(slot: u64, words: [u32; 3]) {
    AT_EXECUTE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(slot, words);
}

/// The words slot `slot` held at the last Execute that found it changed since a call, if any.
pub fn at_execute(slot: u64) -> Option<[u32; 3]> {
    AT_EXECUTE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&slot).copied())
}
