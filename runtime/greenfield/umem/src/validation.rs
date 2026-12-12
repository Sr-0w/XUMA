//! `XUMA_VK_VALIDATION` (diagnostics): the device made under the Khronos validation layer, every
//! message it gives counted and each distinct one (by its VUID) logged once, with the Rust frames
//! of the call that broke it.
//!
//! The value is a comma list of what to validate: `1` or `core` (core checks only), `sync`
//! (synchronization validation too), `gpuav` (GPU-assisted validation too), e.g. `sync,gpuav`.
//! The layer must be where the loader finds it: `VK_ADD_LAYER_PATH=<folder of
//! VkLayer_khronos_validation.json>` (the switch enables it by name; without it the instance is
//! not made, said at start). Off (unset or `0`): nothing changes.
//!
//! The renderer's report gives [`errors`] and [`distinct`] (`docs/xuma/vk-conformance.md`).

use ash::vk;
use std::collections::HashSet;
use std::ffi::CStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub const LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";
const LAYER_SETTINGS: &CStr = c"VK_EXT_layer_settings";

/// What the switch asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mode {
    pub sync: bool,
    pub gpuav: bool,
}

/// The switch, read once (None: off).
pub fn requested() -> Option<Mode> {
    static MODE: std::sync::OnceLock<Option<Mode>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse(&std::env::var("XUMA_VK_VALIDATION").unwrap_or_default()))
}

fn parse(v: &str) -> Option<Mode> {
    let v = v.trim();
    if v.is_empty() || v == "0" {
        return None;
    }
    let mut m = Mode::default();
    for w in v.split(',').map(str::trim) {
        match w {
            "sync" => m.sync = true,
            "gpuav" => m.gpuav = true,
            _ => {}
        }
    }
    Some(m)
}

static ERRORS: AtomicU64 = AtomicU64::new(0);
static WARNINGS: AtomicU64 = AtomicU64::new(0);
static SEEN: Mutex<Option<HashSet<i32>>> = Mutex::new(None);

/// Error messages the layer gave so far.
pub fn errors() -> u64 {
    ERRORS.load(Ordering::Relaxed)
}

/// Warning messages the layer gave so far.
pub fn warnings() -> u64 {
    WARNINGS.load(Ordering::Relaxed)
}

/// Distinct messages (by message id) so far.
pub fn distinct() -> u64 {
    SEEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |s| s.len() as u64)
}

/// The report's line part: `None` when the switch is off.
pub fn summary() -> Option<String> {
    requested().map(|m| format!("vk validation ({m:?}): {} errors, {} warnings, {} distinct", errors(), warnings(), distinct()))
}

/// The Rust frames of ours in a backtrace (the call site of the broken call).
fn our_frames() -> String {
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    let mut out = Vec::new();
    for line in bt.lines() {
        let l = line.trim();
        // Function lines ("N: path::to::fn"), ours only, then their "at file:line" line.
        if let Some((_, f)) = l.split_once(": ") {
            if (f.starts_with("xuma") || f.starts_with("umem") || f.starts_with("vkback") || f.starts_with("frame::")) && !f.starts_with("umem::validation") {
                out.push(f.to_string());
            }
        } else if l.starts_with("at ") && !out.is_empty() && !out.last().is_some_and(|x: &String| x.starts_with("  at ")) {
            out.push(format!("  {l}"));
        }
        if out.len() >= 16 {
            break;
        }
    }
    if out.is_empty() { "  (no frame of ours: a submit or a layer thread)".into() } else { out.iter().map(|f| format!("    {f}")).collect::<Vec<_>>().join("\n") }
}

unsafe extern "system" fn callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    let error = severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR);
    if error {
        ERRORS.fetch_add(1, Ordering::Relaxed);
    } else {
        WARNINGS.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: the layer hands a valid structure for the call's duration.
    let Some(d) = (unsafe { data.as_ref() }) else { return vk::FALSE };
    let first = SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashSet::new).insert(d.message_id_number);
    if first {
        // SAFETY: null or NUL-terminated strings of the layer.
        let id = unsafe { d.message_id_name_as_c_str() }.map_or("?".into(), |c| c.to_string_lossy().into_owned());
        let msg = unsafe { d.message_as_c_str() }.map_or("".into(), |c| c.to_string_lossy().into_owned());
        let thread = std::thread::current().name().unwrap_or("?").to_string();
        eprintln!("vk validation {} [{id}] on thread {thread}: {msg}\n  call site:\n{}", if error { "ERROR" } else { "warning" }, our_frames());
    }
    vk::FALSE
}

/// The instance's layer, extensions and settings when the switch is on: checked present (an
/// error naming `VK_ADD_LAYER_PATH` otherwise). Returns whether the layer's settings extension
/// is there.
pub(crate) fn prepare(entry: &ash::Entry, exts: &mut Vec<*const std::ffi::c_char>) -> Result<bool, String> {
    // SAFETY: plain queries of the loader.
    let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
    if !layers.iter().any(|l| l.layer_name_as_c_str().is_ok_and(|n| n == LAYER)) {
        return Err("XUMA_VK_VALIDATION is set but the loader finds no VK_LAYER_KHRONOS_validation: set VK_ADD_LAYER_PATH to its folder".into());
    }
    // SAFETY: as above.
    let lexts = unsafe { entry.enumerate_instance_extension_properties(Some(LAYER)) }.unwrap_or_default();
    let has = |n: &CStr| lexts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|x| x == n));
    let dbg = ash::ext::debug_utils::NAME;
    if !exts.iter().any(|&p| unsafe { CStr::from_ptr(p) } == dbg) {
        exts.push(dbg.as_ptr());
    }
    let settings = has(LAYER_SETTINGS);
    if settings {
        exts.push(LAYER_SETTINGS.as_ptr());
    }
    Ok(settings)
}

/// The layer's settings for `mode` (static storage: they outlive instance creation).
pub(crate) fn settings(mode: Mode) -> [vk::LayerSettingEXT<'static>; 2] {
    static TRUE: [u8; 4] = 1u32.to_ne_bytes();
    static FALSE: [u8; 4] = 0u32.to_ne_bytes();
    let b = |on: bool| if on { &TRUE[..] } else { &FALSE[..] };
    let s = |name: &'static CStr, on: bool| {
        let mut x = vk::LayerSettingEXT::default().layer_name(LAYER).setting_name(name).ty(vk::LayerSettingTypeEXT::BOOL32).values(b(on));
        // (A BOOL32 setting counts values, not bytes.)
        x.value_count = 1;
        x
    };
    [s(c"validate_sync", mode.sync), s(c"gpuav_enable", mode.gpuav)]
}

/// The messenger's create info (chained into the instance's too, so creation is validated).
pub(crate) fn messenger_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    type S = vk::DebugUtilsMessageSeverityFlagsEXT;
    type T = vk::DebugUtilsMessageTypeFlagsEXT;
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(S::ERROR | S::WARNING)
        .message_type(T::VALIDATION | T::GENERAL)
        .pfn_user_callback(Some(callback))
}

/// The messenger for the whole run (kept: it lives as long as the instance).
pub(crate) fn attach(entry: &ash::Entry, instance: &ash::Instance) {
    let du = ash::ext::debug_utils::Instance::new(entry, instance);
    // SAFETY: a live instance with the extension; the info is static data.
    match unsafe { du.create_debug_utils_messenger(&messenger_info(), None) } {
        // (Never destroyed: it lives as long as the instance.)
        Ok(_) => {}
        Err(e) => eprintln!("vk validation: no messenger: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_its_list() {
        assert_eq!(parse(""), None);
        assert_eq!(parse("0"), None);
        assert_eq!(parse("1"), Some(Mode { sync: false, gpuav: false }));
        assert_eq!(parse("core"), Some(Mode::default()));
        assert_eq!(parse("sync,gpuav"), Some(Mode { sync: true, gpuav: true }));
        assert_eq!(parse(" gpuav "), Some(Mode { sync: false, gpuav: true }));
    }
}
