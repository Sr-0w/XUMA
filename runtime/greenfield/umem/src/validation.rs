//! `XUMA_VK_VALIDATION` (diagnostics): the device made under the Khronos validation layer, every
//! message it gives counted and each distinct one (by its VUID) logged once, with the Rust frames
//! of the call that broke it.
//!
//! The value is a comma list of independent checks: `core` (core validation: object, state and
//! parameter rules), `sync` (synchronization validation), `gpuav` (GPU-assisted validation: what
//! shaders and the GPU read, out-of-bounds buffer device addresses and descriptors). Each alone
//! turns the others off (one mode per run keeps each run's cost and findings apart); `core,sync`
//! and so on combine them. An unknown word refuses the start. The layer must be where the loader
//! finds it: `VK_ADD_LAYER_PATH=<folder of VkLayer_khronos_validation.json>`, with its settings
//! extension (no silent run with other checks than asked). Off (unset or `0`): nothing changes.
//!
//! Every message counts, per message id (the layer's own duplicate limit is off); the renderer's
//! report gives [`summary`] (`docs/xuma/vk-conformance.md`).

use ash::vk;
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub const LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";
const LAYER_SETTINGS: &CStr = c"VK_EXT_layer_settings";

/// What the switch asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mode {
    pub core: bool,
    pub sync: bool,
    pub gpuav: bool,
}

/// The switch, read once (None: off; an unreadable value is refused where the instance is made).
pub fn requested() -> Option<Mode> {
    switch().as_ref().ok().copied().flatten()
}

/// The switch as read: an unreadable value is an error (the instance is not made).
pub(crate) fn checked() -> Result<Option<Mode>, String> {
    switch().clone()
}

fn switch() -> &'static Result<Option<Mode>, String> {
    static MODE: std::sync::OnceLock<Result<Option<Mode>, String>> = std::sync::OnceLock::new();
    MODE.get_or_init(|| parse(&std::env::var("XUMA_VK_VALIDATION").unwrap_or_default()))
}

fn parse(v: &str) -> Result<Option<Mode>, String> {
    let v = v.trim();
    if v.is_empty() || v == "0" {
        return Ok(None);
    }
    let mut m = Mode::default();
    for w in v.split(',').map(str::trim) {
        match w {
            "core" | "1" => m.core = true,
            "sync" => m.sync = true,
            "gpuav" => m.gpuav = true,
            _ => return Err(format!("XUMA_VK_VALIDATION={v}: `{w}` is not core, sync or gpuav")),
        }
    }
    Ok(Some(m))
}

static ERRORS: AtomicU64 = AtomicU64::new(0);
static WARNINGS: AtomicU64 = AtomicU64::new(0);
/// Message id -> (its name, how many times).
static SEEN: Mutex<Option<HashMap<i32, (String, u64)>>> = Mutex::new(None);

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

/// Each distinct message so far with its count, the most frequent first.
pub fn counts() -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = SEEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(Vec::new(), |s| s.values().cloned().collect());
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v
}

/// The report's line part: `None` when the switch is off.
pub fn summary() -> Option<String> {
    requested().map(|m| {
        let each: Vec<String> = counts().iter().map(|(id, n)| format!("{id} x{n}")).collect();
        format!("vk validation ({m:?}): {} errors, {} warnings, {} distinct: {}", errors(), warnings(), distinct(), each.join(", "))
    })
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
    // SAFETY: null or NUL-terminated strings of the layer.
    let id = unsafe { d.message_id_name_as_c_str() }.map_or("?".into(), |c| c.to_string_lossy().into_owned());
    let first = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let e = seen.get_or_insert_with(HashMap::new).entry(d.message_id_number).or_insert_with(|| (id.clone(), 0));
        e.1 += 1;
        e.1 == 1
    };
    if first {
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
    // Without its settings extension the layer would run its defaults, not the checks asked.
    if !has(LAYER_SETTINGS) {
        return Err("the validation layer has no VK_EXT_layer_settings: XUMA_VK_VALIDATION cannot choose its checks".into());
    }
    exts.push(LAYER_SETTINGS.as_ptr());
    Ok(true)
}

/// The layer's settings for `mode` (static storage: they outlive instance creation).
pub(crate) fn settings(mode: Mode) -> [vk::LayerSettingEXT<'static>; 4] {
    static TRUE: [u8; 4] = 1u32.to_ne_bytes();
    static FALSE: [u8; 4] = 0u32.to_ne_bytes();
    let b = |on: bool| if on { &TRUE[..] } else { &FALSE[..] };
    let s = |name: &'static CStr, on: bool| {
        let mut x = vk::LayerSettingEXT::default().layer_name(LAYER).setting_name(name).ty(vk::LayerSettingTypeEXT::BOOL32).values(b(on));
        // (A BOOL32 setting counts values, not bytes.)
        x.value_count = 1;
        x
    };
    // (`validate_core` off still keeps the layer's parameter checks; the message limit off makes
    // the counts exact: this callback logs each id once itself.)
    [s(c"validate_core", mode.core), s(c"validate_sync", mode.sync), s(c"gpuav_enable", mode.gpuav), s(c"enable_message_limit", false)]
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

/// The messengers made by [`attach`], by instance handle: each destroyed by [`detach`] before its
/// instance (VUID-vkDestroyInstance-instance-00629).
#[allow(clippy::type_complexity)]
static MESSENGERS: std::sync::Mutex<Vec<(u64, ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>> = std::sync::Mutex::new(Vec::new());

/// The messenger for the whole run: it lives as long as the instance.
pub(crate) fn attach(entry: &ash::Entry, instance: &ash::Instance) {
    let du = ash::ext::debug_utils::Instance::new(entry, instance);
    // SAFETY: a live instance with the extension; the info is static data.
    match unsafe { du.create_debug_utils_messenger(&messenger_info(), None) } {
        Ok(m) => MESSENGERS.lock().unwrap_or_else(|e| e.into_inner()).push((vk::Handle::as_raw(instance.handle()), du, m)),
        Err(e) => eprintln!("vk validation: no messenger: {e}"),
    }
}

/// Destroys the messenger of `instance`, before the instance.
pub(crate) fn detach(instance: &ash::Instance) {
    let raw = vk::Handle::as_raw(instance.handle());
    // SAFETY: messengers of this live instance, destroyed once.
    MESSENGERS.lock().unwrap_or_else(|e| e.into_inner()).retain(|(i, du, m)| if *i == raw { unsafe { du.destroy_debug_utils_messenger(*m, None) }; false } else { true });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_its_list() {
        assert_eq!(parse(""), Ok(None));
        assert_eq!(parse("0"), Ok(None));
        let m = |core, sync, gpuav| Ok(Some(Mode { core, sync, gpuav }));
        assert_eq!(parse("1"), m(true, false, false));
        assert_eq!(parse("core"), m(true, false, false));
        assert_eq!(parse("sync"), m(false, true, false), "each mode alone: the others off");
        assert_eq!(parse(" gpuav "), m(false, false, true));
        assert_eq!(parse("core,sync,gpuav"), m(true, true, true));
        assert!(parse("sync,gpu").is_err(), "an unknown word refuses the start");
    }

    /// Each mode sets the layer's three checks as asked, and always lifts the duplicate limit.
    #[test]
    fn each_mode_sets_the_layers_checks() {
        let on = |s: &vk::LayerSettingEXT<'_>| unsafe { *s.p_values.cast::<u32>() } != 0;
        let named = |m: Mode| settings(m).iter().map(|s| (unsafe { CStr::from_ptr(s.p_setting_name) }.to_str().unwrap().to_owned(), on(s))).collect::<Vec<_>>();
        let sync = named(Mode { core: false, sync: true, gpuav: false });
        assert_eq!(sync, [("validate_core".into(), false), ("validate_sync".into(), true), ("gpuav_enable".into(), false), ("enable_message_limit".into(), false)]);
        assert!(settings(Mode::default()).iter().all(|s| s.value_count == 1 && s.ty == vk::LayerSettingTypeEXT::BOOL32));
    }
}
