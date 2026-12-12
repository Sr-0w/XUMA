//! The table of everything we implement.

use std::sync::LazyLock;

use crate::modules;

/// One function we implement, under the name the title imports (`#n` for an
/// ordinal).
#[derive(Debug, Clone, Copy)]
pub struct HleExport {
    pub name: &'static str,
    pub address: usize,
}

/// A group of implementations and the DLL names they answer for.
#[derive(Debug)]
pub struct HleModule {
    /// Human-readable name, e.g. "kernel".
    pub name: &'static str,
    /// Lower-case DLL names served. A trailing `*` matches a prefix, which
    /// covers versioned API sets (`api-ms-win-core-libraryloader-l1-2-0.dll`).
    pub dlls: &'static [&'static str],
    pub exports: Vec<HleExport>,
}

impl HleModule {
    pub fn serves(&self, dll: &str) -> bool {
        crate::host::allows_ascii_ci(self.dlls, dll)
    }
}

/// Declares an export whose Rust name equals the imported name.
#[macro_export]
macro_rules! hle_export {
    ($f:ident) => {
        $crate::HleExport {
            name: stringify!($f),
            address: $f as *const () as usize,
        }
    };
}

static REGISTRY: LazyLock<Vec<HleModule>> = LazyLock::new(modules::all);

/// All modules we implement.
pub fn registry() -> &'static [HleModule] {
    &REGISTRY
}

/// DLLs a module of ours serves while the title's own copy stays loaded behind it (a wrapper):
/// the title's imports bind to our exports, which may call the title's DLL's own
/// ([`wrapped`]). Generic: a module asks for it in `modules::wrapping`.
static WRAPPING: LazyLock<Vec<&'static str>> = LazyLock::new(modules::wrapping);
/// The wrapped DLLs' own exports, by DLL (lower case) and name, once the app mapped them.
static WRAPPED: std::sync::Mutex<Vec<(String, Vec<(String, usize)>)>> = std::sync::Mutex::new(Vec::new());

/// Whether our module of `dll` wraps the title's copy (the app maps it as a title DLL too).
pub fn wraps(dll: &str) -> bool {
    WRAPPING.iter().any(|d| d.eq_ignore_ascii_case(dll))
}

/// The names our modules export for `dll` (what to resolve in the title's copy).
pub fn exports_of(dll: &str) -> Vec<&'static str> {
    registry().iter().filter(|m| m.serves(dll)).flat_map(|m| m.exports.iter().map(|e| e.name)).collect()
}

/// The app mapped the title's copy of wrapped `dll`: its exports of those names.
pub fn set_wrapped(dll: &str, exports: Vec<(String, usize)>) {
    tracing::info!(dll, resolved = exports.len(), "HLE wrapper: the title's own DLL is loaded behind our module");
    let mut w = WRAPPED.lock().unwrap_or_else(|e| e.into_inner());
    w.retain(|(d, _)| !d.eq_ignore_ascii_case(dll));
    w.push((dll.to_ascii_lowercase(), exports));
}

/// The title's own export `name` of wrapped `dll`, if the app mapped it.
pub fn wrapped(dll: &str, name: &str) -> Option<usize> {
    let w = WRAPPED.lock().unwrap_or_else(|e| e.into_inner());
    w.iter().find(|(d, _)| d.eq_ignore_ascii_case(dll))?.1.iter().find(|(n, _)| n == name).map(|e| e.1)
}

pub(crate) fn lookup(dll: &str, name: &str) -> Option<usize> {
    registry()
        .iter()
        .filter(|m| m.serves(dll))
        .flat_map(|m| m.exports.iter())
        .find(|e| e.name == name)
        .map(|e| e.address)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_names_are_unique_per_dll_pattern() {
        for module in registry() {
            let mut names: Vec<_> = module.exports.iter().map(|e| e.name).collect();
            names.sort_unstable();
            let before = names.len();
            names.dedup();
            assert_eq!(
                before,
                names.len(),
                "duplicate export in module {}",
                module.name
            );
        }
    }

    #[test]
    fn api_set_prefix_matching() {
        let m = HleModule {
            name: "t",
            dlls: &["api-ms-win-core-libraryloader-*"],
            exports: vec![],
        };
        assert!(m.serves("API-MS-WIN-CORE-LIBRARYLOADER-L1-2-0.dll"));
        assert!(!m.serves("api-ms-win-core-file-l1-1-0.dll"));
    }
}
