// What the translator build's fingerprint (`XUMA_TRANSLATOR`, build.rs) is made of: what builds the
// translator, and nothing else. Included by build.rs and pinned by shader_cache.rs's tests.
//
// The cache's own code (src/shader_cache.rs) is not in it: what defines an entry there is its
// encoding, stated by `FORMAT`, which is part of every entry's key with the translator's version and
// settings (`build`). A comment or dead code removed in that file once changed the fingerprint and
// translated every title shader again (xr84, 28 minutes).

/// Files under the workspace root (`runtime/`), hashed whole (names and bytes, line endings removed).
const TRANSLATOR_FILES: &[&str] = &["greenfield/vkshader/Cargo.toml", "rust-toolchain.toml"];
/// The translator's sources, every file under this directory of the workspace root.
const TRANSLATOR_SOURCES: &str = "greenfield/vkshader/src";
/// The package whose dependency closure in Cargo.lock is hashed (its locked versions).
const TRANSLATOR_PACKAGE: &str = "xuma-vkshader";
