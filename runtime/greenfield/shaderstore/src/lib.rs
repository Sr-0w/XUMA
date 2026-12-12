//! Shader store, SQLite databases, shader contract, translation tools, canonicalizer, and
//! renderer-independent `vk-store` commands shared by `xuma-render` and `vkback`.
//!
//! Disk layout, database schemas, `application_id`s, and contract keys are preserved byte for byte.

pub mod canon;
pub mod cli;
pub mod fmt;
pub mod fx;
pub mod shader;
pub mod shaderdb;
pub mod store;

/// Re-exports `shader::parse` for `vkback::shtest` without modifying `shader.rs`
/// (whose exact source bytes are hashed into the shader contract key).
pub fn parse_shader_meta(stage: &str, meta: &[u8]) -> Result<shader::Translated, String> {
    shader::parse(stage, meta)
}
