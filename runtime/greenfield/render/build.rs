//! Compiles the render core's shaders (shaders/*.comp, *.vert, *.frag) to SPIR-V in OUT_DIR; the code
//! includes them (`include_bytes!(concat!(env!("OUT_DIR"), "/<name>.spv"))`). Needs glslc
//! (shaderc), named by `GLSLC` or found on the path.
use std::path::Path;
use std::process::Command;

fn main() {
    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-changed=shaders");
    for e in std::fs::read_dir("shaders").expect("shaders/").flatten() {
        let p = e.path();
        let stage = match p.extension().and_then(|x| x.to_str()) {
            Some("comp") => "-fshader-stage=compute",
            Some("vert") => "-fshader-stage=vertex",
            Some("frag") => "-fshader-stage=fragment",
            _ => continue,
        };
        println!("cargo:rerun-if-changed={}", p.display());
        let name = p.file_stem().and_then(|s| s.to_str()).expect("a shader name");
        let spv = Path::new(&out).join(format!("{name}.spv"));
        let o = Command::new(&glslc)
            .args(["-O", "--target-env=vulkan1.3", stage])
            .arg(&p)
            .arg("-o")
            .arg(&spv)
            .output()
            .unwrap_or_else(|e| panic!("{glslc} (shaderc) is needed to build the render core's shaders: {e}"));
        assert!(o.status.success(), "{glslc} {}: {}", p.display(), String::from_utf8_lossy(&o.stderr));
    }
}
