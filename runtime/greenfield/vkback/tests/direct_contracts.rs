//! Contracts of direct descriptors (pass B, docs/xuma/pass-b.md) on the production entry points
//! of `VulkanBackend`, with the rig of memory_contracts.rs. A process of its own: the renderer
//! reads `BOXON_DIRECT_DESC` and `BOXON_DIRECT_SKIP` once, so they are set here before anything
//! of it runs, and the tests are plain functions run one after the other (`harness = false`).
//! GPU needed (the same as memory_contracts.rs).

#[allow(dead_code, unused_imports, unused_variables, unused_mut)]
#[path = "memory_contracts.rs"]
mod rig;

fn main() {
    // SAFETY: no other thread exists yet.
    unsafe {
        std::env::set_var("BOXON_DIRECT_DESC", "1");
        std::env::set_var("BOXON_DIRECT_SKIP", "1");
    }
    let filter: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with('-')).collect();
    let mut failed = 0;
    let tests = rig::direct_mode::all();
    println!("running {} direct-descriptor contracts", tests.len());
    for (name, test) in tests {
        if !filter.is_empty() && !filter.iter().any(|f| name.contains(f.as_str())) {
            continue;
        }
        match std::panic::catch_unwind(test) {
            Ok(()) => println!("test {name} ... ok"),
            Err(_) => {
                println!("test {name} ... FAILED");
                failed += 1;
            }
        }
    }
    println!("test result: {}. {failed} failed", if failed == 0 { "ok" } else { "FAILED" });
    std::process::exit(i32::from(failed != 0));
}
