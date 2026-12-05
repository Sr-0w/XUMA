//! Every `vkAllocateMemory` and `vkFreeMemory` in vkback's sources goes through umem's budget
//! (interface 5: `umem::budget::allocate_memory` / `free_memory`, `Dev::alloc` and the buffer
//! helpers, which take an account). umem has the same test over its own sources.

#[test]
fn every_allocation_goes_through_the_budget() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let found = umem::budget::unbooked_calls(&dir, &[]);
    assert!(found.is_empty(), "allocation sites outside the budget:\n{}", found.join("\n"));
}
