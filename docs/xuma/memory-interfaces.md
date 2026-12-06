# Memory redesign: shared interfaces (2026-12-05)

The interfaces every stage of the memory redesign (PLAN.md "Memory redesign M0-M5", CONTRACTS.md
C0) builds on, fixed **before** M4 and M5 are developed in parallel, so that the pieces fit. One
owner per interface; a change to one is agreed with its consumers first (AGENTS.md: one coherent
architecture). Today all of them live in the `umem` crate (the future `xuma-memory`).

| # | Interface | Owner (stage) | Status |
|---|---|---|---|
| 1 | Page ledger: `umem::ledger` | M1 (lead agent) | stable |
| 2 | Transition stream: `ledger::Transition`, `watch_transitions`, `take_transitions` | M1/M2 (lead agent) | stable (stream position mapping: M2, see 6) |
| 3 | GPU work states: `umem::inflight` (recorded / submitted / completed by serial) | M2 (lead agent) | seed; extended in M2 |
| 4 | Derived objects: `umem::derived` | **M4 (Fable agent)** | built on `xuma/m4-derived` ([memory-derived.md](memory-derived.md)): adapters for queue-ordered copies and for unledgered memory until 2 and 1 cover them |
| 5 | Budget: `umem::budget` | **M5 (Opus agent)** | built (branch `xuma/m5-budget`) |
| 6 | Stream positions, bind sequencing, leases | M2/M3 (lead agent) | in progress |

## 1. Page ledger (`umem/src/ledger.rs`), stable
* Identity: a title page **number** (multiple of 16 frames) and its **`Backing`**
  (`Pool(offset)` | `Section(id, index)`); one page per backing (refused otherwise).
* `Page { backing, state (Owned | FreedShown), gen: u32, views: Vec<u64>, allocation }`.
* Queries: `shown_at(addr) -> Option<(number, &Page)>`, `page(number)`, `number_of(backing)`.
* Changes go **only** through the ledger's own methods (`allocate`, `free`, `map`, `map_backing`,
  `unmap`), called by xmem. Nobody else keeps a fact "which page is at which address".
* Locking: `umem::ledger::lock()` (one mutex). Never call into Vulkan or the OS while holding it.
* `gen` changes at every view or owner change of the page; a consumer that recorded `(number, gen)`
  knows its information is stale when they differ.

## 2. Transition stream (`ledger::Transition`), stable
`Transition { seq, stream, addr, number, backing, gen, kind: Shown | Hidden | Freed }`, in `seq` order,
kept once a consumer called `watch_transitions()` (stopped by `unwatch_transitions()`, e.g. after a
device loss), drained with `take_transitions()`. `last_seq()` reads the last `seq` without the lock (a
consumer that saw it has nothing new). `Freed`: the title freed a page an address still shows (its owner
changed; the page recycler maps it elsewhere before unmapping it here), one transition per view.
**Stream position**: `stream` = S counts the events the title had sent when the change happened
(events are numbered 0..S); the change applies to work from event S on, and work from events below S
was issued before it (`ledger::stream_position()` is the current count). **One consumer**: the
derived-object registry (4), which fans out to its subscribers. Budget accounting (5) does not use the
stream for pages (the ledger knows pages); it accounts allocations at their sources.

## 3. GPU work states (`umem/src/inflight.rs`)
`note(addr, len)` when the renderer sets up an access for recorded work; `seal(serial)` at
`bump_serial`; `retire(done)` when the timeline reaches `done`; `over(addr, len) -> Option<Recorded |
Submitted(serial)>`. Today a diagnostic (`XUMA_E4`); in M2 it becomes always-on and carries the page
generation each access saw (so M4 can tell work recorded against an old generation).

## 4. Derived objects (`umem/src/derived.rs`), M4
Built (branch `xuma/m4-derived`); the calls as built, the owners in vkback, what was deleted and what
the stage asks of interfaces 1 and 2 are in [memory-derived.md](memory-derived.md). The definition:
Every object made from title pages that outlives one command (in-place images and their views,
texture copies in the arena and their write-back, buffer views and descriptor records naming title
memory, RT structures and the geometry they were built from, exact-home copies) is registered:
* `register(kind, ranges: &[(addr, len)]) -> DerivedId`, snapshotting each page's `(number, gen)`
  from the ledger at registration;
* the registry drains the transition stream (2) and marks every object whose pages changed
  **invalid at that transition's `seq`**; its owner learns it through `take_invalidated() ->
  Vec<(DerivedId, seq)>` and acts at the matching position of its own work (M2 provides the mapping
  `seq -> submission`; until then the owner acts before its next recording, never by polling or a
  frame count);
* `unregister(id)` when the owner drops the object;
* rule-32 errors (never silent): use of an invalidated object, a registration over pages the ledger
  does not know.
The heuristics it replaces are deleted with it: `take_unmapped` polling, present-time in-place checks,
`forget_over` on destinations only (RT inputs are subscribed too), frame/time-based texture idleness
where it stands for "the pages changed".

## 5. Budget (`umem/src/budget.rs`), M5, to build
One account for all GPU-visible memory XUMA holds, tagged by owner:
* `Account { PoolPages, Chunk(kind), TextureCopy, RtStructure, RtScratch, Staging, Upload,
  Descriptor, Other(&'static str) }`;
* `charge(account, bytes, kind) -> Result<Charge, BudgetError>` returns a `Charge` (RAII or explicit
  `release`), `release` returns its bytes; a release **after GPU use** goes through the same
  retirement as pages (`Retiring` until the reader timeline passes the recorded value: interface 3),
  never at once;
* limits per memory kind from the device's budget (VK_EXT_memory_budget) and the title's console
  profile; exceeding a limit is a `BudgetError` the caller handles **without dropping work** (an
  eviction it can justify, or a rule-32 error); no silent fallback to another memory kind unless the
  placement policy (pass A, frozen) says so;
* `report()`: per account, held / peak / fragmentation (free bytes in partially used chunks and
  suballocators, `FreeList`, `bufheap`);
* every allocation site reports to it (umem chunks and pools, vkback arena, bufheap, RT, staging and
  upload rings, descriptor heaps); a test enumerates the allocation sites and fails if one is not
  accounted.

### 5 as built (M5, 2026-12-05)
* `Account` has one more owner than listed above: `Home` (pass A's device-local homes, `devheap`),
  which is not the title's memory. `Account::is_title()`: `PoolPages` and `Chunk(_)`, the accounts the
  console profile bounds.
* One `Accounts` (the books) per Vulkan device, registered at device creation
  (`budget::register_device`; umem's device is the primary, vkback's own tool devices have books of
  their own) and dropped with it. `Accounts::charge(account, bytes, kind)` books on the kind's heap;
  `budget::charge` is the same on the primary books.
* `Charge`: `release()` (now), `release_after(reader_value)` (retires in `Accounts::retire(done)`,
  which vkback calls at each `retire` with its timeline value, next to `inflight::retire`), or drop
  (now). Retiring bytes stay booked and count against the limits.
* Limits: per heap, the VK_EXT_memory_budget budget less what others than our books use on the heap
  (read at registration, at each report and again before refusing); the console profile
  (`budget::set_console_profile`, from `boxon_gpu_vk::console::set`: GPU-optimal + standard title
  memory) bounds the title accounts. `BudgetError { limit: Heap | Profile }`: `retry()` after an
  eviction, or `overrun()` (keeps the memory, rule-32 error "budget: an allocation passes its memory
  limit", counted in the report). The allocation wrapper's callers cannot evict: they overrun.
* Allocation sites: every `vkAllocateMemory` of umem and vkback is `budget::allocate_memory(device,
  info, account)` (vkback: `Dev::alloc` and the buffer helpers take the account) and every
  `vkFreeMemory` is `budget::free_memory`; umem's buried chunks, freed later in `binds::reap`, book out
  through `budget::retire_memory` at the burial (`Memory::budget_bury`: at once when the reader already
  passed, else at the reader value `reader_reserve`/`reader_submitted` gave). Freeing or retiring
  memory the budget never booked is an invariant error. The tests
  `budget::tests::every_allocation_goes_through_the_budget` (umem) and
  `vkback/tests/budget_sites.rs` read the sources and fail on any raw call
  (`budget::unbooked_calls`); the two frees in `binds.rs` are the only ones allowed.
* Report (`Accounts::report`, one line `budget: ...` in vkback's stats every report window): per heap
  held / limit / device budget and usage, title held / profile, per account held / peak / retiring /
  objects and fragmentation (free bytes in partly used units, pushed by their owners with
  `note_fragments`: umem chunks and homes `Memory::note_budget_fragments`, vkback arena, hwrt heaps).

### 5, enforcement (remediation step 4, 2026-12-06, audit P1-11)
* The books are the one source of limits: `Accounts::room(kind)`, `fits_type(bytes, type)`,
  `held_on(kind)`; `set_cap(kind, bytes)` cuts a heap's limit below the device's budget (tests,
  `XUMA_VRAM_CAP_MB`, `VKB_GTT_BUDGET_GB`).
* Whoever can make room asks before it allocates and evicts first: vkback's reclaimer
  (`residency.rs`: `keep_reserve` before the limit at each present, `reclaim` at the limit with a
  wait for the GPU; copies of title textures no slot shows, whole blocks first). What it evicted
  is noted with `note_reclaim` and reported on the budget line.
* `allocate_memory` is unchanged for the callers that cannot evict (umem's chunks on the title's
  threads, hwrt's heaps, the arena's maker thread, which is only asked ahead while the block
  fits): past a limit they overrun, said aloud. vkback's own lines (`over_line`,
  `room_for_textures`) and the refusal that showed a null slot are deleted
  (docs/xuma/step4-slots-budget.md).

## 6. What the lead agent provides next (M2/M3), which 4 and 5 will use
* `seq -> submission` mapping (stream positions), so invalidations and releases happen at the right
  position, not at "the next recording".
* Leases on title ranges for HLE writers (DirectStorage, kernel reads, timestamps).
* `inflight` with generations (3).
Until they land, 4 and 5 are built and tested against the interfaces above, and their call sites in
the renderer act at "before the next recording" (which is never later than today's behaviour).

## Rules for parallel work
* Separate worktrees and branches; the lead agent integrates.
* New modules first (`derived.rs`, `budget.rs`) with unit and synthetic tests; call-site changes in
  shared files are small and grouped, so that merges stay simple.
* No legacy fallback, no global GPU synchronisation, no loosened invariant to make a test pass
  (CLAUDE.md, AGENTS.md). Tests go through the production entry points.
* No heavy build or GPU test while `boxon.exe` runs (`tasklist | grep -i boxon.exe` first).
