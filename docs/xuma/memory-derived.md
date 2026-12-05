# Derived objects on page generations: stage M4 (2026-12-05)

Stage M4 of the memory redesign (PLAN.md "Memory redesign M0-M5"; contract C0; interface 4 of
[memory-interfaces.md](memory-interfaces.md)). This file is the design the code is built against and
the list of what the stage still needs from the ledger's owner; it changes with the code.

## 1. The registry (`umem/src/derived.rs`)

Every object made from title pages that outlives one command is registered with the title ranges
it was made from. The registry snapshots each page's `(number, gen)` from the ledger and is the one
consumer of the ledger's transition stream (`watch_transitions`, `take_transitions`).

| Call | Meaning |
|---|---|
| `register(kind, ranges) -> DerivedId` | snapshot at the owner's position; pages nobody knows are a rule-32 error |
| `register_over_holes(kind, ranges)` | the same for an object that may cover addresses showing nothing (a partly streamed texture, a view past its memory); it is told when something appears there |
| `advance(position)` | the owner is about to handle the event at `position` of the title's stream: every transition before it is applied, in order |
| `take_invalidated() -> Vec<Invalidation { id, kind, seq, stream }>` | the objects that became invalid, in transition order |
| `pending_over(ranges) -> bool` | a transition over these addresses (or over the pages they show now) is not reached yet: the pages the ledger shows there now are not those of the owner's position |
| `check_use(id, what) -> bool` | rule-32 error if the object is used after its invalidation |
| `unregister(id)` | the owner dropped the object |
| `report()` | one stats line: objects by kind, changes pending, the adapter's share |

Rules:
* **What invalidates.** An object stands for what its own **addresses** show (C1, C5). It is
  invalid when, after the transitions applied together (those before the owner's position), one of
  its addresses shows another page than at its registration, nothing any more, something where it
  showed nothing, or a page the title freed. A page mapped again at the same address between two
  positions is no change, and a view of the page made or removed at another address is none either.
  (Until 2026-12-06 a page shown elsewhere invalidated the objects over it, for the title's page
  recycler, console-semantics.md 1. The title aliases pages every frame, so images in place were
  dropped and declined in a loop: vk149, texture-latency.md 6. What the recycler case needs is that
  no writer of ours aims at the old address after the title stopped using it; the writers are the
  title's own lists and our HLE writers, which hold leases, M3. One limit: a page number given to a
  new allocation and mapped at the same address within one batch reads as unchanged; the ledger
  reuses numbers only after 2^21 pages were allocated.)
* **Positions.** `Transition::stream` is the number of events the title had sent at the change;
  events are numbered from 0 (boxon-gpu-vk `vklive::write*`: an event's number is the counter before
  it), so the events before a change at `S` are `0..S` and event `S` is the first one after it. A
  transition at `S` is applied when the owner handles event `S` or a later one: an object is valid
  for the work of events below `S` and invalid from event `S` on. A
  registration made while a transition over its pages is pending snapshots the page the address
  showed at the owner's position (the ledger's answer undone by the first pending transition), so
  the object goes when the position reaches that transition.
* **Rule 32.** `derived: use of an object after its title pages changed`,
  `derived: an object registered over title pages nobody knows`; our own bookkeeping
  (`unregister`/`use` of an unknown id) as invariants.
* Lock order: registry, then ledger. Nothing in it calls Vulkan or the OS.

## 2. The owners (`vkback/src/derived.rs`)

`derived_reach` runs at each Execute before its slots and lists, at each Present, and after each
queue-ordered page-mapping copy; `derived_register` advances to the current event before any
registration. No polling of umem, no comparison of mappings at presents, no frame count.

| Object | Registered | When its pages changed |
|---|---|---|
| image bound in place (`imgmake.rs`) | at its binding, strict | dropped (slots null and resolved again); made again over the pages there when named |
| texture copy (`refresh.rs`; GPU-written ones included, C1) | at its fill, over holes | filled again from what the address shows, in the refills' own order and budget (a GPU-written one ahead of the next lists); registered again by that fill |
| write-back job (`texback.rs`) | when built, strict | dropped; built again at its next use; a use while invalid is a rule-32 error |
| exact home (`exact.rs`) | at its first copy, over holes | copied again at its next read whatever the sync epoch |
| RT structure (`hwrt.rs`), by console address and told size | when placed or copied, strict | forgotten (`HwRt::forget`), its top-level table entry shows the empty top level |
| RT build inputs (`hwrt.rs`: vertices, indices, transforms, AABBs, instances) | at the build, over holes, until the build's submission completed | counted; a rule-32 error if the build was recorded and not yet submitted |

* An image in place is not made while `pending_over` its range: the address is resolved on the CPU,
  where the title's remap already took effect, so the memory there is not the handled event's. A
  copy stands in (filled through the title window) and is dropped at the change, so that the texture
  is made in place when named again.
* RT inputs: a built structure holds its own copy of the geometry, as the console's does, so the
  subscription ends when the build's submission completed. Before that, a build is the work of its
  Execute: one submitted before the change read its geometry in order (umem orders the rebind behind
  it); one recorded and not submitted would read the pages there now (study 2.3 path 1), which is the
  rule-32 error.
* Buffer views are not registered: a view is the title window at the view's address (C2: `bias +
  address`, stable), so it keeps no resolution of pages. The views that are copies are exact homes.

## 3. Deleted with it

* `umem::watch_unmaps` / `take_unmapped` / `note_unmapped` and their static list.
* `VulkanBackend::title_unmapped`, `drop_unmapped_in_place`, the address index `in_place_at`, the
  counter `in_place_unmapped`.
* `VulkanBackend::check_in_place` (the present-time comparison of each image's binding with
  `memory_at`) and the memory/offset/"already reported" fields kept for it.
* `HwRt::forget_over` (destination ranges from the unmap list).
* The diagnostic switch `VKB_INPLACE_DROP` (the registry is not optional).
* The model renderer of T5/T6 in `vkback/tests/memory_contracts.rs`.

## 4. Adapters, to be replaced by the ledger's owner

| Adapter | Why | Replaced by |
|---|---|---|
| `derived::apply_pending`, called by `live.rs` when a queue-ordered page-mapping copy is done | the copy's transitions are stamped with the events sent when the remapper applies them, later than the copy's own event; the parts held behind the copy are recorded right after it | transitions of a queue-ordered copy stamped with the copy's event (request 1); it also applies early any CPU-immediate change recorded by then, which is what the code did before M4 at every Execute |
| *Unledgered* pages: `set_unledgered_oracle` (vkback: `Memory::locate`), `unledgered_unmapped` called from umem's `carve_with` | the ledger knows the title's physical pages only; memory of the title's virtual allocations is mapped by umem and not in the ledger, and objects are made over it | commit regions in the ledger with transitions for commit, decommit and release; then `Seen::Unledgered`, the oracle and the hook go |

## 5. Requests to the ledger's owner (M1/M2)

1. `Transition::stream` is used as landed (934fcc0d). Two points. The announcement said "invalid for
   work from events > S, valid for events <= S"; with events numbered from 0 and `stream` = events
   sent, event `S` itself was sent after the change, so the registry applies a transition at event
   `S` (`stream <= position`). And the unledgered adapter has no position: a public
   `ledger::stream_position()` would let umem's unmap path stamp its notes the same way until commit
   regions are in the ledger. For a **queue-ordered page-mapping copy** the position must be
   the copy's own event (its queue position), not the events sent when the remapper applies it:
   the parts held behind the copy are recorded right after it and must see its transitions applied
   (`live.rs` calls `derived_reach` after `remap_front`).
2. A transition when a page is **freed** (`TransitionKind::Freed`, with the page's addresses or one
   transition per view): `free` bumps the generation of a page still shown without a transition, so
   an owner change is not in the stream. Today the next `Shown` of that page elsewhere invalidates
   (rule "the page at another address"), which covers the recycler; a free followed by a reuse the
   ledger does not see as the same number would not.
3. **Commit regions in the ledger** (adapter 2).
4. A way to know **without the lock** that nothing new is in the stream (an atomic `seq`), so that
   `advance` can run at every event; today it runs at Executes, Presents, page-mapping copies and
   before registrations (two uncontended locks each).
5. `unwatch_transitions`, or the stream bounded, for a process whose renderer stopped (after a
   device loss the live loop keeps draining it for this reason).
6. `seq -> submission` (interface 6): with it, `RtInput` and the write-back job can be tied to the
   submission that holds the transition instead of "the build was submitted before the next Execute".

## 6. Not done here

* The PE side still reports remappings as written ranges (`WRITTEN`, boxon-hle); with the registry
  they are redundant for texture copies. Removing them is in xmem (M1-M3 owner).
* The time-based retries of partly filled textures (`TexWatch::by_timer`, `backoff`) also stand for
  "more pages appeared". Copies are registered over holes, so a `Shown` there now refills them at
  once, but only for ledger pages: unledgered memory has no "mapped" event (adapter 2), and the
  retries also serve refusals that are not page changes (fill ring full, no staging buffer). They
  stay until request 3.
* T6 with the renderer behind the title, and T6's RT part on a GPU (see `memory_contracts.rs`).
