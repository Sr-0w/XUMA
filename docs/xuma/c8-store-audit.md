# C8 store class: audit of the path of a CPU store into a GPU-written copy

Date: 2026-12-07. Branch `xuma/c8-audit` (from `vulkan/xmem-windows` 4646e1e0). Audit only: code
read, nothing built, nothing run. Contracts C1, C3, C8 (8.2, 8.3, 8.7), C9.3. Follows closure.md
"C8 open item" (vk211-vk216), one-write-path.md section 4, cpu-access-sync.md.

Status words: **proven** (follows from the code alone, file:line given), **inferred** (the code
allows it and it agrees with the measured facts; a run has to confirm it), **eliminated** (the code
or a measured fact rules it out).

The defect: 16 rule-32 errors a run (the log's first 16 hits of 59-71 reports on 3-6 textures),
`derived_store_conflict` (`greenfield/vkback/src/derived.rs:252`): a store noted by page over a
copy that is ahead of its title memory, 5,000-17,000 events after the GPU write that put it ahead.

## 1. Result

**The first broken link (proven).** Two different places decide two things that the contract needs
to be one decision:

* *whether a write is synchronised* is decided in two call sites only, the fault handler
  (`watch.rs:2367`) and the kernel notice (`watch.rs:1812`, `1842`), from three bit sets indexed by
  the **virtual 64 KiB block that faulted** (`SYNCED`, `SYNC_EARLY`, `SYNC_COVER`,
  `watch/live.rs:45-68`, `84-99`);
* *whether a write is reported* is decided at a wider funnel: every push into `LIVE_WRITTEN`
  (`live.rs:189`, `208`, `396`, `445`, `456`, `468`), reached from `unguard` (`watch.rs:1799`) by
  ten callers of `open`, by `views_mapped`, by `put_beside`, by `live_reopen` and by two synthetic
  sources in `live_guard`/`live_take_written`.

The renderer then resolves the report by **physical page, through every view**
(`umem/src/derived.rs:540-564`, `views_at_position`). So a note reaches a copy by any address of
its pages, while the synchronisation is asked only when the faulting block itself carries a mark.
Every producer of a note outside the two call sites, and every fault whose block carries no mark
although its page backs a copy that is ahead, is a report without a synchronisation. Section 3
lists them all; section 4 ranks them.

**Most likely path of the 16 (inferred, rank 1): a store through another view of the texture's
pages whose cover mark is missing.** Three holes on that path are proven by the code:

1. A `SYNC` request of the renderer sets `SYNCED` for the texture's own blocks and nothing else
   (`live.rs:341-355`, the loop `continue`s). `SYNC_COVER` for the other views is set only inside
   `live_cover`, when the block is covered and is `SYNCED` *at that moment* (`live.rs:289-294`).
   `live_cover` runs when the block is guarded: at the guard request and after each noted write.
   A copy becomes GPU-written (and gets its `SYNC` request) long after its guard and cover were
   set, so the first store through another view after the request finds no `SYNC_COVER` bit, is
   not synchronised, is noted at the other view's address (`open` with one view, `watch.rs:1744-
   1753`), is carried to the texture's block (`live.rs:454-458`) and to every view by the registry.
   Only the re-guard that this note causes sets the bit. **One missed synchronisation per block of
   the other view per copy: a small, bounded, repeatable number a run**, which is what is measured
   (59-71 reports, 3-6 textures, while ~400 later synchronisations succeed).
2. The early marks of eeb23090 are on the texture's own blocks (`list.rs:340-344`,
   `resource.rs:864-874`: the resource's address). The cover branch of `sync_before_store` asks
   `l.sync.contains_key(target)` only (`live.rs:88-91`): an early mark on the target is never
   looked at for a store through another view. **This is why attempt 1 changed nothing.**
3. A texture whose address is in a GPU-only view space has no CPU mapping at its own address
   (`watch/umemranges.rs:28-44`; `live.rs:235`, `watch.rs:1513`): the title's CPU can store into
   it *only* through another view. For such a texture holes 1 and 2 are the whole path.

It agrees with every measured fact: not a fault on a marked block (attempt 1 without effect), not a
kernel write (attempt 2 without effect), no refusal, the reported block wholly inside the texture
(the registry resolves the note to the texture's own address), after the GPU write by about the
renderer's lag (the `SYNC` request leaves the renderer when it records the write).

Not proven: that the title writes these textures through a second view. Section 5 gives the
measurement that decides it.

**Second finding, independent of the 16 (proven): since 0058feec a kernel notice made *after* the
bytes landed synchronises, and the write-back then lands over the bytes just read.** Section 6.

## 2. The path of one store, link by link

Positions are the title's event sequence numbers (`record::stream_position`).

| # | Link | Where | What is known there |
|---|---|---|---|
| 0 | The title records a copy/resolve into texture T | `list.rs:324-344`, `372-374`, `405` | T's own address range gets `SYNC_EARLY` bits (PE side, position of the *record call*, not of the Execute) |
| 1 | The renderer, thousands of events behind, replays the list at its Execute | `texwatch.rs:282-290` | `gpu_ahead(T)`, `ahead_since(T)` = that position; `SYNC` request for T's own range put in the outbox once per copy (`271-277`) |
| 2 | The PE side takes the request with a later batch | `vklive.rs:387-405`, `live.rs:341-355` | `SYNCED` set for T's own blocks. No view of T's pages other than T's own address is told |
| 3 | A title thread stores into a page of T, through view V (T's own address or another address showing the page) | the title's instruction | the page is one umem page (C1); V is read-only if the guards hold it: T's own blocks by `live_protect` (`live.rs:229-267`), other views by `live_cover` -> `protect_alias` (`272-315`, `watch.rs:1501`); a GPU-only address is never CPU-mapped |
| 4 | Write fault | `watch.rs:2331-2408` | block = V / 64 KiB. Synchronisation asked only if `ours.is_none()`, `PROTECTED(block)` and (`SYNCED(block)` or early(block) or (`SYNC_COVER(block)` and `covers[block]` in `l.sync`)) (`2367-2369`, `live.rs:84-99`) |
| 5 | Synchronisation | `vklive.rs:530-564` | a `SYNC` event at the store's position, the thread waits; refused (counted in `SYNCS[2]`, never printed anywhere) for a runtime thread or a thread inside one |
| 6 | The renderer at the event | `vkback/src/live.rs:529-536`, `texback.rs:270-294` | copies found by `umem::derived::over(addr, len)`: **registered through that address only** (`umem/src/derived.rs:597-608`); they become `cpu_open`, those ahead are written back (`ahead_since` removed, `texwatch.rs:304-306`) |
| 7 | The block is opened and noted | `watch.rs:2388`, `1735-1766`, `1799`, `live.rs:185-190` | the note is `(block address, 64 KiB)`; it carries no origin, no thread, no position, no word on whether link 5 ran |
| 8 | The note leaves with the next batch that ends in a queue call | `vklive.rs:406-424`, `live.rs:421-474` | stamped with the sequence number of **the batch's first event**; notes at a cover address also name the covered block (`454-458`); noted blocks are guarded and covered again |
| 9 | The renderer reports it by page | `vkback/src/live.rs:521-527`, `refresh.rs:70-75`, `umem/src/derived.rs:540-564` | `Writer::TitlePage`, resolved through every view the page had at that position |
| 10 | The owner is told | `umem/src/derived.rs:430-440`, `vkback/src/derived.rs:326-341` | `PageContent` unless an exact title write of the same object is in the same batch; a copy in `gpu_ahead` -> the rule-32 error, the store is not applied |

Content version at the error: `ahead_since(T)` is removed by every fill and write-back
(`texwatch.rs:295-306`). The error line prints it and it is 5,000-17,000 events old, so **no
write-back of T was made between the GPU write and the report**: link 5/6 did not run for T, for
none of the notes. The copy holds the GPU's texels, title memory holds the store, and nothing
merges them: the store is lost for the GPU.

The contract breaks between links 3 and 4: the store is into a page that backs a copy the renderer
has declared GPU-written, and the PE side's question "is this page's copy GPU-written?" is asked of
a per-address bit that was never set for this address (or the store never comes to link 4 at all:
section 3, group B).

## 3. Every path that can note a write into such a block

`LIVE_WRITTEN` is the only way to a `PageContent` report. Its producers:

### Group A: a store of the title's that faults

| Path | Synchronises? | Evidence | The 16? |
|---|---|---|---|
| A1. Fault on T's own address, block `SYNCED` or early | yes | `watch.rs:2367`, `live.rs:86` | no (these are the ~400 that work) |
| A2. Fault on T's own address, block not marked: the early mark was taken by a synchronisation made between the record call and the Execute (`take_early`, `live.rs:76-82`; the mark is placed at record time, link 0, the copy is ahead from the Execute, link 1), and the renderer's own request has not come yet; or the copy was dropped and made again (the `UNGUARD|SYNC` of `texwatch.rs:253`, the new request only at the next GPU write) | **no** | `live.rs:84-94` | possible, rank 3: attempt 1 should have removed most of them |
| A3. Fault on another view, `SYNC_COVER` set and target in `l.sync` | yes | `live.rs:88-91` | no |
| A4. Fault on another view, `SYNC_COVER` not set (the `SYNC` request came after the cover), or target carrying only an early mark | **no** | `live.rs:341-355` (no propagation), `289-294` (set only at cover time), `88-91` (early never consulted) | **rank 1** |
| A5. Fault in a block the guards forgot but the OS still protects (`PROTECTED` clear: the handler skips link 5), opened by `live_reopen` | **no** | `watch.rs:2367`, `2397`, `live.rs:194-211` | rank 4 |
| A6. Fault that met a mapping change (`came_back` -> `open`) | only if `PROTECTED` was set at the fault | `watch.rs:2102-2116`, `2405` | low |
| A7. Store made beside (`titlewrite::store`), block-by-block copies (`titlewrite::import`) | A7 store: after link 5. Imports: **no** (`put_beside`, `opened_for_writing`, `watch.rs:675-719`, no fault) | `titlewrite.rs:66-80`: both off unless `BOXON_STORE_BESIDE=1` / `BOXON_COPY_BESIDE=1`; no run script sets them | eliminated unless a run set them |
| A8. A fault of our own copy (`safecopy`, `ours`) | no | `safecopy.rs` has readers only (`read_into`, `:224`); a write fault never has `ours` | eliminated |

### Group B: a note that is not a store (no instruction, no thread of the title, no synchronisation)

These push a "CPU store by page" for a block in which nothing was stored at that moment. Each is a
mapping fact told as content (C8.1, one-write-path.md section 6 removed the *exact* writes of
remappings; the block notes stayed):

| Path | Evidence | The 16? |
|---|---|---|
| B1. The runtime maps one more view of pages a guarded view shows: `views_mapped` unguards and notes every guarded block of every view of those pages. The new view is left writable and is not covered until the next re-guard, so the stores that follow through it are not seen at all | `sections.rs:80-95`, `watch.rs:1955-1975`; called at every title mapping (`xmem.rs:2467-2468`, `2635-2636`, `2708-2709`, `2747-2749`) | **rank 2**: fits "map a CPU view of a streamed texture's pages, then write it" |
| B2. `title_memory_remapped` -> `open` -> note of every block still guarded in the range | `watch.rs:2187-2193` | rank 2 (same family) |
| B3. `title_memory_splitting` (part of a view unmapped while other views show its pages): the view's and the other views' guarded blocks are opened and noted | `watch.rs:1982-2002`, `xmem.rs:3048`, `3087` | rank 2 (same family) |
| B4. `title_memory_freed` -> `open` -> note | `watch.rs:2224-2262`, `xmem.rs:3356` | low (the copy's release comes first in the stream) |
| B5. "Not covered" blocks told as written at each batch until they can be covered | `live.rs:296-314`, `394-396`, `467-468` (an info line is logged once: "another view of a guarded texture page could not be made read-only") | rank 5: check the log for that line |
| B6. A new range whose first guarding was put off (a remapping under way) told as written once; it reaches every copy over the block, an older copy that is ahead included | `live.rs:398-399`, `443-446` | rank 5 |

### Group C: writers that do not fault

| Path | Synchronises? | Evidence | The 16? |
|---|---|---|---|
| C1. Kernel read by the title (`ReadFile`/`fread`) | yes since 0058feec, before the bytes | `files.rs:591`, `614`, `watch.rs:1841-1842` | eliminated by vk216 |
| C2. DirectStorage, address destination | yes since 0058feec, before the bytes, and again after them (section 6). The workers are **not** runtime threads: nothing in `boxon-hle` calls `umem::runtime_thread::mark` (only `binds.rs:307`, `execpool.rs:57`, `submit.rs:297`, `tape.rs:456`, `vkback-bridge/src/lib.rs:439`, `615`), so `sync_access` does not refuse them | `dstorage.rs:2042`, `2047`, `2068` | eliminated by vk216 for T's own address; through an alias address see C4 |
| C3. DirectStorage, page-list destination: the bytes go in through a view of the runtime's own, with no notice before; `pages_written` then calls `kernel_will_write` for every address that shows the pages | only **after** the bytes | `dstorage.rs:2102-2113`, `2135`, `xmem.rs:1578-1589` | no since vk216 (it now synchronises: section 6); before vk216 it was a note without synchronisation |
| C4. Any kernel notice at an address that is another view of T's pages: `sync_before_kernel_write` passes the notice's own `(at, len)` to the renderer, and `umem::derived::over` finds only objects registered through that address | made, but reaches no copy | `live.rs:118-125`, `umem/src/derived.rs:597-608`, `texback.rs:279-285` | low; counted as a synchronisation that "wrote back nothing" |
| C5. `title_memory_written` | no | `watch.rs:1920-1948` | eliminated: reached only with `BOXON_STREAM_NOTICE=0` (`xmem.rs:1079-1083`, default on) |

## 4. Ranking against the measured facts

| Rank | Candidate | Attempt 1 (early marks) without effect | Attempt 2 (kernel) without effect | "none refused" | 59-71 reports, 3-6 textures, repeatable | After the GPU write by 5k-17k events |
|---|---|---|---|---|---|---|
| 1 | A4: store through another view, cover mark missing | explained (early marks never consulted for covers) | explained | explained | explained (once per block per copy, then the bit stays) | explained (the request leaves the renderer at the write) |
| 2 | B1-B3: a mapping told as a store | explained (no fault) | explained | explained | plausible (one per mapping call over a copy that is ahead) | plausible |
| 3 | A2: own address, mark missing | **not** explained unless every faulting block lost its early mark before the Execute | explained | explained | weak | explained |
| 4 | A5: `live_reopen` | explained (handler skips link 5) | explained | explained | needs a guard forgotten while the OS protection stays | plausible |
| 5 | B5, B6: synthetic notes | explained | explained | explained | B5 would repeat at every batch and logs a line | plausible |
| - | C1-C3 (kernel, DirectStorage) | - | **contradicted**: vk216 synchronises them and the count did not move | - | - | - |

A4 and B1-B3 are one family: the title reaches the texture's pages through a second view. A4 is
the case of a view that already exists and is covered; B1 the case of a view mapped for the write.

## 5. The discriminating measurement

**What `XUMA_C8_TRACE` (`watch/c8trace.rs`, not committed: read in `wt-vulkan`'s working tree)
can tell.** It records `Fault`, `OursFault`, `Reopen`, `Kernel`, `Beside` with the address, the
instruction, the thread, the position, the block's bits and the outcome. Joined with the error
line (which in that working tree also prints the page and its views), for each error take the
rows whose address lies in **any view of the reported page** and whose position is in
`(ahead_since, report]`:

| What the trace shows | Candidate |
|---|---|
| `Fault`, address in another view than T's, state 1 (protected, no cover bit) or 9 with sync 0 | **A4** (rank 1) |
| `Fault`, address in T's own range, state 1, sync 0 | A2 |
| `Reopen` | A5 |
| `Kernel`, sync 0, or sync 1 at an address outside T's range | C4 |
| `Fault` with sync 2 | a refusal (thread inside a synchronisation) |
| **no row at all** | group B (B1-B6): the trace does not see them |

**What it misses.** (1) Every note of group B: `unguard` called from `views_mapped`,
`title_memory_remapped`, `title_memory_splitting`, `title_memory_freed`, the "not covered" and
"put off" notes; they need one `note()` each (paths `ViewMapped`, `Remapped`, `Split`, `Freed`,
`Uncovered`, `PutOff`), at the six pushes of section 1. (2) The link between a note and a report:
the join above is by address and position window, and a report's position is the first event of
its batch (`vklive.rs:413-417`), earlier than the store. (3) `Kernel` records the bits of the first
block only. (4) Whether the renderer found a copy at link 6.

**The decisive form (one run).** Carry the origin in the report itself, as closure.md already
asks: a note's length is a multiple of 64 KiB, so the low 16 bits of the length of each `WRITTEN`
pair are free for a bit mask of origins (fault own/marked, fault own/unmarked, fault cover/marked,
fault cover/unmarked, reopen, kernel, view mapped, remapped, split, freed, uncovered, put off,
carried from another view), kept apart per origin when ranges are merged (`live.rs:432-439`),
masked off in `texwatch::parse_written`, and printed by `derived_store_conflict`. Each of the 16
lines then names its origin; no join, no inference. With it, print once per run the PE side's
`SYNCS[2]` (refusals, `vklive.rs:537`, `541`: counted, printed nowhere today; "none refused" is
read from the renderer's counters, which cannot see a refusal).

## 6. Second finding: a synchronisation made after the bytes (0058feec)

`writing` (`kernel_will_write`) is called both *before* a write and *after* one:
* after a DirectStorage read into an address destination, "again now that the bytes are there"
  (`dstorage.rs:2064-2068`);
* after a write into a GPU-only address (`dstorage.rs:2012-2014`);
* after every page-list destination, as the only notice (`dstorage.rs:2113`, `2135` ->
  `xmem.rs:1578-1589`).

Since 0058feec `writing` starts with `sync_before_kernel_write` (`watch.rs:1812`). On these three
calls the bytes are already in the page. If a copy made from them is ahead, the renderer writes
the whole texture back into title memory (`texback.rs:293`, `write_back_now`) **over the bytes
DirectStorage has just put there**; the exact report that follows (`umem::derived::wrote`,
`wrote_pages`) then fills the copy from title memory, which no longer holds them. The error of
this class disappears for that request and the read is lost for the GPU and for the CPU: a silent
loss, worse than the error it replaced (AGENTS.md rule 8). For page-list destinations it is not a
race: there is no notice before the bytes, so every such request over a copy that is ahead and
marked takes this path. vk216's 58 more synchronisations than vk215 (410 against 352) with the
same error count is what this would look like; not proven to be it.

To do with the fix of section 7, whatever the 16 turn out to be: the synchronisation belongs
before the bytes (at the request's start for page lists, `into_pages` ahead of `fill`), never on
a notice that follows them.

Smaller, same file: the renderer answers a synchronisation by address only (C4), and
`title_memory_unmapping` forgets the guards of a whole view when one page of it is unmapped
(`watch.rs:2211-2217`, `xmem.rs:3048-3050`): the part mapped again (`map_kept`) is in
`LiveGuards::blocks` but neither guarded nor in `rearm`, so stores there are not seen until
another note names the block. That is a writer that cannot report (C8.2), not this class.

## 7. The structural fix

No timing, no global synchronisation, no fallback: a store that cannot be ordered stays the
rule-32 error.

1. **The mark belongs to the page, not to an address.** "A copy made from this page is
   GPU-written" is a fact of the physical page (C1, C8.3). One owner: the ledger's page record (or
   a lock-free bit set indexed by page number, fed from it). The renderer's `SYNC` request and the
   PE side's early mark both resolve their range to page numbers at their position; the fault
   handler and every other writer resolve the address being written to its page number and ask
   that one set. `SYNCED`, `SYNC_COVER`, `LiveGuards::covers` as a synchronisation index and the
   stale-cover rule go; a GPU-only address needs no special case.
2. **The early mark lives until the renderer has passed it.** It is placed at the Execute that
   submits the list (the position at which the copy becomes ahead), not at the record call, and
   it is cleared when the renderer acknowledges that position with its own request (the
   generation acknowledgement designed for P1-5a in cpu-access-sync.md section 4), never by the
   first synchronisation.
3. **One entry for "a write is about to land in title memory"**, taken by every writer before its
   bytes: the fault handler, `kernel_writing`, `writing` *as a notice before*, DirectStorage at the
   start of a request for both destination kinds, `put_beside`. It synchronises by page (1) and
   returns what it did. A notice after the bytes never synchronises (section 6). `live_reopen` and
   `came_back` go through it.
4. **A note is a store, and says where it came from.** Only that entry pushes into
   `LIVE_WRITTEN`, with its origin and whether it synchronised (section 5's mask, kept). Mapping
   facts stop being notes: `views_mapped` covers the new view at once when its page is guarded
   (read-only, in `covers`) instead of opening every view; `title_memory_remapped`, `_splitting`,
   `_freed` change protections and re-arm (`rearm`) without a note, identity going to the registry
   by the ledger's transitions as C8.1 says; a view that cannot be covered and a first guarding
   that was put off become what they are (a rule-32 error "a view of a guarded page cannot be
   guarded"; the P1-5a acknowledgement), not invented stores.
5. **The renderer answers by page.** `sync_cpu_access` takes the copies through every view the
   pages had at the event's position (the lookup `wrote_at` already uses, `views_at_position`),
   not `over(addr, len)`.
6. **The report can tell a missed synchronisation from an ordered store.** With the origin and
   the "synchronised" bit in the report, `PageContent` over a copy that is ahead after a
   synchronisation that ran is a renderer defect (a GPU write between the write-back and the
   report that `cpu_open_after_submit` did not follow), and without one is a named PE path: two
   error texts instead of one.

Tests (game-independent, on the production entry points; none loosens an invariant):
* gpu-vk watch: a block covered before its target is marked for synchronisation; the target is
  marked; a store through the cover asks for a synchronisation (fails today: hole 1);
* the same with an early mark only (fails today: hole 2);
* a second view mapped over a guarded page produces no note and is read-only (fails today: B1);
* an early mark survives a synchronisation made before the Execute (fails today: A2);
* vkback `memory_contracts`: `sync_cpu_access` with the address of another view of a copy's page
  writes the copy back (fails today: C4);
* DirectStorage: a page-list request over a copy that is ahead keeps the read's bytes in title
  memory and in the copy (fails since 0058feec: section 6).

## 8. Not checked

* No run was made: the ranking of section 4 is from the code and the facts given. The title's use
  of a second view for these textures is inferred, not observed.
* How `hide`/`show` of pool pages treat the OS protection (whether A5 can happen outside a race).
* `copy_texture_region_x` and `copy_resource_x` record their own entry and then call the plain
  function, which records again (`list.rs:331-335`, `386-388`): whether the renderer replays the
  copy twice was not followed; it does not change this class.
* The one RGBA8 render target: its `SYNC` request is made when the copy is watched; a guard and
  its `SYNC` request split over two 1,024-pair chunks of `written_first` (`vklive.rs:388-405`)
  would leave its cover without the bit (hole 1); not shown.

## 9. Status of section 7 (2026-12-07 night, branch `xuma/closure-c8-rt`; tests green, no game run)

| Section 7 item | State | Where |
|---|---|---|
| 1. The mark belongs to the page | done | `umem/src/pagesync.rs` (marks in the ledger: written by owner token, early by position; gone with the page); `SYNCED`, `SYNC_EARLY`, `SYNC_COVER`, `LiveGuards::sync` and the `SYNC` guard-request flag are deleted; a GPU-only address needs no special case |
| 2. The early mark lives until the renderer passed it | done before (65fb0ad7), now by page | `umem::pagesync::early` at the Execute (`list.rs` `lists_executed`), `acknowledged` after a synchronisation's answer (`vklive.rs` `sync_access`) |
| 3. One entry for "a write is about to land" | done | boxon-gpu-vk `watch/prewrite.rs`: the fault handler (`store`), `live_reopen` (A5) and `came_back` (A6) through it; `title_write` (kernel reads, DirectStorage address and GPU-only destinations, `write_title`), `title_write_pages` (page lists, C3). `put_beside` (A7) stays behind the fault handler's synchronisation (off unless `BOXON_STORE_BESIDE=1`); the block-by-block copies of `titlewrite` (off unless `BOXON_COPY_BESIDE=1`) pass `store` before each guarded block |
| 4. A note is a store | done for mapping facts and uncovered views | B1: `live::views_mapped` covers the new view at once; B2-B4: fingerprinted, no note (as since baca5cf0); B5: an uncovered view is watched by its bytes (`Unwatched`); B6: put-off blocks fingerprinted (as since e80d5a85). Not done: "a first guarding that was put off" as a P1-5a acknowledgement; notes told for want of a fingerprint (`UNKNOWN`) remain, counted by origin |
| 5. The renderer answers by page | done | `umem::derived::over_pages_at_position`, vkback `texback.rs` `sync_cpu_access` (C4) |
| 6. Two error texts (a missed synchronisation or a renderer defect) | not done | the report still has one text; the origin mask and the `synchronisation before a CPU store refused` count tell them apart |
| Section 6 (a synchronisation after the bytes) | done | the entry is before the bytes for every writer; the notice after them (`landed_at`) neither synchronises nor opens a guard |

The tests section 7 asked for exist under these names: boxon-gpu-vk
`the_synchronisation_of_a_write_is_owed_by_the_page_through_every_view` (holes 1 and 2),
`a_view_mapped_over_a_guarded_page_is_no_store_and_is_guarded_at_once` (B1), umem
`an_early_mark_is_the_pages_and_goes_with_a_later_acknowledgement` (A2), vkback
`a_cpu_store_through_another_view_of_a_gpu_written_copys_page_waits_and_is_merged` (C4, on the
GPU), `an_exact_partial_write_over_a_page_with_newer_gpu_data_keeps_both` (section 6, on the GPU).
