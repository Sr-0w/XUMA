//! Pass B v2, the renderer's side (docs/xuma/pass-b.md "Pass B v2"; the card's side and the
//! invariants are in slotstore/rows.rs): which records are expanded on the card, the rows they
//! are expanded from, and what a row's image is named by.
//!
//! * **Rows.** A view-table entry's row is host index `VIEWS_AT + entry`, written by the
//!   ordinary slot write on the entry's virtual address (`row_begin` .. `row_end` around it), so
//!   everything that write does holds for the row: the image it shows (`show_image`), the
//!   budget's naming (`slot_set`), retries, replicas, supersedes. Whatever later rewrites the row
//!   (an eviction, a retry, a replica resolved) is an ordinary write of that index too: the store
//!   marks the row changed and the card's sweep brings its slots along.
//! * **Routing, never a silent fallback.** A record goes to the card only when its row is ready:
//!   made for this generation, showing a view, with nothing the renderer must do at a read (no
//!   read hook: depth twins, exact copies, write-back). Every other record keeps the renderer's
//!   slot write, counted by cause.
//! * **Read-only views only.** A view a program can store through (an unordered view of a
//!   texture or a buffer) is never expanded: the renderer's slot write of such a view acts at
//!   every write and read of the slot (which copy holds the newest bytes, the write-back into
//!   title memory, the copies on the card under it: C9.5, writers are known per slot). A row
//!   stands for its slots only where a slot's write has no effect of its own beyond what the row's
//!   write already did: `xp_expandable`.
//! * **Naming by row, by the card's counts (step F).** The rule stays "an image is named while a
//!   slot shows it". Which slots follow a row is known to the card alone (slotstore/rows.rs, the
//!   rows' slot counts): the renderer keeps one bit a title slot (the card wrote it last) and,
//!   per row, the round of the last record it sent for it. At each present it asks the card for
//!   the counts of some rows (`xp_present`); the question is a job in the stream, so its answer
//!   counts every record sent before it. A row whose followers are gone, with no record sent
//!   since the question, stops naming and showing its image (its descriptors stay); a record
//!   that names it again takes them back if the image is still the same one, else the row is
//!   written again. So the budget may evict an image whose row no slot uses, and an evicted
//!   image's row is never expanded from.
//! * **The route scan (step F).** An Execute's index slots are scanned once (`xp_fast`, from
//!   live/slots.rs `xp_scan`): a record of a row that is ready costs one load of the row's
//!   class word and one compact record in the job stream; every other record goes to the slot
//!   loop as before.
//! * **A slot the renderer writes itself** after the card expanded it is released first
//!   (`cpu_write`, from the one place every descriptor write passes: `slot_scope_check`).
//!
//! Renderer thread only.

use crate::descjob::Job;
use crate::slotstore::rows::{self, RowOp};
use crate::{VulkanBackend, VIEWS_AT, VIRT_SLOTS};
use ash::vk::Handle;

/// A row's state for the routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum State {
    /// Not written for this generation (or written since by something else): written at the
    /// next record that names it.
    #[default]
    Unmade,
    /// Records naming it are expanded on the card.
    Ready,
    /// Ready, but no slot is expanded from it: it names and shows no image (`unname`).
    Idle,
    /// Its records keep the renderer's slot write (a read hook, a view that is null or failed).
    Cpu,
}

#[derive(Clone, Copy, Default)]
struct Row {
    generation: u32,
    state: State,
    /// Title slots may follow it: it was ready since the card last said none does.
    followed: bool,
    /// The view address of its buffer view (0: none), which a slot expanded from it answers.
    va: u64,
    /// The texture it shows (0: none), its image and the image's epoch; whether the budget
    /// names it (`slot_set`).
    id: u64,
    image: u64,
    epoch: u64,
    named: bool,
}

/// What `route` says of a record of entry `e` at generation `g`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// Expand it (`expand_slot`).
    Card,
    /// Its row is to be written first (`row_begin`, the slot write, `row_end`).
    Row,
    /// The renderer's slot write.
    Cpu,
}

/// Why a record of a view-table entry kept the renderer's slot write (`Xp::cpu`).
pub const CPU_ROW: usize = 0;
pub const CPU_KIND: usize = 1;
pub const CPU_STALE: usize = 2;
pub const CPU_HEAP: usize = 3;
pub const CPU_WRITES: usize = 4;
const CPU_LABELS: [&str; 5] = [
    "live: slot records: to the CPU: the row needs the renderer at reads or shows no view (count only)",
    "live: slot records: to the CPU: the entry is no view the card expands (sampler, structure) (count only)",
    "live: slot records: to the CPU: a stale or unknown entry (count only)",
    "live: slot records: to the CPU: a slot of another heap (count only)",
    "live: slot records: to the CPU: an unordered view, a program can store through it (count only)",
];

#[derive(Default)]
pub struct Xp {
    /// Rows that left the card (entry, generation): the slots whose record names them leave
    /// live's slot cache (`xp_uncache_slots`, live/slots.rs `forget_slots`).
    pub(crate) left: Vec<(u32, u32)>,
    /// The card expands slots (the store has rows).
    pub(crate) on: bool,
    /// Asked for before the store is made (`slot_expand_wanted`): the check's one-in-N.
    wanted: Option<u32>,
    rows: Vec<Row>,
    /// Per entry, for the route scan: the class word (the row's generation with `CLASS_CARD`
    /// while its records go to the card with nothing else to do, else `CLASS_SLOW`), and the
    /// round (`round`) of the last record sent to the card for it.
    fast: Vec<[u32; 2]>,
    /// One bit a title slot: the card wrote it last (an expansion or a null record), so a write
    /// of the renderer's releases it first.
    card: Vec<u64>,
    /// The title heap's address (slot 0), from the first expansion.
    base: u64,
    /// Images held for the slots of freed entries: such a slot keeps showing the view of its
    /// record until the title writes it, as the renderer's own slots do. Per entry: the round
    /// the entry was freed in and the index the image is held by (`show_image`: an image is
    /// retired only once no index shows it), until the card says no slot shows a freed view of
    /// the entry in an answer to a later question.
    held: crate::fx::HashMap<u32, Vec<(u32, u32)>>,
    /// Holder indices free again, and the next new one (past every slot and raw twin).
    holders: Vec<u32>,
    next_holder: u32,
    /// The questions' round: a record sent or an image held is stamped with it, and a question
    /// asked later has a higher number.
    round: u32,
    /// Entries to ask the card about (their followers, the slots showing their freed views),
    /// and one bit an entry: it is in the queue.
    watch: std::collections::VecDeque<u32>,
    watched: Vec<u64>,
    /// The entry whose row is being written, and whether that write showed a view.
    building: Option<u32>,
    built: bool,
    /// Since the last `xp_counts`: records expanded, rows written, of them not ready, rows named
    /// again, rows that stopped naming, slots given back to the renderer, scans for a row's
    /// slots, slots uncached by them, expanded slots nulled on the card; records to the CPU by
    /// cause; then (step F) records the route scan sent to the card, rows asked about, answers
    /// that came too late (a record was sent since the question), images of freed entries let go.
    n: [u64; 14],
    cpu: [u64; 5],
}

/// A class word of a row whose records the scan may send to the card (with its generation), and
/// the word of every other row (no record's generation has bit 30).
const CLASS_CARD: u32 = 1 << 31;
const CLASS_SLOW: u32 = 1 << 30;

/// Rows asked about at a present, at most (48 KiB of staging; the queue goes round).
const ASK_MAX: usize = 4096;

#[inline(always)]
fn bit_take(bits: &mut [u64], i: u32) -> bool {
    let Some(w) = bits.get_mut(i as usize >> 6) else { return false };
    let had = *w >> (i & 63) & 1 != 0;
    *w &= !(1 << (i & 63));
    had
}

/// Sets bit `i`; whether it was set (true too past the end: nothing to do there).
#[inline(always)]
fn bit_put(bits: &mut [u64], i: u32) -> bool {
    let Some(w) = bits.get_mut(i as usize >> 6) else { return true };
    let had = *w >> (i & 63) & 1 != 0;
    *w |= 1 << (i & 63);
    had
}

/// The indices that hold the images of freed entries' slots (`Xp::held`): past every slot
/// index (`SLOT_STRIDES_COUNT`), so no descriptor, hook or per-slot bit is theirs.
const HOLDERS_AT: u32 = 1 << 21;

const N_LABELS: [&str; 14] = [
    "live: slot records: expanded on the card: entry rows (count only)",
    "live: slot records: rows written (count only)",
    "live: slot records: rows written that are not ready (count only)",
    "live: slot records: rows naming their image again, no write (count only)",
    "live: slot records: rows no slot uses any more (count only)",
    "live: slot records: expanded slots given back to the renderer's write (count only)",
    "live: slot records: scans for the slots of a row that left the card (count only)",
    "live: slot records: slots uncached by those scans (count only)",
    "live: slot records: expanded on the card: nulls, records that name no view (count only)",
    "live: slot records: images held for the slots of a freed entry (count only)",
    "live: slot records: route scan: sent to the card with one class load (count only)",
    "live: slot records: rows the card was asked about (count only)",
    "live: slot records: answers of the card too late, a record was sent since (count only)",
    "live: slot records: images of freed entries let go, no slot shows them (count only)",
];

/// `VKB_SLOT_EXPAND=1` (A/B until the game runs decide; docs/xuma/pass-b.md "Pass B v2"): the
/// records of view-table entries are expanded on the card. `Ok`: asked for, with the check's
/// one-in-N (`VKB_EXPAND_CHECK=N`, 0 without: one expansion in N is compared on the card with the
/// renderer's own bytes, a difference is a rule-32 error). `Err(Some(why))`: asked for and
/// refused, because something reads what each slot shows from the renderer's per-slot state,
/// which an expanded slot does not have. `Err(None)`: not asked for.
pub fn wanted(be: &VulkanBackend) -> Result<u32, Option<&'static str>> {
    if !std::env::var("VKB_SLOT_EXPAND").is_ok_and(|v| v == "1") {
        return Err(None);
    }
    if crate::direct_desc() {
        return Err(Some("BOXON_DIRECT_DESC=1: the shaders read the entries' descriptors themselves"));
    }
    if umem::mattrack::on() || crate::mattrack::texpresence::on() {
        return Err(Some("the material tracker is on (XUMA_MATTRACK, XUMA_TEXPRESENCE): it reads what each slot shows from the renderer's per-slot state"));
    }
    if be.watch.is_some() || ["VKB_WATCH_SHADER", "VKB_COVER", "VKB_WATCH_BIND"].iter().any(|v| std::env::var(v).is_ok()) {
        return Err(Some("a watch is on (VKB_WATCH_PIPELINE, VKB_WATCH_SHADER, VKB_COVER, VKB_WATCH_BIND): it reads each slot's view as the renderer wrote it"));
    }
    Ok(std::env::var("VKB_EXPAND_CHECK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

impl VulkanBackend {
    /// Before `use_direct_descriptors`: the store is to be made with the rows (pass B v2,
    /// `VKB_SLOT_EXPAND=1`). `check`: one expansion in this many is compared on the card with the
    /// renderer's own bytes (`VKB_EXPAND_CHECK`; 0: none).
    pub fn slot_expand_wanted(&mut self, check: u32) {
        self.xp.wanted = Some(check);
    }

    /// Whether records of view-table entries are expanded on the card.
    #[inline(always)]
    pub fn slot_expand(&self) -> bool {
        self.xp.on
    }

    /// The rows' setup for the store, if the expansion was asked for.
    pub(crate) fn xp_setup(&self) -> Option<rows::Setup> {
        let check = self.xp.wanted?;
        // Step C: the driver's buffer descriptors as templates, and where title memory is on the
        // device. A driver the model refuses keeps buffer views on the renderer's job, said here.
        let window = self.tm.as_ref().map_or(0, |t| t.m.device_bias());
        let sizes = [self.dsz[4], self.dsz[6], self.dsz[2], self.dsz[3]].map(|s| s as usize);
        // `VKB_EXPAND_BUFFERS=0` (a bisection switch while the crashes of vk331-vk338 are open,
        // pass-b.md): buffer views are not built on the card; entry rows still are.
        let templates = match crate::slotstore::bufdesc::Templates::probe(&self.dbx, sizes, 200) {
            Ok(_) if std::env::var("VKB_EXPAND_BUFFERS").is_ok_and(|v| v == "0") => {
                eprintln!("vkback: slot expansion: buffer views stay on the renderer's job (VKB_EXPAND_BUFFERS=0)");
                None
            }
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("vkback: slot expansion: buffer views stay on the renderer's job ({e})");
                None
            }
        };
        if window == 0 {
            eprintln!("vkback: slot expansion: buffer views stay on the renderer's job (no title window yet)");
        }
        let mut null = [[0u8; 64]; 7];
        for (b, n) in null.iter_mut().enumerate() {
            let blob = &self.null_blobs[b];
            n[..blob.len()].copy_from_slice(blob);
        }
        Some(rows::Setup {
            boff: std::array::from_fn(|i| self.boff.get(i).copied().unwrap_or(0)),
            dsz: self.dsz,
            null,
            heap_slots: self.cfg.heap_slots,
            views_at: VIEWS_AT,
            entries: crate::VIEW_ENTRIES,
            raw_twin: crate::RAW_TWIN,
            addr_at: crate::VIEW_ADDRESSES,
            window,
            templates,
            check,
        })
    }

    /// The store was made (`use_direct_descriptors`): with rows or not.
    pub(crate) fn xp_started(&mut self) {
        self.xp.on = self.slots.as_ref().is_some_and(|s| s.expands());
        if self.xp.on {
            self.xp.card = vec![0; (self.cfg.heap_slots as usize).div_ceil(64)];
            self.xp.watched = vec![0; (crate::VIEW_ENTRIES as usize).div_ceil(64)];
            // The rows' virtual slots resolve to their host indices from now on.
            self.rebuild_view_heaps();
        }
    }

    /// The view-table entry whose row's virtual slot `addr` is (`VIRT_SLOTS + 32 i`), where rows
    /// are written: with the expansion, or in direct mode (`crate::virtual_entry`).
    #[inline]
    pub fn row_entry(&self, addr: u64) -> Option<u32> {
        if self.xp.on {
            (addr >= VIRT_SLOTS && addr < VIRT_SLOTS + u64::from(crate::VIEW_ENTRIES) * 32 && (addr - VIRT_SLOTS) % 32 == 0).then(|| ((addr - VIRT_SLOTS) / 32) as u32)
        } else {
            crate::virtual_entry(addr)
        }
    }

    /// How a record of entry `e` at generation `generation`, current in the view table, is
    /// written into a title slot.
    pub fn xp_route(&mut self, e: u32, generation: u32) -> Route {
        if e >= crate::VIEW_ENTRIES {
            self.xp.cpu[CPU_STALE] += 1;
            return Route::Cpu;
        }
        let Some(&row) = self.xp.rows.get(e as usize) else { return Route::Row };
        if row.generation != generation {
            return Route::Row;
        }
        let index = VIEWS_AT + e;
        match row.state {
            State::Unmade => Route::Row,
            State::Cpu => {
                self.xp.cpu[CPU_ROW] += 1;
                Route::Cpu
            }
            State::Ready if self.read_hooks.contains(index) => {
                // (A hook that came to the row since: `row_hooked` was not told.)
                self.xp_row_hooked(e);
                self.xp.cpu[CPU_ROW] += 1;
                Route::Cpu
            }
            State::Ready => Route::Card,
            State::Idle => {
                // Its descriptors are still those of its image if the image is the same one.
                if row.image != 0 {
                    let Some(image) = self.images.get(&row.id).filter(|i| i.image.as_raw() == row.image && i.epoch == row.epoch).map(|i| i.image) else {
                        self.xp_state(e, State::Unmade);
                        return Route::Row;
                    };
                    self.show_image(index, Some(image));
                    if row.named {
                        self.slot_set(index, Some(row.id));
                    }
                    if self.read_hooks.contains(index) {
                        // (A twin made meanwhile: `slot_set` armed the row's hook.)
                        self.xp_state(e, State::Cpu);
                        self.xp.cpu[CPU_ROW] += 1;
                        return Route::Cpu;
                    }
                }
                self.xp_state(e, State::Ready);
                self.xp.n[3] += 1;
                Route::Card
            }
        }
    }

    /// The row of entry `e` is in `state` from here on: its class word for the route scan
    /// follows (the scan sends a record to the card only for a ready row whose slots answer no
    /// view address: a buffer view's slots do, per slot, through `xp_slot`). A ready row may
    /// have followers from here on and is asked about (`xp_present`).
    fn xp_state(&mut self, e: u32, state: State) {
        let row = &mut self.xp.rows[e as usize];
        row.state = state;
        if state == State::Ready {
            row.followed = true;
        }
        let class = if state == State::Ready && row.va == 0 { row.generation | CLASS_CARD } else { CLASS_SLOW };
        let watch = row.followed && !(state == State::Ready && row.image == 0);
        if self.xp.fast.len() <= e as usize {
            self.xp.fast.resize(self.xp.rows.len().max(e as usize + 1), [CLASS_SLOW, 0]);
        }
        self.xp.fast[e as usize][0] = class;
        if watch {
            self.xp_watch(e);
        }
    }

    /// The card is asked about entry `e` at a coming present.
    fn xp_watch(&mut self, e: u32) {
        if !bit_put(&mut self.xp.watched, e) {
            self.xp.watch.push_back(e);
        }
    }

    /// Whether the card may expand records of a view-table entry holding `view`: the resource
    /// its view names (0: none). Only a view a program reads and never stores through, of a kind
    /// whose slot write has a row's form: a shader view of a texture or a buffer with its
    /// description, a constant buffer view. `Err`: the cause it keeps the renderer's slot write
    /// (`CPU_*`): an unordered view (the module's text), a sampler, a ray-tracing structure's
    /// view, a view of placed memory, a view without description.
    pub fn xp_expandable(view: &frame::views::View) -> Result<u64, usize> {
        use frame::views::View;
        match view {
            View::Shader { resource, desc: Some(d) } if d[1] != crate::viewdesc::SRV_STRUCTURE => Ok(*resource),
            View::Constant { .. } => Ok(0),
            View::Unordered { .. } | View::Placed { unordered: true, .. } => Err(CPU_WRITES),
            _ => Err(CPU_KIND),
        }
    }

    /// For tests: what the store holds for host index `index` (every part's words, the stride
    /// word, the view address words) and the address the renderer answers for the slot at
    /// `addr` (`view_addr`). A row and a slot the renderer wrote with the same view hold the same.
    #[doc(hidden)]
    pub fn slot_contract(&self, index: u32, addr: u64) -> (Vec<u32>, u64) {
        let mut words = vec![];
        if let Some(store) = self.slots.as_ref() {
            for part in 0..9usize {
                let (b, i) = if part < 7 { (part, index) } else { (part - 3, index + crate::RAW_TWIN) };
                let at = (self.boff[b] + u64::from(i) * self.dsz[b]) / 4;
                words.extend((0..self.dsz[b] / 4).map(|k| store.word(0, at + k)));
            }
            words.push(store.word(2, u64::from(index)));
            words.push(store.word(2, crate::VIEW_ADDRESSES / 4 + u64::from(index) * 2));
            words.push(store.word(2, crate::VIEW_ADDRESSES / 4 + u64::from(index) * 2 + 1));
        }
        (words, self.view_addr.get_shared(addr))
    }

    /// For the study of the driver's buffer descriptors on this device: the storage-buffer
    /// descriptor of each (address, range), as hex.
    #[doc(hidden)]
    pub fn bufdesc_diag(&self, cases: &[(u64, u64)]) -> Vec<String> {
        let bias = self.tm.as_ref().map_or(0, |t| t.m.device_bias());
        let mut out = vec![format!("bias {bias:#x}")];
        for &(a, r) in cases {
            let d = crate::slotstore::bufdesc::driver_desc(&self.dbx, ash::vk::DescriptorType::STORAGE_BUFFER, self.dsz[4] as usize, a, r);
            out.push(format!("{a:#x}+{r:#x}: {}", d.iter().map(|b| format!("{b:02x}")).collect::<String>()));
        }
        out
    }

    /// Live forgot `n` slots of rows that left the card (`xp_left`).
    pub fn xp_uncached(&mut self, n: u64) {
        self.xp.n[7] += n;
    }

    /// A record kept the renderer's write for cause `why` (`CPU_*`), found by the caller.
    pub fn xp_to_cpu(&mut self, why: usize) {
        self.xp.cpu[why] += 1;
    }

    /// The row of entry `e` at `generation` is about to be written (the caller writes the
    /// entry's virtual slot through the ordinary slot write, then calls `xp_row_end`).
    pub fn xp_row_begin(&mut self, e: u32, generation: u32) {
        if self.xp.rows.len() <= e as usize {
            self.xp.rows.resize((e as usize + 1).next_power_of_two().max(1024), Row::default());
        }
        let row = &mut self.xp.rows[e as usize];
        if row.generation != generation {
            // (Slots expanded from another generation are the sweep's: `xp_entry_changed`.)
            *row = Row { generation, followed: row.followed, ..Row::default() };
        }
        // (Not ready while it is written: its records wait for `xp_row_end`.)
        self.xp_state(e, State::Unmade);
        self.xp.building = Some(e);
        self.xp.built = false;
        self.desc_job(Job::Row { entry: e, op: RowOp::Reset });
    }

    /// The slot write of the row being written showed a view at host index `index`.
    #[inline]
    pub(crate) fn xp_built(&mut self, index: u32) {
        if self.xp.building.is_some_and(|e| VIEWS_AT + e == index) {
            self.xp.built = true;
        }
    }

    /// The row's write is over. `resource`: the texture or buffer the entry's view names. True:
    /// the row is ready, records of this generation may be expanded from it.
    pub fn xp_row_end(&mut self, e: u32, generation: u32, resource: u64) -> bool {
        self.xp.building = None;
        self.xp.n[1] += 1;
        let index = VIEWS_AT + e;
        let ready = self.xp.built && !self.read_hooks.contains(index) && self.non_null_slots.contains(index);
        let image = self.shown.0.get(index as usize).copied().unwrap_or(0);
        // The address a slot answers for its view (`view_addr`, the draws' view-address words):
        // what the slot write of a buffer view records, a constant buffer view's included (its
        // stride-table address is 0, its `view_addr` is the buffer's); a texture's row has none.
        let va = if image == 0 { self.view_addr.get(VIRT_SLOTS + u64::from(e) * 32) } else { 0 };
        let (id, epoch) = match self.images.get(&resource).filter(|i| image != 0 && i.image.as_raw() == image) {
            Some(i) => (resource, i.epoch),
            None => (0, 0),
        };
        let named = self.slot_img.get(index as usize).is_some_and(|&x| x != 0);
        // (An image the row shows that is not its resource's own, a twin's or an alias's: a view
        // the renderer follows per slot.)
        let ready = ready && (image == 0 || id != 0);
        let row = &mut self.xp.rows[e as usize];
        (row.va, row.id, row.image, row.epoch, row.named) = (va, id, image, epoch, named);
        if ready {
            self.xp_state(e, State::Ready);
            self.desc_job(Job::Row { entry: e, op: RowOp::Ready(generation) });
        } else {
            let followed = row.followed;
            self.xp_state(e, State::Cpu);
            self.xp.n[2] += 1;
            if followed {
                self.xp_uncache_slots(e);
            }
        }
        ready
    }

    /// Title slot `index` (at `addr`) takes the row of entry `e` at `generation` on the card
    /// (`xp_route` said `Card`, or the row was just made ready). False: the slot is not the
    /// heap's the expansion serves (the caller writes it).
    pub fn xp_slot(&mut self, addr: u64, index: u32, e: u32, generation: u32) -> bool {
        let base = addr - u64::from(index) * 32;
        if self.xp.base == 0 {
            self.xp.base = base;
        }
        if self.xp.base != base || index >= self.cfg.heap_slots {
            self.xp.cpu[CPU_HEAP] += 1;
            return false;
        }
        if !bit_put(&mut self.xp.card, index) {
            // What the renderer's own write left at the slot goes (its image's naming, its
            // hooks); the stride entries are the expansion's to write.
            if self.slot_holds(index) {
                self.slot_reset(index);
                self.stride_owed = None;
            }
            // For the renderer's next write of the slot: it holds descriptors and stride entries.
            self.non_null_slots.insert(index);
            self.buffer_slots.insert(index);
            if self.derived.replicas.tracking() {
                self.derived.replicas.slots.remove(&index);
            }
        }
        // (Sent in this round: an answer to a question asked before does not count it.)
        self.xp.fast[e as usize][1] = self.xp.round;
        let va = self.xp.rows[e as usize].va;
        if self.view_addr.get(addr) != va {
            self.view_addr.insert_at(addr, Some(index), va);
        }
        self.desc_expand(index, e, generation);
        self.slot_writes.0 += 1;
        if !self.slot_retry.is_empty() {
            self.slot_retry.done(addr);
        }
        self.xp.n[0] += 1;
        true
    }

    /// The route scan's record (live/slots.rs `xp_scan`): title slot `index` (at `addr`), which
    /// missed live's slot cache, holds the record of entry `e` at `generation`. True: the row
    /// is ready with nothing for the renderer to do per slot, and the record went to the card:
    /// one load of the row's class word, the slot's bit, one compact record in the stream.
    /// False: the caller hands the record to the slot loop (`xp_route` and the rest), unchanged.
    #[inline]
    pub fn xp_fast(&mut self, addr: u64, index: u32, e: u32, generation: u32) -> bool {
        let Some(f) = self.xp.fast.get_mut(e as usize) else { return false };
        if f[0] != generation | CLASS_CARD || self.xp.base == 0 || addr.wrapping_sub(self.xp.base) != u64::from(index) * 32 || index >= self.cfg.heap_slots {
            return false;
        }
        // (A hook that came to the row since its making: the slot loop takes the row off the card.)
        if self.read_hooks.contains(VIEWS_AT + e) {
            return false;
        }
        f[1] = self.xp.round;
        if !bit_put(&mut self.xp.card, index) {
            // The renderer wrote the slot last: what it left there goes (as in `xp_slot`).
            if self.slot_holds(index) {
                self.slot_reset(index);
                self.stride_owed = None;
            }
            self.non_null_slots.insert(index);
            self.buffer_slots.insert(index);
            if self.derived.replicas.tracking() {
                self.derived.replicas.slots.remove(&index);
            }
        }
        // (The row's slots answer no view address: `CLASS_CARD`.)
        if self.view_addr.get(addr) != 0 {
            self.view_addr.insert_at(addr, Some(index), 0);
        }
        self.desc_expand(index, e, generation);
        self.slot_writes.0 += 1;
        if !self.slot_retry.is_empty() {
            self.slot_retry.done(addr);
        }
        self.xp.n[10] += 1;
        true
    }

    /// Title slot `index` (at `addr`) comes to hold a record that names no view (not a view's
    /// tag, or a stale entry). If the card expanded the slot, it is nulled there by one record,
    /// in every binding (the renderer's `write_null_slot` with its stride entries): true. False:
    /// the slot is the renderer's, which knows what of it is to be nulled.
    pub(crate) fn xp_null(&mut self, addr: u64, index: u32) -> bool {
        // (The card writes the null and the slot follows no row from then on: the renderer's
        // again, with nothing to release.)
        if index >= self.cfg.heap_slots || !bit_take(&mut self.xp.card, index) {
            return false;
        }
        // (As the renderer's books have a slot it nulled.)
        self.non_null_slots.remove(index);
        self.buffer_slots.remove(index);
        if self.view_addr.get(addr) != 0 {
            self.view_addr.insert_at(addr, Some(index), 0);
        }
        self.desc_job(Job::Expand { slot: index, rec: [rows::OP_NULL, 0, 0, 0] });
        self.xp.n[8] += 1;
        true
    }

    /// A descriptor write of the renderer is about to change host index `slot` (every such write
    /// passes here, `slot_scope_check`): a title slot the card expanded is released first, in
    /// stream order; a row written outside `xp_row_begin` .. `xp_row_end` is no longer what its
    /// state says.
    #[inline]
    pub(crate) fn xp_cpu_write(&mut self, slot: u32) {
        if slot < self.cfg.heap_slots {
            if bit_take(&mut self.xp.card, slot) {
                self.xp.n[5] += 1;
                let job = Job::Expand { slot, rec: [rows::OP_RELEASE, 0, 0, 0] };
                // (Not through `desc_job`: the write that follows is the slot's scope check.)
                if !self.aside.get_mut().collect(job)
                    && let Some(store) = self.slots.as_ref()
                {
                    store.expand(slot, [rows::OP_RELEASE, 0, 0, 0]);
                }
            }
        } else if let Some(e) = slot.checked_sub(VIEWS_AT).filter(|_| crate::entry_index(slot))
            && self.xp.building != Some(e)
            && self.xp.rows.get(e as usize).is_some_and(|row| row.state != State::Unmade)
        {
            // (Its slots follow by the sweep; its next record writes it again whole.)
            self.xp_state(e, State::Unmade);
        }
    }

    /// The row of entry `e` got a read hook (a twin of its depth texture was made): its records
    /// are the renderer's from now on, and so are the slots expanded from it at their next read.
    pub(crate) fn xp_row_hooked(&mut self, e: u32) {
        let Some(&row) = self.xp.rows.get(e as usize) else { return };
        if row.state == State::Ready || row.state == State::Idle {
            self.xp_state(e, State::Cpu);
            if row.followed {
                self.xp_uncache_slots(e);
            }
        }
    }

    /// The slots expanded from entry `e` leave live's slot cache: their next read writes them
    /// through the renderer. Until then they follow the row on the card. Which slots those are
    /// is read from the cache itself, where each holds the entry's record (`xp_left`, taken by
    /// live/slots.rs `forget_slots`).
    fn xp_uncache_slots(&mut self, e: u32) {
        let generation = self.xp.rows[e as usize].generation;
        self.xp.left.push((e, generation));
        self.xp.n[6] += 1;
    }

    /// The view table changed entry `e` (a new view, or freed): to generation `generation`. Its
    /// row shows nothing from the next slot update on. The slots expanded from the earlier
    /// generation are let go by the sweep as they are: on the console a record's bytes stay in
    /// the heap, so such a slot shows the freed view until the title writes it. The image is
    /// held behind them (an index of its own shows it) until the last was written again.
    pub fn xp_entry_changed(&mut self, e: u32, generation: u32) {
        let Some(&row) = self.xp.rows.get(e as usize) else { return };
        if row.generation == generation || e >= crate::VIEW_ENTRIES {
            return;
        }
        let index = VIEWS_AT + e;
        if row.followed {
            // (Before the row lets go of the image: it must never be shown nowhere in between.)
            let image = self.shown.0.get(index as usize).copied().unwrap_or(0);
            if image != 0 {
                let h = self.xp.holders.pop().unwrap_or_else(|| {
                    self.xp.next_holder += 1;
                    HOLDERS_AT + self.xp.next_holder
                });
                self.show_image(h, Some(ash::vk::Image::from_raw(image)));
                // Held until the card answers a later question with no slot showing a freed
                // view of the entry.
                self.xp.held.entry(e).or_default().push((self.xp.round, h));
                self.xp.n[9] += 1;
            }
            self.xp_watch(e);
        }
        if row.state != State::Unmade || row.followed || self.slot_holds(index) {
            self.xp.building = Some(e);
            self.slot_reset(index);
            self.write_null_slot(index);
            self.stride_zeros_owed();
            self.xp.building = None;
            self.desc_job(Job::Row { entry: e, op: RowOp::Generation(generation) });
        }
        // (Slots of the freed generation may still follow nothing but show its view: the entry
        // is asked about until the card says none is left.)
        self.xp.rows[e as usize] = Row { generation, ..Row::default() };
        self.xp_state(e, State::Unmade);
    }

    /// At a present: the card's answers about rows' slot counts are acted on, and the next
    /// rows are asked about.
    /// * A row no slot follows, with no record sent for it since the question, stops naming and
    ///   showing its image (its descriptors stay), so the budget sees the image as it sees one no
    ///   slot shows (C4 S3).
    /// * An image held for the slots of a freed entry is let go when no slot shows a freed view
    ///   of the entry in an answer to a question asked after the free (S4).
    ///
    /// The question is a job in the renderer's stream (`Job::Ask`): the update that answers it
    /// is gathered behind every record sent before it, and the answer is read when that
    /// update's submission completed (no predicted serial: slotstore/rows.rs `Asks`).
    pub fn xp_present(&mut self) {
        if !self.xp.on {
            return;
        }
        let answers = self.slots.as_ref().map_or(vec![], |s| s.answers());
        for (round, rows) in answers {
            for [e, followers, freed] in rows {
                let Some(&row) = self.xp.rows.get(e as usize) else { continue };
                // (An entry the pass refused keeps the words written at staging.)
                if followers == u32::MAX && freed == u32::MAX {
                    continue;
                }
                if freed == 0
                    && let Some(held) = self.xp.held.get_mut(&e)
                {
                    // (Held in a round before the question's: the free is in the answer.)
                    let mut gone = vec![];
                    held.retain(|&(at, h)| {
                        if at < round {
                            gone.push(h);
                        }
                        at >= round
                    });
                    if held.is_empty() {
                        self.xp.held.remove(&e);
                    }
                    for h in gone {
                        self.show_image(h, None);
                        self.xp.holders.push(h);
                        self.xp.n[13] += 1;
                    }
                }
                let index = VIEWS_AT + e;
                if followers == 0 && row.followed {
                    if self.xp.fast[e as usize][1] >= round {
                        // A record was sent since the question: the answer does not count it.
                        self.xp.n[12] += 1;
                    } else if row.state == State::Ready && row.image != 0 {
                        self.xp.rows[e as usize].followed = false;
                        if self.image_slots.remove(index) {
                            self.slot_set(index, None);
                            self.show_image(index, None);
                        }
                        self.xp_state(e, State::Idle);
                        self.xp.n[4] += 1;
                    } else if row.state != State::Ready {
                        // (A ready row stays "may have followers": the scan sends its records
                        // without telling the row.)
                        self.xp.rows[e as usize].followed = false;
                    }
                }
                let row = self.xp.rows[e as usize];
                if row.followed && !(row.state == State::Ready && row.image == 0) || self.xp.held.contains_key(&e) {
                    self.xp_watch(e);
                }
            }
        }
        if self.xp.watch.is_empty() {
            return;
        }
        let n = self.xp.watch.len().min(ASK_MAX);
        let entries: Vec<u32> = self.xp.watch.drain(..n).collect();
        for &e in &entries {
            bit_take(&mut self.xp.watched, e);
        }
        self.xp.n[11] += n as u64;
        // What is sent or held from here on is not in this question's answer.
        self.xp.round += 1;
        let round = self.xp.round;
        if let Some(store) = self.slots.as_ref() {
            store.ask(round, entries);
        }
        self.desc_job(Job::Ask { round });
    }

    /// The counts since the last call go to the profile (labels `N_LABELS`, `CPU_LABELS`), with
    /// the GPU time of the slot update's passes (`VKB_SLOT_PROF=1`).
    pub fn xp_counts(&mut self) {
        if !self.xp.on {
            return;
        }
        for (k, n) in std::mem::take(&mut self.xp.n).into_iter().enumerate() {
            self.pf_count_n(N_LABELS[k], n);
        }
        for (k, n) in std::mem::take(&mut self.xp.cpu).into_iter().enumerate() {
            self.pf_count_n(CPU_LABELS[k], n);
        }
    }

    /// The GPU time of the slot update's passes since the last call, into the profile.
    pub fn xp_pass_times(&mut self) {
        const PASSES: [&str; 5] = [
            "gpu: slot update: copies (VKB_SLOT_PROF, serialised)",
            "gpu: slot update: expansions (VKB_SLOT_PROF, serialised)",
            "gpu: slot update: sweeps (VKB_SLOT_PROF, serialised)",
            "gpu: slot update: checks (VKB_SLOT_PROF, serialised)",
            "gpu: slot update: rows' counts read back (VKB_SLOT_PROF, serialised)",
        ];
        if let Some(t) = self.slots.as_ref().and_then(|s| s.pass_times()) {
            for (k, (ns, n)) in t.into_iter().enumerate() {
                if n > 0 {
                    self.pf_add_n(PASSES[k], std::time::Duration::from_nanos(ns as u64), n);
                }
            }
        }
    }

    /// For tests, step G: the card's check of the rows' slot counts against the records sent
    /// (updates read back, rows compared, rows that differ, updates not compared), and step E:
    /// writes of a title slot the card owns with no release before (rule 32).
    #[doc(hidden)]
    pub fn slot_count_check(&self) -> Option<[u64; 5]> {
        let c = self.slots.as_ref()?.expand_counts()?;
        Some([c.count_updates, c.count_rows, c.count_differ, c.count_unstaged, c.unreleased])
    }

    /// For tests: whether the row of entry `e` names and shows its image (false: no slot
    /// follows it and it let go), and how many images are held for the slots of freed entries.
    #[doc(hidden)]
    pub fn xp_row_named(&self, e: u32) -> (bool, usize) {
        (self.xp.rows.get(e as usize).is_some_and(|r| r.state == State::Ready), self.xp.held.values().map(Vec::len).sum())
    }

    /// For tests and the stats line: what the store sent to the card and the card counted.
    pub fn slot_expand_counts(&self) -> Option<[u64; 11]> {
        let c = self.slots.as_ref()?.expand_counts()?;
        Some([c.sent[rows::OP_ENTRY as usize], c.sent[rows::OP_RELEASE as usize], c.rows_ready, c.sweeps, c.swept, c.swept_stale + c.swept_null, c.not_ready, c.checks, c.checked, c.mismatch, c.sent[rows::OP_BUFFER as usize]])
    }
}
