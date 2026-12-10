//! Pass B v2: slots the card expands itself (docs/xuma/pass-b.md "Pass B v2", CONTRACTS.md C4/C9).
//!
//! The title makes a view once and copies its record into a new table range for every draw: some
//! 72,000 records a frame, each of which the renderer translated again (the store was written
//! per slot). Here the translation is made once per view-table entry, into the entry's **row**:
//! the descriptors at host index `views_at + entry`, written by the renderer's ordinary slot
//! write (so every rule of that write holds for a row: the image it shows, its twin, its retries,
//! the budget's naming). A title slot that comes to hold the entry's record is not written by the
//! renderer: it sends one **expansion record** (slot, entry, generation), and the slot update's
//! second pass (shaders/slotexpand.comp) copies the row's descriptors to the slot on the card.
//!
//! What keeps that sound:
//! * **The parts mask.** A row's descriptor write touches some bindings only (a texture's shader
//!   view: binding 0; a constant buffer view: the uniform buffer and its raw twin). The store
//!   notes which parts of the row were written since the row was last reset ([`Rows::wrote`]);
//!   an expansion copies those parts, the stride word and the view address: byte for byte what
//!   the renderer's write of the same record into that slot stores (test
//!   `the_card_expands_records_as_the_cpu_writes_them`).
//! * **The source table and the sweep.** The card keeps, per title slot, the entry and
//!   generation it was expanded from (and by which update: the sweep of that same update has
//!   nothing to do for it). Every write of a row marks it changed; the update that
//!   carries the change runs the sweep (shaders/slotsweep.comp), which expands the row's slots
//!   again, or nulls them when the row is not ready. Slots of a row that is another generation's
//!   (the title freed the entry) are let go as they are: they keep the view of their record
//!   until the title writes them, and the renderer holds its image until then (expand.rs). So whatever the
//!   renderer does to a row (the image evicted, remade, replaced; a replica resolved; the entry
//!   freed) reaches every slot expanded from it at the same place of the queue, and an image a
//!   row stops showing is shown by no slot behind that place (C4).
//! * **Order.** Expansion records and row changes travel in the renderer's one stream of
//!   descriptor jobs (descjob.rs), so they are gathered with the slot scope they belong to
//!   (C9.4). Within an update the copies run first, then the expansions, then the sweep; the
//!   latest record of a slot wins, and a slot the renderer writes itself is released first
//!   ([`OP_RELEASE`]): the sweep leaves it alone.
//! * **A slot's last writer in an update wins whole.** A write of the renderer to a title slot
//!   that has a record pending turns the record into a release ([`Rows::wrote`]): the copies run
//!   before the expansions, so the record would otherwise land over the later write.
//! * **A title slot the card expanded is the card's (step E).** The store keeps one bit a title
//!   slot: an entry record was applied there and no release, null or buffer record since. A
//!   write of the store's copy of such a slot (or of a slot with an entry record pending)
//!   that no release came before is a rule-32 error ([`Rows::wrote`]): the store's copy of an
//!   owned slot is not the slot's content, and the copy pass would put the renderer's bytes
//!   under a slot the sweep keeps writing. Nothing reads the store's copy of a title slot
//!   with the expansion on (`opwatch` reads a stride word only under a watch, which refuses
//!   the expansion: expand.rs `wanted`).
//! * **Nothing silent.** The renderer routes to the card only records of rows it made ready. A
//!   record that reaches a row that is not ready is written null and counted on the card; the
//!   count is read back when the submission completed and is a rule-32 error ([`Rows::judge`]).
//!   With `VKB_EXPAND_CHECK=N` one expansion in N is compared on the card, after the passes,
//!   with the bytes the renderer's write stores (shaders/slotcheck.comp); a difference is a
//!   rule-32 error.
//!
//! * **The rows' slot counts (step G).** The card keeps, per row, how many title slots follow it
//!   and how many still show the view of a generation the title freed (shaders/slotrows.glsl
//!   `rowcnt`): every expansion, release and sweep moves them with the source table. An update's
//!   last pass (shaders/slotcounts.comp) writes the counts of the rows it names into its staging,
//!   read when its submission completed. While the renderer sees every record
//!   (`VKB_EXPAND_CHECK`), the store derives the same counts from the records it stages
//!   ([`Tally`]) and each update's rows are compared: a difference is a rule-32 error.
//!
//! Threads: as the store's. Records and row changes are written by the threads that run the
//! descriptor jobs (a slot's and a row's jobs stay on one thread, `descjob::slot_key`), never
//! during a gather.

use super::{Bits, Store, BLOCK};
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

/// What an expansion record does to its slot (word 0, bits 0-3; shaders/slotexpand.comp).
pub(crate) const OP_RELEASE: u32 = 0;
pub(crate) const OP_ENTRY: u32 = 1;
pub(crate) const OP_NULL: u32 = 2;
pub(crate) const OP_BUFFER: u32 = 3;

/// Bytes of an expansion record in staging: the slot and the record's four words.
pub(crate) const RECORD: u64 = 20;

/// A row's first word in the row table: the entry's generation and two flags.
pub(crate) const ROW_GEN: u32 = 0x3fff_ffff;
const ROW_CHANGED: u32 = 1 << 30;
const ROW_READY: u32 = 1 << 31;

/// The row table is buffer 3 of the store.
const INFO: u8 = 3;

/// Bytes of a counts record in staging: an entry and its two counts (shaders/slotcounts.comp).
pub(crate) const COUNT_RECORD: u64 = 12;

/// A slot's generation word once its entry was freed (shaders/slotrows.glsl `GEN_ORPHAN`).
const GEN_ORPHAN: u32 = u32::MAX;

/// Words of the card's counters (shaders/slotrows.glsl `COUNT_*`).
const COUNTERS: usize = 8;

/// The record of a view-table entry: the slot takes the row of `entry` at `generation`.
#[inline]
pub(crate) fn entry_record(entry: u32, generation: u32) -> [u32; 4] {
    [OP_ENTRY, entry, generation, 0]
}

/// The record of a buffer view named whole: `kind` 0 a constant buffer view, 1 a shader view,
/// 2 an unordered view; `stride` its stride word, `addr` its title address, `len` its bytes.
#[inline]
pub(crate) fn buffer_record(kind: u32, stride: u32, addr: u64, len: u32) -> [u32; 4] {
    [OP_BUFFER | kind << 4 | (stride & 0xffff) << 8, addr as u32, (addr >> 32) as u32, len]
}

/// A change of a row's state, made by the renderer around its write of the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowOp {
    /// The row is about to be written again: not ready, no parts.
    Reset,
    /// The row holds the view of the entry at this generation: records naming it may expand.
    Ready(u32),
    /// The entry has this generation now and no view yet (it was freed or given another view):
    /// slots expanded from an earlier generation are nulled by the sweep.
    Generation(u32),
}

/// The descriptor layout the card expands for.
#[derive(Clone)]
pub(crate) struct Setup {
    /// Each binding's byte offset in the resource descriptor buffer, and its descriptor's bytes.
    pub boff: [u64; 7],
    pub dsz: [u64; 7],
    /// Each binding's null descriptor (`dsz` bytes of it).
    pub null: [[u8; 64]; 7],
    /// Title slots: the indices the card may expand into.
    pub heap_slots: u32,
    /// Host index of entry 0's row, and the rows.
    pub views_at: u32,
    pub entries: u32,
    /// A raw twin sits this many slots above its slot (bindings 4 and 5).
    pub raw_twin: u32,
    /// Byte offset of the view addresses in the stride table (8 bytes a slot).
    pub addr_at: u64,
    /// The device address of title address 0 (buffer views named whole; 0: none are sent).
    pub window: u64,
    /// The driver's buffer descriptor templates (None: no buffer record is sent).
    pub templates: Option<super::bufdesc::Templates>,
    /// `VKB_EXPAND_CHECK`: one expansion in this many is compared on the card (0: none).
    pub check: u32,
}

/// What the store sent to the card and what the card counted, since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Records sent, by op (`OP_*`).
    pub sent: [u64; 4],
    /// Rows made ready, and sweeps dispatched.
    pub rows_ready: u64,
    pub sweeps: u64,
    /// Check records sent.
    pub checks: u64,
    /// On the card: expansions from a row that was not ready (rule 32), slots the sweep expanded
    /// again, nulled for a stale generation, nulled for a row not ready, check records compared,
    /// check records that differ (rule 32).
    pub not_ready: u64,
    pub swept: u64,
    pub swept_stale: u64,
    pub swept_null: u64,
    pub checked: u64,
    pub mismatch: u64,
    /// Step G: updates whose rows' counts were read back, rows compared, rows that differ
    /// (rule 32), updates whose counts could not be staged.
    pub count_updates: u64,
    pub count_rows: u64,
    pub count_differ: u64,
    pub count_unstaged: u64,
    /// Step E: writes of a title slot the card owns with no release before (rule 32).
    pub unreleased: u64,
}

/// The rows' slot counts as the records staged so far imply them (step G's check, the store's
/// side): what the card's `rowcnt` must hold behind each update. Per-slot work, so kept only
/// while the check is on (`Setup::check`).
struct Tally {
    /// Per title slot: the entry it was expanded from plus one, and its generation then
    /// (`GEN_ORPHAN`: of a generation already freed when its record was applied).
    src: Vec<[u32; 2]>,
    /// Per entry: its generation in the row table, slots that follow it, slots that show a freed
    /// generation's view; the update that last touched it (`touched` holds it once an update).
    rows: Vec<[u32; 4]>,
    touched: Vec<u32>,
    /// Counts read back by updates in flight: where the card writes them, what they must be,
    /// the serial of the submission that carries them (None: gathered, not recorded yet).
    open: Vec<(u64, *const u32, Vec<[u32; 3]>, Option<u64>)>,
}

// SAFETY: the pointers are into the store's staging chunks, which live as long as the store and
// are read only once their submission completed (`Rows::judge_counts`).
unsafe impl Send for Tally {}

impl Tally {
    #[inline]
    fn touch(&mut self, e: u32, epoch: u32) {
        let r = &mut self.rows[e as usize];
        if r[3] != epoch {
            r[3] = epoch;
            self.touched.push(e);
        }
    }

    /// The slot leaves the row its source words name.
    #[inline]
    fn leave(&mut self, slot: u32, epoch: u32) {
        let [e1, generation] = self.src[slot as usize];
        if e1 != 0 {
            let r = &mut self.rows[e1 as usize - 1];
            // (A slot of a generation the row left is counted with the freed ones: the card's
            // sweep moved it there in the update that carried the change.)
            let which = if generation == GEN_ORPHAN || generation != r[0] { 2 } else { 1 };
            r[which] = r[which].wrapping_sub(1);
            self.touch(e1 - 1, epoch);
        }
    }
}

/// What a gather takes of the rows' state (`Rows::begin`).
pub(super) struct Plan {
    /// The slots with a pending record.
    pub(super) slots: Vec<u32>,
    /// The rows that changed.
    rows: Vec<u32>,
    /// Of `slots`, those whose expansion is compared.
    pub(super) checks: Vec<u32>,
    pub(super) sweep: bool,
    /// The update's number among those with expansions or a sweep (never 0).
    pub(super) epoch: u32,
}

pub(crate) struct Rows {
    lay: Setup,
    /// On the card: the row table (the store's buffer 3), the source table, the counters, the
    /// parameters and the buffer descriptor templates.
    info: crate::dev::Buf,
    src: crate::dev::Buf,
    counters: crate::dev::Buf,
    params: crate::dev::Buf,
    tab: Option<crate::dev::Buf>,
    /// The passes' pipelines: expansions, sweep, check.
    pipes: [(vk::Pipeline, vk::PipelineLayout); 4],
    /// The latest record of each title slot, and which slots have one since the last gather.
    pend: Box<[std::cell::UnsafeCell<[u32; 4]>]>,
    pend_bits: Bits,
    /// Rows written since the last gather.
    changed: Bits,
    /// Rows a slot was expanded from by an update before the one being gathered: only a change
    /// of such a row needs the sweep (a row first written has no slot yet, and the slots an
    /// update expands hold what the row holds in that update).
    had: Bits,
    /// Rows whose changed flag the device's row table holds set (cleared with the next update).
    flagged: Mutex<Vec<u32>>,
    /// Entry expansions seen by the check's one-in-N.
    check_tick: AtomicU64,
    /// Updates with expansions or a sweep so far (`Plan::epoch`).
    epoch: std::sync::atomic::AtomicU32,
    sent: [AtomicU64; 4],
    rows_ready: AtomicU64,
    sweeps: AtomicU64,
    checks: AtomicU64,
    /// Records a later write of the renderer to their slot overtook (made releases).
    overtaken: AtomicU64,
    /// The card's counts already judged (`judge`): not ready, mismatches.
    judged: [AtomicU64; 2],
    /// Step G: the rows' slot counts on the card (two words an entry), the counts the records
    /// imply (with the check only), and what was compared: updates, rows, rows that differ,
    /// updates left out for want of staging.
    rowcnt: crate::dev::Buf,
    tally: Option<Mutex<Tally>>,
    counted: [AtomicU64; 4],
    /// The renderer's questions about rows' slot counts (`ask`).
    asks: Mutex<Asks>,
    /// Step E: one bit a title slot, the card owns it (an entry record was staged for it and no
    /// other record since); and the writes of such slots that no release came before (rule 32).
    owned: Box<[AtomicU64]>,
    unreleased: AtomicU64,
}

/// Questions the renderer asks about rows' slot counts (naming by row: a row whose followers
/// are gone stops naming its image, an image held for a freed entry's slots is let go when none
/// is left). A question has the renderer's round number and a place in its stream of jobs: it
/// is answered by the first update gathered behind that place, so the answer counts every
/// record sent before the question.
#[derive(Default)]
struct Asks {
    /// Asked, their place in the stream not reached yet: (round, entries).
    parked: Vec<(u32, Vec<u32>)>,
    /// The stream reached the questions up to this round.
    reached: u32,
    /// In an update: (staging address, where the card writes, entries, round, the serial of
    /// the submission that carries it once recorded).
    open: Vec<(u64, *const u32, u32, u32, Option<u64>)>,
    /// Read back from completed submissions: (round, [entry, followers, slots showing a freed
    /// view]).
    answers: Vec<(u32, Vec<[u32; 3]>)>,
    /// Questions answered, and gathers that had no staging for them (asked again by the next).
    answered: u64,
    unstaged: u64,
}

// SAFETY: as `Tally`'s: pointers into the store's staging, read once their submission completed.
unsafe impl Send for Asks {}

impl Rows {
    pub(super) fn new(d: &crate::dev::Dev, lay: Setup, [desc, strides]: [u64; 2]) -> Result<Rows, String> {
        if lay.dsz.iter().any(|&s| s == 0 || s % 4 != 0 || s > 64) || lay.boff.iter().any(|&o| o % 4 != 0 || o >> 34 != 0) {
            return Err(format!("slot expansion: descriptor layout not in whole words (sizes {:?}, offsets {:?})", lay.dsz, lay.boff));
        }
        if lay.heap_slots > lay.views_at || u64::from(lay.views_at) + u64::from(lay.entries) > u64::from(lay.raw_twin) || lay.entries == 0 || lay.addr_at % 4 != 0 {
            return Err(format!("slot expansion: {} title slots, rows {}+{}, raw twins at {}: the ranges overlap", lay.heap_slots, lay.views_at, lay.entries, lay.raw_twin));
        }
        if lay.templates.as_ref().is_some_and(|t| t.size as u64 != lay.dsz[4] || lay.dsz[5] != lay.dsz[4] || lay.dsz[6] != lay.dsz[4]) {
            return Err("slot expansion: the buffer descriptor templates are not the bindings' size".into());
        }
        let acc = umem::budget::Account::Other("slot rows");
        let dev_use = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let mut made: Vec<crate::dev::Buf> = vec![];
        let result = (|| -> Result<Rows, String> {
            let info_bytes = (u64::from(lay.entries) * 8).next_multiple_of(BLOCK);
            let mut buf = |size: u64, host: bool| -> Result<crate::dev::Buf, String> {
                let b = d.buffer(acc, size, if host { vk::BufferUsageFlags::STORAGE_BUFFER } else { dev_use }, host)?;
                // (A second handle to free it by if a later step fails.)
                made.push(crate::dev::Buf { buf: b.buf, mem: b.mem, ptr: b.ptr, size: b.size, addr: b.addr });
                Ok(b)
            };
            let info = buf(info_bytes, false)?;
            let src = buf(u64::from(lay.heap_slots) * 12, false)?;
            let rowcnt = buf(u64::from(lay.entries) * 8, false)?;
            let counters = buf(COUNTERS as u64 * 4, true)?;
            let tab_words = lay.templates.as_ref().map(|t| t.words());
            let tab = match &tab_words {
                Some(w) => Some(buf(w.len() as u64 * 4, true)?),
                None => None,
            };
            let check_words = 5 + (0..9).map(|p| lay.dsz[part_binding(p)] / 4).sum::<u64>();
            let words = params(&lay, [desc, strides, info.addr, src.addr, counters.addr, tab.as_ref().map_or(0, |t| t.addr)], check_words as u32, rowcnt.addr);
            let params = buf(words.len() as u64 * 4, true)?;
            // SAFETY: the host buffers are mapped, coherent and as large as written; the device
            // buffers are filled with zeros by a submission waited for.
            unsafe {
                std::ptr::write_bytes(counters.ptr, 0, COUNTERS * 4);
                std::ptr::copy_nonoverlapping(words.as_ptr(), params.ptr.cast::<u32>(), words.len());
                if let (Some(t), Some(w)) = (&tab, &tab_words) {
                    std::ptr::copy_nonoverlapping(w.as_ptr(), t.ptr.cast::<u32>(), w.len());
                }
                let (a, b, c) = (info.buf, src.buf, rowcnt.buf);
                d.one_shot(|cb| {
                    d.dev.cmd_fill_buffer(cb, a, 0, vk::WHOLE_SIZE, 0);
                    d.dev.cmd_fill_buffer(cb, b, 0, vk::WHOLE_SIZE, 0);
                    d.dev.cmd_fill_buffer(cb, c, 0, vk::WHOLE_SIZE, 0);
                })?;
            }
            let mut pipes = [(vk::Pipeline::null(), vk::PipelineLayout::null()); 4];
            let codes: [&[u8]; 4] = [
                include_bytes!(concat!(env!("OUT_DIR"), "/slotcounts.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/slotexpand.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/slotsweep.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/slotcheck.spv")),
            ];
            for (i, code) in codes.iter().enumerate() {
                match super::compute_pipeline(&d.dev, code, 24) {
                    Ok(p) => pipes[i] = p,
                    Err(e) => {
                        // SAFETY: made just above, used by nothing.
                        unsafe {
                            for &(p, l) in &pipes[..i] {
                                d.dev.destroy_pipeline(p, None);
                                d.dev.destroy_pipeline_layout(l, None);
                            }
                        }
                        return Err(e);
                    }
                }
            }
            Ok(Rows {
                pend: (0..lay.heap_slots).map(|_| std::cell::UnsafeCell::new([0u32; 4])).collect(),
                pend_bits: Bits::new(u64::from(lay.heap_slots)),
                changed: Bits::new(u64::from(lay.entries)),
                had: Bits::new(u64::from(lay.entries)),
                flagged: Mutex::new(vec![]),
                check_tick: AtomicU64::new(0),
                epoch: std::sync::atomic::AtomicU32::new(0),
                sent: Default::default(),
                rows_ready: AtomicU64::new(0),
                sweeps: AtomicU64::new(0),
                checks: AtomicU64::new(0),
                overtaken: AtomicU64::new(0),
                judged: Default::default(),
                tally: (lay.check != 0).then(|| {
                    Mutex::new(Tally { src: vec![[0; 2]; lay.heap_slots as usize], rows: vec![[0; 4]; lay.entries as usize], touched: vec![], open: vec![] })
                }),
                counted: Default::default(),
                asks: Default::default(),
                owned: (0..(lay.heap_slots as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
                unreleased: AtomicU64::new(0),
                rowcnt,
                lay: lay.clone(),
                info,
                src,
                counters,
                params,
                tab,
                pipes,
            })
        })();
        if result.is_err() {
            for b in made {
                d.free_buf(b);
            }
        }
        result
    }

    pub(super) fn info_bytes(&self) -> u64 {
        self.info.size
    }

    pub(super) fn info_addr(&self) -> u64 {
        self.info.addr
    }

    /// Whether buffer views named whole may be sent (`OP_BUFFER`): the device address of title
    /// address 0, when the driver's templates were read.
    pub(super) fn window(&self) -> Option<u64> {
        (self.tab.is_some() && self.lay.window != 0).then_some(self.lay.window)
    }

    pub(super) fn heap_slots(&self) -> u32 {
        self.lay.heap_slots
    }

    /// Bytes of a check record.
    pub(super) fn check_record(&self) -> u64 {
        (5 + (0..9).map(|p| self.lay.dsz[part_binding(p)] / 4).sum::<u64>()) * 4
    }

    /// Title slot `slot` comes to hold `rec`.
    #[inline]
    pub(super) fn pend(&self, slot: u32, rec: [u32; 4]) {
        let Some(cell) = self.pend.get(slot as usize) else {
            umem::loud::invariant("slot expansion: a record for a slot past the title's (not applied)", || format!("vkback: slot {slot} of {} {rec:x?}", self.lay.heap_slots));
            return;
        };
        if rec[0] & 15 == OP_BUFFER && (self.tab.is_none() || self.lay.window == 0) {
            umem::loud::invariant("slot expansion: a buffer record without the driver's templates (not applied)", || format!("vkback: slot {slot} {rec:x?}"));
            return;
        }
        // SAFETY: a slot's records are written by one thread at a time and read by a gather that
        // runs when no writer does (the module's text).
        unsafe { *cell.get() = rec };
        self.pend_bits.set(u64::from(slot));
    }

    /// The row of `entry` changes state.
    pub(super) fn row(&self, store: &Store, entry: u32, op: RowOp) {
        if entry >= self.lay.entries {
            umem::loud::invariant("slot expansion: a row past the row table (not changed)", || format!("vkback: entry {entry} of {} {op:?}", self.lay.entries));
            return;
        }
        let at = u64::from(entry) * 2;
        if umem::wring::on() {
            let (g, k) = match op {
                RowOp::Reset => (0, 0),
                RowOp::Ready(g) => (g, 1),
                RowOp::Generation(g) => (g, 2),
            };
            umem::wring::note(umem::wring::ROW, u64::from(entry), 0, u64::from(g), k);
        }
        match op {
            RowOp::Reset => {
                store.set_word(INFO, at, store.word(INFO, at) & ROW_GEN | ROW_CHANGED);
                store.set_word(INFO, at + 1, 0);
            }
            RowOp::Ready(generation) => {
                store.set_word(INFO, at, generation & ROW_GEN | ROW_CHANGED | ROW_READY);
                self.rows_ready.fetch_add(1, Relaxed);
            }
            RowOp::Generation(generation) => {
                store.set_word(INFO, at, generation & ROW_GEN | ROW_CHANGED);
                store.set_word(INFO, at + 1, 0);
            }
        }
        self.changed.set(u64::from(entry));
    }

    /// The store wrote `off` of buffer `sel`: if that is a part of a row, the row has that part
    /// and has changed.
    #[inline]
    pub(super) fn wrote(&self, store: &Store, sel: u8, off: u64) {
        let lay = &self.lay;
        let (index, part) = match sel {
            0 => {
                let Some(b) = (0..7).rev().find(|&b| off >= lay.boff[b]) else { return };
                let index = (off - lay.boff[b]) / lay.dsz[b];
                if (b == 4 || b == 5) && index >= u64::from(lay.raw_twin) {
                    (index - u64::from(lay.raw_twin), Some(b as u32 + 3))
                } else {
                    (index, Some(b as u32))
                }
            }
            // A stride word or a view address (both are copied with every expansion).
            2 if off < lay.addr_at => (off / 4, None),
            2 => ((off - lay.addr_at) / 8, None),
            _ => return,
        };
        if index < u64::from(lay.heap_slots) {
            // A title slot: a record pending for it is older than this write.
            let entry = if self.pend_bits.contains(index) {
                // SAFETY: a slot's records and writes are one thread's (the module's text).
                let rec = unsafe { &mut *self.pend[index as usize].get() };
                let op = rec[0] & 15;
                if op != OP_RELEASE {
                    *rec = [OP_RELEASE, 0, 0, 0];
                    self.overtaken.fetch_add(1, Relaxed);
                }
                op == OP_ENTRY
            } else {
                self.owned[index as usize >> 6].load(Relaxed) >> (index & 63) & 1 != 0
            };
            // Step E: the card owns the slot (an entry record applied or pending) and the
            // renderer writes it with no release before: its bytes would lie under a slot the
            // sweep keeps writing. (A pending record was made a release above: the write wins.)
            if entry {
                self.unreleased.fetch_add(1, Relaxed);
                umem::loud::invariant("slot expansion: the renderer wrote a title slot the card owns with no release before it", || format!("vkback: slot {index}, buffer {sel} +{off:#x}"));
            }
            return;
        }
        let Some(entry) = index.checked_sub(u64::from(lay.views_at)).filter(|&e| e < u64::from(lay.entries)) else { return };
        let at = entry * 2;
        if let Some(p) = part {
            let mask = store.word(INFO, at + 1);
            if mask >> p & 1 == 0 {
                store.set_word(INFO, at + 1, mask | 1 << p);
            }
        }
        let w = store.word(INFO, at);
        if w & ROW_CHANGED == 0 {
            store.set_word(INFO, at, w | ROW_CHANGED);
        }
        self.changed.set(entry);
    }

    /// A gather begins: what it takes of the rows' state. The changed flags of the rows of the
    /// update before are cleared in the row table's copy (this update's copies carry that).
    pub(super) fn begin(&self, store: &Store) -> Plan {
        let mut taken = vec![];
        self.changed.take(&mut taken);
        let rows: Vec<u32> = super::indices(&taken).map(|e| e as u32).collect();
        {
            let mut flagged = super::lock(&self.flagged);
            // (Both in entry order.)
            let mut now = rows.iter().copied().peekable();
            for &e in flagged.iter() {
                while now.peek().is_some_and(|&n| n < e) {
                    now.next();
                }
                if now.peek() != Some(&e) {
                    let at = u64::from(e) * 2;
                    store.set_word(INFO, at, store.word(INFO, at) & !ROW_CHANGED);
                }
            }
            flagged.clone_from(&rows);
        }
        taken.clear();
        self.pend_bits.take(&mut taken);
        let slots: Vec<u32> = super::indices(&taken).map(|s| s as u32).collect();
        let mut checks = vec![];
        if self.lay.check != 0 {
            for &slot in &slots {
                // SAFETY: no writer runs during a gather.
                let rec = unsafe { *self.pend[slot as usize].get() };
                if rec[0] & 15 != OP_ENTRY || !self.check_tick.fetch_add(1, Relaxed).is_multiple_of(u64::from(self.lay.check)) {
                    continue;
                }
                // (Only an expansion the card makes: a row not ready is its own error.)
                let w = store.word(INFO, u64::from(rec[1]) * 2);
                if rec[1] < self.lay.entries && w & ROW_READY != 0 && w & ROW_GEN == rec[2] {
                    checks.push(slot);
                }
            }
        }
        let sweep = rows.iter().any(|&e| self.had.contains(u64::from(e)));
        // (A number of its own only for an update the card's source table sees.)
        let epoch = if sweep || !slots.is_empty() { self.epoch.fetch_add(1, Relaxed).wrapping_add(1).max(1) } else { 0 };
        Plan { sweep, slots, rows, checks, epoch }
    }

    /// The gather could not be staged: what it took is pending again.
    pub(super) fn put_back(&self, plan: Plan) {
        for s in plan.slots {
            self.pend_bits.set(u64::from(s));
        }
        for e in plan.rows {
            self.changed.set(u64::from(e));
        }
    }

    /// Writes the gather's expansion and check records into their staging pieces.
    pub(super) fn stage(&self, store: &Store, plan: &Plan, expand: &[super::Piece], check: &[super::Piece]) {
        let mut pieces = expand.iter();
        let (mut at, mut room) = (std::ptr::null_mut::<u32>(), 0u32);
        for &slot in &plan.slots {
            if room == 0 {
                let &(ptr, _, count, _) = pieces.next().expect("pieces for every record");
                (at, room) = (ptr, count);
            }
            // SAFETY: no writer runs during a gather; `at` has room for one record.
            unsafe {
                let rec = *self.pend[slot as usize].get();
                self.sent[(rec[0] & 3) as usize].fetch_add(1, Relaxed);
                // Step E: the slot is the card's behind an entry record, the renderer's behind
                // any other.
                let (word, bit) = (&self.owned[slot as usize >> 6], 1u64 << (slot & 63));
                if rec[0] & 15 == OP_ENTRY {
                    word.fetch_or(bit, Relaxed);
                } else {
                    word.fetch_and(!bit, Relaxed);
                }
                if rec[0] & 15 == OP_ENTRY && rec[1] < self.lay.entries {
                    self.had.set(u64::from(rec[1]));
                }
                at.write_unaligned(slot);
                for (k, w) in rec.iter().enumerate() {
                    at.add(1 + k).write_unaligned(*w);
                }
                at = at.add(5);
            }
            room -= 1;
        }
        if plan.sweep {
            self.sweeps.fetch_add(1, Relaxed);
        }
        let lay = &self.lay;
        let words = (self.check_record() / 4) as usize;
        let mut pieces = check.iter();
        let (mut at, mut room) = (std::ptr::null_mut::<u32>(), 0u32);
        let mut rec = vec![0u32; words];
        for &slot in &plan.checks {
            if room == 0 {
                let &(ptr, _, count, _) = pieces.next().expect("pieces for every check");
                (at, room) = (ptr, count);
            }
            // SAFETY: no writer runs during a gather.
            let entry = unsafe { (*self.pend[slot as usize].get())[1] };
            // What the renderer's write of this record into the slot stores: the row's parts as
            // the store holds them (the row is that write, made at the row's index).
            let row = u64::from(lay.views_at) + u64::from(entry);
            let mask = store.word(INFO, u64::from(entry) * 2 + 1);
            rec.fill(0);
            rec[0] = slot;
            rec[1] = mask;
            rec[2] = store.word(2, row);
            rec[3] = store.word(2, lay.addr_at / 4 + row * 2);
            rec[4] = store.word(2, lay.addr_at / 4 + row * 2 + 1);
            let mut k = 5;
            for part in 0..9 {
                let b = part_binding(part);
                let n = (lay.dsz[b] / 4) as usize;
                if mask >> part & 1 != 0 {
                    let index = if part < 7 { row } else { row + u64::from(lay.raw_twin) };
                    let from = (lay.boff[b] + index * lay.dsz[b]) / 4;
                    for (i, w) in rec[k..k + n].iter_mut().enumerate() {
                        *w = store.word(0, from + i as u64);
                    }
                }
                k += n;
            }
            // SAFETY: `at` has room for one record of `words` words.
            unsafe {
                std::ptr::copy_nonoverlapping(rec.as_ptr(), at, words);
                at = at.add(words);
            }
            room -= 1;
            self.checks.fetch_add(1, Relaxed);
        }
    }

    /// Records one piece of pass `kind` (`bind`: the pass begins here).
    ///
    /// # Safety
    /// `cb` is being recorded; the piece's staging lives until its submission completed.
    pub(super) unsafe fn dispatch(&self, dev: &ash::Device, cb: vk::CommandBuffer, kind: u8, addr: u64, count: u32, epoch: u32, bind: bool) {
        // (The passes' pipelines in the order made: counts, expansions, sweep, check.)
        let (pipe, layout) = self.pipes[if kind == super::COUNTS { 0 } else { usize::from(kind) }];
        let mut pc = [0u8; 24];
        pc[..8].copy_from_slice(&self.params.addr.to_le_bytes());
        pc[8..16].copy_from_slice(&addr.to_le_bytes());
        pc[16..20].copy_from_slice(&count.to_le_bytes());
        pc[20..].copy_from_slice(&epoch.to_le_bytes());
        // SAFETY: the caller's.
        unsafe {
            if bind {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            }
            dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            dev.cmd_dispatch(cb, count.div_ceil(64), 1, 1);
        }
    }

    fn card(&self) -> [u32; COUNTERS] {
        // SAFETY: the counters' mapping, `COUNTERS` words; the card adds to them while this
        // reads (each word is read whole).
        std::array::from_fn(|i| unsafe { std::ptr::read_volatile(self.counters.ptr.cast::<u32>().add(i)) })
    }

    pub(super) fn counts(&self) -> Counts {
        let c = self.card();
        Counts {
            sent: std::array::from_fn(|i| self.sent[i].load(Relaxed)),
            rows_ready: self.rows_ready.load(Relaxed),
            sweeps: self.sweeps.load(Relaxed),
            checks: self.checks.load(Relaxed),
            not_ready: u64::from(c[0]),
            swept: u64::from(c[1]),
            swept_stale: u64::from(c[2]),
            swept_null: u64::from(c[3]),
            checked: u64::from(c[4]),
            mismatch: u64::from(c[5]),
            count_updates: self.counted[0].load(Relaxed),
            count_rows: self.counted[1].load(Relaxed),
            count_differ: self.counted[2].load(Relaxed),
            count_unstaged: self.counted[3].load(Relaxed),
            unreleased: self.unreleased.load(Relaxed),
        }
    }

    /// Step G's check, at a gather whose records are staged (`stage` ran): the records and row
    /// changes of `plan` move the counts the records imply, in the card's order (the expansions,
    /// then the sweep). The rows the update touched with what the card's counts must be behind
    /// it: [entry, followers, slots showing a freed view]. Empty: the check is off, or no row's
    /// count moved.
    pub(super) fn tally(&self, store: &Store, plan: &Plan) -> Vec<[u32; 3]> {
        let Some(tally) = &self.tally else { return vec![] };
        let mut t = super::lock(tally);
        let t = &mut *t;
        let epoch = plan.epoch;
        // A row whose generation changed: the slots that followed it show a freed view from this
        // update on (the sweep moves them; those this update's records take first leave the
        // same total).
        for &e in &plan.rows {
            let generation = store.word(INFO, u64::from(e) * 2) & ROW_GEN;
            let r = &mut t.rows[e as usize];
            if r[0] != generation {
                r[0] = generation;
                if r[1] != 0 {
                    r[2] = r[2].wrapping_add(r[1]);
                    r[1] = 0;
                    t.touch(e, epoch);
                }
            }
        }
        for &slot in &plan.slots {
            // SAFETY: no writer runs during a gather.
            let rec = unsafe { *self.pend[slot as usize].get() };
            t.leave(slot, epoch);
            t.src[slot as usize] = if rec[0] & 15 == OP_ENTRY && rec[1] < self.lay.entries {
                let r = &mut t.rows[rec[1] as usize];
                let same = r[0] == rec[2];
                let which = if same { 1 } else { 2 };
                r[which] = r[which].wrapping_add(1);
                t.touch(rec[1], epoch);
                [rec[1] + 1, if same { rec[2] } else { GEN_ORPHAN }]
            } else {
                [0, 0]
            };
        }
        std::mem::take(&mut t.touched).into_iter().map(|e| [e, t.rows[e as usize][1], t.rows[e as usize][2]]).collect()
    }

    /// The counts pass of a gather is staged in `pieces`: the entries are written, and what the
    /// card must write beside them is kept until the submission completed. None of it staged
    /// (`pieces` empty): that update's rows are not compared, counted.
    pub(super) fn tally_staged(&self, expect: Vec<[u32; 3]>, pieces: &[super::Piece]) {
        let Some(tally) = &self.tally else { return };
        if pieces.is_empty() {
            self.counted[3].fetch_add(1, Relaxed);
            return;
        }
        let mut t = super::lock(tally);
        let mut rows = expect.into_iter();
        for &(ptr, addr, count, _) in pieces {
            let part: Vec<[u32; 3]> = rows.by_ref().take(count as usize).collect();
            // SAFETY: the piece has room for `count` records of three words.
            unsafe {
                for (i, r) in part.iter().enumerate() {
                    ptr.add(i * 3).write_unaligned(r[0]);
                    // (Never a count: an entry the pass refuses stays told apart.)
                    ptr.add(i * 3 + 1).write_unaligned(u32::MAX);
                    ptr.add(i * 3 + 2).write_unaligned(u32::MAX);
                }
            }
            t.open.push((addr, ptr.cast_const(), part, None));
        }
    }

    /// The renderer asks for the slot counts of `entries`, as round `round` (its own number).
    /// The question waits until its place in the stream of jobs is reached (`ask_reached`).
    pub(super) fn ask(&self, round: u32, entries: Vec<u32>) {
        if !entries.is_empty() {
            super::lock(&self.asks).parked.push((round, entries));
        }
    }

    /// The stream of jobs reached the questions of `round` (a job, so behind every record made
    /// before the question): the next gather answers them.
    pub(super) fn ask_reached(&self, round: u32) {
        let mut a = super::lock(&self.asks);
        a.reached = a.reached.max(round);
    }

    /// At a gather: the questions whose place the stream reached, to be staged (`asks_staged`).
    pub(super) fn asks_due(&self) -> Vec<(u32, Vec<u32>)> {
        let mut a = super::lock(&self.asks);
        let reached = a.reached;
        let (due, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut a.parked).into_iter().partition(|q| q.0 <= reached);
        a.parked = rest;
        due
    }

    /// The questions of one round are staged in `pieces` (empty: no staging; asked again at
    /// the next gather).
    pub(super) fn asks_staged(&self, round: u32, entries: Vec<u32>, pieces: &[super::Piece]) {
        let mut a = super::lock(&self.asks);
        if pieces.is_empty() {
            a.unstaged += 1;
            a.parked.push((round, entries));
            return;
        }
        let mut next = entries.iter();
        for &(ptr, addr, count, _) in pieces {
            // SAFETY: the piece has room for `count` records of three words.
            unsafe {
                for (i, &e) in next.by_ref().take(count as usize).enumerate() {
                    ptr.add(i * 3).write_unaligned(e);
                    ptr.add(i * 3 + 1).write_unaligned(u32::MAX);
                    ptr.add(i * 3 + 2).write_unaligned(u32::MAX);
                }
            }
            a.open.push((addr, ptr.cast_const(), count, round, None));
        }
    }

    /// The answers of the submissions that completed, oldest first: (round, [entry, followers,
    /// slots showing a freed view]).
    pub(super) fn answers(&self) -> Vec<(u32, Vec<[u32; 3]>)> {
        std::mem::take(&mut super::lock(&self.asks).answers)
    }

    /// The counts piece at `addr` goes with the submission of `serial`.
    pub(super) fn tally_recorded(&self, addr: u64, serial: u64) {
        if let Some(o) = super::lock(&self.asks).open.iter_mut().find(|o| o.0 == addr && o.4.is_none()) {
            o.4 = Some(serial);
            return;
        }
        if let Some(tally) = &self.tally
            && let Some(o) = super::lock(tally).open.iter_mut().find(|o| o.0 == addr && o.3.is_none())
        {
            o.3 = Some(serial);
        }
    }

    /// Rule 32, before the staging of the submissions up to `done` is used again: the counts
    /// the card wrote for their rows are those the records imply.
    pub(super) fn judge_counts(&self, done: u64) {
        {
            let mut a = super::lock(&self.asks);
            let a = &mut *a;
            // (In the order staged: a round's pieces, and the rounds, stay in order.)
            let mut i = 0;
            while i < a.open.len() {
                if !a.open[i].4.is_some_and(|s| s <= done) {
                    i += 1;
                    continue;
                }
                let (_, ptr, count, round, _) = a.open.remove(i);
                // SAFETY: the piece's mapping, written by a submission that completed; its
                // chunk is not handed out again before `Store::retire` moves the stage's `done`.
                let rows: Vec<[u32; 3]> = (0..count as usize).map(|k| unsafe { [ptr.add(k * 3).read_volatile(), ptr.add(k * 3 + 1).read_volatile(), ptr.add(k * 3 + 2).read_volatile()] }).collect();
                a.answered += rows.len() as u64;
                a.answers.push((round, rows));
            }
        }
        let Some(tally) = &self.tally else { return };
        let mut t = super::lock(tally);
        let mut i = 0;
        while i < t.open.len() {
            if !t.open[i].3.is_some_and(|s| s <= done) {
                i += 1;
                continue;
            }
            let (_, ptr, expect, serial) = t.open.swap_remove(i);
            let mut differ = 0u64;
            let mut one = None;
            for (k, want) in expect.iter().enumerate() {
                // SAFETY: the piece's mapping, written by a submission that completed; its chunk
                // is not handed out again before `Store::retire` moves the stage's `done`.
                let got = unsafe { [ptr.add(k * 3 + 1).read_volatile(), ptr.add(k * 3 + 2).read_volatile()] };
                if got != [want[1], want[2]] {
                    differ += 1;
                    one.get_or_insert((*want, got));
                }
            }
            self.counted[0].fetch_add(1, Relaxed);
            self.counted[1].fetch_add(expect.len() as u64, Relaxed);
            if let Some((want, got)) = one {
                self.counted[2].fetch_add(differ, Relaxed);
                umem::loud::invariant("slot expansion: a row's slot counts on the card differ from what the records sent imply (naming by row would go by a wrong count)", || {
                    format!("vkback: serial {serial:?}: {differ} of {} rows, one of them entry {} with {} followers and {} slots showing a freed view on the card, {} and {} by the records", expect.len(), want[0], got[0], got[1], want[1], want[2])
                });
            }
        }
    }

    /// Rule 32: what the card counted that must not happen, said once per rise.
    pub(super) fn judge(&self) {
        let c = self.card();
        let (not_ready, mismatch) = (u64::from(c[0]), u64::from(c[5]));
        if self.judged[0].swap(not_ready, Relaxed) < not_ready {
            umem::loud::invariant("slot expansion: a record was expanded from a row that was not ready (the slot reads null)", || format!("vkback: {not_ready} so far"));
        }
        if self.judged[1].swap(mismatch, Relaxed) < mismatch {
            umem::loud::invariant("slot expansion: an expanded slot differs from the renderer's own write of its record (VKB_EXPAND_CHECK)", || format!("vkback: {mismatch} of {} compared so far, one of them slot {}", c[4], c[6].wrapping_sub(1)));
        }
    }

    pub(super) fn report(&self) -> String {
        let c = self.counts();
        format!(
            "expanded on the card: {} entry records, {} buffer views, {} nulls, {} slots given back to the renderer ({} of them records a later write overtook); {} rows made ready, {} sweeps ({} slots expanded again, {} let go as they are for a freed entry, {} nulled for a row not ready); rows not ready at an expansion {} (rule 32); checks {} sent, {} compared, {} differ (rule 32); rows' slot counts read back in {} updates, {} rows compared, {} differ (rule 32), {} updates not compared for want of staging",
            c.sent[OP_ENTRY as usize], c.sent[OP_BUFFER as usize], c.sent[OP_NULL as usize], c.sent[OP_RELEASE as usize], self.overtaken.load(Relaxed), c.rows_ready, c.sweeps, c.swept, c.swept_stale, c.swept_null, c.not_ready, c.checks, c.checked, c.mismatch, c.count_updates, c.count_rows, c.count_differ, c.count_unstaged
        ) + &{
            let a = super::lock(&self.asks);
            format!("; rows' slot counts asked by the renderer: {} answered, {} gathers without staging for them; writes of a slot the card owns with no release {} (rule 32)", a.answered, a.unstaged, self.unreleased.load(Relaxed))
        }
    }

    pub(super) fn destroy(&self, dev: &ash::Device) {
        // SAFETY: nothing submitted reads these any more (the caller waited for the GPU).
        unsafe {
            for &(p, l) in &self.pipes {
                dev.destroy_pipeline(p, None);
                dev.destroy_pipeline_layout(l, None);
            }
            for b in [Some(&self.info), Some(&self.src), Some(&self.rowcnt), Some(&self.counters), Some(&self.params), self.tab.as_ref()].into_iter().flatten() {
                dev.destroy_buffer(b.buf, None);
                umem::budget::free_memory(dev, b.mem);
            }
        }
    }
}

/// The binding of part `part` of a row: bindings 0-6, then the raw twins of bindings 4 and 5.
#[inline]
fn part_binding(part: usize) -> usize {
    if part < 7 { part } else { part - 3 }
}

/// The parameters' words, as shaders/slotrows.glsl `Params` lays them out. `addrs`: the
/// descriptor buffer, the stride table, the row table, the source table, the counters, the
/// templates; `rowcnt`: the rows' slot counts, after everything else.
fn params(lay: &Setup, addrs: [u64; 6], check_words: u32, rowcnt: u64) -> Vec<u32> {
    let mut w = Vec::with_capacity(148);
    for a in addrs {
        w.extend([a as u32, (a >> 32) as u32]);
    }
    w.extend([lay.window as u32, (lay.window >> 32) as u32]);
    w.extend(lay.boff.iter().map(|&o| (o / 4) as u32));
    w.extend(lay.dsz.iter().map(|&s| (s / 4) as u32));
    w.extend([lay.heap_slots, lay.views_at, lay.raw_twin, (lay.addr_at / 4) as u32, lay.entries, check_words]);
    for b in 0..7 {
        w.extend(lay.null[b].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
    }
    w.extend([rowcnt as u32, (rowcnt >> 32) as u32]);
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::{Buf, Dev};

    // A small heap with the shape of the renderer's: 512 title slots, 256 rows from host index
    // 1024, raw twins 2048 slots up; image descriptors of 32 bytes, buffer descriptors of 16.
    const HEAP: u32 = 512;
    const VIEWS: u32 = 1024;
    const ENTRIES: u32 = 256;
    const TWIN: u32 = 2048;
    const DSZ: [u64; 7] = [32, 32, 16, 16, 16, 16, 16];
    const COUNT: [u64; 7] = [2048, 2048, 2048, 2048, 4096, 4096, 4096];
    const STRIDE_SLOTS: u64 = 4096;
    const ADDR_AT: u64 = STRIDE_SLOTS * 4;

    fn boff() -> [u64; 7] {
        let mut o = [0u64; 7];
        for b in 1..7 {
            o[b] = o[b - 1] + COUNT[b - 1] * DSZ[b - 1];
        }
        o
    }

    /// A null descriptor that is not zeros, so that a null written and bytes never written differ.
    fn null(b: usize) -> [u8; 64] {
        std::array::from_fn(|i| if (i as u64) < DSZ[b] { 0xA0 + b as u8 } else { 0 })
    }

    fn setup(check: u32) -> Setup {
        Setup { boff: boff(), dsz: DSZ, null: std::array::from_fn(null), heap_slots: HEAP, views_at: VIEWS, entries: ENTRIES, raw_twin: TWIN, addr_at: ADDR_AT, window: 0, templates: None, check }
    }

    /// A store over three host-visible buffers of zeros (the test reads them as the card left them).
    struct Side {
        store: Store,
        bufs: [Buf; 3],
        serial: u64,
    }

    impl Side {
        fn new(d: &Dev, rows: Option<Setup>) -> Side {
            let acc = umem::budget::Account::Other("slot rows test");
            let sizes = [boff()[6] + COUNT[6] * DSZ[6], 64 * 32, ADDR_AT + STRIDE_SLOTS * 8];
            let bufs = sizes.map(|s| {
                let b = d.buffer(acc, s, vk::BufferUsageFlags::STORAGE_BUFFER, true).unwrap();
                // SAFETY: mapped and `s` bytes.
                unsafe { std::ptr::write_bytes(b.ptr, 0, s as usize) };
                b
            });
            let store = Store::new(d, [&bufs[0], &bufs[1], &bufs[2]], rows).unwrap();
            Side { store, bufs, serial: 0 }
        }

        /// One slot update: gathered, recorded, submitted and waited for.
        fn flush(&mut self, d: &Dev) {
            self.serial += 1;
            let updates = self.store.gather(self.serial);
            if let Some(cb) = self.store.record(&updates, self.serial) {
                d.submit(&[cb], None, vk::Fence::null()).unwrap();
                let _q = crate::dev::queue_lock();
                // SAFETY: the device's queue, under its lock.
                unsafe { d.dev.queue_wait_idle(d.queue).unwrap() };
            }
            self.store.retire(self.serial);
        }

        fn bytes(&self, sel: usize) -> &[u8] {
            // SAFETY: the buffer's mapping; the GPU is idle after `flush`.
            unsafe { std::slice::from_raw_parts(self.bufs[sel].ptr, self.bufs[sel].size as usize) }
        }

        fn end(self, d: &Dev) {
            self.store.destroy();
            for b in self.bufs {
                d.free_buf(b);
            }
        }
    }

    /// Byte offset of part `part` (bindings 0-6, then the raw twins of 4 and 5) of host index `index`.
    fn part_at(part: usize, index: u32) -> u64 {
        let b = part_binding(part);
        let index = if part < 7 { index } else { index + TWIN };
        boff()[b] + u64::from(index) * DSZ[b]
    }

    /// What the renderer's slot write stores at host index `index` for a view: its parts' bytes
    /// (None: that part is written null), its stride word and view address.
    #[derive(Clone)]
    struct View {
        parts: Vec<(usize, Option<Vec<u8>>)>,
        stride: u32,
        addr: u64,
    }

    fn write_view(store: &Store, index: u32, v: &View) {
        for (part, bytes) in &v.parts {
            let b = part_binding(*part);
            match bytes {
                Some(x) => store.write(0, part_at(*part, index), x),
                None => store.write(0, part_at(*part, index), &null(b)[..DSZ[b] as usize]),
            }
        }
        store.write(2, u64::from(index) * 4, &v.stride.to_le_bytes());
        store.write(2, ADDR_AT + u64::from(index) * 8, &v.addr.to_le_bytes());
    }

    /// The renderer's `write_null_slot` with its stride entries zeroed.
    fn write_null(store: &Store, index: u32) {
        for part in 0..9 {
            let b = part_binding(part);
            store.write(0, part_at(part, index), &null(b)[..DSZ[b] as usize]);
        }
        store.write(2, u64::from(index) * 4, &0u32.to_le_bytes());
        store.write(2, ADDR_AT + u64::from(index) * 8, &0u64.to_le_bytes());
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        fn bytes(&mut self, n: u64) -> Vec<u8> {
            (0..n).map(|_| self.next() as u8).collect()
        }

        /// A view of one of the kinds the renderer writes: a texture's shader or unordered view,
        /// a buffer's shader view (with its raw twins, sometimes its texel form), an unordered
        /// buffer view, a constant buffer view.
        fn view(&mut self) -> View {
            let some = |p: usize, r: &mut Rng| (p, Some(r.bytes(DSZ[part_binding(p)])));
            let (stride, addr) = (self.below(64) as u32 * 4, self.next() & 0x7fff_ffff_fffc);
            match self.below(6) {
                0 => View { parts: vec![some(0, self)], stride: 0, addr: 0 },
                1 => View { parts: vec![some(1, self)], stride: 0, addr: 0 },
                2 => View { parts: vec![some(4, self), some(7, self), (8, None)], stride, addr },
                3 => View { parts: vec![some(4, self), some(7, self), (8, None), some(2, self)], stride, addr },
                4 => View { parts: vec![some(5, self), some(4, self), some(7, self), some(8, self)], stride, addr },
                _ => View { parts: vec![some(6, self), some(7, self)], stride: 0, addr: 0 },
            }
        }
    }

    /// The reference's model of a row: its generation, whether it is ready, the view it holds
    /// with the parts written since its last reset.
    #[derive(Clone, Default)]
    struct RowModel {
        generation: u32,
        ready: bool,
        view: Option<View>,
    }

    /// Step A of pass B v2, on the card: a store with rows (`a`) is driven by expansion records
    /// where the reference store (`b`, no rows) is written as the renderer writes slots, by the
    /// same random stream: rows made, rewritten, touched by a stray write and freed; slots
    /// expanded (also from rows not ready and stale generations), written by the renderer after
    /// an expansion, nulled; several operations a slot between two updates, neighbours in one
    /// 32-byte block. After every update the title's slots hold the same bytes on both cards, in
    /// every binding, raw twin, stride and view address. Within an update a slot's last writer
    /// wins whole (an expansion the renderer's write follows is not applied).
    #[test]
    fn the_card_expands_records_as_the_cpu_writes_them() {
        let d = Dev::new().expect("device");
        let mut a = Side::new(&d, Some(setup(1)));
        let mut b = Side::new(&d, None);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut rows: Vec<RowModel> = vec![RowModel::default(); ENTRIES as usize];
        // Per slot: the entry and generation the card expanded it from; the record pending.
        let mut src: Vec<Option<(u32, u32)>> = vec![None; HEAP as usize];
        let mut pending: Vec<Option<[u32; 4]>> = vec![None; HEAP as usize];
        let mut changed: Vec<u32> = vec![];
        let (mut not_ready, mut expanded_ready) = (0u64, 0u64);
        // Few slots and rows, so that they meet often.
        let (slots, entries) = (48u64, 12u64);
        for step in 0..6000 {
            let (s, e) = (rng.below(slots) as u32, rng.below(entries) as u32);
            let row = VIEWS + e;
            match rng.below(16) {
                // A row is made (again): reset, written, ready.
                0 | 1 => {
                    let v = rng.view();
                    let m = &mut rows[e as usize];
                    if m.generation == 0 {
                        m.generation = 1;
                    }
                    (m.ready, m.view) = (true, Some(v.clone()));
                    a.store.row(e, RowOp::Reset);
                    write_view(&a.store, row, &v);
                    a.store.row(e, RowOp::Ready(m.generation));
                    write_view(&b.store, row, &v);
                    changed.push(e);
                }
                // A stray write of a ready row (an eviction's null, a replica resolved): the
                // parts it has, written again.
                2 => {
                    let m = &mut rows[e as usize];
                    if let Some(v) = m.view.as_mut().filter(|_| m.ready) {
                        for p in v.parts.iter_mut() {
                            p.1 = if rng.below(4) == 0 { None } else { Some(rng.bytes(DSZ[part_binding(p.0)])) };
                        }
                        write_view(&a.store, row, v);
                        write_view(&b.store, row, v);
                        changed.push(e);
                    }
                }
                // The entry is freed: another generation, no view.
                3 => {
                    let m = &mut rows[e as usize];
                    m.generation += 1;
                    (m.ready, m.view) = (false, None);
                    write_null(&a.store, row);
                    a.store.row(e, RowOp::Generation(m.generation));
                    write_null(&b.store, row);
                    changed.push(e);
                }
                // The renderer writes the slot itself: one binding (or a raw twin), sometimes
                // its stride entries.
                4 | 5 => {
                    a.store.expand(s, [OP_RELEASE, 0, 0, 0]);
                    (pending[s as usize], src[s as usize]) = (None, None);
                    let part = rng.below(9) as usize;
                    let bytes = rng.bytes(DSZ[part_binding(part)]);
                    let stride = (rng.below(2) == 0).then(|| rng.below(1 << 16) as u32);
                    // (And a sampler: the copies' second buffer.)
                    let sampler = rng.bytes(16);
                    for side in [&a, &b] {
                        side.store.write(1, u64::from(s % 64) * 32 + 8, &sampler);
                        side.store.write(0, part_at(part, s), &bytes);
                        if let Some(x) = stride {
                            side.store.write(2, u64::from(s) * 4, &x.to_le_bytes());
                        }
                    }
                }
                // A record that names no view.
                6 => {
                    a.store.expand(s, [OP_NULL, 0, 0, 0]);
                    pending[s as usize] = Some([OP_NULL, 0, 0, 0]);
                }
                // The record of an entry: mostly at its generation, sometimes a stale one.
                _ => {
                    let g = rows[e as usize].generation.max(1) - u32::from(rng.below(12) == 0);
                    a.store.expand(s, entry_record(e, g));
                    pending[s as usize] = Some(entry_record(e, g));
                }
            }
            if rng.below(24) != 0 && step != 5999 {
                continue;
            }
            // An update. The reference: each pending record as the renderer writes it, then the
            // slots of the rows that changed written again (what the sweep stands for).
            for s in 0..HEAP {
                let Some(rec) = pending[s as usize].take() else { continue };
                if rec[0] == OP_NULL {
                    write_null(&b.store, s);
                    src[s as usize] = None;
                    continue;
                }
                let (e, g) = (rec[1], rec[2]);
                let m = &rows[e as usize];
                if m.ready && m.generation == g {
                    write_view(&b.store, s, m.view.as_ref().unwrap());
                    src[s as usize] = Some((e, g));
                    expanded_ready += 1;
                } else {
                    write_null(&b.store, s);
                    src[s as usize] = (m.generation == g).then_some((e, g));
                    not_ready += 1;
                }
            }
            for s in 0..HEAP {
                let Some((e, g)) = src[s as usize] else { continue };
                if !changed.contains(&e) {
                    continue;
                }
                let m = &rows[e as usize];
                if m.generation != g {
                    // (The entry was freed: the slot keeps what its record showed.)
                    src[s as usize] = None;
                } else if m.ready {
                    write_view(&b.store, s, m.view.as_ref().unwrap());
                } else {
                    write_null(&b.store, s);
                }
            }
            changed.clear();
            a.flush(&d);
            b.flush(&d);
            // The title's slots, in every binding and raw twin, and their stride entries.
            let (da, db) = (a.bytes(0), b.bytes(0));
            for s in 0..HEAP {
                for part in 0..9 {
                    let at = part_at(part, s) as usize;
                    let n = DSZ[part_binding(part)] as usize;
                    assert_eq!(da[at..at + n], db[at..at + n], "step {step}: slot {s} part {part} differs (the card's expansion, the renderer's write); its source {:?}", src[s as usize]);
                }
            }
            assert!(a.bytes(1) == b.bytes(1), "step {step}: the sampler buffers differ");
            let n = HEAP as usize * 4;
            assert_eq!(a.bytes(2)[..n], b.bytes(2)[..n], "step {step}: a stride word differs");
            let at = ADDR_AT as usize;
            assert_eq!(a.bytes(2)[at..at + 2 * n], b.bytes(2)[at..at + 2 * n], "step {step}: a view address differs");
        }
        // The reference's card holds exactly what its store holds, word for word, in all three
        // buffers: the masked copies (the path of every run, expansion or not) carry every word
        // written and write nowhere else in the buffers.
        for sel in 0..3u8 {
            let dev = b.bytes(sel as usize);
            let wrong = (0..dev.len() / 4).find(|&i| u32::from_le_bytes(dev[i * 4..i * 4 + 4].try_into().unwrap()) != b.store.word(sel, i as u64));
            assert_eq!(wrong, None, "buffer {sel}: a word on the card is not the store's");
        }
        let c = a.store.expand_counts().unwrap();
        println!("  {expanded_ready} expansions from ready rows, {not_ready} from rows not ready; {c:?}");
        a.end(&d);
        b.end(&d);
        assert!(expanded_ready > 500 && not_ready > 20, "the stream is too thin to show anything: {expanded_ready} expansions, {not_ready} from rows not ready");
        assert_eq!(c.not_ready, not_ready, "expansions from rows that were not ready, as the card counted them");
        assert!(c.swept > 0 && c.swept_stale > 0 && c.sweeps > 0, "the sweep never ran: {c:?}");
        // Step G: behind every update the card's counts of the rows it moved are those the
        // records imply (followers; slots showing a freed generation's view).
        assert!(c.count_updates > 100 && c.count_rows > 500, "the rows' slot counts were not read back: {c:?}");
        assert_eq!((c.count_differ, c.count_unstaged), (0, 0), "the card's counts of a row's slots differ from the records sent: {c:?}");
        // Step E: every write of the renderer to a slot the card owned came behind a release.
        assert_eq!(c.unreleased, 0, "a slot the card owned was written with no release before: {c:?}");
        // The check compared every expansion from a ready row with the renderer's bytes.
        assert_eq!((c.checks, c.checked, c.mismatch), (expanded_ready, expanded_ready, 0), "the check of expanded slots: {c:?}");
    }

    /// The check (`VKB_EXPAND_CHECK`) sees a slot that differs from the renderer's bytes: the
    /// row on the card is changed behind the store's back, so the card copies other bytes than
    /// the store holds for the row.
    #[test]
    fn the_check_counts_an_expanded_slot_that_differs_from_the_renderers_bytes() {
        let d = Dev::new().expect("device");
        let mut a = Side::new(&d, Some(setup(1)));
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let v = View { parts: vec![(0, Some(rng.bytes(32)))], stride: 0, addr: 0 };
        a.store.row(3, RowOp::Reset);
        write_view(&a.store, VIEWS + 3, &v);
        a.store.row(3, RowOp::Ready(7));
        a.store.expand(5, entry_record(3, 7));
        a.flush(&d);
        let first = a.store.expand_counts().unwrap();
        // SAFETY: the descriptor buffer's mapping; the GPU is idle.
        unsafe { *a.bufs[0].ptr.add(part_at(0, VIEWS + 3) as usize + 4) ^= 0xff };
        a.store.expand(6, entry_record(3, 7));
        a.flush(&d);
        let second = a.store.expand_counts().unwrap();
        a.end(&d);
        assert_eq!((first.checked, first.mismatch), (1, 0), "an expansion of an untouched row differs: {first:?}");
        assert_eq!((second.checked, second.mismatch), (2, 1), "the check did not see the changed row: {second:?}");
    }

    /// Step C's half on the card: a buffer view its record names whole (a constant buffer view,
    /// a raw or structured view of placed memory) is built by the expansion pass from the
    /// driver's templates: the very descriptors `vkGetDescriptorEXT` gives for the view's device
    /// address (the title window's plus the view's title address), in the bindings the
    /// renderer's buffer view job writes, with its stride word and view address.
    #[test]
    fn the_card_builds_the_buffer_views_a_record_names_whole() {
        use crate::slotstore::bufdesc::{driver_desc, Templates};
        let d = Dev::new().expect("device");
        let dbx = ash::ext::descriptor_buffer::Device::new(&d.instance, &d.dev);
        let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        // SAFETY: a properties query on the live instance.
        unsafe { d.instance.get_physical_device_properties2(d.phys, &mut p2) };
        let sizes = [props.storage_buffer_descriptor_size, props.uniform_buffer_descriptor_size, props.uniform_texel_buffer_descriptor_size, props.storage_texel_buffer_descriptor_size];
        let t = match Templates::probe(&dbx, sizes, 200) {
            Ok(t) if t.size as u64 == DSZ[4] => t,
            Ok(t) => {
                eprintln!("this driver's buffer descriptors are {} bytes, the test's layout has {}: nothing to check", t.size, DSZ[4]);
                return;
            }
            Err(e) => {
                eprintln!("this driver's buffer descriptors are not a template ({e}): the CPU path stays, nothing to check");
                return;
            }
        };
        // (No shader reads through these descriptors: the window is only a number here.)
        let window = 0x40_1234_5000u64;
        let mut a = Side::new(&d, Some(Setup { window, templates: Some(t.clone()), ..setup(0) }));
        let mut rng = Rng(0x0dd_ba11_5eed_1e55);
        let mut cases = vec![];
        for slot in 0..300u32 {
            let kind = slot % 3;
            let addr = (rng.next() & 0x3f_ffff_fffc).max(0x1_0000);
            let len = ((rng.next() as u32) & 0x0fff_fffc).max(4);
            let stride = if kind == 0 { 0 } else { [1u32, 4, 12, 24, 2048][rng.below(5) as usize] };
            cases.push((slot, kind, stride, addr, len));
            a.store.expand(slot, buffer_record(kind, stride, addr, len));
        }
        a.flush(&d);
        let (desc, strides) = (a.bytes(0), a.bytes(2));
        let part = |p: usize, slot: u32| &desc[part_at(p, slot) as usize..part_at(p, slot) as usize + DSZ[part_binding(p)] as usize];
        let mut bad = vec![];
        for &(slot, kind, stride, addr, len) in &cases {
            let ssbo = driver_desc(&dbx, vk::DescriptorType::STORAGE_BUFFER, t.size, window + addr, u64::from(len));
            let ubo = driver_desc(&dbx, vk::DescriptorType::UNIFORM_BUFFER, t.size, window + addr, u64::from(len));
            let s = slot as usize;
            let (got_stride, got_addr) = (u32::from_le_bytes(strides[s * 4..s * 4 + 4].try_into().unwrap()), u64::from_le_bytes(strides[ADDR_AT as usize + s * 8..ADDR_AT as usize + s * 8 + 8].try_into().unwrap()));
            let ok = match kind {
                0 => part(6, slot) == ubo && part(7, slot) == ssbo && (got_stride, got_addr) == (0, 0),
                1 => part(4, slot) == ssbo && part(7, slot) == ssbo && part(8, slot) == &null(5)[..16] && (got_stride, got_addr) == (stride, addr),
                _ => part(5, slot) == ssbo && part(4, slot) == ssbo && part(7, slot) == ssbo && part(8, slot) == ssbo && (got_stride, got_addr) == (stride, addr),
            };
            if !ok {
                bad.push(format!("slot {slot} kind {kind} {addr:#x}+{len:#x} stride {stride}"));
            }
        }
        let c = a.store.expand_counts().unwrap();
        a.end(&d);
        assert!(bad.is_empty(), "{} of {} buffer views the card built differ from the driver's descriptors: {:?}", bad.len(), cases.len(), &bad[..bad.len().min(4)]);
        assert_eq!(c.sent[OP_BUFFER as usize], cases.len() as u64);
    }

    /// The staging of an update lives until the submission that records it completed, whatever
    /// serial its gather expected. A slot scope's update is gathered when the scope ends, with
    /// the serial the Execute is expected to take; a setup flush in the middle of the Execute
    /// takes that serial and completes first. The scope's records must still be there when the
    /// Execute's submission, with a later serial, applies them. (Until 2026-12-09 the chunk was
    /// stamped with the expected serial and used again once the timeline passed it: the update
    /// then read the records of later gathers; with records of several sizes in one chunk it
    /// read words that are no record at all, and wrote wherever they said.)
    #[test]
    fn an_updates_staging_lives_until_the_submission_that_records_it() {
        let d = Dev::new().expect("device");
        let mut a = Side::new(&d, None);
        let word = |side: &Side, at: u64| u32::from_le_bytes(side.bytes(0)[at as usize..at as usize + 4].try_into().unwrap());
        // The scope's update: gathered for the serial expected (1), not recorded yet.
        a.store.write(0, 64, &0x5c0b_e001u32.to_le_bytes());
        let scope = a.store.gather(1);
        // The setup flush takes serial 1 and completes.
        a.store.write(0, 128, &0x5e70_0001u32.to_le_bytes());
        a.flush(&d);
        assert_eq!(a.serial, 1);
        // Later gathers, each recorded and completed: they must not take the scope's staging.
        for k in 0..4u32 {
            a.store.write(0, 256 + u64::from(k) * 32, &(0x1a7e_0000 | k).to_le_bytes());
            a.flush(&d);
        }
        assert_eq!(word(&a, 64), 0, "the scope's update is not applied yet: the test's setup is wrong");
        // The Execute's submission applies the scope's update, with the serial it really has.
        a.serial += 1;
        let cb = a.store.record(&scope, a.serial).expect("the scope's update recorded");
        d.submit(&[cb], None, vk::Fence::null()).unwrap();
        {
            let _q = crate::dev::queue_lock();
            // SAFETY: the device's queue, under its lock.
            unsafe { d.dev.queue_wait_idle(d.queue).unwrap() };
        }
        a.store.retire(a.serial);
        let got = (word(&a, 64), word(&a, 128), word(&a, 256), word(&a, 352));
        a.end(&d);
        assert_eq!(got, (0x5c0b_e001, 0x5e70_0001, 0x1a7e_0000, 0x1a7e_0003), "the scope's update read other records than its own (its staging was used again before its submission), or a later update was lost");
    }

    /// Naming by row goes by the card's counts: a question is answered by the first update
    /// behind its place in the stream, with the followers of each row and the slots that still
    /// show a freed generation's view, as the records before the question leave them.
    #[test]
    fn the_card_answers_a_rows_slot_counts_behind_the_records_before_the_question() {
        let d = Dev::new().expect("device");
        let mut a = Side::new(&d, Some(setup(1)));
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let v = rng.view();
        let ready = |a: &Side, e: u32, generation: u32, v: &View| {
            a.store.row(e, RowOp::Reset);
            write_view(&a.store, VIEWS + e, v);
            a.store.row(e, RowOp::Ready(generation));
        };
        ready(&a, 3, 1, &v);
        ready(&a, 4, 1, &v);
        for slot in [10, 11, 12] {
            a.store.expand(slot, entry_record(3, 1));
        }
        a.store.expand(20, entry_record(4, 1));
        // A question asked and not reached by the stream yet is not answered.
        a.store.ask(1, vec![3, 4, 5]);
        a.flush(&d);
        let early = a.store.answers();
        a.store.ask_reached(1);
        a.flush(&d);
        let first = a.store.answers();
        // Slot 11 takes the other row, slot 12 is the renderer's again; entry 3 is freed
        // (generation 2): slot 10 keeps showing the freed view; then it is written too.
        a.store.expand(11, entry_record(4, 1));
        a.store.expand(12, [OP_RELEASE, 0, 0, 0]);
        a.store.row(3, RowOp::Generation(2));
        write_null(&a.store, VIEWS + 3);
        a.store.ask(2, vec![3, 4]);
        a.store.ask_reached(2);
        a.flush(&d);
        let second = a.store.answers();
        a.store.expand(10, [OP_NULL, 0, 0, 0]);
        a.store.ask(3, vec![3]);
        a.store.ask_reached(3);
        a.flush(&d);
        let third = a.store.answers();
        let c = a.store.expand_counts().unwrap();
        a.end(&d);
        assert_eq!(early, vec![], "a question was answered before the stream reached its place");
        assert_eq!(first, vec![(1, vec![[3, 3, 0], [4, 1, 0], [5, 0, 0]])], "three slots follow entry 3, one entry 4, none entry 5");
        assert_eq!(second, vec![(2, vec![[3, 0, 1], [4, 2, 0]])], "after the free: one slot shows entry 3's freed view, two follow entry 4");
        assert_eq!(third, vec![(3, vec![[3, 0, 0]])], "the last slot of the freed entry was written");
        assert_eq!((c.count_differ, c.not_ready), (0, 0), "rule 32: {c:?}");
    }

    /// Step E: a title slot the card expanded is the card's. A write of the renderer's to it
    /// is counted (rule 32) unless a release came before, whether the entry record was applied
    /// by an earlier update or is still pending; a slot behind a release, a null or a buffer
    /// record is the renderer's to write.
    #[test]
    fn a_write_of_a_slot_the_card_owns_with_no_release_before_is_counted() {
        let d = Dev::new().expect("device");
        let mut a = Side::new(&d, Some(setup(0)));
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let v = View { parts: vec![(0, Some(rng.bytes(DSZ[0])))], stride: 0, addr: 0 };
        a.store.row(2, RowOp::Reset);
        write_view(&a.store, VIEWS + 2, &v);
        a.store.row(2, RowOp::Ready(1));
        let unreleased = |a: &Side| a.store.expand_counts().unwrap().unreleased;
        // The renderer's own slots, and a slot behind a null record: no error.
        write_view(&a.store, 7, &v);
        a.store.expand(8, [OP_NULL, 0, 0, 0]);
        a.flush(&d);
        write_view(&a.store, 8, &v);
        let free = unreleased(&a);
        // Owned by an applied record: released first, then written (no error); written with no
        // release (one error for the write of its one part, one for its stride word, one for
        // its view address: each write is checked).
        a.store.expand(9, entry_record(2, 1));
        a.store.expand(10, entry_record(2, 1));
        a.flush(&d);
        a.store.expand(9, [OP_RELEASE, 0, 0, 0]);
        write_view(&a.store, 9, &v);
        let released = unreleased(&a);
        write_view(&a.store, 10, &v);
        let applied = unreleased(&a);
        // Owned by a pending record: the same.
        a.store.expand(11, entry_record(2, 1));
        write_null(&a.store, 11);
        let pending = unreleased(&a);
        a.flush(&d);
        // (Behind the flush the store's copy won at slot 11, the last writer: it is the renderer's.)
        write_view(&a.store, 11, &v);
        let after = unreleased(&a);
        a.end(&d);
        assert_eq!((free, released), (0, 0), "a write of a slot the card does not own, or behind a release, was counted");
        assert!(applied > released, "a write of a slot the card expanded, with no release, was not counted");
        assert!(pending > applied, "a write over a pending entry record, with no release, was not counted");
        assert_eq!(after, pending, "a slot whose pending record the write overtook is the renderer's");
    }

    /// S6: the copy pass writes only the store's buffers. A record that names a block past its
    /// buffer (what a pass reading records that are not its own would see) is not written and
    /// is counted; before the bound it wrote up to 32 GiB past the buffer's device address.
    #[test]
    fn a_copy_record_past_its_buffer_is_not_written_and_counted() {
        let d = Dev::new().expect("device");
        let mut a = Side::new(&d, Some(setup(0)));
        let before: Vec<Vec<u8>> = (0..3).map(|s| a.bytes(s).to_vec()).collect();
        // The first block past the stride table, the last block number of the samplers' buffer,
        // and a record of ones (a counts record's placeholder read as a copy record).
        let past = ((ADDR_AT + STRIDE_SLOTS * 8) / super::super::BLOCK) as u32;
        for words in [[2 << 30 | past, 0xff, 1, 2, 3, 4, 5, 6, 7, 8], [1 << 30 | 0x3fff_ffff, 0xff, 9, 9, 9, 9, 9, 9, 9, 9], [u32::MAX; 10]] {
            let updates = a.store.raw_copy_record(words);
            a.serial += 1;
            let cb = a.store.record(&updates, a.serial).expect("a command buffer");
            d.submit(&[cb], None, vk::Fence::null()).unwrap();
            {
                let _q = crate::dev::queue_lock();
                // SAFETY: the device's queue, under its lock.
                unsafe { d.dev.queue_wait_idle(d.queue).unwrap() };
            }
            a.store.retire(a.serial);
        }
        // A record inside its buffer is written as before.
        let inside = a.store.raw_copy_record([2 << 30 | (past - 1), 0x1, 0xabcd_ef01, 0, 0, 0, 0, 0, 0, 0]);
        a.serial += 1;
        let cb = a.store.record(&inside, a.serial).expect("a command buffer");
        d.submit(&[cb], None, vk::Fence::null()).unwrap();
        {
            let _q = crate::dev::queue_lock();
            // SAFETY: the device's queue, under its lock.
            unsafe { d.dev.queue_wait_idle(d.queue).unwrap() };
        }
        a.store.retire(a.serial);
        let faults = a.store.copy_faults();
        let after: Vec<Vec<u8>> = (0..3).map(|s| a.bytes(s).to_vec()).collect();
        let last = (past as usize - 1) * 32;
        let written = u32::from_le_bytes(after[2][last..last + 4].try_into().unwrap());
        a.end(&d);
        assert_eq!(faults.0, 3, "three records named a block past their buffer");
        assert_eq!(written, 0xabcd_ef01, "a record inside its buffer was not written");
        assert!(before[0] == after[0] && before[1] == after[1] && before[2][..last] == after[2][..last] && before[2][last + 4..] == after[2][last + 4..], "a record past its buffer changed a buffer");
    }

    #[test]
    fn the_parameters_are_laid_out_as_the_shaders_read_them() {
        let w = params(&setup(0), [1, 2, 3, 4, 5, 6], 31, 7 << 32 | 9);
        // Six references, the window, seven offsets and seven sizes in words, six numbers, the
        // nulls, the counts' reference (at a multiple of eight bytes).
        assert_eq!(w.len(), 12 + 2 + 7 + 7 + 6 + 112 + 2);
        assert_eq!(w[146..], [9, 7]);
        assert_eq!(w[14 + 1], (boff()[1] / 4) as u32);
        assert_eq!(w[21..28], [8, 8, 4, 4, 4, 4, 4]);
        assert_eq!(w[28..34], [HEAP, VIEWS, TWIN, (ADDR_AT / 4) as u32, ENTRIES, 31]);
        assert_eq!(w[34 + 16], 0xA1A1_A1A1);
    }
}
