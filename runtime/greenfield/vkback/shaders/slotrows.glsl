// What the expansion passes of a slot update share (slotexpand.comp, slotsweep.comp,
// slotcheck.comp; vkback src/slotstore/rows.rs, docs/xuma/pass-b.md "Pass B v2").
//
// A view-table entry's host descriptors are a ROW: the descriptors at host index
// `views_at + entry` of every binding, its raw twins, its stride word and its view address,
// written by the renderer as any slot is. A title slot that holds the entry's record is EXPANDED
// from the row on the card: the parts of the row the renderer wrote for that view (a mask per
// row) are copied to the slot, which is what the renderer's own slot write would have stored.
//
// Needs GL_EXT_buffer_reference and `Words { uint w[]; }` declared by the includer.

// The store's fixed parameters (`Rows::params`): the device's buffers and the descriptor layout.
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Params {
    Words desc;      // resource descriptors (set 0, bindings 0-6)
    Words strides;   // the stride table: a stride word per slot, then two address words per slot
    Words rowinfo;   // two words per entry: generation | ROW_CHANGED | ROW_READY, the parts mask
    Words src;       // three words per title slot: entry + 1 (0: not expanded), its generation,
                     // the update that expanded it (`epoch`)
    Words counters;  // COUNT_* below
    Words tab;       // buffer descriptor templates (bufdesc.glsl)
    uint window_lo;  // device address of title address 0 (inline buffer views)
    uint window_hi;
    uint boff[7];    // each binding's first word in `desc`
    uint dsz[7];     // words of a descriptor of each binding
    uint heap_slots; // title slots
    uint views_at;   // host index of entry 0's row
    uint raw_twin;   // a raw twin sits this many slots above its slot (bindings 4 and 5)
    uint addr_at;    // first word of the view addresses in `strides`
    uint entries;    // rows
    uint check_words;// words of a check record (slotcheck.comp)
    uint nul[112];   // each binding's null descriptor, 16 words apart
    Words rowcnt;    // two words per entry: the title slots that follow the row, and the slots
                     // that still show a freed generation's view (`GEN_ORPHAN`)
};

const uint ROW_GEN = 0x3fffffffu;
const uint ROW_CHANGED = 0x40000000u;
const uint ROW_READY = 0x80000000u;
// A slot's generation word in `src` once its entry was freed or given another view: the slot keeps
// the freed view until the title writes it and follows no row (the sweep leaves it alone). No
// generation has this value (`ROW_GEN`).
const uint GEN_ORPHAN = 0xffffffffu;
// Parts of a row: bits 0-6 the bindings, 7 and 8 the raw twins of bindings 4 and 5.
const uint PART_TWIN4 = 7u;
const uint PART_TWIN5 = 8u;

// Counters the card keeps (`Rows::counters`): only what the renderer cannot count itself.
const uint COUNT_NOT_READY = 0u;     // an expansion from a row that was not ready (rule 32)
const uint COUNT_SWEPT = 1u;         // slots expanded again because their row changed
const uint COUNT_SWEPT_STALE = 2u;   // slots let go as they are: their row has another generation
const uint COUNT_SWEPT_NULL = 3u;    // slots nulled because their row is not ready any more
const uint COUNT_CHECKED = 4u;       // check records compared
const uint COUNT_MISMATCH = 5u;      // check records that differ (rule 32)
const uint COUNT_MISMATCH_SLOT = 6u; // one differing slot + 1

// Slot `slot` stops being a slot of the row its source words name, if any: that row's count of
// followers, or of slots showing its freed view, goes down by one (`rowcnt`; the renderer reads
// the counts behind a completed submission: naming by row, CONTRACTS.md C4 S3 and S4).
void count_leave(Params q, uint slot) {
    uint e1 = q.src.w[slot * 3u];
    if (e1 != 0u) {
        uint which = q.src.w[slot * 3u + 1u] == GEN_ORPHAN ? 1u : 0u;
        atomicAdd(q.rowcnt.w[(e1 - 1u) * 2u + which], 0xffffffffu);
    }
}

void row_part(Params q, uint b, uint to, uint from) {
    uint n = q.dsz[b];
    uint d = q.boff[b] + to * n;
    uint s = q.boff[b] + from * n;
    for (uint k = 0u; k < n; k++) {
        q.desc.w[d + k] = q.desc.w[s + k];
    }
}

void null_part(Params q, uint b, uint to) {
    uint n = q.dsz[b];
    uint d = q.boff[b] + to * n;
    for (uint k = 0u; k < n; k++) {
        q.desc.w[d + k] = q.nul[b * 16u + k];
    }
}

// Slot `slot` takes the parts `mask` of row `row` (a host index), its stride and view address.
void put_row(Params q, uint slot, uint row, uint mask) {
    for (uint b = 0u; b < 7u; b++) {
        if ((mask >> b & 1u) != 0u) {
            row_part(q, b, slot, row);
        }
    }
    if ((mask >> PART_TWIN4 & 1u) != 0u) {
        row_part(q, 4u, slot + q.raw_twin, row + q.raw_twin);
    }
    if ((mask >> PART_TWIN5 & 1u) != 0u) {
        row_part(q, 5u, slot + q.raw_twin, row + q.raw_twin);
    }
    q.strides.w[slot] = q.strides.w[row];
    q.strides.w[q.addr_at + slot * 2u] = q.strides.w[q.addr_at + row * 2u];
    q.strides.w[q.addr_at + slot * 2u + 1u] = q.strides.w[q.addr_at + row * 2u + 1u];
}

// Slot `slot` is null in every binding and its raw twins, with no stride and no view address
// (the renderer's `write_null_slot` with the stride entries zeroed).
void put_null(Params q, uint slot) {
    for (uint b = 0u; b < 7u; b++) {
        null_part(q, b, slot);
    }
    null_part(q, 4u, slot + q.raw_twin);
    null_part(q, 5u, slot + q.raw_twin);
    q.strides.w[slot] = 0u;
    q.strides.w[q.addr_at + slot * 2u] = 0u;
    q.strides.w[q.addr_at + slot * 2u + 1u] = 0u;
}
