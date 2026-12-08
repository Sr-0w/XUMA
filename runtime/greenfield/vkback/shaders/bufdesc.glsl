// Buffer descriptors built on the card (pass B v2, src/bufdesc.rs): a descriptor is the type's
// template XOR, per address and size bit that differs from the template's own (A0, R0), that bit's
// mask. The table is `Templates::words`: per type, the base then the 45 address masks (bits 2-46)
// then the 29 size masks (bits 2-30), each `dw` words. Needs GL_EXT_buffer_reference and a
// `Words { uint w[]; }` reference type declared by the includer.
const uint BUFDESC_ADDR_BITS = 45u;
const uint BUFDESC_SIZE_BITS = 29u;
const uint BUFDESC_ENTRIES = 1u + BUFDESC_ADDR_BITS + BUFDESC_SIZE_BITS;
// A0 = 1 << 32 | 1 << 8 and R0 = 1 << 30 | 1 << 2 (src/bufdesc.rs).
const uvec2 BUFDESC_A0 = uvec2(0x100u, 1u);
const uint BUFDESC_R0 = 0x40000004u;

// Word `k` (< dw) of the type-`ty` descriptor of (`addr` low/high, `range`).
uint bufdesc_word(Words tab, uint ty, uint dw, uvec2 addr, uint range, uint k) {
    uint at = ty * BUFDESC_ENTRIES * dw;
    uint v = tab.w[at + k];
    uvec2 da = addr ^ BUFDESC_A0;
    uint dr = range ^ BUFDESC_R0;
    // Address bits 2-31 then 32-46, then size bits 2-30; a mask entry e sits at (1 + e) * dw.
    for (uint b = 2u; b < 32u; b++) {
        if ((da.x >> b & 1u) != 0u) {
            v ^= tab.w[at + (b - 1u) * dw + k];
        }
    }
    for (uint b = 0u; b < 15u; b++) {
        if ((da.y >> b & 1u) != 0u) {
            v ^= tab.w[at + (b + 31u) * dw + k];
        }
    }
    for (uint b = 2u; b < 31u; b++) {
        if ((dr >> b & 1u) != 0u) {
            v ^= tab.w[at + (b - 1u + BUFDESC_ADDR_BITS) * dw + k];
        }
    }
    return v;
}
