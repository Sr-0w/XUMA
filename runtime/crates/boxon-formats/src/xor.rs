//! Addresses in the pipe/bank XOR swizzle modes (`_X`, `_T`, and the variable-block `VAR_*_X`) of
//! the Xbox Series GPUs: per coordinate bit, the in-block byte offset that bit toggles.
//!
//! The tables (`xor_bases.rs`) come from AMD addrlib (`Addr2ComputeSurfaceAddrFromCoord`, GFX10.3,
//! PAL c5e8000, chip revision 0x28) for the consoles' pipe configurations: `GB_ADDR_CONFIG` 0x305
//! on the Series X (32 pipes, 8 packers, 256-byte interleave), 0x203 on the Series S. Each table
//! was checked against addrlib on 20000 random coordinates, slices included. Scope: 2D, one
//! sample, every mip and array slice (the slice index is an input of the equation), elements of
//! one to sixteen bytes (block-compressed formats by their block size). A variable block is 16 KiB
//! per pipe: 512 KiB on the Series X, 128 KiB on the Series S.
//!
//! The coordinate bits above the block also toggle in-block bits: that is the pipe XOR. The tables
//! therefore index by the coordinate's low bits, not by the in-block coordinate.

#[path = "xor_bases.rs"]
mod bases;

/// One 64 KiB block's size in bytes (`SW_64KB_R_X`).
pub const BLOCK_BYTES: u64 = 1 << 16;

/// log2 of the block of a variable-block mode (`VAR_*_X`): 16 KiB per pipe.
pub fn var_block_log2(series_s: bool) -> u32 {
    if series_s { 17 } else { 19 }
}

/// Every combination of the basis offsets: entry `i` is the XOR of the
/// offsets of `i`'s set bits.
fn contributions(basis: &[u32]) -> Vec<u32> {
    let mut offsets = vec![0; 1 << basis.len()];
    for (bit, &value) in basis.iter().enumerate() {
        let n = 1 << bit;
        for i in 0..n {
            offsets[n + i] = offsets[i] ^ value;
        }
    }
    offsets
}

/// log2 of the elements of a row that stay contiguous (see [`Equation::run_log2`]), at most
/// 16 bytes' worth.
fn run_log2(bytes: u32, x: &[u32], y: &[u32], z: &[u32]) -> u32 {
    let mut k = 0;
    while (bytes << k) < 16 && x.get(k as usize) == Some(&(bytes << k)) {
        k += 1;
    }
    let run = bytes << k;
    debug_assert!(x[k as usize..].iter().chain(y).chain(z).all(|v| v % run == 0));
    k
}

/// The in-block address equation of one XOR swizzle mode and element size on one console.
#[derive(Debug, PartialEq, Eq)]
pub struct Equation {
    /// log2 of the block size in bytes.
    pub block_log2: u32,
    /// log2 of the elements of a row that always lie next to each other in memory (at most
    /// 16 bytes): the low x bits whose offsets are the element's own, below every other bit's
    /// (display modes of 1-byte elements and depth modes interleave x and y sooner).
    pub run_log2: u32,
    ox: Vec<u32>,
    oy: Vec<u32>,
    oz: Vec<u32>,
}

impl Equation {
    /// The equation of 2D `swizzle` (a hardware mode number) with `element_bytes` elements;
    /// `None` where addrlib has none (non-XOR modes, `SW_4KB_R_X`, the 3D-only `_T` modes).
    pub fn get(series_s: bool, swizzle: u32, element_bytes: u32) -> Option<&'static Equation> {
        use std::sync::OnceLock;
        static ALL: OnceLock<Vec<((bool, u32, u32), Equation)>> = OnceLock::new();
        let all = ALL.get_or_init(|| {
            bases::BASES
                .iter()
                .map(|&(s, mode, bytes, log2, x, y, z)| {
                    let run_log2 = run_log2(bytes, x, y, z);
                    ((s, mode, bytes), Equation { block_log2: log2, run_log2, ox: contributions(x), oy: contributions(y), oz: contributions(z) })
                })
                .collect()
        });
        all.iter().find(|(k, _)| *k == (series_s, swizzle, element_bytes)).map(|(_, e)| e)
    }

    /// The in-block byte offset of element (`x`, `y`) of array slice `slice`, for coordinates in
    /// the mip's frame shifted by its tail position.
    #[inline]
    pub fn inside(&self, x: u32, y: u32, slice: u32) -> u32 {
        self.ox[x as usize & (self.ox.len() - 1)] ^ self.oy[y as usize & (self.oy.len() - 1)] ^ self.oz[slice as usize & (self.oz.len() - 1)]
    }
}

/// The address equation of one `SW_64KB_R_X` surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderXor {
    pub element_bytes: u32,
    /// Block width and height in elements.
    pub block: [u32; 2],
    /// Row pitch in elements (a multiple of the block width).
    pub pitch: u32,
    /// Rows, padded to the block height.
    pub rows: u32,
    eq: &'static Equation,
}

impl RenderXor {
    /// The equation for a `width` x `height` surface of `element_bytes`
    /// elements; `None` for an element size without a table.
    pub fn new(series_s: bool, element_bytes: u32, width: u32, height: u32) -> Option<RenderXor> {
        let eq = Equation::get(series_s, 27, element_bytes)?;
        // 64 KiB of elements, the extra bit going to the width (addrlib's
        // block shape for 2D): 4 bytes -> 128x128, 2 -> 256x128, 8 -> 128x64.
        let log2 = 16 - element_bytes.trailing_zeros();
        let block = [1 << log2.div_ceil(2), 1 << (log2 / 2)];
        Some(RenderXor {
            element_bytes,
            block,
            pitch: width.max(1).next_multiple_of(block[0]),
            rows: height.max(1).next_multiple_of(block[1]),
            eq,
        })
    }

    /// Bytes the surface takes.
    pub fn size(&self) -> u64 {
        u64::from(self.pitch / self.block[0]) * u64::from(self.rows / self.block[1]) * BLOCK_BYTES
    }

    /// Byte offset of element (`x`, `y`).
    pub fn offset(&self, x: u32, y: u32) -> u64 {
        let [w, h] = self.block;
        let block = u64::from(y / h) * u64::from(self.pitch / w) + u64::from(x / w);
        block * BLOCK_BYTES + u64::from(self.eq.inside(x, y, 0))
    }

    /// Calls `run(tiled_offset, x)` for each run of elements of row `y` that
    /// lie next to each other in tiled memory: the low four address bits are
    /// x bits only for every table here, so 16 bytes (`16 / element_bytes`
    /// elements) are always one run; the last run of a row may be shorter
    /// (`width` elements per row).
    pub fn runs(&self, y: u32, width: u32, mut run: impl FnMut(u64, u32, u32)) {
        let step = 16 / self.element_bytes;
        for x in (0..width).step_by(step as usize) {
            run(self.offset(x, y), x, step.min(width - x));
        }
    }

    /// Copies the tiled surface to linear rows `row_pitch` bytes apart
    /// (`width` x `height` elements). False when a buffer is too small.
    pub fn detile(&self, tiled: &[u8], width: u32, height: u32, linear: &mut [u8], row_pitch: usize) -> bool {
        let n = self.element_bytes as usize;
        let row = width as usize * n;
        if (tiled.len() as u64) < self.size() || row_pitch < row || height == 0 || linear.len() < (height as usize - 1) * row_pitch + row {
            return false;
        }
        for y in 0..height {
            self.runs(y, width, |at, x, count| {
                let l = y as usize * row_pitch + x as usize * n;
                let len = count as usize * n;
                linear[l..][..len].copy_from_slice(&tiled[at as usize..][..len]);
            });
        }
        true
    }

    /// The reverse of [`RenderXor::detile`].
    pub fn tile(&self, tiled: &mut [u8], width: u32, height: u32, linear: &[u8], row_pitch: usize) -> bool {
        let n = self.element_bytes as usize;
        let row = width as usize * n;
        if (tiled.len() as u64) < self.size() || row_pitch < row || height == 0 || linear.len() < (height as usize - 1) * row_pitch + row {
            return false;
        }
        for y in 0..height {
            self.runs(y, width, |at, x, count| {
                let l = y as usize * row_pitch + x as usize * n;
                let len = count as usize * n;
                tiled[at as usize..][..len].copy_from_slice(&linear[l..][..len]);
            });
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks FNV-1a of all little-endian u32 addresses in row order, as AMD
    /// Addr2ComputeSurfaceAddrFromCoord (GFX10.3 PAL c5e8000) emits them.
    /// Odd sizes check the high coordinate bits and a short last run.
    #[test]
    fn matches_addrlib_offsets_and_round_trips_padded_rows() {
        for (series_s, n, hashes) in [
            (false, 2, [0x10514417061b8725, 0x11a55308ad39a7b9]),
            (false, 4, [0xd4556429b544c925, 0x7a2302116719e58f]),
            (false, 8, [0x30aa25589f795b25, 0xb5f483c6ddf11404]),
            (true, 8, [0xe107baa89506c525, 0x7b7f2a812bdc611b]),
            (true, 2, [0x67cde4ff6e728f25, 0x2eb48d52f015da36]),
            (true, 4, [0xce798e86f5ab1d25, 0x6cddf048fc97e768]),
            (false, 1, [0xf4ccfa98d321fd25, 0x4aee407dc6975c1c]),
            (false, 16, [0xd5931d823f530725, 0x9b37de31831f5f0c]),
            (true, 1, [0x78135f18e64d4325, 0x3bce6d00beeee83b]),
            (true, 16, [0x93d25cc323890725, 0x3a3b58f3451694bb]),
        ] {
            for ((w, h), expected) in [(256u32, 256u32), (513, 357)].into_iter().zip(hashes) {
                let l = RenderXor::new(series_s, n, w, h).unwrap();
                let pitch = w as usize * n as usize + 32;
                let mut linear = vec![0x55; pitch * h as usize];
                let mut tiled = vec![0xee; l.size() as usize];
                let mut reference = tiled.clone();
                let mut hash = 0xcbf29ce484222325u64;
                for y in 0..h {
                    for x in 0..w {
                        let at = l.offset(x, y) as u32;
                        for b in at.to_le_bytes() {
                            hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
                        }
                        let k = u64::from(x + w * y).wrapping_mul(0x9e3779b97f4a7c15);
                        let mut seed = [0u8; 16];
                        seed[..8].copy_from_slice(&k.to_le_bytes());
                        seed[8..].copy_from_slice(&k.rotate_left(29).to_le_bytes());
                        let src = y as usize * pitch + x as usize * n as usize;
                        linear[src..][..n as usize].copy_from_slice(&seed[..n as usize]);
                        reference[at as usize..][..n as usize].copy_from_slice(&seed[..n as usize]);
                    }
                }
                assert_eq!(hash, expected, "series_s {series_s} bytes {n} {w}x{h}");
                assert!(l.tile(&mut tiled, w, h, &linear, pitch));
                assert_eq!(tiled, reference);
                let mut output = vec![0x55; linear.len()];
                assert!(l.detile(&tiled, w, h, &mut output, pitch));
                assert_eq!(linear, output);
            }
        }
    }

    /// Every element of a block-aligned surface has its own address inside
    /// the surface (the equation is a bijection onto the padded size).
    #[test]
    fn addresses_are_a_bijection() {
        for series_s in [false, true] {
            for n in [1, 2, 4, 8, 16] {
                let l = RenderXor::new(series_s, n, 512, 512).unwrap();
                let mut seen = vec![false; (l.size() / u64::from(n)) as usize];
                for y in 0..l.rows {
                    for x in 0..l.pitch {
                        let at = l.offset(x, y);
                        assert_eq!(at % u64::from(n), 0);
                        let i = (at / u64::from(n)) as usize;
                        assert!(!seen[i], "series_s {series_s} bytes {n}: ({x},{y}) collides");
                        seen[i] = true;
                    }
                }
            }
        }
    }

    #[test]
    fn no_table_for_other_element_sizes() {
        for n in [3, 12, 32] {
            assert!(RenderXor::new(false, n, 64, 64).is_none());
        }
    }
}

#[cfg(test)]
mod equation_tests {
    use super::*;

    /// Every equation's run (its low x bits) is contiguous: every other bit's offset is a whole
    /// number of runs, and offsets stay inside the block. The 4 and 64 KiB render modes keep
    /// 16-byte runs.
    #[test]
    fn runs_are_contiguous() {
        for &(s, mode, bytes, log2, x, y, z) in bases::BASES {
            let k = run_log2(bytes, x, y, z);
            let run = bytes << k;
            for &v in x[k as usize..].iter().chain(y).chain(z) {
                assert_eq!(v % run, 0, "{s} {mode} {bytes}");
                assert!(v < 1 << log2);
            }
            if matches!(mode, 21 | 25 | 27 | 31) {
                assert_eq!(run, 16, "{s} {mode} {bytes}");
            }
        }
    }
}
