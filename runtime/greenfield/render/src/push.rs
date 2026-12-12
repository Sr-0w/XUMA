//! The push constant block a draw or dispatch hands its shaders, filled by a program compiled once
//! per pipeline (design rule 2: nothing is resolved again per draw).
//!
//! **The contract with the translator** (vkshader; the shaders' interface in their meta):
//! * each stage's block starts at its `push_base` (pixel shaders at word 32, the others at 0);
//! * first, two words per root descriptor in push order: the 64-bit device address of root view
//!   (`'c'` constant, `'s'` shader resource, `'u'` unordered) of that slot; `('s', 255)` is the
//!   tables buffer (`SLOT_STRIDES`);
//! * then the user words, each `(index, slot, kind, dword)`: kind 0 a root constant's dword, 2 a
//!   root table (its byte offset from the bound view heap's start), 6 + a host word (`USER_*`):
//!   0x100 the title memory views' base, 0x101/0x102 a table descriptor's view address,
//!   0x103 zero, 0x104/0x105 a root view's address, 0x106 the dispatch's threads in x,
//!   0x107/0x108 the view heap's start.
//!
//! Compiling turns that interface into a flat list of (destination word, source) pairs; filling
//! walks it once with the list's root state ([`Roots`]): a load and a store per word.

/// Root parameters a list may set per stage.
pub const ROOT_SLOTS: usize = 64;
/// Dwords per root constant slot.
pub const ROOT_DWORDS: usize = 64;
/// Words of the push block (256 bytes).
pub const PUSH_WORDS: usize = 64;

/// Where a push word comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    /// Root constant `slot`, dword `dword`.
    Const { slot: u8, dword: u8 },
    /// Root table `slot` as a byte offset from the view heap's start.
    Table { slot: u8 },
    /// Root view `slot`'s device address, low or high word.
    ViewLo { slot: u8 },
    ViewHi { slot: u8 },
    /// Root view `slot`'s title address, low or high word (host words 0x104/0x105).
    TitleLo { slot: u8 },
    TitleHi { slot: u8 },
    /// The tables buffer's device address, low or high word.
    TablesLo,
    TablesHi,
    /// The title memory views' base slot (0x100).
    MemoryBase,
    /// The view heap's start, low or high word (0x107/0x108).
    HeapLo,
    HeapHi,
    /// The dispatch's threads in x (0x106).
    ThreadsX,
    Zero,
}

/// The interface of one translated stage (from its meta).
pub struct StageInterface<'a> {
    pub push_base: u32,
    /// Root descriptors in push order: class (`'c'`, `'s'`, `'u'`) and slot.
    pub roots: &'a [(char, u32)],
    /// User words: (index, slot, kind, dword).
    pub user_words: &'a [(u32, u32, u32, u32)],
    pub user_dwords: u32,
}

/// A pipeline's push program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PushProgram {
    words: Vec<(u8, Src)>,
    /// Words of the block the shaders read.
    pub len: u8,
    /// Host words the program cannot fill yet (0x101/0x102: a table descriptor's view address,
    /// read by the shader from the record in the direct design), counted at compile.
    pub unsupported: Vec<u32>,
}

impl PushProgram {
    /// Compiles the stages' interfaces. `Err` when the block would pass 256 bytes or a word kind
    /// is unknown (the pipeline is refused loudly, never run with wrong words).
    pub fn compile(stages: &[StageInterface<'_>]) -> Result<PushProgram, String> {
        let mut p = PushProgram::default();
        let mut len = 0usize;
        let small = |v: u32, what: &str| u8::try_from(v).map_err(|_| format!("{what} {v} past the push block"));
        for s in stages {
            let base = s.push_base as usize;
            for (i, &(class, slot)) in s.roots.iter().enumerate() {
                let at = base + 2 * i;
                let (lo, hi) = if class == 's' && slot == 255 {
                    (Src::TablesLo, Src::TablesHi)
                } else {
                    let slot = small(slot, "root slot")?;
                    (Src::ViewLo { slot }, Src::ViewHi { slot })
                };
                p.words.push((small(at as u32, "word")?, lo));
                p.words.push((small(at as u32 + 1, "word")?, hi));
            }
            let user = base + 2 * s.roots.len();
            for &(index, slot, kind, dword) in s.user_words {
                let src = match kind {
                    0 => Src::Const { slot: small(slot, "root slot")?, dword: small(dword, "root dword")? },
                    2 => Src::Table { slot: small(slot, "root slot")? },
                    k if k >= 6 => match k - 6 {
                        0x100 => Src::MemoryBase,
                        w @ (0x101 | 0x102) => {
                            p.unsupported.push(w);
                            Src::Zero
                        }
                        0x103 => Src::Zero,
                        0x104 => Src::TitleLo { slot: small(slot, "root slot")? },
                        0x105 => Src::TitleHi { slot: small(slot, "root slot")? },
                        0x106 => Src::ThreadsX,
                        0x107 => Src::HeapLo,
                        0x108 => Src::HeapHi,
                        w => return Err(format!("host user word {w:#x} unknown")),
                    },
                    k => return Err(format!("user word kind {k} not filled")),
                };
                p.words.push((small((user + index as usize) as u32, "word")?, src));
            }
            len = len.max(user + s.user_dwords as usize);
        }
        if len > PUSH_WORDS {
            return Err(format!("push block of {len} words, past 64"));
        }
        p.len = len as u8;
        Ok(p)
    }

    /// The (destination word, source) pairs.
    pub fn words(&self) -> &[(u8, Src)] {
        &self.words
    }

    /// Whether a word is the dispatch's threads in x.
    pub fn reads_threads_x(&self) -> bool {
        self.words.iter().any(|&(_, s)| s == Src::ThreadsX)
    }

    /// Fills the block from `roots` and `ctx`; the words past `len` are left as they are.
    #[inline]
    pub fn fill(&self, roots: &Roots, ctx: &PushCtx, out: &mut [u32; PUSH_WORDS]) {
        for &(at, src) in &self.words {
            out[at as usize] = match src {
                Src::Const { slot, dword } => roots.constant(slot, dword),
                Src::Table { slot } => roots.table(slot).wrapping_sub(ctx.heap_start) as u32,
                Src::ViewLo { slot } => roots.view_device(slot, ctx.bias, ctx.zero) as u32,
                Src::ViewHi { slot } => (roots.view_device(slot, ctx.bias, ctx.zero) >> 32) as u32,
                Src::TitleLo { slot } => roots.view(slot) as u32,
                Src::TitleHi { slot } => (roots.view(slot) >> 32) as u32,
                Src::TablesLo => ctx.tables as u32,
                Src::TablesHi => (ctx.tables >> 32) as u32,
                Src::MemoryBase => ctx.memory_base,
                Src::HeapLo => ctx.heap_start as u32,
                Src::HeapHi => (ctx.heap_start >> 32) as u32,
                Src::ThreadsX => ctx.threads_x,
                Src::Zero => 0,
            };
        }
    }
}

/// What the block takes from outside the list's roots.
#[derive(Clone, Copy, Debug, Default)]
pub struct PushCtx {
    /// Device address of title address 0 (umem's bias).
    pub bias: u64,
    /// The device address a root view never set reads (a zeroed buffer, never address 0).
    pub zero: u64,
    pub tables: u64,
    pub heap_start: u64,
    pub memory_base: u32,
    pub threads_x: u32,
}

/// A list's root state for one bind point (graphics or compute): flat arrays, no map.
#[derive(Clone)]
pub struct Roots {
    constants: Box<[u32; ROOT_SLOTS * ROOT_DWORDS]>,
    tables: [u64; ROOT_SLOTS],
    views: [u64; ROOT_SLOTS],
    views_set: u64,
}

impl Default for Roots {
    fn default() -> Self {
        Self { constants: Box::new([0; ROOT_SLOTS * ROOT_DWORDS]), tables: [0; ROOT_SLOTS], views: [0; ROOT_SLOTS], views_set: 0 }
    }
}

impl Roots {
    /// As at the start of a list: nothing set.
    pub fn reset(&mut self) {
        self.constants.fill(0);
        self.tables = [0; ROOT_SLOTS];
        self.views = [0; ROOT_SLOTS];
        self.views_set = 0;
    }

    /// Root constants `values` at `slot` from dword `offset` (past the arrays: dropped, false).
    #[inline]
    pub fn set_constants(&mut self, slot: u32, offset: u32, values: &[u32]) -> bool {
        let (s, o) = (slot as usize, offset as usize);
        if s >= ROOT_SLOTS || o + values.len() > ROOT_DWORDS {
            return false;
        }
        self.constants[s * ROOT_DWORDS + o..s * ROOT_DWORDS + o + values.len()].copy_from_slice(values);
        true
    }

    #[inline]
    pub fn set_table(&mut self, slot: u32, handle: u64) -> bool {
        let Some(t) = self.tables.get_mut(slot as usize) else { return false };
        *t = handle;
        true
    }

    #[inline]
    pub fn set_view(&mut self, slot: u32, address: u64) -> bool {
        let Some(v) = self.views.get_mut(slot as usize) else { return false };
        *v = address;
        self.views_set |= 1 << slot;
        true
    }

    #[inline]
    fn constant(&self, slot: u8, dword: u8) -> u32 {
        self.constants.get(slot as usize * ROOT_DWORDS + dword as usize).copied().unwrap_or(0)
    }

    /// Root slot `slot`'s descriptor table address (0: unset).
    #[inline]
    pub fn table_at(&self, slot: u8) -> u64 {
        self.table(slot)
    }

    /// Root slot `slot`'s view address (0: unset).
    #[inline]
    pub fn view_at(&self, slot: u8) -> u64 {
        self.view(slot)
    }

    #[inline]
    fn table(&self, slot: u8) -> u64 {
        self.tables[slot as usize % ROOT_SLOTS]
    }

    #[inline]
    fn view(&self, slot: u8) -> u64 {
        self.views[slot as usize % ROOT_SLOTS]
    }

    /// A root view's device address; a view never set, or set to 0, reads the zero buffer.
    #[inline]
    fn view_device(&self, slot: u8, bias: u64, zero: u64) -> u64 {
        let a = self.view(slot);
        if a == 0 { zero } else { a + bias }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vertex_and_pixel_block() {
        let vs_roots = [('c', 0), ('s', 255)];
        let vs_words = [(0, 1, 0, 2), (1, 3, 2, 0), (2, 0, 6 + 0x100, 0)];
        let ps_roots = [('u', 4)];
        let ps_words = [(0, 0, 6 + 0x104, 0), (1, 0, 6 + 0x105, 0)];
        let p = PushProgram::compile(&[
            StageInterface { push_base: 0, roots: &vs_roots, user_words: &vs_words, user_dwords: 3 },
            StageInterface { push_base: 32, roots: &ps_roots, user_words: &ps_words, user_dwords: 2 },
        ])
        .unwrap();
        assert_eq!(p.len, 32 + 2 + 2);
        let mut r = Roots::default();
        assert!(r.set_constants(1, 2, &[0xabcd]));
        assert!(r.set_table(3, 0x1000 + 32 * 7));
        assert!(r.set_view(0, 0x5000));
        assert!(r.set_view(4, 0x6_0000_0000));
        let ctx = PushCtx { bias: 0x2000_0000_0000, zero: 0xdead_0000, tables: 0x7_0000_1000, heap_start: 0x1000, memory_base: 9, threads_x: 0 };
        let mut out = [0u32; PUSH_WORDS];
        p.fill(&r, &ctx, &mut out);
        // Root c0: device address of 0x5000.
        assert_eq!(u64::from(out[0]) | u64::from(out[1]) << 32, 0x2000_0000_5000);
        // ('s', 255): the tables buffer.
        assert_eq!(u64::from(out[2]) | u64::from(out[3]) << 32, 0x7_0000_1000);
        // User words after the two roots: constant, table offset in bytes, memory base.
        assert_eq!(&out[4..7], &[0xabcd, 32 * 7, 9]);
        // Pixel stage at 32: root u4, then its title address words.
        assert_eq!(u64::from(out[32]) | u64::from(out[33]) << 32, 0x2000_0000_0000 + 0x6_0000_0000);
        assert_eq!(&out[34..36], &[0x5000, 0]);
    }

    #[test]
    fn a_root_view_never_set_reads_the_zero_buffer() {
        let p = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[('s', 2)], user_words: &[], user_dwords: 0 }]).unwrap();
        let mut out = [0u32; PUSH_WORDS];
        p.fill(&Roots::default(), &PushCtx { zero: 0x1234_5678_0000, ..Default::default() }, &mut out);
        assert_eq!(u64::from(out[0]) | u64::from(out[1]) << 32, 0x1234_5678_0000);
    }

    #[test]
    fn a_block_past_256_bytes_or_an_unknown_word_is_refused() {
        let words: Vec<_> = (0..70).map(|i| (i, 0, 0, 0)).collect();
        assert!(PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &words, user_dwords: 70 }]).is_err());
        assert!(PushProgram::compile(&[StageInterface { push_base: 0, roots: &[], user_words: &[(0, 0, 6 + 0x1ff, 0)], user_dwords: 1 }]).is_err());
    }
}
