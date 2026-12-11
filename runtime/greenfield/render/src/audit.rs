//! Texture contents audit (with the frame dumps, `XUMA_DUMP_DIR`): a fingerprint of the title
//! memory behind each texture copied from it, taken at its fill and again at a dump. A texture
//! whose memory changed since its last fill was not filled again (a write the registry did not
//! see: stale contents); one whose memory read as zeros was filled empty.

/// Sampled reads per fingerprint, and their size.
const SAMPLES: u64 = 64;
const SPAN: usize = 64;

/// A fingerprint of `len` bytes at `address`: an FNV-1a hash of 64 evenly spread 64-byte samples,
/// and whether every sample was zero, read through `read` (umem's own view of the pages: the title
/// address may have no CPU mapping). `None` when the memory cannot be read.
pub fn fingerprint(address: u64, len: u64, read: impl Fn(u64, &mut [u8]) -> bool) -> Option<(u64, bool)> {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut zero = true;
    let mut buf = [0u8; SPAN];
    let n = if len < SPAN as u64 * SAMPLES { 1 } else { SAMPLES };
    for k in 0..n {
        let at = address + (len.saturating_sub(SPAN as u64) * k / n.max(1)) / 64 * 64;
        let take = (SPAN as u64).min(len) as usize;
        if !read(at, &mut buf[..take]) {
            return None;
        }
        for &b in &buf[..take] {
            zero &= b == 0;
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    Some((h, zero))
}

/// The audit's counts.
#[derive(Default, Debug, Clone, Copy)]
pub struct AuditStats {
    /// Fills whose title memory read as zeros.
    pub filled_empty: u64,
    /// At the last audit: textures registered, stale (memory changed since their fill), empty now
    /// (memory still zeros), unreadable.
    pub registered: u64,
    pub stale: u64,
    pub empty_now: u64,
    pub unreadable: u64,
}
