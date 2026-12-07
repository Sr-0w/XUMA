//! Device memory for a block: the extents (memory, buffer, device address) of one allocation
//! (`try_alloc_extents`).

use super::*;

/// Tries to satisfy `len` bytes of `kind` from existing chunks in `st` and any `made` chunks
/// allocated outside `Memory::state`. Rolls back any tentative free-list carvings in `st` and
/// returns `CommitAlloc::Need(missing)` when chunks must be created outside the lock; otherwise
/// enters only the needed `made` chunks into `st` and returns `CommitAlloc::Ready(extents)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_alloc_extents(
    st: &mut State,
    held: &[std::sync::atomic::AtomicU64; 3],
    used: &[std::sync::atomic::AtomicU64; 3],
    cfg_chunk_size: u64,
    max_bo: u64,
    kind: Kind,
    len: u64,
    made: &mut Vec<MadeChunk>,
) -> CommitAlloc {
    let chunk_size = cfg_chunk_size.min(max_bo);
    enum Source {
        Existing { chunk: u32, chunk_off: u64 },
        Made { idx: usize, chunk_off: u64 },
    }
    let mut planned: Vec<(u64, u64, Source)> = Vec::new();
    let mut carved_existing: Vec<(u32, u64, u64)> = Vec::new();
    let mut made_free: Vec<Option<FreeList>> = made
        .iter()
        .map(|m| (m.kind == kind).then(|| FreeList::new(m.size)))
        .collect();
    let mut made_used: Vec<bool> = vec![false; made.len()];
    let mut missing: Vec<(u64, bool)> = Vec::new();
    let mut missing_free: Vec<Option<FreeList>> = Vec::new();

    let mut off = 0u64;
    while off < len {
        let n = (len - off).min(max_bo);
        let align = if os::needs_64k_suballoc() || n >= 64 * KIB { 64 * KIB } else { PAGE };
        if n <= chunk_size / 2 {
            let mut found = None;
            for &id in &st.by_kind[kind.index()] {
                let c = st.chunks.get_mut(&id).unwrap();
                if c.dedicated { continue; }
                if let Some(chunk_off) = c.free.alloc(n, align) {
                    found = Some((id, chunk_off));
                    break;
                }
            }
            if let Some((chunk, chunk_off)) = found {
                carved_existing.push((chunk, chunk_off, n));
                planned.push((off, n, Source::Existing { chunk, chunk_off }));
            } else {
                let mut found_made = None;
                for (mi, m) in made.iter().enumerate() {
                    if m.kind != kind || m.dedicated || m.size != chunk_size { continue; }
                    if let Some(chunk_off) = made_free[mi].as_mut().unwrap().alloc(n, align) {
                        made_used[mi] = true;
                        found_made = Some((mi, chunk_off));
                        break;
                    }
                }
                if let Some((idx, chunk_off)) = found_made {
                    planned.push((off, n, Source::Made { idx, chunk_off }));
                } else {
                    let mut fit_missing = false;
                    for f in missing_free.iter_mut().flatten() {
                        if f.alloc(n, align).is_some() {
                            fit_missing = true;
                            break;
                        }
                    }
                    if !fit_missing {
                        let mut f = FreeList::new(chunk_size);
                        f.alloc(n, align).unwrap();
                        missing.push((chunk_size, false));
                        missing_free.push(Some(f));
                    }
                }
            }
        } else {
            let mut found_made = None;
            for (mi, m) in made.iter().enumerate() {
                if m.kind == kind && m.dedicated && m.size == n && !made_used[mi] {
                    made_used[mi] = true;
                    made_free[mi].as_mut().unwrap().alloc(n, PAGE).unwrap();
                    found_made = Some(mi);
                    break;
                }
            }
            if let Some(idx) = found_made {
                planned.push((off, n, Source::Made { idx, chunk_off: 0 }));
            } else {
                missing.push((n, true));
                missing_free.push(None);
            }
        }
        off += n;
    }

    if !missing.is_empty() {
        for (id, chunk_off, piece_len) in carved_existing {
            st.chunks.get_mut(&id).unwrap().free.free(chunk_off, piece_len);
        }
        return CommitAlloc::Need(missing);
    }

    let mut made_ids = vec![0u32; made.len()];
    let mut remaining = Vec::new();
    for (mi, m) in std::mem::take(made).into_iter().enumerate() {
        if made_used[mi] {
            let id = st.enter_chunk(held, m.kind, m.size, m.dedicated, m.raw);
            st.chunks.get_mut(&id).unwrap().free = made_free[mi].take().unwrap();
            made_ids[mi] = id;
        } else {
            remaining.push(m);
        }
    }
    *made = remaining;

    let extents = planned
        .into_iter()
        .map(|(block_off, piece_len, src)| {
            let (chunk, chunk_off) = match src {
                Source::Existing { chunk, chunk_off } => (chunk, chunk_off),
                Source::Made { idx, chunk_off } => (made_ids[idx], chunk_off),
            };
            ExtentState { block_off, len: piece_len, chunk, chunk_off }
        })
        .collect();
    used[kind.index()].fetch_add(len, Relaxed);
    CommitAlloc::Ready(extents)
}
