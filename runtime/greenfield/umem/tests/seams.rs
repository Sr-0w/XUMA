//! Seams (umem `seams.rs`): a GPU range over a window border is answered in a seam, a sparse buffer
//! bound to the SAME pages as the windows (docs/xuma/umem-conformance-study.md). GPU test.
mod common;
use ash::vk;
use common::*;
use umem::*;

const WIN: u64 = 1 << 31;

/// A 64 MiB title range centred on a window border (below the end of the title window).
fn over_a_border() -> (usize, usize) {
    for k in [5u64, 9, 13, 21, 29, 37, 45, 53] {
        let border = (k * WIN) as usize;
        if let Ok(w) = reserve(Some(border - 32 * MIB as usize), 64 * MIB) {
            return (w, border);
        }
    }
    panic!("no free 64 MiB over a window border");
}

fn copy_out(h: &Harness, src: (vk::Buffer, u64), dst: usize, len: u64) {
    let (db, d_o, _) = h.mem.gpu_address_of(dst).expect("dst");
    h.gpu(|d, cb| unsafe { d.cmd_copy_buffer(cb, src.0, db, &[vk::BufferCopy { src_offset: src.1, dst_offset: d_o, size: len }]) });
}

#[test]
fn a_range_over_a_border_is_read_and_written_through_a_seam_over_the_same_pages() {
    let h = harness(small_cfg());
    let (w, border) = over_a_border();
    let a = h.mem.commit(Kind::GttCached, w, 64 * MIB).unwrap();
    let span = 2 * MIB;
    let at = border - MIB as usize;
    let words = (span / 4) as usize;
    unsafe {
        for i in 0..words {
            wr(at + 4 * i, 0x5e00_0000 ^ i as u32);
        }
    }
    // The windows on each side, and the seam (made by the bind that bound both sides of the border,
    // given what the windows hold; looked up here without a lock).
    let left = h.mem.locate(at).unwrap();
    let right = h.mem.locate(border).unwrap();
    assert_ne!(left.buffer, right.buffer, "two windows meet at the border");
    let l = h.mem.locate_span(at, span).unwrap();
    assert!(l.buffer != left.buffer && l.buffer != right.buffer, "a range over the border is answered in a seam");
    assert_eq!(l.device_address, h.mem.device_bias() + at as u64, "the device address stays the flat one");
    assert!(l.remaining >= span, "the seam holds the whole range");
    assert_eq!(h.mem.locate_span(at, span).unwrap().buffer, l.buffer, "one seam per border");
    // GPU read through the seam -> a plain place in the same commit, read by the CPU.
    let dst = w + 40 * MIB as usize;
    copy_out(&h, (l.buffer, l.offset), dst, span);
    unsafe {
        for i in 0..words {
            assert_eq!(rd(dst + 4 * i), 0x5e00_0000 ^ i as u32, "seam read, word {i}");
        }
    }
    // GPU write through the seam -> the CPU sees it at the title address.
    h.gpu(|d, cb| unsafe { d.cmd_fill_buffer(cb, l.buffer, l.offset, span, 0x0BAD_F00D) });
    unsafe {
        for i in (0..words).step_by(997) {
            assert_eq!(rd(at + 4 * i), 0x0BAD_F00D, "seam write, word {i}");
        }
    }
    // A remap after the seam was made: new pages at the same addresses, mirrored into the seam.
    h.mem.decommit(&a).unwrap();
    let b = h.mem.commit(Kind::GttCached, w, 64 * MIB).unwrap();
    unsafe {
        for i in 0..words {
            wr(at + 4 * i, 0x7700_0000 ^ i as u32);
        }
    }
    let l2 = h.mem.locate_span(at, span).unwrap();
    assert_eq!(l2.buffer, l.buffer, "the seam stays; its binds follow the windows'");
    copy_out(&h, (l2.buffer, l2.offset), dst, span);
    unsafe {
        for i in 0..words {
            assert_eq!(rd(dst + 4 * i), 0x7700_0000 ^ i as u32, "seam after the remap, word {i}");
        }
    }
    assert!(h.mem.stats().seams_made >= 1);
    // The whole commit (32 MiB on each side) is in the same seam, every committed byte reachable.
    let all = h.mem.locate_span(w, 64 * MIB).unwrap();
    assert_eq!(all.buffer, l.buffer);
    assert_eq!(all.remaining, 64 * MIB, "the seam reaches the commit's end");
    // A range that does not cross stays in its window.
    assert_eq!(h.mem.locate_span(w, MIB).unwrap().buffer, h.mem.locate(w).unwrap().buffer);
    h.mem.decommit(&b).unwrap();
}
