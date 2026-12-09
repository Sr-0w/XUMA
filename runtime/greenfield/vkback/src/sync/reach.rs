//! Which title memory a program's stores can reach (closure C3: the shared clamp prologue,
//! sync.rs `pro_stores_may_reach`). The translator says the kinds of memory a program stores to
//! (`boxon_vkshader::emit::stores`); D3D12 bounds where each kind can land:
//! * an image store lands in an image, and in title memory only through an image bound in place
//!   with unordered access (its physical pages are kept here as it is made and forgotten);
//! * a buffer store goes through a buffer descriptor, which exists only for a buffer resource made
//!   with unordered access (`D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`): the title addresses such
//!   buffers cover are kept here, and a record is reached when any address that shows one of its
//!   physical pages (the ledger's views: aliases and remaps included) lies in one.
//!
//! A store by address (`GLOBAL`) or of unknown kind may land anywhere. A page the ledger does not
//! know counts as reached.

use ash::vk;
use std::collections::HashMap;
use std::sync::Mutex;

const PAGE: u64 = umem::ledger::PAGE;

#[derive(Default)]
struct Reach {
    /// Physical pages (ledger numbers) of the images in place with unordered access, counted.
    image_pages: crate::fx::HashMap<u64, u32>,
    image_of: HashMap<vk::Image, Vec<u64>>,
    /// Title address pages covered by buffer resources with unordered access, counted.
    buffer_pages: crate::fx::HashMap<u64, u32>,
    buffer_of: crate::fx::HashMap<u64, (u64, u64)>,
}

static STATE: Mutex<Option<Reach>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Reach) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Reach::default))
}

fn pages(addr: u64, len: u64) -> impl Iterator<Item = u64> {
    ((addr & !(PAGE - 1))..addr + len.max(1)).step_by(PAGE as usize)
}

fn drop_counted(map: &mut crate::fx::HashMap<u64, u32>, key: u64) {
    if let Some(c) = map.get_mut(&key) {
        *c -= 1;
        if *c == 0 {
            map.remove(&key);
        }
    }
}

/// Image `image` bound in place with unordered access over `range` (Some), or forgotten (None).
pub(crate) fn uav_image(image: vk::Image, range: Option<(u64, u64)>) {
    // (The ledger's numbers first, without this module's lock: no lock order between the two.)
    let numbers: Vec<u64> = range.map_or_else(Vec::new, |(address, bytes)| {
        let l = umem::ledger::lock();
        pages(address, bytes).filter_map(|a| l.shown_at(a).map(|(n, _)| n)).collect()
    });
    with(|r| {
        if let Some(old) = r.image_of.remove(&image) {
            for n in old {
                drop_counted(&mut r.image_pages, n);
            }
        }
        if range.is_some() {
            for &n in &numbers {
                *r.image_pages.entry(n).or_insert(0) += 1;
            }
            r.image_of.insert(image, numbers);
        }
    });
}

/// A buffer resource `id` made at `addr` (`len` bytes, D3D12 resource flags).
pub(crate) fn buffer(id: u64, addr: u64, len: u64, flags: u32) {
    crate::usage::buffer(addr, len, flags);
    if flags & 4 == 0 {
        return;
    }
    crate::derived::card::uav_buffer(addr, len);
    crate::derived::replica::uav_buffer(addr, len);
    with(|r| {
        if let Some((a, l)) = r.buffer_of.insert(id, (addr, len)) {
            for p in pages(a, l) {
                drop_counted(&mut r.buffer_pages, p);
            }
        }
        for p in pages(addr, len) {
            *r.buffer_pages.entry(p).or_insert(0) += 1;
        }
    });
}

/// Buffer resource `id` is gone.
pub(crate) fn buffer_gone(id: u64) {
    with(|r| {
        if let Some((a, l)) = r.buffer_of.remove(&id) {
            for p in pages(a, l) {
                drop_counted(&mut r.buffer_pages, p);
            }
        }
    });
}

/// The ledger's physical page under each page of `[addr, addr + len)` (None: not known).
fn numbers(addr: u64, len: u64) -> Vec<Option<(u64, Vec<u64>)>> {
    let l = umem::ledger::lock();
    pages(addr, len).map(|a| l.shown_at(a).map(|(n, p)| (n, p.views.clone()))).collect()
}

/// Whether a store of the kinds `kinds` may reach title bytes `[addr, addr + len)`.
pub(crate) fn may_reach(kinds: u8, addr: u64, len: u64) -> bool {
    use boxon_vkshader::emit::stores::{BUFFER, IMAGE, SCALAR};
    if kinds == 0 {
        return false;
    }
    if kinds & !(IMAGE | BUFFER | SCALAR) != 0 {
        return true;
    }
    let shown = numbers(addr, len);
    with(|r| {
        shown.iter().any(|s| match s {
            None => true,
            Some((n, views)) => {
                (kinds & IMAGE != 0 && r.image_pages.contains_key(n))
                    || (kinds & (BUFFER | SCALAR) != 0 && (views.iter().any(|v| r.buffer_pages.contains_key(&(v & !(PAGE - 1)))) || views.is_empty()))
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_pages_are_counted_and_released() {
        let mut m = crate::fx::HashMap::default();
        *m.entry(1).or_insert(0) += 1;
        *m.entry(1).or_insert(0) += 1;
        drop_counted(&mut m, 1);
        assert_eq!(m.get(&1), Some(&1));
        drop_counted(&mut m, 1);
        assert!(m.is_empty());
        assert_eq!(pages(PAGE + 5, 2 * PAGE).collect::<Vec<_>>(), vec![PAGE, 2 * PAGE, 3 * PAGE]);
    }
}
