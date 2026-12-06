//! Slot rewrites vkback starts itself (not a title write), counted by kind:
//! - supersede: slots of placed textures made stale by a new one nulled (placed.rs `supersede_placed`);
//! - level: slots of an image replaced by one with more levels nulled (placed.rs `hold_lower`);
//! - retry: slots written again at an Execute (`take_retry_slots`: an image that went under its
//!   slots, level growth, causes that can pass).
//! Port of the measurement in boxon-gpu-vk 4679615a (upstream, descriptor/host.rs `VIEWS_REMADE`,
//! `texture_views_remade`). Until 2026-12-06 the count also said how many were made with a
//! submission in flight (167,702 of 186,484 in run vk171): such a rewrite changed the descriptor
//! buffer under work that read it. It no longer can: every slot write reaches the device's buffers
//! with the next submission's slot update (slotstore.rs, contract C4), so the split is gone.

#[derive(Clone, Copy)]
pub(crate) enum Why {
    Supersede = 0,
    Level = 1,
    Retry = 2,
}

/// Per `Why`: slots rewritten since the start.
#[derive(Default)]
pub struct Remade([u64; 3]);

impl Remade {
    pub(crate) fn add(&mut self, why: Why, slots: u64) {
        self.0[why as usize] += slots;
    }

    /// For the 5-s summary line.
    pub fn report(&self) -> String {
        let [s, l, r] = self.0;
        format!("slots rewritten by vkback {} (supersede {s} level {l} retry {r})", s + l + r)
    }
}

impl crate::VulkanBackend {
    /// Counts `slots` rewrites of kind `why`.
    pub(crate) fn count_remade(&mut self, why: Why, slots: usize) {
        self.remade.add(why, slots as u64);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn report() {
        let mut r = super::Remade::default();
        r.add(super::Why::Supersede, 3);
        r.add(super::Why::Retry, 2);
        r.add(super::Why::Level, 1);
        assert_eq!(r.report(), "slots rewritten by vkback 6 (supersede 3 level 1 retry 2)");
    }
}
