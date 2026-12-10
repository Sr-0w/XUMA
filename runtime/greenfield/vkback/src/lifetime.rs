//! Lifetimes of recorded work: what the lists recorded and not yet submitted use is let go only
//! after the submission that carries them, never after a timeline value predicted while they are
//! recorded (CONTRACTS.md C11 L1, "no predicted serials"). A setup flush in the middle of an Execute
//! takes timeline values before that submission; anything stamped with "the next serial" while lists
//! wait would be freed under them (vk234; crash G candidate 2026-12-09). Everything let go meanwhile
//! is stamped `HwRt::OPEN` ([`VulkanBackend::hold_serial`]) and sealed with the real value at the
//! submission ([`VulkanBackend::seal_submission`]); umem's buried memory likewise
//! (`reader_open`/`reader_seal`).

use crate::VulkanBackend;

impl VulkanBackend {
    /// The serial after which what the work being recorded uses may go: the open command buffer's
    /// submission, not known yet (`crate::hwrt::HwRt::OPEN`, sealed at that submission), while one is open; else
    /// the next submission. "The next serial" was wrong while a command buffer is open: a setup
    /// flush in the middle of an Execute takes that serial and finishes first (vk234: a compaction
    /// source buried at it was destroyed before the Execute's tape replayed the copy; driver
    /// access violation).
    /// Lists recorded and not submitted count as open too (`ended`: the lists of an Execute
    /// already closed, and those the recording threads made, execpar.rs, which never set `cb`):
    /// they go with the same submission, which seals `OPEN` (`submit`); a setup flush does not.
    /// Until 2026-12-09 an object let go between two lists of one Execute was stamped with the
    /// next serial, which a setup flush could take and complete first (CONTRACTS.md C11 L1;
    /// the test `c11_l1_an_image_let_go_between_two_lists_outlives_a_setup_flush_before_their_submission`).
    pub(crate) fn hold_serial(&self) -> u64 {
        if self.cb.is_some() || !self.ended.is_empty() { crate::hwrt::HwRt::OPEN } else { self.serial + 1 }
    }

    /// The title's work recorded from here on is submitted later, at a value not known yet
    /// (umem's `reader_open`; sealed by [`Self::reader_seal`] at that submission).
    pub(crate) fn reader_open(&self) {
        if let Some(m) = &self.d.keep {
            m.reader_open();
        }
    }

    /// The lists recorded since the last submission went as `serial`: everything let go while
    /// they were recorded (`hold_serial`'s `OPEN`: RT structures and leases, retired images,
    /// temporary buffers, exact homes, umem's buried memory) goes after it, never after a value
    /// predicted while they were recorded (CONTRACTS.md C11 L1).
    pub(crate) fn seal_submission(&mut self, serial: u64) {
        if let Some(h) = self.hwrt.as_mut() {
            h.seal_open(serial);
        }
        self.retired.iter_mut().filter(|r| r.0 == crate::hwrt::HwRt::OPEN).for_each(|r| r.0 = serial);
        self.inflight_temps.iter_mut().filter(|t| t.0 == crate::hwrt::HwRt::OPEN).for_each(|t| t.0 = serial);
        self.exact.seal_open(serial);
        self.reader_seal(serial);
        // (`XUMA_WRING`: the root views noted from here on are the next submission's.)
        crate::cpuwrites::submitted(serial);
    }

    /// The recorded work went as `serial` (umem's `reader_seal`).
    pub(crate) fn reader_seal(&self, serial: u64) {
        if let Some(m) = &self.d.keep {
            m.reader_seal(serial);
        }
    }

    /// For tests: frees what the timeline is past (the retire queue), as a present does.
    #[doc(hidden)]
    pub fn retire_now(&mut self) {
        self.retire();
    }
}
