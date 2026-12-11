//! The report's line of the completeness review (docs/xuma/render-review.md): what its fixes
//! count, on a line of its own (`xuma-render review:`) so that the main report line is not edited
//! for each of them.

use super::Renderer;

impl Renderer {
    /// A line (with its leading newline) of the review's counters and first examples.
    pub(super) fn review_line(&self) -> String {
        format!(
            "\nxuma-render review: first image error: {} | views over written textures {:?} first mismatch: {:?} first not made: {:?}",
            self.first_image_error.as_deref().unwrap_or("none"),
            self.aliases.stats,
            self.aliases.first_mismatch,
            self.aliases.first_not_made,
        )
    }
}
