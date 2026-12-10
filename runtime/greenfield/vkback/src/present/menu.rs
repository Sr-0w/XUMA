//! Rasterization for the F10 / View+Menu configuration overlay and corner Mini-HUD.
//!
//! Renders into a caller-owned `Vec<u32>` scratch buffer (premultiplied RGBA8) so hot frames when
//! closed do zero work and zero allocations, and open/Mini-HUD frames reuse the same buffer.

use super::overlay::{draw_text, fill_rect, premul, scale, stroke_rect};
use crate::config_overlay::{MenuSnapshot, MiniHudMode, Tab, VISIBLE_ROWS};

/// Telemetry snapshot displayed in the corner Mini-HUD.
#[derive(Clone, Copy, Default)]
pub struct HudStats {
    pub fps: f32,
    pub frame_ms: f32,
    pub vram_used_mb: u64,
    pub vram_budget_mb: u64,
}

/// The run's kind on one short line under the frame rate (read once): `STRICT` under
/// `VKB_STRICT`, else `XUMA_RUN_KIND` (DISCOVERY, PERF TEST...), then `XUMA_SERIES` ("3/4": the run's
/// place in a series); with `XUMA_AB`, the A/B's few
/// words (what is tested, and WITH or WITHOUT the change). None when nothing says what the run is.
fn run_tag() -> Option<&'static str> {
    static T: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    T.get_or_init(|| std::env::var("XUMA_RUN_TAG").ok().map(|t| t.trim().chars().take(24).collect::<String>()).filter(|t| !t.is_empty())).as_deref()
}

fn run_label() -> Option<&'static str> {
    static L: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let some = |v: Result<String, std::env::VarError>| v.ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let strict = some(std::env::var("VKB_STRICT")).is_some_and(|v| v != "0");
        let kind = if strict { Some("STRICT".to_string()) } else { some(std::env::var("XUMA_RUN_KIND")).map(|k| k.to_uppercase()) };
        // The arm (a last word WITH or WITHOUT) right after "A/B", where the cut never reaches it.
        let ab = some(std::env::var("XUMA_AB")).map(|a| match a.rsplit_once(' ') {
            Some((what, arm)) if arm.eq_ignore_ascii_case("with") || arm.eq_ignore_ascii_case("without") => {
                format!("A/B {}: {}", arm.to_uppercase(), what.trim())
            }
            _ => format!("A/B {a}"),
        });
        // Its place in a series ("3/4"), after the kind.
        let kind = match (kind, some(std::env::var("XUMA_SERIES"))) {
            (Some(k), Some(n)) => Some(format!("{k} {n}")),
            (None, Some(n)) => Some(format!("RUN {n}")),
            (k, None) => k,
        };
        let mut l = match (kind, ab) {
            (Some(k), Some(a)) => format!("{k} | {a}"),
            (Some(k), None) => k,
            (None, Some(a)) => a,
            (None, None) => return None,
        };
        // Short: it shares the corner with the frame rate.
        if l.chars().count() > 64 {
            l = l.chars().take(63).collect::<String>() + "~";
        }
        Some(l)
    })
    .as_deref()
}

/// Renders the corner Mini-HUD into `px` (cleared and resized as needed), returning
/// `(x, y, width, height)` in window coordinates, or `None` if `Off` or window too small.
pub fn render_mini_hud(
    mode: MiniHudMode,
    stats: HudStats,
    ew: u32,
    eh: u32,
    px: &mut Vec<u32>,
) -> Option<(u32, u32, u32, u32)> {
    if mode == MiniHudMode::Off {
        return None;
    }
    let s = scale(eh);
    let pad = 4 * s;
    let line_h = 9 * s;
    let lines: Vec<String> = match mode {
        MiniHudMode::Off => return None,
        MiniHudMode::Compact => vec![format!(
            "{:.1} FPS  {:.1}ms  VRAM {:.1}/{:.1}G",
            stats.fps,
            stats.frame_ms,
            stats.vram_used_mb as f32 / 1024.0,
            stats.vram_budget_mb as f32 / 1024.0,
        )],
        MiniHudMode::Detailed => vec![
            format!("FPS: {:.1} ({:.2} ms)", stats.fps, stats.frame_ms),
            format!(
                "VRAM: {} / {} MiB",
                stats.vram_used_mb, stats.vram_budget_mb
            ),
            format!(
                "Mode: {}  Sharpen: {:.1}",
                crate::config_overlay::present_mode().label(),
                crate::config_overlay::sharpen(),
            ),
        ],
    };
    let mut lines = lines;
    if let Some(l) = run_label() {
        lines.push(l.to_string());
    }
    // The run's tag (run.sh: `XUMA_RUN_TAG`, "vk395"), on a line of its own.
    if let Some(t) = run_tag() {
        lines.push(t.to_string());
    }
    let max_chars = lines.iter().map(|l| l.chars().count()).max().unwrap_or(1) as u32;
    let pw = max_chars * 6 * s + 2 * pad;
    let ph = (lines.len() as u32) * line_h + 2 * pad;
    let margin = eh / 40;
    if pw + margin > ew || ph + margin > eh {
        return None;
    }
    px.clear();
    px.resize((pw * ph) as usize, premul(14, 16, 22, 195));
    stroke_rect(px, pw, ph, 0, 0, pw, ph, s, premul(90, 140, 210, 210));
    let text_col = premul(235, 240, 250, 245);
    for (i, line) in lines.iter().enumerate() {
        draw_text(px, pw, ph, pad, pad + i as u32 * line_h, s, line, text_col);
    }
    Some((margin, margin, pw, ph))
}

/// Renders the 3-tab configuration overlay into `px` (reusing allocation), returning
/// `(x, y, width, height)` centered in `(ew, eh)`.
pub fn render_menu(
    snap: &MenuSnapshot,
    ew: u32,
    eh: u32,
    px: &mut Vec<u32>,
) -> Option<(u32, u32, u32, u32)> {
    if !snap.open {
        return None;
    }
    let s = scale(eh);
    let cols = 64u32;
    let pw = (cols * 6 * s + 16 * s).min(ew.saturating_sub(8));
    let header_h = 26 * s;
    let tab_h = 14 * s;
    let row_h = 11 * s;
    let visible = snap.rows.len().min(VISIBLE_ROWS).max(1);
    let footer_h = 22 * s;
    let ph = (header_h + tab_h + visible as u32 * row_h + footer_h + 8 * s).min(eh.saturating_sub(8));
    if pw < 120 || ph < 80 {
        return None;
    }

    let bg = premul(15, 18, 25, 225);
    let border = premul(95, 155, 235, 235);
    let header_bg = premul(24, 30, 44, 240);
    let tab_active = premul(52, 92, 152, 240);
    let tab_idle = premul(26, 32, 46, 220);
    let sel_bg = premul(46, 82, 136, 230);
    let fg = premul(236, 242, 250, 250);
    let dim = premul(165, 178, 198, 220);
    let accent = premul(130, 210, 255, 250);
    let restart_col = premul(245, 185, 85, 245);

    px.clear();
    px.resize((pw * ph) as usize, bg);

    fill_rect(px, pw, ph, 0, 0, pw, header_h, header_bg);
    draw_text(
        px,
        pw,
        ph,
        8 * s,
        6 * s,
        s,
        "BOXON QUALITY & GRAPHICS OVERLAY",
        accent,
    );
    draw_text(
        px,
        pw,
        ph,
        8 * s,
        16 * s,
        s,
        "F10 / View+Menu: Close   LB/RB/Tab: Switch Tab",
        dim,
    );

    // Tabs bar
    let tab_y = header_h + 2 * s;
    let tab_w = (pw - 16 * s) / 3;
    for (idx, tab) in [Tab::Renderer, Tab::Display, Tab::ExternalConfig].iter().enumerate() {
        let tx = 8 * s + idx as u32 * tab_w;
        let bg_c = if *tab == snap.tab { tab_active } else { tab_idle };
        fill_rect(px, pw, ph, tx, tab_y, tab_w.saturating_sub(2 * s), tab_h, bg_c);
        draw_text(
            px,
            pw,
            ph,
            tx + 4 * s,
            tab_y + 3 * s,
            s,
            tab.title(),
            if *tab == snap.tab { fg } else { dim },
        );
    }

    // Visible rows
    let list_y = tab_y + tab_h + 4 * s;
    let end = (snap.scroll + VISIBLE_ROWS).min(snap.rows.len());
    for (vis_idx, row_idx) in (snap.scroll..end).enumerate() {
        let row = &snap.rows[row_idx];
        let ry = list_y + vis_idx as u32 * row_h;
        let is_sel = row_idx == snap.selected;
        if is_sel {
            fill_rect(px, pw, ph, 6 * s, ry, pw - 12 * s, row_h - s, sel_bg);
        }
        let prefix = if is_sel { "> " } else { "  " };
        let label = format!("{prefix}{}", row.label);
        draw_text(px, pw, ph, 8 * s, ry + 2 * s, s, &label, if is_sel { fg } else { dim });

        let val_str = if row.restart_required {
            format!("< {} > [Restart]", row.value)
        } else {
            format!("< {} >", row.value)
        };
        let val_w = val_str.chars().count() as u32 * 6 * s;
        let vx = pw.saturating_sub(val_w + 10 * s);
        let vcol = if row.restart_required { restart_col } else { accent };
        draw_text(px, pw, ph, vx, ry + 2 * s, s, &val_str, vcol);
    }

    // Footer / status
    let fy = ph.saturating_sub(footer_h);
    fill_rect(px, pw, ph, 0, fy, pw, footer_h, header_bg);
    let scroll_hint = if snap.rows.len() > VISIBLE_ROWS {
        format!(
            "Row {}/{}  Up/Down:Nav  Left/Right:Adjust  A/Enter:Apply",
            snap.selected + 1,
            snap.rows.len()
        )
    } else {
        "Up/Down:Nav  Left/Right:Adjust  A/Enter:Apply  B/Esc:Close".to_owned()
    };
    draw_text(px, pw, ph, 8 * s, fy + 3 * s, s, &scroll_hint, dim);
    if let Some(status) = &snap.status {
        draw_text(px, pw, ph, 8 * s, fy + 12 * s, s, status, restart_col);
    }

    stroke_rect(px, pw, ph, 0, 0, pw, ph, s, border);
    let x = (ew - pw) / 2;
    let y = (eh - ph) / 2;
    Some((x, y, pw, ph))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config_overlay::{MenuRow, Tab};

    #[test]
    fn renders_menu_and_mini_hud_without_overflow() {
        let snap = MenuSnapshot {
            open: true,
            tab: Tab::Renderer,
            selected: 0,
            scroll: 0,
            rows: vec![
                MenuRow { label: "Present Mode".into(), value: "Immediate".into(), restart_required: false },
                MenuRow { label: "Output Res".into(), value: "1920x1080".into(), restart_required: true },
            ],
            status: Some("No external config schema loaded".into()),
            epoch: 1,
        };
        let mut px = Vec::new();
        let rect = render_menu(&snap, 1920, 1080, &mut px).unwrap();
        assert_eq!(px.len(), (rect.2 * rect.3) as usize);
        assert!(rect.0 + rect.2 <= 1920);
        assert!(rect.1 + rect.3 <= 1080);

        let hud = render_mini_hud(
            MiniHudMode::Detailed,
            HudStats { fps: 60.0, frame_ms: 16.7, vram_used_mb: 4096, vram_budget_mb: 16384 },
            1920,
            1080,
            &mut px,
        )
        .unwrap();
        assert_eq!(px.len(), (hud.2 * hud.3) as usize);
        assert!(render_mini_hud(MiniHudMode::Off, HudStats::default(), 1920, 1080, &mut px).is_none());
    }
}
