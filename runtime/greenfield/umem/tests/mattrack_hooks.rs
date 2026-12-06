//! Material tracker through the production entry points (one test: the switches are read once per
//! process): texpath's hooks, as vkback calls them, feed the tracker; the frame's draws and the
//! summary write the report beside texpath's, with its machine-readable lines.

use umem::mattrack::{self, Bound, Draw, OpKind};
use umem::texpath::{self, Put};

#[test]
fn texpath_hooks_feed_the_tracker_and_the_report_is_written() {
    let dir = std::env::temp_dir().join(format!("xuma-mattrack-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("mattrack.txt");
    // The only test of this binary: set before anything reads them.
    std::env::set_var("XUMA_TEXPATH", "1");
    std::env::set_var("XUMA_MATTRACK", "deep:tex=0x5001");
    std::env::set_var("XUMA_MATTRACK_FILE", &file);
    std::env::set_var("XUMA_TEXPATH_FILE", dir.join("texpath.txt"));
    assert!(texpath::on() && mattrack::on());
    let b = |tex: u64| Bound { pos: 1 << 15, slot: 0x40, tex, alive: true, desc: mattrack::pack_desc(256, 256, 98, 9, 0), shows: mattrack::Slot::Texture };
    let d = |tex: u64| Draw { site: 0xabc, geom: 0xab, pass: 1, shaders: 2, kind: OpKind::Mesh, ordinal: 0, occurrence: 0, bound: vec![b(tex)], geom_gen: 0, geom_addrs: vec![], shader_keys: vec!["deadbeef".into()] };
    // Made, refused twice, drawn empty for two frames, then filled whole (vkback's call order).
    texpath::made(0x5001, false);
    texpath::range(0x5001, 0, 0, false);
    texpath::put(0x5001, Put::Refused);
    texpath::published(0x5001);
    mattrack::frame(1, &[d(0x5001)]);
    texpath::put(0x5001, Put::Refused);
    mattrack::frame(2, &[d(0x5001)]);
    texpath::filled(0x5001, false);
    mattrack::frame(3, &[d(0x5001)]);
    let line = mattrack::summary().expect("on");
    assert!(line.contains("late-texture +1"), "{line}");
    let text = std::fs::read_to_string(&file).unwrap();
    let late: Vec<&str> = text.lines().filter(|l| l.starts_with("anomaly\tlate-texture\t")).collect();
    assert_eq!(late.len(), 1, "{text}");
    let fields: Vec<&str> = late[0].split('\t').collect();
    assert_eq!(fields[6], "0x5001", "{}", late[0]);
    assert!(fields[10].contains("2 refused"), "{}", late[0]);
    assert!(text.lines().any(|l| l.starts_with("tex\t0x5001\twhole\t")), "{text}");
    assert_eq!(text.lines().filter(|l| l.starts_with("deep\t")).count(), 3, "deep: every draw naming the target");
    let _ = std::fs::remove_dir_all(&dir);
}
