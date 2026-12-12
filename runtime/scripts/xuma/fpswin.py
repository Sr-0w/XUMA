"""Frame times per window and per stretch, from a run's latency trace (VKB_LAT, lat.txt).

usage: python fpswin.py <lat.txt> [--window S] [--after LABEL]
       python fpswin.py --selftest

Reads the render core's frame records (`<ns> frec <present> ... tframeus=.. rframeus=.. draws=..
fillkb=.. |`) and the stretch marks (`<ns> frmark <present> <label>`, from the control channel's
`mark` command: run.sh XUMA_MARKS). A frame's time is the title's (tframeus, the PE side's note),
else the render core's present to present (rframeus).

Prints, per window of S seconds (default 10): frames, median fps, P95 and P99 frame times (ms),
the time spent in frames of 100 ms or more, the window's draws and fill MiB per frame (a loading
stretch: many fill bytes, few draws), and the marks that fall in it. Then one line per stretch
between marks, and with --after LABEL the stretch from that mark to the end (e.g. the gameplay
after the boat).
"""
import sys


def parse(lines):
    """Frames (t seconds since the first, frame ms, draws, fill KiB) and marks (t, label)."""
    frames, marks, t0 = [], [], None
    for line in lines:
        sp = line.split(' ', 2)
        if len(sp) < 3:
            continue
        try:
            ns = int(sp[0])
        except ValueError:
            continue
        if sp[1] == 'frec':
            kv = dict(x.split('=', 1) for x in sp[2].split('|')[0].split() if '=' in x)
            us = int(kv.get('tframeus') or 0) or int(kv.get('rframeus') or 0)
            if us <= 0:
                continue
            t0 = ns if t0 is None else t0
            frames.append(((ns - t0) / 1e9, us / 1000, int(kv.get('draws', 0)), int(kv.get('fillkb', 0))))
        elif sp[1] == 'frmark':
            parts = sp[2].split(' ', 1)
            marks.append((ns, parts[1].strip() if len(parts) > 1 else '?'))
    t0 = t0 or 0
    return frames, [((ns - t0) / 1e9, label) for ns, label in marks]


def stats(frames):
    """(frames, seconds, median fps, P95 ms, P99 ms, seconds in frames >= 100 ms)."""
    ms = sorted(f[1] for f in frames)
    n = len(ms)
    if n == 0:
        return None
    p = lambda q: ms[min(n - 1, int(q * n))]
    return n, sum(ms) / 1000, 1000 / p(0.5), p(0.95), p(0.99), sum(x for x in ms if x >= 100) / 1000


def line(name, frames):
    s = stats(frames)
    if s is None:
        return f"{name}: no frames"
    n, secs, med, p95, p99, slow = s
    draws = sum(f[2] for f in frames) / n
    fill = sum(f[3] for f in frames) / n / 1024
    return f"{name}: {n} frames in {secs:.1f} s, median {med:.1f} fps, P95 {p95:.0f} ms, P99 {p99:.0f} ms, >=100ms {slow:.1f} s | draws/frame {draws:.0f}, fill {fill:.1f} MiB/frame"


def report(frames, marks, window=10.0, after=None):
    out = []
    end = frames[-1][0] if frames else 0
    w = 0.0
    while w <= end:
        inside = [f for f in frames if w <= f[0] < w + window]
        here = [l for t, l in marks if w <= t < w + window]
        out.append(line(f"{w:6.0f}-{w + window:<6.0f}s", inside) + (f" | marks: {', '.join(here)}" if here else ""))
        w += window
    bounds = [(0.0, 'start')] + sorted(marks) + [(end + 1, 'end')]
    for (a, la), (b, _) in zip(bounds, bounds[1:]):
        out.append(line(f"stretch {la} ({a:.0f}-{min(b, end):.0f} s)", [f for f in frames if a <= f[0] < b]))
    if after is not None:
        at = next((t for t, l in marks if l == after), None)
        out.append(line(f"after {after}", [f for f in frames if at is not None and f[0] >= at]) if at is not None else f"after {after}: no such mark")
    return out


def selftest():
    s = 1_000_000_000
    lines = [f"{s} frec 1 busy=1 tframeus=33000 rframeus=33000 draws=100 fillkb=0 |"]
    lines += [f"{s + k * 33_000_000} frec {k + 1} busy=1 rframeus=33000 draws=900 fillkb=1024 |" for k in range(1, 300)]
    lines += [f"{s + 5 * s} frmark 150 boat"]
    lines += [f"{s + 10 * s + k * 200_000_000} frec {400 + k} tframeus=200000 draws=10 fillkb=65536 |" for k in range(10)]
    frames, marks = parse(lines)
    assert len(frames) == 310 and marks == [(5.0, 'boat')], (len(frames), marks)
    st = stats(frames[:300])
    assert abs(st[2] - 1000 / 33) < 0.1 and st[3] == 33, st
    out = report(frames, marks, 10.0, 'boat')
    assert out[0].startswith("     0-10    s: 300 frames") and "marks: boat" in out[0], out[0]
    assert out[1].startswith("    10-20    s: 10 frames") and "P95 200 ms" in out[1], out[1]
    assert out[-1].startswith("after boat: 158 frames"), out[-1]
    print("selftest ok")


def main():
    a = sys.argv[1:]
    if a == ['--selftest']:
        return selftest()
    if not a:
        sys.exit(__doc__)
    window = float(a[a.index('--window') + 1]) if '--window' in a else 10.0
    after = a[a.index('--after') + 1] if '--after' in a else None
    frames, marks = parse(open(a[0], errors='ignore'))
    for l in report(frames, marks, window, after):
        print(l)


if __name__ == '__main__':
    main()
