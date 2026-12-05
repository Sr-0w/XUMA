"""vmatch.py OUT RUN_A [RUN_B] (runs in $XUMA_RUNS_DIR, console video $XUMA_CONSOLE_VIDEO): console | A | B rows aligned on visual landmarks.

1. First approximation: time since world entry (as vcompare.py).
2. Then each screenshot of run A is matched to the console video frame that looks most like it (same
   camera shot) within +-90 s of that estimate (the runtime's cinematics may run late), by normalized
   correlation of small grayscale thumbnails (letterbox and subtitles cropped). Run B's row shows B's
   screenshot whose own best console match is nearest to A's (the same shot in B), if any is close.
One row per A screenshot inside the video's span: console frame (its time), A, B; each cell captioned
with its match score so a poor match is visible.
"""
import datetime, os, re, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

S = os.environ["XUMA_RUNS_DIR"]
VIDEO = os.environ["XUMA_CONSOLE_VIDEO"]  # the console reference capture (starts right after loading)
FRAMES = os.path.join(S, "vm_video")
ansi = re.compile(r"\x1b\[[0-9;]*m")
W, H = 64, 36
MIN_SCORE = 0.85


def entry(run):
    start = os.stat(os.path.join(S, run, "commit.txt")).st_ctime
    for line in open(os.path.join(S, run, "err.log"), encoding="utf-8", errors="replace"):
        line = ansi.sub("", line)
        m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+)Z", line)
        d = re.search(r"boxon_gpu::host: .* (\d+) draws/frame", line)
        if m and d and int(d.group(1)) >= 1000:
            return datetime.datetime.fromisoformat(m.group(1)).replace(tzinfo=datetime.timezone.utc).timestamp() - start
    return None


def thumb(img):
    w, h = img.size
    # The picture without letterbox bars and subtitles (middle band), grayscale, small.
    img = img.crop((int(w * 0.05), int(h * 0.15), int(w * 0.95), int(h * 0.80))).convert("RGB").resize((W, H))
    a = np.asarray(img, dtype=np.float32)
    a = (a - a.mean(axis=(0, 1))).ravel()
    n = np.linalg.norm(a)
    return a / n if n > 0 else a


def video_thumbs():
    os.makedirs(FRAMES, exist_ok=True)
    if not os.listdir(FRAMES):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", VIDEO, "-vf", "fps=2,scale=320:180", os.path.join(FRAMES, "f%04d.png")], check=True)
    files = sorted(os.listdir(FRAMES))
    return [(i / 2.0, os.path.join(FRAMES, f), thumb(Image.open(os.path.join(FRAMES, f)))) for i, f in enumerate(files)]


def shots(run):
    d = os.path.join(S, run)
    return sorted((int(f[1:-4]), os.path.join(d, f)) for f in os.listdir(d) if re.fullmatch(r"s\d+\.png", f))


def best(t_est, th, vt, span=90):
    cands = [(float(np.dot(th, v)), t, p) for t, p, v in vt if abs(t - t_est) <= span]
    return max(cands) if cands else (None, None, None)


def cell(path, text, w=480, h=270):
    im = Image.open(path).convert("RGB")
    W0, H0 = im.size
    im = im.crop((int(W0 * 0.015), int(H0 * 0.02), int(W0 * 0.985), int(H0 * 0.95))).resize((w, h))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, w, 18), fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 0))
    return im


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    vt = video_thumbs()
    span_end = vt[-1][0]
    t0 = {r: entry(r) for r in runs}
    matches = {}
    for r in runs:
        lst = []
        for s, p in shots(r):
            if t0[r] is None:
                continue
            t_est = s - t0[r]
            if t_est < -15 or t_est > span_end + 60:
                continue
            sc, tv, pv = best(t_est, thumb(Image.open(p)), vt)
            if sc is not None:
                lst.append((s, p, t_est, sc, tv, pv))
        matches[r] = lst
    rows = []
    a = runs[0]
    for s, p, t_est, sc, tv, pv in matches[a]:
        cells = [cell(pv, f"console t={tv:.0f}s"), cell(p, f"{a} s{s} (+{t_est:.0f}s) match {sc:.2f}")]
        for r in runs[1:]:
            near = min(matches[r], key=lambda m: abs(m[4] - tv), default=None)
            if near and abs(near[4] - tv) <= 10 and near[3] >= MIN_SCORE:
                cells.append(cell(near[1], f"{r} s{near[0]} (+{near[2]:.0f}s) console t={near[4]:.0f}s match {near[3]:.2f}"))
            else:
                blank = Image.new("RGB", (480, 270), (40, 0, 0))
                ImageDraw.Draw(blank).text((8, 8), f"{r}: no screenshot of this shot", fill=(255, 255, 255))
                cells.append(blank)
        row = Image.new("RGB", (480 * len(cells), 270))
        for i, c in enumerate(cells):
            row.paste(c, (480 * i, 0))
        rows.append(row)
    if not rows:
        print("no rows")
        return
    sheet = Image.new("RGB", (rows[0].width, 270 * len(rows)))
    for i, r in enumerate(rows):
        sheet.paste(r, (0, 270 * i))
    sheet.save(out)
    print("entry:", {k: round(v or -1) for k, v in t0.items()}, "rows:", len(rows), "->", out)
    for r in runs:
        print(r, "shot -> console t (score):", [(m[0], round(m[4]), round(m[3], 2)) for m in matches[r]])


main()
