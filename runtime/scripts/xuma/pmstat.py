"""pmstat.py CSV...: frametime and GPU busy percentiles of PresentMon captures."""
import csv, sys, statistics
def pct(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]
for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    def col(n):
        out = []
        for r in rows:
            try: out.append(float(r[n]))
            except (ValueError, KeyError): pass
        return out
    ft, gb = col('MsBetweenPresents'), col('MsGPUBusy')
    print(f"{path.split(chr(92))[-2] if chr(92) in path else path}: {len(ft)} frames, {1000/statistics.mean(ft):.1f} fps avg | frametime ms median {pct(ft,50):.1f} P95 {pct(ft,95):.1f} P99 {pct(ft,99):.1f} | GPU busy ms median {pct(gb,50):.1f} P95 {pct(gb,95):.1f} P99 {pct(gb,99):.1f}")
