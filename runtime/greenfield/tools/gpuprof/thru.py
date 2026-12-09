#!/usr/bin/env python3
"""thru.py ERR_LOG TR_SQLITE [ISA_DIR] [FRAME]: the compute programs of one gpuprof frame by the threads they run.

For each program: its GPU time, dispatches, threads (direct dispatches: the `gpuprof op` line's groups and group
size; indirect ones: the `gpuprof indirect` line's clamped groups times the program's group size, read from the
translation database TR_SQLITE, opened immutable), the time per dispatch and per million threads, and, where
ISA_DIR holds the program's host code (`vk-xlcost --isa`), the share of the card's peak the dispatch would need if
every compiled instruction ran once per thread. Then the frame's dispatch time by threads per dispatch.

Reading (docs/xuma/xlaudit.md): a dispatch of a few thousand threads puts at most one wave on each SIMD, so its
time is one wave's latency (its executed instructions, its memory waits, its spills), not the card's throughput;
a dispatch of millions of threads near the peak is bound by its instruction count. TOP=<n> rows (default 45).
PEAK is the RX 7800 XT's: 3,840 lanes at about 2.4 GHz."""
import collections, glob, json, os, re, sqlite3, sys

HINT = re.compile(r'^(s_nop|v_nop|s_waitcnt|s_delay_alu|s_clause|s_inst_prefetch|s_code_end|s_set_inst_prefetch|s_sendmsg_rtn|s_endpgm)')
PEAK = 3840 * 2.4e9 / 1e6  # lane instructions a microsecond


def instructions(path):
    n = 0
    for l in open(path):
        m = re.match(r'^\t([a-z_0-9]+)', l)
        if m and not HINT.match(m.group(1)):
            n += 1
    return n


def frames_of(log):
    frames, cur = [], None
    for l in open(log, errors='replace'):
        i = l.find('gpuprof')
        if i < 0:
            continue
        l = l[i:].rstrip()
        if l.startswith('gpuprof: ') and 'marks' in l:
            cur = {'ops': [], 'pipe': {}, 'ind': {}}
            frames.append(cur)
        elif cur is None:
            continue
        elif l.startswith('gpuprof op '):
            p = l.split()
            if p[3] == 'dispatch':
                cur['ops'].append((p[6], float(p[7]), [int(x) for x in p[8:14]] if len(p) >= 14 else None))
        elif l.startswith('gpuprof indirect 0x'):
            m = re.match(r'gpuprof indirect (0x[0-9a-f]+) kind 2: (\d+) ops, size sum (\d+)', l)
            if m:
                cur['ind'][m.group(1)] = (int(m.group(2)), int(m.group(3)))
        elif l.startswith('gpuprof pipe '):
            p = l.split()
            if len(p) > 3 and p[3].startswith('compute:'):
                cur['pipe'][p[2]] = p[3][8:]
    return frames


def main():
    log, tr = sys.argv[1], sys.argv[2]
    isa = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].isdigit() else None
    want = int(sys.argv[-1]) if sys.argv[-1].isdigit() else -1
    code = {os.path.basename(f)[:-2]: f for f in glob.glob(isa + '/*.s')} if isa else {}
    db = sqlite3.connect('file:' + tr.replace(os.sep, '/') + '?immutable=1', uri=True)

    def group_size(h):
        r = db.execute('select meta from shaders where hash=? limit 1', (h,)).fetchone()
        t = json.loads(r[0]).get('threads') if r else None
        return t[0] * t[1] * t[2] if t else 0

    frames = frames_of(log)
    f = frames[want]
    agg = collections.defaultdict(lambda: [0.0, 0, 0])  # us, dispatches, threads
    for pipe, us, d in f['ops']:
        h = f['pipe'].get(pipe)
        if not h:
            continue
        a = agg[h]
        a[0] += us
        a[1] += 1
        if d:
            a[2] += d[0] * d[1] * d[2] * d[3] * d[4] * d[5]
    for pipe, (_, groups) in f['ind'].items():
        h = f['pipe'].get(pipe)
        if h in agg and agg[h][2] == 0:
            agg[h][2] = groups * group_size(h)
    print('frames %d; this one: %.1f ms in %d programs' % (len(frames), sum(a[0] for a in agg.values()) / 1e3, len(agg)))
    print('program    ms  dispatches  threads  us/dispatch  us/1M threads  instructions  of peak')
    for h, a in sorted(agg.items(), key=lambda x: -x[1][0])[:int(os.environ.get('TOP', '45'))]:
        n = instructions(code[h]) if h in code else None
        per = '%10.1f' % (a[0] / (a[2] / 1e6)) if a[2] else '         -'
        pk = '%4.0f %%' % (a[2] * n / a[0] / PEAK * 100) if n and a[2] else '     -'
        print('%s %6.2f %4d %10d %8.0f %s %7s %s' % (h[:8], a[0] / 1e3, a[1], a[2], a[0] / a[1], per, n or '-', pk))
    cl = collections.OrderedDict((k, [0.0, 0, 0]) for k in ('up to 4,096', '4,097 to 65,536', '65,537 to 1M', 'over 1M', 'no size'))
    for a in agg.values():
        per = a[2] / a[1] if a[2] else None
        k = 'no size' if per is None else 'up to 4,096' if per <= 4096 else '4,097 to 65,536' if per <= 65536 else '65,537 to 1M' if per <= 1e6 else 'over 1M'
        cl[k][0] += a[0]
        cl[k][1] += 1
        cl[k][2] += a[1]
    print('threads a dispatch: time, programs, dispatches')
    for k, v in cl.items():
        print('  %-16s %6.1f ms %4d %5d' % (k, v[0] / 1e3, v[1], v[2]))


main()
