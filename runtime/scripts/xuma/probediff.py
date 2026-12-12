#!/usr/bin/env python3
"""The first divergence between two pixel histories of the same title frame.

`probediff.py REFERENCE TEST [--point K] [--tol T]`

REFERENCE: the reference renderer's history (vkback `<shot>.probe.txt`, pixprobe.rs).
TEST: xuma-render's (`XUMA_DEBUG_DIR/probe-<present>.txt`, render/src/probe.rs).

Both list, op by op, the squares around the request's points that an op changed, and name
each op's pipeline by its shaders (`pipe <id> [stage:hash, ...]`). Pipeline ids differ between
the renderers; shader hashes do not, so ops are matched by their shaders and by the target
they write (size and format). For each point, the writes are walked in order; the first write
of the reference that the test lacks, or writes with another value (beyond the tolerance), is
the first divergence. Its op, shaders and values on both sides are printed, then the next few
writes for context.
"""
import re
import sys

OP = re.compile(r"^op (\d+) (\S+).*? pipe (0x[0-9a-f]+) \| p(\d+) img (\S+) (\d+)x(\d+) (\S+) at (\d+),(\d+) (\d+)x(\d+) (.*)$")
PIPE = re.compile(r"^pipe (0x[0-9a-f]+) (.*)$")
VEC = re.compile(r"(c|min|max)=\[([^\]]*)\]")


def load(path):
    pipes, writes = {}, []
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        m = PIPE.match(line)
        if m:
            pipes[m.group(1)] = tuple(sorted(re.findall(r'"(\w+:[0-9a-f?]+)"', m.group(2))))
            continue
        m = OP.match(line)
        if not m:
            continue
        vals = {k: [float(x) for x in v.split()] for k, v in VEC.findall(m.group(13))}
        writes.append({
            "op": int(m.group(1)), "pipe": m.group(3), "point": int(m.group(4)),
            "target": (int(m.group(6)), int(m.group(7)), m.group(8)),
            "vals": vals, "line": line,
        })
    for w in writes:
        w["shaders"] = pipes.get(w["pipe"], ())
    return writes


def close(a, b, tol):
    if set(a) != set(b):
        return False
    for k in a:
        if len(a[k]) != len(b[k]) or any(abs(x - y) > tol for x, y in zip(a[k], b[k])):
            return False
    return True


def key(w):
    # sRGB and UNORM views of one target are the same bytes: the format family is compared.
    # Sizes may differ (each renderer's own frame-sized images): shaders and format family match.
    return (w["shaders"], w["target"][2].replace("_SRGB", "_UNORM"))


def main():
    args = sys.argv[1:]
    point = None
    tol = 0.02
    if "--point" in args:
        i = args.index("--point")
        point = int(args[i + 1])
        del args[i:i + 2]
    if "--tol" in args:
        i = args.index("--tol")
        tol = float(args[i + 1])
        del args[i:i + 2]
    if len(args) != 2:
        print(__doc__)
        sys.exit(2)
    ref, test = load(args[0]), load(args[1])
    points = sorted({w["point"] for w in ref} | {w["point"] for w in test})
    for p in points if point is None else [point]:
        r = [w for w in ref if w["point"] == p]
        t = [w for w in test if w["point"] == p]
        print(f"== point {p}: reference {len(r)} writes, test {len(t)} writes")
        j = 0
        found = False
        for w in r:
            # The test's next write of the same shaders and target, from where the walk is.
            k = next((k for k in range(j, len(t)) if key(t[k]) == key(w)), None)
            if k is None:
                print("FIRST DIVERGENCE: the reference writes here, the test never does (with these shaders and target)")
                print("  ref : " + w["line"])
                print("        shaders " + ", ".join(w["shaders"]))
                if j < len(t):
                    print("  test next write: " + t[j]["line"])
                found = True
                break
            if not close(w["vals"], t[k]["vals"], tol):
                print("FIRST DIVERGENCE: same op, other values")
                print("  ref : " + w["line"])
                print("  test: " + t[k]["line"])
                print("        shaders " + ", ".join(w["shaders"]))
                skipped = t[j:k]
                if skipped:
                    print(f"  ({len(skipped)} test writes before it have no reference counterpart; first: {skipped[0]['line']})")
                found = True
                break
            j = k + 1
        if not found:
            print("no divergence: every reference write has its equal in the test, in order")
            if j < len(t):
                print(f"  ({len(t) - j} test writes after; first: {t[j]['line']})")


if __name__ == "__main__":
    main()
