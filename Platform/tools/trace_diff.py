#!/usr/bin/env python3
"""Compare per-node traces ("@N" lines printed by OpTracer).

  trace_diff.py REF.log NEW.log     first mismatching node per sample
  trace_diff.py --top 15 RUN.log    most expensive nodes / op shapes in one log

A log can be a raw UART capture: carriage returns and ANSI escapes are ignored.
"""
import re
import sys
from collections import defaultdict

LINE = re.compile(r"@N (\S+) (\d+) (\S+) (\d+) ([0-9a-f]{8}|-{8}|~{8}) (\d+)")
# Nodes the graph plan did not (fully) compute; their output is not compared.
DEAD = "--------"     # skipped: nothing reads the output
PARTIAL = "~~~~~~~~"  # only the leading rows are read, only those were computed


def load(path):
    """{label: {node: (op, cycles, checksum, bytes)}}"""
    runs = defaultdict(dict)
    with open(path, errors="replace") as f:
        for line in f:
            m = LINE.search(line)
            if m:
                label, node, op, cycles, crc, nbytes = m.groups()
                runs[label][int(node)] = (op, int(cycles), crc, int(nbytes))
    return runs


def top(path, count):
    runs = load(path)
    if not runs:
        sys.exit("no @N lines in " + path)
    for label, nodes in runs.items():
        total = sum(v[1] for v in nodes.values()) or 1
        shapes = defaultdict(lambda: [0, 0])
        for op, cycles, _, nbytes in nodes.values():
            shapes[(op, nbytes)][0] += cycles
            shapes[(op, nbytes)][1] += 1
        print("== %s: %d nodes, %d cycles ==" % (label, len(nodes), total))
        print("%-20s %9s %5s %15s %7s %12s" % ("op", "out_bytes", "count", "cycles", "share", "cyc/byte"))
        ranked = sorted(shapes.items(), key=lambda kv: -kv[1][0])[:count]
        for (op, nbytes), (cycles, n) in ranked:
            per = cycles / (n * nbytes) if nbytes else 0.0
            print("%-20s %9d %5d %15d %6.2f%% %12.1f" % (op, nbytes, n, cycles, 100.0 * cycles / total, per))


def diff(ref_path, new_path):
    ref, new = load(ref_path), load(new_path)
    common = [k for k in ref if k in new]
    if not common:
        sys.exit("no sample label in common (ref: %s, new: %s)" % (sorted(ref), sorted(new)))
    bad = 0
    for label in common:
        a, b = ref[label], new[label]
        first = None
        mismatches = 0
        skipped = 0
        partial = 0
        for node in sorted(a):
            if node not in b:
                continue
            if DEAD in (a[node][2], b[node][2]):
                skipped += 1
                continue
            if PARTIAL in (a[node][2], b[node][2]):
                partial += 1
                continue
            if (a[node][0], a[node][2], a[node][3]) != (b[node][0], b[node][2], b[node][3]):
                mismatches += 1
                if first is None:
                    first = node
        checked = len([n for n in a if n in b]) - skipped - partial
        if first is None:
            note = ", %d skipped as dead" % skipped if skipped else ""
            note += ", %d partial" % partial if partial else ""
            print("%s: OK, %d nodes identical%s" % (label, checked, note))
        else:
            bad += 1
            print("%s: MISMATCH, %d of %d nodes differ; first is node %d" % (label, mismatches, checked, first))
            print("   ref: %s checksum=%s bytes=%d" % (a[first][0], a[first][2], a[first][3]))
            print("   new: %s checksum=%s bytes=%d" % (b[first][0], b[first][2], b[first][3]))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "--top":
        top(args[2], int(args[1]))
    elif len(args) == 2:
        diff(args[0], args[1])
    else:
        sys.exit(__doc__)
