#!/usr/bin/env python3
"""Cycles per function from a SOC_PROF dump (tools/soc_sim/main.cpp).

usage: prof_report.py <main.elf> <prof.txt> <board or soc trace> [nodes] [--top N]
  prof.txt     lines "node pc cycles" (one sample)
  trace        @N lines of the same firmware (for the op name of each node)
  nodes        comma list or range a-b of node numbers (default: all)
Prints, per op type (or for the chosen nodes), the functions that take the
cycles, so the fixed cost of small nodes can be located.
"""
import bisect
import collections
import subprocess
import sys


def symbols(elf):
    out = subprocess.run(["riscv64-unknown-elf-nm", "-C", "-n", "--defined-only", elf],
                         capture_output=True, text=True, check=True).stdout
    addrs, names = [], []
    for line in out.splitlines():
        parts = line.split(" ", 2)
        if len(parts) < 3 or parts[1] not in "tTwW":
            continue
        addrs.append(int(parts[0], 16))
        names.append(parts[2])
    return addrs, names


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    top = 25
    if "--top" in sys.argv:
        top = int(sys.argv[sys.argv.index("--top") + 1])
        args = [a for a in args if a != str(top)]
    elf, prof, trace = args[0], args[1], args[2]
    pick = None
    if len(args) > 3:
        pick = set()
        for part in args[3].split(","):
            if "-" in part:
                a, b = part.split("-")
                pick.update(range(int(a), int(b) + 1))
            else:
                pick.add(int(part))
    ops = {}
    for line in open(trace, errors="replace"):
        f = line.replace("\r", "").split()
        if len(f) >= 5 and f[0] == "@N" and f[1] == "s1":
            ops[int(f[2])] = f[3]
    addrs, names = symbols(elf)
    by_op = collections.defaultdict(collections.Counter)
    node_total = collections.Counter()
    for line in open(prof):
        n, pc, c = line.split()
        n, pc, c = int(n), int(pc, 16), int(c)
        if pick is not None and n not in pick:
            continue
        i = bisect.bisect_right(addrs, pc) - 1
        fn = names[i] if i >= 0 else "?"
        if len(fn) > 90:
            fn = fn[:90]
        key = ops.get(n, "?") if pick is None else "picked"
        by_op[key][fn] += c
        node_total[key] += c
    for key in sorted(node_total, key=lambda k: -node_total[k]):
        nodes = sum(1 for n, o in ops.items() if o == key and (pick is None or n in pick))
        print(f"== {key}: {node_total[key]} cycles"
              + (f", {nodes} nodes" if pick is None else ""))
        for fn, c in by_op[key].most_common(top):
            print(f"  {c:9d}  {fn}")


if __name__ == "__main__":
    main()
