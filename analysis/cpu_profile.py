"""CPU 開銷拆解：SoC 模擬的 PC profile（SOC_PROF，每個 node 每個 PC 的 cycles）-> 函式 / 工作群組。

結構：
  1. 反組譯韌體：PC -> 指令 opcode，PC -> 函式名稱
  2. 落在 NPU 自訂指令（custom-0..3）上的 cycles = CPU 停著等 NPU，其餘 = CPU 自己的時間
  3. CPU 時間依函式、依工作群組統計，印出前幾名
用法：python analysis/cpu_profile.py <main.elf> <prof.txt>
"""
import bisect, subprocess, sys
from collections import defaultdict
from analyze import where

CUSTOM = {0x0B, 0x2B, 0x5B, 0x7B}      # RISC-V custom-0..3 opcode（NPU 指令）


def disasm(elf):
    """回傳 {pc: opcode} 與排序好的 (函式起點, 名稱)。"""
    out = subprocess.run(["riscv64-unknown-elf-objdump", "-d", elf], capture_output=True, text=True).stdout
    op = {}
    for line in out.splitlines():
        p = line.split("\t")
        if len(p) >= 2 and p[0].strip().endswith(":"):
            try:
                op[int(p[0].strip()[:-1], 16)] = int(p[1].split()[0], 16) & 0x7F
            except ValueError:
                pass
    syms = subprocess.run(["riscv64-unknown-elf-nm", "-C", "-n", "--defined-only", elf], capture_output=True, text=True).stdout
    funcs = sorted((int(s.split(" ", 2)[0], 16), s.split(" ", 2)[2]) for s in syms.splitlines()
                   if len(s.split(" ", 2)) == 3 and s.split(" ", 2)[1] in "tTwW")
    return op, funcs


def main(elf, prof):
    op, funcs = disasm(elf)
    starts = [a for a, _ in funcs]
    rows = [l.split() for l in open(prof)]
    ids = sorted({int(n) for n, _, _ in rows})
    # 模擬裡 PC 偶爾會重新進入 BeginEvent（pipeline 重送），多切出一個假 node。
    # 跟板上 trace 比對，找出第一個對不上的編號，把它併進下一個 node。
    if len(ids) == 359:
        from analyze import read_trace, mean_nodes, PROF
        board = mean_nodes(read_trace(PROF / "24_80mhz.trace")[0])
        tot = defaultdict(int)
        for n, _, c in rows:
            tot[int(n)] += int(c)
        extra = next(i for i in range(358) if not 0.5 < tot[ids[i]] / board[i] < 2)
        ids = ids[:extra] + ids[extra + 1:]
        renum = {n: i for i, n in enumerate(ids)}
        renum[extra] = renum[extra + 1]
    else:
        renum = {n: i for i, n in enumerate(ids)}
    assert len(ids) == 358, len(ids)

    # ---- 2、3. CPU / 等 NPU，依函式與群組統計 ----
    npu_wait, cpu = 0, 0
    by_func, by_group = defaultdict(int), defaultdict(int)
    for n, pc, c in rows:
        pc, c = int(pc, 16), int(c)
        if op.get(pc) in CUSTOM:
            npu_wait += c
            continue
        cpu += c
        k = bisect.bisect_right(starts, pc) - 1
        name = funcs[k][1] if k >= 0 else "?"
        by_func[name[:70]] += c
        by_group[where(renum[int(n)])[1]] += c

    total = cpu + npu_wait
    print(f"sample 1: total {total / 1e6:.2f} M, CPU {cpu / 1e6:.2f} M ({100 * cpu / total:.1f}%), "
          f"waiting on NPU instructions {npu_wait / 1e6:.2f} M")
    print("-- CPU cycles by group --")
    for g, c in sorted(by_group.items(), key=lambda x: -x[1]):
        print(f"  {c / 1e3:7.0f}k  {g}")
    print("-- CPU cycles by function (top 25) --")
    for f, c in sorted(by_func.items(), key=lambda x: -x[1])[:25]:
        print(f"  {c / 1e3:7.0f}k  {100 * c / cpu:4.1f}%  {f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
