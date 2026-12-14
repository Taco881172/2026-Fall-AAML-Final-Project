"""優化潛力估算：用 SoC 模擬的 per-node 狀態 cycles（sim/breakdown.h），估計 NPU 改動能省多少。

結構：
  1. 讀模擬 CSV（樣本 1），node 歸到工作群組
  2. 逐元素加寬 k 倍：S_EW 的時間變成 max(EW/k, 讀 beat, 寫 beat)（AXI 仍是 1 beat/cycle 的上限）
  3. 寫回重疊：FC 的 S_YWRITE 是在權重串流之後才做，若完全重疊可省下它
  4. NPU 每個指令的固定階段（BIAS、XLOAD、WFIN、DONE、YTOX）合計，供參考
用法：python analysis/estimate.py <breakdown_latXX.csv> [...]
"""
import csv, sys
from collections import defaultdict
from analyze import where, GROUPS


def estimate(path):
    rows = [r for r in csv.DictReader(open(path)) if r["sample"] == "1"]
    assert len(rows) == 358
    total = sum(int(r["total"]) for r in rows)
    ew_save = {2: defaultdict(float), 4: defaultdict(float)}
    yw_save, fixed = defaultdict(float), defaultdict(float)

    for i, r in enumerate(rows):          # 樣本 1 的 node 照順序編號（見 breakdown_report.py）
        g = where(i)[1]
        v = {k: int(r[k]) for k in r if k not in ("sample", "node")}
        # ---- 2. 逐元素加寬 ----
        e = v["st_ew"]
        if e:
            for k in (2, 4):
                ew_save[k][g] += e - max(e / k, v["rbeats"], v["wbeats"])
        # ---- 3. 寫回重疊（只算 FC 模式：有權重串流的 node）----
        if v["st_wstream"]:
            yw_save[g] += v["st_ywrite"]
        # ---- 4. 固定階段 ----
        fixed[g] += v["st_bias"] + v["st_xload"] + v["st_wfin"] + v["st_done"] + v["st_ytox"]

    print(f"== {path}  total {total / 1e6:.2f} M")
    for name, d in [("EW x2", ew_save[2]), ("EW x4", ew_save[4]), ("YWRITE overlap", yw_save), ("fixed NPU phases", fixed)]:
        s = sum(d.values())
        top = ", ".join(f"{g} {d[g] / 1e3:.0f}k" for g in sorted(d, key=d.get, reverse=True)[:4] if d[g] > 0)
        print(f"  {name:17s} {s / 1e6:5.2f} M ({100 * s / total:4.1f}%)  {top}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        estimate(p)
