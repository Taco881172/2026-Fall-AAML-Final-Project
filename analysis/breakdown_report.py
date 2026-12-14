"""D：把 SoC 模擬的 per-node cycle 分類（sim/breakdown.h）整理成每個工作群組的時間拆分。

結構：
  1. 讀模擬 CSV（取暖機後的樣本 1）與板上 trace
  2. 校正：每個群組 模擬 cycles / 板上 cycles
  3. 每個群組：CPU 執行、cache miss、NPU 傳輸 / 等 DDR / 自己算不完 / 計算 / 控制、coherence 的佔比
  4. 存 out/D_breakdown.csv 與 out/D_breakdown.png
用法：python analysis/breakdown_report.py <breakdown_latXX.csv> [輸出資料夾]
      「模擬/板上」一律對照板上 step 24 的 trace（80 MHz 版）。
"""
import csv, sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analyze
from analyze import where, read_trace, mean_nodes, GROUPS, PROF

KINDS = ["cpu_exec", "cpu_mem", "npu_ctrl", "coherence", "npu_xfer", "npu_backpr", "npu_ddr_wait", "npu_compute"]
LABEL = {"cpu_exec": "CPU executing", "cpu_mem": "CPU waiting cache miss", "npu_ctrl": "NPU cmd, engine idle",
         "coherence": "D-cache coherence", "npu_xfer": "NPU AXI beat", "npu_backpr": "NPU busy, AXI data waiting",
         "npu_ddr_wait": "NPU waiting DDR latency", "npu_compute": "NPU compute, no AXI"}


def main(path, out=analyze.OUT):
    # ---- 1. 模擬（樣本 1）與板上 trace ----
    rows = [r for r in csv.DictReader(open(path)) if r["sample"] == "1"]
    assert len(rows) == 358, f"expected 358 nodes of sample 1, got {len(rows)}"
    for i, r in enumerate(rows):   # 樣本 1 的 node 編號在模擬裡差 1（換樣本時多數到一次），照順序重編
        r["node"] = str(i)
    board = mean_nodes(read_trace(PROF / "24_80mhz.trace")[0])

    # ---- 2、3. 依群組加總 ----
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        g = where(int(r["node"]))[1]
        for k in KINDS + ["total", "rbeats", "wbeats"]:
            agg[g][k] += int(r[k])
        agg[g]["board"] += board[int(r["node"])]
    agg["ALL"] = defaultdict(float, {k: sum(agg[g][k] for g in GROUPS) for k in KINDS + ["total", "rbeats", "wbeats", "board"]})

    table = []
    for g in GROUPS + ["ALL"]:
        a = agg[g]
        table.append(dict(group=g, sim_cycles=round(a["total"]), board_cycles=round(a["board"]),
                          sim_over_board=a["total"] / a["board"],
                          **{k + "_pct": 100 * a[k] / a["total"] for k in KINDS},
                          axi_read_util_pct=100 * a["rbeats"] / a["total"],
                          axi_write_util_pct=100 * a["wbeats"] / a["total"]))

    # ---- 4. 輸出 ----
    with (out / "D_breakdown.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader(); w.writerows(table)
    for t in table:
        print(f'{t["group"]:15s} sim/board {t["sim_over_board"]:.3f} ' +
              " ".join(f'{k[:9]} {t[k + "_pct"]:5.1f}' for k in KINDS) +
              f' | AXI rd {t["axi_read_util_pct"]:.0f}% wr {t["axi_write_util_pct"]:.0f}%')

    fig, ax = plt.subplots(figsize=(12, 5))
    left = [0.0] * len(table)
    for k in KINDS:
        v = [agg[t["group"]][k] / 1e6 for t in table[:-1]]
        ax.barh([t["group"] for t in table[:-1]], v, left=left[:-1], label=LABEL[k])
        left = [a + b for a, b in zip(left, v)] + [0]
    ax.invert_yaxis(); ax.set_xlabel("M cycles (SoC simulation, sample 1)")
    ax.set_title("Where each group spends its cycles: CPU / memory / NPU")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1)); fig.tight_layout()   # 圖例放圖外，不蓋住長條
    fig.savefig(out / "D_breakdown.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], *[Path(p) for p in sys.argv[2:3]])
