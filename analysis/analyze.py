"""BERT-Medium NPU 分析：SW profiling（A）、各步優化差異（B）、roofline（C）。

資料來源：板上 per-node trace（Platform/tools/profiles/*.trace，5 筆樣本）、
模型 .tflite（shape）、NPU RTL 參數（npu_fc.v 檔頭）。輸出到 analysis/out/。

結構：
  1. 硬體常數與模型層結構
  2. 讀 trace 與模型 shape
  3. 工作群組（fusion-aware）：把被延後/合併執行的工作歸回真正的那一段
  4. A：per-op（照 trace 原樣）與 per-group / per-layer 統計
  5. B：25 個優化步驟，每段工作的 cycles 變化
  6. C：roofline，四條上限（MAC、AXI 讀、AXI 寫、requant 一次一個輸出）
  7. 存 CSV 與圖
執行：~/projects/aaml/.venv-analysis/bin/python analysis/analyze.py [trace 檔 輸出資料夾]
      預設是板上 step 24 的 trace、輸出到 analysis/out；給 trace 時可換成模擬產生的 trace（@N 行）。
"""
import csv, re, statistics as st
from collections import defaultdict, Counter
from pathlib import Path
from math import prod
import tflite
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
PROF = ROOT / "Platform/tools/profiles"
MODEL = ROOT / "Platform/sw/models/bert_medium_int8.tflite"

# ---- 1. 硬體常數與模型層結構 -------------------------------------------------
# 來自 npu_fc.v 檔頭：125 條 MAC lane x 每 cycle 4 個權重；AXI 資料寬 32 bit；
# requantize 每 cycle 一個（FC 每列輸出 125 個、逐元素模式每 cycle 一個元素）。
MAC_PER_CYC = 125 * 4
AXI_B_PER_CYC = 4
OUT_PER_CYC = 1
R, H, F, HEADS, DH = 125, 512, 2048, 8, 64
LAYER0, NLAYER, PER_LAYER = 17, 8, 42          # encoder 層從 node 17 開始，每層 42 個 node
TRACE = PROF / "24_80mhz.trace"                  # 執行時可用參數換掉（見 __main__）

# 每層 42 個 node 的位置 j -> 工作群組（見 report.md 的 fusion 說明）
GROUP_OF_J = {}
for j in range(42):
    GROUP_OF_J[j] = ("QK_proj" if j <= 5 else
                     "V_proj" if j in (11, 12, 13) else
                     "Attn_core" if j <= 16 else
                     "AttnOut_FC+Res" if j <= 18 else
                     "LN1" if j <= 28 else
                     "FFN1" if j == 29 else
                     "FFN2+Res" if j <= 31 else "LN2")
GROUPS = ["Embedding+LN", "QK_proj", "Attn_core", "V_proj", "AttnOut_FC+Res",
          "LN1", "FFN1", "FFN2+Res", "LN2", "Head"]


def where(node):
    """node -> (layer, group)；layer -1 = embedding，8 = head。"""
    if node < LAYER0:
        return -1, "Embedding+LN"
    if node >= LAYER0 + NLAYER * PER_LAYER:
        return NLAYER, "Head"
    layer, j = divmod(node - LAYER0, PER_LAYER)
    return layer, GROUP_OF_J[j]


# ---- 2. 讀 trace 與模型 shape -------------------------------------------------
def read_trace(path):
    """回傳 {sample: [cycles per node]} 與 node 的 op 名稱。"""
    cyc, ops = defaultdict(list), {}
    for line in path.read_text().splitlines():
        f = line.split()
        if f[:1] == ["@N"]:
            cyc[f[1]].append(int(f[4]))
            ops[int(f[2])] = f[3]
    return dict(cyc), ops


def read_model():
    m = tflite.Model.GetRootAsModel(MODEL.read_bytes(), 0)
    g = m.Subgraphs(0)
    codes = {v: k for k, v in vars(tflite.BuiltinOperator).items() if isinstance(v, int)}
    def shape(i):
        return [int(d) for d in g.Tensors(i).ShapeAsNumpy()] if i >= 0 and g.Tensors(i).ShapeLength() else []
    nodes = []
    for i in range(g.OperatorsLength()):
        o = g.Operators(i)
        nodes.append(dict(op=codes[m.OperatorCodes(o.OpcodeIndex()).BuiltinCode()],
                          ins=[shape(o.Inputs(k)) for k in range(o.InputsLength())],
                          out=shape(o.Outputs(0))))
    return nodes


def mean_nodes(cyc):
    """每個 node 在 5 筆樣本的平均 cycles。"""
    return [st.mean(v) for v in zip(*cyc.values())]


# ---- 3. 判斷哪些層 attention 是「均勻」的（Q/K 被整段略過）--------------------
def uniform_layers(node_cyc):
    """Q/K 投影 FC（j=0, 3）只花幾百 cycles 的層：attention 均勻，Q/K 沒算。"""
    return [node_cyc[LAYER0 + l * PER_LAYER] < 20000 for l in range(NLAYER)]


# ---- 4. A：per-op 與 per-group / per-layer 統計 ------------------------------
def table_ops(node_cyc, model, total):
    rows = defaultdict(lambda: dict(count=0, cycles=0, shapes=Counter()))
    for i, c in enumerate(node_cyc):
        r = rows[model[i]["op"]]
        r["count"] += 1
        r["cycles"] += c
        r["shapes"][f'{model[i]["ins"][:2]}->{model[i]["out"]}'] += 1
    out = [dict(op=op, count=r["count"], cycles=round(r["cycles"]), share=100 * r["cycles"] / total,
                shapes="; ".join(f"{s} x{n}" for s, n in r["shapes"].most_common(3)))
           for op, r in rows.items()]
    return sorted(out, key=lambda r: -r["cycles"])


def table_groups(node_cyc, uni):
    """群組 x 層 的 cycles；同時分成「均勻層」與「一般層」。"""
    grid = defaultdict(float)
    for i, c in enumerate(node_cyc):
        layer, g = where(i)
        grid[(g, layer)] += c
    return grid


# ---- 6. C：roofline，每段工作的理論下限 --------------------------------------
def floors(group, uniform, rows):
    """回傳 (MAC, 讀 byte, 寫 byte, requant 輸出數)，用來算四條上限。
    rows = 下游真正需要的列數（最後一層 attention 之後只需要 CLS 那一列）。"""
    W = H * H
    if group == "QK_proj":
        return (0, 0, 0, 0) if uniform else (2 * R * W, 2 * W, 2 * R * H, 2 * R * H)
    if group == "V_proj":
        return (R * W, W, R * H, R * H)
    if group == "Attn_core":
        if uniform:   # P 均勻：P.V 只要 V 的行總和（colsum），讀一次 V
            return (0, R * H, 0, 0)
        mac = 2 * HEADS * R * R * DH
        # requant 次數：QK^T 分數 + P.V 輸出；softmax（OP_SMDEG）每 cycle 寫一個 word，折算成 /4
        outs = HEADS * R * R + HEADS * R * DH + HEADS * R * R // 4
        return (mac, 2 * R * H, R * H, outs)
    if group == "AttnOut_FC+Res":
        return (rows * W, W + R * H, rows * H, rows * H)
    if group == "FFN1":
        return (rows * H * F, H * F, 0, rows * F)          # 輸出寫進 X store
    if group == "FFN2+Res":
        return (rows * H * F, H * F + rows * H, rows * H, rows * H)
    if group in ("LN1", "LN2"):                              # SQDIFF + LN tail 兩趟逐元素
        return (0, 2 * rows * H, rows * H, 2 * rows * H)
    return None


def roofline_rows(grid, uni):
    rows = []
    for l in range(NLAYER):
        for g in GROUPS[1:-1]:
            need = 1 if (l == NLAYER - 1 and g not in ("QK_proj", "V_proj", "Attn_core")) else R
            mac, rd, wr, outs = floors(g, uni[l], need)
            lim = dict(mac=mac / MAC_PER_CYC, rd=rd / AXI_B_PER_CYC, wr=wr / AXI_B_PER_CYC, out=outs / OUT_PER_CYC)
            floor_hw = max(lim.values())
            floor_ideal = max(lim["mac"], lim["rd"], lim["wr"])     # 假設 requant 不是瓶頸
            meas = grid[(g, l)]
            rows.append(dict(layer=l, group=g, uniform=uni[l], measured=round(meas),
                             floor_mac=round(lim["mac"]), floor_axi_rd=round(lim["rd"]),
                             floor_axi_wr=round(lim["wr"]), floor_requant=round(lim["out"]),
                             bound=max(lim, key=lim.get) if floor_hw else "-",
                             floor_hw=round(floor_hw), eff_hw=100 * floor_hw / meas if meas else 0,
                             floor_no_requant=round(floor_ideal),
                             eff_no_requant=100 * floor_ideal / meas if meas else 0,
                             mac_per_cyc=mac / meas if meas else 0,
                             axi_rd_util=100 * rd / AXI_B_PER_CYC / meas if meas else 0))
    return rows


# ---- 5. B：25 個優化步驟 ------------------------------------------------------
def history():
    """HISTORY.md 表格 -> {step: (說明, MHz)}。"""
    steps = {}
    for line in (ROOT / "HISTORY.md").read_text().splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|\s*`(\w+)`\s*\|\s*(.+?)\s*\|\s*(\d+) MHz", line)
        if m:
            steps[int(m[1])] = (m[3], int(m[4]))
    return steps


def step_table():
    info = history()
    rows = []
    for p in sorted(PROF.glob("*.trace"), key=lambda p: int(p.name.split("_")[0])):
        step = int(p.name.split("_")[0])
        cyc, _ = read_trace(p)
        node_cyc = mean_nodes(cyc)
        per = defaultdict(float)
        for i, c in enumerate(node_cyc):
            per[where(i)[1]] += c
        tot = sum(node_cyc)
        rows.append(dict(step=step, change=info[step][0], mhz=info[step][1], total=round(tot),
                         ms=tot / info[step][1] / 1e3, **{g: round(per[g]) for g in GROUPS}))
    return rows


# ---- 7. 存 CSV 與圖 -----------------------------------------------------------
def save_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def charts(group_rows, steps, roof):
    # 圖 1：各工作群組佔比（橫條）
    fig, ax = plt.subplots(figsize=(8, 4.2))
    gr = sorted(group_rows, key=lambda r: r["cycles"])
    ax.barh([r["group"] for r in gr], [r["cycles"] / 1e6 for r in gr], color="#2a6f97")
    for k, r in enumerate(gr):
        ax.text(r["cycles"] / 1e6, k, f' {r["share"]:.1f}%', va="center", fontsize=9)
    total = sum(r["cycles"] for r in group_rows)
    ax.set_xlabel(f"M cycles per inference ({TRACE.name})")
    ax.set_title(f"Where the {total / 1e6:.2f} M cycles go (fusion-aware groups)")
    fig.tight_layout(); fig.savefig(OUT / "A_groups.png", dpi=130); plt.close(fig)

    # 圖 2：步驟 8–24 各群組 cycles 堆疊
    sel = [s for s in steps if s["step"] >= 8]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bottom = [0] * len(sel)
    for g in GROUPS:
        v = [s[g] / 1e6 for s in sel]
        ax.bar([str(s["step"]) for s in sel], v, bottom=bottom, label=g)
        bottom = [a + b for a, b in zip(bottom, v)]
    ax.set_xlabel("optimization step (HISTORY.md)"); ax.set_ylabel("M cycles")
    ax.set_title("Cycles per group across steps 8-24")
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(OUT / "B_steps.png", dpi=130); plt.close(fig)

    # 圖 3：roofline（MAC/cycle vs MAC/byte），各群組合計後畫點
    agg = defaultdict(lambda: [0, 0, 0])
    for r in roof:
        mac, rd, _, _ = floors(r["group"], r["uniform"], 1 if (r["layer"] == 7 and r["group"] not in ("QK_proj", "V_proj", "Attn_core")) else R)
        key = r["group"] + (" (uniform)" if r["uniform"] and r["group"] in ("QK_proj", "Attn_core") else "")
        agg[key][0] += mac; agg[key][1] += rd; agg[key][2] += r["measured"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    xs = [2 ** k for k in range(-2, 11)]
    ax.plot(xs, [min(MAC_PER_CYC, AXI_B_PER_CYC * x) for x in xs], "k-", label="MAC 500 / AXI 4 B per cycle")
    for k, (mac, rd, cyc) in sorted(agg.items()):
        if mac and rd:   # 圖例標示：群組名稱與佔 MAC 峰值的 %
            ax.scatter(mac / rd, mac / cyc, label=f"{k}: {100 * mac / cyc / MAC_PER_CYC:.0f}% of MAC peak")
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xlim(2 ** 5, 2 ** 9); ax.set_ylim(2 ** 4, 2 ** 9.3)
    ax.set_xlabel("operational intensity (MAC / byte read)"); ax.set_ylabel("achieved MAC / cycle")
    ax.set_title("Roofline of the matrix work"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "C_roofline.png", dpi=130); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = read_model()
    cyc, ops = read_trace(TRACE)
    assert [model[i]["op"] for i in range(len(model))] == [ops[i] for i in range(len(model))]
    node_cyc = mean_nodes(cyc)
    total = sum(node_cyc)
    uni = uniform_layers(node_cyc)

    # A
    op_rows = table_ops(node_cyc, model, total)
    grid = table_groups(node_cyc, uni)
    group_rows = [dict(group=g, cycles=round(sum(v for (gg, _), v in grid.items() if gg == g)),
                       share=100 * sum(v for (gg, _), v in grid.items() if gg == g) / total) for g in GROUPS]
    layer_rows = [dict(layer=l, uniform=uni[l] if 0 <= l < NLAYER else "", **{g: round(grid[(g, l)]) for g in GROUPS},
                       total=round(sum(grid[(g, l)] for g in GROUPS))) for l in range(-1, NLAYER + 1)]
    per_sample = {s: sum(v) for s, v in cyc.items()}
    # B、C
    steps = step_table()
    roof = roofline_rows(grid, uni)

    for name, rows in [("A_ops.csv", op_rows), ("A_groups.csv", group_rows), ("A_layers.csv", layer_rows),
                       ("B_steps.csv", steps), ("C_roofline.csv", roof)]:
        save_csv(name, rows)
    charts(group_rows, steps, roof)
    print("total cycles/sample", round(total), "per sample", per_sample, "uniform layers", uni)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:        # 換 trace 與輸出資料夾（例如新 RTL 的模擬）
        TRACE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    main()
