"""E：從 post_route_timing_summary.rpt 抓出 CPU/NPU 時脈（clk_out2，80 MHz）最差的 setup path。

結構：
  1. 切出 clk_out2 -> clk_out2 那一節的 Max Delay Paths
  2. 每條 path：slack、起點、終點、logic levels、logic / route 延遲
  3. 印表並存 analysis/out/E_paths.csv
"""
import csv, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RPT = ROOT / "Platform/build/reports/post_route_timing_summary.rpt"
CLK = "clk_out2_MMIO_clk_wiz_0_1"


def short(cell):
    """只留下有意義的階層：去掉 MMIO_i/ 前綴與最後的 pin。"""
    cell = cell.replace("MMIO_i/", "").rsplit("/", 1)[0]
    return re.sub(r"/inst/", "/", cell)


def main():
    text = RPT.read_text(errors="replace")
    # ---- 1. clk_out2 自己到自己的那一節 ----
    start = text.index(f"From Clock:  {CLK}\n  To Clock:  {CLK}")
    end = text.index("From Clock:", start + 10)
    sec = text[start:end]
    sec = sec[sec.index("Max Delay Paths"):sec.index("Min Delay Paths")]

    # ---- 2. 每條 path ----
    rows = []
    for blk in sec.split("Slack (")[1:]:
        g = lambda p: re.search(p, blk)
        rows.append(dict(
            slack_ns=float(g(r"^\w+\)\s*:\s+(-?[\d.]+)ns")[1]),     # "MET) :   0.134ns"
            source=short(g(r"Source:\s+(\S+)")[1]),
            dest=short(g(r"Destination:\s+(\S+)")[1]),
            levels=int(g(r"Logic Levels:\s+(\d+)")[1]),
            delay_ns=float(g(r"Data Path Delay:\s+([\d.]+)ns")[1]),
            logic_ns=float(g(r"\(logic ([\d.]+)ns")[1]),
            route_ns=float(g(r"route ([\d.]+)ns")[1]),
            skew_ns=float(g(r"Clock Path Skew:\s+(-?[\d.]+)ns")[1])))

    # ---- 3. 輸出 ----
    out = ROOT / "analysis/out"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "E_paths.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f'{r["slack_ns"]:6.3f} lv{r["levels"]:2d} {r["delay_ns"]:6.3f} (logic {r["logic_ns"]:.2f} route {r["route_ns"]:.2f}) '
              f'{r["source"]}  ->  {r["dest"]}')


def module(pin):
    """pin 名稱 -> 粗略模組：NPU 的 u_fc 子區塊、CPU 的 Backend 子模組等。"""
    p = pin.replace("MMIO_i/", "").replace("/inst/", "/").split("/")
    if p[0].startswith("NPU"):
        sub = p[2] if len(p) > 2 else ""
        return "NPU/" + ("lane MAC" if sub.startswith("pair") else "X store" if sub.startswith("lane") else sub.split("_reg")[0])
    if p[0].startswith("CPU"):
        return "CPU/" + "/".join(x.split("_reg")[0] for x in p[1:3])
    return p[0]


def histogram():
    """E_paths_all.csv（timing_paths.tcl 產生）：每個終點最差的一條，依模組統計 85 / 90 MHz 會失敗幾條。"""
    from collections import Counter
    rows = list(csv.DictReader((ROOT / "analysis/out/E_paths_all.csv").open()))
    need = {"85 MHz": 12.5 - 1000 / 85, "90 MHz": 12.5 - 1000 / 90}   # 需要的 slack（ns）
    print(f"endpoints with slack < 1.6 ns: {len(rows)}")
    for name, s in need.items():
        fail = [r for r in rows if float(r["slack"]) < s]
        mods = Counter(module(r["end"]) for r in fail)
        print(f"{name}: need slack >= {s:.3f} ns, failing endpoints {len(fail)}")
        for m, n in mods.most_common(8):
            worst = min(float(r["slack"]) for r in fail if module(r["end"]) == m)
            print(f"    {n:5d}  worst {worst:.3f}  {m}")


if __name__ == "__main__":
    main()
    if (ROOT / "analysis/out/E_paths_all.csv").exists():
        histogram()
