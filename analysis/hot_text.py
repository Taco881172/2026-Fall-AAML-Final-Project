"""產生 linker 用的「熱函式」排列（sw/runtime/hot_text.ld）：推論時執行到的函式放在 .text 最前面、連在一起。

原因：I-cache 32 KB、2-way（512 sets × 32 B）。推論執行到的程式碼約 51 KB、每層 encoder 約 30–37 KB，
但散在 480 KB 的 .text 裡，有些 set 有 8 條 line 搶 2 個位置，每層都把上一層的程式碼擠掉。
排在一起之後，一段連續 N KB 的程式碼在每個 set 最多佔 ceil(N / 16 KB) 條，衝突少很多。

結構：
  1. 讀 SoC 模擬的 PC profile（SOC_PROF：node、pc、cycles），只用 encoder 第 1 層以後的 node
  2. PC -> 函式（nm，不 demangle，名稱就是 -ffunction-sections 的 section 名稱）
  3. 依「第一次在哪個 node 用到」排序（同一個 node 內照位址），寫成 *(.text.<name>) 清單
用法：python analysis/hot_text.py <main.elf> <prof.txt> > Platform/sw/runtime/hot_text.ld
排列只影響程式碼位置、不影響結果；清單裡的名稱在新編譯中不存在時，linker 直接略過。
"""
import bisect, subprocess, sys


# ---- 1、2. PC profile -> 函式 ---------------------------------------------------
def functions(elf):
    """排序好的 (起點, 結束, 名稱)，只取 .text 裡的函式符號。"""
    out = subprocess.run(["riscv64-unknown-elf-nm", "-n", "-S", "--defined-only", elf],
                         capture_output=True, text=True).stdout
    funcs = []
    for line in out.splitlines():
        p = line.split()
        if len(p) == 4 and p[2] in "tTwW":
            start, size = int(p[0], 16), int(p[1], 16)
            funcs.append((start, start + size, p[3]))
    return funcs


def main(elf, prof):
    funcs = functions(elf)
    starts = [f[0] for f in funcs]
    first = {}          # 函式名稱 -> 第一次用到的 (node, 位址)
    for line in open(prof):
        node, pc, _ = line.split()
        node, pc = int(node), int(pc, 16)
        k = bisect.bisect_right(starts, pc) - 1
        if k < 0 or pc >= funcs[k][1]:
            continue
        name = funcs[k][2]
        first[name] = min(first.get(name, (node, pc)), (node, funcs[k][0]))

    # ---- 3. 依第一次用到的順序輸出 ------------------------------------------------
    order = sorted(first, key=first.get)
    size = sum(f[1] - f[0] for f in funcs if f[2] in first)
    print(f"/* hot_text.ld：analysis/hot_text.py 產生，推論時執行到的 {len(order)} 個函式（{size / 1024:.1f} KB），")
    print("   依第一次用到的順序排在 .text 最前面，讓 I-cache 少衝突。只影響位置，不影響結果。 */")
    for name in order:
        print(f"*(.text.{name})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
