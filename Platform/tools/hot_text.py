"""hot_text.py：依一次推論的 PC profile，決定熱函式在 I-cache 裡的位置，產生 sw/runtime/hot_text.ld。

I-cache（icache_plus.v）是 2-way、每 way 1024 組 x 32 B：位址 bit 14..5 決定組。
推論執行到的程式約 1650 行（51 KB）放得下 2048 個位置，但照原本的連結順序，
有 200 多組分到 3～5 行，每次推論都互相踢掉（I-cache miss 約 0.3 M cycles）。
這裡把每個熱函式擺到「讓已滿 2 行的組增加最少」的位置；連結腳本用
`. += ((目標 - .) & 0x7FFF)` 對齊到目標組，所以前面的函式大小不同（例如模擬版多了
OpTracer）也不會錯位，只會多留一點空白。

結構：
  1. 讀 ELF：每個函式的起點、大小；profile：執行過的 PC -> 每個函式執行到的行（相對起點）
  2. 找每個熱函式在哪個 .o / 程式庫成員的哪個 section（連結腳本要寫明）
  3. 貪婪擺放：執行行數多的先放，每個函式試 1024 個起點，取超出 2 way 最少、空白最少的
  4. 輸出 hot_text.ld，並印出擺放前後的「超出 2 way 的行數」
用法：python3 tools/hot_text.py <main.elf> <prof.txt> <build/sw/obj> > sw/runtime/hot_text.ld
      （ELF / profile 用 SOC_PROF 跑出來的那一版，見 HISTORY.md）
"""
import bisect, collections, glob, os, subprocess, sys

WAYS, SETS, LINE = 2, 1024, 32
TOOL = "riscv64-unknown-elf-"
LIBS = ["libc.a", "libm.a", "libstdc++.a", "libgcc.a"]


def run(*args):
    return subprocess.run(list(args), capture_output=True, text=True, check=True).stdout


# ---- 1. 函式與執行過的行 -------------------------------------------------------
def hot_functions(elf, prof):
    funcs = []                                       # (起點, 大小, mangled 名稱)
    for l in run(TOOL + "nm", "-S", "-n", "--defined-only", elf).splitlines():
        p = l.split()
        if len(p) == 4 and p[2] in "tTwW" and int(p[1], 16) > 0:
            funcs.append((int(p[0], 16), int(p[1], 16), p[3]))
    starts = [f[0] for f in funcs]
    used = collections.defaultdict(set)              # 函式編號 -> 執行過的位元組位移
    for l in open(prof):
        pc = int(l.split()[1], 16)
        i = bisect.bisect_right(starts, pc) - 1
        if i >= 0 and pc < funcs[i][0] + funcs[i][1]:
            used[i].add(pc - funcs[i][0])
    return funcs, used


def set_histogram(lines):
    per_set = collections.Counter(x % SETS for x in lines)
    return sum(max(0, v - WAYS) for v in per_set.values())


# ---- 2. 每個熱函式的輸入 section -------------------------------------------------
def section_index(obj_dir):
    """section 名稱 -> 定義它的 .o 路徑（obj_dir 之下）。"""
    where = collections.defaultdict(list)
    for o in glob.glob(os.path.join(obj_dir, "**", "*.o"), recursive=True):
        for l in run(TOOL + "readelf", "-SW", o).splitlines():
            p = l.split()
            for w in p:
                if w.startswith(".text."):
                    where[w].append(os.path.relpath(o, obj_dir))
                    break
    return where


def library_member(name):
    """沒有自己 section 的程式庫函式（libc 的 memcpy 等）：回傳 'libc.a:lib_a-memcpy.o'。"""
    for lib in LIBS:
        path = run(TOOL + "g++", "-march=rv32im", "-mabi=ilp32", "-print-file-name=" + lib).strip()
        if not os.path.isfile(path):
            continue
        for l in run(TOOL + "nm", "-A", "--defined-only", path).splitlines():
            p = l.split()
            if len(p) == 3 and p[1] in "TW" and p[2] == name:
                return lib + ":" + p[0].split(":")[1]
    return None


def input_pattern(elf, func, where):
    """連結腳本裡選到這個函式的 input section 寫法；找不到回傳 None。"""
    start, _, name = func
    sec = ".text." + name
    objs = where.get(sec, [])
    if len(objs) == 1:
        return "*/obj/%s(%s)" % (objs[0], sec)
    if len(objs) > 1:
        # 同名的 local 函式（例如很多 kernel 都有 anonymous namespace 的 Eval）：
        # 用除錯資訊的原始檔名挑出是哪一個 .o；都是 inline / template 的共用副本就不用挑
        src = os.path.splitext(os.path.basename(run(TOOL + "addr2line", "-e", elf, hex(start)).split(":")[0]))[0]
        pick = [o for o in objs if os.path.splitext(os.path.basename(o))[0] == src]
        return "*/obj/%s(%s)" % (pick[0], sec) if len(pick) == 1 else "*(%s)" % sec
    member = library_member(name)
    return "*%s(.text .text.*)" % member if member else None


# ---- 3. 貪婪擺放 -------------------------------------------------------------
def place(items):
    """items: [(行的相對編號 list, 大小, 其他資料)]，依序回傳 (起點位元組, 其他資料)。"""
    occ = [0] * SETS
    cur, out = 0, []
    for rel, size, data in items:
        base = (cur + LINE - 1) // LINE              # 目前位置（行）
        best = None
        for d in range(SETS):                        # 起點往後挪 d 行
            over = sum(occ[(base + d + r) % SETS] >= WAYS for r in rel)
            if best is None or (over, d) < best[:2]:
                best = (over, d)
            if over == 0:
                break
        start = (base + best[1]) * LINE
        for r in rel:
            occ[(start // LINE + r) % SETS] += 1
        out.append((start, data))
        cur = start + size
    return out


def main(elf, prof, obj_dir):
    funcs, used = hot_functions(elf, prof)
    before = {(funcs[i][0] + off) // LINE for i, offs in used.items() for off in offs}
    where = section_index(obj_dir)
    items, skipped, after = [], [], set()
    for i, offs in used.items():
        pat = input_pattern(elf, funcs[i], where)
        rel = sorted({off // LINE for off in offs})  # 擺放時起點對齊 32 B，所以第 off//32 行
        if pat is None:
            skipped.append(funcs[i][2])
            continue
        items.append((rel, funcs[i][1], (pat, funcs[i][2])))
    items.sort(key=lambda it: -len(it[0]))
    placed = placed_lines = 0
    print("/* hot_text.ld：tools/hot_text.py 產生，勿手改。熱函式在 I-cache 裡的位置（見該腳本）。 */")
    for start, (pat, name) in sorted(place(items), key=lambda p: p[0]):
        rel = next(it[0] for it in items if it[2][0] == pat)
        after.update(start // LINE + r for r in rel)
        print(". += ((0x%04X - .) & 0x7FFF);" % (start % (SETS * LINE)))
        print(pat)
        placed += 1
    sys.stderr.write("functions placed %d, not placeable %d %s\n" % (placed, len(skipped), skipped[:8]))
    sys.stderr.write("lines beyond %d ways: before %d (of %d lines), after %d (placed lines only)\n"
                     % (WAYS, set_histogram(before), len(before), set_histogram(after)))


if __name__ == "__main__":
    main(*sys.argv[1:4])
