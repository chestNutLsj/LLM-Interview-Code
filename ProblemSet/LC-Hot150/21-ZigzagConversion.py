"""
题号: LeetCode 6. Z 字形变换 (Zigzag Conversion)
链接: https://leetcode.cn/problems/zigzag-conversion/description/
难度: 中等 | 来源: LC Hot 150

题目描述
--------
将一个给定字符串 s 根据给定的行数 numRows, 以从上往下、从左到右进行 Z 字形排列。
之后从左往右逐行读取, 产生出一个新的字符串。
例: s = "PAYPALISHIRING", numRows = 3 时排列为

    P   A   H   N
    A P L S I I G
    Y   I   R

逐行读取 -> "PAHNAPLSIIGYIR"。
numRows = 4 时:

    P     I    N
    A   L S  I G
    Y A   H R
    P     I

逐行读取 -> "PINALSIGYAHRPI"。

约束
----
- 1 <= s.length <= 1000
- s 由英文字母、',' 和 '.' 组成
- 1 <= numRows <= 1000

★★ 核心洞察: 所有 numRows 都是【同一个三角波】, 只是周期不同 ★★
-------------------------------------------------------------
"每个 numRows 差别都很大" 是个错觉。真正的规律是:

    字符下标 i 所在的行, 只取决于 i 对【周期】取模的结果:

        cycle = 2 * numRows - 2          (一个完整的"下 + 上"往返)
        t     = i % cycle
        row   = t            若 t < numRows     (下降段)
                cycle - t    否则               (上升段)

把 "i % cycle -> 所在行" 列出来, 就一目了然(全是同一个三角波):

    numRows=2, cycle=2   行: 0 1
    numRows=3, cycle=4   行: 0 1 2 1
    numRows=4, cycle=6   行: 0 1 2 3 2 1
    numRows=5, cycle=8   行: 0 1 2 3 4 3 2 1
    numRows=6, cycle=10  行: 0 1 2 3 4 5 4 3 2 1

**没有"不同情况", 只有"不同幅度"。** 规律完全统一:
    先 0,1,2,...,numRows-1 递增, 再 numRows-2,...,1 递减, 然后循环。

把公式反过来用(已知行 r, 求它有哪些下标), 就得到逐行提取的写法:
    对每个完整周期 k:
        i1 = k * cycle + r                  (下降段的位置, 所有行都有)
        i2 = k * cycle + (cycle - r)        (上升段的位置, 只有中间行有)
    注意 r = 0 和 r = numRows-1 时 i2 与 i1 重合(会重复), 要跳过。

两种写法对比
------------
| 写法                  | 时间 | 额外空间 | 说明                            |
|-----------------------|------|----------|---------------------------------|
| 1 模拟(方向标志)      | O(n) | O(n)     | 5 行, 最不容易写错, 面试首选    |
| 2 逐行按周期提取      | O(n) | O(n)     | 直接体现上面的规律, 思维更高级  |
| 3 建二维网格再按行读  | O(n) | O(n*m)   | 仅作参照/可视化                 |

★ 边界坑: numRows == 1 时 cycle = 0, 取模会除零 ★
--------------------------------------------------
    2 * 1 - 2 = 0      ->   i % 0  ->  ZeroDivisionError: division by zero
所以周期写法开头必须特判 numRows == 1(或 numRows >= len(s))直接返回 s。
模拟写法只需要跳出方向判断, 不受影响 —— 这是它更稳的原因之一。

另一个边界: numRows >= len(s) 时, 排列就是一条竖线, 答案就是 s 本身。

易错点
------
1. ★ numRows == 1 必须特判 ★ 否则 cycle = 0 除零(Python 会抛异常, C++ 是未定义行为)。

2. ★ numRows >= len(s) 直接返回 s ★ 否则周期写法虽然也能跑, 但会做无用循环。

3. ★ 周期写法里 i2 的跳过条件 ★ 只有 0 < r < numRows-1 才存在"上升段"位置;
   首行和末行每个周期只有 1 个字符, 若不加判断会重复。

4. 模拟写法的方向翻转时机: 到达 r == 0 或 r == numRows-1 时才翻转,
   而且要在"写入当前字符之后、移动之前"处理, 顺序别搞反。

复杂度: 两种写法都是时间 O(n)(每个字符处理常数次);
        空间 O(n)(都需要 n 大小的输出, 加 numRows 个行容器)。
"""


def _row_of(i: int, numRows: int) -> int:
    """核心公式: 下标 i 落在第几行(三角波)。仅 numRows >= 2 时有效。"""
    cycle = 2 * numRows - 2
    t = i % cycle
    return t if t < numRows else cycle - t


def convert(s: str, numRows: int) -> str:
    """主解: 模拟(方向标志)。O(n) / O(n)。5 行代码, 面试首选。

    维护当前行 r 和方向 step, 每写一个字符就沿 Z 字轨迹移动一步。
    """
    if numRows == 1 or numRows >= len(s):
        return s

    rows: list[str] = [""] * numRows
    r, step = 0, 1
    for ch in s:
        rows[r] += ch
        if r == 0:
            step = 1                 # 到达顶端 -> 转为向下
        elif r == numRows - 1:
            step = -1                # 到达底端 -> 转为向上
        r += step
    return "".join(rows)


def convert_by_cycle(s: str, numRows: int) -> str:
    """写法 2: 用周期公式逐行提取, 不做模拟。O(n) / O(n)。

    对每行 r, 在每个周期内取 k*cycle + r 和 k*cycle + (cycle - r) 两个位置。
    """
    n = len(s)
    if numRows == 1 or numRows >= n:
        return s                        # 注意: numRows==1 时 cycle=0, 必须先特判

    cycle = 2 * numRows - 2
    out: list[str] = []
    for r in range(numRows):
        for k in range(0, n, cycle):
            i1 = k + r                  # 下降段位置(所有行都有)
            if i1 < n:
                out.append(s[i1])
            if 0 < r < numRows - 1:     # 只有中间行才有上升段位置
                i2 = k + cycle - r
                if i2 < n:
                    out.append(s[i2])
    return "".join(out)


def convert_by_grid(s: str, numRows: int) -> str:
    """参照实现: 真的建出二维网格, 再按行读。O(n*numRows) 空间。仅用于对照/可视化。"""
    n = len(s)
    if numRows == 1 or numRows >= n:
        return s

    grid: list[list[str]] = [[""] * n for _ in range(numRows)]
    r, c, step = 0, 0, 1
    for ch in s:
        grid[r][c] = ch
        if r == 0:
            step = 1
        elif r == numRows - 1:
            step = -1
        if step == 1:
            r += 1                  # 向下: 行 +1, 列不变
        else:
            r -= 1                  # 向上: 行 -1, 列 +1
            c += 1
        if r == 0:
            c += 1                  # 回到顶端时换列
    return "".join(ch for row in grid for ch in row if ch)


def convert_by_grid_broken(s: str, numRows: int) -> str:
    """反面教材: 漏掉 numRows == 1 的特判(用于说明除零坑)。

    这里故意不特判, 对 numRows == 1 会抛 ZeroDivisionError。
    """
    cycle = 2 * numRows - 2
    out: list[str] = []
    for r in range(numRows):
        for k in range(0, len(s), cycle):       # cycle == 0 -> ValueError
            i1 = k + r
            if i1 < len(s):
                out.append(s[i1])
    return "".join(out)


def zigzag_grid(s: str, numRows: int) -> list[list[str]]:
    """辅助: 返回 Z 字形网格, 用于可视化(非题解)。"""
    n = len(s)
    grid: list[list[str]] = [[" "] * max(n, 1) for _ in range(numRows)]
    if numRows == 1 or numRows >= n:
        for i, ch in enumerate(s):
            grid[0][i] = ch
        return grid

    r, c, step = 0, 0, 1
    for ch in s:
        grid[r][c] = ch
        if r == 0:
            step = 1
        elif r == numRows - 1:
            step = -1
        if step == 1:
            r += 1
        else:
            r -= 1
            c += 1
        if r == 0:
            c += 1
    # 去掉全空列
    keep = [j for j in range(max(n, 1)) if any(grid[i][j] != " " for i in range(numRows))]
    return [[grid[i][j] for j in keep] for i in range(numRows)]


if __name__ == "__main__":
    # (输入, numRows, 期望输出)
    tests = [
        ("PAYPALISHIRING", 3, "PAHNAPLSIIGYIR"),   # 官方示例 1
        ("PAYPALISHIRING", 4, "PINALSIGYAHRPI"),   # 官方示例 2
        ("A", 1, "A"),                             # 官方示例 3
        ("AB", 1, "AB"),                           # numRows=1
        ("ABC", 1, "ABC"),
        ("AB", 5, "AB"),                           # numRows >= n
        ("ABCD", 2, "ACBD"),                       # cycle=2
        ("ABCDE", 3, "AEBDC"),
        ("ABCDEF", 3, "AEBDFC"),
        (",.", 1, ",."),
        ("a", 1000, "a"),
    ]

    candidates = [convert, convert_by_cycle, convert_by_grid]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for s, nr, want in tests:
            got = func(s, nr)
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] s={s!r:<18} numRows={nr:<5} -> {got!r:<18} (期望 {want!r})")
        print()

    # 模糊测试
    print("===== 模糊测试: 20000 组随机 =====")
    import random

    random.seed(6)
    for func in candidates:
        bad = 0
        first_bad = None
        for _ in range(20000):
            n = random.randint(1, 20)
            s = "".join(random.choice("abcXYZ,.") for _ in range(n))
            nr = random.randint(1, 8)
            want = convert(s, nr)
            if func(s, nr) != want:
                bad += 1
                if first_bad is None:
                    first_bad = (s, nr, func(s, nr), want)
        print(f"  {func.__name__:<22} 错 {bad:>3}"
              + ("" if not first_bad else f"   首个 {first_bad}"))
    print()

    # 核心规律: 三角波
    print("===== 核心规律: i % cycle -> 所在行 (全是同一个三角波) =====")
    for nr in range(2, 7):
        cycle = 2 * nr - 2
        rows_seq = [_row_of(i, nr) for i in range(cycle)]
        print(f"  numRows={nr}  cycle={cycle:<3} 行序列: {rows_seq}")
    print("  => 形状完全相同, 只是幅度(周期)不同。没有'不同的情况'。")
    print()

    # 形状可视化
    print("===== 形状可视化: s = 'ABCDEFGHIJKLMNOP' =====")
    s = "ABCDEFGHIJKLMNOP"
    for nr in (2, 3, 4, 5):
        g = zigzag_grid(s, nr)
        print(f"\n  numRows={nr} (cycle={2 * nr - 2})  ->  {convert(s, nr)!r}")
        for k, row in enumerate(g):
            print(f"      row{k}: {''.join(row)}")
    print()

    # 边界坑
    print("===== 边界坑: numRows == 1 时 cycle = 0, 取模/range 会炸 =====")
    print(f"  numRows=1 -> cycle = 2*1-2 = {2 * 1 - 2}")
    try:
        convert_by_grid_broken("AB", 1)
    except Exception as exc:
        print(f"  不特判的周期写法 -> {type(exc).__name__}: {exc}")
    print("  正确做法: 开头 if numRows == 1 or numRows >= len(s): return s")
    print(f"  特判后: convert_by_cycle('AB', 1) = {convert_by_cycle('AB', 1)!r}")
    print()

    # 逐帧: 模拟写法
    print("===== 模拟写法逐帧: s = 'PAYPALISHIRING', numRows = 4 =====")
    s, nr = "PAYPALISHIRING", 4
    rows = [""] * nr
    r, step = 0, 1
    trace = []
    for ch in s:
        rows[r] += ch
        trace.append((ch, r, step))
        if r == 0:
            step = 1
        elif r == nr - 1:
            step = -1
        r += step
    print(f"  {'字符':<6}{'所在行':>8}{'之后方向':>10}")
    for ch, rr, st in trace:
        print(f"  {ch:<6}{rr:>8}{('下' if st == 1 else '上'):>10}")
    print(f"  各行: {rows}")
    print(f"  拼接: {''.join(rows)!r}")
    print()

    # 周期写法逐帧
    print("===== 周期写法逐帧: 每行取哪些下标 =====")
    s, nr = "PAYPALISHIRING", 4
    cycle = 2 * nr - 2
    print(f"  cycle = {cycle}")
    for rr in range(nr):
        idx = []
        for k in range(0, len(s), cycle):
            if k + rr < len(s):
                idx.append(k + rr)
            if 0 < rr < nr - 1 and k + cycle - rr < len(s):
                idx.append(k + cycle - rr)
        print(f"    row{rr}: 下标 {idx}  字符 {''.join(s[i] for i in idx)!r}")
    print(f"  拼接 -> {convert_by_cycle(s, nr)!r}")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
