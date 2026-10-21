"""
题号: LeetCode 13. 罗马数字转整数 (Roman to Integer)
链接: https://leetcode.cn/problems/roman-to-integer/description/
难度: 简单 | 来源: LC Hot 150

题目描述
--------
罗马数字包含七种字符:
    I(1)  V(5)  X(10)  L(50)  C(100)  D(500)  M(1000)
通常情况下, 罗马数字中小的数字在大的数字的右边。但也存在特例, 例如 4 不写做 IIII 而是 IV。
这个特殊的减法规则【只适用于以下六种情况】:
    I 可以放在 V(5)  和 X(10)   的左边, 表示 4 和 9;
    X 可以放在 L(50) 和 C(100)  的左边, 表示 40 和 90;
    C 可以放在 D(500)和 M(1000) 的左边, 表示 400 和 900。
给定一个罗马数字, 将其转换成整数。

示例
----
III      -> 3
IV       -> 4
IX       -> 9
LVIII    -> 58      (L=50, V=5, III=3)
MCMXCIV  -> 1994    (M=1000, CM=900, XC=90, IV=4)

约束
----
- 1 <= s.length <= 15
- s 仅含 'I' 'V' 'X' 'L' 'C' 'D' 'M'
- 题目保证 s 是一个有效的罗马数字, 且表示整数在 [1, 3999] 内
- 测试用例符合书写规则, 不会出现 IL / IM 这类跨位写法

★ 两种判据: 三条精确规则 vs 数值比较 (在合法输入上等价) ★
-----------------------------------------------------------
【判据 A】按题目给的三条规则精确枚举(6 种减法对):
        I 在 V/X 左边  ->  IV(4)  IX(9)
        X 在 L/C 左边  ->  XL(40) XC(90)
        C 在 D/M 左边  ->  CD(400) CM(900)
    实测穷举 1..3999 的合法罗马数字: 0 错误 ✅

【判据 B】直接比较数值:
        相邻两个字符, 若【前一个的值 < 后一个的值】-> 相减; 否则相加。
    实测穷举 1..3999: 0 错误 ✅

两者为什么等价: 那 6 种减法对【恰好】就是全部满足"前值 < 后值"的相邻对, 逐一重合:
        IV: 1<5      IX: 1<10     XL: 10<50
        XC: 10<100   CD: 100<500  CM: 100<1000
    而合法罗马数字里其余相邻对一律"前值 >= 后值" -> 相加。
所以判据 B 只是判据 A 的一个更紧凑的写法, 二者在合法输入上结果完全相同。

两者的唯一差异在【非法输入】(题目保证不出现):
        s='IL'  A -> 1+50=51    B -> -1+50=49     (I 不在 6 对里, A 会加)
        s='IC'  A -> 1+100=101  B -> -1+100=99
        s='VX'  A -> 5+10=15    B -> -5+10=5
    A 更"忠实于题面"(只认那 6 对), B 更"宽容"(给出数值语义下的解释)。

★ 一个必须避开的误读 ★
------------------------
把"三条规则"误读成" I/X/C 后面跟 V/X/L/C/D/M 就减 ", 即【按字符种类】而非【按对】枚举。
这个广义规则穷举 1..3999 会错 3184 个(80%), 误判集中在 4 种【正常降序】:

    误判的相邻对      次数    例子
    CX              1200    CX   应为 110, 错给 -90
    XV               960    XV   应为 15,  错给 -5
    CL               960    CL   应为 150, 错给 -50
    CV               256    XCV  应为 95,  错给 -105

根因: X 后面跟 V 是正常降序(XV = 10+5 = 15), 不是减法对。
      "X 可以放在 L/C 的左边"【不等于】"X 后面跟任何更大的字符都减"。
教训: 判据要精确到"配对", 不要放宽成"字符类别"。

顺带确认两个直觉:
    (a) 只有 I / X / C 可能做减法 —— 正确(它们是 6 种减法对的前缀)。
    (b) V / L / D / M 直接计入 —— 正确, 因为它们的值永远比右边的大,
        本质就是"左边比右边大 -> 加"; 反过来"左边比右边小 -> 减"。

解法
----
| 解法                  | 时间 | 空间 | 说明                                  |
|-----------------------|------|------|---------------------------------------|
| 1 左->右 + 三条规则   | O(n) | O(1) | 忠实题面, 需显式维护 6 对集合         |
| 2 左->右 + 数值比较   | O(n) | O(1) | 最紧凑, 需边界判断                    |
| 3 右->左 + 数值比较   | O(n) | O(1) | 维护右侧最大值, 免边界判断, 最干净    |

★ 方法论提醒 ★
判据可以有两种粒度, 选一个并保持精确:
    - 粗粒度(推荐): 数值比较   val[ch] < val[s[i+1]]
    - 细粒度:       6 种减法对 (ch, s[i+1]) in {IV, IX, XL, XC, CD, CM}
两者在合法输入上等价。真正要避免的是【把细粒度放宽成字符类别】:
    "I/X/C 后面跟 V/X/L/C/D/M 就减"  <- 丢掉"配对"信息, 会错 80%。

易错点
------
1. ★ 判据必须精确 ★ 要么用数值比较, 要么精确枚举 6 对;
   不要放宽成"字符种类", 那会把 CX / XV / CL / CV 这些降序误判成减法。
2. ★ 边界 i+1 < len(s) ★ 最后一个字符永远直接加。
3. 减法对是"先减自己, 再加下一个": IV = -1 + 5 = 4。
   结果与 "5 - 1" 相同, 但机制不同, 别绕进去。
4. 题目保证输入合法, 不用处理 IL / IC 这类非法写法。

复杂度: 时间 O(n) —— 扫描一遍; 空间 O(1) —— 只有一个映射表和一个累加器。
"""

_ROMAN_VALUE = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}


def romanToInt_three_rules(s: str) -> int:
    """判据 A: 按题目给的三条规则精确枚举 6 种减法对。O(n) / O(1)。

    I 在 V/X 左边 -> 减;  X 在 L/C 左边 -> 减;  C 在 D/M 左边 -> 减; 其余相加。
    与 romanToInt(数值比较)在【合法输入】上完全等价(穷举 1..3999 均为 0 错误),
    但更忠实于题面: 只认这 6 对, 不会把 IL / IC 这类非法写法也按减法处理。
    """
    val = _ROMAN_VALUE
    subtractive = {
        ("I", "V"), ("I", "X"),
        ("X", "L"), ("X", "C"),
        ("C", "D"), ("C", "M"),
    }
    ans = 0
    n = len(s)
    for i, ch in enumerate(s):
        if i + 1 < n and (ch, s[i + 1]) in subtractive:
            ans -= val[ch]
        else:
            ans += val[ch]
    return ans


def romanToInt(s: str) -> int:
    """判据 B(主解): 左->右单遍, 判据是"当前值 < 下一个值"则减, 否则加。O(n) / O(1)。

    这是 A 的紧凑写法: 那 6 种减法对恰是全部"前值 < 后值"的相邻对。
    """
    val = _ROMAN_VALUE
    ans = 0
    n = len(s)
    for i, ch in enumerate(s):
        if i + 1 < n and val[ch] < val[s[i + 1]]:
            ans -= val[ch]        # 小值在大值左边 -> 减法对
        else:
            ans += val[ch]        # 降序或相等 -> 直接加
    return ans


def romanToInt_right_to_left(s: str) -> int:
    """右->左单遍: 维护"右侧出现过的最大值", 免去边界判断。O(n) / O(1)。

    prev 只增不减, 记录右侧最大值; 当前值比它小就是减法对的前缀。
    """
    val = _ROMAN_VALUE
    ans = 0
    prev = 0
    for ch in reversed(s):
        v = val[ch]
        if v < prev:
            ans -= v
        else:
            ans += v
            prev = v
    return ans


def romanToInt_by_char_kind(s: str) -> int:
    """【常见的误读版本】把三条规则放宽成按【字符种类】判断:

        "I/X/C 后面跟 V/X/L/C/D/M 就减"

    注意这【不是】三条精确规则 —— 它把"配对"放宽成了"类别", 于是
    CX / XV / CL / CV 这些正常降序也会被误减。
    实测穷举 1..3999 的合法罗马数字, 错 3184 个(80%)。
    保留此函数仅用于对照, 说明"判据要精确到配对, 不能放宽成类别"。
    """
    subtractive_followers = set("VXLCDM")
    ans = 0
    n = len(s)
    for i, ch in enumerate(s):
        nxt = s[i + 1] if i + 1 < n else None
        if ch in "IXC" and nxt in subtractive_followers:
            ans -= _ROMAN_VALUE[ch]
        else:
            ans += _ROMAN_VALUE[ch]
    return ans


_ROMAN_PAIRS = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
    (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
    (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
]


def _int_to_roman(n: int) -> str:
    """辅助: 整数 -> 标准罗马数字(1..3999), 用于穷举生成测试用例。"""
    out: list[str] = []
    for v, sym in _ROMAN_PAIRS:
        while n >= v:
            out.append(sym)
            n -= v
    return "".join(out)


# 合法罗马数字中真正会出现的"前 < 后"相邻对(恰好 6 种)
_SUBTRACTIVE_PAIRS = [
    ("I", "V"), ("I", "X"),
    ("X", "L"), ("X", "C"),
    ("C", "D"), ("C", "M"),
]


if __name__ == "__main__":
    # (输入, 期望值)
    tests = [
        ("III", 3),            # 官方示例 1
        ("IV", 4),             # 官方示例 2
        ("IX", 9),             # 官方示例 3
        ("LVIII", 58),         # 官方示例 4
        ("MCMXCIV", 1994),     # 官方示例 5
        ("I", 1),              # 最短
        ("MMMCMXCIX", 3999),   # 最大
        ("XV", 15),            # ★ 你的规则会错: X 后面跟 V 是降序
        ("CX", 110),           # ★ 同上: C 后面跟 X 是降序
        ("CL", 150),           # ★ 同上: C 后面跟 L 是降序
        ("XCV", 95),           # ★ 同上: C 后面跟 V 是降序
        ("XL", 40),            # 减法对
        ("XC", 90),
        ("CD", 400),
        ("CM", 900),
        ("XLIX", 49),          # 题目提示: 49 写做 XLIX(不是 IL)
        ("CMXCIX", 999),       # 题目提示: 999 写做 CMXCIX(不是 IM)
        ("XIX", 19),
        ("XXVII", 27),
        ("DCCCXC", 890),
    ]

    candidates = [romanToInt_three_rules, romanToInt, romanToInt_right_to_left]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for s, want in tests:
            got = func(s)
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] {s:<12} -> {got:<6} (期望 {want})")
        print()

    # 穷举: 1..3999 全部合法罗马数字
    print("===== 穷举 1..3999 全部合法罗马数字 =====")
    for func in candidates:
        bad = []
        for n in range(1, 4000):
            s = _int_to_roman(n)
            if func(s) != n:
                bad.append((s, n, func(s)))
        print(f"  {func.__name__:<28} 错 {len(bad):>5} / 3999"
              + ("" if not bad else f"   首个 {bad[0]}"))
    print()

    # 两条判据的等价性
    print("===== 两条正确判据的等价性: 6 种减法对 <==> 前值 < 后值 =====")
    for a, b in _SUBTRACTIVE_PAIRS:
        print(f"  {a}{b}: 在三条规则表里 = 是   value[{a}]={_ROMAN_VALUE[a]} < "
              f"value[{b}]={_ROMAN_VALUE[b]} = 是   -> 一致")
    differ = [n for n in range(1, 4000)
              if romanToInt_three_rules(_int_to_roman(n)) != romanToInt(_int_to_roman(n))]
    print(f"  穷举 1..3999 两条判据结果不同的用例数 = {len(differ)}")
    print("  => 在【合法输入】上完全等价; 差异只出现在非法输入(题目保证不出现):")
    for s in ("IL", "IC", "VX"):
        print(f"     s={s!r:<5} 三条规则={romanToInt_three_rules(s):<5} "
              f"数值比较={romanToInt(s)}")
    print()

    # 常见误读(放宽成按字符类别)
    print("===== 常见误读: 把三条规则放宽成'按字符类别' =====")
    bad = [(s, n, romanToInt_by_char_kind(s))
           for n in range(1, 4000)
           for s in [_int_to_roman(n)]
           if romanToInt_by_char_kind(s) != n]
    print(f"  穷举 1..3999: 错 {len(bad)} 个 ({len(bad)/3999*100:.0f}%)")
    print()
    print("  误判集中在哪几种相邻对:")
    from collections import Counter

    wrong_pairs: Counter = Counter()
    for s, n, got in bad:
        for a, b in zip(s, s[1:]):
            if a in "IXC" and b in "VXLCDM" and _ROMAN_VALUE[a] > _ROMAN_VALUE[b]:
                wrong_pairs[(a, b)] += 1
    for (a, b), c in sorted(wrong_pairs.items(), key=lambda kv: -kv[1]):
        # 找一个具体例子
        example = next((s, n, g) for s, n, g in bad if a + b in s)
        print(f"    {a}{b}: 误判 {c:>4} 次   value[{a}]={_ROMAN_VALUE[a]} > "
              f"value[{b}]={_ROMAN_VALUE[b]}  -> 正常降序, 必须相加")
        print(f"          例 {example[0]} 应为 {example[1]}, 错给 {example[2]}")
    print("  教训: 判据要精确到【配对】, 不要放宽成【字符类别】。")
    print()

    # 6 种减法对
    print("===== 合法罗马数字中真正的减法对(恰好 6 种, 全都 前 < 后) =====")
    for a, b in _SUBTRACTIVE_PAIRS:
        print(f"  {a}{b}: value[{a}]={_ROMAN_VALUE[a]} < value[{b}]={_ROMAN_VALUE[b]}"
              f"  -> 相减 = {_ROMAN_VALUE[b] - _ROMAN_VALUE[a]}")
    print()
    print("  注: 若按'字符类别'放宽枚举会有 3x6=18 种组合, 但合法输入里只出现 6 种")
    print("      -> 12 条是死分支。精确到'配对'就只需这 6 对。")
    print()

    # 逐步演示
    print("===== 逐步演示: s = 'MCMXCIV' =====")
    s = "MCMXCIV"
    ans = 0
    n = len(s)
    print(f"  {'i':>2}{'ch':>4}{'val':>6}{'next':>6}{'next_val':>10}{'动作':>12}{'ans':>8}")
    for i, ch in enumerate(s):
        nxt = s[i + 1] if i + 1 < n else "-"
        nv = _ROMAN_VALUE[s[i + 1]] if i + 1 < n else 0
        if i + 1 < n and _ROMAN_VALUE[ch] < nv:
            ans -= _ROMAN_VALUE[ch]
            act = f"减 {_ROMAN_VALUE[ch]}"
        else:
            ans += _ROMAN_VALUE[ch]
            act = f"加 {_ROMAN_VALUE[ch]}"
        print(f"  {i:>2}{ch:>4}{_ROMAN_VALUE[ch]:>6}{nxt:>6}{nv:>10}{act:>12}{ans:>8}")
    print(f"  结果 = {ans}  (M=1000, CM=900, XC=90, IV=4 -> 1994)")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
