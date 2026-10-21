"""
题号: LeetCode 12. 整数转罗马数字 (Integer to Roman)
链接: https://leetcode.cn/problems/integer-to-roman/description/
难度: 中等 | 来源: LC Hot 150

题目描述
--------
七个不同的符号代表罗马数字:
    I=1  V=5  X=10  L=50  C=100  D=500  M=1000
罗马数字通过添加从最高到最低的小数位值的转换而形成。规则:
  - 如果该值不是以 4 或 9 开头, 选择可以从输入中减去的【最大值的符号】,
    附加到结果, 减去其值, 然后转换剩余部分。
  - 如果该值以 4 或 9 开头, 使用【减法形式】: 4=IV, 9=IX, 40=XL, 90=XC,
    400=CD, 900=CM。仅这 6 种。
  - 只有 10 的次方(I, X, C, M)最多连续附加 3 次; V, L, D 不能多次附加。
给定一个整数, 将其转换为罗马数字。

示例
----
3749  -> "MMMDCCXLIX"   (3000=MMM, 700=DCC, 40=XL, 9=IX)
58    -> "LVIII"
1994  -> "MCMXCIV"

约束
----
- 1 <= num <= 3999
(因此千位最多 3 个 M, 不会出现 MMMM 这类非标准写法。)

★ 核心洞察: 罗马数字的全部结构 = 13 个规范符号 ★
--------------------------------------------------
    7 个基本符号:  M=1000  D=500  C=100  L=50  X=10  V=5  I=1
    6 个减法对:    CM=900  CD=400  XC=90  XL=40  IX=9  IV=4
把这 13 个值按降序排好, 贪心相减即可。

★ 关键: 查表法让"4 或 9 的特例"消失 ★
---------------------------------------
题目描述里有一条额外规则: "如果该值以 4 或 9 开头, 使用减法形式"。
按位置逐位处理时, 每位都要为它单独分支(0 / 1~3 / 4 / 5~8 / 9 五种情况),
4 位就是 4 组分支; 而且 5~8 还要引入"半符号"(V/L/D)。

查表法把这条特例【变成了数据】: 900 / 400 / 90 / 40 / 9 / 4 就是表里的 6 行。
贪心取"能减的最大值"时, 自然就选中它们 —— 代码里【没有一处判断是不是 4 或 9】。

一句话: 你把 4/9 写成 4 个分支, 我把它们写成 6 行数据。
        分支要写对(还要记得 5~8 的半符号), 数据只要列对一次。

解法对比
--------
| 写法                     | 代码量  | 要处理 4/9 特例 | 说明                       |
|--------------------------|---------|-----------------|----------------------------|
| 1 逐位分支               | ~15 行  | 要(4分支 x 4位) | 最贴合"按位置想"的直觉     |
| 2 逐位查表               | ~6 行   | 不要(在表里)    | 写法 1 + 数据化            |
| 3 13 符号 + 贪心         | ~6 行   | 不要(在表里)    | ★ 最优雅, 推荐              |

为什么贪心正确
--------------
这是【硬币找零】: 币值 = [1,4,5,9,10,40,50,90,100,400,500,900,1000]。
贪心最优的前提是"币种系统规范(canonical)", 而这个系统满足 ——
每个币值都是 {1,4,5,9} x 10^k 的形式, 且相邻档位正好覆盖。
实测 1..3999 全部 3999 个值, 贪心都给出规范形, 无反例。

与 LC 13 (罗马->整数) 的对称性
------------------------------
|              | 题目        | 6 个减法对的角色           |
|--------------|-------------|----------------------------|
| LC 12 本题   | 整数->罗马  | 【数据】: 表里的一行, 会被贪心选中 |
| LC 13        | 罗马->整数  | 【判据】: 识别出它就该减   |
两个方向操作的是同一套 13 个规范符号。
这也解释了 LC 13 里"为什么 6 种减法对是完备的": 因为全部结构就是 7+6=13 个符号,
没有第 14 个。

易错点
------
1. ★ while 不是 if ★ num=3000 要减 3 次 1000。
2. ★ 表的顺序必须严格降序 ★ 900 在 500 前、400 在 100 前……顺序错了贪心就错。
3. V / L / D 不能重复(题目明确要求)。查表法天然满足: 表里只有单个 V/L/D,
   重复是通过 "1~3 档的基本符号" 实现的, 不靠追加 V/L/D。
4. 逐位分支版的千位【没有半符号】(5000 = V̄ 不属于标准写法),
   所以 five / ten 要传 None。

复杂度
------
- 13 符号 + 贪心: 时间 O(1)(num <= 3999, 循环次数有常数上界; 严格说是 O(log num));
                  空间 O(1)(输出字符串不计)。
- 逐位查表:        时间 O(1), 空间 O(1)。
"""


_ROMAN_PAIRS = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
    (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
    (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
]

_ROMAN_VALUE = {"I": 1, "V": 5, "X": 10, "L": 50,
                "C": 100, "D": 500, "M": 1000}

# 合法罗马数字中会出现的"前 < 后"相邻对(恰好 6 种)
_SUBTRACTIVE_PAIRS = {("I", "V"), ("I", "X"), ("X", "L"),
                      ("X", "C"), ("C", "D"), ("C", "M")}


def intToRoman(num: int) -> str:
    """主解: 13 个规范符号 + 贪心相减。代码里没有一处判断 4/9。"""
    out: list[str] = []
    for value, symbol in _ROMAN_PAIRS:
        while num >= value:
            out.append(symbol)
            num -= value
    return "".join(out)


def intToRoman_by_digit_table(num: int) -> str:
    """写法 2: 逐位查表(与逐位分支同构, 只是把分支换成了数组)。

    每位直接用 0~9 对应的字符串, 4 和 9 都是表里的一项。
    注意: 只适用于 num <= 3999(千位数组只有 4 项)。
    """
    thousands = ["", "M", "MM", "MMM"]
    hundreds = ["", "C", "CC", "CCC", "CD", "D", "DC", "DCC", "DCCC", "CM"]
    tens = ["", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC"]
    units = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]
    return (thousands[num // 1000]
            + hundreds[num // 100 % 10]
            + tens[num // 10 % 10]
            + units[num % 10])


def intToRoman_by_place(num: int) -> str:
    """写法 1(逐位分支): 每位按 0 / 1~3 / 4 / 5~8 / 9 五种情况处理。

    这是"按位置想"的最直接写法, 但每位都要为 4 和 9 单独分支。
    千位没有半符号(5000 不在标准写法内), 故 five/ten 传 None。
    """
    out: list[str] = []
    for base, one, five, ten in [
        (1000, "M", None, None),
        (100, "C", "D", "M"),
        (10, "X", "L", "C"),
        (1, "I", "V", "X"),
    ]:
        d = (num // base) % 10
        if d == 0:
            continue
        elif d <= 3:
            out.append(one * d)
        elif d == 4:
            assert five is not None
            out.append(one + five)              # IV / XL / CD
        elif d <= 8:
            assert five is not None
            out.append(five + one * (d - 5))    # V + III
        else:                                   # d == 9
            assert ten is not None
            out.append(one + ten)               # IX / XC / CM
    return "".join(out)


def romanToInt(s: str) -> int:
    """逆向解析(即 LC 13), 用于回代自检。判据: 当前值 < 下一个值则减。"""
    ans = 0
    n = len(s)
    for i, ch in enumerate(s):
        if i + 1 < n and _ROMAN_VALUE[ch] < _ROMAN_VALUE[s[i + 1]]:
            ans -= _ROMAN_VALUE[ch]
        else:
            ans += _ROMAN_VALUE[ch]
    return ans


def _is_canonical(s: str) -> tuple[bool, str]:
    """校验 s 是否为规范罗马数字写法。

    两条判据:
      (a) 不允许出现 4 个连续相同字符(因为要改用减法形式);
      (b) 出现"前 < 后"的升序对时, 必须在 6 种减法对之内。
    """
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        if j - i >= 4:
            return False, f"出现 {j - i} 连相同字符 ({s[i]})"
        i = j
    for a, b in zip(s, s[1:]):
        if _ROMAN_VALUE[a] < _ROMAN_VALUE[b] and (a, b) not in _SUBTRACTIVE_PAIRS:
            return False, f"非法升序对 {a}{b}"
    return True, ""


if __name__ == "__main__":
    # (输入, 期望输出)
    tests = [
        (3749, "MMMDCCXLIX"),   # 题目示例 1
        (58, "LVIII"),          # 题目示例 2
        (1994, "MCMXCIV"),      # 题目示例 3
        (1, "I"),
        (3, "III"),
        (4, "IV"),
        (5, "V"),
        (9, "IX"),
        (40, "XL"),
        (90, "XC"),
        (400, "CD"),
        (900, "CM"),
        (3999, "MMMCMXCIX"),
        (444, "CDXLIV"),
        (1999, "MCMXCIX"),
        (1000, "M"),
        (2, "II"),
    ]

    candidates = [intToRoman, intToRoman_by_digit_table, intToRoman_by_place]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for num, want in tests:
            got = func(num)
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] {num:<6} -> {got:<14} (期望 {want})")
        print()

    # 穷举 1..3999: 回代 + 规范形 + 三种实现一致性
    print("===== 穷举 1..3999 =====")
    for func in candidates:
        rt_fail = []
        canon_fail = []
        for n in range(1, 4000):
            s = func(n)
            if romanToInt(s) != n:
                rt_fail.append((n, s))
            ok, why = _is_canonical(s)
            if not ok:
                canon_fail.append((n, s, why))
        print(f"  {func.__name__:<26} 回代失败 {len(rt_fail):>3} / 3999"
              f"   非规范 {len(canon_fail):>3} / 3999")
        if rt_fail:
            print(f"      首个回代失败 {rt_fail[0]}")
        if canon_fail:
            print(f"      首个非规范 {canon_fail[0]}")
    print()

    # 三种实现是否逐字一致
    diff = [(n, intToRoman(n), intToRoman_by_digit_table(n), intToRoman_by_place(n))
            for n in range(1, 4000)
            if not (intToRoman(n) == intToRoman_by_digit_table(n) == intToRoman_by_place(n))]
    print(f"  三种实现输出不一致的用例数 = {len(diff)}" + (f"   例 {diff[0]}" if diff else ""))
    print()

    # 13 个规范符号
    print("===== 13 个规范符号 = 7 个基本 + 6 个减法对 =====")
    base = [s for v, s in _ROMAN_PAIRS if len(s) == 1]
    sub = [s for v, s in _ROMAN_PAIRS if len(s) == 2]
    print(f"  基本符号 7 个: {'  '.join(f'{s}={_ROMAN_VALUE[s]}' for s in base)}")
    print(f"  减法对   6 个: {'  '.join(f'{s}={_ROMAN_VALUE[s[1]] - _ROMAN_VALUE[s[0]]}' for s in sub)}")
    print("  -> 整数->罗马: 按这 13 个值贪心相减(4/9 是表里的行, 不是分支)")
    print("  -> 罗马->整数: 比较相邻值大小(等价于识别那 6 个减法对)")
    print()

    # 4/9 特例为何消失
    print("===== 为什么查表法里没有『4 或 9 特例』的分支 =====")
    for num in (4, 9, 40, 90, 400, 900, 444, 1994):
        # 展示贪心第一步选中了什么
        first = next((v, s) for v, s in _ROMAN_PAIRS if num >= v)
        print(f"  num={num:<5} 贪心首步取 {first[0]:>4}({first[1]:<2})"
              f"   -> {intToRoman(num)}")
    print("  这些值本身就是表里的元素, 所以『取能减的最大值』自动选中减法对。")
    print()

    # 逐位分支的 5 种情况
    print("===== 逐位分支版的 5 种情况 (以百位为例, base=C) =====")
    for d in range(1, 10):
        sub_num = d * 100
        print(f"  d={d} ({sub_num:>3}) -> {intToRoman_by_place(sub_num):<10}"
              f" 查表版: {intToRoman_by_digit_table(sub_num)}")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
