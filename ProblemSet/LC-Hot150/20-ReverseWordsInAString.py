"""
题号: LeetCode 151. 反转字符串中的单词 (Reverse Words in a String)
链接: https://leetcode.cn/problems/reverse-words-in-a-string/description/
难度: 中等 | 来源: LC Hot 150

题目描述
--------
给你一个字符串 s, 请你反转字符串中【单词】的顺序。
单词是由非空格字符组成的字符串。s 中使用至少一个空格将单词分隔开。
返回单词顺序颠倒且单词之间用单个空格连接的结果字符串。
注意: 输入可能含前导空格、尾随空格或单词间的多个空格;
      返回结果中单词间应当仅用单个空格分隔, 且不包含任何额外空格。

示例
----
"the sky is blue"    -> "blue is sky the"
"  hello world  "    -> "world hello"
"a good   example"   -> "example good a"

约束
----
- 1 <= s.length <= 10^4
- s 包含英文大小写字母、数字和空格 ' '
- s 中至少存在一个单词
- 进阶: 如果字符串在所用语言中可变, 请尝试 O(1) 额外空间的【原地】解法。

★ 写法 1 (Pythonic): split() + 倒序 + join ★
----------------------------------------------
    " ".join(reversed(s.split()))
这是 Python 最干净的解法, 一行搞定三件事:
    - 去掉前导/尾随空格;
    - 把连续的多个空格合并成一个分隔;
    - 倒序拼接。

★ 最容易踩的坑: split() 与 split(' ') 完全不同 ★
------------------------------------------------
    s = "  hello   world  "
    s.split()    = ['hello', 'world']                                  <- 正确
    s.split(' ') = ['', '', 'hello', '', '', 'world', '', '']          <- 有空串!
所以:
    " ".join(reversed(s.split()))    -> 'world hello'          ✅
    " ".join(reversed(s.split(' '))) -> '  world   hello  '    ❌
原因: 无参数的 split() 以【任意长度的空白】为分隔符, 并丢弃首尾空段;
      split(' ') 则严格按【单个空格】切分, 产生空字符串, join 后就多出空格。
实测: 20000 组随机用例中, split(' ') 版本错 17154 个。

★ 写法 2 (进阶): 三步原地算法 ★
--------------------------------
在 C++ 等字符串可变的语言里, 可以做到 O(1) 额外空间:
    ① 原地压缩空格: 去掉首尾空格, 单词之间只留一个空格;
    ② 反转整个字符串;
    ③ 反转每个单词。
为什么对: 整体反转会把单词顺序颠倒, 但每个单词内部也变成倒序;
          再逐词反转一次, 单词内部恢复正序 —— 于是只剩"单词顺序颠倒"。
实测 s = "  the sky  is blue  ":
    原始          '  the sky  is blue  '
    ① 压缩空格后 'the sky is blue'
    ② 反转整体后 'eulb si yks eht'
       反转单词 0..3 -> 'blue si yks eht'
       反转单词 5..6 -> 'blue is yks eht'
       反转单词 8..10 -> 'blue is sky eht'
       反转单词 12..14 -> 'blue is sky the'
    ③ 结果        'blue is sky the'

★ Python 里严格做不到 O(1) 额外空间 ★
--------------------------------------
Python 的 str 不可变, 任何解法都必须新建一个 O(n) 的结果字符串。
用 list(s) 模拟可变字符串时, 又额外复制了一份 O(n) 的字符列表。
所以:
    - 算法本身(三步反转)的额外空间是 O(1): 只需要常数个下标;
    - 但在 Python 里落地时是 O(n)。
面试时说明这个区别即可 —— 面试官考的是"你知不知道原地算法长什么样"。

做法对比
--------
| 写法                    | 时间 | Python 额外空间 | 说明                     |
|-------------------------|------|-----------------|--------------------------|
| 1 split + join          | O(n) | O(n)            | ★ 本文件主解, 最简洁      |
| 2 三步原地(用 list)     | O(n) | O(n)            | 算法是 O(1), Python 受限  |
| 3 split(' ')            | O(n) | O(n)            | ✗ 常见错误                |

易错点
------
1. ★ 必须用无参数的 split() ★ 不要用 split(' '), 否则空串会污染结果。

2. ★ 返回里不能有多余空格 ★ 前导、尾随、连续空格都要消除。
   无参数 split() 天然处理这三点。

3. ★ 别用 s.strip().split(' ') 想省事 ★ strip 只处理首尾, 中间连续空格依然会切出空串。

4. 原地算法里第 ③ 步"反转每个单词"要按【空格分界】逐个处理;
   若用 a[i:j] = a[i:j][::-1] 会创建临时列表, 想严格 O(1) 就用交换式反转。

复杂度: 写法 1 时间 O(n) / 空间 O(n)。
        (n 是字符串长度; 必须新建结果串, 所以在 Python 里 O(n) 空间不可避免。)
"""


def reverseWords(s: str) -> str:
    """主解: split() + 倒序 + join。O(n) / O(n)。"""
    # 无参数 split(): 去首尾空格 + 合并连续空格
    return " ".join(reversed(s.split()))


def reverseWords_slice(s: str) -> str:
    """同上, 用切片倒序。O(n) / O(n)。"""
    return " ".join(s.split()[::-1])


def reverseWords_build(s: str) -> str:
    """按题目描述的方式构建: 用 split 取词, 再从后往前逐词 append 到新列表。O(n) / O(n)。"""
    words = s.split()
    out: list[str] = []
    for k in range(len(words) - 1, -1, -1):
        out.append(words[k])
    return " ".join(out)


def _reverse(a: list[str], i: int, j: int) -> None:
    """原地反转 a[i..j-1](闭开区间), 只交换, 不分配临时列表。"""
    j -= 1
    while i < j:
        a[i], a[j] = a[j], a[i]
        i += 1
        j -= 1


def reverseWords_inplace(s: str) -> str:
    """进阶: 三步原地算法(用 list 模拟可变字符串)。算法额外空间 O(1)。

    ① 原地压缩空格 -> ② 反转整体 -> ③ 反转每个单词。
    """
    a = list(s)
    n = len(a)

    # ① 原地压缩空格: 去掉首尾, 单词之间只留一个空格
    write = read = 0
    while read < n:
        if a[read] == ' ':
            read += 1
            continue
        if write > 0:                    # 不是第一个单词 -> 先补一个分隔空格
            a[write] = ' '
            write += 1
        while read < n and a[read] != ' ':    # 搬一个完整单词
            a[write] = a[read]
            write += 1
            read += 1
    del a[write:]                        # 丢掉尾部残留

    # ② 反转整体: 单词顺序被颠倒(但单词内部也倒了)
    a.reverse()

    # ③ 反转每个单词: 单词内部恢复正序
    m = len(a)
    i = 0
    while i < m:
        if a[i] != ' ':
            j = i
            while j < m and a[j] != ' ':
                j += 1
            _reverse(a, i, j)            # 反转 a[i..j-1]
            i = j
        else:
            i += 1

    return "".join(a)


def reverseWords_split_space(s: str) -> str:
    """反面教材: 用了 split(' ')。

    split(' ') 严格按单个空格切分, 会产生空字符串; join 之后就多出空格。
    实测 20000 组随机用例中错 17154 个。
        例 "  hello   world  " -> "  world   hello  "  (应为 "world hello")
    保留此函数仅用于对照演示。
    """
    return " ".join(reversed(s.split(' ')))


def _normalize(s: str) -> str:
    """辅助: 用最直接的方式给出正确答案, 作为模糊测试的参照。"""
    return " ".join(s.split()[::-1])


if __name__ == "__main__":
    # (输入, 期望输出)
    tests = [
        ("the sky is blue", "blue is sky the"),   # 官方示例 1
        ("  hello world  ", "world hello"),       # 官方示例 2: 前导 + 尾随空格
        ("a good   example", "example good a"),   # 官方示例 3: 中间多空格
        ("a", "a"),                               # 单单词
        ("  a  ", "a"),                           # 单单词 + 前后空格
        ("a  b", "b a"),                          # 两个单词多空格
        ("abc def ghi", "ghi def abc"),
        ("1 2 3", "3 2 1"),                       # 含数字
        ("a b c d e", "e d c b a"),
    ]

    candidates = [
        reverseWords,
        reverseWords_slice,
        reverseWords_build,
        reverseWords_inplace,
    ]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for s, want in tests:
            got = func(s)
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] {s!r:<24} -> {got!r:<22} (期望 {want!r})")
        print()

    # 模糊测试
    print("===== 模糊测试: 20000 组随机字符串 =====")
    import random

    random.seed(151)
    for func in candidates:
        bad = 0
        first_bad = None
        for _ in range(20000):
            s = "".join(random.choice("ab1  ") for _ in range(random.randint(1, 25)))
            if not s.split():
                s = "a" + s                      # 题目保证至少一个单词
            if func(s) != _normalize(s):
                bad += 1
                if first_bad is None:
                    first_bad = (s, func(s), _normalize(s))
        print(f"  {func.__name__:<26} 错 {bad:>3}"
              + ("" if not first_bad else f"   首个 {first_bad}"))
    print()

    # 陷阱: split() vs split(' ')
    print("===== 陷阱: split() 与 split(' ') 完全不同 =====")
    s = "  hello   world  "
    print(f"  s = {s!r}")
    print(f"  s.split()    = {s.split()}")
    print(f"  s.split(' ') = {s.split(' ')}")
    print(f"  -> ' '.join(reversed(s.split()))   = "
          f"{' '.join(reversed(s.split()))!r}   ✅")
    print(f"  -> ' '.join(reversed(s.split(' '))) = "
          f"{' '.join(reversed(s.split(' ')))!r}   ❌")
    print()
    bad_split_space = 0
    random.seed(151)
    for _ in range(20000):
        t = "".join(random.choice("ab1  ") for _ in range(random.randint(1, 25)))
        if not t.split():
            t = "a" + t
        if reverseWords_split_space(t) != _normalize(t):
            bad_split_space += 1
    print(f"  实测: 20000 组随机用例中 split(' ') 版本错 {bad_split_space} 个")
    print("  原因: 无参数 split() 以【任意长度空白】为分隔符并丢弃首尾空段;")
    print("        split(' ') 严格按【单个空格】切分, 产生空字符串, join 后多出空格。")
    print()

    # 原地算法逐帧
    print("===== 进阶: 三步原地算法逐帧 s = '  the sky  is blue  ' =====")
    s = "  the sky  is blue  "
    a = list(s)
    print(f"  原始          {''.join(a)!r}")
    n = len(a)
    write = read = 0
    while read < n:
        if a[read] == ' ':
            read += 1
            continue
        if write > 0:
            a[write] = ' '
            write += 1
        while read < n and a[read] != ' ':
            a[write] = a[read]
            write += 1
            read += 1
    del a[write:]
    print(f"  ① 压缩空格后 {''.join(a)!r}")
    a.reverse()
    print(f"  ② 反转整体后 {''.join(a)!r}")
    m = len(a)
    i = 0
    while i < m:
        if a[i] != ' ':
            j = i
            while j < m and a[j] != ' ':
                j += 1
            _reverse(a, i, j)
            print(f"     反转单词 [{i}..{j-1}] -> {''.join(a)!r}")
            i = j
        else:
            i += 1
    print(f"  ③ 结果       {''.join(a)!r}")
    print()

    # 空间复杂度说明
    print("===== 额外空间说明 =====")
    print("  reverseWords        : split() 建词列表 O(n) + join 建结果串 O(n) -> O(n)")
    print("  reverseWords_inplace: list(s) 复制 O(n) + 结果串 O(n)            -> O(n)")
    print("  但【三步反转算法本身】只需常数个下标; 在 C++ 等可变字符串语言里就是 O(1)。")
    print("  Python 的 str 不可变, 所以严格 O(1) 额外空间在 Python 里无法实现。")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
