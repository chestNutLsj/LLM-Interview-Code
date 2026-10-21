"""
题号: LeetCode 14. 最长公共前缀 (Longest Common Prefix)
链接: https://leetcode.cn/problems/longest-common-prefix/description/
难度: 简单 | 来源: LC Hot 150

题目描述
--------
编写一个函数来查找字符串数组中的最长公共前缀。
如果不存在公共前缀, 返回空字符串 ""。

示例
----
["flower","flow","flight"]  -> "fl"
["dog","racecar","car"]     -> ""
["a"]                       -> "a"
["","b"]                    -> ""

约束
----
- 1 <= strs.length <= 200
- 0 <= strs[i].length <= 200
- strs[i] 非空时仅由小写英文字母组成

★ 思路(横向扫描 + 前缀不断缩短) ★
----------------------------------
    1. 初始化 prefix = strs[0];
    2. 依次与 strs[1..] 取"公共前缀";
    3. 返回最终的 prefix。

★ 为什么这是对的: prefix 长度是【单调不增】的 ★
------------------------------------------------
每次取交集只会让 prefix 变短或不变, 绝不会变长。由此得到两个结论:
    (a) 正确性: "全体字符串的 LCP" = "先与第 2 个取交集, 再与第 3 个取交集, ..."
        因为交集运算满足结合律: LCP(s0, s1, ..., sk) = LCP(LCP(s0, s1), s2, ...)。
        单调性保证你不会因为提前截断而丢失正确答案。
    (b) 剪枝: 一旦 prefix 变成 "", 后面所有交集都是 "" -> 可以直接返回。

实测(长度只减不增):
    strs = ['flowing', 'flow', 'flower', 'flour', 'fl']
    初始          prefix='flowing'  len=7
    与 'flow'     prefix='flow'     len=4
    与 'flower'   prefix='flow'     len=4
    与 'flour'    prefix='flo'      len=3
    与 'fl'       prefix='fl'       len=2

四种写法对比
------------
| 写法                | 时间(最坏) | 额外空间 | 说明                              |
|---------------------|------------|----------|-----------------------------------|
| 1 横向(前缀缩短)    | O(n*m)     | O(m)     | ★ 本文件主解, 最直观               |
| 2 纵向(逐列比较)    | O(n*m)     | O(1)     | 常更快: 左侧列一失配就整体停止     |
| 3 排序后比首尾      | O(n*log n*m)| O(n)    | 最短的代码, 但有排序开销           |
| 4 暴力枚举长度      | O(n*m^2)   | O(m)     | 仅作参照                          |

(n = 字符串个数, m = 最长字符串长度)

为什么"纵向扫描"常常更快 —— 实测字符比较次数:
| 场景                                     | 横向  | 纵向  |
|------------------------------------------|-------|-------|
| LCP 很长, 最后一个字符串末尾才不同        | 1000  | 1000  |
| LCP 很长, 最后一个字符串【第 0 位】就不同 | 951   | 20    |
| 全部相同                                  | 1000  | 1000  |
| 第 0 位就全不同                           | 1     | 1     |
横向扫描在"第 0 位就该失败"的场景要做完整的前缀比较(逐个字符串), 而纵向扫描在第 0 列
就能一次性判定失败。所以纵向扫描的失败检测更早。

★ 排序法为什么正确 ★
---------------------
排序后, 数组首尾两个字符串就是"字典序最小"和"最大"的两个。
夹在中间的任何字符串 s 都满足 first <= s <= last (字典序),
因此 s 必然也以 LCP(first, last) 为前缀。
所以全体 LCP == LCP(排序后的首, 排序后的尾)。
例: ['flower','flow','flight'] -> 排序 ['flight','flow','flower']
    LCP('flight','flower') = 'fl' 就是答案。

易错点
------
1. ★ 数组里可能有空字符串 ★
   一旦出现 "", 答案必然是 ""。横向写法的内层循环条件 i < len(s) 天然处理;
   纵向写法必须写 j >= len(s) 的判断, 否则末尾会越界。

2. ★ 单个字符串时答案是它自己 ★
   不进入循环, 直接返回 strs[0]。

3. ★ strs 可能只有一个元素, 甚至为空(题目保证 >= 1, 防御性地处理) ★
   空数组返回 ""。

4. 排序法用 sorted(strs) 而不是 strs.sort(), 避免修改入参。

5. 可以先把 prefix 初始化为【最短的字符串】, 少做无用比较(小优化, 非必需)。

复杂度: 横向 O(n*m) —— 每个字符串最多比较 m 次; 空间 O(m) 存前缀。
        (n*m 就是输入的总字符数, 所以已经是最优量级: 至少要把输入读一遍。)
"""


def longestCommonPrefix(strs: list[str]) -> str:
    """主解: 横向扫描, 前缀逐次缩短。O(n*m) / O(m)。"""
    if not strs:
        return ""

    prefix = strs[0]
    for s in strs[1:]:
        i = 0
        # 逐字符比较, 直到超出任一方的长度或遇到不同字符
        while i < len(prefix) and i < len(s) and prefix[i] == s[i]:
            i += 1
        prefix = prefix[:i]
        if not prefix:          # 单调性质: 一旦为空, 后面必然是空 -> 提前返回
            return ""

    return prefix


def longestCommonPrefix_vertical(strs: list[str]) -> str:
    """纵向扫描: 按列比较所有字符串。O(n*m) / O(1)。

    第 j 列只要有一个字符串失配(或长度不够), 答案就是 strs[0][:j]。
    失败检测比横向扫描更早。
    """
    if not strs:
        return ""

    first = strs[0]
    for j in range(len(first)):
        ch = first[j]
        for s in strs[1:]:
            if j >= len(s) or s[j] != ch:   # 注意 j >= len(s): 短字符串会提前结束
                return first[:j]
    return first


def longestCommonPrefix_sort(strs: list[str]) -> str:
    """排序后只比较首尾两个字符串。时间 O(n*log n * m) / 空间 O(n)。代码最短。"""
    if not strs:
        return ""

    ordered = sorted(strs)          # 用 sorted 而非 sort, 不改入参
    first, last = ordered[0], ordered[-1]
    i = 0
    while i < len(first) and i < len(last) and first[i] == last[i]:
        i += 1
    return first[:i]


def longestCommonPrefix_brute(strs: list[str]) -> str:
    """参照实现: 从最长可能长度往下枚举。O(n*m^2) / O(m)。仅用于交叉验证。"""
    if not strs:
        return ""
    base = strs[0]
    for length in range(len(base), -1, -1):
        candidate = base[:length]
        if all(s.startswith(candidate) for s in strs):
            return candidate
    return ""


def _count_comparisons_shrink(strs: list[str]) -> int:
    """辅助: 统计横向扫描的字符比较次数(非题解)。"""
    if not strs:
        return 0
    count = 0
    prefix = strs[0]
    for s in strs[1:]:
        i = 0
        while i < len(prefix) and i < len(s):
            count += 1
            if prefix[i] != s[i]:
                break
            i += 1
        prefix = prefix[:i]
        if not prefix:
            break
    return count


def _count_comparisons_vertical(strs: list[str]) -> int:
    """辅助: 统计纵向扫描的字符比较次数(非题解)。"""
    if not strs:
        return 0
    count = 0
    first = strs[0]
    for j in range(len(first)):
        for s in strs[1:]:
            count += 1
            if j >= len(s) or s[j] != first[j]:
                return count
    return count


if __name__ == "__main__":
    # (输入, 期望输出)
    tests = [
        (["flower", "flow", "flight"], "fl"),   # 官方示例 1
        (["dog", "racecar", "car"], ""),        # 官方示例 2
        (["a"], "a"),                           # 单元素
        (["abc"], "abc"),
        (["", "b"], ""),                        # ★ 含空字符串
        (["", ""], ""),
        (["ab", "ab", "ab"], "ab"),             # 全相同
        (["abc", "abd", "abe"], "ab"),
        (["aaa", "aa", "aaaa"], "aa"),          # 长度不齐
        (["c", "c"], "c"),
        (["a", "b"], ""),
        (["a", "ab", "abc"], "a"),              # 递增长度
        (["abc", "ab", "a"], "a"),              # 递减长度
    ]

    candidates = [
        longestCommonPrefix,
        longestCommonPrefix_vertical,
        longestCommonPrefix_sort,
        longestCommonPrefix_brute,
    ]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for strs, want in tests:
            got = func(strs[:])
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] {str(strs):<40} -> {got!r} (期望 {want!r})")
        print()

    # 模糊测试
    print("===== 模糊测试: 20000 组随机字符串数组 =====")
    import random

    random.seed(14)
    for func in candidates:
        bad = 0
        first_bad = None
        for _ in range(20000):
            n = random.randint(1, 6)
            strs = ["".join(random.choice("abc") for _ in range(random.randint(0, 5)))
                    for _ in range(n)]
            want = longestCommonPrefix_brute(strs)
            if func(strs[:]) != want:
                bad += 1
                if first_bad is None:
                    first_bad = (strs, func(strs), want)
        print(f"  {func.__name__:<32} 错 {bad:>3}"
              + ("" if not first_bad else f"   首个 {first_bad}"))
    print()

    # 单调不增性质演示
    print("===== 单调不增性质: 前缀长度只减不增 =====")
    strs = ["flowing", "flow", "flower", "flour", "fl"]
    print(f"  strs = {strs}")
    prefix = strs[0]
    print(f"  {'初始':<14} prefix={prefix!r:<12} len={len(prefix)}")
    for s in strs[1:]:
        i = 0
        while i < len(prefix) and i < len(s) and prefix[i] == s[i]:
            i += 1
        prefix = prefix[:i]
        print(f"  与 {s!r:<12} 取交集 -> prefix={prefix!r:<12} len={len(prefix)}")
    print("  => 长度单调不增; 一旦为 0, 后续必然为 0 -> 可提前返回")
    print()

    # 比较次数对比
    print("===== 横向 vs 纵向: 字符比较次数 =====")
    scenarios = {
        "LCP 长, 最后一个串末尾才不同": ["a" * 50 for _ in range(20)] + ["a" * 49 + "b"],
        "LCP 长, 最后一个串第 0 位就不同": ["a" * 50 for _ in range(20)] + ["b"],
        "全部相同": ["a" * 50 for _ in range(21)],
        "第 0 位就全不同": ["a", "b", "c", "d"],
    }
    print(f"  {'场景':<34}{'横向':>8}{'纵向':>8}")
    for desc, strs in scenarios.items():
        print(f"  {desc:<34}{_count_comparisons_shrink(strs):>8}"
              f"{_count_comparisons_vertical(strs):>8}")
    print("  => 纵向扫描在『左侧列就该失败』的场景下显著更省")
    print()

    # 排序法原理
    print("===== 排序法原理: 排序后首尾的 LCP 就是全体的 LCP =====")
    strs = ["flower", "flow", "flight"]
    ordered = sorted(strs)
    print(f"  strs     = {strs}")
    print(f"  sorted   = {ordered}")
    print(f"  首={ordered[0]!r}  尾={ordered[-1]!r}  -> LCP = {longestCommonPrefix_sort(strs)!r}")
    print("  理由: 中间任何字符串都夹在首尾之间(字典序), 故必然也以该前缀开头")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
