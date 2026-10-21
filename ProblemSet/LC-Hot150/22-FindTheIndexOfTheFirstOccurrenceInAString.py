"""
题号: LeetCode 28. 找出字符串中第一个匹配项的下标 (Find the Index of the First
      Occurrence in a String) —— 即经典的 strStr
链接: https://leetcode.cn/problems/find-the-index-of-the-first-occurrence-in-a-string/
难度: 简单 | 来源: LC Hot 150

题目描述
--------
给你两个字符串 haystack 和 needle, 请你在 haystack 中找出 needle 的第一个匹配项的
下标(从 0 开始)。如果 needle 不是 haystack 的一部分, 返回 -1。

示例
----
"sadbutsad", "sad"    -> 0
"leetcode",  "leeto"  -> -1
"mississippi","issip" -> 4

约束
----
- 1 <= haystack.length, needle.length <= 10^4
- 仅由小写英文字符组成

★★ 不止暴力解 —— 这是"字符串匹配"这个经典问题的入口 ★★
---------------------------------------------------------
"只会暴力" 是错觉。这题是算法课里整章的主题:

| 算法           | 预处理 | 匹配        | 最坏      | 空间 | 特点                        |
|----------------|--------|-------------|-----------|------|-----------------------------|
| 暴力(BF)       | -      | O(n*m)      | O(n*m)    | O(1) | 最简单, n,m<=10^4 够用       |
| Rabin-Karp     | O(m)   | 期望 O(n)   | O(n*m)    | O(1) | 代码短, 多模式匹配友好       |
| KMP            | O(m)   | O(n)        | O(n+m)    | O(m) | 保证线性, 理论最稳           |
| Boyer-Moore    | O(m)   | 最好 O(n/m) | O(n*m)    | O(m) | 实测最快, 实现最复杂         |
| Z 算法         | O(n+m) | O(n+m)      | O(n+m)    | O(n) | 另一种线性思路               |
| Python .find() | -      | -           | O(n+m)    | O(1) | CPython 用 Two-Way 算法      |

本题约束 n,m <= 10^4, 暴力最坏约 10^8 次字符比较 —— 在 Python 里用【切片 + ==】
(比较在 C 层进行)完全可以过。所以:
    面试可以先写暴力, 然后主动说"更优的是 KMP / Rabin-Karp" —— 这是加分项。

术语提醒:
    - KMP 的核心不是"坏前缀", 而是【最长公共前后缀】(lps / 前缀函数)。
    - "坏字符" 和 "好后缀" 是 Boyer-Moore 的【两条规则】(BM 有两条, 不止好后缀)。


================================================================================
一、KMP: 最长公共前后缀(lps)
================================================================================

【1.1】暴力为什么慢

    text = A B A B A B C ...
    pat  = A B A B C
           ✓ ✓ ✓ ✓ ✗          <- 在 pat[4]='C' 失配
    暴力: pattern 右移 1 格, 从 pat[0] 重新比。

    但我们已经【知道】text[0..3] == "ABAB", 其中 text[2..3] == "AB" 恰好等于 pat[0..1]。
    所以右移 2 格后前两个字符必然匹配 —— 根本不需要重比。暴力却比了两遍。

【1.2】核心观察: 已匹配部分的后缀 == pattern 的前缀

    失配在 pat[j] 时, 已知 pat[0..j-1] == text[i-j..i-1]。
    找 pattern 的一个【前缀】等于 pat[0..j-1] 的一个【后缀】, 把这段重合直接对齐过去。
    这个"最长的、既是真前缀又是真后缀"的长度, 就是 lps[j-1]。

【1.3】lps 的定义

    lps[i] = pattern[0..i] 中【最长的真前缀 == 真后缀】的长度   ("真" = 不能是自身)

    实测 pattern = "ABABCABAB"  ->  lps = [0, 0, 1, 2, 0, 1, 2, 3, 4]
        lps[2]=1  "ABA"        前缀 "A"    == 后缀 "A"
        lps[3]=2  "ABAB"       前缀 "AB"   == 后缀 "AB"
        lps[7]=3  "ABABCABA"   前缀 "ABA"  == 后缀 "ABA"
        lps[8]=4  "ABABCABAB"  前缀 "ABAB" == 后缀 "ABAB"

【1.4】怎么用: 失配时 j = lps[j-1], 主串指针 i 【不动】

    若 text[i] != pat[j]:  j = lps[j-1]  (可能连续多次, 所以是 while)
    若 text[i] == pat[j]:  j += 1
    若 j == m:             匹配, 起点 = i - m + 1

    为什么对: 已知 pat[0..j-1] == text[i-j..i-1]; 取 L = lps[j-1], 则
              pat[0..L-1] == pat[j-L..j-1] == text[i-L..i-1]
             所以 text[i-L..i-1] 与 pat[0..L-1] 已匹配, 从 pat[L] 继续即可。i 无需回退。

    实测 trace: text="ABABABCABABABC", pat="ABABC", lps=[0,0,1,2,0]
        i=4 text[4]='A' 失配: j 4 -> lps[3] = 2     <- 主串指针没有回退!
        i=6 匹配完成, 起点 = 2

【1.5】lps 怎么算 —— "pattern 自己匹配自己"

    k = 当前已匹配的候选前缀长度
    for i in 1..m-1:
        while k > 0 and pat[i] != pat[k]:  k = lps[k-1]
        if pat[i] == pat[k]:               k += 1
        lps[i] = k

【1.6】为什么是 O(n+m) —— 摊还分析

    主串指针 i 每轮 +1, 单调不减              -> 外层共 n 次
    j 每次匹配成功 +1, 最多加到 m
    每次执行 while 都让 j 【严格减小】
    => while 的总迭代次数 <= j 的总增加量 <= n
    => 匹配阶段 O(n), 加预处理 O(m) = O(n+m)。
    实测(n≈2000): "大量失配" 1950 次, "全相同" 0 次, "无匹配" 1000 次 —— 都 <= n。

    注: 这和 LC 3(滑动窗口)、LC 55(跳跃游戏的 l 指针)是【同一个摊还论证】:
        每个指针只单向移动, 所以总移动次数有线性上界。


================================================================================
二、Boyer-Moore: 从右往左 + 两条规则
================================================================================

【2.1】为什么从右往左

    若 pattern 最后一个字符就对不上, 那前面全部字符都不用看了 -> 可以一次挪很远。
    这是 BM 相比 KMP 的实用优势: 最好 O(n/m)。

【2.2】规则一: 坏字符(bad character)

    失配时, 设文本里没对上的字符 c = text[s+j]:
        在 pattern【j 左侧】找 c 最右出现的位置 t  ->  shift_bad = j - t
        若 j 左侧不存在 c                        ->  shift_bad = j + 1
    含义: 滑得比这个少, 位置 s+j 处的 c 一定还是对不上 -> 可安全跳掉。

【2.3】规则二: 好后缀(good suffix)

    失配时右侧 pat[j+1..m-1] 已匹配, 称为"好后缀" S。考虑右移 d 格后仍可能匹配:
        shift_good = min {
            (j+1) - t   其中 pat[t..t+|S|-1] == S        (S 在左侧完整重现)
            m - v       其中 v 是 S 的最长【真后缀且等于 pattern 前缀】的长度
            m           (都不成立时, 整体挪过)
        }
    实测 pattern="EXAMPLE" -> gs = [6,6,6,6,6,6,1]
         pattern="ABABC"   -> gs = [5,5,5,5,1]

【2.4】两条规则怎么合并

    两条规则给出的都是"【至少】要滑这么多"(都是下界, 滑得更少一定对不上)。
    同时满足两个下界 => shift = max(shift_bad, shift_good)。

    实测 text="HERE IS A SIMPLE EXAMPLE", pattern="EXAMPLE":
        第1次 s=0   j=6 失配(文本 'S' vs 'E')  坏字符=7 好后缀=1 -> 滑移 7
        第2次 s=7   j=6 失配(文本 'P' vs 'E')  坏字符=2 好后缀=1 -> 滑移 2
        第3次 s=9   j=2 失配(文本 'I' vs 'A')  坏字符=3 好后缀=6 -> 滑移 6
        第4次 s=15  j=6 失配(文本 'P' vs 'E')  坏字符=2 好后缀=1 -> 滑移 2
        第5次 s=17  完全匹配
    注意第 3 次: 坏字符只给 3, 但好后缀给了 6 —— 这正是两条规则互补的体现。

【2.5】好后缀表的两种算法(本文件都实现了, 并交叉验证结果一致)

    (a) build_good_suffix_brute: 按定义枚举 d 并检查自洽性。O(m^2), 但显然正确。
        教学/验证时先写这个"慢但对"的版本当基准。
    (b) build_good_suffix_fast:  用 suffix[] + prefix[] 数组。O(m)。
        易错点: 记录 suffix[k] 必须放在 while 循环体内, 每延伸一步都记;
        若只在 while 结束后记一次, 会漏掉较短的后缀长度(我一开始就错在这里)。

【2.6】复杂度与一个诚实的观察

    预处理 O(m); 匹配最好 O(n/m), 最坏 O(n*m)。
    BM 的优势在【自然文本】(字符集大, 每次能跳过整段), 不在极端构造上。
    实测最坏用例(n=10^4, m=5000, 全 'a' 只在末尾失配): BM 反而最慢(0.085s vs KMP 0.0006s),
    因为"全 a"让它跳不动。面试时说清这一点会加分。


================================================================================
三、Rabin-Karp: 滚动哈希
================================================================================

把长度 m 的窗口看作 BASE 进制整数:
    H_i = s[i]*BASE^(m-1) + s[i+1]*BASE^(m-2) + ... + s[i+m-1]
窗口右移一格只需 O(1) 更新:
    H_i = ( (H_{i-1} - s[i-1]*BASE^(m-1)) * BASE + s[i+m-1] ) mod MOD
语义: 把最左边字符的高位砍掉, 整体左移一位, 再补上新字符。
哈希相等后【必须逐字符验证】, 防止哈希冲突。
期望 O(n+m); 最坏 O(n*m)。


================================================================================
四、选择建议
================================================================================

    - 面试: 暴力 -> KMP。KMP 是"必须能背写"的那个。
    - 工程: 直接用语言内置 find/indexOf (通常是 Two-Way 或 BM 变体)。
    - 多模式 / 防被卡: Rabin-Karp。


================================================================================
五、易错点
================================================================================

1. ★ KMP 的 j 回退是 while 不是 if ★ 一次失配可能要连续退多次。

2. ★ lps 的 while 条件是 k > 0, 不是 k >= 0 ★
   否则 lps[-1] 会取到末尾元素(Python 负下标静默绕回!)。
   这和 LC 26/80 踩过的坑是同一种。

3. ★ 空 needle 要返回 0 ★ 约定: 空串在任何位置都算匹配。

4. ★ 暴力循环上界是 n-m+1 ★ 写成 range(n) 会做无意义比较;
   n < m 时上界为负, range 自然为空 -> 返回 -1, 不需要特判。

5. ★ Rabin-Karp 哈希相等后必须逐字符验证 ★ 否则会被哈希冲突骗到。

6. ★ BM 的坏字符要取"j 左侧最近一次出现" ★ 用 bisect_left 找 "< j 的最大下标",
   不能直接拿 pattern 里最后一次出现的位置(那样可能算出非正滑移)。

7. ★ BM 的滑移必须 >= 1 ★ 否则可能死循环。

8. ★ gs[j] 的语义 ★ j = m-1(最后一个字符失配)时没有好后缀, 取 1。

复杂度: 暴力 O(n*m) / O(1);  KMP O(n+m) / O(m);
        Rabin-Karp 期望 O(n+m) / O(1);  Boyer-Moore 最好 O(n/m), 最坏 O(n*m) / O(m)。
"""

import bisect
import random
import time
from collections import defaultdict


# ============================================================================
# 1. 暴力(BF)
# ============================================================================
def strStr(haystack: str, needle: str) -> int:
    """主解: 暴力(BF)。O(n*m) 最坏, 但本题约束下够用, 且 Python 的切片比较在 C 层。"""
    n, m = len(haystack), len(needle)
    if m == 0:
        return 0
    for i in range(n - m + 1):          # 上界 n-m+1; n<m 时为空 -> 直接返回 -1
        if haystack[i:i + m] == needle:
            return i
    return -1


# ============================================================================
# 2. KMP
# ============================================================================
def build_lps(pattern: str) -> list[int]:
    """lps[i] = pattern[0..i] 中最长的『真前缀 == 真后缀』的长度。O(m)。

    构造过程就是"pattern 自己匹配自己": k 是当前候选前缀长度;
    相等则 k += 1, 否则按 lps 回退(与主匹配逻辑完全一致)。
    """
    m = len(pattern)
    lps = [0] * m
    k = 0
    for i in range(1, m):
        while k > 0 and pattern[i] != pattern[k]:
            k = lps[k - 1]              # 回退(是 while; 条件 k > 0 防负下标)
        if pattern[i] == pattern[k]:
            k += 1
        lps[i] = k
    return lps


def strStr_kmp(haystack: str, needle: str) -> int:
    """KMP: O(n+m)。主串指针永不回退, 失配时按 lps 跳 needle 指针。"""
    n, m = len(haystack), len(needle)
    if m == 0:
        return 0
    if m > n:
        return -1

    lps = build_lps(needle)
    j = 0                               # needle 已匹配的长度
    for i in range(n):
        while j > 0 and haystack[i] != needle[j]:
            j = lps[j - 1]              # ★ 主串指针 i 不动, 只退 j
        if haystack[i] == needle[j]:
            j += 1
        if j == m:
            return i - m + 1            # 匹配完成, 起始下标
    return -1


# ============================================================================
# 3. Boyer-Moore
# ============================================================================
def build_good_suffix_brute(pattern: str) -> list[int]:
    """好后缀滑移表(按定义直接枚举 d)。O(m^2) 预处理, 但显然正确。

    gs[j] = 在 pattern 下标 j 处失配时, 好后缀规则要求的最小滑移。
    对 d = 1,2,... 逐个尝试, 检查"挪 d 格后好后缀是否仍然自洽";
    第一个自洽的 d 就是答案(更小的 d 一定对不上)。
    """
    m = len(pattern)
    gs = [1] * m
    for j in range(m - 1):                # j = m-1 时无好后缀, 保持 1
        suffix = pattern[j + 1:]          # 好后缀 S
        k = len(suffix)
        answer = m
        for d in range(1, m + 1):
            u = j + 1 - d                 # 滑 d 格后, S 在 pattern 内的新起始下标
            ok = True
            for t in range(k):
                p = u + t
                if 0 <= p < m and pattern[p] != suffix[t]:
                    ok = False
                    break
            if ok:
                answer = d
                break
        gs[j] = answer
    return gs


def build_good_suffix_fast(pattern: str) -> list[int]:
    """好后缀滑移表(O(m) 版)。与 build_good_suffix_brute 结果完全一致(文件末尾有验证)。

    suffix[k] = 长度为 k 的后缀子串在 pattern 中【除自身外】最右出现的起始下标; 无则 -1
    prefix[k] = 长度为 k 的后缀子串是否同时也是 pattern 的前缀
    """
    m = len(pattern)
    suffix = [-1] * (m + 1)
    prefix = [False] * (m + 1)

    for i in range(m - 1):
        j = i
        k = 0
        while j >= 0 and pattern[j] == pattern[m - 1 - k]:
            j -= 1
            k += 1
            suffix[k] = j + 1        # ★ 每延伸一步都要记, 否则会漏掉较短的后缀长度
    for k in range(1, m):
        if pattern[:k] == pattern[m - k:]:
            prefix[k] = True

    gs = [1] * m
    for j in range(m - 1):
        k = m - 1 - j                # 好后缀长度
        if k > 0 and suffix[k] != -1:
            gs[j] = j + 1 - suffix[k]            # 好后缀在左侧完整重现
            continue
        gs[j] = m
        for r in range(k - 1, 0, -1):            # 退而求其次: 好后缀的后缀 == pattern 前缀
            if prefix[r]:
                gs[j] = m - r
                break
    return gs


def strStr_boyer_moore(haystack: str, needle: str,
                       use_good_suffix: bool = True) -> int:
    """Boyer-Moore: 从右往左比, 失配时 shift = max(坏字符规则, 好后缀规则)。

    use_good_suffix=False 时只启用坏字符规则(简化版), 便于对比两条规则的作用。
    """
    n, m = len(haystack), len(needle)
    if m == 0:
        return 0
    if m > n:
        return -1

    # 坏字符表: 每个字符在 needle 中出现的所有下标(升序), 便于二分找"< j 的最大下标"
    occurrences: dict[str, list[int]] = defaultdict(list)
    for i, ch in enumerate(needle):
        occurrences[ch].append(i)

    gs = build_good_suffix_fast(needle) if use_good_suffix else None

    s = 0
    while s <= n - m:
        j = m - 1
        while j >= 0 and needle[j] == haystack[s + j]:
            j -= 1
        if j < 0:
            return s                            # 完全匹配

        # --- 坏字符规则 ---
        bad_char = haystack[s + j]
        lst = occurrences.get(bad_char, [])
        pos = bisect.bisect_left(lst, j) - 1    # j 左侧最右出现位置
        shift_bad = (j - lst[pos]) if pos >= 0 else (j + 1)

        # --- 好后缀规则 ---
        shift_good = gs[j] if use_good_suffix else 1

        s += max(shift_bad, shift_good)             # 两条下界取较大者
    return -1


# ============================================================================
# 4. Rabin-Karp
# ============================================================================
def strStr_rabin_karp(haystack: str, needle: str) -> int:
    """Rabin-Karp: 滚动哈希, 期望 O(n+m)。即"用 hash 做"的那条路线。"""
    n, m = len(haystack), len(needle)
    if m == 0:
        return 0
    if m > n:
        return -1

    BASE, MOD = 131, (1 << 61) - 1      # 大质数模数, 减少冲突

    h_pat = h_win = 0
    power = 1                           # BASE^(m-1) mod MOD
    for i in range(m):
        h_pat = (h_pat * BASE + ord(needle[i])) % MOD
        h_win = (h_win * BASE + ord(haystack[i])) % MOD
        if i < m - 1:
            power = power * BASE % MOD

    if h_win == h_pat and haystack[:m] == needle:
        return 0

    for i in range(1, n - m + 1):
        # 滚动: 去掉最高位(最左字符), 左移一位, 补上新字符
        h_win = ((h_win - ord(haystack[i - 1]) * power) * BASE
                 + ord(haystack[i + m - 1])) % MOD
        if h_win == h_pat and haystack[i:i + m] == needle:   # 必须逐字符验证
            return i
    return -1


def strStr_builtin(haystack: str, needle: str) -> int:
    """工程写法: Python 内置 str.find。C 实现(CPython 用 Two-Way 算法), 最坏 O(n+m)。"""
    return haystack.find(needle)


# ============================================================================
# 演示辅助
# ============================================================================
def _show_lps_construction(pattern: str) -> None:
    """打印 lps 的逐步构造过程。"""
    m = len(pattern)
    lps = [0] * m
    k = 0
    print(f"  pattern = {pattern!r}")
    for i in range(1, m):
        actions = []
        while k > 0 and pattern[i] != pattern[k]:
            actions.append(
                f"pat[{i}]={pattern[i]!r}!=pat[{k}]={pattern[k]!r} => k=lps[{k - 1}]={lps[k - 1]}")
            k = lps[k - 1]
        if pattern[i] == pattern[k]:
            actions.append(f"pat[{i}]={pattern[i]!r}==pat[{k}]={pattern[k]!r} => k={k + 1}")
            k += 1
        else:
            actions.append("不等, k 保持 0")
        lps[i] = k
        print(f"    i={i:<2} " + " ; ".join(actions) + f"   -> lps[{i}]={lps[i]}")
    print(f"  lps = {lps}")
    for i, v in enumerate(lps):
        if v:
            print(f"    lps[{i}]={v}: {pattern[:i + 1]!r} 的最长公共前后缀 = {pattern[:v]!r}")


def _show_kmp_trace(text: str, pattern: str) -> None:
    """打印 KMP 的匹配过程, 突出"主串指针不回退"。"""
    lps = build_lps(pattern)
    print(f"  text={text!r}  pattern={pattern!r}  lps={lps}")
    j = 0
    for i in range(len(text)):
        action = ""
        while j > 0 and text[i] != pattern[j]:
            action += f"失配: j {j} -> lps[{j - 1}] = {lps[j - 1]}   "
            j = lps[j - 1]
        if text[i] == pattern[j]:
            j += 1
            action += f"匹配, j={j}"
        print(f"    i={i:<2} text[{i}]={text[i]!r}  {action}")
        if j == len(pattern):
            print(f"    => 匹配成功, 起点 = {i - len(pattern) + 1}")
            return
    print("    => 未找到")


def _show_bm_trace(text: str, pattern: str) -> None:
    """打印 BM 的匹配过程, 展示两条规则各自给出多少滑移。"""
    n, m = len(text), len(pattern)
    occurrences: dict[str, list[int]] = defaultdict(list)
    for i, ch in enumerate(pattern):
        occurrences[ch].append(i)
    gs = build_good_suffix_fast(pattern)
    print(f"  text={text!r}")
    print(f"  pattern={pattern!r}  gs={gs}")
    s = 0
    step = 0
    while s <= n - m:
        step += 1
        j = m - 1
        while j >= 0 and pattern[j] == text[s + j]:
            j -= 1
        if j < 0:
            print(f"    第{step}次: 对齐 s={s} -> 完全匹配, 起点 {s}")
            return
        c = text[s + j]
        lst = occurrences.get(c, [])
        pos = bisect.bisect_left(lst, j) - 1
        shift_bad = (j - lst[pos]) if pos >= 0 else (j + 1)
        shift_good = gs[j]
        print(f"    第{step}次: 对齐 s={s:<3} 在 j={j} 失配"
              f"(文本 {c!r} vs 模式 {pattern[j]!r})   "
              f"坏字符={shift_bad} 好后缀={shift_good} -> 滑移 {max(shift_bad, shift_good)}")
        s += max(shift_bad, shift_good)
    print("    => 未找到")


if __name__ == "__main__":
    # (haystack, needle, 期望)
    tests = [
        ("sadbutsad", "sad", 0),            # 官方示例 1
        ("leetcode", "leeto", -1),          # 官方示例 2
        ("a", "a", 0),
        ("abc", "c", 2),
        ("abc", "abcd", -1),                # needle 比 haystack 长
        ("mississippi", "issip", 4),
        ("aaaaa", "aaa", 0),                # 重复字符
        ("abababc", "ababc", 2),            # 需要 KMP 的跳转能力
        ("ABABABCABABABC", "ABABC", 2),
        ("", "", 0),                        # 空 needle 约定返回 0
        ("a", "", 0),
        ("", "a", -1),
        ("aabaaab", "aabaaab", 0),
        ("xyz", "z", 2),
    ]

    candidates = [
        strStr,
        strStr_kmp,
        strStr_boyer_moore,
        strStr_rabin_karp,
        strStr_builtin,
    ]

    all_ok = True
    print("=" * 78)
    print("一、样例: 五种实现")
    print("=" * 78)
    for func in candidates:
        print(f"  --- {func.__name__} ---")
        for h, nd, want in tests:
            got = func(h, nd)
            ok = got == want
            all_ok &= ok
            print(f"  [{'OK ' if ok else 'FAIL'}] {h!r:<18} {nd!r:<10} -> {got:<4} (期望 {want})")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("二、模糊测试: 20000 组随机(字母表只用 a,b, 容易触发部分匹配)")
    print("=" * 78)
    random.seed(28)
    for name, fn in (
        ("暴力", strStr),
        ("KMP", strStr_kmp),
        ("BM(仅坏字符)", lambda t, p: strStr_boyer_moore(t, p, use_good_suffix=False)),
        ("BM(坏字符+好后缀)", strStr_boyer_moore),
        ("Rabin-Karp", strStr_rabin_karp),
    ):
        bad = 0
        first_bad = None
        for _ in range(20000):
            h = "".join(random.choice("ab") for _ in range(random.randint(0, 20)))
            nd = "".join(random.choice("ab") for _ in range(random.randint(0, 8)))
            want = strStr_builtin(h, nd)
            if fn(h, nd) != want:
                bad += 1
                if first_bad is None:
                    first_bad = (h, nd, fn(h, nd), want)
        print(f"  {name:<20} 错 {bad:>3}" + ("" if not first_bad else f"   首个 {first_bad}"))
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("三、好后缀表: 暴力版 O(m^2) vs 快速版 O(m) —— 必须一致")
    print("=" * 78)
    sample_patterns = [
        "ABAB", "ABABC", "AABAAAB", "abcabcd", "aaaa",
        "ABCDABD", "EXAMPLE", "GCATCGCAGAGAGTATACAGTACG",
    ]
    gs_same = True
    for p in sample_patterns:
        a, b = build_good_suffix_brute(p), build_good_suffix_fast(p)
        same = a == b
        gs_same &= same
        print(f"  {p!r:<30} brute={a}")
        print(f"  {'':<30} fast ={b}   {'一致' if same else '❌ 不一致'}")
    all_ok &= gs_same
    print(f"  => 全部一致: {gs_same}")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("四、KMP 的 lps 构造逐步")
    print("=" * 78)
    _show_lps_construction("ABABCABAB")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("五、KMP 匹配 trace(注意主串指针 i 从不回退)")
    print("=" * 78)
    _show_kmp_trace("ABABABCABABABC", "ABABC")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("六、KMP 的摊还分析: 统计 while 总迭代次数(应 <= n)")
    print("=" * 78)
    for desc, (t, p) in {
        "大量失配": ("a" * 2000 + "b", "a" * 50 + "b"),
        "全相同": ("a" * 2000, "a" * 50),
        "无匹配": ("ab" * 1000, "aab"),
    }.items():
        lps = build_lps(p)
        j = 0
        iter_count = 0
        for i in range(len(t)):
            while j > 0 and t[i] != p[j]:
                j = lps[j - 1]
                iter_count += 1
            if t[i] == p[j]:
                j += 1
            if j == len(p):
                break
        print(f"  {desc:<10} n={len(t):<5} m={len(p):<4} while 迭代 {iter_count:>5} 次"
              f"   (n = {len(t)}, j 只减不增地回落)")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("七、BM 的两条规则各自给出多少滑移")
    print("=" * 78)
    for p in ("EXAMPLE", "ABABC"):
        gs = build_good_suffix_fast(p)
        print(f"  pattern={p!r}  m={len(p)}  好后缀表 gs={gs}")
        for j in range(len(p)):
            print(f"    j={j}: 好后缀 = {p[j + 1:]!r:<10} -> 好后缀规则至少滑 {gs[j]}")
        occ = defaultdict(list)
        for i, ch in enumerate(p):
            occ[ch].append(i)
        print(f"    坏字符表: {dict(occ)}")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("八、BM 匹配 trace")
    print("=" * 78)
    _show_bm_trace("HERE IS A SIMPLE EXAMPLE", "EXAMPLE")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("九、Rabin-Karp 滚动哈希: haystack='abababc', needle='ababc'")
    print("=" * 78)
    h, nd = "abababc", "ababc"
    m = len(nd)
    h_pat = 0
    for ch in nd:
        h_pat = (h_pat * 131 + ord(ch)) % ((1 << 61) - 1)
    print(f"  needle={nd!r} 的哈希 = {h_pat}")
    for i in range(len(h) - m + 1):
        win = h[i:i + m]
        hw = 0
        for ch in win:
            hw = (hw * 131 + ord(ch)) % ((1 << 61) - 1)
        mark = "  <- 命中, 再逐字符验证" if hw == h_pat else ""
        print(f"    窗口 i={i} {win!r}  哈希={hw}{mark}")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("十、最坏情况耗时 (n=10^4, m=5000, 全 a 只在末尾失配)")
    print("=" * 78)
    big_h = "a" * 10000
    big_nd = "a" * 5000 + "b"
    for name, fn in (
        ("暴力", strStr),
        ("KMP", strStr_kmp),
        ("BM", strStr_boyer_moore),
        ("Rabin-Karp", strStr_rabin_karp),
        ("内置 find", strStr_builtin),
    ):
        t0 = time.perf_counter()
        r = fn(big_h, big_nd)
        t1 = time.perf_counter()
        print(f"  {name:<12} 结果={r:<4} 耗时 {t1 - t0:8.4f}s")
    print("  说明: 这个用例是「全 a 后缀才失配」, 对 BM 最不友好(跳不动);")
    print("        实际文本上 BM 通常明显更快(能跳过整段)。")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
