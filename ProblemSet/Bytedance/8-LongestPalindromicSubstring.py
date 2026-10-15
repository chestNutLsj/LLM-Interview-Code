"""
题号: LeetCode 5. 最长回文子串 (Longest Palindromic Substring)
链接: https://leetcode.cn/problems/longest-palindromic-substring/description/
难度: 中等 | 来源: Bytedance 秋招练习 (字节高频题)

题目描述
--------
给你一个字符串 s，找到 s 中最长的回文子串。

示例
----
示例 1:
    输入: s = "babad"
    输出: "bab"
    解释: "aba" 同样是符合题意的答案。

示例 2:
    输入: s = "cbbd"
    输出: "bb"

约束
----
- 1 <= s.length <= 1000
- s 仅由数字和英文字母组成

备注
----
- 回文 = 正读反读相同 (镜像对称)。核心性质: 回文去掉首尾字符仍是回文。
- n = 1000: O(n^2) = 10^6 可行; O(n^3) 枚举所有子串再判定约 10^9 不可行。
- 常见解法:
  1. 中心扩展: 2n-1 个中心(单字符 n 个 + 双字符 n-1 个)向两边扩, O(n^2)/O(1);
  2. 区间 DP: dp[i][j] 表示 s[i..j] 是否回文, 由 dp[i+1][j-1] 转移, O(n^2)/O(n^2);
  3. Manacher: O(n), 竞赛向, 面试一般不要求手写。

本文件实现: 中心扩展, O(n^2) 时间 / O(1) 空间

思路(面试版)
------------
- 回文必有中心, 且中心只有 2n-1 个:
    奇数长度回文: 中心是单个字符 s[i], 共 n 个;
    偶数长度回文: 中心在两个相邻字符之间 (i, i+1), 共 n-1 个。
- 对每个中心用双指针向两边扩: 相等就继续, 失配或越界就停。
  正确性: 同一个中心上, 半径 r 不是回文 => 更大半径也一定不是
  (失配的那对字符会被包在内部), 所以可以提前终止。
- 沿途维护 (best_start, best_len), 返回切片。
- 为什么不能用第 1 题那种滑动窗口: 回文性质没有跨窗口的单调性,
  收缩左端并不保证恢复合法 (反例: "abca" 收缩不成, "abcb" 收缩反而成了)。
- 复杂度: 2n-1 个中心, 每个最坏扩 O(n) -> O(n^2) 时间; 只用两个指针 -> O(1) 空间。
  最坏例子 s = "aaaa...a" (每个中心都扩到底), n=1000 时约 2*10^6 次比较。
"""


def longestPalindrome(s: str) -> str:
    n = len(s)
    if n < 2:
        return s

    best_start, best_len = 0, 1  # 单个字符本身就是回文, 长度至少 1

    def expand(l: int, r: int) -> None:
        """从 (l, r) 向两边扩, 直到失配或越界; 用闭包更新最优解。

        奇数中心传 (i, i), 偶数中心传 (i, i+1), 奇偶共用一套逻辑。
        循环结束时 [l+1, r-1] 就是本次找到的最长回文。
        """
        nonlocal best_start, best_len
        while l >= 0 and r < n and s[l] == s[r]:
            l -= 1
            r += 1
        cur_len = r - l - 1
        if cur_len > best_len:
            best_len = cur_len
            best_start = l + 1

    for i in range(n):
        expand(i, i)      # 奇数中心
        expand(i, i + 1)  # 偶数中心 (i+1 越界时自动得到长度 0, 无副作用)

    return s[best_start:best_start + best_len]


def _is_palindrome(t: str) -> bool:
    return t == t[::-1]


def _brute_len(s: str) -> int:
    """独立 O(n^3) 暴力: 返回最长回文子串的长度, 用于测试交叉验证。"""
    n = len(s)
    best = 0
    for i in range(n):
        for j in range(i, n):
            if j - i + 1 > best and _is_palindrome(s[i:j + 1]):
                best = j - i + 1
    return best


if __name__ == "__main__":
    fixed = [
        ("babad", 3),   # "bab" 或 "aba" 均可, 只校验长度与合法性
        ("cbbd", 2),
        ("a", 1),
        ("ac", 1),
        ("abb", 2),
        ("aaaa", 4),
        ("ab", 1),
    ]
    extra = [
        "abcba",
        "abacdfgdcaba",
        "forgeeksskeegfor",
        "x" * 50 + "y",
        "a" * 100,
    ]
    all_ok = True
    for s, expected_len in fixed + [(t, _brute_len(t)) for t in extra]:
        got = longestPalindrome(s)
        ok = (isinstance(got, str)
              and len(got) == expected_len
              and _is_palindrome(got)
              and got in s)          # 必须是 s 的子串
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] s[:20]={s[:20]!r:<24} len={len(s):>3} "
              f"expected_len={expected_len} got={got!r}")
    print("ALL PASSED" if all_ok else "SOME FAILED")
