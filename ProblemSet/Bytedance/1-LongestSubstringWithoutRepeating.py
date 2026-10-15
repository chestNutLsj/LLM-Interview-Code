"""
题号: LCR 016 / LeetCode 3. 无重复字符的最长子串 (Longest Substring Without Repeating Characters)
链接: https://leetcode.cn/problems/longest-substring-without-repeating-characters/description/
难度: 中等 | 来源: Bytedance 秋招练习 (字节高频题)

题目描述
--------
给定一个字符串 s，请你找出其中不含有重复字符的最长子串的长度。

示例
----
示例 1:
    输入: s = "abcabcbb"
    输出: 3
    解释: 因为无重复字符的最长子串是 "abc"，所以其长度为 3。

示例 2:
    输入: s = "bbbbb"
    输出: 1
    解释: 因为无重复字符的最长子串是 "b"，所以其长度为 1。

示例 3:
    输入: s = "pwwkew"
    输出: 3
    解释: 因为无重复字符的最长子串是 "wke"，所以其长度为 3。
         请注意，你的答案必须是子串的长度，"pwke" 是一个子序列，不是子串。

约束
----
- 0 <= s.length <= 5 * 10^4
- s 由英文字母、数字、符号和空格组成

常用解法: 滑动窗口 (双指针 + 哈希表) / 哈希表记录字符最近出现位置
本文件实现: 滑动窗口-集合版 (set 版)，O(n)

思路(面试版)
------------
不变式: 窗口 [l, r] 内恒无重复字符。
- 右指针 r 每步右移一个位置，吃进一个新字符 s[r]。
- 若 s[r] 不在集合里 -> 直接加入，窗口依然合法，更新答案。
- 若 s[r] 已在集合里 -> 冲突只可能是新来的 s[r] 引起(窗口原来合法)，
  从左边逐个吐出字符: 删除 s[l] 并把 l 右移，直到 s[r] 不在集合里。
  注意: 重复字符可能在窗口中间(如 "bacad" 的第二个 'a' 重复的是下标 1
  的 'a')，所以要 while 一直吐，不能只吐一次。
- 每轮结束时窗口必然合法，统一用 r - l + 1 更新答案。

复杂度: 时间 O(n)(每个字符进集合一次、被删至多一次, 均摊 O(1) 每步);
        空间 O(min(n, 字符集大小))。s 由英文字母、数字、符号和空格组成。
"""


def lengthOfLongestSubstring(s: str) -> int:
    seen = set()  # 记录当前窗口 [l, r] 内的字符 (窗口内无重复, 所以 set 够用)
    l = 0         # 左指针
    ans = 0       # 历史最大窗口长度

    for r, ch in enumerate(s):
        # 收缩: 新字符和窗口内某字符重复, 从左边吐, 直到窗口重新合法
        while ch in seen:
            seen.remove(s[l])
            l += 1
        # 扩展: 吃进新字符
        seen.add(ch)
        # 此时窗口 [l, r] 必然无重复, 统一更新答案
        ans = max(ans, r - l + 1)

    return ans


if __name__ == "__main__":
    tests = [
        ("abcabcbb", 3),
        ("bbbbb", 1),
        ("pwwkew", 3),
        ("", 0),
        (" ", 1),
        ("au", 2),
        ("dvdf", 3),
    ]
    all_ok = True
    for s, expected in tests:
        got = lengthOfLongestSubstring(s)
        status = "OK " if got == expected else "FAIL"
        all_ok &= got == expected
        print(f"[{status}] s={s!r:<12} expected={expected}, got={got}")
    print("ALL PASSED" if all_ok else "SOME FAILED")
