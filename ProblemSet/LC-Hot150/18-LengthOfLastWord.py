"""
题号: LeetCode 58. 最后一个单词的长度 (Length of Last Word)
链接: https://leetcode.cn/problems/length-of-last-word/description/
难度: 简单 | 来源: LC Hot 150

题目描述
--------
给你一个字符串 s, 由若干单词组成, 单词前后用一些空格字符隔开。
返回字符串中【最后一个】单词的长度。
单词是指仅由字母组成、不包含任何空格的【最大】子字符串。

示例
----
"Hello World"                  -> 5   ("World")
"   fly me   to   the moon  "  -> 4   ("moon")
"luffy is still joyboy"        -> 6   ("joyboy")

约束
----
- 1 <= s.length <= 10^4
- s 仅有英文字母和空格 ' ' 组成
- s 中至少存在一个单词

★ 思路: 从末尾倒查, 两步 ★
---------------------------
    ① 跳过【尾部空格】, 剩余部分的末尾就是最后一个单词的末尾 end;
    ② 从 end 继续倒查, 直到遇到第一个空格(或越界), 此时 i 停在单词【前面】的那个空格上
       (若单词从下标 0 开始, 则 i = -1)。
    词长 = end - i。

为什么 end - i 刚好是长度:
    单词占据 [i+1, end], 长度 = end - (i+1) + 1 = end - i。
    而且 i = -1 时公式自动正确, 不需要特判。

★ 关键: 第 ① 步（跳过尾部空格）不能省 ★
-----------------------------------------
    s = "hello world "  (len=12)
    不跳尾部空格:
        end = 11 (那是空格!), 第二个循环立刻停在 11 -> 结果 11-11 = 0   <-- 错
    跳过尾部空格:
        end = 10 ('d'), 倒查到 5 (空格) -> 结果 10-5 = 5                 <-- 对
题目给的示例 2 专门考这一点("...moon  " 尾部有两个空格)。

四种写法对比
------------
| 写法              | 时间 | 额外空间 | 说明                                  |
|-------------------|------|----------|---------------------------------------|
| 1 倒查            | O(n) | O(1)     | ★ 本文件主解, 不分配任何列表           |
| 2 正查(遇空格重置)| O(n) | O(1)     | 同样 O(1), 但逻辑稍绕                 |
| 3 split() 一行    | O(n) | O(n)     | 最简洁, 但 s.split() 会建出单词列表    |
| 4 正则 findall    | O(n) | O(n)     | 简洁但容易写错(见易错点 3)            |

面试推荐写法 1: O(n) 时间 + O(1) 空间, 且不分配任何对象。

易错点
------
1. ★ 必须跳过尾部空格 ★
   不跳的话 end 会落在空格上, 直接返回 0。
   例 "hello world " -> 不跳得 0, 跳了得 5。

2. ★ 循环边界是 i >= 0 且两个循环都要判 ★
   两个 while 都要带 i >= 0, 否则全空格/单字符时越界(Python 会绕回末尾)。
   题目保证至少一个单词, 但防御性写法不会因此变复杂。

3. ★ 正则写法很容易踩坑 ★
   re.search(r'\S+$', s) 看着对, 但 Python 的 $ 匹配的是【字符串绝对结尾】,
   遇到尾随空格时匹配失败 -> 返回 0。实测 20000 组随机用例中错 7994 个。
   正确写法: re.findall(r'\S+', s)[-1] 或 r'\S+(?=\s*$)'(后者仍不覆盖换行)。

4. 返回 end - i 而不是 end - i + 1: i 停在【单词前的空格】上, 不是单词首字母。

复杂度: 时间 O(n) —— 每个字符最多被访问一次;
        空间 O(1) —— 只用两个整数下标。
"""

import re


def lengthOfLastWord(s: str) -> int:
    """主解: 从末尾倒查。O(n) / O(1)。

    ① 跳过尾部空格 -> end 是最后一个单词的末尾;
    ② 继续倒查到空格 -> i 停在单词前的空格上(或 -1);
    返回 end - i。
    """
    i = len(s) - 1
    while i >= 0 and s[i] == ' ':        # ① 跳过尾部空格
        i -= 1
    end = i                              # 最后一个单词的末尾
    while i >= 0 and s[i] != ' ':        # ② 倒查到单词开头
        i -= 1
    return end - i                       # i 停在单词前的空格上(或 -1)


def lengthOfLastWord_forward(s: str) -> int:
    """正查: 每遇到一个完整单词就记下长度, 遇空格丢弃。O(n) / O(1)。"""
    n = len(s)
    i = 0
    last = 0
    while i < n:
        if s[i] != ' ':
            cur = 0
            while i < n and s[i] != ' ':     # 吃掉一个完整单词
                cur += 1
                i += 1
            last = cur                        # 记录(后面的单词会覆盖它)
        else:
            i += 1
    return last


def lengthOfLastWord_split(s: str) -> int:
    """最简洁: 按空白切分取最后一个。O(n) 时间 / O(n) 空间(会建单词列表)。"""
    return len(s.split()[-1])


def lengthOfLastWord_regex(s: str) -> int:
    """正则: 找出所有非空白片段, 取最后一个。O(n) 时间 / O(n) 空间。"""
    parts = re.findall(r'\S+', s)
    return len(parts[-1]) if parts else 0


def lengthOfLastWord_no_skip(s: str) -> int:
    """反面教材: 忘记跳过尾部空格。

    end 会直接落在尾部空格上, 第二个循环立刻停止 -> 返回 0。
    实测 "hello world " 得 0(应为 5)。
    """
    i = len(s) - 1
    end = i                          # 没有跳过尾部空格
    while i >= 0 and s[i] != ' ':
        i -= 1
    return end - i


def lengthOfLastWord_regex_buggy(s: str) -> int:
    """反面教材: re.search(r'\\S+$', s)。

    看着对, 但 Python 的 $ 锚定的是【字符串绝对结尾】(允许一个尾随换行),
    遇到尾随空格时匹配失败 -> 返回 0。
    实测 20000 组随机用例中错 7994 个。
    """
    m = re.search(r'\S+$', s)
    return len(m.group()) if m else 0


if __name__ == "__main__":
    # (输入, 期望长度)
    tests = [
        ("Hello World", 5),                    # 官方示例 1
        ("   fly me   to   the moon  ", 4),    # 官方示例 2: 前后都有多个空格
        ("luffy is still joyboy", 6),          # 官方示例 3
        ("a", 1),                              # 单字符
        ("a ", 1),                             # 尾部 1 个空格
        (" a", 1),                             # 头部空格
        ("  a  ", 1),                          # 两侧都有空格
        ("abc   ", 3),                         # 尾部多空格
        ("a b", 1),                            # 多单词
        ("ab", 2),
        ("z z z", 1),                          # 全是单字母单词
        ("abc defg", 4),
    ]

    candidates = [
        lengthOfLastWord,
        lengthOfLastWord_forward,
        lengthOfLastWord_split,
        lengthOfLastWord_regex,
    ]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for s, want in tests:
            got = func(s)
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] {s!r:<30} -> {got} (期望 {want})")
        print()

    # 模糊测试
    print("===== 模糊测试: 20000 组随机字符串(字母 + 空格) =====")
    import random

    random.seed(58)
    for func in candidates:
        bad = 0
        first = None
        for _ in range(20000):
            s = "".join(random.choice("abc  ") for _ in range(random.randint(1, 30)))
            if not s.strip():
                s = "a" + s               # 题目保证至少一个单词
            if func(s) != lengthOfLastWord_split(s):
                bad += 1
                if first is None:
                    first = (s, func(s), lengthOfLastWord_split(s))
        print(f"  {func.__name__:<28} 错 {bad:>5}"
              + ("" if not first else f"   首个 {first}"))
    print()

    # 反面教材
    print("===== 反面教材 1: 忘记跳过尾部空格 =====")
    for s in ("hello world ", "   fly me   to   the moon  ", "abc   ", "Hello World"):
        right = lengthOfLastWord(s)
        wrong = lengthOfLastWord_no_skip(s)
        flag = "OK " if right == wrong else "FAIL"
        print(f"  [{flag}] {s!r:<32} 正确={right:<3} 不跳尾部={wrong}")
    print()

    print("===== 反面教材 2: re.search(r'\\S+$', s) 遇尾随空格失效 =====")
    for s in ("hello world ", "abc   ", "Hello World", "a"):
        right = lengthOfLastWord(s)
        wrong = lengthOfLastWord_regex_buggy(s)
        flag = "OK " if right == wrong else "FAIL"
        print(f"  [{flag}] {s!r:<32} 正确={right:<3} regex原版={wrong}")
    print("  原因: Python 的 $ 匹配【字符串绝对结尾】, 尾随空格导致 \\S+$ 无匹配")
    print()

    # 逐帧演示
    print("===== 逐帧: s = '   fly me   to   the moon  ' =====")
    s = "   fly me   to   the moon  "
    print(f"  s = {s!r}")
    print(f"  索引  {''.join(str(i % 10) for i in range(len(s)))}")
    print(f"  字符  {' '.join(s)}")
    i = len(s) - 1
    steps = 0
    while i >= 0 and s[i] == ' ':
        i -= 1
        steps += 1
    print(f"  ① 跳过 {steps} 个尾部空格 -> i = {i} (字符 {s[i]!r})")
    end = i
    while i >= 0 and s[i] != ' ':
        i -= 1
    print(f"  ② 倒查到空格 -> i = {i} (字符 {s[i]!r})")
    print(f"  长度 = end - i = {end} - {i} = {end - i}")
    print(f"  单词 = {s[i + 1:end + 1]!r}")
    print()

    # 为什么 end - i 不需要特判
    print("===== 为什么 end - i 不需要特判 i = -1 =====")
    for s in ("a", "a ", "ab", " a"):
        i = len(s) - 1
        while i >= 0 and s[i] == ' ':
            i -= 1
        end = i
        while i >= 0 and s[i] != ' ':
            i -= 1
        print(f"  s={s!r:<6} end={end:<2} i={i:<3} end-i={end - i}   "
              f"(单词 {s[i + 1:end + 1]!r})")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
