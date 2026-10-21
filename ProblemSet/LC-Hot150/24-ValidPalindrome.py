"""
题号: LeetCode 125. 验证回文串 (Valid Palindrome)
链接: https://leetcode.cn/problems/valid-palindrome/description/
难度: 简单 | 来源: LC Hot 150

题目描述
--------
如果在将所有大写字符转换为小写字符、并移除所有非字母数字字符之后,
短语正着读和反着读都一样, 则可以认为该短语是一个【回文串】。
字母和数字都属于字母数字字符。
给你一个字符串 s, 如果它是回文串返回 true, 否则返回 false。

示例
----
"A man, a plan, a canal: Panama"   -> true    ("amanaplanacanalpanama")
"race a car"                       -> false   ("raceacar")
" "                                -> true    (清洗后是空串, 空串算回文)

约束
----
- 1 <= s.length <= 2 * 10^5
- s 仅由可打印的 ASCII 字符组成

★ 你的算法完全正确, 但"暴力就是最优解"这个判断要修正 ★
--------------------------------------------------------
你的方案: ① 清洗(去非字母数字 + 转小写) ② 相向双指针验证。
算法【完全正确】(20000 组随机用例 0 错误), 而且双指针这个选择也是最合适的。

但它的【额外空间是 O(n)】——清洗那一步构造了一个新列表/新字符串。
而最优解可以做到【O(1) 额外空间】: 不做预处理, 在双指针移动时【就地跳过】非字母数字字符。

| 写法                          | 时间  | 额外空间 | 说明                       |
|-------------------------------|-------|----------|----------------------------|
| 1 先清洗 + 双指针(你的)       | O(n)  | O(n)     | 最直观                     |
| 1b 清洗后比较 s == s[::-1]    | O(n)  | O(n)     | 最短(2 行), 但同样 O(n) 空间|
| 1c filter(str.isalnum, s)     | O(n)  | O(n)     | 同上                       |
| 2 原地跳过 + 双指针           | O(n)  | **O(1)** | ★ 最优                      |

注意 Python 的 str 不可变, 所以这里的 "O(1)" 是指【不新建任何字符串/列表】;
我们只【读】s, 用两个整数下标, 所以是真正的 O(1)(不像 C++ 需要原地改写)。

★ 为什么"先构造"是可以省掉的 ★
--------------------------------
因为题目要的是"忽略某些字符后比较", 而不是"生成过滤后的字符串"。
**忽略 = 跳过, 不需要真的删掉。** 所以在双指针推进时加两个内层 while 即可。

    while l < r and not s[l].isalnum(): l += 1
    while l < r and not s[r].isalnum(): r -= 1
    if s[l].lower() != s[r].lower(): return False
    l += 1; r -= 1

这是同一类题的通用优化思路:
| 题                        | "先构造中间结果"的做法 | O(1) 空间的做法          |
|---------------------------|------------------------|--------------------------|
| 58 最后一个单词的长度     | split() 取最后一个     | 末尾倒查                 |
| 151 反转字符串中的单词    | split() + join         | 三步反转(算法 O(1))      |
| 125 验证回文串(本题)      | 先清洗再比             | 双指针原地跳过           |

共同点: 都是「先构造中间结果」vs「边扫边跳过」。
**只要题目允许"忽略"某些字符/部分, 通常就能省掉预处理的 O(n) 空间。**

易错点
------
1. ★ 清洗后可能是空串, 应返回 true ★
   例如 " " 或 ".,"。两个指针写法天然正确(l 与 r 相遇就退出循环),
   但如果你在清洗后写了 `if not cleaned: return False` 就错了。

2. ★ 比较用 s[l].lower() != s[r].lower() ★
   逐字符转小写, 不要先把整串转小写(那样又多了 O(n) 空间)。

3. ★ 两个内层 while 都要带 l < r 条件 ★
   否则遇到 "..." 这种全非字母数字的串会越界。

4. ★ isalnum() 对 Unicode 也返回 True ★
   '中'.isalnum() == True, '١'(阿拉伯数字).isalnum() == True。
   本题约束是"仅可打印 ASCII", 所以安全; 若要严格只认 ASCII, 应写
       ch.isascii() and ch.isalnum()
   或 'a'<=ch<='z' or 'A'<=ch<='Z' or '0'<=ch<='9'

5. ★ 数字也要比较 ★ "0P" -> false, "1a2" -> false。

复杂度: 时间 O(n) —— 每个字符最多被访问常数次;
        空间 O(1) —— 只用两个下标(写法 2); 写法 1 为 O(n)。
"""


def isPalindrome(s: str) -> bool:
    """主解: 相向双指针 + 原地跳过非字母数字。O(n) / O(1) 额外空间。"""
    l, r = 0, len(s) - 1
    while l < r:
        # 左侧跳过非字母数字
        while l < r and not s[l].isalnum():
            l += 1
        # 右侧跳过非字母数字
        while l < r and not s[r].isalnum():
            r -= 1
        # 逐字符转小写比较, 避免额外构造小写副本
        if s[l].lower() != s[r].lower():
            return False
        l += 1
        r -= 1
    return True


def isPalindrome_clean(s: str) -> bool:
    """写法 1(先清洗 + 双指针)。正确, 但额外空间 O(n)。

    这是最容易想到、也最好写的版本; 面试可以先写它再优化。
    """
    cleaned = [ch.lower() for ch in s if ch.isalnum()]
    l, r = 0, len(cleaned) - 1
    while l < r:
        if cleaned[l] != cleaned[r]:
            return False
        l += 1
        r -= 1
    return True


def isPalindrome_slice(s: str) -> bool:
    """写法 1b: 清洗后直接与反向串比较。两行, 但同样是 O(n) 空间。"""
    cleaned = "".join(ch.lower() for ch in s if ch.isalnum())
    return cleaned == cleaned[::-1]


def isPalindrome_filter(s: str) -> bool:
    """写法 1c: 用 filter + str.isalnum 清洗。O(n) 空间。"""
    cleaned = "".join(filter(str.isalnum, s)).lower()
    return cleaned == cleaned[::-1]


def isPalindrome_ascii_only(s: str) -> bool:
    """变体: 严格只认 ASCII 字母数字(不依赖 isalnum 的 Unicode 行为)。O(n) / O(1)。"""
    def ok(ch: str) -> bool:
        return ch.isascii() and ch.isalnum()

    l, r = 0, len(s) - 1
    while l < r:
        while l < r and not ok(s[l]):
            l += 1
        while l < r and not ok(s[r]):
            r -= 1
        if s[l].lower() != s[r].lower():
            return False
        l += 1
        r -= 1
    return True


def _clean_str(s: str) -> str:
    """辅助: 返回清洗后的串, 用于演示与对照。"""
    return "".join(ch.lower() for ch in s if ch.isalnum())


if __name__ == "__main__":
    # (输入, 期望)
    tests = [
        ("A man, a plan, a canal: Panama", True),   # 官方示例 1
        ("race a car", False),                      # 官方示例 2
        (" ", True),                                # 官方示例 3: 清洗后空串
        ("", True),                                 # 空串
        (".,", True),                               # 全标点
        ("a.", True),                               # 单字符 + 标点
        ("ab", False),
        ("aa", True),
        ("0P", False),                              # 数字参与比较
        ("aA", True),                               # 大小写
        ("1a2", False),
        ("Never odd or even", True),
        ("Was it a car or a cat I saw?", True),
        ("No 'x' in Nixon", True),
        ("ab2a", False),
        ("......a......", True),
    ]

    candidates = [
        isPalindrome,
        isPalindrome_clean,
        isPalindrome_slice,
        isPalindrome_filter,
        isPalindrome_ascii_only,
    ]

    all_ok = True
    print("=" * 78)
    print("一、样例: 五种实现")
    print("=" * 78)
    for func in candidates:
        print(f"  --- {func.__name__} ---")
        for s, want in tests:
            got = func(s)
            ok = got == want
            all_ok &= ok
            if not ok:
                print(f"  [FAIL] {s!r:<36} -> {got} (期望 {want})")
        print(f"  {'全部通过' if all(func(s) == w for s, w in tests) else '有失败'}")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("二、模糊测试: 20000 组随机(小字母表 + 标点, 容易造出回文)")
    print("=" * 78)
    import random

    random.seed(125)
    alphabet = "abAB01 .,!?;:'\"()[]-"
    for func in candidates:
        bad = 0
        first_bad = None
        for _ in range(20000):
            s = "".join(random.choice(alphabet) for _ in range(random.randint(0, 20)))
            want = isPalindrome(s)          # 以原地版为基准
            if func(s) != want:
                bad += 1
                if first_bad is None:
                    first_bad = (s, func(s), want)
        print(f"  {func.__name__:<26} 错 {bad:>3}"
              + ("" if not first_bad else f"   首个 {first_bad}"))
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("三、★ 关键差异: 额外空间")
    print("=" * 78)
    print("  isPalindrome         : 只用 l / r 两个整数            -> O(1) 额外空间 ✅")
    print("  isPalindrome_clean   : 构造 cleaned 列表              -> O(n) 额外空间")
    print("  isPalindrome_slice   : 构造 cleaned 串 + 反向副本     -> O(n) 额外空间")
    print("  isPalindrome_filter  : 构造 cleaned 串 + 反向副本     -> O(n) 额外空间")
    print()
    print("  Python 的 str 不可变, 所以这里的 O(1) 是指【不新建任何字符串/列表】。")
    print("  我们只【读】s, 用两个整数下标, 所以是真正的 O(1)。")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("四、原地写法逐帧: s = 'A man, a plan, a canal: Panama'")
    print("=" * 78)
    s = "A man, a plan, a canal: Panama"
    n_alnum = sum(1 for ch in s if ch.isalnum())
    print(f"  s = {s!r}")
    print(f"  len = {len(s)}, 其中字母数字 {n_alnum} 个, 非字母数字 {len(s) - n_alnum} 个")
    print(f"  -> 需要跳过 {len(s) - n_alnum} 个字符, 但不新建任何串")
    print()
    print(f"  {'l':>3}{'s[l]':>7}{'r':>5}{'s[r]':>7}{'小写比较':>12}")
    l, r = 0, len(s) - 1
    steps = 0
    while l < r and steps < 10:
        while l < r and not s[l].isalnum():
            l += 1
        while l < r and not s[r].isalnum():
            r -= 1
        mark = "一致" if s[l].lower() == s[r].lower() else "不一致!"
        print(f"  {l:>3}{s[l]!r:>7}{r:>5}{s[r]!r:>7}{mark:>12}")
        if s[l].lower() != s[r].lower():
            break
        l += 1
        r -= 1
        steps += 1
    print(f"  ... 继续到底 -> {isPalindrome(s)}")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("五、清洗后的实际内容(帮助理解题面)")
    print("=" * 78)
    for s in ("A man, a plan, a canal: Panama", "race a car", " ", "0P", "No 'x' in Nixon"):
        cleaned = _clean_str(s)
        print(f"  {s!r:<38} -> {cleaned!r:<24} 回文? {cleaned == cleaned[::-1]}")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("六、注意: isalnum() 对 Unicode 也返回 True")
    print("=" * 78)
    for ch in "aZ09中١²":
        print(f"  {ch!r}.isalnum() = {ch.isalnum()}")
    print("  本题约束是『仅由可打印 ASCII 组成』, 所以用 isalnum() 安全。")
    print("  若要严格只认 ASCII 字母数字, 用 isPalindrome_ascii_only。")
    print()
    print("  两者会分歧的例子(『中』是 alnum 但不是 ASCII 字母数字):")
    print(f"    {'s':<12}{'isalnum 版':>12}{'ascii_only 版':>16}   说明")
    for s in ("中a", "a中a", "中a中"):
        a, b = isPalindrome(s), isPalindrome_ascii_only(s)
        note = "结论不同!" if a != b else "结论相同"
        print(f"    {s!r:<12}{str(a):>12}{str(b):>16}   {note}")
    print("    '中a': isalnum 版会把 '中' 计入比较 -> '中a' != 'a中' -> False;")
    print("          ascii_only 版跳过 '中' -> 只剩 'a' -> True")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("七、同一类题的『先构造 vs 边扫边跳过』")
    print("=" * 78)
    print("  | 题                     | 先构造中间结果      | O(1) 空间的做法    |")
    print("  |------------------------|---------------------|--------------------|")
    print("  | 58 最后一个单词的长度  | split() 取最后一个  | 末尾倒查           |")
    print("  | 151 反转字符串中的单词 | split() + join      | 三步反转           |")
    print("  | 125 验证回文串(本题)   | 先清洗再比          | 双指针原地跳过     |")
    print("  共同点: 都是「先构造」vs「边扫边跳过」。")
    print("  只要题目允许『忽略』某些字符/部分, 通常就能省掉预处理的 O(n) 空间。")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
