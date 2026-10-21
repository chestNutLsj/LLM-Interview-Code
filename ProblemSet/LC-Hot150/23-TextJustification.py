"""
题号: LeetCode 68. 文本左右对齐 (Text Justification)
链接: https://leetcode.cn/problems/text-justification/description/
难度: 困难 | 来源: LC Hot 150

题目描述
--------
给定一个单词数组 words 和一个长度 maxWidth, 重新排版单词, 使其成为每行恰好有
maxWidth 个字符、且左右两端对齐的文本。

使用【贪心算法】放置单词: 尽可能多地往每行中放置单词。必要时用空格 ' ' 填充,
使得每行恰好有 maxWidth 个字符。
要求尽可能【均匀】分配单词间的空格; 若不能均匀分配, 则【左侧空格数多于右侧】。
文本的【最后一行】应左对齐, 且单词之间不插入额外的空格。

示例
----
words = ["This","is","an","example","of","text","justification."], maxWidth = 16
-> [
     "This    is    an",
     "example  of text",
     "justification.  "
   ]

words = ["What","must","be","acknowledgment","shall","be"], maxWidth = 16
-> [
     "What   must   be",
     "acknowledgment  ",        <- 只有一个词: 左对齐
     "shall be        "         <- 最后一行: 左对齐
   ]

约束
----
- 1 <= words.length <= 300
- 1 <= words[i].length <= 20
- 1 <= maxWidth <= 100
- words[i].length <= maxWidth  (保证每个词都放得下)

★★ 你的贪心是对的 —— 而且这题的"困难"不在算法 ★★
--------------------------------------------------
思路确认: 单向遍历, 每轮尽量多装词(总长 + 间隙数 <= maxWidth), 补足空格,
          跳到下一批词的起点继续。这就是题目要求的"贪心算法", 完全正确。

    装词条件: width + len(words[j]) + (j - i) <= maxWidth
        width          = 已装词的总字符数
        len(words[j])  = 待装的新词
        (j - i)        = 装上它之后需要的间隙个数(即单词数 - 1)

但这题是【困难】里的异类: 算法只有 10 行, 剩下全是"空格怎么摆"的规则细节。
它的难度不在"想不想得到", 而在"漏不漏掉某个 case"。

★★ 全部难点: 空格分配的三种情况 ★★
------------------------------------
| 情况                       | 处理方式                                    |
|----------------------------|---------------------------------------------|
| (1) 普通行: >=2 个词       | 空格尽量均分; 余数【优先给左边的间隙】      |
| (2) 只有 1 个词, 非最后一行| 左对齐, 所有空格补在【右侧】                |
| (3) 最后一行               | 左对齐, 词间只放 1 个空格, 其余补在【右侧】 |

为什么 (2)(3) 要特殊处理:
    (2) 只有一个词时"间隙个数 = 0", 均分公式 divmod(total, 0) 会【除零】。
    (3) 最后一行按题目要求不撑满, 否则 "shall be" 会变成 "shall     be"
        (题目示例 2 的解释里专门强调了这一点)。

实测(三种情况各一例, maxWidth=16):
    (1) "This is an"        词长 4+2+2=8, 需 8 空格, 2 个间隙 -> 4/4  -> "This    is    an"
    (1) "example of text"   词长 7+2+4=13, 需 3 空格, 2 个间隙 -> 2/1  -> "example  of text"
    (2) "acknowledgment"    单行                                  -> "acknowledgment  "
    (3) "do" (maxWidth=20)  单行                                  -> "do" + 18 空格

★ 空格分配的核心公式: divmod ★
-------------------------------
    设本行有 k 个词, 间隙数 gaps = k - 1, 需要补的空格 total_spaces = maxWidth - 词长和
        base, extra = divmod(total_spaces, gaps)
    前 extra 个间隙放 (base + 1) 个空格, 其余间隙放 base 个。

    "余数优先给左边" 就是这个 for 循环里的 `1 if k < extra else 0`:
        for k in range(gaps):
            parts.append(words[i + k])
            parts.append(" " * (base + (1 if k < extra else 0)))

    例: gaps=2, total_spaces=3 -> base=1, extra=1 -> 间隙分配 [2, 1] (左多右少) ✓

易错点
------
1. ★ 单行 + 仅 1 个词时不能走均分分支 ★
   gaps = 0 -> divmod(x, 0) 除零。必须先把 count == 1 和 is_last 合起来左对齐。

2. ★ 最后一行不撑满 ★ 词间只放 1 个空格, 余下的补在右侧。
   题目示例 2 的解释里专门点明了这一点。

3. ★ 装词条件是 `width + len(words[j]) + (j - i) <= maxWidth` ★
   `(j - i)` 容易被漏掉(那是"装入后需要的间隙数")。漏了会让行超长。

4. ★ 输出每行长度必须恰好 maxWidth ★
   这是最容易验证的不变量, 建议写完先自查这一条。

5. ★ 别把 "唯一个词的行" 和 "最后一行" 搞混 ★
   两者都左对齐, 但原因不同: 前者是"没有间隙可分", 后者是"规则要求不撑满"。
   实现上可以合并成一个分支, 但你要能说清区别。

6. words[i].length <= maxWidth 由题目保证, 所以装词循环一定能装下至少一个词,
   不会出现空行。

复杂度: 时间 O(n + maxWidth * 行数) —— 每行要构造长度为 maxWidth 的字符串;
        空间 O(n)(输出)。核心逻辑与 n 成线性。

自检方法(本文件 __main__ 里有实现):
    对输出的每一行断言:
        (a) len(line) == maxWidth
        (b) 把行按空白切分拼回去, 等于原 words 序列
        (c) 除最后一行外, 多词行的各间隙空格数: 极差 <= 1, 且单调不增(左多右少)
"""


def fullJustify(words: list[str], maxWidth: int) -> list[str]:
    """贪心装词 + 三种空格分配。O(n) 装词 + O(maxWidth * 行数) 拼串。"""
    n = len(words)
    out: list[str] = []
    i = 0

    while i < n:
        # ---- ① 贪心装词: 尽可能多装 ----
        j = i
        width = 0                       # 已装词的总字符数(不含空格)
        while j < n and width + len(words[j]) + (j - i) <= maxWidth:
            width += len(words[j])
            j += 1
        count = j - i                   # 本行词数
        is_last = (j == n)

        # ---- ② 分配空格 ----
        if count == 1 or is_last:
            # 最后一行 / 只有一个词: 左对齐, 词间单空格, 右侧补满
            line = " ".join(words[i:j])
            line += " " * (maxWidth - len(line))
        else:
            gaps = count - 1
            total_spaces = maxWidth - width
            base, extra = divmod(total_spaces, gaps)
            parts: list[str] = []
            for k in range(gaps):
                parts.append(words[i + k])
                parts.append(" " * (base + (1 if k < extra else 0)))   # 余数优先给左边
            parts.append(words[j - 1])
            line = "".join(parts)

        out.append(line)
        i = j                           # 跳到下一批词的起点

    return out


def _validate(words: list[str], maxWidth: int, lines: list[str]) -> list[str]:
    """自检: 校验三条不变量。返回错误列表(空表示全部通过)。非题解, 仅供测试使用。"""
    import re

    errs: list[str] = []
    if not lines:
        return ["输出为空"]

    # (a) 每行长度恰好 maxWidth
    for k, line in enumerate(lines):
        if len(line) != maxWidth:
            errs.append(f"第{k}行长度 {len(line)} != {maxWidth}")

    # (b) 拼回单词序列必须与输入一致
    rebuilt: list[str] = []
    for line in lines:
        rebuilt.extend(line.split())
    if rebuilt != words:
        errs.append(f"单词序列不一致: {rebuilt[:5]}... vs {words[:5]}...")

    # (c) 除最后一行外, 多词行的间隙空格数: 极差 <= 1 且单调不增
    for k, line in enumerate(lines[:-1]):
        toks = line.split()
        if len(toks) < 2:
            continue
        spaces = [len(m) for m in re.findall(r" +", line)]
        if len(spaces) != len(toks) - 1:
            errs.append(f"第{k}行间隙数异常: {spaces}")
            continue
        if max(spaces) - min(spaces) > 1:
            errs.append(f"第{k}行空格差 > 1: {spaces}")
        if spaces != sorted(spaces, reverse=True):
            errs.append(f"第{k}行不是左多右少: {spaces}")

    return errs


if __name__ == "__main__":
    all_ok = True

    official = [
        (["This", "is", "an", "example", "of", "text", "justification."], 16,
         ["This    is    an",
          "example  of text",
          "justification.  "]),
        (["What", "must", "be", "acknowledgment", "shall", "be"], 16,
         ["What   must   be",
          "acknowledgment  ",
          "shall be        "]),
        (["Science", "is", "what", "we", "understand", "well", "enough", "to", "explain",
          "to", "a", "computer.", "Art", "is", "everything", "else", "we", "do"], 20,
         ["Science  is  what we",
          "understand      well",
          "enough to explain to",
          "a  computer.  Art is",
          "everything  else  we",
          "do                  "]),
    ]

    print("=" * 78)
    print("一、三个官方样例(逐字符比对)")
    print("=" * 78)
    for idx, (words, maxWidth, want) in enumerate(official, 1):
        got = fullJustify(words, maxWidth)
        ok = got == want
        all_ok &= ok
        print(f"  样例 {idx}: maxWidth={maxWidth}  ->  {'完全一致 ✅' if ok else '不一致 ❌'}")
        for line in got:
            print(f"    |{line}|  ({len(line)})")
        if not ok:
            print(f"    期望: {want}")
        print(f"    不变量校验: {_validate(words, maxWidth, got) or '通过'}")
        print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("二、边界用例")
    print("=" * 78)
    edge_cases = [
        (["a"], 1, "单字母, 宽度 1"),
        (["a", "b", "c"], 1, "宽度 1: 一行一个词"),
        (["abcd"], 5, "单行 + 尾部补空格"),
        (["ab", "cd"], 5, "两词均分不了: 左多右少"),
        (["This", "is", "a", "test"], 10, "普通行 + 最后一行"),
        (["x"], 3, "单词最后一行"),
        (["aa", "bb"], 4, "刚好放两个词"),
        (["a", "b"], 5, "两词 + 余数"),
    ]
    for words, maxWidth, desc in edge_cases:
        got = fullJustify(words, maxWidth)
        errs = _validate(words, maxWidth, got)
        ok = not errs
        all_ok &= ok
        print(f"  [{'OK ' if ok else 'FAIL'}] words={words} maxWidth={maxWidth}   ({desc})")
        for line in got:
            print(f"        |{line}|")
        if errs:
            print(f"        校验失败: {errs}")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("三、模糊测试: 5000 组随机词表, 校验三条不变量")
    print("=" * 78)
    import random

    random.seed(68)
    bad = 0
    for _ in range(5000):
        maxWidth = random.randint(1, 12)
        n = random.randint(1, 8)
        words = ["".join(random.choice("abc") for _ in range(random.randint(1, maxWidth)))
                 for _ in range(n)]
        if not words:
            continue
        got = fullJustify(words, maxWidth)
        errs = _validate(words, maxWidth, got)
        if errs:
            bad += 1
            if bad <= 3:
                print(f"  [FAIL] words={words} maxWidth={maxWidth}")
                print(f"         输出={got}")
                print(f"         {errs[:2]}")
    all_ok &= (bad == 0)
    print(f"  5000 组随机用例, 违反不变量 {bad} 次")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("四、空格分配的三种情况(逐帧)")
    print("=" * 78)
    print("  (1) 普通行: >=2 个词 -> 均分, 余数优先给左边")
    for words, maxWidth in (
        (["This", "is", "an"], 16),
        (["example", "of", "text"], 16),
        (["a", "b"], 5),
        (["a", "b", "c"], 10),
    ):
        w = sum(len(x) for x in words)
        gaps = len(words) - 1
        base, extra = divmod(maxWidth - w, gaps)
        alloc = [base + (1 if k < extra else 0) for k in range(gaps)]
        print(f"      词长和={w:<3} 需空格={maxWidth - w:<3} 间隙={gaps}  "
              f"divmod -> base={base}, extra={extra}  分配={alloc}")
        parts = []
        for k in range(gaps):
            parts.append(words[k])
            parts.append(" " * alloc[k])
        parts.append(words[-1])
        line = "".join(parts)
        print(f"      -> |{line}|  ({len(line)})")
    print()

    print("  (2) 只有 1 个词, 非最后一行 -> 左对齐, 右侧补满")
    for words, maxWidth in (
        (["acknowledgment"], 16),
        (["ab"], 5),
    ):
        line = fullJustify(words + ["dummy"], maxWidth)[0]
        print(f"      words={words} maxWidth={maxWidth} -> |{line}|  ({len(line)})")
    print("      注意: 此时间隙个数 = 0, 走均分分支会 divmod(x, 0) 除零!")
    print()

    print("  (3) 最后一行 -> 左对齐, 词间单空格, 右侧补满")
    for words, maxWidth in (
        (["do"], 20),
        (["shall", "be"], 16),
        (["justification."], 16),
    ):
        line = fullJustify(words, maxWidth)[0]
        print(f"      words={words} maxWidth={maxWidth} -> |{line}|  ({len(line)})")
    print("      题目示例 2 特别强调: 最后一行的 'shall be' 不能变成 'shall     be'")
    print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("五、装词条件演示: width + len(word) + 间隙数 <= maxWidth")
    print("=" * 78)
    words, maxWidth = ["This", "is", "an", "example", "of", "text", "justification."], 16
    print(f"  words={words}  maxWidth={maxWidth}")
    i = 0
    while i < len(words):
        j = i
        width = 0
        print(f"    从 i={i} ({words[i]!r}) 开始装:")
        while j < len(words) and width + len(words[j]) + (j - i) <= maxWidth:
            before = width
            width += len(words[j])
            need = width + (j - i + 1 - 1)
            print(f"      装 {words[j]!r:<15} 词长 {before:>2}+{len(words[j]):<2}={width:<3} "
                  f"加间隙后={width + (j - i):<3} <= {maxWidth}  -> 可以")
            j += 1
        if j < len(words):
            print(f"      下一个 {words[j]!r} 装不下: "
                  f"{width}+{len(words[j])}+{j - i} = {width + len(words[j]) + (j - i)} > {maxWidth}")
        print(f"      => 本行装 {j - i} 个词: {words[i:j]}")
        i = j
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
