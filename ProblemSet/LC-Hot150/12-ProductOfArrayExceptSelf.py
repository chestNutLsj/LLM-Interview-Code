"""
题号: LeetCode 238. 除了自身以外数组的乘积 (Product of Array Except Self)
链接: https://leetcode.cn/problems/product-of-array-except-self/description/
难度: 中等 | 来源: LC Hot 150 (前缀/后缀分解)

题目描述
--------
给你一个整数数组 nums, 返回数组 answer, 其中 answer[i] 等于 nums 中除了 nums[i]
之外其余各元素的乘积。
题目数据保证 nums 中任意元素的全部前缀元素和后缀的乘积都在 32 位整数范围内。
请不要使用除法, 且在 O(n) 时间复杂度内完成此题。

示例
----
示例 1:
    输入: nums = [1,2,3,4]
    输出: [24,12,8,6]

示例 2:
    输入: nums = [-1,1,0,-3,3]
    输出: [0,0,9,0,0]

约束
----
- 2 <= nums.length <= 10^5
- -30 <= nums[i] <= 30
- 输入保证 answer[i] 在 32 位整数范围内

进阶: 能否在 O(1) 的额外空间复杂度内完成? (输出数组不视为额外空间)

★ 核心分解: "除我之外" = "我左边全部" × "我右边全部" ★
--------------------------------------------------------
    answer[i] = (nums[0] x ... x nums[i-1])  x  (nums[i+1] x ... x nums[n-1])
                └──────── 前缀积 pre[i] ───┘      └──────── 后缀积 suf[i] ───┘

两个因子【互相独立】, 各自是标准的前缀积 / 后缀积。
这是本题唯一的思想跳跃:
    不要问 "ans[i] 和 ans[i-1] 是什么关系"  (同方向单链递推)
    要问   "ans[i] 能拆成哪两个独立的部分"  (双向分解)

★ 为什么"相邻项递推"是死胡同 ★
--------------------------------
容易想到的递推是:
    ans[i] = ans[i-1] * nums[i-1] / nums[i]
数学上成立(验证: [1,2,3,4] 中 ans[1] = 24*1/2 = 12)。但它有两个致命问题:
  (1) 必须用除法 —— 题目【明令禁止】;
  (2) 遇到 0 直接崩:
        nums=[1,0,3]  正确 [0,3,0]  除法版 -> ZeroDivisionError
        nums=[0,0,3]  正确 [0,0,0]  除法版 -> ZeroDivisionError
        nums=[1,2,0]  正确 [0,0,2]  除法版 -> ZeroDivisionError
      即使用"数 0 的个数"特判绕过, 也不比正解简单, 且更脆弱。

结论: 递归/记忆化的思路要求"相邻项之间有关系";
      前缀+后缀分解不要求这个, 它只要求"当前项能分解"。
      分解的适用范围比递推广 —— 这就是本题该走的路。

解法梯度
--------
| 解法                                | 时间  | 额外空间 | 说明             |
|-------------------------------------|-------|----------|------------------|
| 1 暴力(每个位置重算一遍)            | O(n^2)| O(1)     | 大量重复计算     |
| 2 前缀积数组 + 后缀积数组           | O(n)  | O(n)     | 理解用, 最直观   |
| 3 答案数组当前缀积 + 后缀积滚动变量 | O(n)  | O(1)     | 本文件主解       |

第 3 级的关键: 【答案数组本身就是前缀积的存储】。
  - 第一遍从左到右: 把前缀积直接写进 ans[i];
  - 第二遍从右到左: 用一个 suffix 变量滚动后缀积, 边算边乘进 ans[i]。
因为 ans 是输出(题目明说不算额外空间), 所以额外空间只剩 prefix/suffix 两个标量 -> O(1)。

两趟扫描逐帧 (nums = [1,2,3,4])
------------------------------
初始 ans = [1, 1, 1, 1]

第 1 遍(从左到右, 存前缀积):
    i=0: ans[0] = prefix = 1     然后 prefix *= 1 -> 1
    i=1: ans[1] = prefix = 1     然后 prefix *= 2 -> 2
    i=2: ans[2] = prefix = 2     然后 prefix *= 3 -> 6
    i=3: ans[3] = prefix = 6     然后 prefix *= 4 -> 24
    第1遍结束 ans = [1, 1, 2, 6]      <-- 此时 ans[i] = nums[0..i-1] 的积

第 2 遍(从右到左, 乘后缀积):
    i=3: ans[3] *= suffix(1)  -> 6     然后 suffix *= 4  -> 4
    i=2: ans[2] *= suffix(4)  -> 8     然后 suffix *= 3  -> 12
    i=1: ans[1] *= suffix(12) -> 12    然后 suffix *= 2  -> 24
    i=0: ans[0] *= suffix(24) -> 24    然后 suffix *= 1  -> 24
    最终 ans = [24, 12, 8, 6]  ✅

两种顺序必须相反 —— 这正是"前缀"和"后缀"的定义所要求的。

为什么不需要特判 0
------------------
前缀/后缀分解天然处理 0, 实测:
    nums=[1,0,3]  暴力 [0,3,0]  最优 [0,3,0]   ✅
    nums=[0,0,3]  暴力 [0,0,0]  最优 [0,0,0]   ✅
    nums=[1,2,0]  暴力 [0,0,2]  最优 [0,0,2]   ✅
    nums=[0]      暴力 [1]      最优 [1]       ✅
    nums=[0,0]    暴力 [0,0]    最优 [0,0]     ✅
原因: 含 0 的那一侧乘积自然变成 0, 答案自然正确。
而除法版本必须分析"有几个 0、0 在哪" —— 这正是它更脆弱的原因。
(通用规律: 好的分解方式能自动处理边界; 需要大量特判的解法通常分解姿势不对。)

前缀/后缀分解是一大类
---------------------
| 题目                  | 分解方式                          |
|-----------------------|-----------------------------------|
| LC 238 本题           | 前缀【积】 x 后缀【积】           |
| LC 560 和为 K 的子数组| 前缀【和】之差                    |
| LC 42 接雨水          | 左侧最大 与 右侧最大 取 min       |
| LC 135 分发糖果       | 左遍 + 右遍 取 max                |
识别信号: 题目出现「除我之外」「左边和右边各自如何」「两侧的某种组合」
          -> 几乎都是前缀/后缀双向分解。

与前面单向聚合量的对比 (本目录 6/8/9 题都是单向):
    LC 121 股票 I      : 前缀 min          单向
    LC 55  跳跃游戏    : 前缀 max          单向
    LC 238 本题        : 前缀积 x 后缀积   双向!
本题是第一次需要「两个方向」, 因为"除我之外"天然是个双向问题:
左边归左边, 右边归右边。

易错点
------
1. ans = [1] * n —— 乘法的单位元是 1, 不是 0。

2. ★ 第一遍: 先存再更新 ★
       ans[i] = prefix
       prefix *= nums[i]
   反过来写(先乘后存)会得到"包含 nums[i] 自己"的积, 全错。

3. ★ 第二遍: 先乘再更新 ★
       ans[i] *= suffix
       suffix *= nums[i]

4. ★ 两遍的遍历方向相反 ★ 一个从左往右, 一个从右往左。

5. 不要特判 0, 不要用除法。

复杂度: 时间 O(n) —— 两趟扫描, 每个位置 O(1);
        额外空间 O(1) —— 只用 prefix / suffix 两个标量(答案数组不算)。
"""


def productExceptSelf(nums: list[int]) -> list[int]:
    """主解: 两趟扫描, 前缀积写进答案数组, 后缀积用滚动变量。O(n) / O(1) 额外空间。"""
    n = len(nums)
    ans = [1] * n                      # 乘法单位元

    # 第 1 遍: 从左到右, ans[i] <- nums[0..i-1] 的积
    prefix = 1
    for i in range(n):
        ans[i] = prefix                # 先存(此时 prefix 不含 nums[i])
        prefix *= nums[i]              # 再更新

    # 第 2 遍: 从右到左, ans[i] 再乘上 nums[i+1..n-1] 的积
    suffix = 1
    for i in range(n - 1, -1, -1):
        ans[i] *= suffix               # 先乘(此时 suffix 不含 nums[i])
        suffix *= nums[i]              # 再更新

    return ans


def productExceptSelf_two_arrays(nums: list[int]) -> list[int]:
    """中间级: 显式建前缀积数组 + 后缀积数组。O(n) 时间 / O(n) 空间。

    逻辑最直观, 适合先写通再优化成 O(1) 空间。
    """
    n = len(nums)
    pre = [1] * n                      # pre[i] = nums[0..i-1] 的积
    for i in range(1, n):
        pre[i] = pre[i - 1] * nums[i - 1]

    suf = [1] * n                      # suf[i] = nums[i+1..n-1] 的积
    for i in range(n - 2, -1, -1):
        suf[i] = suf[i + 1] * nums[i + 1]

    return [pre[i] * suf[i] for i in range(n)]


def productExceptSelf_brute(nums: list[int]) -> list[int]:
    """暴力解: 每个位置重新乘一遍。O(n^2) / O(1)。仅作对照。"""
    n = len(nums)
    ans = []
    for skip in range(n):
        prod = 1
        for j in range(n):
            if j != skip:
                prod *= nums[j]
        ans.append(prod)
    return ans


def productExceptSelf_division(nums: list[int]) -> list[int]:
    """反面教材: 用除法。题目【明令禁止】, 且遇到 0 直接崩。

    数学上 ans[i] = 总积 / nums[i], 但:
      - 违反题目要求;
      - nums 含 0 时 ZeroDivisionError;
      - 若用"数 0 的个数"特判绕过, 也比前缀/后缀分解复杂且脆弱。
    保留此函数仅用于演示"为什么相邻项递推是死胡同"。
    """
    total = 1
    for x in nums:
        total *= x
    return [total // x for x in nums]   # 含 0 时这里会抛 ZeroDivisionError


def _no_division_used(func, nums: list[int]) -> bool:
    """辅助校验: 通过 AST 检查函数体里没有除法/整除运算符(非题解)。"""
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    banned = (ast.Div, ast.FloorDiv, ast.Mod)
    return not any(isinstance(node, banned) for node in ast.walk(tree))


if __name__ == "__main__":
    # (输入数组, 期望输出)
    tests = [
        ([1, 2, 3, 4], [24, 12, 8, 6]),                    # 官方示例 1
        ([-1, 1, 0, -3, 3], [0, 0, 9, 0, 0]),              # 官方示例 2
        ([0, 0], [0, 0]),                                  # 两个 0
        ([0, 1], [1, 0]),                                  # 一个 0 在开头
        ([2, 3], [3, 2]),                                  # 最小规模 n=2
        ([1, 0, 3], [0, 3, 0]),                            # 单个 0 在中间
        ([0, 0, 3], [0, 0, 0]),                            # 两个 0
        ([1, 2, 0], [0, 0, 2]),                            # 0 在末尾
        ([1, 1, 1, 1], [1, 1, 1, 1]),                      # 全 1
        ([-1, -1], [-1, -1]),                              # 负数(每个答案就是另一个元素)
        ([5, 5, 5], [25, 25, 25]),
    ]

    candidates = [productExceptSelf, productExceptSelf_two_arrays, productExceptSelf_brute]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for nums, want in tests:
            got = func(nums[:])
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] nums={str(nums):<20} -> {str(got):<20} (期望 {want})")
        print()

    # 禁用除法的静态校验
    print("===== 静态校验: 主解中不含除法/整除/取模 =====")
    for func in (productExceptSelf, productExceptSelf_two_arrays):
        clean = _no_division_used(func, [1, 2, 3])
        all_ok &= clean
        print(f"[{'OK ' if clean else 'FAIL'}] {func.__name__}: {'未使用除法 ✅' if clean else '使用了除法 ❌'}")
    print()

    # 陷阱演示: 用除法的版本遇到 0 直接崩
    print("===== 陷阱演示: 用除法的版本遇到 0 直接崩 =====")
    for nums in ([1, 0, 3], [0, 0, 3], [1, 2, 0], [1, 2, 3, 4]):
        correct = productExceptSelf_brute(nums)
        try:
            got = productExceptSelf_division(nums)
            print(f"  nums={str(nums):<14} 正确={str(correct):<16} 除法版={got}")
        except ZeroDivisionError:
            print(f"  nums={str(nums):<14} 正确={str(correct):<16} 除法版=ZeroDivisionError ❌")
    print()

    # 随机交叉验证(含大量 0)
    print("===== 随机交叉验证 (vs 暴力解, 含大量 0) =====")
    import random

    random.seed(238)
    mismatch = 0
    trials = 0
    for _ in range(3000):
        n = random.randint(2, 12)
        nums = [random.choice([-3, -1, 0, 0, 0, 1, 2, 5]) for _ in range(n)]
        want = productExceptSelf_brute(nums)
        for func in (productExceptSelf, productExceptSelf_two_arrays):
            trials += 1
            got = func(nums[:])
            if got != want:
                mismatch += 1
                if mismatch <= 3:
                    print(f"[FAIL] {func.__name__} nums={nums} -> {got}, 期望 {want}")
    print(f"{trials} 次调用, 不一致次数 = {mismatch}")
    print()

    # 两趟扫描逐帧
    print("===== 两趟扫描逐帧: nums = [1,2,3,4] =====")
    nums = [1, 2, 3, 4]
    n = len(nums)
    ans = [1] * n
    print(f"  初始 ans = {ans}")
    prefix = 1
    for i in range(n):
        ans[i] = prefix
        print(f"  第1遍 i={i}: ans[{i}] = prefix = {prefix}    然后 prefix *= {nums[i]} -> {prefix * nums[i]}")
        prefix *= nums[i]
    print(f"  第1遍结束 ans = {ans}   <- 此时 ans[i] = nums[0..i-1] 的积")
    suffix = 1
    for i in range(n - 1, -1, -1):
        ans[i] *= suffix
        print(f"  第2遍 i={i}: ans[{i}] *= suffix({suffix}) -> {ans[i]}    然后 suffix *= {nums[i]} -> {suffix * nums[i]}")
        suffix *= nums[i]
    print(f"  最终 ans = {ans}")
    print()

    # 分解表
    print("===== 分解表: answer[i] = 前缀积 x 后缀积 =====")
    nums = [1, 2, 3, 4]
    n = len(nums)
    print(f"  nums = {nums}")
    print(f"  {'i':>3}{'前缀积':>12}{'后缀积':>12}{'乘积':>8}")
    for i in range(n):
        p = s = 1
        for j in range(i):
            p *= nums[j]
        for j in range(i + 1, n):
            s *= nums[j]
        print(f"  {i:>3}{p:>12}{s:>12}{p * s:>8}")
    print()

    # 0 的处理
    print("===== 0 要不要特判? 不需要 =====")
    for nums in ([1, 0, 3], [0, 0, 3], [1, 2, 0], [0, 0]):
        print(f"  nums={str(nums):<14} 暴力={productExceptSelf_brute(nums)}   "
              f"最优={productExceptSelf(nums[:])}")
    print()

    print("ALL PASSED" if all_ok and mismatch == 0 else "SOME FAILED")
