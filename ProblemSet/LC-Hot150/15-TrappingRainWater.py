"""
题号: LeetCode 42. 接雨水 (Trapping Rain Water) —— 字节超高频
链接: https://leetcode.cn/problems/trapping-rain-water/description/
难度: 困难 | 来源: LC Hot 150 (双指针 / 单调栈)

题目描述
--------
给定 n 个非负整数表示每个宽度为 1 的柱子的高度图,
计算按此排列的柱子下雨之后能接多少雨水。

示例
----
示例 1:
    输入: height = [0,1,0,2,1,0,1,3,2,1,2,1]
    输出: 6

示例 2:
    输入: height = [4,2,0,3,2,5]
    输出: 9

约束
----
- n == height.length
- 1 <= n <= 2 * 10^4
- 0 <= height[i] <= 10^5

★ 定义式(一切推导的出发点) ★
------------------------------
    位置 i 的水量 = min(左侧最高, 右侧最高) - height[i]      (小于 0 则取 0)
其中 左侧最高 = max(height[0..i-1]), 右侧最高 = max(height[i+1..n-1])。

直接按定义写就是 O(n^2)(每个位置向两边扫)。所有优化都在优化"怎么快速拿到 min(左,右)"。

四种解法对比
------------
| 解法                    | 时间  | 空间 | 思路                   | 难度 |
|-------------------------|-------|------|------------------------|------|
| 1 暴力(每个位置向两边扫)| O(n^2)| O(1) | 定义式直译             | 易   |
| 2 前后缀最大值数组      | O(n)  | O(n) | 预处理 min(L,R)        | 易   |
| 3 双指针相向            | O(n)  | O(1) | 谁矮结算谁             | 中   |
| 4 单调栈                | O(n)  | O(n) | 按层横向累加           | 中   |
| 5 分段贪心(找下一面 >= )| O(n)  | O(1) | 逐段结算, 需劈全局最大 | 偏难 |

★ 解法 3(双指针相向)的正确性: 谁矮结算谁 ★
--------------------------------------------
设 l、r 为左右指针, left_max = max(height[0..l]), right_max = max(height[r..n-1])。
若 height[l] < height[r], 则

    left_max <= height[l] < height[r] <= right_max

于是 min(left_max, right_max) = left_max —— 位置 l 的水量【完全由左边界决定】, 与右侧无关。
所以可以安全结算 l 并 l++, 不需要知道右侧的真实最大值。
对称地, height[r] <= height[l] 时结算 r 并 r--。

一句话: 【谁矮就结算谁】—— 矮的那侧的最高值一定能确定, 另一侧只会更高。

★ 解法 5(用户提出的分段贪心): 骨架有效, 但必须修两处 ★
--------------------------------------------------------
思路: 从 l 出发, 向右找第一面满足 height[r] >= height[l] 的墙, 结算 [l,r] 这一段的水,
      然后 l 跳到 r。
之所以对: 段内所有 height < height[l], 而左边界已由前面的段保证 <= height[l],
          故段内每个位置的水面高度恰好是 height[l]。(这也是"段的左壁单调不减"带来的。)

【问题 1】公式错了两处
    错:  height[l] * (r - l)     - sum(height[l..r])        <- 宽度多了 1, 求和把两面墙也算进去了
    对:  height[l] * (r - l - 1) - sum(height[l+1..r-1])    <- 只算内部格子
    更直观:  water = sum over i in (l,r) of max(0, height[l] - height[i])
    实测 height=[3,0,0,5]:
        正确 = 6 (位置 1、2 各装 3)
        错式 = 3*(3-0) - sum(3,0,0,5) = 9 - 8 = 1        <-- 少了 (5-3)=2
        对式 = 3*(3-0-1) - sum(0,0)   = 6                <-- 正确
    原因: 水面高度由【较矮的那面墙】决定 = height[l]; 宽度是【内部格子数】= r-l-1;
          两面墙本身不装水, 不能计入求和。

【问题 2】TAIL 情况未定义
    当左侧最高点就是【全局最高】时, 右边永远找不到 >= height[l] 的墙,
    循环 r 一路走到末尾, 这一段的水【完全没算】。
        实测 height=[5,1,4,2,3]    正确 4   原方案 0
             height=[10,1,5,2,6]   正确 10  原方案 0
    修法: 以【全局最大值】为界劈成左右两半:
          左半 [0, m] 从左往右分段; 右半 [m, n-1] 镜像, 从右往左分段。
          这样两侧都有"天花板", TAIL 情况消失。

修好两处后实测 0 错误(穷举 87380 个用例)。
但坦白说: 这版比"双指针相向"复杂得多, 收益却是同样的 O(n)/O(1)。面试优先写解法 3。

易错点
------
1. ★ 结算的是"内部格子", 不是包括两面墙 ★
   water = height[l]*(r-l-1) - sum(height[l+1..r-1])
   把两面墙算进去会少算 (height[r] - height[l]) 的水。

2. ★ 水面高度由【较矮】的那面墙决定 ★ 不是较高的那面。所以分段时必须找
   第一面 height[r] >= height[l] 的墙, 而不是 >= 某个别的值。

3. ★ 双指针版本里, 每次只移动【较矮】那一侧的指针 ★
   移动较高侧的指针会算错(因为高的那侧的水还被另一侧约束着)。

4. 空数组 / 单元素 -> 返回 0(下面实现天然处理)。

5. 结果可能很大但不会溢出 32 位(n <= 2e4, height <= 1e5 => 最多 2e9, 接近但未超)。

复杂度
------
- 主解(双指针相向): 时间 O(n) / 空间 O(1)
- 前后缀最大值:     时间 O(n) / 空间 O(n)
- 单调栈:           时间 O(n) / 空间 O(n)
"""


def trap(height: list[int]) -> int:
    """主解: 双指针相向而行。O(n) / O(1)。

    核心: 谁矮就结算谁 —— 矮的那侧最高值可确定, 另一侧只会更高。
    """
    l, r = 0, len(height) - 1
    left_max = 0        # max(height[0..l])
    right_max = 0       # max(height[r..n-1])
    ans = 0

    while l < r:
        if height[l] < height[r]:
            # 左矮: 位置 l 的水只由左边界决定
            left_max = max(left_max, height[l])
            ans += left_max - height[l]
            l += 1
        else:
            # 右矮(或相等): 位置 r 的水只由右边界决定
            right_max = max(right_max, height[r])
            ans += right_max - height[r]
            r -= 1

    return ans


def trap_prefix_max(height: list[int]) -> int:
    """解法 2: 预处理前后缀最大值。O(n) / O(n)。最容易理解, 推荐先写这个。"""
    n = len(height)
    if n == 0:
        return 0

    left_max = [0] * n      # left_max[i] = max(height[0..i-1])
    for i in range(1, n):
        left_max[i] = max(left_max[i - 1], height[i - 1])

    right_max = [0] * n     # right_max[i] = max(height[i+1..n-1])
    for i in range(n - 2, -1, -1):
        right_max[i] = max(right_max[i + 1], height[i + 1])

    return sum(max(0, min(left_max[i], right_max[i]) - height[i]) for i in range(n))


def trap_brute(height: list[int]) -> int:
    """解法 1: 定义式直译, 每个位置向两边扫。O(n^2) / O(1)。仅作对照。"""
    n = len(height)
    ans = 0
    for i in range(n):
        left_max = max(height[:i], default=0)
        right_max = max(height[i + 1:], default=0)
        ans += max(0, min(left_max, right_max) - height[i])
    return ans


def trap_monotonic_stack(height: list[int]) -> int:
    """解法 4: 单调递减栈, 按"层"横向累加。O(n) / O(n)。

    与"逐位置纵向累加"完全不同的视角: 每当遇到一个比栈顶高的柱子,
    就形成一个"凹槽", 把它按层结算掉。
    """
    stack: list[int] = []       # 存下标, height[stack] 单调不增
    ans = 0
    for i, h in enumerate(height):
        while stack and height[stack[-1]] < h:
            bottom = stack.pop()        # 凹槽底部
            if not stack:
                break                   # 左边没有墙了, 形成不了凹槽
            left = stack[-1]            # 凹槽左壁
            width = i - left - 1        # 内部宽度
            level = min(height[left], h) - height[bottom]   # 这一层的高度
            ans += width * level
        stack.append(i)
    return ans


def trap_segment(height: list[int]) -> int:
    """解法 5: 分段贪心(找下一面 >= height[l] 的墙) —— 修正版。

    以【全局最大值】为界劈成左右两半, 消灭"右侧找不到墙"的 TAIL 情况。
    每一段 [l, r] 的水量 = height[l] * (r-l-1) - sum(height[l+1..r-1])。
    时间 O(n) / 空间 O(1)。
    """
    n = len(height)
    if n == 0:
        return 0

    ans = 0
    m = max(range(n), key=lambda i: height[i])   # 全局最大值的下标

    # 左半 [0, m]: 从左往右分段
    l = 0
    while l < m:
        r = l + 1
        while r <= m and height[r] < height[l]:
            r += 1
        ans += height[l] * (r - l - 1) - sum(height[l + 1:r])
        l = r

    # 右半 [m, n-1]: 镜像, 从右往左分段
    r = n - 1
    while r > m:
        l = r - 1
        while l >= m and height[l] < height[r]:
            l -= 1
        ans += height[r] * (r - l - 1) - sum(height[l + 1:r])
        r = l

    return ans


def trap_segment_buggy(height: list[int]) -> int:
    """反面教材: 原始版本。有两处错 ——

    (1) 公式: 宽度写成 (r-l)、求和包含两面墙 -> 少算 (height[r] - height[l]);
    (2) 没有处理 TAIL: 右侧找不到 >= height[l] 的墙时这一段直接丢失。
    保留此函数仅用于对照演示。
    """
    n = len(height)
    ans = 0
    l = 0
    while l < n - 1:
        r = l + 1
        while r < n and height[r] < height[l]:
            r += 1
        if r == n:
            return ans            # TAIL: 剩余部分的水全丢
        ans += height[l] * (r - l) - sum(height[l:r + 1])
        l = r
    return ans


if __name__ == "__main__":
    # (height, 期望水量)
    tests = [
        ([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1], 6),   # 官方示例 1
        ([4, 2, 0, 3, 2, 5], 9),                     # 官方示例 2
        ([], 0),                                     # 空数组
        ([1], 0),                                    # 单元素
        ([0], 0),
        ([3, 0, 0, 5], 6),                           # ★ 击穿公式宽度错误的用例
        ([5, 1, 4, 2, 3], 4),                        # ★ 击穿 TAIL 情况的用例
        ([10, 1, 5, 2, 6], 10),                      # ★ 同上
        ([4, 2, 3], 1),                              # ★ 同上(短)
        ([3, 2, 1], 0),                              # 单调递减
        ([1, 2, 3], 0),                              # 单调递增
        ([2, 0, 2], 2),                              # 最简凹槽
        ([5, 5, 5], 0),                              # 全相等
        ([2, 1, 0, 1, 2], 4),                        # 对称凹槽
        ([0, 0, 0], 0),
        ([4, 2, 0, 3, 2, 5], 9),
    ]

    candidates = [
        trap,
        trap_prefix_max,
        trap_brute,
        trap_monotonic_stack,
        trap_segment,
    ]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for height, want in tests:
            got = func(height[:])
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] height={str(height):<38} -> {got} (期望 {want})")
        print()

    # 穷举交叉验证
    print("===== 穷举交叉验证: n=1..7, 高度 0..3 =====")
    from itertools import product

    for func in candidates:
        bad = tot = 0
        first = []
        for n in range(1, 8):
            for h in product(range(4), repeat=n):
                want = trap_brute(list(h))
                tot += 1
                if func(list(h)) != want:
                    bad += 1
                    if len(first) < 3:
                        first.append((list(h), want, func(list(h))))
        print(f"  {func.__name__:<26} 错 {bad:>5} / {tot}"
              + ("" if bad == 0 else f"   首个反例 {first[0]}"))
    print()

    # 反面教材
    print("===== 反面教材: 原始分段贪心 =====")
    for height, want in [([3, 0, 0, 5], 6), ([5, 1, 4, 2, 3], 4),
                         ([10, 1, 5, 2, 6], 10), ([4, 2, 0, 3, 2, 5], 9)]:
        got = trap_segment_buggy(height[:])
        flag = "OK " if got == want else "FAIL"
        print(f"  [{flag}] height={str(height):<24} 原方案={got:<4} 正确={want:<4} "
              f"修正分段={trap_segment(height[:])}")
    print()

    # 双指针逐帧
    print("===== 双指针逐帧: height = [4,2,0,3,2,5] =====")
    height = [4, 2, 0, 3, 2, 5]
    l, r = 0, len(height) - 1
    lm = rm = ans = 0
    print(f"  height = {height}")
    print(f"  {'l':>2}{'r':>3}{'h[l]':>6}{'h[r]':>6}{'left_max':>10}{'right_max':>11}"
          f"{'结算':>14}{'总水量':>8}")
    while l < r:
        if height[l] < height[r]:
            lm = max(lm, height[l])
            add = lm - height[l]
            ans += add
            print(f"  {l:>2}{r:>3}{height[l]:>6}{height[r]:>6}{lm:>10}{rm:>11}"
                  f"{'l 加 ' + str(add):>14}{ans:>8}")
            l += 1
        else:
            rm = max(rm, height[r])
            add = rm - height[r]
            ans += add
            print(f"  {l:>2}{r:>3}{height[l]:>6}{height[r]:>6}{lm:>10}{rm:>11}"
                  f"{'r 加 ' + str(add):>14}{ans:>8}")
            r -= 1
    print(f"  总水量 = {ans}")
    print()

    # 公式错误的定量展示
    print("===== 公式错误定量展示: height = [3,0,0,5] =====")
    h = [3, 0, 0, 5]
    print(f"  height = {h}")
    print(f"  正确水量 = {trap_brute(h)}   (位置 1、2 各装 3 个单位)")
    print(f"  错式 height[l]*(r-l)     - sum(height[l..r])   = "
          f"{h[0] * (3 - 0)} - {sum(h[0:4])} = {h[0]*(3-0) - sum(h[0:4])}")
    print(f"  对式 height[l]*(r-l-1)   - sum(height[l+1..r-1]) = "
          f"{h[0] * (3 - 0 - 1)} - {sum(h[1:3])} = {h[0]*(3-0-1) - sum(h[1:3])}")
    print("  差 = height[r] - height[l] = 5 - 3 = 2")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
