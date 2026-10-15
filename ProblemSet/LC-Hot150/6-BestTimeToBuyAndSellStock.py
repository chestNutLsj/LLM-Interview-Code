"""
题号: LeetCode 121. 买卖股票的最佳时机 (Best Time to Buy and Sell Stock)
链接: https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/description/
难度: 简单 | 来源: LC Hot 150 (贪心 / 前缀最小值 / DP 入门)

题目描述
--------
给定一个数组 prices, 它的第 i 个元素 prices[i] 表示一支给定股票第 i 天的价格。
你只能选择某一天买入这只股票, 并选择在未来的某一个不同的日子卖出该股票。
设计一个算法来计算你所能获取的最大利润。返回最大利润; 如果不能获取任何利润, 返回 0。

示例
----
示例 1:
    输入: [7,1,5,3,6,4]
    输出: 5
    解释: 第 2 天(价格 1)买入, 第 5 天(价格 6)卖出, 最大利润 = 6-1 = 5。
         注意利润不能是 7-1=6, 因为必须"先买后卖"。

示例 2:
    输入: prices = [7,6,4,3,1]
    输出: 0
    解释: 这种情况下没有交易完成, 所以最大利润为 0。

约束
----
- 1 <= prices.length <= 10^5
- 0 <= prices[i] <= 10^4

问题本质
--------
求一对下标 (i, j) 满足 i < j (先买后卖), 最大化 prices[j] - prices[i]。
即: max_{j} ( prices[j] - min_{i <= j} prices[i] ), 并取 0 兜底(允许不交易)。

解法梯度
--------
| 解法              | 时间   | 空间 | 说明                                     |
|-------------------|--------|------|------------------------------------------|
| 1 双重循环枚举    | O(n^2) | O(1) | 枚举所有 (买入日, 卖出日) 对             |
| 2 双指针(l 跳跃)  | O(n)   | O(1) | l 只在发现更低价时跳到 r, 贴合双指针直觉 |
| 3 滚动前缀最小值  | O(n)   | O(1) | 标准解, 不关心下标                       |
| 4 差分 + Kadane   | O(n)   | O(1) | 与 LC 53 最大子数组和等价                |

★ 从 O(n^2) 到 O(n) 的那一跳: 消掉内层循环 ★
------------------------------------------------
暴力解的形状是:
        for r in range(n):                     # 枚举卖出日
            for l in range(r):                 # 枚举买入日
                best = max(best, prices[r] - prices[l])

关键观察: 内层循环真正在算的东西是
        min over l in [0, r) of prices[l]
这是一个【前缀聚合量】(前缀最小值), 因此可以**增量维护**:
随着 r 右移, "历史最低买入价"只可能变得更低, 用一个滚动变量记住它就够了。

=> 内层循环被一个变量替换, O(n^2) 变成 O(n)。

★ 为什么这仍然算"双指针", 以及为什么是 O(n) ★
------------------------------------------------
l 不是"逐格遍历", 而是**只在发现更低价时跳到 r**:
        if prices[r] < prices[l]:  l = r        # 跳到新的最低点
因此 l 的移动是【单向】的(下标只增不减), 全程最多跳 n 次。
总步数 = r 走 n 步 + l 至多跳 n 步 <= 2n, 故 O(n)。

这是【摊还分析】(amortized analysis): 单个 r 可能触发 l 的多次移动, 但摊到全程,
l 的总移动次数不超过 n。与 LC 3(无重复字符的最长子串) 里 while 收缩左端是同一套论证。

反过来说: 如果让 l 每轮只前进 1 格("两个指针各自走一遍"), 那就退化成 O(n^2)。
差别就在"l 是跳还是挪"这一步。

实测 l 的跳跃次数(n = 100000):
        严格递减(每次都刷新最低)  99999 次   (几乎每次都跳)
        严格递增(l 从不移动)          0 次
        随机                          7 次
        无论输入如何, 跳跃次数永不超过 n。

等价视角: 差分数组上的最大子数组和
----------------------------------
定义差分 d[i] = prices[i] - prices[i-1] (i >= 1), 则
        prices[j] - prices[i] = d[i+1] + d[i+2] + ... + d[j]
所以 "最大利润" 就是 "d 的最大子数组和"(并取 0 兜底)。
对 d 跑 Kadane (cur = max(0, cur + d)) 即得答案 —— 这正是 LC 53 最大子数组和。

可推广的模板 (一类 O(n^2) -> O(n) 的优化)
-----------------------------------------
当内层循环是在算【前缀的 min / max / sum / count】时, 都能用一个滚动变量消掉内层:
    - 本题:     内层 = min over prefix  -> 滚动最小值
    - LC 53:    "以 i 结尾的最大和" 由 i-1 推出 -> Kadane
    - LC 152:   乘积最大子数组(同时维护 max 和 min)
    - LC 198:   打家劫舍(前 i 项的最优值滚动)
识别信号: 内层不依赖未来信息, 只依赖"到目前为止已扫描的部分"。

易错点
------
1. ★ 必须返回 0 而不是负数 ★
   价格单调递减时"不交易"才是最优, 利润为 0。所以 best 初始化为 0,
   且绝不能在循环里无条件 min/max 到负值。
   示例 2 ([7,6,4,3,1]) 就是专门考这一点的用例。

2. 买入日必须严格早于卖出日。
   写法 3 里先更新 min_price 再算 p - min_price, 若 p 恰好是新低点则差为 0,
   不会优于 best, 所以无害; 但它掩盖了"必须不同天"这一约束, 讲解时要说明。

3. 边界: n = 0 或 n = 1 时无交易可做 -> 返回 0。
   写法 2 用 range(1, n) 天然覆盖; 写法 3 用 inf 作初值也天然覆盖。

4. 别把"最大利润"误当成"最低买、最高卖"。
   全局最低点在最高点【之后】时该组合非法(示例 1 的 7 与 6 之前就埋了这个陷阱)。
   这正是为什么必须"边扫边取前缀最小值", 而不能先扫出全局最小/最大。

复杂度: 时间 O(n) —— 一趟扫描; 空间 O(1) —— 只用一个滚动变量。
"""


def maxProfit(prices: list[int]) -> int:
    """标准解: 一趟扫描 + 滚动前缀最小值。O(n) / O(1)。

    对每个卖出日 p, 最优买入价就是"此前见过的最低价"。
    """
    min_price = float("inf")  # 历史最低买入价(前缀最小值)
    best = 0                  # 0 兜底: 允许不交易
    for p in prices:
        min_price = min(min_price, p)
        best = max(best, p - min_price)
    return best


def maxProfit_two_pointer(prices: list[int]) -> int:
    """双指针版: l = 买入日(只在发现更低价时【跳】到 r), r = 卖出日。O(n) / O(1)。

    与 maxProfit 是同一件事, 只是显式保留了下标, 更贴合"双指针"的直觉。
    关键: l 是【跳跃】而非逐格前进, 所以全程移动次数 <= n -> 摊还 O(n)。
    """
    if not prices:
        return 0
    l = 0      # 买入日: 当前见过的最低价的日期
    best = 0
    for r in range(1, len(prices)):
        if prices[r] < prices[l]:
            l = r  # 发现更便宜的买入点 -> 跳过去(这个"跳"是 O(n) 的来源)
        else:
            best = max(best, prices[r] - prices[l])
    return best


def maxProfit_kadane(prices: list[int]) -> int:
    """等价视角: 在差分数组上跑 Kadane, 即 LC 53 最大子数组和。O(n) / O(1)。"""
    best = cur = 0
    for i in range(1, len(prices)):
        d = prices[i] - prices[i - 1]
        cur = max(0, cur + d)   # 累加差分; 变负就归零(重新开始一段)
        best = max(best, cur)
    return best


def maxProfit_brute(prices: list[int]) -> int:
    """暴力解: 枚举所有 (买入日, 卖出日) 对。O(n^2) / O(1) —— 仅作对照。"""
    best = 0
    for l in range(len(prices)):
        for r in range(l + 1, len(prices)):
            if prices[l] < prices[r]:
                best = max(best, prices[r] - prices[l])
    return best


def _count_left_moves(prices: list[int]) -> int:
    """统计双指针版中 l 的跳跃次数, 用于演示摊还分析(辅助函数, 非题解)。"""
    if len(prices) < 2:
        return 0
    l = moves = 0
    for r in range(1, len(prices)):
        if prices[r] < prices[l]:
            l = r
            moves += 1
    return moves


if __name__ == "__main__":
    # (输入数组, 期望最大利润)
    tests = [
        ([7, 1, 5, 3, 6, 4], 5),        # 官方示例 1
        ([7, 6, 4, 3, 1], 0),           # 官方示例 2: 单调递减 -> 不交易
        ([1], 0),                       # 单元素
        ([], 0),                        # 空数组(题目保证 n>=1, 防御性)
        ([1, 2], 1),                    # 最小可交易规模
        ([2, 1], 0),                    # 最小规模但无法盈利
        ([1, 2, 3, 4, 5], 4),           # 单调递增 -> 首买尾卖
        ([3, 3, 3, 3], 0),              # 全相等 -> 无利润
        ([2, 4, 1], 2),                 # 最优对在"全局最低点"之前
        ([3, 2, 6, 5, 0, 3], 4),        # 干扰项较多
        ([0, 0], 0),                    # 价格为 0(约束下界)
        ([0, 10000], 10000),            # 价格边界
        ([10000, 0], 0),
    ]

    candidates = [
        maxProfit,
        maxProfit_two_pointer,
        maxProfit_kadane,
        maxProfit_brute,
    ]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for prices, want in tests:
            got = func(prices[:])
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] prices={str(prices):<26} -> {got} (期望 {want})")
        print()

    # 随机交叉验证: 三个 O(n) 解 vs 暴力解
    print("===== 随机交叉验证 (vs 暴力解) =====")
    import random

    random.seed(20261009)
    mismatch = 0
    trials = 0
    for _ in range(4000):
        n = random.randint(0, 16)
        prices = [random.randint(0, 12) for _ in range(n)]
        want = maxProfit_brute(prices)
        for func in (maxProfit, maxProfit_two_pointer, maxProfit_kadane):
            trials += 1
            got = func(prices[:])
            if got != want:
                mismatch += 1
                if mismatch <= 3:
                    print(f"[FAIL] {func.__name__} prices={prices} -> {got}, 期望 {want}")
    print(f"{trials} 次调用, 不一致次数 = {mismatch}")

    # 摊还分析演示: l 的跳跃次数永远 <= n
    print("\n===== 摊还分析演示: 双指针版里 l 总共跳几次? =====")
    for prices in ([7, 1, 5, 3, 6, 4], [7, 6, 4, 3, 1], [1, 2, 3, 4, 5], [3, 3, 3, 3]):
        print(f"  prices={str(prices):<22} n={len(prices)}  "
              f"l 跳跃 {_count_left_moves(prices)} 次")

    big = 100_000
    print(f"\n  n = {big} 的最坏情形:")
    for desc, prices in (
        ("严格递减(每轮都刷新最低)", list(range(big, 0, -1))),
        ("严格递增(l 从不移动)", list(range(1, big + 1))),
        ("随机", [random.randint(0, 10**4) for _ in range(big)]),
    ):
        moves = _count_left_moves(prices)
        print(f"    {desc:<26} l 跳跃 {moves:>6} 次   (<= n ? {moves <= big})")
    print("  => 无论输入如何 l 的跳跃次数都不超过 n, 总步数 <= 2n, 故为 O(n)")

    print()
    print("ALL PASSED" if all_ok and mismatch == 0 else "SOME FAILED")
