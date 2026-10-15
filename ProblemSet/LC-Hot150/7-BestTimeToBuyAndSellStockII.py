"""
题号: LeetCode 122. 买卖股票的最佳时机 II (Best Time to Buy and Sell Stock II)
链接: https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-ii/description/
难度: 中等 | 来源: LC Hot 150 (贪心 / 分解引理)

题目描述
--------
给你一个整数数组 prices, 其中 prices[i] 表示某支股票第 i 天的价格。
在每一天, 你可以决定是否购买和/或出售股票。你在任何时候最多只能持有一股股票。
然而, 你可以在同一天多次买卖该股票, 但要确保你持有的股票不超过一股。
返回你能获得的最大利润。

示例
----
示例 1:
    输入: prices = [7,1,5,3,6,4]
    输出: 7
    解释: 第 2 天买(1)、第 3 天卖(5) 得 4; 第 4 天买(3)、第 5 天卖(6) 得 3; 合计 7。

示例 2:
    输入: prices = [1,2,3,4,5]
    输出: 4
    解释: 第 1 天买(1)、第 5 天卖(5) 得 4。

示例 3:
    输入: prices = [7,6,4,3,1]
    输出: 0

约束
----
- 1 <= prices.length <= 3 * 10^4
- 0 <= prices[i] <= 10^4

与 LC 121 的唯一区别: 交易次数限制
-----------------------------------
    LC 121: 只允许【一笔】交易 -> 不能把上涨段拆开累加 -> 需要"滚动前缀最小值"
    LC 122: 交易次数【无限制】  -> 可以随便拆       -> 相邻正差之和

对照实测:
    prices=[1,5,3,4]        LC121(一笔)=4   本题贪心(多笔)=5
    prices=[7,1,5,3,6,4]    LC121(一笔)=5   本题贪心(多笔)=7
[1,5,3,4] 里贪心把 1->5 和 3->4 都吃了(=5), 但那需要两笔交易, 121 不允许。

★ 核心: 为什么"取所有正差"是对的 (证明不显然, 这才是本题考点) ★
------------------------------------------------------------------
引理(分解): 一笔从第 i 天持有到第 j 天的交易, 其利润可拆成连续的单日差价之和:
    prices[j] - prices[i]
        = (prices[i+1]-prices[i]) + (prices[i+2]-prices[i+1]) + ... + (prices[j]-prices[j-1])
  也就是说: 一笔多日交易 ≡ 拆成若干个"当日买、次日卖"的单日交易, 总利润分毫不差。

推论: 题目那句"任何时候最多持有一股"在本题里【不构成任何限制】——
      你想持有多久, 都能零成本地拆成若干个单日持有。

于是问题彻底解耦: 每一天独立决定"要不要持有到明天"
    - 明天涨 -> 持有, 赚 d = prices[t+1] - prices[t]
    - 明天跌 -> 不持有, 赚 0
每天互不影响 => 贪心即最优 => 答案 = 所有正差之和。

形式化证明(上界 + 可达性):
设差分 d[t] = prices[t] - prices[t-1] (t >= 1)。
  上界: 任意合法策略的总利润 = 若干笔交易利润之和 = 差分数组里一个【子集】的和。
        ("最多持有一股" => 交易区间互不重叠 => 每个 d[t] 至多被用一次)
        子集和最大 <= 只取所有正 d[t], 故 答案 <= sum of positive d。
  可达: 对每个 d[t] > 0, 就在第 t-1 天买、第 t 天卖。相邻两组交易在边界处是
        "同一天卖出+买入", 题目明确允许("你可以在同一天多次买卖该股票")。
  上界可达 => 答案 = sum of positive d。 证毕。
  注意: 可达性证明【依赖"同日可买卖"这条规则】。若禁止同日操作, 相邻的单日交易
        就接不起来, 证明会崩。这是容易被忽略的细节。

关于"双指针"的一个提醒(易错点 4 展开)
--------------------------------------
把 LC 121 的跳跃双指针直接搬过来, 写成:
        if prices[r] < prices[l]: l = r
        else: best += prices[r] - prices[l]; l = r
这个写法【结果正确】, 但原因是: l = r 在两个分支里都执行 -> l 恒等于 r-1,
指针已经退化成 r-1 的别名, 什么都不记。它恰好等价于"相邻正差之和"。
结果对, 但理由不是"跳跃双指针在这里成立"。面试被追问"l 有什么用"会答不上来。
值得写成真正让指针有职责的版本(见 maxProfit_valley_peak)。

解法梯度
--------
| 解法                | 时间 | 空间 | 说明                                     |
|---------------------|------|------|------------------------------------------|
| 1 相邻正差之和      | O(n) | O(1) | 标准解, 三行, 面试首选                   |
| 2 谷底-峰顶 双指针  | O(n) | O(1) | 让指针真正有职责, 贴合"买入/卖出日"直觉  |
| 3 状态机 DP         | O(n) | O(1) | cash/hold 两状态, 可推广到 188/309/714   |
| 4 递归 DP(参照实现) | O(n) | O(n) | 仅用于交叉验证, 不是题解                 |

易错点
------
1. 别把本题的贪心误用到 LC 121。两题只差"交易次数限制", 但那一条限制让贪心失效。
   判断依据只有一个: 能不能把上涨段【拆开】累加。

2. 可达性依赖"同一天可以买卖"。读题时要把这句划出来, 否则上界证明少一条腿。

3. prices[r] >= prices[l] 的等号无所谓(相减为 0), 但用 > 语义更贴切("涨了才吃")。

4. 别把"结果对"当成"策略对"。指针退化后恰好等价于相邻差分, 这是巧合而非设计。

复杂度: 时间 O(n) —— 一趟扫描; 空间 O(1) —— 只用一个累加器。
"""


def maxProfit(prices: list[int]) -> int:
    """标准解: 所有正差之和。O(n) / O(1)。

    依据分解引理: 一笔多日交易 = 若干单日交易, 故"最多持有一股"不构成限制,
    于是每天独立决策 -> 贪心最优。
    """
    best = 0
    for i in range(1, len(prices)):
        d = prices[i] - prices[i - 1]
        if d > 0:            # 明天涨就持有, 吃掉这段涨幅
            best += d
        # else: 明天跌就不持有, 赚 0
    return best


def maxProfit_valley_peak(prices: list[int]) -> int:
    """谷底-峰顶双指针: 让指针真正有职责。

    i 先沿下坡走到谷底, 再沿上坡走到峰顶, 收割这一整段; 重复直到数组末尾。
    与 maxProfit 同值, 但保留了"买入日/卖出日"的直觉。O(n) / O(1)。
    """
    n = len(prices)
    best = 0
    i = 0
    while i < n - 1:
        # 下坡: 一路走到谷底(局部最低点)
        while i < n - 1 and prices[i] >= prices[i + 1]:
            i += 1
        valley = prices[i]          # 谷底价 = 这一段的买入价
        # 上坡: 一路走到峰顶(局部最高点)
        while i < n - 1 and prices[i] <= prices[i + 1]:
            i += 1
        best += prices[i] - valley  # 峰顶卖 - 谷底买
    return best


def maxProfit_dp(prices: list[int]) -> int:
    """状态机 DP: cash(空仓最大收益) / hold(持仓最大收益) 两状态滚动。O(n) / O(1)。

    可推广到 LC 188(最多 k 笔) / LC 309(冷冻期) / LC 714(手续费)。
    本题交易次数无限制, 该 DP 会退化成"相邻正差之和"。
    """
    cash, hold = 0, float("-inf")
    for p in prices:
        # 同一天先卖后买用的是旧值(RHS 同时求值), 不会产生"当日空手套利"
        cash, hold = max(cash, hold + p), max(hold, cash - p)
    return cash


def maxProfit_redundant_pointer(prices: list[int]) -> int:
    """反面教材(结果正确但理由错误): 把 LC 121 的跳跃双指针直接搬过来。

    l = r 在两个分支里都执行 -> l 恒等于 r-1 -> 指针退化, 什么都不记。
    结果恰好等于"相邻正差之和", 属于巧合而非设计。保留此函数以便对照。
    """
    if not prices:
        return 0
    l = 0
    best = 0
    for r in range(1, len(prices)):
        if prices[r] < prices[l]:
            l = r
        else:
            best += prices[r] - prices[l]
            l = r
    return best


def _brute(prices: list[int]) -> int:
    """独立参照实现: 递归 DP。每天可选"不动 / 买入 / 卖出", 无交易次数限制。

    仅用于小规模交叉验证(递归深度 O(n), 大数组不可用)。
    """
    from functools import lru_cache

    n = len(prices)

    @lru_cache(maxsize=None)
    def go(i: int, holding: bool) -> int:
        if i == n:
            return 0
        best = go(i + 1, holding)                       # 什么都不做
        if holding:
            best = max(best, prices[i] + go(i + 1, False))   # 卖出
        else:
            best = max(best, -prices[i] + go(i + 1, True))   # 买入
        return best

    result = go(0, False)
    go.cache_clear()
    return result


if __name__ == "__main__":
    # (输入数组, 期望最大利润)
    tests = [
        ([7, 1, 5, 3, 6, 4], 7),        # 官方示例 1
        ([1, 2, 3, 4, 5], 4),           # 官方示例 2
        ([7, 6, 4, 3, 1], 0),           # 官方示例 3: 单调递减
        ([], 0),                        # 空数组(题目保证 n>=1, 防御性)
        ([1], 0),                       # 单元素
        ([1, 2], 1),                    # 最小可交易
        ([2, 1], 0),
        ([3, 3, 3, 3], 0),              # 全相等
        ([1, 5, 3, 4], 5),              # ★ 与 LC 121 分道扬镳的用例(121 只有 4)
        ([2, 4, 1], 2),
        ([1, 2, 3, 4, 5, 6], 5),
        ([6, 5, 4, 3, 2, 1], 0),
        ([0, 0, 1, 0, 1], 2),           # 价格为 0 的下界
        ([0, 10000, 0, 10000], 20000),  # 价格上界 + 两段独立上涨
    ]

    candidates = [
        maxProfit,
        maxProfit_valley_peak,
        maxProfit_dp,
        maxProfit_redundant_pointer,
    ]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for prices, want in tests:
            got = func(prices[:])
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] prices={str(prices):<24} -> {got} (期望 {want})")
        print()

    # 随机交叉验证: 三个实现 + 反面教材 vs 递归 DP 参照
    print("===== 随机交叉验证 (vs 递归 DP 参照) =====")
    import random

    random.seed(20261009)
    mismatch = 0
    trials = 0
    for _ in range(3000):
        n = random.randint(0, 13)
        prices = [random.randint(0, 12) for _ in range(n)]
        want = _brute(prices)
        for func in candidates:
            trials += 1
            got = func(prices[:])
            if got != want:
                mismatch += 1
                if mismatch <= 3:
                    print(f"[FAIL] {func.__name__} prices={prices} -> {got}, 期望 {want}")
    print(f"{trials} 次调用, 不一致次数 = {mismatch}")

    # 印证: 退化指针版与相邻正差之和恒等
    print("\n===== 印证: 退化指针版 == 相邻正差之和 =====")
    same = True
    for _ in range(3000):
        n = random.randint(0, 25)
        prices = [random.randint(0, 8) for _ in range(n)]
        if maxProfit_redundant_pointer(prices) != maxProfit(prices):
            same = False
            print(f"  不等: {prices}")
    print(f"  3000 组随机用例结果完全一致: {same}")

    # 关键对照: 同一贪心用于 LC 121 会错
    print("\n===== 对照: 同样的贪心用在 LC 121(只许一笔) 就错了 =====")

    def _lc121(prices: list[int]) -> int:
        best, mn = 0, float("inf")
        for p in prices:
            mn = min(mn, p)
            best = max(best, p - mn)
        return best

    for prices in ([1, 5, 3, 4], [7, 1, 5, 3, 6, 4], [2, 4, 1]):
        print(f"  prices={str(prices):<20} LC121(一笔)={_lc121(prices):<4} "
              f"LC122(多笔)={maxProfit(prices)}")

    print()
    print("ALL PASSED" if all_ok and mismatch == 0 else "SOME FAILED")
