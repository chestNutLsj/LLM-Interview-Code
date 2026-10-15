"""
题号: LeetCode 274. H 指数 (H-Index)
链接: https://leetcode.cn/problems/h-index/description/
难度: 中等 | 来源: LC Hot 150 (桶计数 / 单调性)

题目描述
--------
给你一个整数数组 citations, 其中 citations[i] 表示研究者的第 i 篇论文被引用的次数。
计算并返回该研究者的 h 指数。

h 指数: 他(她)至少发表了 h 篇论文, 并且至少有 h 篇论文被引用次数大于等于 h。
如果 h 有多种可能的值, h 指数是其中最大的那个。

示例
----
示例 1:
    输入: citations = [3,0,6,1,5]
    输出: 3
    解释: 有 3 篇论文每篇至少被引用 3 次, 其余两篇不多于 3 次, 所以 h = 3。

示例 2:
    输入: citations = [1,3,1]
    输出: 1

约束
----
- n == citations.length
- 1 <= n <= 5000
- 0 <= citations[i] <= 1000

★ 这题不该用 DP —— 先看信号, 再看工具 ★
------------------------------------------
DP 的适用信号(必须同时满足):
    (a) 重叠子问题: 同一个子问题被反复求解;
    (b) 最优子结构: 全局最优 = 子问题最优的组合。
本题两个都不满足: 我们要找的是"满足条件的最大的 h" —— 这是一个【搜索/判定】问题,
不是"构造最优解"问题。硬套 DP 只会把简单问题复杂化。

本题真正可利用的结构是【单调性】:
    判定函数 f(h) = #{i : citations[i] >= h}
    f(h) 随 h 减小而【非单调递减】, 而 h 本身在减小
    => 一旦 f(h) >= h 成立, 对更小的 h 也永远成立
    => 可以从大到小扫一次就停, 或者二分。
"单调性"与"最优子结构"是两个完全不同的解题信号:
    看到"求满足某性质的最大/最小值" -> 先想 单调性 + 二分, 而不是 DP。

★ 一个常见误区: 把 DP 状态设计成"逐篇论文"★
--------------------------------------------
容易想到的状态是"某篇论文的引用量是否满足当前 h 的需求"。
若逐篇记录, 状态空间是
    (c[0] >= h) x (c[1] >= h) x ... x (c[n-1] >= h)
即 2^n 级别 —— 状态爆炸, 而且论文之间毫无依赖, 记录它们没有意义。

【DP 状态设计原则】当发现状态要"逐个体记录"时, 先问: 能不能改成"计数/聚合"?

把状态从"某篇论文"改成"有多少篇论文":
    suffix[h] = 有多少篇论文的引用量 >= h        <-- 状态是一个计数, 不是 n 个布尔量
递推:
    suffix[h] = suffix[h+1] + cnt[h]
基例: 从 h = n 向下推, 初始 suffix[n+1] = 0 (实现时用滚动变量 total = 0)
这就是【后缀和 DP】。而且每个状态只依赖"下一个"状态(链式依赖),
所以整张表可以用【一个变量滚动掉】—— 这正是桶计数法的实现。

面试话术: 说"桶计数 + 后缀和"比说"DP"更准确、更专业。

解法梯度
--------
| 解法              | 时间                | 空间 | 关键点                       |
|-------------------|---------------------|------|------------------------------|
| 1 暴力枚举 h      | O(n * min(n, maxC)) | O(1) | 每个 h 重新数一遍            |
| 2 排序 + 扫描     | O(n log n)          | O(1)* | 降序后第 i 个是否 >= i+1     |
| 3 桶计数 + 后缀和 | O(n)                | O(n) | ★ 把引用量截断到 n, 本文件主解|
| 4 二分 h          | O(n log n)          | O(1) | 利用 f(h) 的单调性           |

* Python 的 sorted() 会用 O(n) 临时空间(Timsort); C++ std::sort 才是 O(log n) 栈。

★ 桶计数法的核心技巧: 把引用量截断到 n ★
----------------------------------------
n = 5 时: [3,0,6,1,5] --min(c,n)--> [3,0,5,1,5]  (6 被压成 5)
cnt[0..5] = [1,1,0,1,0,2]
h=5: total = 0+2 = 2  2>=5? 否
h=4: total = 2+0 = 2  2>=4? 否
h=3: total = 2+1 = 3  3>=3? 是 -> 返回 3

为什么可以截断? 因为 h <= n。所以引用量 6 和 5 在本题里完全等价 ——
它们都足以满足任何 h <= 5 的需求。
直觉: 论文的引用量一旦超过论文总数, 多出来的部分永远不会成为瓶颈
      (因为 h 不可能超过 n)。

这一步把值域从 [0, 1000] 压到 [0, n], 桶大小只需 n+1 —— 这正是计数排序的核心思想。

为什么 h 的上界是 min(n, max(citations)):
    h <= n               : 要有 h 篇论文, 而总共只有 n 篇;
    h <= max(citations)  : 这 h 篇每篇引用都 >= h, 故最大值必然 >= h。

易错点
------
1. ★ h 必须从大到小扫 ★
   第一个 total >= h 的就是答案(要最大的 h)。从小到大扫会拿到最小的。

2. ★ cnt 的大小是 n+1 ★ 下标 0..n。

3. ★ 截断写 c if c < n else n, 别写成 min(c, n-1) ★
   写错的话 n 号桶永远用不上, 会漏计那些引用量 >= n 的论文。

4. 排序法要用【降序】, 判据是 c >= i+1 而不是 c > i (差一)。

5. 全 0 数组 [0,0,0] -> h = 0 (h=0 天然成立, 不需要任何论文)。

6. n = 0 时返回 0 (题目保证 n >= 1, 防御性处理)。

复杂度: 时间 O(n) —— 一趟建桶 + 一趟从 n 扫到 0, 均为 O(n);
        空间 O(n) —— 桶数组大小 n+1。
"""


def hIndex(citations: list[int]) -> int:
    """主解: 桶计数 + 后缀和。O(n) / O(n)。

    核心: 把引用量截断到 n (因为 h <= n), 再用后缀和求 #{citations >= h}。
    """
    n = len(citations)
    cnt = [0] * (n + 1)                  # 桶: cnt[v] = 引用量恰好(截断后)为 v 的论文数
    for c in citations:
        cnt[c if c < n else n] += 1      # 截断: >= n 的统统进 n 号桶

    total = 0                            # 滚动变量, 即 suffix[h] = #{citations >= h}
    for h in range(n, -1, -1):           # h 从大到小: 第一个满足的就是最大 h
        total += cnt[h]                  # suffix[h] = suffix[h+1] + cnt[h]
        if total >= h:
            return h
    return 0


def hIndex_sort(citations: list[int]) -> int:
    """排序 + 扫描。O(n log n) / O(1) 额外空间(不含排序自身开销)。

    降序后前 i+1 篇就是引用量最高的 i+1 篇;
    若第 i 篇(0-indexed)的引用量 >= i+1, 则这 i+1 篇都 >= i+1, 故 h 至少是 i+1。
    """
    ordered = sorted(citations, reverse=True)
    h = 0
    for i, c in enumerate(ordered):
        if c >= i + 1:
            h = i + 1
        else:
            break                        # 后面只会更小, 直接停
    return h


def hIndex_brute(citations: list[int]) -> int:
    """暴力解: 枚举 h, 每个 h 重新数一遍。O(n * min(n, maxC)) / O(1)。

    注意 h 的上界是 min(n, max(citations)), 不是固定值:
        h <= n              (要有 h 篇论文)
        h <= max(citations) (这 h 篇每篇引用 >= h)
    """
    if not citations:
        return 0
    limit = min(len(citations), max(citations))
    best = 0
    for h in range(1, limit + 1):
        if sum(1 for c in citations if c >= h) >= h:
            best = h
    return best


def hIndex_binary(citations: list[int]) -> int:
    """二分 h: 利用 f(h) = #{citations >= h} 关于 h 的单调性。O(n log n) / O(1)。

    f(h) >= h 是一个单调谓词(一旦成立, 对更小的 h 也成立), 故可二分找最大 h。
    """
    n = len(citations)
    lo, hi, ans = 0, n, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if sum(1 for c in citations if c >= mid) >= mid:
            ans = mid
            lo = mid + 1                 # 试试更大的 h
        else:
            hi = mid - 1
    return ans


def _count_at_least(citations: list[int], h: int) -> int:
    """辅助: f(h) = #{citations >= h}, 用于演示单调性(非题解)。"""
    return sum(1 for c in citations if c >= h)


if __name__ == "__main__":
    # (输入数组, 期望 h 指数)
    tests = [
        ([3, 0, 6, 1, 5], 3),           # 官方示例 1
        ([1, 3, 1], 1),                 # 官方示例 2
        ([], 0),                        # 空数组(题目保证 n>=1, 防御性)
        ([0], 0),                       # 单篇 0 引用
        ([100], 1),                     # ★ 单篇高引用: h 上界被 n 卡住
        ([0, 0, 0], 0),                 # 全 0
        ([1, 1], 1),
        ([11, 15], 2),                  # n=2 卡住上界
        ([1, 2, 3, 4, 5], 3),
        ([5, 4, 3, 2, 1], 3),           # 与上一行同集合不同顺序
        ([4, 4, 4, 4], 4),              # 全相等
        ([0, 1, 2], 1),
        ([1000, 1000, 1000], 3),        # 取到值域上界
        ([0, 0, 4, 4], 2),              # 引用量分布两极
    ]

    candidates = [hIndex, hIndex_sort, hIndex_brute, hIndex_binary]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for citations, want in tests:
            got = func(citations[:])
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] citations={str(citations):<24} -> {got} (期望 {want})")
        print()

    # 随机交叉验证: 三个优化解 vs 暴力解
    print("===== 随机交叉验证 (vs 暴力解) =====")
    import random

    random.seed(274)
    mismatch = 0
    trials = 0
    for _ in range(4000):
        n = random.randint(0, 30)
        citations = [random.randint(0, 40) for _ in range(n)]
        want = hIndex_brute(citations)
        for func in (hIndex, hIndex_sort, hIndex_binary):
            trials += 1
            got = func(citations[:])
            if got != want:
                mismatch += 1
                if mismatch <= 3:
                    print(f"[FAIL] {func.__name__} citations={citations} -> {got}, 期望 {want}")
    print(f"{trials} 次调用, 不一致次数 = {mismatch}")

    # 结构演示: 单调性
    print("\n===== 结构演示: f(h) = #(citations >= h) 的单调性 =====")
    demo = [3, 0, 6, 1, 5]
    print(f"  citations = {demo}  (n = {len(demo)})")
    print(f"  {'h':>3}{'f(h)':>8}{'f(h) >= h ?':>14}")
    for h in range(len(demo), -1, -1):
        f = _count_at_least(demo, h)
        print(f"  {h:>3}{f:>8}{('  是' if f >= h else '  否'):>14}")
    print("  f(h) 随 h 减小而非递减, h 本身在减小 => 一旦满足就永远满足")
    print("  => 这就是可以【从大到小扫一次就停】或【二分】的原因")

    # 结构演示: 桶计数 + 截断到 n
    print("\n===== 结构演示: 桶计数如何工作(含截断到 n) =====")
    citations = [3, 0, 6, 1, 5]
    n = len(citations)
    cnt = [0] * (n + 1)
    for c in citations:
        cnt[c if c < n else n] += 1
    print(f"  citations = {citations}, n = {n}")
    print(f"  截断 min(c, n) -> {[min(c, n) for c in citations]}   (6 被压成 5)")
    print(f"  cnt[0..n] = {cnt}")
    total = 0
    for h in range(n, -1, -1):
        total += cnt[h]
        print(f"    h={h}: total = {total}   {'total >= h -> 返回 ' + str(h) if total >= h else 'total < h, 继续'}")
        if total >= h:
            break

    # 对照: 同样的"逐篇论文"DP 状态为什么会爆炸
    print("\n===== 对照: 为什么「逐篇论文」的 DP 状态不能用 =====")
    for n in (5, 10, 20, 50):
        print(f"  n = {n:>2} 篇论文 -> 若逐篇记录是否满足 h, 状态空间 = 2^{n} = {2**n:,}")
    print("  而改成「有多少篇满足」后, 状态空间 = n+1 个计数")
    print("  => DP 状态设计原则: 状态要「聚合」, 不要「逐个体」")

    print()
    print("ALL PASSED" if all_ok and mismatch == 0 else "SOME FAILED")
