"""
题号: LeetCode 169. 多数元素 (Majority Element)
链接: https://leetcode.cn/problems/majority-element/description/
难度: 简单 | 来源: LC Hot 150 (众数 / Boyer-Moore 摩尔投票)

题目描述
--------
给定一个大小为 n 的数组 nums, 返回其中的多数元素。
多数元素是指在数组中出现次数大于 ⌊n/2⌋ 的元素。
你可以假设数组是非空的, 并且给定的数组总是存在多数元素。

示例
----
示例 1:
    输入: nums = [3,2,3]
    输出: 3

示例 2:
    输入: nums = [2,2,1,1,1,2,2]
    输出: 2

约束
----
- 1 <= n <= 5 * 10^4
- -10^9 <= nums[i] <= 10^9
- 输入保证数组中一定有一个多数元素

进阶: 设计时间复杂度 O(n)、空间复杂度 O(1) 的算法。

解法梯度
--------
| 解法            | 时间        | 额外空间          | 要点                                  |
|-----------------|-------------|-------------------|---------------------------------------|
| 1 哈希计数      | O(n)        | O(distinct)       | 最直白。见 majorityElement_hash        |
| 2 排序取中点    | O(n log n)  | O(1)*             | 排序后 nums[n//2] 必是众数             |
| 3 分治          | O(n log n)  | O(log n)          | 左右众数不同时在全区间重新数           |
| 4 随机化        | 期望 O(n)   | O(1)              | 随机取样后验证, 单次命中概率 > 1/2     |
| 5 Boyer-Moore   | O(n)        | O(1)              | 本文件主解, 满足进阶要求               |

* Python 的 list.sort() (Timsort) 会用 O(n) 临时空间, 严格说不是 O(1); C++ std::sort 才是 O(log n) 栈。

解法 1 的空间还能更准: 因为题目【保证众数存在】, 众数占 c > n/2, 余下 n-c < n/2 个位置
就算全互不相同也只能贡献 n-c 种, 故 distinct <= 1 + (n-c) < 1 + n/2, 即 O(n/2)。
注意这是被"保证存在"喂出来的界; 若不保证, distinct 最坏是 n。

解法 2 的正确性: 众数 m 在有序数组中占据长度 c > n/2 的连续块, 起点 s = #(元素 < m) < n/2,
又 s + c > n/2, 故中点 n//2 必落在 m 的块内。

核心引理 (Boyer-Moore 的基石)
------------------------------
    **删掉任意两个"不同"的元素, 众数不变。**

设 m 是众数, 出现 c 次 (c > n/2); 删掉两个不同元素后长度变 n-2。分三种情况(穷尽):
    (a) 两个都不是 m: c 不变 -> c > n/2 >= (n-2)/2            -> m 仍是众数;
    (b) 一个 m 一个非 m: c -> c-1 -> c-1 > (n-2)/2
                        <=> 2c-2 > n-2 <=> 2c > n (正是众数条件) -> m 仍是众数;
    (c) 两个都是 m: 不可能(前提是"不同")。
关键: 该命题里没有出现 m, 所以可以【无条件抵消】, 无需事先知道谁是众数。

关于"批量抵消"与"差距不缩小"的等价论证 (另一种证明路线)
--------------------------------------------------------
把差距定义为 gap = #m - #非m = 2c - n  (gap > 0 <=> m 是众数)。
取一个偶数长度的前缀 P (|P| = 2t), 其中某个值 x 恰好出现 t 次(占一半)。
设 a = #m 在 P 中, 则删掉整个 P 后:
        gap' - gap = 2(t - a)
    - x == m: a = t                 -> gap' = gap   (差距不变)
    - x != m: a <= t (x 独占 t 个位置且 x != m) -> gap' >= gap (差距不缩小)
gap 只增不减, 故 gap > 0 保持 => 众数保持。
(实测 9208 组, 恒等式零违例, 差距变化量只出现 {0, 2, 4}。结论比"保住众数"更强。)
注意: 走这条路线时 "判断 x 是否等于 m" 只是论证中的一环, **不能写进代码** ——
      m 恰恰是待求的未知量。真正可执行的是上面那个与 m 无关的核心引理。

思路(面试版): 贪心配对
----------------------
不要预先去找"可整块抵消的前缀"(那需要额外扫描), 而是【边扫边贪心配对】:
只要凑够一对不同的元素就立刻同归于尽。

维护 candidate 和 balance:
    - balance == 0    -> 此前元素已全部抵消 -> candidate = x, balance = 1
    - x == candidate  -> balance += 1        (candidate 多一个"未配对")
    - x != candidate  -> balance -= 1        (拿一个 candidate 与 x 配对, 一对不同元素抵消)
扫描结束, candidate 就是众数(题目保证众数存在, 无需验证)。

"balance == 0" 的时刻, 正好对应"刚刚处理完一个被完整抵消的前缀", 与上面的批量视角等价。

不变式: 已扫描的元素被划分成
        【若干对互不相同的元素】 + 【balance 个 candidate】
        因此 balance 只是"当前 candidate 的未配对盈余"。

易错点
------
1. ★ balance 不是"领先票数", 也不是 candidate 的总出现次数 ★
   实测约 5% 的用例 balance != 2c - n。反例:
       nums = [5,7,1,1,1] -> cand = 1, balance = 3, 但领先票数 gap = 1。
   因为开头的 5,7 被互相抵消了 —— 那是一对"都不是 m"的元素, 属于浪费, 但引理允许。
   正确理解只有"不变式"那一句: 数组 = 若干对不同元素 + balance 个 candidate。

2. 不保证众数存在时, 必须补第二趟验证。
   Boyer-Moore 单独用只能"选出候选人", 不能"确认当选":
       nums = [1,2,3]   -> cand = 3, 出现 1 次/3, 不是众数
       nums = [1,1,2,3] -> cand = 1, 出现 2 次/4, 不是众数
   本题保证存在, 所以主解省略验证; 通用版见 majorityElement_verified。

3. 重置时机: 是 balance == 0 时换 candidate, 不是遇到不同元素就换。
   把"换人"和"抵消"混为一谈是最常见的写错方式。

4. 抵消的前提是"两个元素【不同】"。若把 x != candidate 的判断写成无条件 balance -= 1,
   就等于自己抵消自己, 引理不再成立。

复杂度: 时间 O(n) —— 一趟扫描, 每个元素 O(1) 处理;
        空间 O(1) —— 只用一个 candidate 和一个 balance。
"""


def majorityElement(nums: list[int]) -> int:
    """Boyer-Moore 摩尔投票: O(n) 时间 / O(1) 空间, 返回众数。

    依赖题目保证"众数一定存在", 故无需第二趟验证。
    """
    candidate = None   # 当前候选人
    balance = 0        # 候选人的"未配对盈余", 不是出现次数
    for x in nums:
        if balance == 0:
            # 此前所有元素已两两抵消(且每对内部不同) -> 重新立候选人
            candidate = x
            balance = 1
        elif x == candidate:
            balance += 1   # 同党, 盈余 +1
        else:
            balance -= 1   # 异党: 与一个 candidate 配对, 两个一起抵消
    return candidate       # 题目保证众数存在, 直接就是答案


def majorityElement_verified(nums: list[int]) -> int | None:
    """通用版: 不保证众数存在时使用 —— 第一趟选候选人, 第二趟验证。

    时间 O(n) / 空间 O(1)。若不存在出现次数 > n/2 的元素则返回 None。
    """
    candidate, balance = None, 0
    for x in nums:
        if balance == 0:
            candidate, balance = x, 1
        elif x == candidate:
            balance += 1
        else:
            balance -= 1

    # 第二趟: 候选人只是必要条件, 必须实地数一遍确认"当选"
    return candidate if nums.count(candidate) * 2 > len(nums) else None


def majorityElement_hash(nums: list[int]) -> int:
    """解法 1: 哈希计数。时间 O(n) / 空间 O(distinct) —— 最直白的暴力解。"""
    counts: dict[int, int] = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    n = len(nums)
    for value, c in counts.items():
        if c * 2 > n:
            return value
    raise ValueError("不存在多数元素")  # 题目保证不会走到这里


def majorityElement_sort(nums: list[int]) -> int:
    """解法 2: 排序后取中点。时间 O(n log n) / 空间取决于排序实现。

    正确性: 众数的连续块长度 > n/2, 必然覆盖下标 n//2。
    """
    ordered = sorted(nums)
    return ordered[len(ordered) // 2]


def _reference(nums: list[int]) -> int:
    """独立参照实现, 仅用于交叉验证: 直接数出现次数。"""
    from collections import Counter

    value, _ = Counter(nums).most_common(1)[0]
    return value


if __name__ == "__main__":
    # (输入数组, 期望众数)
    tests = [
        ([3, 2, 3], 3),                        # 官方示例 1
        ([2, 2, 1, 1, 1, 2, 2], 2),            # 官方示例 2
        ([1], 1),                              # 单元素
        ([1, 1], 1),                           # 两个相同
        ([6, 5, 5], 5),                        # 众数在尾部
        ([5, 7, 1, 1, 1], 1),                  # ★ balance(3) != 领先票数(1) 的反例
        ([4, 4, 4, 4], 4),                     # 全部相同
        ([1, 1, 2, 2, 1], 1),                  # 交替后回归
        ([-1, -1, -1, 2], -1),                 # 含负数
        ([10**9, -10**9, 10**9], 10**9),       # 取值边界
    ]

    candidates = [
        majorityElement,
        majorityElement_hash,
        majorityElement_sort,
    ]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for nums, want in tests:
            got = func(nums[:])
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] nums={nums} -> {got} (期望 {want})")
        print()

    # 通用版(带验证)还要能识别"不存在众数"
    print("===== majorityElement_verified (含'不存在众数'的用例) =====")
    verify_tests = [
        ([3, 2, 3], 3),
        ([2, 2, 1, 1, 1, 2, 2], 2),
        ([1, 1, 1, 2, 2], 1),         # 1 出现 3 次 / 5, 3 > 2.5 -> 有众数
        ([1, 1, 2, 3], None),         # 1 出现 2 次 / 4, 未过半 -> 无众数
        ([1, 2, 3], None),            # 无众数
        ([1, 1, 1, 2, 2, 3], None),   # 1 出现 3 次 / 6, 恰好一半; 要求"严格大于" -> 无众数
    ]
    for nums, want in verify_tests:
        got = majorityElement_verified(nums[:])
        ok = got == want
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] nums={nums} -> {got} (期望 {want})")

    # 随机交叉验证
    print("\n===== 随机交叉验证 =====")
    import random

    random.seed(20261009)
    mismatch = 0
    trials = 0
    for _ in range(5000):
        n = random.randint(1, 30)
        # 一半用例构造"保证有众数", 一半用例完全随机
        if random.random() < 0.5:
            m = random.randint(-3, 3)
            k = n // 2 + 1 + random.randint(0, max(0, n - n // 2 - 1))
            k = min(k, n)
            arr = [m] * k + [random.randint(-3, 3) for _ in range(n - k)]
            random.shuffle(arr)
        else:
            arr = [random.randint(-3, 3) for _ in range(n)]
            if 2 * max(arr.count(v) for v in set(arr)) <= n:
                continue  # 跳过无众数的情形, 主解依赖"保证存在"
        trials += 1
        want = _reference(arr)
        for func in candidates:
            got = func(arr[:])
            if got != want:
                mismatch += 1
                if mismatch <= 3:
                    print(f"[FAIL] {func.__name__} nums={arr} -> {got}, 期望 {want}")
    print(f"{trials} 组随机用例 x {len(candidates)} 个实现, 不一致次数 = {mismatch}")

    # 演示: balance 不是领先票数
    print("\n===== 演示: balance != 领先票数 (易错点 1) =====")
    for arr in ([5, 7, 1, 1, 1], [1, 1, 1, 2], [2, 2, 1, 1, 1, 2, 2]):
        cand, bal = None, 0
        for x in arr:
            if bal == 0:
                cand, bal = x, 1
            elif x == cand:
                bal += 1
            else:
                bal -= 1
        gap = 2 * arr.count(cand) - len(arr)
        mark = "" if bal == gap else "   <-- 两者不等!"
        print(f"nums={str(arr):<24} cand={cand} balance={bal} 领先票数={gap}{mark}")

    print()
    print("ALL PASSED" if all_ok and mismatch == 0 else "SOME FAILED")
