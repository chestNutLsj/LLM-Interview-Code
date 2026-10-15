"""
题号: LeetCode 189. 轮转数组 (Rotate Array)
链接: https://leetcode.cn/problems/rotate-array/description/
难度: 中等 | 来源: LC Hot 150 (数组原地操作)

题目描述
--------
给定一个整数数组 nums, 将数组中的元素向右轮转 k 个位置, 其中 k 是非负数。

示例
----
示例 1:
    输入: nums = [1,2,3,4,5,6,7], k = 3
    输出: [5,6,7,1,2,3,4]
    解释:
        向右轮转 1 步: [7,1,2,3,4,5,6]
        向右轮转 2 步: [6,7,1,2,3,4,5]
        向右轮转 3 步: [5,6,7,1,2,3,4]

示例 2:
    输入: nums = [-1,-100,3,99], k = 2
    输出: [3,99,-1,-100]

约束
----
- 1 <= nums.length <= 10^5
- -2^31 <= nums[i] <= 2^31 - 1
- 0 <= k <= 10^5

进阶:
- 尽可能想出更多的解决方案, 至少有三种不同的方法可以解决这个问题。
- 你可以使用空间复杂度为 O(1) 的原地算法解决这个问题吗?

解法梯度
--------
| 解法        | 时间     | 空间 | 写入次数 | 是否纯 swap | 备注                       |
|-------------|----------|------|----------|-------------|----------------------------|
| 1 辅助数组  | O(n)     | O(n) | n        | 否          | 最直白, 不满足进阶要求     |
| 2 逐格模拟  | O(n*k)   | O(1) | n*k      | 否          | 整体挪一格, 重复 k 次      |
| 3 三次翻转  | O(n)     | O(1) | ~2n      | 是 ★        | 本文件主解, 面试首推       |
| 4 循环替换  | O(n)     | O(1) | n        | 否(带 temp) | 写次数最少, 但最难写对     |

为什么"逐格模拟"慢: 每个元素被搬 k 次 -> O(n*k)。n、k 都能到 10^5, 最坏 10^10 次操作。
改进方向只有一句话: 让每个元素只搬 O(1) 次。
  - 三次翻转: 每个元素最多参与两次翻转(整体一次 + 所在段一次) -> 常数次;
  - 循环替换: 每个元素恰好搬一次 -> 写入次数 = n, 是理论下界。

思路(面试版): 三次翻转 —— 全程只有 swap
----------------------------------------
把数组切成两段 A | B, 其中 A = 前 n-k 个, B = 后 k 个。目标是 A|B -> B|A。

核心恒等式:
        reverse(X · Y) = reverse(Y) · reverse(X)

于是三步:
        ① 翻转整体          A|B        -> rev(B)|rev(A)
        ② 翻转前 k 个        rev(B)|... -> B|rev(A)      (前 k 个恰好就是 rev(B))
        ③ 翻转后 n-k 个      B|rev(A)   -> B|A       ✅

以 nums=[1,2,3,4,5,6,7], k=3 为例:
        初始           [1, 2, 3, 4, 5, 6, 7]
        翻转整体       [7, 6, 5, 4, 3, 2, 1]
        翻转前 k=3 个  [5, 6, 7, 4, 3, 2, 1]
        翻转剩余 4 个  [5, 6, 7, 1, 2, 3, 4]   <- 完成

每一次"翻转"就是最朴素的双指针 swap:
        while l < r:
            nums[l], nums[r] = nums[r], nums[l]
            l += 1; r -= 1
所以整个算法就是一串 swap, 不需要任何临时数组。

思路: 循环替换(第四种解法)
--------------------------
从某个起点出发, 把元素直接送到它的目标位置 (i + k) % n, 接住被顶掉的元素继续走,
像接力一样沿环走一圈。
    k=3, n=7:  0 -> 3 -> 6 -> 2 -> 5 -> 1 -> 4 -> 回到 0   (gcd(7,3)=1, 一个环走完)
当 gcd(n, k) > 1 时会形成多个环, 需要换起点:
    - 环的长度 = n / gcd(n, k)
    - 环的个数 = gcd(n, k)
    n=4, k=2 (gcd=2): 两个环  0->2->0 与 1->3->1

实现上用 count 统计已就位元素个数来终止, 比显式算 gcd 更不容易出错:
    外层 while count < n, 每走完一个环就 start += 1 换起点。

实测写次数对比 (n=1000, k=300):
    逐格模拟 300000 次(300 n) / 三次翻转 2000 次(2.00 n) / 循环替换 1000 次(1.00 n)

易错点
------
1. ★ k %= n 必须做 ★
   约束里 k 最大 10^5, 而 n 最小 1。k 是 n 的整数倍时应当原地不动。
   忘了取模会越界或白转。另外 n == 0 时要先返回, 否则 k %= n 直接 ZeroDivisionError。

2. ★ 左旋 / 右旋别搞混 ★
   上面"整体 -> 前段 -> 后段"的顺序是**右旋 k**。
   左旋 k 有个偷懒办法: 左旋 k 等价于右旋 (n-k), 即令 k = (n - k) % n 后套用同一套。

3. 翻转的边界要能容忍空段。
   k == 0 时 reverse(0, k-1) 变成 reverse(0, -1), while l < r 直接不执行, 是空操作;
   此时三次翻转退化为"整体翻转两次" = 恒等, 结果正确(只是白做两次)。
   (Python 里 l=0, r=-1 时 0 < -1 为假, 天然安全; 若换语言要注意别越界。)

4. 循环替换的两个经典 bug:
   - 忘了每次走完环后推进 start -> 漏掉后面的环, 死循环;
   - 环内终止条件写成 cur == start 但起步时没先把 nums[start] 装进 prev -> 丢元素。
   用 count 计数兜底最稳: count 到 n 就整体结束。

复杂度: 时间 O(n) —— 三次翻转各扫一遍, 总访问 O(n); 循环替换每个元素恰好处理一次。
        空间 O(1) —— 只用常数个下标/临时变量。
"""


def _reverse(nums: list[int], l: int, r: int) -> None:
    """把 nums[l..r] 原地翻转 (闭区间), 纯 swap。"""
    while l < r:
        nums[l], nums[r] = nums[r], nums[l]
        l += 1
        r -= 1


def rotate(nums: list[int], k: int) -> None:
    """主解: 三次翻转。原地右旋 k 步, O(n) 时间 / O(1) 空间, 全程只有 swap。

    依赖恒等式 reverse(X·Y) = reverse(Y)·reverse(X)。
    """
    n = len(nums)
    if n == 0:
        return
    k %= n  # k 可能 >= n; k 为 n 的倍数时应当原地不动
    # ① 整体翻转:      A|B      -> rev(B)|rev(A)
    _reverse(nums, 0, n - 1)
    # ② 翻转前 k 个:   rev(B)   -> B
    _reverse(nums, 0, k - 1)
    # ③ 翻转后 n-k 个: rev(A)   -> A
    _reverse(nums, k, n - 1)


def rotate_left(nums: list[int], k: int) -> None:
    """左旋 k 步。左旋 k 等价于右旋 (n-k), 直接复用 rotate。"""
    n = len(nums)
    if n == 0:
        return
    rotate(nums, (n - k) % n)


def rotate_cycle(nums: list[int], k: int) -> None:
    """解法 4: 循环替换(沿环接力)。每个元素恰好写一次, 写入次数 = n, 是理论下界。

    O(n) 时间 / O(1) 空间。当 gcd(n,k) > 1 时存在多个环, 用 start 逐个作为起点;
    用 count 统计已就位个数作为终止条件, 避免显式求 gcd。
    """
    n = len(nums)
    if n == 0:
        return
    k %= n
    if k == 0:
        return

    count = 0    # 已就位的元素个数
    start = 0    # 当前环的起点
    while count < n:
        cur = start
        carried = nums[cur]  # 手上拿着的元素(它要被送到 (cur+k) % n)
        while True:
            nxt = (cur + k) % n
            # 先取走目标位置的原值给下一棒, 再把手上这个放下
            nums[nxt], carried = carried, nums[nxt]
            cur = nxt
            count += 1
            if cur == start:  # 环走完一圈
                break
        start += 1            # 换下一个环的起点


def rotate_naive(nums: list[int], k: int) -> None:
    """解法 2: 逐格模拟。整体挪一格, 重复 k 次。O(n*k) 时间 / O(1) 空间 —— 慢, 仅作对照。"""
    n = len(nums)
    if n == 0:
        return
    k %= n
    for _ in range(k):
        last = nums[-1]
        for i in range(n - 1, 0, -1):
            nums[i] = nums[i - 1]
        nums[0] = last


def _reference(nums: list[int], k: int) -> list[int]:
    """独立参照实现(解法 1: 切片辅助), 仅用于交叉验证。"""
    n = len(nums)
    if n == 0:
        return []
    k %= n
    return nums[-k:] + nums[:-k] if k else nums[:]


if __name__ == "__main__":
    # (输入数组, k, 期望结果) —— 均为右旋
    tests = [
        ([1, 2, 3, 4, 5, 6, 7], 3, [5, 6, 7, 1, 2, 3, 4]),   # 官方示例 1
        ([-1, -100, 3, 99], 2, [3, 99, -1, -100]),           # 官方示例 2
        ([1, 2], 0, [1, 2]),                                 # k = 0
        ([1, 2], 2, [1, 2]),                                 # k = n, 原地不动
        ([1, 2], 5, [2, 1]),                                 # k > n, 需要取模 (5 % 2 = 1)
        ([1], 0, [1]),                                       # 单元素
        ([1], 100000, [1]),                                  # 单元素 + 大 k
        ([1, 2, 3, 4], 2, [3, 4, 1, 2]),                     # gcd(4,2)=2, 两个环
        ([1, 2, 3, 4, 5, 6], 4, [3, 4, 5, 6, 1, 2]),         # gcd(6,4)=2
        ([1, 2, 3, 4, 5, 6, 7, 8, 9], 6, [4, 5, 6, 7, 8, 9, 1, 2, 3]),  # gcd(9,6)=3
    ]

    all_ok = True
    for func in (rotate, rotate_cycle, rotate_naive):
        print(f"===== {func.__name__} =====")
        for nums, k, want in tests:
            arr = nums[:]
            func(arr, k)
            ok = arr == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] nums={nums}, k={k} -> {arr} (期望 {want})")
        print()

    # 左旋: 用右旋 (n-k) 实现, 单独验证
    print("===== rotate_left (左旋) =====")
    left_tests = [
        ([1, 2, 3, 4, 5], 2, [3, 4, 5, 1, 2]),
        ([1, 2, 3, 4, 5, 6, 7], 3, [4, 5, 6, 7, 1, 2, 3]),
        ([1, 2, 3], 0, [1, 2, 3]),
    ]
    for nums, k, want in left_tests:
        arr = nums[:]
        rotate_left(arr, k)
        ok = arr == want
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] nums={nums}, k={k} -> {arr} (期望 {want})")
    print()

    # 随机交叉验证: 三种原地解法 vs 切片参照实现
    print("===== 随机交叉验证 (含 k > n) =====")
    import random

    random.seed(20261009)
    mismatch = 0
    trials = 0
    for _ in range(4000):
        n = random.randint(0, 30)
        base = [random.randint(-5, 5) for _ in range(n)]
        k = random.randint(0, 60)  # 故意让 k 远大于 n
        want = _reference(base, k)
        for func in (rotate, rotate_cycle, rotate_naive):
            arr = base[:]
            func(arr, k)
            trials += 1
            if arr != want:
                mismatch += 1
                if mismatch <= 3:
                    print(f"[FAIL] {func.__name__} nums={base}, k={k} -> {arr}, 期望 {want}")
    print(f"{trials} 次调用, 不一致次数 = {mismatch}")

    # 写操作次数对比: 直观展示"为什么逐格模拟慢"
    print("\n===== 写操作次数对比 (n=1000, k=300) =====")

    class CountingList(list):
        """统计 __setitem__ 调用次数, 用来数'写了多少个格子'。"""
        writes = 0

        def __setitem__(self, i, v):
            CountingList.writes += 1
            super().__setitem__(i, v)

    n, k = 1000, 300
    for func in (rotate_naive, rotate, rotate_cycle):
        CountingList.writes = 0
        arr = CountingList(range(n))
        func(arr, k)
        times = CountingList.writes / n
        print(f"  {func.__name__:<14} 写入 {CountingList.writes:>7} 次  = {times:>6.2f} n")

    print()
    print("ALL PASSED" if all_ok and mismatch == 0 else "SOME FAILED")
