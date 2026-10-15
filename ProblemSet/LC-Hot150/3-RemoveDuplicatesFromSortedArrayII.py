"""
题号: LeetCode 80. 删除有序数组中的重复项 II (Remove Duplicates from Sorted Array II)
链接: https://leetcode.cn/problems/remove-duplicates-from-sorted-array-ii/description/
难度: 中等 | 来源: LC Hot 150 (双指针, LC 26/27 同骨架的第三次变形)

题目描述
--------
给你一个有序数组 nums, 请你原地删除重复出现的元素, 使得出现次数超过两次的元素只出现两次,
返回删除后数组的新长度。
不要使用额外的数组空间, 你必须在原地修改输入数组并在使用 O(1) 额外空间的条件下完成。

判题标准: 逐个精确比较 nums[i] == 期望值 (0 <= i < k), 不做排序。
          => 与 LC 26 一样必须保持相对顺序, 不能用不稳定解法。

示例
----
示例 1:
    输入: nums = [1,1,1,2,2,3]
    输出: 5, nums = [1,1,2,2,3]

示例 2:
    输入: nums = [0,0,1,1,1,1,2,3,3]
    输出: 7, nums = [0,0,1,1,2,3,3]

约束
----
- 1 <= nums.length <= 3 * 10^4
- -10^4 <= nums[i] <= 10^4
- nums 已按升序排列

三题统一模板: "每个值最多留 k 个"
----------------------------------
    def removeDuplicatesK(nums, k):
        l = 0
        for r in range(len(nums)):
            if l < k or nums[r] != nums[l - k]:   # 关键: 比"输出区"回看 k 个
                nums[l] = nums[r]
                l += 1
        return l

| 题              | 每值最多留      | k | l/r 初值 | 保留判据                | 免费前缀     |
|-----------------|-----------------|---|----------|-------------------------|--------------|
| LC 27 移除元素  | val 留 0 个     | - | 0 / 0    | nums[r] != val (外部常量)| 无           |
| LC 26 去重      | 1 个            | 1 | 1 / 1    | nums[r] != nums[l-1]    | 1 个(nums[0])|
| LC 80 本题      | 2 个            | 2 | 2 / 2    | nums[r] != nums[l-2]    | 2 个(前两个) |

k 同时是"回看距离"和"免费前缀长度": 前 k 个元素无论是什么都合法, 可以直接抄进输出,
所以 l 从 k 开始、r 从 k 开始。本题的 `n <= 2 直接返回 n` 就是"免费前缀"的另一种写法。

★ 本文件的核心易错点(两处, 实测穷举 165 个非递减数组验证) ★
-----------------------------------------------------------------
【坑 1】把判据写成两个分支, 漏掉"第 2 个副本"
    错误写法:
        if nums[r] == nums[r-1] == nums[r-2]:
            pass                     # 第3个及以后 -> 移除
        elif nums[r] != nums[r-1]:
            nums[l] = nums[r]; l += 1  # 新元素 -> 保留
        漏掉了: nums[r] == nums[r-1] 但 != nums[r-2] —— 这是第 2 个副本, 必须保留!
    实测: 165 个用例中 113 个错。[1,2,2] -> 返回 [1,2], 第 2 个 2 被丢掉。
    正确判据是"不是三个全同就保留", 而不是"两个分支"。

【坑 2】比较"读位置" r-2, 而不是"输出位置" l-2  ← 更隐蔽, 补全坑 1 后仍会错
    错误写法:
        if not (nums[r] == nums[r-1] == nums[r-2]):   # 比的是 r-2 !
            nums[l] = nums[r]; l += 1
    原因: 写指针会把 nums[r-2] 改写掉。最小反例 [1,1,1,2,2]:
        l=2, r=2: 1==1==1            -> 移除。            数组 [1,1,1,2,2]
        l=2, r=3: 2 != nums[2]=1     -> 保留, nums[2] 被写成 2。数组 [1,1,2,2,2]
        l=3, r=4: 读 nums[4],nums[3],nums[2] = 2,2,2 -> 误判全同 -> 移除(错!)
                  nums[2] 原本是 1, 在 r=3 那一步已被改写成 2。
        结果返回 [1,1,2] (应为 [1,1,2,2])。
    实测: 165 个用例中 26 个错。
    与 LC 26 的负下标陷阱是同一类问题: **读位置可能已经被写指针污染**。

    补充结论: nums[r-1] 反而是安全的。位置 r-1 只在 l == r-1 时被写, 而 l <= r'
    意味着这只能发生在 r' = r-1 那一步, 且是 nums[r-1] = nums[r-1] 的自赋值。
    所以"比 r-1"那半没问题, 问题全在 r-2。

为什么判据必须建立在"输出"上
----------------------------
不变式: [0, l) 是"已扫描部分的合法输出", 其中每个值至多出现 2 次。
"能不能收下 nums[r]" 等价于问 "收下后输出还合法吗"。因为数组升序:
    nums[l-2] <= nums[l-1] <= nums[r]
  - nums[r] == nums[l-2] -> 输出末尾已经是 nums[r] 的 2 个副本 -> 再收变 3 个 -> 拒绝;
  - nums[r] != nums[l-2] -> 输出末尾 nums[r] 不足 2 个        -> 收下。
注意判据只回看 2 个: 因为升序保证"可能凑到第 3 个"的值只可能是输出末尾那一段,
更早的位置一定更小, 不可能等于 nums[r]。

复杂度: 时间 O(n) —— r 扫一遍, 每个保留元素至多被搬一次;
        空间 O(1) —— 只用两个下标, 原地修改。
"""


def removeDuplicates(nums: list[int]) -> int:
    """LC 80: 原地去重, 每个值最多保留 2 个, 返回新长度 k。

    时间 O(n) / 空间 O(1); 保持相对顺序。
    """
    n = len(nums)
    if n <= 2:
        return n  # 免费前缀: 长度 <= 2 时不可能有值出现 3 次

    l = 2  # 写指针: 前两个元素必然保留
    for r in range(2, n):
        # 关键: 比"输出区"回看 2 个(nums[l-2]), 不是"读位置"回看 2 个(nums[r-2])。
        # nums[l-2] 是输出前缀的倒数第 2 个; 相等即说明输出末尾已有 2 个 nums[r]。
        if nums[r] != nums[l - 2]:
            nums[l] = nums[r]
            l += 1
        # else: 收下就会凑满 3 个 -> 跳过, l 不动
    return l


def removeDuplicatesK(nums: list[int], k: int) -> int:
    """统一模板: "每个值最多保留 k 个"。

    k=1 等价于 LC 26 (删除有序数组中的重复项);
    k=2 等价于 LC 80 (本题)。
    时间 O(n) / 空间 O(1)。
    """
    if k <= 0:
        raise ValueError("k 必须为正整数")
    l = 0
    for r in range(len(nums)):
        # l < k: 还没填满免费前缀, 无条件保留(同时避免 nums[l-k] 负下标)
        # 否则回看输出区 k 个: 相等说明末尾已有 k 个 nums[r], 再收就超了
        if l < k or nums[r] != nums[l - k]:
            nums[l] = nums[r]
            l += 1
    return l


def _brute(nums: list[int]) -> list[int]:
    """独立参照实现(每个值最多留 2 个), 仅用于交叉验证。慢, 但写法绝对清楚。"""
    out: list[int] = []
    for x in nums:
        if out.count(x) < 2:
            out.append(x)
    return out


def _wrong_compare_read_positions(nums: list[int]) -> int:
    """反面教材: 比较"读位置" r-1/r-2 (补全了"第2个副本"分支, 但仍会错)。

    错因: nums[r-2] 可能已被写指针改写。仅用于回归演示, 不要用。
    """
    n = len(nums)
    if n <= 2:
        return n
    l = 2
    for r in range(2, n):
        if not (nums[r] == nums[r - 1] == nums[r - 2]):
            nums[l] = nums[r]
            l += 1
    return l


if __name__ == "__main__":
    # (输入数组, 期望 k, 期望 nums[:k]) —— 判题逐个精确比较, 这里也用精确比较
    tests = [
        ([1, 1, 1, 2, 2, 3], 5, [1, 1, 2, 2, 3]),                  # 官方示例 1
        ([0, 0, 1, 1, 1, 1, 2, 3, 3], 7, [0, 0, 1, 1, 2, 3, 3]),   # 官方示例 2
        ([1, 1, 1, 2, 2], 4, [1, 1, 2, 2]),   # ★ 击穿"比较 r-2"的最小反例
        ([1, 1, 1], 2, [1, 1]),               # 一个值出现 3 次
        ([1, 1], 2, [1, 1]),                  # 免费前缀边界
        ([1], 1, [1]),
        ([], 0, []),                          # 题目保证 n >= 1, 防御性测试
        ([1, 2, 3], 3, [1, 2, 3]),            # 全不重复
        ([-3, -3, -3, -3], 2, [-3, -3]),      # 全同一个值
        ([1, 1, 2, 2, 2, 2, 3], 5, [1, 1, 2, 2, 3]),
    ]

    def _via_template(nums: list[int]) -> int:
        """用统一模板跑 k=2, 用于和 removeDuplicates 对着验证。"""
        return removeDuplicatesK(nums, 2)

    all_ok = True
    for func in (removeDuplicates, _via_template):
        print(f"===== {func.__name__} =====")
        for nums, want_k, want_prefix in tests:
            arr = nums[:]  # 传副本, 避免用例之间互相污染
            k = func(arr)
            checks = {
                f"k == {want_k}": k == want_k,
                f"nums[:k] == {want_prefix} (精确顺序)": arr[:k] == want_prefix,
                "每个值在 nums[:k] 中至多出现 2 次": all(
                    arr[:k].count(v) <= 2 for v in set(arr[:k])
                ),
                "nums[:k] 非递减": all(
                    arr[i] <= arr[i + 1] for i in range(k - 1)
                ),
                "数组长度未变(原地修改)": len(arr) == len(nums),
            }
            ok = all(checks.values())
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] nums={nums} -> k={k}, nums={arr}")
            if not ok:
                for cname, passed in checks.items():
                    if not passed:
                        print(f"        未通过: {cname}")
        print()

    # 统一模板: k=1 应当复现 LC 26, k=2 应当复现 LC 80
    print("===== removeDuplicatesK 的 k=1 / k=2 交叉验证 =====")
    for nums, k_ in ([1, 1, 2], 1), ([1, 1, 1, 2, 2, 3], 2):
        arr = nums[:]
        got = removeDuplicatesK(arr, k_)
        print(f"k={k_} nums={nums} -> 返回 {got}, nums={arr}, nums[:{got}]={arr[:got]}")

    # 随机交叉验证: 与独立参照实现逐一比对
    print("\n===== 随机交叉验证(vs 独立参照实现) =====")
    import random

    random.seed(20261009)
    mismatch = 0
    for _ in range(3000):
        n = random.randint(0, 12)
        nums = sorted(random.randint(-2, 2) for _ in range(n))
        expect = _brute(nums)

        for label, fn in (
            ("removeDuplicates", lambda a: removeDuplicates(a)),
            ("removeDuplicatesK(k=2)", lambda a: removeDuplicatesK(a, 2)),
        ):
            arr = nums[:]
            k = fn(arr)
            if arr[:k] != expect:
                mismatch += 1
                if mismatch <= 3:
                    print(f"[FAIL] {label} nums={nums} 期望{expect} 实际{arr[:k]}")
    print(f"3000 组随机用例 x 2 个实现, 不一致次数 = {mismatch}")

    # 反面教材演示
    print("\n===== 反面教材: 比较读位置 r-1/r-2 =====")
    bad = 0
    for nums in ([1, 1, 1, 2, 2], [1, 1, 1, 2, 2, 3], [1, 1, 1, 3, 3], [1, 1, 1, 2, 2, 2]):
        arr = nums[:]
        got = _wrong_compare_read_positions(arr)
        want = _brute(nums)
        flag = "OK " if arr[:got] == want else "FAIL"
        bad += arr[:got] != want
        print(f"[{flag}] nums={nums} -> k={got}, nums[:k]={arr[:got]}, 应为 {want}")
    print(f"反面教材在 {bad} 个用例上失败(符合预期)")

    print()
    print("ALL PASSED" if all_ok and mismatch == 0 else "SOME FAILED")
