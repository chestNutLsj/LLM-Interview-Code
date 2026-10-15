"""
题号: LeetCode 442. 数组中重复的数据 (Find All Duplicates in an Array)
链接: https://leetcode.cn/problems/find-all-duplicates-in-an-array/description/
难度: 中等 | 来源: Bytedance 秋招练习 (字节高频题)

题目描述
--------
给你一个长度为 n 的整数数组 nums，其中 nums 的所有整数都在范围 [1, n] 内，
且每个整数出现一次或两次。请你找出所有出现两次的整数，并以数组形式返回。

你必须设计并实现一个时间复杂度为 O(n) 且仅使用常量额外空间的算法解决此问题。

示例
----
示例 1:
    输入: nums = [4,3,2,7,8,2,3,1]
    输出: [2,3]

示例 2:
    输入: nums = [1,1,2]
    输出: [1]

示例 3:
    输入: nums = [1]
    输出: []

约束
----
- n == nums.length
- 1 <= n <= 10^5
- 1 <= nums[i] <= n
- nums 中的每个元素出现一次或两次

备注
----
- 朴素解法: 排序后相邻比较 O(n log n)/O(1); 或哈希表计数 O(n)/O(n)。
- 题目硬性要求: O(n) 时间 + O(1) 额外空间 —— 这是本题的考点。
  值域 [1, n] 与下标 [0, n-1] 的一一对应关系是突破口。

本文件实现: 原地负号标记 (正负号是免费的"标记位"), O(n) 时间 / O(1) 空间

思路(面试版)
------------
- 值 v 的"专属槽位"是下标 v-1 (值域 [1,n] 与下标 [0,n-1] 一一对应)。
- "第一次见到 v" 这个事件, 记在 nums[v-1] 上: 把它取负。
- 单调扫描一遍: 读值用 abs(nums[i]) 还原(负号只是标记, 不影响当索引用)。
  若 nums[v-1] 已为负 -> 说明 v 是第二次出现 -> v 重复, 输出。
  若 nums[v-1] 仍为正 -> 第一次出现, 取负标记。
- 为什么不需要计数: 每个整数最多出现两次, 第二次造访即可当场定罪,
  不需要"标一次/标两次"的计数, 也不需要第二遍扫描。
- 复杂度: O(n) 时间, O(1) 额外空间(原地修改, 不含输出)。
  (若要求不破坏原数组, 结束时再取一遍 abs 即可还原, 仍 O(n)。)
"""


def findDuplicates(nums: list[int]) -> list[int]:
    res = []
    for x in nums:
        v = abs(x)      # 值可能被前面标成负数, 用 abs 还原
        idx = v - 1     # 值 v 的专属槽位
        if nums[idx] < 0:
            res.append(v)   # 槽位已标记 -> 第二次出现 -> 重复
        else:
            nums[idx] = -nums[idx]  # 第一次出现 -> 取负做标记
    return res


if __name__ == "__main__":
    tests = [
        ([4, 3, 2, 7, 8, 2, 3, 1], [2, 3]),
        ([1, 1, 2], [1]),
        ([1], []),
        ([2, 2], [2]),
        ([10, 2, 5, 10, 9, 1, 1, 4, 3, 7], [1, 10]),
        ([1, 2, 3, 4, 5, 6, 7, 8], []),          # 全部只出现一次
        ([5, 4, 6, 7, 9, 3, 10, 9, 5, 6], [5, 6, 9]),
    ]
    all_ok = True
    for nums, expected in tests:
        got = findDuplicates(nums.copy())  # copy: 解法会就地改数组, 保留原样用于展示
        ok = sorted(got) == sorted(expected)
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] nums={nums}")
        if not ok:
            print(f"      expected={expected}\n      got     ={got}")
    print("ALL PASSED" if all_ok else "SOME FAILED")
