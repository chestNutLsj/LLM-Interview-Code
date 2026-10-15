"""
题号: LeetCode 88. 合并两个有序数组 (Merge Sorted Array)
链接: https://leetcode.cn/problems/merge-sorted-array/description/
难度: 简单 | 来源: Bytedance 秋招练习 (字节高频题, 原地数组操作)

题目描述
--------
给你两个按非递减顺序排列的整数数组 nums1 和 nums2, 另有两个整数 m 和 n,
分别表示 nums1 和 nums2 中的元素数目。

请你合并 nums2 到 nums1 中, 使合并后的数组同样按非递减顺序排列。

注意: 最终合并后数组不应由函数返回, 而是存储在数组 nums1 中。
为了应对这种情况, nums1 的初始长度为 m + n, 其中前 m 个元素表示应合并的元素,
后 n 个元素为 0, 应忽略。nums2 的长度为 n。

示例
----
示例 1:
    输入: nums1 = [1,2,3,0,0,0], m = 3, nums2 = [2,5,6], n = 3
    输出: [1,2,2,3,5,6]

示例 2:
    输入: nums1 = [1], m = 1, nums2 = [], n = 0
    输出: [1]

示例 3:
    输入: nums1 = [0], m = 0, nums2 = [1], n = 1
    输出: [1]

约束
----
- nums1.length == m + n
- nums2.length == n
- 0 <= m, n <= 200
- 1 <= m + n <= 200
- -10^9 <= nums1[i], nums2[i] <= 10^9

进阶
----
- 设计实现一个时间复杂度为 O(m + n) 的算法。

备注
----
- 与已练过的 merge2 (合并两个有序链表) 同源, 但关键差异: 链表能 O(1) 重连节点,
  数组如果从前往后写会**覆盖尚未合并的 nums1 元素**。
- 破局点: 从后往前填 (nums1 的"空闲区"在尾部), 三指针 i/j/k。
- 递归写法可行但无收益: 它只是把 while 改成"尾递归", 栈开销 O(m+n),
  并非分治型递归; 面试标准答案是迭代三指针 O(m+n) / O(1)。
"""


def merge(nums1: list[int], m: int, nums2: list[int], n: int) -> None:
    i, j, k = m - 1, n - 1, m + n - 1
    while j >= 0:
        if i >= 0 and nums1[i] > nums2[j]:
            nums1[k] = nums1[i]
            i -= 1
        else:
            nums1[k] = nums2[j]
            j -= 1
        k -= 1


if __name__ == "__main__":
    tests = [
        ([1, 2, 3, 0, 0, 0], 3, [2, 5, 6], 3, [1, 2, 2, 3, 5, 6]),  # 官方示例 1
        ([1], 1, [], 0, [1]),  # 官方示例 2
        ([0], 0, [1], 1, [1]),  # 官方示例 3
        ([2, 0], 1, [1], 1, [1, 2]),  # m=1, n=1
        ([4, 5, 6, 0, 0, 0], 3, [1, 2, 3], 3, [1, 2, 3, 4, 5, 6]),  # nums1 全大于 nums2
        ([1, 2, 4, 5, 6, 0], 5, [3], 1, [1, 2, 3, 4, 5, 6]),  # 插到中间
        ([0, 0, 0], 0, [1, 2, 3], 3, [1, 2, 3]),  # m=0
        ([1, 2, 3], 3, [], 0, [1, 2, 3]),  # n=0
    ]
    all_ok = True
    for nums1, m, nums2, n, expected in tests:
        ret = merge(nums1, m, nums2, n)
        ok = nums1 == expected and ret is None
        all_ok &= ok
        print(
            f"[{'OK ' if ok else 'FAIL'}] m={m} n={n} got={nums1} expected={expected}"
        )
    print("ALL PASSED" if all_ok else "SOME FAILED")
