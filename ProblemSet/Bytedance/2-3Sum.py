"""
题号: LeetCode 15. 三数之和 (3Sum)
链接: https://leetcode.cn/problems/3sum/description/
难度: 中等 | 来源: Bytedance 秋招练习 (字节高频题)

题目描述
--------
给你一个整数数组 nums，判断是否存在三元组 [nums[i], nums[j], nums[k]]
满足 i != j、i != k 且 j != k，同时还满足 nums[i] + nums[j] + nums[k] == 0。
请你返回所有和为 0 且不重复的三元组。

注意: 答案中不可以包含重复的三元组(元素值组合重复, 与下标顺序无关)。

示例
----
示例 1:
    输入: nums = [-1,0,1,2,-1,-4]
    输出: [[-1,-1,2],[-1,0,1]]
    解释: 两个三元组的值组合不同: -1+(-1)+2=0, -1+0+1=0。
         注意 (0,1,-1) 与 (-1,0,1) 是同一个三元组, 只能出现一次。

示例 2:
    输入: nums = [0,1,1]
    输出: []
    解释: 唯一可能的三元组 0+1+1=2 != 0, 无解。

示例 3:
    输入: nums = [0,0,0]
    输出: [[0,0,0]]

约束
----
- 3 <= nums.length <= 3000
- -10^5 <= nums[i] <= 10^5

常见解法: 排序 + 双指针 (O(n^2)); 暴力三重循环枚举 (O(n^3), 超时)
去重是本题的核心难点: 外层固定数去重 + 内层双指针移动去重

本文件实现: 排序 + 固定一个数 + 右侧区间双指针 (两数之和), O(n^2)

思路(面试版)
------------
- 先排序: 相同值必相邻, 去重只需跳过相邻相同值; 外层固定的数单调不减。
- 外层 for i 固定第一个数 nums[i](三元组中最小的数), 问题降维:
  在右侧区间 [i+1, n-1] 内找两数之和 == -nums[i]  (经典的排序数组 2Sum)。
- 内层双指针 l=i+1, r=n-1:
    s = nums[l]+nums[r] 小于 target -> l 右移(和太小); 大于 -> r 左移; 等于 -> 记录。
  注意: 只有在记录一个三元组之后移动指针时才需要去重(跳相邻相同值),
        单纯偏大/偏小移动时跳不跳重复无所谓(没有产出)。
- 剪枝: nums[i] > 0 时右侧全是正数, 三数和不可能为 0, 直接 break。
  (i 指向 0 本身不能停: [0,0,0] 需要 i 取到 0)
- 外层去重: i>0 且 nums[i]==nums[i-1] 时 continue。
- 内层去重: 记录后 l+=1, r-=1, 再跳过与 nums[l-1]/nums[r+1] 相同的值。

复杂度: 排序 O(n log n) + 外层 O(n) 轮 x 内层指针各走一遍 O(n) = O(n^2);
        额外空间 O(1)(原地排序, 不含输出数组)。
"""


def threeSum(nums: list[int]) -> list[list[int]]:
    nums.sort()  # 原地排序: 相同值相邻, 去重只需跳过相邻重复
    n = len(nums)
    res = []

    for i in range(n - 2):
        # 剪枝: 固定的数 > 0, 右侧都 >= 它 > 0, 三数和不可能为 0
        if nums[i] > 0:
            break
        # 外层去重: 相同的第一个数只处理一次
        if i > 0 and nums[i] == nums[i - 1]:
            continue

        target = -nums[i]  # 内层两数之和的目标值
        l, r = i + 1, n - 1
        while l < r:
            s = nums[l] + nums[r]
            if s < target:
                l += 1  # 和太小, 左指针右移
            elif s > target:
                r -= 1  # 和太大, 右指针左移
            else:
                res.append([nums[i], nums[l], nums[r]])
                l += 1
                r -= 1
                # 内层去重: 跳过与上一个位置相同的值, 避免输出重复三元组
                while l < r and nums[l] == nums[l - 1]:
                    l += 1
                while l < r and nums[r] == nums[r + 1]:
                    r -= 1

    return res


def _normalize(triplets: list[list[int]]) -> list[list[int]]:
    """把每个三元组内部排序后整体排序, 用于无序比较测试结果。"""
    return sorted(sorted(t) for t in triplets)


if __name__ == "__main__":
    tests = [
        ([-1, 0, 1, 2, -1, -4], [[-1, -1, 2], [-1, 0, 1]]),
        ([0, 1, 1], []),
        ([0, 0, 0], [[0, 0, 0]]),
        ([1, 2, -2, -1], []),
        ([0, 0, 0, 0], [[0, 0, 0]]),          # 注意只输出一个 [0,0,0]
        ([-2, 0, 0, 2, 2], [[-2, 0, 2]]),     # 注意只输出一个 [-2,0,2]
        ([3, 0, -2, -1, 1, 2], [[-2, -1, 3], [-2, 0, 2], [-1, 0, 1]]),
    ]
    all_ok = True
    for nums, expected in tests:
        got = threeSum(nums)
        ok = _normalize(got) == _normalize(expected)
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] nums={nums}")
        if not ok:
            print(f"      expected={expected}\n      got     ={got}")
    print("ALL PASSED" if all_ok else "SOME FAILED")
