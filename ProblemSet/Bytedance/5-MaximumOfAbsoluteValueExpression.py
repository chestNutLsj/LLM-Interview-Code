"""
题号: LeetCode 1131. 绝对值表达式的最大值 (Maximum of Absolute Value Expression)
链接: https://leetcode.cn/problems/maximum-of-absolute-value-expression/description/
难度: 中等 | 来源: Bytedance 秋招练习 (字节高频题)

题目描述
--------
给你两个长度相等的整数数组 arr1 和 arr2，返回下面表达式在任何 i、j 上的最大值:
    |arr1[i] - arr1[j]| + |arr2[i] - arr2[j]| + |i - j|
其中 i、j 为任意下标 (0 <= i, j < arr1.length)。

示例
----
示例 1:
    输入: arr1 = [1,2,3,4], arr2 = [-1,4,5,6]
    输出: 13
    解释: 取 i=0, j=3: |1-4| + |-1-6| + |0-3| = 3 + 7 + 3 = 13

示例 2:
    输入: arr1 = [1,-2,-5,0,10], arr2 = [0,-2,-1,-7,-4]
    输出: 20
    解释: 取 i=4, j=2: |10-(-5)| + |-4-(-1)| + |4-2| = 15 + 3 + 2 = 20

约束
----
- 2 <= arr1.length == arr2.length <= 40000
- -10^6 <= arr1[i], arr2[i] <= 10^6

备注
----
- 直观理解: 每个下标 i 对应三维空间里的点 (arr1[i], arr2[i], i),
  题目求的就是三维曼哈顿距离的最大值 (i 与 j 的差自然来自坐标轴之差)。
- n <= 4*10^4, O(n^2) 约 16 亿次, 不可行; 去绝对值是核心考点。

本文件实现: 8 种符号模式枚举, O(8n) = O(n) 时间 / O(1) 空间

思路(面试版)
------------
- 恒等式: |x-y| = max{s*(x-y)} (s ∈ {+1,-1}), 三个绝对值 => 2^3 = 8 种模式。
- 三者的 max 彼此独立(变量分离), 可合并成对 8 个符号组合的联合 max:
   原式(i,j) = max_{s1,s2,s3} [ s1(A1i-A1j) + s2(A2i-A2j) + s3(i-j) ]
- 固定模式 p 后令 f_p(k) = s1*A1[k] + s2*A2[k] + s3*k, 则式 = f_p(i) - f_p(j)。
  i、j 无耦合 => max_{i,j}(f(i)-f(j)) = max f - min f (一趟扫描维护两者)。
- 答案 = 所有 8 种模式的 (max f - min f) 的最大值。
- 全部是恒等变形(非放缩), 不会多算也不会漏。
  注意: 若题目对 i、j 有序次约束(如 i<j), 本技巧的 max-min 会失效,
        那种题要改前缀扫描(参见股票买卖类题目)。
"""


def maxAbsValExpr(arr1: list[int], arr2: list[int]) -> int:
    n = len(arr1)
    ans = 0
    # 枚举 8 种符号模式 (s1, s2, s3) ∈ {+1,-1}^3
    for s1 in (1, -1):
        for s2 in (1, -1):
            for s3 in (1, -1):
                max_f = float("-inf")
                min_f = float("inf")
                for k in range(n):
                    f = s1 * arr1[k] + s2 * arr2[k] + s3 * k
                    if f > max_f:
                        max_f = f
                    if f < min_f:
                        min_f = f
                ans = max(ans, max_f - min_f)
    return ans


def _brute(arr1: list[int], arr2: list[int]) -> int:
    """独立实现 O(n^2) 暴力, 用于测试交叉验证。"""
    n = len(arr1)
    best = 0
    for i in range(n):
        for j in range(n):
            v = (abs(arr1[i] - arr1[j]) + abs(arr2[i] - arr2[j])
                 + abs(i - j))
            best = max(best, v)
    return best


if __name__ == "__main__":
    import random

    fixed = [
        ([1, 2, 3, 4], [-1, 4, 5, 6], 13),          # 官方示例 1
        ([1, -2, -5, 0, 10], [0, -2, -1, -7, -4], 20),  # 官方示例 2
    ]
    random.seed(20240908)
    random_cases = []
    for _ in range(6):
        n = random.randint(2, 10)
        a1 = [random.randint(-10, 10) for _ in range(n)]
        a2 = [random.randint(-10, 10) for _ in range(n)]
        random_cases.append((a1, a2, _brute(a1, a2)))  # 期望值由暴力算出

    all_ok = True
    for arr1, arr2, expected in fixed + random_cases:
        got = maxAbsValExpr(arr1, arr2)
        ok = got == expected
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] arr1={arr1} arr2={arr2}")
        if not ok:
            print(f"      expected={expected}, got={got}")
    print("ALL PASSED" if all_ok else "SOME FAILED")
