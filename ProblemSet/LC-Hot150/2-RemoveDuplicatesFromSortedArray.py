"""
题号: LeetCode 26. 删除有序数组中的重复项 (Remove Duplicates from Sorted Array)
链接: https://leetcode.cn/problems/remove-duplicates-from-sorted-array/description/
难度: 简单 | 来源: LC Hot 150 (双指针, 与 LC 27 同骨架)

题目描述
--------
给你一个非严格递增排列的数组 nums, 请你原地删除重复出现的元素, 使每个元素只出现一次,
返回删除后数组的新长度。元素的相对顺序应该保持一致。然后返回 nums 中唯一元素的个数。

考虑 nums 的唯一元素的数量为 k。去重后, 返回唯一元素的数量 k。
nums 的前 k 个元素应包含排序后的唯一数字, 下标 k-1 之后的剩余元素可以忽略。

判题标准:
    int k = removeDuplicates(nums);
    assert k == expectedNums.length;
    for (int i = 0; i < k; i++) assert nums[i] == expectedNums[i];
注意: 与 LC 27 不同, 这里是**逐个精确比较**, 不做排序。
      => 必须保持相对顺序, 不能乱序, 不能用首尾交换那套(不稳定)。

示例
----
示例 1:
    输入: nums = [1,1,2]
    输出: 2, nums = [1,2,_]

示例 2:
    输入: nums = [0,0,1,1,1,2,2,3,3,4]
    输出: 5, nums = [0,1,2,3,4,_,_,_,_,_]

约束
----
- 1 <= nums.length <= 3 * 10^4
- -100 <= nums[i] <= 100
- nums 已按非递减顺序排列

与 LC 27(移除元素)的关系 —— 同骨架, 三处不同
--------------------------------------------
相同点: 同向读写双指针。l 仍是"下一个保留元素该放的位置", 也仍等于最终的 k;
        仍旧"每个保留元素只搬一次"; 仍旧 O(n) / O(1); 仍旧稳定。

不同点:
  (1) 写指针初值不同。
      LC 27: nums[0] 是否保留取决于外部常量 val -> l 从 0 开始, r 从 0 开始。
      LC 26: nums[0] 一定是某个值的首次出现, 必然保留 -> l 从 1 开始, r 从 1 开始。
             (nums[0] 天生在正确位置上, 不需要搬)
      这是"只把 if nums[r] != val 改成 if nums[r] != nums[r-1] 就行了"不成立的原因。
  (2) 比较对象不同。
      LC 27 比外部常量 val(值过滤); LC 26 比数组自身的前一个元素(相邻去重)。
  (3) LC 26 额外依赖"有序"。
      nums[r] != nums[r-1] 之所以够用, 完全是因为升序让相同元素必然相邻。
      反例: nums = [1,2,1] (非有序), 该判据会保留 1,2,1 三个, 但去重后应只有 [1,2]。
      LC 27 不依赖有序性。
      所以准确说法是: LC 26 = 读写指针 + 有序性带来的"局部判据"。

本文件实现
----------
写法 A: 比"前一个读到的元素"(nums[r] != nums[r-1]), 教科书标准答案。
写法 B: 比"最后一个写进去的元素"(nums[r] != nums[l-1]), 与 LC 27 形状完全平行。

★ 务必避开的坑: Python 负下标静默回绕 ★
    若保留 l=0 且 r 从 0 开始, 只把判据换成 nums[r] != nums[r-1], 则在 r=0 时
    nums[r-1] 变成 nums[-1] —— 不报错, 而是取到"最后一个元素"。
    于是判据实际变成 "nums[0] 是否等于 nums[-1]":
      - 数组只有一种值时 nums[0] == nums[-1] -> nums[0] 被跳过, l 停在 0, 返回 0(错);
      - 有多种值时 nums[0] != nums[-1] -> 碰巧走进分支, l 变成 1, 后面就正常了。
    实测: [1,1,1] / [1,1] / [7,7,7,7] 均返回 0(应为 1);
          而官方两个示例恰好躲过该 bug, 所以极易蒙混过关。
    教训: 凡写 nums[x-1], 先问 "x 会不会是 0"。

思路(面试版)
------------
不变式: 扫描过程中, [0, l) 是"已扫描部分的、去重后的有序前缀",
        且 nums[l-1] 就是该前缀的最大值(也是最后一个保留的元素)。
        因此 l 恰好等于"到目前为止保留的元素个数"。

- 初值: nums[0] 必然保留, 故 l = 1; 从 r = 1 开始扫(保证 r-1 不越界/不回绕)。
- r 每步读 nums[r]:
    nums[r] != nums[r-1] -> 出现了新值, 把它写到 nums[l], 然后 l += 1;
    nums[r] == nums[r-1] -> 是重复项, 什么都不做(l 不动)。
- 循环结束, l 就是答案 k。

为什么 "和上一个不同" 就等价于 "是新值":
    数组非递减 => 相同元素必然连成一段 => 一个元素与前一个不同, 就说明它是新的一段的开头。
    这也解释了为什么这个写法离不开"有序"这个前提。

复杂度: 时间 O(n) —— r 扫一遍, 每个"新值"至多被搬一次;
        空间 O(1) —— 只用两个下标, 原地修改。
"""


def removeDuplicates(nums: list[int]) -> int:
    """写法 A: 比"前一个读到的元素"。原地去重有序数组, 返回唯一元素个数 k。

    时间 O(n) / 空间 O(1); 保持相对顺序(稳定)。
    """
    if not nums:  # 题目保证 n >= 1, 但防御性处理: 否则下面 l=1 会错
        return 0

    l = 1  # nums[0] 必然保留, 写指针从 1 开始
    for r in range(1, len(nums)):  # 从 1 开始: 保证 nums[r-1] 不回绕到 nums[-1]
        if nums[r] != nums[r - 1]:
            # 出现新值(不是上一段的重复), 搬到写指针处
            nums[l] = nums[r]
            l += 1
        # else: 与上一个元素相同 -> 重复项, 不写、不推进
    return l  # l 即唯一元素个数 k


def removeDuplicates_v2(nums: list[int]) -> int:
    """写法 B: 比"最后一个写进去的元素" nums[l-1], 与 LC 27 形状完全平行。

    时间 O(n) / 空间 O(1); 同样稳定。
    注意 l == 0 时 nums[l-1] 会变成 nums[-1], 所以必须先短路判断 l == 0。
    """
    l = 0
    for r in range(len(nums)):
        # l == 0 -> 还没保留任何元素, 当前元素必然是第一个保留元素(短路保护负下标)
        # 否则比较"已保留前缀的末尾": 有序数组里 nums[r] >= nums[l-1],
        # 不等即意味着出现了比前缀末尾更大的新值
        if l == 0 or nums[r] != nums[l - 1]:
            nums[l] = nums[r]
            l += 1
    return l


if __name__ == "__main__":
    # (输入数组, 期望 k, 期望 nums[:k]) —— 判题是逐个精确比较, 所以这里也用精确比较
    tests = [
        ([1, 1, 2], 2, [1, 2]),                                    # 官方示例 1
        ([0, 0, 1, 1, 1, 2, 2, 3, 3, 4], 5, [0, 1, 2, 3, 4]),      # 官方示例 2
        ([1, 1, 1], 1, [1]),               # ★ 只有一种值: 负下标陷阱的重灾区
        ([1, 1], 1, [1]),                  # ★ 同上, 最小规模
        ([7, 7, 7, 7], 1, [7]),            # ★ 同上
        ([1], 1, [1]),                     # 单元素
        ([1, 2, 3], 3, [1, 2, 3]),         # 全不重复
        ([-100, -100, 0, 0, 100], 3, [-100, 0, 100]),  # 含负数(约束允许 -100)
        ([1, 1, 2, 3, 3], 3, [1, 2, 3]),   # 重复段分布在两端
        ([-3, -3, -3, -1, -1], 2, [-3, -1]),           # 全负数
    ]

    all_ok = True
    for func in (removeDuplicates, removeDuplicates_v2):
        print(f"===== {func.__name__} =====")
        for nums, want_k, want_prefix in tests:
            arr = nums[:]  # 传副本, 避免用例之间互相污染
            k = func(arr)
            checks = {
                f"k == {want_k}": k == want_k,
                f"nums[:k] == {want_prefix} (精确顺序)": arr[:k] == want_prefix,
                "nums[:k] 严格递增(确实去重且有序)": all(
                    arr[i] < arr[i + 1] for i in range(k - 1)
                ),
                "数组长度未变(原地修改)": len(arr) == len(nums),
            }
            ok = all(checks.values())
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] nums={nums} -> k={k}, nums={arr}")
            if not ok:
                for name, passed in checks.items():
                    if not passed:
                        print(f"        未通过: {name}")
        print()

    # 附: 演示"只改一行"为什么错(负下标静默回绕), 仅作反面教材
    def _buggy_only_change_one_line(nums: list[int]) -> int:
        l = 0
        for r in range(len(nums)):
            if nums[r] != nums[r - 1]:  # r=0 时 nums[-1] 是"最后一个元素"!
                nums[l] = nums[r]
                l += 1
        return l

    print("===== 反面教材: 只把判据换掉(l=0, r 从 0 开始) =====")
    for nums in ([1, 1, 1], [1, 1], [7, 7, 7, 7], [1, 2], [1, 1, 2]):
        arr = nums[:]
        got = _buggy_only_change_one_line(arr)
        want = len(set(nums))
        flag = "OK " if got == want else "FAIL"
        print(f"[{flag}] nums={nums} -> k={got}, 应为 {want}, nums={arr}")
    print()
    print("ALL PASSED" if all_ok else "SOME FAILED")
