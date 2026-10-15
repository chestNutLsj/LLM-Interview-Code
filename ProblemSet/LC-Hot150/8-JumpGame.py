"""
题号: LeetCode 55. 跳跃游戏 (Jump Game)
链接: https://leetcode.cn/problems/jump-game/description/
难度: 中等 | 来源: LC Hot 150 (贪心 / 可达性)

题目描述
--------
给你一个非负整数数组 nums, 你最初位于数组的第一个下标。
数组中的每个元素代表你在该位置可以跳跃的最大长度。
判断你是否能够到达最后一个下标, 如果可以返回 true; 否则返回 false。

示例
----
示例 1:
    输入: nums = [2,3,1,1,4]
    输出: true
    解释: 先跳 1 步从下标 0 到下标 1, 再从下标 1 跳 3 步到最后一个下标。

示例 2:
    输入: nums = [3,2,1,0,4]
    输出: false
    解释: 无论怎样总会到达下标 3, 而该下标的最大跳跃长度是 0, 所以永远不可能到达末尾。

约束
----
- 1 <= nums.length <= 10^4
- 0 <= nums[i] <= 10^5

单跳条件(局部)
--------------
从 i 能跳到 j (j > i) 的充要条件是
        nums[i] >= j - i                即   j <= i + nums[i]
直觉: 要跳到更远的 j, 需要"跳得够远" -> 跳跃能力 >= 距离。
(常见写反成 nums[i] <= j - i, 那是把语义弄反了。)

注意这个条件是【单跳】的, 而题目要的是【链式跳跃】:
    nums[0] >= n-1 只是充分条件, 不是必要条件!
    例: [2,3,1,1,4] 中 nums[0]=2 < 4, 从 0 跳不到末尾, 但 0 -> 1 -> 4 可行。
所以不能"只检查从 0 能否直接跳到末尾", 必须把局部条件【链起来】。

★ 结构性引理: 可达集永远是一个【连续前缀】 ★
------------------------------------------------
引理: 若 i 可达, 则所有 j < i 都可达。即可达集形如 {0, 1, ..., R}。

证明: 设 i 的可达路径为 0 = p0 < p1 < ... < pm = i。取任意 j < i,
      令 pt 是路径上不超过 j 的最大者。则
          pt <= j < p(t+1) <= pt + nums[pt]
      => nums[pt] >= p(t+1) - pt > j - pt
      => nums[pt] >= j - pt          <-- 正是上面那个单跳条件
      所以从 pt 可以一跳直达 j; 而 pt 在路径上本身可达, 故 j 可达。 证毕。

实测: 3000 组随机用例, 可达集从未出现非连续前缀。

这条引理是整个 O(n) 解法的基石: 它把"枚举所有可能的 j"压缩成
"只需跟踪一个数 R = 最远可达下标"。
(也就是说: 单跳条件并没有被浪费, 它是引理证明的核心一步, 只是算法不必显式检查它。)

解法梯度
--------
| 解法                | 时间   | 空间 | 说明                                        |
|---------------------|--------|------|---------------------------------------------|
| 1 记忆化 DFS        | O(n^2) | O(n) | 从 0 出发尝试所有跳跃, 最直白               |
| 2 暴力 DP(区间标记) | O(n^2) | O(n) | can[i] 为真则把 [i+1, i+nums[i]] 全标真     |
| 3 正向贪心          | O(n)   | O(1) | 维护最远可达 farthest, 本文件主解           |
| 4 逆向贪心          | O(n)   | O(1) | 从末尾往回推 target, 直接使用单跳条件       |
| 5 "坑"检测法        | O(n)   | O(1) | 只盯值为 0 的位置, 看前面有无人能跃过它     |

"坑"刻画定理 (解法 5 的依据, 与贪心等价)
----------------------------------------
定理: 0 能到达 n-1  <=>  对每个 z in [0, n-2] 且 nums[z] == 0,
                         都存在 i < z 使 i + nums[i] > z。

直觉: 值为 0 的位置是一道"墙"(掉进去就出不来), 所以要过去只能"跳过去"。
      末尾的 0 不算坑 —— 你是要【落在】那里, 而不是从那里起跳, 故只检查 [0, n-2]。

证明(<=): 反证。设 0 到不了末尾, R = 最远可达下标, 则 R < n-1。
    由"可达集是连续前缀"引理, [0,R] 全部可达, 于是对任意 i <= R 必有
    i + nums[i] <= R (否则 i+nums[i] 也可达且 > R, 与 R 最大矛盾)。
    特别地 R + nums[R] <= R  =>  nums[R] = 0, 即 R 本身就是一个坑;
    且对任意 i < R 有 i + nums[i] <= R, 即没有 i < R 能跳过坑 R。
    所以算法在 z = R 处必然返回 False。

证明(=>): 设算法在坑 z 处失败, 即对所有 i < z 都有 i + nums[i] <= z。
    那么从 [0,z) 中任何位置起跳, 落点都不超过 z; 而 z 是坑(nums[z]=0),
    到了 z 就再也动不了。故可达集被永久困在 [0,z] 内; 又 z < n-1,
    所以到不了末尾。

这个证明里最妙的一点: 【失败时的"墙"必定是一个坑】。
这正是"只盯坑看"之所以成立的根据 —— 可达范围停止扩张的那一刻, 停下的地方必然是 0。
穷举验证: 长度 1..8 / 取值 0..3 的全部 87380 个数组, 零失败。

两点补充:
  - "所有元素 >= 1 就直接 true" 不是独立分支, 而是本循环的特例:
    没有 0 => 判坑分支一次都不进入 => 直接返回 True (也就是"乌龟走路")。
  - 本算法【不依赖值的上界】: 只用 nums[z]==0 与 i+nums[i]>z 两个判断,
    元素取到 10^5 量级照样成立。
  - 朴素写法每个坑回看一遍前面是 O(n^2); 用前缀 max 压成 O(1) 即得解法 5。
    那个前缀 max 与正向贪心的 farthest 是同一个量 —— 因为"墙必定是坑",
    两种问法("我能到达 i 吗" vs "这坑前面有人跳得过吗")判的是同一堵墙。

从 O(n^2) 到 O(n) 的那一跳:
    因为可达集是连续前缀, can 数组永远是 [T,T,...,T,F,F,...] 这个形状。
    于是"整段标记"退化成"记录最后一个 True 的下标" —— 那个下标就是 farthest,
    暴力 DP 就变成了正向贪心。数据结构被退化掉了。

与 LC 121 的模板呼应
--------------------
正向贪心里 farthest = max(farthest, i + nums[i]) 又是一个【前缀 max】滚动量:
    LC 121: 内层 = 前缀 min          -> 滚动变量 min_price
    LC 122: 内层 = 若干正差之和      -> 滚动累加器
    LC 55 : 内层 = 前缀 max of i+nums[i] -> 滚动变量 farthest
识别信号: 内层只依赖"到目前为止已扫描的部分", 不依赖未来信息。

易错点
------
1. ★ n == 1 时答案恒为 true ★
   已经站在最后一个下标上, 一步都不用跳, 此时 nums[0] 哪怕是 0 也对。
   正向贪心的 farthest >= n-1 即 0 >= 0 天然处理; 逆向贪心的 target == 0 也天然处理。

2. nums = [0, x] (n >= 2) 一律 false —— 从下标 0 挪不动。

3. 断点判据是 i > farthest (严格大于)。
   i == farthest 时 i 本身【是】可达的(它就是前缀的右端点), 仍然可以起跳。

4. 别忘了 farthest >= n-1 就提前返回 true。不影响正确性, 但能少扫一段。

5. 逆向贪心的循环范围是 range(n-2, -1, -1), 从倒数第二个开始。
   target 初值为 n-1(末尾本身); 最后判断 target == 0 而不是 target == n-1。

复杂度: 时间 O(n) —— 一趟扫描, 每个位置 O(1);
        空间 O(1) —— 只用一个滚动变量。
"""


def canJump(nums: list[int]) -> bool:
    """主解: 正向贪心, 维护最远可达下标。O(n) / O(1)。

    不变式: 处理到下标 i 时, [0, farthest] 全部可达(可达集是连续前缀)。
    """
    farthest = 0  # 当前能到达的最远下标; [0, farthest] 全部可达
    last = len(nums) - 1
    for i, jump in enumerate(nums):
        if i > farthest:
            # 出现断点: 连 i 都到不了, 而 i 之后的下标更远 -> 永远到不了
            return False
        farthest = max(farthest, i + jump)  # 前缀 max 滚动量
        if farthest >= last:
            return True  # 已能到达末尾, 提前收工
    return True


def canJump_reverse(nums: list[int]) -> bool:
    """逆向贪心: 从末尾往回推"要够到的目标"。O(n) / O(1)。

    每一步都在直接使用单跳条件 nums[i] >= target - i (写成 i + nums[i] >= target)。
    target 的含义: 只要能到达 target, 就能到达末尾。
    """
    target = len(nums) - 1  # 初始目标就是末尾本身
    for i in range(len(nums) - 2, -1, -1):
        if i + nums[i] >= target:  # <=> nums[i] >= target - i, 即 i 能跳到 target
            target = i  # i 也能到末尾了 -> 目标左移到 i
    return target == 0  # 起点能否到达末尾


def canJump_pits(nums: list[int]) -> bool:
    """ "坑"检测法: 只盯值为 0 的位置, 看前面有无人能跃过它。O(n) / O(1)。

    依据文件头的"坑"刻画定理。pm 是前缀 max of (i + nums[i]), 即
    "z 之前所有位置能跳到的最远处"; pm > z 就说明这个坑跳得过去。
    pm 与正向贪心的 farthest 是同一个量。
    """
    pm = 0  # max over i < z of (i + nums[i])
    for z in range(len(nums) - 1):  # 末尾的 0 不是坑(只需落在那里)
        if nums[z] == 0 and pm <= z:  # 是坑, 且前面没人跳得过 -> 被困住
            return False
        pm = max(pm, z + nums[z])
    return True


def canJump_pits_naive(nums: list[int]) -> bool:
    """ "坑"检测法的朴素版: 每个坑都回看一遍前面的所有位置。O(n^2) / O(1)。

    与 canJump_pits 同值, 但把"回看"写成显式循环, 便于看清 pm 在替代什么。
    """
    for z in range(len(nums) - 1):
        if nums[z] == 0:
            if not any(i + nums[i] > z for i in range(z)):
                return False
    return True


def canJump_dp(nums: list[int]) -> bool:
    """暴力 DP(区间标记): can[i] 为真则把 [i+1, i+nums[i]] 整段标为真。O(n^2) / O(n)。

    仅用于对照"从 O(n^2) 到 O(n)"的退化过程: 因为可达集是连续前缀,
    can 永远是 [T,...,T,F,...,F], 于是"整段标记"退化为"记录最右的 True"。
    """
    n = len(nums)
    can = [
        False
    ] * n  # 预先初始化状态表，can[i] 表示下标 i 是否可达，初始化时全都先当作“不可达”
    can[0] = True
    for i in range(n):
        if not can[i]:
            continue
        for j in range(i + 1, min(n, i + nums[i] + 1)):
            can[j] = True
    return can[n - 1]


def canJump_brute(nums: list[int]) -> bool:
    """独立参照实现: 记忆化 DFS, 与贪心形式完全不同。仅用于交叉验证。"""
    from functools import lru_cache

    n = len(nums)

    @lru_cache(maxsize=None)
    def go(i: int) -> bool:
        if i >= n - 1:
            return True
        for j in range(i + 1, min(n, i + nums[i] + 1)):
            if go(j):
                return True
        return False

    result = go(0)
    go.cache_clear()
    return result


def _reachable_set(nums: list[int]) -> set[int]:
    """BFS 求出真正的可达集, 用于验证"可达集是连续前缀"这条引理(非题解)。"""
    n = len(nums)
    seen = {0}
    stack = [0]
    while stack:
        i = stack.pop()
        for j in range(i + 1, min(n, i + nums[i] + 1)):
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return seen


if __name__ == "__main__":
    # (输入数组, 期望结果)
    tests = [
        ([2, 3, 1, 1, 4], True),  # 官方示例 1
        ([3, 2, 1, 0, 4], False),  # 官方示例 2
        ([0], True),  # ★ n=1 且 nums[0]=0 -> 答案仍是 true
        ([5], True),  # n=1
        ([0, 1], False),  # 从 0 挪不动
        ([0, 0], False),
        ([1, 0], True),  # 0 -> 1
        ([2, 0, 0], True),  # 0 直接跳到末尾
        ([1, 0, 0], False),  # 0 -> 1 后卡死
        ([0, 1, 2], False),
        ([1, 1, 1, 1], True),  # 逐个挪
        ([5, 0, 0, 0, 0, 0], True),
        ([3, 0, 0, 0], True),
        ([2, 5, 0, 0], True),
        ([1, 2, 3], True),
        ([0, 2, 3], False),
    ]

    candidates = [
        canJump,
        canJump_reverse,
        canJump_pits,
        canJump_pits_naive,
        canJump_dp,
        canJump_brute,
    ]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for nums, want in tests:
            got = func(nums[:])
            ok = got == want
            all_ok &= ok
            print(
                f"[{'OK ' if ok else 'FAIL'}] nums={str(nums):<24} -> {got} (期望 {want})"
            )
        print()

    # 随机交叉验证: 两个贪心 + DP vs 记忆化 DFS 参照
    print("===== 随机交叉验证 (vs 记忆化 DFS 参照) =====")
    import random

    random.seed(20261009)
    mismatch = 0
    trials = 0
    for _ in range(4000):
        n = random.randint(1, 14)
        nums = [random.choice([0, 0, 1, 1, 2, 3, 4, 5]) for _ in range(n)]
        want = canJump_brute(tuple(nums))
        for func in candidates:
            trials += 1
            got = func(nums[:])
            if got != want:
                mismatch += 1
                if mismatch <= 3:
                    print(f"[FAIL] {func.__name__} nums={nums} -> {got}, 期望 {want}")
    print(f"{trials} 次调用, 不一致次数 = {mismatch}")

    # 验证结构性引理: 可达集永远是连续前缀
    print("\n===== 验证引理: 可达集永远是连续前缀 {0,1,...,R} =====")
    non_prefix = 0
    for _ in range(3000):
        n = random.randint(1, 14)
        nums = [random.randint(0, 4) for _ in range(n)]
        reach = _reachable_set(nums)
        rightmost = max(reach)
        if reach != set(range(rightmost + 1)):  # 不是 [0, R] 就算违反
            non_prefix += 1
            if non_prefix <= 3:
                print(f"  反例: nums={nums} 可达集={sorted(reach)}")
    print(f"  3000 组随机用例, 可达集不是连续前缀的次数 = {non_prefix}")

    # 单跳条件演示
    print("\n===== 单跳条件演示: nums[i] >= j - i =====")
    demo = [2, 3, 1, 1, 4]
    print(f"  nums = {demo}")
    for i in range(len(demo)):
        reachable = [j for j in range(i + 1, min(len(demo), i + demo[i] + 1))]
        print(f"    从 i={i} (nums[i]={demo[i]}) 可一跳到达: {reachable}")

    # 逆向贪心逐步演示
    print("\n===== 逆向贪心逐步演示 =====")
    for nums in ([2, 3, 1, 1, 4], [3, 2, 1, 0, 4]):
        target = len(nums) - 1
        print(f"  nums={nums}  初始 target={target}(末尾)")
        for i in range(len(nums) - 2, -1, -1):
            need = target - i
            if i + nums[i] >= target:
                target = i
                print(
                    f"    i={i}: nums[{i}]={nums[i]} >= {need}  -> 可达, target 左移到 {target}"
                )
            else:
                print(f"    i={i}: nums[{i}]={nums[i]} <  {need}  -> 不可达")
        print(f"    => target={target}, {'可达末尾' if target == 0 else '不可达'}")

    # 与 LC 121 的"前缀 max/min 滚动量"模板呼应
    print("\n===== 呼应 LC 121: farthest 是「前缀 max」滚动量 =====")
    nums = [2, 3, 1, 1, 4]
    farthest = 0
    for i in range(len(nums)):
        if i > farthest:
            break
        before = farthest
        farthest = max(farthest, i + nums[i])
        print(f"  i={i}: farthest {before} -> {farthest}   = max(前缀, {i}+{nums[i]})")

    # DP 逐步演化: 看清 can 数组为什么永远是"一串 T 后面一串 F"
    print("\n===== DP 逐步演化: can 数组的形状 =====")
    for nums in ([2, 3, 1, 1, 4], [3, 2, 1, 0, 4]):
        n = len(nums)
        can = [False] * n
        can[0] = True
        print(f"  nums = {nums}")
        print(f"    初始(基例 can[0]=T){'':<6} can={['T' if c else 'F' for c in can]}")
        for i in range(n):
            if not can[i]:
                print(f"    i={i}: can[{i}]=F -> 跳过(无法从 i 起跳)")
                continue
            hi = min(n, i + nums[i] + 1)
            for j in range(i + 1, hi):
                can[j] = True
            if i == n - 1:
                span = "已在末尾, 无处可跳"
            elif hi > i + 1:
                span = f"[{i + 1},{hi - 1}]"
            else:
                span = "空(nums[i]=0, 落点只有自己)"
            print(f"    i={i}: 标记 {span:<26} can={['T' if c else 'F' for c in can]}")
        print(f"    答案 can[{n - 1}] = {can[n - 1]}")
        print()

    # "坑"检测法演示
    print("===== 坑检测法演示 =====")
    for nums in ([2, 3, 1, 1, 4], [3, 2, 1, 0, 4], [1, 0, 0], [1, 1, 1]):
        pits = [z for z in range(len(nums) - 1) if nums[z] == 0]
        print(
            f"  nums={str(nums):<18} 坑={pits if pits else '无(乌龟一路走到底)'} "
            f"-> {canJump_pits(nums)}"
        )

    print()
    print("ALL PASSED" if all_ok and mismatch == 0 else "SOME FAILED")
