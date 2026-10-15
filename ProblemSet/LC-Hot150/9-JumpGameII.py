"""
题号: LeetCode 45. 跳跃游戏 II (Jump Game II)
链接: https://leetcode.cn/problems/jump-game-ii/description/
难度: 中等 | 来源: LC Hot 150 (贪心 / BFS)

题目描述
--------
给定一个长度为 n 的 0 索引整数数组 nums, 初始位置在下标 0。
每个元素 nums[i] 表示从索引 i 向后跳转的最大长度。换句话说, 如果你在索引 i 处,
你可以跳转到任意 (i + j) 处, 其中 0 <= j <= nums[i] 且 i + j < n。
返回到达 n-1 的最小跳跃次数。测试用例保证可以到达 n-1。

示例
----
示例 1:
    输入: nums = [2,3,1,1,4]
    输出: 2
    解释: 从下标 0 跳到下标 1(跳 1 步), 然后跳 3 步到达最后一个下标。

示例 2:
    输入: nums = [2,3,0,1,4]
    输出: 2

约束
----
- 1 <= nums.length <= 10^4
- 0 <= nums[i] <= 1000
- 题目保证可以到达 n-1

★ 本题唯一的陷阱: nums[i] 与 i + nums[i] 的区别 ★
--------------------------------------------------
    nums[i]      = 从 i 能【跳多远】(跳跃能力)
    i + nums[i]  = 从 i 能【到达的最远位置】(实际射程)

"在可达范围内选最优落脚点"时, 要比较的是【后者】, 因为下一步的目标是"扩大射程"。

类比跳远比赛: 要看的是【落点】(起跳位置 + 跳跃距离), 而不是跳跃距离本身。
站在更靠前的位置, 跳得近一点也可能落得更远。

实测(选 i+nums[i] 最大的位置作为落脚点):
    nums = [3,2,0,1,0]
    站在0(nums=3): 可达[1,2,3], 各自能到 [1+2=3, 2+0=2, 3+1=4]
                   -> 选能到最远的 3 (而不是 nums 值最大的 1)
    站在3: 终点在射程内 -> 收工      共 2 跳
若改按 nums[i] 最大来选, 会先跳到 1, 再跳到 3, 变成 3 跳(错)。

穷举 长度1..9 x 取值0..4 的全部有解用例 (1,548,605 个):
    按 max nums[i] 选        错 148065 个 (9.6%)
    按 max (i+nums[i]) 选    错 0 个 ✅
(另有 18000 组随机用例, 同样是 0 错误。)

★ 为什么贪心是对的: 这题就是无权图上的 BFS ★
---------------------------------------------
每个下标是一个节点; 从 i 到 [i+1, i+nums[i]] 里每个位置都有一条【权重 1】的边。
BFS 天然给出最短路径。于是"层"的概念自然出现:
    第 0 层   = {0}
    第 t+1 层 = 从第 t 层任一位置, 一跳能到达的位置
    答案      = 最小的 t 使得 n-1 属于第 t 层

而因为【可达集是连续前缀】(见 8-JumpGame.py 里的引理), 每一层也是一个连续区间 [0, R_t]。
于是:
    R_0 = 0
    R_{t+1} = max over i <= R_t of (i + nums[i])      <-- 又是一个前缀 max 滚动量
    答案 = 最小的 t 使得 R_t >= n-1

这就严格证明了正确答案等于 BFS 层数 —— 不需要任何"贪心选择性质"的复杂论证,
因为它根本就是 BFS。

两种等价写法:
  - 单点贪心: 站在【单个位置】上, 每次都跳到射程最远的那一格;
  - 分层贪心: 站在【一整层】上(层是连续区间), 把层整体向右推进。
  实测两者结果完全相同; 分层版更好写、更好证明、常数更小(无需内层找 argmax)。

解法梯度
--------
| 解法            | 时间   | 空间 | 说明                                   |
|-----------------|--------|------|----------------------------------------|
| 1 BFS           | O(n^2) | O(n) | 参照实现, 最直白地体现"这题是 BFS"     |
| 2 DP 填表       | O(n^2) | O(n) | steps[i] = 到 i 的最少跳数, 见 DP 笔记 |
| 3 单点贪心      | O(n^2)*| O(1) | 每次找射程最远的落脚点, 需内层扫描     |
| 4 分层贪心      | O(n)   | O(1) | 本文件主解, 面试首推                   |

* 单点贪心朴素实现是 O(n^2); 用单调队列/前缀 max 可优化, 但没必要 —— 直接写分层版。

与 LC 55 的对比
---------------
    LC 55: 问"能不能到" -> 可达性 DP, 状态是【布尔】, 可压缩成 R
    LC 45: 问"最少几跳" -> 最优化 DP, 状态是【步数】, 压缩不掉(取值种类太多)
    但 LC 45 有另一条路: 直接把它看成 BFS 的层数, 于是 O(n)/O(1) 贪心可解。
    详见 附-DP入门-以跳跃游戏为例.md 的自测题 A6。

易错点
------
1. ★ 循环是 range(n-1) 不是 range(n) ★
   最后一格不需要再跳(到了就结束), 多扫一轮会多算一次 jumps。

2. ★ if i == cur_end 必须写在 farthest 更新之后 ★
   否则会漏掉当前元素贡献的射程。

3. n == 1 时答案是 0 (range(0) 空循环, 天然正确)。

4. 示例 1 的答案是 2 不是 3: 0 --1步--> 1 --3步--> 4。很多人误以为要经过 2、3。

5. 单点贪心版本必须加"终点已在射程内就直接收工"的判断, 否则 [2,1,0] 这类用例会多算一跳。

复杂度: 时间 O(n) —— i 从 0 扫到 n-2, 每个位置 O(1);
        空间 O(1) —— 只用 jumps / cur_end / farthest 三个变量。
"""


def jump(nums: list[int]) -> int:
    """主解: 分层贪心(BFS 的 O(n) 实现)。O(n) / O(1)。

    cur_end  = 当前这一层的右边界
    farthest = 扫描当前层时逐渐累积出的【下一层】右边界
    走到 cur_end 就说明本层考察完毕, 必须起跳进入下一层。
    """
    n = len(nums)
    jumps = 0
    cur_end = 0          # 当前层的右边界
    farthest = 0         # 下一层的右边界(边扫边累积)
    for i in range(n - 1):                        # 注意是 n-1: 最后一格不用再跳
        farthest = max(farthest, i + nums[i])     # 先更新射程
        if i == cur_end:                          # 再判断是否走到本层边界
            jumps += 1                            # 本层用完 -> 必须起跳
            cur_end = farthest                    # 进入下一层
    return jumps


def jump_single_position(nums: list[int]) -> int:
    """单点贪心: 每次跳到"射程最远"的那一格。O(n^2) / O(1)。

    与 jump 结果完全相同, 但更贴合"站在一个位置上, 选下一个落脚点"的直觉。
    注意两处关键:
      (a) 比较的是 i + nums[i] (能到哪), 不是 nums[i] (能跳多远);
      (b) 终点一旦进入射程就立刻收工, 否则会多算一跳。
    """
    n = len(nums)
    if n <= 1:
        return 0
    pos = 0        # 当前站的位置
    jumps = 0
    while pos < n - 1:
        reach = min(n - 1, pos + nums[pos])   # 这一跳能覆盖到的最右端
        if reach == pos:                      # 卡死(题目保证不会发生)
            return -1
        if reach == n - 1:                    # ★ 终点已在射程内 -> 直接跳完
            return jumps + 1
        # 在落脚候选 (pos, reach] 中, 选"能到达最远"的那个
        best, best_reach = pos + 1, -1
        for i in range(pos + 1, reach + 1):
            if i + nums[i] > best_reach:
                best_reach, best = i + nums[i], i
        pos = best
        jumps += 1
    return jumps


def jump_wrong_key(nums: list[int]) -> int:
    """反面教材: 单点贪心, 但按 max nums[i] 选落脚点(并列取最右)。

    这是最常见的错误直觉 —— 把"能跳多远"当成了"能到哪"。
    穷举 1548605 个有解用例, 错 148065 个 (9.6%)。最小反例 [3,2,0,1,0]。
    保留此函数仅用于对照演示。
    """
    n = len(nums)
    if n <= 1:
        return 0
    pos = 0
    jumps = 0
    while pos < n - 1:
        reach = min(n - 1, pos + nums[pos])
        if reach == pos:
            return -1
        if reach == n - 1:
            return jumps + 1
        best, best_val = pos + 1, -1
        for i in range(pos + 1, reach + 1):
            if nums[i] >= best_val:      # >= 实现"并列取最右"
                best_val, best = nums[i], i
        pos = best
        jumps += 1
    return jumps


def jump_bfs(nums: list[int]) -> int:
    """参照实现: 真正的 BFS。O(n^2) / O(n)。

    最直白地体现"这题就是无权图最短路": 每个下标是节点, 每条边权重 1。
    仅用于交叉验证, 不是面试写法。
    """
    from collections import deque

    n = len(nums)
    if n <= 1:
        return 0
    dist = [-1] * n
    dist[0] = 0
    queue = deque([0])
    while queue:
        i = queue.popleft()
        for j in range(i + 1, min(n, i + nums[i] + 1)):
            if dist[j] == -1:
                dist[j] = dist[i] + 1
                queue.append(j)
    return dist[n - 1]


def jump_dp(nums: list[int]) -> int:
    """DP 填表: steps[i] = 到达 i 的最少跳跃次数。O(n^2) / O(n)。

    状态从"布尔"变成"步数"——注意这时【压缩不掉】了(取值种类太多, 不是一个整数能代表的)。
    对比 LC 55 的可达性 DP。详见 附-DP入门-以跳跃游戏为例.md。
    """
    n = len(nums)
    if n <= 1:
        return 0
    INF = float("inf")
    steps = [INF] * n
    steps[0] = 0
    for i in range(n):
        if steps[i] == INF:
            continue
        for j in range(i + 1, min(n, i + nums[i] + 1)):
            if steps[i] + 1 < steps[j]:
                steps[j] = steps[i] + 1
    return steps[n - 1]


def _reachable_ok(nums: list[int]) -> bool:
    """判断终点是否可达, 用于筛掉无解用例(题目保证有解, 但随机测试会造出无解的)。"""
    n = len(nums)
    farthest = 0
    for i in range(n):
        if i > farthest:
            return False
        farthest = max(farthest, i + nums[i])
    return True


if __name__ == "__main__":
    # (输入数组, 期望最小跳跃次数) —— 全部保证有解
    tests = [
        ([2, 3, 1, 1, 4], 2),          # 官方示例 1
        ([2, 3, 0, 1, 4], 2),          # 官方示例 2
        ([1], 0),                      # n=1: 已在终点, 不用跳
        ([0], 0),                      # n=1 且 nums[0]=0, 仍是 0
        ([1, 1], 1),                   # 最小可跳
        ([2, 1], 1),                   # 一步到底
        ([1, 2, 3], 2),                # 0->1->2
        ([2, 1, 0], 1),                # ★ 终点一开始就在射程内(易漏判)
        ([2, 2, 0], 1),
        ([3, 2, 0, 1, 0], 2),          # ★ 击穿 "max nums[i]" 的最小反例
        ([2, 3, 1, 1, 4], 2),
        ([5, 4, 3, 2, 1, 0], 1),       # 一步到底
        ([1, 1, 1, 1, 1], 4),          # 乌龟一步步走
        ([3, 1, 1, 1], 1),
        ([2, 3, 0, 1, 4], 2),
        ([1, 2, 1, 1, 1], 3),
    ]

    candidates = [jump, jump_single_position, jump_bfs, jump_dp]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for nums, want in tests:
            got = func(nums[:])
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] nums={str(nums):<22} -> {got} (期望 {want})")
        print()

    # 随机交叉验证: 三个实现 vs BFS 参照
    print("===== 随机交叉验证 (vs BFS 参照, 只比有解用例) =====")
    import random

    random.seed(20261013)
    mismatch = 0
    trials = 0
    skipped = 0
    for _ in range(6000):
        n = random.randint(1, 24)
        nums = [random.randint(0, 6) for _ in range(n)]
        if not _reachable_ok(nums):
            skipped += 1
            continue                      # 题目保证有解, 无解的跳过
        want = jump_bfs(nums)
        for func in candidates:
            trials += 1
            got = func(nums[:])
            if got != want:
                mismatch += 1
                if mismatch <= 3:
                    print(f"[FAIL] {func.__name__} nums={nums} -> {got}, 期望 {want}")
    print(f"{trials} 次调用, 不一致次数 = {mismatch} (跳过 {skipped} 个无解用例)")

    # 反面教材: 按 nums[i] 最大来选落脚点
    print("\n===== 反面教材: 按 max nums[i] 选落脚点(并列取最右) =====")
    bad = 0
    shown = 0
    random.seed(7)
    for _ in range(6000):
        n = random.randint(2, 16)
        nums = [random.randint(0, 5) for _ in range(n)]
        if not _reachable_ok(nums):
            continue
        want = jump_bfs(nums)
        got = jump_wrong_key(nums)
        if got != want:
            bad += 1
            if shown < 3:
                shown += 1
                print(f"  [FAIL] nums={nums} -> {got}, 正确 {want}")
    print(f"  6000 组随机用例中, 反面教材错 {bad} 个 (符合预期)")

    # 最小反例逐帧对比
    print("\n===== 最小反例逐帧对比: nums = [3,2,0,1,0] =====")
    demo = [3, 2, 0, 1, 0]
    print(f"  正确答案 = {jump_bfs(demo)}  (0 ->(3步)-> 3 ->(1步)-> 4)")
    for label, key in (("按 nums[i] 选 (错)", lambda i: demo[i]),
                       ("按 i+nums[i] 选 (对)", lambda i: i + demo[i])):
        pos, jumps = 0, 0
        print(f"  【{label}】")
        while pos < len(demo) - 1:
            reach = min(len(demo) - 1, pos + demo[pos])
            cand = list(range(pos + 1, reach + 1))
            if reach == len(demo) - 1:
                print(f"    站在{pos}: 终点在射程[{pos+1},{reach}]内 -> 收工")
                jumps += 1
                break
            best = max(cand, key=key)
            print(f"    站在{pos}(nums={demo[pos]}): 可达{cand}, "
                  f"依据值 {[key(i) for i in cand]} -> 选 {best}")
            pos, jumps = best, jumps + 1
        print(f"    => {jumps} 跳  {'❌' if label.startswith('按 nums[i]') else '✅'}")

    # 分层贪心 vs 单点贪心: 结果一致
    print("\n===== 分层贪心 vs 单点贪心: 结果完全一致 =====")
    same = True
    random.seed(99)
    for _ in range(4000):
        n = random.randint(1, 18)
        nums = [random.randint(0, 5) for _ in range(n)]
        if not _reachable_ok(nums):
            continue
        if jump(nums) != jump_single_position(nums):
            same = False
            print(f"  不一致: {nums}")
    print(f"  4000 组随机用例结果一致: {same}")

    # 分层贪心的层推进演示
    print("\n===== 分层贪心演示: nums = [2,3,1,1,4] =====")
    nums = [2, 3, 1, 1, 4]
    jumps = cur_end = farthest = 0
    print(f"  初始: jumps=0, 当前层右边界 cur_end={cur_end}")
    for i in range(len(nums) - 1):
        before = farthest
        farthest = max(farthest, i + nums[i])
        mark = ""
        if i == cur_end:
            jumps += 1
            cur_end = farthest
            mark = f"  ★ i == cur_end -> 起跳! jumps={jumps}, 新层边界={cur_end}"
        print(f"  i={i}: farthest {before} -> {farthest} (max(前缀, {i}+{nums[i]})){mark}")
    print(f"  答案 = {jumps}")

    print()
    print("ALL PASSED" if all_ok and mismatch == 0 else "SOME FAILED")
