"""
题号: LeetCode 134. 加油站 (Gas Station)
链接: https://leetcode.cn/problems/gas-station/description/
难度: 中等 | 来源: LC Hot 150 (贪心 / 前缀和)

题目描述
--------
在一条环路上有 n 个加油站, 其中第 i 个加油站有汽油 gas[i] 升。
你有一辆油箱容量无限的汽车, 从第 i 个加油站开往第 i+1 个加油站需要消耗汽油 cost[i] 升。
你从其中的一个加油站出发, 开始时油箱为空。
给定两个整数数组 gas 和 cost, 如果你可以按顺序绕环路行驶一周, 则返回出发时加油站的编号,
否则返回 -1。如果存在解, 则【保证】它是【唯一】的。

示例
----
示例 1:
    输入: gas = [1,2,3,4,5], cost = [3,4,5,1,2]
    输出: 3
    解释: 从 3 号站出发, 油箱变化 4 -> 8 -> 7 -> 6 -> 5 -> 0, 恰好绕回 3 号站。

示例 2:
    输入: gas = [2,3,4], cost = [3,4,3]
    输出: -1

约束
----
- n == gas.length == cost.length
- 1 <= n <= 10^5
- 0 <= gas[i], cost[i] <= 10^4
- 输入保证答案唯一

★ 第一步: 合成差分数组 ★
------------------------
    diff[i] = gas[i] - cost[i]
这一步把"加油"和"消耗"两个动作合并成"净收益", 问题变成:
    在【环形】数组 diff 上, 找一个起点 s, 使得从 s 开始的所有前缀和都 >= 0。
否则你要同时追踪 gas 的前缀和与 cost 的前缀和, 非常乱。

★ 为什么"前缀 + 后缀"这个迁移不适用 (对比 LC 238) ★
----------------------------------------------------
LC 238 是【双向】问题: "除我之外" = "左边全部 x 右边全部", 天然可拆成前缀 x 后缀。
LC 134 是【单向】问题: "从 s 出发一路走到底", 只需要一个方向的累计量。

|            | LC 238 除自身乘积 | LC 134 加油站        |
|------------|-------------------|----------------------|
| 问题形状   | 除我之外 = 左 x 右| 从 s 出发绕一圈      |
| 需要方向   | 双向              | 单向                 |
| 难点       | 分解              | 【找起点】           |

这题的难点不是"怎么分解", 而是"起点在哪" —— 前缀/后缀分解解决不了找起点。

★ 前缀和视角: 答案 = 全局前缀和的【最低点】★
----------------------------------------------
    S[0] = 0
    S[i] = diff[0] + diff[1] + ... + diff[i-1]      (i = 1..n)

若 S[n] < 0 -> 返回 -1; 否则 答案 = argmin(S[i]) for i in [0, n-1]。

实测: gas=[1,2,3,4,5], cost=[3,4,5,1,2]
    diff = [-2, -2, -2, 3, 3]
    S    = [0, -2, -4, -6, -3, 0]
                            ↑ 最小值 -6 在位置 3  =>  答案 = 3

直觉: S[i] 表示"前 i 个站点的累计净收益", 最小值所在处就是"欠债最深"的地方。
      从那里出发, 后面一路上都在"还债", 永远不会更糟。
(穷举 621752 个有解用例验证, 0 错误。)
缺点: 需要 O(n) 空间存 S。

★ 最优解: 一次遍历贪心, O(n) / O(1) ★
---------------------------------------
核心引理:
    若从 s 出发, 【首次】在 t 处油量变负, 那么任何 s' in (s, t] 出发,
    也必然【在 t 之前(含 t)】失败。

证明: t 是首次失败点, 所以 diff[s] + ... + diff[k] >= 0 对所有 k < t 成立。
      特别地 (s' - 1 <= t - 1 < t):
          diff[s] + ... + diff[s'-1] >= 0
      而 diff[s] + ... + diff[t] < 0。
      于是
          diff[s'] + ... + diff[t]
              = (diff[s] + ... + diff[t]) - (diff[s] + ... + diff[s'-1])
              <= diff[s] + ... + diff[t]
              < 0
      即从 s' 出发, 走到 t 之前必定已经失败。 证毕。
      (实测 77334 组 (s, s') 组合, 引理 0 违反。)

推论: 一旦失败, 可以把 [s+1, t] 这一整段全部排除, 起点直接跳到 t+1。
      每一段只被访问一次 -> O(n)。

代码:
    if sum(gas) < sum(cost): return -1      # 总油量不够 -> 必然无解
    total = 0
    start = 0
    for i in range(len(gas)):
        total += gas[i] - cost[i]
        if total < 0:                       # 从 start 出发到 i 失败了
            start = i + 1                   # 排除 [start, i]
            total = 0                       # 局部累计清零, 从下一段重算
    return start

totals 的双重角色: 局部上它是"从当前 start 出发到 i 的累计净收益";
每次清零后它只反映当前这一段。而全体的总和 = sum(gas) - sum(cost) >= 0,
这正是开头那句检查的意义 —— 它保证了最后一段不会失败, 从而 start <= n-1。

为什么 sum(gas) >= sum(cost) 是充要条件:
    必要: 绕一圈总消耗 = sum(cost), 总加油 = sum(gas), 必须够;
    充分: 若总和 >= 0, 贪心一定会剩下最后一段没被排除, 那一段的起点就是答案。

两种视角等价
------------
    前缀和的写法:  answer = argmin(S[0..n-1])
    贪心的写法:    answer = 最后一个被排除区间之后的位置
二者给出同一个下标; 贪心是 argmin 的 O(1) 空间流式实现。

易错点
------
1. ★ 判据必须是 total < 0, 不能写成 total <= 0 ★
   total == 0 表示"刚好到达, 油箱恰好为 0", 是合法的, 不算失败。
   写成 <= 0 会让 start 越过 n:
       gas=[1], cost=[1]       正确 start=0; <=0 版本给 1 (越界)
       gas=[1,1], cost=[1,1]   正确 start=0; <=0 版本给 2 (越界)
       gas=[0,0], cost=[0,0]   正确 start=0; <=0 版本给 2 (越界)
   (实测: [3,1,1]/[1,2,2] 正确 0, <=0 版本给 3)

2. ★ 别忘开头的 sum(gas) < sum(cost) -> -1 ★
   否则当总和为负时 start 可能变成 n(越界), 且语义上就是无解。

3. ★ 第一步一定先算 diff[i] = gas[i] - cost[i] ★
   否则要同时维护 gas 前缀和与 cost 前缀和, 判断"油够不够"会绕晕。

4. 关于"答案唯一": 题目额外声明了这一点。确实存在多个合法起点的退化输入
   (如 gas=[0,0], cost=[0,0] 时 0 和 1 都行), 此时并列取哪个取决于实现。
   题目保证不会出现这种用例。

复杂度: 时间 O(n) —— 一趟扫描;
        空间 O(1) —— 只用 total / start 两个变量。
"""


def canCompleteCircuit(gas: list[int], cost: list[int]) -> int:
    """主解: 一次遍历贪心。O(n) / O(1)。

    依赖核心引理: 从 s 出发首次在 t 失败 => (s, t] 内的起点也必然失败。
    于是失败时可以把 [start, i] 整段排除, 起点跳到 i+1。
    """
    if sum(gas) < sum(cost):
        return -1                     # 总油量不够, 必然无解(也防止 start 越界)

    total = 0                         # 当前这一段(从 start 出发)的累计净收益
    start = 0
    for i in range(len(gas)):
        total += gas[i] - cost[i]
        if total < 0:                 # ★ 必须是 < 0; == 0 表示刚好到达, 合法
            start = i + 1             # 排除 [start, i] 整段
            total = 0                 # 局部累计清零
    return start


def canCompleteCircuit_prefix_min(gas: list[int], cost: list[int]) -> int:
    """前缀和视角: 答案 = 全局前缀和的【最低点】。O(n) / O(n)。

    若 S[n] < 0 则无解; 否则答案 = argmin(S[i]), i in [0, n-1]。
    S[i] 表示"前 i 个站点的累计净收益", 最低点就是"欠债最深"处。
    """
    n = len(gas)
    diff = [g - c for g, c in zip(gas, cost)]

    if sum(diff) < 0:
        return -1

    # prefix[i] = diff[0] + ... + diff[i-1],  i = 0..n-1
    prefix = [0] * n
    for i in range(1, n):
        prefix[i] = prefix[i - 1] + diff[i - 1]

    # 找 [0, n) 内前缀和的最小值所在下标
    lowest = 0
    for i in range(1, n):
        if prefix[i] < prefix[lowest]:
            lowest = i
    return lowest


def canCompleteCircuit_brute(gas: list[int], cost: list[int]) -> int:
    """暴力解: 每个起点模拟一圈。O(n^2) / O(1)。仅作对照。"""
    n = len(gas)
    for start in range(n):
        tank = 0
        ok = True
        for k in range(n):
            i = (start + k) % n
            tank += gas[i] - cost[i]
            if tank < 0:
                ok = False
                break
        if ok:
            return start
    return -1


def canCompleteCircuit_wrong_le(gas: list[int], cost: list[int]) -> int:
    """反面教材: 把判据写成 total <= 0。会让 start 越界。

    total == 0 表示"刚好到达, 油箱恰好为 0", 是合法的, 不该重置。
    实测: gas=[1], cost=[1] -> 返回 1 (越界); gas=[1,1], cost=[1,1] -> 返回 2。
    """
    if sum(gas) < sum(cost):
        return -1
    total = 0
    start = 0
    for i in range(len(gas)):
        total += gas[i] - cost[i]
        if total <= 0:                # ★ 错在这里
            start = i + 1
            total = 0
    return start


def _check_lemma(gas: list[int], cost: list[int]) -> int:
    """验证核心引理: 返回被违反的 (s, s') 组合数(应为 0)。辅助函数, 非题解。"""
    n = len(gas)
    diff = [g - c for g, c in zip(gas, cost)]
    violated = 0

    def first_failure(start: int) -> int | None:
        tank = 0
        for k in range(n):
            tank += diff[(start + k) % n]
            if tank < 0:
                return k
        return None

    for s in range(n):
        t = first_failure(s)
        if t is None:
            continue
        for sp in range(1, t + 1):
            if first_failure((s + sp) % n) is None:
                violated += 1
    return violated


def _all_valid_starts(gas: list[int], cost: list[int]) -> list[int]:
    """列出所有合法起点(用于说明"答案唯一"这条保证的必要性)。辅助函数。"""
    n = len(gas)
    out = []
    for s in range(n):
        tank = 0
        ok = True
        for k in range(n):
            tank += gas[(s + k) % n] - cost[(s + k) % n]
            if tank < 0:
                ok = False
                break
        if ok:
            out.append(s)
    return out


if __name__ == "__main__":
    # (gas, cost, 期望答案)
    tests = [
        ([1, 2, 3, 4, 5], [3, 4, 5, 1, 2], 3),      # 官方示例 1
        ([2, 3, 4], [3, 4, 3], -1),                 # 官方示例 2
        ([5, 1, 2, 3, 4], [4, 4, 1, 5, 1], 4),      # 答案在末尾
        ([3, 1, 1], [1, 2, 2], 0),                  # 答案在开头
        ([2], [2], 0),                              # n=1 且恰好
        ([1], [2], -1),                             # n=1 且不够
        ([1], [1], 0),                              # ★ total 恰为 0: 合法, 不能重置
        ([1, 1], [1, 1], 0),                        # 同上
        ([0, 0], [0, 0], 0),                        # 全 0
        ([0, 1], [0, 0], 0),
        ([4], [5], -1),
        ([1, 2], [2, 1], 1),
    ]

    candidates = [
        canCompleteCircuit,
        canCompleteCircuit_prefix_min,
        canCompleteCircuit_brute,
    ]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for gas, cost, want in tests:
            got = func(gas[:], cost[:])
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] gas={str(gas):<18} cost={str(cost):<18} "
                  f"-> {got} (期望 {want})")
        print()

    # 穷举交叉验证
    print("===== 穷举交叉验证: n=1..5, gas/cost 取值 0..3 =====")
    from itertools import product

    for func in (canCompleteCircuit, canCompleteCircuit_prefix_min):
        bad = tot = 0
        first = None
        for n in range(1, 6):
            for g in product(range(4), repeat=n):
                for c in product(range(4), repeat=n):
                    want = canCompleteCircuit_brute(list(g), list(c))
                    if want == -1:
                        continue
                    tot += 1
                    if func(list(g), list(c)) != want:
                        bad += 1
                        if first is None:
                            first = (list(g), list(c), want, func(list(g), list(c)))
        print(f"  {func.__name__:<32} 有解 {tot:>7} 个, 答错 {bad}")
        if first:
            print(f"      反例 gas={first[0]} cost={first[1]} 正确={first[2]} 实际={first[3]}")
    print()

    # 核心引理验证
    print("===== 核心引理验证: 从 s 首次在 t 失败 => (s,t] 内起点也必然失败 =====")
    import random

    random.seed(134)
    total_checks = 0
    total_violations = 0
    for _ in range(4000):
        n = random.randint(2, 9)
        gas = [random.randint(0, 5) for _ in range(n)]
        cost = [random.randint(0, 5) for _ in range(n)]
        total_checks += 1
        total_violations += _check_lemma(gas, cost)
    lemma_ok = total_violations == 0
    all_ok &= lemma_ok
    print(f"[{'OK ' if lemma_ok else 'FAIL'}] 4000 组随机输入, 引理被违反 {total_violations} 次")
    print()

    # 前缀和视角演示
    print("===== 前缀和视角: 答案 = 累计欠债最深的位置 =====")
    gas, cost = [1, 2, 3, 4, 5], [3, 4, 5, 1, 2]
    diff = [g - c for g, c in zip(gas, cost)]
    prefix = [0]
    for x in diff:
        prefix.append(prefix[-1] + x)
    print(f"  gas  = {gas}")
    print(f"  cost = {cost}")
    print(f"  diff = {diff}          (diff[i] = gas[i] - cost[i])")
    print(f"  S    = {prefix}      (S[i] = diff[0..i-1] 之和)")
    n_g = len(gas)
    lowest_idx = min(range(n_g), key=lambda i: prefix[i])
    print(f"  [0,n) 内 S 的最小值 = {prefix[lowest_idx]}, 在位置 {lowest_idx} 取得")
    print(f"  => 答案 = {lowest_idx}")
    print()
    print("  从 3 出发的逐站油量:")
    tank = 0
    for k in range(n_g):
        i = (lowest_idx + k) % n_g
        tank += gas[i] - cost[i]
        print(f"    站 {i}: 加油 {gas[i]:>2} - 消耗 {cost[i]:>2} -> 油箱 {tank:>3}"
              f"{'   ❌ 失败' if tank < 0 else ''}")
    print()

    # 贪心的区间排除演示
    print("===== 贪心的区间排除: 一次遍历 =====")
    gas, cost = [1, 2, 3, 4, 5], [3, 4, 5, 1, 2]
    print(f"  gas={gas} cost={cost}")
    total = 0
    start = 0
    for i in range(len(gas)):
        before = total
        total += gas[i] - cost[i]
        if total < 0:
            print(f"    i={i}: total {before} + ({gas[i]}-{cost[i]}) = {total} < 0"
                  f"  -> 排除 [{start},{i}], 起点跳到 {i + 1}, total 归零")
            start = i + 1
            total = 0
        else:
            print(f"    i={i}: total {before} + ({gas[i]}-{cost[i]}) = {total}")
    print(f"  答案 = {start}")
    print()

    # 反面教材: <= 0
    print("===== 反面教材: 判据写成 total <= 0 =====")
    print(f"  {'gas':<18}{'cost':<18}{'< 0 (正确)':>12}{'<= 0 (错误)':>14}")
    for gas, cost in [([1], [1]), ([1, 1], [1, 1]), ([0, 0], [0, 0]),
                      ([3, 1, 1], [1, 2, 2]), ([1, 2, 3, 4, 5], [3, 4, 5, 1, 2])]:
        right = canCompleteCircuit(gas[:], cost[:])
        wrong = canCompleteCircuit_wrong_le(gas[:], cost[:])
        flag = "" if right == wrong else "   <-- 越界/错误"
        print(f"  {str(gas):<18}{str(cost):<18}{right:>12}{wrong:>14}{flag}")
    print("  => total == 0 表示『刚好到达, 油箱恰好为 0』, 是合法的, 不能重置")
    print()

    # 答案唯一性说明
    print("===== 为什么题目要额外声明『答案唯一』 =====")
    found = 0
    for n in (2, 3):
        for g in product(range(3), repeat=n):
            for c in product(range(3), repeat=n):
                valid = _all_valid_starts(list(g), list(c))
                if len(valid) >= 2:
                    print(f"  gas={list(g)} cost={list(c)}  合法起点={valid}")
                    found += 1
                    if found >= 4:
                        break
            if found >= 4:
                break
        if found >= 4:
            break
    print("  => 退化输入确实可能多解, 题目保证测试数据不会出现这种情况")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
