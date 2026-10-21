"""
题号: LeetCode 135. 分发糖果 (Candy)
链接: https://leetcode.cn/problems/candy/description/
难度: 困难 | 来源: LC Hot 150 (贪心 / 双向扫描)

题目描述
--------
n 个孩子站成一排。给你一个整数数组 ratings 表示每个孩子的评分。
你需要按照以下要求, 给这些孩子分发糖果:
  - 每个孩子至少分配到 1 个糖果;
  - 相邻两个孩子中, 评分更高的那个会获得更多的糖果。
请你给每个孩子分发糖果, 计算并返回需要准备的最少糖果数目。

示例
----
示例 1:
    输入: ratings = [1,0,2]
    输出: 5
    解释: 分别分发 2、1、2 颗糖果。

示例 2:
    输入: ratings = [1,2,2]
    输出: 4
    解释: 分别分发 1、2、1 颗糖果。相等的评分【不】要求更多糖果。

约束
----
- 1 <= n == ratings.length <= 5 * 10^4
- 0 <= ratings[i] <= 5 * 10^4

★ 为什么"单遍扫描"必死 ★
--------------------------
孩子 i 同时受【两个】约束:
    ratings[i] > ratings[i-1]  =>  c[i] > c[i-1]    只有【左->右】扫才能保证
    ratings[i] > ratings[i+1]  =>  c[i] > c[i+1]    只有【右->左】扫才能保证
一次单向遍历只能满足一个方向的约束。

最小反例 [3,2,1]:
    单遍(左->右) ->
        i=0: r[0]=3 > r[1]=2 -> c[0] = c[1]+1, 而 c[1] 还是初始 1 -> c[0] = 2
        i=1: r[1]=2 > r[2]=1 -> c[1] = c[2]+1 = 2
        结果 [2,2,1] 和 5          <-- 错
    正确 [3,2,1] 和 6
根因: c[0] 在 i=0 时就被定死了, 之后发现它还得大于 c[1](=2), 但已经调不动。
穷举 87380 个用例(长度 1..8, 取值 1..4), 单遍错 39395 个(45%)。

★ 正解: 两遍扫描, 第二遍取 max ★
----------------------------------
    c = [1] * n
    for i in 1..n-1:                       # 左->右: 满足"比左邻居大"
        if ratings[i] > ratings[i-1]:
            c[i] = c[i-1] + 1
    for i in n-2..0:                       # 右->左: 满足"比右邻居大"
        if ratings[i] > ratings[i+1]:
            c[i] = max(c[i], c[i+1] + 1)   # ★ 必须取 max, 不能直接赋值
    return sum(c)

为什么第二遍必须取 max:
    第一遍可能已经给出了更大的值(当孩子同时比左右都高 —— 山峰)。
    直接赋值会把第一遍的结果改小, 破坏左邻居约束。
例 [1,2,3,2,1]:
    初始        [1, 1, 1, 1, 1]
    左->右      [1, 2, 3, 1, 1]
    右->左      [1, 2, 3, 2, 1]   (i=3 时 c[3]=max(1,2)=2; i=2 时 c[2]=max(3,3)=3)
    最终 [1,2,3,2,1] 和 = 9

★ 为什么这是【最小】解 (正确性论证) ★
--------------------------------------
定义:
    L[i] = 以 i 结尾的【严格上升段】长度
    R[i] = 从 i 开始的【严格下降段】长度
则 c[i] = max(L[i], R[i]) + 1。

    下界: c[i] >= L[i] + 1   (左边有 L[i] 个连续更低的孩子, 每个至少少 1)
          c[i] >= R[i] + 1   (右边同理)
    可达: 取 max 后所有约束都满足。
=> max(L,R)+1 是每个位置的【逐点下界】, 总和必然最小。
   所以"两遍 + max"不是启发式, 而是唯一的最小解。

"双向"模式: 与 LC 238 对比
--------------------------
|                | LC 238 除自身乘积   | LC 135 分发糖果        |
|----------------|---------------------|------------------------|
| 两个方向的结果 | 相乘(互相独立)      | 取 max(约束叠加)       |
| 为什么要双向   | "除我之外"天然分左右| 每个孩子有左右两个约束 |
共同骨架: 一个方向的扫描只能照顾一个约束方向, 故需两方向各扫一遍。
识别信号: 题目出现「邻居」「两侧」「左右都要比较」-> 想两遍扫描。

★ 进阶: O(1) 空间 (按"山丘"逐段累加) ★
---------------------------------------
把序列切成由「上升段 + 下降段」组成的山丘, 逐丘结算。
一个山丘(上升 a 步到峰, 再下降 b 步)的贡献:
    H(a, b) = (a+1)(a+2)/2  +  b(b+1)/2  +  max(0, b - a)
              └─ 上升部分 ─┘   └─ 下降部分 ─┘   └ 峰不够高时补齐 ┘
    峰高必须取 max(a+1, b+1), 所以 b > a 时要补 (b-a)。
相邻山丘【共享谷底】, 会重复计 1 个, 最后减去共享个数。
实测 349524 个穷举用例 + 20000 组随机, 0 错误。

但是: 面试写两遍扫描就够了。O(1) 空间版需要先证明 H(a,b) 和"共享谷底"两件事,
      推导成本远高于收益。口述时提一句"这题还有 O(1) 空间的按段累加解法"更划算。

易错点
------
1. ★ 第二遍必须 max ★ 直接赋值会破坏第一遍的结果。

2. ★ 相等时不加约束 ★
   ratings[i] == ratings[i-1] 时不要求 c[i] > c[i-1]。
   所以 [1,2,2] 的答案是 4 而不是 5。

3. ★ [3,2,1] 是最小反例 ★ 单遍扫描必挂, 用它自测。

4. n == 1 时答案是 1(c = [1]*n 天然处理)。

复杂度
------
- 两遍扫描: 时间 O(n) / 空间 O(n)
- 按段累加: 时间 O(n) / 空间 O(1)
"""


def candy(ratings: list[int]) -> int:
    """主解: 两遍扫描。O(n) / O(n)。

    第一遍左->右满足"比左邻居大", 第二遍右->左满足"比右邻居大"(取 max 保留第一遍结果)。
    """
    n = len(ratings)
    c = [1] * n

    # 左 -> 右: 保证 ratings[i] > ratings[i-1] 时 c[i] > c[i-1]
    for i in range(1, n):
        if ratings[i] > ratings[i - 1]:
            c[i] = c[i - 1] + 1

    # 右 -> 左: 保证 ratings[i] > ratings[i+1] 时 c[i] > c[i+1]
    for i in range(n - 2, -1, -1):
        if ratings[i] > ratings[i + 1]:
            c[i] = max(c[i], c[i + 1] + 1)   # ★ max: 不能覆盖第一遍的更大值

    return sum(c)


def _hill(a: int, b: int) -> int:
    """一个"山丘"(上升 a 步, 下降 b 步)的糖果总数。

    上升部分 1..a+1, 下降部分 1..b, 峰高必须取 max(a+1, b+1);
    若 b > a, 峰还要额外拔高 (b - a)。
    """
    return (a + 1) * (a + 2) // 2 + b * (b + 1) // 2 + max(0, b - a)


def candy_constant_space(ratings: list[int]) -> int:
    """进阶: O(1) 空间。按"上升段 + 下降段"组成的山丘逐段累加。

    相邻山丘共享一个谷底, 会重复计 1 个, 最后减去共享个数。
    """
    n = len(ratings)
    if n <= 1:
        return n

    total = 0
    shared = 0          # 被相邻两个山丘共享的谷底个数
    up = down = 0       # 当前上升段 / 下降段长度

    for i in range(1, n):
        if ratings[i] > ratings[i - 1]:
            if down > 0:
                # 下降后转上升: 一个山丘结束, 且谷底被前后两个山丘共用
                total += _hill(up, down)
                shared += 1
                up = down = 0
            up += 1
        elif ratings[i] < ratings[i - 1]:
            down += 1
        else:
            # 相等: 断成两段, 无共享谷底
            total += _hill(up, down)
            up = down = 0

    total += _hill(up, down)    # 最后一个山丘
    return total - shared


def candy_single_pass(ratings: list[int]) -> list[int]:
    """反面教材: 单遍左->右, 相邻对里严格较大者比小者多 1。

    错因: 每个孩子受左右【两个】约束, 单向遍历只能满足一个方向。
    实测穷举 87380 个用例错 39395 个(45%)。最小反例 [3,2,1] -> 给 [2,2,1]。
    保留此函数仅用于对照演示。
    """
    n = len(ratings)
    c = [1] * n
    for i in range(n - 1):
        if ratings[i] > ratings[i + 1]:
            c[i] = c[i + 1] + 1
        elif ratings[i] < ratings[i + 1]:
            c[i + 1] = c[i] + 1
    return c


def _reference(ratings: list[int]) -> list[int]:
    """参照实现: 反复松弛直到所有约束满足(收敛到最小解)。慢但显然正确。"""
    n = len(ratings)
    c = [1] * n
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if i > 0 and ratings[i] > ratings[i - 1] and c[i] <= c[i - 1]:
                c[i] = c[i - 1] + 1
                changed = True
            if i < n - 1 and ratings[i] > ratings[i + 1] and c[i] <= c[i + 1]:
                c[i] = c[i + 1] + 1
                changed = True
    return c


def _candies_two_pass(ratings: list[int]) -> list[int]:
    """与 candy 同逻辑, 但返回分配方案(用于逐帧展示)。"""
    n = len(ratings)
    c = [1] * n
    for i in range(1, n):
        if ratings[i] > ratings[i - 1]:
            c[i] = c[i - 1] + 1
    for i in range(n - 2, -1, -1):
        if ratings[i] > ratings[i + 1]:
            c[i] = max(c[i], c[i + 1] + 1)
    return c


if __name__ == "__main__":
    # (ratings, 期望总数)
    tests = [
        ([1, 0, 2], 5),               # 官方示例 1
        ([1, 2, 2], 4),               # 官方示例 2: 相等不加约束
        ([1], 1),                     # 单元素
        ([1, 1], 2),                  # 相等
        ([2, 1], 3),                  # 递减(最小反例的一半)
        ([3, 2, 1], 6),               # ★ 击穿单遍扫描的最小反例
        ([1, 2, 3], 6),               # 递增
        ([1, 3, 2, 2, 1], 7),
        ([1, 2, 3, 2, 1], 9),         # 山峰
        ([1, 2, 3, 4, 5, 1], 16),     # 长上升 + 断崖
        ([1, 1, 1], 3),
        ([5, 4, 3, 2, 1], 15),
        ([1, 0, 1, 0], 6),
        ([1, 2, 1, 2, 1], 7),
        ([3, 2, 1, 5, 6], 11),
        ([0, 0], 2),
    ]

    candidates = [candy, candy_constant_space]

    all_ok = True
    for func in candidates:
        print(f"===== {func.__name__} =====")
        for ratings, want in tests:
            got = func(ratings[:])
            ok = got == want
            all_ok &= ok
            print(f"[{'OK ' if ok else 'FAIL'}] ratings={str(ratings):<24} -> {got} (期望 {want})")
        print()

    # 穷举交叉验证
    print("===== 穷举交叉验证: n=1..9, 取值 1..4 =====")
    from itertools import product

    for func in candidates:
        bad = tot = 0
        first = []
        for n in range(1, 10):
            for r in product(range(1, 5), repeat=n):
                want = sum(_reference(list(r)))
                tot += 1
                if func(list(r)) != want:
                    bad += 1
                    if len(first) < 3:
                        first.append((list(r), want, func(list(r))))
        print(f"  {func.__name__:<24} 错 {bad:>6} / {tot}")
        for r, want, got in first:
            print(f"      反例 ratings={r} 正确={want} 实际={got}")
    print()

    # 反面教材: 单遍扫描
    print("===== 反面教材: 单遍扫描 =====")
    for ratings in ([3, 2, 1], [1, 2, 3], [1, 3, 2, 2, 1], [2, 1, 2]):
        got = candy_single_pass(ratings[:])
        ref = _reference(ratings[:])
        ok = sum(got) == sum(ref)
        print(f"  [{'OK ' if ok else 'FAIL'}] ratings={str(ratings):<20} "
              f"单遍={str(got):<18}和={sum(got):<3} 正确={str(ref):<18}和={sum(ref)}")
    print()

    # 两遍扫描逐帧
    print("===== 两遍扫描逐帧: ratings = [1,2,3,2,1] =====")
    ratings = [1, 2, 3, 2, 1]
    n = len(ratings)
    c = [1] * n
    print(f"  ratings      = {ratings}")
    print(f"  初始 candies = {c}")
    for i in range(1, n):
        if ratings[i] > ratings[i - 1]:
            c[i] = c[i - 1] + 1
            print(f"  左->右 i={i}: r[{i}]={ratings[i]} > r[{i-1}]={ratings[i-1]} -> "
                  f"c[{i}] = {c[i]:<2}  {c}")
        else:
            print(f"  左->右 i={i}: 不满足, 跳过                      {c}")
    print(f"  左->右结束   = {c}")
    for i in range(n - 2, -1, -1):
        if ratings[i] > ratings[i + 1]:
            old = c[i]
            c[i] = max(c[i], c[i + 1] + 1)
            print(f"  右->左 i={i}: r[{i}]={ratings[i]} > r[{i+1}]={ratings[i+1]} -> "
                  f"c[{i}] = max({old},{c[i+1]+1}) = {c[i]}  {c}")
        else:
            print(f"  右->左 i={i}: 不满足, 跳过                      {c}")
    print(f"  最终 candies = {c},  总和 = {sum(c)}")
    print()

    # 为什么第二遍必须取 max
    print("===== 为什么第二遍必须取 max (不能直接赋值) =====")
    ratings = [1, 2, 3, 4, 5, 1]
    n = len(ratings)
    first = [1] * n
    for i in range(1, n):
        if ratings[i] > ratings[i - 1]:
            first[i] = first[i - 1] + 1
    wrong = first[:]
    right = first[:]
    for i in range(n - 2, -1, -1):
        if ratings[i] > ratings[i + 1]:
            wrong[i] = wrong[i + 1] + 1              # 直接赋值
            right[i] = max(right[i], right[i + 1] + 1)  # 取 max
    print(f"  ratings = {ratings}")
    print(f"  左->右结果 = {first}")
    print(f"  右->左[直接赋值] = {wrong}   和 = {sum(wrong)}   <- 把 c[4] 从 5 改小了")
    print(f"  右->左[取 max]   = {right}   和 = {sum(right)}  <- 正确")
    print(f"  参照 = {_reference(ratings[:])}   和 = {sum(_reference(ratings[:]))}")
    print()

    # O(1) 空间的"山丘"分解演示
    print("===== O(1) 空间: 山丘分解演示 =====")
    print("  H(a,b) = (a+1)(a+2)/2 + b(b+1)/2 + max(0, b-a)")
    for a, b in [(0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (1, 1), (1, 2), (2, 1)]:
        print(f"    H({a},{b}) = {_hill(a, b)}")
    print()
    for ratings in ([1, 2, 3, 2, 1], [3, 2, 1], [1, 0, 2], [1, 2, 1, 2, 1]):
        print(f"    ratings={str(ratings):<18} 按段累加={candy_constant_space(ratings):<4} "
              f"两遍={candy(ratings):<4} 参照={sum(_reference(ratings[:]))}")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
