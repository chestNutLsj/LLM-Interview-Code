"""
题号: LeetCode 380. O(1) 时间插入、删除和获取随机元素
      (Insert Delete GetRandom O(1))
链接: https://leetcode.cn/problems/insert-delete-getrandom-o1/description/
难度: 中等 | 来源: LC Hot 150 (设计题)

题目描述
--------
实现 RandomizedSet 类:
    RandomizedSet()          初始化 RandomizedSet 对象
    bool insert(int val)     当元素 val 不存在时插入该项并返回 true; 否则返回 false
    bool remove(int val)     当元素 val 存在时移除该项并返回 true; 否则返回 false
    int getRandom()          随机返回现有集合中的一项(调用时保证集合非空);
                             每个元素应有【相同的概率】被返回。
所有函数的【平均】时间复杂度必须为 O(1)。

示例
----
输入:
    ["RandomizedSet", "insert", "remove", "insert", "getRandom", "remove", "insert", "getRandom"]
    [[], [1], [2], [2], [], [1], [2], []]
输出:
    [null, true, false, true, 2, true, false, 2]

约束
----
- -2^31 <= val <= 2^31 - 1
- 最多调用 insert / remove / getRandom 共 2 * 10^5 次
- 调用 getRandom 时集合中至少存在一个元素

★ 关键认知: 光有哈希表做不出 O(1) 的 getRandom ★
------------------------------------------------
哈希表能做到 O(1): 判存在、插入、按值删除。
哈希表【做不到】O(1): 均匀随机取一个元素 —— 必须先物化所有 key, 那是 O(n)。
实测(n=100000, 各取 1000 次随机):
    set  上取随机: 0.5339s     (每次 O(n))
    list 上取随机: 0.000099s   (每次 O(1), 按下标)
    差了约 5400 倍。

所以本题需要【两种结构组合】, 且二者互为所需:
    动态数组 nums : 提供 O(1) 随机下标访问  -> 服务 getRandom
    哈希表   pos  : 值 -> 下标, O(1) 按值定位 -> 服务 insert / remove
    数组给不了"按值定位", 哈希表给不了"随机访问"。

★ 关于"把 val 量化到操作次数的量级" ★
--------------------------------------
这个直觉方向是对的, 但【哈希表本身就是那个量化器】, 不需要额外的压缩步骤。
"量化"在算法里有两个不同的名字, 取决于是否提前知道所有值:
    离线(提前拿到全部操作) -> 坐标压缩: 先收集所有值, 排序, 建映射表
    在线(边来边处理)       -> 哈希表  : 来一个处理一个, 无需预知
本题是【在线】的: insert(val) 随时可能引入全新值, 没法预先建映射表。
而哈希表恰恰免除了"预知"这个要求。

实测"量化"发生在哪:
    原始 val (值域 2^32):   [2147483647, -2147483648, 0, 123456789]
    pos 的 value (下标域):  [0, 1, 2, 3]      <-- 已量化到 [0, 操作次数)
即 pos[val] = len(nums) 这一行, 就是在做"把大值域量化到小下标域"。

★ 核心矛盾与破解: 交换删除法 ★
------------------------------
数组"按下标读"是 O(1), 但"按值删除"必须移动后续元素, 是 O(n)。
破解: 把被删元素与【最后一个元素】交换, 然后 pop() 掉末尾。
    - 删除变 O(1);
    - 代价是【丢失顺序】, 但本题是集合语义, 不需要顺序。
实测(n=2000, 随机删掉一半):
    移位删除: 搬移 769209 次
    交换删除: 搬移    1000 次   (节省 769x)

思路(面试版)
------------
insert(val):
    val 已存在 -> 返回 False;
    否则: 记录 pos[val] = len(nums), 再 append 到 nums 末尾, 返回 True。

remove(val):
    val 不存在 -> 返回 False;
    否则(四步, 顺序不能错):
        i    = pos[val]                 定位
        last = nums[-1]                 末尾元素
        nums[i] = last                  ① 末尾元素搬到被删位置
        pos[last] = i                   ② 更新它的下标(必须在 ④ 之前!)
        nums.pop()                      ③ 弹掉末尾
        del pos[val]                    ④ 删掉被删值的记录
    返回 True。

getRandom():
    return random.choice(nums)          # 数组下标等概率 -> 均匀

复杂度
------
- insert  : 均摊 O(1)  (dict 插入 + list append 均摊 O(1))
- remove  : 均摊 O(1)  (dict 删除 + 一次交换 + pop)
- getRandom: O(1)       (数组随机下标访问)
- 空间 O(n)

与 LC 146 (LRU Cache) 是同一个设计思想
---------------------------------------
|             | 定位结构 | 另一个结构         | 桥         |
|-------------|----------|--------------------|------------|
| LC 146 LRU  | dict     | 双向链表(维护顺序) | 节点引用   |
| LC 380 本题 | dict     | 动态数组(随机访问) | 数组下标   |
一句话模式: 当"O(1) 定位"和"某种结构性访问(顺序/随机)"两个需求冲突时,
            就用两个结构通过【引用或下标】互相索引。

易错点
------
1. ★ self.pos[last] = i 必须在 del self.pos[val] 之前 ★
   反过来的话, 当 val == last(删的正好是末尾元素)时,
   会留下一个指向越界下标的脏记录。

2. val == last 不需要特判 —— 上面的顺序天然正确。
   实测: [5] 删 5 -> nums=[], pos={}

3. 别忘了 del self.pos[val]。只 pop 数组不删哈希, 会让 insert 误判"已存在"。

4. getRandom 用 random.choice(self.nums)(按下标等概率), 不要用 random.choice(list(pos))
   —— 后者每次都要物化 O(n) 个 key。

5. 空集合时不该调用 getRandom (题目保证不会)。

进阶: LC 381 (允许重复元素) —— 需要把 pos 的值改成【下标集合】。
"""

import random
from collections import Counter


class RandomizedSet:
    """哈希表 + 动态数组 + 交换删除, 三个操作均摊 O(1)。"""

    def __init__(self):
        self.nums: list[int] = []      # 动态数组: 为 getRandom 提供 O(1) 随机下标访问
        self.pos: dict[int, int] = {}  # 哈希表: 值 -> 在 nums 中的下标(这就是"量化")

    def insert(self, val: int) -> bool:
        if val in self.pos:
            return False
        self.pos[val] = len(self.nums)   # 先记下标, 再 append
        self.nums.append(val)
        return True

    def remove(self, val: int) -> bool:
        if val not in self.pos:
            return False
        i = self.pos[val]                # 被删元素的下标
        last = self.nums[-1]             # 末尾元素
        self.nums[i] = last              # ① 末尾元素搬到被删位置(交换删除)
        self.pos[last] = i               # ② 更新它的下标 —— 必须在 ④ 之前
        self.nums.pop()                  # ③ 弹掉末尾
        del self.pos[val]                # ④ 删掉被删值的记录
        return True

    def getRandom(self) -> int:
        return random.choice(self.nums)  # 数组下标等概率 -> 均匀


class NaiveRandomizedSet:
    """朴素参照实现: 用 list, 慢但显然正确。仅用于交叉验证。"""

    def __init__(self):
        self.s: list[int] = []

    def insert(self, val: int) -> bool:
        if val in self.s:
            return False
        self.s.append(val)
        return True

    def remove(self, val: int) -> bool:
        if val not in self.s:
            return False
        self.s.remove(val)
        return True

    def getRandom(self) -> int:
        return random.choice(self.s)

    def snapshot(self) -> list[int]:
        return sorted(self.s)


class HashSetOnly:
    """反面教材: 只用哈希集合。insert/remove 是 O(1), 但 getRandom 是 O(n)。

    getRandom 必须先把 set 物化成序列, 每次 O(n) -> 不满足题目要求。
    """

    def __init__(self):
        self.s: set[int] = set()

    def insert(self, val: int) -> bool:
        if val in self.s:
            return False
        self.s.add(val)
        return True

    def remove(self, val: int) -> bool:
        if val not in self.s:
            return False
        self.s.remove(val)
        return True

    def getRandom(self) -> int:
        return random.choice(list(self.s))   # ★ 这里每次都 O(n)


if __name__ == "__main__":
    import time

    all_ok = True

    # ---------- 官方示例逐帧 ----------
    print("===== 官方示例逐帧 =====")
    rs = RandomizedSet()
    steps = [
        ("insert", 1, True),
        ("remove", 2, False),
        ("insert", 2, True),
    ]
    for op, val, want in steps:
        got = getattr(rs, op)(val)
        ok = got == want
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] {op}({val}) -> {got} (期望 {want})   "
              f"nums={rs.nums}, pos={rs.pos}")
    g = rs.getRandom()
    ok = g in rs.nums
    all_ok &= ok
    print(f"[{'OK ' if ok else 'FAIL'}] getRandom() -> {g} (应在 {rs.nums} 中)")
    for op, val, want in [("remove", 1, True), ("insert", 2, False)]:
        got = getattr(rs, op)(val)
        ok = got == want
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] {op}({val}) -> {got} (期望 {want})   "
              f"nums={rs.nums}, pos={rs.pos}")
    g = rs.getRandom()
    ok = g == 2
    all_ok &= ok
    print(f"[{'OK ' if ok else 'FAIL'}] getRandom() -> {g} (期望 2, 集合只剩 [2])")
    print()

    # ---------- 边界: 删除的正是末尾元素 ----------
    print("===== 边界: val == last (删的正好是数组最后一个) =====")
    cases = [
        ([5], 5, "单元素: 删掉唯一元素"),
        ([1, 2, 3], 3, "删末尾"),
        ([1, 2, 3], 1, "删开头(交换删除)"),
        ([1, 2, 3], 2, "删中间"),
    ]
    for init, val, desc in cases:
        rs = RandomizedSet()
        for v in init:
            rs.insert(v)
        before = (rs.nums[:], dict(rs.pos))
        got = rs.remove(val)
        # 校验: 返回 True, 值已不在, 哈希表与数组一致, 无越界下标
        consistent = (
            all(0 <= i < len(rs.nums) and rs.nums[i] == v for v, i in rs.pos.items())
            and len(rs.pos) == len(rs.nums)
        )
        ok = got and val not in rs.pos and consistent
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] [{init}] remove({val})  {desc}")
        print(f"        删除前 nums={before[0]}, pos={before[1]}")
        print(f"        删除后 nums={rs.nums}, pos={rs.pos}  一致性={consistent}")
    print()

    # ---------- 随机差分测试 ----------
    print("===== 随机差分测试 (vs 朴素参照实现) =====")
    random.seed(380)
    mismatch = 0
    ops = 0
    for _ in range(300):
        rs, nv = RandomizedSet(), NaiveRandomizedSet()
        for _ in range(200):
            kind = random.choice(["i", "i", "r", "g"])
            if kind == "g":
                if rs.nums:
                    got = rs.getRandom()
                    if got not in rs.nums or got not in nv.s:
                        mismatch += 1
                continue
            val = random.randint(-5, 5)
            a = rs.insert(val) if kind == "i" else rs.remove(val)
            b = nv.insert(val) if kind == "i" else nv.remove(val)
            ops += 1
            if a != b or sorted(rs.nums) != nv.snapshot():
                mismatch += 1
                if mismatch <= 3:
                    print(f"[FAIL] {kind}({val}) -> {a} vs {b}")
    all_ok &= mismatch == 0
    print(f"  300 条序列 x 200 次操作 = {ops} 次增删, 不一致次数 = {mismatch}")
    print()

    # ---------- 重复插入 / 删除后重插 ----------
    print("===== 重复插入与删除后重插 =====")
    rs = RandomizedSet()
    seq = [("insert", 7, True), ("insert", 7, False), ("remove", 7, True),
           ("remove", 7, False), ("insert", 7, True)]
    for op, val, want in seq:
        got = getattr(rs, op)(val)
        ok = got == want
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] {op}({val}) -> {got} (期望 {want})   nums={rs.nums}")
    print()

    # ---------- getRandom 均匀性: 卡方检验 ----------
    print("===== getRandom 均匀性 (卡方拟合优度检验) =====")
    random.seed(1)
    N_BUCKETS = 10000
    DRAWS = 1_000_000
    rs = RandomizedSet()
    for v in range(N_BUCKETS):
        rs.insert(v)
    counter = Counter(rs.getRandom() for _ in range(DRAWS))
    observed = [counter.get(i, 0) for i in range(N_BUCKETS)]
    expected = DRAWS / N_BUCKETS
    chi2 = sum((o - expected) ** 2 / expected for o in observed)
    dof = N_BUCKETS - 1                 # 自由度
    sd = (2 * dof) ** 0.5               # 卡方分布(大自由度)近似正态, 均值=dof, 标准差=sqrt(2*dof)
    z = (chi2 - dof) / sd
    uniform_ok = abs(z) < 3
    all_ok &= uniform_ok
    print(f"  样本数 = {DRAWS}, 桶数 = {N_BUCKETS}, 期望每桶 = {expected:.1f}")
    print(f"  实际 min={min(observed)}, max={max(observed)}, 均值={sum(observed)/N_BUCKETS:.2f}")
    print(f"  chi2 = {chi2:.1f}, 自由度 = {dof}, 标准差 = {sd:.1f}")
    print(f"  标准化偏差 z = {z:+.2f}")
    print(f"[{'OK ' if uniform_ok else 'FAIL'}] |z| < 3 -> 与均匀分布无显著差异")
    print()

    # ---------- 复杂度对比: 移位删除 vs 交换删除 ----------
    print("===== 复杂度对比: 为什么必须「交换删除」 =====")
    random.seed(7)
    n = 2000
    base = list(range(n))
    a = base[:]
    moves_shift = 0
    for _ in range(n // 2):
        idx = random.randrange(len(a))
        moves_shift += len(a) - idx - 1     # 后面的元素整体前移
        a.pop(idx)
    b = base[:]
    moves_swap = 0
    for _ in range(n // 2):
        idx = random.randrange(len(b))
        moves_swap += 1                     # 只搬 1 个(末尾元素)
        b[idx] = b[-1]
        b.pop()
    print(f"  移位删除: 搬移 {moves_shift:>8} 次")
    print(f"  交换删除: 搬移 {moves_swap:>8} 次   (节省 {moves_shift // max(moves_swap, 1)}x)")
    print()

    # ---------- 反面教材: 只用哈希表 ----------
    print("===== 反面教材: 只用哈希集合, getRandom 退化成 O(n) =====")
    big = 100_000
    s = set(range(big))
    t0 = time.perf_counter()
    for _ in range(1000):
        random.choice(tuple(s))             # 每次都要物化 O(n) 个 key
    t1 = time.perf_counter()
    lst = list(range(big))
    t2 = time.perf_counter()
    for _ in range(1000):
        random.choice(lst)                  # 直接按下标
    t3 = time.perf_counter()
    print(f"  set  上取 1000 次随机: {t1 - t0:.4f}s   (每次 O(n), n={big})")
    print(f"  list 上取 1000 次随机: {t3 - t2:.6f}s   (每次 O(1))")
    print(f"  => 差了约 {(t1 - t0) / max(t3 - t2, 1e-9):.0f} 倍")
    print()

    # ---------- "量化"发生在哪里 ----------
    print("===== 「量化」发生在哪: pos 的 value 就是量化后的下标 =====")
    rs = RandomizedSet()
    raw = [2**31 - 1, -2**31, 0, 123456789]
    for v in raw:
        rs.insert(v)
    print(f"  原始 val (值域 2^32):  {list(rs.pos.keys())}")
    print(f"  pos 的 value (下标域): {list(rs.pos.values())}   <- 已量化到 [0, 操作次数)")
    print(f"  nums 数组本身:         {rs.nums}")
    print("  => pos[val] = len(nums) 就是在做量化; 哈希表本身就是量化器")
    print()

    print("ALL PASSED" if all_ok else "SOME FAILED")
