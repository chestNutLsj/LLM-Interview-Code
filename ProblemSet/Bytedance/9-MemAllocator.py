"""
题号: 第 9 题 (真实面试题, 开放式设计题)
来源: 面试原题; 题面原文只有一句话

题目原话
--------
"完成 MemAllocator 的类设计和 allocate、free 两个函数的设计。"

说明
----
这是一句话的开放式设计题。面试官故意不给细节, 考点不在背模板, 而在:
  1. 需求澄清: 题面缺失的信息, 主动提问或主动假设并明确声明;
  2. 接口契约: 先定签名 / 返回值 / 错误语义, 再谈实现;
  3. 数据结构: 如何表示"已分配/空闲"的内存, 如何找块、切分、回收合并;
  4. 边界与异常: 内存满、size 为 0、相邻块合并、重复释放、非法句柄;
  5. 复杂度与优化: 先正确后高效 (first-fit O(n) -> 分离链表/位图/固定池);
  6. 测试设计: 用什么用例证明它是对的 (面试里主动说测试用例很加分)。

实现语言: Python + C++ 各写一遍 (两个文件)

辅导进度 (逐步填写, 不跳步)
---------------------------
[第 1 步] 需求澄清 (题面没说但必须定的问题)      -> 已完成 (见下方决策记录)
[第 2 步] 接口契约 (签名/返回值/错误语义)        -> 已完成 (C++ nullptr / Python None)
[第 3 步] 选数据结构 (怎么表示已分配/空闲)        -> 已完成 (见下方第 3 步产出)
[第 4 步] allocate 流程 (找块 + 切分)            -> 进行中
[第 5 步] free 流程 (归还 + 相邻合并)            -> 待办
[第 6 步] 边界与异常                             -> 待办
[第 7 步] 复杂度与优化路线                       -> 待办
[第 8 步] 测试用例设计                           -> 待办

第 1 步产出: 需求决策记录 (来自面试原题补充 + 约定假设)
-------------------------------------------------------
D1. 内存来源: 类初始化时传入 int 容量, 用它模拟整个内存池 (不真的向系统申请
    大块内存; 语言层面可用一块连续缓冲来承载)。
D2. 分配粒度: int size (任意字节数, 变长分配)。
D3. allocate 成功返回: 指向"已分配块起始"的指针; 指针的具体含义由我们约定
    (C++ 真实指针 / Python 用偏移量或下标模拟)。
D4. free 入参: 该指针 / 偏移。
D5. 第一版只做基本功能 (能分配、能释放、能复用)。
D6. 以下明确列为后续优化目标, 第一版不实现:
    - 失败与非法输入的边界处理
    - 内存对齐 (alignment)
    - 复杂度优化 (first-fit O(n) -> 更优结构)
    - 相邻空闲块合并 (防碎片)
    - 线程安全 / 其他工程化要求

第 2 步产出: 接口契约 (基本版)
------------------------------
C1. 内存模型: base + offset。类内部持有一块容量 capacity 的连续缓冲作为内存池
    (C++ 用 std::vector<char>, Python 用 bytearray); allocate 成功返回块起始
    的地址/偏移。
C2. 失败返回: C++ 返回 nullptr; Python 待定 (None vs -1, 讨论中)。
C3. 非法输入态度: size <= 0 或 size > capacity 视为"分配失败"返回空值;
    free 假设传入合法且未释放的句柄 (assert + 注释声明假设),
    防御性检查 (重复 free / 野句柄 / 越界) 留到第 6 步。
C4. 观测接口: 提供 dump(), 打印内存池当前的空闲块/已分配块布局, 便于自测。
C5. C++ 承载: std::vector<char>(capacity) 作为内存池, RAII 免手写析构。
C6. 文件与构建: 与 Huawei 目录一致的同目录双语言组织
      9-MemAllocator.py + 9-MemAllocator.cpp + CMakeLists.txt,
      编译产物输出到本题目录下的 build/ (cmake -B build && cmake --build build)。
C7. 明确不做 (第 1 版): 对齐、空闲块合并、复杂度优化、线程安全。

第 3 步产出: 数据结构 (只记"已分配"清单)
----------------------------------------
S1. 核心结构: 一个按 offset 升序的"已分配块清单" allocated = [(offset, size), ...]。
    空闲空间不显式记录, 它是清单的补集 —— 于是相邻空闲块天然合并,
    本设计下"空闲块合并"不需要任何额外代码 (这是本方案最大的优点)。
S2. 有序性是前提而非优化: 只有按 offset 有序, 才能用一趟扫描得到每个空隙
    [prev_end, cur.offset); 无序清单根本算不出空隙。
    不重叠条件 (统一用 offset 表达): offset_i + size_i <= offset_{i+1}。
S3. 空隙集合 = 头部 [0, first.offset) + 每两块之间 + 尾部 [last_end, capacity)。
S4. free 的查找可以用二分: free 拿到的就是块起始 offset, 在有序清单上
    二分 (Python bisect / C++ lower_bound) 定位, O(log k);
    但删除元素本身的代价取决于容器: list/vector O(k), map O(log k)。
S5. 复杂度 (第一版, 关键: allocate 不是 O(log k)!):
      allocate: 必须按 offset 顺序逐个考察空隙 (空隙大小关于 offset 无序,
                无法二分), 最坏扫完 k 个空隙 -> O(k); 再加上插入保持有序
                (list/vector O(k)) => O(k)。
      free:     二分查找 O(log k) + 删除 (list/vector O(k), map O(log k))。
      空间:     O(k), k = 当前已分配块数。
    -> 想同时把"找空隙"也降到 O(log k), 需要按"空隙大小"建立索引
       (如 size -> offsets 的分桶空闲链表 / 平衡树), 属于第 7 步优化。
S6. 为什么 free 的删除是 O(k): 内存池连续 != 账本操作免费。已分配清单是
    独立于内存池的第二个数据结构, 在 list/vector 中间删除要搬移后续元素
    (只有删尾部才 O(1)), 这就是 O(k) 的来源。
S7. 各账本设计的成本对照 (第 7 步优化时再选, 第 1 版用有序清单):
      有序清单(当前)  : allocate O(k) 扫空隙 | free O(k) (二分 O(log k)+删 O(k)) | 空间 O(k)
      C++ std::map    : allocate O(k) 扫空隙 | free O(log k)                     | 空间 O(k)
      位图 bitmap     : allocate O(capacity) | free O(size) 逐单元清标志          | 空间 O(capacity/8)
      边界标记 tags   : allocate O(块数)     | free O(1) (+O(1) 合并相邻)         | 每块一个头部
    原则: 成本只会搬家, 设计就是决定把成本放在哪个操作上。
    (Python stdlib 无平衡树, 故第 1 版两语言统一用有序清单, 保持契约同构。)

待修问题 (第 3->4 步 code review 记录, 由练习者自行修正)
--------------------------------------------------------
R1. allocate / free 目前是空函数体 -> 文件有 SyntaxError, 先用 pass 占位或写完。
R2. lower_bound 定义在类里却只有 (a, target) 两个形参: 通过 self.lower_bound(x, y)
    调用会隐式多传一个 self -> TypeError。三选一: @staticmethod / 加 self 形参 /
    挪到模块级当普通函数。
R3. _find_index 每次 [block[0] for block in self.allocated] 重建 offsets 列表:
    O(k) 时间 + O(k) 空间, 二分的 O(log k) 收益被抵消。改为维护平行 offsets
    列表同步增删, 或让二分直接比较 allocated[mid][0], 或用 bisect 的 key=。
R4. lower_bound 返回的是"插入点", 不是命中下标也不是 None; free 里必须补
    "精确命中检查": i < k and allocated[i][0] == ptr, 否则会删错块/越界。
    返回标注 int | None 与实际语义不符。
R5. 缩进用 2 空格, 与本仓库其他文件 (4 空格) 不一致, 统一一下。
R6. 修 R1/R2/R5 时新引入: _lower_bound 形参名是 a, 函数体却写 blocks[mid][0]
    -> NameError; 且 _find_index 仍传"重建的 int 列表", 与 blocks[mid][0] 语义打架。
    正解: 形参统一叫 blocks, _find_index 直接传 self.allocated (顺带修掉 R3)。

S8. 空隙 -> 新块地址 -> 清单插入下标 的对应 (allocate 的核心映射, 别混淆两个坐标系):
      空隙类型            地址区间                 新块 offset     插入下标
      头部空隙            [0, b0.offset)           0               0
      第 i 块之前的空隙   [b(i-1).end, bi.offset)  b(i-1).end      i
      尾部空隙            [b(k-1).end, capacity)   b(k-1).end      k = len(allocated)
    统一规律: 插入下标 = "空隙后面那个块"的下标; 尾部后面没有块 -> len。
    三种情况共用同一个 insert(i, ...) (insert(len, x) 等价 append), 无需特判。
    坐标区别: 新块起点永远是"前一个块的结尾", 不加 1; 不重叠条件为
    prev_end + size <= next_block.offset。
    重要: 尾部空隙必须处理 —— 空池时清单为空, 整个池就是唯一的首/尾空隙,
    漏掉它连第一次 allocate 都会直接失败。

第 4 步评审记录 (allocate 流程: 待补 / 待改)
--------------------------------------------
A1. 契约违反: 失败要 return None (Python) / nullptr (C++), 不是 raise error。
    OOM 在本设计里是预期内的正常控制流; 抛异常还会让两语言契约不对称
    (除非 C++ 侧也改成抛 std::bad_alloc, 那就得同步改契约)。
A2. 边界: size <= 0 或 size > capacity 按 C3 直接返回 None。
A3. 新增记录的 size 是"请求的 size", 不是"空隙大小": 新块 = (prev_end, size),
    只占空隙的前 size 字节; 剩余部分因清单只记已分配块而天然成为新空隙,
    无需额外记录。若记成整段空隙 -> 与下一块重叠 (数据损坏)。
A4. 空隙长度按半开区间算: gap = offset_i - prev_end (不是 +1);
    判定 gap >= size; prev_end 初值 0 (覆盖头部空隙);
    每看完一个块更新 prev_end = offset_i + size_i;
    循环结束后还要检查尾部空隙 capacity - prev_end。
A5. 插入下标: 用第 i 块之前的空隙 -> insert 到下标 i; 尾部 -> len(allocated);
    enumerate 扫描时顺手可得, 不必再二分。
A6. 成功时返回新块起始 offset (即分配前的 prev_end)。

S9. free 为什么不需要"合并相邻空闲块": 空闲空间从未被存储为对象, 它是已分配
    清单的补集, 每次 allocate 现算; 两块相邻空闲区在本设计下天然是同一个空隙。
    合并工作被设计掉了, 代价转移到 allocate 每轮 O(k) 重算空隙 (成本搬家)。
    另一事实: 从有序清单中删除元素不破坏 offset 升序, 故 free 后
    allocate 的空隙扫描与 free 的二分查找都继续成立。
    free = 命中检查(二分 + 判等) + 从清单移除; 基本版假设 ptr 合法未释放 (C3)。

"""


class MemAllocator:
    def __init__(self, capacity):
        self.capacity = capacity
        self.allocated = []  # 已分配块清单, 按 offset 升序排列 [(offset, size), ...]

    def allocate(self, size):
        assert size > 0, "size must be positive"
        if size > self.capacity:
            return None  # 分配失败, 内存不足
        prev_end = 0
        for i, (offset, block_size) in enumerate(self.allocated):
            gap = offset - prev_end
            if gap >= size:
                self.allocated.insert(i, (prev_end, size))
                return prev_end
            prev_end = offset + block_size

        # 检查尾部空隙
        if self.capacity - prev_end >= size:
            self.allocated.append((prev_end, size))
            return prev_end
        return None  # 分配失败, 内存不足

    def free(self, ptr):
        """释放已分配块, 假设 ptr 是合法且未释放的句柄"""
        index = self._find_index(ptr)
        assert index is not None, "ptr must be a valid allocated block"
        del self.allocated[index]

    @staticmethod
    def _lower_bound(blocks, target):
        lo, hi = 0, len(blocks)
        while lo < hi:
            mid = (lo + hi) // 2
            if blocks[mid][0] < target:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _find_index(self, offset) -> int | None:
        """返回offset所在块在清单中的下标；未命中返回None"""
        i = self._lower_bound(self.allocated, offset)
        if i < len(self.allocated) and self.allocated[i][0] == offset:
            return i
        return None
