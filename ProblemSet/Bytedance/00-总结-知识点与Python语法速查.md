# 字节秋招刷题总结（第 1~11 题）+ Python 语法速查

> 生成时间: 2026 秋招备赛 · 目录 `ProblemSet/Bytedance/`
> 每题一个文件（`序号-题名.py`），文件内自带 `__main__` 测试，可以直接 `.venv/bin/python 文件` 跑。
> 最近一次回归: 除第 9 题（设计题，进行中）外全部 `ALL PASSED`。

---

## 一、题目总览

| # | 题目 | 核心套路 | 复杂度 | 关键易错点 |
|---|---|---|---|---|
| 1 | 无重复字符的最长子串 (LC 3) | 滑动窗口 + set | O(n) / O(字符集) | 收缩时要**同时删除 `s[l]`**；重复字符可能在窗口**中部**，必须 `while` 而非 `if`；每轮结束统一更新答案 |
| 2 | 三数之和 (LC 15) | 排序 + 固定一数 + 双指针 | O(n²) / O(1) | **三处去重**（外层固定值、内层 l、内层 r）；剪枝 `nums[i] > 0` 就 break，但 i 指向 **0 时要继续处理**（`[0,0,0]`） |
| 3 | 数组中重复的数据 (LC 442) | 原地**负号标记** | O(n) / O(1) | 值域 [1,n] ↔ 槽位 `v-1`；读值用 `abs()`；标记记在"值的专属槽位"而不是来源格；相邻空闲/重复天然合并 |
| 4 | LRU 缓存 (LC 146) | dict(key→节点) + 双向链表 + 哨兵 | O(1) / O(cap) | dict 存**节点引用**（否则移动变 O(n)）；节点要同时存 key（淘汰时删 dict）；`put` 已存在的 key **不触发淘汰**；哨兵消灭边界分支 |
| 5 | 绝对值表达式的最大值 (LC 1131) | 8 种符号模式 + `max f − min f` | O(8n) / O(1) | `|x−y| = max{s(x−y)}`；三处 max 可合并成联合 max（变量分离）；i、j **无次序约束**才可用 `max−min`；3 维曼哈顿距离 = 2³ 模式 |
| 6 | 反转链表 (LC 206) | 三指针迭代 / 递归 | O(n) / O(1) 或 O(n) 栈 | 改 `next` 前先存 `tmp`；返回 `prev`（新头）；递归版 `head.next.next = head; head.next = None`，返回递归结果 |
| 7 | 合并 K 个升序链表 (LC 23) | 分治（递归 merge2）/ 小顶堆 | O(N log k) / O(log k) 栈或 O(k) 堆 | 堆元素用 `(val, 编号, 节点)` 打破平局（节点不可比）；k=0 / 空链边界；merge2 原地改 next，两个方案不能共用同一批节点 |
| 8 | 最长回文子串 (LC 5) | **中心扩展** | O(n²) / O(1) | 中心有 **2n−1** 个（n 个单字符 + n−1 个双字符间隙）；`cur_len = r − l − 1`（退出时左右各多走一步）；回文**没有**滑动窗口的跨窗口单调性 |
| 9 | MemAllocator（面试设计题） | 只记**已分配清单**，空闲 = 补集 | alloc O(k) / free O(k) | 先定契约（失败返回 `None`/`nullptr`）；`size ≤ 0` 是误用、`size > cap` 是正常失败；**尾部空隙不能漏**（空池唯一区域）；插入下标 = 空隙后面那个块的下标 |
| 10 | 二叉树最近公共祖先 (LC 236) | 后序递归"上报" | O(n) / O(h) | 返回值**双语义**（找到的目标 or 已定 LCA）；基例 `root is p or root is q` 短路；左右都非空 → node；只有一侧非空 → 原样上报 |
| 11 | 合并两个有序数组 (LC 88) | 三指针**从后往前** | O(m+n) / O(1) | 循环条件必须是 `while j >= 0`（写成 `i>=0 and j>=0` 会漏搬 nums2 的剩余）；不变式 `k = i+j+1 ≥ i+1 > i` 保证不覆盖；比较用严格 `>` 保持稳定 |

---

## 二、套路归类（11 题 → 8 类，覆盖字节高频骨架）

1. **滑动窗口**：1（窗口内合法，遇冲突收缩左端）。判据：窗口性质有"跨窗口单调性"。
2. **排序 + 双指针**：2（固定一数降维成 2Sum）、11（两个有序数组归并，从后往前写）。
3. **原地标记 / 索引当哈希**：3（值域 ↔ 下标，正负号是免费标记位）。
4. **哈希 + 双向链表**：4（dict 负责 O(1) 定位，链表负责顺序，"节点引用"是桥）。
5. **数学恒等变形 / 符号枚举**：5（`|·| = max{s·(·)}` → 2^d 种模式 → `max − min`）。
6. **链表指针操作**：6（就地反转）、7（归并）、4（O(1) 摘除/头插）。核心：**改 next 前先存后继**。
7. **分治 / 堆**：7（两两归并 O(N log k)；小顶堆 O(N log k)）。
8. **二叉树递归**：10（上报型）、6（回溯接合型）、7（下探决策型）。
9. **设计题方法**：9（需求澄清 → 契约 → 数据结构 → 边界 → 复杂度 → 测试）。

**贯穿全部题目的四个思想**：
- **降维**：O(n³) → 排序+双指针 O(n²)（2）；k 路归并 → 两两归并（7）。
- **解耦**：`max_{i,j}(f(i)−f(j)) = max f − min f`（5）；i、j 独立才能这么拆。
- **成本搬家**：没有免费的 O(1)，设计 = 决定把成本放在哪个操作（9 的账本对照表）。
- **把信息编码进已有空间**：正负号（3）、数组尾部空位（11）、节点 next（6/7）。

---

## 三、递归三种姿势（面试写递归的"模板库"）

| 姿势 | 代表题 | 什么时候用 |
|---|---|---|
| **下探时决策** | merge2 (7) | 每层先选一个元素/分支，再把"剩下的"交给子调用 |
| **回溯时接合** | 反转链表 (6) | 先一路下探到末尾，回来时改指针/拼接 |
| **回溯时上报判断** | LCA (10) | 需要"左右子树的结果"才能决定本层返回什么 |

**通用五步法**（写不出递归时按这个念）：
1. **定义返回值语义**（一句话说清"非空/返回值表示什么"）；
2. **写基例**（最小问题直接答，别推演过程）；
3. **信任子调用**（不展开子问题的内部过程）；
4. **当前层只做"合并"这一步**；
5. **检查返回值语义在所有分支是否一致**（LCA 的"双语义"就是这一条的典型）。

**Python 递归注意事项**：
- 默认递归深度约 **1000**，n ≥ 10³ 的链式递归要 `sys.setrecursionlimit(...)` 或改迭代；
- Python **不做尾调用优化**，尾递归照样吃栈；
- 递归深度 = 树高 / 链表长度，报 `RecursionError` 时先想到它。

---

## 四、复杂度心算与判题经验

| 操作数量级 | Python 判题命运 |
|---|---|
| ≤ 10⁷ | 基本稳过 |
| ~10⁸ | 边缘，常数好才过 |
| ≥ 10⁹ | 必超时，换思路 |

- **算法**：把 n 代进复杂度公式算操作数，再对照上表（例：n=4×10⁴ 的 O(n²) = 1.6×10⁹ → 必死）。
- **常见目标复杂度**：O(n) 滑动窗口/原地标记；O(n log n) 排序/堆；O(n²) 双指针/中心扩展/DP；O(N log k) 多路归并。
- **空间**：递归栈 O(h)、原地 O(1)、堆 O(k)、DP/位置表 O(n)。
- **面试话术**：先说暴力 → 说瓶颈 → 说优化 → 给最终复杂度。**成本搬家**的表述（"这里 O(log k) 的代价挪到了那里"）很加分。

---

## 五、Python 语法速查（目标：面试手写"一次就能编译通过"）

### 5.1 会直接**编译不过**的坑（写完先自检这 8 条）

1. **函数体不能为空**：没有实现时写 `pass` / `...` / `raise NotImplementedError`；
2. **冒号漏写**：`def f(x)`、`if x`、`for i in a`、`while x`、`else` 后面都要 `:`；
3. **缩进**：统一 4 空格，**不要 Tab 与空格混用**（手写时最容易）；
4. **中文全角标点**：`，` `；` `：` `（` `）` `"` `"` 会让 Python 报 SyntaxError——中文输入法下写代码的**头号杀手**；
5. **括号/引号不配对**：多行表达式用括号续行，别用反斜杠；
6. **同名函数/重复定义**：后定义的会覆盖前面（本仓库第 3、5 题踩过：旧的 `...` 空实现把新实现盖掉，测试全 FAIL）；
7. **类型标注版本**：`list[int]` 需 3.9+，`X | None` 需 **3.10+**；面试环境可能是 3.8 → 用 `Optional[X]`（`from typing import Optional`）或干脆不写标注；
8. **形参/实参数量不匹配**：类里普通方法第一个参数永远是 `self`（想当工具函数就加 `@staticmethod`）。

### 5.2 会**运行时报错**的坑（与报错信息对照记）

| 现象 | 原因 | 修法 |
|---|---|---|
| `TypeError: 'NoneType' object is not iterable` | **函数忘了 `return`** | 检查每条分支都有 return（第 3、5 题踩过） |
| `UnboundLocalError` | 闭包内给外层变量赋值但没声明 | 加 `nonlocal x`（只读不用声明；改对象内容如 `lst.append` 也不用） |
| `IndexError` | 下标越界 / 空列表取 `[0]` | 先判空；`i+1 < n` |
| `KeyError` | `d[k]` 取不存在的键 | 用 `d.get(k, default)` 或 `if k in d` |
| `TypeError: 'int' object is not subscriptable` | 把 int 列表当元组列表用（第 9 题踩过） | 统一数据结构语义 |
| `AttributeError: 'NoneType' object has no attribute 'next'` | 链表走到 None 还取 next | `while cur is not None` + 提前判空 |
| 结果"少了一半"/诡异 | 循环条件写错/提前退出 | 想清楚"还剩什么工作"（第 11 题的 `while j >= 0`） |
| 结果重复/共享状态 | 可变默认参数 `def f(a=[])` | 默认值用 `None`，函数内 `if a is None: a = []` |
| 死循环 | `while` 里的变量忘了自增/自减 | 检查每个循环体的指针推进 |

### 5.3 常用语法/标准库速查（写题时最常查的）

```python
# 列表
a.append(x); a.insert(i, x); a.pop(); a.pop(i); del a[i]
a.sort(); sorted(a); a.reverse(); a[::-1]
a[i:j] 切片; a[:] 浅拷贝
# 字符串 (不可变)
s[i:j]; s[::-1]; s.split(","); ",".join(parts); ord(ch); chr(n)
# 字典
d.get(k, 0); d[k] = v; k in d; del d[k]; d.pop(k, None)
for k, v in d.items(): ...
d.setdefault(k, []).append(v)      # 分组常用
# 集合
s.add(x); s.discard(x); s.remove(x)   # discard 不抛异常, remove 会
# 堆 (最小堆; 最大堆用 -x)
import heapq
heapq.heappush(h, item); heapq.heappop(h); heapq.heapify(a)
# 二分
from bisect import bisect_left, bisect_right
bisect_left(a, x); bisect_left(a, x, key=lambda e: e[0])   # key 需 3.10+
# 排序键
sorted(a, key=lambda x: (x[1], -x[0]), reverse=True)
# 其他高频
float("inf"); -float("inf"); divmod(a, b); enumerate(a, start=0)
a, b = b, a                        # 交换
x if cond else y                   # 三元
any(...); all(...)
from collections import Counter, defaultdict, deque, OrderedDict
```

### 5.4 链表 / 二叉树模板（背下来，面试直接写）

```python
class ListNode:
    def __init__(self, val=0, next=None):
        self.val, self.next = val, next

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right

# 哨兵 (dummy) 模板: 收集结果/删除头节点时必备
dummy = tail = ListNode()
...
return dummy.next
```

### 5.5 面试手写 checklist（每道题落笔前后过一遍）

1. **先写签名** + 一行注释写清"输入/输出/是否原地" + 一行写复杂度目标；
2. **先处理边界**：空、单元素、m=0/n=0、p==q 之类；
3. **命名固定**：`i/j/k`、`l/r`（左右指针）、`prev/cur/nxt`（链表）、`left/right`（树/子区间）；
4. **写完自检**：所有分支都有 return？循环变量有推进？有没有覆盖未读数据？下标会不会越界？
5. **主动报复杂度**，并说一句"如果想更快可以……"（体现 trade-off 意识）；
6. **用题目样例手推一遍**（比盯代码快）；能跑就 `.venv/bin/python 文件` 自测。

---

## 六、本目录文件索引与待办

| 文件 | 状态 |
|---|---|
| `1-LongestSubstringWithoutRepeating.py` | 完成（set 版滑动窗口） |
| `2-3Sum.py` | 完成（含三处去重注释） |
| `3-FindAllDuplicatesInArray.py` | 完成（负号标记） |
| `4-LRUCache.py` | 完成（手写双向链表 + 哨兵） |
| `5-MaximumOfAbsoluteValueExpression.py` | 完成（8 模式 + 暴力交叉验证） |
| `6-ReverseLinkedList.py` | 完成（迭代 + 递归双实现） |
| `7-MergeKSortedLists.py` | 完成（分治 + 堆 + 递归 merge2 可视化 demo） |
| `8-LongestPalindromicSubstring.py` | 完成（中心扩展） |
| `9-MemAllocator.py` | **进行中**：Python `allocate`/`free` 可用；缺测试、C++ 版、`CMakeLists.txt`（产物放本目录 `build/`） |
| `10-LowestCommonAncestorOfBinaryTree.py` | 完成（递归 + 先序/后序性质归档） |
| `11-MergeSortedArray.py` | 完成（三指针从后往前；可补 `merge_by_sort` 对照） |

**刷题约定**：先建题面文件（题目描述 + 约束 + 骨架 + 测试）→ 自己讲思路 → 双方评审修正 → 落笔代码 → 跑测试 → 把设计与踩坑记录写进文件档案。
