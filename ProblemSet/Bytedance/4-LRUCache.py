"""
题号: LeetCode 146. LRU 缓存 (LRU Cache)
链接: https://leetcode.cn/problems/lru-cache/description/
难度: 中等 | 来源: Bytedance 秋招练习 (字节超高频手写题)

题目描述
--------
请你设计并实现一个满足 LRU (最近最少使用) 缓存约束的数据结构。
实现 LRUCache 类:
- LRUCache(int capacity): 以正整数作为容量 capacity 初始化 LRU 缓存
- int get(int key): 如果关键字 key 存在于缓存中, 则返回关键字的值, 否则返回 -1
- void put(int key, int value): 如果关键字 key 已经存在, 则变更其数据值 value;
  如果不存在, 则向缓存中插入该组 key-value。
  如果插入操作导致关键字数量超过 capacity, 则逐出最久未使用的关键字。

函数 get 和 put 必须以 O(1) 的平均时间复杂度运行。

示例
----
输入:
["LRUCache", "put", "put", "get", "put", "get", "put", "get", "get", "get"]
[[2], [1, 1], [2, 2], [1], [3, 3], [2], [4, 4], [1], [3], [4]]
输出:
[null, null, null, 1, null, -1, null, -1, 3, 4]

解释:
LRUCache lRUCache = new LRUCache(2);
lRUCache.put(1, 1);  // 缓存是 {1=1}
lRUCache.put(2, 2);  // 缓存是 {1=1, 2=2}
lRUCache.get(1);     // 返回 1, 1 变为最近使用
lRUCache.put(3, 3);  // 该操作会使得关键字 2 作废, 缓存是 {1=1, 3=3}
lRUCache.get(2);     // 返回 -1 (未找到)
lRUCache.put(4, 4);  // 该操作会使得关键字 1 作废, 缓存是 {4=4, 3=3}
lRUCache.get(1);     // 返回 -1 (未找到)
lRUCache.get(3);     // 返回 3
lRUCache.get(4);     // 返回 4

约束
----
- 1 <= capacity <= 3000
- 0 <= key <= 10000
- 0 <= value <= 10^5
- 最多调用 2 * 10^5 次 get 和 put

备注
----
- get/put 都要求 O(1) 平均复杂度 -> 需要"哈希表定位 + 有序结构维护访问顺序"的组合。
- Python 自带 collections.OrderedDict 可偷懒, 但面试(尤其字节)通常要求手写
  哈希表 + 双向链表, 因为需要证明你理解"为什么单链表不够、数组为什么不行"。

本文件实现: 手写双向链表 + dict(key -> 链表节点引用), get/put 均 O(1)

思路(面试版)
------------
- 双向链表维护"使用顺序": 头部(最近使用) -> 尾部(最久未使用)。
- dict 的 value 不存值, 而是存链表节点的引用; 节点里同时存 (key, value)。
  -> get 命中时 O(1) 拿到节点, 摘除 + 移到头部全部 O(1), 不再需要遍历链表。
- 淘汰: 超过 capacity 时删 tail 前驱(真正的最久未使用), 用 node.key 删掉 dict 项。
- head/tail 用哨兵节点(不属于缓存), 消灭"空表/单节点"的指针边界分支。
- 注意: put 已存在的 key 只是更新 value + 刷新顺序, 不触发淘汰;
  移动节点时 dict 无需改动 (key -> 同一个节点对象)。
- 复杂度: get / put 均摊 O(1) 时间, O(capacity) 空间。
"""


class _Node:
    """双向链表节点: 同时存 key(淘汰时用来删 dict) 和 value。"""

    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: int = 0, value: int = 0):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache: dict[int, _Node] = {}  # key -> 链表节点引用 (唯一的"桥")
        # 哨兵节点: head.next 是最近使用, tail.prev 是最久未使用
        self.head = _Node()
        self.tail = _Node()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: _Node) -> None:
        """把节点从链表中摘除 (O(1), 双向链表所以不需要找前驱)。"""
        node.prev.next = node.next
        node.next.prev = node.prev

    def _add_to_head(self, node: _Node) -> None:
        """把节点插入头部, 标记为最近使用 (O(1))。"""
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node

    def _refresh(self, node: _Node) -> None:
        """节点已存在时: 摘除再头插 = 刷新为最近使用。"""
        self._remove(node)
        self._add_to_head(node)

    def get(self, key: int) -> int:
        node = self.cache.get(key)  # O(1) 直接定位到节点
        if node is None:
            return -1
        self._refresh(node)  # 命中即刷新为最近使用
        return node.value

    def put(self, key: int, value: int) -> None:
        node = self.cache.get(key)
        if node is not None:
            node.value = value  # 已存在: 只更新值 + 刷新顺序, 不触发淘汰
            self._refresh(node)
            return
        node = _Node(key, value)
        self.cache[key] = node  # 先写 dict
        self._add_to_head(node)
        if len(self.cache) > self.capacity:  # 超出容量: 淘汰最久未使用(尾哨兵前驱)
            victim = self.tail.prev
            self._remove(victim)
            del self.cache[victim.key]  # 节点存 key 就是为了这一句


def _run(ops: list[str], args: list[list]) -> list:
    """按 LeetCode 的 ops/args 格式执行, 返回每个操作的结果序列。"""
    out = []
    cache = None
    for op, arg in zip(ops, args):
        if op == "LRUCache":
            cache = LRUCache(arg[0])
            out.append(None)
        elif op == "get":
            out.append(cache.get(arg[0]))
        else:  # put
            cache.put(arg[0], arg[1])
            out.append(None)
    return out


if __name__ == "__main__":
    tests = [
        # LeetCode 官方示例
        (
            ["LRUCache", "put", "put", "get", "put", "get", "put", "get", "get", "get"],
            [[2], [1, 1], [2, 2], [1], [3, 3], [2], [4, 4], [1], [3], [4]],
            [None, None, None, 1, None, -1, None, -1, 3, 4],
        ),
        # 容量为 1: 每次 put 新 key 都淘汰旧 key
        (
            ["LRUCache", "put", "get", "put", "get", "get"],
            [[1], [2, 1], [2], [3, 2], [2], [3]],
            [None, None, 1, None, -1, 2],
        ),
        # put 已存在的 key: 只更新值并刷新顺序, 不触发淘汰
        (
            ["LRUCache", "put", "put", "get", "put", "put", "get", "get"],
            [[2], [1, 1], [2, 2], [1], [1, 3], [3, 3], [2], [1]],
            [None, None, None, 1, None, None, -1, 3],
        ),
        # 空缓存 get
        (
            ["LRUCache", "get", "put", "get"],
            [[1], [5], [5, 5], [5]],
            [None, -1, None, 5],
        ),
        # get 命中会刷新顺序: key1 被 get 后, 淘汰的是 key2
        (
            ["LRUCache", "put", "put", "get", "put", "get", "get"],
            [[2], [1, 1], [2, 2], [1], [3, 3], [1], [2]],
            [None, None, None, 1, None, 1, -1],
        ),
    ]
    all_ok = True
    for ops, args, expected in tests:
        got = _run(ops, args)
        ok = got == expected
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] {ops}")
        if not ok:
            print(f"      expected={expected}\n      got     ={got}")
    print("ALL PASSED" if all_ok else "SOME FAILED")
