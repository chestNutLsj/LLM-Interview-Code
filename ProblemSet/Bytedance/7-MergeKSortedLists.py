"""
题号: LeetCode 23. 合并 K 个升序链表 (Merge k Sorted Lists)
链接: https://leetcode.cn/problems/merge-k-sorted-lists/description/
难度: 困难 | 来源: Bytedance 秋招练习 (字节高频题)

题目描述
--------
给你一个链表数组，每个链表都已经按升序排列。
请你将所有链表合并到一个升序链表中，返回合并后的链表。

示例
----
示例 1:
    输入: lists = [[1,4,5],[1,3,4],[2,6]]
    输出: [1,1,2,3,4,4,5,6]
    解释:
        1->4->5
        1->3->4
        2->6
        合并后: 1->1->2->3->4->4->5->6

示例 2:
    输入: lists = []
    输出: []

示例 3:
    输入: lists = [[]]
    输出: []

约束
----
- k == lists.length
- 0 <= k <= 10^4
- 0 <= lists[i].length <= 500
- -10^4 <= lists[i][j] <= 10^4
- 所有链表的总节点数 N: 由约束可得上界约 5 * 10^6 (k * 500)

进阶
----
- 请你用分治算法解决此问题 (复杂度 O(N log k))。
- 另一种常见做法: 最小堆维护 k 个链表的头, 同样 O(N log k)。

备注
----
- 前置题: LeetCode 21 合并两个有序链表 (merge2 是这个题的基本零件)。
- 每次扫描 k 个头找最小是 O(N*k), 在 k<=10^4 下不可行, 必须利用有序性
  把"选最小"降到 O(log k) (堆) 或减少合并轮数 (分治)。

本文件实现两种方案:
A. 分治版 mergeKLists: 按"条数"对半递归切分, 左右各合并成一条后 merge2。
   每层每个节点被 merge2 处理一次, 共 log k 层 -> O(N log k), 栈 O(log k)。
   其中 merge2 用递归姿势 (LeetCode 21): 下探时决策, 每层只选当前最小的
   头节点, "它后面接什么"交给子调用; 结果链由各层 return 的头串成,
   不依附于 l1/l2 哪个变量。
B. 堆版 mergeKListsHeap: k 个头全部进小顶堆, 每轮 pop 最小接到结果尾,
   再把它所在链的下一个节点 push 进场 -> O(N log k) 时间, O(k) 堆空间。
   堆元素用 (val, 编号, 节点): 编号只用于 val 相等时打破比较 (ListNode 不可比)。
两种方案共用输出框架: dummy 哨兵尾插。
"""


class ListNode:
    __slots__ = ("val", "next")

    def __init__(self, val: int = 0, next=None):
        self.val = val
        self.next = next


def merge2(l1: ListNode | None, l2: ListNode | None) -> ListNode | None:
    """递归合并两个有序链表 (LeetCode 21): 下探时决策, 回溯时拼接。"""
    if l1 is None:
        return l2
    if l2 is None:
        return l1
    if l1.val <= l2.val:
        l1.next = merge2(l1.next, l2)  # 选 l1: 它后面接"剩余两条合并的结果"
        return l1
    else:
        l2.next = merge2(l1, l2.next)
        return l2


def mergeKLists(lists: list[ListNode | None]) -> ListNode | None:
    """方案 A: 分治。按条数对半切, 左右各自递归合并, 最后 merge2。"""
    def rec(l: int, r: int) -> ListNode | None:
        if l == r:
            return None        # 基例 1: 段为空
        if r - l == 1:
            return lists[l]    # 基例 2: 只剩 1 条, 本身有序, 原样返回
        mid = (l + r) // 2
        left = rec(l, mid)     # 左半 k/2 条 -> 1 条
        right = rec(mid, r)    # 右半 k/2 条 -> 1 条
        return merge2(left, right)

    return rec(0, len(lists))


def mergeKListsHeap(lists: list[ListNode | None]) -> ListNode | None:
    """方案 B: 小顶堆。每轮 O(log k) 从 k 个候选头中取最小。"""
    import heapq

    heap: list[tuple[int, int, ListNode]] = []
    for i, head in enumerate(lists):
        if head is not None:
            heapq.heappush(heap, (head.val, i, head))  # i 打破平局, 节点不可比

    dummy = ListNode()
    tail = dummy
    while heap:
        _, i, node = heapq.heappop(heap)
        tail.next = node          # 接到结果尾
        tail = node
        if node.next is not None:
            heapq.heappush(heap, (node.next.val, i, node.next))  # 下个候选进场
    return dummy.next


def _chain_str(head: ListNode | None) -> str:
    """把链表打印成 '1 -> 2 -> 3' 的字符串 (只读遍历, 不改动)。"""
    parts = []
    while head is not None:
        parts.append(str(head.val))
        head = head.next
    return " -> ".join(parts) if parts else "None"


def _merge2_trace(l1: ListNode | None, l2: ListNode | None, depth: int = 1
                  ) -> ListNode | None:
    """带打印的 merge2 副本: 展示每一帧的决策、系绳子与子链的"生长"。

    观察点: 回溯阶段每帧打印的"当前子链"越来越长,
    说明结果不是被某个变量装着, 而是靠 next 指针逐段拼出来的。
    """
    indent = "  " * (depth - 1)
    if l1 is None:
        print(f"{indent}[深度{depth}] 基例: l1 为空 -> 把 l2 整条接上, "
              f"return {'节点' + str(l2.val) if l2 else 'None'}")
        return l2
    if l2 is None:
        print(f"{indent}[深度{depth}] 基例: l2 为空 -> 把 l1 整条接上, "
              f"return {'节点' + str(l1.val) if l1 else 'None'}")
        return l1
    if l1.val <= l2.val:
        print(f"{indent}[深度{depth}] 比较 {l1.val} vs {l2.val}: 选节点{l1.val}, "
              f"先递归问 '它后面接什么'...")
        sub = _merge2_trace(l1.next, l2, depth + 1)
        print(f"{indent}[深度{depth}] 子调用返回节点{sub.val} -> 系绳子: "
              f"{l1.val}.next = {sub.val}")
        l1.next = sub
        print(f"{indent}[深度{depth}] return 节点{l1.val} | "
              f"此刻从它出发的子链: {_chain_str(l1)}")
        return l1
    else:
        print(f"{indent}[深度{depth}] 比较 {l1.val} vs {l2.val}: 选节点{l2.val}, "
              f"先递归问 '它后面接什么'...")
        sub = _merge2_trace(l1, l2.next, depth + 1)
        print(f"{indent}[深度{depth}] 子调用返回节点{sub.val} -> 系绳子: "
              f"{l2.val}.next = {sub.val}")
        l2.next = sub
        print(f"{indent}[深度{depth}] return 节点{l2.val} | "
              f"此刻从它出发的子链: {_chain_str(l2)}")
        return l2


def _collect_ids(head: ListNode | None) -> list[int]:
    ids = []
    while head is not None:
        ids.append(id(head))
        head = head.next
    return ids


def _demo() -> None:
    print("=" * 62)
    print("可视化实验: 递归 merge2 的'结果'到底存在哪?")
    print("=" * 62)

    a = _from_list([1, 3, 5])
    b = _from_list([2, 4])
    orig_ids = _collect_ids(a) + _collect_ids(b)

    print("\n[实验0] 合并前, 两条独立链:")
    print(f"  l1: {_chain_str(a)}")
    print(f"  l2: {_chain_str(b)}")

    print("\n[实验1] 递归全过程 (看每帧 return 时的'当前子链'如何变长):")
    head = _merge2_trace(a, b)
    print(f"\n  最顶层 return 的节点: {head.val}")

    print("\n[实验2] 从返回值出发遍历 -> 这就是完整合并结果:")
    print(f"  {_chain_str(head)}")

    print("\n[实验3] 旧的 l1 / l2 变量现在能走到哪:")
    print(f"  沿 l1 走: {_chain_str(a)}   <- 1 最小成了新链头, 恰好能走完整条")
    print(f"  沿 l2 走: {_chain_str(b)}   <- 2 在链中间, 只能看到后半段!")

    merged_ids = _collect_ids(head)
    print("\n[实验4] 节点是同一批对象, 只是被重新串起来:")
    print(f"  合并前 5 个节点 id: {sorted(orig_ids)}")
    print(f"  合并链上 5 个节点 id: {sorted(merged_ids)}")
    print(f"  两批 id 完全相等(没新建/没复制任何节点): "
          f"{sorted(orig_ids) == sorted(merged_ids)}")


def _to_list(head: ListNode | None) -> list[int]:
    out = []
    while head is not None:
        out.append(head.val)
        head = head.next
    return out


def _from_list(vals: list[int]) -> ListNode | None:
    dummy = ListNode()
    cur = dummy
    for v in vals:
        cur.next = ListNode(v)
        cur = cur.next
    return dummy.next


if __name__ == "__main__":
    tests = [
        ([[1, 4, 5], [1, 3, 4], [2, 6]], [1, 1, 2, 3, 4, 4, 5, 6]),
        ([], []),
        ([[]], []),
        ([[1], [0]], [0, 1]),
        ([[], [1, 2, 3]], [1, 2, 3]),
        ([[1], [2], [3], [4]], [1, 2, 3, 4]),
        ([[1, 2, 2], [1, 1, 2]], [1, 1, 1, 2, 2, 2]),
    ]
    all_ok = True
    for list_vals, expected in tests:
        got_dc = _to_list(mergeKLists([_from_list(v) for v in list_vals]))
        got_heap = _to_list(mergeKListsHeap([_from_list(v) for v in list_vals]))
        ok = got_dc == expected and got_heap == expected
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] {list_vals}")
        if not ok:
            print(f"      expected={expected}\n      dc={got_dc} heap={got_heap}")
    print("ALL PASSED" if all_ok else "SOME FAILED")
    _demo()
