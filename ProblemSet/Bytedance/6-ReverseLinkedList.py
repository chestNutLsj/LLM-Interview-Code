"""
题号: LeetCode 206. 反转链表 (Reverse Linked List)
链接: https://leetcode.cn/problems/reverse-linked-list/description/
难度: 简单 | 来源: Bytedance 秋招练习 (字节超高频手写题)

题目描述
--------
给你单链表的头节点 head，请你反转链表，并返回反转后的链表。

示例
----
示例 1:
    输入: head = [1,2,3,4,5]
    输出: [5,4,3,2,1]

示例 2:
    输入: head = [1,2]
    输出: [2,1]

示例 3:
    输入: head = []
    输出: []

约束
----
- 链表中节点的数目范围是 [0, 5000]
- -5000 <= Node.val <= 5000

进阶
----
链表可以选用迭代或递归方式完成反转。你能否用两种方法解决这道题？

备注
----
- 迭代法: 三指针 (prev/curr/next) 就地反转, O(n) 时间 / O(1) 空间。
- 递归法: 递归到末尾回溯时反转指针, O(n) 时间 / O(n) 递归栈空间。
- 面试必考手写, 两种写法都要会; 递归常追问"新头节点是谁 / 栈空间开销"。

本文件实现: 迭代法(三指针)。递归法在对话中单独过一遍后补进文件。

迭代版思路(面试版)
------------------
- 反转 = 把每个节点的 next 指回它的前驱。prev 记前驱, cur 是当前节点。
- 每步四件事, 顺序不能错:
    1. tmp = cur.next    # 先保存后继, 否则改完 next 就断链, 找不到下一步
    2. cur.next = prev   # 指回前驱 (局部反转)
    3. prev = cur        # prev 前进到当前节点 (它将成为下一个节点的前驱)
    4. cur = tmp         # cur 前进到保存过的后继 (注意不是 tmp.next!)
- cur 走完整个原链表后, prev 停在最后一个节点 = 新链表的头, return prev。
- 边界: 空链表 while 不进直接返回 None; 单节点转一圈也正确, 无需特判。
- 复杂度: O(n) 时间, O(1) 额外空间 (比递归版省递归栈)。
"""


class ListNode:
    __slots__ = ("val", "next")

    def __init__(self, val: int = 0, next=None):
        self.val = val
        self.next = next


def reverseList(head: ListNode | None) -> ListNode | None:
    prev = None          # 前驱: 最开始 head 的前驱是 None (head 反转后是尾巴)
    cur = head
    while cur is not None:
        tmp = cur.next   # ① 先保存后继, 防断链
        cur.next = prev  # ② 指回前驱, 完成当前节点的局部反转
        prev = cur       # ③ prev 前进
        cur = tmp        # ④ cur 前进 (用保存过的后继)
    return prev          # 新头 = 最后处理的节点


def reverseListRec(head: ListNode | None) -> ListNode | None:
    """递归版: 先下探到末尾, 回溯时逐层把 head 接到已反转的子链后面。

    三板斧:
    1. 终止条件: 空链或只剩一个节点, 已经"反转好", 直接返回。
    2. 信任子调用: reverseListRec(head.next) 已把子链反转好并返回新头。
    3. 回溯时只做一步: head.next(反转后子链的尾巴, next 为 None) 指向 head,
       再把 head.next 置 None (head 成为新尾巴, 同时斩断旧前向链防成环)。
    每层 return 的都是同一个新头 (递归深处那个节点), 一路原样传回。
    注意: Python 默认递归深度约 1000, n 很大时会 RecursionError,
          本地可 sys.setrecursionlimit 调高, 评测环境不稳时用迭代版。
    """
    if head is None or head.next is None:
        return head
    new_head = reverseListRec(head.next)  # 信任子调用, 别在脑子里展开它
    head.next.next = head                 # 子链尾巴指向 head (核心一步)
    head.next = None                      # head 成为新尾巴, 防环
    return new_head                       # 新头始终是递归返回的节点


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
        ([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]),
        ([1, 2], [2, 1]),
        ([], []),
        ([1], [1]),
        ([1, 2, 3], [3, 2, 1]),
    ]
    all_ok = True
    for vals, expected in tests:
        head = _from_list(vals)
        got_iter = _to_list(reverseList(head))
        got_rec = _to_list(reverseListRec(_from_list(vals)))
        ok = got_iter == expected and got_rec == expected
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] {vals} -> iter={got_iter} rec={got_rec}")
    print("ALL PASSED" if all_ok else "SOME FAILED")
