"""
题号: LeetCode 236. 二叉树的最近公共祖先 (Lowest Common Ancestor of a Binary Tree)
链接: https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/description/
难度: 中等 | 来源: Bytedance 秋招练习 (字节高频题, 递归基本功)

题目描述
--------
给定一个二叉树, 找到该树中两个指定节点的最近公共祖先。

最近公共祖先的定义为: 对于有根树 T 的两个节点 p、q, 最近公共祖先表示为一个
节点 x, 满足 x 是 p、q 的祖先且 x 的深度尽可能大。
(一个节点也可以是它自己的祖先)

示例
----
示例 1:
    输入: root = [3,5,1,6,2,0,8,null,null,7,4], p = 5, q = 1
    输出: 3
    解释: 节点 5 和节点 1 的最近公共祖先是节点 3。

示例 2:
    输入: root = [3,5,1,6,2,0,8,null,null,7,4], p = 5, q = 4
    输出: 5
    解释: 节点 5 和节点 4 的最近公共祖先是节点 5 (可以是自身)。

示例 3:
    输入: root = [1,2], p = 1, q = 2
    输出: 1

约束
----
- 树中节点数目在范围 [2, 10^5] 内
- -10^9 <= Node.val <= 10^9
- 所有 Node.val 互不相同
- p != q
- p 和 q 均存在于给定的二叉树中

备注
----
- 递归后序 (自底向上) 是标准解: O(n) 时间 / O(h) 递归栈。
- 另一条路线: 迭代记录每个节点的父指针, 再从 p 往上标记, 从 q 往上找第一个标记点,
  时间 O(n) / 空间 O(n)。
- 注意题目保证 p、q 都存在, 这简化了"找到一个就返回"的正确性论证;
  若 p、q 可能不存在, 需要额外用计数器判断 (LeetCode 1644)。

补充: 用"先序/后序位置"刻画公共祖先 (已实测验证)
-----------------------------------------------
- 先序性质: 祖先一定出现在 p、q 之前; 后序性质: 祖先一定出现在 p、q 之后。
  但单个性质只是必要不充分 (先序在前可能只是"更早访问的别的子树")。
- 充要条件: x 是 p、q 的公共祖先 <=> pos_pre(x) <= min(pre(p), pre(q))
  且 pos_post(x) >= max(post(p), post(q))。LCA = 这些公共祖先中先序位置最大者
  (先序里祖先按深度递增出现; 等价地, 后序里位置最小者)。
- 必须用 <= / >=, 不能用严格 < / >: 否则 "LCA 就是 p 或 q 自身" 的情形全部漏掉。
  实测: 示例树 36 对节点, 严格版错 16 对 (全是"一个是另一个的祖先"), 含等号版全对。
- 代价对比: 双遍历 + 两张位置表 = O(n) 空间 / 2 趟; 递归后序 = O(h) 空间 / 1 趟
  -> 该性质适合当"另一种思路"讲或做交叉验证, 落笔仍写递归。
- 等价路线: 父指针 + 从 p 往上标记祖先, 再从 q 往上找第一个标记点 (O(h) 空间),
  比双遍历省, 是递归之外值得会写的第三条路。
"""


class TreeNode:
    __slots__ = ("val", "left", "right")

    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


def lowestCommonAncestor(
    root: TreeNode | None, p: TreeNode, q: TreeNode
) -> TreeNode | None:
    """递归后序遍历, 自底向上找 LCA。"""
    if root is None:
        return None
    if root == p or root == q:
        return root
    left = lowestCommonAncestor(root.left, p, q)
    right = lowestCommonAncestor(root.right, p, q)
    if left is not None and right is not None:
        return root
    return left or right


def _build(vals: list) -> TreeNode | None:
    """按力扣层序数组建树 (None 表示空位)。"""
    if not vals or vals[0] is None:
        return None
    root = TreeNode(vals[0])
    queue = [root]
    i = 1
    while queue and i < len(vals):
        node = queue.pop(0)
        if i < len(vals) and vals[i] is not None:
            node.left = TreeNode(vals[i])
            queue.append(node.left)
        i += 1
        if i < len(vals) and vals[i] is not None:
            node.right = TreeNode(vals[i])
            queue.append(node.right)
        i += 1
    return root


def _find(root: TreeNode | None, val: int) -> TreeNode | None:
    """按 val 找节点 (所有 val 互不相同)。"""
    if root is None:
        return None
    if root.val == val:
        return root
    return _find(root.left, val) or _find(root.right, val)


if __name__ == "__main__":
    T = [3, 5, 1, 6, 2, 0, 8, None, None, 7, 4]
    tests = [
        (T, 5, 1, 3),  # 官方示例 1: 分居左右子树
        (T, 5, 4, 5),  # 官方示例 2: 一个是另一个的祖先
        ([1, 2], 1, 2, 1),  # 官方示例 3
        (T, 7, 4, 2),  # 两个都在 2 的子树里
        (T, 6, 4, 5),  # LCA 是 p 自己
        ([1, 2, 3], 2, 3, 1),
        ([1, 2, None, 3, None, 4], 4, 3, 3),  # 退化链: 答案为 q 自身
        ([1, 2, None, 3, None, 4], 4, 1, 1),
    ]
    all_ok = True
    for vals, pv, qv, expected in tests:
        root = _build(vals)
        got = lowestCommonAncestor(root, _find(root, pv), _find(root, qv))
        ok = got is not None and got.val == expected
        all_ok &= ok
        print(
            f"[{'OK ' if ok else 'FAIL'}] p={pv} q={qv} expected={expected} "
            f"got={None if got is None else got.val}"
        )
    print("ALL PASSED" if all_ok else "SOME FAILED")
