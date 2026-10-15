"""
Flash Attention — 分块计算 Attention 的前向传播。

数学依赖链:
  safe_softmax (防溢出)
    → online_softmax (单遍维护 m, l)
      → online_attention_1d (加上 V 累加器 o)
        → flash_attention_forward_1head (升级到 block 级别)

核心思想: 将 Q 和 K/V 分块, 每次只加载一个块到片上 (SRAM),
用增量公式更新 m, l, o, 绕过显式构造 (T,T) attention 矩阵。
"""
import math
import torch

from Transformer.Utils.Softmax import safe_softmax, online_softmax  # noqa: F401 — re-export


def online_attention_1d(q, k, v):
    """
    单 query 的增量 Attention（O(d) 空间, 一次遍历）。

    在 online_softmax 维护 m, l 的基础上, 加入第三个累加器 o (V 的加权和)。

    更新公式:
      x_j = dot(q, k_j)                                     ← 当前分数
      m_new = max(m, x_j)                                   ← 和 online_softmax 一样
      scale = exp(m - m_new)                                ← 旧值衰减因子
      l = scale * l + exp(x_j - m_new)                      ← 归一化分母
      o = scale * o + exp(x_j - m_new) * v_j                ← V 加权和 (分子)
      m = m_new

    最后: out = o / l  (归一化)

    Args:
        q: (d,)   — 单个 query 向量
        k: (N, d) — N 个 key 向量
        v: (N, d) — N 个 value 向量

    Returns:
        out: (d,) — 等价于 softmax(q@k^T) @ v

    API:
        zip(k, v) — PyTorch tensor 沿 dim=0 可迭代, zip 并行取行
        torch.dot(a, b) — 1D 向量点积 (2D 用 matmul)
        torch.maximum(a, b) — 逐元素取 max, 不是 torch.max
    """
    d = q.size(0)
    m = torch.tensor(-float("inf"))
    l = torch.tensor(0.0)
    o = torch.zeros(d)

    for k_j, v_j in zip(k, v):
        x_j = torch.dot(q, k_j)
        m_new = torch.maximum(m, x_j)
        scale = torch.exp(m - m_new)
        l = scale * l + torch.exp(x_j - m_new)
        o = scale * o + torch.exp(x_j - m_new) * v_j
        m = m_new

    return o / l


def flash_attention_forward_1head(Q, K, V, Br, Bc):
    """
    Flash Attention 分块前向计算（单头）。

    将 online_attention_1d 从 "逐 token" 升级到 "逐 block":
      Q 切为 Tr 个块 (每块 Br 行), K/V 切为 Tc 个块 (每块 Bc 行)
      外层遍历 Q 块, 内层遍历 K/V 块
      每个 Q 块维护独立的 (m, l, O_block), 内层循环用增量公式更新

    关键: 最后一块的大小可能 < Br 或 < Bc, 必须用实际块大小初始化 m, l, O_block,
    否则 shape 不匹配。

    伪代码 (对应 Flash Attention 论文 Algorithm 1):
      for Q_block in Q.split(Br):
          m, l, O = -inf, 0, 0   # 该 Q 块的初始状态
          for K_block, V_block in KV.split(Bc):
              S = Q_block @ K_block^T / sqrt(d)
              m_new = max(m, row_max(S))
              P = exp(S - m_new)
              l = exp(m - m_new) * l + row_sum(P)
              O = exp(m - m_new) * O + P @ V_block
              m = m_new
          O = O / l

    Args:
        Q: (T_q, d) — 已投影、拆好头的单头 query
        K: (T_k, d)
        V: (T_k, d)
        Br: Q 块大小 (一次处理几行 query)
        Bc: K/V 块大小 (一次处理几行 key/value)

    Returns:
        O: (T_q, d) — 等价于 softmax(Q@K^T / sqrt(d)) @ V

    API:
        torch.full((n,), val) — 创建全 val 的一维 tensor
        scores.max(dim=-1).values — 每行取最大, 返回值和索引元组
        tensor[:, None] — unsqueeze(-1) 的简写, 面试常用
    """
    d = Q.size(-1)
    T_q = Q.size(-2)
    T_k = K.size(-2)
    out = torch.zeros(T_q, d)

    for q_start in range(0, T_q, Br):
        q_end = q_start + Br
        Q_block = Q[q_start:q_end]

        # 用实际块大小, 不是 Br (最后一块可能更小)
        Br_actual = Q_block.size(0)
        m = torch.full((Br_actual,), -float("inf"))
        l = torch.zeros(Br_actual)
        out_block = torch.zeros(Br_actual, d)

        for kv_start in range(0, T_k, Bc):
            kv_end = kv_start + Bc
            K_block = K[kv_start:kv_end]
            V_block = V[kv_start:kv_end]

            # 块内 attention scores — 必须转置 K: (Br,d) @ (d,Bc) → (Br,Bc)
            scores = Q_block @ K_block.T
            scores = scores / math.sqrt(d)

            # 块级别增量更新 m, l, O_block
            m_new = torch.maximum(m, scores.max(dim=-1).values)
            scale = torch.exp(m - m_new)
            P = torch.exp(scores - m_new[:, None])

            l = scale * l + P.sum(dim=-1)
            out_block = scale[:, None] * out_block + P @ V_block

            m = m_new

        out[q_start:q_end] = out_block / l[:, None]

    return out
