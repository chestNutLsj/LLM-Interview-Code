import torch


def safe_softmax(x, dim=-1):
    """
    数值稳定的 Softmax。

    问题: naive softmax = exp(x) / sum(exp(x))
          当 x 中某元素 > 89 时, exp(x) 溢出 float32 → inf, 结果 NaN。

    解法: 分子分母同减 max(x), 数学上等价, 数值上稳定:
          softmax(x)_i = exp(x_i - max) / Σ_j exp(x_j - max)
          减掉 max 后, exp 参数最大为 0, exp(0) = 1, 永不溢出。

    推导:
          exp(x_i - max) / Σ exp(x_j - max)
        = exp(x_i)·exp(-max) / (Σ exp(x_j)·exp(-max))
        = exp(x_i) / Σ exp(x_j)                        ← exp(-max) 对消

    Args:
        x: 任意形状 tensor
        dim: 沿哪个维度做 softmax

    API: x.max(dim=-1, keepdim=True) 返回 (values, indices) 元组, 必须 .values
    """
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def online_softmax(x):
    """
    单次遍历计算 Softmax（Flash Attention 的数学基石）。

    问题: safe_softmax 需要两次遍历 — 先找 max, 再算 exp+sum。
         但在 Flash Attention 中, (T,T) 的 attention 矩阵太大无法全存,
         必须分块计算, 每块只扫一次。

    解法: 增量维护 m(当前最大值) 和 l(当前累加和), 新元素到达时在线更新。

    更新公式推导:
      已有旧值 m_old, l_old = Σ exp(x_j - m_old)
      新元素 x_new 到达:
        m_new = max(m_old, x_new)

        情况 A (x_new ≤ m_old, m 不变):
          l_new = l_old + exp(x_new - m_new)           ← 直接累加

        情况 B (x_new > m_old, m 变大):
          旧 l_old 基于 m_old, 需要重新校准到新 m_new:
          l_new = Σ exp(x_j - m_new)
                = Σ exp(x_j - m_old + m_old - m_new)
                = exp(m_old - m_new) · Σ exp(x_j - m_old)   ← 提取常数因子
                = exp(m_old - m_new) · l_old + exp(x_new - m_new)

      合并为统一公式 (当 m_new=m_old 时 exp(0)=1, 自动退化为情况 A):
        m_new = max(m_old, x_new)
        l_new = exp(m_old - m_new) * l_old + exp(x_new - m_new)

    Args:
        x: (N,) 一维 tensor

    Returns:
        softmax(x): (N,)

    API: torch.maximum(a, b) — 逐元素取最大, 不是 torch.max
    """
    m = torch.tensor(-float("inf"))
    l = torch.tensor(0.0)
    for i in x:
        m_new = torch.maximum(m, i)
        l = torch.exp(m - m_new) * l + torch.exp(i - m_new)
        m = m_new
    return torch.exp(x - m) / l
