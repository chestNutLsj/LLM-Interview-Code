import torch
import torch.nn as nn

from .MHA import ScaledDotProductAttention


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention: Q 有 h 个头，K/V 只有 g 个头 (g <= h)。

    和 MHA 的区别只有三处:
    1. W_k / W_v 的输出维度 = num_kv_heads * d_k (而非 d_model)
    2. K / V 的 view 用 num_kv_heads (而非 num_heads)
    3. K / V 沿 head 维度 repeat n_rep = h/g 次，匹配 Q 的头数

    g=h → 退化为 MHA
    g=1 → 退化为 MQA
    """

    def __init__(self, d_model, num_heads, num_kv_heads):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_heads
        self.n_rep = num_heads // num_kv_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, num_kv_heads * self.d_k)
        self.W_v = nn.Linear(d_model, num_kv_heads * self.d_k)
        self.W_o = nn.Linear(d_model, d_model)

        self.attn = ScaledDotProductAttention()

    def forward(self, Q, K, V, mask=None):
        B = Q.size(0)

        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)

        Q = Q.view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, -1, self.num_kv_heads, self.d_k).transpose(1, 2)
        V = V.view(B, -1, self.num_kv_heads, self.d_k).transpose(1, 2)

        # 复制 K/V 头以匹配 Q 的头数
        K = K.repeat(1, self.n_rep, 1, 1)
        V = V.repeat(1, self.n_rep, 1, 1)

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)

        out, attn = self.attn(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        out = self.W_o(out)

        return out, attn
