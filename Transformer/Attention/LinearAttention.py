import torch
import torch.nn as nn
import torch.nn.functional as F


def elu_kernel(x):
    """ELU + 1: 输出恒大于 0，保证分母不归零"""
    return F.elu(x) + 1


def relu_kernel(x):
    """ReLU: 更简单但可能输出 0"""
    return F.relu(x)


class LinearAttention(nn.Module):
    """
    线性注意力: O(T·d²) 替代 O(T²·d)。

    核心: 把 softmax 替换为可分解核函数 sim(q,k) = φ(q)ᵀφ(k)，
    从而改变乘法顺序 —— 先聚合 K 和 V（大小与 T 无关），再乘 Q。

    标准:  out = softmax(Q@K^T)@V     ← 必须构造 (T,T)
    线性:  out = φ(Q) @ (φ(K)^T @ V)   ← 先算 (d,d) 的 KV 累加器
    """

    def __init__(self, d_model, num_heads, kernel="elu"):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.kernel = {"elu": elu_kernel, "relu": relu_kernel}[kernel]

    def forward(self, Q, K, V, mask=None):
        B = Q.size(0)
        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)

        Q = Q.view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 核映射
        phi_Q = self.kernel(Q)  # (B, h, T, d_k)
        phi_K = self.kernel(K)  # (B, h, T, d_k)

        # KV 累加器: S = Σ_j φ(k_j) ⊗ v_j
        S = torch.einsum("bhtd,bhte->bhde", phi_K, V)  # (B, h, d_k, d_k)

        # 归一化项: z = Σ_j φ(k_j)
        z = phi_K.sum(dim=2)  # (B, h, d_k)

        # 查询累加器
        num = torch.einsum("bhtd,bhde->bhte", phi_Q, S)  # (B, h, T, d_k)
        denom = torch.einsum("bhtd,bhd->bht", phi_Q, z)  # (B, h, T)

        out = num / (denom.unsqueeze(-1) + 1e-8)  # (B, h, T, d_k)

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            out = out * mask.float().unsqueeze(-1)

        out = out.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        out = self.W_o(out)

        return out, None  # 线性注意力不产生显式注意力权重
