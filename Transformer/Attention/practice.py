import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F


# kernel func
def elu_kernel(x):
    return F.elu(x) + 1


def relu_kernel(x):
    return F.relu(x)


def naive_softmax(x, dim=-1):
    exp_x = torch.exp(x)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def safe_softmax(x: torch.Tensor, dim=-1):
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def online_softmax(x, dim=-1):
    x_max = torch.tensor(-float("inf"))
    l = torch.tensor(0.0)
    for i in x:
        x_max_new = torch.max(x_max, i)
        l = torch.exp(x_max - x_max_new) * l + torch.exp(i - x_max_new)
        x_max = x_max_new
    return torch.exp(x - x_max) / l


def online_attention_1d(q, k, v):
    d_q = q.size(0)
    m = torch.tensor(-float("inf"))
    l = torch.tensor(0.0)
    o = torch.zeros(d_q)

    for k_j, v_j in zip(k, v):
        x_j = torch.dot(q, k_j)
        m_new = torch.maximum(m, x_j)
        scale = torch.exp(m - m_new)
        l = scale * l + torch.exp(x_j - m_new)
        o = scale * o + torch.exp(x_j - m_new) * v_j
        m = m_new

    return o / l


def flash_attention_forward_1head(Q, K, V, Br, Bc):
    # Q: (Batch_sz, T_q, d_q)
    d_q = Q.size(-1)
    T_q = Q.size(-2)
    T_k = K.size(-2)
    out = torch.zeros(T_q, d_q)

    for q_start in range(0, T_q, Br):
        q_end = q_start + Br
        Q_block = Q[q_start:q_end]

        Br_actual = Q_block.size(0)
        m = torch.full((Br_actual,), -float("inf"))
        l = torch.zeros(Br_actual)
        out_block = torch.zeros(Br_actual, d_q)

        for kv_start in range(0, T_k, Bc):
            kv_end = kv_start + Bc
            K_block = K[kv_start:kv_end]
            V_block = V[kv_start:kv_end]

            scores = torch.matmul(Q_block, K_block.transpose(-1, -2))
            scores = scores / math.sqrt(d_q)

            m_new = torch.maximum(m, scores.max(dim=-1).values)
            scale = torch.exp(m - m_new)
            P = torch.exp(scores - m_new[:, None])

            l = scale * l + torch.sum(P, dim=-1)
            out_block = scale[:, None] * out_block + torch.matmul(P, V_block)

            m = m_new

        out[q_start:q_end] = out_block / l[:, None]
    return out


def make_causal_mask(seq_len):
    mask = torch.tril(torch.ones(seq_len, seq_len))
    return mask.unsqueeze(0).unsqueeze(0)


def make_sliding_window_mask(seq_len, window_size):
    rows = torch.arange(seq_len)[:, None]  # (seq_len, 1)
    cols = torch.arange(seq_len)[None, :]  # (1, seq_len)
    causal = cols <= rows  # (seq_len, seq_len)
    window = (rows - cols) < window_size
    mask = causal & window
    return mask.unsqueeze(0).unsqueeze(0)


class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, mask=None):
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.attn = ScaledDotProductAttention()

    def forward(self, Q: torch.Tensor, K, V, mask=None):
        batch_sz = Q.size(0)
        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)

        Q = Q.view(batch_sz, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_sz, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_sz, -1, self.num_heads, self.d_k).transpose(1, 2)

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)

        out, attn = self.attn(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(batch_sz, -1, self.d_model)
        out = self.W_o(out)

        return out, attn


class GroupedQueryAttention(nn.Module):
    def __init__(self, num_heads, d_model, num_kv_heads):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.num_heads = num_heads
        self.d_model = d_model
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_heads
        self.n_rep = num_heads // num_kv_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, num_kv_heads * self.d_k)
        self.W_v = nn.Linear(d_model, num_kv_heads * self.d_k)
        self.W_o = nn.Linear(d_model, d_model)

        self.attn = ScaledDotProductAttention()

    def forward(self, Q, K, V, mask=None):
        batch_sz = Q.size(0)

        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)

        Q = Q.view(batch_sz, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_sz, -1, self.num_kv_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_sz, -1, self.num_kv_heads, self.d_k).transpose(1, 2)

        K = K.repeat(1, self.n_rep, 1, 1)
        V = V.repeat(1, self.n_rep, 1, 1)

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)

        out, attn = self.attn(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(batch_sz, -1, self.d_model)
        out = self.W_o(out)

        return out, attn


class LinearAttention(nn.Module):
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

        self.kernel = elu_kernel if kernel == "elu" else relu_kernel

    def forward(self, Q, K, V, mask=None):
        batch_sz = Q.size(0)
        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)

        Q = Q.view(batch_sz, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_sz, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_sz, -1, self.num_heads, self.d_k).transpose(1, 2)

        phi_Q = self.kernel(Q)  # (B,h,T,d_k)
        phi_K = self.kernel(K)  # (B,h,T,d_k)

        S = torch.einsum("bhtd,bhte->bhde", phi_K, V)  # shape: (B,h,d_k,d_k)
        z = phi_K.sum(dim=2)  # (B,h,d_k)

        num = torch.einsum("bhtd,bhde->bhte", phi_Q, S)  # (B,h,T,d_k)
        denom = torch.einsum("bhtd,bhd->bht", phi_Q, z)  # (B,h,T)

        out = num / (denom.unsqueeze(-1) + 1e-8)  # (B,h,T,d_k)
        out = out.transpose(1, 2).contiguous().view(batch_sz, -1, self.d_model)
        out = self.W_o(out)

        return out, None


class RotaryPositionEmbedding(nn.Module):
    def __init__(self, dim=64, base=10000.0):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim
        self.base = base

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def rotate_half(self, x):
        """
        Params: x:(B,num_heads,T,dim)
        """
        x_even = x[..., 0::2]  # (..., dim/2)
        x_odd = x[..., 1::2]  # (..., dim/2)
        return torch.stack([-x_odd, x_even], dim=-1).flatten(start_dim=-2)  # (..., dim)

    def forward(self, x, positions):
        # x:(B,h,T,dim), positions:(T)
        freqs = torch.einsum("t,d->td", positions.float(), self.inv_freq)
        emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        while cos.dim() < x.dim():
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)

        return x * cos + self.rotate_half(x) * sin


class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model, d_ff, activation="silu", dropout=0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = {"relu": nn.ReLU(), "gelu": nn.GELU(), "silu": nn.SiLU()}[activation]

    def forward(self, x):
        """
        x: (B, T, d_model)
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.W_gate = nn.Linear(d_model, d_ff)
        self.W_up = nn.Linear(d_model, d_ff)
        self.W_down = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B,T,d_model)
        gate = F.silu(self.W_gate(x))  # 等价于 x * torch.sigmoid(x)
        up = self.W_up(x)
        x = gate * up
        x = self.dropout(x)
        x = self.W_down(x)
        x = self.dropout(x)
        return x


def moe_router(x, gate, top_k=2):
    # x: (B,T,d_model)
    logits = gate(x)
    probs = F.softmax(logits, dim=-1)
    topk_probs, topk_idx = torch.topk(probs, top_k, dim=-1)
    topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

    return topk_probs, topk_idx


def moe_dispatch_and_combine(x_flat, topk_idx_flat, topk_probs_flat, experts):
    """
    Params:
        x_flat: (B*T, d_model)
        topk_idx_flat: (B*T, top_k)
        topk_idx_flat: (B*T, top_k)
        experts: nn.ModuleList
    """
    d_model = x_flat.size(-1)
    out = torch.zeros(x_flat.size(0), d_model)

    for expert_id, expert in enumerate(experts):
        mask = topk_idx_flat == expert_id
        token_ids, topk_slots = torch.where(mask)
        expert_input = x_flat[token_ids]
        expert_output = expert(expert_input)
        weights = topk_probs_flat[token_ids, topk_slots].unsqueeze(-1)
        out[token_ids] += expert_output * weights

    return out


class MixtureOfExperts(nn.Module):
    def __init__(self, d_model, d_ff, num_experts, top_k=2, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = top_k

        self.gate = nn.Linear(d_model, num_experts)

        self.experts = nn.ModuleList(
            [SwiGLU(d_model, d_ff, dropout) for _ in range(num_experts)]
        )

    def forward(self, x):
        # x: (B,T,d_model)
        topk_probs, topk_idx = moe_router(x, self.gate, self.top_k)
        x_flat = x.reshape(x.size(0) * x.size(1), x.size(-1))
        topk_idx_flat = topk_idx.reshape(
            topk_idx.size(0) * topk_idx.size(1), self.top_k
        )
        topk_probs_flat = topk_probs.reshape(
            topk_probs.size(0) * topk_probs.size(1), self.top_k
        )
        out = moe_dispatch_and_combine(
            x_flat, topk_idx_flat, topk_probs_flat, self.experts
        )
        out = out.view(x.size(0), x.size(1), self.d_model)
        return out


class KVCache:
    def __init__(self, max_len, batch_size, num_heads, d_k, device):
        self.k = torch.zeros(batch_size, num_heads, max_len, d_k, device=device)
        self.v = torch.zeros(batch_size, num_heads, max_len, d_k, device=device)
        self.length = 0

    def update(self, k_new, v_new):
        self.k[:, :, self.length : self.length + 1] = k_new
        self.v[:, :, self.length : self.length + 1] = v_new
        self.length += 1

    def get(self):
        return self.k[:, :, : self.length], self.v[:, :, : self.length]


def mha_prefill(mha, x, cache):
    """
    mha: Instance of class `MultiHeadAttention`
    x: (B, T, d_model), input prompt
    cache: instance of class `KVCache`
    """
    batch_sz, T, _ = x.shape

    Q = mha.W_q(x)
    K = mha.W_k(x)
    V = mha.W_v(x)

    Q = Q.view(batch_sz, -1, mha.num_heads, mha.d_k).transpose(1, 2)
    K = K.view(batch_sz, -1, mha.num_heads, mha.d_k).transpose(1, 2)
    V = V.view(batch_sz, -1, mha.num_heads, mha.d_k).transpose(1, 2)

    for t in range(T):
        cache.update(K[:, :, t : t + 1], V[:, :, t : t + 1])

    mask = make_causal_mask(T).to(x.device)

    out, attn = mha.attn(Q, K, V, mask)
    out = out.transpose(1, 2).contiguous().view(batch_sz, -1, mha.d_model)
    out = mha.W_o(out)
    return out


def mha_decode_step(mha, x_new, cache):
    # x_new: (B, 1, d_model)
    B, _, _ = x_new.shape

    Q = mha.W_q(x_new)
    K_new = mha.W_k(x_new)
    V_new = mha.W_v(x_new)

    Q = Q.view(B, -1, mha.num_heads, mha.d_k).transpose(1, 2)
    K_new = K_new.view(B, -1, mha.num_heads, mha.d_k).transpose(1, 2)
    V_new = V_new.view(B, -1, mha.num_heads, mha.d_k).transpose(1, 2)

    cache.update(K_new, V_new)

    K_full, V_full = cache.get()

    out, attn = mha.attn(Q, K_full, V_full)

    out = out.transpose(1, 2).contiguous().view(B, -1, mha.d_model)
    out = mha.W_o(out)
    return out
