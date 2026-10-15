import torch


class KVCache:
    """存储已计算过的 K 和 V，避免重复计算。

    预分配固定大小，decode 时直接按位置写入，避免动态 cat 带来的显存碎片。
    """

    def __init__(self, max_len, batch_size, num_heads, d_k, device):
        self.k = torch.zeros(batch_size, num_heads, max_len, d_k, device=device)
        self.v = torch.zeros(batch_size, num_heads, max_len, d_k, device=device)
        self.length = 0

    def update(self, k_new, v_new):
        """追加一个新 token 的 K, V。k_new/v_new: (B, num_heads, 1, d_k)"""
        self.k[:, :, self.length : self.length + 1] = k_new
        self.v[:, :, self.length : self.length + 1] = v_new
        self.length += 1

    def get(self):
        """返回当前所有已缓存的 K, V"""
        return self.k[:, :, : self.length], self.v[:, :, : self.length]


def mha_prefill(mha, x, cache):
    """
    Prefill: 并行处理 prompt，缓存 K 和 V。

    Args:
        mha: MultiHeadAttention 实例
        x: (B, T_prompt, d_model) — prompt 输入
        cache: KVCache 实例

    Returns:
        out: (B, T_prompt, d_model)
    """
    from Transformer.Utils.Mask import make_causal_mask

    B, T, _ = x.shape

    Q = mha.W_q(x)
    K = mha.W_k(x)
    V = mha.W_v(x)

    Q = Q.view(B, -1, mha.num_heads, mha.d_k).transpose(1, 2)
    K = K.view(B, -1, mha.num_heads, mha.d_k).transpose(1, 2)
    V = V.view(B, -1, mha.num_heads, mha.d_k).transpose(1, 2)

    # 逐 token 存入缓存
    for t in range(T):
        cache.update(K[:, :, t : t + 1], V[:, :, t : t + 1])

    mask = make_causal_mask(T).to(x.device)

    out, attn = mha.attention(Q, K, V, mask)
    out = out.transpose(1, 2).contiguous().view(B, -1, mha.d_model)
    out = mha.W_o(out)
    return out


def mha_decode_step(mha, x_new, cache):
    """
    Decode: 逐 token 生成，Q 只算 1 个 token，K/V 从缓存读取。

    Args:
        mha: MultiHeadAttention 实例
        x_new: (B, 1, d_model) — 单个新 token
        cache: KVCache 实例

    Returns:
        out: (B, 1, d_model)
    """
    B, _, _ = x_new.shape

    Q = mha.W_q(x_new)
    K_new = mha.W_k(x_new)
    V_new = mha.W_v(x_new)

    Q = Q.view(B, -1, mha.num_heads, mha.d_k).transpose(1, 2)
    K_new = K_new.view(B, -1, mha.num_heads, mha.d_k).transpose(1, 2)
    V_new = V_new.view(B, -1, mha.num_heads, mha.d_k).transpose(1, 2)

    cache.update(K_new, V_new)
    K_full, V_full = cache.get()  # (B, h, cache_len, d_k)

    out, attn = mha.attention(Q, K_full, V_full)
    out = out.transpose(1, 2).contiguous().view(B, -1, mha.d_model)
    out = mha.W_o(out)
    return out
