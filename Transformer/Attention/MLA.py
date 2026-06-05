from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from Transformer.Embedding.RoPE import RotaryEmbedding as RoPE


class MultiHeadLatentAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rope_base: float = 10000.0,
        bias: bool = False,
    ):
        super().__init__()
        assert d_model > 0
        assert num_heads > 0
        assert qk_rope_head_dim % 2 == 0, "RoPE head dimension must be even"

        self.d_model = d_model
        self.num_heads = num_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim

        # Query low-rank compression: x-> c^Q -> [q_nope,q_rope]
        self.W_dq = nn.Linear(d_model, q_lora_rank, bias=bias)  # Down projection for Q
        self.W_uq_nope = nn.Linear(
            q_lora_rank, num_heads * qk_nope_head_dim, bias=bias
        )  # Up projection for Q_nope
        self.W_uq_rope = nn.Linear(
            q_lora_rank, num_heads * qk_rope_head_dim, bias=bias
        )  # Up projection for Q_rope

        # Joint KV low-rank compression: x-> c^KV -> [k_nope, v]
        self.W_dkv = nn.Linear(
            d_model, kv_lora_rank, bias=bias
        )  # Down projection for K,V
        self.W_uk_nope = nn.Linear(
            kv_lora_rank, num_heads * qk_nope_head_dim, bias=bias
        )  # Up projection for K_nope
        self.W_uv = nn.Linear(
            kv_lora_rank, num_heads * v_head_dim, bias=bias
        )  # Up projection for V

        # Decoupled shared key that carries RoPE
        # Shared across heads before broadcasting, so dimension is qk_rope_head_dim (not multiplied by num_heads)
        self.W_k_rope = nn.Linear(
            d_model, qk_rope_head_dim, bias=bias
        )  # Linear projection for shared K_rope

        # Output projection
        self.W_o = nn.Linear(
            num_heads * v_head_dim, d_model, bias=bias
        )  # Final output projection

        self.RoPE = RoPE(dim=qk_rope_head_dim, base=rope_base)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
    ):
        """
        Forward pass for Multi-Head Latent Attention.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_model)
            mask (torch.Tensor, optional): Attention mask.
                can be shaped (batch_size, seq_len, seq_len) or broadcastable to (batch_size, num_heads, seq_len, seq_len).
                Positions with 0 will be masked out. Defaults to None.
            positions (torch.Tensor, optional): Token positional embeddings.
                Should be of shape (seq_len,) or (batch_size, seq_len)
                if None, use [0, 1, ..., seq_len-1] as positions. Defaults to None.
        """
        batch_size, seq_len, _ = x.size()
        if positions is None:
            positions = torch.arange(seq_len, device=x.device)

        # ---------------------------------
        # 1. Low-rank queries
        # ---------------------------------
        c_q = self.W_dq(x)  # (batch_size, seq_len, q_lora_rank)

        q_nope = self.W_uq_nope(
            c_q
        )  # (batch_size, seq_len, num_heads * qk_nope_head_dim)
        q_rope = self.W_uq_rope(
            c_q
        )  # (batch_size, seq_len, num_heads * qk_rope_head_dim)

        q_nope = q_nope.view(
            batch_size, seq_len, self.num_heads, self.qk_nope_head_dim
        ).transpose(1, 2)
        q_rope = q_rope.view(
            batch_size, seq_len, self.num_heads, self.qk_rope_head_dim
        ).transpose(1, 2)

        # Apple RoPE only to the decoupled rope part
        q_rope = self.RoPE(
            q_rope, positions
        )  # (batch_size, num_heads, seq_len, qk_rope_head_dim)

        # ---------------------------------
        # 2. Joint low-rank keys and values
        # ---------------------------------
        c_kv = self.W_dkv(x)  # (batch_size, seq_len, kv_lora_rank)

        k_nope = self.W_uk_nope(
            c_kv
        )  # (batch_size, seq_len, num_heads * qk_nope_head_dim)
        v = self.W_uv(c_kv)  # (batch_size, seq_len, num_heads * v_head_dim)

        k_nope = k_nope.view(
            batch_size, seq_len, self.num_heads, self.qk_nope_head_dim
        ).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.v_head_dim).transpose(1, 2)

        # ----------------------------------
        # 3. Decoupled shared rope key
        # ----------------------------------
        k_rope_shared = self.W_k_rope(x)  # (batch_size, seq_len, qk_rope_head_dim)
        k_rope_shared = self.RoPE(
            k_rope_shared, positions
        )  # (batch_size, seq_len, qk_rope_head_dim)

        # Shared key -> broadcast to all heads
        k_rope = k_rope_shared.unsqueeze(1).expand(
            batch_size, self.num_heads, seq_len, self.qk_rope_head_dim
        )  # (batch_size, num_heads, seq_len, qk_rope_head_dim)

        # ----------------------------------
        # 4. Concatenate content + rope channels
        # ----------------------------------
        q = torch.cat(
            [q_nope, q_rope], dim=-1
        )  # (batch_size, num_heads, seq_len, qk_head_dim)
        k = torch.cat(
            [k_nope, k_rope], dim=-1
        )  # (batch_size, num_heads, seq_len, qk_head_dim)

        # ----------------------------------
        # 5. Scaled dot-product attention
        # ----------------------------------
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(
            self.qk_head_dim
        )  # (batch_size, num_heads, seq_len, seq_len)
        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (batch_size, 1, seq_len, seq_len)
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)  # (batch_size, num_heads, seq_len, seq_len)
        out = torch.matmul(attn, v)  # (batch_size, num_heads, seq_len, v_head_dim)

        # ----------------------------------
        # 6. Merge heads and output projection
        # ----------------------------------
        out = (
            out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.num_heads * self.v_head_dim)
        )  # (batch_size, seq_len, num_heads * v_head_dim)
        out = self.W_o(out)  # (batch_size, seq_len, d_model)

        return out, attn


@dataclass
class MLAKVCache:
    """
    Optimized cache format:
    - c_kv: compressed latent cache
    - k_rope: decoupled shared rope key cache
    - positions: cached token positions
    """

    c_kv: torch.Tensor  # (batch_size, cache_len, kv_lora_rank)
    k_rope: torch.Tensor  # (batch_size, cache_len, qk_rope_head_dim)
    positions: torch.Tensor  # (batch_size, cache_len) or (cache_len,)


class MLAOptimizedForKVCache(MultiHeadLatentAttention):
    """
    Decode-optimized version of MLA with:
    - compressed KV cache (c_kv) that can be projected to K,V on the fly
    - decoupled shared rope key cache (k_rope) that can be reused across heads
        during decoding, avoiding redundant projections and RoPE applications.
    - matrix absorption on the NOPE path to further reduce cache size and speed up projection during decoding.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Keep parent parameters as-is.
        # We will REUSE W_uk_nope and W_uv for on-the-fly projection during decoding algebraically,
        # rather than introducing separate new trainable parameters.

    def init_cache(
        self,
        batch_size: int,
        max_cache_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> MLAKVCache:
        return MLAKVCache(
            c_kv=torch.zeros(
                batch_size, max_cache_len, self.kv_lora_rank, device=device, dtype=dtype
            ),
            k_rope=torch.zeros(
                batch_size,
                max_cache_len,
                self.qk_rope_head_dim,
                device=device,
                dtype=dtype,
            ),
            positions=torch.zeros(
                batch_size, max_cache_len, device=device, dtype=torch.long
            ),
        )

    def _project_queries_for_decode(self, x_t: torch.Tensor, positions_t: torch.Tensor):
        """
        For decoding at time step t, we only need to compute the query for the current token.
        We can reuse the same W_uq_nope and W_uq_rope projections since they are linear.

        Args:
            x_t: (batch_size, 1, d_model) - input for current time step
            positions_t: (batch_size, 1) or (1,) or scalar-tensor

        Returns:
            q_latent: (batch_size, num_heads, 1, kv_lora_rank) - low-rank query representation before up-projection
            q_rope: (batch_size, num_heads, 1, qk_rope_head_dim) - RoPE query for current token
        """
        batch_size, seq_len, _ = x_t.shape
        assert seq_len == 1, "decode step expects a single token"

        c_q = self.W_dq(x_t)  # (batch_size, 1, q_lora_rank)
        q_nope = (
            self.W_uq_nope(c_q)
            .view(batch_size, 1, self.num_heads, self.qk_nope_head_dim)
            .transpose(1, 2)
        )  # (batch_size, num_heads, 1, qk_nope_head_dim)
        q_rope = (
            self.W_uq_rope(c_q)
            .view(batch_size, 1, self.num_heads, self.qk_rope_head_dim)
            .transpose(1, 2)
        )  # (batch_size, num_heads, 1, qk_rope_head_dim)
        q_rope = self.RoPE(
            q_rope, positions_t
        )  # (batch_size, num_heads, 1, qk_rope_head_dim)

        # W_uk_nope.weight: (num_heads * qk_nope_head_dim, kv_lora_rank)
        Wk = self.W_uk_nope.weight.view(
            self.num_heads, self.qk_nope_head_dim, self.kv_lora_rank
        )  # (num_heads, qk_nope_head_dim, kv_lora_rank)

        # q_latent_h = q_nope_h @ Wk_h
        # q_nope: (batch_size, num_heads, 1, qk_nope_head_dim)
        # Wk: (num_heads, qk_nope_head_dim, kv_lora_rank)
        # -> q_latent: (batch_size, num_heads, 1, kv_lora_rank)
        q_latent = torch.einsum(
            "bhnd,hdr->bhnr", q_nope, Wk
        )  # (batch_size, num_heads, 1, kv_lora_rank)
        return q_latent, q_rope

    def _append_to_cache(
        self,
        cache: MLAKVCache,
        c_kv_t: torch.Tensor,
        k_rope_t: torch.Tensor,
        positions_t: torch.Tensor,
    ) -> MLAKVCache:
        """
        Append new KV representations for the current time step to the cache.

        Args:
            cache: existing cache
            c_kv_t: (batch_size, 1, kv_lora_rank) - compressed KV representation for current token
            k_rope_t: (batch_size, 1, qk_rope_head_dim) - decoupled shared rope key for current token
            positions_t: (batch_size, 1) or (1,) or scalar-tensor - position of current token
        """
        cache.c_kv = torch.cat(
            [cache.c_kv, c_kv_t], dim=1
        )  # Append along sequence dimension
        cache.k_rope = torch.cat([cache.k_rope, k_rope_t], dim=1)
        cache.positions = torch.cat([cache.positions, positions_t.long()], dim=1)
        return cache

    def prefill_cache(
        self, x: torch.Tensor, positions: Optional[torch.Tensor] = None
    ) -> MLAKVCache:
        """
        Build optimized cache from a prompt sequence before decoding.
        Args:
            x: (batch_size, seq_len, d_model) - input prompt sequence
            positions: (seq_len,) or (batch_size, seq_len) or None - token positions
        """
        batch_size, seq_len, _ = x.shape
        if positions is None:
            positions = (
                torch.arange(seq_len, device=x.device)
                .unsqueeze(0)
                .expand(batch_size, seq_len)
            )
        elif positions.dim() == 1:
            positions = positions.unsqueeze(0).expand(batch_size, seq_len)

        c_kv = self.W_dkv(x)  # (batch_size, seq_len, kv_lora_rank)
        k_rope = self.W_k_rope(x)  # (batch_size, seq_len, qk_rope_head_dim)
        k_rope = self.RoPE(k_rope, positions)  # (batch_size, seq_len, qk_rope_head_dim)

        return MLAKVCache(c_kv=c_kv, k_rope=k_rope, positions=positions.long())

    def decode_step(
        self,
        x_t: torch.Tensor,
        cache: MLAKVCache,
        position_t: torch.Tensor,
        return_attn: bool = False,
    ):
        """
        Perform a single decoding step.
        Args:
            x_t: (batch_size, 1, d_model) - input for current time step
            cache:
                c_kv: (batch_size, cache_len, kv_lora_rank) - compressed KV cache
                k_rope: (batch_size, cache_len, qk_rope_head_dim) - decoupled shared rope key cache
            positions_t: (batch_size, 1) or (1,) or scalar-tensor - position of current token
            return_attn: whether to return attention weights for analysis/debugging

        Returns:
            out_t: (batch_size, 1, d_model) - output for current time step
            cache: updated cache with new KV representations appended
            attn (optional): (batch_size, num_heads, 1, cache_len_new) - attention weights after appending current step to cache
        """
        batch_size, seq_len, _ = x_t.shape
        assert seq_len == 1, "decode step expects exactly one new token"

        if position_t.dim() == 0:
            positions_t = position_t.view(1, 1).expand(batch_size, 1)  # (batch_size, 1)
        elif position_t.dim() == 1:
            if position_t.numel() == 1:
                position_t = position_t.view(1, 1).expand(
                    batch_size, 1
                )  # (batch_size, 1)
            else:
                position_t = position_t.view(batch_size, 1)  # (batch_size, 1)

        # 1. Project query for current token
        q_latent, q_rope = self._project_queries_for_decode(x_t, position_t)
        # q_latent: (batch_size, num_heads, 1, kv_lora_rank)
        # q_rope: (batch_size, num_heads, 1, qk_rope_head_dim)

        # 2. On-the-fly project keys and values from compressed cache
        c_kv_t = self.W_dkv(x_t)  # (batch_size, 1, kv_lora_rank)
        k_rope_t = self.W_k_rope(x_t)  # (batch_size, 1, qk_rope_head_dim)
        k_rope_t = self.RoPE(k_rope_t, position_t)

        cache = self._append_to_cache(cache, c_kv_t, k_rope_t, position_t)

        # 3. reconstruct K,V from cache
        seq_len_cache = cache.c_kv.size(1)
        c_kv_all = cache.c_kv  # (batch_size, seq_len_cache, kv_lora_rank)
        k_rope_all = cache.k_rope.unsqueeze(1).expand(
            batch_size, self.num_heads, seq_len_cache, self.qk_rope_head_dim
        )  # (batch_size, num_heads, seq_len_cache, qk_rope_head_dim)

        # 4. NOPE score in latent space: q_latent @ (c_kv_all projected to K_nope)
        # q_latent: (batch_size, num_heads, 1, kv_lora_rank)
        # c_kv_all: (batch_size, seq_len_cache, kv_lora_rank)
        score_nope = torch.einsum(
            "bhnr,btr->bhnt", q_latent, c_kv_all
        )  # (batch_size, num_heads, 1, seq_len_cache)

        # 5. RoPE score on decoupled path: q_rope @ k_rope_all
        # q_rope: (batch_size, num_heads, 1, qk_rope_head_dim)
        # k_rope_all: (batch_size, num_heads, seq_len_cache, qk_rope_head_dim)
        score_rope = torch.matmul(
            q_rope, k_rope_all.transpose(-2, -1)
        )  # (batch_size, num_heads, 1, seq_len_cache)

        # 6. combined scores
        scores = (score_nope + score_rope) / math.sqrt(
            self.qk_head_dim
        )  # (batch_size, num_heads, 1, seq_len_cache)

        attn = F.softmax(scores, dim=-1)  # (batch_size, num_heads, 1, seq_len_cache)

        # 7. aggregate in latent space first:
        # z_h = attn_h @ c_kv_all
        # attn: (batch_size, num_heads, 1, seq_len_cache)
        # c_kv_all: (batch_size, seq_len_cache, kv_lora_rank)
        # -> z: (batch_size, num_heads, 1, kv_lora_rank)
        z = torch.einsum(
            "bhnt,btr->bhnr", attn, c_kv_all
        )  # (batch_size, num_heads, 1, kv_lora_rank)

        # 8. latent -> value space per head using W_uv
        # W_uv.weight: (num_heads * v_head_dim, kv_lora_rank) -> (num_heads, v_head_dim, kv_lora_rank
        Wv = self.W_uv.weight.view(
            self.num_heads, self.v_head_dim, self.kv_lora_rank
        )  # (num_heads, v_head_dim, kv_lora_rank)

        # out_heads[b,h,n,dv] = z[b,h,n,r] @ Wv[h,dv,r]
        out_heads = torch.einsum(
            "bhnr,hdr->bhnd", z, Wv
        )  # (batch_size, num_heads, 1, v_head_dim)

        # 9. Merge heads and output projection
        out_t = (
            out_heads.transpose(1, 2)
            .contiguous()
            .view(batch_size, 1, self.num_heads * self.v_head_dim)
        )  # (batch_size, 1, num_heads * v_head_dim)
        out_t = self.W_o(out_t)  # (batch_size, 1, d_model)

        if return_attn:
            return out_t, cache, attn
        else:
            return out_t, cache
