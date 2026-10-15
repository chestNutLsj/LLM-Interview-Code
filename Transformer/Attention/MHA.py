import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, mask=None):
        """
        Compute scaled dot-product attention.

        Args:
            Q (torch.Tensor): Query matrix of shape (batch_size, seq_len_q, d_k)
            K (torch.Tensor): Key matrix of shape (batch_size, seq_len_k, d_k)
            V (torch.Tensor): Value matrix of shape (batch_size, seq_len_k, d_v)
            mask (torch.Tensor, optional): Mask of shape (batch_size, seq_len_q, seq_len_k)
                where 0 indicates positions to mask. Defaults to None.

        Returns:
            output (torch.Tensor): Context vector of shape (batch_size, seq_len_q, d_v)
            attention_weights (torch.Tensor): Attention weights of shape (batch_size, seq_len_q, seq_len_k)
        """
        d_k = Q.size(-1)

        # (B, T_q, d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(
            torch.tensor(d_k, dtype=Q.dtype)
        )

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)  # (B, T_q, d_k)
        out = torch.matmul(attn, V)  # (B, T_q, d_v)

        return out, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        """
        Initialize multi-head attention module.

        Args:
            d_model (int): Total dimension of the model (must be divisible by num_heads)
            num_heads (int): Number of attention heads
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads

        # Define linear layers for Q, K, V and output
        self.W_q = nn.Linear(d_model, d_model)  # Linear projection for queries
        self.W_k = nn.Linear(d_model, d_model)  # Linear projection for keys
        self.W_v = nn.Linear(d_model, d_model)  # Linear projection for values
        self.W_o = nn.Linear(d_model, d_model)  # Final output projection

        # Instantiate the scaled dot-product attention module
        self.attention = ScaledDotProductAttention()

    def forward(self, Q, K, V, mask=None):
        """
        Compute multi-head attention.

        Shape transformations:
          Input Q: (batch_size, seq_len_q, d_model)
          Input K: (batch_size, seq_len_k, d_model)
          Input V: (batch_size, seq_len_k, d_model)

        After linear projections (W_q, W_k, W_v):
          Q_proj: (batch_size, seq_len_q, d_model)
          K_proj: (batch_size, seq_len_k, d_model)
          V_proj: (batch_size, seq_len_k, d_model)

        Reshape to multi-head:
          Q_heads: (batch_size, num_heads, seq_len_q, d_k)
          K_heads: (batch_size, num_heads, seq_len_k, d_k)
          V_heads: (batch_size, num_heads, seq_len_k, d_k)

        Scaled dot-product attention is applied per head.
          Attention output: (batch_size, num_heads, seq_len_q, d_k)
          Attention weights: (batch_size, num_heads, seq_len_q, seq_len_k)

        Concatenate heads and project:
          Output: (batch_size, seq_len_q, d_model)

        Args:
            Q (torch.Tensor): Query matrix of shape (batch_size, seq_len_q, d_model)
            K (torch.Tensor): Key matrix of shape (batch_size, seq_len_k, d_model)
            V (torch.Tensor): Value matrix of shape (batch_size, seq_len_k, d_model)
            mask (torch.Tensor, optional): Mask of shape (batch_size, seq_len_q, seq_len_k)
                where 0 indicates positions to mask. Defaults to None.

        Returns:
            output (torch.Tensor): Context vector of shape (batch_size, seq_len_q, d_model)
            attention_weights (torch.Tensor): Attention weights per head of shape
                (batch_size, num_heads, seq_len_q, seq_len_k)
        """
        batch_size = Q.size(0)

        # Linear projections
        Q = self.W_q(Q)  # (B, T_q, d_model)
        K = self.W_k(K)  # (B, T_k, d_model)
        V = self.W_v(V)  # (B, T_k, d_model)

        # Reshape for multi-head: split into heads
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Apply mask — only add head dim for 3D masks (B, T_q, T_k),
        # 4D masks (B, 1, T_q, T_k) pass through unchanged.
        # 5D mask on 4D scores causes silent errors in masked_fill.
        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)

        # Scaled dot-product attention per head
        attn_out, attn_weights = self.attention(Q, K, V, mask)

        # Concatenate heads: (B, num_heads, T_q, d_k) -> (B, T_q, d_model)
        attn_out = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.num_heads * self.d_k)
        )

        # Final linear projection
        out = self.W_o(attn_out)

        return out, attn_weights
