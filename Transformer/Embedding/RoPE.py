import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, "RoPE dimension must be even"
        self.dim = dim
        self.base = base

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _build_cos_sin(self, positions: torch.Tensor):
        # freqs: (..., dim/2)
        freqs = torch.einsum("...t,d->...td", positions.float(), self.inv_freq)
        # duplicate each frequency for even/odd channels
        emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        return cos, sin

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        x_rot = torch.stack((-x_odd, x_even), dim=-1)
        return x_rot.flatten(start_dim=-2)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cos, sin = self._build_cos_sin(positions)

        # make cos/sin broadcastable to x
        while cos.dim() < x.dim():
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)

        return x * cos + self.rotate_half(x) * sin


if __name__ == "__main__":
    # Simple test
    batch_size, num_heads, seq_len, dim = 1, 2, 2, 4
    x = torch.randn(batch_size, num_heads, seq_len, dim)
    positions = torch.arange(seq_len)
    rope = RotaryEmbedding(dim=dim)
    out = rope(x, positions)
    print("Input shape:", x.shape)  # (1, 2, 2, 4)
    print("Output shape:", out.shape)  # (1, 2, 2, 4)
