"""
标准前馈网络 (Feed-Forward Network)。

Transformer 的 FFN 子层: 两层 Linear 中间夹一个激活函数。
d_model → d_ff (升维, 通常 4x) → 激活 → d_model (降回)
"""
import torch
import torch.nn as nn


class FeedForwardNetwork(nn.Module):
    """
    标准 2 层 FFN: fc1 → activation → dropout → fc2 → dropout。

    形状流: (B, T, d_model) → (B, T, d_ff) → (B, T, d_model)
    参数量: 2 × d_model × d_ff (不计 bias 约为 8 × d_model²)

    SwiGLU 等更复杂的门控 FFN 请见 SwigLU.py。
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        bias: bool = True,
        dropout: float = 0.0,
        activation: str = "gelu",
    ):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "silu":
            self.activation = nn.SiLU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x
