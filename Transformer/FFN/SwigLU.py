import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """
    SwiGLU 激活 FFN: 用可学习的门控替代被动激活。

    标准 FFN:  fc1 → act → fc2              (2个矩阵)
    SwiGLU:    gate=SiLU(W_gate·x)          (3个矩阵, 门控机制)
               up=W_up·x
               out=W_down(gate * up)

    SiLU(x) = x * sigmoid(x), 自带平滑门控特性。
    """

    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.W_gate = nn.Linear(d_model, d_ff)
        self.W_up = nn.Linear(d_model, d_ff)
        self.W_down = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, d_model)
        gate = F.silu(self.W_gate(x))  # 门控值: 0~1 之间
        up = self.W_up(x)               # 内容值
        x = gate * up                   # 逐元素门控
        x = self.dropout(x)
        x = self.W_down(x)
        x = self.dropout(x)
        return x
