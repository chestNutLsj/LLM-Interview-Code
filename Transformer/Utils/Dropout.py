from turtle import forward

import torch
import torch.nn as nn


class Dropout(nn.Module):
    def __init__(self, p: float = 0.5):
        super(Dropout, self).__init__()
        assert 0 <= p < 1, "Dropout probability must be in the range [0, 1)"
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x

        keep_prob = 1.0 - self.p
        # Create a mask with the same shape as x, where each element is 0 with probability p and 1 with probability (1-p)
        mask = (torch.rand_like(x) < keep_prob).to(x.dtype)
        # Scale the output to maintain the expected value
        return mask * x / keep_prob
