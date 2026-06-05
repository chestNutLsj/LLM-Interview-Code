import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    RMSNorm (Root Mean Square Normalization) is a normalization technique that normalizes the inputs based on the root mean square of the features. It is similar to Layer Normalization but does not include a bias term and only scales the normalized output by a learnable weight parameter. The RMSNorm class defined here implements this normalization technique.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ):
        """
        Args:
            dim (int): The number of features in the input tensor.
            eps (float): A small value added to the denominator for numerical stability. Default is 1e-5.
            elementwise_affine (bool): If True, this module has learnable per-element affine parameters initialized to ones (for weights). Default is True.
        """
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalizes the input tensor x over the last dimension (features) using the root mean square and applies an optional affine transformation.
        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, ..., dim).
        """
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x_hat = x / rms

        if self.weight is not None:
            x_hat = x_hat * self.weight

        return x_hat
