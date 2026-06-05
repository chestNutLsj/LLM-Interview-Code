import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """
    Layer Normalization is a normalization technique that normalizes the inputs across the features for each data point independently. It is commonly used in deep learning models to improve training stability and convergence. The LayerNorm class defined here implements this normalization technique.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
    ):
        """
        Args:
            dim (int): The number of features in the input tensor.
            eps (float): A small value added to the denominator for numerical stability. Default is 1e-5.
            elementwise_affine (bool): If True, this module has learnable per-element affine parameters initialized to ones (for weights) and zeros (for biases). Default is True.
            bias (bool): If True, include a bias term in the affine transformation. Default is True.
        """
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
            if bias:
                self.bias = nn.Parameter(torch.zeros(dim))
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            normalizes the input tensor x over the last dimension (features) and applies an optional affine transformation.
            Args:
                x (torch.Tensor): The input tensor of shape (batch_size, ..., dim).
            """
            mean = x.mean(dim=-1, keepdim=True)
            var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
            x_hat = (x - mean) / torch.sqrt(var + self.eps)

            if self.weight is not None:
                x_hat = x_hat * self.weight
            if self.bias is not None:
                x_hat = x_hat + self.bias

            return x_hat
