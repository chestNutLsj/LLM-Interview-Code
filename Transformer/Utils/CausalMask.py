import torch


def make_causal_mask(seq_len: int, device: None) -> torch.Tensor:
    """
    Create a causal mask for attention mechanism.

    Args:
        seq_len (int): The length of the sequence.
        device (torch.device): The device to place the mask on.

    Returns:
        torch.Tensor: The causal mask of shape (1, seq_len, seq_len).

    """

    mask = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))
    return mask.unsqueeze(0)  # (1, seq_len, seq_len) for broadcasting
