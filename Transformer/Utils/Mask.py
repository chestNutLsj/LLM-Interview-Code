import torch


def make_causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """
    Create a causal mask for attention.

    Args:
        seq_len: sequence length
        device: torch device

    Returns:
        mask of shape (1, 1, seq_len, seq_len) — 4D for batch & head broadcasting
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)


def make_sliding_window_mask(seq_len: int, window_size: int) -> torch.Tensor:
    """
    因果滑动窗口 mask: token i 只能看到 (i - window_size, i] 范围内的 token。

    Args:
        seq_len: sequence length
        window_size: attention window size (set >= seq_len for pure causal)

    Returns:
        mask of shape (1, 1, seq_len, seq_len)
    """
    rows = torch.arange(seq_len)[:, None]
    cols = torch.arange(seq_len)[None, :]
    causal = cols <= rows
    window = (rows - cols) < window_size
    mask = causal & window
    return mask.unsqueeze(0).unsqueeze(0)
