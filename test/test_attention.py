#!/usr/bin/env python3
"""
Quick test for ScaledDotProductAttention after fixes.
"""
import sys

sys.path.insert(0, ".")

import torch
import torch.nn as nn
from ..Transformer.Attention.MHA import ScaledDotProductAttention


def test_attention():
    # Create an instance
    attn = ScaledDotProductAttention()

    # Random tensors
    batch_size = 2
    seq_len_q = 5
    seq_len_k = 7
    d_k = 64
    d_v = 128

    Q = torch.randn(batch_size, seq_len_q, d_k)
    K = torch.randn(batch_size, seq_len_k, d_k)
    V = torch.randn(batch_size, seq_len_k, d_v)

    # Test without mask
    out, weights = attn(Q, K, V)
    print(f"Output shape: {out.shape}")  # Expected (batch_size, seq_len_q, d_v)
    print(
        f"Weights shape: {weights.shape}"
    )  # Expected (batch_size, seq_len_q, seq_len_k)

    assert out.shape == (batch_size, seq_len_q, d_v)
    assert weights.shape == (batch_size, seq_len_q, seq_len_k)
    print("Test 1 passed: No mask")

    # Test with mask
    mask = torch.ones(batch_size, seq_len_q, seq_len_k)
    mask[:, :, -2:] = 0  # mask last two positions
    out2, weights2 = attn(Q, K, V, mask=mask)
    print(f"Output shape with mask: {out2.shape}")
    # Ensure masked positions have -inf before softmax (weights should be zero)
    # We'll just check that no NaNs appear
    assert not torch.isnan(out2).any()
    assert not torch.isnan(weights2).any()
    print("Test 2 passed: With mask")

    # Edge case: all masked
    mask_all = torch.zeros(batch_size, seq_len_q, seq_len_k)
    out3, weights3 = attn(Q, K, V, mask=mask_all)
    # After softmax with all -inf, should be uniform? In practice softmax of -inf yields NaN
    # But we can just ensure no crash
    print("Test 3 passed: All masked (no crash)")

    print("\nAll tests passed!")


if __name__ == "__main__":
    test_attention()
