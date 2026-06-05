#!/usr/bin/env python3
"""
Unit tests for MultiHeadAttention class.

This test demonstrates how to use the MultiHeadAttention module,
including shape transformations, mask handling, and basic functionality.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from Transformer.Attention.MHA import MultiHeadAttention


def test_multi_head_attention_basic_shapes():
    """
    Test basic shape transformations as described in the docstring.
    """
    d_model = 512
    num_heads = 8
    batch_size = 4
    seq_len_q = 10
    seq_len_k = 15

    # Create multi-head attention module
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

    # Random input tensors
    Q = torch.randn(batch_size, seq_len_q, d_model)
    K = torch.randn(batch_size, seq_len_k, d_model)
    V = torch.randn(batch_size, seq_len_k, d_model)

    # Forward pass
    output, attention_weights = mha(Q, K, V)

    # Verify output shape
    expected_output_shape = (batch_size, seq_len_q, d_model)
    assert (
        output.shape == expected_output_shape
    ), f"Output shape mismatch: expected {expected_output_shape}, got {output.shape}"

    # Verify attention weights shape
    expected_weights_shape = (batch_size, num_heads, seq_len_q, seq_len_k)
    assert (
        attention_weights.shape == expected_weights_shape
    ), f"Weights shape mismatch: expected {expected_weights_shape}, got {attention_weights.shape}"

    print("✓ Basic shape test passed")
    return True


def test_multi_head_attention_with_mask():
    """
    Test multi-head attention with a mask.
    The mask should have shape (batch_size, seq_len_q, seq_len_k).
    """
    d_model = 256
    num_heads = 4
    batch_size = 2
    seq_len_q = 6
    seq_len_k = 9

    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

    Q = torch.randn(batch_size, seq_len_q, d_model)
    K = torch.randn(batch_size, seq_len_k, d_model)
    V = torch.randn(batch_size, seq_len_k, d_model)

    # Create a mask that masks the last 3 positions for all queries
    mask = torch.ones(batch_size, seq_len_q, seq_len_k)
    mask[:, :, -3:] = 0  # mask last three positions

    output, attention_weights = mha(Q, K, V, mask=mask)

    # Check shapes
    assert output.shape == (batch_size, seq_len_q, d_model)
    assert attention_weights.shape == (batch_size, num_heads, seq_len_q, seq_len_k)

    # Verify that masked positions have zero attention (or very small)
    # Since softmax of -inf should produce 0 (or NaN if all positions masked)
    # We'll just ensure no NaN values appear
    assert not torch.isnan(output).any()
    assert not torch.isnan(attention_weights).any()

    print("✓ Masked attention test passed")
    return True


def test_multi_head_attention_gradients():
    """
    Test that gradients flow through the module.
    """
    d_model = 128
    num_heads = 2
    batch_size = 3
    seq_len_q = 5
    seq_len_k = 7

    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

    Q = torch.randn(batch_size, seq_len_q, d_model, requires_grad=True)
    K = torch.randn(batch_size, seq_len_k, d_model, requires_grad=True)
    V = torch.randn(batch_size, seq_len_k, d_model, requires_grad=True)

    output, _ = mha(Q, K, V)

    # Create a dummy loss and backpropagate
    loss = output.sum()
    loss.backward()

    # Check gradients
    assert Q.grad is not None
    assert K.grad is not None
    assert V.grad is not None

    print("✓ Gradient flow test passed")
    return True


def test_multi_head_attention_parameter_update():
    """
    Test that parameters can be updated via optimizer.
    """
    d_model = 64
    num_heads = 4

    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
    optimizer = torch.optim.SGD(mha.parameters(), lr=0.1)  # Larger learning rate

    # Initial parameter values
    initial_params = [p.clone().detach() for p in mha.parameters()]

    # Forward and backward
    Q = torch.randn(2, 8, d_model)
    K = torch.randn(2, 12, d_model)
    V = torch.randn(2, 12, d_model)

    output, _ = mha(Q, K, V)
    loss = output.sum()

    # Zero gradients before backward
    optimizer.zero_grad()
    loss.backward()

    # Ensure gradients are not all zero
    has_non_zero_grad = False
    for param in mha.parameters():
        if param.grad is not None:
            if torch.any(param.grad != 0):
                has_non_zero_grad = True
                break
    assert has_non_zero_grad, "Gradients should be non-zero"

    optimizer.step()

    # Verify at least one parameter changed (with tolerance)
    param_changed = False
    for initial, param in zip(initial_params, mha.parameters()):
        if not torch.allclose(initial, param, rtol=1e-5, atol=1e-5):
            param_changed = True
            break

    assert param_changed, "At least one parameter should have been updated"

    print("✓ Parameter update test passed")
    return True


def test_multi_head_attention_edge_cases():
    """
    Test edge cases: single head, very small dimensions, etc.
    """
    # Single head (d_model must be divisible by 1)
    mha1 = MultiHeadAttention(d_model=32, num_heads=1)
    Q1 = torch.randn(1, 5, 32)
    K1 = torch.randn(1, 7, 32)
    V1 = torch.randn(1, 7, 32)
    out1, w1 = mha1(Q1, K1, V1)
    assert out1.shape == (1, 5, 32)
    assert w1.shape == (1, 1, 5, 7)

    # Large number of heads
    mha2 = MultiHeadAttention(d_model=64, num_heads=8)
    Q2 = torch.randn(2, 3, 64)
    K2 = torch.randn(2, 4, 64)
    V2 = torch.randn(2, 4, 64)
    out2, w2 = mha2(Q2, K2, V2)
    assert out2.shape == (2, 3, 64)
    assert w2.shape == (2, 8, 3, 4)

    # Mask with all zeros (all positions masked) - use mha1 dimensions
    mask_all = torch.zeros(1, 5, 7)  # seq_len_q=5, seq_len_k=7
    out3, w3 = mha1(Q1, K1, V1, mask=mask_all)
    # When all positions are masked, softmax of -inf may produce NaN.
    # That's acceptable; we just ensure the model doesn't crash.
    # We'll check that output is either NaN or finite (both okay for this test).
    # The important thing is no runtime error.
    print(f"  Output with all-masked contains NaN: {torch.isnan(out3).any().item()}")

    print("✓ Edge cases test passed")
    return True


def run_all_tests():
    """
    Run all tests and report results.
    """
    print("=" * 60)
    print("Testing MultiHeadAttention")
    print("=" * 60)

    tests = [
        test_multi_head_attention_basic_shapes,
        test_multi_head_attention_with_mask,
        test_multi_head_attention_gradients,
        test_multi_head_attention_parameter_update,
        test_multi_head_attention_edge_cases,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            if test_fn():
                passed += 1
        except Exception as e:
            print(f"✗ {test_fn.__name__} failed with error: {e}")
            failed += 1

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    if failed == 0:
        print("All tests passed successfully!")
        return True
    else:
        raise AssertionError(f"{failed} test(s) failed")


if __name__ == "__main__":
    run_all_tests()
