"""纯 Python 参考实现 —— 对应 LeetGPU Vector Addition 的 reference_impl。

本地没有 CUDA，但算法/边界是对拍得动的：把 CUDA kernel 的线程映射
按同样的方式在 Python 里"展开"，就能验证你的分支和下标算得对不对。

不依赖 numpy，用 float32 语义（struct 量化）模拟，保证和 GPU 上的
float32 加减结果可比。
"""

import struct


def f32(x: float) -> float:
    """把 Python float 夹到 IEEE-754 float32。"""
    return struct.unpack("f", struct.pack("f", x))[0]


def vector_add(A, B, N):
    """逐元素相加。语义等价于 reference_impl 里的 torch.add(A, B, out=C)。

    返回值是新建的 list，模拟"output buffer"。
    """
    assert len(A) == len(B) == N
    C = [0.0] * N
    for i in range(N):
        C[i] = f32(f32(A[i]) + f32(B[i]))
    return C
