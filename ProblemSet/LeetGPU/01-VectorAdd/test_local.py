"""本地离线自检 —— 本地没有 CUDA，跑不了真 kernel。

它能做三件事：
  1. 复刻 LeetGPU 的功能测试用例规模，验证"算法/边界"层面的逻辑（用纯 Python 参考实现）
  2. 检查你在 CUDA 里写 grid 配置时的整数运算：覆盖性、最小性、int 溢出
  3. 校验 float4 向量化切分（n4 + tail == N，且 tail 落在 [0, 3]）

它做不到的事：验证 CUDA 语法、shared memory 用法、真实数值精度、性能。
那些必须贴到 https://leetgpu.com/challenges/vector-addition 上跑。

跑法：  python3 test_local.py
"""

import sys
from local_ref import vector_add

TPB = 256  # threads per block，和 solve() 里保持一致

FAIL = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    if not cond:
        FAIL.append(name)
    print(f"[{tag}] {name}" + (f"  -- {detail}" if detail else ""))


# --- 1. grid 配置的整数运算 ------------------------------------------------

def test_grid_coverage():
    """grid 必须至少覆盖 N 个线程，且不多开一个整 block（最小性）。"""
    cases = [0, 1, 2, 255, 256, 257, 1000, 25000000, 100000000]
    for N in cases:
        blocks = (N + TPB - 1) // TPB
        covered = blocks * TPB
        # 覆盖性：最后一个线程下标 >= N-1
        ok_cover = (N == 0) or (covered - 1 >= N - 1)
        # 最小性：去掉一个 block 就覆盖不满
        ok_minimal = (N == 0) or (blocks == 0) or ((blocks - 1) * TPB < N)
        check(
            f"grid coverage N={N}",
            ok_cover and ok_minimal,
            f"blocks={blocks}, covered={covered}",
        )


def test_int_overflow():
    """N 上限 1e8 时，idx 的最大值必须还在 int32 范围内。"""
    N = 100_000_000
    blocks = (N + TPB - 1) // TPB
    max_idx = blocks * TPB - 1
    check(
        "int32 no overflow at N=1e8",
        max_idx < 2**31,
        f"max_idx={max_idx}, int32max={2**31 - 1}",
    )
    # 反例教学：如果用 int 存 blockIdx.x * blockDim.x * ... 之类，
    # 一旦乘积超过 2^31 就会静默回绕。这里留个断言提醒。
    check(
        "gridDim.x fits in int32 (CUDA 限制 2^31-1)",
        blocks <= 2**31 - 1,
        f"blocks={blocks}",
    )


def test_grid_stride_mapping():
    """grid-stride loop 的等价性：固定 block 数时，覆盖集合必须恰好是 [0, N)。"""
    N = 1000
    blocks, tpb = 4, 256
    stride = blocks * tpb
    seen = set()
    for i in range(tpb * blocks):
        # 单个线程的循环：起点 i，步长 stride
        j = i
        while j < N:
            seen.add(j)
            j += stride
    check(
        "grid-stride covers [0, N) exactly",
        seen == set(range(N)),
        f"|seen|={len(seen)}, N={N}",
    )


def test_float4_split():
    """向量化切分：n4 * 4 + tail == N，tail in [0,3]，且尾部起点正确。"""
    for N in [0, 1, 2, 3, 4, 5, 7, 8, 25000000, 25000001, 99999999]:
        n4, tail = N // 4, N % 4
        start = n4 * 4
        check(
            f"float4 split N={N}",
            n4 * 4 + tail == N and 0 <= tail <= 3 and start + tail == N,
            f"n4={n4}, tail={tail}, tail_start={start}",
        )


# --- 2. 数值/算法对拍（复刻 LeetGPU 的功能测试用例） ----------------------

def test_functional_cases():
    """复刻 challenge.py 里的 generate_functional_test 规模，逐例对拍。

    注意：本地算的是"逐元素相加"这个语义，不是 CUDA 本身。
    它能证明的是：你对题目的理解 + 边界分支设计没跑偏。
    """
    specs = [
        ("scalar_tail_1", [1.0], [2.0]),
        ("scalar_tail_2", [1.0, 2.0], [3.0, 4.0]),
        ("scalar_tail_3", [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]),
        ("basic_small", [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]),
        ("all_zeros", [0.0] * 16, [0.0] * 16),
        ("non_power_of_two", [1.0] * 30, [2.0] * 30),
        ("negative_numbers", [-1.0, -2.0, -3.0, -4.0], [-5.0, -6.0, -7.0, -8.0]),
        ("mixed_positive_negative", [1.0, -2.0, 3.0, -4.0], [-1.0, 2.0, -3.0, 4.0]),
        ("very_small_numbers", [1e-6, 1e-7, 1e-8, 1e-9], [1e-6, 1e-7, 1e-8, 1e-9]),
        ("large_numbers", [1e6, 1e7, -1e6, -1e7], [1e6, -1e7, -1e6, 1e7]),
    ]
    atol = rtol = 1e-5
    for name, a, b in specs:
        n = len(a)
        got = vector_add(a, b, n)
        want = [x + y for x, y in zip(a, b)]
        worst = max(
            (abs(g - w) / (abs(w) + 1e-12) if w != 0 else abs(g - w))
            for g, w in zip(got, want)
        )
        check(f"functional {name}", worst <= max(rtol, atol), f"worst_rel_err={worst:.3e}")


def test_boundary_semantics():
    """边界语义：多余线程绝不能写内存。用一个"看守缓冲区"来模拟。"""
    N = 1000
    blocks = (N + TPB - 1) // TPB
    total_threads = blocks * TPB
    guard = [0.0] * (total_threads + 16)  # 比 N 多留一段

    def naive_kernel_with_bound_check():
        for idx in range(total_threads):
            if idx < N:
                guard[idx] = 1.0

    naive_kernel_with_bound_check()
    check(
        "boundary: only idx < N touched",
        all(guard[i] == 1.0 for i in range(N)) and all(guard[i] == 0.0 for i in range(N, len(guard))),
        f"threads={total_threads}, N={N}, 多余线程={total_threads - N}",
    )


def test_random_sizes():
    """随机规模 + 非 2 的幂，模拟 LeetGPU 的随机用例。"""
    import random

    rnd = random.Random(20261015)
    for size in [32, 1000, 10000, 4095, 4097]:
        a = [rnd.uniform(-100.0, 100.0) for _ in range(size)]
        b = [rnd.uniform(-100.0, 100.0) for _ in range(size)]
        got = vector_add(a, b, size)
        want = [x + y for x, y in zip(a, b)]
        err = max(abs(g - w) for g, w in zip(got, want))
        check(f"random size={size}", err < 1e-3, f"max_abs_err={err:.3e}")


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]} | threadsPerBlock={TPB}")
    print("-" * 60)
    test_grid_coverage()
    test_int_overflow()
    test_grid_stride_mapping()
    test_float4_split()
    test_functional_cases()
    test_boundary_semantics()
    test_random_sizes()
    print("-" * 60)
    if FAIL:
        print(f"FAILED {len(FAIL)}: {FAIL}")
        sys.exit(1)
    print("全部通过（本地只验证逻辑；CUDA 正确性与性能请到 LeetGPU 提交验证）")
