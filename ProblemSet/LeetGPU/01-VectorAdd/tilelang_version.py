"""第 1 题 Vector Addition —— TileLang 版本

TileLang 是"块级 DSL"再往上走一层：连 tl.arange 这种"块内元素编号"
都不用你写，你只描述**块级的数据搬运和计算**，线程映射由编译器做。

⚠️ LeetGPU 不支持 TileLang（它的语言标签页是 CUDA / Triton / PyTorch /
JAX / Mojo / CuTe DSL，没有 TileLang）。所以这份代码只能在有 NVIDIA GPU
的机器上本地跑：

    pip install tilelang        # 需要 CUDA toolkit + NVIDIA GPU
    python tilelang_version.py

在 Mac 上装了也没用：TileLang 的编译后端只生成 CUDA/HIP 代码。
"""

# ----------------------------------------------------------------------
# 版本 A：最朴素的写法（和 CUDA 的"一线程一元素"逻辑最接近）
#
# 要点：
#   - 所有逻辑必须在 with T.Kernel(...) 作用域内
#   - T.Kernel(grid_x, threads=N) 的返回值 bx 就是 CUDA 的 blockIdx.x
#   - T.Parallel(...) 里的循环体是**块级**代码：它描述的是一整个 block
#     要做的事，编译器负责摊到 threads 个线程上
#   - 边界检查是编译器自动插入的（见下面生成代码的讨论）
# ----------------------------------------------------------------------

import tilelang
import tilelang.language as T


def elementwise_add(N, threads=256, dtype=T.float32):
    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),
        B: T.Tensor((N,), dtype),
        C: T.Tensor((N,), dtype),
    ):
        # grid 只写"多少个块"，threads 写在 T.Kernel 参数里
        with T.Kernel(T.ceildiv(N, threads), threads=threads) as (bx,):
            for i in T.Parallel(threads):
                # 注意：这里没有 threadIdx！
                # i 是"块内第 i 个位置"，不是"第 i 号线程"。
                # 编译器会把它映射成 threadIdx.x（或 threadIdx.x + 展开的寄存器循环）
                C[bx * threads + i] = A[bx * threads + i] + B[bx * threads + i]

    return main


# ----------------------------------------------------------------------
# 版本 B：显式告诉编译器"每线程处理几个元素"
#
# 为什么需要这个：TileLang 文档里有个反直觉的例子——你写 256 线程，
# 编译器为了向量化，可能让**每个线程处理 8 个元素**，结果只有 32 个线程
# 真正有活干，另外 224 个空转（launch 配置仍是 256 线程）。
# 显式写出 num_per_thread 能"引导"它的代码生成，避免这种浪费。
#
# 这是 TileLang 和 Triton 的一个重要差异：
#   Triton 里 BLOCK_SIZE 就是"整个块处理多少元素"，向量化由编译器决定，
#   你不用管；TileLang 里 block 内元素数 = threads × num_per_thread，
#   两个旋钮分开，控制更细但也更容易写出低于预期的配置。
# ----------------------------------------------------------------------


def elementwise_add_tuned(N, threads=256, num_per_thread=4, dtype=T.float32):
    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),
        B: T.Tensor((N,), dtype),
        C: T.Tensor((N,), dtype),
    ):
        with T.Kernel(T.ceildiv(N, threads * num_per_thread), threads=threads) as (bx,):
            # i 遍历"哪个线程"，j 遍历"该线程的第几个元素"
            for i, j in T.Parallel(threads, num_per_thread):
                offsets = (bx * threads + i) * num_per_thread
                C[offsets + j] = A[offsets + j] + B[offsets + j]

    return main


# ----------------------------------------------------------------------
# 版本 C：用 T.copy 显式表达"搬到寄存器再算"
#
# T.copy 也是块级操作（自动摊到线程，自动用 LDG.128/STG.128）。
# 这个写法最接近 CUDA 程序员的直觉：alloc fragment = 寄存器数组。
# ----------------------------------------------------------------------


def elementwise_add_registers(N, threads=256, num_per_thread=4, dtype=T.float32):
    block_elems = threads * num_per_thread

    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),
        B: T.Tensor((N,), dtype),
        C: T.Tensor((N,), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_elems), threads=threads) as (bx,):
            A_reg = T.alloc_fragment((block_elems,), dtype)
            B_reg = T.alloc_fragment((block_elems,), dtype)
            C_reg = T.alloc_fragment((block_elems,), dtype)

            start = bx * block_elems
            end = start + block_elems

            # LDG.128
            T.copy(A[start:end], A_reg)
            T.copy(B[start:end], B_reg)

            for i in T.Parallel(block_elems):
                C_reg[i] = A_reg[i] + B_reg[i]

            # STG.128
            T.copy(C_reg, C[start:end])

    return main


# ----------------------------------------------------------------------
# 编译和调用（需要 CUDA 环境）
# ----------------------------------------------------------------------
def run():
    import torch

    N = 1 << 20
    threads = 256
    num_per_thread = 4

    program = elementwise_add_tuned(N, threads=threads, num_per_thread=num_per_thread)
    kernel = tilelang.compile(program, out_idx=-1, target="cuda", execution_backend="cython")

    # 这是 TileLang 最香的一点：把生成的 CUDA 打出来看
    # print(kernel.get_kernel_source())

    A = torch.randn(N, device="cuda", dtype=torch.float32)
    B = torch.randn(N, device="cuda", dtype=torch.float32)
    C = kernel(A, B)  # out_idx=-1 表示最后一个参数是输出，函数直接返回它

    assert torch.allclose(C, A + B, atol=1e-5, rtol=1e-5)
    print("TileLang vector add OK")


if __name__ == "__main__":
    run()


# ======================================================================
# 三份代码的思维模型对照（这是面试真正会问的东西）
# ======================================================================
#
#                   CUDA                    Triton                TileLang
# 视角        线程级 thread-level      块级 block-level       块级 block-level
# 谁写索引    int idx = bx*bd+tx        tl.arange(0,BLOCK)     T.Parallel 循环变量
# 线程映射    你亲手算                 编译器决定             编译器决定
# 向量化      你手写 float4            编译器自动             编译器自动
# 边界        if (idx < N) 手写         mask=... 手写         编译器自动插入
# 共享内存    __shared__ 手写           tl.load 到"张量"        T.alloc_shared
# 编译期常量  constexpr / 模板          tl.constexpr           T.prim_func 闭包变量
# 看生成代码  看 SASS                  看 asm["ptx"]          get_kernel_source()
#
# 一句话总结三者的分工：
#   CUDA     = 你手动做所有优化，天花板最高，开发成本也最高
#   Triton   = 你定"块大小 + 算法结构"，编译器做线程映射和向量化
#   TileLang = 你定"块级数据流 + 流水线结构"，编译器做线程映射、向量化、
#              shared memory 分配、甚至 warp specialization
#
# 落到这道题上：因为它是纯带宽瓶颈，三者的性能上限几乎一样
# （都是打满显存带宽）。Triton/TileLang 的价值不在这道题，
# 而在 FlashAttention / GEMM / MoE 这类"手工调优要写几百行"的 kernel 上。
