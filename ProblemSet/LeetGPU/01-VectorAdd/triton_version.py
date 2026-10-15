"""第 1 题 Vector Addition —— Triton 版本

对照点：CUDA 是"线程视角"，Triton 是"块视角（block-level）"。
你不再写 threadIdx，而是写"一个长度为 BLOCK_SIZE 的向量运算"。

LeetGPU 支持 Triton，可以直接把 solve + kernel 贴到网页提交
（和 .cu 版本是同一道题，换个语言标签页）。

本地注意：这台 Mac 上没装 triton，也没 CUDA。装了也跑不了。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(a, b, c, n_elements, BLOCK_SIZE: tl.constexpr):
    # ------------------------------------------------------------------
    # 第 1 步：当前 program（≈ CUDA 的一个 block）负责哪些下标？
    #
    #   pid            ≈ blockIdx.x
    #   tl.arange(0, BLOCK_SIZE) ≈ 一个长度为 BLOCK_SIZE 的向量
    #                              内容 [0, 1, 2, ..., BLOCK_SIZE-1]
    #                              对应 CUDA 里的 threadIdx.x
    #
    # 注意：这是一个"向量"，不是循环。下面每一行都是对
    # BLOCK_SIZE 个元素同时操作，Triton 自己决定怎么摊到线程/warp 上。
    # ------------------------------------------------------------------
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # ------------------------------------------------------------------
    # 第 2 步：边界掩码 —— 这就是 CUDA 里的 if (idx < N)
    #
    # 区别：CUDA 里越界线程"不执行写"；Triton 里是"这一路被 mask 掉"。
    # 因为是向量语义，所以掩码也是一个长度为 BLOCK_SIZE 的 bool 向量。
    # ------------------------------------------------------------------
    mask = offsets < n_elements

    # ------------------------------------------------------------------
    # 第 3 步：带掩码的 load / 计算 / store
    #
    #   other=0.0 是给被 mask 掉的通道一个取值，避免读未定义内存。
    #   gmem 里的 a/b/c 是裸指针，Triton 的 [] 是"地址向量 + 掩码"的
    #   聚集/散射访存（gather/scatter），编译器再判断能否合并成
    #   128B 事务、能否向量化。
    # ------------------------------------------------------------------
    a_vals = tl.load(a + offsets, mask=mask, other=0.0)
    b_vals = tl.load(b + offsets, mask=mask, other=0.0)
    tl.store(c + offsets, a_vals + b_vals, mask=mask)


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, N: int):
    BLOCK_SIZE = 1024  # constexpr：编译期常量，会被写进生成的机器码

    # grid 是"程序（program）个数" = ceil(N / BLOCK_SIZE)
    # 相当于 CUDA 的 blocksPerGrid，但分母是"块内元素数"而不是"线程数"
    grid = (triton.cdiv(N, BLOCK_SIZE),)

    # 注意 launch 语法是 kernel[grid](args...)，不是 <<<>>>。
    # 括号里不传"每块多少线程"——那是 Triton 自己的事。
    vector_add_kernel[grid](a, b, c, N, BLOCK_SIZE)


# ----------------------------------------------------------------------
# 如果你想知道上面那段最终变成什么 CUDA 代码：
#
#   kernel = vector_add_kernel.warmup(
#       torch.empty(1, device="cuda"), torch.empty(1, device="cuda"),
#       torch.empty(1, device="cuda"), 1024, BLOCK_SIZE=1024,
#       grid=(1,),
#   )
#   print(kernel.asm["ttir"])   # Triton IR
#   print(kernel.asm["ptx"])    # 生成的 PTX
#
# 你会看到它把 offsets 拆成 threadIdx + 循环 + 128-bit 向量访存，
# 也就是说：你写的 3 行，编译器帮你补上了 reference.cu 里 v2 的
# float4 向量化逻辑。（这一点是 Triton 招人喜欢的核心原因）
# ----------------------------------------------------------------------


# 和 CUDA 版本的逐行映射：
#
#   CUDA                              Triton
#   ------------------------------    ---------------------------------
#   blockIdx.x                        tl.program_id(axis=0)
#   blockDim.x                        BLOCK_SIZE (constexpr)
#   threadIdx.x                       tl.arange(0, BLOCK_SIZE)
#   idx = bx*bd + tx                  offsets = pid*B + arange
#   if (idx < N)                      mask = offsets < n_elements
#   C[idx] = A[idx] + B[idx]          tl.store(c+offsets, ..., mask=mask)
#   <<<grid, block>>>                 kernel[grid](...)
#
# 消失的东西：threadIdx / 边界 if / float4 手工向量化 / 合并访存的操心
# 保留的东西：grid 大小怎么算、BLOCK_SIZE 怎么选（性能旋钮还在你手里）
