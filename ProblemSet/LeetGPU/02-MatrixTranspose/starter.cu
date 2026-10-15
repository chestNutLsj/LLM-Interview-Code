#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// 第 2 题：Matrix Transpose
//
// 和第 1 题的差别：这次光"映射对线程"不够了，你要处理访存模式。
//
//   input[row][col]  -> 地址 row * cols + col
//   output[col][row] -> 地址 col * rows + row
//
// 直接写法里，同一 warp 的 32 个线程 col 连续：
//   读 input ：地址连续    -> 合并 ✅
//   写 output：地址跨 rows -> 非合并 ❌（32 次事务干 1 次事务的活）
//
// 解法是引入 shared memory 做中转，让两次全局访存都合并。
//
// 【关键提醒，先读这段再动手】
//
// 网上的转置教程几乎都教你"转置着读 shared、再 padding 消除 bank conflict"。
// 那是绕远路：转置应该靠**写地址的映射**完成，而不是靠转置读 shared。
// 本目录 README 的"重要修正"一节里有模拟器算出的对照数据（8 倍差距）。
//
// 正确的推导方式：不要在坐标空间里 swap，直接把线性地址写出来。
//   input 是 rows × cols，output 是 cols × rows
//   -> output 的**列数是 rows**（这一步最容易搞错！）
//   -> 转置要求：input(in_r, in_c) 的值放到 output(in_c, in_r)
//   -> out_addr = in_c * rows + in_r
//
// 所以你要做的判断只有一句：
//   **warp 内 tx 连续变化时，out_addr 连续吗？**
//
// 你需要填三处：
//   (1) 把 input 的 tile 读进 shared memory（合并读）
//   (2) 一个 __syncthreads()（想想为什么必须有、以及不放在分支里的原因）
//   (3) 从 shared memory 读出来，写到转置后的地址
// ---------------------------------------------------------------------------

#define TILE_X 32
#define TILE_Y 8   // 每个 block 32×8 = 256 线程 = 8 个 warp，每个 warp 覆盖一整行

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    // 1KB，不需要 padding —— 前提是你用推荐写法（原位读 shared）
    __shared__ float tile[TILE_Y][TILE_X];

    int tx = threadIdx.x;   // 0..31
    int ty = threadIdx.y;   // 0..7

    // 这个 block 负责 input 的哪一块
    int in_col0 = blockIdx.x * TILE_X;
    int in_row0 = blockIdx.y * TILE_Y;

    int in_r = in_row0 + ty;   // input 的行
    int in_c = in_col0 + tx;   // input 的列

    // TODO(1): 边界判断 + 把 input[in_r * cols + in_c] 读进 tile[ty][tx]

    // TODO(2): 这里需要一个 __syncthreads()

    // 转置：output(in_c, in_r) 取 input(in_r, in_c) 的值
    int out_r = in_c;          // output 的行 = input 的列
    int out_c = in_r;          // output 的列 = input 的行

    // TODO(3): 边界判断 + 把 tile[ty][tx] 写到 output[out_r * rows + out_c]
    //
    // 写完之后自问：warp 内 tx 从 0 变到 31 时，out_r * rows + out_c 连续吗？
    // 如果连续 -> 合并写 ✅；如果跳 rows -> 你还在用教程写法。
}

// input, output 都是 device 指针（指向显存）
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(TILE_X, TILE_Y);                        // (32, 8) = 256 线程
    dim3 blocksPerGrid((cols + TILE_X - 1) / TILE_X,
                       (rows + TILE_Y - 1) / TILE_Y);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
