#include <cuda_runtime.h>

// ===========================================================================
// 第 2 题 Matrix Transpose —— 参考解
//
// 【这题的真相，和我一开始教你的是反的，先看这段】
//
// 网上主流的 CUDA 转置教程都会告诉你：
//   "用 shared memory 分块，写入时转置读 tile[tx][ty]，
//     这会带来 bank conflict，所以要 padding 成 tile[32][33]"
//
// 这是**可以避免的**。关键观察：
//
//   warp 内 tx = 0..31 变化、ty 固定（否则 tx 就不连续了，谈何合并）
//   转置的数学要求是：input(in_r, in_c) 的值放到 output(in_c, in_r)
//   而 output 的列数是 rows（output 是 cols × rows）
//
//   写法一（教程写法）out 坐标 = (bx + tx, by + ty)
//       -> 写地址 = (bx+tx) * rows + (by+ty)
//       -> warp 内 tx 变化时地址跳 rows -> **跨步，非合并** ❌
//       -> 为了读 shared 不冲突，才需要 tile[tx][ty] + padding
//
//   写法二（本文件默认）out 坐标 = (by + ty, bx + tx)
//       -> 写地址 = (by+ty) * rows + (bx+tx)
//       -> warp 内 tx 变化时地址连续 -> **合并** ✅
//       -> shared 读 tile[ty][tx] 地址也连续 -> **无 bank conflict** ✅
//
// 也就是说：**转置靠"写地址的映射"完成，而不是靠"转置读 shared"**。
// 这样既拿到了全局合并写，又完全不需要 padding。
//
// 本地 test_local.py 里的模拟器对两种写法都算过：
//   写法一：写 global 触碰 32 个 sector（理想 4），shared 无冲突
//   写法二：写 global 触碰  4 个 sector（理想 4），shared 无冲突
// ===========================================================================

#define TILE_X 32
#define TILE_Y 8    // 每个 block 32×8 = 256 线程 = 8 个 warp，每个 warp 覆盖一整行

// ---------------------------------------------------------------------------
// v1：直接转置。正确但写完全非合并 —— 性能基线。
// ---------------------------------------------------------------------------
__global__ void transpose_naive(const float* input, float* output, int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) {
        // 写地址 = col * rows + row，warp 内 col 变 -> 跳 rows -> 非合并
        output[col * rows + row] = input[row * cols + col];
    }
}

// ---------------------------------------------------------------------------
// v2：推荐写法。原位读 shared，转置在写地址里完成。
//
// 读阶段：input[in_r][in_c] -> tile[ty][tx]
//         同一 warp 的 in_c 连续（tx 变）-> global 读合并 ✅
//         tile 地址 = ty*32 + tx，tx 连续 -> shared 写无冲突 ✅
//
// 写阶段：out 坐标 = (in_c, in_r) = (by+ty, bx+tx)
//         同一 warp 的 out_c 连续（tx 变）-> global 写合并 ✅
//         shared 读 = tile[ty][tx]，tx 连续 -> 无冲突 ✅
// ---------------------------------------------------------------------------
__global__ void transpose_tile(const float* input, float* output, int rows, int cols) {
    __shared__ float tile[TILE_Y][TILE_X];   // 8 × 32 = 1KB，不需要 padding

    int tx = threadIdx.x;   // 0..31，沿列方向 —— 保证 warp 内地址连续
    int ty = threadIdx.y;   // 0..7， 沿行方向

    // 这个 block 负责 input 的哪一块
    int in_col0 = blockIdx.x * TILE_X;
    int in_row0 = blockIdx.y * TILE_Y;

    int in_r = in_row0 + ty;
    int in_c = in_col0 + tx;

    // 读阶段（合并）
    if (in_r < rows && in_c < cols) {
        tile[ty][tx] = input[in_r * cols + in_c];
    }
    __syncthreads();

    // 写阶段：转置后的坐标
    //   output 的行 = input 的列 = in_c
    //   output 的列 = input 的行 = in_r
    //   output 的列数是 rows
    int out_r = in_c;
    int out_c = in_r;
    if (out_r < cols && out_c < rows) {
        output[out_r * rows + out_c] = tile[ty][tx];
    }
}

// ---------------------------------------------------------------------------
// v3：256×32 的超宽 tile（每线程多个元素）。
//
// 目的：减少 block 数量、提高每线程的访存并行度。每个 block 处理 2 行 tile，
// 每线程负责 2 个元素。收益取决于 GPU 架构，属于"实测才知道"的调优。
// 这里保留作为对照，不是默认提交版本。
// ---------------------------------------------------------------------------
__global__ void transpose_tile_wide(const float* input, float* output, int rows, int cols) {
    __shared__ float tile[TILE_Y * 2][TILE_X];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int in_col0 = blockIdx.x * TILE_X;
    int in_row0 = blockIdx.y * (TILE_Y * 2);

    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        int in_r = in_row0 + u * TILE_Y + ty;
        int in_c = in_col0 + tx;
        if (in_r < rows && in_c < cols) {
            tile[u * TILE_Y + ty][tx] = input[in_r * cols + in_c];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        int in_r = in_row0 + u * TILE_Y + ty;
        int in_c = in_col0 + tx;
        if (in_c < cols && in_r < rows) {
            output[in_c * rows + in_r] = tile[u * TILE_Y + ty][tx];
        }
    }
}

// ---------------------------------------------------------------------------
// 默认提交 v2
// ---------------------------------------------------------------------------
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(TILE_X, TILE_Y);                       // (32, 8) = 256 线程
    dim3 blocksPerGrid((cols + TILE_X - 1) / TILE_X,
                       (rows + TILE_Y - 1) / TILE_Y);

    transpose_tile<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
