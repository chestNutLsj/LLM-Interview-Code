#include <cuda_runtime.h>

// 第 2 题 Matrix Transpose —— 我的作答
// 状态：待提交

#define TILE_X 32
#define TILE_Y 8

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    __shared__ float tile[TILE_Y][TILE_X];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int in_col0 = blockIdx.x * TILE_X;
    int in_row0 = blockIdx.y * TILE_Y;

    int in_r = in_row0 + ty;
    int in_c = in_col0 + tx;

    // TODO(1)：边界判断 + tile[ty][tx] = input[in_r * cols + in_c];
    // TODO(2)：__syncthreads();

    int out_r = in_c;   // output 的行 = input 的列
    int out_c = in_r;   // output 的列 = input 的行

    // TODO(3)：边界判断 + output[out_r * rows + out_c] = tile[ty][tx];
}

extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threadsPerBlock(TILE_X, TILE_Y);
    dim3 blocksPerGrid((cols + TILE_X - 1) / TILE_X,
                       (rows + TILE_Y - 1) / TILE_Y);

    matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
