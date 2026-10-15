#include <cuda_runtime.h>

// 第 1 题 Vector Addition —— 我的作答
// 状态：2026-10-15 在 LeetGPU 上功能测试通过（免费档看不到性能分数）
//
// 这是 v1：标量访存 + 边界判断。纯带宽瓶颈。
// 下一步的优化台阶是 float4 向量化 + grid-stride loop（见 reference.cu 的 v2）。

__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    // 线程身份 -> 数据下标
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 边界判断：N = 25000000 时，末尾那个 block 有 192 个线程是多余的
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    vector_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
