#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// 第 1 题：Vector Addition
//
// 你需要填两处：
//   (1) kernel 内部：把 A[idx] + B[idx] 写进 C[idx]
//   (2) 边界处理：只有 idx < N 的线程才允许读写
//
// 思考顺序（建议按这个顺序写，别上来就敲代码）：
//   - 一维线程如何映射到一维数据？  idx = blockIdx.x * blockDim.x + threadIdx.x
//   - grid 要多大？（向上取整）
//   - 哪些线程是"多余的"？它们绝对不能碰内存。
// ---------------------------------------------------------------------------

__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    // TODO(1): 算出当前线程负责的下标 idx
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // TODO(2): 加边界判断，然后 C[idx] = A[idx] + B[idx];
    if(idx<N)
        C[idx] = A[idx] + B[idx];
}

// A, B, C 都是 device 指针（指向显存），N 是元素个数。
// 这个签名不能改。
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    // 为什么这里要 cudaDeviceSynchronize()？
    // 因为计时器在 host 侧，不同步的话测到的只是 launch 的开销。
    vector_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
