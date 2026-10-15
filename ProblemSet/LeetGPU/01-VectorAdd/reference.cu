#include <cuda_runtime.h>

// 参考解 v1：naive + 边界判断。先跑通再谈性能。
//
// 要点：
//   - idx = blockIdx.x * blockDim.x + threadIdx.x 是这个映射的"肌肉记忆"写法
//   - 边界判断必须有：N=25000000 时 blockDim=256 -> 97657 个 block，
//     末尾那个 block 里有 128 个线程是多余的
//   - int 够用：25000000 < 2^31；但若 N 到 1e8 也仍然够用（2^31 ≈ 2.1e9）
__global__ void vector_add_v1(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

// 参考解 v2：grid-stride loop + float4 向量化。
//
// 为什么快：这题是纯 bandwidth-bound，每元素要读 8B、写 4B。
//   - 用 float4 让每次访存搬 16B，减少指令数、更容易打满内存带宽
//   - grid-stride loop 让 block 数固定（如 SM 数 * 若干倍），
//     每个线程按 stride 处理多个元素
//
// 注意 float4 的对齐假设：A/B/C 都是 torch 分配的连续显存，起始地址 256B 对齐，
// 所以按 4 元素对齐切分是安全的。但 N 不一定是 4 的倍数，
// 尾部（tail）必须用标量路径兜底 —— 这是最容易写错、也最容易在
// "非 2 的幂" 测试用例上翻车的地方。
__global__ void vector_add_v2(const float4* A, const float4* B, float4* C, int n4) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 a = A[i];
        float4 b = B[i];
        float4 c;
        c.x = a.x + b.x;
        c.y = a.y + b.y;
        c.z = a.z + b.z;
        c.w = a.w + b.w;
        C[i] = c;
    }
}

__global__ void vector_add_tail(const float* A, const float* B, float* C, int start, int N) {
    int idx = start + blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;
    int n4 = N / 4;   // 能整块搬的 float4 个数
    int tail = N % 4; // 剩下的 0..3 个元素

    if (n4 > 0) {
        int want = (n4 + threadsPerBlock - 1) / threadsPerBlock;
        int cap = 4096;  // 上限，避免 block 太多；grid-stride 会自己兜住
        int blocks = want < cap ? want : cap;
        vector_add_v2<<<blocks, threadsPerBlock>>>(
            reinterpret_cast<const float4*>(A),
            reinterpret_cast<const float4*>(B),
            reinterpret_cast<float4*>(C),
            n4);
    }

    if (tail > 0) {
        int start = n4 * 4;
        vector_add_tail<<<1, 4>>>(A, B, C, start, N);
    }

    cudaDeviceSynchronize();
}
