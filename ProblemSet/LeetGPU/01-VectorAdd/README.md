# 1. Vector Addition（Easy）

> LeetGPU: https://leetgpu.com/challenges/vector-addition ｜ 难度 Easy ｜ 建议用时 20–30 min

## 题目

在 GPU 上做两个 32-bit 浮点向量的逐元素相加，结果写入向量 `C`。

- 不得使用外部库（只用 CUDA 原生特性）
- `solve` 函数签名不能改
- 结果必须写进 `C`

例子：

| A | B | C |
|---|---|---|
| [1.0, 2.0, 3.0, 4.0] | [5.0, 6.0, 7.0, 8.0] | [6.0, 8.0, 10.0, 12.0] |
| [1.5, 1.5, 1.5] | [2.3, 2.3, 2.3] | [3.8, 3.8, 3.8] |

## 约束

- `A`、`B` 长度相同，`1 <= N <= 100,000,000`
- 精度：`atol = rtol = 1e-5`
- **性能测 N = 25,000,000**（这是满分的关键，不是"能跑就行"）

## 提交接口（不要改）

```cpp
// A, B, C 都是 device 指针（指向显存），N 是元素个数
extern "C" void solve(const float* A, const float* B, float* C, int N);
```

## 上手前自问（写在纸上，再看 starter.cu）

1. 一个 block 开多少线程？为什么常用 256 而不是 1024？
2. `N` 不是线程数的整数倍时，越界的线程怎么处理？越界线程写 `C` 会怎样？
3. 假设 `N = 25,000,000`：`(N + 255) / 256` 是多少个 block？这个 grid 需要配多大的 `threadsPerBlock` 才不越界？

## 文件说明

| 文件 | 用途 |
|---|---|
| `starter.cu` | 带注释的空壳 |
| `solution.cu` | 我的作答 —— ✅ 2026-10-15 功能测试通过 |
| `reference.cu` | 参考解：v1 标量 / v2 float4+grid-stride —— **先自己写，卡住或做完再看** |
| `triton_version.py` | 同一逻辑的 Triton 写法（块级视角，可贴 LeetGPU 的 Triton 标签页） |
| `tilelang_version.py` | 同一逻辑的 TileLang 写法（三版：朴素 / 显式每线程元素数 / 寄存器） |
| `test_local.py` | 本地跑不了 CUDA，但能对拍算法/边界 |
| `local_ref.py` | 纯 Python 参考实现，`test_local.py` 拿它当对照 |

## 三语言对照（面试考点）

同一道题在三个层次上的写法差异 —— 详见 `triton_version.py` 和
`tilelang_version.py` 文件末尾的对照表。核心结论：

- **这道题三种写法的性能上限几乎一样**（都是打满显存带宽），所以
  它的价值在于理解模型差异，而不是比较性能
- Triton / TileLang 的价值在 FlashAttention、GEMM、MoE 这类
  "手写 CUDA 要几百行"的 kernel 上


## 提交前 checklist

- [ ] 边界线程不越界（`idx < N` 判断）
- [ ] `N = 0` / `N = 1` 不炸
- [ ] 没有用 `int` 溢出：`N = 1e8` 时 `(N + 255) / 256` 还在 `int` 范围吗？
- [ ] `cudaDeviceSynchronize()` 还在（计时才会包含 kernel 时间）
- [ ] 想清楚内存吞吐上限：这题理论上是纯 bandwidth-bound，理想接近 `3 * N * 4 bytes / 带宽`

## 判分环境提示

LeetGPU 只计时 kernel 运行时间（不含编译），跑 15 次取中位数，每次都会重新生成输入并 flush L2。
所以"能过测试"和"跑得快"是两件事：第一版先求正确，第二版再谈 vectorized load / grid-stride loop。
