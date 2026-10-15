# CUDA Kernel 通用规范清单

每题写完都过一遍。这份清单是"面试时能张口说出来"的东西，不是抄来的 API 表。

> 概念还没建立起来的话，先读 [`00-CUDA入门FAQ.md`](00-CUDA入门FAQ.md)：
> 那里用 6 个问题讲清楚了 `__global__`、`extern "C"`、`blockIdx/blockDim/threadIdx`、
> 线程到数据的映射、`<<<>>>` 的语义与顺序、以及 `cudaDeviceSynchronize()`。
> 本篇是它的下半场：怎么把 kernel 写快。

---

## 1. 执行模型：先建立正确的心理模型

```
Grid
 └── Block (最多 1024 线程，共享 shared memory / __syncthreads)
      └── Warp (32 线程，SIMT 执行，warp shuffle / 分支发散的单位)
           └── Thread (有自己的寄存器和局部内存)
```

关键数字：

| 概念 | 数量级 | 为什么重要 |
|---|---|---|
| warp | 32 线程 | 分支发散、shuffle、coalescing 的粒度 |
| block | ≤ 1024 线程 | 太大降低 occupancy 灵活性，通常 128–512 |
| 常选 256 | — | 2 的幂、能整除多数尺寸、occupancy 和调度粒度折中 |
| SM 上的 warp 数 | 最多 48–64 | occupancy 决定了延迟隐藏能力 |

**面试常问**：block 开 1024 一定比 256 快吗？
答：不一定。占用同样也就那么多寄存器/shared memory，block 太大反而让 SM 上驻留的 block 数变少、尾块浪费变多、调度粒度变粗。

---

## 2. 线程映射：三种范式

```cpp
// (a) 一维：最常用
int idx = blockIdx.x * blockDim.x + threadIdx.x;

// (b) 二维：矩阵类
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;

// (c) grid-stride：block 数固定，线程循环吃多份数据
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
```

**边界判断是必须的**，不是可选的：

```cpp
if (idx < N) { ... }   // 少了这一行，最后一个 block 的多余线程会写越界内存
```

少写边界判断的三种典型后果：
1. 越界写 → 静默破坏其他数据（最难查）
2. 越界读 → 段错误 / `an illegal memory access was encountered`
3. 侥幸通过小规模测试，在 `N` 非 2 的幂时挂掉

---

## 3. 访存：性能的第一性原理

这题是 bandwidth-bound、那题是 compute-bound —— **先判断类型，再谈优化**。

```
理想耗时 ≈ 访问的字节数 / 显存带宽        (bandwidth-bound)
理想耗时 ≈ 浮点操作数 / 峰值 FLOPS         (compute-bound)
```

**合并访存（coalescing）**：一个 warp 的 32 个线程访问连续 32 个 float，硬件合成 1 次 128B 事务。
如果访问是跨步的（如列方向读 row-major 矩阵），会变成 32 次独立事务 → 带宽利用率掉到 1/32。

诊断口诀：**看同一时刻 warp 内 32 个线程的地址是否连续**。

---

## 4. 常用原语速查

| 原语 | 用途 | 注意 |
|---|---|---|
| `__syncthreads()` | block 内同步 | 必须所有线程都到达；放在分支里会死锁 |
| `__shared__` | block 内共享内存 | 带宽高但有 bank conflict 风险 |
| `__shfl_down_sync(mask, v, off)` | warp 内归约 | 比 shared memory 快，mask 常用 `0xffffffff` |
| `atomicAdd` | 全局累加 | 竞争激烈时很慢，先 block 内归约再原子 |
| `__ldg` / `const __restrict__` | 只读缓存 | 只读数据会走 texture path |
| `float4` / `int4` | 向量化访存 | 要求地址 16B 对齐，尾部要标量兜底 |

**shared memory bank conflict**：32 个 bank，每个 4B。同一 warp 内两个线程访问同一 bank 的不同地址就会串行化。
经典坑：`__shared__ float tile[32][32]` 转置时列访问 → 32 路冲突。补一列 `[32][33]` 即可错开。

---

## 5. 优化阶梯（同一题的递进写法，面试时按这个讲）

以 Vector Add 为例：

| 版本 | 写法 | 得到什么 |
|---|---|---|
| v1 | 标量 + 边界判断 | 正确性基线 |
| v2 | grid-stride loop | 减少 launch/尾块开销 |
| v3 | float4 向量化 + 尾部标量兜底 | 逼近带宽上限（减少指令数、增大事务） |
| v4 | `__restrict__` + `__ldg` | 帮编译器省掉别名假设 |

**通用顺序**：正确 → 合并访存 → 减少访存次数（向量化/复用）→ shared memory 分块 → 寄存器分块 → warp 级原语 → 异步/流水（cp.async、double buffering）。

不要跨级优化：v1 都没写对就上 shared memory，只会在两个 bug 之间反复横跳。

---

## 6. 数值正确性

- **归约类**（sum/softmax/layernorm）必须考虑：float32 累加 1e8 个数 → 误差累积。做法：树形归约 / Kahan 求和 / 部分和。
- **exp 溢出**：softmax / sigmoid / logsumexp 必须用 max trick（减去最大值）。
- **atol/rtol 是平台给的**（LeetGPU 多数题 `1e-5`）。相对误差在结果接近 0 时不可靠，认真看题目的 atol。
- 除法比乘法贵、`powf` 很贵、`expf` 贵：能提前算的常量提前算。

---

## 7. 我踩过的坑（每题做完补一条）

| 日期 | 题目 | 坑 | 教训 |
|---|---|---|---|
| 2026-10-15 | 01 Vector Add | 环境是 Mac/arm64，本地无 nvcc，无法编译 | 正确性以平台提交为准，本地脚本只做逻辑对拍 |
| 2026-10-15 | 02 Matrix Transpose | 在**坐标空间**里手推 `out_row` 该是 `bx+tx` 还是 `by+ty`，连续错三次；把转置写成了恒等映射，而 1×1 用例居然还能通过 | ① 不要在坐标空间 swap，直接写线性地址：`out_addr = in_c * rows + in_r`，其中 **output 的列数是 rows**；② 必须有"非方阵 + 非对称数据"的回归测试，1×1 会漏掉恒等映射的 bug |
| 2026-10-15 | 02 Matrix Transpose | 照搬网上教程"转置读 `tile[tx][ty]` + padding 消除 bank conflict" | 转置靠**写地址映射**完成，不要靠转置读 shared：前者读/写都合并且无 bank conflict，后者同时带来跨步写（8 倍浪费）和 32 路冲突。**用模拟器算过再下结论，别信记忆** |

### 一条通用的调试教训

> 这题我改了四次，最后靠"**变量名严格跟着语义走**"（`in_r/in_c/out_r/out_c/out_addr` 各司其职，
> 绝不复用）+ "**只用线性地址，不做坐标 swap**" 才一次写对。
> 面试时如果被问"转置怎么写"，能说清"output 的列数是 rows"这一句，
> 就已经赢过大多数背模板的人了。

## 8. 本地验证能做什么、不能做什么

| 能做 | 不能做 |
|---|---|
| 对拍算法/下标逻辑（纯 Python 复刻） | 编译 CUDA（本机无 nvcc） |
| 用 32B sector 模型算全局访存效率 | 测真实带宽/性能数字 |
| 用 bank 模型算 shared memory 冲突路数 | 验证 ptxas 实际生成的指令 |
| 钉住"恒等映射"这类经典 bug 的回归 | 验证 shared memory 容量是否超限 |

**结论：本地测试是为了让你在提交前就排除掉一整类逻辑错误，
而不是替代平台评测。** 性能数字只能来自 LeetGPU。
