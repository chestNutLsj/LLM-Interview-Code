# CUDA 入门 FAQ —— 从零开始的地基

> 记录于 2026-10-15，第 1 题（Vector Add）之前。
> 用途：这 6 个问题覆盖了 CUDA 执行模型的全部地基，后面所有题都建立在这上面。

---

## 目录

1. [`__global__` 是什么？加了它就叫 kernel 吗？](#1)
2. [`extern "C"` 的作用](#2)
3. [`blockIdx` / `blockDim` / `threadIdx` 是关键字吗？](#3)
4. [线程和数据的对应关系：256 个线程在同时算 256 份数据？](#4)
5. [`blocksPerGrid` 怎么算出来的？Grid 是它们的集合吗？](#5)
6. [`<<<>>>` 里的参数是"申请计算资源"吗？顺序有关系吗？](#6)
7. [完整示范 + 一个具体的数字例子](#demo)
8. [为什么最后要 `cudaDeviceSynchronize()`？](#7)
9. [一页速查表](#cheatsheet)

---

<a id="1"></a>
## 1. `__global__` 是什么？加了它就叫 kernel 吗？

**是的。`__global__` 是"这个函数是一个 kernel"的唯一标记。**

它实际做了三件事：

| 作用 | 说明 |
|---|---|
| ① 编译成 GPU 机器码 (PTX/SASS) | 普通函数编译成 x86/arm 指令；`__global__` 函数编译成 GPU 指令，放进 cubin 里 |
| ② 决定调用方式 | 只能从 host 用 `<<<grid, block>>>` 启动。你写 `vector_add(A,B,C,N);` 会编译报错 |
| ③ 隐含"每个线程都执行一遍" | 不是"调用一次函数"，而是"启动 N 个线程，每个线程都跑这个函数体" |

CUDA 的三个函数限定符（面试爱问，一次记牢）：

| 限定符 | 在哪里执行 | 从哪里调用 |
|---|---|---|
| `__global__` | device (GPU) | host 或 device（后者要 dynamic parallelism），**必须返回 void** |
| `__device__` | device | 只能从 device 调用（kernel 里的辅助函数） |
| `__host__` | host (CPU) | 只能从 host 调用（不写限定符就是默认 `__host__`） |

```cpp
// __host__ 和 __device__ 可以同时写，表示"两边都编译一份"
__host__ __device__ float square(float x) { return x * x; }
```

> **注意**：`__global__` 函数不能返回 `int` 之类的值（CUDA 早期不允许，现在虽然放宽了但实践中仍然返回 void），
> 结果只能通过**指针参数写回显存**。这正是题目说"结果必须写进 C"的原因。

---

<a id="2"></a>
## 2. `extern "C"` 的作用

**一句话：禁止 C++ 的名字修饰（name mangling），让符号名保持为 `solve`。**

C++ 为了支持函数重载，会把函数签名编码进符号名：

```cpp
void solve(const float*, const float*, float*, int);
// C++ 编译后的符号名（mangled）：_Z5solvePKfS0_Pfi
```

而 `extern "C"` 版本编译后在 cubin/so 里的符号名就是：

```
solve
```

**为什么这里必须加？**

LeetGPU 的评测器是 Python，用 `ctypes` 加载你的 `.cu` 编译产物，然后按名字查符号：

```python
# 评测器做的事（大意）
lib = ctypes.CDLL("solution.so")
lib.solve.argtypes = [...]          # 按名字 "solve" 查找
lib.solve(A, B, C, N)
```

`ctypes` 按**字符串名字**找符号，没有你的 C++ 源码，也就无法反推 mangled 名。所以名字必须原样保留。

如果去掉 `extern "C"`，你会看到类似 `undefined symbol: solve` 或 `AttributeError: ... has no attribute 'solve'` 的错误。

**顺带一个重要后果**：因为 `extern "C"` 关掉了重载，所以**签名不能改**——改了名字或参数类型，评测器的 `argtypes` 就对不上。题目里"`solve` 函数签名必须保持不变"这句话，原因就在这。

> 小细节：题目 `get_solve_signature` 里 `N` 声明为 `ctypes.c_size_t`（64 位无符号），
> 而 starter 里是 `int N`（32 位有符号）。N ≤ 1e8 时两者数值一致所以能跑通，
> 但严格的写法应该是把 kernel 侧也写成 `size_t` 或 `long long`。知道这个差异就行。

---

<a id="3"></a>
## 3. `blockIdx` / `blockDim` / `threadIdx` 是关键字吗？

**不是关键字，是 CUDA 编译器自动提供的内置只读变量（builtin variables）。**

它们不是普通变量——你没有声明它们，也没法给它们赋值。它们的值在 kernel 启动时由硬件/"启动配置"确定，每个线程看到的值不同。

三个变量，都是 `dim3` 类型（含 `.x` / `.y` / `.z` 三个 32 位整数字段）：

| 变量 | 含义 | 在 `<<<G, B>>>` 启动下，各字段的值 |
|---|---|---|
| `blockDim` | **一个 block 有多少线程**（block 的形状） | `.x = B.x`, `.y = B.y`, `.z = B.z`，本课例子里 `.x = 256` |
| `gridDim` | **一个 grid 有多少 block**（grid 的形状） | `.x = G.x`，本课例子里 `.x = 97657` |
| `blockIdx` | **当前线程所在的 block 是第几个**（block 的编号） | 取值 `0 .. gridDim.x - 1`，每个 block 不同 |
| `threadIdx` | **当前线程在所属 block 里是第几个**（block 内的编号） | 取值 `0 .. blockDim.x - 1`，同一 block 内每个线程不同 |

**关键区别：**

- `blockDim` / `gridDim` 在**所有线程里都一样**（是"环境常量"）
- `blockIdx` / `threadIdx` 是**每个线程的身份**（是"我是谁"）

再强调一次最反直觉的一点：`blockDim` / `gridDim` 的**值是 `<<<>>>` 里传进去的**（第 6 题详述）。
所以 `blockDim.x` 不是"硬件规定每个 block 有 256 个线程"，而是"你告诉硬件：我这个 kernel 按 256 线程一组来编队"。

**为什么叫 builtin 而不是变量？** 因为它们不在任何作用域里，也不需要寻址。编译器知道 `threadIdx.x`，
可以直接生成读取硬件特殊寄存器的指令（SASS 里能看到 `%tid.x`、`%ctaid.x`、`%ntid.x` 这类特殊寄存器）。
在真实硬件上，一个 SM 里同时驻留多个 block，硬件必须能立刻说出"当前 warp 属于哪个 block"，
这些专用寄存器就是干这个的。

---

<a id="4"></a>
## 4. 线程和数据的对应关系：256 个线程在同时算 256 份数据？

**你的理解基本正确，但有两个地方必须修正。**

### 先回答：是的，`blockDim = 256` 意味着每个 block 有 256 个线程

一个 block 的线程数 = `blockDim.x * blockDim.y * blockDim.z`。硬性上限是 **1024 个线程/block**（这是硬件规定，`blockDim` 只是你选的值，不能超）。

### 修正 ①：线程不"各自算自己那部分数据"，而是"各自算出自己该算哪份数据"

这是 SIMT（Single Instruction, Multiple Thread）的本质：

```cpp
__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;   // ← 我是谁
    if (idx < N) {
        C[idx] = A[idx] + B[idx];                      // ← 我算这一份
    }
}
```

**所有线程跑的是同一份源代码**（同一条指令流）。没有"线程 0 的代码"和"线程 1 的代码"之分。
区别只在于每个线程算出来的 `idx` 不同，所以访问的内存地址不同。

打个比方：同一个模板，256 个人复印了 256 份，每份上面预先印好了不同的工号（`threadIdx`）。
大家照着同一份说明书干活，但每个人只处理自己工号对应的那摞数据。

所以 `idx` 那一行是整个 kernel 的心脏——**它是"线程身份 → 数据下标"的唯一映射**。

### 修正 ②："同时"要打个折：真正同时执行的是 warp（32 个线程一组）

硬件调度单位是 **warp = 32 个连续 `threadIdx`**（`.x` 方向优先）。

- 一个 256 线程的 block 会被切成 **8 个 warp**（256 / 32）
- 同一个 warp 里的 32 个线程**真的同时**执行同一条指令（这就是 SIMT）
- 一个 SM 上会同时驻留多个 warp，通过"有人等内存时就切换到别人"来隐藏延迟

**这个事实带来两个非常重要的推论：**

1. **合并访存**：同一 warp 的 32 个线程访问**连续的 32 个 float**（128 字节），硬件合并成 1 次内存事务。
   如果访问是跳跃的，就变成 32 次事务，带宽浪费 32 倍。（第 2 题 Matrix Transpose 的全部难点就在这）
2. **分支发散**：如果 warp 内 32 个线程走了 `if` 的不同分支，硬件只能**两条路都跑一遍**，各跑一次（未命中的线程空转）。

### 修正 ③：256 个线程不是"同时"全部在跑，而是"逻辑上存在"

`blockDim = 256` 时一个 block **逻辑上**有 256 个线程。物理上，一个 block 要等它被调度到某个 SM 上才知道自己跑在哪。
而 GPU 上可能同时有几十万个 block 排队，SM 一次只驻留有限数量的 block（受寄存器/shared memory 限制）。

所以：**"启动时说了 1000 万个线程"≠"硬件有 1000 万个线程"，只是"请求了 1000 万个线程身份，硬件排队执行"。**

---

<a id="5"></a>
## 5. `blocksPerGrid` 怎么算出来的？Grid 是它们的集合吗？

**是的。**

```cpp
int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
```

这是整数除法下的**向上取整**。为什么要写成这个古怪形式？

```cpp
// 直觉写法（错）：N / threadsPerBlock   → 1000/256 = 3，只覆盖 768 个元素，后 232 个没人管
// 正确写法：(N + tpb - 1) / tpb        → (1000+255)/256 = 4，覆盖 1024 个线程
```

加 `tpb - 1` 再整除，等价于 `ceil(N / tpb)`。

**层次结构（自下而上）：**

```
Thread   ← 最小执行单位，有唯一索引
  └── Block     ← threadsPerBlock 个线程组成 1 个 block；block 内可共享 shared memory、可 __syncthreads()
        └── Grid      ← blocksPerGrid 个 block 组成 1 个 grid
              └── Kernel Launch  ← 一次 <<<>>> 启动 = 一个 grid
```

所以：**一个 grid = 一次 kernel 启动的全部 block 集合**。

### 具体数字例子：N = 1000，threadsPerBlock = 256

```
blocksPerGrid = (1000 + 256 - 1) / 256 = 1255 / 256 = 4

Grid（4 个 block）
├── Block 0   threadIdx 0..255   → 负责 idx 0..255
├── Block 1   threadIdx 0..255   → 负责 idx 256..511
├── Block 2   threadIdx 0..255   → 负责 idx 512..767
└── Block 3   threadIdx 0..255   → 负责 idx 768..1023
                                              ↑
                                     idx 1000..1023 越界！必须挡掉
```

验证 `idx = blockIdx.x * blockDim.x + threadIdx.x`：

| blockIdx.x | threadIdx.x | idx | 状态 |
|---|---|---|---|
| 0 | 0 | 0 | ✅ |
| 0 | 255 | 255 | ✅ |
| 1 | 0 | 256 | ✅ |
| 3 | 231 | `3*256+231 = 999` | ✅ 最后一个有效 |
| 3 | 232 | `3*256+232 = 1000` | ❌ 越界 |
| 3 | 255 | 1023 | ❌ 越界 |

**这就是"边界判断"存在的原因**：一共开了 1024 个线程，但只有 1000 个有活儿干，多出的 24 个必须被 `if (idx < N)` 挡在门外。

越界的后果分两种：

- **越界读** → 读到垃圾数据，或者触发 `an illegal memory access was encountered`
- **越界写** → 静默踩坏别人的内存，错误现场离病因十万八千里，最难查

### 两个常见错误

1. **写成 `N / threadsPerBlock`** → 丢尾部元素，小规模测试常常看不出来
2. **`N = 0` 时** → `blocksPerGrid = 0`，启动一个 0 block 的 grid 是非法的，应该直接 return

---

<a id="6"></a>
## 6. `<<<>>>` 里的参数是"申请计算资源"吗？顺序有关系吗？

### 顺序：**有关系，且绝对固定**

```cpp
kernel<<<gridDim, blockDim>>>(args...);
//        ↑ 先 grid   ↑ 后 block
//        = 多少个 block = 每个 block 多少线程
```

速记：**"多少个块，每块多少线程"**（先说块数，再说块内线程数）。或者用英文语感：`<<<How many blocks, how many threads per block>>>`。

为什么容易搞混：从"总线程数"的角度看，grid 是外层、block 是内层，但 `<<<>>>` 的顺序恰好和"从大到小"的直觉相反吗？不——它其实就是从大到小：先 grid 再 block 再 thread，**和层级结构顺序一致**。

如果写反了会怎样？

```cpp
vector_add<<<256, 97657>>>(...);   // 反了
```

- 它**能编译**（两个都是整数，类型上合法）
- 但会变成 256 个 block、每块 97657 个线程 → **超过 1024 线程/block 的硬件上限** → 启动失败，返回 `cudaErrorInvalidConfiguration`
- 如果数字小一点（比如 `<<<4, 256>>>` 写成 `<<<256, 4>>>`），则会**静默算错**：只有 256 个线程在干活，每个 block 只有 4 个线程 → 大量数据没被处理，而且你看到的可能只是"部分正确"

**结论：编译器不会帮你检查这个顺序，写反了要么启动失败要么静默算错。**

### 这两参数是"申请计算资源"吗？—— 精确地说，是"定义逻辑编队"，不是"申请硬件"

你的表述方向是对的，但需要拆成两个阶段才精确：

**阶段 1：编译期（nvcc 编译时）**

`<<<gridDim, blockDim>>>` 这行代码被编译成一条"启动请求"指令。此时 grid = 97657、block = 256 这些数字**还不知道**（它们是运行时变量）。

**阶段 2：主机侧启动（runtime launch）**

CPU 执行到 `vector_add<<<blocksPerGrid, threadsPerBlock>>>(...)` 这一行时：

1. 计算需要多少线程：`97657 × 256 = 25,000,192` 个线程身份
2. 打包参数（A/B/C/N 的指针值）+ 启动配置（grid/block 形状），提交给驱动
3. **这一步是异步的**——CPU 提交完立刻往下走，不等 GPU

**阶段 3：硬件调度（device 侧，真正"映射到硬件"的地方）**

GPU 的 block 调度器（GigaThread engine）拿到这个 grid 后：

1. 看每个 block 需要多少资源（寄存器数、shared memory 字节数、线程数）— 这些**来自 nvcc 编译出的 kernel 元数据**，不是来自 `<<<>>>`
2. 根据资源，算出每个 SM 最多能驻留几个 block（这就是 **occupancy**）
3. 按**任意顺序**把 block 分发给空闲的 SM
4. SM 把每个 block 切成 warp（每 32 线程一个），交给 warp 调度器

**所以：**

| 你的问题 | 精确答案 |
|---|---|
| `<<<>>>` 里的数字直接映射到硬件吗？ | 不直接。它定义**逻辑编队**（有多少个线程身份）。硬件怎么放置、放几个、什么时候放，由硬件调度器决定 |
| 是这一步才把变量映射到硬件吗？ | 是这一步**提交**给运行时，但真正的硬件映射发生在 GPU 的 block 调度器里，且是动态的 |
| 是"申请计算资源"吗？ | 更准确说是"声明要执行多少次计算"。资源（寄存器/SM 槽位）是运行时按可用性分配的，你可能要排队 |

**一个极重要的推论：block 的执行顺序是不确定的。**

你不能假设 Block 0 比 Block 1 先执行、也不能假设它们同时。grid 里几万个 block 是**乱序**散布到 SM 上的。

- 这保证了扩展性（任意大小的 grid 都能跑，硬件按自己的节奏来）
- 但这意味着**跨 block 的同步不能靠"谁先谁后"**，必须用 atomic、或拆成两个 kernel（global barrier 只能靠 kernel 边界）

最后一个细节：`<<<>>>` 里的参数类型是 `dim3`（默认构造为 `(1,1,1)`）。传一个整数相当于只设 `.x`：

```cpp
vector_add<<<blocksPerGrid, threadsPerBlock>>>          // 等价于 dim3(blocks,1,1), dim3(tpb,1,1)
kernel_2d<<<dim3(gx, gy), dim3(32, 32)>>>(...)          // 二维
```

---

<a id="demo"></a>
## 7. 完整示范 + 一个具体的数字例子

把上面所有概念串起来。下面这份是第 1 题的完整答案（**建议你先自己写，卡住再看**）：

```cpp
#include <cuda_runtime.h>

// ① 编译到 GPU 上，每个线程执行一遍这个函数体
__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    // ② 线程身份 → 数据下标（全局唯一的线性编号）
    //    注意：blockIdx.x 和 blockDim.x 是运行时才知道的值（来自启动配置）
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // ③ 挡掉越界线程。N=1000 时多出 24 个线程，没有这行就会踩内存
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

// ④ extern "C" 保证符号名就是 solve，评测器能按名字找到它
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;                                  // 每块 256 线程 = 8 个 warp
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;  // 向上取整

    // ⑤ 顺序固定：<<< grid, block >>>（先"多少块"，再"每块多少线程"）
    vector_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);

    // ⑥ 等 GPU 干完（原因见第 8 题）
    cudaDeviceSynchronize();
}
```

**N = 25000000（性能测试规模）时的完整推演：**

```
threadsPerBlock  = 256
blocksPerGrid    = (25000000 + 255) / 256 = 97657
总线程身份        = 97657 × 256 = 25,000,192
有效线程          = 25,000,000
多余线程          = 192           ← 被 if (idx < N) 挡掉

warp 总数         = 25,000,192 / 32 = 781,256 个 warp
最终 block 里的 192 个线程 = 6 个完整 warp + 1 个只有 0 个线程有用？不：
  97656 × 256 = 24,999,936，所以：
    block 0..97655：每块 256 线程全部有效
    block 97656   ：256 线程中 64 个有效（24,999,936 .. 24,999,999），192 个空转
```

每个线程做的事：读 `A[idx]`(4B) + 读 `B[idx]`(4B) + 写 `C[idx]`(4B) = **12 字节访存，1 次加法**。

因为每元素只有 1 次浮点运算、却有 12 字节访存，这题**算术强度极低 → 纯带宽瓶颈**。
所以它的耗时下限是：

```
耗时_min ≈ 总字节数 / 显存带宽 = (3 × 25000000 × 4B) / 带宽 = 300MB / 带宽
```

- 带宽 100 GB/s → 约 3.0 ms
- 带宽 900 GB/s → 约 0.33 ms

**拿到 LeetGPU 分数后拿这个公式对一下，就知道自己离硬件上限还有多远**，也就知道还有没有优化空间。

---

<a id="7"></a>
## 8. 为什么最后要 `cudaDeviceSynchronize()`？

### 语义：CPU 阻塞等待，"设备上此前提交的所有工作"全部完成

```cpp
kernel<<<...>>>(...);        // 异步提交，CPU 立刻继续往下走
// ... CPU 这里可以干别的事，比如再提交第二个 kernel
cudaDeviceSynchronize();     // CPU 在此挂起，直到 GPU 上排队的工作全部做完
```

**核心事实：kernel 启动是异步的。**

`vector_add<<<...>>>(...)` 这一行执行完，**kernel 很可能还没开始跑**，甚至还没被调度。CPU 只是把任务塞进流（stream）里就返回了。默认流（stream 0）是有序队列，所以提交顺序 = 执行顺序，但 CPU 不等它。

`cudaDeviceSynchronize()` 的准确含义：**等待当前设备上默认流中所有已提交的工作完成**，返回时保证：

1. kernel 已经执行完毕
2. 结果已经写进显存，主机侧后续读取（或拷贝）能看到正确数据

### 为什么评测器需要它？

计时器在 **host（CPU）侧**。如果不同步：

```
t0 = now();  kernel<<<...>>>();  t1 = now();
```

`t1 - t0` 测到的只是**提交任务的时间（微秒级）**，不是 kernel 执行时间（毫秒级）。结果就是你的耗时看起来快了 1000 倍——显然是假的。

加上同步后：`t1` 在 GPU 真的干完之后才取，测的才是真实执行时间。

### 但在 kernel 内部，它完全是多余的

这一点必须分清：

| | 作用 | 对这题是否必要 |
|---|---|---|
| `cudaDeviceSynchronize()`（host 调用） | 让**主机**等待设备完成 | LeetGPU 计时需要 → **必须留** |
| `__syncthreads()`（device 调用，kernel 内） | 让**同一个 block 内的线程**互相同步 | 这题不需要（线程之间没有依赖）；第 2 题用 shared memory 时才需要 |

它们不是一回事，别混淆：

```
__syncthreads()        → block 内的障碍，等的是同 block 的其他线程
cudaDeviceSynchronize()→ host 侧的障碍，等的是整个设备
```

### 一个诚实的说明

严格从"编写 kernel"的角度看，`cudaDeviceSynchronize()` 是为了**让外部计时器能测准**才保留的，不是算法需要。这也是很多平台（包括 LeetGPU 的 starter）默认就写在那里的原因。

在**真实生产代码**里要小心：不加思索地在每次 kernel launch 后都 `cudaDeviceSynchronize()` 会**摧毁流水线并行**。正确做法是用 CUDA event 计时（`cudaEventRecord` + `cudaEventSynchronize`），或者只在需要结果的边界处同步。

面试时如果被问"`cudaDeviceSynchronize` 有什么性能代价"——答案就是上面这段。

---

<a id="cheatsheet"></a>
## 9. 一页速查表

```
【层次】  Thread ⊂ Block ⊂ Grid          （一个 grid = 一次 kernel 启动）
【上限】  1024 线程/block；warp = 32 线程（硬件调度单位）

【启动】  kernel<<< gridDim, blockDim >>>(args...)
                  ↑ 多少块   ↑ 每块多少线程    顺序固定，写反不报错但会算错/启动失败

【身份】  idx = blockIdx.x * blockDim.x + threadIdx.x      ← 线程身份 → 数据下标
          blockDim/gridDim : 所有线程相同（来自启动配置）
          blockIdx/threadIdx : 每个线程不同（我是谁）

【边界】  if (idx < N) { ... }        ← 少这一行 = 越界读写，静默毁数据
          blocksPerGrid = (N + tpb - 1) / tpb           ← 向上取整

【访存】  同一 warp 的 32 个线程访问连续 32 个 float → 合并成 1 次 128B 事务
          跨步访问 → 32 次事务 → 带宽浪费 32 倍（第 2 题的核心）

【同步】  __syncthreads()         : block 内线程同步（device 侧）
          cudaDeviceSynchronize(): host 等设备全部完成（异步 launch 的代价）
          block 执行顺序不确定 → 不能靠"谁先谁后"做跨 block 同步

【优化】  先判断瓶颈类型：算术强度低 = 带宽瓶颈，高 = 计算瓶颈
          这题：12 字节访存 / 1 次加法 → 纯带宽瓶颈
          耗时下限 ≈ 总字节数 / 带宽
```

---

## 相关文件

- 题目与上手自问：[01-VectorAdd/README.md](01-VectorAdd/README.md)
- 带注释的起点：[01-VectorAdd/starter.cu](01-VectorAdd/starter.cu)
- 参考解（两版：naive + float4 向量化）：[01-VectorAdd/reference.cu](01-VectorAdd/reference.cu)
- 规范清单（读完本篇后的进阶内容）：[NOTES.md](NOTES.md)
