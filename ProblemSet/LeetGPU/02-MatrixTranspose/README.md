# 2. Matrix Transpose（Easy）

> LeetGPU: https://leetgpu.com/challenges/matrix-transpose ｜ 难度 Easy ｜ 建议用时 40–60 min

## 题目

把 `rows × cols` 的 row-major 矩阵转置成 `cols × rows`，写进 `output`。

- 不得使用外部库
- `solve` 签名不能改
- 结果必须写进 `output`

2×3 → 3×2 的例子：

```
输入                    输出
[ 1.0  2.0  3.0 ]       [ 1.0  4.0 ]
[ 4.0  5.0  6.0 ]       [ 2.0  5.0 ]
                        [ 3.0  6.0 ]
```

## 约束

- `1 <= rows, cols`，功能测试最大到 **8192 × 8192**（268MB 的矩阵）
- 精度：`atol = rtol = 1e-5`
- **性能测试规模：`rows = 7000, cols = 6000`** → 输出是 6000 × 7000，336MB 流量

## 提交接口（不要改）

```cpp
extern "C" void solve(const float* input, float* output, int rows, int cols);
```

## 这题真正的考点：访存模式

第 1 题（Vector Add）只要"把线程映射对"就能拿到接近上限的性能。这题开始不一样了。

row-major 存储下：

```
input[row][col]  地址 = row * cols + col
output[col][row] 地址 = col * rows + row
```

转置的定义是 `output[col][row] = input[row][col]`。于是：

- **读 input**：地址 `row*cols + col`，如果同一 warp 的 32 个线程 `col` 连续 → **连续地址，合并访存** ✅
- **写 output**：地址 `col*rows + row`，同一 warp 的 `col` 连续 → 地址步长是 `rows` → **跨步访问，完全非合并** ❌

反过来也救不了：想让写变连续，读就必须跨步。**这是转置的本质困难，也是这题的全部难点。**

一句话：**你不可能同时让读和写都合并，除非引入第三块存储（shared memory）做中转。**

### 进阶想法（先自己想，再往下看）

用 shared memory 分块：每个 block 负责 input 上一个 tile：

1. 从 input **合并读**进 shared memory（读连续）
2. `__syncthreads()` 等所有人写完
3. 从 shared memory 读出来，写到 output 上**转置后的地址**（写连续）

于是两次全局访存都是合并的，代价是多了一次 shared memory 往返 —— 而 shared memory 带宽比显存高一个数量级，这笔交易非常划算。

（注意第 3 步的措辞：是"写到转置后的地址"，**不是**"转置着读 shared"。这个区别是下面那一节的全部内容。）

### ⚠️ 重要修正：网上教程的 padding 技巧，这题其实不需要

绝大多数 CUDA 转置教程都是这个套路：

> 用 shared memory 分块，写回时"转置着读" `tile[tx][ty]`，
> 这会撞 32 路 bank conflict，所以要 padding 成 `tile[32][33]`。

**这个套路本身没错，但它绕了远路。** 本地模拟器算出的事实：

| 写法 | out 的坐标 | warp 内写 global | warp 内读 shared | 需要 padding？ |
|---|---|---|---|---|
| 教程写法 | `(bx+tx, by+ty)` | 32 sector（理想 4）→ **8 倍浪费** ❌ | `tile[tx][ty]` → 32 路冲突 | 需要 |
| **推荐写法** | `(by+ty, bx+tx)` | 4 sector（理想 4）→ **完全合并** ✅ | `tile[ty][tx]` → 无冲突 ✅ | **不需要** |

也就是说：**转置应该靠"写地址的映射"完成，而不是靠"转置读 shared"。**
后者会同时带来两个麻烦（全局跨步写 + bank conflict），前者两个都没有。

**正确的推导方式：不要在坐标空间里 swap，直接把线性地址写出来。**

```cpp
// input 是 rows × cols；output 是 cols × rows
// 所以 output 的**列数是 rows**（这一步最容易搞错）

int tx = threadIdx.x;   // 0..31
int ty = threadIdx.y;    // 0..7

int in_r = in_row0 + ty;    // input 的行
int in_c = in_col0 + tx;    // input 的列

// 转置的数学要求：input(in_r, in_c) 的值放到 output(in_c, in_r)
int out_r = in_c;                       // output 的行 = input 的列
int out_c = in_r;                       // output 的列 = input 的行
int out_addr = out_r * rows + out_c;    // ← 一步算出地址，不做任何 swap 记忆
```

`reference.cu` 里就是这么写的。判断它有没有合并，只要问一句：
**"warp 内 tx 连续变化时，`out_addr` 连续吗？"**

答案取决于 `blockDim.x` 对齐到哪个方向。本目录选的是"tx 沿 input 的列方向"，
配合 `blockDim = (32, 8)` —— 每个 warp 有固定的 `ty`、`tx = 0..31`，用上面的公式
可以验证 `out_addr` 是连续的（`local_ref.py` 的 `transpose_flip` + `test_local.py`
的 `test_global_coalescing` 就是这个验证）。

> 这段我改了三次才对。所以留了一条经验：**不要靠记忆去 swap 坐标，
> 要靠线性地址公式 + 本地穷举测试。** `test_local.py` 里有一个专门钉死
> "原样拷贝"这个经典 bug 的回归测试 —— 我第一版模型就是把转置写成了恒等映射，
> 而且 1×1 的用例居然还能通过。



## 上手自问（先回答，再看 starter）

1. 直接 `output[col * rows + row] = input[row * cols + col]`，一个 warp 写 32 个元素会触发多少次显存事务？（提示：一个 32B sector 是事务粒度）
2. tile 方案里，为什么 `blockDim` 要让 `threadIdx.x` 覆盖 32 个位置？这跟 warp 和 bank 的数量是什么关系？
3. `blockDim = (32, 8)` 和 `(32, 32)` 有什么区别？哪个让"一个 warp 覆盖一整行"？
4. `7000 × 6000` 时，grid 按 `ceil(cols/32) × ceil(rows/8)` 算是多少？其中最后一个 tile 有多少线程白跑？
5. 边界：`rows=2, cols=3` 时（比 tile 还小），哪些线程会越界？读和写两边各需要什么判断？
6. 如果去掉 `__syncthreads()`，会出现什么现象？（提示：它可能"碰巧能跑对"，为什么？）
7. `output` 的**列数**是多少？为什么这个数字决定了地址公式里乘的那个系数？（我在这里错过三次）

## 预期性能阶梯

| 版本 | 写法 | 预期 |
|---|---|---|
| v1 | 直接 `output[col*rows+row] = input[row*cols+col]` | 正确但慢，写 8 倍浪费 |
| v2a | shared tile + **转置读** `tile[tx][ty]` | 比 v1 快，但写仍跨步 + bank conflict，需要 padding |
| v2b | shared tile + **原位读** `tile[ty][tx]`，转置放在写地址里 | **读和写都合并、无 bank conflict、不需要 padding** |

**每一版的 LeetGPU 分数都要记到根目录 README 的进度表里**，这样你才有"优化阶梯"的实证，而不是感觉。

> 建议：v2a 和 v2b 都写一遍提交，亲眼看一下分数差多少。
> 这样你就有了"网上教程 vs 正确推导"的第一手对比数据，面试时讲得出来。

## 文件说明

| 文件 | 用途 |
|---|---|
| `starter.cu` | 带注释的起点（`blockDim = (32, 8)`，每 warp 覆盖一整行） |
| `solution.cu` | 你的作答 |
| `reference.cu` | 参考解 v1/v2/v3 + 推荐写法的推导注释 —— 先自己写 |
| `local_ref.py` | 纯 Python 模型（**顶部有踩坑记录，值得读**） |
| `test_local.py` | 离线自检：下标逻辑 + 访存事务模拟 + bank conflict 模拟 + 回归测试 |

## 提交前 checklist

- [ ] 读和写的边界都判断了（`in_r < rows && in_c < cols` / `out_r < cols && out_c < rows`）
- [ ] `__syncthreads()` 在 tile 写完之后、读 tile 之前，且**不在任何分支里**（否则死锁）
- [ ] 写地址用的是 `out_r = in_c, out_c = in_r`（不要靠记忆 swap，按公式写）
- [ ] `output` 的列数是 **rows**（不是 cols）——这是最容易错的一步
- [ ] `rows` 或 `cols` 小于 tile 尺寸时也正确（2×3、3×1、1×4、1×1）
- [ ] 8192×8192 能过（功能测试里最大的用例，268MB）
- [ ] 本地 `python3 test_local.py` 全绿（能提前抓掉"写成原样拷贝"这类错误）

