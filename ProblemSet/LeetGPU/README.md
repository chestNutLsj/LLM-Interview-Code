# LeetGPU CUDA Kernel 练习

和 `LC-Hot150`、`Bytedance` 一样的用法：**本地记录与复盘，题目在平台上做**。

- 平台：https://leetgpu.com/challenges
- 题库存档（离线看题面/参考实现）：https://github.com/AlphaGPU/leetgpu-challenges
- 练习顺序参考：https://github.com/dsl-learn/LeetGPU

## 本地环境的硬约束（重要）

这台机器是 **macOS / arm64，没有 NVIDIA GPU，也没有 nvcc**。
venv 里的 torch 只有 MPS，没有 CUDA。

所以这个目录的分工是：

| 谁做 | 做什么 |
|---|---|
| 我（本地） | 出题、写 starter 骨架、写参考解、写离线自检脚本、review 你的 kernel、讲性能模型 |
| 你（浏览器） | 在 LeetGPU 网页写 kernel 并提交，拿正确性 + 性能分数 |
| 本地脚本 | 只能对拍**算法/边界/下标逻辑**（纯 Python 复刻），不能编译 CUDA |

结论：**正确性以 LeetGPU 的提交结果为准**，本地脚本只是提前抓低级错误。

## 目录约定

```
LeetGPU/
├── 00-CUDA入门FAQ.md     # 从零开始的地基：__global__/blockIdx/<<<>>>/同步（先读这个）
├── NOTES.md              # CUDA 通用规范清单（每题都要过一遍）
├── README.md             # 本文件
└── NN-ProblemName/
    ├── README.md         # 题面 + 约束 + 上手自问 + 提交 checklist
    ├── starter.cu        # 带注释的空壳，从这里开始
    ├── solution.cu       # 你的最终作答
    ├── reference.cu      # 我的参考解（先自己写）
    ├── local_ref.py      # 纯 Python 参考实现
    └── test_local.py     # 离线自检：python3 test_local.py
```

## 进度

按难度推进，easy 打基础 → medium 上内存层级/reduction/tiling → hard 碰 warp 级与真实 LLM kernel。

| # | 题目 | 难度 | 考点 | 状态 | 提交成绩 |
|---|---|---|---|---|---|
| 01 | [Vector Addition](01-VectorAdd/README.md) | Easy | 线程映射、边界、float4、bandwidth | ✅ 功能通过 | 免费档看不到分数 |
| 02 | [Matrix Transpose](02-MatrixTranspose/README.md) | Easy | 合并访存、shared memory 中转、写地址映射、bank conflict | 🟡 进行中 | - |
| 03 | Reverse Array | Easy | 索引反转、合并访存 | ⬜ 未开始 | - |
| 04 | ReLU | Easy | elementwise 范式复用 | ⬜ 未开始 | - |
| 05 | Sigmoid | Easy | 数值稳定性（exp 溢出） | ⬜ 未开始 | - |
| 06 | Matrix Multiplication | Easy | 2D 网格、tiling 入门 | ⬜ 未开始 | - |
| 07 | Color Inversion | Easy | 结构体/多通道 | ⬜ 未开始 | - |
| 08 | Matrix Copy | Easy | 纯拷贝，对照 bandwidth 上限 | ⬜ 未开始 | - |
| 09 | 1D Convolution | Easy | 邻域访问、halo | ⬜ 未开始 | - |
| 10 | Softmax | Medium | reduction、max trick、warp shuffle | ⬜ 未开始 | - |
| 11 | Reduction | Medium | 树形归约、shared memory 累加 | ⬜ 未开始 | - |
| 12 | Dot Product | Medium | 归约 + 数值 | ⬜ 未开始 | - |
| 13 | Prefix Sum | Medium | scan（Blelloch / 分层） | ⬜ 未开始 | - |
| 14 | GEMM | Medium | shared memory 分块、寄存器复用 | ⬜ 未开始 | - |
| 15 | Softmax Attention | Medium | online softmax、flash 思路 | ⬜ 未开始 | - |
| 16 | Batched Matmul | Medium | batch 维展开 | ⬜ 未开始 | - |
| 17 | LayerNorm | Medium | 行内归约 + 融合 | ⬜ 未开始 | - |
| 18 | RMSNorm | Medium | 同上，更简单 | ⬜ 未开始 | - |
| 19 | RoPE | Medium | 位置编码、配对索引 | ⬜ 未开始 | - |
| 20 | Multi-Head Attention | Hard | 多头、softmax、写出 | ⬜ 未开始 | - |

状态图例：⬜ 未开始 ｜ 🟡 进行中 ｜ ✅ 已通过（正确性 + 性能达标） ｜ 🔁 需要重做

> 每完成一题：更新本表 + 在 `NOTES.md` 里补一条"这题踩到的坑"。
> 面试前回看 `NOTES.md` 的效率远高于重读代码。

## 每题固定流程

0. 概念不清楚就先查 [`00-CUDA入门FAQ.md`](00-CUDA入门FAQ.md)（执行模型、`<<<>>>`、同步、访存）
1. 读 `NN-xxx/README.md`，先回答里面的"上手自问"（不写代码）
2. 在 `starter.cu` 上写出第一版（正确优先）
3. 贴到 LeetGPU 提交，过功能测试
4. 回到本地 `test_local.py` 对拍逻辑，排除边界隐患
5. 想性能：画一下内存访问图，判断是 bandwidth-bound 还是 compute-bound
6. 出第二版，比较性能数字，把结论写进 `NOTES.md`
7. 更新本文件的进度表
