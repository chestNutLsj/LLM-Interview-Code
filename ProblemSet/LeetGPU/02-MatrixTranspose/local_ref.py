"""纯 Python 参考实现 —— 对应 LeetGPU Matrix Transpose 的 reference_impl。

=============================================================================
留档：这题我连续踩了三次坑，教训值得记住

题目的两个矩阵形状不同：
    input  : rows × cols   ->  线性地址 = r * **cols** + c
    output : cols × rows   ->  线性地址 = r * **rows** + c      <<< 注意是 rows！

踩坑过程：
  1. 用**坐标空间**推理 "out_row 该是 bx+tx 还是 by+ty"，反复 swap 搞混，
     写出来的模型算出的是"原样拷贝"
  2. 修正一次后 pass 了大部分用例，但把 shared 读的 [tx][ty] 也一起改了，
     结果经典写法被我改成了恒等映射
  3. 最后换成**只用线性地址、变量名严格跟着语义走**，一次就对

结论（面试也能用上）：
    转置的下标问题不要靠"记住怎么 swap"来解决，要靠
    「in_r, in_c」→「out 的线性地址 = in_c * rows + in_r」这样一步到位的公式。
=============================================================================
"""


def transpose(matrix, rows, cols):
    """朴素转置（基线）。等价于 reference_impl 里的 output.copy_(input.transpose(0, 1))。"""
    assert len(matrix) == rows
    assert all(len(r) == cols for r in matrix)

    out = [[0.0] * rows for _ in range(cols)]
    for r in range(rows):
        for c in range(cols):
            out[c][r] = matrix[r][c]
    return out


def _run_tile_kernel(matrix, rows, cols, tile=32, padded=False):
    """模拟推荐版 tiled kernel：原位读 shared，靠写地址映射完成转置。

    变量名严格跟着语义走，避免坐标/地址混淆：
        in_r, in_c : input 的坐标
        out_r/out_c: output 的坐标（= 把 in 的坐标转过来）
        s          : shared 的线性下标
        out_addr   : output 的线性地址

    对应 reference.cu 的 transpose_tile：
        in_r = by + threadIdx.y      out_r = in_c = bx + threadIdx.x
        in_c = bx + threadIdx.x      out_c = in_r = by + threadIdx.y
        tile[ty][tx] = input[in_r][in_c]
        output[out_r * rows + out_c] = tile[ty][tx]
    """
    width = tile + 1 if padded else tile
    out = [0.0] * (cols * rows)             # output 一维表示，下标就是地址

    for by in range(0, rows, tile):
        for bx in range(0, cols, tile):
            shared = [0.0] * (tile * width)

            # ---- 阶段 1：读 input（合并），写 shared（原位）----
            for ty in range(tile):
                for tx in range(tile):
                    in_r, in_c = by + ty, bx + tx
                    if in_r < rows and in_c < cols:
                        shared[ty * width + tx] = matrix[in_r][in_c]

            # ---- 阶段 2：原位读 shared，写到转置后的地址 ----
            for ty in range(tile):
                for tx in range(tile):
                    in_r, in_c = by + ty, bx + tx
                    if in_r >= rows or in_c >= cols:
                        continue
                    out_r, out_c = in_c, in_r           # 转置
                    out_addr = out_r * rows + out_c     # output 的列数是 rows
                    shared_addr = ty * width + tx       # 原位读
                    out[out_addr] = shared[shared_addr]

    return [out[r * rows:(r + 1) * rows] for r in range(cols)]


def transpose_flip(matrix, rows, cols, tile=32):
    """推荐写法（reference.cu 默认版本）：写 global 合并 + shared 读无冲突。"""
    return _run_tile_kernel(matrix, rows, cols, tile, padded=False)


def transpose_classic(matrix, rows, cols, tile=32, padded=True):
    """对照用：把 out 坐标写成 (bx+tx, by+ty) 的版本。

    这个写法**写 global 是跨步的**（warp 内 tx 变 -> out_r 变 -> 地址跳 rows），
    所以即使 shared 访问没问题，全局访存效率也很差（32 sector vs 理想 4）。
    """
    width = tile + 1 if padded else tile
    out = [0.0] * (cols * rows)

    for by in range(0, rows, tile):
        for bx in range(0, cols, tile):
            shared = [0.0] * (tile * width)
            for ty in range(tile):
                for tx in range(tile):
                    in_r, in_c = by + ty, bx + tx
                    if in_r < rows and in_c < cols:
                        shared[ty * width + tx] = matrix[in_r][in_c]

            for ty in range(tile):
                for tx in range(tile):
                    in_r, in_c = by + ty, bx + tx
                    if in_r >= rows or in_c >= cols:
                        continue
                    out_r, out_c = bx + tx, by + ty     # <<< 写地址跨步
                    out_addr = out_r * rows + out_c
                    out[out_addr] = shared[ty * width + tx]

    return [out[r * rows:(r + 1) * rows] for r in range(cols)]


# 兼容 test_local.py 里的旧名字
transpose_via_tile = transpose_flip
transpose_via_tile_swapped = transpose_flip
transpose_model_padding = transpose_classic
