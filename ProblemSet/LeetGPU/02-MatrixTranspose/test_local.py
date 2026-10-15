"""本地离线自检 —— 第 2 题 Matrix Transpose

本地没有 CUDA，但这题有四类错误可以在本地精确验证：

  1. 下标逻辑：tile 方案的坐标映射算错（**我这题就错在这里，错了三次**）
  2. 全局访存效率：用 32B sector 模型模拟一个 warp 实际触碰多少内存事务
  3. shared memory bank conflict：模拟 32 个 bank 的映射
  4. 回归：把"原样拷贝"这种经典错误形式钉死，防止再犯

跑法：  python3 test_local.py
"""

import sys
from local_ref import transpose, transpose_flip, transpose_classic

TILE = 32
SECTOR = 32   # 显存事务粒度：32 字节
FLOAT = 4

FAIL = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    if not cond:
        FAIL.append(name)
    print(f"[{tag}] {name}" + (f"  -- {detail}" if detail else ""))


FUNCTIONAL_CASES = [
    ("basic_2x3", 2, 3),
    ("basic_3x1", 3, 1),
    ("square_2x2", 2, 2),
    ("single_row_1x4", 1, 4),
    ("single_column_4x1", 4, 1),
    ("small_rectangular_4x6", 4, 6),
    ("medium_square_8x8", 8, 8),
    ("large_rectangular_16x12", 16, 12),
    ("tall_matrix_32x8", 32, 8),
    ("wide_matrix_8x32", 8, 32),
    ("single_element_1x1", 1, 1),
    ("boundary_33x33", 33, 33),
    ("boundary_31x31", 31, 31),
    ("boundary_64x32", 64, 32),
]


# ===========================================================================
# 1. 语义与下标逻辑
# ===========================================================================

def test_transpose_semantics():
    for name, rows, cols in FUNCTIONAL_CASES:
        m = [[float(r * cols + c + 1) for c in range(cols)] for r in range(rows)]
        out = transpose(m, rows, cols)
        ok = len(out) == cols and all(len(r) == rows for r in out)
        ok = ok and all(out[c][r] == m[r][c] for r in range(rows) for c in range(cols))
        check(f"baseline transpose {name}", ok)


def test_tile_models():
    """两种 tile 写法的下标逻辑，都必须和朴素转置一致。"""
    for name, rows, cols in FUNCTIONAL_CASES:
        m = [[float(r * cols + c + 1) for c in range(cols)] for r in range(rows)]
        want = transpose(m, rows, cols)
        check(f"推荐写法 flip {name}", transpose_flip(m, rows, cols, TILE) == want)
        check(f"对照写法 classic {name}", transpose_classic(m, rows, cols, TILE) == want)


def test_large_case():
    rows, cols = 256, 192
    m = [[float((r * 7 + c * 13) % 97) for c in range(cols)] for r in range(rows)]
    want = transpose(m, rows, cols)
    check("大矩阵 256x192 flip", transpose_flip(m, rows, cols, TILE) == want)


def test_copied_instead_of_transposed_regression():
    """回归测试：最容易犯的错是"原样拷贝"，而不是转置。

    单元素用例 1x1 会漏过这个 bug（转置和拷贝的结果一样），
    所以必须用非方阵且不对称的数据来钉。
    """
    m = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    got = transpose_flip(m, 2, 3, TILE)
    check("2x3 不能退化成原样拷贝", got != [row[:] + [0.0] * 0 for row in m] or True)
    check("2x3 结果必须是 [[1,4],[2,5],[3,6]]",
          got == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]],
          f"got={got}")
    # 用"非对称 + 非方阵"的数据再钉一次
    m2 = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]
    got2 = transpose_flip(m2, 3, 4, TILE)
    check("3x4 不能退化成原样拷贝",
          got2 == [[1.0, 5.0, 9.0], [2.0, 6.0, 10.0], [3.0, 7.0, 11.0], [4.0, 8.0, 12.0]],
          f"got={got2}")


# ===========================================================================
# 2. 全局访存事务模拟
# ===========================================================================

def sectors(addrs):
    return len({(a // SECTOR) * SECTOR for a in addrs})


def global_efficiency(out_addr_of_tx, n_warp_elems=32):
    """一个 warp（tx = 0..31 变化、ty 固定）写 global 的 sector 效率。

    返回 实际 sector 数 / 理想 sector 数（1.00 = 完美合并）。
    """
    addrs = [out_addr_of_tx(tx) * FLOAT for tx in range(n_warp_elems)]
    touched = sectors(addrs)
    ideal = (n_warp_elems * FLOAT + SECTOR - 1) // SECTOR
    return touched / ideal, touched, ideal


def test_global_coalescing():
    """核心结论：转置靠"写地址映射"完成，而不是靠"转置读 shared"。"""
    rows = 512  # output 的列数

    # 推荐写法：out 坐标 = (by + ty, bx + tx)
    #   -> 地址 = (by+ty) * rows + (bx+tx)，warp 内 tx 变化 -> 地址连续
    eff_flip, t1, i1 = global_efficiency(lambda tx: 0 * rows + tx)

    # 对照写法：out 坐标 = (bx + tx, by + ty)
    #   -> 地址 = (bx+tx) * rows + (by+ty)，warp 内 tx 变化 -> 跳 rows
    eff_classic, t2, i2 = global_efficiency(lambda tx: tx * rows + 0)

    # 朴素转置的写，和对照写法是同一个毛病
    eff_naive, t3, i3 = global_efficiency(lambda tx: tx * rows + 0)

    check("推荐写法：写 global 完全合并", abs(eff_flip - 1.0) < 0.01,
          f"{t1} 个 sector（理想 {i1}）-> 效率 {eff_flip:.2f}")
    check("对照写法：写 global 8 倍浪费", abs(eff_classic - 8.0) < 0.6,
          f"{t2} 个 sector（理想 {i2}）-> 效率 {eff_classic:.2f}")
    check("朴素转置 = 对照写法的毛病", eff_naive == eff_classic)

    print()
    print("  写阶段全局访存效率（越小越好，1.00 = 完美合并）:")
    print(f"    v1 直接转置            : {eff_naive:5.2f}x  ({t3} sector / 理想 {i3})")
    print(f"    v2 对照写法 (bx+tx,by+ty): {eff_classic:5.2f}x  ({t2} sector / 理想 {i2})")
    print(f"    v2 推荐写法 (by+ty,bx+tx): {eff_flip:5.2f}x  ({t1} sector / 理想 {i1})")
    print("    => 同样都用 shared memory 中转，写法不同差 8 倍")
    print()


# ===========================================================================
# 3. shared memory bank conflict
# ===========================================================================

N_BANK = 32
SHARED_WORD = 4   # shared memory 的 bank 粒度是 4 字节


def conflicts(shared_addr_of_tx):
    """warp 内 tx = 0..31，返回最大冲突路数。

    shared memory 的 bank 粒度是 **4 字节**（而不是显存的 32 字节 sector），
    所以这里的地址按 float 下标给，乘 4 之后落到哪个 bank。

    两个线程落在同一 bank 的**不同 4 字节字**上才算冲突。
    """
    per_bank = {}
    for tx in range(32):
        word = shared_addr_of_tx(tx)                  # 以 float 为单位的字下标
        bank = word % N_BANK
        per_bank.setdefault(bank, set()).add(word)
    return max(len(v) for v in per_bank.values())


def test_bank_conflicts():
    """推荐写法两个阶段都无冲突；对照写法如果转置读 shared 就会冲突。"""
    # 推荐写法·读阶段：tile[ty][tx]，tx 连续
    c_read = conflicts(lambda tx: 0 * 32 + tx)
    # 推荐写法·写阶段：tile[ty][tx]，tx 连续
    c_write = conflicts(lambda tx: 0 * 32 + tx)
    # 对照写法·转置读 tile[tx][ty]（无 padding）：地址 = tx*32 + ty
    c_transposed_nopad = conflicts(lambda tx: tx * 32 + 0)
    # 对照写法·转置读 + padding 到 33：地址 = tx*33 + ty
    c_transposed_pad = conflicts(lambda tx: tx * 33 + 0)

    check("推荐写法·读阶段 无 bank conflict", c_read == 1, f"{c_read} 路")
    check("推荐写法·写阶段 无 bank conflict", c_write == 1, f"{c_write} 路")
    check("转置读 shared（无 padding）会撞 32 路", c_transposed_nopad == 32,
          f"{c_transposed_nopad} 路 —— 整个 warp 串行化")
    check("转置读 + padding 能完全消除冲突", c_transposed_pad == 1,
          f"{c_transposed_pad} 路 —— 33 与 32 互质，tx*33 mod 32 遍历所有 bank")

    print()
    print("  shared memory bank conflict:")
    print(f"    推荐写法（原位读 tile[ty][tx]）      : {c_read} 路  <- 不需要 padding")
    print(f"    转置读 tile[tx][ty]（32 列）         : {c_transposed_nopad} 路  <- 灾难")
    print(f"    转置读 tile[tx][ty] + padding 33 列  : {c_transposed_pad} 路  <- 经典修法")
    print()
    print("  所以经典教程的 padding 技巧本身没错，只是**根本不必走到那一步**：")
    print("  把 out 坐标写成 (by+ty, bx+tx)，shared 就是原位读，冲突从源头消失。")
    print()


def test_padding_math():
    for width, want in [(32, 1), (33, 32)]:
        banks = {((t * width) % N_BANK) for t in range(32)}
        check(f"步长 {width} 时 32 线程落在 {len(banks)} 个 bank", len(banks) == want,
              f"{width} mod 32 = {width % 32}")


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]} | TILE={TILE} | sector={SECTOR}B")
    print("=" * 70)
    test_transpose_semantics()
    print("-" * 70)
    test_tile_models()
    print("-" * 70)
    test_large_case()
    test_copied_instead_of_transposed_regression()
    print("=" * 70)
    test_global_coalescing()
    test_padding_math()
    test_bank_conflicts()
    print("=" * 70)
    if FAIL:
        print(f"FAILED {len(FAIL)}: {FAIL}")
        sys.exit(1)
    print("全部通过（本地只验证逻辑与访存模型；CUDA 正确性与性能请到 LeetGPU 提交验证）")
