import sys
from decimal import Decimal, getcontext, ROUND_HALF_UP

getcontext().prec = 60

ZERO = Decimal("0")
THRESHOLD = Decimal("0.005")
TWO_PLACES = Decimal("0.01")


def fmt(v):
    if abs(v) < THRESHOLD:
        return "0.00"

    v = v.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)

    if v == ZERO:
        return "0.00"

    return format(v, ".2f")


def solve():
    data = iter(sys.stdin.read().split())

    m = int(next(data))
    n = int(next(data))
    eps = Decimal(next(data))

    # 缩放向量和偏置向量
    weight = [Decimal(next(data)) for _ in range(n)]
    bias = [Decimal(next(data)) for _ in range(n)]

    for _ in range(m):
        l = int(next(data))
        a = Decimal(next(data))

        x = [Decimal(next(data)) for _ in range(n)]
        r = [Decimal(next(data)) for _ in range(n)]

        # 1. 残差融合（有效部分）
        z = [x[i] + a * r[i] for i in range(l)]

        # 2. Energy
        energy = sum((v * v for v in z), ZERO)

        # 3. RMS，注意 d = max(l, 1)
        d = max(l, 1)
        rms = (energy / Decimal(d) + eps).sqrt()

        # 4. Masked RMSNorm
        y = [ZERO] * n

        if rms > ZERO:
            for i in range(l):
                y[i] = z[i] / rms * weight[i] + bias[i]
        else:
            # 当 RMS=0 时，归一化项取 0
            # 有效位置保留 bias
            for i in range(l):
                y[i] = bias[i]

        # 5. 输出
        result = [fmt(v) for v in y]

        print(" ".join(result), "|", fmt(rms), "|", fmt(energy))


if __name__ == "__main__":
    solve()
