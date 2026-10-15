"""6 堆硬币（每堆 24 枚，每堆全真或全假），真币 100g、假币 95g。
只称一次，说出每堆是真还是假。

暴力思路：
1. 枚举"从每堆各取几枚"——两堆取一样的枚数就永远分不清这两堆，所以只枚举互不相同的取法；
2. 对每种取法，把 64 种真假组合都称一遍，得到 64 个读数；
3. 64 个读数两两不同，就说明拿一次读数能唯一确定每堆真假。

运行：python ProblemSet/Coins/six_piles_one_weighing.py
输出：可行取法: (11, 17, 20, 22, 23, 24)
"""

from itertools import combinations, product

REAL, FAKE = 100, 95    # 真币、假币重量（克）
PILES, COINS = 6, 24    # 6 堆，每堆 24 枚


def weigh(takes, fake):
    """称一次的总重量：第 i 堆取 takes[i] 枚，fake[i]=1 表示这堆是假的。"""
    return sum((FAKE if f else REAL) * n for n, f in zip(takes, fake))


def can_tell(takes):
    """64 种真假组合称出来的重量是否两两不同（不同才说明能反推）。"""
    readings = {weigh(takes, fake) for fake in product((0, 1), repeat=PILES)}
    return len(readings) == 2 ** PILES


def main():
    # 1. 暴力枚举所有取法，打印能一次称出结果的
    for takes in combinations(range(1, COINS + 1), PILES):
        if can_tell(takes):
            print("可行取法:", takes)

    # 2. 拿找到的取法演示一次反推
    takes = (11, 17, 20, 22, 23, 24)
    fake = (0, 0, 1, 1, 1, 1)                        # 假装第 3、4、5、6 堆是假的
    reading = weigh(takes, fake)
    answer = [f for f in product((0, 1), repeat=PILES) if weigh(takes, f) == reading][0]
    print(f"第 {[i + 1 for i, v in enumerate(fake) if v]} 堆是假时读数 {reading}g，"
          f"反推得到第 {[i + 1 for i, v in enumerate(answer) if v]} 堆是假")


if __name__ == "__main__":
    main()
