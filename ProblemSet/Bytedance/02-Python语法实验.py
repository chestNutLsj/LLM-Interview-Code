"""
Python 基础语法实验集 —— 用法: 先预测每条输出, 再运行对照。

运行: .venv/bin/python "ProblemSet/Bytedance/02-Python语法实验.py"
配套文档: 01-Python基础语法复习.md
"""

import copy

BAR = "=" * 72


def title(n, text):
    print(f"\n{BAR}\n{n}. {text}\n{BAR}")


# ---------------------------------------------------------------- 1
title(1, "变量是'名字绑定到对象', 赋值不复制")
a = [1, 2, 3]
b = a                 # 起别名, 不是拷贝
b.append(4)
print("a =", a, "| b =", b, "| a is b:", a is b)

# ---------------------------------------------------------------- 2
title(2, "浅拷贝 vs 深拷贝")
x = [[1, 2], [3, 4]]
shallow = x[:]                 # 外层新列表, 内层元素仍共享
shallow2 = list(x)             # 同上
deep = copy.deepcopy(x)        # 递归复制
shallow[0].append(99)
print("x        =", x)
print("shallow  =", shallow, " <- 内层被连带改了")
print("list(x)  =", shallow2, " <- 同样被连带改")
print("deep     =", deep, " <- 完全独立")

# ---------------------------------------------------------------- 3
title(3, "== 比较值, is 比较身份 (拿变量比, 别写 'x is 字面量', Python 会告警)")
one, one_f = 1, 1.0
print("one == one_f ->", one == one_f, "| one is one_f ->", one is one_f)
p, q = [1], [1]
print("p == q ->", p == q, "| p is q ->", p is q, " <- 内容一样, 但不是同一对象")
s1 = "abc"
s2 = "".join(["a", "b", "c"])          # 动态构造出来的新字符串对象
print("s1 == s2 ->", s1 == s2, "| s1 is s2 ->", s1 is s2, " <- 字符串别用 is 比!")
big1 = int("257")
big2 = 257
print("big1 == big2 ->", big1 == big2, "| big1 is big2 ->", big1 is big2,
      " <- 缓存/驻留是实现细节, 结论: 比'值'一律用 ==")

# ---------------------------------------------------------------- 4
title(4, "整数除法 // 向下取整, 取模符号跟除数")
print("7 / 2  =", 7 / 2, "   (真除法, 结果 float)")
print("7 // 2 =", 7 // 2, "| -7 // 2 =", -7 // 2, "  <- 不是 -3!")
print("7 % 3  =", 7 % 3, " | -7 % 3  =", -7 % 3)
print("divmod(-7, 3) =", divmod(-7, 3))
print("0.1 + 0.2 =", 0.1 + 0.2, " <- 浮点误差")

# ---------------------------------------------------------------- 5
title(5, "and / or 返回的是操作数, 不是 True/False")
print('0 or "默认值"   ->', 0 or "默认值")
print('"a" and "b"    ->', "a" and "b")
print("[] or {} or None ->", [] or {} or None)
print("True + True =", True + True, " <- bool 是 int 的子类")

# ---------------------------------------------------------------- 6
title(6, "真值测试: 假值只有这几个")
falsy = [0, 0.0, "", [], {}, set(), None, False]
print("bool 值:", [bool(v) for v in falsy])
print("容易误判: bool([0]) =", bool([0]), "| bool('False') =", bool("False"),
      "| bool(-1) =", bool(-1))

# ---------------------------------------------------------------- 7
title(7, "可变默认参数陷阱")
def bad(v, acc=[]):
    acc.append(v)
    return acc

print("bad(1) =", bad(1))
print("bad(2) =", bad(2), " <- 共享了同一个默认列表!")
print("bad(3) =", bad(3))

def good(v, acc=None):
    if acc is None:
        acc = []
    acc.append(v)
    return acc

print("good(1) =", good(1), "| good(2) =", good(2), " <- 独立")

# ---------------------------------------------------------------- 8
title(8, "作用域: 只读不用声明, 重新绑定要 nonlocal / global")
count = 0

def counter():
    n = 0
    def inc():
        nonlocal n            # 不加这行 -> UnboundLocalError
        n += 1
        return n
    return inc

def bump_global():
    global count
    count += 1

c = counter()
print("闭包计数:", c(), c(), c())
bump_global()
print("global 计数:", count)

# ---------------------------------------------------------------- 9
title(9, "列表操作与返回值 (sort 返回 None!)")
arr = [3, 1, 2]
ret = arr.sort()
print("arr.sort() 的返回值:", ret, "| 排序后 arr =", arr)
print("sorted(arr, reverse=True) =", sorted(arr, reverse=True), "| arr 未变:", arr)
arr.insert(1, 9)
print("insert(1, 9) ->", arr)
print("pop() 弹出:", arr.pop(), "| 现在 arr =", arr)
print("切片越界不报错: arr[0:100] =", arr[0:100])
print("arr[-1] =", arr[-1])

# ---------------------------------------------------------------- 10
title(10, "字符串不可变; 切片是拷贝")
s = "hello"
print("s[::-1] =", s[::-1], "| s[1:4] =", s[1:4], "| s.upper() =", s.upper())
print("s 本身没变:", s)
try:
    s[0] = "H"
except TypeError as e:
    print("s[0] = 'H' ->", type(e).__name__, ":", e)

# ---------------------------------------------------------------- 11
title(11, "推导式 / 生成器 / 二维数组的坑")
print("列表推导:", [i * i for i in range(5)])
print("字典推导:", {i: i * i for i in range(3)})
gen = (v * v for v in range(5))
print("生成器惰性: 第一次 next ->", next(gen), "| 剩下 list() ->", list(gen))
print("再次 list() ->", list(gen), " <- 生成器只能遍历一次")
print("推导式变量不外泄:", "v" not in dir())

grid_bad = [[0] * 3] * 2
grid_bad[0][0] = 9
print("[[0]*3]*2 然后改 [0][0]:", grid_bad, " <- 两行是同一个列表!")
grid_ok = [[0] * 3 for _ in range(2)]
grid_ok[0][0] = 9
print("[[0]*3 for _ in ...]:", grid_ok, " <- 正确")

# ---------------------------------------------------------------- 12
title(12, "zip / enumerate / 解包 / 合并字典")
names, scores = ["a", "b", "c"], [90, 80, 70]
print("zip:", list(zip(names, scores)))
print("enumerate(start=1):", list(enumerate(names, start=1)))
first, *rest = [1, 2, 3, 4]
print("first, *rest =", first, rest)
x, y = 1, 2
x, y = y, x
print("交换后 x, y =", x, y)
d1, d2 = {"a": 1}, {"a": 2, "b": 3}
print("{**d1, **d2} =", {**d1, **d2}, " <- 右边覆盖左边")

# ---------------------------------------------------------------- 13
title(13, "字典 / 集合常用")
d = {"a": 1}
print("d.get('z') =", d.get("z"), "| d.get('z', 0) =", d.get("z", 0))
print("setdefault('z', []) ->", d.setdefault("z", []), "| d =", d)
print("items():", list(d.items()))
print("set([3, 1, 1, 2]) =", set([3, 1, 1, 2]), " <- 去重, 无序")
s1, s2 = {1, 2, 3}, {2, 3, 4}
print("并/交/差:", s1 | s2, s1 & s2, s1 - s2)

# ---------------------------------------------------------------- 14
title(14, "for-else / while-else: 没被 break 才执行")
for i in range(3):
    pass
else:
    print("for-else: 执行了 (循环自然结束)")

for i in range(3):
    if i == 1:
        break
else:
    print("这行不会打印 (被 break 了)")

# ---------------------------------------------------------------- 15
title(15, "函数参数: 默认 / *args / 仅关键字 / **kwargs")
def f(a, b=2, *args, c=3, **kwargs):
    return a, b, args, c, kwargs

print("f(1) ->", f(1))
print("f(1, 4, 5, 6, c=7, d=8) ->", f(1, 4, 5, 6, c=7, d=8))

# ---------------------------------------------------------------- 16
title(16, "闭包晚绑定陷阱")
late = [lambda: i for i in range(3)]
print("晚绑定:", [fn() for fn in late], " <- 全是 2")
early = [lambda i=i: i for i in range(3)]
print("默认参数绑定:", [fn() for fn in early], " <- 0,1,2")

# ---------------------------------------------------------------- 17
title(17, "类属性 vs 实例属性")
class A:
    shared = []          # 类属性: 所有实例共享(可变对象时是坑)
    def __init__(self, v):
        self.v = v       # 实例属性

a1, a2 = A(1), A(2)
a1.shared.append("x")
print("a1.v =", a1.v, "| a2.v =", a2.v)
print("a1.shared =", a1.shared, "| a2.shared =", a2.shared, " <- 被共享了")
print("A.shared is a1.shared:", A.shared is a1.shared)

# ---------------------------------------------------------------- 18
title(18, "异常处理: try / except / else / finally")
def safe_int(text):
    try:
        v = int(text)
    except ValueError as e:
        print("  捕获 ValueError:", e)
        return None
    else:
        print("  没异常, 走 else")
        return v
    finally:
        print("  finally 总会执行")

print("safe_int('12') ->", safe_int("12"))
print("safe_int('abc') ->", safe_int("abc"))

# ---------------------------------------------------------------- 19
title(19, "类型注解只是注解, 运行时不校验")
def add(x: int, y: int) -> int:
    return x + y

print("add(1, 2) =", add(1, 2))
print("add('a', 'b') =", add("a", "b"), " <- 注解不强制, 照样跑")

# ---------------------------------------------------------------- 20
title(20, "判断 None / 节点身份: 用 is, 不用 ==")
val = None
print("val is None ->", val is None, "| val == None ->", val == None)
print("推荐写法: if val is None: ...")
