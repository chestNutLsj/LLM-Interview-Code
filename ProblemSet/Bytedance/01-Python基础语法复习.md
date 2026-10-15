# Python 基础语法复习（面试手写导向）

> 配套可运行实验: `02-Python语法实验.py`（**先预测输出，再运行对照**）
> 配套刷题总结: `00-总结-知识点与Python语法速查.md`
> 定位: 从"变量是什么"讲到"类怎么写"，都按"面试要用到"的深度讲；示例可直接复制运行。

---

## 目录
1. [执行模型与文件骨架](#1-执行模型与文件骨架)
2. [变量、对象与可变性（最核心）](#2-变量对象与可变性最核心)
3. [数据类型与运算符](#3-数据类型与运算符)
4. [字符串](#4-字符串)
5. [列表 / 元组 / 字典 / 集合](#5-列表--元组--字典--集合)
6. [控制流](#6-控制流)
7. [函数](#7-函数)
8. [类与对象](#8-类与对象)
9. [异常处理](#9-异常处理)
10. [迭代器与生成器](#10-迭代器与生成器)
11. [常用内置函数与标准库速查](#11-常用内置函数与标准库速查)
12. [类型标注](#12-类型标注)
13. [输入输出与测试骨架](#13-输入输出与测试骨架)
14. [面试高频易错 20 条](#14-面试高频易错-20-条)
15. [自测清单](#15-自测清单)

---

## 1. 执行模型与文件骨架

```python
#!/usr/bin/env python3          # 可选: shebang
# -*- coding: utf-8 -*-        # 可选: Python 3 默认 UTF-8, 一般不用写

"""模块文档字符串: 放在文件最上方, 用 help(模块) 看得到。"""

import sys                     # 标准库导入放最上面

def main() -> None:
    ...

if __name__ == "__main__":     # 只有"直接运行本文件"时才为 True; 被 import 时为 False
    main()
```

要点：
- **缩进就是语法**（不是格式）：同一代码块必须同一级缩进，官方风格 **4 空格**，**禁止 Tab 与空格混用**；
- 语句结尾**不写分号**（写了也能跑，但面试别写）；一行一条语句；
- 注释 `#`；多行字符串 `"""..."""` 常被当多行注释用；
- 变量**不需要声明类型**，类型在运行时绑定。

---

## 2. 变量、对象与可变性（最核心）

### 2.1 变量是"名字 → 对象"的绑定，赋值不复制

```python
a = [1, 2, 3]
b = a            # b 和 a 指向同一个列表对象
b.append(4)
print(a)         # [1, 2, 3, 4]  a 也"变了"
print(a is b)    # True
```

### 2.2 可变 vs 不可变

| 分类 | 类型 | 含义 |
|---|---|---|
| **不可变** | `int` `float` `bool` `str` `tuple` `frozenset` `None` | 对象一旦创建就不能改；"修改"其实是**新建对象** |
| **可变** | `list` `dict` `set`（以及自定义类实例） | 可以原地改内容，所有引用者都能看到 |

```python
s = "abc"
s2 = s.upper()   # 返回新字符串, s 不变
nums = (1, 2)
# nums[0] = 9    # TypeError: 'tuple' object does not support item assignment
```

### 2.3 赋值 / 浅拷贝 / 深拷贝（三层区分）

```python
import copy
x = [[1, 2], [3, 4]]

same  = x                  # 不复制: 同一对象
shallow = x[:]             # 浅拷贝: 外层新列表, 内层元素仍共享
shallow2 = list(x)         # 同上; copy.copy(x) 也一样
deep = copy.deepcopy(x)    # 深拷贝: 递归复制所有层

shallow[0].append(99)
print(x)        # [[1, 2, 99], [3, 4]]  内层被连带改了
print(deep)     # [[1, 2], [3, 4]]     完全独立
```

> 记忆：`=` 是起别名；`[:]`/`list()`/`copy.copy()` 只复制一层；嵌套结构要 `deepcopy`。

### 2.4 `==` 与 `is` 的区别

```python
print(1 == 1.0)      # True  值相等
print(1 is 1.0)      # False 不是同一个对象
p, q = [1], [1]
print(p == q, p is q)          # True False
print(None is None)            # True  (判断 None 永远用 is None)
print("abc" is "abc")          # True (字符串驻留, 实现细节, 别依赖)
```

面试规则：**比"值"用 `==`；比"是不是同一个对象/是不是 None"用 `is`**。LeetCode 里比较树/链表的节点用 `is`（如 LCA 题里 `root is p`）。

> 反向提醒：写 `x is 1`、`s is "abc"` 这种"`is` + 字面量"在 Python 3.8+ 会直接抛 `SyntaxWarning: "is" with a literal`——**比"值"一律用 `==`**；`is` 只用于 `None` 判断和"同一对象"语义（节点身份、哨兵比较）。

### 2.5 函数传参 = 传对象引用

```python
def f(lst, n):
    lst.append(n)      # 改的是同一个列表 -> 调用方可见
    n += 1             # int 不可变 -> 只是重新绑定局部名字, 调用方看不到
a, x = [], 5
f(a, x)
print(a, x)            # [..], 5
```
- 想避免副作用：传副本（`f(a[:])`）或函数内不改原对象；
- 想把结果带出来：`return` 新值（Python 鼓励这种"纯函数"风格）。

---

## 3. 数据类型与运算符

### 3.1 数值

```python
7 / 2      # 3.5    真除法, 结果一定是 float
7 // 2     # 3      向下取整(floor), 不是"截断"
-7 // 2    # -4     注意! 不是 -3
7 % 3      # 1      取模, 结果符号跟除数一致
-7 % 3     # 2
divmod(-7, 3)   # (-3, 2)   商是 floor(-7/3) = -3, 余数是 2
2 ** 10    # 1024   幂
0.1 + 0.2  # 0.30000000000000004  浮点误差, 比较用 abs(a-b) < 1e-9
float("inf"), float("-inf")   # 无穷, 常用于初始化最值
```

**`bool` 是 `int` 的子类**：`True + True == 2`，`sum([True, False]) == 1`。

### 3.2 逻辑运算返回的是"操作数"，不是 True/False（重要）

```python
0 or "默认"      # "默认"    (左边假 -> 返回右边)
"a" and "b"      # "b"      (左边真 -> 返回右边)
[] or {} or None # None
x = a or default        # 常用套路: a 为假值时取默认值
```

**短路**：`a and b` 中 `a` 为假就不算 `b`。写边界保护时很常用：`i >= 0 and nums[i] > 0`（顺序不能反，否则越界）。

### 3.3 真值测试

假值只有这几个：`0` `0.0` `""` `[]` `{}` `set()` `None` `False`。其它都真——注意 `[0]`、`"False"`、`-1` 都是**真**。

### 3.4 其它运算符

```python
1 < x < 10         # 链式比较, 等价 1 < x and x < 10
5 & 3, 5 | 3, 5 ^ 3, 5 << 1, 5 >> 1, ~5    # 位运算
3 in [1,2,3], "a" in "abc"                 # 成员运算
x = 10
if (y := x * 2) > 15:    # 海象运算符 3.8+: 表达式里赋值
    print(y)
```

Python **没有** `i++` / `--i` / `do-while` / `switch`（3.10+ 有 `match`）。

---

## 4. 字符串

```python
s = "hello"
s[0], s[-1]        # 'h', 'o'
s[1:4]             # 'ell'     切片: [start, end) 左闭右开
s[::-1]            # 'olleh'   反转(最常用)
s[::2]             # 'hlo'
len(s), "ell" in s # 5, True

# 不可变: 任何"修改"都返回新串
s.upper(), s.lower(), s.strip(), s.replace("l", "L")
s.split(","), "-".join(["a", "b"])     # 切割 / 拼接(join 里必须是 str)
s.startswith("he"), s.endswith("lo"), s.find("l"), s.count("l")
s.isdigit(), s.isalpha(), s.isspace()
ord("a"), chr(97)                       # 字符 <-> 编码

# f-string (推荐)
name, score = "Tom", 92.5
f"{name} 得了 {score:.1f} 分"       # 'Tom 得了 92.5 分'
f"{score=}, {len(name)=}"           # 3.8+: 带变量名调试输出
f"{3:03d}"                          # '003' 补零 (常用于编号/时间)
```

**易错**：`s[0] = "H"` → `TypeError`（不可变）。要改就 `s = "H" + s[1:]`。

---

## 5. 列表 / 元组 / 字典 / 集合

### 5.1 列表（最常用）

```python
a = [3, 1, 2]
a.append(4)            # 尾部加一个元素
a.extend([5, 6])       # 尾部加一批
a.insert(1, 9)         # 在下标 1 处插入
a.pop()                # 弹出并返回最后一个; a.pop(i) 弹出下标 i
del a[0]               # 按下标删除; a.remove(9) 按值删除
a.index(2)             # 找下标(不存在会 ValueError)
a.sort()               # 原地排序, 返回 None ← 易错!
sorted(a)              # 返回新列表, 原列表不动
a.sort(key=lambda x: -x)           # 自定义键
a.reverse()            # 原地反转, 返回 None
a[::-1]                # 反转副本
a[1:3] = [7, 8, 9]     # 切片赋值(长度可变)
a[10:20]               # 越界切片不报错 -> []
```

**复杂度**：尾部 append/pop O(1)；按下标插/删 O(n)；`in` 查找 O(n)。

**反转的三个写法（高频对比题）**：

| 写法 | 是否改原对象 | 返回值 | 适用对象 | 额外空间 |
|---|---|---|---|---|
| `a.reverse()` | **原地反转** | **`None`**（`b = a.reverse()` 是经典 bug） | 只有 list | O(1) |
| `a[::-1]` | 不改，返回**新列表** | 反转后的新列表（**浅拷贝**） | 支持切片的一切：list/str/tuple/range | O(n) |
| `reversed(a)` | 不改，返回**迭代器** | `list_reverseiterator`，惰性 | 有 `__reversed__`/序列 | O(1) |

- 反向**遍历**用 `for x in reversed(a)`；要**新副本**用 `a[::-1]`；**省内存原地**用 `a.reverse()`；
- 字符串没有 `.reverse()`（`'abc'.reverse()` → `AttributeError`），只能 `s[::-1]`；
- 实测（100 万元素 × 100 次）：`reverse()` 0.014s vs `[::-1]` 0.157s，差约 10 倍（一个原地交换、一个每次分配新列表）。

### 5.2 元组：不可变、可哈希（能当 dict 的 key）

```python
t = (1, 2, 3)
one = (1,)          # 单元素元组必须带逗号! (1) 是整数
a, b = t[0], t[1]
x, y = y, x         # 交换(本质是元组打包/解包)
first, *rest = [1, 2, 3, 4]      # first=1, rest=[2,3,4]
```

### 5.3 字典

```python
d = {"a": 1}
d["b"] = 2
d.get("z")              # None (不存在不报错)
d.get("z", 0)           # 默认值
if "z" in d: ...        # 判断键存在
del d["a"]; d.pop("b", None)
for k, v in d.items(): ...
d.keys(), d.values()
d.setdefault("cnt", []).append(1)     # 分组常用套路
d.update({"c": 3})
{**d1, **d2}            # 合并(右边覆盖左边)
# 3.7+ 保证按插入顺序遍历
```

### 5.4 集合：去重 + O(1) 成员测试

```python
s = {1, 2, 3}          # 空集合必须 set(), {} 是空字典
s.add(4); s.discard(1)          # discard 不存在也不报错
s.remove(2)                     # remove 不存在会 KeyError
a | b, a & b, a - b, a ^ b      # 并/交/差/对称差
s = set(nums)                   # 去重(不保序)
```

### 5.5 推导式（Python 特色，面试写起来快）

```python
[k * k for k in range(5)]                    # 列表
{k: k * k for k in range(3)}                 # 字典
{k for k in range(5) if k % 2}               # 带条件
sum(x for x in a if x > 0)                   # 生成器表达式(省内存)
[[0] * n for _ in range(m)]                  # 建二维数组(正确做法)
# 错误示范: [[0] * n] * m  -> m 行是同一个列表!
```

---

## 6. 控制流

```python
if x > 0:
    ...
elif x == 0:
    ...
else:
    ...

y = "正" if x > 0 else "非正"        # 三元表达式

for i in range(n):        # 0..n-1  (range 惰性, 不生成列表)
for i in range(n - 1, -1, -1):       # 倒着数
for i, v in enumerate(nums):         # 同时拿下标和值
for a, b in zip(A, B):               # 并行遍历(取短)
for k, v in d.items(): ...

while cond:
    ...
    if xxx: break        # 跳出整个循环
    if yyy: continue     # 跳过本次, 进入下次
else:                    # for/while 的 else: 只有"没被 break"时才执行
    ...
```

**易错**：`while` 里的指针忘记自增 → 死循环；`for` 里改列表长度 → 逻辑混乱。

---

## 7. 函数

```python
def f(a, b=2, *args, c=3, **kwargs):
    """a: 位置参数; b: 默认参数; args: 多余位置参数(tuple);
       c: 仅关键字参数; kwargs: 多余关键字参数(dict)"""
    return a, b, args, c, kwargs

f(1)                    # (1, 2, (), 3, {})
f(1, 4, 5, 6, c=7, d=8) # (1, 4, (5, 6), 7, {'d': 8})
```

- **多返回值**其实是返回一个元组，可以直接解包：`lo, hi = helper()`
- **没有返回值就是 `None`**（忘了 `return` 是最高频 bug）
- 调用时可写关键字：`f(a=1, c=9)`，可读性好

### 7.1 默认参数陷阱（必考）

```python
def bad(v, acc=[]):        # 默认值只在定义时创建一次, 所有调用共享!
    acc.append(v); return acc
bad(1), bad(2)             # ([1], [1, 2]) ← 第二次拿到脏数据

def good(v, acc=None):
    if acc is None:
        acc = []
    acc.append(v); return acc
```

### 7.2 作用域 LEGB 与 global / nonlocal

查找顺序：**L**ocal → **E**nclosing → **G**lobal → **B**uiltin。

```python
def outer():
    n = 0
    def inner():
        nonlocal n          # 声明"我要改外层函数的 n"
        n += 1
        return n
    return inner
```
- 只**读**外层变量：不用声明；
- 要**重新绑定**（`x = ...`、`x += 1`）：`nonlocal`（外层函数变量）或 `global`（模块级变量）；
- 改对象内容（`lst.append`）**不需要**声明——因为没重新绑定名字；
- 忘了声明 → `UnboundLocalError`。

### 7.3 lambda、闭包、装饰器

```python
key = lambda x: (x[1], -x[0])          # 匿名函数(常配合 sorted/max/min)
funcs = [lambda: i for i in range(3)]  # 晚绑定陷阱: 三个都是 2!
# 想要 0/1/2: [lambda i=i: i for i in range(3)]

def deco(fn):                          # 装饰器: 接收函数返回函数
    def wrapper(*args, **kwargs):
        print("before")
        out = fn(*args, **kwargs)
        print("after")
        return out
    return wrapper

@deco
def hello(): print("hi")
```

### 7.4 递归

```python
import sys
sys.setrecursionlimit(10000)    # 默认约 1000, 深递归要调大
```
Python **不做尾调用优化**，深度受栈限制（见第 6/10 题的递归讨论）。

---

## 8. 类与对象

```python
class Point:
    kind = "点"                     # 类属性: 所有实例共享(修改要小心)

    def __init__(self, x, y):       # 构造函数, 第一个参数固定是 self
        self.x = x                  # 实例属性
        self.y = y

    def norm2(self):                # 实例方法: 至少一个 self
        return self.x ** 2 + self.y ** 2

    @staticmethod
    def origin():                   # 静态方法: 没有 self/cls, 当普通函数用
        return Point(0, 0)

    @classmethod
    def from_tuple(cls, t):         # 类方法: 第一个参数是类本身
        return cls(t[0], t[1])

    def __str__(self):              # print() 时显示
        return f"({self.x}, {self.y})"

    def __repr__(self):             # 调试显示 / 容器里显示
        return f"Point({self.x}, {self.y})"
```

要点与坑：
1. **实例方法第一个参数永远是 `self`**；写成工具函数要么加 `@staticmethod`，要么挪出类（第 9 题踩过：类里写 `def lower_bound(a, target)`，用 `self.lower_bound(x, y)` 调会多传一个 self → `TypeError`）；
2. **实例属性 vs 类属性**：`self.x = ...` 是实例属性；类属性被所有实例共享，若它是**可变对象**（如 `shared = []`），一个实例改了全都能看到；
3. **继承与 `super()`**：`class Dog(Animal): def __init__(...): super().__init__(...)`；
4. **常用魔术方法**：`__init__` 构造、`__str__`/`__repr__` 显示、`__eq__` 相等、`__hash__` 哈希、`__len__` 长度、`__iter__` 可迭代、`__getitem__` 下标；定义了 `__eq__` 而没定义 `__hash__` 会让实例**不可哈希**（不能进 set / 当 dict key）；
5. `@dataclass` 自动生成 `__init__/__repr__/__eq__`（写数据类省事）；
6. `__slots__ = ("val", "next")` 限制属性、省内存（本仓库 ListNode/TreeNode 就用了）。

---

## 9. 异常处理

```python
try:
    v = int("abc")
except (ValueError, TypeError) as e:     # 可一次捕获多种
    print("出错:", e)
except Exception as e:                   # 兜底(谨慎使用, 别吞掉 bug)
    raise
else:
    print("没异常才执行")
finally:
    print("无论如何都执行(收尾/关文件)")

raise ValueError("非法参数")             # 主动抛
class MyError(Exception): ...            # 自定义异常
```

常见异常对照：

| 异常 | 典型原因 |
|---|---|
| `IndexError` | 下标越界、空列表取 `[0]` |
| `KeyError` | `d[k]` 键不存在（用 `d.get`） |
| `ValueError` | 类型对但值不对，如 `int("abc")` |
| `TypeError` | 类型不对：`'NoneType' is not iterable`（忘了 return）、`int + str` |
| `AttributeError` | `None.next`（没判空） |
| `UnboundLocalError` | 闭包赋值没 `nonlocal` |
| `ZeroDivisionError` | 除以 0 |
| `RecursionError` | 递归太深（默认 ~1000） |
| `IndentationError` / `SyntaxError` | 缩进/冒号/全角标点 |

风格建议（EAFP）：Python 偏爱"先做、出错再处理"：`try: v = d[k] except KeyError: ...`。

---

## 10. 迭代器与生成器

```python
it = iter([1, 2, 3]); next(it)          # 1
def gen(n):                             # 生成器函数: 有 yield
    for i in range(n):
        yield i * i
g = gen(3); list(g)                     # [0, 1, 4]
squares = (i * i for i in range(5))     # 生成器表达式(惰性, 省内存)
```
- 生成器**只能遍历一次**；
- `for` 能遍历的对象叫"可迭代对象"（list/dict/set/str/文件/生成器…）；
- 面试常问："为什么生成器省内存" → 惰性求值，不一次性创建全部元素。

---

## 11. 常用内置函数与标准库速查

```python
len / range / type / isinstance(x, int) / id(x)
sum / min / max / abs / round(x, 2) / pow
sorted(it, key=..., reverse=True) / reversed(seq)
enumerate(it, start=0) / zip(a, b) / map(f, it) / filter(f, it)
any(it) / all(it) / all(x > 0 for x in a)
print(*args, sep=",", end="\n") / input()

import heapq                 # 最小堆; 最大堆存负数
heapq.heappush(h, x); heapq.heappop(h); heapq.heapify(a)
from bisect import bisect_left, bisect_right    # 有序数组二分
from collections import Counter, defaultdict, deque, OrderedDict
from itertools import permutations, combinations, accumulate
import math                  # math.inf, math.gcd, math.isqrt
import copy                  # copy.copy / copy.deepcopy
```

---

## 12. 类型标注

```python
from typing import Optional, List, Dict, Set, Tuple

def f(x: int, y: Optional[str] = None) -> list[int]:
    ...

nums: list[int] = []          # 3.9+ 可直接 list[int]
val: int | None = None        # 3.10+ 才支持 X | None
```
- **注解只是注解，运行时不校验**（`f("a", "b")` 照样跑）；
- 面试机可能是 Python 3.8：`list[int]` / `X | None` 会 `TypeError`/`SyntaxError`，稳妥写 `Optional[int]` / `List[int]`，或者干脆不写标注；
- 本仓库用 `.venv`（3.14），可以放心用新语法。

---

## 13. 输入输出与测试骨架

```python
# 读一行整数
n = int(input())
# 读一行多个整数
nums = list(map(int, input().split()))
# 读多行直到结束
import sys
data = sys.stdin.read().split()
it = iter(data); n = int(next(it))

# 输出
print(a, b, sep=" ", end="\n")
print(f"{ans:.0f}")                     # 格式化
```

**本地测试骨架**（本仓库每题都是这个模式）：

```python
if __name__ == "__main__":
    tests = [((1, 2), 3), ((0, 0), 0)]
    all_ok = True
    for args, expected in tests:
        got = solution(*args)
        ok = got == expected
        all_ok &= ok
        print(f"[{'OK ' if ok else 'FAIL'}] args={args} got={got} expected={expected}")
    print("ALL PASSED" if all_ok else "SOME FAILED")
```

链表/树题模板（背下来）：

```python
class ListNode:
    def __init__(self, val=0, next=None):
        self.val, self.next = val, next

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right

dummy = tail = ListNode()     # 哨兵: 结果链/删除头节点时必备
...
return dummy.next
```

---

## 14. 面试高频易错 20 条

**会当场编译不过的：**
1. 中文**全角标点**（`，` `：` `（` `"`）——中文输入法下头号杀手；
2. `def` / `if` / `for` / `while` / `else` 后面漏**冒号**；
3. **缩进**不一致、Tab 与空格混用；
4. **函数体为空**：写 `pass` / `...` / `raise NotImplementedError`；
5. 类型标注用了高版本语法（`X | None` 需 3.10+）；
6. **同名函数定义两次**（后定义覆盖前定义，本仓库第 3、5 题踩过）；
7. 括号/引号不闭合，多行表达式没加括号。

**会跑出错误结果的：**
8. **忘了 `return`** → 函数返回 `None`；
9. 闭包赋值没写 `nonlocal` → `UnboundLocalError`；
10. **可变默认参数** `def f(a=[])` 跨调用共享；
11. `a.sort()` 以为返回新列表（其实返回 `None`；要副本用 `sorted(a)`）；
12. `[[0]*n]*m` 建二维数组 → m 行是同一个列表；
13. 循环条件写成"两个指针都还在范围"，而正确语义是"还有工作没做完"（第 11 题）；
14. `and`/`or` 的顺序写反导致越界（`nums[i] > 0 and i >= 0` ✗）；
15. 浅拷贝当深拷贝用（嵌套结构仍共享）；
16. 用 `==` 比较 `None` / 节点身份（应该用 `is`）；
17. `while` 里指针忘记推进 → 死循环；
18. 递归太深没调 `setrecursionlimit` → `RecursionError`；
19. 遍历 list 的同时删元素 → 漏元素；
20. 整数除法 `//` 对负数的行为（`-7 // 2 == -4`）。

---

## 15. 自测清单

能**不看答案**说清楚下面每一条，就算复习到位了：

1. `a = [1]; b = a; b.append(2)` 后 `a` 是什么？为什么？
2. 浅拷贝和深拷贝的区别？`x[:]` 属于哪种？
3. `==` 与 `is` 各用在什么场景？判断 `None` 用哪个？
4. `7 // 2`、`-7 // 2`、`-7 % 3` 分别是多少？
5. `0 or "x"`、`"a" and "b"` 返回什么？为什么这不是 `True/False`？
6. 哪些值是假值？`[0]` 是真还是假？
7. `def f(a=[])` 有什么坑？怎么改？
8. `nonlocal` 与 `global` 各解决什么问题？什么情况下不需要声明？
9. `lst.sort()` 和 `sorted(lst)` 的区别？
10. 为什么 `(1)` 不是元组，`(1,)` 才是？
11. 列表/字典/集合的增删查复杂度大致是多少？
12. 列表推导式和生成器表达式的区别（内存、能否重复遍历）？
13. `for...else` 的 `else` 什么时候执行？
14. 类属性写成可变对象（`shared = []`）会出什么问题？
15. 实例方法为什么第一个参数必须是 `self`？`@staticmethod` 什么时候用？
16. `try/except/else/finally` 四段分别在什么时候执行？
17. 生成器为什么省内存？能不能遍历两次？
18. 类型注解运行时会被校验吗？`list[int]` 需要哪个版本？
19. 链表题为什么常用 `dummy = tail = ListNode()` 哨兵？
20. 说出 5 个你最可能写错的语法点，并各写一行"正确示范"。
