# 00 · Python 基础复习笔记

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：速查表 → 最小代码 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错，**Tip** 是延伸；📝 是自己练习时踩过的坑
> - 代码里 `# →` 后面是输出，示例适用 Python 3.10+
> - 环境搭建见 [环境准备](environment.md)，课程 notebook 和练习代码在 [code/](code/)

<a id="toc"></a>

| # | 章节 | 复习时先回答 |
| :-: | --- | --- |
| 1 | [🧱 变量、类型与常用方法](#ch01) | 给列表起一个新名字和复制列表，分别会改变什么？ |
| 2 | [🔀 条件、循环与格式化输出](#ch02) | 一批文本里既有空行又有结束标记，哪些行会被保留？ |
| 3 | [🔁 遍历、推导式与排序](#ch03) | 并排遍历两份长度不同的数据时，哪条记录会消失？ |
| 4 | [🧩 函数、参数与作用域](#ch04) | 省略列表参数，为什么可能拿到上一次的内容？ |
| 5 | [🐞 异常与调试](#ch05) | traceback 里哪一行是报错位置，哪一行是调用方？ |
| 6 | [📂 文件、正则与数据格式](#ch06) | 换个目录运行脚本，为什么同一个相对路径会指向别处？ |
| 7 | [📦 模块、包、脚本与 Notebook](#ch07) | 直接运行和被导入，哪些语句会分别执行？ |
| 8 | [🏗️ 类与对象](#ch08) | 同一个类的两个实例，为什么能读到不同的属性值？ |
| 9 | [⚙️ 迭代器、生成器与装饰器](#ch09) | 调用带装饰器的生成器函数时，哪一行先执行？ |
| 10 | [⚡ 并发基础](#ch10) | 调用协程函数后，函数体从什么时候开始执行？ |

---

<a id="ch01"></a>

## 🧱 1. 变量、类型与常用方法

> [!NOTE]
> **读法**：看到赋值语句，先看右边产生了什么对象，再看左边的名字指向哪里。

| 类型 | 例子 | 特点 |
| --- | --- | --- |
| `int` / `float` / `complex` | `25` / `19.99` / `3 + 4j` | 数字；`int` 没有大小上限 |
| `bool` | `True` / `False` | 是 `int` 的子类 |
| `None` | `None` | 表示“没有值” |
| `str` | `'a'`、`"a"`、`"""多行"""` | 有序、不可变 |
| `list` | `[1, "a", [2]]` | 有序、可变、可重复，可以混放不同类型 |
| `tuple` | `(10.5, 20.3)` | 有序、不可变 |
| `dict` | `{"ID": 123}` | 键值对，键唯一；3.7 起保持插入顺序 |
| `set` | `{1, 2}` | 无序、可变、自动去重 |

**选择**：要顺序 → 列表；按名字查 → 字典；去重 / 判断在不在 → 集合；固定结构 → 元组。

| 通用操作 | 例子 → 结果 |
| --- | --- |
| 看类型 | `type(25)` → `<class 'int'>`；`isinstance(2.5, (int, float))` → `True` |
| 长度 / 成员 | `len("王小明")` → `3`；`"b" in ["a", "b"]` → `True`（对字典查的是键） |
| 类型转换 | 用同名函数：`int()` `float()` `str()` `bool()` `list()` `tuple()` `set()` `dict()`；`list()` / `tuple()` / `set()` 只接收一个可迭代对象，`list(1, 4, 5)` 报 `TypeError` |

### 1.1 数字

| 运算 / 函数 | 例子 → 结果 |
| --- | --- |
| `+ - * **` | `3 ** 2` → `9`；`-2 ** 2` → `-4`（先算乘方，再取负） |
| `/` 除 | `10 / 5` → `2.0`（结果总是 `float`） |
| `//` 整除、`%` 取余 | `10 // 3` → `3`，`103 % 100` → `3`；两个都要：`divmod(17, 5)` → `(3, 2)` |
| `+=` `-=` `*=` `/=` | `count += 1` 就是 `count = count + 1` |
| `abs()` / `round()` | `abs(-3)` → `3`；`round(3.14159, 2)` → `3.14` |
| `max()` / `min()` / `sum()` | `max(3, 7)` → `7`；`sum([1, 2, 3])` → `6` |
| 转换 | `int("2") * 3` → `6`；`int(3.9)` → `3`；`float("2.5")` → `2.5`；`str(25)` → `'25'` |
| 复数 | `(3 + 4j) * (2 - 1j)` → `(10+5j)` |

> [!WARNING]
> - `//` 向下取整，`int()` 直接截掉小数：`-7 // 2` → `-4`，`int(-3.9)` → `-3`。
> - `round(2.5)` → `2`，`round(3.5)` → `4`：正好一半时取偶数。
> - `0.1 + 0.2 == 0.3` 为 `False`（结果是 `0.30000000000000004`），比较小数写 `abs(a - b) < 1e-9`。
> - `int("2.5")` 报 `ValueError`，要写 `int(float("2.5"))`。

<a id="s1-2"></a>

### 1.2 布尔与 `None`

| | 结论 |
| --- | --- |
| `True` / `False` | 比较运算的结果；`bool` 是 `int` 的子类，`True + True` → `2` |
| 真值 | `False`、`None`、`0`、`""`、空容器为假，其余都为真：`bool("False")` → `True`；`if` / `while` 后面可以直接写任何对象 |
| `None` | 表示“没有值”，常用来初始化；函数没写 `return` 就返回 `None` |

> [!WARNING]
> `None` 不能参与加减乘除；判断写 `x is None`。

### 1.3 字符串 `str`

| 写法 | 例子 → 结果 |
| --- | --- |
| 引号 | `'a'` 和 `"a"` 等价；只有三引号能跨行 |
| 转义 | `\n` 换行、`\t` 制表符、`\\` 反斜杠、`\'` 单引号；加 `r` 前缀不转义：`r"C:\new"` |
| 取 | `s = "Python"`：`s[0]` → `'P'`，`s[-1]` → `'n'`，`s[1:3]` → `'yt'`，`s[::-1]` → `'nohtyP'` |
| 拼接 / 重复 / 包含 | `"王" + "小明"` → `'王小明'`；`"2" * 3` → `'222'`；`"file" in "files"` → `True` |

| 方法（都返回新值，原字符串不变） | 例子 → 结果 |
| --- | --- |
| `strip()` / `lstrip()` / `rstrip()` | `"  hi \n".strip()` → `'hi'`（去两端空格、`\t`、`\n`）；`lstrip` 只去左边，`rstrip` 只去右边 |
| `split(sep)` / `split()` | `"a,b".split(",")` → `['a', 'b']`；不传参按任意空白切：`" a  b ".split()` → `['a', 'b']` |
| `sep.join(列表)` | `"/".join(["a", "b"])` → `'a/b'`（元素必须都是字符串） |
| `replace(old, new)` | `"王小明".replace("王", "W")` → `'W小明'`（默认替换所有） |
| `find()` / `index()` | `"abc".find("c")` → `2`；找不到时 `find` 返回 `-1`，`index` 报 `ValueError` |
| `count()` | `"a-b-a".count("a")` → `2` |
| `startswith()` / `endswith()` | `"我是王小明".startswith("我是")` → `True`；`"a.py".endswith(".py")` → `True` |
| `lower()` / `upper()` / `title()` | `"hello LLMers".title()` → `'Hello Llmers'` |
| `isdigit()` / `isalpha()` / `isspace()` | `"2026".isdigit()` → `True`，`"3.5".isdigit()` → `False` |
| `encode()` | `"王".encode("utf-8")` → `b'\xe7\x8e\x8b'`（转成 `bytes`，见 [6.1](#s6-1)） |

格式化（`%`、`format`、f-string）见[第 2 章](#ch02)。

```python
text = """
第一行
"""
print(repr(text))              # → '\n第一行\n'（紧跟三引号的换行也算内容）
print(r"C:\new", "C:\new")     # → C:\new C: ⏎ ew（没加 r 时 \n 被当成换行）
```

> [!WARNING]
> - 字符串不可变：`s[0] = "x"` 报 `TypeError`；方法只返回新字符串，只写 `s.strip()` 不赋值等于没做。
> - `split(" ")` 遇到连续空格会切出空串：`" a  b ".split(" ")` → `['', 'a', '', 'b', '']`。
> - 中文逗号 `，` 和英文逗号 `,` 是不同的字符，`"a，b".split(",")` 切不开。
> - `"新文件-" + 1` 报 `TypeError`，要写 `"新文件-" + str(1)` 或 f-string。
> - 课程“字符串操作”那格里标着“结尾”的两行用的是 `startswith`，应为 `endswith`。

### 1.4 列表 `list`

| 操作 | 写法 | 说明 |
| --- | --- | --- |
| 创建 | `[]`、`[1, "a", [2]]`、`list("ab")`、`list(range(5))` | `list("ab")` → `['a', 'b']`，`list(range(5))` → `[0, 1, 2, 3, 4]` |
| 取 / 改 | `xs[0]`、`xs[-1]`、`xs[1:3]`、`xs[0:-2]`、`xs[::-1]`；`xs[0] = 9` | 切片含头不含尾，返回新列表；下标越界报 `IndexError`，切片越界不报错 |
| 增 | `append(x)`、`extend(列表)`、`insert(i, x)`、`xs + ys` | `append` 把 `x` 整个当成一个元素，`extend` 逐个加入；`+` 生成新列表 |
| 删 | `del xs[i]`、`remove(值)`、`pop()` / `pop(i)`、`clear()` | `remove` 只删第一个匹配的值；`pop` 删掉并返回该元素，默认最后一个 |
| 查 | `x in xs`、`index(x)`、`count(x)` | |
| 排序 / 反转 | `sort()`、`reverse()` | 原地修改，返回 `None`；要新列表用 `sorted(xs)`、`xs[::-1]`（见[第 3 章](#ch03)） |
| 统计 | `len()`、`max()`、`min()`、`sum()` | 元组、集合也能用 |
| 复制 | `copy()`、`xs[:]`、`list(xs)` | 都是浅拷贝（见 [1.8](#s1-8)） |

```python
xs = [1, 3, 5, 7]
xs.insert(1, 99)                  # 插到索引 1 的位置
xs.append([8, 9])                 # [8, 9] 整个算一个元素
xs.extend([8, 9])                 # 8、9 逐个加入
print(xs)                         # → [1, 99, 3, 5, 7, [8, 9], 8, 9]
print(xs.pop(), xs.pop(0))        # → 9 1
xs.remove(8)                      # 删第一个等于 8 的元素
del xs[-1]
print(xs, xs.index(5), len(xs))   # → [99, 3, 5, 7] 2 4
```

> [!WARNING]
> - `remove()`、`index()` 找不到值都报 `ValueError`，不确定时先 `if x in xs:`。
> - `[[]] * 3` 里的三个元素是同一个列表，改一个三个都变；要三个独立的列表写 `[[] for _ in range(3)]`。

### 1.5 元组 `tuple`

| 操作 | 写法 → 结果 |
| --- | --- |
| 创建 | `(10.5, 20.3)`；不加括号也行：`t = 1, 2`；单元素必须带逗号 `(5,)`；`tuple([1, 4, 5])` → `(1, 4, 5)` |
| 取 | 和列表一样：`files[1]`、`files[-1]`、切片、`len()`、`in` |
| 方法 | 只有两个：`(1, 2, 1).count(1)` → `2`，`(1, 2, 1).index(2)` → `1` |
| 解包 | `x, y = point`；一行给多个变量赋值 `a, b = 1, 2`；交换 `a, b = b, a`；`first, *rest = [1, 2, 3]` 得到 `rest = [2, 3]` |
| 用途 | 函数返回多个值（[第 4 章](#ch04)）、字典的键、不允许修改的固定结构 |

> [!WARNING]
> `(5)` 只是整数 5；改元素报 `TypeError`；但元组里的列表仍能改（见 [1.8](#s1-8)）。

### 1.6 字典 `dict`

| 操作 | 写法 | 说明 |
| --- | --- | --- |
| 创建 | `{"ID": 123}`、`{}`、`dict(name="Alice", age=18)`、`dict(zip(keys, values))`、`dict.fromkeys(keys, 0)` | 键必须可哈希：字符串、数字可以，列表不行，元组要求每个元素都可哈希 |
| 查 | `d[k]`、`d.get(k)`、`d.get(k, 默认)`、`k in d` | `d[k]` 缺键报 `KeyError`；`get` 缺键返回 `None` 或默认值；`in` 查的是键 |
| 增 / 改 | `d[k] = v`、`update({..})`、`d1 \| d2`、`setdefault(k, 默认)` | 键已存在就覆盖值，位置不变；`setdefault` 只在缺键时写入，返回该键的值 |
| 删 | `del d[k]`、`pop(k)` / `pop(k, 默认)`、`popitem()`、`clear()` | `pop` 返回被删的值，缺键又没给默认值时报 `KeyError`；`popitem` 删最后插入的一对 |
| 遍历 | `keys()`、`values()`、`items()` | `for k in d` 等于遍历键 |
| 复制 | `copy()`、`dict(d)` | 浅拷贝 |

```python
files = {"ID": 123, "books": [1, 2]}
files["ID"] = 222                               # 键已存在：改值
files["name"] = "wxm"                           # 键不存在：新增
print(files.get("age"), files.get("age", 0), "age" in files)   # → None 0 False
print(files.pop("books"), files)                # → [1, 2] {'ID': 222, 'name': 'wxm'}
for k, v in files.items():
    print(k, v)                                 # → ID 222 ⏎ name wxm

groups = {}
for word in ["apple", "avocado", "banana"]:
    groups.setdefault(word[0], []).append(word)  # 按首字母分组
print(groups)                                   # → {'a': ['apple', 'avocado'], 'b': ['banana']}
```

> [!WARNING]
> - 遍历字典时增删键报 `RuntimeError`，要遍历键的副本：`for k in list(d):`。
> - `update()` 和 `|` 遇到相同的键，用后面的值覆盖。
> - 课程里说“字典无序、要用 `collections.OrderedDict`”已过时：3.7 起普通字典就保证插入顺序。

### 1.7 集合 `set`

| 操作 | 写法 → 结果 |
| --- | --- |
| 创建 | `{1, 2, 3, 3, 4}` → `{1, 2, 3, 4}`；`set([1, 1, 2])` → `{1, 2}`；空集合只能写 `set()`，`{}` 是空字典 |
| 增 | `add(x)` 加一个；`update([..])` 加多个 |
| 删 | `remove(x)`（不存在报 `KeyError`）、`discard(x)`（不存在也不报错）、`pop()`（删掉并返回任意一个）、`clear()` |
| 查 | `x in s`：平均 O(1)，列表要逐个比较 O(n)；反复查同一批数据，先花 O(n) 建一个集合 |
| 运算 | 交 `a & b`（`intersection`）、并 `a \| b`（`union`）、差 `a - b`（`difference`）、对称差 `a ^ b`（`symmetric_difference`） |
| 关系 | 子集 `a <= b`（`issubset`）、超集 `a >= b`（`issuperset`）、没有共同元素 `a.isdisjoint(b)` |
| 去重 | `list(set(xs))` 会打乱顺序；保留顺序：`list(dict.fromkeys([3, 1, 3, 2]))` → `[3, 1, 2]` |
| `frozenset` | 不可变的集合，可以当字典的键或另一个集合的元素 |

```python
a = {"file1", "file3", "file5"}
b = {"file1", "file3", "file6"}
print(sorted(a & b), sorted(a | b))   # → ['file1', 'file3'] ['file1', 'file3', 'file5', 'file6']
print(a - b, b - a)                   # → {'file5'} {'file6'}
```

> [!WARNING]
> - 集合无序：不能下标访问（`s[0]` 报 `TypeError`），打印顺序也不固定。
> - `a - b` 和 `b - a` 不一样；课程把 `difference` 的结果标成了“补集”，其实是差集。
> - 元素和字典的键一样必须可哈希：`{[1, 2]}` 报 `TypeError`。

<a id="s1-8"></a>

### 1.8 引用、可变与复制

| 对象 | 结论 |
| --- | --- |
| `==` / `is` | 比较值 / 是不是同一个对象（`is` 只用来判断 `None`） |
| 可变 | 列表、字典、集合：原地修改，所有指向它的名字都看得到 |
| 不可变 | 数字、字符串、元组：`s += "x"` 是生成新对象再改指向；元组固定的是元素引用，里面的列表内容仍能改 |
| 复制 | `a.copy()` 浅拷贝（只复制外层），`copy.deepcopy(a)` 深拷贝（递归复制） |

```python
import copy

a = [[1], [2]]
alias = a                        # 别名：同一个对象
shallow, deep = a.copy(), copy.deepcopy(a)
shallow[0].append(9)             # 改内层：浅拷贝和原列表共享内层
print(alias is a, shallow == a, shallow is a)   # → True True False
print(a, deep)                   # → [[1, 9], [2]] [[1], [2]]
```

> [!WARNING]
> `b = a` 不复制数据，只是多了一个名字。

🧪 **读代码题 ①**：三次打印分别是什么？

```python
scores = [70, 80]
alias = scores
backup = scores.copy()

alias.append(90)
alias = [100]
print(scores)
print(backup)
print(alias)
```

<details><summary>💡 看答案</summary>

`[70, 80, 90]`、`[70, 80]`、`[100]`：`append` 时 `alias` 还指向原列表，`alias = [100]` 只改了名字的指向，`backup` 是独立副本。

</details>

🧪 **读代码题 ②**：最后一行打印什么？

```python
text = " b,a "
text.strip()
parts = text.strip().split(",")
result = parts.sort()
parts.append(["c"])
print(repr(text), parts, result)
```

<details><summary>💡 看答案</summary>

`' b,a ' ['a', 'b', ['c']] None`：`strip()` 的结果没有赋值，`text` 不变；`sort()` 原地排序、返回 `None`；`append` 把 `["c"]` 整个加成一个元素。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch02"></a>

## 🔀 2. 条件、循环与格式化输出

> [!NOTE]
> **读法**：逐轮追踪当前值、进入了哪个分支、下一步从哪一行继续。

| 比较 | 含义 | 逻辑 | 含义 |
| --- | --- | --- | --- |
| `==` / `!=` | 等于 / 不等于 | `x and y` | 都真才真 |
| `>` / `>=` | 大于 / 大于等于 | `x or y` | 一个真就真 |
| `<` / `<=` | 小于 / 小于等于 | `not x` | 取反（优先级 `not` > `and` > `or`） |

| 循环 | 含义 |
| --- | --- |
| `range(5)` / `range(2, 5)` / `range(3, 10, 2)` | `0~4` / `2, 3, 4` / `3, 5, 7, 9`（第三个参数是步长） |
| `for` / `while 条件:` | 长度已知时用 `for`；不知道何时停用 `while`（每轮开始前检查条件） |
| `break` / `continue` | 结束当前这层循环 / 跳过本轮进入下一轮 |
| `for` / `while` 后接 `else:` | 循环没被 `break` 打断（正常结束，包括空序列）才执行 `else`，适合写“没找到”“没猜中” |

| 格式化 | 例子 → 结果 |
| --- | --- |
| `print()` | `print("你好", "王小明")` 输出 `你好 王小明`：多个值默认用空格隔开、末尾换行；`sep="-"` 改分隔符，`end=""` 结尾不换行 |
| `%` | `"%s %d 岁 %.2f 米" % ("小明", 18, 1.8368)` → `'小明 18 岁 1.84 米'`；`%f` 默认 6 位小数 → `1.836800`；`"%4d" % 18` → `'  18'` |
| `format` | `"{} {}".format("小明", 18)`；按名字：`"{nm}是{nm}".format(nm="小明")`；名字加说明符：`"{ht:.1f}".format(ht=1.8368)` → `'1.8'` |
| **f-string（首选）** | `f"明年 {age + 1} 岁"`（花括号里可以写表达式） |
| 说明符（三种通用） | `:.3f` → `1.837`；`:3d` → `' 21'`；`:.2%` → `82.34%`；`:%` → `82.340000%`；`:b` → `10001`；`:,` → `52,832` |

```python
today = 4
if today == 1:
    print("周一")
elif today == 2:
    print("周二")
else:
    print("其他")                 # → 其他（只进第一个成立的分支）

a = 1 if today > 3 else 2         # 三元表达式 → 1

count = 0
while True:
    count += 1
    if count % 2 == 0:
        continue                  # 跳过偶数
    if count > 5:
        break
    print(count)                  # → 1 ⏎ 3 ⏎ 5
```

> [!WARNING]
> - `and` / `or` 返回最后求值的操作数，不一定是布尔值：`[] and [][0]` → `[]`（空列表为假，真值规则见 [1.2](#s1-2)）。
> - `"10" < "2"` 为 `True`：字符串逐字符比较，数字要先转换。
> - `range` 不含终点；`break` 只结束当前这一层循环。
> - `input()` 返回的永远是字符串，要 `int(input())`。
> - 📝 不用分号，条件不用括号：写 `while guess != 7:`。
> - 📝 猜数字（`python.py`）：次数用完 `break` 之后，循环下面的“猜对了”照样打印。`break` 只是跳出循环，后面的代码照常执行：要么循环后再判断 `if guess_num == 7:`，要么把祝贺语放进 `while ... else`。另外 `count >= 5` 的判断写在 `count += 1` 前面，实际能猜 6 次。

🧪 **读代码题**：会打印哪几个名字，共几行？

```python
names = []
for line in ["  Ada ", "  ", "Lin", " END ", "Bo"]:
    name = line.strip()
    if not name:
        continue
    if name == "END":
        break
    names.append(name)

print(f"{len(names)} 人参加")
print("、".join(names))
```

<details><summary>💡 看答案</summary>

两行：`2 人参加`、`Ada、Lin`。空行被 `continue` 跳过，遇到 `END` 就 `break`，`Bo` 没被读到。

</details>

> [!TIP]
> **延伸**：`match`（3.10+，如 `case {"name": name}:` 按结构分支）。

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch03"></a>

## 🔁 3. 遍历、推导式与排序

| 写法 | 作用 |
| --- | --- |
| `[表达式 for x in 可迭代对象 if 条件]` | 列表推导式，`if` 可省略；花括号写 `{k: v for ...}` 是字典推导式 |
| `enumerate(xs, start=1)` | 遍历时同时拿到编号和元素 |
| `zip(a, b, ...)` | 并排取各序列同一位置的元素，按最短的截断；`dict(zip(names, scores))` 直接配成字典 |
| `sorted(xs, key=函数, reverse=True)` | 返回新列表；`key` 决定按什么比较，`reverse=True` 降序 |

```python
evens = [i * 2 for i in range(10) if i % 2 == 0]     # 列表推导式 → [0, 4, 8, 12, 16]
idx = {"idx-" + str(i): i for i in range(2)}         # 字典推导式 → {'idx-0': 0, 'idx-1': 1}

for i, x in enumerate(["a", "b"], start=1):    # 编号 + 元素
    print(i, x)                                # → 1 a ⏎ 2 b
for n, s in zip(["a", "b"], [1, 2]):           # 并排遍历多个序列
    print(n, s)                                # → a 1 ⏎ b 2

students = [{"name": "A", "score": 85}, {"name": "B", "score": 92}]
print([s["name"] for s in sorted(students, key=lambda s: s["score"], reverse=True)])   # → ['B', 'A']
# 降序也可以写 key=lambda s: -s["score"]
```

> [!WARNING]
> - `zip` 按最短的截断且不报错：名单 3 人、成绩 2 条时，第 3 人悄悄消失。要求一一对应就加 `strict=True`（长度不同时报 `ValueError`）；两边顺序不同它也查不出，应按学号等共同键配对。
> - `xs.sort()` 原地排序并返回 `None`，`xs = xs.sort()` 会把列表弄丢；`sorted()` 返回新列表（传入字典时排的是键）。排序是稳定的。

🧪 **读代码题**：分数相同的两人谁先出现？

```python
names = ["Lin", "Ada", "Bo"]
scores = [87, 92, 92]
pairs = list(zip(names, scores))
ranked = sorted(pairs, key=lambda pair: pair[1], reverse=True)

for rank, (name, score) in enumerate(ranked[:2], start=1):
    print(rank, name, score)
```

<details><summary>💡 看答案</summary>

`1 Ada 92`、`2 Bo 92`：排序稳定，同分保持输入顺序。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch04"></a>

## 🧩 4. 函数、参数与作用域

> [!NOTE]
> **读法**：先看调用处传了什么，再看函数体改了什么，最后找 `return`。

| 参数写法 | 含义 |
| --- | --- |
| `f(2, 1)` / `f(x=2, a=1)` | 按位置传 / 按名字传（名字可以打乱顺序） |
| `def f(x, a=1)` | 默认值，调用时可省略；带默认值的参数必须放后面 |
| `def f(*args)` | 多余位置参数打包成**元组** |
| `def f(**kwargs)` | 多余关键字参数打包成**字典** |
| `f(*values, **options)` | 调用时把列表 / 字典展开 |
| `def f(a, /, *, b)` | `/` 前只能按位置传，`*` 后只能按名字传 |

| 作用域（查找顺序：局部 → 外层函数 → 全局 → 内置） | 结果 |
| --- | --- |
| 在函数外访问函数里的变量 | `NameError` |
| 函数里只读全局变量 | 可以 |
| 函数里给同名变量赋值 | 新建局部变量，全局不变 |
| 先 `global x` 再赋值 | 修改全局变量 |

```python
def f(x, a=1, b=1, c=0):
    return a * x ** 2 + b * x + c, x          # 返回多个值，本质是元组

y, x = f(2, a=2)                              # y = 10，x = 2

def log(event, *args, **kwargs):
    print(event, args, kwargs)

log("train", 3, mode="fast")                  # → train (3,) {'mode': 'fast'}

add = lambda a, b: a + b                      # 匿名函数：只能写一个表达式
print(sorted(["pear", "fig"], key=len))       # 函数可以当参数传 → ['fig', 'pear']

def find_user(names: list[str], query: str) -> str | None: ...   # 注解只是说明，运行时不检查
```

> [!WARNING]
> - 执行到 `return` 立即结束这次调用；没写 `return` 的函数返回 `None`。
> - 传参传的是引用：函数里 `append()` 调用方看得到，给形参重新赋值看不到。
> - 函数里只要给某个名字赋过值，它在整个函数里都是局部变量，先读后写报 `UnboundLocalError`。
> - 默认值只在定义时创建一次，可变默认值（`[]`、`{}`）会被多次调用共享，见下题。

🧪 **读代码题**：三次打印分别是什么？

```python
def add_label(label, labels=[]):
    labels.append(label)
    return labels

print(add_label("A"))
print(add_label("B", []))
print(add_label("C"))
```

<details><summary>💡 看答案</summary>

`['A']`、`['B']`、`['A', 'C']`：第一次和第三次共用同一个默认列表。改成 `labels=None`，函数开头写 `if labels is None: labels = []`。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch05"></a>

## 🐞 5. 异常与调试

```text
  File "train.py", line 8, in <module>
    batch_size = parse_size(raw)      ← 调用方：谁传进来的值
  File "train.py", line 3, in parse_size
    return int(raw)                   ← 报错位置
ValueError: invalid literal for int() with base 10: '3.5'   ← 先看最后一行
```

> [!NOTE]
> **排查**：先看最后一行 → 找到自己写的代码 → 用最小输入复现（`int("3.5")`）→ 回调用处核对输入。

| 语法 | 作用 |
| --- | --- |
| `try:` | 放可能出错的代码 |
| `except KeyError as e:` | 捕获指定异常；可以写多个 |
| `except Exception:` | 兜底捕获几乎所有异常 |
| `else:` | `try` 没出错时执行 |
| `finally:` | 无论是否出错都执行，用来清理资源 |
| `raise ValueError("原因")` | 主动抛异常，做参数校验 |
| `assert 条件` | 开发时检查假设 |

| 常见异常 | 典型原因 |
| --- | --- |
| `ValueError` / `TypeError` | 值不合法 `int("2.5")` / 类型不对 `"3" + 3` |
| `KeyError` / `IndexError` | 字典缺键 / 下标越界 |
| `NameError` / `AttributeError` | 名字没定义 / 对象没有这个属性（如 `None.group()`） |
| `ZeroDivisionError` / `OverflowError` | 除以 0 / 数值溢出 |
| `FileNotFoundError` | 文件不存在（常因工作目录不对） |

> [!WARNING]
> - `try` 里某行出错后，后面的语句全部跳过：先触发 `KeyError`，下一行的 `IndexError` 就不会发生。
> - 当前函数里没有匹配的 `except` 时，异常沿调用链向外传播；只有 `try` + `finally` 时，`finally` 执行完异常照样往外抛。
> - `except Exception` 看不出具体是什么错，只适合兜底。
> - `python -O` 会跳过 `assert`，用户输入要用 `if` + `raise` 校验。

🧪 **读代码题**：两次调用各打印什么？

```python
def show_number(raw):
    try:
        number = int(raw)
    except ValueError:
        print("无效")
    else:
        print(number + 1)
    finally:
        print("结束")

show_number("2")
show_number("两")
```

<details><summary>💡 看答案</summary>

`3`、`结束`，然后 `无效`、`结束`。

</details>

> [!TIP]
> **延伸**：`breakpoint()` 暂停调试；继承 `Exception` 自定义异常；用 `pytest` 给正常、边界、错误三类输入写测试，`pytest.raises` 检查是否按约定抛错。

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch06"></a>

## 📂 6. 文件、正则与数据格式

<a id="s6-1"></a>

### 6.1 路径与读写

| 写法 | 含义 |
| --- | --- |
| `Path.cwd()` | 当前工作目录，**相对路径从这里算起** |
| `Path(__file__).resolve().parent / "a.json"` | 基于脚本所在目录找文件（Notebook 没有 `__file__`） |
| `"r"` / `"w"` / `"a"` | 读（默认） / 写（新建或**清空**） / 追加 |
| `"rb"` / `"wb"` | 二进制读写，内容是 `bytes`；往 `"wb"` 文件里写 `str` 报 `TypeError`，先 `.encode()` |
| `read()` / `readline()` / `readlines()` | 全部 / 下一行 / 所有行的列表 |
| `for line in f` | 逐行读，大文件也不占内存；每行末尾带 `\n`，直接 `print` 会多空一行，先 `strip()` |
| `s.encode("utf-8")` / `b.decode("utf-8")` | `str` → `bytes` / `bytes` → `str`，用什么编码写就用什么解码 |

```python
with open("tmp.txt", "w", encoding="utf-8") as f:   # 离开 with 自动关闭，出异常也会关
    f.write("第一行\n")                              # write 不会自动换行
with open("tmp.txt", "a", encoding="utf-8") as f:
    f.write("第二行\n")
with open("tmp.txt", encoding="utf-8") as f:
    print(f.readlines())                            # → ['第一行\n', '第二行\n']
```

> [!WARNING]
> - 相对路径取决于从哪个目录运行，不是脚本所在目录。
> - `"w"` 打开那一刻就清空文件。
> - 📝 同一个 `with` 里先 `f.read()` 再 `for line in f`，循环读不到任何内容：指针已在末尾。
> - 文本总写 `encoding="utf-8"`，否则用系统默认编码（中文 Windows 是 GBK），编码不对报 `UnicodeDecodeError`。
> - 不用 `with` 又忘了 `close()`，内容可能没写进磁盘。

### 6.2 目录操作 `os`

| 函数 | 作用 |
| --- | --- |
| `os.listdir(path)` | 列出目录内容（只有名字） |
| `os.path.exists(p)` / `os.path.join(a, b)` | 是否存在 / 拼接路径 |
| `os.makedirs(p, exist_ok=True)` | 递归建目录，已存在不报错 |
| `os.rmdir(p)` / `os.removedirs(p)` | 删空目录 / 还会继续删变空的上级目录 |
| `for root, dirs, files in os.walk(".")` | 递归遍历，`os.path.join(root, name)` 得到完整路径 |

> [!WARNING]
> 📝 `os.listdir()` 不传参数列的是**当前目录**，不是你想看的子目录；顺序不确定，需要时先 `sorted()`。

### 6.3 正则表达式 `re`

| 函数 | 作用（找不到时） |
| --- | --- |
| `re.search(p, s)` | 第一处匹配，返回 Match 对象（含位置 `span`），`.group()` 取文本（`None`） |
| `re.match(p, s)` | 只从开头匹配（`None`） |
| `re.findall(p, s)` | 所有匹配的列表；有括号分组时只返回组内容（`[]`） |
| `re.sub(p, new, s)` | 替换所有匹配 |
| `re.compile(p)` | 编译后反复用：`ptn.search(s)` |

| 模式 | 含义 |
| --- | --- |
| `\d` `\s` `\w` | 数字、空白、字母数字下划线（Python 3 里也匹配汉字）；大写 `\D` `\S` `\W` 取反 |
| `\b` / `\B` | 单词边界 / 非边界：`er\b` 匹配 never 的 er，不匹配 verb 的 |
| `.` / `\\` | 除换行外任意字符 / 反斜杠本身；匹配点写 `\.` |
| `[ua]` / `[^0-9]` | 其中一个字符 / 不在集合里的字符 |
| `?` `*` `+` `{n}` `{n,m}` | 0–1 次、0+ 次、1+ 次、n 次、n–m 次（`\d{6,11}`：6–11 位数字） |
| `+?` `*?` `??` | 非贪婪，尽量少匹配 |
| `^` `$` / `\A` `\Z` | 行首行尾（`re.M` 下每行都算） / 整个文本的开头结尾 |

```python
import re

print(re.search(r"\w+?@\w+?\.com", "邮箱:wxm@gmail.com").group())     # → wxm@gmail.com
print(re.search(r"1\d{10}", "手机号是：13812345678。").group())        # → 13812345678
print(re.findall(r"r[ua]n", "I run to you. you ran to him"))           # → ['run', 'ran']
print(re.sub(r"r[ua]n", "jump", "I run. you ran"))                     # → I jump. you jump
print(re.findall(r"\bhttps?://[\w.-]+\.\w+\b", "https://a.com http://b.org"))   # → ['https://a.com', 'http://b.org']
print(re.findall(r"\b\d{3}-\d{3}-\d{4}\b", "Call 123-456-7890 or 987-654-3210"))   # → ['123-456-7890', '987-654-3210']
```

> [!WARNING]
> - 模式总加 `r` 前缀，否则 `\b` 会被当成退格符。
> - `search()` 找不到返回 `None`，直接 `.group()` 报 `AttributeError`，先 `if m:`。
> - 量词默认贪婪：`<.+>` 吞掉整段 `<b>重点</b>`，`<.+?>` 才分别匹配两个标签。

### 6.4 `json` 与 `pickle`

| | json | pickle |
| --- | --- | --- |
| 对象 ↔ 字符串（带 s = string） | `dumps` → `str` / `loads` | `dumps` → `bytes` / `loads` |
| 对象 ↔ 文件 | `dump(obj, f)` / `load(f)`，文本模式 | `dump(obj, f)` / `load(f)`，**`wb` / `rb`** |
| 可读 / 跨语言 | 能直接打开改 / 是 | 二进制 / 只限 Python |
| 支持类型 | 字典、列表、字符串、数字、布尔、`None` | 几乎所有对象，包括自定义类实例 |
| 速度 / 安全 | 较慢 / 安全 | 较快 / **加载不可信文件可能执行任意代码** |

```python
import json

data = {"author": "王小明"}
print(json.dumps(data, ensure_ascii=False))   # → {"author": "王小明"}（不加参数中文会变成 \uXXXX）
print(json.dumps((1, 2)))                     # → [1, 2]
```

> [!WARNING]
> 元组会变成列表；集合直接报 `TypeError`；整数键读回来变成字符串；pickle 只加载自己生成的文件。

🧪 **读代码题**：`loaded` 是什么类型？最后一行输出什么？

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / "user.json"
    with path.open("w", encoding="utf-8") as stream:
        json.dump({"姓名": "李明", "分数": [75, 90]}, stream, ensure_ascii=False)
    with path.open("r", encoding="utf-8") as stream:
        loaded = json.load(stream)
    print(loaded["姓名"], max(loaded["分数"]))
```

<details><summary>💡 看答案</summary>

`dict`，打印 `李明 90`。

</details>

> [!TIP]
> **延伸**：表格数据用 `csv.DictReader` 按列名读取，注意字段里本身带逗号和引号的情况。

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch07"></a>

## 📦 7. 模块、包、脚本与 Notebook

| 概念 | 结论 |
| --- | --- |
| 模块 | 一个 `.py` 文件：`import file` → `file.create_name()` |
| 导入写法 | `import json` 后写 `json.loads()`；`from json import loads` 后直接写 `loads()`；`import numpy as np` 起别名，后面写 `np.array()` |
| 包 | 带 `__init__.py` 的目录：`from mydir.file import var, File` |
| `__init__.py` | 第一次导入包时执行；可留空，也可把常用名字提到包顶层：`from mydir import func` |
| `__all__ = [...]` | 限定 `from 包 import *` 导入哪些名字（`import *` 本身不推荐） |
| 第一次 `import` | 执行模块全部顶层代码，缓存在 `sys.modules`，再次导入直接复用 |
| `__name__` | 直接运行时是 `"__main__"`，被导入时是模块名 |

```text
mydir/
├── __init__.py         # from .file import var, File / from .another_file import func / __all__ = [...]
├── file.py             # var = "拿破仑"；class File
└── another_file.py     # def func(): ...
```

| Notebook（Jupyter） | 和脚本的区别 |
| --- | --- |
| 内核 | 所有单元格共用一个内核，变量一直留着，直到重启内核；脚本每次运行都是新进程，从头执行 |
| 执行顺序 | 按点击运行的顺序，不按位置；单元格左边的 `[n]` 是执行序号 |
| 显示 | 单元格最后一行的值会自动显示，字符串带引号（`'abc'`）；`print` 输出不带引号 |
| 用的哪个 Python | 看 `sys.executable`（先 `import sys`）；脚本能导入的包 Notebook 导入不了，先比较两边的路径，见[环境准备](environment.md) |

> [!WARNING]
> - 用了相对导入（`from .file import ...`）的文件不能 `python mydir/x.py` 直接跑，要在根目录 `python -m mydir.x`。
> - 别用 `json.py`、`random.py` 这类标准库名字命名自己的文件。
> - 循环导入：把共享的定义挪到第三个模块。
> - Jupyter 里改了 `.py` 后再 import 不生效，要重启内核或 `importlib.reload()`。
> - 内核里残留的旧变量会掩盖错误：课程 `from mydir.file import var, File` 那格接着 `print(global_var)` 输出了 `13`，可 `global_var` 根本没导入，重启内核后会报 `NameError`（本意是 `print(var)`，输出 `拿破仑`）。复现结果前先重启内核，再从上到下全部运行。

🧪 **读代码题 ①**：文件名 `report.py`，执行 `python report.py` 和 `python -c "import report"` 各打印什么？

```python
print("加载报表模块")

def main():
    print("生成报表")

if __name__ == "__main__":
    main()
```

<details><summary>💡 看答案</summary>

直接运行打印两行；导入只打印 `加载报表模块`。

</details>

🧪 **读代码题 ②**：两段分别放进同一个 Notebook 的两个单元格。先运行 A，再连续运行两次 B，各打印什么？重启内核后直接运行 B 呢？

```python
# 单元格 A
total = 10

# 单元格 B
total = total + 5
print(total)
```

<details><summary>💡 看答案</summary>

`15`、`20`：变量留在内核里，第二次运行 B 在 15 的基础上再加。重启内核后直接运行 B 报 `NameError`：`total` 还没定义。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch08"></a>

## 🏗️ 8. 类与对象

> [!NOTE]
> **读法**：看到 `t = Text(...)`，先看 `__init__` 给实例设置了哪些初始状态；调用 `t.get_info()` 时，`t` 就是方法里的 `self`。

```python
class File:
    status = "新建"                                  # 类属性：所有实例共享的默认值

    def __init__(self, name, create_time="today"):   # 创建实例时自动调用
        self.name = name                             # 实例属性
        self.create_time = create_time
        self._private = "txt"                        # 弱隐藏：只是约定
        self.__strong = ".txt"                       # 强隐藏：改写成 _File__strong

    def get_info(self):                              # self = 调用它的那个实例
        return f"{self.name} is created at {self.create_time}"

class Text(File):                                    # 继承
    def __init__(self, name, language="zh-cn"):
        super().__init__(name=name)                  # 先完成父类初始化
        self.language = language

    def get_info(self):                              # 重写，并复用父类实现
        return super().get_info() + f", using {self.language}"

t = Text("my_text")
print(t.get_info(), t.status)    # → my_text is created at today, using zh-cn 新建
print(t._File__strong)           # → .txt
```

| 概念 | 结论 |
| --- | --- |
| 属性查找 | 实例 → 类 → 父类（沿继承链） |
| `@classmethod` | 第一个参数是类 `cls`，常做备用构造：`def from_dict(cls, d): return cls(d["name"])` |
| `@staticmethod` | 类里的普通函数，不自动传实例或类 |
| `@property` | 把方法当属性读：`obj.total` |
| `@dataclass` | 按类型注解自动生成 `__init__`、`__repr__`、`__eq__` |
| `类名.__mro__` | 多继承时 `super()` 的查找顺序 |

> [!WARNING]
> - `obj.__strong` 报 `AttributeError`，但 `obj._File__strong` 能访问：双下划线只防误用，不是真私有。
> - 给实例赋同名属性（`t.status = "完成"`）只遮住这个实例，类和其他实例不变。
> - 子类重写 `__init__` 忘了 `super().__init__()`，父类的属性就不存在。
> - 方法漏写 `self`：报 “takes 1 positional argument but 2 were given”。
> - 📝 用 `+` 拼字符串容易漏空格（课程输出过 `my_videois created attoday`），用 f-string。

🧪 **读代码题**：两次输出分别是什么？

```python
class Task:
    status = "待处理"

    def __init__(self, name):
        self.name = name

    def label(self):
        return f"{self.name}（{self.status}）"

class ReviewTask(Task):
    def label(self):
        return "复习：" + super().label()

first = ReviewTask("Python")
second = Task("数学")
first.status = "完成"
print(first.label())
print(second.label())
```

<details><summary>💡 看答案</summary>

`复习：Python（完成）`、`数学（待处理）`：`first` 有了自己的实例属性，`second` 读的还是类属性。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch09"></a>

## ⚙️ 9. 迭代器、生成器与装饰器

| 概念 | 结论 |
| --- | --- |
| `for x in items` | 等价于 `it = iter(items)` 后反复 `next(it)`，遇到 `StopIteration` 结束 |
| 生成器函数 | 函数体里有 `yield`；调用时**不执行**函数体，只返回生成器；每次取值运行到下一个 `yield` 交出值并暂停，外面处理完再取下一个时，从 `yield` 的下一行继续 |
| 生成器表达式 | `sum(x * x for x in range(1000))`：`[]` 换成 `()`，不建完整列表 |
| 装饰器 | 接收函数、返回新函数；`@timer` 等价于定义完执行 `f = timer(f)` |
| 闭包 / `nonlocal` | 内层函数记得外层变量；要修改外层变量先写 `nonlocal x` |

```python
def filter_logs(path, keyword):      # 生成器：逐行读超大文件，内存里只有当前一行
    with open(path, encoding="utf-8") as f:
        for line in f:
            if keyword in line:
                yield line.strip()   # 交出一行，暂停在这里

import functools, time

def timer(func):                     # 装饰器：给一批函数统一加计时
    @functools.wraps(func)           # 保留原函数名，否则都叫 wrapper
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} 耗时 {time.time() - start:.2f} 秒")
        return result                # 别忘了传回返回值
    return wrapper

@timer
def heavy_work():
    time.sleep(1)
```

> [!WARNING]
> - 迭代器、生成器只能遍历一次，耗尽后再 `next()` 报 `StopIteration`，再 `list()` 得到 `[]`；要从头读就重新调用生成器函数。
> - 列表能反复遍历，是因为每次 `for` 都新建一个迭代器。
> - 常见装饰器：FastAPI 的 `@app.get()` / `@app.post()`（把函数变成接口）、PyTorch 的 `@torch.no_grad()`。

🧪 **读代码题**：哪个动作打印“开始读取”？两次 `list(items)` 各得到什么？

```python
def announce(func):
    def wrapper(*args, **kwargs):
        print("调用函数")
        return func(*args, **kwargs)
    return wrapper

@announce
def lessons():
    print("开始读取")
    yield "函数"
    yield "类"

items = lessons()
print(next(items))
print(list(items))
print(list(items))
```

<details><summary>💡 看答案</summary>

`调用函数`、`开始读取`、`函数`、`['类']`、`[]`：`lessons()` 只执行了 wrapper，第一次 `next` 才进入函数体，第二次 `list` 时生成器已耗尽。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch10"></a>

## ⚡ 10. 并发基础

> [!NOTE]
> **读法**：依次找出创建任务、启动任务、等待任务结束的语句。

| | 线程 | 进程 | 协程 |
| --- | --- | --- | --- |
| 是什么 | CPU 调度的最小单位，属于某个进程 | 操作系统分配资源的最小单位 | 单线程里由代码自己控制切换（用户态） |
| 适合 | I/O 密集（等网络、等磁盘） | CPU 密集（纯 Python 计算） | 海量网络 I/O（库要支持异步） |
| 内存 | 共享，改共享数据要加锁 | 独立，结果经队列 / 进程池返回 | 共享，只在 `await` 处切换 |
| 多核 | 不能（GIL：同一时刻只有一个线程执行 Python 代码） | 能 | 不能（单线程） |
| 开销 | 中 | 大 | 小 |
| 写法 | `Thread(target=f, args=(x,))` → `start()` → `join()` | `Process(target=f, args=(x,))`，用法同线程；批量交给 `Pool` | `async def` 定义，`await` 等结果，`asyncio.gather()` 并发，`asyncio.run()` 启动 |
| 查看当前是谁 | `threading.current_thread().name` | `multiprocessing.current_process().name` | `asyncio.current_task().get_name()` |

> [!NOTE]
> GIL 在等 I/O 时会释放，所以线程对 I/O 有效、对计算无效。3.13 起有实验性的无 GIL 版本，3.14 正式支持，但默认安装仍带 GIL。

```python
import asyncio, multiprocessing, threading, time

def task(url):
    time.sleep(2)                        # 模拟 I/O
    return url

async def fetch(url):
    await asyncio.sleep(2)               # 异步等待，期间切去别的协程
    return url

async def main():
    return await asyncio.gather(*[fetch(u) for u in "ABC"])

if __name__ == "__main__":              # 多进程脚本：所有顶层代码都放进来
    ts = [threading.Thread(target=task, args=(u,)) for u in "ABC"]   # 线程：start → join
    for t in ts: t.start()
    for t in ts: t.join()                # 总耗时约 2 秒，不是 6 秒

    ps = [multiprocessing.Process(target=task, args=(u,)) for u in "ABC"]   # 进程：写法同线程
    for p in ps: p.start()
    for p in ps: p.join()

    with multiprocessing.Pool(processes=3) as pool:
        print(pool.map(task, "ABC"))     # → ['A', 'B', 'C']（按输入顺序返回）

    print(asyncio.run(main()))           # → ['A', 'B', 'C']
```

> [!WARNING]
> - `Thread(target=work)` 传函数本身，写成 `target=work()` 会在创建线程前就执行。
> - `args` 要传元组，单个参数写 `args=(url,)`。漏了逗号的 `args=(url)` 只是一个字符串，会被拆成单个字符传进去，线程里报 `TypeError`。
> - 多个线程同时 `print`，内容和换行可能交错（课程输出里两条挤在同一行），不是代码写错了。
> - 调用 `async def` 函数只得到协程对象，`await` 时才执行函数体。
> - 📝 多进程脚本的顶层代码不放进 `if __name__ == "__main__":`，macOS / Windows 上每个子进程都会再跑一遍。我的 `thread.py` 把线程示例写在外面，线程那段实测执行了 14 次，多进程耗时也从约 2 秒变成 4 秒。
> - 协程里别用 `time.sleep()`、`requests.get()` 这类阻塞调用，会卡住整个事件循环；用 `asyncio.sleep()`、httpx / aiohttp。
> - Jupyter 里：协程直接 `await main()`（`asyncio.run()` 会报错）；多进程改用 `multiprocess` 库，或写成 `.py` 脚本运行。
> - 多线程同时改同一个变量（`count += 1`）要加 `threading.Lock()`。
> - `multiprocessing.Pool` 是**进程池**（课程输出里误写成了“线程池总耗时”）；线程池是 `concurrent.futures.ThreadPoolExecutor`。

🧪 **读代码题**：三行输出的顺序？哪一行让 `fetch()` 开始执行？

```python
import asyncio

async def fetch():
    print("开始读取")
    await asyncio.sleep(0)
    return "完成"

async def main():
    pending = fetch()
    print("已创建协程")
    result = await pending
    print(result)

asyncio.run(main())
```

<details><summary>💡 看答案</summary>

`已创建协程`、`开始读取`、`完成`：`fetch()` 只创建协程对象，`await pending` 才开始执行。

</details>

> [!TIP]
> **延伸**：`concurrent.futures.ProcessPoolExecutor` 分发任务时，比较计算时间和跨进程序列化的开销。

<p align="right"><a href="#toc">⬆ 回到目录</a></p>
