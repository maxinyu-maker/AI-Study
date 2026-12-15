# NumPy 复习笔记

[01 · NumPy、Pandas 与 Matplotlib](README.md) ｜ **NumPy** ｜ [Pandas](pandas.md) ｜ [Matplotlib 与 Seaborn](matplotlib.md)

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：速查表 → 最小代码 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错，**Tip** 是延伸；📝 是自己练习时踩过的坑
> - 代码里 `# →` 后面是输出，示例适用 NumPy 2.x
> - 课程 notebook 和练习代码在 [code/](code/README.md)

<a id="toc"></a>

| # | 章节 | 复习时先回答 |
| :-: | --- | --- |
| 1 | [🧱 创建数组](#ch01) | `np.array([1.9, 2.5], dtype=int)` 得到什么？ |
| 2 | [🎲 随机数](#ch02) | 想让别人运行你的代码，得到和你一样的随机数，要怎么写？ |
| 3 | [📊 属性与统计](#ch03) | 形状 `(3, 4)` 的数组按 `axis=0` 求和，结果是什么形状？ |
| 4 | [🔄 形状变换](#ch04) | `(3, 4)` 怎么变成 `(3, 1, 4)`？再怎么变回去？ |
| 5 | [✂️ 索引与切片](#ch05) | 修改切片取出的子数组，原数组会不会跟着变？ |
| 6 | [🧩 拼接、重复与拆分](#ch06) | 两个 `(2, 3)` 的数组，`concatenate` 和 `stack` 后分别是什么形状？ |
| 7 | [🔍 筛选、去重与排序](#ch07) | 两个条件同时满足，为什么不能写 `and`？ |
| 8 | [✖️ 运算、广播与矩阵乘法](#ch08) | `(3, 4)` 加 `(3,)` 为什么报错，加 `(3, 1)` 却可以？ |

本篇所有代码都先执行：

```python
# 准备
import numpy as np
```

---

<a id="ch01"></a>

## 🧱 1. 创建数组

> [!NOTE]
> **读法**：先看元素类型 `dtype`，再看形状 `shape`。数组里所有元素类型相同。

| 写法 | 结果 | 备注 |
| --- | --- | --- |
| `np.array([[1, 2], [3, 4]])` | 2×2 的 `int64` 数组 | 从列表创建，嵌套几层就是几维 |
| `np.array([1, 2.5])` | `[1.  2.5]` | 有一个小数，整体变成 `float64` |
| `np.array([1.9, 2.5], dtype=int)` | `[1 2]` | 指定整数类型时直接截断小数，不四舍五入 |
| `np.arange(2, 10, 3)` | `[2 5 8]` | 同 `range`：起点、终点（不含）、**步长** |
| `np.linspace(0, 1, 5)` | `[0. 0.25 0.5 0.75 1.]` | 起点、终点（含）、**个数** |
| `np.logspace(0, 3, 4)` | `[1. 10. 100. 1000.]` | 10 的 0~3 次方，`base=` 改底数 |
| `np.zeros((2, 3))` / `np.ones(3)` | 全 0 / 全 1 | 默认 `float64`；形状写成元组 |
| `np.full((2, 2), 7)` / `np.eye(3)` | 全是 7 / 单位矩阵 | |
| `np.zeros_like(a)` / `np.ones_like(a)` | 和 `a` 形状、类型都相同 | 初始化变量、生成 mask 常用 |
| `a.astype(np.float32)` | 转换类型 | 返回新数组 |

| 存取 | 格式 | 备注 |
| --- | --- | --- |
| `np.save("w", a)` / `np.load("w.npy")` | 二进制 `.npy`，一个数组 | 保存时自动加后缀，读取时要写全名 |
| `np.savez("pack", a=a, b=b)` / `np.load("pack.npz")["a"]` | `.npz`，多个数组 | 像字典一样按名字取；`savez_compressed` 会压缩 |
| `np.savetxt("a.txt", a)` / `np.loadtxt("a.txt")` | 文本 | 能直接打开看，只支持一维、二维 |

```python
a = np.array([[1, 2, 3], [4, 5, 6]])
print(a.dtype, a.shape)                         # → int64 (2, 3)
print(np.array([1, 2.5]))                       # → [1.  2.5]
print(np.array([1.9, -1.9], dtype=int))         # → [ 1 -1]（截断，不是四舍五入）
print(np.arange(2, 10, 3))                      # → [2 5 8]
print(np.linspace(0, 1, 5))                     # → [0.   0.25 0.5  0.75 1.  ]
print(np.zeros((2, 3)).dtype)                   # → float64
print(np.ones_like(a))                          # → [[1 1 1] [1 1 1]]

np.savez("pack", a=a, b=a * 10)
data = np.load("pack.npz")
print(data["b"][1])                             # → [40 50 60]
```

> [!WARNING]
> - `arange` 的第三个参数是**步长**，不含终点；`linspace` 的第三个参数是**个数**，默认包含终点。
> - `np.zeros(2, 3)` 报 `TypeError`：第二个参数是 `dtype`，形状要写成元组 `np.zeros((2, 3))`。
> - `arange` 用小数步长有浮点误差：`np.arange(1, 1.3, 0.1)` 得到 `[1.  1.1 1.2 1.3]`，终点被意外包含。要固定个数用 `linspace`。
> - 整数会溢出，而且不报错：`np.array([100], dtype=np.int8) * 2` → `[-56]`。
> - 📝 `np.savetxt` 默认按 `%.18e` 格式写。我存的整数数组在 [`data.txt`](code/practice/data.txt) 里变成了 `1.000000000000000000e+00`，用 `loadtxt` 读回来是 float。存整数要加 `fmt="%d"`；文件只给程序读的话，直接用 `np.save`。

🧪 **读代码题**：三行分别打印什么？

```python
x = np.array([1, 2, 3])
x[0] = 9.9
y = np.array([1, 2, 3.5])
y[0] = 9.9
print(x)
print(y)
print(np.linspace(0, 10, 3), np.arange(0, 10, 3))
```

<details><summary>💡 看答案</summary>

```text
[9 2 3]
[9.9 2.  3.5]
[ 0.  5. 10.] [0 3 6 9]
```

`x` 是整数数组，赋进去的 9.9 被截断成 9；`y` 创建时就是 float。`linspace` 取 3 个数且包含终点 10，`arange` 按步长 3 取到 9 为止。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch02"></a>

## 🎲 2. 随机数

> [!NOTE]
> **读法**：先用种子创建一个生成器 `rng`，之后所有随机数都从它取。种子相同，取出的序列就相同。

| 写法 | 含义 |
| --- | --- |
| `rng = np.random.default_rng(42)` | 创建生成器（NumPy 1.17 起推荐）；固定种子，每次运行结果都一样 |
| `rng.random((2, 3))` | [0, 1) 均匀分布 |
| `rng.uniform(low, high, size)` | [low, high) 均匀分布 |
| `rng.integers(low, high, size)` | 随机整数，**不含 high** |
| `rng.normal(loc, scale, size)` / `rng.standard_normal(size)` | 正态分布（均值、标准差）/ 标准正态分布 |
| `rng.choice(a, size, replace=False, p=None)` | 从 `a` 里抽样：`a` 是整数 n 时从 `0~n-1` 抽；`replace=False` 不放回；`p` 是每个元素被抽到的概率 |
| `rng.permutation(n)` / `rng.shuffle(x)` | 打乱后的 `0~n-1` / 原地打乱 `x` |
| `np.random.seed(42)`、`np.random.rand/randn/randint/choice` | 旧写法，用全局状态，老代码里常见；新代码用 `rng` |

`size` 可以是整数，也可以是表示形状的元组。常用的就两种分布：均匀分布和正态分布。

```python
rng = np.random.default_rng(42)
print(rng.integers(0, 10, 5))                   # → [0 7 6 4 4]
print(rng.integers(0, 10, 5))                   # → [8 0 6 2 0]（同一个 rng 接着取，结果不同）

rng = np.random.default_rng(42)                 # 用同一个种子重新创建
print(rng.integers(0, 10, 5))                   # → [0 7 6 4 4]（又和第一次一样）
print(rng.choice(5, size=3, replace=False))     # → [0 3 2]
print(rng.normal(170, 5, 3).round(1))           # → [163.5 170.6 168.4]
print(rng.uniform(-1, 1, (2, 3)).shape)         # → (2, 3)
```

> [!WARNING]
> - `rng.integers(0, 10)` 不含 10，旧的 `np.random.randint` 也不含；但 Python 自带的 `random.randint(0, 10)` 含 10。
> - 种子只决定序列从哪里开始：同一个 `rng` 连续调用，每次结果都不同。想重现结果，要用同一个种子重新创建。
> - 课程里 `rng.uniform(low=0, high=1, (2, 3))` 是语法错误（关键字参数后面不能再跟位置参数），要写成 `rng.uniform(0, 1, (2, 3))` 或 `rng.uniform(low=0, high=1, size=(2, 3))`。
> - 不放回抽样时 `size` 不能超过总数：`rng.choice(3, 5, replace=False)` 报 `ValueError`。
> - `p` 的长度要和候选集合一样，所有概率加起来等于 1。

🧪 **读代码题**：`a` 和 `b` 相等吗？`c1` 和 `c2` 呢？

```python
a = np.random.default_rng(0).integers(0, 100, 3)
b = np.random.default_rng(0).integers(0, 100, 3)
rng = np.random.default_rng(0)
c1 = rng.integers(0, 100, 3)
c2 = rng.integers(0, 100, 3)
print(a, b)
print(c1, c2)
```

<details><summary>💡 看答案</summary>

```text
[85 63 51] [85 63 51]
[85 63 51] [26 30  4]
```

`a` 和 `b` 各用一个新的生成器，种子相同，结果相同。`c1` 和 `c2` 来自同一个生成器，`c2` 接着 `c1` 往后取，所以不同。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch03"></a>

## 📊 3. 属性与统计

> [!NOTE]
> **读法**：`axis=k` 表示沿第 k 维计算，算完这一维就消失了。形状 `(3, 4)` 的数组，`axis=0` 跨行计算，每列得到一个值，结果是 `(4,)`；`axis=1` 跨列计算，每行得到一个值，结果是 `(3,)`。

| 属性 | `a = np.arange(12).reshape(3, 4)` 时 |
| --- | --- |
| `a.ndim` | `2`：有几个维度 |
| `a.shape` | `(3, 4)`：每个维度的长度，是个元组 |
| `a.size` | `12`：元素总数，不是形状 |
| `a.dtype` | `int64` |
| `len(a)` | `3`：第 0 维的长度 |

| 统计 | 说明 |
| --- | --- |
| `a.sum()` / `a.mean()` / `a.max()` / `a.min()` | 不传 `axis`：所有元素算出一个数 |
| `a.sum(axis=0)` | 按列求和，形状 `(4,)` |
| `a.sum(axis=1, keepdims=True)` | 按行求和并保留维度，形状 `(3, 1)`，能直接和 `a` 一起运算 |
| `np.median(a)` / `np.quantile(a, 0.25)` | 中位数 / 分位数（不一定是数组里的值） |
| `a.std()` / `a.var()` | 标准差：方差开平方，表示数据的典型波动范围；方差：每个数与平均值的差，先平方再平均 |
| `np.average(a, weights=w)` | 加权平均；不传权重时和 `mean` 一样 |
| `np.cumsum(a, axis=1)` | 累加，形状不变 |
| `np.nansum(a)` / `np.nanmean(a)` | 忽略 `nan`；普通的 `sum` 遇到 `nan`，结果就是 `nan` |

```python
a = np.arange(12).reshape(3, 4)                 # 0~11，3 行 4 列
print(a.ndim, a.shape, a.size)                  # → 2 (3, 4) 12
print(a.sum(), a.max())                         # → 66 11
print(a.sum(axis=0))                            # → [12 15 18 21]（每列一个值）
print(a.sum(axis=1))                            # → [ 6 22 38]（每行一个值）
print(a.max(axis=1, keepdims=True).shape)       # → (3, 1)
print(a.mean(axis=0))                           # → [4. 5. 6. 7.]
print(np.median([1, 3, 2, 10]))                 # → 2.5
print(np.std([1, 2, 3, 4]), np.var([1, 2, 3, 4]))   # → 1.118033988749895 1.25
print(np.average([1, 2, 3], weights=[3, 1, 0])) # → 1.25
```

> [!WARNING]
> - `size` 是元素个数，`shape` 才是形状。
> - 不写 `axis`，就是对**所有元素**计算。
> - 课程里说“0 表示列、1 表示行”，很容易记反。`axis=0` 是**跨行**计算，结果每列一个值；记“哪一维消失”最不容易错。
> - 按行归一化时忘了 `keepdims=True`：`b / b.sum(axis=1)` 的除数形状是 `(n,)`，会被当成一行去除每一行，不报错但结果错了（见下面的读代码题）。
> - `np.std` 默认算总体标准差（除以 n），pandas 的 `std()` 默认算样本标准差（除以 n-1），同一组数结果不同。
> - 课程建议“忘掉 mean，用 average”。日常用 `a.mean()` 就可以（PyTorch 里也叫 `mean`），需要加权时才用 `np.average`。

🧪 **读代码题**：两次输出分别是什么？哪个才是“每行除以本行之和”？

```python
b = np.array([[1, 3],
              [1, 1]])
print(b / b.sum(axis=1, keepdims=True))
print(b / b.sum(axis=1))
```

<details><summary>💡 看答案</summary>

```text
[[0.25 0.75]
 [0.5  0.5 ]]
[[0.25 1.5 ]
 [0.25 0.5 ]]
```

第一个才对。两行之和是 4 和 2。保留维度时除数形状是 `(2, 1)`，每行除以自己的和；不保留时除数是 `(2,)`，被当成一行 `[4, 2]`，变成第 0 列除以 4、第 1 列除以 2。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch04"></a>

## 🔄 4. 形状变换

> [!NOTE]
> **读法**：变形不改变元素的个数和顺序（按行展开的顺序），只改变怎么分组。超过二维的数组一般叫张量。

| 写法 | `a` 是 `(3, 4)` 时的结果形状 | 说明 |
| --- | --- | --- |
| `a.reshape(2, 6)` / `a.reshape(4, -1)` | `(2, 6)` / `(4, 3)` | 元素总数必须相等；`-1` 表示自动推算，只能写一个 |
| `a.flatten()` / `a.ravel()` | `(12,)` | 展平成一维；`flatten` 总是复制，`ravel` 尽量不复制 |
| `np.expand_dims(a, 1)` / `a[:, None, :]` | `(3, 1, 4)` | 插入一个长度为 1 的维度 |
| `np.squeeze(x)` / `np.squeeze(x, axis=1)` | | 去掉所有 / 指定的长度为 1 的维度 |
| `a.T` / `np.transpose(a)` | `(4, 3)` | 所有维度倒过来 |
| `np.transpose(x, (0, 2, 1))` | | 按给定顺序重排维度，这里只交换后两维；要列出**全部**维度 |
| `a[::-1]` / `a[:, ::-1]` / `np.flip(a)` | 不变 | 行倒序 / 列倒序 / 全部倒序（`np.flip(a, axis=0)` 指定维度） |
| `a.resize((4, 3))` / `np.resize(a, (5, 3))` | | 前者原地修改、不够补 0，后者返回新数组、不够就循环填充；一般用 `reshape` |

`expand_dims` 和 `squeeze` 在神经网络代码里很常见，比如给一个样本加上批次维度，或者去掉多余的 1。

```python
a = np.arange(12).reshape(3, 4)
print(a.reshape(4, -1).shape)                   # → (4, 3)
x = np.expand_dims(a, axis=(0, 2))
print(x.shape)                                  # → (1, 3, 1, 4)
print(np.squeeze(x).shape)                      # → (3, 4)
print(np.squeeze(x, axis=0).shape)              # → (3, 1, 4)
print(a.T.shape, np.zeros((2, 3, 4)).T.shape)   # → (4, 3) (4, 3, 2)
print(np.transpose(np.zeros((2, 3, 4)), (0, 2, 1)).shape)   # → (2, 4, 3)
print(a[::-1, 0], a[0, ::-1])                   # → [8 4 0] [3 2 1 0]
a.reshape(5, 3)                                 # → ValueError: cannot reshape array of size 12 into shape (5,3)
```

> [!WARNING]
> - `reshape` 前后元素总数必须相等，`-1` 只能出现一次。
> - `squeeze` 指定的维度长度必须是 1，否则报 `ValueError: cannot select an axis to squeeze out which has size not equal to one`。
> - 一维数组转置还是它自己：`np.array([1, 2]).T.shape` → `(2,)`。要列向量用 `reshape(-1, 1)` 或 `[:, None]`。
> - `reshape` 不是转置：`(2, 3)` reshape 成 `(3, 2)` 只是按顺序重新分组，结果和 `.T` 不同（见读代码题）。
> - `arr.resize()` 原地修改并返回 `None`，课程里 `arr2 = arr.resize((4, 3))` 得到的 `arr2` 是 `None`；数组被其他变量引用时还会报错。

🧪 **读代码题**：两个结果的形状都是 `(3, 2)`，内容一样吗？

```python
a = np.arange(6).reshape(2, 3)
print(a.reshape(3, 2))
print(a.T)
```

<details><summary>💡 看答案</summary>

```text
[[0 1]
 [2 3]
 [4 5]]
[[0 3]
 [1 4]
 [2 5]]
```

不一样。`reshape` 按 0~5 的原顺序每两个分一组；`.T` 把原来的第 0 行 `[0 1 2]` 变成第 0 列。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch05"></a>

## ✂️ 5. 索引与切片

> [!NOTE]
> **读法**：逗号分隔各个维度，每个维度写 `start:stop:step`；不处理的维度写 `:`，`...` 代表前面所有的维度。这是 NumPy 里最常用的操作。

| 写法 | `a` 是 `(5, 4)` 时取到什么 |
| --- | --- |
| `a[0]` / `a[-1]` | 第 0 行 / 最后一行，形状 `(4,)` |
| `a[0, 1]` | 第 0 行第 1 列的一个元素 |
| `a[1:3]` | 第 1、2 行（不含 3） |
| `a[:, 1]` / `a[..., 1]` | 第 1 列，形状 `(5,)` |
| `a[:, 1:2]` | 还是第 1 列，但保留二维，形状 `(5, 1)` |
| `a[1:4:2, ::2]` | 第 1、3 行和第 0、2 列交叉的部分 |
| `a[[0, 3]]` | 第 0 行和第 3 行（用列表选，叫花式索引） |
| `a[[1, 3], [0, 2]]` | 两个元素 `a[1, 0]` 和 `a[3, 2]`：两个列表**配对**，不是取子矩阵 |
| `a[np.ix_([1, 3], [0, 2])]` | 第 1、3 行和第 0、2 列交叉的 2×2 子矩阵 |

| 返回的是 | 修改它会不会影响原数组 |
| --- | --- |
| 切片 `a[1:3]`、`reshape`、`ravel`、`.T` | **视图**，和原数组共享数据：会 |
| 花式索引 `a[[1, 2]]`、布尔索引 `a[a > 0]`、`flatten`、`copy()` | **副本**：不会 |

```python
a = np.arange(20).reshape(5, 4)
print(a[1, 2], a[-1, -1])                       # → 6 19
print(a[1:3, 1])                                # → [5 9]
print(a[:, 1:2].shape, a[:, 1].shape)           # → (5, 1) (5,)
print(a[1:4:2, ::2])                            # → [[ 4  6] [12 14]]
print(a[[1, 3], [0, 2]])                        # → [ 4 14]
print(a[np.ix_([1, 3], [0, 2])])                # → [[ 4  6] [12 14]]
```

> [!WARNING]
> - 切片得到的是视图，对子数组赋值会改到原数组；要独立的一份就加 `.copy()`。
> - `a[:, 1]` 得到一维的 `(5,)`，`a[:, 1:2]` 得到二维的 `(5, 1)`，后面做矩阵运算时形状不同。
> - `a[[1, 3], [0, 2]]` 是配对取两个元素，不是 2×2 子矩阵；要子矩阵用 `np.ix_`，或者写成 `a[[1, 3]][:, [0, 2]]`。
> - 索引越界报 `IndexError`，切片越界不报错：`a[3:100]` 取第 3 行到最后。

🧪 **读代码题**：最后打印什么？

```python
v = np.arange(6)
s = v[1:4]          # 切片
f = v[[1, 2, 3]]    # 花式索引
s[0] = 100
f[1] = 200
print(v)
```

<details><summary>💡 看答案</summary>

```text
[  0 100   2   3   4   5]
```

`s` 是视图，改 `s[0]` 就是改 `v[1]`；`f` 是副本，改了不影响 `v`。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch06"></a>

## 🧩 6. 拼接、重复与拆分

| 写法 | 两个 `(2, 3)` 的结果 | 说明 |
| --- | --- | --- |
| `np.concatenate((a, b))` | `(4, 3)` | 沿已有的维度接起来，默认 `axis=0`（上下接） |
| `np.concatenate((a, b), axis=1)` | `(2, 6)` | 左右接 |
| `np.stack((a, b))` | `(2, 2, 3)` | **新增**一个维度再堆叠；`axis` 指定新维度的位置 |
| `np.stack((a, b), axis=2)` | `(2, 3, 2)` | |
| `np.vstack((a, b))` / `np.hstack((a, b))` | `(4, 3)` / `(2, 6)` | 名字像 `stack`，实际是 `concatenate`，不增加维度 |
| `np.repeat(a, 2, axis=0)` | `(4, 3)` | 每行重复：`[1, 2]` → `[1, 1, 2, 2]` |
| `np.tile(a, (1, 2))` | `(2, 6)` | 整块重复：`[1, 2]` → `[1, 2, 1, 2]` |
| `np.split(x, 3)` / `np.split(x, [2, 5])` | | 平均分成 3 份（必须能整除）/ 在下标 2、5 处切开 |
| `np.array_split(x, 2)` | | 分不均也可以，前面几份各多一个 |

拼接只需要记 `concatenate` 和 `stack` 两个：前者不改变维数，后者多一维。

```python
a = np.array([[1, 2, 3], [4, 5, 6]])
b = a * 10
print(np.concatenate((a, b)).shape)             # → (4, 3)
print(np.concatenate((a, b), axis=1).shape)     # → (2, 6)
print(np.stack((a, b)).shape)                   # → (2, 2, 3)
print(np.stack((a, b), axis=2).shape)           # → (2, 3, 2)
print(np.repeat([1, 2], 2), np.tile([1, 2], 2)) # → [1 1 2 2] [1 2 1 2]
print(np.split(np.arange(6), [2, 5]))           # → [array([0, 1]), array([2, 3, 4]), array([5])]
print(np.array_split(np.arange(5), 2))          # → [array([0, 1, 2]), array([3, 4])]
```

> [!WARNING]
> - `concatenate` 除了拼接的那个维度，其他维度的长度必须相同；`stack` 要求所有数组形状完全相同。
> - `np.repeat(a, 2)` 不写 `axis` 会先展平：`(2, 2)` 的数组得到 8 个元素的一维数组。
> - 分不均时 `np.split` 报 `ValueError: array split does not result in an equal division`，要用 `np.array_split`；练习里 5 行分 2 份用的就是它。

🧪 **读代码题**：两个形状分别是什么？

```python
x = np.zeros((2, 3))
y = np.ones((2, 3))
print(np.stack([x, y], axis=1).shape)
print(np.concatenate([x, y], axis=1).shape)
```

<details><summary>💡 看答案</summary>

```text
(2, 2, 3)
(2, 6)
```

`stack` 在第 1 个位置插入一个新维度，长度是数组的个数 2；`concatenate` 把第 1 维的 3 和 3 接成 6。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch07"></a>

## 🔍 7. 筛选、去重与排序

> [!NOTE]
> **读法**：先算出一个和原数组同形状的布尔数组（mask），再用它去选元素或替换元素。

| 写法 | 结果 |
| --- | --- |
| `a > 50` | 同形状的布尔数组 |
| `a[a > 50]` | 满足条件的元素，**一维** |
| `a[(a > 10) & (a < 50)]` | 多个条件用 `&`、`\|`、`~`，每个条件都加括号 |
| `a[a > 50] = 0` | 按条件原地赋值 |
| `np.where(cond)` | 满足条件的下标，每个维度一个数组 |
| `np.where(cond, x, y)` | 条件为真的位置取 `x`，为假的位置取 `y`，形状不变 |
| `np.extract(cond, a)` | 同 `a[cond]` |
| `np.unique(a)` / `np.unique(a, return_counts=True)` | 去重并排序 / 同时返回每个值出现的次数 |
| `cond.any()` / `cond.all()` | 有一个为真 / 全部为真 |
| `np.argmax(a)` / `np.argmax(a, axis=1)` | 最大值的下标（按展平后数）/ 每行最大值的列号 |
| `np.argsort(a)` / `np.sort(a)` | 从小到大排序后各元素的原下标 / 排好序的值 |

条件筛选常用来做 mask 和处理异常值；`argmax` 常用来从模型输出的概率里取预测类别。

```python
a = np.array([[9, 77, 65, 44],
              [43, 86, 9, 70],
              [20, 10, 53, 97]])
print(a[a > 50])                                # → [77 65 86 70 53 97]
print(np.where(a > 50, a, -1)[0])               # → [-1 77 65 -1]
print(np.where(a > 80))                         # → (array([1, 2]), array([1, 3]))
print(np.unique([3, 1, 3, 2], return_counts=True))   # → (array([1, 2, 3]), array([1, 1, 2]))
print(np.argmax(a, axis=1))                     # → [1 1 3]
print(np.argsort([30, 10, 20]))                 # → [1 2 0]

probs = np.array([[0.1, 0.7, 0.2],
                  [0.5, 0.3, 0.2]])
print(probs.argmax(axis=1))                     # → [1 0]（每个样本概率最大的类别）
```

> [!WARNING]
> - `if a > 2:` 报 `ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()`，要写成 `(a > 2).any()` 或 `.all()`。全是 `True` 也一样报错。
> - 组合条件不能用 `and` / `or`（报同样的错），要用 `&` / `|`，而且每个条件都要加括号：`a > 2 & a < 8` 会先算 `2 & a`。
> - `np.where(cond, x, y)` 是“真取 x、假取 y”。课程里说“赋值的是不满足条件的”，指的是用 `y` 替换不满足条件的位置。
> - `np.argmax(a)` 不写 `axis` 返回的是**展平后**的下标；要二维坐标，用 `np.unravel_index(np.argmax(a), a.shape)`。
> - 布尔索引 `a[mask]` 总是返回一维数组，原来的形状没了；要保持形状，用 `np.where(mask, a, 填充值)`。

🧪 **读代码题**：三行分别打印什么？

```python
scores = np.array([70, 95, 60, 88])
print(scores[(scores > 65) & (scores < 90)])
print(np.where(scores >= 80, "pass", "fail"))
print(np.argsort(-scores)[:2])
```

<details><summary>💡 看答案</summary>

```text
[70 88]
['fail' 'pass' 'fail' 'pass']
[1 3]
```

最后一行对负数排序，相当于从大到小排，取前两个下标：95 在下标 1，88 在下标 3。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch08"></a>

## ✖️ 8. 运算、广播与矩阵乘法

> [!NOTE]
> **读法**：先看两边的形状。算术运算是**逐元素**的，形状不同时按广播规则扩展；矩阵乘法只用 `@`。

| 写法 | 说明 |
| --- | --- |
| `a + 1`、`a * 2`、`a ** 2`、`a / b` | 逐元素运算；两个数组要形状相同或者能广播 |
| `np.sqrt` / `np.exp` / `np.log` / `np.abs` | 逐元素数学函数；`np.log(0)` 得到 `-inf`，并给出警告 |
| `np.round(a, 2)` / `np.floor` / `np.ceil` | 四舍五入（`.5` 取偶数）/ 向下取整 / 向上取整 |
| `np.minimum(a, 5)` / `np.maximum(a, 5)` / `np.clip(a, 0, 5)` | 超过 5 的换成 5 / 小于 5 的换成 5 / 限制在 0~5 之间 |
| `a % 3` / `np.mod(a, 3)` | 取余 |
| `a * b` | 逐元素相乘，**不是**矩阵乘法 |
| `a @ b` / `np.matmul(a, b)` | 矩阵乘法：`(m, k) @ (k, n)` → `(m, n)` |
| `np.dot(a, b)` / `a.dot(b)` | 二维时和 `@` 一样；高维时规则不同，统一用 `@` |
| `np.linalg.inv(c)` | 方阵的逆矩阵 |
| `np.vdot(a, a)` / `np.inner(a, a)` | 对应元素相乘再全部求和 / 每两行做点积，等于 `a @ a.T` |

广播规则：从**最后一维**开始往前对齐，每一维要么相等，要么其中一个是 1（缺少的维度当作 1）。长度为 1 的维度会被复制成对方的长度。

| `a` 的形状 | `b` 的形状 | 结果 |
| --- | --- | --- |
| `(3, 4)` | `(4,)` | `(3, 4)`：`b` 当作一行，加到每一行 |
| `(3, 4)` | `(3, 1)` | `(3, 4)`：`b` 当作一列，加到每一列 |
| `(3, 1)` | `(1, 4)` | `(3, 4)`：两边都扩展 |
| `(3, 4)` | `(3,)` | 报错：最后一维 4 和 3 对不上 |

```python
a = np.arange(12).reshape(3, 4)
print((a + np.array([100, 200, 300, 400]))[0])  # → [100 201 302 403]
print((a + np.array([[100], [200], [300]]))[:, 0])  # → [100 204 308]
print((np.zeros((3, 1)) + np.zeros((1, 4))).shape)  # → (3, 4)
print(np.clip(np.array([-2, 3, 9]), 0, 5))      # → [0 3 5]
print(np.round([0.5, 1.5, 2.5]))                # → [0. 2. 2.]
a + np.array([1, 2, 3])                         # → ValueError: operands could not be broadcast together with shapes (3,4) (3,)
```

```python
x = np.array([[1, 2], [3, 4]])
print(x * x)                                    # → [[ 1  4] [ 9 16]]
print(x @ x)                                    # → [[ 7 10] [15 22]]
print((np.ones((4, 2, 3)) @ np.ones((3, 6))).shape)   # → (4, 2, 6)（批量矩阵乘法，4 是批次）
```

> [!WARNING]
> - `*` 是逐元素相乘，矩阵乘法用 `@`。
> - 广播从最后一维对齐：`(3, 4)` 加 `(3,)` 报错，要先把 `(3,)` 变成 `(3, 1)`（`b[:, None]` 或 `b.reshape(-1, 1)`）。
> - 能广播不等于算对：`(3, 1)` 减 `(3,)` 得到 `(3, 3)`，计算 MSE 这类指标时不会报错，但结果是错的（见读代码题）。
> - `np.round` 遇到 `.5` 取最近的偶数：`np.round(2.5)` → `2.0`。
> - `np.dot` 和 `np.matmul` 在高维时不同：`(5, 2, 3)` 和 `(4, 3, 6)` 用 `dot` 得到 `(5, 2, 4, 6)`，用 `matmul` 直接报错。批量矩阵乘法用 `@`，前面的批次维度要能广播。

🧪 **读代码题**：`loss` 是多少？为什么不是 `0.333…`？

```python
y_true = np.array([1.0, 2.0, 3.0])
y_pred = np.array([[1.0], [2.0], [4.0]])     # 模型输出常见的 (n, 1)
loss = np.mean((y_pred - y_true) ** 2)
print((y_pred - y_true).shape)
print(loss)
print(np.mean((y_pred.ravel() - y_true) ** 2))
```

<details><summary>💡 看答案</summary>

```text
(3, 3)
2.3333333333333335
0.3333333333333333
```

`(3, 1)` 减 `(3,)` 被广播成 `(3, 3)`，每个预测值和每个真实值都减了一次，平均的是 9 个差的平方。先用 `ravel()` 把预测值变成 `(3,)`，才是逐个样本相减，得到正确的 `1/3`。

</details>

> [!TIP]
> **延伸**：`np.einsum` 用下标字符串描述乘法和求和，`np.einsum("ij,jk->ik", a, b)` 就是矩阵乘法。后面学注意力机制时会用到。

<p align="right"><a href="#toc">⬆ 回到目录</a></p>
