# 概率与统计 复习笔记

[02 · 数学基础](README.md) ｜ [线性代数](linear-algebra.md) ｜ **概率与统计** ｜ [信息论](information-theory.md) ｜ [微积分与最优化](optimization.md)

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：公式速查 → 用 NumPy / SciPy 算一遍 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错（含课件勘误），**Tip** 是在大模型里的用处
> - 代码里 `# →` 后面是输出，示例适用 NumPy 2.x、SciPy 1.13+
> - 对应课件「LLM 中的数学速通」第二部分（第 22–42 页）

<a id="toc"></a>

| # | 章节 | 复习时先回答 |
| :-: | --- | --- |
| 1 | [🎲 随机变量与概率分布](#ch01) | 分类模型输出的 `[0.66, 0.24, 0.10]` 是哪种概率分布？ |
| 2 | [🔀 条件概率与贝叶斯公式](#ch02) | 患病率 1% 的病，准确率 99% 的检测结果阳性，真患病的概率有多大？ |
| 3 | [📊 期望与方差](#ch03) | `np.var` 和 `pandas` 的 `.var()` 对同一组数，结果为什么不一样？ |
| 4 | [🔗 协方差与相关系数](#ch04) | 相关系数为 0，两个变量就没有关系吗？ |
| 5 | [🧮 离散分布：伯努利、几何、二项、泊松](#ch05) | 抛 10 次均匀硬币，正好 5 次正面的概率是多少？ |
| 6 | [🔔 连续分布：正态、均匀、指数](#ch06) | 概率密度 $f(x)$ 能不能大于 1？ |
| 7 | [🎯 最大似然估计](#ch07) | 抛 10 次硬币 7 次正面，正面概率 $p$ 的最大似然估计是多少？ |

本篇所有代码都先执行：

```python
# 准备
import numpy as np
from scipy import stats
np.set_printoptions(precision=4, suppress=True)
```

---

<a id="ch01"></a>

## 🎲 1. 随机变量与概率分布

> [!NOTE]
> **读法**：**概率**反映随机事件出现的可能性大小，**概率论**研究随机现象的数量规律、度量不确定性。把随机事件的结果用数表示，就是随机变量；把它每个取值的可能性写出来，就是概率分布。

| 概念 | 说明 | 例子 |
| --- | --- | --- |
| 离散型随机变量 | 取值有限个或可数个 | 某地某年出生人口数、掷骰子的点数 |
| 连续型随机变量 | 取值无限个，无法一一列举 | 某地成年男性的体重 |
| 随机向量 | 几个随机变量按顺序排成向量 $\vec{x}(\xi)=[x_1(\xi),\dots,x_n(\xi)]^T$，$\xi$ 是样本空间里的样本点 | 一个人的（身高, 体重）；随机变量是一维随机向量的特例 |
| 分布列（离散） | 列出每个取值的概率 $P(X=x_k)=p_k$，$\sum_k p_k=1$ | 0-1 分布、几何分布、二项分布、泊松分布 |
| 概率密度函数 $f(x)$（连续） | 落在区间里的概率是曲线下面积 $P(a<X<b)=\int_a^b f(x)\,dx$ | 正态分布、均匀分布、指数分布，以及 $t$、$F$、$\chi^2$ 分布 |

课件提到概率在 AI 里的两类用法：**借助概率方法设计算法**（概率模型、朴素贝叶斯），**基于概率进行预测**（神经网络里的 softmax）。分类模型最后会给出样本属于每个类别的概率，组成一个概率向量，就是一个离散的类别分布。

```python
logits = np.array([2.0, 1.0, 0.1])                # 模型对 3 个类别的原始打分
p = np.exp(logits) / np.exp(logits).sum()         # softmax：变成概率分布
print(p, p.sum())                                 # → [0.659  0.2424 0.0986] 1.0

rng = np.random.default_rng(0)
print(rng.integers(1, 7, 10))                     # → [6 4 4 2 2 1 1 1 2 5]（离散：掷 10 次骰子）
print(rng.normal(170, 7, 3).round(1))             # → [172.5 179.1 176.6]（连续：3 个人的身高）
```

> [!WARNING]
> - 连续型随机变量取**某一个具体值**的概率是 0（$P(X=170)=0$），只有区间才有概率；$f(170)$ 是密度，不是概率。
> - 分布列所有概率加起来等于 1；密度函数是**曲线下总面积**等于 1，$f(x)$ 本身可以大于 1（[第 6 章](#ch06)）。

> [!TIP]
> **在大模型里**：语言模型每一步都输出一个「下一个 token」的分布列：词表有 15 万个 token，就是一个 15 万维、加起来等于 1 的概率向量。生成文本就是从这个分布里一次次采样，temperature、top-k、top-p 都是在调整这个分布。

🧪 **读代码题**：temperature 是把 logits 先除以 $T$ 再做 softmax。$T=0.5$ 和 $T=2$ 时分别打印什么？

```python
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

logits = np.array([2.0, 1.0, 0.1])
print(softmax(logits / 0.5))
print(softmax(logits / 2))
```

<details><summary>💡 看答案</summary>

```text
[0.8638 0.1169 0.0193]
[0.5017 0.3043 0.194 ]
```

$T<1$ 把差距放大，分布更「尖」，生成更确定；$T>1$ 把差距缩小，分布更「平」，生成更随机。`z - z.max()` 不改变结果，只是防止 `exp` 溢出。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch02"></a>

## 🔀 2. 条件概率与贝叶斯公式

> [!NOTE]
> **读法**：$P(B\mid A)$ 读作「已知 $A$ 发生，$B$ 发生的概率」。竖线右边是**已经知道的条件**，相当于把样本空间缩小到 $A$ 里面。

| 公式 | 写法 | 说明 |
| --- | --- | --- |
| 条件概率 | $P(B\mid A)=\dfrac{P(AB)}{P(A)}$ | $P(AB)$ 是 $A$、$B$ 同时发生的概率（韦恩图里的交集） |
| 乘法公式 | $P(AB)=P(B\mid A)P(A)=P(A\mid B)P(B)$ | 上式移项 |
| 全概率公式 | $P(A)=\sum_{i=1}^N P(A\mid B_i)P(B_i)$ | $B_1,\dots,B_N$ 互斥且覆盖所有情况，分情况加起来 |
| 贝叶斯公式 | $P(B_i\mid A)=\dfrac{P(A\mid B_i)P(B_i)}{\sum_{j=1}^N P(A\mid B_j)P(B_j)}$ | 分子用乘法公式，分母用全概率公式 |
| 独立 | $P(AB)=P(A)P(B)$，等价于 $P(B\mid A)=P(B)$ | 知道 $A$ 对判断 $B$ 没有帮助 |

贝叶斯公式各部分的名字：$P(B_i)$ 是**先验**（看到证据前的判断），$P(A\mid B_i)$ 是**似然**（这个原因下出现证据的可能性），$P(B_i\mid A)$ 是**后验**（看到证据后更新的判断）。课件说贝叶斯公式贯穿机器学习中随机问题分析的全过程，从文本分类（朴素贝叶斯）到概率图模型都以它为基础。

```python
# 某病患病率 1%；患者检测阳性的概率 99%；健康人误检为阳性的概率 5%
p_d, p_pos_d, p_pos_nd = 0.01, 0.99, 0.05
p_pos = p_pos_d * p_d + p_pos_nd * (1 - p_d)     # 全概率：阳性的总概率
print(round(p_pos, 4), round(p_pos_d * p_d / p_pos, 4))   # → 0.0594 0.1667

# 用模拟验证：100 万人
rng = np.random.default_rng(42)
n = 1_000_000
ill = rng.random(n) < p_d
pos = np.where(ill, rng.random(n) < p_pos_d, rng.random(n) < p_pos_nd)
print(round(ill[pos].mean(), 3))                  # → 0.167（阳性的人里真正患病的比例）
```

> [!WARNING]
> - $P(A\mid B)\neq P(B\mid A)$：「患者检测阳性」的概率 99%，不等于「检测阳性的人患病」的概率（只有 16.7%）。原因是健康人太多，5% 的误检人数（约 4.95%）远多于真患者（约 0.99%）。
> - 用贝叶斯公式时不能忽略先验 $P(B_i)$：先验很小，似然再高，后验也可能不高。
> - 互斥和独立是两回事：互斥是 $P(AB)=0$；两个概率都不为 0 的互斥事件一定**不**独立。

🧪 **读代码题**：第一次阳性后，再独立地复查一次又是阳性，真患病的概率是多少？（提示：把第一次的后验当作新的先验）

```python
prior = 0.1667
post = 0.99 * prior / (0.99 * prior + 0.05 * (1 - prior))
print(round(post, 4))
```

<details><summary>💡 看答案</summary>

```text
0.7984
```

两次阳性后，患病概率从 16.7% 升到约 80%。这就是贝叶斯「用新证据不断更新判断」的过程：上一轮的后验是下一轮的先验。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch03"></a>

## 📊 3. 期望与方差

> [!NOTE]
> **读法**：期望 $E(X)$ 是「按概率加权的平均值」，反映随机变量平均值的大小；方差 $D(X)$ 是「离期望有多远」的平均，衡量偏离程度。方差也常写成 $\mathrm{Var}(X)$，标准差 $\sigma=\sqrt{D(X)}$。

| 公式 | 离散型 | 连续型 |
| --- | --- | --- |
| 期望 | $E(X)=\sum_k x_k\,p(x_k)$ | $E(X)=\int_{-\infty}^{+\infty}x f(x)\,dx$ |
| 方差 | $D(X)=\sum_k (x_k-\mu)^2\,p(x_k)$ | $D(X)=\int_{-\infty}^{+\infty}(x-\mu)^2 f(x)\,dx$ |
| 方差的简便算法 | $D(X)=E(X^2)-[E(X)]^2$ | 同左 |
| 线性性质 | $E(aX+b)=aE(X)+b$，$E(X+Y)=E(X)+E(Y)$ | $D(aX+b)=a^2D(X)$ |

其中 $p(x_k)$ 是取值 $x_k$ 的概率，$f(x)$ 是概率密度函数，$\mu=E(X)$。

从数据算的时候分两种：

| 名称 | 公式 | NumPy | pandas |
| --- | --- | --- | --- |
| 总体方差 | $\frac{1}{n}\sum_i(x_i-\bar{x})^2$ | `np.var(x)`（默认 `ddof=0`） | `s.var(ddof=0)` |
| 样本方差（无偏估计） | $\frac{1}{n-1}\sum_i(x_i-\bar{x})^2$ | `np.var(x, ddof=1)` | `s.var()`（默认 `ddof=1`） |

```python
# 掷一个均匀骰子
x = np.arange(1, 7)
px = np.full(6, 1 / 6)
E = np.sum(x * px)
D = np.sum((x - E) ** 2 * px)
print(E, round(D, 4), round(np.sum(x ** 2 * px) - E ** 2, 4))   # → 3.5 2.9167 2.9167

data = np.array([2., 4, 4, 4, 5, 5, 7, 9])
print(data.mean(), data.var(), data.var(ddof=1), data.std())   # → 5.0 4.0 4.571428571428571 2.0
import pandas as pd
print(pd.Series(data).var())                     # → 4.571428571428571（pandas 默认除以 n-1）
```

> [!WARNING]
> - **课件勘误**：第 29 页离散型方差写成 $D(X)=\sum_{k=1}^n(x_k-\mu)^2$，漏了概率 $p(x_k)$；第 28 页连续型期望的积分上下限写成了 $\pm\omega$，应为 $\pm\infty$。
> - 课件第 29 页的文字「样本方差是各个样本数据与平均数之差的平方和的平均数」说的是除以 $n$；统计里的「样本方差」通常除以 $n-1$。NumPy 默认除以 $n$，pandas 默认除以 $n-1$，数据少时差别明显。
> - 期望可以不是任何一个可能的取值：骰子的期望 3.5 永远掷不出来。
> - $D(aX)=a^2D(X)$，不是 $aD(X)$；$D(X+Y)=D(X)+D(Y)$ 只在 $X$、$Y$ 不相关时成立（[下一章](#ch04)）。

> [!TIP]
> **在大模型里**：神经网络初始化（Xavier、Kaiming）就是在控制每层输出的**方差**，让信号一层层传下去不爆炸也不消失；Transformer 的注意力分数要除以 $\sqrt{d_k}$，也是因为 $d_k$ 个独立项相加后方差变成 $d_k$ 倍，除以标准差把方差拉回 1。

🧪 **读代码题**：打印什么？

```python
x = np.array([1., 2, 3, 4])
print(x.var(), (10 * x).var(), (x + 100).var())
```

<details><summary>💡 看答案</summary>

```text
1.25 125.0 1.25
```

均值 2.5，偏差平方 2.25、0.25、0.25、2.25，平均 1.25。乘 10 方差变成 $10^2=100$ 倍；整体加 100 只是平移，方差不变。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch04"></a>

## 🔗 4. 协方差与相关系数

> [!NOTE]
> **读法**：协方差看两个变量的**变化趋势是否一致**：一起变大为正，一个大一个小为负。相关系数是把协方差除以两个标准差，去掉单位，只剩 $[-1, 1]$ 之间的「线性相关程度」。

| 公式 | 写法 |
| --- | --- |
| 协方差 | $\mathrm{Cov}(X,Y)=E\{[X-E(X)][Y-E(Y)]\}=E(XY)-E(X)E(Y)$ |
| 常用等式 | $\mathrm{Cov}(X,Y)=\mathrm{Cov}(Y,X)$；$\mathrm{Cov}(X,X)=D(X)$ |
| 和的方差 | $D(X+Y)=D(X)+D(Y)+2\,\mathrm{Cov}(X,Y)$ |
| 相关系数（皮尔逊） | $\rho=\dfrac{\mathrm{Cov}(X,Y)}{\sigma_X\sigma_Y}=\dfrac{\mathrm{Cov}(X,Y)}{\sqrt{D(X)}\sqrt{D(Y)}}$ |
| NumPy | `np.cov(x, y)`（返回 2×2 协方差矩阵，默认 `ddof=1`）、`np.corrcoef(x, y)` |

相关系数由统计学家卡尔·皮尔逊设计，最常用的就是皮尔逊相关系数：$\rho=1$ 完全正线性相关，$\rho=-1$ 完全负线性相关，$\rho=0$ 没有**线性**相关。

```python
x = np.array([1., 2, 3, 4, 5])
y = 2 * x + 1
print(np.cov(x, y))                     # → [[ 2.5  5. ] [ 5.  10. ]]（对角线是各自的方差）
print(np.cov(x, y, ddof=0)[0, 1], np.mean(x * y) - x.mean() * y.mean())   # → 4.0 4.0
print(np.corrcoef(x, y)[0, 1], np.corrcoef(x, -y)[0, 1])   # → 0.9999999999999999 -0.9999999999999999
print(np.corrcoef(x, 100 * y)[0, 1], np.cov(x, 100 * y)[0, 1])   # → 0.9999999999999998 500.0

# 验证 D(X+Y) = D(X) + D(Y) + 2Cov(X,Y)
rng = np.random.default_rng(0)
X = rng.normal(0, 1, 100000)
Y = 0.5 * X + rng.normal(0, 1, 100000)
print(round(np.var(X + Y), 3), round(np.var(X) + np.var(Y) + 2 * np.cov(X, Y, ddof=0)[0, 1], 3))   # → 3.26 3.26
```

> [!WARNING]
> - 协方差的大小受单位影响：`y` 放大 100 倍，协方差从 5 变成 500，相关系数不变。比较相关强弱要看相关系数。
> - 相关系数只衡量**线性**关系：$\rho=0$ 不代表没关系（见读代码题）。$X$、$Y$ 独立能推出不相关，反过来不行。
> - 相关不等于因果。
> - `np.cov` 返回的是**矩阵**，要取 `[0, 1]` 才是 $X$ 和 $Y$ 的协方差；而且默认 `ddof=1`，和 `np.var` 的默认值不一样。

🧪 **读代码题**：$y=x^2$，$y$ 完全由 $x$ 决定。相关系数是多少？

```python
x = np.array([-2., -1, 0, 1, 2])
y = x ** 2
print(np.corrcoef(x, y)[0, 1])
```

<details><summary>💡 看答案</summary>

```text
0.0
```

$x$ 关于 0 对称，左半边 $y$ 随 $x$ 增大而减小，右半边随 $x$ 增大而增大，线性趋势正好抵消。两个变量有确定的关系，但不是线性关系，所以相关系数是 0。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch05"></a>

## 🧮 5. 离散分布：伯努利、几何、二项、泊松

> [!NOTE]
> **读法**：四个分布都从「一次试验成功概率是 $p$」出发：做 1 次看成不成功是**伯努利**；一直做到第一次成功是**几何**；做 $n$ 次数成功几次是**二项**；$n$ 很大、$p$ 很小、平均成功 $\lambda$ 次是**泊松**。

| 分布 | 记号 | 分布列 $P(X=k)$ | 期望 | 方差 | 例子 | SciPy |
| --- | --- | --- | --- | --- | --- | --- |
| 伯努利（0-1 分布） | $X\sim B(1,p)$ | $p^k(1-p)^{1-k}$，$k=0,1$ | $p$ | $p(1-p)$ | 抛一次硬币；二分类的标签 | `stats.bernoulli(p)` |
| 几何 | $X\sim G(p)$ | $(1-p)^{k-1}p$，$k=1,2,\dots$ | $\dfrac{1}{p}$ | $\dfrac{1-p}{p^2}$ | 第几次投篮才第一次投中 | `stats.geom(p)` |
| 二项 | $X\sim B(n,p)$ | $C_n^k p^k(1-p)^{n-k}$，$k=0,\dots,n$ | $np$ | $np(1-p)$ | 抛 $n$ 次硬币正面的次数 | `stats.binom(n, p)` |
| 泊松 | $X\sim P(\lambda)$ 或 $\pi(\lambda)$ | $\dfrac{\lambda^k e^{-\lambda}}{k!}$，$k=0,1,\dots$ | $\lambda$ | $\lambda$ | 一小时内到店的顾客数 | `stats.poisson(lam)` |

![常见分布的图像：上排是伯努利、几何、二项、泊松的分布列，下排是正态、均匀、指数的密度曲线，以及 n 很大 p 很小时二项分布和泊松分布几乎重合](assets/prob-distributions.png)

<sub>图：上排离散分布，下排连续分布（[第 6 章](#ch06)）。最后一格：$B(1000, 0.003)$ 和 $P(3)$ 几乎重合。课件里的分布图有几张图例和曲线对不上，以这张为准。生成代码见 [code/make_figures.py](code/make_figures.py)。</sub>

```python
print(stats.bernoulli(0.3).pmf([0, 1]))            # → [0.7 0.3]
g = stats.geom(0.2)
print(g.pmf([1, 2, 3]), g.mean(), g.var())         # → [0.2   0.16  0.128] 5.0 20.0
b = stats.binom(10, 0.5)
print(round(b.pmf(5), 4), b.mean(), b.var())       # → 0.2461 5.0 2.5
po = stats.poisson(3)
print(round(po.pmf(0), 4), round(po.pmf(3), 4), po.mean(), po.var())   # → 0.0498 0.224 3.0 3.0

from math import comb, exp, factorial              # 手算验证
print(round(comb(10, 5) * 0.5 ** 10, 4), round(3 ** 3 * exp(-3) / factorial(3), 4))   # → 0.2461 0.224

print(round(stats.binom(1000, 0.003).pmf(3), 4))   # → 0.2244（和泊松 λ=np=3 的 0.224 几乎一样）

rng = np.random.default_rng(0)                     # 抽样
s = rng.binomial(10, 0.5, 100000)
print(round(s.mean(), 3), round(s.var(), 3))       # → 4.999 2.498（接近 np=5、np(1-p)=2.5）
```

> [!WARNING]
> - **课件勘误**：第 40 页总结表的「数学符号」一列错位了一行：伯努利应为 $B(1,p)$（课件写 `//`），几何应为 $G(p)$（课件写 $B(n,p)$），二项应为 $B(n,p)$（课件写 $\pi(\lambda)$），泊松应为 $P(\lambda)$ 或 $\pi(\lambda)$（课件写 $G(p)$）。上面的表已改正。
> - 几何分布有两种定义：课件和 SciPy 的 `geom` 是「第 $k$ 次**首次成功**」，$k$ 从 1 开始，期望 $1/p$；有的书定义成「成功前**失败了**几次」，$k$ 从 0 开始，期望 $(1-p)/p$。
> - `pmf` 是离散分布的概率（probability mass function），连续分布用 `pdf`（密度）；离散分布没有 `pdf` 方法。
> - 二项分布的组合数 $C_n^k$ 也写作 $\binom{n}{k}$，Python 里是 `math.comb(n, k)`。

🧪 **读代码题**：某客服平均每小时接到 3 个电话（泊松分布）。一小时里一个电话都没有、以及超过 5 个的概率分别是多少？

```python
po = stats.poisson(3)
print(round(po.pmf(0), 4), round(1 - po.cdf(5), 4), round(po.sf(5), 4))
```

<details><summary>💡 看答案</summary>

```text
0.0498 0.0839 0.0839
```

$P(X=0)=e^{-3}\approx 0.0498$。「超过 5 个」是 $P(X>5)=1-P(X\le5)$，`cdf(5)` 是 $P(X\le5)$；`sf`（survival function）直接算 $1-\text{cdf}$，两者相同。注意「超过 5」不含 5。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch06"></a>

## 🔔 6. 连续分布：正态、均匀、指数

> [!NOTE]
> **读法**：连续分布给的是密度函数 $f(x)$，概率是曲线下的面积。正态分布是「钟形」，大量独立小因素叠加的结果都接近它；均匀分布是「每处一样可能」；指数分布描述「等多久才发生」。

| 分布 | 记号 | 密度函数 $f(x)$ | 期望 | 方差 | SciPy |
| --- | --- | --- | --- | --- | --- |
| 正态（高斯） | $X\sim N(\mu,\sigma^2)$ | $\dfrac{1}{\sqrt{2\pi}\sigma}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$ | $\mu$ | $\sigma^2$ | `stats.norm(loc=μ, scale=σ)` |
| 均匀 | $X\sim U(a,b)$ | $\dfrac{1}{b-a}$，$a<x<b$ | $\dfrac{a+b}{2}$ | $\dfrac{(b-a)^2}{12}$ | `stats.uniform(loc=a, scale=b-a)` |
| 指数 | $X\sim E(\lambda)$ | $\lambda e^{-\lambda x}$，$x\ge0$ | $\dfrac{1}{\lambda}$ | $\dfrac{1}{\lambda^2}$ | `stats.expon(scale=1/λ)` |

正态分布的 **68-95-99.7 规则**：落在 $\mu\pm\sigma$、$\mu\pm2\sigma$、$\mu\pm3\sigma$ 之内的概率分别约是 68.3%、95.4%、99.7%。指数分布有**无记忆性**：已经等了 $s$ 分钟，再等 $t$ 分钟的概率和从头开始等 $t$ 分钟一样。

```python
n = stats.norm(0, 1)                                 # 标准正态
print(round(n.pdf(0), 4))                            # → 0.3989（峰值 1/√(2π)）
print(round(n.cdf(1) - n.cdf(-1), 4), round(n.cdf(2) - n.cdf(-2), 4), round(n.cdf(3) - n.cdf(-3), 4))
                                                     # → 0.6827 0.9545 0.9973
print(round(stats.norm(0, 0.1).pdf(0), 4))           # → 3.9894（σ 小，密度可以大于 1）

u = stats.uniform(loc=2, scale=4)                    # U(2, 6)：scale 是区间长度 b-a
print(u.mean(), round(u.var(), 4), u.pdf(3))         # → 4.0 1.3333 0.25

e = stats.expon(scale=1 / 2)                         # λ = 2：scale 是 1/λ
print(e.mean(), e.var(), e.pdf(0))                   # → 0.5 0.25 2.0

e2 = stats.expon(scale=2)                            # λ = 0.5，平均等 2 分钟
print(round(e2.sf(5) / e2.sf(2), 4), round(e2.sf(3), 4))   # → 0.2231 0.2231（无记忆性）

rng = np.random.default_rng(0)
x = rng.normal(170, 7, 100000)                       # 抽样：μ=170，σ=7
print(round(x.mean(), 2), round(x.std(), 2))         # → 169.99 7.0
```

> [!WARNING]
> - SciPy 的参数统一叫 `loc`、`scale`，**不是**课本上的参数：`stats.uniform(2, 6)` 是 $U(2, 8)$ 而不是 $U(2, 6)$；`stats.expon(2)` 是把指数分布**平移** 2，期望变成 3，而不是 $\lambda=2$。指数分布的 $\lambda$ 要写成 `scale=1/λ`。
> - `stats.norm(μ, σ)` 和 `rng.normal(μ, σ)` 的第二个参数是**标准差** $\sigma$，不是方差 $\sigma^2$；而记号 $N(\mu,\sigma^2)$ 里写的是方差。
> - **课件勘误**：第 38 页均匀分布的英文副标题写成了 Gaussian Distribution，应为 Uniform Distribution；第 41 页总结表均匀分布的方差少了半个括号，应为 $(b-a)^2/12$；第 37 页正态分布图里标 $\mu=0,\sigma=1$ 的曲线峰值约 0.8，那是 $\sigma=0.5$ 的曲线（$\sigma=1$ 的峰值是 0.399）。

> [!TIP]
> **在大模型里**：权重初始化常从正态分布或均匀分布抽样；扩散模型每一步加的是高斯噪声；VAE 的隐变量假设服从标准正态分布。

🧪 **读代码题**：某次考试成绩服从 $N(70, 10^2)$。90 分以上的比例、以及前 10% 的分数线分别是多少？

```python
score = stats.norm(70, 10)
print(round(score.sf(90), 4))
print(round(score.ppf(0.9), 2))
```

<details><summary>💡 看答案</summary>

```text
0.0228
82.82
```

90 分是 $\mu+2\sigma$，高于它的比例约 $(1-0.9545)/2\approx2.28\%$。`ppf` 是 `cdf` 的反函数：累积概率 0.9 对应的分数是 82.82，超过它的就是前 10%。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch07"></a>

## 🎯 7. 最大似然估计

> [!NOTE]
> **读法**：模型的形式已定（比如正态分布），参数 $\theta$ 未知（比如期望 $\mu$）；手里有一批观测数据。**最大似然估计（MLE）**就是找一个 $\theta$，让「观测到这批数据」的概率最大：$\hat\theta_{MLE}=\arg\max_\theta \prod_i P(x_i\mid\theta)$。

| 步骤 | 课件的例子 | 公式 |
| --- | --- | --- |
| 1. 模型已定 | 正态分布 | $x_i\sim N(\mu,\sigma^2)$ |
| 2. 参数未知 | 分布的期望 $\mu$ 未知 | $\theta=\mu$ |
| 3. 观测数据 | 采样获取部分数据 | $x_1,\dots,x_n$ |
| 4. 写似然函数 | — | $L(\theta)=\prod_{i=1}^n P(x_i\mid\theta)$ |
| 5. 取对数（乘积变求和） | — | $\ell(\theta)=\sum_{i=1}^n\log P(x_i\mid\theta)$ |
| 6. 求最大值 | 算出 $\mu_{MLE}$ | 令导数为 0，或用梯度下降 |

常见结论：抛硬币（伯努利）的 $\hat p_{MLE}$ = 正面次数 / 总次数；正态分布的 $\hat\mu_{MLE}$ = 样本均值，$\hat\sigma^2_{MLE}$ = 除以 $n$ 的方差（`ddof=0`）。

课件提到逻辑斯特回归（LR）的核心就是构造对数损失函数后用极大似然估计。更一般地：**最大化对数似然 = 最小化负对数似然（NLL）**，而分类任务的 NLL 就是交叉熵损失（见[信息论第 4 章](information-theory.md#ch04)）。

```python
flips = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 1])     # 10 次抛硬币，7 次正面
ps = np.linspace(0.01, 0.99, 99)                     # 候选的 p
loglik = flips.sum() * np.log(ps) + (len(flips) - flips.sum()) * np.log(1 - ps)
print(flips.mean(), ps[np.argmax(loglik)].round(2)) # → 0.7 0.7（网格搜索的最大值就在样本比例处）
print(0.7 ** 7 * 0.3 ** 3, 0.5 ** 10)                # → 0.002223566099999999 0.0009765625

rng = np.random.default_rng(1)
data = rng.normal(5, 2, 1000)                        # 真实 μ=5，σ²=4
print(round(data.mean(), 3), round(data.var(), 3))   # → 4.891 3.891
mu, sigma = stats.norm.fit(data)                     # SciPy 用 MLE 拟合
print(round(mu, 3), round(sigma ** 2, 3))            # → 4.891 3.891（就是均值和 ddof=0 的方差）
```

> [!WARNING]
> - 似然 $L(\theta)$ 不是 $\theta$ 的概率分布：它是「固定数据、看不同参数」的函数，对 $\theta$ 积分不等于 1。
> - 一定要取**对数**：1000 个小于 1 的概率连乘会下溢成 0 附近（见读代码题）；对数不改变最大值的位置。
> - 数据少时 MLE 容易极端：抛 3 次全是正面，$\hat p=1$，认为永远不会出现反面。加先验（最大后验估计 MAP）或平滑可以缓解。

> [!TIP]
> **在大模型里**：预训练的目标就是最大似然：让模型给训练语料里真实出现的下一个 token 尽可能高的概率，$\max\sum_t\log P(x_t\mid x_{<t})$。代码里写的「最小化交叉熵损失」和它是同一件事。

🧪 **读代码题**：1000 次抛硬币的似然直接连乘，和取对数后求和，分别打印什么量级？

```python
rng = np.random.default_rng(1)
big = rng.random(1000) < 0.7
probs = np.where(big, 0.7, 0.3)                      # 每次结果在 p=0.7 下的概率
print(np.prod(probs))
print(np.sum(np.log(probs)))
```

<details><summary>💡 看答案</summary>

```text
8.342692128450835e-271
-621.8791742399271
```

连乘得到 $10^{-271}$ 量级，再多几百个样本就会变成 0.0（float64 最小约 $10^{-308}$），无法比较大小；取对数后是普通大小的负数，可以放心比较、求导。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>
