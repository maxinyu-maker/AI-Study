# 信息论 复习笔记

[02 · 数学基础](README.md) ｜ [线性代数](01-linear-algebra.md) ｜ [概率与统计](02-probability.md) ｜ **信息论** ｜ [微积分与最优化](04-optimization.md)

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：公式速查 → 用 NumPy / SciPy 算一遍 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错（含课件勘误），**Tip** 是在大模型里的用处
> - 代码里 `# →` 后面是输出，示例适用 NumPy 2.x、SciPy 1.13+
> - 对应课件「LLM 中的数学速通」第三部分（第 44–50 页）。这一部分是训练大模型时**损失函数**的来源，建议和[概率与统计第 6 章](02-probability.md#ch06)一起看

<a id="toc"></a>

| # | 章节 | 复习时先回答 |
| :-: | --- | --- |
| 1 | [🌀 熵](#ch01) | 均匀硬币和 90% 正面的硬币，哪个熵大？各是多少 bit？ |
| 2 | [🔗 联合熵与条件熵](#ch02) | 已知 $X$ 之后，$Y$ 的不确定性是变大还是变小？ |
| 3 | [↔️ 相对熵（KL 散度）](#ch03) | $D(P\Vert Q)$ 和 $D(Q\Vert P)$ 相等吗？ |
| 4 | [✖️ 交叉熵](#ch04) | 为什么分类任务最小化交叉熵，等价于最小化 KL 散度？ |
| 5 | [🤝 互信息与常用等式](#ch05) | 两个随机变量独立时，互信息是多少？ |
| 6 | [🗺️ 总结：所有概念放在一起对比](#ch06) | 联合熵 $H(X,Y)$ 和交叉熵 $H(P,Q)$ 有什么不同？ |

本篇所有代码都先执行：

```python
# 准备
import numpy as np
from scipy import stats
from scipy.special import softmax, log_softmax
np.set_printoptions(precision=4, suppress=True)

def H(p, base=2):
    """离散分布的熵，默认以 2 为底（单位 bit）；概率为 0 的项按 0 处理"""
    p = np.asarray(p, dtype=float).ravel()
    p = p[p > 0]
    return np.sum(p * np.log(1 / p)) / np.log(base)
```

---

<a id="ch01"></a>

## 🌀 1. 熵

> [!NOTE]
> **读法**：$\log\frac{1}{P(x)}$ 是事件 $x$ 的**信息量**：越不可能发生的事，发生了带来的信息越多。**熵**是信息量的期望，衡量随机变量的不确定性：熵越大，越难猜，含有的信息量越多。

| 内容 | 公式 |
| --- | --- |
| 熵 | $H(X)=-\sum_{i=1}^n P(x_i)\log P(x_i)=\sum_{i=1}^n P(x_i)\log\dfrac{1}{P(x_i)}$ |
| 记号 | 随机变量 $X=\{x_1,\dots,x_n\}$ 的分布为 $P(X=x_i)=p_i$ |
| 单位 | $\log_2$ 是 bit（比特），$\ln$ 是 nat（奈特）；PyTorch 等框架都用 $\ln$ |
| 取值范围 | $0\le H(X)\le\log n$：确定事件熵为 0；$n$ 个结果等可能时熵最大 |
| 约定 | $0\log0=0$（概率为 0 的结果不贡献熵） |

```python
print(H([0.5, 0.5]), round(H([0.9, 0.1]), 4))      # → 1.0 0.469（均匀硬币最难猜）
print(H([0.25] * 4), H([1.0, 0.0]))                # → 2.0 0.0（4 个等可能结果 2 bit；确定事件 0）
print(round(stats.entropy([0.9, 0.1], base=2), 4)) # → 0.469（SciPy 自带）
print(round(stats.entropy([0.9, 0.1]), 4))         # → 0.3251（不写 base 默认用 ln，单位 nat）
```

![左图：抛硬币的熵随正面概率 p 变化，p=0.5 时最大为 1 bit；右图：交叉熵损失 -ln q 随模型给正确类别的概率 q 变化，q 越小损失越大](assets/info-entropy-ce.png)

<sub>图：左边是本章的二元熵，右边是[第 4 章](#ch04)的交叉熵损失。生成代码见 [code/make_figures.py](code/make_figures.py)。</sub>

> [!WARNING]
> - **课件勘误**：第 44 页熵公式的第二个等号写成了 $\sum P(x_i)\dfrac{1}{\log P(x_i)}$，应为 $\sum P(x_i)\log\dfrac{1}{P(x_i)}$（倒数在 $\log$ 里面，不是把 $\log$ 放到分母）。按课件写法算出来是负数（见读代码题）。
> - 直接写 `-np.sum(p * np.log(p))`，遇到概率 0 会得到 `0 * -inf = nan`。要先去掉 0，或者用 `scipy.stats.entropy`。
> - 比较熵的大小时底数要统一：1 bit = ln 2 ≈ 0.693 nat。

> [!TIP]
> **在大模型里**：下一个 token 分布的熵可以衡量模型「有多确定」：熵低说明模型很有把握，熵高说明候选很多。有些采样策略和强化学习训练会监控或调整这个熵。

🧪 **读代码题**：按课件第 44 页的写法计算 `[0.9, 0.1]` 的熵，打印什么？

```python
p = np.array([0.9, 0.1])
print(np.sum(p * 1 / np.log2(p)))
print(np.sum(p * np.log2(1 / p)))
```

<details><summary>💡 看答案</summary>

```text
-5.951035130630925
0.46899559358928133
```

$\log_2 p$ 是负数，它的倒数也是负数，课件写法得到负的「熵」。熵一定 $\ge0$，正确写法得到 0.469 bit。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch02"></a>

## 🔗 2. 联合熵与条件熵

> [!NOTE]
> **读法**：联合熵 $H(X,Y)$ 是把 $(X,Y)$ 当作一个整体的不确定性；条件熵 $H(Y\mid X)$ 是**已经知道 $X$ 之后**，$Y$ 还剩多少不确定性。

| 名称 | 公式 | 含义 |
| --- | --- | --- |
| 联合熵 | $H(X,Y)=-\sum_i\sum_j P(x_i,y_j)\log P(x_i,y_j)=E\left[\log\dfrac{1}{P(x,y)}\right]$ | 二维随机变量 $(X,Y)$ 的不确定性 |
| 条件熵 | $H(Y\mid X)=-\sum_{x,y}P(x,y)\log P(y\mid x)$ | 已知 $X$ 的条件下，$Y$ 的不确定性 |
| 另一种写法 | $H(Y\mid X)=\sum_x P(x)\,H(Y\mid X=x)$ | 对每个 $x$ 算一次 $Y$ 的熵，再按 $P(x)$ 加权平均 |
| 链式法则 | $H(Y\mid X)=H(X,Y)-H(X)$ | 课件第 50 页的常用等式 |
| 不等式 | $H(Y\mid X)\le H(Y)$ | 多知道一些信息，不确定性不会增加；独立时取等号 |

下面的例子：$X$ 是天气（晴 / 雨），$Y$ 是是否带伞（不带 / 带），联合分布写成一张表，行是 $X$，列是 $Y$。

```python
Pxy = np.array([[0.4, 0.1],     # 晴：不带伞 0.4，带伞 0.1
                [0.1, 0.4]])    # 雨：不带伞 0.1，带伞 0.4
Px = Pxy.sum(axis=1)            # 边缘分布：按行加
Py = Pxy.sum(axis=0)            # 边缘分布：按列加
print(Px, Py)                                     # → [0.5 0.5] [0.5 0.5]
print(round(H(Pxy), 4), H(Px), H(Py))             # → 1.7219 1.0 1.0

Py_given_x = Pxy / Px[:, None]                    # 条件分布 P(y|x)：每行除以该行的和
print(Py_given_x)                                 # → [[0.8 0.2] [0.2 0.8]]
print(round(H(Pxy) - H(Px), 4))                   # → 0.7219（链式法则）
print(round(-np.sum(Pxy * np.log2(Py_given_x)), 4))                      # → 0.7219（定义）
print(round(np.sum(Px * np.array([H(row) for row in Py_given_x])), 4))   # → 0.7219（加权平均）
```

不知道天气时，带不带伞是 1 bit 的不确定性；知道天气后降到 0.72 bit。少掉的 0.28 bit 就是[第 5 章](#ch05)的互信息。

> [!WARNING]
> - 条件熵的公式里，$\log$ 里面是**条件概率** $P(y\mid x)$，前面的权重是**联合概率** $P(x,y)$，不是 $P(y\mid x)$。
> - $H(Y\mid X)$ 和 $H(X\mid Y)$ 一般不相等。
> - 联合分布表要先确认所有格子加起来等于 1，再求边缘分布：按行加还是按列加，取决于哪个变量放在行上。

🧪 **读代码题**：如果天气和带伞完全无关（每格都是 0.25），联合熵和条件熵是多少？

```python
Pind = np.full((2, 2), 0.25)
print(H(Pind), H(Pind) - H(Pind.sum(axis=1)))
```

<details><summary>💡 看答案</summary>

```text
2.0 1.0
```

4 个格子等可能，联合熵 2 bit = $H(X)+H(Y)$。知道天气对猜带伞没帮助，$H(Y\mid X)=H(Y)=1$ bit。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch03"></a>

## ↔️ 3. 相对熵（KL 散度）

> [!NOTE]
> **读法**：$P$ 是真实分布，$Q$ 是用来拟合 $P$ 的分布。相对熵 $D(P\Vert Q)$ 是用 $Q$ 来近似 $P$ 时产生的**信息损耗**，可以理解成两个分布的「差距」，但它不是距离。

| 内容 | 公式 / 性质 |
| --- | --- |
| 相对熵（Kullback–Leibler divergence） | $D(P\Vert Q)=\sum_{i=1}^n P(x_i)\log\dfrac{P(x_i)}{Q(x_i)}$ |
| 非负 | $D(P\Vert Q)\ge0$，当且仅当 $P=Q$ 时等于 0 |
| 不对称 | $D(P\Vert Q)\neq D(Q\Vert P)$，所以不是真正的距离 |
| 无穷大 | 只要某处 $P(x)>0$ 而 $Q(x)=0$，$D(P\Vert Q)=\infty$ |
| SciPy | `stats.entropy(P, Q)` 传两个分布就是 KL 散度（默认用 ln） |

```python
P = np.array([0.5, 0.5])                           # 真实分布：均匀硬币
Q = np.array([0.9, 0.1])                           # 拟合分布：以为硬币偏向正面
print(round(np.sum(P * np.log(P / Q)), 4), round(np.sum(Q * np.log(Q / P)), 4))   # → 0.5108 0.3681
print(round(stats.entropy(P, Q), 4), round(stats.entropy(Q, P), 4))               # → 0.5108 0.3681
print(stats.entropy(P, P))                         # → 0.0（分布相同）
print(stats.entropy([0.5, 0.5], [1.0, 0.0]))       # → inf（Q 认为不可能的事，P 里会发生）
```

> [!WARNING]
> - 两个参数的顺序有意义：$D(P\Vert Q)$ 是按 $P$ 加权的，`stats.entropy(P, Q)` 也是 $P$ 在前。
> - 实际计算 $Q$ 里不能有 0（或者要加一个很小的数平滑），否则得到 `inf`。
> - KL 不满足三角不等式，也不对称，叫「散度」不叫「距离」。

> [!TIP]
> **在大模型里**：RLHF（PPO）和 GRPO 训练时会在奖励里减去「当前模型和参考模型的 KL 散度」，防止模型为了刷奖励跑得离原模型太远；知识蒸馏让学生模型的输出分布去拟合老师模型，最小化的也是 KL 散度。

🧪 **读代码题**：打印什么？

```python
P = np.array([0.2, 0.3, 0.5])
print(stats.entropy(P, P), stats.entropy(P, P[::-1]) == stats.entropy(P[::-1], P))
```

<details><summary>💡 看答案</summary>

```text
0.0 True
```

分布和自己的 KL 散度是 0。第二个结果是 `True` 不说明 KL 对称：`P` 和它的反序 `[0.5, 0.3, 0.2]` 恰好互为镜像，两个方向的求和项只是换了顺序。换成本章开头的 `[0.5, 0.5]` 和 `[0.9, 0.1]` 就不相等了（0.5108 和 0.3681）。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch04"></a>

## ✖️ 4. 交叉熵

> [!NOTE]
> **读法**：交叉熵 $H(P,Q)$ 是「真实分布是 $P$，却按 $Q$ 来编码」时，平均需要的信息量。它等于 $P$ 自己的熵加上 KL 散度，所以**相对熵 = 交叉熵 − 熵**。

| 内容 | 公式 |
| --- | --- |
| 交叉熵 | $H(P,Q)=-\sum_{i=1}^n P(x_i)\log Q(x_i)$ |
| 和 KL 的关系 | $D(P\Vert Q)=\sum P\log P-\sum P\log Q=-H(P)+H(P,Q)$ |
| 训练时 | 真实分布 $P$（数据标签）固定，$H(P)$ 是常数，**最小化交叉熵 = 最小化 KL 散度** |
| 分类损失 | 标签是 one-hot（只有正确类别 $y$ 是 1）：$H(P,Q)=-\log Q(y)$ |
| 困惑度 | $\text{PPL}=e^{\text{平均交叉熵}}$，相当于「模型在几个候选里犹豫」 |

```python
P = np.array([0.5, 0.5]); Q = np.array([0.9, 0.1])
Hp = -np.sum(P * np.log(P))
CE = -np.sum(P * np.log(Q))
KL = np.sum(P * np.log(P / Q))
print(round(Hp, 4), round(CE, 4), round(Hp + KL, 4))    # → 0.6931 1.204 1.204（交叉熵 = 熵 + KL）

# 分类：模型输出 logits，正确类别是 0
logits = np.array([2.0, 1.0, 0.1])
q = softmax(logits)
print(q)                                           # → [0.659  0.2424 0.0986]
onehot = np.array([1, 0, 0])
print(round(-np.sum(onehot * np.log(q)), 4))       # → 0.417（完整公式）
print(round(-np.log(q[0]), 4))                     # → 0.417（one-hot 只剩正确类别那一项）
print(round(-log_softmax(logits)[0], 4))           # → 0.417（实际代码的写法，数值更稳定）

# 一个 batch：3 个样本，取平均
logits_b = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.0], [1.0, 1.0, 1.0]])
labels = np.array([0, 1, 2])
loss = -log_softmax(logits_b, axis=1)[np.arange(3), labels].mean()
print(round(loss, 4), round(np.exp(loss), 4))      # → 0.5708 1.7697（平均损失和困惑度）
```

> [!WARNING]
> - 先 softmax 再 `np.log` 在 logits 很大时会出问题：`np.exp(1000)` 溢出成 `inf`，得到 `nan`。用 `log_softmax`（内部用 logsumexp 技巧）。
> - PyTorch 的 `nn.CrossEntropyLoss` 要的是 **logits**，内部自己做 log-softmax；先手动 softmax 再传进去，等于做了两次 softmax，不报错但训练变差。
> - 交叉熵也不对称：$H(P,Q)\neq H(Q,P)$。$P$ 是标签（真实分布），$Q$ 是模型预测，顺序不能反。
> - 二分类常用的 BCE 损失 $-[y\log q+(1-y)\log(1-q)]$ 就是两个类别时的交叉熵。

> [!TIP]
> **在大模型里**：语言模型的训练损失就是每个位置上「真实下一个 token」的 $-\log Q$ 求平均，也就是交叉熵。一个词表 5 万的模型，刚初始化时预测接近均匀分布，损失约 $\ln 50000\approx10.82$；训练日志里的 loss 从 10 左右往下降，就是这个原因。

🧪 **读代码题**：3 分类模型对正确答案完全没把握（三个类别概率都是 1/3），损失和困惑度是多少？

```python
q = np.full(3, 1 / 3)
loss = -np.log(q[0])
print(round(loss, 4), round(np.exp(loss), 4))
```

<details><summary>💡 看答案</summary>

```text
1.0986 3.0
```

损失 $\ln3\approx1.0986$，困惑度 3：相当于在 3 个候选里随机猜。困惑度越接近 1，模型越确定（且猜对）。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch05"></a>

## 🤝 5. 互信息与常用等式

> [!NOTE]
> **读法**：互信息 $I(X,Y)$ 是一个随机变量中包含的**关于另一个随机变量的信息量**：知道 $X$ 后，$Y$ 的不确定性减少了多少。它是联合分布 $P(x,y)$ 和「假设独立」的分布 $P(x)P(y)$ 之间的 KL 散度。

| 内容 | 公式 |
| --- | --- |
| 互信息 | $I(X,Y)=\sum_{x\in X}\sum_{y\in Y}P(x,y)\log\dfrac{P(x,y)}{P(x)P(y)}$ |
| 用熵表示（课件称为互信息的定义） | $I(X,Y)=H(X)+H(Y)-H(X,Y)$ |
| 条件熵与联合熵 | $H(Y\mid X)=H(X,Y)-H(X)$ |
| 条件熵与互信息 | $H(Y\mid X)=H(Y)-I(X,Y)$ |
| 性质 | $I(X,Y)=I(Y,X)\ge0$；$X$、$Y$ 独立时 $I=0$ |

把 $H(X)$、$H(Y)$ 画成两个相交的圆：两圆合起来是 $H(X,Y)$，重叠部分是 $I(X,Y)$，$Y$ 的圆去掉重叠部分是 $H(Y\mid X)$。上面的等式都能从这张图读出来。

```python
# 沿用第 2 章的天气-带伞表
Pxy = np.array([[0.4, 0.1], [0.1, 0.4]])
Px, Py = Pxy.sum(axis=1), Pxy.sum(axis=0)
print(round(H(Px) + H(Py) - H(Pxy), 4))                          # → 0.2781（用熵算）
print(round(np.sum(Pxy * np.log2(Pxy / np.outer(Px, Py))), 4))   # → 0.2781（用定义算）
print(round(H(Py) - (H(Pxy) - H(Px)), 4))                        # → 0.2781（H(Y) - H(Y|X)）
```

> [!WARNING]
> - 相关系数为 0 不代表互信息为 0：相关系数只看线性关系，互信息能发现任何依赖关系（比如 $y=x^2$）。$I(X,Y)=0$ 才说明独立。
> - 课件第 50 页把 $I(X,Y)=H(X)+H(Y)-H(X,Y)$ 叫作「互信息的定义」，它其实是由上面的求和定义推出的等式，两者等价。
> - `np.outer(Px, Py)` 是两两相乘得到「假设独立时」的联合分布表，别写成 `Px * Py`（那是逐元素相乘，得到一维数组）。

🧪 **读代码题**：$Y$ 完全由 $X$ 决定（晴天一定不带伞，雨天一定带伞），互信息是多少？

```python
Pdet = np.array([[0.5, 0.0], [0.0, 0.5]])
Px, Py = Pdet.sum(axis=1), Pdet.sum(axis=0)
print(H(Pdet), H(Px) + H(Py) - H(Pdet), H(Pdet) - H(Px))
```

<details><summary>💡 看答案</summary>

```text
1.0 1.0 0.0
```

联合熵 1 bit（只有两种情况）；互信息 1 bit = $H(Y)$，知道 $X$ 就完全知道 $Y$；条件熵 $H(Y\mid X)=0$，没有剩余的不确定性。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch06"></a>

## 🗺️ 6. 总结：所有概念放在一起对比

> [!NOTE]
> **读法**：信息论的概念分成两组。一组描述**一对随机变量 $X$、$Y$** 之间的不确定性（熵、联合熵、条件熵、互信息），用一张韦恩图就能全部画出来；另一组比较**同一个变量的两个分布 $P$、$Q$**（交叉熵、KL 散度），训练模型时用的是这一组。

![左图：两个相交的圆，左圆是 H(X)=1，右圆是 H(Y)=1，重叠部分是互信息 I(X;Y)=0.28，左右两侧不重叠的部分分别是条件熵 H(X|Y) 和 H(Y|X)，都是 0.72，两圆合起来是联合熵 1.72；右图：交叉熵 1.204 等于熵 0.693 加 KL 散度 0.511](assets/info-summary.png)

<sub>图：左边是[第 2 章](#ch02)的天气-带伞例子，右边是[第 3、4 章](#ch03)的两个硬币分布。生成代码见 [code/make_figures.py](code/make_figures.py)。</sub>

**怎么读左边的韦恩图**：每个圆的面积代表一个变量的不确定性（熵）。

- 左圆 = $H(X)$，右圆 = $H(Y)$，两圆合起来 = 联合熵 $H(X,Y)$。
- 重叠部分 = 互信息 $I(X;Y)$：两个变量**共有**的信息，知道一个就能消除另一个的这部分不确定性。
- 右圆去掉重叠部分 = 条件熵 $H(Y\mid X)$：知道 $X$ 之后，$Y$ **还剩**的不确定性。
- 所有常用等式都能从图上直接读出来：$H(X,Y)=H(X)+H(Y\mid X)$；$I=H(X)+H(Y)-H(X,Y)$；$H(Y\mid X)=H(Y)-I$。
- 独立时两圆不重叠，$I=0$；$Y$ 完全由 $X$ 决定时，右圆整个落在左圆里面，$H(Y\mid X)=0$。

**怎么读右边的条形图**：真实分布是 $P$，模型用 $Q$ 去近似。交叉熵 = $P$ 本身的熵（无论如何都去不掉的不确定性）+ KL 散度（因为 $Q$ 不准而多出来的部分）。训练时 $P$ 固定，降交叉熵就是在降 KL。

### 对比表

| 概念 | 公式 | 一句话含义 | 对谁算 | 对称吗 | 取值 | 在机器学习里 |
| --- | --- | --- | --- | :-: | --- | --- |
| 熵 $H(X)$ | $-\sum P(x)\log P(x)$ | 一个变量有多难猜 | 1 个变量 | — | $[0,\log n]$ | 衡量预测分布的确定程度 |
| 联合熵 $H(X,Y)$ | $-\sum P(x,y)\log P(x,y)$ | 把两个变量当整体有多难猜 | 2 个变量 | ✅ | $\ge\max(H(X),H(Y))$ | 推导其他量用 |
| 条件熵 $H(Y\mid X)$ | $-\sum P(x,y)\log P(y\mid x)$ | 知道 $X$ 后 $Y$ 还剩多难猜 | 2 个变量 | ❌ | $[0,H(Y)]$ | 决策树的「信息增益」= $H(Y)-H(Y\mid X)$ |
| 互信息 $I(X;Y)$ | $\sum P(x,y)\log\dfrac{P(x,y)}{P(x)P(y)}$ | 两个变量共有多少信息 | 2 个变量 | ✅ | $\ge0$，独立时 $=0$ | 特征选择；比相关系数更通用的依赖度量 |
| 交叉熵 $H(P,Q)$ | $-\sum P(x)\log Q(x)$ | 用 $Q$ 去猜 $P$ 平均要付出多少 | 2 个分布 | ❌ | $\ge H(P)$ | **分类和语言模型的损失函数** |
| KL 散度 $D(P\Vert Q)$ | $\sum P(x)\log\dfrac{P(x)}{Q(x)}$ | $Q$ 比 $P$ 差多少（信息损耗） | 2 个分布 | ❌ | $\ge0$，$P=Q$ 时 $=0$ | RLHF 的 KL 约束、知识蒸馏、VAE |

### 关系一览

$$
\begin{aligned}
H(X,Y) &= H(X)+H(Y\mid X) = H(Y)+H(X\mid Y) && \text{（链式法则）}\\
I(X;Y) &= H(X)+H(Y)-H(X,Y) = H(Y)-H(Y\mid X) && \text{（互信息）}\\
I(X;Y) &= D\big(P(x,y)\,\Vert\,P(x)P(y)\big) && \text{（互信息是一种 KL 散度）}\\
H(P,Q) &= H(P)+D(P\Vert Q) && \text{（交叉熵 = 熵 + KL）}
\end{aligned}
$$

```python
# 第 2 章的天气-带伞表：把韦恩图上的数字都算出来
Pxy = np.array([[0.4, 0.1], [0.1, 0.4]])
Px, Py = Pxy.sum(axis=1), Pxy.sum(axis=0)
Hx, Hy, Hxy = H(Px), H(Py), H(Pxy)
print(Hx, Hy, round(Hxy, 4))                                 # → 1.0 1.0 1.7219
print(round(Hxy - Hx, 4), round(Hxy - Hy, 4))                # → 0.7219 0.7219（两个条件熵）
print(round(Hx + Hy - Hxy, 4))                               # → 0.2781（互信息）
print(round(stats.entropy(Pxy.ravel(), np.outer(Px, Py).ravel(), base=2), 4))   # → 0.2781（互信息 = KL）

# 第 3、4 章的两个分布：交叉熵 = 熵 + KL（单位 nat）
P = np.array([0.5, 0.5]); Q = np.array([0.9, 0.1])
print(round(stats.entropy(P), 4), round(stats.entropy(P, Q), 4), round(-np.sum(P * np.log(Q)), 4))   # → 0.6931 0.5108 1.204
```

> [!WARNING]
> - 两组概念的「两个东西」不一样：$H(X,Y)$、$I(X;Y)$ 里是**两个随机变量**；$H(P,Q)$、$D(P\Vert Q)$ 里是**同一个变量的两个分布**。联合熵 $H(X,Y)$ 和交叉熵 $H(P,Q)$ 记号很像，意思完全不同。
> - 只有熵、联合熵、互信息是对称的；条件熵、交叉熵、KL 散度交换顺序后结果不同。
> - 比较大小时单位要统一：bit（$\log_2$）和 nat（$\ln$）差一个系数 $\ln2\approx0.693$。

<p align="right"><a href="#toc">⬆ 回到目录</a></p>
