# 微积分与最优化 复习笔记

[02 · 数学基础](README.md) ｜ [线性代数](01-linear-algebra.md) ｜ [概率与统计](02-probability.md) ｜ [信息论](03-information-theory.md) ｜ **微积分与最优化**

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：公式速查 → 用 NumPy 算一遍 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错（含课件勘误），**Tip** 是在大模型里的用处
> - 代码里 `# →` 后面是输出，示例适用 NumPy 2.x
> - 对应课件「LLM 中的数学速通」第四部分（第 52–55 页）

<a id="toc"></a>

| # | 章节 | 复习时先回答 |
| :-: | --- | --- |
| 1 | [🎯 最优化问题](#ch01) | 「机器学习 = 模型 + 策略 + 算法」里，损失函数属于哪一项？ |
| 2 | [🥣 凸函数](#ch02) | 为什么证明了损失函数是凸函数，就只需要找局部最优点？ |
| 3 | [⛰️ 梯度下降](#ch03) | 最小化 $(x-3)^2$，学习率取 1.1 会怎样？ |
| 4 | [🎲 随机梯度下降 SGD](#ch04) | 1000 条数据、batch size 32，训练 1 个 epoch 更新多少次参数？ |

本篇所有代码都先执行：

```python
# 准备
import numpy as np
np.set_printoptions(precision=4, suppress=True)
```

---

<a id="ch01"></a>

## 🎯 1. 最优化问题

> [!NOTE]
> **读法**：在满足约束的前提下，找一个 $\mathbf{x}$ 让目标函数 $f(\mathbf{x})$ 最小。机器学习里，$\mathbf{x}$ 是模型参数，$f$ 是损失函数。

$$
\begin{aligned}
\min_{\mathbf{x}}\quad & f(\mathbf{x}) && \text{目标函数}\\
\text{s.t.}\quad & h_i(\mathbf{x})=0 && \text{等式约束}\\
& g_j(\mathbf{x})\le0 && \text{不等式约束}
\end{aligned}
$$

| 概念 | 说明 |
| --- | --- |
| $\mathbf{x}$ | $n$ 维向量，决策变量或问题的解 |
| s.t. | subject to，「受限于」 |
| 求最大值 | $\max f(\mathbf{x})$ 等价于 $\min -f(\mathbf{x})$，所以只讨论最小化 |
| 无约束问题 | 没有 $h_i$、$g_j$；深度学习训练基本都是无约束问题，梯度下降（[第 3 章](#ch03)）就是解无约束问题的方法 |
| 机器学习三要素（李航《统计学习方法》） | **模型**（假设空间，如线性模型）+ **策略**（用什么标准选模型，即损失函数、风险最小化）+ **算法**（怎么求解这个最优化问题，如梯度下降） |

把前面学的串起来：**最大似然估计**（[概率第 6 章](02-probability.md#ch06)）给出「策略」——最小化负对数似然，也就是**交叉熵**（[信息论第 4 章](03-information-theory.md#ch04)）；本篇讲「算法」——怎么把这个损失降下来。

```python
# 最大化 g(x) = -(x-1)² + 5，等价于最小化 f(x) = -g(x)
x = np.linspace(-3, 5, 801)
g = -(x - 1) ** 2 + 5
print(x[np.argmax(g)], g.max())                # → 1.0 5.0
print(x[np.argmin(-g)], (-g).min())            # → 1.0 -5.0（同一个 x，目标值差一个负号）
```

> [!WARNING]
> - 「目标函数」和课件里的「目标约束」说的是 $f(\mathbf{x})$；只有 $h_i$、$g_j$ 才是约束条件。
> - 带约束的问题常用拉格朗日乘子法转换成无约束问题（SVM 就是这样推导的）；L2 正则也可以看成「限制 $\lVert\mathbf{w}\rVert_2$ 不能太大」这个约束的拉格朗日形式。

🧪 **读代码题**：网格搜索最小化 $f(x)=x^2-4x$，打印什么？

```python
x = np.linspace(-5, 5, 101)
f = x ** 2 - 4 * x
print(round(x[np.argmin(f)], 2), round(f.min(), 2))
```

<details><summary>💡 看答案</summary>

```text
2.0 -4.0
```

$f(x)=(x-2)^2-4$，在 $x=2$ 取最小值 $-4$。网格搜索只适合一两个参数；大模型有几十亿个参数，只能用梯度下降这类迭代方法。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch02"></a>

## 🥣 2. 凸函数

> [!NOTE]
> **读法**：凸函数像一只碗：碗里任意两点连一条线（弦），线段总在碗壁的**上方**。碗只有一个底，所以**局部最优点就是全局最优点**。

| 内容 | 写法 |
| --- | --- |
| 定义 | 对任意 $x_1,x_2$ 和 $t\in[0,1]$：$f(tx_1+(1-t)x_2)\le tf(x_1)+(1-t)f(x_2)$ |
| 几何含义（课件） | 任意两点之间的函数图像，位于弦 $x_1x_2$ 的下方，或者在任一点切线的上方 |
| 判断（一元） | 二阶导数 $f''(x)\ge0$ |
| 判断（多元） | Hessian 矩阵（二阶偏导组成的矩阵）半正定 |
| 例子 | $x^2$、$\lvert x\rvert$、$e^x$、$-\log x$；线性回归的 MSE、逻辑回归的交叉熵（对参数而言） |
| 不是凸函数 | $\sin x$、$x^3$；**神经网络的损失函数** |

课件的结论：凸函数的局部最优点就是全局最优点，所以机器学习中一旦证明损失函数是凸函数，只要求它的局部最优点即可。

```python
rng = np.random.default_rng(0)

def is_convex_sample(f, n=10000):
    """随机取 n 组 x1、x2、t，检查定义里的不等式是否都成立"""
    x1, x2 = rng.uniform(-5, 5, (2, n))
    t = rng.random(n)
    return bool(np.all(f(t * x1 + (1 - t) * x2) <= t * f(x1) + (1 - t) * f(x2) + 1e-12))

print(is_convex_sample(lambda x: x ** 2), is_convex_sample(np.abs), is_convex_sample(np.exp))   # → True True True
print(is_convex_sample(np.sin), is_convex_sample(lambda x: x ** 3))                            # → False False
```

> [!WARNING]
> - 中文教材对「凸」「凹」的叫法不统一：有的高数教材把 $x^2$ 这种碗形叫「凹函数」。机器学习和优化里一律按英文 convex：**碗口朝上（$f''\ge0$）是凸函数**。
> - 课件图上那句「割线始终位于两点间函数曲线的上方」是不严谨的直观说法，严格定义看上表的不等式。
> - 抽样检查只能**否定**凸性（找到一个反例就不是），不能证明凸性；证明要用定义或二阶导数。
> - 神经网络的损失不是凸函数，梯度下降只能找到局部最优或鞍点附近。好在大模型的高维损失面里，大多数局部最优已经足够好。

🧪 **读代码题**：$f(x)=x^4-3x^2$ 是凸函数吗？二阶导数在 $x=0$ 处是多少？

```python
f2 = lambda x: 12 * x ** 2 - 6        # f''(x)
print(f2(0), f2(1))
print(is_convex_sample(lambda x: x ** 4 - 3 * x ** 2))
```

<details><summary>💡 看答案</summary>

```text
-6 6
False
```

$f''(0)=-6<0$，在 0 附近曲线是「碗口朝下」的，所以不是凸函数。它有两个局部最小值（$x=\pm\sqrt{1.5}$），从不同起点做梯度下降会落到不同的谷底。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch03"></a>

## ⛰️ 3. 梯度下降

> [!NOTE]
> **读法**：梯度 $\nabla f(\mathbf{x})$ 指向函数**上升最快**的方向。想让 $f$ 变小，就沿**负梯度**方向走一小步，走多大由学习率 $\eta$ 决定。一步一步重复，直到走到谷底附近。

| 内容 | 写法 |
| --- | --- |
| 目标 | $\min f(\mathbf{x})$，求解目标函数的最小值 |
| 梯度 | $\nabla f=\left[\dfrac{\partial f}{\partial x_1},\dots,\dfrac{\partial f}{\partial x_n}\right]^T$，每个参数的偏导数排成的向量 |
| 更新公式 | $\mathbf{x}_{k+1}=\mathbf{x}_k-\eta\,\nabla f(\mathbf{x}_k)$ |
| 学习率 $\eta$ | 太小收敛慢；太大来回震荡甚至发散 |
| 停止条件 | 梯度很小、损失不再下降、或达到最大迭代次数 |
| 数值梯度 | $f'(x)\approx\dfrac{f(x+h)-f(x-h)}{2h}$，用来检查手推的梯度对不对 |

课件说梯度法是求解**无约束多元函数极值**最早的数值方法，很多机器学习的常用算法都是以它为框架改进的（SGD、Momentum、Adam 等）。

```python
# 最小化 f(x) = (x-3)²，导数 f'(x) = 2(x-3)，从 x=0 出发
def gd(lr, x=0.0, steps=5):
    xs = [x]
    for _ in range(steps):
        x = x - lr * 2 * (x - 3)
        xs.append(round(x, 4))
    return xs

for lr in [0.1, 0.5, 1.0, 1.1]:
    print(lr, gd(lr))
# → 0.1 [0.0, 0.6, 1.08, 1.464, 1.7712, 2.017]（稳步靠近 3）
# → 0.5 [0.0, 3.0, 3.0, 3.0, 3.0, 3.0]（一步到位）
# → 1.0 [0.0, 6.0, 0.0, 6.0, 0.0, 6.0]（在 0 和 6 之间来回跳）
# → 1.1 [0.0, 6.6, -1.32, 8.184, -3.2208, 10.465]（越跳越远，发散）
print(gd(0.1, steps=50)[-1], gd(0.01, steps=50)[-1])   # → 3.0 1.9075（学习率太小，50 步还没到）

f = lambda x: (x - 3) ** 2                             # 数值梯度检查
h = 1e-5
print(round((f(1 + h) - f(1 - h)) / (2 * h), 6), 2 * (1 - 3))   # → -4.0 -4
```

![学习率对梯度下降的影响：在 f(x)=(x-3)² 上从 x=0 出发，η=0.1 稳步靠近最低点，η=0.5 一步到位，η=1.0 在两侧来回震荡，η=1.1 越跳越远](assets/opt-gd-lr.png)

<sub>图：同一个函数、同一个起点，只改学习率。生成代码见 [code/make_figures.py](code/make_figures.py)。</sub>

> [!WARNING]
> - 更新公式是**减**梯度。课件文字「沿梯度方向迭代求解误差的收敛速度最快」说得不准确：沿**负梯度**方向，函数值在**当前点附近**下降最快；这不代表整体收敛最快（狭长的谷里梯度下降会走「之」字形）。
> - 学习率没有通用的最佳值。上面的例子里 $\eta>1$ 就发散，而这个界限取决于函数的弯曲程度（二阶导数）。训练时 loss 变成 `nan` 或突然暴涨，先怀疑学习率太大。
> - 梯度下降只保证走到梯度为 0 的地方：可能是全局最小、局部最小，也可能是鞍点。凸函数才保证是全局最小。

> [!TIP]
> **在大模型里**：PyTorch 的 `loss.backward()` 用自动求导算出每个参数的梯度，`optimizer.step()` 执行更新公式，`optimizer.zero_grad()` 清掉上一步的梯度。大模型常用的优化器是 AdamW，学习率用 warmup（先从很小升上去）+ cosine 衰减。

🧪 **读代码题**：最小化 $f(x)=x^2$，从 $x=1$ 出发，$\eta=0.25$，每步之后 $x$ 是多少？

```python
x = 1.0
for _ in range(4):
    x = x - 0.25 * 2 * x
    print(x)
```

<details><summary>💡 看答案</summary>

```text
0.5
0.25
0.125
0.0625
```

每一步 $x\leftarrow x-0.5x=0.5x$，每次减半，越来越接近 0 但不会等于 0。实际训练靠「损失不再明显下降」或固定步数来停止。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch04"></a>

## 🎲 4. 随机梯度下降 SGD

> [!NOTE]
> **读法**：损失是所有样本损失的平均，严格的梯度要把整个训练集过一遍。**SGD 每次只随机取一部分样本估计梯度**：方向有噪声，但一步的计算量小得多，总体反而更快。

| 方法 | 每次更新用多少样本 | 特点 |
| --- | --- | --- |
| 批量梯度下降（BGD） | 全部 $N$ 条 | 方向准、路径平滑；数据多时每步都很慢，也放不进显存 |
| 随机梯度下降（SGD，严格意义） | 1 条 | 每步最快，路径抖动很大 |
| 小批量梯度下降（mini-batch SGD） | $B$ 条（如 32、256） | 折中；现在说的 SGD 一般指这个，GPU 并行算一个 batch 很高效 |

| 术语 | 含义 |
| --- | --- |
| batch size | 每次更新用的样本数 $B$ |
| iteration / step | 一次参数更新 |
| epoch | 把整个训练集完整过一遍；一个 epoch 有 $\lceil N/B\rceil$ 个 step |

课件的总结：SGD 损失一小部分精确度、增加一定数量的迭代次数，换取了总体优化效率的提升。

![三种梯度下降在线性回归 y=2x+1 上的参数路径：批量梯度下降平滑地走向最优点，小批量路径略有抖动，每次只用 1 条数据的随机梯度下降路径大幅跳动，最后在最优点附近徘徊](assets/opt-gd-vs-sgd.png)

<sub>图：等高线是损失 MSE，★ 是最优点 $(w,b)=(2,1)$，三者都走 60 步、学习率相同。生成代码见 [code/make_figures.py](code/make_figures.py)。</sub>

```python
# 线性回归 y = 2x + 1 + 噪声，1000 条数据，用 MSE 损失
rng = np.random.default_rng(0)
N = 1000
X = rng.uniform(-1, 1, N)
y = 2 * X + 1 + rng.normal(0, 0.1, N)

def grad(w, b, xb, yb):
    err = w * xb + b - yb                      # MSE = mean(err²) 对 w、b 求偏导
    return 2 * np.mean(err * xb), 2 * np.mean(err)

def train(batch_size, epochs, lr=0.1, seed=0):
    r = np.random.default_rng(seed)
    w = b = 0.0
    steps = 0
    for _ in range(epochs):
        idx = r.permutation(N)                 # 每个 epoch 打乱一次顺序
        for s in range(0, N, batch_size):
            j = idx[s:s + batch_size]
            gw, gb = grad(w, b, X[j], y[j])
            w -= lr * gw
            b -= lr * gb
            steps += 1
    loss = np.mean((w * X + b - y) ** 2)
    return round(float(w), 3), round(float(b), 3), steps, round(float(loss), 5)

print(train(N, 5))                             # → (0.589, 0.71, 5, 0.76741)（批量：5 个 epoch 只更新 5 次）
print(train(32, 5))                            # → (1.996, 0.993, 160, 0.01055)（小批量：同样 5 个 epoch，更新 160 次）
print(train(1, 5, lr=0.01))                    # → (1.99, 1.004, 5000, 0.01056)（每次 1 条：要调小学习率）
print(train(N, 100))                           # → (1.997, 0.999, 100, 0.01052)（批量要 100 个 epoch 才追上）
```

同样把数据看 5 遍（5 个 epoch），批量梯度下降只走了 5 步，离答案还很远；小批量走了 160 步，已经到了最优点附近。这就是 SGD「用精度换效率」。

> [!WARNING]
> - 每个 epoch 要**打乱**数据顺序（PyTorch 里 `DataLoader(shuffle=True)`），否则每个 batch 的组成固定，或者按类别排好序的数据会让梯度一会儿偏向一类、一会儿偏向另一类。
> - batch size 和学习率要一起调：batch 越小梯度噪声越大，一般要配更小的学习率（上面每次 1 条时把学习率从 0.1 降到 0.01）。
> - SGD 到最优点附近后会一直抖动，不会停在最优点上，所以训练后期要降低学习率（学习率衰减）。
> - 最后一个 batch 可能不满：1000 条、batch 32，最后一个 batch 只有 8 条。

> [!TIP]
> **在大模型里**：显存放不下想要的 batch 时，用**梯度累积**：连续算几个小 batch 的梯度加起来，再更新一次参数，效果近似一个大 batch。多卡训练时每张卡算一部分 batch，再把梯度平均，也是同一个思路。

🧪 **读代码题**：1000 条数据，batch size 32，训练 3 个 epoch，一共更新多少次参数？如果再开 4 步梯度累积呢？

```python
import math
steps_per_epoch = math.ceil(1000 / 32)
print(steps_per_epoch, steps_per_epoch * 3, steps_per_epoch * 3 // 4)
```

<details><summary>💡 看答案</summary>

```text
32 96 24
```

每个 epoch 有 $\lceil1000/32\rceil=32$ 个 batch（最后一个只有 8 条），3 个 epoch 更新 96 次。梯度累积 4 步时，每 4 个 batch 才更新一次，实际只更新 24 次，等效 batch size 是 128。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>
