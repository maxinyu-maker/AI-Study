# 04 · 机器学习与深度学习基础 复习笔记

[01 · AI 基础](../README.md) ｜ 前置：[02 · 数学基础](../02-math/README.md)

一条主线：**机器学习就是找一个函数**。先定好数据、模型、损失、优化算法、评价指标这五样东西，再在训练集上把损失降下来，最后在测试集上评价。线性回归是最简单的「函数」；神经网络把很多「线性变换 + 激活函数」叠起来，就是深度学习；分类任务的输出接 softmax，用交叉熵当损失；参数靠反向传播求梯度、梯度下降更新。

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：要点速查 → 用 NumPy 算一遍 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错（含课件勘误），**Tip** 是在大模型里的用处
> - 代码都实际运行过，`# →` 后面就是输出；版本：NumPy 2.0
> - 整理自课程课件「机器学习&深度学习基础」（12 页）；课件里发现的问题统一记在[课件勘误](#errata)

<a id="toc"></a>

| # | 章节 | 复习时先回答 | 课件页码 |
| :-: | --- | --- | :-: |
| 1 | [🎯 机器学习：找函数](#ch01) | 预测明天 PM2.5 是回归还是分类？判断垃圾邮件呢？ | 2 |
| 2 | [🧩 五个要素与训练流程](#ch02) | 验证集和测试集各干什么？为什么不能用测试集调参？ | 3–4 |
| 3 | [📈 线性回归](#ch03) | 残差、损失函数、MSE 三者是什么关系？ | 5 |
| 4 | [🧠 神经网络与神经元](#ch04) | 一个神经元做了哪两步运算？ | 6–7 |
| 5 | [⚡ 激活函数](#ch05) | 去掉所有激活函数，100 层的网络等价于什么？ | 8 |
| 6 | [🎲 softmax 与交叉熵](#ch06) | 输入 $(3,1,-3)$，softmax 输出约多少？真实类别是第 1 类时交叉熵是多少？ | 9–10 |
| 7 | [🔗 反向传播与链式法则](#ch07) | $\partial L/\partial w_1$ 由哪几个局部偏导相乘得到？ | 11 |
| 8 | [⛰️ 梯度下降的三个难点](#ch08) | 平坦区域、鞍点、局部极小值，哪两个梯度严格为 0？ | 12 |

本篇所有代码都先执行：

```python
# 准备
import numpy as np
np.set_printoptions(precision=4, suppress=True)
```

---

<a id="ch01"></a>

## 🎯 1. 机器学习：找函数

> [!NOTE]
> **读法**：机器学习的核心是让机器具备「找一个函数」的能力：输入 $X$ → 函数 $F(x)$ → 输出 $Y$。语音识别（声音信号 → 文字）、目标检测（图片 → 位置），本质都是在找一个复杂的映射函数。

按**输出是什么**分两类任务：

| | 回归 Regression | 分类 Classification |
| --- | --- | --- |
| 输出 | 一个**数值 / 标量** | 从**预设选项**中做出的选择 |
| 课件案例 | PM2.5 预测 | 垃圾邮件识别 |
| 输入 | 历史 PM2.5、温度、臭氧浓度等 | 新接收的邮件内容 |
| 输出 | 明天中午的 PM2.5 数值 | 垃圾邮件（Yes）或正常邮件（No） |
| 常用损失 | 均方误差 MSE（[第 3 章](#ch03)） | 交叉熵（[第 6 章](#ch06)） |
| 输出层 | 直接输出一个数 | 接 softmax 输出每类的概率（[第 6 章](#ch06)） |

> [!WARNING]
> **易错**：区分回归和分类看**输出**，不看输入，也不看模型。比如「预测房价」是回归，「预测房价属于高/中/低哪档」就变成了分类。

> [!TIP]
> **在大模型里**：语言模型「预测下一个 token」是一个**分类**任务——类别数等于词表大小（几万到十几万），每一步都在词表里选一个。

🧪 **读代码题**：下面三个任务，哪个是回归？

```python
tasks = {
    "A": "根据照片判断是猫、鸟还是大象",
    "B": "根据用户历史行为预测下个月消费金额",
    "C": "判断一段评论是正面还是负面",
}
```

<details><summary>💡 看答案</summary>

只有 **B** 是回归（输出是一个金额数值）；A 是三分类，C 是二分类。

</details>

[↑ 回目录](#toc)

---

<a id="ch02"></a>

## 🧩 2. 五个要素与训练流程

### 五个要素（课件第 3 页）

| 要素 | 内容 | 一句话 |
| --- | --- | --- |
| **数据** | 训练集、验证集、测试集 | 用来学、用来调、用来考 |
| **模型** | 线性模型、非线性模型 | 假设函数长什么样，$f(\mathbf{x};\theta)$ |
| **学习准则** | 经验风险最小化、结构风险最小化 | 什么样的参数算「好」，即损失函数 |
| **优化算法** | 梯度下降法 | 怎么找到这组好参数 |
| **评价指标** | 准确率、错误率、精确率、召回率 | 最后怎么给模型打分 |

中间三项（模型、学习准则、优化算法）就是常说的**机器学习三要素**，对应[最优化笔记第 1 章](../02-math/04-optimization.md#ch01)里的「模型 + 策略 + 算法」。课件思维导图里还挂了三个相关知识点：

| 知识点 | 内容 |
| --- | --- |
| 学习类型 | **监督学习**（有标签，如分类、回归）、**无监督学习**（无标签，如聚类、降维）、**强化学习**（与环境交互，靠奖励学习） |
| 偏差-方差分解 | 泛化误差 = 偏差² + 方差 + 噪声。偏差大 → 欠拟合（模型太简单），方差大 → 过拟合（模型太复杂、过度记住训练集） |
| 线性回归 | 参数估计方法：最小二乘法、最大似然估计（[第 3 章](#ch03)） |

**两种学习准则**：

$$
\text{经验风险}\;R_{\text{emp}}(\theta)=\frac{1}{N}\sum_{i=1}^{N}L\big(y^{(i)},f(\mathbf{x}^{(i)};\theta)\big)
\qquad
\text{结构风险}\;R_{\text{struct}}(\theta)=R_{\text{emp}}(\theta)+\lambda\lVert\theta\rVert^2
$$

结构风险 = 经验风险 + 正则项。只最小化经验风险容易过拟合，加正则项（如 L2）惩罚过大的参数，用 $\lambda$ 控制力度。

### 训练流程（课件第 4 页）

```text
数据集 D
  ├─ 训练集 + 验证集 ─→ 训练器（模型 f(x;θ) + 损失函数 L + 优化算法 A）
  │                         │
  │                         ▼ 学到的模型 f(x;θ*)
  └─ 测试集 ─────────→ 评价器（评价指标 M）─→ 最终得分
```

| 阶段 | 输入 | 输出 |
| --- | --- | --- |
| 模型训练 | 训练集 + 验证集、模型 $f(\mathbf{x};\theta)$、损失函数 $\mathcal{L}$、优化算法 $\mathcal{A}$ | 训练好的参数 $\theta^*$ |
| 模型评价 | 测试集、学到的 $f(\mathbf{x};\theta^*)$、评价指标 $\mathcal{M}$ | 模型最终得分 |

### 评价指标

以「正类 = 1」的二分类为例，先数出混淆矩阵的四个格子：

| | 预测为正 | 预测为负 |
| --- | :-: | :-: |
| **真实为正** | TP | FN |
| **真实为负** | FP | TN |

| 指标 | 公式 | 回答的问题 |
| --- | --- | --- |
| 准确率 Accuracy | $\frac{TP+TN}{TP+TN+FP+FN}$ | 整体猜对了多少 |
| 错误率 | $1-\text{Accuracy}$ | 整体猜错了多少 |
| 精确率 Precision | $\frac{TP}{TP+FP}$ | 预测为正的里面，真的是正的占多少（查得准不准） |
| 召回率 Recall | $\frac{TP}{TP+FN}$ | 真正的正例里，找出来多少（查得全不全） |

```python
y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
y_pred = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
TP = np.sum((y_pred == 1) & (y_true == 1))
FP = np.sum((y_pred == 1) & (y_true == 0))
FN = np.sum((y_pred == 0) & (y_true == 1))
TN = np.sum((y_pred == 0) & (y_true == 0))
print(TP, FP, FN, TN)                          # → 3 2 1 4

acc = (TP + TN) / len(y_true)
print(acc, round(1 - acc, 2))                  # → 0.7 0.3
print(TP / (TP + FP), TP / (TP + FN))          # → 0.6 0.75   精确率、召回率

# 按 8:1:1 随机划分训练 / 验证 / 测试集
idx = np.random.default_rng(0).permutation(1000)
train, dev, test = idx[:800], idx[800:900], idx[900:]
print(len(train), len(dev), len(test))         # → 800 100 100
```

> [!WARNING]
> **易错**
> - **验证集用来调超参数**（学习率、层数、何时停止训练），**测试集只在最后用一次**。拿测试集调参，等于考前看了答案，测出来的分数会偏高。
> - **类别不平衡时别只看准确率**：100 封邮件里只有 5 封垃圾邮件，一个「全部判为正常」的模型准确率也有 95%，但召回率是 0（见下面读代码题）。
> - 精确率和召回率通常此消彼长：阈值调高，精确率升、召回率降。

> [!TIP]
> **在大模型里**：预训练的损失就是在海量文本上的经验风险；AdamW 里的 weight decay 就是结构风险里的 L2 正则项。

🧪 **读代码题**：100 个样本里 5 个正例，模型全部预测为负，准确率和召回率各是多少？

```python
y_true = np.array([1] * 5 + [0] * 95)
y_pred = np.zeros(100, dtype=int)
print((y_pred == y_true).mean(),
      np.sum((y_pred == 1) & (y_true == 1)) / np.sum(y_true == 1))
```

<details><summary>💡 看答案</summary>

```text
0.95 0.0
```

准确率 95% 看着很高，但一个正例都没找出来。

</details>

[↑ 回目录](#toc)

---

<a id="ch03"></a>

## 📈 3. 线性回归

> [!NOTE]
> **读法**：用一条直线去拟合散点。每个点到直线的竖直距离是**残差**，把所有残差平方后求平均就是 **MSE**，训练就是找让 MSE 最小的 $\theta_0,\theta_1$。

| 名称 | 公式 | 说明 |
| --- | --- | --- |
| 预测函数（hypothesis） | $h_\theta(x)=\theta_0+\theta_1x$ | $\theta_0$ 截距，$\theta_1$ 斜率；多元时 $h_\theta(\mathbf{x})=\theta^T\mathbf{x}$ |
| 残差 | $h_\theta(x^{(i)})-y^{(i)}$ | 第 $i$ 个样本的预测误差，可正可负 |
| 单样本损失（平方误差） | $L^{(i)}=\frac{1}{2}\big(h_\theta(x^{(i)})-y^{(i)}\big)^2$ | 系数 $\frac12$ 只是为了求导后消掉 2 |
| 代价函数（MSE） | $J(\theta)=\frac{1}{N}\sum_{i=1}^{N}\big(h_\theta(x^{(i)})-y^{(i)}\big)^2$ | 所有样本损失的平均，即经验风险 |
| 解法 1：最小二乘（闭式解） | $\theta^*=(X^TX)^{-1}X^Ty$ | 一步算出；见[线性代数第 4 章](../02-math/01-linear-algebra.md#ch04) |
| 解法 2：梯度下降 | $\theta\leftarrow\theta-\eta\,\frac{1}{N}X^T(X\theta-y)$ | 迭代逼近；数据量大、模型复杂时只能用这种 |

误差服从正态分布时，**最大似然估计和最小二乘的结果相同**（[概率第 6 章](../02-math/02-probability.md#ch06)）。

```python
rng = np.random.default_rng(42)
x = rng.uniform(0, 10, 100)
y = 3 + 2 * x + rng.normal(0, 1, 100)          # 真实 θ0=3, θ1=2，加噪声
X = np.column_stack([np.ones_like(x), x])      # 第一列全 1，对应截距 θ0

# 解法 1：最小二乘
theta = np.linalg.lstsq(X, y, rcond=None)[0]
print(theta)                                   # → [2.9487 2.0077]

# 解法 2：梯度下降
theta_gd = np.zeros(2)
for step in range(5000):
    grad = X.T @ (X @ theta_gd - y) / len(y)
    theta_gd -= 0.01 * grad
print(theta_gd)                                # → [2.9487 2.0077]  两种方法结果一致

print(round(np.mean((X @ theta - y) ** 2), 4)) # → 0.9589  MSE ≈ 噪声方差 1
```

> [!WARNING]
> **易错**
> - 残差有正有负，直接求和会互相抵消，所以要**平方**（或取绝对值）再求和。课件第 5 页把残差 $h_\theta(x^{(i)})-y^{(i)}$ 直接标成了损失函数，见[勘误](#errata)。
> - 构造 `X` 时别忘了**加一列全 1**，否则拟合出来的直线被强制过原点。

🧪 **读代码题**：四个残差，平均值和 MSE 各是多少？

```python
r = np.array([1.0, -1.0, 2.0, -2.0])
print(r.mean(), (r ** 2).mean())
```

<details><summary>💡 看答案</summary>

```text
0.0 2.5
```

残差平均为 0，看起来「完美」，但 MSE 是 2.5——这就是不能直接用残差当损失的原因。

</details>

[↑ 回目录](#toc)

---

<a id="ch04"></a>

## 🧠 4. 神经网络与神经元

### 网络结构（课件第 6 页）

| 层 | 作用 | 课件例子 |
| --- | --- | --- |
| 输入层 | 接收模型输入（图片像素、文本向量等） | 一张巨嘴鸟图片 |
| 隐藏层 | 多层「线性变换 + 激活函数」，逐层提取特征 | 两层，每层 5 个神经元 |
| 输出层 | 给出结果；分类任务每个类别一个神经元 | 3 个神经元：Cat / Bird / Elephant |

**深度学习 = 隐藏层很多的神经网络**。每两层之间全部相连的叫全连接层（MLP）。

### 单个神经元（课件第 7 页）

$$
z=\sum_{i=1}^{I}w_ix_i+b=\mathbf{w}^T\mathbf{x}+b,
\qquad
a=\sigma(z)
$$

两步：**先加权求和**（加偏置 $b$）得到 $z$，**再过激活函数** $\sigma$ 得到输出 $a$。整个神经元就是函数 $f_{\mathbf{w},b}(\mathbf{x})$，$\mathbf{w}$ 和 $b$ 是要学的参数。课件用的激活函数是 Sigmoid：$\sigma(z)=\frac{1}{1+e^{-z}}$。

一层有多个神经元时，把每个神经元的 $\mathbf{w}$ 拼成矩阵 $W$，一层的计算就是 $\mathbf{a}=\sigma(\mathbf{x}W+\mathbf{b})$。

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 一个神经元
x = np.array([1.0, 2.0, 3.0])
w = np.array([0.5, -1.0, 0.25])
b = 0.5
z = w @ x + b
print(z, round(sigmoid(z), 4))                 # → -0.25 0.4378

# 课件第 6 页的网络：4 → 5 → 5 → 3，一次喂 32 个样本
rng = np.random.default_rng(42)
X = rng.normal(size=(32, 4))
W1, b1 = rng.normal(size=(4, 5)), np.zeros(5)
W2, b2 = rng.normal(size=(5, 5)), np.zeros(5)
W3, b3 = rng.normal(size=(5, 3)), np.zeros(3)
h1 = np.maximum(0, X @ W1 + b1)                # 隐藏层 1（ReLU）
h2 = np.maximum(0, h1 @ W2 + b2)               # 隐藏层 2
logits = h2 @ W3 + b3                          # 输出层，后面接 softmax
print(h1.shape, h2.shape, logits.shape)        # → (32, 5) (32, 5) (32, 3)
print(sum(p.size for p in [W1, b1, W2, b2, W3, b3]))   # → 73  参数总数
```

> [!WARNING]
> **易错**
> - 偏置 $b$ 不能省：没有 $b$，$z=\mathbf{w}^T\mathbf{x}$ 在 $\mathbf{x}=\mathbf{0}$ 时恒为 0，决策边界被迫过原点。课件第 7 页公式 $z=\sum_i w_ix_i$ 里漏了 $+b$（图里画了），见[勘误](#errata)。
> - 全连接层参数量 = 输入维度 × 输出维度 + 输出维度（偏置）。

> [!TIP]
> **在大模型里**：Transformer 每层里的 FFN 就是两层全连接 `d → 4d → d`；所谓「7B 模型」就是这些 $W$、$b$ 加起来约 70 亿个数。

🧪 **读代码题**：输入 784 维（28×28 图片），一个 128 维隐藏层，输出 10 类，一共多少参数？

```python
print(784 * 128 + 128 + 128 * 10 + 10)
```

<details><summary>💡 看答案</summary>

```text
101770
```

第一层 $784\times128+128=100480$，第二层 $128\times10+10=1290$。

</details>

[↑ 回目录](#toc)

---

<a id="ch05"></a>

## ⚡ 5. 激活函数

> [!NOTE]
> **为什么需要激活函数**：线性变换叠线性变换还是线性变换，$(\mathbf{x}A)B=\mathbf{x}(AB)$。没有激活函数，100 层网络也只等价于 1 层线性模型。激活函数引入**非线性**，网络才能拟合复杂函数。

| 名称 | 公式 | 输出范围 | 特点 |
| --- | --- | --- | --- |
| Sigmoid | $\sigma(x)=\frac{1}{1+e^{-x}}$ | $(0,1)$ | 可当概率；两端饱和，导数最大只有 0.25，深层网络**梯度消失** |
| tanh | $\tanh(x)$ | $(-1,1)$ | 以 0 为中心，比 Sigmoid 好训；两端同样饱和 |
| ReLU | $\max(0,x)$ | $[0,+\infty)$ | 计算快、正区间梯度恒为 1；负区间梯度为 0，可能「神经元死亡」 |
| Leaky ReLU | $\max(0.1x,x)$ | $(-\infty,+\infty)$ | 负区间给一个小斜率，缓解神经元死亡；斜率常取 0.01 |
| ELU | $x\;(x\ge0)$；$\alpha(e^x-1)\;(x<0)$ | $(-\alpha,+\infty)$ | 负区间平滑趋近 $-\alpha$，输出均值更接近 0 |
| Maxout | $\max(\mathbf{w}_1^T\mathbf{x}+b_1,\mathbf{w}_2^T\mathbf{x}+b_2)$ | — | 取多个线性函数的最大值，ReLU 是它的特例；参数量翻倍 |

```python
z = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
print(sigmoid(z))                    # → [0.1192 0.3775 0.5    0.6225 0.8808]
print(np.tanh(z))                    # → [-0.964  -0.4621  0.      0.4621  0.964 ]
print(np.maximum(0, z))              # → [0.  0.  0.  0.5 2. ]                  ReLU
print(np.maximum(0.1 * z, z))        # → [-0.2  -0.05  0.    0.5   2.  ]        Leaky ReLU
print(np.where(z >= 0, z, np.exp(z) - 1))   # → [-0.8647 -0.3935  0.      0.5     2.    ]  ELU (α=1)

s = sigmoid(z)
print(s * (1 - s))                   # → [0.105 0.235 0.25  0.235 0.105]  Sigmoid 导数，最大 0.25

# 没有激活函数时，两层线性 = 一层线性
A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
x = rng.normal(size=(5, 3))
print(np.allclose((x @ A) @ B, x @ (A @ B)))  # → True
```

> [!WARNING]
> **易错**
> - Sigmoid 的导数是 $\sigma(x)(1-\sigma(x))$，最大值 0.25（在 $x=0$）。反向传播要连乘每层导数，层数一多梯度就趋近 0（见读代码题），所以**隐藏层一般用 ReLU 系列**，Sigmoid 多用在二分类的输出层。
> - 激活函数只作用在**隐藏层**引入非线性；多分类的输出层用 softmax（[第 6 章](#ch06)）。

> [!TIP]
> **在大模型里**：现代 LLM 的 FFN 常用 ReLU 的平滑变体——GELU（GPT、BERT）和 SwiGLU（LLaMA、Qwen）。

🧪 **读代码题**：10 层网络每层都用 Sigmoid，即使每层导数都取到最大值，连乘后剩多少？

```python
print(0.25 ** 10)
```

<details><summary>💡 看答案</summary>

```text
9.5367431640625e-07
```

不到百万分之一，靠近输入的层几乎学不动——这就是梯度消失。

</details>

[↑ 回目录](#toc)

---

<a id="ch06"></a>

## 🎲 6. softmax 与交叉熵

### softmax（课件第 9 页）

$$
y_i=\frac{e^{z_i}}{\sum_{j=1}^{K}e^{z_j}}
$$

把输出层的任意实数 $z$（叫 **logits**）变成概率分布：先取指数（全变正数），再除以总和（加起来等于 1）。指数会**放大差距**：课件例子里 $z=(3,1,-3)$，指数后是 $(20,\,2.7,\,0.05)$，归一化得到 $(0.88,\,0.12,\,\approx0)$。

### 交叉熵损失（课件第 10 页）

三分类时，第 $k$ 类的 logit 是 $z_k=\mathbf{w}^k\cdot\mathbf{x}+b_k$，经过 softmax 得到预测概率 $y$，和 one-hot 编码的真实标签比较：

$$
L=-\sum_{i=1}^{3}\hat y_i\ln y_i
\qquad
\hat y=\begin{bmatrix}1\\0\\0\end{bmatrix}\;(x\in\text{class 1}),\;
\begin{bmatrix}0\\1\\0\end{bmatrix}\;(x\in\text{class 2}),\;
\begin{bmatrix}0\\0\\1\end{bmatrix}\;(x\in\text{class 3})
$$

因为 $\hat y$ 只有真实类别那一位是 1，交叉熵就简化成 $L=-\ln y_{\text{真实类}}$：**真实类别的预测概率越接近 1，损失越接近 0**。信息论推导见[信息论第 4 章](../02-math/03-information-theory.md#ch04)。

```python
def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))   # 先减最大值，防止溢出
    return e / e.sum(axis=-1, keepdims=True)

z = np.array([3.0, 1.0, -3.0])
print(np.exp(z))                     # → [20.0855  2.7183  0.0498]
y = softmax(z)
print(y, y.sum())                    # → [0.8789 0.1189 0.0022] 1.0   和课件一致

# 交叉熵
target = np.array([1, 0, 0])
print(round(-np.sum(target * np.log(y)), 4), round(-np.log(y[0]), 4))  # → 0.1291 0.1291
print(round(-np.log(y[2]), 4))       # → 6.1291  真实类别是第 3 类时，损失很大

# softmax + 交叉熵 对 logits 的梯度就是「预测 - 真实」
print(y - target)                    # → [-0.1211  0.1189  0.0022]

# 为什么要减最大值
big = np.array([1000.0, 999.0])
print(np.exp(big) / np.exp(big).sum())   # → [nan nan]   e^1000 溢出成 inf
print(softmax(big))                      # → [0.7311 0.2689]
```

> [!WARNING]
> **易错**
> - **符号约定**：课件第 10 页用 $y$ 表示**模型预测**、$\hat y$ 表示**真实标签（target）**；很多教材和代码正好反过来（$\hat y$ 是预测）。看公式先确认哪个是预测，$\ln$ 一定作用在预测概率上。
> - softmax 给所有 logits 加同一个常数，结果不变（见读代码题），所以减最大值不影响结果，只是防溢出。
> - PyTorch 的 `nn.CrossEntropyLoss` 内部已经包含 softmax，输入应是 logits，**不要先自己做一次 softmax**。

> [!TIP]
> **在大模型里**：LLM 每一步输出一个词表大小的 logits 向量，softmax 后得到下一个 token 的概率，训练损失就是真实下一个 token 的 $-\ln p$；困惑度 $\text{PPL}=e^{\text{loss}}$。生成时的 temperature 就是 softmax 之前把 logits 除以 $T$。

🧪 **读代码题**：打印什么？

```python
print(softmax(np.array([2.0, 2.0, 2.0, 2.0])), round(-np.log(0.25), 4))
print(softmax(z + 100))
```

<details><summary>💡 看答案</summary>

```text
[0.25 0.25 0.25 0.25] 1.3863
[0.8789 0.1189 0.0022]
```

logits 全相等时输出均匀分布，此时 $K$ 分类的交叉熵是 $\ln K$（4 分类为 1.3863）——这是模型「什么都没学到」时的损失基准。所有 logits 加 100，softmax 结果不变。

</details>

[↑ 回目录](#toc)

---

<a id="ch07"></a>

## 🔗 7. 反向传播与链式法则

> [!NOTE]
> **读法**：把一个神经元拆成计算图，**前向**从左往右算出损失；**反向**从右往左，每一步只算局部偏导，再按链式法则连乘，就得到损失对每个参数的梯度。

课件第 11 页的计算图（单输入、单神经元）：

```text
w1 ─┐
    ×─→ u = w1·x1 ─→ (+) ─→ z = u + b ─→ a = σ(z) ─→ loss = L(a, y)
x1 ─┘                 ↑                                     ↑
                      b                                     y
```

| 局部偏导 | 值 |
| --- | --- |
| $\partial L/\partial a$ | 损失对其输入的偏导（平方误差 $L=\frac12(a-y)^2$ 时为 $a-y$） |
| $\partial a/\partial z$ | $\sigma(z)(1-\sigma(z))$ |
| $\partial z/\partial u$、$\partial z/\partial b$ | 都是 1 |
| $\partial u/\partial w_1$ | $x_1$ |

$$
\frac{\partial L}{\partial w_1}=\frac{\partial u}{\partial w_1}\cdot\frac{\partial z}{\partial u}\cdot\frac{\partial a}{\partial z}\cdot\frac{\partial L}{\partial a}
\qquad
\frac{\partial L}{\partial b}=\frac{\partial z}{\partial b}\cdot\frac{\partial a}{\partial z}\cdot\frac{\partial L}{\partial a}
$$

两条链共用后半段 $\frac{\partial a}{\partial z}\cdot\frac{\partial L}{\partial a}$，算一次就能复用——这就是反向传播比逐个参数求导快的原因。

```python
w1, x1, b, y = 0.5, 2.0, -0.5, 1.0

# 前向
u = w1 * x1; z = u + b; a = sigmoid(z); L = (a - y) ** 2 / 2
print(u, z, round(a, 4), round(L, 4))          # → 1.0 0.5 0.6225 0.0713

# 反向：局部偏导连乘
dL_da = a - y
da_dz = a * (1 - a)
dL_dw1 = x1 * 1.0 * da_dz * dL_da              # ∂u/∂w1 · ∂z/∂u · ∂a/∂z · ∂L/∂a
dL_db = 1.0 * da_dz * dL_da                    # ∂z/∂b · ∂a/∂z · ∂L/∂a
print(round(dL_dw1, 4), round(dL_db, 4))       # → -0.1774 -0.0887

# 用数值差分验证
def loss(w1, b):
    return (sigmoid(w1 * x1 + b) - y) ** 2 / 2
eps = 1e-6
print(round((loss(w1 + eps, b) - loss(w1 - eps, b)) / (2 * eps), 4),
      round((loss(w1, b + eps) - loss(w1, b - eps)) / (2 * eps), 4))  # → -0.1774 -0.0887

# 用梯度更新一步（学习率 1.0），损失下降
w1n, bn = w1 - 1.0 * dL_dw1, b - 1.0 * dL_db
print(round(w1n, 4), round(bn, 4), round(loss(w1n, bn), 4))   # → 0.6774 -0.4113 0.0392
```

> [!WARNING]
> **易错**
> - 梯度为负说明**增大**参数能降低损失，所以更新是 $w\leftarrow w-\eta\frac{\partial L}{\partial w}$（减去梯度），上例中 $w_1$ 从 0.5 变成 0.6774。
> - 反向传播只负责**求梯度**，更新参数是优化算法（梯度下降）的事，两者是两回事。

> [!TIP]
> **在大模型里**：PyTorch 的 `loss.backward()` 就是自动做这件事（autograd），`optimizer.step()` 才是更新参数。反向传播要保存前向的中间结果（$u,z,a$），这正是训练比推理占显存多得多的原因。

🧪 **读代码题**：把上例的 $x_1$ 改成 0，$\partial L/\partial w_1$ 是多少？

<details><summary>💡 看答案</summary>

是 **0**。因为 $\frac{\partial u}{\partial w_1}=x_1=0$，连乘的第一项为 0。直觉上：输入为 0 时，$w_1$ 怎么变都影响不到输出，自然没有梯度。

</details>

[↑ 回目录](#toc)

---

<a id="ch08"></a>

## ⛰️ 8. 梯度下降的三个难点

梯度下降靠 $\partial L/\partial w$ 指方向，梯度为 0 或接近 0 时就走不动了。课件第 12 页列了三种情况：

| 位置 | 梯度 | 问题 |
| --- | :-: | --- |
| 平坦区域（plateau） | $\approx0$ | 下降非常缓慢，看起来像「训练卡住了」 |
| 鞍点（saddle point） | $=0$ | 某些方向是极小、某些方向是极大，不是最优点却停下 |
| 局部极小值（local minimum） | $=0$ | 周围都比它高，但不是全局最低点 |

右上角的 3D 图说明：参数有多个时（$w_1,w_2$），损失曲面坑坑洼洼，从不同起点出发会落到不同的坑里。高维空间里**鞍点比局部极小值常见得多**。

**SGD 的好处**：每次只用一小批（mini-batch）数据估计梯度，梯度带噪声，反而能把参数从鞍点「抖」出去；batch、epoch 等概念见[最优化第 4 章](../02-math/04-optimization.md#ch04)。

```python
# f(x, y) = x² - y²，原点是鞍点
grad = lambda p: np.array([2 * p[0], -2 * p[1]])

p = np.array([1.0, 0.0])                       # 从 y=0 出发
for _ in range(50):
    p = p - 0.1 * grad(p)
print(p.round(4))                              # → [0. 0.]   普通梯度下降停在鞍点

rng = np.random.default_rng(0)
p = np.array([1.0, 0.0])
for _ in range(50):
    p = p - 0.1 * (grad(p) + rng.normal(0, 0.01, 2))   # 梯度加一点噪声，模拟 SGD
print(p.round(4), round(p[0]**2 - p[1]**2, 4)) # → [ 0.0016 -2.8944] -8.3774  逃离鞍点，损失继续下降
```

> [!WARNING]
> **易错**
> - 梯度为 0 不等于找到最优解：鞍点和局部极小值梯度都是 0，只有凸函数（[最优化第 2 章](../02-math/04-optimization.md#ch02)）才保证局部最优就是全局最优。
> - 损失曲线长时间不动，不一定是训练完了，可能是卡在平坦区域。

> [!TIP]
> **在大模型里**：实际训练几乎都用 **Adam / AdamW** 而不是纯 SGD——动量（momentum）让参数带着惯性冲过平坦区和鞍点，自适应学习率让每个参数步长不同；再配合学习率 warmup 和衰减。

🧪 **读代码题**：平坦区域、鞍点、局部极小值，哪两个梯度严格为 0？纯梯度下降遇到哪个**还能慢慢走出去**？

<details><summary>💡 看答案</summary>

鞍点和局部极小值梯度严格为 0；平坦区域梯度只是**接近** 0，纯梯度下降还能慢慢挪出去，只是很慢。

</details>

[↑ 回目录](#toc)

---

## 速查：一次训练用到了哪些知识点

| 训练中的环节 | 知识点 | 章节 |
| --- | --- | --- |
| 划分数据、选评价指标 | 训练 / 验证 / 测试集，准确率、精确率、召回率 | [第 2 章](#ch02) |
| 前向计算 | 神经元 $\sigma(\mathbf{w}^T\mathbf{x}+b)$、激活函数 | [第 4 章](#ch04)、[第 5 章](#ch05) |
| 输出概率 | softmax | [第 6 章](#ch06) |
| 算损失 | 回归用 MSE，分类用交叉熵 | [第 3 章](#ch03)、[第 6 章](#ch06) |
| 求梯度 | 反向传播、链式法则 | [第 7 章](#ch07) |
| 更新参数 | 梯度下降 / SGD，注意平坦区、鞍点、局部极小 | [第 8 章](#ch08) |

<a id="errata"></a>

## 课件勘误

| 课件页码 | 课件写法 | 正确写法 | 笔记位置 |
| --- | --- | --- | --- |
| 5 | 损失函数 $L^{(i)}=h_\theta(x^{(i)})-y^{(i)}$ | 这是**残差**，不是损失。平方误差损失是 $\frac12\big(h_\theta(x^{(i)})-y^{(i)}\big)^2$，残差有正有负，直接求和会抵消 | [第 3 章](#ch03) |
| 7 | 公式 $z=\sum_i w_ix_i$ | 漏了偏置：$z=\sum_i w_ix_i+b$（图里画了 $b$ 加进来） | [第 4 章](#ch04) |
| 10 | $y$ 表示预测、$\hat y$ 表示真实标签 | 不算错，但和多数教材 / 代码的约定相反（通常 $\hat y$ 是预测），读其他资料时注意 | [第 6 章](#ch06) |
| 4 | 标题「机器学习的四个阶段」 | 图里只画了「模型训练」和「模型评价」两个阶段 | [第 2 章](#ch02) |
