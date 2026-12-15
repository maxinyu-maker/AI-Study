# 线性代数与矩阵论 复习笔记

[02 · 数学基础](README.md) ｜ **线性代数** ｜ [概率与统计](probability.md) ｜ [信息论](information-theory.md) ｜ [微积分与最优化](optimization.md)

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：公式速查 → 用 NumPy 算一遍 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错（含课件勘误），**Tip** 是在大模型里的用处
> - 代码里 `# →` 后面是输出，示例适用 NumPy 2.x、SciPy 1.13+
> - 对应课件「LLM 中的数学速通」第一部分（第 3–20 页）

<a id="toc"></a>

| # | 章节 | 复习时先回答 |
| :-: | --- | --- |
| 1 | [🧱 标量、向量、矩阵与张量](#ch01) | 一批 32 张 224×224 的彩色图片，是几阶张量？形状是什么？ |
| 2 | [📏 范数](#ch02) | 向量 `[3, -4]` 的 L1、L2、L∞ 范数分别是多少？ |
| 3 | [🧬 特征分解](#ch03) | 什么样的矩阵不能做特征分解？ |
| 4 | [🪓 奇异值分解 SVD](#ch04) | 2×3 的矩阵做 SVD，$U$、$D$、$V^T$ 分别是什么形状？ |
| 5 | [🔄 伪逆与最小二乘](#ch05) | 3 个方程、2 个未知数没有精确解，伪逆给出的是什么解？ |
| 6 | [📐 距离：曼哈顿、欧氏、闵氏、切比雪夫](#ch06) | 闵氏距离的 $p$ 取 1、2、∞ 分别变成哪种距离？ |
| 7 | [🧭 相似度：余弦、汉明、杰卡德](#ch07) | `[1, 2, 3]` 和 `[2, 4, 6]` 的余弦相似度是多少？欧氏距离是 0 吗？ |

本篇所有代码都先执行：

```python
# 准备
import numpy as np
np.set_printoptions(precision=4, suppress=True)   # 小数显示 4 位，不用科学计数法
```

---

<a id="ch01"></a>

## 🧱 1. 标量、向量、矩阵与张量

> [!NOTE]
> **读法**：「几阶张量」就是 NumPy 里的 `ndim`，「每一阶有多长」就是 `shape`。标量、向量、矩阵都是张量的特例。

| 名称 | 记号 | 阶数（`ndim`） | 例子 | 机器学习里的例子 |
| --- | --- | :-: | --- | --- |
| 标量 Scalar | 小写斜体 $x$ | 0 | `np.array(3.0)` | 学习率、一个样本的损失 |
| 向量 Vector | 粗体小写 $\boldsymbol{x}=[x_1,\dots,x_n]^T$ | 1 | `np.array([1, 2, 3])` | 一个样本的 $n$ 个特征、一个词的词向量 |
| 矩阵 Matrix | 粗体大写 $\mathbf{A}$，元素 $a_{ij}$ | 2 | 形状 `(m, n)` | $m$ 个样本 × $n$ 个特征的数据集；一层网络的权重 |
| 张量 Tensor | — | ≥ 3 | 形状 `(N, H, W, C)` | 一批图片（4 阶）、一批视频（5 阶） |

- **向量**默认是**列向量**，所以横着写时要加转置：$\boldsymbol{x}=[x_1, x_2, \dots, x_n]^T$。几何上是空间里的有向线段，每个元素是它在对应坐标轴上的投影。
- **矩阵**用两个下标定位元素：$a_{ij}$ 是第 $i$ 行第 $j$ 列。课件的西瓜数据集就是矩阵：每行一个瓜（样本），每列一个特征（色泽、根蒂、敲声），最后一列「好瓜」是标签。
- **张量**：图片数据集是 4 阶张量（样本、高度、宽度、通道），彩色图片通道数是 3（RGB）；视频多一个「帧」维度，是 5 阶。深度学习里的数据和权重都以张量存储，所有运算和优化都在张量上进行。

```python
s = np.array(3.0)
v = np.array([1, 2, 3])
A = np.array([[1, 2], [3, 4], [5, 6]])
imgs = np.zeros((32, 224, 224, 3))             # 32 张 224×224 的 RGB 图片
print(s.ndim, v.ndim, A.ndim, imgs.ndim)      # → 0 1 2 4
print(v.shape, A.shape)                        # → (3,) (3, 2)
print(A[1, 0])                                 # → 3（数学上的 a₂₁：下标从 1 数，代码从 0 数）
print(A.T.shape)                               # → (2, 3)
print(v.T.shape, v.reshape(-1, 1).shape)       # → (3,) (3, 1)
```

> [!WARNING]
> - 数学下标从 1 开始，代码从 0 开始：$a_{21}$ 是 `A[1, 0]`。
> - NumPy 的一维数组**不分行列**，`v.T` 什么都不做，形状还是 `(3,)`。真要列向量，用 `v.reshape(-1, 1)` 或 `v[:, None]` 变成 `(3, 1)`。
> - 「阶」「维」容易混：$\boldsymbol{x}\in\mathbb{R}^{768}$ 是「768 维向量」，但它是 **1 阶**张量。说「维度」时先想清楚指的是 `ndim` 还是某一轴的长度。
> - 图片通道的位置不统一：课件和 TensorFlow 用 `(N, H, W, C)`，PyTorch 默认 `(N, C, H, W)`。

> [!TIP]
> **在大模型里**：一句话进模型后是 `(batch, seq_len, hidden)` 的 3 阶张量，比如 `(8, 512, 4096)`：8 句话，每句 512 个 token，每个 token 一个 4096 维向量。多头注意力再拆成 `(batch, heads, seq_len, head_dim)` 的 4 阶张量。

🧪 **读代码题**：三行分别打印什么？

```python
batch = np.zeros((8, 512, 4096))
print(batch.ndim, batch[0].shape)
print(batch[0, 0].shape, batch[0, 0, 0].ndim)
print(batch.reshape(8, 512, 32, 128).transpose(0, 2, 1, 3).shape)
```

<details><summary>💡 看答案</summary>

```text
3 (512, 4096)
(4096,) 0
(8, 32, 512, 128)
```

`batch[0]` 是第一句话（矩阵），`batch[0, 0]` 是第一句的第一个 token（向量），再取一个下标就是标量。最后一行把 4096 拆成 32 个头 × 每头 128 维，再把「头」换到第 2 维，这正是多头注意力的形状变换。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch02"></a>

## 📏 2. 范数

> [!NOTE]
> **读法**：范数 $\lVert\boldsymbol{x}\rVert$ 衡量向量的「长度」（大小）。下标 $p$ 决定怎么算长度；两个向量相减再取范数，就是它们之间的**距离**（[第 6 章](#ch06)）。

| 范数 | 公式 | NumPy | 含义 / 用途 |
| --- | --- | --- | --- |
| L1 | $\lVert\boldsymbol{x}\rVert_1=\sum_i \lvert x_i\rvert$ | `np.linalg.norm(x, 1)` | 绝对值之和；曼哈顿距离、L1 损失（MAE）、L1 正则（Lasso） |
| L2 | $\lVert\boldsymbol{x}\rVert_2=\left(\sum_i x_i^2\right)^{1/2}$ | `np.linalg.norm(x)` | 平方和开根号；欧氏距离、L2 正则（权重衰减） |
| L∞ | $\lVert\boldsymbol{x}\rVert_\infty=\max_i \lvert x_i\rvert$ | `np.linalg.norm(x, np.inf)` | 绝对值最大的那个；切比雪夫距离 |
| Lp | $\lVert\boldsymbol{x}\rVert_p=\left(\sum_i \lvert x_i\rvert^p\right)^{1/p}$ | `np.linalg.norm(x, p)` | 统一写法，$p=1,2,\infty$ 是上面三种 |
| L0（不是真正的范数） | 非零元素个数 | `np.count_nonzero(x)` | 衡量稀疏程度 |
| 矩阵 Frobenius 范数 | $\lVert\mathbf{A}\rVert_F=\sqrt{\sum_{i,j}a_{ij}^2}$ | `np.linalg.norm(A)` | 把矩阵拉平后的 L2 范数 |

课件提到 L1、L2 范数在机器学习里两个常见用途：**评估准则**（MAE 是 L1、MSE / RMSE 和 L2 有关）和**正则化项**（损失函数里加 $\lambda\lVert\boldsymbol{w}\rVert_1$ 或 $\lambda\lVert\boldsymbol{w}\rVert_2^2$，限制模型复杂度，防止过拟合）。

![L1、L2、L∞ 三种范数下到原点距离为 1 的点：L1 是菱形，L2 是圆，L∞ 是正方形](assets/la-norm-balls.png)

<sub>图：范数为 1 的点组成的「单位圆」。L1 的菱形顶点落在坐标轴上，这就是 L1 正则容易把权重压成 0（稀疏）的原因。生成代码见 [code/make_figures.py](code/make_figures.py)。</sub>

```python
x = np.array([3, -4])
print(np.linalg.norm(x, 1), np.linalg.norm(x), np.linalg.norm(x, np.inf))   # → 7.0 5.0 4.0
print(np.sum(np.abs(x)), np.sqrt(np.sum(x ** 2)), np.max(np.abs(x)))         # → 7 5.0 4（手写结果相同）
print(np.count_nonzero(np.array([0, 3, 0, -1])))                             # → 2

B = np.array([[1, 2], [3, 4]])
print(np.linalg.norm(B), np.linalg.norm(B, 2))   # → 5.477225575051661 5.464985704219043
```

> [!WARNING]
> - L1 是**绝对值**之和，不是直接求和：`[3, -4]` 的 L1 是 7，不是 -1。
> - L2 正则一般加的是**范数的平方** $\lVert\boldsymbol{w}\rVert_2^2=\sum w_i^2$（好求导），不是 $\lVert\boldsymbol{w}\rVert_2$。
> - 对矩阵，`np.linalg.norm(B)` 默认是 Frobenius 范数；`np.linalg.norm(B, 2)` 是**谱范数**（最大奇异值），两者不同。
> - 批量算每行的范数要写 `axis=1`：`np.linalg.norm(E, axis=1)`，否则得到整个矩阵的一个数。

> [!TIP]
> **在大模型里**：AdamW 的 weight decay 就是 L2 正则；训练时的**梯度裁剪**（`clip_grad_norm_`）是把所有梯度拼起来算 L2 范数，超过阈值（常用 1.0）就按比例缩小；RMSNorm / LayerNorm 也是先算向量的「长度」再除掉。

🧪 **读代码题**：打印什么？

```python
w = np.array([0.5, -0.5, 2.0, 0.0])
print(np.linalg.norm(w, 1), np.sum(w ** 2), np.count_nonzero(w))
print(np.linalg.norm(w) ** 2)
```

<details><summary>💡 看答案</summary>

```text
3.0 4.5 3
4.499999999999999
```

L1 = 0.5 + 0.5 + 2 + 0 = 3；L2 的平方 = 0.25 + 0.25 + 4 + 0 = 4.5（这就是 L2 正则项的值）；非零元素有 3 个。第二行先开根号再平方，多了一点浮点误差，所以 L2 正则直接写 `np.sum(w ** 2)`。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch03"></a>

## 🧬 3. 特征分解

> [!NOTE]
> **读法**：$\mathbf{A}\boldsymbol{v}=\lambda\boldsymbol{v}$ 说的是：矩阵 $\mathbf{A}$ 作用在 $\boldsymbol{v}$ 上，**方向不变，只伸缩 $\lambda$ 倍**。这样的 $\boldsymbol{v}$ 叫特征向量，$\lambda$ 叫特征值。

| 概念 | 公式 | 说明 |
| --- | --- | --- |
| 特征值、特征向量 | $\mathbf{A}\boldsymbol{v}=\lambda\boldsymbol{v}$，$\boldsymbol{v}\neq\boldsymbol{0}$ | 只对**方阵**定义 |
| 特征分解 | $\mathbf{A}=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^{-1}$ | $\mathbf{Q}$ 的每一列是一个特征向量，$\boldsymbol{\Lambda}$ 是特征值排成的对角矩阵 |
| 条件 | $\mathbf{A}$ **可对角化** | $n\times n$ 矩阵要有 $n$ 个线性无关的特征向量 |
| 实对称矩阵 | $\mathbf{A}=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^T$ | 一定能分解，特征值都是实数，$\mathbf{Q}$ 是正交矩阵（$\mathbf{Q}^{-1}=\mathbf{Q}^T$） |
| NumPy | `np.linalg.eig(A)` / `np.linalg.eigh(A)` | `eigh` 专门处理对称矩阵，更快更稳，特征值**从小到大**排好 |

课件的说法：把矩阵分解成一组特征向量和特征值，能发现矩阵「表示为数组元素时不明显的函数性质」。比如上面的对称矩阵，分解后一眼就能看出：它把 $[1,1]$ 方向拉长 3 倍，把 $[1,-1]$ 方向保持不变。

```python
A = np.array([[2., 1.], [1., 2.]])
lam, Q = np.linalg.eig(A)
print(lam)                                     # → [3. 1.]
print(Q)                                       # → [[ 0.7071 -0.7071]
                                               #    [ 0.7071  0.7071]]（每一列是一个特征向量，已归一化）
print(A @ Q[:, 0], lam[0] * Q[:, 0])           # → [2.1213 2.1213] [2.1213 2.1213]（Av = λv）
print(Q @ np.diag(lam) @ np.linalg.inv(Q))     # → [[2. 1.] [1. 2.]]（还原出 A）
print(np.linalg.eigh(A)[0])                    # → [1. 3.]（eigh 从小到大排）

J = np.array([[1., 1.], [0., 1.]])             # 不可对角化
print(np.linalg.eig(J)[0])                     # → [1. 1.]
print(np.linalg.eig(J)[1])                     # → [[ 1. -1.] [ 0.  0.]]（两列几乎平行，凑不出 Q⁻¹）
R = np.array([[0., -1.], [1., 0.]])            # 旋转 90°
print(np.linalg.eigvals(R))                    # → [0.+1.j 0.-1.j]（没有方向不变的实向量）
```

> [!WARNING]
> - 只有**可对角化**的方阵才能特征分解（课件原话）。非方阵不行，要用 [SVD](#ch04)；像 `J` 这样特征向量不够的方阵也不行。
> - 特征向量是 `Q` 的**列**，不是行：第 $i$ 个特征向量是 `Q[:, i]`。
> - `eig` 返回的特征值**不保证顺序**，`eigh` 按从小到大排；特征向量的正负号也不唯一（$-\boldsymbol{v}$ 同样满足等式）。
> - 实数矩阵也可能有复数特征值（如旋转矩阵 `R`）。

> [!TIP]
> **在大模型里**：PCA 降维就是对协方差矩阵（实对称）做特征分解，取最大的几个特征值对应的方向；RoPE 位置编码用的是一组二维旋转，正是 `R` 这类特征值是复数的矩阵。

🧪 **读代码题**：打印什么？

```python
A = np.diag([5., 2., 7.])
lam, Q = np.linalg.eigh(A)
print(lam)
print(np.trace(A), lam.sum(), np.linalg.det(A).round(4), lam.prod())
```

<details><summary>💡 看答案</summary>

```text
[2. 5. 7.]
14.0 14.0 70.0 70.0
```

对角矩阵的特征值就是对角线上的数，`eigh` 从小到大排。两条常用性质：特征值之和 = 迹（对角线之和），特征值之积 = 行列式。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch04"></a>

## 🪓 4. 奇异值分解 SVD

> [!NOTE]
> **读法**：SVD 是特征分解的推广：**任意** $m\times n$ 矩阵都能分解成「旋转 × 伸缩 × 旋转」。伸缩的倍数就是奇异值，从大到小排，越大越重要。

$$
\underset{m\times n}{\mathbf{A}}=\underset{m\times m}{\mathbf{U}}\;\underset{m\times n}{\mathbf{D}}\;\underset{n\times n}{\mathbf{V}^T}
$$

| 部分 | 形状 | 名称 | 性质 |
| --- | --- | --- | --- |
| $\mathbf{U}$ | $m\times m$ | 左奇异向量（列） | 正交矩阵；是 $\mathbf{A}\mathbf{A}^T$ 的特征向量 |
| $\mathbf{D}$ | $m\times n$ | 奇异值 | 只有对角线非零，$\sigma_1\ge\sigma_2\ge\dots\ge 0$；$\sigma_i=\sqrt{\mathbf{A}^T\mathbf{A}\text{ 的特征值}}$ |
| $\mathbf{V}^T$ | $n\times n$ | 右奇异向量（$\mathbf{V}$ 的列） | 正交矩阵；是 $\mathbf{A}^T\mathbf{A}$ 的特征向量 |
| 低秩近似 | — | 截断 SVD | 只留前 $k$ 个奇异值：$\mathbf{A}_k=\sum_{i=1}^{k}\sigma_i\boldsymbol{u}_i\boldsymbol{v}_i^T$，是秩 $k$ 矩阵里离 $\mathbf{A}$ 最近的 |

```python
A = np.array([[3., 2., 2.], [2., 3., -2.]])   # 2×3，不是方阵，不能特征分解
U, s, Vt = np.linalg.svd(A)
print(U.shape, s, Vt.shape)                    # → (2, 2) [5. 3.] (3, 3)（s 是一维数组，不是矩阵 D）
D = np.zeros((2, 3)); D[:2, :2] = np.diag(s)   # 自己拼出 2×3 的 D
print(np.allclose(U @ D @ Vt, A))              # → True

U2, s2, Vt2 = np.linalg.svd(A, full_matrices=False)   # 精简版，不用自己补零
print(U2.shape, s2.shape, Vt2.shape)           # → (2, 2) (2,) (2, 3)
print(np.allclose(U2 @ np.diag(s2) @ Vt2, A))  # → True

print(np.sqrt(np.linalg.eigvalsh(A @ A.T))[::-1])   # → [5. 3.]（奇异值 = 特征值开根号）
A1 = s[0] * np.outer(U[:, 0], Vt[0])           # 只保留最大的奇异值：秩 1 近似
print(np.linalg.norm(A - A1), s[1])            # → 3.0 2.9999999999999996（误差正好是丢掉的奇异值）
```

> [!WARNING]
> - 课件把第三项写成 $\mathbf{V}^{-1}$，教材和 NumPy 通常写 $\mathbf{V}^T$。$\mathbf{V}$ 是正交矩阵，两者相等；但 `np.linalg.svd` 返回的第三个值**已经是 $\mathbf{V}^T$**（变量名常叫 `Vt`），不要再转置一次。
> - 返回的 `s` 是一维的奇异值数组，不是 $\mathbf{D}$ 矩阵。不想自己补零就加 `full_matrices=False`。
> - 奇异值总是**非负**、**从大到小**排好；特征值可以是负数或复数，`eig` 也不保证顺序。

> [!TIP]
> **在大模型里**：LoRA 微调的思路就是「权重的更新量是低秩的」：不直接更新 4096×4096 的 $\Delta\mathbf{W}$，而是学两个小矩阵 $\mathbf{B}_{4096\times r}\mathbf{A}_{r\times4096}$，$r$ 常取 8、16。SVD 截断说明了为什么这样能用很少的参数逼近一个大矩阵。

🧪 **读代码题**：一个 4096×4096 的权重矩阵，用秩 $r=8$ 的 LoRA 表示更新量，参数量是原来的多少？

```python
d, r = 4096, 8
full = d * d
lora = d * r + r * d
print(full, lora, round(lora / full * 100, 2))
```

<details><summary>💡 看答案</summary>

```text
16777216 65536 0.39
```

$\mathbf{B}$ 是 4096×8，$\mathbf{A}$ 是 8×4096，加起来 65536 个参数，只有原来的 0.39%。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch05"></a>

## 🔄 5. 伪逆与最小二乘

> [!NOTE]
> **读法**：解方程 $\mathbf{A}\boldsymbol{x}=\boldsymbol{y}$，如果 $\mathbf{A}$ 可逆，$\boldsymbol{x}=\mathbf{A}^{-1}\boldsymbol{y}$。可不是方阵、或者不可逆时，就找一个矩阵 $\mathbf{B}$ 让 $\boldsymbol{x}=\mathbf{B}\boldsymbol{y}$「尽量好」——这个 $\mathbf{B}$ 就是 Moore-Penrose 伪逆 $\mathbf{A}^+$。

| 内容 | 公式 | 说明 |
| --- | --- | --- |
| 定义（课件） | $\mathbf{A}^+=\lim_{\alpha\to0}(\mathbf{A}^T\mathbf{A}+\alpha\mathbf{I})^{-1}\mathbf{A}^T$ | 理论定义，实际不这么算 |
| 计算公式 | $\mathbf{A}^+=\mathbf{V}\mathbf{D}^+\mathbf{U}^T$ | 先做 SVD；$\mathbf{D}^+$：把 $\mathbf{D}$ 的非零元素取倒数，再转置 |
| 超定（方程比未知数多，一般无解） | $\boldsymbol{x}=\mathbf{A}^+\boldsymbol{y}$ 是**最小二乘解** | 让误差 $\lVert\mathbf{A}\boldsymbol{x}-\boldsymbol{y}\rVert_2$ 最小；列满秩时 $\mathbf{A}^+=(\mathbf{A}^T\mathbf{A})^{-1}\mathbf{A}^T$（左逆） |
| 欠定（方程比未知数少，无穷多解） | $\boldsymbol{x}=\mathbf{A}^+\boldsymbol{y}$ 是**最小范数解** | 所有解里 $\lVert\boldsymbol{x}\rVert_2$ 最小的；行满秩时 $\mathbf{A}^+=\mathbf{A}^T(\mathbf{A}\mathbf{A}^T)^{-1}$（右逆） |
| NumPy | `np.linalg.pinv(A)`、`np.linalg.lstsq(A, y)` | 解方程时优先用 `lstsq`，不必显式求伪逆 |

课件说「左边对应超定问题的最小二乘解，右边对应欠定问题的最小范数解」，指的就是表里的左逆和右逆两种情况。

```python
# 超定：用直线 y = b + w·x 拟合 3 个点 (1,1) (2,2) (3,2)，3 个方程 2 个未知数
X = np.array([[1., 1.], [1., 2.], [1., 3.]])  # 第一列全 1 对应截距 b
y = np.array([1., 2., 2.])
print(np.linalg.pinv(X) @ y)                   # → [0.6667 0.5   ]（b ≈ 0.667，w = 0.5）
print(np.linalg.lstsq(X, y, rcond=None)[0])    # → [0.6667 0.5   ]
print(np.linalg.inv(X.T @ X) @ X.T @ y)        # → [0.6667 0.5   ]（正规方程，同一个解）

# 欠定：x₁ + x₂ = 2，有无穷多解
M = np.array([[1., 1.]])
print(np.linalg.pinv(M) @ np.array([2.]))      # → [1. 1.]（范数最小的那个解）

# 用 SVD 手算伪逆
U, s, Vt = np.linalg.svd(X, full_matrices=False)
print(np.allclose(Vt.T @ np.diag(1 / s) @ U.T, np.linalg.pinv(X)))   # → True
np.linalg.inv(X)                               # → LinAlgError: Last 2 dimensions of the array must be square
```

> [!WARNING]
> - `np.linalg.inv` 只能用于可逆方阵；非方阵直接报错，奇异方阵报 `Singular matrix`。这两种情况都可以用 `pinv`。
> - 正规方程 $(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\boldsymbol{y}$ 在特征高度相关时数值不稳定，实际用 `lstsq` 或 `pinv`（内部走 SVD）。
> - 课件定义里的 $(\mathbf{A}^T\mathbf{A}+\alpha\mathbf{I})^{-1}\mathbf{A}^T$ 去掉极限、让 $\alpha$ 取一个正数，就是**岭回归**（L2 正则的线性回归）的解。

🧪 **读代码题**：$\mathbf{S}$ 不可逆（第二行是第一行的 2 倍），`pinv` 打印什么？

```python
S = np.array([[1., 2.], [2., 4.]])
print(np.linalg.matrix_rank(S))
print(np.linalg.pinv(S))
```

<details><summary>💡 看答案</summary>

```text
1
[[0.04 0.08]
 [0.08 0.16]]
```

秩为 1，`inv` 会报错，`pinv` 照样能算。$\mathbf{S}$ 只有一个非零奇异值 5，伪逆是 $\mathbf{S}^T/25$，即每个元素除以 25。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch06"></a>

## 📐 6. 距离：曼哈顿、欧氏、闵氏、切比雪夫

> [!NOTE]
> **读法**：两个向量 $A=[x_{11},\dots,x_{1n}]^T$、$B=[x_{21},\dots,x_{2n}]^T$ 的距离 $d_{12}$，就是差向量 $A-B$ 的范数。用哪种范数，就是哪种距离。

| 距离 | 公式 | 对应范数 | NumPy | `scipy.spatial.distance` |
| --- | --- | --- | --- | --- |
| 曼哈顿 Manhattan | $d_{12}=\sum_{k=1}^n\lvert x_{1k}-x_{2k}\rvert$ | L1 | `np.sum(np.abs(a - b))` | `cityblock` |
| 欧氏 Euclidean | $d_{12}=\sqrt{\sum_{k=1}^n(x_{1k}-x_{2k})^2}$ | L2 | `np.linalg.norm(a - b)` | `euclidean` |
| 闵氏 Minkowski | $d_{12}=\left(\sum_{k=1}^n\lvert x_{1k}-x_{2k}\rvert^p\right)^{1/p}$ | Lp | `np.linalg.norm(a - b, p)` | `minkowski(a, b, p)` |
| 切比雪夫 Chebyshev | $d_{12}=\max_k\lvert x_{1k}-x_{2k}\rvert$ | L∞ | `np.max(np.abs(a - b))` | `chebyshev` |

闵氏距离是一族距离：$p=1$ 是曼哈顿，$p=2$ 是欧氏，$p\to\infty$ 是切比雪夫。名字的来历：曼哈顿的街道横平竖直，从一个路口走到另一个只能沿街走，走的路程就是 L1 距离；国际象棋的王一步能走到周围 8 格，走到某格要的步数就是切比雪夫距离。

```python
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
print(np.sum(np.abs(v1 - v2)))                 # → 9（曼哈顿）
print(np.sqrt(np.sum((v1 - v2) ** 2)))         # → 5.196152422706632（欧氏）
print(np.max(np.abs(v1 - v2)))                 # → 3（切比雪夫）
print(np.sum(np.abs(v1 - v2) ** 3) ** (1 / 3)) # → 4.3267487109222245（闵氏 p=3）

from scipy.spatial import distance
print(distance.cityblock(v1, v2), distance.euclidean(v1, v2), distance.chebyshev(v1, v2))
                                               # → 9 5.196152422706632 3

for p in [1, 2, 4, 10, 50]:                    # 点 (0,0) 到 (3,4)，p 越大越接近 max(3,4)=4
    print(p, round(distance.minkowski([0, 0], [3, 4], p), 4))
# → 1 7.0 / 2 5.0 / 4 4.2846 / 10 4.022 / 50 4.0
```

> [!WARNING]
> - **课件勘误**：闵氏距离公式（第 12、15 页）写成了 $\sqrt[p]{\sum(x_{1k}-x_{2k})^p}$，漏了**绝对值**。$p$ 是奇数时差值的负号会留下来，结果可能是负数或 `nan`（见读代码题）。
> - 欧氏距离对特征的**量纲**敏感：一个特征以米为单位、一个以克为单位，克的那一维会主导距离。算距离前先标准化。
> - 维度很高时，各点之间的欧氏距离会变得差不多（维度灾难），高维向量检索更常用余弦相似度（[下一章](#ch07)）。

🧪 **读代码题**：照课件公式（不加绝对值）算 $p=3$ 的闵氏距离，打印什么？

```python
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
print(np.sum((v1 - v2) ** 3))
print(np.sum((v1 - v2) ** 3) ** (1 / 3))
```

<details><summary>💡 看答案</summary>

```text
-81
nan
```

`v1 - v2` 每一项都是 -3，立方后是 -27，加起来 -81。负数的 1/3 次方在 NumPy 里得到 `nan`（同时有 `RuntimeWarning: invalid value encountered in power`）。加上绝对值才是正确结果 4.3267…。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch07"></a>

## 🧭 7. 相似度：余弦、汉明、杰卡德

> [!NOTE]
> **读法**：距离越小越像，**相似度越大越像**。余弦看「方向」，汉明看「有几位不同」，杰卡德看「集合重合了多少」。

| 名称 | 公式 | 取值 | 适用 |
| --- | --- | --- | --- |
| 余弦相似度 Cosine | $\cos\theta=\dfrac{A\cdot B}{\lVert A\rVert\,\lVert B\rVert}=\dfrac{\sum_k x_{1k}x_{2k}}{\sqrt{\sum_k x_{1k}^2}\sqrt{\sum_k x_{2k}^2}}$ | $[-1, 1]$，1 表示方向相同 | 文本向量、词向量、embedding 检索 |
| 余弦距离 | $1-\cos\theta$ | $[0, 2]$ | `scipy.spatial.distance.cosine` 返回的是这个 |
| 汉明距离 Hamming | $d_{12}=\sum_k(x_{1k}\oplus x_{2k})$ | 0 到 $n$ | 等长的二进制串、字符串；$\oplus$ 是异或，不同记 1 |
| 杰卡德系数 Jaccard Index | $J(A,B)=\dfrac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}$ | $[0, 1]$ | 集合相似度：标签、关键词、去重 |
| 杰卡德距离 | $J_\delta=1-J(A,B)=\dfrac{\lvert A\cup B\rvert-\lvert A\cap B\rvert}{\lvert A\cup B\rvert}$ | $[0, 1]$ | `scipy.spatial.distance.jaccard` 返回的是这个 |

```python
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
print(cos)                                     # → 0.9746318461970762
print(distance.cosine(v1, v2))                 # → 0.025368153802923787（是 1 - cos，不是 cos）

# 向量检索：先把每个向量除以自己的长度（归一化），点积就是余弦相似度
E = np.array([[1., 0], [3, 4], [0, 2]])        # 3 个文档向量
q = np.array([1., 1])                          # 查询向量
En = E / np.linalg.norm(E, axis=1, keepdims=True)
print(En @ (q / np.linalg.norm(q)))            # → [0.7071 0.9899 0.7071]（第 2 个文档最像）

# 汉明距离（课件的两个 21 位向量）
a = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0])
b = np.array([1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1])
print(np.count_nonzero(a != b))                # → 7
print(distance.hamming(a, b))                  # → 0.3333333333333333（scipy 返回的是比例 7/21）
print(sum(c1 != c2 for c1, c2 in zip("karolin", "kathrin")))   # → 3（字符串也能算）

# 杰卡德：用集合算最直接
A = {"苹果", "香蕉", "橙子"}
B = {"香蕉", "橙子", "葡萄", "西瓜"}
J = len(A & B) / len(A | B)
print(J, 1 - J)                                # → 0.4 0.6（交集 2 个，并集 5 个）

# 0/1 向量表示的集合
vec1 = np.array([1, 1, 1, 0]); vec2 = np.array([1, 1, 0, 0])
inter = np.sum((vec1 == 1) & (vec2 == 1))
union = np.sum((vec1 == 1) | (vec2 == 1))
print(inter / union, 1 - inter / union, distance.jaccard(vec1, vec2))
# → 0.6666666666666666 0.33333333333333337 0.3333333333333333
```

> [!WARNING]
> - 余弦相似度只看方向，不看长度：`[1, 2, 3]` 和 `[2, 4, 6]` 的余弦相似度是 1，但欧氏距离是 3.74。
> - scipy 的命名都是「距离」：`distance.cosine` 返回 $1-\cos\theta$，`distance.jaccard` 返回杰卡德**距离**，`distance.hamming` 返回不同位的**比例**而不是个数。
> - 汉明距离要求两个序列**等长**。
> - **课件勘误**：第 20 页杰卡德距离的代码，`up` 统计的是「至少一个非零、且两者不同」的位置，`up / down` 已经是杰卡德**距离**；代码又算了 `1 - up/down`，打印出来的其实是杰卡德**系数**（见读代码题）。课件代码用随机向量，看不出错。

> [!TIP]
> **在大模型里**：RAG 检索时，把问题和文档都变成 embedding 向量，按余弦相似度取最相近的几段。向量库通常先把向量归一化，这样余弦相似度 = 点积，而且和欧氏距离排序一致（$\lVert a-b\rVert^2=2-2\cos\theta$）。杰卡德相似度（配合 MinHash）常用于预训练语料去重。

🧪 **读代码题**：用课件第 20 页的代码算 `vec1 = [1, 1, 1, 0]`、`vec2 = [1, 1, 0, 0]`，打印的「杰卡德距离」是多少？正确值是多少？

```python
vec1 = np.array([1, 1, 1, 0]); vec2 = np.array([1, 1, 0, 0])
up = np.double(np.bitwise_and((vec1 != vec2), np.bitwise_or(vec1 != 0, vec2 != 0)).sum())
down = np.double(np.bitwise_or(vec1 != 0, vec2 != 0).sum())
print(up, down)
print("杰卡德距离为", 1 - (up / down))
```

<details><summary>💡 看答案</summary>

```text
1.0 3.0
杰卡德距离为 0.6666666666666667
```

两个集合是 {0, 1, 2} 和 {0, 1}：交集 2 个，并集 3 个，杰卡德系数 2/3，杰卡德距离 1/3。`up` 数的是「在并集里但不在交集里」的位置（只有第 3 位），所以 `up / down` = 1/3 已经是距离。代码多减了一次，打印的 0.667 是系数。改成 `jaccard_dis = up / down` 即可，结果和 `distance.jaccard(vec1, vec2)` 一致。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>
