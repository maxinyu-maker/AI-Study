# 02 · 数学基础

大模型里用到的四块数学：**线性代数**描述数据和参数（张量、矩阵分解、向量相似度），**概率与统计**描述模型的输出（概率分布、最大似然），**信息论**给出损失函数（熵、KL 散度、交叉熵），**最优化**负责把损失降下来（梯度下降、SGD）。四块串起来就是一次训练：输入是张量，模型输出一个概率分布，用交叉熵衡量它和真实答案差多远，再用梯度下降更新参数。

> [!TIP]
> **复习方法：先回答各篇目录里的问题，答不上来再点进那一章。**
> - 每章四块：公式速查 → 用 NumPy / SciPy 算一遍 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 公式用 GitHub 的 LaTeX 渲染；代码示例都实际运行过，`# →` 后面就是输出；版本：NumPy 2.0、SciPy 1.13
> - 每章末尾的 **Tip** 框写的是这个知识点在大模型里用在哪
> - 整理自课程课件「LLM 中的数学速通」（55 页）；课件里发现的错误统一记在下面的[课件勘误](#errata)，正文对应位置也有标注

| 笔记 | 章节 | 内容 | 课件页码 |
| --- | --- | --- | --- |
| [线性代数与矩阵论](01-linear-algebra.md) | 6 章 | 标量、向量、矩阵与张量，范数，矩阵分解（特征分解、SVD、两者的关系、PCA），求逆与伪逆，四种距离（曼哈顿、欧氏、闵氏、切比雪夫），三种相似度（余弦、汉明、杰卡德） | 3–20 |
| [概率与统计](02-probability.md) | 6 章 | 离散型与连续型分布变量，条件概率与贝叶斯公式（推导、先验 / 似然 / 后验、三个例子），期望、方差、协方差与相关系数（一张表对比），离散分布（伯努利、几何、二项、泊松），连续分布（正态、均匀、指数），最大似然估计 | 22–42 |
| [信息论](03-information-theory.md) | 6 章 | 熵，联合熵与条件熵，相对熵（KL 散度），交叉熵（分类损失、困惑度），互信息与常用等式，总结（对比表 + 关系图） | 44–50 |
| [微积分与最优化](04-optimization.md) | 4 章 | 最优化问题，凸函数，梯度下降（学习率），随机梯度下降（batch、epoch、梯度累积） | 52–55 |

![信息论概念关系图：左边韦恩图中两个圆分别是 H(X) 和 H(Y)，重叠部分是互信息，不重叠部分是两个条件熵，合起来是联合熵；右边条形图显示交叉熵等于熵加 KL 散度](assets/info-summary.png)

<sub>信息论第 6 章的总结图：熵、联合熵、条件熵、互信息、交叉熵、KL 散度之间的关系。笔记里的图都由 [code/make_figures.py](code/make_figures.py) 生成。</sub>

## 速查：训练大模型时用到哪些公式

| 训练中的环节 | 用到的数学 | 章节 |
| --- | --- | --- |
| 一批文本变成 `(batch, seq_len, hidden)` 的张量 | 张量 | [线性代数 1](01-linear-algebra.md#ch01) |
| 模型输出下一个 token 的概率 | softmax、类别分布 | [概率 1](02-probability.md#ch01) |
| 训练目标：让真实 token 的概率最大 | 最大似然估计 | [概率 6](02-probability.md#ch06) |
| 损失函数、困惑度 | 交叉熵、$\text{PPL}=e^{\text{loss}}$ | [信息论 4](03-information-theory.md#ch04) |
| 更新参数 | 梯度下降、小批量 SGD、学习率 | [最优化 3](04-optimization.md#ch03)、[4](04-optimization.md#ch04) |
| 梯度裁剪、权重衰减 | L2 范数 | [线性代数 2](01-linear-algebra.md#ch02) |
| LoRA 微调 | 低秩分解（SVD） | [线性代数 3](01-linear-algebra.md#ch03) |
| RLHF / 蒸馏时约束输出分布 | KL 散度 | [信息论 3](03-information-theory.md#ch03) |
| RAG 检索相似文档 | 余弦相似度 | [线性代数 6](01-linear-algebra.md#ch06) |

<a id="errata"></a>

## 课件勘误

| 课件页码 | 课件写法 | 正确写法 | 笔记位置 |
| --- | --- | --- | --- |
| 12、15 | 闵氏距离 $\sqrt[p]{\sum(x_{1k}-x_{2k})^p}$ | 少了绝对值：$\left(\sum\lvert x_{1k}-x_{2k}\rvert^p\right)^{1/p}$；$p$ 为奇数时课件写法会得到 `nan` | [线性代数 5](01-linear-algebra.md#ch05) |
| 20 | 杰卡德距离代码最后算 `1 - up/down` | `up/down` 已经是杰卡德距离，`1 - up/down` 是杰卡德系数 | [线性代数 6](01-linear-algebra.md#ch06) |
| 10 | SVD 写成 $\mathbf{U}\mathbf{D}\mathbf{V}^{-1}$ | 不算错（$\mathbf{V}$ 正交，$\mathbf{V}^{-1}=\mathbf{V}^T$），但通常写 $\mathbf{V}^T$，`np.linalg.svd` 返回的也是 $\mathbf{V}^T$ | [线性代数 3](01-linear-algebra.md#ch03) |
| 28 | 连续型期望 $\int_{-\omega}^{+\omega}$ | $\int_{-\infty}^{+\infty}$ | [概率 3](02-probability.md#ch03) |
| 29 | 离散型方差 $\sum_{k}(x_k-\mu)^2$ | 漏了概率：$\sum_k(x_k-\mu)^2p(x_k)$ | [概率 3](02-probability.md#ch03) |
| 37 | 正态分布图中标 $\mu=0,\sigma=1$ 的曲线峰值约 0.8 | 那是 $\sigma=0.5$ 的曲线，$\sigma=1$ 的峰值是 0.399 | [概率 5](02-probability.md#ch05) |
| 38 | 均匀分布页英文副标题 Gaussian Distribution | Uniform Distribution | [概率 5](02-probability.md#ch05) |
| 40 | 离散分布总结表「数学符号」一列错位 | 伯努利 $B(1,p)$、几何 $G(p)$、二项 $B(n,p)$、泊松 $P(\lambda)$ | [概率 4](02-probability.md#ch04) |
| 41 | 均匀分布方差 $\frac{b-a)^2}{12}$ | $\frac{(b-a)^2}{12}$ | [概率 5](02-probability.md#ch05) |
| 44 | 熵 $=\sum P(x_i)\frac{1}{\log P(x_i)}$ | $\sum P(x_i)\log\frac{1}{P(x_i)}$；课件写法会得到负数 | [信息论 1](03-information-theory.md#ch01) |
| 54 | 「沿梯度方向迭代求解误差的收敛速度最快」 | 沿**负**梯度方向，函数值在当前点附近下降最快；不代表整体收敛最快 | [最优化 3](04-optimization.md#ch03) |
