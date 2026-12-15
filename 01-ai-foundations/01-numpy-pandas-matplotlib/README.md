# 01 · NumPy、Pandas 与 Matplotlib

处理数据的三件套：NumPy 做数组计算，Pandas 处理表格，Matplotlib（加上基于它的 Seaborn）画图。三者一脉相承：Pandas 的每一列底层是 NumPy 数组，Pandas 画图用的是 Matplotlib；PyTorch 张量的大部分操作也和 NumPy 写法一样。

> [!TIP]
> **复习方法：先回答各篇目录里的问题，答不上来再点进那一章。**
> - 每章四块：速查表 → 最小代码 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 代码示例都实际运行过，`# →` 后面就是输出；版本：NumPy 2.5、pandas 3.1、Matplotlib 3.11、Seaborn 0.13
> - 课程 notebook、数据和练习代码在 [code/](code/README.md)

| 笔记 | 章节 | 内容 |
| --- | --- | --- |
| [NumPy](numpy.md) | 8 章 | 创建数组、随机数、属性与统计（`axis`、`keepdims`）、形状变换、索引与切片（视图和副本）、拼接与拆分、筛选与排序、广播与矩阵乘法 |
| [Pandas](pandas.md) | 8 章 | DataFrame 与 Series、读取与查看、`loc` / `iloc` 与条件筛选、修改与转换（链式赋值）、缺失值与重复值、`groupby` 分组统计、`merge` 合并、写文件与画图 |
| [Matplotlib 与 Seaborn](matplotlib.md) | 6 章 | Figure 与 Axes、训练曲线、分布（直方图、箱线图、密度图）、类别（柱形图、饼图）、两变量关系（散点图、六边形分箱、等高线图）、热力图与成对图、箱线图与小提琴图 |

![用 NBA 球员数据画的身高和体重：散点图按后卫、前锋、中锋上色，六边形分箱和等高线图显示球员最集中在身高 200 到 210 cm、体重 100 到 110 kg](assets/mpl-relation.png)

<sub>Matplotlib 笔记第 4 章的图：同一份数据的三种画法。</sub>
