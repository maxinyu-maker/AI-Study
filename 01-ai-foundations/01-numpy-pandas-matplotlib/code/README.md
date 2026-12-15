# 原始代码

[NumPy](../numpy.md)、[Pandas](../pandas.md)、[Matplotlib 与 Seaborn](../matplotlib.md) 三篇笔记用到的原始材料。`course/` 是课程代码和数据，`practice/` 是自己跟着写的练习。

> [!NOTE]
> **脱敏**：除了这一处，其余内容原样复制。课程里出现的讲师名，连同它的拼音，统一换成了化名“王小明”（`wangxiaoming`），另一个示例名换成了“王小刚”。代码和运行输出一起改了：`learn_numpy.ipynb` 字符串反序一格的输出也换成了反序后的 `gnimoaixgnaw`。

| 文件 | 内容 | 对应笔记 |
| --- | --- | --- |
| [course/learn_numpy.ipynb](course/learn_numpy.ipynb) | 课程 notebook，带运行输出：创建、统计、形状变换、切片与拼接、筛选、运算与矩阵 | [NumPy](../numpy.md) |
| [course/learn_pandas.ipynb](course/learn_pandas.ipynb) | 课程 notebook，带运行输出：创建与查看、统计、索引、数据操作、缺失值、合并、画图、读写文件 | [Pandas](../pandas.md) |
| [course/learn_matplotlib.ipynb](course/learn_matplotlib.ipynb) | 课程 notebook，带图：直方图、箱线图、密度图、柱形图、饼图、热力图、散点图、六边形分箱、等高线图、成对图、小提琴图 | [Matplotlib 与 Seaborn](../matplotlib.md) |
| [course/data/nba.csv](course/data/nba.csv) | 2015–16 赛季 NBA 球员名单：姓名、球队、位置、年龄、身高、体重、学校、薪资，458 行 | [Pandas](../pandas.md)、[Matplotlib 与 Seaborn](../matplotlib.md) |
| [course/data/](course/data/) 里的 `Restaurant - *.csv` | 餐厅示例数据：两周的销售记录、顾客、菜品、满意度 | [Pandas 第 7 章](../pandas.md#ch07) |
| [course/data/sample_data.xlsx](course/data/sample_data.xlsx) | 读写 Excel 的示例：一个 sheet、5 种商品 | [Pandas 第 8 章](../pandas.md#ch08) |
| [course/imgs/pandas数据工程.jpeg](course/imgs/pandas数据工程.jpeg) | 课程配图：Pandas 数据处理流程（读取、查看、清洗、处理、聚合、排序合并、导出） | [Pandas](../pandas.md) |
| [practice/index.py](practice/index.py) | NumPy 练习：创建、随机数、文件读写、统计、形状变换、切片、拼接、重复与拆分、筛选（大部分代码是注释掉的） | [NumPy](../numpy.md) |
| [practice/data.txt](practice/data.txt) | `index.py` 里 `np.savetxt` 写出的文件 | [NumPy 第 1 章](../numpy.md#ch01) |

> [!WARNING]
> **运行前注意**
> - 在文件所在的目录里运行：notebook 读 `data/…`，`index.py` 读写 `data.txt`，用的都是相对路径。笔记里读 `data/nba.csv` 的代码也要在 `course/` 下运行。
> - 需要的包：`numpy`、`pandas`、`matplotlib`、`seaborn`，读写 Excel 还要 `openpyxl`。
> - 运行后 `course/` 里会多出几个文件：`data.npy`、`data.npz`（NumPy notebook），`data/nba_drop_na.csv`、`data/processed_data.xlsx`（Pandas notebook）。仓库里没有放这些生成文件。
> - `learn_numpy.ipynb` 有 8 格会报错。7 格是课程故意演示的错误（`reshape` 元素个数不对、`if` 判断数组、`squeeze` 长度不是 1、`resize` 被引用、`matmul` 维度不匹配）；`rng.uniform(low=0, high=1, (2, 3))` 那一格是课程写错了，报 `SyntaxError`（见 [NumPy 第 2 章](../numpy.md#ch02)）。
> - 用 pandas 3、Seaborn 0.13 运行时，课程代码会出现一些弃用警告（`inplace`、`shade`、`ci`、`scale` 等），不影响结果。新写法记在三篇笔记的 Warning 框里。
