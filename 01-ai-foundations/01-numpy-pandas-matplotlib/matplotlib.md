# Matplotlib 与 Seaborn 复习笔记

[01 · NumPy、Pandas 与 Matplotlib](README.md) ｜ [NumPy](numpy.md) ｜ [Pandas](pandas.md) ｜ **Matplotlib 与 Seaborn**

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：速查表 → 最小代码 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错，**Tip** 是延伸；📝 是自己练习时踩过的坑
> - 示例适用 Matplotlib 3.11、Seaborn 0.13；易错里提到“课程”的，是课程 notebook 的写法在新版本下的问题
> - 课程用随机生成的数据演示，这里换成了 `data/nba.csv` 的真实数据，文中的图都由所在章节的代码生成；notebook 和数据在 [code/](code/README.md)

<a id="toc"></a>

| # | 章节 | 复习时先回答 |
| :-: | --- | --- |
| 1 | [🖼️ Figure、Axes 与 Seaborn](#ch01) | 一张图里有两个子图，`plt.title("…")` 加到了哪个子图上？ |
| 2 | [📊 一个数值变量的分布](#ch02) | 箱线图外面的小圆圈是什么，怎么去掉？ |
| 3 | [🏷️ 类别数据](#ch03) | `sns.barplot` 的柱子高度是个数还是平均值？ |
| 4 | [🔗 两个数值变量的关系](#ch04) | 几百个点叠在一起看不清哪里最密，有哪几种画法？ |
| 5 | [🧮 多个变量](#ch05) | 相关系数为 0，就说明两个变量没有关系吗？ |
| 6 | [🎻 按类别比较数值](#ch06) | 小提琴图为什么会画出负的薪资？ |

**先选图**：想清楚图要回答什么问题，再选图表类型。

| 要回答的问题 | 图表 | Seaborn 函数 | 章节 |
| --- | --- | --- | --- |
| 某个值随时间（轮次）怎么变化 | 折线图 | `ax.plot` / `sns.lineplot` | [1](#ch01) |
| 一个数值变量怎么分布 | 直方图、箱线图、密度图 | `histplot` / `boxplot` / `kdeplot` | [2](#ch02) |
| 每个类别有多少、占比多少 | 柱形图、饼图 | `countplot` / `barplot` / `ax.pie` | [3](#ch03) |
| 两个数值变量有什么关系 | 散点图、六边形分箱、等高线图 | `scatterplot` / `jointplot` / `kdeplot` | [4](#ch04) |
| 多个数值变量两两之间的关系 | 相关系数热力图、成对图 | `heatmap` / `pairplot` | [5](#ch05) |
| 不同类别的数值分布有什么不同 | 分组箱线图、小提琴图 | `boxplot` / `violinplot` | [6](#ch06) |

本篇所有代码都在 [code/course/](code/course/) 目录下运行，先执行下面的准备代码：设置主题和中文字体，读取数据，把身高、体重、薪资换成常用单位，并把五个位置归成三类。

```python
# 准备
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 主题、配色和中文字体一起设置（Windows 把字体换成 "Microsoft YaHei"）
sns.set_theme(style="whitegrid", palette="colorblind", font="PingFang SC",
              rc={"axes.unicode_minus": False})

nba = pd.read_csv("data/nba.csv").dropna(subset=["Name"])       # 去掉文件末尾的空行
feet_inch = nba["Height"].str.split("-", expand=True).astype(int)  # "6-10" → 6 和 10
nba["height"] = (feet_inch[0] * 12 + feet_inch[1]) * 2.54       # 英尺-英寸 → 厘米
nba["weight"] = nba["Weight"] * 0.4536                           # 磅 → 千克
nba["salary"] = nba["Salary"] / 1e6                              # 美元 → 百万美元
ROLES = ["后卫", "前锋", "中锋"]
role = nba["Position"].map({"PG": "后卫", "SG": "后卫", "SF": "前锋", "PF": "前锋", "C": "中锋"})
nba["role"] = pd.Categorical(role, categories=ROLES)             # 固定类别顺序，所有图都按它排列、配色
print(nba[["Name", "role", "Age", "height", "weight", "salary"]].head(3).round(1))
```

```text
            Name role   Age  height  weight  salary
0  Avery Bradley   后卫  25.0   188.0    81.6     7.7
1    Jae Crowder   前锋  25.0   198.1   106.6     6.8
2   John Holland   后卫  27.0   195.6    93.0     NaN
```

---

<a id="ch01"></a>

## 🖼️ 1. Figure、Axes 与 Seaborn

> [!NOTE]
> **读法**：一张图（Figure）里可以有多个子图（Axes），每个子图有自己的坐标轴、标题和图例。先用 `plt.subplots` 拿到 `fig` 和 `ax`，之后的画图和设置都在 `ax` 上调用。

| 写法 | 作用 |
| --- | --- |
| `fig, ax = plt.subplots(figsize=(8, 4))` | 一张图、一个子图；`figsize` 是宽和高，单位英寸 |
| `fig, axes = plt.subplots(1, 3)` | 1 行 3 列子图，`axes` 是数组：`axes[0]`；两行时是 `axes[1, 2]`，遍历用 `axes.flat` |
| `ax.plot(x, y, label="训练集")` | 折线；`marker="o"` 加点，`linestyle="--"` 虚线，`color=` 颜色 |
| `ax.scatter` / `ax.bar` / `ax.barh` / `ax.hist` / `ax.pie` | 散点 / 柱形 / 横向柱形 / 直方图 / 饼图 |
| `ax.set(title=, xlabel=, ylabel=, xlim=, ylim=)` | 一次设置标题、坐标轴名称和范围；也可以分开写 `ax.set_title(…)` |
| `ax.legend()` | 显示图例，内容来自画图时传的 `label=` |
| `ax.axvline(x)` / `ax.axhline(y)` / `ax.annotate(…)` | 竖线 / 横线 / 带箭头的文字标注 |
| `ax.set_yscale("log")` | 对数坐标，数值跨好几个数量级时用 |
| `fig.tight_layout()` | 自动调整子图间距，防止文字重叠 |
| `fig.savefig("a.png", dpi=150, bbox_inches="tight")` | 保存图片，要写在 `plt.show()` 之前 |
| `plt.show()` | 显示图片；Notebook 里每个单元格最后会自动显示 |
| `plt.plot(…)` / `plt.title(…)` / `plt.xlabel(…)` | 简写，作用在**当前子图**上（最后创建的那个） |

Seaborn 是基于 Matplotlib 的统计图库：传入 DataFrame 和列名，它会自动分组、统计、配色和加图例，画出来的还是 Matplotlib 的图。

| Seaborn | 说明 |
| --- | --- |
| `sns.set_theme(style=, palette=, font=)` | 全局主题：背景网格、配色、字体 |
| `data=nba, x="Age", y="salary"` | 传 DataFrame 和列名 |
| `hue="role"` | 按某列分组，用颜色区分，自动加图例 |
| `order=` / `hue_order=` | 类别的排列顺序，默认按数据里出现的先后 |
| 子图级函数：`histplot`、`kdeplot`、`boxplot`、`violinplot`、`countplot`、`barplot`、`scatterplot`、`heatmap` | 传 `ax=axes[0]` 画在指定子图上，返回这个 Axes，可以继续 `ax.set(…)` |
| 整图级函数：`jointplot`、`pairplot`（还有 `displot`、`catplot`、`relplot`） | 自己新建一整张图，不能放进 `subplots`；返回 Grid 对象，用 `g.figure` 拿到图 |

下面是训练模型时最常画的图：训练集和验证集的损失随轮次变化。数据是模拟的。

<!-- fig: assets/mpl-training-curve.png -->
```python
rng = np.random.default_rng(0)
epochs = np.arange(1, 31)
decay = 2.0 * np.exp(-epochs / 8)
train_loss = decay + 0.30 + rng.normal(0, 0.02, 30)
val_loss = decay + 0.45 + 0.01 * np.maximum(epochs - 12, 0) ** 1.5 + rng.normal(0, 0.02, 30)
best = epochs[np.argmin(val_loss)]                  # 验证损失最低的轮次
print(best)                                         # → 16

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(epochs, train_loss, label="训练集")
ax.plot(epochs, val_loss, label="验证集")
ax.axvline(best, color="gray", linestyle="--")
ax.annotate(f"第 {best} 轮验证损失最低，之后开始过拟合", xy=(best, val_loss.min()),
            xytext=(best + 1, 1.6), arrowprops={"arrowstyle": "->", "color": "black"})
ax.set(title="训练曲线（模拟数据）", xlabel="轮次", ylabel="损失")
ax.legend()
fig.tight_layout()
plt.show()
```

![训练曲线：训练集损失一直下降；验证集损失在第 16 轮最低，之后回升，图上用虚线和箭头标出了这一轮](assets/mpl-training-curve.png)

> [!WARNING]
> - `plt.subplots(1, 3)` 返回的 `axes` 是 NumPy 数组，`axes.set_title(…)` 报 `AttributeError: 'numpy.ndarray' object has no attribute 'set_title'`，要写 `axes[0].set_title(…)`。
> - 有多个子图时，`plt.title`、`plt.xlabel` 只作用在当前子图上，结果常常加错位置（见读代码题）。多子图一律用 `ax.set_…`。
> - `savefig` 写在 `plt.show()` 后面，脚本里存下来的是空白图片：显示之后这张图就关闭了。
> - 中文显示成方框：默认字体没有中文。`sns.set_theme()` 会把字体重置成默认值，所以中文字体要通过 `set_theme(font=…)` 设置，或者在 `set_theme` 之后再设 `plt.rcParams["font.family"]`。
> - 负号显示成方框：有些中文字体（比如 Windows 的 SimHei）没有数学负号，加 `rc={"axes.unicode_minus": False}`。
> - 画线时没传 `label=` 就调用 `ax.legend()`，会提示 `No artists with labels found to put in legend`，图例是空的。
> - Seaborn 主题下，`annotate` 的箭头默认是白色的，在白底上看不见，要在 `arrowprops` 里指定 `"color"`。

🧪 **读代码题**：两行分别打印什么？

```python
fig, axes = plt.subplots(1, 2)
axes[0].plot([1, 2, 3], [3, 1, 2])
plt.title("左图")
print(repr(axes[0].get_title()), repr(axes[1].get_title()))
print(axes.shape)
plt.close(fig)
```

<details><summary>💡 看答案</summary>

```text
'' '左图'
(2,)
```

`plt.subplots` 创建完以后，当前子图是最后一个 `axes[1]`；`axes[0].plot` 不会改变当前子图，所以标题加到了右边的子图上。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch02"></a>

## 📊 2. 一个数值变量的分布

> [!NOTE]
> **读法**：看数据集中在哪里（中位数）、分散程度、是否对称、有没有特别大或特别小的值。

| 图 | 写法 | 关键参数 |
| --- | --- | --- |
| 直方图 | `sns.histplot(data=, x=)` | `bins=` 箱数，`binwidth=` 箱宽，`discrete=True` 每个整数一箱，`stat="density"` 纵轴改成密度，`kde=True` 叠加密度曲线 |
| 箱线图 | `sns.boxplot(data=, x=)` | 箱子是 Q1~Q3，中线是中位数；须线延伸到 1.5×IQR 以内最远的点，超出的叫离群点，默认每个画成一个空心小圆圈（IQR = Q3 - Q1）。`whis=` 改 1.5 这个倍数，`showfliers=False` 不画离群点，`width=` 箱子宽度，`color=` 填充色，`linecolor=` 线条颜色（包括中位数线） |
| 密度图 | `sns.kdeplot(data=, x=)` | `bw_adjust=` 平滑程度（小于 1 更细致，大于 1 更平滑），`fill=True` 填充曲线下方，`cut=` 曲线超出数据范围多远 |

<!-- fig: assets/mpl-distribution.png -->
```python
print(round(nba["salary"].median(), 2), round(nba["salary"].mean(), 2))   # → 2.84 4.84
q1, q3 = nba["salary"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)                              # 须线最远到这里，超过的是离群点
print(round(upper, 2), (nba["salary"] > upper).sum())     # → 14.68 35

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
sns.histplot(data=nba, x="height", binwidth=2.54, kde=True, ax=axes[0])
axes[0].set(title="直方图：身高", xlabel="身高（cm）", ylabel="人数")
sns.boxplot(data=nba, x="salary", width=0.5, ax=axes[1],
            color="lightblue", linecolor="black",   # 浅色箱子、黑色线条，中位数线才看得清
            showfliers=False)                       # 不画离群点（默认每个画成一个小圆圈）
axes[1].set(title="箱线图：薪资（不画离群点）", xlabel="薪资（百万美元）")
sns.kdeplot(data=nba, x="Age", bw_adjust=0.5, fill=True, ax=axes[2])
axes[2].set(title="密度图：年龄", xlabel="年龄", ylabel="密度")
fig.tight_layout()
plt.show()
```

![三个子图：身高直方图大致对称，集中在 200 cm 附近；薪资箱线图是浅蓝色的箱子，箱子里的黑线是中位数，约 284 万美元，偏向箱子左边；右须线延伸到约 1426 万，比左须线长得多，须线外没有画离群点；年龄密度图在 24 岁左右最高，向右拖尾](assets/mpl-distribution.png)

薪资是右偏的：少数高薪球员把平均数（484 万）拉到了中位数（284 万）上面。箱线图上也看得出来：中位数线偏向箱子左边，右须线比左须线长得多。薪资超过 Q3 + 1.5×IQR（约 1468 万）的 35 人是离群点，Seaborn 默认每人画一个空心小圆圈，在须线右边排成一串；这里加了 `showfliers=False`，不画这些圆圈。

> [!WARNING]
> - 箱数会改变直方图的形状。身高按英寸记录，相邻两个值差 2.54 cm；箱宽比这个小时，有的箱子落不到任何值，直方图变成一根有一根没有的梳子状。这时把 `binwidth` 设成 2.54（正好一英寸）；数据本身是整数（比如直接用英寸）时，也可以用 `discrete=True`。
> - `kde=True` 和 `stat="count"`（默认）同时用时，Seaborn 会把密度曲线缩放到人数的尺度；要比较两组人数不同的分布，用 `stat="density"`。
> - 课程里的 `shade=True` 已弃用，改成 `fill=True`（现在会给出 FutureWarning，Seaborn 0.14 起报错）。
> - 密度曲线会延伸到数据范围之外：年龄、薪资这类有下限的数据，曲线会越过下限。用 `cut=0` 截在数据范围内。
> - 课程把 `cut` 解释成“以标准差为单位”，实际单位是平滑带宽（bandwidth）。
> - 箱线图的线条颜色默认按填充色自动算，填充色越深，线也越深。这里的 `colorblind` 调色板颜色很深，深灰色的中位数线落在深色箱子上几乎看不见，而中位数正是箱线图里最重要的那条线。所以上面用浅色填充（`color="lightblue"`）、黑色线条（`linecolor="black"`）；分组画时用 `palette="pastel"`（[第 6 章](#ch06)）。
> - `showfliers=False` 只是不画离群点，数据还在，平均数照样被它们拉高。坐标轴也只画到须线末端（这里横轴到 15 左右，画离群点时到 25），图上既看不出最高薪资，也看不出须线外还有 35 个人。所以上面在标题里注明了“不画离群点”，须线外的人数用代码算出来。

🧪 **读代码题**：画这组数的箱线图，箱子的下边、中线、上边分别在哪？哪个点会画成小圆圈？

```python
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 30])
q1, median, q3 = np.quantile(x, [0.25, 0.5, 0.75])
iqr = q3 - q1
print(q1, median, q3)
print(x[(x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)])
print(round(x.mean(), 2))
```

<details><summary>💡 看答案</summary>

```text
3.0 5.0 7.0
[30]
7.33
```

箱子从 3 到 7，中线是 5。上限是 7 + 1.5 × 4 = 13，上须线画到 13 以内最大的 8，30 是离群点，默认画成一个小圆圈。平均数 7.33 被 30 拉高，中位数不受影响，这就是薪资的平均数比中位数大的原因。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch03"></a>

## 🏷️ 3. 类别数据

> [!NOTE]
> **读法**：先分清要画的是**个数**还是某个数值的**平均值**，两者用不同的函数。

| 图 | 写法 | 柱子高度 |
| --- | --- | --- |
| 计数柱形图 | `sns.countplot(data=, x="Position", order=[…])` | 每个类别的行数 |
| 均值柱形图 | `sns.barplot(data=, x="role", y="salary", errorbar=("ci", 95))` | 每个类别的**平均值**，加误差线；`errorbar="sd"` 改成标准差，`None` 不画 |
| 饼图 | `ax.pie(values, labels=, autopct="%.1f%%", startangle=90)` | 各部分占整体的比例；`explode=` 让某块突出 |
| 柱子上标数字 | `ax.bar_label(ax.containers[0])` | 把每根柱子的值写在柱顶 |

<!-- fig: assets/mpl-category.png -->
```python
print(nba["Position"].value_counts().to_dict())   # → {'SG': 102, 'PF': 100, 'PG': 92, 'SF': 85, 'C': 78}

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
sns.countplot(data=nba, x="Position", order=["PG", "SG", "SF", "PF", "C"], ax=axes[0])
axes[0].bar_label(axes[0].containers[0])
axes[0].set(title="计数：各位置人数", xlabel="位置", ylabel="人数")
sns.barplot(data=nba, x="role", y="salary", ax=axes[1])
axes[1].set(title="平均值：各类球员的平均薪资", xlabel="", ylabel="平均薪资（百万美元）")
counts = nba["role"].value_counts(sort=False)       # 按 ROLES 的顺序
axes[2].pie(counts, labels=counts.index, autopct="%.1f%%", startangle=90,
            counterclock=False, wedgeprops={"edgecolor": "white"})
axes[2].set_title("占比：各类球员")
fig.tight_layout()
plt.show()
```

![三个子图：五个位置的人数在 78 到 102 之间；三类球员的平均薪资都在 400 万到 600 万美元之间，中锋最高，误差线有重叠；饼图中后卫和前锋各占约 40%，中锋约 17%](assets/mpl-category.png)

> [!WARNING]
> - `barplot` 的柱子高度是平均值，不是个数；数个数用 `countplot`，或者 `s.value_counts().plot.bar()`。
> - 误差线默认是 95% 置信区间：表示平均值估计得有多准，不是数据的范围。两组的误差线重叠很多时，不能说两组的平均值有差别。
> - 课程里的 `ci="sd"` 已弃用，改成 `errorbar="sd"`。
> - 课程里只传 `palette` 不传 `hue` 也已弃用。想让每根柱子颜色不同，写 `hue="role"`（x 和 hue 是同一列时不会显示图例）；一般同一种颜色就够了，横轴标签已经说明了类别。
> - 饼图只适合看占整体多少。类别多于五六个，或者要比较哪个大，用柱形图更容易看出差别。
> - 平均值会掩盖分布：薪资右偏，平均数比中位数大很多。比较分布用第 6 章的箱线图或小提琴图。

🧪 **读代码题**：两个子图的柱子高度分别是多少？

```python
t = pd.DataFrame({"g": ["A", "A", "B"], "v": [10, 30, 50]})
fig, axes = plt.subplots(1, 2)
sns.barplot(data=t, x="g", y="v", errorbar=None, ax=axes[0])
sns.countplot(data=t, x="g", ax=axes[1])
print(axes[0].containers[0].datavalues)
print(axes[1].containers[0].datavalues)
plt.close(fig)
```

<details><summary>💡 看答案</summary>

```text
[20. 50.]
[2. 1.]
```

`barplot` 画 A 组的平均值 (10 + 30) ÷ 2 = 20 和 B 组的 50；`countplot` 画行数：A 有 2 行，B 有 1 行。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch04"></a>

## 🔗 4. 两个数值变量的关系

> [!NOTE]
> **读法**：先看整体趋势（一个变大，另一个是变大还是变小），再看点集中在哪里、有没有离群的点。

| 图 | 写法 | 适合 |
| --- | --- | --- |
| 散点图 | `sns.scatterplot(data=, x=, y=, hue=, alpha=0.5)` | 点不太多时；`alpha` 设透明度，`style=` 按类别换点的形状 |
| 六边形分箱 | `ax.hexbin(x, y, gridsize=15, cmap="Blues", mincnt=1)` | 点很多、互相重叠时，按格子里的点数上色；`mincnt=1` 不画空格子 |
| 等高线图 | `sns.kdeplot(data=, x=, y=, fill=True, cmap="Blues", levels=10)` | 看点最密集的区域；`thresh=` 不画密度很低的部分 |
| 带边缘分布 | `sns.jointplot(data=, x=, y=, kind="hex")` | 整图级函数：中间是两变量的图，上方和右侧是各自的分布；`kind` 可选 `scatter`、`hex`、`kde`、`reg` |

<!-- fig: assets/mpl-relation.png -->
```python
print(round(nba["height"].corr(nba["weight"]), 2), nba["height"].nunique())   # → 0.83 18

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True, sharey=True)
sns.scatterplot(data=nba, x="height", y="weight", hue="role", alpha=0.6, ax=axes[0])
axes[0].legend(title="类别")                         # 图例标题默认是列名 role
axes[0].set(title="散点图：按类别上色")
hb = axes[1].hexbin(nba["height"], nba["weight"], gridsize=15, cmap="Blues", mincnt=1)
fig.colorbar(hb, ax=axes[1], label="人数")
axes[1].set(title="六边形分箱：格子越深人越多")
sns.kdeplot(data=nba, x="height", y="weight", fill=True, cmap="Blues", levels=10, thresh=0.05, ax=axes[2])
axes[2].set(title="等高线图：点最密集的区域")
for ax in axes:
    ax.set(xlabel="身高（cm）", ylabel="体重（kg）")
fig.tight_layout()
plt.show()
```

![三个子图都是身高和体重：散点图中两者明显正相关，后卫偏矮偏轻、中锋偏高偏重，点排成一条条竖线；六边形分箱和等高线图显示球员最集中在身高 200 到 210 cm、体重 100 到 110 kg](assets/mpl-relation.png)

身高只有 18 种取值，散点图上的点排成了一条条竖线，同一位置叠了很多人。六边形分箱和等高线图能看出点最密集的地方。

> [!WARNING]
> - 点叠在一起时，散点图看不出哪里最密集：调低 `alpha`，或者改用六边形分箱、等高线图。
> - 密度只有从低到高一个方向，用单色渐变的色图（如 `"Blues"`）。课程里用的 `"coolwarm"` 两头颜色不同，叫发散色图，适合有中间点的数据，比如相关系数（第 5 章）。
> - 课程里等高线图的 `shade=True` 改成 `fill=True`，`n_levels=` 改成 `levels=`。
> - `jointplot`、`pairplot` 是整图级函数，传 `ax=` 没有用，也不能放进 `plt.subplots` 的子图里（见读代码题）。
> - 不同子图要比较时，用 `sharex=True, sharey=True` 统一坐标范围。

🧪 **读代码题**：两行分别打印什么？

```python
t = pd.DataFrame({"x": [1, 2, 3], "y": [3, 1, 2]})
fig, ax = plt.subplots()
a = sns.scatterplot(data=t, x="x", y="y", ax=ax)
g = sns.jointplot(data=t, x="x", y="y")
print(type(a).__name__, a is ax)
print(type(g).__name__, len(g.figure.axes), g.figure is fig)
plt.close("all")
```

<details><summary>💡 看答案</summary>

```text
Axes True
JointGrid 3 False
```

`scatterplot` 是子图级函数，画在传入的 `ax` 上并返回它。`jointplot` 是整图级函数，自己新建了一张图，里面有 3 个子图：中间的散点图，加上上方和右侧的两个分布图。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch05"></a>

## 🧮 5. 多个变量

> [!NOTE]
> **读法**：热力图一次看所有变量两两之间的相关系数；成对图把每两个变量都画成散点图，对角线上画每个变量自己的分布。

| 写法 | 作用 |
| --- | --- |
| `df[cols].corr()` | 相关系数矩阵，值在 -1 到 1 之间：1 完全正相关，-1 完全负相关，0 没有**线性**关系 |
| `sns.heatmap(corr, annot=True, fmt=".2f")` | `annot` 在格子里写数值，`fmt` 是数值格式 |
| `cmap="coolwarm", vmin=-1, vmax=1, center=0` | 发散色图并固定范围，0 对应中间的浅色 |
| `xticklabels=` / `yticklabels=` | 坐标轴上显示的名字 |
| `sns.pairplot(df, hue=, corner=True, diag_kind="kde")` | 成对图：`corner=True` 只画左下半边，`diag_kind` 是对角线上的图，`vars=` 指定变量 |

<!-- fig: assets/mpl-heatmap.png -->
```python
cols = ["Age", "height", "weight", "salary", "Number"]
names = ["年龄", "身高", "体重", "薪资", "球衣号码"]
corr = nba[cols].corr()
print(corr.round(2).loc["height", "weight"], corr.round(2).loc["Age", "salary"])   # → 0.83 0.21

fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0,
            square=True, linewidths=0.5, xticklabels=names, yticklabels=names, ax=ax)
ax.set_title("相关系数热力图")
plt.show()
```

![相关系数热力图：身高和体重 0.83，颜色最深；年龄和薪资 0.21；其他大多在 -0.11 到 0.26 之间，接近中间的浅色](assets/mpl-heatmap.png)

<!-- fig: assets/mpl-pairplot.png -->
```python
show = nba[["Age", "height", "weight", "salary", "role"]].rename(
    columns={"Age": "年龄", "height": "身高", "weight": "体重", "salary": "薪资", "role": "类别"})
g = sns.pairplot(show, hue="类别", corner=True, diag_kind="kde", height=2.2,
                 plot_kws={"alpha": 0.5, "s": 15})
g.figure.suptitle("成对图：四个数值变量两两之间的关系", y=1.02)
plt.show()
```

![成对图：左下三角是四个变量两两的散点图，对角线是三类球员各自的密度曲线；身高、体重两图中中锋明显偏高偏重，薪资与其他变量的关系不明显](assets/mpl-pairplot.png)

> [!WARNING]
> - `corr()` 只能算数值列：表里有文本列时，pandas 3 报 `ValueError: could not convert string to float`。先选出数值列，或者传 `numeric_only=True`。
> - 相关系数只衡量**线性**关系：x 和 x² 完全由 x 决定，相关系数却是 0（见读代码题）。只看数字不够，要配合散点图。
> - 相关不等于因果：年龄和薪资正相关，可能是因为老将合同更大，不能说年龄越大薪资就越高。
> - 热力图不固定 `vmin`、`vmax`，颜色范围会跟着数据变，0.2 也可能显示成很深的颜色。
> - 成对图的子图个数是变量个数的平方，变量多了又慢又挤，先挑出关心的几个变量。
> - 课程里的 `pair_plot.fig` 是旧的属性名，文档里已标为弃用，用 `.figure`。

🧪 **读代码题**：两个相关系数分别是多少？

```python
x = np.linspace(-3, 3, 7)
t = pd.DataFrame({"x": x, "x2": x ** 2, "neg": 1 - 2 * x})
print(round(t["x"].corr(t["neg"]), 2))
print(round(abs(t["x"].corr(t["x2"])), 2))
```

<details><summary>💡 看答案</summary>

```text
-1.0
0.0
```

`neg` 是 `x` 的线性函数，斜率为负，相关系数是 -1。`x2` 也完全由 `x` 决定，但关系是 U 形的，左半边下降、右半边上升，线性相关正好抵消，相关系数是 0。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch06"></a>

## 🎻 6. 按类别比较数值

> [!NOTE]
> **读法**：每个类别画一个分布，并排比较中位数、分散程度和形状。

| 图 | 写法 | 能看出 |
| --- | --- | --- |
| 分组箱线图 | `sns.boxplot(data=, x="role", y="salary", hue="role", dodge=False)` | 中位数和四分位数，默认还画离群点（`showfliers=False` 不画，见[第 2 章](#ch02)）；`hue` 和 `x` 用同一列，每个类别一种颜色 |
| 小提琴图 | `sns.violinplot(data=, x="role", y="salary", hue="role", dodge=False, inner="box", cut=0)` | 分布的形状，比如有没有两个峰；`inner="box"` 在里面画一个小箱线图：粗线是箱子，细线是须线，白色短横线是中位数（不画离群点） |
| 颜色 | `palette="pastel", linecolor="black"` | 浅色填充、黑色线条，中位数线才看得清（[第 2 章](#ch02)） |
| 小提琴宽度 | `density_norm="area"`（默认）/ `"count"` / `"width"` | 面积相同 / 面积和人数成正比 / 宽度相同 |
| 顺序 | `order=[…]`，或者把列转成有序的 `pd.Categorical` | 类别从左到右的顺序 |

<!-- fig: assets/mpl-box-violin.png -->
```python
print(nba.groupby("role")["salary"].agg(["count", "median", "mean"]).round(2))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))   # 不共用纵轴，否则箱线图也会跟着画到负数
sns.boxplot(data=nba, x="role", y="salary", hue="role", dodge=False, ax=axes[0],
            palette="pastel", linecolor="black",   # 同第 2 章：浅色箱子、黑色线条
            showfliers=False)                      # 同第 2 章：不画离群点
axes[0].set(title="箱线图（不画离群点）")
sns.violinplot(data=nba, x="role", y="salary", hue="role", dodge=False,
               palette="pastel", linecolor="black", inner="box", ax=axes[1])
axes[1].axhline(0, color="black", linewidth=1)
axes[1].set(title="小提琴图（默认）：画到了 0 以下")
sns.violinplot(data=nba, x="role", y="salary", hue="role", dodge=False,
               palette="pastel", linecolor="black", inner="box", cut=0, ax=axes[2])
axes[2].set(title="小提琴图（cut=0）")
for ax in axes:
    ax.set(xlabel="", ylabel="薪资（百万美元）")
fig.tight_layout()
plt.show()
```

```text
      count  median  mean
role
后卫      187    2.66  4.51
前锋      181    2.64  4.70
中锋       78    3.81  5.97
```

![三个子图比较后卫、前锋、中锋的薪资：箱线图中箱子里的黑线是中位数，三类都在 200 万到 400 万美元之间，中锋最高，箱子和上须线也最长，没有画离群点；默认的小提琴图底部延伸到了 0 以下；加 cut=0 后截在最低和最高薪资之间，顶部能看到箱线图没画出来的高薪](assets/mpl-box-violin.png)

> [!WARNING]
> - 小提琴图默认把密度曲线延伸到数据范围之外（`cut=2`，单位是带宽），薪资不可能是负数，图上却画到了 0 以下。用 `cut=0`。
> - 课程里的 `scale="width"` 已改名为 `density_norm="width"`。宽度统一以后，看不出哪个类别人多。
> - 类别默认按数据里出现的先后排列，每次读到的数据顺序不同，图就不同；用 `order=` 固定，或者像准备代码那样把列转成有序的 `Categorical`。
> - 同一个类别在所有图里用同一种颜色：散点图里后卫是蓝色，箱线图里也应该是蓝色。固定类别顺序就能做到。`pastel` 和准备代码里的 `colorblind` 都按蓝、橙、绿的顺序取色，只是更浅，换成浅色后类别和颜色仍然对得上。
> - `hue` 和 `x` 是同一个 `Categorical` 列时，箱子和小提琴会变窄、偏离刻度中心：Seaborn 判断要不要并排画时，把没出现过的组合（比如“后卫 × 中锋”）也算了进去，以为每个刻度要并排画 3 个。加 `dodge=False`。
> - 箱线图加了 `showfliers=False`（[第 2 章](#ch02)），纵轴只到 20 左右；小提琴图的轮廓用到了全部数据，`cut=0` 时一直画到最高的 2500 万。三个子图的纵轴范围不一样，比较前先看刻度。
> - `sharey=True` 让所有子图用同一个纵轴范围，方便比较高度（[第 4 章](#ch04)）；但默认的小提琴图画到了负数，共用纵轴的箱线图也会跟着显示到负数，看起来像薪资可以为负。所以上面的图没有共用纵轴。

🧪 **读代码题**：两个子图的横轴从左到右分别是什么？

```python
t = pd.DataFrame({"g": ["B", "A", "B", "C"], "v": [1, 2, 3, 4]})
fig, axes = plt.subplots(1, 2)
sns.boxplot(data=t, x="g", y="v", ax=axes[0])
sns.boxplot(data=t, x="g", y="v", order=["A", "B", "C"], ax=axes[1])
for ax in axes:
    print([label.get_text() for label in ax.get_xticklabels()])
plt.close(fig)
```

<details><summary>💡 看答案</summary>

```text
['B', 'A', 'C']
['A', 'B', 'C']
```

不传 `order` 时按数据里第一次出现的先后排列，B 在 A 前面。

</details>

> [!TIP]
> **延伸**：要交互（缩放、悬停看数值）的图，可以试试 Plotly；训练时实时看曲线，用 TensorBoard 或 Weights & Biases。

<p align="right"><a href="#toc">⬆ 回到目录</a></p>
