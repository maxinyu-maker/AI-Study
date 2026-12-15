# Pandas 复习笔记

[01 · NumPy、Pandas 与 Matplotlib](README.md) ｜ [NumPy](numpy.md) ｜ **Pandas** ｜ [Matplotlib 与 Seaborn](matplotlib.md)

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：速查表 → 最小代码 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错，**Tip** 是延伸；📝 是自己练习时踩过的坑
> - 代码里 `# →` 后面是输出，示例适用 pandas 3.x
> - 易错里提到“课程”的，是课程 notebook 的写法在新版本下的问题；notebook 和数据在 [code/](code/README.md)

<a id="toc"></a>

| # | 章节 | 复习时先回答 |
| :-: | --- | --- |
| 1 | [🧱 DataFrame 与 Series](#ch01) | `df["age"]` 和 `df[["age"]]` 分别得到什么？ |
| 2 | [📥 读取与查看](#ch02) | 刚读进来的表有几行几列、哪些列有缺失，用哪个方法一次看全？ |
| 3 | [🎯 选择行和列](#ch03) | `df.loc[0:2]` 和 `df.iloc[0:2]` 各取几行？ |
| 4 | [🛠️ 修改与转换](#ch04) | 为什么 `df[df["age"] > 30]["salary"] = 0` 改不了原表？ |
| 5 | [🧹 缺失值与重复值](#ch05) | 有缺失值时，`count()` 和 `len()` 哪个大？ |
| 6 | [📊 统计与分组](#ch06) | 每支球队的平均薪资怎么算？想把它写回每个球员那一行呢？ |
| 7 | [🔗 合并](#ch07) | 两张表按键合并后，为什么行数比两张表都多？ |
| 8 | [💾 写文件与画图](#ch08) | 保存成 CSV 再读回来，为什么多了一列 `Unnamed: 0`？ |

第 2 章和第 8 章读的是课程数据 `data/nba.csv`，代码要在 [code/course/](code/course/) 目录下运行，和课程 notebook 一样。其余各章用下面这张小表：从里面挑了 6 名球员，薪资换算成百万美元。每段代码都从这张原始表开始。

```python
# 准备
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "name":   ["Avery", "Jae", "John", "Al", "Kyle", "Raul"],
    "team":   ["Boston", "Boston", "Boston", "Atlanta", "Atlanta", "Utah"],
    "pos":    ["PG", "SF", "SG", "C", "SG", "PG"],
    "age":    [25, 25, 27, 30, 35, 24],
    "salary": [7.73, 6.80, np.nan, 12.00, 5.75, 0.90],   # 百万美元，John 的缺失
})
print(df)
```

```text
    name     team pos  age  salary
0  Avery   Boston  PG   25    7.73
1    Jae   Boston  SF   25    6.80
2   John   Boston  SG   27     NaN
3     Al  Atlanta   C   30   12.00
4   Kyle  Atlanta  SG   35    5.75
5   Raul     Utah  PG   24    0.90
```

---

<a id="ch01"></a>

## 🧱 1. DataFrame 与 Series

> [!NOTE]
> **读法**：DataFrame 是一张表，每一列是一个 Series；每一行都有一个行标签（index），默认是 0, 1, 2…

| 写法 | 说明 |
| --- | --- |
| `pd.DataFrame({"列名": [值, …]})` | 从字典创建，每个键是一列 |
| `pd.DataFrame([{"a": 1, "b": 2}, …])` | 从字典列表创建，每个字典是一行（读 JSON 数据时常见） |
| `pd.Series([90, 85], index=["王", "李"])` | 一列数据加上行标签 |
| `df.index` / `df.columns` | 行标签 / 列名 |
| `df["age"]` / `df[["name", "age"]]` | 一列，得到 Series / 多列，得到 DataFrame |
| `df.dtypes` | 每列的类型：`int64`、`float64`、`bool`、`str`（文本；pandas 2.x 显示 `object`） |
| `df.to_numpy()` / `df["age"].to_numpy()` | 转成 NumPy 数组 |

```python
print(df.shape)                                  # → (6, 5)
print(df.columns.tolist())                       # → ['name', 'team', 'pos', 'age', 'salary']
print(type(df["age"]).__name__, type(df[["age"]]).__name__)   # → Series DataFrame
print(df.dtypes.astype(str).tolist())            # → ['str', 'str', 'str', 'int64', 'float64']
print(df["age"].to_numpy() * 2)                  # → [50 50 54 60 70 48]

s = pd.Series([90, 85], index=["王", "李"])
print(s["李"])                                    # → 85
```

> [!WARNING]
> - `df["age"]` 是 Series，`df[["age"]]` 是只有一列的 DataFrame，后面能用的方法和打印出来的样子都不同。
> - `df.age` 也能取列，但列名有空格、和方法重名（比如列名叫 `count`）时不行。新增列只能写 `df["new"] = …`，写 `df.new = …` 不会新增列（pandas 会给出警告）。
> - 两个 Series 运算时**按行标签对齐**，不是按位置：标签对不上的位置得到 `NaN`（见读代码题）。
> - pandas 3 的文本列类型是 `str`，很多教程（包括 pandas 2.x 的输出）显示的是 `object`，指的是同一类列。

🧪 **读代码题**：打印什么？

```python
a = pd.Series([1, 2, 3], index=["x", "y", "z"])
b = pd.Series([10, 20, 30], index=["z", "y", "w"])
print(a + b)
```

<details><summary>💡 看答案</summary>

```text
w     NaN
x     NaN
y    22.0
z    13.0
dtype: float64
```

按标签相加：`y` 是 2 + 20，`z` 是 3 + 10；`w` 和 `x` 只有一边有，结果是 `NaN`。有了 `NaN`，整列变成 float。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch02"></a>

## 📥 2. 读取与查看

> [!NOTE]
> **读法**：拿到一个新文件，依次看形状、列名和类型、缺失情况、数值范围。

| 写法 | 作用 |
| --- | --- |
| `pd.read_csv("data/nba.csv")` | 读 CSV；常用参数 `sep=`、`encoding=`、`usecols=`、`dtype=`、`index_col=` |
| `pd.read_excel("a.xlsx", sheet_name="Sheet1")` | 读 Excel，要先装 `openpyxl`；`sheet_name=None` 一次读出所有 sheet |
| `pd.read_json("a.jsonl", lines=True)` | 读 JSON Lines（每行一条 JSON，大模型数据集常用） |
| `df.head(n)` / `df.tail(n)` / `df.sample(n)` | 前 n 行 / 后 n 行 / 随机 n 行，默认 5 行 |
| `df.shape` / `len(df)` | （行数, 列数） / 行数 |
| `df.info()` | 每列的非空数量和类型，**一次看全** |
| `df.describe()` | 数值列的个数、均值、标准差、最小值、四分位数、最大值；`include="all"` 带上文本列 |
| `df.isna().sum()` | 每列缺多少 |

```python
nba = pd.read_csv("data/nba.csv")
print(nba.shape)                                 # → (458, 9)
print(nba[["Name", "Team", "Age", "Salary"]].tail(2))
nba.info()
```

```text
(458, 9)
            Name       Team   Age    Salary
456  Jeff Withey  Utah Jazz  26.0  947276.0
457          NaN        NaN   NaN       NaN
<class 'pandas.DataFrame'>
RangeIndex: 458 entries, 0 to 457
Data columns (total 9 columns):
 #   Column    Non-Null Count  Dtype
---  ------    --------------  -----
 0   Name      457 non-null    str
 1   Team      457 non-null    str
 2   Number    457 non-null    float64
 3   Position  457 non-null    str
 4   Age       457 non-null    float64
 5   Height    457 non-null    str
 6   Weight    457 non-null    float64
 7   College   373 non-null    str
 8   Salary    446 non-null    float64
dtypes: float64(4), str(5)
memory usage: 32.3 KB
```

最后一行全是 `NaN`：文件最后一行只有一串逗号。所以总共 458 行，每列最多只有 457 个非空值；`College` 缺得最多。

```python
nba = pd.read_csv("data/nba.csv")
print(nba[["Age", "Weight"]].describe().round(1))
print(nba.isna().sum().to_dict())                # → {'Name': 1, 'Team': 1, 'Number': 1, 'Position': 1, 'Age': 1, 'Height': 1, 'Weight': 1, 'College': 85, 'Salary': 12}
```

```text
         Age  Weight
count  457.0   457.0
mean    26.9   221.5
std      4.4    26.4
min     19.0   161.0
25%     24.0   200.0
50%     26.0   220.0
75%     30.0   240.0
max     40.0   307.0
{'Name': 1, 'Team': 1, 'Number': 1, 'Position': 1, 'Age': 1, 'Height': 1, 'Weight': 1, 'College': 85, 'Salary': 12}
```

> [!WARNING]
> - 相对路径从**运行目录**算起：要在 `code/course/` 下运行，才能找到 `data/nba.csv`（见 [Python 笔记第 6 章](../00-python-env/README.md#ch06)）。
> - `read_csv` 会自动推断类型：编号 `007` 会变成整数 `7`。要保留原样，用 `dtype={"id": str}`。
> - 中文 CSV 读出乱码，多半是 GBK 编码，加 `encoding="gbk"`。
> - `df.info()` 直接打印并返回 `None`，写成 `print(df.info())` 会多打印一行 `None`。
> - 课程列表里的 `df.ix[]` 在 pandas 1.0 就删除了，用 `loc` / `iloc`。
> - `Height` 列是 `6-2` 这样的文本，`describe()` 不会统计它。要先转成数字（[Matplotlib 笔记](matplotlib.md)的准备代码里有转换方法）。

🧪 **读代码题**：两行分别打印什么？

```python
from io import StringIO

csv = "id,score\n007,90\n012,\n"
t = pd.read_csv(StringIO(csv))
print(t["id"].tolist(), t["score"].tolist())
print(t.dtypes.astype(str).tolist())
```

<details><summary>💡 看答案</summary>

```text
[7, 12] [90.0, nan]
['int64', 'float64']
```

`id` 被推断成整数，开头的 0 丢了。`score` 有一个空值，整数列里放不下 `NaN`，整列变成 float。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch03"></a>

## 🎯 3. 选择行和列

> [!NOTE]
> **读法**：`loc` 按**标签**取，`iloc` 按**位置**取。两种都先写行再写列，写法是 `[行, 列]`。

| 写法 | 取到什么 |
| --- | --- |
| `df.loc[0, "name"]` | 标签为 0 的行、`name` 列的值 |
| `df.loc[0:2, "name":"pos"]` | 标签切片**包含**终点：0、1、2 三行，`name` 到 `pos` 三列 |
| `df.iloc[0:2, 0:3]` | 位置切片**不含**终点：前 2 行、前 3 列 |
| `df.at[0, "name"]` / `df.iat[0, 0]` | 只取一个值，比 `loc` / `iloc` 快 |
| `df[df["age"] > 28]` | 布尔索引：保留条件为 `True` 的行 |
| `df[(df["age"] > 26) & (df["team"] == "Boston")]` | 多个条件用 `&`、`\|`、`~`，每个条件加括号 |
| `df[df["team"].isin(["Utah", "Atlanta"])]` | 值在列表里 |
| `df[df["name"].str.startswith("A")]` | 文本方法都在 `.str` 下面：`contains`、`lower`、`replace`、`split`… |
| `df.query("age > 26 and team == 'Boston'")` | 用字符串写条件，这里可以写 `and` |
| `df.loc[df["age"] > 28, "name"]` | 满足条件的行的某一列；**修改**也用这种写法（第 4 章） |

```python
print(df.loc[0, "name"], df.iloc[0, 0], df.at[0, "name"])      # → Avery Avery Avery
print(df.loc[0:2, "name"].tolist())                            # → ['Avery', 'Jae', 'John']（含 2）
print(df.iloc[0:2, 0].tolist())                                # → ['Avery', 'Jae']（不含 2）
print(df.loc[df["age"] > 28, "name"].tolist())                 # → ['Al', 'Kyle']
print(df[(df["team"] == "Boston") & (df["age"] > 25)]["name"].tolist())   # → ['John']
print(df[df["team"].isin(["Utah", "Atlanta"])].shape)          # → (3, 5)
print(df[df["name"].str.startswith("A")]["name"].tolist())     # → ['Avery', 'Al']
print(df.query("age < 26 and pos == 'PG'")["name"].tolist())   # → ['Avery', 'Raul']
```

> [!WARNING]
> - `loc` 的切片包含终点，`iloc` 不包含。
> - 筛选或排序以后，行标签不再是 0, 1, 2…：按位置取用 `iloc`，或者先 `reset_index(drop=True)` 重新编号（见读代码题）。
> - Series 的行标签是整数时，`s[0]` 按**标签**取，不是取第一个；取第一个要写 `s.iloc[0]`。
> - 多个条件写 `and` / `or` 报 `ValueError: The truth value of a Series is ambiguous`，和 NumPy 一样要用 `&` / `|` 并加括号。`query` 字符串里可以写 `and`。

🧪 **读代码题**：两行分别打印什么？

```python
by_age = df.sort_values("age", ascending=False)
print(by_age.index[:3].tolist())
print(by_age.iloc[0]["name"], by_age.loc[0, "name"])
```

<details><summary>💡 看答案</summary>

```text
[4, 3, 2]
Kyle Avery
```

排序会把行标签一起带走。`iloc[0]` 是排序后的第一行，也就是年龄最大的 Kyle；`loc[0]` 是原来标签为 0 的 Avery。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch04"></a>

## 🛠️ 4. 修改与转换

> [!NOTE]
> **读法**：大部分方法**返回新的表**，原表不变；要保留结果，就赋值回去：`df = df.drop(columns=["pos"])`。

| 写法 | 作用 |
| --- | --- |
| `df["bonus"] = df["salary"] * 0.1` | 新增或覆盖一列，整列运算，和 NumPy 一样逐个元素计算 |
| `df.loc[df["team"] == "Utah", "salary"] = 1.0` | 按条件修改：**一个** `loc` 里同时写行条件和列名 |
| `df.drop(columns=["pos"])` / `df.drop(index=[0, 1])` | 删除列 / 删除行 |
| `df.rename(columns={"salary": "wage"})` | 改列名 |
| `df.sort_values("salary", ascending=False)` | 排序；多列写 `by=["team", "age"]`，`ascending` 也可以传列表 |
| `df["age"].astype("float64")` | 转类型；有缺失值的列转整数要用 `"Int64"`（大写 I，可以存缺失值） |
| `df.set_index("name")` / `df.reset_index()` | 某一列变成行标签 / 行标签变回普通列（`drop=True` 直接丢掉） |
| `s.map({"PG": "控卫"})` | 按字典逐个转换，**字典里没有的值变成 `NaN`** |
| `s.replace({"PG": "控卫"})` | 只替换字典里有的值，其他保持原样；值要**完全相等**才替换 |
| `s.str.replace("Bos", "BOS")` | 替换文本里的一部分 |
| `s.apply(func)` / `df.apply(func, axis=1)` | 每个值 / 每一行调用一次函数；能用整列运算或 `.str` 时不用它（慢） |
| `pd.to_datetime(s)` | 文本转日期 |

```python
df["bonus"] = df["salary"] * 0.1                 # 新增一列
df.loc[df["team"] == "Utah", "salary"] = 1.0     # 按条件修改
print(df.columns.tolist())                       # → ['name', 'team', 'pos', 'age', 'salary', 'bonus']
print(df["salary"].tolist())                     # → [7.73, 6.8, nan, 12.0, 5.75, 1.0]
print(df.drop(columns=["bonus"]).shape, df.shape)   # → (6, 5) (6, 6)（drop 返回新表，原表不变）
print(df.sort_values("salary", ascending=False)["name"].tolist())   # → ['Al', 'Avery', 'Jae', 'Kyle', 'Raul', 'John']（缺失值排最后）
print(df.set_index("name").loc["Kyle", "age"])   # → 35
```

```python
print(df["pos"].map({"PG": "控卫", "C": "中锋"}).tolist())       # → ['控卫', nan, nan, '中锋', nan, '控卫']
print(df["pos"].replace({"PG": "控卫", "C": "中锋"}).tolist())   # → ['控卫', 'SF', 'SG', '中锋', 'SG', '控卫']
print(df["team"].replace("Bos", "BOS").tolist())                 # → ['Boston', 'Boston', 'Boston', 'Atlanta', 'Atlanta', 'Utah']
print(df["team"].str.replace("Bos", "BOS").tolist())             # → ['BOSton', 'BOSton', 'BOSton', 'Atlanta', 'Atlanta', 'Utah']
print(df["team"].str.upper().str[:3].tolist())                   # → ['BOS', 'BOS', 'BOS', 'ATL', 'ATL', 'UTA']
```

> [!WARNING]
> - 不要用 `inplace=True`：它返回 `None`，`df = df.dropna(inplace=True)` 之后 `df` 就是 `None`。pandas 3 里 `df["salary"].fillna(0, inplace=True)` 也改不了 `df`。统一写成 `df["salary"] = df["salary"].fillna(0)`。pandas 3 已经把 `dropna`、`drop`、`rename`、`sort_values` 等方法的 `inplace` 参数标为弃用，课程里 `dropna(subset=["Name"], inplace=True)` 会给出 `Pandas4Warning`。
> - 课程里 `df["Position"].map({"PG": "pg"})` 的注释是“转换为小写”，实际只有 `PG` 变了，其他位置全变成了 `NaN`。转小写用 `.str.lower()`，部分替换用 `replace`。
> - 课程标题写的是 `df.replace()`，代码用的是 `.str.replace()`。两者不同：`replace` 只换完全相等的值，`.str.replace` 换文本里的一部分（见上面第 3、4 行）。
> - `df.drop("pos")` 不写 `columns=`，会去找标签为 `"pos"` 的**行**，报 `KeyError`。
> - `astype("int64")` 遇到 `NaN` 报 `IntCastingNaNError`；转换时小数部分直接截断，不是四舍五入。课程的 `fillna(0).astype("int64")` 不报错，但把缺失的薪资当成了 0，后面算平均值会偏低。

🧪 **读代码题**：两行分别打印什么？

```python
a = df.copy()
a[a["age"] > 30]["salary"] = 0          # 先筛选，再给筛选结果的列赋值
b = df.copy()
b.loc[b["age"] > 30, "salary"] = 0      # 一个 loc 写完
print(a["salary"].tolist())
print(b["salary"].tolist())
```

<details><summary>💡 看答案</summary>

```text
[7.73, 6.8, nan, 12.0, 5.75, 0.9]
[7.73, 6.8, nan, 12.0, 0.0, 0.9]
```

`a[a["age"] > 30]` 先生成了一张新表，后面的赋值改的是这张临时表，`a` 没变。这叫链式赋值，pandas 3 里永远不生效，并给出 `ChainedAssignmentError` 警告（2.x 里给出 `SettingWithCopyWarning`，有时生效有时不生效）。只有 Kyle 超过 30 岁，所以 `b` 只改了一个值。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch05"></a>

## 🧹 5. 缺失值与重复值

> [!NOTE]
> **读法**：先数清楚每列缺多少，再决定删掉还是填充。

| 写法 | 作用 |
| --- | --- |
| `df.isna()` / `df.notna()` | 是否缺失（`isnull` / `notnull` 是别名） |
| `df.isna().sum()` | 每列缺多少 |
| `df.count()` / `len(df)` | 每列的**非缺失**个数 / 总行数 |
| `df.dropna()` | 删除有缺失值的行；`subset=["salary"]` 只看这些列；`how="all"` 整行都缺才删 |
| `df.fillna({"salary": 0, "pos": "未知"})` | 每列用不同的值填充 |
| `s.fillna(s.median())` / `s.fillna(s.mode()[0])` | 用中位数 / 众数填充 |
| `s.ffill()` / `s.bfill()` | 用前一个 / 后一个值填充，时间序列常用 |
| `df.duplicated(subset=["team"])` | 是否和**前面**某一行重复，第一次出现的是 `False` |
| `df.drop_duplicates(subset=["team"], keep="first")` | 去重；`keep="last"` 保留最后一次出现的 |

```python
print(df["salary"].isna().sum(), df["salary"].count(), len(df))   # → 1 5 6
print(round(df["salary"].mean(), 3))                    # → 6.636（自动跳过缺失值：33.18 ÷ 5）
print(round(df["salary"].fillna(0).mean(), 3))          # → 5.53（缺失当成 0，平均值被拉低）
print(df["salary"].fillna(df["salary"].median()).tolist())   # → [7.73, 6.8, 6.8, 12.0, 5.75, 0.9]
print(df.dropna().shape)                                # → (5, 5)
print(df.duplicated(subset=["team"]).tolist())          # → [False, True, True, False, True, False]
print(df.drop_duplicates(subset=["team"])["name"].tolist())  # → ['Avery', 'Al', 'Raul']
```

> [!WARNING]
> - `sum`、`mean` 这些统计方法会自动跳过缺失值。先 `fillna(0)` 再算，结果就变了。课程里 `df["Age"].fillna(0).agg("mean")` 得到 26.88，`describe()` 里的均值是 26.94：nba.csv 最后那行空行的年龄被当成了 0。
> - 判断缺失不能写 `== np.nan`，结果永远是 `False`，要用 `isna()`。
> - `dropna()` 不写 `subset`，只要某一列有缺失就删掉整行：课程里 nba 从 458 行删到了 364 行。
> - 整数列里有缺失值时，整列会变成 float（`NaN` 是 float）。

🧪 **读代码题**：两行分别打印什么？（课程里用了第一种写法）

```python
pos = pd.Series(["PG", None, "SF", None, "SF"])
print(pos.fillna(pos.mode()).tolist())
print(pos.fillna(pos.mode()[0]).tolist())
```

<details><summary>💡 看答案</summary>

```text
['PG', nan, 'SF', nan, 'SF']
['PG', 'SF', 'SF', 'SF', 'SF']
```

`mode()` 返回的是 Series（众数可能不止一个），这里是只有一个元素、标签为 0 的 `['SF']`。`fillna` 传入 Series 时按标签对齐，只能填标签 0 的位置，而那里本来就有值，所以什么都没填。取出第一个众数 `mode()[0]` 才对。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch06"></a>

## 📊 6. 统计与分组

> [!NOTE]
> **读法**：`groupby` 分三步：按某列的值**拆**成几组，每组**算**一个结果，再**合**成一张表。

| 写法 | 作用 |
| --- | --- |
| `df["salary"].sum()` / `mean()` / `median()` / `max()` / `std()` | 单列统计 |
| `df[["age", "salary"]].mean()` | 每列一个值（默认 `axis=0`）；`axis=1` 每行一个值 |
| `df["team"].value_counts()` | 每个值出现几次，从多到少排；`normalize=True` 得到占比 |
| `df["team"].nunique()` | 有几个不同的值 |
| `df["salary"].idxmax()` | 最大值所在行的标签 |
| `df.groupby("team")["salary"].mean()` | 每组一个结果，组名成为行标签；`as_index=False` 让组名保留为普通列 |
| `df.groupby("team")["age"].agg(["mean", "max"])` | 一列用多个函数 |
| `df.groupby("team").agg(players=("name", "count"), avg_salary=("salary", "mean"))` | 命名聚合：`新列名=(列, 函数)` |
| `df.groupby("team")["salary"].transform("mean")` | 结果和原表一样长，可以直接作为新列 |
| `df.groupby("team")["salary"].rank(ascending=False)` | 组内排名 |
| `df.groupby("team").get_group("Boston")` | 取出一组 |
| `df.pivot_table(values="salary", index="team", columns="pos", aggfunc="mean")` | 透视表，和 Excel 的一样 |

```python
print(df["salary"].max(), df["salary"].idxmax())             # → 12.0 3
print(df["team"].value_counts().to_dict())                   # → {'Boston': 3, 'Atlanta': 2, 'Utah': 1}
print(df.groupby("team")["age"].mean().round(1).to_dict())   # → {'Atlanta': 32.5, 'Boston': 25.7, 'Utah': 24.0}
print(df.groupby("team")["salary"].rank(ascending=False).tolist())   # → [1.0, 2.0, nan, 1.0, 2.0, 1.0]

summary = df.groupby("team").agg(players=("name", "count"), avg_salary=("salary", "mean"))
print(summary)
```

```text
12.0 3
{'Boston': 3, 'Atlanta': 2, 'Utah': 1}
{'Atlanta': 32.5, 'Boston': 25.7, 'Utah': 24.0}
[1.0, 2.0, nan, 1.0, 2.0, 1.0]
         players  avg_salary
team
Atlanta        2       8.875
Boston         3       7.265
Utah           1       0.900
```

```python
df["team_avg"] = df.groupby("team")["salary"].transform("mean")   # 每个球员所在球队的平均薪资
print(df[["name", "team", "salary", "team_avg"]])
```

```text
    name     team  salary  team_avg
0  Avery   Boston    7.73     7.265
1    Jae   Boston    6.80     7.265
2   John   Boston     NaN     7.265
3     Al  Atlanta   12.00     8.875
4   Kyle  Atlanta    5.75     8.875
5   Raul     Utah    0.90     0.900
```

> [!WARNING]
> - `groupby` 默认丢掉分组列为空的行（`dropna=True`），`value_counts()` 默认也不数缺失值，都可以传 `dropna=False`。
> - 课程里 `df.value_counts()` 是对整张表数“完全相同的行”，每行都只出现一次，没有意义；要对某一列用：`df["Team"].value_counts()`。
> - 表里有文本列时，pandas 3 里 `df.mean()` 报 `TypeError`，`df.sum()` 会把文本拼起来。先选出数值列，或者传 `numeric_only=True`。
> - `std()` 默认除以 n-1（样本标准差），NumPy 的 `np.std` 默认除以 n：`[1, 2, 3, 4]` 分别是 1.29 和 1.12。
> - 课程 `agg` 里用 `lambda` 算极差，结果列名是 `<lambda_0>`；用命名聚合可以自己起名：`age_range=("Age", lambda x: x.max() - x.min())`。
> - 想把每组的结果填回原表的每一行，用 `transform`；`groupby(...).mean()` 每组只有一行，行数对不上。

🧪 **读代码题**：三行分别打印什么？

```python
g = df.groupby("team")
print(g["salary"].count().to_dict())
print(g.size().to_dict())
print(g["salary"].mean().round(3).to_dict())
```

<details><summary>💡 看答案</summary>

```text
{'Atlanta': 2, 'Boston': 2, 'Utah': 1}
{'Atlanta': 2, 'Boston': 3, 'Utah': 1}
{'Atlanta': 8.875, 'Boston': 7.265, 'Utah': 0.9}
```

`count` 只数非缺失值，`size` 数行数。Boston 有 3 个人，但 John 的薪资缺失，平均值是 (7.73 + 6.80) ÷ 2。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch07"></a>

## 🔗 7. 合并

> [!NOTE]
> **读法**：上下或左右直接拼接用 `concat`；按某一列的值匹配用 `merge`，和 SQL 的 JOIN 一样。

| 写法 | 作用 |
| --- | --- |
| `pd.concat([a, b])` | 上下拼接，按列名对齐，缺的列补 `NaN`；`ignore_index=True` 重新编号；`keys=["w1", "w2"]` 标出每行来自哪张表 |
| `pd.concat([a, b], axis=1)` | 左右拼接，按行标签对齐 |
| `a.merge(b, on="key", how="inner")` | 按键匹配，`how` 决定保留哪些行 |
| `how="inner"` / `"left"` / `"right"` / `"outer"` | 两边都有的键 / 左表全部 / 右表全部 / 两边全部 |
| `left_on="customer", right_on="id"` | 两边的键列名不同 |
| `suffixes=("_w1", "_w2")` | 两边都有的非键列加后缀，默认是 `_x`、`_y` |
| `indicator=True` | 多一列 `_merge`，值是 `left_only` / `right_only` / `both` |
| `validate="many_to_one"` | 检查键是否唯一，不符合就报错 |
| `a.join(b)` | 按**行标签**左右合并 |

```python
sales = pd.DataFrame({"customer": [1, 2, 2, 3], "food_id": [10, 10, 20, 30]})
foods = pd.DataFrame({"food_id": [10, 20, 40],
                      "food": ["Sushi", "Taco", "Pizza"],
                      "price": [3.99, 2.99, 2.49]})
print(sales.merge(foods, on="food_id", how="left"))
print(len(sales.merge(foods, on="food_id")))                    # → 3
m = sales.merge(foods, on="food_id", how="outer", indicator=True)
print(m["_merge"].value_counts().to_dict())                     # → {'both': 3, 'left_only': 1, 'right_only': 1}
```

```text
   customer  food_id   food  price
0         1       10  Sushi   3.99
1         2       10  Sushi   3.99
2         2       20   Taco   2.99
3         3       30    NaN    NaN
3
{'both': 3, 'left_only': 1, 'right_only': 1}
```

`food_id=30` 在菜单里找不到，左连接保留这一行并填 `NaN`；内连接把它丢掉，只剩 3 行；外连接还会加上没人点过的 Pizza（`right_only`）。

```python
week1 = pd.DataFrame({"customer": [1, 2]})
week2 = pd.DataFrame({"customer": [3]})
print(pd.concat([week1, week2]).index.tolist())                     # → [0, 1, 0]
print(pd.concat([week1, week2], ignore_index=True).index.tolist())  # → [0, 1, 2]
```

> [!WARNING]
> - 两边的键都有重复时，每一对都会组合一次，行数可能暴增（见读代码题）。合并前检查键是否唯一，或者加 `validate=`。
> - 键的类型不一致（一边整数、一边文本）报 `ValueError: You are trying to merge on int64 and str columns`，先用 `astype` 统一类型。
> - `concat` 保留原来的行标签，结果里会有重复标签，`.loc[0]` 会取出好几行，所以常加 `ignore_index=True`。
> - 左连接没匹配上的行会填 `NaN`，整数列因此变成 float。
> - 课程里 `week1.join(satisfaction)` 是按行号对上的，前提是两张表的行顺序一致；有共同的键列时用 `merge` 更可靠。

🧪 **读代码题**：三种连接方式各得到几行？

```python
left = pd.DataFrame({"k": [1, 1, 2], "a": ["x", "y", "z"]})
right = pd.DataFrame({"k": [1, 1, 3], "b": ["p", "q", "r"]})
print(len(left.merge(right, on="k")))
print(len(left.merge(right, on="k", how="left")))
print(len(left.merge(right, on="k", how="outer")))
```

<details><summary>💡 看答案</summary>

```text
4
5
6
```

`k=1` 左边 2 行、右边 2 行，两两组合得到 4 行。左连接再加上没匹配到的 `k=2`，共 5 行；外连接再加上 `k=3`，共 6 行。

</details>

<p align="right"><a href="#toc">⬆ 回到目录</a></p>

---

<a id="ch08"></a>

## 💾 8. 写文件与画图

| 写法 | 作用 |
| --- | --- |
| `df.to_csv("out.csv", index=False)` | 写 CSV；不写 `index=False` 会多出一列行标签 |
| `df.to_csv("out.csv", index=False, encoding="utf-8-sig")` | 要用 Excel 打开带中文的 CSV 时用这个编码，否则乱码 |
| `df.to_excel("out.xlsx", sheet_name="明细", index=False)` | 写 Excel，需要 `openpyxl` |
| `with pd.ExcelWriter("out.xlsx") as w:` | 一个文件写多个 sheet，每个 `to_excel(w, sheet_name=…)` 写一个 |
| `df.to_json("out.jsonl", orient="records", lines=True, force_ascii=False)` | 每行一条 JSON；不加 `force_ascii=False`，中文会变成 `\uXXXX` |
| `df.to_parquet("out.parquet")` | 列式二进制格式，文件小、读得快、保留类型，需要 `pyarrow` |
| `df.plot.scatter(x=, y=)` / `df["Age"].plot.hist(bins=20)` / `df.hist(column="Age")` | pandas 自带的画图，底层是 Matplotlib，返回 Axes |

```python
with pd.ExcelWriter("players.xlsx") as writer:
    df.to_excel(writer, sheet_name="球员", index=False)
    df.groupby("team")["salary"].mean().to_excel(writer, sheet_name="球队平均薪资")
print(pd.read_excel("players.xlsx", sheet_name=None).keys())   # → dict_keys(['球员', '球队平均薪资'])

df.to_json("players.jsonl", orient="records", lines=True, force_ascii=False)
print(pd.read_json("players.jsonl", lines=True).shape)         # → (6, 5)
```

pandas 画图适合边分析边快速看一眼，传入 `ax=` 就能画到指定的子图上。更多图表和中文字体设置见 [Matplotlib 与 Seaborn 笔记](matplotlib.md)。

<!-- fig: assets/pandas-plot.png -->
```python
import matplotlib.pyplot as plt

nba = pd.read_csv("data/nba.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
nba.plot.scatter(x="Age", y="Salary", alpha=0.5, ax=axes[0], title="Salary vs Age")
nba["Age"].plot.hist(bins=20, edgecolor="white", ax=axes[1], title="Age")
fig.tight_layout()
plt.show()
```

![左：年龄和薪资的散点图，薪资纵轴以 1e7 美元为单位；右：年龄直方图，集中在 22 到 30 岁](assets/pandas-plot.png)

> [!WARNING]
> - 写 CSV 时不加 `index=False`，读回来多一列 `Unnamed: 0`。课程生成的 `nba_drop_na.csv` 第一列就是这样的行标签。
> - `to_excel` 一次只写一个 sheet，同一个文件名再调用一次会覆盖整个文件；写多个 sheet 要用 `ExcelWriter`。
> - 课程里先 `dropna()` 再 `to_csv`，删掉了所有带缺失值的行（458 行剩 364 行）。保存清洗结果前先确认删了多少。

🧪 **读代码题**：三行分别打印什么？

```python
df.to_csv("a.csv")
back = pd.read_csv("a.csv")
print(back.shape)
print(back.columns[0])
print(pd.read_csv("a.csv", index_col=0).shape)
```

<details><summary>💡 看答案</summary>

```text
(6, 6)
Unnamed: 0
(6, 5)
```

不写 `index=False`，行标签 0~5 也被写成了第一列，这一列在文件里没有列名，读回来叫 `Unnamed: 0`。读的时候用 `index_col=0` 把它当作行标签，就恢复成原来的 6 行 5 列。

</details>

> [!TIP]
> **延伸**：数据量大到几百万行时，看看 `read_csv(chunksize=…)` 分块读取，或者用 Polars 这类更快的库。

<p align="right"><a href="#toc">⬆ 回到目录</a></p>
