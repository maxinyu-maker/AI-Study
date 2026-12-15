# 代码

[数学基础](../README.md) 四篇笔记用到的代码。课程这一部分只有课件（PDF），没有 notebook；课件里的代码片段已经整理进笔记正文。

| 文件 | 内容 | 对应笔记 |
| --- | --- | --- |
| [make_figures.py](make_figures.py) | 生成 `../assets/` 里的 5 张插图：范数单位圆、常见分布、熵与交叉熵曲线、学习率对比、BGD / 小批量 / SGD 路径 | [线性代数 2](../linear-algebra.md#ch02)、[概率 5](../probability.md#ch05)、[信息论 1](../information-theory.md#ch01)、[最优化 3](../optimization.md#ch03)、[最优化 4](../optimization.md#ch04) |

> [!WARNING]
> **运行前注意**
> - 需要的包：`numpy`、`scipy`、`matplotlib`。仓库根目录的 `requirements.txt` 只有 `numpy`，跑笔记里的 SciPy 示例和这个脚本要另外安装：`pip install scipy matplotlib`（概率第 3 章有一行用到 `pandas`）。
> - 中文字体用的是 macOS 自带的 Hiragino Sans GB；Windows / Linux 上改成本机有的中文字体（如 `Microsoft YaHei`、`Noto Sans CJK SC`），否则中文显示成方框。
> - 在任意目录运行都可以：`python make_figures.py`，图片按脚本所在位置写到 `../assets/`。
