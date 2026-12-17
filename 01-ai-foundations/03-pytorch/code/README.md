# 原始代码

[PyTorch 复习笔记](../README.md) 用到的原始材料。`course/` 是课程代码，原样复制（notebook 里没有讲师名等需要脱敏的内容）。

| 文件 | 内容 | 对应笔记 |
| --- | --- | --- |
| [course/learn_pytorch.ipynb](course/learn_pytorch.ipynb) | 课程 notebook「1 小时速通 PyTorch」，带运行输出：张量的创建、属性、和 NumPy 互转、索引与修改、运算与广播；算子的前向与反向、自动微分、预定义算子；`Dataset` 与 `DataLoader` | [第 1–9 章](../README.md#toc) |

> [!NOTE]
> 第 10 章（训练循环）取自课程「深度学习速通」的两个 notebook：`matchine_learning.ipynb`（机器学习实战：线性回归、多项式回归、正则化、归一化）和 `neural_networks.ipynb`（深度学习实战：乳腺癌数据二分类，学习率、激活函数、初始化对比）。这两个 notebook 带大量图片输出（共约 1.1 MB），没有放进仓库；笔记第 10 章按它们的 PyTorch 写法重新写了代码，数据换成自己生成的，不需要 sklearn。

> [!WARNING]
> **运行前注意**
> - 需要的包：`torch`、`numpy`。仓库根目录的 `requirements.txt` 只有 `numpy`，要另外安装：`pip install torch`（[环境准备](../../00-python-env/environment.md)里的共用环境 `~/.venvs/ai` 已经装好）。
> - notebook 里 `rand` / `randn` / `randint`、`A @ B` 的范数、`DataLoader(shuffle=True)` 这几格没有固定种子，重新运行的结果和保存的输出不同。
> - 2.2 第一格按现在的代码运行，`c.grad` 是 `None` 并有 UserWarning，和保存的输出不一样（见[勘误](../README.md#errata)）。
> - 没有 NVIDIA 显卡时，1.2.4 设备一格会打印「当前环境未检测到 GPU」，跳过 GPU 演示；Mac 上可以把 `'cuda'` 换成 `'mps'` 试试。
