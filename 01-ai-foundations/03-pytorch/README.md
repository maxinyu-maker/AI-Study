# 03 · PyTorch 复习笔记

[01 · AI 基础](../README.md) ｜ 前置：[NumPy](../01-numpy-pandas-matplotlib/numpy.md)、[02 · 数学基础](../02-math/README.md) ｜ 下一篇：[04 · 机器学习与深度学习基础](../04-ml-dl-basics/README.md)

一条主线：**PyTorch = 能放到 GPU 上、会自动求导的 NumPy，再加一套搭网络、喂数据的工具**。张量的创建、形状、索引、广播和 NumPy 几乎一样（第 1–5 章）；不同的是每一步运算都能记下来，反向时按链式法则自动算梯度（第 6–7 章）；`nn.Module` 管参数，`Dataset` / `DataLoader` 管数据（第 8–9 章）；最后用「前向 → 损失 → 清梯度 → 反向 → 更新」五行代码把它们串成训练循环（第 10 章）。

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：要点速查 → 最小代码 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错（含 notebook 勘误），**Tip** 是在大模型里的用处
> - 代码都实际运行过，`# →` 后面就是输出（多行输出压成一行，多次输出用 `/` 隔开）；版本：PyTorch 2.15、NumPy 2.5，Mac 上运行（CPU + MPS）
> - 整理自课程 notebook「1 小时速通 PyTorch」（[code/](code/README.md)）；第 10 章的训练循环取自课程「机器学习实战」「深度学习实战」两个 notebook 里的 PyTorch 写法。notebook 里发现的问题统一记在 [notebook 勘误](#errata)

<a id="toc"></a>

| # | 章节 | 复习时先回答 | notebook 小节 |
| :-: | --- | --- | :-: |
| 1 | [🧱 创建张量](#ch01) | `torch.tensor([1, 2])` 和 `torch.tensor([1., 2.])` 的 dtype 各是什么？和 NumPy 一样吗？ | 1.1 |
| 2 | [📐 形状变换](#ch02) | `reshape(3, 2)` 和 `.t()` 都能把 `(2, 3)` 变成 `(3, 2)`，结果一样吗？ | 1.2.1–1.2.2 |
| 3 | [🔁 dtype、设备与 NumPy 互转](#ch03) | `torch.from_numpy(a)` 之后改 `a[0]`，张量会变吗？换成 `torch.tensor(a)` 呢？ | 1.2.3–1.3 |
| 4 | [✂️ 索引、切片与修改](#ch04) | `x[::-1]` 在 PyTorch 里能用吗？改切片取出的子张量，原张量会变吗？ | 1.3.1 |
| 5 | [➕ 运算与广播](#ch05) | `(2, 3, 1, 5)` 和 `(3, 4, 1)` 相加是什么形状？`*` 和 `@` 有什么区别？ | 1.3.2 |
| 6 | [🧮 算子：前向与反向](#ch06) | 乘法 $z=xy$ 的反向函数是什么？为什么前向时要把 $x$、$y$ 存起来？ | 2、2.1 |
| 7 | [🔗 自动求导](#ch07) | 连续两次 `backward()` 不清零，`.grad` 会怎样？中间结果的 `.grad` 为什么是 `None`？ | 2.2 |
| 8 | [🧠 nn.Module 与常用层](#ch08) | `nn.Linear(10, 5)` 的 `weight` 是什么形状？`model.eval()` 和 `torch.no_grad()` 有什么区别？ | 2.3 |
| 9 | [📦 Dataset 与 DataLoader](#ch09) | 10 条数据、`batch_size=4`，一个 epoch 有几个 batch？加 `drop_last=True` 呢？ | 1.4（排在第 2 节后） |
| 10 | [🔄 训练循环](#ch10) | 训练一步的五行代码是什么顺序？忘了 `zero_grad()` 会怎样？ | 实战 notebook |

本篇所有代码都先执行：

```python
# 准备
import torch
import numpy as np
```

---

<a id="ch01"></a>

## 🧱 1. 创建张量

> [!NOTE]
> **读法**：张量（Tensor）就是 PyTorch 版的多维数组：0 维是标量，1 维是向量，2 维是矩阵，再往上统称张量。和 NumPy 一样，先看 `dtype` 再看 `shape`，同一个张量里所有元素类型相同。这里的「维」指有几个轴（阶），不是线性代数里向量的长度。

| 写法 | 结果 | 备注 |
| --- | --- | --- |
| `torch.tensor([[1, 2], [3, 4]])` | 2×2 的 `int64` 张量 | 从列表创建，嵌套几层就是几维；会**复制**数据 |
| `torch.tensor([1, 2.5])` | `tensor([1.0000, 2.5000])` | 有小数就是 `float32`（NumPy 是 `float64`） |
| `torch.zeros(2, 3)` / `torch.ones(2, 3)` | 全 0 / 全 1，`float32` | 形状可以写成多个参数，也可以写成元组 |
| `torch.full((2, 3), 10)` | 全是 10 | dtype 跟着填充值走：`10` 得 `int64`，`10.` 得 `float32` |
| `torch.zeros_like(x)` / `torch.randn_like(x)` | 形状、dtype、设备都和 `x` 相同 | |
| `torch.arange(1, 5)` | `tensor([1, 2, 3, 4])` | 起点、终点（不含）、**步长** |
| `torch.linspace(1, 5, steps=5)` | `tensor([1., 2., 3., 4., 5.])` | 起点、终点（含）、**个数** |
| `torch.rand(2, 3)` / `torch.randn(2, 3)` | `[0, 1)` 均匀分布 / 标准正态分布 | |
| `torch.randint(0, 10, (2, 3))` | `[0, 10)` 的随机整数 | 形状**必须**写成元组 |
| `torch.manual_seed(0)` | 固定随机数种子 | 之后的随机结果可以复现 |

```python
a = torch.tensor([2.0, 3.0, 4.0])
b = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(a, a.dtype)                         # → tensor([2., 3., 4.]) torch.float32
print(b.shape, b.ndim, b.dtype)           # → torch.Size([2, 3]) 2 torch.int64
print(torch.zeros(2, 3).dtype, torch.full((2, 3), 10).dtype, torch.full((2, 3), 10.).dtype)
# → torch.float32 torch.int64 torch.float32
print(torch.arange(1, 5), torch.arange(0, 1, 0.25))   # → tensor([1, 2, 3, 4]) tensor([0.0000, 0.2500, 0.5000, 0.7500])
print(torch.linspace(1, 5, steps=5))      # → tensor([1., 2., 3., 4., 5.])

torch.manual_seed(0)
print(torch.rand(2, 3))                   # → tensor([[0.4963, 0.7682, 0.0885], [0.1320, 0.3074, 0.6341]])
torch.manual_seed(0)
print(torch.rand(2, 3)[0])                # → tensor([0.4963, 0.7682, 0.0885])   重设种子，随机数一样

# 每一维的元素个数必须相同
try:
    torch.tensor([[1, 2], [3, 4, 5]])
except ValueError as e:
    print(e)                              # → expected sequence of length 2 at dim 1 (got 3)
```

> [!WARNING]
> **易错**
> - **默认 dtype 和 NumPy 不同**：小数默认 `float32`（NumPy 是 `float64`），整数默认 `int64`。深度学习用 32 位浮点就够，还省一半显存。
> - `torch.full((2, 3), 10)` 得到的是整数张量；要浮点就写 `10.`。
> - `torch.randint(0, 10, (2, 3))` 的形状必须是元组，写成 `torch.randint(0, 10, 2, 3)` 报 `TypeError`；`rand`、`randn`、`zeros` 两种写法都行。
> - `torch.Tensor([1, 2])`（大写 T）是类的构造函数，总是得到 `float32`；`torch.tensor`（小写）按数据推断 dtype。平时用小写。
> - notebook 1.1.1 说「定义元素数量不等的张量会抛出异常」，但没给代码，上面补上了（[勘误](#errata)）。

> [!TIP]
> **在大模型里**：输入文本先变成 token id，是形状 `(batch, seq_len)` 的 `int64` 张量；embedding 和权重是浮点张量，训练常用 `bfloat16`。实验开头用 `torch.manual_seed(...)` 固定种子，结果才能复现。

🧪 **读代码题**：三行分别打印什么？

```python
x = torch.tensor([1, 2, 3])
x[0] = 9.9
print(x, torch.tensor([1, 2, 3]) / 2)
print(torch.arange(0, 10, 3), torch.linspace(0, 10, 3))
print(torch.Tensor([1, 2]).dtype)
```

<details><summary>💡 看答案</summary>

```text
tensor([9, 2, 3]) tensor([0.5000, 1.0000, 1.5000])
tensor([0, 3, 6, 9]) tensor([ 0.,  5., 10.])
torch.float32
```

`x` 是 `int64`，赋进去的 9.9 被截断成 9；`/` 总是真除法，整数张量除完得到浮点。`arange` 按步长 3 取到 9 为止，`linspace` 取 3 个数且包含终点。大写的 `torch.Tensor` 总是 `float32`。

</details>

[↑ 回目录](#toc)

---

<a id="ch02"></a>

## 📐 2. 形状变换

> [!NOTE]
> **读法**：形状 `[2, 3, 4, 5]` 表示第 0 维（轴）有 2 个元素、第 1 维有 3 个……最后一维有 5 个。`reshape` 只是把元素**按原来的顺序**重新切分；想交换维度的含义（行列互换、把通道挪到前面）要用 `transpose` / `permute`。

| 写法 | 作用 | 备注 |
| --- | --- | --- |
| `x.shape` / `x.size()` / `x.shape[-1]` | 形状 / 最后一维的长度 | `torch.Size` 是 tuple 的子类 |
| `x.ndim` / `x.numel()` | 维数（阶）/ 元素总数 | |
| `x.reshape(2, 5, 3)` / `x.reshape(-1)` | 改形状；`-1` 让它自动推断 | 最多一个 `-1`；能共享内存就共享，不能就复制 |
| `x.view(2, 5, 3)` | 同上 | 只能用于**连续**张量，结果一定共享内存 |
| `x.unsqueeze(0)` | 在第 0 维插入长度 1 的维 | `(5, 10)` → `(1, 5, 10)` |
| `x.squeeze()` / `x.squeeze(0)` | 去掉所有 / 指定的长度为 1 的维 | |
| `x.t()` / `x.T` / `x.transpose(0, 1)` | 交换两个维度（转置） | `t()` 只能用于二维 |
| `x.permute(2, 0, 1)` | 按给定顺序重排所有维度 | `(H, W, C)` → `(C, H, W)` |
| `x.flatten(1)` | 从第 1 维开始压平 | `(N, C, H, W)` → `(N, C·H·W)` |
| `x.contiguous()` | 按当前形状重新排成连续内存 | 转置后要 `view`，先调它 |

```python
x = torch.ones(2, 3, 4, 5)
print(x.ndim, x.shape, x.shape[-1], x.numel())             # → 4 torch.Size([2, 3, 4, 5]) 5 120

y = torch.arange(1, 31)
print(y.reshape(2, 5, 3).shape, y.reshape(-1, 6).shape)     # → torch.Size([2, 5, 3]) torch.Size([5, 6])

z = torch.ones(5, 10)
print(z.unsqueeze(0).shape, z.unsqueeze(1).unsqueeze(2).shape)   # → torch.Size([1, 5, 10]) torch.Size([5, 1, 1, 10])
print(z.unsqueeze(1).unsqueeze(2).squeeze().shape)          # → torch.Size([5, 10])

# reshape 和转置不是一回事
m = torch.arange(6).reshape(2, 3)
print(m.reshape(3, 2).tolist())     # → [[0, 1], [2, 3], [4, 5]]   按顺序重新切
print(m.t().tolist())               # → [[0, 3], [1, 4], [2, 5]]   行列互换

print(torch.zeros(32, 32, 3).permute(2, 0, 1).shape)        # → torch.Size([3, 32, 32])
print(torch.zeros(8, 3, 32, 32).flatten(1).shape)           # → torch.Size([8, 3072])

mt = m.t()
print(mt.is_contiguous())           # → False
try:
    mt.view(-1)
except RuntimeError as e:
    print(e)    # → view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
print(mt.contiguous().view(-1), mt.reshape(-1))             # → tensor([0, 3, 1, 4, 2, 5]) tensor([0, 3, 1, 4, 2, 5])
```

> [!WARNING]
> **易错**
> - `reshape` 不交换轴：把 `(2, 3)` reshape 成 `(3, 2)` 是按顺序重新切，和转置的结果不同（见上）。图片 `(H, W, C)` 转 `(C, H, W)` 必须用 `permute`，notebook 1.2.2 也特意提醒了这一点。
> - `view` 要求张量在内存里连续，`t()`、`transpose`、`permute` 之后就不连续了：要么用 `reshape`，要么先 `.contiguous()`。
> - `squeeze()` 不带参数会去掉**所有**长度为 1 的维。batch 恰好是 1 时，batch 维也被去掉，后面的代码就错位了；写成 `squeeze(dim)` 更安全。
> - `reshape` 里最多一个 `-1`，写两个报 `only one dimension can be inferred`。

> [!TIP]
> **在大模型里**：多头注意力里最常见的一串形状操作：`(B, T, C)` 先 `view(B, T, h, d)` 拆出 h 个头，再 `transpose(1, 2)` 得到 `(B, h, T, d)`，每个头独立算注意力；算完 `transpose(1, 2).contiguous().view(B, T, C)` 拼回去。这里的 `contiguous()` 就是因为转置后不能直接 `view`。

🧪 **读代码题**：打印什么？

```python
x = torch.zeros(1, 3, 1, 4)
print(x.squeeze().shape, x.squeeze(0).shape)
q = torch.randn(2, 4, 128).view(2, 4, 8, 16).transpose(1, 2)
print(q.shape, q.is_contiguous())
```

<details><summary>💡 看答案</summary>

```text
torch.Size([3, 4]) torch.Size([3, 1, 4])
torch.Size([2, 8, 4, 16]) False
```

不带参数的 `squeeze()` 去掉了第 0、2 两个长度为 1 的维，`squeeze(0)` 只去第 0 维。第二行就是多头注意力的拆头：128 = 8 个头 × 16 维，转置之后不连续。

</details>

[↑ 回目录](#toc)

---

<a id="ch03"></a>

## 🔁 3. dtype、设备与 NumPy 互转

> [!NOTE]
> **读法**：张量除了形状，还有两个属性要随时留意：元素类型 `dtype` 和所在设备 `device`。参与同一个运算的张量，设备必须相同，dtype 最好也相同。和 NumPy 互转时要分清是**共享内存**还是**复制**。

| 写法 | 作用 | 备注 |
| --- | --- | --- |
| `x.dtype` / `x.to(torch.int64)` / `x.float()` / `x.long()` | 查看 / 转换类型 | 返回新张量；浮点转整数直接截断 |
| `x.device` / `x.to("cuda")` / `x.to("mps")` | 查看 / 移动设备 | 返回新张量，要赋值回去：`x = x.to(device)` |
| `torch.cuda.is_available()` / `torch.backends.mps.is_available()` | 有没有 NVIDIA 显卡 / Apple 芯片的 GPU | |
| `torch.from_numpy(a)` | NumPy → 张量，**共享内存** | dtype 不变：`float64` 还是 `float64` |
| `torch.tensor(a)` | NumPy → 张量，**复制** | |
| `x.numpy()` | 张量 → NumPy，**共享内存** | 只能用于 CPU 上、不需要梯度的张量 |
| `x.detach().cpu().numpy()` | 模型输出 → NumPy 的通用写法 | 先断开计算图，再搬回 CPU |
| `x.item()` / `x.tolist()` | 取出 Python 数 / 列表 | `item()` 只能用于只有一个元素的张量 |

```python
x = torch.tensor(1.0)
print(x.dtype, x.to(torch.int64).dtype, torch.tensor([1.7, -1.7]).long())   # → torch.float32 torch.int64 tensor([ 1, -1])
print(torch.tensor([1, 2]) / 2, torch.tensor([1, 2]) // 2)                  # → tensor([0.5000, 1.0000]) tensor([0, 1])

# 选设备：有 NVIDIA 显卡用 cuda，Apple 芯片用 mps，都没有用 cpu
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(device)                       # → mps   在 AutoDL 上是 cuda
w = torch.ones(2, device=device)
c = torch.ones(2)
try:
    w + c
except RuntimeError as e:
    print(e)                        # → Expected all tensors to be on the same device, but found at least two devices, mps:0 and cpu!
c.to(device)
print(c.device)                     # → cpu   to() 不改原张量
c = c.to(device)
print((w + c).device)               # → mps:0

a = np.array([1.0, 2.0, 3.0])
t1 = torch.from_numpy(a)            # 共享内存
t2 = torch.tensor(a)                # 复制
a[0] = 100
print(t1, t2)                       # → tensor([100.,   2.,   3.], dtype=torch.float64) tensor([1., 2., 3.], dtype=torch.float64)

t = torch.zeros(3)
n = t.numpy()                       # 也共享内存
t += 1
print(n)                            # → [1. 1. 1.]

p = torch.tensor([1.0, 2.0], requires_grad=True)
try:
    p.numpy()
except RuntimeError as e:
    print(e)                        # → Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
print(p.detach().numpy(), (p * 2).sum().item(), p.tolist())   # → [1. 2.] 6.0 [1.0, 2.0]

# NumPy 默认 float64，模型参数是 float32
linear = torch.nn.Linear(3, 1)
try:
    linear(torch.from_numpy(np.array([[1.0, 2.0, 3.0]])))
except RuntimeError as e:
    print(e)                        # → mat1 and mat2 must have the same dtype, but got Double and Float
print(linear(torch.from_numpy(np.array([[1.0, 2.0, 3.0]])).float()).shape)   # → torch.Size([1, 1])
```

> [!WARNING]
> **易错**
> - `from_numpy` 和 `.numpy()` **都**共享内存，改一边另一边跟着变；notebook 只提到了前者（[勘误](#errata)）。要独立的一份，用 `torch.tensor(a)` 或 `.numpy().copy()`。
> - NumPy 小数默认 `float64`，`from_numpy` 之后还是 `float64`，喂给 `float32` 的模型报 `mat1 and mat2 must have the same dtype`。转换时加 `.float()`。
> - `x.to(device)` 返回新张量，不改 `x` 本身；忘了赋值回去，张量还在 CPU 上。`model.to(device)` 是例外：模块会把自己的参数原地搬过去。
> - 设备不同的张量不能一起算；唯一的例外是 0 维的 CPU 张量（比如 `torch.tensor(1.0)`），可以直接和 GPU 张量运算。
> - 整数张量做 `/` 得到浮点，要整除用 `//`。

> [!TIP]
> **在大模型里**：7B 模型的参数用 `float32` 存要 28 GB，用 `bfloat16` 只要 14 GB，所以训练和推理普遍用半精度（`model.to(torch.bfloat16)`，或混合精度 `torch.autocast`）。训练脚本开头先选好 `device`，模型和每个 batch 都 `.to(device)`；在 Mac 上用 `mps` 调试，上 [AutoDL](../00-python-env/environment.md) 换成 `cuda`，代码不用改。

🧪 **读代码题**：打印什么？

```python
a = np.zeros(3)
t = torch.from_numpy(a)
t[1] = 5
u = torch.tensor(a)
u[2] = 7
print(a, t.dtype)
```

<details><summary>💡 看答案</summary>

```text
[0. 5. 0.] torch.float64
```

`t` 和 `a` 共享内存，改 `t` 就是改 `a`；`u` 是复制出来的，改它不影响 `a`。dtype 沿用 NumPy 的 `float64`。

</details>

[↑ 回目录](#toc)

---

<a id="ch04"></a>

## ✂️ 4. 索引、切片与修改

> [!NOTE]
> **读法**：规则和 Python 列表、NumPy 一样：下标从 0 开始，负数从末尾数，`start:stop:step` 切片；多维张量用逗号隔开各维的下标，没写的维默认是 `:`。切片得到的是**视图**，和原张量共享内存。

| 写法 | 结果 | 备注 |
| --- | --- | --- |
| `x[0]` / `x[-1]` | 第一个 / 最后一个元素 | 整数下标会**去掉**这一维 |
| `x[:3]` / `x[::3]` | 前 3 个 / 每隔 3 个取一个 | `start:stop:step`，三个都能省 |
| `x.flip(0)` | 反转 | PyTorch 不支持负步长 `x[::-1]` |
| `m[0]` / `m[0, :]` | 第 0 行 | |
| `m[:, 0]` / `m[:, -1]` | 第 0 列 / 最后一列 | |
| `m[0, 1]` / `m[0, 1].item()` | 单个元素（0 维张量）/ Python 数 | |
| `m[..., -1]` | 最后一维取最后一个 | `...` 代表前面所有的维 |
| `m[m > 8]` | 布尔掩码筛选，结果是一维 | 返回**副本** |
| `m[[0, 2]]` | 按下标列表取第 0、2 行 | 返回**副本** |
| `m[0] = 0` / `m[:, -1] = 2.5` / `m[...] = 3` | 按下标原地修改 | |
| `x.clone()` | 复制一份 | 要和原张量脱钩时用 |

```python
x = torch.arange(9)
print(x[0], x[-1], x[:3], x[::3])   # → tensor(0) tensor(8) tensor([0, 1, 2]) tensor([0, 3, 6])
print(x.flip(0))                    # → tensor([8, 7, 6, 5, 4, 3, 2, 1, 0])
try:
    x[::-1]
except ValueError as e:
    print(e)                        # → step must be greater than zero

m = torch.arange(12).reshape(3, 4)
print(m[0], m[:, 0], m[:, -1])      # → tensor([0, 1, 2, 3]) tensor([0, 4, 8]) tensor([ 3,  7, 11])
print(m[0, 1], m[0, 1].item())      # → tensor(1) 1
print(m[1:, 2:].tolist())           # → [[6, 7], [10, 11]]
print(m[m > 8], m[[0, 2]].shape)    # → tensor([ 9, 10, 11]) torch.Size([2, 4])
print(m[0].shape, m[0:1].shape)     # → torch.Size([4]) torch.Size([1, 4])

row = m[0]                          # 切片是视图
row[0] = 100
print(m[0])                         # → tensor([100,   1,   2,   3])
safe = m[1].clone()                 # clone 出来的是副本
safe[0] = -1
print(m[1, 0])                      # → tensor(4)

n = torch.ones(2, 3)
n[0] = 0
n[:, -1] = 2.5
print(n.tolist())                   # → [[0.0, 0.0, 2.5], [1.0, 1.0, 2.5]]
```

> [!WARNING]
> **易错**
> - PyTorch 不支持负步长，`x[::-1]` 报 `ValueError`，反转用 `x.flip(dim)`。
> - 切片（`m[0]`、`m[1:, 2:]`）是视图，改它就是改原张量；布尔掩码和下标列表（`m[m > 8]`、`m[[0, 2]]`）返回副本，改了不影响原张量（见读代码题）。
> - `m[0]` 得到 `(4,)`，`m[0:1]` 得到 `(1, 4)`：整数下标去维，切片保留维度。
> - 按下标赋值是原地操作。张量参与梯度计算时，原地改值可能让反向传播出错（[第 7 章](#ch07)）。

> [!TIP]
> **在大模型里**：生成文本时模型输出 `(batch, seq_len, vocab)` 的 logits，只有最后一个位置用来预测下一个 token：`logits[:, -1, :]`，得到 `(batch, vocab)`。因果注意力用 `scores.masked_fill(mask == 0, float("-inf"))` 把「未来」的位置遮掉，也是按掩码改值。

🧪 **读代码题**：打印什么？

```python
x = torch.arange(6).reshape(2, 3)
y = x[:, 1]
y += 10
z = x[x > 3]
z[0] = 0
print(x.tolist(), y.shape, z)
```

<details><summary>💡 看答案</summary>

```text
[[0, 11, 2], [3, 14, 5]] torch.Size([2]) tensor([ 0, 14,  5])
```

`y` 是切片（视图），`y += 10` 改到了 `x` 的第 1 列；`z` 是布尔掩码取出的副本（这时大于 3 的是 11、14、5），把 `z[0]` 改成 0 不影响 `x`。

</details>

[↑ 回目录](#toc)

---

<a id="ch05"></a>

## ➕ 5. 运算与广播

> [!NOTE]
> **读法**：加法有三种等价写法：`torch.add(x, y)`、`x.add(y)`、`x + y`，其他运算同理，平时写运算符就行。形状不同的两个张量运算时，先按**广播**规则扩成同一形状，再逐元素计算，规则和 NumPy 一样。

| 写法 | 作用 | 备注 |
| --- | --- | --- |
| `x + y` / `x - y` / `x * y` / `x / y` / `x ** y` | 逐元素运算 | 等价于 `x.add(y)`、`sub`、`mul`、`div`、`pow` |
| `x.add_(y)` | 原地加 | 名字以下划线结尾的方法都是原地操作 |
| `x.exp()` / `x.log()` / `x.sqrt()` / `x.abs()` | 逐元素数学函数 | |
| `x.round()` | 四舍五入，正好在中间时取偶数 | `[0.5, 1.5, 2.5]` → `[0., 2., 2.]` |
| `x % y` / `torch.fmod(x, y)` | 取余：符号跟除数 / 跟被除数 | `-7 % 3` 是 2，`fmod(-7, 3)` 是 -1 |
| `x.sum()` / `x.mean(dim=0)` / `x.max(dim=1)` | 求和 / 平均 / 最大值 | 不写 `dim` 对全部元素；`keepdim=True` 保留维度 |
| `x.argmax(dim=1)` | 最大值所在的下标 | 分类时取预测类别 |
| `x == y` / `x.eq(y)` / `x > y` | 逐元素比较，得到布尔张量 | |
| `torch.equal(x, y)` / `torch.allclose(x, y)` | 完全相等 / 在误差范围内相等 | 返回 Python 的 `True` / `False` |
| `x @ y` / `x.matmul(y)` | 矩阵乘法 | `*` 是逐元素乘 |
| `torch.linalg.norm(x)` / `torch.linalg.vector_norm(x, ord=2)` | 范数 | 矩阵默认是 Frobenius 范数 |

```python
x = torch.tensor([[1.1, 2.2], [3.3, 4.4]])
y = torch.tensor([[5.5, 6.6], [7.7, 8.8]])
print(torch.equal(torch.add(x, y), x + y), torch.equal(x.add(y), x + y))   # → True True

a = torch.tensor([[1., 2.], [3., 4.]])
print(a * a)                        # → tensor([[ 1.,  4.], [ 9., 16.]])   逐元素乘
print(a @ a)                        # → tensor([[ 7., 10.], [15., 22.]])   矩阵乘
print(a.sum(), a.sum(dim=0), a.mean(dim=1, keepdim=True).shape)   # → tensor(10.) tensor([4., 6.]) torch.Size([2, 1])
values, idx = a.max(dim=1)          # 指定 dim 时同时返回最大值和下标
print(values, idx, a.argmax(dim=1)) # → tensor([2., 4.]) tensor([1, 1]) tensor([1, 1])
print(torch.tensor([0.5, 1.5, 2.5]).round())                     # → tensor([0., 2., 2.])
print(torch.tensor(-7) % 3, torch.fmod(torch.tensor(-7), 3))     # → tensor(2) tensor(-1)

u = torch.tensor([1.0, 2.0, 3.0])
v = torch.tensor([1.0, 2.5, 3.0])
print(u == v, torch.allclose(u, v)) # → tensor([ True, False,  True]) False
print(torch.tensor(1.0) == torch.tensor(1.000001), torch.allclose(torch.tensor(1.0), torch.tensor(1.000001)))   # → tensor(False) True
print(torch.linalg.norm(a), torch.linalg.vector_norm(torch.tensor([3., 4.])))   # → tensor(5.4772) tensor(5.)
```

### 广播

从最后一维开始往前对齐：

1. 维数不同时，在较短的形状**左边**补 1，直到维数相同；
2. 逐维比较：长度相等，或者其中一个是 1，就能广播，结果取较大的那个；否则报错。

例：`(2, 3, 1, 5)` 和 `(3, 4, 1)`，后者补成 `(1, 3, 4, 1)`，逐维取较大值得到 `(2, 3, 4, 5)`。

矩阵乘法 `@`（`matmul`）：两个一维做点积；二维乘二维是矩阵乘；矩阵乘向量得到向量；超过二维时，**最后两维**做矩阵乘，前面的维按广播规则对齐。

```python
print((torch.ones(2, 3, 1, 5) + torch.ones(3, 4, 1)).shape)   # → torch.Size([2, 3, 4, 5])
try:
    torch.ones(2, 3, 4) + torch.ones(2, 3, 6)
except RuntimeError as e:
    print(e)    # → The size of tensor a (4) must match the size of tensor b (6) at non-singleton dimension 2

print(torch.tensor([1., 2., 3.]) @ torch.tensor([4., 5., 6.]))   # → tensor(32.)   一维 @ 一维：点积
print((torch.ones(4, 3) @ torch.ones(3)).shape)                  # → torch.Size([4])   矩阵 @ 向量
print((torch.ones(10, 1, 5, 2) @ torch.ones(3, 2, 5)).shape)     # → torch.Size([10, 3, 5, 5])

# 常见坑：(3,) 和 (3, 1) 相减，不报错，得到 (3, 3)
pred = torch.tensor([1., 2., 3.])
target = torch.tensor([[1.], [2.], [3.]])
print((pred - target).shape)        # → torch.Size([3, 3])
print(torch.nn.functional.mse_loss(pred, target), torch.nn.functional.mse_loss(pred, target.squeeze(1)))
# → tensor(1.3333) tensor(0.)   前一个还会给出 UserWarning
```

> [!WARNING]
> **易错**
> - `*` 是逐元素乘，`@` 才是矩阵乘法，两者对形状的要求完全不同。
> - 广播不报错不代表算对了：预测 `(3,)` 和标签 `(3, 1)` 算 MSE，被广播成 `(3, 3)`，明明全对，损失却是 1.3333（上例）。算损失前先确认两边形状一致。
> - `round()` 遇到 .5 取偶数；`%` 的余数符号跟除数，`fmod` 跟被除数。
> - 浮点数别用 `==` 判断相等，用 `torch.allclose`。
> - 带下划线的原地操作（`add_`、`zero_`）直接改原张量。

> [!TIP]
> **在大模型里**：注意力分数 `Q @ K.transpose(-2, -1) / sqrt(d)`：`(B, h, T, d) @ (B, h, d, T)` → `(B, h, T, T)`，batch 和头两个维度由 `@` 自动对齐。线性层加偏置 `x @ W.T + b`，`b` 的形状是 `(out,)`，也是靠广播加到每个样本上。

🧪 **读代码题**：打印什么？

```python
q = torch.ones(2, 8, 4, 16)
k = torch.ones(2, 8, 4, 16)
print((q @ k.transpose(-2, -1)).shape)
print((torch.ones(3) + torch.ones(3, 1)).shape, torch.tensor([[1, 2], [3, 4]]).sum(dim=0))
```

<details><summary>💡 看答案</summary>

```text
torch.Size([2, 8, 4, 4])
torch.Size([3, 3]) tensor([4, 6])
```

`k.transpose(-2, -1)` 是 `(2, 8, 16, 4)`，最后两维 `(4, 16) @ (16, 4)` 得到 `(4, 4)`，前两维照抄。`(3,)` 补成 `(1, 3)`，再和 `(3, 1)` 广播成 `(3, 3)`。`sum(dim=0)` 把第 0 维加掉，即按列求和。

</details>

[↑ 回目录](#toc)

---

<a id="ch06"></a>

## 🧮 6. 算子：前向与反向

> [!NOTE]
> **读法**：神经网络是很多简单函数的复合 $y=f_L(\cdots f_2(f_1(x)))$。把每个简单函数（加、乘、exp……）连同它的**前向函数**和**反向函数**一起实现，就叫**算子**：前向由输入算输出；反向拿到「最终结果对我的输出的梯度」，按链式法则算出「最终结果对我的输入的梯度」，再交给前一个算子。有了算子，搭模型像搭积木，求梯度就是把积木倒着走一遍。

链式法则（课程用标量说明）：记 $\delta_l=\frac{\partial y}{\partial a_l}$，则 $\delta_{l-1}=\frac{\partial a_l}{\partial a_{l-1}}\,\delta_l$，从最后一层往前递推。原理见 [04 篇第 7 章](../04-ml-dl-basics/README.md#ch07)。

| 算子 | 前向 | 反向（输入是上游梯度 $\delta_z$） |
| --- | --- | --- |
| 加法 | $z=x+y$ | $\delta_x=\delta_z$，$\delta_y=\delta_z$ |
| 乘法 | $z=xy$ | $\delta_x=\delta_z\cdot y$，$\delta_y=\delta_z\cdot x$（要用到前向时的 $x$、$y$） |
| 指数 | $z=e^x$ | $\delta_x=\delta_z\cdot e^x$ |

照课程的例子 $g=\exp(ab+cd)$，用三种算子拼出来，再倒着求四个梯度（notebook 里每个子类各自重写 `__call__`，这里用 `*inputs` 合并成一个）：

```python
import math


class Op:
    def __call__(self, *inputs):
        return self.forward(*inputs)

    def forward(self, *inputs):          # 前向：输入 → 输出
        raise NotImplementedError

    def backward(self, grad):            # 反向：输出的梯度 → 输入的梯度
        raise NotImplementedError


class Add(Op):
    def forward(self, x, y):
        return x + y

    def backward(self, grad):
        return grad * 1, grad * 1


class Multiply(Op):
    def forward(self, x, y):
        self.x, self.y = x, y            # 反向要用，前向时先存下来
        return x * y

    def backward(self, grad):
        return grad * self.y, grad * self.x


class Exp(Op):
    def forward(self, x):
        self.out = math.exp(x)
        return self.out

    def backward(self, grad):
        return grad * self.out


a, b, c, d = 2.0, 3.0, 2.0, 2.0
mul_ab, mul_cd, add, exp = Multiply(), Multiply(), Add(), Exp()
g = exp(add(mul_ab(a, b), mul_cd(c, d)))     # 前向：从里往外
print(g)                                      # → 22026.465794806718   即 e^10

grad_sum = exp.backward(1.0)                  # 反向：从外往里
grad_ab, grad_cd = add.backward(grad_sum)
grad_a, grad_b = mul_ab.backward(grad_ab)
grad_c, grad_d = mul_cd.backward(grad_cd)
print(grad_a, grad_b, grad_c, grad_d)         # → 66079.39738442015 44052.931589613436 44052.931589613436 44052.931589613436

# 用 PyTorch 的自动求导验证（第 7 章）
ta, tb, tc, td = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (a, b, c, d))
torch.exp(ta * tb + tc * td).backward()
print(ta.grad.item(), tb.grad.item())         # → 66079.39738442015 44052.931589613436   和手写算子一致
```

四个梯度分别是 $\partial g/\partial a=b\,g=3g$、$\partial g/\partial b=a\,g=2g$、$\partial g/\partial c=d\,g=2g$、$\partial g/\partial d=c\,g=2g$。

notebook 的「练一练」：两次乘法共用**一个**算子实例会怎样？

```python
mul = Multiply()
g2 = exp(add(mul(a, b), mul(c, d)))           # 两次乘法共用一个实例
grad_ab, grad_cd = add.backward(exp.backward(1.0))
print(mul.backward(grad_ab))                  # → (44052.931589613436, 44052.931589613436)   a 的梯度应为 66079.39…
```

> [!WARNING]
> **易错**
> - **每次运算要用自己的算子实例**。乘法算子把输入存在 `self.x`、`self.y` 里，共用一个实例时，第二次前向（`c * d`）覆盖了第一次（`a * b`）的缓存，`a` 的梯度就用错了（上例）。
> - 反向的顺序必须和前向**相反**：先 `exp`，再 `add`，最后两个乘法。
> - 张量运算带广播时，反向要把梯度沿被广播的维度**求和**，才能变回输入的形状（比如偏置 `b` 的梯度要对 batch 维求和）。

> [!TIP]
> **在大模型里**：每个算子都要把前向的输入（激活值）一直存到反向用完，这就是训练比推理占显存多得多的原因。显存不够时用 **gradient checkpointing**：前向只存一部分激活值，反向时把其余的重算一遍，用时间换显存。

🧪 **读代码题**：乘法算子 $z=xy$，$x=3$、$y=-2$，上游梯度是 0.5，打印什么？

```python
m = Multiply()
print(m(3.0, -2.0), m.backward(0.5))
```

<details><summary>💡 看答案</summary>

```text
-6.0 (-1.0, 1.5)
```

$\delta_x=0.5\times(-2)=-1$，$\delta_y=0.5\times3=1.5$：对 $x$ 的梯度要乘的是**另一个**输入。

</details>

[↑ 回目录](#toc)

---

<a id="ch07"></a>

## 🔗 7. 自动求导

> [!NOTE]
> **读法**：PyTorch 替你实现好了所有算子的反向函数。把需要梯度的张量设成 `requires_grad=True`，之后用它做的每一步运算都会记进**计算图**（结果的 `grad_fn` 指向对应的反向节点）；对最终的标量（一般是 loss）调用 `.backward()`，梯度沿图倒着传回去，**累加**到每个叶子张量的 `.grad` 上。

| 写法 | 作用 | 备注 |
| --- | --- | --- |
| `torch.tensor(2.0, requires_grad=True)` | 需要梯度的叶子张量 | 模型参数（`nn.Parameter`）默认就是 |
| `y.grad_fn` | `y` 由什么运算得到 | 叶子张量是 `None` |
| `y.backward()` | 从 `y` 开始反向传播 | `y` 必须是标量；用完默认释放计算图 |
| `x.grad` | `x` 的梯度 | 只有叶子张量保存，而且是**累加**的 |
| `y.retain_grad()` | 让中间结果也保存 `.grad` | 调试用，在 `backward()` 之前调用 |
| `x.grad.zero_()` / `optimizer.zero_grad()` | 清零梯度 | 每次 `backward()` 前都要清 |
| `with torch.no_grad():` | 里面的运算不记录计算图 | 推理、评估、手动更新参数时用 |
| `x.detach()` | 得到一个不需要梯度的张量 | 和 `x` 共享内存；独立副本用 `detach().clone()` |

```python
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(5.0)                 # 默认不需要梯度
c = a * b
print(c, a.grad, a.is_leaf, c.is_leaf)   # → tensor(10., grad_fn=<MulBackward0>) None True False
c.backward()                          # 相当于从 ∂c/∂c = 1 开始往回传
print(a.grad, b.grad, c.grad)         # → tensor(5.) None None   c 是中间结果，不保存梯度（有 UserWarning）

c2 = a * b
c2.retain_grad()                      # 想看中间结果的梯度，要在 backward 之前声明
c2.backward()
print(c2.grad, a.grad)                # → tensor(1.) tensor(10.)   a.grad 累加成 5 + 5

# 梯度默认累加
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
(x ** 2).sum().backward()
print(x.grad)                         # → tensor([2., 4., 6.])
(x ** 2).sum().backward()             # 不清零再来一次
print(x.grad)                         # → tensor([ 4.,  8., 12.])
x.grad.zero_()
(x ** 2).sum().backward()
print(x.grad)                         # → tensor([2., 4., 6.])

# 关掉梯度记录
with torch.no_grad():
    y = x * 2
print(y.requires_grad, (x * 2).requires_grad)   # → False True
z = x.detach()                        # 不需要梯度，但和 x 共享内存
z[0] = 100
print(x)                              # → tensor([100.,   2.,   3.], requires_grad=True)

# 手动梯度下降：最小化 (w - 3)²，学习率 0.1
w = torch.tensor(0.0, requires_grad=True)
for step in range(3):
    loss = (w - 3) ** 2
    loss.backward()
    with torch.no_grad():             # 更新参数这一步不能记进计算图
        w -= 0.1 * w.grad
    w.grad.zero_()
    print(step, round(w.item(), 4), round(loss.item(), 4))   # → 0 0.6 9.0 / 1 1.08 5.76 / 2 1.464 3.6864
```

`w` 从 0 一步步走向 3，和[最优化第 3 章](../02-math/04-optimization.md#ch03)手算的 `0.0, 0.6, 1.08, 1.464` 一样。三个常见报错：

```python
try:
    (x * 2).backward()                # 输出不是标量
except RuntimeError as e:
    print(e)                          # → grad can be implicitly created only for scalar outputs

s = (x ** 2).sum()
s.backward()
try:
    s.backward()                      # 同一张图反向第二次
except RuntimeError as e:
    print(str(e).split(" (")[0])      # → Trying to backward through the graph a second time

try:
    x -= 1                            # 在 no_grad 外原地改需要梯度的叶子张量
except RuntimeError as e:
    print(e)                          # → a leaf Variable that requires grad is being used in an in-place operation.
```

> [!WARNING]
> **易错**
> - **梯度会累加**：每次 `backward()` 都是把新梯度加到 `.grad` 上，所以训练循环每一步都要先清零（`optimizer.zero_grad()`）。
> - 只有叶子张量（直接创建、`requires_grad=True` 的）保存 `.grad`；中间结果 `c` 的 `.grad` 是 `None`，访问时有 UserWarning，要看就在 `backward()` 前调 `retain_grad()`。notebook 这一格的输出和代码对不上（[勘误](#errata)）。
> - `backward()` 只能对标量直接调用；计算图用完就释放，同一张图要反向两次得加 `retain_graph=True`。
> - 手动更新参数要放在 `torch.no_grad()` 里，否则原地修改叶子张量会报错（上例）。
> - `torch.no_grad()` 只管「记不记录计算图」；`model.eval()` 管 Dropout、BatchNorm 的行为（[第 8 章](#ch08)），评估时两个都要用。
> - `detach()` 和原张量共享内存，改它就会改到原张量。

> [!TIP]
> **在大模型里**：「梯度累加」在大模型训练里反而被故意利用：显存只放得下 batch=8，就连续跑 4 个 mini-batch，只 `backward()` 不清零，再 `step()` 一次，效果相当于 batch=32，这叫**梯度累积**（gradient accumulation）。推理时包一层 `torch.no_grad()`（或 `torch.inference_mode()`），不建计算图，省显存也更快。

🧪 **读代码题**：打印什么？

```python
w = torch.tensor(1.0, requires_grad=True)
for _ in range(3):
    loss = 2 * w
    loss.backward()
print(w.grad)
```

<details><summary>💡 看答案</summary>

```text
tensor(6.)
```

每次 $\partial\,\text{loss}/\partial w=2$，没有清零，三次累加成 6。

</details>

[↑ 回目录](#toc)

---

<a id="ch08"></a>

## 🧠 8. nn.Module 与常用层

> [!NOTE]
> **读法**：`torch.nn` 里是现成的「带参数的算子」：`nn.Linear` 是全连接层，`nn.ReLU`、`nn.Sigmoid` 是激活函数。自己的网络继承 `nn.Module`：在 `__init__` 里把层赋值给 `self.xxx`（参数会自动登记），在 `forward` 里写前向计算；反向不用写，交给自动求导。

| 写法 | 作用 | 备注 |
| --- | --- | --- |
| `nn.Linear(in_features, out_features)` | 全连接层 $\mathbf{y}=\mathbf{x}W^T+\mathbf{b}$ | `weight` 形状是 `(out, in)`；参数量 `in × out + out` |
| `nn.ReLU()` / `nn.Sigmoid()` / `nn.Tanh()` | 激活函数（模块写法） | 函数写法：`torch.relu`、`torch.sigmoid`、`F.relu` |
| `nn.Sequential(层1, 层2, ...)` | 按顺序串起来 | 结构是一条直线时最省事 |
| 继承 `nn.Module`，写 `__init__` 和 `forward` | 自定义网络 | `__init__` 第一行写 `super().__init__()` |
| `nn.ModuleList([...])` | 装一组层的列表 | 普通 list 里的层不会被登记 |
| `model(x)` | 调用前向 | 不要直接调 `model.forward(x)`，会跳过注册的钩子 |
| `model.parameters()` / `model.named_parameters()` | 所有可训练参数 | 交给优化器；数参数量 |
| `model.state_dict()` | 参数名 → 张量的字典 | 保存、加载模型用（[第 10 章](#ch10)） |
| `model.train()` / `model.eval()` | 训练模式 / 评估模式 | 影响 Dropout、BatchNorm |
| `model.to(device)` | 把所有参数搬到设备上 | 模块是原地搬，返回自身 |

```python
from torch import nn

torch.manual_seed(0)
linear = nn.Linear(in_features=10, out_features=5)
print(linear)                                  # → Linear(in_features=10, out_features=5, bias=True)
print(linear.weight.shape, linear.bias.shape)  # → torch.Size([5, 10]) torch.Size([5])
x = torch.randn(32, 10)                        # 32 个样本，每个 10 维
print(linear(x).shape)                         # → torch.Size([32, 5])
print(torch.allclose(linear(x), x @ linear.weight.T + linear.bias))   # → True


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, n_class):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)   # 赋值给 self 的层，参数会自动登记
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden, n_class)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))  # 输出 logits，softmax 交给损失函数


model = MLP(4, 5, 3)
print(model(torch.randn(32, 4)).shape)         # → torch.Size([32, 3])
for name, p in model.named_parameters():
    print(name, tuple(p.shape))                # → fc1.weight (5, 4) / fc1.bias (5,) / fc2.weight (3, 5) / fc2.bias (3,)
print(sum(p.numel() for p in model.parameters()))   # → 43

# 04 篇第 4 章的网络 4 → 5 → 5 → 3，用 Sequential 写
net = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 5), nn.ReLU(), nn.Linear(5, 3))
print(net(torch.randn(32, 4)).shape, sum(p.numel() for p in net.parameters()))   # → torch.Size([32, 3]) 73

# 训练模式和评估模式
drop = nn.Dropout(p=0.5)
torch.manual_seed(0)
print(drop(torch.ones(8)))         # → tensor([0., 0., 2., 0., 0., 0., 2., 2.])   训练时随机置 0，留下的 ×2
drop.eval()
print(drop(torch.ones(8)))         # → tensor([1., 1., 1., 1., 1., 1., 1., 1.])   评估时原样输出
```

用 `Sequential` 写的网络和 [04 篇第 4 章](../04-ml-dl-basics/README.md#ch04)用 NumPy 手搭的是同一个，参数都是 73 个。层放在普通 list 里会怎样：

```python
class Bad(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4), nn.Linear(4, 2)]                  # 普通 list


class Good(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 2)])


print(len(list(Bad().parameters())), len(list(Good().parameters())))   # → 0 4
```

> [!WARNING]
> **易错**
> - `nn.Linear(in, out)` 的 `weight` 形状是 `(out, in)`，前向算的是 `x @ W.T + b`；手动初始化或加载权重时别把形状写反。
> - `__init__` 里忘了 `super().__init__()`，一给 `self` 赋值层就报 `cannot assign module before Module.__init__() call`。
> - 层放在普通 Python list 里不会被登记：`parameters()` 里没有它们，优化器也就不会更新（上例 `Bad` 是 0 个）。用 `nn.ModuleList` 或 `nn.Sequential`。
> - `model.eval()` 和 `torch.no_grad()` 是两回事：前者切换 Dropout、BatchNorm 的行为，后者关掉计算图。评估时两个都要，评估完要 `model.train()` 切回来。
> - 多分类的 `forward` 直接返回 logits，不要在最后加 softmax：`nn.CrossEntropyLoss` 会自己做（[第 10 章](#ch10)）。

> [!TIP]
> **在大模型里**：「7B」就是 `sum(p.numel() for p in model.parameters())` 约等于 70 亿；Transformer 的 FFN 就是两个 `nn.Linear`（`d → 4d → d`）。LoRA 微调把原来的 `nn.Linear` 冻结，在旁边加两个小矩阵（$d\times r$ 和 $r\times d$，$r$ 很小），只训练它们。推理前别忘了 `model.eval()`，否则 Dropout 还在随机丢弃。

🧪 **读代码题**：784 → 128 → 10 的网络，第一层 `weight` 的形状和总参数量是多少？

```python
net = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
print(net[0].weight.shape, sum(p.numel() for p in net.parameters()))
```

<details><summary>💡 看答案</summary>

```text
torch.Size([128, 784]) 101770
```

`weight` 是 `(out, in)`；参数量 $784\times128+128+128\times10+10=101770$，和 [04 篇第 4 章的读代码题](../04-ml-dl-basics/README.md#ch04)手算的一样。

</details>

[↑ 回目录](#toc)

---

<a id="ch09"></a>

## 📦 9. Dataset 与 DataLoader

> [!NOTE]
> **读法**：`Dataset` 回答「一共几条」和「第 i 条是什么」，`DataLoader` 负责把一条条样本**打乱、分批、堆叠**成 batch。训练时每个 epoch 把 `DataLoader` 遍历一遍，每拿到一个 batch 就做一次梯度下降，这就是小批量 SGD（[最优化第 4 章](../02-math/04-optimization.md#ch04)）。

| 写法 | 作用 | 备注 |
| --- | --- | --- |
| 继承 `Dataset`，实现 `__len__`、`__getitem__` | 自定义数据集 | `__getitem__(i)` 返回第 i 条，通常是 `(x, y)` |
| `TensorDataset(X, y)` | 数据已经是张量时直接包装 | 按第 0 维取样本 |
| `random_split(ds, [0.8, 0.2])` | 随机划分训练集 / 验证集 | 传 `generator` 可以固定划分结果 |
| `DataLoader(ds, batch_size=32, shuffle=True)` | 按 batch 遍历 | 训练集打乱，验证 / 测试集不打乱 |
| `drop_last=True` | 丢掉最后不满一批的 | |
| `num_workers=4` | 用 4 个子进程读数据 | macOS / Windows 上脚本要写在 `if __name__ == "__main__":` 下 |
| `len(loader)` | 一个 epoch 有几个 batch | $\lceil N/\text{batch\_size}\rceil$；`drop_last=True` 时向下取整 |

```python
from torch.utils.data import Dataset, DataLoader, TensorDataset


class XOR(Dataset):
    def __init__(self):
        self.X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        self.y = torch.tensor([0, 1, 1, 0])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


ds = XOR()
print(len(ds), ds[1])                  # → 4 (tensor([0., 1.]), tensor(1))
for xb, yb in DataLoader(ds, batch_size=2):
    print(xb.shape, yb.tolist())       # → torch.Size([2, 2]) [0, 1] / torch.Size([2, 2]) [1, 0]

ds10 = TensorDataset(torch.randn(10, 3), torch.arange(10))
print(len(DataLoader(ds10, batch_size=4)), len(DataLoader(ds10, batch_size=4, drop_last=True)))   # → 3 2
print([len(yb) for _, yb in DataLoader(ds10, batch_size=4)])   # → [4, 4, 2]

g = torch.Generator().manual_seed(0)  # 固定打乱顺序
loader = DataLoader(ds10, batch_size=4, shuffle=True, generator=g)
for epoch in range(2):
    print([yb.tolist() for _, yb in loader])   # → [[3, 7, 5, 2], [0, 8, 1, 6], [9, 4]] / [[1, 3, 2, 7], [5, 9, 0, 6], [4, 8]]
```

> [!WARNING]
> **易错**
> - `__getitem__` 只返回**一条**样本；`DataLoader` 把 `batch_size` 条在第 0 维堆起来：两条 `(2,)` 的 `x` 变成 `(2, 2)`，两个 0 维的 `y` 变成 `(2,)`。
> - 训练集 `shuffle=True`，每个 epoch 重新打乱（上例两轮顺序不同）；验证集、测试集不用打乱。数据按类别排好序时不打乱，一个 batch 里全是同一类，训练会很不稳定。
> - 最后一个 batch 可能不满（上例只有 2 条），把每个 batch 的平均损失再平均会有偏差。课程的做法是 `loss.item() * x.size(0)` 累加，最后除以总样本数。
> - `num_workers > 0` 会开子进程，macOS / Windows 上脚本要放在 `if __name__ == "__main__":` 里，否则报错；在 notebook 里先用默认的 0。
> - 分类标签要是 `int64`（`torch.long`），`CrossEntropyLoss` 才认（[第 10 章](#ch10)）。

> [!TIP]
> **在大模型里**：文本长短不一，不能直接堆叠，要给 `DataLoader` 传 `collate_fn`，把一个 batch 补齐（padding）到同样长度，同时生成 attention mask；多卡训练用 `DistributedSampler`，让每张卡拿到不同的数据。

🧪 **读代码题**：打印什么？

```python
loader = DataLoader(TensorDataset(torch.zeros(10, 3), torch.zeros(10)), batch_size=3)
print(len(loader), [xb.shape[0] for xb, _ in loader])
```

<details><summary>💡 看答案</summary>

```text
4 [3, 3, 3, 1]
```

$\lceil 10/3\rceil=4$ 个 batch，最后一个只有 1 条；加 `drop_last=True` 就只剩 3 个。

</details>

[↑ 回目录](#toc)

---

<a id="ch10"></a>

## 🔄 10. 训练循环

> [!NOTE]
> **读法**：[04 篇第 2 章](../04-ml-dl-basics/README.md#ch02)的五个要素，在 PyTorch 里各有对应的写法。装好以后，训练就是一个双层循环：外层遍历 epoch，内层遍历 batch，每个 batch 做同样的五步。

| 要素 | PyTorch 写法 | 章节 |
| --- | --- | --- |
| 数据 | `Dataset`、`DataLoader` | [第 9 章](#ch09) |
| 模型 | `nn.Module`（`nn.Linear`、`nn.Sequential` 等） | [第 8 章](#ch08) |
| 学习准则 | 损失：`nn.MSELoss`（回归）、`nn.CrossEntropyLoss`（分类）；正则：优化器的 `weight_decay` | 本章 |
| 优化算法 | `optim.SGD`、`optim.Adam`，`lr` 是学习率 | 本章 |
| 评价指标 | 自己写，比如准确率 `(pred == y).float().mean()` | 本章 |

```text
for x, y in train_loader:
    pred = model(x)              # 1. 前向
    loss = loss_fn(pred, y)      # 2. 算损失
    optimizer.zero_grad()        # 3. 清掉上一步的梯度
    loss.backward()              # 4. 反向传播，算出每个参数的梯度
    optimizer.step()             # 5. 按梯度更新参数
```

**回归：线性回归**。用课程「机器学习实战」的 Linear150 数据：$y=1.2x+0.5$ 加噪声，训练集 100 个、测试集 50 个。数据少，每步直接用整个训练集（全批量梯度下降）：

```python
from torch import nn, optim

torch.manual_seed(0)
def linear_data(n, w=1.2, b=0.5, noise=2.0):
    x = torch.empty(n, 1).uniform_(-10, 10)
    return x, w * x + b + noise * torch.randn_like(x)

X_train, y_train = linear_data(100)
X_test, y_test = linear_data(50)

model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

for epoch in range(1, 501):
    loss = loss_fn(model(X_train), y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch in (1, 100, 500):
        print(epoch, round(loss.item(), 4))   # → 1 3.8148 / 100 3.1652 / 500 3.1647

print(round(model.weight.item(), 4), round(model.bias.item(), 4))   # → 1.1314 0.4785   接近真实的 1.2 和 0.5
with torch.no_grad():
    print(round(loss_fn(model(X_test), y_test).item(), 4))          # → 3.486   测试集 MSE，接近噪声的方差 4
```

**分类：两层 MLP**。课程「深度学习实战」用的是 sklearn 的乳腺癌数据，这里换成自己生成的数据，不用装 sklearn：在 $[-2,2)^2$ 里撒 1000 个点，落在半径 $\sqrt2$ 的圆内是 1 类、圆外是 0 类，一条直线分不开，需要隐藏层。按 6:2:2 划分训练 / 验证 / 测试集，验证集准确率创新高时保存参数（运行后当前目录会多出 `best.pt`）：

```python
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
X = torch.rand(1000, 2) * 4 - 2                   # [-2, 2) 里均匀撒点
y = (X.pow(2).sum(dim=1) < 2).long()              # 圆内 1 类、圆外 0 类；标签用 int64
X_train, y_train = X[:600], y[:600]
X_dev, y_dev = X[600:800], y[600:800]
X_test, y_test = X[800:], y[800:]
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))   # 输出 2 个 logits
loss_fn = nn.CrossEntropyLoss()                   # 内部先做 log-softmax，直接传 logits
optimizer = optim.Adam(model.parameters(), lr=0.01)


def evaluate(model, X, y):
    model.eval()                                  # 评估模式
    with torch.no_grad():                         # 不建计算图
        logits = model(X)
        acc = (logits.argmax(dim=1) == y).float().mean().item()
        return round(loss_fn(logits, y).item(), 4), round(acc, 3)


best_acc = 0.0
for epoch in range(1, 31):
    model.train()                                 # 切回训练模式
    for xb, yb in train_loader:
        loss = loss_fn(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    dev_loss, dev_acc = evaluate(model, X_dev, y_dev)
    if dev_acc > best_acc:                        # 验证集上更好，就存下这一版参数
        best_acc = dev_acc
        torch.save(model.state_dict(), "best.pt")
    if epoch % 10 == 0:
        print(epoch, dev_loss, dev_acc)           # → 10 0.1394 0.955 / 20 0.0845 0.985 / 30 0.0668 0.985

model.load_state_dict(torch.load("best.pt", weights_only=True))   # 取回验证集上最好的一版
print(best_acc, evaluate(model, X_test, y_test))  # → 0.99 (0.0785, 0.98)   测试集只在最后用一次
print(model(torch.tensor([[0.0, 0.0], [1.9, 1.9]])).argmax(dim=1))   # → tensor([1, 0])   圆心在圆内，(1.9, 1.9) 在圆外
```

损失函数的两个坑：

```python
logits = torch.tensor([[2.0, 0.5], [0.1, 1.5]])
target = torch.tensor([0, 1])
ce = nn.CrossEntropyLoss()
print(round(ce(logits, target).item(), 4), round(ce(torch.softmax(logits, dim=1), target).item(), 4))   # → 0.2109 0.4306   先做 softmax 就算错了
try:
    ce(logits, target.float())
except RuntimeError as e:
    print(e)                          # → expected target dtype to be Long or Byte, but got Float

p, t = torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0])
print(nn.MSELoss()(p, t).item(), 0.5 * ((p - t) ** 2).mean().item())   # → 2.5 1.25   完整 MSE 和课程里的「一半 MSE」
```

> [!WARNING]
> **易错**
> - **五步的顺序**：`zero_grad()` 要在 `backward()` 之前（放在循环开头也行），忘了写，梯度一直累加，步子越来越大（见读代码题）；`step()` 要在 `backward()` 之后，否则用的是上一步的梯度。
> - `nn.CrossEntropyLoss` 的输入是 **logits**，形状 `(N, C)`；标签是类别下标，形状 `(N,)`、`int64`。先做一次 softmax 再传进去不报错，但损失算错了；标签是 float 直接报错（上例）。
> - `nn.MSELoss` 算的是完整的 MSE；课程「机器学习实战」自己写的 `mean_squared_error` 多乘了 $\frac12$。所以那个 notebook 里训练时打印的 loss（3.16）正好是评价时 error（1.58）的 2 倍，不是训练集上变好了。
> - 评估前 `model.eval()` + `torch.no_grad()`，回到训练要 `model.train()`（上例放在每个 epoch 开头）。
> - 保存 `model.state_dict()`（只有参数），不要 `torch.save(model)`；加载用 `load_state_dict(torch.load(path, weights_only=True))`，要先把同样结构的模型建好。
> - 打印、累加损失用 `loss.item()`；直接累加张量 `total += loss` 会把每一步的计算图都留着，越跑越占内存。

> [!TIP]
> **在大模型里**：预训练、微调大模型也是这五步，只是每一环换成了加强版：优化器用 `AdamW`（`weight_decay` 就是 L2 正则）、学习率先 warmup 再余弦衰减（`lr_scheduler`）、`backward()` 之后用 `clip_grad_norm_` 做梯度裁剪、用 `torch.autocast` 做混合精度、显存不够就梯度累积（[第 7 章](#ch07)）。Hugging Face 的 `Trainer` 把这些都封装好了，读它的源码时，找的就是这五行。

🧪 **读代码题**：忘了 `zero_grad()`，两步之后 `w` 和它的梯度是多少？

```python
w = nn.Parameter(torch.tensor(1.0))
opt = optim.SGD([w], lr=0.1)
for _ in range(2):
    loss = 3 * w
    loss.backward()
    opt.step()
print(round(w.item(), 4), w.grad.item())
```

<details><summary>💡 看答案</summary>

```text
0.1 6.0
```

第一步梯度是 3，$w=1-0.1\times3=0.7$；第二步梯度累加成 6，$w=0.7-0.1\times6=0.1$。每一步都先 `opt.zero_grad()` 的话，结果是 `0.4 3.0`。

</details>

[↑ 回目录](#toc)

---

## 速查：一次训练用到了哪些 PyTorch 写法

| 训练中的环节 | PyTorch 写法 | 本篇 | 原理 |
| --- | --- | --- | --- |
| 准备数据、分批、打乱 | `TensorDataset`、`DataLoader(shuffle=True)` | [第 9 章](#ch09) | [最优化 4：SGD、batch、epoch](../02-math/04-optimization.md#ch04) |
| 模型和数据放到同一设备 | `device`、`.to(device)` | [第 3 章](#ch03) | |
| 前向计算 | `nn.Linear` + 激活函数，`model(x)` | [第 5](#ch05)、[8 章](#ch08) | [04 篇 4、5 章](../04-ml-dl-basics/README.md#ch04) |
| 算损失 | `nn.MSELoss`、`nn.CrossEntropyLoss`（传 logits） | [第 10 章](#ch10) | [04 篇 3、6 章](../04-ml-dl-basics/README.md#ch06) |
| 求梯度 | `optimizer.zero_grad()`、`loss.backward()` | [第 6](#ch06)、[7 章](#ch07) | [04 篇 7 章](../04-ml-dl-basics/README.md#ch07) |
| 更新参数 | `optimizer.step()`、`lr` | [第 10 章](#ch10) | [最优化 3](../02-math/04-optimization.md#ch03)、[04 篇 8 章](../04-ml-dl-basics/README.md#ch08) |
| 评估 | `model.eval()`、`torch.no_grad()`、`argmax`、准确率 | [第 7](#ch07)、[8](#ch08)、[10 章](#ch10) | [04 篇 2 章：评价指标](../04-ml-dl-basics/README.md#ch02) |
| 保存 / 加载 | `torch.save(model.state_dict(), ...)`、`load_state_dict` | [第 10 章](#ch10) | |

<a id="errata"></a>

## notebook 勘误

| 位置 | 原写法 | 问题 / 正确写法 | 笔记位置 |
| --- | --- | --- | --- |
| 1.1.1 末尾 | 「下面尝试定义一个在同一维度上元素数量不等的张量，会抛出异常」 | 后面没有对应的代码格。补上：`torch.tensor([[1, 2], [3, 4, 5]])` 报 `ValueError: expected sequence of length 2 at dim 1 (got 3)` | [第 1 章](#ch01) |
| 1.3 | 只说 `torch.from_numpy` 和原数组共享内存 | 漏了一半：`Tensor.numpy()` 得到的数组同样和张量共享内存，改张量数组也跟着变 | [第 3 章](#ch03) |
| 2.2 第一个代码格 | `c.retain_grad()` 被注释掉了，输出却是 `Tensor c's grad is: tensor(1.)` | 输出来自取消注释时的一次运行（这一格的执行编号是 27，比前面的格子还小，说明是乱序运行的）。按现在的代码运行，`c.grad` 是 `None`，并有 UserWarning | [第 7 章](#ch07) |
| 3 小结 | 「`nn.Module` 与最小训练循环」 | notebook 里只创建了 `nn.Linear` 和 `nn.Sigmoid`，没有训练循环。训练循环在课程「机器学习实战」「深度学习实战」两个 notebook 里，整理在第 10 章 | [第 10 章](#ch10) |
| 节号 | 「1.3.1 张量的访问」「1.3.2 张量的运算」挂在「1.3 张量与 NumPy 数组转换」下面；「1.4 数据集与 Dataset 类」排在第 2 节之后；小结编号是 3 | 应为 1.4、1.5；数据集应为第 3 节，小结为第 4 节 | — |
| 「机器学习实战」1.5 | 「1.5 模型训练 + 评价」 | 只有一段说明，没有代码，前面也没有 1.4 节。实际的训练代码在 1.6（`nn.Linear` + SGD） | [第 10 章](#ch10) |
