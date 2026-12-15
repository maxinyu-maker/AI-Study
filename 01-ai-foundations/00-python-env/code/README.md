# 原始代码

[复习笔记](../README.md) 用到的原始材料。`course/` 是课程代码，`practice/` 是自己跟着写的练习。

> [!NOTE]
> **脱敏**：除了这一处，其余内容原样复制。课程里出现的讲师名，连同它的拼音和缩写，统一换成了化名“王小明”（`wangxiaoming`、`wxm`）。代码和运行输出一起改了，输出里经过 JSON 转义、UTF-8 编码、pickle 序列化的形式也重新核对过，和代码一致。

| 文件 | 内容 | 对应笔记 |
| --- | --- | --- |
| [course/learn_python.ipynb](course/learn_python.ipynb) | 课程 notebook，带运行输出：变量与运算、条件与循环、数据类型、函数、类、模块、文件、正则、json 与 pickle、异常、并发、格式化与字符串、推导式、生成器、装饰器 | 全部 |
| [course/file.py](course/file.py)、[course/mydir/](course/mydir/) | notebook 模块一节导入的模块和包 | [第 7 章](../README.md#ch07) |
| [course/imgs/](course/imgs/) | notebook 里的 4 张表：运算符、判断条件、复合条件、正则表达式 | [第 1](../README.md#ch01)、[2](../README.md#ch02)、[6 章](../README.md#ch06) |
| [practice/python.py](practice/python.py) | 变量、循环、猜数字、四种容器、函数参数、作用域 | [第 1–4 章](../README.md#ch01) |
| [practice/class.py](practice/class.py) | 类、继承、`super()`、双下划线属性 | [第 8 章](../README.md#ch08) |
| [practice/file.py](practice/file.py) | 文本和二进制读写、`os` 目录操作 | [第 6 章](../README.md#ch06) |
| [practice/regularExpression.py](practice/regularExpression.py) | 正则、json、pickle、`try` / `except` | [第 5](../README.md#ch05)、[6 章](../README.md#ch06) |
| [practice/thread.py](practice/thread.py) | 线程、进程、协程、进程池 | [第 10 章](../README.md#ch10) |

> [!WARNING]
> **运行前注意**
> - 在文件所在的目录里运行：notebook 里的 `import file`、`from mydir import ...` 和图片路径都相对 `course/`；`practice/file.py` 会遍历当前目录。
> - `python.py`、`file.py`、`regularExpression.py` 里有一部分代码是注释掉的，取消注释再运行。
> - notebook 运行时会在 `course/` 里生成 `new_tmp_file.txt`、`new_tmp_bin_file.txt`、`data.json`、`data.pkl`；多进程的两格要先 `pip install multiprocess`。
> - notebook 有两格在新内核里会报错：生成器一节读的 `sample_server.txt` 不在材料里（`FileNotFoundError`）；模块一节的 `print(global_var)` 依赖内核里的旧变量（`NameError`，见[第 7 章](../README.md#ch07)）。
> - 代码里其他已知问题记在笔记各章的 Warning 框里，如 `thread.py` 少了入口判断（[第 10 章](../README.md#ch10)）、猜数字 `break` 后仍打印“猜对了”（[第 2 章](../README.md#ch02)）。
