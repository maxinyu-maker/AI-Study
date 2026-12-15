# 创建
import numpy as np

# print("version:", np.__version__)

# # 创建数组
# a1 = np.array([1, 2, 3])
# a2 = np.array([[1, 2.0, 3], [4, 5, 6]], dtype = np.float64)
# print(a1)
# print(a2)
# print(a1.dtype)
# print(a2.dtype)

# # tuple
# b = np.array((1, 2, 3))
# print(b)

# # arange
# c1 = np.arange(12).reshape(3, 4)
# print(c1)

# c2 = np.arange(1000, 1024, 2).reshape(3, 2, 2)
# print(c2)

# # linspace & logspace
# # linspace: 生成等间距的数组
# # logspace: 生成等比数组
# d1 = np.linspace(0, 1, 5)
# print(d1)

# d2 = np.logspace(0, 2, 5)
# print(d2)

# # Array 的判断
# e = np.array([[1, 2, 3], [4, 5, 6]])
# print(np.ndim(e))  # 判断数组的维度
# print(np.shape(e))  # 判断数组的形状
# print(np.size(e))   # 判断数组的元素个数
# print(e.any())  # 判断数组中是否存在非零元素

# # ones & zeros
# g = np.zeros((2, 4))
# print(g)
# f = np.ones((3, 3))
# print(f)
# f1 = np.zeros_like(g)
# print(f1)

# # random
# # 生成 2x3 的随机数组，元素在 0-1 之间
# h = np.random.rand(2, 3)
# print(h)

# # 单个随机数
# h1 = np.random.rand()
# print(h1)

# # 生成 2x3 的随机数组，元素在 0-1 之间
# h2 = np.random.random((2, 3))
# print(h2)

# # -1 到 1 之间的随机数组
# h3 = np.random.uniform(-1, 1, (2, 3))
# print(h3)

# # 整数
# h4 = np.random.randint(0, 10, (2, 3))
# print(h4)

# # 正态分布随机数组
# h5 = np.random.normal(2, 3, (2, 3))
# print(h5)

# # 新用法：使用 Generator 对象生成随机数
# rng = np.random.default_rng()
# h6 = rng.random((2, 4))
# print(h6)

# # 使用 Generator 对象生成整数随机数组
# h7 = rng.integers(0, 10, (2, 4))
# print(h7)

# # 高斯分布随机数组
# h8 = rng.standard_normal((2, 4))
# print(h8)

# # 文件写入 和 读取
# # 写入文件
# data = np.array([[1, 2, 3], [4, 5, 6]])
# np.savetxt("data.txt", data)

# # 读取文件
# data_read = np.loadtxt("data.txt")
# print(data_read)

# # 统计 与 属性
# e = np.array([[1, 2, 3], [4, 5, 6]])
# print(np.ndim(e))  # 判断数组的维度
# print(np.shape(e))  # 判断数组的形状
# print(np.size(e))   # 判断数组的元素个数
# print(np.sum(e))  # 求和
# print(np.sum(e, axis=0))  # 求和（按列）
# print(np.sum(e, axis=1))  # 求和（按行）
# print(np.mean(e))  # 均值
# print(np.median(e))  # 中位数
# print(np.std(e))  # 标准差:方差开平方，表示数据的典型波动范围。
# print(np.var(e))  # 方差: 衡量数据偏离平均值的平方程度。（每个数据与平均值的差，先平方，再求平均）。
# print(np.min(e))  # 最小值
# print(np.max(e))  # 最大值

# # 形状 和 转换
# f = np.array([[1, 2, 3], [4, 5, 6]])
# # 打平
# f_flattened1 = f.flatten()  # 将数组打平成一维数组
# print('f_flattened', f_flattened1)

# # 扩充维度
# f_expanded = np.expand_dims(f, axis=0)  # 在指定位置增加一个维度
# print('f_expanded', f_expanded)

# # squeeze: 移除数组中大小为 1 的维度
# f_squeezed = np.squeeze(f_expanded)
# print('f_squeezed', f_squeezed)

# print(f.shape)  # 输出数组的形状
# f_reshaped = f.reshape(3, -1)  # 改变数组的形状，-1 s表示自动计算该维度的大小
# print('f_reshaped', f_reshaped)
# f_transposed1 = f.T  # 转置数组
# print('f_transposed', f_transposed1)

# # 反序数组
# g = np.array([[1, 2, 3], [4, 5, 6]])

# # str: 将数组转换为字符串表示
# g_str = '123';
# print('g_str_reversed', g_str[:: -1])

# g_flipped = np.flip(g)
# print('g_flipped', g_flipped)

# # 反转数组的行
# g_flipped_rows = np.flip(g, axis=0)
# print('g_flipped_rows', g_flipped_rows)
# print('g_flipped_rows', g[::-1])


# # 反转数组的列
# g_flipped_cols = np.flip(g, axis=1)
# print('g_flipped_cols', g_flipped_cols)
# print('g_flipped_cols', g[:, ::-1])

# # 转置数组( 3 * 2 的数组转置为 2 * 3 的数组)
# h = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
# # 转置数组
# h_transposed = h.T
# print('h_transposed', h_transposed)
# print('h_transposed_np', np.transpose(h))
# # 任意维度转置
# h_transposed_axes = np.transpose(h.reshape(1,2,3,2,1), axes = (1, 0, 2, 3, 4))
# print('h_transposed_axes', h_transposed_axes)

# # 分解 与 组合 
# rng = np.random.default_rng(23)
# h = rng.integers(0, 10, (5, 4))
# print('h', h)
# print('h-顺序', h[0:2 , 1:3])
# print('h-离散', h[[1, 3], 0])
# print('h-间隔', h[0:4:2, 0:3:2])
# h1 = rng.integers(0, 10, (2, 4))
# h2 = rng.integers(0, 10, (2, 4))
# print('h1', h1)
# print('h2', h2)
# # 拼接
# h_concat_rows = np.concatenate((h1, h2), axis=0)
# print('h_concat_rows', h_concat_rows)
# h_concat_cols = np.concatenate((h1, h2), axis=1)
# print('h_concat_cols', h_concat_cols)

# h_stack_rows = np.stack((h1, h2), axis=0)
# print('h_stack_rows', h_stack_rows)
# h_stack_cols = np.stack((h1, h2), axis=1)
# print('h_stack_cols', h_stack_cols)

# # 重复 & 分拆
# rng = np.random.default_rng(23)
# i = rng.integers(0, 10, (5, 4))
# print('i', i)
# i_repeated_rows = np.repeat(i, 2, axis=0)
# print('i_repeated_rows', i_repeated_rows)
# i_repeated_cols = np.repeat(i, 2, axis=1)
# print('i_repeated_cols', i_repeated_cols)
# i_tiled = np.tile(i, (2, 2))
# print('i_tiled', i_tiled)
# i_split_rows = np.array_split(i, 2, axis=0)
# print('i_split_rows', i_split_rows)
# i_split_cols = np.array_split(i, 2, axis=1)
# print('i_split_cols', i_split_cols)

# # 筛选 和 过滤
# rng = np.random.default_rng(23)
# j = rng.integers(0, 10, (5, 4))
# print('j', j)
# print('j > 5', j > 5)
# print('j > 5 - route', np.where(j > 5))
# print('j > 5 - 填充 ', np.where(j > 5, j, -1)) # 不满足条件的填充为 -1
# print('j > 5 - 提取', np.extract(j > 5, j))
# print('j > 5 - 去重', np.unique(j))
# print('j > 5 - 抽样', np.random.choice(4,2, replace=False, p=[0.1, 0.2, 0.3, 0.4]))