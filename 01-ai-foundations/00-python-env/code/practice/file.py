# # 文件操作示例
# with open("./example.txt", "w") as f:
#     f.write("Hello, World!\n 123")

# with open("./example.txt", "r") as f:
#     content = f.read()
#     print(content)
#     for line in f:
#         print(line)
        
# 写二进制文件示例
# with open("./example.bin", "wb") as f:
#     raw_data = "Hello, World!\n 456"
#     bytes_data = raw_data.encode('gbk')
#     f.write(bytes_data)

# with open("./example.bin", "rb") as f:
#     content = f.read()
#     print(content)
#     print(content.decode('gbk'))

import os

# 获取当前工作目录
print(os.listdir())

# 创建目录示例
os.makedirs("./new_directory", exist_ok=True)

# 删除目录示例
os.rmdir("./new_directory")

# 遍历文件夹示例
for root, dirs, files in os.walk("."):
    for file in files:
        print(os.path.join(root, file))