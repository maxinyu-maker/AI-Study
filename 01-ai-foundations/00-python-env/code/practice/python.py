
# name = "Xinyu"
# longtext = """
# This is a long text.
# """

# print("name", name)
# print("longtext", longtext)


# for i in range(1,10,2):
#     print("Iteration", i)


# guess_num = int(input("Guess a number(1-10): "))
# count = 0;
# while(guess_num != 7):
#     if (guess_num < 7):
#         print("Too low!")
#     else:
#         print("Too high!")
#     if(count >= 5):
#         print("You have used all 5 attempts.")
#         break
#     count += 1
#     guess_num = int(input("Guess a number(1-10): "))
# print("Congratulations! You guessed the correct number.")



# # list example
# my_list = [1, 2, 3, 4, 5]
# for item in my_list:
#     print(item)

# # 切片
# print(my_list[0:-2]);

# # 扩充 & 追加 & 插入
# my_list.append(6)
# my_list.extend([7, 8, 9])
# my_list.insert(0, 99)
# print(my_list)

# # 删除
# my_list.remove(99)
# del my_list[0]
# print(my_list)



# tuple example - 不可变
# my_tuple = (1, 2, 3, 4, 5)
# for item in my_tuple:
#     print(item)

# 字典 - 遍历
# my_dict = {"name": "Xinyu", "age": 25, "city": "Beijing"}

# for key in my_dict:
#     print(key, my_dict[key])
# for key in my_dict.keys():
#     print(key)
# for value in my_dict.values():
#     print(value)
# for key, value in my_dict.items():
#     print(key, value)
    
# # 修改
# my_dict["age"] = 26
# print(my_dict)

# # 添加新的键值对
# my_dict["country"] = "China"
# print(my_dict)

# # 删除
# del my_dict["city"]
# print(my_dict)
# my_dict.pop("age")
# print(my_dict)

# # 合并
# my_dict.update({"age": 27, "city": "Shanghai"})
# print(my_dict)

# # 清空字典
# my_dict.clear()
# print(my_dict)

# #dict 示例
# my_dict = dict(name="Xinyu", age=25, city="Beijing");  # noqa: C408
# print(my_dict)  

# list 和 tuple 不能初始化，可以类型转换

# 集合示例
# my_set = {1, 2, 3, 4, 5}
# for item in my_set:
#     print(item)

# # 集合操作
# my_set.add(6)
# my_set.remove(2)
# print(my_set)

# # 集合的交集、并集、差集
# set1 = {1, 2, 3, 4, 5}
# set2 = {4, 5, 6, 7, 8}
# print("交集:", set1 & set2)
# print("并集:", set1 | set2)
# print("差集 (set1 - set2):", set1 - set2)
# print("差集 (set2 - set1):", set2 - set1)

# # 集合的对称差集
# print("对称差集 (set1 ^ set2):", set1 ^ set2)


# 函数示例
# def greet(name):
#     return "Hello, " + name + "!"

# print(greet("Xinyu"))

# # 不确定参数示例
# # *args  - 用于传递可变数量的位置参数（以元组的形式接收）
# def greet_multiple(*names):
#     return "Hello, " + ", ".join(names) + "!"

# print(greet_multiple("Xinyu", "Alice", "Bob"))

# # 关键字参数示例
# # **kwargs - 用于传递可变数量的关键字参数（以字典的形式接收）
# def greet_with_keywords(**kwargs):
#     return "Hello, " + ", ".join(kwargs.values()) + "!"

# print(greet_with_keywords(name1="Xinyu", name2="Alice", name3="Bob"))

# 全局变量 & 局部变量示例
x = 10  # 全局变量

def test_scope():
    global x
    x = 20  # 修改全局变量
    y = 30  # 局部变量
    print("Inside function: x =", x, "y =", y)

test_scope()
print("Outside function: x =", x)