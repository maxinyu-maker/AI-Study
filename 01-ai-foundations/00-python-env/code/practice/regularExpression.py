# # 正则表达式示例
# import re

# # 匹配数字示例
# text = "There are 123 numbers in this 456 string."
# numbers = re.findall(r'\d+', text)
# print(numbers)

# # 匹配邮箱示例
# text = "Contact us at support@example.com or sales@example.com."
# emails = re.findall(r'\b[\w.-]+@[\w.-]+\.\w+\b', text)
# print(emails)
# # 匹配网址示例
# text = "Visit https://www.example.com or http://example.org for more info."
# urls = re.findall(r'\bhttps?://[\w.-]+\.\w+\b', text)
# print(urls)

# # 匹配手机号示例
# text = "Call us at 123-456-7890 or 987-654-3210."
# phone_numbers = re.findall(r'\b\d{3}-\d{3}-\d{4}\b', text)
# print(phone_numbers)

# # 替换示例
# text = "Hello, World!"
# new_text = re.sub(r'World', 'Python', text)
# print(new_text)

# json 序列化
import json
data = {"name": "Alice", "age": 25, "city": "New York"}
json_string = json.dumps(data)
print(json_string)

# json 反序列化
json_string = '{"name": "Alice", "age": 25, "city": "New York"}'
data = json.loads(json_string)
print(data)

#pickle 序列化
import pickle
data = {"name": "Alice", "age": 25, "city": "New York"}
pickle_string = pickle.dumps(data)
print(pickle_string)
print(type(pickle_string))

#pickle 反序列化
pickle_string = pickle.dumps(data)
data = pickle.loads(pickle_string)
print(data)

# try-except 示例
try:
    result = 10 / 0
except Exception as e:
    print("Error:", e)
finally:
    print("Execution completed.")