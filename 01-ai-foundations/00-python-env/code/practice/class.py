# class 示例
class Person:
    def __init__(self, name, age):
        self.name = name
        self.age = age

    def greet(self):
        return "Hello, my name is " + self.name + " and I am " + str(self.age) + " years old."

person = Person("Xinyu", 25)
print(person.greet())

# 继承示例
class Student(Person):
    def __init__(self, name, age, grade):
        super().__init__(name, age)
        self.grade = grade

    def greet(self):
        return "Hello, my name is " + self.name + " and I am " + str(self.age) + " years old. I am in grade " + self.grade + "."

student = Student("Xinyu", 25, "A")
print(student.greet())

# 私有属性
class PrivatePerson:
    def __init__(self, name, age):
        # 弱隐藏
        # 使用单下划线前缀表示私有属性
        # 强隐藏
        # 使用双下划线前缀表示私有属性，Python 会进行名称修饰（name mangling）
        self.__name = name
        self.__age = age

    def greet(self):
        return "Hello, my name is " + self.__name + " and I am " + str(self.__age) + " years old."

private_person = PrivatePerson("Xinyu", 25)
print(private_person.greet())