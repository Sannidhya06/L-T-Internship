import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

# My Python Practice

name = "Sannidhya"
internship = "L&T Internship"

print("Hello,", name)
print("Welcome to", internship)

# Basic calculations
a = 20
b = 10

print("Addition:", a + b)
print("Subtraction:", a - b)
print("Multiplication:", a * b)
print("Division:", a / b)

# Student Marks Calculator

def calculate_average(marks):
    total = sum(marks)
    average = total / len(marks)
    return average


student_marks = [85, 90, 78, 92, 88]

average = calculate_average(student_marks)

print("Student Marks:", student_marks)
print("Total Marks:", sum(student_marks))
print("Average Marks:", average)