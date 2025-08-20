#!/usr/bin/env python 
# -*- coding:utf-8 -*-
# Since - 2025/2/5
import os
import shutil

# 获取当前工作目录
current_directory = os.getcwd()

# 遍历当前目录下的所有文件和文件夹
for item in os.listdir(current_directory):
    # 检查是否是以 "log" 为前缀的文件夹
    # if os.path.isdir(item) and item.startswith("log"):
    if os.path.isdir(item) and 'log' in item:
        # 删除该文件夹及其内容
        # shutil.rmtree(item)
        print(f"已删除文件夹: {item} 📁✌️")

print("清理完成！")
