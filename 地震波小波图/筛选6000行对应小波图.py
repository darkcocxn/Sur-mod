"""
根据 地震波原始文件/6000 目录下的txt文件名，
筛选本目录下对应的同名png小波图，复制到 ./6000 目录下
"""
import os
import shutil

# 路径设置
script_dir = os.path.dirname(os.path.abspath(__file__))
ref_dir = os.path.join(os.path.dirname(script_dir), "地震波原始文件", "6000")
dst_dir = os.path.join(script_dir, "6000")

# 创建目标目录
os.makedirs(dst_dir, exist_ok=True)

# 读取参考目录下的txt文件名（去掉扩展名），构建集合
ref_names = set()
for f in os.listdir(ref_dir):
    if f.endswith(".txt"):
        ref_names.add(os.path.splitext(f)[0])

print(f"参考目录中共有 {len(ref_names)} 个txt文件")

# 遍历小波图目录，匹配同名文件
count = 0
for filename in sorted(os.listdir(script_dir)):
    if not filename.endswith(".png"):
        continue
    stem = os.path.splitext(filename)[0]
    if stem in ref_names:
        shutil.copy2(os.path.join(script_dir, filename), os.path.join(dst_dir, filename))
        count += 1
        print(f"[✓] {filename}")

print(f"\n共匹配并复制 {count} 个小波图到: {dst_dir}")
