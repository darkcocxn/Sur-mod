"""
筛选包含6000行数据的地震波txt文件，复制到 ./6000 目录下
"""
import os
import shutil

# 当前脚本所在目录（地震波原始文件目录）
src_dir = os.path.dirname(os.path.abspath(__file__))
dst_dir = os.path.join(src_dir, "../../archive/archive-root-level-earthquake-waves/6000")

# 创建目标目录
os.makedirs(dst_dir, exist_ok=True)

count = 0
total = 0

for filename in sorted(os.listdir(src_dir)):
    if not filename.endswith(".txt"):
        continue
    filepath = os.path.join(src_dir, filename)
    if not os.path.isfile(filepath):
        continue
    total += 1

    # 统计行数
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = sum(1 for _ in f)

    if lines == 6000:
        shutil.copy2(filepath, os.path.join(dst_dir, filename))
        count += 1
        print(f"[✓] {filename}  ({lines} 行)")

print(f"\n共扫描 {total} 个txt文件，筛选出 {count} 个包含6000行的文件，已复制到: {dst_dir}")
