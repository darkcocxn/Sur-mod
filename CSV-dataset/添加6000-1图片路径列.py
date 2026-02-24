# -*- coding: utf-8 -*-
"""
向两个CSV数据集中添加新列 image_path_6000_1，
将 image_path 列中的 6000/ 目录映射到 6000-1/ 目录（小波图绘制脚本输出）。
"""

import os
import pandas as pd

# ── 配置 ──────────────────────────────────────────────
NEW_IMAGE_DIR = r'X:\pyproject\Sur-Mod\地震波小波图\6000-1'
NEW_COL_NAME = 'image_path_6000_1'

CSV_FILES = [
    r'X:\pyproject\Sur-Mod\CSV-dataset\opensees_surrogate_dataset_02-21-123.csv',
    r'X:\pyproject\Sur-Mod\CSV-dataset\Test_csv.csv',
]
# ─────────────────────────────────────────────────────

# 预加载 6000-1 目录中的文件集合，用于校验
existing_files = set(os.listdir(NEW_IMAGE_DIR))
print(f"6000-1 目录中共有 {len(existing_files)} 张图片")

for csv_path in CSV_FILES:
    print(f"\n处理: {os.path.basename(csv_path)}")
    df = pd.read_csv(csv_path)
    print(f"  读取行数: {len(df)}")

    # 从 image_path 提取文件名，拼接到 6000-1 目录
    new_paths = []
    missing_count = 0
    for orig_path in df['image_path']:
        filename = os.path.basename(orig_path)
        if filename not in existing_files:
            missing_count += 1
        new_paths.append(os.path.join(NEW_IMAGE_DIR, filename).replace('\\', '/'))

    df[NEW_COL_NAME] = new_paths

    if missing_count > 0:
        print(f"  警告: {missing_count} 行对应的图片在 6000-1 目录中不存在")
    else:
        print(f"  所有行均在 6000-1 目录中找到对应图片")

    df.to_csv(csv_path, index=False)
    print(f"  已保存，新列 '{NEW_COL_NAME}' 已添加")

    # 验证
    print(f"  列名: {list(df.columns)}")
    print(f"  示例: {df[NEW_COL_NAME].iloc[0]}")

print("\n全部完成。")
