"""
从CSV数据集中提取txt文件行数为6000的数据
生成新的筛选后的数据集
"""

import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm


# ==================== 可调参数 ====================
# 原始CSV数据集路径
INPUT_CSV = r'X:\pyproject\Sur-Mod\CVS数据集\opensees_surrogate_dataset_1-31-2.csv'

# 输出CSV数据集路径
OUTPUT_CSV = r'X:\pyproject\Sur-Mod\CVS数据集\opensees_surrogate_dataset_6000.csv'

# txt文件列名
TXT_COL = 'txt_path'

# 目标行数
TARGET_LINE_COUNT = 6000
# =================================================


def count_lines(file_path):
    """快速统计文件行数"""
    try:
        with open(file_path, 'r') as f:
            return sum(1 for _ in f)
    except Exception as e:
        print(f"错误读取 {file_path}: {e}")
        return -1


def main():
    print(f"\n{'='*60}")
    print("📊 筛选6000行txt文件对应的数据集")
    print(f"{'='*60}")
    print(f"输入: {INPUT_CSV}")
    print(f"输出: {OUTPUT_CSV}")
    print(f"目标行数: {TARGET_LINE_COUNT}")
    print(f"{'='*60}\n")
    
    # 读取CSV
    print(">>> 读取原始CSV...")
    df = pd.read_csv(INPUT_CSV)
    print(f">>> 原始数据: {len(df)} 条")
    
    # 获取唯一的txt文件路径
    unique_txt_paths = df[TXT_COL].unique()
    print(f">>> 唯一txt文件: {len(unique_txt_paths)} 个")
    
    # 统计每个txt文件的行数
    print("\n>>> 检查txt文件行数...")
    valid_txt_paths = set()
    
    for txt_path in tqdm(unique_txt_paths, desc="检查文件"):
        line_count = count_lines(txt_path)
        if line_count == TARGET_LINE_COUNT:
            valid_txt_paths.add(txt_path)
    
    print(f"\n>>> 符合条件的txt文件: {len(valid_txt_paths)} 个")
    
    # 筛选数据
    print(">>> 筛选数据...")
    df_filtered = df[df[TXT_COL].isin(valid_txt_paths)].reset_index(drop=True)
    
    print(f">>> 筛选后数据: {len(df_filtered)} 条")
    
    # 保存新CSV
    print(f"\n>>> 保存到 {OUTPUT_CSV}...")
    df_filtered.to_csv(OUTPUT_CSV, index=False)
    
    # 输出统计
    print(f"\n{'='*60}")
    print("✅ 完成!")
    print(f"{'='*60}")
    print(f"原始数据条数: {len(df)}")
    print(f"筛选后条数: {len(df_filtered)}")
    print(f"保留比例: {len(df_filtered)/len(df)*100:.1f}%")
    print(f"唯一txt文件: {len(valid_txt_paths)} 个")
    print(f"输出文件: {OUTPUT_CSV}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
