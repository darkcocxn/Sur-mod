"""
从 6000 目录随机挑选 40 个文件，将 CSV 中对应的行剪切出来生成 Test_csv，
同时将原 CSV 中移除这些行后保存回原文件。
"""

import os
import random
import csv

# ========== 配置 ==========
EARTHQUAKE_DIR = r"X:\pyproject\Sur-Mod\Origin-earthquake-file\6000"
SOURCE_CSV = r"X:\pyproject\Sur-Mod\CVS-dataset\opensees_surrogate_dataset_02-21-123.csv"
TEST_CSV = r"X:\pyproject\Sur-Mod\CVS-dataset\Test_csv.csv"
NUM_FILES = 40
RANDOM_SEED = 42  # 固定种子以便复现，如需每次不同可注释此行
# ==========================

def main():
    # 1. 获取 6000 目录下的所有文件名
    all_files = [f for f in os.listdir(EARTHQUAKE_DIR) if os.path.isfile(os.path.join(EARTHQUAKE_DIR, f))]
    print(f"6000 目录下共有 {len(all_files)} 个文件")

    if len(all_files) < NUM_FILES:
        raise ValueError(f"目录中只有 {len(all_files)} 个文件，不足 {NUM_FILES} 个")

    # 2. 随机选取 40 个文件
    random.seed(RANDOM_SEED)
    selected_files = set(random.sample(all_files, NUM_FILES))
    print(f"随机选取了 {len(selected_files)} 个文件:")
    for f in sorted(selected_files):
        print(f"  {f}")

    # 3. 读取 CSV，按文件名匹配分成两组
    test_rows = []
    remaining_rows = []

    with open(SOURCE_CSV, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)

        # 找到 txt_path 列的索引
        txt_path_idx = header.index("txt_path")
        print(f"\ntxt_path 列索引: {txt_path_idx}")

        for row in reader:
            # 从 txt_path 中提取文件名
            txt_path = row[txt_path_idx]
            filename = os.path.basename(txt_path)

            if filename in selected_files:
                test_rows.append(row)
            else:
                remaining_rows.append(row)

    print(f"\n匹配到的测试集行数: {len(test_rows)}")
    print(f"剩余训练集行数: {len(remaining_rows)}")
    print(f"总行数: {len(test_rows) + len(remaining_rows)}")

    # 4. 写入 Test_csv
    with open(TEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(test_rows)
    print(f"\n测试集已保存到: {TEST_CSV}")

    # 5. 将剩余数据写回原 CSV（即"剪切"操作）
    with open(SOURCE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(remaining_rows)
    print(f"原数据集已更新（移除了测试集数据）: {SOURCE_CSV}")

    # 6. 统计每个被选文件匹配到的行数
    print("\n--- 各文件匹配行数统计 ---")
    file_counts = {}
    for row in test_rows:
        fn = os.path.basename(row[txt_path_idx])
        file_counts[fn] = file_counts.get(fn, 0) + 1
    for fn in sorted(file_counts.keys()):
        print(f"  {fn}: {file_counts[fn]} 行")

    unmatched = selected_files - set(file_counts.keys())
    if unmatched:
        print(f"\n⚠️ 以下选中文件在 CSV 中未找到匹配行:")
        for fn in sorted(unmatched):
            print(f"  {fn}")


if __name__ == "__main__":
    main()
