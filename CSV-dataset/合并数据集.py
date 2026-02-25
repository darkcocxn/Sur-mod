import csv
import random

csv1 = r'X:\pyproject\Sur-Mod\CSV-dataset\Test_csv.csv'
csv2 = r'X:\pyproject\Sur-Mod\CSV-dataset\opensees_surrogate_dataset_02-21-123.csv'
output_merged = r'X:\pyproject\Sur-Mod\CSV-dataset\merged_dataset.csv'
output_train = r'X:\pyproject\Sur-Mod\CSV-dataset\merged_train.csv'
output_test = r'X:\pyproject\Sur-Mod\CSV-dataset\merged_test.csv'

TEST_RATIO = 0.3
SEED = 42

# ============ 第一步：合并两个 CSV ============
rows = []

with open(csv1, 'r', encoding='utf-8') as f1:
    reader = csv.reader(f1)
    header = next(reader)
    count1 = 0
    for row in reader:
        rows.append(row)
        count1 += 1

with open(csv2, 'r', encoding='utf-8') as f2:
    reader = csv.reader(f2)
    next(reader)  # 跳过表头
    count2 = 0
    for row in reader:
        rows.append(row)
        count2 += 1

# 保存合并后的完整数据集
with open(output_merged, 'w', newline='', encoding='utf-8') as fout:
    writer = csv.writer(fout)
    writer.writerow(header)
    writer.writerows(rows)

print(f"csv1: {count1} 行")
print(f"csv2: {count2} 行")
print(f"合并后: {len(rows)} 行")
print(f"已保存到: {output_merged}")

# ============ 第二步：随机拆分训练集和测试集 ============
random.seed(SEED)
indices = list(range(len(rows)))
random.shuffle(indices)

test_size = int(len(rows) * TEST_RATIO)
test_indices = set(indices[:test_size])

train_rows = []
test_rows = []
for i, row in enumerate(rows):
    if i in test_indices:
        test_rows.append(row)
    else:
        train_rows.append(row)

with open(output_train, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(train_rows)

with open(output_test, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(test_rows)

print(f"\n测试集比例: {TEST_RATIO*100:.0f}%")
print(f"训练集: {len(train_rows)} 行 -> {output_train}")
print(f"测试集: {len(test_rows)} 行 -> {output_test}")
