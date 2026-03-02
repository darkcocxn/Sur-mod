# -*- coding: utf-8 -*-
"""
数据集校验脚本 - 用于检查 CSV 数据集是否可用于 多模态-1DCNN-指定训练比例.py 训练

校验项目:
  1. CSV 文件是否存在且可读
  2. 必需列是否齐全
  3. 数据类型和缺失值检查
  4. txt_path 列指向的文件是否存在
  5. txt 文件数据长度是否为 SEQ_LENGTH (6000)
  6. txt 文件数据是否为有效数值 (无 NaN / Inf)
  7. 标量特征列的数值范围统计
  8. 标签列 (max_drift_ratio) 的合理性检查
"""

import os
import sys
import numpy as np
import pandas as pd
from collections import Counter

# ==============================================================================
# 配置 (与训练脚本保持一致)
# ==============================================================================
CSV_PATH = r'/CSV-dataset\opensees_surrogate_dataset_6000.csv'
SCALAR_COLS = ['floor_mass', 'floor_height', 'k_base_1_4', 'Fy_add']
TXT_COL = 'txt_path'
LABEL_COL = 'max_drift_ratio'
SEQ_LENGTH = 6000
REQUIRED_COLS = SCALAR_COLS + [TXT_COL, LABEL_COL]

# 抽样检查txt文件数量上限 (设为 None 则检查全部)
TXT_CHECK_LIMIT = None


# ==============================================================================
# 辅助函数
# ==============================================================================
def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_pass(msg):
    print(f"  ✅ {msg}")


def print_fail(msg):
    print(f"  ❌ {msg}")


def print_warn(msg):
    print(f"  ⚠️  {msg}")


def print_info(msg):
    print(f"  ℹ️  {msg}")


# ==============================================================================
# 校验函数
# ==============================================================================
def check_csv_exists(csv_path):
    """检查 CSV 文件是否存在"""
    print_header("1. CSV 文件存在性检查")
    if os.path.isfile(csv_path):
        size_mb = os.path.getsize(csv_path) / (1024 * 1024)
        print_pass(f"CSV 文件存在: {csv_path}")
        print_info(f"文件大小: {size_mb:.2f} MB")
        return True
    else:
        print_fail(f"CSV 文件不存在: {csv_path}")
        return False


def check_csv_readable(csv_path):
    """检查 CSV 是否可读, 返回 DataFrame 或 None"""
    print_header("2. CSV 文件可读性检查")
    try:
        df = pd.read_csv(csv_path)
        print_pass(f"CSV 读取成功, 共 {len(df)} 行, {len(df.columns)} 列")
        print_info(f"列名: {list(df.columns)}")
        return df
    except Exception as e:
        print_fail(f"CSV 读取失败: {e}")
        return None


def check_required_columns(df):
    """检查必需列是否齐全"""
    print_header("3. 必需列检查")
    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if not missing:
        print_pass(f"全部 {len(REQUIRED_COLS)} 个必需列均存在")
        return True
    else:
        print_fail(f"缺少以下列: {missing}")
        return False


def check_missing_values(df):
    """检查缺失值"""
    print_header("4. 缺失值检查")
    all_ok = True

    for col in REQUIRED_COLS:
        nan_count = df[col].isna().sum()
        if nan_count > 0:
            print_fail(f"列 '{col}' 有 {nan_count} 个缺失值 ({nan_count/len(df)*100:.1f}%)")
            all_ok = False
        else:
            print_pass(f"列 '{col}' 无缺失值")

    total_nan_rows = df[REQUIRED_COLS].isna().any(axis=1).sum()
    if total_nan_rows > 0:
        print_warn(f"共 {total_nan_rows} 行存在缺失值 (dropna 后剩 {len(df) - total_nan_rows} 行)")
    return all_ok


def check_scalar_columns(df):
    """检查标量特征列的数据类型和范围"""
    print_header("5. 标量特征列检查")
    all_ok = True

    for col in SCALAR_COLS:
        # 检查是否可转为数值
        numeric = pd.to_numeric(df[col], errors='coerce')
        non_numeric_count = numeric.isna().sum() - df[col].isna().sum()

        if non_numeric_count > 0:
            print_fail(f"列 '{col}' 有 {non_numeric_count} 个非数值项")
            all_ok = False
        else:
            vals = numeric.dropna()
            if len(vals) > 0:
                has_inf = np.isinf(vals.values.astype(np.float64)).sum()
                if has_inf > 0:
                    print_fail(f"列 '{col}' 有 {has_inf} 个 Inf 值")
                    all_ok = False
                else:
                    print_pass(f"列 '{col}' 数值合法  |  "
                               f"范围: [{vals.min():.4f}, {vals.max():.4f}]  |  "
                               f"均值: {vals.mean():.4f}  |  标准差: {vals.std():.4f}")
    return all_ok


def check_label_column(df):
    """检查标签列的合理性"""
    print_header("6. 标签列 (max_drift_ratio) 检查")
    all_ok = True

    numeric = pd.to_numeric(df[LABEL_COL], errors='coerce')
    non_numeric_count = numeric.isna().sum() - df[LABEL_COL].isna().sum()

    if non_numeric_count > 0:
        print_fail(f"标签列有 {non_numeric_count} 个非数值项")
        all_ok = False

    vals = numeric.dropna()
    if len(vals) == 0:
        print_fail("标签列无有效数值")
        return False

    print_info(f"样本数: {len(vals)}")
    print_info(f"范围: [{vals.min():.6f}, {vals.max():.6f}]")
    print_info(f"均值: {vals.mean():.6f}  |  标准差: {vals.std():.6f}")
    print_info(f"标签 × 1000 后范围: [{vals.min()*1000:.3f}, {vals.max()*1000:.3f}]")

    # 检查负值
    neg_count = (vals < 0).sum()
    if neg_count > 0:
        print_warn(f"标签列有 {neg_count} 个负值, 请确认是否合理")

    # 检查零值
    zero_count = (vals == 0).sum()
    if zero_count > 0:
        print_warn(f"标签列有 {zero_count} 个零值 ({zero_count/len(vals)*100:.1f}%)")

    # 检查异常大的值
    if vals.max() > 0.1:
        print_warn(f"标签最大值 {vals.max():.4f} 较大 (drift ratio > 0.1), 请确认是否合理")

    if all_ok:
        print_pass("标签列数据类型合法")
    return all_ok


def check_txt_files(df):
    """检查 txt_path 列指向的文件"""
    print_header("7. 地震时程 txt 文件检查")

    txt_paths = df[TXT_COL].dropna().values
    unique_paths = list(set(txt_paths))
    print_info(f"总引用 txt 文件数: {len(txt_paths)}")
    print_info(f"唯一 txt 文件数: {len(unique_paths)}")

    # 引用次数分布
    path_counts = Counter(txt_paths)
    count_vals = list(path_counts.values())
    print_info(f"每个 txt 被引用次数: 最少 {min(count_vals)}, 最多 {max(count_vals)}, "
               f"平均 {np.mean(count_vals):.1f}")

    # 确定实际要检查的路径
    if TXT_CHECK_LIMIT is not None and len(unique_paths) > TXT_CHECK_LIMIT:
        print_info(f"抽样检查 {TXT_CHECK_LIMIT}/{len(unique_paths)} 个文件")
        check_paths = list(np.random.choice(unique_paths, TXT_CHECK_LIMIT, replace=False))
    else:
        check_paths = unique_paths

    # --- 7a. 文件存在性检查 ---
    print(f"\n  --- 7a. 文件存在性 (检查 {len(check_paths)} 个文件) ---")
    missing_files = []
    for p in check_paths:
        if not os.path.isfile(p):
            missing_files.append(p)

    if not missing_files:
        print_pass(f"全部 {len(check_paths)} 个 txt 文件均存在")
    else:
        print_fail(f"{len(missing_files)}/{len(check_paths)} 个 txt 文件不存在")
        for p in missing_files[:5]:
            print(f"        缺失: {p}")
        if len(missing_files) > 5:
            print(f"        ... 及其他 {len(missing_files) - 5} 个文件")
        return False

    # --- 7b. 文件内容检查 ---
    print(f"\n  --- 7b. 文件内容校验 (检查 {len(check_paths)} 个文件) ---")
    wrong_length = []
    has_nan_inf = []
    load_errors = []
    lengths = []

    for p in check_paths:
        try:
            data = np.loadtxt(p, dtype=np.float32)
            lengths.append(len(data))

            if len(data) != SEQ_LENGTH:
                wrong_length.append((p, len(data)))

            if np.isnan(data).any() or np.isinf(data).any():
                has_nan_inf.append(p)

        except Exception as e:
            load_errors.append((p, str(e)))

    # 加载错误
    if load_errors:
        print_fail(f"{len(load_errors)} 个文件读取失败:")
        for p, err in load_errors[:3]:
            print(f"        {p}: {err}")
    else:
        print_pass("全部文件均可正常读取")

    # 长度检查
    if wrong_length:
        print_fail(f"{len(wrong_length)} 个文件长度不是 {SEQ_LENGTH}:")
        for p, l in wrong_length[:5]:
            print(f"        {p}: 长度={l}")
        if len(wrong_length) > 5:
            print(f"        ... 及其他 {len(wrong_length) - 5} 个文件")
    else:
        print_pass(f"全部文件长度均为 {SEQ_LENGTH}")

    # NaN/Inf 检查
    if has_nan_inf:
        print_fail(f"{len(has_nan_inf)} 个文件包含 NaN 或 Inf:")
        for p in has_nan_inf[:3]:
            print(f"        {p}")
    else:
        print_pass("全部文件无 NaN / Inf 值")

    # 数据范围统计
    if lengths:
        length_set = set(lengths)
        print_info(f"出现的数据长度种类: {sorted(length_set)}")

    all_ok = (not missing_files) and (not wrong_length) and (not has_nan_inf) and (not load_errors)
    return all_ok


# ==============================================================================
# 主流程
# ==============================================================================
def main():
    print("\n" + "🔍" + " 数据集校验工具 - 1DCNN 多模态训练脚本适配检查")
    print(f"目标 CSV: {CSV_PATH}")
    print(f"必需列:   {REQUIRED_COLS}")
    print(f"序列长度: {SEQ_LENGTH}")

    results = {}

    # 1. CSV 存在性
    if not check_csv_exists(CSV_PATH):
        print_header("❌ 校验终止: CSV 文件不存在")
        sys.exit(1)

    # 2. CSV 可读性
    df = check_csv_readable(CSV_PATH)
    if df is None:
        print_header("❌ 校验终止: CSV 文件无法读取")
        sys.exit(1)

    # 3. 必需列
    results['required_cols'] = check_required_columns(df)
    if not results['required_cols']:
        print_header("❌ 校验终止: 缺少必需列, 无法继续")
        sys.exit(1)

    # 4. 缺失值
    results['missing_values'] = check_missing_values(df)

    # 以 dropna 后的数据继续检查
    df_clean = df.dropna(subset=REQUIRED_COLS).reset_index(drop=True)
    print_info(f"dropna 后可用样本数: {len(df_clean)}")

    if len(df_clean) == 0:
        print_header("❌ 校验终止: dropna 后无可用样本")
        sys.exit(1)

    # 5. 标量特征列
    results['scalar_cols'] = check_scalar_columns(df_clean)

    # 6. 标签列
    results['label_col'] = check_label_column(df_clean)

    # 7. txt 文件
    results['txt_files'] = check_txt_files(df_clean)

    # ==============================================================================
    # 汇总报告
    # ==============================================================================
    print_header("📊 校验汇总")
    all_passed = True
    for name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 未通过"
        print(f"  {name:20s} : {status}")
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("  🎉 全部校验通过! 该数据集可用于 1DCNN 训练脚本。")
    else:
        print("  ⚠️  存在未通过的校验项, 请修复后再进行训练。")

    print(f"\n  可用样本数: {len(df_clean)}")
    print(f"  建议: 以 DATA_USE_RATIO=0.1 训练时将使用约 {int(len(df_clean)*0.1)} 个样本")
    print()

    return all_passed


if __name__ == '__main__':
    main()
