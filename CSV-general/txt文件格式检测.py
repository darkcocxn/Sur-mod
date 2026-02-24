"""
地震波txt文件格式一致性检查工具
用于确认目录下所有txt文件的格式是否一致
"""

import os
import numpy as np
from pathlib import Path
from collections import Counter


# ==================== 可调参数 ====================
# 地震波原始文件目录
TXT_DIR = r"X:\pyproject\10\Realistic_Seismic\TXT_FOLD_REALISTIC_Roll"

# 预期的行数（如果已知，留空则自动统计）
EXPECTED_LINE_COUNT = None  # 例如: 6000

# 是否递归搜索子目录
RECURSIVE = False
# =================================================


def check_txt_file(file_path):
    """
    检查单个txt文件的格式
    返回: dict 包含文件的格式信息
    """
    result = {
        'path': str(file_path),
        'exists': False,
        'line_count': 0,
        'valid_numbers': 0,
        'invalid_lines': [],
        'min_value': None,
        'max_value': None,
        'mean_value': None,
        'has_header': False,
        'encoding_ok': True,
        'error': None
    }
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        try:
            with open(file_path, 'r', encoding='latin-1') as f:
                lines = f.readlines()
            result['encoding_ok'] = False
        except Exception as e:
            result['error'] = f"编码错误: {e}"
            return result
    except Exception as e:
        result['error'] = f"读取错误: {e}"
        return result
    
    result['exists'] = True
    result['line_count'] = len(lines)
    
    values = []
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            val = float(line)
            values.append(val)
        except ValueError:
            result['invalid_lines'].append((i + 1, line[:50]))  # 行号和内容预览
    
    result['valid_numbers'] = len(values)
    
    if values:
        result['min_value'] = min(values)
        result['max_value'] = max(values)
        result['mean_value'] = np.mean(values)
    
    # 检查是否有表头（第一行不是数字）
    if lines and result['invalid_lines']:
        if result['invalid_lines'][0][0] == 1:
            result['has_header'] = True
    
    return result


def scan_directory(directory, recursive=False):
    """扫描目录获取所有txt文件"""
    directory = Path(directory)
    
    if not directory.exists():
        print(f"❌ 错误: 目录不存在 - {directory}")
        return []
    
    if recursive:
        txt_files = list(directory.rglob("*.txt"))
    else:
        txt_files = list(directory.glob("*.txt"))
    
    return sorted(txt_files)


def main():
    print(f"\n{'='*70}")
    print(f"📁 地震波txt文件格式一致性检查")
    print(f"{'='*70}")
    print(f"目录: {TXT_DIR}")
    print(f"递归搜索: {'是' if RECURSIVE else '否'}")
    print(f"{'='*70}\n")
    
    txt_files = scan_directory(TXT_DIR, RECURSIVE)
    
    if not txt_files:
        print("⚠️ 未找到任何txt文件")
        return
    
    print(f"📊 找到 {len(txt_files)} 个txt文件，正在检查...\n")
    
    results = []
    for f in txt_files:
        result = check_txt_file(f)
        results.append(result)
    
    # 统计分析
    line_counts = Counter([r['line_count'] for r in results if r['exists']])
    valid_counts = Counter([r['valid_numbers'] for r in results if r['exists']])
    
    # 输出统计
    print(f"\n{'='*70}")
    print("📈 统计结果")
    print(f"{'='*70}\n")
    
    print("【行数分布】")
    for count, freq in line_counts.most_common():
        percentage = freq / len(results) * 100
        print(f"  {count} 行: {freq} 个文件 ({percentage:.1f}%)")
    
    print("\n【有效数值行数分布】")
    for count, freq in valid_counts.most_common():
        percentage = freq / len(results) * 100
        print(f"  {count} 个数值: {freq} 个文件 ({percentage:.1f}%)")
    
    # 找出格式不一致的文件
    most_common_lines = line_counts.most_common(1)[0][0] if line_counts else 0
    
    inconsistent = []
    error_files = []
    header_files = []
    
    for r in results:
        if r['error']:
            error_files.append(r)
        elif r['line_count'] != most_common_lines:
            inconsistent.append(r)
        elif r['has_header']:
            header_files.append(r)
    
    # 输出问题文件
    print(f"\n{'='*70}")
    print("⚠️ 问题检测")
    print(f"{'='*70}\n")
    
    if error_files:
        print(f"【读取错误的文件】({len(error_files)} 个)")
        for r in error_files[:10]:  # 最多显示10个
            print(f"  ❌ {Path(r['path']).name}: {r['error']}")
        if len(error_files) > 10:
            print(f"  ... 还有 {len(error_files) - 10} 个")
    
    if inconsistent:
        print(f"\n【行数不一致的文件】({len(inconsistent)} 个)")
        print(f"  (预期行数: {most_common_lines})")
        for r in inconsistent[:10]:
            print(f"  ⚠️ {Path(r['path']).name}: {r['line_count']} 行")
        if len(inconsistent) > 10:
            print(f"  ... 还有 {len(inconsistent) - 10} 个")
    
    if header_files:
        print(f"\n【可能包含表头的文件】({len(header_files)} 个)")
        for r in header_files[:10]:
            print(f"  📝 {Path(r['path']).name}")
        if len(header_files) > 10:
            print(f"  ... 还有 {len(header_files) - 10} 个")
    
    # 数值范围统计
    all_mins = [r['min_value'] for r in results if r['min_value'] is not None]
    all_maxs = [r['max_value'] for r in results if r['max_value'] is not None]
    
    if all_mins and all_maxs:
        print(f"\n{'='*70}")
        print("📊 数值范围统计")
        print(f"{'='*70}")
        print(f"  全局最小值: {min(all_mins):.6f}")
        print(f"  全局最大值: {max(all_maxs):.6f}")
        print(f"  最小值范围: [{min(all_mins):.6f}, {max(all_mins):.6f}]")
        print(f"  最大值范围: [{min(all_maxs):.6f}, {max(all_maxs):.6f}]")
    
    # 最终结论
    print(f"\n{'='*70}")
    print("📋 结论")
    print(f"{'='*70}")
    
    if not error_files and not inconsistent and len(line_counts) == 1:
        print(f"✅ 所有 {len(results)} 个文件格式一致!")
        print(f"   - 每个文件 {most_common_lines} 行")
        print(f"   - 每行一个浮点数")
    else:
        issues = len(error_files) + len(inconsistent)
        print(f"⚠️ 发现 {issues} 个格式不一致的文件")
        print(f"   - 读取错误: {len(error_files)} 个")
        print(f"   - 行数不一致: {len(inconsistent)} 个")
    
    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    main()
