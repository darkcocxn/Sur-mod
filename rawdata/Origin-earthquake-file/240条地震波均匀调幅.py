# -*- coding: utf-8 -*-
"""
对 240 条 6000 行地震波做均匀调幅，生成新的调幅文件目录。

设计目标：
1. 保留原始 240 条地震波文件不变；
2. 将缩放系数均匀分布在 [0.1, 1.0]；
3. 为了让屈服/未屈服更接近 1:1，默认按原始 PGA 从大到小排序，
   再把缩放系数从小到大分配给这些地震波。

输出内容：
1. 调幅后的 240 个 txt 文件；
2. 一份 CSV 映射表，记录每条波对应的缩放系数、原始 PGA、调幅后 PGA。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "6000"
SCALE_MIN = 0.1
SCALE_MAX = 1.0
EXPECTED_FILE_COUNT = 240

OUTPUT_DIR = SCRIPT_DIR / f"6000-uniform-scale-{SCALE_MIN:.1f}-{SCALE_MAX:.1f}"
MAPPING_CSV = SCRIPT_DIR / f"6000-uniform-scale-{SCALE_MIN:.1f}-{SCALE_MAX:.1f}.csv"

# 分配策略：
# pga_desc_scale_asc = 原始 PGA 最大的波分配最小缩放系数，原始 PGA 最小的波分配最大缩放系数
ASSIGNMENT_MODE = "pga_desc_scale_asc"


def load_wave_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    files = sorted(path for path in input_dir.glob("*.txt") if path.is_file())
    if not files:
        raise FileNotFoundError(f"输入目录下未找到任何 txt 文件: {input_dir}")
    return files


def build_scale_factors(file_count: int) -> np.ndarray:
    if file_count == 1:
        return np.array([SCALE_MAX], dtype=float)
    return np.linspace(SCALE_MIN, SCALE_MAX, file_count, dtype=float)


def collect_wave_stats(files: list[Path]) -> list[dict]:
    records: list[dict] = []
    for path in files:
        data = np.loadtxt(path, dtype=float)
        original_pga = float(np.max(np.abs(data)))
        records.append(
            {
                "file_name": path.name,
                "file_path": path,
                "data": data,
                "line_count": int(data.size),
                "original_pga_g": original_pga,
            }
        )
    return records


def assign_scales(records: list[dict], scale_factors: np.ndarray) -> list[dict]:
    if ASSIGNMENT_MODE != "pga_desc_scale_asc":
        raise ValueError(f"不支持的 ASSIGNMENT_MODE: {ASSIGNMENT_MODE}")

    sorted_records = sorted(records, key=lambda item: item["original_pga_g"], reverse=True)
    for rank, (record, scale_factor) in enumerate(zip(sorted_records, scale_factors, strict=True), start=1):
        record["scale_rank"] = rank
        record["scale_factor"] = float(scale_factor)
        record["scaled_pga_g"] = float(record["original_pga_g"] * scale_factor)
    return sorted_records


def write_scaled_files(records: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for record in records:
        scaled_data = record["data"] * record["scale_factor"]
        output_path = output_dir / record["file_name"]
        np.savetxt(output_path, scaled_data, fmt="%.10f")


def write_mapping_csv(records: list[dict], mapping_csv: Path) -> pd.DataFrame:
    mapping_rows = []
    for record in records:
        mapping_rows.append(
            {
                "file_name": record["file_name"],
                "line_count": record["line_count"],
                "scale_rank": record["scale_rank"],
                "scale_factor": record["scale_factor"],
                "original_pga_g": record["original_pga_g"],
                "scaled_pga_g": record["scaled_pga_g"],
            }
        )

    df = pd.DataFrame(mapping_rows).sort_values("scale_rank").reset_index(drop=True)
    df.to_csv(mapping_csv, index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    print("=" * 72)
    print("240 条地震波均匀调幅")
    print("=" * 72)
    print(f"输入目录: {INPUT_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"映射表:   {MAPPING_CSV}")
    print(f"调幅区间: [{SCALE_MIN:.1f}, {SCALE_MAX:.1f}]")
    print(f"分配策略: {ASSIGNMENT_MODE}")
    print()

    files = load_wave_files(INPUT_DIR)
    print(f"检测到地震波文件数: {len(files)}")
    if len(files) != EXPECTED_FILE_COUNT:
        print(
            f"警告: 当前文件数为 {len(files)}，不是预期的 {EXPECTED_FILE_COUNT}。"
            " 脚本仍会继续执行。"
        )

    records = collect_wave_stats(files)
    scale_factors = build_scale_factors(len(records))
    assigned_records = assign_scales(records, scale_factors)

    write_scaled_files(assigned_records, OUTPUT_DIR)
    df = write_mapping_csv(assigned_records, MAPPING_CSV)

    print("调幅完成。")
    print()
    print("前 10 条分配结果（原始 PGA 强 -> 弱）：")
    preview_cols = ["scale_rank", "file_name", "scale_factor", "original_pga_g", "scaled_pga_g"]
    preview_df = df[preview_cols].copy()
    for col in ["scale_factor", "original_pga_g", "scaled_pga_g"]:
        preview_df[col] = preview_df[col].round(6)
    print(preview_df.head(10).to_string(index=False))
    print()

    print(f"最小缩放系数: {df['scale_factor'].min():.6f}")
    print(f"最大缩放系数: {df['scale_factor'].max():.6f}")
    print(f"原始 PGA 范围: {df['original_pga_g'].min():.6f} ~ {df['original_pga_g'].max():.6f} g")
    print(f"调幅后 PGA 范围: {df['scaled_pga_g'].min():.6f} ~ {df['scaled_pga_g'].max():.6f} g")
    print()
    print("说明：如果后续要用这批调幅后的地震波生成数据集，把生成脚本中的地震波目录改到新的输出目录。")


if __name__ == "__main__":
    main()
