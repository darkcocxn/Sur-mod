from __future__ import annotations

import csv
import shutil
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
TARGET_DIR = SCRIPT_DIR / "6000-uniform-scale-0.1-1.0"
SOURCE_MAPPING_CSV = SCRIPT_DIR / "6000-uniform-scale-0.1-1.0.csv"
RENAMED_MAPPING_CSV = SCRIPT_DIR / "6000-uniform-scale-0.1-1.0-renamed-mapping.csv"
ARCHIVE_DIR = SCRIPT_DIR / "archive-root-level-earthquake-waves"
ARCHIVE_MANIFEST_CSV = SCRIPT_DIR / "archive-root-level-earthquake-waves.csv"


def load_mapping_rows(mapping_csv: Path) -> list[dict]:
    if not mapping_csv.exists():
        raise FileNotFoundError(f"未找到映射表: {mapping_csv}")

    with mapping_csv.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"映射表为空: {mapping_csv}")

    for row in rows:
        row["scale_rank"] = int(row["scale_rank"])
        row["line_count"] = int(row["line_count"])
        row["scale_factor"] = float(row["scale_factor"])
        row["original_pga_g"] = float(row["original_pga_g"])
        row["scaled_pga_g"] = float(row["scaled_pga_g"])

    return sorted(rows, key=lambda item: item["scale_rank"])


def build_rename_plan(rows: list[dict]) -> list[dict]:
    width = max(3, len(str(len(rows))))
    plan = []
    for row in rows:
        new_stem = f"EQ{row['scale_rank']:0{width}d}"
        plan.append(
            {
                "eq_id": row["scale_rank"],
                "new_file_name": f"{new_stem}.txt",
                "original_file_name": row["file_name"],
                "line_count": row["line_count"],
                "scale_rank": row["scale_rank"],
                "scale_factor": row["scale_factor"],
                "original_pga_g": row["original_pga_g"],
                "scaled_pga_g": row["scaled_pga_g"],
            }
        )
    return plan


def rename_target_files(target_dir: Path, rename_plan: list[dict]) -> tuple[int, int]:
    if not target_dir.exists():
        raise FileNotFoundError(f"目标目录不存在: {target_dir}")

    renamed_count = 0
    already_renamed_count = 0

    for item in rename_plan:
        old_path = target_dir / item["original_file_name"]
        new_path = target_dir / item["new_file_name"]

        if old_path.exists() and new_path.exists():
            raise FileExistsError(f"重命名冲突: 原文件和新文件同时存在: {old_path.name} / {new_path.name}")

        if new_path.exists() and not old_path.exists():
            already_renamed_count += 1
            continue

        if not old_path.exists():
            raise FileNotFoundError(f"待重命名文件不存在: {old_path}")

        old_path.rename(new_path)
        renamed_count += 1

    return renamed_count, already_renamed_count


def write_renamed_mapping_csv(rename_plan: list[dict], output_csv: Path) -> None:
    fieldnames = [
        "eq_id",
        "new_file_name",
        "original_file_name",
        "line_count",
        "scale_rank",
        "scale_factor",
        "original_pga_g",
        "scaled_pga_g",
    ]

    with output_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rename_plan)


def archive_root_level_txt_files(script_dir: Path, archive_dir: Path) -> list[dict]:
    archive_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    root_txt_files = sorted(path for path in script_dir.glob("*.txt") if path.is_file())

    for source_path in root_txt_files:
        target_path = archive_dir / source_path.name

        if target_path.exists():
            if not source_path.exists():
                continue
            raise FileExistsError(f"归档目标已存在，无法覆盖: {target_path}")

        shutil.move(str(source_path), str(target_path))
        manifest_rows.append(
            {
                "file_name": source_path.name,
                "archived_to": str(target_path),
            }
        )

    return manifest_rows


def write_archive_manifest(rows: list[dict], output_csv: Path) -> None:
    fieldnames = ["file_name", "archived_to"]
    with output_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    print("=" * 72)
    print("地震波编号重命名与归档")
    print("=" * 72)
    print(f"目标目录: {TARGET_DIR}")
    print(f"原始映射表: {SOURCE_MAPPING_CSV}")
    print(f"新编号映射表: {RENAMED_MAPPING_CSV}")
    print(f"归档目录: {ARCHIVE_DIR}")
    print()

    rows = load_mapping_rows(SOURCE_MAPPING_CSV)
    rename_plan = build_rename_plan(rows)

    renamed_count, already_renamed_count = rename_target_files(TARGET_DIR, rename_plan)
    write_renamed_mapping_csv(rename_plan, RENAMED_MAPPING_CSV)

    archived_rows = archive_root_level_txt_files(SCRIPT_DIR, ARCHIVE_DIR)
    write_archive_manifest(archived_rows, ARCHIVE_MANIFEST_CSV)

    print(f"编号映射总数: {len(rename_plan)}")
    print(f"本次实际重命名文件数: {renamed_count}")
    print(f"已处于编号状态文件数: {already_renamed_count}")
    print(f"本次归档根目录 txt 文件数: {len(archived_rows)}")
    print()
    print("前 10 条编号映射:")
    for item in rename_plan[:10]:
        print(f"EQ{item['eq_id']:03d} -> {item['original_file_name']}")
    print()
    print("完成。")


if __name__ == "__main__":
    main()
