# -*- coding: utf-8 -*-
"""
扫描“轻量版-高Fy内力版”参数空间中周期筛选后 T1 最大的主体结构，
并对该结构的全部非零阻尼器布局 × 全部地震波进行真实时程分析，
找出全局最大的 Steel02 峰值内力。

说明：
- 周期检查与正式脚本保持同一口径；
- 由于当前 OpenSees PathSeries 无法稳定读取中文目录路径，本脚本会把全部波形复制到
  ASCII 临时目录后再运行；
- “全波全布局”默认不包含全 0 布局，因为那种情况下不存在 Steel02 内力。
"""

from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing
import shutil
import time
from pathlib import Path

from tqdm import tqdm


THIS_DIR = Path(__file__).resolve().parent
TARGET_SCRIPT = THIS_DIR / "数据集生成-steel01主体-steel02阻尼器-周期约束-三阶段主动采样-3到7层-轻量版-高Fy内力版.py"
SOURCE_WAVE_DIR = THIS_DIR.parent.parent / "Origin-earthquake-file" / "6000-uniform-scale-0.1-1.0"
ASCII_WAVE_DIR = THIS_DIR.parent.parent.parent / "tmp_force_fullscan_ascii"
SUMMARY_OUTPUT = THIS_DIR / "最大自振周期情形-全波全布局Steel02峰值扫描_summary.json"

_TARGET_MOD = None


def load_target_module():
    global _TARGET_MOD
    if _TARGET_MOD is not None:
        return _TARGET_MOD

    spec = importlib.util.spec_from_file_location("surmod_force_max_scan", TARGET_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载目标脚本: {TARGET_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _TARGET_MOD = module
    return module


def count_total_structure_combinations(mod) -> int:
    return (
        len(mod.Config.NUM_FLOOR_OPTIONS)
        * len(mod.Config.FLOOR_MASS_VALUES)
        * len(mod.Config.FLOOR_HEIGHT_VALUES)
        * len(mod.Config.K_BASE_VALUES)
    )


def stage_all_wave_files(source_dir: Path, stage_dir: Path) -> list[Path]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_paths: list[Path] = []
    source_paths = sorted(source_dir.glob("EQ*.txt"))
    for source_path in tqdm(source_paths, desc="复制地震波到 ASCII 临时目录", unit="wave", dynamic_ncols=True):
        target_path = stage_dir / source_path.name
        if not target_path.exists():
            shutil.copy2(source_path, target_path)
        staged_paths.append(target_path)
    return staged_paths


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="ignore") as file:
        return sum(1 for _ in file)


def find_max_period_structures():
    mod = load_target_module()
    best_period = -math.inf
    best_rows: list[dict] = []
    compliant_count = 0
    rejected_count = 0
    total_structures = count_total_structure_combinations(mod)

    with tqdm(total=total_structures, desc="周期筛选并寻找最大 T1", unit="struct", dynamic_ncols=True) as progress:
        for num_floors in map(int, mod.Config.NUM_FLOOR_OPTIONS):
            for floor_mass in map(float, mod.Config.FLOOR_MASS_VALUES):
                for floor_height in map(float, mod.Config.FLOOR_HEIGHT_VALUES):
                    for k_base in map(float, mod.Config.K_BASE_VALUES):
                        row = {
                            "num_floors": num_floors,
                            "floor_mass": float(floor_mass),
                            "floor_height": float(round(float(floor_height), 1)),
                            "k_base_1_4": float(k_base),
                            "k_add": float(mod.Config.K_ADD),
                            "Fy_add": float(mod.Config.FY_ADD_FIXED_VALUE),
                            "frame_b": float(mod.Config.FRAME_B),
                            "frame_yield_drift_ratio": float(mod.Config.FRAME_YIELD_DRIFT_RATIO),
                        }
                        period_info = mod.evaluate_structure_period_compliance(row)
                        if int(period_info["period_compliant"]) != 1:
                            rejected_count += 1
                            progress.update(1)
                            continue

                        compliant_count += 1
                        period_1_sec = float(period_info["period_1_sec"])
                        candidate = dict(row)
                        candidate.update(period_info)

                        if period_1_sec > best_period + 1.0e-12:
                            best_period = period_1_sec
                            best_rows = [candidate]
                        elif abs(period_1_sec - best_period) <= 1.0e-12:
                            best_rows.append(candidate)

                        progress.update(1)
                        progress.set_postfix(
                            compliant=compliant_count,
                            rejected=rejected_count,
                            best_T1=f"{best_period:.4f}s",
                            refresh=False,
                        )

    return {
        "best_period": best_period,
        "best_rows": best_rows,
        "compliant_count": compliant_count,
        "rejected_count": rejected_count,
    }


def build_tasks_for_structure(structure_row: dict, wave_paths: list[Path]) -> list[dict]:
    mod = load_target_module()
    num_floors = int(structure_row["num_floors"])
    nonzero_layouts = mod.build_damper_layout_options(num_floors)[1:]
    tasks: list[dict] = []

    wave_infos = []
    for wave_path in tqdm(wave_paths, desc="读取波形长度", unit="wave", dynamic_ncols=True):
        wave_infos.append(
            {
                "path": wave_path,
                "dt": float(mod.Config.DT),
                "length": int(count_lines(wave_path)),
            }
        )

    total_tasks = len(nonzero_layouts) * len(wave_infos)
    with tqdm(total=total_tasks, desc="组装扫描任务", unit="task", dynamic_ncols=True) as progress:
        for damper_layout in nonzero_layouts:
            base_row = dict(structure_row)
            base_row["damper_layout"] = damper_layout
            base_row = mod.canonicalize_structure_row(base_row)
            layout_code = mod.damper_layout_code(damper_layout, num_floors)

            for wave_info in wave_infos:
                task = dict(base_row)
                task["split"] = "scan"
                task["stage"] = "max_period_force_scan"
                task["round_idx"] = 0
                task["txt_path"] = str(wave_info["path"])
                task["image_path"] = ""
                task["sample_id"] = (
                    f"scan|F{num_floors}|M{task['floor_mass']:.1f}|H{task['floor_height']:.1f}"
                    f"|K{task['k_base_1_4']:.1f}|DL{layout_code:0{num_floors}b}|W{wave_info['path'].name}"
                )
                task["wave_cluster"] = -1
                task["wave_dt"] = wave_info["dt"]
                task["wave_length"] = wave_info["length"]
                task["wave_pga"] = 0.0
                task["wave_rms"] = 0.0
                task["wave_mean_abs"] = 0.0
                task["wave_cav"] = 0.0
                task["wave_arias_proxy"] = 0.0
                task["wave_duration_5_95"] = 0.0
                task["wave_zero_crossing_rate"] = 0.0
                task["wave_dominant_freq"] = 0.0
                task["wave_spectral_centroid"] = 0.0
                task["wave_predominant_period"] = 0.0
                task["wave_intensity_score"] = 0.0
                tasks.append(task)
                progress.update(1)

    return tasks


def worker_process(task: dict) -> dict:
    mod = load_target_module()
    return mod.process_task(task)


def scan_tasks(tasks: list[dict], worker_count: int) -> dict:
    best_row: dict | None = None
    success_count = 0
    failed_count = 0
    started = time.perf_counter()

    with multiprocessing.Pool(worker_count) as pool:
        iterator = pool.imap_unordered(worker_process, tasks)
        with tqdm(total=len(tasks), desc="全波扫描 Steel02 峰值内力", unit="task", dynamic_ncols=True) as progress:
            for row in iterator:
                if str(row.get("analysis_status", "")) == "ok":
                    success_count += 1
                    force_value = float(row.get("peak_damper_force", float("nan")))
                    if best_row is None or force_value > float(best_row.get("peak_damper_force", float("-inf"))):
                        best_row = row
                else:
                    failed_count += 1

                progress.update(1)
                best_force = float(best_row["peak_damper_force"]) if best_row is not None else 0.0
                progress.set_postfix(
                    ok=success_count,
                    fail=failed_count,
                    best_kN=f"{best_force:.2f}",
                    refresh=False,
                )

    elapsed = time.perf_counter() - started
    return {
        "elapsed_sec": elapsed,
        "task_count": len(tasks),
        "task_per_sec": (len(tasks) / elapsed) if elapsed > 0 else float("nan"),
        "success_count": success_count,
        "failed_count": failed_count,
        "best_row": best_row,
    }


def main() -> None:
    mod = load_target_module()
    print(f"目标脚本: {TARGET_SCRIPT}")
    print(f"地震波源目录: {SOURCE_WAVE_DIR}")
    print(f"ASCII 临时目录: {ASCII_WAVE_DIR}")
    print(f"并行进程数: {int(mod.Config.NUM_WORKERS)}")

    wave_paths = stage_all_wave_files(SOURCE_WAVE_DIR, ASCII_WAVE_DIR)
    if not wave_paths:
        raise RuntimeError(f"未找到地震波文件: {SOURCE_WAVE_DIR}")

    period_search = find_max_period_structures()
    best_rows = period_search["best_rows"]
    if not best_rows:
        raise RuntimeError("未找到满足周期约束的结构")

    selected_structure = sorted(
        best_rows,
        key=lambda row: (
            int(row["num_floors"]),
            float(row["floor_mass"]),
            float(row["floor_height"]),
            float(row["k_base_1_4"]),
        ),
    )[0]

    tasks = build_tasks_for_structure(selected_structure, wave_paths)
    scan_result = scan_tasks(tasks, int(mod.Config.NUM_WORKERS))
    best_row = scan_result["best_row"]
    if best_row is None:
        raise RuntimeError("扫描完成，但没有成功样本")

    summary = {
        "target_script": str(TARGET_SCRIPT),
        "summary_output": str(SUMMARY_OUTPUT),
        "worker_count": int(mod.Config.NUM_WORKERS),
        "wave_count": len(wave_paths),
        "layout_count_nonzero": (2 ** int(selected_structure["num_floors"])) - 1,
        "task_count": len(tasks),
        "period_search": {
            "best_period_sec": float(period_search["best_period"]),
            "tie_count": len(best_rows),
            "compliant_structure_count": int(period_search["compliant_count"]),
            "rejected_structure_count": int(period_search["rejected_count"]),
        },
        "selected_structure": {
            "num_floors": int(selected_structure["num_floors"]),
            "floor_mass": float(selected_structure["floor_mass"]),
            "floor_height": float(selected_structure["floor_height"]),
            "k_base_1_4": float(selected_structure["k_base_1_4"]),
            "period_1_sec": float(selected_structure["period_1_sec"]),
            "period_limit_sec": float(selected_structure["period_limit_sec"]),
        },
        "scan_stats": {
            "elapsed_sec": float(scan_result["elapsed_sec"]),
            "elapsed_human": {
                "hours": float(scan_result["elapsed_sec"]) / 3600.0,
                "minutes": float(scan_result["elapsed_sec"]) / 60.0,
            },
            "task_per_sec": float(scan_result["task_per_sec"]),
            "success_count": int(scan_result["success_count"]),
            "failed_count": int(scan_result["failed_count"]),
        },
        "global_max_steel02_force_case": {
            "peak_damper_force": float(best_row["peak_damper_force"]),
            "peak_steel02_force_story_id": int(best_row["peak_steel02_force_story_id"]),
            "peak_steel02_force_time_sec": float(best_row["peak_steel02_force_time_sec"]),
            "damper_layout": str(best_row["damper_layout"]),
            "txt_path": str(best_row["txt_path"]),
            "sample_id": str(best_row["sample_id"]),
            "analysis_status": str(best_row["analysis_status"]),
            "steel02_yielded": int(best_row["steel02_yielded"]),
            "period_1_sec": float(best_row["period_1_sec"]),
        },
    }

    SUMMARY_OUTPUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
