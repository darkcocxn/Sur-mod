# -*- coding: utf-8 -*-
"""
固定一组结构参数 + 固定一组阻尼器参数；
穷尽遍历某个 level 下的全部地震波 .txt；
输出 CSV 包含三列：image_path, txt_path, max_drift_ratio。

新增/修改：
- 输出列增加 txt_path（地震波原文件路径）
- 列顺序调整为：图片路径, txt路径, 位移角
"""

import os
import sys
import numpy as np
import pandas as pd
import multiprocessing
from tqdm import tqdm
import openseespy.opensees as ops


# -----------------------
# 固定配置（楼层参数不变、阻尼器参数不变）
# -----------------------
NUM_FLOORS = 5
K_BASE_5_FACTOR = 0.85
DAMPING_RATIO = 0.05
DT = 0.02
NUM_STEPS = 3000

# 阻尼器刚度（KD）
K_ADD = 1e8

# Steel02 参数（保持不变）
B = 0.02
R0 = 15.0
CR1 = 0.925
CR2 = 0.15

# 固定的一组“楼层参数”（只跑这一组）
FIXED_FLOOR_MASS = 250000.0     # 前4层层重
FIXED_FLOOR_HEIGHT = 3.0        # 层高
FIXED_K_BASE_1_4 = 2.5e8        # 1~4层刚度

# 固定的一组“阻尼器参数”
FIXED_FY_ADD = 100000.0         # Fy
FIXED_KD_ADD = K_ADD            # KD

# -----------------------
# 文件路径（务必用 raw string 或 /，避免 \10 之类转义问题）
# -----------------------
OUTPUT_DIR = r"X:\pyproject\Sur-Mod\ETS"  # 地震波文件根目录
IMAGE_DIR = r"X:\pyproject\Sur-Mod\MW-P"     # 小波图目录
CSV_DIR = r"X:\pyproject\Sur-Mod\CSV"  # CSV 输出目录

LEVELS = ['']  # 为空表示直接遍历 OUTPUT_DIR 根目录下的 txt
DATASET_PREFIX = '小波图-层间位移角'  # 数据集前缀

# 多进程开关（OpenSeesPy 在部分环境下多进程不稳定，可改 False）
USE_MULTIPROCESSING = True


def run_critical_force_analysis(
        accel_file_path: str,
        masses: list,
        k_add_param: float,
        num_floors: int,
        floor_height: float,
        Fy_add: float,
        k_base_1_4: float,
        k_base_5_factor: float,
        dt: float,
        num_steps: int,
        acceleration_factor: float,
        damping_ratio: float,
        n_eigen: int,
        b: float,
        r0: float,
        cr1: float,
        cr2: float
) -> tuple:
    """
    使用OpenSees构建一个多自由度剪切模型，并执行非线性时程分析。
    附加阻尼器使用Steel02材料。
    """
    ops.wipe()
    ops.model('basic', '-ndm', 1, '-ndf', 1)

    # 1) 节点与约束
    ops.node(0, 0.0)
    ops.fix(0, 1)
    for i in range(num_floors):
        ops.node(i + 1, 0.0)

    # 2) 质量
    for i in range(num_floors):
        ops.mass(i + 1, masses[i], 0.0, 0.0)

    # 3) 主体结构：每层弹簧
    for i in range(1, num_floors + 1):
        story_stiffness = k_base_1_4 if i < 5 else k_base_1_4 * k_base_5_factor
        mat_tag = i
        ele_tag = i
        ops.uniaxialMaterial('Elastic', mat_tag, story_stiffness)
        ops.element('zeroLength', ele_tag, i - 1, i, '-mat', mat_tag, '-dir', 1)

    # 4) 附加阻尼器：第一层 Steel02 并联
    mat_add_tag = num_floors + 1
    ele_add_tag = num_floors + 1
    ops.uniaxialMaterial('Steel02', mat_add_tag, Fy_add, k_add_param, b, r0, cr1, cr2)
    ops.element('zeroLength', ele_add_tag, 0, 1, '-mat', mat_add_tag, '-dir', 1)

    # 5) Rayleigh 阻尼（取前两阶）
    eigenvalues = ops.eigen(n_eigen)
    if not eigenvalues or len(eigenvalues) < n_eigen:
        return None, None, None

    omega_i = eigenvalues[0] ** 0.5
    omega_j = eigenvalues[1] ** 0.5
    alpha_m = damping_ratio * (2 * omega_i * omega_j) / (omega_i + omega_j)
    beta_k = damping_ratio * 2 / (omega_i + omega_j)
    ops.rayleigh(alpha_m, beta_k, 0.0, 0.0)

    # 6) 地震输入
    accel_file_path_tcl = accel_file_path.replace("\\", "/")
    ops.timeSeries('Path', 1, '-dt', dt, '-filePath', accel_file_path_tcl, '-factor', acceleration_factor)
    ops.pattern('UniformExcitation', 1, 1, '-accel', 1)

    # 7) 分析设置
    ops.wipeAnalysis()
    ops.constraints('Plain')
    ops.numberer('RCM')
    ops.system('BandGeneral')
    ops.test('NormDispIncr', 1.0e-6, 10, 0)
    ops.algorithm('Newton')
    ops.integrator('Newmark', 0.5, 0.25)
    ops.analysis('Transient')

    # 8) 时程积分
    time_history = []
    node_disps = [[] for _ in range(num_floors)]
    for _ in range(num_steps):
        if ops.analyze(1, dt) < 0:
            return None, None, None

        current_time = ops.getTime()
        time_history.append(current_time)
        for j in range(num_floors):
            node_disps[j].append(ops.nodeDisp(j + 1, 1))

    # 9) 后处理：层间位移角
    node_disps = np.array(node_disps)  # (num_floors, num_steps)
    drifts_floor1 = node_disps[0, :] / floor_height
    inter_story_disps = np.diff(node_disps, axis=0)
    other_drifts = inter_story_disps / floor_height
    all_drifts = np.vstack([drifts_floor1, other_drifts]).T.tolist()  # (num_steps, num_floors)

    return time_history, node_disps.T.tolist(), all_drifts


def build_fixed_params() -> dict:
    return {
        "floor_mass": float(FIXED_FLOOR_MASS),
        "floor_height": float(FIXED_FLOOR_HEIGHT),
        "k_base_1_4": float(FIXED_K_BASE_1_4),
        "k_add": float(FIXED_KD_ADD),
        "Fy_add": float(FIXED_FY_ADD),
    }


def run_one_eq(eq_file: str):
    """
    跑单条地震波，返回 (eq_file, max_drift_ratio or None)
    """
    params = build_fixed_params()
    masses = [params["floor_mass"]] * (NUM_FLOORS - 1) + [params["floor_mass"] * K_BASE_5_FACTOR]

    try:
        _, _, drifts = run_critical_force_analysis(
            accel_file_path=eq_file,
            masses=masses,
            k_add_param=params["k_add"],
            num_floors=NUM_FLOORS,
            floor_height=params["floor_height"],
            Fy_add=params["Fy_add"],
            k_base_1_4=params["k_base_1_4"],
            k_base_5_factor=K_BASE_5_FACTOR,
            dt=DT,
            num_steps=NUM_STEPS,
            acceleration_factor=9.81,
            damping_ratio=DAMPING_RATIO,
            n_eigen=2,
            b=B,
            r0=R0,
            cr1=CR1,
            cr2=CR2
        )
        if drifts is None:
            return eq_file, None

        drifts_arr = np.array(drifts, dtype=float)  # (num_steps, num_floors)
        max_drift = float(np.max(np.abs(drifts_arr)))
        return eq_file, max_drift
    except Exception:
        # 如果你还想看详细报错，把这里改成打印 traceback
        return eq_file, None


def ask_delete_if_exists(path: str) -> bool:
    """
    若文件存在：询问是否删除。
    返回 True 表示：继续生成（文件已不存在）
    返回 False 表示：跳过本次生成
    """
    if not os.path.exists(path):
        return True

    while True:
        ans = input(f"检测到同名数据集已存在：\n{path}\n是否删除并重新生成？(y/n): ").strip().lower()
        if ans in ("y", "yes"):
            try:
                os.remove(path)
                print("已删除旧数据集，将重新生成。")
                return True
            except Exception as e:
                print(f"删除失败：{e}")
                return False
        if ans in ("n", "no"):
            print("已选择不删除，跳过生成。")
            return False

        print("输入无效，请输入 y 或 n。")


def generate_dataset_exhaust_eq(level: str, earthquake_files: list[str], output_csv_name: str):
    """
    固定参数，穷尽遍历该 level 的所有地震波文件。
    输出三列：image_path, txt_path, max_drift_ratio
    """
    print(f"--- 开始生成 {level} CSV：固定参数 + 穷尽 {len(earthquake_files)} 条地震波 ---")

    # 运行（多进程/单进程）
    if USE_MULTIPROCESSING and len(earthquake_files) > 1:
        num_cores = multiprocessing.cpu_count()
        with multiprocessing.Pool(num_cores) as pool:
            results = list(tqdm(pool.imap(run_one_eq, earthquake_files),
                                total=len(earthquake_files),
                                desc="正在穷尽地震波"))
    else:
        results = [run_one_eq(f) for f in tqdm(earthquake_files, desc="正在穷尽地震波")]

    rows = []
    for eq_file, max_drift in results:
        if max_drift is None:
            continue

        # drift 离散到 0.001，round 到 3 位
        step_size = 0.001
        max_drift = float(np.round(max_drift / step_size) * step_size)
        max_drift = float(np.round(max_drift, 3))

        base = os.path.splitext(os.path.basename(eq_file))[0]
        image_path = os.path.join(IMAGE_DIR, f"{base}.png")

        # 修改：添加 txt_path 到每一行数据中
        rows.append({
            "image_path": image_path,
            "txt_path": eq_file,
            "max_drift_ratio": max_drift
        })

    # 修改：columns 顺序为 图文件, 地震波文件, 位移角
    df = pd.DataFrame(rows, columns=["image_path", "txt_path", "max_drift_ratio"])
    os.makedirs(CSV_DIR, exist_ok=True)
    out_full = os.path.join(CSV_DIR, output_csv_name)
    df.to_csv(out_full, index=False, encoding="utf-8-sig")
    print(f"已保存：{out_full}（有效样本 {len(df)} / 总地震波 {len(earthquake_files)}）")


def main():
    for level in LEVELS:
        level_dir = os.path.join(OUTPUT_DIR, level) if level else OUTPUT_DIR
        if not os.path.isdir(level_dir):
            print(f"错误: 找不到目录 {level_dir}")
            sys.exit(1)

        earthquake_files = [
            os.path.join(level_dir, f)
            for f in os.listdir(level_dir)
            if f.lower().endswith(".txt")
        ]

        if len(earthquake_files) == 0:
            print(f"错误: 目录 '{level_dir}' 下没有 .txt 地震波文件")
            sys.exit(1)

        level_tag = level if level else "ROOT"
        dataset_csv = f"{DATASET_PREFIX}{level_tag}__exhaust_one_config.csv"
        out_full = os.path.join(CSV_DIR, dataset_csv)

        # 运行前检测同名数据集并询问是否删除
        if not ask_delete_if_exists(out_full):
            continue

        generate_dataset_exhaust_eq(level_tag, earthquake_files, dataset_csv)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()