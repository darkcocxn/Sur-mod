# -*- coding: utf-8 -*-
"""
一个完整的、用于生成结构动力分析数据集的脚本。
该脚本包含三个主要部分：
1. OpenSees核心分析函数 (run_critical_force_analysis):
   构建一个五层剪切结构模型，并进行地震时程分析。附加阻尼器使用Steel02材料。
2. 数据生成包装函数 (generate_single_datapoint, generate_dataset):
   通过循环调用核心分析函数，生成包含多种参数组合的数据集。
3. 主程序:
   配置参数并启动数据生成过程。
"""

# 超参数定义
NUM_FLOORS = 5  # 楼层数（固定）
K_BASE_5_FACTOR = 0.85  # 第5层刚度因子（固定）
K_ADD = 1e8  # 附加阻尼器刚度 (N/m)
B = 0.02  # Steel02运动硬化比
R0 = 18.5  # Steel02过渡参数
CR1 = 0.925  # Steel02过渡参数
CR2 = 0.15  # Steel02过渡参数
DAMPING_RATIO = 0.05  # 阻尼比
N_EIGEN = 2  # 模态数用于计算阻尼
DT = 0.02  # 时间步长 (s)
NUM_STEPS = 3000  # 分析步数
ACCELERATION_FACTOR = 9.81  # 加速度因子 (假设accel.txt单位为g)
NUM_SAMPLES_TO_GENERATE = 400000  # 生成样本数
OUTPUT_DIR = r"X:\pyproject\Sur-Mod\Origin-earthquake-file\6000"  # 地震波文件根目录
IMAGE_DIR = r"X:\pyproject\Sur-Mod\地震波小波图\6000"  # 小波图文件目录
LEVELS = ['02-21-123']  # 格式：月份-日期-序号（序号自定义）
DATASET_PREFIX = 'opensees_surrogate_dataset_'  # 数据集前缀
CSV_DIR = r"/CSV-dataset"  # CSV文件保存目录

import openseespy.opensees as ops
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import sys
import multiprocessing


# ==================================================================
# --- 第1部分: OpenSees 核心分析函数 ---
# ==================================================================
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

    # 1. 创建节点和约束
    ops.node(0, 0.0)
    ops.fix(0, 1)
    for i in range(num_floors):
        ops.node(i + 1, 0.0)

    # 2. 定义质量
    for i in range(num_floors):
        ops.mass(i + 1, masses[i], 0.0, 0.0)

    # 3. 定义材料和单元 (结构主体)
    for i in range(1, num_floors + 1):
        story_stiffness = k_base_1_4 if i < 5 else k_base_1_4 * k_base_5_factor
        mat_tag = i
        ele_tag = i
        ops.uniaxialMaterial('Elastic', mat_tag, story_stiffness)
        ops.element('zeroLength', ele_tag, i - 1, i, '-mat', mat_tag, '-dir', 1)

    # 4. 定义材料和单元 (附加的Steel02阻尼器，安装在第一层)
    mat_add_tag = num_floors + 1
    ele_add_tag = num_floors + 1
    ops.uniaxialMaterial('Steel02', mat_add_tag, Fy_add, k_add_param, b, r0, cr1, cr2)
    ops.element('zeroLength', ele_add_tag, 0, 1, '-mat', mat_add_tag, '-dir', 1)

    # 5. 定义阻尼
    eigenvalues = ops.eigen(n_eigen)
    if not eigenvalues or len(eigenvalues) < n_eigen:
        return None, None, None

    omega_i = eigenvalues[0] ** 0.5
    omega_j = eigenvalues[1] ** 0.5
    alpha_m = damping_ratio * (2 * omega_i * omega_j) / (omega_i + omega_j)
    beta_k = damping_ratio * 2 / (omega_i + omega_j)
    ops.rayleigh(alpha_m, beta_k, 0.0, 0.0)

    # 6. 定义地震荷载
    accel_file_path_tcl = accel_file_path.replace("\\", "/")
    # --- 修改点2: 修复笔误，使用 accel_file_path_tcl ---
    ops.timeSeries('Path', 1, '-dt', dt, '-filePath', accel_file_path_tcl, '-factor', acceleration_factor)
    ops.pattern('UniformExcitation', 1, 1, '-accel', 1)

    # 7. 创建分析设置
    ops.wipeAnalysis()
    ops.constraints('Plain')
    ops.numberer('RCM')
    ops.system('BandGeneral')
    ops.test('NormDispIncr', 1.0e-6, 10, 0)
    ops.algorithm('Newton')
    ops.integrator('Newmark', 0.5, 0.25)
    ops.analysis('Transient')

    # 8. 运行分析并记录结果
    time_history = []
    node_disps = [[] for _ in range(num_floors)]
    analysis_ok = True
    for i in range(num_steps):
        if ops.analyze(1, dt) < 0:
            analysis_ok = False
            break
        current_time = ops.getTime()
        time_history.append(current_time)
        for j in range(num_floors):
            node_disps[j].append(ops.nodeDisp(j + 1, 1))

    if not analysis_ok:
        return None, None, None

    # 9. 后处理
    node_disps = np.array(node_disps)
    drifts_floor1 = node_disps[0, :] / floor_height
    inter_story_disps = np.diff(node_disps, axis=0)
    other_drifts = inter_story_disps / floor_height
    all_drifts = np.vstack([drifts_floor1, other_drifts]).T.tolist()

    return time_history, node_disps.T.tolist(), all_drifts


# ==================================================================
# --- 第2部分: 数据生成包装函数 ---
# ==================================================================
def generate_single_datapoint(args):
    """
    运行一次OpenSees分析并返回一个数据点（输入特征 -> 输出目标）。
    """
    params, earthquake_file_path = args
    floor_mass = params['floor_mass']
    masses = [floor_mass] * 4 + [floor_mass * 0.85]  # 第5层质量为1-4层的85%

    try:
        _, _, drifts = run_critical_force_analysis(
            accel_file_path=earthquake_file_path, masses=masses,
            k_add_param=params['k_add'], num_floors=NUM_FLOORS,
            floor_height=params['floor_height'], Fy_add=params['Fy_add'],
            k_base_1_4=params['k_base_1_4'], k_base_5_factor=K_BASE_5_FACTOR,
            dt=DT, num_steps=NUM_STEPS, acceleration_factor=ACCELERATION_FACTOR,
            damping_ratio=DAMPING_RATIO, n_eigen=N_EIGEN,
            b=B, r0=R0, cr1=CR1, cr2=CR2
        )
        if drifts:
            max_drift = np.max(np.abs(drifts))
            return params, max_drift
        else:
            return None, None
    except Exception as e:
        return None, None


def generate_dataset(level, num_samples, earthquake_files, output_csv_path):
    """
    通过多次运行OpenSees分析生成训练数据集。
    [修改版]：增加了去重逻辑，确保不会生成完全相同的参数组合。
    """
    print(f"--- 开始生成 {level} 数据集，目标样本数: {num_samples} ---")
    data = []

    # 1. 定义参数离散取值范围
    floor_mass_values = np.arange(150000, 400001, 10000, dtype=float)
    floor_height_values = np.arange(2.5, 4.001, 0.1, dtype=float)
    k_base_1_4_values = np.arange(1.5e8, 4e8 + 1e7, 1e7, dtype=float)
    Fy_add_values = np.arange(10000, 500001, 20000, dtype=float)

    # 2. 计算各维度大小及总组合空间
    n_mass = len(floor_mass_values)
    n_height = len(floor_height_values)
    n_k = len(k_base_1_4_values)
    n_fy = len(Fy_add_values)
    n_eq = len(earthquake_files)

    total_combinations = n_mass * n_height * n_k * n_fy * n_eq
    print(f"参数空间统计: 质量({n_mass}) x 层高({n_height}) x 刚度({n_k}) x 屈服力({n_fy}) x 地震波({n_eq})")
    print(f"总计可能得唯一组合数: {total_combinations}")

    # 防止请求样本数超过物理极限
    if num_samples > total_combinations:
        print(f"警告: 请求样本数 ({num_samples}) 超过了总组合数 ({total_combinations})。将生成所有可能的组合。")
        num_samples = total_combinations

    # 3. 生成不重复的参数组合 (使用 Set 进行索引去重)
    seen_combinations = set()
    params_list = []

    # 进度条
    pbar_gen = tqdm(total=num_samples, desc="抽样唯一参数组合")

    while len(params_list) < num_samples:
        # 计算还需要多少个
        needed = num_samples - len(params_list)
        # 为了抵消碰撞，每次多生成一点 (比如 1.2 倍)
        batch_size = int(needed * 1.2) + 10

        # 批量生成随机索引
        idx_mass = np.random.randint(0, n_mass, batch_size)
        idx_height = np.random.randint(0, n_height, batch_size)
        idx_k = np.random.randint(0, n_k, batch_size)
        idx_fy = np.random.randint(0, n_fy, batch_size)
        idx_eq = np.random.randint(0, n_eq, batch_size)

        # 检查重复并添加
        for i in range(batch_size):
            # 组合键：(质量索引, 层高索引, 刚度索引, 屈服力索引, 地震波索引)
            # 使用索引作为 Key 可以避免浮点数精度导致的哈希问题
            combo_key = (idx_mass[i], idx_height[i], idx_k[i], idx_fy[i], idx_eq[i])

            if combo_key not in seen_combinations:
                seen_combinations.add(combo_key)

                # 构建实际参数字典
                params = {
                    'floor_mass': floor_mass_values[idx_mass[i]],
                    'floor_height': floor_height_values[idx_height[i]],
                    'k_base_1_4': k_base_1_4_values[idx_k[i]],
                    'k_add': K_ADD,
                    'Fy_add': Fy_add_values[idx_fy[i]]
                }
                eq_file = earthquake_files[idx_eq[i]]
                params_list.append((params, eq_file))

                pbar_gen.update(1)

                if len(params_list) >= num_samples:
                    break
    pbar_gen.close()

    # 4. 使用多核并行处理 (计算部分保持不变)
    print("开始并行计算 OpenSees 模型...")
    num_cores = multiprocessing.cpu_count()
    with multiprocessing.Pool(num_cores) as pool:
        # 注意：这里 total=num_samples
        results = list(tqdm(pool.imap(generate_single_datapoint, params_list), total=num_samples, desc="正在生成数据"))

    # 5. 收集结果 (保持原有逻辑，包含精度修复)
    for i, (input_features, output_target) in enumerate(results):
        if output_target is not None:
            record = input_features.copy()

            # --- 精度修复逻辑 ---
            record['floor_height'] = np.round(record['floor_height'], 1)
            step_size = 0.0001
            discretized_value = np.round(output_target / step_size) * step_size
            record['max_drift_ratio'] = np.round(discretized_value, 4)

            # --- 图像路径逻辑 ---
            original_eq_file_path = params_list[i][1]
            base_filename_txt = os.path.basename(original_eq_file_path)
            base_filename_img = os.path.splitext(base_filename_txt)[0] + ".png"
            image_path = os.path.join(IMAGE_DIR, base_filename_img)
            record['image_path'] = image_path.replace("\\", "/")

            # --- txt文件绝对路径 ---
            record['txt_path'] = original_eq_file_path.replace("\\", "/")

            data.append(record)

    # 6. 保存 CSV
    os.makedirs(CSV_DIR, exist_ok=True)
    df = pd.DataFrame(data)

    cols_to_move = ['image_path', 'max_drift_ratio', 'txt_path']
    # 简单的列检查，防止某些情况下列不存在
    existing_cols = [c for c in cols_to_move if c in df.columns]
    other_cols = [col for col in df.columns if col not in existing_cols]
    df = df[existing_cols + other_cols]

    df.to_csv(os.path.join(CSV_DIR, output_csv_path), index=False)
    print(
        f"\n--- {level} 数据集生成完毕，共获得 {len(df)} 个有效样本 (使用了 {len(earthquake_files)} 条地震波)，已保存至 '{os.path.join(CSV_DIR, output_csv_path)}' ---")
    return df


# ==================================================================
# --- 第3部分: 主程序 (已修改) ---
# ==================================================================
if __name__ == "__main__":
    for level in LEVELS:
        # 加载地震波文件
        level_dir = OUTPUT_DIR

        if not os.path.exists(level_dir):
            print(f"\n错误: 目录 '{level_dir}' 不存在。")
            sys.exit(1)

        # (逻辑保持不变: 查找所有 .txt 文件)
        earthquake_files = [os.path.join(level_dir, f) for f in os.listdir(level_dir) if
                            f.endswith('.txt')]

        if len(earthquake_files) == 0:
            print(f"\n错误: 目录 '{level_dir}' 下没有找到任何 .txt 地震波文件。")
            sys.exit(1)
        else:
            print(f"\n成功在 '{level_dir}' 找到 {len(earthquake_files)} 条 .txt 地震波文件。")

        # 数据集路径 (保持不变)
        dataset_csv = f'{DATASET_PREFIX}{level}.csv'

        # 生成数据集 (保持不变)
        if not os.path.exists(os.path.join(CSV_DIR, dataset_csv)):
            generate_dataset(level, NUM_SAMPLES_TO_GENERATE, earthquake_files, dataset_csv)
        else:
            print(f"数据集 '{os.path.join(CSV_DIR, dataset_csv)}' 已存在。如果需要重新生成，请先删除该文件。")