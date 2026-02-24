# -*- coding: utf-8 -*-
"""
Steel02 屈服检测脚本

读取已有数据集 opensees_surrogate_dataset_6000.csv，
使用其中每行的参数组合重新运行 OpenSees 时程分析，
判断 Steel02 材料是否屈服，在 CSV 尾部追加 steel02_yielded 列。
    1 = 屈服 (|stress| >= Fy_add)
    0 = 未屈服
   -1 = 分析失败
"""

# ==================================================================
# --- 超参数定义 (与参考脚本一致) ---
# ==================================================================
NUM_FLOORS = 5
K_BASE_5_FACTOR = 0.85
B = 0.02              # Steel02运动硬化比
R0 = 18.5             # Steel02过渡参数
CR1 = 0.925           # Steel02过渡参数
CR2 = 0.15            # Steel02过渡参数
DAMPING_RATIO = 0.05
N_EIGEN = 2
DT = 0.02             # 时间步长 (s)
NUM_STEPS = 3000       # 分析步数
ACCELERATION_FACTOR = 9.81

# --- 路径配置 ---
INPUT_CSV = r"X:\pyproject\Sur-Mod\CVS数据集\opensees_surrogate_dataset_6000.csv"
OUTPUT_CSV = r"X:\pyproject\Sur-Mod\CVS数据集\opensees_surrogate_dataset_6000_yielded.csv"
CHECKPOINT_INTERVAL = 500  # 每处理多少行保存一次中间结果

import sys
import os

try:
    import openseespy.opensees as ops
except Exception as e:
    print("\n" + "!" * 60)
    print("OpenSeesPy 导入失败！")
    print(f"错误信息: {e}")
    print("-" * 60)
    print("常见解决方案:")
    print("1. 确保已安装 Microsoft Visual C++ Redistributable (VC_redist.x64.exe)。")
    print("   下载地址: https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist")
    print("2. 尝试更新 openseespy 版本。")
    print("!" * 60 + "\n")
    raise e

import numpy as np
import pandas as pd
from tqdm import tqdm
import multiprocessing


# ==================================================================
# --- 第1部分: OpenSees 屈服检测分析函数 ---
# ==================================================================
def run_yield_detection(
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
    使用OpenSees构建模型并执行时程分析，检测Steel02材料是否屈服。

    返回:
        (1, "")   - Steel02材料已屈服 (|stress| >= Fy_add)
        (0, "")   - 未屈服
        (-1, reason) - 分析失败，reason 为失败原因描述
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
        return -1, f"特征值求解失败: 期望{n_eigen}个特征值，实际得到{len(eigenvalues) if eigenvalues else 0}个"

    omega_i = eigenvalues[0] ** 0.5
    omega_j = eigenvalues[1] ** 0.5
    alpha_m = damping_ratio * (2 * omega_i * omega_j) / (omega_i + omega_j)
    beta_k = damping_ratio * 2 / (omega_i + omega_j)
    ops.rayleigh(alpha_m, beta_k, 0.0, 0.0)

    # 6. 定义地震荷载
    accel_file_path_tcl = accel_file_path.replace("\\", "/")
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

    # 8. 运行分析并检测屈服
    yielded = 0
    for i in range(num_steps):
        if ops.analyze(1, dt) < 0:
            current_time = ops.getTime()
            return -1, f"瞬态分析不收敛: 在第{i+1}/{num_steps}步(t={current_time:.4f}s)时分析失败"

        # 获取Steel02材料单元的应力
        # 方法1: 直接从单元获取力（对于zeroLength单元更可靠）
        try:
            # zeroLength单元的localForce返回单元内力
            force_response = ops.eleResponse(ele_add_tag, 'force')
            if force_response and len(force_response) > 0:
                # 计算应力：应力 = 力，因为Steel02是单轴材料
                # 对于zeroLength单元，force就是材料的应力乘以隐含的单位面积
                current_stress = abs(force_response[0])
                if current_stress >= Fy_add:
                    yielded = 1
                    break
            else:
                # 备选方法: 通过变形计算是否屈服
                # 屈服变形 = Fy / k_add
                disp_node1 = ops.nodeDisp(1, 1)
                yield_disp = Fy_add / k_add_param
                if abs(disp_node1) >= yield_disp:
                    yielded = 1
                    break
        except Exception:
            # 如果获取响应失败，使用位移判断
            disp_node1 = ops.nodeDisp(1, 1)
            yield_disp = Fy_add / k_add_param
            if abs(disp_node1) >= yield_disp:
                yielded = 1
                break

    return yielded, ""


# ==================================================================
# --- 第2部分: 单数据点处理函数 ---
# ==================================================================
def process_single_row(args):
    """
    处理一行CSV数据：提取参数 -> 运行OpenSees分析 -> 返回屈服标志和失败原因。

    返回:
        (row_idx, yield_flag, failure_reason)
    """
    row_idx, row_data = args

    floor_mass = float(row_data['floor_mass'])
    floor_height = float(row_data['floor_height'])
    k_base_1_4 = float(row_data['k_base_1_4'])
    k_add = float(row_data['k_add'])
    Fy_add = float(row_data['Fy_add'])
    txt_path = str(row_data['txt_path'])

    # 将路径分隔符统一，确保文件路径格式正确
    txt_path = txt_path.replace("/", os.sep).replace("\\", os.sep)

    # 检查地震波文件是否存在
    if not os.path.exists(txt_path):
        return row_idx, -1, f"地震波文件不存在: {txt_path}"

    masses = [floor_mass] * 4 + [floor_mass * 0.85]

    try:
        result, reason = run_yield_detection(
            accel_file_path=txt_path,
            masses=masses,
            k_add_param=k_add,
            num_floors=NUM_FLOORS,
            floor_height=floor_height,
            Fy_add=Fy_add,
            k_base_1_4=k_base_1_4,
            k_base_5_factor=K_BASE_5_FACTOR,
            dt=DT,
            num_steps=NUM_STEPS,
            acceleration_factor=ACCELERATION_FACTOR,
            damping_ratio=DAMPING_RATIO,
            n_eigen=N_EIGEN,
            b=B, r0=R0, cr1=CR1, cr2=CR2
        )
        return row_idx, result, reason
    except Exception as e:
        return row_idx, -1, f"Python异常: {type(e).__name__}: {str(e)}"


# ==================================================================
# --- 第3部分: 主程序 ---
# ==================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Steel02 屈服检测脚本")
    print("=" * 60)

    # 1. 加载数据集
    if not os.path.exists(INPUT_CSV):
        print(f"错误: 输入数据集 '{INPUT_CSV}' 不存在。")
        sys.exit(1)

    df = pd.read_csv(INPUT_CSV)
    total_rows = len(df)
    print(f"成功加载数据集，共 {total_rows} 行。")
    print(f"列: {df.columns.tolist()}")

    # 2. 断点续算：检查已有进度
    start_idx = 0
    if os.path.exists(OUTPUT_CSV):
        df_existing = pd.read_csv(OUTPUT_CSV)
        if 'steel02_yielded' in df_existing.columns:
            # 找到已经处理过的行数（非NaN的行数）
            processed = df_existing['steel02_yielded'].notna().sum()
            print(f"发现已有进度文件，已处理 {processed}/{total_rows} 行。")

            if processed >= total_rows:
                print("所有行已处理完毕，无需继续。")
                sys.exit(0)

            # 恢复已有结果
            df['steel02_yielded'] = df_existing['steel02_yielded']
            start_idx = int(processed)
            print(f"从第 {start_idx} 行继续处理...")
        else:
            print("已有输出文件但不包含 steel02_yielded 列，将从头开始。")
    else:
        print("无已有进度，从头开始处理。")

    # 初始化 steel02_yielded 列（如果不存在）
    if 'steel02_yielded' not in df.columns:
        df['steel02_yielded'] = np.nan
    if 'failure_reason' not in df.columns:
        df['failure_reason'] = ''

    # 3. 准备待处理的行
    remaining_indices = list(range(start_idx, total_rows))
    num_remaining = len(remaining_indices)
    print(f"待处理: {num_remaining} 行")

    # 准备参数列表（转为dict以避免multiprocessing序列化问题）
    task_list = []
    for idx in remaining_indices:
        row = df.iloc[idx].to_dict()
        task_list.append((idx, row))

    # 4. 多核并行处理
    num_cores = multiprocessing.cpu_count()
    print(f"使用 {num_cores} 个CPU核心并行处理...")
    print(f"每 {CHECKPOINT_INTERVAL} 行保存一次中间结果。")
    print("-" * 60)

    processed_count = 0
    batch_results = []

    with multiprocessing.Pool(num_cores) as pool:
        pbar = tqdm(total=num_remaining, desc="屈服检测分析")

        for row_idx, yield_flag, fail_reason in pool.imap(process_single_row, task_list):
            df.at[row_idx, 'steel02_yielded'] = yield_flag
            df.at[row_idx, 'failure_reason'] = fail_reason if yield_flag == -1 else ''
            processed_count += 1
            batch_results.append((row_idx, yield_flag, fail_reason))
            pbar.update(1)

            # 定期保存检查点
            if processed_count % CHECKPOINT_INTERVAL == 0:
                df.to_csv(OUTPUT_CSV, index=False)
                n_yielded = (df['steel02_yielded'] == 1).sum()
                n_not_yielded = (df['steel02_yielded'] == 0).sum()
                n_failed = (df['steel02_yielded'] == -1).sum()
                pbar.set_postfix({
                    '屈服': int(n_yielded),
                    '未屈服': int(n_not_yielded),
                    '失败': int(n_failed)
                })

        pbar.close()

    # 5. 最终保存
    # 将 steel02_yielded 转为整数类型
    df['steel02_yielded'] = df['steel02_yielded'].astype(int)
    df.to_csv(OUTPUT_CSV, index=False)

    # 6. 打印统计信息
    n_yielded = (df['steel02_yielded'] == 1).sum()
    n_not_yielded = (df['steel02_yielded'] == 0).sum()
    n_failed = (df['steel02_yielded'] == -1).sum()

    print("\n" + "=" * 60)
    print("处理完成！统计信息：")
    print(f"  总行数:     {total_rows}")
    print(f"  屈服 (1):   {n_yielded} ({n_yielded/total_rows*100:.1f}%)")
    print(f"  未屈服 (0): {n_not_yielded} ({n_not_yielded/total_rows*100:.1f}%)")
    print(f"  失败 (-1):  {n_failed} ({n_failed/total_rows*100:.1f}%)")

    # 打印失败原因分布
    if n_failed > 0:
        print("\n  失败原因分布：")
        # 提取失败行的原因，按照原因前缀分类统计
        failed_reasons = df.loc[df['steel02_yielded'] == -1, 'failure_reason']
        # 提取原因类别（冒号前的部分）
        reason_categories = failed_reasons.apply(
            lambda x: x.split(':')[0].strip() if isinstance(x, str) and x else '未知原因'
        )
        reason_counts = reason_categories.value_counts()
        for reason, count in reason_counts.items():
            print(f"    - {reason}: {count} ({count/n_failed*100:.1f}%)")

    print(f"\n结果已保存至: {OUTPUT_CSV}")
    print("=" * 60)
