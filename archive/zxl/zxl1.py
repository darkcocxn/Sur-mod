import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from openseespy import opensees as ops
from pyearthquake import Motion, Suite, Spectrum
import plotly
from SmartAnalyze import SmartAnalyzeTransient
import os, time, sys
from matplotlib.patches import Patch

# 加载地震波套件
su = Suite.load("migrated_chinese.suite")  # 包含多条地震波加速度信息以及时间步


def run_one_eq(eq, factor, kd, vd, con, outdir):  # 分析一条地震波
    os.makedirs(outdir, exist_ok=True)  # 创建输出目录
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ndf = 4  # 四个自由度
    masses = [30, 30, 30, 18]  # 各层质量
    moes = [7700, 5400, 3900, 3100]  # 各层钢框架刚度 - 见设计用表-原原型结构.xlsx
    yields = [240000, 168000, 121000, 96000]  # 各层屈服点
    ops.node(0, 0.)  # 固定端
    ops.fix(0, 1)
    for i in range(ndf):
        ops.node(i + 1, 0.)  # 都使用零长单元，坐标为0.
    for i in range(ndf):
        ops.mass(i + 1, masses[i])
    for i in range(ndf):
        ops.uniaxialMaterial("Steel01", i + 1, yields[i], moes[i], 0.001)  # 理想弹塑性模型
    for i in range(ndf):
        ops.element("twoNodeLink", i + 1, i, i + 1, "-mat", i + 1, "-dir" , 1)  # 使用twoNodeLink创建弹簧

    for i in range(ndf):
        ops.node(i + 11, 0.)
        ops.mass(i + 11, 0.1)  # 赋予填充墙小质量，避免不收敛
        ops.uniaxialMaterial("DowelType", i + 11, *con)
        ops.uniaxialMaterial("Steel01", i + 21, vd[i], kd, 0.001)  # 耗能装置
        ops.element("twoNodeLink", i + 11, i, i + 11, "-mat", i + 11, "-dir", 1)
        ops.element("twoNodeLink", i + 21, i + 11, i + 1, "-mat", i + 21, "-dir", 1)
    accel = su.motions[eq].accel * factor  # 读取第eq号地震波的加速度时程，乘以缩放系数factor
    ########################################## add by dong
    combined_accel = np.hstack([accel, [0] * 1000, accel])  # 拼接地震波
    npts = len(accel)  # 原始地震波的点数
    combined_npts = npts * 2 + 1000
    ############################################
    # 定义地震动时间序列（Path类型，即按时间路径加载）
    # 参数：时间序列类型、编号(1)、时间步(dt)、加速度值(combined_accel)、缩放因子（9800=1g转mm/s²，su.factors[eq]=地震波自身缩放）
    ops.timeSeries("Path", 1, "-dt", su.motions[eq].dt, "-values", *combined_accel.tolist(), "-factor",
                   float(9800 * su.factors[eq]))
    ops.pattern("UniformExcitation", 1, 1, "-accel", 1)
    damping = 0.05
    eigens = ops.eigen(2)
    omega1 = eigens[0] ** 0.5
    omega2 = eigens[1] ** 0.5
    beta = 2 * damping / (omega1 + omega2)
    alpha = beta * omega1 * omega2
    ops.rayleigh(alpha, beta, 0., 0.)

    ops.recorder("Node", "-file", outdir + "disps_frame.txt", "-time", "-node", *range(1, ndf + 1), "-dof", 1,
                 "disp")  # 记录位移时程
    ops.recorder("Node", "-file", outdir + "disps_wall.txt", "-time", "-node", *range(11, ndf + 11), "-dof", 1,
                 "disp")  # 记录位移时程
    ops.recorder("Element", "-file", outdir + "forces_frame.txt", "-ele", *range(1, ndf + 1), "force")  # 记录内力时程
    ops.recorder("Element", "-file", outdir + "forces_wall.txt", "-ele", *range(11, ndf + 11), "force")  # 记录内力时程
    ops.recorder("Element", "-file", outdir + "forces_damper_1.txt", "-ele", *range(21, ndf + 21), "force")  # 记录内力时程
    ops.system("BandGeneral")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.algorithm("BFGS")  # 替换Newton，BFGS对刚度突变/深度非线性更鲁棒
    # ops.algorithm("Newton")
    ops.analysis("Transient")
    ctrl = {
        "testTol": 1.0e-4,  # 原1e-6 → 1e-4，放宽能量容差
        "looseTestTolTo": 1.0e-3,  # 兜底容差
        "maxIter": 300,  # 增加最大迭代次数
        "tryAddTestTimes": True,
        "tryLooseTestTol": True,
        'looseTestTolTo': 1.0e-4,  # 从5%收紧到0.01%，杜绝伪收敛
        'tryAlterAlgoTypes': True,
        'algoTypes': [10, 40, 60],  # 10=BFGS算法，优先用鲁棒的算法
        'maxIter': 200  # 增加最大迭代次数，兜底收敛
    }
    #########################################  add by dong
    # 分三段运行瞬态分析（业务特殊逻辑：耗能装置参数动态调整）
    # 第一段：原始地震波+500步，带耗能装置
    code = SmartAnalyzeTransient(su.motions[eq].dt, su.motions[eq].npts + 500, ctrl)
    # 删旧摩擦装置的代码（你原本的）
    for i in range(ndf):
        ops.remove('ele', i + 21)
        ops.remove('material', i + 21)

    # ========== 新增：重置分析器 ==========
    ops.system("BandGeneral")  # 重新初始化求解器
    ops.numberer("Plain")  # 重新初始化编号器
    ops.constraints("Plain")  # 重新初始化约束处理
    ops.algorithm("BFGS")  # 换用更鲁棒的BFGS算法（适配刚度突变）
    ops.integrator("Newmark", 0.5, 0.25)  # 重新初始化积分器
    ops.analysis("Transient")  # 重新初始化分析器
    # =====================================
    # 第二段分析（无摩擦装置）
    code += SmartAnalyzeTransient(su.motions[eq].dt, 500, ctrl)
    # 加新摩擦装置的代码（你原本的）
    for i in range(ndf):
        new_tag = i + 31
        ops.uniaxialMaterial("Steel01", new_tag, vd[i] * 1.1, kd, 0.001)
        ops.element("twoNodeLink", new_tag, i + 11, i + 1, "-mat", new_tag, "-dir", 1)
    ops.recorder("Element", "-file", outdir + "forces_damper_2.txt", "-ele", *range(31, ndf + 31), "force")  # 仅标识此记录器
    # ========== 新增：再次重置分析器 ==========
    ops.system("BandGeneral")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.algorithm("BFGS")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    # =====================================
    # 第三段分析（新摩擦装置）
    code += SmartAnalyzeTransient(su.motions[eq].dt, npts, ctrl)
    #############################################
    # ========== 核心修改1：裁剪forces_damper_1.txt保留前npts+500行 ==========
    damper1_path = outdir + "forces_damper_1.txt"
    keep_lines = npts + 1000  # 要保留的行数
    # 读取文件并裁剪
    with open(damper1_path, 'r', encoding='utf-8') as f:
        all_lines = f.readlines()
    # 只保留前keep_lines行（如果行数不足则保留全部）
    trimmed_lines = all_lines[:keep_lines]
    # 覆盖写回原文件
    with open(damper1_path, 'w', encoding='utf-8') as f:
        f.writelines(trimmed_lines)
    # ======================================================================


    with open(outdir + "\\forces_damper_1.txt", 'r') as f_old, \
            open(outdir + "\\forces_damper_2.txt", 'r') as f_new, \
            open(outdir + "\\forces_damper.txt", 'w') as f_final:
        f_final.write(f_old.read() + f_new.read())

    return code


def collector(outdir, delete=True):
    # 输出结果
    print(f"collecting {outdir}")
    disps_frame = np.loadtxt(outdir + "disps_frame.txt")
    disps_wall = np.loadtxt(outdir + "disps_wall.txt")
    forces_frame = np.loadtxt(outdir + "forces_frame.txt")
    forces_wall = np.loadtxt(outdir + "forces_wall.txt")
    forces_damper = np.loadtxt(outdir + "forces_damper.txt")
    times = disps_frame[:, 0]
    dframes = [disps_frame[:, 1]] + [disps_frame[:, i + 1] - disps_frame[:, i] for i in range(1, 4)]
    dwalls = [disps_wall[:, 1]] + [disps_wall[:, i + 1] - disps_frame[:, i] for i in range(1, 4)]
    ddampers = [dframes[i] - dwalls[i] for i in range(4)]
    fframes = [forces_frame[:, i * 2 + 1] for i in range(4)]
    fwalls = [forces_wall[:, i * 2 + 1] for i in range(4)]
    fdampers = [forces_damper[:, i * 2 + 1] for i in range(4)]

    # 计算滞回曲线面积（耗能）
    def calculate_energy(x, y):
        """计算滞回曲线的面积（耗能）"""
        return np.array([np.abs(np.trapezoid(y[:i], x[:i])) for i in range(len(x))])  # 使用梯形法计算面积

    eframe1 = calculate_energy(dframes[0], fframes[0])
    eframe2 = calculate_energy(dframes[1], fframes[1])
    eframe3 = calculate_energy(dframes[2], fframes[2])
    eframe4 = calculate_energy(dframes[3], fframes[3])
    ewall1 = calculate_energy(dwalls[0], fwalls[0])
    ewall2 = calculate_energy(dwalls[1], fwalls[1])
    ewall3 = calculate_energy(dwalls[2], fwalls[2])
    ewall4 = calculate_energy(dwalls[3], fwalls[3])
    edamper1 = calculate_energy(ddampers[0], fdampers[0])
    edamper2 = calculate_energy(ddampers[1], fdampers[1])
    edamper3 = calculate_energy(ddampers[2], fdampers[2])
    edamper4 = calculate_energy(ddampers[3], fdampers[3])

    d = pd.DataFrame({
        "times": times,
        "dframe1": dframes[0],
        "dframe2": dframes[1],
        "dframe3": dframes[2],
        "dframe4": dframes[3],
        "dwall1": dwalls[0],
        "dwall2": dwalls[1],
        "dwall3": dwalls[2],
        "dwall4": dwalls[3],
        "ddamper1": ddampers[0],
        "ddamper2": ddampers[1],
        "ddamper3": ddampers[2],
        "ddamper4": ddampers[3],
        "fframe1": fframes[0],
        "fframe2": fframes[1],
        "fframe3": fframes[2],
        "fframe4": fframes[3],
        "fwall1": fwalls[0],
        "fwall2": fwalls[1],
        "fwall3": fwalls[2],
        "fwall4": fwalls[3],
        "fdamper1": fdampers[0],
        "fdamper2": fdampers[1],
        "fdamper3": fdampers[2],
        "fdamper4": fdampers[3],
        "eframe1": eframe1,
        "eframe2": eframe2,
        "eframe3": eframe3,
        "eframe4": eframe4,
        "ewall1": ewall1,
        "ewall2": ewall2,
        "ewall3": ewall3,
        "ewall4": ewall4,
        "edamper1": edamper1,
        "edamper2": edamper2,
        "edamper3": edamper3,
        "edamper4": edamper4,
    })
    d.to_csv(outdir + "collected.csv", index=False)

    d1 = pd.DataFrame({
        "dframe1": max(abs(dframes[0])),
        "dframe2": max(abs(dframes[1])),
        "dframe3": max(abs(dframes[2])),
        "dframe4": max(abs(dframes[3])),
        "dwall1": max(abs(dwalls[0])),
        "dwall2": max(abs(dwalls[1])),
        "dwall3": max(abs(dwalls[2])),
        "dwall4": max(abs(dwalls[3])),
        "ddamper1": max(abs(ddampers[0])),
        "ddamper2": max(abs(ddampers[1])),
        "ddamper3": max(abs(ddampers[2])),
        "ddamper4": max(abs(ddampers[3])),
        "fframe1": max(abs(fframes[0])),
        "fframe2": max(abs(fframes[1])),
        "fframe3": max(abs(fframes[2])),
        "fframe4": max(abs(fframes[3])),
        "fwall1": max(abs(fwalls[0])),
        "fwall2": max(abs(fwalls[1])),
        "fwall3": max(abs(fwalls[2])),
        "fwall4": max(abs(fwalls[3])),
        "fdamper1": max(abs(fdampers[0])),
        "fdamper2": max(abs(fdampers[1])),
        "fdamper3": max(abs(fdampers[2])),
        "fdamper4": max(abs(fdampers[3])),
        "eframe1": eframe1[-1],
        "eframe2": eframe2[-1],
        "eframe3": eframe3[-1],
        "eframe4": eframe4[-1],
        "ewall1": ewall1[-1],
        "ewall2": ewall2[-1],
        "ewall3": ewall3[-1],
        "ewall4": ewall4[-1],
        "edamper1": edamper1[-1],
        "edamper2": edamper2[-1],
        "edamper3": edamper3[-1],
        "edamper4": edamper4[-1],
    }, index=[0])
    d1.to_csv(outdir + "collected_max.csv", index=False)
    if delete:
        os.remove(outdir + "disps_frame.txt")
        os.remove(outdir + "disps_wall.txt")
        os.remove(outdir + "forces_frame.txt")
        os.remove(outdir + "forces_wall.txt")
        os.remove(outdir + "forces_damper.txt")
        os.remove(outdir + "forces_damper_1.txt")
        os.remove(outdir + "forces_damper_2.txt")
    return d


def plot_one(outdir, eq, su):  # 新增eq和su参数用于分段计算
    data = pd.read_csv(outdir + "collected.csv")

    # 设置中文字体（以 Windows 为例）
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
    plt.rcParams['legend.fontsize'] = 8  # 适配多子图，缩小图例字号
    plt.rcParams['axes.labelsize'] = 10  # 全局设置
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题

    # 计算分段时间点
    npts = su.motions[eq].npts
    dt = su.motions[eq].dt
    # 第一阶段结束时间：原始地震波（耗能装置正常工作）
    t_phase1_end = (npts + 0) * dt
    # 中间段结束时间：500步无耗能装置 + 1000个0点
    t_mid_end = t_phase1_end + (1000) * dt
    # 第三段（重新安装摩擦装置）从下一时步才真正开始。
    # 若直接使用 >= t_mid_end，会把第二段最后一个“无摩擦装置”点与第三段首点连起来，
    # 在修复后滞回图里形成一条错误折线。
    t_phase2_start = t_mid_end + dt
    # 筛选两段有效数据，中间段不绘制
    data_phase1 = data[data['times'] <= t_phase1_end].copy()  # 修复前（正常）
    data_phase2 = data[data['times'] >= t_phase2_start].copy()  # 修复后

    # ===================== 1. 位移时程图（保留原有逻辑，仅适配字体） =====================
    fig, ax = plt.subplots(4, 1, sharex=True, sharey=True, figsize=(8, 6))
    for i in range(4):
        # 第一阶段：耗能装置正常（线宽1）
        ax[4 - i - 1].plot(data_phase1['times'], data_phase1[f"dframe{i + 1}"], label="框架(正常)", linewidth=1,
                           color='orange')
        ax[4 - i - 1].plot(data_phase1["times"], data_phase1[f"dwall{i + 1}"], label="填充墙(正常)", linewidth=1,
                           color='blue')
        # 第二阶段：耗能装置修复后（线宽2，加粗）
        ax[4 - i - 1].plot(data_phase2['times'], data_phase2[f"dframe{i + 1}"], label="框架(修复后)", linewidth=1,
                           linestyle='--', color='orange')
        ax[4 - i - 1].plot(data_phase2["times"], data_phase2[f"dwall{i + 1}"], label="填充墙(修复后)", linewidth=1,
                           linestyle='--', color='blue')
        ax[4 - i - 1].set_ylabel(f"第{i + 1}层\n位移 (mm)")
        ax[4 - i - 1].set_xlim([0, data["times"].tolist()[-1]])
        ax[4 - i - 1].legend(loc='upper right')
    ax[-1].set_xlabel("时间 (s)")
    fig.savefig(outdir + "timehistory.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ===================== 2. 重构滞回曲线图：8行3列（优化版） =====================
    # 定义颜色映射（统一风格）
    color_map = {
        "wall": "blue",
        "damper": "orange",
        "frame": "red"
    }
    # 预计算所有层的全局极值（统一坐标轴范围，便于对比）
    x_limits = [np.inf, -np.inf]  # [min, max]
    y_limits = [np.inf, -np.inf]
    for i in range(1, 5):
        # 位移极值（mm）
        for comp in ["dwall", "ddamper", "dframe"]:
            val = pd.concat([data_phase1[f"{comp}{i}"], data_phase2[f"{comp}{i}"]])
            x_limits[0] = min(x_limits[0], val.min())
            x_limits[1] = max(x_limits[1], val.max())
        # 力极值（kN）
        for comp in ["fwall", "fdamper", "fframe"]:
            val = pd.concat([data_phase1[f"{comp}{i}"], data_phase2[f"{comp}{i}"]]) / 1000
            y_limits[0] = min(y_limits[0], val.min())
            y_limits[1] = max(y_limits[1], val.max())
    # 坐标轴范围扩大1.2倍，避免曲线贴边
    x_limits = [x_limits[0] * 1.2, x_limits[1] * 1.2]
    y_limits = [y_limits[0] * 1.2, y_limits[1] * 1.2]

    # 创建8行3列的画布（figsize适配多子图，dpi提高清晰度）
    fig, axes = plt.subplots(8, 3, figsize=(12, 16), dpi=100)

    # 设置顶部列标题
    col_titles = ["填充墙", "摩擦装置", "框架"]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=11, pad=8)

    # 遍历1-4层+修复前/后（行）、填充墙/摩擦装置/框架（列）
    row_idx = 0  # 行索引
    for floor in range(1, 5):  # 1-4层
        for phase, phase_name, phase_data in [
            ("修复前", "正常", data_phase1),
            ("修复后", "修复后", data_phase2)
        ]:
            # 第0列：填充墙滞回曲线
            ax_wall = axes[row_idx, 0]
            ax_wall.plot(
                phase_data[f"dwall{floor}"],
                phase_data[f"fwall{floor}"] / 1000,  # 转kN
                color=color_map["wall"],
                linewidth=0.8
            )
            # 第1列：摩擦装置滞回曲线
            ax_damper = axes[row_idx, 1]
            ax_damper.plot(
                phase_data[f"ddamper{floor}"],
                phase_data[f"fdamper{floor}"] / 1000,
                color=color_map["damper"],
                linewidth=0.8
            )
            # 第2列：框架滞回曲线
            ax_frame = axes[row_idx, 2]
            ax_frame.plot(
                phase_data[f"dframe{floor}"],
                phase_data[f"fframe{floor}"] / 1000,
                color=color_map["frame"],
                linewidth=0.8
            )

            # 统一设置所有子图的坐标轴范围和网格
            for col in range(3):
                ax = axes[row_idx, col]
                ax.set_xlim(x_limits)
                ax.set_ylim(y_limits)
                ax.grid(alpha=0.3)  # 加网格，便于读数

                # 仅保留最左侧列的纵轴标签、最底部行的横轴标签
                if col != 0:  # 非第一列，隐藏纵轴刻度标签
                    ax.set_yticklabels([])
                if row_idx != 7:  # 非最后一行，隐藏横轴刻度标签
                    ax.set_xticklabels([])

            # 设置行标题（仅第一列显示）
            axes[row_idx, 0].set_ylabel(f"{phase} 第{floor}层", rotation=90, labelpad=8, fontsize=9)

            row_idx += 1  # 行索引+1

    # 设置全局共用坐标轴标签
    fig.supxlabel("位移 (mm)", fontsize=12, y=0.04)
    fig.supylabel("力 (kN)", fontsize=12, x=0.04)

    # 创建侧边竖向图例



    # 调整子图间距，避免重叠
    plt.subplots_adjust(left=0.08, right=0.90, top=0.96, bottom=0.06, wspace=0.1, hspace=0.1)
    fig.savefig(outdir + "hysteresis_8x3.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ===================== 3. 耗能时程图（保留原有逻辑，适配字体） =====================
    x_min_eng = data["times"].min()
    x_max_eng = data["times"].max()
    y_max_eng = 0
    # 计算全局最大耗能
    for i in range(1, 5):
        ewall_all = pd.concat([data_phase1[f"ewall{i}"], data_phase2[f"ewall{i}"]]) / 1e6
        edamper_all = pd.concat([data_phase1[f"edamper{i}"], data_phase2[f"edamper{i}"]]) / 1e6
        eframe_all = pd.concat([data_phase1[f"eframe{i}"], data_phase2[f"eframe{i}"]]) / 1e6
        y_max_eng = max(y_max_eng, ewall_all.max(), edamper_all.max(), eframe_all.max())

    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    for i, axis in enumerate(ax.flatten()):
        # 第一阶段：耗能装置正常（线宽1）
        axis.plot(data_phase1["times"], data_phase1[f"ewall{i + 1}"] / 1000000, label="填充墙(正常)", linewidth=1,
                  color='blue')
        axis.plot(data_phase1["times"], data_phase1[f"edamper{i + 1}"] / 1000000, label="耗能装置(正常)", linewidth=1,
                  color='orange')
        axis.plot(data_phase1["times"], data_phase1[f"eframe{i + 1}"] / 1000000, label="框架(正常)", linewidth=1,
                  color='red')
        # 第二阶段：耗能装置修复后（线宽2）
        axis.plot(data_phase2["times"], data_phase2[f"ewall{i + 1}"] / 1000000, label="填充墙(修复后)", linewidth=1,
                  linestyle='--', color='blue')
        axis.plot(data_phase2["times"], data_phase2[f"edamper{i + 1}"] / 1000000, label="耗能装置(修复后)", linewidth=1,
                  linestyle='-', color='orange')
        axis.plot(data_phase2["times"], data_phase2[f"eframe{i + 1}"] / 1000000, label="框架(修复后)", linewidth=1,
                  linestyle='-', color='green')

        axis.set_xlim(x_min_eng, x_max_eng)
        axis.set_ylim(0, y_max_eng * 1.1)
        axis.set_xlabel("时间 (s)")
        axis.set_ylabel("耗能 (MJ)")
        axis.legend(loc="upper left")
        axis.set_title(f"第{i + 1}层耗能时程")
    plt.tight_layout()
    fig.savefig(outdir + "dissipation.png", dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    #######  内部填充墙+耗能装置（仅保留S6A05参数）
    kd = 50000
    vd = [157300, 157300, 157300, 157300]
    # 仅保留S6A05参数组
    S6A05 = [8.0, 0.6, 1.8, 1.3, 1.1, 1.0, 0.0, 5.0, 2.0, 0.0, 0.0, "-piecewise",
             3.85, 87.4, 5.60, 76.0, 8.75, 80.3, 9.66, 24.6, 12.80, 21.9]


    def kn2n(p, f=6000):
        return [
            p[0] * f, p[1] * f, p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], "-piecewise"
        ] + [item * f if i % 2 == 1 else item for i, item in enumerate(p[12:])]


    logfile = "log.txt"
    # 遍历地震波
    for eq in range(30):
        # 固定使用S6A05参数组
        con = S6A05
        # 仅处理指定的地震波（原逻辑中的eq范围）
        if eq in [0, 1, 2, 11, 18]:
            # 输出目录含地震波编号和参数组名称，便于识别
            outdir = f"{eq}_S6A05/"
            # 运行分析或处理结果（根据命令行参数）
            if len(sys.argv) == 2 and sys.argv[1] == "run":
                with open(logfile, "a") as lf:
                    lf.write(f"{time.asctime()} start eq#={eq}, con=S6A05\n")
                code = run_one_eq(eq, 1, kd, vd, kn2n(con), outdir)
                with open(logfile, "a") as lf:
                    lf.write(f"{time.asctime()} finish eq#={eq}, con=S6A05, code {code}\n")
            else:
                collector(outdir, delete=False)
                # 调用绘图函数时传入eq和su参数
                plot_one(outdir, eq, su)
