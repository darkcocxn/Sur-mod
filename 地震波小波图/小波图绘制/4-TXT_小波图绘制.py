import numpy as np
import pywt
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import math
import os
import glob
from scipy.signal import butter, filtfilt  # <-- 新增：导入滤波器
import re  # <-- 新增：用于提取DT

# --- 0. 设置 Matplotlib ---
# 切换到非交互式后端，适用于批量保存文件
import matplotlib

matplotlib.use('Agg')

plt.rcParams['font.sans-serif'] = ['SimHei']  # (保留，虽然此脚本中不显示文字)
plt.rcParams['axes.unicode_minus'] = False  # (保留)
plt.ioff()  # 关闭交互式绘图模式

print("Matplotlib 后端设置为 'Agg'，关闭交互式模式。")

# --- 1. 定义常量（超参数集中定义） ---
# 目录（替换为实际路径）
INPUT_DIR = r'X:\pyproject\Sur-Mod\Origin-earthquake-file\6000'  # 输入路径：包含所有TXT文件的目录
OUTPUT_DIR = r'X:\pyproject\Sur-Mod\地震波小波图\6000-1'  # 输出路径：保存PNG图像的目录

# 信号处理参数
TOTAL_DURATION = 30  # 小波分析所需的总持续时间 (秒)，固定以标准化图像
MIN_FREQ = 0.1  # 最小频率 (Hz)，避免0Hz附近的问题
MAX_FREQ = 25.0  # 目标最大频率 (Hz)，实际将取 min(此值, fs/2)
NUM_FREQS = 2048 # 频率点数 (匹配Y轴像素)
WAVELET_NAME = 'cgau8'  # 小波名称

# 滤波器参数
FILTER_ENABLED = True  # 开关：是否启用低通滤波器
FILTER_ORDER = 5       # 滤波器阶数
FILTER_CUTOFF_FREQ = 24.0  # 目标截止频率 (Hz)，实际将取 min(此值, fs/2 - 0.1)

# 绘图参数
FIG_SIZE_PX = 256  # 目标像素尺寸
DPI = 256
FIG_SIZE_INCH = (FIG_SIZE_PX / DPI, FIG_SIZE_PX / DPI)  # (1.0, 1.0)

# --- 2. 定义颜色映射（蓝 → 绿 → 黄 → 红）---
# 创建 "Blue -> Green -> Yellow -> Red" 连续颜色映射（随强度升高）
cdict = {
    'red':   [(0.0,  0.0, 0.0),   # 0.0  -> Blue
              (0.33, 0.0, 0.0),   # 0.33 -> Green
              (0.66, 1.0, 1.0),   # 0.66 -> Yellow
              (1.0,  1.0, 1.0)],  # 1.0  -> Red

    'green': [(0.0,  0.0, 0.0),   # 0.0  -> Blue
              (0.33, 1.0, 1.0),   # 0.33 -> Green
              (0.66, 1.0, 1.0),   # 0.66 -> Yellow
              (1.0,  0.0, 0.0)],  # 1.0  -> Red

    'blue':  [(0.0,  1.0, 1.0),   # 0.0  -> Blue
              (0.33, 0.0, 0.0),   # 0.33 -> Green
              (0.66, 0.0, 0.0),   # 0.66 -> Yellow
              (1.0,  0.0, 0.0)]   # 1.0  -> Red
}
bgyr_cmap = LinearSegmentedColormap('BlueGreenYellowRed', cdict)
print("自定义 Colormap 'BlueGreenYellowRed' 已创建（蓝→绿→黄→红）。")

# --- 3. 定义辅助函数：预计算尺度和频率 ---
def get_scales_and_freqs(wavelet_name, min_freq, max_freq, num_freqs, dt):
    """
    预先计算 CWT 的尺度和对应的频率。
    """
    frequencies = np.linspace(min_freq, max_freq, num_freqs)
    try:
        normalized_frequencies = frequencies * dt
        # 调用 frequency2scale 时不使用 dt 参数 (按原脚本逻辑)
        scales = pywt.frequency2scale(wavelet_name, normalized_frequencies)

        # 确保 scales 和 frequencies 的排序一致
        sort_indices = np.argsort(scales)
        scales_sorted = scales[sort_indices]
        frequencies_for_plot = frequencies[sort_indices]  # Y轴频率

        return scales_sorted, frequencies_for_plot

    except ValueError as e:
        print(f"错误: 无法为 {wavelet_name} 计算尺度。错误: {e}")
        return None, None

# --- 4. 定义核心处理函数 ---
def process_and_plot(input_file, output_file):
    """
    加载单个文件，从文件名提取DT，执行 CWT，并保存为 128x128 裸图。
    """
    fig = None  # 初始化 fig 变量
    try:
        # 1. 从文件名提取DT
        base_name = os.path.basename(input_file)
        match = re.search(r'_DT_(\d+\.\d+)', base_name)
        if not match:
            print(f"  跳过: {input_file} (未找到_DT_值)")
            return
        DT = float(match.group(1))
        if DT <= 0:
            print(f"  跳过: {input_file} (DT值无效: {DT})")
            return

        # 2. 计算采样频率和实际最大频率
        SAMPLING_FREQ = 1.0 / DT
        MAX_FREQ_ACTUAL = SAMPLING_FREQ / 2.0
        max_freq = min(MAX_FREQ, MAX_FREQ_ACTUAL)
        filter_cutoff = min(FILTER_CUTOFF_FREQ, MAX_FREQ_ACTUAL - 0.1) if FILTER_ENABLED else None

        # 3. 计算总点数和时间轴
        NUM_POINTS_TOTAL = math.ceil(TOTAL_DURATION / DT) + 1
        time_axis = np.linspace(0, TOTAL_DURATION, NUM_POINTS_TOTAL, endpoint=True)

        # 4. 计算尺度和频率
        scales, freqs_for_plot = get_scales_and_freqs(WAVELET_NAME, MIN_FREQ, max_freq, NUM_FREQS, DT)
        if scales is None:
            print(f"  跳过: {input_file} (无法计算尺度)")
            return

        # 5. 读取和处理数据
        original_data = np.loadtxt(input_file)
        num_points_loaded = len(original_data)

        if num_points_loaded <= 1:
            print(f"  跳过: {input_file} (数据行数 <= 1)")
            return

        # --- 新增：应用低通滤波器 ---
        data_to_process = original_data
        if FILTER_ENABLED and filter_cutoff > 0:
            try:
                # 设计巴特沃斯滤波器
                b, a = butter(FILTER_ORDER, filter_cutoff / (SAMPLING_FREQ / 2.0), btype='low')
                # 应用零相位滤波器
                data_to_process = filtfilt(b, a, original_data)
                # print(f"  已应用低通滤波器: {filter_cutoff} Hz") # 可选：取消注释以查看日志
            except Exception as filter_e:
                print(f"  警告: 滤波器应用失败 ({input_file}): {filter_e}")

        # 6. 准备补零数据
        data_for_analysis = np.zeros(NUM_POINTS_TOTAL)
        points_to_copy = min(num_points_loaded, NUM_POINTS_TOTAL)
        # 使用滤波后的数据
        data_for_analysis[:points_to_copy] = data_to_process[:points_to_copy]

        # 7. CWT (使用滤波后的数据)
        coefficients, _ = pywt.cwt(data_for_analysis, scales, WAVELET_NAME)
        power = np.abs(coefficients)

        # 8. 绘图 (核心修改：裸图)
        # 创建 Figure，精确控制尺寸和DPI，关闭边框
        fig = plt.figure(figsize=FIG_SIZE_INCH, dpi=DPI, frameon=False)

        # 添加 Axes，使其填满整个 Figure [left, bottom, width, height]
        ax = fig.add_axes([0, 0, 1, 1])

        # 关闭所有坐标轴、标签、刻度、边框
        ax.axis('off')

        # 绘制小波图 (contourf) —— 使用新 colormap
        ax.pcolormesh(time_axis, freqs_for_plot, power,
                      cmap=bgyr_cmap, shading='gouraud')  # gouraud=双线性插值，更平滑

        # 必须设置 xlim 和 ylim 来定义绘图范围，即使坐标轴关闭
        ax.set_xlim(0, TOTAL_DURATION)
        ax.set_ylim(MIN_FREQ, max_freq)

        # 9. 保存
        # 使用 pad_inches=0 确保没有额外的空白边距
        fig.savefig(output_file, dpi=DPI, pad_inches=0)

        print(f"  已生成: {output_file}")

    except FileNotFoundError:
        print(f"  错误: 找不到文件 '{input_file}'。")
    except Exception as e:
        print(f"  处理 {input_file} 时发生错误: {e}")
    finally:
        # 无论成功与否，都关闭 Figure 释放内存
        if fig is not None:
            plt.close(fig)

# --- 5. 主执行逻辑 ---
def main():
    print("开始批量处理小波图...")
    print(
        f"目标图像尺寸: {FIG_SIZE_PX}x{FIG_SIZE_PX} px (FigSize: {FIG_SIZE_INCH[0]:.2f}x{FIG_SIZE_INCH[1]:.2f} inches, DPI: {DPI})")

    # 确保输出目录存在
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f"\n检查/创建目录: {OUTPUT_DIR}")
    except OSError as e:
        print(f"错误: 无法创建目录 {OUTPUT_DIR}。错误: {e}")
        return

    # 查找所有 .txt 文件
    file_pattern = os.path.join(INPUT_DIR, '*.txt')
    # 排序确保处理顺序一致
    input_files = sorted(glob.glob(file_pattern))

    if not input_files:
        print(f"在 {INPUT_DIR} 中未找到 .txt 文件。")
        return

    print(f"开始处理 {INPUT_DIR} 中的 {len(input_files)} 个文件...")

    # 循环处理每个文件
    total_files_processed = 0
    for input_file in input_files:
        # 获取文件名（不含扩展名）
        base_name = os.path.basename(input_file)
        file_name_no_ext = os.path.splitext(base_name)[0]

        # 构建输出路径 ( .png )
        output_file = os.path.join(OUTPUT_DIR, f"{file_name_no_ext}.png")

        # 执行处理和绘图
        process_and_plot(input_file, output_file)
        total_files_processed += 1

    print(f"\n批量处理完成。总共处理了 {total_files_processed} 个文件。")

if __name__ == "__main__":
    main()