import numpy as np
import pywt
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import math
import os
import glob
import csv
import time
from datetime import datetime
from scipy.signal import butter, filtfilt  # <-- 新增：导入滤波器
import re  # <-- 新增：用于提取DT
from PIL import Image

# --- 0. 设置 Matplotlib ---
# 切换到非交互式后端，适用于批量保存文件
import matplotlib

matplotlib.use('Agg')

plt.rcParams['font.sans-serif'] = ['SimHei']  # (保留，虽然此脚本中不显示文字)
plt.rcParams['axes.unicode_minus'] = False  # (保留)
plt.ioff()  # 关闭交互式绘图模式

print("Matplotlib 后端设置为 'Agg'，关闭交互式模式。")

# --- 1. 定义常量（超参数集中定义） ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))


def resolve_project_path(*parts):
    return os.path.normpath(os.path.join(RAW_DATA_DIR, *parts))


def resolve_run_timestamp():
    timestamp = os.environ.get('SCALOGRAM_RUN_TIMESTAMP', '').strip()
    if timestamp:
        return timestamp
    return datetime.now().strftime('%Y%m%d-%H%M%S')


# 目录（支持通过环境变量覆盖）
RUN_TIMESTAMP = resolve_run_timestamp()
DEFAULT_INPUT_DIR = resolve_project_path('Origin-earthquake-file', '6000-uniform-scale-0.1-1.0')
OUTPUT_DIR_PREFIX = os.environ.get('SCALOGRAM_OUTPUT_DIR_PREFIX', '6000-1').strip() or '6000-1'
DEFAULT_OUTPUT_DIR = resolve_project_path('Scalogram', f'{OUTPUT_DIR_PREFIX}-{RUN_TIMESTAMP}')
INPUT_DIR = os.environ.get('SCALOGRAM_INPUT_DIR', DEFAULT_INPUT_DIR)  # 输入路径：包含所有TXT文件的目录
OUTPUT_DIR = os.environ.get('SCALOGRAM_OUTPUT_DIR', DEFAULT_OUTPUT_DIR)  # 输出路径：保存PNG图像的目录
RENAME_MAPPING_CSV = os.environ.get(
    'SCALOGRAM_RENAME_MAPPING_CSV',
    resolve_project_path('Origin-earthquake-file', '6000-uniform-scale-0.1-1.0-renamed-mapping.csv'),
)
DEFAULT_DT = float(os.environ.get('SCALOGRAM_DEFAULT_DT', '0.005'))
PEAK_BLACK_RADIUS = int(os.environ.get('SCALOGRAM_PEAK_BLACK_RADIUS', '1'))
FORCE_PEAK_BLACK = os.environ.get('SCALOGRAM_FORCE_PEAK_BLACK', '0').strip().lower() in ('1', 'true', 'yes', 'on')

# 信号处理参数
TOTAL_DURATION = 30  # 小波分析所需的总持续时间 (秒)，固定以标准化图像
MIN_FREQ = 0.1  # 最小频率 (Hz)，避免0Hz附近的问题
MAX_FREQ = 25.0  # 目标最大频率 (Hz)，实际将取 min(此值, fs/2)
NUM_FREQS = int(os.environ.get('SCALOGRAM_NUM_FREQS', '256'))  # 频率点数，默认匹配输出图像高度
WAVELET_NAME = 'cgau8'  # 小波名称

# 滤波器参数
FILTER_ENABLED = True  # 开关：是否启用低通滤波器
FILTER_ORDER = 5       # 滤波器阶数
FILTER_CUTOFF_FREQ = 24.0  # 目标截止频率 (Hz)，实际将取 min(此值, fs/2 - 0.1)

# 绘图参数
FIG_SIZE_PX = 256  # 目标像素尺寸
DPI = 256
FIG_SIZE_INCH = (FIG_SIZE_PX / DPI, FIG_SIZE_PX / DPI)  # (1.0, 1.0)
COLORMAP_NAME = os.environ.get('SCALOGRAM_COLORMAP', 'turbo')
GLOBAL_POWER_VMIN_ENV = os.environ.get('SCALOGRAM_GLOBAL_POWER_VMIN')
GLOBAL_POWER_VMAX_ENV = os.environ.get('SCALOGRAM_GLOBAL_POWER_VMAX')

# --- 2. 定义颜色映射（低值冷色 → 高值暖色）---
try:
    scalogram_cmap = plt.get_cmap(COLORMAP_NAME)
except ValueError:
    print(f"警告: Colormap '{COLORMAP_NAME}' 不存在，改用 'viridis'。")
    COLORMAP_NAME = 'viridis'
    scalogram_cmap = plt.get_cmap(COLORMAP_NAME)
print(f"Colormap '{COLORMAP_NAME}' 已启用（全局固定范围彩色图）。")

rename_mapping_cache = None


def load_rename_mapping(mapping_csv):
    global rename_mapping_cache
    if rename_mapping_cache is not None:
        return rename_mapping_cache

    mapping = {}
    if os.path.isfile(mapping_csv):
        with open(mapping_csv, 'r', encoding='utf-8-sig', newline='') as file:
            for row in csv.DictReader(file):
                new_name = row.get('new_file_name', '').strip()
                original_name = row.get('original_file_name', '').strip()
                if new_name and original_name:
                    mapping[new_name] = original_name

    rename_mapping_cache = mapping
    return rename_mapping_cache


def extract_dt_from_name(file_name):
    match = re.search(r'_DT_(\d+\.\d+)', file_name)
    if match:
        dt = float(match.group(1))
        return dt if dt > 0 else None
    return None


def resolve_dt_for_file(base_name):
    dt = extract_dt_from_name(base_name)
    if dt is not None:
        return dt

    mapping = load_rename_mapping(RENAME_MAPPING_CSV)
    original_name = mapping.get(base_name)
    if original_name:
        return extract_dt_from_name(original_name)

    return DEFAULT_DT if DEFAULT_DT > 0 else None


def force_peak_pixel_black(output_file, power):
    """
    将 CWT 能量最高点对应的输出像素强制设为纯黑，避免下采样/插值后峰值只接近黑色。
    """
    if power.size == 0:
        return

    peak_row, peak_col = np.unravel_index(np.nanargmax(power), power.shape)
    with Image.open(output_file) as img:
        img = img.convert('RGB')
        width, height = img.size

        x = round(peak_col * (width - 1) / max(power.shape[1] - 1, 1))
        y_from_bottom = round(peak_row * (height - 1) / max(power.shape[0] - 1, 1))
        y = (height - 1) - y_from_bottom

        radius = max(0, PEAK_BLACK_RADIUS)
        pixels = img.load()
        for yy in range(max(0, y - radius), min(height, y + radius + 1)):
            for xx in range(max(0, x - radius), min(width, x + radius + 1)):
                pixels[xx, yy] = (0, 0, 0)

        img.save(output_file)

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
def parse_optional_float_env(name, value):
    if value is None or value.strip() == '':
        return None
    try:
        return float(value)
    except ValueError:
        print(f"警告: 环境变量 {name}={value!r} 不是有效数字，将忽略。")
        return None


def get_env_power_range():
    vmin = parse_optional_float_env('SCALOGRAM_GLOBAL_POWER_VMIN', GLOBAL_POWER_VMIN_ENV)
    vmax = parse_optional_float_env('SCALOGRAM_GLOBAL_POWER_VMAX', GLOBAL_POWER_VMAX_ENV)

    if vmin is None and vmax is None:
        return None
    if vmin is None or vmax is None:
        print("警告: 如需手动指定全局范围，必须同时设置 SCALOGRAM_GLOBAL_POWER_VMIN 和 SCALOGRAM_GLOBAL_POWER_VMAX，将改为自动扫描。")
        return None
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        print(f"警告: 手动全局范围无效: vmin={vmin}, vmax={vmax}，将改为自动扫描。")
        return None

    return vmin, vmax


def build_scalogram_data(input_file):
    """
    加载单个文件，从文件名提取DT，执行 CWT，返回绘图所需数据。
    """
    # 1. 从文件名提取DT
    base_name = os.path.basename(input_file)
    DT = resolve_dt_for_file(base_name)
    if DT is None:
        print(f"  跳过: {input_file} (未找到_DT_值，且映射表中无法恢复)")
        return None
    if DT <= 0:
        print(f"  跳过: {input_file} (DT值无效: {DT})")
        return None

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
        return None

    # 5. 读取和处理数据
    original_data = np.loadtxt(input_file)
    num_points_loaded = len(original_data)

    if num_points_loaded <= 1:
        print(f"  跳过: {input_file} (数据行数 <= 1)")
        return None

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

    return {
        'time_axis': time_axis,
        'freqs_for_plot': freqs_for_plot,
        'max_freq': max_freq,
        'power': power,
    }


def compute_global_power_range(input_files):
    env_power_range = get_env_power_range()
    if env_power_range is not None:
        print(f"\n使用手动指定的全局能量范围: vmin={env_power_range[0]:.6g}, vmax={env_power_range[1]:.6g}")
        return env_power_range

    print("\n正在扫描全部文件以计算全局能量范围...")
    global_min = np.inf
    global_max = -np.inf
    valid_files = 0
    total_files = len(input_files)
    scan_start = time.perf_counter()

    for index, input_file in enumerate(input_files, start=1):
        try:
            scalogram_data = build_scalogram_data(input_file)
            if scalogram_data is None:
                continue

            power = scalogram_data['power']
            file_min = float(np.nanmin(power))
            file_max = float(np.nanmax(power))
            if not np.isfinite(file_min) or not np.isfinite(file_max):
                print(f"  跳过: {input_file} (能量范围包含非有限值)")
                continue

            global_min = min(global_min, file_min)
            global_max = max(global_max, file_max)
            valid_files += 1
            if index == 1 or index == total_files or index % 10 == 0:
                elapsed = time.perf_counter() - scan_start
                print(
                    f"  扫描进度: {index}/{total_files}, 当前全局范围 "
                    f"[{global_min:.6g}, {global_max:.6g}], 已用 {elapsed:.1f}s",
                    flush=True,
                )
        except FileNotFoundError:
            print(f"  错误: 找不到文件 '{input_file}'。")
        except Exception as e:
            print(f"  计算全局范围时处理 {input_file} 发生错误: {e}")

    if valid_files == 0:
        print("错误: 没有可用于计算全局能量范围的有效文件。")
        return None

    if global_max > global_min:
        print(f"全局能量范围: vmin={global_min:.6g}, vmax={global_max:.6g} (有效文件: {valid_files})")
        return global_min, global_max

    print(f"警告: 全局能量范围退化为单值 {global_min:.6g}，将使用 0.0 到 1.0。")
    return 0.0, 1.0


def process_and_plot(input_file, output_file, power_norm):
    """
    加载单个文件，从文件名提取DT，执行 CWT，并保存为指定像素尺寸的裸图。
    """
    fig = None  # 初始化 fig 变量
    try:
        scalogram_data = build_scalogram_data(input_file)
        if scalogram_data is None:
            return False

        time_axis = scalogram_data['time_axis']
        freqs_for_plot = scalogram_data['freqs_for_plot']
        max_freq = scalogram_data['max_freq']
        power = scalogram_data['power']

        # 8. 绘图 (核心修改：裸图)
        # 创建 Figure，精确控制尺寸和DPI，关闭边框
        fig = plt.figure(figsize=FIG_SIZE_INCH, dpi=DPI, frameon=False, facecolor='white')

        # 添加 Axes，使其填满整个 Figure [left, bottom, width, height]
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor('white')

        # 关闭所有坐标轴、标签、刻度、边框
        ax.axis('off')

        # 绘制小波图：全部文件共用同一个全局能量范围。
        ax.pcolormesh(time_axis, freqs_for_plot, power,
                      cmap=scalogram_cmap, norm=power_norm,
                      shading='nearest', antialiased=False)

        # 必须设置 xlim 和 ylim 来定义绘图范围，即使坐标轴关闭
        ax.set_xlim(0, TOTAL_DURATION)
        ax.set_ylim(MIN_FREQ, max_freq)

        # 9. 保存
        # 使用 pad_inches=0 确保没有额外的空白边距
        fig.savefig(output_file, dpi=DPI, pad_inches=0, facecolor='white')
        if FORCE_PEAK_BLACK:
            force_peak_pixel_black(output_file, power)

        print(f"  已生成: {output_file}")
        return True

    except FileNotFoundError:
        print(f"  错误: 找不到文件 '{input_file}'。")
    except Exception as e:
        print(f"  处理 {input_file} 时发生错误: {e}")
    finally:
        # 无论成功与否，都关闭 Figure 释放内存
        if fig is not None:
            plt.close(fig)
    return False

# --- 5. 主执行逻辑 ---
def main():
    print("开始批量处理小波图...")
    print(
        f"目标图像尺寸: {FIG_SIZE_PX}x{FIG_SIZE_PX} px (FigSize: {FIG_SIZE_INCH[0]:.2f}x{FIG_SIZE_INCH[1]:.2f} inches, DPI: {DPI})")
    print(f"本次运行时间戳: {RUN_TIMESTAMP}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"频率点数: {NUM_FREQS}")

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

    global_power_range = compute_global_power_range(input_files)
    if global_power_range is None:
        return

    global_power_norm = Normalize(
        vmin=global_power_range[0],
        vmax=global_power_range[1],
        clip=True,
    )
    print("开始使用全局固定范围生成彩色小波图...")

    # 循环处理每个文件
    total_files_processed = 0
    for input_file in input_files:
        # 获取文件名（不含扩展名）
        base_name = os.path.basename(input_file)
        file_name_no_ext = os.path.splitext(base_name)[0]

        # 构建输出路径 ( .png )
        output_file = os.path.join(OUTPUT_DIR, f"{file_name_no_ext}.png")

        # 执行处理和绘图
        if process_and_plot(input_file, output_file, global_power_norm):
            total_files_processed += 1

    print(f"\n批量处理完成。总共生成了 {total_files_processed} 个文件。")

if __name__ == "__main__":
    main()
