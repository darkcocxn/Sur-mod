from __future__ import annotations

import argparse
import csv
import html
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median, pstdev


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = SCRIPT_DIR / "6000-uniform-scale-0.1-1.0"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / f"{DEFAULT_INPUT_DIR.name}-analysis"
DEFAULT_BINS = 10
MARKDOWN_REPORT_NAME = "上海地区地震波级别判断.md"

SHANGHAI_BASIC_INTENSITY = "VII度"
SHANGHAI_BASIC_PGA_G = 0.10
SHANGHAI_BASIC_TG_S = 0.40
SHANGHAI_FREQUENT_PGA_G = SHANGHAI_BASIC_PGA_G / 3
SHANGHAI_RARE_MIN_PGA_G = SHANGHAI_BASIC_PGA_G * 1.6
SHANGHAI_RARE_MAX_PGA_G = SHANGHAI_BASIC_PGA_G * 2.3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="分析地震波文件的行数和 PGA 分布，并输出统计表。"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"地震波目录，默认: {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"分析结果输出目录，默认: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_BINS,
        help=f"PGA 直方图分箱数量，默认: {DEFAULT_BINS}",
    )
    return parser.parse_args()


def load_wave_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    files = sorted(path for path in input_dir.glob("*.txt") if path.is_file())
    if not files:
        raise FileNotFoundError(f"输入目录下未找到任何 txt 文件: {input_dir}")
    return files


def read_wave_file(path: Path) -> tuple[int, float]:
    line_count = 0
    pga_g = 0.0

    with path.open("r", encoding="utf-8", errors="ignore") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue

            value = float(line)
            abs_value = abs(value)
            if abs_value > pga_g:
                pga_g = abs_value
            line_count += 1

    if line_count == 0:
        raise ValueError(f"文件为空，无法分析: {path}")

    return line_count, pga_g


def collect_wave_stats(files: list[Path]) -> list[dict]:
    records: list[dict] = []
    for path in files:
        line_count, pga_g = read_wave_file(path)
        records.append(
            {
                "file_name": path.name,
                "file_path": str(path),
                "line_count": line_count,
                "pga_g": pga_g,
            }
        )

    return sorted(records, key=lambda item: (item["line_count"], item["pga_g"], item["file_name"]))


def quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("空数据无法计算分位数")
    if len(sorted_values) == 1:
        return sorted_values[0]

    position = (len(sorted_values) - 1) * q
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))

    if lower_index == upper_index:
        return sorted_values[lower_index]

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]
    weight = position - lower_index
    return lower_value + (upper_value - lower_value) * weight


def build_line_count_distribution(records: list[dict]) -> list[dict]:
    total = len(records)
    distribution = []
    for line_count, file_count in sorted(Counter(item["line_count"] for item in records).items()):
        distribution.append(
            {
                "line_count": line_count,
                "file_count": file_count,
                "ratio": file_count / total,
            }
        )
    return distribution


def build_pga_histogram(records: list[dict], bins: int) -> list[dict]:
    pga_values = [item["pga_g"] for item in records]
    total = len(pga_values)

    if total == 1:
        only_value = pga_values[0]
        return [
            {
                "bin_index": 1,
                "left_g": only_value,
                "right_g": only_value,
                "count": 1,
                "ratio": 1.0,
            }
        ]

    min_value = min(pga_values)
    max_value = max(pga_values)

    if math.isclose(min_value, max_value):
        return [
            {
                "bin_index": 1,
                "left_g": min_value,
                "right_g": max_value,
                "count": total,
                "ratio": 1.0,
            }
        ]

    width = (max_value - min_value) / bins
    counts = [0] * bins

    for value in pga_values:
        if math.isclose(value, max_value):
            index = bins - 1
        else:
            index = int((value - min_value) / width)
            index = max(0, min(index, bins - 1))
        counts[index] += 1

    histogram = []
    for index, count in enumerate(counts):
        left = min_value + index * width
        right = min_value + (index + 1) * width
        histogram.append(
            {
                "bin_index": index + 1,
                "left_g": left,
                "right_g": right,
                "count": count,
                "ratio": count / total,
            }
        )
    return histogram


def build_summary(records: list[dict]) -> dict:
    line_counts = [item["line_count"] for item in records]
    pga_values = sorted(item["pga_g"] for item in records)

    return {
        "file_count": len(records),
        "unique_line_count_count": len(set(line_counts)),
        "min_line_count": min(line_counts),
        "max_line_count": max(line_counts),
        "mean_line_count": mean(line_counts),
        "median_line_count": median(line_counts),
        "std_line_count": pstdev(line_counts),
        "pga_min_g": pga_values[0],
        "pga_q25_g": quantile(pga_values, 0.25),
        "pga_median_g": median(pga_values),
        "pga_mean_g": mean(pga_values),
        "pga_q75_g": quantile(pga_values, 0.75),
        "pga_max_g": pga_values[-1],
        "pga_std_g": pstdev(pga_values),
    }


def classify_intensity_by_pga(pga_g: float) -> str:
    if pga_g < 0.04:
        return "<VI度"
    if pga_g < 0.09:
        return "VI度"
    if pga_g < 0.19:
        return "VII度"
    if pga_g < 0.38:
        return "VIII度"
    if pga_g < 0.75:
        return "IX度"
    return ">=X度"


def classify_shanghai_relative_level(pga_g: float) -> str:
    if pga_g < SHANGHAI_FREQUENT_PGA_G:
        return "低于上海多遇地震参考"
    if pga_g < SHANGHAI_BASIC_PGA_G:
        return "低于上海设防地震PGA"
    if pga_g < SHANGHAI_RARE_MIN_PGA_G:
        return "高于上海设防地震, 低于上海罕遇下限"
    if pga_g <= SHANGHAI_RARE_MAX_PGA_G:
        return "落入上海罕遇地震PGA参考区间"
    return "高于上海罕遇地震PGA参考上限"


def annotate_records(records: list[dict]) -> None:
    for record in records:
        pga_g = record["pga_g"]
        record["intensity_level"] = classify_intensity_by_pga(pga_g)
        record["shanghai_relative_level"] = classify_shanghai_relative_level(pga_g)


def build_category_distribution(records: list[dict], key: str) -> list[dict]:
    total = len(records)
    distribution = []
    for level, file_count in Counter(item[key] for item in records).most_common():
        distribution.append(
            {
                "level": level,
                "file_count": file_count,
                "ratio": file_count / total,
            }
        )
    return distribution


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    records: list[dict],
    line_count_distribution: list[dict],
    pga_histogram: list[dict],
    summary: dict,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        output_dir / "per_file_stats.csv",
        records,
        ["file_name", "file_path", "line_count", "pga_g", "intensity_level", "shanghai_relative_level"],
    )
    write_csv(
        output_dir / "line_count_distribution.csv",
        line_count_distribution,
        ["line_count", "file_count", "ratio"],
    )
    write_csv(
        output_dir / "pga_histogram_bins.csv",
        pga_histogram,
        ["bin_index", "left_g", "right_g", "count", "ratio"],
    )
    write_csv(output_dir / "summary.csv", [summary], list(summary.keys()))


def write_markdown_report(records: list[dict], summary: dict, input_dir: Path, output_dir: Path) -> None:
    report_path = output_dir / MARKDOWN_REPORT_NAME
    intensity_distribution = build_category_distribution(records, "intensity_level")
    shanghai_distribution = build_category_distribution(records, "shanghai_relative_level")

    lines = [
        "# 上海地区地震波级别判断",
        "",
        f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 判定对象: `{input_dir.name}` 目录下的 `{summary['file_count']}` 条地震波",
        "",
        "## 判定前提",
        "",
        "- 本报告按上海市一般建设工程、城镇 II 类场地的常用口径粗判。",
        f"- 上海地区基本抗震设防: `{SHANGHAI_BASIC_INTENSITY}`，基本地震动峰值加速度 `{format_number(SHANGHAI_BASIC_PGA_G, 2)}g`，反应谱特征周期 `{format_number(SHANGHAI_BASIC_TG_S, 2)}s`。",
        f"- 多遇地震动峰值加速度参考下限按 `1/3 x {format_number(SHANGHAI_BASIC_PGA_G, 2)}g = {format_number(SHANGHAI_FREQUENT_PGA_G, 3)}g`。",
        f"- 罕遇地震动峰值加速度参考区间按 `1.6~2.3 x {format_number(SHANGHAI_BASIC_PGA_G, 2)}g = {format_number(SHANGHAI_RARE_MIN_PGA_G, 2)}~{format_number(SHANGHAI_RARE_MAX_PGA_G, 2)}g`。",
        "- 国家烈度分档按 II 类场地 PGA 粗分: `<0.04g` 为 `<VI度`，`0.04~0.09g` 为 `VI度`，`0.09~0.19g` 为 `VII度`，`0.19~0.38g` 为 `VIII度`。",
        "- 这里只按 `PGA` 粗判，不等同于完整的结构时程选波结论；未考虑反应谱匹配、持时、频谱特性、场地调整和方向性。",
        "",
        "## 本批地震波总体结论",
        "",
        f"- PGA 范围: `{format_number(summary['pga_min_g'])}g ~ {format_number(summary['pga_max_g'])}g`",
        f"- 中位数 PGA: `{format_number(summary['pga_median_g'])}g`",
        f"- 平均 PGA: `{format_number(summary['pga_mean_g'])}g`",
        "",
        "### 按国标烈度粗分",
        "",
        "| 烈度级别 | 条数 | 占比 |",
        "| --- | ---: | ---: |",
    ]

    for item in intensity_distribution:
        lines.append(f"| {item['level']} | {item['file_count']} | {item['ratio']:.2%} |")

    lines.extend(
        [
            "",
            "### 按上海地区相对级别粗分",
            "",
            "| 上海相对级别 | 条数 | 占比 |",
            "| --- | ---: | ---: |",
        ]
    )

    for item in shanghai_distribution:
        lines.append(f"| {item['level']} | {item['file_count']} | {item['ratio']:.2%} |")

    lines.extend(
        [
            "",
            "## 各条地震波判断结果",
            "",
            "| 序号 | 文件名 | PGA (g) | 国标烈度粗分 | 上海地区相对级别 |",
            "| ---: | --- | ---: | --- | --- |",
        ]
    )

    for index, record in enumerate(records, start=1):
        lines.append(
            f"| {index} | {record['file_name']} | {record['pga_g']:.6f} | "
            f"{record['intensity_level']} | {record['shanghai_relative_level']} |"
        )

    lines.extend(
        [
            "",
            "## 读表说明",
            "",
            "- `国标烈度粗分` 是按 GB18306-2015 附录 G 的 II 类场地 PGA 对照做的快速分档。",
            "- `上海地区相对级别` 是把每条波的 PGA 与上海 `7度 / 0.10g` 的设防基准比较后给出的工程化提示。",
            "- `落入上海罕遇地震PGA参考区间` 只表示从 PGA 数值上看，已经进入上海罕遇地震常用参考带；是否真能作为罕遇分析输入，还应继续看反应谱与持时。",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def format_number(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def svg_text(
    x: float,
    y: float,
    text: str,
    font_size: int = 12,
    anchor: str = "middle",
    weight: str = "normal",
    fill: str = "#1f2937",
) -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{font_size}" '
        f'font-family="Arial, Microsoft YaHei, sans-serif" text-anchor="{anchor}" '
        f'font-weight="{weight}" fill="{fill}">{html.escape(text)}</text>'
    )


def linear_map(
    value: float,
    data_min: float,
    data_max: float,
    screen_min: float,
    screen_max: float,
) -> float:
    if math.isclose(data_min, data_max):
        return (screen_min + screen_max) / 2

    ratio = (value - data_min) / (data_max - data_min)
    return screen_min + ratio * (screen_max - screen_min)


def build_ticks(min_value: float, max_value: float, count: int) -> list[float]:
    if count <= 1 or math.isclose(min_value, max_value):
        return [min_value]
    step = (max_value - min_value) / (count - 1)
    return [min_value + index * step for index in range(count)]


def write_vector_figures(
    line_count_distribution: list[dict],
    pga_histogram: list[dict],
    summary: dict,
    output_dir: Path,
) -> None:
    write_distribution_summary_svg(line_count_distribution, pga_histogram, output_dir / "distribution_summary.svg")
    write_pga_boxplot_svg(summary, output_dir / "pga_boxplot.svg")


def write_distribution_summary_svg(
    line_count_distribution: list[dict],
    pga_histogram: list[dict],
    output_path: Path,
) -> None:
    width = 1200
    height = 560
    panel_top = 70
    panel_height = 420
    panel_width = 500
    left_panel_x = 70
    right_panel_x = 630
    chart_bottom = panel_top + panel_height
    chart_left_padding = 55
    chart_right_padding = 20
    chart_top_padding = 20
    chart_bottom_padding = 55

    elements = [
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white" />',
        svg_text(width / 2, 34, "Earthquake Wave Distribution Summary", font_size=20, weight="bold"),
    ]

    for panel_x, title in (
        (left_panel_x, "Line Count Distribution"),
        (right_panel_x, "PGA Histogram"),
    ):
        elements.append(
            f'<rect x="{panel_x}" y="{panel_top}" width="{panel_width}" height="{panel_height}" '
            f'fill="white" stroke="#d1d5db" stroke-width="1.2" rx="6" />'
        )
        elements.append(svg_text(panel_x + panel_width / 2, panel_top + 26, title, font_size=16, weight="bold"))

    # Left chart: line count distribution
    chart_x0 = left_panel_x + chart_left_padding
    chart_x1 = left_panel_x + panel_width - chart_right_padding
    chart_y0 = panel_top + chart_top_padding
    chart_y1 = chart_bottom - chart_bottom_padding
    max_count = max(item["file_count"] for item in line_count_distribution)
    y_max = max_count if max_count > 0 else 1

    elements.append(f'<line x1="{chart_x0}" y1="{chart_y1}" x2="{chart_x1}" y2="{chart_y1}" stroke="#111827" stroke-width="1.2" />')
    elements.append(f'<line x1="{chart_x0}" y1="{chart_y0}" x2="{chart_x0}" y2="{chart_y1}" stroke="#111827" stroke-width="1.2" />')

    for tick in build_ticks(0, y_max, 5):
        y = linear_map(tick, 0, y_max, chart_y1, chart_y0)
        elements.append(f'<line x1="{chart_x0}" y1="{y:.2f}" x2="{chart_x1}" y2="{y:.2f}" stroke="#e5e7eb" stroke-width="1" />')
        elements.append(svg_text(chart_x0 - 10, y + 4, f"{tick:.0f}", font_size=11, anchor="end"))

    bar_count = len(line_count_distribution)
    slot_width = (chart_x1 - chart_x0) / max(bar_count, 1)
    bar_width = min(90, slot_width * 0.6)
    for index, item in enumerate(line_count_distribution):
        center_x = chart_x0 + (index + 0.5) * slot_width
        bar_height = 0 if y_max == 0 else (item["file_count"] / y_max) * (chart_y1 - chart_y0)
        bar_x = center_x - bar_width / 2
        bar_y = chart_y1 - bar_height
        elements.append(
            f'<rect x="{bar_x:.2f}" y="{bar_y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" '
            f'fill="#4C78A8" stroke="#1f2937" stroke-width="1" />'
        )
        elements.append(svg_text(center_x, chart_y1 + 22, str(item["line_count"]), font_size=11))
        elements.append(svg_text(center_x, bar_y - 8, str(item["file_count"]), font_size=11))

    elements.append(svg_text((chart_x0 + chart_x1) / 2, chart_bottom - 12, "Line Count", font_size=12))
    elements.append(svg_text(chart_x0 - 40, (chart_y0 + chart_y1) / 2, "File Count", font_size=12, anchor="middle"))

    # Right chart: PGA histogram
    hist_x0 = right_panel_x + chart_left_padding
    hist_x1 = right_panel_x + panel_width - chart_right_padding
    hist_y0 = chart_y0
    hist_y1 = chart_y1
    hist_max_count = max(item["count"] for item in pga_histogram)
    hist_y_max = hist_max_count if hist_max_count > 0 else 1
    hist_min_x = pga_histogram[0]["left_g"]
    hist_max_x = pga_histogram[-1]["right_g"]

    elements.append(f'<line x1="{hist_x0}" y1="{hist_y1}" x2="{hist_x1}" y2="{hist_y1}" stroke="#111827" stroke-width="1.2" />')
    elements.append(f'<line x1="{hist_x0}" y1="{hist_y0}" x2="{hist_x0}" y2="{hist_y1}" stroke="#111827" stroke-width="1.2" />')

    for tick in build_ticks(0, hist_y_max, 5):
        y = linear_map(tick, 0, hist_y_max, hist_y1, hist_y0)
        elements.append(f'<line x1="{hist_x0}" y1="{y:.2f}" x2="{hist_x1}" y2="{y:.2f}" stroke="#e5e7eb" stroke-width="1" />')
        elements.append(svg_text(hist_x0 - 10, y + 4, f"{tick:.0f}", font_size=11, anchor="end"))

    for item in pga_histogram:
        bar_x0 = linear_map(item["left_g"], hist_min_x, hist_max_x, hist_x0, hist_x1)
        bar_x1 = linear_map(item["right_g"], hist_min_x, hist_max_x, hist_x0, hist_x1)
        bar_height = 0 if hist_y_max == 0 else (item["count"] / hist_y_max) * (hist_y1 - hist_y0)
        bar_y = hist_y1 - bar_height
        width_value = max(bar_x1 - bar_x0 - 1.5, 1.0)
        elements.append(
            f'<rect x="{bar_x0 + 0.75:.2f}" y="{bar_y:.2f}" width="{width_value:.2f}" height="{bar_height:.2f}" '
            f'fill="#F58518" stroke="#1f2937" stroke-width="1" />'
        )

    for tick in build_ticks(hist_min_x, hist_max_x, 5):
        x = linear_map(tick, hist_min_x, hist_max_x, hist_x0, hist_x1)
        elements.append(f'<line x1="{x:.2f}" y1="{hist_y1}" x2="{x:.2f}" y2="{hist_y1 + 6}" stroke="#111827" stroke-width="1" />')
        elements.append(svg_text(x, hist_y1 + 22, format_number(tick, 3), font_size=11))

    elements.append(svg_text((hist_x0 + hist_x1) / 2, chart_bottom - 12, "PGA (g)", font_size=12))
    elements.append(svg_text(hist_x0 - 40, (hist_y0 + hist_y1) / 2, "File Count", font_size=12, anchor="middle"))

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n' + "\n".join(elements) + "\n</svg>\n"
    )
    output_path.write_text(svg, encoding="utf-8")


def write_pga_boxplot_svg(summary: dict, output_path: Path) -> None:
    width = 960
    height = 300
    left = 90
    right = 900
    center_y = 150
    box_height = 52
    axis_y = 235

    pga_min = summary["pga_min_g"]
    pga_q25 = summary["pga_q25_g"]
    pga_median = summary["pga_median_g"]
    pga_q75 = summary["pga_q75_g"]
    pga_max = summary["pga_max_g"]

    data_range = pga_max - pga_min
    padding = data_range * 0.05 if data_range > 0 else 0.01
    axis_min = pga_min - padding
    axis_max = pga_max + padding

    x_min = linear_map(pga_min, axis_min, axis_max, left, right)
    x_q25 = linear_map(pga_q25, axis_min, axis_max, left, right)
    x_median = linear_map(pga_median, axis_min, axis_max, left, right)
    x_q75 = linear_map(pga_q75, axis_min, axis_max, left, right)
    x_max = linear_map(pga_max, axis_min, axis_max, left, right)

    elements = [
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white" />',
        svg_text(width / 2, 34, "PGA Boxplot", font_size=20, weight="bold"),
        f'<rect x="{left - 30}" y="60" width="{right - left + 60}" height="170" fill="white" stroke="#d1d5db" stroke-width="1.2" rx="6" />',
        f'<line x1="{left}" y1="{center_y}" x2="{right}" y2="{center_y}" stroke="#9ca3af" stroke-width="2" />',
        f'<line x1="{x_min:.2f}" y1="{center_y - 24}" x2="{x_min:.2f}" y2="{center_y + 24}" stroke="#111827" stroke-width="2" />',
        f'<line x1="{x_max:.2f}" y1="{center_y - 24}" x2="{x_max:.2f}" y2="{center_y + 24}" stroke="#111827" stroke-width="2" />',
        f'<line x1="{x_min:.2f}" y1="{center_y}" x2="{x_q25:.2f}" y2="{center_y}" stroke="#111827" stroke-width="2.2" />',
        f'<line x1="{x_q75:.2f}" y1="{center_y}" x2="{x_max:.2f}" y2="{center_y}" stroke="#111827" stroke-width="2.2" />',
        f'<rect x="{x_q25:.2f}" y="{center_y - box_height / 2:.2f}" width="{max(x_q75 - x_q25, 1):.2f}" '
        f'height="{box_height:.2f}" fill="#72B7B2" stroke="#111827" stroke-width="1.4" />',
        f'<line x1="{x_median:.2f}" y1="{center_y - box_height / 2:.2f}" x2="{x_median:.2f}" y2="{center_y + box_height / 2:.2f}" stroke="#111827" stroke-width="2.2" />',
        f'<line x1="{left}" y1="{axis_y}" x2="{right}" y2="{axis_y}" stroke="#111827" stroke-width="1.2" />',
    ]

    for tick in build_ticks(axis_min, axis_max, 6):
        x = linear_map(tick, axis_min, axis_max, left, right)
        elements.append(f'<line x1="{x:.2f}" y1="{axis_y}" x2="{x:.2f}" y2="{axis_y + 6}" stroke="#111827" stroke-width="1" />')
        elements.append(svg_text(x, axis_y + 22, format_number(tick, 3), font_size=11))

    stat_labels = [
        ("Min", x_min, pga_min, center_y - 42),
        ("Q1", x_q25, pga_q25, center_y - 56),
        ("Median", x_median, pga_median, center_y + 54),
        ("Q3", x_q75, pga_q75, center_y - 56),
        ("Max", x_max, pga_max, center_y - 42),
    ]
    for label, x_value, raw_value, y_value in stat_labels:
        elements.append(svg_text(x_value, y_value, f"{label}: {format_number(raw_value, 4)}", font_size=11))

    elements.append(svg_text((left + right) / 2, axis_y + 48, "PGA (g)", font_size=12))

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n' + "\n".join(elements) + "\n</svg>\n"
    )
    output_path.write_text(svg, encoding="utf-8")


def plot_figures(
    records: list[dict],
    line_count_distribution: list[dict],
    output_dir: Path,
    bins: int,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("未检测到 matplotlib，跳过 PNG 图片输出。")
        return

    pga_values = [item["pga_g"] for item in records]
    line_counts = [str(item["line_count"]) for item in line_count_distribution]
    line_count_files = [item["file_count"] for item in line_count_distribution]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(line_counts, line_count_files, color="#4C78A8", edgecolor="black", linewidth=0.8)
    axes[0].set_title("Line Count Distribution")
    axes[0].set_xlabel("Line Count")
    axes[0].set_ylabel("File Count")

    axes[1].hist(pga_values, bins=bins, color="#F58518", edgecolor="black", linewidth=0.8)
    axes[1].set_title("PGA Distribution")
    axes[1].set_xlabel("PGA (g)")
    axes[1].set_ylabel("File Count")

    fig.tight_layout()
    fig.savefig(output_dir / "distribution_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(pga_values, vert=False)
    ax.set_title("PGA Boxplot")
    ax.set_xlabel("PGA (g)")
    fig.tight_layout()
    fig.savefig(output_dir / "pga_boxplot.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def format_table(rows: list[dict], columns: list[str], float_digits: int = 6) -> str:
    if not rows:
        return "(empty)"

    formatted_rows = []
    for row in rows:
        formatted_row = {}
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                formatted_row[column] = f"{value:.{float_digits}f}"
            else:
                formatted_row[column] = str(value)
        formatted_rows.append(formatted_row)

    widths = {
        column: max(len(column), max(len(row[column]) for row in formatted_rows))
        for column in columns
    }

    header = " ".join(column.ljust(widths[column]) for column in columns)
    divider = " ".join("-" * widths[column] for column in columns)
    body = [
        " ".join(row[column].ljust(widths[column]) for column in columns)
        for row in formatted_rows
    ]
    return "\n".join([header, divider, *body])


def print_summary(
    records: list[dict],
    line_count_distribution: list[dict],
    pga_histogram: list[dict],
    summary: dict,
    input_dir: Path,
    output_dir: Path,
) -> None:
    print("=" * 72)
    print("地震波文件行数与 PGA 分布分析")
    print("=" * 72)
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"文件总数: {summary['file_count']}")
    print()

    print("行数统计:")
    print(f"- 最小行数: {summary['min_line_count']}")
    print(f"- 最大行数: {summary['max_line_count']}")
    print(f"- 平均行数: {summary['mean_line_count']:.2f}")
    print(f"- 中位数行数: {summary['median_line_count']:.2f}")
    print(f"- 行数标准差: {summary['std_line_count']:.6f}")
    print(f"- 不同行数个数: {summary['unique_line_count_count']}")
    print()

    print("行数分布表:")
    print(format_table(line_count_distribution, ["line_count", "file_count", "ratio"]))
    print()

    print("PGA 统计:")
    print(f"- 最小 PGA: {summary['pga_min_g']:.6f} g")
    print(f"- 25% 分位: {summary['pga_q25_g']:.6f} g")
    print(f"- 中位数: {summary['pga_median_g']:.6f} g")
    print(f"- 平均值: {summary['pga_mean_g']:.6f} g")
    print(f"- 75% 分位: {summary['pga_q75_g']:.6f} g")
    print(f"- 最大 PGA: {summary['pga_max_g']:.6f} g")
    print(f"- 标准差: {summary['pga_std_g']:.6f} g")
    print()

    print("PGA 分箱统计:")
    print(format_table(pga_histogram, ["bin_index", "left_g", "right_g", "count", "ratio"]))
    print()

    top_pga = sorted(records, key=lambda item: item["pga_g"], reverse=True)[:10]
    top_rows = [
        {
            "file_name": item["file_name"],
            "line_count": item["line_count"],
            "pga_g": item["pga_g"],
        }
        for item in top_pga
    ]
    print("PGA 最大的前 10 条波:")
    print(format_table(top_rows, ["file_name", "line_count", "pga_g"]))


def main() -> None:
    args = parse_args()
    if args.bins <= 0:
        raise ValueError("--bins 必须是正整数")

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    files = load_wave_files(input_dir)
    records = collect_wave_stats(files)
    annotate_records(records)
    line_count_distribution = build_line_count_distribution(records)
    pga_histogram = build_pga_histogram(records, bins=args.bins)
    summary = build_summary(records)

    write_outputs(records, line_count_distribution, pga_histogram, summary, output_dir)
    write_markdown_report(records, summary, input_dir, output_dir)
    write_vector_figures(line_count_distribution, pga_histogram, summary, output_dir)
    plot_figures(records, line_count_distribution, output_dir, bins=args.bins)
    print_summary(records, line_count_distribution, pga_histogram, summary, input_dir, output_dir)


if __name__ == "__main__":
    main()
