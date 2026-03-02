# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

matplotlib.use("Agg")
matplotlib.rcParams["axes.unicode_minus"] = False


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_SUMMARY_PATH = THIS_DIR / "最大自振周期情形-全波全布局Steel02峰值扫描_summary.json"
DEFAULT_OUTPUT_STEM = THIS_DIR / "最大自振周期情形Steel02峰值结果柱状图"


def build_chinese_font_properties() -> font_manager.FontProperties | None:
    font_candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\Deng.ttf"),
        Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
    ]

    for font_path in font_candidates:
        if not font_path.exists():
            continue
        font_manager.fontManager.addfont(str(font_path))
        font_prop = font_manager.FontProperties(fname=str(font_path))
        font_name = font_prop.get_name()
        matplotlib.rcParams["font.family"] = [font_name]
        matplotlib.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
        return font_prop

    matplotlib.rcParams["font.family"] = ["DejaVu Sans"]
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return None


CHINESE_FONT_PROP = build_chinese_font_properties()

import matplotlib.pyplot as plt
import numpy as np


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.dpi": 140,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="根据最大自振周期扫描结果绘制 Steel02 峰值结果矢量柱状图。")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="输入 summary.json 路径。",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=DEFAULT_OUTPUT_STEM,
        help="输出文件名前缀，不含扩展名。",
    )
    return parser.parse_args()


def load_summary(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"结果文件不存在: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def parse_layout(layout_text: str, expected_length: int) -> list[int]:
    bits = [int(bit) for bit in re.findall(r"[01]", str(layout_text))]
    if len(bits) != expected_length:
        raise ValueError(f"阻尼器布局长度异常: expected={expected_length}, actual={len(bits)}, layout={layout_text}")
    return bits


def build_info_text(summary: dict, layout_bits: list[int]) -> str:
    selected = summary["selected_structure"]
    peak_case = summary["global_max_steel02_force_case"]
    scan_stats = summary["scan_stats"]
    wave_name = Path(str(peak_case["txt_path"])).name
    layout_code = "".join(str(bit) for bit in layout_bits)
    return "\n".join(
        [
            f"结构: {int(selected['num_floors'])}层, m={float(selected['floor_mass']):.0f} t, h={float(selected['floor_height']):.1f} m",
            f"k={float(selected['k_base_1_4']):,.0f} kN/m, T1={float(selected['period_1_sec']):.4f} s",
            f"峰值内力: {float(peak_case['peak_damper_force']):,.2f} kN",
            f"出现楼层: {int(peak_case['peak_steel02_force_story_id'])}, 时刻: {float(peak_case['peak_steel02_force_time_sec']):.2f} s",
            f"地震波: {wave_name}",
            f"阻尼器布局: {layout_code}",
            f"扫描任务: {int(summary['task_count']):,}, 吞吐: {float(scan_stats['task_per_sec']):.2f} task/s",
        ]
    )


def plot_summary_bar_chart(summary: dict, output_stem: Path) -> tuple[Path, Path]:
    selected = summary["selected_structure"]
    peak_case = summary["global_max_steel02_force_case"]

    num_floors = int(selected["num_floors"])
    peak_story = int(peak_case["peak_steel02_force_story_id"])
    peak_force = float(peak_case["peak_damper_force"])
    period_1_sec = float(selected["period_1_sec"])
    period_limit_sec = float(selected["period_limit_sec"])
    layout_bits = parse_layout(str(peak_case["damper_layout"]), num_floors)

    story_ids = np.arange(1, num_floors + 1)
    installed_flags = np.asarray(layout_bits, dtype=float)
    story_slot = np.ones(num_floors, dtype=float)

    fig, ax = plt.subplots(figsize=(10.8, 6.2), constrained_layout=True)

    ax.bar(
        story_ids,
        story_slot,
        width=0.76,
        color="#E5E7EB",
        edgecolor="#CBD5E1",
        linewidth=1.0,
        zorder=1,
    )

    bar_colors = []
    for story_id, flag in zip(story_ids, layout_bits):
        if flag == 0:
            bar_colors.append((0.0, 0.0, 0.0, 0.0))
        elif int(story_id) == peak_story:
            bar_colors.append("#DC2626")
        else:
            bar_colors.append("#2563EB")

    ax.bar(
        story_ids,
        installed_flags,
        width=0.52,
        color=bar_colors,
        edgecolor="none",
        zorder=3,
    )

    if 1 <= peak_story <= num_floors:
        ax.scatter(
            [peak_story],
            [1.08],
            marker="v",
            s=88,
            color="#DC2626",
            zorder=5,
        )
        ax.text(
            peak_story,
            1.13,
            f"{peak_force:,.1f} kN",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#991B1B",
        )

    for story_id, flag in zip(story_ids, layout_bits):
        if flag == 1:
            ax.text(story_id, 0.5, "装", ha="center", va="center", fontsize=12, color="white", weight="bold")
        else:
            ax.text(story_id, 0.06, "未", ha="center", va="bottom", fontsize=10, color="#475569")

    ax.set_xlim(0.35, num_floors + 0.65)
    ax.set_ylim(0.0, 1.24)
    ax.set_xticks(story_ids)
    ax.set_xlabel("楼层编号")
    ax.set_ylabel("阻尼器安装状态")
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["未装", "已装"])
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.28, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    title = "最大自振周期代表结构下的 Steel02 峰值结果"
    subtitle = (
        f"{num_floors}层 | T1={period_1_sec:.4f} s / {period_limit_sec:.1f} s | "
        f"240条波 × {int(summary['layout_count_nonzero'])}个非零布局 | "
        f"峰值 {peak_force:,.2f} kN"
    )
    fig.suptitle(title, fontsize=16, y=0.98)
    ax.set_title(subtitle, fontsize=11, pad=12)

    info_text = build_info_text(summary, layout_bits)
    ax.text(
        0.985,
        0.96,
        info_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "white",
            "edgecolor": "#CBD5E1",
            "alpha": 0.96,
        },
    )

    legend_handles = [
        Patch(facecolor="#E5E7EB", edgecolor="#CBD5E1", label="可安装楼层槽位"),
        Patch(facecolor="#2563EB", edgecolor="none", label="已安装 Steel02"),
        Patch(facecolor="#DC2626", edgecolor="none", label="峰值内力出现楼层"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor="#DC2626", markersize=8, label="峰值标记"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", frameon=False)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    svg_path = output_stem.with_suffix(".svg")
    pdf_path = output_stem.with_suffix(".pdf")
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return svg_path, pdf_path


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    summary = load_summary(args.input)
    svg_path, pdf_path = plot_summary_bar_chart(summary, args.output_stem)
    print(f"SVG: {svg_path}")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()
