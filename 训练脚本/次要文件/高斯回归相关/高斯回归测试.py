# -*- coding: utf-8 -*-
r"""
Test & Visualization for Lightweight Gaussian Regression.

功能：
1. 加载训练好的 SimpleWaveletCNN 模型。
2. 在验证集上进行推理。
3. 自动反缩放 (Inverse Scaling) 得到真实物理值。
4. 生成带中文注释的评估图表。

输出：
- predictions_val.csv (包含真实值、预测均值、预测方差、误差)
- test_metrics.json (RMSE, MAE, NLL, Coverage)
- 4张分析图表 (Parity, Residual, Uncertainty, Coverage)
"""

import os
import json
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import rcParams

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# =========================================================
# USER CONFIG (请修改这里)
# =========================================================

# 1) 模型文件夹 (里面必须有 best_model.pt)
OUT_DIR = r"X:\pyproject\Sur-Mod\Model_Lightweight"

# 2) 原始 CSV 路径
CSV_PATH = r"X:\pyproject\Sur-Mod\CSV\小波图-层间位移角ROOT__exhaust_one_config.csv"

# 3) 必须与训练时一致的设置
VAL_RATIO = 0.15
SEED = 42
BATCH_SIZE = 64
IMG_SIZE = 128
NUM_WORKERS = 4


# =========================================================

# -------------------------
# 0. 中文绘图设置
# -------------------------
def set_chinese_font():
    """
    自动寻找并设置中文字体，防止 matplotlib 中文乱码
    """
    import platform
    sys_plat = platform.system()

    # 常用中文字体列表
    fonts = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS', 'WenQuanYi Micro Hei']

    found = False
    for f in fonts:
        try:
            # 尝试设置字体
            rcParams['font.sans-serif'] = [f]
            # 解决负号显示为方块的问题
            rcParams['axes.unicode_minus'] = False
            # 简单的测试渲染，不报错说明可用
            fig = plt.figure()
            plt.text(0.5, 0.5, "测试")
            plt.close(fig)
            print(f"[Info] 成功启用中文字体: {f}")
            found = True
            break
        except:
            continue

    if not found:
        print("[Warn] 未找到常用中文字体，图表中文可能显示为乱码 []。")


# -------------------------
# 1. 模型定义 (必须与训练代码一致)
# -------------------------
class SimpleWaveletCNN(nn.Module):
    def __init__(self, img_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(img_channels, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2),
        )
        self.flat_dim = 256 * 8 * 8
        self.mu_head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.2), nn.Linear(self.flat_dim, 256), nn.SiLU(), nn.Linear(256, 1)
        )
        self.logvar_head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.2), nn.Linear(self.flat_dim, 256), nn.SiLU(), nn.Linear(256, 1)
        )

    def forward(self, x):
        feat = self.features(x)
        mu = self.mu_head(feat).squeeze(-1)
        log_var = self.logvar_head(feat).squeeze(-1)
        log_var = torch.clamp(log_var, min=-9.0, max=9.0)
        return mu, log_var


# -------------------------
# 2. 工具函数
# -------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def safe_open_image(path):
    try:
        return Image.open(path).convert("RGB")
    except:
        return Image.new("RGB", (IMG_SIZE, IMG_SIZE))


class WaveletDataset(Dataset):
    def __init__(self, records, tfm):
        self.records = records
        self.tfm = tfm

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, y = self.records[idx]
        img = safe_open_image(path)
        x = self.tfm(img)
        # 注意：测试集这里不进行 Scale，保持原始值，Scale 在模型输出后处理
        y = torch.tensor(y, dtype=torch.float32)
        return x, y, path


def load_data_split(csv_path, val_ratio, seed):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["image_path", "max_drift_ratio"])
    df = df[df["image_path"].apply(os.path.isfile)]
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    val_len = int(len(df) * val_ratio)
    val_df = df.iloc[:val_len]
    return val_df


# -------------------------
# 3. 核心测试逻辑
# -------------------------
@torch.no_grad()
def evaluate_and_dump(model, loader, device, scale, out_csv):
    model.eval()
    results = []

    # 累积计算指标
    nll_list = []

    print("正在进行推理...")
    for x, y_true, paths in loader:
        x = x.to(device)
        y_true = y_true.to(device)  # 这里的 y_true 是真实物理值 (未缩放)

        # 模型输出 (这是经过 scale 放大的空间)
        mu_scaled, log_var_scaled = model(x)

        # --- 反向缩放 (Inverse Scaling) ---
        # mu_real = mu_scaled / scale
        # sigma_real = sigma_scaled / scale
        # var_real = var_scaled / (scale^2)

        mu_real = mu_scaled / scale
        var_scaled = torch.exp(log_var_scaled)
        sigma_real = torch.sqrt(var_scaled) / scale

        # 计算 Loss (NLL通常在 Scale 空间计算比较稳定，也可以换算到真实空间)
        # 这里为了展示直观的 NLL，我们在真实空间计算 (注意 log_var也要调整)
        # var_real = var_scaled / scale^2 => log(var_real) = log_var_scaled - 2*log(scale)
        log_var_real = log_var_scaled - 2 * np.log(scale)
        loss = 0.5 * (log_var_real + (y_true - mu_real) ** 2 / torch.exp(log_var_real))
        nll_list.extend(loss.cpu().numpy().tolist())

        # 转 Numpy
        y_np = y_true.cpu().numpy()
        mu_np = mu_real.cpu().numpy()
        sig_np = sigma_real.cpu().numpy()

        for p, yt, m, s in zip(paths, y_np, mu_np, sig_np):
            results.append({
                "image_path": p,
                "y_true": float(yt),
                "mu_pred": float(m),
                "sigma_pred": float(s),
                "abs_error": float(abs(m - yt)),
                "residual": float(m - yt)
            })

    # 保存 CSV
    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 计算全局指标
    mae = df["abs_error"].mean()
    rmse = np.sqrt((df["residual"] ** 2).mean())
    nll = np.mean(nll_list)

    # 覆盖率 (Coverage)
    # 检查真实值是否落在 mu ± 1*sigma 和 mu ± 2*sigma 区间内
    cov1 = np.mean(df["abs_error"] <= 1.0 * df["sigma_pred"])
    cov2 = np.mean(df["abs_error"] <= 2.0 * df["sigma_pred"])

    metrics = {
        "n_samples": len(df),
        "mae": mae,
        "rmse": rmse,
        "nll": nll,
        "coverage_1sigma": cov1,
        "coverage_2sigma": cov2
    }

    return metrics, df


# -------------------------
# 4. 绘图函数 (中文)
# -------------------------
def plot_results(df, out_dir):
    y = df["y_true"]
    mu = df["mu_pred"]
    sigma = df["sigma_pred"]
    resid = df["residual"]

    # 1. 真实值 vs 预测值 (Parity Plot)
    plt.figure(figsize=(6, 6))
    plt.scatter(y, mu, alpha=0.6, s=15, label="样本点")

    # 画对角线
    vmin, vmax = min(y.min(), mu.min()), max(y.max(), mu.max())
    plt.plot([vmin, vmax], [vmin, vmax], 'r--', label="理想预测 (y=x)")

    plt.xlabel("真实值 (True Drift Ratio)")
    plt.ylabel("预测均值 (Predicted Mean)")
    plt.title("真实值 vs 预测值对比")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "1_Parity_Plot.png"), dpi=300)
    plt.close()

    # 2. 残差直方图
    plt.figure(figsize=(8, 5))
    plt.hist(resid, bins=30, edgecolor='black', alpha=0.7)
    plt.axvline(0, color='r', linestyle='--')
    plt.xlabel("残差 (预测值 - 真实值)")
    plt.ylabel("样本数量")
    plt.title("残差分布直方图")
    plt.grid(axis='y', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "2_Residual_Hist.png"), dpi=300)
    plt.close()

    # 3. 不确定性 vs 误差 (Confidence Plot)
    # 理想情况下，误差大的点，Sigma也应该大
    plt.figure(figsize=(8, 5))
    plt.scatter(sigma, df["abs_error"], alpha=0.6, s=15)
    plt.xlabel("预测不确定性 (Sigma)")
    plt.ylabel("绝对误差 (Absolute Error)")
    plt.title("不确定性 vs 预测误差分析")

    # 拟合一条趋势线看看相关性
    z = np.polyfit(sigma, df["abs_error"], 1)
    p = np.poly1d(z)
    x_range = np.linspace(sigma.min(), sigma.max(), 100)
    plt.plot(x_range, p(x_range), "r--", alpha=0.8, label=f"趋势线")

    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "3_Uncertainty_vs_Error.png"), dpi=300)
    plt.close()

    # 4. 区间覆盖率可视化
    # 随机抽取 50 个样本展示置信区间
    sample_df = df.sample(n=min(50, len(df)), random_state=42).sort_values("y_true").reset_index(drop=True)
    plt.figure(figsize=(12, 6))

    x_idx = range(len(sample_df))
    plt.errorbar(x_idx, sample_df["mu_pred"], yerr=1.96 * sample_df["sigma_pred"],
                 fmt='o', ecolor='gray', color='blue', alpha=0.7, capsize=3, label="预测值 (95% CI)")
    plt.scatter(x_idx, sample_df["y_true"], color='red', marker='x', s=40, label="真实值")

    plt.xlabel("样本索引 (按真实值排序)")
    plt.ylabel("位移角数值")
    plt.title("部分样本的预测值与95%置信区间 (1.96σ)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "4_Confidence_Intervals.png"), dpi=300)
    plt.close()


# -------------------------
# Main
# -------------------------
def main():
    set_seed(SEED)
    set_chinese_font()  # 启用中文

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. 加载模型权重和配置
    ckpt_path = os.path.join(OUT_DIR, "best_model.pt")
    if not os.path.isfile(ckpt_path):
        print(f"[Error] 找不到模型文件: {ckpt_path}")
        return

    print(f"Loading checkpoint: {ckpt_path}")
    # 添加 weights_only=False 以允许加载包含 numpy 数据（如 config/metrics）的字典
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    # 获取训练时的 Scale (非常重要！)
    config = checkpoint.get('config', {})
    target_scale = config.get('scale', 100.0)  # 如果没找到，默认100
    print(f"Detected Training Scale: {target_scale} (Prediction will be divided by this)")

    # 2. 初始化模型
    model = SimpleWaveletCNN(img_channels=3).to(device)
    model.load_state_dict(checkpoint['model_state'])

    # 3. 准备验证数据
    val_df = load_data_split(CSV_PATH, VAL_RATIO, SEED)
    print(f"Test Samples: {len(val_df)}")

    val_tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 注意：这里 Dataset 的 scale 设为 1.0 (不缩放)，因为我们要对比的是真实值
    # 我们会在 model forward 之后手动除以 scale
    test_ds = WaveletDataset(val_df[['image_path', 'max_drift_ratio']].values, val_tfm)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # 4. 评估
    out_csv_path = os.path.join(OUT_DIR, "predictions_val.csv")
    metrics, df_pred = evaluate_and_dump(model, test_loader, device, target_scale, out_csv_path)

    # 5. 保存结果
    json_path = os.path.join(OUT_DIR, "test_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)

    print("\n" + "=" * 30)
    print("       测试结果报告")
    print("=" * 30)
    print(f"RMSE (均方根误差):  {metrics['rmse']:.6f}")
    print(f"MAE  (平均绝对误差): {metrics['mae']:.6f}")
    print(f"Coverage (1σ):     {metrics['coverage_1sigma'] * 100:.2f}% (理论应接近 68%)")
    print(f"Coverage (2σ):     {metrics['coverage_2sigma'] * 100:.2f}% (理论应接近 95%)")
    print(f"CSV Saved to:       {out_csv_path}")

    # 6. 绘图
    plot_results(df_pred, OUT_DIR)
    print("Plots saved in model directory.")


if __name__ == "__main__":
    main()