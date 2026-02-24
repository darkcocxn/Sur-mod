# -*- coding: utf-8 -*-
r"""
Lightweight Gaussian Regression for Wavelet Images (128x128).

Input:  Wavelet Image (128x128)
Output: Drift Ratio (Mu) & Uncertainty (Sigma)
Model:  Simple 4-Layer CNN (No ResNet)

Key Features:
1. Target Scaling: Automatically scales small drift values (e.g. 0.002 -> 0.2) for stable training.
2. Decoupled Heads: Separate paths for prediction and uncertainty.
3. Robust Loss: Prevents NaN/Inf during training.
"""

import os
import random
import json
import time
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm  # 进度条库，若报错请 pip install tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# =========================================================
# USER CONFIG (修改这里)
# =========================================================

# 1. 路径设置
CSV_PATH = r"X:\pyproject\Sur-Mod\CSV\小波图-层间位移角ROOT__exhaust_one_config.csv"
OUT_DIR = r"X:\pyproject\Sur-Mod\Model_Lightweight"

# 2. 训练参数
SEED = 42
EPOCHS = 100  # 轻量模型收敛快，100轮通常足够
BATCH_SIZE = 32  # 小模型可以开大 BatchSize
LR = 1e-3  # 初始学习率
WEIGHT_DECAY = 1e-4  # 权重衰减
VAL_RATIO = 0.15  # 验证集比例
NUM_WORKERS = 4  # 数据加载线程数

# 3. 图像与数值设置
IMG_SIZE = 128  # 输入图片尺寸
TARGET_SCALE = 1000.0  # 【关键】将目标值放大100倍训练 (0.005 -> 0.5)，预测时会自动除回去
DEVICE_ID = 0  # 显卡ID


# =========================================================

# -------------------------
# 1. Utils & Setup
# -------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def safe_open_image(path: str) -> Image.Image:
    try:
        # 即使是灰度图，也转为RGB统一处理，防止通道数报错
        return Image.open(path).convert("RGB")
    except Exception as e:
        print(f"[Warn] Cannot open {path}: {e}")
        return Image.new("RGB", (IMG_SIZE, IMG_SIZE))


# -------------------------
# 2. Dataset
# -------------------------
class WaveletDataset(Dataset):
    def __init__(self, records, tfm, scale=1.0):
        self.records = records
        self.tfm = tfm
        self.scale = scale

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, y_raw = self.records[idx]
        img = safe_open_image(path)

        # 图像预处理
        x = self.tfm(img)

        # 标签缩放：如果真实值是 0.005，scale=100，则 label 变为 0.5
        # 这样做是为了让 MSE/NLL 损失函数的梯度更健康
        y = torch.tensor(y_raw * self.scale, dtype=torch.float32)

        return x, y


def load_data(csv_path, val_ratio, seed):
    print(f"Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    # 过滤无效数据
    df = df.dropna(subset=["image_path", "max_drift_ratio"])

    # 检查文件是否存在
    # (如果数据量巨大，可以注释掉下面这几行以加快启动速度)
    valid_mask = df["image_path"].apply(os.path.isfile)
    missing_count = (~valid_mask).sum()
    if missing_count > 0:
        print(f"[Warn] Skipped {missing_count} missing files.")
    df = df[valid_mask]

    # 打乱并划分
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    val_len = int(len(df) * val_ratio)

    val_df = df.iloc[:val_len]
    train_df = df.iloc[val_len:]

    return train_df, val_df


# -------------------------
# 3. Model: Lightweight CNN
# -------------------------
class SimpleWaveletCNN(nn.Module):
    def __init__(self, img_channels=3):
        super().__init__()

        # 定义4层卷积网络：提取纹理和能量特征
        # 输入: [B, 3, 128, 128]
        self.features = nn.Sequential(
            # Layer 1: -> [32, 64, 64]
            nn.Conv2d(img_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Layer 2: -> [64, 32, 32]
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Layer 3: -> [128, 16, 16]
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Layer 4: -> [256, 8, 8]
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # 展平维度: 256 * 8 * 8 = 16384
        self.flat_dim = 256 * 8 * 8

        # --- 预测头 (Decoupled Heads) ---

        # 分支1: 预测均值 (Mu)
        self.mu_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(self.flat_dim, 256),
            nn.SiLU(),  # SiLU 对回归任务表现较好
            nn.Linear(256, 1)
        )

        # 分支2: 预测对数方差 (LogVar)
        self.logvar_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(self.flat_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        # 【重要】初始化 LogVar 的 Bias 为正值 (e.g., 0.5)
        # 这确保初始方差 exp(0.5) ≈ 1.65，避免 Loss 刚开始就无穷大
        nn.init.constant_(self.logvar_head[-1].bias, 0.5)

    def forward(self, x):
        feat = self.features(x)

        mu = self.mu_head(feat).squeeze(-1)
        log_var = self.logvar_head(feat).squeeze(-1)

        # 限制 LogVar 的范围，防止数值爆炸
        # 相当于限制方差在 [exp(-9), exp(9)] 之间
        log_var = torch.clamp(log_var, min=-9.0, max=9.0)

        return mu, log_var


# -------------------------
# 4. Training Engine
# -------------------------
def gaussian_nll_loss(y_true, mu, log_var):
    """
    计算高斯负对数似然损失
    Loss = 0.5 * (log(var) + (y - mu)^2 / var)
    """
    var = torch.exp(log_var)
    loss = 0.5 * (log_var + (y_true - mu) ** 2 / var)
    return loss.mean()


@torch.no_grad()
def evaluate(model, loader, device, scale):
    model.eval()
    mse_sum = 0
    mae_sum = 0
    nll_sum = 0
    total = 0

    # 用于记录最后几个样本看一眼
    sample_preds = []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        mu, log_var = model(x)

        # 计算 Loss (在 Scaled 空间计算，用于 Model Selection)
        loss = gaussian_nll_loss(y, mu, log_var)
        nll_sum += loss.item() * x.size(0)

        # 还原到真实物理数值空间计算指标
        y_real = y / scale
        mu_real = mu / scale

        # 累积误差
        mse_sum += ((y_real - mu_real) ** 2).sum().item()
        mae_sum += (y_real - mu_real).abs().sum().item()
        total += x.size(0)

        if len(sample_preds) < 5:
            sample_preds.append((y_real[0].item(), mu_real[0].item()))

    return {
        "nll": nll_sum / total,
        "rmse": np.sqrt(mse_sum / total),
        "mae": mae_sum / total,
        "samples": sample_preds
    }


def main():
    # 0. 初始化
    set_seed(SEED)
    ensure_dir(OUT_DIR)
    device = torch.device(f"cuda:{DEVICE_ID}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. 数据准备
    train_df, val_df = load_data(CSV_PATH, VAL_RATIO, SEED)
    print(f"Train Set: {len(train_df)} | Val Set: {len(val_df)}")

    # 简单的 transform (小波图不需要颜色增强)
    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        # 标准化：如果图片背景是白色，可以根据数据集具体情况调整 Mean/Std
        # 这里使用 ImageNet 默认值通常也没问题
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_ds = WaveletDataset(train_df[['image_path', 'max_drift_ratio']].values, tfm, scale=TARGET_SCALE)
    val_ds = WaveletDataset(val_df[['image_path', 'max_drift_ratio']].values, tfm, scale=TARGET_SCALE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # 2. 模型构建
    model = SimpleWaveletCNN(img_channels=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # 学习率策略：如果 Loss 不降，就减小 LR
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer, mode='min', factor=0.5, patience=10, verbose=True
    # )

    # 3. 训练循环
    best_metric = float('inf')
    history = []

    print(f"Start training for {EPOCHS} epochs...")
    print(f"Target Scaling Factor: {TARGET_SCALE}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_acc = 0
        count = 0

        # 训练步骤
        pbar = tqdm(train_loader, desc=f"Ep {epoch}/{EPOCHS}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            mu, log_var = model(x)
            loss = gaussian_nll_loss(y, mu, log_var)

            loss.backward()
            # 梯度裁剪 (防止爆炸)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            train_loss_acc += loss.item() * x.size(0)
            count += x.size(0)
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        avg_train_loss = train_loss_acc / count

        # 验证步骤
        metrics = evaluate(model, val_loader, device, TARGET_SCALE)

        # 更新 LR
        scheduler.step(metrics['nll'])

        # 打印日志
        # 打印真实值对比，方便直观感受效果
        sample_str = f"Real vs Pred: [{metrics['samples'][0][0]:.4f} vs {metrics['samples'][0][1]:.4f}]"

        print(f"Epoch {epoch:03d} | Train NLL: {avg_train_loss:.4f} | Val NLL: {metrics['nll']:.4f} | "
              f"RMSE: {metrics['rmse']:.5f} | MAE: {metrics['mae']:.5f} | {sample_str}")

        # 保存最优模型 (以 RMSE 为准)
        if metrics['rmse'] < best_metric:
            best_metric = metrics['rmse']
            save_path = os.path.join(OUT_DIR, "best_model.pt")
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'config': {
                    'img_size': IMG_SIZE,
                    'scale': TARGET_SCALE,
                    'backbone': 'SimpleWaveletCNN'
                },
                'metrics': metrics
            }, save_path)
            print(f"  >>> Best Saved! RMSE: {best_metric:.5f}")

        history.append({
            'epoch': epoch,
            'train_nll': avg_train_loss,
            'val_nll': metrics['nll'],
            'val_rmse': metrics['rmse'],
            'val_mae': metrics['mae']
        })

    # 保存训练记录
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "history.csv"), index=False)
    print("Training Finished.")


if __name__ == "__main__":
    main()