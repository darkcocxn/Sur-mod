# -*- coding: utf-8 -*-
"""
多模态模型测试脚本 (Multimodal Evaluation)
修改版: 添加了后处理系数 (Post-process Factor)，将预测结果统一放大 1.1 倍
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ==============================================================================
# 1. 配置区域 (Configuration)
# ==============================================================================
class Config:
    # --- 路径配置 ---
    TEST_CSV_PATH = r'X:\pyproject\Sur-Mod\CSV-dataset\Test_csv.csv'
    MODEL_WEIGHTS_PATH = r'X:\pyproject\Sur-Mod\训练脚本\2DCNN\pre-model-2dcnn\multimodal_drift_model.pth'
    SCALER_PATH = r'X:\pyproject\Sur-Mod\训练脚本\2DCNN\pre-model-2dcnn\scalar_scaler.pkl'
    RESULT_SAVE_PATH = r'multimodal_test_results_corrected.csv'  # 修改文件名以示区别

    # --- 物理参数列名 ---
    SCALAR_COLS = ['floor_mass', 'floor_height', 'k_base_1_4', 'Fy_add']

    # --- 关键参数 ---
    SCALE_FACTOR = 1000.0  # 训练时的标签放大倍数

    # 【新增】后处理修正系数
    # 所有预测结果在还原后，都会再乘以这个数
    POST_PROCESS_FACTOR = 1.15

    IMAGE_SIZE = (256, 256)
    BATCH_SIZE = 128
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0


# ==============================================================================
# 2. 模型定义
# ==============================================================================
class MultimodalPredictor(nn.Module):
    def __init__(self, num_scalars):
        super(MultimodalPredictor, self).__init__()

        # --- CNN Branch ---
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.2),

            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten()
        )
        self.cnn_out_dim = 128 * 8 * 8

        self.cnn_projector = nn.Sequential(
            nn.Linear(self.cnn_out_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # --- MLP Branch ---
        self.mlp = nn.Sequential(
            nn.Linear(num_scalars, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # --- Head ---
        fusion_dim = 256 + 128
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, img, scalars):
        x_img = self.cnn(img)
        x_img = self.cnn_projector(x_img)
        x_scalar = self.mlp(scalars)
        x_fused = torch.cat((x_img, x_scalar), dim=1)
        out = self.head(x_fused)
        return out


# ==============================================================================
# 3. 数据集定义
# ==============================================================================
class TestDataset(Dataset):
    def __init__(self, image_paths, scalar_data, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.scalar_data = torch.tensor(scalar_data, dtype=torch.float32)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            image = Image.new('RGB', Config.IMAGE_SIZE)

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        scalars = self.scalar_data[idx]

        return image, scalars, label, img_path


# ==============================================================================
# 4. 评估逻辑 (核心修改区)
# ==============================================================================
def load_test_data():
    print(f"Loading CSV from: {Config.TEST_CSV_PATH}")
    try:
        df = pd.read_csv(Config.TEST_CSV_PATH)
        df = df.dropna().reset_index(drop=True)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return None

    paths = df['image_path'].values
    labels = df['max_drift_ratio'].values.astype(float)
    raw_scalars = df[Config.SCALAR_COLS].values.astype(np.float32)

    print(f"Loading Scaler from: {Config.SCALER_PATH}")
    try:
        scaler = joblib.load(Config.SCALER_PATH)
        scalars_norm = scaler.transform(raw_scalars)
    except FileNotFoundError:
        print("Error: Scaler file not found!")
        return None

    transform = transforms.Compose([
        transforms.Resize(Config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = TestDataset(paths, scalars_norm, labels, transform=transform)
    loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

    return loader


def evaluate():
    test_loader = load_test_data()
    if test_loader is None: return

    print(f"Loading model weights from: {Config.MODEL_WEIGHTS_PATH}")
    model = MultimodalPredictor(num_scalars=len(Config.SCALAR_COLS)).to(Config.DEVICE)

    try:
        model.load_state_dict(torch.load(Config.MODEL_WEIGHTS_PATH, map_location=Config.DEVICE))
        print("Weights loaded successfully.")
    except FileNotFoundError:
        print("Error: .pth weight file not found!")
        return

    model.eval()

    true_labels = []
    pred_labels = []
    img_paths_list = []

    print(f"Starting inference with Post-Process Factor: {Config.POST_PROCESS_FACTOR} ...")

    with torch.no_grad():
        for images, scalars, labels, paths in tqdm(test_loader, desc="Evaluating"):
            images = images.to(Config.DEVICE)
            scalars = scalars.to(Config.DEVICE)

            # 1. 模型预测 (Raw output, scaled by 1000)
            raw_preds = model(images, scalars)

            # 2. 还原物理量级并应用后处理系数
            # 逻辑: (原始输出 / 1000) * 1.1
            base_preds = raw_preds.cpu().numpy().flatten() / Config.SCALE_FACTOR
            corrected_preds = base_preds * Config.POST_PROCESS_FACTOR

            true_labels.extend(labels.numpy())
            pred_labels.extend(corrected_preds)
            img_paths_list.extend(paths)

    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)

    # --- 计算指标 ---
    mae = mean_absolute_error(true_labels, pred_labels)
    mse = mean_squared_error(true_labels, pred_labels)
    rmse = np.sqrt(mse)
    r2 = r2_score(true_labels, pred_labels)

    print("\n" + "=" * 50)
    print(f"Evaluation Results (Corrected by x{Config.POST_PROCESS_FACTOR}):")
    print(f"Samples : {len(true_labels)}")
    print(f"R² Score: {r2:.4f}")
    print(f"MAE     : {mae:.6f} (rad)")
    print(f"RMSE    : {rmse:.6f} (rad)")
    print("=" * 50 + "\n")

    # --- 保存结果 CSV ---
    result_df = pd.DataFrame({
        'Image_Path': img_paths_list,
        'True_Drift': true_labels,
        'Pred_Drift_Corrected': pred_labels,
        'Abs_Error': np.abs(true_labels - pred_labels),
        'Error_Pct': np.abs(true_labels - pred_labels) / (true_labels + 1e-9) * 100
    })
    result_df.to_csv(Config.RESULT_SAVE_PATH, index=False, encoding='utf-8-sig')
    print(f"Detailed predictions saved to: {Config.RESULT_SAVE_PATH}")

    # --- 绘图 ---
    plot_results(true_labels, pred_labels, r2)


def plot_results(y_true, y_pred, r2):
    plt.figure(figsize=(10, 5))

    # 1. 散点图
    plt.subplot(1, 2, 1)
    plt.scatter(y_true, y_pred, alpha=0.3, s=5, c='blue', label=f'Pred x {Config.POST_PROCESS_FACTOR}')

    # 绘制理想的 y=x 线
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Fit')

    plt.title(f'True vs Predicted (R²={r2:.3f})')
    plt.xlabel('True Drift Ratio')
    plt.ylabel('Predicted Drift Ratio')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 2. 误差分布直方图
    plt.subplot(1, 2, 2)
    errors = y_pred - y_true
    plt.hist(errors, bins=50, color='purple', alpha=0.7)
    plt.title('Error Distribution (Pred - True)')
    plt.xlabel('Error Value')
    plt.ylabel('Count')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    evaluate()