# -*- coding: utf-8 -*-
"""
多模态模型测试脚本 (Multimodal Evaluation)
修改版: 添加后处理系数 (Post-process Factor)，可对预测结果统一修正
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
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    TEST_CSV_PATH = os.path.join(PROJECT_ROOT, 'CSV-dataset', 'merged_test_path_fixed.csv')
    WAVELET_IMAGE_DIR = os.path.join(PROJECT_ROOT, 'Raw data file', 'Scalogram', '6000-1')
    SAVE_DIR = os.path.join(PROJECT_ROOT, 'Trainscript', '2DCNN', 'pre-model-2dcnn')
    MODEL_WEIGHTS_PATH = os.path.join(SAVE_DIR, 'multimodal_drift_model.pth')
    SCALER_PATH = os.path.join(SAVE_DIR, 'scalar_scaler.pkl')
    RESULT_SAVE_PATH = os.path.join(SAVE_DIR, 'multimodal_test_results_corrected.csv')

    # --- 物理参数列名 ---
    SCALAR_COLS = ['floor_mass', 'floor_height', 'k_base_1_4', 'Fy_add']

    # --- 关键参数 ---
    LABEL_SCALE = 1000.0  # 与训练脚本一致

    # 后处理修正系数 (默认 1.0 = 不修正)
    POST_PROCESS_FACTOR = 1.025

    # 图像尺寸与并行设置 (与训练脚本一致)
    IMAGE_SIZE = (128, 128)
    BATCH_SIZE = 64
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 4

    # --- 模型结构参数 (与训练脚本一致) ---
    CNN_CHANNELS = [32, 64, 128]
    CNN_DROPOUT = 0.2
    CNN_POOL_OUTPUT = (4, 4)
    CNN_PROJECTOR_DIM = 256
    CNN_PROJECTOR_DROPOUT = 0.3
    MLP_HIDDEN_LAYERS = [64, 128]
    MLP_DROPOUT = 0.1
    HEAD_HIDDEN_DIMS = [256, 64]
    HEAD_DROPOUT = 0.4


# ==============================================================================
# 2. 模型定义
# ==============================================================================
class MultimodalPredictor(nn.Module):
    def __init__(self, num_scalars):
        super(MultimodalPredictor, self).__init__()

        c_ch = Config.CNN_CHANNELS
        mlp_h = Config.MLP_HIDDEN_LAYERS
        head_h = Config.HEAD_HIDDEN_DIMS

        # --- CNN Branch ---
        self.cnn = nn.Sequential(
            nn.Conv2d(3, c_ch[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(c_ch[0]),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(Config.CNN_DROPOUT),

            nn.Conv2d(c_ch[0], c_ch[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(c_ch[1]),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(Config.CNN_DROPOUT),

            nn.Conv2d(c_ch[1], c_ch[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(c_ch[2]),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(Config.CNN_DROPOUT),

            nn.AdaptiveAvgPool2d(Config.CNN_POOL_OUTPUT),
            nn.Flatten()
        )
        pool_h, pool_w = Config.CNN_POOL_OUTPUT
        self.cnn_out_dim = c_ch[2] * pool_h * pool_w

        self.cnn_projector = nn.Sequential(
            nn.Linear(self.cnn_out_dim, Config.CNN_PROJECTOR_DIM),
            nn.ReLU(),
            nn.Dropout(Config.CNN_PROJECTOR_DROPOUT)
        )

        # --- MLP Branch ---
        self.mlp = nn.Sequential(
            nn.Linear(num_scalars, mlp_h[0]),
            nn.BatchNorm1d(mlp_h[0]),
            nn.ReLU(),
            nn.Linear(mlp_h[0], mlp_h[1]),
            nn.BatchNorm1d(mlp_h[1]),
            nn.ReLU(),
            nn.Dropout(Config.MLP_DROPOUT)
        )

        # --- Head ---
        fusion_dim = Config.CNN_PROJECTOR_DIM + mlp_h[1]
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, head_h[0]),
            nn.ReLU(),
            nn.Dropout(Config.HEAD_DROPOUT),
            nn.Linear(head_h[0], head_h[1]),
            nn.ReLU(),
            nn.Linear(head_h[1], 1)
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
    # 将CSV中的image_path重映射到小波图绘制脚本的输出目录
    paths = np.array([
        os.path.normpath(os.path.join(Config.WAVELET_IMAGE_DIR, os.path.basename(p)))
        for p in paths
    ])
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

            # 1. 模型预测 (Raw output, scaled by LABEL_SCALE)
            raw_preds = model(images, scalars)

            # 2. 还原物理量级并应用后处理系数
            # 逻辑: (原始输出 / LABEL_SCALE) * POST_PROCESS_FACTOR
            base_preds = raw_preds.cpu().numpy().flatten() / Config.LABEL_SCALE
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