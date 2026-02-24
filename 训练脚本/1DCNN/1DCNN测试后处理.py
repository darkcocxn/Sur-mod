# -*- coding: utf-8 -*-
"""
1D-CNN多模态模型测试脚本 (1D-CNN Multimodal Evaluation)
用于测试训练好的1D-CNN时序模型 + MLP物理参数模型

参考: 多模态测试后处理.py
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ==============================================================================
# 1. 配置区域 (Configuration)
# ==============================================================================
class Config:
    # --- 路径配置 ---
    TEST_CSV_PATH = r'X:\pyproject\Sur-Mod\CSV-dataset\Test_csv.csv'
    MODEL_WEIGHTS_PATH = r'X:\pyproject\Sur-Mod\训练脚本\1DCNN\pre-model-1dcnn\best_1dcnn_model.pth'
    SCALAR_SCALER_PATH = r'X:\pyproject\Sur-Mod\训练脚本\1DCNN\pre-model-1dcnn\scalar_scaler.pkl'
    SEISMIC_SCALER_PATH = r'X:\pyproject\Sur-Mod\训练脚本\1DCNN\pre-model-1dcnn\seismic_scaler.pkl'
    RESULT_SAVE_PATH = r'1dcnn_test_results.csv'

    # --- 物理参数列名 ---
    SCALAR_COLS = ['floor_mass', 'floor_height', 'k_base_1_4', 'Fy_add']
    TXT_COL = 'txt_path'  # 地震时程txt文件路径列名

    # --- 关键参数 ---
    SCALE_FACTOR = 1000.0  # 训练时的标签放大倍数
    SEQ_LENGTH = 6000  # 地震时程序列长度

    # 【后处理修正系数】
    POST_PROCESS_FACTOR = 1.1  # 默认为1.0，可根据需要调整

    # --- 模型结构超参数 (与训练脚本保持一致) ---
    CNN1D_CHANNELS = [32, 64, 128, 256]
    CNN1D_KERNEL_SIZE = 7
    CNN1D_POOL_SIZE = 4
    CNN1D_DROPOUT = 0.2
    CNN1D_OUTPUT_DIM = 256

    SCALAR_MLP_LAYERS = [64, 128]
    SCALAR_MLP_DROPOUT = 0.1

    HEAD_HIDDEN_DIMS = [256, 64]
    HEAD_DROPOUT = 0.4

    BATCH_SIZE = 128
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0


print(f"Running on device: {Config.DEVICE}")


# ==============================================================================
# 2. 数据预处理函数
# ==============================================================================
def load_seismic_data(txt_path):
    """加载单个地震时程txt文件"""
    try:
        data = np.loadtxt(txt_path, dtype=np.float32)
        return data
    except Exception as e:
        print(f"Warning: Error loading {txt_path}: {e}")
        return np.zeros(Config.SEQ_LENGTH, dtype=np.float32)


# ==============================================================================
# 3. 地震时程缓存管理器
# ==============================================================================
class SeismicDataCache:
    """缓存管理器：预加载所有唯一的txt文件"""
    def __init__(self, unique_txt_paths, scaler):
        self.path_to_idx = {}
        self.scaler = scaler

        print(f">>> Loading {len(unique_txt_paths)} unique seismic files...")

        all_seismic = []
        for i, path in enumerate(tqdm(unique_txt_paths, desc="Loading unique txt files")):
            data = load_seismic_data(path)
            all_seismic.append(data)
            self.path_to_idx[path] = i

        all_seismic = np.array(all_seismic)

        # 使用训练时保存的scaler进行归一化
        all_flat = all_seismic.reshape(-1, 1)
        all_scaled = self.scaler.transform(all_flat)
        self.seismic_cache = all_scaled.reshape(all_seismic.shape)

        print(f">>> Cache shape: {self.seismic_cache.shape}")

    def get_by_path(self, txt_path):
        idx = self.path_to_idx[txt_path]
        return self.seismic_cache[idx]


# ==============================================================================
# 4. 数据集定义
# ==============================================================================
class TestDataset(Dataset):
    def __init__(self, txt_paths, scalar_data, labels, cache: SeismicDataCache):
        self.txt_paths = txt_paths
        self.scalar_data = torch.tensor(scalar_data, dtype=torch.float32)
        self.labels = labels  # 保持原始值用于评估
        self.cache = cache
        print(f">>> Test dataset size: {len(txt_paths)} samples")

    def __len__(self):
        return len(self.txt_paths)

    def __getitem__(self, idx):
        seismic = self.cache.get_by_path(self.txt_paths[idx])
        seismic = torch.tensor(seismic, dtype=torch.float32).unsqueeze(0)  # (1, 6000)
        scalars = self.scalar_data[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        txt_path = self.txt_paths[idx]
        return seismic, scalars, label, txt_path


# ==============================================================================
# 5. 1D-CNN 分支模块 (与训练脚本保持一致)
# ==============================================================================
class Seismic1DCNNBranch(nn.Module):
    """1D卷积分支：处理6000维地震时程序列"""
    def __init__(self):
        super(Seismic1DCNNBranch, self).__init__()

        channels = Config.CNN1D_CHANNELS
        kernel_size = Config.CNN1D_KERNEL_SIZE
        pool_size = Config.CNN1D_POOL_SIZE
        dropout = Config.CNN1D_DROPOUT

        layers = []
        in_channels = 1

        for out_channels in channels:
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.MaxPool1d(pool_size),
                nn.Dropout(dropout)
            ])
            in_channels = out_channels

        self.cnn = nn.Sequential(*layers)
        self.flatten = nn.Flatten()

        # 动态计算展平后维度
        with torch.no_grad():
            dummy = torch.zeros(1, 1, Config.SEQ_LENGTH)
            dummy_out = self.cnn(dummy)
            self.flat_dim = dummy_out.numel()

        self.projector = nn.Sequential(
            nn.Linear(self.flat_dim, Config.CNN1D_OUTPUT_DIM),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.output_dim = Config.CNN1D_OUTPUT_DIM

    def forward(self, x):
        """x: (batch, 1, 6000)"""
        x = self.cnn(x)
        x = self.flatten(x)
        x = self.projector(x)
        return x


# ==============================================================================
# 6. 多模态模型架构 (与训练脚本保持一致)
# ==============================================================================
class MultimodalCNN1DPredictor(nn.Module):
    def __init__(self, num_scalars):
        super(MultimodalCNN1DPredictor, self).__init__()

        # 分支 1: 1D-CNN (地震时程特征提取)
        self.seismic_branch = Seismic1DCNNBranch()

        # 分支 2: MLP (物理参数特征提取)
        scalar_layers = []
        prev_dim = num_scalars
        for hidden_dim in Config.SCALAR_MLP_LAYERS:
            scalar_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
            ])
            prev_dim = hidden_dim
        scalar_layers.append(nn.Dropout(Config.SCALAR_MLP_DROPOUT))

        self.scalar_branch = nn.Sequential(*scalar_layers)
        self.scalar_out_dim = Config.SCALAR_MLP_LAYERS[-1]

        # 融合与回归头
        fusion_dim = self.seismic_branch.output_dim + self.scalar_out_dim
        head_h = Config.HEAD_HIDDEN_DIMS

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, head_h[0]),
            nn.ReLU(),
            nn.Dropout(Config.HEAD_DROPOUT),
            nn.Linear(head_h[0], head_h[1]),
            nn.ReLU(),
            nn.Linear(head_h[1], 1)
        )

    def forward(self, seismic, scalars):
        x_seismic = self.seismic_branch(seismic)
        x_scalar = self.scalar_branch(scalars)
        x_fused = torch.cat((x_seismic, x_scalar), dim=1)
        out = self.head(x_fused)
        return out


# ==============================================================================
# 7. 数据加载
# ==============================================================================
def load_test_data():
    print(f">>> Loading CSV from: {Config.TEST_CSV_PATH}")
    try:
        df = pd.read_csv(Config.TEST_CSV_PATH)
        df = df.dropna().reset_index(drop=True)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return None

    txt_paths = df[Config.TXT_COL].values
    labels = df['max_drift_ratio'].values.astype(np.float32)
    raw_scalars = df[Config.SCALAR_COLS].values.astype(np.float32)

    # 加载scalers
    print(f">>> Loading Scalar Scaler from: {Config.SCALAR_SCALER_PATH}")
    try:
        scalar_scaler = joblib.load(Config.SCALAR_SCALER_PATH)
        scalars_norm = scalar_scaler.transform(raw_scalars)
    except FileNotFoundError:
        print("Error: Scalar scaler file not found!")
        return None

    print(f">>> Loading Seismic Scaler from: {Config.SEISMIC_SCALER_PATH}")
    try:
        seismic_scaler = joblib.load(Config.SEISMIC_SCALER_PATH)
    except FileNotFoundError:
        print("Error: Seismic scaler file not found!")
        return None

    # 获取所有唯一的txt文件路径
    unique_txt_paths = list(set(txt_paths))
    print(f">>> Unique txt files: {len(unique_txt_paths)}")

    # 创建地震时程缓存
    seismic_cache = SeismicDataCache(unique_txt_paths, scaler=seismic_scaler)

    # 创建数据集
    dataset = TestDataset(txt_paths, scalars_norm, labels, cache=seismic_cache)
    loader = DataLoader(
        dataset, batch_size=Config.BATCH_SIZE, shuffle=False,
        num_workers=Config.NUM_WORKERS, pin_memory=True
    )

    return loader


# ==============================================================================
# 8. 评估逻辑
# ==============================================================================
def evaluate():
    test_loader = load_test_data()
    if test_loader is None:
        return

    print(f"\n>>> Loading model weights from: {Config.MODEL_WEIGHTS_PATH}")
    model = MultimodalCNN1DPredictor(num_scalars=len(Config.SCALAR_COLS)).to(Config.DEVICE)

    try:
        model.load_state_dict(torch.load(Config.MODEL_WEIGHTS_PATH, map_location=Config.DEVICE))
        print(">>> Weights loaded successfully.")
    except FileNotFoundError:
        print("Error: .pth weight file not found!")
        return

    model.eval()

    true_labels = []
    pred_labels = []
    txt_paths_list = []

    print(f"\n>>> Starting inference with Post-Process Factor: {Config.POST_PROCESS_FACTOR} ...")

    with torch.no_grad():
        for seismic, scalars, labels, txt_paths in tqdm(test_loader, desc="Evaluating"):
            seismic = seismic.to(Config.DEVICE)
            scalars = scalars.to(Config.DEVICE)

            # 1. 模型预测 (Raw output, scaled by 1000)
            raw_preds = model(seismic, scalars)

            # 2. 还原物理量级并应用后处理系数
            base_preds = raw_preds.cpu().numpy().flatten() / Config.SCALE_FACTOR
            corrected_preds = base_preds * Config.POST_PROCESS_FACTOR

            true_labels.extend(labels.numpy())
            pred_labels.extend(corrected_preds)
            txt_paths_list.extend(txt_paths)

    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)

    # --- 计算指标 ---
    mae = mean_absolute_error(true_labels, pred_labels)
    mse = mean_squared_error(true_labels, pred_labels)
    rmse = np.sqrt(mse)
    r2 = r2_score(true_labels, pred_labels)

    # 计算百分比误差统计
    relative_errors = np.abs(true_labels - pred_labels) / (np.abs(true_labels) + 1e-9) * 100
    mape = np.mean(relative_errors)

    print("\n" + "=" * 60)
    print(f"1D-CNN Multimodal Model Evaluation Results")
    print(f"(Post-process Factor: x{Config.POST_PROCESS_FACTOR})")
    print("=" * 60)
    print(f"  Samples  : {len(true_labels)}")
    print(f"  R² Score : {r2:.4f}")
    print(f"  MAE      : {mae:.6f} (rad)")
    print(f"  RMSE     : {rmse:.6f} (rad)")
    print(f"  MAPE     : {mape:.2f}%")
    print("=" * 60 + "\n")

    # --- 保存结果 CSV ---
    result_df = pd.DataFrame({
        'TXT_Path': txt_paths_list,
        'True_Drift': true_labels,
        'Pred_Drift': pred_labels,
        'Abs_Error': np.abs(true_labels - pred_labels),
        'Error_Pct': relative_errors
    })
    result_df.to_csv(Config.RESULT_SAVE_PATH, index=False, encoding='utf-8-sig')
    print(f">>> Detailed predictions saved to: {Config.RESULT_SAVE_PATH}")

    # --- 绘图 ---
    plot_results(true_labels, pred_labels, r2, mae, rmse)


# ==============================================================================
# 9. 可视化
# ==============================================================================
def plot_results(y_true, y_pred, r2, mae, rmse):
    plt.figure(figsize=(14, 5))

    # 1. 散点图: 真实值 vs 预测值
    plt.subplot(1, 3, 1)
    plt.scatter(y_true, y_pred, alpha=0.3, s=5, c='blue', label='Predictions')

    # 绘制理想的 y=x 线
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Fit (y=x)')

    plt.title(f'True vs Predicted Drift Ratio\n(R²={r2:.4f})')
    plt.xlabel('True Drift Ratio')
    plt.ylabel('Predicted Drift Ratio')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)

    # 2. 误差分布直方图
    plt.subplot(1, 3, 2)
    errors = y_pred - y_true
    plt.hist(errors, bins=50, color='purple', alpha=0.7, edgecolor='black')
    plt.axvline(x=0, color='r', linestyle='--', linewidth=2)
    plt.title(f'Error Distribution (Pred - True)\nMAE={mae:.6f}, RMSE={rmse:.6f}')
    plt.xlabel('Error Value')
    plt.ylabel('Count')
    plt.grid(True, alpha=0.3)

    # 3. 相对误差分布
    plt.subplot(1, 3, 3)
    rel_errors = np.abs(y_pred - y_true) / (np.abs(y_true) + 1e-9) * 100
    rel_errors_clipped = np.clip(rel_errors, 0, 100)  # 限制显示范围
    plt.hist(rel_errors_clipped, bins=50, color='green', alpha=0.7, edgecolor='black')
    plt.axvline(x=np.median(rel_errors), color='r', linestyle='--', linewidth=2,
                label=f'Median: {np.median(rel_errors):.1f}%')
    plt.title('Relative Error Distribution (%)')
    plt.xlabel('Relative Error (%)')
    plt.ylabel('Count')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图片
    fig_path = Config.RESULT_SAVE_PATH.replace('.csv', '_plot.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f">>> Evaluation plot saved to: {fig_path}")

    plt.show()


# ==============================================================================
# Main
# ==============================================================================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("1D-CNN Multimodal Model Testing Script")
    print("=" * 60 + "\n")

    evaluate()

    print("\n提示: 预测值由模型输出除以1000还原得到。")
    print("例如: 模型输出 5.0，还原后代表 drift ratio 为 0.005 (1/200)。")


