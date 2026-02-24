# -*- coding: utf-8 -*-
"""
多模态模型测试脚本 (LSTM + MLP Evaluation)
参考: 多模态测试后处理.py
适配: 多模态-LSTM-指定训练比例.py 训练的模型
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
    MODEL_WEIGHTS_PATH = r'X:\pyproject\Sur-Mod\训练脚本\LSTM\pre-model-lstm\best_lstm_multimodal_model.pth'
    SCALAR_SCALER_PATH = r'X:\pyproject\Sur-Mod\训练脚本\LSTM\pre-model-lstm\scalar_scaler.pkl'
    SEISMIC_SCALER_PATH = r'X:\pyproject\Sur-Mod\训练脚本\LSTM\pre-model-lstm\seismic_scaler.pkl'
    RESULT_SAVE_PATH = r'lstm_test_results.csv'

    # --- 物理参数列名 (与训练脚本一致) ---
    SCALAR_COLS = ['floor_mass', 'floor_height', 'k_base_1_4', 'Fy_add']
    TXT_COL = 'txt_path'

    # --- 关键参数 ---
    SCALE_FACTOR = 1000.0  # 训练时的标签放大倍数 (LABEL_SCALE)

    # 【后处理修正系数】所有预测结果在还原后，都会再乘以这个数
    POST_PROCESS_FACTOR = 1.0  # 默认1.0，可根据需要调整

    # --- 地震时程数据 ---
    SEQ_LENGTH = 6000
    WINDOW_SIZE = 20  # 滑动窗口大小 (与训练脚本一致)

    # --- 模型结构超参数 (必须与训练脚本 Config 完全一致!) ---
    LSTM_INPUT_DIM = 1
    LSTM_HIDDEN_SIZE = 100
    LSTM_NUM_LAYERS = 2
    LSTM_DROPOUT = 0.2
    LSTM_PROJECTOR_DIM = 256
    LSTM_PROJECTOR_DROPOUT = 0.3

    MLP_HIDDEN_LAYERS = [64, 128]
    MLP_DROPOUT = 0.1

    HEAD_HIDDEN_DIMS = [256, 64]
    HEAD_DROPOUT = 0.4

    BATCH_SIZE = 32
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


def generate_windowed_data(seismic_data, window_size):
    """
    将完整地震序列按窗口切分
    输入: seismic_data shape (seq_length,)
    输出: shape (num_windows, window_size, 1)
    """
    num_windows = len(seismic_data) // window_size
    windowed = []
    for i in range(num_windows):
        window = seismic_data[i * window_size:(i + 1) * window_size]
        windowed.append(window)
    windowed = np.array(windowed)  # (num_windows, window_size)
    windowed = windowed[:, :, np.newaxis]  # (num_windows, window_size, 1)
    return windowed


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
        all_seismic_scaled = all_scaled.reshape(all_seismic.shape)

        # 生成窗口化数据
        self.windowed_cache = []
        for seq in all_seismic_scaled:
            windowed = generate_windowed_data(seq, Config.WINDOW_SIZE)
            self.windowed_cache.append(windowed)
        self.windowed_cache = np.array(self.windowed_cache)

        print(f">>> Cache shape: {self.windowed_cache.shape}")

    def get_by_path(self, txt_path):
        idx = self.path_to_idx[txt_path]
        return self.windowed_cache[idx]


# ==============================================================================
# 4. 数据集定义
# ==============================================================================
class TestDataset(Dataset):
    def __init__(self, txt_paths, scalar_data, labels, cache: SeismicDataCache):
        self.txt_paths = txt_paths
        self.scalar_data = torch.tensor(scalar_data, dtype=torch.float32)
        self.labels = labels
        self.cache = cache
        print(f">>> Test dataset size: {len(txt_paths)} samples")

    def __len__(self):
        return len(self.txt_paths)

    def __getitem__(self, idx):
        seismic = self.cache.get_by_path(self.txt_paths[idx])
        seismic = torch.tensor(seismic, dtype=torch.float32)  # (num_windows, window_size, 1)
        scalars = self.scalar_data[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        txt_path = self.txt_paths[idx]
        return seismic, scalars, label, txt_path


# ==============================================================================
# 5. LSTM 分支模块 (与训练脚本保持一致)
# ==============================================================================
class LSTMBranch(nn.Module):
    """LSTM分支：处理地震时程序列"""
    def __init__(self, input_dim, hidden_size, num_layers, dropout=0.2):
        super(LSTMBranch, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM 层
        self.lstm1 = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )
        self.activation1 = nn.ReLU()

        self.lstm2 = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )
        self.activation2 = nn.ReLU()

        # 全连接层
        self.fc = nn.Linear(hidden_size, hidden_size)
        self.fc_activation = nn.ReLU()

    def forward(self, x):
        """
        x: (batch, num_windows, window_size, input_dim)
        输出: (batch, hidden_size)
        """
        batch_size, num_windows, window_size, input_dim = x.shape

        # 重塑为 (batch * num_windows, window_size, input_dim)
        x = x.view(batch_size * num_windows, window_size, input_dim)

        # 第一层 LSTM
        out, _ = self.lstm1(x)
        out = self.activation1(out)

        # 第二层 LSTM
        out, _ = self.lstm2(out)
        out = self.activation2(out)

        # 取最后时间步
        out = out[:, -1, :]

        # 全连接
        out = self.fc(out)
        out = self.fc_activation(out)

        # 重塑回 (batch, num_windows, hidden_size)
        out = out.view(batch_size, num_windows, -1)

        # 对所有窗口取平均
        out = torch.mean(out, dim=1)

        return out


# ==============================================================================
# 6. 多模态模型架构 (与训练脚本保持一致)
# ==============================================================================
class MultimodalLSTMPredictor(nn.Module):
    def __init__(self, num_scalars):
        super(MultimodalLSTMPredictor, self).__init__()

        mlp_h = Config.MLP_HIDDEN_LAYERS
        head_h = Config.HEAD_HIDDEN_DIMS

        # 分支 1: LSTM (地震时程特征提取)
        self.lstm_branch = LSTMBranch(
            input_dim=Config.LSTM_INPUT_DIM,
            hidden_size=Config.LSTM_HIDDEN_SIZE,
            num_layers=Config.LSTM_NUM_LAYERS,
            dropout=Config.LSTM_DROPOUT
        )

        self.lstm_projector = nn.Sequential(
            nn.Linear(Config.LSTM_HIDDEN_SIZE, Config.LSTM_PROJECTOR_DIM),
            nn.ReLU(),
            nn.Dropout(Config.LSTM_PROJECTOR_DROPOUT)
        )

        # 分支 2: MLP (物理参数特征提取)
        self.mlp = nn.Sequential(
            nn.Linear(num_scalars, mlp_h[0]),
            nn.BatchNorm1d(mlp_h[0]),
            nn.ReLU(),
            nn.Linear(mlp_h[0], mlp_h[1]),
            nn.BatchNorm1d(mlp_h[1]),
            nn.ReLU(),
            nn.Dropout(Config.MLP_DROPOUT)
        )
        self.mlp_out_dim = mlp_h[1]

        # 融合与回归头
        fusion_dim = Config.LSTM_PROJECTOR_DIM + self.mlp_out_dim

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, head_h[0]),
            nn.ReLU(),
            nn.Dropout(Config.HEAD_DROPOUT),
            nn.Linear(head_h[0], head_h[1]),
            nn.ReLU(),
            nn.Linear(head_h[1], 1)
        )

    def forward(self, seismic, scalars):
        x_lstm = self.lstm_branch(seismic)
        x_lstm = self.lstm_projector(x_lstm)
        x_scalar = self.mlp(scalars)
        x_fused = torch.cat((x_lstm, x_scalar), dim=1)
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
    model = MultimodalLSTMPredictor(num_scalars=len(Config.SCALAR_COLS)).to(Config.DEVICE)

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
    print(f"LSTM Multimodal Model Evaluation Results")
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
    rel_errors_clipped = np.clip(rel_errors, 0, 100)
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
    print("LSTM Multimodal Model Testing Script")
    print("=" * 60 + "\n")

    evaluate()

    print("\n提示: 预测值由模型输出除以1000还原得到。")
    print("例如: 模型输出 5.0，还原后代表 drift ratio 为 0.005 (1/200)。")

