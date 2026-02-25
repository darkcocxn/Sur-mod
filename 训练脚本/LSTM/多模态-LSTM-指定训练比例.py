# -*- coding: utf-8 -*-
"""
多模态结构动力响应预测模型 (LSTM + MLP)
LSTM分支: 读取地震时程txt文件
MLP分支: 物理参数
参考: 5DOFBoucWen_LSTM-s.py 的 LSTM 结构

适配数据集: opensees_surrogate_dataset_6000.csv (仅6000行txt文件)
"""

import os
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ==============================================================================
# 1. 全局配置 (Configuration) - 所有可调参数都在这里
# ==============================================================================
class Config:
    # ---------------------------
    # [A] 路径与数据配置
    # ---------------------------
    # 使用筛选后的6000行数据集
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    CSV_PATH = os.path.join(PROJECT_ROOT, 'CSV-dataset', 'merged_test.csv')
    SAVE_DIR = './pre-model-lstm'
    SCALAR_COLS = ['floor_mass', 'floor_height', 'k_base_1_4', 'Fy_add']
    TXT_COL = 'txt_path'  # 地震时程txt文件路径列名
    LABEL_SCALE = 1000.0  # 标签放大倍数
    DATA_USE_RATIO = 0.5  # 使用数据集的比例 (数据集较大时可调小)
    VAL_SPLIT = 0.2  # 验证集比例
    SEED = 42

    # ---------------------------
    # [B] 训练超参数
    # ---------------------------
    BATCH_SIZE = 32  # 增大batch size以提高训练效率
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5  # L2 正则化系数
    NUM_EPOCHS = 60

    # 学习率调度器参数 (ReduceLROnPlateau)
    SCHEDULER_FACTOR = 0.5  # 学习率衰减因子
    SCHEDULER_PATIENCE = 5  # 容忍多少个epoch不下降

    # 硬件与并发
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0  # Windows下建议设为0

    # ---------------------------
    # [C] 地震时程数据处理
    # ---------------------------
    SEQ_LENGTH = 6000  # 地震时程序列长度 (所有txt文件均为6000行)
    WINDOW_SIZE = 20   # 滑动窗口大小 (参考5DOFBoucWen_LSTM-s.py)
    
    # ---------------------------
    # [D] 模型结构超参数
    # ---------------------------

    # --- Branch 1: LSTM (地震时程分支) ---
    LSTM_INPUT_DIM = 1  # 输入特征维度 (加速度值)
    LSTM_HIDDEN_SIZE = 100  # LSTM隐藏层大小
    LSTM_NUM_LAYERS = 2  # LSTM层数
    LSTM_DROPOUT = 0.2  # LSTM层间Dropout

    # LSTM 投影层 (连接到融合层前)
    LSTM_PROJECTOR_DIM = 256
    LSTM_PROJECTOR_DROPOUT = 0.3

    # --- Branch 2: MLP (物理参数分支) ---
    MLP_HIDDEN_LAYERS = [64, 128]  # MLP的两层隐藏层维度
    MLP_DROPOUT = 0.1

    # --- Fusion Head (融合与回归头) ---
    HEAD_HIDDEN_DIMS = [256, 64]  # 回归头的两层隐藏层维度
    HEAD_DROPOUT = 0.4


# 确保保存目录存在
os.makedirs(Config.SAVE_DIR, exist_ok=True)
print(f"Running on device: {Config.DEVICE}")


# ==============================================================================
# 2. 数据预处理函数
# ==============================================================================
def load_seismic_data(txt_path):
    """
    加载单个地震时程txt文件
    返回: numpy array of shape (seq_length,)
    """
    try:
        data = np.loadtxt(txt_path, dtype=np.float32)
        return data
    except Exception as e:
        print(f"Warning: Error loading {txt_path}: {e}")
        return np.zeros(Config.SEQ_LENGTH, dtype=np.float32)


def generate_windowed_data(seismic_data, window_size):
    """
    将完整地震序列按窗口切分 (参考5DOFBoucWen_LSTM-s.py的Generate_data函数)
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
# 3. 地震时程缓存管理器 (避免重复读取txt文件)
# ==============================================================================
class SeismicDataCache:
    """
    缓存管理器：预加载所有唯一的txt文件，避免重复读取
    对于28万条数据仅需加载240个唯一的txt文件
    """
    def __init__(self, unique_txt_paths, fit_scaler=True, scaler=None):
        self.path_to_idx = {}  # txt路径 -> 缓存索引
        self.scaler = scaler
        
        print(f">>> Loading {len(unique_txt_paths)} unique seismic files...")
        
        # 加载所有唯一的txt文件
        all_seismic = []
        for i, path in enumerate(tqdm(unique_txt_paths, desc="Loading unique txt files")):
            data = load_seismic_data(path)
            all_seismic.append(data)
            self.path_to_idx[path] = i
        
        all_seismic = np.array(all_seismic)  # (num_unique, seq_length)
        
        # 归一化
        if fit_scaler:
            self.scaler = MinMaxScaler(feature_range=(-1, 1))
            all_flat = all_seismic.reshape(-1, 1)
            self.scaler.fit(all_flat)
        
        all_flat = all_seismic.reshape(-1, 1)
        all_scaled = self.scaler.transform(all_flat)
        all_seismic_scaled = all_scaled.reshape(all_seismic.shape)
        
        # 生成窗口化数据
        self.windowed_cache = []
        for seq in all_seismic_scaled:
            windowed = generate_windowed_data(seq, Config.WINDOW_SIZE)
            self.windowed_cache.append(windowed)
        self.windowed_cache = np.array(self.windowed_cache)  # (num_unique, num_windows, window_size, 1)
        
        print(f">>> Cache shape: {self.windowed_cache.shape}")
    
    def get_by_path(self, txt_path):
        """通过路径获取窗口化后的地震数据"""
        idx = self.path_to_idx[txt_path]
        return self.windowed_cache[idx]
    
    def get_scaler(self):
        return self.scaler


# ==============================================================================
# 4. 数据集定义 (Dataset) - 使用缓存
# ==============================================================================
class MultimodalSeismicDataset(Dataset):
    def __init__(self, txt_paths, scalar_data, labels, cache: SeismicDataCache):
        """
        txt_paths: 地震时程txt文件路径列表 (可能有重复)
        scalar_data: 物理参数 (已标准化)
        labels: 标签
        cache: 地震时程数据缓存
        """
        self.txt_paths = txt_paths
        self.scalar_data = torch.tensor(scalar_data, dtype=torch.float32)
        self.labels = torch.tensor(labels * Config.LABEL_SCALE, dtype=torch.float32)
        self.cache = cache
        
        print(f">>> Dataset size: {len(txt_paths)} samples")

    def __len__(self):
        return len(self.txt_paths)

    def __getitem__(self, idx):
        # 从缓存获取地震数据
        seismic = self.cache.get_by_path(self.txt_paths[idx])
        seismic = torch.tensor(seismic, dtype=torch.float32)
        scalars = self.scalar_data[idx]
        label = self.labels[idx]
        return seismic, scalars, label


# ==============================================================================
# 4. LSTM 分支模块
# ==============================================================================
class LSTMBranch(nn.Module):
    """
    LSTM分支：处理地震时程序列
    参考 5DOFBoucWen_LSTM-s.py 的网络结构
    """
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
        
        # 全连接层 (参考原代码 Dense(100))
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
        
        # 取最后时间步: (batch * num_windows, hidden_size)
        out = out[:, -1, :]
        
        # 全连接
        out = self.fc(out)
        out = self.fc_activation(out)
        
        # 重塑回 (batch, num_windows, hidden_size)
        out = out.view(batch_size, num_windows, -1)
        
        # 对所有窗口取平均 (全局池化)
        out = torch.mean(out, dim=1)  # (batch, hidden_size)
        
        return out


# ==============================================================================
# 5. 多模态模型架构 (Multimodal Network with LSTM)
# ==============================================================================
class MultimodalLSTMPredictor(nn.Module):
    def __init__(self, num_scalars):
        super(MultimodalLSTMPredictor, self).__init__()

        # 获取配置参数
        mlp_h = Config.MLP_HIDDEN_LAYERS
        head_h = Config.HEAD_HIDDEN_DIMS

        # ---------------------------
        # 分支 1: LSTM (地震时程特征提取)
        # ---------------------------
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

        # ---------------------------
        # 分支 2: MLP (物理参数特征提取)
        # ---------------------------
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

        # ---------------------------
        # 融合与回归头 (Fusion & Head)
        # ---------------------------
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
        # LSTM 分支处理地震时程
        x_lstm = self.lstm_branch(seismic)
        x_lstm = self.lstm_projector(x_lstm)
        
        # MLP 分支处理标量参数
        x_scalar = self.mlp(scalars)
        
        # 特征融合
        x_fused = torch.cat((x_lstm, x_scalar), dim=1)
        
        # 回归预测
        out = self.head(x_fused)
        return out


# ==============================================================================
# 7. 数据准备流水线 (Pipeline) - 使用缓存优化
# ==============================================================================
def prepare_data():
    print(">>> Loading Data...")
    try:
        df = pd.read_csv(Config.CSV_PATH)
        df = df.dropna().reset_index(drop=True)
    except Exception as e:
        raise RuntimeError(f"Error reading CSV: {e}")

    # 根据 DATA_USE_RATIO 采样数据
    total_samples = len(df)
    if Config.DATA_USE_RATIO < 1.0:
        use_samples = int(total_samples * Config.DATA_USE_RATIO)
        np.random.seed(Config.SEED)
        sampled_indices = np.random.choice(total_samples, size=use_samples, replace=False)
        df = df.iloc[sampled_indices].reset_index(drop=True)
        print(f">>> Using {Config.DATA_USE_RATIO*100:.1f}% of data: {use_samples}/{total_samples} samples")
    else:
        print(f">>> Using 100% of data: {total_samples} samples")

    all_txt_paths = df[Config.TXT_COL].values
    all_labels = df['max_drift_ratio'].values.astype(np.float32)
    raw_scalars = df[Config.SCALAR_COLS].values.astype(np.float32)

    # 获取所有唯一的txt文件路径
    unique_txt_paths = list(set(all_txt_paths))
    print(f">>> Unique txt files: {len(unique_txt_paths)}")

    indices = np.arange(len(df))
    train_idx, val_idx = train_test_split(indices, test_size=Config.VAL_SPLIT, random_state=Config.SEED)

    train_txt_paths = all_txt_paths[train_idx]
    val_txt_paths = all_txt_paths[val_idx]
    train_labels = all_labels[train_idx]
    val_labels = all_labels[val_idx]
    train_scalars_raw = raw_scalars[train_idx]
    val_scalars_raw = raw_scalars[val_idx]

    # 标准化物理参数
    print(f">>> Fitting StandardScaler on training scalars...")
    scalar_scaler = StandardScaler()
    train_scalars_norm = scalar_scaler.fit_transform(train_scalars_raw)
    val_scalars_norm = scalar_scaler.transform(val_scalars_raw)

    scaler_path = os.path.join(Config.SAVE_DIR, 'scalar_scaler.pkl')
    joblib.dump(scalar_scaler, scaler_path)
    print(f">>> Scalar scaler saved to {scaler_path}")

    # 创建地震时程缓存 (仅加载唯一的txt文件)
    seismic_cache = SeismicDataCache(unique_txt_paths, fit_scaler=True)
    
    # 保存地震时程scaler
    seismic_scaler = seismic_cache.get_scaler()
    seismic_scaler_path = os.path.join(Config.SAVE_DIR, 'seismic_scaler.pkl')
    joblib.dump(seismic_scaler, seismic_scaler_path)
    print(f">>> Seismic scaler saved to {seismic_scaler_path}")

    # 创建数据集 (共享缓存)
    train_dataset = MultimodalSeismicDataset(
        train_txt_paths, train_scalars_norm, train_labels, cache=seismic_cache
    )
    val_dataset = MultimodalSeismicDataset(
        val_txt_paths, val_scalars_norm, val_labels, cache=seismic_cache
    )

    train_loader = DataLoader(
        train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True,
        num_workers=Config.NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False,
        num_workers=Config.NUM_WORKERS, pin_memory=True
    )

    return train_loader, val_loader


# ==============================================================================
# 7. 训练循环 (Training Loop)
# ==============================================================================
def train():
    train_loader, val_loader = prepare_data()
    
    # 使用 LSTM 多模态模型
    model = MultimodalLSTMPredictor(num_scalars=len(Config.SCALAR_COLS)).to(Config.DEVICE)
    
    # 打印模型结构
    print("\n>>> Model Architecture:")
    print(model)
    print(f"\n>>> Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f">>> Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

    criterion = nn.MSELoss()
    metric_mae = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=Config.SCHEDULER_FACTOR,
        patience=Config.SCHEDULER_PATIENCE
    )

    history = {'train_loss': [], 'val_loss': [], 'val_mae': []}
    best_val_loss = float('inf')

    print(f"\n>>> Start Training for {Config.NUM_EPOCHS} epochs...")
    start_time = time.time()

    for epoch in range(Config.NUM_EPOCHS):
        # --- Train ---
        model.train()
        train_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{Config.NUM_EPOCHS} [Train]")

        for seismic, scalars, labels in loop:
            seismic = seismic.to(Config.DEVICE)
            scalars = scalars.to(Config.DEVICE)
            labels = labels.to(Config.DEVICE).unsqueeze(1)

            preds = model(seismic, scalars)
            loss = criterion(preds, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * seismic.size(0)
            loop.set_postfix(loss=loss.item())

        epoch_train_loss = train_loss / len(train_loader.dataset)

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        val_mae = 0.0

        with torch.no_grad():
            for seismic, scalars, labels in val_loader:
                seismic = seismic.to(Config.DEVICE)
                scalars = scalars.to(Config.DEVICE)
                labels = labels.to(Config.DEVICE).unsqueeze(1)

                preds = model(seismic, scalars)
                loss = criterion(preds, labels)
                mae = metric_mae(preds, labels)

                val_loss += loss.item() * seismic.size(0)
                val_mae += mae.item() * seismic.size(0)

        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_mae = val_mae / len(val_loader.dataset)

        scheduler.step(epoch_val_loss)

        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['val_mae'].append(epoch_val_mae)

        # 保存最佳模型
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_path = os.path.join(Config.SAVE_DIR, 'best_lstm_multimodal_model.pth')
            torch.save(model.state_dict(), best_model_path)

        current_lr = optimizer.param_groups[0]['lr']
        tqdm.write(
            f"Ep {epoch + 1}: Train MSE: {epoch_train_loss:.4f} | Val MSE: {epoch_val_loss:.4f} | Val MAE: {epoch_val_mae:.4f} | LR: {current_lr:.2e}")

    model_save_path = os.path.join(Config.SAVE_DIR, 'multimodal_lstm_model.pth')
    torch.save(model.state_dict(), model_save_path)
    print(f"\n>>> Training Complete. Model saved to {model_save_path}")
    print(f">>> Best model saved with Val Loss: {best_val_loss:.4f}")
    print(f">>> Total Time: {(time.time() - start_time) / 60:.1f} mins")

    return history


# ==============================================================================
# 8. 可视化 (Visualization)
# ==============================================================================
def plot_results(history):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss (MSE)')
    plt.plot(history['val_loss'], label='Val Loss (MSE)')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(history['val_mae'], label='Val MAE', color='orange')
    plt.title('Validation MAE')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    plt.semilogy(history['train_loss'], label='Train (log)')
    plt.semilogy(history['val_loss'], label='Val (log)')
    plt.title('Loss (Log Scale)')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    fig_path = os.path.join(Config.SAVE_DIR, 'training_curves.png')
    plt.savefig(fig_path, dpi=150)
    print(f">>> Training curves saved to {fig_path}")
    
    plt.show()


# ==============================================================================
# Main
# ==============================================================================
if __name__ == '__main__':
    train_history = train()
    plot_results(train_history)
    print("\n提示: 预测值已放大1000倍。")
    print("例如: 模型输出 5.0，实际代表 drift ratio 为 0.005 (1/200)。")
