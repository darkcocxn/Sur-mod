# -*- coding: utf-8 -*-
"""
多模态结构动力响应预测模型 (1D-CNN + MLP)
时序分支: 使用1D卷积处理地震时程txt文件 (替代LSTM)
物理参数分支: MLP

适配数据集: opensees_surrogate_dataset_6000.csv (仅6000行txt文件)
"""

import os
import time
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
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    CSV_PATH = os.path.join(PROJECT_ROOT, 'CSV-dataset', 'opensees_surrogate_dataset_02-21-123.csv')
    SAVE_DIR = './pre-model-1dcnn'
    SCALAR_COLS = ['floor_mass', 'floor_height', 'k_base_1_4', 'Fy_add']
    TXT_COL = 'txt_path'
    LABEL_SCALE = 1000.0
    DATA_USE_RATIO = 0.1
    VAL_SPLIT = 0.2
    SEED = 42

    # ---------------------------
    # [B] 训练超参数
    # ---------------------------
    BATCH_SIZE = 128
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    NUM_EPOCHS = 60

    SCHEDULER_FACTOR = 0.5
    SCHEDULER_PATIENCE = 5

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0

    # ---------------------------
    # [C] 地震时程数据处理
    # ---------------------------
    SEQ_LENGTH = 6000

    # ---------------------------
    # [D] 模型结构超参数
    # ---------------------------

    # --- Branch 1: 1D-CNN (地震时程分支) ---
    CNN1D_CHANNELS = [32, 64, 128, 256]  # 4层1D卷积的通道数
    CNN1D_KERNEL_SIZE = 7   # 卷积核大小
    CNN1D_POOL_SIZE = 4     # 池化大小
    CNN1D_DROPOUT = 0.2
    CNN1D_OUTPUT_DIM = 256  # 最终投影维度

    # --- Branch 2: MLP (物理参数分支) ---
    SCALAR_MLP_LAYERS = [64, 128]
    SCALAR_MLP_DROPOUT = 0.1

    # --- Fusion Head (融合与回归头) ---
    HEAD_HIDDEN_DIMS = [256, 64]
    HEAD_DROPOUT = 0.4


os.makedirs(Config.SAVE_DIR, exist_ok=True)
print(f"Running on device: {Config.DEVICE}")


# ==============================================================================
# 2. 数据预处理函数
# ==============================================================================
def load_seismic_data(txt_path):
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
    def __init__(self, unique_txt_paths, fit_scaler=True, scaler=None):
        self.path_to_idx = {}
        self.scaler = scaler
        
        print(f">>> Loading {len(unique_txt_paths)} unique seismic files...")
        
        all_seismic = []
        for i, path in enumerate(tqdm(unique_txt_paths, desc="Loading unique txt files")):
            data = load_seismic_data(path)
            all_seismic.append(data)
            self.path_to_idx[path] = i
        
        all_seismic = np.array(all_seismic)
        
        if fit_scaler:
            self.scaler = MinMaxScaler(feature_range=(-1, 1))
            all_flat = all_seismic.reshape(-1, 1)
            self.scaler.fit(all_flat)
        
        all_flat = all_seismic.reshape(-1, 1)
        all_scaled = self.scaler.transform(all_flat)
        self.seismic_cache = all_scaled.reshape(all_seismic.shape)
        
        print(f">>> Cache shape: {self.seismic_cache.shape}")
    
    def get_by_path(self, txt_path):
        idx = self.path_to_idx[txt_path]
        return self.seismic_cache[idx]
    
    def get_scaler(self):
        return self.scaler


# ==============================================================================
# 4. 数据集定义 (Dataset)
# ==============================================================================
class MultimodalSeismicDataset(Dataset):
    def __init__(self, txt_paths, scalar_data, labels, cache: SeismicDataCache):
        self.txt_paths = txt_paths
        self.scalar_data = torch.tensor(scalar_data, dtype=torch.float32)
        self.labels = torch.tensor(labels * Config.LABEL_SCALE, dtype=torch.float32)
        self.cache = cache
        print(f">>> Dataset size: {len(txt_paths)} samples")

    def __len__(self):
        return len(self.txt_paths)

    def __getitem__(self, idx):
        seismic = self.cache.get_by_path(self.txt_paths[idx])
        seismic = torch.tensor(seismic, dtype=torch.float32).unsqueeze(0)  # (1, 6000) for Conv1d
        scalars = self.scalar_data[idx]
        label = self.labels[idx]
        return seismic, scalars, label


# ==============================================================================
# 5. 1D-CNN 分支模块
# ==============================================================================
class Seismic1DCNNBranch(nn.Module):
    """
    1D卷积分支：处理6000维地震时程序列
    使用多层1D卷积提取时序特征
    """
    def __init__(self):
        super(Seismic1DCNNBranch, self).__init__()
        
        channels = Config.CNN1D_CHANNELS
        kernel_size = Config.CNN1D_KERNEL_SIZE
        pool_size = Config.CNN1D_POOL_SIZE
        dropout = Config.CNN1D_DROPOUT
        
        # 1D卷积层
        layers = []
        in_channels = 1  # 输入通道数 (单通道时序信号)
        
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
        
        # 计算CNN输出尺寸
        # 6000 -> /4 -> /4 -> /4 -> /4 = 6000 / 256 = 23 (约)
        # 实际: floor(6000 / 4^4) = floor(6000/256) = 23
        self.flatten = nn.Flatten()
        
        # 动态计算展平后维度
        with torch.no_grad():
            dummy = torch.zeros(1, 1, Config.SEQ_LENGTH)
            dummy_out = self.cnn(dummy)
            self.flat_dim = dummy_out.numel()
        
        # 投影层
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
# 6. 多模态模型架构 (1D-CNN + MLP)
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
# 7. 数据准备流水线
# ==============================================================================
def prepare_data():
    print(">>> Loading Data...")
    try:
        df = pd.read_csv(Config.CSV_PATH)
        df = df.dropna().reset_index(drop=True)
    except Exception as e:
        raise RuntimeError(f"Error reading CSV: {e}")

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

    print(f">>> Fitting StandardScaler on training scalars...")
    scalar_scaler = StandardScaler()
    train_scalars_norm = scalar_scaler.fit_transform(train_scalars_raw)
    val_scalars_norm = scalar_scaler.transform(val_scalars_raw)

    scaler_path = os.path.join(Config.SAVE_DIR, 'scalar_scaler.pkl')
    joblib.dump(scalar_scaler, scaler_path)
    print(f">>> Scalar scaler saved to {scaler_path}")

    seismic_cache = SeismicDataCache(unique_txt_paths, fit_scaler=True)
    
    seismic_scaler = seismic_cache.get_scaler()
    seismic_scaler_path = os.path.join(Config.SAVE_DIR, 'seismic_scaler.pkl')
    joblib.dump(seismic_scaler, seismic_scaler_path)
    print(f">>> Seismic scaler saved to {seismic_scaler_path}")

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
# 8. 训练循环
# ==============================================================================
def train():
    train_loader, val_loader = prepare_data()
    
    model = MultimodalCNN1DPredictor(num_scalars=len(Config.SCALAR_COLS)).to(Config.DEVICE)
    
    print("\n>>> Model Architecture:")
    print(model)
    print(f"\n>>> Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f">>> Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

    criterion = nn.MSELoss()
    metric_mae = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=Config.SCHEDULER_FACTOR, patience=Config.SCHEDULER_PATIENCE
    )

    history = {'train_loss': [], 'val_loss': [], 'val_mae': []}
    best_val_loss = float('inf')

    print(f"\n>>> Start Training for {Config.NUM_EPOCHS} epochs...")
    start_time = time.time()

    for epoch in range(Config.NUM_EPOCHS):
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

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_path = os.path.join(Config.SAVE_DIR, 'best_1dcnn_model.pth')
            torch.save(model.state_dict(), best_model_path)

        current_lr = optimizer.param_groups[0]['lr']
        tqdm.write(
            f"Ep {epoch + 1}: Train MSE: {epoch_train_loss:.4f} | Val MSE: {epoch_val_loss:.4f} | Val MAE: {epoch_val_mae:.4f} | LR: {current_lr:.2e}")

    model_save_path = os.path.join(Config.SAVE_DIR, 'multimodal_1dcnn_model.pth')
    torch.save(model.state_dict(), model_save_path)
    print(f"\n>>> Training Complete. Model saved to {model_save_path}")
    print(f">>> Best model saved with Val Loss: {best_val_loss:.4f}")
    print(f">>> Total Time: {(time.time() - start_time) / 60:.1f} mins")

    return history


# ==============================================================================
# 9. 可视化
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
