# -*- coding: utf-8 -*-
"""
多模态结构动力响应预测模型 (CNN + MLP)
重构版: 所有超参数集中管理，方便调试
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms


# ==============================================================================
# 1. 全局配置 (Configuration) - 所有可调参数都在这里
# ==============================================================================
class Config:
    # ---------------------------
    # [A] 路径与数据配置
    # ---------------------------
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    CSV_PATH = os.path.join(PROJECT_ROOT, 'CSV-dataset', 'merged_train_path_fixed.csv')
    WAVELET_IMAGE_DIR = os.path.join(PROJECT_ROOT, 'Raw data file', 'Scalogram', '6000-1')  # 小波图绘制脚本的输出目录
    SAVE_DIR = './pre-model-2dcnn'
    SCALAR_COLS = ['floor_mass', 'floor_height', 'k_base_1_4', 'Fy_add']
    LABEL_SCALE = 1000.0  # 标签放大倍数
    DATA_USE_RATIO = 0.5  # 使用数据集的比例 (0.0-1.0), 例如 0.5 表示使用50%的数据
    VAL_SPLIT = 0.2  # 验证集比例 (从选取的数据中划分)
    SEED = 42

    # ---------------------------
    # [B] 训练超参数
    # ---------------------------
    IMAGE_SIZE = (128, 128)  # 从256降到128，速度提升约4倍，小波图信息损失很小
    BATCH_SIZE = 64  # 加大batch size，提升GPU利用率
    LEARNING_RATE = 2e-4  # 配合更大batch适当提高学习率
    WEIGHT_DECAY = 1e-5  # L2 正则化系数
    NUM_EPOCHS = 60

    # 学习率调度器参数 (ReduceLROnPlateau)
    SCHEDULER_FACTOR = 0.5  # 学习率衰减因子
    SCHEDULER_PATIENCE = 5  # 容忍多少个epoch不下降

    # Early Stopping
    EARLY_STOPPING_PATIENCE = 10  # 验证集连续多少个epoch无改善则停止

    # 混合精度训练
    USE_AMP = True  # 启用自动混合精度，GPU训练速度接近翻倍

    # 图片缓存
    CACHE_IMAGES = True  # 将图片预加载到内存，避免每个epoch重复读磁盘

    # 硬件与并发
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 4  # 提升数据加载并行度

    # ---------------------------
    # [C] 模型结构超参数 (核心修改处)
    # ---------------------------

    # --- Branch 1: CNN (图像分支) ---
    CNN_CHANNELS = [32, 64, 128]  # 三层卷积的通道数
    CNN_DROPOUT = 0.2  # 卷积层后的Dropout
    CNN_POOL_OUTPUT = (4, 4)  # 从8x8降到4x4，配合128输入足够

    # CNN 投影层 (连接到融合层前)
    CNN_PROJECTOR_DIM = 256
    CNN_PROJECTOR_DROPOUT = 0.3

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
# 2. 数据集定义 (Dataset)
# ==============================================================================
class MultimodalDataset(Dataset):
    def __init__(self, image_paths, scalar_data, labels, transform=None):
        self.image_paths = image_paths
        self.scalar_data = torch.tensor(scalar_data, dtype=torch.float32)
        self.labels = torch.tensor(labels * Config.LABEL_SCALE, dtype=torch.float32)
        self.transform = transform
        self._path_cache = {}  # 按路径去重缓存，约240张图而非数十万条

        if Config.CACHE_IMAGES:
            unique_paths = set(image_paths)
            print(f">>> Pre-loading {len(unique_paths)} unique images into memory (total rows: {len(image_paths)})...")
            for p in tqdm(unique_paths, desc="Caching images"):
                try:
                    img = Image.open(p).convert('RGB')
                    if self.transform:
                        img = self.transform(img)
                    self._path_cache[p] = img
                except Exception as e:
                    print(f"Warning: Error loading image {p}, using black image. Error: {e}")
                    black = Image.new('RGB', Config.IMAGE_SIZE, (0, 0, 0))
                    if self.transform:
                        black = self.transform(black)
                    self._path_cache[p] = black
            print(f">>> Image caching complete.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        if img_path in self._path_cache:
            image = self._path_cache[img_path]
        else:
            try:
                image = Image.open(img_path).convert('RGB')
            except Exception as e:
                print(f"Warning: Error loading image {img_path}, using black image. Error: {e}")
                image = Image.new('RGB', Config.IMAGE_SIZE, (0, 0, 0))
            if self.transform:
                image = self.transform(image)

        scalars = self.scalar_data[idx]
        label = self.labels[idx]

        return image, scalars, label


# ==============================================================================
# 3. 多模态模型架构 (Multimodal Network)
# ==============================================================================
class MultimodalPredictor(nn.Module):
    def __init__(self, num_scalars):
        super(MultimodalPredictor, self).__init__()

        # 获取配置参数以简化代码
        c_ch = Config.CNN_CHANNELS
        mlp_h = Config.MLP_HIDDEN_LAYERS
        head_h = Config.HEAD_HIDDEN_DIMS

        # ---------------------------
        # 分支 1: CNN (图像特征提取)
        # ---------------------------
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(3, c_ch[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(c_ch[0]),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # /2
            nn.Dropout(Config.CNN_DROPOUT),

            # Block 2
            nn.Conv2d(c_ch[0], c_ch[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(c_ch[1]),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # /2
            nn.Dropout(Config.CNN_DROPOUT),

            # Block 3
            nn.Conv2d(c_ch[1], c_ch[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(c_ch[2]),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # /2
            nn.Dropout(Config.CNN_DROPOUT),

            # 自适应池化，使输出尺寸固定，不依赖输入图像大小
            nn.AdaptiveAvgPool2d(Config.CNN_POOL_OUTPUT),

            # Flatten
            nn.Flatten()
        )

        # CNN输出维度: 最终通道数 * 池化输出宽 * 池化输出高
        pool_h, pool_w = Config.CNN_POOL_OUTPUT
        self.cnn_out_dim = c_ch[2] * pool_h * pool_w

        self.cnn_projector = nn.Sequential(
            nn.Linear(self.cnn_out_dim, Config.CNN_PROJECTOR_DIM),
            nn.ReLU(),
            nn.Dropout(Config.CNN_PROJECTOR_DROPOUT)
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
        fusion_dim = Config.CNN_PROJECTOR_DIM + self.mlp_out_dim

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
# 4. 数据准备流水线 (Pipeline)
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

    all_paths = df['image_path'].values
    # 将CSV中的image_path重映射到小波图绘制脚本的输出目录
    all_paths = np.array([
        os.path.normpath(os.path.join(Config.WAVELET_IMAGE_DIR, os.path.basename(p)))
        for p in all_paths
    ])
    all_labels = df['max_drift_ratio'].values.astype(np.float32)
    raw_scalars = df[Config.SCALAR_COLS].values.astype(np.float32)

    indices = np.arange(len(df))
    train_idx, val_idx = train_test_split(indices, test_size=Config.VAL_SPLIT, random_state=Config.SEED)

    train_paths = all_paths[train_idx]
    val_paths = all_paths[val_idx]
    train_labels = all_labels[train_idx]
    val_labels = all_labels[val_idx]
    train_scalars_raw = raw_scalars[train_idx]
    val_scalars_raw = raw_scalars[val_idx]

    print(f">>> Fitting StandardScaler on training scalars...")
    scaler = StandardScaler()
    train_scalars_norm = scaler.fit_transform(train_scalars_raw)
    val_scalars_norm = scaler.transform(val_scalars_raw)

    scaler_path = os.path.join(Config.SAVE_DIR, 'scalar_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f">>> Scaler saved to {scaler_path}")

    data_transform = transforms.Compose([
        transforms.Resize(Config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = MultimodalDataset(train_paths, train_scalars_norm, train_labels, transform=data_transform)
    val_dataset = MultimodalDataset(val_paths, val_scalars_norm, val_labels, transform=data_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True,
        num_workers=Config.NUM_WORKERS, pin_memory=True,
        persistent_workers=(Config.NUM_WORKERS > 0)
    )
    val_loader = DataLoader(
        val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False,
        num_workers=Config.NUM_WORKERS, pin_memory=True,
        persistent_workers=(Config.NUM_WORKERS > 0)
    )

    return train_loader, val_loader


# ==============================================================================
# 5. 训练循环 (Training Loop)
# ==============================================================================
def train():
    train_loader, val_loader = prepare_data()
    model = MultimodalPredictor(num_scalars=len(Config.SCALAR_COLS)).to(Config.DEVICE)

    criterion = nn.MSELoss()
    metric_mae = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)

    # 使用 Config 中的参数配置调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=Config.SCHEDULER_FACTOR,
        patience=Config.SCHEDULER_PATIENCE
    )

    # 混合精度训练
    scaler = GradScaler(enabled=Config.USE_AMP)

    # Early Stopping 状态
    best_val_loss = float('inf')
    patience_counter = 0

    history = {'train_loss': [], 'val_loss': [], 'val_mae': []}

    print(f"\n>>> Start Training for {Config.NUM_EPOCHS} epochs...")
    print(f"    AMP: {'ON' if Config.USE_AMP else 'OFF'} | Early Stopping patience: {Config.EARLY_STOPPING_PATIENCE}")
    start_time = time.time()

    for epoch in range(Config.NUM_EPOCHS):
        # --- Train ---
        model.train()
        train_loss = 0.0
        train_mae = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{Config.NUM_EPOCHS} [Train]")

        for imgs, scalars, labels in loop:
            imgs = imgs.to(Config.DEVICE, non_blocking=True)
            scalars = scalars.to(Config.DEVICE, non_blocking=True)
            labels = labels.to(Config.DEVICE, non_blocking=True).unsqueeze(1)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=Config.USE_AMP):
                preds = model(imgs, scalars)
                loss = criterion(preds, labels)
                mae = metric_mae(preds, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * imgs.size(0)
            train_mae += mae.item() * imgs.size(0)
            loop.set_postfix(loss=loss.item(), mae=mae.item())

        epoch_train_loss = train_loss / len(train_loader.dataset)

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        val_mae = 0.0

        with torch.no_grad():
            for imgs, scalars, labels in val_loader:
                imgs = imgs.to(Config.DEVICE, non_blocking=True)
                scalars = scalars.to(Config.DEVICE, non_blocking=True)
                labels = labels.to(Config.DEVICE, non_blocking=True).unsqueeze(1)

                with autocast(enabled=Config.USE_AMP):
                    preds = model(imgs, scalars)
                    loss = criterion(preds, labels)
                    mae = metric_mae(preds, labels)

                val_loss += loss.item() * imgs.size(0)
                val_mae += mae.item() * imgs.size(0)

        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_mae = val_mae / len(val_loader.dataset)

        scheduler.step(epoch_val_loss)

        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['val_mae'].append(epoch_val_mae)

        current_lr = optimizer.param_groups[0]['lr']
        tqdm.write(
            f"Summary Ep {epoch + 1}: Train MSE: {epoch_train_loss:.4f} | Val MSE: {epoch_val_loss:.4f} | Val MAE: {epoch_val_mae:.4f} | LR: {current_lr:.2e}")

        # --- Early Stopping & Best Model ---
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            model_save_path = os.path.join(Config.SAVE_DIR, 'multimodal_drift_model.pth')
            torch.save(model.state_dict(), model_save_path)
            tqdm.write(f"  >> Best model saved (Val MSE: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= Config.EARLY_STOPPING_PATIENCE:
                tqdm.write(f"\n>>> Early Stopping at epoch {epoch + 1} (no improvement for {Config.EARLY_STOPPING_PATIENCE} epochs)")
                break

    print(f"\n>>> Training Complete. Best Val MSE: {best_val_loss:.4f}")
    print(f">>> Total Time: {(time.time() - start_time) / 60:.1f} mins")

    return history


# ==============================================================================
# 6. 可视化 (Visualization)
# ==============================================================================
def plot_results(history):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss (MSE)')
    plt.plot(history['val_loss'], label='Val Loss (MSE)')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history['val_mae'], label='Val MAE', color='orange')
    plt.title('Validation Mean Absolute Error')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ==============================================================================
# Main
# ==============================================================================
if __name__ == '__main__':
    train_history = train()
    plot_results(train_history)
    print(R"\n提示: 预测值已放大1000倍。")
    print("例如: 模型输出 5.0，实际代表 drift ratio 为 0.005 (1/200)。")