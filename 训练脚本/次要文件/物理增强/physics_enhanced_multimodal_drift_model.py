# -*- coding: utf-8 -*-
"""
物理增强多模态结构动力响应预测模型 (Physics-Guided CNN + MLP)

在原始“图像(CNN)+物理参数(MLP)→最大层间位移角(max drift ratio)”回归框架上，加入两类“物理增强”机制：

1) 物理特征基线 (Physics Feature Baseline)
   - 从原始物理参数中构造可解释、可微的力学特征（例如：等效周期 T≈2π√(m/k)、屈服位移比 δy/h≈(Fy/k)/h 等）
   - 使用一个轻量可学习模块拟合“物理基线预测 y_phys”
   - 最终预测采用残差学习：y = softplus(y_phys + y_res)  (y_res 由深度网络学习剩余复杂性)

2) 物理一致性正则 (Physics-consistency Regularization)
   - 残差幅度正则：鼓励网络在“物理基线”附近微调（提高可解释性与泛化）
   - 单调性约束正则：通过对预测对物理输入的梯度施加符号约束（例如 k↑ → drift↓）
     这种“以物理规律为先验”的方法属于 Physics-guided / Theory-guided 学习范式，
     与 PINNs（直接把 PDE/ODE 残差纳入损失）同属“物理增强”大类，但更适配本数据集仅有标量参数+图像标签的场景。

注意：
- 单调性约束是“软约束”（正则项），不保证所有地震波、所有强非线性状态下都严格成立；
  建议从较小权重开始（Config.LAMBDA_MONO），必要时可关闭。
"""

import os
import time
import math
import joblib
import random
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
from torchvision import transforms


# ==============================================================================
# 1. 全局配置 (Configuration)
# ==============================================================================
class Config:
    # ---------------------------
    # [A] 路径与数据配置
    # ---------------------------
    CSV_PATH = r'X:\pyproject\Sur-Mod\CSV\opensees_surrogate_dataset_11-30-2.csv'
    SAVE_DIR = './checkpoints_phys_enhanced'
    SCALAR_COLS = ['floor_mass', 'floor_height', 'k_base_1_4', 'Fy_add']

    LABEL_SCALE = 1000.0   # 标签放大倍数（保持与你原脚本一致）
    VAL_SPLIT = 0.2
    SEED = 42

    # ---------------------------
    # [B] 训练超参数
    # ---------------------------
    IMAGE_SIZE = (128, 128)
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    NUM_EPOCHS = 60

    # 学习率调度器参数 (ReduceLROnPlateau)
    SCHEDULER_FACTOR = 0.5
    SCHEDULER_PATIENCE = 5

    # 硬件与并发
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 4

    # ---------------------------
    # [C] 深度网络结构超参数
    # ---------------------------
    # CNN
    CNN_CHANNELS = [32, 64, 128]
    CNN_DROPOUT = 0.2
    CNN_PROJECTOR_DIM = 256
    CNN_PROJECTOR_DROPOUT = 0.3

    # MLP（物理参数分支，输入为“标准化后的物理参数”）
    MLP_HIDDEN_LAYERS = [64, 128]
    MLP_DROPOUT = 0.1

    # 回归头（学习残差 y_res）
    HEAD_HIDDEN_DIMS = [256, 64]
    HEAD_DROPOUT = 0.4

    # ---------------------------
    # [D] 物理增强相关超参数
    # ---------------------------
    # (1) 物理特征基线模块容量
    PHYS_BASE_HIDDEN = [32, 32]  # 小一点即可
    PHYS_BASE_DROPOUT = 0.1

    # (2) 物理一致性正则权重
    LAMBDA_RESIDUAL = 1e-3       # 残差幅度正则：越大越“贴近物理基线”
    LAMBDA_MONO = 1e-2           # 单调性软约束：建议从 1e-3~1e-2 起步

    # 期望单调性：+1 表示“增大→预测增大”，-1 表示“增大→预测减小”
    # 你可以根据结构体系/参数含义调整这四个符号
    MONO_CONSTRAINTS = {
        'floor_mass': +1,     # m↑ → drift↑ (通常需求更大)
        'floor_height': +1,   # h↑ → drift↑ (位移放大/柔度效应)
        'k_base_1_4': -1,     # k↑ → drift↓
        'Fy_add': -1          # Fy↑ → drift↓（更强的屈服承载能力通常减小漂移需求）
    }

    # 是否强制输出为正（层间位移角 >= 0）
    ENFORCE_POSITIVE_OUTPUT = True


os.makedirs(Config.SAVE_DIR, exist_ok=True)
print(f"Running on device: {Config.DEVICE}")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 2. 数据集定义 (Dataset)
# ==============================================================================
class MultimodalDataset(Dataset):
    """
    返回:
      image: Tensor [3,H,W]
      scalars_raw: Tensor [num_scalars] (未标准化，保留物理量尺度用于物理基线与物理正则)
      label: Tensor [1]
    """
    def __init__(self, image_paths, scalar_raw, labels, transform=None):
        self.image_paths = image_paths
        self.scalar_raw = torch.tensor(scalar_raw, dtype=torch.float32)
        self.labels = torch.tensor(labels * Config.LABEL_SCALE, dtype=torch.float32)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Error loading image {img_path}, using black image. Error: {e}")
            image = Image.new('RGB', Config.IMAGE_SIZE, (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        scalars_raw = self.scalar_raw[idx]
        label = self.labels[idx]
        return image, scalars_raw, label


# ==============================================================================
# 3. 物理特征基线模块 (Physics Feature Baseline)
# ==============================================================================
class PhysicsFeatureBaseline(nn.Module):
    """
    y_phys = g( φ(x_raw) )

    φ(x_raw) 是由力学启发构造的一组“可解释 + 可微”的特征。
    这里用一个轻量 MLP 学习映射，既保留可解释性，又能适度拟合非线性。
    """
    def __init__(self, hidden_dims, dropout=0.0):
        super().__init__()
        layers = []
        in_dim = 6  # 下面构造 6 个 physics features
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            if dropout and dropout > 0:
                layers += [nn.Dropout(dropout)]
            in_dim = h
        layers += [nn.Linear(in_dim, 1)]
        self.net = nn.Sequential(*layers)

    @staticmethod
    def build_features(x_raw: torch.Tensor) -> torch.Tensor:
        """
        x_raw: [B,4] = [m, h, k, Fy]
        返回: [B,6] physics features
        """
        eps = 1e-6
        m = x_raw[:, 0].clamp_min(eps)
        h = x_raw[:, 1].clamp_min(eps)
        k = x_raw[:, 2].clamp_min(eps)
        Fy = x_raw[:, 3].clamp_min(eps)

        # 等效单自由度启发：T ~ 2π√(m/k)
        T = 2.0 * math.pi * torch.sqrt(m / (k + eps))

        # 柔度/质量比：m/k（与位移需求相关）
        mk = m / (k + eps)

        # 屈服位移（近似）: δy ~ Fy/k；屈服漂移比：δy/h
        dy_over_h = (Fy / (k + eps)) / (h + eps)

        # 强度相对需求的“倒数”特征：k*h/Fy（Fy 越大该项越小）
        kh_over_Fy = (k * h) / (Fy + eps)

        # 对数/缩放以改善数值范围
        feats = torch.stack([
            torch.log1p(T),
            torch.log1p(h),
            torch.log1p(m),
            torch.log1p(k),
            torch.log1p(mk),
            torch.log1p(kh_over_Fy),
        ], dim=1)

        # 额外加入 dy_over_h 的信息（用乘法合成到最后一维，避免维度增加过大）
        feats[:, -1] = feats[:, -1] + torch.log1p(dy_over_h)

        return feats

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        feats = self.build_features(x_raw)
        return self.net(feats)


# ==============================================================================
# 4. 物理增强多模态网络 (Physics-Guided Multimodal Predictor)
# ==============================================================================
class PhysicsEnhancedPredictor(nn.Module):
    def __init__(self, num_scalars: int, scaler_mean: np.ndarray, scaler_scale: np.ndarray):
        super().__init__()

        # 保存标准化参数为 buffer（会随 state_dict 一并保存）
        self.register_buffer("scaler_mean", torch.tensor(scaler_mean, dtype=torch.float32))
        self.register_buffer("scaler_scale", torch.tensor(scaler_scale, dtype=torch.float32))

        # 获取配置
        c_ch = Config.CNN_CHANNELS
        mlp_h = Config.MLP_HIDDEN_LAYERS
        head_h = Config.HEAD_HIDDEN_DIMS

        # ---------------------------
        # 分支 1: CNN
        # ---------------------------
        self.cnn = nn.Sequential(
            nn.Conv2d(3, c_ch[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(c_ch[0]),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 128 -> 64
            nn.Dropout(Config.CNN_DROPOUT),

            nn.Conv2d(c_ch[0], c_ch[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(c_ch[1]),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 64 -> 32
            nn.Dropout(Config.CNN_DROPOUT),

            nn.Conv2d(c_ch[1], c_ch[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(c_ch[2]),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32 -> 16
            nn.Dropout(Config.CNN_DROPOUT),

            nn.Flatten()
        )
        self.cnn_out_dim = c_ch[2] * 16 * 16

        self.cnn_projector = nn.Sequential(
            nn.Linear(self.cnn_out_dim, Config.CNN_PROJECTOR_DIM),
            nn.ReLU(),
            nn.Dropout(Config.CNN_PROJECTOR_DROPOUT)
        )

        # ---------------------------
        # 分支 2: MLP（输入为标准化后的 scalars）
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
        # 物理特征基线
        # ---------------------------
        self.phys_baseline = PhysicsFeatureBaseline(
            hidden_dims=Config.PHYS_BASE_HIDDEN,
            dropout=Config.PHYS_BASE_DROPOUT
        )

        # ---------------------------
        # 融合残差头: 学习 y_res
        # ---------------------------
        fusion_dim = Config.CNN_PROJECTOR_DIM + self.mlp_out_dim
        self.res_head = nn.Sequential(
            nn.Linear(fusion_dim, head_h[0]),
            nn.ReLU(),
            nn.Dropout(Config.HEAD_DROPOUT),
            nn.Linear(head_h[0], head_h[1]),
            nn.ReLU(),
            nn.Linear(head_h[1], 1)
        )

        self.softplus = nn.Softplus()  # 保证输出为正时更稳定

    def normalize_scalars(self, x_raw: torch.Tensor) -> torch.Tensor:
        # x_norm = (x_raw - mean) / scale
        return (x_raw - self.scaler_mean) / (self.scaler_scale + 1e-12)

    def forward(self, img: torch.Tensor, scalars_raw: torch.Tensor, return_components: bool = False):
        # 深度特征（对 raw 做标准化以便训练稳定）
        scalars_norm = self.normalize_scalars(scalars_raw)

        x_img = self.cnn(img)
        x_img = self.cnn_projector(x_img)
        x_scalar = self.mlp(scalars_norm)

        # 物理基线
        y_phys = self.phys_baseline(scalars_raw)

        # 残差
        x_fused = torch.cat((x_img, x_scalar), dim=1)
        y_res = self.res_head(x_fused)

        y = y_phys + y_res
        if Config.ENFORCE_POSITIVE_OUTPUT:
            y = self.softplus(y)

        if return_components:
            return y, y_phys, y_res
        return y


# ==============================================================================
# 5. 数据准备流水线 (Pipeline)
# ==============================================================================
def prepare_data():
    print(">>> Loading Data...")
    try:
        df = pd.read_csv(Config.CSV_PATH)
        df = df.dropna().reset_index(drop=True)
    except Exception as e:
        raise RuntimeError(f"Error reading CSV: {e}")

    all_paths = df['image_path'].values
    all_labels = df['max_drift_ratio'].values.astype(np.float32)
    all_scalars_raw = df[Config.SCALAR_COLS].values.astype(np.float32)

    indices = np.arange(len(df))
    train_idx, val_idx = train_test_split(indices, test_size=Config.VAL_SPLIT, random_state=Config.SEED)

    train_paths = all_paths[train_idx]
    val_paths = all_paths[val_idx]
    train_labels = all_labels[train_idx]
    val_labels = all_labels[val_idx]
    train_scalars_raw = all_scalars_raw[train_idx]
    val_scalars_raw = all_scalars_raw[val_idx]

    print(f">>> Fitting StandardScaler on training scalars (for NN branch normalization)...")
    scaler = StandardScaler()
    scaler.fit(train_scalars_raw)

    scaler_path = os.path.join(Config.SAVE_DIR, 'scalar_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f">>> Scaler saved to {scaler_path}")

    data_transform = transforms.Compose([
        transforms.Resize(Config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = MultimodalDataset(train_paths, train_scalars_raw, train_labels, transform=data_transform)
    val_dataset = MultimodalDataset(val_paths, val_scalars_raw, val_labels, transform=data_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True,
        num_workers=Config.NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False,
        num_workers=Config.NUM_WORKERS, pin_memory=True
    )

    return train_loader, val_loader, scaler


# ==============================================================================
# 6. 物理一致性正则：单调性软约束
# ==============================================================================
def monotonicity_penalty(pred: torch.Tensor, scalars_raw: torch.Tensor) -> torch.Tensor:
    """
    pred: [B,1]，scalars_raw: [B,4]
    计算 d(pred)/d(x) 的符号违背程度：
      sign=+1: 惩罚 grad<0
      sign=-1: 惩罚 grad>0
    """
    if Config.LAMBDA_MONO <= 0:
        return torch.zeros((), device=pred.device)

    grads = torch.autograd.grad(
        outputs=pred.sum(),
        inputs=scalars_raw,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]  # [B,4]

    penalty = torch.zeros((), device=pred.device)
    for j, col in enumerate(Config.SCALAR_COLS):
        sign = float(Config.MONO_CONSTRAINTS.get(col, 0))
        if sign == 0:
            continue
        # 违背：sign*grad < 0
        penalty = penalty + torch.relu(-sign * grads[:, j]).mean()
    return penalty


# ==============================================================================
# 7. 训练循环 (Training Loop)
# ==============================================================================
def train():
    set_seed(Config.SEED)
    train_loader, val_loader, scaler = prepare_data()

    model = PhysicsEnhancedPredictor(
        num_scalars=len(Config.SCALAR_COLS),
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_
    ).to(Config.DEVICE)

    criterion = nn.MSELoss()
    metric_mae = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=Config.SCHEDULER_FACTOR,
        patience=Config.SCHEDULER_PATIENCE
    )

    history = {
        'train_loss': [], 'val_loss': [], 'val_mae': [],
        'train_mse': [], 'train_mono': [], 'train_res_reg': []
    }

    print(f"\n>>> Start Training for {Config.NUM_EPOCHS} epochs...")
    start_time = time.time()

    for epoch in range(Config.NUM_EPOCHS):
        # --- Train ---
        model.train()
        sum_loss = 0.0
        sum_mse = 0.0
        sum_mono = 0.0
        sum_resreg = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{Config.NUM_EPOCHS} [Train]")
        for imgs, scalars_raw, labels in loop:
            imgs = imgs.to(Config.DEVICE, non_blocking=True)
            scalars_raw = scalars_raw.to(Config.DEVICE, non_blocking=True)
            labels = labels.to(Config.DEVICE, non_blocking=True).unsqueeze(1)

            if Config.LAMBDA_MONO > 0:
                scalars_raw = scalars_raw.requires_grad_(True)

            preds, y_phys, y_res = model(imgs, scalars_raw, return_components=True)

            loss_mse = criterion(preds, labels)
            loss_res = (y_res ** 2).mean()
            loss_mono = monotonicity_penalty(preds, scalars_raw) if Config.LAMBDA_MONO > 0 else torch.zeros((), device=preds.device)

            loss = loss_mse + Config.LAMBDA_RESIDUAL * loss_res + Config.LAMBDA_MONO * loss_mono

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bsz = imgs.size(0)
            sum_loss += loss.item() * bsz
            sum_mse += loss_mse.item() * bsz
            sum_mono += float(loss_mono.detach().item()) * bsz
            sum_resreg += float(loss_res.detach().item()) * bsz

            loop.set_postfix(
                mse=loss_mse.item(),
                mono=float(loss_mono.detach().item()),
                res=float(loss_res.detach().item())
            )

        epoch_loss = sum_loss / len(train_loader.dataset)
        epoch_mse = sum_mse / len(train_loader.dataset)
        epoch_mono = sum_mono / len(train_loader.dataset)
        epoch_resreg = sum_resreg / len(train_loader.dataset)

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        val_mae = 0.0

        with torch.no_grad():
            for imgs, scalars_raw, labels in val_loader:
                imgs = imgs.to(Config.DEVICE, non_blocking=True)
                scalars_raw = scalars_raw.to(Config.DEVICE, non_blocking=True)
                labels = labels.to(Config.DEVICE, non_blocking=True).unsqueeze(1)

                preds = model(imgs, scalars_raw)
                loss = criterion(preds, labels)
                mae = metric_mae(preds, labels)

                val_loss += loss.item() * imgs.size(0)
                val_mae += mae.item() * imgs.size(0)

        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_mae = val_mae / len(val_loader.dataset)

        scheduler.step(epoch_val_loss)

        history['train_loss'].append(epoch_loss)
        history['train_mse'].append(epoch_mse)
        history['train_mono'].append(epoch_mono)
        history['train_res_reg'].append(epoch_resreg)
        history['val_loss'].append(epoch_val_loss)
        history['val_mae'].append(epoch_val_mae)

        current_lr = optimizer.param_groups[0]['lr']
        tqdm.write(
            f"Summary Ep {epoch + 1}: "
            f"Train Loss: {epoch_loss:.4f} (MSE {epoch_mse:.4f}, mono {epoch_mono:.4f}, res {epoch_resreg:.4f}) | "
            f"Val MSE: {epoch_val_loss:.4f} | Val MAE: {epoch_val_mae:.4f} | LR: {current_lr:.2e}"
        )

    # 保存模型（包含 scaler buffer）
    model_save_path = os.path.join(Config.SAVE_DIR, 'phys_enhanced_multimodal_drift_model.pth')
    torch.save({
        "state_dict": model.state_dict(),
        "scalar_cols": Config.SCALAR_COLS,
        "label_scale": Config.LABEL_SCALE,
        "config_note": "PhysicsEnhancedPredictor with baseline+residual and physics regularization"
    }, model_save_path)
    print(f"\n>>> Training Complete. Model saved to {model_save_path}")
    print(f">>> Total Time: {(time.time() - start_time) / 60:.1f} mins")

    return history


# ==============================================================================
# 8. 可视化 (Visualization)
# ==============================================================================
def plot_results(history):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(history['train_mse'], label='Train MSE')
    plt.plot(history['val_loss'], label='Val MSE')
    plt.title('MSE Curve')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(history['val_mae'], label='Val MAE')
    plt.title('Validation MAE')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(history['train_mono'], label='Monotonic penalty')
    plt.plot(history['train_res_reg'], label='Residual reg (mean res^2)')
    plt.title('Physics Regularizers')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# Main
# ==============================================================================
if __name__ == '__main__':
    hist = train()
    plot_results(hist)
    print(r"\n提示: 预测值已放大 1000 倍。")
    print("例如: 模型输出 5.0，实际代表 drift ratio 为 0.005 (1/200)。")
