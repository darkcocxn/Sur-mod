# -*- coding: utf-8 -*-
"""
多模态结构动力响应预测模型 (MLP + MLP)
时序分支: 使用 MLP 处理地震时程 txt 文件
物理参数分支: 使用 MLP 处理结构参数

适配数据集:
1. `数据集生成-steel02-实际地震波-0.0001-3到8层.py` 生成的 CSV 数据集；
2. `划分训练测试集-steel02-实际地震波-0.0001-3到8层.py` 划分出的训练集 CSV；
3. 标量特征包含新增字段 `num_floors`；
4. 训练/验证划分按 `txt_path` 分组，避免同一条地震波同时出现在训练集和验证集中。
"""

import os
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
TRAINSCRIPT_DIR = SCRIPT_DIR.parent
if str(TRAINSCRIPT_DIR) not in sys.path:
    sys.path.append(str(TRAINSCRIPT_DIR))

from floors_3_to_8_utils import (
    load_seismic_sequence,
    resolve_dataset_path,
    sample_dataframe_by_group,
    split_dataframe_by_group,
    validate_dataframe,
)


class Config:
    SCRIPT_DIR = SCRIPT_DIR
    PROJECT_ROOT = SCRIPT_DIR.parent.parent
    CSV_DIR = PROJECT_ROOT / "CSV-dataset"

    TRAIN_CSV_PATH = None
    TRAIN_FILE_PATTERN = "opensees_surrogate_dataset_floors_3_to_8_*_train.csv"
    SAVE_DIR = SCRIPT_DIR / "pre-model-mlp-floors-3-to-8"

    SCALAR_COLS = ["num_floors", "floor_mass", "floor_height", "k_base_1_4", "Fy_add"]
    TXT_COL = "txt_path"
    LABEL_COL = "max_drift_ratio"
    LABEL_SCALE = 1000.0

    DATA_USE_RATIO = 1.0
    VAL_SPLIT = 0.2
    SEED = 42

    BATCH_SIZE = 128
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    NUM_EPOCHS = 60

    SCHEDULER_FACTOR = 0.5
    SCHEDULER_PATIENCE = 5

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0

    SEQ_LENGTH = 6000

    SEISMIC_MLP_LAYERS = [1024, 512, 256]
    SEISMIC_MLP_DROPOUT = 0.3

    SCALAR_MLP_LAYERS = [64, 128]
    SCALAR_MLP_DROPOUT = 0.1

    HEAD_HIDDEN_DIMS = [256, 64]
    HEAD_DROPOUT = 0.4


os.makedirs(Config.SAVE_DIR, exist_ok=True)
print(f"Running on device: {Config.DEVICE}")


class SeismicDataCache:
    def __init__(self, unique_txt_paths, fit_scaler=True, scaler=None, cache_name="cache"):
        if not fit_scaler and scaler is None:
            raise ValueError("fit_scaler=False 时必须提供已拟合的 scaler。")

        self.path_to_idx = {}
        self.scaler = scaler

        print(f">>> Loading {len(unique_txt_paths)} unique seismic files for {cache_name}...")
        all_seismic = []
        for idx, path in enumerate(tqdm(unique_txt_paths, desc=f"Loading {cache_name} txt files")):
            data = load_seismic_sequence(path, Config.SEQ_LENGTH)
            all_seismic.append(data)
            self.path_to_idx[path] = idx

        all_seismic = np.asarray(all_seismic, dtype=np.float32)
        all_flat = all_seismic.reshape(-1, 1)
        if fit_scaler:
            self.scaler = MinMaxScaler(feature_range=(-1, 1))
            self.scaler.fit(all_flat)

        all_scaled = self.scaler.transform(all_flat).astype(np.float32)
        self.seismic_cache = all_scaled.reshape(all_seismic.shape)
        print(f">>> {cache_name} cache shape: {self.seismic_cache.shape}")

    def get_by_path(self, txt_path):
        return self.seismic_cache[self.path_to_idx[txt_path]]

    def get_scaler(self):
        return self.scaler


class MultimodalSeismicDataset(Dataset):
    def __init__(self, txt_paths, scalar_data, labels, cache):
        self.txt_paths = txt_paths
        self.scalar_data = torch.tensor(scalar_data, dtype=torch.float32)
        self.labels = torch.tensor(labels * Config.LABEL_SCALE, dtype=torch.float32)
        self.cache = cache
        print(f">>> Dataset size: {len(self.txt_paths)} samples")

    def __len__(self):
        return len(self.txt_paths)

    def __getitem__(self, idx):
        seismic = self.cache.get_by_path(self.txt_paths[idx])
        seismic = torch.tensor(seismic, dtype=torch.float32)
        scalars = self.scalar_data[idx]
        label = self.labels[idx]
        return seismic, scalars, label


class SeismicMLPBranch(nn.Module):
    def __init__(self, input_dim, hidden_layers, dropout=0.3):
        super(SeismicMLPBranch, self).__init__()

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_layers:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.output_dim = hidden_layers[-1]

    def forward(self, x):
        return self.mlp(x)


class MultimodalMLPPredictor(nn.Module):
    def __init__(self, num_scalars):
        super(MultimodalMLPPredictor, self).__init__()

        self.seismic_branch = SeismicMLPBranch(
            input_dim=Config.SEQ_LENGTH,
            hidden_layers=Config.SEISMIC_MLP_LAYERS,
            dropout=Config.SEISMIC_MLP_DROPOUT,
        )

        scalar_layers = []
        prev_dim = num_scalars
        for hidden_dim in Config.SCALAR_MLP_LAYERS:
            scalar_layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                ]
            )
            prev_dim = hidden_dim
        scalar_layers.append(nn.Dropout(Config.SCALAR_MLP_DROPOUT))

        self.scalar_branch = nn.Sequential(*scalar_layers)
        self.scalar_out_dim = Config.SCALAR_MLP_LAYERS[-1]

        fusion_dim = self.seismic_branch.output_dim + self.scalar_out_dim
        head_h = Config.HEAD_HIDDEN_DIMS
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, head_h[0]),
            nn.ReLU(),
            nn.Dropout(Config.HEAD_DROPOUT),
            nn.Linear(head_h[0], head_h[1]),
            nn.ReLU(),
            nn.Linear(head_h[1], 1),
        )

    def forward(self, seismic, scalars):
        x_seismic = self.seismic_branch(seismic)
        x_scalar = self.scalar_branch(scalars)
        x_fused = torch.cat((x_seismic, x_scalar), dim=1)
        return self.head(x_fused)


def prepare_data():
    train_csv_path = resolve_dataset_path(
        Config.PROJECT_ROOT,
        "CSV-dataset",
        Config.TRAIN_CSV_PATH,
        Config.TRAIN_FILE_PATTERN,
    )
    print(f">>> Loading training CSV from: {train_csv_path}")

    try:
        df = pd.read_csv(train_csv_path).dropna().reset_index(drop=True)
    except Exception as exc:
        raise RuntimeError(f"Error reading CSV: {exc}")

    validate_dataframe(df, Config.SCALAR_COLS + [Config.TXT_COL, Config.LABEL_COL], train_csv_path)
    df = sample_dataframe_by_group(df, Config.TXT_COL, Config.DATA_USE_RATIO, Config.SEED)
    train_df, val_df = split_dataframe_by_group(df, Config.TXT_COL, Config.VAL_SPLIT, Config.SEED)

    train_txt_paths = train_df[Config.TXT_COL].values
    val_txt_paths = val_df[Config.TXT_COL].values
    train_labels = train_df[Config.LABEL_COL].values.astype(np.float32)
    val_labels = val_df[Config.LABEL_COL].values.astype(np.float32)
    train_scalars_raw = train_df[Config.SCALAR_COLS].values.astype(np.float32)
    val_scalars_raw = val_df[Config.SCALAR_COLS].values.astype(np.float32)

    train_unique_txt_paths = train_df[Config.TXT_COL].drop_duplicates().tolist()
    val_unique_txt_paths = val_df[Config.TXT_COL].drop_duplicates().tolist()
    print(f">>> Unique train txt files: {len(train_unique_txt_paths)}")
    print(f">>> Unique val txt files: {len(val_unique_txt_paths)}")

    print(">>> Fitting StandardScaler on training scalars...")
    scalar_scaler = StandardScaler()
    train_scalars_norm = scalar_scaler.fit_transform(train_scalars_raw)
    val_scalars_norm = scalar_scaler.transform(val_scalars_raw)

    scalar_scaler_path = Config.SAVE_DIR / "scalar_scaler.pkl"
    joblib.dump(scalar_scaler, scalar_scaler_path)
    print(f">>> Scalar scaler saved to {scalar_scaler_path}")

    train_cache = SeismicDataCache(train_unique_txt_paths, fit_scaler=True, cache_name="train")
    seismic_scaler = train_cache.get_scaler()
    seismic_scaler_path = Config.SAVE_DIR / "seismic_scaler.pkl"
    joblib.dump(seismic_scaler, seismic_scaler_path)
    print(f">>> Seismic scaler saved to {seismic_scaler_path}")

    val_cache = SeismicDataCache(
        val_unique_txt_paths,
        fit_scaler=False,
        scaler=seismic_scaler,
        cache_name="val",
    )

    train_dataset = MultimodalSeismicDataset(train_txt_paths, train_scalars_norm, train_labels, train_cache)
    val_dataset = MultimodalSeismicDataset(val_txt_paths, val_scalars_norm, val_labels, val_cache)

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
    )

    return train_loader, val_loader


def train():
    train_loader, val_loader = prepare_data()
    model = MultimodalMLPPredictor(num_scalars=len(Config.SCALAR_COLS)).to(Config.DEVICE)

    print("\n>>> Model Architecture:")
    print(model)
    print(f"\n>>> Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f">>> Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

    criterion = nn.MSELoss()
    metric_mae = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=Config.SCHEDULER_FACTOR,
        patience=Config.SCHEDULER_PATIENCE,
    )

    history = {"train_loss": [], "val_loss": [], "val_mae": []}
    best_val_loss = float("inf")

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

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["val_mae"].append(epoch_val_mae)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), Config.SAVE_DIR / "best_mlp_model.pth")

        current_lr = optimizer.param_groups[0]["lr"]
        tqdm.write(
            f"Ep {epoch + 1}: Train MSE: {epoch_train_loss:.4f} | "
            f"Val MSE: {epoch_val_loss:.4f} | Val MAE: {epoch_val_mae:.4f} | "
            f"LR: {current_lr:.2e}"
        )

    final_model_path = Config.SAVE_DIR / "multimodal_mlp_model.pth"
    torch.save(model.state_dict(), final_model_path)
    print(f"\n>>> Training Complete. Model saved to {final_model_path}")
    print(f">>> Best model saved with Val Loss: {best_val_loss:.4f}")
    print(f">>> Total Time: {(time.time() - start_time) / 60:.1f} mins")

    return history


def plot_results(history):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(history["train_loss"], label="Train Loss (MSE)")
    plt.plot(history["val_loss"], label="Val Loss (MSE)")
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(history["val_mae"], label="Val MAE", color="orange")
    plt.title("Validation MAE")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.semilogy(history["train_loss"], label="Train (log)")
    plt.semilogy(history["val_loss"], label="Val (log)")
    plt.title("Loss (Log Scale)")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = Config.SAVE_DIR / "training_curves.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f">>> Training curves saved to {fig_path}")


if __name__ == "__main__":
    train_history = train()
    plot_results(train_history)
    print("\n提示: 预测值已放大 1000 倍。")
    print("例如: 模型输出 5.0，实际代表 drift ratio 为 0.005 (1/200)。")
