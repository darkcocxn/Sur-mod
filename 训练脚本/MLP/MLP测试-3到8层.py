# -*- coding: utf-8 -*-
"""
MLP 多模态模型测试脚本
用于评估 `多模态-MLP-3到8层-指定训练比例.py` 训练得到的模型。
"""

import os
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
TRAINSCRIPT_DIR = SCRIPT_DIR.parent
if str(TRAINSCRIPT_DIR) not in sys.path:
    sys.path.append(str(TRAINSCRIPT_DIR))

from floors_3_to_8_utils import (
    build_seed_metrics_dataframe,
    build_seed_metrics_report,
    calculate_metrics,
    calculate_relative_errors,
    load_seismic_sequence,
    print_seed_summary,
    resolve_dataset_path,
    validate_dataframe,
)


class Config:
    SCRIPT_DIR = SCRIPT_DIR
    PROJECT_ROOT = SCRIPT_DIR.parent.parent
    CSV_DIR = PROJECT_ROOT / "CSV-dataset"
    MODEL_DIR = SCRIPT_DIR / "pre-model-mlp-floors-3-to-8"

    TEST_CSV_PATH = None
    TEST_FILE_PATTERN = "opensees_surrogate_dataset_floors_3_to_8_*_test.csv"
    MODEL_WEIGHTS_PATH = MODEL_DIR / "best_mlp_model.pth"
    SCALAR_SCALER_PATH = MODEL_DIR / "scalar_scaler.pkl"
    SEISMIC_SCALER_PATH = MODEL_DIR / "seismic_scaler.pkl"

    SCALAR_COLS = ["num_floors", "floor_mass", "floor_height", "k_base_1_4", "Fy_add"]
    TXT_COL = "txt_path"
    LABEL_COL = "max_drift_ratio"

    SCALE_FACTOR = 1000.0
    SEQ_LENGTH = 6000
    POST_PROCESS_FACTOR = 1.0

    TEST_SEEDS = [42, 2026, 123]
    TEST_SAMPLE_RATIO = 0.8
    TEST_SAMPLE_WITH_REPLACEMENT = False

    SEISMIC_MLP_LAYERS = [1024, 512, 256]
    SEISMIC_MLP_DROPOUT = 0.3
    SCALAR_MLP_LAYERS = [64, 128]
    SCALAR_MLP_DROPOUT = 0.1
    HEAD_HIDDEN_DIMS = [256, 64]
    HEAD_DROPOUT = 0.4

    BATCH_SIZE = 128
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0


print(f"Running on device: {Config.DEVICE}")
Config.MODEL_DIR.mkdir(parents=True, exist_ok=True)


class SeismicDataCache:
    def __init__(self, unique_txt_paths, scaler):
        self.path_to_idx = {}
        self.scaler = scaler

        print(f">>> Loading {len(unique_txt_paths)} unique seismic files...")
        all_seismic = []
        for idx, path in enumerate(tqdm(unique_txt_paths, desc="Loading unique txt files")):
            data = load_seismic_sequence(path, Config.SEQ_LENGTH)
            all_seismic.append(data)
            self.path_to_idx[path] = idx

        all_seismic = np.asarray(all_seismic, dtype=np.float32)
        all_flat = all_seismic.reshape(-1, 1)
        all_scaled = self.scaler.transform(all_flat).astype(np.float32)
        self.seismic_cache = all_scaled.reshape(all_seismic.shape)
        print(f">>> Cache shape: {self.seismic_cache.shape}")

    def get_by_path(self, txt_path):
        return self.seismic_cache[self.path_to_idx[txt_path]]


class TestDataset(Dataset):
    def __init__(self, txt_paths, scalar_data, labels, cache):
        self.txt_paths = txt_paths
        self.scalar_data = torch.tensor(scalar_data, dtype=torch.float32)
        self.labels = labels
        self.cache = cache
        print(f">>> Test dataset size: {len(self.txt_paths)} samples")

    def __len__(self):
        return len(self.txt_paths)

    def __getitem__(self, idx):
        seismic = self.cache.get_by_path(self.txt_paths[idx])
        seismic = torch.tensor(seismic, dtype=torch.float32)
        scalars = self.scalar_data[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        txt_path = self.txt_paths[idx]
        return seismic, scalars, label, txt_path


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


def build_result_paths(test_csv_path):
    result_base = Config.MODEL_DIR / f"{test_csv_path.stem}_mlp_test_results"
    return (
        result_base.with_suffix(".csv"),
        result_base.with_name(result_base.name + "_seed_metrics.csv"),
        result_base.with_name(result_base.name + "_plot.png"),
    )


def load_test_data():
    test_csv_path = resolve_dataset_path(
        Config.PROJECT_ROOT,
        "CSV-dataset",
        Config.TEST_CSV_PATH,
        Config.TEST_FILE_PATTERN,
    )
    result_save_path, seed_result_path, fig_path = build_result_paths(test_csv_path)
    print(f">>> Loading CSV from: {test_csv_path}")

    try:
        df = pd.read_csv(test_csv_path).dropna().reset_index(drop=True)
    except Exception as exc:
        print(f"Error reading CSV: {exc}")
        return None

    validate_dataframe(df, Config.SCALAR_COLS + [Config.TXT_COL, Config.LABEL_COL], test_csv_path)

    txt_paths = df[Config.TXT_COL].values
    labels = df[Config.LABEL_COL].values.astype(np.float32)
    raw_scalars = df[Config.SCALAR_COLS].values.astype(np.float32)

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

    unique_txt_paths = list(dict.fromkeys(txt_paths))
    print(f">>> Unique txt files: {len(unique_txt_paths)}")

    seismic_cache = SeismicDataCache(unique_txt_paths, seismic_scaler)
    dataset = TestDataset(txt_paths, scalars_norm, labels, seismic_cache)
    loader = DataLoader(
        dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
    )

    return {
        "loader": loader,
        "df": df,
        "result_save_path": result_save_path,
        "seed_result_path": seed_result_path,
        "fig_path": fig_path,
    }


def evaluate():
    test_data = load_test_data()
    if test_data is None:
        return

    test_loader = test_data["loader"]
    test_df = test_data["df"]
    result_save_path = test_data["result_save_path"]
    seed_result_path = test_data["seed_result_path"]
    fig_path = test_data["fig_path"]

    print(f"\n>>> Loading model weights from: {Config.MODEL_WEIGHTS_PATH}")
    model = MultimodalMLPPredictor(num_scalars=len(Config.SCALAR_COLS)).to(Config.DEVICE)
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

            raw_preds = model(seismic, scalars)
            base_preds = raw_preds.cpu().numpy().flatten() / Config.SCALE_FACTOR
            corrected_preds = base_preds * Config.POST_PROCESS_FACTOR

            true_labels.extend(labels.numpy())
            pred_labels.extend(corrected_preds)
            txt_paths_list.extend(txt_paths)

    true_labels = np.asarray(true_labels, dtype=np.float32)
    pred_labels = np.asarray(pred_labels, dtype=np.float32)
    metrics = calculate_metrics(true_labels, pred_labels)
    relative_errors = calculate_relative_errors(true_labels, pred_labels)

    print("\n" + "=" * 60)
    print("MLP Multimodal Model Evaluation Results (Floors 3 to 8)")
    print(f"(Post-process Factor: x{Config.POST_PROCESS_FACTOR})")
    print("=" * 60)
    print(f"  Samples  : {metrics['Samples']}")
    print(f"  R² Score : {metrics['R2']:.4f}")
    print(f"  MAE      : {metrics['MAE']:.6f} (rad)")
    print(f"  RMSE     : {metrics['RMSE']:.6f} (rad)")
    print(f"  MAPE     : {metrics['MAPE']:.2f}%")
    print("=" * 60 + "\n")

    seed_metrics_df = build_seed_metrics_dataframe(
        true_labels,
        pred_labels,
        Config.TEST_SEEDS,
        sample_ratio=Config.TEST_SAMPLE_RATIO,
        sample_with_replacement=Config.TEST_SAMPLE_WITH_REPLACEMENT,
    )
    print_seed_summary(seed_metrics_df)

    result_df = test_df[[Config.TXT_COL] + Config.SCALAR_COLS + [Config.LABEL_COL]].copy()
    result_df.columns = [
        "TXT_Path",
        "Num_Floors",
        "Floor_Mass",
        "Floor_Height",
        "K_Base_1_4",
        "Fy_Add",
        "True_Drift",
    ]
    result_df["TXT_Path"] = txt_paths_list
    result_df["Pred_Drift"] = pred_labels
    result_df["Abs_Error"] = np.abs(true_labels - pred_labels)
    result_df["Error_Pct"] = relative_errors
    result_df.to_csv(result_save_path, index=False, encoding="utf-8-sig")
    print(f">>> Detailed predictions saved to: {result_save_path}")

    build_seed_metrics_report(seed_metrics_df).to_csv(seed_result_path, index=False, encoding="utf-8-sig")
    print(f">>> Multi-seed summary saved to: {seed_result_path}")

    plot_results(true_labels, pred_labels, metrics["R2"], metrics["MAE"], metrics["RMSE"], fig_path)


def plot_results(y_true, y_pred, r2, mae, rmse, fig_path):
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 3, 1)
    plt.scatter(y_true, y_pred, alpha=0.3, s=5, c="blue", label="Predictions")
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Fit (y=x)")
    plt.title(f"True vs Predicted Drift Ratio\n(R²={r2:.4f})")
    plt.xlabel("True Drift Ratio")
    plt.ylabel("Predicted Drift Ratio")
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    errors = y_pred - y_true
    plt.hist(errors, bins=50, color="purple", alpha=0.7, edgecolor="black")
    plt.axvline(x=0, color="r", linestyle="--", linewidth=2)
    plt.title(f"Error Distribution (Pred - True)\nMAE={mae:.6f}, RMSE={rmse:.6f}")
    plt.xlabel("Error Value")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    rel_errors = calculate_relative_errors(y_true, y_pred)
    rel_errors_clipped = np.clip(rel_errors, 0, 100)
    plt.hist(rel_errors_clipped, bins=50, color="green", alpha=0.7, edgecolor="black")
    plt.axvline(
        x=np.median(rel_errors),
        color="r",
        linestyle="--",
        linewidth=2,
        label=f"Median: {np.median(rel_errors):.1f}%",
    )
    plt.title("Relative Error Distribution (%)")
    plt.xlabel("Relative Error (%)")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f">>> Evaluation plot saved to: {fig_path}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("MLP Multimodal Model Testing Script (Floors 3 to 8)")
    print("=" * 60 + "\n")

    evaluate()

    print("\n提示: 预测值由模型输出除以 1000 还原得到。")
    print("例如: 模型输出 5.0，还原后代表 drift ratio 为 0.005 (1/200)。")
