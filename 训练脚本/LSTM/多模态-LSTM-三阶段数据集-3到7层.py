# -*- coding: utf-8 -*-
"""
LSTM/GRU 多模态训练脚本（三阶段数据集，3 到 7 层）
时序分支: 使用窗口化后的地震时程序列
物理参数分支: 使用 MLP 处理结构参数

适配数据集:
1. 三阶段 3 到 7 层 train / val CSV；
2. 标签使用 `max_drift_ratio_raw`；
3. 自动过滤 `analysis_status != ok` 的失败样本；
4. 保存 scaler、最优权重和 training_metadata，供配套测试脚本复用。
"""

import os
import sys
import time
import json
import hashlib
import re
import random
from contextlib import nullcontext
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
TRAINSCRIPT_DIR = SCRIPT_DIR.parent
if str(TRAINSCRIPT_DIR) not in sys.path:
    sys.path.append(str(TRAINSCRIPT_DIR))

from floors_3_to_7_utils import (
    generate_windowed_sequence,
    load_seismic_sequence,
    sample_dataframe_by_group,
)


DEFAULT_DATASET_DIR_NAMES = ("CSV-dataset", "数据集")


class Config:
    SCRIPT_DIR = SCRIPT_DIR
    PROJECT_ROOT = SCRIPT_DIR.parent.parent
    CSV_DIR_CANDIDATES = (
        PROJECT_ROOT / DEFAULT_DATASET_DIR_NAMES[0],
        PROJECT_ROOT / DEFAULT_DATASET_DIR_NAMES[1],
    )
    CSV_DIR = next((path for path in CSV_DIR_CANDIDATES if path.exists()), CSV_DIR_CANDIDATES[0])

    TRAIN_CSV_PATH = None
    VAL_CSV_PATH = None
    DATASET_PREFIX = "opensees_surrogate_dataset_floors_3_to_7_"
    TRAIN_FILE_PATTERN = f"{DATASET_PREFIX}*_train.csv"
    VAL_FILE_PATTERN = f"{DATASET_PREFIX}*_val.csv"
    MODEL_ROOT_DIR = SCRIPT_DIR / "model-lstm-3stage-rf-3to7"
    MODEL_DIR = MODEL_ROOT_DIR
    SAVE_ROOT_DIR = MODEL_ROOT_DIR
    SAVE_DIR = MODEL_DIR

    BASE_SCALAR_COLS = ["num_floors", "floor_mass", "floor_height", "k_base_1_4", "Fy_add"]
    SCALAR_COLS = list(BASE_SCALAR_COLS)
    DAMPER_LAYOUT_COL = "damper_layout"
    MAX_DAMPER_FLOORS = 7
    TXT_COL = "txt_path"
    LABEL_COL = "max_drift_ratio_raw"
    STATUS_COL = "analysis_status"
    WAVE_LENGTH_COL = "wave_length"
    LABEL_SCALE = 1000.0
    SCALE_TARGET = True

    DATA_USE_RATIO = 1.0
    VAL_SPLIT = 0.2
    SEED = 42

    BATCH_SIZE = 64
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY = 2e-5
    NUM_EPOCHS = 120

    SCHEDULER_FACTOR = 0.5
    SCHEDULER_PATIENCE = 4
    MIN_LR = 1e-6
    EARLY_STOPPING_PATIENCE = 15
    GRAD_CLIP_NORM = 1.0

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0
    USE_AMP = True

    USE_WEIGHTED_SAMPLER = True
    TARGET_BIN_COUNT = 8
    SAMPLER_POWER = 0.75
    SAMPLER_MIN_WEIGHT = 0.35
    SAMPLER_MAX_WEIGHT = 6.0

    SEQ_LENGTH = 6000
    WINDOW_SIZE = 100

    LSTM_INPUT_DIM = 1
    LSTM_HIDDEN_SIZE = 64
    LSTM_NUM_LAYERS = 2
    LSTM_DROPOUT = 0.2
    LSTM_PROJECTOR_DIM = 128
    LSTM_PROJECTOR_DROPOUT = 0.3

    MLP_HIDDEN_LAYERS = [64, 128]
    MLP_DROPOUT = 0.1

    HEAD_HIDDEN_DIMS = [256, 64]
    HEAD_DROPOUT = 0.4


if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

Config.MODEL_ROOT_DIR.mkdir(parents=True, exist_ok=True)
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
        all_seismic_scaled = all_scaled.reshape(all_seismic.shape)

        self.windowed_cache = np.asarray(
            [generate_windowed_sequence(seq, Config.WINDOW_SIZE) for seq in all_seismic_scaled],
            dtype=np.float32,
        )
        print(f">>> {cache_name} cache shape: {self.windowed_cache.shape}")

    def get_by_path(self, txt_path):
        return self.windowed_cache[self.path_to_idx[txt_path]]

    def get_scaler(self):
        return self.scaler


class MultimodalSeismicDataset(Dataset):
    def __init__(self, txt_paths, scalar_data, labels, cache):
        self.txt_paths = txt_paths
        self.scalar_data = torch.tensor(scalar_data, dtype=torch.float32)
        target_values = labels * Config.LABEL_SCALE if Config.SCALE_TARGET else labels
        self.labels = torch.tensor(target_values, dtype=torch.float32)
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


class GRUBranch(nn.Module):
    def __init__(self, input_dim, hidden_size, num_layers, dropout=0.2):
        super(GRUBranch, self).__init__()

        self.gru1 = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.activation1 = nn.ReLU()

        self.gru2 = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.activation2 = nn.ReLU()
        self.fc = nn.Linear(hidden_size, hidden_size)
        self.fc_activation = nn.ReLU()

    def forward(self, x):
        batch_size, num_windows, window_size, input_dim = x.shape
        x = x.view(batch_size * num_windows, window_size, input_dim)

        out, _ = self.gru1(x)
        out = self.activation1(out)
        out, _ = self.gru2(out)
        out = self.activation2(out)
        out = out[:, -1, :]
        out = self.fc(out)
        out = self.fc_activation(out)
        out = out.view(batch_size, num_windows, -1)
        return torch.mean(out, dim=1)


class MultimodalLSTMPredictor(nn.Module):
    def __init__(self, num_scalars):
        super(MultimodalLSTMPredictor, self).__init__()

        self.lstm_branch = GRUBranch(
            input_dim=Config.LSTM_INPUT_DIM,
            hidden_size=Config.LSTM_HIDDEN_SIZE,
            num_layers=Config.LSTM_NUM_LAYERS,
            dropout=Config.LSTM_DROPOUT,
        )
        self.lstm_projector = nn.Sequential(
            nn.Linear(Config.LSTM_HIDDEN_SIZE, Config.LSTM_PROJECTOR_DIM),
            nn.ReLU(),
            nn.Dropout(Config.LSTM_PROJECTOR_DROPOUT),
        )

        mlp_h = Config.MLP_HIDDEN_LAYERS
        self.mlp = nn.Sequential(
            nn.Linear(num_scalars, mlp_h[0]),
            nn.BatchNorm1d(mlp_h[0]),
            nn.ReLU(),
            nn.Linear(mlp_h[0], mlp_h[1]),
            nn.BatchNorm1d(mlp_h[1]),
            nn.ReLU(),
            nn.Dropout(Config.MLP_DROPOUT),
        )
        self.mlp_out_dim = mlp_h[1]

        head_h = Config.HEAD_HIDDEN_DIMS
        fusion_dim = Config.LSTM_PROJECTOR_DIM + self.mlp_out_dim
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, head_h[0]),
            nn.ReLU(),
            nn.Dropout(Config.HEAD_DROPOUT),
            nn.Linear(head_h[0], head_h[1]),
            nn.ReLU(),
            nn.Linear(head_h[1], 1),
        )

    def forward(self, seismic, scalars):
        x_lstm = self.lstm_branch(seismic)
        x_lstm = self.lstm_projector(x_lstm)
        x_scalar = self.mlp(scalars)
        x_fused = torch.cat((x_lstm, x_scalar), dim=1)
        return self.head(x_fused)


def get_existing_dataset_dirs() -> list[Path]:
    existing_dirs = [path for path in Config.CSV_DIR_CANDIDATES if path.exists()]
    return existing_dirs or [Config.CSV_DIR]


def format_dataset_dir_text() -> str:
    return ", ".join(str(path) for path in get_existing_dataset_dirs())


def resolve_explicit_csv_path(explicit_path: str | Path) -> Path:
    path = Path(explicit_path)
    candidate_paths: list[Path] = []

    if path.is_absolute():
        candidate_paths.append(path)
    else:
        candidate_paths.append(Config.PROJECT_ROOT / path)
        candidate_paths.extend(dataset_dir / path for dataset_dir in get_existing_dataset_dirs())

    seen: set[Path] = set()
    ordered_candidates: list[Path] = []
    for candidate in candidate_paths:
        if candidate in seen:
            continue
        seen.add(candidate)
        ordered_candidates.append(candidate)

    for candidate in ordered_candidates:
        if candidate.exists():
            return candidate

    searched = ", ".join(str(candidate) for candidate in ordered_candidates)
    raise FileNotFoundError(f"显式指定的 CSV 文件不存在: {explicit_path}；已检查: {searched}")


def resolve_csv_path(explicit_path: str | Path | None, pattern: str) -> Path:
    if explicit_path:
        return resolve_explicit_csv_path(explicit_path)

    candidates: list[Path] = []
    for dataset_dir in get_existing_dataset_dirs():
        candidates.extend(dataset_dir.glob(pattern))
    candidates = sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"在以下目录中未找到匹配 '{pattern}' 的文件: {format_dataset_dir_text()}")
    return candidates[0]


def dataset_base_name_from_csv(csv_path: Path) -> str:
    for suffix in ("_train.csv", "_val.csv", "_test.csv"):
        if csv_path.name.endswith(suffix):
            return csv_path.name[: -len(suffix)]
    raise ValueError(f"无法从文件名解析数据集基名: {csv_path.name}")


def build_compact_artifact_name(dataset_base: str, prefix: str) -> str:
    stamp_match = re.search(r"(\d{8}-\d{6})$", str(dataset_base))
    stamp = stamp_match.group(1) if stamp_match else "nostamp"
    digest = hashlib.sha1(str(dataset_base).encode("utf-8")).hexdigest()[:8]
    return f"{prefix}-{stamp}-{digest}"


def resolve_latest_complete_dataset_paths() -> tuple[Path, Path, str]:
    candidates: list[tuple[float, Path, Path, str]] = []
    incomplete_bases: list[str] = []

    for dataset_dir in get_existing_dataset_dirs():
        for train_csv_path in dataset_dir.glob(Config.TRAIN_FILE_PATTERN):
            dataset_base = dataset_base_name_from_csv(train_csv_path)
            val_csv_path = train_csv_path.with_name(f"{dataset_base}_val.csv")
            if not val_csv_path.exists():
                incomplete_bases.append(str(train_csv_path))
                continue

            candidate_mtime = max(train_csv_path.stat().st_mtime, val_csv_path.stat().st_mtime)
            summary_path = train_csv_path.with_name(f"{dataset_base}_summary.json")
            if summary_path.exists():
                candidate_mtime = max(candidate_mtime, summary_path.stat().st_mtime)

            candidates.append((candidate_mtime, train_csv_path, val_csv_path, dataset_base))

    if not candidates:
        if incomplete_bases:
            bases_text = ", ".join(sorted(set(incomplete_bases)))
            raise FileNotFoundError(
                "未找到包含配套 train / val 文件的完整数据集运行。"
                f"以下 train 文件缺少对应 val 文件: {bases_text}"
            )
        raise FileNotFoundError(
            f"在以下目录中未找到匹配 '{Config.TRAIN_FILE_PATTERN}' 的训练集文件: {format_dataset_dir_text()}"
        )

    _, train_csv_path, val_csv_path, dataset_base = max(candidates, key=lambda item: item[0])
    return train_csv_path, val_csv_path, dataset_base


def resolve_dataset_paths() -> tuple[Path, Path, str]:
    if Config.TRAIN_CSV_PATH and Config.VAL_CSV_PATH:
        train_csv_path = resolve_csv_path(Config.TRAIN_CSV_PATH, Config.TRAIN_FILE_PATTERN)
        val_csv_path = resolve_csv_path(Config.VAL_CSV_PATH, Config.VAL_FILE_PATTERN)
        train_base = dataset_base_name_from_csv(train_csv_path)
        val_base = dataset_base_name_from_csv(val_csv_path)
        if train_base != val_base:
            raise ValueError(
                "显式指定的 train / val CSV 不属于同一数据集运行："
                f"train={train_csv_path.name}, val={val_csv_path.name}"
            )
        return train_csv_path, val_csv_path, train_base

    if Config.TRAIN_CSV_PATH and not Config.VAL_CSV_PATH:
        train_csv_path = resolve_csv_path(Config.TRAIN_CSV_PATH, Config.TRAIN_FILE_PATTERN)
        dataset_base = dataset_base_name_from_csv(train_csv_path)
        val_csv_path = train_csv_path.with_name(f"{dataset_base}_val.csv")
        if not val_csv_path.exists():
            raise FileNotFoundError(f"未找到与 train 配套的 val 文件: {val_csv_path}")
        return train_csv_path, val_csv_path, dataset_base

    if Config.VAL_CSV_PATH and not Config.TRAIN_CSV_PATH:
        val_csv_path = resolve_csv_path(Config.VAL_CSV_PATH, Config.VAL_FILE_PATTERN)
        dataset_base = dataset_base_name_from_csv(val_csv_path)
        train_csv_path = val_csv_path.with_name(f"{dataset_base}_train.csv")
        if not train_csv_path.exists():
            raise FileNotFoundError(f"未找到与 val 配套的 train 文件: {train_csv_path}")
        return train_csv_path, val_csv_path, dataset_base

    return resolve_latest_complete_dataset_paths()


def configure_model_dir(dataset_base: str) -> Path:
    model_run_name = build_compact_artifact_name(dataset_base, prefix="model")
    model_dir = Config.MODEL_ROOT_DIR / model_run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    Config.MODEL_DIR = model_dir
    Config.SAVE_DIR = model_dir
    return model_dir


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_amp_autocast_context(enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.amp.autocast(device_type="cuda", enabled=True)


def build_grad_scaler(enabled: bool):
    return torch.amp.GradScaler(device=Config.DEVICE.type, enabled=enabled)


def save_training_metadata(metadata: dict) -> None:
    path = Config.MODEL_DIR / "training_metadata.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    print(f">>> Training metadata saved to: {path}")


def validate_dataframe(df: pd.DataFrame, csv_path: Path) -> None:
    required_cols = Config.BASE_SCALAR_COLS + [Config.TXT_COL, Config.LABEL_COL, Config.STATUS_COL]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"CSV 文件缺少必要列: {missing_cols}，源文件: {csv_path}")


def filter_valid_rows(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df[df[Config.STATUS_COL] == "ok"].copy()
    filtered = filtered.dropna(subset=Config.BASE_SCALAR_COLS + [Config.TXT_COL, Config.LABEL_COL])
    return filtered.reset_index(drop=True)


def parse_damper_layout_flags(layout_value, num_floors: int, layout_width: int) -> list[int]:
    floor_count = max(0, min(int(num_floors), int(layout_width)))
    flags = [0] * int(layout_width)
    if floor_count <= 0:
        return flags

    if layout_value is None or (isinstance(layout_value, float) and np.isnan(layout_value)):
        parsed_bits = [1] * floor_count
    else:
        text = str(layout_value).strip()
        bits = re.findall(r"[01]", text)
        if bits:
            parsed_bits = [int(bit) for bit in bits[:floor_count]]
            if len(parsed_bits) < floor_count:
                parsed_bits.extend([1] * (floor_count - len(parsed_bits)))
        else:
            parsed_bits = [1] * floor_count

    flags[:floor_count] = parsed_bits[:floor_count]
    return flags


def build_scalar_feature_frame(df: pd.DataFrame, layout_width: int) -> tuple[pd.DataFrame, list[str]]:
    feature_df = df[Config.BASE_SCALAR_COLS].copy()
    layout_feature_names = [f"damper_story_{idx}" for idx in range(1, int(layout_width) + 1)]
    layout_matrix = np.zeros((len(df), int(layout_width)), dtype=np.float32)

    for row_idx, row in enumerate(df.itertuples(index=False)):
        num_floors = int(getattr(row, "num_floors"))
        layout_value = getattr(row, Config.DAMPER_LAYOUT_COL, None) if hasattr(row, Config.DAMPER_LAYOUT_COL) else None
        layout_matrix[row_idx, :] = parse_damper_layout_flags(layout_value, num_floors, layout_width)

    for col_idx, feature_name in enumerate(layout_feature_names):
        feature_df[feature_name] = layout_matrix[:, col_idx]

    feature_df["damper_install_count"] = layout_matrix.sum(axis=1)
    feature_df["damper_install_ratio"] = np.divide(
        feature_df["damper_install_count"].astype(np.float32),
        np.maximum(feature_df["num_floors"].astype(np.float32), 1.0),
    )

    scalar_feature_names = Config.BASE_SCALAR_COLS + layout_feature_names + [
        "damper_install_count",
        "damper_install_ratio",
    ]
    return feature_df[scalar_feature_names], scalar_feature_names


def _build_target_bin_series(labels: pd.Series) -> pd.Series:
    unique_count = int(labels.nunique())
    if unique_count <= 1:
        return pd.Series(np.zeros(len(labels), dtype=int), index=labels.index)

    q = min(Config.TARGET_BIN_COUNT, unique_count)
    try:
        bins = pd.qcut(labels, q=q, labels=False, duplicates="drop")
    except ValueError:
        bins = pd.Series(np.zeros(len(labels), dtype=int), index=labels.index)

    return pd.Series(np.asarray(bins, dtype=np.int64), index=labels.index)


def build_train_sampler(train_df: pd.DataFrame):
    if not Config.USE_WEIGHTED_SAMPLER:
        return None, {"enabled": False}

    floor_series = train_df["num_floors"].round().astype(int).astype(str)
    target_bins = _build_target_bin_series(train_df[Config.LABEL_COL])
    balance_keys = floor_series + "_bin" + target_bins.astype(str)

    counts = balance_keys.value_counts()
    median_count = float(counts.median())
    weights = balance_keys.map(lambda key: (median_count / counts[key]) ** Config.SAMPLER_POWER)
    weights = np.clip(
        weights.to_numpy(dtype=np.float64),
        Config.SAMPLER_MIN_WEIGHT,
        Config.SAMPLER_MAX_WEIGHT,
    )

    sampler = WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )

    sampler_summary = {
        "enabled": True,
        "target_bin_count": int(target_bins.nunique()),
        "joint_group_count": int(balance_keys.nunique()),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "weight_mean": float(weights.mean()),
    }
    return sampler, sampler_summary


def calculate_regression_metrics(y_true_raw: np.ndarray, y_pred_raw: np.ndarray) -> dict[str, float]:
    errors = y_pred_raw - y_true_raw
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_true_raw - np.mean(y_true_raw)) ** 2))
    r2 = 0.0 if ss_tot <= 0.0 else float(1.0 - ss_res / ss_tot)
    return {"mae": mae, "rmse": rmse, "r2": r2}


def infer_sequence_length(train_df: pd.DataFrame, val_df: pd.DataFrame) -> int:
    lengths: list[int] = []
    for df in (train_df, val_df):
        if Config.WAVE_LENGTH_COL not in df.columns:
            continue
        series = pd.to_numeric(df[Config.WAVE_LENGTH_COL], errors="coerce").dropna()
        if series.empty:
            continue
        lengths.append(int(series.max()))

    if not lengths:
        print(f">>> Using default sequence length: {Config.SEQ_LENGTH}")
        return int(Config.SEQ_LENGTH)

    inferred = max(lengths)
    if inferred <= 0:
        print(f">>> Invalid inferred sequence length, fallback to default: {Config.SEQ_LENGTH}")
        return int(Config.SEQ_LENGTH)

    print(f">>> Inferred sequence length from dataset: {inferred}")
    return int(inferred)


def prepare_data():
    train_csv_path, val_csv_path, dataset_base = resolve_dataset_paths()
    model_dir = configure_model_dir(dataset_base)
    print(f">>> Using dataset run:       {dataset_base}")
    print(f">>> Loading training CSV from: {train_csv_path}")
    print(f">>> Loading validation CSV from: {val_csv_path}")
    print(f">>> Dataset search dirs:    {format_dataset_dir_text()}")
    print(f">>> Model run name:         {model_dir.name}")
    print(f">>> Model artifacts dir:    {model_dir}")

    try:
        train_df = pd.read_csv(train_csv_path, low_memory=False)
        val_df = pd.read_csv(val_csv_path, low_memory=False)
    except Exception as exc:
        raise RuntimeError(f"Error reading CSV: {exc}")

    validate_dataframe(train_df, train_csv_path)
    validate_dataframe(val_df, val_csv_path)
    train_df = filter_valid_rows(train_df)
    val_df = filter_valid_rows(val_df)
    Config.SEQ_LENGTH = infer_sequence_length(train_df, val_df)
    train_df = sample_dataframe_by_group(train_df, Config.TXT_COL, Config.DATA_USE_RATIO, Config.SEED)

    train_txt_paths = train_df[Config.TXT_COL].astype(str).values
    val_txt_paths = val_df[Config.TXT_COL].astype(str).values
    train_labels = train_df[Config.LABEL_COL].values.astype(np.float32)
    val_labels = val_df[Config.LABEL_COL].values.astype(np.float32)
    layout_width = int(max(Config.MAX_DAMPER_FLOORS, train_df["num_floors"].max(), val_df["num_floors"].max()))
    train_scalar_df, scalar_feature_names = build_scalar_feature_frame(train_df, layout_width=layout_width)
    val_scalar_df, _ = build_scalar_feature_frame(val_df, layout_width=layout_width)
    Config.SCALAR_COLS = list(scalar_feature_names)
    print(f">>> Scalar feature columns ({len(scalar_feature_names)}): {scalar_feature_names}")
    train_scalars_raw = train_scalar_df.values.astype(np.float32)
    val_scalars_raw = val_scalar_df.values.astype(np.float32)

    train_unique_txt_paths = list(dict.fromkeys(train_txt_paths))
    val_unique_txt_paths = list(dict.fromkeys(val_txt_paths))
    print(f">>> Unique train txt files: {len(train_unique_txt_paths)}")
    print(f">>> Unique val txt files: {len(val_unique_txt_paths)}")

    print(">>> Fitting StandardScaler on training scalars...")
    scalar_scaler = StandardScaler()
    train_scalars_norm = scalar_scaler.fit_transform(train_scalars_raw)
    val_scalars_norm = scalar_scaler.transform(val_scalars_raw)

    scalar_scaler_path = model_dir / "scalar_scaler.pkl"
    joblib.dump(scalar_scaler, scalar_scaler_path)
    print(f">>> Scalar scaler saved to {scalar_scaler_path}")

    train_cache = SeismicDataCache(train_unique_txt_paths, fit_scaler=True, cache_name="train")
    seismic_scaler = train_cache.get_scaler()
    seismic_scaler_path = model_dir / "seismic_scaler.pkl"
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

    pin_memory = Config.DEVICE.type == "cuda"
    persistent_workers = Config.NUM_WORKERS > 0
    sampler, sampler_summary = build_train_sampler(train_df)
    train_drop_last = len(train_dataset) > Config.BATCH_SIZE and len(train_dataset) % Config.BATCH_SIZE == 1
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=train_drop_last,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    metadata = {
        "dataset_base": dataset_base,
        "model_run_name": model_dir.name,
        "train_csv_path": str(train_csv_path),
        "val_csv_path": str(val_csv_path),
        "dataset_search_dirs": [str(path) for path in get_existing_dataset_dirs()],
        "model_dir": str(model_dir),
        "txt_col": Config.TXT_COL,
        "damper_layout_col": Config.DAMPER_LAYOUT_COL,
        "layout_feature_width": int(layout_width),
        "label_col": Config.LABEL_COL,
        "scale_target": Config.SCALE_TARGET,
        "label_scale": Config.LABEL_SCALE,
        "sequence_length": int(Config.SEQ_LENGTH),
        "window_size": int(Config.WINDOW_SIZE),
        "base_scalar_cols": list(Config.BASE_SCALAR_COLS),
        "scalar_feature_names": list(scalar_feature_names),
        "num_scalar_features": int(len(scalar_feature_names)),
        "best_weights_name": "best_lstm_model.pth",
        "last_weights_name": "multimodal_lstm_model.pth",
        "final_weights_name": "multimodal_lstm_model.pth",
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "train_unique_waves": int(len(train_unique_txt_paths)),
        "val_unique_waves": int(len(val_unique_txt_paths)),
        "use_weighted_sampler": bool(Config.USE_WEIGHTED_SAMPLER),
        "sampler_summary": sampler_summary,
        "train_drop_last": bool(train_drop_last),
    }

    return train_loader, val_loader, metadata


def train():
    set_global_seed(Config.SEED)
    train_loader, val_loader, metadata = prepare_data()
    use_amp = Config.USE_AMP and Config.DEVICE.type == "cuda"

    model = MultimodalLSTMPredictor(num_scalars=int(metadata["num_scalar_features"])).to(Config.DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n>>> Model Architecture:")
    print(model)
    print(f"\n>>> Total parameters: {total_params:,}")
    print(f">>> Trainable parameters: {trainable_params:,}\n")

    metadata.update(
        {
            "model_family": "multimodal_lstm_gru",
            "best_weights_name": "best_lstm_model.pth",
            "last_weights_name": "multimodal_lstm_model.pth",
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "optimizer": "AdamW",
            "loss": "SmoothL1Loss",
            "learning_rate": Config.LEARNING_RATE,
            "weight_decay": Config.WEIGHT_DECAY,
            "batch_size": Config.BATCH_SIZE,
            "use_amp": bool(use_amp),
            "architecture": {
                "input_dim": Config.LSTM_INPUT_DIM,
                "hidden_size": Config.LSTM_HIDDEN_SIZE,
                "num_layers": Config.LSTM_NUM_LAYERS,
                "lstm_dropout": Config.LSTM_DROPOUT,
                "projector_dim": Config.LSTM_PROJECTOR_DIM,
                "projector_dropout": Config.LSTM_PROJECTOR_DROPOUT,
                "scalar_layers": Config.MLP_HIDDEN_LAYERS,
                "scalar_dropout": Config.MLP_DROPOUT,
                "head_hidden_dims": Config.HEAD_HIDDEN_DIMS,
                "head_dropout": Config.HEAD_DROPOUT,
            },
        }
    )
    save_training_metadata(metadata)

    criterion = nn.SmoothL1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=Config.SCHEDULER_FACTOR,
        patience=Config.SCHEDULER_PATIENCE,
        min_lr=Config.MIN_LR,
    )
    scaler = build_grad_scaler(use_amp)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_mae_raw": [],
        "val_rmse_raw": [],
        "val_r2": [],
        "lr": [],
    }
    best_val_mae_raw = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    early_stop_counter = 0

    print(f"\n>>> Start Training for {Config.NUM_EPOCHS} epochs...")
    print(f"    AMP: {'ON' if use_amp else 'OFF'} | Early Stopping patience: {Config.EARLY_STOPPING_PATIENCE}")
    start_time = time.time()

    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        train_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{Config.NUM_EPOCHS} [Train]")
        for seismic, scalars, labels in loop:
            seismic = seismic.to(Config.DEVICE, non_blocking=True)
            scalars = scalars.to(Config.DEVICE, non_blocking=True)
            labels = labels.to(Config.DEVICE, non_blocking=True).unsqueeze(1)

            optimizer.zero_grad(set_to_none=True)
            with build_amp_autocast_context(use_amp):
                preds = model(seismic, scalars)
                loss = criterion(preds, labels)

            scaler.scale(loss).backward()
            if Config.GRAD_CLIP_NORM is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * seismic.size(0)
            loop.set_postfix(loss=f"{loss.item():.4f}")

        epoch_train_loss = train_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        pred_batches = []
        true_batches = []
        with torch.no_grad():
            for seismic, scalars, labels in val_loader:
                seismic = seismic.to(Config.DEVICE, non_blocking=True)
                scalars = scalars.to(Config.DEVICE, non_blocking=True)
                labels = labels.to(Config.DEVICE, non_blocking=True).unsqueeze(1)

                with build_amp_autocast_context(use_amp):
                    preds = model(seismic, scalars)
                    loss = criterion(preds, labels)

                val_loss += loss.item() * seismic.size(0)
                pred_batches.append(preds.detach().cpu().numpy().reshape(-1))
                true_batches.append(labels.detach().cpu().numpy().reshape(-1))

        epoch_val_loss = val_loss / len(val_loader.dataset)
        pred_scaled = np.concatenate(pred_batches).astype(np.float32)
        true_scaled = np.concatenate(true_batches).astype(np.float32)
        if Config.SCALE_TARGET:
            pred_raw = pred_scaled / Config.LABEL_SCALE
            true_raw = true_scaled / Config.LABEL_SCALE
        else:
            pred_raw = pred_scaled
            true_raw = true_scaled

        metrics = calculate_regression_metrics(true_raw, pred_raw)
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(epoch_val_loss)

        history["train_loss"].append(float(epoch_train_loss))
        history["val_loss"].append(float(epoch_val_loss))
        history["val_mae_raw"].append(metrics["mae"])
        history["val_rmse_raw"].append(metrics["rmse"])
        history["val_r2"].append(metrics["r2"])
        history["lr"].append(current_lr)

        improved = (metrics["mae"] < best_val_mae_raw) or (
            np.isclose(metrics["mae"], best_val_mae_raw) and epoch_val_loss < best_val_loss
        )
        if improved:
            best_val_mae_raw = metrics["mae"]
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            early_stop_counter = 0
            torch.save(model.state_dict(), Config.SAVE_DIR / "best_lstm_model.pth")
            tqdm.write(f"  >> Best model saved (Val MAE: {best_val_mae_raw:.6f})")
        else:
            early_stop_counter += 1

        tqdm.write(
            f"Ep {epoch + 1}: "
            f"Train SmoothL1={epoch_train_loss:.4f} | "
            f"Val SmoothL1={epoch_val_loss:.4f} | "
            f"Val MAE={metrics['mae']:.6f} | "
            f"Val RMSE={metrics['rmse']:.6f} | "
            f"Val R2={metrics['r2']:.4f} | "
            f"LR={current_lr:.2e} | "
            f"EarlyStop={early_stop_counter}/{Config.EARLY_STOPPING_PATIENCE}"
        )

        if early_stop_counter >= Config.EARLY_STOPPING_PATIENCE:
            tqdm.write(f"\n>>> Early stopping triggered at epoch {epoch + 1}.")
            break

    final_model_path = Config.SAVE_DIR / "multimodal_lstm_model.pth"
    torch.save(model.state_dict(), final_model_path)
    total_minutes = (time.time() - start_time) / 60.0

    metadata.update(
        {
            "best_epoch": int(best_epoch),
            "best_val_mae_raw": float(best_val_mae_raw),
            "best_val_loss": float(best_val_loss),
            "total_train_minutes": float(total_minutes),
            "history_keys": list(history.keys()),
        }
    )
    save_training_metadata(metadata)

    history_path = Config.MODEL_DIR / "training_history.json"
    with history_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=2)
    print(f">>> Training history saved to: {history_path}")

    print(f"\n>>> Training Complete. Model saved to {final_model_path}")
    print(f">>> Best model saved with Val MAE: {best_val_mae_raw:.6f} at epoch {best_epoch}")
    print(f">>> Total Time: {total_minutes:.1f} mins")

    return history


def plot_results(history):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(history["train_loss"], label="Train Loss (SmoothL1)")
    plt.plot(history["val_loss"], label="Val Loss (SmoothL1)")
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(history["val_mae_raw"], label="Val MAE", color="orange")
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
    if Config.SCALE_TARGET:
        print("\n提示: 模型训练目标已放大 1000 倍。")
        print("例如: 模型输出 5.0，实际代表 drift ratio 为 0.005。")
