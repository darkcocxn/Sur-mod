# -*- coding: utf-8 -*-
"""
1D-CNN 多模态训练脚本（三阶段数据集，残差 FiLM 优化版，3 到 7 层）

优化方案
1. 将基础 1D-CNN 替换为残差时程序列分支，使用双池化（AdaptiveAvgPool1d +
   AdaptiveMaxPool1d）替代大尺寸 Flatten，减少参数量并保留更稳定的全局响应特征；
2. 将结构标量分支改为 LayerNorm + MLP，并用 FiLM + gate 对时程序列特征做条件调制，
   让不同层数、刚度和屈服力条件直接影响时程序列特征提取；
3. 训练损失从 MSE 改为 SmoothL1Loss，降低少量高漂移样本对梯度的破坏性，同时保留
   连续回归能力；
4. 对训练集启用 floor × drift quantile 联合加权采样，缓解不同楼层和高漂移尾部样本
   占比不足的问题；
5. 训练策略增加 AMP、梯度裁剪、AdamW、EMA 权重、ReduceLROnPlateau、
   Early Stopping，提高训练稳定性并减少无效 epoch；
6. 继续直接适配三阶段数据集：
   - 使用独立的 train / val CSV；
   - 标签使用 `max_drift_ratio_raw`；
   - 自动过滤 `analysis_status != ok` 的失败样本；
   - 保存 scaler、最优权重和 training_metadata，供匹配测试脚本直接复用。
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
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


DEFAULT_DATASET_DIR_NAMES = ("CSV-dataset", "数据集")


class Config:
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parent.parent
    CSV_DIR_CANDIDATES = (
        PROJECT_ROOT / DEFAULT_DATASET_DIR_NAMES[0],
        PROJECT_ROOT / DEFAULT_DATASET_DIR_NAMES[1],
    )
    CSV_DIR = next((path for path in CSV_DIR_CANDIDATES if path.exists()), CSV_DIR_CANDIDATES[0])
    MODEL_ROOT_DIR = SCRIPT_DIR / "model-1dcnn-3stage-rf-3to7"
    MODEL_DIR = MODEL_ROOT_DIR
    UNIQUE_MODEL_RUN_DIR = True

    TRAIN_CSV_PATH = None
    VAL_CSV_PATH = None
    DATASET_PREFIX = "opensees_surrogate_dataset_floors_3_to_7_"
    TRAIN_FILE_PATTERN = f"{DATASET_PREFIX}*_train.csv"
    VAL_FILE_PATTERN = f"{DATASET_PREFIX}*_val.csv"

    BASE_SCALAR_COLS = ["num_floors", "floor_mass", "floor_height", "k_base_1_4", "Fy_add"]
    DAMPER_LAYOUT_COL = "damper_layout"
    MAX_DAMPER_FLOORS = 7
    TXT_COL = "txt_path"
    LABEL_COL = "max_drift_ratio_raw"
    STATUS_COL = "analysis_status"
    WAVE_LENGTH_COL = "wave_length"
    LABEL_SCALE = 1000.0
    SCALE_TARGET = True
    DATA_USE_RATIO = 1.0

    BATCH_SIZE = 192
    LEARNING_RATE = 1.5e-4
    WEIGHT_DECAY = 3e-5
    NUM_EPOCHS = 160
    EARLY_STOPPING_PATIENCE = 24
    SCHEDULER_FACTOR = 0.5
    SCHEDULER_PATIENCE = 5
    MIN_LR = 5e-7
    WARMUP_EPOCHS = 5
    WARMUP_START_FACTOR = 0.25
    GRAD_CLIP_NORM = 0.8
    SMOOTH_L1_BETA = 1.0
    USE_EMA = True
    EMA_DECAY = 0.995
    USE_AMP = True

    SEQ_LENGTH = 6000

    CNN1D_STEM_CHANNELS = 32
    CNN1D_STEM_KERNEL_SIZE = 15
    CNN1D_STEM_STRIDE = 2
    CNN1D_CHANNELS = [32, 64, 128, 192]
    CNN1D_KERNEL_SIZE = 7
    CNN1D_POOL_SIZES = [2, 2, 2, 2]
    CNN1D_DROPOUT = 0.12
    CNN1D_OUTPUT_DIM = 192

    SCALAR_MLP_LAYERS = [64, 128]
    SCALAR_MLP_DROPOUT = 0.10

    HEAD_HIDDEN_DIMS = [192, 64]
    HEAD_DROPOUT = 0.25
    FILM_IDENTITY_INIT = True
    FILM_GATE_INIT_BIAS = 3.0

    USE_WEIGHTED_SAMPLER = True
    TARGET_BIN_COUNT = 8
    SAMPLER_POWER = 0.75
    SAMPLER_MIN_WEIGHT = 0.35
    SAMPLER_MAX_WEIGHT = 6.0

    SEED = 42
    NUM_WORKERS = 0
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

print(f"Running on device: {Config.DEVICE}")
Config.MODEL_ROOT_DIR.mkdir(parents=True, exist_ok=True)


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


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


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
    base_model_run_name = build_compact_artifact_name(dataset_base, prefix="model")
    if Config.UNIQUE_MODEL_RUN_DIR:
        model_run_name = f"{base_model_run_name}-train{time.strftime('%Y%m%d-%H%M%S')}"
    else:
        model_run_name = base_model_run_name
    model_dir = Config.MODEL_ROOT_DIR / model_run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    Config.MODEL_DIR = model_dir
    return model_dir


def build_amp_autocast_context(enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.amp.autocast(device_type="cuda", enabled=True)


def build_grad_scaler(enabled: bool):
    return torch.amp.GradScaler(device=Config.DEVICE.type, enabled=enabled)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = {
            name: tensor.detach().clone()
            for name, tensor in model.state_dict().items()
        }
        self.backup: dict[str, torch.Tensor] | None = None

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            for name, tensor in model.state_dict().items():
                tensor = tensor.detach()
                shadow_tensor = self.shadow[name]
                if torch.is_floating_point(shadow_tensor):
                    shadow_tensor.mul_(self.decay).add_(tensor, alpha=1.0 - self.decay)
                else:
                    shadow_tensor.copy_(tensor)

    def store(self, model: nn.Module) -> None:
        self.backup = {
            name: tensor.detach().clone()
            for name, tensor in model.state_dict().items()
        }

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)

    def restore(self, model: nn.Module) -> None:
        if self.backup is None:
            return
        model.load_state_dict(self.backup, strict=True)
        self.backup = None

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: tensor.detach().clone()
            for name, tensor in self.shadow.items()
        }


def apply_lr_warmup(optimizer: optim.Optimizer, epoch_idx: int) -> None:
    if Config.WARMUP_EPOCHS <= 0 or epoch_idx >= Config.WARMUP_EPOCHS:
        return

    progress = float(epoch_idx + 1) / float(Config.WARMUP_EPOCHS)
    factor = Config.WARMUP_START_FACTOR + (1.0 - Config.WARMUP_START_FACTOR) * progress
    for param_group in optimizer.param_groups:
        param_group["lr"] = Config.LEARNING_RATE * factor


def validate_dataframe(df: pd.DataFrame, csv_path: Path) -> None:
    required_cols = Config.BASE_SCALAR_COLS + [Config.TXT_COL, Config.LABEL_COL, Config.STATUS_COL]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"CSV 文件缺少必要列: {missing_cols}，源文件: {csv_path}")


def filter_valid_rows(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df[df[Config.STATUS_COL] == "ok"].copy()
    filtered = filtered.dropna(subset=Config.BASE_SCALAR_COLS + [Config.TXT_COL, Config.LABEL_COL])
    filtered = filtered.reset_index(drop=True)
    return filtered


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


def sample_dataframe(df: pd.DataFrame, ratio: float, seed: int) -> pd.DataFrame:
    if ratio >= 1.0:
        print(f">>> Using 100% of rows: {len(df)}")
        return df.reset_index(drop=True)

    rng = np.random.RandomState(seed)
    n_rows = max(2, min(len(df), int(round(len(df) * ratio))))
    indices = rng.choice(len(df), size=n_rows, replace=False)
    sampled = df.iloc[np.sort(indices)].reset_index(drop=True)
    print(f">>> Using {ratio * 100:.1f}% rows: {len(sampled)}/{len(df)}")
    return sampled


def load_seismic_data(txt_path: str) -> np.ndarray:
    try:
        data = np.loadtxt(txt_path, dtype=np.float32)
        if data.ndim > 1:
            data = data.reshape(-1)
        if len(data) >= Config.SEQ_LENGTH:
            return data[: Config.SEQ_LENGTH]
        padded = np.zeros(Config.SEQ_LENGTH, dtype=np.float32)
        padded[: len(data)] = data
        return padded
    except Exception as exc:
        print(f"Warning: Error loading {txt_path}: {exc}")
        return np.zeros(Config.SEQ_LENGTH, dtype=np.float32)


class SeismicDataCache:
    def __init__(self, unique_txt_paths: list[str], fit_scaler: bool = True, scaler=None, cache_name: str = "cache"):
        if not fit_scaler and scaler is None:
            raise ValueError("fit_scaler=False 时必须提供已拟合的 scaler。")

        self.path_to_idx: dict[str, int] = {}
        self.scaler = scaler

        print(f">>> Loading {len(unique_txt_paths)} unique seismic files for {cache_name}...")
        all_seismic = []
        for idx, path in enumerate(tqdm(unique_txt_paths, desc=f"Loading {cache_name} txt files")):
            data = load_seismic_data(path)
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

    def get_by_path(self, txt_path: str) -> np.ndarray:
        return self.seismic_cache[self.path_to_idx[txt_path]]

    def get_scaler(self):
        return self.scaler


class TrainDataset(Dataset):
    def __init__(self, txt_paths, scalar_data, labels, cache):
        self.txt_paths = txt_paths
        self.scalar_data = torch.tensor(scalar_data, dtype=torch.float32)
        if Config.SCALE_TARGET:
            labels = labels * Config.LABEL_SCALE
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.cache = cache
        print(f">>> Dataset size: {len(self.txt_paths)} samples")

    def __len__(self):
        return len(self.txt_paths)

    def __getitem__(self, idx):
        seismic = self.cache.get_by_path(self.txt_paths[idx])
        seismic = torch.tensor(seismic, dtype=torch.float32).unsqueeze(0)
        scalars = self.scalar_data[idx]
        label = self.labels[idx]
        return seismic, scalars, label


class ResidualConvBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, pool_size: int, dropout: float):
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(pool_size) if pool_size > 1 else nn.Identity()
        self.dropout = nn.Dropout(Config.CNN1D_DROPOUT)

        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act(out + identity)
        out = self.pool(out)
        out = self.dropout(out)
        return out


class SeismicResidual1DCNNBranch(nn.Module):
    def __init__(self):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(
                1,
                Config.CNN1D_STEM_CHANNELS,
                kernel_size=Config.CNN1D_STEM_KERNEL_SIZE,
                stride=Config.CNN1D_STEM_STRIDE,
                padding=Config.CNN1D_STEM_KERNEL_SIZE // 2,
                bias=False,
            ),
            nn.BatchNorm1d(Config.CNN1D_STEM_CHANNELS),
            nn.ReLU(inplace=True),
        )

        blocks = []
        in_channels = Config.CNN1D_STEM_CHANNELS
        for out_channels, pool_size in zip(Config.CNN1D_CHANNELS, Config.CNN1D_POOL_SIZES):
            blocks.append(
                ResidualConvBlock1D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=Config.CNN1D_KERNEL_SIZE,
                    pool_size=pool_size,
                    dropout=Config.CNN1D_DROPOUT,
                )
            )
            in_channels = out_channels

        self.blocks = nn.Sequential(*blocks)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.projector = nn.Sequential(
            nn.Linear(in_channels * 2, Config.CNN1D_OUTPUT_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(Config.CNN1D_DROPOUT),
        )

        self.feature_channels = in_channels
        self.output_dim = Config.CNN1D_OUTPUT_DIM

    def extract_features(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return x

    def pool_features(self, x):
        avg_features = self.avg_pool(x).squeeze(-1)
        max_features = self.max_pool(x).squeeze(-1)
        return torch.cat((avg_features, max_features), dim=1)

    def project_features(self, pooled_features):
        return self.projector(pooled_features)

    def forward(self, x):
        feature_map = self.extract_features(x)
        pooled_features = self.pool_features(feature_map)
        return self.project_features(pooled_features)


class ScalarMLPBranch(nn.Module):
    def __init__(self, num_scalars: int):
        super().__init__()

        layers = []
        prev_dim = num_scalars
        for hidden_dim in Config.SCALAR_MLP_LAYERS:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Dropout(Config.SCALAR_MLP_DROPOUT),
                ]
            )
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.output_dim = prev_dim

    def forward(self, x):
        return self.mlp(x)


class MultimodalResidualFiLMPredictor(nn.Module):
    def __init__(self, num_scalars: int):
        super().__init__()

        self.seismic_branch = SeismicResidual1DCNNBranch()
        self.scalar_branch = ScalarMLPBranch(num_scalars=num_scalars)

        self.film = nn.Linear(
            self.scalar_branch.output_dim,
            self.seismic_branch.feature_channels * 2,
        )
        self.gate = nn.Sequential(
            nn.Linear(self.scalar_branch.output_dim, self.seismic_branch.feature_channels),
            nn.Sigmoid(),
        )

        fusion_dim = self.seismic_branch.output_dim + self.scalar_branch.output_dim
        head_h = Config.HEAD_HIDDEN_DIMS

        self.head = nn.Sequential(
            nn.Linear(fusion_dim, head_h[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(Config.HEAD_DROPOUT),
            nn.Linear(head_h[0], head_h[1]),
            nn.ReLU(inplace=True),
            nn.Linear(head_h[1], 1),
        )

        self._initialize_stable_modulation()

    def _initialize_stable_modulation(self) -> None:
        if Config.FILM_IDENTITY_INIT:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

        nn.init.zeros_(self.gate[0].weight)
        nn.init.constant_(self.gate[0].bias, Config.FILM_GATE_INIT_BIAS)

    def forward(self, seismic, scalars):
        x_scalar = self.scalar_branch(scalars)

        seismic_map = self.seismic_branch.extract_features(seismic)
        gamma, beta = self.film(x_scalar).chunk(2, dim=1)
        gate = self.gate(x_scalar)

        seismic_map = seismic_map * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        seismic_map = seismic_map * gate.unsqueeze(-1)

        pooled_features = self.seismic_branch.pool_features(seismic_map)
        x_seismic = self.seismic_branch.project_features(pooled_features)

        x_fused = torch.cat((x_seismic, x_scalar), dim=1)
        return self.head(x_fused)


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
        return None, None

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


def prepare_data():
    train_csv_path, val_csv_path, dataset_base = resolve_dataset_paths()
    model_dir = configure_model_dir(dataset_base)
    print(f">>> Using dataset run:       {dataset_base}")
    print(f">>> Loading train CSV from: {train_csv_path}")
    print(f">>> Loading val CSV from:   {val_csv_path}")
    print(f">>> Dataset search dirs:    {format_dataset_dir_text()}")
    print(f">>> Model run name:         {model_dir.name}")
    print(f">>> Model artifacts dir:    {model_dir}")

    train_df = pd.read_csv(train_csv_path, low_memory=False)
    val_df = pd.read_csv(val_csv_path, low_memory=False)

    validate_dataframe(train_df, train_csv_path)
    validate_dataframe(val_df, val_csv_path)

    train_df = filter_valid_rows(train_df)
    val_df = filter_valid_rows(val_df)
    Config.SEQ_LENGTH = infer_sequence_length(train_df, val_df)
    train_df = sample_dataframe(train_df, Config.DATA_USE_RATIO, Config.SEED)

    train_txt_paths = train_df[Config.TXT_COL].astype(str).values
    val_txt_paths = val_df[Config.TXT_COL].astype(str).values
    train_labels = train_df[Config.LABEL_COL].values.astype(np.float32)
    val_labels = val_df[Config.LABEL_COL].values.astype(np.float32)
    layout_width = int(
        max(
            Config.MAX_DAMPER_FLOORS,
            train_df["num_floors"].max(),
            val_df["num_floors"].max(),
        )
    )
    train_scalar_df, scalar_feature_names = build_scalar_feature_frame(train_df, layout_width=layout_width)
    val_scalar_df, _ = build_scalar_feature_frame(val_df, layout_width=layout_width)
    print(f">>> Scalar feature columns ({len(scalar_feature_names)}): {scalar_feature_names}")

    train_scalars_raw = train_scalar_df.values.astype(np.float32)
    val_scalars_raw = val_scalar_df.values.astype(np.float32)

    train_unique_txt_paths = list(dict.fromkeys(train_txt_paths))
    val_unique_txt_paths = list(dict.fromkeys(val_txt_paths))
    print(f">>> Unique train txt files: {len(train_unique_txt_paths)}")
    print(f">>> Unique val txt files:   {len(val_unique_txt_paths)}")
    print(f">>> Train samples: {len(train_df)} | Val samples: {len(val_df)}")

    scalar_scaler = StandardScaler()
    train_scalars_norm = scalar_scaler.fit_transform(train_scalars_raw)
    val_scalars_norm = scalar_scaler.transform(val_scalars_raw)
    joblib.dump(scalar_scaler, Config.MODEL_DIR / "scalar_scaler.pkl")
    print(f">>> Scalar scaler saved to: {Config.MODEL_DIR / 'scalar_scaler.pkl'}")

    train_cache = SeismicDataCache(train_unique_txt_paths, fit_scaler=True, cache_name="train")
    seismic_scaler = train_cache.get_scaler()
    joblib.dump(seismic_scaler, Config.MODEL_DIR / "seismic_scaler.pkl")
    print(f">>> Seismic scaler saved to: {Config.MODEL_DIR / 'seismic_scaler.pkl'}")

    val_cache = SeismicDataCache(
        val_unique_txt_paths,
        fit_scaler=False,
        scaler=seismic_scaler,
        cache_name="val",
    )

    train_dataset = TrainDataset(train_txt_paths, train_scalars_norm, train_labels, train_cache)
    val_dataset = TrainDataset(val_txt_paths, val_scalars_norm, val_labels, val_cache)

    pin_memory = Config.DEVICE.type == "cuda"
    sampler, sampler_summary = build_train_sampler(train_df)
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin_memory,
    )

    metadata = {
        "dataset_base": dataset_base,
        "model_run_name": model_dir.name,
        "unique_model_run_dir": Config.UNIQUE_MODEL_RUN_DIR,
        "train_csv_path": str(train_csv_path),
        "val_csv_path": str(val_csv_path),
        "dataset_search_dirs": [str(path) for path in get_existing_dataset_dirs()],
        "model_dir": str(model_dir),
        "damper_layout_col": Config.DAMPER_LAYOUT_COL,
        "layout_feature_width": int(layout_width),
        "label_col": Config.LABEL_COL,
        "scale_target": Config.SCALE_TARGET,
        "label_scale": Config.LABEL_SCALE,
        "sequence_length": int(Config.SEQ_LENGTH),
        "base_scalar_cols": list(Config.BASE_SCALAR_COLS),
        "scalar_feature_names": list(scalar_feature_names),
        "num_scalar_features": int(len(scalar_feature_names)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "train_unique_waves": int(len(train_unique_txt_paths)),
        "val_unique_waves": int(len(val_unique_txt_paths)),
        "use_weighted_sampler": bool(Config.USE_WEIGHTED_SAMPLER),
        "sampler_summary": sampler_summary,
    }
    return train_loader, val_loader, metadata


def save_training_metadata(metadata: dict) -> None:
    path = Config.MODEL_DIR / "training_metadata.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)
    print(f">>> Training metadata saved to: {path}")


def train():
    set_global_seed(Config.SEED)
    train_loader, val_loader, metadata = prepare_data()
    use_amp = Config.USE_AMP and Config.DEVICE.type == "cuda"

    model = MultimodalResidualFiLMPredictor(num_scalars=int(metadata["num_scalar_features"])).to(Config.DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n>>> Model Architecture:")
    print(model)
    print(f"\n>>> Total parameters: {total_params:,}")
    print(f">>> Trainable parameters: {trainable_params:,}\n")

    metadata.update(
        {
            "model_family": "resfilm_optimized_1dcnn",
            "best_weights_name": "best_1dcnn_model.pth",
            "best_weights_are_ema": Config.USE_EMA,
            "last_weights_name": "multimodal_1dcnn_model.pth",
            "ema_weights_name": "ema_1dcnn_model.pth" if Config.USE_EMA else None,
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "optimizer": "AdamW",
            "loss": "SmoothL1Loss",
            "smooth_l1_beta": Config.SMOOTH_L1_BETA,
            "learning_rate": Config.LEARNING_RATE,
            "weight_decay": Config.WEIGHT_DECAY,
            "batch_size": Config.BATCH_SIZE,
            "grad_clip_norm": Config.GRAD_CLIP_NORM,
            "use_amp": bool(use_amp),
            "use_ema": Config.USE_EMA,
            "ema_decay": Config.EMA_DECAY if Config.USE_EMA else None,
            "warmup": {
                "epochs": Config.WARMUP_EPOCHS,
                "start_factor": Config.WARMUP_START_FACTOR,
            },
            "scheduler": {
                "type": "ReduceLROnPlateau",
                "factor": Config.SCHEDULER_FACTOR,
                "patience": Config.SCHEDULER_PATIENCE,
                "min_lr": Config.MIN_LR,
            },
            "sampler_params": {
                "target_bin_count": Config.TARGET_BIN_COUNT,
                "power": Config.SAMPLER_POWER,
                "min_weight": Config.SAMPLER_MIN_WEIGHT,
                "max_weight": Config.SAMPLER_MAX_WEIGHT,
            },
            "architecture": {
                "stem_channels": Config.CNN1D_STEM_CHANNELS,
                "stem_kernel_size": Config.CNN1D_STEM_KERNEL_SIZE,
                "stem_stride": Config.CNN1D_STEM_STRIDE,
                "channels": Config.CNN1D_CHANNELS,
                "kernel_size": Config.CNN1D_KERNEL_SIZE,
                "pool_sizes": Config.CNN1D_POOL_SIZES,
                "output_dim": Config.CNN1D_OUTPUT_DIM,
                "cnn_dropout": Config.CNN1D_DROPOUT,
                "scalar_layers": Config.SCALAR_MLP_LAYERS,
                "scalar_dropout": Config.SCALAR_MLP_DROPOUT,
                "head_hidden_dims": Config.HEAD_HIDDEN_DIMS,
                "head_dropout": Config.HEAD_DROPOUT,
                "film_identity_init": Config.FILM_IDENTITY_INIT,
                "film_gate_init_bias": Config.FILM_GATE_INIT_BIAS,
            },
        }
    )
    save_training_metadata(metadata)

    criterion = nn.SmoothL1Loss(beta=Config.SMOOTH_L1_BETA)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=Config.SCHEDULER_FACTOR,
        patience=Config.SCHEDULER_PATIENCE,
        min_lr=Config.MIN_LR,
    )
    scaler = build_grad_scaler(use_amp)
    ema = ModelEMA(model, Config.EMA_DECAY) if Config.USE_EMA else None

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
    start_time = time.time()

    for epoch in range(Config.NUM_EPOCHS):
        apply_lr_warmup(optimizer, epoch)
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
            if ema is not None:
                ema.update(model)

            train_loss += loss.item() * seismic.size(0)
            loop.set_postfix(loss=f"{loss.item():.4f}")

        epoch_train_loss = train_loss / len(train_loader.dataset)

        if ema is not None:
            ema.store(model)
            ema.copy_to(model)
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
        if epoch + 1 > Config.WARMUP_EPOCHS:
            scheduler.step(epoch_val_loss)

        checkpoint_state = ema.state_dict() if ema is not None else model.state_dict()
        if ema is not None:
            ema.restore(model)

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
            torch.save(checkpoint_state, Config.MODEL_DIR / "best_1dcnn_model.pth")
            torch.save(checkpoint_state, Config.MODEL_DIR / "best_1dcnn_resfilm_optimized_model.pth")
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
            print(f">>> Early stopping triggered at epoch {epoch + 1}.")
            break

    torch.save(model.state_dict(), Config.MODEL_DIR / "multimodal_1dcnn_model.pth")
    torch.save(model.state_dict(), Config.MODEL_DIR / "multimodal_1dcnn_resfilm_optimized_model.pth")
    if ema is not None:
        torch.save(ema.state_dict(), Config.MODEL_DIR / "ema_1dcnn_model.pth")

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
        json.dump(history, file, indent=2, ensure_ascii=False)
    print(f">>> Training history saved to: {history_path}")

    print(f"\n>>> Training Complete. Model saved to {Config.MODEL_DIR / 'multimodal_1dcnn_model.pth'}")
    print(f">>> Best model saved with Val MAE: {best_val_mae_raw:.6f} at epoch {best_epoch}")
    print(f">>> Total Time: {total_minutes:.1f} mins")
    return history


def plot_results(history: dict) -> None:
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
    fig_path = Config.MODEL_DIR / "training_curves.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f">>> Training curves saved to {fig_path}")


if __name__ == "__main__":
    train_history = train()
    plot_results(train_history)
    if Config.SCALE_TARGET:
        print("\n提示: 模型训练目标已放大 1000 倍。")
        print("例如: 模型输出 5.0，实际代表 drift ratio 为 0.005。")
