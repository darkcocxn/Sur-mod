# -*- coding: utf-8 -*-
"""
1D-CNN 多模态模型测试脚本（三阶段数据集，残差 FiLM 优化版，3 到 7 层）

用于评估当前目录下适配 3 到 7 层三阶段数据集的残差 FiLM 训练脚本所生成的模型。

适配内容
1. 默认读取三阶段主动采样生成的 `*_test.csv`；
2. 标签默认使用连续值 `max_drift_ratio_raw`；
3. 自动过滤 `analysis_status != ok` 的失败样本；
4. 优先读取训练阶段保存的 `training_metadata.json`，对齐标签、缩放和文件模式；
5. 复用训练阶段保存的 `scalar_scaler.pkl`、`seismic_scaler.pkl` 和最优权重；
6. 输出预测明细、seed 重采样统计和误差图。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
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

    TEST_CSV_PATH = None
    DATASET_PREFIX = "opensees_surrogate_dataset_floors_3_to_7_"
    TEST_FILE_PATTERN = f"{DATASET_PREFIX}*_test.csv"

    MODEL_WEIGHTS_PATH = MODEL_DIR / "best_1dcnn_model.pth"
    SCALAR_SCALER_PATH = MODEL_DIR / "scalar_scaler.pkl"
    SEISMIC_SCALER_PATH = MODEL_DIR / "seismic_scaler.pkl"
    TRAINING_METADATA_PATH = MODEL_DIR / "training_metadata.json"

    BASE_SCALAR_COLS = ["num_floors", "floor_mass", "floor_height", "k_base_1_4", "Fy_add"]
    SCALAR_COLS = list(BASE_SCALAR_COLS)
    DAMPER_LAYOUT_COL = "damper_layout"
    MAX_DAMPER_FLOORS = 7
    TXT_COL = "txt_path"
    LABEL_COL = "max_drift_ratio_raw"
    STATUS_COL = "analysis_status"
    YIELDED_COL = "steel02_yielded"
    WAVE_LENGTH_COL = "wave_length"
    SCALE_FACTOR = 1000.0
    SCALE_TARGET = True
    SEQ_LENGTH = 6000
    POST_PROCESS_FACTOR = 1.17

    TEST_SEEDS = [42, 2026, 123]
    TEST_SAMPLE_RATIO = 0.8
    TEST_SAMPLE_WITH_REPLACEMENT = False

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

    BATCH_SIZE = 192
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0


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


def configure_model_artifact_paths(model_dir: Path) -> None:
    Config.MODEL_DIR = model_dir
    Config.MODEL_WEIGHTS_PATH = model_dir / "best_1dcnn_model.pth"
    Config.SCALAR_SCALER_PATH = model_dir / "scalar_scaler.pkl"
    Config.SEISMIC_SCALER_PATH = model_dir / "seismic_scaler.pkl"
    Config.TRAINING_METADATA_PATH = model_dir / "training_metadata.json"


def resolve_model_dir() -> Path:
    if Config.MODEL_DIR != Config.MODEL_ROOT_DIR:
        model_dir = Path(Config.MODEL_DIR)
        if not model_dir.exists():
            raise FileNotFoundError(f"指定的模型目录不存在: {model_dir}")
        return model_dir

    candidates: list[Path] = []
    legacy_metadata_path = Config.MODEL_ROOT_DIR / "training_metadata.json"
    if legacy_metadata_path.exists():
        candidates.append(Config.MODEL_ROOT_DIR)

    if Config.MODEL_ROOT_DIR.exists():
        candidates.extend(
            path
            for path in Config.MODEL_ROOT_DIR.iterdir()
            if path.is_dir() and (path / "training_metadata.json").exists()
        )

    if not candidates:
        raise FileNotFoundError(
            f"在 '{Config.MODEL_ROOT_DIR}' 中未找到可用的模型运行目录或 training_metadata.json。"
        )

    return max(
        candidates,
        key=lambda path: (path / "training_metadata.json").stat().st_mtime
        if (path / "training_metadata.json").exists()
        else path.stat().st_mtime,
    )


def load_training_metadata() -> dict:
    if not Config.TRAINING_METADATA_PATH.exists():
        return {}
    with Config.TRAINING_METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    Config.LABEL_COL = metadata.get("label_col", Config.LABEL_COL)
    Config.SCALE_TARGET = bool(metadata.get("scale_target", Config.SCALE_TARGET))
    Config.SCALE_FACTOR = float(metadata.get("label_scale", Config.SCALE_FACTOR))
    sequence_length = metadata.get("sequence_length")
    if sequence_length is not None:
        Config.SEQ_LENGTH = int(sequence_length)
    best_weights_name = metadata.get("best_weights_name")
    if best_weights_name:
        Config.MODEL_WEIGHTS_PATH = Config.MODEL_DIR / best_weights_name
    scalar_feature_names = metadata.get("scalar_feature_names")
    if scalar_feature_names:
        Config.SCALAR_COLS = list(scalar_feature_names)
    layout_feature_width = metadata.get("layout_feature_width")
    if layout_feature_width is not None:
        Config.MAX_DAMPER_FLOORS = max(int(layout_feature_width), Config.MAX_DAMPER_FLOORS)

    if Config.TEST_CSV_PATH is None and metadata.get("train_csv_path"):
        train_csv_path = Path(metadata["train_csv_path"])
        train_name = train_csv_path.name
        if train_name.endswith("_train.csv"):
            paired_test_path = train_csv_path.with_name(train_name.replace("_train.csv", "_test.csv"))
            if paired_test_path.exists():
                Config.TEST_CSV_PATH = str(paired_test_path)
            else:
                Config.TEST_FILE_PATTERN = train_name.replace("_train.csv", "_test.csv")
    return metadata


def resolve_test_csv_path() -> Path:
    if Config.TEST_CSV_PATH:
        return resolve_explicit_csv_path(Config.TEST_CSV_PATH)

    candidates: list[Path] = []
    for dataset_dir in get_existing_dataset_dirs():
        candidates.extend(dataset_dir.glob(Config.TEST_FILE_PATTERN))
    candidates = sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(
            f"在以下目录中未找到匹配 '{Config.TEST_FILE_PATTERN}' 的测试集文件: {format_dataset_dir_text()}"
        )
    return candidates[0]


def build_result_paths(test_csv_path: Path):
    dataset_base = dataset_base_name_from_csv(test_csv_path)
    result_tag = build_compact_artifact_name(dataset_base, prefix="test")
    result_base = Config.MODEL_DIR / result_tag
    return (
        result_base.with_name(result_base.name + "_results.csv"),
        result_base.with_name(result_base.name + "_seed_metrics.csv"),
        result_base.with_name(result_base.name + "_plot.svg"),
    )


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


def build_scalar_feature_frame(
    df: pd.DataFrame,
    layout_width: int,
    expected_feature_names: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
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

    if expected_feature_names:
        missing_features = [col for col in expected_feature_names if col not in feature_df.columns]
        if missing_features:
            raise KeyError(f"测试集构造标量特征时缺少训练所需列: {missing_features}")
        scalar_feature_names = list(expected_feature_names)

    return feature_df[scalar_feature_names], scalar_feature_names


def infer_sequence_length(df: pd.DataFrame) -> int:
    if Config.WAVE_LENGTH_COL not in df.columns:
        print(f">>> Using sequence length from config/metadata: {Config.SEQ_LENGTH}")
        return int(Config.SEQ_LENGTH)

    series = pd.to_numeric(df[Config.WAVE_LENGTH_COL], errors="coerce").dropna()
    if series.empty:
        print(f">>> Using sequence length from config/metadata: {Config.SEQ_LENGTH}")
        return int(Config.SEQ_LENGTH)

    inferred = int(series.max())
    if inferred <= 0:
        print(f">>> Invalid inferred sequence length, fallback to: {Config.SEQ_LENGTH}")
        return int(Config.SEQ_LENGTH)

    print(f">>> Inferred sequence length from test dataset: {inferred}")
    return inferred


def calculate_relative_errors(y_true, y_pred):
    denominator = np.abs(y_true) + 1e-9
    return np.abs(y_true - y_pred) / denominator * 100.0


def calculate_metrics(y_true, y_pred):
    relative_errors = calculate_relative_errors(y_true, y_pred)
    return {
        "Samples": len(y_true),
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE": float(np.mean(relative_errors)),
    }


def build_seed_metrics_dataframe(
    y_true,
    y_pred,
    seeds,
    sample_ratio=0.8,
    sample_with_replacement=False,
):
    sample_size = int(round(len(y_true) * sample_ratio))
    sample_size = max(2, min(sample_size, len(y_true)))

    rows = []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        indices = rng.choice(
            len(y_true),
            size=sample_size,
            replace=sample_with_replacement,
        )
        metrics = calculate_metrics(y_true[indices], y_pred[indices])
        rows.append(
            {
                "Seed": seed,
                "Samples": metrics["Samples"],
                "R2": metrics["R2"],
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "MAPE": metrics["MAPE"],
            }
        )

    return pd.DataFrame(rows)


def build_seed_metrics_report(seed_metrics_df: pd.DataFrame) -> pd.DataFrame:
    report_df = seed_metrics_df.copy()
    numeric_cols = ["R2", "MAE", "RMSE", "MAPE"]

    mean_row = {"Seed": "mean", "Samples": seed_metrics_df["Samples"].mean()}
    std_row = {"Seed": "std", "Samples": seed_metrics_df["Samples"].std(ddof=0)}
    for col in numeric_cols:
        mean_row[col] = seed_metrics_df[col].mean()
        std_row[col] = seed_metrics_df[col].std(ddof=0)

    return pd.concat([report_df, pd.DataFrame([mean_row, std_row])], ignore_index=True)


def print_seed_summary(seed_metrics_df: pd.DataFrame) -> None:
    summary = build_seed_metrics_report(seed_metrics_df).tail(2).reset_index(drop=True)
    mean_row = summary.iloc[0]
    std_row = summary.iloc[1]

    print("\n" + "-" * 60)
    print("Multi-seed resampling summary")
    print(
        f"R2   : {mean_row['R2']:.4f} +/- {std_row['R2']:.4f} | "
        f"MAE  : {mean_row['MAE']:.6f} +/- {std_row['MAE']:.6f}"
    )
    print(
        f"RMSE : {mean_row['RMSE']:.6f} +/- {std_row['RMSE']:.6f} | "
        f"MAPE : {mean_row['MAPE']:.2f}% +/- {std_row['MAPE']:.2f}%"
    )
    print("-" * 60)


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
    def __init__(self, unique_txt_paths: list[str], scaler):
        self.path_to_idx: dict[str, int] = {}
        self.scaler = scaler

        print(f">>> Loading {len(unique_txt_paths)} unique seismic files...")
        all_seismic = []
        for idx, path in enumerate(tqdm(unique_txt_paths, desc="Loading unique txt files")):
            data = load_seismic_data(path)
            all_seismic.append(data)
            self.path_to_idx[path] = idx

        all_seismic = np.asarray(all_seismic, dtype=np.float32)
        all_flat = all_seismic.reshape(-1, 1)
        all_scaled = self.scaler.transform(all_flat).astype(np.float32)
        self.seismic_cache = all_scaled.reshape(all_seismic.shape)
        print(f">>> Cache shape: {self.seismic_cache.shape}")

    def get_by_path(self, txt_path: str) -> np.ndarray:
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
        seismic = torch.tensor(seismic, dtype=torch.float32).unsqueeze(0)
        scalars = self.scalar_data[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        txt_path = self.txt_paths[idx]
        return seismic, scalars, label, txt_path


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
        self.dropout = nn.Dropout(dropout)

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


def load_test_data():
    model_dir = resolve_model_dir()
    configure_model_artifact_paths(model_dir)
    print(f">>> Using model artifacts dir: {Config.MODEL_DIR}")
    print(f">>> Dataset search dirs: {format_dataset_dir_text()}")

    metadata = load_training_metadata()
    if metadata:
        print(f">>> Loaded training metadata from: {Config.TRAINING_METADATA_PATH}")

    test_csv_path = resolve_test_csv_path()
    result_save_path, seed_result_path, fig_path = build_result_paths(test_csv_path)
    print(f">>> Loading CSV from: {test_csv_path}")
    if metadata.get("dataset_base"):
        metadata_base = str(metadata["dataset_base"])
        test_base = dataset_base_name_from_csv(test_csv_path)
        if metadata_base != test_base:
            raise ValueError(
                "模型运行目录与测试集不匹配："
                f"metadata dataset_base={metadata_base}, test dataset_base={test_base}"
            )

    df = pd.read_csv(test_csv_path, low_memory=False)
    validate_dataframe(df, test_csv_path)
    df = filter_valid_rows(df)
    if "sequence_length" not in metadata:
        Config.SEQ_LENGTH = infer_sequence_length(df)
    print(f">>> Sequence length used for inference: {Config.SEQ_LENGTH}")

    txt_paths = df[Config.TXT_COL].astype(str).values
    labels = df[Config.LABEL_COL].values.astype(np.float32)
    expected_feature_names = metadata.get("scalar_feature_names")
    if expected_feature_names:
        layout_width = int(
            max(
                Config.MAX_DAMPER_FLOORS,
                df["num_floors"].max(),
                len([col for col in expected_feature_names if str(col).startswith("damper_story_")]),
            )
        )
        scalar_feature_df, scalar_feature_names = build_scalar_feature_frame(
            df,
            layout_width=layout_width,
            expected_feature_names=expected_feature_names,
        )
        Config.SCALAR_COLS = list(scalar_feature_names)
    else:
        scalar_feature_df = df[Config.BASE_SCALAR_COLS].copy()
        Config.SCALAR_COLS = list(Config.BASE_SCALAR_COLS)
    print(f">>> Scalar feature columns ({len(Config.SCALAR_COLS)}): {Config.SCALAR_COLS}")
    raw_scalars = scalar_feature_df.values.astype(np.float32)
    if Config.YIELDED_COL in df.columns:
        yielded_flags = df[Config.YIELDED_COL].fillna(0).astype(bool).values
    else:
        yielded_flags = np.zeros(len(df), dtype=bool)

    print(f">>> Loading Scalar Scaler from: {Config.SCALAR_SCALER_PATH}")
    scalar_scaler = joblib.load(Config.SCALAR_SCALER_PATH)
    scaler_feature_count = getattr(scalar_scaler, "n_features_in_", None)
    if scaler_feature_count is not None and int(scaler_feature_count) != int(raw_scalars.shape[1]):
        raise ValueError(
            "测试脚本构造的标量特征维度与训练时 scaler 不一致："
            f"scaler={int(scaler_feature_count)}, test_features={int(raw_scalars.shape[1])}, "
            f"features={Config.SCALAR_COLS}"
        )
    scalars_norm = scalar_scaler.transform(raw_scalars)

    print(f">>> Loading Seismic Scaler from: {Config.SEISMIC_SCALER_PATH}")
    seismic_scaler = joblib.load(Config.SEISMIC_SCALER_PATH)

    unique_txt_paths = list(dict.fromkeys(txt_paths))
    print(f">>> Unique txt files: {len(unique_txt_paths)}")

    seismic_cache = SeismicDataCache(unique_txt_paths, scaler=seismic_scaler)
    dataset = TestDataset(txt_paths, scalars_norm, labels, cache=seismic_cache)
    loader = DataLoader(
        dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=(Config.DEVICE.type == "cuda"),
    )

    return {
        "loader": loader,
        "df": df,
        "scalar_feature_df": scalar_feature_df,
        "yielded_flags": yielded_flags,
        "test_csv_path": test_csv_path,
        "result_save_path": result_save_path,
        "seed_result_path": seed_result_path,
        "fig_path": fig_path,
    }


def plot_results(y_true, y_pred, yielded_flags, r2, mae, rmse, fig_path: Path):
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 3, 1)
    yielded_flags = np.asarray(yielded_flags, dtype=bool)
    elastic_flags = ~yielded_flags
    if np.any(elastic_flags):
        plt.scatter(
            y_true[elastic_flags],
            y_pred[elastic_flags],
            alpha=0.3,
            s=2,
            c="blue",
            label="Predictions",
        )
    if np.any(yielded_flags):
        plt.scatter(
            y_true[yielded_flags],
            y_pred[yielded_flags],
            alpha=0.5,
            s=3,
            c="orange",
            label="Yielded",
        )
    min_val = min(float(np.min(y_true)), float(np.min(y_pred)))
    max_val = max(float(np.max(y_true)), float(np.max(y_pred)))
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
        x=float(np.median(rel_errors)),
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
    plt.savefig(fig_path, format="svg", bbox_inches="tight")
    plt.close()
    print(f">>> Evaluation plot saved to: {fig_path}")


def evaluate():
    test_data = load_test_data()
    test_loader = test_data["loader"]
    test_df = test_data["df"]
    scalar_feature_df = test_data["scalar_feature_df"]
    yielded_flags = test_data["yielded_flags"]
    result_save_path = test_data["result_save_path"]
    seed_result_path = test_data["seed_result_path"]
    fig_path = test_data["fig_path"]

    print(f"\n>>> Loading model weights from: {Config.MODEL_WEIGHTS_PATH}")
    model = MultimodalResidualFiLMPredictor(num_scalars=len(Config.SCALAR_COLS)).to(Config.DEVICE)
    model.load_state_dict(torch.load(Config.MODEL_WEIGHTS_PATH, map_location=Config.DEVICE))
    print(">>> Weights loaded successfully.")
    model.eval()

    true_labels = []
    pred_labels = []
    txt_paths_list = []

    print(f"\n>>> Starting inference with Post-Process Factor: x{Config.POST_PROCESS_FACTOR} ...")
    with torch.no_grad():
        for seismic, scalars, labels, txt_paths in tqdm(test_loader, desc="Evaluating"):
            seismic = seismic.to(Config.DEVICE, non_blocking=True)
            scalars = scalars.to(Config.DEVICE, non_blocking=True)

            raw_preds = model(seismic, scalars).cpu().numpy().flatten()
            if Config.SCALE_TARGET:
                raw_preds = raw_preds / Config.SCALE_FACTOR
            corrected_preds = raw_preds * Config.POST_PROCESS_FACTOR

            true_labels.extend(labels.numpy())
            pred_labels.extend(corrected_preds)
            txt_paths_list.extend(txt_paths)

    true_labels = np.asarray(true_labels, dtype=np.float32)
    pred_labels = np.asarray(pred_labels, dtype=np.float32)
    metrics = calculate_metrics(true_labels, pred_labels)
    relative_errors = calculate_relative_errors(true_labels, pred_labels)

    print("\n" + "=" * 60)
    print("1D-CNN Residual FiLM Optimized Model Evaluation Results")
    print(f"(Post-process Factor: x{Config.POST_PROCESS_FACTOR})")
    print("=" * 60)
    print(f"  Samples  : {metrics['Samples']}")
    print(f"  R2 Score : {metrics['R2']:.4f}")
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

    columns = ["sample_id", "split", "stage", Config.TXT_COL] + Config.BASE_SCALAR_COLS + [Config.DAMPER_LAYOUT_COL, Config.LABEL_COL]
    available_columns = [col for col in columns if col in test_df.columns]
    result_df = test_df[available_columns].copy()
    for feature_name in Config.SCALAR_COLS:
        result_df[f"feature__{feature_name}"] = scalar_feature_df[feature_name].values
    result_df["TXT_Path"] = txt_paths_list
    result_df["True_Drift"] = true_labels
    result_df["Pred_Drift"] = pred_labels
    result_df["Abs_Error"] = np.abs(true_labels - pred_labels)
    result_df["Error_Pct"] = relative_errors
    result_df.to_csv(result_save_path, index=False, encoding="utf-8-sig")
    print(f">>> Detailed predictions saved to: {result_save_path}")

    build_seed_metrics_report(seed_metrics_df).to_csv(
        seed_result_path,
        index=False,
        encoding="utf-8-sig",
    )
    print(f">>> Seed metrics saved to: {seed_result_path}")

    plot_results(
        true_labels,
        pred_labels,
        yielded_flags,
        metrics["R2"],
        metrics["MAE"],
        metrics["RMSE"],
        fig_path,
    )


if __name__ == "__main__":
    evaluate()
