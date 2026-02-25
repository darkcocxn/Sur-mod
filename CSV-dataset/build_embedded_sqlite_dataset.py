#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 merged_dataset.csv 转为“单文件 SQLite 数据库”。

数据库内嵌内容：
1. txt 中 6000 点地震时程（float32 -> BLOB，可选 zlib 压缩）
2. image_path / image_path_6000_1 对应图片的原始字节（BLOB，无重编码）
3. 样本级标签与结构参数

转换完成后，模型可直接从数据库读取，不再依赖外部 txt/png 文件。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sqlite3
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


# ==============================================================================
# 0. 集中配置区（路径、超参数、数据库行为）
# ==============================================================================
class Config:
    # ---------------------------
    # [A] 默认输入/输出路径
    # ---------------------------
    DEFAULT_SOURCE_CSV = Path("X:/pyproject/Sur-Mod/CSV-dataset/merged_dataset.csv")
    DEFAULT_OUTPUT_DB = Path(
        "X:/pyproject/Sur-Mod/CSV-dataset/merged_dataset_embedded.sqlite"
    )

    # ---------------------------
    # [B] 数据约束与转换参数
    # ---------------------------
    DEFAULT_EXPECTED_SEQ_LENGTH = 6000  # 0 表示不校验时程序列长度
    DEFAULT_COMPRESSION = "zlib"  # 可选: zlib / none
    DEFAULT_LIMIT = 0  # 0 表示处理全部行
    WAVEFORM_DTYPE = "float32"
    COMMIT_EVERY_ROWS = 500

    # ---------------------------
    # [C] SQLite 写入行为
    # ---------------------------
    SQLITE_JOURNAL_MODE = "DELETE"  # 使用单文件模式（避免长期 .wal 辅助文件）
    SQLITE_SYNCHRONOUS = "NORMAL"

    # ---------------------------
    # [D] CSV 必需列
    # ---------------------------
    REQUIRED_COLUMNS = {
        "image_path",
        "max_drift_ratio",
        "txt_path",
        "floor_mass",
        "floor_height",
        "k_base_1_4",
        "k_add",
        "Fy_add",
    }


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="将 merged_dataset.csv 转换为内嵌波形与图片的 SQLite 数据库。"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Config.DEFAULT_SOURCE_CSV,
        help="输入 CSV 路径。",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Config.DEFAULT_OUTPUT_DB,
        help="输出 SQLite 路径。",
    )
    parser.add_argument(
        "--expected-seq-length",
        type=int,
        default=Config.DEFAULT_EXPECTED_SEQ_LENGTH,
        help="txt 时程序列期望长度。设为 0 可关闭长度校验。",
    )
    parser.add_argument(
        "--compression",
        choices=["zlib", "none"],
        default=Config.DEFAULT_COMPRESSION,
        help="波形字节压缩方式。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=Config.DEFAULT_LIMIT,
        help="仅转换前 N 行用于测试；0 表示全量转换。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若输出 DB 已存在，允许覆盖。",
    )
    return parser.parse_args()


def create_schema(conn: sqlite3.Connection) -> None:
    """创建数据库表结构。"""
    conn.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS waveforms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sha256 TEXT NOT NULL UNIQUE,
            source_path TEXT NOT NULL,
            length INTEGER NOT NULL,
            dtype TEXT NOT NULL,
            compression TEXT NOT NULL,
            data BLOB NOT NULL
        );

        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sha256 TEXT NOT NULL UNIQUE,
            source_path TEXT NOT NULL,
            file_ext TEXT NOT NULL,
            data BLOB NOT NULL
        );

        CREATE TABLE IF NOT EXISTS samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            row_index INTEGER NOT NULL UNIQUE,
            max_drift_ratio REAL NOT NULL,
            floor_mass REAL NOT NULL,
            floor_height REAL NOT NULL,
            k_base_1_4 REAL NOT NULL,
            k_add REAL NOT NULL,
            Fy_add REAL NOT NULL,
            waveform_id INTEGER NOT NULL REFERENCES waveforms(id),
            image_id INTEGER NOT NULL REFERENCES images(id),
            image_6000_1_id INTEGER REFERENCES images(id),
            original_txt_path TEXT NOT NULL,
            original_image_path TEXT NOT NULL,
            original_image_path_6000_1 TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_samples_waveform_id ON samples(waveform_id);
        CREATE INDEX IF NOT EXISTS idx_samples_image_id ON samples(image_id);
        CREATE INDEX IF NOT EXISTS idx_samples_image6000_id ON samples(image_6000_1_id);
        """
    )


def to_path(raw: str, field_name: str) -> Path:
    """将字符串路径转为 Path 并做空值检查。"""
    raw = (raw or "").strip()
    if not raw:
        raise ValueError(f"字段 '{field_name}' 为空路径。")
    return Path(raw)


def parse_float(raw: str, field_name: str) -> float:
    """将字符串转浮点数并做空值检查。"""
    text = (raw or "").strip()
    if text == "":
        raise ValueError(f"字段 '{field_name}' 数值为空。")
    return float(text)


def load_waveform_payload(
    txt_path: Path, expected_seq_length: int, compression: str
) -> Tuple[str, int, bytes]:
    """
    读取 txt 波形并转为数据库 BLOB。

    返回：
    - sha256: 基于原始 float32 字节计算，用于去重
    - length: 序列长度
    - payload: 可选压缩后的字节
    """
    try:
        sequence = np.loadtxt(txt_path, dtype=np.float32)
    except Exception as exc:
        raise RuntimeError(f"读取波形 txt 失败: {txt_path}") from exc

    sequence = np.asarray(sequence, dtype=np.float32).reshape(-1)
    if expected_seq_length > 0 and sequence.size != expected_seq_length:
        raise ValueError(
            f"{txt_path} 序列长度异常: {sequence.size}，期望 {expected_seq_length}"
        )

    raw_bytes = sequence.tobytes(order="C")
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    payload = zlib.compress(raw_bytes, level=9) if compression == "zlib" else raw_bytes
    return sha256, int(sequence.size), payload


def load_image_payload(img_path: Path) -> Tuple[str, str, bytes]:
    """
    读取图片原始字节并生成哈希。

    这里不做任何解码/重编码，确保入库字节与源文件一致（无损）。
    """
    try:
        payload = img_path.read_bytes()
    except Exception as exc:
        raise RuntimeError(f"读取图片失败: {img_path}") from exc
    sha256 = hashlib.sha256(payload).hexdigest()
    ext = img_path.suffix.lower().lstrip(".") or "bin"
    return sha256, ext, payload


def get_or_insert_waveform(
    conn: sqlite3.Connection,
    txt_path: Path,
    expected_seq_length: int,
    compression: str,
    cache_by_path: Dict[str, int],
    cache_by_sha: Dict[str, int],
) -> int:
    """按路径与 sha256 双层缓存写入波形表，避免重复解析/重复存储。"""
    key = str(txt_path)
    if key in cache_by_path:
        return cache_by_path[key]

    sha256, length, payload = load_waveform_payload(
        txt_path=txt_path,
        expected_seq_length=expected_seq_length,
        compression=compression,
    )

    if sha256 in cache_by_sha:
        wave_id = cache_by_sha[sha256]
    else:
        conn.execute(
            """
            INSERT OR IGNORE INTO waveforms
            (sha256, source_path, length, dtype, compression, data)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                sha256,
                key,
                length,
                Config.WAVEFORM_DTYPE,
                compression,
                sqlite3.Binary(payload),
            ),
        )
        wave_id = conn.execute(
            "SELECT id FROM waveforms WHERE sha256 = ?",
            (sha256,),
        ).fetchone()[0]
        cache_by_sha[sha256] = wave_id

    cache_by_path[key] = wave_id
    return wave_id


def get_or_insert_image(
    conn: sqlite3.Connection,
    img_path: Path,
    cache_by_path: Dict[str, int],
    cache_by_sha: Dict[str, int],
) -> int:
    """按路径与 sha256 双层缓存写入图片表，避免重复存储。"""
    key = str(img_path)
    if key in cache_by_path:
        return cache_by_path[key]

    sha256, ext, payload = load_image_payload(img_path)

    if sha256 in cache_by_sha:
        image_id = cache_by_sha[sha256]
    else:
        conn.execute(
            """
            INSERT OR IGNORE INTO images
            (sha256, source_path, file_ext, data)
            VALUES (?, ?, ?, ?)
            """,
            (sha256, key, ext, sqlite3.Binary(payload)),
        )
        image_id = conn.execute(
            "SELECT id FROM images WHERE sha256 = ?",
            (sha256,),
        ).fetchone()[0]
        cache_by_sha[sha256] = image_id

    cache_by_path[key] = image_id
    return image_id


def write_metadata(conn: sqlite3.Connection, items: Dict[str, str]) -> None:
    """写入元信息表。"""
    for k, v in items.items():
        conn.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            (k, v),
        )


def main() -> None:
    """主流程：读取 CSV -> 嵌入写库 -> 输出统计。"""
    args = parse_args()
    csv_path = args.csv.resolve()
    db_path = args.db.resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"找不到输入 CSV: {csv_path}")

    if db_path.exists():
        if args.overwrite:
            db_path.unlink()
        else:
            raise FileExistsError(
                f"输出 DB 已存在: {db_path}\n"
                "如需覆盖，请添加 --overwrite。"
            )

    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.execute(f"PRAGMA journal_mode = {Config.SQLITE_JOURNAL_MODE};")
    conn.execute(f"PRAGMA synchronous = {Config.SQLITE_SYNCHRONOUS};")
    create_schema(conn)

    waveform_cache_by_path: Dict[str, int] = {}
    waveform_cache_by_sha: Dict[str, int] = {}
    image_cache_by_path: Dict[str, int] = {}
    image_cache_by_sha: Dict[str, int] = {}

    rows_written = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV 缺少表头。")

        missing = Config.REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV 缺少必需列: {sorted(missing)}")

        has_image_6000_1 = "image_path_6000_1" in reader.fieldnames

        for row_index, row in enumerate(reader):
            if args.limit > 0 and row_index >= args.limit:
                break

            txt_path = to_path(row["txt_path"], "txt_path")
            img_path = to_path(row["image_path"], "image_path")

            waveform_id = get_or_insert_waveform(
                conn=conn,
                txt_path=txt_path,
                expected_seq_length=args.expected_seq_length,
                compression=args.compression,
                cache_by_path=waveform_cache_by_path,
                cache_by_sha=waveform_cache_by_sha,
            )
            image_id = get_or_insert_image(
                conn=conn,
                img_path=img_path,
                cache_by_path=image_cache_by_path,
                cache_by_sha=image_cache_by_sha,
            )

            image_6000_1_id: Optional[int] = None
            raw_image_6000_1 = ""
            if has_image_6000_1:
                raw_image_6000_1 = (row.get("image_path_6000_1") or "").strip()
                if raw_image_6000_1:
                    img_6000_1_path = to_path(raw_image_6000_1, "image_path_6000_1")
                    image_6000_1_id = get_or_insert_image(
                        conn=conn,
                        img_path=img_6000_1_path,
                        cache_by_path=image_cache_by_path,
                        cache_by_sha=image_cache_by_sha,
                    )

            conn.execute(
                """
                INSERT INTO samples
                (
                    row_index,
                    max_drift_ratio,
                    floor_mass,
                    floor_height,
                    k_base_1_4,
                    k_add,
                    Fy_add,
                    waveform_id,
                    image_id,
                    image_6000_1_id,
                    original_txt_path,
                    original_image_path,
                    original_image_path_6000_1
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row_index,
                    parse_float(row["max_drift_ratio"], "max_drift_ratio"),
                    parse_float(row["floor_mass"], "floor_mass"),
                    parse_float(row["floor_height"], "floor_height"),
                    parse_float(row["k_base_1_4"], "k_base_1_4"),
                    parse_float(row["k_add"], "k_add"),
                    parse_float(row["Fy_add"], "Fy_add"),
                    waveform_id,
                    image_id,
                    image_6000_1_id,
                    str(txt_path),
                    str(img_path),
                    raw_image_6000_1 if raw_image_6000_1 else None,
                ),
            )

            rows_written += 1
            if rows_written % Config.COMMIT_EVERY_ROWS == 0:
                conn.commit()
                print(f"已转换行数: {rows_written}")

    write_metadata(
        conn,
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_csv": str(csv_path),
            "rows_written": str(rows_written),
            "waveform_compression": args.compression,
            "expected_seq_length": str(args.expected_seq_length),
            "journal_mode": Config.SQLITE_JOURNAL_MODE,
            "synchronous": Config.SQLITE_SYNCHRONOUS,
        },
    )
    conn.commit()

    samples_count = conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    wave_count = conn.execute("SELECT COUNT(*) FROM waveforms").fetchone()[0]
    image_count = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    conn.close()

    print(f"转换完成，输出数据库: {db_path}")
    print(
        f"样本数={samples_count}，唯一波形数={wave_count}，唯一图片数={image_count}"
    )


if __name__ == "__main__":
    main()
