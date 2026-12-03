"""Data ingestion utilities for CSV and MAT vibration datasets."""

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat


def natural_sort_key(text: str) -> list[Any]:
    """Sort filenames numerically when indices appear (e.g., 2.csv before 10.csv)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def inspect_file_sources(file_name: str, file_bytes: bytes) -> dict[str, Any]:
    """Inspect a CSV or MAT file and return selectable numeric signal channels."""
    suffix = Path(file_name).suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(io.BytesIO(file_bytes))
        numeric_cols = [
            str(col)
            for col in df.columns
            if pd.api.types.is_numeric_dtype(df[col])
        ]
        # Handle headerless numeric CSVs
        if not numeric_cols:
            df_no_hdr = pd.read_csv(io.BytesIO(file_bytes), header=None)
            numeric_cols = [f"Column_{i}" for i in range(df_no_hdr.shape[1])]
            row_count = len(df_no_hdr)
        else:
            row_count = len(df)
        return {
            "format": "csv",
            "channels": numeric_cols,
            "rows": row_count,
        }

    if suffix == ".mat":
        mat_data = loadmat(io.BytesIO(file_bytes))
        channels = []
        lengths = {}
        for key, val in mat_data.items():
            if key.startswith("__"):
                continue
            if isinstance(val, np.ndarray) and np.issubdtype(val.dtype, np.number):
                arr = np.squeeze(val)
                if arr.ndim == 1 and arr.size > 0:
                    channels.append(key)
                    lengths[key] = int(arr.size)
                elif arr.ndim == 2 and arr.size > 0:
                    # Expose 2D columns/rows cleanly
                    n_cols = arr.shape[1] if arr.shape[0] >= arr.shape[1] else arr.shape[0]
                    for idx in range(n_cols):
                        ch_name = f"{key}[{idx}]"
                        channels.append(ch_name)
                        lengths[ch_name] = int(max(arr.shape))
        return {
            "format": "mat",
            "channels": channels,
            "lengths": lengths,
        }

    raise ValueError(f"Unsupported file format '{suffix}' for '{file_name}'. Expected .csv or .mat.")


def _extract_array_from_csv(file_bytes: bytes, channel: str | None) -> np.ndarray:
    """Read a 1D float64 signal array from CSV bytes."""
    df = pd.read_csv(io.BytesIO(file_bytes))
    if channel and channel in df.columns:
        series = pd.to_numeric(df[channel], errors="coerce").dropna()
        return series.to_numpy(dtype=np.float64)

    # Check headerless CSV fallback
    if channel and channel.startswith("Column_"):
        col_idx = int(channel.split("_", 1)[1])
        df_no_hdr = pd.read_csv(io.BytesIO(file_bytes), header=None)
        series = pd.to_numeric(df_no_hdr.iloc[:, col_idx], errors="coerce").dropna()
        return series.to_numpy(dtype=np.float64)

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if numeric_cols:
        return df[numeric_cols[0]].dropna().to_numpy(dtype=np.float64)

    df_no_hdr = pd.read_csv(io.BytesIO(file_bytes), header=None)
    return pd.to_numeric(df_no_hdr.iloc[:, 0], errors="coerce").dropna().to_numpy(dtype=np.float64)


def _extract_array_from_mat(file_bytes: bytes, channel: str | None) -> np.ndarray:
    """Read a 1D float64 signal array from MAT bytes."""
    mat_data = loadmat(io.BytesIO(file_bytes))
    if channel and "[" in channel and channel.endswith("]"):
        base_key, idx_str = channel[:-1].rsplit("[", 1)
        arr = np.squeeze(mat_data[base_key])
        idx = int(idx_str)
        vec = arr[:, idx] if arr.shape[0] >= arr.shape[1] else arr[idx, :]
        return np.asarray(vec, dtype=np.float64).ravel()

    if channel and channel in mat_data:
        return np.asarray(mat_data[channel], dtype=np.float64).ravel()

    for key, val in mat_data.items():
        if not key.startswith("__") and isinstance(val, np.ndarray) and np.issubdtype(val.dtype, np.number):
            return np.asarray(val, dtype=np.float64).ravel()

    raise ValueError("No numeric vibration signal array found in .mat file.")


def load_signals_from_files(
    file_entries: list[tuple[str, bytes]],
    channel: str | None = None,
    chunk_size: int | None = None,
) -> list[tuple[str, np.ndarray]]:
    """
    Convert uploaded/disk CSV or MAT files into an ordered list of (label, 1D signal) blocks.

    If a single file is much longer than `chunk_size`, it is segmented into non-overlapping
    windows of `chunk_size` samples so long recordings (e.g., CWRU .mat) stream cleanly.
    """
    ordered_entries = sorted(file_entries, key=lambda item: natural_sort_key(item[0]))
    blocks: list[tuple[str, np.ndarray]] = []

    for filename, raw_bytes in ordered_entries:
        suffix = Path(filename).suffix.lower()
        if suffix == ".csv":
            signal = _extract_array_from_csv(raw_bytes, channel)
        elif suffix == ".mat":
            signal = _extract_array_from_mat(raw_bytes, channel)
        else:
            raise ValueError(f"Unsupported file format: {filename}")

        if signal.size == 0:
            continue

        if chunk_size and chunk_size > 0 and signal.size >= chunk_size * 2:
            n_chunks = signal.size // chunk_size
            for i in range(n_chunks):
                segment = signal[i * chunk_size : (i + 1) * chunk_size]
                blocks.append((f"{filename} [#{i + 1}]", segment))
        else:
            blocks.append((filename, signal))

    return blocks


def load_files_from_directory(directory: str | Path) -> list[tuple[str, bytes]]:
    """Read all .csv and .mat files from a directory in natural filename order."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dir_path}")

    files = [
        p for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".mat"}
    ]
    files.sort(key=lambda p: natural_sort_key(p.name))
    return [(p.name, p.read_bytes()) for p in files]


def list_xjtu_sy_bearings(dataset_root: str | Path) -> dict[str, Path]:
    """Discover available XJTU-SY bearing folders (e.g., Bearing1_1..Bearing1_5)."""
    root = Path(dataset_root)
    if not root.is_dir():
        return {}
    found: dict[str, Path] = {}
    for cond_dir in sorted(root.iterdir()):
        if not cond_dir.is_dir():
            continue
        for b_dir in sorted(cond_dir.iterdir(), key=lambda p: natural_sort_key(p.name)):
            if b_dir.is_dir() and any(f.suffix.lower() == ".csv" for f in b_dir.iterdir()):
                found[f"{cond_dir.name}/{b_dir.name}"] = b_dir
    return found
