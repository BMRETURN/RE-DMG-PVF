from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


PathLike = Union[str, Path]


@dataclass
class WindowSplit:

    inputs: np.ndarray
    targets: np.ndarray
    start_indices: np.ndarray

    def __len__(self) -> int:
        return int(self.inputs.shape[0])


@dataclass
class PreparedData:

    dataset: str
    channel_names: Tuple[str, ...]
    times: np.ndarray
    values: np.ndarray
    scaled_values: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    train_end: int
    val_end: int
    history: int
    horizon: int
    train: WindowSplit
    validation: WindowSplit
    test: WindowSplit
    source_path: Path

    @property
    def val(self) -> WindowSplit:
    
        return self.validation

    @property
    def num_channels(self) -> int:
        return int(self.values.shape[1])


def _canonical_dataset(dataset: str) -> str:
    key = str(dataset).strip().upper().replace("-", "")
    if key in {"FC1", "1", "FC01"}:
        return "FC1"
    if key in {"FC2", "2", "FC02"}:
        return "FC2"
    raise ValueError(f"Unknown fuel-cell dataset {dataset!r}; expected FC1 or FC2")


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data"


def _voltage_number(name: str) -> int:
    match = re.search(r"u\s*(\d+)", name.lower())
    return int(match.group(1)) if match else 10_000


def _normalise_channel_name(name: str) -> str:
    match = re.search(r"u\s*(\d+)", name.lower())
    return f"U{int(match.group(1))}" if match else str(name).strip()


def _find_time_column(columns: Iterable[str]) -> Optional[str]:
    columns = list(columns)
    for column in columns:
        if "time" in str(column).lower():
            return column
    return columns[0] if columns else None


def _channel_columns(columns: Iterable[str]) -> List[str]:
    columns = list(columns)
    voltage = [c for c in columns if re.search(r"u\s*\d+", str(c).lower())]
    if not voltage:
        return []
    filtered = [c for c in voltage if "filter" in str(c).lower()]
    sampled = [c for c in voltage if "sample" in str(c).lower()]
    selected = filtered or sampled or voltage
    # A CSV may contain both U1_sampled and U1_filtered.  If a mixed file has
    # no filtered columns, keep one column per cell in numeric U order.
    by_cell = {}
    for column in selected:
        by_cell.setdefault(_voltage_number(str(column)), column)
    return [by_cell[k] for k in sorted(by_cell)]


def _as_float_array(values: Iterable[object]) -> np.ndarray:
    out = []
    for value in values:
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            out.append(np.nan)
    return np.asarray(out, dtype=np.float64)


def _read_csv(path: Path) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        time_column = _find_time_column(reader.fieldnames)
        channel_columns = _channel_columns(reader.fieldnames)
        if not channel_columns:
            raise ValueError(f"No U1/U2/... voltage columns found in {path}")
        rows = list(reader)

    times = _as_float_array([row.get(time_column) if time_column else i for i, row in enumerate(rows)])
    # Construct columns with the standard library; pandas is not required for
    # the preprocessed CSV path.
    values = np.column_stack([_as_float_array([row.get(column) for row in rows]) for column in channel_columns])
    return _clean_series(times, values, tuple(_normalise_channel_name(c) for c in channel_columns))


def _read_excel(path: Path, sheet_name: Optional[Union[str, int]] = None) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:

    try:
        from openpyxl import load_workbook  # type: ignore
    except ImportError:
        try:
            import pandas as pd  # type: ignore
        except ImportError as exc:  # pragma: no cover - only used outside TS env
            raise ImportError("Reading .xlsx requires pandas or openpyxl") from exc
        frame = pd.read_excel(path, sheet_name=sheet_name if sheet_name is not None else 0)
        columns = [str(c) for c in frame.columns]
        time_column = _find_time_column(columns)
        channel_columns = _channel_columns(columns)
        if time_column is None or not channel_columns:
            raise ValueError(f"Could not identify time/U columns in {path}")
        time_idx = columns.index(time_column)
        channel_idx = [columns.index(c) for c in channel_columns]
        times = _as_float_array(frame.iloc[:, time_idx].to_numpy())
        values = np.column_stack([_as_float_array(frame.iloc[:, i].to_numpy()) for i in channel_idx])
        return _clean_series(times, values, tuple(_normalise_channel_name(c) for c in channel_columns))

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name is None:
            sheet = workbook.worksheets[0]
        elif isinstance(sheet_name, int):
            sheet = workbook.worksheets[sheet_name]
        else:
            sheet = workbook[sheet_name]
        rows = sheet.iter_rows(values_only=True)
        header = [str(x) if x is not None else "" for x in next(rows)]
        time_column = _find_time_column(header)
        channel_columns = _channel_columns(header)
        if time_column is None or not channel_columns:
            raise ValueError(f"Could not identify time/U columns in {path}")
        time_idx = header.index(time_column)
        channel_idx = [header.index(c) for c in channel_columns]
        times, values = [], []
        for row in rows:
            times.append(row[time_idx] if time_idx < len(row) else np.nan)
            values.append([row[i] if i < len(row) else np.nan for i in channel_idx])
        matrix = np.asarray(values, dtype=object)
        numeric_values = np.column_stack([_as_float_array(matrix[:, i]) for i in range(len(channel_idx))]) if len(matrix) else np.empty((0, len(channel_idx)), dtype=np.float64)
        return _clean_series(_as_float_array(times), numeric_values, tuple(_normalise_channel_name(c) for c in channel_columns))
    finally:
        workbook.close()


def _clean_series(times: np.ndarray, values: np.ndarray, channel_names: Tuple[str, ...]) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if len(times) != len(values):
        raise ValueError("Time and voltage arrays have different lengths")
    finite_time = np.isfinite(times)
    times, values = times[finite_time], values[finite_time]
    if len(times) == 0:
        raise ValueError("No finite timestamps found")
    order = np.argsort(times, kind="stable")
    times, values = times[order], values[order]
    # Duplicate timestamps are not useful for interpolation.  Keep the first
    # row, matching the deterministic source order.
    unique, unique_idx = np.unique(times, return_index=True)
    values = values[unique_idx]
    return unique, values, channel_names


def gaussian_smooth(values: np.ndarray, sigma: float = 2.0) -> np.ndarray:

    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Expected (time, channels), got {values.shape}")
    if sigma <= 0:
        return values.copy()
    radius = int(math.ceil(4.0 * float(sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * np.square(offsets / float(sigma)))
    kernel /= kernel.sum()
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    # np.convolve per channel avoids a scipy dependency and preserves float64.
    return np.column_stack([np.convolve(padded[:, col], kernel, mode="valid") for col in range(values.shape[1])])


def resample_uniform(times: np.ndarray, values: np.ndarray, interval: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate channels on a regular time grid."""

    if interval <= 0:
        raise ValueError("interval must be positive")
    times, values, _ = _clean_series(np.asarray(times), np.asarray(values), tuple())
    start, stop = float(times[0]), float(times[-1])
    count = int(math.floor((stop - start) / interval + 1e-9)) + 1
    grid = start + np.arange(max(count, 1), dtype=np.float64) * interval
    # Include the final point when it falls just above a floating-point grid.
    if grid[-1] < stop - interval * 1e-7:
        grid = np.append(grid, grid[-1] + interval)
    sampled = np.empty((len(grid), values.shape[1]), dtype=np.float64)
    for col in range(values.shape[1]):
        finite = np.isfinite(values[:, col])
        if finite.sum() == 0:
            raise ValueError(f"Channel {col} contains no finite values")
        sampled[:, col] = np.interp(grid, times[finite], values[finite, col])
    return grid, sampled


def create_sliding_windows(
    values: np.ndarray,
    history: int,
    horizon: int,
    *,
    start: int = 0,
    end: Optional[int] = None,
    stride: int = 1,
) -> WindowSplit:
    """Create split-safe ``(history -> horizon)`` windows from an array."""

    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Expected values with shape (time, channels), got {values.shape}")
    if history <= 0 or horizon <= 0 or stride <= 0:
        raise ValueError("history, horizon, and stride must be positive")
    start = int(start)
    end = values.shape[0] if end is None else int(end)
    if not 0 <= start <= end <= values.shape[0]:
        raise ValueError(f"Invalid window range [{start}, {end}) for {values.shape[0]} rows")
    last = end - history - horizon
    starts = np.arange(start, last + 1, stride, dtype=np.int64) if last >= start else np.empty(0, dtype=np.int64)
    inputs = np.stack([values[i : i + history] for i in starts], axis=0) if len(starts) else np.empty((0, history, values.shape[1]), dtype=np.float64)
    targets = np.stack([values[i + history : i + history + horizon] for i in starts], axis=0) if len(starts) else np.empty((0, horizon, values.shape[1]), dtype=np.float64)
    return WindowSplit(inputs=inputs, targets=targets, start_indices=starts)


def _resolve_source(
    dataset: str,
    data_dir: Path,
    source: str,
    csv_path: Optional[PathLike],
    xlsx_path: Optional[PathLike],
) -> Tuple[Path, str]:
    if csv_path is not None:
        return Path(csv_path), "csv"
    if xlsx_path is not None:
        return Path(xlsx_path), "xlsx"
    source = source.lower()
    xlsx_candidates = sorted(data_dir.glob(f"{dataset}_*.xlsx"))
    csv_candidates = sorted((data_dir / "u1_preprocess_results").glob(f"{dataset}_*_sampled_filtered.csv"))
    if source == "xlsx":
        if not xlsx_candidates:
            raise FileNotFoundError(f"No {dataset} Excel workbook found under {data_dir}")
        return xlsx_candidates[0], "xlsx"
    if source == "csv":
        if not csv_candidates:
            raise FileNotFoundError(f"No {dataset} sampled_filtered CSV found under {data_dir / 'u1_preprocess_results'}")
        return csv_candidates[0], "csv"
    if source != "auto":
        raise ValueError("source must be 'auto', 'xlsx', or 'csv'")
    # Excel retains all five cells; use it by default for the multivariate
    # paper setup.  A caller can select the supplied U1 CSV explicitly.
    if xlsx_candidates:
        return xlsx_candidates[0], "xlsx"
    if csv_candidates:
        return csv_candidates[0], "csv"
    raise FileNotFoundError(f"No FC1/FC2 source found under {data_dir}")


def load_fuel_cell(
    dataset: str = "FC1",
    *,
    data_dir: Optional[PathLike] = None,
    source: str = "auto",
    csv_path: Optional[PathLike] = None,
    xlsx_path: Optional[PathLike] = None,
    history: int = 12,
    horizon: int = 3,
    interval: float = 0.5,
    sigma: float = 2.0,
    split: Sequence[float] = (0.6, 0.2, 0.2),
    standardize: bool = True,
    stride: int = 1,
) -> PreparedData:

    dataset = _canonical_dataset(dataset)
    data_dir_path = Path(data_dir) if data_dir is not None else _default_data_dir()
    source_path, source_kind = _resolve_source(dataset, data_dir_path, source, csv_path, xlsx_path)
    if source_kind == "xlsx":
        times, sampled_values, channel_names = _read_excel(source_path)
        times, values = resample_uniform(times, sampled_values, interval=interval)
        values = gaussian_smooth(values, sigma=sigma)
    else:
        times, values, channel_names = _read_csv(source_path)
        # Existing sampled_filtered CSVs already contain the sigma=2 smoothing.
        # A caller selecting an arbitrary CSV can request another sigma by using
        # sigma < 0 to disable this branch's extra operation; default is no-op.
        if "filtered" not in source_path.name.lower() and sigma > 0:
            values = gaussian_smooth(values, sigma=sigma)

    if len(split) != 3 or any(float(x) < 0 for x in split) or not math.isclose(sum(map(float, split)), 1.0, abs_tol=1e-6):
        raise ValueError("split must contain non-negative fractions summing to 1")
    n = len(values)
    train_end = int(math.floor(n * float(split[0])))
    val_end = int(math.floor(n * (float(split[0]) + float(split[1]))))
    if train_end <= 0 or val_end <= train_end or n - val_end <= 0:
        raise ValueError(f"Split {split} is too small for {n} time points")

    train_raw = values[:train_end]
    mean = np.mean(train_raw, axis=0)
    std = np.std(train_raw, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
    scaled_values = (values - mean) / std if standardize else values.copy()
    if not standardize:
        mean, std = np.zeros(values.shape[1], dtype=np.float64), np.ones(values.shape[1], dtype=np.float64)

    train = create_sliding_windows(scaled_values, history, horizon, start=0, end=train_end, stride=stride)
    validation = create_sliding_windows(scaled_values, history, horizon, start=train_end, end=val_end, stride=stride)
    test = create_sliding_windows(scaled_values, history, horizon, start=val_end, end=n, stride=stride)
    return PreparedData(
        dataset=dataset,
        channel_names=tuple(channel_names),
        times=times,
        values=values,
        scaled_values=scaled_values,
        mean=mean,
        std=std,
        train_end=train_end,
        val_end=val_end,
        history=int(history),
        horizon=int(horizon),
        train=train,
        validation=validation,
        test=test,
        source_path=source_path,
    )


# Descriptive aliases make integration with existing UTSD-style scripts easy.
load_fuel_cell_data = load_fuel_cell
load_data = load_fuel_cell


if __name__ == "__main__":  # pragma: no cover - convenience smoke check
    for name in ("FC1", "FC2"):
        prepared = load_fuel_cell(name, history=12, horizon=3)
        print(
            f"{name}: source={prepared.source_path.name}, rows={len(prepared.values)}, "
            f"channels={prepared.channel_names}, windows="
            f"{len(prepared.train)}/{len(prepared.validation)}/{len(prepared.test)}"
        )
