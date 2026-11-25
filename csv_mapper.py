import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROW_INDEX_SENTINEL = "<Row Index (0..N-1)>"

_TIME_KEYWORDS = (
    "timestamp",
    "time_sec",
    "time_s",
    "datetime",
    "recorded_at",
    "created_at",
    "logged_at",
    "time",
    "date",
    "epoch",
    "elapsed",
    "sec",
    "utc",
    "ts",
    "t",
)
_EXACT_ONLY_KEYWORDS = {"t", "ts", "y"}
_VALUE_KEYWORDS = (
    "sensorvalue",
    "sensor_value",
    "sensor",
    "value",
    "val",
    "reading",
    "signal",
    "measurement",
    "voltage",
    "current",
    "temp",
    "temperature",
    "pressure",
    "accel",
    "ecg",
    "amplitude",
    "y",
)


def _try_numeric(series: pd.Series) -> Optional[pd.Series]:
    converted = pd.to_numeric(series, errors="coerce")
    valid_ratio = float(converted.notna().mean()) if len(series) > 0 else 0.0
    return converted if valid_ratio >= 0.8 else None


def _try_datetime_seconds(series: pd.Series) -> Optional[pd.Series]:
    if pd.api.types.is_numeric_dtype(series):
        return None
    sample = series.dropna().astype(str).head(25)
    if sample.empty:
        return None
    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    except TypeError:
        parsed = pd.to_datetime(series, errors="coerce")
    valid_ratio = float(parsed.notna().mean()) if len(series) > 0 else 0.0
    if valid_ratio < 0.8:
        return None
    first_valid = parsed.dropna().iloc[0]
    return (parsed - first_valid).dt.total_seconds()


def _keyword_score(name: str, keywords: Tuple[str, ...]) -> float:
    lname = name.strip().lower()
    for rank, kw in enumerate(keywords):
        if lname == kw:
            return 10.0 - rank * 0.2
        if kw not in _EXACT_ONLY_KEYWORDS and kw in lname:
            return 5.0 - rank * 0.2
    return 0.0


def _score_time_column(name: str, series: pd.Series) -> Tuple[float, str]:
    score = 0.0
    kind = "invalid"
    num = _try_numeric(series)
    if num is not None:
        kind = "numeric"
        valid = num.dropna().to_numpy(dtype=float)
        if len(valid) >= 2 and np.all(np.diff(valid) >= 0):
            score += 3.0
        if len(valid) >= 2 and np.all(np.diff(valid) > 0):
            score += 2.0
    else:
        dt_sec = _try_datetime_seconds(series)
        if dt_sec is not None:
            kind = "datetime"
            score += 6.0

    if kind == "invalid":
        return -1.0, kind
    return score + _keyword_score(name, _TIME_KEYWORDS), kind


def _score_value_column(name: str, series: pd.Series) -> float:
    num = _try_numeric(series)
    if num is None:
        return -1.0
    score = 1.0
    valid = num.dropna().to_numpy(dtype=float)
    if len(valid) >= 2 and np.std(valid) > 0:
        score += 1.0
    return score + _keyword_score(name, _VALUE_KEYWORDS)


def inspect_csv(file_path: str) -> Dict[str, Any]:
    """Inspect a CSV file and infer standard or mapped Timestamp & SensorValue columns."""
    raw_df = pd.read_csv(file_path)
    columns = list(raw_df.columns)

    has_exact_standard = (
        "Timestamp" in columns
        and "SensorValue" in columns
        and _try_numeric(raw_df["Timestamp"]) is not None
        and _try_numeric(raw_df["SensorValue"]) is not None
    )

    time_candidates: List[Tuple[float, str, str]] = []
    value_candidates: List[Tuple[float, str]] = []
    for col in columns:
        t_score, t_kind = _score_time_column(str(col), raw_df[col])
        if t_score >= 0:
            time_candidates.append((t_score, str(col), t_kind))
        v_score = _score_value_column(str(col), raw_df[col])
        if v_score >= 0:
            value_candidates.append((v_score, str(col)))

    time_candidates.sort(key=lambda item: item[0], reverse=True)
    value_candidates.sort(key=lambda item: item[0], reverse=True)

    suggested_time = time_candidates[0][1] if time_candidates else ROW_INDEX_SENTINEL
    suggested_value = next((vcol for _, vcol in value_candidates if vcol != suggested_time), None)
    if suggested_value is None and value_candidates:
        suggested_value = value_candidates[0][1]
    if suggested_value is not None and suggested_value == suggested_time:
        alt_time = next((tcol for _, tcol, _ in time_candidates if tcol != suggested_value), None)
        suggested_time = alt_time if alt_time is not None else ROW_INDEX_SENTINEL

    return {
        "filename": os.path.basename(file_path),
        "raw_df": raw_df,
        "columns": [str(c) for c in columns],
        "has_exact_standard": has_exact_standard,
        "needs_mapping": not has_exact_standard,
        "time_options": [c[1] for c in time_candidates] + [ROW_INDEX_SENTINEL],
        "value_options": [c[1] for c in value_candidates],
        "suggested_time": "Timestamp" if has_exact_standard else suggested_time,
        "suggested_value": "SensorValue" if has_exact_standard else suggested_value,
        "preview_rows": raw_df.head(5).astype(str).to_dict(orient="records"),
    }


def build_standardized_dataframe(
    raw_df: pd.DataFrame, time_col: str, value_col: str
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convert selected columns from raw_df into clean [Timestamp, SensorValue] float DataFrame."""
    if value_col not in raw_df.columns:
        raise ValueError(f"Sensor value column '{value_col}' not found in CSV.")
    val_series = pd.to_numeric(raw_df[value_col], errors="coerce")

    time_mode = "row_index"
    if time_col == ROW_INDEX_SENTINEL:
        time_series = pd.Series(np.arange(len(raw_df), dtype=float), index=raw_df.index)
    else:
        if time_col not in raw_df.columns:
            raise ValueError(f"Time column '{time_col}' not found in CSV.")
        num_time = _try_numeric(raw_df[time_col])
        if num_time is not None:
            time_series = num_time.astype(float)
            time_mode = "numeric"
        else:
            dt_sec = _try_datetime_seconds(raw_df[time_col])
            if dt_sec is None:
                raise ValueError(f"Column '{time_col}' could not be parsed as numeric or datetime timestamps.")
            time_series = dt_sec.astype(float)
            time_mode = "datetime_elapsed_sec"

    clean_df = pd.DataFrame({"Timestamp": time_series, "SensorValue": val_series}).dropna()
    if len(clean_df) < 2:
        raise ValueError("Mapped CSV contains fewer than 2 valid numeric rows.")

    clean_df = clean_df.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)
    return clean_df, {
        "source_time_col": time_col,
        "source_value_col": value_col,
        "time_mode": time_mode,
        "rows_in": int(len(raw_df)),
        "rows_out": int(len(clean_df)),
    }
