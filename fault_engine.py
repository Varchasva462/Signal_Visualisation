import ast
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SAFE_MATH_DICT: Dict[str, Any] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sec": lambda v: 1.0 / np.cos(v),
    "cosec": lambda v: 1.0 / np.sin(v),
    "cot": lambda v: 1.0 / np.tan(v),
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "ln": np.log,
    "log": np.log10,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "abs": np.abs,
    "sign": np.sign,
    "clip": np.clip,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "floor": np.floor,
    "ceil": np.ceil,
    "where": np.where,
    "pi": np.pi,
    "e": np.e,
}

_CALLABLE_MATH_NAMES = {k for k, v in SAFE_MATH_DICT.items() if callable(v)}
_ALLOWED_VAR_NAMES = set(SAFE_MATH_DICT.keys()) | {"x", "y", "t"}
_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.BitAnd,
    ast.BitOr,
    ast.UAdd,
    ast.USub,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


def preprocess_expression(expr: str) -> str:
    """Convert implicit multiplication (e.g. 5cos(pi), 2x, (x)5) into explicit Python math."""
    cleaned = expr.strip()
    cleaned = re.sub(r"\b(?:np|math)\.", "", cleaned)
    cleaned = cleaned.replace("^", "**")
    cleaned = re.sub(r"(\d)(?![eE][+-]?\d)(\s*[a-zA-Z\(])", r"\1*\2", cleaned)
    cleaned = re.sub(r"(\))(\s*[a-zA-Z0-9\(])", r"\1*\2", cleaned)
    return cleaned


def _validate_ast(node: ast.AST) -> None:
    """Ensure expression AST contains only whitelisted math operations and identifiers."""
    for child in ast.walk(node):
        if not isinstance(child, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed syntax element: {type(child).__name__}")
        if isinstance(child, ast.Constant) and not isinstance(child.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(child.value).__name__}")
        if isinstance(child, ast.Name) and child.id not in _ALLOWED_VAR_NAMES:
            raise ValueError(f"Unknown identifier: '{child.id}'")
        if isinstance(child, ast.Call):
            if not isinstance(child.func, ast.Name) or child.func.id not in _CALLABLE_MATH_NAMES:
                func_name = getattr(child.func, "id", type(child.func).__name__)
                raise ValueError(f"Disallowed function call: '{func_name}'")
            if child.keywords:
                raise ValueError("Keyword arguments are not supported in custom expressions.")


def evaluate_custom_expression(
    raw_expr: str, y_vals: np.ndarray, t_vals: np.ndarray
) -> np.ndarray:
    """Safely preprocess, AST-validate, and evaluate a custom fault expression."""
    if not raw_expr or not raw_expr.strip():
        raise ValueError("Expression cannot be empty.")

    expr = preprocess_expression(raw_expr)
    parsed = ast.parse(expr, mode="eval")
    _validate_ast(parsed)

    code = compile(parsed, "<custom_fault>", "eval")
    local_env = {**SAFE_MATH_DICT, "y": y_vals, "x": y_vals, "t": t_vals}

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = eval(code, {"__builtins__": {}}, local_env)

    result_arr = np.asarray(result, dtype=float)
    if result_arr.ndim == 0:
        result_arr = np.full_like(y_vals, float(result_arr), dtype=float)
    elif result_arr.shape != y_vals.shape:
        result_arr = np.broadcast_to(result_arr, y_vals.shape).astype(float)

    if not np.all(np.isfinite(result_arr)):
        raise FloatingPointError("Expression produced NaN or Inf values.")
    return result_arr


def validate_custom_expression(
    raw_expr: str,
    y_sample: Optional[np.ndarray] = None,
    t_sample: Optional[np.ndarray] = None,
) -> Tuple[bool, str]:
    """Validate a custom expression against sample arrays without mutating state."""
    if y_sample is None:
        y_sample = np.linspace(-1.0, 1.0, 20)
    if t_sample is None:
        t_sample = np.linspace(0.0, 2.0, 20)
    try:
        evaluate_custom_expression(raw_expr, y_sample, t_sample)
        return True, preprocess_expression(raw_expr)
    except Exception as exc:
        return False, str(exc)


def apply_fault_sequence(
    df: pd.DataFrame, fault_specs: List[Dict[str, Any]]
) -> Tuple[pd.DataFrame, Optional[np.ndarray], np.ndarray, List[Dict[str, Any]]]:
    """Apply active fault specs sequentially to a copy of df.

    Returns (injected_df, active_faults_2d_mask, master_mask, errors).
    """
    injected_df = df.copy()
    n_samples = len(df)
    if not fault_specs or n_samples == 0:
        return injected_df, None, np.zeros(n_samples, dtype=bool), []

    timestamps = df["Timestamp"].to_numpy(dtype=float)
    values = injected_df["SensorValue"].to_numpy(dtype=float).copy()
    active_faults = np.zeros((len(fault_specs), n_samples), dtype=bool)
    errors: List[Dict[str, Any]] = []

    for i, spec in enumerate(fault_specs):
        if not spec.get("active", True):
            continue

        f_type = spec.get("type", "Bias")
        magnitude = float(spec.get("magnitude", 0.0))
        start_t = float(spec.get("start_time", timestamps[0]))
        end_t = float(spec.get("end_time", timestamps[-1]))
        if start_t > end_t:
            start_t, end_t = end_t, start_t

        start_idx = int(np.abs(timestamps - start_t).argmin())
        end_idx = int(np.abs(timestamps - end_t).argmin())
        if start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx

        active_faults[i, start_idx : end_idx + 1] = True

        if f_type == "Bias":
            values[start_idx : end_idx + 1] += magnitude
        elif f_type == "Gain":
            values[start_idx : end_idx + 1] *= magnitude
        elif f_type == "Drift":
            length = end_idx - start_idx + 1
            values[start_idx : end_idx + 1] += np.arange(length, dtype=float) * magnitude
        elif f_type == "Stuck":
            values[start_idx : end_idx + 1] = magnitude
        elif f_type == "Custom":
            raw_expr = (spec.get("custom_expression") or "").strip()
            if not raw_expr:
                active_faults[i, :] = False
                continue
            y_vals = values[start_idx : end_idx + 1].copy()
            t_vals = timestamps[start_idx : end_idx + 1] - timestamps[start_idx]
            try:
                values[start_idx : end_idx + 1] = evaluate_custom_expression(
                    raw_expr, y_vals, t_vals
                )
            except FloatingPointError as exc:
                active_faults[i, :] = False
                errors.append(
                    {
                        "index": i,
                        "fault_id": spec.get("fault_id", i + 1),
                        "kind": "domain",
                        "message": str(exc),
                        "expr": preprocess_expression(raw_expr),
                    }
                )
            except Exception as exc:
                active_faults[i, :] = False
                errors.append(
                    {
                        "index": i,
                        "fault_id": spec.get("fault_id", i + 1),
                        "kind": "syntax",
                        "message": str(exc),
                        "expr": preprocess_expression(raw_expr),
                    }
                )

    injected_df["SensorValue"] = values
    master_mask = active_faults.any(axis=0)
    return injected_df, active_faults, master_mask, errors


def compute_signal_stats(timestamps: np.ndarray, values: np.ndarray) -> Dict[str, Any]:
    """Compute summary statistics used for ground-truth metadata."""
    t = np.asarray(timestamps, dtype=float)
    y = np.asarray(values, dtype=float)
    if len(t) == 0:
        return {
            "num_samples": 0,
            "time_min": 0.0,
            "time_max": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "num_samples": int(len(y)),
        "time_min": round(float(np.min(t)), 6),
        "time_max": round(float(np.max(t)), 6),
        "mean": round(float(np.mean(y)), 6),
        "std": round(float(np.std(y)), 6),
        "min": round(float(np.min(y)), 6),
        "max": round(float(np.max(y)), 6),
    }


def build_ground_truth_metadata(
    source_file: str,
    timestamps: np.ndarray,
    values: np.ndarray,
    injected_faults: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build *_gt.json metadata alongside exported blind waveform PNGs."""
    active_list = [
        {
            "fault_id": int(f["fault_id"]),
            "type": f["type"],
            "magnitude": float(f["magnitude"]) if f["type"] != "Custom" else 0.0,
            "custom_expression": f.get("custom_expression") if f["type"] == "Custom" else None,
            "start_time": float(f["start_time"]),
            "end_time": float(f["end_time"]),
        }
        for f in injected_faults
        if f.get("active", True)
    ]
    return {
        "source_file": source_file,
        "is_faulty": len(active_list) > 0,
        "fault_count": len(active_list),
        "injected_faults": active_list,
        "signal_stats": compute_signal_stats(timestamps, values),
    }
