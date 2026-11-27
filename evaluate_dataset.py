import argparse
import csv
import glob
import json
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ai_client import (
    RequestCancelledError,
    diagnose_signal,
    diagnose_vision_only,
    load_gemini_api_key,
)
from fault_engine import apply_fault_sequence
from signal_metrics import offline_diagnosis

EVAL_MODES = ("dsp", "vision", "hybrid")


def _merge_interval_list(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((min(a, b), max(a, b)) for a, b in intervals)
    merged = [ordered[0]]
    for st, en in ordered[1:]:
        prev_st, prev_en = merged[-1]
        if st <= prev_en:
            merged[-1] = (prev_st, max(prev_en, en))
        else:
            merged.append((st, en))
    return merged


def compute_interval_iou(
    pred_intervals: List[Tuple[float, float]],
    gt_intervals: List[Tuple[float, float]],
) -> float:
    """Compute 1D temporal Intersection-over-Union (IoU) between predicted and GT intervals."""
    p_merged = _merge_interval_list(pred_intervals)
    g_merged = _merge_interval_list(gt_intervals)
    if not p_merged and not g_merged:
        return 1.0
    if not p_merged or not g_merged:
        return 0.0

    intersection = 0.0
    for pst, pen in p_merged:
        for gst, gen in g_merged:
            overlap = min(pen, gen) - max(pst, gst)
            if overlap > 0:
                intersection += overlap

    p_len = sum(en - st for st, en in p_merged)
    g_len = sum(en - st for st, en in g_merged)
    union = p_len + g_len - intersection
    if union <= 1e-12:
        return 0.0
    return round(float(intersection / union), 4)


def _find_source_csv(source_file: str, dataset_dir: str) -> Optional[str]:
    candidates = [
        os.path.join(dataset_dir, source_file),
        os.path.join(os.path.dirname(os.path.abspath(dataset_dir)), source_file),
        os.path.join(os.getcwd(), source_file),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _load_sample_signal(
    gt_path: str, gt_meta: Dict[str, Any], dataset_dir: str
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load Timestamp/SensorValue from *_signal.csv or reconstruct from source_file + *_gt.json."""
    stem = gt_path[:-len("_gt.json")] if gt_path.endswith("_gt.json") else os.path.splitext(gt_path)[0]
    signal_csv = f"{stem}_signal.csv"
    if os.path.isfile(signal_csv):
        df = pd.read_csv(signal_csv)
        if "Timestamp" in df.columns and "SensorValue" in df.columns:
            return df["Timestamp"].to_numpy(dtype=float), df["SensorValue"].to_numpy(dtype=float)

    src_name = gt_meta.get("source_file", "")
    src_path = _find_source_csv(src_name, dataset_dir) if src_name else None
    if src_path is None:
        return None, None

    base_df = pd.read_csv(src_path)
    if "Timestamp" not in base_df.columns or "SensorValue" not in base_df.columns:
        return None, None

    specs = [
        {
            "fault_id": f.get("fault_id", idx + 1),
            "type": f.get("type", "Bias"),
            "magnitude": f.get("magnitude", 0.0),
            "custom_expression": f.get("custom_expression"),
            "start_time": f.get("start_time", 0.0),
            "end_time": f.get("end_time", 0.0),
            "active": True,
        }
        for idx, f in enumerate(gt_meta.get("injected_faults", []))
    ]
    inj_df, _, _, _ = apply_fault_sequence(base_df, specs)
    return inj_df["Timestamp"].to_numpy(dtype=float), inj_df["SensorValue"].to_numpy(dtype=float)


def evaluate_dataset_folder(
    dataset_dir: str,
    mode: str = "dsp",
    api_key: str = "",
    model: str = "gemini-3.0-flash",
    thinking_level: str = "low",
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Evaluate a synthetic dataset folder in 'dsp', 'vision', or 'hybrid' mode.

    All evaluations are strictly blind (baseline_values=None).
    """
    if not os.path.isdir(dataset_dir):
        raise ValueError(f"Dataset directory does not exist: {dataset_dir}")

    norm_mode = (mode or "dsp").strip().lower()
    if norm_mode not in EVAL_MODES:
        raise ValueError(f"Invalid evaluation mode '{mode}'. Choose from {EVAL_MODES}.")

    key = load_gemini_api_key(api_key)
    if norm_mode in ("vision", "hybrid") and not key:
        if norm_mode == "vision":
            raise ValueError("Gemini API key is required for Vision-Only evaluation.")
        # Hybrid cleanly falls back to DSP if no key is configured
        norm_mode = "dsp"

    gt_files = sorted(glob.glob(os.path.join(dataset_dir, "*_gt.json")))
    if not gt_files:
        raise ValueError(f"No '*_gt.json' files found in: {dataset_dir}")

    tp = fp = tn = fn = 0
    ious: List[float] = []
    per_type_stats: Dict[str, Dict[str, int]] = {}
    sample_records: List[Dict[str, Any]] = []

    for gt_path in gt_files:
        if cancel_event is not None and cancel_event.is_set():
            raise RequestCancelledError("Evaluation cancelled by user.")

        with open(gt_path, "r", encoding="utf-8") as f:
            gt_meta = json.load(f)

        stem = gt_path[:-len("_gt.json")]
        sample_name = os.path.basename(stem)
        png_path = f"{stem}_blind.png"

        if norm_mode == "vision":
            try:
                diag = diagnose_vision_only(
                    key,
                    model,
                    png_path,
                    thinking_level=thinking_level,
                    cancel_event=cancel_event,
                )
            except RequestCancelledError:
                raise
            except Exception as exc:
                diag = {
                    "status": "Uncertain",
                    "confidence": "Low",
                    "summary": f"[Vision fallback after error: {exc}]",
                    "fault_hypotheses": [],
                    "highlight_regions": [],
                    "provider": "Vision Fallback",
                }
        else:
            timestamps, values = _load_sample_signal(gt_path, gt_meta, dataset_dir)
            if timestamps is None or values is None:
                raise ValueError(
                    f"Cannot load signal for '{sample_name}'. Ensure *_signal.csv or source CSV exists."
                )
            if norm_mode == "dsp":
                diag = offline_diagnosis(timestamps, values, baseline_values=None)
                diag["provider"] = "Offline DSP"
            else:
                use_png = png_path if os.path.isfile(png_path) else None
                try:
                    diag = diagnose_signal(
                        key,
                        model,
                        timestamps,
                        values,
                        baseline_values=None,
                        image_path=use_png,
                        thinking_level=thinking_level,
                        cancel_event=cancel_event,
                    )
                except RequestCancelledError:
                    raise
                except Exception as exc:
                    diag = offline_diagnosis(timestamps, values, baseline_values=None)
                    diag["provider"] = "Offline DSP Fallback"
                    diag["summary"] = f"[DSP fallback after AI error: {exc}] {diag.get('summary', '')}"

        gt_faulty = bool(gt_meta.get("is_faulty", False))
        pred_status = str(diag.get("status", "Uncertain")).strip().lower()
        pred_faulty = pred_status == "faulty"

        if gt_faulty and pred_faulty:
            tp += 1
        elif not gt_faulty and pred_faulty:
            fp += 1
        elif not gt_faulty and not pred_faulty:
            tn += 1
        else:
            fn += 1

        gt_intervals = [
            (float(f["start_time"]), float(f["end_time"]))
            for f in gt_meta.get("injected_faults", [])
        ]
        pred_regions = diag.get("highlight_regions") or diag.get("fault_hypotheses") or []
        pred_intervals: List[Tuple[float, float]] = []
        for reg in pred_regions:
            try:
                pred_intervals.append((float(reg["start_time"]), float(reg["end_time"])))
            except (KeyError, TypeError, ValueError):
                continue

        iou = (
            compute_interval_iou(pred_intervals, gt_intervals)
            if gt_faulty
            else (1.0 if not pred_faulty else 0.0)
        )
        if gt_faulty:
            ious.append(iou)

        gt_types = sorted({str(f.get("type", "Unknown")) for f in gt_meta.get("injected_faults", [])})
        if not gt_types:
            gt_types = ["Healthy"]
        for ftype in gt_types:
            bucket = per_type_stats.setdefault(ftype, {"total": 0, "correct": 0})
            bucket["total"] += 1
            if gt_faulty == pred_faulty:
                bucket["correct"] += 1

        sample_records.append(
            {
                "sample": sample_name,
                "mode": norm_mode,
                "gt_faulty": gt_faulty,
                "pred_faulty": pred_faulty,
                "pred_status": diag.get("status", "Unknown"),
                "gt_types": ",".join(gt_types),
                "temporal_iou": iou,
                "correct": gt_faulty == pred_faulty,
                "summary": diag.get("summary", ""),
            }
        )

    total = len(gt_files)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    mean_iou = float(np.mean(ious)) if ious else 0.0

    per_type_rates = {
        k: {
            "total": v["total"],
            "correct": v["correct"],
            "detection_rate": round(v["correct"] / v["total"], 4) if v["total"] else 0.0,
        }
        for k, v in per_type_stats.items()
    }

    summary_path = os.path.join(dataset_dir, f"evaluation_summary_{norm_mode}.json")
    details_path = os.path.join(dataset_dir, f"evaluation_details_{norm_mode}.csv")
    summary = {
        "dataset_dir": os.path.abspath(dataset_dir),
        "mode": norm_mode,
        "model": model if norm_mode in ("vision", "hybrid") else "Offline DSP",
        "total_samples": total,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "mean_temporal_iou": round(mean_iou, 4),
        "per_fault_type": per_type_rates,
        "summary_path": summary_path,
        "details_path": details_path,
        "samples": sample_records,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(details_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample",
                "mode",
                "gt_faulty",
                "pred_faulty",
                "pred_status",
                "gt_types",
                "temporal_iou",
                "correct",
                "summary",
            ],
        )
        writer.writeheader()
        writer.writerows(sample_records)

    return summary


def compare_modes_on_dataset(
    dataset_dir: str,
    api_key: str = "",
    model: str = "gemini-3.0-flash",
    thinking_level: str = "low",
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Run 3-mode comparison benchmark (DSP Only vs Vision-Only PNG vs Hybrid DSP+PNG)."""
    key = load_gemini_api_key(api_key)
    modes_to_run = ["dsp", "vision", "hybrid"] if key else ["dsp"]
    results: Dict[str, Any] = {}
    table_rows: List[Dict[str, Any]] = []

    for m in modes_to_run:
        res = evaluate_dataset_folder(
            dataset_dir,
            mode=m,
            api_key=key,
            model=model,
            thinking_level=thinking_level,
            cancel_event=cancel_event,
        )
        results[m] = res
        table_rows.append(
            {
                "mode": m,
                "accuracy": res["accuracy"],
                "precision": res["precision"],
                "recall": res["recall"],
                "f1_score": res["f1_score"],
                "mean_temporal_iou": res["mean_temporal_iou"],
                "tp": res["confusion_matrix"]["tp"],
                "fp": res["confusion_matrix"]["fp"],
                "tn": res["confusion_matrix"]["tn"],
                "fn": res["confusion_matrix"]["fn"],
            }
        )

    comparison_json = os.path.join(dataset_dir, "mode_comparison.json")
    comparison_csv = os.path.join(dataset_dir, "mode_comparison.csv")
    payload = {
        "dataset_dir": os.path.abspath(dataset_dir),
        "modes_evaluated": modes_to_run,
        "comparison": table_rows,
        "note": (
            ""
            if key
            else "No GEMINI_API_KEY configured; ran DSP Only. Configure key to include Vision & Hybrid."
        ),
        "comparison_json": comparison_json,
        "comparison_csv": comparison_csv,
    }
    with open(comparison_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(comparison_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "mode",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "mean_temporal_iou",
                "tp",
                "fp",
                "tn",
                "fn",
            ],
        )
        writer.writeheader()
        writer.writerows(table_rows)

    return payload


def main():
    parser = argparse.ArgumentParser(
        description="Quantitative Evaluator & 3-Mode Comparison (*_gt.json + *_blind.png)."
    )
    parser.add_argument("--dataset", required=True, help="Path to exported synthetic dataset directory")
    parser.add_argument("--mode", default="dsp", choices=list(EVAL_MODES) + ["compare", "ablate"])
    parser.add_argument("--model", default="gemini-3.0-flash", help="Gemini model name")
    parser.add_argument("--api-key", default="", help="Gemini API key (or set GEMINI_API_KEY)")
    parser.add_argument("--thinking", default="low", choices=["low", "medium", "high"])
    args = parser.parse_args()

    if args.mode in ("compare", "ablate"):
        out = compare_modes_on_dataset(
            args.dataset, api_key=args.api_key, model=args.model, thinking_level=args.thinking
        )
        print(json.dumps(out, indent=2))
    else:
        out = evaluate_dataset_folder(
            args.dataset,
            mode=args.mode,
            api_key=args.api_key,
            model=args.model,
            thinking_level=args.thinking,
        )
        print(json.dumps({k: v for k, v in out.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
