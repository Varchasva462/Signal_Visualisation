from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _ensure_uniform_grid(
    timestamps: np.ndarray, values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample irregular timestamps onto a uniform grid when sampling jitter > 5%."""
    if len(timestamps) < 4:
        return timestamps, values
    dt = np.diff(timestamps)
    mean_dt = float(np.mean(dt))
    if mean_dt <= 0 or float(np.std(dt)) / mean_dt <= 0.05:
        return timestamps, values
    t_uni = np.linspace(float(timestamps[0]), float(timestamps[-1]), len(timestamps))
    y_uni = np.interp(t_uni, timestamps, values)
    return t_uni, y_uni


def _merge_intervals(intervals: List[Dict[str, Any]], gap_tol: float) -> List[Dict[str, Any]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda item: item["start_time"])
    merged = [dict(ordered[0])]
    for item in ordered[1:]:
        prev = merged[-1]
        if item["start_time"] <= prev["end_time"] + gap_tol:
            prev["end_time"] = max(prev["end_time"], item["end_time"])
        else:
            merged.append(dict(item))
    return merged


def detect_flatlines(
    timestamps: np.ndarray, values: np.ndarray, tol: float = 1e-7, min_points: int = 6
) -> List[Dict[str, Any]]:
    n = len(values)
    if n < min_points:
        return []
    is_flat = np.abs(np.diff(values)) <= tol
    intervals: List[Dict[str, Any]] = []
    start = None
    for idx, flag in enumerate(is_flat):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            if idx - start + 1 >= min_points:
                intervals.append(
                    {
                        "start_time": round(float(timestamps[start]), 4),
                        "end_time": round(float(timestamps[idx]), 4),
                        "value": round(float(np.mean(values[start : idx + 1])), 4),
                        "num_points": int(idx - start + 1),
                    }
                )
            start = None
    if start is not None and (n - start) >= min_points:
        intervals.append(
            {
                "start_time": round(float(timestamps[start]), 4),
                "end_time": round(float(timestamps[-1]), 4),
                "value": round(float(np.mean(values[start:])), 4),
                "num_points": int(n - start),
            }
        )
    return intervals


def detect_step_jumps(
    timestamps: np.ndarray, values: np.ndarray, z_thresh: float = 5.5
) -> List[Dict[str, Any]]:
    if len(values) < 10:
        return []
    diffs = np.diff(values)
    med = float(np.median(diffs))
    scale = 1.4826 * float(np.median(np.abs(diffs - med)))
    if scale < 1e-9:
        pos = np.abs(diffs - med)
        pos = pos[pos > 1e-9]
        if len(pos) == 0:
            return []
        ref = max(float(np.std(values)) * 0.1, float(np.min(pos)) * 0.5)
        scores = np.abs(diffs - med) / ref
    else:
        scores = np.abs(diffs - med) / scale

    dt_med = max(float(np.median(np.diff(timestamps))), 1e-6)
    deduped: List[Dict[str, Any]] = []
    for idx in np.where(scores > z_thresh)[0]:
        item = {
            "time": round(float(timestamps[idx + 1]), 4),
            "delta": round(float(diffs[idx]), 4),
            "z_score": round(float(scores[idx]), 2),
        }
        if deduped and abs(item["time"] - deduped[-1]["time"]) <= 2.5 * dt_med:
            if abs(item["delta"]) > abs(deduped[-1]["delta"]):
                deduped[-1] = item
        else:
            deduped.append(item)
    return deduped[:10]


def detect_drift_segments(
    timestamps: np.ndarray, values: np.ndarray, window_frac: float = 0.1
) -> List[Dict[str, Any]]:
    n = len(values)
    if n < 25:
        return []
    win = max(12, min(n // 4, int(n * window_frac)))
    step = max(2, win // 3)
    dt = max(float(np.median(np.diff(timestamps))), 1e-6)

    slopes, bounds = [], []
    for start in range(0, n - win + 1, step):
        end = start + win
        t_seg = timestamps[start:end] - timestamps[start]
        if np.ptp(t_seg) <= 1e-9:
            continue
        slope, _ = np.polyfit(t_seg, values[start:end], 1)
        slopes.append(float(slope))
        bounds.append((float(timestamps[start]), float(timestamps[end - 1])))

    if len(slopes) < 3:
        return []
    slopes_arr = np.asarray(slopes)
    med_slope = float(np.median(slopes_arr))
    mad_slope = float(np.median(np.abs(slopes_arr - med_slope))) * 1.4826
    baseline_spread = max(float(np.std(values)) / max(float(timestamps[-1] - timestamps[0]), dt), 1e-6)
    thresh = max(mad_slope * 3.5, baseline_spread * 2.5)

    flagged = [
        {
            "start_time": round(st, 4),
            "end_time": round(en, 4),
            "slope_per_sec": round(s, 4),
        }
        for s, (st, en) in zip(slopes, bounds)
        if abs(s - med_slope) > thresh
    ]
    return _merge_intervals(flagged, gap_tol=dt * step * 1.5)


def detect_variance_changes(
    timestamps: np.ndarray, values: np.ndarray, window_frac: float = 0.08
) -> List[Dict[str, Any]]:
    n = len(values)
    if n < 25:
        return []
    win = max(10, min(n // 5, int(n * window_frac)))
    step = max(2, win // 3)
    dt = max(float(np.median(np.diff(timestamps))), 1e-6)

    stds, bounds = [], []
    for start in range(0, n - win + 1, step):
        end = start + win
        y_seg = values[start:end]
        t_seg = timestamps[start:end] - timestamps[start]
        # Detrend local linear slope so smooth curves (thermal/discharge) do not trigger false Gain alerts
        if np.ptp(t_seg) > 1e-9:
            slope, intercept = np.polyfit(t_seg, y_seg, 1)
            y_res = y_seg - (slope * t_seg + intercept)
        else:
            y_res = y_seg - np.mean(y_seg)
        stds.append(float(np.std(y_res)))
        bounds.append((float(timestamps[start]), float(timestamps[end - 1])))

    if len(stds) < 3:
        return []
    med_std = float(np.median(stds))
    if med_std < 1e-6:
        return []

    flagged = []
    for s, (st, en) in zip(stds, bounds):
        ratio = s / med_std
        if ratio >= 1.48 or ratio <= 0.50:
            flagged.append(
                {
                    "start_time": round(st, 4),
                    "end_time": round(en, 4),
                    "std_ratio": round(ratio, 2),
                    "kind": "amplified_or_noisy" if ratio >= 1.48 else "attenuated",
                }
            )
    return _merge_intervals(flagged, gap_tol=dt * step * 1.5)


def detect_harmonic_bursts(
    timestamps: np.ndarray, values: np.ndarray, window_frac: float = 0.08
) -> List[Dict[str, Any]]:
    timestamps, values = _ensure_uniform_grid(timestamps, values)
    n = len(values)
    if n < 30:
        return []
    win = max(12, min(n // 5, int(n * window_frac)))
    step = max(2, win // 3)
    dt = max(float(np.median(np.diff(timestamps))), 1e-6)

    curvs, bounds = [], []
    for start in range(0, n - win + 1, step):
        end = start + win
        curvs.append(float(np.std(np.diff(values[start:end], n=2))))
        bounds.append((float(timestamps[start]), float(timestamps[end - 1])))

    if len(curvs) < 3:
        return []
    med_curv = float(np.median(curvs))
    if med_curv < 1e-9:
        return []

    flagged = [
        {
            "start_time": round(st, 4),
            "end_time": round(en, 4),
            "curvature_ratio": round(c / med_curv, 2),
        }
        for c, (st, en) in zip(curvs, bounds)
        if (c / med_curv) >= 1.85
    ]
    return _merge_intervals(flagged, gap_tol=dt * step * 1.5)


def analyze_signal(
    timestamps: np.ndarray,
    values: np.ndarray,
    baseline_values: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute compact, LLM-ready DSP diagnostics over the signal."""
    t = np.asarray(timestamps, dtype=float)
    y = np.asarray(values, dtype=float)
    dt = np.diff(t)
    stats = {
        "num_samples": int(len(y)),
        "time_min": round(float(np.min(t)), 4) if len(t) else 0.0,
        "time_max": round(float(np.max(t)), 4) if len(t) else 0.0,
        "mean": round(float(np.mean(y)), 4) if len(y) else 0.0,
        "std": round(float(np.std(y)), 4) if len(y) else 0.0,
        "min": round(float(np.min(y)), 4) if len(y) else 0.0,
        "max": round(float(np.max(y)), 4) if len(y) else 0.0,
        "dt_median": round(float(np.median(dt)), 6) if len(dt) else 0.0,
    }
    flatlines = detect_flatlines(t, y)
    jumps = detect_step_jumps(t, y)
    drifts = detect_drift_segments(t, y)
    var_changes = detect_variance_changes(t, y)
    bursts = detect_harmonic_bursts(t, y)

    rec_tx = "Original Signal"
    tx_reason = "Signal dynamics are well-scaled in the original amplitude-time domain."
    if jumps:
        rec_tx = "Derivative (dy/dx)"
        tx_reason = "Sharp step edges detected; dy/dx highlights discontinuities as spikes."
    elif flatlines:
        rec_tx = "Derivative (dy/dx)"
        tx_reason = "Flatline/stuck segments drop cleanly to zero in dy/dx."
    elif stats["std"] > 1e-6 and (stats["max"] - stats["min"]) / stats["std"] > 12.0:
        rec_tx = "Log(|Y|)"
        tx_reason = "Large amplitude range; Log(|Y|) reveals smaller baseline details."

    report: Dict[str, Any] = {
        "stats": stats,
        "flatlines": flatlines,
        "step_jumps": jumps,
        "drift_segments": drifts,
        "variance_changes": var_changes,
        "harmonic_bursts": bursts,
        "recommended_transformation": rec_tx,
        "transformation_reason": tx_reason,
    }
    if baseline_values is not None and len(baseline_values) == len(y):
        base = np.asarray(baseline_values, dtype=float)
        diff = np.abs(y - base)
        changed = diff > 1e-6
        dev_intervals: List[Dict[str, Any]] = []
        start_i = None
        for idx, flag in enumerate(changed):
            if flag and start_i is None:
                start_i = idx
            elif not flag and start_i is not None:
                dev_intervals.append(
                    {
                        "start_time": round(float(t[start_i]), 4),
                        "end_time": round(float(t[idx - 1]), 4),
                        "max_deviation": round(float(np.max(diff[start_i:idx])), 4),
                    }
                )
                start_i = None
        if start_i is not None:
            dev_intervals.append(
                {
                    "start_time": round(float(t[start_i]), 4),
                    "end_time": round(float(t[-1]), 4),
                    "max_deviation": round(float(np.max(diff[start_i:])), 4),
                }
            )

        report["baseline_comparison"] = {
            "modified_sample_fraction": round(float(np.mean(changed)), 4),
            "residual_rms": round(float(np.sqrt(np.mean((y - base) ** 2))), 6),
            "max_abs_deviation": round(float(np.max(diff)), 4) if len(diff) else 0.0,
            "baseline_std": round(float(np.std(base)), 4) if len(base) else 0.0,
            "current_std": stats["std"],
            "deviation_intervals": dev_intervals[:10],
        }
    return report


def offline_diagnosis(
    timestamps: np.ndarray,
    values: np.ndarray,
    baseline_values: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Deterministic fallback diagnosis when no Gemini API key is provided."""
    rep = analyze_signal(timestamps, values, baseline_values=baseline_values)
    base_cmp = rep.get("baseline_comparison")
    if base_cmp is not None and base_cmp.get("modified_sample_fraction", 0.0) == 0.0:
        return {
            "status": "Normal",
            "confidence": "High",
            "summary": "Signal matches baseline identically; no faults active.",
            "fault_hypotheses": [],
            "highlight_regions": [],
            "recommended_transformation": "Original Signal",
            "transformation_reason": "No fault modifications relative to baseline.",
            "signal_report": rep,
        }

    hyps: List[Dict[str, Any]] = []
    regions: List[Dict[str, Any]] = []

    for fl in rep["flatlines"]:
        hyps.append(
            {
                "type": "Stuck",
                "start_time": fl["start_time"],
                "end_time": fl["end_time"],
                "reason": f"Constant value (~{fl['value']}) for {fl['num_points']} samples.",
            }
        )
        regions.append({"start_time": fl["start_time"], "end_time": fl["end_time"], "label": "Stuck"})

    for dr in rep["drift_segments"]:
        hyps.append(
            {
                "type": "Drift",
                "start_time": dr["start_time"],
                "end_time": dr["end_time"],
                "reason": f"Linear slope ({dr['slope_per_sec']:+.3f}/s).",
            }
        )
        regions.append({"start_time": dr["start_time"], "end_time": dr["end_time"], "label": "Drift"})

    for vc in rep["variance_changes"]:
        hyps.append(
            {
                "type": "Gain / Variance",
                "start_time": vc["start_time"],
                "end_time": vc["end_time"],
                "reason": f"Local std ratio {vc['std_ratio']}x.",
            }
        )
        regions.append({"start_time": vc["start_time"], "end_time": vc["end_time"], "label": "Gain/Noise"})

    for hb in rep["harmonic_bursts"]:
        hyps.append(
            {
                "type": "Harmonic Burst",
                "start_time": hb["start_time"],
                "end_time": hb["end_time"],
                "reason": f"High-frequency curvature {hb['curvature_ratio']}x above baseline.",
            }
        )
        regions.append({"start_time": hb["start_time"], "end_time": hb["end_time"], "label": "Burst"})

    jumps = rep["step_jumps"]
    dt = max(float(rep["stats"]["dt_median"]), 1e-4)
    for idx in range(0, len(jumps), 2):
        j1 = jumps[idx]
        if idx + 1 < len(jumps):
            st, en = j1["time"], jumps[idx + 1]["time"]
            reason = f"Step ({j1['delta']:+.3f}) at {st}s and recovery at {en}s."
        else:
            st = max(float(timestamps[0]), j1["time"] - dt * 2)
            en = min(float(timestamps[-1]), j1["time"] + dt * 10)
            reason = f"Step discontinuity ({j1['delta']:+.3f}) near {j1['time']}s."
        hyps.append({"type": "Bias / Step", "start_time": round(st, 4), "end_time": round(en, 4), "reason": reason})
        regions.append({"start_time": round(st, 4), "end_time": round(en, 4), "label": "Step/Bias"})

    base_cmp = rep.get("baseline_comparison")
    if base_cmp and base_cmp.get("modified_sample_fraction", 0.0) > 0:
        dev_ivs = base_cmp.get("deviation_intervals", [])
        if not hyps:
            for iv in dev_ivs:
                hyps.append(
                    {
                        "type": "Waveform / Custom Deviation",
                        "start_time": iv["start_time"],
                        "end_time": iv["end_time"],
                        "reason": (
                            f"Signal differs from baseline (max deviation {iv['max_deviation']}, "
                            f"RMS residual {base_cmp['residual_rms']:.4f}, std {base_cmp['baseline_std']} -> {base_cmp['current_std']})."
                        ),
                    }
                )
                regions.append(
                    {
                        "start_time": iv["start_time"],
                        "end_time": iv["end_time"],
                        "label": "Fault Region",
                    }
                )
        elif not regions:
            for iv in dev_ivs:
                regions.append(
                    {
                        "start_time": iv["start_time"],
                        "end_time": iv["end_time"],
                        "label": "Fault Region",
                    }
                )

    if hyps:
        status = "Faulty"
        conf = "High"
        summary = f"Detected {len(hyps)} anomaly region(s): " + "; ".join(
            f"{h['type']} [{h['start_time']}s–{h['end_time']}s]" for h in hyps[:4]
        )
    else:
        status = "Normal"
        conf = "High"
        summary = "No significant flatlines, step jumps, drifts, or variance anomalies detected."

    return {
        "status": status,
        "confidence": conf,
        "summary": summary,
        "fault_hypotheses": hyps,
        "highlight_regions": regions,
        "recommended_transformation": rep["recommended_transformation"],
        "transformation_reason": rep["transformation_reason"],
        "signal_report": rep,
    }
