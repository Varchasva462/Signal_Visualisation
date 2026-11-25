import base64
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from fault_engine import SAFE_MATH_DICT, validate_custom_expression
from signal_metrics import offline_diagnosis

DEFAULT_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-pro",
]
VALID_FAULT_TYPES = ("Bias", "Gain", "Drift", "Stuck", "Custom")
VALID_TRANSFORMATIONS = (
    "Original Signal",
    "Log(|Y|)",
    "Log(|X|)",
    "Derivative (dy/dx)",
)


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 90,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    method = "POST" if payload is not None else "GET"
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else {}


def extract_json_payload(raw_text: str) -> Any:
    """Extract JSON object/array from Gemini output (stripping markdown fences if present)."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    obj_i, arr_i = cleaned.find("{"), cleaned.find("[")
    starts = [i for i in (obj_i, arr_i) if i != -1]
    if not starts:
        raise ValueError(f"Gemini response did not contain JSON: {raw_text[:200]}")
    start = min(starts)
    end = cleaned.rfind("}" if cleaned[start] == "{" else "]")
    if end <= start:
        raise ValueError(f"Malformed JSON in Gemini response: {raw_text[:200]}")
    return json.loads(cleaned[start : end + 1])


def check_gemini_connection(api_key: str, model: str = "gemini-2.5-flash") -> Dict[str, Any]:
    """Verify Gemini API key and list available generateContent models."""
    key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return {
            "ok": False,
            "message": "No Gemini API key entered. Paste your key (AIza...) or set GEMINI_API_KEY.",
        }

    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}"
    resp = _http_json(url, timeout=15)
    models = [
        m["name"].replace("models/", "")
        for m in resp.get("models", [])
        if "generateContent" in m.get("supportedGenerationMethods", [])
    ]
    chosen = (model or "gemini-2.5-flash").strip()
    if models and chosen not in models:
        return {
            "ok": True,
            "available_models": models,
            "message": (
                f"API Key verified! Note: '{chosen}' was not in available models list; "
                f"available examples: {', '.join(models[:6])}"
            ),
        }
    return {
        "ok": True,
        "available_models": models,
        "message": f"Connected to Google Gemini API! Model '{chosen}' is ready ({len(models)} models available).",
    }


def call_gemini(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_path: Optional[str] = None,
    expect_json: bool = True,
) -> Tuple[str, Optional[str]]:
    """Call Gemini generateContent REST API with optional PNG and automatic fallback."""
    key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Gemini API key is required.")

    gem_model = (model or "gemini-2.5-flash").strip()
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{gem_model}:generateContent?key={key}"
    )

    def _send(use_image: bool, use_json_mime: bool) -> str:
        parts: List[Dict[str, Any]] = [{"text": f"{system_prompt}\n\n{user_prompt}"}]
        if use_image and image_path and os.path.exists(image_path):
            with open(image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("ascii")
            parts.append({"inlineData": {"mimeType": "image/png", "data": img_b64}})

        gen_cfg: Dict[str, Any] = {"temperature": 0.1}
        if use_json_mime:
            gen_cfg["responseMimeType"] = "application/json"

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        resp = _http_json(endpoint, payload=payload, timeout=90)
        cands = resp.get("candidates", [])
        if not cands:
            raise RuntimeError("Gemini API returned no candidates.")
        return "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))

    try:
        return _send(use_image=bool(image_path), use_json_mime=expect_json), None
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and image_path:
            # Retry text-only if model rejects image attachment
            text = _send(use_image=False, use_json_mime=expect_json)
            return text, "Gemini rejected image attachment for this model; used DSP metrics + text."
        if exc.code == 400 and expect_json:
            text = _send(use_image=False, use_json_mime=False)
            return text, None
        raise


def sanitize_fault_specs(
    raw_specs: Any, time_min: float, time_max: float
) -> List[Dict[str, Any]]:
    """Validate and clamp generated fault specifications to signal bounds."""
    if isinstance(raw_specs, dict) and "faults" in raw_specs:
        raw_specs = raw_specs["faults"]
    if not isinstance(raw_specs, list) or not raw_specs:
        raise ValueError("No fault definitions were returned.")

    span = max(time_max - time_min, 1e-6)
    sanitized: List[Dict[str, Any]] = []
    for item in raw_specs:
        if not isinstance(item, dict):
            continue
        ftype = str(item.get("type", "Bias")).strip().title()
        if ftype not in VALID_FAULT_TYPES:
            ftype = "Bias"

        st = float(item.get("start", item.get("start_time", time_min + 0.3 * span)))
        en = float(item.get("end", item.get("end_time", time_min + 0.6 * span)))
        st = max(time_min, min(time_max, st))
        en = max(time_min, min(time_max, en))
        if st > en:
            st, en = en, st
        if abs(en - st) < 1e-9:
            en = min(time_max, st + span * 0.1)

        mag = float(item.get("magnitude", item.get("mag", 1.0)))
        custom_expr = str(item.get("custom", item.get("custom_expression", "")) or "").strip()

        if ftype == "Custom":
            ok, msg = validate_custom_expression(custom_expr)
            if not ok:
                raise ValueError(f"Custom expression '{custom_expr}' failed sandbox check: {msg}")
            custom_expr = msg

        sanitized.append(
            {
                "type": ftype,
                "magnitude": mag,
                "custom": custom_expr,
                "start": round(st, 4),
                "end": round(en, 4),
                "reason": str(item.get("reason", "")),
            }
        )

    if not sanitized:
        raise ValueError("Response contained no usable fault entries.")
    return sanitized


def build_faults_from_prompt(
    api_key: str,
    model: str,
    prompt: str,
    time_min: float,
    time_max: float,
    amp_scale: float,
) -> Dict[str, Any]:
    """Use Gemini API to translate any plain-English or math prompt into validated FaultBlocks."""
    key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "Enter your Google Gemini API key first to convert plain-English prompts into faults."
        )

    allowed_funcs = ", ".join(sorted(k for k in SAFE_MATH_DICT.keys()))
    system_prompt = (
        "You convert user requests (plain English, math, or both) into FaultBlock configurations "
        "for a sensor time-series toolkit.\n"
        f"Allowed types: {list(VALID_FAULT_TYPES)}.\n"
        "- Bias: adds magnitude to SensorValue.\n"
        "- Gain: multiplies SensorValue by magnitude.\n"
        "- Drift: adds ramp (sample_index * magnitude).\n"
        "- Stuck: clamps SensorValue to constant magnitude.\n"
        "- Custom: evaluates a NumPy/Python expression using ONLY:\n"
        f"  variables x (current signal value), t (elapsed seconds from fault start), and functions/constants: {allowed_funcs}.\n"
        "  IMPORTANT: If the user asks for two different behaviors across consecutive intervals "
        "(e.g., '2sin(t) from 0 to 1s and tan(t) from there to 6s'), output MULTIPLE fault objects in the array "
        "with exact start and end times!\n"
        'Return strict JSON: {"faults": [{"type": "...", "magnitude": 1.0, "custom": "", "start": 0.0, "end": 1.0, "reason": "..."}]}.'
    )
    user_prompt = (
        f"Signal time range: [{time_min:.4f}, {time_max:.4f}] seconds. "
        f"Typical signal std/amplitude scale: {amp_scale:.4f}.\n"
        f"User Request: {prompt}"
    )

    raw, _ = call_gemini(key, model, system_prompt, user_prompt, image_path=None, expect_json=True)
    try:
        parsed = extract_json_payload(raw)
        faults = sanitize_fault_specs(parsed, time_min, time_max)
    except ValueError as first_err:
        # One automatic self-repair retry if Gemini emitted an invalid expression or JSON glitch
        repair_prompt = (
            f"{user_prompt}\n\nPrevious attempt failed validation with error: {first_err}\n"
            "Fix the expression/JSON strictly using only allowed functions and variables x, t."
        )
        raw_retry, _ = call_gemini(
            key, model, system_prompt, repair_prompt, image_path=None, expect_json=True
        )
        faults = sanitize_fault_specs(extract_json_payload(raw_retry), time_min, time_max)

    return {"faults": faults, "provider": f"Gemini ({model or 'gemini-2.5-flash'})"}


def diagnose_signal(
    api_key: str,
    model: str,
    timestamps: np.ndarray,
    values: np.ndarray,
    baseline_values: Optional[np.ndarray] = None,
    image_path: Optional[str] = None,
    user_question: str = "",
) -> Dict[str, Any]:
    """Run deterministic signal metrics and diagnose with Gemini (or offline DSP if no key)."""
    dsp_diag = offline_diagnosis(timestamps, values, baseline_values=baseline_values)
    key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        dsp_diag["provider"] = "Offline DSP Fallback (no Gemini API key)"
        return dsp_diag

    system_prompt = (
        "You are an expert sensor fault diagnostics engineer. "
        "Analyze the deterministic DSP measurements (and blind waveform PNG if attached) without inventing numbers. "
        "Return strict JSON with keys:\n"
        '  "status": "Normal" | "Faulty" | "Uncertain",\n'
        '  "confidence": "High" | "Medium" | "Low",\n'
        '  "summary": concise diagnostic string,\n'
        '  "fault_hypotheses": [{"type": "...", "start_time": 0.0, "end_time": 1.0, "reason": "..."}],\n'
        '  "highlight_regions": [{"start_time": 0.0, "end_time": 1.0, "label": "..."}],\n'
        '  "recommended_transformation": one of ("Original Signal", "Log(|Y|)", "Log(|X|)", "Derivative (dy/dx)"),\n'
        '  "transformation_reason": concise string.'
    )
    user_prompt = (
        f"DSP Analysis Report:\n{json.dumps(dsp_diag['signal_report'], indent=2)}\n\n"
        f"Question: {user_question.strip() or 'Diagnose any faults, intervals, and best transformation.'}"
    )

    raw, vision_note = call_gemini(
        key, model, system_prompt, user_prompt, image_path=image_path, expect_json=True
    )
    parsed = extract_json_payload(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Gemini diagnostic response must be a JSON object.")

    rec_tx = parsed.get("recommended_transformation", dsp_diag["recommended_transformation"])
    if rec_tx not in VALID_TRANSFORMATIONS:
        rec_tx = dsp_diag["recommended_transformation"]

    out = {
        "status": str(parsed.get("status", dsp_diag["status"])),
        "confidence": str(parsed.get("confidence", dsp_diag["confidence"])),
        "summary": str(parsed.get("summary", dsp_diag["summary"])),
        "fault_hypotheses": parsed.get("fault_hypotheses", dsp_diag["fault_hypotheses"]),
        "highlight_regions": parsed.get("highlight_regions", dsp_diag["highlight_regions"]),
        "recommended_transformation": rec_tx,
        "transformation_reason": str(
            parsed.get("transformation_reason", dsp_diag["transformation_reason"])
        ),
        "signal_report": dsp_diag["signal_report"],
        "provider": f"Gemini ({model or 'gemini-2.5-flash'})",
    }
    if vision_note:
        out["vision_note"] = vision_note
    return out


class GeminiWorker(QThread):
    """Background worker running Gemini API & DSP tasks off the GUI thread."""

    task_finished = pyqtSignal(str, dict)
    task_failed = pyqtSignal(str, str)

    def __init__(self, task_name: str, payload: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.task_name = task_name
        self.payload = payload

    def run(self) -> None:
        try:
            api_key = self.payload.get("api_key", "")
            model = self.payload.get("model", "gemini-2.5-flash")
            if self.task_name == "health_check":
                res = check_gemini_connection(api_key, model)
            elif self.task_name == "build_faults":
                res = build_faults_from_prompt(
                    api_key,
                    model,
                    self.payload["prompt"],
                    self.payload["time_min"],
                    self.payload["time_max"],
                    self.payload.get("amp_scale", 1.0),
                )
            elif self.task_name == "diagnose":
                res = diagnose_signal(
                    api_key,
                    model,
                    self.payload["timestamps"],
                    self.payload["values"],
                    baseline_values=self.payload.get("baseline_values"),
                    image_path=self.payload.get("image_path"),
                    user_question=self.payload.get("user_question", ""),
                )
            else:
                raise ValueError(f"Unknown GeminiWorker task: {self.task_name}")
            self.task_finished.emit(self.task_name, res)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            self.task_failed.emit(self.task_name, f"HTTP {exc.code}: {detail or exc.reason}")
        except Exception as exc:
            self.task_failed.emit(self.task_name, str(exc))
