import base64
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from fault_engine import SAFE_MATH_DICT, validate_custom_expression
from signal_metrics import offline_diagnosis

ENV_VAR_NAME = "GEMINI_API_KEY"
_PLACEHOLDER_KEY = "your_gemini_api_key_here"
DEFAULT_GEMINI_MODELS = [
    "gemini-3.0-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.5-pro",
]
_UNAVAILABLE_MODELS = set()
_EXCLUDED_MODEL_TOKENS = (
    "tts",
    "image",
    "audio",
    "live",
    "robotics",
    "computer-use",
    "customtools",
    "deep-research",
    "embedding",
    "aqa",
    "learnlm",
    "veo",
    "imagen",
    "gemma",
    "gemini-1.",
    "-exp",
    "preview",
)
VALID_FAULT_TYPES = ("Bias", "Gain", "Drift", "Stuck", "Custom")
VALID_TRANSFORMATIONS = (
    "Original Signal",
    "Log(|Y|)",
    "Log(|X|)",
    "Derivative (dy/dx)",
)
THINKING_LEVELS = ("low", "medium", "high")


class RequestCancelledError(Exception):
    """Raised when an in-flight AI request is cancelled by the user."""


def _default_env_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")


def mask_api_key(key: str) -> str:
    cleaned = (key or "").strip()
    if not cleaned:
        return "Not configured"
    if len(cleaned) <= 6:
        return "****"
    return f"****{cleaned[-4:]}"


def _read_key_from_dotenv(env_path: Optional[str] = None) -> str:
    path = env_path or _default_env_path()
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                if k.strip() == ENV_VAR_NAME:
                    val = v.strip().strip('"').strip("'")
                    if val and val != _PLACEHOLDER_KEY:
                        return val
    except OSError:
        return ""
    return ""


def load_gemini_api_key(explicit_key: str = "", env_path: Optional[str] = None) -> str:
    """Resolve Gemini API key from explicit input, process environment, or local .env file."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_val = os.environ.get(ENV_VAR_NAME, "").strip()
    if env_val and env_val != _PLACEHOLDER_KEY:
        return env_val
    dotenv_val = _read_key_from_dotenv(env_path)
    if dotenv_val:
        os.environ[ENV_VAR_NAME] = dotenv_val
        return dotenv_val
    return ""


def get_gemini_key_status(env_path: Optional[str] = None) -> Dict[str, Any]:
    """Return non-sensitive status of GEMINI_API_KEY without exposing the raw secret."""
    env_val = os.environ.get(ENV_VAR_NAME, "").strip()
    if env_val and env_val != _PLACEHOLDER_KEY:
        return {
            "configured": True,
            "source": "Environment Variable",
            "masked": mask_api_key(env_val),
        }
    dotenv_val = _read_key_from_dotenv(env_path)
    if dotenv_val:
        os.environ[ENV_VAR_NAME] = dotenv_val
        return {
            "configured": True,
            "source": ".env File",
            "masked": mask_api_key(dotenv_val),
        }
    return {"configured": False, "source": "None", "masked": "Not configured"}


def _set_windows_user_env(name: str, value: Optional[str]) -> bool:
    """Persist or delete a User Environment Variable in HKCU\\Environment on Windows."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE
        ) as key:
            if value is None:
                try:
                    winreg.DeleteValue(key, name)
                except FileNotFoundError:
                    pass
            else:
                winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
        # Notify Explorer/new processes with short 500ms timeout
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x0002, 500, None)
        return True
    except Exception:
        return False


def save_gemini_api_key_to_env(
    api_key: str,
    env_path: Optional[str] = None,
    persist_os_env: bool = True,
) -> Dict[str, Any]:
    """Store Gemini API key in os.environ, local gitignored .env, and Windows User Env."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        raise ValueError("Paste a non-empty Gemini API key before saving.")

    os.environ[ENV_VAR_NAME] = cleaned
    path = env_path or _default_env_path()
    lines: List[str] = []
    replaced = False
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith(f"{ENV_VAR_NAME}="):
                    lines.append(f"{ENV_VAR_NAME}={cleaned}\n")
                    replaced = True
                else:
                    lines.append(line if line.endswith("\n") else line + "\n")
    if not replaced:
        lines.append(f"{ENV_VAR_NAME}={cleaned}\n")

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    os_saved = _set_windows_user_env(ENV_VAR_NAME, cleaned) if persist_os_env else False
    return {
        "ok": True,
        "masked": mask_api_key(cleaned),
        "env_file": path,
        "os_persisted": os_saved,
    }


def clear_gemini_api_key_from_env(
    env_path: Optional[str] = None,
    clear_os_env: bool = True,
) -> Dict[str, Any]:
    """Remove GEMINI_API_KEY from process env, local .env file, and Windows User Env."""
    os.environ.pop(ENV_VAR_NAME, None)
    path = env_path or _default_env_path()
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            kept = [line for line in f if not line.strip().startswith(f"{ENV_VAR_NAME}=")]
        if kept:
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(kept)
        else:
            os.remove(path)

    os_cleared = _set_windows_user_env(ENV_VAR_NAME, None) if clear_os_env else False
    return {"ok": True, "os_cleared": os_cleared}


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


def _escape_newlines_in_json_strings(text: str) -> str:
    """Escape raw unescaped newlines inside JSON string literals."""
    out: List[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\":
            out.append(ch)
            escaped = True
            continue
        if ch == '"':
            out.append(ch)
            in_str = not in_str
            continue
        if in_str and ch == "\n":
            out.append("\\n")
            continue
        if in_str and ch == "\r":
            out.append("\\r")
            continue
        out.append(ch)
    return "".join(out)


def _close_truncated_json(text: str) -> Optional[Any]:
    """Attempt to recover a truncated JSON object/array by trimming tail and closing brackets."""
    s = re.sub(r",\s*([}\]])", r"\1", _escape_newlines_in_json_strings(text.strip()))
    # Try cutting back progressively at commas/braces up to 80 steps when truncated mid-token
    for trim_idx in [len(s)] + [m.start() for m in list(re.finditer(r"[,}\]]", s))[-40:][::-1]]:
        frag = s[:trim_idx].rstrip().rstrip(",")
        if not frag:
            continue
        stack: List[str] = []
        in_str = False
        esc = False
        for ch in frag:
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    stack.append("}")
                elif ch == "[":
                    stack.append("]")
                elif ch in ("}", "]") and stack and stack[-1] == ch:
                    stack.pop()
        if in_str:
            continue
        repaired = re.sub(r",\s*([}\]])", r"\1", frag + "".join(reversed(stack)))
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            continue
    return None


def extract_json_payload(raw_text: str) -> Any:
    """Extract and repair JSON object/array from Gemini output."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    elif cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE).strip()

    for candidate in (
        cleaned,
        re.sub(r",\s*([}\]])", r"\1", cleaned),
        re.sub(r",\s*([}\]])", r"\1", _escape_newlines_in_json_strings(cleaned)),
    ):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    obj_i, arr_i = cleaned.find("{"), cleaned.find("[")
    starts = [i for i in (obj_i, arr_i) if i != -1]
    if not starts:
        raise ValueError(f"Gemini response did not contain JSON: {raw_text[:200]}")

    start = min(starts)
    sub = cleaned[start:]

    # Handle trailing commentary after a complete JSON value
    try:
        parsed_obj, _ = json.JSONDecoder().raw_decode(sub)
        return parsed_obj
    except json.JSONDecodeError:
        pass

    end = sub.rfind("}" if sub[0] == "{" else "]")
    if end > 0:
        sliced = sub[: end + 1]
        for candidate in (
            sliced,
            re.sub(r",\s*([}\]])", r"\1", sliced),
            re.sub(r",\s*([}\]])", r"\1", _escape_newlines_in_json_strings(sliced)),
        ):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    recovered = _close_truncated_json(sub)
    if recovered is not None:
        return recovered

    raise ValueError(f"Malformed JSON in Gemini response: {raw_text[:200]}")


def list_available_gemini_models(api_key: str) -> List[str]:
    """Fetch and curate only relevant, working Gemini Flash/Pro models (max 5)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    resp = _http_json(url, timeout=12)
    raw_models = [
        m["name"].replace("models/", "")
        for m in resp.get("models", [])
        if "generateContent" in m.get("supportedGenerationMethods", [])
    ]

    def _is_relevant(name: str, allow_preview: bool = False) -> bool:
        low = name.lower()
        if not low.startswith("gemini-"):
            return False
        if name in _UNAVAILABLE_MODELS:
            return False
        # Exclude dated snapshots (-001, -002, -latest, -09-2025, etc.) to keep list clean
        if re.search(r"-(?:\d{3}|latest|\d{2}-\d{4})$", low):
            return False
        for tok in _EXCLUDED_MODEL_TOKENS:
            if allow_preview and tok in ("preview", "-exp"):
                continue
            if tok in low:
                return False
        return ("flash" in low or "pro" in low)

    filtered = [m for m in raw_models if _is_relevant(m, allow_preview=False)]
    if not filtered:
        filtered = [m for m in raw_models if _is_relevant(m, allow_preview=True)]

    def _rank(name: str) -> Tuple[int, int, str]:
        low = name.lower()
        ver_match = re.search(r"gemini-(\d+)\.(\d+)", low)
        ver_score = -(int(ver_match.group(1)) * 100 + int(ver_match.group(2))) if ver_match else 0
        # Prefer fast Flash / Flash-Lite models over slower Pro models
        tier = 0 if "flash" in low else 1
        lite_penalty = 1 if "lite" in low else 0
        return (tier, ver_score * 10 + lite_penalty, low)

    deduped = list(dict.fromkeys(sorted(filtered, key=_rank)))
    return deduped[:5]


def _thinking_config_for_model(
    model_name: str, thinking_level: str = "low"
) -> Optional[Dict[str, Any]]:
    """Map user-selected thinking level ('low'|'medium'|'high') to model-specific config."""
    lvl = (thinking_level or "low").strip().lower()
    if lvl not in THINKING_LEVELS:
        lvl = "low"
    low_name = model_name.lower()
    if "gemini-3" in low_name:
        return {"thinkingLevel": lvl.upper()}
    if "gemini-2.5" in low_name:
        if "pro" in low_name:
            budgets = {"low": 128, "medium": 1024, "high": 4096}
        else:
            budgets = {"low": 0, "medium": 1024, "high": 4096}
        return {"thinkingBudget": budgets[lvl]}
    return None


def _request_limits_for_thinking(thinking_level: str) -> Tuple[int, int]:
    """Return (timeout_seconds, max_output_tokens) scaled to thinking depth."""
    lvl = (thinking_level or "low").strip().lower()
    if lvl == "high":
        return 55, 5000
    if lvl == "medium":
        return 38, 2800
    return 25, 1600


def check_gemini_connection(api_key: str, model: str = "gemini-3.0-flash") -> Dict[str, Any]:
    """Verify Gemini API key and return curated relevant generateContent models."""
    key = load_gemini_api_key(api_key)
    if not key:
        return {
            "ok": False,
            "message": "No Gemini API key configured. Paste your key and click 'Save to Env' (or set GEMINI_API_KEY).",
        }

    models = list_available_gemini_models(key)
    chosen = (model or "").strip() or (models[0] if models else "gemini-3.0-flash")
    recommended = models[0] if models else chosen
    if models and chosen not in models:
        return {
            "ok": True,
            "available_models": models,
            "recommended_model": recommended,
            "message": (
                f"API Key verified! Switched from '{chosen}' to '{recommended}'.\n"
                f"Relevant models: {', '.join(models)}"
            ),
        }
    return {
        "ok": True,
        "available_models": models,
        "recommended_model": chosen,
        "message": f"Connected to Google Gemini API! Active model: '{chosen}'.\nAvailable: {', '.join(models)}",
    }


def call_gemini(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_path: Optional[str] = None,
    expect_json: bool = True,
    thinking_level: str = "low",
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[str, Optional[str], str]:
    """Call Gemini generateContent REST API with thinking-level control, cancellation, and failover.

    Returns (response_text, optional_note, model_actually_used).
    """
    if cancel_event is not None and cancel_event.is_set():
        raise RequestCancelledError("Request cancelled by user.")

    key = load_gemini_api_key(api_key)
    if not key:
        raise ValueError("Gemini API key is required.")

    gem_model = (model or "gemini-3.0-flash").strip()
    timeout_s, max_out_tokens = _request_limits_for_thinking(thinking_level)

    def _check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise RequestCancelledError("Request cancelled by user.")

    def _send(
        target_model: str,
        use_image: bool,
        use_json_mime: bool,
        use_thinking_cfg: bool,
    ) -> str:
        _check_cancelled()
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{target_model}:generateContent?key={key}"
        )
        parts: List[Dict[str, Any]] = [{"text": f"{system_prompt}\n\n{user_prompt}"}]
        if use_image and image_path and os.path.exists(image_path):
            with open(image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("ascii")
            parts.append({"inlineData": {"mimeType": "image/png", "data": img_b64}})

        gen_cfg: Dict[str, Any] = {"temperature": 0.1, "maxOutputTokens": max_out_tokens}
        if use_json_mime:
            gen_cfg["responseMimeType"] = "application/json"
        if use_thinking_cfg:
            t_cfg = _thinking_config_for_model(target_model, thinking_level=thinking_level)
            if t_cfg:
                gen_cfg["thinkingConfig"] = t_cfg

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        resp = _http_json(endpoint, payload=payload, timeout=timeout_s)
        _check_cancelled()
        cands = resp.get("candidates", [])
        if not cands:
            raise RuntimeError("Gemini API returned no candidates.")
        return "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))

    def _call_for_model(target_model: str) -> Tuple[str, Optional[str]]:
        has_thinking = _thinking_config_for_model(target_model, thinking_level=thinking_level) is not None
        try:
            return (
                _send(
                    target_model,
                    use_image=bool(image_path),
                    use_json_mime=expect_json,
                    use_thinking_cfg=has_thinking,
                ),
                None,
            )
        except urllib.error.HTTPError as exc:
            if exc.code != 400:
                raise
            if has_thinking:
                try:
                    return (
                        _send(
                            target_model,
                            use_image=bool(image_path),
                            use_json_mime=expect_json,
                            use_thinking_cfg=False,
                        ),
                        None,
                    )
                except urllib.error.HTTPError as exc2:
                    if exc2.code != 400:
                        raise
            if image_path:
                try:
                    text = _send(
                        target_model,
                        use_image=False,
                        use_json_mime=expect_json,
                        use_thinking_cfg=False,
                    )
                    return (
                        text,
                        f"Model '{target_model}' rejected image attachment; used DSP metrics + text.",
                    )
                except urllib.error.HTTPError as exc3:
                    if exc3.code != 400:
                        raise
            if expect_json:
                text = _send(
                    target_model,
                    use_image=False,
                    use_json_mime=False,
                    use_thinking_cfg=False,
                )
                return text, None
            raise

    def _is_retryable_exc(err: Exception) -> Optional[str]:
        if isinstance(err, urllib.error.HTTPError) and err.code in (404, 429, 503):
            return "404" if err.code == 404 else f"HTTP {err.code} busy"
        if isinstance(err, (TimeoutError, urllib.error.URLError)):
            return "timed out"
        return None

    try:
        text, note = _call_for_model(gem_model)
        return text, note, gem_model
    except Exception as exc:
        if isinstance(exc, RequestCancelledError):
            raise
        reason = _is_retryable_exc(exc)
        if not reason:
            raise
        if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
            _UNAVAILABLE_MODELS.add(gem_model)

        if isinstance(exc, urllib.error.HTTPError) and exc.code in (429, 503):
            _check_cancelled()
            time.sleep(0.5)
            _check_cancelled()
            try:
                text, note = _call_for_model(gem_model)
                return text, note, gem_model
            except Exception as retry_exc:
                if isinstance(retry_exc, RequestCancelledError):
                    raise
                reason = _is_retryable_exc(retry_exc)
                if not reason:
                    raise

        _check_cancelled()
        live_models = list_available_gemini_models(key)
        for candidate in live_models:
            if candidate == gem_model:
                continue
            _check_cancelled()
            try:
                text, note = _call_for_model(candidate)
                switch_note = f"Switched from '{gem_model}' ({reason}) to '{candidate}'."
                full_note = f"{switch_note} {note}".strip() if note else switch_note
                return text, full_note, candidate
            except Exception as inner_exc:
                if isinstance(inner_exc, RequestCancelledError):
                    raise
                if isinstance(inner_exc, urllib.error.HTTPError) and inner_exc.code == 404:
                    _UNAVAILABLE_MODELS.add(candidate)
                if _is_retryable_exc(inner_exc):
                    continue
                raise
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
    thinking_level: str = "low",
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Use Gemini API to translate any plain-English or math prompt into validated FaultBlocks."""
    key = load_gemini_api_key(api_key)
    if not key:
        raise ValueError(
            "Configure GEMINI_API_KEY first (paste key and click 'Save to Env') to convert prompts into faults."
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

    raw, _, used_model = call_gemini(
        key,
        model,
        system_prompt,
        user_prompt,
        image_path=None,
        expect_json=True,
        thinking_level=thinking_level,
        cancel_event=cancel_event,
    )
    try:
        parsed = extract_json_payload(raw)
        faults = sanitize_fault_specs(parsed, time_min, time_max)
    except ValueError as first_err:
        # One automatic self-repair retry if Gemini emitted an invalid expression or JSON glitch
        repair_prompt = (
            f"{user_prompt}\n\nPrevious attempt failed validation with error: {first_err}\n"
            "Fix the expression/JSON strictly using only allowed functions and variables x, t."
        )
        raw_retry, _, used_model = call_gemini(
            key,
            used_model,
            system_prompt,
            repair_prompt,
            image_path=None,
            expect_json=True,
            thinking_level=thinking_level,
            cancel_event=cancel_event,
        )
        faults = sanitize_fault_specs(extract_json_payload(raw_retry), time_min, time_max)

    return {"faults": faults, "model_used": used_model, "provider": f"Gemini ({used_model})"}


def diagnose_signal(
    api_key: str,
    model: str,
    timestamps: np.ndarray,
    values: np.ndarray,
    baseline_values: Optional[np.ndarray] = None,
    image_path: Optional[str] = None,
    user_question: str = "",
    thinking_level: str = "low",
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Run deterministic signal metrics and diagnose with Gemini (or offline DSP if no key)."""
    dsp_diag = offline_diagnosis(timestamps, values, baseline_values=baseline_values)
    key = load_gemini_api_key(api_key)
    if not key:
        dsp_diag["provider"] = "Offline DSP Fallback (no GEMINI_API_KEY configured)"
        return dsp_diag

    system_prompt = (
        "You are an expert sensor fault diagnostics engineer. "
        "Analyze the deterministic DSP measurements (and blind waveform PNG if attached) without inventing numbers.\n"
        "IMPORTANT: If 'baseline_comparison' is present in the DSP report with 'modified_sample_fraction' > 0, "
        "the current signal differs from the loaded Base Data baseline — you MUST classify 'status' as 'Faulty', "
        "explain how it differs from the baseline (e.g. amplitude/frequency/waveform replacement, offset, drift, stuck), "
        "and include the affected intervals from 'deviation_intervals' in 'highlight_regions'.\n"
        "When a blind waveform PNG is attached, refine 'highlight_regions' start_time/end_time to match the sharp "
        "visible step/ramp/flatline onset and recovery edges rather than over-wide sliding-window bounds.\n"
        "Return strict JSON with keys:\n"
        '  "status": "Normal" | "Faulty" | "Uncertain",\n'
        '  "confidence": "High" | "Medium" | "Low",\n'
        '  "summary": concise diagnostic string,\n'
        '  "fault_hypotheses": [{"type": "...", "start_time": 0.0, "end_time": 1.0, "reason": "..."}],\n'
        '  "highlight_regions": [{"start_time": 0.0, "end_time": 1.0, "label": "..."}],\n'
        '  "recommended_transformation": one of ("Original Signal", "Log(|Y|)", "Log(|X|)", "Derivative (dy/dx)"),\n'
        '  "transformation_reason": concise string.\n'
        "Output compact single-line valid JSON with no trailing commas. Keep summary/reasons brief (< 25 words)."
    )
    compact_report = {
        k: v
        for k, v in dsp_diag["signal_report"].items()
        if v not in ([], {}, None)
    }
    user_prompt = (
        f"DSP Report:\n{json.dumps(compact_report, separators=(',', ':'))}\n\n"
        f"Question: {user_question.strip() or 'Diagnose any faults, intervals, and best transformation.'}"
    )

    raw, vision_note, used_model = call_gemini(
        key,
        model,
        system_prompt,
        user_prompt,
        image_path=image_path,
        expect_json=True,
        thinking_level=thinking_level,
        cancel_event=cancel_event,
    )
    try:
        parsed = extract_json_payload(raw)
        if not isinstance(parsed, dict):
            raise ValueError("Gemini diagnostic response must be a JSON object.")
    except (ValueError, json.JSONDecodeError) as parse_exc:
        fallback = dict(dsp_diag)
        fallback["model_used"] = used_model
        fallback["provider"] = f"Offline DSP Fallback (repaired from invalid AI JSON)"
        fallback["vision_note"] = (
            f"{vision_note} | " if vision_note else ""
        ) + f"Gemini JSON parse fallback: {parse_exc}"
        return fallback

    rec_tx = parsed.get("recommended_transformation", dsp_diag["recommended_transformation"])
    if rec_tx not in VALID_TRANSFORMATIONS:
        rec_tx = dsp_diag["recommended_transformation"]

    # Guard against LLM falsely reporting Normal when baseline was modified, or leaving highlights on Normal
    base_cmp = dsp_diag["signal_report"].get("baseline_comparison")
    status = str(parsed.get("status", dsp_diag["status"]))
    hyps = parsed.get("fault_hypotheses")
    regions = parsed.get("highlight_regions")
    summary = str(parsed.get("summary", dsp_diag["summary"]))

    if base_cmp is not None and base_cmp.get("modified_sample_fraction", 0.0) == 0.0:
        status = "Normal"
        hyps = []
        regions = []
    elif base_cmp and base_cmp.get("modified_sample_fraction", 0.0) > 0 and status.lower() == "normal":
        status = "Faulty"
        hyps = dsp_diag["fault_hypotheses"]
        regions = dsp_diag["highlight_regions"]
        summary = (
            f"Signal differs from baseline across {base_cmp['modified_sample_fraction']*100:.1f}% of samples "
            f"(RMS residual {base_cmp['residual_rms']:.4f}, std {base_cmp['baseline_std']} -> {base_cmp['current_std']})."
        )
    elif status.lower() == "normal":
        hyps = []
        regions = []
    else:
        if hyps is None:
            hyps = dsp_diag["fault_hypotheses"]
        if regions is None:
            regions = dsp_diag["highlight_regions"]

    out = {
        "status": status,
        "confidence": str(parsed.get("confidence", dsp_diag["confidence"])),
        "summary": summary,
        "fault_hypotheses": hyps,
        "highlight_regions": regions,
        "recommended_transformation": rec_tx,
        "transformation_reason": str(
            parsed.get("transformation_reason", dsp_diag["transformation_reason"])
        ),
        "signal_report": dsp_diag["signal_report"],
        "model_used": used_model,
        "provider": f"Gemini ({used_model})",
    }
    if vision_note:
        out["vision_note"] = vision_note
    return out


def diagnose_vision_only(
    api_key: str,
    model: str,
    image_path: str,
    thinking_level: str = "low",
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Evaluate strictly from the blind waveform PNG without DSP numerical metrics."""
    key = load_gemini_api_key(api_key)
    if not key:
        raise ValueError("Gemini API key is required for Vision-Only evaluation.")
    if not image_path or not os.path.exists(image_path):
        raise ValueError(f"Blind PNG image is required for Vision-Only mode: {image_path}")

    system_prompt = (
        "You are a visual sensor waveform fault analyst. Inspect ONLY the attached waveform plot image.\n"
        "Determine whether the waveform looks Normal or Faulty, estimate approximate anomalous time intervals "
        "from the x-axis ticks if visible, and return strict compact JSON with keys:\n"
        '  "status": "Normal" | "Faulty" | "Uncertain",\n'
        '  "confidence": "High" | "Medium" | "Low",\n'
        '  "summary": concise visual observation,\n'
        '  "fault_hypotheses": [{"type": "...", "start_time": 0.0, "end_time": 1.0, "reason": "..."}],\n'
        '  "highlight_regions": [{"start_time": 0.0, "end_time": 1.0, "label": "..."}],\n'
        '  "recommended_transformation": one of ("Original Signal", "Log(|Y|)", "Log(|X|)", "Derivative (dy/dx)"),\n'
        '  "transformation_reason": concise string.\n'
        "Output compact single-line valid JSON with no trailing commas. Keep text brief (< 25 words)."
    )
    raw, vision_note, used_model = call_gemini(
        key,
        model,
        system_prompt,
        "Classify this blind sensor waveform plot visually.",
        image_path=image_path,
        expect_json=True,
        thinking_level=thinking_level,
        cancel_event=cancel_event,
    )
    parsed = extract_json_payload(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Vision-Only diagnostic response must be a JSON object.")

    status = str(parsed.get("status", "Uncertain"))
    hyps = parsed.get("fault_hypotheses") or []
    regions = parsed.get("highlight_regions") or []
    if status.lower() == "normal":
        hyps, regions = [], []

    rec_tx = parsed.get("recommended_transformation", "Original Signal")
    if rec_tx not in VALID_TRANSFORMATIONS:
        rec_tx = "Original Signal"

    out = {
        "status": status,
        "confidence": str(parsed.get("confidence", "Medium")),
        "summary": str(parsed.get("summary", "")),
        "fault_hypotheses": hyps,
        "highlight_regions": regions,
        "recommended_transformation": rec_tx,
        "transformation_reason": str(parsed.get("transformation_reason", "")),
        "model_used": used_model,
        "provider": f"Gemini Vision-Only ({used_model})",
    }
    if vision_note:
        out["vision_note"] = vision_note
    return out


class GeminiWorker(QThread):
    """Background worker running Gemini API & DSP tasks off the GUI thread."""

    task_finished = pyqtSignal(str, dict)
    task_failed = pyqtSignal(str, str)
    task_cancelled = pyqtSignal(str)

    def __init__(self, task_name: str, payload: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.task_name = task_name
        self.payload = payload
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            api_key = self.payload.get("api_key", "")
            model = self.payload.get("model", "gemini-3.0-flash")
            thinking_level = self.payload.get("thinking_level", "low")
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
                    thinking_level=thinking_level,
                    cancel_event=self.cancel_event,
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
                    thinking_level=thinking_level,
                    cancel_event=self.cancel_event,
                )
            elif self.task_name == "evaluate_dataset":
                from evaluate_dataset import evaluate_dataset_folder

                res = evaluate_dataset_folder(
                    self.payload["dataset_dir"],
                    mode=self.payload.get("mode", "hybrid"),
                    api_key=api_key,
                    model=model,
                    thinking_level=thinking_level,
                    cancel_event=self.cancel_event,
                )
            elif self.task_name == "ablate_dataset":
                from evaluate_dataset import compare_modes_on_dataset

                res = compare_modes_on_dataset(
                    self.payload["dataset_dir"],
                    api_key=api_key,
                    model=model,
                    thinking_level=thinking_level,
                    cancel_event=self.cancel_event,
                )
            else:
                raise ValueError(f"Unknown AIWorker task: {self.task_name}")
            if self.cancel_event.is_set():
                self.task_cancelled.emit(self.task_name)
                return
            self.task_finished.emit(self.task_name, res)
        except RequestCancelledError:
            self.task_cancelled.emit(self.task_name)
        except urllib.error.HTTPError as exc:
            if self.cancel_event.is_set():
                self.task_cancelled.emit(self.task_name)
                return
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            self.task_failed.emit(self.task_name, f"HTTP {exc.code}: {detail or exc.reason}")
        except Exception as exc:
            if self.cancel_event.is_set():
                self.task_cancelled.emit(self.task_name)
                return
            self.task_failed.emit(self.task_name, str(exc))
