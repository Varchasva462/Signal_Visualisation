import io
import json
import os
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

import numpy as np
import pandas as pd

from ai_client import (
    _UNAVAILABLE_MODELS,
    RequestCancelledError,
    _thinking_config_for_model,
    build_faults_from_prompt,
    call_gemini,
    check_gemini_connection,
    clear_gemini_api_key_from_env,
    diagnose_signal,
    extract_json_payload,
    get_gemini_key_status,
    list_available_gemini_models,
    load_gemini_api_key,
    mask_api_key,
    save_gemini_api_key_to_env,
)
from fault_engine import apply_fault_sequence
from signal_metrics import offline_diagnosis


class _FakeHTTPResponse:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestPhase2AI(unittest.TestCase):
    def setUp(self):
        _UNAVAILABLE_MODELS.clear()
        self.t = np.linspace(0.0, 10.0, 1000)
        self.y = np.sin(2.0 * np.pi * self.t)
        self.df = pd.DataFrame({"Timestamp": self.t, "SensorValue": self.y})

    def test_extract_json_payload(self):
        raw = '```json\n{"status": "Faulty", "faults": [{"type": "Bias"}]}\n```'
        parsed = extract_json_payload(raw)
        self.assertEqual(parsed["status"], "Faulty")

        # Trailing comma + raw newline inside string + truncated tail must still parse cleanly
        malformed = (
            '{\n  "status": "Faulty",\n  "summary": "Line one\nLine two",\n'
            '  "highlight_regions": [{"start_time": 1.0, "end_time": 2.0, "label": "Bias",},],\n'
            '  "fault_hypotheses": [{"type": "Bias", "start_time": 1.0'
        )
        repaired = extract_json_payload(malformed)
        self.assertEqual(repaired["status"], "Faulty")
        self.assertEqual(len(repaired["highlight_regions"]), 1)

    @patch("ai_client.urllib.request.urlopen")
    def test_diagnose_signal_falls_back_to_dsp_on_unparseable_json(self, mock_urlopen):
        mock_urlopen.return_value = _FakeHTTPResponse(
            {"candidates": [{"content": {"parts": [{"text": "Not valid JSON at all!"}]}}]}
        )
        res = diagnose_signal("AIzaFakeKey123", "gemini-3.5-flash-lite", self.t, self.y, baseline_values=self.y)
        self.assertEqual(res["status"], "Normal")
        self.assertIn("Fallback", res["provider"])

    def test_offline_diagnosis_detects_stuck_and_normal(self):
        normal = offline_diagnosis(self.t, self.y, baseline_values=self.y)
        self.assertEqual(normal["status"], "Normal")

        inj_df, _, _, _ = apply_fault_sequence(
            self.df,
            [
                {
                    "fault_id": 1,
                    "type": "Stuck",
                    "magnitude": 0.5,
                    "start_time": 4.0,
                    "end_time": 6.0,
                    "active": True,
                }
            ],
        )
        faulty = offline_diagnosis(
            self.t, inj_df["SensorValue"].to_numpy(), baseline_values=self.y
        )
        self.assertEqual(faulty["status"], "Faulty")
        self.assertTrue(len(faulty["highlight_regions"]) >= 1)

        # Global smooth replacement (e.g. 2*sin(t) replacing sin(2*pi*t) over [0, 10])
        inj_global, _, _, _ = apply_fault_sequence(
            self.df,
            [
                {
                    "fault_id": 1,
                    "type": "Custom",
                    "magnitude": 0.0,
                    "custom_expression": "2*sin(t)",
                    "start_time": 0.0,
                    "end_time": 10.0,
                    "active": True,
                }
            ],
        )
        glob_diag = offline_diagnosis(
            self.t, inj_global["SensorValue"].to_numpy(), baseline_values=self.y
        )
        self.assertEqual(glob_diag["status"], "Faulty")
        self.assertTrue(len(glob_diag["highlight_regions"]) >= 1)

        # Smooth thermal curve with zero faults should be Normal with zero highlight regions even blind
        t_therm = np.linspace(0.0, 60.0, 1000)
        rng = np.random.default_rng(42)
        y_therm = 24.0 + 4.5 * np.sin(2 * np.pi * t_therm / 60.0 - 0.5) + rng.normal(0.0, 0.08, 1000)
        therm_blind = offline_diagnosis(t_therm, y_therm, baseline_values=None)
        self.assertEqual(therm_blind["status"], "Normal")
        self.assertEqual(therm_blind["highlight_regions"], [])

    @patch("ai_client.urllib.request.urlopen")
    def test_normal_diagnosis_never_renders_highlight_regions(self, mock_urlopen):
        mock_urlopen.return_value = _FakeHTTPResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "status": "Normal",
                                            "confidence": "High",
                                            "summary": "Clean signal.",
                                            "fault_hypotheses": [],
                                            "highlight_regions": [],
                                            "recommended_transformation": "Original Signal",
                                            "transformation_reason": "Clean.",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            }
        )
        res = diagnose_signal("AIzaFakeKey123", "gemini-3.0-flash", self.t, self.y, baseline_values=self.y)
        self.assertEqual(res["status"], "Normal")
        self.assertEqual(res["highlight_regions"], [])
        self.assertEqual(res["fault_hypotheses"], [])

    @patch("ai_client.urllib.request.urlopen")
    def test_check_gemini_connection_and_build_faults_with_self_repair(self, mock_urlopen):
        mock_urlopen.return_value = _FakeHTTPResponse(
            {
                "models": [
                    {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.0-flash", "supportedGenerationMethods": ["generateContent"]},
                ]
            }
        )
        health = check_gemini_connection("AIzaFakeKey123", "gemini-2.5-flash")
        self.assertTrue(health["ok"])
        self.assertIn("gemini-2.5-flash", health["message"])

        # Simulate first LLM response with an invalid symbol, then self-repair retry succeeding
        calls = {"n": 0}

        def _gemini_side_effect(req, timeout=90):
            calls["n"] += 1
            if calls["n"] == 1:
                body = {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "faults": [
                                                    {
                                                        "type": "Custom",
                                                        "magnitude": 0,
                                                        "custom": "bad_func(t)",
                                                        "start": 0.0,
                                                        "end": 1.0,
                                                        "reason": "oops",
                                                    }
                                                ]
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            else:
                body = {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "faults": [
                                                    {
                                                        "type": "Custom",
                                                        "magnitude": 0,
                                                        "custom": "2*sin(t)",
                                                        "start": 0.0,
                                                        "end": 1.0,
                                                        "reason": "first part",
                                                    },
                                                    {
                                                        "type": "Custom",
                                                        "magnitude": 0,
                                                        "custom": "tan(t)",
                                                        "start": 1.0,
                                                        "end": 6.0,
                                                        "reason": "second part",
                                                    },
                                                ]
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            return _FakeHTTPResponse(body)

        mock_urlopen.side_effect = _gemini_side_effect
        built = build_faults_from_prompt(
            "AIzaFakeKey123",
            "gemini-2.5-flash",
            "2sin(t) from 0 to 1s and tan(t) from there to 6s",
            0.0,
            10.0,
            1.0,
        )
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(built["faults"]), 2)
        self.assertEqual(built["faults"][0]["custom"], "2*sin(t)")
        self.assertEqual(built["faults"][1]["custom"], "tan(t)")

    @patch("ai_client.urllib.request.urlopen")
    def test_diagnose_vision_fallback_on_http_400(self, mock_urlopen):
        calls = {"n": 0}

        def _side_effect(req, timeout=18):
            calls["n"] += 1
            if req.data and b"inlineData" in req.data:
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", {}, io.BytesIO(b"image not supported")
                )
            return _FakeHTTPResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "status": "Faulty",
                                                "confidence": "High",
                                                "summary": "Bias step detected.",
                                                "fault_hypotheses": [
                                                    {
                                                        "type": "Bias",
                                                        "start_time": 2.0,
                                                        "end_time": 4.0,
                                                        "reason": "Step jump.",
                                                    }
                                                ],
                                                "highlight_regions": [
                                                    {"start_time": 2.0, "end_time": 4.0, "label": "Bias"}
                                                ],
                                                "recommended_transformation": "Derivative (dy/dx)",
                                                "transformation_reason": "Highlights edges.",
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            )

        mock_urlopen.side_effect = _side_effect
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(b"\x89PNG\r\n\x1a\n")
            png_path = tf.name
        try:
            res = diagnose_signal(
                "AIzaFakeKey123",
                "gemini-2.5-flash",
                self.t,
                self.y,
                image_path=png_path,
            )
            self.assertGreaterEqual(calls["n"], 2)
            self.assertEqual(res["status"], "Faulty")
            self.assertIn("vision_note", res)
        finally:
            if os.path.exists(png_path):
                os.remove(png_path)

    @patch("ai_client.urllib.request.urlopen")
    def test_deprecated_model_404_auto_switches_to_live_model(self, mock_urlopen):
        calls = {"n": 0}

        def _side_effect(req, timeout=90):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    404,
                    "Not Found",
                    {},
                    io.BytesIO(b"models/gemini-2.5-flash is no longer available"),
                )
            if calls["n"] == 2:
                return _FakeHTTPResponse(
                    {
                        "models": [
                            {
                                "name": "models/gemini-3.0-flash",
                                "supportedGenerationMethods": ["generateContent"],
                            }
                        ]
                    }
                )
            return _FakeHTTPResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "faults": [
                                                    {
                                                        "type": "Custom",
                                                        "magnitude": 0,
                                                        "custom": "x + 3*sin(t)",
                                                        "start": 0.0,
                                                        "end": 1.0,
                                                        "reason": "sinusoidal increment",
                                                    }
                                                ]
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            )

        mock_urlopen.side_effect = _side_effect
        res = build_faults_from_prompt(
            "AIzaFakeKey123",
            "gemini-2.5-flash",
            "1 seconds such that each point gets increased by a value of 3sin(t)",
            0.0,
            10.0,
            1.0,
        )
        self.assertEqual(res["model_used"], "gemini-3.0-flash")
        self.assertEqual(res["faults"][0]["custom"], "x + 3*sin(t)")

    @patch("ai_client.time.sleep")
    @patch("ai_client.urllib.request.urlopen")
    def test_high_demand_503_fails_over_to_alternate_model(self, mock_urlopen, _mock_sleep):
        calls = {"n": 0}

        def _side_effect(req, timeout=90):
            calls["n"] += 1
            if calls["n"] in (1, 2):
                raise urllib.error.HTTPError(
                    req.full_url,
                    503,
                    "Service Unavailable",
                    {},
                    io.BytesIO(b"high demand"),
                )
            if calls["n"] == 3:
                return _FakeHTTPResponse(
                    {
                        "models": [
                            {
                                "name": "models/gemini-3.0-flash",
                                "supportedGenerationMethods": ["generateContent"],
                            },
                            {
                                "name": "models/gemini-2.5-flash-lite",
                                "supportedGenerationMethods": ["generateContent"],
                            },
                        ]
                    }
                )
            return _FakeHTTPResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "faults": [
                                                    {
                                                        "type": "Custom",
                                                        "magnitude": 0,
                                                        "custom": "2*sin(t)",
                                                        "start": 0.0,
                                                        "end": 1.0,
                                                        "reason": "sine",
                                                    }
                                                ]
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            )

        mock_urlopen.side_effect = _side_effect
        res = build_faults_from_prompt(
            "AIzaFakeKey123", "gemini-3.0-flash", "2sin(t) from 0 to 1 seconds", 0.0, 10.0, 1.0
        )
        self.assertEqual(res["model_used"], "gemini-2.5-flash-lite")
        self.assertEqual(res["faults"][0]["custom"], "2*sin(t)")

    @patch("ai_client.urllib.request.urlopen")
    def test_read_timeout_fails_over_to_alternate_model(self, mock_urlopen):
        calls = {"n": 0}

        def _side_effect(req, timeout=25):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("The read operation timed out")
            if calls["n"] == 2:
                return _FakeHTTPResponse(
                    {
                        "models": [
                            {
                                "name": "models/gemini-3.0-flash",
                                "supportedGenerationMethods": ["generateContent"],
                            },
                            {
                                "name": "models/gemini-2.0-flash",
                                "supportedGenerationMethods": ["generateContent"],
                            },
                        ]
                    }
                )
            return _FakeHTTPResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "faults": [
                                                    {
                                                        "type": "Custom",
                                                        "magnitude": 0,
                                                        "custom": "2*sin(t)",
                                                        "start": 0.0,
                                                        "end": 1.0,
                                                        "reason": "sine",
                                                    }
                                                ]
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            )

        mock_urlopen.side_effect = _side_effect
        res = build_faults_from_prompt(
            "AIzaFakeKey123", "gemini-3.0-flash", "2sin(t) from 0 to 1 second", 0.0, 10.0, 1.0
        )
        self.assertEqual(res["model_used"], "gemini-2.0-flash")
        self.assertEqual(res["faults"][0]["custom"], "2*sin(t)")

    def test_env_api_key_save_load_mask_clear(self):
        orig = os.environ.pop("GEMINI_API_KEY", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env_file = os.path.join(tmp, ".env")
                self.assertEqual(mask_api_key("AIzaSyDemoKey1234"), "****1234")
                self.assertFalse(get_gemini_key_status(env_path=env_file)["configured"])

                saved = save_gemini_api_key_to_env(
                    "AIzaSyDemoKey9876", env_path=env_file, persist_os_env=False
                )
                self.assertTrue(saved["ok"])
                self.assertEqual(saved["masked"], "****9876")
                self.assertEqual(load_gemini_api_key(env_path=env_file), "AIzaSyDemoKey9876")

                # Clear process env and confirm it reloads from .env file cleanly
                os.environ.pop("GEMINI_API_KEY", None)
                self.assertEqual(load_gemini_api_key(env_path=env_file), "AIzaSyDemoKey9876")
                st = get_gemini_key_status(env_path=env_file)
                self.assertTrue(st["configured"])
                self.assertEqual(st["masked"], "****9876")

                clear_gemini_api_key_from_env(env_path=env_file, clear_os_env=False)
                self.assertFalse(os.path.exists(env_file))
                self.assertEqual(load_gemini_api_key(env_path=env_file), "")
        finally:
            if orig is not None:
                os.environ["GEMINI_API_KEY"] = orig
            else:
                os.environ.pop("GEMINI_API_KEY", None)

    @patch("ai_client.urllib.request.urlopen")
    def test_model_curation_filters_irrelevant_and_deprecated(self, mock_urlopen):
        _UNAVAILABLE_MODELS.clear()
        mock_urlopen.return_value = _FakeHTTPResponse(
            {
                "models": [
                    {"name": "models/gemini-3.0-flash", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.5-flash-image", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.5-flash-tts", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.0-flash-001", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemma-3-27b-it", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-1.5-pro", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-robotics-er-1.5", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/gemini-2.0-flash", "supportedGenerationMethods": ["generateContent"]},
                ]
            }
        )
        models = list_available_gemini_models("AIzaFakeKey123")
        self.assertEqual(models, ["gemini-3.0-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"])

    def test_thinking_config_levels_and_cancel_event(self):
        import threading

        self.assertEqual(_thinking_config_for_model("gemini-3.0-flash", "low"), {"thinkingLevel": "LOW"})
        self.assertEqual(_thinking_config_for_model("gemini-3.0-flash", "high"), {"thinkingLevel": "HIGH"})
        self.assertEqual(_thinking_config_for_model("gemini-2.5-flash", "low"), {"thinkingBudget": 0})
        self.assertEqual(_thinking_config_for_model("gemini-2.5-flash", "medium"), {"thinkingBudget": 1024})
        self.assertEqual(_thinking_config_for_model("gemini-2.5-pro", "low"), {"thinkingBudget": 128})
        self.assertIsNone(_thinking_config_for_model("gemini-2.0-flash", "high"))

        ev = threading.Event()
        ev.set()
        with self.assertRaises(RequestCancelledError):
            call_gemini("AIzaFakeKey123", "gemini-3.0-flash", "sys", "usr", cancel_event=ev)


if __name__ == "__main__":
    unittest.main()
