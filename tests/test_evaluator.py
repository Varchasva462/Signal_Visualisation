import csv
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from evaluate_dataset import (
    compare_modes_on_dataset,
    compute_interval_iou,
    evaluate_dataset_folder,
)
from fault_engine import apply_fault_sequence, build_ground_truth_metadata


def _write_synthetic_dataset(root_dir: str):
    rng = np.random.default_rng(123)
    t = np.linspace(0.0, 10.0, 501)
    y_base = 2.0 * np.sin(0.6 * t) + rng.normal(0.0, 0.08, size=len(t))
    df_base = pd.DataFrame({"Timestamp": t, "SensorValue": y_base})

    # Sample 1: Healthy
    csv1 = os.path.join(root_dir, "sample_0001_signal.csv")
    png1 = os.path.join(root_dir, "sample_0001_blind.png")
    gt1 = os.path.join(root_dir, "sample_0001_gt.json")
    df_base.to_csv(csv1, index=False)
    with open(png1, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\nfake1")
    with open(gt1, "w", encoding="utf-8") as f:
        json.dump(build_ground_truth_metadata("sine.csv", t, y_base, []), f)

    # Sample 2: Faulty (Strong Bias step in [4.0, 6.0])
    specs = [
        {
            "fault_id": 1,
            "type": "Bias",
            "magnitude": 6.0,
            "custom_expression": "",
            "start_time": 4.0,
            "end_time": 6.0,
            "active": True,
        }
    ]
    inj_df, _, _, _ = apply_fault_sequence(df_base, specs)
    csv2 = os.path.join(root_dir, "sample_0002_signal.csv")
    png2 = os.path.join(root_dir, "sample_0002_blind.png")
    gt2 = os.path.join(root_dir, "sample_0002_gt.json")
    inj_df.to_csv(csv2, index=False)
    with open(png2, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\nfake2")
    with open(gt2, "w", encoding="utf-8") as f:
        json.dump(
            build_ground_truth_metadata(
                "sine.csv",
                inj_df["Timestamp"].to_numpy(),
                inj_df["SensorValue"].to_numpy(),
                specs,
            ),
            f,
        )


class TestEvaluator(unittest.TestCase):
    def test_interval_iou(self):
        self.assertAlmostEqual(
            compute_interval_iou([(2.0, 6.0)], [(4.0, 8.0)]), 2.0 / 6.0, places=4
        )
        self.assertEqual(compute_interval_iou([], []), 1.0)
        self.assertEqual(compute_interval_iou([(0.0, 1.0)], []), 0.0)

    def test_evaluate_dataset_dsp_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_dataset(tmp)
            summary = evaluate_dataset_folder(tmp, mode="dsp")
            self.assertEqual(summary["total_samples"], 2)
            self.assertEqual(summary["confusion_matrix"]["tp"], 1)
            self.assertEqual(summary["confusion_matrix"]["tn"], 1)
            self.assertEqual(summary["accuracy"], 1.0)
            self.assertEqual(summary["f1_score"], 1.0)
            self.assertGreater(summary["mean_temporal_iou"], 0.2)
            self.assertIn("Bias", summary["per_fault_type"])
            self.assertIn("Healthy", summary["per_fault_type"])
            self.assertTrue(os.path.exists(summary["summary_path"]))
            self.assertTrue(os.path.exists(summary["details_path"]))

            with open(summary["details_path"], "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)

    @patch("evaluate_dataset.diagnose_signal")
    @patch("evaluate_dataset.diagnose_vision_only")
    def test_ablation_comparison_mocked_gemini(self, mock_vision, mock_hybrid):
        def fake_vision(api_key, model, image_path, thinking_level="low", cancel_event=None):
            is_faulty = "sample_0002" in os.path.basename(image_path)
            return {
                "status": "Faulty" if is_faulty else "Normal",
                "summary": "mock vision",
                "highlight_regions": [{"start_time": 4.0, "end_time": 6.0}] if is_faulty else [],
            }

        def fake_hybrid(
            api_key,
            model,
            timestamps,
            values,
            baseline_values=None,
            image_path=None,
            thinking_level="low",
            cancel_event=None,
        ):
            is_faulty = bool(image_path and "sample_0002" in os.path.basename(image_path))
            return {
                "status": "Faulty" if is_faulty else "Normal",
                "summary": "mock hybrid",
                "highlight_regions": [{"start_time": 4.1, "end_time": 5.9}] if is_faulty else [],
            }

        mock_vision.side_effect = fake_vision
        mock_hybrid.side_effect = fake_hybrid

        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_dataset(tmp)
            out = compare_modes_on_dataset(
                tmp, api_key="fake_test_key", model="gemini-3.0-flash", thinking_level="low"
            )
            self.assertEqual(out["modes_evaluated"], ["dsp", "vision", "hybrid"])
            self.assertEqual(len(out["comparison"]), 3)
            self.assertTrue(os.path.exists(out["comparison_json"]))
            self.assertTrue(os.path.exists(out["comparison_csv"]))
            for row in out["comparison"]:
                self.assertEqual(row["f1_score"], 1.0)

    @patch("evaluate_dataset.diagnose_signal")
    def test_evaluate_hybrid_resilient_on_sample_error(self, mock_hybrid):
        # First sample triggers malformed JSON error; evaluation must fall back cleanly instead of crashing
        mock_hybrid.side_effect = [
            ValueError("Expecting ',' delimiter: line 46 column 6"),
            {
                "status": "Faulty",
                "summary": "Bias step",
                "highlight_regions": [{"start_time": 4.0, "end_time": 6.0}],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            _write_synthetic_dataset(tmp)
            summary = evaluate_dataset_folder(
                tmp, mode="hybrid", api_key="fake_test_key", model="gemini-3.5-flash-lite"
            )
            self.assertEqual(summary["total_samples"], 2)
            self.assertEqual(summary["confusion_matrix"]["tp"], 1)
            self.assertTrue(os.path.exists(summary["summary_path"]))


if __name__ == "__main__":
    unittest.main()
