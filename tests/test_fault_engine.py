import unittest
import numpy as np
import pandas as pd

from fault_engine import (
    apply_fault_sequence,
    build_ground_truth_metadata,
    evaluate_custom_expression,
    preprocess_expression,
    validate_custom_expression,
)


class TestFaultEngine(unittest.TestCase):
    def setUp(self):
        self.t = np.linspace(0.0, 10.0, 1000)
        self.y = np.sin(2.0 * np.pi * 1.0 * self.t)
        self.df = pd.DataFrame({"Timestamp": self.t, "SensorValue": self.y})

    def test_preprocess_and_piecewise_where(self):
        self.assertEqual(preprocess_expression("5cos(pi)"), "5*cos(pi)")
        self.assertEqual(preprocess_expression("2x + (x)5"), "2*x + (x)*5")
        self.assertEqual(preprocess_expression("1e-5*x + np.sin(t)"), "1e-5*x + sin(t)")

        out = evaluate_custom_expression(
            "where(t <= 1.0, 2*sin(t), tan(t))", self.y[:300], self.t[:300]
        )
        self.assertAlmostEqual(out[50], 2.0 * np.sin(self.t[50]), places=6)
        self.assertAlmostEqual(out[150], np.tan(self.t[150]), places=6)

    def test_sandbox_blocks_unsafe_and_domain_errors(self):
        ok, msg = validate_custom_expression("__import__('os').system('echo hi')")
        self.assertFalse(ok)
        self.assertIn("Disallowed", msg)

        ok_attr, _ = validate_custom_expression("x.__class__")
        self.assertFalse(ok_attr)

        with self.assertRaises(FloatingPointError):
            evaluate_custom_expression("1 / (x - x)", self.y[:10], self.t[:10])

    def test_sequential_cascade_and_immutability(self):
        orig = self.df.copy()
        specs = [
            {
                "fault_id": 1,
                "type": "Bias",
                "magnitude": 2.0,
                "start_time": 2.0,
                "end_time": 4.0,
                "active": True,
            },
            {
                "fault_id": 2,
                "type": "Gain",
                "magnitude": 3.0,
                "start_time": 3.0,
                "end_time": 5.0,
                "active": True,
            },
        ]
        inj_df, active_faults, master_mask, errors = apply_fault_sequence(self.df, specs)
        self.assertEqual(errors, [])
        pd.testing.assert_frame_equal(self.df, orig)
        self.assertEqual(active_faults.shape, (2, len(self.df)))

        overlap_idx = int(np.abs(self.t - 3.5).argmin())
        self.assertAlmostEqual(
            inj_df.loc[overlap_idx, "SensorValue"], (self.y[overlap_idx] + 2.0) * 3.0, places=6
        )
        self.assertTrue(master_mask[overlap_idx])

    def test_ground_truth_metadata_schema(self):
        specs = [
            {
                "fault_id": 1,
                "type": "Bias",
                "magnitude": 2.0,
                "custom_expression": None,
                "start_time": 4.0,
                "end_time": 6.0,
                "active": True,
            }
        ]
        meta = build_ground_truth_metadata("sine_wave_data.csv", self.t, self.y, specs)
        self.assertEqual(meta["source_file"], "sine_wave_data.csv")
        self.assertTrue(meta["is_faulty"])
        self.assertEqual(meta["fault_count"], 1)
        self.assertEqual(meta["signal_stats"]["num_samples"], 1000)


if __name__ == "__main__":
    unittest.main()
