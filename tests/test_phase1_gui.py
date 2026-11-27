import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
from PyQt6.QtWidgets import QApplication

from evaluate_dataset import evaluate_dataset_folder
from main_window import FaultInjectorGUI


class TestPhase1GUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.win = FaultInjectorGUI()
        csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sine_wave_data.csv")
        self.assertTrue(self.win.load_csv_from_path(csv_path, auto_accept_mapping=True))

    def tearDown(self):
        self.win.close()

    def test_fault_cascade_undo_redo(self):
        b1 = self.win.fault_blocks[0]
        b1.set_parameters("Bias", 2.0, 2.0, 4.0, active=True, record_history=True)
        self.win.apply_faults()
        self.assertTrue(self.win.master_mask.any())

        b2 = self.win.add_fault_block()
        b2.set_parameters("Gain", 2.0, 3.0, 5.0, active=True, record_history=True)
        self.win.apply_faults()

        t = self.win.df["Timestamp"].to_numpy()
        idx = int(np.abs(t - 3.5).argmin())
        base_val = self.win.df.loc[idx, "SensorValue"]
        self.assertAlmostEqual(
            self.win.injected_df.loc[idx, "SensorValue"], (base_val + 2.0) * 2.0, places=5
        )

        b2.undo()
        self.assertFalse(b2.is_active)
        self.assertAlmostEqual(
            self.win.injected_df.loc[idx, "SensorValue"], base_val + 2.0, places=5
        )

    def test_blind_png_export_restores_ui(self):
        b1 = self.win.fault_blocks[0]
        b1.set_parameters("Stuck", 0.5, 4.0, 6.0, active=True, record_history=True)
        self.win.apply_faults()
        self.assertTrue(self.win.inj_curve.isVisible())
        prev_x, prev_y = self.win.base_curve.getData()

        with tempfile.TemporaryDirectory() as tmp:
            png_path = os.path.join(tmp, "sample_blind.png")
            self.win.render_blind_waveform_png(png_path, width=900)
            self.assertTrue(os.path.exists(png_path))
            self.assertGreater(os.path.getsize(png_path), 1000)

        self.assertTrue(self.win.inj_curve.isVisible())
        rest_x, rest_y = self.win.base_curve.getData()
        np.testing.assert_allclose(rest_x, prev_x)
        np.testing.assert_allclose(rest_y, prev_y)

    def test_scroll_and_no_horizontal_overflow(self):
        self.win.resize(1366, 768)
        self.win.show()
        for _ in range(4):
            self.win.add_fault_block()
        for _ in range(5):
            QApplication.processEvents()

        vp_w = self.win.scroll_area.viewport().width()
        for block in self.win.fault_blocks:
            self.assertLessEqual(block.width(), vp_w + 2)
        self.assertGreater(self.win.scroll_area.verticalScrollBar().maximum(), 0)

        # Verify Gemini AI tab fits cleanly inside viewport without horizontal overflow
        self.win.left_tabs.setCurrentIndex(1)
        for _ in range(3):
            QApplication.processEvents()
        ai_vp_w = self.win.ai_scroll.viewport().width()
        self.assertLessEqual(self.win.ai_scroll_content.width(), ai_vp_w + 2)

    def test_triage_overlays_and_blind_png_hide_restore(self):
        b1 = self.win.fault_blocks[0]
        b1.set_parameters("Bias", 2.0, 2.0, 4.0, active=True, record_history=True)
        self.win.apply_faults()
        self.win._on_ai_finished(
            "diagnose",
            {
                "provider": "Offline DSP Fallback",
                "status": "Faulty",
                "confidence": "High",
                "summary": "Bias step detected.",
                "recommended_transformation": "Derivative (dy/dx)",
                "transformation_reason": "Highlights edges.",
                "highlight_regions": [{"start_time": 2.0, "end_time": 4.0, "label": "Bias"}],
                "fault_hypotheses": [],
            },
        )
        self.assertEqual(len(self.win.triage_regions), 1)
        self.assertTrue(self.win.btn_apply_suggested_tx.isEnabled())

        with tempfile.TemporaryDirectory() as tmp:
            png_p = os.path.join(tmp, "blind.png")
            self.win.render_blind_waveform_png(png_p, width=800)
            self.assertTrue(os.path.exists(png_p))
        self.assertTrue(self.win.triage_regions[0].isVisible())

    def test_thinking_slider_and_cancel_request(self):
        self.assertEqual(self.win._get_thinking_level(), "low")
        self.win.slider_thinking.setValue(1)
        self.assertEqual(self.win._get_thinking_level(), "medium")
        self.assertIn("Medium", self.win.lbl_thinking.text())
        self.win.slider_thinking.setValue(2)
        self.assertEqual(self.win._get_thinking_level(), "high")
        self.assertIn("High", self.win.lbl_thinking.text())

        # Simulate active worker and verify Cancel immediately restores UI and ignores stale worker
        class _DummyWorker:
            def __init__(self):
                self.cancelled = False

            def cancel(self):
                self.cancelled = True

            def isRunning(self):
                return False

        dummy = _DummyWorker()
        self.win._active_worker = dummy
        self.win._set_ai_busy(True)
        self.assertTrue(self.win.btn_cancel_ai.isEnabled())

        self.win.cancel_ai_request()
        self.assertTrue(dummy.cancelled)
        self.assertFalse(self.win.btn_cancel_ai.isEnabled())
        self.assertIn("cancelled", self.win.txt_ai_console.toPlainText().lower())

        # Late finished signal from cancelled worker must be ignored
        self.win._on_ai_finished("health_check", {"message": "stale"}, worker=dummy)
        self.assertIn("cancelled", self.win.txt_ai_console.toPlainText().lower())

    def test_smart_csv_mapping_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "arb.csv")
            pd.DataFrame(
                {
                    "recorded_at": [
                        "2026-01-01T00:00:00Z",
                        "2026-01-01T00:00:01Z",
                        "2026-01-01T00:00:02Z",
                    ],
                    "voltage": [3.3, 3.2, 3.1],
                }
            ).to_csv(path, index=False)
            self.assertTrue(self.win.load_csv_from_path(path, auto_accept_mapping=True))
            self.assertEqual(len(self.win.df), 3)

    def test_fft_and_residual_transforms_and_mouse_hover(self):
        b1 = self.win.fault_blocks[0]
        b1.set_parameters("Bias", 3.0, 2.0, 4.0, active=True, record_history=True)
        self.win.apply_faults()

        # Residual transform
        idx_res = self.win.combo_math.findText("Residual (Injected - Base)")
        self.assertGreaterEqual(idx_res, 0)
        self.win.combo_math.setCurrentIndex(idx_res)
        np.testing.assert_allclose(self.win.plot_y, np.zeros(len(self.win.df)))
        t = self.win.df["Timestamp"].to_numpy()
        mid_idx = int(np.abs(t - 3.0).argmin())
        self.assertAlmostEqual(self.win.plot_inj_y[mid_idx], 3.0, places=5)

        # FFT transform + safe mouse hover (frequency length != sample length)
        idx_fft = self.win.combo_math.findText("FFT Spectrum (Hz)")
        self.assertGreaterEqual(idx_fft, 0)
        self.win.combo_math.setCurrentIndex(idx_fft)
        self.assertLess(len(self.win.plot_x), len(self.win.df))
        self.assertIsNotNone(self.win.plot_inj_y)

        self.win.resize(1200, 700)
        self.win.show()
        QApplication.processEvents()
        center_pos = self.win.graph_widget.sceneBoundingRect().center()
        self.win.mouse_moved((center_pos,))
        self.assertIn("Freq:", self.win.lbl_telemetry.text())

    def test_fault_preset_save_and_load_across_signals(self):
        # Load a 60s temperature signal and save a fault preset from 24s-36s (40%-60%)
        root_dir = os.path.dirname(os.path.dirname(__file__))
        temp_csv = os.path.join(root_dir, "temperature_sensor_data.csv")
        sine_csv = os.path.join(root_dir, "sine_wave_data.csv")
        self.assertTrue(self.win.load_csv_from_path(temp_csv, auto_accept_mapping=True))

        b1 = self.win.fault_blocks[0]
        b1.set_parameters("Bias", 2.5, 24.0, 36.0, active=True, record_history=True)
        b2 = self.win.add_fault_block()
        b2.set_parameters(
            "Custom", 1.0, 12.0, 18.0, custom_expr="x + 0.5*sin(t)", active=True, record_history=True
        )
        self.win.apply_faults()

        with tempfile.TemporaryDirectory() as tmp:
            preset_path = os.path.join(tmp, "test.faults.json")
            self.win.save_fault_preset_to_path(preset_path)
            self.assertTrue(os.path.exists(preset_path))

            # Load onto the 10s sine wave CSV: time windows must scale proportionally (24-36s -> 4-6s)
            self.assertTrue(self.win.load_csv_from_path(sine_csv, auto_accept_mapping=True))
            loaded_count = self.win.load_fault_preset_from_path(preset_path)
            self.assertEqual(loaded_count, 2)
            self.assertEqual(len(self.win.fault_blocks), 2)
            self.assertTrue(self.win.master_mask.any())

            s0 = self.win.fault_blocks[0].to_spec()
            self.assertEqual(s0["type"], "Bias")
            self.assertAlmostEqual(s0["start_time"], 4.0, places=2)
            self.assertAlmostEqual(s0["end_time"], 6.0, places=2)

            s1 = self.win.fault_blocks[1].to_spec()
            self.assertEqual(s1["type"], "Custom")
            self.assertAlmostEqual(s1["start_time"], 2.0, places=2)
            self.assertAlmostEqual(s1["end_time"], 3.0, places=2)
            self.assertEqual(s1["custom_expression"], "x + 0.5*sin(t)")

            # Saving an un-injected block (active=False) still activates when loaded on another CSV
            self.win.fault_blocks[0].set_parameters("Drift", 0.3, 1.0, 3.0, active=False)
            self.win.fault_blocks[1].set_parameters("Bias", 1.0, 5.0, 7.0, active=False)
            draft_path = os.path.join(tmp, "draft.faults.json")
            self.win.save_fault_preset_to_path(draft_path)
            self.win.clear_all_fault_blocks(replot=True)
            self.win.load_fault_preset_from_path(draft_path)
            self.assertTrue(self.win.master_mask.any())
            self.assertEqual(self.win.fault_blocks[0].input_custom.text(), "")

            # Legacy Drift preset saved on 5s ECG (mag=0.001, 2.0-3.4s) replicates visibly on 60s temp CSV
            ecg_preset = os.path.join(tmp, "legacy_ecg.faults.json")
            with open(ecg_preset, "w", encoding="utf-8") as f:
                import json as _json
                _json.dump(
                    {
                        "source_file": "ecg_heartbeat_data.csv",
                        "faults": [
                            {
                                "fault_id": 1,
                                "type": "Drift",
                                "magnitude": 0.001,
                                "custom_expression": None,
                                "start_time": 2.0,
                                "end_time": 3.4,
                                "active": True,
                            }
                        ],
                    },
                    f,
                )
            self.assertTrue(self.win.load_csv_from_path(temp_csv, auto_accept_mapping=True))
            self.win.load_fault_preset_from_path(ecg_preset)
            ecg_scaled = self.win.fault_blocks[0].to_spec()
            self.assertAlmostEqual(ecg_scaled["start_time"], 24.0, places=1)
            self.assertAlmostEqual(ecg_scaled["end_time"], 40.8, places=1)
            self.assertGreater(ecg_scaled["magnitude"], 0.004)
            delta = np.abs(self.win.injected_df["SensorValue"] - self.win.df["SensorValue"]).max()
            self.assertGreater(delta, 1.0)

    def test_batch_dataset_export_and_evaluate(self):
        b1 = self.win.fault_blocks[0]
        b1.set_parameters("Bias", 1.5, 1.0, 2.0, active=True, record_history=True)
        self.win.apply_faults()

        with tempfile.TemporaryDirectory() as tmp:
            summary = self.win.run_batch_dataset_export(
                {
                    "output_dir": tmp,
                    "num_samples": 4,
                    "healthy_fraction": 0.25,
                    "max_faults": 2,
                    "fault_types": ["Bias", "Stuck"],
                },
                seed=7,
            )
            self.assertEqual(summary["num_samples"], 4)
            self.assertEqual(summary["healthy_count"], 1)
            self.assertEqual(summary["faulty_count"], 3)
            # Live UI block preserved
            self.assertEqual(len(self.win.fault_blocks), 1)
            self.assertAlmostEqual(self.win.fault_blocks[0].to_spec()["magnitude"], 1.5, places=4)

            eval_out = evaluate_dataset_folder(tmp, mode="dsp")
            self.assertEqual(eval_out["total_samples"], 4)
            self.assertTrue(os.path.exists(eval_out["summary_path"]))

    def test_export_diagnosis_report(self):
        b1 = self.win.fault_blocks[0]
        b1.set_parameters("Drift", 0.8, 2.0, 5.0, active=True, record_history=True)
        self.win.apply_faults()
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.win.export_diagnosis_report_to_dir(tmp)
            self.assertTrue(os.path.exists(paths["report_md"]))
            self.assertTrue(os.path.exists(paths["annotated_png"]))
            self.assertGreater(os.path.getsize(paths["annotated_png"]), 1000)
            with open(paths["report_md"], "r", encoding="utf-8") as f:
                md_text = f.read()
            self.assertIn("Signal Fault Diagnosis Report", md_text)
            self.assertIn("Drift", md_text)


if __name__ == "__main__":
    unittest.main()
