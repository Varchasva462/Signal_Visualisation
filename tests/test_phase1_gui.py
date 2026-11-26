import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
from PyQt6.QtWidgets import QApplication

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


if __name__ == "__main__":
    unittest.main()
