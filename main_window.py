from datetime import datetime, timezone
import json
import os
import random
import tempfile
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pyqtgraph as pg
import pyqtgraph.exporters
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ai_client import (
    DEFAULT_GEMINI_MODELS,
    THINKING_LEVELS,
    GeminiWorker,
    clear_gemini_api_key_from_env,
    get_gemini_key_status,
    load_gemini_api_key,
    save_gemini_api_key_to_env,
)
from csv_mapper import build_standardized_dataframe, inspect_csv
from fault_engine import apply_fault_sequence, build_ground_truth_metadata
from signal_metrics import _ensure_uniform_grid, offline_diagnosis
from styles import APP_STYLESHEET, apply_light_palette
from widgets import (
    BatchDatasetDialog,
    CSVColumnMapperDialog,
    FaultBlock,
    NoScrollComboBox,
    SmartConsoleTextEdit,
)


class FaultInjectorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Data & Multi-Fault Toolkit")
        self.resize(1420, 860)
        apply_light_palette(self)
        self.setStyleSheet(APP_STYLESHEET)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(12, 12, 12, 12)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        self.left_panel = QWidget()
        self.left_panel.setMinimumWidth(385)
        self.left_panel.setMaximumWidth(560)
        left_root = QVBoxLayout(self.left_panel)
        left_root.setContentsMargins(0, 0, 0, 0)
        left_root.setSpacing(6)

        self.left_tabs = QTabWidget()
        left_root.addWidget(self.left_tabs)

        self._build_faults_tab()
        self._build_gemini_tab()

        # RIGHT PANEL
        self.graph_widget = pg.PlotWidget()
        self.graph_widget.setBackground("#ffffff")
        self.graph_widget.setMenuEnabled(False)
        self.graph_widget.setTitle(
            '<span style="color: #0f172a; font-family: \'Segoe UI\', sans-serif; '
            'font-weight: 800; font-size: 16pt; letter-spacing: 0.5px;">'
            "SIGNAL VISUALIZATION</span>"
        )
        self.graph_widget.addLegend(offset=(10, 10))
        self.graph_widget.getPlotItem().legend.setPen(pg.mkPen("#e2e8f0"))
        self.graph_widget.getPlotItem().legend.setBrush(pg.mkBrush("#f8fafc"))

        self.grid_x, self.grid_y, self.invert_x, self.invert_y, self.zoom_mode = (
            True,
            True,
            False,
            False,
            False,
        )
        self.graph_widget.showGrid(x=self.grid_x, y=self.grid_y, alpha=0.15)
        self.graph_widget.setLabel(
            "left",
            '<span style="color: #475569; font-family: \'Segoe UI\'; '
            'font-weight: bold; font-size: 12px;">Sensor Value</span>',
        )
        self.graph_widget.setLabel(
            "bottom",
            '<span style="color: #475569; font-family: \'Segoe UI\'; '
            'font-weight: bold; font-size: 12px;">Time / Transformed X</span>',
        )

        self.base_curve = self.graph_widget.plot(
            [], [], pen=pg.mkPen("#2563eb", width=2.5), name="Base Data"
        )
        self.inj_curve = self.graph_widget.plot(
            [],
            [],
            pen=pg.mkPen("#dc2626", width=2.5, style=Qt.PenStyle.DashLine),
            name="Injected Data",
        )
        self.inj_curve.setVisible(False)

        self.vLine = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen("#94a3b8", width=1, style=Qt.PenStyle.DashLine),
        )
        self.hLine = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen("#94a3b8", width=1, style=Qt.PenStyle.DashLine),
        )
        self.graph_widget.addItem(self.vLine, ignoreBounds=True)
        self.graph_widget.addItem(self.hLine, ignoreBounds=True)
        self.vLine.setVisible(False)
        self.hLine.setVisible(False)
        self.proxy = pg.SignalProxy(
            self.graph_widget.scene().sigMouseMoved, rateLimit=60, slot=self.mouse_moved
        )

        splitter.addWidget(self.left_panel)
        splitter.addWidget(self.graph_widget)
        splitter.setSizes([420, 1000])

        self.df: Optional[pd.DataFrame] = None
        self.injected_df: Optional[pd.DataFrame] = None
        self.current_filename = "None"
        self.current_file_dir = os.getcwd()
        self.plot_x = None
        self.plot_y = None
        self.plot_inj_x = None
        self.plot_inj_y = None

        self.fault_blocks: List[FaultBlock] = []
        self.active_faults = None
        self.master_mask = None
        self.expanded_mask = None
        self.triage_regions: List[pg.LinearRegionItem] = []

        self._active_worker: Optional[GeminiWorker] = None
        self._retired_workers: List[GeminiWorker] = []
        self._temp_blind_png: Optional[str] = None
        self._last_recommended_tx: Optional[str] = None
        self._last_diagnosis: Optional[Dict[str, Any]] = None

        self.set_controls_enabled(False)

    def _build_faults_tab(self):
        tab = QWidget()
        tab.setObjectName("scrollContainer")
        tools_layout = QVBoxLayout(tab)
        tools_layout.setContentsMargins(6, 6, 6, 6)
        tools_layout.setSpacing(6)

        self.lbl_telemetry_title = QLabel("Dashboard & Telemetry")
        self.lbl_telemetry_title.setStyleSheet(
            "margin-top: 0px; font-weight: bold; color: #475569;"
        )

        self.lbl_telemetry = QLabel(
            "Source: None\nStatus: Original Signal\n------------------\nTime:  --\nValue: --"
        )
        self.lbl_telemetry.setStyleSheet(
            "font-family: 'Consolas', monospace; font-size: 12px; font-weight: bold; "
            "color: #38bdf8; background-color: #0f172a; border: 2px solid #1e293b; "
            "border-radius: 8px; padding: 8px 10px; margin-top: 0px; line-height: 1.35;"
        )

        line1 = QFrame()
        line1.setFrameShape(QFrame.Shape.HLine)
        line1.setStyleSheet("color: #e2e8f0; margin-top: 2px; margin-bottom: 2px;")

        self.btn_load = QPushButton("Load CSV Data")
        self.btn_load.setStyleSheet("background-color: #2563eb; font-size: 13px;")
        self.btn_load.clicked.connect(self.load_csv)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setMinimumHeight(180)
        self.scroll_content = QWidget()
        self.scroll_content.setObjectName("scrollContainer")
        self.scroll_content.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.faults_layout = QVBoxLayout(self.scroll_content)
        self.faults_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.faults_layout.setContentsMargins(0, 0, 6, 0)
        self.faults_layout.setSpacing(6)
        self.scroll_area.setWidget(self.scroll_content)

        action_layout = QHBoxLayout()
        action_layout.setSpacing(6)
        self.btn_add_fault = QPushButton("+ Add Fault")
        self.btn_add_fault.setMinimumWidth(0)
        self.btn_add_fault.setStyleSheet("background-color: #2563eb;")
        self.btn_add_fault.clicked.connect(self.add_fault_block)

        self.btn_export = QPushButton("Export CSV")
        self.btn_export.setMinimumWidth(0)
        self.btn_export.setStyleSheet("background-color: #16a34a;")
        self.btn_export.clicked.connect(self.export_csv)

        self.btn_export_blind = QPushButton("Blind PNG")
        self.btn_export_blind.setMinimumWidth(0)
        self.btn_export_blind.setStyleSheet("background-color: #0d9488;")
        self.btn_export_blind.clicked.connect(self.export_blind_test_sample)

        action_layout.addWidget(self.btn_add_fault, stretch=1)
        action_layout.addWidget(self.btn_export, stretch=1)
        action_layout.addWidget(self.btn_export_blind, stretch=1)

        preset_layout = QHBoxLayout()
        preset_layout.setSpacing(6)
        self.btn_save_preset = QPushButton("Save Fault Preset")
        self.btn_save_preset.setMinimumWidth(0)
        self.btn_save_preset.setToolTip("Save current fault settings to a reusable .faults.json preset file")
        self.btn_save_preset.setStyleSheet("background-color: #475569; font-size: 11px; padding: 5px;")
        self.btn_save_preset.clicked.connect(self.save_fault_preset)

        self.btn_load_preset = QPushButton("Load Fault Preset")
        self.btn_load_preset.setMinimumWidth(0)
        self.btn_load_preset.setToolTip("Apply a saved .faults.json preset onto the current signal")
        self.btn_load_preset.setStyleSheet("background-color: #475569; font-size: 11px; padding: 5px;")
        self.btn_load_preset.clicked.connect(self.load_fault_preset)

        preset_layout.addWidget(self.btn_save_preset, stretch=1)
        preset_layout.addWidget(self.btn_load_preset, stretch=1)

        self.math_pad = QWidget()
        math_layout = QGridLayout(self.math_pad)
        math_layout.setContentsMargins(0, 0, 0, 0)
        math_layout.setSpacing(4)
        math_buttons = [
            ("sin", "sin()"), ("cos", "cos()"), ("tan", "tan()"), ("sec", "sec()"), ("cosec", "cosec()"),
            ("cot", "cot()"), ("arcsin", "arcsin()"), ("arccos", "arccos()"), ("arctan", "arctan()"), ("sqrt", "sqrt()"),
            ("ln", "ln()"), ("log", "log()"), ("exp", "exp()"), ("x²", "**2"), ("x^y", "**"),
            ("π", "pi"), ("e", "e"), ("x", "x"), ("t", "t"), ("⌫", "backspace"),
        ]
        row, col = 0, 0
        for label, insert_text in math_buttons:
            btn = QPushButton(label)
            btn.setMinimumWidth(0)
            btn.setStyleSheet(
                "background-color: #e2e8f0; color: #0f172a; padding: 4px; "
                "font-size: 11px; margin: 0px; border-radius: 4px;"
            )
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            if insert_text == "backspace":
                btn.clicked.connect(self.handle_backspace)
            else:
                btn.clicked.connect(lambda checked, text=insert_text: self.insert_math(text))
            math_layout.addWidget(btn, row, col)
            col += 1
            if col > 4:
                col = 0
                row += 1

        options_layout = QHBoxLayout()
        options_layout.setSpacing(6)
        self.combo_plot_options = NoScrollComboBox()
        self.combo_plot_options.setMinimumWidth(0)
        self.combo_plot_options.addItems(
            [
                "-- Plot Actions --",
                "Toggle X Grid",
                "Toggle Y Grid",
                "Invert X Axis",
                "Invert Y Axis",
                "Reset View",
                "Toggle Box Zoom",
            ]
        )
        self.combo_plot_options.activated.connect(self.handle_plot_options)

        self.combo_math = NoScrollComboBox()
        self.combo_math.setMinimumWidth(0)
        self.combo_math.addItems(
            [
                "Original Signal",
                "Residual (Injected - Base)",
                "FFT Spectrum (Hz)",
                "Log(|Y|)",
                "Log(|X|)",
                "Derivative (dy/dx)",
            ]
        )
        self.combo_math.currentIndexChanged.connect(self.plot_data)

        opt_left = QVBoxLayout()
        opt_left.setSpacing(2)
        opt_left.addWidget(QLabel("Plot Options:"))
        opt_left.addWidget(self.combo_plot_options)
        opt_right = QVBoxLayout()
        opt_right.setSpacing(2)
        opt_right.addWidget(QLabel("Transformation:"))
        opt_right.addWidget(self.combo_math)
        options_layout.addLayout(opt_left, stretch=1)
        options_layout.addLayout(opt_right, stretch=1)

        tools_layout.addWidget(self.lbl_telemetry_title)
        tools_layout.addWidget(self.lbl_telemetry)
        tools_layout.addWidget(line1)
        tools_layout.addWidget(self.btn_load)
        tools_layout.addWidget(self.scroll_area, stretch=1)
        tools_layout.addLayout(action_layout)
        tools_layout.addLayout(preset_layout)
        tools_layout.addWidget(QLabel("Global Math Pad (Custom Faults):"))
        tools_layout.addWidget(self.math_pad)
        tools_layout.addLayout(options_layout)

        self.left_tabs.addTab(tab, "Faults && Data")

    def _make_card(self, title: str):
        card = QFrame()
        card.setObjectName("aiSectionCard")
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        lyt = QVBoxLayout(card)
        lyt.setContentsMargins(10, 8, 10, 10)
        lyt.setSpacing(6)
        lbl = QLabel(title)
        lbl.setObjectName("sectionHeader")
        lyt.addWidget(lbl)
        return card, lyt

    def _build_gemini_tab(self):
        tab = QWidget()
        tab.setObjectName("scrollContainer")
        self.ai_scroll = QScrollArea()
        self.ai_scroll.setWidgetResizable(True)
        self.ai_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.ai_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self.ai_scroll_content = QWidget()
        self.ai_scroll_content.setObjectName("scrollContainer")
        self.ai_scroll_content.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        lyt = QVBoxLayout(self.ai_scroll_content)
        lyt.setContentsMargins(6, 6, 8, 8)
        lyt.setSpacing(8)
        lyt.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Card 1: Gemini API Setup (Environment Variable Managed)
        c_api, api_lyt = self._make_card("1. Google Gemini API Setup")
        model_row = QHBoxLayout()
        model_row.setSpacing(6)
        self.combo_gemini_model = NoScrollComboBox()
        self.combo_gemini_model.setEditable(True)
        self.combo_gemini_model.addItems(DEFAULT_GEMINI_MODELS)
        self.combo_gemini_model.setMinimumWidth(0)

        self.btn_test_gemini = QPushButton("Test Connection")
        self.btn_test_gemini.setStyleSheet("background-color: #0284c7; padding: 6px 10px;")
        self.btn_test_gemini.clicked.connect(self.check_gemini_api)
        model_row.addWidget(self.combo_gemini_model, stretch=1)
        model_row.addWidget(self.btn_test_gemini)
        api_lyt.addLayout(model_row)

        self.lbl_key_status = QLabel("Key Status: Checking...")
        self.lbl_key_status.setStyleSheet(
            "text-transform: none; font-size: 11px; font-weight: 700; margin-top: 0px;"
        )
        api_lyt.addWidget(self.lbl_key_status)

        key_row = QHBoxLayout()
        key_row.setSpacing(6)
        self.input_api_key = QLineEdit()
        self.input_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.input_api_key.setMinimumWidth(0)
        self.input_api_key.setPlaceholderText("Paste Gemini API key and click Save to Env")

        self.btn_save_env = QPushButton("Save to Env")
        self.btn_save_env.setStyleSheet("background-color: #16a34a; padding: 6px 10px;")
        self.btn_save_env.clicked.connect(self.save_api_key_to_env)

        self.btn_clear_env = QPushButton("Clear Key")
        self.btn_clear_env.setStyleSheet("background-color: #475569; padding: 6px 10px;")
        self.btn_clear_env.clicked.connect(self.clear_api_key_from_env)

        key_row.addWidget(self.input_api_key, stretch=1)
        key_row.addWidget(self.btn_save_env)
        key_row.addWidget(self.btn_clear_env)
        api_lyt.addLayout(key_row)

        self.chk_attach_png = QCheckBox("Attach Blind PNG (Multimodal Vision + DSP)")
        self.chk_attach_png.setChecked(True)
        api_lyt.addWidget(self.chk_attach_png)

        think_row = QHBoxLayout()
        think_row.setSpacing(8)
        self.lbl_thinking = QLabel("Thinking: Low (Fast)")
        self.lbl_thinking.setStyleSheet(
            "text-transform: none; font-size: 11px; font-weight: 700; color: #334155; margin-top: 0px;"
        )
        self.slider_thinking = QSlider(Qt.Orientation.Horizontal)
        self.slider_thinking.setRange(0, 2)
        self.slider_thinking.setValue(0)
        self.slider_thinking.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider_thinking.setTickInterval(1)
        self.slider_thinking.setToolTip(
            "Low (Fast) for simple faults; Medium/High for multi-fault or complex math."
        )
        self.slider_thinking.valueChanged.connect(self._on_thinking_changed)
        think_row.addWidget(self.lbl_thinking)
        think_row.addWidget(self.slider_thinking, stretch=1)
        api_lyt.addLayout(think_row)
        lyt.addWidget(c_api)

        # Card 2: Plain-English Fault Builder
        c_build, build_lyt = self._make_card("2. Plain-English Fault Builder (Gemini)")
        self.input_fault_prompt = QLineEdit()
        self.input_fault_prompt.setMinimumWidth(0)
        self.input_fault_prompt.setPlaceholderText(
            "e.g. 2sin(t) from 0 to 1s and tan(t) from there to 6s"
        )
        build_lyt.addWidget(self.input_fault_prompt)

        b_row = QHBoxLayout()
        b_row.setSpacing(6)
        self.btn_build_faults = QPushButton("Build Faults")
        self.btn_build_faults.setStyleSheet("background-color: #7c3aed;")
        self.btn_build_faults.clicked.connect(self.build_faults_with_gemini)

        self.chk_replace_faults = QCheckBox("Replace existing")
        self.chk_replace_faults.setChecked(True)
        b_row.addWidget(self.btn_build_faults, stretch=1)
        b_row.addWidget(self.chk_replace_faults)
        build_lyt.addLayout(b_row)
        lyt.addWidget(c_build)

        # Card 3: Signal Diagnosis & Plot Highlights
        c_diag, diag_lyt = self._make_card("3. Signal Diagnosis & Plot Highlights")
        self.input_diag_question = QLineEdit()
        self.input_diag_question.setMinimumWidth(0)
        self.input_diag_question.setPlaceholderText("Optional question about this signal...")
        diag_lyt.addWidget(self.input_diag_question)

        d_row = QHBoxLayout()
        d_row.setSpacing(6)
        self.btn_diagnose = QPushButton("Diagnose && Highlight")
        self.btn_diagnose.setMinimumWidth(0)
        self.btn_diagnose.setStyleSheet("background-color: #ea580c;")
        self.btn_diagnose.clicked.connect(self.diagnose_current_signal)

        self.btn_clear_highlights = QPushButton("Clear Overlays")
        self.btn_clear_highlights.setMinimumWidth(0)
        self.btn_clear_highlights.setStyleSheet("background-color: #475569;")
        self.btn_clear_highlights.clicked.connect(self.clear_triage_highlights)
        d_row.addWidget(self.btn_diagnose, stretch=2)
        d_row.addWidget(self.btn_clear_highlights, stretch=1)
        diag_lyt.addLayout(d_row)

        tx_cancel_row = QHBoxLayout()
        tx_cancel_row.setSpacing(6)
        self.btn_apply_suggested_tx = QPushButton("Apply Suggested Transformation")
        self.btn_apply_suggested_tx.setMinimumWidth(0)
        self.btn_apply_suggested_tx.setStyleSheet("background-color: #2563eb;")
        self.btn_apply_suggested_tx.setEnabled(False)
        self.btn_apply_suggested_tx.clicked.connect(self.apply_suggested_transformation)

        self.btn_cancel_ai = QPushButton("Cancel Request")
        self.btn_cancel_ai.setMinimumWidth(0)
        self.btn_cancel_ai.setStyleSheet("background-color: #dc2626;")
        self.btn_cancel_ai.setEnabled(False)
        self.btn_cancel_ai.clicked.connect(self.cancel_ai_request)

        tx_cancel_row.addWidget(self.btn_apply_suggested_tx, stretch=2)
        tx_cancel_row.addWidget(self.btn_cancel_ai, stretch=1)
        diag_lyt.addLayout(tx_cancel_row)

        self.txt_ai_console = SmartConsoleTextEdit()
        self.txt_ai_console.setObjectName("aiConsole")
        self.txt_ai_console.setReadOnly(True)
        self.txt_ai_console.setFixedHeight(195)
        self.txt_ai_console.setPlainText(
            "Gemini AI tab ready.\n"
            "1) Paste your Gemini API key and click 'Save to Env' (stored hidden in GEMINI_API_KEY / .env).\n"
            "2) Load a CSV, then build faults or diagnose signals."
        )
        diag_lyt.addWidget(self.txt_ai_console)
        lyt.addWidget(c_diag)

        # Card 4: Dataset, Evaluation & Reports
        c_eval, eval_lyt = self._make_card("4. Dataset, Evaluation & Reports")
        ds_row = QHBoxLayout()
        ds_row.setSpacing(6)
        self.btn_batch_dataset = QPushButton("Batch Dataset")
        self.btn_batch_dataset.setMinimumWidth(0)
        self.btn_batch_dataset.setStyleSheet("background-color: #0f172a;")
        self.btn_batch_dataset.clicked.connect(self.open_batch_dataset_export)

        self.btn_export_report = QPushButton("Export Report")
        self.btn_export_report.setMinimumWidth(0)
        self.btn_export_report.setStyleSheet("background-color: #0d9488;")
        self.btn_export_report.clicked.connect(self.export_diagnosis_report)

        ds_row.addWidget(self.btn_batch_dataset, stretch=1)
        ds_row.addWidget(self.btn_export_report, stretch=1)
        eval_lyt.addLayout(ds_row)

        ev_row = QHBoxLayout()
        ev_row.setSpacing(6)
        self.combo_eval_mode = NoScrollComboBox()
        self.combo_eval_mode.setMinimumWidth(0)
        self.combo_eval_mode.addItems(
            [
                "Hybrid (DSP + PNG)",
                "DSP Only (Offline)",
                "Vision Only (PNG)",
                "Compare All 3 Modes",
            ]
        )
        self.btn_evaluate_dataset = QPushButton("Evaluate Dataset")
        self.btn_evaluate_dataset.setMinimumWidth(0)
        self.btn_evaluate_dataset.setStyleSheet("background-color: #4f46e5;")
        self.btn_evaluate_dataset.clicked.connect(self.evaluate_dataset_directory)
        ev_row.addWidget(self.combo_eval_mode, stretch=1)
        ev_row.addWidget(self.btn_evaluate_dataset, stretch=1)
        eval_lyt.addLayout(ev_row)
        lyt.addWidget(c_eval)

        self.ai_scroll.setWidget(self.ai_scroll_content)
        outer = QVBoxLayout(tab)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.ai_scroll)
        self.left_tabs.addTab(tab, "Gemini AI")
        self._refresh_key_status()

    def _refresh_key_status(self):
        status = get_gemini_key_status()
        if status["configured"]:
            self.lbl_key_status.setText(
                f"Key Status: Loaded from {status['source']} ({status['masked']})"
            )
            self.lbl_key_status.setStyleSheet(
                "text-transform: none; font-size: 11px; font-weight: 700; color: #15803d; margin-top: 0px;"
            )
            self.input_api_key.setPlaceholderText("Saved securely in env (paste only to replace)")
        else:
            self.lbl_key_status.setText("Key Status: Not configured (paste key & click Save to Env)")
            self.lbl_key_status.setStyleSheet(
                "text-transform: none; font-size: 11px; font-weight: 700; color: #b45309; margin-top: 0px;"
            )
            self.input_api_key.setPlaceholderText("Paste Gemini API key and click Save to Env")

    def save_api_key_to_env(self):
        raw_key = self.input_api_key.text().strip()
        if not raw_key:
            QMessageBox.warning(
                self, "No Key Entered", "Paste your Gemini API key into the box first, then click Save to Env."
            )
            return
        res = save_gemini_api_key_to_env(raw_key)
        self.input_api_key.clear()
        self._refresh_key_status()
        os_msg = " + Windows User Env" if res["os_persisted"] else ""
        self.txt_ai_console.setPlainText(
            f"Saved GEMINI_API_KEY ({res['masked']}) to process env + .env{os_msg}.\n"
            "The raw key is now cleared from the UI input box and hidden from Git."
        )

    def clear_api_key_from_env(self):
        clear_gemini_api_key_from_env()
        self.input_api_key.clear()
        self._refresh_key_status()
        self.txt_ai_console.setPlainText("Cleared GEMINI_API_KEY from environment and .env.")

    def insert_math(self, text):
        widget = QApplication.focusWidget()
        if isinstance(widget, QLineEdit) and any(
            widget is block.input_custom for block in self.fault_blocks
        ):
            widget.insert(text)
            if text.endswith("()"):
                widget.setCursorPosition(widget.cursorPosition() - 1)

    def handle_backspace(self):
        widget = QApplication.focusWidget()
        if isinstance(widget, QLineEdit) and any(
            widget is block.input_custom for block in self.fault_blocks
        ):
            widget.backspace()

    def set_controls_enabled(self, state: bool):
        for btn in (
            self.btn_add_fault,
            self.btn_export,
            self.btn_export_blind,
            self.btn_save_preset,
            self.btn_load_preset,
            self.combo_plot_options,
            self.combo_math,
            self.btn_build_faults,
            self.btn_diagnose,
            self.btn_clear_highlights,
            self.btn_batch_dataset,
            self.btn_export_report,
        ):
            btn.setEnabled(state)

    def _on_thinking_changed(self, value: int):
        labels = ("Low (Fast)", "Medium (Balanced)", "High (Complex)")
        idx = max(0, min(2, int(value)))
        self.lbl_thinking.setText(f"Thinking: {labels[idx]}")

    def _get_thinking_level(self) -> str:
        idx = max(0, min(len(THINKING_LEVELS) - 1, int(self.slider_thinking.value())))
        return THINKING_LEVELS[idx]

    def _set_ai_busy(self, busy: bool):
        has_data = self.df is not None
        self.btn_test_gemini.setEnabled(not busy)
        self.btn_build_faults.setEnabled(has_data and not busy)
        self.btn_diagnose.setEnabled(has_data and not busy)
        self.btn_batch_dataset.setEnabled(has_data and not busy)
        self.btn_export_report.setEnabled(has_data and not busy)
        self.btn_evaluate_dataset.setEnabled(not busy)
        self.btn_cancel_ai.setEnabled(busy)

    def handle_plot_options(self, index):
        if index == 0:
            return
        action = self.combo_plot_options.itemText(index)
        if action == "Toggle X Grid":
            self.grid_x = not self.grid_x
            self.graph_widget.showGrid(x=self.grid_x, y=self.grid_y, alpha=0.15)
        elif action == "Toggle Y Grid":
            self.grid_y = not self.grid_y
            self.graph_widget.showGrid(x=self.grid_x, y=self.grid_y, alpha=0.15)
        elif action == "Invert X Axis":
            self.invert_x = not self.invert_x
            self.graph_widget.getPlotItem().invertX(self.invert_x)
        elif action == "Invert Y Axis":
            self.invert_y = not self.invert_y
            self.graph_widget.getPlotItem().invertY(self.invert_y)
        elif action == "Reset View":
            self.graph_widget.autoRange()
        elif action == "Toggle Box Zoom":
            self.zoom_mode = not self.zoom_mode
            mode = pg.ViewBox.RectMode if self.zoom_mode else pg.ViewBox.PanMode
            self.graph_widget.getViewBox().setMouseMode(mode)
        self.combo_plot_options.setCurrentIndex(0)

    def clear_all_fault_blocks(self, replot: bool = True):
        for block in self.fault_blocks.copy():
            self.faults_layout.removeWidget(block)
            block.deleteLater()
            self.fault_blocks.remove(block)
        if replot:
            self.apply_faults()

    def load_csv_from_path(self, file_path: str, auto_accept_mapping: bool = False) -> bool:
        """Inspect and load a CSV file, invoking Smart CSV Mapper for non-standard headers."""
        try:
            inspection = inspect_csv(file_path)
            time_col = inspection["suggested_time"]
            val_col = inspection["suggested_value"]
            if not val_col:
                raise ValueError("No numeric sensor column could be detected in this CSV.")

            if inspection["needs_mapping"] and not auto_accept_mapping:
                dlg = CSVColumnMapperDialog(inspection, parent=self)
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    return False
                time_col, val_col = dlg.get_mapping()

            clean_df, _ = build_standardized_dataframe(inspection["raw_df"], time_col, val_col)
        except Exception as exc:
            QMessageBox.critical(self, "CSV Load Error", f"Failed to load CSV:\n{exc}")
            return False

        self.current_filename = os.path.basename(file_path)
        self.current_file_dir = os.path.dirname(os.path.abspath(file_path))
        self.df = clean_df

        self.clear_all_fault_blocks(replot=False)
        self.clear_triage_highlights()

        self.injected_df = self.df.copy()
        self.active_faults = None
        self.master_mask = np.zeros(len(self.df), dtype=bool)
        self.expanded_mask = np.zeros(len(self.df), dtype=bool)

        self.set_controls_enabled(True)
        self.add_fault_block()
        self.combo_math.setCurrentIndex(0)
        self.plot_data()
        self.update_telemetry_ui("Original Signal", "--", "--")
        return True

    def load_csv(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open CSV File", "", "CSV Files (*.csv)"
        )
        if file_path:
            self.load_csv_from_path(file_path)

    def add_fault_block(self) -> Optional[FaultBlock]:
        if self.df is None:
            return None
        min_t = float(self.df["Timestamp"].min())
        max_t = float(self.df["Timestamp"].max())
        step = max((max_t - min_t) / 100.0, 1e-4)

        block = FaultBlock(
            len(self.fault_blocks) + 1,
            min_t,
            max_t,
            step,
            self.remove_fault_block,
            self.apply_faults,
        )
        self.faults_layout.addWidget(block)
        self.fault_blocks.append(block)
        return block

    def renumber_faults(self):
        for i, block in enumerate(self.fault_blocks):
            block.id = i + 1
            block.lbl_title.setText(f"FAULT {block.id}")

    def remove_fault_block(self, block):
        self.faults_layout.removeWidget(block)
        block.deleteLater()
        self.fault_blocks.remove(block)
        self.renumber_faults()
        self.apply_faults()

    def _transform_xy(
        self,
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        math_op: str,
        base_y_arr: Optional[np.ndarray] = None,
    ):
        px = x_arr.copy()
        py = y_arr.copy()
        if math_op == "Residual (Injected - Base)":
            if base_y_arr is not None and len(base_y_arr) == len(py):
                py = py - base_y_arr
            else:
                py = np.zeros_like(py, dtype=float)
        elif math_op == "FFT Spectrum (Hz)":
            ux, uy = _ensure_uniform_grid(px, py)
            if len(ux) >= 4 and ux[-1] > ux[0]:
                dt = float(np.median(np.diff(ux)))
                if dt > 0:
                    centered = uy - float(np.mean(uy))
                    freqs = np.fft.rfftfreq(len(centered), d=dt)
                    amps = (2.0 / len(centered)) * np.abs(np.fft.rfft(centered))
                    if len(amps) > 0:
                        amps[0] *= 0.5
                    return freqs, amps
        elif math_op == "Log(|Y|)":
            py = np.log10(np.abs(py) + 1e-9)
        elif math_op == "Log(|X|)":
            px = np.log10(np.abs(px) + 1e-9)
        elif math_op == "Derivative (dy/dx)":
            py = np.gradient(py, px)
        return px, py

    def plot_data(self):
        if self.df is None:
            return
        math_op = self.combo_math.currentText()
        if math_op == "FFT Spectrum (Hz)":
            self.graph_widget.setLabel("bottom", "Frequency (Hz)")
            self.graph_widget.setLabel("left", "Amplitude")
        elif math_op == "Residual (Injected - Base)":
            self.graph_widget.setLabel("bottom", "Time")
            self.graph_widget.setLabel("left", "Residual (Injected - Base)")
        elif math_op == "Derivative (dy/dx)":
            self.graph_widget.setLabel("bottom", "Time")
            self.graph_widget.setLabel("left", "dy / dx")
        else:
            self.graph_widget.setLabel("bottom", "Time / Transformed X")
            self.graph_widget.setLabel("left", "Sensor Value")

        base_x = self.df["Timestamp"].to_numpy(dtype=float)
        base_y = self.df["SensorValue"].to_numpy(dtype=float)
        self.plot_x, self.plot_y = self._transform_xy(
            base_x, base_y, math_op, base_y_arr=base_y
        )
        self.base_curve.setData(self.plot_x, self.plot_y)

        if self.master_mask is not None and self.master_mask.any():
            self.plot_inj_x, self.plot_inj_y = self._transform_xy(
                self.injected_df["Timestamp"].to_numpy(dtype=float),
                self.injected_df["SensorValue"].to_numpy(dtype=float),
                math_op,
                base_y_arr=base_y,
            )

            if math_op == "FFT Spectrum (Hz)":
                self.expanded_mask = None
                self.inj_curve.setData(self.plot_inj_x, self.plot_inj_y)
                self.inj_curve.setVisible(True)
            else:
                self.expanded_mask = self.master_mask.copy()
                if len(self.expanded_mask) > 1:
                    self.expanded_mask[:-1] |= self.master_mask[1:]
                    self.expanded_mask[1:] |= self.master_mask[:-1]

                visual_inj_y = np.where(self.expanded_mask, self.plot_inj_y, np.nan)
                self.inj_curve.setData(self.plot_inj_x, visual_inj_y)
                self.inj_curve.setVisible(True)
        else:
            self.plot_inj_x = None
            self.plot_inj_y = None
            self.expanded_mask = np.zeros(len(self.df), dtype=bool)
            self.inj_curve.setData([], [])
            self.inj_curve.setVisible(False)

    def apply_faults(self):
        if self.df is None:
            return
        for block in self.fault_blocks:
            st, en = block.spin_start.value(), block.spin_end.value()
            if st > en:
                block.spin_start.setValue(en)
                block.spin_end.setValue(st)

        specs = [block.to_spec() for block in self.fault_blocks]
        injected_df, active_faults, master_mask, errors = apply_fault_sequence(self.df, specs)

        for err in errors:
            title = (
                "Mathematical Domain Error"
                if err["kind"] == "domain"
                else "Invalid Custom Function"
            )
            QMessageBox.critical(
                self,
                title,
                f"Fault {err['fault_id']} failed:\n{err['message']}\n\nExpression: {err['expr']}",
            )

        self.injected_df = injected_df
        self.active_faults = active_faults
        self.master_mask = master_mask
        self.plot_data()

    def export_csv(self):
        if self.master_mask is not None and self.master_mask.any():
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Save Injected Data", "injected_data.csv", "CSV Files (*.csv)"
            )
            if file_path:
                self.injected_df.to_csv(file_path, index=False)

    def render_blind_waveform_png(self, output_path: str, width: int = 1000):
        """Render the full signal in solid blue without fault dashes, overlays, crosshairs, or legend."""
        if self.df is None:
            raise ValueError("No signal loaded.")

        math_op = self.combo_math.currentText()
        target_df = (
            self.injected_df
            if (self.master_mask is not None and self.master_mask.any())
            else self.df
        )
        blind_x, blind_y = self._transform_xy(
            target_df["Timestamp"].to_numpy(dtype=float),
            target_df["SensorValue"].to_numpy(dtype=float),
            math_op,
            base_y_arr=self.df["SensorValue"].to_numpy(dtype=float),
        )

        plot_item = self.graph_widget.getPlotItem()
        legend = plot_item.legend
        prev_inj_visible = self.inj_curve.isVisible()
        prev_legend_visible = legend.isVisible() if legend is not None else False
        prev_base_x, prev_base_y = self.base_curve.getData()
        prev_region_vis = [r.isVisible() for r in self.triage_regions]

        try:
            self.inj_curve.setVisible(False)
            self.vLine.setVisible(False)
            self.hLine.setVisible(False)
            if legend is not None:
                legend.setVisible(False)
            for region in self.triage_regions:
                region.setVisible(False)

            self.base_curve.setData(blind_x, blind_y)
            QApplication.processEvents()

            exporter = pg.exporters.ImageExporter(plot_item)
            exporter.parameters()["width"] = width
            exporter.export(output_path)
        finally:
            if prev_base_x is not None and prev_base_y is not None:
                self.base_curve.setData(prev_base_x, prev_base_y)
            self.inj_curve.setVisible(prev_inj_visible)
            if legend is not None:
                legend.setVisible(prev_legend_visible)
            for region, was_vis in zip(self.triage_regions, prev_region_vis):
                region.setVisible(was_vis)

    def export_blind_test_sample(self):
        if self.df is None:
            return
        base_name = os.path.splitext(self.current_filename)[0] or "signal"
        default_png = os.path.join(self.current_file_dir, f"{base_name}_blind.png")
        png_path, _ = QFileDialog.getSaveFileName(
            self, "Save Blind Test Sample PNG", default_png, "PNG Images (*.png)"
        )
        if not png_path:
            return
        if not png_path.lower().endswith(".png"):
            png_path += ".png"

        stem = png_path[:-4]
        prefix = stem[:-6] if stem.endswith("_blind") else stem
        gt_path = f"{prefix}_gt.json"
        csv_path = f"{prefix}_signal.csv"

        self.render_blind_waveform_png(png_path, width=1000)

        target_df = (
            self.injected_df
            if (self.master_mask is not None and self.master_mask.any())
            else self.df
        )
        target_df.to_csv(csv_path, index=False)

        specs = [block.to_spec() for block in self.fault_blocks]
        meta = build_ground_truth_metadata(
            self.current_filename,
            target_df["Timestamp"].to_numpy(dtype=float),
            target_df["SensorValue"].to_numpy(dtype=float),
            specs,
        )
        with open(gt_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        QMessageBox.information(
            self,
            "Blind Sample Exported",
            f"Saved:\n• {png_path}\n• {csv_path}\n• {gt_path}",
        )

    def save_fault_preset(self):
        if self.df is None:
            return
        base_name = os.path.splitext(self.current_filename)[0] or "faults"
        default_path = os.path.join(self.current_file_dir, f"{base_name}.faults.json")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Fault Preset",
            default_path,
            "Fault Preset Files (*.faults.json);;JSON Files (*.json)",
        )
        if file_path:
            if not file_path.lower().endswith(".json"):
                file_path += ".faults.json"
            self.save_fault_preset_to_path(file_path)
            QMessageBox.information(
                self, "Fault Preset Saved", f"Saved fault preset to:\n{file_path}"
            )

    def save_fault_preset_to_path(self, file_path: str) -> str:
        if self.df is None:
            raise ValueError("No signal loaded.")
        t_arr = self.df["Timestamp"].to_numpy(dtype=float)
        y_arr = self.df["SensorValue"].to_numpy(dtype=float)
        src_min = float(np.min(t_arr))
        src_max = float(np.max(t_arr))
        src_span = max(src_max - src_min, 1e-9)
        src_ptp = max(float(np.ptp(y_arr)), 1e-6)
        src_med = float(np.median(y_arr))

        fault_entries: List[Dict[str, Any]] = []
        for block in self.fault_blocks:
            spec = block.to_spec()
            st = float(spec["start_time"])
            en = float(spec["end_time"])
            spec["start_frac"] = round(max(0.0, min(1.0, (st - src_min) / src_span)), 6)
            spec["end_frac"] = round(max(0.0, min(1.0, (en - src_min) / src_span)), 6)
            fault_entries.append(spec)

        payload = {
            "source_file": self.current_filename,
            "source_time_min": src_min,
            "source_time_max": src_max,
            "source_val_ptp": round(src_ptp, 6),
            "source_val_median": round(src_med, 6),
            "source_sample_count": int(len(self.df)),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "faults": fault_entries,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return file_path

    def _infer_source_stats_from_file(self, data: Dict[str, Any], preset_path: str):
        """Backfill source signal domain & amplitude stats for legacy presets via source_file."""
        src_name = data.get("source_file")
        if not src_name:
            return None
        candidates = [
            os.path.join(os.path.dirname(os.path.abspath(preset_path)), src_name),
            os.path.join(self.current_file_dir, src_name),
            os.path.join(os.getcwd(), src_name),
        ]
        for cand in candidates:
            if not cand or not os.path.isfile(cand):
                continue
            try:
                ins = inspect_csv(cand)
                if not ins["suggested_value"]:
                    continue
                src_df, _ = build_standardized_dataframe(
                    ins["raw_df"], ins["suggested_time"], ins["suggested_value"]
                )
                t_arr = src_df["Timestamp"].to_numpy(dtype=float)
                y_arr = src_df["SensorValue"].to_numpy(dtype=float)
                if len(t_arr) < 2:
                    continue
                return {
                    "min_t": float(np.min(t_arr)),
                    "max_t": float(np.max(t_arr)),
                    "ptp": max(float(np.ptp(y_arr)), 1e-6),
                    "med": float(np.median(y_arr)),
                    "count": int(len(src_df)),
                }
            except Exception:
                continue
        return None

    def load_fault_preset(self):
        if self.df is None:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Fault Preset",
            self.current_file_dir,
            "Fault Preset Files (*.faults.json *.json)",
        )
        if file_path:
            try:
                count = self.load_fault_preset_from_path(file_path)
            except Exception as exc:
                QMessageBox.critical(
                    self, "Preset Load Error", f"Failed to load fault preset:\n{exc}"
                )
                return
            QMessageBox.information(
                self, "Fault Preset Loaded", f"Applied {count} fault block(s) from:\n{file_path}"
            )

    def load_fault_preset_from_path(self, file_path: str) -> int:
        if self.df is None:
            raise ValueError("Load a CSV signal before loading a fault preset.")
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            faults = data["faults"] if "faults" in data else data.get("injected_faults")
        else:
            faults = data
        if not isinstance(faults, list):
            raise ValueError("Preset JSON must contain a 'faults' list.")

        dict_faults = [item for item in faults if isinstance(item, dict)]
        t_arr = self.df["Timestamp"].to_numpy(dtype=float)
        y_arr = self.df["SensorValue"].to_numpy(dtype=float)
        min_t = float(np.min(t_arr))
        max_t = float(np.max(t_arr))
        cur_span = max(max_t - min_t, 1e-9)
        cur_ptp = max(float(np.ptp(y_arr)), 1e-6)
        cur_med = float(np.median(y_arr))
        cur_n = int(len(self.df))

        src_min = data.get("source_time_min") if isinstance(data, dict) else None
        src_max = data.get("source_time_max") if isinstance(data, dict) else None
        src_ptp = data.get("source_val_ptp") if isinstance(data, dict) else None
        src_med = data.get("source_val_median") if isinstance(data, dict) else None
        src_n = data.get("source_sample_count") if isinstance(data, dict) else None

        if isinstance(data, dict) and (src_min is None or src_ptp is None):
            inferred = self._infer_source_stats_from_file(data, file_path)
            if inferred is not None:
                if src_min is None:
                    src_min = inferred["min_t"]
                if src_max is None:
                    src_max = inferred["max_t"]
                if src_ptp is None:
                    src_ptp = inferred["ptp"]
                if src_med is None:
                    src_med = inferred["med"]
                if src_n is None:
                    src_n = inferred["count"]

        if src_min is not None and src_max is not None:
            src_min_f = float(src_min)
            src_max_f = float(src_max)
            src_span = max(src_max_f - src_min_f, 1e-9)
            same_domain = (
                abs(src_min_f - min_t) <= 0.02 * max(cur_span, src_span) + 1e-6
                and abs(src_max_f - max_t) <= 0.02 * max(cur_span, src_span) + 1e-6
            )
            use_fractional = not same_domain
        else:
            src_min_f = min_t
            src_max_f = max(
                [float(item.get("end_time", max_t)) for item in dict_faults] + [max_t]
            )
            src_span = max(src_max_f - src_min_f, 1e-9)
            same_domain = True
            use_fractional = any(
                float(item.get("start_time", min_t)) >= max_t - 1e-9
                or float(item.get("end_time", max_t)) <= min_t + 1e-9
                or float(item.get("end_time", max_t)) > max_t + 1e-6
                for item in dict_faults
            )

        scale_amplitude = False
        if src_ptp is not None and src_med is not None:
            src_ptp_f = max(float(src_ptp), 1e-6)
            src_med_f = float(src_med)
            same_scale = (
                abs(src_ptp_f - cur_ptp) <= 0.25 * max(cur_ptp, src_ptp_f)
                and abs(src_med_f - cur_med) <= 0.5 * max(cur_ptp, src_ptp_f)
            )
            scale_amplitude = not same_domain or not same_scale
        else:
            src_ptp_f = cur_ptp
            src_med_f = cur_med

        any_active = any(bool(item.get("active", True)) for item in dict_faults)
        self.clear_all_fault_blocks(replot=False)

        loaded = 0
        for item in dict_faults:
            block = self.add_fault_block()
            if block is None:
                continue
            f_type = str(item.get("type", "Bias"))
            mag = float(item.get("magnitude", 1.0))

            st_frac = item.get("start_frac")
            en_frac = item.get("end_frac")
            if st_frac is None:
                st_frac = (float(item.get("start_time", src_min_f)) - src_min_f) / src_span
            if en_frac is None:
                en_frac = (float(item.get("end_time", src_max_f)) - src_min_f) / src_span
            st_frac_f = max(0.0, min(1.0, float(st_frac)))
            en_frac_f = max(0.0, min(1.0, float(en_frac)))

            if use_fractional:
                st = min_t + st_frac_f * cur_span
                en = min_t + en_frac_f * cur_span
            else:
                st = max(min_t, min(max_t, float(item.get("start_time", min_t))))
                en = max(min_t, min(max_t, float(item.get("end_time", max_t))))

            if st > en:
                st, en = en, st

            if scale_amplitude and mag != 0.0:
                if f_type == "Bias":
                    mag = round(mag * (cur_ptp / src_ptp_f), 4)
                elif f_type == "Drift":
                    src_total_n = int(src_n) if src_n else cur_n
                    src_len = max(int(round(abs(en_frac_f - st_frac_f) * src_total_n)), 1)
                    s_idx = int(np.abs(t_arr - st).argmin())
                    e_idx = int(np.abs(t_arr - en).argmin())
                    cur_len = max(abs(e_idx - s_idx) + 1, 1)
                    total_drift_frac = (mag * src_len) / src_ptp_f
                    scaled = (total_drift_frac * cur_ptp) / cur_len
                    if abs(scaled) < 1e-4:
                        scaled = 1e-4 if mag > 0 else -1e-4
                    mag = round(scaled, 4)
                elif f_type == "Stuck":
                    rel_off = (mag - src_med_f) / src_ptp_f
                    mag = round(cur_med + rel_off * cur_ptp, 4)

            expr = str(item.get("custom_expression") or "")
            active = bool(item.get("active", True)) if any_active else True
            block.set_parameters(
                f_type, mag, st, en, custom_expr=expr, active=active, record_history=True
            )
            loaded += 1

        self.apply_faults()
        return loaded

    def open_batch_dataset_export(self):
        if self.df is None:
            QMessageBox.information(self, "No Signal", "Load a CSV file before generating a dataset.")
            return
        base_name = os.path.splitext(self.current_filename)[0] or "signal"
        default_dir = os.path.join(self.current_file_dir, f"{base_name}_dataset")
        dlg = BatchDatasetDialog(default_dir, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        cfg = dlg.get_config()
        if not cfg.get("output_dir"):
            QMessageBox.warning(self, "Invalid Folder", "Please select a valid output folder.")
            return
        try:
            summary = self.run_batch_dataset_export(cfg)
        except Exception as exc:
            QMessageBox.critical(self, "Batch Generation Failed", str(exc))
            return
        QMessageBox.information(
            self,
            "Batch Dataset Generated",
            f"Generated {summary['num_samples']} samples ({summary['healthy_count']} healthy, "
            f"{summary['faulty_count']} faulty) in:\n{summary['output_dir']}",
        )

    def run_batch_dataset_export(self, cfg: Dict[str, Any], seed: int = 42) -> Dict[str, Any]:
        if self.df is None:
            raise ValueError("No signal loaded.")
        out_dir = cfg["output_dir"]
        os.makedirs(out_dir, exist_ok=True)

        num_samples = max(1, int(cfg.get("num_samples", 10)))
        healthy_frac = max(0.0, min(0.9, float(cfg.get("healthy_fraction", 0.25))))
        max_faults = max(1, int(cfg.get("max_faults", 2)))
        fault_types = list(cfg.get("fault_types") or ["Bias", "Gain", "Drift", "Stuck"])

        base_t = self.df["Timestamp"].to_numpy(dtype=float)
        base_y = self.df["SensorValue"].to_numpy(dtype=float)
        min_t, max_t = float(np.min(base_t)), float(np.max(base_t))
        span_t = max(max_t - min_t, 1e-3)
        val_std = max(float(np.std(base_y)), 0.5)
        val_med = float(np.median(base_y))

        rng = random.Random(seed)
        num_healthy = min(num_samples, int(round(num_samples * healthy_frac)))
        is_healthy_flags = [True] * num_healthy + [False] * (num_samples - num_healthy)
        rng.shuffle(is_healthy_flags)

        # Preserve live GUI fault blocks and transform selection across headless batch rendering
        saved_specs = [b.to_spec() for b in self.fault_blocks]
        saved_injected = self.injected_df.copy() if self.injected_df is not None else self.df.copy()
        saved_active_faults = self.active_faults.copy() if self.active_faults is not None else None
        saved_mask = self.master_mask.copy() if self.master_mask is not None else None
        saved_math_idx = self.combo_math.currentIndex()

        healthy_count = 0
        faulty_count = 0
        manifest: List[Dict[str, Any]] = []

        try:
            self.combo_math.blockSignals(True)
            self.combo_math.setCurrentIndex(0)
            self.combo_math.blockSignals(False)

            for idx, is_healthy in enumerate(is_healthy_flags, start=1):
                prefix = f"sample_{idx:04d}"
                specs: List[Dict[str, Any]] = []
                if not is_healthy:
                    k_faults = rng.randint(1, max_faults)
                    for f_idx in range(1, k_faults + 1):
                        ftype = rng.choice(fault_types)
                        dur = rng.uniform(0.12 * span_t, 0.30 * span_t)
                        st = round(rng.uniform(min_t + 0.05 * span_t, max_t - dur - 0.05 * span_t), 4)
                        en = round(min(max_t, st + dur), 4)
                        expr = ""
                        if ftype == "Bias":
                            mag = round(rng.choice([-1.0, 1.0]) * rng.uniform(1.2, 2.5) * val_std, 4)
                        elif ftype == "Gain":
                            mag = round(rng.choice([rng.uniform(0.3, 0.6), rng.uniform(1.8, 2.8)]), 4)
                        elif ftype == "Drift":
                            mag = round(
                                rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 2.0) * val_std / max(dur, 1.0),
                                4,
                            )
                        elif ftype == "Stuck":
                            mag = round(val_med + rng.uniform(-0.3, 0.3) * val_std, 4)
                        else:
                            amp = round(rng.uniform(0.6, 1.5) * val_std, 4)
                            expr = f"x + {amp} * sin(25 * t)"
                            mag = amp
                        specs.append(
                            {
                                "fault_id": f_idx,
                                "type": ftype,
                                "magnitude": mag,
                                "custom_expression": expr,
                                "start_time": st,
                                "end_time": en,
                                "active": True,
                            }
                        )

                inj_df, act_faults, mask, _ = apply_fault_sequence(self.df, specs)
                self.injected_df = inj_df
                self.active_faults = act_faults
                self.master_mask = mask

                png_path = os.path.join(out_dir, f"{prefix}_blind.png")
                csv_path = os.path.join(out_dir, f"{prefix}_signal.csv")
                gt_path = os.path.join(out_dir, f"{prefix}_gt.json")

                self.render_blind_waveform_png(png_path, width=1000)
                inj_df.to_csv(csv_path, index=False)

                meta = build_ground_truth_metadata(
                    self.current_filename,
                    inj_df["Timestamp"].to_numpy(dtype=float),
                    inj_df["SensorValue"].to_numpy(dtype=float),
                    specs,
                )
                with open(gt_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)

                if mask.any():
                    faulty_count += 1
                else:
                    healthy_count += 1
                manifest.append(
                    {
                        "sample": prefix,
                        "is_faulty": bool(mask.any()),
                        "num_faults": len(specs),
                        "gt_path": gt_path,
                    }
                )
        finally:
            self.combo_math.blockSignals(True)
            self.combo_math.setCurrentIndex(saved_math_idx)
            self.combo_math.blockSignals(False)
            self.injected_df = saved_injected
            self.active_faults = saved_active_faults
            self.master_mask = saved_mask
            self.clear_all_fault_blocks(replot=False)
            for s in saved_specs:
                b = self.add_fault_block()
                if b is not None:
                    b.set_parameters(
                        s["type"],
                        s["magnitude"],
                        s["start_time"],
                        s["end_time"],
                        custom_expr=s.get("custom_expression", ""),
                        active=s.get("active", True),
                        record_history=False,
                    )
            self.apply_faults()

        return {
            "output_dir": out_dir,
            "num_samples": num_samples,
            "healthy_count": healthy_count,
            "faulty_count": faulty_count,
            "manifest": manifest,
        }

    def evaluate_dataset_directory(self):
        default_dir = self.current_file_dir or os.getcwd()
        dataset_dir = QFileDialog.getExistingDirectory(
            self, "Select Synthetic Dataset Folder (*_gt.json)", default_dir
        )
        if not dataset_dir:
            return

        sel = self.combo_eval_mode.currentText()
        api_key = self.input_api_key.text().strip() or load_gemini_api_key()
        model = self.combo_gemini_model.currentText().strip() or DEFAULT_GEMINI_MODELS[0]
        thinking_level = self._get_thinking_level()

        if sel == "Compare All 3 Modes":
            self._start_worker(
                "ablate_dataset",
                {
                    "dataset_dir": dataset_dir,
                    "api_key": api_key,
                    "model": model,
                    "thinking_level": thinking_level,
                },
            )
            return

        mode_map = {
            "Hybrid (DSP + PNG)": "hybrid",
            "DSP Only (Offline)": "dsp",
            "Vision Only (PNG)": "vision",
        }
        mode = mode_map.get(sel, "dsp")
        if mode in ("hybrid", "vision") and not api_key:
            QMessageBox.information(
                self,
                "API Key Not Set",
                "Vision / Hybrid evaluation requires a Gemini API key.\n"
                "Falling back to Offline DSP mode (save a key in Setup to run Vision modes).",
            )
            mode = "dsp"

        self._start_worker(
            "evaluate_dataset",
            {
                "dataset_dir": dataset_dir,
                "mode": mode,
                "api_key": api_key,
                "model": model,
                "thinking_level": thinking_level,
            },
        )

    def export_diagnosis_report(self):
        if self.df is None:
            return
        out_dir = QFileDialog.getExistingDirectory(
            self, "Select Output Folder for Diagnosis Report", self.current_file_dir
        )
        if not out_dir:
            return
        try:
            paths = self.export_diagnosis_report_to_dir(out_dir)
        except Exception as exc:
            QMessageBox.critical(self, "Report Export Failed", str(exc))
            return
        QMessageBox.information(
            self,
            "Report Exported",
            f"Saved diagnosis report:\n• {paths['report_md']}\n• {paths['annotated_png']}",
        )

    def export_diagnosis_report_to_dir(self, out_dir: str) -> Dict[str, str]:
        if self.df is None:
            raise ValueError("No signal loaded.")
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(self.current_filename)[0] or "signal"
        report_md = os.path.join(out_dir, f"{stem}_report.md")
        annotated_png = os.path.join(out_dir, f"{stem}_annotated.png")

        target_df = (
            self.injected_df
            if (self.master_mask is not None and self.master_mask.any())
            else self.df
        )
        t_arr = target_df["Timestamp"].to_numpy(dtype=float)
        y_arr = target_df["SensorValue"].to_numpy(dtype=float)
        base_y = self.df["SensorValue"].to_numpy(dtype=float)

        diag = self._last_diagnosis
        if diag is None:
            diag = offline_diagnosis(t_arr, y_arr, baseline_values=base_y)

        exporter = pg.exporters.ImageExporter(self.graph_widget.getPlotItem())
        exporter.parameters()["width"] = 1200
        exporter.export(annotated_png)

        active_specs = [b.to_spec() for b in self.fault_blocks if b.is_active]
        hyps = diag.get("fault_hypotheses", [])
        lines = [
            f"# Signal Fault Diagnosis Report: {self.current_filename}",
            "",
            f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
            f"- **Active Transform View:** {self.combo_math.currentText()}",
            f"- **Samples:** {len(target_df)} (`{t_arr[0]:.3f}s` to `{t_arr[-1]:.3f}s`)",
            "",
            "## Diagnosis Summary",
            f"- **Provider:** {diag.get('provider', 'Offline DSP')}",
            f"- **Status:** {diag.get('status', 'Unknown')} (Confidence: {diag.get('confidence', '?')})",
            f"- **Summary:** {diag.get('summary', '')}",
            f"- **Recommended Transformation:** `{diag.get('recommended_transformation', 'Original Signal')}`",
            f"- **Transform Reason:** {diag.get('transformation_reason', '')}",
            "",
            "## AI Fault Hypotheses",
        ]
        if hyps:
            for h in hyps:
                lines.append(
                    f"- **{h.get('type', '?')}** `[{h.get('start_time', '?')}s - {h.get('end_time', '?')}s]`: {h.get('reason', '')}"
                )
        else:
            lines.append("- None")

        lines.extend(["", "## Injected Faults (Ground Truth)"])
        if active_specs:
            for s in active_specs:
                detail = (
                    f"expr=`{s['custom_expression']}`"
                    if s["type"] == "Custom"
                    else f"mag={s['magnitude']}"
                )
                lines.append(
                    f"- **Fault {s['fault_id']} ({s['type']})** [{s['start_time']}s - {s['end_time']}s] ({detail})"
                )
        else:
            lines.append("- No active injected faults.")

        lines.extend(
            [
                "",
                "## Annotated Plot",
                f"![Annotated Plot]({os.path.basename(annotated_png)})",
                "",
            ]
        )
        with open(report_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return {"report_md": report_md, "annotated_png": annotated_png}

    def _start_worker(self, task_name: str, payload: Dict[str, Any]):
        if self._active_worker is not None and self._active_worker.isRunning():
            QMessageBox.information(self, "Gemini Busy", "Please wait or click Cancel Request first.")
            return
        self._set_ai_busy(True)
        level = payload.get("thinking_level", self._get_thinking_level())
        self.txt_ai_console.setPlainText(
            f"Running '{task_name}' (thinking: {level})...\nClick 'Cancel Request' anytime to abort."
        )
        worker = GeminiWorker(task_name, payload, parent=self)
        worker.task_finished.connect(
            lambda t, res, w=worker: self._on_ai_finished(t, res, w)
        )
        worker.task_failed.connect(
            lambda t, err, w=worker: self._on_ai_failed(t, err, w)
        )
        worker.task_cancelled.connect(
            lambda t, w=worker: self._on_ai_cancelled(t, w)
        )
        self._active_worker = worker
        worker.start()

    def cancel_ai_request(self):
        worker = self._active_worker
        if worker is None:
            return
        worker.cancel()
        self._active_worker = None
        if worker.isRunning():
            self._retired_workers.append(worker)
            worker.finished.connect(
                lambda w=worker: self._retired_workers.remove(w)
                if w in self._retired_workers
                else None
            )
        self._set_ai_busy(False)
        self._cleanup_temp_blind_png()
        self.txt_ai_console.setPlainText("Request cancelled by user.")

    def _cleanup_temp_blind_png(self):
        if self._temp_blind_png and os.path.exists(self._temp_blind_png):
            try:
                os.remove(self._temp_blind_png)
            except OSError:
                pass
        self._temp_blind_png = None

    def check_gemini_api(self):
        self._start_worker(
            "health_check",
            {
                "api_key": self.input_api_key.text().strip(),
                "model": self.combo_gemini_model.currentText().strip(),
            },
        )

    def build_faults_with_gemini(self):
        if self.df is None:
            return
        prompt = self.input_fault_prompt.text().strip()
        if not prompt:
            QMessageBox.warning(self, "Missing Prompt", "Enter a plain-English or math fault description.")
            return
        t = self.df["Timestamp"].to_numpy(dtype=float)
        y = self.df["SensorValue"].to_numpy(dtype=float)
        self._start_worker(
            "build_faults",
            {
                "api_key": self.input_api_key.text().strip(),
                "model": self.combo_gemini_model.currentText().strip(),
                "prompt": prompt,
                "time_min": float(t.min()),
                "time_max": float(t.max()),
                "amp_scale": max(float(np.std(y)), 0.5),
                "thinking_level": self._get_thinking_level(),
            },
        )

    def diagnose_current_signal(self):
        if self.df is None:
            return
        api_key = load_gemini_api_key(self.input_api_key.text())
        target_df = (
            self.injected_df
            if (self.master_mask is not None and self.master_mask.any())
            else self.df
        )

        img_path = None
        if api_key and self.chk_attach_png.isChecked():
            fd, tmp_png = tempfile.mkstemp(suffix="_blind.png")
            os.close(fd)
            self._temp_blind_png = tmp_png
            # Use compact 640px PNG for fast multimodal API upload & tokenization
            self.render_blind_waveform_png(tmp_png, width=640)
            img_path = tmp_png

        self._start_worker(
            "diagnose",
            {
                "api_key": api_key,
                "model": self.combo_gemini_model.currentText().strip(),
                "timestamps": target_df["Timestamp"].to_numpy(dtype=float),
                "values": target_df["SensorValue"].to_numpy(dtype=float),
                "baseline_values": self.df["SensorValue"].to_numpy(dtype=float),
                "image_path": img_path,
                "user_question": self.input_diag_question.text().strip(),
                "thinking_level": self._get_thinking_level(),
            },
        )

    def clear_triage_highlights(self):
        for region in self.triage_regions:
            self.graph_widget.removeItem(region)
        self.triage_regions.clear()
        self._last_recommended_tx = None
        self.btn_apply_suggested_tx.setEnabled(False)
        self.btn_apply_suggested_tx.setText("Apply Suggested Transformation")

    def _apply_triage_highlights(self, regions: List[Dict[str, Any]]):
        self.clear_triage_highlights()
        for reg in regions:
            try:
                st = float(reg["start_time"])
                en = float(reg["end_time"])
            except (KeyError, TypeError, ValueError):
                continue
            if st > en:
                st, en = en, st
            item = pg.LinearRegionItem(
                values=[st, en],
                movable=False,
                brush=pg.mkBrush(234, 88, 12, 42),
                pen=pg.mkPen("#ea580c", width=1, style=Qt.PenStyle.DotLine),
            )
            item.setZValue(-10)
            self.graph_widget.addItem(item)
            self.triage_regions.append(item)

    def apply_suggested_transformation(self):
        if self._last_recommended_tx:
            idx = self.combo_math.findText(self._last_recommended_tx)
            if idx >= 0:
                self.combo_math.setCurrentIndex(idx)

    def _on_ai_finished(
        self, task_name: str, result: Dict[str, Any], worker: Optional[GeminiWorker] = None
    ):
        if worker is not None and worker is not self._active_worker:
            return
        self._active_worker = None
        self._set_ai_busy(False)
        self._cleanup_temp_blind_png()

        # Sync dropdown with live available models / fallback model if Gemini returned them
        avail_models = result.get("available_models")
        if avail_models:
            current_txt = result.get("recommended_model") or self.combo_gemini_model.currentText()
            self.combo_gemini_model.blockSignals(True)
            self.combo_gemini_model.clear()
            self.combo_gemini_model.addItems(avail_models)
            self.combo_gemini_model.setCurrentText(current_txt)
            self.combo_gemini_model.blockSignals(False)
        elif result.get("model_used"):
            self.combo_gemini_model.setCurrentText(result["model_used"])

        if task_name == "health_check":
            self.txt_ai_console.setPlainText(result.get("message", "Done."))
            return

        if task_name == "build_faults":
            faults = result.get("faults", [])
            if self.chk_replace_faults.isChecked():
                self.clear_all_fault_blocks(replot=False)
            for item in faults:
                block = self.add_fault_block()
                if block is not None:
                    block.set_parameters(
                        item["type"],
                        item.get("magnitude", 1.0),
                        item["start"],
                        item["end"],
                        custom_expr=item.get("custom", ""),
                        active=True,
                        record_history=True,
                    )
            self.apply_faults()
            lines = [f"Built {len(faults)} fault block(s) via {result.get('provider', 'Gemini')}:"]
            for idx, f in enumerate(faults, 1):
                detail = f"expr='{f['custom']}'" if f["type"] == "Custom" else f"mag={f['magnitude']}"
                lines.append(f"  {idx}. {f['type']} ({detail}) [{f['start']}s – {f['end']}s]")
            self.txt_ai_console.setPlainText("\n".join(lines))
            return

        if task_name == "diagnose":
            self._last_diagnosis = result
            self._apply_triage_highlights(result.get("highlight_regions", []))
            rec_tx = result.get("recommended_transformation", "Original Signal")
            self._last_recommended_tx = rec_tx
            self.btn_apply_suggested_tx.setEnabled(rec_tx != self.combo_math.currentText())
            self.btn_apply_suggested_tx.setText(f"Apply Suggested: {rec_tx}")

            lines = [
                f"Provider:   {result.get('provider', 'Gemini')}",
                f"Status:     {result.get('status', '?')} (Confidence: {result.get('confidence', '?')})",
                f"Summary:    {result.get('summary', '')}",
                f"Transform:  {rec_tx} — {result.get('transformation_reason', '')}",
            ]
            if result.get("vision_note"):
                lines.append(f"Note:       {result['vision_note']}")
            hyps = result.get("fault_hypotheses", [])
            if hyps:
                lines.append("Hypotheses:")
                for h in hyps:
                    lines.append(
                        f"  • {h.get('type', '?')} [{h.get('start_time', '?')}s–{h.get('end_time', '?')}s]: {h.get('reason', '')}"
                    )
            self.txt_ai_console.setPlainText("\n".join(lines))
            return

        if task_name == "evaluate_dataset":
            cm = result.get("confusion_matrix", {})
            lines = [
                f"Evaluation Mode: {result.get('mode', '?').upper()} ({result.get('model', '?')})",
                f"Samples: {result.get('total_samples', 0)} | "
                f"TP={cm.get('tp', 0)} FP={cm.get('fp', 0)} TN={cm.get('tn', 0)} FN={cm.get('fn', 0)}",
                f"Accuracy:  {result.get('accuracy', 0.0):.3f} | Precision: {result.get('precision', 0.0):.3f}",
                f"Recall:    {result.get('recall', 0.0):.3f} | F1 Score:  {result.get('f1_score', 0.0):.3f}",
                f"Mean Temporal IoU: {result.get('mean_temporal_iou', 0.0):.3f}",
                "Per-Type Detection Rate:",
            ]
            for ftype, stats in result.get("per_fault_type", {}).items():
                lines.append(
                    f"  - {ftype}: {stats.get('correct', 0)}/{stats.get('total', 0)} "
                    f"({stats.get('detection_rate', 0.0):.1%})"
                )
            lines.append(f"Folder:  {result.get('dataset_dir', '')}")
            lines.append(f"Summary: {result.get('summary_path', '')}")
            lines.append(f"Details: {result.get('details_path', '')}")
            self.txt_ai_console.setPlainText("\n".join(lines))
            return

        if task_name == "ablate_dataset":
            lines = ["3-Mode Comparison (DSP vs Vision vs Hybrid):"]
            lines.append("Mode   | Acc   | Prec  | Rec   | F1    | IoU   | TP/FP/TN/FN")
            lines.append("-------+-------+-------+-------+-------+-------+------------")
            for row in result.get("comparison", []):
                lines.append(
                    f"{row['mode']:<6} | {row['accuracy']:.3f} | {row['precision']:.3f} | "
                    f"{row['recall']:.3f} | {row['f1_score']:.3f} | {row['mean_temporal_iou']:.3f} | "
                    f"{row['tp']}/{row['fp']}/{row['tn']}/{row['fn']}"
                )
            if result.get("note"):
                lines.append(f"Note: {result['note']}")
            lines.append(f"Folder: {result.get('dataset_dir', '')}")
            lines.append(f"CSV:    {result.get('comparison_csv', '')}")
            lines.append(f"JSON:   {result.get('comparison_json', '')}")
            self.txt_ai_console.setPlainText("\n".join(lines))

    def _on_ai_failed(
        self, task_name: str, error_msg: str, worker: Optional[GeminiWorker] = None
    ):
        if worker is not None and worker is not self._active_worker:
            return
        self._active_worker = None
        self._set_ai_busy(False)
        self._cleanup_temp_blind_png()
        self.txt_ai_console.setPlainText(f"[{task_name} failed]\n{error_msg}")
        QMessageBox.warning(self, "Gemini AI Error", f"{task_name} failed:\n{error_msg}")

    def _on_ai_cancelled(
        self, task_name: str, worker: Optional[GeminiWorker] = None
    ):
        if worker is not None and worker is not self._active_worker:
            return
        self._active_worker = None
        self._set_ai_busy(False)
        self._cleanup_temp_blind_png()
        self.txt_ai_console.setPlainText(f"'{task_name}' cancelled by user.")

    def closeEvent(self, event):
        if self._active_worker is not None and self._active_worker.isRunning():
            self._active_worker.cancel()
            self._active_worker.wait(500)
        for w in list(self._retired_workers):
            if w.isRunning():
                w.cancel()
                w.wait(300)
        super().closeEvent(event)

    def update_telemetry_ui(self, status, x_val, y_val):
        math_op = self.combo_math.currentText()
        math_str = f" | Transformed: {math_op}" if math_op != "Original Signal" else ""
        x_lbl = "Freq:" if math_op == "FFT Spectrum (Hz)" else "Time:"
        x_suffix = " Hz" if (math_op == "FFT Spectrum (Hz)" and x_val != "--") else ""
        y_lbl = "Mag: " if math_op == "FFT Spectrum (Hz)" else "Value:"

        self.lbl_telemetry.setText(
            f"Source: {self.current_filename}\n"
            f"Status: {status}{math_str}\n"
            f"------------------\n"
            f"{x_lbl}  {x_val}{x_suffix}\n"
            f"{y_lbl} {y_val}"
        )

    def mouse_moved(self, evt):
        pos = evt[0]
        if (
            self.graph_widget.sceneBoundingRect().contains(pos)
            and self.plot_x is not None
            and len(self.plot_x) > 0
        ):
            mousePoint = self.graph_widget.plotItem.vb.mapSceneToView(pos)
            mouse_x = mousePoint.x()

            idx = int((np.abs(self.plot_x - mouse_x)).argmin())

            closest_x = self.plot_x[idx]
            closest_y = self.plot_y[idx]
            status_str = "Original Signal"
            math_op = self.combo_math.currentText()

            if math_op == "FFT Spectrum (Hz)":
                if self.plot_inj_y is not None and idx < len(self.plot_inj_y):
                    closest_y = self.plot_inj_y[idx]
                    status_str = "Injected Spectrum"
                else:
                    status_str = "Base Spectrum"
            elif (
                self.master_mask is not None
                and self.expanded_mask is not None
                and self.plot_inj_y is not None
                and len(self.expanded_mask) == len(self.plot_x)
                and self.expanded_mask[idx]
            ):
                closest_y = self.plot_inj_y[idx]

                if (
                    idx < len(self.master_mask)
                    and self.master_mask[idx]
                    and self.active_faults is not None
                ):
                    active_indices = np.where(self.active_faults[:, idx])[0]
                    status_parts = [f"Fault {self.fault_blocks[i].id}" for i in active_indices]
                    status_str = " + ".join(status_parts)

            self.vLine.setPos(closest_x)
            self.hLine.setPos(closest_y)
            self.vLine.setVisible(True)
            self.hLine.setVisible(True)

            self.update_telemetry_ui(status_str, f"{closest_x:.2f}", f"{closest_y:.2f}")
        else:
            self.vLine.setVisible(False)
            self.hLine.setVisible(False)
            self.update_telemetry_ui("Original Signal", "--", "--")
