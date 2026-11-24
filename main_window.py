import os
import re
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, 
                             QPushButton, QLabel, QFileDialog, QFrame, 
                             QLineEdit, QMessageBox, QGridLayout, QScrollArea, 
                             QSplitter, QApplication)

# Import our custom separated modules
from styles import APP_STYLESHEET
from widgets import FaultBlock, NoScrollComboBox

class FaultInjectorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Data & Multi-Fault Toolkit")
        self.resize(1400, 850)
        self.setStyleSheet(APP_STYLESHEET)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget) 
        main_layout.setContentsMargins(15, 15, 15, 15)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        self.left_panel = QWidget()
        self.left_panel.setMinimumWidth(360)
        self.left_panel.setMaximumWidth(550)
        tools_layout = QVBoxLayout(self.left_panel)
        tools_layout.setContentsMargins(0, 0, 0, 0)
        tools_layout.setSpacing(8)
        
        self.lbl_telemetry_title = QLabel("Dashboard & Telemetry")
        self.lbl_telemetry_title.setStyleSheet("margin-top: 0px; font-weight: bold; color: #475569;")
        
        self.lbl_telemetry = QLabel("Source: None\nStatus: Original Signal\n------------------\nTime:  --\nValue: --")
        self.lbl_telemetry.setStyleSheet("font-family: 'Consolas', monospace; font-size: 13px; font-weight: bold; color: #38bdf8; background-color: #0f172a; border: 2px solid #1e293b; border-radius: 8px; padding: 12px; margin-top: 0px; line-height: 1.4;")
        
        line1 = QFrame(); line1.setFrameShape(QFrame.Shape.HLine); line1.setStyleSheet("color: #e2e8f0; margin-top: 8px; margin-bottom: 8px;")
        
        self.btn_load = QPushButton("📂 Load CSV Data")
        self.btn_load.setStyleSheet("background-color: #2563eb; font-size: 13px;")
        self.btn_load.clicked.connect(self.load_csv)
        
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_content = QWidget()
        self.scroll_content.setStyleSheet("background-color: transparent;") 
        self.faults_layout = QVBoxLayout(self.scroll_content)
        self.faults_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.faults_layout.setContentsMargins(0, 0, 8, 0)
        self.scroll_area.setWidget(self.scroll_content)
        
        action_layout = QHBoxLayout()
        self.btn_add_fault = QPushButton("➕ Add New Fault")
        self.btn_add_fault.setStyleSheet("background-color: #2563eb;")
        self.btn_add_fault.clicked.connect(self.add_fault_block)
        
        self.btn_export = QPushButton("📥 Export CSV")
        self.btn_export.setStyleSheet("background-color: #16a34a;")
        self.btn_export.clicked.connect(self.export_csv)
        
        action_layout.addWidget(self.btn_add_fault)
        action_layout.addWidget(self.btn_export)

        self.math_pad = QWidget()
        math_layout = QGridLayout(self.math_pad)
        math_layout.setContentsMargins(0, 0, 0, 0)
        math_layout.setSpacing(4)
        math_buttons = [
            ("sin", "sin()"), ("cos", "cos()"), ("tan", "tan()"), ("sec", "sec()"), ("cosec", "cosec()"),
            ("cot", "cot()"), ("arcsin", "arcsin()"), ("arccos", "arccos()"), ("arctan", "arctan()"), ("sqrt", "sqrt()"),
            ("ln", "ln()"), ("log", "log()"), ("exp", "exp()"), ("x²", "**2"), ("x^y", "**"), 
            ("π", "pi"), ("e", "e"), ("x", "x"), ("t", "t"), ("⌫", "backspace")
        ]
        row, col = 0, 0
        for label, insert_text in math_buttons:
            btn = QPushButton(label)
            btn.setStyleSheet("background-color: #e2e8f0; color: #0f172a; padding: 4px; font-size: 11px; margin: 0px; border-radius: 4px;")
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
        self.combo_plot_options = NoScrollComboBox()
        self.combo_plot_options.addItems(["-- Plot Actions --", "Toggle X Grid", "Toggle Y Grid", "Invert X Axis", "Invert Y Axis", "Reset View", "Toggle Box Zoom"])
        self.combo_plot_options.activated.connect(self.handle_plot_options)

        self.combo_math = NoScrollComboBox()
        self.combo_math.addItems(["Original Signal", "Log(|Y|)", "Log(|X|)", "Derivative (dy/dx)"])
        self.combo_math.currentIndexChanged.connect(self.plot_data)

        opt_left = QVBoxLayout(); opt_left.addWidget(QLabel("Plot Options:")); opt_left.addWidget(self.combo_plot_options)
        opt_right = QVBoxLayout(); opt_right.addWidget(QLabel("Transformation:")); opt_right.addWidget(self.combo_math)
        options_layout.addLayout(opt_left); options_layout.addLayout(opt_right)

        tools_layout.addWidget(self.lbl_telemetry_title)
        tools_layout.addWidget(self.lbl_telemetry)
        tools_layout.addWidget(line1)
        tools_layout.addWidget(self.btn_load)
        tools_layout.addWidget(self.scroll_area, stretch=1)
        tools_layout.addLayout(action_layout)
        tools_layout.addWidget(QLabel("Global Math Pad (Custom Faults):"))
        tools_layout.addWidget(self.math_pad)
        tools_layout.addLayout(options_layout)
        
        self.set_controls_enabled(False)

        # RIGHT PANEL
        self.graph_widget = pg.PlotWidget()
        self.graph_widget.setBackground('#ffffff')
        self.graph_widget.setMenuEnabled(False) 
        self.graph_widget.setTitle('<span style="color: #0f172a; font-family: \'Segoe UI\', sans-serif; font-weight: 800; font-size: 16pt; letter-spacing: 0.5px;">SIGNAL VISUALIZATION</span>')
        self.graph_widget.addLegend(offset=(10, 10))
        self.graph_widget.getPlotItem().legend.setPen(pg.mkPen('#e2e8f0'))
        self.graph_widget.getPlotItem().legend.setBrush(pg.mkBrush('#f8fafc'))
        
        self.grid_x, self.grid_y, self.invert_x, self.invert_y, self.zoom_mode = True, True, False, False, False
        self.graph_widget.showGrid(x=self.grid_x, y=self.grid_y, alpha=0.15)
        self.graph_widget.setLabel('left', '<span style="color: #475569; font-family: \'Segoe UI\'; font-weight: bold; font-size: 12px;">Sensor Value</span>')
        self.graph_widget.setLabel('bottom', '<span style="color: #475569; font-family: \'Segoe UI\'; font-weight: bold; font-size: 12px;">Time / Transformed X</span>')
        
        self.vLine = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('#94a3b8', width=1, style=Qt.PenStyle.DashLine))
        self.hLine = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen('#94a3b8', width=1, style=Qt.PenStyle.DashLine))
        self.graph_widget.addItem(self.vLine, ignoreBounds=True)
        self.graph_widget.addItem(self.hLine, ignoreBounds=True)
        self.vLine.setVisible(False)
        self.hLine.setVisible(False)
        self.proxy = pg.SignalProxy(self.graph_widget.scene().sigMouseMoved, rateLimit=60, slot=self.mouse_moved)

        splitter.addWidget(self.left_panel)
        splitter.addWidget(self.graph_widget)
        splitter.setSizes([400, 1000]) 
        
        self.df = None 
        self.injected_df = None
        self.current_filename = "None"
        self.plot_x = None; self.plot_y = None; self.plot_inj_x = None; self.plot_inj_y = None
        
        self.fault_blocks = []
        self.active_faults = None
        self.master_mask = None
        self.expanded_mask = None 

    def preprocess_expression(self, expr):
        expr = re.sub(r'(\d)(\s*[a-zA-Z\(])', r'\1*\2', expr)
        expr = re.sub(r'(\))(\s*[a-zA-Z0-9\(])', r'\1*\2', expr)
        return expr

    def insert_math(self, text):
        widget = QApplication.focusWidget()
        if isinstance(widget, QLineEdit):
            widget.insert(text)
            if text.endswith("()"):
                widget.setCursorPosition(widget.cursorPosition() - 1)

    def handle_backspace(self):
        widget = QApplication.focusWidget()
        if isinstance(widget, QLineEdit):
            widget.backspace()

    def set_controls_enabled(self, state: bool):
        self.btn_add_fault.setEnabled(state)
        self.btn_export.setEnabled(state)
        self.combo_plot_options.setEnabled(state)
        self.combo_math.setEnabled(state)

    def handle_plot_options(self, index):
        if index == 0: return 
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

    def load_csv(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open CSV File", "", "CSV Files (*.csv)")
        if file_path:
            self.current_filename = os.path.basename(file_path)
            self.df = pd.read_csv(file_path)
            
            for block in self.fault_blocks.copy():
                self.remove_fault_block(block)
            
            self.injected_df = self.df.copy() 
            self.active_faults = None
            self.master_mask = np.zeros(len(self.df), dtype=bool)
            self.expanded_mask = np.zeros(len(self.df), dtype=bool)
            
            self.set_controls_enabled(True)
            self.add_fault_block()
            self.combo_math.setCurrentIndex(0)
            self.plot_data()

    def add_fault_block(self):
        if self.df is None: return
        min_t, max_t = float(self.df['Timestamp'].min()), float(self.df['Timestamp'].max())
        step = (max_t - min_t) / 100.0
        
        block = FaultBlock(len(self.fault_blocks) + 1, min_t, max_t, step, self.remove_fault_block, self.apply_faults)
        self.faults_layout.addWidget(block)
        self.fault_blocks.append(block)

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

    def plot_data(self):
        if self.df is None: return
        self.graph_widget.clearPlots()
        
        math_op = self.combo_math.currentText()
        self.plot_x = self.df['Timestamp'].values.copy()
        self.plot_y = self.df['SensorValue'].values.copy()
        
        if math_op == "Log(|Y|)":
            self.plot_y = np.log10(np.abs(self.plot_y) + 1e-9)
        elif math_op == "Log(|X|)":
            self.plot_x = np.log10(np.abs(self.plot_x) + 1e-9)
        elif math_op == "Derivative (dy/dx)":
            self.plot_y = np.gradient(self.plot_y, self.plot_x)

        self.graph_widget.plot(self.plot_x, self.plot_y, pen=pg.mkPen('#2563eb', width=2.5), name="Base Data")
        
        if self.master_mask is not None and self.master_mask.any():
            self.plot_inj_x = self.injected_df['Timestamp'].values.copy()
            self.plot_inj_y = self.injected_df['SensorValue'].values.copy()
            
            if math_op == "Log(|Y|)":
                self.plot_inj_y = np.log10(np.abs(self.plot_inj_y) + 1e-9)
            elif math_op == "Log(|X|)":
                self.plot_inj_x = np.log10(np.abs(self.plot_inj_x) + 1e-9)
            elif math_op == "Derivative (dy/dx)":
                self.plot_inj_y = np.gradient(self.plot_inj_y, self.plot_inj_x)

            self.expanded_mask = self.master_mask.copy()
            self.expanded_mask[:-1] |= self.master_mask[1:]
            self.expanded_mask[1:] |= self.master_mask[:-1]
            
            visual_inj_y = np.where(self.expanded_mask, self.plot_inj_y, np.nan)
            self.graph_widget.plot(self.plot_inj_x, visual_inj_y, pen=pg.mkPen('#dc2626', width=2.5, style=Qt.PenStyle.DashLine), name="Injected Data")
        else:
            self.plot_inj_x = None
            self.plot_inj_y = None

    def apply_faults(self):
        if self.df is None: return
        self.injected_df = self.df.copy()
        
        num_faults = len(self.fault_blocks)
        if num_faults == 0:
            self.active_faults = None
            self.master_mask = np.zeros(len(self.df), dtype=bool)
            self.plot_data()
            return
            
        self.active_faults = np.zeros((num_faults, len(self.df)), dtype=bool)
        timestamps = self.df['Timestamp'].values
        
        safe_math_dict = {
            "sin": np.sin, "cos": np.cos, "tan": np.tan,
            "sec": lambda v: 1/np.cos(v), "cosec": lambda v: 1/np.sin(v), "cot": lambda v: 1/np.tan(v),
            "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
            "ln": np.log, "log": np.log10, "sqrt": np.sqrt, "exp": np.exp, "abs": np.abs,
            "pi": np.pi, "e": np.e
        }
        
        for i, block in enumerate(self.fault_blocks):
            if not block.is_active: continue
            
            f_type = block.combo.currentText()
            magnitude = block.spin_mag.value()
            start_t = block.spin_start.value()
            end_t = block.spin_end.value()
            
            if start_t > end_t:
                start_t, end_t = end_t, start_t
                block.spin_start.setValue(start_t)
                block.spin_end.setValue(end_t)
                
            start_idx = (np.abs(timestamps - start_t)).argmin()
            end_idx = (np.abs(timestamps - end_t)).argmin()
            
            self.active_faults[i, start_idx:end_idx+1] = True
            
            if f_type == "Bias":
                self.injected_df.loc[start_idx:end_idx, 'SensorValue'] += magnitude
            elif f_type == "Gain":
                self.injected_df.loc[start_idx:end_idx, 'SensorValue'] *= magnitude
            elif f_type == "Drift":
                length = end_idx - start_idx + 1
                drift_values = np.arange(length) * magnitude
                self.injected_df.loc[start_idx:end_idx, 'SensorValue'] += drift_values
            elif f_type == "Stuck":
                self.injected_df.loc[start_idx:end_idx, 'SensorValue'] = magnitude
            elif f_type == "Custom":
                raw_expr = block.input_custom.text()
                if not raw_expr: continue
                expr = self.preprocess_expression(raw_expr)
                
                y_vals = self.injected_df.loc[start_idx:end_idx, 'SensorValue'].values
                t_vals = timestamps[start_idx:end_idx+1] - timestamps[start_idx] 
                
                try:
                    with np.errstate(divide='raise', invalid='raise'):
                        result = eval(expr, {"__builtins__": {}}, {**safe_math_dict, "y": y_vals, "x": y_vals, "t": t_vals})
                    self.injected_df.loc[start_idx:end_idx, 'SensorValue'] = result
                except FloatingPointError as e:
                    QMessageBox.critical(self, "Mathematical Domain Error", f"Fault {block.id} failed:\n{e}\n\nCheck for division by zero or negative roots.")
                    self.active_faults[i, :] = False
                except Exception as e:
                    QMessageBox.critical(self, "Invalid Custom Function", f"Fault {block.id} Evaluation Error:\n{e}\n\nParsed Expression: {expr}")
                    self.active_faults[i, :] = False

        self.master_mask = self.active_faults.any(axis=0)
        self.plot_data()

    def export_csv(self):
        if self.master_mask is not None and self.master_mask.any():
            file_path, _ = QFileDialog.getSaveFileName(self, "Save Injected Data", "injected_data.csv", "CSV Files (*.csv)")
            if file_path:
                self.injected_df.to_csv(file_path, index=False)

    def update_telemetry_ui(self, status, x_val, y_val):
        math_op = self.combo_math.currentText()
        math_str = f" | Transformed: {math_op}" if math_op != "Original Signal" else ""
        
        self.lbl_telemetry.setText(
            f"Source: {self.current_filename}\n"
            f"Status: {status}{math_str}\n"
            f"------------------\n"
            f"Time:  {x_val}\n"
            f"Value: {y_val}"
        )

    def mouse_moved(self, evt):
        pos = evt[0]
        if self.graph_widget.sceneBoundingRect().contains(pos) and self.plot_x is not None:
            mousePoint = self.graph_widget.plotItem.vb.mapSceneToView(pos)
            mouse_x = mousePoint.x()

            idx = (np.abs(self.plot_x - mouse_x)).argmin()
            
            closest_x = self.plot_x[idx]
            closest_y = self.plot_y[idx]
            status_str = "Original Signal"
            
            if self.master_mask is not None and self.expanded_mask[idx]:
                closest_y = self.plot_inj_y[idx]
                
                if self.master_mask[idx] and self.active_faults is not None:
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