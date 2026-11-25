from typing import Any, Dict

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
)


class NoScrollSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class NoScrollComboBox(QComboBox):
    def wheelEvent(self, event):
        event.ignore()


class SmartConsoleTextEdit(QTextEdit):
    """Passes wheel events to parent scroll area when console has no overflow."""

    def wheelEvent(self, event):
        sb = self.verticalScrollBar()
        if sb.maximum() == 0:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if (delta > 0 and sb.value() == sb.minimum()) or (
            delta < 0 and sb.value() == sb.maximum()
        ):
            event.ignore()
            return
        super().wheelEvent(event)


class FaultBlock(QFrame):
    def __init__(self, fault_id, min_t, max_t, step, remove_callback, update_callback):
        super().__init__()
        self.id = fault_id
        self.remove_callback = remove_callback
        self.update_callback = update_callback

        self.setObjectName("faultCard")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            "QFrame#faultCard { border: 1px solid #cbd5e1; border-radius: 6px; "
            "background-color: #f1f5f9; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(5)

        self.lbl_title = QLabel(f"FAULT {self.id}")
        self.lbl_title.setStyleSheet(
            "border: none; font-weight: 800; color: #1e293b; "
            "font-size: 12px; margin: 0px; background: transparent;"
        )
        layout.addWidget(self.lbl_title)

        self.combo = NoScrollComboBox()
        self.combo.addItems(["Bias", "Gain", "Drift", "Stuck", "Custom"])
        layout.addWidget(self.combo)

        self.spin_mag = NoScrollSpinBox()
        self.spin_mag.setRange(-10000.0, 10000.0)
        self.spin_mag.setDecimals(4)
        self.spin_mag.setValue(2.0)

        self.input_custom = QLineEdit()
        self.input_custom.setPlaceholderText("e.g. x + 5*sin(t) or where(t<1, 2*sin(t), tan(t))")
        self.input_custom.setMinimumWidth(0)
        self.input_custom.setVisible(False)

        self.combo.currentTextChanged.connect(self.toggle_inputs)

        layout.addWidget(self.spin_mag)
        layout.addWidget(self.input_custom)

        time_layout = QHBoxLayout()
        time_layout.setSpacing(6)
        self.spin_start = NoScrollSpinBox()
        self.spin_end = NoScrollSpinBox()
        for spin in (self.spin_start, self.spin_end):
            spin.setRange(min_t, max_t)
            spin.setDecimals(3)
            spin.setSingleStep(step)
            spin.setSuffix(" s")
            spin.setMinimumWidth(0)
            spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        time_span = max_t - min_t
        self.spin_start.setValue(min_t + (time_span * 0.4))
        self.spin_end.setValue(min_t + (time_span * 0.6))

        start_lyt = QVBoxLayout()
        start_lyt.setSpacing(2)
        start_lyt.addWidget(QLabel("Start:"))
        start_lyt.addWidget(self.spin_start)
        end_lyt = QVBoxLayout()
        end_lyt.setSpacing(2)
        end_lyt.addWidget(QLabel("End:"))
        end_lyt.addWidget(self.spin_end)
        time_layout.addLayout(start_lyt, stretch=1)
        time_layout.addLayout(end_lyt, stretch=1)
        layout.addLayout(time_layout)

        action_layout = QHBoxLayout()
        action_layout.setSpacing(4)

        self.btn_inject = QPushButton("⚡ Inject")
        self.btn_inject.setMinimumWidth(0)
        self.btn_inject.setStyleSheet("background-color: #ea580c; font-size: 11px; padding: 4px;")
        self.btn_inject.clicked.connect(self.inject_fault)

        self.btn_remove = QPushButton("✖ Remove")
        self.btn_remove.setMinimumWidth(0)
        self.btn_remove.setStyleSheet("background-color: #ef4444; font-size: 11px; padding: 4px;")
        self.btn_remove.clicked.connect(lambda: self.remove_callback(self))

        self.btn_undo = QPushButton("↶ Undo")
        self.btn_undo.setMinimumWidth(0)
        self.btn_undo.setStyleSheet("background-color: #475569; font-size: 11px; padding: 4px;")
        self.btn_undo.clicked.connect(self.undo)

        self.btn_redo = QPushButton("↷ Redo")
        self.btn_redo.setMinimumWidth(0)
        self.btn_redo.setStyleSheet("background-color: #475569; font-size: 11px; padding: 4px;")
        self.btn_redo.clicked.connect(self.redo)

        action_layout.addWidget(self.btn_inject, stretch=1)
        action_layout.addWidget(self.btn_remove, stretch=1)
        action_layout.addWidget(self.btn_undo, stretch=1)
        action_layout.addWidget(self.btn_redo, stretch=1)
        layout.addLayout(action_layout)

        self.is_active = False
        self.history = []
        self.history_index = -1
        self.save_state()
        self.update_history_buttons()

    def toggle_inputs(self, text):
        is_custom = text == "Custom"
        self.input_custom.setVisible(is_custom)
        self.spin_mag.setVisible(not is_custom)

    def get_current_state(self):
        return {
            "type": self.combo.currentText(),
            "mag": self.spin_mag.value(),
            "start": self.spin_start.value(),
            "end": self.spin_end.value(),
            "custom": self.input_custom.text(),
            "active": self.is_active,
        }

    def restore_state(self, state):
        self.combo.setCurrentText(state["type"])
        self.spin_mag.setValue(state["mag"])
        self.spin_start.setValue(state["start"])
        self.spin_end.setValue(state["end"])
        self.input_custom.setText(state["custom"])
        self.is_active = state["active"]
        self.toggle_inputs(state["type"])

    def set_parameters(
        self,
        f_type: str,
        magnitude: float,
        start_t: float,
        end_t: float,
        custom_expr: str = "",
        active: bool = True,
        record_history: bool = True,
    ):
        self.combo.setCurrentText(f_type)
        self.spin_mag.setValue(float(magnitude))
        self.spin_start.setValue(float(start_t))
        self.spin_end.setValue(float(end_t))
        self.input_custom.setText(custom_expr or "")
        self.toggle_inputs(f_type)
        self.is_active = active
        if record_history:
            self.save_state()

    def to_spec(self) -> Dict[str, Any]:
        ftype = self.combo.currentText()
        return {
            "fault_id": self.id,
            "type": ftype,
            "magnitude": float(self.spin_mag.value()) if ftype != "Custom" else 0.0,
            "custom_expression": self.input_custom.text().strip() if ftype == "Custom" else None,
            "start_time": float(self.spin_start.value()),
            "end_time": float(self.spin_end.value()),
            "active": bool(self.is_active),
        }

    def save_state(self):
        state = self.get_current_state()
        self.history = self.history[: self.history_index + 1]
        self.history.append(state)
        self.history_index += 1
        self.update_history_buttons()

    def update_history_buttons(self):
        self.btn_undo.setEnabled(self.history_index > 0)
        self.btn_redo.setEnabled(self.history_index < len(self.history) - 1)

    def inject_fault(self):
        self.is_active = True
        self.save_state()
        self.update_callback()

    def undo(self):
        if self.history_index > 0:
            self.history_index -= 1
            self.restore_state(self.history[self.history_index])
            self.update_history_buttons()
            self.update_callback()

    def redo(self):
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
            self.restore_state(self.history[self.history_index])
            self.update_history_buttons()
            self.update_callback()


class CSVColumnMapperDialog(QDialog):
    """Smart CSV Schema Mapper dialog for non-standard column names or ISO datetimes."""

    def __init__(self, inspection_info: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Smart CSV Schema Mapper")
        self.resize(620, 420)

        layout = QVBoxLayout(self)
        hint = QLabel(
            f"File: {inspection_info['filename']} — non-standard headers detected. "
            "Verify the Time and Sensor Value columns below:"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("text-transform: none; font-size: 12px; color: #1e293b;")
        layout.addWidget(hint)

        selectors = QHBoxLayout()
        t_box = QVBoxLayout()
        t_box.addWidget(QLabel("Time Column (numeric or ISO datetime):"))
        self.combo_time = NoScrollComboBox()
        self.combo_time.addItems(inspection_info["time_options"])
        if inspection_info["suggested_time"] in inspection_info["time_options"]:
            self.combo_time.setCurrentText(inspection_info["suggested_time"])
        t_box.addWidget(self.combo_time)

        v_box = QVBoxLayout()
        v_box.addWidget(QLabel("Sensor Value Column:"))
        self.combo_value = NoScrollComboBox()
        self.combo_value.addItems(inspection_info["value_options"])
        if inspection_info["suggested_value"] in inspection_info["value_options"]:
            self.combo_value.setCurrentText(inspection_info["suggested_value"])
        v_box.addWidget(self.combo_value)

        selectors.addLayout(t_box)
        selectors.addLayout(v_box)
        layout.addLayout(selectors)

        layout.addWidget(QLabel("CSV Preview (First 5 Rows):"))
        cols = inspection_info["columns"]
        rows = inspection_info["preview_rows"]
        table = QTableWidget(len(rows), len(cols))
        table.setHorizontalHeaderLabels(cols)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for r_idx, row in enumerate(rows):
            for c_idx, col in enumerate(cols):
                table.setItem(r_idx, c_idx, QTableWidgetItem(str(row.get(col, ""))))
        table.resizeColumnsToContents()
        layout.addWidget(table)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_mapping(self):
        return self.combo_time.currentText(), self.combo_value.currentText()
