from PyQt6.QtWidgets import (QDoubleSpinBox, QComboBox, QFrame, 
                             QSizePolicy, QVBoxLayout, QHBoxLayout, 
                             QLabel, QPushButton, QLineEdit)

class NoScrollSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore() 

class NoScrollComboBox(QComboBox):
    def wheelEvent(self, event):
        event.ignore()

class FaultBlock(QFrame):
    def __init__(self, fault_id, min_t, max_t, step, remove_callback, update_callback):
        super().__init__()
        self.id = fault_id
        self.remove_callback = remove_callback
        self.update_callback = update_callback
        
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("QFrame { border: 1px solid #cbd5e1; border-radius: 6px; background-color: #f1f5f9; padding: 4px; margin-bottom: 4px; }")
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        
        self.lbl_title = QLabel(f"FAULT {self.id}")
        self.lbl_title.setStyleSheet("border: none; font-weight: 800; color: #1e293b; font-size: 12px; margin: 0px; background: transparent;")
        layout.addWidget(self.lbl_title)
        
        self.combo = NoScrollComboBox()
        self.combo.addItems(["Bias", "Gain", "Drift", "Stuck", "Custom"])
        layout.addWidget(self.combo)
        
        self.spin_mag = NoScrollSpinBox()
        self.spin_mag.setRange(-10000.0, 10000.0)
        self.spin_mag.setValue(2.0)
        
        self.input_custom = QLineEdit()
        self.input_custom.setPlaceholderText("e.g. x + 5*sin(t)")
        self.input_custom.setVisible(False)
        
        self.combo.currentTextChanged.connect(self.toggle_inputs)
        
        layout.addWidget(self.spin_mag)
        layout.addWidget(self.input_custom)
        
        time_layout = QHBoxLayout()
        self.spin_start = NoScrollSpinBox()
        self.spin_end = NoScrollSpinBox()
        for spin in (self.spin_start, self.spin_end):
            spin.setRange(min_t, max_t)
            spin.setSingleStep(step)
            spin.setSuffix(" s")
        
        time_span = max_t - min_t
        self.spin_start.setValue(min_t + (time_span * 0.4))
        self.spin_end.setValue(min_t + (time_span * 0.6))
        
        start_lyt = QVBoxLayout(); start_lyt.addWidget(QLabel("Start:")); start_lyt.addWidget(self.spin_start)
        end_lyt = QVBoxLayout(); end_lyt.addWidget(QLabel("End:")); end_lyt.addWidget(self.spin_end)
        time_layout.addLayout(start_lyt)
        time_layout.addLayout(end_lyt)
        layout.addLayout(time_layout)
        
        # Action Buttons for Per-Fault Control
        action_layout = QHBoxLayout()
        action_layout.setSpacing(4)
        
        self.btn_inject = QPushButton("⚡ Inject")
        self.btn_inject.setStyleSheet("background-color: #ea580c; font-size: 11px; padding: 4px;")
        self.btn_inject.clicked.connect(self.inject_fault)
        
        self.btn_remove = QPushButton("✖ Remove")
        self.btn_remove.setStyleSheet("background-color: #ef4444; font-size: 11px; padding: 4px;")
        self.btn_remove.clicked.connect(lambda: self.remove_callback(self))
        
        self.btn_undo = QPushButton("↶ Undo")
        self.btn_undo.setStyleSheet("background-color: #475569; font-size: 11px; padding: 4px;")
        self.btn_undo.clicked.connect(self.undo)
        
        self.btn_redo = QPushButton("↷ Redo")
        self.btn_redo.setStyleSheet("background-color: #475569; font-size: 11px; padding: 4px;")
        self.btn_redo.clicked.connect(self.redo)
        
        action_layout.addWidget(self.btn_inject)
        action_layout.addWidget(self.btn_remove)
        action_layout.addWidget(self.btn_undo)
        action_layout.addWidget(self.btn_redo)
        layout.addLayout(action_layout)

        # State History Initialization
        self.is_active = False
        self.history = []
        self.history_index = -1
        self.save_state() 
        self.update_history_buttons()

    def toggle_inputs(self, text):
        self.input_custom.setVisible(text == "Custom")
        self.spin_mag.setVisible(text != "Custom")
        
    def get_current_state(self):
        return {
            'type': self.combo.currentText(),
            'mag': self.spin_mag.value(),
            'start': self.spin_start.value(),
            'end': self.spin_end.value(),
            'custom': self.input_custom.text(),
            'active': self.is_active
        }
        
    def restore_state(self, state):
        self.combo.setCurrentText(state['type'])
        self.spin_mag.setValue(state['mag'])
        self.spin_start.setValue(state['start'])
        self.spin_end.setValue(state['end'])
        self.input_custom.setText(state['custom'])
        self.is_active = state['active']

    def save_state(self):
        state = self.get_current_state()
        self.history = self.history[:self.history_index + 1]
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