APP_STYLESHEET = """
    QMainWindow { background-color: #f8fafc; }
    QLabel { font-family: 'Segoe UI', Arial, sans-serif; color: #334155; font-weight: 600; font-size: 11px; text-transform: uppercase; margin-top: 6px; }
    QPushButton { background-color: #0f172a; color: white; border: none; padding: 8px 12px; border-radius: 6px; font-family: 'Segoe UI', Arial; font-weight: bold; font-size: 13px; margin-top: 4px; }
    QPushButton:hover { background-color: #1e293b; }
    QPushButton:disabled { background-color: #cbd5e1; color: #94a3b8; }
    QComboBox { background-color: white; border: 1px solid #cbd5e1; border-radius: 6px; padding: 4px; font-family: 'Segoe UI', Arial; font-size: 13px; color: #0f172a; }
    QComboBox QAbstractItemView { background-color: white; color: #0f172a; selection-background-color: #2563eb; selection-color: white; outline: none; }
    QDoubleSpinBox, QLineEdit { background-color: white; border: 1px solid #cbd5e1; border-radius: 6px; padding-left: 8px; padding-right: 25px; min-height: 24px; font-family: 'Segoe UI', Arial; font-size: 13px; color: #0f172a; }
    QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 24px; }
    QScrollArea { border: none; background-color: transparent; }
    QSplitter::handle { background-color: #cbd5e1; margin: 0px 4px; border-radius: 2px; }
"""