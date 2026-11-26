from PyQt6.QtGui import QColor, QPalette


def apply_light_palette(app_or_widget):
    """Force a consistent light Fusion palette regardless of OS Dark Mode."""
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#f8fafc"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#0f172a"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#f1f5f9"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#0f172a"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#0f172a"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#e2e8f0"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#0f172a"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#2563eb"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app_or_widget.setPalette(palette)


APP_STYLESHEET = """
    QMainWindow, QDialog { background-color: #f8fafc; color: #0f172a; }
    QLabel { font-family: 'Segoe UI', Arial, sans-serif; color: #334155; font-weight: 600; font-size: 11px; text-transform: uppercase; margin-top: 2px; background: transparent; }
    QPushButton { background-color: #0f172a; color: white; border: none; padding: 7px 10px; border-radius: 6px; font-family: 'Segoe UI', Arial; font-weight: bold; font-size: 12px; margin-top: 2px; }
    QPushButton:hover { background-color: #1e293b; }
    QPushButton:disabled { background-color: #cbd5e1; color: #94a3b8; }
    QComboBox { background-color: white; border: 1px solid #cbd5e1; border-radius: 6px; padding: 4px 6px; font-family: 'Segoe UI', Arial; font-size: 12px; color: #0f172a; min-height: 24px; }
    QComboBox QAbstractItemView { background-color: white; color: #0f172a; selection-background-color: #2563eb; selection-color: white; outline: none; }
    QDoubleSpinBox, QSpinBox, QLineEdit { background-color: white; border: 1px solid #cbd5e1; border-radius: 6px; padding-left: 6px; padding-right: 6px; min-height: 24px; font-family: 'Segoe UI', Arial; font-size: 12px; color: #0f172a; }
    QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 18px; }

    QScrollArea { border: none; background-color: #f8fafc; }
    QScrollArea > QWidget > QWidget { background-color: #f8fafc; }
    QWidget#scrollContainer { background-color: #f8fafc; }

    QScrollBar:vertical { background: #e2e8f0; width: 10px; margin: 2px; border-radius: 5px; }
    QScrollBar::handle:vertical { background: #94a3b8; min-height: 28px; border-radius: 5px; }
    QScrollBar::handle:vertical:hover { background: #64748b; }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }

    QSplitter::handle { background-color: #cbd5e1; margin: 0px 4px; border-radius: 2px; }

    QTabWidget::pane { border: 1px solid #cbd5e1; border-radius: 8px; background-color: #f8fafc; padding: 4px; }
    QTabBar::tab { background-color: #e2e8f0; color: #475569; padding: 7px 14px; border-top-left-radius: 6px; border-top-right-radius: 6px; font-family: 'Segoe UI', Arial; font-weight: 700; font-size: 12px; margin-right: 4px; }
    QTabBar::tab:selected { background-color: #0f172a; color: #ffffff; }

    QFrame#aiSectionCard { border: 1px solid #cbd5e1; border-radius: 8px; background-color: #ffffff; }
    QLabel#sectionHeader { font-family: 'Segoe UI', Arial, sans-serif; font-size: 11px; font-weight: 800; color: #0f172a; text-transform: uppercase; margin-top: 0px; margin-bottom: 2px; background: transparent; }

    QCheckBox { font-family: 'Segoe UI', Arial; font-size: 12px; color: #334155; font-weight: 600; spacing: 6px; background: transparent; }
    QCheckBox::indicator { width: 15px; height: 15px; border: 1px solid #94a3b8; border-radius: 4px; background-color: #ffffff; }
    QCheckBox::indicator:checked { background-color: #2563eb; border-color: #2563eb; }

    QTextEdit#aiConsole { background-color: #0f172a; color: #e2e8f0; border: 2px solid #1e293b; border-radius: 8px; padding: 8px; font-family: 'Consolas', monospace; font-size: 12px; }

    QSlider::groove:horizontal { border: 1px solid #cbd5e1; height: 6px; background: #e2e8f0; border-radius: 3px; }
    QSlider::handle:horizontal { background: #2563eb; border: 1px solid #1d4ed8; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
    QSlider::sub-page:horizontal { background: #60a5fa; border-radius: 3px; }
"""
