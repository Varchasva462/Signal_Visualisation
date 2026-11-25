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
"""
