import sys
from PyQt6.QtWidgets import QApplication
from main_window import FaultInjectorGUI
from styles import apply_light_palette

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    apply_light_palette(app)
    window = FaultInjectorGUI()
    window.show()
    sys.exit(app.exec())
