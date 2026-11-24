import sys
from PyQt6.QtWidgets import QApplication
from main_window import FaultInjectorGUI

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FaultInjectorGUI()
    window.show()
    sys.exit(app.exec())