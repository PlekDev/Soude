"""
neurolock/ui/app.py — punto de entrada de la app de Soude (PyQt6).

La interfaz está repartida en neurolock/ui/: configuración (config), tema
(theme), estímulos (stimuli), hilos (workers), widgets, pantallas (screens/)
y la ventana principal (main_window).
"""
import logging
import os
import sys

from PyQt6.QtGui import QFontDatabase, QIcon
from PyQt6.QtWidgets import QApplication

from neurolock.ui import config
from neurolock.ui.config import ASSETS_DIR
from neurolock.ui.main_window import MainWindow
from neurolock.ui.theme import SOUDE_STYLESHEET

logger = logging.getLogger(__name__)


def main():
    if config.SOUDE_DEBUG:
        os.environ["QT_LOGGING_RULES"] = "*.debug=true"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )

    # ── Windows: set timer resolution to 1 ms ─────────────────────────────────
    # Default Windows timer granularity is 15.6 ms, which causes large scheduling
    # jitter in the stimulus timing thread.  timeBeginPeriod(1) requests 1 ms
    # resolution for the lifetime of this process.
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
        logger.info("Windows timer resolution set to 1 ms.")
    except Exception:
        pass   # Non-Windows or call not available — acceptable

    # Reuse the QApplication if a launcher (run.py) already created one —
    # constructing a second QApplication raises RuntimeError in PyQt6.
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Soude")
    _app_icon = ASSETS_DIR / "logo.png"
    if _app_icon.exists():
        app.setWindowIcon(QIcon(str(_app_icon)))
    try:
        for font_path in (ASSETS_DIR / "fonts").glob("*.ttf"):
            QFontDatabase.addApplicationFont(str(font_path))
    except Exception:
        pass
    app.setStyleSheet(SOUDE_STYLESHEET)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
