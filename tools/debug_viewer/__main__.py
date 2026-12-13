"""
debug_viewer.py — Soude Session Replay Debugger
Loads any saved log session and shows:
  • Scrollable stimulus timeline with ISI analysis
  • Per-epoch inspector (click any event to inspect its 800 ms epoch)
  • ERP grand averages (target vs non-target)
  • Marker table with all event metadata
  • Timing stats / ISI histogram

Usage:
    python tools/debug_viewer                  # opens with session picker
    python tools/debug_viewer logs/20260425_122001  # load specific session
"""
import logging
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PyQt6.QtWidgets import QApplication  # noqa: E402

from neurolock.data_logger import LOG_DIR as LOGS_DIR  # noqa: E402
from tools.debug_viewer.window import DebugViewer  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")


def main() -> None:
    initial: Optional[Path] = None
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        if p.exists():
            initial = p
        else:
            initial = LOGS_DIR / sys.argv[1]

    app = QApplication(sys.argv)
    app.setApplicationName("Soude Debug Viewer")
    win = DebugViewer(initial_session=initial)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
