"""
tests/test_ui.py — la ventana principal sin pantalla (Qt offscreen): se
construye con el simulador, navega entre pantallas, valida la sesión del
formulario y muestra un resultado.  No corre bloques completos (eso lo cubren
test_pipeline y el ensayo).
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PyQt6.QtWidgets")
try:                                   # never the developer's .env in tests
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False
except ImportError:
    pass
from PyQt6.QtCore import QEventLoop, QTimer  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _wait(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


@pytest.fixture
def window(qapp, monkeypatch, tmp_path):
    import neurolock.data_logger as dl
    from neurolock.ui import config, main_window
    # never the developer's .env: no headset, no template, logs in tmp
    monkeypatch.setattr(config, "UNICORN_SERIAL", "")
    monkeypatch.setattr(config, "SOUDE_TEMPLATE", "")
    monkeypatch.setattr(dl, "LOG_DIR", tmp_path / "logs")
    warnings, infos = [], []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warnings.append(a[2])))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information",
                        staticmethod(lambda *a, **k: infos.append(a[2])))
    w = main_window.MainWindow()
    w.warnings, w.infos = warnings, infos
    _wait(400)                                     # engine starts after 200 ms
    yield w
    w.close()


def test_builds_and_navigates(window):
    w = window
    assert w._engine.is_running if hasattr(w._engine, "is_running") else True
    assert w._stack.currentWidget() is w._home_screen
    w._go_enrollment()
    assert w._stack.currentWidget() is w._enrollment_screen
    w._go_signal_monitor()
    assert w._stack.currentWidget() is w._signal_monitor_screen
    w._go_home()
    assert w._stack.currentWidget() is w._home_screen


def test_session_form_validation(window):
    w, h = window, window._home_screen
    h.subject_edit.setText("")
    assert w._session_from_home() is None and w.warnings          # pseudonym required
    h.subject_edit.setText("P01")
    h.session_spin.setValue(2)
    h.block_combo.setCurrentText("genuine")
    assert w._session_from_home() == {"subject_id": "P01", "session_number": 2,
                                      "block_type": "genuine", "impostor_id": None}
    h.block_combo.setCurrentText("impostor_naive")
    s = w._session_from_home()                                     # the participant sits it
    assert s["block_type"] == "impostor_naive" and s["impostor_id"] is None
    assert w.infos                                                 # planned instruction shown
    h.impostor_edit.setText("P01")                                 # same person: rejected
    n = len(w.warnings)
    assert w._session_from_home() is None and len(w.warnings) == n + 1


def test_enrollment_selection(window):
    e = window._enrollment_screen
    got = []
    e.sig_confirmed.connect(got.append)
    for i in (3, 7, 11):
        e._toggle(i)
    e._confirm()
    assert got and sorted(got[0]) == [3, 7, 11]
    e.reset()
    assert not e._selected


def test_result_screen(window):
    from neurolock.signal_processing import AuthResult
    r = AuthResult(granted=True, target_peak_uv=4.0, nontarget_peak_uv=0.5, snr_db=6.0,
                   message="ok", delta_uv=3.5, method="sprt+id", log_lr=4.8,
                   id_score=2.0, id_threshold=1.0, n_evidence_epochs=6, n_epochs_seen=30)
    window._result_screen.show_result(r)
    window._stack.setCurrentWidget(window._result_screen)
    assert window._stack.currentWidget() is window._result_screen


def test_debug_viewer_opens_a_session(qapp, tmp_path):
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "analysis"))
    sys.path.insert(0, str(root))
    from simulate_cohort import run_cohort
    from tools.debug_viewer.window import DebugViewer
    from neurolock.session_schema import find_sessions
    run_cohort(1, tmp_path, seed=2, defect_rate=0.0, n_genuine=1, verbose=False)
    session = find_sessions(tmp_path, block_type="genuine")[0]
    w = DebugViewer(initial_session=session)
    _wait(300)
    assert w._session is not None and len(w._session.markers) == 100
    w.close()
