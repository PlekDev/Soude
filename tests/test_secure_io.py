"""tests/test_secure_io.py — datos de sesión cifrados en reposo."""
import numpy as np
import pytest

from neurolock import secure_io as sio
from neurolock.biometrics import generate_key


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(sio.DATA_KEY_ENV, generate_key())


def test_roundtrip_all_formats_encrypted(tmp_path, key):
    sio.write_json(tmp_path / "session.json", {"subject_id": "P001"})
    sio.write_csv(tmp_path / "markers.csv", ["image_id", "is_target"], [{"image_id": 3, "is_target": 1}])
    sio.save_npz(tmp_path / "epochs.npz", raw_0000=np.arange(6.0).reshape(2, 3))
    assert not (tmp_path / "markers.csv").exists() and (tmp_path / "markers.csv.enc").exists()
    for f in tmp_path.iterdir():
        assert b"P001" not in f.read_bytes() and b"is_target" not in f.read_bytes()
    assert sio.read_json(tmp_path / "session.json") == {"subject_id": "P001"}
    assert sio.read_csv(tmp_path / "markers.csv") == [{"image_id": "3", "is_target": "1"}]
    assert np.array_equal(sio.load_npz(tmp_path / "epochs.npz")["raw_0000"],
                          np.arange(6.0).reshape(2, 3))
    sio.append_csv(tmp_path / "markers.csv", ["image_id", "is_target"], [{"image_id": 5, "is_target": 0}])
    assert len(sio.read_csv(tmp_path / "markers.csv")) == 2
    sub = tmp_path / "x" / "y"
    sio.write_json(sub / "session.json", {})
    assert sio.find_dirs(tmp_path, "session.json") == [tmp_path, sub]


def test_wrong_key_tamper_swap_and_missing_key(tmp_path, key, monkeypatch):
    sio.write_text(tmp_path / "a.txt", "hello")
    sio.write_text(tmp_path / "b.txt", "world")
    enc = tmp_path / "a.txt.enc"
    blob = bytearray(enc.read_bytes())
    blob[-1] ^= 1
    enc.write_bytes(bytes(blob))
    with pytest.raises(ValueError, match="could not be decrypted"):
        sio.read_text(tmp_path / "a.txt")
    (tmp_path / "b.txt.enc").rename(tmp_path / "c.txt.enc")             # renamed file
    with pytest.raises(ValueError, match="another file"):
        sio.read_text(tmp_path / "c.txt")
    monkeypatch.setenv(sio.DATA_KEY_ENV, generate_key())
    sio.write_text(tmp_path / "d.txt", "x")
    monkeypatch.setenv(sio.DATA_KEY_ENV, generate_key())
    with pytest.raises(ValueError, match="could not be decrypted"):
        sio.read_text(tmp_path / "d.txt")
    monkeypatch.delenv(sio.DATA_KEY_ENV)
    with pytest.raises(RuntimeError, match="SOUDE_DATA_KEY"):
        sio.read_text(tmp_path / "d.txt")


def test_plaintext_without_key_and_no_duplicates(tmp_path, monkeypatch):
    monkeypatch.delenv(sio.DATA_KEY_ENV, raising=False)
    sio.write_text(tmp_path / "s.txt", "plain")
    assert (tmp_path / "s.txt").read_text() == "plain"
    monkeypatch.setenv(sio.DATA_KEY_ENV, generate_key())
    sio.write_text(tmp_path / "s.txt", "secret")                         # replaces the plain copy
    assert not (tmp_path / "s.txt").exists() and sio.read_text(tmp_path / "s.txt") == "secret"


def test_live_session_encrypted_end_to_end(tmp_path, key):
    """A real logged block (simulator) is written encrypted and reanalyzed
    identically; the study console reads it."""
    from neurolock.brain_engine import BrainEngine, MockUnicorn
    from neurolock.data_logger import SessionLogger
    from neurolock.enrollment import run_enrollment_block
    from neurolock import study
    from neurolock.session_schema import find_sessions, load_session
    eng = BrainEngine(device=MockUnicorn())
    eng.start()
    try:
        eng.wait_for_signal()
        log = SessionLogger("P001", 1, "enrollment", log_dir=tmp_path)
        run_enrollment_block(eng, [3, 11, 17], session_logger=log)
    finally:
        eng.stop()
    d = find_sessions(tmp_path)[0]
    names = sorted(p.name for p in d.iterdir())
    assert all(n.endswith(".enc") for n in names) and "eeg.csv" not in names
    assert (tmp_path / "index.csv.enc").exists()
    meta, rows, raws = load_session(d)
    assert meta["encrypted"] is True and len(rows) == 100 and raws
    assert study.session_status(tmp_path, "P001", 1).blocks[0].block_type == "enrollment"
    raw = b"".join(p.read_bytes() for p in d.iterdir())
    assert b"is_target" not in raw and b"P001" not in raw
