"""
secure_io.py — archivos de sesión cifrados en reposo (docs/SECURITY.md §4.2).

Con ``SOUDE_DATA_KEY`` definida, cada archivo de datos (session.json,
markers.csv, epochs.npz, continuous.npz, summary.txt, index.csv, plan.json,
incidents.csv, grabaciones del monitor) se escribe como ``<nombre>.enc``:

    SOUDEENC | len cabecera (2 B) | cabecera JSON | nonce (12 B) | AES-256-GCM

La cabecera ({"file": <nombre>, "v": 1}) va autenticada: un archivo
renombrado o manipulado no se descifra.  Los lectores piden el nombre normal y
este módulo abre el archivo en claro o el ``.enc``, así que el análisis no
cambia.  Las copias legibles (eeg.csv) no se escriben cuando se cifra; para
revisar datos, ``tools/decrypt_logs.py`` exporta una copia en claro a otra
carpeta.

Sin ``SOUDE_DATA_KEY`` se escribe en claro (desarrollo y simulación) y se
avisa una vez.  La clave es distinta de la de plantillas (dominios separados,
SECURITY.md §4.1).  **Perder la clave es perder los datos**: guárdala en dos
lugares seguros fuera del equipo (ver SECURITY.md).
"""
from __future__ import annotations

import base64
import csv
import io
import json
import logging
import os
import struct
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

logger = logging.getLogger(__name__)

DATA_KEY_ENV = "SOUDE_DATA_KEY"
SUFFIX = ".enc"
_MAGIC = b"SOUDEENC"
_VERSION = 1
_warned = False


def data_key() -> Optional[bytes]:
    """La clave de datos, o None si no está definida (se escribe en claro)."""
    raw = os.environ.get(DATA_KEY_ENV, "").strip()
    if not raw:
        return None
    key = base64.urlsafe_b64decode(raw)
    if len(key) != 32:
        raise ValueError(f"{DATA_KEY_ENV} must decode to 32 bytes, got {len(key)}")
    return key


def encrypting() -> bool:
    return data_key() is not None


def _enc_path(path: Path) -> Path:
    return path.with_name(path.name + SUFFIX)


def exists(path: str | Path) -> bool:
    path = Path(path)
    return path.exists() or _enc_path(path).exists()


def write_bytes(path: str | Path, data: bytes) -> Path:
    """Escribe ``data`` cifrado (si hay clave) o en claro; atómico.  Devuelve
    la ruta escrita."""
    global _warned
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = data_key()
    if key is None:
        if not _warned:
            logger.warning("%s not set: session data are written UNENCRYPTED", DATA_KEY_ENV)
            _warned = True
        target, blob = path, data
    else:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        hdr = json.dumps({"file": path.name, "v": _VERSION}, sort_keys=True).encode("utf-8")
        nonce = os.urandom(12)
        blob = _MAGIC + struct.pack(">H", len(hdr)) + hdr + nonce + \
            AESGCM(key).encrypt(nonce, data, hdr)
        target = _enc_path(path)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, target)
    other = path if target != path else _enc_path(path)
    if other.exists():                 # never leave two versions of the same file
        other.unlink()
    return target


def read_bytes(path: str | Path) -> bytes:
    path = Path(path)
    if path.exists():
        return path.read_bytes()
    enc = _enc_path(path)
    if not enc.exists():
        raise FileNotFoundError(path)
    blob = enc.read_bytes()
    if not blob.startswith(_MAGIC):
        raise ValueError(f"{enc} is not a Soude encrypted file")
    key = data_key()
    if key is None:
        raise RuntimeError(f"{enc} is encrypted: set {DATA_KEY_ENV} to read it")
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    off = len(_MAGIC)
    (hlen,) = struct.unpack(">H", blob[off:off + 2])
    hdr = blob[off + 2:off + 2 + hlen]
    off += 2 + hlen
    if json.loads(hdr).get("file") != path.name:
        raise ValueError(f"{enc}: header names another file (renamed or swapped)")
    try:
        return AESGCM(key).decrypt(blob[off:off + 12], blob[off + 12:], hdr)
    except InvalidTag:
        raise ValueError(f"{enc} could not be decrypted (wrong key or tampered file)") from None


# ── Formatos ──────────────────────────────────────────────────────────────────
def read_text(path: str | Path) -> str:
    return read_bytes(path).decode("utf-8")


def write_text(path: str | Path, text: str) -> Path:
    return write_bytes(path, text.encode("utf-8"))


def read_json(path: str | Path):
    return json.loads(read_text(path))


def write_json(path: str | Path, obj, indent: int = 2) -> Path:
    return write_text(path, json.dumps(obj, indent=indent))


def read_csv(path: str | Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(read_text(path), newline="")))


def write_csv(path: str | Path, fields: list[str], rows: Iterable[dict]) -> Path:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return write_text(path, buf.getvalue())


def append_csv(path: str | Path, fields: list[str], rows: Iterable[dict]) -> Path:
    """Agrega filas (lee, agrega, reescribe: los archivos cifrados no admiten
    escritura incremental; son tablas pequeñas)."""
    old = read_csv(path) if exists(path) else []
    return write_csv(path, fields, old + list(rows))


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(read_bytes(path)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save_npz(path: str | Path, **arrays) -> Path:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return write_bytes(path, buf.getvalue())


def find_dirs(root: str | Path, name: str) -> list[Path]:
    """Carpetas bajo ``root`` que contienen ``name`` en claro o cifrado."""
    root = Path(root)
    return sorted({p.parent for p in root.rglob(name)} |
                  {p.parent for p in root.rglob(name + SUFFIX)})
