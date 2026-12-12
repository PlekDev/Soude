#!/usr/bin/env python3
"""
tools/decrypt_logs.py — copia legible de datos de sesión cifrados.

    python tools/decrypt_logs.py logs/P001/S2 --out /media/cifrado/revision
    python tools/decrypt_logs.py logs --out /media/cifrado/revision --eeg-csv

Descifra (con SOUDE_DATA_KEY) cada ``*.enc`` bajo la ruta dada y lo escribe
en claro en ``--out``, con la misma estructura de carpetas.  ``--eeg-csv``
regenera además eeg.csv (8 canales + estímulo) a partir de continuous.npz y
markers.csv, la copia legible que no se guarda cuando se cifra.

La copia en claro revela la contraseña y el EEG: escríbela solo en un volumen
cifrado y bórrala al terminar la revisión.  Nunca escribe dentro de la
carpeta de origen.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurolock import secure_io as sio  # noqa: E402


def export_eeg_csv(src_dir: Path, dst_dir: Path) -> bool:
    if not (sio.exists(src_dir / "continuous.npz") and sio.exists(src_dir / "markers.csv")):
        return False
    from neurolock.session_schema import load_continuous
    c = load_continuous(src_dir)
    rows = sio.read_csv(src_dir / "markers.csv")
    stim = {int(r["buffer_index"]): r for r in rows if r.get("buffer_index")}
    first = int(rows[0]["buffer_index"]) if rows and rows[0].get("buffer_index") else 0
    with open(dst_dir / "eeg.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_index", "time_s", *c["channels"], "stimulus", "is_target"])
        for i, row in enumerate(c["eeg"]):
            s = c["first_sample_index"] + i
            r = stim.get(s)
            w.writerow([s, f"{(s - first) / c['sample_rate']:.4f}", *(f"{v:.3f}" for v in row),
                        r["image_id"] if r else "", r["is_target"] if r else ""])
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("src", type=Path, help="session folder or a folder containing sessions")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eeg-csv", action="store_true")
    a = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    src, out = a.src.resolve(), a.out.resolve()
    if out == src or src in out.parents:
        print("ERROR: --out must be outside the source folder.", file=sys.stderr)
        return 2
    if sio.data_key() is None:
        print(f"ERROR: {sio.DATA_KEY_ENV} is not set.", file=sys.stderr)
        return 2
    n, dirs = 0, set()
    for enc in sorted(src.rglob("*" + sio.SUFFIX)):
        plain = enc.with_name(enc.name[:-len(sio.SUFFIX)])
        dst = out / plain.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(sio.read_bytes(plain))
        dirs.add(plain.parent)
        n += 1
    m = sum(export_eeg_csv(d, out / d.relative_to(src)) for d in sorted(dirs)) if a.eeg_csv else 0
    print(f"{n} files decrypted into {out}" + (f"; eeg.csv for {m} sessions" if a.eeg_csv else ""))
    print("Remember: this copy reveals the password and the EEG. Delete it when done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
