#!/usr/bin/env python3
"""
tools/reorganize_logs.py — pasa sesiones con session.json guardadas en la
estructura plana (logs/<id>/) a logs/<sujeto>/S<n>/<YYYYmmdd_HHMMSS>_<tipo>/
y reconstruye logs/index.csv.

Por defecto solo MUESTRA lo que haría; --apply mueve las carpetas (no copia
ni borra datos).  Sesiones del formato anterior (sin session.json) no se tocan.

    python tools/reorganize_logs.py              # vista previa
    python tools/reorganize_logs.py --apply
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurolock.data_logger import INDEX_FIELDS, LOG_DIR  # noqa: E402
from neurolock.session_schema import find_sessions  # noqa: E402


def target_for(meta: dict) -> Path:
    started = datetime.fromisoformat(meta["started_at"]).astimezone()   # local time
    return (Path(meta["subject_id"]) / f"S{meta['session_number']}" /
            f"{started:%Y%m%d_%H%M%S}_{meta['block_type']}")


def rebuild_index(root: Path) -> int:
    rows = []
    for d in find_sessions(root):
        meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
        rows.append({"session_id": meta["session_id"], "subject_id": meta["subject_id"],
                     "session_number": meta["session_number"],
                     "block_type": meta["block_type"], "started_at": meta["started_at"],
                     "quality": meta["quality"]["verdict"],
                     "decision": meta["result"]["decision"],
                     "method": meta["result"].get("method", ""),
                     "path": d.relative_to(root).as_posix()})
    rows.sort(key=lambda r: r["started_at"])
    with open(root / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--logs-dir", type=Path, default=LOG_DIR)
    ap.add_argument("--apply", action="store_true", help="mover de verdad")
    args = ap.parse_args()
    root = args.logs_dir
    moves = []
    for d in find_sessions(root):
        if len(d.relative_to(root).parts) != 1:
            continue                                   # ya está en la estructura nueva
        meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
        dst = root / target_for(meta)
        n = 2
        while dst.exists():
            dst = dst.with_name(f"{target_for(meta).name}_{n}")
            n += 1
        moves.append((d, dst))
    for src, dst in moves:
        print(f"{'mv' if args.apply else 'would move'}  {src.relative_to(root)}  ->  "
              f"{dst.relative_to(root)}")
        if args.apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
    if not moves:
        print("Nothing to move.")
    if args.apply:
        print(f"index.csv rebuilt: {rebuild_index(root)} sessions")
    elif moves:
        print("\nPreview only. Run with --apply to move them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
