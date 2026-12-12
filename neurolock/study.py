"""
study.py — protocolo del estudio (docs/ProtocoloSoude.md §4, §6, Anexo C) para
el experimentador: plan de bloques, estado, validación y hoja de registro.

    plan        orden aleatorizado de bloques por participante y sesión (§4.4)
                y condición del bloque de impostor ingenuo (§4.3: atender 3
                símbolos distintos a la contraseña, o ninguno).  Se sortea UNA
                vez y se guarda (logs/<sujeto>/S<n>/plan.json): repetir la
                consulta no vuelve a sortear.
    estado      bloques registrados por tipo (válidos = pasaron la compuerta)
                y qué bloque toca a continuación.
    validación  antes de grabar: combinación sesión/tipo, sesión anterior
                completa, separación entre sesiones (24 h – 14 días), sesión
                ya completa, orden del plan.  Errores = no grabar;
                avisos = se puede grabar, pero es una desviación del protocolo.
    incidencias logs/<sujeto>/S<n>/incidents.csv (malestar, ajustes, pausas…).

plan.json e incidents.csv viven junto a los datos (logs/, fuera de git).
plan.json no contiene la contraseña, solo qué símbolos NO objetivo atender.
"""
from __future__ import annotations

import csv
import json
import random
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Sequence

from neurolock.session_schema import find_sessions, utc_now

# Protocolo (†: confirmar antes del envío al comité)
PROTOCOL: dict[int, dict[str, int]] = {
    1: {"enrollment": 4},
    2: {"genuine": 2, "impostor_naive": 1},
    3: {"genuine": 2, "impostor_naive": 1},
}
MIN_GAP = timedelta(hours=24)
MAX_GAP = timedelta(days=14)
MAX_FAILED_BLOCKS = 2        # gate failures in a session before suggesting to reschedule
N_IMAGES = 20


def _session_dir(root: Path, subject: str, session: int) -> Path:
    return Path(root) / subject / f"S{session}"


def _parse(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# ── Plan ──────────────────────────────────────────────────────────────────────
@dataclass
class SessionPlan:
    subject_id: str
    session_number: int
    order: list[str]                         # block types in the order to record
    naive_condition: Optional[str] = None    # "other3" | "none" (S2/S3)
    naive_symbols: list[int] = field(default_factory=list)   # for "other3"
    created_at: str = ""

    def naive_instruction(self) -> str:
        if self.naive_condition == "other3":
            return ("Impostor block: attend to symbols " +
                    ", ".join(str(i) for i in self.naive_symbols) +
                    " (not the password). Explain it beforehand; no deception.")
        if self.naive_condition == "none":
            return ("Impostor block: do not attend to any symbol in particular; just watch. "
                    "Explain it beforehand; no deception.")
        return ""


def get_plan(root: str | Path, subject: str, session: int,
             password_ids: Optional[Sequence[int]] = None) -> SessionPlan:
    """Plan of a session: loaded if it exists, otherwise drawn and saved.
    ``password_ids`` is needed only to draw the naive symbols the first time
    (they must not include the password); it is not stored."""
    if session not in PROTOCOL:
        raise ValueError(f"Session must be 1–3, got {session}")
    path = _session_dir(Path(root), subject, session) / "plan.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return SessionPlan(**d)
    rng = random.Random(secrets.randbits(64))     # unpredictable, recorded once
    order = [t for t, n in PROTOCOL[session].items() for _ in range(n)]
    rng.shuffle(order)
    plan = SessionPlan(subject, session, order, created_at=utc_now())
    if "impostor_naive" in order:
        if rng.random() < 0.5:
            if password_ids is None:
                raise ValueError("password_ids needed to draw the naive-impostor symbols")
            others = [i for i in range(N_IMAGES) if i not in set(password_ids)]
            plan.naive_condition, plan.naive_symbols = "other3", sorted(rng.sample(others, 3))
        else:
            plan.naive_condition = "none"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan.__dict__, indent=2), encoding="utf-8")
    return plan


# ── Estado ────────────────────────────────────────────────────────────────────
@dataclass
class BlockRecord:
    block_type: str
    started_at: datetime
    verdict: str
    decision: str
    path: Path


@dataclass
class SessionStatus:
    subject_id: str
    session_number: int
    blocks: list[BlockRecord]

    @property
    def started_at(self) -> Optional[datetime]:
        return min((b.started_at for b in self.blocks), default=None)

    def valid(self, block_type: str) -> int:
        return sum(1 for b in self.blocks if b.block_type == block_type and b.verdict == "OK")

    @property
    def failed(self) -> int:
        return sum(1 for b in self.blocks if b.verdict != "OK")

    def remaining(self) -> dict[str, int]:
        return {t: max(0, n - self.valid(t))
                for t, n in PROTOCOL[self.session_number].items()}

    @property
    def complete(self) -> bool:
        return not any(self.remaining().values())

    def next_block(self, plan: Optional[SessionPlan] = None) -> Optional[str]:
        """Next block type: the first in the plan not yet covered by valid
        blocks (a block that failed the gate is repeated)."""
        left = self.remaining()
        for t in (plan.order if plan else list(left)):
            if left.get(t, 0) > 0:
                return t
        return None


def session_status(root: str | Path, subject: str, session: int) -> SessionStatus:
    blocks = []
    for d in find_sessions(root, subject_id=subject, session_number=session):
        meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
        blocks.append(BlockRecord(meta["block_type"], _parse(meta["started_at"]),
                                  meta.get("quality", {}).get("verdict", "?"),
                                  (meta.get("result", {}).get("decision") or "")
                                  .replace("NONE", ""), d))
    blocks.sort(key=lambda b: b.started_at)
    return SessionStatus(subject, session, blocks)


# ── Validación ────────────────────────────────────────────────────────────────
@dataclass
class Check:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def check_new_block(root: str | Path, subject: str, session: int, block_type: str,
                    now: Optional[datetime] = None) -> Check:
    """Is recording a ``block_type`` block for (subject, session) now
    consistent with the protocol?"""
    now = now or datetime.now(timezone.utc)
    c = Check()
    if session not in PROTOCOL:
        c.errors.append(f"Session must be 1, 2 or 3 (got {session}).")
        return c
    if block_type not in PROTOCOL[session]:
        allowed = " / ".join(PROTOCOL[session])
        c.errors.append(f"S{session} has no '{block_type}' blocks (protocol: {allowed}).")
        return c

    st = session_status(root, subject, session)
    if st.remaining()[block_type] == 0:
        c.errors.append(f"S{session} already has the {PROTOCOL[session][block_type]} valid "
                        f"'{block_type}' block(s) the protocol asks for.")
    for later in range(session + 1, 4):
        if session_status(root, subject, later).blocks:
            c.errors.append(f"{subject} already has S{later} recorded; S{session} cannot be "
                            f"added after it.")
            break

    if session > 1:
        prev = session_status(root, subject, session - 1)
        if not prev.blocks:
            c.errors.append(f"{subject} has no S{session - 1}: sessions go in order.")
        else:
            if not prev.complete:
                left = ", ".join(f"{n} {t}" for t, n in prev.remaining().items() if n)
                msg = f"S{session - 1} is incomplete (missing valid: {left})."
                (c.errors if session == 2 else c.warnings).append(
                    msg + (" Enrollment must be complete before authenticating."
                           if session == 2 else " Recorded as a protocol deviation."))
            last_prev = max(b.started_at for b in prev.blocks)
            start = st.started_at or now
            gap = start - last_prev
            if gap < MIN_GAP:
                c.errors.append(f"Only {gap.total_seconds() / 3600:.1f} h since S{session - 1} "
                                f"(protocol: at least 24 h, on a different day).")
            elif gap > MAX_GAP:
                c.warnings.append(f"{gap.days} days since S{session - 1} (protocol: at most "
                                  f"14). Recorded as a protocol deviation.")

    if st.blocks and now - max(b.started_at for b in st.blocks) > timedelta(hours=12):
        c.warnings.append(f"S{session} started {st.started_at:%Y-%m-%d %H:%M}; this block "
                          f"would be on another day.")
    if st.failed >= MAX_FAILED_BLOCKS:
        c.warnings.append(f"{st.failed} blocks of S{session} failed the quality gate. "
                          f"Protocol §6.2: readjust; if it persists, reschedule the session "
                          f"and record it as a failure to acquire.")

    plan_path = _session_dir(Path(root), subject, session) / "plan.json"
    if plan_path.exists() and not c.errors:
        nxt = st.next_block(get_plan(root, subject, session))
        if nxt and nxt != block_type:
            c.warnings.append(f"The randomized plan says the next block is '{nxt}', not "
                              f"'{block_type}' (protocol §4.4).")
    return c


# ── Incidencias ───────────────────────────────────────────────────────────────
INCIDENT_FIELDS = ["timestamp", "note"]


def add_incident(root: str | Path, subject: str, session: int, note: str) -> Path:
    note = " ".join(note.split())
    if not note:
        raise ValueError("Empty note")
    path = _session_dir(Path(root), subject, session) / "incidents.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INCIDENT_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"timestamp": utc_now(), "note": note})
    return path


def incidents(root: str | Path, subject: str, session: int) -> list[dict]:
    path = _session_dir(Path(root), subject, session) / "incidents.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ── Hoja de registro (Anexo C) ────────────────────────────────────────────────
def session_sheet(root: str | Path, subject: str, session: int) -> str:
    """Hoja de registro por sesión (Anexo C), en Markdown, desde los datos."""
    st = session_status(root, subject, session)
    plan_path = _session_dir(Path(root), subject, session) / "plan.json"
    plan = get_plan(root, subject, session) if plan_path.exists() else None
    L = [f"# Session sheet — {subject} S{session}", "",
         "| Field | Value |", "|---|---|",
         f"| Participant code | {subject} |", f"| Session | S{session} |"]
    if st.blocks:
        first, last = st.blocks[0], st.blocks[-1]
        dur = (last.started_at - first.started_at).total_seconds() / 60 + 1
        L += [f"| Date and time | {first.started_at.astimezone():%Y-%m-%d %H:%M} |",
              f"| Duration (first to last block, approx.) | {dur:.0f} min |"]
        meta0 = json.loads((first.path / "session.json").read_text(encoding="utf-8"))
        chans = meta0.get("quality", {}).get("pre_scan_channels") or []
        if chans:
            L.append("| Channel quality at start | " + " ".join(
                f"{c.get('channel')} {c.get('state')}" for c in chans) + " |")
        sw = meta0.get("software", {})
        L.append(f"| Software | {sw.get('git_commit', '?')}"
                 f"{' (dirty)' if sw.get('git_dirty') else ''} |")
    if plan:
        L.append(f"| Planned block order | {' → '.join(plan.order)} |")
        if plan.naive_condition:
            L.append(f"| Naive-impostor condition | {plan.naive_condition}"
                     f"{' ' + str(plan.naive_symbols) if plan.naive_symbols else ''} |")
    L.append("| Blocks recorded | " + (" → ".join(
        f"{b.block_type} ({b.verdict}{', ' + b.decision if b.decision else ''})"
        for b in st.blocks) or "none") + " |")
    left = {t: n for t, n in st.remaining().items() if n}
    L.append(f"| Valid / failed the gate | {len(st.blocks) - st.failed} / {st.failed}"
             f"{' — missing ' + ', '.join(f'{n} {t}' for t, n in left.items()) if left else ' — complete'} |")
    inc = incidents(root, subject, session)
    L.append("| Incidents | " + ("; ".join(
        f"{_parse(i['timestamp']).astimezone():%H:%M} {i['note']}" for i in inc) or "none") + " |")
    return "\n".join(L) + "\n"


def participants(root: str | Path) -> list[str]:
    return sorted({d.relative_to(Path(root)).parts[0]
                   for d in find_sessions(root) if d.relative_to(Path(root)).parts[0] != "monitor"})


def overview(root: str | Path, now: Optional[datetime] = None) -> list[dict]:
    """Avance de cada participante y ventana de la siguiente sesión."""
    now = now or datetime.now(timezone.utc)
    rows = []
    for subj in participants(root):
        sts = {s: session_status(root, subj, s) for s in PROTOCOL}
        done = [s for s in PROTOCOL if sts[s].complete]
        current = next((s for s in PROTOCOL if not sts[s].complete), None)
        row = {"subject": subj, "complete_sessions": done, "next_session": current,
               "window": None, "status": "finished" if current is None else ""}
        if current and current > 1 and sts[current - 1].blocks and not sts[current].blocks:
            last = max(b.started_at for b in sts[current - 1].blocks)
            lo, hi = last + MIN_GAP, last + MAX_GAP
            row["window"] = (lo, hi)
            row["status"] = ("overdue" if now > hi else "due now" if now >= lo else "wait")
        elif current and sts[current].blocks:
            row["status"] = "in progress"
        rows.append(row)
    return rows
