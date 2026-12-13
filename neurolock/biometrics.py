"""
biometrics.py — Enrolamiento, plantilla biométrica cifrada y comparador (B).

Implementa la parte "Identidad (B)" y el enrolamiento de
docs/RefactorSoude_EMBC.md §3.1 y §5.3, y el cifrado de plantilla de
docs/SECURITY.md §4.5:

  • ``enroll``: recibe varios bloques de enrolamiento (épocas limpias en
    orden de presentación), descarta los de mala calidad, entrena el
    clasificador de época (K) y construye la plantilla de identidad.
  • Plantilla de identidad: onda diferencia (target − non-target) en el
    espacio de features de ``decision.extract_features`` (16 ventanas de
    50 ms × 8 canales).  Es un promedio compacto: **no guarda EEG crudo**.
  • ``compare``: B = correlación de Pearson entre la onda diferencia de la
    sesión y la de la plantilla, solo en las ventanas de 250–500 ms y en los
    8 canales (``identity_features``).  Experimento de ventanas (script
    retirado, en el historial de git: analysis/b_window_experiment.py;
    ruido del simulador con escala provisional, P300 realista
    de σ 60 ms, impostor informado con otra latencia y topografía): todas
    las variantes separan legítimo de impostor en 10/10 repeticiones; la
    ventana P300 da el mayor margen (6 µV: legítimo 0.56 vs impostor −0.26
    con 8 canales; 0.71 vs −0.32 solo con Cz/Pz/Oz, margen equivalente).
  • Umbral de B: validación cruzada por bloque sobre el propio enrolamiento
    (cada bloque contra la plantilla de los demás).  Con un solo usuario no
    hay impostores para calibrar, así que el umbral solo se apoya en la
    variabilidad genuina; el documento EMBC §3.3 lo completa con los
    enrolamientos de otros participantes en el análisis offline.
  • ``save_template`` / ``load_template``: AES-256-GCM (``cryptography``)
    con clave externa al repositorio.  La cabecera en claro (sujeto,
    versión) va como datos asociados: alterarla invalida el descifrado.
    La lista de imágenes-contraseña viaja dentro de la parte cifrada.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from neurolock.identity import IdentityModel

import numpy as np

from neurolock.brain_engine import N_CHANNELS, SAMPLE_RATE
from neurolock.decision import (
    ACCEPT, EpochClassifier, FEATURE_WINDOW_SAMPLES, SPRTConfig, extract_features, run_sprt,
)

logger = logging.getLogger(__name__)

TEMPLATE_FORMAT_VERSION = 3      # v3: identity model (K + ID); v2 still readable
_READABLE_VERSIONS = (2, 3)
MIN_ENROLL_BLOCKS = 2            # bloques válidos necesarios (CV por bloque)
MIN_BLOCK_EPOCHS = 5             # épocas limpias mínimas por clase y bloque
MAX_BLOCK_REJECTED_FRACTION = 0.5
B_THRESHOLD_MARGIN = 0.10        # holgura bajo el peor bloque genuino
KEY_ENV_VAR = "SOUDE_TEMPLATE_KEY"
_MAGIC = b"SOUDETPL"


# ── Tipos ─────────────────────────────────────────────────────────────────────
@dataclass
class EnrollmentBlock:
    """Un bloque del paradigma: épocas limpias (filtradas, corregidas) en
    orden de presentación + cuántas se perdieron por artefacto."""
    epochs: list[tuple[np.ndarray, bool]]
    n_rejected: int = 0
    gate_problem: str = ""      # quality-gate RETRY/ABORT message (neurolock/quality.py)

    @property
    def n_target(self) -> int:
        return sum(1 for _, t in self.epochs if t)

    @property
    def n_nontarget(self) -> int:
        return sum(1 for _, t in self.epochs if not t)

    def quality_problem(self) -> Optional[str]:
        if self.gate_problem:
            return self.gate_problem
        if self.n_target < MIN_BLOCK_EPOCHS:
            return f"{self.n_target} target epochs < {MIN_BLOCK_EPOCHS}"
        if self.n_nontarget < MIN_BLOCK_EPOCHS:
            return f"{self.n_nontarget} non-target epochs < {MIN_BLOCK_EPOCHS}"
        total = len(self.epochs) + self.n_rejected
        if total and self.n_rejected / total > MAX_BLOCK_REJECTED_FRACTION:
            return f"{self.n_rejected}/{total} epochs rejected"
        return None


@dataclass
class BiometricTemplate:
    subject_id: str
    target_ids: list[int]
    classifier: EpochClassifier
    diff_template: np.ndarray            # onda diferencia en espacio de features
    b_threshold: float
    created_at: float = field(default_factory=time.time)
    meta: dict = field(default_factory=dict)
    identity: Optional["IdentityModel"] = None   # None: K only (no background yet / v2)

    def to_dict(self) -> dict:
        clf = self.classifier
        return {
            "format_version": TEMPLATE_FORMAT_VERSION,
            "subject_id": self.subject_id,
            "target_ids": list(self.target_ids),
            "classifier": {"weights": clf.weights.tolist(), "bias": clf.bias,
                           "n_features": clf.n_features, "meta": clf.meta},
            "diff_template": self.diff_template.tolist(),
            "b_threshold": self.b_threshold,
            "created_at": self.created_at,
            "meta": self.meta,
            "identity": self.identity.to_dict() if self.identity else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BiometricTemplate":
        if d.get("format_version") not in _READABLE_VERSIONS:
            raise ValueError(f"Unsupported template format: {d.get('format_version')}")
        from neurolock.identity import IdentityModel
        c = d["classifier"]
        ident = d.get("identity")
        return cls(
            subject_id=d["subject_id"],
            target_ids=[int(t) for t in d["target_ids"]],
            classifier=EpochClassifier(np.array(c["weights"]), c["bias"],
                                       c["n_features"], c.get("meta", {})),
            diff_template=np.array(d["diff_template"], dtype=np.float64),
            b_threshold=float(d["b_threshold"]),
            created_at=float(d.get("created_at", 0.0)),
            meta=d.get("meta", {}),
            identity=IdentityModel.from_dict(ident) if ident else None,
        )


@dataclass
class EnrollmentReport:
    template: BiometricTemplate
    used_blocks: int
    discarded_blocks: list[str]          # motivo por bloque descartado
    cv_b_scores: list[float]             # B de cada bloque vs. plantilla del resto
    cv_k_accepts: int                    # bloques retenidos que el SPRT aceptó
    cv_k_blocks: int
    identity_note: str = ""              # why there is no identity factor ("" = it has one)


# ── Comparador (B) ────────────────────────────────────────────────────────────
B_WINDOW_S = (0.250, 0.500)


def _b_mask(n_features: int) -> np.ndarray:
    n_win = n_features // N_CHANNELS
    lo = int(B_WINDOW_S[0] * SAMPLE_RATE) // FEATURE_WINDOW_SAMPLES
    hi = int(B_WINDOW_S[1] * SAMPLE_RATE) // FEATURE_WINDOW_SAMPLES
    m = np.zeros((n_win, N_CHANNELS), dtype=bool)
    m[lo:min(hi, n_win - 1) + 1, :] = True
    return m.ravel()


def identity_features(diff_wave: np.ndarray) -> np.ndarray:
    """Parte de la onda diferencia que usa B: ventanas de 250–500 ms, 8 canales."""
    return diff_wave[_b_mask(len(diff_wave))]


def difference_wave(epochs: Sequence[tuple[np.ndarray, bool]]) -> np.ndarray:
    """mean(features target) − mean(features non-target)."""
    t = [extract_features(e) for e, is_t in epochs if is_t]
    nt = [extract_features(e) for e, is_t in epochs if not is_t]
    if not t or not nt:
        raise ValueError("Need both target and non-target epochs")
    return np.mean(t, axis=0) - np.mean(nt, axis=0)


def compare(session_diff: np.ndarray, template_diff: np.ndarray) -> float:
    """B: correlación de Pearson en [-1, 1] sobre ``identity_features``;
    0 si alguna onda es plana."""
    a = identity_features(session_diff)
    b = identity_features(template_diff)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom > 1e-12 else 0.0


# ── Enrolamiento ──────────────────────────────────────────────────────────────
def _all_epochs(blocks: Sequence[EnrollmentBlock]) -> list[tuple[np.ndarray, bool]]:
    return [pair for b in blocks for pair in b.epochs]


def _fit(blocks: Sequence[EnrollmentBlock]) -> tuple[EpochClassifier, np.ndarray]:
    epochs = _all_epochs(blocks)
    clf = EpochClassifier().fit([e for e, _ in epochs], [t for _, t in epochs])
    return clf, difference_wave(epochs)


def enroll(blocks: Sequence[EnrollmentBlock], subject_id: str, target_ids: Sequence[int],
           sprt_config: Optional[SPRTConfig] = None, background=None,
           exclude: Sequence[str] = ()) -> EnrollmentReport:
    """background: neurolock.identity.BackgroundSet (S1 of other participants).
    With enough participants the template gets the identity factor (K + ID);
    otherwise it decides with K only and ``report.identity_note`` says why.
    exclude: participants left out of the background (evaluation)."""
    if not subject_id:
        raise ValueError("subject_id is required (use a pseudonym, not a name)")

    good, discarded = [], []
    for i, block in enumerate(blocks):
        problem = block.quality_problem()
        if problem:
            discarded.append(f"block {i}: {problem}")
            logger.warning("Enrollment block %d discarded: %s", i, problem)
        else:
            good.append(block)
    if len(good) < MIN_ENROLL_BLOCKS:
        raise ValueError(
            f"Only {len(good)} usable enrollment blocks (need {MIN_ENROLL_BLOCKS}). "
            f"Discarded: {discarded}"
        )

    # Validación cruzada por bloque: cada bloque se puntúa contra un modelo
    # entrenado SOLO con los demás (nunca se entrena y evalúa con lo mismo).
    cfg = sprt_config or SPRTConfig()
    cv_b, k_accepts = [], 0
    for i, held_out in enumerate(good):
        rest = good[:i] + good[i + 1:]
        clf_i, diff_i = _fit(rest)
        cv_b.append(compare(difference_wave(held_out.epochs), diff_i))
        sprt = run_sprt(((clf_i.llr(e), t) for e, t in held_out.epochs), cfg)
        k_accepts += sprt.state == ACCEPT

    clf, diff = _fit(good)
    b_threshold = max(0.0, min(cv_b) - B_THRESHOLD_MARGIN)

    identity, identity_note = None, "no background set"
    if background is not None:
        from neurolock.identity import block_features, fit_identity
        try:
            z_cut = background.meta.get("z_cut")
            identity = fit_identity([block_features(b.epochs) for b in good], background,
                                    subject_id, exclude, z_cut=z_cut)
            if z_cut is None:
                logger.warning("Background set has no global z cut: identity threshold "
                               "falls back to the S1 equal error rate")
            identity_note = ""
        except ValueError as exc:
            identity_note = str(exc)
    if identity_note:
        logger.warning("Template %s without identity factor: %s", subject_id, identity_note)

    template = BiometricTemplate(
        subject_id=subject_id,
        target_ids=list(target_ids),
        classifier=clf,
        diff_template=diff,
        b_threshold=b_threshold,
        identity=identity,
        meta={"n_blocks": len(good), "cv_b_scores": cv_b,
              "cv_k_accepts": k_accepts,
              "n_epochs": len(_all_epochs(good))},
    )
    logger.info("Enrolled %s: %d blocks, CV B=%s, B threshold=%.3f, K accepted %d/%d",
                subject_id, len(good), [round(b, 3) for b in cv_b], b_threshold,
                k_accepts, len(good))
    return EnrollmentReport(template, len(good), discarded, cv_b, k_accepts, len(good),
                            identity_note)


# ── Cifrado ───────────────────────────────────────────────────────────────────
def generate_key() -> str:
    """Clave AES-256 nueva, en base64 url-safe (para SOUDE_TEMPLATE_KEY)."""
    return base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")


def key_from_env() -> bytes:
    raw = os.environ.get(KEY_ENV_VAR, "")
    if not raw:
        raise RuntimeError(f"{KEY_ENV_VAR} is not set (generate one with generate_key())")
    key = base64.urlsafe_b64decode(raw)
    if len(key) != 32:
        raise ValueError(f"{KEY_ENV_VAR} must decode to 32 bytes, got {len(key)}")
    return key


def seal(magic: bytes, header: dict, payload: dict, path: str | Path, key: bytes) -> None:
    """Escribe ``magic + len + header JSON + nonce + AES-256-GCM(payload)``;
    la cabecera va autenticada (AAD).  Escritura atómica."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    hdr = json.dumps(header, sort_keys=True).encode("utf-8")
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, json.dumps(payload).encode("utf-8"), hdr)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(magic + struct.pack(">H", len(hdr)) + hdr + nonce + ct)
    os.replace(tmp, path)


def unseal(magic: bytes, path: str | Path, key: bytes, what: str = "file") -> tuple[dict, dict]:
    """(header, payload) de un archivo escrito con ``seal``."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    blob = Path(path).read_bytes()
    if not blob.startswith(magic):
        raise ValueError(f"Not a Soude {what}")
    off = len(magic)
    (hlen,) = struct.unpack(">H", blob[off:off + 2])
    off += 2
    header = blob[off:off + hlen]
    off += hlen
    nonce, ct = blob[off:off + 12], blob[off + 12:]
    try:
        plaintext = AESGCM(key).decrypt(nonce, ct, header)
    except InvalidTag:
        # Mensaje genérico: no revelar si falló la clave o la integridad.
        raise ValueError(f"{what.capitalize()} could not be decrypted "
                         f"(wrong key or tampered file)") from None
    return json.loads(header), json.loads(plaintext)


def save_template(template: BiometricTemplate, path: str | Path, key: bytes) -> None:
    seal(_MAGIC, {"subject_id": template.subject_id, "format_version": TEMPLATE_FORMAT_VERSION},
         template.to_dict(), path, key)


def load_template(path: str | Path, key: bytes,
                  expected_subject: Optional[str] = None) -> BiometricTemplate:
    header, payload = unseal(_MAGIC, path, key, "template")
    template = BiometricTemplate.from_dict(payload)
    if template.subject_id != header["subject_id"]:
        raise ValueError("Template header/content mismatch")
    if expected_subject is not None and template.subject_id != expected_subject:
        raise ValueError("Template belongs to a different subject")
    return template
