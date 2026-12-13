"""
neurolock/ui/config.py — configuración de la app desde el entorno (.env).

Los demás módulos leen estos valores como ``config.NOMBRE`` en tiempo de
ejecución (no los copian al importar), así una prueba puede cambiarlos.
"""
import logging
import os
from pathlib import Path

from neurolock.study import ENROLL_BLOCKS as _PROTOCOL_ENROLL_BLOCKS

# The .env is loaded by neurolock/ui/__init__.py, before this module runs.

logger = logging.getLogger(__name__)

# Extra crash diagnostics (faulthandler, Qt debug logging) only when requested.
SOUDE_DEBUG = os.environ.get("SOUDE_DEBUG", "").strip().lower() not in ("", "0", "false")
if SOUDE_DEBUG:
    import faulthandler
    faulthandler.enable()

# assets/ vive en la raíz del repo (dos niveles arriba de neurolock/ui/)
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"

UNICORN_SERIAL = os.environ.get("UNICORN_SERIAL", "")  # "" = simulator (MockUnicorn)
# Plantilla biométrica cifrada (tools/enroll.py).  Vacío = regla baseline.
SOUDE_TEMPLATE = os.environ.get("SOUDE_TEMPLATE", "")
TEMPLATES_DIR = Path("data/templates")

# Bloques del enrolamiento biométrico desde la app; por defecto, los del
# protocolo (docs/ProtocoloSoude.md §4, S1).  Mínimo 3: con 2, la validación
# cruzada entrena K con un solo bloque y en el simulador no llegó a aceptar
# ningún bloque retenido (0/2); con 3 aceptó 3/3.
try:
    ENROLL_BLOCKS = max(3, int(os.environ.get("SOUDE_ENROLL_BLOCKS",
                                              str(_PROTOCOL_ENROLL_BLOCKS))))
except ValueError:
    ENROLL_BLOCKS = _PROTOCOL_ENROLL_BLOCKS


def load_template_from_env():
    """Carga la plantilla de SOUDE_TEMPLATE con la clave de SOUDE_TEMPLATE_KEY.

    Devuelve (template, error).  Si SOUDE_TEMPLATE está configurada y la carga
    falla, NO se cae a la regla baseline: la autenticación queda bloqueada
    (error != None).  Caer en silencio a una regla más débil sería una rebaja
    de seguridad.
    """
    if not SOUDE_TEMPLATE:
        return None, None
    try:
        from neurolock.biometrics import key_from_env, load_template
        template = load_template(SOUDE_TEMPLATE, key_from_env())
        logger.info("Biometric template loaded for subject %s", template.subject_id)
        return template, None
    except Exception as exc:
        logger.error("Could not load biometric template: %s — authentication blocked.", exc)
        return None, str(exc)
