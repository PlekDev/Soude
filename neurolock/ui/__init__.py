"""neurolock.ui — interfaz PyQt6 de Soude.

El .env se carga aquí, antes de importar cualquier módulo de la app: varios
módulos del núcleo (brain_engine, signal_processing) leen su configuración
del entorno al importarse.
"""
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed — env vars set manually or via shell
