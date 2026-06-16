"""Application entry point for the audio/video transcription tool.

Run with::

    python main.py

from within the ``app`` directory, or via ``Iniciar_Transcriptor.bat`` /
the desktop shortcut created by ``Crear acceso directo en el Escritorio.vbs``.

This module is intentionally defensive about startup failures: if a required
dependency is missing (e.g. the virtual environment was not set up following
the README) or the GUI fails to initialize, the error is logged to
``logs/app.log`` *and* shown in a small message box, even when the app is
launched without a console window (via ``pythonw.exe``).
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

# Ensure this directory is importable regardless of the current working
# directory. This makes absolute imports such as ``from pipeline import ...``
# and ``from gui.window import App`` work both when running this script
# directly and when running from a PyInstaller bundle.
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils.logger import setup_logging  # noqa: E402

logger = setup_logging()


def _show_startup_error(title: str, message: str) -> None:
    """Display a startup error to the user, with or without a console.

    Uses a plain Tkinter message box (available in the standard library)
    so that errors are visible even when the app is launched silently via
    ``pythonw.exe`` (no console window).

    Args:
        title: Title of the message box / log entry.
        message: Human-readable error description.
    """
    logger.error("%s: %s", title, message)
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(title, message)
        root.destroy()
    except Exception:  # noqa: BLE001 - last resort, nothing else we can do
        logger.exception("No se pudo mostrar el cuadro de dialogo de error")


def main() -> None:
    """Initialize logging, build the main window and run the event loop."""
    logger.info("Starting Transcriptor application")

    try:
        from gui.window import App
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to import application modules")
        _show_startup_error(
            "Transcriptor - Faltan dependencias",
            "No se pudieron cargar las librerías necesarias.\n\n"
            f"Detalle: {exc}\n\n"
            "Verifica que creaste el entorno virtual 'venv' y ejecutaste "
            "'pip install -r requirements.txt' como se indica en el "
            "README.md. Más información en logs/app.log.",
        )
        sys.exit(1)

    try:
        app = App()
        app.mainloop()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unhandled exception in main application loop")
        _show_startup_error(
            "Transcriptor - Error inesperado",
            "Ocurrió un error inesperado y la aplicación se cerrará.\n\n"
            f"Detalle: {exc}\n\n"
            f"{traceback.format_exc(limit=3)}\n\n"
            "Revisa logs/app.log para más detalles.",
        )
        sys.exit(1)
    finally:
        logger.info("Application closed")


if __name__ == "__main__":
    main()
