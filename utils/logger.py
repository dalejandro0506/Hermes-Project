"""Centralized logging configuration for the application."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_FILE = LOG_DIR / "app.log"

_LOGGER_INITIALIZED = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the application's root logger.

    Sets up both a file handler and a console handler. Safe to call
    multiple times; configuration is only applied once.

    Args:
        level: Logging level to use (default: ``logging.INFO``).

    Returns:
        The configured logger instance for the application.
    """
    global _LOGGER_INITIALIZED

    logger = logging.getLogger("transcriptor")

    if _LOGGER_INITIALIZED:
        return logger

    logger.setLevel(level)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler: logging.Handler | None = logging.FileHandler(LOG_FILE, encoding="utf-8")
    except OSError:
        file_handler = None

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if file_handler is not None:
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    logger.addHandler(console_handler)

    _LOGGER_INITIALIZED = True
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a named child logger under the application's logger namespace.

    Args:
        name: Name of the module requesting a logger (typically ``__name__``).

    Returns:
        A logger instance namespaced under ``transcriptor``.
    """
    setup_logging()
    return logging.getLogger(f"transcriptor.{name}")
