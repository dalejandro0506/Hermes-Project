"""Configuration file management (config.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "whisper_model": "large-v3",
    "huggingface_token": "",
}

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def load_config(config_path: Path | str = CONFIG_PATH) -> Dict[str, Any]:
    """Load application configuration from a JSON file.

    If the file does not exist or is invalid, a default configuration is
    created on disk and returned.

    Args:
        config_path: Path to the configuration file.

    Returns:
        A dictionary containing the configuration values.
    """
    config_path = Path(config_path)

    if not config_path.exists():
        logger.warning("Config file not found at %s. Creating default.", config_path)
        try:
            save_config(DEFAULT_CONFIG, config_path)
        except OSError:
            logger.warning("Could not create default config file at %s", config_path)
        return dict(DEFAULT_CONFIG)

    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("Failed to read config file %s: %s. Using defaults.", config_path, exc)
        return dict(DEFAULT_CONFIG)

    # Ensure all expected keys are present, preserving unknown extra keys.
    merged = dict(DEFAULT_CONFIG)
    merged.update(data)
    return merged


def save_config(config: Dict[str, Any], config_path: Path | str = CONFIG_PATH) -> None:
    """Persist the given configuration dictionary to a JSON file.

    Args:
        config: Configuration values to save.
        config_path: Path to the configuration file.

    Raises:
        OSError: If the file cannot be written.
    """
    config_path = Path(config_path)
    try:
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, ensure_ascii=False)
    except OSError as exc:
        logger.error("Failed to save config file %s: %s", config_path, exc)
        raise
