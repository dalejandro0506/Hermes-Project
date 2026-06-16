"""Media helpers: probing audio/video duration via ffprobe."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)


def probe_duration_seconds(media_path: str | Path) -> Optional[float]:
    """Return the duration of a media file in seconds using ``ffprobe``.

    ``ffprobe`` ships alongside ``ffmpeg`` (already required by this
    application). If it is not available or the probe fails, ``None`` is
    returned so callers can degrade gracefully (e.g. hide time estimates).

    Args:
        media_path: Path to the audio or video file.

    Returns:
        The duration in seconds, or ``None`` if it could not be determined.
    """
    media_path = Path(media_path)
    if not media_path.exists():
        return None

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        logger.warning("ffprobe no está disponible en el PATH; no se podrá estimar duración.")
        return None

    if result.returncode != 0:
        return None

    raw = result.stdout.decode("utf-8", errors="ignore").strip()
    try:
        duration = float(raw)
    except ValueError:
        return None

    return duration if duration > 0 else None
