"""Export aligned transcripts to plain text (.txt) files."""

from __future__ import annotations

from pathlib import Path
from typing import List

from pipeline import AlignedSegment
from utils.logger import get_logger

logger = get_logger(__name__)


def export_txt(segments: List[AlignedSegment], output_path: str | Path) -> None:
    """Write a diarized transcript to a plain text file.

    Each speaker turn is written as::

        Speaker 1:
        Texto...

        Speaker 2:
        Texto...

    Args:
        segments: Merged, speaker-labeled transcript segments.
        output_path: Destination ``.txt`` file path.

    Raises:
        OSError: If the file cannot be written.
    """
    output_path = Path(output_path)

    try:
        with open(output_path, "w", encoding="utf-8") as handle:
            for segment in segments:
                handle.write(f"{segment.speaker}:\n")
                handle.write(f"{segment.text.strip()}\n\n")
        logger.info("TXT export written to '%s'", output_path)
    except OSError as exc:
        logger.exception("Failed to write TXT export to '%s'", output_path)
        raise OSError(f"No se pudo guardar el archivo TXT: {exc}") from exc
