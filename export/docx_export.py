"""Export aligned transcripts to Word (.docx) documents."""

from __future__ import annotations

from pathlib import Path
from typing import List

from docx import Document
from docx.shared import Pt

from pipeline import AlignedSegment
from utils.logger import get_logger

logger = get_logger(__name__)


def export_docx(segments: List[AlignedSegment], output_path: str | Path) -> None:
    """Write a diarized transcript to a Word document.

    Each speaker turn is rendered as a bold speaker label on its own line,
    followed by a separate paragraph containing that speaker's text.

    Args:
        segments: Merged, speaker-labeled transcript segments.
        output_path: Destination ``.docx`` file path.

    Raises:
        OSError: If the file cannot be written.
    """
    output_path = Path(output_path)

    try:
        document = Document()
        document.add_heading("Transcripción", level=1)

        for segment in segments:
            speaker_paragraph = document.add_paragraph()
            speaker_run = speaker_paragraph.add_run(f"{segment.speaker}:")
            speaker_run.bold = True
            speaker_run.font.size = Pt(11)

            text_paragraph = document.add_paragraph(segment.text.strip())
            text_paragraph.paragraph_format.space_after = Pt(10)

        document.save(str(output_path))
        logger.info("DOCX export written to '%s'", output_path)
    except OSError as exc:
        logger.exception("Failed to write DOCX export to '%s'", output_path)
        raise OSError(f"No se pudo guardar el archivo DOCX: {exc}") from exc
