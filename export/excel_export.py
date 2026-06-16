"""Export aligned transcripts to Excel (.xlsx) spreadsheets."""

from __future__ import annotations

from pathlib import Path
from typing import List

from openpyxl import Workbook
from openpyxl.styles import Font

from pipeline import AlignedSegment
from utils.logger import get_logger
from utils.time_utils import seconds_to_timestamp

logger = get_logger(__name__)

HEADERS = ["Start", "End", "Speaker", "Text"]


def export_xlsx(segments: List[AlignedSegment], output_path: str | Path) -> None:
    """Write a diarized transcript to an Excel spreadsheet.

    The resulting spreadsheet has the columns ``Start``, ``End``,
    ``Speaker`` and ``Text``, with timestamps formatted as ``HH:MM:SS``::

        Start     End       Speaker     Text
        00:00:01  00:00:08  Speaker 1   Buenos días
        00:00:08  00:00:15  Speaker 2   Gracias

    Args:
        segments: Merged, speaker-labeled transcript segments.
        output_path: Destination ``.xlsx`` file path.

    Raises:
        OSError: If the file cannot be written.
    """
    output_path = Path(output_path)

    try:
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Transcripción"

        sheet.append(HEADERS)
        for cell in sheet[1]:
            cell.font = Font(bold=True)

        for segment in segments:
            sheet.append(
                [
                    seconds_to_timestamp(segment.start),
                    seconds_to_timestamp(segment.end),
                    segment.speaker,
                    segment.text.strip(),
                ]
            )

        # Reasonable default column widths.
        sheet.column_dimensions["A"].width = 12
        sheet.column_dimensions["B"].width = 12
        sheet.column_dimensions["C"].width = 15
        sheet.column_dimensions["D"].width = 100

        workbook.save(str(output_path))
        logger.info("XLSX export written to '%s'", output_path)
    except OSError as exc:
        logger.exception("Failed to write XLSX export to '%s'", output_path)
        raise OSError(f"No se pudo guardar el archivo XLSX: {exc}") from exc
