"""Pipeline orchestration: transcription + diarization + alignment.

This module ties together the transcription engine
(:mod:`transcription.whisper_engine`) and the diarization engine
(:mod:`diarization.speaker_engine`) and produces a single, speaker-labeled
transcript ready for display or export.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from diarization.speaker_engine import DiarizationSegment, SpeakerDiarizer
from transcription.whisper_engine import TranscriptSegment, WhisperEngine
from utils.logger import get_logger

logger = get_logger(__name__)

ProgressCallback = Callable[[str], None]

# Used when no diarization data is available for a given transcript segment.
UNKNOWN_SPEAKER = "Speaker 1"


@dataclass
class AlignedSegment:
    """A transcript segment aligned with its most likely speaker.

    Attributes:
        start: Start time, in seconds.
        end: End time, in seconds.
        speaker: Speaker label (e.g. ``"Speaker 1"``). This is always a
            human-friendly label; internal diarization identifiers are
            never exposed here.
        text: Transcribed text for this segment.
    """

    start: float
    end: float
    speaker: str
    text: str


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Return the duration of the overlap between two time intervals.

    Args:
        a_start: Start of the first interval.
        a_end: End of the first interval.
        b_start: Start of the second interval.
        b_end: End of the second interval.

    Returns:
        The overlap duration in seconds (``0.0`` if they do not overlap).
    """
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def align_segments(
    transcript_segments: List[TranscriptSegment],
    diarization_segments: List[DiarizationSegment],
) -> List[AlignedSegment]:
    """Associate each transcript segment with its most likely speaker.

    For every transcript segment, the diarization segment with the greatest
    temporal overlap determines the assigned speaker label. If a transcript
    segment does not directly overlap with any diarization segment, the
    diarization segment closest in time (by midpoint distance) is used
    instead. If no diarization data is available at all, every segment is
    assigned to :data:`UNKNOWN_SPEAKER`.

    Args:
        transcript_segments: Segments produced by :class:`WhisperEngine`.
        diarization_segments: Segments produced by :class:`SpeakerDiarizer`.

    Returns:
        A list of :class:`AlignedSegment` objects in chronological order,
        one per input transcript segment.
    """
    aligned: List[AlignedSegment] = []

    for segment in transcript_segments:
        speaker = UNKNOWN_SPEAKER

        if diarization_segments:
            best_overlap = 0.0
            best_speaker: Optional[str] = None

            for dia_segment in diarization_segments:
                overlap = _overlap(segment.start, segment.end, dia_segment.start, dia_segment.end)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = dia_segment.speaker

            if best_speaker is not None:
                speaker = best_speaker
            else:
                # No direct overlap: fall back to the closest segment by midpoint distance.
                midpoint = (segment.start + segment.end) / 2
                closest = min(
                    diarization_segments,
                    key=lambda d: min(abs(midpoint - d.start), abs(midpoint - d.end)),
                )
                speaker = closest.speaker

        aligned.append(
            AlignedSegment(
                start=segment.start,
                end=segment.end,
                speaker=speaker,
                text=segment.text,
            )
        )

    return aligned


def merge_consecutive_segments(segments: List[AlignedSegment]) -> List[AlignedSegment]:
    """Merge consecutive segments spoken by the same speaker.

    This produces more natural paragraphs for display and export by
    grouping successive utterances from the same speaker into a single
    block, while preserving the overall start/end times of the merged
    block.

    Args:
        segments: Chronologically ordered aligned segments.

    Returns:
        A new list of merged :class:`AlignedSegment` objects.
    """
    if not segments:
        return []

    merged: List[AlignedSegment] = [
        AlignedSegment(
            start=segments[0].start,
            end=segments[0].end,
            speaker=segments[0].speaker,
            text=segments[0].text,
        )
    ]

    for segment in segments[1:]:
        last = merged[-1]
        if segment.speaker == last.speaker:
            last.end = segment.end
            last.text = f"{last.text} {segment.text}".strip()
        else:
            merged.append(
                AlignedSegment(
                    start=segment.start,
                    end=segment.end,
                    speaker=segment.speaker,
                    text=segment.text,
                )
            )

    return merged


class TranscriptionPipeline:
    """High-level pipeline that ties transcription and diarization together."""

    def __init__(
        self,
        whisper_model: str,
        huggingface_token: str,
        device: Optional[str] = None,
    ) -> None:
        """Initialize the pipeline.

        Args:
            whisper_model: Name of the Whisper model to use (see
                :data:`transcription.whisper_engine.AVAILABLE_MODELS`).
            huggingface_token: Hugging Face token used to load the
                diarization model. May be empty, in which case diarization
                is skipped and the whole transcript is assigned to a single
                speaker.
            device: Device to run inference on (``"cuda"`` or ``"cpu"``).
                Auto-detected if ``None``.
        """
        self.whisper_engine = WhisperEngine(model_size=whisper_model, device=device)
        self.diarizer = SpeakerDiarizer(huggingface_token=huggingface_token, device=device)

    def run(
        self,
        audio_path: str | Path,
        progress_callback: Optional[ProgressCallback] = None,
        timings: Optional[Dict[str, float]] = None,
    ) -> List[AlignedSegment]:
        """Run the full transcription + diarization + alignment pipeline.

        Stages reported via ``progress_callback`` (in order):
            1. ``"Cargando modelo..."``
            2. ``"Diarizando..."``
            3. ``"Transcribiendo..."``
            4. ``"Generando salida..."``
            5. ``"Finalizado."``

        Args:
            audio_path: Path to the audio or video file to process.
            progress_callback: Optional callable invoked with status
                strings describing the current pipeline stage.
            timings: Optional dict that, if provided, is populated with the
                elapsed seconds for each stage (``"extraccion"``,
                ``"diarizacion"``, ``"transcripcion"``). The caller is
                responsible for adding the ``"exportacion"`` stage.

        Returns:
            A list of merged, speaker-labeled :class:`AlignedSegment`
            objects ready for display or export.

        Raises:
            FileNotFoundError: If ``audio_path`` does not exist.
            RuntimeError: If the transcription stage fails. Diarization
                failures are logged and degrade gracefully (the transcript
                is still returned, with all text assigned to one speaker).
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"El archivo no existe: {audio_path}")

        if progress_callback:
            progress_callback("Cargando modelo...")
        self.whisper_engine.load_model()

        diarization_segments: List[DiarizationSegment] = []
        try:
            if progress_callback:
                progress_callback("Diarizando...")
            self.diarizer.load_pipeline()
            diarization_segments = self.diarizer.diarize(
                audio_path, progress_callback=progress_callback, timings=timings
            )
        except RuntimeError as exc:
            logger.warning("Diarization unavailable, continuing without speaker labels: %s", exc)
            if progress_callback:
                progress_callback("Diarización no disponible, continuando sin hablantes...")

        if progress_callback:
            progress_callback("Transcribiendo...")
        transcription_start = time.perf_counter()
        transcript_segments = self.whisper_engine.transcribe(audio_path, progress_callback=progress_callback)
        if timings is not None:
            timings["transcripcion"] = time.perf_counter() - transcription_start

        if progress_callback:
            progress_callback("Generando salida...")
        aligned = align_segments(transcript_segments, diarization_segments)
        merged = merge_consecutive_segments(aligned)

        if progress_callback:
            progress_callback("Finalizado.")

        return merged
