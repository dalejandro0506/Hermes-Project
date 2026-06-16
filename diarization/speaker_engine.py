"""Speaker diarization using pyannote.audio."""

from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)

ProgressCallback = Callable[[str], None]

DIARIZATION_PIPELINE_NAME = "pyannote/speaker-diarization-3.1"


@dataclass
class DiarizationSegment:
    """A single diarized time segment.

    Attributes:
        start: Start time of the segment, in seconds.
        end: End time of the segment, in seconds.
        speaker: Human-friendly speaker label (e.g. ``"Speaker 1"``).
            Internal pyannote labels such as ``SPEAKER_00`` are never
            exposed outside of this module.
    """

    start: float
    end: float
    speaker: str


class SpeakerDiarizer:
    """Wraps a pyannote.audio speaker-diarization pipeline.

    Internal pyannote speaker identifiers (``SPEAKER_00``, ``SPEAKER_01``, ...)
    are translated into human-friendly labels (``Speaker 1``, ``Speaker 2``, ...)
    based on order of first appearance in the audio.
    """

    def __init__(self, huggingface_token: str, device: Optional[str] = None) -> None:
        """Initialize the diarizer.

        Args:
            huggingface_token: Hugging Face access token with permission to
                use the ``pyannote/speaker-diarization-3.1`` model and its
                dependent models (``pyannote/segmentation-3.0``).
            device: Device to run inference on (``"cuda"`` or ``"cpu"``).
                If ``None``, the device is auto-detected.
        """
        self.huggingface_token = huggingface_token
        self.device = device or self._detect_device()
        self._pipeline = None

    @staticmethod
    def _detect_device() -> str:
        """Detect whether a CUDA-capable GPU is available."""
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    def load_pipeline(self) -> None:
        """Load the pyannote diarization pipeline into memory.

        This call is idempotent: if the pipeline is already loaded it
        returns immediately. This lets a single diarizer instance be reused
        across an entire batch, loading the (expensive) pipeline only once.

        Raises:
            RuntimeError: If the pipeline fails to load. This commonly
                happens when the Hugging Face token is missing/invalid, or
                when the user has not accepted the model's terms of use on
                huggingface.co.
        """
        if self._pipeline is not None:
            return

        if not self.huggingface_token:
            raise RuntimeError(
                "Falta el token de Hugging Face. Configúralo en config.json "
                "('huggingface_token') para habilitar la diarización de hablantes."
            )

        logger.info("Loading pyannote diarization pipeline '%s'", DIARIZATION_PIPELINE_NAME)

        try:
            import torch
            from pyannote.audio import Pipeline

            try:
                # pyannote.audio >= 3.3 (newer huggingface_hub) uses 'token'.
                self._pipeline = Pipeline.from_pretrained(
                    DIARIZATION_PIPELINE_NAME,
                    token=self.huggingface_token,
                )
            except TypeError:
                # Older pyannote.audio versions use 'use_auth_token'.
                self._pipeline = Pipeline.from_pretrained(
                    DIARIZATION_PIPELINE_NAME,
                    use_auth_token=self.huggingface_token,
                )

            if self._pipeline is None:
                raise RuntimeError(
                    "Pipeline.from_pretrained() devolvió None. Verifica que "
                    "aceptaste las condiciones de uso de "
                    "'pyannote/speaker-diarization-3.1' y "
                    "'pyannote/segmentation-3.0' en huggingface.co, y que el "
                    "token tiene permiso de lectura."
                )

            self._pipeline.to(torch.device(self.device))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to load diarization pipeline")
            raise RuntimeError(
                f"No se pudo cargar el pipeline de diarización: {exc}"
            ) from exc

    @staticmethod
    def _load_waveform(audio_path: Path) -> Dict[str, object]:
        """Decode an audio/video file into an in-memory waveform.

        pyannote.audio >= 4.0 decodes input files using ``torchcodec``,
        which on Windows requires FFmpeg *shared* libraries (DLLs such as
        ``avcodec-*.dll``) that are not part of a normal FFmpeg install and
        commonly fail with ``NameError: name 'AudioDecoder' is not
        defined``.

        To avoid that dependency entirely, this method uses the ``ffmpeg``
        command-line tool (already required by this application for media
        handling) to convert the input file to a temporary mono 16 kHz WAV
        file, then loads it with ``soundfile`` and returns it as the
        in-memory ``{"waveform": ..., "sample_rate": ...}`` dictionary that
        pyannote.audio accepts directly, bypassing its file-decoding
        backend.

        Args:
            audio_path: Path to the source audio or video file.

        Returns:
            A dictionary with a ``"waveform"`` tensor of shape
            ``(channels, time)`` and an integer ``"sample_rate"``.

        Raises:
            RuntimeError: If ``ffmpeg`` is not available on PATH or the
                conversion fails.
        """
        import soundfile as sf
        import torch

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            try:
                result = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(audio_path),
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-vn",
                        str(tmp_path),
                    ],
                    capture_output=True,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    "No se encontró 'ffmpeg'. Instálalo y agrégalo al PATH "
                    "siguiendo el README.md."
                ) from exc

            if result.returncode != 0 or not tmp_path.exists():
                stderr_tail = result.stderr.decode("utf-8", errors="ignore")[-500:]
                raise RuntimeError(
                    f"ffmpeg no pudo convertir el archivo de audio: {stderr_tail}"
                )

            data, sample_rate = sf.read(str(tmp_path), dtype="float32", always_2d=True)
            waveform = torch.from_numpy(data.T.copy())  # (channels, time)
            return {"waveform": waveform, "sample_rate": int(sample_rate)}
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    def diarize(
        self,
        audio_path: str | Path,
        progress_callback: Optional[ProgressCallback] = None,
        timings: Optional[Dict[str, float]] = None,
    ) -> List[DiarizationSegment]:
        """Run speaker diarization on an audio or video file.

        Args:
            audio_path: Path to the audio or video file.
            progress_callback: Optional callable invoked with human-readable
                status strings.
            timings: Optional dict that, if provided, is populated with the
                elapsed seconds for the ``"extraccion"`` (ffmpeg decode) and
                ``"diarizacion"`` (pyannote inference) stages.

        Returns:
            A list of :class:`DiarizationSegment` objects ordered by start
            time, with speakers labeled ``Speaker 1``, ``Speaker 2``, etc.

        Raises:
            RuntimeError: If the pipeline has not been loaded successfully
                or diarization fails.
            FileNotFoundError: If ``audio_path`` does not exist.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"El archivo de audio no existe: {audio_path}")

        if self._pipeline is None:
            self.load_pipeline()

        if progress_callback:
            progress_callback("Diarizando...")

        logger.info("Starting diarization of '%s'", audio_path)

        extraction_start = time.perf_counter()
        waveform_input = self._load_waveform(audio_path)
        if timings is not None:
            timings["extraccion"] = time.perf_counter() - extraction_start

        try:
            diarization_start = time.perf_counter()
            diarization = self._pipeline(waveform_input)  # type: ignore[misc]
            if timings is not None:
                timings["diarizacion"] = time.perf_counter() - diarization_start
        except Exception as exc:  # noqa: BLE001
            logger.exception("Diarization failed for '%s'", audio_path)
            raise RuntimeError(f"Error durante la diarización: {exc}") from exc

        label_map: Dict[str, str] = {}
        segments: List[DiarizationSegment] = []

        # pyannote.audio 4.x devuelve un objeto DiarizeOutput que envuelve la
        # anotación en .speaker_diarization; versiones previas devuelven el
        # Annotation directamente. Soportamos ambos casos.
        annotation = getattr(diarization, "speaker_diarization", diarization)

        for turn, _, raw_speaker in annotation.itertracks(yield_label=True):
            if raw_speaker not in label_map:
                label_map[raw_speaker] = f"Speaker {len(label_map) + 1}"

            segments.append(
                DiarizationSegment(
                    start=turn.start,
                    end=turn.end,
                    speaker=label_map[raw_speaker],
                )
            )

        segments.sort(key=lambda seg: seg.start)
        logger.info(
            "Diarization finished: %d segments, %d speakers detected",
            len(segments),
            len(label_map),
        )
        return segments
