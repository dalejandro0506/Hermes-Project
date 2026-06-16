"""Local speech-to-text transcription using faster-whisper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from faster_whisper import WhisperModel

from utils.logger import get_logger

logger = get_logger(__name__)

AVAILABLE_MODELS: List[str] = ["tiny", "base", "small", "medium", "large-v3"]
DEFAULT_MODEL = "large-v3"

ProgressCallback = Callable[[str], None]


@dataclass
class TranscriptSegment:
    """A single transcribed segment of speech.

    Attributes:
        start: Start time of the segment, in seconds.
        end: End time of the segment, in seconds.
        text: The transcribed text for this segment.
    """

    start: float
    end: float
    text: str


class WhisperEngine:
    """Wraps a local faster-whisper model for audio transcription."""

    def __init__(self, model_size: str = DEFAULT_MODEL, device: Optional[str] = None) -> None:
        """Initialize the transcription engine.

        Args:
            model_size: Name of the Whisper model to load (e.g. ``"large-v3"``).
                Must be one of :data:`AVAILABLE_MODELS`.
            device: Device to run inference on (``"cuda"`` or ``"cpu"``).
                If ``None``, the device is auto-detected via :meth:`detect_device`.
        """
        if model_size not in AVAILABLE_MODELS:
            logger.warning(
                "Model '%s' is not in the known list %s; attempting to load anyway.",
                model_size,
                AVAILABLE_MODELS,
            )

        self.model_size = model_size
        self.device = device or self.detect_device()
        self.compute_type = "float16" if self.device == "cuda" else "int8"
        self._model: Optional[WhisperModel] = None

    @staticmethod
    def detect_device() -> str:
        """Detect whether a CUDA-capable GPU is available.

        Returns:
            ``"cuda"`` if a compatible GPU is detected, otherwise ``"cpu"``.
        """
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            logger.warning("PyTorch no está disponible; se usará CPU.")
        return "cpu"

    def load_model(self) -> None:
        """Load the Whisper model into memory.

        This call is idempotent: if the model is already loaded it returns
        immediately without reloading. This is important for batch
        processing, where a single engine instance is reused across many
        files and the model must only be loaded once.

        Raises:
            RuntimeError: If the model fails to load (e.g. invalid model
                name, insufficient memory, or missing dependencies).
        """
        if self._model is not None:
            return

        logger.info(
            "Loading Whisper model '%s' on device '%s' (compute_type=%s)",
            self.model_size,
            self.device,
            self.compute_type,
        )
        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        except Exception as exc:  # noqa: BLE001 - surface any load failure to the caller
            logger.exception("Failed to load Whisper model '%s'", self.model_size)
            raise RuntimeError(
                f"No se pudo cargar el modelo Whisper '{self.model_size}': {exc}"
            ) from exc

    def transcribe(
        self,
        audio_path: str | Path,
        language: Optional[str] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> List[TranscriptSegment]:
        """Transcribe an audio or video file into timestamped text segments.

        Args:
            audio_path: Path to the audio or video file to transcribe.
            language: Optional ISO-639-1 language code to force (e.g. ``"es"``).
                If ``None``, the language is auto-detected by Whisper.
            progress_callback: Optional callable invoked with human-readable
                status strings as the transcription progresses.

        Returns:
            A list of :class:`TranscriptSegment` objects ordered by start time.

        Raises:
            RuntimeError: If transcription fails for any reason.
            FileNotFoundError: If ``audio_path`` does not exist.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"El archivo de audio no existe: {audio_path}")

        if self._model is None:
            self.load_model()

        if progress_callback:
            progress_callback("Transcribiendo...")

        logger.info("Starting transcription of '%s'", audio_path)

        try:
            segments_iter, info = self._model.transcribe(  # type: ignore[union-attr]
                str(audio_path),
                language=language,
                vad_filter=True,
                beam_size=5,
            )

            segments: List[TranscriptSegment] = []
            for segment in segments_iter:
                text = segment.text.strip()
                if not text:
                    continue
                segments.append(
                    TranscriptSegment(
                        start=segment.start,
                        end=segment.end,
                        text=text,
                    )
                )

            logger.info(
                "Transcription finished: %d segments, language='%s'",
                len(segments),
                getattr(info, "language", "unknown"),
            )
            return segments

        except Exception as exc:  # noqa: BLE001
            logger.exception("Transcription failed for '%s'", audio_path)
            raise RuntimeError(f"Error durante la transcripción: {exc}") from exc
