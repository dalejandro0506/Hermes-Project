"""Sequential batch processing of a folder of media files.

The :class:`BatchProcessor` discovers media files in a source folder and
processes them **one after another** (no parallelism) using a single,
reused :class:`~pipeline.TranscriptionPipeline` instance so the heavy models
are loaded only once for the whole batch.

Design priorities (per spec): stability, moderate RAM/VRAM usage and easy
debugging. Each file is isolated: if one fails, the error is logged, the file
is marked :attr:`FileStatus.ERROR` and the batch continues with the next one.

Resume support: if both ``<name>.docx`` and ``<name>.xlsx`` already exist in
the destination folder, the file is marked :attr:`FileStatus.SKIPPED` so an
interrupted batch can be re-run without repeating work.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional

from export.docx_export import export_docx
from export.excel_export import export_xlsx
from export.txt_export import export_txt
from pipeline import TranscriptionPipeline
from transcription.whisper_engine import WhisperEngine
from utils import run_stats
from utils.logger import get_logger
from utils.media_utils import probe_duration_seconds

logger = get_logger(__name__)

# Supported output formats: name -> (export function, file extension).
EXPORTERS = {
    "txt": (export_txt, ".txt"),
    "docx": (export_docx, ".docx"),
    "xlsx": (export_xlsx, ".xlsx"),
}

# Default output formats when none are specified.
DEFAULT_FORMATS = frozenset({"docx", "xlsx"})

# Deterministic order in which formats are written.
_FORMAT_ORDER = ("txt", "docx", "xlsx")

# Media extensions considered for batch processing.
MEDIA_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
    ".opus",
    ".wma",
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
}


class FileStatus(str, Enum):
    """Lifecycle status of a file in the batch queue."""

    PENDING = "Pendiente"
    PROCESSING = "Procesando"
    COMPLETED = "Completado"
    ERROR = "Error"
    SKIPPED = "Omitido"


@dataclass
class BatchFile:
    """A single file in the batch queue and its processing state."""

    path: Path
    duration_seconds: Optional[float] = None
    status: FileStatus = FileStatus.PENDING
    error: Optional[str] = None
    elapsed_seconds: Optional[float] = None

    @property
    def name(self) -> str:
        """The file name (with extension)."""
        return self.path.name

    @property
    def base_name(self) -> str:
        """The file name without extension (used for output names)."""
        return self.path.stem


def discover_media_files(source_dir: str | Path) -> List[Path]:
    """Return media files directly inside ``source_dir``, sorted by name.

    Args:
        source_dir: Folder to scan (non-recursive).

    Returns:
        A sorted list of media file paths.
    """
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        return []

    files = [
        entry
        for entry in source_dir.iterdir()
        if entry.is_file() and entry.suffix.lower() in MEDIA_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def outputs_exist(dest_dir: str | Path, base_name: str, formats) -> bool:
    """Return ``True`` if **all** selected output formats already exist.

    Used for resume support: a file is only considered "already processed"
    when every requested output format is present in the destination folder.

    Args:
        dest_dir: Destination folder.
        base_name: Output base name (file stem).
        formats: Iterable of selected format names (e.g. ``{"docx", "xlsx"}``).
    """
    formats = set(formats)
    if not formats:
        return False
    dest_dir = Path(dest_dir)
    return all(
        (dest_dir / f"{base_name}{EXPORTERS[fmt][1]}").exists()
        for fmt in formats
        if fmt in EXPORTERS
    )


# Callback type aliases (all optional; invoked from the worker thread).
FileCallback = Callable[[int, BatchFile], None]
ProgressCallback = Callable[[int, int], None]
StatusCallback = Callable[[str], None]
FinishedCallback = Callable[[], None]


class BatchProcessor:
    """Discovers and sequentially processes a folder of media files."""

    def __init__(
        self,
        source_dir: str | Path,
        dest_dir: str | Path,
        whisper_model: str,
        huggingface_token: str,
        device: Optional[str] = None,
        formats: Optional[set] = None,
        on_file_update: Optional[FileCallback] = None,
        on_progress: Optional[ProgressCallback] = None,
        on_status: Optional[StatusCallback] = None,
        on_finished: Optional[FinishedCallback] = None,
    ) -> None:
        """Initialize the batch processor.

        Args:
            source_dir: Folder containing the input media files.
            dest_dir: Folder where ``.docx`` and ``.xlsx`` outputs are written.
            whisper_model: Whisper model name to use for the whole batch.
            huggingface_token: Hugging Face token for diarization (may be
                empty to disable diarization).
            device: Inference device; auto-detected when ``None``.
            formats: Output formats to generate per file (subset of
                ``{"txt", "docx", "xlsx"}``). Defaults to ``{"docx", "xlsx"}``.
            on_file_update: Called as ``(index, BatchFile)`` whenever a file's
                status changes.
            on_progress: Called as ``(done, total)`` after each file finishes
                (including skipped files).
            on_status: Called with a human-readable activity string.
            on_finished: Called once when the whole batch completes or is
                cancelled.
        """
        self.source_dir = Path(source_dir)
        self.dest_dir = Path(dest_dir)
        self.whisper_model = whisper_model
        self.huggingface_token = huggingface_token
        self.device = device or WhisperEngine.detect_device()
        self.formats = set(formats) if formats else set(DEFAULT_FORMATS)

        self.on_file_update = on_file_update
        self.on_progress = on_progress
        self.on_status = on_status
        self.on_finished = on_finished

        self.files: List[BatchFile] = []
        self._cancel = False

    # ------------------------------------------------------------------
    # Discovery / estimation
    # ------------------------------------------------------------------
    def scan(self) -> List[BatchFile]:
        """Discover media files and probe their durations.

        Files whose outputs already exist in the destination folder are
        pre-marked as :attr:`FileStatus.SKIPPED`.

        Returns:
            The list of :class:`BatchFile` objects (also stored on the
            instance as :attr:`files`).
        """
        files: List[BatchFile] = []
        for path in discover_media_files(self.source_dir):
            batch_file = BatchFile(path=path)
            batch_file.duration_seconds = probe_duration_seconds(path)
            if outputs_exist(self.dest_dir, batch_file.base_name, self.formats):
                batch_file.status = FileStatus.SKIPPED
            files.append(batch_file)

        self.files = files
        return files

    def total_duration_seconds(self) -> float:
        """Total known duration across all discovered files, in seconds."""
        return sum(f.duration_seconds or 0.0 for f in self.files)

    def remaining_durations(self) -> List[float]:
        """Durations of files still pending/processing (for estimation)."""
        return [
            f.duration_seconds or 0.0
            for f in self.files
            if f.status in (FileStatus.PENDING, FileStatus.PROCESSING)
        ]

    def estimate_remaining(self) -> run_stats.BatchEstimate:
        """Estimate remaining processing time using historical statistics."""
        return run_stats.estimate_batch(
            self.whisper_model, self.device, self.remaining_durations()
        )

    def cancel(self) -> None:
        """Request cancellation; the batch stops after the current file."""
        self._cancel = True

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Process the whole batch sequentially (blocking).

        Intended to be called from a background thread. UI callbacks are
        invoked directly; the caller is responsible for marshalling them onto
        the UI thread if needed.
        """
        if not self.files:
            self.scan()

        try:
            self.dest_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.exception("No se pudo crear la carpeta de destino")
            self._emit_status(f"Error: no se pudo crear la carpeta de destino ({exc}).")
            self._emit_finished()
            return

        total = len(self.files)
        done = 0

        # Pre-count already-skipped files (resume) toward progress.
        for index, batch_file in enumerate(self.files):
            if batch_file.status == FileStatus.SKIPPED:
                done += 1
                self._emit_file(index, batch_file)
        if done:
            self._emit_progress(done, total)

        # A single pipeline instance => models loaded once for the whole batch.
        pipeline: Optional[TranscriptionPipeline] = None

        for index, batch_file in enumerate(self.files):
            if self._cancel:
                self._emit_status("Lote cancelado.")
                break

            if batch_file.status == FileStatus.SKIPPED:
                continue

            batch_file.status = FileStatus.PROCESSING
            self._emit_file(index, batch_file)
            self._emit_status(f"Procesando: {batch_file.name}")

            try:
                if pipeline is None:
                    self._emit_status("Cargando modelos (una sola vez)...")
                    pipeline = TranscriptionPipeline(
                        whisper_model=self.whisper_model,
                        huggingface_token=self.huggingface_token,
                        device=self.device,
                    )

                timings: Dict[str, float] = {}
                file_start = time.perf_counter()

                segments = pipeline.run(
                    batch_file.path,
                    progress_callback=lambda msg, name=batch_file.name: self._emit_status(
                        f"{name}: {msg}"
                    ),
                    timings=timings,
                )

                export_start = time.perf_counter()
                for fmt in _FORMAT_ORDER:
                    if fmt in self.formats:
                        export_func, extension = EXPORTERS[fmt]
                        output_path = self.dest_dir / f"{batch_file.base_name}{extension}"
                        export_func(segments, output_path)
                timings["exportacion"] = time.perf_counter() - export_start

                batch_file.elapsed_seconds = time.perf_counter() - file_start
                batch_file.status = FileStatus.COMPLETED

                # Record statistics for future estimates (only when we know
                # the audio duration, otherwise the data point is useless).
                if batch_file.duration_seconds:
                    run_stats.record_run(
                        model=self.whisper_model,
                        device=self.device,
                        audio_seconds=batch_file.duration_seconds,
                        timings=timings,
                    )

                logger.info(
                    "Batch file completed: '%s' in %.1fs",
                    batch_file.name,
                    batch_file.elapsed_seconds,
                )

            except Exception as exc:  # noqa: BLE001 - isolate per-file failures
                logger.exception("Batch file failed: '%s'", batch_file.name)
                batch_file.status = FileStatus.ERROR
                batch_file.error = str(exc)

            self._emit_file(index, batch_file)
            done += 1
            self._emit_progress(done, total)

        if not self._cancel:
            self._emit_status("Lote finalizado.")
        self._emit_finished()

    # ------------------------------------------------------------------
    # Callback helpers
    # ------------------------------------------------------------------
    def _emit_file(self, index: int, batch_file: BatchFile) -> None:
        if self.on_file_update:
            self.on_file_update(index, batch_file)

    def _emit_progress(self, done: int, total: int) -> None:
        if self.on_progress:
            self.on_progress(done, total)

    def _emit_status(self, message: str) -> None:
        if self.on_status:
            self.on_status(message)

    def _emit_finished(self) -> None:
        if self.on_finished:
            self.on_finished()
