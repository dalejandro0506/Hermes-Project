"""Historical run statistics and processing-time estimation.

Every completed transcription run is appended to a JSONL history file
(:data:`HISTORY_PATH`) recording the model, device, audio duration and the
per-stage timings. Those records are then used to estimate the processing
time of new files for a given ``(model, device)`` combination.

Each record uses the schema requested by the product spec::

    {
      "timestamp": "2026-06-13T16:35:18",
      "modelo": "small",
      "device": "cpu",
      "duracion_audio_seg": 1800,
      "tiempo_total_seg": 660,
      "etapas_seg": {
        "extraccion": 20,
        "diarizacion": 135,
        "transcripcion": 485,
        "exportacion": 20
      }
    }

When there is not enough history for a combination, conservative *base
factors* are used as a fallback so an estimate is always available.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping

from utils.logger import get_logger

logger = get_logger(__name__)

HISTORY_PATH = Path(__file__).resolve().parent.parent / "run_history.jsonl"

# Processing stages, in chronological order. Kept in Spanish to match the UI.
STAGES = ("extraccion", "diarizacion", "transcripcion", "exportacion")

# Minimum number of historical runs required before history-based estimates
# are trusted for a given (model, device). Below this, base factors are used.
MIN_RUNS_FOR_HISTORY = 1

# Base real-time factors (processing_seconds / audio_seconds) used as a
# fallback when there is no history. These are deliberately conservative and
# get superseded as soon as real runs are recorded.
_BASE_TOTAL_FACTORS_CPU: Dict[str, float] = {
    "tiny": 0.5,
    "base": 0.8,
    "small": 1.3,
    "medium": 3.2,
    "large-v3": 6.5,
}
_BASE_TOTAL_FACTORS_GPU: Dict[str, float] = {
    "tiny": 0.06,
    "base": 0.09,
    "small": 0.14,
    "medium": 0.35,
    "large-v3": 0.7,
}
_DEFAULT_FACTOR_CPU = 2.0
_DEFAULT_FACTOR_GPU = 0.3

# Approximate share of the total time per stage, used to split a total
# estimate into stages when no per-stage history is available.
_BASE_STAGE_SHARE: Dict[str, float] = {
    "extraccion": 0.03,
    "diarizacion": 0.20,
    "transcripcion": 0.74,
    "exportacion": 0.03,
}

_lock = threading.Lock()


@dataclass
class Estimate:
    """An estimate for a single file.

    Attributes:
        audio_seconds: Duration of the source audio, in seconds.
        total_seconds: Estimated total processing time, in seconds.
        stages: Estimated seconds per stage (see :data:`STAGES`).
        n_runs: Number of historical runs the estimate is based on
            (``0`` when base factors were used).
        source: ``"history"`` if derived from past runs, ``"base"`` if from
            the fallback factors.
        model: Whisper model the estimate is for.
        device: Device the estimate is for (``"cpu"`` / ``"cuda"``).
    """

    audio_seconds: float
    total_seconds: float
    stages: Dict[str, float]
    n_runs: int
    source: str
    model: str
    device: str


@dataclass
class BatchEstimate:
    """An aggregated estimate for a list of files."""

    total_seconds: float
    stages: Dict[str, float]
    n_runs: int
    source: str
    model: str
    device: str


def _base_total_factor(model: str, device: str) -> float:
    """Return the fallback real-time factor for a model/device combination."""
    if device == "cuda":
        return _BASE_TOTAL_FACTORS_GPU.get(model, _DEFAULT_FACTOR_GPU)
    return _BASE_TOTAL_FACTORS_CPU.get(model, _DEFAULT_FACTOR_CPU)


def record_run(
    model: str,
    device: str,
    audio_seconds: float,
    timings: Mapping[str, float],
    history_path: Path | str = HISTORY_PATH,
) -> Dict[str, object]:
    """Append a completed run to the history file.

    Args:
        model: Whisper model used (e.g. ``"small"``).
        device: Device used (``"cpu"`` or ``"cuda"``).
        audio_seconds: Duration of the processed audio, in seconds.
        timings: Mapping of stage name -> elapsed seconds. Unknown stages are
            ignored; missing stages are recorded as ``0``.
        history_path: Path to the JSONL history file.

    Returns:
        The record that was written (also returned when writing fails).
    """
    etapas = {stage: round(float(timings.get(stage, 0.0)), 2) for stage in STAGES}
    record: Dict[str, object] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "modelo": model,
        "device": device,
        "duracion_audio_seg": round(float(audio_seconds), 2),
        "tiempo_total_seg": round(float(sum(etapas.values())), 2),
        "etapas_seg": etapas,
    }

    try:
        with _lock:
            with open(history_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info(
            "Run recorded: %s+%s audio=%.0fs total=%.0fs",
            model,
            device,
            record["duracion_audio_seg"],
            record["tiempo_total_seg"],
        )
    except OSError as exc:
        logger.warning("No se pudo registrar la estadística de ejecución: %s", exc)

    return record


def _load_history(history_path: Path | str = HISTORY_PATH) -> List[Dict[str, object]]:
    """Read all run records from the history file (tolerant of bad lines)."""
    records: List[Dict[str, object]] = []
    path = Path(history_path)
    if not path.exists():
        return records

    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError as exc:
        logger.warning("No se pudo leer el histórico de ejecuciones: %s", exc)

    return records


def estimate(
    model: str,
    device: str,
    audio_seconds: float,
    history_path: Path | str = HISTORY_PATH,
) -> Estimate:
    """Estimate processing time for a single file.

    Uses historical runs for the same ``(model, device)`` when enough exist;
    otherwise falls back to conservative base factors.
    """
    audio_seconds = max(0.0, float(audio_seconds))

    records = [
        r
        for r in _load_history(history_path)
        if r.get("modelo") == model
        and r.get("device") == device
        and float(r.get("duracion_audio_seg", 0) or 0) > 0
    ]

    if len(records) >= MIN_RUNS_FOR_HISTORY:
        total_audio = sum(float(r["duracion_audio_seg"]) for r in records)
        total_time = sum(float(r.get("tiempo_total_seg", 0.0)) for r in records)
        factor = total_time / total_audio if total_audio else _base_total_factor(model, device)
        total = factor * audio_seconds

        stages: Dict[str, float] = {}
        for stage in STAGES:
            stage_total = sum(
                float((r.get("etapas_seg") or {}).get(stage, 0.0)) for r in records
            )
            stages[stage] = (stage_total / total_audio) * audio_seconds if total_audio else 0.0

        # Older records may lack per-stage data; fall back to a share split.
        if sum(stages.values()) <= 0 and total > 0:
            stages = {stage: total * _BASE_STAGE_SHARE[stage] for stage in STAGES}

        return Estimate(audio_seconds, total, stages, len(records), "history", model, device)

    # Fallback: base factors.
    factor = _base_total_factor(model, device)
    total = factor * audio_seconds
    stages = {stage: total * _BASE_STAGE_SHARE[stage] for stage in STAGES}
    return Estimate(audio_seconds, total, stages, len(records), "base", model, device)


def estimate_batch(
    model: str,
    device: str,
    durations: List[float],
    history_path: Path | str = HISTORY_PATH,
) -> BatchEstimate:
    """Aggregate per-file estimates into a batch estimate."""
    total = 0.0
    stages = {stage: 0.0 for stage in STAGES}
    n_runs = 0
    source = "base"

    for duration in durations:
        single = estimate(model, device, duration, history_path)
        total += single.total_seconds
        for stage in STAGES:
            stages[stage] += single.stages.get(stage, 0.0)
        n_runs = single.n_runs
        source = single.source

    return BatchEstimate(total, stages, n_runs, source, model, device)
