"""Time formatting utilities for the transcription application."""

from __future__ import annotations


def seconds_to_timestamp(seconds: float) -> str:
    """Convert a number of seconds into an ``HH:MM:SS`` timestamp string.

    Args:
        seconds: Time in seconds (can be fractional).

    Returns:
        A string formatted as ``HH:MM:SS``.
    """
    if seconds < 0:
        seconds = 0.0

    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_duration_human(seconds: float) -> str:
    """Format a duration as a compact human string like ``16h 42m`` or ``8m 05s``.

    Args:
        seconds: Duration in seconds.

    Returns:
        A compact, human-friendly duration string.
    """
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)

    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_mmss(seconds: float) -> str:
    """Format a duration as ``M:SS`` (or ``H:MM:SS`` when an hour or more).

    Used for the per-stage time breakdown (e.g. ``8:05``).

    Args:
        seconds: Duration in seconds.

    Returns:
        A short ``M:SS`` / ``H:MM:SS`` string.
    """
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)

    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def timestamp_to_seconds(timestamp: str) -> float:
    """Convert an ``HH:MM:SS`` timestamp string back into seconds.

    Args:
        timestamp: A string formatted as ``HH:MM:SS``.

    Returns:
        The equivalent number of seconds as a float.

    Raises:
        ValueError: If the timestamp is not in the expected format.
    """
    parts = timestamp.split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid timestamp format: {timestamp!r}")

    hours, minutes, secs = (int(part) for part in parts)
    return float(hours * 3600 + minutes * 60 + secs)
