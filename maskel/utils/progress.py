"""Formatting of run times for the console."""

from __future__ import annotations


def format_duration(seconds: float) -> str:
    """``45s``, ``3m12s``, ``2h07m``."""
    if seconds < 1:
        return "<1s"
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"
