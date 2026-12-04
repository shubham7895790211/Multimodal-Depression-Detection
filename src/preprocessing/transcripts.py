"""
Transcript segmentation.

These helpers deliberately **reuse** the implementations already in
``src/extract_features.py`` rather than reimplementing them. The baseline script's
segmentation is sound and already tuned (participant-only utterances, inclusive
time spans), and the master prompt asks us to adapt the existing repository rather
than replace working code. Duplicating it here would create two definitions that
could drift apart.

What is added on top is validation: the baseline silently returns an empty frame
when a transcript has no participant turns, which would later become an all-zero
feature block that looks like real data.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

# Re-exported from the baseline so downstream code has one import site, and so a
# single TranscriptError class object is shared: callers catching this class must
# also catch what participant_segments raises.
from ..extract_features import (  # noqa: F401
    TranscriptError,
    participant_segments,
    time_mask,
)

__all__ = [
    "TranscriptError",
    "participant_segments",
    "segment_spans",
    "speaking_seconds",
    "time_mask",
    "validate_transcript",
]


def segment_spans(path: Path | str) -> List[Tuple[float, float]]:
    """Participant utterance ``(start, stop)`` spans, in seconds.

    Raises :class:`TranscriptError` when there is no participant speech, instead of
    returning ``[]`` and letting a silent zero-vector propagate downstream.
    """
    path = Path(path)
    if not path.exists():
        raise TranscriptError(f"transcript not found: {path}")

    df = participant_segments(path)
    if df.empty:
        raise TranscriptError(
            f"{path.name}: no participant utterances. Either the file is truncated, "
            f"or the 'speaker' column does not use the expected value 'participant'."
        )
    spans = [(float(s), float(e)) for s, e in zip(df["start_time"], df["stop_time"])]
    bad = [(s, e) for s, e in spans if not (e >= s)]
    if bad:
        raise TranscriptError(f"{path.name}: {len(bad)} span(s) with stop < start, e.g. {bad[0]}")
    return spans


def speaking_seconds(spans: List[Tuple[float, float]]) -> float:
    """Total participant speech duration, merging overlaps so time is not double-counted."""
    if not spans:
        return 0.0
    ordered = sorted(spans)
    total = 0.0
    cur_start, cur_stop = ordered[0]
    for start, stop in ordered[1:]:
        if start > cur_stop:
            total += cur_stop - cur_start
            cur_start, cur_stop = start, stop
        else:
            cur_stop = max(cur_stop, stop)
    total += cur_stop - cur_start
    return float(total)


def validate_transcript(path: Path | str, min_speaking_seconds: float = 1.0) -> dict:
    """Report on a transcript without raising for soft problems.

    Returns a dict with ``n_utterances``, ``speaking_seconds`` and ``issues`` (a
    list of strings). Intended to be fed into
    :class:`src.datasets.validation.ValidationReport`.
    """
    issues: List[str] = []
    try:
        spans = segment_spans(path)
    except TranscriptError as exc:
        return {"n_utterances": 0, "speaking_seconds": 0.0, "issues": [str(exc)]}

    seconds = speaking_seconds(spans)
    if seconds < min_speaking_seconds:
        issues.append(
            f"only {seconds:.2f}s of participant speech (< {min_speaking_seconds}s)"
        )
    return {"n_utterances": len(spans), "speaking_seconds": seconds, "issues": issues}
