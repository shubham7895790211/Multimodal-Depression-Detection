"""
CLNF landmark parsing.

The contract this module establishes
------------------------------------
Paper A's released repository contains a bug that makes its own pipeline
unrunnable: ``extract_landmarks.load_clnf`` returns a **2-D** ``(T, C)`` array
(every column in the TSV), while ``build_pseudo_images`` immediately raises
``ValueError("Expected 3D array")`` unless it receives a **3-D** ``(T, 68, 3)``
array. Nothing in that repository reshapes between them.

This module defines the missing step explicitly and documents it:

    raw ``*_CLNF_features3D.txt``  ->  ``(T, 68, 3)`` float32, one (x, y, z) per
    landmark, in landmark-index order, optionally filtered to ``success == 1``.

Downstream code may then rely on that shape rather than re-deriving it.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

#: Landmarks per face in the DAIC-WOZ CLNF features.
EXPECTED_LANDMARKS = 68

_AXIS_COLUMN = re.compile(r"^([xyz])_?(\d+)$", re.IGNORECASE)


class LandmarkFormatError(ValueError):
    """The file is not the landmark format we expect."""


def landmark_columns(columns) -> dict[str, list[str]]:
    """Group ``x0..x67`` / ``y0..y67`` / ``z0..z67`` columns by axis, index-sorted.

    Matches the convention already used by the repo baseline in
    ``src/extract_features.py`` (``c[0] in 'xyz' and c[1:].isdigit()``), but
    tolerates an optional underscore and is case-insensitive.
    """
    grouped: dict[str, list[tuple[int, str]]] = {"x": [], "y": [], "z": []}
    for col in columns:
        m = _AXIS_COLUMN.match(str(col).strip())
        if m:
            grouped[m.group(1).lower()].append((int(m.group(2)), str(col).strip()))
    return {
        axis: [name for _, name in sorted(pairs)] for axis, pairs in grouped.items()
    }


def load_clnf_landmarks(
    path: Path | str,
    *,
    require_success: bool = True,
    expected_landmarks: int = EXPECTED_LANDMARKS,
) -> np.ndarray:
    """Read a ``*_CLNF_features3D.txt`` file into ``(T, 68, 3)`` float32.

    Parameters
    ----------
    require_success:
        Keep only frames where the ``success`` column is 1, i.e. frames where the
        tracker actually locked on. Default ``True``. Frames with ``success == 0``
        carry stale coordinates from the previous frame and would inject a
        duplicate zero-motion sample into the sequence.
    expected_landmarks:
        Asserted against the file; guards against silently reading a 2-D
        (x, y only) file as though it had a z axis.

    Raises
    ------
    LandmarkFormatError
        If the file has no ``success`` column when required, or the landmark
        column count differs from ``expected_landmarks``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"landmark file not found: {path}")

    # Delimiter-sniffed read: the real DAIC-WOZ files are comma-separated with
    # capitalized headers (frame,timestamp, confidence, success, x_0,...,z_67),
    # while the synthetic test files are space-separated. sep=None lets the
    # python engine detect either. comment='#' tolerates the leading comment
    # block some tool versions emit.
    df = pd.read_csv(path, sep=None, comment="#", engine="python")
    df.columns = [str(c).strip().lower().rstrip(",") for c in df.columns]

    grouped = landmark_columns(df.columns)
    counts = {axis: len(cols) for axis, cols in grouped.items()}
    if counts["x"] == 0 or counts["y"] == 0 or counts["z"] == 0:
        raise LandmarkFormatError(
            f"{path.name}: missing landmark axis columns (found x={counts['x']}, "
            f"y={counts['y']}, z={counts['z']}). A 2-D *_CLNF_features.txt file "
            f"cannot be used as 3-D landmarks -- check which file was supplied."
        )
    if len(set(counts.values())) != 1 or counts["x"] != expected_landmarks:
        raise LandmarkFormatError(
            f"{path.name}: expected {expected_landmarks} landmarks per axis, found "
            f"{counts}. Refusing to reshape an unexpected landmark count."
        )

    if require_success:
        if "success" not in df.columns:
            raise LandmarkFormatError(
                f"{path.name}: no 'success' column to filter on (columns: "
                f"{list(df.columns)[:12]}...). Pass require_success=False to "
                f"accept unfiltered frames."
            )
        df = df[df["success"].astype(float) == 1]

    if df.empty:
        raise LandmarkFormatError(
            f"{path.name}: no usable frames after success filtering"
        )

    # Stack as (T, 68, 3): x, y, z for landmark i side by side.
    x = df[grouped["x"]].to_numpy(dtype=np.float32)
    y = df[grouped["y"]].to_numpy(dtype=np.float32)
    z = df[grouped["z"]].to_numpy(dtype=np.float32)
    landmarks = np.stack([x, y, z], axis=-1)

    if landmarks.ndim != 3 or landmarks.shape[1:] != (expected_landmarks, 3):
        # Defensive: this is the exact invariant the reference repository failed.
        raise LandmarkFormatError(
            f"{path.name}: internal error, produced {landmarks.shape}, expected "
            f"(T, {expected_landmarks}, 3)"
        )
    return np.nan_to_num(landmarks, nan=0.0, posinf=0.0, neginf=0.0)


def clip_time_range(landmarks: np.ndarray, timestamps: np.ndarray, spans) -> np.ndarray:
    """Keep only frames whose timestamp falls inside any ``(start, stop)`` span.

    Used to restrict landmarks to participant speech, matching the segmentation
    convention the baseline already applies to audio and visual features.
    """
    if landmarks.shape[0] != len(timestamps):
        raise ValueError(
            f"landmarks ({landmarks.shape[0]} frames) and timestamps "
            f"({len(timestamps)}) disagree"
        )
    mask = np.zeros(len(timestamps), dtype=bool)
    for start, stop in spans:
        mask |= (timestamps >= start) & (timestamps <= stop)
    if not mask.any():
        # Returning an empty song is worse than returning everything: downstream
        # chunking would silently emit an all-zero segment set.
        raise LandmarkFormatError(
            "no landmark frames fall inside the participant speech spans; "
            "check that transcript and landmark clocks agree (both are seconds)"
        )
    return landmarks[mask]
