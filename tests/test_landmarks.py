"""CLNF landmark parsing -- the contract Paper A's own repository was missing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.preprocessing.landmarks import (
    EXPECTED_LANDMARKS,
    LandmarkFormatError,
    clip_time_range,
    load_clnf_landmarks,
    landmark_columns,
)
from tests.factories import write_clnf


def test_shape_is_T_68_3(tmp_path: Path):
    path = write_clnf(tmp_path / "300_CLNF_features3D.txt", seconds=12.0, fps=30.0)
    landmarks = load_clnf_landmarks(path)

    assert landmarks.ndim == 3
    assert landmarks.shape == (360, EXPECTED_LANDMARKS, 3)
    assert landmarks.dtype == np.float32


def test_success_filtering_drops_tracker_failures(tmp_path: Path):
    # Frames where the tracker had not locked on carry stale coordinates; keeping
    # them would inject duplicated samples into the sequence.
    path = write_clnf(tmp_path / "300_CLNF_features3D.txt", seconds=12.0, success_until=100)
    assert load_clnf_landmarks(path).shape[0] == 100
    assert load_clnf_landmarks(path, require_success=False).shape[0] == 360


def test_missing_success_column_is_reported(tmp_path: Path):
    path = tmp_path / "no_success.txt"
    landmarks = np.zeros((5, EXPECTED_LANDMARKS * 3), dtype=np.float32)
    header = " ".join(
        [f"x{j}" for j in range(EXPECTED_LANDMARKS)]
        + [f"y{j}" for j in range(EXPECTED_LANDMARKS)]
        + [f"z{j}" for j in range(EXPECTED_LANDMARKS)]
    )
    np.savetxt(path, landmarks, header=header, comments="", delimiter=" ")

    with pytest.raises(LandmarkFormatError, match="no 'success' column"):
        load_clnf_landmarks(path, require_success=True)
    # ...and it still works when the caller accepts unfiltered frames.
    assert load_clnf_landmarks(path, require_success=False).shape == (5, EXPECTED_LANDMARKS, 3)


def test_2d_landmark_file_is_rejected(tmp_path: Path):
    # A *_CLNF_features.txt (x, y only) must not be silently read as 3-D.
    path = write_clnf(tmp_path / "300_CLNF_features.txt", axes=("x", "y"))
    with pytest.raises(LandmarkFormatError, match="missing landmark axis columns"):
        load_clnf_landmarks(path)


def test_unexpected_landmark_count_is_rejected(tmp_path: Path):
    path = write_clnf(tmp_path / "300_CLNF_features3D.txt", n_landmarks=10)
    with pytest.raises(LandmarkFormatError, match="expected 68 landmarks"):
        load_clnf_landmarks(path)


def test_missing_file_is_reported(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="landmark file not found"):
        load_clnf_landmarks(tmp_path / "absent.txt")


def test_landmark_columns_are_index_sorted():
    columns = ["timestamp", "x10", "x2", "x0", "y1", "y0", "z1", "z0", "success"]
    grouped = landmark_columns(columns)
    assert grouped["x"] == ["x0", "x2", "x10"]  # numeric, not lexicographic
    assert grouped["y"] == ["y0", "y1"]
    assert grouped["z"] == ["z0", "z1"]


def test_landmark_columns_tolerate_underscores_and_case():
    grouped = landmark_columns(["X_0", "Y_1", "Z_2"])
    assert grouped["x"] == ["X_0"]
    assert grouped["y"] == ["Y_1"]
    assert grouped["z"] == ["Z_2"]


def test_clip_time_range_keeps_only_speech_frames():
    landmarks = np.arange(10 * 68 * 3, dtype=np.float32).reshape(10, 68, 3)
    timestamps = np.arange(10, dtype=float)  # one frame per second
    clipped = clip_time_range(landmarks, timestamps, [(2.0, 4.0)])
    assert clipped.shape == (3, 68, 3)
    np.testing.assert_array_equal(clipped, landmarks[2:5])


def test_clip_time_range_merges_multiple_spans():
    landmarks = np.zeros((10, 68, 3), dtype=np.float32)
    timestamps = np.arange(10, dtype=float)
    clipped = clip_time_range(landmarks, timestamps, [(0.0, 1.0), (5.0, 6.0)])
    assert clipped.shape == (4, 68, 3)


def test_clip_time_range_raises_when_nothing_overlaps():
    # Returning zero frames would later become an all-zero feature block that looks
    # like real data; failing here keeps the bug visible.
    landmarks = np.zeros((10, 68, 3), dtype=np.float32)
    timestamps = np.arange(10, dtype=float)
    with pytest.raises(LandmarkFormatError, match="no landmark frames fall inside"):
        clip_time_range(landmarks, timestamps, [(100.0, 200.0)])


def test_clip_time_range_rejects_mismatched_lengths():
    landmarks = np.zeros((10, 68, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="disagree"):
        clip_time_range(landmarks, np.arange(5, dtype=float), [(0.0, 1.0)])
