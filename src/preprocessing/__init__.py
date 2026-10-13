"""
Preprocessing: raw dataset files -> model-ready arrays.

Modules
-------
``landmarks``
    CLNF ``*_CLNF_features3D.txt`` -> ``(T, 68, 3)`` float32. Defines the contract
    the reference repository was missing.
``pseudo_images``
    ``(T, 68, 3)`` -> ``(16, 224, 224, 3)``, reproducing Paper A's released
    behaviour (settles blocker A1).
``transcripts``
    Participant utterance spans, reusing the baseline implementation in
    ``src/extract_features.py`` plus validation it lacked.

Audio and text feature extraction are **not** reimplemented here: the baseline
``src/extract_features.py`` already does COVAREP and transformer-embedding
extraction with a working entry point, and duplicating it would create a second
definition to keep in sync.
"""
from __future__ import annotations

from .landmarks import (
    EXPECTED_LANDMARKS,
    LandmarkFormatError,
    clip_time_range,
    load_clnf_landmarks,
)
from .pseudo_images import (
    DEFAULT_FRAMES,
    DEFAULT_IMAGE_SIZE,
    PseudoImageError,
    build_pseudo_images,
    landmarks_to_frame,
    to_chw,
)
from .transcripts import TranscriptError, segment_spans, speaking_seconds

__all__ = [
    "DEFAULT_FRAMES",
    "DEFAULT_IMAGE_SIZE",
    "EXPECTED_LANDMARKS",
    "LandmarkFormatError",
    "PseudoImageError",
    "TranscriptError",
    "build_pseudo_images",
    "clip_time_range",
    "landmarks_to_frame",
    "load_clnf_landmarks",
    "segment_spans",
    "speaking_seconds",
    "to_chw",
]
