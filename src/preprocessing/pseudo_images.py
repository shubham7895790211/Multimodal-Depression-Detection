"""
Landmark -> pseudo-image conversion (Paper A).

This is where Phase 1 blocker **A1** gets settled, so the reasoning is recorded
here rather than left to a comment elsewhere.

What the paper says
-------------------
"Each landmark matrix is interpolated to the fixed resolution of 224 x 224"
(section 3.1.2), from a stated 68 x 3 matrix. As written that is undefined --
interpolating a 68-row x 3-column matrix to 224 x 224 has no canonical meaning,
and no choice of axis mapping is implied by the text.

What the released code actually does
------------------------------------
`preprocessing/build_pseudo_images.py` in the authors' repository (commit 1394ed2)
treats the 68 x 3 landmark matrix as a **2-D image** and calls::

    cv2.resize(frame, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

``cv2.resize`` reads the input as (height=68, width=3) and resamples to
``dsize=(width=224, height=224)``, giving a 224 x 224 array. That stretches the
3 coordinate columns across 224 pixel columns and the 68 landmarks down 224 pixel
rows. It is geometrically meaningless -- the result is not a rendering of a face --
but it *is* defined, deterministic and reproducible, which is what A1 needed.

Two further divergences from the paper text, both confirmed in the code:

* Frames are taken as the **first 16** (``arr[0:16]``), not uniformly sampled.
* Short sequences are **zero-padded**, not repeated.

Decision A10/A11 (2026-10-13): the **code's** behaviour is the primary
implementation, because it is the only self-consistent executable artifact and the
more likely origin of the paper's reported numbers. The paper-text variants are
kept as selectable options so they can be run as ablation arms -- see ``sample``
and ``pad`` below.

Note the shapes: the reference produces ``(T, 224, 224, 3)`` (channels-last,
because OpenCV works that way), i.e. a *greyscale* image replicated across three
channels -- not three different channels. ``to_chw`` converts for PyTorch.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "DEFAULT_FRAMES",
    "DEFAULT_IMAGE_SIZE",
    "build_pseudo_images",
    "landmarks_to_frame",
    "to_chw",
    "sample_frames",
]

DEFAULT_FRAMES = 16
DEFAULT_IMAGE_SIZE = 224


class PseudoImageError(ValueError):
    """The landmark array is not in the contract this module requires."""


def _require_cv2():
    try:
        import cv2  # noqa: PLC0415 -- imported lazily so the package imports without OpenCV
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pseudo-image generation needs OpenCV (pip install opencv-python)"
        ) from exc
    return cv2


def landmarks_to_frame(
    landmark_matrix: np.ndarray,
    image_size: int = DEFAULT_IMAGE_SIZE,
    interpolation: int | None = None,
) -> np.ndarray:
    """One frame's landmarks -> ``(image_size, image_size, 3)`` uint8-free float32.

    ``landmark_matrix`` is ``(68, 3)``: one (x, y, z) row per landmark. It is handed
    to ``cv2.resize`` **as a 2-D image**, exactly as the reference implementation
    does -- see the module docstring for why that is faithful even though it is not
    geometrically meaningful.

    The output is the resampled array replicated across three identical channels, so
    the "3" in the paper's "224 x 224 x 3" is channel *replication*, not three
    distinct feature planes.
    """
    cv2 = _require_cv2()
    if interpolation is None:
        interpolation = cv2.INTER_LINEAR

    matrix = np.asarray(landmark_matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise PseudoImageError(
            f"expected a 2-D (landmarks, coords) matrix, got shape {matrix.shape}"
        )
    resized = cv2.resize(matrix, (image_size, image_size), interpolation=interpolation)
    return np.repeat(np.asarray(resized, dtype=np.float32)[:, :, None], 3, axis=2)


def sample_frames(n_frames: int, frames: int, mode: str = "first") -> np.ndarray:
    """Indices of the ``frames`` frames to use from a ``n_frames``-long sequence.

    * ``"first"``  -- ``0..frames-1``, clipped. **What the reference code does.**
    * ``"uniform"`` -- ``np.linspace`` over the whole sequence. **What the paper says.**

    When ``n_frames < frames`` both modes return every available frame; padding is
    applied afterwards.
    """
    if n_frames <= 0:
        return np.empty(0, dtype=np.int64)
    if mode == "first":
        return np.arange(min(n_frames, frames), dtype=np.int64)
    if mode == "uniform":
        if n_frames >= frames:
            return np.linspace(0, n_frames - 1, frames).round().astype(np.int64)
        return np.arange(n_frames, dtype=np.int64)
    raise PseudoImageError(f"unknown sampling mode {mode!r}; use 'first' or 'uniform'")


def build_pseudo_images(
    landmarks: np.ndarray,
    frames: int = DEFAULT_FRAMES,
    image_size: int = DEFAULT_IMAGE_SIZE,
    sample: str = "first",
    pad: str = "zero",
) -> np.ndarray:
    """``(T, 68, 3)`` landmarks -> ``(frames, image_size, image_size, 3)`` float32.

    Defaults reproduce the released Paper A pipeline exactly:

    * ``sample="first"`` -- take the first ``frames`` frames.
    * ``pad="zero"`` -- zero-pad when the sequence is shorter than ``frames``.

    The paper-text alternatives are ``sample="uniform"`` and ``pad="repeat"``; they
    exist so the A10 contradiction can be measured as an ablation rather than
    argued about.
    """
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.ndim != 3:
        raise PseudoImageError(
            f"expected landmarks shaped (T, 68, 3), got {arr.shape}. This is the "
            f"exact mismatch that makes Paper A's released pipeline unrunnable: "
            f"parse CLNF files with src.preprocessing.landmarks.load_clnf_landmarks, "
            f"which returns the required 3-D array."
        )
    if arr.shape[2] != 3:
        raise PseudoImageError(
            f"expected 3 coordinate columns (x, y, z), got {arr.shape[2]}"
        )
    if arr.shape[0] == 0:
        raise PseudoImageError("cannot build pseudo-images from an empty sequence")

    idx = sample_frames(arr.shape[0], frames, mode=sample)

    built: list[np.ndarray] = [landmarks_to_frame(arr[i], image_size) for i in idx]

    if len(built) < frames:
        shortfall = frames - len(built)
        if pad == "zero":
            filler = np.zeros((image_size, image_size, 3), dtype=np.float32)
            built.extend(filler.copy() for _ in range(shortfall))
        elif pad == "repeat":
            # Repeat from the end, mirroring the paper's "repeated to length 16".
            built.extend(built[-1].copy() for _ in range(shortfall))
        else:
            raise PseudoImageError(f"unknown pad mode {pad!r}; use 'zero' or 'repeat'")

    out = np.stack(built[:frames]).astype(np.float32)
    if out.shape != (frames, image_size, image_size, 3):
        raise PseudoImageError(
            f"internal error: produced {out.shape}, expected "
            f"{(frames, image_size, image_size, 3)}"
        )
    return out


def to_chw(batch: np.ndarray) -> np.ndarray:
    """``(..., H, W, C)`` -> ``(..., C, H, W)`` for PyTorch convolutions."""
    arr = np.asarray(batch)
    if arr.ndim < 3:
        raise PseudoImageError(f"expected at least 3 dims, got {arr.shape}")
    return np.ascontiguousarray(np.moveaxis(arr, -1, -3))


def build_many(
    sequences: Iterable[np.ndarray],
    **kwargs,
) -> Sequence[np.ndarray]:
    """Convenience wrapper over :func:`build_pseudo_images` for several sequences."""
    return [build_pseudo_images(seq, **kwargs) for seq in sequences]
