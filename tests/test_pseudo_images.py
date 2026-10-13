"""Pseudo-image generation -- the behaviour that settles Phase 1 blocker A1."""
from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.pseudo_images import (
    DEFAULT_FRAMES,
    DEFAULT_IMAGE_SIZE,
    PseudoImageError,
    build_pseudo_images,
    landmarks_to_frame,
    sample_frames,
    to_chw,
)


def _sequence(n_frames: int = 40, n_landmarks: int = 68, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n_frames, n_landmarks, 3)).astype(np.float32)


# ---------------------------------------------------------------------------
# shape contract
# ---------------------------------------------------------------------------
def test_output_shape_and_dtype():
    out = build_pseudo_images(_sequence())
    assert out.shape == (DEFAULT_FRAMES, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE, 3)
    assert out.dtype == np.float32


def test_single_frame_shape():
    frame = landmarks_to_frame(_sequence(1)[0])
    assert frame.shape == (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE, 3)


def test_channels_are_replicated_not_distinct():
    # The "3" in the paper's "224 x 224 x 3" is channel replication, exactly as the
    # released code does with np.repeat -- not three distinct feature planes.
    frame = landmarks_to_frame(_sequence(1)[0])
    np.testing.assert_array_equal(frame[:, :, 0], frame[:, :, 1])
    np.testing.assert_array_equal(frame[:, :, 1], frame[:, :, 2])


def test_to_chw_shape():
    out = build_pseudo_images(_sequence())
    assert to_chw(out).shape == (DEFAULT_FRAMES, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    assert to_chw(out).flags["C_CONTIGUOUS"]


def test_generation_is_deterministic():
    sequence = _sequence()
    np.testing.assert_array_equal(
        build_pseudo_images(sequence), build_pseudo_images(sequence)
    )


# ---------------------------------------------------------------------------
# frame selection -- decision A10
# ---------------------------------------------------------------------------
def test_first_sampling_equals_truncation():
    """The released code takes arr[0:16]; later frames must not influence anything."""
    sequence = _sequence(40)
    np.testing.assert_allclose(
        build_pseudo_images(sequence), build_pseudo_images(sequence[:16])
    )


def test_first_sampling_ignores_later_frames():
    sequence = _sequence(40)
    modified = sequence.copy()
    modified[20] += 99.0
    modified[39] += 99.0
    np.testing.assert_array_equal(
        build_pseudo_images(sequence), build_pseudo_images(modified)
    )


def test_uniform_sampling_uses_the_whole_sequence():
    """The paper text says '16 uniformly sampled'; that reaches the tail."""
    sequence = _sequence(40)
    modified = sequence.copy()
    modified[39] += 99.0
    assert not np.allclose(
        build_pseudo_images(sequence, sample="uniform"),
        build_pseudo_images(modified, sample="uniform"),
    )


def test_uniform_differs_from_first_for_long_sequences():
    sequence = _sequence(40)
    assert not np.allclose(
        build_pseudo_images(sequence, sample="first"),
        build_pseudo_images(sequence, sample="uniform"),
    )


def test_sampling_modes_agree_when_sequence_is_short():
    sequence = _sequence(8)
    np.testing.assert_array_equal(
        build_pseudo_images(sequence, sample="first"),
        build_pseudo_images(sequence, sample="uniform"),
    )


def test_sample_frames_indices():
    np.testing.assert_array_equal(sample_frames(40, 16, "first"), np.arange(16))
    uniform = sample_frames(40, 16, "uniform")
    assert uniform[0] == 0 and uniform[-1] == 39 and len(uniform) == 16
    np.testing.assert_array_equal(sample_frames(8, 16, "first"), np.arange(8))
    assert sample_frames(0, 16, "first").size == 0


def test_unknown_sampling_mode_is_rejected():
    with pytest.raises(PseudoImageError, match="unknown sampling mode"):
        build_pseudo_images(_sequence(), sample="middle")


# ---------------------------------------------------------------------------
# padding of short sequences -- decision A10
# ---------------------------------------------------------------------------
def test_zero_padding_is_the_default():
    sequence = _sequence(5)
    out = build_pseudo_images(sequence)
    assert out.shape[0] == 16
    assert np.all(out[5:] == 0.0)
    # The real frames are untouched and in order.
    np.testing.assert_allclose(out[:5], build_pseudo_images(sequence[:5])[:5])


def test_repeat_padding_matches_the_paper_text():
    out = build_pseudo_images(_sequence(5), pad="repeat")
    for i in range(5, 16):
        np.testing.assert_array_equal(out[i], out[4])
    assert not np.all(out[5:] == 0.0)


def test_padding_modes_differ():
    sequence = _sequence(5)
    assert not np.allclose(
        build_pseudo_images(sequence, pad="zero"),
        build_pseudo_images(sequence, pad="repeat"),
    )


def test_unknown_pad_mode_is_rejected():
    with pytest.raises(PseudoImageError, match="unknown pad mode"):
        build_pseudo_images(_sequence(5), pad="reflect")


# ---------------------------------------------------------------------------
# input contract -- the exact failure that makes Paper A's repo unrunnable
# ---------------------------------------------------------------------------
def test_2d_input_is_rejected_with_an_actionable_message():
    with pytest.raises(PseudoImageError, match="expected landmarks shaped"):
        build_pseudo_images(_sequence(40)[:, :, 0])  # (T, 68) -- the buggy shape


def test_wrong_coordinate_count_is_rejected():
    with pytest.raises(PseudoImageError, match="3 coordinate columns"):
        build_pseudo_images(_sequence(10)[:, :, :2])


def test_empty_sequence_is_rejected():
    with pytest.raises(PseudoImageError, match="empty sequence"):
        build_pseudo_images(np.zeros((0, 68, 3), dtype=np.float32))
