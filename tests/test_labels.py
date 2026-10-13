"""Label-space registry: the guard against silently equating PHQ-8, PHQ-9 and DASS-21."""
from __future__ import annotations

import pytest

from src.datasets.labels import (
    DASS21_DEPRESSION,
    PHQ8_DAIC,
    PHQ8_EDAIC,
    PHQ9_STUDENTSADD,
    Binarisation,
    IncomparableLabelError,
    get_label_space,
    require_comparable,
)


def test_registry_lookup():
    assert get_label_space("phq8_daic") is PHQ8_DAIC
    with pytest.raises(KeyError, match="unknown label space"):
        get_label_space("does_not_exist")


def test_instruments_declare_their_true_ranges():
    # PHQ-8 has 8 items (0-24); PHQ-9 has 9 (0-27). Treating them as the same
    # range is exactly the silent equivalence the master prompt forbids.
    assert (PHQ8_DAIC.score_min, PHQ8_DAIC.score_max) == (0, 24)
    assert (PHQ9_STUDENTSADD.score_min, PHQ9_STUDENTSADD.score_max) == (0, 27)
    assert PHQ8_DAIC.score_max != PHQ9_STUDENTSADD.score_max


def test_scores_outside_an_instrument_range_are_rejected():
    PHQ8_DAIC.validate_score(24.0)  # boundary is fine
    with pytest.raises(ValueError, match="outside PHQ-8 range"):
        PHQ8_DAIC.validate_score(25.0)  # possible for PHQ-9, impossible for PHQ-8

    with pytest.raises(ValueError, match="outside DASS-21"):
        DASS21_DEPRESSION.validate_score(43.0)


def test_phq8_and_phq9_are_not_comparable():
    with pytest.raises(IncomparableLabelError, match="incomparable label spaces"):
        require_comparable(PHQ8_DAIC, PHQ9_STUDENTSADD)


def test_phq8_and_dass21_are_not_comparable():
    with pytest.raises(IncomparableLabelError):
        require_comparable(PHQ8_DAIC, DASS21_DEPRESSION)


def test_edaic_and_daic_share_an_instrument_but_differ_by_key():
    # Same instrument and threshold, so they ARE poolable if you say why...
    assert PHQ8_DAIC.is_comparable_to(PHQ8_EDAIC)
    require_comparable(PHQ8_DAIC, PHQ8_EDAIC)
    # ...but the keys differ, so an experiment log still distinguishes them.
    assert PHQ8_DAIC.key != PHQ8_EDAIC.key


def test_justification_overrides_the_refusal():
    # E7 (cross-dataset generalisation) needs this. The override must be explicit
    # and non-empty so the reason ends up in the run log.
    require_comparable(PHQ8_DAIC, PHQ9_STUDENTSADD, justification="E7 exploratory pooling")
    with pytest.raises(IncomparableLabelError, match="non-empty"):
        require_comparable(PHQ8_DAIC, PHQ9_STUDENTSADD, justification="   ")


def test_threshold_binarisation():
    assert PHQ9_STUDENTSADD.binarise(9.0) == 0
    assert PHQ9_STUDENTSADD.binarise(10.0) == 1


def test_provided_labels_refuse_to_be_re_derived():
    # DAIC-WOZ ships the binary label; re-thresholding it would silently redefine
    # the target and break comparability with published work.
    assert PHQ8_DAIC.binarisation is Binarisation.PROVIDED
    with pytest.raises(ValueError, match="must come from the dataset file"):
        PHQ8_DAIC.binarise(17.0)
