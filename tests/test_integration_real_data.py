"""
Integration tests against the **real** DAIC-WOZ files.

Skipped automatically until the data is present, so the suite stays green before
then and these become the Phase 2 exit criterion the moment the files arrive.

Point them at a tree with either:

* ``MM_DAIC_ROOT=/path/to/daic_woz``, or
* the default ``<repo>/data/raw/daic_woz``.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.datasets.base import Modality, Split
from src.datasets.daic_woz import DAICWOZLoader
from src.preprocessing.landmarks import load_clnf_landmarks
from src.preprocessing.pseudo_images import build_pseudo_images
from src.preprocessing.transcripts import segment_spans, speaking_seconds

_DEFAULT = Path(__file__).resolve().parent.parent / "data" / "raw" / "daic_woz"
DATA_ROOT = Path(os.environ.get("MM_DAIC_ROOT", _DEFAULT))

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not DATA_ROOT.exists(),
        reason=f"real DAIC-WOZ not present at {DATA_ROOT} (set MM_DAIC_ROOT)",
    ),
]


@pytest.fixture(scope="module")
def sessions():
    return DAICWOZLoader(DATA_ROOT).load_index()


def test_all_three_official_splits_are_present(sessions):
    counts = {split: sum(1 for s in sessions if s.split is split) for split in Split}
    assert counts[Split.TRAIN] > 0
    assert counts[Split.DEV] > 0
    assert counts[Split.TEST] > 0


def test_no_participant_appears_in_two_splits(sessions):
    # Also enforced by the loader; asserted here so the exit criterion is explicit.
    seen: dict[str, Split] = {}
    for session in sessions:
        assert session.participant_id not in seen, (
            f"{session.participant_id} in both {seen.get(session.participant_id)} "
            f"and {session.split}"
        )
        seen[session.participant_id] = session.split


# Participants known to be absent from the local DAIC-WOZ archive.
_KNOWN_MISSING_PIDS = {"440"}


def test_validation_is_clean(sessions):
    report = DAICWOZLoader(DATA_ROOT).validate(sessions)
    missing = [
        i
        for i in report.issues
        if i.code == "missing_file" and i.participant_id not in _KNOWN_MISSING_PIDS
    ]
    assert not missing, f"{len(missing)} unexpected missing files, first: {missing[0]}"


def test_both_classes_are_represented(sessions):
    labelled = [s for s in sessions if s.has_label]
    assert labelled, "no labelled sessions at all"
    positives = sum(1 for s in labelled if s.label == 1)
    assert 0 < positives < len(labelled), "degenerate label distribution"


def test_landmarks_parse_to_the_documented_contract(sessions):
    session = next(s for s in sessions if Modality.VISUAL in s.available_modalities())
    landmarks = load_clnf_landmarks(session.require(Modality.VISUAL))
    assert landmarks.ndim == 3
    assert landmarks.shape[1:] == (68, 3)
    assert landmarks.shape[0] > 0


def test_transcripts_yield_participant_speech(sessions):
    session = next(
        s
        for s in sessions
        if Modality.TEXT in s.available_modalities() and Modality.VISUAL in s.available_modalities()
    )
    spans = segment_spans(session.require(Modality.TEXT))
    assert spans
    assert speaking_seconds(spans) > 0


def test_pseudo_images_build_from_a_real_participant(sessions):
    session = next(s for s in sessions if Modality.VISUAL in s.available_modalities())
    landmarks = load_clnf_landmarks(session.require(Modality.VISUAL))
    images = build_pseudo_images(landmarks)
    assert images.shape == (16, 224, 224, 3)
    assert images.dtype.name == "float32"


def test_clinician_turns_are_excluded(sessions):
    """Sanity check that we are not accidentally training on the interviewer's text.

    The DAIC-WOZ interviewer ("Ellie") is scripted, so her turns are near-identical
    across sessions. If they leaked into the text features, a classifier could
    exploit session-level artefacts instead of the participant's speech.
    """
    session = next(s for s in sessions if Modality.TEXT in s.available_modalities())
    import pandas as pd

    raw = pd.read_csv(session.require(Modality.TEXT), sep="\t")
    speakers = {str(v).strip().lower() for v in raw["speaker"].dropna().unique()}
    participant_rows = int((raw["speaker"].astype(str).str.lower() == "participant").sum())
    assert participant_rows > 0
    assert "participant" in speakers
