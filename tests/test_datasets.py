"""Dataset loaders: index integrity, schema rejection, and validation reporting."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.datasets import build_loader
from src.datasets.base import (
    DatasetError,
    Modality,
    Split,
    assert_visual_compatible,
)
from src.datasets.daic_woz import DAICWOZLoader
from src.datasets.edaic import EDAICLoader
from src.datasets.moodable import MoodableLoader
from src.datasets.studentsadd import StudentSADDLoader
from src.datasets.validation import Severity
from tests.factories import make_daic_woz_tree


# ---------------------------------------------------------------------------
# DAIC-WOZ
# ---------------------------------------------------------------------------
def test_loads_official_splits(daic_root: Path):
    loader = DAICWOZLoader(daic_root)
    sessions = loader.load_index()

    assert len(sessions) == 8  # 4 train + 2 dev + 2 test
    assert len(loader.sessions_for(sessions, Split.TRAIN)) == 4
    assert len(loader.sessions_for(sessions, Split.DEV)) == 2
    assert len(loader.sessions_for(sessions, Split.TEST)) == 2
    assert {s.participant_id for s in sessions} == {
        "300", "301", "302", "303", "400", "401", "500", "501",
    }


def test_sessions_carry_split_and_labels(daic_root: Path):
    sessions = DAICWOZLoader(daic_root).load_index()
    by_id = {s.participant_id: s for s in sessions}

    assert by_id["301"].split is Split.TRAIN
    assert by_id["301"].label == 1
    assert by_id["301"].score == 17.0
    assert by_id["301"].label_space == "phq8_daic"
    assert by_id["301"].dataset == "daic_woz"
    assert by_id["300"].label == 0


def test_session_paths_point_at_real_files(daic_root: Path):
    by_id = {s.participant_id: s for s in DAICWOZLoader(daic_root).load_index()}
    session = by_id["300"]
    for modality in (Modality.TEXT, Modality.AUDIO, Modality.VISUAL):
        assert session.require(modality).exists()
    assert set(session.available_modalities()) == {
        Modality.TEXT, Modality.AUDIO, Modality.VISUAL,
    }


def test_flat_layout_is_supported(tmp_path: Path):
    root = make_daic_woz_tree(tmp_path / "flat", nested=False)
    loader = DAICWOZLoader(root)
    assert loader.detect_layout() == "flat"
    assert len(loader.load_index()) == 8


def test_nested_layout_is_detected(daic_root: Path):
    assert DAICWOZLoader(daic_root).detect_layout() == "nested"


def test_participant_in_two_splits_is_rejected(tmp_path: Path):
    # This is the failure mode that silently inflates a test score.
    root = make_daic_woz_tree(
        tmp_path / "leaky",
        train=(("300", 0, 3.0), ("301", 1, 17.0)),
        dev=(("300", 0, 3.0),),
        test=(("500", 0, 4.0),),
    )
    with pytest.raises(DatasetError, match="leakage"):
        DAICWOZLoader(root).load_index()


def test_missing_split_file_is_rejected(tmp_path: Path):
    root = make_daic_woz_tree(tmp_path / "partial")
    (root / "full_test_split.csv").unlink()
    # Silently training on train+dev while believing a test set exists is worse
    # than failing here.
    with pytest.raises(DatasetError, match="split files missing"):
        DAICWOZLoader(root).load_index()


def test_unexpected_label_schema_is_rejected(tmp_path: Path):
    root = make_daic_woz_tree(tmp_path / "bad_schema", create_files=False)
    pd.DataFrame({"who": [300], "outcome": [1], "points": [12.0]}).to_csv(
        root / "train_split_Depression_AVEC2017.csv", index=False
    )
    with pytest.raises(DatasetError, match="no column containing"):
        DAICWOZLoader(root).load_index()


def test_out_of_range_score_is_rejected(tmp_path: Path):
    root = make_daic_woz_tree(
        tmp_path / "bad_score", create_files=False, train=(("300", 1, 31.0),)
    )
    with pytest.raises(ValueError, match="outside PHQ-8 range"):
        DAICWOZLoader(root).load_index()


def test_validation_reports_missing_modality_files(daic_root_no_files: Path):
    report = DAICWOZLoader(daic_root_no_files).validate()
    assert not report.ok
    assert report.has_errors
    missing = [i for i in report.issues if i.code == "missing_file"]
    assert len(missing) == 8 * 3  # 8 sessions x 3 modalities
    assert all(i.severity is Severity.ERROR for i in missing)


def test_validation_is_clean_on_a_complete_tree(daic_root: Path):
    report = DAICWOZLoader(daic_root).validate()
    assert report.ok
    assert report.counts["sessions"] == 8
    assert report.counts["split_test"] == 2


def test_summary_is_human_readable(daic_root: Path):
    text = DAICWOZLoader(daic_root).summary()
    assert "daic_woz: 8 sessions" in text
    assert "phq8_daic" in text


def test_missing_root_is_reported_clearly(tmp_path: Path):
    with pytest.raises(DatasetError, match="dataset root does not exist"):
        DAICWOZLoader(tmp_path / "nope")


# ---------------------------------------------------------------------------
# cross-dataset safety
# ---------------------------------------------------------------------------
def test_visual_feature_spaces_are_declared_and_distinct():
    assert DAICWOZLoader.visual_feature_space == "clnf_3d_68"
    assert EDAICLoader.visual_feature_space == "openface_2.1.0_pose_gaze_au"


def test_incompatible_visual_spaces_are_rejected():
    # The master prompt: do not assume E-DAIC provides the same input
    # representation as DAIC-WOZ.
    with pytest.raises(DatasetError, match="incompatible visual feature spaces"):
        assert_visual_compatible(DAICWOZLoader, EDAICLoader)


# ---------------------------------------------------------------------------
# E-DAIC
# ---------------------------------------------------------------------------
def test_edaic_loads(edaic_root: Path):
    loader = EDAICLoader(edaic_root)
    sessions = loader.load_index()
    assert len(sessions) == 4
    assert {s.label_space for s in sessions} == {"phq8_edaic"}


def test_edaic_refuses_ambiguous_discovery(tmp_path: Path):
    root = tmp_path / "edaic"
    root.mkdir()
    (root / "some_random_file.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="no E-DAIC split file recognised"):
        EDAICLoader(root).load_index()


def test_edaic_refuses_a_partial_split_set(edaic_root: Path):
    (edaic_root / "test_split.csv").unlink()
    with pytest.raises(DatasetError, match="partial split definition"):
        EDAICLoader(edaic_root).load_index()


def test_edaic_accepts_explicit_split_files(edaic_root: Path):
    explicit = {
        "train": edaic_root / "train_split.csv",
        "dev": edaic_root / "dev_split.csv",
        "test": edaic_root / "test_split.csv",
    }
    loader = EDAICLoader(edaic_root, split_files=explicit)
    assert len(loader.load_index()) == 4


# ---------------------------------------------------------------------------
# StudentSADD and Moodable
# ---------------------------------------------------------------------------
def test_studentsadd_requires_an_explicit_label_space(studentsadd_root: Path):
    # Paper B says PHQ-9 in the body and DASS-21 in Table 2. Guessing would bake
    # an unstated assumption into every reported number.
    with pytest.raises(TypeError):
        StudentSADDLoader(studentsadd_root)  # type: ignore[call-arg]

    with pytest.raises(ValueError, match="unresolved in Paper B"):
        StudentSADDLoader(studentsadd_root, label_space="phq8_daic")


def test_studentsadd_uses_the_chosen_space(studentsadd_root: Path):
    loader = StudentSADDLoader(studentsadd_root, label_space="phq9_studentsadd")
    sessions = loader.load_index()
    assert {s.label_space for s in sessions} == {"phq9_studentsadd"}
    by_id = {s.participant_id: s for s in sessions}
    assert by_id["s2"].label == 1  # 14 >= 10
    assert by_id["s1"].label == 0  # 4 < 10


def test_moodable_is_explicitly_unimplemented(tmp_path: Path):
    root = tmp_path / "moodable"
    root.mkdir()
    with pytest.raises(NotImplementedError, match="schema is unknown"):
        MoodableLoader(root).load_index()


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
def test_build_loader_by_name(daic_root: Path):
    loader = build_loader("daic_woz", daic_root)
    assert isinstance(loader, DAICWOZLoader)


def test_build_loader_rejects_unknown_names(tmp_path: Path):
    with pytest.raises(KeyError, match="unknown dataset"):
        build_loader("not_a_dataset", tmp_path)
