"""
Factories that build synthetic dataset trees in the documented formats.

These exist so the Phase 2 loaders can be tested **now**, before the real DAIC-WOZ
files arrive, and so the tests keep working afterwards. They write files that match
the real layouts (tab-separated transcripts, headerless COVAREP, whitespace-separated
CLNF with an x/y/z column block) without containing any real participant data.

Nothing here is a substitute for the real data: the integration tests that exercise
the real files are marked ``@pytest.mark.integration`` and skipped until the files
are present.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

N_LANDMARKS = 68
COVAREP_DIM = 74

DAIC_SPLIT_FILENAMES = {
    "train": "train_split_Depression_AVEC2017.csv",
    "dev": "dev_split_Depression_AVEC2017.csv",
    "test": "full_test_split.csv",
}


# ---------------------------------------------------------------------------
# individual modality files
# ---------------------------------------------------------------------------
def write_transcript(
    path: Path,
    n_utterances: int = 6,
    seconds_per_turn: float = 2.0,
    speaker: str = "participant",
) -> Path:
    """Tab-separated transcript in the DAIC-WOZ column layout."""
    rows = []
    t = 0.0
    for i in range(n_utterances):
        rows.append(
            {
                "start_time": round(t, 3),
                "stop_time": round(t + 1.5, 3),
                "speaker": speaker,
                "value": f"utterance number {i}",
            }
        )
        t += seconds_per_turn
        rows.append(
            {
                "start_time": round(t - 0.5, 3),
                "stop_time": round(t, 3),
                "speaker": "Ellie",
                "value": "mm hmm",
            }
        )
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


def write_covarep(
    path: Path,
    seconds: float = 12.0,
    dim: int = COVAREP_DIM,
    voiced: bool = True,
    seed: int = 0,
) -> Path:
    """Headerless COVAREP matrix at 100 Hz. Column 1 is the voiced flag."""
    n = max(1, int(round(seconds * 100)))
    rng = np.random.default_rng(seed)
    arr = rng.normal(size=(n, dim)).astype(np.float32)
    arr[:, 1] = 1.0 if voiced else 0.0
    # DataFrame.to_csv without a header reproduces the real file: numbers only.
    pd.DataFrame(arr).to_csv(path, header=False, index=False)
    return path


def write_clnf(
    path: Path,
    seconds: float = 12.0,
    fps: float = 30.0,
    n_landmarks: int = N_LANDMARKS,
    axes: Sequence[str] = ("x", "y", "z"),
    success_until: int | None = None,
    seed: int = 0,
) -> Path:
    """Whitespace-separated CLNF feature file with a ``success`` column.

    ``success_until`` sets frames ``[0, success_until)`` to success=1 and the rest
    to 0, for testing that tracker-failure frames are dropped.
    """
    n_frames = max(1, int(round(seconds * fps)))
    rng = np.random.default_rng(seed)
    coords = rng.normal(size=(n_frames, n_landmarks, len(axes))).astype(np.float32)

    data: dict[str, np.ndarray] = {
        "frame": np.arange(n_frames),
        "timestamp": np.arange(n_frames) / fps,
        "confidence": np.ones(n_frames, dtype=np.float32),
        "success": np.ones(n_frames, dtype=int),
    }
    if success_until is not None:
        data["success"] = (np.arange(n_frames) < success_until).astype(int)

    for j in range(n_landmarks):
        for axis_index, axis in enumerate(axes):
            data[f"{axis}{j}"] = coords[:, j, axis_index]

    pd.DataFrame(data).to_csv(path, sep=" ", index=False)
    return path


# ---------------------------------------------------------------------------
# whole dataset trees
# ---------------------------------------------------------------------------
def write_session(
    root: Path,
    pid: str,
    *,
    nested: bool = True,
    transcript_kwargs: dict | None = None,
    covarep_kwargs: dict | None = None,
    clnf_kwargs: dict | None = None,
    suffix_overrides: dict | None = None,
) -> Path:
    """Write the three core modality files for one participant."""
    base = (root / f"{pid}_P") if nested else root
    base.mkdir(parents=True, exist_ok=True)

    suffixes = {
        "transcript": "_TRANSCRIPT.csv",
        "covarep": "_COVAREP.csv",
        "clnf": "_CLNF_features3D.txt",
    }
    if suffix_overrides:
        suffixes.update(suffix_overrides)

    write_transcript(base / f"{pid}{suffixes['transcript']}", **(transcript_kwargs or {}))
    write_covarep(base / f"{pid}{suffixes['covarep']}", **(covarep_kwargs or {}))
    write_clnf(base / f"{pid}{suffixes['clnf']}", **(clnf_kwargs or {}))
    return base


def write_daic_splits(
    root: Path,
    splits: dict[str, Iterable[tuple[str, int | None, float | None]]],
) -> None:
    """Write the official-style split CSVs.

    Each value is an iterable of ``(participant_id, binary_label, phq8_score)``.
    A ``None`` label/score leaves the cell blank, which real releases do when test
    labels are withheld.
    """
    for split, rows in splits.items():
        df = pd.DataFrame(
            [
                {"Participant_ID": pid, "PHQ8_Binary": label, "PHQ8_Score": score}
                for pid, label, score in rows
            ]
        )
        df.to_csv(root / DAIC_SPLIT_FILENAMES[split], index=False)


def make_daic_woz_tree(
    root: Path,
    *,
    create_files: bool = True,
    nested: bool = True,
    train: Sequence[tuple[str, int, float]] = (
        ("300", 0, 3.0),
        ("301", 1, 17.0),
        ("302", 0, 5.0),
        ("303", 1, 21.0),
    ),
    dev: Sequence[tuple[str, int, float]] = (("400", 0, 6.0), ("401", 1, 15.0)),
    test: Sequence[tuple[str, int, float]] = (("500", 0, 4.0), ("501", 1, 19.0)),
    **session_kwargs,
) -> Path:
    """A complete, small, synthetic DAIC-WOZ-shaped tree."""
    root.mkdir(parents=True, exist_ok=True)
    splits = {"train": list(train), "dev": list(dev), "test": list(test)}
    write_daic_splits(root, splits)
    if create_files:
        for rows in splits.values():
            for pid, _, _ in rows:
                write_session(root, pid, nested=nested, **session_kwargs)
    return root


def make_edaic_tree(root: Path, *, create_files: bool = True) -> Path:
    """Minimal E-DAIC-shaped tree: OpenFace visual, not CLNF."""
    root.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": [("600", 0, 4.0), ("601", 1, 18.0)],
        "dev": [("700", 1, 12.0)],
        "test": [("800", 0, 2.0)],
    }
    for split, rows in splits.items():
        fname = {"train": "train_split.csv", "dev": "dev_split.csv", "test": "test_split.csv"}[split]
        pd.DataFrame(
            [{"Participant_ID": p, "PHQ8_Binary": b, "PHQ8_Score": s} for p, b, s in rows]
        ).to_csv(root / fname, index=False)

    if create_files:
        for rows in splits.values():
            for pid, _, _ in rows:
                base = root / f"{pid}_P"
                base.mkdir(parents=True, exist_ok=True)
                write_transcript(base / f"{pid}_TRANSCRIPT.csv")
                write_covarep(base / f"{pid}_COVAREP.csv")
                # OpenFace pose/gaze/AU file: a plain numeric matrix, different
                # feature space from CLNF 3-D landmarks.
                rng = np.random.default_rng(int(pid) % 1000)
                pd.DataFrame(rng.normal(size=(300, 60)).astype(np.float32)).to_csv(
                    base / f"{pid}_OpenFace2.1.0_Pose_gaze_AUs.txt", index=False
                )
    return root


def make_studentsadd_tree(root: Path, *, score_column: str = "PHQ9_score") -> Path:
    """StudentSADD-shaped tree. The score column name is parameterised because the
    paper contradicts itself (PHQ-9 in the body, DASS-21 in Table 2)."""
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        {"participant_id": "s1", score_column: 4.0, "split": "train"},
        {"participant_id": "s2", score_column: 14.0, "split": "train"},
        {"participant_id": "s3", score_column: 9.0, "split": "dev"},
    ]
    pd.DataFrame(rows).to_csv(root / "labels_studentsadd.csv", index=False)
    for r in rows:
        base = root / r["participant_id"]
        base.mkdir(parents=True, exist_ok=True)
        write_transcript(base / f"{r['participant_id']}_TRANSCRIPT.csv")
    return root
