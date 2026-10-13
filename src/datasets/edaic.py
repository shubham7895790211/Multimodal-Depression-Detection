"""
E-DAIC (2019) loader.

E-DAIC is **not** DAIC-WOZ with a different filename. It differs in at least four
ways that matter to us, and the master prompt is explicit that we must not assume
otherwise:

1. **Different visual representation.** DAIC-WOZ ships CLNF 3-D landmarks;
   E-DAIC ships OpenFace 2.1.0 pose/gaze/action-unit columns. Different feature
   space, different dimensionality, different semantics. Paper A handles this with
   a *separate* preprocessing path, and so do we.
2. **Different label file.** The label CSV is not one of the DAIC-WOZ split files.
3. **Different participant set and split boundaries.**
4. **Different evaluation granularity.** Paper A reports E-DAIC at frame level with
   a support of ~102k, versus 33 participants for DAIC-WOZ. Those two numbers are
   not comparable and our results tables must say so.

Because we do not yet hold the data, the exact label-file names and column names are
marked UNVERIFIED. Rather than guessing and encoding a wrong assumption, this loader
**discovers** candidate files and refuses to proceed when discovery is ambiguous.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from .base import DatasetError, DatasetLoader, Modality, Session, Split
from .validation import ValidationReport

#: E-DAIC modality backends. Note VISUAL is OpenFace here, not CLNF.
MODALITY_SUFFIX: Dict[Modality, str] = {
    Modality.TEXT: "_TRANSCRIPT.csv",
    Modality.AUDIO: "_COVAREP.csv",
    Modality.VISUAL: "_OpenFace2.1.0_Pose_gaze_AUs.txt",
}

#: Candidate split-file names, most likely first. UNVERIFIED until we hold the data.
SPLIT_CANDIDATES: Dict[str, Sequence[str]] = {
    "train": ("train_split.csv", "train_split_Depression_AVEC2017.csv"),
    "dev": ("dev_split.csv", "dev_split_Depression_AVEC2017.csv"),
    "test": ("test_split.csv", "full_test_split.csv"),
}


class EDAICLoader(DatasetLoader):
    name = "edaic"
    label_space = "phq8_edaic"
    modalities = (Modality.TEXT, Modality.AUDIO, Modality.VISUAL)
    #: Deliberately different from DAIC-WOZ -- see module docstring point 1.
    visual_feature_space = "openface_2.1.0_pose_gaze_au"

    def __init__(
        self,
        root: Path | str,
        split_files: Dict[str, Path | str] | None = None,
    ) -> None:
        """``split_files`` overrides discovery: ``{"train": path, "dev": path, ...}``.

        Supply it as soon as the real filenames are known, and this loader stops
        guessing entirely.
        """
        super().__init__(root)
        self._explicit_splits = (
            {k: Path(v) for k, v in split_files.items()} if split_files else None
        )

    # -- split discovery ----------------------------------------------------

    def discover_split_files(self) -> Dict[str, Path]:
        if self._explicit_splits is not None:
            return self._explicit_splits

        found: Dict[str, Path] = {}
        for split, candidates in SPLIT_CANDIDATES.items():
            for name in candidates:
                candidate = self.root / name
                if candidate.exists():
                    found[split] = candidate
                    break

        if not found:
            present = sorted(p.name for p in self.root.glob("*.csv"))
            raise DatasetError(
                f"{self.name}: no E-DAIC split file recognised under {self.root}. "
                f"Found CSVs: {present}. Pass split_files={{...}} explicitly with "
                f"the real filenames -- this loader will not guess which CSV holds "
                f"the labels."
            )
        if len(found) < len(SPLIT_CANDIDATES):
            missing = sorted(set(SPLIT_CANDIDATES) - set(found))
            raise DatasetError(
                f"{self.name}: discovered {sorted(found)} but not {missing}. "
                f"Refusing to proceed with a partial split definition."
            )
        return found

    # -- index --------------------------------------------------------------

    def _find_column(self, columns: Sequence[str], needle: str) -> str:
        for c in columns:
            if needle in str(c).strip().lower():
                return str(c)
        raise DatasetError(
            f"{self.name}: no column containing {needle!r} in {list(columns)}. "
            f"The E-DAIC label schema differs from DAIC-WOZ; pass the correct "
            f"column mapping rather than assuming parity."
        )

    def read_split_file(self, path: Path, split: Split) -> List[Session]:
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        pid_col = self._find_column(df.columns, "participant")
        bin_col = self._find_column(df.columns, "binary")
        score_col = self._find_column(df.columns, "score")

        sessions: List[Session] = []
        for _, row in df.iterrows():
            pid = str(row[pid_col]).strip()
            if pid.endswith(".0"):
                pid = pid[:-2]
            label = None if pd.isna(row[bin_col]) else int(row[bin_col])
            score = None if pd.isna(row[score_col]) else float(row[score_col])
            if score is not None:
                self.space.validate_score(score)
            sessions.append(
                Session(
                    participant_id=pid,
                    dataset=self.name,
                    split=split,
                    label_space=self.label_space,
                    label=label,
                    score=score,
                    paths=self._session_paths(pid),
                )
            )
        return sessions

    def _session_paths(self, pid: str) -> Dict[str, Path]:
        nested = self.root / f"{pid}_P"
        base = nested if nested.is_dir() else self.root
        return {
            m.value: base / f"{pid}{suffix}" for m, suffix in MODALITY_SUFFIX.items()
        }

    def load_index(self) -> List[Session]:
        splits = self.discover_split_files()
        sessions: List[Session] = []
        for split_name, path in splits.items():
            sessions.extend(self.read_split_file(path, Split.parse(split_name)))
        self.assert_no_participant_leakage(sessions)
        return sessions

    def validate(self, sessions: Sequence[Session] | None = None) -> ValidationReport:
        report = ValidationReport(self.name)
        sessions = list(sessions) if sessions is not None else self.load_index()
        report.note_count("sessions", len(sessions))
        for s in sessions:
            if not s.has_label:
                report.warn("unlabelled", "no binary label", participant_id=s.participant_id)
            for modality in self.modalities:
                p = s.paths.get(modality.value)
                if p is None or not p.exists():
                    report.error(
                        "missing_file",
                        f"missing {modality.value} file: {p}",
                        participant_id=s.participant_id,
                    )
        return report
