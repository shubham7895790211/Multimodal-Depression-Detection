"""
DAIC-WOZ (2017) loader.

Layout
------
The release nests each session in its own folder::

    <root>/
      train_split_Depression_AVEC2017.csv
      dev_split_Depression_AVEC2017.csv
      full_test_split.csv
      300_P/300_TRANSCRIPT.csv
      300_P/300_COVAREP.csv
      300_P/300_CLNF_features3D.txt
      ...

Some redistributions flatten the session folder away. Both are supported and the
detected layout is reported, because "which layout was it?" is exactly the kind of
detail that silently changes an experiment.

Splits
------
We use the **official** participant splits (decision A11, 2026-10-13). The paper
claims to use them; its released code actually uses a random stratified 80/20 with
seed 42 and no test set at all. Using the official files is both closer to the
paper's stated protocol and leak-free by construction.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from .base import DatasetError, DatasetLoader, Modality, Session, Split
from .validation import ValidationReport

#: modality -> the filename suffix that backs it, per participant.
MODALITY_SUFFIX: Dict[Modality, str] = {
    Modality.TEXT: "_TRANSCRIPT.csv",
    Modality.AUDIO: "_COVAREP.csv",
    Modality.VISUAL: "_CLNF_features3D.txt",
}

#: Extra files we record if present, but do not require.
OPTIONAL_SUFFIX: Dict[str, str] = {
    "formant": "_FORMANT.csv",
    "clnf_2d": "_CLNF_features.txt",
    "audio_wav": "_AUDIO.wav",
}

OFFICIAL_SPLIT_FILES: Dict[str, str] = {
    "train": "train_split_Depression_AVEC2017.csv",
    "dev": "dev_split_Depression_AVEC2017.csv",
    "test": "full_test_split.csv",
}


class DAICWOZLoader(DatasetLoader):
    name = "daic_woz"
    label_space = "phq8_daic"
    modalities = (Modality.TEXT, Modality.AUDIO, Modality.VISUAL)
    visual_feature_space = "clnf_3d_68"

    # -- index --------------------------------------------------------------

    def _find_column(self, columns: Sequence[str], needle: str) -> str:
        for c in columns:
            if needle in str(c).strip().lower():
                return str(c)
        raise DatasetError(
            f"{self.name}: no column containing {needle!r} in {list(columns)}. "
            f"The label CSV schema is not what this loader expects -- refusing to "
            f"guess."
        )

    def read_split_file(self, path: Path, split: Split) -> List[Session]:
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        pid_col = self._find_column(df.columns, "participant")
        bin_col = self._find_column(df.columns, "binary")
        score_col = self._find_column(df.columns, "score")

        sessions: List[Session] = []
        for _, row in df.iterrows():
            raw_pid = row[pid_col]
            if pd.isna(raw_pid):
                raise DatasetError(f"{path.name}: blank participant id in row {_}")
            # DS_Store / trailing-space damage is common in these CSVs; ids are
            # identifiers and must not be coerced through float.
            pid = str(raw_pid).strip()
            if pid.endswith(".0"):
                pid = pid[:-2]

            label_raw, score_raw = row[bin_col], row[score_col]
            label = None if pd.isna(label_raw) else int(label_raw)
            score = None if pd.isna(score_raw) else float(score_raw)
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

    # -- file discovery -----------------------------------------------------

    def _session_paths(self, pid: str) -> Dict[str, Path]:
        nested = self.root / f"{pid}_P"
        base = nested if nested.is_dir() else self.root
        paths: Dict[str, Path] = {}
        for modality, suffix in MODALITY_SUFFIX.items():
            candidate = base / f"{pid}{suffix}"
            # Record the expected path even when absent, so validate() can report
            # it precisely instead of just "missing".
            paths[modality.value] = candidate
        for key, suffix in OPTIONAL_SUFFIX.items():
            candidate = base / f"{pid}{suffix}"
            if candidate.exists():
                paths[key] = candidate
        return paths

    def detect_layout(self) -> str:
        for child in self.root.iterdir():
            if child.is_dir() and child.name.endswith("_P"):
                return "nested"
        if list(self.root.glob("*_TRANSCRIPT.csv")):
            return "flat"
        return "unknown"

    # -- public API ---------------------------------------------------------

    def load_index(self) -> List[Session]:
        sessions: List[Session] = []
        missing: List[str] = []
        for split_name, fname in OFFICIAL_SPLIT_FILES.items():
            path = self.root / fname
            if not path.exists():
                missing.append(fname)
                continue
            sessions.extend(self.read_split_file(path, Split.parse(split_name)))

        if not sessions:
            raise DatasetError(
                f"{self.name}: no split files found under {self.root}. Expected "
                f"{sorted(OFFICIAL_SPLIT_FILES.values())}. Datasets are never "
                f"committed to git -- see docs/data_formats.md."
            )
        if missing:
            # A partial split set is a real hazard: silently training on train+dev
            # while believing you have a test set is how leakage happens.
            raise DatasetError(
                f"{self.name}: split files missing: {missing}. Refusing to proceed "
                f"with a partial split definition."
            )

        self.assert_no_participant_leakage(sessions)
        return sessions

    def validate(self, sessions: Sequence[Session] | None = None) -> ValidationReport:
        report = ValidationReport(self.name)
        sessions = list(sessions) if sessions is not None else self.load_index()

        layout = self.detect_layout()
        report.info("layout", f"detected layout: {layout}", layout=layout)
        report.note_count("sessions", len(sessions))

        if layout == "unknown":
            report.warn(
                "layout",
                "could not identify a nested or flat session layout; file paths "
                "will be resolved as flat, which may be wrong",
            )

        unlabelled = 0
        for s in sessions:
            if not s.has_label:
                unlabelled += 1
                report.warn(
                    "unlabelled",
                    "session has no binary label (test-set labels are sometimes "
                    "withheld on re-release)",
                    participant_id=s.participant_id,
                )
            for modality in self.modalities:
                p = s.paths.get(modality.value)
                if p is None or not p.exists():
                    report.error(
                        "missing_file",
                        f"missing {modality.value} file: {p}",
                        participant_id=s.participant_id,
                    )
            if s.score is not None:
                try:
                    self.space.validate_score(s.score)
                except ValueError as exc:
                    report.error(
                        "score_range", str(exc), participant_id=s.participant_id
                    )

        report.note_count("unlabelled", unlabelled)
        for split in Split:
            report.note_count(f"split_{split.value}", len(self.sessions_for(sessions, split)))
        return report
