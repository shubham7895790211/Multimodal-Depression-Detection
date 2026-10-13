"""
StudentSADD loader.

Open problem, deliberately not resolved here
--------------------------------------------
Paper B is self-contradictory about StudentSADD's target:

* The **body text** says StudentSADD is labelled with **PHQ-9**.
* **Table 2** of the same paper says **DASS-21**.

Those are different instruments with different ranges (0-27 vs 0-42) and different
constructs. If we silently pick one, every StudentSADD number we report inherits an
unstated assumption about what the model was even trained to predict.

So this loader has **no default label space**. You must pass one explicitly, and the
choice is recorded on every :class:`Session` it produces. When the data arrives we
will inspect the actual column names and freeze the right answer -- see
``unresolved_details.md`` item B12.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from .base import DatasetError, DatasetLoader, Modality, Session, Split
from .labels import REGISTRY, get_label_space
from .validation import ValidationReport

#: The two candidate label spaces for this dataset, per the paper's own conflict.
CANDIDATE_LABEL_SPACES = ("phq9_studentsadd", "dass21_depression")

MODALITY_SUFFIX: Dict[Modality, str] = {
    Modality.TEXT: "_TRANSCRIPT.csv",
    Modality.AUDIO: "_AUDIO.wav",
    Modality.VISUAL: "_CLNF_features3D.txt",
}


class StudentSADDLoader(DatasetLoader):
    name = "studentsadd"
    modalities = (Modality.TEXT, Modality.AUDIO, Modality.VISUAL)
    visual_feature_space = "clnf_3d_68"

    def __init__(
        self,
        root: Path | str,
        label_space: str,
        label_file: Path | str | None = None,
    ) -> None:
        if label_space not in CANDIDATE_LABEL_SPACES:
            raise ValueError(
                f"StudentSADD's label space is unresolved in Paper B (body says "
                f"PHQ-9, Table 2 says DASS-21). Pass one of {CANDIDATE_LABEL_SPACES}; "
                f"got {label_space!r}."
            )
        super().__init__(root)
        self.label_space = label_space
        self.label_file = Path(label_file) if label_file else None

    def _resolve_label_file(self) -> Path:
        if self.label_file is not None:
            if not self.label_file.exists():
                raise DatasetError(f"{self.name}: label file not found: {self.label_file}")
            return self.label_file
        candidates = sorted(self.root.glob("*.csv"))
        labelled = [p for p in candidates if "label" in p.name.lower() or "phq" in p.name.lower()]
        if len(labelled) == 1:
            return labelled[0]
        raise DatasetError(
            f"{self.name}: cannot identify the label file under {self.root} "
            f"(candidates: {[p.name for p in candidates]}). Pass label_file=... "
            f"explicitly -- this loader will not guess which CSV holds the labels."
        )

    def load_index(self) -> List[Session]:
        path = self._resolve_label_file()
        df = pd.read_csv(path)
        cols = {str(c).strip().lower(): str(c).strip() for c in df.columns}

        pid_col = next((c for k, c in cols.items() if "id" in k or "participant" in k), None)
        score_col = next((c for k, c in cols.items() if "phq" in k or "dass" in k or "score" in k), None)
        split_col = next((c for k, c in cols.items() if "split" in k), None)
        if pid_col is None or score_col is None:
            raise DatasetError(
                f"{self.name}: could not find id and score columns in {path.name} "
                f"(columns: {list(df.columns)})."
            )

        space = get_label_space(self.label_space)
        sessions: List[Session] = []
        for _, row in df.iterrows():
            pid = str(row[pid_col]).strip()
            if pid.endswith(".0"):
                pid = pid[:-2]
            raw_score = row[score_col]
            score = None if pd.isna(raw_score) else float(raw_score)
            label = None
            if score is not None:
                space.validate_score(score)
                label = space.binarise(score)
            split = Split.parse(str(row[split_col])) if split_col else Split.TRAIN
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
        self.assert_no_participant_leakage(sessions)
        return sessions

    def _session_paths(self, pid: str) -> Dict[str, Path]:
        nested = self.root / pid
        base = nested if nested.is_dir() else self.root
        return {m.value: base / f"{pid}{suffix}" for m, suffix in MODALITY_SUFFIX.items()}

    def validate(self, sessions: Sequence[Session] | None = None) -> ValidationReport:
        report = ValidationReport(self.name)
        sessions = list(sessions) if sessions is not None else self.load_index()
        report.info(
            "label_space",
            f"using {self.label_space} ({REGISTRY[self.label_space].instrument}); "
            f"Paper B contradicts itself on this -- see unresolved_details.md B12",
        )
        report.note_count("sessions", len(sessions))
        for s in sessions:
            for modality in self.modalities:
                p = s.paths.get(modality.value)
                if p is None or not p.exists():
                    report.error(
                        "missing_file",
                        f"missing {modality.value} file: {p}",
                        participant_id=s.participant_id,
                    )
        return report
