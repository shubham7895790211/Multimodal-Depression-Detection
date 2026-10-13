"""
Moodable loader -- interface only, deliberately unimplemented.

We know Moodable is used by the papers. We do **not** know, and cannot verify from
the papers alone:

* its directory layout,
* its label instrument and binarisation,
* whether it supplies text, audio and visual at all,
* the split protocol.

Writing a loader that guesses all four would produce code that *looks* finished and
silently reads the wrong thing. So this class documents the contract and raises
until someone inspects the real release.

To finish it, we need from the dataset: a directory listing, one example label file,
and one example session folder. Then the three methods below get filled in exactly
as in ``daic_woz.py``.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

from .base import DatasetLoader, Modality, Session
from .validation import ValidationReport

#: What is missing before this can be implemented -- surfaced in the error message
#: so the gap is actionable rather than mysterious.
REQUIRED_KNOWLEDGE = (
    "directory layout (nested <pid>_P/ or flat?)",
    "label file name and column names",
    "label instrument and binarisation (PHQ-8? PHQ-9? DASS-21? other?)",
    "split protocol (official files, or a split we must construct?)",
    "which modalities are present and in what file formats",
)


class MoodableLoader(DatasetLoader):
    name = "moodable"
    label_space = ""  # unresolved -- intentionally not set
    modalities: Sequence[Modality] = ()
    visual_feature_space = None

    def __init__(self, root: Path | str, label_space: str | None = None) -> None:
        if label_space is not None:
            self.label_space = label_space
        super().__init__(root)

    def _unimplemented(self) -> "NotImplementedError":
        return NotImplementedError(
            f"{self.name}: loader not implemented -- the dataset schema is unknown. "
            f"Before implementing, establish:\n  - "
            + "\n  - ".join(REQUIRED_KNOWLEDGE)
            + "\nInspect the real release and fill in load_index() following "
            "daic_woz.py. Do not guess."
        )

    def load_index(self) -> List[Session]:
        raise self._unimplemented()

    def validate(self, sessions: Sequence[Session] | None = None) -> ValidationReport:
        raise self._unimplemented()
