"""
Core types shared by every dataset loader.

The one rule this module enforces: **no dataset gets to assume another dataset's
schema.** DAIC-WOZ, E-DAIC, StudentSADD and Moodable have different label files,
different directory layouts, and different modality file formats. Rather than
flattening them into a lowest-common-denominator frame, each loader returns
:class:`Session` objects that carry their own provenance -- which dataset, which
split, which label space, and which concrete files back each modality.

Downstream code therefore always knows what it is looking at, and the results
tables can carry dataset / split / label-space columns automatically.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .labels import LabelSpace


class Modality(str, Enum):
    TEXT = "text"
    AUDIO = "audio"
    VISUAL = "visual"


class Split(str, Enum):
    TRAIN = "train"
    DEV = "dev"
    TEST = "test"

    @classmethod
    def parse(cls, value: str) -> "Split":
        v = str(value).strip().lower()
        if v in {"train", "training"}:
            return cls.TRAIN
        if v in {"dev", "valid", "validation"}:
            return cls.DEV
        # The DAIC-WOZ release names its held-out set "full_test"; E-DAIC uses
        # "test" for a different participant set. Normalising here keeps the
        # distinction visible at the loader instead of leaking into experiments.
        if v in {"test", "full_test"}:
            return cls.TEST
        raise ValueError(f"unrecognised split {value!r}")


@dataclass(frozen=True)
class Session:
    """One interview/session, with the files that back it.

    ``participant_id`` is kept as a ``str`` deliberately: it is an identifier, not
    a quantity. Treating it as an int invites accidental arithmetic and, worse,
    accidental ordering assumptions in split code.
    """

    participant_id: str
    dataset: str
    split: Split
    label_space: str
    label: int | None
    score: float | None
    paths: Dict[str, Path] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.label is not None and self.label not in (0, 1):
            raise ValueError(
                f"{self.participant_id}: label must be 0 or 1, got {self.label!r}"
            )

    @property
    def has_label(self) -> bool:
        return self.label is not None

    def require(self, modality: Modality) -> Path:
        """Return the file for ``modality``, or raise a message that says what is missing."""
        key = modality.value
        if key not in self.paths:
            raise FileNotFoundError(
                f"{self.dataset}/{self.participant_id}: no {key} file recorded"
            )
        path = self.paths[key]
        if not path.exists():
            raise FileNotFoundError(
                f"{self.dataset}/{self.participant_id}: {key} file not found at {path}"
            )
        return path

    def available_modalities(self) -> List[Modality]:
        return [m for m in Modality if m.value in self.paths and self.paths[m.value].exists()]


def assert_visual_compatible(
    a: "type[DatasetLoader] | DatasetLoader",
    b: "type[DatasetLoader] | DatasetLoader",
) -> None:
    """Raise if two datasets' visual features are not the same representation.

    Accepts either loader classes or loader instances, because callers usually know
    which datasets they are comparing before they have a data root to construct
    them with.

    Guards the cross-dataset experiment (E7): a visual encoder fitted on 204-d CLNF
    landmarks cannot be evaluated on OpenFace pose/gaze/AU columns, and finding that
    out through a shape error deep inside a training loop is much worse than
    finding it out here.
    """

    def _resolve(obj) -> tuple[str, str | None]:
        if isinstance(obj, type) and issubclass(obj, DatasetLoader):
            return obj.name, obj.visual_feature_space
        if isinstance(obj, DatasetLoader):
            return obj.name, obj.visual_feature_space
        raise TypeError(
            f"expected a DatasetLoader subclass or instance, got {type(obj).__name__}"
        )

    name_a, space_a = _resolve(a)
    name_b, space_b = _resolve(b)

    if space_a is None or space_b is None:
        raise DatasetError(
            f"cannot compare visual features of {name_a!r} and {name_b!r}: "
            f"one or both do not declare visual_feature_space"
        )
    if space_a != space_b:
        raise DatasetError(
            f"incompatible visual feature spaces: {name_a}={space_a!r}, "
            f"{name_b}={space_b!r}. These require separate visual encoders."
        )


class DatasetError(RuntimeError):
    """A dataset cannot be loaded at all (missing root, unreadable index, ...)."""


class DatasetLoader(ABC):
    """Base class for per-dataset loaders.

    Subclasses must declare ``name``, ``label_space`` and implement
    :meth:`load_index`. They are expected to *validate* rather than silently skip:
    a session whose files are missing is reported through :meth:`validate`, not
    dropped without trace.
    """

    #: Short dataset identifier, e.g. ``"daic_woz"``.
    name: str = ""
    #: The :class:`~src.datasets.labels.LabelSpace` key these labels live in.
    label_space: str = ""
    #: Modalities this dataset can supply.
    modalities: Sequence[Modality] = ()
    #: Which visual representation this dataset actually provides.
    #:
    #: DAIC-WOZ ships CLNF 3-D landmarks, E-DAIC ships OpenFace pose/gaze/AUs.
    #: These are *different feature spaces with different dimensionalities*, so a
    #: model trained on one cannot silently consume the other -- the master prompt
    #: is explicit that "E-DAIC provides the same input representation" must not be
    #: assumed. Recording it here lets :func:`assert_visual_compatible` catch it.
    visual_feature_space: str | None = None

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise DatasetError(
                f"{self.name}: dataset root does not exist: {self.root}. "
                f"Datasets are not committed to git; see docs/data_formats.md."
            )

    @property
    def space(self) -> LabelSpace:
        from .labels import get_label_space

        return get_label_space(self.label_space)

    @abstractmethod
    def load_index(self) -> List[Session]:
        """Return every session this dataset declares, with its split and label."""

    # -- shared helpers -----------------------------------------------------

    @staticmethod
    def sessions_for(sessions: Iterable[Session], split: Split) -> List[Session]:
        return [s for s in sessions if s.split is split]

    @staticmethod
    def assert_no_participant_leakage(sessions: Iterable[Session]) -> None:
        """Fail loudly if a participant appears in more than one split.

        This is the single most common way an evaluation number becomes a lie, so
        it is checked by the loader itself and again by the test suite.
        """
        seen: Dict[str, Split] = {}
        for s in sessions:
            prior = seen.get(s.participant_id)
            if prior is not None and prior is not s.split:
                raise DatasetError(
                    f"participant {s.participant_id} appears in both "
                    f"{prior.value!r} and {s.split.value!r} splits -- leakage"
                )
            seen[s.participant_id] = s.split

    def summary(self, sessions: Sequence[Session] | None = None) -> str:
        sessions = list(sessions) if sessions is not None else self.load_index()
        lines = [f"{self.name}: {len(sessions)} sessions  (label space: {self.label_space})"]
        for split in Split:
            part = self.sessions_for(sessions, split)
            labelled = [s for s in part if s.has_label]
            n_pos = sum(1 for s in labelled if s.label == 1)
            lines.append(
                f"  {split.value:5s}: {len(part):4d} sessions, "
                f"{len(labelled):4d} labelled, {n_pos:4d} positive"
                + ("" if len(labelled) == len(part)
                   else f"  [WARN {len(part) - len(labelled)} unlabelled]")
            )
        return "\n".join(lines)
