"""
Per-dataset loaders.

Each loader is deliberately ignorant of the others' schemas. Register a dataset by
name and get a loader back; ask the loader for :class:`~src.datasets.base.Session`
objects that carry their own split, label space and file paths.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Type

from .base import (
    DatasetError,
    DatasetLoader,
    Modality,
    Session,
    Split,
    assert_visual_compatible,
)
from .daic_woz import DAICWOZLoader
from .edaic import EDAICLoader
from .labels import (
    Binarisation,
    IncomparableLabelError,
    LabelSpace,
    get_label_space,
    require_comparable,
)
from .moodable import MoodableLoader
from .studentsadd import StudentSADDLoader
from .validation import Severity, ValidationReport

#: name -> loader class. ``build_loader`` is the supported entry point.
LOADERS: Dict[str, Type[DatasetLoader]] = {
    DAICWOZLoader.name: DAICWOZLoader,
    EDAICLoader.name: EDAICLoader,
    StudentSADDLoader.name: StudentSADDLoader,
    MoodableLoader.name: MoodableLoader,
}


def build_loader(name: str, root: Path | str, **kwargs) -> DatasetLoader:
    """Construct a loader by dataset name.

    ``kwargs`` are forwarded to the loader's constructor (e.g.
    ``label_space=`` for StudentSADD, ``split_files=`` for E-DAIC).
    """
    try:
        cls = LOADERS[name]
    except KeyError:
        raise KeyError(
            f"unknown dataset {name!r}; registered: {sorted(LOADERS)}"
        ) from None
    return cls(root, **kwargs)


__all__ = [
    "Binarisation",
    "DAICWOZLoader",
    "DatasetError",
    "DatasetLoader",
    "EDAICLoader",
    "IncomparableLabelError",
    "LOADERS",
    "LabelSpace",
    "Modality",
    "MoodableLoader",
    "Severity",
    "Session",
    "Split",
    "StudentSADDLoader",
    "ValidationReport",
    "assert_visual_compatible",
    "build_loader",
    "get_label_space",
    "require_comparable",
]
