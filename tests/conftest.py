"""Shared fixtures. Dataset trees are built in pytest's ``tmp_path``."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.factories import make_daic_woz_tree, make_edaic_tree, make_studentsadd_tree


@pytest.fixture
def daic_root(tmp_path: Path) -> Path:
    """A complete synthetic DAIC-WOZ tree with all modality files present."""
    return make_daic_woz_tree(tmp_path / "daic_woz")


@pytest.fixture
def daic_root_no_files(tmp_path: Path) -> Path:
    """Split CSVs only -- every session's modality files are missing."""
    return make_daic_woz_tree(tmp_path / "daic_woz_stub", create_files=False)


@pytest.fixture
def daic_flat_root(tmp_path: Path) -> Path:
    """Same tree with the per-participant folders flattened away."""
    return make_daic_woz_tree(tmp_path / "daic_flat", nested=False)


@pytest.fixture
def edaic_root(tmp_path: Path) -> Path:
    return make_edaic_tree(tmp_path / "edaic")


@pytest.fixture
def studentsadd_root(tmp_path: Path) -> Path:
    return make_studentsadd_tree(tmp_path / "studentsadd")
