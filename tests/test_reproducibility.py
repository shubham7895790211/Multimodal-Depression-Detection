"""Reproducibility primitives: seeding and the environment manifest."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.reproducibility import (
    DEFAULT_SEED,
    environment_fingerprint,
    set_seed,
    write_run_metadata,
)


def test_set_seed_makes_numpy_reproducible():
    set_seed(123)
    first = np.random.rand(5)
    set_seed(123)
    second = np.random.rand(5)
    np.testing.assert_array_equal(first, second)


def test_set_seed_returns_the_seed_actually_used():
    assert set_seed(7) == 7
    assert DEFAULT_SEED == 42


def test_set_seed_makes_random_module_reproducible():
    import random

    set_seed(5)
    a = [random.random() for _ in range(3)]
    set_seed(5)
    b = [random.random() for _ in range(3)]
    assert a == b


def test_environment_fingerprint_records_what_a_result_depends_on():
    fp = environment_fingerprint()
    assert fp.python_version.startswith("3.")
    assert fp.cpu_count_logical >= 1
    assert fp.platform
    assert fp.captured_at
    # The packages a reported number depends on must be recorded, not remembered.
    assert "numpy" in fp.packages
    assert fp.packages["numpy"] != "not installed"
    assert "torch" in fp.packages


def test_fingerprint_serialises_to_json():
    payload = environment_fingerprint().to_dict()
    assert json.loads(json.dumps(payload))["python_version"] == payload["python_version"]


def test_write_run_metadata_produces_a_traceable_manifest(tmp_path: Path):
    path = write_run_metadata(
        tmp_path / "run.json",
        run_name="paper_a_daic_seed42",
        seed=42,
        config={"loss": {"focal": {"gamma": 2.0}}},
        extra={"split": "official"},
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["run_name"] == "paper_a_daic_seed42"
    assert payload["seed"] == 42
    assert payload["config"]["loss"]["focal"]["gamma"] == 2.0
    assert payload["extra"]["split"] == "official"
    assert "environment" in payload


def test_write_run_metadata_creates_parent_directories(tmp_path: Path):
    path = write_run_metadata(
        tmp_path / "nested" / "deeper" / "run.json", run_name="r", seed=1
    )
    assert path.exists()
