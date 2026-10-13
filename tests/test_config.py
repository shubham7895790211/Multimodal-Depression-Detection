"""Config loading: inheritance, overrides, and the Phase 1 decisions it encodes."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import PROJECT_ROOT, ConfigError, deep_merge, load_config, resolve_path


def test_primary_paper_a_config_loads_with_inherited_defaults():
    cfg = load_config("configs/paper_a_daic.yaml")
    assert cfg["seed"] == 42                 # inherited from base.yaml
    assert cfg["experiment"] == "paper_a_daic_woz"
    assert "_base_" not in cfg               # resolved away, not left as a key


def test_primary_config_encodes_decisions_A10_and_A11():
    cfg = load_config("configs/paper_a_daic.yaml")
    # A11: the official participant splits, not the code's random 80/20.
    assert cfg["split"]["protocol"] == "official"
    # A10: the released code's behaviour, not the paper text's.
    assert cfg["visual"]["pseudo_images"]["sampling"] == "first"
    assert cfg["visual"]["pseudo_images"]["pad"] == "zero"
    assert cfg["model"]["lstm"]["num_layers"] == 1
    assert cfg["model"]["lstm"]["bidirectional"] is False
    assert cfg["model"]["head"] == "adaptive_avg_pool"


def test_threshold_is_calibrated_on_dev_only():
    cfg = load_config("configs/paper_a_daic.yaml")
    # Calibrating on the test split would fit the metric you then report.
    assert cfg["threshold"]["calibrated_on"] == "dev"


def test_ablation_config_overrides_and_inherits():
    cfg = load_config("configs/paper_a_ablation_papertext.yaml")

    # overridden to the paper's text
    assert cfg["visual"]["pseudo_images"]["sampling"] == "uniform"
    assert cfg["visual"]["pseudo_images"]["pad"] == "repeat"
    assert cfg["model"]["lstm"]["hidden_size"] == 64
    assert cfg["model"]["lstm"]["num_layers"] == 2
    assert cfg["model"]["lstm"]["bidirectional"] is True
    assert cfg["model"]["conv_batchnorm"] is True
    assert cfg["loss"]["focal"]["class_weighted"] is True
    assert cfg["experiment"] == "paper_a_daic_woz_papertext"

    # inherited untouched from the parent
    assert cfg["visual"]["pseudo_images"]["image_size"] == 224
    assert cfg["model"]["conv_channels"] == [32, 64, 128]
    assert cfg["seed"] == 42
    assert cfg["split"]["protocol"] == "official"


def test_nested_dicts_merge_rather_than_replace():
    parent = {"a": {"x": 1, "y": 2}, "b": 3}
    child = {"a": {"y": 20, "z": 30}}
    merged = deep_merge(parent, child)
    assert merged == {"a": {"x": 1, "y": 20, "z": 30}, "b": 3}
    # the inputs are not mutated
    assert parent["a"] == {"x": 1, "y": 2}


def test_missing_config_is_reported(tmp_path: Path):
    with pytest.raises(ConfigError, match="config not found"):
        load_config(tmp_path / "nope.yaml")


def test_invalid_yaml_is_reported(tmp_path: Path):
    path = tmp_path / "broken.yaml"
    path.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(path)


def test_non_mapping_config_is_rejected(tmp_path: Path):
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be a mapping"):
        load_config(path)


def test_cyclic_inheritance_is_rejected(tmp_path: Path):
    (tmp_path / "a.yaml").write_text("_base_: b.yaml\nx: 1\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("_base_: a.yaml\nx: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="cyclic _base_ chain"):
        load_config(tmp_path / "a.yaml")


def test_base_must_be_a_string(tmp_path: Path):
    (tmp_path / "bad.yaml").write_text("_base_: [1, 2]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="_base_ must be a string"):
        load_config(tmp_path / "bad.yaml")


def test_resolve_path_is_independent_of_cwd():
    cfg = load_config("configs/base.yaml")
    resolved = resolve_path(cfg, "paths.data_raw")
    assert resolved == PROJECT_ROOT / "data" / "raw"
    assert resolved.is_absolute()


def test_resolve_path_reports_missing_keys():
    cfg = load_config("configs/base.yaml")
    with pytest.raises(ConfigError, match="config key"):
        resolve_path(cfg, "paths.does_not_exist")


def test_resolve_path_keeps_absolute_paths():
    cfg = {"p": {"abs": "C:/somewhere/else"}}
    assert resolve_path(cfg, "p.abs").is_absolute()
