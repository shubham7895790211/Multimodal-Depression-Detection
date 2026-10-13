"""
YAML config loading with single-level inheritance.

Every experiment must be reproducible from a config file that is committed to git,
so this loader is deliberately strict: unknown keys are allowed (we iterate fast)
but a missing file, a malformed `_base_` chain, or a cycle is a hard error.

Configs are the place where Phase 1's decisions become executable. See
``configs/paper_a_daic.yaml``, where ``visual.pseudo_images.sampling: first`` and
``split.protocol: official`` encode decisions A10 and A11 respectively, and
``configs/paper_a_ablation_papertext.yaml`` encodes the paper-text alternative.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

__all__ = ["ConfigError", "PROJECT_ROOT", "deep_merge", "load_config", "resolve_path"]

#: Repository root: this file lives at ``<root>/src/config.py``.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_BASE_KEY = "_base_"


class ConfigError(ValueError):
    """A config file is missing, malformed, or has a cyclic inheritance chain."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into ``base``; ``override`` wins on scalars."""
    out: Dict[str, Any] = dict(copy.deepcopy(base))
    for key, value in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: Path | str, _seen: tuple[Path, ...] = ()) -> Dict[str, Any]:
    """Load a YAML config, resolving a chain of ``_base_:`` parents.

    ``_base_`` is a path relative to the including file (or absolute). The child
    overrides the parent; nested dicts merge rather than replace.
    """
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()

    if path in _seen:
        chain = " -> ".join(str(p.name) for p in (*_seen, path))
        raise ConfigError(f"cyclic _base_ chain: {chain}")
    if not path.exists():
        raise ConfigError(f"config not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: invalid YAML: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path.name}: top level must be a mapping, got {type(raw).__name__}")

    parent_ref = raw.pop(_BASE_KEY, None)
    if parent_ref is None:
        return dict(raw)

    if not isinstance(parent_ref, str):
        raise ConfigError(f"{path.name}: {_BASE_KEY} must be a string path")
    parent_path = Path(parent_ref)
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path

    parent = load_config(parent_path, (*_seen, path))
    return deep_merge(parent, raw)


def resolve_path(config: Mapping[str, Any], dotted_key: str, *, root: Path | None = None) -> Path:
    """Read a dotted key from a config and return it as an absolute path.

    Relative paths are resolved against ``root`` (the repository root by default),
    never against the current working directory -- so a config behaves identically
    no matter which directory a script is launched from.
    """
    node: Any = config
    for part in dotted_key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise ConfigError(f"config key {dotted_key!r} not found (missing {part!r})")
        node = node[part]

    path = Path(str(node))
    if path.is_absolute():
        return path
    return (root or PROJECT_ROOT) / path
