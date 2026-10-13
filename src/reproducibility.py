"""
Reproducibility utilities.

The master prompt requires every experiment to record seeds, package versions and
hardware, and to be re-runnable. These are the primitives for that; experiment
scripts are expected to call :func:`set_seed` first and
:func:`environment_fingerprint` once per run.
"""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

__all__ = [
    "DEFAULT_SEED",
    "EnvironmentFingerprint",
    "environment_fingerprint",
    "set_seed",
    "write_run_metadata",
]

#: Paper A's released code has **no** seed control at all, so its reported
#: "mean +/- SD across folds" has no generating code. We seed everything and
#: record it; 42 matches the split seed they did use.
DEFAULT_SEED = 42

_TRACKED_PACKAGES = ("numpy", "pandas", "sklearn", "torch", "transformers", "cv2", "scipy")


def set_seed(seed: int = DEFAULT_SEED, *, deterministic: bool = True) -> int:
    """Seed Python, NumPy and PyTorch (CPU and CUDA where present).

    Returns the seed so callers can log the value actually used rather than the
    value they hoped to use.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    import numpy as np

    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # cuDNN autotuning is nondeterministic; disabling it is the usual trade of
        # speed for repeatability. We are CPU-only here anyway.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, RuntimeError):  # pragma: no cover - older torch
            pass
    return seed


@dataclass
class EnvironmentFingerprint:
    python_version: str
    platform: str
    processor: str
    cpu_count_logical: int
    cpu_count_physical: int | None
    total_ram_gb: float | None
    cuda_available: bool
    gpu_names: list[str] = field(default_factory=list)
    packages: Dict[str, str] = field(default_factory=dict)
    git_commit: str | None = None
    git_dirty: bool | None = None
    captured_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _total_ram_gb() -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        return round(psutil.virtual_memory().total / 1024**3, 2)
    except Exception:
        pass
    try:  # Windows fallback without psutil
        if platform.system() == "Windows":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / 1024**3, 2)
    except Exception:
        pass
    return None


def _physical_cores() -> int | None:
    try:
        import psutil  # type: ignore[import-not-found]

        return psutil.cpu_count(logical=False)
    except Exception:
        return None


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0:
            return None
        return out.stdout.strip()
    except Exception:
        return None


def environment_fingerprint(root: Path | str | None = None) -> EnvironmentFingerprint:
    """Collect versions and hardware, for the run manifest."""
    import importlib

    packages: Dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            packages[name] = getattr(importlib.import_module(name), "__version__", "?")
        except Exception:
            packages[name] = "not installed"

    cuda = False
    gpus: list[str] = []
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        if cuda:
            gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass

    cwd = str(root) if root is not None else None
    commit = _git("-C", cwd, "rev-parse", "HEAD") if cwd else _git("rev-parse", "HEAD")
    dirty_out = (
        _git("-C", cwd, "status", "--porcelain") if cwd else _git("status", "--porcelain")
    )

    return EnvironmentFingerprint(
        python_version=sys.version.split()[0],
        platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        processor=platform.processor() or "unknown",
        cpu_count_logical=os.cpu_count() or 1,
        cpu_count_physical=_physical_cores(),
        total_ram_gb=_total_ram_gb(),
        cuda_available=cuda,
        gpu_names=gpus,
        packages=packages,
        git_commit=commit,
        git_dirty=(bool(dirty_out) if dirty_out is not None else None),
        captured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def write_run_metadata(
    destination: Path | str,
    *,
    run_name: str,
    seed: int,
    config: Dict[str, Any] | None = None,
    extra: Dict[str, Any] | None = None,
) -> Path:
    """Write a JSON run manifest next to a checkpoint.

    A saved number that cannot be traced back to a config, a seed and a package
    set is not a result. This is what makes it one.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": run_name,
        "seed": seed,
        "environment": environment_fingerprint().to_dict(),
        "config": config or {},
        "extra": extra or {},
    }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return destination
