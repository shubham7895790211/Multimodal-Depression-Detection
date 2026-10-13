"""
Validate a dataset tree without training anything.

    python scripts/check_dataset.py daic_woz data/raw/daic_woz
    python scripts/check_dataset.py studentsadd data/raw/studentsadd \
        --label-space phq9_studentsadd

Prints per-split counts and every validation issue it finds, then exits non-zero if
anything worse than a warning was reported. Run this before a training run, not
after a bad one.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow the script to be run directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets import LOADERS, build_loader  # noqa: E402
from src.datasets.base import DatasetError  # noqa: E402
from src.datasets.validation import Severity  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(LOADERS))
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--label-space",
        help="required for studentsadd (its instrument is unresolved in Paper B)",
    )
    parser.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="exit non-zero on warnings too, not just errors",
    )
    args = parser.parse_args(argv)

    kwargs = {}
    if args.label_space:
        kwargs["label_space"] = args.label_space

    try:
        loader = build_loader(args.dataset, args.root, **kwargs)
    except (DatasetError, TypeError, ValueError, NotImplementedError) as exc:
        print(f"[FATAL] cannot construct {args.dataset} loader: {exc}")
        return 2

    print(loader.summary())
    print()

    try:
        report = loader.validate()
    except NotImplementedError as exc:
        print(f"[FATAL] {exc}")
        return 2
    except DatasetError as exc:
        print(f"[FATAL] {exc}")
        return 2

    print(report)

    if report.has_errors:
        print(f"\n[FAIL] {len(report.by_severity(Severity.ERROR)) + len(report.by_severity(Severity.FATAL))} error(s)")
        return 1
    if args.fail_on_warning and report.by_severity(Severity.WARNING):
        print(f"\n[FAIL] {len(report.by_severity(Severity.WARNING))} warning(s)")
        return 1

    print("\n[OK] dataset looks usable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
