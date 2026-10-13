"""
Schema validation for datasets.

A loader that silently skips bad rows is worse than one that crashes: the crash
tells you the data is wrong, while the skip quietly shrinks your test set and
inflates your metrics. So loaders never skip silently -- they accumulate issues
here, and the caller decides.

Usage::

    report = loader.validate()
    print(report)                 # human-readable table
    report.raise_if_fatal()       # hard-fail before a training run
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List


class Severity(str, Enum):
    #: Data cannot be used at all (missing root, unreadable index, absent labels).
    FATAL = "fatal"
    #: This session/modality will be skipped; the rest of the dataset is usable.
    ERROR = "error"
    #: Suspicious but usable -- e.g. zero-length transcript, unlabelled test rows.
    WARNING = "warning"
    #: Purely informational.
    INFO = "info"

    @property
    def rank(self) -> int:
        return {"fatal": 3, "error": 2, "warning": 1, "info": 0}[self.value]


@dataclass(frozen=True)
class ValidationIssue:
    severity: Severity
    code: str
    message: str
    participant_id: str | None = None
    context: Dict[str, str] = field(default_factory=dict)

    def __str__(self) -> str:
        who = f" [{self.participant_id}]" if self.participant_id else ""
        return f"{self.severity.value.upper():7s} {self.code}{who}: {self.message}"


class ValidationReport:
    """Accumulates issues and answers 'is this dataset usable?'."""

    def __init__(self, dataset: str = "") -> None:
        self.dataset = dataset
        self.issues: List[ValidationIssue] = []
        self.counts: Dict[str, int] = {}

    # -- recording ----------------------------------------------------------

    def add(
        self,
        severity: Severity,
        code: str,
        message: str,
        participant_id: str | None = None,
        **context: str,
    ) -> None:
        self.issues.append(
            ValidationIssue(severity, code, message, participant_id, dict(context))
        )

    def fatal(self, code: str, message: str, **kw) -> None:
        self.add(Severity.FATAL, code, message, **kw)

    def error(self, code: str, message: str, **kw) -> None:
        self.add(Severity.ERROR, code, message, **kw)

    def warn(self, code: str, message: str, **kw) -> None:
        self.add(Severity.WARNING, code, message, **kw)

    def info(self, code: str, message: str, **kw) -> None:
        self.add(Severity.INFO, code, message, **kw)

    def note_count(self, key: str, value: int) -> None:
        self.counts[key] = value

    # -- queries ------------------------------------------------------------

    def by_severity(self, severity: Severity) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity is severity]

    @property
    def has_fatal(self) -> bool:
        return any(i.severity is Severity.FATAL for i in self.issues)

    @property
    def has_errors(self) -> bool:
        return any(i.severity.rank >= Severity.ERROR.rank for i in self.issues)

    @property
    def ok(self) -> bool:
        """True if nothing worse than a warning occurred."""
        return not self.has_errors

    def raise_if_fatal(self) -> None:
        if self.has_fatal:
            first = self.by_severity(Severity.FATAL)[0]
            raise ValueError(
                f"{self.dataset or 'dataset'}: {len(self.by_severity(Severity.FATAL))} "
                f"fatal validation issue(s); first: {first}"
            )

    # -- presentation -------------------------------------------------------

    def __len__(self) -> int:
        return len(self.issues)

    def __str__(self) -> str:
        header = f"validation: {self.dataset or '(unnamed dataset)'}"
        if not self.issues:
            return f"{header}\n  no issues"
        lines = [header]
        for sev in (Severity.FATAL, Severity.ERROR, Severity.WARNING, Severity.INFO):
            group = self.by_severity(sev)
            if group:
                lines.append(f"  {sev.value.upper()} ({len(group)}):")
                lines.extend(f"    - {i}" for i in group[:20])
                if len(group) > 20:
                    lines.append(f"    ... and {len(group) - 20} more")
        for k, v in sorted(self.counts.items()):
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)


def collect(reports: Iterable[ValidationReport], dataset: str = "") -> ValidationReport:
    """Merge several reports into one."""
    merged = ValidationReport(dataset or next((r.dataset for r in reports), ""))
    for r in reports:
        merged.issues.extend(r.issues)
        merged.counts.update(r.counts)
    return merged
