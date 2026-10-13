"""
Label spaces for the four target datasets.

Why this module exists
----------------------
The master prompt is explicit:

    "PHQ-8, PHQ-9, and DASS-21 must not be silently treated as equivalent targets."

They are three different instruments with different item counts, different score
ranges, and different clinical cut-offs. A model trained to predict PHQ-8 >= 10 is
**not** predicting the same latent variable as one trained on DASS-21 depression,
and the two numbers may not be compared in a results table without saying so.

So instead of passing bare ``int`` labels around, every dataset declares the
:class:`LabelSpace` its labels live in, and cross-dataset code must call
:func:`require_comparable` before it is allowed to pool or compare them. That call
raises by default. Silence is not an option; a deliberate, documented override is.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict


class Binarisation(str, Enum):
    """How a continuous instrument score becomes the binary target."""

    #: The dataset distributes the binary label directly; we do not re-derive it.
    PROVIDED = "provided"
    #: We threshold the score ourselves at ``threshold`` (score >= threshold -> 1).
    THRESHOLD_GE = "threshold_ge"


@dataclass(frozen=True)
class LabelSpace:
    """A named target variable with a declared measurement instrument."""

    key: str
    instrument: str
    score_min: float
    score_max: float
    binarisation: Binarisation
    threshold: float | None
    notes: str
    provenance: str

    def __post_init__(self) -> None:
        if self.score_max <= self.score_min:
            raise ValueError(f"{self.key}: score_max must exceed score_min")
        if self.binarisation is Binarisation.THRESHOLD_GE and self.threshold is None:
            raise ValueError(f"{self.key}: THRESHOLD_GE requires a threshold")

    def validate_score(self, score: float) -> None:
        """Raise if ``score`` cannot belong to this instrument.

        Catches the classic silent bug: a PHQ-9 score of 25 read as if it were a
        PHQ-8 score (whose maximum is 24), or a DASS-21 subscale score of 40 read
        as if it were a PHQ-8 score.
        """
        if not (self.score_min <= score <= self.score_max):
            raise ValueError(
                f"score {score} outside {self.instrument} range "
                f"[{self.score_min}, {self.score_max}] (space={self.key})"
            )

    def binarise(self, score: float) -> int:
        if self.binarisation is Binarisation.THRESHOLD_GE:
            assert self.threshold is not None  # guaranteed by __post_init__
            return int(score >= self.threshold)
        raise ValueError(
            f"{self.key} uses PROVIDED labels; the binary value must come from the "
            f"dataset file, not be derived from the score."
        )

    def is_comparable_to(self, other: "LabelSpace") -> bool:
        """Two spaces may be pooled only if they are the same target variable."""
        return (
            self.instrument == other.instrument
            and self.binarisation is other.binarisation
            and self.threshold == other.threshold
            and self.score_min == other.score_min
            and self.score_max == other.score_max
        )


class IncomparableLabelError(ValueError):
    """Raised when two label spaces are pooled or compared without justification."""


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
# Every threshold below is a *documented clinical convention*, not a free
# parameter. If we ever change one, it changes the target definition, and any
# number computed under the old one becomes incomparable -- so they are frozen
# constants with provenance rather than config values.

PHQ8_DAIC = LabelSpace(
    key="phq8_daic",
    instrument="PHQ-8",
    score_min=0,
    score_max=24,
    binarisation=Binarisation.PROVIDED,
    threshold=10,
    notes=(
        "DAIC-WOZ ships PHQ8_Binary and PHQ8_Score in its split CSVs. We use the "
        "provided binary label verbatim; the threshold of 10 is recorded for "
        "documentation only and is NOT re-applied. (Score 10 is the conventional "
        "PHQ-8 depression cut-off.)"
    ),
    provenance="DAIC-WOZ 2017 release, train/dev/full_test split CSVs.",
)

PHQ8_EDAIC = LabelSpace(
    key="phq8_edaic",
    instrument="PHQ-8",
    score_min=0,
    score_max=24,
    binarisation=Binarisation.PROVIDED,
    threshold=10,
    notes=(
        "E-DAIC also uses the PHQ-8, so its target is nominally the same variable "
        "as PHQ8_DAIC. But the *label file and participant set differ*, so the two "
        "are NOT interchangeable for pooling without an explicit cross-dataset "
        "justification (experiment E7). Field names in the E-DAIC label CSV are "
        "UNVERIFIED until we hold the data -- see docs/data_formats.md."
    ),
    provenance="E-DAIC 2019 release.",
)

PHQ9_STUDENTSADD = LabelSpace(
    key="phq9_studentsadd",
    instrument="PHQ-9",
    score_min=0,
    score_max=27,
    binarisation=Binarisation.THRESHOLD_GE,
    threshold=10,
    notes=(
        "PHQ-9 has 9 items and a range of 0-27 -- a strictly wider range than the "
        "PHQ-8. Paper B's body text says StudentSADD is labelled with PHQ-9, while "
        "its Table 2 says DASS-21. We cannot resolve the contradiction from the "
        "paper alone, so BOTH spaces are registered and the StudentSADD loader "
        "refuses to guess (see studentsadd.py)."
    ),
    provenance="Paper B body text (PHQ-9); contradiction flagged in unresolved_details.md B12.",
)

DASS21_DEPRESSION = LabelSpace(
    key="dass21_depression",
    instrument="DASS-21 (depression subscale)",
    score_min=0,
    score_max=42,
    binarisation=Binarisation.THRESHOLD_GE,
    threshold=10,
    notes=(
        "DASS-21 depression subscale, doubled scoring (0-42). This is NOT the same "
        "construct as PHQ-8/PHQ-9 and its scores are NOT on the same scale. The "
        "threshold of 10 corresponds to the 'moderate' band under doubled scoring "
        "and is recorded as a placeholder pending confirmation of Paper B's actual "
        "binarisation, which the paper does not state."
    ),
    provenance=(
        "Paper B Table 2 names DASS-21 for StudentSADD. Cut-off convention is a "
        "placeholder -- UNRESOLVED, see unresolved_details.md B12."
    ),
)

REGISTRY: Dict[str, LabelSpace] = {
    s.key: s for s in (PHQ8_DAIC, PHQ8_EDAIC, PHQ9_STUDENTSADD, DASS21_DEPRESSION)
}


def get_label_space(key: str) -> LabelSpace:
    try:
        return REGISTRY[key]
    except KeyError:
        raise KeyError(
            f"unknown label space {key!r}; known: {sorted(REGISTRY)}"
        ) from None


def require_comparable(a: LabelSpace, b: LabelSpace, *, justification: str | None = None) -> None:
    """Raise unless ``a`` and ``b`` are the same target variable.

    Pass ``justification`` to override deliberately (e.g. experiment E7 pooling
    PHQ8_DAIC and PHQ8_EDAIC). The override is required to be a non-empty string,
    so the reason ends up in the experiment log rather than in someone's memory.
    """
    if a.is_comparable_to(b):
        return
    if justification:
        if not justification.strip():
            raise IncomparableLabelError("justification must be non-empty")
        return
    raise IncomparableLabelError(
        f"Refusing to pool incomparable label spaces {a.key!r} ({a.instrument}) and "
        f"{b.key!r} ({b.instrument}). These are different target variables. If the "
        f"comparison is intentional, pass justification='...' explaining why."
    )
