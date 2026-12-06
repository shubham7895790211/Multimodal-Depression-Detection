"""
PHQ-8 Symptom Evidence Traceability for chatbot conversations.

Maps original user utterances (with 1-based turn numbers and source metadata)
to the eight PHQ-8 symptom domains. Preserves exact original text, supports
many-to-many statement-to-symptom mapping, distinguishes Found / Unclear / Not
Found, and treats missing evidence strictly as unknown (never as absence).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

__all__ = [
    "PHQ8_SYMPTOMS",
    "extract_symptom_evidence",
]


@dataclass(frozen=True)
class SymptomSpec:
    symptom_id: str
    name: str
    description: str
    cues: Tuple[str, ...]


PHQ8_SYMPTOMS: Tuple[SymptomSpec, ...] = (
    SymptomSpec(
        symptom_id="anhedonia",
        name="Interest or Pleasure (Anhedonia)",
        description="Little interest or pleasure in doing things",
        cues=(
            r"\bno interest\b",
            r"\blost interest\b",
            r"\blosing interest\b",
            r"\bdon'?t enjoy\b",
            r"\bnot enjoying\b",
            r"\bcan'?t enjoy\b",
            r"\bnothing (?:feels |seems )?fun\b",
            r"\bnothing interests?\b",
            r"\bdon'?t care anymore\b",
            r"\bno motivation\b",
            r"\bunmotivated\b",
            r"\bhobbies\b",
            r"\bpleasure\b",
            r"\binterest\b",
        ),
    ),
    SymptomSpec(
        symptom_id="depressed_mood",
        name="Depressed Mood",
        description="Feeling down, depressed, or hopeless",
        cues=(
            r"\bdepressed\b",
            r"\bdepression\b",
            r"\bhopeless\b",
            r"\bsad\b",
            r"\bfeeling down\b",
            r"\bfeel down\b",
            r"\blow mood\b",
            r"\bempty\b",
            r"\bmiserable\b",
            r"\bcrying\b",
            r"\btearful\b",
            r"\boverwhelmed\b",
            r"\bdespair\b",
            r"\bmood\b",
        ),
    ),
    SymptomSpec(
        symptom_id="sleep",
        name="Sleep Disturbance",
        description="Trouble falling or staying asleep, or sleeping too much",
        cues=(
            r"\binsomnia\b",
            r"\bcan'?t sleep\b",
            r"\bcannot sleep\b",
            r"\btrouble sleeping\b",
            r"\bhard to sleep\b",
            r"\bdifficulty sleeping\b",
            r"\bbarely sleep\b",
            r"\bsleeping too much\b",
            r"\boversleep(?:ing)?\b",
            r"\bwake up\b",
            r"\bwaking up\b",
            r"\bnightmares?\b",
            r"\bsleep\b",
            r"\bsleeping\b",
        ),
    ),
    SymptomSpec(
        symptom_id="fatigue",
        name="Fatigue or Low Energy",
        description="Feeling tired or having little energy",
        cues=(
            r"\btired\b",
            r"\bexhausted\b",
            r"\bfatigue[d]?\b",
            r"\bno energy\b",
            r"\blow energy\b",
            r"\blittle energy\b",
            r"\bzero energy\b",
            r"\bdrained\b",
            r"\bworn out\b",
            r"\blethargic\b",
            r"\benergy\b",
        ),
    ),
    SymptomSpec(
        symptom_id="appetite",
        name="Appetite or Weight Changes",
        description="Poor appetite or overeating",
        cues=(
            r"\bno appetite\b",
            r"\bpoor appetite\b",
            r"\blost my appetite\b",
            r"\bnot eating\b",
            r"\bskipping meals\b",
            r"\bcan'?t eat\b",
            r"\bovereating\b",
            r"\beating too much\b",
            r"\bweight loss\b",
            r"\bweight gain\b",
            r"\bappetite\b",
        ),
    ),
    SymptomSpec(
        symptom_id="worthlessness",
        name="Guilt or Worthlessness",
        description="Feeling bad about yourself, or that you are a failure",
        cues=(
            r"\bworthless\b",
            r"\bfailure\b",
            r"\bguilty\b",
            r"\bguilt\b",
            r"\bblame myself\b",
            r"\bhat(?:e|ing) myself\b",
            r"\bletting (?:everyone|people|my family) down\b",
            r"\bburden\b",
            r"\bnot good enough\b",
            r"\buseless\b",
        ),
    ),
    SymptomSpec(
        symptom_id="concentration",
        name="Concentration Difficulty",
        description="Trouble concentrating on things such as reading or watching TV",
        cues=(
            r"\bcan'?t focus\b",
            r"\bcannot focus\b",
            r"\bhard to focus\b",
            r"\btrouble concentrating\b",
            r"\bcan'?t concentrate\b",
            r"\bdifficulty concentrating\b",
            r"\bbrain fog\b",
            r"\bdistracted\b",
            r"\bforgetful\b",
            r"\bfocus\b",
            r"\bconcentrat(?:e|ing|ion)\b",
        ),
    ),
    SymptomSpec(
        symptom_id="psychomotor",
        name="Psychomotor Changes",
        description="Moving or speaking slowly, or being unusually fidgety or restless",
        cues=(
            r"\brestless\b",
            r"\bfidgety\b",
            r"\bcan'?t sit still\b",
            r"\bpacing\b",
            r"\bagitated\b",
            r"\bslowed down\b",
            r"\bmoving slowly\b",
            r"\bspeaking slowly\b",
            r"\bsluggish\b",
        ),
    ),
)

_HEDGE_OR_NEGATION_RE = re.compile(
    r"\b("
    r"maybe|perhaps|kind of|sort of|a little|a bit|sometimes|occasionally|"
    r"i guess|not sure|hard to say|ups and downs|on and off|used to|"
    r"no trouble|not having trouble|sleeping fine|sleep well|sleep fine|"
    r"good energy|energy is good|doing well|feel fine|feeling fine|"
    r"not depressed|not sad|not tired|still enjoying|enjoying"
    r")\b",
    re.IGNORECASE,
)


def _match_cues(text: str, cues: Tuple[str, ...]) -> List[str]:
    matched: List[str] = []
    for pattern in cues:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            phrase = m.group(0).strip()
            if phrase.lower() not in {p.lower() for p in matched}:
                matched.append(phrase)
    return matched


def _is_ambiguous(text: str) -> bool:
    return bool(_HEDGE_OR_NEGATION_RE.search(text))


def extract_symptom_evidence(
    utterances: Sequence[str],
    *,
    source: str = "chatbot",
) -> List[Dict[str, Any]]:
    """Extract traceable PHQ-8 symptom evidence from ordered conversation turns.

    Args:
        utterances: Ordered sequence of user statements (1-based turn index).
        source: Origin label stored with each evidence item (default: ``"chatbot"``).

    Returns:
        List of 8 dictionaries (one per PHQ-8 symptom) with keys:
        ``symptom_id``, ``symptom_name``, ``description``, ``status``,
        ``explanation``, and ``evidence``.
    """
    report: List[Dict[str, Any]] = []

    for spec in PHQ8_SYMPTOMS:
        items: List[Dict[str, Any]] = []
        has_clear = False

        for turn_num, raw_stmt in enumerate(utterances, start=1):
            stmt = str(raw_stmt)
            if not stmt.strip():
                continue
            cues = _match_cues(stmt, spec.cues)
            if not cues:
                continue

            ambiguous = _is_ambiguous(stmt)
            clarity = "unclear" if ambiguous else "clear"
            if not ambiguous:
                has_clear = True

            items.append(
                {
                    "statement": stmt,
                    "turn": turn_num,
                    "source": source,
                    "clarity": clarity,
                    "matched_cues": cues,
                }
            )

        if not items:
            status = "Not Found"
            explanation = (
                f"No statement referencing {spec.name.lower()} was observed in the "
                "conversation. Missing evidence is treated as unknown, not as absence "
                "of the symptom."
            )
        elif has_clear:
            status = "Found"
            turns_str = ", ".join(f"Turn {it['turn']}" for it in items)
            explanation = (
                f"Identified {len(items)} relevant user statement(s) ({turns_str}) "
                f"referencing {spec.name.lower()}."
            )
        else:
            status = "Unclear"
            turns_str = ", ".join(f"Turn {it['turn']}" for it in items)
            explanation = (
                f"Found {len(items)} statement(s) ({turns_str}) mentioning "
                f"{spec.name.lower()} with hedged, mixed, or negated phrasing; "
                "symptom presence is unclear."
            )

        report.append(
            {
                "symptom_id": spec.symptom_id,
                "symptom_name": spec.name,
                "description": spec.description,
                "status": status,
                "explanation": explanation,
                "evidence": items,
            }
        )

    return report
