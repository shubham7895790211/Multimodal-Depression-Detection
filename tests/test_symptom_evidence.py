"""Tests for PHQ-8 Symptom Evidence Traceability (src/symptom_evidence.py)."""
from __future__ import annotations

from src.symptom_evidence import PHQ8_SYMPTOMS, extract_symptom_evidence


def _by_id(report):
    return {item["symptom_id"]: item for item in report}


def test_all_eight_phq8_symptoms_returned() -> None:
    report = extract_symptom_evidence(["Hello, I am doing okay today."])
    assert len(report) == 8
    assert [item["symptom_id"] for item in report] == [s.symptom_id for s in PHQ8_SYMPTOMS]


def test_missing_evidence_treated_as_unknown_not_absent() -> None:
    report = extract_symptom_evidence(["I went for a walk in the park."])
    by_id = _by_id(report)
    for item in by_id.values():
        assert item["status"] == "Not Found"
        assert item["evidence"] == []
        assert "unknown" in item["explanation"].lower()
        assert "not as absence" in item["explanation"].lower()


def test_exact_text_preservation_and_turn_tracking() -> None:
    stmt1 = "  I feel exhausted ALL DAY!!  "
    stmt2 = "Just checking in."
    stmt3 = "I have had trouble sleeping since Tuesday..."
    report = extract_symptom_evidence([stmt1, stmt2, stmt3], source="chatbot")
    by_id = _by_id(report)

    fatigue_ev = by_id["fatigue"]["evidence"]
    assert len(fatigue_ev) == 1
    assert fatigue_ev[0]["statement"] == stmt1  # exact verbatim string preserved
    assert fatigue_ev[0]["turn"] == 1
    assert fatigue_ev[0]["source"] == "chatbot"

    sleep_ev = by_id["sleep"]["evidence"]
    assert len(sleep_ev) == 1
    assert sleep_ev[0]["statement"] == stmt3
    assert sleep_ev[0]["turn"] == 3
    assert sleep_ev[0]["source"] == "chatbot"


def test_multiple_statements_map_to_one_symptom() -> None:
    utterances = [
        "I cannot sleep at night.",
        "Work was busy.",
        "I keep waking up at 3am with nightmares.",
    ]
    by_id = _by_id(extract_symptom_evidence(utterances))
    sleep = by_id["sleep"]
    assert sleep["status"] == "Found"
    assert [ev["turn"] for ev in sleep["evidence"]] == [1, 3]
    assert sleep["evidence"][0]["statement"] == utterances[0]
    assert sleep["evidence"][1]["statement"] == utterances[2]


def test_one_statement_maps_to_multiple_symptoms() -> None:
    stmt = "I feel hopeless, exhausted, have no appetite, and cannot concentrate."
    by_id = _by_id(extract_symptom_evidence([stmt]))
    for sid in ("depressed_mood", "fatigue", "appetite", "concentration"):
        assert by_id[sid]["status"] == "Found"
        assert len(by_id[sid]["evidence"]) == 1
        assert by_id[sid]["evidence"][0]["statement"] == stmt
        assert by_id[sid]["evidence"][0]["turn"] == 1


def test_ambiguity_and_negation_marked_unclear() -> None:
    utterances = [
        "Maybe I have been sleeping a little poorly, I guess.",
        "I have no trouble sleeping lately, I sleep fine.",
    ]
    by_id = _by_id(extract_symptom_evidence(utterances))
    sleep = by_id["sleep"]
    assert sleep["status"] == "Unclear"
    assert len(sleep["evidence"]) == 2
    assert all(ev["clarity"] == "unclear" for ev in sleep["evidence"])


def test_all_eight_symptoms_extractable() -> None:
    utterances = [
        "I have lost interest in my hobbies.",
        "I feel sad and hopeless.",
        "I have insomnia and cannot sleep.",
        "I feel drained with zero energy.",
        "I have no appetite and am skipping meals.",
        "I feel worthless and blame myself.",
        "I have brain fog and cannot focus.",
        "I feel restless and cannot sit still.",
    ]
    by_id = _by_id(extract_symptom_evidence(utterances))
    for idx, spec in enumerate(PHQ8_SYMPTOMS, start=1):
        item = by_id[spec.symptom_id]
        assert item["status"] == "Found"
        assert item["evidence"][0]["turn"] == idx
        assert item["evidence"][0]["statement"] == utterances[idx - 1]
