"""Transcript segmentation: participant spans and the validation the baseline lacked."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.preprocessing.transcripts import (
    TranscriptError,
    segment_spans,
    speaking_seconds,
    validate_transcript,
)
from tests.factories import write_transcript


def test_segment_spans_returns_participant_turns_only(tmp_path: Path):
    path = write_transcript(tmp_path / "300_TRANSCRIPT.csv", n_utterances=6)
    spans = segment_spans(path)

    # 6 participant turns written; the interleaved "Ellie" turns must be excluded.
    assert len(spans) == 6
    assert spans[0] == (0.0, 1.5)
    assert all(stop >= start for start, stop in spans)


def test_transcript_with_no_participant_speech_is_rejected(tmp_path: Path):
    # The baseline returns an empty frame here, which downstream becomes an
    # all-zero feature block indistinguishable from real data.
    path = write_transcript(tmp_path / "300_TRANSCRIPT.csv", speaker="Ellie")
    with pytest.raises(TranscriptError, match="no participant utterances"):
        segment_spans(path)


def test_missing_transcript_is_reported(tmp_path: Path):
    with pytest.raises(TranscriptError, match="transcript not found"):
        segment_spans(tmp_path / "absent.csv")


def test_inverted_span_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.csv"
    path.write_text(
        "start_time\tstop_time\tspeaker\tvalue\n5.0\t2.0\tparticipant\thello\n",
        encoding="utf-8",
    )
    with pytest.raises(TranscriptError, match="stop < start"):
        segment_spans(path)


# ---------------------------------------------------------------------------
# speaking time
# ---------------------------------------------------------------------------
def test_speaking_seconds_sums_disjoint_spans():
    assert speaking_seconds([(0.0, 2.0), (5.0, 6.0)]) == pytest.approx(3.0)


def test_speaking_seconds_merges_overlapping_spans():
    # Naive summation would report 4.0s for 3.0s of wall-clock speech.
    assert speaking_seconds([(0.0, 2.0), (1.0, 3.0)]) == pytest.approx(3.0)


def test_speaking_seconds_handles_nested_spans():
    assert speaking_seconds([(0.0, 10.0), (2.0, 3.0)]) == pytest.approx(10.0)


def test_speaking_seconds_of_nothing_is_zero():
    assert speaking_seconds([]) == 0.0


# ---------------------------------------------------------------------------
# validation helper
# ---------------------------------------------------------------------------
def test_validate_transcript_reports_a_healthy_file(tmp_path: Path):
    path = write_transcript(tmp_path / "300_TRANSCRIPT.csv", n_utterances=6)
    report = validate_transcript(path)
    assert report["n_utterances"] == 6
    assert report["speaking_seconds"] == pytest.approx(9.0)
    assert report["issues"] == []


def test_validate_transcript_flags_very_short_speech(tmp_path: Path):
    path = write_transcript(
        tmp_path / "300_TRANSCRIPT.csv", n_utterances=1, seconds_per_turn=2.0
    )
    report = validate_transcript(path, min_speaking_seconds=5.0)
    assert report["issues"]
    assert "participant speech" in report["issues"][0]


def test_validate_transcript_reports_failure_as_an_issue_not_an_exception(tmp_path: Path):
    path = write_transcript(tmp_path / "300_TRANSCRIPT.csv", speaker="Ellie")
    report = validate_transcript(path)
    assert report["n_utterances"] == 0
    assert report["issues"]
