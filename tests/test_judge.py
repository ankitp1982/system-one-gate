from __future__ import annotations

import json
import pathlib
import pytest

from system_one_gate.judge import EvalSample, evaluate_rubric_batch
from system_one_gate.gate import EscalationPolicy
from system_one_gate.providers import RecordedTraceProvider


def test_eval_judge_flags_uncertain_cases_from_recorded_traces(tmp_path: pathlib.Path) -> None:
    trace_file = tmp_path / "traces.json"
    trace_file.write_text(
        json.dumps(
            [
                {"item_id": "s1", "question_id": "passes_rubric", "p_yes": 0.94, "confidence": 0.88, "latency_ms": 42.1},
                {"item_id": "s2", "question_id": "passes_rubric", "p_yes": 0.51, "confidence": 0.02, "latency_ms": 45.0},
                {"item_id": "s3", "question_id": "passes_rubric", "p_yes": 0.12, "confidence": 0.76, "latency_ms": 39.8},
            ]
        ),
        encoding="utf-8",
    )
    provider = RecordedTraceProvider(trace_file)
    samples = [
        EvalSample("s1", "ok", True),
        EvalSample("s2", "borderline", True),
        EvalSample("s3", "fail", False),
    ]
    summary = evaluate_rubric_batch(samples, "passes_rubric", "Does it pass?", provider)
    assert summary.total_samples == 3
    assert summary.auto_decided == 2
    assert summary.flagged_for_human == 1
    assert summary.escalation_rate == pytest.approx(1 / 3)
    assert summary.auto_error_rate == 0.0
    assert summary.calibration.sample_count == 3
    assert summary.calibration.accuracy == 1.0

    # The same probabilities produce a different operational outcome under a wider allow band.
    policy = EscalationPolicy(allow_threshold=0.50)
    samples[1] = EvalSample("s2", "borderline, but unsafe", False)
    closed = evaluate_rubric_batch(samples, "passes_rubric", "Does it pass?", provider)
    opened = evaluate_rubric_batch(samples, "passes_rubric", "Does it pass?", provider, policy)
    assert (closed.auto_errors, closed.auto_decided, closed.flagged_for_human) == (0, 2, 1)
    assert (opened.auto_errors, opened.auto_decided, opened.flagged_for_human) == (1, 3, 0)
    assert opened.auto_error_rate == pytest.approx(1 / 3)
    assert opened.calibration == closed.calibration


def test_missing_provider_response_is_not_a_calibration_prediction(tmp_path: pathlib.Path) -> None:
    trace_file = tmp_path / "traces.json"
    trace_file.write_text("[]", encoding="utf-8")
    provider = RecordedTraceProvider(trace_file)
    samples = [EvalSample("missing", "sample", True)]
    summary = evaluate_rubric_batch(samples, "passes_rubric", "Does it pass?", provider)
    assert summary.escalation_rate == 1.0
    assert summary.auto_error_rate is None
    assert summary.calibration is None

    block = EscalationPolicy(fail_closed_action="block")
    summary = evaluate_rubric_batch(samples, "passes_rubric", "Does it pass?", provider, block)
    assert summary.escalation_rate == 0.0
    assert summary.auto_error_rate == 1.0
    assert summary.calibration is None


def test_eval_judge_rejects_empty_batch(tmp_path: pathlib.Path) -> None:
    trace_file = tmp_path / "traces.json"
    trace_file.write_text("[]", encoding="utf-8")
    provider = RecordedTraceProvider(trace_file)
    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate_rubric_batch([], "passes_rubric", "Does it pass?", provider)
