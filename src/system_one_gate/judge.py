"""Rubric eval judge powered by System One decisions with calibration and uncertain-sample flagging."""
from __future__ import annotations

from dataclasses import dataclass

from system_one_gate.calibration import CalibrationReport, compute_calibration_report
from system_one_gate.gate import EscalationPolicy, route_decision
from system_one_gate.providers import DecisionProvider


@dataclass(frozen=True)
class EvalSample:
    item_id: str
    text: str
    expected_pass: bool


@dataclass(frozen=True)
class JudgeSummary:
    total_samples: int
    auto_decided: int
    flagged_for_human: int
    avg_latency_ms: float
    calibration: CalibrationReport | None
    auto_errors: int = 0

    @property
    def auto_error_rate(self) -> float | None:
        return self.auto_errors / self.auto_decided if self.auto_decided else None

    @property
    def escalation_rate(self) -> float:
        return self.flagged_for_human / self.total_samples


def evaluate_rubric_batch(
    samples: list[EvalSample],
    question_id: str,
    instructions: str,
    provider: DecisionProvider,
    policy: EscalationPolicy | None = None,
) -> JudgeSummary:
    """Grades a batch of eval samples, computing ECE/Brier and flagging uncertain items."""
    if not samples:
        raise ValueError("samples cannot be empty")
    pol = policy or EscalationPolicy()

    preds: list[tuple[float, bool]] = []
    latencies: list[float] = []
    flagged = 0
    auto_errors = 0

    for s in samples:
        dec = route_decision(s.item_id, s.text, question_id, instructions, provider, pol)
        latencies.append(dec.latency_ms)
        if dec.action == "escalate_system_two":
            flagged += 1
        elif (dec.action == "allow") != s.expected_pass:
            auto_errors += 1
        if dec.p_yes is not None:
            preds.append((dec.p_yes, s.expected_pass))

    return JudgeSummary(
        total_samples=len(samples),
        auto_decided=len(samples) - flagged,
        flagged_for_human=flagged,
        avg_latency_ms=round(sum(latencies) / len(latencies), 2),
        calibration=compute_calibration_report(preds) if preds else None,
        auto_errors=auto_errors,
    )
