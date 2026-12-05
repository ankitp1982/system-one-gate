from __future__ import annotations

import pytest

from system_one_gate.gate import EscalationPolicy, PolicyConfigError, route_decision
from system_one_gate.providers import DecisionProviderError, DecisionResult


class _StubProvider:
    def __init__(self, p_yes: float | None = None, fail: bool = False) -> None:
        self.p_yes = p_yes
        self.fail = fail

    def decide_noul(self, item_id: str, text: str, question_id: str, instructions: str) -> DecisionResult:
        if self.fail or self.p_yes is None:
            raise DecisionProviderError("simulated timeout")
        return DecisionResult(
            question_id=question_id,
            p_yes=self.p_yes,
            confidence=abs(self.p_yes - 0.5) * 2.0,
            latency_ms=4.2,
            provider="stub",
        )


def test_routes_high_low_and_borderline_bands() -> None:
    pol = EscalationPolicy(block_threshold=0.25, allow_threshold=0.80)
    assert route_decision("1", "safe", "ok", "?", _StubProvider(0.92), pol).action == "allow"
    assert route_decision("2", "bad", "ok", "?", _StubProvider(0.11), pol).action == "block"
    assert route_decision("3", "ambiguous", "ok", "?", _StubProvider(0.54), pol).action == "escalate_system_two"


def test_provider_failure_fails_closed_to_system_two() -> None:
    dec = route_decision("4", "timeout", "ok", "?", _StubProvider(fail=True))
    assert dec.action == "escalate_system_two"
    assert dec.p_yes is None
    assert "provider_error_fail_closed" in dec.reason


def test_rejects_overlapping_thresholds() -> None:
    with pytest.raises(PolicyConfigError):
        EscalationPolicy(block_threshold=0.8, allow_threshold=0.5)
