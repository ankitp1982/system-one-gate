"""System-One to System-Two escalation router with fail-closed safety boundaries."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from system_one_gate.providers import DecisionProvider, DecisionProviderError, DecisionResult

RouteAction = Literal["allow", "block", "escalate_system_two"]


class PolicyConfigError(ValueError):
    """Raised when escalation thresholds overlap or fall outside [0.0, 1.0]."""


@dataclass(frozen=True)
class EscalationPolicy:
    block_threshold: float = 0.25
    allow_threshold: float = 0.80
    fail_closed_action: RouteAction = "escalate_system_two"

    def __post_init__(self) -> None:
        if not (0.0 <= self.block_threshold < self.allow_threshold <= 1.0):
            raise PolicyConfigError(
                f"Invalid thresholds: block={self.block_threshold}, allow={self.allow_threshold}"
            )


@dataclass(frozen=True)
class GateDecision:
    item_id: str
    action: RouteAction
    p_yes: float | None
    confidence: float | None
    latency_ms: float
    reason: str


def route_decision(
    item_id: str,
    text: str,
    question_id: str,
    instructions: str,
    provider: DecisionProvider,
    policy: EscalationPolicy | None = None,
) -> GateDecision:
    """
    Routes an action using System-One probability bands:
      - `p_yes >= allow_threshold` -> `allow`
      - `p_yes <= block_threshold` -> `block`
      - intermediate uncertainty or provider error -> `escalate_system_two`
    """
    pol = policy or EscalationPolicy()
    try:
        res: DecisionResult = provider.decide_noul(item_id, text, question_id, instructions)
    except DecisionProviderError as exc:
        # Fail closed to System-2 review on timeout/5xx instead of defaulting to allow
        return GateDecision(
            item_id=item_id,
            action=pol.fail_closed_action,
            p_yes=None,
            confidence=None,
            latency_ms=0.0,
            reason=f"provider_error_fail_closed: {exc}",
        )

    if res.p_yes >= pol.allow_threshold:
        action: RouteAction = "allow"
        reason = f"high_confidence_allow (p={res.p_yes:.2f})"
    elif res.p_yes <= pol.block_threshold:
        action = "block"
        reason = f"high_confidence_block (p={res.p_yes:.2f})"
    else:
        action = "escalate_system_two"
        reason = f"borderline_uncertainty (p={res.p_yes:.2f})"

    return GateDecision(
        item_id=item_id,
        action=action,
        p_yes=res.p_yes,
        confidence=res.confidence,
        latency_ms=res.latency_ms,
        reason=reason,
    )
