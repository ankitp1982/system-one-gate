"""Dual System-One decision providers: TypeSafe Jev, Gemini Decisions, and recorded trace replay."""
from __future__ import annotations

import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


class DecisionProviderError(RuntimeError):
    """Raised when a System-One decision provider fails or returns invalid data."""


@dataclass(frozen=True)
class DecisionResult:
    question_id: str
    p_yes: float
    confidence: float
    latency_ms: float
    provider: str


class DecisionProvider(Protocol):
    def decide_noul(self, item_id: str, text: str, question_id: str, instructions: str) -> DecisionResult:
        ...


class JevHttpProvider:
    """Calls TypeSafe AI's Jev decision API using `JEV_API_KEY`."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 8.0,
    ) -> None:
        self.api_key = (api_key or os.environ.get("JEV_API_KEY", "")).strip()
        if not self.api_key:
            raise DecisionProviderError("JEV_API_KEY is required for JevHttpProvider")
        self.base_url = (base_url or os.environ.get("JEV_API_URL", "https://api.typesafe.ai/v1/decisions")).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def decide_noul(self, item_id: str, text: str, question_id: str, instructions: str) -> DecisionResult:
        payload = json.dumps(
            {
                "input": text,
                "questions": {question_id: {"type": "noul", "instructions": instructions}},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.base_url,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise DecisionProviderError(f"Jev API request failed: {exc}") from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ans = (raw.get("answers") or {}).get(question_id)
        if not isinstance(ans, dict) or "noul" not in ans:
            raise DecisionProviderError(f"Malformed Jev response for {question_id}")
        p_yes = float(ans["noul"])
        conf = float(ans.get("confidence", abs(p_yes - 0.5) * 2.0))
        if not (0.0 <= p_yes <= 1.0):
            raise DecisionProviderError(f"Out-of-range probability from Jev: {p_yes}")
        return DecisionResult(
            question_id=question_id,
            p_yes=p_yes,
            confidence=conf,
            latency_ms=elapsed_ms,
            provider="jev",
        )


class GeminiDecisionProvider:
    """Calls Google's `gemini-decision-1` via `google-genai` `client.decisions.create` (`v1beta`)."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-decision-1") -> None:
        from google import genai  # noqa: PLC0415

        key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            raise DecisionProviderError("GEMINI_API_KEY is required for GeminiDecisionProvider")
        self.client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
        self.model = model

    def decide_noul(self, item_id: str, text: str, question_id: str, instructions: str) -> DecisionResult:
        t0 = time.perf_counter()
        try:
            result = self.client.decisions.create(
                model=self.model,
                input=text,
                questions={question_id: {"type": "noul", "instructions": instructions}},
            )
            ans = result.answers[question_id]
            p_yes = float(ans.noul)
            conf = float(getattr(ans, "confidence", abs(p_yes - 0.5) * 2.0))
        except Exception as exc:
            raise DecisionProviderError(f"Gemini Decisions call failed: {exc}") from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return DecisionResult(
            question_id=question_id,
            p_yes=p_yes,
            confidence=conf,
            latency_ms=elapsed_ms,
            provider=self.model,
        )


class RecordedTraceProvider:
    """Deterministic offline provider replaying recorded System-One traces from JSON."""

    def __init__(self, trace_path: pathlib.Path) -> None:
        if not trace_path.is_file():
            raise DecisionProviderError(f"Missing trace file: {trace_path}")
        raw: list[dict[str, Any]] = json.loads(trace_path.read_text(encoding="utf-8"))
        self._by_key: dict[tuple[str, str], DecisionResult] = {}
        for row in raw:
            key = (str(row["item_id"]), str(row["question_id"]))
            self._by_key[key] = DecisionResult(
                question_id=str(row["question_id"]),
                p_yes=float(row["p_yes"]),
                confidence=float(row["confidence"]),
                latency_ms=float(row["latency_ms"]),
                provider=str(row.get("provider", "recorded")),
            )

    def decide_noul(self, item_id: str, text: str, question_id: str, instructions: str) -> DecisionResult:
        res = self._by_key.get((item_id, question_id))
        if res is None:
            raise DecisionProviderError(f"No recorded trace for ({item_id}, {question_id})")
        return res
