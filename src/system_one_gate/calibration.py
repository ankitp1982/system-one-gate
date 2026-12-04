"""Expected Calibration Error (ECE) and Brier score utilities for System One decision outputs."""
from __future__ import annotations

from dataclasses import dataclass


class CalibrationError(ValueError):
    """Raised when probability predictions or ground-truth labels are invalid."""


@dataclass(frozen=True)
class ReliabilityBin:
    bin_index: int
    lower: float
    upper: float
    count: int
    avg_confidence: float
    empirical_accuracy: float


@dataclass(frozen=True)
class CalibrationReport:
    sample_count: int
    accuracy: float
    brier_score: float
    ece: float
    bins: tuple[ReliabilityBin, ...]


def compute_calibration_report(
    predictions: list[tuple[float, bool]],
    num_bins: int = 10,
) -> CalibrationReport:
    """Computes Brier score, ECE, and reliability bins over `(p_yes, actual_label)` pairs."""
    if not predictions:
        raise CalibrationError("predictions cannot be empty")
    if num_bins < 2:
        raise CalibrationError("num_bins must be >= 2")

    n = len(predictions)
    brier_sum = 0.0
    correct_count = 0
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(num_bins)]

    for prob, label in predictions:
        if not (0.0 <= prob <= 1.0):
            raise CalibrationError(f"probability {prob} outside [0.0, 1.0]")
        y = 1.0 if label else 0.0
        brier_sum += (prob - y) ** 2
        predicted_label = prob >= 0.5
        if predicted_label == label:
            correct_count += 1

        # Normalize to confidence in [0.5, 1.0] for binary calibration
        conf = prob if prob >= 0.5 else 1.0 - prob
        is_hit = predicted_label == label
        idx = min(num_bins - 1, int(conf * num_bins))
        buckets[idx].append((conf, is_hit))

    ece = 0.0
    bin_stats: list[ReliabilityBin] = []
    width = 1.0 / num_bins
    for i, items in enumerate(buckets):
        lower = round(i * width, 4)
        upper = round((i + 1) * width, 4)
        if not items:
            continue
        avg_conf = sum(c for c, _ in items) / len(items)
        emp_acc = sum(1.0 for _, hit in items if hit) / len(items)
        ece += (len(items) / n) * abs(emp_acc - avg_conf)
        bin_stats.append(
            ReliabilityBin(
                bin_index=i,
                lower=lower,
                upper=upper,
                count=len(items),
                avg_confidence=round(avg_conf, 4),
                empirical_accuracy=round(emp_acc, 4),
            )
        )

    return CalibrationReport(
        sample_count=n,
        accuracy=round(correct_count / n, 4),
        brier_score=round(brier_sum / n, 4),
        ece=round(ece, 4),
        bins=tuple(bin_stats),
    )
